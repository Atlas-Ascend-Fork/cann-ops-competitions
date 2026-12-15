#ifndef MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_H
#define MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multi_add_rms_norm_dynamic_quant_tiling_data.h"
#include "multi_add_rms_norm_dynamic_quant_tiling_key.h"
namespace NsMultiAddRmsNormDynamicQuant {
using namespace AscendC;

union SharedFloatBits { float f; uint32_t u; };

__aicore__ inline bool IsFastQuantVal(float v)
{
    SharedFloatBits b;
    b.f = v;
    // Positive finite normal with safe reciprocal and 127*scale < FLT_MAX (2^-120 <= v < 2^120).
    return b.u >= 0x03800000U && b.u < 0x7b800000U;
}

__aicore__ inline bool IsFastRootVal(float rt)
{
    SharedFloatBits b;
    b.f = rt;
    return b.u >= 0x21800000U && b.u < 0x5d800000U;
}

__aicore__ inline void RHalfExactCore(const LocalTensor<float>& dstAux,
                                      const LocalTensor<float>& srcWork,
                                      uint32_t count, float scale, float invScale)
{
    SharedFloatBits sh;
    sh.f = scale;
    sh.u &= 0xffffff00U;
    const float sHi = sh.f;
    const float sLo = scale - sHi;
    const int32_t n = static_cast<int32_t>(count);
    Muls(dstAux, srcWork, 2.0f * invScale, count);
    PipeBarrier<PIPE_V>();
    Cast(dstAux, dstAux, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Axpy(srcWork, dstAux, -0.5f * sHi, n);
    PipeBarrier<PIPE_V>();
    Axpy(srcWork, dstAux, -0.5f * sLo, n);
    PipeBarrier<PIPE_V>();
    Muls(dstAux, dstAux, 0.5f, count);
    PipeBarrier<PIPE_V>();
    Axpy(dstAux, srcWork, invScale, n);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RHalfExactVec(const LocalTensor<float>& dstAux,
                                     const LocalTensor<float>& srcWork,
                                     uint32_t count, float scale)
{
    SharedFloatBits sb;
    sb.f = scale;
    float scaleAdj = scale;
    if (sb.u < 0x03800000U) {
        constexpr float kBoost = 18446744073709551616.0f;
        scaleAdj = scale * kBoost;
        Muls(srcWork, srcWork, kBoost, count);
        PipeBarrier<PIPE_V>();
    } else if (sb.u >= 0x7b800000U) {
        constexpr float kShrink = 0.00390625f;
        scaleAdj = scale * kShrink;
        Muls(srcWork, srcWork, kShrink, count);
        PipeBarrier<PIPE_V>();
    }
    RHalfExactCore(dstAux, srcWork, count, scaleAdj, 1.0f / scaleAdj);
}

__aicore__ inline void RHalfExactShortRowsAfterMulsGeneral(
    const LocalTensor<float>& dstAux,
    const LocalTensor<float>& srcWork,
    const float* invArr,
    const float* hiArr,
    const float* loArr,
    uint32_t rows, uint32_t stride)
{
    const uint32_t n = rows * stride;
    const int32_t strideI = static_cast<int32_t>(stride);
    for (uint32_t r = 0; r < rows; ++r) {
        Axpy(srcWork[r * stride], dstAux[r * stride], hiArr[r], strideI);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < rows; ++r) {
        Axpy(srcWork[r * stride], dstAux[r * stride], loArr[r], strideI);
    }
    PipeBarrier<PIPE_V>();
    Muls(dstAux, dstAux, 0.5f, n);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < rows; ++r) {
        Axpy(dstAux[r * stride], srcWork[r * stride], invArr[r], strideI);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RHalfExactShortRowsAfterMuls(const LocalTensor<float>& dstAux,
                                                    const LocalTensor<float>& srcWork,
                                                    const float* invArr,
                                                    const float* hiArr,
                                                    const float* loArr,
                                                    uint32_t rows, uint32_t stride)
{
    const uint32_t n = rows * stride;
    PipeBarrier<PIPE_V>();
    Cast(dstAux, dstAux, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    if ((stride & 63U) == 0U) {
        const uint8_t r8 = static_cast<uint8_t>(stride / 64);
        SetVectorMask<float>(64);
        for (uint32_t r = 0; r < rows; ++r) {
            Axpy<float, float, false>(srcWork[r * stride], dstAux[r * stride], hiArr[r],
                                      64ULL, r8, {1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < rows; ++r) {
            Axpy<float, float, false>(srcWork[r * stride], dstAux[r * stride], loArr[r],
                                      64ULL, r8, {1, 1, 8, 8});
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        Muls(dstAux, dstAux, 0.5f, n);
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(64);
        for (uint32_t r = 0; r < rows; ++r) {
            Axpy<float, float, false>(dstAux[r * stride], srcWork[r * stride], invArr[r],
                                      64ULL, r8, {1, 1, 8, 8});
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        return;
    }
#endif
    RHalfExactShortRowsAfterMulsGeneral(dstAux, srcWork, invArr, hiArr, loArr, rows, stride);
}

__aicore__ inline __attribute__((noinline)) void RHalfExactShortRowsFallback(
    const LocalTensor<float>& dstAux,
    const LocalTensor<float>& srcWork,
    const float* scalesArr,
    uint32_t rows, uint32_t stride)
{
    for (uint32_t r = 0; r < rows; ++r) {
        const float scale = scalesArr[r];
        if (scale == 0.0f) {
            Duplicate(dstAux[r * stride], 0.0f, stride);
            PipeBarrier<PIPE_V>();
        } else {
            RHalfExactVec(dstAux[r * stride], srcWork[r * stride], stride, scale);
        }
    }
}

__aicore__ inline __attribute__((noinline)) void RHalfExactShortRowsFallbackToHalf(
    const LocalTensor<float>& aux,
    const LocalTensor<float>& work,
    const float* scalesArr,
    uint32_t rows, uint32_t stride)
{
    const uint32_t n = rows * stride;
    PipeBarrier<PIPE_V>();
    RHalfExactShortRowsFallback(aux, work, scalesArr, rows, stride);
    Mins(aux, aux, 127.0f, n);
    PipeBarrier<PIPE_V>();
    Maxs(aux, aux, -128.0f, n);
    PipeBarrier<PIPE_V>();
    Cast(aux, aux, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    auto exactHalf = work.template ReinterpretCast<half>();
    Cast(exactHalf, aux, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
}

template <bool outlineFallback = false>
__aicore__ inline void RHalfExactShortRows(const LocalTensor<float>& dstAux,
                                           const LocalTensor<float>& srcWork,
                                           const float* scalesArr,
                                           const float* invArr,
                                           const float* hiArr,
                                           const float* loArr,
                                           bool allFast,
                                           uint32_t rows, uint32_t stride)
{
    const uint32_t n = rows * stride;
    if (allFast) {
        const int32_t strideI = static_cast<int32_t>(stride);
        for (uint32_t r = 0; r < rows; ++r) {
            Muls(dstAux[r * stride], srcWork[r * stride], 2.0f * invArr[r], stride);
        }
        PipeBarrier<PIPE_V>();
        Cast(dstAux, dstAux, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < rows; ++r) {
            Axpy(srcWork[r * stride], dstAux[r * stride], hiArr[r], strideI);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < rows; ++r) {
            Axpy(srcWork[r * stride], dstAux[r * stride], loArr[r], strideI);
        }
        PipeBarrier<PIPE_V>();
        Muls(dstAux, dstAux, 0.5f, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < rows; ++r) {
            Axpy(dstAux[r * stride], srcWork[r * stride], invArr[r], strideI);
        }
        PipeBarrier<PIPE_V>();
        return;
    }
    if constexpr (outlineFallback) {
        RHalfExactShortRowsFallback(dstAux, srcWork, scalesArr, rows, stride);
        return;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        const float scale = scalesArr[r];
        if (scale == 0.0f) {
            Duplicate(dstAux[r * stride], 0.0f, stride);
            PipeBarrier<PIPE_V>();
        } else {
            RHalfExactVec(dstAux[r * stride], srcWork[r * stride], stride, scale);
        }
    }
}

__aicore__ inline float FastExactRoot(float argument, float estimate)
{
    SharedFloatBits a, y;
    a.f = argument;
    y.f = estimate;
    if (argument <= 0.0f || (a.u & 0x7f800000U) == 0x7f800000U) return estimate;
    uint32_t mantissa = a.u & 0x7fffffU;
    int32_t exponent = static_cast<int32_t>((a.u >> 23) & 255) - 127;
    if ((a.u & 0x7f800000U) != 0) {
        mantissa |= 0x800000U;
    } else {
        exponent = -126;
        while (mantissa < 0x800000U) { mantissa <<= 1; --exponent; }
    }
    if ((exponent & 1) != 0) { mantissa <<= 1; --exponent; }
    int32_t resultExponent = exponent / 2;
    uint64_t q = (y.u & 0x7fffffU) | 0x800000U;
    const int32_t shift = static_cast<int32_t>((y.u >> 23) & 255) - 127 - resultExponent;
    if (shift > 0) q <<= shift;
    else if (shift < 0) q >>= -shift;
    const uint64_t target = static_cast<uint64_t>(mantissa) << 23;
    while (q * q > target) --q;
    while ((q + 1) * (q + 1) <= target) ++q;
    if (target - q * q > q) ++q;
    if (q == 0x1000000ULL) { q >>= 1; ++resultExponent; }
    y.u = (static_cast<uint32_t>(resultExponent + 127) << 23) |
          (static_cast<uint32_t>(q) & 0x7fffffU);
    return y.f;
}

__aicore__ inline float FastExactQuotient(float numerator, float denominator, float estimate)
{
    SharedFloatBits a, b, y;
    a.f = numerator;
    b.f = denominator;
    y.f = estimate;
    if (numerator == 0.0f) return 0.0f;
    const uint32_t ae = (a.u >> 23) & 255;
    const uint32_t be = (b.u >> 23) & 255;
    if (ae == 0 || ae == 255 || be == 0 || be == 255 || numerator < 0.0f || denominator < 0.0f)
        return estimate;
    const uint64_t am = (a.u & 0x7fffffU) | 0x800000U;
    const uint64_t bm = (b.u & 0x7fffffU) | 0x800000U;
    int32_t exponent = static_cast<int32_t>(ae) - static_cast<int32_t>(be);
    const uint32_t numeratorShift = am < bm ? 24 : 23;
    if (am < bm) --exponent;
    if (exponent <= -127 || exponent >= 128) return estimate;
    uint64_t q = (y.u & 0x7fffffU) | 0x800000U;
    const int32_t shift = static_cast<int32_t>((y.u >> 23) & 255) - 127 - exponent;
    if (shift > 0) q <<= shift;
    else if (shift < 0) q >>= -shift;
    const uint64_t target = am << numeratorShift;
    uint64_t product = q * bm;
    while (product > target) { --q; product -= bm; }
    while (product + bm <= target) { ++q; product += bm; }
    const uint64_t twiceRemainder = 2 * (target - product);
    if (twiceRemainder > bm || (twiceRemainder == bm && (q & 1) != 0)) ++q;
    if (q == 0x1000000ULL) { q >>= 1; ++exponent; }
    y.u = (static_cast<uint32_t>(exponent + 127) << 23) | (static_cast<uint32_t>(q) & 0x7fffffU);
    return y.f;
}

__aicore__ inline float ScalarExactRstd(float sum, uint32_t hidden, float hiddenFloat, float invHidden, float epsilon)
{
    const float mean = ((hidden & (hidden - 1U)) == 0U)
        ? (sum * invHidden)
        : (sum / hiddenFloat);
    const float arg = mean + epsilon;
    SharedFloatBits b;
    b.f = arg;
    if (arg <= 0.0f) return 0.0f;
    if ((b.u & 0x7f800000U) == 0x7f800000U) return 0.0f;
    float argAdj = arg;
    float estScale = 1.0f;
    if (b.u < 0x01000000U) {
        argAdj = arg * 18446744073709551616.0f;
        estScale = 2.3283064365386963e-10f;
    } else if (b.u >= 0x7e000000U) {
        argAdj = arg * 5.421010862427522e-20f;
        estScale = 4294967296.0f;
    }
    SharedFloatBits a, r;
    a.f = argAdj;
    r.u = 0x5f375a86U - (a.u >> 1);
    float ry = r.f;
    const float halfArg = 0.5f * argAdj;
    ry = ry * (1.5f - (halfArg * ry) * ry);
    ry = ry * (1.5f - (halfArg * ry) * ry);
    ry = ry * (1.5f - (halfArg * ry) * ry);
    const float root = FastExactRoot(arg, (argAdj * ry) * estScale);
    return 1.0f / root;
}

__aicore__ inline __attribute__((noinline)) float ScalarExactRstdValFallback(
    float sum, uint32_t hidden, float hiddenFloat, float invHidden, float epsilon)
{
    return ScalarExactRstd(sum, hidden, hiddenFloat, invHidden, epsilon);
}

__aicore__ inline float FastExactRootNormal(float argument, float estimate)
{
    SharedFloatBits a, y;
    a.f = argument;
    y.f = estimate;
    uint32_t mantissa = (a.u & 0x7fffffU) | 0x800000U;
    int32_t exponent = static_cast<int32_t>((a.u >> 23) & 255U) - 127;
    if ((exponent & 1) != 0) { mantissa <<= 1; --exponent; }
    int32_t resultExponent = exponent >> 1;
    uint64_t q = (y.u & 0x7fffffU) | 0x800000U;
    const int32_t shift = static_cast<int32_t>((y.u >> 23) & 255U) - 127 - resultExponent;
    if (shift > 0) q <<= shift;
    else if (shift < 0) q >>= -shift;
    const uint64_t target = static_cast<uint64_t>(mantissa) << 23;
    uint64_t qq = q * q;
    while (qq > target) { qq -= (q << 1) - 1ULL; --q; }
    while (qq + (q << 1) + 1ULL <= target) { qq += (q << 1) + 1ULL; ++q; }
    if (target - qq > q) ++q;
    if (q == 0x1000000ULL) { q >>= 1; ++resultExponent; }
    y.u = (static_cast<uint32_t>(resultExponent + 127) << 23) |
          (static_cast<uint32_t>(q) & 0x7fffffU);
    return y.f;
}

__aicore__ inline float FastExactRstdFromSqrt(
    float total, float rtEst, uint32_t hidden, float hiddenFloat, float invHidden, float epsilon)
{
    if (IsFastRootVal(rtEst)) {
        const float mean = ((hidden & (hidden - 1U)) == 0U)
            ? (total * invHidden)
            : (total / hiddenFloat);
        const float arg = mean + epsilon;
        SharedFloatBits ab;
        ab.f = arg;
        if (ab.u >= 0x01000000U && ab.u < 0x7f000000U) {
            return 1.0f / FastExactRootNormal(arg, rtEst);
        }
    }
    return ScalarExactRstdValFallback(total, hidden, hiddenFloat, invHidden, epsilon);
}

__aicore__ inline float FastExactRstdScalar(
    float sum, uint32_t hidden, float hiddenFloat, float invHidden, float epsilon)
{
    const float mean = ((hidden & (hidden - 1U)) == 0U)
        ? (sum * invHidden)
        : (sum / hiddenFloat);
    const float arg = mean + epsilon;
    SharedFloatBits ab;
    ab.f = arg;
    if (ab.u >= 0x01000000U && ab.u < 0x7f000000U) {
        SharedFloatBits r;
        r.u = 0x5f375a86U - (ab.u >> 1);
        float ry = r.f;
        const float halfArg = 0.5f * arg;
        ry = ry * (1.5f - (halfArg * ry) * ry);
        ry = ry * (1.5f - (halfArg * ry) * ry);
        ry = ry * (1.5f - (halfArg * ry) * ry);
        return 1.0f / FastExactRootNormal(arg, arg * ry);
    }
    return ScalarExactRstdValFallback(sum, hidden, hiddenFloat, invHidden, epsilon);
}

template <typename T>
__aicore__ inline DataCopyExtParams MakeCopyExtT(uint32_t rows, uint32_t hidden)
{
    if ((hidden & 15U) == 0U) {
        return {1, static_cast<uint32_t>(rows * hidden * sizeof(T)), 0, 0, 0};
    }
    return {static_cast<uint16_t>(rows), static_cast<uint32_t>(hidden * sizeof(T)), 0, 0, 0};
}

__aicore__ inline DataCopyExtParams MakeCopyExtQ(uint32_t rows, uint32_t hidden)
{
    if ((hidden & 31U) == 0U) {
        return {1, rows * hidden, 0, 0, 0};
    }
    return {static_cast<uint16_t>(rows), hidden, 0, 0, 0};
}

__aicore__ inline void InitReduceGatherIdx(
    const LocalTensor<float>& idxBuf, uint32_t rows, event_t scalarToVec)
{
    auto idx4I = idxBuf[0].template ReinterpretCast<int32_t>();
    auto idx1I = idxBuf[128].template ReinterpretCast<int32_t>();
    idx4I.SetValue(0, 0);  idx4I.SetValue(1, 4);  idx4I.SetValue(2, 8);  idx4I.SetValue(3, 12);
    idx4I.SetValue(4, 64); idx4I.SetValue(5, 68); idx4I.SetValue(6, 72); idx4I.SetValue(7, 76);
    idx1I.SetValue(0, 0);  idx1I.SetValue(1, 16); idx1I.SetValue(2, 32); idx1I.SetValue(3, 48);
    idx1I.SetValue(4, 64); idx1I.SetValue(5, 80); idx1I.SetValue(6, 96); idx1I.SetValue(7, 112);
    SetFlag<HardEvent::S_V>(scalarToVec);
    WaitFlag<HardEvent::S_V>(scalarToVec);
    Adds(idx4I[8], idx4I[0], static_cast<int32_t>(128), 8);
    PipeBarrier<PIPE_V>();
    if (rows > 4U) {
        Adds(idx4I[16], idx4I[0], static_cast<int32_t>(256), 16);
        PipeBarrier<PIPE_V>();
    }
    if (rows > 8U) {
        Adds(idx4I[32], idx4I[0], static_cast<int32_t>(512), 32);
        Adds(idx1I[8], idx1I[0], static_cast<int32_t>(128), 8);
        PipeBarrier<PIPE_V>();
    }
    if (rows > 16U) {
        Adds(idx4I[64], idx4I[0], static_cast<int32_t>(1024), 64);
        Adds(idx1I[16], idx1I[0], static_cast<int32_t>(256), 16);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void ExactReduce16OnVec(
    const LocalTensor<float>& part,
    const LocalTensor<float>& work,
    const LocalTensor<float>& aux,
    const LocalTensor<float>& idxBuf,
    uint32_t rows, uint32_t workStride, uint32_t tailOff, uint32_t hidden,
    bool includeSub16, float invHidden, float epsilon)
{
    const uint32_t rows4 = rows * 4U;
    auto idx1I = idxBuf[128].template ReinterpretCast<int32_t>();
    auto idx4U = idxBuf[0].template ReinterpretCast<uint32_t>();
    auto idx1U = idxBuf[128].template ReinterpretCast<uint32_t>();
    auto q0 = aux[0];
#pragma clang loop unroll(disable)
    for (uint32_t k = 0U; k < 4U; ++k) {
        Gather(aux[k * 192U], part, idx4U, k * 16U, rows4);
    }
    if (includeSub16) {
        const uint8_t sRep = static_cast<uint8_t>(workStride >> 3);
        Adds(aux[1024], work[tailOff], 0.0f, static_cast<uint64_t>(16),
             static_cast<uint8_t>(rows), {1, 1, 2, sRep});
    }
    PipeBarrier<PIPE_V>();
    const uint32_t remQuads = includeSub16 ? ((hidden & 15U) >> 2) : 0U;
    const uint32_t remTail = includeSub16 ? (hidden & 3U) : 0U;
    if (remQuads != 0U) {
        auto tailBuf = aux[1024];
#pragma clang loop unroll(disable)
        for (uint32_t q = 0U; q < remQuads; ++q) {
            Gather(aux[1600U + q * 128U], tailBuf, idx4U, q * 16U, rows4);
        }
        PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
        for (uint32_t q = 0U; q < remQuads; ++q) {
            Add(q0, q0, aux[1600U + q * 128U], rows4);
            PipeBarrier<PIPE_V>();
        }
    }
    auto idxT = aux[1536].template ReinterpretCast<int32_t>();
    auto idxTU = aux[1536].template ReinterpretCast<uint32_t>();
    Add(q0, q0, aux[192U], rows4);
    if (remTail != 0U) Add(idxT, idx1I, idx1I, rows);
    PipeBarrier<PIPE_V>();
    Add(q0, q0, aux[384U], rows4);
    if (remTail != 0U) Add(idxT, idxT, idxT, rows);
    PipeBarrier<PIPE_V>();
    Add(q0, q0, aux[576U], rows4);
    if (remTail != 0U) Adds(idxT, idxT, static_cast<int32_t>((hidden & 12U) * 4U), rows);
    PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
    for (uint32_t k = 0U; k < 4U; ++k) {
        Gather(aux[768U + k * 64U], q0, idx1U, k * 4U, rows);
    }
    if (remTail != 0U) {
#pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < remTail; ++t) {
            Gather(aux[1600U + t * 64U], aux[1024], idxTU, t * 4U, rows);
        }
    }
    PipeBarrier<PIPE_V>();
    if (remTail != 0U) {
        Adds(part[0], aux[1600U], 0.0f, rows);
        PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
        for (uint32_t t = 1U; t < remTail; ++t) {
            Add(part[0], part[0], aux[1600U + t * 64U], rows);
            PipeBarrier<PIPE_V>();
        }
        Add(part[0], part[0], aux[768U], rows);
        PipeBarrier<PIPE_V>();
        Add(part[0], part[0], aux[832U], rows);
        PipeBarrier<PIPE_V>();
    } else {
        Add(part[0], aux[768U], aux[832U], rows);
        PipeBarrier<PIPE_V>();
    }
    Add(part[0], part[0], aux[896U], rows);
    PipeBarrier<PIPE_V>();
    Add(part[0], part[0], aux[960U], rows);
    PipeBarrier<PIPE_V>();
    Muls(part[32], part[0], invHidden, rows);
    PipeBarrier<PIPE_V>();
    Adds(part[32], part[32], epsilon, rows);
    PipeBarrier<PIPE_V>();
    Sqrt(part[32], part[32], rows);
}

__aicore__ inline void ExactReduce16OnVec(
    const LocalTensor<uint8_t>& raw,
    uint64_t offPartWork, uint64_t offAuxIdx, uint64_t dims,
    float invHidden, float epsilon)
{
    const uint32_t offPart = static_cast<uint32_t>(offPartWork);
    const uint32_t offWork = static_cast<uint32_t>(offPartWork >> 32);
    const uint32_t offAux = static_cast<uint32_t>(offAuxIdx);
    const uint32_t offIdx = static_cast<uint32_t>(offAuxIdx >> 32);
    const uint32_t rows = static_cast<uint32_t>(dims & 0xFFFFU);
    const uint32_t stride = static_cast<uint32_t>((dims >> 16) & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims >> 32) & 0xFFFFU);
    const bool includeSub16 = ((dims >> 48) & 1ULL) != 0ULL;
    ExactReduce16OnVec(
        raw[offPart].template ReinterpretCast<float>(),
        raw[offWork].template ReinterpretCast<float>(),
        raw[offAux].template ReinterpretCast<float>(),
        raw[offIdx].template ReinterpretCast<float>(),
        rows, stride, hidden & ~15U, hidden, includeSub16, invHidden, epsilon);
}

__aicore__ inline void VecMulBroadcastRows(
    const LocalTensor<float>& dst, const LocalTensor<float>& src,
    const LocalTensor<float>& vec, uint32_t rows, uint32_t stride)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    const uint8_t r8 = static_cast<uint8_t>(stride >> 6);
    const uint32_t tail = stride & 63U;
    if (r8 != 0U) {
        SetVectorMask<float>(64);
        for (uint32_t r = 0U; r < rows; ++r) {
            Mul<float, false>(dst[r * stride], src[r * stride], vec, 64ULL, r8, {1, 1, 1, 8, 8, 8});
        }
    }
    if (tail != 0U) {
        const uint32_t mainN = static_cast<uint32_t>(r8) << 6;
        SetVectorMask<float>(tail);
        for (uint32_t r = 0U; r < rows; ++r) {
            Mul<float, false>(dst[r * stride + mainN], src[r * stride + mainN], vec[mainN],
                              tail, 1, {1, 1, 1, 8, 8, 8});
        }
    }
    ResetMask();
#else
    for (uint32_t r = 0U; r < rows; ++r) {
        Mul(dst[r * stride], src[r * stride], vec, stride);
    }
#endif
}

__aicore__ inline void VecMulBroadcast2Rows(
    const LocalTensor<float>& dst0, const LocalTensor<float>& dst1,
    const LocalTensor<float>& src, const LocalTensor<float>& vec0, const LocalTensor<float>& vec1,
    uint32_t rows, uint32_t stride)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    const uint8_t r8 = static_cast<uint8_t>(stride >> 6);
    const uint32_t tail = stride & 63U;
    if (r8 != 0U) {
        SetVectorMask<float>(64);
        for (uint32_t r = 0U; r < rows; ++r) {
            const uint32_t off = r * stride;
            Mul<float, false>(dst0[off], src[off], vec0, 64ULL, r8, {1, 1, 1, 8, 8, 8});
            Mul<float, false>(dst1[off], src[off], vec1, 64ULL, r8, {1, 1, 1, 8, 8, 8});
        }
    }
    if (tail != 0U) {
        const uint32_t mainN = static_cast<uint32_t>(r8) << 6;
        SetVectorMask<float>(tail);
        for (uint32_t r = 0U; r < rows; ++r) {
            const uint32_t off = r * stride + mainN;
            Mul<float, false>(dst0[off], src[off], vec0[mainN], tail, 1, {1, 1, 1, 8, 8, 8});
            Mul<float, false>(dst1[off], src[off], vec1[mainN], tail, 1, {1, 1, 1, 8, 8, 8});
        }
    }
    ResetMask();
#else
    for (uint32_t r = 0U; r < rows; ++r) {
        Mul(dst0[r * stride], src[r * stride], vec0, stride);
        Mul(dst1[r * stride], src[r * stride], vec1, stride);
    }
#endif
}

__aicore__ inline void VecMulsRowFast(
    const LocalTensor<float>& dst, const LocalTensor<float>& src,
    float val, uint32_t rowOff, uint8_t r8, uint32_t tail)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    if (tail == 0U) {
        Muls<float, false>(dst[rowOff], src[rowOff], val, 64ULL, r8, {1, 1, 8, 8});
    } else {
        if (r8 != 0U) {
            SetVectorMask<float>(64);
            Muls<float, false>(dst[rowOff], src[rowOff], val, 64ULL, r8, {1, 1, 8, 8});
        }
        const uint32_t tOff = rowOff + (static_cast<uint32_t>(r8) << 6);
        SetVectorMask<float>(tail);
        Muls<float, false>(dst[tOff], src[tOff], val, tail, 1, {1, 1, 8, 8});
    }
#else
    const uint32_t stride = (static_cast<uint32_t>(r8) << 6) + tail;
    Muls(dst[rowOff], src[rowOff], val, stride);
#endif
}

__aicore__ inline float ExactReduce16Scalar(const LocalTensor<float>& part,
                                            const LocalTensor<float>& work,
                                            uint32_t rowIdx, uint32_t stride,
                                            uint32_t lastCount, bool includeSub16)
{
    const uint32_t base = rowIdx * 16;
    float lanes[4];
    lanes[0] = part.GetValue(base + 0);
    lanes[1] = part.GetValue(base + 1);
    lanes[2] = part.GetValue(base + 2);
    lanes[3] = part.GetValue(base + 3);
    if (includeSub16) {
        const uint32_t rowOff = rowIdx * stride;
        for (uint32_t k = lastCount / 16 * 4; k < lastCount / 4; ++k) {
            lanes[0] += work.GetValue(rowOff + k * 4 + 0);
            lanes[1] += work.GetValue(rowOff + k * 4 + 1);
            lanes[2] += work.GetValue(rowOff + k * 4 + 2);
            lanes[3] += work.GetValue(rowOff + k * 4 + 3);
        }
    }
    for (uint32_t block = 1; block < 4; ++block) {
        lanes[0] += part.GetValue(base + block * 4 + 0);
        lanes[1] += part.GetValue(base + block * 4 + 1);
        lanes[2] += part.GetValue(base + block * 4 + 2);
        lanes[3] += part.GetValue(base + block * 4 + 3);
    }
    float total = 0.0f;
    if (includeSub16) {
        const uint32_t rowOff = rowIdx * stride;
        for (uint32_t k = lastCount / 4 * 4; k < lastCount; ++k) {
            total += work.GetValue(rowOff + k);
        }
    }
    total += lanes[0];
    total += lanes[1];
    total += lanes[2];
    total += lanes[3];
    return total;
}

__aicore__ inline __attribute__((noinline)) float ExactReduce16ScalarRstdFallback(
    const LocalTensor<float>& part, const LocalTensor<float>& work,
    uint32_t rowIdx, uint32_t stride, uint32_t hidden,
    float hiddenFloat, float invHidden, float epsilon, bool includeSub16)
{
    const float total = ExactReduce16Scalar(part, work, rowIdx, stride, hidden, includeSub16);
    return ScalarExactRstd(total, hidden, hiddenFloat, invHidden, epsilon);
}

__aicore__ inline __attribute__((noinline)) float ExactReduce16ScalarRstdRaw(
    const LocalTensor<uint8_t>& raw,
    uint64_t offPartWork, uint64_t dims,
    float hiddenFloat, float invHidden, float epsilon)
{
    const uint32_t offPart = static_cast<uint32_t>(offPartWork);
    const uint32_t offWork = static_cast<uint32_t>(offPartWork >> 32);
    const uint32_t rowIdx = static_cast<uint32_t>(dims & 0xFFFFU);
    const uint32_t stride = static_cast<uint32_t>((dims >> 16) & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims >> 32) & 0xFFFFU);
    const bool includeSub16 = ((dims >> 48) & 1ULL) != 0ULL;
    auto part = raw[offPart].template ReinterpretCast<float>();
    auto work = raw[offWork].template ReinterpretCast<float>();
    const float total = ExactReduce16Scalar(part, work, rowIdx, stride, hidden, includeSub16);
    return ScalarExactRstd(total, hidden, hiddenFloat, invHidden, epsilon);
}

__aicore__ inline __attribute__((noinline)) void RHalfExactFallbackToHalfRaw(
    const LocalTensor<uint8_t>& raw,
    uint64_t offAuxWork,
    uint64_t offScStride,
    uint64_t dims)
{
    const uint32_t offAux = static_cast<uint32_t>(offAuxWork);
    const uint32_t offWork = static_cast<uint32_t>(offAuxWork >> 32);
    const uint32_t offScBase = static_cast<uint32_t>(offScStride);
    const uint32_t scLaneStride = static_cast<uint32_t>(offScStride >> 32);
    const uint32_t rows = static_cast<uint32_t>(dims & 0xFFFFU);
    const uint32_t origRows = static_cast<uint32_t>((dims >> 16) & 0xFFFFU);
    const uint32_t stride = static_cast<uint32_t>((dims >> 32) & 0xFFFFU);
    auto aux = raw[offAux].template ReinterpretCast<float>();
    auto work = raw[offWork].template ReinterpretCast<float>();
    auto outSc = raw[offScBase].template ReinterpretCast<float>();
    const uint32_t n = rows * stride;
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0U; r < rows; ++r) {
        const uint32_t scIdx = (r < origRows) ? r : (scLaneStride + (r - origRows));
        const float scale = outSc.GetValue(scIdx);
        if (scale == 0.0f) {
            Duplicate(aux[r * stride], 0.0f, stride);
            PipeBarrier<PIPE_V>();
        } else {
            RHalfExactVec(aux[r * stride], work[r * stride], stride, scale);
        }
    }
    Mins(aux, aux, 127.0f, n);
    PipeBarrier<PIPE_V>();
    Maxs(aux, aux, -128.0f, n);
    PipeBarrier<PIPE_V>();
    Cast(aux, aux, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    auto exactHalf = work.template ReinterpretCast<half>();
    Cast(exactHalf, aux, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline uint32_t BatchedReduceScratchFloats(uint32_t n, uint32_t batchRows, uint32_t stride)
{
    const uint32_t nPad = (n + 63U) & ~63U;
    const uint32_t sparseFloats = (nPad <= 1024U) ? 32U : (((nPad + 2047U) >> 11) << 6);
    const uint32_t base = (n / 64 * 2 + 7) / 8 * 8;
    const uint32_t chunks = stride / 64;
    const uint32_t rowPitch = (chunks + 7) / 8 * 8;
    const uint32_t tail = stride - chunks * 64;
    const uint32_t perRow = (rowPitch > 8 ? rowPitch : 8) + (tail != 0 ? 8 : 0);
    const uint32_t need = batchRows * perRow + ((batchRows + 7) / 8 * 8);
    uint32_t res = base > need ? base : need;
    if (sparseFloats > res) res = sparseFloats;
    return res > 40U ? res : 40U;
}

__aicore__ inline __attribute__((noinline)) bool BatchedCascadePartsWide(
    const LocalTensor<float>& part,
    const LocalTensor<float>& src,
    const LocalTensor<float>& aux,
    uint32_t rows, uint32_t stride, uint32_t hidden,
    uint32_t gpr, uint32_t tailBlocks)
{
    auto leaves = aux;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    SetVectorMask<float>(16);
    for (uint32_t r = 0; r < rows; ++r) {
        Add<float, false>(leaves[r * gpr * 16], src[r * stride], src[r * stride + 16],
                          static_cast<uint64_t>(16), static_cast<uint8_t>(gpr), {1, 1, 1, 2, 32, 32});
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t k = 2; k < 16; ++k) {
        for (uint32_t r = 0; r < rows; ++r) {
            Add<float, false>(leaves[r * gpr * 16], leaves[r * gpr * 16], src[r * stride + k * 16],
                              static_cast<uint64_t>(16), static_cast<uint8_t>(gpr), {1, 1, 1, 2, 2, 32});
        }
        PipeBarrier<PIPE_V>();
    }
    if (gpr == 1) {
        ResetMask();
        Adds(part, leaves, 0.0f, rows * 16);
        PipeBarrier<PIPE_V>();
    } else {
        const uint8_t repStride = static_cast<uint8_t>(2 * gpr);
        Add<float, false>(part, leaves[0], leaves[16], static_cast<uint64_t>(16),
                          static_cast<uint8_t>(rows), {1, 1, 1, 2, repStride, repStride});
        PipeBarrier<PIPE_V>();
        for (uint32_t g = 2; g < gpr; ++g) {
            Add<float, false>(part, part, leaves[g * 16], static_cast<uint64_t>(16),
                              static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, repStride});
            PipeBarrier<PIPE_V>();
        }
        ResetMask();
    }
#else
    for (uint32_t r = 0; r < rows; ++r) {
        Add(leaves[r * gpr * 16], src[r * stride], src[r * stride + 16],
            static_cast<uint64_t>(16), static_cast<uint8_t>(gpr), {1, 1, 1, 2, 32, 32});
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t k = 2; k < 16; ++k) {
        for (uint32_t r = 0; r < rows; ++r) {
            Add(leaves[r * gpr * 16], leaves[r * gpr * 16], src[r * stride + k * 16],
                static_cast<uint64_t>(16), static_cast<uint8_t>(gpr), {1, 1, 1, 2, 2, 32});
        }
        PipeBarrier<PIPE_V>();
    }
    if (gpr == 1) {
        Adds(part, leaves, 0.0f, rows * 16);
        PipeBarrier<PIPE_V>();
    } else {
        const uint8_t repStride = static_cast<uint8_t>(2 * gpr);
        Add(part, leaves[0], leaves[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(rows), {1, 1, 1, 2, repStride, repStride});
        PipeBarrier<PIPE_V>();
        for (uint32_t g = 2; g < gpr; ++g) {
            Add(part, part, leaves[g * 16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, repStride});
            PipeBarrier<PIPE_V>();
        }
    }
#endif
    if (tailBlocks == 1) {
        const uint32_t off = gpr * 256;
        for (uint32_t r = 0; r < rows; ++r) {
            Add(part[r * 16], src[r * stride + off], part[r * 16], 16);
        }
        PipeBarrier<PIPE_V>();
    } else if (tailBlocks > 1) {
        auto tailLeaf = aux;
        Duplicate(tailLeaf, 0.0f, rows * 16);
        PipeBarrier<PIPE_V>();
        for (uint32_t tb = 0; tb < tailBlocks; ++tb) {
            const uint32_t off = gpr * 256 + tb * 16;
            for (uint32_t r = 0; r < rows; ++r) {
                Add(tailLeaf[r * 16], tailLeaf[r * 16], src[r * stride + off], 16);
            }
            PipeBarrier<PIPE_V>();
        }
        Add(part, tailLeaf, part, rows * 16);
        PipeBarrier<PIPE_V>();
    }
    return (hidden % 16) != 0;
}

__aicore__ inline __attribute__((noinline)) bool BatchedCascadePartsSub256(
    const LocalTensor<float>& part,
    const LocalTensor<float>& src,
    uint32_t rows, uint32_t stride, uint32_t hidden,
    uint32_t tailBlocks)
{
    const uint8_t sRep = static_cast<uint8_t>(stride / 8);
    if (tailBlocks == 0) {
        Duplicate(part, 0.0f, rows * 16);
        PipeBarrier<PIPE_V>();
        return (hidden % 16) != 0;
    }
    if (tailBlocks == 1) {
        Adds(part, src[0], 0.0f, static_cast<uint64_t>(16), static_cast<uint8_t>(rows), {1, 1, 2, sRep});
        PipeBarrier<PIPE_V>();
        return (hidden % 16) != 0;
    }
    Add(part, src[0], src[16], static_cast<uint64_t>(16),
        static_cast<uint8_t>(rows), {1, 1, 1, 2, sRep, sRep});
    PipeBarrier<PIPE_V>();
    for (uint32_t tb = 2; tb < tailBlocks; ++tb) {
        Add(part, part, src[tb * 16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, sRep});
        PipeBarrier<PIPE_V>();
    }
    return (hidden % 16) != 0;
}

__aicore__ inline __attribute__((noinline)) bool BatchedCascadePartsMidGeneral(
    const LocalTensor<float>& part,
    const LocalTensor<float>& src,
    const LocalTensor<float>& aux,
    uint32_t rows, uint32_t stride, uint32_t hidden,
    uint32_t gpr, uint32_t tailBlocks)
{
    const uint8_t sRep = static_cast<uint8_t>(stride / 8);
    const BinaryRepeatParams initRep{1, 1, 1, 2, sRep, sRep};
    const BinaryRepeatParams accRep{1, 1, 1, 2, 2, sRep};
    auto leaves = aux;
    auto tailLeaf = aux[gpr * rows * 16];
    for (uint32_t g = 0; g < gpr; ++g) {
        Add(leaves[g * rows * 16], src[g * 256], src[g * 256 + 16],
            static_cast<uint64_t>(16), static_cast<uint8_t>(rows), initRep);
    }
    if (tailBlocks >= 2) {
        Add(tailLeaf, src[gpr * 256], src[gpr * 256 + 16],
            static_cast<uint64_t>(16), static_cast<uint8_t>(rows), initRep);
    } else if (tailBlocks == 1) {
        Adds(tailLeaf, src[gpr * 256], 0.0f, static_cast<uint64_t>(16),
             static_cast<uint8_t>(rows), {1, 1, 2, sRep});
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t k = 2; k < 16; ++k) {
        for (uint32_t g = 0; g < gpr; ++g) {
            Add(leaves[g * rows * 16], leaves[g * rows * 16], src[g * 256 + k * 16],
                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), accRep);
        }
        if (k < tailBlocks) {
            Add(tailLeaf, tailLeaf, src[gpr * 256 + k * 16],
                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), accRep);
        }
        PipeBarrier<PIPE_V>();
    }
    if (gpr == 1) {
        if (tailBlocks != 0) {
            Add(part, tailLeaf, leaves, rows * 16);
            PipeBarrier<PIPE_V>();
        } else {
            Adds(part, leaves, 0.0f, rows * 16);
            PipeBarrier<PIPE_V>();
        }
    } else {
        Add(part, leaves[0], leaves[rows * 16], rows * 16);
        PipeBarrier<PIPE_V>();
        for (uint32_t g = 2; g < gpr; ++g) {
            Add(part, part, leaves[g * rows * 16], rows * 16);
            PipeBarrier<PIPE_V>();
        }
        if (tailBlocks != 0) {
            Add(part, tailLeaf, part, rows * 16);
            PipeBarrier<PIPE_V>();
        }
    }
    return (hidden % 16) != 0;
}

template <bool outlineCold = false, bool inlineTail256 = true>
__aicore__ inline bool BatchedCascadeParts(const LocalTensor<float>& part,
                                           const LocalTensor<float>& src,
                                           const LocalTensor<float>& aux,
                                           uint32_t rows, uint32_t stride, uint32_t hidden)
{
    if (hidden % 256 == 0 && (rows * (hidden / 256)) <= 255) {
        const uint32_t gpr = hidden / 256;
        const uint32_t totalGroups = rows * gpr;
        auto leaves = (gpr == 1) ? part : aux;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        SetVectorMask<float>(16);
        Add<float, false>(leaves, src[0], src[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 2; k < 16; ++k) {
            Add<float, false>(leaves, leaves, src[k * 16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
            PipeBarrier<PIPE_V>();
        }
        if (gpr > 1) {
            const uint8_t repStride = static_cast<uint8_t>(2 * gpr);
            Add<float, false>(part, leaves[0], leaves[16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, repStride, repStride});
            PipeBarrier<PIPE_V>();
            for (uint32_t g = 2; g < gpr; ++g) {
                Add<float, false>(part, part, leaves[g * 16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, repStride});
                PipeBarrier<PIPE_V>();
            }
        }
        ResetMask();
#else
        Add(leaves, src[0], src[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 2; k < 16; ++k) {
            Add(leaves, leaves, src[k * 16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
            PipeBarrier<PIPE_V>();
        }
        if (gpr > 1) {
            const uint8_t repStride = static_cast<uint8_t>(2 * gpr);
            Add(part, leaves[0], leaves[16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, repStride, repStride});
            PipeBarrier<PIPE_V>();
            for (uint32_t g = 2; g < gpr; ++g) {
                Add(part, part, leaves[g * 16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, repStride});
                PipeBarrier<PIPE_V>();
            }
        }
#endif
        return false;
    }
    const uint32_t gpr = hidden / 256;
    const uint32_t tailBlocks = (hidden - gpr * 256) / 16;
    if (gpr != 0 && (stride / 8) <= 255) {
        const uint8_t sRep = static_cast<uint8_t>(stride / 8);
        if constexpr (outlineCold) {
            if (gpr == 1 && tailBlocks == 0) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                SetVectorMask<float>(16);
                Add<float, false>(part, src[0], src[16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, sRep, sRep});
                PipeBarrier<PIPE_V>();
                for (uint32_t k = 2; k < 16; ++k) {
                    Add<float, false>(part, part, src[k * 16], static_cast<uint64_t>(16),
                        static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, sRep});
                    PipeBarrier<PIPE_V>();
                }
                ResetMask();
#else
                Add(part, src[0], src[16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, sRep, sRep});
                PipeBarrier<PIPE_V>();
                for (uint32_t k = 2; k < 16; ++k) {
                    Add(part, part, src[k * 16], static_cast<uint64_t>(16),
                        static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, sRep});
                    PipeBarrier<PIPE_V>();
                }
#endif
                return (hidden % 16) != 0;
            }
            if constexpr (inlineTail256) {
                const uint32_t groupsPerRow = gpr + 1;
                const uint32_t totalGroups = rows * groupsPerRow;
                if (stride == groupsPerRow * 256 && tailBlocks >= 2 && totalGroups <= 255) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                    SetVectorMask<float>(16);
                    Add<float, false>(aux, src[0], src[16], static_cast<uint64_t>(16),
                        static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t k = 2; k < tailBlocks; ++k) {
                        Add<float, false>(aux, aux, src[k * 16], static_cast<uint64_t>(16),
                            static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
                        PipeBarrier<PIPE_V>();
                    }
                    const uint8_t lRep = static_cast<uint8_t>(2 * groupsPerRow);
                    const BinaryRepeatParams tailAccRep{1, 1, 1, lRep, lRep, sRep};
                    for (uint32_t k = tailBlocks; k < 16; ++k) {
                        for (uint32_t g = 0; g < gpr; ++g) {
                            Add<float, false>(aux[g * 16], aux[g * 16], src[g * 256 + k * 16],
                                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), tailAccRep);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    if (gpr == 1) {
                        Add<float, false>(part, aux[16], aux[0], static_cast<uint64_t>(16),
                            static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                        PipeBarrier<PIPE_V>();
                    } else {
                        Add<float, false>(part, aux[0], aux[16], static_cast<uint64_t>(16),
                            static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t g = 2; g < gpr; ++g) {
                            Add<float, false>(part, part, aux[g * 16], static_cast<uint64_t>(16),
                                static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, lRep});
                            PipeBarrier<PIPE_V>();
                        }
                        Add<float, false>(part, aux[gpr * 16], part, static_cast<uint64_t>(16),
                            static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, 2});
                        PipeBarrier<PIPE_V>();
                    }
                    ResetMask();
#else
                    Add(aux, src[0], src[16], static_cast<uint64_t>(16),
                        static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t k = 2; k < tailBlocks; ++k) {
                        Add(aux, aux, src[k * 16], static_cast<uint64_t>(16),
                            static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
                        PipeBarrier<PIPE_V>();
                    }
                    const uint8_t lRep = static_cast<uint8_t>(2 * groupsPerRow);
                    const BinaryRepeatParams tailAccRep{1, 1, 1, lRep, lRep, sRep};
                    for (uint32_t k = tailBlocks; k < 16; ++k) {
                        for (uint32_t g = 0; g < gpr; ++g) {
                            Add(aux[g * 16], aux[g * 16], src[g * 256 + k * 16],
                                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), tailAccRep);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    if (gpr == 1) {
                        Add(part, aux[16], aux[0], static_cast<uint64_t>(16),
                            static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                        PipeBarrier<PIPE_V>();
                    } else {
                        Add(part, aux[0], aux[16], static_cast<uint64_t>(16),
                            static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t g = 2; g < gpr; ++g) {
                            Add(part, part, aux[g * 16], static_cast<uint64_t>(16),
                                static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, lRep});
                            PipeBarrier<PIPE_V>();
                        }
                        Add(part, aux[gpr * 16], part, static_cast<uint64_t>(16),
                            static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, 2});
                        PipeBarrier<PIPE_V>();
                    }
#endif
                    return (hidden % 16) != 0;
                }
            }
            return BatchedCascadePartsMidGeneral(part, src, aux, rows, stride, hidden, gpr, tailBlocks);
        }
        const BinaryRepeatParams initRep{1, 1, 1, 2, sRep, sRep};
        const BinaryRepeatParams accRep{1, 1, 1, 2, 2, sRep};
        auto leaves = aux;
        auto tailLeaf = aux[gpr * rows * 16];
        for (uint32_t g = 0; g < gpr; ++g) {
            Add(leaves[g * rows * 16], src[g * 256], src[g * 256 + 16],
                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), initRep);
        }
        if (tailBlocks >= 2) {
            Add(tailLeaf, src[gpr * 256], src[gpr * 256 + 16],
                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), initRep);
        } else if (tailBlocks == 1) {
            Adds(tailLeaf, src[gpr * 256], 0.0f, static_cast<uint64_t>(16),
                 static_cast<uint8_t>(rows), {1, 1, 2, sRep});
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 2; k < 16; ++k) {
            for (uint32_t g = 0; g < gpr; ++g) {
                Add(leaves[g * rows * 16], leaves[g * rows * 16], src[g * 256 + k * 16],
                    static_cast<uint64_t>(16), static_cast<uint8_t>(rows), accRep);
            }
            if (k < tailBlocks) {
                Add(tailLeaf, tailLeaf, src[gpr * 256 + k * 16],
                    static_cast<uint64_t>(16), static_cast<uint8_t>(rows), accRep);
            }
            PipeBarrier<PIPE_V>();
        }
        if (gpr == 1) {
            if (tailBlocks != 0) {
                Add(part, tailLeaf, leaves, rows * 16);
                PipeBarrier<PIPE_V>();
            } else {
                Adds(part, leaves, 0.0f, rows * 16);
                PipeBarrier<PIPE_V>();
            }
        } else {
            Add(part, leaves[0], leaves[rows * 16], rows * 16);
            PipeBarrier<PIPE_V>();
            for (uint32_t g = 2; g < gpr; ++g) {
                Add(part, part, leaves[g * rows * 16], rows * 16);
                PipeBarrier<PIPE_V>();
            }
            if (tailBlocks != 0) {
                Add(part, tailLeaf, part, rows * 16);
                PipeBarrier<PIPE_V>();
            }
        }
        return (hidden % 16) != 0;
    }
    if (gpr != 0) {
        if constexpr (outlineCold) {
            return BatchedCascadePartsWide(part, src, aux, rows, stride, hidden, gpr, tailBlocks);
        }
        auto leaves = aux;
        for (uint32_t r = 0; r < rows; ++r) {
            Add(leaves[r * gpr * 16], src[r * stride], src[r * stride + 16],
                static_cast<uint64_t>(16), static_cast<uint8_t>(gpr), {1, 1, 1, 2, 32, 32});
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 2; k < 16; ++k) {
            for (uint32_t r = 0; r < rows; ++r) {
                Add(leaves[r * gpr * 16], leaves[r * gpr * 16], src[r * stride + k * 16],
                    static_cast<uint64_t>(16), static_cast<uint8_t>(gpr), {1, 1, 1, 2, 2, 32});
            }
            PipeBarrier<PIPE_V>();
        }
        if (gpr == 1) {
            Adds(part, leaves, 0.0f, rows * 16);
            PipeBarrier<PIPE_V>();
        } else {
            const uint8_t repStride = static_cast<uint8_t>(2 * gpr);
            Add(part, leaves[0], leaves[16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, repStride, repStride});
            PipeBarrier<PIPE_V>();
            for (uint32_t g = 2; g < gpr; ++g) {
                Add(part, part, leaves[g * 16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, repStride});
                PipeBarrier<PIPE_V>();
            }
        }
        if (tailBlocks != 0) {
            auto tailLeaf = aux;
            Duplicate(tailLeaf, 0.0f, rows * 16);
            PipeBarrier<PIPE_V>();
            for (uint32_t tb = 0; tb < tailBlocks; ++tb) {
                const uint32_t off = gpr * 256 + tb * 16;
                for (uint32_t r = 0; r < rows; ++r) {
                    Add(tailLeaf[r * 16], tailLeaf[r * 16], src[r * stride + off], 16);
                }
                PipeBarrier<PIPE_V>();
            }
            Add(part, tailLeaf, part, rows * 16);
            PipeBarrier<PIPE_V>();
        }
        return (hidden % 16) != 0;
    }
    if constexpr (outlineCold) {
        return BatchedCascadePartsSub256(part, src, rows, stride, hidden, tailBlocks);
    }
    const uint8_t sRep = static_cast<uint8_t>(stride / 8);
    if (tailBlocks == 0) {
        Duplicate(part, 0.0f, rows * 16);
        PipeBarrier<PIPE_V>();
        return (hidden % 16) != 0;
    }
    if (tailBlocks == 1) {
        Adds(part, src[0], 0.0f, static_cast<uint64_t>(16), static_cast<uint8_t>(rows), {1, 1, 2, sRep});
        PipeBarrier<PIPE_V>();
        return (hidden % 16) != 0;
    }
    Add(part, src[0], src[16], static_cast<uint64_t>(16),
        static_cast<uint8_t>(rows), {1, 1, 1, 2, sRep, sRep});
    PipeBarrier<PIPE_V>();
    for (uint32_t tb = 2; tb < tailBlocks; ++tb) {
        Add(part, part, src[tb * 16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, sRep});
        PipeBarrier<PIPE_V>();
    }
    return (hidden % 16) != 0;
}

__aicore__ inline __attribute__((noinline)) bool BatchedCascadePartsSub256Raw(
    const LocalTensor<uint8_t>& raw,
    uint64_t offPartSrc,
    uint64_t dims)
{
    const uint32_t offPart = static_cast<uint32_t>(offPartSrc);
    const uint32_t offSrc = static_cast<uint32_t>(offPartSrc >> 32);
    const uint32_t rows = static_cast<uint32_t>(dims & 0xFFFFU);
    const uint32_t stride = static_cast<uint32_t>((dims >> 16) & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims >> 32) & 0xFFFFU);
    const uint32_t tailBlocks = (hidden >> 4) & 15U;
    auto part = raw[offPart].template ReinterpretCast<float>();
    auto src = raw[offSrc].template ReinterpretCast<float>();
    const uint8_t sRep = static_cast<uint8_t>(stride >> 3);
    if (tailBlocks == 0U) {
        Duplicate(part, 0.0f, rows * 16U);
        PipeBarrier<PIPE_V>();
        return (hidden & 15U) != 0U;
    }
    if (tailBlocks == 1U) {
        Adds(part, src[0], 0.0f, static_cast<uint64_t>(16), static_cast<uint8_t>(rows), {1, 1, 2, sRep});
        PipeBarrier<PIPE_V>();
        return (hidden & 15U) != 0U;
    }
    Add(part, src[0], src[16], static_cast<uint64_t>(16),
        static_cast<uint8_t>(rows), {1, 1, 1, 2, sRep, sRep});
    PipeBarrier<PIPE_V>();
    for (uint32_t tb = 2U; tb < tailBlocks; ++tb) {
        Add(part, part, src[tb * 16U], static_cast<uint64_t>(16),
            static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, sRep});
        PipeBarrier<PIPE_V>();
    }
    return (hidden & 15U) != 0U;
}

__aicore__ inline __attribute__((noinline)) bool BatchedCascadePartsMidGeneralRaw(
    const LocalTensor<uint8_t>& raw,
    uint64_t offPartSrc,
    uint32_t offAux,
    uint64_t dims)
{
    const uint32_t offPart = static_cast<uint32_t>(offPartSrc);
    const uint32_t offSrc = static_cast<uint32_t>(offPartSrc >> 32);
    const uint32_t rows = static_cast<uint32_t>(dims & 0xFFFFU);
    const uint32_t stride = static_cast<uint32_t>((dims >> 16) & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims >> 32) & 0xFFFFU);
    const uint32_t gpr = hidden >> 8;
    const uint32_t tailBlocks = (hidden - (gpr << 8)) >> 4;
    auto part = raw[offPart].template ReinterpretCast<float>();
    auto src = raw[offSrc].template ReinterpretCast<float>();
    auto aux = raw[offAux].template ReinterpretCast<float>();
    const uint8_t sRep = static_cast<uint8_t>(stride >> 3);
    const BinaryRepeatParams initRep{1, 1, 1, 2, sRep, sRep};
    const BinaryRepeatParams accRep{1, 1, 1, 2, 2, sRep};
    auto leaves = aux;
    auto tailLeaf = aux[gpr * rows * 16U];
    for (uint32_t g = 0U; g < gpr; ++g) {
        Add(leaves[g * rows * 16U], src[g * 256U], src[g * 256U + 16U],
            static_cast<uint64_t>(16), static_cast<uint8_t>(rows), initRep);
    }
    if (tailBlocks >= 2U) {
        Add(tailLeaf, src[gpr * 256U], src[gpr * 256U + 16U],
            static_cast<uint64_t>(16), static_cast<uint8_t>(rows), initRep);
    } else if (tailBlocks == 1U) {
        Adds(tailLeaf, src[gpr * 256U], 0.0f, static_cast<uint64_t>(16),
             static_cast<uint8_t>(rows), {1, 1, 2, sRep});
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t k = 2U; k < 16U; ++k) {
        for (uint32_t g = 0U; g < gpr; ++g) {
            Add(leaves[g * rows * 16U], leaves[g * rows * 16U], src[g * 256U + k * 16U],
                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), accRep);
        }
        if (k < tailBlocks) {
            Add(tailLeaf, tailLeaf, src[gpr * 256U + k * 16U],
                static_cast<uint64_t>(16), static_cast<uint8_t>(rows), accRep);
        }
        PipeBarrier<PIPE_V>();
    }
    if (gpr == 1U) {
        if (tailBlocks != 0U) {
            Add(part, tailLeaf, leaves, rows * 16U);
            PipeBarrier<PIPE_V>();
        } else {
            Adds(part, leaves, 0.0f, rows * 16U);
            PipeBarrier<PIPE_V>();
        }
    } else {
        Add(part, leaves[0], leaves[rows * 16U], rows * 16U);
        PipeBarrier<PIPE_V>();
        for (uint32_t g = 2U; g < gpr; ++g) {
            Add(part, part, leaves[g * rows * 16U], rows * 16U);
            PipeBarrier<PIPE_V>();
        }
        if (tailBlocks != 0U) {
            Add(part, tailLeaf, part, rows * 16U);
            PipeBarrier<PIPE_V>();
        }
    }
    return (hidden & 15U) != 0U;
}

template <bool inlineTail256 = true>
__aicore__ inline bool BatchedCascadePartsRaw(
    const LocalTensor<uint8_t>& raw,
    uint32_t offPart, uint32_t offSrc, uint32_t offAux,
    uint32_t rows, uint32_t stride, uint32_t hidden)
{
    auto part = raw[offPart].template ReinterpretCast<float>();
    auto src = raw[offSrc].template ReinterpretCast<float>();
    auto aux = raw[offAux].template ReinterpretCast<float>();
    if ((hidden & 255U) == 0U && (rows * (hidden >> 8)) <= 255U) {
        const uint32_t gpr = hidden >> 8;
        const uint32_t totalGroups = rows * gpr;
        auto leaves = (gpr == 1U) ? part : aux;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        SetVectorMask<float>(16);
        Add<float, false>(leaves, src[0], src[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
        PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
        for (uint32_t k = 2U; k < 16U; ++k) {
            Add<float, false>(leaves, leaves, src[k * 16U], static_cast<uint64_t>(16),
                static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
            PipeBarrier<PIPE_V>();
        }
        if (gpr > 1U) {
            const uint8_t repStride = static_cast<uint8_t>(2U * gpr);
            Add<float, false>(part, leaves[0], leaves[16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, repStride, repStride});
            PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
            for (uint32_t g = 2U; g < gpr; ++g) {
                Add<float, false>(part, part, leaves[g * 16U], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, repStride});
                PipeBarrier<PIPE_V>();
            }
        }
        ResetMask();
#else
        Add(leaves, src[0], src[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 2U; k < 16U; ++k) {
            Add(leaves, leaves, src[k * 16U], static_cast<uint64_t>(16),
                static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
            PipeBarrier<PIPE_V>();
        }
        if (gpr > 1U) {
            const uint8_t repStride = static_cast<uint8_t>(2U * gpr);
            Add(part, leaves[0], leaves[16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, repStride, repStride});
            PipeBarrier<PIPE_V>();
            for (uint32_t g = 2U; g < gpr; ++g) {
                Add(part, part, leaves[g * 16U], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, repStride});
                PipeBarrier<PIPE_V>();
            }
        }
#endif
        return false;
    }
    const uint32_t gpr = hidden >> 8;
    const uint32_t tailBlocks = (hidden - (gpr << 8)) >> 4;
    const uint64_t offPS = static_cast<uint64_t>(offPart) | (static_cast<uint64_t>(offSrc) << 32);
    const uint64_t dims = static_cast<uint64_t>(rows) |
                          (static_cast<uint64_t>(stride) << 16) |
                          (static_cast<uint64_t>(hidden) << 32);
    if (gpr == 0U) {
        return BatchedCascadePartsSub256Raw(raw, offPS, dims);
    }
    const uint8_t sRep = static_cast<uint8_t>(stride >> 3);
    if (gpr == 1U && tailBlocks == 0U) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        SetVectorMask<float>(16);
        Add<float, false>(part, src[0], src[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(rows), {1, 1, 1, 2, sRep, sRep});
        PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
        for (uint32_t k = 2U; k < 16U; ++k) {
            Add<float, false>(part, part, src[k * 16U], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, sRep});
            PipeBarrier<PIPE_V>();
        }
        ResetMask();
#else
        Add(part, src[0], src[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(rows), {1, 1, 1, 2, sRep, sRep});
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 2U; k < 16U; ++k) {
            Add(part, part, src[k * 16U], static_cast<uint64_t>(16),
                static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, sRep});
            PipeBarrier<PIPE_V>();
        }
#endif
        return (hidden & 15U) != 0U;
    }
    if constexpr (inlineTail256) {
        const uint32_t groupsPerRow = gpr + 1U;
        const uint32_t totalGroups = rows * groupsPerRow;
        if (stride == groupsPerRow * 256U && tailBlocks >= 2U && totalGroups <= 255U) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
            SetVectorMask<float>(16);
            Add<float, false>(aux, src[0], src[16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
            PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
            for (uint32_t k = 2U; k < tailBlocks; ++k) {
                Add<float, false>(aux, aux, src[k * 16U], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
                PipeBarrier<PIPE_V>();
            }
            const uint8_t lRep = static_cast<uint8_t>(2U * groupsPerRow);
            const BinaryRepeatParams tailAccRep{1, 1, 1, lRep, lRep, sRep};
#pragma clang loop unroll(disable)
            for (uint32_t k = tailBlocks; k < 16U; ++k) {
#pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < gpr; ++g) {
                    Add<float, false>(aux[g * 16U], aux[g * 16U], src[g * 256U + k * 16U],
                        static_cast<uint64_t>(16), static_cast<uint8_t>(rows), tailAccRep);
                }
                PipeBarrier<PIPE_V>();
            }
            if (gpr == 1U) {
                Add<float, false>(part, aux[16], aux[0], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                PipeBarrier<PIPE_V>();
            } else {
                Add<float, false>(part, aux[0], aux[16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
                for (uint32_t g = 2U; g < gpr; ++g) {
                    Add<float, false>(part, part, aux[g * 16U], static_cast<uint64_t>(16),
                        static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, lRep});
                    PipeBarrier<PIPE_V>();
                }
                Add<float, false>(part, aux[gpr * 16U], part, static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, 2});
                PipeBarrier<PIPE_V>();
            }
            ResetMask();
#else
            Add(aux, src[0], src[16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 32, 32});
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 2U; k < tailBlocks; ++k) {
                Add(aux, aux, src[k * 16U], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(totalGroups), {1, 1, 1, 2, 2, 32});
                PipeBarrier<PIPE_V>();
            }
            const uint8_t lRep = static_cast<uint8_t>(2U * groupsPerRow);
            const BinaryRepeatParams tailAccRep{1, 1, 1, lRep, lRep, sRep};
            for (uint32_t k = tailBlocks; k < 16U; ++k) {
                for (uint32_t g = 0U; g < gpr; ++g) {
                    Add(aux[g * 16U], aux[g * 16U], src[g * 256U + k * 16U],
                        static_cast<uint64_t>(16), static_cast<uint8_t>(rows), tailAccRep);
                }
                PipeBarrier<PIPE_V>();
            }
            if (gpr == 1U) {
                Add(part, aux[16], aux[0], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                PipeBarrier<PIPE_V>();
            } else {
                Add(part, aux[0], aux[16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, lRep});
                PipeBarrier<PIPE_V>();
                for (uint32_t g = 2U; g < gpr; ++g) {
                    Add(part, part, aux[g * 16U], static_cast<uint64_t>(16),
                        static_cast<uint8_t>(rows), {1, 1, 1, 2, 2, lRep});
                    PipeBarrier<PIPE_V>();
                }
                Add(part, aux[gpr * 16U], part, static_cast<uint64_t>(16),
                    static_cast<uint8_t>(rows), {1, 1, 1, 2, lRep, 2});
                PipeBarrier<PIPE_V>();
            }
#endif
            return (hidden & 15U) != 0U;
        }
    }
    return BatchedCascadePartsMidGeneralRaw(raw, offPS, offAux, dims);
}

__aicore__ inline void AccumulateCascade1D(const LocalTensor<float>& cascade,
                                           const LocalTensor<float>& aux,
                                           const LocalTensor<float>& work,
                                           uint32_t count,
                                           uint64_t& leafCount)
{
    const uint32_t groups = count / 256;
    if (groups != 0) {
        auto leaves = aux;
        Add(leaves, work[0], work[16], static_cast<uint64_t>(16),
            static_cast<uint8_t>(groups), {1, 1, 1, 2, 32, 32});
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 2; k < 16; ++k) {
            Add(leaves, leaves, work[k * 16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(groups), {1, 1, 1, 2, 2, 32});
            PipeBarrier<PIPE_V>();
        }
        uint32_t g = 0;
        while (g + 32 <= groups && (leafCount % 16) == 0) {
            auto blk = aux[groups * 16];
            Add(blk, leaves[g * 16], leaves[(g + 1) * 16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(2), {1, 1, 1, 2, 32, 32});
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 2; k < 16; ++k) {
                Add(blk, blk, leaves[(g + k) * 16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(2), {1, 1, 1, 2, 2, 32});
                PipeBarrier<PIPE_V>();
            }
            Add(cascade[32], cascade[32], blk[0], 16);
            PipeBarrier<PIPE_V>();
            leafCount += 16;
            if (leafCount % 256 == 0) {
                Add(cascade[48], cascade[48], cascade[32], 16);
                PipeBarrier<PIPE_V>();
                Duplicate(cascade[32], 0.0f, 16);
                PipeBarrier<PIPE_V>();
            }
            Add(cascade[32], cascade[32], blk[16], 16);
            PipeBarrier<PIPE_V>();
            leafCount += 16;
            if (leafCount % 256 == 0) {
                Add(cascade[48], cascade[48], cascade[32], 16);
                PipeBarrier<PIPE_V>();
                Duplicate(cascade[32], 0.0f, 16);
                PipeBarrier<PIPE_V>();
            }
            g += 32;
        }
        if (g + 18 <= groups && (leafCount % 16) == 0) {
            const uint32_t tailG = groups - (g + 16); // in [2..15]
            auto blk = aux[groups * 16];
            Add(blk, leaves[g * 16], leaves[(g + 1) * 16], static_cast<uint64_t>(16),
                static_cast<uint8_t>(2), {1, 1, 1, 2, 32, 32});
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 2; k < tailG; ++k) {
                Add(blk, blk, leaves[(g + k) * 16], static_cast<uint64_t>(16),
                    static_cast<uint8_t>(2), {1, 1, 1, 2, 2, 32});
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t k = tailG; k < 16; ++k) {
                Add(blk[0], blk[0], leaves[(g + k) * 16], 16);
                PipeBarrier<PIPE_V>();
            }
            Add(cascade[32], cascade[32], blk[0], 16);
            Adds(cascade[16], blk[16], 0.0f, 16);
            PipeBarrier<PIPE_V>();
            leafCount += 16;
            if (leafCount % 256 == 0) {
                Add(cascade[48], cascade[48], cascade[32], 16);
                PipeBarrier<PIPE_V>();
                Duplicate(cascade[32], 0.0f, 16);
                PipeBarrier<PIPE_V>();
            }
            leafCount += tailG;
            g = groups;
        }
        for (; g < groups; ++g) {
            Add(cascade[16], cascade[16], leaves[g * 16], 16);
            PipeBarrier<PIPE_V>();
            ++leafCount;
            if (leafCount % 16 == 0) {
                Add(cascade[32], cascade[32], cascade[16], 16);
                PipeBarrier<PIPE_V>();
                Duplicate(cascade[16], 0.0f, 16);
                PipeBarrier<PIPE_V>();
                if (leafCount % 256 == 0) {
                    Add(cascade[48], cascade[48], cascade[32], 16);
                    PipeBarrier<PIPE_V>();
                    Duplicate(cascade[32], 0.0f, 16);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    }
    for (uint32_t k = groups * 16; k < count / 16; ++k) {
        Add(cascade[0], cascade[0], work[k * 16], 16);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void FinishCascadeLevels1D(const LocalTensor<float>& cascade, uint64_t leafCount)
{
    if (leafCount >= 16) {
        Add(cascade[0], cascade[0], cascade[16], 16);
        PipeBarrier<PIPE_V>();
        Add(cascade[0], cascade[0], cascade[32], 16);
        PipeBarrier<PIPE_V>();
        if (leafCount >= 256) {
            Add(cascade[0], cascade[0], cascade[48], 16);
            PipeBarrier<PIPE_V>();
        }
    } else if (leafCount > 0) {
        Add(cascade[0], cascade[0], cascade[16], 16);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void FastReduceMax1D(const LocalTensor<float>& dst,
                                       const LocalTensor<float>& src,
                                       const LocalTensor<float>& tmp,
                                       uint32_t count)
{
    if (count <= 64) {
        WholeReduceMax(dst, src, static_cast<int32_t>(count), 1, 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
    const uint32_t chunks = count / 64;
    const uint32_t tail = count - chunks * 64;
    const uint32_t tailOff = (chunks + 7) / 8 * 8;
    WholeReduceMax(tmp, src, 64, static_cast<int32_t>(chunks), 1, 1, 8,
                   ReduceOrder::ORDER_ONLY_VALUE);
    if (tail != 0) {
        WholeReduceMax(tmp[tailOff], src[chunks * 64], static_cast<int32_t>(tail), 1, 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
    }
    PipeBarrier<PIPE_V>();
    if (chunks <= 64) {
        WholeReduceMax(dst, tmp, static_cast<int32_t>(chunks), 1, 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        const uint32_t p2Off = tailOff + 8;
        WholeReduceMax(dst, tmp, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(tmp[p2Off], tmp[64], static_cast<int32_t>(chunks - 64), 1, 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(dst, dst, tmp[p2Off], 8);
    }
    if (tail != 0) {
        PipeBarrier<PIPE_V>();
        Max(dst, dst, tmp[tailOff], 8);
    }
}

__aicore__ inline __attribute__((noinline)) void BatchedReduceMaxGeneral(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& src,
    const LocalTensor<float>& tmp,
    uint32_t rows, uint32_t stride, uint32_t hidden)
{
    if (stride <= 64) {
        WholeReduceMax(dst, src, static_cast<int32_t>(hidden), static_cast<int32_t>(rows),
                       1, 1, static_cast<int32_t>(stride / 8), ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
    const uint32_t chunks = stride / 64;
    const uint32_t tail = stride - chunks * 64;
    const uint32_t rowPitch = (chunks + 7) / 8 * 8;
    const uint32_t tailBase = rows * rowPitch;
    for (uint32_t r = 0; r < rows; ++r) {
        WholeReduceMax(tmp[r * rowPitch], src[r * stride], 64, static_cast<int32_t>(chunks), 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        if (tail != 0) {
            WholeReduceMax(tmp[tailBase + r * 8], src[r * stride + chunks * 64],
                           static_cast<int32_t>(tail), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
    }
    PipeBarrier<PIPE_V>();
    WholeReduceMax(dst, tmp, static_cast<int32_t>(chunks), static_cast<int32_t>(rows),
                   1, 1, static_cast<int32_t>(rowPitch / 8), ReduceOrder::ORDER_ONLY_VALUE);
    if (tail != 0) {
        auto tailPacked = tmp[tailBase + rows * 8];
        WholeReduceMax(tailPacked, tmp[tailBase], 1, static_cast<int32_t>(rows), 1, 1, 1,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(dst, dst, tailPacked, (rows + 7) / 8 * 8);
    }
}

template <bool outlineCold = false, uint32_t kFoldMode = 0U>
__aicore__ inline void BatchedReduceMax(const LocalTensor<float>& dst,
                                        const LocalTensor<float>& src,
                                        const LocalTensor<float>& tmp,
                                        uint32_t rows, uint32_t stride, uint32_t hidden)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    if constexpr (kFoldMode == 1U) {
        const uint32_t basePow = (stride >= 1024U) ? 1024U : ((stride >= 512U) ? 512U : ((stride >= 256U) ? 256U : 0U));
        if (basePow != 0U && stride < basePow + 64U && (stride / 8U) <= 255U && rows <= 255U) {
            const uint8_t sRep = static_cast<uint8_t>(stride / 8U);
            const uint8_t r8 = static_cast<uint8_t>(rows);
            const BinaryRepeatParams rep{1, 1, 1, sRep, sRep, sRep};
            if (hidden > basePow) {
                Max(src[0U], src[0U], src[basePow], static_cast<uint64_t>(hidden - basePow), r8, rep);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<float>(64);
#pragma clang loop unroll(disable)
            for (uint32_t half = basePow >> 1; half >= 128U; half >>= 1) {
                const uint32_t cnt = half >> 6;
                const uint32_t mask = cnt - 1U;
#pragma clang loop unroll(disable)
                for (uint32_t c = 0U; c < cnt; ++c) {
                    Max<float, false>(src[c * 64U], src[c * 64U],
                                      src[half + ((c + 1U) & mask) * 64U], 64ULL, r8, rep);
                }
                PipeBarrier<PIPE_V>();
            }
            Max<float, false>(src[0U], src[0U], src[64U], 64ULL, r8, rep);
            ResetMask();
            PipeBarrier<PIPE_V>();
            WholeReduceMax(dst, src, 64, static_cast<int32_t>(rows), 1, 1,
                           static_cast<int32_t>(sRep), ReduceOrder::ORDER_ONLY_VALUE);
            return;
        }
    } else if constexpr (kFoldMode == 2U) {
        if (stride >= 2048U && stride <= 2112U && rows <= 255U) {
            const uint32_t tail = stride - 2048U;
            if (tail != 0U) {
                for (uint32_t r = 0U; r < rows; ++r) {
                    Max(src[r * stride], src[r * stride], src[r * stride + 2048U], tail);
                }
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<float>(64);
            for (uint32_t half = 1024U; half >= 256U; half >>= 1) {
                const uint8_t mainRep = static_cast<uint8_t>((half >> 6) - 1U);
                for (uint32_t r = 0U; r < rows; ++r) {
                    const uint32_t b = r * stride;
                    Max<float, false>(src[b], src[b], src[b + half + 64U], 64ULL, mainRep, {1, 1, 1, 8, 8, 8});
                    Max<float, false>(src[b + half - 64U], src[b + half - 64U], src[b + half], 64ULL, 1, {1, 1, 1, 8, 8, 8});
                }
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t r = 0U; r < rows; ++r) {
                const uint32_t b = r * stride;
                Max<float, false>(src[b], src[b], src[b + 192U], 64ULL, 1, {1, 1, 1, 8, 8, 8});
                Max<float, false>(src[b + 64U], src[b + 64U], src[b + 128U], 64ULL, 1, {1, 1, 1, 8, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0U; r < rows; ++r) {
                const uint32_t b = r * stride;
                Max<float, false>(tmp[r * 64U], src[b], src[b + 64U], 64ULL, 1, {1, 1, 1, 8, 8, 8});
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
            WholeReduceMax(dst, tmp, 64, static_cast<int32_t>(rows), 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            return;
        }
    }
#endif
    if constexpr (!outlineCold) {
        if (stride <= 64) {
            WholeReduceMax(dst, src, static_cast<int32_t>(hidden), static_cast<int32_t>(rows),
                           1, 1, static_cast<int32_t>(stride / 8), ReduceOrder::ORDER_ONLY_VALUE);
            return;
        }
    }
    const uint32_t chunks = stride / 64;
    if constexpr (kFoldMode != 1U) {
        if ((stride >= 512) && (stride % 512 == 0) && (stride <= 4096) && (rows * chunks <= 255)) {
            WholeReduceMax(tmp, src, 64, static_cast<int32_t>(rows * chunks), 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(dst, tmp, static_cast<int32_t>(chunks), static_cast<int32_t>(rows),
                           1, 1, static_cast<int32_t>(chunks / 8), ReduceOrder::ORDER_ONLY_VALUE);
            return;
        }
    }
    if constexpr (outlineCold) {
        BatchedReduceMaxGeneral(dst, src, tmp, rows, stride, hidden);
        return;
    }
    const uint32_t tail = stride - chunks * 64;
    const uint32_t rowPitch = (chunks + 7) / 8 * 8;
    const uint32_t tailBase = rows * rowPitch;
    for (uint32_t r = 0; r < rows; ++r) {
        WholeReduceMax(tmp[r * rowPitch], src[r * stride], 64, static_cast<int32_t>(chunks), 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        if (tail != 0) {
            WholeReduceMax(tmp[tailBase + r * 8], src[r * stride + chunks * 64],
                           static_cast<int32_t>(tail), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
    }
    PipeBarrier<PIPE_V>();
    WholeReduceMax(dst, tmp, static_cast<int32_t>(chunks), static_cast<int32_t>(rows),
                   1, 1, static_cast<int32_t>(rowPitch / 8), ReduceOrder::ORDER_ONLY_VALUE);
    if (tail != 0) {
        auto tailPacked = tmp[tailBase + rows * 8];
        WholeReduceMax(tailPacked, tmp[tailBase], 1, static_cast<int32_t>(rows), 1, 1, 1,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(dst, dst, tailPacked, (rows + 7) / 8 * 8);
    }
}

__aicore__ inline __attribute__((noinline)) void BatchedReduceMaxGeneralRaw(
    const LocalTensor<uint8_t>& raw,
    uint64_t offDstSrc,
    uint32_t offTmp,
    uint64_t dims)
{
    const uint32_t offDst = static_cast<uint32_t>(offDstSrc);
    const uint32_t offSrc = static_cast<uint32_t>(offDstSrc >> 32);
    const uint32_t rows = static_cast<uint32_t>(dims & 0xFFFFU);
    const uint32_t stride = static_cast<uint32_t>((dims >> 16) & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims >> 32) & 0xFFFFU);
    auto dst = raw[offDst].template ReinterpretCast<float>();
    auto src = raw[offSrc].template ReinterpretCast<float>();
    auto tmp = raw[offTmp].template ReinterpretCast<float>();
    if (stride <= 64U) {
        WholeReduceMax(dst, src, static_cast<int32_t>(hidden), static_cast<int32_t>(rows),
                       1, 1, static_cast<int32_t>(stride >> 3), ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
    const uint32_t chunks = stride >> 6;
    const uint32_t tail = stride - (chunks << 6);
    const uint32_t rowPitch = (chunks + 7U) & ~7U;
    const uint32_t tailBase = rows * rowPitch;
    for (uint32_t r = 0U; r < rows; ++r) {
        WholeReduceMax(tmp[r * rowPitch], src[r * stride], 64, static_cast<int32_t>(chunks), 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        if (tail != 0U) {
            WholeReduceMax(tmp[tailBase + r * 8U], src[r * stride + (chunks << 6)],
                           static_cast<int32_t>(tail), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
    }
    PipeBarrier<PIPE_V>();
    WholeReduceMax(dst, tmp, static_cast<int32_t>(chunks), static_cast<int32_t>(rows),
                   1, 1, static_cast<int32_t>(rowPitch >> 3), ReduceOrder::ORDER_ONLY_VALUE);
    if (tail != 0U) {
        auto tailPacked = tmp[tailBase + rows * 8U];
        WholeReduceMax(tailPacked, tmp[tailBase], 1, static_cast<int32_t>(rows), 1, 1, 1,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(dst, dst, tailPacked, (rows + 7U) & ~7U);
    }
}

__aicore__ inline void BatchedReduceMaxRaw(
    const LocalTensor<uint8_t>& raw,
    uint32_t offDst, uint32_t offSrc, uint32_t offTmp,
    uint32_t rows, uint32_t stride, uint32_t hidden)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    const uint32_t basePow = (stride >= 1024U) ? 1024U : ((stride >= 512U) ? 512U : ((stride >= 256U) ? 256U : 0U));
    if (basePow != 0U && stride < basePow + 64U && (stride >> 3) <= 255U && rows <= 255U) {
        auto dst = raw[offDst].template ReinterpretCast<float>();
        auto src = raw[offSrc].template ReinterpretCast<float>();
        const uint8_t sRep = static_cast<uint8_t>(stride >> 3);
        const uint8_t r8 = static_cast<uint8_t>(rows);
        const BinaryRepeatParams rep{1, 1, 1, sRep, sRep, sRep};
        if (hidden > basePow) {
            Max(src[0U], src[0U], src[basePow], static_cast<uint64_t>(hidden - basePow), r8, rep);
            PipeBarrier<PIPE_V>();
        }
        SetVectorMask<float>(64);
#pragma clang loop unroll(disable)
        for (uint32_t half = basePow >> 1; half >= 128U; half >>= 1) {
            const uint32_t cnt = half >> 6;
            const uint32_t mask = cnt - 1U;
#pragma clang loop unroll(disable)
            for (uint32_t c = 0U; c < cnt; ++c) {
                Max<float, false>(src[c * 64U], src[c * 64U],
                                  src[half + ((c + 1U) & mask) * 64U], 64ULL, r8, rep);
            }
            PipeBarrier<PIPE_V>();
        }
        Max<float, false>(src[0U], src[0U], src[64U], 64ULL, r8, rep);
        ResetMask();
        PipeBarrier<PIPE_V>();
        WholeReduceMax(dst, src, 64, static_cast<int32_t>(rows), 1, 1,
                       static_cast<int32_t>(sRep), ReduceOrder::ORDER_ONLY_VALUE);
        return;
    }
#endif
    const uint64_t offDS = static_cast<uint64_t>(offDst) | (static_cast<uint64_t>(offSrc) << 32);
    const uint64_t dims = static_cast<uint64_t>(rows) |
                          (static_cast<uint64_t>(stride) << 16) |
                          (static_cast<uint64_t>(hidden) << 32);
    BatchedReduceMaxGeneralRaw(raw, offDS, offTmp, dims);
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RepairFlaggedScalarSlow(
    const LocalTensor<uint8_t>& raw,
    const float* scalesArr,
    uint64_t offHalfFlags,
    uint64_t offL0L1,
    uint64_t offSumW,
    uint64_t dims0,
    uint64_t dims1)
{
    const uint32_t offHalf = static_cast<uint32_t>(offHalfFlags);
    const uint32_t offFlags = static_cast<uint32_t>(offHalfFlags >> 32);
    const uint32_t offL0 = static_cast<uint32_t>(offL0L1);
    const uint32_t offL1 = static_cast<uint32_t>(offL0L1 >> 32);
    const uint32_t offSum = static_cast<uint32_t>(offSumW);
    const uint32_t offW = static_cast<uint32_t>(offSumW >> 32);
    const uint32_t origN = static_cast<uint32_t>(dims0);
    const uint32_t nPad = static_cast<uint32_t>((dims0 >> 32) & 0xFFFFU);
    const uint32_t b256 = static_cast<uint32_t>((dims0 >> 48) & 0xFFU);
    const uint32_t baseLane = static_cast<uint32_t>((dims0 >> 56) & 0xFU);
    const bool hasFp32Weights = ((dims0 >> 60) & 1ULL) != 0ULL;
    const uint32_t stride = static_cast<uint32_t>(dims1 & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims1 >> 16) & 0xFFFFU);
    const uint32_t origRows = static_cast<uint32_t>((dims1 >> 32) & 0xFFFFU);
    const uint32_t weightStride = static_cast<uint32_t>((dims1 >> 48) & 0xFFFFU);
    auto exactHalf = raw[offHalf].template ReinterpretCast<half>();
    auto flagsU64 = raw[offFlags].template ReinterpretCast<uint64_t>();
    auto l0U64 = raw[offL0].template ReinterpretCast<uint64_t>();
    auto l1U64 = raw[offL1].template ReinterpretCast<uint64_t>();
    auto sum = raw[offSum].template ReinterpretCast<float>();
    auto weightsFp32 = raw[offW].template ReinterpretCast<float>();
    auto weightsT = raw[offW].template ReinterpretCast<T>();
    const uint32_t chunks = nPad >> 6;
    for (uint32_t ln = 0U; ln < 4U; ++ln) {
        if (l0U64.GetValue(ln) == 0ULL) continue;
        for (uint32_t b = 0U; b < b256; ++b) {
            if (b256 > 1U && l1U64.GetValue((b << 2) + ln) == 0ULL) continue;
            const uint32_t base = (b << 5) + ln;
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint32_t c = base + (j << 2);
                if (c >= chunks) break;
                uint64_t w = flagsU64.GetValue(c);
                while (w != 0ULL) {
                    const uint32_t bit = 63U - static_cast<uint32_t>(CountLeadingZero(w));
                    w ^= (1ULL << bit);
                    const uint32_t pos = (c << 6) + bit;
                    if (pos >= origN) continue;
                    const uint32_t r = pos / stride;
                    const uint32_t col = pos - r * stride;
                    if (col >= hidden) continue;
                    const uint32_t origRow = (r < origRows) ? r : (r - origRows);
                    const uint32_t wLane = (r < origRows) ? baseLane : (baseLane + 1U);
                    const float z = sum.GetValue(origRow * stride + col);
                    float sm;
                    if (hasFp32Weights) {
                        sm = weightsFp32.GetValue(wLane * weightStride + col);
                    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
                        auto wU16 = weightsT.template ReinterpretCast<uint16_t>();
                        SharedFloatBits wb;
                        wb.u = static_cast<uint32_t>(wU16.GetValue(wLane * weightStride + col)) << 16;
                        sm = wb.f;
                    } else {
                        sm = static_cast<float>(weightsT.GetValue(wLane * weightStride + col));
                    }
                    const float q = z * sm;
                    const float s = scalesArr[r];
                    const float inv = 1.0f / s;
                    const float r2 = q * (2.0f * inv);
                    const float a2 = (r2 >= 0.0f) ? r2 : -r2;
                    int32_t k2 = static_cast<int32_t>(a2);
                    const float f2 = a2 - static_cast<float>(k2);
                    if (f2 > 0.5f || (f2 == 0.5f && (k2 & 1) != 0)) ++k2;
                    const float hf = static_cast<float>((r2 >= 0.0f) ? k2 : -k2);
                    SharedFloatBits sh;
                    sh.f = s;
                    sh.u &= 0xffffff00U;
                    const float sHi = sh.f;
                    const float sLo = s - sHi;
                    const float rem = (q - (0.5f * sHi) * hf) - (0.5f * sLo) * hf;
                    const float exactVal = 0.5f * hf + rem * inv;
                    const float av = (exactVal >= 0.0f) ? exactVal : -exactVal;
                    int32_t kv = static_cast<int32_t>(av);
                    const float fv = av - static_cast<float>(kv);
                    if (fv > 0.5f || (fv == 0.5f && (kv & 1) != 0)) ++kv;
                    int32_t qi = (exactVal >= 0.0f) ? kv : -kv;
                    if (qi > 127) qi = 127;
                    else if (qi < -128) qi = -128;
                    exactHalf.SetValue(pos, static_cast<half>(static_cast<float>(qi)));
                }
            }
        }
    }
}

template <typename T, uint32_t kSizeMode = 1U>
__aicore__ inline void SparseExactToHalf(
    const LocalTensor<uint8_t>& raw,
    const LocalTensor<float>& aux,
    const LocalTensor<float>& work,
    const LocalTensor<float>& scratch,
    const float* scalesArr,
    bool hasFp32Weights,
    uint32_t offAux, uint32_t offScratch, uint32_t offSum, uint32_t offW,
    uint32_t origN, uint32_t origRows, uint32_t baseLane,
    uint32_t stride, uint32_t hidden, uint32_t weightStride,
    event_t vecToScalar,
    event_t scalarToVec = static_cast<event_t>(-1))
{
    constexpr float kHalfGuard = 0.49999237060546875f; // 0x3effff00U (verified 0-ULP scalar FDIV on 910B3)
    const uint32_t nPad = (origN + 63U) & ~63U;
    const uint32_t chunks = nPad >> 6;
    if (nPad > origN) {
        Duplicate(aux[origN], 0.0f, nPad - origN);
    }
    PipeBarrier<PIPE_V>();
    Cast(work, aux, RoundMode::CAST_RINT, nPad);
    PipeBarrier<PIPE_V>();
    Sub(aux, aux, work, nPad);
    PipeBarrier<PIPE_V>();
    auto flagsU8 = scratch.template ReinterpretCast<uint8_t>();
    auto flagsU16 = scratch.template ReinterpretCast<uint16_t>();
    auto flagsU64 = scratch.template ReinterpretCast<uint64_t>();
    const uint32_t usedU16 = chunks << 2;
    uint32_t padU16;
    if constexpr (kSizeMode == 0U) {
        padU16 = 16U;
    } else if constexpr (kSizeMode == 1U) {
        padU16 = (chunks <= 16U) ? 64U : (((chunks + 31U) >> 5) << 7);
    } else {
        padU16 = ((chunks + 31U) >> 5) << 7;
    }
    if (usedU16 < padU16) {
        const uint32_t zStart = usedU16 & ~15U;
        Duplicate(flagsU16[zStart], static_cast<uint16_t>(0), padU16 - zStart);
    }
    Abs(aux, aux, nPad);
    PipeBarrier<PIPE_V>();
    CompareScalar(flagsU8, aux, kHalfGuard, CMPMODE::GE, nPad);
    PipeBarrier<PIPE_V>();
    auto exactHalf = aux.template ReinterpretCast<half>();
    Cast(exactHalf, work, RoundMode::CAST_NONE, nPad);
    auto treeU16 = aux[nPad >> 1].template ReinterpretCast<uint16_t>();
    auto treeU64 = aux[nPad >> 1].template ReinterpretCast<uint64_t>();
    const uint32_t offTree = offAux + (nPad << 1);
    uint32_t b256 = 1U;
    uint32_t l0OffU64 = 0U;
    uint32_t offL0Bytes = offTree;
    uint32_t offL1Bytes = offTree;
    bool readFromFlags = false;
    if constexpr (kSizeMode == 0U) {
        readFromFlags = true;
        offL0Bytes = offScratch;
        offL1Bytes = offScratch;
    } else {
        if constexpr (kSizeMode == 1U) {
            if (chunks <= 16U) {
                Or(treeU16[0], flagsU16[0], flagsU16[32], 32ULL, 1, {1, 1, 1, 1, 1, 1});
                PipeBarrier<PIPE_V>();
                Or(treeU16[0], treeU16[0], treeU16[16], 16ULL, 1, {1, 1, 1, 1, 1, 1});
            } else {
                b256 = (chunks + 31U) >> 5;
                const uint8_t bRep = static_cast<uint8_t>(b256);
                auto l2 = treeU16[0];
                auto l1 = treeU16[512];
                auto l0 = treeU16[640];
                offL1Bytes = offTree + 1024U;
                Or(l2[0], flagsU16[0], flagsU16[64], 64ULL, bRep, {1, 1, 1, 4, 8, 8});
                if (b256 > 1U && b256 < 8U) {
                    Duplicate(l1[b256 << 4], static_cast<uint16_t>(0), (8U - b256) << 4);
                }
                PipeBarrier<PIPE_V>();
                Or(l2[0], l2[0], l2[32], 32ULL, bRep, {1, 1, 1, 4, 4, 4});
                PipeBarrier<PIPE_V>();
                Or(l1[0], l2[0], l2[16], 16ULL, bRep, {1, 1, 1, 1, 4, 4});
                if (b256 == 1U) {
                    l0OffU64 = 128U;
                    offL0Bytes = offTree + 1024U;
                } else {
                    l0OffU64 = 160U;
                    offL0Bytes = offTree + 1280U;
                    PipeBarrier<PIPE_V>();
                    Or(l0[0], l1[0], l1[64], 64ULL, 1, {1, 1, 1, 1, 1, 1});
                    PipeBarrier<PIPE_V>();
                    Or(l0[0], l0[0], l0[32], 32ULL, 1, {1, 1, 1, 1, 1, 1});
                    PipeBarrier<PIPE_V>();
                    Or(l0[0], l0[0], l0[16], 16ULL, 1, {1, 1, 1, 1, 1, 1});
                }
            }
        } else {
            b256 = (chunks + 31U) >> 5;
            const uint8_t bRep = static_cast<uint8_t>(b256);
            auto l2 = treeU16[0];
            auto l1 = treeU16[512];
            auto l0 = treeU16[640];
            offL1Bytes = offTree + 1024U;
            Or(l2[0], flagsU16[0], flagsU16[64], 64ULL, bRep, {1, 1, 1, 4, 8, 8});
            if (b256 > 1U && b256 < 8U) {
                Duplicate(l1[b256 << 4], static_cast<uint16_t>(0), (8U - b256) << 4);
            }
            PipeBarrier<PIPE_V>();
            Or(l2[0], l2[0], l2[32], 32ULL, bRep, {1, 1, 1, 4, 4, 4});
            PipeBarrier<PIPE_V>();
            Or(l1[0], l2[0], l2[16], 16ULL, bRep, {1, 1, 1, 1, 4, 4});
            if (b256 == 1U) {
                l0OffU64 = 128U;
                offL0Bytes = offTree + 1024U;
            } else {
                l0OffU64 = 160U;
                offL0Bytes = offTree + 1280U;
                PipeBarrier<PIPE_V>();
                Or(l0[0], l1[0], l1[64], 64ULL, 1, {1, 1, 1, 1, 1, 1});
                PipeBarrier<PIPE_V>();
                Or(l0[0], l0[0], l0[32], 32ULL, 1, {1, 1, 1, 1, 1, 1});
                PipeBarrier<PIPE_V>();
                Or(l0[0], l0[0], l0[16], 16ULL, 1, {1, 1, 1, 1, 1, 1});
            }
        }
    }
    SetFlag<HardEvent::V_S>(vecToScalar);
    WaitFlag<HardEvent::V_S>(vecToScalar);
    auto l0U64 = readFromFlags ? flagsU64 : treeU64[l0OffU64];
    const uint64_t acc = l0U64.GetValue(0) | l0U64.GetValue(1) |
                         l0U64.GetValue(2) | l0U64.GetValue(3);
    if (acc != 0ULL) {
        const uint64_t offHalfFlags = static_cast<uint64_t>(offAux) | (static_cast<uint64_t>(offScratch) << 32);
        const uint64_t offL0L1 = static_cast<uint64_t>(offL0Bytes) | (static_cast<uint64_t>(offL1Bytes) << 32);
        const uint64_t offSumW = static_cast<uint64_t>(offSum) | (static_cast<uint64_t>(offW) << 32);
        const uint64_t dims0 = static_cast<uint64_t>(origN) |
                               (static_cast<uint64_t>(nPad) << 32) |
                               (static_cast<uint64_t>(b256) << 48) |
                               (static_cast<uint64_t>(baseLane) << 56) |
                               (static_cast<uint64_t>(hasFp32Weights ? 1U : 0U) << 60);
        const uint64_t dims1 = static_cast<uint64_t>(stride) |
                               (static_cast<uint64_t>(hidden) << 16) |
                               (static_cast<uint64_t>(origRows) << 32) |
                               (static_cast<uint64_t>(weightStride) << 48);
        RepairFlaggedScalarSlow<T>(raw, scalesArr, offHalfFlags, offL0L1, offSumW, dims0, dims1);
        const event_t s2v = (scalarToVec < 0) ? vecToScalar : scalarToVec;
        SetFlag<HardEvent::S_V>(s2v);
        WaitFlag<HardEvent::S_V>(s2v);
    }
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RepairFlaggedScalarSlowRaw(
    const LocalTensor<uint8_t>& raw,
    uint64_t offHalfFlags,
    uint64_t offL0L1,
    uint64_t offSumW,
    uint64_t offScStride,
    uint64_t dims0,
    uint64_t dims1)
{
    const uint32_t offHalf = static_cast<uint32_t>(offHalfFlags);
    const uint32_t offFlags = static_cast<uint32_t>(offHalfFlags >> 32);
    const uint32_t offL0 = static_cast<uint32_t>(offL0L1);
    const uint32_t offL1 = static_cast<uint32_t>(offL0L1 >> 32);
    const uint32_t offSum = static_cast<uint32_t>(offSumW);
    const uint32_t offW = static_cast<uint32_t>(offSumW >> 32);
    const uint32_t offScBase = static_cast<uint32_t>(offScStride);
    const uint32_t scLaneStride = static_cast<uint32_t>(offScStride >> 32);
    const uint32_t origN = static_cast<uint32_t>(dims0);
    const uint32_t nPad = static_cast<uint32_t>((dims0 >> 32) & 0xFFFFU);
    const uint32_t b256 = static_cast<uint32_t>((dims0 >> 48) & 0xFFU);
    const uint32_t baseLane = static_cast<uint32_t>((dims0 >> 56) & 0xFU);
    const bool hasFp32Weights = ((dims0 >> 60) & 1ULL) != 0ULL;
    const bool directQ = ((dims0 >> 61) & 1ULL) != 0ULL;
    const uint32_t stride = static_cast<uint32_t>(dims1 & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims1 >> 16) & 0xFFFFU);
    const uint32_t origRows = static_cast<uint32_t>((dims1 >> 32) & 0xFFFFU);
    const uint32_t weightStride = static_cast<uint32_t>((dims1 >> 48) & 0xFFFFU);
    auto exactHalf = raw[offHalf].template ReinterpretCast<half>();
    auto flagsU64 = raw[offFlags].template ReinterpretCast<uint64_t>();
    auto l0U64 = raw[offL0].template ReinterpretCast<uint64_t>();
    auto l1U64 = raw[offL1].template ReinterpretCast<uint64_t>();
    auto sum = raw[offSum].template ReinterpretCast<float>();
    auto outSc = raw[offScBase].template ReinterpretCast<float>();
    auto weightsFp32 = raw[offW].template ReinterpretCast<float>();
    auto weightsT = raw[offW].template ReinterpretCast<T>();
    const uint32_t chunks = nPad >> 6;
    for (uint32_t ln = 0U; ln < 4U; ++ln) {
        if (l0U64.GetValue(ln) == 0ULL) continue;
        for (uint32_t b = 0U; b < b256; ++b) {
            if (b256 > 1U && l1U64.GetValue((b << 2) + ln) == 0ULL) continue;
            const uint32_t base = (b << 5) + ln;
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint32_t c = base + (j << 2);
                if (c >= chunks) break;
                uint64_t w = flagsU64.GetValue(c);
                while (w != 0ULL) {
                    const uint32_t bit = 63U - static_cast<uint32_t>(CountLeadingZero(w));
                    w ^= (1ULL << bit);
                    const uint32_t pos = (c << 6) + bit;
                    if (pos >= origN) continue;
                    const uint32_t r = pos / stride;
                    const uint32_t col = pos - r * stride;
                    if (col >= hidden) continue;
                    const uint32_t origRow = (r < origRows) ? r : (r - origRows);
                    const uint32_t wLane = (r < origRows) ? baseLane : (baseLane + 1U);
                    const uint32_t scIdx = (r < origRows) ? r : (scLaneStride + (r - origRows));
                    const float z = sum.GetValue(origRow * stride + col);
                    float q;
                    if (directQ) {
                        q = z;
                    } else {
                        float sm;
                        if (hasFp32Weights) {
                            sm = weightsFp32.GetValue(wLane * weightStride + col);
                        } else if constexpr (std::is_same<T, bfloat16_t>::value) {
                            auto wU16 = weightsT.template ReinterpretCast<uint16_t>();
                            SharedFloatBits wb;
                            wb.u = static_cast<uint32_t>(wU16.GetValue(wLane * weightStride + col)) << 16;
                            sm = wb.f;
                        } else {
                            sm = static_cast<float>(weightsT.GetValue(wLane * weightStride + col));
                        }
                        q = z * sm;
                    }
                    const float s = outSc.GetValue(scIdx);
                    const float inv = 1.0f / s;
                    const float r2 = q * (2.0f * inv);
                    const float a2 = (r2 >= 0.0f) ? r2 : -r2;
                    int32_t k2 = static_cast<int32_t>(a2);
                    const float f2 = a2 - static_cast<float>(k2);
                    if (f2 > 0.5f || (f2 == 0.5f && (k2 & 1) != 0)) ++k2;
                    const float hf = static_cast<float>((r2 >= 0.0f) ? k2 : -k2);
                    SharedFloatBits sh;
                    sh.f = s;
                    sh.u &= 0xffffff00U;
                    const float sHi = sh.f;
                    const float sLo = s - sHi;
                    const float rem = (q - (0.5f * sHi) * hf) - (0.5f * sLo) * hf;
                    const float exactVal = 0.5f * hf + rem * inv;
                    const float av = (exactVal >= 0.0f) ? exactVal : -exactVal;
                    int32_t kv = static_cast<int32_t>(av);
                    const float fv = av - static_cast<float>(kv);
                    if (fv > 0.5f || (fv == 0.5f && (kv & 1) != 0)) ++kv;
                    int32_t qi = (exactVal >= 0.0f) ? kv : -kv;
                    if (qi > 127) qi = 127;
                    else if (qi < -128) qi = -128;
                    exactHalf.SetValue(pos, static_cast<half>(static_cast<float>(qi)));
                }
            }
        }
    }
}

template <typename T, uint32_t kSizeMode = 1U, bool zeroStallVS = false>
__aicore__ inline void SparseExactToHalfRaw(
    const LocalTensor<uint8_t>& raw,
    const LocalTensor<float>& aux,
    const LocalTensor<float>& work,
    const LocalTensor<float>& scratch,
    uint32_t offScBase, uint32_t scLaneStride,
    bool hasFp32Weights,
    uint32_t offAux, uint32_t offScratch, uint32_t offSum, uint32_t offW,
    uint32_t origN, uint32_t origRows, uint32_t baseLane,
    uint32_t stride, uint32_t hidden, uint32_t weightStride,
    event_t vecToScalar,
    event_t scalarToVec = static_cast<event_t>(-1),
    bool directQ = false)
{
    constexpr float kHalfGuard = 0.49999237060546875f; // 0x3effff00U (verified 0-ULP scalar FDIV on 910B3)
    const uint32_t nPad = (origN + 63U) & ~63U;
    const uint32_t chunks = nPad >> 6;
    if (nPad > origN) {
        Duplicate(aux[origN], 0.0f, nPad - origN);
    }
    PipeBarrier<PIPE_V>();
    Cast(work, aux, RoundMode::CAST_RINT, nPad);
    PipeBarrier<PIPE_V>();
    Sub(aux, aux, work, nPad);
    PipeBarrier<PIPE_V>();
    auto flagsU8 = scratch.template ReinterpretCast<uint8_t>();
    auto flagsU16 = scratch.template ReinterpretCast<uint16_t>();
    auto flagsU64 = scratch.template ReinterpretCast<uint64_t>();
    const uint32_t usedU16 = chunks << 2;
    uint32_t padU16;
    if constexpr (kSizeMode == 0U) {
        padU16 = 16U;
    } else if constexpr (kSizeMode == 3U) {
        padU16 = 128U;
    } else if constexpr (kSizeMode == 1U) {
        padU16 = (chunks <= 16U) ? 64U : (((chunks + 31U) >> 5) << 7);
    } else {
        padU16 = ((chunks + 31U) >> 5) << 7;
    }
    if (usedU16 < padU16) {
        const uint32_t zStart = usedU16 & ~15U;
        Duplicate(flagsU16[zStart], static_cast<uint16_t>(0), padU16 - zStart);
    }
    Abs(aux, aux, nPad);
    PipeBarrier<PIPE_V>();
    CompareScalar(flagsU8, aux, kHalfGuard, CMPMODE::GE, nPad);
    PipeBarrier<PIPE_V>();
    auto exactHalf = aux.template ReinterpretCast<half>();
    if constexpr (!zeroStallVS) {
        Cast(exactHalf, work, RoundMode::CAST_NONE, nPad);
    }
    auto treeU16 = aux[nPad >> 1].template ReinterpretCast<uint16_t>();
    auto treeU64 = aux[nPad >> 1].template ReinterpretCast<uint64_t>();
    const uint32_t offTree = offAux + (nPad << 1);
    uint32_t b256 = 1U;
    uint32_t l0OffU64 = 0U;
    uint32_t offL0Bytes = offTree;
    uint32_t offL1Bytes = offTree;
    bool readFromFlags = false;
    if constexpr (kSizeMode == 0U) {
        readFromFlags = true;
        offL0Bytes = offScratch;
        offL1Bytes = offScratch;
    } else if constexpr (kSizeMode == 3U) {
        Or(treeU16[0], flagsU16[0], flagsU16[64], 64ULL, 1, {1, 1, 1, 1, 1, 1});
        PipeBarrier<PIPE_V>();
        Or(treeU16[0], treeU16[0], treeU16[32], 32ULL, 1, {1, 1, 1, 1, 1, 1});
        PipeBarrier<PIPE_V>();
        Or(treeU16[0], treeU16[0], treeU16[16], 16ULL, 1, {1, 1, 1, 1, 1, 1});
    } else {
        if constexpr (kSizeMode == 1U) {
            if (chunks <= 16U) {
                Or(treeU16[0], flagsU16[0], flagsU16[32], 32ULL, 1, {1, 1, 1, 1, 1, 1});
                PipeBarrier<PIPE_V>();
                Or(treeU16[0], treeU16[0], treeU16[16], 16ULL, 1, {1, 1, 1, 1, 1, 1});
            } else {
                b256 = (chunks + 31U) >> 5;
                const uint8_t bRep = static_cast<uint8_t>(b256);
                auto l2 = treeU16[0];
                auto l1 = treeU16[512];
                auto l0 = treeU16[640];
                offL1Bytes = offTree + 1024U;
                Or(l2[0], flagsU16[0], flagsU16[64], 64ULL, bRep, {1, 1, 1, 4, 8, 8});
                if (b256 > 1U && b256 < 8U) {
                    Duplicate(l1[b256 << 4], static_cast<uint16_t>(0), (8U - b256) << 4);
                }
                PipeBarrier<PIPE_V>();
                Or(l2[0], l2[0], l2[32], 32ULL, bRep, {1, 1, 1, 4, 4, 4});
                PipeBarrier<PIPE_V>();
                Or(l1[0], l2[0], l2[16], 16ULL, bRep, {1, 1, 1, 1, 4, 4});
                if (b256 == 1U) {
                    l0OffU64 = 128U;
                    offL0Bytes = offTree + 1024U;
                } else {
                    l0OffU64 = 160U;
                    offL0Bytes = offTree + 1280U;
                    PipeBarrier<PIPE_V>();
                    Or(l0[0], l1[0], l1[64], 64ULL, 1, {1, 1, 1, 1, 1, 1});
                    PipeBarrier<PIPE_V>();
                    Or(l0[0], l0[0], l0[32], 32ULL, 1, {1, 1, 1, 1, 1, 1});
                    PipeBarrier<PIPE_V>();
                    Or(l0[0], l0[0], l0[16], 16ULL, 1, {1, 1, 1, 1, 1, 1});
                }
            }
        } else {
            b256 = (chunks + 31U) >> 5;
            const uint8_t bRep = static_cast<uint8_t>(b256);
            auto l2 = treeU16[0];
            auto l1 = treeU16[512];
            auto l0 = treeU16[640];
            offL1Bytes = offTree + 1024U;
            Or(l2[0], flagsU16[0], flagsU16[64], 64ULL, bRep, {1, 1, 1, 4, 8, 8});
            if (b256 > 1U && b256 < 8U) {
                Duplicate(l1[b256 << 4], static_cast<uint16_t>(0), (8U - b256) << 4);
            }
            PipeBarrier<PIPE_V>();
            Or(l2[0], l2[0], l2[32], 32ULL, bRep, {1, 1, 1, 4, 4, 4});
            PipeBarrier<PIPE_V>();
            Or(l1[0], l2[0], l2[16], 16ULL, bRep, {1, 1, 1, 1, 4, 4});
            if (b256 == 1U) {
                l0OffU64 = 128U;
                offL0Bytes = offTree + 1024U;
            } else {
                l0OffU64 = 160U;
                offL0Bytes = offTree + 1280U;
                PipeBarrier<PIPE_V>();
                Or(l0[0], l1[0], l1[64], 64ULL, 1, {1, 1, 1, 1, 1, 1});
                PipeBarrier<PIPE_V>();
                Or(l0[0], l0[0], l0[32], 32ULL, 1, {1, 1, 1, 1, 1, 1});
                PipeBarrier<PIPE_V>();
                Or(l0[0], l0[0], l0[16], 16ULL, 1, {1, 1, 1, 1, 1, 1});
            }
        }
    }
    SetFlag<HardEvent::V_S>(vecToScalar);
    if constexpr (zeroStallVS) {
        Cast(exactHalf, work, RoundMode::CAST_NONE, nPad);
    }
    WaitFlag<HardEvent::V_S>(vecToScalar);
    auto l0U64 = readFromFlags ? flagsU64 : treeU64[l0OffU64];
    const uint64_t acc = l0U64.GetValue(0) | l0U64.GetValue(1) |
                         l0U64.GetValue(2) | l0U64.GetValue(3);
    if (acc != 0ULL) {
        if constexpr (zeroStallVS) {
            SetFlag<HardEvent::V_S>(vecToScalar);
            WaitFlag<HardEvent::V_S>(vecToScalar);
        }
        const uint64_t offHalfFlags = static_cast<uint64_t>(offAux) | (static_cast<uint64_t>(offScratch) << 32);
        const uint64_t offL0L1 = static_cast<uint64_t>(offL0Bytes) | (static_cast<uint64_t>(offL1Bytes) << 32);
        const uint64_t offSumW = static_cast<uint64_t>(offSum) | (static_cast<uint64_t>(offW) << 32);
        const uint64_t offScStride = static_cast<uint64_t>(offScBase) | (static_cast<uint64_t>(scLaneStride) << 32);
        const uint64_t dims0 = static_cast<uint64_t>(origN) |
                               (static_cast<uint64_t>(nPad) << 32) |
                               (static_cast<uint64_t>(b256) << 48) |
                               (static_cast<uint64_t>(baseLane) << 56) |
                               (static_cast<uint64_t>(hasFp32Weights ? 1U : 0U) << 60) |
                               (static_cast<uint64_t>(directQ ? 1U : 0U) << 61);
        const uint64_t dims1 = static_cast<uint64_t>(stride) |
                               (static_cast<uint64_t>(hidden) << 16) |
                               (static_cast<uint64_t>(origRows) << 32) |
                               (static_cast<uint64_t>(weightStride) << 48);
        RepairFlaggedScalarSlowRaw<T>(raw, offHalfFlags, offL0L1, offSumW, offScStride, dims0, dims1);
        const event_t s2v = (scalarToVec < 0) ? vecToScalar : scalarToVec;
        SetFlag<HardEvent::S_V>(s2v);
        WaitFlag<HardEvent::S_V>(s2v);
    } else if constexpr (zeroStallVS) {
        PipeBarrier<PIPE_V>();
    }
}

template <typename T, bool cacheWholeRow = false, bool batchShortRows = false, bool fp32Weights = false>
class MultiAddRmsNormDynamicQuant {
public:
    __aicore__ inline void Init(
        GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
        GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
        const MultiAddRmsNormDynamicQuantTilingData* data)
    {
        data_ = *data;
        if constexpr (batchShortRows || cacheWholeRow) {
            begin_ = data_.rows * GetBlockIdx() / GetBlockNum();
            end_ = data_.rows * (GetBlockIdx() + 1) / GetBlockNum();
        } else {
            begin_ = GetBlockIdx() * data_.rowsPerCore;
            end_ = Min(begin_ + data_.rowsPerCore, data_.rows);
        }
        if (begin_ >= end_) return;
        GM_ADDR addresses[6] = {x1a, x2, x1b, x1c, x1d, x1e};
        inputs_[0].SetGlobalBuffer((__gm__ T*)addresses[0]);
        inputs_[1].SetGlobalBuffer((__gm__ T*)addresses[1]);
        for (uint32_t i = 0; i < 4; ++i) {
            if ((data_.optionalMask & (1U << i)) != 0)
                inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)addresses[i + 2]);
        }
        weights_[0].SetGlobalBuffer((__gm__ T*)gamma);
        weights_[1].SetGlobalBuffer((__gm__ T*)smooth1);
        weights_[2].SetGlobalBuffer((__gm__ T*)smooth2);
        quant_[0].SetGlobalBuffer((__gm__ int8_t*)y1);
        quant_[1].SetGlobalBuffer((__gm__ int8_t*)y2);
        sumOut_.SetGlobalBuffer((__gm__ T*)x);
        normOut_.SetGlobalBuffer((__gm__ T*)y);
        scales_[0].SetGlobalBuffer((__gm__ float*)scale1);
        scales_[1].SetGlobalBuffer((__gm__ float*)scale2);
        const uint32_t n = data_.tileLength;
        pipe_.InitBuffer(inputQueue_, 2, n * sizeof(T));
        // Quantization uses Muls(invScale), so outputQueue_ only stages T/int8.
        pipe_.InitBuffer(outputQueue_, cacheWholeRow ? 1 : 2, n * sizeof(T));
        pipe_.InitBuffer(scaleQueue_, batchShortRows ? 2 : 1, batchShortRows ? (data_.batchRows + 7) / 8 * 32 : 32);
        const uint32_t sumLength = cacheWholeRow ? (data_.hidden + 63) / 64 * 64 : n;
        pipe_.InitBuffer(sumBuffer_, sumLength * sizeof(float));
        pipe_.InitBuffer(workBuffer_, n * sizeof(float));
        pipe_.InitBuffer(auxBuffer_, n * sizeof(float));
        pipe_.InitBuffer(reduceBuffer_, batchShortRows ? data_.batchRows * 32 : (cacheWholeRow ? 96 : 32));
        pipe_.InitBuffer(cascadeBuffer_, 256);
        const uint32_t scratchFloats = batchShortRows
            ? BatchedReduceScratchFloats(n, data_.batchRows, ShortStride())
            : ((n / 64 + 7) / 8 * 8 + 16);
        pipe_.InitBuffer(reduceScratch_, scratchFloats * sizeof(float));
        if constexpr (batchShortRows) {
            pipe_.InitBuffer(shortWeightsBuffer_, 3 * n * sizeof(float));
            pipe_.InitBuffer(rowStatsBuffer_, data_.batchRows * 96);
        } else if constexpr (fp32Weights) {
            // The ordinary FP32 specialization reuses the existing field;
            // the original specializations retain their class layout.
            pipe_.InitBuffer(shortWeightsBuffer_, 3 * n * sizeof(float));
        } else if (!cacheWholeRow && data_.cacheWeights != 0)
            pipe_.InitBuffer(weightQueue_, 1, 3 * n * sizeof(T));
        vecToScalar_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
        scalarToVector_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
    }
    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        if constexpr (batchShortRows) {
            InitShortWeights();
            for (uint64_t row = begin_; row < end_; row += data_.batchRows)
                ProcessShortBatch(row, Min(data_.batchRows, end_ - row));
            return;
        }
        if constexpr (fp32Weights) {
            const bool streamPrefetch =
                (data_.rows * data_.hidden * (static_cast<uint64_t>(inputCount_) + 3) * sizeof(T) >
                 (64ULL * 1024ULL * 1024ULL)) &&
                (begin_ + 1 < end_);
            if (streamPrefetch) {
                InitFp32WeightsImpl<true>();
                for (uint64_t row = begin_; row + 1 < end_; ++row) {
                    LoadSumImpl<true, true>(row * data_.hidden, data_.hidden, (row + 1) * data_.hidden);
                    ProcessFp32CachedRowBody(row);
                }
                LoadSumImpl<true, false>((end_ - 1) * data_.hidden, data_.hidden, 0);
                ProcessFp32CachedRowBody(end_ - 1);
            } else {
                InitFp32WeightsImpl<false>();
                for (uint64_t row = begin_; row < end_; ++row) {
                    LoadSumImpl<false, false>(row * data_.hidden, data_.hidden, 0);
                    ProcessFp32CachedRowBody(row);
                }
            }
            return;
        }
        if (!cacheWholeRow && data_.cacheWeights != 0) {
            auto local = weightQueue_.AllocTensor<T>();
            for (uint32_t i = 0; i < 3; ++i)
                CopyInput(local[i * data_.tileLength], weights_[i], 0, data_.hidden);
            weightQueue_.EnQue(local);
            cachedWeights_ = weightQueue_.DeQue<T>();
        }
        if constexpr (cacheWholeRow) {
            const uint32_t c0 = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden));
            EnqueueInput(0, begin_ * data_.hidden, c0);
            EnqueueInput(1, begin_ * data_.hidden, c0);
            for (uint64_t row = begin_; row < end_; ++row) {
                ProcessCachedWideRow(row, row + 1 < end_);
            }
        } else if (data_.cacheWeights != 0 && data_.hidden <= data_.tileLength) {
            const bool streamPrefetch =
                (data_.rows * data_.hidden * (static_cast<uint64_t>(inputCount_) + 3) * sizeof(T) >
                 (64ULL * 1024ULL * 1024ULL)) &&
                (begin_ + 1 < end_);
            if (streamPrefetch) {
                LoadSumImpl<false, true>(begin_ * data_.hidden, data_.hidden, (begin_ + 1) * data_.hidden);
                ProcessRowBody(begin_);
                for (uint64_t row = begin_ + 1; row + 1 < end_; ++row) {
                    LoadSumImpl<true, true>(row * data_.hidden, data_.hidden, (row + 1) * data_.hidden);
                    ProcessRowBody(row);
                }
                LoadSumImpl<true, false>((end_ - 1) * data_.hidden, data_.hidden, 0);
                ProcessRowBody(end_ - 1);
            } else {
                for (uint64_t row = begin_; row < end_; ++row) {
                    LoadSumImpl<false, false>(row * data_.hidden, data_.hidden, 0);
                    ProcessRowBody(row);
                }
            }
        } else {
            for (uint64_t row = begin_; row < end_; ++row) {
                if (data_.hidden <= data_.tileLength) {
                    LoadSumImpl<false, false>(row * data_.hidden, data_.hidden, 0);
                    ProcessRowBody(row);
                } else {
                    ProcessWideRow(row);
                }
            }
        }
        if (!cacheWholeRow && data_.cacheWeights != 0) weightQueue_.FreeTensor(cachedWeights_);
    }
private:
    __aicore__ inline uint64_t Min(uint64_t a, uint64_t b) { return a < b ? a : b; }
    __aicore__ inline void CopyInput(const LocalTensor<T>& local, const GlobalTensor<T>& global,
                                     uint64_t offset, uint32_t count)
    {
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>((16 - count % 16) % 16), 0};
        DataCopyPad(local, global[offset], copy, pad);
    }
    __aicore__ inline void EnqueueInput(uint32_t input, uint64_t offset, uint32_t count)
    {
        auto local = inputQueue_.AllocTensor<T>();
        CopyInput(local, inputs_[input], offset, count);
        inputQueue_.EnQue(local);
    }
    template <bool preloaded, bool hasNext>
    __aicore__ inline void LoadSumImpl(uint64_t offset, uint32_t count, uint64_t nextOffset)
    {
        auto sum = sumBuffer_.Get<float>();
        auto work = workBuffer_.Get<float>();
        if constexpr (!preloaded) {
            EnqueueInput(0, offset, count);
            EnqueueInput(1, offset, count);
        }
        auto local = inputQueue_.DeQue<T>();
        Cast(sum, local, RoundMode::CAST_NONE, count);
        inputQueue_.FreeTensor(local);
        if (2 < inputCount_) {
            EnqueueInput(2, offset, count);
        } else if constexpr (hasNext) {
            EnqueueInput(0, nextOffset, count);
        }
        for (uint32_t i = 1; i < inputCount_; ++i) {
            local = inputQueue_.DeQue<T>();
            Cast(work, local, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, count);
            PipeBarrier<PIPE_V>();
            inputQueue_.FreeTensor(local);
            if (i + 2 < inputCount_) {
                EnqueueInput(i + 2, offset, count);
            } else if constexpr (hasNext) {
                EnqueueInput((i + 2) - inputCount_, nextOffset, count);
            }
        }
    }
    __aicore__ inline void LoadSum(uint64_t offset, uint32_t count)
    {
        LoadSumImpl<false, false>(offset, count, 0);
    }
    template <bool preloaded, bool hasNext>
    __aicore__ inline void LoadSumIntoPipelined(const LocalTensor<float>& sum, uint64_t offset, uint32_t count,
                                                uint64_t nextOffset, uint32_t nextCount)
    {
        auto work = workBuffer_.Get<float>();
        if constexpr (!preloaded) {
            EnqueueInput(0, offset, count);
            EnqueueInput(1, offset, count);
        }
        auto local = inputQueue_.DeQue<T>();
        Cast(sum, local, RoundMode::CAST_NONE, count);
        inputQueue_.FreeTensor(local);
        if (2 < inputCount_) {
            EnqueueInput(2, offset, count);
        } else if constexpr (hasNext) {
            EnqueueInput(0, nextOffset, nextCount);
        }
        for (uint32_t i = 1; i < inputCount_; ++i) {
            local = inputQueue_.DeQue<T>();
            Cast(work, local, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, count);
            PipeBarrier<PIPE_V>();
            inputQueue_.FreeTensor(local);
            if (i + 2 < inputCount_) {
                EnqueueInput(i + 2, offset, count);
            } else if constexpr (hasNext) {
                EnqueueInput((i + 2) - inputCount_, nextOffset, nextCount);
            }
        }
    }
    __aicore__ inline void EnqueueWeight(uint32_t index, uint64_t offset, uint32_t count)
    {
        auto local = inputQueue_.AllocTensor<T>();
        CopyInput(local, weights_[index], offset, count);
        inputQueue_.EnQue(local);
    }
    __aicore__ inline void ConsumeWeight(uint32_t count)
    {
        auto local = inputQueue_.DeQue<T>();
        Cast(workBuffer_.Get<float>(), local, RoundMode::CAST_NONE, count);
        inputQueue_.FreeTensor(local);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void LoadWeight(uint32_t index, uint64_t offset, uint32_t count)
    {
        auto work = workBuffer_.Get<float>();
        if (!cacheWholeRow && data_.cacheWeights != 0) {
            Cast(work, cachedWeights_[index * data_.tileLength], RoundMode::CAST_NONE, count);
        } else {
            auto local = inputQueue_.AllocTensor<T>();
            CopyInput(local, weights_[index], offset, count);
            inputQueue_.EnQue(local);
            local = inputQueue_.DeQue<T>();
            Cast(work, local, RoundMode::CAST_NONE, count);
            inputQueue_.FreeTensor(local);
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline float ReadReduction()
    {
        SetFlag<HardEvent::V_S>(vecToScalar_);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        return reduceBuffer_.Get<float>().GetValue(0);
    }
    __aicore__ inline void ResetSquares()
    {
        Duplicate(cascadeBuffer_.Get<float>(), 0.0f, 64);
        PipeBarrier<PIPE_V>();
        leafCount_ = 0;
    }
    __aicore__ inline void AccumulateSquaresFrom(const LocalTensor<float>& sum, uint32_t count)
    {
        auto work = workBuffer_.Get<float>();
        Mul(work, sum, sum, count);
        PipeBarrier<PIPE_V>();
        AccumulateCascade1D(cascadeBuffer_.Get<float>(), auxBuffer_.Get<float>(), work, count, leafCount_);
    }
    __aicore__ inline void AccumulateSquares(uint32_t count)
    {
        AccumulateSquaresFrom(sumBuffer_.Get<float>(), count);
    }
    __aicore__ inline void LaunchRstd()
    {
        FinishCascadeLevels1D(cascadeBuffer_.Get<float>(), leafCount_);
        SetFlag<HardEvent::V_S>(vecToScalar_);
    }
    __aicore__ inline float WaitRstd(uint32_t lastCount)
    {
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        auto cascade = cascadeBuffer_.Get<float>();
        const float total = ExactReduce16Scalar(cascade[0], workBuffer_.Get<float>(),
                                                0, 0, lastCount, (lastCount % 16) != 0);
        return ScalarExactRstd(total, data_.hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
    }
    union FloatBits { float f; uint32_t u; };
    __aicore__ inline float RoundedRoot(float argument, float estimate) { return FastExactRoot(argument, estimate); }
    __aicore__ inline float RoundedQuotient(float numerator, float denominator, float estimate)
    {
        return FastExactQuotient(numerator, denominator, estimate);
    }
    __aicore__ inline float RoundedReciprocal(float root) { return 1.0f / root; }
    __aicore__ inline void WriteHalf(const GlobalTensor<T>& dst, uint64_t offset, uint32_t count)
    {
        auto local = outputQueue_.AllocTensor<T>();
        Cast(local, sumBuffer_.Get<float>(), RoundMode::CAST_RINT, count);
        outputQueue_.EnQue(local);
        local = outputQueue_.DeQue<T>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], local, copy);
        outputQueue_.FreeTensor(local);
    }
    __aicore__ inline void WriteHalfFrom(const GlobalTensor<T>& dst, uint64_t offset, uint32_t count,
                                       const LocalTensor<float>& sum)
    {
        auto local = outputQueue_.AllocTensor<T>();
        Cast(local, sum, RoundMode::CAST_RINT, count);
        outputQueue_.EnQue(local);
        local = outputQueue_.DeQue<T>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], local, copy);
        outputQueue_.FreeTensor(local);
    }
    __aicore__ inline void Normalize(uint64_t column, uint32_t count, float rstd)
    {
        auto sum = sumBuffer_.Get<float>();
        Muls(sum, sum, rstd, count);
        LoadWeight(0, column, count);
        Mul(sum, sum, workBuffer_.Get<float>(), count);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void NormalizeFrom(const LocalTensor<float>& sum, uint64_t column,
                                       uint32_t count, float rstd)
    {
        Muls(sum, sum, rstd, count);
        LoadWeight(0, column, count);
        Mul(sum, sum, workBuffer_.Get<float>(), count);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline float QuantMax(uint32_t lane, uint64_t column, uint32_t count)
    {
        auto work = workBuffer_.Get<float>();
        auto aux = auxBuffer_.Get<float>();
        LoadWeight(lane + 1, column, count);
        Mul(work, sumBuffer_.Get<float>(), work, count);
        PipeBarrier<PIPE_V>();
        Abs(aux, work, count);
        PipeBarrier<PIPE_V>();
        FastReduceMax1D(reduceBuffer_.Get<float>(), aux, reduceScratch_.Get<float>(), count);
        return ReadReduction();
    }
    __aicore__ inline float QuantMaxFrom(const LocalTensor<float>& sum, uint32_t lane,
                                       uint64_t column, uint32_t count)
    {
        auto work = workBuffer_.Get<float>();
        auto aux = auxBuffer_.Get<float>();
        LoadWeight(lane + 1, column, count);
        Mul(work, sum, work, count);
        PipeBarrier<PIPE_V>();
        Abs(aux, work, count);
        PipeBarrier<PIPE_V>();
        FastReduceMax1D(reduceBuffer_.Get<float>(), aux, reduceScratch_.Get<float>(), count);
        return ReadReduction();
    }
    __aicore__ inline bool NormalQuantScale(float scale)
    {
        FloatBits bits;
        bits.f = scale;
        // Positive finite scale with safe normal FP32 reciprocal (2^-120 <= scale < 2^127).
        return bits.u >= 0x03800000U && bits.u < 0x7f000000U;
    }
    __aicore__ __attribute__((noinline)) void WriteQuantNoInline(uint32_t lane, uint64_t offset, uint32_t count, float scale)
    {
        WriteQuant(lane, offset, count, scale, 0, 0);
    }
    __aicore__ inline void WriteQuant(uint32_t lane, uint64_t offset, uint32_t count, float scale,
                                      uint32_t sumBase = 0, uint64_t colBase = 0)
    {
        (void)sumBase;
        (void)colBase;
        if (scale == 0.0f) {
            auto local = outputQueue_.AllocTensor<int8_t>();
            Duplicate(local.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), (count + 1) / 2);
            outputQueue_.EnQue(local);
            local = outputQueue_.DeQue<int8_t>();
            DataCopyExtParams copy{1, count, 0, 0, 0};
            DataCopyPad(quant_[lane][offset], local, copy);
            outputQueue_.FreeTensor(local);
            return;
        }
        auto work = workBuffer_.Get<float>();
        auto aux = auxBuffer_.Get<float>();
        RHalfExactVec(aux, work, count, scale);
        if (!IsFastQuantVal(scale)) {
            Mins(aux, aux, 127.0f, count);
            PipeBarrier<PIPE_V>();
            Maxs(aux, aux, -128.0f, count);
            PipeBarrier<PIPE_V>();
        }
        Cast(aux, aux, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        auto exactHalf = work.template ReinterpretCast<half>();
        Cast(exactHalf, aux, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        auto local = outputQueue_.AllocTensor<int8_t>();
        Cast(local, exactHalf, RoundMode::CAST_TRUNC, count);
        outputQueue_.EnQue(local);
        local = outputQueue_.DeQue<int8_t>();
        DataCopyExtParams copy{1, count, 0, 0, 0};
        DataCopyPad(quant_[lane][offset], local, copy);
        outputQueue_.FreeTensor(local);
    }
    __aicore__ inline void WriteScale(uint32_t lane, uint64_t row, float scale)
    {
        auto local = scaleQueue_.AllocTensor<float>();
        Duplicate(local, scale, 8);
        scaleQueue_.EnQue(local);
        local = scaleQueue_.DeQue<float>();
        DataCopyExtParams copy{1, sizeof(float), 0, 0, 0};
        DataCopyPad(scales_[lane][row], local, copy);
        scaleQueue_.FreeTensor(local);
    }
    template <bool preloadFirst>
    __aicore__ inline void InitFp32WeightsImpl()
    {
        auto expanded = shortWeightsBuffer_.Get<float>();
        auto local0 = inputQueue_.AllocTensor<T>();
        CopyInput(local0, weights_[0], 0, data_.hidden);
        inputQueue_.EnQue(local0);
        auto local1 = inputQueue_.AllocTensor<T>();
        CopyInput(local1, weights_[1], 0, data_.hidden);
        inputQueue_.EnQue(local1);
        local0 = inputQueue_.DeQue<T>();
        Cast(expanded[0], local0, RoundMode::CAST_NONE, data_.hidden);
        inputQueue_.FreeTensor(local0);
        auto local2 = inputQueue_.AllocTensor<T>();
        CopyInput(local2, weights_[2], 0, data_.hidden);
        inputQueue_.EnQue(local2);
        local1 = inputQueue_.DeQue<T>();
        Cast(expanded[data_.tileLength], local1, RoundMode::CAST_NONE, data_.hidden);
        inputQueue_.FreeTensor(local1);
        if constexpr (preloadFirst) EnqueueInput(0, begin_ * data_.hidden, data_.hidden);
        local2 = inputQueue_.DeQue<T>();
        Cast(expanded[2 * data_.tileLength], local2, RoundMode::CAST_NONE, data_.hidden);
        inputQueue_.FreeTensor(local2);
        if constexpr (preloadFirst) EnqueueInput(1, begin_ * data_.hidden, data_.hidden);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void InitFp32Weights()
    {
        InitFp32WeightsImpl<false>();
    }
    __aicore__ __attribute__((noinline)) void ProcessFp32CachedRowBody(uint64_t row)
    {
        const uint32_t count = data_.hidden;
        const uint64_t offset = row * data_.hidden;
        ResetSquares();
        AccumulateSquares(count);
        LaunchRstd();
        WriteHalf(sumOut_, offset, count);
        const float rstd = WaitRstd(count);
        auto sum = sumBuffer_.Get<float>();
        auto expanded = shortWeightsBuffer_.Get<float>();
        Muls(sum, sum, rstd, count);
        PipeBarrier<PIPE_V>();
        Mul(sum, sum, expanded, count);
        PipeBarrier<PIPE_V>();
        WriteHalf(normOut_, offset, count);
        for (uint32_t lane = 0; lane < 2; ++lane) {
            auto work = workBuffer_.Get<float>();
            auto aux = auxBuffer_.Get<float>();
            Mul(work, sum, expanded[(lane + 1) * data_.tileLength], count);
            PipeBarrier<PIPE_V>();
            Abs(aux, work, count);
            PipeBarrier<PIPE_V>();
            FastReduceMax1D(reduceBuffer_.Get<float>(), aux, reduceScratch_.Get<float>(), count);
            const float scale = ReadReduction() / 127.0f;
            WriteScale(lane, row, scale);
            WriteQuant(lane, offset, count, scale);
        }
    }
    __aicore__ inline void ProcessFp32CachedRow(uint64_t row)
    {
        LoadSum(row * data_.hidden, data_.hidden);
        ProcessFp32CachedRowBody(row);
    }
    __aicore__ __attribute__((noinline)) void ProcessRowBody(uint64_t row)
    {
        const uint32_t count = data_.hidden;
        const uint64_t offset = row * data_.hidden;
        ResetSquares();
        AccumulateSquares(count);
        LaunchRstd();
        WriteHalf(sumOut_, offset, count);
        const float rstd = WaitRstd(count);
        Normalize(0, count, rstd);
        WriteHalf(normOut_, offset, count);
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const float scale = QuantMax(lane, 0, count) / 127.0f;
            WriteScale(lane, row, scale);
            WriteQuant(lane, offset, count, scale);
        }
    }
    __aicore__ inline void ProcessRow(uint64_t row)
    {
        LoadSum(row * data_.hidden, data_.hidden);
        ProcessRowBody(row);
    }
    __aicore__ inline void ProcessCachedWideRow(uint64_t row, bool hasNextRow)
    {
        const uint64_t base = row * data_.hidden;
        const uint32_t c0 = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden));
        auto cached = sumBuffer_.Get<float>();
        auto work = workBuffer_.Get<float>();
        auto aux = auxBuffer_.Get<float>();
        auto red = reduceBuffer_.Get<float>();
        ResetSquares();
        uint64_t lastCol = 0;
        uint32_t lastCount = 0;
        for (uint64_t column = 0; column < data_.hidden; column += data_.tileLength) {
            const uint32_t count = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden - column));
            const uint64_t nextCol = column + data_.tileLength;
            if (nextCol < data_.hidden) {
                const uint32_t nextCount = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden - nextCol));
                LoadSumIntoPipelined<true, true>(cached[column], base + column, count, base + nextCol, nextCount);
                WriteHalfFrom(sumOut_, base + column, count, cached[column]);
                AccumulateSquaresFrom(cached[column], count);
            } else {
                lastCol = column;
                lastCount = count;
                LoadSumIntoPipelined<true, false>(cached[lastCol], base + lastCol, lastCount, 0, 0);
                EnqueueWeight(0, 0, c0);
                AccumulateSquaresFrom(cached[lastCol], lastCount);
                LaunchRstd();
                WriteHalfFrom(sumOut_, base + lastCol, lastCount, cached[lastCol]);
            }
        }
        const float rstd = WaitRstd(lastCount);
        for (uint64_t column = 0; column < data_.hidden; column += data_.tileLength) {
            const uint32_t count = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden - column));
            Muls(cached[column], cached[column], rstd, count);
            ConsumeWeight(count);
            Mul(cached[column], cached[column], work, count);
            PipeBarrier<PIPE_V>();
            EnqueueWeight(1, column, count);
            WriteHalfFrom(normOut_, base + column, count, cached[column]);
            for (uint32_t lane = 0; lane < 2; ++lane) {
                ConsumeWeight(count);
                Mul(work, cached[column], work, count);
                if (lane == 0) {
                    EnqueueWeight(2, column, count);
                } else if (column + data_.tileLength < data_.hidden) {
                    const uint64_t nextCol = column + data_.tileLength;
                    const uint32_t nextCount = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden - nextCol));
                    EnqueueWeight(0, nextCol, nextCount);
                }
                PipeBarrier<PIPE_V>();
                Abs(aux, work, count);
                PipeBarrier<PIPE_V>();
                if (column == 0) {
                    FastReduceMax1D(red[lane * 8], aux, reduceScratch_.Get<float>(), count);
                } else {
                    FastReduceMax1D(red[16], aux, reduceScratch_.Get<float>(), count);
                    PipeBarrier<PIPE_V>();
                    Max(red[lane * 8], red[lane * 8], red[16], 8);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_S>(vecToScalar_);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        const float scale[2] = {red.GetValue(0) / 127.0f, red.GetValue(8) / 127.0f};
        // workBuffer_ still holds cached[lastCol] * smooth2[lastCol] from Pass 2.
        EnqueueWeight(1, 0, c0);
        WriteScale(1, row, scale[1]);
        WriteQuantNoInline(1, base + lastCol, lastCount, scale[1]);
        WriteScale(0, row, scale[0]);
        for (uint64_t column = 0; column < data_.hidden; column += data_.tileLength) {
            const uint32_t count = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden - column));
            for (uint32_t lane = 0; lane < 2; ++lane) {
                if (column == lastCol && lane == 1) continue;
                ConsumeWeight(count);
                Mul(work, cached[column], work, count);
                PipeBarrier<PIPE_V>();
                if (lane == 0 && column < lastCol) {
                    EnqueueWeight(2, column, count);
                } else if (lane == 1 && column + data_.tileLength <= lastCol) {
                    const uint64_t nextCol = column + data_.tileLength;
                    const uint32_t nextCount = static_cast<uint32_t>(Min(data_.tileLength, data_.hidden - nextCol));
                    EnqueueWeight(1, nextCol, nextCount);
                } else if (hasNextRow) {
                    const uint64_t nextBase = (row + 1) * data_.hidden;
                    EnqueueInput(0, nextBase, c0);
                    EnqueueInput(1, nextBase, c0);
                }
                WriteQuantNoInline(lane, base + column, count, scale[lane]);
            }
        }
    }
    __aicore__ inline void ProcessWideRow(uint64_t row)
    {
        const uint64_t base = row * data_.hidden;
        ResetSquares();
        for (uint64_t column = 0; column < data_.hidden; column += data_.tileLength) {
            const uint32_t count = Min(data_.tileLength, data_.hidden - column);
            LoadSum(base + column, count);
            AccumulateSquares(count);
        }
        LaunchRstd();
        const float rstd = WaitRstd((data_.hidden - 1) % data_.tileLength + 1);
        float maxima[2] = {0.0f, 0.0f};
        for (uint64_t column = 0; column < data_.hidden; column += data_.tileLength) {
            const uint32_t count = Min(data_.tileLength, data_.hidden - column);
            LoadSum(base + column, count);
            WriteHalf(sumOut_, base + column, count);
            Normalize(column, count, rstd);
            WriteHalf(normOut_, base + column, count);
            for (uint32_t lane = 0; lane < 2; ++lane) {
                const float maximum = QuantMax(lane, column, count);
                maxima[lane] = maximum > maxima[lane] ? maximum : maxima[lane];
            }
        }
        const float scale[2] = {maxima[0] / 127.0f, maxima[1] / 127.0f};
        for (uint64_t column = 0; column < data_.hidden; column += data_.tileLength) {
            const uint32_t count = Min(data_.tileLength, data_.hidden - column);
            LoadSum(base + column, count);
            Normalize(column, count, rstd);
            for (uint32_t lane = 0; lane < 2; ++lane) {
                LoadWeight(lane + 1, column, count);
                Mul(workBuffer_.Get<float>(), sumBuffer_.Get<float>(), workBuffer_.Get<float>(), count);
                PipeBarrier<PIPE_V>();
                WriteQuant(lane, base + column, count, scale[lane], 0, column);
            }
        }
        WriteScale(0, row, scale[0]);
        WriteScale(1, row, scale[1]);
    }
    __aicore__ inline uint32_t ShortStride()
    {
        return (data_.hidden + 15) / 16 * 16;
    }
    __aicore__ inline void InitShortWeights()
    {
        const uint32_t stride = ShortStride();
        auto expanded = shortWeightsBuffer_.Get<float>();
        auto work = workBuffer_.Get<float>();
        for (uint32_t w = 0; w < 3; ++w) {
            auto local = inputQueue_.AllocTensor<T>();
            CopyInput(local, weights_[w], 0, data_.hidden);
            inputQueue_.EnQue(local);
            local = inputQueue_.DeQue<T>();
            Cast(work, local, RoundMode::CAST_NONE, stride);
            inputQueue_.FreeTensor(local);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < data_.batchRows; ++r)
                Muls(expanded[w * data_.tileLength + r * stride], work, 1.0f, stride);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void EnqueueShortInput(uint32_t input, uint64_t offset, uint32_t rows)
    {
        auto local = inputQueue_.AllocTensor<T>();
        DataCopyExtParams copy{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0,
            static_cast<uint8_t>((16 - data_.hidden % 16) % 16), 0};
        DataCopyPad(local, inputs_[input][offset], copy, pad);
        inputQueue_.EnQue(local);
    }
    __aicore__ inline void LoadShortSum(uint64_t offset, uint32_t rows)
    {
        const uint32_t n = rows * ShortStride();
        auto sum = sumBuffer_.Get<float>();
        auto work = workBuffer_.Get<float>();
        EnqueueShortInput(0, offset, rows);
        EnqueueShortInput(1, offset, rows);
        auto local = inputQueue_.DeQue<T>();
        Cast(sum, local, RoundMode::CAST_NONE, n);
        inputQueue_.FreeTensor(local);
        for (uint32_t i = 1; i < inputCount_; ++i) {
            local = inputQueue_.DeQue<T>();
            Cast(work, local, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, n);
            PipeBarrier<PIPE_V>();
            inputQueue_.FreeTensor(local);
            if (i + 1 < inputCount_) EnqueueShortInput(i + 1, offset, rows);
        }
    }
    __aicore__ inline bool LaunchShortRstd(uint32_t rows)
    {
        const uint32_t stride = ShortStride();
        auto work = workBuffer_.Get<float>();
        auto part = rowStatsBuffer_.Get<float>();
        Mul(work, sumBuffer_.Get<float>(), sumBuffer_.Get<float>(), rows * stride);
        PipeBarrier<PIPE_V>();
        const bool includeSub16 = BatchedCascadeParts(part, work, auxBuffer_.Get<float>(),
                                                      rows, stride, data_.hidden);
        SetFlag<HardEvent::V_S>(vecToScalar_);
        return includeSub16;
    }
    __aicore__ inline void WriteShortHalf(const GlobalTensor<T>& output, uint64_t offset,
                                         uint32_t rows)
    {
        auto local = outputQueue_.AllocTensor<T>();
        Cast(local, sumBuffer_.Get<float>(), RoundMode::CAST_RINT, rows * ShortStride());
        outputQueue_.EnQue(local);
        local = outputQueue_.DeQue<T>();
        DataCopyExtParams copy{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};
        DataCopyPad(output[offset], local, copy);
        outputQueue_.FreeTensor(local);
    }
    __aicore__ inline void QuantizeShort(uint32_t lane, uint64_t row, uint32_t rows)
    {
        const uint32_t stride = ShortStride();
        const uint32_t n = rows * stride;
        const uint32_t vecRows = (rows + 7) / 8 * 8;
        auto work = workBuffer_.Get<float>();
        auto aux = auxBuffer_.Get<float>();
        auto reductions = reduceBuffer_.Get<float>();
        Mul(work, sumBuffer_.Get<float>(),
            shortWeightsBuffer_.Get<float>()[(lane + 1) * data_.tileLength], n);
        PipeBarrier<PIPE_V>();
        Abs(aux, work, n);
        PipeBarrier<PIPE_V>();
        BatchedReduceMax(reductions, aux, reduceScratch_.Get<float>(), rows, stride, data_.hidden);
        SetFlag<HardEvent::V_S>(vecToScalar_);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        auto scales = scaleQueue_.AllocTensor<float>();
        float scalesArr[32];
        float invArr[32];
        float hiArr[32];
        float loArr[32];
        bool allFast = true;
        for (uint32_t r = 0; r < rows; ++r) {
            const float s = reductions.GetValue(r) / 127.0f;
            scalesArr[r] = s;
            scales.SetValue(r, s);
            if (!IsFastQuantVal(s)) {
                allFast = false;
            } else {
                SharedFloatBits sh;
                sh.f = s;
                sh.u &= 0xffffff00U;
                invArr[r] = 1.0f / s;
                hiArr[r] = -0.5f * sh.f;
                loArr[r] = -0.5f * (s - sh.f);
            }
        }
        SetFlag<HardEvent::S_V>(scalarToVector_);
        WaitFlag<HardEvent::S_V>(scalarToVector_);
        Adds(scales, scales, 0.0f, vecRows);
        scaleQueue_.EnQue(scales);
        scales = scaleQueue_.DeQue<float>();
        DataCopyExtParams scaleCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        DataCopyPad(scales_[lane][row], scales, scaleCopy);
        scaleQueue_.FreeTensor(scales);
        RHalfExactShortRows(aux, work, scalesArr, invArr, hiArr, loArr, allFast, rows, stride);
        Mins(aux, aux, 127.0f, n);
        PipeBarrier<PIPE_V>();
        Maxs(aux, aux, -128.0f, n);
        PipeBarrier<PIPE_V>();
        Cast(aux, aux, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        auto exactHalf = work.template ReinterpretCast<half>();
        Cast(exactHalf, aux, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        auto local = outputQueue_.AllocTensor<int8_t>();
        const uint32_t quantStride = (data_.hidden + 31) / 32 * 32;
        if (stride == quantStride)
            Cast(local, exactHalf, RoundMode::CAST_TRUNC, n);
        else
            for (uint32_t r = 0; r < rows; ++r)
                Cast(local[r * quantStride], exactHalf[r * stride], RoundMode::CAST_TRUNC, data_.hidden);
        outputQueue_.EnQue(local);
        local = outputQueue_.DeQue<int8_t>();
        DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(data_.hidden), 0, 0, 0};
        DataCopyPad(quant_[lane][row * data_.hidden], local, copy);
        outputQueue_.FreeTensor(local);
    }
    __aicore__ inline void ProcessShortBatch(uint64_t row, uint32_t rows)
    {
        const uint32_t stride = ShortStride();
        const uint32_t n = rows * stride;
        LoadShortSum(row * data_.hidden, rows);
        const bool includeSub16 = LaunchShortRstd(rows);
        WriteShortHalf(sumOut_, row * data_.hidden, rows);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        auto sum = sumBuffer_.Get<float>();
        auto work = workBuffer_.Get<float>();
        auto part = rowStatsBuffer_.Get<float>();
        for (uint32_t r = 0; r < rows; ++r) {
            const float total = ExactReduce16Scalar(part, work, r, stride, data_.hidden, includeSub16);
            const float rstd = ScalarExactRstd(total, data_.hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
            Muls(sum[r * stride], sum[r * stride], rstd, stride);
        }
        PipeBarrier<PIPE_V>();
        Mul(sum, sum, shortWeightsBuffer_.Get<float>(), n);
        PipeBarrier<PIPE_V>();
        WriteShortHalf(normOut_, row * data_.hidden, rows);
        for (uint32_t lane = 0; lane < 2; ++lane) {
            QuantizeShort(lane, row, rows);
        }
    }
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inputQueue_;
    TQue<QuePosition::VECIN, 1> weightQueue_;
    TQue<QuePosition::VECOUT, 2> outputQueue_;
    TQue<QuePosition::VECOUT, 2> scaleQueue_;
    TBuf<TPosition::VECCALC> sumBuffer_, workBuffer_, auxBuffer_, reduceBuffer_, reduceScratch_, cascadeBuffer_;
    TBuf<TPosition::VECCALC> shortWeightsBuffer_, rowStatsBuffer_;
    GlobalTensor<T> inputs_[6], weights_[3], sumOut_, normOut_;
    GlobalTensor<int8_t> quant_[2];
    GlobalTensor<float> scales_[2];
    LocalTensor<T> cachedWeights_;
    MultiAddRmsNormDynamicQuantTilingData data_;
    uint32_t inputCount_ = 2;
    uint64_t leafCount_ = 0;
    uint64_t begin_ = 0, end_ = 0;
    event_t vecToScalar_, scalarToVector_;
};

// Medium rows share FP32 channel weights and synchronize reductions by batch.
template <typename T, bool allowStreaming = false>
class MediumBatchRows {
public:
    __aicore__ inline void Init(
        GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
        GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
        const MultiAddRmsNormDynamicQuantTilingData* data, TPipe* pipe)
    {
        data_ = *data;
        begin_ = data_.rows * GetBlockIdx() / GetBlockNum();
        end_ = data_.rows * (GetBlockIdx() + 1) / GetBlockNum();
        if (begin_ >= end_) return;
        GM_ADDR addresses[6] = {x1a, x2, x1b, x1c, x1d, x1e};
        inputs_[0].SetGlobalBuffer((__gm__ T*)addresses[0]);
        inputs_[1].SetGlobalBuffer((__gm__ T*)addresses[1]);
        for (uint32_t i = 0; i < 4; ++i) {
            if ((data_.optionalMask & (1U << i)) != 0)
                inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)addresses[i + 2]);
        }
        weights_[0].SetGlobalBuffer((__gm__ T*)gamma);
        weights_[1].SetGlobalBuffer((__gm__ T*)smooth1);
        weights_[2].SetGlobalBuffer((__gm__ T*)smooth2);
        quant_[0].SetGlobalBuffer((__gm__ int8_t*)y1);
        quant_[1].SetGlobalBuffer((__gm__ int8_t*)y2);
        sumOut_.SetGlobalBuffer((__gm__ T*)x);
        normOut_.SetGlobalBuffer((__gm__ T*)y);
        scales_[0].SetGlobalBuffer((__gm__ float*)scale1);
        scales_[1].SetGlobalBuffer((__gm__ float*)scale2);
        const uint32_t n = data_.tileLength;
        const uint32_t bankPad = ((n * sizeof(float)) % 512U == 0U &&
                                  n * 20U + WeightStride() * 12U + 5120U <= 196608U) ? 256U : 0U;
        pipe->InitBuffer(inputQueue_, 2, n * sizeof(T));
        pipe->InitBuffer(outputQueue_, 2, n * sizeof(T));
        pipe->InitBuffer(scaleQueue_, 2, (data_.batchRows + 7) / 8 * 32);
        pipe->InitBuffer(sumBuffer_, n * sizeof(float) + bankPad);
        pipe->InitBuffer(workBuffer_, n * sizeof(float) + bankPad);
        pipe->InitBuffer(auxBuffer_, n * sizeof(float));
        pipe->InitBuffer(reduceBuffer_, data_.batchRows * 32);
        if constexpr (allowStreaming) {
            pipe->InitBuffer(cascadeBuffer_, 64);
        }
        const uint32_t scratchFloats = BatchedReduceScratchFloats(n, data_.batchRows, ShortStride());
        pipe->InitBuffer(reduceScratch_, scratchFloats * sizeof(float));
        pipe->InitBuffer(shortWeightsBuffer_, 3 * WeightStride() * sizeof(float));
        pipe->InitBuffer(rowStatsBuffer_, data_.batchRows * 96);
        vecToScalar_ = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_S));
        scalarToVector_ = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_V));
    }
    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        if constexpr (allowStreaming) {
            InitShortWeights<true>();
            uint64_t row = begin_;
            for (; row + data_.batchRows < end_; row += data_.batchRows) {
                const uint64_t nextRow = row + data_.batchRows;
                const uint32_t nextRows = static_cast<uint32_t>(Min(data_.batchRows, end_ - nextRow));
                LoadShortSum<true, true>(row * data_.hidden, data_.batchRows, nextRow * data_.hidden, nextRows);
                ProcessShortBatchBodyNoInline(row, data_.batchRows);
            }
            const uint32_t lastRows = static_cast<uint32_t>(end_ - row);
            LoadShortSum<true, false>(row * data_.hidden, lastRows, 0, 0);
            ProcessShortBatchBodyNoInline(row, lastRows);
        } else {
            InitShortWeights<true>();
            for (uint64_t row = begin_; row < end_; row += data_.batchRows) {
                const uint32_t rows = static_cast<uint32_t>(Min(data_.batchRows, end_ - row));
                const uint64_t nextRow = row + data_.batchRows;
                const uint32_t nextRows = (nextRow < end_)
                    ? static_cast<uint32_t>(Min(data_.batchRows, end_ - nextRow))
                    : 0;
                LoadShortSum<true, false>(row * data_.hidden, rows, nextRow * data_.hidden, nextRows);
                ProcessShortBatchBody(row, rows);
            }
        }
    }
private:
    __aicore__ inline uint64_t Min(uint64_t a, uint64_t b) { return a < b ? a : b; }
    __aicore__ inline void CopyInput(const LocalTensor<T>& local, const GlobalTensor<T>& global,
                                     uint64_t offset, uint32_t count)
    {
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>((16 - count % 16) % 16), 0};
        DataCopyPad(local, global[offset], copy, pad);
    }
    __aicore__ inline uint32_t ShortStride()
    {
        return (data_.hidden + 15) / 16 * 16;
    }
    __aicore__ inline uint32_t WeightStride() { return (data_.hidden + 63) / 64 * 64; }
    template <bool preloadFirst>
    __aicore__ inline void InitShortWeights()
    {
        auto weights = shortWeightsBuffer_.Get<float>();
        if constexpr (!allowStreaming && preloadFirst) {
            const uint32_t firstRows = static_cast<uint32_t>(Min(data_.batchRows, end_ - begin_));
            auto local = inputQueue_.AllocTensor<T>();
            CopyInput(local, weights_[0], 0, data_.hidden);
            inputQueue_.EnQue(local);
#pragma clang loop unroll(disable)
            for (uint32_t w = 0; w < 3; ++w) {
                if (w + 1 < 3) {
                    auto nextW = inputQueue_.AllocTensor<T>();
                    CopyInput(nextW, weights_[w + 1], 0, data_.hidden);
                    inputQueue_.EnQue(nextW);
                }
                local = inputQueue_.DeQue<T>();
                Cast(weights[w * WeightStride()], local, RoundMode::CAST_NONE, ShortStride());
                inputQueue_.FreeTensor(local);
                if (w >= 1) {
                    EnqueueShortInput(w - 1, begin_ * data_.hidden, firstRows);
                }
            }
            PipeBarrier<PIPE_V>();
            return;
        }
        auto local0 = inputQueue_.AllocTensor<T>();
        CopyInput(local0, weights_[0], 0, data_.hidden);
        inputQueue_.EnQue(local0);
        auto local1 = inputQueue_.AllocTensor<T>();
        CopyInput(local1, weights_[1], 0, data_.hidden);
        inputQueue_.EnQue(local1);
        local0 = inputQueue_.DeQue<T>();
        Cast(weights[0], local0, RoundMode::CAST_NONE, ShortStride());
        inputQueue_.FreeTensor(local0);
        auto local2 = inputQueue_.AllocTensor<T>();
        CopyInput(local2, weights_[2], 0, data_.hidden);
        inputQueue_.EnQue(local2);
        local1 = inputQueue_.DeQue<T>();
        Cast(weights[WeightStride()], local1, RoundMode::CAST_NONE, ShortStride());
        inputQueue_.FreeTensor(local1);
        if constexpr (preloadFirst) {
            const uint32_t firstRows = static_cast<uint32_t>(Min(data_.batchRows, end_ - begin_));
            EnqueueShortInput(0, begin_ * data_.hidden, firstRows);
        }
        local2 = inputQueue_.DeQue<T>();
        Cast(weights[2 * WeightStride()], local2, RoundMode::CAST_NONE, ShortStride());
        inputQueue_.FreeTensor(local2);
        if constexpr (preloadFirst) {
            const uint32_t firstRows = static_cast<uint32_t>(Min(data_.batchRows, end_ - begin_));
            EnqueueShortInput(1, begin_ * data_.hidden, firstRows);
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void EnqueueShortInput(uint32_t input, uint64_t offset, uint32_t rows)
    {
        auto local = inputQueue_.AllocTensor<T>();
        DataCopyExtParams copy{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0,
            static_cast<uint8_t>((16 - data_.hidden % 16) % 16), 0};
        DataCopyPad(local, inputs_[input][offset], copy, pad);
        inputQueue_.EnQue(local);
    }
    template <bool preloaded, bool hasNext>
    __aicore__ inline void LoadShortSum(uint64_t offset, uint32_t rows,
                                        uint64_t nextOffset, uint32_t nextRows)
    {
        const uint32_t n = rows * ShortStride();
        auto sum = sumBuffer_.Get<float>();
        auto work = workBuffer_.Get<float>();
        if constexpr (!allowStreaming) {
            for (uint32_t i = 0; i < inputCount_; ++i) {
                auto local = inputQueue_.DeQue<T>();
                Cast(i == 0 ? sum : work, local, RoundMode::CAST_NONE, n);
                inputQueue_.FreeTensor(local);
                if (i + 2 < inputCount_) {
                    EnqueueShortInput(i + 2, offset, rows);
                } else if (nextRows != 0) {
                    EnqueueShortInput((i + 2) - inputCount_, nextOffset, nextRows);
                }
                if (i != 0) {
                    PipeBarrier<PIPE_V>();
                    Add(sum, sum, work, n);
                    PipeBarrier<PIPE_V>();
                }
            }
            return;
        }
        if constexpr (!preloaded) {
            EnqueueShortInput(0, offset, rows);
            EnqueueShortInput(1, offset, rows);
        }
        auto local = inputQueue_.DeQue<T>();
        Cast(sum, local, RoundMode::CAST_NONE, n);
        inputQueue_.FreeTensor(local);
        if (2 < inputCount_) {
            EnqueueShortInput(2, offset, rows);
        } else if constexpr (hasNext) {
            EnqueueShortInput(0, nextOffset, nextRows);
        }
        for (uint32_t i = 1; i < inputCount_; ++i) {
            local = inputQueue_.DeQue<T>();
            Cast(work, local, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, n);
            PipeBarrier<PIPE_V>();
            inputQueue_.FreeTensor(local);
            if (i + 2 < inputCount_) {
                EnqueueShortInput(i + 2, offset, rows);
            } else if constexpr (hasNext) {
                EnqueueShortInput((i + 2) - inputCount_, nextOffset, nextRows);
            }
        }
    }
    __aicore__ inline bool LaunchShortRstd(uint32_t rows)
    {
        const uint32_t stride = ShortStride();
        auto work = workBuffer_.Get<float>();
        auto part = rowStatsBuffer_.Get<float>();
        Mul(work, sumBuffer_.Get<float>(), sumBuffer_.Get<float>(), rows * stride);
        PipeBarrier<PIPE_V>();
        const bool includeSub16 = BatchedCascadeParts<!allowStreaming>(part, work, auxBuffer_.Get<float>(),
                                                                       rows, stride, data_.hidden);
        SetFlag<HardEvent::V_S>(vecToScalar_);
        return includeSub16;
    }
    __aicore__ inline void WriteShortHalf(const GlobalTensor<T>& output, uint64_t offset,
                                         uint32_t rows)
    {
        auto local = outputQueue_.AllocTensor<T>();
        Cast(local, sumBuffer_.Get<float>(), RoundMode::CAST_RINT, rows * ShortStride());
        outputQueue_.EnQue(local);
        local = outputQueue_.DeQue<T>();
        DataCopyExtParams copy{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};
        DataCopyPad(output[offset], local, copy);
        outputQueue_.FreeTensor(local);
    }
    __aicore__ inline void QuantizeShort(uint32_t lane, uint64_t row, uint32_t rows)
    {
        const uint32_t stride = ShortStride();
        const uint32_t n = rows * stride;
        const uint32_t vecRows = (rows + 7) / 8 * 8;
        auto work = workBuffer_.Get<float>();
        auto aux = auxBuffer_.Get<float>();
        auto reductions = reduceBuffer_.Get<float>();
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        auto smooth = shortWeightsBuffer_.Get<float>()[(lane + 1) * WeightStride()];
        if ((stride & 63U) == 0U) {
            const uint8_t r8 = static_cast<uint8_t>(stride / 64);
            SetVectorMask<float>(64);
            for (uint32_t r = 0; r < rows; ++r) {
                Mul<float, false>(work[r * stride], sumBuffer_.Get<float>()[r * stride],
                                  smooth, 64ULL, r8, {1, 1, 1, 8, 8, 8});
            }
            ResetMask();
        } else {
            for (uint32_t r = 0; r < rows; ++r)
                Mul(work[r * stride], sumBuffer_.Get<float>()[r * stride], smooth, stride);
        }
#else
        for (uint32_t r = 0; r < rows; ++r)
            Mul(work[r * stride], sumBuffer_.Get<float>()[r * stride],
                shortWeightsBuffer_.Get<float>()[(lane + 1) * WeightStride()], stride);
#endif
        PipeBarrier<PIPE_V>();
        Abs(aux, work, n);
        PipeBarrier<PIPE_V>();
        BatchedReduceMax<!allowStreaming, 2U>(reductions, aux, reduceScratch_.Get<float>(), rows, stride, data_.hidden);
        SetFlag<HardEvent::V_S>(vecToScalar_);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        auto scales = scaleQueue_.AllocTensor<float>();
        float scalesArr[32];
        float invArr[32];
        float hiArr[32];
        float loArr[32];
        bool allFast = true;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        const bool aligned64 = (stride & 63U) == 0U;
        const uint8_t r8 = static_cast<uint8_t>(stride / 64);
        if (aligned64) SetVectorMask<float>(64);
#endif
        for (uint32_t r = 0; r < rows; ++r) {
            const float s = reductions.GetValue(r) / 127.0f;
            scalesArr[r] = s;
            scales.SetValue(r, s);
            if (!IsFastQuantVal(s)) {
                allFast = false;
            } else {
                SharedFloatBits sh;
                sh.f = s;
                sh.u &= 0xffffff00U;
                const float inv = 1.0f / s;
                invArr[r] = inv;
                hiArr[r] = -0.5f * sh.f;
                loArr[r] = -0.5f * (s - sh.f);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                if (aligned64) {
                    Muls<float, false>(aux[r * stride], work[r * stride], 2.0f * inv,
                                       64ULL, r8, {1, 1, 8, 8});
                } else {
                    Muls(aux[r * stride], work[r * stride], 2.0f * inv, stride);
                }
#else
                Muls(aux[r * stride], work[r * stride], 2.0f * inv, stride);
#endif
            }
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (aligned64) ResetMask();
#endif
        SetFlag<HardEvent::S_V>(scalarToVector_);
        if (allFast) {
            RHalfExactShortRowsAfterMuls(aux, work, invArr, hiArr, loArr, rows, stride);
        } else {
            PipeBarrier<PIPE_V>();
            RHalfExactShortRowsFallback(aux, work, scalesArr, rows, stride);
        }
        if (!allFast) {
            Mins(aux, aux, 127.0f, n);
            PipeBarrier<PIPE_V>();
            Maxs(aux, aux, -128.0f, n);
            PipeBarrier<PIPE_V>();
        }
        Cast(aux, aux, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        auto exactHalf = work.template ReinterpretCast<half>();
        Cast(exactHalf, aux, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::S_V>(scalarToVector_);
        Adds(scales, scales, 0.0f, vecRows);
        scaleQueue_.EnQue(scales);
        scales = scaleQueue_.DeQue<float>();
        DataCopyExtParams scaleCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        DataCopyPad(scales_[lane][row], scales, scaleCopy);
        scaleQueue_.FreeTensor(scales);
        auto local = outputQueue_.AllocTensor<int8_t>();
        const uint32_t quantStride = (data_.hidden + 31) / 32 * 32;
        if (stride == quantStride)
            Cast(local, exactHalf, RoundMode::CAST_TRUNC, n);
        else
            for (uint32_t r = 0; r < rows; ++r)
                Cast(local[r * quantStride], exactHalf[r * stride], RoundMode::CAST_TRUNC, data_.hidden);
        outputQueue_.EnQue(local);
        local = outputQueue_.DeQue<int8_t>();
        DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(data_.hidden), 0, 0, 0};
        DataCopyPad(quant_[lane][row * data_.hidden], local, copy);
        outputQueue_.FreeTensor(local);
    }
    __aicore__ __attribute__((noinline)) void ProcessShortBatchBodyNoInline(uint64_t row, uint32_t rows)
    {
        ProcessShortBatchBody(row, rows);
    }
    __aicore__ inline void ProcessShortBatchBody(uint64_t row, uint32_t rows)
    {
        const uint32_t stride = ShortStride();
        const bool includeSub16 = LaunchShortRstd(rows);
        WriteShortHalf(sumOut_, row * data_.hidden, rows);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        auto sum = sumBuffer_.Get<float>();
        auto work = workBuffer_.Get<float>();
        auto part = rowStatsBuffer_.Get<float>();
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        const bool aligned64 = (stride & 63U) == 0U;
        const uint8_t r8 = static_cast<uint8_t>(stride / 64);
        if (aligned64) SetVectorMask<float>(64);
        for (uint32_t r = 0; r < rows; ++r) {
            const float total = ExactReduce16Scalar(part, work, r, stride, data_.hidden, includeSub16);
            const float rstd = ScalarExactRstd(total, data_.hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
            if (aligned64) {
                Muls<float, false>(sum[r * stride], sum[r * stride], rstd,
                                   64ULL, r8, {1, 1, 8, 8});
            } else {
                Muls(sum[r * stride], sum[r * stride], rstd, stride);
            }
        }
        PipeBarrier<PIPE_V>();
        auto gamma = shortWeightsBuffer_.Get<float>();
        if (aligned64) {
            for (uint32_t r = 0; r < rows; ++r) {
                Mul<float, false>(sum[r * stride], sum[r * stride], gamma,
                                  64ULL, r8, {1, 1, 1, 8, 8, 8});
            }
            ResetMask();
        } else {
            for (uint32_t r = 0; r < rows; ++r)
                Mul(sum[r * stride], sum[r * stride], gamma, stride);
        }
        PipeBarrier<PIPE_V>();
#else
        for (uint32_t r = 0; r < rows; ++r) {
            const float total = ExactReduce16Scalar(part, work, r, stride, data_.hidden, includeSub16);
            const float rstd = ScalarExactRstd(total, data_.hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
            Muls(sum[r * stride], sum[r * stride], rstd, stride);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < rows; ++r)
            Mul(sum[r * stride], sum[r * stride], shortWeightsBuffer_.Get<float>(), stride);
        PipeBarrier<PIPE_V>();
#endif
        WriteShortHalf(normOut_, row * data_.hidden, rows);
#pragma clang loop unroll(disable)
        for (uint32_t lane = 0; lane < 2; ++lane) {
            QuantizeShort(lane, row, rows);
        }
    }
    TQue<QuePosition::VECIN, 2> inputQueue_;
    TQue<QuePosition::VECOUT, 2> outputQueue_, scaleQueue_;
    TBuf<TPosition::VECCALC> sumBuffer_, workBuffer_, auxBuffer_, reduceBuffer_, reduceScratch_, cascadeBuffer_;
    TBuf<TPosition::VECCALC> shortWeightsBuffer_, rowStatsBuffer_;
    GlobalTensor<T> inputs_[6], weights_[3], sumOut_, normOut_;
    GlobalTensor<int8_t> quant_[2];
    GlobalTensor<float> scales_[2];
    MultiAddRmsNormDynamicQuantTilingData data_;
    uint32_t inputCount_ = 2;
    uint64_t begin_ = 0, end_ = 0;
    event_t vecToScalar_, scalarToVector_;
};
// Tiny ordinary rows use a fixed input count without changing the v11 classes.

template <typename T, uint32_t InputCount>
class FixedInputRows {
    static_assert(InputCount == 2 || InputCount == 3, "Two/three-input flat single-batch variant");
public:
    __aicore__ inline void Init(
        GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
        GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
        const MultiAddRmsNormDynamicQuantTilingData* data, TPipe* pipe)
    {
        data_ = *data;
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        if (data_.rows <= 0xFFFFULL && bnum <= 0xFFFFU) {
            const uint32_t rows32 = static_cast<uint32_t>(data_.rows);
            begin_ = (rows32 * bid) / bnum;
            end_ = (rows32 * (bid + 1U)) / bnum;
        } else {
            begin_ = data_.rows * bid / bnum;
            end_ = data_.rows * (bid + 1U) / bnum;
        }
        if (begin_ >= end_) return;
        inputs_[0].SetGlobalBuffer((__gm__ T*)x1a);
        inputs_[1].SetGlobalBuffer((__gm__ T*)x2);
        if constexpr (InputCount == 3) {
            GM_ADDR extra = (data_.optionalMask & 1U) ? x1b :
                (data_.optionalMask & 2U) ? x1c : (data_.optionalMask & 4U) ? x1d : x1e;
            inputs_[2].SetGlobalBuffer((__gm__ T*)extra);
        }
        weights_[0].SetGlobalBuffer((__gm__ T*)gamma);
        weights_[1].SetGlobalBuffer((__gm__ T*)smooth1);
        weights_[2].SetGlobalBuffer((__gm__ T*)smooth2);
        quant_[0].SetGlobalBuffer((__gm__ int8_t*)y1);
        quant_[1].SetGlobalBuffer((__gm__ int8_t*)y2);
        sumOut_.SetGlobalBuffer((__gm__ T*)x);
        normOut_.SetGlobalBuffer((__gm__ T*)y);
        scales_[0].SetGlobalBuffer((__gm__ float*)scale1);
        scales_[1].SetGlobalBuffer((__gm__ float*)scale2);
        rows_ = static_cast<uint32_t>(end_ - begin_);
        stride_ = (data_.hidden + 15U) & ~15U;
        qStride_ = (data_.hidden + 31U) & ~31U;
        const uint32_t rs = rows_ * stride_;
        const uint32_t qRows = 2U * rows_;
        const uint32_t qs = qRows * stride_;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint32_t inBytes = InputCount * rs * sizeof(T);
        const uint32_t outBytes = 2U * rs * sizeof(T) + 2U * rows_ * qStride_;
        ioBytes_ = inBytes > outBytes ? inBytes : outBytes;
        scVecFloats_ = (rows_ + 7U) & ~7U;
        redVecFloats_ = (qRows + 7U) & ~7U;
        scratchFloats_ = BatchedReduceScratchFloats(qs, qRows, stride_);
        constexpr uint32_t kBankPad = 256U;
        const uint32_t totalBytes =
            ioBytes_ +
            3U * stride_ * sizeof(T) +
            3U * stride_ * sizeof(float) +
            rs * sizeof(float) +
            2U * qsPad * sizeof(float) +
            3U * kBankPad +
            2U * scVecFloats_ * sizeof(float) +
            rows_ * 64U +
            2U * redVecFloats_ * sizeof(float) +
            scratchFloats_ * sizeof(float);
        pipe->InitBuffer(ub_, totalBytes);
        vecToScalar_ = static_cast<event_t>(0);
        scalarToStore_ = static_cast<event_t>(0);
        loadToVector_ = static_cast<event_t>(0);
        loadRestToVector_ = static_cast<event_t>(2);
        loadWeightsToVector_ = static_cast<event_t>(3);
        vecToStoreX_ = static_cast<event_t>(0);
        vecToStoreY_ = static_cast<event_t>(1);
        vecToStoreQ_ = static_cast<event_t>(2);
    }
    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        const uint32_t rows = rows_;
        const uint32_t hidden = data_.hidden;
        const uint32_t stride = stride_;
        const uint32_t qStride = qStride_;
        const uint32_t rs = rows * stride;
        const uint32_t qRows = 2U * rows;
        const uint32_t qs = qRows * stride;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint64_t baseOffset = begin_ * hidden;
        const uint32_t scVecFloats = scVecFloats_;
        const uint32_t redVecFloats = redVecFloats_;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t offWeights = ioBytes_;
        const uint32_t offFp32W = offWeights + 3U * stride * sizeof(T);
        const uint32_t offSum = offFp32W + 3U * stride * sizeof(float) + kBankPad;
        const uint32_t offWork = offSum + rs * sizeof(float) + kBankPad;
        const uint32_t offAux = offWork + qsPad * sizeof(float) + kBankPad;
        const uint32_t offOutSc = offAux + qsPad * sizeof(float);
        const uint32_t offPart = offOutSc + 2U * scVecFloats * sizeof(float);
        const uint32_t offRed = offPart + rows * 64U;
        const uint32_t offScratch = offRed + 2U * redVecFloats * sizeof(float);
        auto raw = ub_.Get<uint8_t>();
        auto inputs = raw[0].template ReinterpretCast<T>();
        auto outX = raw[0].template ReinterpretCast<T>();
        auto outY = raw[rs * sizeof(T)].template ReinterpretCast<T>();
        auto outQ = raw[2U * rs * sizeof(T)].template ReinterpretCast<int8_t>();
        auto rWeights = raw[offWeights].template ReinterpretCast<T>();
        auto fp32W = raw[offFp32W].template ReinterpretCast<float>();
        auto sum = raw[offSum].template ReinterpretCast<float>();
        auto work = raw[offWork].template ReinterpretCast<float>();
        auto aux = raw[offAux].template ReinterpretCast<float>();
        auto outSc = raw[offOutSc].template ReinterpretCast<float>();
        auto part = raw[offPart].template ReinterpretCast<float>();
        auto reductions = raw[offRed].template ReinterpretCast<float>();
        auto scratch = raw[offScratch].template ReinterpretCast<float>();
        const DataCopyExtParams inCopy = MakeCopyExtT<T>(rows, hidden);
        const DataCopyPadExtParams<T> inPad{true, 0, static_cast<uint8_t>((16U - (hidden & 15U)) & 15U), 0};
        DataCopyPad(inputs[0], inputs_[0][baseOffset], inCopy, inPad);
        SetFlag<HardEvent::MTE2_V>(loadToVector_);
        DataCopyPad(inputs[rs], inputs_[1][baseOffset], inCopy, inPad);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        if constexpr (InputCount == 3) {
            DataCopyPad(inputs[2U * rs], inputs_[2][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(loadRestToVector_);
        }
        const DataCopyExtParams wCopy{1, static_cast<uint32_t>(hidden * sizeof(T)), 0, 0, 0};
#pragma clang loop unroll(disable)
        for (uint32_t w = 0U; w < 3U; ++w) {
            DataCopyPad(rWeights[w * stride], weights_[w][0], wCopy, inPad);
        }
        SetFlag<HardEvent::MTE2_V>(loadWeightsToVector_);
        const bool useVecReduce = (rows >= 4U) && (rows <= 32U) && ((stride >> 3) <= 255U) &&
                                  (scratchFloats_ >= 160U) && (qs >= 2048U);
        if (useVecReduce) {
            InitReduceGatherIdx(scratch, rows, static_cast<event_t>(0));
        }
        WaitFlag<HardEvent::MTE2_V>(loadToVector_);
        Cast(sum, inputs[0], RoundMode::CAST_NONE, rs);
        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        Cast(work[0], inputs[rs], RoundMode::CAST_NONE, rs);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, work[0], rs);
        if constexpr (InputCount == 3) {
            WaitFlag<HardEvent::MTE2_V>(loadRestToVector_);
            Cast(work[rs], inputs[2U * rs], RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work[rs], rs);
        }
        PipeBarrier<PIPE_V>();
        Mul(work, sum, sum, rs);
        PipeBarrier<PIPE_V>();
        const bool includeSub16 = BatchedCascadePartsRaw<true>(raw, offPart, offWork, offAux, rows, stride, hidden);
        if (useVecReduce) {
            ExactReduce16OnVec(part, work, aux, scratch, rows, stride, hidden & ~15U, hidden,
                               includeSub16, data_.invHidden, data_.epsilon);
        }
        SetFlag<HardEvent::V_S>(vecToScalar_);
        Cast(outX, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(vecToStoreX_);
        WaitFlag<HardEvent::MTE2_V>(loadWeightsToVector_);
        Cast(fp32W, rWeights, RoundMode::CAST_NONE, 3U * stride);
        WaitFlag<HardEvent::V_MTE3>(vecToStoreX_);
        DataCopyPad(sumOut_[baseOffset], outX, inCopy);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        const uint8_t r8 = static_cast<uint8_t>(stride >> 6);
        const uint32_t tail = stride & 63U;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
        if (useVecReduce) {
            for (uint32_t r = 0U; r < rows; ++r) {
                const float rstd = FastExactRstdFromSqrt(
                    part.GetValue(r), part.GetValue(32U + r),
                    hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
                VecMulsRowFast(sum, sum, rstd, r * stride, r8, tail);
            }
        } else {
            const uint64_t offPW = static_cast<uint64_t>(offPart) | (static_cast<uint64_t>(offWork) << 32);
            for (uint32_t r = 0U; r < rows; ++r) {
                const uint64_t rDims = static_cast<uint64_t>(r) |
                                       (static_cast<uint64_t>(stride) << 16) |
                                       (static_cast<uint64_t>(hidden) << 32) |
                                       (static_cast<uint64_t>(includeSub16 ? 1U : 0U) << 48);
                const float rstd = ExactReduce16ScalarRstdRaw(
                    raw, offPW, rDims, data_.hiddenFloat, data_.invHidden, data_.epsilon);
                VecMulsRowFast(sum, sum, rstd, r * stride, r8, tail);
            }
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        PipeBarrier<PIPE_V>();
        VecMulBroadcastRows(sum, sum, fp32W[0], rows, stride);
        PipeBarrier<PIPE_V>();
        VecMulBroadcast2Rows(work[0], work[rs], sum, fp32W[stride], fp32W[2U * stride], rows, stride);
        PipeBarrier<PIPE_V>();
        Abs(aux, work, qs);
        PipeBarrier<PIPE_V>();
        BatchedReduceMaxRaw(raw, offRed, offAux, offScratch, qRows, stride, hidden);
        SetFlag<HardEvent::V_S>(vecToScalar_);
        Cast(outY, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(vecToStoreY_);
        WaitFlag<HardEvent::V_MTE3>(vecToStoreY_);
        DataCopyPad(normOut_[baseOffset], outY, inCopy);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        bool allFast = true;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
        for (uint32_t q = 0U; q < qRows; ++q) {
            const float s = reductions.GetValue(q) / 127.0f;
            if (q < rows) outSc.SetValue(q, s);
            else outSc.SetValue(scVecFloats + (q - rows), s);
            if (!IsFastQuantVal(s)) {
                allFast = false;
            } else {
                const float inv = 1.0f / s;
                VecMulsRowFast(aux, work, inv, q * stride, r8, tail);
            }
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        SetFlag<HardEvent::S_MTE3>(scalarToStore_);
        DataCopyExtParams scCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(scalarToStore_);
        DataCopyPad(scales_[0][begin_], outSc[0], scCopy);
        DataCopyPad(scales_[1][begin_], outSc[scVecFloats], scCopy);
        const uint32_t needSparseBytes = (qsPad <= 1024U) ? 128U : (((qsPad + 2047U) >> 11) << 8);
        const uint32_t scratchBytes = scratchFloats_ * sizeof(float);
        const bool useSparse = allFast && (qsPad >= 64U) && (qsPad <= 16384U) &&
                               (needSparseBytes <= scratchBytes);
        LocalTensor<half> exactHalf;
        if (useSparse) {
            SparseExactToHalfRaw<T, 1U>(
                raw, aux, work, scratch, offOutSc, scVecFloats, true,
                offAux, offScratch, offSum, offFp32W,
                qs, rows, 1U, stride, hidden, stride, vecToScalar_);
            exactHalf = aux.template ReinterpretCast<half>();
        } else {
            const uint64_t offAW = static_cast<uint64_t>(offAux) | (static_cast<uint64_t>(offWork) << 32);
            const uint64_t offSS = static_cast<uint64_t>(offOutSc) | (static_cast<uint64_t>(scVecFloats) << 32);
            const uint64_t fbDims = static_cast<uint64_t>(qRows) |
                                    (static_cast<uint64_t>(rows) << 16) |
                                    (static_cast<uint64_t>(stride) << 32);
            RHalfExactFallbackToHalfRaw(raw, offAW, offSS, fbDims);
            exactHalf = work.template ReinterpretCast<half>();
        }
        if (stride == qStride) {
            Cast(outQ, exactHalf, RoundMode::CAST_TRUNC, qs);
        } else {
            for (uint32_t r = 0U; r < qRows; ++r)
                Cast(outQ[r * qStride], exactHalf[r * stride],
                     RoundMode::CAST_TRUNC, hidden);
        }
        SetFlag<HardEvent::V_MTE3>(vecToStoreQ_);
        const DataCopyExtParams qCopy = MakeCopyExtQ(rows, hidden);
        WaitFlag<HardEvent::V_MTE3>(vecToStoreQ_);
        DataCopyPad(quant_[0][baseOffset], outQ[0], qCopy);
        DataCopyPad(quant_[1][baseOffset], outQ[rows * qStride], qCopy);
    }
private:
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<T> inputs_[InputCount], weights_[3], sumOut_, normOut_;
    GlobalTensor<int8_t> quant_[2];
    GlobalTensor<float> scales_[2];
    MultiAddRmsNormDynamicQuantTilingData data_;
    uint64_t begin_ = 0, end_ = 0;
    uint32_t rows_ = 0, stride_ = 0, qStride_ = 0, ioBytes_ = 0;
    uint32_t scVecFloats_ = 0, redVecFloats_ = 0, scratchFloats_ = 0;
    event_t vecToScalar_, scalarToStore_, loadToVector_, loadRestToVector_, loadWeightsToVector_, vecToStoreX_, vecToStoreY_, vecToStoreQ_;
};
// General-K single-batch flat-UB fused-2-lane kernel (reuses input buffer for outputs).
template <typename T>
class CompactRows {
public:
    __aicore__ inline void Init(
        GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
        GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
        const MultiAddRmsNormDynamicQuantTilingData* data, TPipe* pipe)
    {
        data_ = *data;
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        if (data_.rows <= 0xFFFFULL && bnum <= 0xFFFFU) {
            const uint32_t rows32 = static_cast<uint32_t>(data_.rows);
            begin_ = (rows32 * bid) / bnum;
            end_ = (rows32 * (bid + 1U)) / bnum;
        } else {
            begin_ = data_.rows * bid / bnum;
            end_ = data_.rows * (bid + 1U) / bnum;
        }
        if (begin_ >= end_) return;
        inputs_[0].SetGlobalBuffer((__gm__ T*)x1a);
        inputs_[1].SetGlobalBuffer((__gm__ T*)x2);
        uint64_t addrMaskT = reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2) |
                             reinterpret_cast<uint64_t>(gamma) | reinterpret_cast<uint64_t>(smooth1) |
                             reinterpret_cast<uint64_t>(smooth2) | reinterpret_cast<uint64_t>(x) |
                             reinterpret_cast<uint64_t>(y);
        if ((data_.optionalMask & 1U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1b); addrMaskT |= reinterpret_cast<uint64_t>(x1b); }
        if ((data_.optionalMask & 2U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1c); addrMaskT |= reinterpret_cast<uint64_t>(x1c); }
        if ((data_.optionalMask & 4U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1d); addrMaskT |= reinterpret_cast<uint64_t>(x1d); }
        if ((data_.optionalMask & 8U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1e); addrMaskT |= reinterpret_cast<uint64_t>(x1e); }
        weights_[0].SetGlobalBuffer((__gm__ T*)gamma);
        weights_[1].SetGlobalBuffer((__gm__ T*)smooth1);
        weights_[2].SetGlobalBuffer((__gm__ T*)smooth2);
        quant_[0].SetGlobalBuffer((__gm__ int8_t*)y1);
        quant_[1].SetGlobalBuffer((__gm__ int8_t*)y2);
        sumOut_.SetGlobalBuffer((__gm__ T*)x);
        normOut_.SetGlobalBuffer((__gm__ T*)y);
        scales_[0].SetGlobalBuffer((__gm__ float*)scale1);
        scales_[1].SetGlobalBuffer((__gm__ float*)scale2);
        alignedGmT_ = ((data_.hidden & 15U) == 0U) && ((addrMaskT & 31ULL) == 0ULL);
        alignedGmQ_ = ((data_.hidden & 31U) == 0U) &&
                      (((reinterpret_cast<uint64_t>(y1) | reinterpret_cast<uint64_t>(y2)) & 31ULL) == 0ULL);
        rows_ = static_cast<uint32_t>(end_ - begin_);
        stride_ = (data_.hidden + 15U) & ~15U;
        qStride_ = (data_.hidden + 31U) & ~31U;
        const uint32_t rs = rows_ * stride_;
        const uint32_t qRows = 2U * rows_;
        const uint32_t qs = qRows * stride_;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint32_t inBytes = inputCount_ * rs * sizeof(T);
        const uint32_t outBytes = 2U * rs * sizeof(T) + 2U * rows_ * qStride_;
        ioBytes_ = inBytes > outBytes ? inBytes : outBytes;
        scVecFloats_ = (rows_ + 7U) & ~7U;
        redVecFloats_ = (qRows + 7U) & ~7U;
        scratchFloats_ = BatchedReduceScratchFloats(qs, qRows, stride_);
        constexpr uint32_t kBankPad = 256U;
        const uint32_t totalBytes =
            ioBytes_ +
            3U * stride_ * sizeof(T) +
            3U * stride_ * sizeof(float) +
            rs * sizeof(float) +
            2U * qsPad * sizeof(float) +
            3U * kBankPad +
            2U * scVecFloats_ * sizeof(float) +
            rows_ * 64U +
            2U * redVecFloats_ * sizeof(float) +
            scratchFloats_ * sizeof(float);
        pipe->InitBuffer(ub_, totalBytes);
        vecToScalar_ = static_cast<event_t>(0);
        scalarToStore_ = static_cast<event_t>(0);
        loadToVector_ = static_cast<event_t>(0);
        loadRestToVector_ = static_cast<event_t>(2);
        loadWeightsToVector_ = static_cast<event_t>(3);
        vecToStoreX_ = static_cast<event_t>(0);
        vecToStoreY_ = static_cast<event_t>(1);
        vecToStoreQ_ = static_cast<event_t>(2);
    }
    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        const uint32_t rows = rows_;
        const uint32_t hidden = data_.hidden;
        const uint32_t stride = stride_;
        const uint32_t qStride = qStride_;
        const uint32_t rs = rows * stride;
        const uint32_t qRows = 2U * rows;
        const uint32_t qs = qRows * stride;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint64_t baseOffset = begin_ * hidden;
        const uint32_t scVecFloats = scVecFloats_;
        const uint32_t redVecFloats = redVecFloats_;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t offWeights = ioBytes_;
        const uint32_t offFp32W = offWeights + 3U * stride * sizeof(T);
        const uint32_t offSum = offFp32W + 3U * stride * sizeof(float) + kBankPad;
        const uint32_t offWork = offSum + rs * sizeof(float) + kBankPad;
        const uint32_t offAux = offWork + qsPad * sizeof(float) + kBankPad;
        const uint32_t offOutSc = offAux + qsPad * sizeof(float);
        const uint32_t offPart = offOutSc + 2U * scVecFloats * sizeof(float);
        const uint32_t offRed = offPart + rows * 64U;
        const uint32_t offScratch = offRed + 2U * redVecFloats * sizeof(float);
        auto raw = ub_.Get<uint8_t>();
        auto inputs = raw[0].template ReinterpretCast<T>();
        auto outX = raw[0].template ReinterpretCast<T>();
        auto outY = raw[rs * sizeof(T)].template ReinterpretCast<T>();
        auto outQ = raw[2U * rs * sizeof(T)].template ReinterpretCast<int8_t>();
        auto rWeights = raw[offWeights].template ReinterpretCast<T>();
        auto fp32W = raw[offFp32W].template ReinterpretCast<float>();
        auto sum = raw[offSum].template ReinterpretCast<float>();
        auto work = raw[offWork].template ReinterpretCast<float>();
        auto aux = raw[offAux].template ReinterpretCast<float>();
        auto outSc = raw[offOutSc].template ReinterpretCast<float>();
        auto part = raw[offPart].template ReinterpretCast<float>();
        auto reductions = raw[offRed].template ReinterpretCast<float>();
        auto scratch = raw[offScratch].template ReinterpretCast<float>();
        const uint8_t rightPadT = static_cast<uint8_t>((16U - (hidden & 15U)) & 15U);
        const uint32_t rowElems = rows * hidden;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!alignedGmT_) set_mov_pad_val(0);
#endif
        LoadCompactT(inputs[0], inputs_[0], baseOffset, rows, hidden, rowElems, rightPadT);
        SetFlag<HardEvent::MTE2_V>(loadToVector_);
        LoadCompactT(inputs[rs], inputs_[1], baseOffset, rows, hidden, rowElems, rightPadT);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        if (inputCount_ >= 3U) {
            LoadCompactT(inputs[2U * rs], inputs_[2], baseOffset, rows, hidden, rowElems, rightPadT);
            SetFlag<HardEvent::MTE2_V>(loadRestToVector_);
        }
        if (inputCount_ >= 4U) {
#pragma clang loop unroll(disable)
            for (uint32_t i = 3U; i < inputCount_; ++i) {
                LoadCompactT(inputs[i * rs], inputs_[i], baseOffset, rows, hidden, rowElems, rightPadT);
            }
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(4));
        }
#pragma clang loop unroll(disable)
        for (uint32_t w = 0U; w < 3U; ++w) {
            LoadCompactT(rWeights[w * stride], weights_[w], 0ULL, 1U, hidden, hidden, rightPadT);
        }
        SetFlag<HardEvent::MTE2_V>(loadWeightsToVector_);
        WaitFlag<HardEvent::MTE2_V>(loadToVector_);
        Cast(sum, inputs[0], RoundMode::CAST_NONE, rs);
        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(1));
        Cast(work[0], inputs[rs], RoundMode::CAST_NONE, rs);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, work[0], rs);
        if (inputCount_ >= 3U) {
            WaitFlag<HardEvent::MTE2_V>(loadRestToVector_);
            Cast(work[rs], inputs[2U * rs], RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work[rs], rs);
        }
        if (inputCount_ >= 4U) {
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(4));
            Cast(aux[0], inputs[3U * rs], RoundMode::CAST_NONE, rs);
            if (inputCount_ >= 5U) Cast(aux[rs], inputs[4U * rs], RoundMode::CAST_NONE, rs);
            if (inputCount_ >= 6U) Cast(work[0], inputs[5U * rs], RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, aux[0], rs);
            PipeBarrier<PIPE_V>();
            if (inputCount_ >= 5U) {
                Add(sum, sum, aux[rs], rs);
                PipeBarrier<PIPE_V>();
            }
            if (inputCount_ >= 6U) {
                Add(sum, sum, work[0], rs);
                PipeBarrier<PIPE_V>();
            }
        } else {
            PipeBarrier<PIPE_V>();
        }
        Mul(work, sum, sum, rs);
        PipeBarrier<PIPE_V>();
        const bool includeSub16 = BatchedCascadePartsRaw<false>(raw, offPart, offWork, offAux, rows, stride, hidden);
        SetFlag<HardEvent::V_S>(vecToScalar_);
        Cast(outX, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(vecToStoreX_);
        WaitFlag<HardEvent::MTE2_V>(loadWeightsToVector_);
        Cast(fp32W, rWeights, RoundMode::CAST_NONE, 3U * stride);
        WaitFlag<HardEvent::V_MTE3>(vecToStoreX_);
        StoreCompactT(sumOut_, baseOffset, outX, rows, hidden, rowElems);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        PipeBarrier<PIPE_V>();
        const uint8_t r8 = static_cast<uint8_t>(stride >> 6);
        const uint32_t tail = stride & 63U;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
        for (uint32_t r = 0U; r < rows; ++r) {
            const float total = ExactReduce16Scalar(part, work, r, stride, hidden, includeSub16);
            const float rstd = FastExactRstdScalar(total, hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
            VecMulsRowFast(sum, sum, rstd, r * stride, r8, tail);
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        PipeBarrier<PIPE_V>();
        VecMulBroadcastRows(sum, sum, fp32W[0], rows, stride);
        PipeBarrier<PIPE_V>();
        VecMulBroadcast2Rows(work[0], work[rs], sum, fp32W[stride], fp32W[2U * stride], rows, stride);
        PipeBarrier<PIPE_V>();
        Abs(aux, work, qs);
        PipeBarrier<PIPE_V>();
        BatchedReduceMaxRaw(raw, offRed, offAux, offScratch, qRows, stride, hidden);
        SetFlag<HardEvent::V_S>(vecToScalar_);
        Cast(outY, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(vecToStoreY_);
        WaitFlag<HardEvent::V_MTE3>(vecToStoreY_);
        StoreCompactT(normOut_, baseOffset, outY, rows, hidden, rowElems);
        WaitFlag<HardEvent::V_S>(vecToScalar_);
        bool allFast = true;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
        for (uint32_t q = 0U; q < qRows; ++q) {
            const float s = reductions.GetValue(q) / 127.0f;
            if (q < rows) outSc.SetValue(q, s);
            else outSc.SetValue(scVecFloats + (q - rows), s);
            if (!IsFastQuantVal(s)) {
                allFast = false;
            } else {
                const float inv = 1.0f / s;
                VecMulsRowFast(aux, work, inv, q * stride, r8, tail);
            }
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        SetFlag<HardEvent::S_MTE3>(scalarToStore_);
        WaitFlag<HardEvent::S_MTE3>(scalarToStore_);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        const uint32_t scBytes = static_cast<uint32_t>(rows * sizeof(float));
        copy_ubuf_to_gm_align_b32((__gm__ void*)(const_cast<__gm__ float*>(scales_[0].GetPhyAddr()) + begin_),
                                  (__ubuf__ void*)outSc.GetPhyAddr(), 0, 1, scBytes,
                                  static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
        copy_ubuf_to_gm_align_b32((__gm__ void*)(const_cast<__gm__ float*>(scales_[1].GetPhyAddr()) + begin_),
                                  (__ubuf__ void*)outSc[scVecFloats].GetPhyAddr(), 0, 1, scBytes,
                                  static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
#else
        DataCopyExtParams scCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        DataCopyPad(scales_[0][begin_], outSc[0], scCopy);
        DataCopyPad(scales_[1][begin_], outSc[scVecFloats], scCopy);
#endif
        const uint32_t needSparseBytes = (qsPad <= 1024U) ? 128U : (((qsPad + 2047U) >> 11) << 8);
        const uint32_t scratchBytes = scratchFloats_ * sizeof(float);
        const bool useSparse = allFast && (qsPad >= 64U) && (qsPad <= 16384U) &&
                               (needSparseBytes <= scratchBytes);
        LocalTensor<half> exactHalf;
        if (useSparse) {
            SparseExactToHalfRaw<T, 1U>(
                raw, aux, work, scratch, offOutSc, scVecFloats, true,
                offAux, offScratch, offSum, offFp32W,
                qs, rows, 1U, stride, hidden, stride, vecToScalar_);
            exactHalf = aux.template ReinterpretCast<half>();
        } else {
            const uint64_t offAW = static_cast<uint64_t>(offAux) | (static_cast<uint64_t>(offWork) << 32);
            const uint64_t offSS = static_cast<uint64_t>(offOutSc) | (static_cast<uint64_t>(scVecFloats) << 32);
            const uint64_t fbDims = static_cast<uint64_t>(qRows) |
                                    (static_cast<uint64_t>(rows) << 16) |
                                    (static_cast<uint64_t>(stride) << 32);
            RHalfExactFallbackToHalfRaw(raw, offAW, offSS, fbDims);
            exactHalf = work.template ReinterpretCast<half>();
        }
        if (stride == qStride) {
            Cast(outQ, exactHalf, RoundMode::CAST_TRUNC, qs);
        } else {
            for (uint32_t r = 0U; r < qRows; ++r)
                Cast(outQ[r * qStride], exactHalf[r * stride],
                     RoundMode::CAST_TRUNC, hidden);
        }
        SetFlag<HardEvent::V_MTE3>(vecToStoreQ_);
        WaitFlag<HardEvent::V_MTE3>(vecToStoreQ_);
        StoreCompactQ(quant_[0], baseOffset, outQ[0], rows, hidden, rowElems);
        StoreCompactQ(quant_[1], baseOffset, outQ[rows * qStride], rows, hidden, rowElems);
    }
private:
    __aicore__ inline void LoadCompactT(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                        uint64_t offset, uint32_t rows, uint32_t hidden,
                                        uint32_t rowElems, uint8_t rightPad)
    {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        auto dPtr = (__ubuf__ void*)dst.GetPhyAddr();
        auto sPtr = (__gm__ void*)(const_cast<__gm__ T*>(src.GetPhyAddr()) + offset);
        if (alignedGmT_) {
            copy_gm_to_ubuf(dPtr, sPtr, 0, 1, static_cast<uint16_t>(rowElems >> 4), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(dPtr, sPtr, 0, static_cast<uint16_t>(rows),
                                      static_cast<uint32_t>(hidden * sizeof(T)),
                                      static_cast<uint8_t>(0), rightPad, 0U, 0U);
        }
#else
        DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(hidden * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, rightPad, 0};
        DataCopyPad(dst, src[offset], copy, pad);
#endif
    }
    __aicore__ inline void StoreCompactT(const GlobalTensor<T>& dst, uint64_t offset,
                                         const LocalTensor<T>& src, uint32_t rows,
                                         uint32_t hidden, uint32_t rowElems)
    {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        auto dPtr = (__gm__ void*)(const_cast<__gm__ T*>(dst.GetPhyAddr()) + offset);
        auto sPtr = (__ubuf__ void*)src.GetPhyAddr();
        if (alignedGmT_) {
            copy_ubuf_to_gm(dPtr, sPtr, 0, 1, static_cast<uint16_t>(rowElems >> 4), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b16(dPtr, sPtr, 0, static_cast<uint16_t>(rows),
                                      static_cast<uint32_t>(hidden * sizeof(T)),
                                      static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
        }
#else
        DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(hidden * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[offset], src, copy);
#endif
    }
    __aicore__ inline void StoreCompactQ(const GlobalTensor<int8_t>& dst, uint64_t offset,
                                         const LocalTensor<int8_t>& src, uint32_t rows,
                                         uint32_t hidden, uint32_t rowElems)
    {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        auto dPtr = (__gm__ void*)(const_cast<__gm__ int8_t*>(dst.GetPhyAddr()) + offset);
        auto sPtr = (__ubuf__ void*)src.GetPhyAddr();
        if (alignedGmQ_) {
            copy_ubuf_to_gm(dPtr, sPtr, 0, 1, static_cast<uint16_t>(rowElems >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b8(dPtr, sPtr, 0, static_cast<uint16_t>(rows), hidden,
                                     static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
        }
#else
        DataCopyExtParams copy{static_cast<uint16_t>(rows), hidden, 0, 0, 0};
        DataCopyPad(dst[offset], src, copy);
#endif
    }
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<T> inputs_[6], weights_[3], sumOut_, normOut_;
    GlobalTensor<int8_t> quant_[2];
    GlobalTensor<float> scales_[2];
    MultiAddRmsNormDynamicQuantTilingData data_;
    uint32_t inputCount_ = 2;
    uint32_t rows_ = 0, stride_ = 0, qStride_ = 0, ioBytes_ = 0;
    uint32_t scVecFloats_ = 0, redVecFloats_ = 0, scratchFloats_ = 0;
    bool alignedGmT_ = false, alignedGmQ_ = false;
    uint64_t begin_ = 0, end_ = 0;
    event_t vecToScalar_, scalarToStore_, loadToVector_, loadRestToVector_, loadWeightsToVector_, vecToStoreX_, vecToStoreY_, vecToStoreQ_;
};

// Single-batch flat-UB 1-lane streaming kernel: processes all rows on a core in 1 batch
// with zero TQue, zero batch loop, and 3 full-core input slots (aux[0..1] + ioBuf).
template <typename T>
class SingleBatchStream1Lane {
public:
    __aicore__ inline void Init(
        GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
        GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
        const MultiAddRmsNormDynamicQuantTilingData* data, TPipe* pipe)
    {
        data_ = *data;
        begin_ = data_.rows * GetBlockIdx() / GetBlockNum();
        end_ = data_.rows * (GetBlockIdx() + 1) / GetBlockNum();
        if (begin_ >= end_) return;
        GM_ADDR addresses[6] = {x1a, x2, x1b, x1c, x1d, x1e};
        inputs_[0].SetGlobalBuffer((__gm__ T*)addresses[0]);
        inputs_[1].SetGlobalBuffer((__gm__ T*)addresses[1]);
        for (uint32_t i = 0; i < 4; ++i) {
            if ((data_.optionalMask & (1U << i)) != 0)
                inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)addresses[i + 2]);
        }
        weights_[0].SetGlobalBuffer((__gm__ T*)gamma);
        weights_[1].SetGlobalBuffer((__gm__ T*)smooth1);
        weights_[2].SetGlobalBuffer((__gm__ T*)smooth2);
        quant_[0].SetGlobalBuffer((__gm__ int8_t*)y1);
        quant_[1].SetGlobalBuffer((__gm__ int8_t*)y2);
        sumOut_.SetGlobalBuffer((__gm__ T*)x);
        normOut_.SetGlobalBuffer((__gm__ T*)y);
        scales_[0].SetGlobalBuffer((__gm__ float*)scale1);
        scales_[1].SetGlobalBuffer((__gm__ float*)scale2);
        const uint32_t rows = static_cast<uint32_t>(end_ - begin_);
        const uint32_t stride = ShortStride();
        const uint32_t qStride = (data_.hidden + 31) / 32 * 32;
        const uint32_t rs = rows * stride;
        const uint32_t rsPad = (rs + 63U) & ~63U;
        const uint32_t ioBytes = (rs * sizeof(T) > 2 * rows * qStride) ? (rs * sizeof(T)) : (2 * rows * qStride);
        const uint32_t vecRows = (rows + 7) / 8 * 8;
        const uint32_t scratchBytes = BatchedReduceScratchFloats(rs, rows, stride) * sizeof(float);
        const uint32_t partScratchBytes = (rows * 64 > scratchBytes) ? (rows * 64) : scratchBytes;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t totalBytes =
            ioBytes +
            3 * stride * sizeof(T) +
            (rs + 2 * rsPad) * sizeof(float) +
            2 * kBankPad +
            3 * vecRows * sizeof(float) +
            partScratchBytes;
        pipe->InitBuffer(ub_, totalBytes);
        ioBytes_ = ioBytes;
        vecRows_ = vecRows;
    }
    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        const uint32_t rows = static_cast<uint32_t>(end_ - begin_);
        const uint32_t stride = ShortStride();
        const uint32_t qStride = (data_.hidden + 31) / 32 * 32;
        const uint32_t rs = rows * stride;
        const uint32_t rsPad = (rs + 63U) & ~63U;
        const uint64_t baseOffset = begin_ * data_.hidden;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t offWeights = ioBytes_;
        const uint32_t offSum = offWeights + 3 * stride * sizeof(T);
        const uint32_t offWork = offSum + rs * sizeof(float) + kBankPad;
        const uint32_t offAux = offWork + rsPad * sizeof(float) + kBankPad;
        const uint32_t offOutSc = offAux + rsPad * sizeof(float);
        const uint32_t offRed = offOutSc + 2 * vecRows_ * sizeof(float);
        const uint32_t offPartScratch = offRed + vecRows_ * sizeof(float);
        auto raw = ub_.Get<uint8_t>();
        auto ioBufT = raw[0].template ReinterpretCast<T>();
        auto ioBufQ = raw[0].template ReinterpretCast<int8_t>();
        auto rWeights = raw[offWeights].template ReinterpretCast<T>();
        auto sum = raw[offSum].template ReinterpretCast<float>();
        auto work = raw[offWork].template ReinterpretCast<float>();
        auto aux = raw[offAux].template ReinterpretCast<float>();
        auto inSlot0 = raw[offAux].template ReinterpretCast<T>();
        auto inSlot1 = raw[offAux + rs * sizeof(T)].template ReinterpretCast<T>();
        auto outSc = raw[offOutSc].template ReinterpretCast<float>();
        auto reductions = raw[offRed].template ReinterpretCast<float>();
        auto part = raw[offPartScratch].template ReinterpretCast<float>();
        auto scratch = raw[offPartScratch].template ReinterpretCast<float>();

        constexpr event_t kEvt0 = static_cast<event_t>(0);
        constexpr event_t kEvt1 = static_cast<event_t>(1);
        constexpr event_t kEvt2 = static_cast<event_t>(2);
        constexpr event_t kEvt3 = static_cast<event_t>(3);

        DataCopyExtParams inCopy{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> inPad{true, 0, static_cast<uint8_t>((16 - data_.hidden % 16) % 16), 0};
        DataCopyExtParams wCopy{1, static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};

        // Load inputs using 3 full-core slots: inSlot0/inSlot1 (reusing aux) + ioBufT.
        const uint32_t r0 = rows >> 1;
        const uint32_t r1 = rows - r0;
        if (r0 != 0U) {
            DataCopyExtParams inCopy0{static_cast<uint16_t>(r0),
                static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};
            DataCopyPad(inSlot0[0], inputs_[0][baseOffset], inCopy0, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt0);
        }
        DataCopyExtParams inCopy1{static_cast<uint16_t>(r1),
            static_cast<uint32_t>(data_.hidden * sizeof(T)), 0, 0, 0};
        DataCopyPad(inSlot0[r0 * stride], inputs_[0][baseOffset + static_cast<uint64_t>(r0) * data_.hidden], inCopy1, inPad);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(4));
        DataCopyPad(inSlot1, inputs_[1][baseOffset], inCopy, inPad);
        SetFlag<HardEvent::MTE2_V>(kEvt1);
        if (inputCount_ >= 3U) {
            DataCopyPad(ioBufT, inputs_[2][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt2);
        }
        if (inputCount_ <= 3U) {
            for (uint32_t w = 0; w < 3; ++w)
                DataCopyPad(rWeights[w * stride], weights_[w][0], wCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt3);
        }
        const uint32_t scFloats = BatchedReduceScratchFloats(rs, rows, stride);
        const uint32_t psFloats = (rows * 16U > scFloats) ? (rows * 16U) : scFloats;
        const bool useVecReduce = (rows >= 4U) && (rows <= 32U) && ((stride / 8U) <= 255U) &&
                                  (psFloats >= rows * 16U + 160U) && (rs >= 2048U);
        auto idxBuf = scratch[rows * 16U];
        if (useVecReduce) {
            InitReduceGatherIdx(idxBuf, rows, kEvt0);
        }
        if (r0 != 0U) {
            WaitFlag<HardEvent::MTE2_V>(kEvt0);
            Cast(sum[0], inSlot0[0], RoundMode::CAST_NONE, r0 * stride);
        }
        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(4));
        Cast(sum[r0 * stride], inSlot0[r0 * stride], RoundMode::CAST_NONE, r1 * stride);
        if (inputCount_ >= 4U) {
            SetFlag<HardEvent::V_MTE2>(kEvt0);
            WaitFlag<HardEvent::V_MTE2>(kEvt0);
            DataCopyPad(inSlot0, inputs_[3][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt0);
        }
        WaitFlag<HardEvent::MTE2_V>(kEvt1);
        Cast(work, inSlot1, RoundMode::CAST_NONE, rs);
        if (inputCount_ >= 5U) {
            SetFlag<HardEvent::V_MTE2>(kEvt1);
            WaitFlag<HardEvent::V_MTE2>(kEvt1);
            DataCopyPad(inSlot1, inputs_[4][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt1);
        }
        PipeBarrier<PIPE_V>();
        Add(sum, sum, work, rs);
        PipeBarrier<PIPE_V>();
        if (inputCount_ >= 3U) {
            WaitFlag<HardEvent::MTE2_V>(kEvt2);
            Cast(work, ioBufT, RoundMode::CAST_NONE, rs);
            if (inputCount_ >= 6U) {
                SetFlag<HardEvent::V_MTE2>(kEvt2);
                WaitFlag<HardEvent::V_MTE2>(kEvt2);
                DataCopyPad(ioBufT, inputs_[5][baseOffset], inCopy, inPad);
                SetFlag<HardEvent::MTE2_V>(kEvt2);
            }
            if (inputCount_ >= 4U) {
                for (uint32_t w = 0; w < 3; ++w)
                    DataCopyPad(rWeights[w * stride], weights_[w][0], wCopy, inPad);
                SetFlag<HardEvent::MTE2_V>(kEvt3);
            }
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, rs);
            PipeBarrier<PIPE_V>();
        }
        if (inputCount_ >= 4U) {
            WaitFlag<HardEvent::MTE2_V>(kEvt0);
            Cast(work, inSlot0, RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, rs);
            PipeBarrier<PIPE_V>();
        }
        if (inputCount_ >= 5U) {
            WaitFlag<HardEvent::MTE2_V>(kEvt1);
            Cast(work, inSlot1, RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, rs);
            PipeBarrier<PIPE_V>();
        }
        if (inputCount_ >= 6U) {
            WaitFlag<HardEvent::MTE2_V>(kEvt2);
            Cast(work, ioBufT, RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work, rs);
            PipeBarrier<PIPE_V>();
        }
        Mul(work, sum, sum, rs);
        PipeBarrier<PIPE_V>();
        const bool includeSub16 = BatchedCascadeParts<true, true>(part, work, aux, rows, stride, data_.hidden);
        if (useVecReduce) {
            const uint64_t offPW = static_cast<uint64_t>(offPartScratch) | (static_cast<uint64_t>(offWork) << 32);
            const uint64_t offAI = static_cast<uint64_t>(offAux) | (static_cast<uint64_t>(offPartScratch + rows * 64U) << 32);
            const uint64_t rDims = static_cast<uint64_t>(rows) | (static_cast<uint64_t>(stride) << 16) |
                                   (static_cast<uint64_t>(data_.hidden) << 32) |
                                   (static_cast<uint64_t>(includeSub16 ? 1U : 0U) << 48);
            ExactReduce16OnVec(raw, offPW, offAI, rDims, data_.invHidden, data_.epsilon);
        }
        SetFlag<HardEvent::V_S>(kEvt0);
        Cast(ioBufT, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(kEvt0);
        WaitFlag<HardEvent::MTE2_V>(kEvt3);
        Cast(aux, rWeights[0], RoundMode::CAST_NONE, stride);
        WaitFlag<HardEvent::V_MTE3>(kEvt0);
        DataCopyPad(sumOut_[baseOffset], ioBufT, inCopy);
        SetFlag<HardEvent::MTE3_V>(kEvt0);
        WaitFlag<HardEvent::V_S>(kEvt0);

        const uint8_t r8 = static_cast<uint8_t>(stride >> 6);
        const uint32_t tail = stride & 63U;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
        if (useVecReduce) {
            for (uint32_t r = 0; r < rows; ++r) {
                const float rstd = FastExactRstdFromSqrt(
                    part.GetValue(r), part.GetValue(32U + r),
                    data_.hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
                VecMulsRowFast(sum, sum, rstd, r * stride, r8, tail);
            }
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                const float rstd = ExactReduce16ScalarRstdFallback(
                    part, work, r, stride, data_.hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon, includeSub16);
                VecMulsRowFast(sum, sum, rstd, r * stride, r8, tail);
            }
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        PipeBarrier<PIPE_V>();
        VecMulBroadcastRows(sum, sum, aux, rows, stride);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(kEvt0);
        Cast(ioBufT, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(kEvt0);
        WaitFlag<HardEvent::V_MTE3>(kEvt0);
        DataCopyPad(normOut_[baseOffset], ioBufT, inCopy);
        SetFlag<HardEvent::MTE3_V>(kEvt0);

        DataCopyExtParams scCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        DataCopyExtParams qCopy{static_cast<uint16_t>(rows), static_cast<uint32_t>(data_.hidden), 0, 0, 0};

#pragma clang loop unroll(disable)
        for (uint32_t lane = 0U; lane < 2U; ++lane) {
            const event_t lEvt = lane == 0U ? kEvt0 : kEvt1;
            Cast(aux, rWeights[(lane + 1U) * stride], RoundMode::CAST_NONE, stride);
            PipeBarrier<PIPE_V>();
            VecMulBroadcastRows(work, sum, aux, rows, stride);
            PipeBarrier<PIPE_V>();
            Abs(aux, work, rs);
            PipeBarrier<PIPE_V>();
            BatchedReduceMax<true, 1U>(reductions, aux, scratch, rows, stride, data_.hidden);
            SetFlag<HardEvent::V_S>(kEvt0);
            WaitFlag<HardEvent::V_S>(kEvt0);
            auto outScBase = outSc[lane * vecRows_];
            float scalesArr[32];
            bool allFast = true;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
            if (tail == 0U) SetVectorMask<float>(64);
#endif
            for (uint32_t r = 0; r < rows; ++r) {
                const float s = reductions.GetValue(r) / 127.0f;
                scalesArr[r] = s;
                outScBase.SetValue(r, s);
                if (!IsFastQuantVal(s)) {
                    allFast = false;
                } else {
                    const float inv = 1.0f / s;
                    VecMulsRowFast(aux, work, inv, r * stride, r8, tail);
                }
            }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
            ResetMask();
#endif
            SetFlag<HardEvent::S_MTE3>(lEvt);
            WaitFlag<HardEvent::S_MTE3>(lEvt);
            DataCopyPad(scales_[lane][begin_], outScBase, scCopy);
            const uint32_t scBytes = BatchedReduceScratchFloats(rs, rows, stride) * sizeof(float);
            const uint32_t psBytes = (rows * 64U > scBytes) ? (rows * 64U) : scBytes;
            const uint32_t needSparseBytes = (rsPad <= 1024U) ? 128U : (((rsPad + 2047U) >> 11) << 8);
            const bool useSparse = allFast && (rsPad > 1024U) && (rsPad <= 16384U) &&
                                   (needSparseBytes <= psBytes);
            LocalTensor<half> exactHalf;
            if (useSparse) {
                SparseExactToHalf<T, 2U>(
                    raw, aux, work, scratch, scalesArr, false,
                    offAux, offPartScratch, offSum, offWeights,
                    rs, rows, lane + 1U, stride, data_.hidden, stride, kEvt0);
                exactHalf = aux.template ReinterpretCast<half>();
            } else {
                RHalfExactShortRowsFallbackToHalf(aux, work, scalesArr, rows, stride);
                exactHalf = work.template ReinterpretCast<half>();
            }
            if (lane == 0U) {
                WaitFlag<HardEvent::MTE3_V>(kEvt0);
            }
            auto outQ = ioBufQ[lane * rows * qStride];
            if (stride == qStride) {
                Cast(outQ, exactHalf, RoundMode::CAST_TRUNC, rs);
            } else {
                for (uint32_t r = 0; r < rows; ++r)
                    Cast(outQ[r * qStride], exactHalf[r * stride], RoundMode::CAST_TRUNC, data_.hidden);
            }
            SetFlag<HardEvent::V_MTE3>(lEvt);
            if (lane == 0U) {
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::V_MTE3>(lEvt);
            DataCopyPad(quant_[lane][baseOffset], outQ, qCopy);
        }
    }
private:
    __aicore__ inline uint32_t ShortStride() { return (data_.hidden + 15) / 16 * 16; }
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<T> inputs_[6], weights_[3], sumOut_, normOut_;
    GlobalTensor<int8_t> quant_[2];
    GlobalTensor<float> scales_[2];
    MultiAddRmsNormDynamicQuantTilingData data_;
    uint32_t inputCount_ = 2;
    uint32_t ioBytes_ = 0, vecRows_ = 0;
    uint64_t begin_ = 0, end_ = 0;
};

// Lean <=2-row flat-UB kernel (H <= 512, general K != 3): omits ExactReduce16OnVec,
// InitReduceGatherIdx, and multi-block SparseExact trees; hoists aligned native 1D DataCopy.
template <typename T>
class Small2RowFlat {
public:
    __aicore__ inline void Init(
        GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
        GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
        const MultiAddRmsNormDynamicQuantTilingData* data, TPipe* pipe)
    {
        data_ = *data;
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        if (data_.rows <= 0xFFFFULL && bnum <= 0xFFFFU) {
            const uint32_t rows32 = static_cast<uint32_t>(data_.rows);
            begin_ = (rows32 * bid) / bnum;
            end_ = (rows32 * (bid + 1U)) / bnum;
        } else {
            begin_ = data_.rows * bid / bnum;
            end_ = data_.rows * (bid + 1U) / bnum;
        }
        if (begin_ >= end_) return;
        inputs_[0].SetGlobalBuffer((__gm__ T*)x1a);
        inputs_[1].SetGlobalBuffer((__gm__ T*)x2);
        uint64_t addrMaskT = reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2) |
                             reinterpret_cast<uint64_t>(gamma) | reinterpret_cast<uint64_t>(smooth1) |
                             reinterpret_cast<uint64_t>(smooth2) | reinterpret_cast<uint64_t>(x) |
                             reinterpret_cast<uint64_t>(y);
        if ((data_.optionalMask & 1U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1b); addrMaskT |= reinterpret_cast<uint64_t>(x1b); }
        if ((data_.optionalMask & 2U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1c); addrMaskT |= reinterpret_cast<uint64_t>(x1c); }
        if ((data_.optionalMask & 4U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1d); addrMaskT |= reinterpret_cast<uint64_t>(x1d); }
        if ((data_.optionalMask & 8U) != 0U) { inputs_[inputCount_++].SetGlobalBuffer((__gm__ T*)x1e); addrMaskT |= reinterpret_cast<uint64_t>(x1e); }
        weights_[0].SetGlobalBuffer((__gm__ T*)gamma);
        weights_[1].SetGlobalBuffer((__gm__ T*)smooth1);
        weights_[2].SetGlobalBuffer((__gm__ T*)smooth2);
        quant_[0].SetGlobalBuffer((__gm__ int8_t*)y1);
        quant_[1].SetGlobalBuffer((__gm__ int8_t*)y2);
        sumOut_.SetGlobalBuffer((__gm__ T*)x);
        normOut_.SetGlobalBuffer((__gm__ T*)y);
        scales_[0].SetGlobalBuffer((__gm__ float*)scale1);
        scales_[1].SetGlobalBuffer((__gm__ float*)scale2);
        alignedGmT_ = ((data_.hidden & 15U) == 0U) && ((addrMaskT & 31ULL) == 0ULL);
        alignedGmQ_ = ((data_.hidden & 31U) == 0U) &&
                      (((reinterpret_cast<uint64_t>(y1) | reinterpret_cast<uint64_t>(y2)) & 31ULL) == 0ULL);
        rows_ = static_cast<uint32_t>(end_ - begin_);
        stride_ = (data_.hidden + 15U) & ~15U;
        qStride_ = (data_.hidden + 31U) & ~31U;
        const uint32_t rs = rows_ * stride_;
        const uint32_t qRows = 2U * rows_;
        const uint32_t qs = qRows * stride_;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint32_t inBytes = inputCount_ * rs * sizeof(T);
        const uint32_t outBytes = 2U * rs * sizeof(T) + 2U * rows_ * qStride_;
        ioBytes_ = inBytes > outBytes ? inBytes : outBytes;
        const uint32_t scF = BatchedReduceScratchFloats(qs, qRows, stride_);
        scratchFloats_ = scF > 64U ? scF : 64U;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t totalBytes =
            ioBytes_ +
            3U * stride_ * sizeof(T) +
            3U * stride_ * sizeof(float) +
            rs * sizeof(float) +
            2U * qsPad * sizeof(float) +
            3U * kBankPad +
            16U * sizeof(float) +
            rows_ * 64U +
            16U * sizeof(float) +
            scratchFloats_ * sizeof(float);
        pipe->InitBuffer(ub_, totalBytes);
    }
    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        const uint32_t rows = rows_;
        const uint32_t hidden = data_.hidden;
        const uint32_t stride = stride_;
        const uint32_t qStride = qStride_;
        const uint32_t rs = rows * stride;
        const uint32_t qRows = 2U * rows;
        const uint32_t qs = qRows * stride;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint64_t baseOffset = begin_ * hidden;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t offWeights = ioBytes_;
        const uint32_t offFp32W = offWeights + 3U * stride * sizeof(T);
        const uint32_t offSum = offFp32W + 3U * stride * sizeof(float) + kBankPad;
        const uint32_t offWork = offSum + rs * sizeof(float) + kBankPad;
        const uint32_t offAux = offWork + qsPad * sizeof(float) + kBankPad;
        const uint32_t offOutSc = offAux + qsPad * sizeof(float);
        const uint32_t offPart = offOutSc + 16U * sizeof(float);
        const uint32_t offRed = offPart + rows * 64U;
        const uint32_t offScratch = offRed + 16U * sizeof(float);
        auto raw = ub_.Get<uint8_t>();
        auto inputs = raw[0].template ReinterpretCast<T>();
        auto outX = raw[0].template ReinterpretCast<T>();
        auto outY = raw[rs * sizeof(T)].template ReinterpretCast<T>();
        auto outQ = raw[2U * rs * sizeof(T)].template ReinterpretCast<int8_t>();
        auto rWeights = raw[offWeights].template ReinterpretCast<T>();
        auto fp32W = raw[offFp32W].template ReinterpretCast<float>();
        auto sum = raw[offSum].template ReinterpretCast<float>();
        auto work = raw[offWork].template ReinterpretCast<float>();
        auto aux = raw[offAux].template ReinterpretCast<float>();
        auto outSc = raw[offOutSc].template ReinterpretCast<float>();
        auto part = raw[offPart].template ReinterpretCast<float>();
        auto reductions = raw[offRed].template ReinterpretCast<float>();
        auto scratch = raw[offScratch].template ReinterpretCast<float>();

        constexpr event_t kEvt0 = static_cast<event_t>(0);
        constexpr event_t kEvt1 = static_cast<event_t>(1);
        constexpr event_t kEvt2 = static_cast<event_t>(2);
        constexpr event_t kEvt3 = static_cast<event_t>(3);
        const DataCopyExtParams inCopy = MakeCopyExtT<T>(rows, hidden);
        const DataCopyPadExtParams<T> inPad{true, 0, static_cast<uint8_t>((16U - (hidden & 15U)) & 15U), 0};
        const DataCopyExtParams wCopy{1, static_cast<uint32_t>(hidden * sizeof(T)), 0, 0, 0};
        const uint32_t rowElems = rows * hidden;
        (void)rowElems;

#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmT_) {
            DataCopy(inputs[0], inputs_[0][baseOffset], rowElems);
            SetFlag<HardEvent::MTE2_V>(kEvt0);
            DataCopy(inputs[rs], inputs_[1][baseOffset], rowElems);
            SetFlag<HardEvent::MTE2_V>(kEvt1);
            if (inputCount_ >= 3U) {
#pragma clang loop unroll(disable)
                for (uint32_t i = 2U; i < inputCount_; ++i) {
                    DataCopy(inputs[i * rs], inputs_[i][baseOffset], rowElems);
                }
                SetFlag<HardEvent::MTE2_V>(kEvt2);
            }
#pragma clang loop unroll(disable)
            for (uint32_t w = 0U; w < 3U; ++w) {
                DataCopy(rWeights[w * stride], weights_[w][0], hidden);
            }
        } else
#endif
        {
            DataCopyPad(inputs[0], inputs_[0][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt0);
            DataCopyPad(inputs[rs], inputs_[1][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt1);
            if (inputCount_ >= 3U) {
#pragma clang loop unroll(disable)
                for (uint32_t i = 2U; i < inputCount_; ++i) {
                    DataCopyPad(inputs[i * rs], inputs_[i][baseOffset], inCopy, inPad);
                }
                SetFlag<HardEvent::MTE2_V>(kEvt2);
            }
#pragma clang loop unroll(disable)
            for (uint32_t w = 0U; w < 3U; ++w) {
                DataCopyPad(rWeights[w * stride], weights_[w][0], wCopy, inPad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(kEvt3);

        WaitFlag<HardEvent::MTE2_V>(kEvt0);
        Cast(sum, inputs[0], RoundMode::CAST_NONE, rs);
        WaitFlag<HardEvent::MTE2_V>(kEvt1);
        Cast(work[0], inputs[rs], RoundMode::CAST_NONE, rs);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, work[0], rs);
        if (inputCount_ >= 3U) {
            WaitFlag<HardEvent::MTE2_V>(kEvt2);
            Cast(work[rs], inputs[2U * rs], RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work[rs], rs);
            if (inputCount_ >= 4U) {
#pragma clang loop unroll(disable)
                for (uint32_t i = 3U; i < inputCount_; ++i) {
                    Cast(work[0], inputs[i * rs], RoundMode::CAST_NONE, rs);
                    PipeBarrier<PIPE_V>();
                    Add(sum, sum, work[0], rs);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                PipeBarrier<PIPE_V>();
            }
        } else {
            PipeBarrier<PIPE_V>();
        }
        Mul(work, sum, sum, rs);
        PipeBarrier<PIPE_V>();
        const bool includeSub16 = BatchedCascadePartsRaw<false>(raw, offPart, offWork, offAux, rows, stride, hidden);
        SetFlag<HardEvent::V_S>(kEvt0);
        Cast(outX, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(kEvt0);
        WaitFlag<HardEvent::MTE2_V>(kEvt3);
        Cast(fp32W, rWeights, RoundMode::CAST_NONE, 3U * stride);
        WaitFlag<HardEvent::V_MTE3>(kEvt0);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmT_) DataCopy(sumOut_[baseOffset], outX, rowElems);
        else
#endif
        DataCopyPad(sumOut_[baseOffset], outX, inCopy);
        WaitFlag<HardEvent::V_S>(kEvt0);

        const uint8_t r8 = static_cast<uint8_t>(stride >> 6);
        const uint32_t tail = stride & 63U;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
            const float total = ExactReduce16Scalar(part, work, r, stride, hidden, includeSub16);
            const float rstd = FastExactRstdScalar(total, hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
            VecMulsRowFast(sum, sum, rstd, r * stride, r8, tail);
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        PipeBarrier<PIPE_V>();
        VecMulBroadcastRows(sum, sum, fp32W[0], rows, stride);
        PipeBarrier<PIPE_V>();
        VecMulBroadcast2Rows(work[0], work[rs], sum, fp32W[stride], fp32W[2U * stride], rows, stride);
        PipeBarrier<PIPE_V>();
        Abs(aux, work, qs);
        PipeBarrier<PIPE_V>();
        BatchedReduceMaxRaw(raw, offRed, offAux, offScratch, qRows, stride, hidden);
        SetFlag<HardEvent::V_S>(kEvt0);
        Cast(outY, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(kEvt1);
        WaitFlag<HardEvent::V_MTE3>(kEvt1);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmT_) DataCopy(normOut_[baseOffset], outY, rowElems);
        else
#endif
        DataCopyPad(normOut_[baseOffset], outY, inCopy);
        WaitFlag<HardEvent::V_S>(kEvt0);

        bool allFast = true;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
        for (uint32_t q = 0U; q < qRows; ++q) {
            const float s = reductions.GetValue(q) / 127.0f;
            if (q < rows) outSc.SetValue(q, s);
            else outSc.SetValue(8U + (q - rows), s);
            if (!IsFastQuantVal(s)) {
                allFast = false;
            } else {
                const float inv = 1.0f / s;
                VecMulsRowFast(aux, work, inv, q * stride, r8, tail);
            }
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        SetFlag<HardEvent::S_MTE3>(kEvt0);
        DataCopyExtParams scCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(kEvt0);
        DataCopyPad(scales_[0][begin_], outSc[0], scCopy);
        DataCopyPad(scales_[1][begin_], outSc[8], scCopy);

        const bool useSparse = allFast && (qsPad >= 64U) && (qsPad <= 2048U);
        LocalTensor<half> exactHalf;
        if (useSparse) {
            SparseExactToHalfRaw<T, 3U>(
                raw, aux, work, scratch, offOutSc, 8U, true,
                offAux, offScratch, offSum, offFp32W,
                qs, rows, 1U, stride, hidden, stride, kEvt0);
            exactHalf = aux.template ReinterpretCast<half>();
        } else {
            const uint64_t offAW = static_cast<uint64_t>(offAux) | (static_cast<uint64_t>(offWork) << 32);
            const uint64_t offSS = static_cast<uint64_t>(offOutSc) | (8ULL << 32);
            const uint64_t fbDims = static_cast<uint64_t>(qRows) |
                                    (static_cast<uint64_t>(rows) << 16) |
                                    (static_cast<uint64_t>(stride) << 32);
            RHalfExactFallbackToHalfRaw(raw, offAW, offSS, fbDims);
            exactHalf = work.template ReinterpretCast<half>();
        }
        if (stride == qStride) {
            Cast(outQ, exactHalf, RoundMode::CAST_TRUNC, qs);
        } else {
            for (uint32_t r = 0U; r < qRows; ++r)
                Cast(outQ[r * qStride], exactHalf[r * stride],
                     RoundMode::CAST_TRUNC, hidden);
        }
        SetFlag<HardEvent::V_MTE3>(kEvt2);
        const DataCopyExtParams qCopy = MakeCopyExtQ(rows, hidden);
        WaitFlag<HardEvent::V_MTE3>(kEvt2);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmQ_) {
            DataCopy(quant_[0][baseOffset], outQ[0], rowElems);
            DataCopy(quant_[1][baseOffset], outQ[rows * qStride], rowElems);
        } else
#endif
        {
            DataCopyPad(quant_[0][baseOffset], outQ[0], qCopy);
            DataCopyPad(quant_[1][baseOffset], outQ[rows * qStride], qCopy);
        }
    }
private:
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<T> inputs_[6], weights_[3], sumOut_, normOut_;
    GlobalTensor<int8_t> quant_[2];
    GlobalTensor<float> scales_[2];
    MultiAddRmsNormDynamicQuantTilingData data_;
    uint32_t inputCount_ = 2;
    uint32_t rows_ = 0, stride_ = 0, qStride_ = 0, ioBytes_ = 0, scratchFloats_ = 0;
    bool alignedGmT_ = false, alignedGmQ_ = false;
    uint64_t begin_ = 0, end_ = 0;
};

// Lean compile-time-K <=2-row flat-UB kernel (H <= 512, K = 3): combines ~9.5 KiB ICache
// footprint with unrolled staggered K=3 loads/accumulation and hoisted native 1D DataCopy.
template <typename T, uint32_t InputCount>
class Small2RowFixed {
public:
    __aicore__ inline void Init(
        GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
        GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
        const MultiAddRmsNormDynamicQuantTilingData* data, TPipe* pipe)
    {
        data_ = *data;
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        if (data_.rows <= 0xFFFFULL && bnum <= 0xFFFFU) {
            const uint32_t rows32 = static_cast<uint32_t>(data_.rows);
            begin_ = (rows32 * bid) / bnum;
            end_ = (rows32 * (bid + 1U)) / bnum;
        } else {
            begin_ = data_.rows * bid / bnum;
            end_ = data_.rows * (bid + 1U) / bnum;
        }
        if (begin_ >= end_) return;
        inputs_[0].SetGlobalBuffer((__gm__ T*)x1a);
        inputs_[1].SetGlobalBuffer((__gm__ T*)x2);
        uint64_t addrMaskT = reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2) |
                             reinterpret_cast<uint64_t>(gamma) | reinterpret_cast<uint64_t>(smooth1) |
                             reinterpret_cast<uint64_t>(smooth2) | reinterpret_cast<uint64_t>(x) |
                             reinterpret_cast<uint64_t>(y);
        if constexpr (InputCount == 3U) {
            GM_ADDR extra = (data_.optionalMask & 1U) ? x1b :
                (data_.optionalMask & 2U) ? x1c : (data_.optionalMask & 4U) ? x1d : x1e;
            inputs_[2].SetGlobalBuffer((__gm__ T*)extra);
            addrMaskT |= reinterpret_cast<uint64_t>(extra);
        }
        weights_[0].SetGlobalBuffer((__gm__ T*)gamma);
        weights_[1].SetGlobalBuffer((__gm__ T*)smooth1);
        weights_[2].SetGlobalBuffer((__gm__ T*)smooth2);
        quant_[0].SetGlobalBuffer((__gm__ int8_t*)y1);
        quant_[1].SetGlobalBuffer((__gm__ int8_t*)y2);
        sumOut_.SetGlobalBuffer((__gm__ T*)x);
        normOut_.SetGlobalBuffer((__gm__ T*)y);
        scales_[0].SetGlobalBuffer((__gm__ float*)scale1);
        scales_[1].SetGlobalBuffer((__gm__ float*)scale2);
        alignedGmT_ = ((data_.hidden & 15U) == 0U) && ((addrMaskT & 31ULL) == 0ULL);
        alignedGmQ_ = ((data_.hidden & 31U) == 0U) &&
                      (((reinterpret_cast<uint64_t>(y1) | reinterpret_cast<uint64_t>(y2)) & 31ULL) == 0ULL);
        rows_ = static_cast<uint32_t>(end_ - begin_);
        stride_ = (data_.hidden + 15U) & ~15U;
        qStride_ = (data_.hidden + 31U) & ~31U;
        const uint32_t rs = rows_ * stride_;
        const uint32_t qRows = 2U * rows_;
        const uint32_t qs = qRows * stride_;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint32_t inBytes = InputCount * rs * sizeof(T);
        const uint32_t outBytes = 2U * rs * sizeof(T) + 2U * rows_ * qStride_;
        ioBytes_ = inBytes > outBytes ? inBytes : outBytes;
        const uint32_t scF = BatchedReduceScratchFloats(qs, qRows, stride_);
        scratchFloats_ = scF > 64U ? scF : 64U;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t totalBytes =
            ioBytes_ +
            3U * stride_ * sizeof(T) +
            3U * stride_ * sizeof(float) +
            rs * sizeof(float) +
            2U * qsPad * sizeof(float) +
            3U * kBankPad +
            16U * sizeof(float) +
            rows_ * 64U +
            16U * sizeof(float) +
            scratchFloats_ * sizeof(float);
        pipe->InitBuffer(ub_, totalBytes);
    }
    __aicore__ inline void Process()
    {
        if (begin_ >= end_) return;
        const uint32_t rows = rows_;
        const uint32_t hidden = data_.hidden;
        const uint32_t stride = stride_;
        const uint32_t qStride = qStride_;
        const uint32_t rs = rows * stride;
        const uint32_t qRows = 2U * rows;
        const uint32_t qs = qRows * stride;
        const uint32_t qsPad = (qs + 63U) & ~63U;
        const uint64_t baseOffset = begin_ * hidden;
        constexpr uint32_t kBankPad = 256U;
        const uint32_t offWeights = ioBytes_;
        const uint32_t offFp32W = offWeights + 3U * stride * sizeof(T);
        const uint32_t offSum = offFp32W + 3U * stride * sizeof(float) + kBankPad;
        const uint32_t offWork = offSum + rs * sizeof(float) + kBankPad;
        const uint32_t offAux = offWork + qsPad * sizeof(float) + kBankPad;
        const uint32_t offOutSc = offAux + qsPad * sizeof(float);
        const uint32_t offPart = offOutSc + 16U * sizeof(float);
        const uint32_t offRed = offPart + rows * 64U;
        const uint32_t offScratch = offRed + 16U * sizeof(float);
        auto raw = ub_.Get<uint8_t>();
        auto inputs = raw[0].template ReinterpretCast<T>();
        auto outX = raw[0].template ReinterpretCast<T>();
        auto outY = raw[rs * sizeof(T)].template ReinterpretCast<T>();
        auto outQ = raw[2U * rs * sizeof(T)].template ReinterpretCast<int8_t>();
        auto rWeights = raw[offWeights].template ReinterpretCast<T>();
        auto fp32W = raw[offFp32W].template ReinterpretCast<float>();
        auto sum = raw[offSum].template ReinterpretCast<float>();
        auto work = raw[offWork].template ReinterpretCast<float>();
        auto aux = raw[offAux].template ReinterpretCast<float>();
        auto outSc = raw[offOutSc].template ReinterpretCast<float>();
        auto part = raw[offPart].template ReinterpretCast<float>();
        auto reductions = raw[offRed].template ReinterpretCast<float>();
        auto scratch = raw[offScratch].template ReinterpretCast<float>();

        constexpr event_t kEvt0 = static_cast<event_t>(0);
        constexpr event_t kEvt1 = static_cast<event_t>(1);
        constexpr event_t kEvt2 = static_cast<event_t>(2);
        constexpr event_t kEvt3 = static_cast<event_t>(3);
        const DataCopyExtParams inCopy = MakeCopyExtT<T>(rows, hidden);
        const DataCopyPadExtParams<T> inPad{true, 0, static_cast<uint8_t>((16U - (hidden & 15U)) & 15U), 0};
        const DataCopyExtParams wCopy{1, static_cast<uint32_t>(hidden * sizeof(T)), 0, 0, 0};
        const uint32_t rowElems = rows * hidden;
        (void)rowElems;

#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmT_) {
            DataCopy(inputs[0], inputs_[0][baseOffset], rowElems);
            SetFlag<HardEvent::MTE2_V>(kEvt0);
            DataCopy(inputs[rs], inputs_[1][baseOffset], rowElems);
            SetFlag<HardEvent::MTE2_V>(kEvt1);
            if constexpr (InputCount == 3U) {
                DataCopy(inputs[2U * rs], inputs_[2][baseOffset], rowElems);
                SetFlag<HardEvent::MTE2_V>(kEvt2);
            }
#pragma clang loop unroll(disable)
            for (uint32_t w = 0U; w < 3U; ++w) {
                DataCopy(rWeights[w * stride], weights_[w][0], hidden);
            }
        } else
#endif
        {
            DataCopyPad(inputs[0], inputs_[0][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt0);
            DataCopyPad(inputs[rs], inputs_[1][baseOffset], inCopy, inPad);
            SetFlag<HardEvent::MTE2_V>(kEvt1);
            if constexpr (InputCount == 3U) {
                DataCopyPad(inputs[2U * rs], inputs_[2][baseOffset], inCopy, inPad);
                SetFlag<HardEvent::MTE2_V>(kEvt2);
            }
#pragma clang loop unroll(disable)
            for (uint32_t w = 0U; w < 3U; ++w) {
                DataCopyPad(rWeights[w * stride], weights_[w][0], wCopy, inPad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(kEvt3);

        WaitFlag<HardEvent::MTE2_V>(kEvt0);
        Cast(sum, inputs[0], RoundMode::CAST_NONE, rs);
        WaitFlag<HardEvent::MTE2_V>(kEvt1);
        Cast(work[0], inputs[rs], RoundMode::CAST_NONE, rs);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, work[0], rs);
        if constexpr (InputCount == 3U) {
            WaitFlag<HardEvent::MTE2_V>(kEvt2);
            Cast(work[rs], inputs[2U * rs], RoundMode::CAST_NONE, rs);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, work[rs], rs);
        }
        PipeBarrier<PIPE_V>();
        Mul(work, sum, sum, rs);
        PipeBarrier<PIPE_V>();
        const bool includeSub16 = BatchedCascadePartsRaw<false>(raw, offPart, offWork, offAux, rows, stride, hidden);
        SetFlag<HardEvent::V_S>(kEvt0);
        Cast(outX, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(kEvt0);
        WaitFlag<HardEvent::MTE2_V>(kEvt3);
        Cast(fp32W, rWeights, RoundMode::CAST_NONE, 3U * stride);
        WaitFlag<HardEvent::V_MTE3>(kEvt0);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmT_) DataCopy(sumOut_[baseOffset], outX, rowElems);
        else
#endif
        DataCopyPad(sumOut_[baseOffset], outX, inCopy);
        WaitFlag<HardEvent::V_S>(kEvt0);

        const uint8_t r8 = static_cast<uint8_t>(stride >> 6);
        const uint32_t tail = stride & 63U;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
            const float total = ExactReduce16Scalar(part, work, r, stride, hidden, includeSub16);
            const float rstd = FastExactRstdScalar(total, hidden, data_.hiddenFloat, data_.invHidden, data_.epsilon);
            VecMulsRowFast(sum, sum, rstd, r * stride, r8, tail);
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        PipeBarrier<PIPE_V>();
        VecMulBroadcastRows(sum, sum, fp32W[0], rows, stride);
        PipeBarrier<PIPE_V>();
        VecMulBroadcast2Rows(work[0], work[rs], sum, fp32W[stride], fp32W[2U * stride], rows, stride);
        PipeBarrier<PIPE_V>();
        Abs(aux, work, qs);
        PipeBarrier<PIPE_V>();
        BatchedReduceMaxRaw(raw, offRed, offAux, offScratch, qRows, stride, hidden);
        SetFlag<HardEvent::V_S>(kEvt0);
        Cast(outY, sum, RoundMode::CAST_RINT, rs);
        SetFlag<HardEvent::V_MTE3>(kEvt1);
        WaitFlag<HardEvent::V_MTE3>(kEvt1);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmT_) DataCopy(normOut_[baseOffset], outY, rowElems);
        else
#endif
        DataCopyPad(normOut_[baseOffset], outY, inCopy);
        WaitFlag<HardEvent::V_S>(kEvt0);

        bool allFast = true;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (tail == 0U) SetVectorMask<float>(64);
#endif
        for (uint32_t q = 0U; q < qRows; ++q) {
            const float s = reductions.GetValue(q) / 127.0f;
            if (q < rows) outSc.SetValue(q, s);
            else outSc.SetValue(8U + (q - rows), s);
            if (!IsFastQuantVal(s)) {
                allFast = false;
            } else {
                const float inv = 1.0f / s;
                VecMulsRowFast(aux, work, inv, q * stride, r8, tail);
            }
        }
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        ResetMask();
#endif
        SetFlag<HardEvent::S_MTE3>(kEvt0);
        DataCopyExtParams scCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        WaitFlag<HardEvent::S_MTE3>(kEvt0);
        DataCopyPad(scales_[0][begin_], outSc[0], scCopy);
        DataCopyPad(scales_[1][begin_], outSc[8], scCopy);

        const bool useSparse = allFast && (qsPad >= 64U) && (qsPad <= 2048U);
        LocalTensor<half> exactHalf;
        if (useSparse) {
            SparseExactToHalfRaw<T, 3U>(
                raw, aux, work, scratch, offOutSc, 8U, true,
                offAux, offScratch, offSum, offFp32W,
                qs, rows, 1U, stride, hidden, stride, kEvt0);
            exactHalf = aux.template ReinterpretCast<half>();
        } else {
            const uint64_t offAW = static_cast<uint64_t>(offAux) | (static_cast<uint64_t>(offWork) << 32);
            const uint64_t offSS = static_cast<uint64_t>(offOutSc) | (8ULL << 32);
            const uint64_t fbDims = static_cast<uint64_t>(qRows) |
                                    (static_cast<uint64_t>(rows) << 16) |
                                    (static_cast<uint64_t>(stride) << 32);
            RHalfExactFallbackToHalfRaw(raw, offAW, offSS, fbDims);
            exactHalf = work.template ReinterpretCast<half>();
        }
        if (stride == qStride) {
            Cast(outQ, exactHalf, RoundMode::CAST_TRUNC, qs);
        } else {
            for (uint32_t r = 0U; r < qRows; ++r)
                Cast(outQ[r * qStride], exactHalf[r * stride],
                     RoundMode::CAST_TRUNC, hidden);
        }
        SetFlag<HardEvent::V_MTE3>(kEvt2);
        const DataCopyExtParams qCopy = MakeCopyExtQ(rows, hidden);
        WaitFlag<HardEvent::V_MTE3>(kEvt2);
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (alignedGmQ_) {
            DataCopy(quant_[0][baseOffset], outQ[0], rowElems);
            DataCopy(quant_[1][baseOffset], outQ[rows * qStride], rowElems);
        } else
#endif
        {
            DataCopyPad(quant_[0][baseOffset], outQ[0], qCopy);
            DataCopyPad(quant_[1][baseOffset], outQ[rows * qStride], qCopy);
        }
    }
private:
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<T> inputs_[InputCount], weights_[3], sumOut_, normOut_;
    GlobalTensor<int8_t> quant_[2];
    GlobalTensor<float> scales_[2];
    MultiAddRmsNormDynamicQuantTilingData data_;
    uint32_t rows_ = 0, stride_ = 0, qStride_ = 0, ioBytes_ = 0, scratchFloats_ = 0;
    bool alignedGmT_ = false, alignedGmQ_ = false;
    uint64_t begin_ = 0, end_ = 0;
};

// =============================================================================
// Wave 25 Regime B Crusher (c05..c10): Zero-TPipe Raw CCE Level-0 Kernels
//   - Combines every proven live-silicon win across Waves 15, 20, 24 & 25:
//     1. Direct UB[0..63] tiling DMA + zero GM stack pointer arrays + parallel inv=127.0f/red.
//     2. Fixed-8 chunking (rowsPerCore % 8 == 0): unlocks alignedSc=TRUE native 32B scale DMA
//        on 31/32 cores of c08 (blk=32, rpc=8) and 32/32 cores of c07!
//     3. Full-batch 3-barrier Stage 2 (Pass 1: 4-way interleaved FastExactRstdScalar + vmuls
//        with ZERO in-loop BL; Pass 2: zero-barrier vmul(gamma) + early hoisted outY / MTE3(y);
//        Pass 3: zero-barrier vmul(sm1/sm2)).
//     4. Full-batch per-lane 5-barrier Stage 3 vaxpy RHalfExact (invBuf/hiBuf/loBuf in dead UB part[],
//        4-row parallel r/127 & 127/r, ZERO in-loop BL, cuts barriers 100->10 on c08 & 130->10 on c09/c10)
//        WHILE preserving 100% Lane-0 MTE3(scale1/y1) overlap behind Lane 1!
// Guarded under !defined(ASCENDC_CPU_DEBUG) && __NPU_ARCH__ == 2201.
// =============================================================================
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RegBRawVconvInToF32(
    __ubuf__ float* dst, __ubuf__ T* src, uint8_t rep)
{
    if constexpr (std::is_same<T, half>::value) {
        vconv_f162f32(dst, src, rep, 1, 1, 8, 4);
    } else {
        vconv_bf162f32(dst, src, rep, 1, 1, 8, 4);
    }
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RegBRawVconvF32ToOutRint(
    __ubuf__ T* dst, __ubuf__ float* src, uint8_t rep)
{
    if constexpr (std::is_same<T, half>::value) {
        vconv_f322f16r(dst, src, rep, 1, 1, 4, 8);
    } else {
        vconv_f322bf16r(dst, src, rep, 1, 1, 4, 8);
    }
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RegBRawLoadT(
    __ubuf__ T* dst, __gm__ T* src,
    uint32_t rows, uint32_t hidden, uint8_t rightPad, bool alignedGmT)
{
    if (alignedGmT) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        reinterpret_cast<__gm__ void*>(src),
                        0, 1, static_cast<uint16_t>((rows * hidden) >> 4), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ void*>(dst),
                                  reinterpret_cast<__gm__ void*>(src),
                                  0, static_cast<uint16_t>(rows),
                                  static_cast<uint32_t>(hidden << 1),
                                  static_cast<uint8_t>(0), rightPad, 0U, 0U);
    }
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RegBRawStoreT(
    __gm__ T* dst, __ubuf__ T* src,
    uint32_t rows, uint32_t hidden, bool alignedGmT)
{
    if (alignedGmT) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>((rows * hidden) >> 4), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ void*>(dst),
                                  reinterpret_cast<__ubuf__ void*>(src),
                                  0, static_cast<uint16_t>(rows),
                                  static_cast<uint32_t>(hidden << 1),
                                  static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
    }
}

__aicore__ __attribute__((always_inline)) inline void RegBRawStoreQ(
    __gm__ int8_t* dst, __ubuf__ int8_t* src,
    uint32_t rows, uint32_t hidden, bool alignedGmQ)
{
    if (alignedGmQ) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>((rows * hidden) >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst),
                                 reinterpret_cast<__ubuf__ void*>(src),
                                 0, static_cast<uint16_t>(rows),
                                 static_cast<uint32_t>(hidden),
                                 static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
    }
}

__aicore__ inline __attribute__((noinline)) void RegBRawStoreScUnaligned(
    __gm__ float* dst, __ubuf__ float* src, uint32_t rows)
{
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(dst),
                              reinterpret_cast<__ubuf__ void*>(src),
                              0, 1, static_cast<uint32_t>(rows << 2),
                              static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

template <bool Pow256 = false>
__aicore__ __attribute__((always_inline)) inline void RegBRawStoreSc(
    __gm__ float* dst, __ubuf__ float* src, uint32_t rows, bool alignedSc)
{
    if (__builtin_expect(alignedSc, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>(rows >> 3), 0, 0);
    } else if constexpr (Pow256) {
        RegBRawStoreScUnaligned(dst, src, rows);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(dst),
                                  reinterpret_cast<__ubuf__ void*>(src),
                                  0, 1, static_cast<uint32_t>(rows << 2),
                                  static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
    }
}

template <bool UsePack = false, bool Pow256 = false>
__aicore__ __attribute__((always_inline)) inline float RegBRawExactReduce16Scalar(
    const __ubuf__ float* part,
    const __ubuf__ float* work,
    uint32_t rowIdx, uint32_t stride, uint32_t hidden, bool includeSub16, bool vecPreFolded4)
{
    const uint32_t base = rowIdx << 4;
    float l0 = part[base + 0U];
    float l1 = part[base + 1U];
    float l2 = part[base + 2U];
    float l3 = part[base + 3U];
    if constexpr (!Pow256) {
        const bool doSub16 = UsePack ? true : includeSub16;
        if (doSub16) {
            const uint32_t rowOff = rowIdx * stride;
            const uint32_t kStart = ((hidden >> 4) << 2) + (vecPreFolded4 ? 1U : 0U);
            const uint32_t kEnd = hidden >> 2;
            for (uint32_t k = kStart; k < kEnd; ++k) {
                const uint32_t off = rowOff + (k << 2);
                l0 += work[off + 0U];
                l1 += work[off + 1U];
                l2 += work[off + 2U];
                l3 += work[off + 3U];
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint32_t blk = 1U; blk < 4U; ++blk) {
        const uint32_t b = base + (blk << 2);
        l0 += part[b + 0U];
        l1 += part[b + 1U];
        l2 += part[b + 2U];
        l3 += part[b + 3U];
    }
    float total = 0.0f;
    if constexpr (!Pow256) {
        const bool doSub16 = UsePack ? true : includeSub16;
        if (doSub16) {
            const uint32_t tailBase = rowIdx * stride + (hidden & ~3U);
            const uint32_t tailRem = hidden & 3U;
            if (tailRem != 0U) {
                total += work[tailBase];
                if (tailRem >= 2U) {
                    total += work[tailBase + 1U];
                    if (tailRem == 3U) {
                        total += work[tailBase + 2U];
                    }
                }
            }
        }
    }
    total += l0;
    total += l1;
    total += l2;
    total += l3;
    return total;
}

__aicore__ inline __attribute__((noinline)) bool RegBRawBatchedCascadePartsFallback(
    __ubuf__ float* part, __ubuf__ float* src, __ubuf__ float* aux,
    uint32_t rows, uint32_t stride, uint32_t hidden)
{
    const uint32_t gpr = hidden >> 8;
    const uint32_t tailBlocks = (hidden - (gpr << 8)) >> 4;
    uint8_t sRep = static_cast<uint8_t>(stride >> 3);
    uint8_t r8 = static_cast<uint8_t>(rows);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    if (gpr == 0U) {
        if (tailBlocks == 0U) {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(rows << 4));
            vector_dup(part, 0.0f, 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        } else if (tailBlocks == 1U) {
            vadds(part, src, 0.0f, r8, 1, 1, 2, sRep);
            pipe_barrier(PIPE_V);
        } else {
            vadd(part, src, src + 16U, r8, 1, 1, 1, 2, sRep, sRep);
            pipe_barrier(PIPE_V);
            for (uint32_t tb = 2U; tb < tailBlocks; ++tb) {
                vadd(part, part, src + (tb << 4), r8, 1, 1, 1, 2, 2, sRep);
                pipe_barrier(PIPE_V);
            }
        }
        return (hidden & 15U) != 0U;
    }
    const uint32_t rows16 = rows << 4;
    __ubuf__ float* leaves = aux;
    __ubuf__ float* tailLeaf = aux + gpr * rows16;
    for (uint32_t g = 0U; g < gpr; ++g) {
        vadd(leaves + g * rows16, src + (g << 8), src + (g << 8) + 16U,
             r8, 1, 1, 1, 2, sRep, sRep);
    }
    if (tailBlocks >= 2U) {
        vadd(tailLeaf, src + (gpr << 8), src + (gpr << 8) + 16U,
             r8, 1, 1, 1, 2, sRep, sRep);
    } else if (tailBlocks == 1U) {
        vadds(tailLeaf, src + (gpr << 8), 0.0f, r8, 1, 1, 2, sRep);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t k = 2U; k < 16U; ++k) {
        for (uint32_t g = 0U; g < gpr; ++g) {
            vadd(leaves + g * rows16, leaves + g * rows16, src + (g << 8) + (k << 4),
                 r8, 1, 1, 1, 2, 2, sRep);
        }
        if (k < tailBlocks) {
            vadd(tailLeaf, tailLeaf, src + (gpr << 8) + (k << 4),
                 r8, 1, 1, 1, 2, 2, sRep);
        }
        pipe_barrier(PIPE_V);
    }
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(rows16));
    if (gpr == 1U) {
        if (tailBlocks != 0U) {
            vadd(part, tailLeaf, leaves, 1, 1, 1, 1, 8, 8, 8);
        } else {
            vadds(part, leaves, 0.0f, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
    } else {
        vadd(part, leaves, leaves + rows16, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 2U; g < gpr; ++g) {
            vadd(part, part, leaves + g * rows16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if (tailBlocks != 0U) {
            vadd(part, tailLeaf, part, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    return (hidden & 15U) != 0U;
}

template <bool UsePack = false, bool Compact2Lane = false, bool Pow256 = false>
__aicore__ inline bool RegBRawBatchedCascadeParts(
    __ubuf__ float* part, __ubuf__ float* src, __ubuf__ float* aux,
    uint32_t rows, uint32_t stride, uint32_t hidden)
{
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    if constexpr (!UsePack) {
        if (Pow256 || ((hidden & 255U) == 0U && (rows * (hidden >> 8)) <= 255U)) {
            const uint32_t gpr = hidden >> 8;
            uint8_t totalGroups = static_cast<uint8_t>(rows * gpr);
            __ubuf__ float* leaves = (gpr == 1U) ? part : aux;
            vadd(leaves, src, src + 16U, totalGroups, 1, 1, 1, 2, 32, 32);
            pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
            for (uint32_t k = 2U; k < 16U; ++k) {
                vadd(leaves, leaves, src + (k << 4), totalGroups, 1, 1, 1, 2, 2, 32);
                pipe_barrier(PIPE_V);
            }
            if (gpr > 1U) {
                uint8_t repStride = static_cast<uint8_t>(gpr << 1);
                uint8_t r8 = static_cast<uint8_t>(rows);
                vadd(part, leaves, leaves + 16U, r8, 1, 1, 1, 2, repStride, repStride);
                pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
                for (uint32_t g = 2U; g < gpr; ++g) {
                    vadd(part, part, leaves + (g << 4), r8, 1, 1, 1, 2, 2, repStride);
                    pipe_barrier(PIPE_V);
                }
            }
            return false;
        }
    }
    if constexpr (Pow256) {
        return false;
    }
    if constexpr (!Compact2Lane || UsePack) {
        const uint32_t gpr = hidden >> 8;
        const uint32_t tailBlocks = (hidden - (gpr << 8)) >> 4;
        uint8_t sRep = static_cast<uint8_t>(stride >> 3);
        uint8_t r8 = static_cast<uint8_t>(rows);
        if (gpr == 1U && tailBlocks == 0U) {
            vadd(part, src, src + 16U, r8, 1, 1, 1, 2, sRep, sRep);
            pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
            for (uint32_t k = 2U; k < 16U; ++k) {
                vadd(part, part, src + (k << 4), r8, 1, 1, 1, 2, 2, sRep);
                pipe_barrier(PIPE_V);
            }
            return (hidden & 15U) != 0U;
        }
        if constexpr (Compact2Lane) {
            if (gpr == 1U && stride == 512U && tailBlocks >= 2U && (rows << 1) <= 255U) {
                uint8_t tg8 = static_cast<uint8_t>(rows << 1);
                vadd(aux, src, src + 16U, tg8, 1, 1, 1, 2, 32, 32);
                pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
                for (uint32_t k = 2U; k < tailBlocks; ++k) {
                    vadd(aux, aux, src + (k << 4), tg8, 1, 1, 1, 2, 2, 32);
                    pipe_barrier(PIPE_V);
                }
#pragma clang loop unroll(disable)
                for (uint32_t k = tailBlocks; k < 16U; ++k) {
                    vadd(aux, aux, src + (k << 4), r8, 1, 1, 1, 4, 4, sRep);
                    pipe_barrier(PIPE_V);
                }
                vadd(part, aux + 16U, aux, r8, 1, 1, 1, 2, 4, 4);
                pipe_barrier(PIPE_V);
                return (hidden & 15U) != 0U;
            }
        } else {
            const uint32_t groupsPerRow = gpr + 1U;
            const uint32_t totalGroups = rows * groupsPerRow;
            if (gpr >= 1U && stride == (groupsPerRow << 8) && tailBlocks >= 2U && totalGroups <= 255U) {
                uint8_t tg8 = static_cast<uint8_t>(totalGroups);
                vadd(aux, src, src + 16U, tg8, 1, 1, 1, 2, 32, 32);
                pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
                for (uint32_t k = 2U; k < tailBlocks; ++k) {
                    vadd(aux, aux, src + (k << 4), tg8, 1, 1, 1, 2, 2, 32);
                    pipe_barrier(PIPE_V);
                }
                uint8_t lRep = static_cast<uint8_t>(groupsPerRow << 1);
#pragma clang loop unroll(disable)
                for (uint32_t k = tailBlocks; k < 16U; ++k) {
#pragma clang loop unroll(disable)
                    for (uint32_t g = 0U; g < gpr; ++g) {
                        vadd(aux + (g << 4), aux + (g << 4), src + (g << 8) + (k << 4),
                             r8, 1, 1, 1, lRep, lRep, sRep);
                    }
                    pipe_barrier(PIPE_V);
                }
                if (gpr == 1U) {
                    vadd(part, aux + 16U, aux, r8, 1, 1, 1, 2, lRep, lRep);
                    pipe_barrier(PIPE_V);
                } else {
                    vadd(part, aux, aux + 16U, r8, 1, 1, 1, 2, lRep, lRep);
                    pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
                    for (uint32_t g = 2U; g < gpr; ++g) {
                        vadd(part, part, aux + (g << 4), r8, 1, 1, 1, 2, 2, lRep);
                        pipe_barrier(PIPE_V);
                    }
                    vadd(part, aux + (gpr << 4), part, r8, 1, 1, 1, 2, lRep, 2);
                    pipe_barrier(PIPE_V);
                }
                return (hidden & 15U) != 0U;
            }
        }
    }
    return RegBRawBatchedCascadePartsFallback(part, src, aux, rows, stride, hidden);
}

__aicore__ inline __attribute__((noinline)) void RegBRawBatchedReduceMaxGeneral(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* tmp,
    uint32_t rows, uint32_t stride, uint32_t hidden)
{
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_mask_norm();
    uint8_t r8 = static_cast<uint8_t>(rows);
    uint8_t sRep = static_cast<uint8_t>(stride >> 3);
    if (stride <= 64U) {
        const uint64_t m = (hidden == 64U) ? ~0ULL : ((1ULL << hidden) - 1ULL);
        set_vector_mask(0ULL, m);
        vcmax(dst, src, r8, 1, 1, sRep, Order_t::ONLY_VALUE);
        return;
    }
    const uint32_t chunks = stride >> 6;
    const uint32_t tail = stride - (chunks << 6);
    const uint32_t rowPitch = (chunks + 7U) & ~7U;
    const uint32_t tailBase = rows * rowPitch;
    set_vector_mask(0ULL, ~0ULL);
    for (uint32_t r = 0U; r < rows; ++r) {
        vcmax(tmp + r * rowPitch, src + r * stride, static_cast<uint8_t>(chunks), 1, 1, 8,
              Order_t::ONLY_VALUE);
    }
    if (tail != 0U) {
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        for (uint32_t r = 0U; r < rows; ++r) {
            vcmax(tmp + tailBase + (r << 3), src + r * stride + (chunks << 6), 1, 1, 1, 8,
                  Order_t::ONLY_VALUE);
        }
    }
    pipe_barrier(PIPE_V);
    const uint64_t cm = (chunks == 64U) ? ~0ULL : ((1ULL << chunks) - 1ULL);
    set_vector_mask(0ULL, cm);
    vcmax(dst, tmp, r8, 1, 1, static_cast<uint8_t>(rowPitch >> 3), Order_t::ONLY_VALUE);
    if (tail != 0U) {
        __ubuf__ float* tailPacked = tmp + tailBase + (rows << 3);
        set_vector_mask(0ULL, 1ULL);
        vcmax(tailPacked, tmp + tailBase, r8, 1, 1, 1, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>((rows + 7U) & ~7U));
        vmax(dst, dst, tailPacked, 1, 1, 1, 1, 8, 8, 8);
    }
}

// Cold noinline 2-lane general ReduceMax fallback (prevents LLVM m==0 peel -> 1 reloc, -96 B, icm -19..-27% -> pure 4L on _8!).
__aicore__ inline __attribute__((noinline)) void RegBRawBatchedReduceMaxGeneral2Lane(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* tmp,
    uint32_t rows, uint32_t stride, uint32_t hidden, uint32_t scVecFloats)
{
    const uint32_t maxCalls = ((rows & 7U) == 0U) ? 1U : 2U;
    const uint32_t maxRows = (maxCalls == 1U) ? (rows << 1) : rows;
    const uint32_t rs = rows * stride;
#pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < maxCalls; ++m) {
        if (m != 0U) {
            pipe_barrier(PIPE_V);
        }
        RegBRawBatchedReduceMaxGeneral(dst + m * scVecFloats, src + m * rs, tmp, maxRows, stride, hidden);
    }
}

template <bool TwoLane = false, bool Pow256 = false, bool UsePack = false>
__aicore__ inline void RegBRawBatchedReduceMax(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* tmp,
    uint32_t rows, uint32_t stride, uint32_t hidden, uint32_t scVecFloats = 0U)
{
    const uint32_t totalRows = TwoLane ? (rows << 1) : rows;
    const uint32_t basePow = Pow256 ? stride
        : ((stride >= 1024U) ? 1024U : ((stride >= 512U) ? 512U : ((stride >= 256U) ? 256U : 0U)));
    if ((Pow256 || UsePack) || (basePow != 0U && stride < basePow + 64U && (stride >> 3) <= 255U && totalRows <= 255U)) {
        set_mask_norm();
        uint8_t sRep = static_cast<uint8_t>(stride >> 3);
        uint8_t rAll = static_cast<uint8_t>(totalRows);
        if constexpr (!Pow256) {
            if (hidden > basePow) {
                const uint32_t rem = hidden - basePow;
                set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
                vmax(src, src, src + basePow, rAll, 1, 1, 1, sRep, sRep, sRep);
                pipe_barrier(PIPE_V);
            }
        }
        set_vector_mask(0ULL, ~0ULL);
        const uint32_t minHalf = Pow256 ? 64U : 128U;
#pragma clang loop unroll(disable)
        for (uint32_t half = basePow >> 1; half >= minHalf; half >>= 1) {
            const uint32_t cnt = half >> 6;
            const uint32_t cMask = cnt - 1U;
#pragma clang loop unroll(disable)
            for (uint32_t c = 0U; c < cnt; ++c) {
                vmax(src + (c << 6), src + (c << 6),
                     src + half + (((c + 1U) & cMask) << 6),
                     rAll, 1, 1, 1, sRep, sRep, sRep);
            }
            pipe_barrier(PIPE_V);
        }
        if constexpr (!Pow256) {
            vmax(src, src, src + 64U, rAll, 1, 1, 1, sRep, sRep, sRep);
            pipe_barrier(PIPE_V);
        }
        if constexpr (TwoLane && !Pow256) {
            if ((rows & 7U) == 0U) {
                vcmax(dst, src, rAll, 1, 1, sRep, Order_t::ONLY_VALUE);
            } else {
                uint8_t r8 = static_cast<uint8_t>(rows);
                vcmax(dst, src, r8, 1, 1, sRep, Order_t::ONLY_VALUE);
                vcmax(dst + scVecFloats, src + rows * stride, r8, 1, 1, sRep, Order_t::ONLY_VALUE);
            }
        } else {
            vcmax(dst, src, rAll, 1, 1, sRep, Order_t::ONLY_VALUE);
        }
        return;
    }
    if constexpr (!Pow256 && !UsePack) {
        if constexpr (TwoLane) {
            RegBRawBatchedReduceMaxGeneral2Lane(dst, src, tmp, rows, stride, hidden, scVecFloats);
        } else {
            RegBRawBatchedReduceMaxGeneral(dst, src, tmp, rows, stride, hidden);
        }
    }
}

// Count-mode vreducev2 compaction (pattern_mode=0, custom bitmask in maskBuf, src1_repeat_stride=8 per CANN 9.0.0 asc_reduce_impl.h:39..45).
// Restores set_mask_norm() + set_vector_mask(-1, -1) immediately on return.
__aicore__ __attribute__((always_inline)) inline void RegBRawPackU16(
    __ubuf__ void* dst, __ubuf__ void* src0, __ubuf__ uint16_t* maskBuf, uint32_t rs)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(rs));
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(dst),
              reinterpret_cast<__ubuf__ uint16_t*>(src0),
              maskBuf,
              static_cast<uint16_t>(1U), static_cast<uint8_t>(1U),
              static_cast<uint8_t>(0U), static_cast<uint16_t>(8U),
              static_cast<uint8_t>(8U));
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

// Wave 56B count-mode vreducev2 (precondition: caller is already in set_mask_count() with vector_mask == rs; zero norm/count roundtrip).
__aicore__ __attribute__((always_inline)) inline void RegBRawPackU16Count(
    __ubuf__ void* dst, __ubuf__ void* src0, __ubuf__ uint16_t* maskBuf)
{
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(dst),
              reinterpret_cast<__ubuf__ uint16_t*>(src0),
              maskBuf,
              static_cast<uint16_t>(1U), static_cast<uint8_t>(1U),
              static_cast<uint8_t>(0U), static_cast<uint16_t>(8U),
              static_cast<uint8_t>(8U));
}

// Build vreducev2 bitmask purely on PIPE_S inside Stage 1 cascade shadow (0 PIPE_V ops, 0 Stage 1 stall).
__aicore__ __attribute__((always_inline)) inline void RegBRawBuildPackMask(
    __ubuf__ uint16_t* maskBuf, uint32_t maskBytes, uint32_t rows, uint32_t stride, uint32_t hidden)
{
    __ubuf__ uint64_t* const m64 = reinterpret_cast<__ubuf__ uint64_t*>(maskBuf);
    const uint32_t n64 = maskBytes >> 3;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < n64; i += 4U) {
        m64[i + 0U] = ~0ULL;
        m64[i + 1U] = ~0ULL;
        m64[i + 2U] = ~0ULL;
        m64[i + 3U] = ~0ULL;
    }
    const uint32_t wordsPerRow = stride >> 4;
    const uint32_t tailIdx = hidden >> 4;
    const uint16_t tailMask = static_cast<uint16_t>((1U << (hidden & 15U)) - 1U);
#pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) {
        maskBuf[r * wordsPerRow + tailIdx] = tailMask;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

// Cold noinline fixup for Stage 2 when any row hits outside normal [2^-125, 2^126).
__aicore__ inline __attribute__((noinline)) void RegBRawStage2RstdSlowFixup(
    __ubuf__ float* sum, const __ubuf__ float* part, const __ubuf__ float* work,
    uint32_t rows, uint32_t stride, uint32_t hidden,
    float hiddenFloat, float invHidden, float epsilon,
    bool includeSub16, bool vecPreFolded4, uint32_t slowRowMask)
{
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(stride));
#pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) {
        if ((slowRowMask & (1U << r)) != 0U) {
            const float t = RegBRawExactReduce16Scalar(part, work, r, stride, hidden, includeSub16, vecPreFolded4);
            const float rstd = ScalarExactRstdValFallback(t, hidden, hiddenFloat, invHidden, epsilon);
            const uint32_t off = r * stride;
            vmuls(sum + off, sum + off, static_cast<float>(rstd), 1, 1, 1, 8, 8);
        }
    }
}

// Register-only 6-arg cold fixup for Pow256 (0 stack args, 0 hot hiddenFloat live!).
__aicore__ inline __attribute__((noinline)) void RegBRawStage2Pow2SlowFixup(
    __ubuf__ float* sum, const __ubuf__ float* part,
    uint32_t rows, uint32_t hidden, float invHidden, float epsilon)
{
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(hidden));
    const uint32_t hExpDelta = (hidden >> 9) << 23;
    SharedFloatBits hf;
    hf.u = 0x43800000U + hExpDelta;
#pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) {
        const float t = RegBRawExactReduce16Scalar<false, true>(part, part, r, hidden, hidden, false, false);
        const float rstd = ScalarExactRstdValFallback(t, hidden, hf.f, invHidden, epsilon);
        const uint32_t off = r * hidden;
        vmuls(sum + off, sum + off, static_cast<float>(rstd), 1, 1, 1, 8, 8);
    }
}

// Wave 62B Unified 0-barrier 1-op PIPE_V vsqrt seeding across ALL Regime B (k8/k9, k14/k15, k24/k25)!
// Uses stage2Buf (outSc: aBuf=stage2Buf, yBuf=stage2Buf+vecRows) + S->V/V->S E1 -> 100% disjoint from aux/gammaF/work/part/sum!
template <bool UsePack = false, bool Pow256 = false>
__aicore__ __attribute__((always_inline)) inline void RegBRawStage2NormGamma(
    __ubuf__ float* sum, const __ubuf__ float* part, const __ubuf__ float* work,
    __ubuf__ float* gammaF, __ubuf__ float* stage2Buf, uint32_t vecRows,
    uint32_t rows, uint32_t stride, uint32_t hidden,
    float hiddenFloat, float invHidden, float epsilon,
    bool includeSub16, bool vecPreFolded4)
{
    uint32_t slowRowMask = 0U;
    __ubuf__ float* const aBuf = stage2Buf;
    __ubuf__ float* const yBuf = stage2Buf + vecRows;
    if constexpr (Pow256) {
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
            const float t = RegBRawExactReduce16Scalar<false, true>(
                part, work, r, stride, hidden, includeSub16, vecPreFolded4);
            const float a = t * invHidden + epsilon;
            SharedFloatBits b;
            b.f = a;
            if (__builtin_expect((b.u - 0x01000000U) < 0x7e000000U, 1)) {
                aBuf[r] = a;
            } else {
                slowRowMask = 1U;
            }
        }
    } else {
        const bool isPow2 = UsePack ? false : ((hidden & (hidden - 1U)) == 0U);
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; r += 2U) {
            const uint32_t r1 = (r + 1U < rows) ? (r + 1U) : r;
            float t0 = 0.0f;
            float t1 = 0.0f;
#pragma clang loop unroll(disable)
            for (uint32_t j = 0U; j < 2U; ++j) {
                const float tj = RegBRawExactReduce16Scalar<UsePack, false>(
                    part, work, (j == 0U) ? r : r1, stride, hidden, includeSub16, vecPreFolded4);
                if (j == 0U) { t0 = tj; } else { t1 = tj; }
            }
            const float m0 = isPow2 ? (t0 * invHidden) : (t0 / hiddenFloat);
            const float m1 = isPow2 ? (t1 * invHidden) : (t1 / hiddenFloat);
            const float a0 = m0 + epsilon;
            const float a1 = m1 + epsilon;
            SharedFloatBits b0, b1;
            b0.f = a0;
            b1.f = a1;
            if (__builtin_expect((b0.u - 0x01000000U) < 0x7e000000U &&
                                 (b1.u - 0x01000000U) < 0x7e000000U, 1)) {
                aBuf[r] = a0;
                if (r + 1U < rows) { aBuf[r1] = a1; }
            } else {
                slowRowMask = 1U;
            }
        }
    }
    if (__builtin_expect(slowRowMask == 0U, 1)) {
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        set_mask_norm();
        set_vector_mask(0ULL, (1ULL << rows) - 1ULL);
        vsqrt(yBuf, aBuf, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(stride));
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; r += 2U) {
            const uint32_t r1 = Pow256 ? (r + 1U) : ((r + 1U < rows) ? (r + 1U) : r);
            const float a0 = aBuf[r];
            const float y0 = yBuf[r];
            const float a1 = aBuf[r1];
            const float y1 = yBuf[r1];
            float rt0 = 0.0f;
            float rt1 = 0.0f;
            if constexpr (Pow256) {
#pragma clang loop unroll(disable)
                for (uint32_t j = 0U; j < 2U; ++j) {
                    const float rtj = FastExactRootNormal((j == 0U) ? a0 : a1, (j == 0U) ? y0 : y1);
                    if (j == 0U) { rt0 = rtj; } else { rt1 = rtj; }
                }
            } else {
                rt0 = FastExactRootNormal(a0, y0);
                rt1 = FastExactRootNormal(a1, y1);
            }
            const float rstd0 = 1.0f / rt0;
            const float rstd1 = 1.0f / rt1;
            const uint32_t off0 = r * stride;
            vmuls(sum + off0, sum + off0, static_cast<float>(rstd0), 1, 1, 1, 8, 8);
            if constexpr (Pow256) {
                vmuls(sum + off0 + stride, sum + off0 + stride, static_cast<float>(rstd1), 1, 1, 1, 8, 8);
            } else if (r + 1U < rows) {
                vmuls(sum + off0 + stride, sum + off0 + stride, static_cast<float>(rstd1), 1, 1, 1, 8, 8);
            }
        }
    } else {
        if constexpr (Pow256) {
            RegBRawStage2Pow2SlowFixup(sum, part, rows, hidden, invHidden, epsilon);
        } else {
            slowRowMask = static_cast<uint32_t>((1ULL << rows) - 1ULL);
            RegBRawStage2RstdSlowFixup(sum, part, work, rows, stride, hidden,
                                       hiddenFloat, invHidden, epsilon, includeSub16, vecPreFolded4, slowRowMask);
        }
    }
    pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
    for (uint32_t r2 = 0U; r2 < rows; ++r2) {
        const uint32_t off = r2 * stride;
        vmul(sum + off, sum + off, gammaF, 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <bool IsPow2 = true, bool AllowMultiBlock = false>
__aicore__ __attribute__((always_inline)) inline void RawPipeVDekkerRstd(
    __ubuf__ float* brc, __ubuf__ float* s, __ubuf__ float* rOut, __ubuf__ float* red,
    float invHidden, float hiddenFloat, float eps, uint32_t rows = 8U, uint32_t vN = 8U)
{
    using F32P = __ubuf__ float*; using U16P = __ubuf__ uint16_t*;
    const uint32_t step = AllowMultiBlock ? vN : 8U;
    F32P aBuf = s, rt0 = s + step, rtHi = s + step * 2U, rtLo = s + step * 3U;
    F32P s0 = s + step * 4U, s1 = s + step * 5U, s3 = s + step * 6U, q0 = s + step * 7U;
    F32P qHi = s + step * 8U, qLo = s + step * 9U, hq0 = s + step * 10U, c1 = s + step * 11U;
    auto m12 = reinterpret_cast<__ubuf__ uint32_t*>(s + step * 12U);
    auto um = reinterpret_cast<U16P>(m12);
    F32P e0 = s + step * 13U;
    const uint64_t vMask = (1ULL << rows) - 1ULL;
    const uint64_t u16Mask = (AllowMultiBlock && rows == 32U) ? ~0ULL : ((1ULL << (rows << 1)) - 1ULL);
    uint8_t brcRep = AllowMultiBlock ? static_cast<uint8_t>(vN >> 3) : static_cast<uint8_t>(1U);

    set_mask_norm(); set_vector_mask(0ULL, vMask);
    vector_dup(c1, 1.0f, 1, 1, 1, 8, 0);
    vector_dup(m12, static_cast<uint32_t>(0xfffff000U), 1, 1, 1, 8, 0);
    if constexpr (IsPow2) {
        (void)hiddenFloat;
        vmuls(aBuf, red, static_cast<float>(invHidden), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadds(aBuf, aBuf, static_cast<float>(eps), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    } else {
        vector_dup(s0, static_cast<float>(hiddenFloat), 1, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vdiv(s1, red, s0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, u16Mask);
        vand(reinterpret_cast<U16P>(rtHi), reinterpret_cast<U16P>(s1), um, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, vMask); pipe_barrier(PIPE_V);
        vsub(rtLo, s1, rtHi, 1, 1, 1, 1, 8, 8, 8);
        vmuls(s3, rtHi, static_cast<float>(hiddenFloat), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vsub(aBuf, red, s3, 1, 1, 1, 1, 8, 8, 8);
        vmuls(q0, rtLo, static_cast<float>(hiddenFloat), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vsub(aBuf, aBuf, q0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vaxpy(s1, aBuf, static_cast<float>(invHidden), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadds(aBuf, s1, static_cast<float>(eps), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    }
    vsqrt(rt0, aBuf, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    if (__builtin_expect(eps == 0.0f, 0)) { vmaxs(rt0, rt0, 1.17549435e-38f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    vdiv(q0, c1, rt0, 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, u16Mask);
    vand(reinterpret_cast<U16P>(rtHi), reinterpret_cast<U16P>(rt0), um, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vand(reinterpret_cast<U16P>(qHi), reinterpret_cast<U16P>(q0), um, 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, vMask);
    vsub(rtLo, rt0, rtHi, 1, 1, 1, 1, 8, 8, 8);
    vmul(s0, rtHi, rtHi, 1, 1, 1, 1, 8, 8, 8);
    vmuls(s1, rtHi, 2.0f, 1, 1, 1, 8, 8);
    vmuls(hq0, q0, 0.5f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vsub(s0, aBuf, s0, 1, 1, 1, 1, 8, 8, 8);
    vmul(s1, s1, rtLo, 1, 1, 1, 1, 8, 8, 8);
    vmul(s3, rtLo, rtLo, 1, 1, 1, 1, 8, 8, 8);
    vsub(qLo, q0, qHi, 1, 1, 1, 1, 8, 8, 8);
    vmul(e0, rtHi, qHi, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(s0, s0, s1, 1, 1, 1, 1, 8, 8, 8);
    vsub(e0, c1, e0, 1, 1, 1, 1, 8, 8, 8);
    vmul(aBuf, rtHi, qLo, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(s0, s0, s3, 1, 1, 1, 1, 8, 8, 8);
    vsub(e0, e0, aBuf, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmul(s1, s0, hq0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(s3, rt0, s1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(rtLo, s3, rtHi, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmul(s1, rtLo, q0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(e0, e0, s1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmul(e0, e0, q0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(rOut, q0, e0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brc), reinterpret_cast<__ubuf__ uint32_t*>(rOut), 1, 8, brcRep); pipe_barrier(PIPE_V);
}

// Cold noinline single-row exact fixup for RegBRawStage2Hybrid when any row hits out-of-range or ±2^-34 guard (~0.28%).
// Reads precomputed exact 16-chain tBuf[r] (in outSc), overwrites flagged rOut[r] on PIPE_S, and flushes S->V WAW before Stage 3.
__aicore__ inline __attribute__((noinline)) void RegBRawStage2RstdSlowFixupFromT(
    __ubuf__ float* rOut, const __ubuf__ float* tBuf, const __ubuf__ float* flagBuf,
    uint32_t rows, uint32_t hidden, float hiddenFloat, float invHidden, float epsilon)
{
#pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) {
        if (flagBuf[r] != 0.0f) {
            rOut[r] = ScalarExactRstdValFallback(tBuf[r], hidden, hiddenFloat, invHidden, epsilon);
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
}

// Wave 49 Hybrid PIPE_V Stage 2 rstd (exact dual of RegBRawStage3Hybrid; #482 §2.1):
//   - PIPE_S fills exact 16-chain tBuf[0..rows-1] into dead outSc[0..vN-1] (1 copy of ExactReduce16Scalar!).
//   - PIPE_V computes exact m=t/H (1-step 12-bit Dekker vdiv), exact y1=sqrt(aSafe) + r1=1/y1 (ungrouped Dekker)
//     + ±2^-34 guard band + range clamp [2^-96, 2^120] inside dead work[0..11*vN-1] (0 extra UB, hidden behind MTE3(x)!).
//   - 0 scalar FDIVs, 0 scalar 3xNR, 0 inline FastExactRootNormal, -1.2 KiB ELF across _8.._15, 4-wide preloaded vmuls!
// Precondition: gammaF[0..stride-1] ready before Pass 2 barrier, part/work ready on PIPE_S.
// Postcondition: sum[0..rs-1] = norm * gamma ready after pipe_barrier(PIPE_V), mask = count(stride).
template <bool UsePack = false>
__aicore__ __attribute__((always_inline)) inline void RegBRawStage2Hybrid(
    __ubuf__ float* sum, const __ubuf__ float* part, __ubuf__ float* work,
    __ubuf__ float* gammaF, __ubuf__ float* outSc,
    uint32_t rows, uint32_t stride, uint32_t hidden,
    float hiddenFloat, float invHidden, float epsilon,
    bool includeSub16, bool vecPreFolded4)
{
    const uint32_t vN = (rows + 7U) & ~7U;
    __ubuf__ float* const tBuf = outSc;
    __ubuf__ float* const rOut = outSc + vN;
#pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) {
        tBuf[r] = RegBRawExactReduce16Scalar<UsePack>(part, work, r, stride, hidden, includeSub16, vecPreFolded4);
    }
#pragma clang loop unroll(disable)
    for (uint32_t r = rows; r < vN; ++r) {
        tBuf[r] = 1.0f;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);

    __ubuf__ float* const s0 = work;             // tSafe -> a -> (yh+yh) -> g_y -> rh0 -> g_r
    __ubuf__ float* const s1 = s0 + vN;          // m0 / y0 -> rl0
    __ubuf__ float* const s2 = s1 + vN;          // inv0
    __ubuf__ float* const s3 = s2 + vN;          // mHi / yh / y_hi / r_hi
    __ubuf__ float* const s4 = s3 + vN;          // mLo / yl / y_lo / rem_r / r_lo
    __ubuf__ float* const s5 = s4 + vN;          // p1 / rem_y / y1h
    __ubuf__ float* const s6 = s5 + vN;          // p2 / rangeDiff / dy / y1l / dr
    __ubuf__ float* const s7 = s6 + vN;          // cH / aSafe / y1
    __ubuf__ float* const s8 = s7 + vN;          // flagBuf (>= 0.0f; 0.0f iff all exact checks pass)
    __ubuf__ float* const s9 = s8 + vN;          // c1 = 1.0f -> flagMax[0]
    __ubuf__ uint32_t* const s10 = reinterpret_cast<__ubuf__ uint32_t*>(s9 + vN); // mask12 = 0xfffff000U

    const uint64_t vMask = (1ULL << vN) - 1ULL;
    const uint64_t rowMask = (1ULL << rows) - 1ULL;
    const uint64_t u16Mask = (vN == 32U) ? ~0ULL : ((1ULL << (vN << 1)) - 1ULL);
    const bool isPow2 = UsePack ? false : ((hidden & (hidden - 1U)) == 0U);

    constexpr float kMaxT = 8.307675e+34f;       // 2^116
    constexpr float kMinNormalA = 1.2621775e-29f; // 2^-96 (zero subnormal underflow in rem_y!)
    constexpr float kMaxNormalA = 1.329228e+36f;  // 2^120
    constexpr float kGuard2m34 = 5.820766e-11f;   // 2^-34 (0/2M unflagged up to ±12 ULP!)

    set_mask_norm();
    set_vector_mask(0ULL, vMask);
    vector_dup(s9, 1.0f, 1, 1, 1, 8, 0);
    vector_dup(s10, static_cast<uint32_t>(0xfffff000U), 1, 1, 1, 8, 0);
    vmins(s0, tBuf, static_cast<float>(kMaxT), 1, 1, 1, 8, 8);
    if (!isPow2) {
        vector_dup(s7, static_cast<float>(hiddenFloat), 1, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);

    // Step 2A: Exact m = t / H (1-step 12-bit Dekker vdiv for !isPow2) + a = m + eps + range clamp!
    vsub(s8, tBuf, s0, 1, 1, 1, 1, 8, 8, 8); // >= 0.0f since s0 = min(tBuf, kMaxT)
    if (isPow2) {
        vmuls(s1, s0, static_cast<float>(invHidden), 1, 1, 1, 8, 8); // disjoint dst s1 (no WAR on s0!)
        pipe_barrier(PIPE_V);
        vadds(s0, s1, static_cast<float>(epsilon), 1, 1, 1, 8, 8);
    } else {
        vdiv(s1, s0, s7, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, u16Mask);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(s3),
             reinterpret_cast<__ubuf__ uint16_t*>(s1),
             reinterpret_cast<__ubuf__ uint16_t*>(s10), 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, vMask);
        pipe_barrier(PIPE_V);
        vsub(s4, s1, s3, 1, 1, 1, 1, 8, 8, 8);
        vmuls(s5, s3, static_cast<float>(hiddenFloat), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(s0, s0, s5, 1, 1, 1, 1, 8, 8, 8);
        vmuls(s6, s4, static_cast<float>(hiddenFloat), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(s0, s0, s6, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(s1, s0, static_cast<float>(invHidden), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(s0, s1, static_cast<float>(epsilon), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vmaxs(s7, s0, static_cast<float>(kMinNormalA), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmins(s7, s7, static_cast<float>(kMaxNormalA), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s6, s0, s7, 1, 1, 1, 1, 8, 8, 8);
    vsqrt(s1, s7, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // Step 2B: Ungrouped Dekker sqrt refinement + ±2^-34 guard band -> y1 (s7)!
    vabs(s6, s6, 1, 1, 1, 8, 8);
    vdiv(s2, s9, s1, 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, u16Mask);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(s3),
         reinterpret_cast<__ubuf__ uint16_t*>(s1),
         reinterpret_cast<__ubuf__ uint16_t*>(s10), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, vMask);
    pipe_barrier(PIPE_V);
    vadd(s8, s8, s6, 1, 1, 1, 1, 8, 8, 8);
    vsub(s4, s1, s3, 1, 1, 1, 1, 8, 8, 8);
    vmul(s5, s3, s3, 1, 1, 1, 1, 8, 8, 8);
    vadd(s0, s3, s3, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s5, s7, s5, 1, 1, 1, 1, 8, 8, 8);
    vmul(s0, s0, s4, 1, 1, 1, 1, 8, 8, 8);
    vmul(s6, s4, s4, 1, 1, 1, 1, 8, 8, 8); // disjoint dst s6 (no WAR on s4!)
    pipe_barrier(PIPE_V);
    vsub(s5, s5, s0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s5, s5, s6, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(s5, s5, 0.5f, 1, 1, 1, 8, 8);
    vmuls(s0, s1, static_cast<float>(kGuard2m34), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(s6, s5, s2, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s7, s1, s6, 1, 1, 1, 1, 8, 8, 8);
    vadd(s3, s6, s0, 1, 1, 1, 1, 8, 8, 8);
    vsub(s4, s6, s0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s3, s1, s3, 1, 1, 1, 1, 8, 8, 8);
    vadd(s4, s1, s4, 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, u16Mask);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(s5),
         reinterpret_cast<__ubuf__ uint16_t*>(s7),
         reinterpret_cast<__ubuf__ uint16_t*>(s10), 1, 1, 1, 1, 8, 8, 8);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(s0),
         reinterpret_cast<__ubuf__ uint16_t*>(s2),
         reinterpret_cast<__ubuf__ uint16_t*>(s10), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, vMask);
    pipe_barrier(PIPE_V);

    // Step 2C: Ungrouped Dekker recip refinement + ±2^-34 guard band -> rOut (r1) + vcmax(flagBuf)!
    vsub(s3, s3, s4, 1, 1, 1, 1, 8, 8, 8); // y_hi - y_lo >= 0.0f
    vsub(s6, s7, s5, 1, 1, 1, 1, 8, 8, 8);
    vsub(s1, s2, s0, 1, 1, 1, 1, 8, 8, 8);
    vmul(rOut, s5, s0, 1, 1, 1, 1, 8, 8, 8); // disjoint dst rOut (no WAR on s4!)
    pipe_barrier(PIPE_V);
    vadd(s8, s8, s3, 1, 1, 1, 1, 8, 8, 8);
    vsub(s4, s9, rOut, 1, 1, 1, 1, 8, 8, 8);
    vmul(s5, s5, s1, 1, 1, 1, 1, 8, 8, 8);
    vmul(s0, s6, s0, 1, 1, 1, 1, 8, 8, 8);
    vmul(s7, s6, s1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s4, s4, s5, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s4, s4, s0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s4, s4, s7, 1, 1, 1, 1, 8, 8, 8);
    vmuls(s0, s2, static_cast<float>(kGuard2m34), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(s6, s4, s2, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(rOut, s2, s6, 1, 1, 1, 1, 8, 8, 8);
    vadd(s3, s6, s0, 1, 1, 1, 1, 8, 8, 8);
    vsub(s4, s6, s0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s3, s2, s3, 1, 1, 1, 1, 8, 8, 8);
    vadd(s4, s2, s4, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s3, s3, s4, 1, 1, 1, 1, 8, 8, 8); // r_hi - r_lo >= 0.0f
    pipe_barrier(PIPE_V);
    vadd(s8, s8, s3, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, rowMask);
    vcmax(s9, s8, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);

    if (__builtin_expect(s9[0] != 0.0f, 0)) {
        RegBRawStage2RstdSlowFixupFromT(rOut, tBuf, s8, rows, hidden, hiddenFloat, invHidden, epsilon);
    }

    // Pass 1 (4-wide LD.UB preloaded vmuls) + Pass 2 (gamma vmul):
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(stride));
    uint32_t r = 0U;
#pragma clang loop unroll(disable)
    for (; r + 4U <= rows; r += 4U) {
        const float c0 = rOut[r + 0U];
        const float c1 = rOut[r + 1U];
        const float c2 = rOut[r + 2U];
        const float c3 = rOut[r + 3U];
        const uint32_t off0 = r * stride;
        const uint32_t off1 = off0 + stride;
        const uint32_t off2 = off1 + stride;
        const uint32_t off3 = off2 + stride;
        vmuls(sum + off0, sum + off0, static_cast<float>(c0), 1, 1, 1, 8, 8);
        vmuls(sum + off1, sum + off1, static_cast<float>(c1), 1, 1, 1, 8, 8);
        vmuls(sum + off2, sum + off2, static_cast<float>(c2), 1, 1, 1, 8, 8);
        vmuls(sum + off3, sum + off3, static_cast<float>(c3), 1, 1, 1, 8, 8);
    }
#pragma clang loop unroll(disable)
    for (; r < rows; ++r) {
        const uint32_t off = r * stride;
        vmuls(sum + off, sum + off, static_cast<float>(rOut[r]), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
    for (uint32_t r2 = 0U; r2 < rows; ++r2) {
        const uint32_t off = r2 * stride;
        vmul(sum + off, sum + off, gammaF, 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

// Wave 48 4-Wide LD.UB Scalar-Preload Helper for RegBRawStage3Hybrid (hides ~75% of UB load latency + halves loop branches!).
template <bool TwoLane, bool IsVaxpy, bool Pow256 = false>
__aicore__ __attribute__((always_inline)) inline void RegBRawStage3PreloadPass(
    __ubuf__ float* dst0, __ubuf__ float* dst1, __ubuf__ float* src0, __ubuf__ float* src1,
    const __ubuf__ float* coef, uint32_t rows, uint32_t scVecFloats, uint32_t stride)
{
    if constexpr (TwoLane) {
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; r += 2U) {
            const uint32_t r1 = Pow256 ? (r + 1U) : ((r + 1U < rows) ? (r + 1U) : r);
            const float c00 = coef[r];
            const float c10 = coef[scVecFloats + r];
            const float c01 = coef[r1];
            const float c11 = coef[scVecFloats + r1];
            const uint32_t off0 = r * stride;
            if constexpr (IsVaxpy) {
                vaxpy(dst0 + off0, src0 + off0, static_cast<float>(c00), 1, 1, 1, 8, 8);
                vaxpy(dst1 + off0, src1 + off0, static_cast<float>(c10), 1, 1, 1, 8, 8);
                if constexpr (Pow256) {
                    const uint32_t off1 = off0 + stride;
                    vaxpy(dst0 + off1, src0 + off1, static_cast<float>(c01), 1, 1, 1, 8, 8);
                    vaxpy(dst1 + off1, src1 + off1, static_cast<float>(c11), 1, 1, 1, 8, 8);
                } else if (r + 1U < rows) {
                    const uint32_t off1 = off0 + stride;
                    vaxpy(dst0 + off1, src0 + off1, static_cast<float>(c01), 1, 1, 1, 8, 8);
                    vaxpy(dst1 + off1, src1 + off1, static_cast<float>(c11), 1, 1, 1, 8, 8);
                }
            } else {
                vmuls(dst0 + off0, src0 + off0, static_cast<float>(c00), 1, 1, 1, 8, 8);
                vmuls(dst1 + off0, src1 + off0, static_cast<float>(c10), 1, 1, 1, 8, 8);
                if constexpr (Pow256) {
                    const uint32_t off1 = off0 + stride;
                    vmuls(dst0 + off1, src0 + off1, static_cast<float>(c01), 1, 1, 1, 8, 8);
                    vmuls(dst1 + off1, src1 + off1, static_cast<float>(c11), 1, 1, 1, 8, 8);
                } else if (r + 1U < rows) {
                    const uint32_t off1 = off0 + stride;
                    vmuls(dst0 + off1, src0 + off1, static_cast<float>(c01), 1, 1, 1, 8, 8);
                    vmuls(dst1 + off1, src1 + off1, static_cast<float>(c11), 1, 1, 1, 8, 8);
                }
            }
        }
    } else {
        (void)dst1; (void)src1; (void)scVecFloats;
        uint32_t r = 0U;
#pragma clang loop unroll(disable)
        for (; r + 4U <= rows; r += 4U) {
            const float c0 = coef[r + 0U];
            const float c1 = coef[r + 1U];
            const float c2 = coef[r + 2U];
            const float c3 = coef[r + 3U];
            const uint32_t off0 = r * stride;
            const uint32_t off1 = off0 + stride;
            const uint32_t off2 = off1 + stride;
            const uint32_t off3 = off2 + stride;
            if constexpr (IsVaxpy) {
                vaxpy(dst0 + off0, src0 + off0, static_cast<float>(c0), 1, 1, 1, 8, 8);
                vaxpy(dst0 + off1, src0 + off1, static_cast<float>(c1), 1, 1, 1, 8, 8);
                vaxpy(dst0 + off2, src0 + off2, static_cast<float>(c2), 1, 1, 1, 8, 8);
                vaxpy(dst0 + off3, src0 + off3, static_cast<float>(c3), 1, 1, 1, 8, 8);
            } else {
                vmuls(dst0 + off0, src0 + off0, static_cast<float>(c0), 1, 1, 1, 8, 8);
                vmuls(dst0 + off1, src0 + off1, static_cast<float>(c1), 1, 1, 1, 8, 8);
                vmuls(dst0 + off2, src0 + off2, static_cast<float>(c2), 1, 1, 1, 8, 8);
                vmuls(dst0 + off3, src0 + off3, static_cast<float>(c3), 1, 1, 1, 8, 8);
            }
        }
#pragma clang loop unroll(disable)
        for (; r < rows; ++r) {
            const uint32_t off = r * stride;
            if constexpr (IsVaxpy) {
                vaxpy(dst0 + off, src0 + off, static_cast<float>(coef[r]), 1, 1, 1, 8, 8);
            } else {
                vmuls(dst0 + off, src0 + off, static_cast<float>(coef[r]), 1, 1, 1, 8, 8);
            }
        }
    }
}

__aicore__ __attribute__((noinline)) inline void RegBRawFallbackQuantStage3(
    __ubuf__ half* dstH, const __ubuf__ float* srcF, const __ubuf__ float* outSc,
    uint32_t rows, uint32_t stride, uint32_t laneScSpan)
{
    const uint32_t rs = rows * stride;
    const uint32_t lanes = (laneScSpan != 0U) ? 2U : 1U;
    for (uint32_t ln = 0U; ln < lanes; ++ln) {
        const uint32_t lBase = ln * rs;
        const uint32_t sBase = ln * laneScSpan;
        for (uint32_t r = 0U; r < rows; ++r) {
            const float s = outSc[sBase + r];
            const uint32_t base = lBase + r * stride;
            if (s == 0.0f) {
                for (uint32_t c = 0U; c < stride; ++c) dstH[base + c] = static_cast<half>(0.0f);
            } else {
                for (uint32_t c = 0U; c < stride; ++c) {
                    const float val = srcF[base + c] / s;
                    int32_t qi = 0;
                    if (val == val) {
                        const float cl = (val > 127.0f) ? 127.0f : ((val < -128.0f) ? -128.0f : val);
                        const float av = (cl >= 0.0f) ? cl : -cl;
                        int32_t kv = static_cast<int32_t>(av);
                        const float fv = av - static_cast<float>(kv);
                        if (fv > 0.5f || (fv == 0.5f && (kv & 1) != 0)) ++kv;
                        qi = (cl >= 0.0f) ? kv : -kv;
                    }
                    dstH[base + c] = static_cast<half>(static_cast<float>(qi));
                }
            }
        }
    }
}

template <bool TwoLane, bool Pow256 = false>
__aicore__ __attribute__((always_inline)) inline void RegBRawStage3Hybrid(
    __ubuf__ float* aux,
    __ubuf__ float* work,
    __ubuf__ float* red,
    __ubuf__ float* outSc,
    __ubuf__ float* scratch3,
    __gm__ float* scDst0,
    __gm__ float* scDst1,
    uint32_t rows, uint32_t scVecFloats, uint32_t stride,
    bool alignedSc, event_t scEvt, event_t vsEvt,
    __ubuf__ float* deadLane = nullptr)
{
    const uint32_t vN = TwoLane ? (scVecFloats << 1) : scVecFloats;
    __ubuf__ float* const v0 = scratch3;
    __ubuf__ float* const v1 = v0 + vN;
    __ubuf__ float* const v2 = v1 + vN;
    __ubuf__ float* const v3 = v2 + vN;
    __ubuf__ float* const c1 = v3 + vN;
    __ubuf__ uint32_t* const mask32 = reinterpret_cast<__ubuf__ uint32_t*>(c1 + vN);
    const uint64_t vMask = (1ULL << vN) - 1ULL;
    const uint64_t u16Mask = (vN == 32U) ? ~0ULL : ((1ULL << (vN << 1)) - 1ULL);

    constexpr float kInv127 = 1.0f / 127.0f;
    constexpr float kTwoInv127 = 2.0f / 127.0f;
    set_mask_norm();
    set_vector_mask(0ULL, vMask);
    vmuls(outSc, red, static_cast<float>(kInv127), 1, 1, 1, 8, 8);
    vmuls(v0, red, 0.5f, 1, 1, 1, 8, 8);
    vector_dup(c1, 2.0f, 1, 1, 1, 8, 0);
    vector_dup(mask32, static_cast<uint32_t>(0xffffff00U), 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vaxpy(v0, outSc, -64.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(v0, outSc, 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(outSc, v0, static_cast<float>(kTwoInv127), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, scEvt);
    wait_flag(PIPE_V, PIPE_MTE3, scEvt);
    if constexpr (Pow256 && TwoLane) {
        uint16_t scBlks = static_cast<uint16_t>(rows >> 3);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(scDst0), reinterpret_cast<__ubuf__ void*>(outSc), 0, 1, scBlks, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(scDst1), reinterpret_cast<__ubuf__ void*>(outSc + scVecFloats), 0, 1, scBlks, 0, 0);
    } else {
        RegBRawStoreSc<Pow256>(scDst0, outSc, rows, alignedSc);
        if constexpr (TwoLane) {
            RegBRawStoreSc<Pow256>(scDst1, outSc + scVecFloats, rows, alignedSc);
        }
    }

    constexpr float kMinSafeScale = 2.3509887e-38f;
    vmaxs(v0, outSc, static_cast<float>(kMinSafeScale), 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, u16Mask);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(v1),
         reinterpret_cast<__ubuf__ uint16_t*>(outSc),
         reinterpret_cast<__ubuf__ uint16_t*>(mask32), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, vMask);
    pipe_barrier(PIPE_V);
    vdiv(v3, c1, v0, 1, 1, 1, 1, 8, 8, 8);
    vsub(v2, outSc, v1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(v1, v1, -0.5f, 1, 1, 1, 8, 8);
    vmuls(v2, v2, -0.5f, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, vsEvt);
    wait_flag(PIPE_V, PIPE_S, vsEvt);

    const uint32_t rs = rows * stride;
    const uint32_t qN = TwoLane ? (rs << 1) : rs;
    bool allFast = true;
    for (uint32_t i = 0U; i < rows; ++i) {
        if (!IsFastQuantVal(outSc[i])) { allFast = false; break; }
        if constexpr (TwoLane) {
            if (!IsFastQuantVal(outSc[scVecFloats + i])) { allFast = false; break; }
        }
    }
    if (__builtin_expect(!allFast, 0)) {
        __ubuf__ half* const dstH = TwoLane ? reinterpret_cast<__ubuf__ half*>(aux)
                                            : reinterpret_cast<__ubuf__ half*>(work);
        RegBRawFallbackQuantStage3(dstH, work, outSc, rows, stride, TwoLane ? scVecFloats : 0U);
        set_flag(PIPE_S, PIPE_V, vsEvt);
        wait_flag(PIPE_S, PIPE_V, vsEvt);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(qN));
        return;
    }
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(stride));
    if constexpr (TwoLane && !Pow256) {
        RegBRawStage3PreloadPass<true, false, false>(deadLane, aux + rs, work, work + rs, v3, rows, scVecFloats, stride);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, static_cast<uint64_t>(rs));
        vconv_f322f32r(aux, deadLane, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f32r(deadLane, aux + rs, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, static_cast<uint64_t>(stride));
#pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < 3U; ++p) {
            __ubuf__ float* const d0 = (p < 2U) ? work : aux;
            __ubuf__ float* const d1 = (p < 2U) ? (work + rs) : deadLane;
            __ubuf__ float* const s0 = (p < 2U) ? aux : work;
            __ubuf__ float* const s1 = (p < 2U) ? deadLane : (work + rs);
            const __ubuf__ float* const pCoef = (p == 0U) ? v1 : ((p == 1U) ? v2 : v3);
            RegBRawStage3PreloadPass<true, true, false>(d0, d1, s0, s1, pCoef, rows, scVecFloats, stride);
            pipe_barrier(PIPE_V);
        }
        __ubuf__ half* const exactHalf = reinterpret_cast<__ubuf__ half*>(work);
        set_vector_mask(0ULL, static_cast<uint64_t>(rs));
        vconv_f322f16o(exactHalf, aux, 1, 1, 1, 4, 8);
        vconv_f322f16o(exactHalf + rs, deadLane, 1, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, static_cast<uint64_t>(qN));
        vmuls(reinterpret_cast<__ubuf__ half*>(aux), exactHalf, static_cast<half>(0.5f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        (void)deadLane;
        RegBRawStage3PreloadPass<TwoLane, false, Pow256>(aux, aux + rs, work, work + rs, v3, rows, scVecFloats, stride);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, static_cast<uint64_t>(qN));
        vconv_f322f32r(aux, aux, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, static_cast<uint64_t>(stride));
#pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < 3U; ++p) {
            __ubuf__ float* const pDst = (p < 2U) ? work : aux;
            __ubuf__ float* const pSrc = (p < 2U) ? aux : work;
            const __ubuf__ float* const pCoef = (p == 0U) ? v1 : ((p == 1U) ? v2 : v3);
            RegBRawStage3PreloadPass<TwoLane, true, Pow256>(pDst, pDst + rs, pSrc, pSrc + rs, pCoef, rows, scVecFloats, stride);
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(0ULL, static_cast<uint64_t>(qN));
        __ubuf__ half* const exactHalf = reinterpret_cast<__ubuf__ half*>(work);
        vconv_f322f16o(exactHalf, aux, 1, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        if constexpr (TwoLane) {
            vmuls(reinterpret_cast<__ubuf__ half*>(aux), exactHalf, static_cast<half>(0.5f), 1, 1, 1, 8, 8);
        } else {
            vmuls(exactHalf, exactHalf, static_cast<half>(0.5f), 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
}

 template <typename T>
 __aicore__ inline bool RunRaw2LanePow256(
 GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
 GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
 GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
 GM_ADDR tiling)
 {
 if constexpr (!std::is_same<T, half>::value) {
 (void)x1a; (void)x1b; (void)x1c; (void)x1d; (void)x1e; (void)x2;
 (void)gamma; (void)smooth1; (void)smooth2; (void)y1; (void)y2;
 (void)x; (void)y; (void)scale1; (void)scale2; (void)tiling;
 return false;
 } else {
 static_assert(sizeof(MultiAddRmsNormDynamicQuantTilingData) == 32U, "1x32B tiling");
 const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
 const uint64_t totalRows = static_cast<uint64_t>(tdGm->rows);
 const uint32_t hidden = tdGm->hidden;
 const uint64_t rowsPerCore = static_cast<uint64_t>(tdGm->rowsPerCore);
 const uint32_t mask = (tdGm->meta >> 8U) & 0xFU;
 set_atomic_none();
 const uint32_t bid = static_cast<uint32_t>(get_block_idx());
 uint64_t regInAlignOr =
 reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2) |
 reinterpret_cast<uint64_t>(gamma) | reinterpret_cast<uint64_t>(smooth1) |
 reinterpret_cast<uint64_t>(smooth2) | reinterpret_cast<uint64_t>(y1) |
 reinterpret_cast<uint64_t>(y2) | reinterpret_cast<uint64_t>(x) |
 reinterpret_cast<uint64_t>(y) | reinterpret_cast<uint64_t>(scale1) |
 reinterpret_cast<uint64_t>(scale2);
 regInAlignOr |= ((mask & 1U) != 0U) ? reinterpret_cast<uint64_t>(x1b) : 0ULL;
 regInAlignOr |= ((mask & 2U) != 0U) ? reinterpret_cast<uint64_t>(x1c) : 0ULL;
 regInAlignOr |= ((mask & 4U) != 0U) ? reinterpret_cast<uint64_t>(x1d) : 0ULL;
 regInAlignOr |= ((mask & 8U) != 0U) ? reinterpret_cast<uint64_t>(x1e) : 0ULL;
 if (__builtin_expect(((regInAlignOr & 31ULL) != 0ULL) ||
 (rowsPerCore != 8ULL) || ((totalRows & 7ULL) != 0ULL), 0)) {
 return false;
 }
 const uint64_t begin = static_cast<uint64_t>(bid) << 3;
 if (__builtin_expect(begin >= totalRows, 0)) { return true; }
 const uint32_t inputCount = 2U + (mask & 1U) + ((mask >> 1) & 1U) + ((mask >> 2) & 1U) + ((mask >> 3) & 1U);
 constexpr uint32_t rows = 8U;
 const uint32_t rs = rows * hidden;
 const uint32_t qs = rs << 1;
 __ubuf__ uint8_t* const ub = reinterpret_cast<__ubuf__ uint8_t*>(0);
 __ubuf__ T* const inputs = reinterpret_cast<__ubuf__ T*>(ub);
 const uint64_t baseOffset = begin * hidden;
 const uint32_t ioBytes = ((inputCount > 3U) ? inputCount : 3U) * (rs << 1);
 const uint32_t offWeights = ioBytes;
 __ubuf__ T* const rWeights = reinterpret_cast<__ubuf__ T*>(ub + offWeights);
 const uint16_t inBlks = static_cast<uint16_t>(rs >> 4), hBlks = static_cast<uint16_t>(inBlks >> 1);
 const uint32_t hRs = rs >> 1;
 copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(inputs),
 reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(x1a) + baseOffset), 0, 1, hBlks, 0, 0);
 set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
 copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(inputs + hRs),
 reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(x1a) + baseOffset + hRs), 0, 1, hBlks, 0, 0);
 set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
 copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(inputs + rs),
 reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(x2) + baseOffset), 0, 1, inBlks, 0, 0);
 set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
 uint32_t slot = 2U;
#pragma clang loop unroll(disable)
 for (uint32_t bit = 0U; bit < 4U; ++bit) {
 if (((mask >> bit) & 1U) != 0U) {
 GM_ADDR srcAddr = (bit == 0U) ? x1b : ((bit == 1U) ? x1c : ((bit == 2U) ? x1d : x1e));
 copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(inputs + slot * rs),
 reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ T*>(srcAddr) + baseOffset), 0, 1, inBlks, 0, 0);
 if (slot == 2U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
 ++slot;
 }
 }
 if (inputCount >= 4U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
 uint16_t wBlks = static_cast<uint16_t>(hidden >> 4);
#pragma clang loop unroll(disable)
 for (uint32_t w = 0U; w < 3U; ++w) {
 GM_ADDR wAddr = (w == 0U) ? gamma : ((w == 1U) ? smooth1 : smooth2);
 copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(rWeights + w * hidden),
 reinterpret_cast<__gm__ void*>(wAddr), 0, 1, wBlks, 0, 0);
 }
 set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
 const float epsilon = tdGm->epsilon;
 SharedFloatBits ih;
 ih.u = 0x3b800000U - ((hidden >> 9) << 23);
 const float invHidden = ih.f;
 constexpr uint32_t kBankPad = 256U;
 const uint32_t offFp32W = offWeights + (3U * hidden << 1);
 const uint32_t offSum = offFp32W + (3U * hidden << 2) + kBankPad;
 const uint32_t offWork = offSum + (rs << 2) + kBankPad;
 const uint32_t offAux = offWork + (qs << 2) + kBankPad;
 const uint32_t offOutSc = offAux + (qs << 2);
 const uint32_t offPart = offOutSc + (rows << 3);
 const uint32_t offRed = offPart + (rows << 6);
 __ubuf__ T* const outX = inputs;
 __ubuf__ T* const outY = reinterpret_cast<__ubuf__ T*>(ub + (rs << 1));
 __ubuf__ int8_t* const outQ = reinterpret_cast<__ubuf__ int8_t*>(ub + (rs << 2));
 __ubuf__ float* const fp32W = reinterpret_cast<__ubuf__ float*>(ub + offFp32W);
 __ubuf__ float* const sum = reinterpret_cast<__ubuf__ float*>(ub + offSum);
 __ubuf__ float* const work = reinterpret_cast<__ubuf__ float*>(ub + offWork);
 __ubuf__ float* const aux = reinterpret_cast<__ubuf__ float*>(ub + offAux);
 __ubuf__ float* const outSc = reinterpret_cast<__ubuf__ float*>(ub + offOutSc);
 __ubuf__ float* const red = reinterpret_cast<__ubuf__ float*>(ub + offRed);
 set_mask_count();
 set_vector_mask(0ULL, static_cast<uint64_t>(hRs));
 wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
 RegBRawVconvInToF32<T>(sum, inputs, 1);
 wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
 RegBRawVconvInToF32<T>(sum + hRs, inputs + hRs, 1);
 set_vector_mask(0ULL, static_cast<uint64_t>(rs));
 wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
 RegBRawVconvInToF32<T>(work, inputs + rs, 1);
 pipe_barrier(PIPE_V);
 vadd(aux, sum, work, 1, 1, 1, 1, 8, 8, 8);
 __ubuf__ float* sCur = aux;
#pragma clang loop unroll(disable)
 for (uint32_t i = 2U; i < inputCount; ++i) {
 if (i == 2U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); }
 else if (i == 3U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
 __ubuf__ float* const tmp = ((i & 1U) == 0U) ? (work + rs) : work;
 __ubuf__ float* const sNxt = (sCur == sum) ? aux : sum;
 RegBRawVconvInToF32<T>(tmp, inputs + i * rs, 1);
 pipe_barrier(PIPE_V);
 vadd(sNxt, sCur, tmp, 1, 1, 1, 1, 8, 8, 8);
 sCur = sNxt;
 }
 pipe_barrier(PIPE_V);
 __ubuf__ float* const sAlt = (sCur == sum) ? aux : sum;
 RegBRawVconvF32ToOutRint<T>(outX, sCur, 1);
 set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
 vmul(work, sCur, sCur, 1, 1, 1, 1, 8, 8, 8);
 wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
 RegBRawStoreT<T>(reinterpret_cast<__gm__ T*>(x) + baseOffset, outX, 8U, hidden, true);
 pipe_barrier(PIPE_V);
 uint8_t sRep = static_cast<uint8_t>(hidden >> 3);
 set_mask_norm(); set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
#pragma clang loop unroll(disable)
 for (uint32_t hs = hidden >> 1; hs >= 64U; hs >>= 1) {
 const uint32_t cnt = hs >> 6;
#pragma clang loop unroll(disable)
 for (uint32_t c = 0U; c < cnt; ++c) {
 const uint32_t off = c << 6;
 vadd(work + off, work + off, work + hs + off, 8, 1, 1, 1, sRep, sRep, sRep);
 }
 pipe_barrier(PIPE_V);
 }
 vcadd(red, work, 8, 1, 1, sRep, 0); pipe_barrier(PIPE_V);
 wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
 set_mask_count(); set_vector_mask(0ULL, static_cast<uint64_t>(3U * hidden));
 RegBRawVconvInToF32<T>(fp32W, rWeights, 1);
 RawPipeVDekkerRstd<true, false>(work + 128, work, work + 32, red, invHidden, 0.0f, epsilon);
 const uint32_t repU = hidden >> 6;
#pragma clang loop unroll(disable)
 for (uint32_t h = 0U; h < repU; ++h) {
 const uint32_t hOff = h << 6;
 vmul(sAlt + hOff, sCur + hOff, work + 128, 8, 1, 1, 0, sRep, sRep, 1);
 }
 pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
 for (uint32_t h = 0U; h < repU; ++h) {
 const uint32_t hOff = h << 6;
 vmul(sCur + hOff, sAlt + hOff, fp32W + hOff, 8, 1, 1, 1, sRep, sRep, 0);
 }
 pipe_barrier(PIPE_V); set_mask_count();
 set_vector_mask(0ULL, static_cast<uint64_t>(rs));
 RegBRawVconvF32ToOutRint<T>(outY, sCur, 1);
 set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
 wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
 RegBRawStoreT<T>(reinterpret_cast<__gm__ T*>(y) + baseOffset, outY, 8U, hidden, true);
 __ubuf__ float* const sm1W = fp32W + hidden;
 __ubuf__ float* const sm2W = fp32W + (hidden << 1);
 set_vector_mask(0ULL, static_cast<uint64_t>(hidden));
#pragma clang loop unroll(disable)
 for (uint32_t r = 0U; r < rows; ++r) {
 const uint32_t off = r * hidden;
 vmul(work + off, sCur + off, sm1W, 1, 1, 1, 1, 8, 8, 8);
 vmul(work + rs + off, sCur + off, sm2W, 1, 1, 1, 1, 8, 8, 8);
 }
 pipe_barrier(PIPE_V);
 set_vector_mask(0ULL, static_cast<uint64_t>(qs));
 vabs(aux, work, 1, 1, 1, 8, 8);
 pipe_barrier(PIPE_V);
 RegBRawBatchedReduceMax<true, true, false>(red, aux, red, rows, hidden, hidden, rows);
 pipe_barrier(PIPE_V);
 RegBRawStage3Hybrid<true, true>(
 aux, work, red, outSc, reinterpret_cast<__ubuf__ float*>(ub + offWeights),
 reinterpret_cast<__gm__ float*>(scale1) + begin,
 reinterpret_cast<__gm__ float*>(scale2) + begin,
 rows, rows, hidden, true, EVENT_ID2, EVENT_ID1, sum);
 __ubuf__ half* const exactHalf = reinterpret_cast<__ubuf__ half*>(aux);
 __ubuf__ int8_t* const outQ0 = outQ;
 __ubuf__ int8_t* const outQ1 = outQ + rs;
 vconv_f162s8(outQ0, exactHalf, 1, 1, 1, 4, 8);
 set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
 wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
 uint16_t qBlks = static_cast<uint16_t>(rs >> 5);
 copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int8_t*>(y1) + baseOffset),
 reinterpret_cast<__ubuf__ void*>(outQ0), 0, 1, qBlks, 0, 0);
 copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int8_t*>(y2) + baseOffset),
 reinterpret_cast<__ubuf__ void*>(outQ1), 0, 1, qBlks, 0, 0);
 pipe_barrier(PIPE_ALL);
 return true;
 }
 }

__aicore__ __attribute__((always_inline)) inline half RegBRawRneH(float v){
 int32_t qi=0;
 if(v==v){
  float cl=v>127.f?127.f:(v<-128.f?-128.f:v),av=cl>=0.f?cl:-cl;
  int32_t kv=(int32_t)av;float fv=av-(float)kv;
  if(fv>0.5f||(fv==0.5f&&(kv&1)))++kv;
  qi=cl>=0.f?kv:-kv;
 }
 return (half)(float)qi;
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RegBRawPack1LaneRepair(
 uint64_t pA,uint64_t fwA,uint64_t sA,uint64_t wA,uint64_t scA,uint64_t d0,uint64_t d1){
 const uint32_t R=d0&0xFFFFU,S=(d0>>16)&0xFFFFU,H=(d0>>32)&0xFFFFU,wL=(d0>>48)&0xFFU;
 auto pH=(__ubuf__ half*)pA;auto scP=(__ubuf__ float*)scA;
 if((d0>>56)&1ULL){
  auto wP=(__ubuf__ float*)fwA;
  for(uint32_t r=0;r<R;++r){
   float s=scP[r];uint32_t sb=r*S,db=r*H;
   for(uint32_t c=0;c<H;++c)pH[db+c]=s==0.f?(half)0.f:RegBRawRneH(wP[sb+c]/s);
  }
  return;
 }
 const uint32_t wC=d1&0xFFFFU,l1O=(d1>>16)&0xFFFFU,rs=R*S,pN=l1O?32U:1U;
 auto fP=(__ubuf__ uint64_t*)fwA;auto sP=(__ubuf__ float*)sA;auto l1=fP+l1O;
 for(uint32_t p=0;p<pN;++p){
  if(l1O&&!l1[p])continue;
  for(uint32_t c=p;c<wC;c+=pN){
   uint64_t w=fP[c];
   while(w){
    uint32_t b=63U-(uint32_t)CountLeadingZero(w);w^=1ULL<<b;
    uint32_t pos=(c<<5)+(b>>1);if(pos>=rs)continue;
    uint32_t r=0,col=pos;while(col>=S){col-=S;++r;}
    if(col>=H)continue;
    float sm;
    if constexpr(std::is_same<T,bfloat16_t>::value){SharedFloatBits wb;wb.u=(uint32_t)((__ubuf__ uint16_t*)wA)[wL*S+col]<<16;sm=wb.f;}
    else{sm=(float)((__ubuf__ T*)wA)[wL*S+col];}
    float q=sP[r*S+col]*sm,s=scP[r],iv=1.f/s,r2=q*(2.f*iv),a2=r2>=0.f?r2:-r2;
    int32_t k2=(int32_t)a2;float f2=a2-(float)k2;if(f2>0.5f||(f2==0.5f&&(k2&1)))++k2;
    float hf=(float)(r2>=0.f?k2:-k2);SharedFloatBits sh;sh.f=s;sh.u&=0xffffff00U;
    pH[r*H+col]=RegBRawRneH(0.5f*hf+((q-(0.5f*sh.f)*hf)-(0.5f*(s-sh.f))*hf)*iv);
   }
  }
 }
}

template <typename T, bool UsePack = false>
__aicore__ inline void RunRaw1Lane(
 GM_ADDR x1a,GM_ADDR x1b,GM_ADDR x1c,GM_ADDR x1d,GM_ADDR x1e,GM_ADDR x2,
 GM_ADDR gamma,GM_ADDR smooth1,GM_ADDR smooth2,
 GM_ADDR y1,GM_ADDR y2,GM_ADDR x,GM_ADDR y,GM_ADDR scale1,GM_ADDR scale2,GM_ADDR tiling){
 static_assert(sizeof(MultiAddRmsNormDynamicQuantTilingData)==32U,"1x32B tiling");
 constexpr uint32_t kUbTilingOff=196544U;
 set_atomic_none();
 uint32_t bid=get_block_idx(),bnum=get_block_num();
 const auto* tdGm=reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
 uint64_t totalRows=static_cast<uint64_t>(tdGm->rows);
 uint32_t hidden=tdGm->hidden;
 uint64_t rowsPerCore=static_cast<uint64_t>(tdGm->rowsPerCore);
 uint32_t mask=(tdGm->meta>>8U)&0xFU;
 float epsilon=tdGm->epsilon;
 float invHidden=tdGm->invHidden;
 float hiddenFloat=tdGm->hiddenFloat;
 uint64_t begin,end;
 if(rowsPerCore&&!(rowsPerCore&7ULL)&&totalRows<=(uint64_t)bnum*rowsPerCore){
  begin=(uint64_t)bid*rowsPerCore;if(begin>totalRows)begin=totalRows;
  end=begin+rowsPerCore;if(end>totalRows)end=totalRows;
 }else if(totalRows<=0xFFFFULL&&bnum<=0xFFFFU){
  uint32_t r32=totalRows;begin=(r32*bid)/bnum;end=(r32*(bid+1U))/bnum;
 }else{begin=(totalRows*bid)/bnum;end=(totalRows*(bid+1U))/bnum;}
 if(begin>=end)return;
 uint32_t rows=end-begin;
 __gm__ T *in2=nullptr,*in3=nullptr,*in4=nullptr,*in5=nullptr;
 uint64_t addrMaskT=0;
 if constexpr(!UsePack){addrMaskT=(uint64_t)x1a|(uint64_t)x2|(uint64_t)gamma|(uint64_t)smooth1|(uint64_t)smooth2|(uint64_t)x|(uint64_t)y;}
 uint32_t inputCount=2U;
 if(mask&1U){in2=(__gm__ T*)x1b;++inputCount;if constexpr(!UsePack)addrMaskT|=(uint64_t)x1b;}
 if(mask&2U){auto p=(__gm__ T*)x1c;if(inputCount==2U)in2=p;else in3=p;++inputCount;if constexpr(!UsePack)addrMaskT|=(uint64_t)x1c;}
 if(mask&4U){auto p=(__gm__ T*)x1d;if(inputCount==2U)in2=p;else if(inputCount==3U)in3=p;else in4=p;++inputCount;if constexpr(!UsePack)addrMaskT|=(uint64_t)x1d;}
 if(mask&8U){auto p=(__gm__ T*)x1e;if(inputCount==2U)in2=p;else if(inputCount==3U)in3=p;else if(inputCount==4U)in4=p;else in5=p;++inputCount;if constexpr(!UsePack)addrMaskT|=(uint64_t)x1e;}
 bool alignedGmT=UsePack?false:(!(hidden&15U)&&!(addrMaskT&31ULL));
 bool alignedGmQ=UsePack?false:(!(hidden&31U)&&!(((uint64_t)y1|(uint64_t)y2)&31ULL));
 bool alignedSc=!(rows&7U)&&!(begin&7ULL)&&!(((uint64_t)scale1|(uint64_t)scale2)&31ULL);
 if constexpr(UsePack)set_mov_pad_val(0);else if(!alignedGmT)set_mov_pad_val(0);
 uint32_t stride=(hidden+15U)&~15U,qStride=(hidden+31U)&~31U,rs=rows*stride,rsPad=(rs+63U)&~63U;
 uint32_t ioBytes=((rs<<1)>((rows<<1)*qStride))?(rs<<1):((rows<<1)*qStride),vecRows=(rows+7U)&~7U;
 constexpr uint32_t kBankPad=256U;
 uint32_t offWeights=ioBytes,offSum=offWeights+(3U*stride<<1)+64U,offWork=offSum+(rs<<2)+kBankPad;
 uint32_t offAux=offWork+(rsPad<<2)+kBankPad,offOutSc=offAux+(rsPad<<2),offRed=offOutSc+(vecRows<<3),offPartScratch=offRed+(vecRows<<2);
 auto ub=(__ubuf__ uint8_t*)0;auto ioBufT=(__ubuf__ T*)ub;auto ioBufQ=(__ubuf__ int8_t*)ub;
 auto rWeights=(__ubuf__ T*)(ub+offWeights);auto sum=(__ubuf__ float*)(ub+offSum);
 auto work=(__ubuf__ float*)(ub+offWork);auto aux=(__ubuf__ float*)(ub+offAux);
 auto inSlot0=(__ubuf__ T*)(ub+offAux),inSlot1=(__ubuf__ T*)(ub+offAux+(rs<<1));
 auto outSc=(__ubuf__ float*)(ub+offOutSc),red=(__ubuf__ float*)(ub+offRed),part=(__ubuf__ float*)(ub+offPartScratch);
 uint64_t baseOffset=begin*hidden;uint8_t rightPad=(16U-(hidden&15U))&15U;
 uint32_t r0=rows>>1,r1=rows-r0;
 if(r0){RegBRawLoadT<T>(inSlot0,(__gm__ T*)x1a+baseOffset,r0,hidden,rightPad,alignedGmT);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);}
 RegBRawLoadT<T>(inSlot0+r0*stride,(__gm__ T*)x1a+baseOffset+(uint64_t)r0*hidden,r1,hidden,rightPad,alignedGmT);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
 RegBRawLoadT<T>(inSlot1,(__gm__ T*)x2+baseOffset,rows,hidden,rightPad,alignedGmT);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
 if(inputCount>=3U){RegBRawLoadT<T>(ioBufT,in2+baseOffset,rows,hidden,rightPad,alignedGmT);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);}
 if(inputCount<=3U){
#pragma clang loop unroll(disable)
  for(uint32_t w=0;w<3U;++w)RegBRawLoadT<T>(rWeights+w*stride,(__gm__ T*)(w==0U?gamma:(w==1U?smooth1:smooth2)),1U,hidden,rightPad,alignedGmT);
  set_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);
 }
 set_mask_count();
 if(r0){wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);set_vector_mask(0ULL,r0*stride);RegBRawVconvInToF32<T>(sum,inSlot0,1);}
 wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);set_vector_mask(0ULL,r1*stride);RegBRawVconvInToF32<T>(sum+r0*stride,inSlot0+r0*stride,1);
 if(inputCount>=4U){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);RegBRawLoadT<T>(inSlot0,in3+baseOffset,rows,hidden,rightPad,alignedGmT);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);}
 set_vector_mask(0ULL,rs);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);RegBRawVconvInToF32<T>(work,inSlot1,1);
 if(inputCount>=5U){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);RegBRawLoadT<T>(inSlot1,in4+baseOffset,rows,hidden,rightPad,alignedGmT);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);}
 pipe_barrier(PIPE_V);vadd(sum,sum,work,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
 if(inputCount>=3U){
  wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);RegBRawVconvInToF32<T>(work,ioBufT,1);
  if(inputCount>=6U){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);RegBRawLoadT<T>(ioBufT,in5+baseOffset,rows,hidden,rightPad,alignedGmT);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);}
  if(inputCount>=4U){
#pragma clang loop unroll(disable)
   for(uint32_t w=0;w<3U;++w)RegBRawLoadT<T>(rWeights+w*stride,(__gm__ T*)(w==0U?gamma:(w==1U?smooth1:smooth2)),1U,hidden,rightPad,alignedGmT);
   set_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);
  }
  pipe_barrier(PIPE_V);vadd(sum,sum,work,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
 }
 if(inputCount>=4U){wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);RegBRawVconvInToF32<T>(work,inSlot0,1);pipe_barrier(PIPE_V);vadd(sum,sum,work,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
 if(inputCount>=5U){wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);RegBRawVconvInToF32<T>(work,inSlot1,1);pipe_barrier(PIPE_V);vadd(sum,sum,work,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
 if(inputCount>=6U){wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);RegBRawVconvInToF32<T>(work,ioBufT,1);pipe_barrier(PIPE_V);vadd(sum,sum,work,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
 __ubuf__ uint16_t* maskBuf=nullptr;uint32_t maskBytes=0;bool vecPackMask=false;
 if constexpr(UsePack){
  uint32_t offMask=(offPartScratch+(rows<<6)+31U)&~31U;maskBytes=((rs>>3)+31U)&~31U;
  maskBuf=(__ubuf__ uint16_t*)(ub+offMask);
  vecPackMask=!(stride&255U)&&rows<=255U&&offMask+maskBytes+256U<=kUbTilingOff;
  if(vecPackMask){set_vector_mask(0ULL,maskBytes>>1);vector_dup(maskBuf,(uint16_t)0xFFFFU,1,1,1,8,0);set_vector_mask(0ULL,rs);}
 }
 vmul(work,sum,sum,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
 bool includeSub16=false,vecPreFolded4=false;
 if constexpr(UsePack&&std::is_same<T,half>::value){
  uint8_t sR=stride>>3,r8=rows;uint32_t bP=stride>=1024U?1024U:(stride>=512U?512U:256U),tl=stride-bP;
  set_mask_norm();
  if(tl){set_vector_mask(0ULL,(1ULL<<tl)-1ULL);vadd(work,work,work+bP,r8,1,1,1,sR,sR,sR);pipe_barrier(PIPE_V);}
  set_vector_mask(~0ULL,~0ULL);
#pragma clang loop unroll(disable)
  for(uint32_t hs=bP>>1;hs>=64U;hs>>=1){
   uint32_t cnt=hs>>6,cm=cnt-1U;
#pragma clang loop unroll(disable)
   for(uint32_t c=0;c<cnt;++c)vadd(work+(c<<6),work+(c<<6),work+hs+(((c+1U)&cm)<<6),r8,1,1,1,sR,sR,sR);
   pipe_barrier(PIPE_V);
  }
  vcadd(red,work,r8,1,1,sR,0);pipe_barrier(PIPE_V);
 }else{
  includeSub16=RegBRawBatchedCascadeParts<UsePack>(part,work,aux,rows,stride,hidden);
  vecPreFolded4=includeSub16&&(hidden&15U)>=4U&&(stride>>3)<=255U&&rows<=255U;
  if(vecPreFolded4){set_mask_norm();set_vector_mask(0ULL,0xFULL);vadd(part,part,work+(hidden&~15U),(uint8_t)rows,1,1,1,2,2,(uint8_t)(stride>>3));pipe_barrier(PIPE_V);}
  set_flag(PIPE_V,PIPE_S,EVENT_ID0);
 }
 if constexpr(UsePack){
  if(vecPackMask){
   uint32_t tailIdx=hidden>>4;uint16_t tailMask=(1U<<(hidden&15U))-1U;
   set_mask_norm();set_vector_mask(0ULL,1ULL<<(tailIdx&15U));
   vector_dup(maskBuf+(tailIdx&~15U),tailMask,(uint8_t)rows,1,1,(uint8_t)(stride>>8),0);
   set_mask_count();set_vector_mask(0ULL,rs);RegBRawVconvF32ToOutRint<T>((__ubuf__ T*)aux,sum,1);pipe_barrier(PIPE_V);
  }else{
   set_mask_count();set_vector_mask(0ULL,rs);RegBRawVconvF32ToOutRint<T>((__ubuf__ T*)aux,sum,1);pipe_barrier(PIPE_V);
   RegBRawBuildPackMask(maskBuf,maskBytes,rows,stride,hidden);wait_flag(PIPE_S,PIPE_V,EVENT_ID0);
  }
  RegBRawPackU16Count(ioBufT,aux,maskBuf);pipe_barrier(PIPE_V);
 }else{set_mask_count();set_vector_mask(0ULL,rs);RegBRawVconvF32ToOutRint<T>(ioBufT,sum,1);}
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);
 set_vector_mask(0ULL,stride);RegBRawVconvInToF32<T>(aux,rWeights,1);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
 if constexpr(UsePack){copy_ubuf_to_gm_align_b16((__gm__ void*)((__gm__ T*)x+baseOffset),(__ubuf__ void*)ioBufT,0,(uint16_t)1U,(uint32_t)((rows*hidden)<<1),(uint8_t)0,(uint8_t)0,0U,0U);}
 else{RegBRawStoreT<T>((__gm__ T*)x+baseOffset,ioBufT,rows,hidden,alignedGmT);}
 set_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);
 if constexpr(UsePack&&std::is_same<T,half>::value){
  uint8_t sR=stride>>3,r8=rows;auto brc=work+(vecRows<<4);
  RawPipeVDekkerRstd<false,true>(brc,work,outSc,red,invHidden,hiddenFloat,epsilon,rows,vecRows);
  uint32_t f64=stride>>6,r64=stride&63U;
#pragma clang loop unroll(disable)
  for(uint32_t h=0;h<f64;++h)vmul(sum+(h<<6),sum+(h<<6),brc,r8,1,1,0,sR,sR,1);
  if(r64){set_vector_mask(0ULL,(1ULL<<r64)-1ULL);vmul(sum+(f64<<6),sum+(f64<<6),brc,r8,1,1,0,sR,sR,1);}
  pipe_barrier(PIPE_V);set_mask_count();set_vector_mask(0ULL,stride);
#pragma clang loop unroll(disable)
  for(uint32_t r2=0;r2<rows;++r2)vmul(sum+r2*stride,sum+r2*stride,aux,1,1,1,1,8,8,8);
  pipe_barrier(PIPE_V);
 }else{
  wait_flag(PIPE_V,PIPE_S,EVENT_ID0);
  RegBRawStage2Hybrid<UsePack>(sum,part,work,aux,outSc,rows,stride,hidden,hiddenFloat,invHidden,epsilon,includeSub16,vecPreFolded4);
 }
 wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);set_vector_mask(0ULL,rs);
 if constexpr(UsePack){RegBRawVconvF32ToOutRint<T>((__ubuf__ T*)aux,sum,1);pipe_barrier(PIPE_V);RegBRawPackU16Count(ioBufT,aux,maskBuf);pipe_barrier(PIPE_V);}
 else{RegBRawVconvF32ToOutRint<T>(ioBufT,sum,1);}
 set_flag(PIPE_V,PIPE_MTE3,EVENT_ID1);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID1);
 if constexpr(UsePack){copy_ubuf_to_gm_align_b16((__gm__ void*)((__gm__ T*)y+baseOffset),(__ubuf__ void*)ioBufT,0,(uint16_t)1U,(uint32_t)((rows*hidden)<<1),(uint8_t)0,(uint8_t)0,0U,0U);}
 else{RegBRawStoreT<T>((__gm__ T*)y+baseOffset,ioBufT,rows,hidden,alignedGmT);}
 set_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);
#pragma clang loop unroll(disable)
 for(uint32_t lane=0;lane<2U;++lane){
  event_t lEvt=lane==0U?EVENT_ID0:EVENT_ID1,lQEvt=lane==0U?EVENT_ID2:EVENT_ID3;
  set_mask_count();set_vector_mask(0ULL,stride);RegBRawVconvInToF32<T>(aux,rWeights+(lane+1U)*stride,1);pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
  for(uint32_t r=0;r<rows;++r)vmul(work+r*stride,sum+r*stride,aux,1,1,1,1,8,8,8);
  pipe_barrier(PIPE_V);set_vector_mask(0ULL,rs);vabs(aux,work,1,1,1,8,8);pipe_barrier(PIPE_V);
  if constexpr(UsePack){
   uint8_t sR=stride>>3,r8=rows;uint32_t bP=stride>=1024U?1024U:(stride>=512U?512U:256U);
   set_mask_norm();
   if(hidden>bP){set_vector_mask(0ULL,(1ULL<<(hidden-bP))-1ULL);vmax(aux,aux,aux+bP,r8,1,1,1,sR,sR,sR);pipe_barrier(PIPE_V);}
   set_vector_mask(0ULL,~0ULL);
#pragma clang loop unroll(disable)
   for(uint32_t hs=bP>>1;hs>=64U;hs>>=1){
    uint32_t cnt=hs>>6,cm=cnt-1U;
#pragma clang loop unroll(disable)
    for(uint32_t c=0;c<cnt;++c)vmax(aux+(c<<6),aux+(c<<6),aux+hs+(((c+1U)&cm)<<6),r8,1,1,1,sR,sR,sR);
    pipe_barrier(PIPE_V);
   }
   vcmax(red,aux,r8,1,1,sR,Order_t::ONLY_VALUE);
  }else{RegBRawBatchedReduceMax(red,aux,part,rows,stride,hidden);}
  pipe_barrier(PIPE_V);
  auto outScBase=outSc+lane*vecRows;
  auto scDst=(lane==0U?(__gm__ float*)scale1:(__gm__ float*)scale2)+begin;
  auto outQ=ioBufQ+lane*rows*qStride;
  if constexpr(UsePack){
   set_mask_norm();set_vector_mask(0ULL,(1ULL<<vecRows)-1ULL);
   vmuls(outScBase,red,(float)(1.f/127.f),1,1,1,8,8);vmuls(part,red,0.5f,1,1,1,8,8);pipe_barrier(PIPE_V);
   vaxpy(part,outScBase,-64.f,1,1,1,8,8);pipe_barrier(PIPE_V);
   vaxpy(part,outScBase,0.5f,1,1,1,8,8);pipe_barrier(PIPE_V);
   vaxpy(outScBase,part,(float)(2.f/127.f),1,1,1,8,8);pipe_barrier(PIPE_V);
   set_flag(PIPE_V,PIPE_MTE3,lEvt);set_flag(PIPE_V,PIPE_S,lEvt);
   wait_flag(PIPE_V,PIPE_MTE3,lEvt);RegBRawStoreSc<false>(scDst,outScBase,rows,alignedSc);wait_flag(PIPE_V,PIPE_S,lEvt);
   bool allF=true;set_mask_count();set_vector_mask(0ULL,stride);
#pragma clang loop unroll(disable)
   for(uint32_t r=0;r<rows;++r){float s=outScBase[r];if(__builtin_expect(IsFastQuantVal(s),1))vmuls(aux+r*stride,work+r*stride,(float)(1.f/s),1,1,1,8,8);else allF=false;}
   bool needRep=!allF;uint64_t fA=(uint64_t)work,d1=0;
   if(__builtin_expect(allF,1)){
    if(__builtin_expect(rsPad>rs,0)){set_vector_mask(0ULL,rsPad-rs);vector_dup(aux+rs,0.f,1,1,1,8,0);}
    pipe_barrier(PIPE_V);set_vector_mask(0ULL,rsPad);
    auto eH=(__ubuf__ half*)work;vconv_f322f16o(eH,aux,1,1,1,4,8);pipe_barrier(PIPE_V);
    vadds(aux,aux,383.5f,1,1,1,8,8);
    uint32_t ch=rsPad>>6,wC=ch<<1,pW=wC<=16U?16U:wC<=64U?64U:wC<=128U?128U:wC<=256U?256U:512U;
    auto fU8=(__ubuf__ uint8_t*)work+(rsPad<<1);auto fU16=(__ubuf__ uint16_t*)fU8;auto tU16=fU16+(pW<<2);
    if(wC<pW){uint32_t zS=(wC<<2)&~15U;set_vector_mask(0ULL,(pW<<2)-zS);vector_dup(fU16+zS,(uint16_t)0,1,1,1,8,0);}
    pipe_barrier(PIPE_V);set_mask_norm();set_vector_mask(~0ULL,~0ULL);
    vcmpvs_eq(fU8,(__ubuf__ half*)aux,(half)0.f,(uint8_t)ch,1,1,8,8);pipe_barrier(PIPE_V);
    auto l0U=tU16;uint32_t l1O=0;
    if(pW==16U){
     set_vector_mask(0ULL,0xFFFFFFFFULL);vor(tU16,fU16,fU16+32U,1,1,1,1,1,1,1);pipe_barrier(PIPE_V);
     set_vector_mask(0ULL,0xFFFFULL);vor(tU16,tU16,tU16+16U,1,1,1,1,1,1,1);
    }else{
     auto sr=fU16,ds=tU16;uint32_t cW=pW;
#pragma clang loop unroll(disable)
     while(cW>32U){cW>>=1;vor(ds,sr,sr+(cW<<2),(uint8_t)(cW>>5),1,1,1,8,8,8);pipe_barrier(PIPE_V);sr=ds;ds+=cW<<2;}
     l1O=(uint32_t)(sr-fU16)>>2;l0U=ds;
     set_vector_mask(0ULL,~0ULL);vor(ds,sr,sr+64U,1,1,1,1,4,4,4);pipe_barrier(PIPE_V);
     set_vector_mask(0ULL,0xFFFFFFFFULL);vor(ds,ds,ds+32U,1,1,1,1,4,4,4);pipe_barrier(PIPE_V);
     set_vector_mask(0ULL,0xFFFFULL);vor(ds,ds,ds+16U,1,1,1,1,4,4,4);
    }
    set_flag(PIPE_V,PIPE_S,lEvt);set_mask_count();set_vector_mask(0ULL,rs);
    RegBRawPackU16Count(aux,eH,maskBuf);wait_flag(PIPE_V,PIPE_S,lEvt);
    auto l0=(__ubuf__ uint64_t*)l0U;
    if(__builtin_expect((l0[0]|l0[1]|l0[2]|l0[3])!=0ULL,0)){needRep=true;fA=(uint64_t)fU8;d1=(uint64_t)wC|((uint64_t)l1O<<16);}
    else{pipe_barrier(PIPE_V);}
   }
   if(__builtin_expect(needRep,0)){
    set_flag(PIPE_V,PIPE_S,lEvt);wait_flag(PIPE_V,PIPE_S,lEvt);
    RegBRawPack1LaneRepair<T>((uint64_t)aux,fA,(uint64_t)sum,(uint64_t)rWeights,(uint64_t)outScBase,
     (uint64_t)rows|((uint64_t)stride<<16)|((uint64_t)hidden<<32)|((uint64_t)(lane+1U)<<48)|(allF?0ULL:(1ULL<<56)),d1);
    set_flag(PIPE_S,PIPE_V,lEvt);wait_flag(PIPE_S,PIPE_V,lEvt);
   }
   if(lane==0U)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);
   set_vector_mask(0ULL,rows*hidden);vconv_f162s8(outQ,(__ubuf__ half*)aux,1,1,1,4,8);
  }else{
   RegBRawStage3Hybrid<false>(aux,work,red,outScBase,part,scDst,nullptr,rows,vecRows,stride,alignedSc,lEvt,lEvt);
   if(lane==0U)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);
   auto exactHalf=(__ubuf__ half*)work;
   if(stride==qStride){vconv_f162s8(outQ,exactHalf,1,1,1,4,8);}
   else{set_vector_mask(0ULL,hidden);
#pragma clang loop unroll(disable)
    for(uint32_t r=0;r<rows;++r)vconv_f162s8(outQ+r*qStride,exactHalf+r*stride,1,1,1,4,8);
   }
  }
  set_flag(PIPE_V,PIPE_MTE3,lQEvt);if(lane==0U)pipe_barrier(PIPE_V);wait_flag(PIPE_V,PIPE_MTE3,lQEvt);
  auto qDst=(lane==0U?(__gm__ int8_t*)y1:(__gm__ int8_t*)y2)+baseOffset;
  if constexpr(UsePack){copy_ubuf_to_gm_align_b8((__gm__ void*)qDst,(__ubuf__ void*)outQ,0,(uint16_t)1U,(uint32_t)(rows*hidden),(uint8_t)0,(uint8_t)0,0U,0U);}
  else{RegBRawStoreQ(qDst,outQ,rows,hidden,alignedGmQ);}
 }
 pipe_barrier(PIPE_ALL);
}
#endif

namespace RawLarge {

#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)

constexpr uint64_t kFullMask = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kUbBytes = 196608U;
constexpr uint32_t kUbTilingOff = 196544U; // Top 64 B reserved for direct-UB tiling (0 GET_TILING_DATA, 0 S->MTE2)

__aicore__ __attribute__((always_inline)) inline __ubuf__ uint8_t* GetUbBase() { return reinterpret_cast<__ubuf__ uint8_t*>(0); }
__aicore__ __attribute__((always_inline)) inline uint64_t MinU64(uint64_t a, uint64_t b) { return a < b ? a : b; }
__aicore__ __attribute__((always_inline)) inline uint32_t AlignUp(uint32_t v, uint32_t a) { return (v + a - 1U) & ~(a - 1U); }

__aicore__ __attribute__((always_inline)) inline uint32_t AlignPhase1024(uint32_t v, uint32_t phase1024)
{
    const uint32_t cand = (v & ~1023U) + phase1024;
    return (cand >= v) ? cand : (cand + 1024U);
}

__aicore__ __attribute__((always_inline)) inline uint64_t LowMaskBits(uint32_t cnt) { return (cnt >= 64U) ? kFullMask : ((1ULL << cnt) - 1ULL); }
__aicore__ __attribute__((always_inline)) inline void SetMaskF32(uint32_t cnt) { set_vector_mask(0ULL, LowMaskBits(cnt)); }
__aicore__ __attribute__((always_inline)) inline void RestoreFullMask() { set_vector_mask(kFullMask, kFullMask); }

__aicore__ __attribute__((always_inline)) inline void SetMask16(uint32_t cnt)
{
    if (cnt >= 128U) set_vector_mask(kFullMask, kFullMask);
    else if (cnt > 64U) set_vector_mask((1ULL << (cnt - 64U)) - 1ULL, kFullMask);
    else set_vector_mask(0ULL, LowMaskBits(cnt));
}

static_assert(sizeof(MultiAddRmsNormDynamicQuantTilingData) == 32U, "1x32B tiling");

__aicore__ __attribute__((always_inline)) inline void RawRowRange(
    uint64_t totalRows, uint32_t bid, uint32_t bnum, uint64_t& begin, uint64_t& end)
{
    if (totalRows <= 0xFFFFULL && bnum <= 0xFFFFU) {
        const uint32_t r32 = static_cast<uint32_t>(totalRows);
        begin = static_cast<uint64_t>((r32 * bid) / bnum);
        end = static_cast<uint64_t>((r32 * (bid + 1U)) / bnum);
    } else {
        begin = (totalRows * static_cast<uint64_t>(bid)) / static_cast<uint64_t>(bnum);
        end = (totalRows * static_cast<uint64_t>(bid + 1U)) / static_cast<uint64_t>(bnum);
    }
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void VConvTToF32(__ubuf__ float* dst, __ubuf__ T* src, uint8_t rep)
{
    if constexpr (std::is_same<T, half>::value) vconv_f162f32(dst, src, rep, 1, 1, 8, 4);
    else vconv_bf162f32(dst, src, rep, 1, 1, 8, 4);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void VConvF32ToTRint(__ubuf__ T* dst, __ubuf__ float* src, uint8_t rep)
{
    if constexpr (std::is_same<T, half>::value) vconv_f322f16r(dst, src, rep, 1, 1, 4, 8);
    else vconv_f322bf16r(dst, src, rep, 1, 1, 4, 8);
}

__aicore__ __attribute__((always_inline)) inline void VDupU16Range(__ubuf__ uint16_t* dst, uint16_t val, uint32_t count)
{
    const uint32_t full = count >> 7;
    const uint32_t tail = count & 127U;
    if (full != 0U) vector_dup(dst, static_cast<uint16_t>(val), static_cast<uint8_t>(full), 1, 1, 8, 0);
    if (tail != 0U) {
        SetMask16(tail);
        vector_dup(dst + (full << 7), static_cast<uint16_t>(val), 1, 1, 1, 8, 0);
        RestoreFullMask();
    }
}

__aicore__ __attribute__((always_inline)) inline void RawPackU16(
    __ubuf__ void* dst, __ubuf__ void* src0, __ubuf__ uint16_t* maskBuf, uint32_t count)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(count));
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(dst), reinterpret_cast<__ubuf__ uint16_t*>(src0), maskBuf,
              static_cast<uint16_t>(1U), static_cast<uint8_t>(1U), static_cast<uint8_t>(0U),
              static_cast<uint16_t>(8U), static_cast<uint8_t>(8U));
    set_mask_norm();
    RestoreFullMask();
}

constexpr bool kUseHalfZero = true;

__aicore__ __attribute__((always_inline)) inline uint32_t RawSparseScratchBytes(uint32_t nPad)
{
    const uint32_t w = kUseHalfZero ? (nPad >> 5) : (nPad >> 6);
    if (w <= 16U) return 128U;
    if (w <= 64U) return 512U;
    if (w <= 128U) return 1024U;
    return AlignUp(w << 3, 32U);
}

__aicore__ __attribute__((always_inline)) inline float MediumMax4(__ubuf__ const float* p)
{
    float a = p[0U], b = p[1U], c = p[2U], d = p[3U];
    a = (a >= b) ? a : b;
    c = (c >= d) ? c : d;
    return (a >= c) ? a : c;
}

// 64-wide 3-BG out-of-place (6272..8192) + cyclic-shifted 1D max -> early vcmax@256 (returns true iff dst4 has 4 values).
__aicore__ __attribute__((always_inline)) inline bool RawReduceMax1D4(__ubuf__ float* dst4, __ubuf__ float* buf, uint32_t count)
{
    set_mask_norm();
    RestoreFullMask();
    if (__builtin_expect(count <= 64U, 0)) {
        if (count < 64U) SetMaskF32(count);
        vcmax(dst4, buf, 1, 1, 1, 8, Order_t::ONLY_VALUE);
        if (count < 64U) RestoreFullMask();
        return false;
    }
    const uint32_t tail = count & 63U;
    uint32_t n = count & ~63U;
    if (__builtin_expect(tail != 0U, 0)) {
        SetMaskF32(tail);
        vmax(buf, buf, buf + n, 1, 1, 1, 1, 8, 8, 8);
        RestoreFullMask();
        pipe_barrier(PIPE_V);
    }
    if (__builtin_expect(n >= 6272U && n <= 8192U, 1)) {
        const uint32_t m = ((n - 4096U) >> 6) - 2U;
        vmax(buf + 4096U, buf, buf + 4096U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(buf, buf + 64U, buf + 4224U, static_cast<uint8_t>(m), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(buf + (m << 6), buf + 4096U, buf + 4160U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        __ubuf__ float *cur = buf, *nxt = buf + 4224U;
#pragma clang loop unroll(disable)
        for (uint32_t half = 2048U; half >= 256U; half >>= 1) {
            const uint32_t m2 = (half >> 6) - 1U;
            vmax(nxt, cur, cur + half + 64U, static_cast<uint8_t>(m2), 1, 1, 1, 8, 8, 8);
            vmax(nxt + (m2 << 6), cur + (m2 << 6), cur + half, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            __ubuf__ float* sw = cur; cur = nxt; nxt = sw;
        }
        vcmax(dst4, cur, 4, 1, 1, 8, Order_t::ONLY_VALUE);
        return true;
    }
    uint32_t p = 64U;
    while ((p << 1) <= n) p <<= 1;
    if (n > p) {
        vmax(buf, buf, buf + p, static_cast<uint8_t>((n - p) >> 6), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        n = p;
    }
#pragma clang loop unroll(disable)
    while (n >= 512U) {
        const uint32_t half = n >> 1;
        vmax(buf, buf, buf + half, static_cast<uint8_t>(half >> 6), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        n = half;
    }
    if (__builtin_expect(n == 256U, 1)) {
        vcmax(dst4, buf, 4, 1, 1, 8, Order_t::ONLY_VALUE);
        return true;
    }
    if (n == 128U) {
        vmax(buf, buf, buf + 64U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vcmax(dst4, buf, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    return false;
}

__aicore__ __attribute__((always_inline)) inline void RawBatchedReduceMax2D(
    __ubuf__ float* dst1, __ubuf__ float* dst4, __ubuf__ float* buf, uint32_t rows, uint32_t stride, uint32_t hidden)
{
    set_mask_norm();
    RestoreFullMask();
    if (__builtin_expect(stride <= 64U, 0)) {
        const uint32_t active = (hidden < 64U) ? hidden : 64U;
        if (active < 64U) SetMaskF32(active);
        vcmax(dst1, buf, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(stride >> 3), Order_t::ONLY_VALUE);
        if (active < 64U) RestoreFullMask();
        return;
    }
    const uint32_t tail = stride & 63U;
    uint32_t n = stride & ~63U;
    if (__builtin_expect(tail != 0U, 0)) {
        SetMaskF32(tail);
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) vmax(buf + r * stride, buf + r * stride, buf + r * stride + n, 1, 1, 1, 1, 8, 8, 8);
        RestoreFullMask();
        pipe_barrier(PIPE_V);
    }
    uint32_t p = 64U;
    while ((p << 1) <= n) p <<= 1;
    if (n > p) {
        uint8_t rep = static_cast<uint8_t>((n - p) >> 6);
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) vmax(buf + r * stride, buf + r * stride, buf + r * stride + p, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        n = p;
    }
    while (n >= 512U) {
        const uint32_t half = n >> 1;
        uint8_t mainRep = static_cast<uint8_t>((half >> 6) - 1U);
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
            __ubuf__ float* rp = buf + r * stride;
            vmax(rp, rp, rp + half + 64U, mainRep, 1, 1, 1, 8, 8, 8);
            vmax(rp + half - 64U, rp + half - 64U, rp + half, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        n = half;
    }
    if (__builtin_expect(n == 256U, 1)) {
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) vcmax(dst4 + (r << 3), buf + r * stride, 4, 1, 1, 8, Order_t::ONLY_VALUE);
        return;
    }
    if (n == 128U) {
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) vmax(buf + r * stride, buf + r * stride, buf + r * stride + 64U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vcmax(dst1, buf, static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(stride >> 3), Order_t::ONLY_VALUE);
}

// Exact 16-chain RMS cascade (0 ULP vs PyTorch AArch64 NEON!).
template <bool allowTailG = true>
__aicore__ __attribute__((always_inline)) inline void RawAccumulateCascade1D(
    __ubuf__ float* cascade, __ubuf__ float* aux, __ubuf__ float* work, uint32_t count, uint64_t& leafCount)
{
    const uint32_t groups = count >> 8;
    const uint32_t totalBlocks = count >> 4;
    if (groups == 0U && totalBlocks == 0U) return;
    set_mask_norm();
    SetMaskF32(16U);
    if (groups != 0U) {
        __ubuf__ float* leaves = aux;
        vadd(leaves, work, work + 16U, static_cast<uint8_t>(groups), 1, 1, 1, 2, 32, 32);
        pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
        for (uint32_t k = 2U; k < 16U; ++k) {
            vadd(leaves, leaves, work + k * 16U, static_cast<uint8_t>(groups), 1, 1, 1, 2, 2, 32);
            pipe_barrier(PIPE_V);
        }
        uint32_t g = 0U;
        while (g + 32U <= groups && (leafCount & 15ULL) == 0ULL) {
            __ubuf__ float* blk = aux + groups * 16U;
            vadd(blk, leaves + g * 16U, leaves + (g + 1U) * 16U, 2, 1, 1, 1, 2, 32, 32);
            pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
            for (uint32_t k = 2U; k < 16U; ++k) {
                vadd(blk, blk, leaves + (g + k) * 16U, 2, 1, 1, 1, 2, 2, 32);
                pipe_barrier(PIPE_V);
            }
            for (uint32_t bi = 0U; bi < 2U; ++bi) {
                vadd(cascade + 32U, cascade + 32U, blk + bi * 16U, 1, 1, 1, 1, 2, 2, 2);
                pipe_barrier(PIPE_V);
                leafCount += 16ULL;
                if ((leafCount & 255ULL) == 0ULL) {
                    vadd(cascade + 48U, cascade + 48U, cascade + 32U, 1, 1, 1, 1, 2, 2, 2);
                    pipe_barrier(PIPE_V);
                    vector_dup(cascade + 32U, 0.0f, 1, 1, 1, 2, 0);
                    pipe_barrier(PIPE_V);
                }
            }
            g += 32U;
        }
        if (g + 16U == groups && (leafCount & 15ULL) == 0ULL) {
            __ubuf__ float* blk = aux + groups * 16U;
            vadd(blk, leaves + g * 16U, leaves + (g + 1U) * 16U, 1, 1, 1, 1, 2, 2, 2);
            pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
            for (uint32_t k = 2U; k < 16U; ++k) {
                vadd(blk, blk, leaves + (g + k) * 16U, 1, 1, 1, 1, 2, 2, 2);
                pipe_barrier(PIPE_V);
            }
            vadd(cascade + 32U, cascade + 32U, blk, 1, 1, 1, 1, 2, 2, 2);
            pipe_barrier(PIPE_V);
            leafCount += 16ULL;
            if ((leafCount & 255ULL) == 0ULL) {
                vadd(cascade + 48U, cascade + 48U, cascade + 32U, 1, 1, 1, 1, 2, 2, 2);
                pipe_barrier(PIPE_V);
                vector_dup(cascade + 32U, 0.0f, 1, 1, 1, 2, 0);
                pipe_barrier(PIPE_V);
            }
            g = groups;
        }
        if constexpr (allowTailG) {
            if (g + 18U <= groups && (leafCount & 15ULL) == 0ULL) {
                const uint32_t tailG = groups - (g + 16U);
                __ubuf__ float* blk = aux + groups * 16U;
                vadd(blk, leaves + g * 16U, leaves + (g + 1U) * 16U, 2, 1, 1, 1, 2, 32, 32);
                pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
                for (uint32_t k = 2U; k < tailG; ++k) {
                    vadd(blk, blk, leaves + (g + k) * 16U, 2, 1, 1, 1, 2, 2, 32);
                    pipe_barrier(PIPE_V);
                }
#pragma clang loop unroll(disable)
                for (uint32_t k = tailG; k < 16U; ++k) {
                    vadd(blk, blk, leaves + (g + k) * 16U, 1, 1, 1, 1, 2, 2, 2);
                    pipe_barrier(PIPE_V);
                }
                vadd(cascade + 32U, cascade + 32U, blk, 1, 1, 1, 1, 2, 2, 2);
                vadds(cascade + 16U, blk + 16U, 0.0f, 1, 1, 1, 2, 2);
                pipe_barrier(PIPE_V);
                leafCount += 16ULL;
                if ((leafCount & 255ULL) == 0ULL) {
                    vadd(cascade + 48U, cascade + 48U, cascade + 32U, 1, 1, 1, 1, 2, 2, 2);
                    pipe_barrier(PIPE_V);
                    vector_dup(cascade + 32U, 0.0f, 1, 1, 1, 2, 0);
                    pipe_barrier(PIPE_V);
                }
                leafCount += tailG;
                g = groups;
            }
        }
#pragma clang loop unroll(disable)
        for (; g < groups; ++g) {
            vadd(cascade + 16U, cascade + 16U, leaves + g * 16U, 1, 1, 1, 1, 2, 2, 2);
            pipe_barrier(PIPE_V);
            ++leafCount;
            if ((leafCount & 15ULL) == 0ULL) {
                vadd(cascade + 32U, cascade + 32U, cascade + 16U, 1, 1, 1, 1, 2, 2, 2);
                pipe_barrier(PIPE_V);
                vector_dup(cascade + 16U, 0.0f, 1, 1, 1, 2, 0);
                pipe_barrier(PIPE_V);
                if ((leafCount & 255ULL) == 0ULL) {
                    vadd(cascade + 48U, cascade + 48U, cascade + 32U, 1, 1, 1, 1, 2, 2, 2);
                    pipe_barrier(PIPE_V);
                    vector_dup(cascade + 32U, 0.0f, 1, 1, 1, 2, 0);
                    pipe_barrier(PIPE_V);
                }
            }
        }
    }
#pragma clang loop unroll(disable)
    for (uint32_t k = groups * 16U; k < totalBlocks; ++k) {
        vadd(cascade, cascade, work + k * 16U, 1, 1, 1, 1, 2, 2, 2);
        pipe_barrier(PIPE_V);
    }
    RestoreFullMask();
}

__aicore__ __attribute__((always_inline)) inline void RawFinishCascade1D(__ubuf__ float* cascade, uint64_t leafCount)
{
    set_mask_norm();
    SetMaskF32(16U);
    if ((leafCount & 15ULL) != 0ULL) {
        vadd(cascade + 32U, cascade + 32U, cascade + 16U, 1, 1, 1, 1, 2, 2, 2);
        pipe_barrier(PIPE_V);
    }
    if (((leafCount + 15ULL) & 240ULL) != 0ULL) {
        vadd(cascade + 48U, cascade + 48U, cascade + 32U, 1, 1, 1, 1, 2, 2, 2);
        pipe_barrier(PIPE_V);
    }
    vadd(cascade, cascade, cascade + 48U, 1, 1, 1, 1, 2, 2, 2);
    RestoreFullMask();
}

__aicore__ __attribute__((always_inline)) inline float RawExactReduce16Scalar(
    __ubuf__ float* part, __ubuf__ float* work,
    uint32_t r, uint32_t stride, uint32_t hidden, bool includeSub16, bool vecPreFolded4 = false)
{
    const uint32_t base = r * 16U;
    float l0 = part[base + 0U], l1 = part[base + 1U], l2 = part[base + 2U], l3 = part[base + 3U];
    if (includeSub16) {
        const uint32_t rowOff = r * stride;
        const uint32_t kStart = ((hidden >> 4) << 2) + (vecPreFolded4 ? 1U : 0U);
        for (uint32_t k = kStart; k < (hidden >> 2); ++k) {
            l0 += work[rowOff + (k << 2) + 0U]; l1 += work[rowOff + (k << 2) + 1U];
            l2 += work[rowOff + (k << 2) + 2U]; l3 += work[rowOff + (k << 2) + 3U];
        }
    }
    l0 += part[base + 4U];  l1 += part[base + 5U];  l2 += part[base + 6U];  l3 += part[base + 7U];
    l0 += part[base + 8U];  l1 += part[base + 9U];  l2 += part[base + 10U]; l3 += part[base + 11U];
    l0 += part[base + 12U]; l1 += part[base + 13U]; l2 += part[base + 14U]; l3 += part[base + 15U];
    float total = 0.0f;
    if (includeSub16) {
        const uint32_t rowOff = r * stride;
        for (uint32_t k = hidden & ~3U; k < hidden; ++k) total += work[rowOff + k];
    }
    total += l0; total += l1; total += l2; total += l3;
    return total;
}

__aicore__ __attribute__((always_inline)) inline bool RawBatchedCascade2D(
  __ubuf__ float* part, __ubuf__ float* src, __ubuf__ float* aux, uint32_t rows, uint32_t stride, uint32_t hidden)
{
  const uint32_t gpr = hidden >> 8, tailBlocks = (hidden - (gpr << 8)) >> 4;
  set_mask_norm(); SetMaskF32(16U);
  if (__builtin_expect(gpr != 0U, 1)) {
    __ubuf__ float* leaves = (gpr == 1U && tailBlocks == 0U) ? part : aux;
    const uint32_t totalGroups = rows * gpr, ppOff = ((totalGroups * 16U + 255U) & ~255U) + 64U;
    const bool usePP = (gpr > 1U) && (ppOff + totalGroups * 16U <= rows * stride);
    __ubuf__ float *aA = leaves, *aB = usePP ? (leaves + ppOff) : leaves;
    if (stride == (gpr << 8) && totalGroups <= 255U) {
      vadd(aA, src, src + 16U, (uint8_t)totalGroups, 1, 1, 1, 2, 32, 32); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
      for (uint32_t k = 2U; k < 16U; ++k) {
        vadd(((k & 1U) == 0U) ? aB : aA, ((k & 1U) != 0U) ? aB : aA, src + k * 16U, (uint8_t)totalGroups, 1, 1, 1, 2, 2, 32);
        pipe_barrier(PIPE_V);
      }
    } else {
#pragma clang loop unroll(disable)
      for (uint32_t r = 0U; r < rows; ++r) vadd(aA + r * gpr * 16U, src + r * stride, src + r * stride + 16U, (uint8_t)gpr, 1, 1, 1, 2, 32, 32);
      pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
      for (uint32_t k = 2U; k < 16U; ++k) {
        __ubuf__ float *cur = ((k & 1U) != 0U) ? aB : aA, *nxt = ((k & 1U) == 0U) ? aB : aA;
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) vadd(nxt + r * gpr * 16U, cur + r * gpr * 16U, src + r * stride + k * 16U, (uint8_t)gpr, 1, 1, 1, 2, 2, 32);
        pipe_barrier(PIPE_V);
      }
    }
    if (gpr > 1U) {
      uint8_t rs = (uint8_t)(2U * gpr);
      vadd(part, leaves, leaves + 16U, (uint8_t)rows, 1, 1, 1, 2, rs, rs); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
      for (uint32_t g = 2U; g < gpr; ++g) { vadd(part, part, leaves + g * 16U, (uint8_t)rows, 1, 1, 1, 2, 2, rs); pipe_barrier(PIPE_V); }
    }
  }
  if (__builtin_expect(gpr == 0U || tailBlocks != 0U, 0)) {
    if (tailBlocks == 0U) { vector_dup(part, 0.0f, (uint8_t)rows, 1, 1, 2, 0); pipe_barrier(PIPE_V); }
    else {
      if (gpr == 1U) { vadds(part, aux, 0.0f, (uint8_t)rows, 1, 1, 2, 2); pipe_barrier(PIPE_V); }
      const uint32_t tbOff = gpr << 8; __ubuf__ float* tailDst = (gpr == 0U) ? part : aux;
      if (tailBlocks == 1U) {
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
          if (gpr == 0U) vadds(part + r * 16U, src + r * stride + tbOff, 0.0f, 1, 1, 1, 2, 2);
          else vadd(part + r * 16U, src + r * stride + tbOff, part + r * 16U, 1, 1, 1, 1, 2, 2, 2);
        }
        pipe_barrier(PIPE_V);
      } else {
#pragma clang loop unroll(disable)
        for (uint32_t tb = 1U; tb < tailBlocks; ++tb) {
          const bool first = (tb == 1U);
#pragma clang loop unroll(disable)
          for (uint32_t r = 0U; r < rows; ++r) {
            __ubuf__ float *td = tailDst + r * 16U, *sp = src + r * stride + tbOff;
            vadd(td, first ? sp : td, sp + tb * 16U, 1, 1, 1, 1, 2, 2, 2);
          }
          pipe_barrier(PIPE_V);
        }
        if (gpr != 0U) { vadd(part, tailDst, part, (uint8_t)rows, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V); }
      }
    }
  }
  RestoreFullMask(); return (hidden & 15U) != 0U;
}

// Cold noinline hierarchical repair (12-read l0->l1->flags skip + deferred V->S wait) & fallback helpers.
template <typename T, uint32_t weightMode>
__aicore__ __attribute__((always_inline)) inline void RawRepairChunkBits(
    uint32_t c, uint64_t w, uint32_t origN, uint32_t stride, uint32_t hidden, uint32_t wLane, uint32_t weightStride,
    __ubuf__ half* exactHalfPtr, __ubuf__ float* sumPtr, uint64_t weightsAddr, __ubuf__ float* scPtr,
    uint16_t* pBuf, half* vBuf, uint32_t& nBuf)
{
    while (w != 0ULL) {
        const uint32_t bit = 63U - static_cast<uint32_t>(CountLeadingZero(w));
        w ^= (1ULL << bit);
        const uint32_t pos = kUseHalfZero ? ((c << 5) + (bit >> 1)) : ((c << 6) + bit);
        if (pos >= origN) continue;
        uint32_t r = 0U, col = pos;
        while (col >= stride) { col -= stride; ++r; }
        if (col >= hidden) continue;
        float q;
        if constexpr (weightMode == 2U) {
            q = sumPtr[r * stride + col];
        } else if constexpr (weightMode == 0U) {
            q = sumPtr[r * stride + col] * ((__ubuf__ float*)weightsAddr)[wLane * weightStride + col];
        } else {
            float sm;
            if ((wLane & 0x80U) != 0U) {
                sm = ((__ubuf__ float*)weightsAddr)[(wLane & 0x7FU) * weightStride + col];
            } else if constexpr (std::is_same<T, bfloat16_t>::value) {
                SharedFloatBits wb;
                wb.u = static_cast<uint32_t>(((__ubuf__ uint16_t*)weightsAddr)[wLane * weightStride + col]) << 16;
                sm = wb.f;
            } else {
                sm = static_cast<float>(((__ubuf__ T*)weightsAddr)[wLane * weightStride + col]);
            }
            q = sumPtr[r * stride + col] * sm;
        }
        const float s = scPtr[r];
        const float inv = 1.0f / s;
        const float r2 = q * (2.0f * inv);
        const float a2 = (r2 >= 0.0f) ? r2 : -r2;
        int32_t k2 = static_cast<int32_t>(a2);
        const float f2 = a2 - static_cast<float>(k2);
        if (f2 > 0.5f || (f2 == 0.5f && (k2 & 1) != 0)) ++k2;
        const float hf = static_cast<float>((r2 >= 0.0f) ? k2 : -k2);
        SharedFloatBits sh; sh.f = s; sh.u &= 0xffffff00U;
        const float rem = (q - (0.5f * sh.f) * hf) - (0.5f * (s - sh.f)) * hf;
        const float exactVal = 0.5f * hf + rem * inv;
        const float av = (exactVal >= 0.0f) ? exactVal : -exactVal;
        int32_t kv = static_cast<int32_t>(av);
        const float fv = av - static_cast<float>(kv);
        if (fv > 0.5f || (fv == 0.5f && (kv & 1) != 0)) ++kv;
        int32_t qi = (exactVal >= 0.0f) ? kv : -kv;
        if (qi > 127) qi = 127; else if (qi < -128) qi = -128;
        const half hv = static_cast<half>(static_cast<float>(qi));
        if (nBuf < 8U) {
            pBuf[nBuf] = static_cast<uint16_t>(pos);
            vBuf[nBuf] = hv;
            ++nBuf;
        } else {
            if (nBuf == 8U) {
                wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(0));
                for (uint32_t bi = 0U; bi < 8U; ++bi) exactHalfPtr[pBuf[bi]] = vBuf[bi];
                nBuf = 9U;
            }
            exactHalfPtr[pos] = hv;
        }
    }
}

template <typename T, uint32_t weightMode>
__aicore__ inline __attribute__((noinline)) void RawRepairFlaggedPtr(
    uint64_t exactHalfAddr, uint64_t flagsU64Addr, uint64_t sumAddr,
    uint64_t weightsAddr, uint64_t scalesAddr, uint64_t dims0, uint64_t dims1)
{
    const uint32_t origN = static_cast<uint32_t>(dims0);
    const uint32_t nPad = static_cast<uint32_t>((dims0 >> 32) & 0xFFFFU);
    const uint32_t wLane = static_cast<uint32_t>((dims0 >> 48) & 0xFFU);
    const uint32_t stride = static_cast<uint32_t>(dims1 & 0xFFFFU);
    const uint32_t hidden = static_cast<uint32_t>((dims1 >> 16) & 0xFFFFU);
    const uint32_t weightStride = static_cast<uint32_t>((dims1 >> 48) & 0xFFFFU);
    const uint32_t chunks = nPad >> 6;
    const uint32_t wCount = kUseHalfZero ? (chunks << 1) : chunks;
    const uint64_t treeBaseAddr = exactHalfAddr + (static_cast<uint64_t>(nPad) << 1);
    __ubuf__ half* exactHalfPtr = (__ubuf__ half*)exactHalfAddr;
    __ubuf__ uint64_t* flagsPtr = (__ubuf__ uint64_t*)flagsU64Addr;
    __ubuf__ float* sumPtr = (__ubuf__ float*)sumAddr;
    __ubuf__ float* scPtr = (__ubuf__ float*)scalesAddr;
    uint16_t pBuf[8];
    half vBuf[8];
    uint32_t nBuf = 0U;
    if (wCount <= 16U) {
        __ubuf__ uint64_t* l0Ptr = (__ubuf__ uint64_t*)treeBaseAddr;
        for (uint32_t ln = 0U; ln < 4U; ++ln) {
            if (l0Ptr[ln] == 0ULL) continue;
            for (uint32_t j = 0U; j < 4U; ++j) {
                const uint32_t c = ln + (j << 2);
                if (c >= wCount) break;
                const uint64_t w = flagsPtr[c];
                if (w != 0ULL) RawRepairChunkBits<T, weightMode>(c, w, origN, stride, hidden, wLane, weightStride, exactHalfPtr, sumPtr, weightsAddr, scPtr, pBuf, vBuf, nBuf);
            }
        }
    } else {
        __ubuf__ uint64_t* l1Ptr = (__ubuf__ uint64_t*)(treeBaseAddr + (64ULL << 3));
        __ubuf__ uint64_t* l0Ptr = (__ubuf__ uint64_t*)(treeBaseAddr + (96ULL << 3));
        const uint32_t treeW = (wCount <= 128U) ? wCount : ((wCount > 256U) ? 256U : (wCount & ~31U));
        const uint32_t sMax = (treeW + 31U) >> 5;
        for (uint32_t ln = 0U; ln < 4U; ++ln) {
            if (l0Ptr[ln] == 0ULL) continue;
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint32_t p = ln + (j << 2);
                if (l1Ptr[p] == 0ULL) continue;
                for (uint32_t s = 0U; s < sMax; ++s) {
                    const uint32_t c = p + (s << 5);
                    if (c >= treeW) break;
                    const uint64_t w = flagsPtr[c];
                    if (w != 0ULL) RawRepairChunkBits<T, weightMode>(c, w, origN, stride, hidden, wLane, weightStride, exactHalfPtr, sumPtr, weightsAddr, scPtr, pBuf, vBuf, nBuf);
                }
            }
        }
        for (uint32_t c = treeW; c < wCount; ++c) {
            const uint64_t w = flagsPtr[c];
            if (w != 0ULL) RawRepairChunkBits<T, weightMode>(c, w, origN, stride, hidden, wLane, weightStride, exactHalfPtr, sumPtr, weightsAddr, scPtr, pBuf, vBuf, nBuf);
        }
    }
    if (nBuf <= 8U) {
        wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(0));
        for (uint32_t bi = 0U; bi < nBuf; ++bi) exactHalfPtr[pBuf[bi]] = vBuf[bi];
    }
}

__aicore__ inline __attribute__((noinline)) void RawFallbackQuantPtr(
    uint64_t auxAddr, uint64_t workAddr, uint64_t scalesAddr, uint64_t dims)
{
    const uint32_t rows = static_cast<uint32_t>(dims);
    const uint32_t stride = static_cast<uint32_t>(dims >> 32);
    __ubuf__ half* exactHalfPtr = (__ubuf__ half*)auxAddr;
    __ubuf__ float* workPtr = (__ubuf__ float*)workAddr;
    __ubuf__ float* scPtr = (__ubuf__ float*)scalesAddr;
    for (uint32_t r = 0U; r < rows; ++r) {
        const float s = scPtr[r];
        const uint32_t base = r * stride;
        if (s == 0.0f) {
            for (uint32_t c = 0U; c < stride; ++c) exactHalfPtr[base + c] = static_cast<half>(0.0f);
        } else {
            for (uint32_t c = 0U; c < stride; ++c) {
                const float val = workPtr[base + c] / s;
                int32_t qi = 0;
                if (val == val) {
                    float cl = (val > 127.0f) ? 127.0f : ((val < -128.0f) ? -128.0f : val);
                    const float av = (cl >= 0.0f) ? cl : -cl;
                    int32_t kv = static_cast<int32_t>(av);
                    const float fv = av - static_cast<float>(kv);
                    if (fv > 0.5f || (fv == 0.5f && (kv & 1) != 0)) ++kv;
                    qi = (cl >= 0.0f) ? kv : -kv;
                }
                exactHalfPtr[base + c] = static_cast<half>(static_cast<float>(qi));
            }
        }
    }
}

// C=383.5f + HalfZero vcmpvs_eq(half,0) [or vand] + l0(4 u64) tree + vconv_f322f16o.
template <typename T, uint32_t weightMode, bool UseFixedBias = true>
__aicore__ __attribute__((always_inline)) inline void RawSparseExactToHalf(
    __ubuf__ float* aux, __ubuf__ float* work, __ubuf__ uint8_t* scratch, __ubuf__ uint16_t* maskConstU16,
    uint64_t sumAddr, uint64_t weightsAddr, uint64_t scalesAddr,
    uint32_t origN, uint32_t wLane, uint32_t stride, uint32_t hidden, uint32_t weightStride)
{
    (void)UseFixedBias;
    const uint32_t nPad = (origN + 63U) & ~63U, chunks = nPad >> 6;
    const uint32_t wCount = kUseHalfZero ? (chunks << 1) : chunks;
    uint8_t repF = static_cast<uint8_t>(chunks);
    set_mask_norm(); RestoreFullMask();
    if (__builtin_expect(nPad > origN, 0)) {
        if ((origN & 7U) == 0U) {
            SetMaskF32(nPad - origN); vector_dup(work + origN, 0.0f, 1, 1, 1, 8, 0); RestoreFullMask();
        } else {
            set_flag(PIPE_V, PIPE_S, static_cast<event_t>(0)); wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(0));
            for (uint32_t p = origN; p < nPad; ++p) work[p] = 0.0f;
            set_flag(PIPE_S, PIPE_V, static_cast<event_t>(0)); wait_flag(PIPE_S, PIPE_V, static_cast<event_t>(0));
        }
    }
    pipe_barrier(PIPE_V);
    __ubuf__ uint16_t* flagsU16 = (__ubuf__ uint16_t*)scratch;
    __ubuf__ uint64_t* flagsU64 = (__ubuf__ uint64_t*)scratch;
    const uint32_t usedU16 = wCount << 2;
    const uint32_t padU16 = (wCount <= 16U) ? 64U : (wCount <= 64U) ? 256U : (wCount <= 128U) ? 512U : 0U;
    if (usedU16 < padU16) {
        const uint32_t zStart = usedU16 & ~15U;
        VDupU16Range(flagsU16 + zStart, static_cast<uint16_t>(0), padU16 - zStart);
    }
    vadds(aux, work, 383.5f, repF, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (kUseHalfZero) {
        (void)maskConstU16;
        vcmpvs_eq(scratch, reinterpret_cast<__ubuf__ half*>(aux), static_cast<half>(0.0f), repF, 1, 1, 8, 8);
    } else {
        vand(reinterpret_cast<__ubuf__ uint16_t*>(aux), reinterpret_cast<__ubuf__ uint16_t*>(aux), maskConstU16, repF, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vcmpvs_eq(scratch, reinterpret_cast<__ubuf__ int32_t*>(aux), static_cast<int32_t>(0), repF, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    __ubuf__ half* exactHalf = (__ubuf__ half*)aux;
    __ubuf__ uint16_t* treeU16 = (__ubuf__ uint16_t*)(aux + (nPad >> 1));
    __ubuf__ uint64_t* treeU64 = (__ubuf__ uint64_t*)(aux + (nPad >> 1));
    uint32_t l0OffU64 = 0U;
    const uint32_t treeW = (wCount <= 128U) ? wCount : ((wCount > 256U) ? 256U : (wCount & ~31U));
    if (wCount <= 16U) {
        SetMask16(32U); vor(treeU16, flagsU16, flagsU16 + 32U, 1, 1, 1, 1, 1, 1, 1); pipe_barrier(PIPE_V);
        SetMask16(16U); vor(treeU16, treeU16, treeU16 + 16U, 1, 1, 1, 1, 1, 1, 1); RestoreFullMask();
    } else {
        __ubuf__ uint16_t *l2 = treeU16, *l1 = treeU16 + 256U, *l0 = treeU16 + 384U;
        if (wCount <= 64U) {
            vor(l1, flagsU16, flagsU16 + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        } else if (wCount <= 128U) {
            vor(l2, flagsU16, flagsU16 + 256U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(l1, l2, l2 + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        } else if (treeW == 256U) {
            __ubuf__ uint16_t* l3 = treeU16 + 512U;
            vor(l3, flagsU16, flagsU16 + 512U, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(l2, l3, l3 + 256U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(l1, l2, l2 + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        } else if (treeW == 224U) {
            __ubuf__ uint16_t* l3 = treeU16 + 512U;
            vor(l3, flagsU16, flagsU16 + 512U, 2, 1, 1, 1, 8, 8, 8);
            vor(l3 + 256U, flagsU16 + 256U, flagsU16 + 768U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(l2, l3, l3 + 256U, 1, 1, 1, 1, 8, 8, 8);
            vor(l2 + 128U, l3 + 128U, flagsU16 + 384U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(l1, l2, l2 + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        } else {
            vor(l2, flagsU16, flagsU16 + 256U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vor(l1, l2, l2 + 128U, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            for (uint32_t offW = 128U; offW < treeW; offW += 32U) {
                vor(l1, l1, flagsU16 + (offW << 2), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            }
        }
        SetMask16(64U); vor(l0, l1, l1 + 64U, 1, 1, 1, 1, 4, 4, 4); pipe_barrier(PIPE_V);
        SetMask16(32U); vor(l0, l0, l0 + 32U, 1, 1, 1, 1, 4, 4, 4); pipe_barrier(PIPE_V);
        SetMask16(16U); vor(l0, l0, l0 + 16U, 1, 1, 1, 1, 4, 4, 4); RestoreFullMask();
        l0OffU64 = 96U;
    }
    set_flag(PIPE_V, PIPE_S, static_cast<event_t>(0));
    vconv_f322f16o(exactHalf, work, repF, 1, 1, 4, 8);
    wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(0));
    __ubuf__ uint64_t* l0U64 = treeU64 + l0OffU64;
    uint64_t acc = l0U64[0] | l0U64[1] | l0U64[2] | l0U64[3];
    for (uint32_t tc = treeW; tc < wCount; ++tc) acc |= flagsU64[tc];
    if (__builtin_expect(acc != 0ULL, 0)) {
        set_flag(PIPE_V, PIPE_S, static_cast<event_t>(0));
        const uint64_t dims0 = static_cast<uint64_t>(origN) | (static_cast<uint64_t>(nPad) << 32) | (static_cast<uint64_t>(wLane) << 48);
        const uint64_t dims1 = static_cast<uint64_t>(stride) | (static_cast<uint64_t>(hidden) << 16) | (static_cast<uint64_t>(weightStride) << 48);
        if constexpr (weightMode == 3U) {
            if (weightsAddr != 0ULL) RawRepairFlaggedPtr<T, 1U>(reinterpret_cast<uint64_t>(exactHalf), reinterpret_cast<uint64_t>(scratch), sumAddr, weightsAddr, scalesAddr, dims0, dims1);
            else RawRepairFlaggedPtr<T, 2U>(reinterpret_cast<uint64_t>(exactHalf), reinterpret_cast<uint64_t>(scratch), sumAddr, 0ULL, scalesAddr, dims0, dims1);
        } else {
            RawRepairFlaggedPtr<T, weightMode>(reinterpret_cast<uint64_t>(exactHalf), reinterpret_cast<uint64_t>(scratch), sumAddr, weightsAddr, scalesAddr, dims0, dims1);
        }
        set_flag(PIPE_S, PIPE_V, static_cast<event_t>(0)); wait_flag(PIPE_S, PIPE_V, static_cast<event_t>(0));
    } else {
        pipe_barrier(PIPE_V);
    }
}

// Raw DMA helpers (1D & 2D).
template <typename T>
__aicore__ __attribute__((always_inline)) inline void Load1DT(__ubuf__ T* dst, __gm__ T* src, uint64_t off, uint32_t cnt, bool alignedGm, uint8_t rightPad)
{
    if (alignedGm) copy_gm_to_ubuf((__ubuf__ void*)dst, (__gm__ void*)(src + off), 0, 1, static_cast<uint16_t>(cnt >> 4), 0, 0);
    else copy_gm_to_ubuf_align_b16((__ubuf__ void*)dst, (__gm__ void*)(src + off), 0, static_cast<uint16_t>(1), static_cast<uint32_t>(cnt * sizeof(T)), static_cast<uint8_t>(0), rightPad, 0U, 0U);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void Store1DT(__gm__ T* dst, uint64_t off, __ubuf__ T* src, uint32_t cnt, bool alignedGm)
{
    if (alignedGm) copy_ubuf_to_gm((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, 1, static_cast<uint16_t>(cnt >> 4), 0, 0);
    else copy_ubuf_to_gm_align_b16((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, static_cast<uint16_t>(1), static_cast<uint32_t>(cnt * sizeof(T)), static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

__aicore__ __attribute__((always_inline)) inline void Store1DQ(__gm__ int8_t* dst, uint64_t off, __ubuf__ int8_t* src, uint32_t cnt, bool alignedGm)
{
    if (alignedGm) copy_ubuf_to_gm((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, 1, static_cast<uint16_t>(cnt >> 5), 0, 0);
    else copy_ubuf_to_gm_align_b8((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, static_cast<uint16_t>(1), cnt, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RawStageLoad1DT(
    __ubuf__ T* dst, __gm__ T* src, uint64_t off, uint32_t cnt, bool alignedGm, uint8_t rightPad, event_t evt)
{
    set_flag(PIPE_V, PIPE_MTE2, evt); wait_flag(PIPE_V, PIPE_MTE2, evt);
    Load1DT<T>(dst, src, off, cnt, alignedGm, rightPad);
    set_flag(PIPE_MTE2, PIPE_V, evt);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RawEmitT1D(
    __gm__ T* dst, uint64_t off, __ubuf__ T* outBuf, __ubuf__ float* src,
    uint32_t castCnt, uint32_t storeCnt, bool alignedGm, event_t evt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(castCnt));
    VConvF32ToTRint<T>(outBuf, src, 1);
    set_flag(PIPE_V, PIPE_MTE3, evt); wait_flag(PIPE_V, PIPE_MTE3, evt);
    Store1DT<T>(dst, off, outBuf, storeCnt, alignedGm);
    set_flag(PIPE_MTE3, PIPE_V, evt);
}

__aicore__ __attribute__((always_inline)) inline void RawEmitQ1D(
    __gm__ int8_t* dst, uint64_t off, __ubuf__ int8_t* outQ, __ubuf__ float* aux,
    uint32_t cnt, bool alignedGmQ, event_t evt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vconv_f162s8(outQ, reinterpret_cast<__ubuf__ half*>(aux), 1, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, evt); wait_flag(PIPE_V, PIPE_MTE3, evt);
    Store1DQ(dst, off, outQ, cnt, alignedGmQ);
    set_flag(PIPE_MTE3, PIPE_V, evt);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void Store2DT(__gm__ T* dst, uint64_t off, __ubuf__ T* src, uint32_t rows, uint32_t hidden, bool alignedGm)
{
    if (alignedGm) copy_ubuf_to_gm((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, 1, static_cast<uint16_t>((rows * hidden) >> 4), 0, 0);
    else copy_ubuf_to_gm_align_b16((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, static_cast<uint16_t>(rows), static_cast<uint32_t>(hidden * sizeof(T)), static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

__aicore__ __attribute__((always_inline)) inline void Store2DQ(__gm__ int8_t* dst, uint64_t off, __ubuf__ int8_t* src, uint32_t rows, uint32_t hidden, bool alignedGm)
{
    if (alignedGm) copy_ubuf_to_gm((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, 1, static_cast<uint16_t>((rows * hidden) >> 5), 0, 0);
    else copy_ubuf_to_gm_align_b8((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, static_cast<uint16_t>(rows), hidden, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

__aicore__ __attribute__((always_inline)) inline void StoreScales2Lanes(__gm__ float* sc0, __gm__ float* sc1, uint64_t startRow, __ubuf__ float* scBatch, uint32_t scMax, uint32_t count)
{
    uint32_t bytes = static_cast<uint32_t>(count * sizeof(float));
    copy_ubuf_to_gm_align_b32((__gm__ void*)(sc0 + startRow), (__ubuf__ void*)scBatch, 0, static_cast<uint16_t>(1), bytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
    copy_ubuf_to_gm_align_b32((__gm__ void*)(sc1 + startRow), (__ubuf__ void*)(scBatch + scMax), 0, static_cast<uint16_t>(1), bytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline __gm__ T* SelectInPtr(
    uint32_t idx, __gm__ T* in0, __gm__ T* in1, __gm__ T* in2, __gm__ T* in3, __gm__ T* in4, __gm__ T* in5)
{
    return (idx == 0U) ? in0 : (idx == 1U) ? in1 : (idx == 2U) ? in2 : (idx == 3U) ? in3 : (idx == 4U) ? in4 : in5;
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void PackOptionalInputs(
    GM_ADDR x1a, GM_ADDR x2, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, uint32_t optMask,
    __gm__ T*& in0, __gm__ T*& in1, __gm__ T*& in2, __gm__ T*& in3, __gm__ T*& in4, __gm__ T*& in5,
    uint32_t& inputCount, uint64_t& addrMaskT)
{
    in0 = reinterpret_cast<__gm__ T*>(x1a); in1 = reinterpret_cast<__gm__ T*>(x2);
    in2 = nullptr; in3 = nullptr; in4 = nullptr; in5 = nullptr;
    inputCount = 2U;
    addrMaskT = reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2);
    if ((optMask & 1U) != 0U) { in2 = reinterpret_cast<__gm__ T*>(x1b); ++inputCount; addrMaskT |= reinterpret_cast<uint64_t>(x1b); }
    if ((optMask & 2U) != 0U) { __gm__ T* p = reinterpret_cast<__gm__ T*>(x1c); if (inputCount == 2U) in2 = p; else in3 = p; ++inputCount; addrMaskT |= reinterpret_cast<uint64_t>(x1c); }
    if ((optMask & 4U) != 0U) { __gm__ T* p = reinterpret_cast<__gm__ T*>(x1d); if (inputCount == 2U) in2 = p; else if (inputCount == 3U) in3 = p; else in4 = p; ++inputCount; addrMaskT |= reinterpret_cast<uint64_t>(x1d); }
    if ((optMask & 8U) != 0U) { __gm__ T* p = reinterpret_cast<__gm__ T*>(x1e); if (inputCount == 2U) in2 = p; else if (inputCount == 3U) in3 = p; else if (inputCount == 4U) in4 = p; else in5 = p; ++inputCount; addrMaskT |= reinterpret_cast<uint64_t>(x1e); }
}

__aicore__ __attribute__((always_inline)) inline uint64_t RawL2Cap(uint32_t l2BytesMB)
{
  return (l2BytesMB != 0U) ? (static_cast<uint64_t>(l2BytesMB) << 20) : (96ULL << 20);
}

template <typename P>
__aicore__ __attribute__((always_inline)) inline __gm__ P* RawL2Disable(__gm__ P* p)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
  return (__gm__ P*)AscendC::L2CacheAlter((__gm__ uint8_t*)p, AscendC::CacheMode::CACHE_MODE_DISABLE);
#else
  return p;
#endif
}

// Policy B: bypass read-only inputs once upfront; pin outputs in L2 <= l2Cap whole or l2Cap-256KiB fractional (512B-safe, telescoping + interleaved).
template <typename T>
__aicore__ __attribute__((always_inline)) inline void RawApplyL2Policy(
  uint64_t totalRows, uint32_t H, uint32_t K, uint64_t begin, uint64_t end, uint32_t l2BytesMB,
  __gm__ T*& in0, __gm__ T*& in1, __gm__ T*& in2, __gm__ T*& in3, __gm__ T*& in4, __gm__ T*& in5,
  __gm__ T*& sOut, __gm__ T*& nOut, __gm__ int8_t*& q0, __gm__ int8_t*& q1,
  uint64_t& yPartRows, __gm__ T*& yDis)
{
  const uint64_t myRows = end - begin;
  yPartRows = myRows;
  yDis = nOut;
  const uint64_t inB = totalRows * static_cast<uint64_t>(H) * 2ULL;
  const uint64_t l2Cap = RawL2Cap(l2BytesMB);
  if (inB == 0ULL || inB * static_cast<uint64_t>(K + 3U) <= l2Cap) return;
  in0 = RawL2Disable(in0);
  in1 = RawL2Disable(in1);
  if (K > 2U) in2 = RawL2Disable(in2);
  if (K > 3U) in3 = RawL2Disable(in3);
  if (K > 4U) in4 = RawL2Disable(in4);
  if (K > 5U) in5 = RawL2Disable(in5);
  if (3ULL * inB <= l2Cap) return;
  const uint64_t outFracBudget = (l2Cap > (1ULL << 18)) ? (l2Cap - (1ULL << 18)) : l2Cap;
  sOut = RawL2Disable(sOut);
  if (inB <= outFracBudget) {
    const uint64_t remB = outFracBudget - inB;
    if (remB >= inB) return;
    if (remB > 0ULL && ((static_cast<uint64_t>(H) * 2ULL) & 511ULL) == 0ULL &&
        (reinterpret_cast<uint64_t>(nOut) & 511ULL) == 0ULL) {
      const uint64_t remL = remB >> 9;
      const uint64_t inL = inB >> 9;
      const uint64_t partRows = ((end * remL) / inL) - ((begin * remL) / inL);
      if (partRows != 0ULL) {
        yPartRows = partRows;
        yDis = RawL2Disable(nOut);
        return;
      }
    }
    nOut = RawL2Disable(nOut);
    yDis = nOut;
    yPartRows = 0ULL;
    return;
  }
  nOut = RawL2Disable(nOut);
  yDis = nOut;
  yPartRows = 0ULL;
  if ((inB >> 1) <= outFracBudget) {
    q1 = RawL2Disable(q1);
  } else {
    q0 = RawL2Disable(q0);
    q1 = RawL2Disable(q1);
  }
}

// KERNEL 1: RunRawWideOrdinary<T> (schMode 0/1; c13 3-slot + FP32 smooth2 + 4-BG zero-cflt fastCas + split-y + l0 HalfZero + Fractional L2)
template <typename T>
__aicore__ inline bool RunRawWideOrdinary(
  GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
  GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
  GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2, GM_ADDR tiling)
{
  const uint32_t bid = (uint32_t)get_block_idx(), bnum = (uint32_t)get_block_num();
  const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
  const uint64_t totalRows = static_cast<uint64_t>(tdGm->rows);
  const uint32_t H = tdGm->hidden;
  const uint32_t meta = tdGm->meta;
  const uint32_t optMask = (meta >> 8U) & 0xFU;
  const float eps = tdGm->epsilon;
  const uint32_t n = tdGm->tileLength;
  const uint32_t cacheW = (meta >> 12U) & 1U;
  const float invH = tdGm->invHidden;
  const float hF = tdGm->hiddenFloat;
  const uint32_t l2BytesMB = (meta >> 24U) & 0xFFU;
  if (cacheW == 0U || H > n || H < 64U || n > 8192U) return false;
  const uint32_t castN = (H + 15U) & ~15U, nPad = (castN + 63U) & ~63U;
  if (nPad > n) return false;
  constexpr uint32_t kSc = 32U;
  const uint32_t qS = AlignUp(H, 32U), sB = n * sizeof(T), fB = n * sizeof(float), spB = RawSparseScratchBytes(nPad);
  const uint32_t oOut = 2U * sB, oOutQ = 3U * sB;
  const uint32_t oW = AlignUp(oOutQ + qS, 32U);
  const uint32_t oW2F = AlignPhase1024(oW + 2U * sB, 0U);
  const uint32_t oSum = AlignPhase1024(oW2F + fB, 256U);
  const uint32_t oWork = AlignPhase1024(oSum + fB, 512U);
  const uint32_t oAux = AlignPhase1024(oWork + fB, 768U);
  const uint32_t oSc = AlignUp(oAux + fB, 32U);
  const uint32_t oCas = AlignUp(oSc + 2U * kSc * sizeof(float), 32U);
  const uint32_t csB = (spB > 256U) ? spB : 256U;
  const uint32_t oRed = AlignUp(oCas + csB, 32U);
  const uint32_t oMC = kUseHalfZero ? oRed : AlignUp(oRed + 32U, 32U);
  if ((kUseHalfZero ? (oRed + 32U) : (oMC + 256U)) > kUbTilingOff) return false;
  uint64_t begin, end; RawRowRange(totalRows, bid, bnum, begin, end);
  if (begin >= end) return true;
  __gm__ T *in0, *in1, *in2, *in3, *in4, *in5;
  uint32_t K = 2U; uint64_t aMask = 0ULL;
  PackOptionalInputs<T>(x1a, x2, x1b, x1c, x1d, x1e, optMask, in0, in1, in2, in3, in4, in5, K, aMask);
  __gm__ T *wG0 = (__gm__ T*)gamma, *wG1 = (__gm__ T*)smooth1, *wG2 = (__gm__ T*)smooth2, *sOut = (__gm__ T*)x, *nOut = (__gm__ T*)y;
  __gm__ int8_t *qG0 = (__gm__ int8_t*)y1, *qG1 = (__gm__ int8_t*)y2;
  __gm__ float *scG0 = (__gm__ float*)scale1, *scG1 = (__gm__ float*)scale2;
  aMask |= (uint64_t)gamma | (uint64_t)smooth1 | (uint64_t)smooth2 | (uint64_t)x | (uint64_t)y;
  uint8_t rPad = (uint8_t)((16U - (H & 15U)) & 15U);
  const bool aT = ((H & 15U) == 0U) && ((aMask & 31ULL) == 0ULL);
  const bool aQ = ((H & 31U) == 0U) && ((((uint64_t)y1 | (uint64_t)y2) & 31ULL) == 0ULL);
  if (!aT) set_mov_pad_val(0);
  const uint64_t myRows = end - begin;
  uint64_t yPartRows = myRows; __gm__ T* yDis = nOut;
  RawApplyL2Policy<T>(totalRows, H, K, begin, end, l2BytesMB, in0, in1, in2, in3, in4, in5, sOut, nOut, qG0, qG1, yPartRows, yDis);
  uint64_t yAcc = ((static_cast<uint64_t>(bid) & 3ULL) * myRows) >> 2;
  __ubuf__ uint8_t* ub = GetUbBase();
  __ubuf__ T *outT = (__ubuf__ T*)(ub + oOut), *wUb = (__ubuf__ T*)(ub + oW);
  __ubuf__ float *w2F = (__ubuf__ float*)(ub + oW2F);
  __ubuf__ int8_t *outQ = (__ubuf__ int8_t*)(ub + oOutQ);
  __ubuf__ float *sum = (__ubuf__ float*)(ub + oSum), *work = (__ubuf__ float*)(ub + oWork), *aux = (__ubuf__ float*)(ub + oAux);
  __ubuf__ float *scB = (__ubuf__ float*)(ub + oSc), *red = (__ubuf__ float*)(ub + oRed), *cas = (__ubuf__ float*)(ub + oCas);
  __ubuf__ uint8_t* scr = ub + oCas;
  __ubuf__ uint16_t* mC = (__ubuf__ uint16_t*)(ub + oMC);
  const uint32_t inS = (K < 3U) ? K : 3U;
  event_t eVS = static_cast<event_t>(0), eW = static_cast<event_t>(3), eOut = static_cast<event_t>(4);
  event_t eQ0 = static_cast<event_t>(5), eSc = static_cast<event_t>(7);
  const uint64_t fBase = begin * H;
#pragma clang loop unroll(disable)
  for (uint32_t s = 0U; s < inS; ++s) {
    Load1DT<T>((__ubuf__ T*)(ub + s * sB), SelectInPtr<T>(s, in0, in1, in2, in3, in4, in5), fBase, H, aT, rPad);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(s));
  }
  Load1DT<T>(wUb, wG0, 0ULL, H, aT, rPad);
  Load1DT<T>(wUb + n, wG1, 0ULL, H, aT, rPad);
  Load1DT<T>((__ubuf__ T*)work, wG2, 0ULL, H, aT, rPad);
  set_flag(PIPE_MTE2, PIPE_V, eW);
  wait_flag(PIPE_MTE2, PIPE_V, eW);
  set_mask_count(); set_vector_mask(0ULL, (uint64_t)castN);
  VConvTToF32<T>(w2F, (__ubuf__ T*)work, 1);
  pipe_barrier(PIPE_V);
  if constexpr (!kUseHalfZero) { set_mask_norm(); RestoreFullMask(); vector_dup((__ubuf__ uint32_t*)mC, 0x00007fffU, 1, 1, 1, 8, 0); }
  uint32_t scN = 0U; uint64_t scR0 = begin;
  bool q0L = false, outL = false; const bool sub16 = (H & 15U) != 0U;
  const uint32_t yHalf = (castN >> 1) & ~15U;
  for (uint64_t row = begin; row < end; ++row) {
    const uint64_t cBase = row * H, nBase = (row + 1ULL) * H;
    const bool hasN = (row + 1ULL) < end;
    __ubuf__ float* sCur = sum;
    set_mask_count(); set_vector_mask(0ULL, (uint64_t)castN);
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < K; ++i) {
      const uint32_t sl = (i < 3U) ? i : (i - 3U);
      event_t sE = static_cast<event_t>(sl);
      __ubuf__ T* inP = (__ubuf__ T*)(ub + sl * sB);
      wait_flag(PIPE_MTE2, PIPE_V, sE);
      VConvTToF32<T>((i == 0U) ? sCur : work, inP, 1);
      const uint32_t nIdx = i + 3U;
      if (nIdx < K) {
        RawStageLoad1DT<T>(inP, SelectInPtr<T>(nIdx, in0, in1, in2, in3, in4, in5), cBase, H, aT, rPad, sE);
      } else if (sl != 2U && hasN) {
        RawStageLoad1DT<T>(inP, (sl == 0U) ? in0 : in1, nBase, H, aT, rPad, sE);
      }
      if (i >= 1U) {
        pipe_barrier(PIPE_V);
        __ubuf__ float* sNx = (sCur == sum) ? aux : sum;
        vadd(sNx, sCur, work, 1, 1, 1, 1, 8, 8, 8); sCur = sNx;
        if (i + 1U < K) pipe_barrier(PIPE_V);
      }
    }
    pipe_barrier(PIPE_V);
    __ubuf__ float* sAlt = (sCur == sum) ? aux : sum;
    set_vector_mask(0ULL, (uint64_t)H);
    vmul(work, sCur, sCur, 1, 1, 1, 1, 8, 8, 8);
    const uint32_t grps = H >> 8;
    const bool fastCas = ((H & 255U) == 0U && grps >= 18U && grps <= 31U);
    if (fastCas) {
      if (q0L) { wait_flag(PIPE_MTE3, PIPE_V, eQ0); q0L = false; }
      if (outL) { wait_flag(PIPE_MTE3, PIPE_V, eOut); outL = false; }
      pipe_barrier(PIPE_V); set_mask_norm(); SetMaskF32(16U);
      const uint32_t tG = grps - 16U, totalReps = H >> 6, sAltBG = (sAlt == aux) ? 3U : 1U;
      uint32_t xDone = 0U, qCur = (0U - sAltBG) & 3U;
      __ubuf__ float* leavesBuf = reinterpret_cast<__ubuf__ float*>(outQ);
      vadd(sAlt + (qCur << 6), work, work + 16U, (uint8_t)grps, 1, 1, 1, 32, 32, 32); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
      for (uint32_t k = 2U; k < 15U; ++k) {
        const uint32_t qNxt = ((3U + ((k + 1U) >> 2) + (k & 1U)) - sAltBG) & 3U;
        vadd(sAlt + (qNxt << 6), sAlt + (qCur << 6), work + k * 16U, (uint8_t)grps, 1, 1, 1, 32, 32, 32);
        if (xDone < totalReps) {
          const uint32_t c = (totalReps - xDone < 8U) ? (totalReps - xDone) : 8U;
          RestoreFullMask();
          VConvF32ToTRint<T>(outT + (xDone << 6), sCur + (xDone << 6), static_cast<uint8_t>(c));
          SetMaskF32(16U);
          xDone += c;
        }
        pipe_barrier(PIPE_V);
        qCur = qNxt;
      }
      vadd(leavesBuf, sAlt + (qCur << 6), work + 15U * 16U, (uint8_t)grps, 1, 1, 1, 2, 32, 32);
      if (xDone < totalReps) {
        RestoreFullMask();
        VConvF32ToTRint<T>(outT + (xDone << 6), sCur + (xDone << 6), static_cast<uint8_t>(totalReps - xDone));
        SetMaskF32(16U);
      }
      set_flag(PIPE_V, PIPE_MTE3, eOut); wait_flag(PIPE_V, PIPE_MTE3, eOut);
      Store1DT<T>(sOut, cBase, outT, H, aT);
      set_flag(PIPE_MTE3, PIPE_V, eOut);
      pipe_barrier(PIPE_V);
      __ubuf__ float *bA = sAlt, *bB = sAlt + 128U, *bCur = bA, *bNxt = bB, *b1 = bA + 16U;
#pragma clang loop unroll(disable)
      for (uint32_t k = 1U; k < 16U; ++k) {
        const uint8_t rep = (k < tG) ? 2 : 1;
        const uint8_t s0r = (k == 1U) ? 32 : 2;
        const uint8_t s1r = (k < tG) ? 32 : 2;
        vadd(bNxt, (k == 1U) ? leavesBuf : bCur, leavesBuf + k * 16U, rep, 1, 1, 1, 2, s0r, s1r);
        if (k + 1U == tG) b1 = bNxt + 16U;
        pipe_barrier(PIPE_V);
        __ubuf__ float* sw = bCur; bCur = bNxt; bNxt = sw;
      }
      vadd(cas, bCur, b1, 1, 1, 1, 1, 2, 2, 2); RestoreFullMask();
      set_flag(PIPE_V, PIPE_S, eVS);
      set_mask_count(); set_vector_mask(0ULL, (uint64_t)castN);
      VConvTToF32<T>(work, wUb, 1);
    } else {
      set_mask_norm(); RestoreFullMask(); vector_dup(cas, 0.0f, 1, 1, 1, 8, 0); pipe_barrier(PIPE_V);
      uint64_t lCnt = 0ULL; RawAccumulateCascade1D<true>(cas, sAlt, work, H, lCnt); RawFinishCascade1D(cas, lCnt);
      set_flag(PIPE_V, PIPE_S, eVS);
      if (outL) { wait_flag(PIPE_MTE3, PIPE_V, eOut); outL = false; }
      RawEmitT1D<T>(sOut, cBase, outT, sCur, castN, H, aT, eOut);
    }
    wait_flag(PIPE_V, PIPE_S, eVS);
    const float rstd = FastExactRstdScalar(RawExactReduce16Scalar(cas, work, 0U, 0U, H, sub16), H, hF, invH, eps);
    if (!fastCas) {
      pipe_barrier(PIPE_V);
      VConvTToF32<T>(work, wUb, 1);
    }
    vmuls(sAlt, sCur, (float)rstd, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmul(sCur, sAlt, work, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    yAcc += yPartRows;
    const bool yNorm = (yAcc >= myRows);
    if (yNorm) yAcc -= myRows;
    __gm__ T* rNOut = yNorm ? nOut : yDis;
#pragma clang loop unroll(disable)
    for (uint32_t ln = 0U; ln < 2U; ++ln) {
      set_mask_count(); set_vector_mask(0ULL, (uint64_t)castN);
      if (ln == 0U) {
        VConvTToF32<T>(sAlt, wUb + n, 1); pipe_barrier(PIPE_V);
        vmul(work, sCur, sAlt, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      } else {
        vmul(work, sCur, w2F, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      }
      vabs(sAlt, work, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      const bool m4 = RawReduceMax1D4(red, sAlt, H);
      set_flag(PIPE_V, PIPE_S, eVS);
      set_mask_count();
      if (ln == 0U) {
        wait_flag(PIPE_MTE3, PIPE_V, eOut);
        set_vector_mask(0ULL, (uint64_t)yHalf);
        VConvF32ToTRint<T>(outT, sCur, 1);
      } else {
        set_vector_mask(0ULL, (uint64_t)(castN - yHalf));
        VConvF32ToTRint<T>(outT + yHalf, sCur + yHalf, 1);
        set_flag(PIPE_V, PIPE_MTE3, eOut); wait_flag(PIPE_V, PIPE_MTE3, eOut);
        Store1DT<T>(rNOut, cBase, outT, H, aT);
        if (K >= 3U && hasN) {
          set_flag(PIPE_MTE3, PIPE_MTE2, eOut); wait_flag(PIPE_MTE3, PIPE_MTE2, eOut);
          Load1DT<T>(outT, in2, nBase, H, aT, rPad);
          set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
        } else {
          set_flag(PIPE_MTE3, PIPE_V, eOut); outL = true;
        }
      }
      wait_flag(PIPE_V, PIPE_S, eVS);
      const float s = (m4 ? MediumMax4(red) : red[0]) / 127.0f;
      const uint32_t sOff = ln * kSc + scN; scB[sOff] = s;
      const uint64_t sAddr = (uint64_t)(scB + sOff);
      const bool fQ = IsFastQuantVal(s);
      if (fQ) {
        set_mask_count(); set_vector_mask(0ULL, (uint64_t)castN);
        vmuls(sAlt, work, (float)(1.0f / s), 1, 1, 1, 8, 8);
        RawSparseExactToHalf<T, 1U>(work, sAlt, scr, mC, (uint64_t)sCur,
            (ln == 0U) ? (uint64_t)wUb : (uint64_t)w2F, sAddr, castN,
            (ln == 0U) ? 1U : 0x80U, n, H, n);
      } else {
        set_flag(PIPE_V, PIPE_S, eVS); wait_flag(PIPE_V, PIPE_S, eVS);
        RawFallbackQuantPtr((uint64_t)sAlt, (uint64_t)work, sAddr, 1ULL | ((uint64_t)castN << 32));
        set_flag(PIPE_S, PIPE_V, eVS); wait_flag(PIPE_S, PIPE_V, eVS);
      }
      if (q0L) { wait_flag(PIPE_MTE3, PIPE_V, eQ0); q0L = false; }
      RawEmitQ1D((ln == 0U) ? qG0 : qG1, cBase, outQ, fQ ? work : sAlt, H, aQ, eQ0); q0L = true;
      pipe_barrier(PIPE_V);
    }
    ++scN;
    if (scN == kSc || !hasN) {
      set_flag(PIPE_S, PIPE_MTE3, eSc); wait_flag(PIPE_S, PIPE_MTE3, eSc);
      StoreScales2Lanes(scG0, scG1, scR0, scB, kSc, scN);
      if (hasN) { set_flag(PIPE_MTE3, PIPE_V, eSc); wait_flag(PIPE_MTE3, PIPE_V, eSc); set_flag(PIPE_V, PIPE_S, eVS); wait_flag(PIPE_V, PIPE_S, eVS); scR0 = row + 1ULL; scN = 0U; }
    }
  }
  if (q0L) wait_flag(PIPE_MTE3, PIPE_V, eQ0);
  if (outL) wait_flag(PIPE_MTE3, PIPE_V, eOut);
  set_mask_norm(); RestoreFullMask(); pipe_barrier(PIPE_ALL);
  return true;
}

// KERNEL 2: RunRawCachedWide<T> (schMode 2/3; c15 cBuf0/1 split + 3-BG max + outT@BG3 + 7L + HalfZero + Fractional L2)
template <typename T>
__aicore__ inline bool RunRawCachedWide(
  GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
  GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
  GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2, GM_ADDR tiling)
{
  const uint32_t bid = (uint32_t)get_block_idx(), bnum = (uint32_t)get_block_num();
  const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
  const uint64_t totalRows = static_cast<uint64_t>(tdGm->rows);
  const uint32_t H = tdGm->hidden;
  const uint32_t meta = tdGm->meta;
  const uint32_t optMask = (meta >> 8U) & 0xFU;
  const float eps = tdGm->epsilon;
  const float invH = tdGm->invHidden;
  const float hF = tdGm->hiddenFloat;
  const uint32_t l2BytesMB = (meta >> 24U) & 0xFFU;
  constexpr uint32_t kTile = 8192U, kMaxSc = 128U, kSB = kTile * sizeof(T), kFB = kTile * sizeof(float);
  const uint32_t alH = (H + 63U) & ~63U;
  if (H <= kTile || alH > 16384U) return false;
  const uint32_t sumB1 = (alH - kTile) * sizeof(float);
  constexpr uint32_t oB0 = 0U, oB1 = kSB;
  const uint32_t oSum0 = AlignPhase1024(oB1 + kSB, 256U);
  const uint32_t oSum1 = AlignPhase1024(oSum0 + kFB, 0U);
  const uint32_t oWork = AlignPhase1024(oSum1 + sumB1, 512U);
  const uint32_t oAux = AlignPhase1024(oWork + kFB, 768U);
  const uint32_t oOut0 = AlignPhase1024(oAux + kFB, 768U);
  const uint32_t oLv = AlignPhase1024(oOut0 + kSB, 512U), oLvB = AlignPhase1024(oLv + 4096U, 0U);
  const uint32_t oSc = oLvB + 2048U, oCas = oSc + 2U * kMaxSc * sizeof(float);
  const uint32_t oScr = oCas + 256U, oRed = oScr + 2048U, oMC = kUseHalfZero ? oRed : (oRed + 64U);
  if ((kUseHalfZero ? (oRed + 64U) : (oMC + 256U)) > kUbTilingOff) return false;
  uint64_t begin, end; RawRowRange(totalRows, bid, bnum, begin, end);
  if (begin >= end) return true;
  __gm__ T *in0, *in1, *in2, *in3, *in4, *in5;
  uint32_t K = 2U; uint64_t aMask = 0ULL;
  PackOptionalInputs<T>(x1a, x2, x1b, x1c, x1d, x1e, optMask, in0, in1, in2, in3, in4, in5, K, aMask);
  __gm__ T *wG0 = (__gm__ T*)gamma, *wG1 = (__gm__ T*)smooth1, *wG2 = (__gm__ T*)smooth2, *sOut = (__gm__ T*)x, *nOut = (__gm__ T*)y;
  __gm__ int8_t *qG0 = (__gm__ int8_t*)y1, *qG1 = (__gm__ int8_t*)y2;
  __gm__ float *scG0 = (__gm__ float*)scale1, *scG1 = (__gm__ float*)scale2;
  aMask |= (uint64_t)gamma | (uint64_t)smooth1 | (uint64_t)smooth2 | (uint64_t)x | (uint64_t)y;
  const bool aT = ((H & 15U) == 0U) && ((aMask & 31ULL) == 0ULL);
  const bool aQ = ((H & 31U) == 0U) && ((((uint64_t)y1 | (uint64_t)y2) & 31ULL) == 0ULL);
  if (!aT) set_mov_pad_val(0);
  const uint64_t myRows = end - begin;
  uint64_t yPartRows = myRows; __gm__ T* yDis = nOut;
  RawApplyL2Policy<T>(totalRows, H, K, begin, end, l2BytesMB, in0, in1, in2, in3, in4, in5, sOut, nOut, qG0, qG1, yPartRows, yDis);
  uint64_t yAcc = ((static_cast<uint64_t>(bid) & 3ULL) * myRows) >> 2;
  __ubuf__ uint8_t* ub = GetUbBase();
  __ubuf__ T *buf0 = (__ubuf__ T*)(ub + oB0), *buf1 = (__ubuf__ T*)(ub + oB1), *outT = (__ubuf__ T*)(ub + oOut0);
  __ubuf__ int8_t *outQ0 = (__ubuf__ int8_t*)(ub + oOut0), *outQ1 = (__ubuf__ int8_t*)(ub + oOut0 + kTile);
  __ubuf__ float *cBuf0 = (__ubuf__ float*)(ub + oSum0), *cBuf1 = (__ubuf__ float*)(ub + oSum1);
  __ubuf__ float *work = (__ubuf__ float*)(ub + oWork), *aux = (__ubuf__ float*)(ub + oAux);
  __ubuf__ float *lv = (__ubuf__ float*)(ub + oLv), *lvB = (__ubuf__ float*)(ub + oLvB);
  __ubuf__ float *scB = (__ubuf__ float*)(ub + oSc), *cas = (__ubuf__ float*)(ub + oCas), *red = (__ubuf__ float*)(ub + oRed);
  __ubuf__ uint8_t* scr = ub + oScr;
  __ubuf__ uint16_t* mC = (__ubuf__ uint16_t*)(ub + oMC);
  event_t eVS = static_cast<event_t>(0), eB0 = static_cast<event_t>(0), eB1 = static_cast<event_t>(1);
  event_t eS0 = static_cast<event_t>(2), eS1 = static_cast<event_t>(3), eS2 = static_cast<event_t>(4), eS3 = static_cast<event_t>(5);
  event_t eO0 = static_cast<event_t>(4), eO1 = static_cast<event_t>(5), eSc = static_cast<event_t>(6);
  const bool canPP = (H == 2U * kTile), dirB = ((H & 4095U) == 0U);
  const uint32_t n4k = H >> 12, sCntF = H - kTile, sCastF = (sCntF + 15U) & ~15U;
  uint8_t rPad2 = (uint8_t)((16U - (sCntF & 15U)) & 15U);
  const bool sub16 = (sCntF & 15U) != 0U, m4S = canPP || (sCntF >= 256U);
  const uint64_t fBase = begin * H;
  Load1DT<T>(buf0, in0, fBase, kTile, aT, 0); set_flag(PIPE_MTE2, PIPE_V, eB0);
  Load1DT<T>(buf1, in1, fBase, kTile, aT, 0); set_flag(PIPE_MTE2, PIPE_V, eB1);
  if (canPP) {
    if (K > 2U) { Load1DT<T>((__ubuf__ T*)cBuf1, in2, fBase, kTile, aT, 0); set_flag(PIPE_MTE2, PIPE_V, eS0); }
    if (K > 3U) { Load1DT<T>((__ubuf__ T*)cBuf1 + kTile, in3, fBase, kTile, aT, 0); set_flag(PIPE_MTE2, PIPE_V, eS1); }
    if (K > 4U) { Load1DT<T>((__ubuf__ T*)work, in4, fBase, kTile, aT, 0); set_flag(PIPE_MTE2, PIPE_V, eS2); }
    if (K > 5U) { Load1DT<T>((__ubuf__ T*)work + kTile, in5, fBase, kTile, aT, 0); set_flag(PIPE_MTE2, PIPE_V, eS3); }
  }
  if constexpr (!kUseHalfZero) { set_mask_norm(); RestoreFullMask(); vector_dup((__ubuf__ uint32_t*)mC, 0x00007fffU, 1, 1, 1, 8, 0); }
  __ubuf__ float *fPtr = cBuf0, *sPtr = cBuf1;
  uint32_t ping = 0U, scN = 0U; bool oL0 = false, oL1 = false; uint64_t scR0 = begin;
  for (uint64_t row = begin; row < end; ++row) {
    const uint64_t base = row * H, nBase = (row + 1ULL) * H;
    const bool hasN = (row + 1ULL) < end;
    const uint32_t fCol = (canPP && (ping != 0U)) ? kTile : 0U, sCol = (fCol == 0U) ? kTile : 0U, nFCol = canPP ? sCol : 0U;
    const uint32_t sCnt = canPP ? kTile : sCntF, sCast = canPP ? kTile : sCastF;
    uint8_t p2 = canPP ? (uint8_t)0 : rPad2;
    yAcc += yPartRows;
    const bool yNorm = (yAcc >= myRows);
    if (yNorm) yAcc -= myRows;
    __gm__ T* rNOut = yNorm ? nOut : yDis;
    uint64_t lCnt = 0ULL;
#pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < 2U; ++t) {
      const uint32_t col = (t == 0U) ? fCol : sCol, cnt = (t == 0U) ? kTile : sCnt, cC = (t == 0U) ? kTile : sCast;
      __ubuf__ float* cCur = (t == 0U) ? fPtr : sPtr;
      uint8_t cP = (t == 0U) ? (uint8_t)0 : p2, nP = (t == 0U) ? p2 : (uint8_t)0;
      const bool uSt = (t == 0U) ? canPP : dirB, hP45 = (t == 0U) && canPP;
      __ubuf__ T* st0 = (t == 0U) ? ((__ubuf__ T*)sPtr) : ((__ubuf__ T*)aux);
      __gm__ T *nG0 = (t == 0U) ? in0 : wG0, *nG1 = (t == 0U) ? in1 : wG1;
      const uint64_t nOff = (t == 0U) ? (base + sCol) : (uint64_t)fCol;
      const uint32_t nCnt = (t == 0U) ? sCnt : kTile;
      set_mask_count(); set_vector_mask(0ULL, (uint64_t)cC);
      wait_flag(PIPE_MTE2, PIPE_V, eB0); VConvTToF32<T>(cCur, buf0, 1);
      if (uSt && !hP45 && K > 4U) RawStageLoad1DT<T>(buf0, in4, base + col, cnt, aT, cP, eB0);
      else if (!uSt && K > 2U) RawStageLoad1DT<T>(buf0, in2, base + col, cnt, aT, cP, eB0);
      else RawStageLoad1DT<T>(buf0, nG0, nOff, nCnt, aT, nP, eB0);
      wait_flag(PIPE_MTE2, PIPE_V, eB1);
      __ubuf__ float* d1 = hP45 ? aux : work;
      VConvTToF32<T>(d1, buf1, 1);
      if (uSt && !hP45 && K > 5U) RawStageLoad1DT<T>(buf1, in5, base + col, cnt, aT, cP, eB1);
      else if (!uSt && K > 3U) RawStageLoad1DT<T>(buf1, in3, base + col, cnt, aT, cP, eB1);
      else RawStageLoad1DT<T>(buf1, nG1, nOff, nCnt, aT, nP, eB1);
      pipe_barrier(PIPE_V); vadd(cCur, cCur, d1, 1, 1, 1, 1, 8, 8, 8);
      if (uSt) {
        if (K > 2U) { pipe_barrier(PIPE_V); wait_flag(PIPE_MTE2, PIPE_V, eS0); __ubuf__ float* d2 = (t == 0U) ? aux : work; VConvTToF32<T>(d2, st0, 1); pipe_barrier(PIPE_V); vadd(cCur, cCur, d2, 1, 1, 1, 1, 8, 8, 8); }
        if (K > 3U) {
          pipe_barrier(PIPE_V); wait_flag(PIPE_MTE2, PIPE_V, eS1); __ubuf__ float* d3 = hP45 ? aux : work; VConvTToF32<T>(d3, st0 + kTile, 1); pipe_barrier(PIPE_V);
          if (hP45) { vadd(sPtr, cCur, aux, 1, 1, 1, 1, 8, 8, 8); cCur = sPtr; }
          else vadd(cCur, cCur, d3, 1, 1, 1, 1, 8, 8, 8);
        }
        if (K > 4U) {
          pipe_barrier(PIPE_V);
          if (hP45) { wait_flag(PIPE_MTE2, PIPE_V, eS2); VConvTToF32<T>(aux, (__ubuf__ T*)work, 1); pipe_barrier(PIPE_V); vadd(fPtr, sPtr, aux, 1, 1, 1, 1, 8, 8, 8); cCur = fPtr; }
          else { wait_flag(PIPE_MTE2, PIPE_V, eB0); VConvTToF32<T>(work, buf0, 1); RawStageLoad1DT<T>(buf0, nG0, nOff, nCnt, aT, nP, eB0); pipe_barrier(PIPE_V); vadd((K > 5U) ? aux : cCur, cCur, work, 1, 1, 1, 1, 8, 8, 8); }
        }
        if (K > 5U) {
          pipe_barrier(PIPE_V);
          if (hP45) { wait_flag(PIPE_MTE2, PIPE_V, eS3); VConvTToF32<T>(aux, (__ubuf__ T*)work + kTile, 1); pipe_barrier(PIPE_V); vadd(sPtr, fPtr, aux, 1, 1, 1, 1, 8, 8, 8); cCur = sPtr; }
          else { wait_flag(PIPE_MTE2, PIPE_V, eB1); VConvTToF32<T>(work, buf1, 1); RawStageLoad1DT<T>(buf1, nG1, nOff, nCnt, aT, nP, eB1); pipe_barrier(PIPE_V); vadd(cCur, aux, work, 1, 1, 1, 1, 8, 8, 8); }
        }
      } else {
#pragma clang loop unroll(disable)
        for (uint32_t i = 2U; i < K; ++i) {
          const uint32_t sl = i & 1U;
          event_t sE = (sl == 0U) ? eB0 : eB1;
          __ubuf__ T* inP = (sl == 0U) ? buf0 : buf1;
          __ubuf__ float* dB = (sl == 0U) ? aux : work;
          wait_flag(PIPE_MTE2, PIPE_V, sE); VConvTToF32<T>(dB, inP, 1);
          if (i + 2U < K) RawStageLoad1DT<T>(inP, SelectInPtr<T>(i + 2U, in0, in1, in2, in3, in4, in5), base + col, cnt, aT, cP, sE);
          else RawStageLoad1DT<T>(inP, (sl == 0U) ? nG0 : nG1, nOff, nCnt, aT, nP, sE);
          pipe_barrier(PIPE_V); vadd(cCur, cCur, dB, 1, 1, 1, 1, 8, 8, 8);
        }
      }
      if (t == 0U && cCur != fPtr) { __ubuf__ float* sw = fPtr; fPtr = sPtr; sPtr = sw; }
      pipe_barrier(PIPE_V);
      if (t == 0U) {
        if (dirB) {
          if (K > 2U) RawStageLoad1DT<T>((__ubuf__ T*)aux, in2, base + sCol, sCnt, aT, p2, eS0);
          if (K > 3U) RawStageLoad1DT<T>(((__ubuf__ T*)aux) + kTile, in3, base + sCol, sCnt, aT, p2, eS1);
        }
        if (oL0) { wait_flag(PIPE_MTE3, PIPE_V, eO0); oL0 = false; }
        if (oL1) { wait_flag(PIPE_MTE3, PIPE_V, eO1); oL1 = false; }
        RawEmitT1D<T>(sOut, base + col, outT, cCur, cC, cnt, aT, eO0); oL0 = true;
      }
      set_vector_mask(0ULL, (uint64_t)cnt);
      vmul(work, cCur, cCur, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      if (dirB) {
        set_mask_norm(); SetMaskF32(16U);
        uint8_t lR = (uint8_t)((cnt >> 12) << 4);
        __ubuf__ float *lA = lv + ((col >> 12) << 8), *lB = lvB;
        vadd(lA, work, work + 16U, lR, 1, 1, 1, 2, 32, 32); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
        for (uint32_t k = 2U; k < 16U; k += 2U) {
          vadd(lB, lA, work + k * 16U, lR, 1, 1, 1, 2, 2, 32); pipe_barrier(PIPE_V);
          vadd(lA, lB, work + (k + 1U) * 16U, lR, 1, 1, 1, 2, 2, 32); pipe_barrier(PIPE_V);
        }
        if (t == 1U) {
          uint8_t bR = (uint8_t)n4k;
          __ubuf__ float *bA = work, *bB = work + 128U;
          vadd(bA, lv, lv + 16U, bR, 1, 1, 1, 2, 32, 32); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
          for (uint32_t k = 2U; k < 16U; k += 2U) {
            vadd(bB, bA, lv + k * 16U, bR, 1, 1, 1, 2, 2, 32); pipe_barrier(PIPE_V);
            vadd(bA, bB, lv + (k + 1U) * 16U, bR, 1, 1, 1, 2, 2, 32); pipe_barrier(PIPE_V);
          }
          vadd(cas, bA, bA + 16U, 1, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
          for (uint32_t b = 2U; b < n4k; ++b) { vadd(cas, cas, bA + b * 16U, 1, 1, 1, 1, 2, 2, 2); if (b + 1U < n4k) pipe_barrier(PIPE_V); }
        }
        RestoreFullMask();
      } else {
        if (t == 0U) { set_mask_norm(); RestoreFullMask(); vector_dup(cas, 0.0f, 1, 1, 1, 8, 0); pipe_barrier(PIPE_V); }
        RawAccumulateCascade1D<false>(cas, aux, work, cnt, lCnt);
        if (t == 1U) RawFinishCascade1D(cas, lCnt);
      }
      if (t == 1U) {
        set_flag(PIPE_V, PIPE_S, eVS);
        if (oL0) { wait_flag(PIPE_MTE3, PIPE_V, eO0); oL0 = false; }
        RawEmitT1D<T>(sOut, base + col, outT, cCur, cC, cnt, aT, eO0); oL0 = true;
      }
    }
    wait_flag(PIPE_V, PIPE_S, eVS);
    const float rstd = FastExactRstdScalar(RawExactReduce16Scalar(cas, work, 0U, 0U, sCnt, sub16), H, hF, invH, eps);
#pragma clang loop unroll(disable)
    for (uint32_t st = 0U; st < 2U; ++st) {
      const uint32_t col = (st == 0U) ? fCol : sCol, cnt = (st == 0U) ? kTile : sCnt, cC = (st == 0U) ? kTile : sCast;
      __ubuf__ float* cCur = (st == 0U) ? fPtr : sPtr;
      set_mask_count(); set_vector_mask(0ULL, (uint64_t)cC);
      vmuls(aux, cCur, (float)rstd, 1, 1, 1, 8, 8);
      wait_flag(PIPE_MTE2, PIPE_V, eB0); VConvTToF32<T>(work, buf0, 1);
      RawStageLoad1DT<T>(buf0, (st == 0U) ? wG0 : wG2, sCol, sCnt, aT, p2, eB0);
      pipe_barrier(PIPE_V); vmul(cCur, aux, work, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      if (st == 0U) { if (oL0) { wait_flag(PIPE_MTE3, PIPE_V, eO0); oL0 = false; } RawEmitT1D<T>(rNOut, base + col, outT, cCur, cC, cnt, aT, eO0); oL0 = true; }
      wait_flag(PIPE_MTE2, PIPE_V, eB1); VConvTToF32<T>(aux, buf1, 1);
      if (st == 0U) RawStageLoad1DT<T>(buf1, wG1, sCol, sCnt, aT, p2, eB1);
      pipe_barrier(PIPE_V); vmul(work, cCur, aux, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V); vabs(aux, work, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      RawReduceMax1D4((st == 0U) ? red : (red + 8U), aux, cnt);
      if (st == 0U) pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_S, eVS);
    if (oL0) { wait_flag(PIPE_MTE3, PIPE_V, eO0); oL0 = false; }
    RawEmitT1D<T>(rNOut, base + sCol, outT, sPtr, sCast, sCnt, aT, eO0); oL0 = true;
#pragma clang loop unroll(disable)
    for (uint32_t ln = 0U; ln < 2U; ++ln) {
      wait_flag(PIPE_V, PIPE_S, eVS);
      const float m0 = MediumMax4(red), m1 = m4S ? MediumMax4(red + 8U) : red[8U];
      const float sc = ((m0 >= m1) ? m0 : m1) / 127.0f;
      const bool fQ = IsFastQuantVal(sc); const float iSc = fQ ? (1.0f / sc) : 0.0f;
      const uint32_t sOff = ln * kMaxSc + scN; scB[sOff] = sc; const uint64_t sAddr = (uint64_t)(scB + sOff);
#pragma clang loop unroll(disable)
      for (uint32_t st = 0U; st < 2U; ++st) {
        const uint32_t col = (ln == 0U) ? ((st == 0U) ? sCol : fCol) : ((st == 0U) ? fCol : sCol);
        const uint32_t cnt = (col == fCol) ? kTile : sCnt, cC = (col == fCol) ? kTile : sCast;
        __ubuf__ float* cCur = (col == fCol) ? fPtr : sPtr;
        if (ln == 0U && st == 1U) {
          wait_flag(PIPE_MTE2, PIPE_V, eB1); set_mask_count(); set_vector_mask(0ULL, (uint64_t)cC);
          VConvTToF32<T>(aux, buf1, 1); pipe_barrier(PIPE_V);
          vmul(work, cCur, aux, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        }
        if (fQ) {
          set_mask_count(); set_vector_mask(0ULL, (uint64_t)cC);
          __ubuf__ float *qD = (ln == 0U) ? work : aux, *qS = (ln == 0U) ? aux : work;
          vmuls(qS, (ln == 0U) ? work : cCur, (float)iSc, 1, 1, 1, 8, 8);
          RawSparseExactToHalf<T, 3U>(qD, qS, scr, mC, (uint64_t)cCur, (ln == 0U) ? (uint64_t)buf1 : 0ULL, sAddr, cC, 0U, cC, cnt, 0U);
        } else {
          set_flag(PIPE_V, PIPE_S, eVS); wait_flag(PIPE_V, PIPE_S, eVS);
          RawFallbackQuantPtr((uint64_t)aux, (uint64_t)((ln == 0U) ? work : cCur), sAddr, 1ULL | ((uint64_t)cC << 32));
          set_flag(PIPE_S, PIPE_V, eVS); wait_flag(PIPE_S, PIPE_V, eVS);
        }
        if (ln == 0U) {
          if (st == 0U) RawStageLoad1DT<T>(buf1, wG1, fCol, kTile, aT, 0, eB1);
          else if (hasN) RawStageLoad1DT<T>(buf1, in1, nBase + nFCol, kTile, aT, 0, eB1);
        } else if (hasN && canPP) {
          if (st == 0U) {
            if (K > 2U) RawStageLoad1DT<T>((__ubuf__ T*)fPtr, in2, nBase + nFCol, kTile, aT, 0, eS0);
            if (K > 3U) RawStageLoad1DT<T>((__ubuf__ T*)fPtr + kTile, in3, nBase + nFCol, kTile, aT, 0, eS1);
          } else {
            if (K > 4U) RawStageLoad1DT<T>((__ubuf__ T*)work, in4, nBase + nFCol, kTile, aT, 0, eS2);
            if (K > 5U) RawStageLoad1DT<T>((__ubuf__ T*)work + kTile, in5, nBase + nFCol, kTile, aT, 0, eS3);
          }
        }
        const bool dQ0 = (ln == 0U && st == 1U && fQ);
        if (!dQ0) {
          if (st == 0U) { if (oL0) { wait_flag(PIPE_MTE3, PIPE_V, eO0); oL0 = false; } }
          else { if (oL1) { wait_flag(PIPE_MTE3, PIPE_V, eO1); oL1 = false; } }
          RawEmitQ1D((ln == 0U) ? qG0 : qG1, base + col, (st == 0U) ? outQ0 : outQ1, (ln == 0U && fQ) ? work : aux, cnt, aQ, (st == 0U) ? eO0 : eO1);
          if (st == 0U) oL0 = true; else oL1 = true;
          if (ln == 1U && st == 1U) pipe_barrier(PIPE_V);
        }
        if (ln == 0U) {
          if (!fQ) pipe_barrier(PIPE_V);
          wait_flag(PIPE_MTE2, PIPE_V, eB0); set_mask_count(); set_vector_mask(0ULL, (uint64_t)cC);
          VConvTToF32<T>(aux, buf0, 1);
          if (st == 0U || hasN) RawStageLoad1DT<T>(buf0, (st == 0U) ? wG2 : in0, (st == 0U) ? (uint64_t)fCol : (nBase + nFCol), kTile, aT, 0, eB0);
          pipe_barrier(PIPE_V); vmul(cCur, cCur, aux, 1, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V); vabs(aux, cCur, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
          RawReduceMax1D4((st == 0U) ? (red + 8U) : red, aux, cnt);
          if (st == 0U) pipe_barrier(PIPE_V);
          if (st == 1U) {
            set_flag(PIPE_V, PIPE_S, eVS);
            if (dQ0) { if (oL1) { wait_flag(PIPE_MTE3, PIPE_V, eO1); oL1 = false; } RawEmitQ1D(qG0, base + col, outQ1, work, cnt, aQ, eO1); oL1 = true; pipe_barrier(PIPE_V); }
          }
        }
      }
    }
    ping ^= 1U;
    if (canPP) { __ubuf__ float* sw = fPtr; fPtr = sPtr; sPtr = sw; }
    ++scN;
    if (scN == kMaxSc || !hasN) {
      set_flag(PIPE_S, PIPE_MTE3, eSc); wait_flag(PIPE_S, PIPE_MTE3, eSc);
      StoreScales2Lanes(scG0, scG1, scR0, scB, kMaxSc, scN);
      if (hasN) { set_flag(PIPE_MTE3, PIPE_V, eSc); wait_flag(PIPE_MTE3, PIPE_V, eSc); set_flag(PIPE_V, PIPE_S, eVS); wait_flag(PIPE_V, PIPE_S, eVS); scR0 = row + 1ULL; scN = 0U; }
    }
  }
  if (oL0) wait_flag(PIPE_MTE3, PIPE_V, eO0);
  if (oL1) wait_flag(PIPE_MTE3, PIPE_V, eO1);
  set_mask_norm(); RestoreFullMask(); pipe_barrier(PIPE_ALL);
  return true;
}

// KERNEL 3: RunRawMediumBatch<T> (schMode 4/5; c11, c12, c14)
struct MediumBatchLayout { uint32_t oOut0, oOut1, outSlotBytes, oSum, oWork, oAux, oW, oSc, oPart, oRed, oMask, scMax, maskBytes, total; };

__aicore__ __attribute__((always_inline)) inline bool TryMediumBatchLayout(
  uint32_t slotBytes, uint32_t outSlotBytes, uint32_t fBytes, uint32_t wBytes,
  uint32_t batchRows, uint32_t maskBytes, uint32_t candScMax, bool anchorPhase, MediumBatchLayout& L)
{
  (void)anchorPhase;
  L.scMax = candScMax; L.maskBytes = maskBytes; L.outSlotBytes = outSlotBytes;
  L.oOut0 = 2U * slotBytes; L.oOut1 = L.oOut0 + outSlotBytes;
  const uint32_t afterOut = L.oOut1 + outSlotBytes;
  L.oSum = AlignPhase1024(afterOut, 256U);
  L.oWork = AlignPhase1024(L.oSum + fBytes, 512U);
  L.oAux = AlignPhase1024(L.oWork + fBytes, 768U);
  L.oW = AlignPhase1024(L.oAux + fBytes, 0U);
  L.oSc = AlignUp(L.oW + wBytes, 32U);
  L.oPart = L.oSc + 2U * candScMax * sizeof(float);
  L.oRed = L.oPart + batchRows * 64U;
  L.oMask = AlignUp(L.oRed + 256U + AlignUp(batchRows * sizeof(float), 32U), 32U);
  if (maskBytes != 0U && (((L.oMask & 1023U) >> 8) == ((L.oAux & 1023U) >> 8))) {
    const uint32_t altMask = AlignPhase1024(L.oMask, ((L.oMask & 768U) + 256U) & 1023U);
    if (altMask + maskBytes <= kUbTilingOff) L.oMask = altMask;
  }
  L.total = L.oMask + maskBytes;
  return L.total <= kUbTilingOff;
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void MediumLoad2DT(
  __ubuf__ T* dst, __gm__ T* src, uint64_t off, uint32_t rows, uint32_t hidden, bool alignedGm, uint8_t rightPad, uint32_t dstGap32B)
{
  if (alignedGm) copy_gm_to_ubuf((__ubuf__ void*)dst, (__gm__ void*)(src + off), 0, 1, (uint16_t)((rows * hidden) >> 4), 0, 0);
  else copy_gm_to_ubuf_align_b16((__ubuf__ void*)dst, (__gm__ void*)(src + off), 0, (uint16_t)rows, (uint32_t)(hidden * sizeof(T)), (uint8_t)0, rightPad, 0U, dstGap32B);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void MediumStoreT2D(
  __gm__ T* dst, uint64_t off, __ubuf__ T* src, uint32_t rows, uint32_t hidden, bool alignedGm, event_t evt, bool toMte2 = false)
{
  set_flag(PIPE_V, PIPE_MTE3, evt); wait_flag(PIPE_V, PIPE_MTE3, evt);
  if (alignedGm) copy_ubuf_to_gm((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, 1, (uint16_t)((rows * hidden) >> 4), 0, 0);
  else copy_ubuf_to_gm_align_b16((__gm__ void*)(dst + off), (__ubuf__ void*)src, 0, (uint16_t)1, (uint32_t)((rows * hidden) << 1), (uint8_t)0, (uint8_t)0, 0U, 0U);
  if (toMte2) set_flag(PIPE_MTE3, PIPE_MTE2, evt); else set_flag(PIPE_MTE3, PIPE_V, evt);
}

__aicore__ __attribute__((always_inline)) inline void MediumBuildPackMask(
  __ubuf__ uint16_t* maskBuf, uint32_t maskBytes, uint32_t batchRows, uint32_t stride, uint32_t hidden)
{
  auto m64 = (__ubuf__ uint64_t*)maskBuf; const uint32_t n64 = maskBytes >> 3;
#pragma clang loop unroll(disable)
  for (uint32_t i = 0U; i < n64; i += 4U) { m64[i] = kFullMask; m64[i + 1U] = kFullMask; m64[i + 2U] = kFullMask; m64[i + 3U] = kFullMask; }
  const uint32_t wpr = stride >> 4, tIdx = hidden >> 4; const uint16_t tMask = (uint16_t)((1U << (hidden & 15U)) - 1U);
#pragma clang loop unroll(disable)
  for (uint32_t r = 0U; r < batchRows; ++r) {
    const uint32_t base = r * wpr; maskBuf[base + tIdx] = tMask;
#pragma clang loop unroll(disable)
    for (uint32_t w = tIdx + 1U; w < wpr; ++w) maskBuf[base + w] = (uint16_t)0U;
  }
  set_flag(PIPE_S, PIPE_V, static_cast<event_t>(4));
}

__aicore__ inline __attribute__((noinline)) void RawMediumStage2SlowFixup(
  __ubuf__ float* sum, __ubuf__ float* part, __ubuf__ float* work, uint32_t rows, uint32_t stride, uint32_t hidden,
  float hiddenFloat, float invHidden, float epsilon, bool includeSub16, bool vecPreFolded4)
{
  pipe_barrier(PIPE_V); set_mask_count(); set_vector_mask(0ULL, (uint64_t)stride);
#pragma clang loop unroll(disable)
  for (uint32_t r = 0U; r < rows; ++r) {
    const float rstd = ScalarExactRstdValFallback(RawExactReduce16Scalar(part, work, r, stride, hidden, includeSub16, vecPreFolded4), hidden, hiddenFloat, invHidden, epsilon);
    vmuls(sum + r * stride, sum + r * stride, (float)rstd, 1, 1, 1, 8, 8);
  }
}

__aicore__ __attribute__((always_inline)) inline GM_ADDR MedL2(GM_ADDR p)
{
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
  return AscendC::L2CacheAlter(p, AscendC::CacheMode::CACHE_MODE_DISABLE);
#else
  return p;
#endif
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void MedL2I(__gm__ T*& p, bool cond) { if (cond) p = (__gm__ T*)MedL2((__gm__ uint8_t*)p); }

template <typename T>
__aicore__ inline bool RunRawMediumBatch(
  GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
  GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
  GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2, GM_ADDR tiling)
{
  const uint32_t bid = (uint32_t)get_block_idx(), bnum = (uint32_t)get_block_num();
  const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
  const uint64_t totalRows = static_cast<uint64_t>(tdGm->rows);
  const uint32_t hidden = tdGm->hidden, meta = tdGm->meta, optMask = (meta >> 8U) & 0xFU;
  const float epsilon = tdGm->epsilon, invHidden = tdGm->invHidden, hiddenFloat = tdGm->hiddenFloat;
  const uint32_t nBuf = tdGm->tileLength, batchRows = (meta >> 16U) & 0xFFU, l2MB = (meta >> 24U) & 0xFFU;
  const uint32_t c16 = (hidden + 15U) & ~15U, wSt = (hidden + 63U) & ~63U, qS = (hidden + 31U) & ~31U, gpr = hidden >> 8;
  if (batchRows < 2U || batchRows > 32U || hidden < 16U || nBuf < batchRows * c16 || nBuf > 16320U || gpr > 16U || batchRows * gpr > 255U) return false;
  uint64_t begin, end; RawRowRange(totalRows, bid, bnum, begin, end);
  if (begin >= end) return true;
  const bool usePack = (hidden & 15U) != 0U, isPow2H = (hidden & (hidden - 1U)) == 0U;
  const uint32_t wB = 3U * wSt * sizeof(float), rpc = (uint32_t)MinU64(end - begin, 256ULL);
  const uint32_t minSc = (batchRows + 7U) & ~7U, scT = AlignUp((rpc > minSc) ? rpc : minSc, 8U), scM = (minSc > 32U) ? minSc : 32U;
  uint32_t st = c16, slB = 0U, qOB = 0U; MediumBatchLayout L; bool ok = false;
  const uint32_t tryMax = (usePack && wSt > c16 && batchRows * wSt <= 16320U) ? 2U : 1U;
#pragma clang loop unroll(disable)
  for (uint32_t sI = 0U; sI < tryMax && !ok; ++sI) {
    const bool t64 = (tryMax == 2U && sI == 0U);
    const uint32_t cSt = t64 ? wSt : c16, cNB = t64 ? (batchRows * wSt) : nBuf, cSl = AlignUp(cNB * sizeof(T), 32U);
    const uint32_t oTB = usePack ? AlignUp(batchRows * hidden * sizeof(T), 32U) : cSl, cQO = usePack ? AlignUp(batchRows * hidden, 32U) : AlignUp(batchRows * qS, 32U);
    const uint32_t cOS = (oTB > cQO) ? oTB : cQO, cFB = cNB * sizeof(float), cMk = usePack ? AlignUp((batchRows * cSt + 7U) >> 3, 32U) : 0U;
#pragma clang loop unroll(disable)
    for (uint32_t scI = 0U; scI < 3U; ++scI) {
      if (TryMediumBatchLayout(cSl, cOS, cFB, wB, batchRows, cMk, (scI == 0U) ? scT : ((scI == 1U) ? scM : minSc), usePack, L)) {
        st = cSt; slB = cSl; qOB = cQO; ok = true; break;
      }
    }
  }
  if (!ok) return false;
  const uint32_t gap = (st - c16) >> 4;
  const bool isMax4 = (st >= 256U);
  __gm__ T *in0, *in1, *in2, *in3, *in4, *in5; uint32_t K = 2U; uint64_t aMask = 0ULL;
  PackOptionalInputs<T>(x1a, x2, x1b, x1c, x1d, x1e, optMask, in0, in1, in2, in3, in4, in5, K, aMask);
  uint8_t rPad = (uint8_t)((16U - (hidden & 15U)) & 15U);
  const bool aIn = (!usePack) && ((aMask & 31ULL) == 0ULL);
  if (!aIn) set_mov_pad_val(0);
  const uint64_t l2Cap = l2MB ? ((uint64_t)l2MB << 20) : (96ULL << 20), inB = totalRows * (uint64_t)hidden * sizeof(T);
  const bool useL2 = (inB * ((uint64_t)K + 3ULL) > l2Cap);
  const bool usePref = (!useL2) && (!usePack) && (gap == 0U) && (K >= 3U) && (L.outSlotBytes >= slB) && ((qOB << 1) <= L.outSlotBytes);
  if (__builtin_expect(useL2, 0)) {
    in0 = (__gm__ T*)MedL2((__gm__ uint8_t*)in0); in1 = (__gm__ T*)MedL2((__gm__ uint8_t*)in1);
    MedL2I(in2, K > 2U); MedL2I(in3, K > 3U); MedL2I(in4, K > 4U); MedL2I(in5, K > 5U);
  }
  __ubuf__ uint8_t* ub = GetUbBase();
  __ubuf__ T *inB0 = (__ubuf__ T*)ub, *inB1 = (__ubuf__ T*)(ub + slB), *oT0 = (__ubuf__ T*)(ub + L.oOut0), *oT1 = (__ubuf__ T*)(ub + L.oOut1);
  __ubuf__ int8_t *oQ0 = (__ubuf__ int8_t*)(ub + L.oOut0), *oQ1 = (__ubuf__ int8_t*)(ub + L.oOut1);
  __ubuf__ float *sum = (__ubuf__ float*)(ub + L.oSum), *work = (__ubuf__ float*)(ub + L.oWork), *aux = (__ubuf__ float*)(ub + L.oAux);
  __ubuf__ float *fpW = (__ubuf__ float*)(ub + L.oW), *scB = (__ubuf__ float*)(ub + L.oSc), *part = (__ubuf__ float*)(ub + L.oPart), *red = (__ubuf__ float*)(ub + L.oRed);
  __ubuf__ uint16_t* mBuf = (__ubuf__ uint16_t*)(ub + L.oMask);
  event_t eVS = static_cast<event_t>(0), ePf = static_cast<event_t>(2), eW = static_cast<event_t>(3), eMk = static_cast<event_t>(4);
  event_t eO0 = static_cast<event_t>(4), eO1 = static_cast<event_t>(5), eSc = static_cast<event_t>(6), eQ1 = static_cast<event_t>(7);
  const uint32_t fRows = (uint32_t)MinU64(batchRows, end - begin), wRB = (uint32_t)(hidden * sizeof(T));
  const uint64_t fBase = begin * hidden;
  MediumLoad2DT<T>(inB0, in0, fBase, fRows, hidden, aIn, rPad, gap); set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  MediumLoad2DT<T>(inB1, in1, fBase, fRows, hidden, aIn, rPad, gap); set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  copy_gm_to_ubuf_align_b16((__ubuf__ void*)oT0, (__gm__ void*)gamma, 0, (uint16_t)1, wRB, (uint8_t)0, rPad, 0U, 0U);
  copy_gm_to_ubuf_align_b16((__ubuf__ void*)(oT0 + c16), (__gm__ void*)smooth1, 0, (uint16_t)1, wRB, (uint8_t)0, rPad, 0U, 0U);
  copy_gm_to_ubuf_align_b16((__ubuf__ void*)(oT0 + 2U * c16), (__gm__ void*)smooth2, 0, (uint16_t)1, wRB, (uint8_t)0, rPad, 0U, 0U);
  set_flag(PIPE_MTE2, PIPE_V, eW);
  if (usePack) MediumBuildPackMask(mBuf, L.maskBytes, batchRows, st, hidden);
  uint32_t ring = 0U, scN = 0U;
  bool oL0 = false, oL1 = false, oLQ1 = false, pfO1 = false, aOut = false, aQ = false;
  uint64_t scR0 = begin, yPinEnd = end; GM_ADDR yDis = y;
  for (uint64_t row = begin; row < end; row += batchRows) {
    const uint32_t rows = (uint32_t)MinU64(batchRows, end - row), n = rows * st;
    const uint64_t cBase = row * hidden, nRow = row + batchRows, nBase = nRow * hidden;
    const bool hasN = nRow < end;
    const uint32_t nRows = hasN ? (uint32_t)MinU64(batchRows, end - nRow) : 0U;
    set_mask_count(); set_vector_mask(0ULL, (uint64_t)n);
#pragma clang loop unroll(disable)
    for (uint32_t i = (row == begin) ? 0U : 1U; i < K; ++i) {
      const bool inPl = (i == 1U) && ((K & 1U) == 0U);
      const bool toAux = (!inPl) && ((((K - 1U) - i) & 1U) != 0U);
      if (pfO1 && i == 2U) {
        pipe_barrier(PIPE_V); wait_flag(PIPE_MTE2, PIPE_V, ePf);
        VConvTToF32<T>(work, oT1, 1); pipe_barrier(PIPE_V);
        vadd(toAux ? aux : sum, toAux ? sum : aux, work, 1, 1, 1, 1, 8, 8, 8); continue;
      }
      const uint32_t sl = ring; ring ^= 1U; event_t sE = static_cast<event_t>(sl);
      __ubuf__ T* inSl = (sl == 0U) ? inB0 : inB1;
      wait_flag(PIPE_MTE2, PIPE_V, sE);
      if (__builtin_expect(gap != 0U && row == begin && i < 2U, 0)) {
        set_mask_norm(); set_vector_mask(0ULL, (1ULL << (st - c16)) - 1ULL);
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < batchRows; ++r) vector_dup((__ubuf__ uint16_t*)inSl + r * st + c16, (uint16_t)0, 1, 1, 1, 8, 0);
        set_mask_count(); set_vector_mask(0ULL, (uint64_t)n); pipe_barrier(PIPE_V);
      }
      if (i > 1U) pipe_barrier(PIPE_V);
      VConvTToF32<T>((i == 0U) ? sum : work, inSl, 1);
      const uint32_t nI = (pfO1 && i == 1U) ? 4U : (i + 2U);
      if (nI < K || hasN) {
        set_flag(PIPE_V, PIPE_MTE2, sE); wait_flag(PIPE_V, PIPE_MTE2, sE);
        MediumLoad2DT<T>(inSl, SelectInPtr<T>((nI < K) ? nI : (nI - K), in0, in1, in2, in3, in4, in5), (nI < K) ? cBase : nBase, (nI < K) ? rows : nRows, hidden, aIn, rPad, gap);
        set_flag(PIPE_MTE2, PIPE_V, sE);
      }
      if (i != 0U) {
        pipe_barrier(PIPE_V);
        vadd(toAux ? aux : sum, (inPl || toAux) ? sum : aux, work, 1, 1, 1, 1, 8, 8, 8);
      }
    }
    pfO1 = false; pipe_barrier(PIPE_V);
    vmul(work, sum, sum, 1, 1, 1, 1, 8, 8, 8);
    if (__builtin_expect(row == begin, 0)) {
      aOut = (!usePack) && ((((uint64_t)x | (uint64_t)y) & 31ULL) == 0ULL);
      aQ = ((hidden & 31U) == 0U) && ((((uint64_t)y1 | (uint64_t)y2) & 31ULL) == 0ULL);
      if (__builtin_expect(useL2, 0)) {
        scale1 = MedL2(scale1); scale2 = MedL2(scale2);
        const uint64_t oCap = (l2Cap > (1ULL << 18)) ? (l2Cap - (1ULL << 18)) : l2Cap;
        if (3ULL * inB > oCap) {
          if (2ULL * inB < oCap) {
            const uint64_t remB = oCap - 2ULL * inB;
            if (aOut && gap == 0U && (((uint64_t)hidden * sizeof(T)) & 511ULL) == 0ULL && (((uint64_t)y) & 511ULL) == 0ULL) {
              const uint64_t rL = remB >> 9, iL = inB >> 9;
              yPinEnd = begin + ((end * rL) / iL) - ((begin * rL) / iL); yDis = MedL2(y);
            } else { y = MedL2(y); yDis = y; }
          } else { x = MedL2(x); y = MedL2(y); yDis = y; if (inB > oCap) { y1 = MedL2(y1); y2 = MedL2(y2); } }
        }
      }
    }
    pipe_barrier(PIPE_V);
    const bool sub16 = RawBatchedCascade2D(part, work, aux, rows, st, hidden), vf4 = sub16 && ((hidden & 15U) >= 4U);
    if (vf4) {
      const uint32_t sOff = hidden & ~15U; set_mask_norm(); set_vector_mask(0ULL, 0xFULL);
#pragma clang loop unroll(disable)
      for (uint32_t r = 0U; r < rows; ++r) vadd(part + r * 16U, part + r * 16U, work + r * st + sOff, 1, 1, 1, 1, 2, 2, 2);
      pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_S, eVS);
    if (__builtin_expect(row == begin, 0)) {
      wait_flag(PIPE_MTE2, PIPE_V, eW); set_mask_count(); set_vector_mask(0ULL, (uint64_t)c16);
#pragma clang loop unroll(disable)
      for (uint32_t k = 0U; k < 3U; ++k) VConvTToF32<T>(fpW + k * wSt, oT0 + k * c16, 1);
      if (gap != 0U) {
        pipe_barrier(PIPE_V); set_mask_norm(); set_vector_mask(0ULL, (1ULL << (st - c16)) - 1ULL);
#pragma clang loop unroll(disable)
        for (uint32_t k = 0U; k < 3U; ++k) vector_dup(fpW + k * wSt + c16, 0.0f, 1, 1, 1, 8, 0);
      }
      pipe_barrier(PIPE_V);
    }
    if (oL0) { wait_flag(PIPE_MTE3, PIPE_V, eO0); oL0 = false; }
    if (oLQ1) { wait_flag(PIPE_MTE3, PIPE_V, eQ1); oLQ1 = false; }
    const uint32_t fH = rows - ((rows + 3U) >> 2), n1 = fH * st, n2 = n - n1;
    __ubuf__ T* const xBuf = usePack ? (__ubuf__ T*)aux : oT0;
    if (fH != 0U) { set_mask_count(); set_vector_mask(0ULL, (uint64_t)n1); VConvF32ToTRint<T>(xBuf, sum, 1); }
    wait_flag(PIPE_V, PIPE_S, eVS);
    __ubuf__ float *const aBuf = red, *const yBuf = red + 64U; bool allN = true;
#pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) {
      const float t = RawExactReduce16Scalar(part, work, r, st, hidden, sub16, vf4);
      const float a = (isPow2H ? (t * invHidden) : (t / hiddenFloat)) + epsilon;
      SharedFloatBits b; b.f = a;
      if (__builtin_expect((b.u - 0x01000000U) < 0x7e000000U, 1)) aBuf[r] = a; else allN = false;
    }
    if (__builtin_expect(allN, 1)) {
      set_flag(PIPE_S, PIPE_V, eVS); wait_flag(PIPE_S, PIPE_V, eVS);
      set_mask_norm(); set_vector_mask(0ULL, (1ULL << rows) - 1ULL); vsqrt(yBuf, aBuf, 1, 1, 1, 8, 8); set_flag(PIPE_V, PIPE_S, eVS);
    }
    set_mask_count(); set_vector_mask(0ULL, (uint64_t)n2); VConvF32ToTRint<T>(xBuf + n1, sum + n1, 1); pipe_barrier(PIPE_V);
    if (usePack) { if (row == begin) wait_flag(PIPE_S, PIPE_V, eMk); RawPackU16(oT0, aux, mBuf, n); pipe_barrier(PIPE_V); }
    MediumStoreT2D<T>((__gm__ T*)x, cBase, oT0, rows, hidden, aOut, eO0); oL0 = true;
    if (__builtin_expect(allN, 1)) {
      wait_flag(PIPE_V, PIPE_S, eVS); set_mask_count(); set_vector_mask(0ULL, (uint64_t)st);
#pragma clang loop unroll(disable)
      for (uint32_t r = 0U; r < rows; ++r) {
        const float rs = 1.0f / FastExactRootNormal(aBuf[r], yBuf[r]);
        vmuls(aux + r * st, sum + r * st, static_cast<float>(rs), 1, 1, 1, 8, 8);
      }
    } else { RawMediumStage2SlowFixup(sum, part, work, rows, st, hidden, hiddenFloat, invHidden, epsilon, sub16, vf4); }
    pipe_barrier(PIPE_V);
    __ubuf__ float* const nSrc = allN ? aux : sum;
#pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) vmul(sum + r * st, nSrc + r * st, fpW, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
    for (uint32_t ln = 0U; ln < 2U; ++ln) {
      set_mask_count(); set_vector_mask(0ULL, (uint64_t)st);
      __ubuf__ float* wLP = fpW + (ln + 1U) * wSt;
#pragma clang loop unroll(disable)
      for (uint32_t r = 0U; r < rows; ++r) vmul(work + r * st, sum + r * st, wLP, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V); set_vector_mask(0ULL, (uint64_t)n); vabs(aux, work, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      RawBatchedReduceMax2D(red, part, aux, rows, st, hidden); set_flag(PIPE_V, PIPE_S, eVS);
      if (ln == 0U) {
        if (oL1) { wait_flag(PIPE_MTE3, PIPE_V, eO1); oL1 = false; }
        if (usePack) {
          pipe_barrier(PIPE_V); set_mask_count(); set_vector_mask(0ULL, (uint64_t)n);
          VConvF32ToTRint<T>((__ubuf__ T*)aux, sum, 1); pipe_barrier(PIPE_V); RawPackU16(oT1, aux, mBuf, n); pipe_barrier(PIPE_V);
        } else { set_mask_count(); set_vector_mask(0ULL, (uint64_t)n); VConvF32ToTRint<T>(oT1, sum, 1); }
        const bool prefY = usePref && hasN;
        if (__builtin_expect(row < yPinEnd && row + rows > yPinEnd, 0)) {
          const uint32_t r0 = (uint32_t)(yPinEnd - row);
          set_flag(PIPE_V, PIPE_MTE3, eO1); wait_flag(PIPE_V, PIPE_MTE3, eO1);
          copy_ubuf_to_gm((__gm__ void*)((__gm__ T*)y + cBase), (__ubuf__ void*)oT1, 0, 1, (uint16_t)((r0 * hidden) >> 4), 0, 0);
          copy_ubuf_to_gm((__gm__ void*)((__gm__ T*)yDis + cBase + (uint64_t)r0 * hidden), (__ubuf__ void*)(oT1 + r0 * st), 0, 1, (uint16_t)(((rows - r0) * hidden) >> 4), 0, 0);
          set_flag(PIPE_MTE3, PIPE_V, eO1); oL1 = true;
        } else {
          MediumStoreT2D<T>((__gm__ T*)((row < yPinEnd) ? y : yDis), cBase, oT1, rows, hidden, aOut, eO1, prefY);
          if (prefY) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, eO1); MediumLoad2DT<T>(oT1, in2, nBase, nRows, hidden, aIn, rPad, 0U);
            set_flag(PIPE_MTE2, PIPE_V, ePf); pfO1 = true;
          } else { oL1 = true; }
        }
      } else if (hasN) {
        const uint32_t sl = ring; ring ^= 1U; event_t sE = static_cast<event_t>(sl);
        __ubuf__ T* inSl = (sl == 0U) ? inB0 : inB1;
        wait_flag(PIPE_MTE2, PIPE_V, sE); set_mask_count(); set_vector_mask(0ULL, (uint64_t)(nRows * st)); VConvTToF32<T>(sum, inSl, 1);
        const uint64_t n2R = nRow + batchRows; const bool lCN = usePref ? (K > 3U) : (K > 2U);
        if (lCN || n2R < end) {
          set_flag(PIPE_V, PIPE_MTE2, sE); wait_flag(PIPE_V, PIPE_MTE2, sE);
          MediumLoad2DT<T>(inSl, lCN ? (usePref ? in3 : in2) : in0, lCN ? nBase : (n2R * hidden), lCN ? nRows : (uint32_t)MinU64(batchRows, end - n2R), hidden, aIn, rPad, gap);
          set_flag(PIPE_MTE2, PIPE_V, sE);
        }
      }
      wait_flag(PIPE_V, PIPE_S, eVS);
      bool allF = true; const uint32_t scOff = ln * L.scMax + scN;
      set_mask_count(); set_vector_mask(0ULL, (uint64_t)st);
      if (__builtin_expect(rows == 4U, 1)) {
        const float m0 = isMax4 ? MediumMax4(part)       : red[0U];
        SharedFloatBits bm0; bm0.f = m0; const bool f0 = (bm0.u >= 0x07800000U && bm0.u < 0x7b800000U);
        const float ti0 = f0 ? (254.0f / m0) : 0.0f;
        if (__builtin_expect(f0, 1)) vmuls(aux, work, static_cast<float>(ti0), 1, 1, 1, 8, 8);
        const float m1 = isMax4 ? MediumMax4(part + 8U)  : red[1U];
        SharedFloatBits bm1; bm1.f = m1; const bool f1 = (bm1.u >= 0x07800000U && bm1.u < 0x7b800000U);
        const float ti1 = f1 ? (254.0f / m1) : 0.0f;
        if (__builtin_expect(f0 && f1, 1)) vmuls(aux + st, work + st, static_cast<float>(ti1), 1, 1, 1, 8, 8);
        const float m2 = isMax4 ? MediumMax4(part + 16U) : red[2U];
        SharedFloatBits bm2; bm2.f = m2; const bool f2 = (bm2.u >= 0x07800000U && bm2.u < 0x7b800000U);
        const float ti2 = f2 ? (254.0f / m2) : 0.0f;
        if (__builtin_expect(f0 && f1 && f2, 1)) vmuls(aux + 2U * st, work + 2U * st, static_cast<float>(ti2), 1, 1, 1, 8, 8);
        const float m3 = isMax4 ? MediumMax4(part + 24U) : red[3U];
        SharedFloatBits bm3; bm3.f = m3; const bool f3 = (bm3.u >= 0x07800000U && bm3.u < 0x7b800000U);
        const float ti3 = f3 ? (254.0f / m3) : 0.0f;
        allF = f0 && f1 && f2 && f3;
        if (__builtin_expect(allF, 1)) {
          vmuls(aux + 3U * st, work + 3U * st, static_cast<float>(ti3), 1, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
          set_vector_mask(0ULL, (uint64_t)n);
          vconv_f322f32r(aux, aux, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
          const float s0 = m0 / 127.0f, s1 = m1 / 127.0f, s2 = m2 / 127.0f, s3 = m3 / 127.0f;
          scB[scOff] = s0; scB[scOff + 1U] = s1; scB[scOff + 2U] = s2; scB[scOff + 3U] = s3;
          SharedFloatBits b0, b1, b2, b3;
          b0.f = s0; b0.u &= 0xffffff00U; b1.f = s1; b1.u &= 0xffffff00U;
          b2.f = s2; b2.u &= 0xffffff00U; b3.f = s3; b3.u &= 0xffffff00U;
          const float h0 = -0.5f * b0.f, h1 = -0.5f * b1.f, h2 = -0.5f * b2.f, h3 = -0.5f * b3.f;
          const float l0 = -0.5f * (s0 - b0.f), l1 = -0.5f * (s1 - b1.f), l2 = -0.5f * (s2 - b2.f), l3 = -0.5f * (s3 - b3.f);
          set_vector_mask(0ULL, (uint64_t)st);
          vaxpy(work,           aux,           static_cast<float>(h0), 1, 1, 1, 8, 8);
          vaxpy(work + st,      aux + st,      static_cast<float>(h1), 1, 1, 1, 8, 8);
          vaxpy(work + 2U * st, aux + 2U * st, static_cast<float>(h2), 1, 1, 1, 8, 8);
          vaxpy(work + 3U * st, aux + 3U * st, static_cast<float>(h3), 1, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
          vaxpy(work,           aux,           static_cast<float>(l0), 1, 1, 1, 8, 8);
          vaxpy(work + st,      aux + st,      static_cast<float>(l1), 1, 1, 1, 8, 8);
          vaxpy(work + 2U * st, aux + 2U * st, static_cast<float>(l2), 1, 1, 1, 8, 8);
          vaxpy(work + 3U * st, aux + 3U * st, static_cast<float>(l3), 1, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
          vaxpy(aux,           work,           static_cast<float>(ti0), 1, 1, 1, 8, 8);
          vaxpy(aux + st,      work + st,      static_cast<float>(ti1), 1, 1, 1, 8, 8);
          vaxpy(aux + 2U * st, work + 2U * st, static_cast<float>(ti2), 1, 1, 1, 8, 8);
          vaxpy(aux + 3U * st, work + 3U * st, static_cast<float>(ti3), 1, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
        } else {
          scB[scOff] = m0 / 127.0f; scB[scOff + 1U] = m1 / 127.0f;
          scB[scOff + 2U] = m2 / 127.0f; scB[scOff + 3U] = m3 / 127.0f;
        }
      } else {
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
          const float s = (isMax4 ? MediumMax4(part + (r << 3)) : red[r]) / 127.0f;
          scB[scOff + r] = s;
          if (__builtin_expect(IsFastQuantVal(s), 1)) {
            const float ti = 2.0f / s;
            red[32U + r] = ti;
            if (__builtin_expect(allF, 1)) vmuls(aux + r * st, work + r * st, static_cast<float>(ti), 1, 1, 1, 8, 8);
          } else { allF = false; }
        }
        if (__builtin_expect(allF, 1)) {
          pipe_barrier(PIPE_V);
          set_vector_mask(0ULL, (uint64_t)n);
          vconv_f322f32r(aux, aux, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
          set_vector_mask(0ULL, (uint64_t)st);
#pragma clang loop unroll(disable)
          for (uint32_t p = 0U; p < 2U; ++p) {
#pragma clang loop unroll(disable)
            for (uint32_t r = 0U; r < rows; ++r) {
              const float s = scB[scOff + r]; SharedFloatBits b; b.f = s; b.u &= 0xffffff00U;
              const float c = (p == 0U) ? (-0.5f * b.f) : (-0.5f * (s - b.f));
              vaxpy(work + r * st, aux + r * st, static_cast<float>(c), 1, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
          }
#pragma clang loop unroll(disable)
          for (uint32_t r = 0U; r < rows; ++r) vaxpy(aux + r * st, work + r * st, static_cast<float>(red[32U + r]), 1, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
        }
      }
      if (__builtin_expect(allF, 1)) {
        set_vector_mask(0ULL, (uint64_t)n);
        vconv_f322f16o((__ubuf__ half*)work, aux, 1, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        vmuls((__ubuf__ half*)aux, (__ubuf__ half*)work, static_cast<half>(0.5f), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      } else {
        set_flag(PIPE_V, PIPE_S, eVS); wait_flag(PIPE_V, PIPE_S, eVS);
        RawFallbackQuantPtr((uint64_t)aux, (uint64_t)work, (uint64_t)(scB + scOff), (uint64_t)rows | ((uint64_t)st << 32));
        set_flag(PIPE_S, PIPE_V, eVS); wait_flag(PIPE_S, PIPE_V, eVS);
      }
      const bool q1T0 = (ln == 1U) && usePref;
      if (ln == 0U) { if (oL0) { wait_flag(PIPE_MTE3, PIPE_V, eO0); oL0 = false; } }
      else if (!q1T0) { if (oL1) { wait_flag(PIPE_MTE3, PIPE_V, eO1); oL1 = false; } }
      event_t qE = (ln == 0U) ? eO0 : (q1T0 ? eQ1 : eO1);
      __ubuf__ int8_t* outQ = (ln == 0U) ? oQ0 : (q1T0 ? (oQ0 + qOB) : oQ1);
      __gm__ int8_t* qDst = (__gm__ int8_t*)((ln == 0U) ? y1 : y2);
      if (usePack) {
        RawPackU16(work, aux, mBuf, n); pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, (uint64_t)(rows * hidden));
        vconv_f162s8(outQ, (__ubuf__ half*)work, 1, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, qE); wait_flag(PIPE_V, PIPE_MTE3, qE);
        copy_ubuf_to_gm_align_b8((__gm__ void*)(qDst + cBase), (__ubuf__ void*)outQ, 0, (uint16_t)1, (uint32_t)(rows * hidden), (uint8_t)0, (uint8_t)0, 0U, 0U);
      } else {
        set_mask_count();
        if (st == qS) { set_vector_mask(0ULL, (uint64_t)n); vconv_f162s8(outQ, (__ubuf__ half*)aux, 1, 1, 1, 4, 8); }
        else { set_vector_mask(0ULL, (uint64_t)hidden);
#pragma clang loop unroll(disable)
          for (uint32_t r = 0U; r < rows; ++r) vconv_f162s8(outQ + r * qS, (__ubuf__ half*)aux + r * st, 1, 1, 1, 4, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, qE); wait_flag(PIPE_V, PIPE_MTE3, qE);
        Store2DQ(qDst, cBase, outQ, rows, hidden, aQ);
      }
      set_flag(PIPE_MTE3, PIPE_V, qE);
      if (ln == 0U) oL0 = true; else if (q1T0) oLQ1 = true; else oL1 = true;
      if (usePack) pipe_barrier(PIPE_V);
    }
    scN += rows;
    if (scN + batchRows > L.scMax || !hasN) {
      set_flag(PIPE_S, PIPE_MTE3, eSc); wait_flag(PIPE_S, PIPE_MTE3, eSc);
      StoreScales2Lanes((__gm__ float*)scale1, (__gm__ float*)scale2, scR0, scB, L.scMax, scN);
      if (hasN) { set_flag(PIPE_MTE3, PIPE_V, eSc); wait_flag(PIPE_MTE3, PIPE_V, eSc); set_flag(PIPE_V, PIPE_S, eVS); wait_flag(PIPE_V, PIPE_S, eVS); scR0 = row + rows; scN = 0U; }
    }
  }
  if (oL0) wait_flag(PIPE_MTE3, PIPE_V, eO0);
  if (oL1) wait_flag(PIPE_MTE3, PIPE_V, eO1);
  if (oLQ1) wait_flag(PIPE_MTE3, PIPE_V, eQ1);
  set_mask_norm(); RestoreFullMask(); pipe_barrier(PIPE_ALL);
  return true;
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RawStreamLoadF32(__ubuf__ float* d, __ubuf__ T* b, __gm__ T* s, uint64_t o, uint32_t l, uint32_t a)
{
  uint32_t c16=(l+15U)&~15U; event_t e0=static_cast<event_t>(0);
  if (l<a) { set_mask_norm(); RestoreFullMask(); vector_dup(d,0.0f,(uint8_t)(a>>6),1,1,8,0); pipe_barrier(PIPE_V); }
  copy_gm_to_ubuf_align_b16((__ubuf__ void*)b,(__gm__ void*)(s+o),0,(uint16_t)1,l*2U,(uint8_t)0,(uint8_t)(c16-l),0U,0U);
  set_flag(PIPE_MTE2,PIPE_V,e0); wait_flag(PIPE_MTE2,PIPE_V,e0);
  set_mask_count(); set_vector_mask(0ULL,(uint64_t)c16); VConvTToF32<T>(d,b,1);
  set_mask_norm(); RestoreFullMask(); pipe_barrier(PIPE_V);
  set_flag(PIPE_V,PIPE_MTE2,e0); wait_flag(PIPE_V,PIPE_MTE2,e0);
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void RawStreamSumChunk(__ubuf__ float* x, __ubuf__ float* t, __ubuf__ T* b, __gm__ T* i0, __gm__ T* i1, __gm__ T* i2, __gm__ T* i3, __gm__ T* i4, __gm__ T* i5, uint32_t K, uint64_t o, uint32_t l, uint32_t a)
{
  RawStreamLoadF32<T>(x,b,i0,o,l,a);
#pragma clang loop unroll(disable)
  for (uint32_t i=1U; i<K; ++i) { RawStreamLoadF32<T>(t,b,SelectInPtr<T>(i,i0,i1,i2,i3,i4,i5),o,l,a); vadd(x,x,t,(uint8_t)(a>>6),1,1,1,8,8,8); pipe_barrier(PIPE_V); }
}
template <typename T>
__aicore__ __attribute__((always_inline)) inline void RawStreamStoreT(__gm__ T* d, uint64_t o, __ubuf__ T* b, __ubuf__ float* x, uint32_t l)
{
  event_t e0=static_cast<event_t>(0);
  set_mask_count(); set_vector_mask(0ULL,(uint64_t)l); VConvF32ToTRint<T>(b,x,1); set_mask_norm(); RestoreFullMask();
  set_flag(PIPE_V,PIPE_MTE3,e0); wait_flag(PIPE_V,PIPE_MTE3,e0);
  copy_ubuf_to_gm_align_b16((__gm__ void*)(d+o),(__ubuf__ void*)b,0,(uint16_t)1,l*2U,(uint8_t)0,(uint8_t)0,0U,0U);
  set_flag(PIPE_MTE3,PIPE_V,e0); wait_flag(PIPE_MTE3,PIPE_V,e0);
}
template <typename T>
__aicore__ inline __attribute__((noinline)) void RawStreamFallback(
  GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
  GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
  GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2, GM_ADDR tiling)
{
  auto* td=reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
  uint64_t totalRows=td->rows; uint32_t H=td->hidden, optMask=(td->meta>>8U)&0xFU;
  float invH=td->invHidden, eps=td->epsilon, hF=td->hiddenFloat;
  if (totalRows==0ULL||H==0U) return;
  uint64_t begin=0ULL, end=0ULL; RawRowRange(totalRows,(uint32_t)get_block_idx(),(uint32_t)get_block_num(),begin,end);
  if (begin>=end) return;
  set_ctrl(get_ctrl()&~((3ULL<<6U)|(1ULL<<56U))); set_atomic_none(); set_mov_pad_val(0); set_mask_norm(); RestoreFullMask();
  __gm__ T *i0,*i1,*i2,*i3,*i4,*i5; uint32_t K=2U; uint64_t am=0ULL;
  PackOptionalInputs<T>(x1a,x2,x1b,x1c,x1d,x1e,optMask,i0,i1,i2,i3,i4,i5,K,am);
  __gm__ T *w0=(__gm__ T*)gamma,*w1=(__gm__ T*)smooth1,*w2=(__gm__ T*)smooth2,*sO=(__gm__ T*)x,*nO=(__gm__ T*)y;
  __gm__ int8_t *q0=(__gm__ int8_t*)y1,*q1=(__gm__ int8_t*)y2; __gm__ float *sc0=(__gm__ float*)scale1,*sc1=(__gm__ float*)scale2;
  constexpr uint32_t kC=2048U; __ubuf__ uint8_t* ub=GetUbBase();
  __ubuf__ T *bIn=(__ubuf__ T*)ub,*bOut=(__ubuf__ T*)(ub+4096U); __ubuf__ int8_t* bQ=(__ubuf__ int8_t*)(ub+4096U);
  __ubuf__ float *uX=(__ubuf__ float*)(ub+8192U),*uT=(__ubuf__ float*)(ub+16384U),*uW=(__ubuf__ float*)(ub+24576U),*uA=(__ubuf__ float*)(ub+32768U);
  __ubuf__ float *uCur=(__ubuf__ float*)(ub+40960U),*uTot=(__ubuf__ float*)(ub+41984U),*uRed=(__ubuf__ float*)(ub+42048U),*uSc=(__ubuf__ float*)(ub+42112U);
  event_t e0=static_cast<event_t>(0);
#pragma clang loop unroll(disable)
  for (uint64_t row=begin; row<end; ++row) {
    uint64_t rb=row*(uint64_t)H;
    set_mask_norm(); RestoreFullMask(); vector_dup(uTot,0.0f,1,1,1,8,0); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
    for (uint32_t pos=0U; pos<H; pos+=kC) {
      uint32_t len=(H-pos<kC)?(H-pos):kC, aln=(len+63U)&~63U; uint8_t rep=(uint8_t)(aln>>6);
      RawStreamSumChunk<T>(uX,uT,bIn,i0,i1,i2,i3,i4,i5,K,rb+pos,len,aln); RawStreamStoreT<T>(sO,rb+pos,bOut,uX,len);
      vmul(uW,uX,uX,rep,1,1,1,8,8,8); pipe_barrier(PIPE_V);
      uint32_t f256=len>>8, r256=len&255U;
      if (f256>0U) {
        SetMaskF32(16U); vadd(uCur,uW,uW+16U,(uint8_t)f256,1,1,1,2,32,32); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
        for (uint32_t q=2U; q<16U; ++q) { vadd(uCur,uCur,uW+(q<<4),(uint8_t)f256,1,1,1,2,2,32); pipe_barrier(PIPE_V); }
#pragma clang loop unroll(disable)
        for (uint32_t b=0U; b<f256; ++b) { vadd(uTot,uTot,uCur+(b<<4),1,1,1,1,2,2,2); pipe_barrier(PIPE_V); }
      }
      if (r256>0U) {
        uint32_t tO=f256<<8, n16=(r256+15U)>>4; SetMaskF32(16U);
#pragma clang loop unroll(disable)
        for (uint32_t q=0U; q<n16; ++q) { vadd(uTot,uTot,uW+tO+(q<<4),1,1,1,1,2,2,2); pipe_barrier(PIPE_V); }
      }
      RestoreFullMask();
    }
    set_flag(PIPE_V,PIPE_S,e0); wait_flag(PIPE_V,PIPE_S,e0);
    float sSq=((((uTot[0]+uTot[4])+uTot[8])+uTot[12])+(((uTot[1]+uTot[5])+uTot[9])+uTot[13]))+((((uTot[2]+uTot[6])+uTot[10])+uTot[14])+(((uTot[3]+uTot[7])+uTot[11])+uTot[15]));
    float rstdV=ScalarExactRstdValFallback(sSq,H,hF,invH,eps), mx[2]={0.0f,0.0f}, sc[2]={0.0f,0.0f};
#pragma clang loop unroll(disable)
    for (uint32_t pass=0U; pass<2U; ++pass) {
#pragma clang loop unroll(disable)
      for (uint32_t pos=0U; pos<H; pos+=kC) {
        uint32_t len=(H-pos<kC)?(H-pos):kC, aln=(len+63U)&~63U; uint8_t rep=(uint8_t)(aln>>6);
        RawStreamSumChunk<T>(uX,uT,bIn,i0,i1,i2,i3,i4,i5,K,rb+pos,len,aln);
        vmuls(uX,uX,static_cast<float>(rstdV),rep,1,1,8,8); pipe_barrier(PIPE_V);
        RawStreamLoadF32<T>(uT,bIn,w0,pos,len,aln); vmul(uX,uX,uT,rep,1,1,1,8,8,8); pipe_barrier(PIPE_V);
        if (pass==0U) RawStreamStoreT<T>(nO,rb+pos,bOut,uX,len);
#pragma clang loop unroll(disable)
        for (uint32_t ln=0U; ln<2U; ++ln) {
          RawStreamLoadF32<T>(uT,bIn,ln?w2:w1,pos,len,aln); vmul(uW,uX,uT,rep,1,1,1,8,8,8);
          if (pass==0U) {
            pipe_barrier(PIPE_V); vabs(uW,uW,rep,1,1,8,8); pipe_barrier(PIPE_V);
            bool is4=RawReduceMax1D4(uRed,uW,aln); set_flag(PIPE_V,PIPE_S,e0); wait_flag(PIPE_V,PIPE_S,e0);
            float cm=is4?MediumMax4(uRed):uRed[0]; if (cm>mx[ln]) mx[ln]=cm;
            set_flag(PIPE_S,PIPE_V,e0); wait_flag(PIPE_S,PIPE_V,e0);
          } else {
            set_flag(PIPE_V,PIPE_S,e0); wait_flag(PIPE_V,PIPE_S,e0); uSc[0]=sc[ln];
            RawFallbackQuantPtr((uint64_t)uA,(uint64_t)uW,(uint64_t)uSc,((uint64_t)len<<32)|1ULL);
            set_flag(PIPE_S,PIPE_V,e0); wait_flag(PIPE_S,PIPE_V,e0);
            set_mask_count(); set_vector_mask(0ULL,(uint64_t)len); vconv_f162s8(bQ,(__ubuf__ half*)uA,1,1,1,4,8); set_mask_norm(); RestoreFullMask();
            set_flag(PIPE_V,PIPE_MTE3,e0); wait_flag(PIPE_V,PIPE_MTE3,e0);
            copy_ubuf_to_gm_align_b8((__gm__ void*)((ln?q1:q0)+rb+pos),(__ubuf__ void*)bQ,0,(uint16_t)1,len,(uint8_t)0,(uint8_t)0,0U,0U);
            set_flag(PIPE_MTE3,PIPE_V,e0); wait_flag(PIPE_MTE3,PIPE_V,e0);
          }
        }
      }
      if (pass==0U) {
        for (uint32_t ln=0U; ln<2U; ++ln) {
          if (mx[ln]>=1.0e-28f) { float kI=1.0f/127.0f; SharedFloatBits qb; qb.f=mx[ln]*kI; qb.u&=0xFFFFF000U; sc[ln]=qb.f+(mx[ln]-qb.f*127.0f)*kI; }
          else if (mx[ln]>0.0f) sc[ln]=mx[ln]/127.0f;
        }
        uSc[0]=sc[0]; uSc[8]=sc[1]; set_flag(PIPE_S,PIPE_MTE3,e0); wait_flag(PIPE_S,PIPE_MTE3,e0);
        copy_ubuf_to_gm_align_b32((__gm__ void*)(sc0+row),(__ubuf__ void*)uSc,0,(uint16_t)1,4U,(uint8_t)0,(uint8_t)0,0U,0U);
        copy_ubuf_to_gm_align_b32((__gm__ void*)(sc1+row),(__ubuf__ void*)(uSc+8U),0,(uint16_t)1,4U,(uint8_t)0,(uint8_t)0,0U,0U);
        set_flag(PIPE_MTE3,PIPE_S,e0); wait_flag(PIPE_MTE3,PIPE_S,e0);
      }
    }
  }
  set_mask_norm(); RestoreFullMask(); pipe_barrier(PIPE_ALL);
}

#endif // !ASCENDC_CPU_DEBUG && __NPU_ARCH__ == 2201

} // namespace RawLarge

namespace RawRegimeA {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)

template <typename T>
__aicore__ inline __attribute__((always_inline)) void RegARawVconvInToF32(__ubuf__ float* dst, __ubuf__ T* src, uint8_t rep)
{
    if constexpr (std::is_same<T, half>::value) {
        vconv_f162f32(dst, src, rep, 1, 1, 8, 4);
    } else {
        vconv_bf162f32(dst, src, rep, 1, 1, 8, 4);
    }
}

template <typename T>
__aicore__ inline __attribute__((always_inline)) void RegARawVconvF32ToOutRint(__ubuf__ T* dst, __ubuf__ float* src, uint8_t rep)
{
    if constexpr (std::is_same<T, half>::value) {
        vconv_f322f16r(dst, src, rep, 1, 1, 4, 8);
    } else {
        vconv_f322bf16r(dst, src, rep, 1, 1, 4, 8);
    }
}

template <typename U>
__aicore__ __attribute__((always_inline)) inline __ubuf__ U* UbAt(uintptr_t off)
{
    return reinterpret_cast<__ubuf__ U*>(off);
}
template <typename P>
__aicore__ __attribute__((always_inline)) inline void RawLoadBlks(__ubuf__ P* d, GM_ADDR s, uint16_t b)
{
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(d), reinterpret_cast<__gm__ void*>(s), 0, 1, b, 0, 0);
}
template <typename P>
__aicore__ __attribute__((always_inline)) inline void RawLoadB16(
    __ubuf__ P* d, GM_ADDR s, uint16_t r, uint32_t nb, uint8_t rp, uint32_t dg)
{
    copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ void*>(d), reinterpret_cast<__gm__ void*>(s),
                              0, r, nb, static_cast<uint8_t>(0), rp, 0U, dg);
}
template <typename P>
__aicore__ __attribute__((always_inline)) inline void RawStoreBlks(GM_ADDR d, __ubuf__ P* s, uint16_t b)
{
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(d), reinterpret_cast<__ubuf__ void*>(s), 0, 1, b, 0, 0);
}
template <typename P>
__aicore__ __attribute__((always_inline)) inline void RawStoreB16(
    GM_ADDR d, __ubuf__ P* s, uint16_t r, uint32_t nb, uint32_t sg)
{
    copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ void*>(d), reinterpret_cast<__ubuf__ void*>(s),
                              0, r, nb, static_cast<uint8_t>(0), static_cast<uint8_t>(0), sg, 0U);
}
__aicore__ __attribute__((always_inline)) inline void RawStoreB8(
    GM_ADDR d, __ubuf__ int8_t* s, uint16_t r, uint32_t nb, uint32_t sg)
{
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(d), reinterpret_cast<__ubuf__ void*>(s),
                             0, r, nb, static_cast<uint8_t>(0), static_cast<uint8_t>(0), sg, 0U);
}
__aicore__ __attribute__((always_inline)) inline void RawStoreB32(GM_ADDR d, __ubuf__ float* s, uint32_t nb)
{
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(d), reinterpret_cast<__ubuf__ void*>(s),
                              0, 1, nb, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0U, 0U);
}

// Mode 16/17: Hybrid Zero-Stack PIPE_V Raw CCE (H==1, rows<=16, c02 @ _0 0x00000)
template <typename T>
__aicore__ inline __attribute__((always_inline)) float ScalarH1Load(__ubuf__ const T* ptr, uint32_t idx)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        auto u16 = reinterpret_cast<__ubuf__ const uint16_t*>(ptr);
        SharedFloatBits b;
        b.u = static_cast<uint32_t>(u16[idx]) << 16;
        return b.f;
    } else {
        return static_cast<float>(ptr[idx]);
    }
}

// Key 7: General 1L P1 r0 Sniper for H==1, rows<=16 (any optionalMask 0..15, any epsilon>=0, fp16/bf16)
template <typename T>
__aicore__ inline void RunRawScalarH1(
    GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
    GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    GM_ADDR tiling)
{
    static_assert(sizeof(MultiAddRmsNormDynamicQuantTilingData) == 32U, "1x32B tiling");

    auto rIn      = UbAt<T>(0);          // x1a@0 (32B), x2@128 (+128B = 4-blk srcRepStride -> 1x VConv(2)!)
    auto rW       = UbAt<T>(32);         // 96B (gamma@32, smooth1@64, smooth2@96)
    auto sum      = UbAt<float>(256);    // 256B (BG1)
    auto work     = UbAt<float>(512);    // 256B (BG2, = sum + 64 = +256B = 8-blk dstRepStride!)
    auto aux      = UbAt<float>(768);    // 256B (BG3)
    auto qBuf     = UbAt<float>(1024);   // 256B (BG0)
    auto scBuf    = UbAt<float>(1280);   // 512B (BG1/BG2: scale1@1280, scale2@1536)
    auto outX     = UbAt<T>(1792);       // 32B  (BG3)
    auto outY     = UbAt<T>(1824);       // 32B  (BG3)
    auto outQ     = UbAt<int8_t>(1856);  // 256B (y1@1856, y2@1984 -> zero WAW!)
    auto hBuf     = UbAt<half>(2304);    // 256B (BG1: sign(sum) as half)
    auto hBufOut  = UbAt<half>(2560);    // 512B (BG2/BG3: q1@2560, q2@2816 -> zero WAW!)

    const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
    const bool x12Aligned = (((reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2)) & 31ULL) == 0ULL);
    if (__builtin_expect(x12Aligned, 1)) {
        RawLoadBlks(rIn, x1a, 1);
        RawLoadBlks(rIn + 64, x2, 1);
    } else {
        const uint32_t r2c = static_cast<uint32_t>(tdGm->rows) * 2U;
        RawLoadB16(rIn, x1a, 1, r2c, 0, 0U);
        RawLoadB16(rIn + 64, x2, 1, r2c, 0, 0U);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawLoadB16(rW,      gamma,   1, 2U, 0, 0U);
    RawLoadB16(rW + 16, smooth1, 1, 2U, 0, 0U);

    constexpr float kUnitC  = 1.17549435e-38f;         // 2^-126
    constexpr float kScaleS = 8.5070591730234616e+37f; // 2^+126
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0ULL, 0xffffULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RegARawVconvInToF32<T>(sum, rIn, 2);
    pipe_barrier(PIPE_V);
    vadd(sum, sum, work, 1, 1, 1, 1, 8, 8, 8);

    RawLoadB16(rW + 32, smooth2, 1, 2U, 0, 0U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint32_t rows = static_cast<uint32_t>(tdGm->rows);
    const uint32_t optMask = (tdGm->meta >> 8U) & 0xFU;
    const float eps = tdGm->epsilon;
    pipe_barrier(PIPE_V);

    if (__builtin_expect(optMask != 0U, 0)) {
        const uint32_t r2opt = rows * 2U;
#pragma clang loop unroll(disable)
        for (uint32_t bit = 0U; bit < 4U; ++bit) {
            if ((optMask & (1U << bit)) != 0U) {
                GM_ADDR p = (bit == 0U) ? x1b : (bit == 1U) ? x1c : (bit == 2U) ? x1d : x1e;
                auto rOpt = UbAt<T>(3072U + (bit << 5));
                RawLoadB16(rOpt, p, 1, r2opt, 0, 0U);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                RegARawVconvInToF32<T>(work, rOpt, 1);
                pipe_barrier(PIPE_V);
                vadd(sum, sum, work, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
    }

    RegARawVconvF32ToOutRint<T>(outX, sum, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint32_t r2 = rows * 2U;
    const uint32_t r4 = rows * 4U;

    if constexpr (std::is_same<T, half>::value) {
        vmul(work, sum, sum, 1, 1, 1, 1, 8, 8, 8);
        vmins(qBuf, sum, static_cast<float>(kUnitC), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vadds(work, work, static_cast<float>(eps), 1, 1, 1, 8, 8);
        vmaxs(qBuf, qBuf, static_cast<float>(-kUnitC), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vsqrt(work, work, 1, 1, 1, 8, 8);
        vmuls(qBuf, qBuf, static_cast<float>(kScaleS), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (__builtin_expect(eps == 0.0f, 0)) {
            vmaxs(work, work, static_cast<float>(kUnitC), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        vdiv(aux, sum, work, 1, 1, 1, 1, 8, 8, 8);
        vconv_f322f16r(hBuf, qBuf, 1, 1, 1, 4, 8);

        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStoreB16(x, outX, 1, r2, 0U);

        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        constexpr float kInv127 = 1.0f / 127.0f;
        const float gVal = ScalarH1Load<T>(rW, 0U);
        const float gs1  = gVal * ScalarH1Load<T>(rW, 16U);
        const float gs2  = gVal * ScalarH1Load<T>(rW, 32U);
        SharedFloatBits g1b; g1b.f = gs1;
        SharedFloatBits g2b; g2b.f = gs2;
        const uint32_t a1 = g1b.u & 0x7fffffffU;
        const uint32_t a2 = g2b.u & 0x7fffffffU;
        SharedFloatBits abs1; abs1.u = a1;
        SharedFloatBits abs2; abs2.u = a2;
        const float absGs1Inv127 = abs1.f * kInv127;
        const float absGs2Inv127 = abs2.f * kInv127;
        SharedFloatBits q1f; q1f.u = a1 ? (0x42fe0000U | (g1b.u ^ a1)) : 0U;
        SharedFloatBits q2f; q2f.u = a2 ? (0x42fe0000U | (g2b.u ^ a2)) : 0U;
        pipe_barrier(PIPE_V);

        vmuls(sum,           aux,  static_cast<float>(gVal), 1, 1, 1, 8, 8);
        vabs(work,           aux,  1, 1, 1, 8, 8);
        vmuls(hBufOut,       hBuf, static_cast<half>(q1f.f), 1, 1, 1, 8, 8);
        vmuls(hBufOut + 128, hBuf, static_cast<half>(q2f.f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        RegARawVconvF32ToOutRint<T>(outY, sum, 1);
        vmuls(scBuf,      work, static_cast<float>(absGs1Inv127), 1, 1, 1, 8, 8);
        vmuls(scBuf + 64, work, static_cast<float>(absGs2Inv127), 1, 1, 1, 8, 8);
        vconv_f162s8z(outQ, hBufOut, 2, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    } else {
        (void)hBuf; (void)hBufOut;
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        RawStoreB16(x, outX, 1, r2, 0U);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const float gVal   = ScalarH1Load<T>(rW, 0U);
        const float sm1Val = ScalarH1Load<T>(rW, 16U);
        const float sm2Val = ScalarH1Load<T>(rW, 32U);
        constexpr float kInv127 = 1.0f / 127.0f;

        if (__builtin_expect(eps > 0.0f, 1)) {
            vmul(work, sum, sum, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(work, work, static_cast<float>(eps), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vsqrt(work, work, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(aux, sum, work, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t i = 0U; i < rows; ++i) {
                const float sv = sum[i];
                aux[i] = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        vmuls(sum, aux, static_cast<float>(gVal), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        RegARawVconvF32ToOutRint<T>(outY, sum, 1);
        vmuls(qBuf, sum, static_cast<float>(sm1Val), 1, 1, 1, 8, 8);
        vmuls(aux,  sum, static_cast<float>(sm2Val), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vabs(work, qBuf, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(scBuf, work, static_cast<float>(kInv127), 1, 1, 1, 8, 8);
        vabs(work, aux, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(scBuf + 64, work, static_cast<float>(kInv127), 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        for (uint32_t i = 0U; i < rows; ++i) {
            const float q1 = qBuf[i];
            const float q2 = aux[i];
            outQ[i]        = (q1 > 0.0f) ? static_cast<int8_t>(127) : ((q1 < 0.0f) ? static_cast<int8_t>(-127) : static_cast<int8_t>(0));
            outQ[128U + i] = (q2 > 0.0f) ? static_cast<int8_t>(127) : ((q2 < 0.0f) ? static_cast<int8_t>(-127) : static_cast<int8_t>(0));
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    }
    RawStoreB16(y, outY, 1, r2, 0U);
    RawStoreB32(scale1, scBuf, r4);
    RawStoreB32(scale2, scBuf + 64, r4);
    RawStoreB8(y1, outQ, 1, rows, 0U);
    RawStoreB8(y2, outQ + 128, 1, rows, 0U);
    pipe_barrier(PIPE_ALL);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline float ScalarNr3InvSqrt(float a)
{
    SharedFloatBits ab; ab.f = a;
    if (__builtin_expect(ab.u == 0U || ab.u >= 0x80000000U, 0)) {
        return 0.0f;
    }
    if constexpr (std::is_same<T, half>::value) {
        SharedFloatBits r; r.u = 0x5f375a86U - (ab.u >> 1);
        float ry = r.f; const float ha = 0.5f * a;
        ry = ry * (1.5f - (ha * ry) * ry);
        ry = ry * (1.5f - (ha * ry) * ry);
        return ry * (1.5f - (ha * ry) * ry);
    } else {
        if (__builtin_expect(ab.u >= 0x01000000U && ab.u < 0x7e000000U, 1)) {
            SharedFloatBits r; r.u = 0x5f375a86U - (ab.u >> 1);
            float ry = r.f; const float ha = 0.5f * a;
            ry = ry * (1.5f - (ha * ry) * ry);
            ry = ry * (1.5f - (ha * ry) * ry);
            return ry * (1.5f - (ha * ry) * ry);
        }
        if (ab.u < 0x01000000U) {
            const float aAdj = a * 18446744073709551616.0f;
            SharedFloatBits r; r.f = aAdj; r.u = 0x5f375a86U - (r.u >> 1);
            float ry = r.f; const float ha = 0.5f * aAdj;
            ry = ry * (1.5f - (ha * ry) * ry);
            ry = ry * (1.5f - (ha * ry) * ry);
            return ry * (1.5f - (ha * ry) * ry) * 4294967296.0f;
        }
        if (ab.u < 0x7f800000U) {
            const float aAdj = a * 5.421010862427522e-20f;
            SharedFloatBits r; r.f = aAdj; r.u = 0x5f375a86U - (r.u >> 1);
            float ry = r.f; const float ha = 0.5f * aAdj;
            ry = ry * (1.5f - (ha * ry) * ry);
            ry = ry * (1.5f - (ha * ry) * ry);
            return ry * (1.5f - (ha * ry) * ry) * 2.3283064365386963e-10f;
        }
        return 0.0f;
    }
}

__aicore__ __attribute__((noinline)) inline void RegARawFallbackQuantS8(
    __ubuf__ int8_t* dstQ0, const __ubuf__ float* srcWork, const __ubuf__ float* outSc,
    uint32_t r, uint32_t rp, uint32_t rowElem)
{
    for (uint32_t ln = 0U; ln < 2U; ++ln) {
        const uint32_t lOff = ln * rowElem;
        const uint32_t sOff = ln * 8U;
        for (uint32_t i = 0U; i < r; ++i) {
            const float s = outSc[sOff + i];
            const uint32_t base = lOff + i * rp;
            if (s == 0.0f) {
                for (uint32_t c = 0U; c < rp; ++c) dstQ0[base + c] = static_cast<int8_t>(0);
            } else {
                for (uint32_t c = 0U; c < rp; ++c) {
                    const float val = srcWork[base + c] / s;
                    int32_t qi = 0;
                    if (val == val) {
                        const float cl = (val > 127.0f) ? 127.0f : ((val < -128.0f) ? -128.0f : val);
                        const float av = (cl >= 0.0f) ? cl : -cl;
                        int32_t kv = static_cast<int32_t>(av);
                        const float fv = av - static_cast<float>(kv);
                        if (fv > 0.5f || (fv == 0.5f && (kv & 1) != 0)) ++kv;
                        qi = (cl >= 0.0f) ? kv : -kv;
                    }
                    dstQ0[base + c] = static_cast<int8_t>(qi);
                }
            }
        }
    }
}

// Key 8: General 1L P1 r0 Sniper for B==1, H==64 (any optionalMask 0..15, any epsilon>=0, fp16/bf16, 0 V->S!)
template <typename T>
__aicore__ inline void RunRawShortRow1Vec64(
    GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
    GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    GM_ADDR tiling)
{
    auto rIn      = UbAt<T>(0);          // [0, 768):    x1a@0, x2@128, opt[0..3]@256..640
    auto outX     = rIn;                 // [0, 128)
    auto outY     = rIn + 64;            // [128, 256)
    auto outQ0    = UbAt<int8_t>(512);   // [512, 576)   (BG2)
    auto outQ1    = outQ0 + 64;          // [576, 640)
    auto rW       = UbAt<T>(768);        // [768, 1152): gamma@768, sm1@896, sm2@1024
    auto fp32W    = UbAt<float>(1280);   // [1280, 2048): gamma@BG1, sm1@BG2, sm2@BG3
    auto sum      = UbAt<float>(2048);   // [2048, 2560): sum@BG0, sum+64@BG1
    auto rstdBuf  = UbAt<float>(2560);   // [2560, 2816): BG2
    auto rstdBrc  = UbAt<float>(2816);   // [2816, 3072): BG3
    auto work     = UbAt<float>(3328);   // [3328, 3840): work@BG1, work+64@BG2
    auto aux      = UbAt<float>(3840);   // [3840, 4352): aux@BG3, aux+64@BG0
    auto c127     = UbAt<float>(4352);   // [4352, 4608): BG1
    auto outSc    = UbAt<float>(4608);   // [4608, 4864): BG2
    auto red      = UbAt<float>(4864);   // [4864, 5120): BG3
    auto tmpIn    = UbAt<float>(5120);   // [5120, 6144): BG0/1/2/3

    // Phase 1: Fire required x1a, x2 immediately at Cycle 0 (0 tiling wait!), then read optMask/eps & fire optional + weights!
    const bool x12Aligned = (((reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2)) & 31ULL) == 0ULL);
    if (__builtin_expect(x12Aligned, 1)) {
        RawLoadBlks(rIn,      x1a, 4);
        RawLoadBlks(rIn + 64, x2,  4);
    } else {
        RawLoadB16(rIn,      x1a, 1, 128U, 0, 0U);
        RawLoadB16(rIn + 64, x2,  1, 128U, 0, 0U);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
    const uint32_t optMask = (tdGm->meta >> 8U) & 0xFU;
    const float eps = tdGm->epsilon;
    const uint32_t extraCnt = static_cast<uint32_t>(__builtin_popcount(optMask));
    if (optMask == 15U) {
        const bool optAligned = (((reinterpret_cast<uint64_t>(x1b) | reinterpret_cast<uint64_t>(x1c) |
                                   reinterpret_cast<uint64_t>(x1d) | reinterpret_cast<uint64_t>(x1e)) & 31ULL) == 0ULL);
        if (__builtin_expect(optAligned, 1)) {
            RawLoadBlks(rIn + 128, x1b, 4);
            RawLoadBlks(rIn + 192, x1c, 4);
            RawLoadBlks(rIn + 256, x1d, 4);
            RawLoadBlks(rIn + 320, x1e, 4);
        } else {
#pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < 4U; ++k) {
                GM_ADDR p = (k == 0U) ? x1b : (k == 1U) ? x1c : (k == 2U) ? x1d : x1e;
                RawLoadB16(rIn + 128 + (k << 6), p, 1, 128U, 0, 0U);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    } else if (optMask != 0U) {
        uint32_t slot = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t bit = 0U; bit < 4U; ++bit) {
            if ((optMask & (1U << bit)) != 0U) {
                GM_ADDR p = (bit == 0U) ? x1b : (bit == 1U) ? x1c : (bit == 2U) ? x1d : x1e;
                RawLoadB16(rIn + 128 + ((slot++) << 6), p, 1, 128U, 0, 0U);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    const bool wAligned = (((reinterpret_cast<uint64_t>(gamma) | reinterpret_cast<uint64_t>(smooth1) |
                             reinterpret_cast<uint64_t>(smooth2)) & 31ULL) == 0ULL);
    if (__builtin_expect(wAligned, 1)) {
        RawLoadBlks(rW,       gamma,   4);
        RawLoadBlks(rW + 64,  smooth1, 4);
        RawLoadBlks(rW + 128, smooth2, 4);
    } else {
        RawLoadB16(rW,       gamma,   1, 128U, 0, 0U);
        RawLoadB16(rW + 64,  smooth1, 1, 128U, 0, 0U);
        RawLoadB16(rW + 128, smooth2, 1, 128U, 0, 0U);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    if constexpr (std::is_same<T, half>::value) {
        vector_dup(c127,    1.0f,                  1, 1, 1, 8, 0);
        vector_dup(rstdBuf, static_cast<float>(eps), 1, 1, 1, 8, 0);
        vector_dup(red,     1.0f,                  1, 1, 1, 8, 0);
    } else {
        vector_dup(c127, 127.0f, 1, 1, 1, 8, 0);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RegARawVconvInToF32<T>(sum, rIn, 2);
    pipe_barrier(PIPE_V);
    vadd(sum, sum, sum + 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    if (extraCnt != 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        RegARawVconvInToF32<T>(tmpIn, rIn + 128, static_cast<uint8_t>(extraCnt));
        pipe_barrier(PIPE_V);
#pragma nounroll
        for (uint32_t j = 0U; j < extraCnt; ++j) {
            vadd(sum, sum, tmpIn + (j << 6), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    RegARawVconvF32ToOutRint<T>(outX, sum, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    vmul(work + 64, sum, sum, 1, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RawStoreB16(x, outX, 1, 128U, 0U);

    if constexpr (std::is_same<T, half>::value) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RegARawVconvInToF32<T>(fp32W, rW, 3);
        pipe_barrier(PIPE_V);

        vcadd(red, work + 64, 1, 1, 1, 8, 0);
        vmul(work, sum, fp32W, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vaxpy(rstdBuf, red, static_cast<float>(1.0f / 64.0f), 1, 1, 1, 8, 8);
        vmul(aux, fp32W + 64, work, 2, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);

        vsqrt(red, rstdBuf, 1, 1, 1, 8, 8);
        vabs(sum, aux, 2, 1, 1, 8, 8);
        vmuls(tmpIn, aux, static_cast<float>(127.0f), 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (__builtin_expect(eps == 0.0f, 0)) {
            vmaxs(red, red, static_cast<float>(1.17549435e-38f), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        vdiv(rstdBuf, c127, red, 1, 1, 1, 1, 8, 8, 8);
        vcmax(outSc, sum, 2, 1, 1, 8, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);

        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rstdBrc), reinterpret_cast<__ubuf__ uint32_t*>(rstdBuf), 1, 8, 1);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sum), reinterpret_cast<__ubuf__ uint32_t*>(outSc), 1, 8, 1);
        pipe_barrier(PIPE_V);

        constexpr float kInv127 = 1.0f / 127.0f;
        vmuls(c127, rstdBrc, static_cast<float>(kInv127), 1, 1, 1, 8, 8);
        vmul(work, work, rstdBrc, 1, 1, 1, 0, 8, 8, 0);
        vmaxs(outSc, sum, static_cast<float>(1.4928778255029855e-36f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        RegARawVconvF32ToOutRint<T>(outY, work, 1);
        vmul(red, sum, c127, 1, 1, 1, 0, 8, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        vdiv(aux, tmpIn, outSc, 2, 1, 1, 0, 8, 8, 1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        RawStoreB16(y, outY, 1, 128U, 0U);
        RawStoreB32(scale1, red, 4U);
        RawStoreB32(scale2, red + 8, 4U);
        pipe_barrier(PIPE_V);

        auto halfWork = reinterpret_cast<__ubuf__ half*>(tmpIn + 64);
        vconv_f322f16o(halfWork, aux, 2, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        vconv_f162s8(outQ0, halfWork, 1, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        RawStoreB8(y1, outQ0, 1, 64U, 0U);
        RawStoreB8(y2, outQ1, 1, 64U, 0U);
    } else {
        (void)rstdBuf; (void)rstdBrc;
        pipe_barrier(PIPE_V);
        vcadd(red, work + 64, 1, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RegARawVconvInToF32<T>(fp32W, rW, 3);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        vmuls(work, sum, static_cast<float>(ScalarNr3InvSqrt<T>(red[0] * (1.0f / 64.0f) + eps)), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(sum, work, fp32W, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        RegARawVconvF32ToOutRint<T>(outY, sum, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

        vmul(work, fp32W + 64, sum, 2, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
        vabs(aux, work, 2, 1, 1, 8, 8);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        RawStoreB16(y, outY, 1, 128U, 0U);
        pipe_barrier(PIPE_V);
        vcmax(red, aux, 2, 1, 1, 8, Order_t::ONLY_VALUE); pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(aux), reinterpret_cast<__ubuf__ uint32_t*>(red), 1, 8, 1);
        pipe_barrier(PIPE_V);

        vdiv(outSc, aux, c127, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        RawStoreB32(scale1, outSc, 4U);
        RawStoreB32(scale2, outSc + 8, 4U);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (__builtin_expect(IsFastQuantVal(outSc[0]) && IsFastQuantVal(outSc[8]), 1)) {
            vdiv(aux, work, outSc, 2, 1, 1, 0, 8, 8, 1);
            pipe_barrier(PIPE_V);
            auto halfWork = reinterpret_cast<__ubuf__ half*>(work);
            vconv_f322f16o(halfWork, aux, 2, 1, 1, 4, 8); pipe_barrier(PIPE_V);
            vconv_f162s8(outQ0, halfWork, 1, 1, 1, 4, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        } else {
            RegARawFallbackQuantS8(outQ0, work, outSc, 1U, 64U, 64U);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        }
        RawStoreB8(y1, outQ0, 1, 64U, 0U);
        RawStoreB8(y2, outQ1, 1, 64U, 0U);
    }
    pipe_barrier(PIPE_ALL);
}


__aicore__ __attribute__((always_inline)) inline void RegARawZeroTail(
    __ubuf__ float* dst, uint8_t nRows, uint32_t c16, uint32_t rp, uint8_t sRep)
{
    (void)rp;
    const uint32_t rem64 = c16 & 63U;
    const uint32_t partialBase = c16 & ~63U;
    set_vector_mask(0ULL, ~((1ULL << rem64) - 1ULL));
    vector_dup(dst + partialBase, 0.0f, nRows, 1, 1, sRep, 0);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RegARawStage3PureVec1x(
    uint32_t offW, __ubuf__ float* fp32W, __ubuf__ float* work, __ubuf__ float* aux,
    __ubuf__ float* red, __ubuf__ float* outSc, __ubuf__ int8_t* outQ0,
    GM_ADDR scale1, GM_ADDR scale2, uint64_t scByteOff,
    uint32_t r, uint8_t r8, uint32_t repU, uint32_t rowElem, uint8_t sRep, uint8_t rowRep, uint8_t qAllRep)
{
    // Wave 99C: 100% Original Zero-V->S 1x-Scaled Pure-PIPE_V Dekker (invUp + Mask12 + single vbrcb(6), 0 vmuls(0.5h)!)
    auto scratch3 = UbAt<float>(offW);
    auto v1 = scratch3;
    auto v2 = scratch3 + 16;
    auto v3 = scratch3 + 32;
    auto v0 = scratch3 + 48;
    auto c1 = scratch3 + 64;
    auto mask12Vec = reinterpret_cast<__ubuf__ uint32_t*>(fp32W + 512U); // 256B @ BG0, disjoint from work@BG2 & aux@BG3!

    constexpr float kInv127 = 1.0f / 127.0f;
    constexpr float kTwoInv127 = 2.0f / 127.0f;
    constexpr float kMinSafeScale = 2.3509887e-38f;
    constexpr float kInvUpMul = 1.0000003576278687f; // 1 + 3*2^-23: +3..+6 ULP above vdiv(1,v0), strictly >= exact 1/v0 under [-2,+2] ULP vdiv!
    vector_dup(mask12Vec, static_cast<uint32_t>(0xfffff000U), 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0xffffULL);
    vmuls(outSc, red, static_cast<float>(kInv127), 1, 1, 1, 8, 8);
    vmuls(v0, red, 0.5f, 1, 1, 1, 8, 8);
    vector_dup(c1, 1.0f, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vaxpy(v0, outSc, -64.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vaxpy(v0, outSc, 0.5f,   1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vaxpy(outSc, v0, static_cast<float>(kTwoInv127), 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    pipe_barrier(PIPE_V);

    vmaxs(v0, outSc, static_cast<float>(kMinSafeScale), 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0xffffffffULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(v1),
         reinterpret_cast<__ubuf__ uint16_t*>(outSc),
         reinterpret_cast<__ubuf__ uint16_t*>(mask12Vec), 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xffffULL);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    uint32_t scRowBytes = r * 4U;
    RawStoreB32(scale1 + scByteOff, outSc,     scRowBytes);
    RawStoreB32(scale2 + scByteOff, outSc + 8, scRowBytes);
    if constexpr (!std::is_same<T, half>::value) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        bool allFast = true;
        for (uint32_t i = 0U; i < r; ++i) {
            if (!IsFastQuantVal(outSc[i]) || !IsFastQuantVal(outSc[8U + i])) {
                allFast = false;
                break;
            }
        }
        if (__builtin_expect(!allFast, 0)) {
            RegARawFallbackQuantS8(outQ0, work, outSc, r, repU << 6, rowElem);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            return;
        }
    }
    pipe_barrier(PIPE_V);

    vdiv(v3, c1, v0, 1, 1, 1, 1, 8, 8, 8);
    vsub(v2, outSc, v1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(v3, v3, static_cast<float>(kInvUpMul), 1, 1, 1, 8, 8);
    vmuls(v1, v1, -1.0f, 1, 1, 1, 8, 8);
    vmuls(v2, v2, -1.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    auto brcV1 = fp32W;
    auto brcV2 = fp32W + 128U;
    auto brcV3 = fp32W + 256U;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(fp32W), reinterpret_cast<__ubuf__ uint32_t*>(v1), 1, 8, 6);
    pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
    for (uint32_t h = 0U; h < repU; ++h) {
        const uint32_t hOff = h << 6;
        vmul(aux + hOff,           work + hOff,           brcV3,       r8, 1, 1, 0, sRep, sRep, 1);
        vmul(aux + rowElem + hOff, work + rowElem + hOff, brcV3 + 64U, r8, 1, 1, 0, sRep, sRep, 1);
    }
    pipe_barrier(PIPE_V);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(aux),
         reinterpret_cast<__ubuf__ uint16_t*>(aux),
         reinterpret_cast<__ubuf__ uint16_t*>(mask12Vec), qAllRep, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
    for (uint32_t p = 0U; p < 3U; ++p) {
        __ubuf__ float* d = (p == 2U) ? aux : work;
        __ubuf__ float* s = (p == 2U) ? work : aux;
        __ubuf__ float* b = (p == 0U) ? brcV1 : ((p == 1U) ? brcV2 : brcV3);
#pragma clang loop unroll(disable)
        for (uint32_t h = 0U; h < repU; ++h) {
            const uint32_t hOff = h << 6;
            vmla(d + hOff,           s + hOff,           b,       r8, 1, 1, 0, sRep, sRep, 1);
            vmla(d + rowElem + hOff, s + rowElem + hOff, b + 64U, r8, 1, 1, 0, sRep, sRep, 1);
        }
        pipe_barrier(PIPE_V);
    }
    auto halfWork = reinterpret_cast<__ubuf__ half*>(work);
    vconv_f322f16o(halfWork, aux, qAllRep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8(outQ0, halfWork, rowRep, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
}

// Key 3: Wave 99C 100%-Original General Multi-Row Raw CCE (H<=512, rp=ceil64(H), 3-BG Stage 1, 1x Mask12 Stage 3!)
template <typename T>
__aicore__ inline void RunRawMultiShortRow(
    GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
    GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    GM_ADDR tiling)
{
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint32_t bid = static_cast<uint32_t>(get_block_idx());

    const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
    const uint32_t totalRows = static_cast<uint32_t>(tdGm->rows);
    const uint32_t rpc = static_cast<uint32_t>(tdGm->rowsPerCore);
    const uint32_t startRow = bid * rpc;
    if (startRow >= totalRows) return;
    const uint32_t rem = totalRows - startRow;
    const uint32_t r = (rem < rpc) ? rem : rpc;

    const uint32_t hidden = static_cast<uint32_t>(tdGm->hidden);
    const uint32_t rp = (hidden + 63U) & ~63U;
    const uint32_t repU = rp >> 6;
    uint8_t rep = static_cast<uint8_t>(repU);
    uint8_t sRep = static_cast<uint8_t>(rp >> 3);
    const uint32_t c16 = (hidden + 15U) & ~15U;
    uint8_t rightPad = static_cast<uint8_t>(c16 - hidden);
    uint32_t gapT32B = (rp - c16) >> 4;
    uint32_t gapQ32B = (rp >> 5) - ((hidden + 31U) >> 5);
    const uint32_t optMask = (tdGm->meta >> 8U) & 0xFU;
    const float eps = tdGm->epsilon;
    const float hiddenFloat = static_cast<float>(static_cast<int32_t>(hidden));
    const float invHidden = 1.0f / hiddenFloat;
    const uint32_t extraCnt = static_cast<uint32_t>(__builtin_popcount(optMask));
    const uint32_t ioSlots = (2U + extraCnt > 3U) ? (2U + extraCnt) : 3U;

    const uint32_t rowElem = r * rp;
    uint8_t r8 = static_cast<uint8_t>(r);
    uint8_t qRows8 = static_cast<uint8_t>(2U * r);
    uint8_t rowRep = static_cast<uint8_t>(r * rep);
    uint8_t qAllRep = static_cast<uint8_t>(2U * r * rep);
    // 4-quadrant 256B UB bank staggering: {rIn/outX/outY/fp32W}@0, sum@256, work@512, aux@768 mod 1024!
    const uint32_t offW = ioSlots * rowElem * 2U;
    const uint32_t offFp32W = (offW + 3U * rp * 2U + 1023U) & ~1023U;
    const uint32_t offSum = ((offFp32W + 3U * rp * 4U + 1023U) & ~1023U) + 256U;
    const uint32_t offWork = ((offSum + rowElem * 4U + 1023U) & ~1023U) + 512U;
    const uint32_t offAux = ((offWork + 2U * rowElem * 4U + 1023U) & ~1023U) + 768U;
    const uint32_t offRed = offAux + 2U * rowElem * 4U;
    const uint32_t offOutSc = offRed + 64U;

    auto rIn = UbAt<T>(0);
    auto outX = rIn, outY = rIn + rowElem;
    auto outQ0 = UbAt<int8_t>(2U * rowElem * 2U), outQ1 = outQ0 + rowElem;
    auto rW = UbAt<T>(offW);
    auto fp32W = UbAt<float>(offFp32W);
    auto sum = UbAt<float>(offSum);
    auto work = UbAt<float>(offWork);
    auto aux = UbAt<float>(offAux);
    auto red = UbAt<float>(offRed);
    auto outSc = UbAt<float>(offOutSc);

    const uint64_t rowOff = static_cast<uint64_t>(startRow) * static_cast<uint64_t>(hidden);
    const uint64_t rowByteOff = rowOff * 2ULL;
    const uint64_t scByteOff = static_cast<uint64_t>(startRow) * 4ULL;
    uint32_t rowBytesT = hidden * 2U;
    const bool rowContig = (hidden == rp);
    uint16_t dmaR = rowContig ? static_cast<uint16_t>(1) : static_cast<uint16_t>(r);
    uint32_t dmaBytesT = rowContig ? (r * rowBytesT) : rowBytesT;
    uint32_t dmaBytesQ = rowContig ? (r * hidden) : hidden;

    if (rightPad != 0U) set_mov_pad_val(static_cast<uint64_t>(0));
    RawLoadB16(rIn, x1a + rowByteOff, dmaR, dmaBytesT, rightPad, gapT32B);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawLoadB16(rIn + rowElem, x2 + rowByteOff, dmaR, dmaBytesT, rightPad, gapT32B);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    if (extraCnt != 0U) {
        uint32_t slot = 2U;
#pragma clang loop unroll(disable)
        for (uint32_t bit = 0U; bit < 4U; ++bit) {
            if ((optMask & (1U << bit)) != 0U) {
                GM_ADDR src = (bit == 0U) ? x1b : ((bit == 1U) ? x1c : ((bit == 2U) ? x1d : x1e));
                RawLoadB16(rIn + (slot++) * rowElem, src + rowByteOff, dmaR, dmaBytesT, rightPad, gapT32B);
                if (slot == 4U && extraCnt > 2U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
        }
        if (extraCnt <= 2U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    RawLoadB16(rW, gamma, 1, rowBytesT, rightPad, 0U);
    RawLoadB16(rW + rp, smooth1, 1, rowBytesT, rightPad, 0U);
    RawLoadB16(rW + 2U * rp, smooth2, 1, rowBytesT, rightPad, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    // Stage 1 (Wave 99C): x1a(E0)/x2(E4) split + 3-BG out-of-place ping-pong vadd (0% BG conflicts for K=2..6!)
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RegARawVconvInToF32<T>(sum, rIn, rowRep);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    RegARawVconvInToF32<T>(work, rIn + rowElem, rowRep);
    pipe_barrier(PIPE_V);
    vadd(aux, sum, work, rowRep, 1, 1, 1, 8, 8, 8);
    __ubuf__ float* sCur = aux;
    if (extraCnt != 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
#pragma clang loop unroll(disable)
        for (uint32_t e = 0U; e < extraCnt; ++e) {
            if (e == 2U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            __ubuf__ float* tBuf = ((e & 1U) == 0U) ? (work + rowElem) : work;
            __ubuf__ float* sNxt = (sCur == sum) ? aux : sum;
            RegARawVconvInToF32<T>(tBuf, rIn + (2U + e) * rowElem, rowRep);
            pipe_barrier(PIPE_V);
            vadd(sNxt, sCur, tBuf, rowRep, 1, 1, 1, 8, 8, 8);
            sCur = sNxt;
        }
    }
    pipe_barrier(PIPE_V);

    const bool needTailZero = (c16 < rp);
    if (needTailZero) {
        RegARawZeroTail(sCur, r8, c16, rp, sRep);
        pipe_barrier(PIPE_V);
    }

    RegARawVconvF32ToOutRint<T>(outX, sCur, rowRep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    vmul(work, sCur, sCur, rowRep, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RawStoreB16(x + rowByteOff, outX, dmaR, dmaBytesT, gapT32B);
    pipe_barrier(PIPE_V);

    // Stage 2: General flat binary fold for any repU in 1..8 (hidden <= 512, 0 nested loops!)
    if (repU > 4U) {
        const uint32_t hiCnt = repU - 4U;
#pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < hiCnt; ++c) {
            const uint32_t off = c << 6;
            vadd(work + off, work + off, work + 256U + off, r8, 1, 1, 1, sRep, sRep, sRep);
        }
        pipe_barrier(PIPE_V);
    }
    if (repU > 2U) {
        vadd(work, work, work + 128U, r8, 1, 1, 1, sRep, sRep, sRep);
        if (repU >= 4U) vadd(work + 64U, work + 64U, work + 192U, r8, 1, 1, 1, sRep, sRep, sRep);
        pipe_barrier(PIPE_V);
    }
    if (repU >= 2U) {
        vadd(work, work, work + 64U, r8, 1, 1, 1, sRep, sRep, sRep);
        pipe_barrier(PIPE_V);
    }
    vcadd(red, work, r8, 1, 1, sRep, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    uint8_t w3Rep = static_cast<uint8_t>(3U * rep);
    RegARawVconvInToF32<T>(fp32W, rW, w3Rep);
    if (needTailZero) {
        pipe_barrier(PIPE_V);
        RegARawZeroTail(fp32W, 3, c16, rp, sRep);
    }

    __ubuf__ float* const sAlt = (sCur == sum) ? aux : sum;
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < r; ++i) {
        const float rstd = FastExactRstdScalar(red[i], hidden, hiddenFloat, invHidden, eps);
        vmuls(sAlt + i * rp, sCur + i * rp, static_cast<float>(rstd), rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

#pragma clang loop unroll(disable)
    for (uint32_t h = 0U; h < repU; ++h) {
        const uint32_t hOff = h << 6;
        vmul(sCur + hOff, sAlt + hOff, fp32W + hOff, r8, 1, 1, 1, sRep, sRep, 0);
    }
    pipe_barrier(PIPE_V);
    RegARawVconvF32ToOutRint<T>(outY, sCur, rowRep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RawStoreB16(y + rowByteOff, outY, dmaR, dmaBytesT, gapT32B);
#pragma clang loop unroll(disable)
    for (uint32_t h = 0U; h < repU; ++h) {
        const uint32_t hOff = h << 6;
        vmul(work + hOff,           sCur + hOff, fp32W + rp + hOff,      r8, 1, 1, 1, sRep, sRep, 0);
        vmul(work + rowElem + hOff, sCur + hOff, fp32W + 2U * rp + hOff, r8, 1, 1, 1, sRep, sRep, 0);
    }
    pipe_barrier(PIPE_V);

    vabs(aux, work, qAllRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    if (repU > 4U) {
        const uint32_t hiCnt = repU - 4U;
#pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < hiCnt; ++c) {
            const uint32_t off = c << 6;
            vmax(aux + off, aux + off, aux + 256U + off, qRows8, 1, 1, 1, sRep, sRep, sRep);
        }
        pipe_barrier(PIPE_V);
    }
    if (repU > 2U) {
        vmax(aux, aux, aux + 128U, qRows8, 1, 1, 1, sRep, sRep, sRep);
        if (repU >= 4U) vmax(aux + 64U, aux + 64U, aux + 192U, qRows8, 1, 1, 1, sRep, sRep, sRep);
        pipe_barrier(PIPE_V);
    }
    if (repU >= 2U) {
        vmax(aux, aux, aux + 64U, qRows8, 1, 1, 1, sRep, sRep, sRep);
        pipe_barrier(PIPE_V);
    }
    vcmax(red,     aux,           r8, 1, 1, sRep, Order_t::ONLY_VALUE);
    vcmax(red + 8, aux + rowElem, r8, 1, 1, sRep, Order_t::ONLY_VALUE);
    pipe_barrier(PIPE_V);

    RegARawStage3PureVec1x<T>(
        offW, fp32W, work, aux, red, outSc, outQ0, scale1, scale2, scByteOff,
        r, r8, repU, rowElem, sRep, rowRep, qAllRep);
    RawStoreB8(y1 + rowOff, outQ0, dmaR, dmaBytesQ, gapQ32B);
    RawStoreB8(y2 + rowOff, outQ1, dmaR, dmaBytesQ, gapQ32B);
    pipe_barrier(PIPE_ALL);
}

template <typename T>
__aicore__ __attribute__((noinline)) inline void RegARawPow2StoreUnalignedCold(
    GM_ADDR xDst, GM_ADDR yDst, GM_ADDR y1Dst, GM_ADDR y2Dst, uint32_t rowElem)
{
    static_assert(sizeof(T) == 2U, "T is 16-bit");
    auto outX = UbAt<T>(0);
    auto outY = outX + rowElem;
    auto outQ0 = UbAt<int8_t>(4U * rowElem);
    auto outQ1 = outQ0 + rowElem;
    RawStoreB16(xDst, outX, 1, rowElem * 2U, 0U);
    RawStoreB16(yDst, outY, 1, rowElem * 2U, 0U);
    RawStoreB8(y1Dst, outQ0, 1, rowElem, 0U);
    RawStoreB8(y2Dst, outQ1, 1, rowElem, 0U);
}

// Key 2: Wave 99C 100%-Original Zero-V->S Pow2 Short-Row Raw CCE (H in {64,128,256}: c03 & c05!)
template <typename T>
__aicore__ inline void RunRawMultiShortPow2(
    GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
    GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    GM_ADDR tiling)
{
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint32_t bid = static_cast<uint32_t>(get_block_idx());

    const auto* tdGm = reinterpret_cast<const __gm__ MultiAddRmsNormDynamicQuantTilingData*>(tiling);
    const uint32_t totalRows = static_cast<uint32_t>(tdGm->rows);
    const uint32_t rpc = static_cast<uint32_t>(tdGm->rowsPerCore);
    const uint32_t startRow = bid * rpc;
    if (startRow >= totalRows) return;
    const uint32_t rem = totalRows - startRow;
    const uint32_t r = (rem < rpc) ? rem : rpc;

    const uint32_t optMask = (tdGm->meta >> 8U) & 0xFU;
    const uint32_t rp = static_cast<uint32_t>(tdGm->hidden);
    const uint32_t extraCnt = static_cast<uint32_t>(__builtin_popcount(optMask));
    const uint32_t ioSlots = (2U + extraCnt > 3U) ? (2U + extraCnt) : 3U;
    const uint32_t rowElem = r * rp;
    const uint32_t offW = ioSlots * rowElem * 2U;
    auto rIn = UbAt<T>(0);
    auto rW  = UbAt<T>(offW);
    const uint64_t rowOff = static_cast<uint64_t>(startRow) * static_cast<uint64_t>(rp);
    const uint64_t rowByteOff = rowOff << 1;
    uint16_t blksT = static_cast<uint16_t>(rowElem >> 4);
    uint16_t blksW = static_cast<uint16_t>(rp >> 4);

    // Phase 1 (Wave 99C Cold-L2 Max-MLP): fire ALL inputs + ALL 3 weights immediately!
    const uint64_t optPtrOr =
        (((optMask & 1U) != 0U) ? reinterpret_cast<uint64_t>(x1b) : 0ULL) |
        (((optMask & 2U) != 0U) ? reinterpret_cast<uint64_t>(x1c) : 0ULL) |
        (((optMask & 4U) != 0U) ? reinterpret_cast<uint64_t>(x1d) : 0ULL) |
        (((optMask & 8U) != 0U) ? reinterpret_cast<uint64_t>(x1e) : 0ULL);
    const uint64_t regInOr =
        reinterpret_cast<uint64_t>(x1a) | reinterpret_cast<uint64_t>(x2) |
        reinterpret_cast<uint64_t>(gamma) | reinterpret_cast<uint64_t>(smooth1) |
        reinterpret_cast<uint64_t>(smooth2) | optPtrOr;

    if (__builtin_expect((regInOr & 31ULL) == 0ULL, 1)) {
        RawLoadBlks(rIn, x1a + rowByteOff, blksT);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RawLoadBlks(rIn + rowElem, x2 + rowByteOff, blksT);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        if (extraCnt != 0U) {
            uint32_t slot = 2U;
#pragma clang loop unroll(disable)
            for (uint32_t bit = 0U; bit < 4U; ++bit) {
                if ((optMask & (1U << bit)) != 0U) {
                    GM_ADDR src = (bit == 0U) ? x1b : ((bit == 1U) ? x1c : ((bit == 2U) ? x1d : x1e));
                    RawLoadBlks(rIn + (slot++) * rowElem, src + rowByteOff, blksT);
                    if (slot == 4U && extraCnt > 2U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                }
            }
            if (extraCnt <= 2U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        }
        RawLoadBlks(rW, gamma, blksW);
        RawLoadBlks(rW + rp, smooth1, blksW);
        RawLoadBlks(rW + 2U * rp, smooth2, blksW);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    } else {
        uint32_t slot = 2U;
        uint32_t rowBytesAll = rowElem * 2U;
        uint32_t wBytes = rp * 2U;
#pragma clang loop unroll(disable)
        for (uint32_t k = 0U; k < 9U; ++k) {
            GM_ADDR src = nullptr;
            __ubuf__ T* dst = nullptr;
            uint32_t nb = rowBytesAll;
            if (k == 0U) { src = x1a + rowByteOff; dst = rIn; }
            else if (k == 1U) { src = x2 + rowByteOff; dst = rIn + rowElem; }
            else if (k == 2U && (optMask & 1U) != 0U) { src = x1b + rowByteOff; dst = rIn + (slot++) * rowElem; }
            else if (k == 3U && (optMask & 2U) != 0U) { src = x1c + rowByteOff; dst = rIn + (slot++) * rowElem; }
            else if (k == 4U && (optMask & 4U) != 0U) { src = x1d + rowByteOff; dst = rIn + (slot++) * rowElem; }
            else if (k == 5U && (optMask & 8U) != 0U) { src = x1e + rowByteOff; dst = rIn + (slot++) * rowElem; }
            else if (k == 6U) { src = gamma; dst = rW; nb = wBytes; }
            else if (k == 7U) { src = smooth1; dst = rW + rp; nb = wBytes; }
            else if (k == 8U) { src = smooth2; dst = rW + 2U * rp; nb = wBytes; }
            if (dst != nullptr) RawLoadB16(dst, src, 1, nb, 0, 0U);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        if (extraCnt != 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (extraCnt > 2U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }

    const float eps = tdGm->epsilon;
    const uint32_t rpCtz = static_cast<uint32_t>(__builtin_ctz(rp));
    float hiddenFloat = 0.0f;
    if constexpr (!std::is_same<T, half>::value) {
        SharedFloatBits hf; hf.u = (127U + rpCtz) << 23;
        hiddenFloat = hf.f;
    }
    SharedFloatBits ih; ih.u = (127U - rpCtz) << 23;
    const float invHidden = ih.f;
    const uint32_t repU = rp >> 6;
    uint8_t rep = static_cast<uint8_t>(repU);
    uint8_t sRep = static_cast<uint8_t>(rp >> 3);
    uint8_t r8 = static_cast<uint8_t>(r);
    uint8_t qRows8 = static_cast<uint8_t>(2U * r);
    uint8_t rowRep = static_cast<uint8_t>(r * rep);
    uint8_t qAllRep = static_cast<uint8_t>(2U * r * rep);
    const uint32_t offFp32W = (offW + 3U * rp * 2U + 1023U) & ~1023U;
    const uint32_t offSum = ((offFp32W + 3U * rp * 4U + 1023U) & ~1023U) + 256U;
    const uint32_t offWork = ((offSum + rowElem * 4U + 1023U) & ~1023U) + 512U;
    const uint32_t offAux = ((offWork + 2U * rowElem * 4U + 1023U) & ~1023U) + 768U;
    const uint32_t offRed = offAux + (rowElem << 3);
    const uint32_t offOutSc = offRed + 64U;

    auto outX = rIn, outY = rIn + rowElem;
    auto outQ0 = UbAt<int8_t>(rowElem << 2), outQ1 = outQ0 + rowElem;
    auto fp32W = UbAt<float>(offFp32W);
    auto sum = UbAt<float>(offSum);
    auto work = UbAt<float>(offWork);
    auto aux = UbAt<float>(offAux);
    auto red = UbAt<float>(offRed);
    auto outSc = UbAt<float>(offOutSc);
    const uint64_t scByteOff = static_cast<uint64_t>(startRow) << 2;
    uint16_t blksQ = static_cast<uint16_t>(rowElem >> 5);

    // Stage 1 (Wave 99C): x1a(E0)/x2(E4) split + 3-BG out-of-place ping-pong vadd (0% BG conflicts!)
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RegARawVconvInToF32<T>(sum, rIn, rowRep);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    RegARawVconvInToF32<T>(work, rIn + rowElem, rowRep);
    pipe_barrier(PIPE_V);
    vadd(aux, sum, work, rowRep, 1, 1, 1, 8, 8, 8);
    __ubuf__ float* sCur = aux;
    if (extraCnt != 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
#pragma clang loop unroll(disable)
        for (uint32_t e = 0U; e < extraCnt; ++e) {
            if (e == 2U) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            __ubuf__ float* tBuf = ((e & 1U) == 0U) ? (work + rowElem) : work;
            __ubuf__ float* sNxt = (sCur == sum) ? aux : sum;
            RegARawVconvInToF32<T>(tBuf, rIn + (2U + e) * rowElem, rowRep);
            pipe_barrier(PIPE_V);
            vadd(sNxt, sCur, tBuf, rowRep, 1, 1, 1, 8, 8, 8);
            sCur = sNxt;
        }
    }
    pipe_barrier(PIPE_V);

    RegARawVconvF32ToOutRint<T>(outX, sCur, rowRep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    vmul(work, sCur, sCur, rowRep, 1, 1, 1, 8, 8, 8);
    const bool allOutAligned =
        (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y) |
           reinterpret_cast<uint64_t>(y1) | reinterpret_cast<uint64_t>(y2)) & 31ULL) == 0ULL);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect(allOutAligned, 1)) RawStoreBlks(x + rowByteOff, outX, blksT);
    pipe_barrier(PIPE_V);

    // Stage 2: Flat binary fold (0 nested loops) + Zero-V->S RawPipeVDekkerRstd for fp16 (c03 & c05)!
    if (rp == 256U) {
        vadd(work,      work,      work + 128, r8, 1, 1, 1, 32, 32, 32);
        vadd(work + 64, work + 64, work + 192, r8, 1, 1, 1, 32, 32, 32);
        pipe_barrier(PIPE_V);
    }
    if (rp >= 128U) {
        vadd(work, work, work + 64, r8, 1, 1, 1, sRep, sRep, sRep);
        pipe_barrier(PIPE_V);
    }
    vcadd(red, work, r8, 1, 1, sRep, 0);
    __ubuf__ float* const sAlt = (sCur == sum) ? aux : sum;
    if constexpr (std::is_same<T, half>::value) {
        (void)hiddenFloat;
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        uint8_t w3Rep = static_cast<uint8_t>(3U * rep);
        RegARawVconvInToF32<T>(fp32W, rW, w3Rep);
        RawPipeVDekkerRstd<true, false>(work + 128, work, work + 32, red, invHidden, 0.0f, eps, r);
#pragma clang loop unroll(disable)
        for (uint32_t h = 0U; h < repU; ++h) {
            const uint32_t hOff = h << 6;
            vmul(sAlt + hOff, sCur + hOff, work + 128, r8, 1, 1, 0, sRep, sRep, 1);
        }
        pipe_barrier(PIPE_V);
    } else {
        pipe_barrier(PIPE_V);
        __ubuf__ float* const aBuf = work;
        __ubuf__ float* const y0Buf = work + 8;
        set_vector_mask(0ULL, (1ULL << r) - 1ULL);
        vmuls(aBuf, red, static_cast<float>(invHidden), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadds(aBuf, aBuf, static_cast<float>(eps), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vsqrt(y0Buf, aBuf, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        uint8_t w3Rep = static_cast<uint8_t>(3U * rep);
        RegARawVconvInToF32<T>(fp32W, rW, w3Rep);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < r; ++i) {
            const float a = aBuf[i];
            SharedFloatBits ab; ab.f = a;
            float rstd = 0.0f;
            if (__builtin_expect((ab.u - 0x01000000U) < 0x7e000000U, 1)) {
                rstd = 1.0f / FastExactRootNormal(a, y0Buf[i]);
            } else {
                rstd = ScalarExactRstdValFallback(red[i], rp, hiddenFloat, invHidden, eps);
            }
            vmuls(sAlt + i * rp, sCur + i * rp, static_cast<float>(rstd), rep, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }

#pragma clang loop unroll(disable)
    for (uint32_t h = 0U; h < repU; ++h) {
        const uint32_t hOff = h << 6;
        vmul(sCur + hOff, sAlt + hOff, fp32W + hOff, r8, 1, 1, 1, sRep, sRep, 0);
    }
    pipe_barrier(PIPE_V);
    RegARawVconvF32ToOutRint<T>(outY, sCur, rowRep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if (__builtin_expect(allOutAligned, 1)) RawStoreBlks(y + rowByteOff, outY, blksT);
#pragma clang loop unroll(disable)
    for (uint32_t h = 0U; h < repU; ++h) {
        const uint32_t hOff = h << 6;
        vmul(work + hOff,           sCur + hOff, fp32W + rp + hOff,      r8, 1, 1, 1, sRep, sRep, 0);
        vmul(work + rowElem + hOff, sCur + hOff, fp32W + 2U * rp + hOff, r8, 1, 1, 1, sRep, sRep, 0);
    }
    pipe_barrier(PIPE_V);

    vabs(aux, work, qAllRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    if (rp == 256U) {
        vmax(aux,      aux,      aux + 128, qRows8, 1, 1, 1, 32, 32, 32);
        vmax(aux + 64, aux + 64, aux + 192, qRows8, 1, 1, 1, 32, 32, 32);
        pipe_barrier(PIPE_V);
    }
    if (rp >= 128U) {
        vmax(aux, aux, aux + 64, qRows8, 1, 1, 1, sRep, sRep, sRep);
        pipe_barrier(PIPE_V);
    }
    vcmax(red,     aux,           r8, 1, 1, sRep, Order_t::ONLY_VALUE);
    vcmax(red + 8, aux + rowElem, r8, 1, 1, sRep, Order_t::ONLY_VALUE);
    pipe_barrier(PIPE_V);

    RegARawStage3PureVec1x<T>(
        offW, fp32W, work, aux, red, outSc, outQ0, scale1, scale2, scByteOff,
        r, r8, repU, rowElem, sRep, rowRep, qAllRep);
    if (__builtin_expect(allOutAligned, 1)) {
        RawStoreBlks(y1 + rowOff, outQ0, blksQ);
        RawStoreBlks(y2 + rowOff, outQ1, blksQ);
    } else {
        RegARawPow2StoreUnalignedCold<T>(x + rowByteOff, y + rowByteOff, y1 + rowOff, y2 + rowOff, rowElem);
    }
    pipe_barrier(PIPE_ALL);
}
#endif // !ASCENDC_CPU_DEBUG && __NPU_ARCH__ == 2201
} // namespace RawRegimeA

} // namespace NsMultiAddRmsNormDynamicQuant
#endif
