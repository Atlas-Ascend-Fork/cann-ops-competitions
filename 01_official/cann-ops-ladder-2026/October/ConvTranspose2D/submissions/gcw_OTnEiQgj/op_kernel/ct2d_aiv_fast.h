#ifndef CT2D_AIV_FAST_H
#define CT2D_AIV_FAST_H

#include "kernel_operator.h"
#include "conv_transpose2_d_tiling_data.h"

namespace NsConvTranspose2D {

using namespace AscendC;

__aicore__ inline void RawAddsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t val, uint32_t elems)
{
    if ASCEND_IS_AIV {
        const uint32_t full = elems >> 6U;
        const uint32_t rem = elems & 63U;
        if (full > 0U) {
            vadds(dst, src, val, static_cast<uint8_t>(full), 1U, 1U, 8U, 8U);
        }
        if (rem > 0U) {
            const uint32_t tOff = full << 6U;
            set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
            vadds(dst + tOff, src + tOff, val, 1U, 1U, 1U, 8U, 8U);
            set_vector_mask(~0ULL, ~0ULL);
        }
    }
}

__aicore__ inline void RawExpandIndexI32(
    __ubuf__ int32_t* basePtr, uint32_t baseCount, uint32_t totalCopies, int32_t stepVal)
{
    uint32_t curCopies = 1U;
    int32_t curStep = stepVal;
#pragma clang loop unroll(disable)
    while (curCopies < totalCopies) {
        const uint32_t takeCopies = (totalCopies - curCopies < curCopies) ? (totalCopies - curCopies) : curCopies;
        RawAddsI32(basePtr + curCopies * baseCount, basePtr, curStep, takeCopies * baseCount);
        PipeBarrier<PIPE_V>();
        curCopies += takeCopies;
        curStep += curStep;
    }
}

__aicore__ inline void RawAxpyF32(__ubuf__ float* dst, __ubuf__ float* src, float scalarVal, uint8_t rep)
{
    if ASCEND_IS_AIV {
        vaxpy(dst, src, scalarVal, rep, 1U, 1U, 8U, 8U);
    }
}

__aicore__ inline void RawCastF32ToF16Rint(__ubuf__ half* dst, __ubuf__ float* src, uint32_t elemsAligned64)
{
    if ASCEND_IS_AIV {
        vconv_f322f16r(dst, src, static_cast<uint8_t>(elemsAligned64 >> 6U), 1U, 1U, 4U, 8U);
    }
}

__aicore__ inline void RunSmallStrideOnePacked(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, uint64_t packed)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    const uint32_t block = GetBlockIdx();
    const bool evenOnly = ((packed >> 42U) & 1ULL) != 0ULL;
    const uint32_t workerId = evenOnly ? (block >> 1U) : block;
    if ((evenOnly && (block & 1U)) || workerId >= ((packed >> 34U) & 255ULL)) {
        return;
    }

    const uint32_t C_in = static_cast<uint32_t>(packed & 0xFFFFULL);
    const uint32_t H_in = static_cast<uint32_t>((packed >> 16U) & 31ULL);
    const uint32_t W_in = static_cast<uint32_t>((packed >> 21U) & 31ULL);
    const uint32_t C_out = static_cast<uint32_t>((packed >> 26U) & 255ULL);
    const uint32_t H_out = H_in + 2U;
    const uint32_t W_out = W_in + 2U;
    const uint32_t hasBias = static_cast<uint32_t>((packed >> 43U) & 1U);

    uint32_t nIdx = 0U;
    uint32_t co = workerId;
    while (co >= C_out) {
        co -= C_out;
        ++nIdx;
    }

    const uint32_t xRows = C_in * H_in;
    const uint32_t xElemsBatch = xRows * W_in;
    const uint32_t wCoStride = C_out * 9U;
    const uint32_t wTotal = C_in * wCoStride;

    __ubuf__ float* xF32BasePtr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(0U));
    __ubuf__ float* wRawPtr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(16896U));
    __ubuf__ float* ioBufPtr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(33792U));
    __ubuf__ int32_t* mskShiftBaseI32 = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(50688U));
    __ubuf__ uint32_t* mskCompactPtr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(51712U));
    __ubuf__ float* bBufPtr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(52224U));
    __ubuf__ float* accPtr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(53248U));

    if (((wTotal * 4U) & 31U) == 0U) {
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(wRawPtr),
            reinterpret_cast<__gm__ void*>(w),
            0, 1U, static_cast<uint16_t>(wTotal >> 3U), 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b32(
            wRawPtr, reinterpret_cast<__gm__ float*>(w), 0, 1U, wTotal * 4U, 0U, 0U, 0U, 0U);
    }
    if (hasBias != 0U) {
        copy_gm_to_ubuf_align_b32(
            bBufPtr, reinterpret_cast<__gm__ float*>(b), 0, 1U, C_out * 4U, 0U, 0U, 0U, 0U);
    }
    SetFlag<HardEvent::MTE2_S>(0);

    __gm__ float* gmXBatch = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(nIdx) * xElemsBatch;
    if (W_in == 8U) {
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(xF32BasePtr),
            reinterpret_cast<__gm__ void*>(gmXBatch),
            0, static_cast<uint16_t>(xRows), 1U, 0U, 1U);
    } else {
        const uint8_t rPad = static_cast<uint8_t>(((W_in + 7U) & ~7U) - W_in);
        const uint16_t dstGap = (W_in <= 8U) ? 1U : 0U;
        set_mov_pad_val(0U);
        copy_gm_to_ubuf_align_b32(
            xF32BasePtr, gmXBatch, 0, static_cast<uint16_t>(xRows), W_in * 4U, 0U, rPad, 0U, dstGap);
    }
    SetFlag<HardEvent::MTE2_V>(0);

    const uint32_t xPadAligned = (xRows * 16U + 63U) & ~63U;
    const uint32_t outRow16Elems = H_out * 16U;
    const uint32_t outRow16Reps = (outRow16Elems + 63U) >> 6U;
    const uint32_t totalAccSlots = (outRow16Reps << 6U) + 64U;
    const uint32_t spanElems = H_in * 16U;
    const bool use6Slot2Way = ((spanElems & 63U) == 0U) && (spanElems >= 128U) && (C_in >= 4U) && ((C_in & 1U) == 0U);

    if ASCEND_IS_AIV {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(mskShiftBaseI32, -1, 4U, 1U, 1U, 8U, 0U);
        if (W_out < 16U) {
            const uint32_t m16 = (1U << W_out) - 1U;
            vector_dup(
                reinterpret_cast<__ubuf__ int32_t*>(mskCompactPtr),
                static_cast<int32_t>(m16 | (m16 << 16U)),
                1U, 1U, 1U, 8U, 0U);
        }
        vector_dup(accPtr, 0.0f, static_cast<uint8_t>(((use6Slot2Way ? 6U : 9U) * totalAccSlots) >> 6U), 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vector_dup(mskShiftBaseI32 + 0U,   static_cast<int32_t>((~0U) << 7U), 1U, 1U, 1U, 8U, 0U);
        vector_dup(mskShiftBaseI32 + 128U, static_cast<int32_t>((~0U) << 6U), 1U, 1U, 1U, 8U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
    }

    WaitFlag<HardEvent::MTE2_S>(0);
    if ASCEND_IS_AIV {
        if (hasBias != 0U) {
            float bVal0 = bBufPtr[co];
            vector_dup(accPtr, bVal0, static_cast<uint8_t>(outRow16Reps), 1U, 1U, 8U, 0U);
        }
    }
    WaitFlag<HardEvent::MTE2_V>(0);
    if ASCEND_IS_AIV {
        if (W_in <= 8U) {
            set_vector_mask(0ULL, 0xFF00FF00FF00FF00ULL);
            vector_dup(xF32BasePtr, 0.0f, static_cast<uint8_t>(xPadAligned >> 6U), 1U, 1U, 8U, 0U);
            set_vector_mask(~0ULL, ~0ULL);
        }
        pipe_barrier(PIPE_V);

        const __ubuf__ float* wCoBase = wRawPtr + co * 9U;
        const uint32_t remSpan = spanElems & 63U;
        if (use6Slot2Way) {
            const uint8_t rep = static_cast<uint8_t>(spanElems >> 6U);
            const __ubuf__ float* vwCi = wCoBase;
            __ubuf__ float* xp = xF32BasePtr;
            __ubuf__ float* accB = accPtr + 3U * totalAccSlots;
#pragma clang loop unroll(disable)
            for (uint32_t ci = 0U; ci < C_in; ci += 2U) {
                const __ubuf__ float* vwB = vwCi + wCoStride;
                __ubuf__ float* xpB = xp + spanElems;
                float a0 = vwCi[0], a1 = vwCi[1], a2 = vwCi[2];
                float b0 = vwB[0],  b1 = vwB[1],  b2 = vwB[2];
                RawAxpyF32(accPtr + 0U * totalAccSlots, xp,  a0, rep);
                RawAxpyF32(accPtr + 1U * totalAccSlots, xp,  a1, rep);
                RawAxpyF32(accPtr + 2U * totalAccSlots, xp,  a2, rep);
                RawAxpyF32(accB   + 0U * totalAccSlots, xpB, b0, rep);
                RawAxpyF32(accB   + 1U * totalAccSlots, xpB, b1, rep);
                RawAxpyF32(accB   + 2U * totalAccSlots, xpB, b2, rep);

                float a3 = vwCi[3], a4 = vwCi[4], a5 = vwCi[5];
                float b3 = vwB[3],  b4 = vwB[4],  b5 = vwB[5];
                RawAxpyF32(accPtr + 0U * totalAccSlots + 16U, xp,  a3, rep);
                RawAxpyF32(accPtr + 1U * totalAccSlots + 16U, xp,  a4, rep);
                RawAxpyF32(accPtr + 2U * totalAccSlots + 16U, xp,  a5, rep);
                RawAxpyF32(accB   + 0U * totalAccSlots + 16U, xpB, b3, rep);
                RawAxpyF32(accB   + 1U * totalAccSlots + 16U, xpB, b4, rep);
                RawAxpyF32(accB   + 2U * totalAccSlots + 16U, xpB, b5, rep);

                float a6 = vwCi[6], a7 = vwCi[7], a8 = vwCi[8];
                float b6 = vwB[6],  b7 = vwB[7],  b8 = vwB[8];
                RawAxpyF32(accPtr + 0U * totalAccSlots + 32U, xp,  a6, rep);
                RawAxpyF32(accPtr + 1U * totalAccSlots + 32U, xp,  a7, rep);
                RawAxpyF32(accPtr + 2U * totalAccSlots + 32U, xp,  a8, rep);
                RawAxpyF32(accB   + 0U * totalAccSlots + 32U, xpB, b6, rep);
                RawAxpyF32(accB   + 1U * totalAccSlots + 32U, xpB, b7, rep);
                RawAxpyF32(accB   + 2U * totalAccSlots + 32U, xpB, b8, rep);

                vwCi += 2U * wCoStride;
                xp += 2U * spanElems;
            }
            pipe_barrier(PIPE_V);
        } else if (remSpan == 0U) {
            const uint8_t rep = static_cast<uint8_t>(spanElems >> 6U);
            const __ubuf__ float* vwCi = wCoBase;
            __ubuf__ float* xp = xF32BasePtr;
#pragma clang loop unroll(disable)
            for (uint32_t ci = 0U; ci < C_in; ++ci) {
                float w0 = vwCi[0], w1 = vwCi[1], w2 = vwCi[2];
                float w3 = vwCi[3], w4 = vwCi[4], w5 = vwCi[5];
                float w6 = vwCi[6], w7 = vwCi[7], w8 = vwCi[8];
                RawAxpyF32(accPtr + 0U * totalAccSlots + 0U,  xp, w0, rep);
                RawAxpyF32(accPtr + 1U * totalAccSlots + 0U,  xp, w1, rep);
                RawAxpyF32(accPtr + 2U * totalAccSlots + 0U,  xp, w2, rep);
                RawAxpyF32(accPtr + 3U * totalAccSlots + 16U, xp, w3, rep);
                RawAxpyF32(accPtr + 4U * totalAccSlots + 16U, xp, w4, rep);
                RawAxpyF32(accPtr + 5U * totalAccSlots + 16U, xp, w5, rep);
                RawAxpyF32(accPtr + 6U * totalAccSlots + 32U, xp, w6, rep);
                RawAxpyF32(accPtr + 7U * totalAccSlots + 32U, xp, w7, rep);
                RawAxpyF32(accPtr + 8U * totalAccSlots + 32U, xp, w8, rep);
                vwCi += wCoStride;
                xp += spanElems;
            }
            pipe_barrier(PIPE_V);
        } else {
            const uint32_t full = spanElems >> 6U;
            if (full > 0U) {
                const uint8_t rep = static_cast<uint8_t>(full);
                const __ubuf__ float* wCi = wCoBase;
                __ubuf__ float* xp = xF32BasePtr;
#pragma clang loop unroll(disable)
                for (uint32_t ci = 0U; ci < C_in; ++ci) {
                    RawAxpyF32(accPtr + 0U * totalAccSlots + 0U,  xp, wCi[0], rep);
                    RawAxpyF32(accPtr + 1U * totalAccSlots + 0U,  xp, wCi[1], rep);
                    RawAxpyF32(accPtr + 2U * totalAccSlots + 0U,  xp, wCi[2], rep);
                    RawAxpyF32(accPtr + 3U * totalAccSlots + 16U, xp, wCi[3], rep);
                    RawAxpyF32(accPtr + 4U * totalAccSlots + 16U, xp, wCi[4], rep);
                    RawAxpyF32(accPtr + 5U * totalAccSlots + 16U, xp, wCi[5], rep);
                    RawAxpyF32(accPtr + 6U * totalAccSlots + 32U, xp, wCi[6], rep);
                    RawAxpyF32(accPtr + 7U * totalAccSlots + 32U, xp, wCi[7], rep);
                    RawAxpyF32(accPtr + 8U * totalAccSlots + 32U, xp, wCi[8], rep);
                    pipe_barrier(PIPE_V);
                    wCi += wCoStride;
                    xp += spanElems;
                }
            }
            const uint32_t tOff = full << 6U;
            set_vector_mask(0ULL, (1ULL << remSpan) - 1ULL);
            const __ubuf__ float* wCi = wCoBase;
            __ubuf__ float* xp = xF32BasePtr + tOff;
            __ubuf__ float* accTail = accPtr + tOff;
#pragma clang loop unroll(disable)
            for (uint32_t ci = 0U; ci < C_in; ++ci) {
                RawAxpyF32(accTail + 0U * totalAccSlots + 0U,  xp, wCi[0], 1U);
                RawAxpyF32(accTail + 1U * totalAccSlots + 0U,  xp, wCi[1], 1U);
                RawAxpyF32(accTail + 2U * totalAccSlots + 0U,  xp, wCi[2], 1U);
                RawAxpyF32(accTail + 3U * totalAccSlots + 16U, xp, wCi[3], 1U);
                RawAxpyF32(accTail + 4U * totalAccSlots + 16U, xp, wCi[4], 1U);
                RawAxpyF32(accTail + 5U * totalAccSlots + 16U, xp, wCi[5], 1U);
                RawAxpyF32(accTail + 6U * totalAccSlots + 32U, xp, wCi[6], 1U);
                RawAxpyF32(accTail + 7U * totalAccSlots + 32U, xp, wCi[7], 1U);
                RawAxpyF32(accTail + 8U * totalAccSlots + 32U, xp, wCi[8], 1U);
                pipe_barrier(PIPE_V);
                wCi += wCoStride;
                xp += spanElems;
            }
            set_vector_mask(~0ULL, ~0ULL);
        }

        const uint32_t tripleSlots = 3U * totalAccSlots;
        const uint8_t validBiasReps = static_cast<uint8_t>(outRow16Reps);
        const uint8_t tripleReps = static_cast<uint8_t>(tripleSlots >> 6U);

        vadd(accPtr, accPtr, accPtr + tripleSlots, tripleReps, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        if (!use6Slot2Way) {
            vadd(accPtr, accPtr, accPtr + 2U * tripleSlots, tripleReps, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        __ubuf__ float* s1Ptr = accPtr + tripleSlots;
        __ubuf__ float* s2Ptr = accPtr + tripleSlots + totalAccSlots;
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(s1Ptr),
            reinterpret_cast<__ubuf__ uint32_t*>(accPtr + totalAccSlots - 8U),
            reinterpret_cast<__ubuf__ uint32_t*>(mskShiftBaseI32 + 0U),
            static_cast<uint16_t>((outRow16Elems + 7U + 63U) >> 6U),
            1U, 0U, 8U, 1U);
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(s2Ptr),
            reinterpret_cast<__ubuf__ uint32_t*>(accPtr + 2U * totalAccSlots - 8U),
            reinterpret_cast<__ubuf__ uint32_t*>(mskShiftBaseI32 + 128U),
            static_cast<uint16_t>((outRow16Elems + 6U + 63U) >> 6U),
            1U, 0U, 8U, 1U);
        pipe_barrier(PIPE_V);

        vadd(accPtr, accPtr, s1Ptr, validBiasReps, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vadd(accPtr, accPtr, s2Ptr, validBiasReps, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }

    const uint32_t outElems = H_out * W_out;
    const uint64_t yOff = (static_cast<uint64_t>(nIdx) * C_out + co) * outElems;
    __gm__ float* gmYDst = reinterpret_cast<__gm__ float*>(y) + yOff;
    if (W_out < 16U) {
        if ASCEND_IS_AIV {
            vreducev2(
                reinterpret_cast<__ubuf__ uint32_t*>(ioBufPtr),
                reinterpret_cast<__ubuf__ uint32_t*>(accPtr),
                mskCompactPtr,
                static_cast<uint16_t>(outRow16Reps),
                1U, 0U, 8U, 0U);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if (((outElems * 4U) & 31U) == 0U && ((yOff * 4ULL) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ void*>(gmYDst),
                reinterpret_cast<__ubuf__ void*>(ioBufPtr),
                0, 1U, static_cast<uint16_t>(outElems >> 3U), 0U, 0U);
        } else {
            copy_ubuf_to_gm_align_b32(gmYDst, ioBufPtr, 0, 1U, outElems * 4U, 0U, 0U, 0U, 0U);
        }
    } else {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void*>(gmYDst),
            reinterpret_cast<__ubuf__ void*>(accPtr),
            0, 1U, static_cast<uint16_t>(outElems >> 3U), 0U, 0U);
    }
#endif
}

template <typename T>
__aicore__ inline void RunGeneralAiv(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
    const ConvTranspose2DTilingData& td)
{
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    if (blockIdx >= td.activeCores) {
        return;
    }

    const uint32_t N = td.N;
    const uint32_t C_in = td.C_in;
    const uint32_t H_in = td.H_in;
    const uint32_t W_in = td.W_in;
    const uint32_t C_out = td.C_out;
    const uint32_t kH = td.kH;
    const uint32_t kW = td.kW;
    const uint32_t H_out = td.H_out;
    const uint32_t W_out = td.W_out;
    const int32_t stride = static_cast<int32_t>(td.stride);
    const int32_t pad = static_cast<int32_t>(td.padding);
    const int32_t dil = static_cast<int32_t>(td.dilation);

    const uint32_t coChunk = td.coChunk;
    const uint32_t numCoBlocks = td.numCoBlocks;
    const uint32_t totalUnits = N * numCoBlocks * H_out;
    const uint32_t unitsPerCore = totalUnits / td.activeCores;
    const uint32_t rem = totalUnits % td.activeCores;
    const uint32_t myStart = blockIdx * unitsPerCore + (blockIdx < rem ? blockIdx : rem);
    const uint32_t myCount = unitsPerCore + (blockIdx < rem ? 1U : 0U);
    if (myCount == 0U) {
        return;
    }

    GlobalTensor<T> gmX, gmW, gmY;
    GlobalTensor<float> gmB;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    LocalTensor<float> ubAcc(TPosition::VECCALC, 0U, 12288U);
    LocalTensor<float> ubOut(TPosition::VECCALC, 49152U, 4096U);
    LocalTensor<float> ubTmpF(TPosition::VECCALC, 65536U, 2048U);
    LocalTensor<T> ubTmpIn(TPosition::VECCALC, 73728U, 2048U);
    LocalTensor<float> ubTmpInF(TPosition::VECCALC, 73728U, 2048U);
    LocalTensor<half> ubOut16(TPosition::VECCALC, 81920U, 4096U);
    LocalTensor<T> ubW(TPosition::VECCALC, 90112U, 4096U);
    LocalTensor<float> ubBias(TPosition::VECCALC, 106496U, 128U);
    LocalTensor<uint32_t> ubInterleaveIdx(TPosition::VECCALC, 107008U, 4096U);

    const uint32_t uStride = static_cast<uint32_t>(stride);
    const uint32_t maxPhaseLen = (W_out + uStride - 1U) / uStride;
    const uint32_t phaseStride = ((maxPhaseLen + 7U) / 8U) * 8U;
    const uint32_t totalAccSlots = phaseStride * uStride;
    const uint32_t wOutAligned = (W_out + 63U) & ~63U;

    if (stride > 1) {
        uint32_t pw = 0U, qw = 0U;
        for (uint32_t ow = 0U; ow < W_out; ++ow) {
            ubInterleaveIdx.SetValue(ow, (pw * phaseStride + qw) * 4U);
            ++pw;
            if (pw == uStride) {
                pw = 0U;
                ++qw;
            }
        }
        for (uint32_t ow = W_out; ow < wOutAligned; ++ow) {
            ubInterleaveIdx.SetValue(ow, 0U);
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
    }

    const uint32_t wKernPerCi = kH * kW;
    const uint32_t wCoStride = C_out * wKernPerCi;
    const uint64_t xBatchStride = static_cast<uint64_t>(C_in) * H_in * W_in;
    const uint64_t xChStride = static_cast<uint64_t>(H_in) * W_in;

    for (uint32_t r = 0U; r < myCount; ++r) {
        const uint32_t unitId = myStart + r;
        const uint32_t oh = unitId % H_out;
        const uint32_t tmp = unitId / H_out;
        const uint32_t cb = tmp % numCoBlocks;
        const uint32_t nIdx = tmp / numCoBlocks;
        const uint32_t coStart = cb * coChunk;
        const uint32_t curCo = (coStart + coChunk <= C_out) ? coChunk : (C_out - coStart);

        if (td.hasBias) {
            const DataCopyExtParams bParams{1U, curCo * 4U, 0U, 0U, 0U};
            DataCopyPad(ubBias, gmB[coStart], bParams, {false, 0U, 0U, 0.0f});
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            for (uint32_t c = 0U; c < curCo; ++c) {
                Duplicate(ubAcc[c * totalAccSlots], ubBias.GetValue(c), totalAccSlots);
            }
            SetFlag<HardEvent::S_MTE2>(1);
            WaitFlag<HardEvent::S_MTE2>(1);
        } else {
            Duplicate(ubAcc, 0.0f, curCo * totalAccSlots);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t ci = 0U; ci < C_in; ++ci) {
            const uint64_t wBase = static_cast<uint64_t>(ci) * wCoStride + static_cast<uint64_t>(coStart) * wKernPerCi;
            const uint32_t wBytes = curCo * wKernPerCi * static_cast<uint32_t>(sizeof(T));
            DataCopyPad(ubW, gmW[wBase], {1U, wBytes, 0U, 0U, 0U}, {false, 0U, 0U, static_cast<T>(0)});
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);

            const uint64_t xChBase = static_cast<uint64_t>(nIdx) * xBatchStride + static_cast<uint64_t>(ci) * xChStride;
            for (uint32_t kh = 0U; kh < kH; ++kh) {
                const int32_t numH = static_cast<int32_t>(oh) + pad - static_cast<int32_t>(kh) * dil;
                if (numH < 0 || (numH % stride) != 0) continue;
                const int32_t ih = numH / stride;
                if (ih < 0 || ih >= static_cast<int32_t>(H_in)) continue;
                const uint64_t xRowBase = xChBase + static_cast<uint64_t>(ih) * W_in;

                for (uint32_t kw = 0U; kw < kW; ++kw) {
                    const int32_t shift = static_cast<int32_t>(kw) * dil - pad;
                    int32_t iwStart = (shift < 0) ? ((-shift + stride - 1) / stride) : 0;
                    const int32_t maxOw = static_cast<int32_t>(W_out) - 1 - shift;
                    if (maxOw < 0) continue;
                    int32_t iwEnd = maxOw / stride + 1;
                    if (iwEnd > static_cast<int32_t>(W_in)) iwEnd = static_cast<int32_t>(W_in);
                    if (iwStart >= iwEnd) continue;

                    const uint32_t cnt = static_cast<uint32_t>(iwEnd - iwStart);
                    const int32_t ow0 = iwStart * stride + shift;
                    const uint32_t phase = static_cast<uint32_t>(ow0 % stride);
                    const uint32_t qStart = static_cast<uint32_t>(ow0 / stride);
                    const uint32_t qAlign = qStart & ~7U;
                    const uint8_t leftPad = static_cast<uint8_t>(qStart & 7U);

                    DataCopyPad(
                        ubTmpIn, gmX[xRowBase + static_cast<uint32_t>(iwStart)],
                        {1U, cnt * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                        {leftPad > 0U, leftPad, 0U, static_cast<T>(0)});
                    SetFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE2_V>(0);

                    const uint32_t vecLen = static_cast<uint32_t>(leftPad) + cnt;
                    if constexpr (sizeof(T) == 2) {
                        Cast(ubTmpF, ubTmpIn, RoundMode::CAST_NONE, vecLen);
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t c = 0U; c < curCo; ++c) {
                        const float wt = static_cast<float>(ubW.GetValue(c * wKernPerCi + kh * kW + kw));
                        if (wt != 0.0f) {
                            if constexpr (sizeof(T) == 2) {
                                Axpy(ubAcc[c * totalAccSlots + phase * phaseStride + qAlign], ubTmpF, wt, vecLen);
                            } else {
                                Axpy(ubAcc[c * totalAccSlots + phase * phaseStride + qAlign], ubTmpInF, wt, vecLen);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(0);
                    WaitFlag<HardEvent::V_MTE2>(0);
                }
            }
            SetFlag<HardEvent::S_MTE2>(1);
            WaitFlag<HardEvent::S_MTE2>(1);
        }

        const DataCopyExtParams yParams{1U, W_out * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
        for (uint32_t c = 0U; c < curCo; ++c) {
            const uint64_t rowId = (static_cast<uint64_t>(nIdx) * C_out + (coStart + c)) * H_out + oh;
            const uint64_t yRowBase = rowId * W_out;
            LocalTensor<float> srcRow = (stride == 1) ? ubAcc[c * totalAccSlots] : ubOut;
            if (stride > 1) {
                Gather(ubOut, ubAcc[c * totalAccSlots], ubInterleaveIdx, 0U, wOutAligned);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (sizeof(T) == 2) {
                Cast(ubOut16, srcRow, RoundMode::CAST_RINT, W_out);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(gmY[yRowBase], ubOut16, yParams);
            } else {
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(gmY[yRowBase], srcRow, yParams);
            }
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }
}

}

#endif
