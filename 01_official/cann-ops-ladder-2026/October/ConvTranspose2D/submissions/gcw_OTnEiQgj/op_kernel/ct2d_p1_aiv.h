#ifndef CT2D_P1_AIV_H
#define CT2D_P1_AIV_H

#include "ct2d_aiv_fast.h"

namespace NsConvTranspose2D {

template <typename Input>
__aicore__ inline void P1Axpy(__ubuf__ float* dst, __ubuf__ Input* src, Input coefficient, uint8_t reps)
{
    if ASCEND_IS_AIV {
        vaxpy(dst, src, coefficient, reps, 1U, 1U, 8U, sizeof(Input) == 2U ? 4U : 8U);
    }
}

template <uint32_t SLOT_FLOATS, bool FUSE_VERTICAL, typename Input>
__aicore__ __attribute__((always_inline)) inline void Accum9TapsConstSlotF32(
    __ubuf__ float* wayPtr, __ubuf__ Input* xp, const __ubuf__ Input* vwCi, uint8_t rep)
{
    constexpr uint32_t s1 = SLOT_FLOATS;
    constexpr uint32_t s2 = SLOT_FLOATS * 2U;
    constexpr uint32_t s3 = SLOT_FLOATS * 3U;
    constexpr uint32_t s4 = SLOT_FLOATS * 4U;
    constexpr uint32_t s5 = SLOT_FLOATS * 5U;
    constexpr uint32_t s6 = SLOT_FLOATS * 6U;
    constexpr uint32_t s7 = SLOT_FLOATS * 7U;
    constexpr uint32_t s8 = SLOT_FLOATS * 8U;

    const Input w0 = vwCi[0], w1 = vwCi[1], w2 = vwCi[2];
    const Input w3 = vwCi[3], w4 = vwCi[4], w5 = vwCi[5];
    const Input w6 = vwCi[6], w7 = vwCi[7], w8 = vwCi[8];
    __ubuf__ Input* xpNext = xp + 16U;
    P1Axpy(wayPtr + s2, xpNext, w1, rep);
    P1Axpy(wayPtr + s3, xpNext, w2, rep);
    P1Axpy(wayPtr + (FUSE_VERTICAL ? s5 : s7), xpNext, w0, rep);
    P1Axpy(wayPtr,      xp,     w4, rep);
    P1Axpy(wayPtr + s1, xp,     w5, rep);
    P1Axpy(wayPtr + (FUSE_VERTICAL ? s4 : s6), xp,     w3, rep);
    P1Axpy(wayPtr + (FUSE_VERTICAL ? s2 : s4), xp,     w7, rep);
    P1Axpy(wayPtr + (FUSE_VERTICAL ? s3 : s5), xp,     w8, rep);
    P1Axpy(wayPtr + (FUSE_VERTICAL ? s5 : s8), xp,     w6, rep);
}

template <uint32_t SLOT_FLOATS, uint32_t WAY_FLOATS, uint8_t REPEATS, typename Input>
__aicore__ __attribute__((always_inline)) inline void RunP1Accum(
    __ubuf__ float* accPtr, __ubuf__ Input* xF32BasePtr, const __ubuf__ Input* vwCi,
    uint32_t C_in, uint32_t xStrideCi, uint32_t wStepPerCi)
{
    constexpr uint8_t rep = REPEATS;
    constexpr bool fuseVertical = rep >= 3U;
    constexpr uint32_t wayReps = WAY_FLOATS >> 6U;
    __ubuf__ Input* xp = xF32BasePtr;
    uint32_t ci = 0U;

    if (C_in >= 4U && (sizeof(Input) != sizeof(half) || rep > 1U)) {
        __ubuf__ float* accB = accPtr + WAY_FLOATS;
#pragma clang loop unroll(disable)
        for (; ci + 2U <= C_in; ci += 2U) {
            Accum9TapsConstSlotF32<SLOT_FLOATS, fuseVertical>(accPtr, xp,             vwCi,              rep);
            Accum9TapsConstSlotF32<SLOT_FLOATS, fuseVertical>(accB,   xp + xStrideCi, vwCi + wStepPerCi, rep);
            vwCi += 2U * wStepPerCi;
            xp   += (xStrideCi << 1U);
        }
        if (ci < C_in) {
            Accum9TapsConstSlotF32<SLOT_FLOATS, fuseVertical>(accPtr, xp, vwCi, rep);
            pipe_barrier(PIPE_V);
        }
        vadd(accPtr, accPtr, accB, static_cast<uint8_t>(wayReps), 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    } else {
#pragma clang loop unroll(disable)
        for (; ci < C_in; ++ci) {
            Accum9TapsConstSlotF32<SLOT_FLOATS, fuseVertical>(accPtr, xp, vwCi, rep);
            if constexpr (rep < 3U) {
                pipe_barrier(PIPE_V);
            }
            vwCi += wStepPerCi;
            xp   += xStrideCi;
        }
        if constexpr (rep >= 3U) {
            pipe_barrier(PIPE_V);
        }
    }
}

template <auto REG, uint32_t NEXT_FOUR = 128U>
__aicore__ inline void SetSmallTransposeRegister(uint32_t base)
{
    uint64_t address[8];
#pragma clang loop unroll(full)
    for (uint32_t lane = 0U; lane < 8U; ++lane) {
        address[lane] = base + (lane & 3U) * 32U + (lane >> 2U) * NEXT_FOUR;
    }
    if ASCEND_IS_AIV {
        set_va_reg_sb(REG, address);
    }
}

__aicore__ inline void RunFullWidthPhasePlane(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, uint64_t packed)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    constexpr uint32_t kTmpAByte     = 172032U;
    constexpr uint32_t kTmpBByte     = 174080U;
    constexpr uint32_t kRowEvenByte  = 176128U;
    constexpr uint32_t kRowOddByte   = 178176U;
    constexpr uint32_t kOutF32Byte   = 180224U;
    constexpr uint32_t kMskShiftByte = 188672U;
    constexpr uint32_t kBiasF32Byte  = 189440U;

    const uint32_t rawBlk = static_cast<uint32_t>(GetBlockIdx());
    const bool evenOnly = ((packed >> 46U) & 1ULL) != 0ULL;
    if (evenOnly && ((rawBlk & 1U) != 0U)) {
        return;
    }
    const uint32_t worker = evenOnly ? (rawBlk >> 1U) : rawBlk;
    const uint32_t activeUnits = static_cast<uint32_t>((packed >> 34U) & 0xFFULL);
    if (worker >= activeUnits) {
        return;
    }
    const uint32_t C_in    = static_cast<uint32_t>(packed & 0xFFFFULL);
    const uint32_t H_in    = static_cast<uint32_t>((packed >> 16U) & 0x1FULL);
    const uint32_t C_out   = static_cast<uint32_t>((packed >> 26U) & 0xFFULL);
    const uint32_t opad    = static_cast<uint32_t>((packed >> 42U) & 1ULL);
    const uint32_t hasBias = static_cast<uint32_t>((packed >> 43U) & 1ULL);
    const uint32_t H_out   = (H_in << 1U) - 1U + opad;
    const uint32_t W_out   = 31U + opad;

    uint32_t nIdx = 0U;
    uint32_t co = worker;
    while (co >= C_out) {
        co -= C_out;
        ++nIdx;
    }

    const uint32_t qCnt          = H_in;
    const uint32_t xRowsSlot     = qCnt + 1U;
    const uint32_t xStrideCi     = xRowsSlot << 4U;
    const uint32_t xTotalLoad    = C_in * xStrideCi;
    const uint32_t xBytesAligned = ((xTotalLoad + 64U) * 4U + 511U) & ~511U;

    constexpr uint32_t accBaseByte = 150784U;
    __ubuf__ float* xF32BasePtr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(0U));
    __ubuf__ float* wF32Ptr     = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(xBytesAligned));
    __ubuf__ float* accPtr      = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseByte));

    const uint32_t wCoStride = C_out * 9U;
    const bool wAligned8     = ((C_out & 7U) == 0U);
    const uint32_t wCoSubOff = wAligned8 ? ((co * 9U) & 7U) : 0U;
    if (wAligned8) {
        const __gm__ float* gmWBase = reinterpret_cast<const __gm__ float*>(w) + ((co * 9U) & ~7U);
        const uint16_t wGap = static_cast<uint16_t>((wCoStride >> 3U) - 2U);
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(wF32Ptr),
            reinterpret_cast<const __gm__ void*>(gmWBase),
            0, static_cast<uint16_t>(C_in), 2U, wGap, 0U);
    } else {
        const __gm__ float* gmWCo = reinterpret_cast<const __gm__ float*>(w) + co * 9U;
        const uint32_t wSrcGapBytes = (wCoStride - 9U) * 4U;
        copy_gm_to_ubuf_align_b32(
            wF32Ptr, gmWCo, 0, static_cast<uint16_t>(C_in), 36U, 0U, 0U, wSrcGapBytes, 0U);
    }
    if (hasBias != 0U) {
        copy_gm_to_ubuf_align_b32(
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kBiasF32Byte)),
            reinterpret_cast<const __gm__ float*>(b),
            0U, 1U, C_out * 4U, 0U, 0U, 0U, 0U);
    }
    SetFlag<HardEvent::MTE2_S>(0);

    const uint32_t xGmChStride = H_in << 4U;
    const __gm__ float* gmXBatch =
        reinterpret_cast<const __gm__ float*>(x) + static_cast<uint64_t>(nIdx) * C_in * xGmChStride;
    copy_gm_to_ubuf(
        reinterpret_cast<__ubuf__ void*>(xF32BasePtr),
        reinterpret_cast<const __gm__ void*>(gmXBatch),
        0, static_cast<uint16_t>(C_in), static_cast<uint16_t>(H_in << 1U), 0U, 2U);
    SetFlag<HardEvent::MTE2_V>(0);

    const uint32_t P          = qCnt << 4U;
    const uint32_t P_aligned  = (P + 63U) & ~63U;
    const uint8_t rep         = static_cast<uint8_t>(P_aligned >> 6U);
    const uint32_t slotFloats = (qCnt <= 4U) ? 88U : ((qCnt <= 8U) ? 136U : ((qCnt <= 12U) ? 200U : 280U));
    const uint32_t wayFloats  = (qCnt <= 4U) ? 832U : ((qCnt <= 8U) ? 1344U : ((qCnt <= 12U) ? 1216U : 1728U));
    const uint32_t wayReps    = wayFloats >> 6U;
    const uint32_t numWays    = (C_in >= 4U) ? 2U : 1U;

    __ubuf__ int32_t* mskShiftBaseI32 = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kMskShiftByte));
    if ASCEND_IS_AIV {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        SetSmallTransposeRegister<VA0>(kTmpAByte);
        SetSmallTransposeRegister<VA1>(kTmpAByte + 256U);
        SetSmallTransposeRegister<VA2>(accBaseByte);
        SetSmallTransposeRegister<VA3>(accBaseByte + slotFloats * sizeof(float));
        SetSmallTransposeRegister<VA4>(kTmpBByte);
        SetSmallTransposeRegister<VA5>(kTmpBByte + 256U);
        SetSmallTransposeRegister<VA6>(accBaseByte + 2U * slotFloats * sizeof(float));
        SetSmallTransposeRegister<VA7>(accBaseByte + 3U * slotFloats * sizeof(float));

        vector_dup(mskShiftBaseI32, -1, 1U, 1U, 1U, 8U, 0U);
        vector_dup(accPtr, 0.0f, static_cast<uint8_t>(numWays * wayReps), 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vector_dup(mskShiftBaseI32, -2, 1U, 1U, 1U, 8U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
    }

    WaitFlag<HardEvent::MTE2_S>(0);
    float biasVal = hasBias ? reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(kBiasF32Byte))[co] : 0.0f;
    WaitFlag<HardEvent::MTE2_V>(0);
    if ASCEND_IS_AIV {
        set_vector_mask(0ULL, 0xFFFFULL);
        uint32_t remCh = C_in;
        __ubuf__ float* rowPtr = xF32BasePtr + (H_in << 4U);
        const uint8_t xBlkStride = static_cast<uint8_t>(xStrideCi >> 3U);
        while (remCh > 255U) {
            vector_dup(rowPtr, 0.0f, 255U, 1U, 1U, xBlkStride, 0U);
            rowPtr += 255U * xStrideCi;
            remCh -= 255U;
        }
        if (remCh > 0U) {
            vector_dup(rowPtr, 0.0f, static_cast<uint8_t>(remCh), 1U, 1U, xBlkStride, 0U);
        }
        set_vector_mask(~0ULL, ~0ULL);
        if (P_aligned > P) {
            vector_dup(xF32BasePtr + xTotalLoad, 0.0f, 1U, 1U, 1U, 8U, 0U);
        }
        pipe_barrier(PIPE_V);

        const __ubuf__ float* vwCi = wF32Ptr + wCoSubOff;
        if (qCnt <= 4U) {
            RunP1Accum<88U, 832U, 1U>(accPtr, xF32BasePtr, vwCi, C_in, xStrideCi, 16U);
        } else if (qCnt <= 8U) {
            RunP1Accum<136U, 1344U, 2U>(accPtr, xF32BasePtr, vwCi, C_in, xStrideCi, 16U);
        } else if (qCnt <= 12U) {
            RunP1Accum<200U, 1216U, 3U>(accPtr, xF32BasePtr, vwCi, C_in, xStrideCi, 16U);
        } else {
            RunP1Accum<280U, 1728U, 4U>(accPtr, xF32BasePtr, vwCi, C_in, xStrideCi, 16U);
        }

        const uint32_t s1 = slotFloats;
        const uint32_t s2 = slotFloats * 2U;
        const uint32_t s3 = slotFloats * 3U;
        const uint32_t s4 = slotFloats * 4U;
        const uint32_t s5 = slotFloats * 5U;
        const uint32_t s6 = slotFloats * 6U;
        const uint32_t s7 = slotFloats * 7U;
        const uint32_t s8 = slotFloats * 8U;

        __ubuf__ float* p12 = accPtr + s1;
        __ubuf__ float* p01 = accPtr + s2;
        __ubuf__ float* p02 = accPtr + s3;
        __ubuf__ float* p21 = accPtr + s4;
        __ubuf__ float* p22 = accPtr + s5;
        __ubuf__ float* p10 = accPtr + (rep >= 3U ? s4 : s6);
        __ubuf__ float* p00 = accPtr + (rep >= 3U ? s5 : s7);
        __ubuf__ float* p20 = accPtr + s8;

        __ubuf__ float* s0Tmp = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kRowEvenByte));
        __ubuf__ float* s1Tmp = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kRowOddByte));
        const uint16_t shiftReps = static_cast<uint16_t>((P + 1U + 63U) >> 6U);

        if (rep < 3U) {
            vadd(p01, p01, p21, rep, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(p02, p02, p22, rep, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(p00, p00, p20, rep, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(s0Tmp),
            reinterpret_cast<__ubuf__ uint32_t*>(p10),
            reinterpret_cast<__ubuf__ uint32_t*>(mskShiftBaseI32),
            shiftReps, 1U, 0U, 8U, 1U);
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(s1Tmp),
            reinterpret_cast<__ubuf__ uint32_t*>(p00),
            reinterpret_cast<__ubuf__ uint32_t*>(mskShiftBaseI32),
            shiftReps, 1U, 0U, 8U, 1U);
        pipe_barrier(PIPE_V);
        if (W_out == 32U) {
            set_vector_mask(0ULL, 0x7FFF7FFF7FFF7FFFULL);
        }
        vadd(p12, p12, s0Tmp, rep, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(p02, p02, s1Tmp, rep, 1U, 1U, 1U, 8U, 8U, 8U);
        if (W_out == 32U) {
            set_vector_mask(~0ULL, ~0ULL);
        }
        pipe_barrier(PIPE_V);

        const uint16_t srcRS1 = (rep == 1U) ? 0U : 8U;
        const uint16_t rs16   = (rep == 1U) ? 0U : 16U;
        scatter_vnchwconv_b32(VA0, VA2, rep, rs16, srcRS1);
        scatter_vnchwconv_b32(VA4, VA6, rep, rs16, srcRS1);
        pipe_barrier(PIPE_V);

        SetSmallTransposeRegister<VA2, 256U>(kOutF32Byte);
        SetSmallTransposeRegister<VA3, 256U>(kOutF32Byte + 512U);
        SetSmallTransposeRegister<VA6, 256U>(kOutF32Byte + 128U);
        SetSmallTransposeRegister<VA7, 256U>(kOutF32Byte + 640U);
        const uint16_t outRS = (rep == 1U) ? 0U : 32U;
        scatter_vnchwconv_b32(VA2, VA0, rep, outRS, rs16);
        scatter_vnchwconv_b32(VA6, VA4, rep, outRS, rs16);
        pipe_barrier(PIPE_V);

        __ubuf__ float* outF32Ptr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kOutF32Byte));
        if (hasBias != 0U) {
            vadds(outF32Ptr, outF32Ptr, biasVal, static_cast<uint8_t>((H_out * 32U + 63U) >> 6U), 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);

        const uint64_t yOff =
            static_cast<uint64_t>(nIdx * C_out + co) * static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out);
        __gm__ float* gmYDst = reinterpret_cast<__gm__ float*>(y) + yOff;
        if (W_out == 32U) {
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ void*>(gmYDst),
                reinterpret_cast<__ubuf__ void*>(outF32Ptr),
                0, 1U, static_cast<uint16_t>((H_out * 32U) >> 3U), 0U, 0U);
        } else {
            const uint32_t validBytes = W_out * 4U;
            const uint32_t srcGapBlks = 4U - ((validBytes + 31U) >> 5U);
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void*>(gmYDst),
                reinterpret_cast<__ubuf__ void*>(outF32Ptr),
                0, static_cast<uint16_t>(H_out), validBytes,
                static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
                srcGapBlks, 0U);
        }
    }
#endif
}

__aicore__ inline void RunNarrowPhasePlane(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, uint64_t packed, uint64_t bufferPlans)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    constexpr uint32_t kTmpAByte       = 157056U;
    constexpr uint32_t kTmpBByte       = 159104U;
    constexpr uint32_t kOutF32Byte     = 169472U;
    constexpr uint32_t kCompactFByte   = 173568U;
    constexpr uint32_t kOut16Byte      = 177664U;
    constexpr uint32_t kS0TmpByte      = 179712U;
    constexpr uint32_t kS1TmpByte      = 181760U;
    constexpr uint32_t kMskShiftByte   = 183808U;
    constexpr uint32_t kMskCompactByte = 184064U;
    constexpr uint32_t kGatherIdxByte  = 184320U;
    constexpr uint32_t kBiasF32Byte    = 188416U;

    const uint32_t rawBlk = static_cast<uint32_t>(GetBlockIdx());
    const bool evenOnly = ((packed >> 46U) & 1ULL) != 0ULL;
    if (evenOnly && ((rawBlk & 1U) != 0U)) {
        return;
    }
    const uint32_t worker = evenOnly ? (rawBlk >> 1U) : rawBlk;
    const uint32_t activeUnits = static_cast<uint32_t>((packed >> 34U) & 0xFFULL);
    if (worker >= activeUnits) {
        return;
    }
    const uint32_t C_in    = static_cast<uint32_t>(packed & 0xFFFFULL);
    const uint32_t H_in    = static_cast<uint32_t>((packed >> 16U) & 0x1FULL);
    const uint32_t W_in    = static_cast<uint32_t>((packed >> 21U) & 0x1FULL);
    const uint32_t C_out   = static_cast<uint32_t>((packed >> 26U) & 0xFFULL);
    const uint32_t opad    = static_cast<uint32_t>((packed >> 42U) & 1ULL);
    const uint32_t hasBias = static_cast<uint32_t>((packed >> 43U) & 1ULL);
    const uint32_t H_out   = (H_in << 1U) - 1U + opad;
    const uint32_t W_out   = (W_in << 1U) - 1U + opad;

    uint32_t nIdx = 0U;
    uint32_t co = worker;
    while (co >= C_out) {
        co -= C_out;
        ++nIdx;
    }

    const uint32_t qCnt        = H_in;
    const uint32_t xRowsPerCi  = qCnt + 1U;
    const uint32_t halfStride  = (xRowsPerCi * 16U + 127U) & ~127U;
    const uint32_t gatherCount = (H_in * 16U + 127U) & ~127U;
    const uint32_t xElemsBatch = C_in * H_in * W_in;

    const uint32_t wCoStride = C_out * 9U;
    const uint32_t wTotal    = C_in * wCoStride;
    const bool wUse2D        = (wTotal > 512U);

    const uint32_t P          = qCnt << 4U;
    const uint32_t P_aligned  = (P + 63U) & ~63U;
    const uint8_t rep         = static_cast<uint8_t>(P_aligned >> 6U);
    const uint32_t slotFloats = (qCnt <= 4U) ? 88U : ((qCnt <= 8U) ? 136U : ((qCnt <= 12U) ? 200U : 280U));
    const uint32_t wayFloats  = (qCnt <= 4U) ? 832U : ((qCnt <= 8U) ? 1344U : ((qCnt <= 12U) ? 1216U : 1728U));
    const uint32_t wayReps    = wayFloats >> 6U;
    const uint32_t numWays    = (C_in >= 4U && rep > 1U) ? 2U : 1U;

    const uint32_t plan = static_cast<uint32_t>(bufferPlans);
    const uint32_t rawX16BaseByte = (plan & 511U) << 9U;
    const uint32_t rawW16BaseByte = ((plan >> 9U) & 511U) << 9U;
    const uint32_t accBaseByte = ((plan >> 18U) << 9U) + 768U;

    __ubuf__ half*  xHalf     = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(0U));
    __ubuf__ half*  rawX16Ptr = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(rawX16BaseByte));
    __ubuf__ half*  rawW16Ptr = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(rawW16BaseByte));
    __ubuf__ float* accPtr    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseByte));

    set_mov_pad_val(0U);
    const uint64_t xOff = static_cast<uint64_t>(nIdx) * xElemsBatch;
    const __gm__ half* gmXBatch = reinterpret_cast<const __gm__ half*>(x) + xOff;
    if (((xOff * 2ULL) & 31ULL) == 0ULL && ((xElemsBatch * 2U) & 31U) == 0U) {
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(rawX16Ptr),
            reinterpret_cast<const __gm__ void*>(gmXBatch),
            0, 1U, static_cast<uint16_t>(xElemsBatch >> 4U), 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b16(
            rawX16Ptr, gmXBatch, 0U, 1U, xElemsBatch * 2U, 0U, 0U, 0U, 0U);
    }
    SetFlag<HardEvent::MTE2_V>(0);

    if (hasBias != 0U) {
        copy_gm_to_ubuf_align_b32(
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kBiasF32Byte)),
            reinterpret_cast<const __gm__ float*>(b),
            0U, 1U, C_out * 4U, 0U, 0U, 0U, 0U);
    }
    SetFlag<HardEvent::MTE2_S>(2);

    uint32_t wStepPerCi = wCoStride;
    uint32_t wCoElemOff = co * 9U;
    if (!wUse2D) {
        if (((wTotal * 2U) & 31U) == 0U) {
            copy_gm_to_ubuf(
                reinterpret_cast<__ubuf__ void*>(rawW16Ptr),
                reinterpret_cast<const __gm__ void*>(w),
                0, 1U, static_cast<uint16_t>(wTotal >> 4U), 0U, 0U);
        } else {
            copy_gm_to_ubuf_align_b16(
                rawW16Ptr, reinterpret_cast<const __gm__ half*>(w),
                0U, 1U, wTotal * 2U, 0U, 0U, 0U, 0U);
        }
    } else {
        wStepPerCi = 16U;
        wCoElemOff = 0U;
        const __gm__ half* gmWCo = reinterpret_cast<const __gm__ half*>(w) + co * 9U;
        copy_gm_to_ubuf_align_b16(
            rawW16Ptr, gmWCo, 0U, static_cast<uint16_t>(C_in), 18U, 0U, 7U, (wCoStride - 9U) * 2U, 0U);
    }
    SetFlag<HardEvent::MTE2_S>(1);

    __ubuf__ uint64_t* idxU64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kGatherIdxByte));
    const uint32_t rowByteStep = W_in * 2U;
#pragma unroll
    for (uint32_t lane = 0U; lane < 8U; ++lane) {
        const uint32_t b0 = lane * 4U;
        idxU64[lane]      = (static_cast<uint64_t>(b0 + 2U) << 32U) | b0;
        idxU64[lane + 8U] = (static_cast<uint64_t>(rowByteStep + b0 + 2U) << 32U) | (rowByteStep + b0);
    }
    SetFlag<HardEvent::S_V>(0);

    __ubuf__ int32_t* mskShiftBaseI32 = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kMskShiftByte));
    __ubuf__ uint32_t* gatherIdxPtr   = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kGatherIdxByte));
    __ubuf__ uint32_t* mskCompactPtr  = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kMskCompactByte));
    if ASCEND_IS_AIV {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        SetSmallTransposeRegister<VA0>(kTmpAByte);
        SetSmallTransposeRegister<VA1>(kTmpAByte + 256U);
        SetSmallTransposeRegister<VA2>(accBaseByte);
        SetSmallTransposeRegister<VA3>(accBaseByte + slotFloats * sizeof(float));
        SetSmallTransposeRegister<VA4>(kTmpBByte);
        SetSmallTransposeRegister<VA5>(kTmpBByte + 256U);
        SetSmallTransposeRegister<VA6>(accBaseByte + 2U * slotFloats * sizeof(float));
        SetSmallTransposeRegister<VA7>(accBaseByte + 3U * slotFloats * sizeof(float));
        vector_dup(mskShiftBaseI32, -1, 1U, 1U, 1U, 8U, 0U);
        vector_dup(accPtr, 0.0f, static_cast<uint8_t>(numWays * wayReps), 1U, 1U, 8U, 0U);
        vector_dup(
            reinterpret_cast<__ubuf__ int32_t*>(mskCompactPtr),
            static_cast<int32_t>((1U << W_out) - 1U),
            1U, 1U, 1U, 8U, 0U);
        WaitFlag<HardEvent::S_V>(0);
        RawExpandIndexI32(reinterpret_cast<__ubuf__ int32_t*>(gatherIdxPtr), 32U,
                          gatherCount / 32U, static_cast<int32_t>(W_in * 4U));
        set_vector_mask(0ULL, 1ULL);
        vector_dup(mskShiftBaseI32, -2, 1U, 1U, 1U, 8U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
    }

    WaitFlag<HardEvent::MTE2_S>(2);
    float biasVal = hasBias ? reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(kBiasF32Byte))[co] : 0.0f;
    WaitFlag<HardEvent::MTE2_V>(0);
    if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
        for (uint32_t ci = 0U; ci < C_in; ++ci) {
            const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawX16Ptr + ci * H_in * W_in));
            vgather(reinterpret_cast<__ubuf__ uint16_t*>(xHalf + ci * halfStride), gatherIdxPtr,
                    base, 8U, static_cast<uint8_t>(gatherCount / 128U));
        }
        if (hasBias != 0U) {
            vector_dup(accPtr,                   biasVal, rep, 1U, 1U, 8U, 0U);
            vector_dup(accPtr + slotFloats,      biasVal, rep, 1U, 1U, 8U, 0U);
            vector_dup(accPtr + 2U * slotFloats, biasVal, rep, 1U, 1U, 8U, 0U);
            vector_dup(accPtr + 3U * slotFloats, biasVal, rep, 1U, 1U, 8U, 0U);
        }
        pipe_barrier(PIPE_V);
        if (opad != 0U) {
            const uint64_t colMask = static_cast<uint64_t>((~((1U << W_in) - 1U)) & 0xffffU)
                                   * 0x0001000100010001ULL;
            set_vector_mask(colMask, colMask);
            uint32_t count = C_in * halfStride / 128U;
            __ubuf__ half* cols = xHalf;
            while (count > 255U) {
                vector_dup(cols, static_cast<half>(0.0f), 255U, 1U, 1U, 8U, 0U);
                count -= 255U;
                cols += 255U * 128U;
            }
            vector_dup(cols, static_cast<half>(0.0f), static_cast<uint8_t>(count), 1U, 1U, 8U, 0U);
            set_vector_mask(0ULL, 0xffffULL);
            uint32_t remainingChannels = C_in;
            __ubuf__ half* row = xHalf + H_in * 16U;
            const uint8_t repeatStride = static_cast<uint8_t>(halfStride / 16U);
            while (remainingChannels > 255U) {
                vector_dup(row, static_cast<half>(0.0f), 255U, 1U, 1U, repeatStride, 0U);
                remainingChannels -= 255U;
                row += 255U * halfStride;
            }
            vector_dup(row, static_cast<half>(0.0f), static_cast<uint8_t>(remainingChannels),
                       1U, 1U, repeatStride, 0U);
            set_vector_mask(~0ULL, ~0ULL);
            pipe_barrier(PIPE_V);
        }
    }
    WaitFlag<HardEvent::MTE2_S>(1);

    if ASCEND_IS_AIV {
        const __ubuf__ half* vwCi = rawW16Ptr + wCoElemOff;
        if (qCnt <= 4U) {
            RunP1Accum<88U, 832U, 1U>(accPtr, xHalf, vwCi, C_in, halfStride, wStepPerCi);
        } else if (qCnt <= 8U) {
            RunP1Accum<136U, 1344U, 2U>(accPtr, xHalf, vwCi, C_in, halfStride, wStepPerCi);
        } else if (qCnt <= 12U) {
            RunP1Accum<200U, 1216U, 3U>(accPtr, xHalf, vwCi, C_in, halfStride, wStepPerCi);
        } else {
            RunP1Accum<280U, 1728U, 4U>(accPtr, xHalf, vwCi, C_in, halfStride, wStepPerCi);
        }

        const uint32_t s1 = slotFloats;
        const uint32_t s2 = slotFloats * 2U;
        const uint32_t s3 = slotFloats * 3U;
        const uint32_t s4 = slotFloats * 4U;
        const uint32_t s5 = slotFloats * 5U;
        const uint32_t s6 = slotFloats * 6U;
        const uint32_t s7 = slotFloats * 7U;
        const uint32_t s8 = slotFloats * 8U;

        __ubuf__ float* p12 = accPtr + s1;
        __ubuf__ float* p01 = accPtr + s2;
        __ubuf__ float* p02 = accPtr + s3;
        __ubuf__ float* p21 = accPtr + s4;
        __ubuf__ float* p22 = accPtr + s5;
        __ubuf__ float* p10 = accPtr + (rep >= 3U ? s4 : s6);
        __ubuf__ float* p00 = accPtr + (rep >= 3U ? s5 : s7);
        __ubuf__ float* p20 = accPtr + s8;

        __ubuf__ float* s0Tmp = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kS0TmpByte));
        __ubuf__ float* s1Tmp = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kS1TmpByte));
        const uint16_t shiftReps = static_cast<uint16_t>((P + 1U + 63U) >> 6U);

        if (rep < 3U) {
            vadd(p01, p01, p21, rep, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(p02, p02, p22, rep, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(p00, p00, p20, rep, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(s0Tmp),
            reinterpret_cast<__ubuf__ uint32_t*>(p10),
            reinterpret_cast<__ubuf__ uint32_t*>(mskShiftBaseI32),
            shiftReps, 1U, 0U, 8U, 1U);
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(s1Tmp),
            reinterpret_cast<__ubuf__ uint32_t*>(p00),
            reinterpret_cast<__ubuf__ uint32_t*>(mskShiftBaseI32),
            shiftReps, 1U, 0U, 8U, 1U);
        pipe_barrier(PIPE_V);
        vadd(p12, p12, s0Tmp, rep, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(p02, p02, s1Tmp, rep, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        const uint16_t srcRS1 = (rep == 1U) ? 0U : 8U;
        const uint16_t rs16   = (rep == 1U) ? 0U : 16U;
        scatter_vnchwconv_b32(VA0, VA2, rep, rs16, srcRS1);
        scatter_vnchwconv_b32(VA4, VA6, rep, rs16, srcRS1);
        pipe_barrier(PIPE_V);

        SetSmallTransposeRegister<VA2, 256U>(kOutF32Byte);
        SetSmallTransposeRegister<VA3, 256U>(kOutF32Byte + 512U);
        SetSmallTransposeRegister<VA6, 256U>(kOutF32Byte + 128U);
        SetSmallTransposeRegister<VA7, 256U>(kOutF32Byte + 640U);
        const uint16_t outRS = (rep == 1U) ? 0U : 32U;
        scatter_vnchwconv_b32(VA2, VA0, rep, outRS, rs16);
        scatter_vnchwconv_b32(VA6, VA4, rep, outRS, rs16);
        pipe_barrier(PIPE_V);

        __ubuf__ float* outF32Ptr = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kOutF32Byte));
        __ubuf__ half* out16UncompPtr = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(kCompactFByte));
        __ubuf__ half* out16Ptr = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(kOut16Byte));
        const uint32_t outElems = H_out * W_out;
        const uint32_t outUncompAligned64 = (H_out * 32U + 63U) & ~63U;
        const uint16_t out16Reps = static_cast<uint16_t>((H_out * 32U + 127U) >> 7U);
        RawCastF32ToF16Rint(out16UncompPtr, outF32Ptr, outUncompAligned64);
        pipe_barrier(PIPE_V);
        vreducev2(
            reinterpret_cast<__ubuf__ uint16_t*>(out16Ptr),
            reinterpret_cast<__ubuf__ uint16_t*>(out16UncompPtr),
            reinterpret_cast<__ubuf__ uint16_t*>(mskCompactPtr),
            out16Reps, 1U, 0U, 8U, 0U);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);

        const uint64_t yOff =
            static_cast<uint64_t>(nIdx * C_out + co) * static_cast<uint64_t>(outElems);
        __gm__ half* gmYDst = reinterpret_cast<__gm__ half*>(y) + yOff;
        if (((yOff * 2ULL) & 31ULL) == 0ULL && ((outElems * 2U) & 31U) == 0U) {
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ void*>(gmYDst),
                reinterpret_cast<__ubuf__ void*>(out16Ptr),
                0, 1U, static_cast<uint16_t>(outElems >> 4U), 0U, 0U);
        } else {
            copy_ubuf_to_gm_align_b16(gmYDst, out16Ptr, 0U, 1U, outElems * 2U, 0U, 0U, 0U, 0U);
        }
    }
#endif
}

}

#endif
