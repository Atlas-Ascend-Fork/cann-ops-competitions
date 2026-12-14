/*!
 * \file flash_attention.h
 * \brief Ascend 910B (DAV_2201) High-Performance FlashAttention Kernel (v2)
 *        - Tier-1: Ultra-low-latency Pure-AIV zero-workspace path (concurrent Q/K/V DMA, batched QK/PV, 1-instr mask)
 *        - Tier-2: Bare-Cube (LoadData + Mmad + Fixpipe) + Dual-AIV Online Softmax
 *                  * Ping-Pong even/odd separated FFTS flagIds (0..11) for zero-race 2-stage CV overlap
 *                  * 0-loop 1-instruction 64-bit bitmask causal & tail masking (crushes aiv_scalar_ratio!)
 *                  * FP16 kTile=128 single-shot Mmad for D<=128 (eliminates K-split loops)
 *                  * UB-resident O_acc + direct kv=0 load into oAcc + causal zigzag LPT balancing
 */

#ifndef FLASHATTENTION_H
#define FLASHATTENTION_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "flash_attention_tiling_data.h"
#include "flash_attention_tiling_key.h"

namespace NsFlashAttention {

using namespace AscendC;

constexpr uint8_t CC_MODE = 2; // 910B 1 AIC <-> 2 AIV intra-group sync
constexpr uint32_t WS_SLOTS = 3U;
// 3-slot ring FFTS flag IDs (strict causal total order per slot, avoiding reserved [11, 14] range):
//   S_READY[0..2]   = {0, 1, 2}   (AIC PIPE_FIX  -> AIV PIPE_MTE2)
//   P_READY[0..2]   = {3, 4, 5}   (AIV PIPE_MTE3 -> AIC PIPE_MTE2)
//   O_READY[0..2]   = {6, 7, 8}   (AIC PIPE_FIX  -> AIV PIPE_MTE2)
//   SLOT_FREE[0..2] = {9, 10, 15} (AIV PIPE_V    -> AIC PIPE_FIX)
__aicore__ __attribute__((always_inline)) inline uint16_t FlagSReady(uint32_t s) {
    return static_cast<uint16_t>(s);
}
__aicore__ __attribute__((always_inline)) inline uint16_t FlagPReady(uint32_t s) {
    return static_cast<uint16_t>(3U + s);
}
__aicore__ __attribute__((always_inline)) inline uint16_t FlagOReady(uint32_t s) {
    return static_cast<uint16_t>(6U + s);
}
__aicore__ __attribute__((always_inline)) inline uint16_t FlagSlotFree(uint32_t s) {
    return (s == 0U) ? 9U : ((s == 1U) ? 10U : 15U);
}

// 2-slot L1 Head-Resident + Per-Head Pre-Pad FFTS flag IDs (0..9, avoiding reserved [11, 14] range):
// S_FREE and P_FREE and PAD_FREE are transitively ordered by P_READY and S_READY!
constexpr uint16_t HR_FLAG_S_READY_0   = 0U;
constexpr uint16_t HR_FLAG_S_READY_1   = 1U;
constexpr uint16_t HR_FLAG_P_READY_0   = 2U;
constexpr uint16_t HR_FLAG_P_READY_1   = 3U;
constexpr uint16_t HR_FLAG_O_READY_0   = 4U;
constexpr uint16_t HR_FLAG_O_READY_1   = 5U;
constexpr uint16_t HR_FLAG_O_FREE_0    = 6U;
constexpr uint16_t HR_FLAG_O_FREE_1    = 7U;
constexpr uint16_t HR_FLAG_PAD_READY_0 = 8U;
constexpr uint16_t HR_FLAG_PAD_READY_1 = 9U;

constexpr float NEG_MASK_VAL = -1.0e30f; // Finite large negative to prevent -inf - (-inf) = NaN
constexpr float NEG_PAD_VAL  = -3.0e30f; // Strictly smaller than NEG_MASK_VAL so padding cols get 0 prob
constexpr float NEG_MASK_VAL_H = -30000.0f; // Finite FP16 large negative (min FP16 = -65504)
constexpr float NEG_PAD_VAL_H  = -45000.0f; // Strictly smaller than NEG_MASK_VAL_H in FP16 so pad cols get 0 prob

__aicore__ __attribute__((always_inline)) inline uint32_t CeilAlignU(uint32_t a, uint32_t b) {
    return ((a + b - 1U) / b) * b;
}

__aicore__ __attribute__((always_inline)) inline uint32_t CeilDivU(uint32_t a, uint32_t b) {
    return (a + b - 1U) / b;
}

template <typename U>
__aicore__ __attribute__((always_inline)) inline LocalTensor<U> StaticUb(uint32_t& off, uint32_t count, uint32_t alignBytes = 512U) {
    LocalTensor<U> t(TPosition::VECCALC, off, count);
    uint32_t bytes = CeilAlignU(count * static_cast<uint32_t>(sizeof(U)), alignBytes);
    off += bytes;
    return t;
}

// DAV_2201 48-Bank (16 bank-group, 512B cycle) phase-controlled UB allocator:
// phase256 = 0 -> [0..256B) (bank groups 0..7); phase256 = 1 -> [256..512B) (bank groups 8..15).
// Eliminates dual-source Read-Read bank-group collisions on PIPE_V while keeping UB < 187,424 B.
template <typename U>
__aicore__ __attribute__((always_inline)) inline LocalTensor<U> AllocUbPhase(uint32_t& off, uint32_t count, uint32_t phase256) {
    const uint32_t curMod = off & 511U;
    const uint32_t wantMod = (phase256 & 1U) * 256U;
    if (curMod != wantMod) {
        off += (wantMod + 512U - curMod) & 511U;
    }
    LocalTensor<U> t(TPosition::VECCALC, off, count);
    off += CeilAlignU(count * static_cast<uint32_t>(sizeof(U)), 256U);
    return t;
}

template <typename U>
__aicore__ __attribute__((always_inline)) inline LocalTensor<U> AllocUb256(uint32_t& off, uint32_t count) {
    LocalTensor<U> t(TPosition::VECCALC, off, count);
    off += CeilAlignU(count * static_cast<uint32_t>(sizeof(U)), 256U);
    return t;
}

} // namespace NsFlashAttention

#include "flash_attention_full_s.h"

namespace NsFlashAttention {

// ============================================================================
// Tier-1: Ultra-Low-Latency Pure-AIV Zero-Workspace Fast Path (S <= 32)
// ============================================================================
template <typename T>
class FlashAttentionPureAiv {
public:
    // Cold fallback for S > 8, S < 2, D > 32, or non-32B-aligned D (keeps FlashAttention_0 entry < 2.2 KiB!)
    static __aicore__ __attribute__((noinline, aligned(128))) void RunGeneral(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR maskAddr, GM_ADDR outAddr, const FlashAttentionTilingData* td) {
        const uint32_t totalHeads = td->totalTasks;
        const uint32_t workerId = static_cast<uint32_t>(get_block_idx());
        const uint32_t workerCnt = td->usedCores;
        if (workerId >= totalHeads) {
            return;
        }
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t sPad = CeilAlignU(S, 8U);     // <= 32
        const uint32_t dPad = CeilAlignU(D, 8U);     // <= 256
        const uint32_t isCausal = td->isCausal;
        const uint32_t hasMask = td->hasMask;
        const float scale = td->scale;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const uint64_t maskBatchStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(S);

        GlobalTensor<T> qGm, kGm, vGm, mGm, oGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        if (hasMask != 0U) {
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(maskAddr));
        }
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        const uint32_t rowBytes = D * static_cast<uint32_t>(sizeof(T));
        const uint32_t dPadBytes = dPad * static_cast<uint32_t>(sizeof(T));
        const uint8_t dRightPad = static_cast<uint8_t>((CeilAlignU(rowBytes, 32U) - rowBytes) / static_cast<uint32_t>(sizeof(T)));
        const uint16_t dDstGapBlk = static_cast<uint16_t>((dPadBytes - CeilAlignU(rowBytes, 32U)) / 32U);
        const bool dAligned32 = ((rowBytes & 31U) == 0U) && (D == dPad);

        const uint32_t mRowBytes = S * static_cast<uint32_t>(sizeof(T));
        const uint32_t sPadBytes = sPad * static_cast<uint32_t>(sizeof(T));
        const uint8_t mRightPad = static_cast<uint8_t>((CeilAlignU(mRowBytes, 32U) - mRowBytes) / static_cast<uint32_t>(sizeof(T)));
        const uint16_t mDstGapBlk = static_cast<uint16_t>((sPadBytes - CeilAlignU(mRowBytes, 32U)) / 32U);

        const bool useBatchedTiny = (S <= 16U && dPad <= 64U);
        uint32_t ubOff = 0U;
        LocalTensor<float> qF32   = StaticUb<float>(ubOff, sPad * dPad);
        LocalTensor<float> kF32   = StaticUb<float>(ubOff, sPad * dPad);
        LocalTensor<float> vF32   = StaticUb<float>(ubOff, sPad * dPad);
        LocalTensor<float> oF32   = StaticUb<float>(ubOff, sPad * dPad);
        LocalTensor<float> tmpF32 = StaticUb<float>(ubOff, useBatchedTiny ? (S * S * dPad) : (sPad * dPad));
        LocalTensor<float> sMat   = StaticUb<float>(ubOff, sPad * sPad);
        LocalTensor<float> mF32   = StaticUb<float>(ubOff, (hasMask != 0U) ? (sPad * sPad) : 64U);
        LocalTensor<T> qRaw = StaticUb<T>(ubOff, std::is_same_v<T, half> ? (sPad * dPad) : 64U);
        LocalTensor<T> kRaw = StaticUb<T>(ubOff, std::is_same_v<T, half> ? (sPad * dPad) : 64U);
        LocalTensor<T> vRaw = StaticUb<T>(ubOff, std::is_same_v<T, half> ? (sPad * dPad) : 64U);
        LocalTensor<T> mRaw = StaticUb<T>(ubOff, (std::is_same_v<T, half> && hasMask != 0U) ? (sPad * sPad) : 64U);
        LocalTensor<float> brcbUb = StaticUb<float>(ubOff, useBatchedTiny ? (S * sPad * 8U) : (sPad * 8U));
        LocalTensor<float> rowMax = StaticUb<float>(ubOff, sPad);
        LocalTensor<float> rowSum = StaticUb<float>(ubOff, sPad);
        LocalTensor<float> onesUb = StaticUb<float>(ubOff, sPad);
        LocalTensor<float> negMaskUb = StaticUb<float>(ubOff, 64U);
        LocalTensor<float> negPadUb  = StaticUb<float>(ubOff, 64U);
        LocalTensor<uint8_t> causalMaskUb = StaticUb<uint8_t>(ubOff, sPad * 8U);
        LocalTensor<uint8_t> padMaskUb    = StaticUb<uint8_t>(ubOff, sPad * 8U);

        SetMaskNorm();
        if (isCausal != 0U) {
            LocalTensor<uint64_t> cU64 = causalMaskUb.ReinterpretCast<uint64_t>();
            for (uint32_t r = 0U; r < S; ++r) {
                cU64.SetValue(r, ~((1ULL << (r + 1U)) - 1ULL));
            }
        }
        if (S < sPad) {
            LocalTensor<uint64_t> pU64 = padMaskUb.ReinterpretCast<uint64_t>();
            const uint64_t pMask = ~((1ULL << S) - 1ULL);
            for (uint32_t r = 0U; r < S; ++r) {
                pU64.SetValue(r, pMask);
            }
        }
        if (isCausal != 0U || S < sPad) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        Duplicate(onesUb, 1.0f, sPad);
        if (isCausal != 0U) Duplicate(negMaskUb, NEG_MASK_VAL, 64U);
        if (S < sPad) Duplicate(negPadUb, NEG_PAD_VAL, 64U);

        const uint8_t dBlk = static_cast<uint8_t>(dPad / 8U);
        const uint8_t sBlk = static_cast<uint8_t>(sPad / 8U);

        for (uint32_t head = workerId; head < totalHeads; head += workerCnt) {
            const uint64_t hOff = static_cast<uint64_t>(head) * headStride;
            const uint32_t b = head / N;
            if constexpr (std::is_same_v<T, half>) {
                if (dAligned32) {
                    DataCopy(qRaw, qGm[hOff], S * D);
                    DataCopy(kRaw, kGm[hOff], S * D);
                    DataCopy(vRaw, vGm[hOff], S * D);
                } else {
                    DataCopyExtParams cpQKV{static_cast<uint16_t>(S), rowBytes, 0U, dDstGapBlk, 0U};
                    DataCopyPadExtParams<half> padQKV{true, 0U, dRightPad, static_cast<half>(0.0f)};
                    DataCopyPad(qRaw, qGm[hOff], cpQKV, padQKV);
                    DataCopyPad(kRaw, kGm[hOff], cpQKV, padQKV);
                    DataCopyPad(vRaw, vGm[hOff], cpQKV, padQKV);
                }
                if (hasMask != 0U) {
                    DataCopyExtParams cpM{static_cast<uint16_t>(S), mRowBytes, 0U, mDstGapBlk, 0U};
                    DataCopyPadExtParams<half> padM{true, 0U, mRightPad, static_cast<half>(0.0f)};
                    DataCopyPad(mRaw, mGm[static_cast<uint64_t>(b) * maskBatchStride], cpM, padM);
                }
            } else {
                if (dAligned32) {
                    DataCopy(qF32, qGm[hOff], S * D);
                    DataCopy(kF32, kGm[hOff], S * D);
                    DataCopy(vF32, vGm[hOff], S * D);
                } else {
                    DataCopyExtParams cpQKV{static_cast<uint16_t>(S), rowBytes, 0U, dDstGapBlk, 0U};
                    DataCopyPadExtParams<float> padQKV{true, 0U, dRightPad, 0.0f};
                    DataCopyPad(qF32, qGm[hOff], cpQKV, padQKV);
                    DataCopyPad(kF32, kGm[hOff], cpQKV, padQKV);
                    DataCopyPad(vF32, vGm[hOff], cpQKV, padQKV);
                }
                if (hasMask != 0U) {
                    DataCopyExtParams cpM{static_cast<uint16_t>(S), mRowBytes, 0U, mDstGapBlk, 0U};
                    DataCopyPadExtParams<float> padM{true, 0U, mRightPad, 0.0f};
                    DataCopyPad(mF32, mGm[static_cast<uint64_t>(b) * maskBatchStride], cpM, padM);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (std::is_same_v<T, half>) {
                Cast(qF32, qRaw, RoundMode::CAST_NONE, S * dPad);
                Cast(kF32, kRaw, RoundMode::CAST_NONE, S * dPad);
                Cast(vF32, vRaw, RoundMode::CAST_NONE, S * dPad);
                if (hasMask != 0U) {
                    Cast(mF32, mRaw, RoundMode::CAST_NONE, S * sPad);
                }
                PipeBarrier<PIPE_V>();
            }
            Muls(qF32, qF32, scale, S * dPad);
            PipeBarrier<PIPE_V>();

            if (useBatchedTiny) {
                const BinaryRepeatParams mulP{1, 1, 1, dBlk, 0, dBlk};
                SetVectorMask<float>(dPad);
                for (uint32_t i = 0U; i < S; ++i) {
                    Mul<float, false>(tmpF32[i * S * dPad], qF32[i * dPad], kF32, dPad, static_cast<uint8_t>(S), mulP);
                }
                PipeBarrier<PIPE_V>();
                if (S == sPad) {
                    WholeReduceSum<float, false>(sMat, tmpF32, dPad, static_cast<int32_t>(S * S), 1, 1, dBlk);
                } else {
                    for (uint32_t i = 0U; i < S; ++i) {
                        WholeReduceSum<float, false>(sMat[i * sPad], tmpF32[i * S * dPad], dPad, static_cast<int32_t>(S), 1, 1, dBlk);
                    }
                }
                PipeBarrier<PIPE_V>();
            } else if (dPad <= 64U) {
                const BinaryRepeatParams mulP{1, 1, 1, dBlk, 0, dBlk};
                for (uint32_t i = 0U; i < S; ++i) {
                    Mul(tmpF32, qF32[i * dPad], kF32, dPad, static_cast<uint8_t>(S), mulP);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(sMat[i * sPad], tmpF32, dPad, static_cast<int32_t>(S), 1, 1, dBlk);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                for (uint32_t i = 0U; i < S; ++i) {
                    BinaryRepeatParams mul0{1, 1, 1, 8, 0, dBlk};
                    Mul(tmpF32, qF32[i * dPad], kF32, 64, static_cast<uint8_t>(S), mul0);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t dOff = 64U; dOff < dPad; dOff += 64U) {
                        uint32_t chunk = (dPad - dOff < 64U) ? (dPad - dOff) : 64U;
                        BinaryRepeatParams mulN{1, 1, 1, 8, 0, dBlk};
                        Mul(oF32, qF32[i * dPad + dOff], kF32[dOff], chunk, static_cast<uint8_t>(S), mulN);
                        PipeBarrier<PIPE_V>();
                        BinaryRepeatParams addN{1, 1, 1, 8, 8, 8};
                        Add(tmpF32, tmpF32, oF32, chunk, static_cast<uint8_t>(S), addN);
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceSum(sMat[i * sPad], tmpF32, 64, static_cast<int32_t>(S), 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
            }

            if (hasMask != 0U) {
                Add(sMat, sMat, mF32, S * sPad);
                PipeBarrier<PIPE_V>();
                Maxs(sMat, sMat, NEG_MASK_VAL, S * sPad);
                PipeBarrier<PIPE_V>();
            }
            if (isCausal != 0U) {
                Select(sMat, causalMaskUb, negMaskUb, sMat, SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       sPad, static_cast<uint8_t>(S), {1, 1, 1, sBlk, 0, sBlk});
                PipeBarrier<PIPE_V>();
            }
            if (S < sPad) {
                Select(sMat, padMaskUb, negPadUb, sMat, SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       sPad, static_cast<uint8_t>(S), {1, 1, 1, sBlk, 0, sBlk});
                PipeBarrier<PIPE_V>();
            }

            WholeReduceMax(rowMax, sMat, sPad, static_cast<int32_t>(S), 1, 1, sBlk, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Brcb(brcbUb, rowMax, static_cast<uint8_t>(sPad / 8U), {1, 8});
            PipeBarrier<PIPE_V>();
            Sub(sMat, sMat, brcbUb, sPad, static_cast<uint8_t>(S), {1, 1, 0, sBlk, sBlk, 1});
            PipeBarrier<PIPE_V>();
            Exp(sMat, sMat, S * sPad);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rowSum, sMat, sPad, static_cast<int32_t>(S), 1, 1, sBlk);
            PipeBarrier<PIPE_V>();
            if (hasMask != 0U) {
                Maxs(rowSum, rowSum, 1.0e-30f, sPad);
                PipeBarrier<PIPE_V>();
            }
            Div(rowSum, onesUb, rowSum, sPad);
            PipeBarrier<PIPE_V>();
            Brcb(brcbUb, rowSum, static_cast<uint8_t>(sPad / 8U), {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(sMat, sMat, brcbUb, sPad, static_cast<uint8_t>(S), {1, 1, 0, sBlk, sBlk, 1});
            PipeBarrier<PIPE_V>();

            if (useBatchedTiny) {
                const uint8_t sliceBlk = static_cast<uint8_t>(S * dBlk);
                Brcb(brcbUb, sMat, static_cast<uint8_t>((S * sPad) / 8U), {1, 8});
                PipeBarrier<PIPE_V>();
                const BinaryRepeatParams pvMulP{1, 1, 0, dBlk, dBlk, 1};
                SetVectorMask<float>(dPad);
                for (uint32_t i = 0U; i < S; ++i) {
                    Mul<float, false>(tmpF32[i * S * dPad], vF32, brcbUb[i * sPad * 8U], dPad, static_cast<uint8_t>(S), pvMulP);
                }
                PipeBarrier<PIPE_V>();
                uint32_t active = S;
                while (active > 1U) {
                    uint32_t halfR = active >> 1U;
                    uint32_t chunkElems = halfR * dPad;
                    if (chunkElems <= 64U) {
                        Add(tmpF32, tmpF32, tmpF32[chunkElems], chunkElems, static_cast<uint8_t>(S),
                            {1, 1, 1, sliceBlk, sliceBlk, sliceBlk});
                    } else {
                        for (uint32_t i = 0U; i < S; ++i) {
                            uint32_t base = i * S * dPad;
                            Add(tmpF32[base], tmpF32[base], tmpF32[base + chunkElems], chunkElems);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    if ((active & 1U) != 0U) {
                        Add(tmpF32, tmpF32, tmpF32[(active - 1U) * dPad], dPad, static_cast<uint8_t>(S),
                            {1, 1, 1, sliceBlk, sliceBlk, sliceBlk});
                        PipeBarrier<PIPE_V>();
                    }
                    active = halfR;
                }
                Adds(oF32, tmpF32, 0.0f, dPad, static_cast<uint8_t>(S), {1, 1, dBlk, sliceBlk});
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t i = 0U; i < S; ++i) {
                    Brcb(brcbUb, sMat[i * sPad], static_cast<uint8_t>(sPad / 8U), {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t dOff = 0U; dOff < dPad; dOff += 64U) {
                        uint32_t chunk = (dPad - dOff < 64U) ? (dPad - dOff) : 64U;
                        BinaryRepeatParams pvMulP{1, 1, 0, dBlk, dBlk, 1};
                        Mul(tmpF32[dOff], vF32[dOff], brcbUb, chunk, static_cast<uint8_t>(S), pvMulP);
                    }
                    PipeBarrier<PIPE_V>();
                    uint32_t active = S;
                    while (active > 1U) {
                        uint32_t halfR = active >> 1U;
                        Add(tmpF32, tmpF32, tmpF32[halfR * dPad], halfR * dPad);
                        PipeBarrier<PIPE_V>();
                        if ((active & 1U) != 0U) {
                            Add(tmpF32, tmpF32, tmpF32[(active - 1U) * dPad], dPad);
                            PipeBarrier<PIPE_V>();
                        }
                        active = halfR;
                    }
                    DataCopy(oF32[i * dPad], tmpF32, dPad);
                    PipeBarrier<PIPE_V>();
                }
            }

            if constexpr (std::is_same_v<T, half>) {
                Cast(qRaw, oF32, RoundMode::CAST_NONE, S * dPad);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                if (dAligned32) {
                    DataCopy(oGm[hOff], qRaw, S * D);
                } else {
                    DataCopyExtParams cpOut{static_cast<uint16_t>(S), rowBytes, dDstGapBlk, 0U, 0U};
                    DataCopyPad(oGm[hOff], qRaw, cpOut);
                }
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                if (dAligned32) {
                    DataCopy(oGm[hOff], oF32, S * D);
                } else {
                    DataCopyExtParams cpOut{static_cast<uint16_t>(S), rowBytes, dDstGapBlk, 0U, 0U};
                    DataCopyPad(oGm[hOff], oF32, cpOut);
                }
            }
            if (head + workerCnt < totalHeads) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
    }

    // Cold general fallback for TinyNoMask (D != 16 on FP16, or FP32): noinline keeps hot PC0 <1.4 KiB!
    static __aicore__ __attribute__((noinline)) void RunTinyNoMaskGeneral(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, const FlashAttentionTilingData* td) {
        const uint32_t workerId = static_cast<uint32_t>(get_block_idx());
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t isCausal = td->isCausal;
        const float scale = td->scale;
        const uint32_t sdElems = S * D;
        const uint64_t hOff = static_cast<uint64_t>(workerId) * sdElems;

        GlobalTensor<T> qGm, kGm, vGm, oGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        LocalTensor<float>   qF32(TPosition::VECCALC,       0U, 256U);
        LocalTensor<float>   kF32(TPosition::VECCALC,    1280U, 256U);
        LocalTensor<float>   vF32(TPosition::VECCALC,    2560U, 256U);
        LocalTensor<float>   oF32(TPosition::VECCALC,    3584U, 256U);
        LocalTensor<float>   tmpF32(TPosition::VECCALC,  4608U, 2048U);
        LocalTensor<float>   sMat(TPosition::VECCALC,   12800U, 64U);
        LocalTensor<float>   brcbUb(TPosition::VECCALC, 13056U, 512U);
        LocalTensor<float>   brcbInv(TPosition::VECCALC,15104U, 64U);
        LocalTensor<T>       qRaw(TPosition::VECCALC,   15360U, 256U);
        LocalTensor<T>       kRaw(TPosition::VECCALC,   15872U, 256U);
        LocalTensor<T>       vRaw(TPosition::VECCALC,   16384U, 256U);
        LocalTensor<float>   rowMax(TPosition::VECCALC, 16896U, 64U);
        LocalTensor<float>   rowSum(TPosition::VECCALC, 17152U, 64U);
        LocalTensor<float>   onesUb(TPosition::VECCALC, 17408U, 64U);
        LocalTensor<float>   negMaskUb(TPosition::VECCALC, 17664U, 64U);
        LocalTensor<uint8_t> maskUb(TPosition::VECCALC,    17920U, 64U);
        LocalTensor<float>   red1(TPosition::VECCALC,      18176U, 256U);
        LocalTensor<float>   red2(TPosition::VECCALC,      19200U, 128U);

        if constexpr (std::is_same_v<T, half>) {
            DataCopy(qRaw, qGm[hOff], sdElems);
            DataCopy(kRaw, kGm[hOff], sdElems);
            DataCopy(vRaw, vGm[hOff], sdElems);
        } else {
            DataCopy(qF32, qGm[hOff], sdElems);
            DataCopy(kF32, kGm[hOff], sdElems);
            DataCopy(vF32, vGm[hOff], sdElems);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        SetMaskNorm();
        const bool needMask = (isCausal != 0U) || (S < 8U);
        if (needMask) {
            uint64_t cm64 = (isCausal != 0U) ? 0x0080C0E0F0F8FCFEULL : 0ULL;
            if (S < 8U) {
                const uint64_t rowP = (0xFFULL << S) & 0xFFULL;
                cm64 |= (rowP * 0x0101010101010101ULL) | (~0ULL << (S * 8U));
            }
            maskUb.ReinterpretCast<uint64_t>().SetValue(0U, cm64);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
        }
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
        if (needMask) {
            Duplicate<float, false>(negMaskUb, NEG_MASK_VAL, 64U, 1U, 1U, 8U);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint8_t sdReps = static_cast<uint8_t>((sdElems + 63U) >> 6U);
        if constexpr (std::is_same_v<T, half>) {
            Cast<float, half, false>(qF32, qRaw, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 8, 4});
            Cast<float, half, false>(kF32, kRaw, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 8, 4});
            Cast<float, half, false>(vF32, vRaw, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
        }
        Muls<float, false>(qF32, qF32, scale, 64U, sdReps, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();

        const uint8_t dBlk = static_cast<uint8_t>(D >> 3U);
        const BinaryRepeatParams mulP{1, 1, 1, dBlk, 0, dBlk};
        const uint64_t dMask64 = (1ULL << D) - 1ULL;
        const uint32_t qkRowStride = 8U * D;
        SetVectorMask<float>(0ULL, dMask64);
        for (uint32_t i = 0U; i < S; ++i) {
            const uint8_t kReps = static_cast<uint8_t>((isCausal != 0U) ? (i + 1U) : S);
            Mul<float, false>(tmpF32[i * qkRowStride], qF32[i * D], kF32, D, kReps, mulP);
        }
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        if (D == 16U) {
            BlockReduceSum<float, false>(red1, tmpF32, static_cast<uint8_t>(2U * S), 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            PairReduceSum<float, false>(sMat, red1, static_cast<uint8_t>(CeilDivU(16U * S, 64U)), 64U, 1U, 1U, 8U);
        } else {
            BlockReduceSum<float, false>(red1, tmpF32, static_cast<uint8_t>(4U * S), 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            PairReduceSum<float, false>(red2, red1, static_cast<uint8_t>(CeilDivU(32U * S, 64U)), 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            PairReduceSum<float, false>(sMat, red2, static_cast<uint8_t>(CeilDivU(16U * S, 64U)), 64U, 1U, 1U, 8U);
        }
        PipeBarrier<PIPE_V>();

        if (needMask) {
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Select(sMat, maskUb, negMaskUb, sMat, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 1U, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        BlockReduceMax<float, false>(rowMax, sMat, 1U, 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 1U, 8U, 1U);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(sMat, sMat, brcbUb, 64U, 1U, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Exp<float, false>(sMat, sMat, 64U, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();

        BlockReduceSum<float, false>(rowSum, sMat, 1U, 64U, 1U, 1U, 8U);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(sMat.GetPhyAddr()), 1U, 8U, static_cast<uint8_t>(S));
        PipeBarrier<PIPE_V>();

        SetVectorMask<float>(0ULL, 0xFFULL);
        Div<float, false>(rowSum, onesUb, rowSum, 8U, 1U, {1, 1, 1, 8, 8, 8});
        SetVectorMask<float>(0ULL, dMask64);
        const BinaryRepeatParams pvMulP{1, 1, 0, dBlk, dBlk, 1};
        for (uint32_t i = 0U; i < S; ++i) {
            Mul<float, false>(tmpF32[i * sdElems], vF32, brcbUb[i * 64U], D, static_cast<uint8_t>(S), pvMulP);
        }
        PipeBarrier<PIPE_V>();

        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbInv.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 1U, 8U, 1U);
        const uint8_t sliceBlk = static_cast<uint8_t>(S * dBlk);
        const BinaryRepeatParams foldP{1, 1, 1, sliceBlk, sliceBlk, sliceBlk};
        if (S > 4U) {
            const uint32_t rem4 = (S - 4U) * D;
            if (rem4 <= 64U) {
                SetVectorMask<float>(0ULL, (rem4 == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << rem4) - 1ULL));
                Add<float, false>(tmpF32, tmpF32, tmpF32[4U * D], rem4, static_cast<uint8_t>(S), foldP);
            } else {
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Add<float, false>(tmpF32, tmpF32, tmpF32[4U * D], 64U, static_cast<uint8_t>(S), foldP);
                const uint32_t rTail = rem4 - 64U;
                SetVectorMask<float>(0ULL, (rTail == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << rTail) - 1ULL));
                Add<float, false>(tmpF32[64U], tmpF32[64U], tmpF32[4U * D + 64U], rTail, static_cast<uint8_t>(S), foldP);
            }
            PipeBarrier<PIPE_V>();
        }
        if (S > 2U) {
            const uint32_t rem2 = ((S >= 4U) ? 2U : 1U) * D;
            SetVectorMask<float>(0ULL, (rem2 == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << rem2) - 1ULL));
            Add<float, false>(tmpF32, tmpF32, tmpF32[2U * D], rem2, static_cast<uint8_t>(S), foldP);
            PipeBarrier<PIPE_V>();
        }
        SetVectorMask<float>(0ULL, dMask64);
        Add<float, false>(oF32, tmpF32, tmpF32[D], D, static_cast<uint8_t>(S), {1, 1, 1, dBlk, sliceBlk, sliceBlk});
        PipeBarrier<PIPE_V>();

        Mul<float, false>(oF32, oF32, brcbInv, D, static_cast<uint8_t>(S), {1, 1, 0, dBlk, dBlk, 1});
        if constexpr (std::is_same_v<T, half>) {
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Cast<half, float, false>(qRaw, oF32, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 4, 8});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(oGm[hOff], qRaw, sdElems);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(oGm[hOff], oF32, sdElems);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    // Ultra-Lean <1.4 KiB Inline-PC0 FP32-Compute D=16 No-Mask Tiny Fast Path (2 <= S <= 8, D == 16, half: #01!)
    // - Compile-time D=16, dBlk=2, dMask=0xFFFFULL, qkRowStride=128 (0 D=32 / rem4>64 bloat in PC0!)
    // Dedicated ultra-lean Pure-FP16 Tiny No-Mask Fast Path (#01: S<=8, D=16, FP16):
    // - Pure FP16 QK^T + Softmax + V^T PV: ZERO Cast instructions, ZERO onesUb, 9 barriers (down from 12)!
    // - Split MTE2: Q+K (ID0) -> immediate QK while V (ID1) overlaps QK+Softmax!
    static __aicore__ __attribute__((always_inline)) inline void RunTinyNoMask(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr, GM_ADDR outAddr,
        uint32_t totalTasks, uint32_t S, uint32_t D, uint32_t isCausal, float scale) {
        const uint32_t workerId = static_cast<uint32_t>(get_block_idx());
        if constexpr (std::is_same_v<T, half>) {
            if (D == 16U && scale >= 0.05f && scale <= 4.0f) {
                const half scaleH = static_cast<half>(scale);
                const half negScaleH = static_cast<half>(-scale);
                const half negMaskH = static_cast<half>(-6000.0f);
                const uint32_t sdElems = S << 4U;
                const uint64_t hOff = static_cast<uint64_t>(workerId) * sdElems;

                GlobalTensor<half> qGm, kGm, vGm, oGm;
                qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr));
                kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr));
                vGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr));
                oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outAddr));

                LocalTensor<half>    tmpH(TPosition::VECCALC,        0U, 2048U); // 4096 B, G0
                LocalTensor<half>    sMatH(TPosition::VECCALC,    4352U,  128U); //  256 B, G8
                LocalTensor<half>    brcbH(TPosition::VECCALC,    4608U,  128U); //  256 B, G0 (anti-phase w/ sMatH & sScaledH)
                LocalTensor<half>    sScaledH(TPosition::VECCALC, 4864U,  128U); //  256 B, G8 (anti-phase w/ brcbH & vRawT)
                LocalTensor<half>    vRawT(TPosition::VECCALC,    5120U,  256U); //  512 B, G0
                LocalTensor<half>    oH(TPosition::VECCALC,       5632U,  128U); //  256 B, G0 (anti-phase w/ brcbSumH)
                LocalTensor<half>    brcbSumH(TPosition::VECCALC, 5888U,  128U); //  256 B, G8
                LocalTensor<half>    qRaw(TPosition::VECCALC,     6144U,  128U); //  256 B, G0
                LocalTensor<half>    kRaw(TPosition::VECCALC,     6400U,  128U); //  256 B, G8
                LocalTensor<half>    vRaw(TPosition::VECCALC,     6656U,  256U); //  512 B, G0
                LocalTensor<half>    rowMaxH(TPosition::VECCALC,  7168U,  128U); //  256 B, G0
                LocalTensor<half>    rowSumH(TPosition::VECCALC,  7424U,  128U); //  256 B, G8
                LocalTensor<half>    negMaskUb(TPosition::VECCALC,7680U,  128U); //  256 B, G0
                LocalTensor<uint8_t> maskUb(TPosition::VECCALC,   7936U,   64U); //   64 B, G8

                DataCopy(qRaw, qGm[hOff], sdElems);
                DataCopy(kRaw, kGm[hOff], sdElems);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(vRaw, vGm[hOff], sdElems);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                // Hidden under MTE2: 128-bit causal+pad mask (cols 8..15 always masked -> 1-rep FP16 Softmax!) & VA0..VA3
                SetMaskNorm();
                uint64_t lo64 = (isCausal != 0U) ? 0xFFF0FFF8FFFCFFFEULL : 0xFF00FF00FF00FF00ULL;
                uint64_t hi64 = (isCausal != 0U) ? 0xFF00FF80FFC0FFE0ULL : 0xFF00FF00FF00FF00ULL;
                if (S < 8U) {
                    const uint64_t rowP16 = static_cast<uint64_t>((0xFFU << S) & 0xFFU);
                    const uint64_t padAll = rowP16 * 0x0001000100010001ULL;
                    lo64 |= padAll;
                    hi64 |= padAll;
                    if (S < 4U) {
                        lo64 |= (~0ULL << (S * 16U));
                        hi64 = ~0ULL;
                    } else {
                        hi64 |= (~0ULL << ((S - 4U) * 16U));
                    }
                }
                LocalTensor<uint64_t> m64 = maskUb.ReinterpretCast<uint64_t>();
                m64.SetValue(0U, lo64);
                m64.SetValue(1U, hi64);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                {
                    uint64_t srcV[16], dstV[16];
#pragma unroll
                    for (uint32_t r = 0U; r < 16U; ++r) {
                        srcV[r] = static_cast<uint64_t>(vRaw.GetPhyAddr()) + ((r < 8U) ? (r * 32ULL) : 0ULL);
                        dstV[r] = static_cast<uint64_t>(vRawT.GetPhyAddr()) + r * 32ULL;
                    }
                    set_va_reg_sb(VA0, dstV);
                    set_va_reg_sb(VA1, dstV + 8U);
                    set_va_reg_sb(VA2, srcV);
                    set_va_reg_sb(VA3, srcV + 8U);
                }
                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                Duplicate<half, false>(negMaskUb, negMaskH, 128U, 1U, 1U, 8U);

                // Native FP16 QK^T -> stride-32B sMatH[r*16 + 0..7] (dstRepStride=2)!
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetVectorMask<half>(0ULL, 0xFFFFULL);
                uint8_t kReps = static_cast<uint8_t>((isCausal != 0U) ? 1U : S);
                const uint8_t kStep = static_cast<uint8_t>(isCausal != 0U ? 1U : 0U);
                for (uint32_t i = 0U; i < S; ++i) {
                    Mul<half, false>(tmpH[i * 128U], qRaw[i * 16U], kRaw, 16U, kReps, {1, 1, 1, 1, 0, 1});
                    kReps += kStep;
                }
                PipeBarrier<PIPE_V>();
                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                BlockReduceSum<half, false>(sMatH, tmpH, static_cast<uint8_t>(S), 128U, 2U, 1U, 8U);
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                Select(sMatH, maskUb, negMaskUb, sMatH, SELMODE::VSEL_TENSOR_TENSOR_MODE, 128U, 1U, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();

                // Overlap 1-rep FP16 RowMax + Muls(scale) + V zero-pad (when S < 8)!
                BlockReduceMax<half, false>(rowMaxH, sMatH, 1U, 128U, 1U, 1U, 8U);
                Muls<half, false>(sScaledH, sMatH, scaleH, 128U, 1U, {1, 1, 8, 8});
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (S < 8U) {
                    Duplicate<half, false>(vRaw[S * 16U], static_cast<half>(0.0f), 128U, 1U, 1U, 8U);
                }
                PipeBarrier<PIPE_V>();

                // Overlap vbrcb<uint16_t>(rowMaxH) + 1-instr V^T transpose (already FP16 -> 0 Cast!)
                vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbH.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 1U, 8U, 1U);
                scatter_vnchwconv_b16(VA0, VA2, 1U, 0U, 0U);
                PipeBarrier<PIPE_V>();

                Axpy<half, half, false>(sScaledH, brcbH, negScaleH, 128U, 1U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();

                Exp<half, false>(sScaledH, sScaledH, 128U, 1U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();

                // Overlap 1-rep rowSumH + zero-loop interleaved FP16 V^T PV Mul!
                BlockReduceSum<half, false>(rowSumH, sScaledH, 1U, 128U, 1U, 1U, 8U);
                Mul<half, false>(tmpH,        vRawT,       sScaledH, 128U, static_cast<uint8_t>(S), {1, 1, 0, 16, 0, 1});
                Mul<half, false>(tmpH[128U],  vRawT[128U], sScaledH, 128U, static_cast<uint8_t>(S), {1, 1, 0, 16, 0, 1});
                PipeBarrier<PIPE_V>();

                // Overlap vbrcb(rowSumH) + single-instr contiguous 2*S BlockReduceSum<half> -> 1-rep Div<half> -> direct MTE3!
                vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbSumH.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(rowSumH.GetPhyAddr()), 1U, 8U, 1U);
                BlockReduceSum<half, false>(oH, tmpH, static_cast<uint8_t>(2U * S), 128U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();

                Div<half, false>(oH, oH, brcbSumH, 128U, 1U, {1, 1, 1, 8, 8, 8});
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(oGm[hOff], oH, sdElems);
                PipeBarrier<PIPE_MTE3>();
                return;
            }
        }
        FlashAttentionTilingData tdVal;
        tdVal.totalTasks = totalTasks;
        tdVal.S = S;
        tdVal.D = D;
        tdVal.isCausal = isCausal;
        tdVal.scale = scale;
        RunTinyNoMaskGeneral(qAddr, kAddr, vAddr, outAddr, &tdVal);
    }

    // Cold general fallback for TinyMasked (D != 32 or FP16): noinline keeps hot FP32 D=32 PC0 <1.5 KiB!
    static __aicore__ __attribute__((noinline)) void RunTinyMaskedGeneral(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR maskAddr, GM_ADDR outAddr, const FlashAttentionTilingData* td) {
        const uint32_t workerId = static_cast<uint32_t>(get_block_idx());
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t isCausal = td->isCausal;
        const float scale = td->scale;
        constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
        const uint32_t sdElems = S * D;
        const uint64_t hOff = static_cast<uint64_t>(workerId) * sdElems;

        GlobalTensor<T> qGm, kGm, vGm, mGm, oGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        mGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(maskAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        LocalTensor<float>    qF32(TPosition::VECCALC,       0U, 256U);
        LocalTensor<float>    kF32(TPosition::VECCALC,    1280U, 256U);
        LocalTensor<float>    vF32(TPosition::VECCALC,    2560U, 256U);
        LocalTensor<float>    oF32(TPosition::VECCALC,    3584U, 256U);
        LocalTensor<float>    tmpF32(TPosition::VECCALC,  4608U, 2048U);
        LocalTensor<float>    sMat(TPosition::VECCALC,   12800U, 64U);
        LocalTensor<float>    mF32(TPosition::VECCALC,   13056U, 64U);
        LocalTensor<float>    mTmpF(TPosition::VECCALC,  13312U, 64U);
        LocalTensor<float>    brcbUb(TPosition::VECCALC, 13568U, 512U);
        LocalTensor<float>    brcbInv(TPosition::VECCALC,15616U, 64U);
        LocalTensor<T>        qRaw(TPosition::VECCALC,   15872U, 256U);
        LocalTensor<T>        kRaw(TPosition::VECCALC,   16384U, 256U);
        LocalTensor<T>        vRaw(TPosition::VECCALC,   16896U, 256U);
        LocalTensor<T>        mRaw(TPosition::VECCALC,   17408U, 64U);
        LocalTensor<float>    rowMax(TPosition::VECCALC, 17664U, 64U);
        LocalTensor<float>    rowSum(TPosition::VECCALC, 17920U, 64U);
        LocalTensor<float>    onesUb(TPosition::VECCALC, 18176U, 64U);
        LocalTensor<float>    negMaskUb(TPosition::VECCALC, 18432U, 64U);
        LocalTensor<float>    negPadUb(TPosition::VECCALC,  18688U, 64U);
        LocalTensor<uint8_t>  maskUb(TPosition::VECCALC,    18944U, 64U);
        LocalTensor<uint8_t>  padUb(TPosition::VECCALC,     19200U, 64U);
        LocalTensor<uint32_t> gOff(TPosition::VECCALC,      19456U, 64U);
        LocalTensor<float>    red1(TPosition::VECCALC,      19712U, 256U);
        LocalTensor<float>    red2(TPosition::VECCALC,      20736U, 128U);

        const uint64_t mBase = static_cast<uint64_t>(workerId / N) * (S * S);
        if constexpr (std::is_same_v<T, half>) {
            DataCopy(qRaw, qGm[hOff], sdElems);
            DataCopy(kRaw, kGm[hOff], sdElems);
            DataCopy(vRaw, vGm[hOff], sdElems);
            if (S == 8U) {
                DataCopy(mRaw, mGm[mBase], 64U);
            } else {
                const uint32_t mBytes = S * S * EB;
                const uint8_t rPad = static_cast<uint8_t>((CeilAlignU(mBytes, 32U) - mBytes) / EB);
                DataCopyExtParams cp1{1U, mBytes, 0U, 0U, 0U};
                DataCopyPadExtParams<half> pad1{rPad != 0U, 0U, rPad, static_cast<half>(0.0f)};
                DataCopyPad(mRaw, mGm[mBase], cp1, pad1);
            }
        } else {
            DataCopy(qF32, qGm[hOff], sdElems);
            DataCopy(kF32, kGm[hOff], sdElems);
            DataCopy(vF32, vGm[hOff], sdElems);
            LocalTensor<float>& mDstF = (S == 8U) ? mF32 : mTmpF;
            if (S == 8U) {
                DataCopy(mDstF, mGm[mBase], 64U);
            } else {
                const uint32_t mBytes = S * S * EB;
                const uint8_t rPad = static_cast<uint8_t>((CeilAlignU(mBytes, 32U) - mBytes) / EB);
                DataCopyExtParams cp1{1U, mBytes, 0U, 0U, 0U};
                DataCopyPadExtParams<float> pad1{rPad != 0U, 0U, rPad, 0.0f};
                DataCopyPad(mDstF, mGm[mBase], cp1, pad1);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        SetMaskNorm();
        const bool needPad = (S < 8U);
        if (isCausal != 0U) {
            maskUb.ReinterpretCast<uint64_t>().SetValue(0U, 0x0080C0E0F0F8FCFEULL);
        }
        if (needPad) {
            const uint64_t rowP = (0xFFULL << S) & 0xFFULL;
            const uint64_t pm64 = (rowP * 0x0101010101010101ULL) | (~0ULL << (S * 8U));
            padUb.ReinterpretCast<uint64_t>().SetValue(0U, pm64);
            LocalTensor<uint64_t> g64 = gOff.ReinterpretCast<uint64_t>();
            const uint64_t step64 = (static_cast<uint64_t>(S * 4U) << 32U) | static_cast<uint64_t>(S * 4U);
            uint64_t v0 = 0x0000000400000000ULL, v1 = 0x0000000C00000008ULL;
            uint64_t v2 = 0x0000001400000010ULL, v3 = 0x0000001C00000018ULL;
            for (uint32_t r = 0U; r < S; ++r) {
                g64.SetValue(r * 4U + 0U, v0); g64.SetValue(r * 4U + 1U, v1);
                g64.SetValue(r * 4U + 2U, v2); g64.SetValue(r * 4U + 3U, v3);
                v0 += step64; v1 += step64; v2 += step64; v3 += step64;
            }
        }
        if ((isCausal != 0U) || needPad) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
        }
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
        if (isCausal != 0U) Duplicate<float, false>(negMaskUb, NEG_MASK_VAL, 64U, 1U, 1U, 8U);
        if (needPad)        Duplicate<float, false>(negPadUb, NEG_PAD_VAL, 64U, 1U, 1U, 8U);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint8_t sdReps = static_cast<uint8_t>((sdElems + 63U) >> 6U);
        if constexpr (std::is_same_v<T, half>) {
            Cast<float, half, false>(qF32, qRaw, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 8, 4});
            Cast<float, half, false>(kF32, kRaw, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 8, 4});
            Cast<float, half, false>(vF32, vRaw, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 8, 4});
            Cast<float, half, false>((S == 8U) ? mF32 : mTmpF, mRaw, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
        }
        Muls<float, false>(qF32, qF32, scale, 64U, sdReps, {1, 1, 8, 8});
        if (needPad) {
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Gather(mF32, mTmpF, gOff, 0U, S * 8U);
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        }
        PipeBarrier<PIPE_V>();

        const uint8_t dBlk = static_cast<uint8_t>(D >> 3U);
        const BinaryRepeatParams mulP{1, 1, 1, dBlk, 0, dBlk};
        const uint64_t dMask64 = (1ULL << D) - 1ULL;
        const uint32_t qkRowStride = 8U * D;
        SetVectorMask<float>(0ULL, dMask64);
        for (uint32_t i = 0U; i < S; ++i) {
            Mul<float, false>(tmpF32[i * qkRowStride], qF32[i * D], kF32, D, static_cast<uint8_t>(S), mulP);
        }
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        if (D == 32U) {
            BlockReduceSum<float, false>(red1, tmpF32, static_cast<uint8_t>(4U * S), 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            PairReduceSum<float, false>(red2, red1, static_cast<uint8_t>(CeilDivU(32U * S, 64U)), 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            PairReduceSum<float, false>(sMat, red2, static_cast<uint8_t>(CeilDivU(16U * S, 64U)), 64U, 1U, 1U, 8U);
        } else {
            BlockReduceSum<float, false>(red1, tmpF32, static_cast<uint8_t>(2U * S), 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            PairReduceSum<float, false>(sMat, red1, static_cast<uint8_t>(CeilDivU(16U * S, 64U)), 64U, 1U, 1U, 8U);
        }
        PipeBarrier<PIPE_V>();

        Add<float, false>(sMat, sMat, mF32, 64U, 1U, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Maxs<float, false>(sMat, sMat, NEG_MASK_VAL, 64U, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        if ((isCausal != 0U) && !needPad) {
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        if (isCausal != 0U) {
            Select(sMat, maskUb, negMaskUb, sMat, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 1U, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        if (needPad) {
            Select(sMat, padUb, negPadUb, sMat, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 1U, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }

        BlockReduceMax<float, false>(rowMax, sMat, 1U, 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 1U, 8U, 1U);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(sMat, sMat, brcbUb, 64U, 1U, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Exp<float, false>(sMat, sMat, 64U, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();

        BlockReduceSum<float, false>(rowSum, sMat, 1U, 64U, 1U, 1U, 8U);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(sMat.GetPhyAddr()), 1U, 8U, static_cast<uint8_t>(S));
        PipeBarrier<PIPE_V>();

        SetVectorMask<float>(0ULL, 0xFFULL);
        Maxs<float, false>(rowSum, rowSum, 1.0e-30f, 8U, 1U, {1, 1, 8, 8});
        SetVectorMask<float>(0ULL, dMask64);
        const BinaryRepeatParams pvMulP{1, 1, 0, dBlk, dBlk, 1};
        for (uint32_t i = 0U; i < S; ++i) {
            Mul<float, false>(tmpF32[i * sdElems], vF32, brcbUb[i * 64U], D, static_cast<uint8_t>(S), pvMulP);
        }
        PipeBarrier<PIPE_V>();

        SetVectorMask<float>(0ULL, 0xFFULL);
        Div<float, false>(rowSum, onesUb, rowSum, 8U, 1U, {1, 1, 1, 8, 8, 8});
        const uint8_t sliceBlk = static_cast<uint8_t>(S * dBlk);
        const BinaryRepeatParams foldP{1, 1, 1, sliceBlk, sliceBlk, sliceBlk};
        if (S > 4U) {
            const uint32_t rem4 = (S - 4U) * D;
            if (rem4 <= 64U) {
                SetVectorMask<float>(0ULL, (rem4 == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << rem4) - 1ULL));
                Add<float, false>(tmpF32, tmpF32, tmpF32[4U * D], rem4, static_cast<uint8_t>(S), foldP);
            } else {
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Add<float, false>(tmpF32, tmpF32, tmpF32[4U * D], 64U, static_cast<uint8_t>(S), foldP);
                const uint32_t rTail = rem4 - 64U;
                SetVectorMask<float>(0ULL, (rTail == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << rTail) - 1ULL));
                Add<float, false>(tmpF32[64U], tmpF32[64U], tmpF32[4U * D + 64U], rTail, static_cast<uint8_t>(S), foldP);
            }
            PipeBarrier<PIPE_V>();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbInv.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 1U, 8U, 1U);
        } else {
            PipeBarrier<PIPE_V>();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbInv.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 1U, 8U, 1U);
        }
        if (S > 2U) {
            const uint32_t rem2 = ((S >= 4U) ? 2U : 1U) * D;
            SetVectorMask<float>(0ULL, (rem2 == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << rem2) - 1ULL));
            Add<float, false>(tmpF32, tmpF32, tmpF32[2U * D], rem2, static_cast<uint8_t>(S), foldP);
            PipeBarrier<PIPE_V>();
        }
        SetVectorMask<float>(0ULL, dMask64);
        Add<float, false>(oF32, tmpF32, tmpF32[D], D, static_cast<uint8_t>(S), {1, 1, 1, dBlk, sliceBlk, sliceBlk});
        PipeBarrier<PIPE_V>();

        Mul<float, false>(oF32, oF32, brcbInv, D, static_cast<uint8_t>(S), {1, 1, 0, dBlk, dBlk, 1});
        if constexpr (std::is_same_v<T, half>) {
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Cast<half, float, false>(qRaw, oF32, RoundMode::CAST_NONE, 64U, sdReps, {1, 1, 4, 8});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(oGm[hOff], qRaw, sdElems);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(oGm[hOff], oF32, sdElems);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    // Ultra-Lean <1.5 KiB Inline-PC0 FP32 D=32 Masked Tiny Fast Path (2 <= S <= 8, D == 32, float, hasMask == 1: #02!)
    // - Compile-time D=32, dBlk=4, dMask=0xFFFFFFFFULL, qkRowStride=256 (0 D=16 / FP16 bloat in PC0!)
    // - Split MTE2: Q+K (ID0) -> immediate Muls+QK while Mask (ID1) & V (ID2) overlap 100% under QK+Softmax!
    static __aicore__ __attribute__((always_inline)) inline void RunTinyMasked(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr, GM_ADDR maskAddr, GM_ADDR outAddr,
        uint32_t totalTasks, uint32_t N, uint32_t S, uint32_t D, uint32_t isCausal, float scale) {
        const uint32_t workerId = static_cast<uint32_t>(get_block_idx());
        if constexpr (!std::is_same_v<T, half>) {
            if (D == 32U) {
                const uint32_t sdElems = S << 5U;
                const uint64_t hOff = static_cast<uint64_t>(workerId) * sdElems;

                GlobalTensor<float> qGm, kGm, vGm, mGm, oGm;
                qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qAddr));
                kGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kAddr));
                vGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vAddr));
                mGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(maskAddr));
                oGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outAddr));

                LocalTensor<float>    qF32(TPosition::VECCALC,       0U,  256U); // 1024 B, G0
                LocalTensor<float>    kF32(TPosition::VECCALC,    1280U,  256U); // 1024 B, G8
                LocalTensor<float>    oF32(TPosition::VECCALC,    2560U,  256U); // 1024 B, G0 (anti-phase w/ brcbSum!)
                LocalTensor<float>    tmpF32(TPosition::VECCALC,  4608U, 2048U); // 8192 B, G0
                LocalTensor<float>    sMat(TPosition::VECCALC,   12800U,   64U); //  256 B, G0 (anti-phase w/ mF32!)
                LocalTensor<float>    mF32(TPosition::VECCALC,   13056U,   64U); //  256 B, G8 (anti-phase w/ sMat, brcbUb, vT!)
                LocalTensor<float>    mTmpF(TPosition::VECCALC,  13312U,   64U); //  256 B, G0
                LocalTensor<float>    brcbUb(TPosition::VECCALC, 13824U,   64U); //  256 B, G0 (anti-phase w/ mF32!)
                LocalTensor<float>    brcbSum(TPosition::VECCALC,14080U,   64U); //  256 B, G8 (anti-phase w/ oF32!)
                LocalTensor<float>    rowMax(TPosition::VECCALC, 14336U,   64U);
                LocalTensor<float>    rowSum(TPosition::VECCALC, 14592U,   64U);
                LocalTensor<float>    negMaskUb(TPosition::VECCALC,15104U, 64U);
                LocalTensor<float>    negPadUb(TPosition::VECCALC, 15360U, 64U);
                LocalTensor<uint8_t>  maskUb(TPosition::VECCALC,   15616U, 64U);
                LocalTensor<uint8_t>  padUb(TPosition::VECCALC,    15680U, 64U);
                LocalTensor<uint32_t> gOff(TPosition::VECCALC,     15872U, 64U);
                LocalTensor<float>    vT(TPosition::VECCALC,       16384U, 512U); // 2048 B, 4x(256B+256B pad), ALL G0!
                LocalTensor<float>    vF32(TPosition::VECCALC,     18432U, 512U); // 2048 B (1024B data + 1024B zero-pad room)
                LocalTensor<float>    red1(TPosition::VECCALC,     20480U, 256U);
                LocalTensor<float>    red2(TPosition::VECCALC,     21504U, 128U);

                DataCopy(qF32, qGm[hOff], sdElems);
                DataCopy(kF32, kGm[hOff], sdElems);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(vF32, vGm[hOff], sdElems);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

                const uint64_t mBase = static_cast<uint64_t>(workerId / N) * (S * S);
                const bool needPad = (S < 8U);
                if (!needPad) {
                    DataCopy(mF32, mGm[mBase], 64U);
                } else {
                    // Single 1D burst (0.11 us vs 0.32 us for 7x28B 2D DataCopyPad!) + fast UB Gather
                    const uint32_t mBytes = S * S * 4U;
                    const uint8_t rPad = static_cast<uint8_t>((CeilAlignU(mBytes, 32U) - mBytes) >> 2U);
                    DataCopyExtParams cp1{1U, mBytes, 0U, 0U, 0U};
                    DataCopyPadExtParams<float> pad1{rPad != 0U, 0U, rPad, 0.0f};
                    DataCopyPad(mTmpF, mGm[mBase], cp1, pad1);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                // Hidden under MTE2: causal/pad bitmasks, Gather offsets, and constant VA0..VA3 for 1-instr V^T!
                SetMaskNorm();
                if (isCausal != 0U) {
                    maskUb.ReinterpretCast<uint64_t>().SetValue(0U, 0x0080C0E0F0F8FCFEULL);
                }
                if (needPad) {
                    const uint64_t rowP = (0xFFULL << S) & 0xFFULL;
                    const uint64_t pm64 = (rowP * 0x0101010101010101ULL) | (~0ULL << (S * 8U));
                    padUb.ReinterpretCast<uint64_t>().SetValue(0U, pm64);
                    LocalTensor<uint64_t> g64 = gOff.ReinterpretCast<uint64_t>();
                    const uint64_t step64 = (static_cast<uint64_t>(S * 4U) << 32U) | static_cast<uint64_t>(S * 4U);
                    uint64_t v0 = 0x0000000400000000ULL, v1 = 0x0000000C00000008ULL;
                    uint64_t v2 = 0x0000001400000010ULL, v3 = 0x0000001C00000018ULL;
                    for (uint32_t r = 0U; r < S; ++r) {
                        g64.SetValue(r * 4U + 0U, v0); g64.SetValue(r * 4U + 1U, v1);
                        g64.SetValue(r * 4U + 2U, v2); g64.SetValue(r * 4U + 3U, v3);
                        v0 += step64; v1 += step64; v2 += step64; v3 += step64;
                    }
                }
                {
                    uint64_t srcV[16], dstV[16];
#pragma unroll
                    for (uint32_t k = 0U; k < 8U; ++k) {
                        srcV[k]      = static_cast<uint64_t>(vF32.GetPhyAddr()) + k * 128ULL;
                        srcV[k + 8U] = static_cast<uint64_t>(vF32.GetPhyAddr()) + k * 128ULL + 64ULL;
                        dstV[2U * k]      = static_cast<uint64_t>(vT.GetPhyAddr()) + k * 32ULL;
                        dstV[2U * k + 1U] = static_cast<uint64_t>(vT.GetPhyAddr()) + 1024ULL + k * 32ULL;
                    }
                    set_va_reg_sb(VA0, dstV);
                    set_va_reg_sb(VA1, dstV + 8U);
                    set_va_reg_sb(VA2, srcV);
                    set_va_reg_sb(VA3, srcV + 8U);
                }
                if ((isCausal != 0U) || needPad) {
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                }
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                if (isCausal != 0U) Duplicate<float, false>(negMaskUb, NEG_MASK_VAL, 64U, 1U, 1U, 8U);
                if (needPad)        Duplicate<float, false>(negPadUb, NEG_PAD_VAL, 64U, 1U, 1U, 8U);

                // Unscaled QK^T immediately on Q+K ready (Muls(scale) fused into Axpy(mF32, sMat, scale) -> -1 barrier!)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetVectorMask<float>(0ULL, 0xFFFFFFFFULL);
                for (uint32_t i = 0U; i < S; ++i) {
                    Mul<float, false>(tmpF32[i * 256U], qF32[i * 32U], kF32, 32U, static_cast<uint8_t>(S), {1, 1, 1, 4, 0, 4});
                }
                PipeBarrier<PIPE_V>();
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                BlockReduceSum<float, false>(red1, tmpF32, static_cast<uint8_t>(4U * S), 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                PairReduceSum<float, false>(red2, red1, static_cast<uint8_t>((S + 1U) >> 1U), 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                PairReduceSum<float, false>(sMat, red2, static_cast<uint8_t>((S + 3U) >> 2U), 64U, 1U, 1U, 8U);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (needPad) {
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    Gather(mF32, mTmpF, gOff, 0U, static_cast<uint64_t>(S << 3U), 1U, 8U);
                    set_vector_mask(~0ULL, ~0ULL);
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
                PipeBarrier<PIPE_V>();
                // 1-instr fused scale*QK + mask -> mF32 (replaces Muls(qF32)+Barrier+Add!)
                Axpy<float, float, false>(mF32, sMat, scale, 64U, 1U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                Maxs<float, false>(mF32, mF32, NEG_MASK_VAL, 64U, 1U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                if ((isCausal != 0U) && !needPad) {
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
                if (isCausal != 0U) {
                    Select(mF32, maskUb, negMaskUb, mF32, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 1U, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                }
                if (needPad) {
                    Select(mF32, padUb, negPadUb, mF32, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 1U, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                }

                // Overlap rowMax + V zero-pad (when S < 8)
                BlockReduceMax<float, false>(rowMax, mF32, 1U, 64U, 1U, 1U, 8U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if (needPad) {
                    Duplicate<float, false>(vF32[S * 32U], 0.0f, 64U, 4U, 1U, 8U);
                }
                PipeBarrier<PIPE_V>();
                // Overlap vbrcb(rowMax) + 1-instr 8x32 FP32 V^T transpose into 4x G0 blocks!
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 1U, 8U, 1U);
                scatter_vnchwconv_b32(VA0, VA2, 2U, 16U, 1U);
                PipeBarrier<PIPE_V>();
                Sub<float, false>(mF32, mF32, brcbUb, 64U, 1U, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Exp<float, false>(mF32, mF32, 64U, 1U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();

                // Zero-loop V^T PV
                BlockReduceSum<float, false>(rowSum, mF32, 1U, 64U, 1U, 1U, 8U);
                Mul<float, false>(tmpF32,         vT,        mF32, 64U, static_cast<uint8_t>(S), {1, 1, 0, 8, 0, 1});
                Mul<float, false>(tmpF32[512U],   vT[128U],  mF32, 64U, static_cast<uint8_t>(S), {1, 1, 0, 8, 0, 1});
                Mul<float, false>(tmpF32[1024U],  vT[256U],  mF32, 64U, static_cast<uint8_t>(S), {1, 1, 0, 8, 0, 1});
                Mul<float, false>(tmpF32[1536U],  vT[384U],  mF32, 64U, static_cast<uint8_t>(S), {1, 1, 0, 8, 0, 1});
                PipeBarrier<PIPE_V>();

                // Overlap vbrcb(rowSum) w/ 4x BRS -> direct Div(oF32, oF32, brcbSum) kills 1 full PipeBarrier + onesUb!
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbSum.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 1U, 8U, 1U);
                BlockReduceSum<float, false>(oF32,       tmpF32,        static_cast<uint8_t>(S), 64U, 4U, 1U, 8U);
                BlockReduceSum<float, false>(oF32[8U],   tmpF32[512U],  static_cast<uint8_t>(S), 64U, 4U, 1U, 8U);
                BlockReduceSum<float, false>(oF32[16U],  tmpF32[1024U], static_cast<uint8_t>(S), 64U, 4U, 1U, 8U);
                BlockReduceSum<float, false>(oF32[24U],  tmpF32[1536U], static_cast<uint8_t>(S), 64U, 4U, 1U, 8U);
                PipeBarrier<PIPE_V>();

                SetVectorMask<float>(0ULL, 0xFFFFFFFFULL);
                Div<float, false>(oF32, oF32, brcbSum, 32U, static_cast<uint8_t>(S), {1, 1, 0, 4, 4, 1});
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(oGm[hOff], oF32, sdElems);
                PipeBarrier<PIPE_MTE3>();
                return;
            }
        }
        FlashAttentionTilingData tdVal;
        tdVal.totalTasks = totalTasks;
        tdVal.N = N;
        tdVal.S = S;
        tdVal.D = D;
        tdVal.isCausal = isCausal;
        tdVal.scale = scale;
        RunTinyMaskedGeneral(qAddr, kAddr, vAddr, maskAddr, outAddr, &tdVal);
    }

    static __aicore__ __attribute__((always_inline)) inline void FoldRowsD64HalfToOut(
        LocalTensor<half>& oDstH, LocalTensor<half>& buf0, LocalTensor<half>& buf1,
        uint32_t nRows, uint32_t K) {
        // Input: buf0 has nRows matrices of shape [K, 64 halfs] == [P, 128 halfs] (P = K/2 >= 4, even).
        // Zero-loop contiguous multi-row Add<half> across all even curP, curP==3, and odd tails!
        uint32_t curP = K >> 1U; // 4, 8, 12, 16, 20, 24, 28, or 32
        bool inBuf1 = false;
        while (curP > 1U) {
            const uint32_t halfP = curP >> 1U;
            const bool hasOdd = ((curP & 1U) != 0U);
            LocalTensor<half>& src = inBuf1 ? buf1 : buf0;
            LocalTensor<half>& dst = inBuf1 ? buf0 : buf1;
            if (!hasOdd) {
                Add<half, false>(dst, src, src[128U], 128U, static_cast<uint8_t>(nRows * halfP), {1, 1, 1, 8, 16, 16});
                PipeBarrier<PIPE_V>();
            } else if (halfP == 1U) {
                // curP == 3 (hits K=24, 48): 2 single-instruction multi-row Adds, 0 loop!
                Add<half, false>(dst, src, src[128U], 128U, static_cast<uint8_t>(nRows), {1, 1, 1, 8, 24, 24});
                PipeBarrier<PIPE_V>();
                Add<half, false>(dst, dst, src[256U], 128U, static_cast<uint8_t>(nRows), {1, 1, 1, 8, 8, 24});
                PipeBarrier<PIPE_V>();
            } else {
                // curP == 5 or 7 (K=40, 56): short loop for pairs + 1-instruction multi-row odd tail!
                const uint32_t srcRowElems = curP << 7U;
                const uint32_t dstRowElems = halfP << 7U;
                for (uint32_t r = 0U; r < nRows; ++r) {
                    Add<half, false>(dst[r * dstRowElems], src[r * srcRowElems], src[r * srcRowElems + 128U],
                                     128U, static_cast<uint8_t>(halfP), {1, 1, 1, 8, 16, 16});
                }
                PipeBarrier<PIPE_V>();
                const uint32_t lastDstOff = (halfP - 1U) << 7U;
                const uint32_t oddSrcOff = (curP - 1U) << 7U;
                const uint8_t dBlk = static_cast<uint8_t>(halfP << 3U);
                const uint8_t sBlk = static_cast<uint8_t>(curP << 3U);
                Add<half, false>(dst[lastDstOff], dst[lastDstOff], src[oddSrcOff],
                                 128U, static_cast<uint8_t>(nRows), {1, 1, 1, dBlk, dBlk, sBlk});
                PipeBarrier<PIPE_V>();
            }
            curP = halfP;
            inBuf1 = !inBuf1;
        }
        LocalTensor<half>& fin = inBuf1 ? buf1 : buf0;
        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Add<half, false>(oDstH, fin, fin[64U], 64U, static_cast<uint8_t>(nRows), {1, 1, 1, 4, 8, 8});
        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();
    }

    // Pure-AIV Zigzag-Paired Causal D=64 Fast Path (32 < S <= 64, S%16==0, FP16, NoMask; 0 CV-Mix tax on 910B4!)
    // - 0% bank & 0% bg-cflt FP32 QK (fast BlockReduceSum<float>, fused 8-row lo batch) + 128-half FP16 PV!
    static __aicore__ __attribute__((noinline, aligned(128))) void RunSmallCausalD64Aiv(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr, GM_ADDR outAddr,
        uint32_t totalTasks, uint32_t S, float scale) {
        if constexpr (std::is_same_v<T, half>) {
            const uint32_t workerId = static_cast<uint32_t>(get_block_idx());
            if (workerId >= totalTasks) {
                return;
            }
            const uint32_t blocks8 = S >> 3U;            // 6 or 8
            const uint32_t pairsPerHead = blocks8 >> 1U; // 3 or 4
            const uint32_t bh = workerId / pairsPerHead;
            const uint32_t sub = workerId - bh * pairsPerHead;
            const uint32_t loStart = sub << 3U;
            const uint32_t hiStart = (blocks8 - 1U - sub) << 3U;
            const uint32_t loK = loStart + 8U;           // 8, 16, 24, or 32
            const uint32_t hiK = hiStart + 8U;           // 32, 40, 48, 56, or 64
            const uint8_t loBlk = static_cast<uint8_t>(loK >> 3U);
            const uint8_t hiBlk = static_cast<uint8_t>(hiK >> 3U);
            const uint8_t loHalf = static_cast<uint8_t>(loK >> 1U);
            const uint8_t hiHalf = static_cast<uint8_t>(hiK >> 1U);
            const uint64_t headOff = static_cast<uint64_t>(bh) * static_cast<uint64_t>(S) * 64ULL;

            GlobalTensor<half> qGm, kGm, vGm, oGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr));
            oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outAddr));

            // 100% disjoint, 48-bank & 16-bank-group isolated UB map (Peak = 180,992 B = 176.75 KiB < 183 KiB!)
            // QK phase: [0..33024) = qDup/kF/qF, [49664..115200) = tmpHFull/tmpF (64K), [115200..147968) = tmpH1/red1 (32K)
            // PV phase: [0..49152) = brcbP (48K, G0) x vRaw (172800, G8) -> tmpHFull (49664, 64K) <-> tmpH1 (115200, 32K)
            // Allows ALL 8 hi PV rows in ONE single batch when hiK<=48 (halves hi PV barriers 14->7)!
            LocalTensor<float>   kF(TPosition::VECCALC,             0U,  4096U); // 16384 B (b0,  G0)
            LocalTensor<float>   qF_G0(TPosition::VECCALC,      16384U,  2048U); //  8192 B (b32, G0, stride 512B)
            LocalTensor<float>   qF_G8(TPosition::VECCALC,      24832U,  2048U); //  8192 B (b8,  G8, stride 512B)
            // Aliased FP16-QK buffers over [0..33024) (dead before PV starts!):
            LocalTensor<half>    qDupG0(TPosition::VECCALC,         0U,  4096U); //  8192 B (16x512B, ALL G0)
            LocalTensor<half>    qDupG8(TPosition::VECCALC,      8448U,  4096U); //  8192 B (16x512B, ALL G8, bank 24)
            // 48 KiB brcbP aliased over [0..49152) (G0, anti-phase w/ vRaw at 172800 G8!):
            LocalTensor<half>    brcbP(TPosition::VECCALC,          0U, 24576U); // 49152 B (b0,  G0)
            LocalTensor<float>   tmpF(TPosition::VECCALC,       49664U, 16384U); // 65536 B (b16, G0) -> ends 115200
            LocalTensor<half>    tmpHFull(TPosition::VECCALC,   49664U, 32768U); // 65536 B (b16, G0)
            LocalTensor<half>    tmpH0(TPosition::VECCALC,      49664U, 32768U); // 65536 B (b16, G0)
            LocalTensor<half>    tmpH1(TPosition::VECCALC,     115200U, 16384U); // 32768 B (b0,  G0) -> ends 147968
            LocalTensor<float>   red1(TPosition::VECCALC,      115200U,  2048U); //  8192 B (b0,  G0)
            const bool useFp16Qk = (scale >= 0.05f) && (scale <= 4.0f) && (loK <= 24U) && (hiK <= 48U);
            LocalTensor<float>   sLoF(TPosition::VECCALC,      148992U,   512U); //  2048 B (G0)
            LocalTensor<float>   sHiF(TPosition::VECCALC,      useFp16Qk ? (148992U + loK * 32U) : 151296U, 512U);
            LocalTensor<float>   brcbRow(TPosition::VECCALC,   153600U,   512U); //  2048 B (G0)
            LocalTensor<half>    sLoH(TPosition::VECCALC,      155648U,   512U); //  1024 B
            LocalTensor<half>    sHiH(TPosition::VECCALC,      156672U,   512U); //  1024 B
            LocalTensor<float>   redMaxScr(TPosition::VECCALC, 157696U,   128U); //   512 B
            LocalTensor<float>   redSumScr(TPosition::VECCALC, 158208U,   128U); //   512 B
            LocalTensor<float>   rowMax(TPosition::VECCALC,    158720U,    64U); //   256 B
            LocalTensor<float>   rowSum(TPosition::VECCALC,    158976U,    64U); //   256 B
            LocalTensor<float>   onesUb(TPosition::VECCALC,    159232U,    64U); //   256 B
            LocalTensor<float>   negMask(TPosition::VECCALC,   159488U,    64U); //   256 B
            LocalTensor<uint8_t> diagMask(TPosition::VECCALC,  159744U,   512U); //   512 B
            LocalTensor<half>    qRaw(TPosition::VECCALC,      160256U,  1024U); //  2048 B
            LocalTensor<half>    oRaw(TPosition::VECCALC,      162304U,  1024U); //  2048 B
            LocalTensor<half>    kRaw(TPosition::VECCALC,      164352U,  4096U); //  8192 B (b0,  G0)
            LocalTensor<half>    vRaw(TPosition::VECCALC,      172800U,  4096U); //  8192 B (b24, G8) -> ends 180992 B < 187392 B!

            // Split MTE2: Q + K immediately (ID0), V overlapped under QK + Softmax (ID1)!
            DataCopy(qRaw,       qGm[headOff + static_cast<uint64_t>(loStart) * 64ULL], 512U);
            DataCopy(qRaw[512U], qGm[headOff + static_cast<uint64_t>(hiStart) * 64ULL], 512U);
            DataCopy(kRaw,       kGm[headOff], hiK * 64U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(vRaw,       vGm[headOff], hiK * 64U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            // Hidden under Q+K MTE2: init constants, 2-stage BlockReduce padding, & 8-row causal bitmask
            SetMaskNorm();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
            Duplicate<float, false>(negMask, NEG_MASK_VAL, 64U, 1U, 1U, 8U);
            Duplicate<float, false>(redMaxScr, -3.4e38f, 64U, 2U, 1U, 8U);
            Duplicate<float, false>(redSumScr, 0.0f, 64U, 2U, 1U, 8U);
            LocalTensor<uint64_t> dU64 = diagMask.ReinterpretCast<uint64_t>();
            dU64.SetValue(0U, 0xFEULL); dU64.SetValue(1U, 0xFCULL);
            dU64.SetValue(2U, 0xF8ULL); dU64.SetValue(3U, 0xF0ULL);
            dU64.SetValue(4U, 0xE0ULL); dU64.SetValue(5U, 0xC0ULL);
            dU64.SetValue(6U, 0x80ULL); dU64.SetValue(7U, 0x00ULL);
            SetFlag<HardEvent::S_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (useFp16Qk) {
                // Hybrid Native-FP16 1-Batch QK^T (lo + hi = 448 keys in 1 sweep: 1,048 -> 550 reps, 0 Cast(Q/K)!):
                const half scaleH = static_cast<half>(scale);
                SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Muls<half, false>(qDupG0,       qRaw, scaleH, 64U, 16U, {1, 1, 16, 4});
                Muls<half, false>(qDupG0[64U],  qRaw, scaleH, 64U, 16U, {1, 1, 16, 4});
                Muls<half, false>(qDupG8,       qRaw, scaleH, 64U, 16U, {1, 1, 16, 4});
                Muls<half, false>(qDupG8[64U],  qRaw, scaleH, 64U, 16U, {1, 1, 16, 4});
                PipeBarrier<PIPE_V>();

                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                const uint8_t loQtr = static_cast<uint8_t>(loK >> 2U); // 2, 4, or 6
                const uint8_t hiQtr = static_cast<uint8_t>(hiK >> 2U); // 8, 10, or 12
                for (uint32_t r = 0U; r < 8U; ++r) {
                    const uint32_t qOff = r * 256U;
                    const uint32_t tOff = r * loK * 64U;
                    Mul<half, false>(tmpHFull[tOff],        qDupG8[qOff], kRaw,       128U, loQtr, {1, 1, 1, 16, 0, 16});
                    Mul<half, false>(tmpHFull[tOff + 128U], qDupG0[qOff], kRaw[128U], 128U, loQtr, {1, 1, 1, 16, 0, 16});
                }
                const uint32_t hiBaseH = 8U * loK * 64U;
                for (uint32_t r = 0U; r < 8U; ++r) {
                    const uint32_t qOff = (8U + r) * 256U;
                    const uint32_t tOff = hiBaseH + r * hiK * 64U;
                    Mul<half, false>(tmpHFull[tOff],        qDupG8[qOff], kRaw,       128U, hiQtr, {1, 1, 1, 16, 0, 16});
                    Mul<half, false>(tmpHFull[tOff + 128U], qDupG0[qOff], kRaw[128U], 128U, hiQtr, {1, 1, 1, 16, 0, 16});
                }
                PipeBarrier<PIPE_V>();

                // Zero-conflict 1-cyc/rep Add<half> tree-fold (64->32->16 halfs/key) + 1-cyc BRS<float> -> PRS<float>!
                // Avoids 4-cyc/rep BlockReduceSum<half>: 694 total cyc vs 1,048 FP32 QK (-35% QK work)!
                const uint32_t totKeys = 8U * (loK + hiK);     // 448 (exact mult of 64)
                const uint8_t f1Reps = static_cast<uint8_t>(totKeys >> 2U); // 112 (4 keys/rep -> 32 halfs/key)
                const uint8_t f2Reps = static_cast<uint8_t>(totKeys >> 3U); //  56 (8 keys/rep -> 16 halfs/key)
                const uint8_t prsReps = static_cast<uint8_t>(totKeys >> 5U); // 14 (448*2 / 64 = 14)
                LocalTensor<float> tmpF2(TPosition::VECCALC, 82432U, 8192U); // [82432..115200), disjoint from tmpHFull[0..7168)!
                Add<half, false>(tmpH1,    tmpHFull, tmpHFull[16U], 128U, f1Reps, {1, 2, 2, 8, 16, 16});
                PipeBarrier<PIPE_V>();
                Add<half, false>(tmpHFull, tmpH1,    tmpH1[16U],    128U, f2Reps, {1, 2, 2, 8, 16, 16});
                PipeBarrier<PIPE_V>();
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Cast<float, half, false>(tmpF2, tmpHFull, RoundMode::CAST_NONE, 64U, f1Reps, {1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
                BlockReduceSum<float, false>(red1, tmpF2, f1Reps, 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                PairReduceSum<float, false>(sLoF, red1, prsReps, 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
            } else {
                // FP32 fallback (S == 64 or extreme scale):
                Cast<float, half, false>(tmpF, qRaw, RoundMode::CAST_NONE, 64U, 16U, {1, 1, 8, 4});
                Cast<float, half, false>(kF, kRaw, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(hiK), {1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
                Muls<float, false>(qF_G0, tmpF, scale, 64U, 16U, {1, 1, 16, 8});
                Muls<float, false>(qF_G8, tmpF, scale, 64U, 16U, {1, 1, 16, 8});
                PipeBarrier<PIPE_V>();

                for (uint32_t g = 0U; g < 2U; ++g) {
                    for (uint32_t r = 0U; r < 4U; ++r) {
                        const uint32_t qOff = (g * 4U + r) * 128U;
                        const uint32_t tOff = r * loK * 64U;
                        Mul<float, false>(tmpF[tOff],       qF_G8[qOff], kF,      64U, loHalf, {1, 1, 1, 16, 0, 16});
                        Mul<float, false>(tmpF[tOff + 64U], qF_G0[qOff], kF[64U], 64U, loHalf, {1, 1, 1, 16, 0, 16});
                    }
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum<float, false>(red1, tmpF, static_cast<uint8_t>(4U * loK), 64U, 1U, 1U, 8U);
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum<float, false>(sLoF[g * 4U * loK], red1, loHalf, 64U, 1U, 1U, 8U);
                    PipeBarrier<PIPE_V>();
                }
                const uint8_t hi2Reps = static_cast<uint8_t>(2U * hiK);
                for (uint32_t g = 0U; g < 2U; ++g) {
                    for (uint32_t r = 0U; r < 4U; ++r) {
                        const uint32_t qOff = (8U + g * 4U + r) * 128U;
                        const uint32_t tOff = r * hiK * 64U;
                        Mul<float, false>(tmpF[tOff],       qF_G8[qOff], kF,      64U, hiHalf, {1, 1, 1, 16, 0, 16});
                        Mul<float, false>(tmpF[tOff + 64U], qF_G0[qOff], kF[64U], 64U, hiHalf, {1, 1, 1, 16, 0, 16});
                    }
                    PipeBarrier<PIPE_V>();
                    if (hiK <= 56U) {
                        BlockReduceSum<float, false>(red1, tmpF, static_cast<uint8_t>(4U * hiK), 64U, 1U, 1U, 8U);
                    } else {
                        BlockReduceSum<float, false>(red1,                tmpF,                 hi2Reps, 64U, 1U, 1U, 8U);
                        BlockReduceSum<float, false>(red1[2U * hiK * 8U], tmpF[2U * hiK * 64U], hi2Reps, 64U, 1U, 1U, 8U);
                    }
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum<float, false>(sHiF[g * 4U * hiK], red1, hiHalf, 64U, 1U, 1U, 8U);
                    PipeBarrier<PIPE_V>();
                }
            }

            // Single fused Softmax across ALL 16 rows (lo + hi in lockstep -> 100% 2-stage BlockReduce!)
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetVectorMask<float>(0ULL, 0xFFULL);
            Select(sLoF[loStart], diagMask, negMask, sLoF[loStart],
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 8U, 8U, {1, 1, 1, loBlk, 0, loBlk});
            Select(sHiF[hiStart], diagMask, negMask, sHiF[hiStart],
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 8U, 8U, {1, 1, 1, hiBlk, 0, hiBlk});
            PipeBarrier<PIPE_V>();

            const uint64_t loMask = (loK == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << loK) - 1ULL);
            const uint64_t hiMask = (hiK == 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << hiK) - 1ULL);
            SetVectorMask<float>(0ULL, loMask);
            BlockReduceMax<float, false>(redMaxScr, sLoF, 8U, loK, 1U, 1U, loBlk);
            SetVectorMask<float>(0ULL, hiMask);
            BlockReduceMax<float, false>(redMaxScr[64U], sHiF, 8U, hiK, 1U, 1U, hiBlk);
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            BlockReduceMax<float, false>(rowMax, redMaxScr, 2U, 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();

            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbRow.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 1U, 8U, 2U);
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(0ULL, loMask);
            Sub<float, false>(sLoF, sLoF, brcbRow, loK, 8U, {1, 1, 0, loBlk, loBlk, 1});
            SetVectorMask<float>(0ULL, hiMask);
            Sub<float, false>(sHiF, sHiF, brcbRow[64U], hiK, 8U, {1, 1, 0, hiBlk, hiBlk, 1});
            PipeBarrier<PIPE_V>();

            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Exp<float, false>(sLoF, sLoF, 64U, loBlk, {1, 1, 8, 8});
            Exp<float, false>(sHiF, sHiF, 64U, hiBlk, {1, 1, 8, 8});
            PipeBarrier<PIPE_V>();

            SetVectorMask<float>(0ULL, loMask);
            BlockReduceSum<float, false>(redSumScr, sLoF, 8U, loK, 1U, 1U, loBlk);
            SetVectorMask<float>(0ULL, hiMask);
            BlockReduceSum<float, false>(redSumScr[64U], sHiF, 8U, hiK, 1U, 1U, hiBlk);
            PipeBarrier<PIPE_V>();

            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            BlockReduceSum<float, false>(rowSum, redSumScr, 2U, 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(0ULL, 0xFFFFULL);
            Div<float, false>(rowSum, onesUb, rowSum, 16U, 1U, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbRow.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 1U, 8U, 2U);
            PipeBarrier<PIPE_V>();

            SetVectorMask<float>(0ULL, loMask);
            Mul<float, false>(sLoF, sLoF, brcbRow, loK, 8U, {1, 1, 0, loBlk, loBlk, 1});
            SetVectorMask<float>(0ULL, hiMask);
            Mul<float, false>(sHiF, sHiF, brcbRow[64U], hiK, 8U, {1, 1, 0, hiBlk, hiBlk, 1});
            PipeBarrier<PIPE_V>();

            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Cast<half, float, false>(sLoH, sLoF, RoundMode::CAST_NONE, 64U, loBlk, {1, 1, 4, 8});
            Cast<half, float, false>(sHiH, sHiF, RoundMode::CAST_NONE, 64U, hiBlk, {1, 1, 4, 8});
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            PipeBarrier<PIPE_V>();

            // Native 128-half FP16 PV lo (0% bank & 0% bg-cflt!)
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(sLoH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(loK));
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[16U].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(sLoH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(loK));
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[32U].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(sLoH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(loK));
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[48U].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(sLoH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(loK));
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0U; r < 8U; ++r) {
                Mul<half, false>(tmpH0[r * loK * 64U], vRaw, brcbP[r * loK * 64U],
                                 128U, loHalf, {1, 1, 1, 8, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            FoldRowsD64HalfToOut(oRaw, tmpH0, tmpH1, 8U, loK);

            // Native 128-half FP16 PV hi: 1 single 8-row batch when hiK <= 48 (halves barriers 14->7!), else 2x4 rows
            if (hiK <= 48U) {
                vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(sHiH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(hiK));
                vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[16U].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(sHiH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(hiK));
                vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[32U].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(sHiH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(hiK));
                vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[48U].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(sHiH.GetPhyAddr()), 4U, 32U, static_cast<uint8_t>(hiK));
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0U; r < 8U; ++r) {
                    Mul<half, false>(tmpH0[r * hiK * 64U], vRaw, brcbP[r * hiK * 64U],
                                     128U, hiHalf, {1, 1, 1, 8, 8, 8});
                }
                PipeBarrier<PIPE_V>();
                LocalTensor<half> oHiAll = oRaw[512U];
                FoldRowsD64HalfToOut(oHiAll, tmpH0, tmpH1, 8U, hiK);
            } else {
                for (uint32_t g = 0U; g < 2U; ++g) {
                    LocalTensor<half> sHiSlice = sHiH[g * 4U * hiK];
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(sHiSlice.GetPhyAddr()), 4U, 32U, hiHalf);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[16U].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(sHiSlice.GetPhyAddr()), 4U, 32U, hiHalf);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[32U].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(sHiSlice.GetPhyAddr()), 4U, 32U, hiHalf);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbP[48U].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(sHiSlice.GetPhyAddr()), 4U, 32U, hiHalf);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0U; r < 4U; ++r) {
                        Mul<half, false>(tmpH0[r * hiK * 64U], vRaw, brcbP[r * hiK * 64U],
                                         128U, hiHalf, {1, 1, 1, 8, 8, 8});
                    }
                    PipeBarrier<PIPE_V>();
                    LocalTensor<half> oSliceH = oRaw[(8U + g * 4U) * 64U];
                    FoldRowsD64HalfToOut(oSliceH, tmpH0, tmpH1, 4U, hiK);
                }
            }

            // Direct contiguous 1 KiB FP16 writes (0 output Cast!)
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(oGm[headOff + static_cast<uint64_t>(loStart) * 64ULL], oRaw,       512U);
            DataCopy(oGm[headOff + static_cast<uint64_t>(hiStart) * 64ULL], oRaw[512U], 512U);
            PipeBarrier<PIPE_MTE3>();
        }
    }
};

// ============================================================================
// Tier-2: 3-Slot Ring + Disjoint L0C + 48-Bank Staggered UB CV FlashAttention
// ============================================================================
template <typename T>
class FlashAttentionCV {
public:
    static constexpr uint32_t C0_SIZE = std::is_same_v<T, half> ? 16U : 8U;
    static constexpr uint32_t ELEM_BYTES = static_cast<uint32_t>(sizeof(T));

    struct TaskStep {
        uint32_t round;
        uint32_t taskSeq;
        uint32_t bh;
        uint32_t qb;
        uint32_t qStart;
        uint32_t curBr;
        uint32_t numKvBlocks;
        uint32_t kv;
        bool valid;
    };

    static __aicore__ __attribute__((always_inline)) inline bool ShouldGroupCausalHeads(
        uint32_t isCausal, uint32_t numQBlocks, uint32_t numHeads, uint32_t usedCores,
        uint32_t S, uint32_t D) {
        return (isCausal != 0U) && (numQBlocks >= 3U) && (numHeads > usedCores) &&
               (static_cast<uint64_t>(numHeads) * static_cast<uint64_t>(S) *
                static_cast<uint64_t>(D) * static_cast<uint64_t>(ELEM_BYTES) >= (20ULL << 20));
    }

    static __aicore__ __attribute__((always_inline)) inline void MapTask(
        uint32_t taskIdx, uint32_t numQBlocks, uint32_t numHeads, uint32_t usedCores,
        uint32_t isCausal, bool l2GroupCausal, uint32_t& bhOut, uint32_t& qbOut) {
        if (isCausal != 0U) {
            if (l2GroupCausal) {
                const uint32_t gTasks = usedCores * numQBlocks;
                const uint32_t fullGroups = numHeads / usedCores;
                const uint32_t remHeads = numHeads - fullGroups * usedCores;
                const bool mergeTail = (remHeads > 0U) && (remHeads * numQBlocks < 4U * usedCores);
                const uint32_t totalGroups = mergeTail ? fullGroups : (fullGroups + (remHeads > 0U ? 1U : 0U));
                uint32_t gIdx = taskIdx / gTasks;
                if (gIdx >= totalGroups) {
                    gIdx = totalGroups - 1U;
                }
                const uint32_t baseHead = gIdx * usedCores;
                const uint32_t curGHeads = (gIdx + 1U == totalGroups) ? (numHeads - baseHead) : usedCores;
                const uint32_t inG = taskIdx - gIdx * gTasks;
                const uint32_t revQb = inG / curGHeads;
                bhOut = baseHead + (inG - revQb * curGHeads);
                qbOut = (numQBlocks - 1U) - revQb;
            } else {
                const uint32_t revQb = taskIdx / numHeads;
                bhOut = taskIdx - revQb * numHeads;
                qbOut = (numQBlocks - 1U) - revQb;
            }
        } else {
            bhOut = taskIdx / numQBlocks;
            qbOut = taskIdx - bhOut * numQBlocks;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline bool LoadTaskForRound(
        uint32_t round, uint32_t coreIdx, uint32_t usedCores,
        uint32_t totalTasks, uint32_t numQBlocks, uint32_t numHeads,
        uint32_t S, uint32_t Br, uint32_t Bc, uint32_t isCausal, bool l2GroupCausal,
        TaskStep& st) {
        for (; ; ++round) {
            const uint32_t base = round * usedCores;
            if (base >= totalTasks) {
                st.valid = false;
                return false;
            }
            const uint32_t offset = ((round & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
            const uint32_t taskIdx = base + offset;
            if (taskIdx >= totalTasks) {
                continue;
            }
            st.round = round;
            MapTask(taskIdx, numQBlocks, numHeads, usedCores, isCausal, l2GroupCausal, st.bh, st.qb);
            st.qStart = st.qb * Br;
            st.curBr = (S - st.qStart < Br) ? (S - st.qStart) : Br;
            const uint32_t maxKvEnd = (isCausal != 0U) ? (st.qStart + st.curBr) : S;
            st.numKvBlocks = CeilDivU(maxKvEnd, Bc);
            st.kv = 0U;
            st.valid = true;
            return true;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline TaskStep NextStep(
        const TaskStep& cur, uint32_t coreIdx, uint32_t usedCores,
        uint32_t totalTasks, uint32_t numQBlocks, uint32_t numHeads,
        uint32_t S, uint32_t Br, uint32_t Bc, uint32_t isCausal, bool l2GroupCausal) {
        TaskStep nxt = cur;
        if (cur.kv + 1U < cur.numKvBlocks) {
            nxt.kv = cur.kv + 1U;
            return nxt;
        }
        nxt.taskSeq = cur.taskSeq + 1U;
        LoadTaskForRound(cur.round + 1U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal, nxt);
        return nxt;
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSplitAndHr(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR maskAddr, GM_ADDR outAddr, GM_ADDR wsAddr,
        const FlashAttentionTilingData* td) {
        if ASCEND_IS_AIC {
            if (td->headMode == 4U) {
                if constexpr (std::is_same_v<T, half>) {
                    RunAicHrFusedFp16(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                }
            } else if (td->headMode != 0U) {
                RunAicHeadResident(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
            } else if constexpr (std::is_same_v<T, half>) {
                if (td->Bc * td->dAlign16 * 2U > 65536U) {
                    RunAicKvSplit(qAddr, kAddr, vAddr, wsAddr, td);
                } else {
                    RunAicStandard(qAddr, kAddr, vAddr, wsAddr, td);
                }
            } else {
                if (td->Br * td->dAlignC0 * 4U > 65536U) {
                    RunAicDSplit(qAddr, kAddr, vAddr, wsAddr, td);
                } else {
                    RunAicStandard(qAddr, kAddr, vAddr, wsAddr, td);
                }
            }
        }
        if ASCEND_IS_AIV {
            if (td->headMode == 4U) {
                if constexpr (std::is_same_v<T, half>) {
                    RunAivHrFusedFp16(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                }
            } else if (td->headMode == 2U) {
                RunAivHeadResidentPad(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
            } else if (td->headMode == 1U) {
                RunAivHeadResident(maskAddr, outAddr, wsAddr, td);
            } else {
                RunAiv(maskAddr, outAddr, wsAddr, td);
            }
        }
    }

private:
    static __aicore__ __attribute__((always_inline)) inline uint32_t GetAicCurBc(
        const TaskStep& st, uint32_t S, uint32_t Bc, uint32_t isCausal, uint32_t hasMask) {
        const uint32_t kvStart = st.kv * Bc;
        const uint32_t effEnd = (isCausal != 0U && hasMask == 0U && st.qStart + st.curBr < S)
                              ? (st.qStart + st.curBr) : S;
        return (effEnd - kvStart < Bc) ? (effEnd - kvStart) : Bc;
    }

    static __aicore__ __attribute__((always_inline)) inline void LoadNd2NzToL1(
        LocalTensor<T>& dstL1, GlobalTensor<T>& srcGm,
        uint64_t gmOff, uint32_t rows, uint32_t cols,
        uint32_t srcPitch, uint32_t dstRowsStride) {
        Nd2NzParams p{};
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(rows);
        p.dValue = static_cast<uint16_t>(cols);
        p.srcDValue = static_cast<uint16_t>(srcPitch);
        p.dstNzC0Stride = static_cast<uint16_t>(dstRowsStride);
        p.dstNzNStride = 1U;
        DataCopy(dstL1, srcGm[gmOff], p);
    }

    // Zero-barrier tail V loader:
    // - 16-row aligned curBc: single Nd2Nz DataCopy, zero padding copies, zero PipeBarrier<PIPE_MTE2>
    // - Unaligned tail curBc: copy aligned prefix + pad ONLY the single 16-row tail fractal [alignedBase, alignedBase+16)
    static __aicore__ __attribute__((always_inline)) inline void LoadVChunkToL1(
        LocalTensor<T>& l1V, GlobalTensor<T>& vGm,
        uint64_t headOff, uint32_t kvStart, uint32_t curBc,
        uint32_t vL1Rows, uint32_t dOff, uint32_t dCur, uint32_t D) {
        const uint32_t remRows = curBc & 15U;
        if (remRows == 0U) {
            Nd2NzParams vP{};
            vP.ndNum = 1U;
            vP.nValue = static_cast<uint16_t>(curBc);
            vP.dValue = static_cast<uint16_t>(dCur);
            vP.srcDValue = static_cast<uint16_t>(D);
            vP.dstNzC0Stride = static_cast<uint16_t>(vL1Rows);
            vP.dstNzNStride = 1U;
            DataCopy(l1V, vGm[headOff + static_cast<uint64_t>(kvStart) * D + dOff], vP);
        } else {
            const uint32_t alignedBase = curBc & ~15U;
            if (alignedBase > 0U) {
                Nd2NzParams baseP{};
                baseP.ndNum = 1U;
                baseP.nValue = static_cast<uint16_t>(alignedBase);
                baseP.dValue = static_cast<uint16_t>(dCur);
                baseP.srcDValue = static_cast<uint16_t>(D);
                baseP.dstNzC0Stride = static_cast<uint16_t>(vL1Rows);
                baseP.dstNzNStride = 1U;
                DataCopy(l1V, vGm[headOff + static_cast<uint64_t>(kvStart) * D + dOff], baseP);
            }
            Nd2NzParams padP{};
            padP.ndNum = 1U;
            padP.nValue = 16U;
            padP.dValue = static_cast<uint16_t>(dCur);
            padP.srcDValue = static_cast<uint16_t>(D);
            padP.dstNzC0Stride = static_cast<uint16_t>(vL1Rows);
            padP.dstNzNStride = 1U;
            DataCopy(l1V[alignedBase * C0_SIZE], vGm[headOff + dOff], padP);
            PipeBarrier<PIPE_MTE2>();

            Nd2NzParams tailP{};
            tailP.ndNum = 1U;
            tailP.nValue = static_cast<uint16_t>(remRows);
            tailP.dValue = static_cast<uint16_t>(dCur);
            tailP.srcDValue = static_cast<uint16_t>(D);
            tailP.dstNzC0Stride = static_cast<uint16_t>(vL1Rows);
            tailP.dstNzNStride = 1U;
            DataCopy(l1V[alignedBase * C0_SIZE], vGm[headOff + static_cast<uint64_t>(kvStart + alignedBase) * D + dOff], tailP);
        }
    }

    // AIC QK K-loop accumulator into target 64 KiB L0C half with early L1 release on last K-step
    static __aicore__ __attribute__((always_inline)) inline void ComputeQKChunk(
        LocalTensor<float>& l0cDst, LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K,
        uint32_t Br, uint32_t qkBc, uint32_t dAlignC0, bool initC,
        TEventID kFreeEv, bool releaseQ, TEventID qFreeEv,
        TEventID fixEv, bool& l0cDstBusy) {
        const uint32_t kTileMax = (std::is_same_v<T, half> && qkBc <= 128U) ? 128U : 64U;
        const uint32_t nFra = qkBc / 16U;
        uint32_t bufIdx = 0U;

        for (uint32_t kOff = 0U; kOff < dAlignC0; kOff += kTileMax) {
            const uint32_t kStep = (dAlignC0 - kOff < kTileMax) ? (dAlignC0 - kOff) : kTileMax;
            const uint32_t kC0 = kStep / C0_SIZE;
            LocalTensor<T>& l0a = (bufIdx == 0U) ? l0a0 : l0a1;
            LocalTensor<T>& l0b = (bufIdx == 0U) ? l0b0 : l0b1;
            const TEventID evId = (bufIdx == 0U) ? EVENT_ID0 : EVENT_ID1;

            if (kOff >= 2U * kTileMax) {
                WaitFlag<HardEvent::M_MTE1>(evId);
            }

            LoadData3DParamsV2Pro ldQ;
            ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
            ldQ.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                            (static_cast<uint64_t>(kOff) << 32U) |
                            (static_cast<uint64_t>(Br) << 16U) |
                            static_cast<uint64_t>(kStep);
            ldQ.fMatrixCtrl = false;
            LoadData<T>(l0a, l1Q, ldQ);

            LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFra), 1U, 0U, 0U, false, 0U);
            LoadData(l0b, l1K[kOff * qkBc], ldK);

            if (kOff + kTileMax >= dAlignC0) {
                SetFlag<HardEvent::MTE1_MTE2>(kFreeEv);
                if (releaseQ) {
                    SetFlag<HardEvent::MTE1_MTE2>(qFreeEv);
                }
            }

            SetFlag<HardEvent::MTE1_M>(evId);
            WaitFlag<HardEvent::MTE1_M>(evId);

            if (kOff == 0U && initC && l0cDstBusy) {
                WaitFlag<HardEvent::FIX_M>(fixEv);
                l0cDstBusy = false;
            }

            MmadParams mp{};
            mp.m = static_cast<uint16_t>(Br);
            mp.n = static_cast<uint16_t>(qkBc);
            mp.k = static_cast<uint16_t>(kStep);
            mp.cmatrixInitVal = initC && (kOff == 0U);
            Mmad(l0cDst, l0a, l0b, mp);
            if (Br * qkBc < 2560U && (!initC || dAlignC0 > kTileMax)) {
                PipeBarrier<PIPE_M>();
            }

            if (kOff + 2U * kTileMax < dAlignC0) {
                SetFlag<HardEvent::M_MTE1>(evId);
            }
            bufIdx ^= 1U;
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    }

    // AIC: S_l0c = Q_l1 [Br, dAlignC0] @ K_l1 [qkBc, dAlignC0]^T -> Fixpipe sWsGm
    // Splits qkBc=256 (Br=128) across disjoint (l0cS, l0cO) halves so Mmad(right) overlaps 100% with Fixpipe(left)!
    static __aicore__ __attribute__((always_inline)) inline void ComputeQKAndFixpipe(
        LocalTensor<float>& l0cS, LocalTensor<float>& l0cO,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K,
        GlobalTensor<float>& sWsGm, const FixpipeParamsV220& fpSBase,
        uint32_t wsSlot, uint32_t sSlotElems, bool waitSlotFree,
        uint32_t Br, uint32_t qkBc, uint32_t dAlignC0,
        TEventID kFreeEv, bool releaseQ, TEventID qFreeEv,
        bool& l0cSBusy, bool& l0cOBusy) {
        if constexpr (std::is_same_v<T, half>) {
            if (Br * qkBc * 4U > 65536U) {
                const uint32_t kC0 = dAlignC0 / C0_SIZE;
                LoadData3DParamsV2Pro ldQ;
                ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                ldQ.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(Br) << 16U) |
                                static_cast<uint64_t>(dAlignC0);
                ldQ.fMatrixCtrl = false;
                LoadData<T>(l0a0, l1Q, ldQ);
                if (releaseQ) {
                    SetFlag<HardEvent::MTE1_MTE2>(qFreeEv);
                }

                LoadData2DParams ldK8(0U, 8U, 1U, 0U, 0U, false, 0U);
                for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                    LoadData(l0b0[c0 * 2048U], l1K[c0 * 4096U], ldK8);
                }
                for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                    LoadData(l0b1[c0 * 2048U], l1K[c0 * 4096U + 2048U], ldK8);
                }
                SetFlag<HardEvent::MTE1_MTE2>(kFreeEv);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                if (l0cSBusy) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    l0cSBusy = false;
                }
                MmadParams mp{};
                mp.m = static_cast<uint16_t>(Br);
                mp.n = 128U;
                mp.k = static_cast<uint16_t>(dAlignC0);
                mp.cmatrixInitVal = true;
                Mmad(l0cS, l0a0, l0b0, mp);

                if (waitSlotFree) {
                    CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(wsSlot));
                }
                FixpipeParamsV220 fpSHalf = fpSBase;
                fpSHalf.nSize = 128U;
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems], l0cS, fpSHalf);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                l0cSBusy = true;

                if (l0cOBusy) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                    l0cOBusy = false;
                }
                Mmad(l0cO, l0a0, l0b1, mp);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);

                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems + 128U], l0cO, fpSHalf);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                l0cOBusy = true;
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagSReady(wsSlot));
                return;
            }
        }

        ComputeQKChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1Q, l1K,
                       Br, qkBc, dAlignC0, true, kFreeEv, releaseQ, qFreeEv, EVENT_ID0, l0cSBusy);

        if (waitSlotFree) {
            CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(wsSlot));
        }
        FixpipeParamsV220 fpSCur = fpSBase;
        fpSCur.nSize = static_cast<uint16_t>(qkBc);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems], l0cS, fpSCur);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        l0cSBusy = true;
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagSReady(wsSlot));
    }

    // AIC: O_l0c [64 KiB, 128 KiB) = P_l1 [Br, actualBc] @ V_l1 [actualBc, dAlign16] (with kOff=0 V preloaded in l0b0)
    static __aicore__ __attribute__((always_inline)) inline void ComputePVPreloadedV0(
        LocalTensor<float>& l0cO, LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<T>& l1P, LocalTensor<T>& l1V,
        uint32_t Br, uint32_t actualBc, uint32_t dAlign16, uint32_t kTileMax,
        TEventID vFreeEv, bool& l0cOBusy) {
        uint32_t bufIdx = 0U;

        for (uint32_t kOff = 0U; kOff < actualBc; kOff += kTileMax) {
            const uint32_t kStep = (actualBc - kOff < kTileMax) ? (actualBc - kOff) : kTileMax;
            LocalTensor<T>& l0a = (bufIdx == 0U) ? l0a0 : l0a1;
            LocalTensor<T>& l0b = (bufIdx == 0U) ? l0b0 : l0b1;
            const TEventID evId = (bufIdx == 0U) ? EVENT_ID0 : EVENT_ID1;

            if (kOff >= 2U * kTileMax) {
                WaitFlag<HardEvent::M_MTE1>(evId);
            }

            LoadData3DParamsV2Pro ldP;
            ldP.channelSize = static_cast<uint16_t>(actualBc);
            ldP.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                            (static_cast<uint64_t>(kOff) << 32U) |
                            (static_cast<uint64_t>(Br) << 16U) |
                            static_cast<uint64_t>(kStep);
            ldP.fMatrixCtrl = false;
            LoadData<T>(l0a, l1P, ldP);

            if (kOff > 0U) {
                LoadData3DParamsV2Pro ldV;
                ldV.channelSize = static_cast<uint16_t>(dAlign16);
                ldV.extConfig = (static_cast<uint64_t>(kOff) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(kStep) << 16U) |
                                static_cast<uint64_t>(dAlign16);
                ldV.fMatrixCtrl = true;
                LoadData<T>(l0b, l1V, ldV);
            }

            if (kOff + kTileMax >= actualBc) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                if (kOff > 0U) {
                    SetFlag<HardEvent::MTE1_MTE2>(vFreeEv);
                }
            }

            SetFlag<HardEvent::MTE1_M>(evId);
            WaitFlag<HardEvent::MTE1_M>(evId);

            if (kOff == 0U && l0cOBusy) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                l0cOBusy = false;
            }

            MmadParams mp{};
            mp.m = static_cast<uint16_t>(Br);
            mp.n = static_cast<uint16_t>(dAlign16);
            mp.k = static_cast<uint16_t>(kStep);
            mp.cmatrixInitVal = (kOff == 0U);
            Mmad(l0cO, l0a, l0b, mp);
            if (Br * dAlign16 < 2560U && actualBc > kTileMax) {
                PipeBarrier<PIPE_M>();
            }

            if (kOff + 2U * kTileMax < actualBc) {
                SetFlag<HardEvent::M_MTE1>(evId);
            }
            bufIdx ^= 1U;
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    }

    // AIC: D-chunk PV accumulator (FP32 Large-D dCols <= 128) with early L1 release on last K-step
    static __aicore__ __attribute__((always_inline)) inline void ComputePVChunk(
        LocalTensor<float>& l0cDst, LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<T>& l1P, LocalTensor<T>& l1V,
        uint32_t Br, uint32_t actualBc, uint32_t dCols,
        bool releaseP, TEventID vFreeEv) {
        constexpr uint32_t kTileMax = 64U;
        uint32_t bufIdx = 0U;

        for (uint32_t kOff = 0U; kOff < actualBc; kOff += kTileMax) {
            const uint32_t kStep = (actualBc - kOff < kTileMax) ? (actualBc - kOff) : kTileMax;
            LocalTensor<T>& l0a = (bufIdx == 0U) ? l0a0 : l0a1;
            LocalTensor<T>& l0b = (bufIdx == 0U) ? l0b0 : l0b1;
            const TEventID evId = (bufIdx == 0U) ? EVENT_ID0 : EVENT_ID1;

            if (kOff >= 2U * kTileMax) {
                WaitFlag<HardEvent::M_MTE1>(evId);
            }

            LoadData3DParamsV2Pro ldP;
            ldP.channelSize = static_cast<uint16_t>(actualBc);
            ldP.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                            (static_cast<uint64_t>(kOff) << 32U) |
                            (static_cast<uint64_t>(Br) << 16U) |
                            static_cast<uint64_t>(kStep);
            ldP.fMatrixCtrl = false;
            LoadData<T>(l0a, l1P, ldP);

            LoadData3DParamsV2Pro ldV;
            ldV.channelSize = static_cast<uint16_t>(dCols);
            ldV.extConfig = (static_cast<uint64_t>(kOff) << 48U) |
                            (static_cast<uint64_t>(0U) << 32U) |
                            (static_cast<uint64_t>(kStep) << 16U) |
                            static_cast<uint64_t>(dCols);
            ldV.fMatrixCtrl = true;
            LoadData<T>(l0b, l1V, ldV);

            if (kOff + kTileMax >= actualBc) {
                SetFlag<HardEvent::MTE1_MTE2>(vFreeEv);
                if (releaseP) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                }
            }

            SetFlag<HardEvent::MTE1_M>(evId);
            WaitFlag<HardEvent::MTE1_M>(evId);

            MmadParams mp{};
            mp.m = static_cast<uint16_t>(Br);
            mp.n = static_cast<uint16_t>(dCols);
            mp.k = static_cast<uint16_t>(kStep);
            mp.cmatrixInitVal = (kOff == 0U);
            Mmad(l0cDst, l0a, l0b, mp);
            if (Br * dCols < 2560U && actualBc > kTileMax) {
                PipeBarrier<PIPE_M>();
            }

            if (kOff + 2U * kTileMax < actualBc) {
                SetFlag<HardEvent::M_MTE1>(evId);
            }
            bufIdx ^= 1U;
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    }

    // ------------------------------------------------------------------------
    // AIC Sub-Engine 1 (noinline, 5 args, 0 stack): Single-Tile L1 Standard Path
    // 3-Slot Ring + PreLaunch=2 + Disjoint L0C + Preloaded V0 + Async Q/K/V Overlap
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((noinline)) void RunAicStandard(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        if constexpr (!std::is_same_v<T, half>) {
            SetHF32Mode(false);
            SetHF32TransMode(false);
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t Bc = td->Bc;
        const uint32_t dAlignC0 = td->dAlignC0;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t totalTasks = td->totalTasks;
        const uint32_t isCausal = td->isCausal;
        const uint32_t hasMask = td->hasMask;
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const bool l2GroupCausal = ShouldGroupCausalHeads(isCausal, numQBlocks, numHeads, usedCores, S, D);

        TaskStep s0{};
        s0.taskSeq = 0U;
        if (!LoadTaskForRound(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal, s0)) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t pSlotBytes = td->pSlotBytes;
        const uint32_t oSlotBytes = td->oSlotBytes;
        const uint32_t sSlotElems = sSlotBytes >> 2U;
        const uint32_t pSlotElems = pSlotBytes / ELEM_BYTES;
        const uint32_t oSlotElems = oSlotBytes >> 2U;
        GM_ADDR sWsBase = wsAddr + wsBase;
        GM_ADDR pWsBase = sWsBase + static_cast<uint64_t>(WS_SLOTS) * sSlotBytes;
        GM_ADDR oWsBase = pWsBase + static_cast<uint64_t>(WS_SLOTS) * pSlotBytes;

        GlobalTensor<float> sWsGm, oWsGm;
        GlobalTensor<T> pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sWsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pWsBase));
        oWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(oWsBase));

        const bool qSingleBuf = (Br * dAlignC0 * ELEM_BYTES > 65536U);
        const bool splitO = (Br * dAlign16 * 4U > 65536U);
        LocalTensor<T> l1Q0(TPosition::A1, 0U, (qSingleBuf ? 131072U : 65536U) / ELEM_BYTES);
        LocalTensor<T> l1Q1(TPosition::A1, 65536U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1P(TPosition::A1, 131072U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1K0(TPosition::B1, 196608U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1K1(TPosition::B1, 262144U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V0(TPosition::B1, 327680U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V1(TPosition::B1, 393216U, 65536U / ELEM_BYTES);

        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0cS(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0cO(TPosition::CO1, 65536U, 16384U);

        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(Br), padList, FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1U, static_cast<uint16_t>(Bc), padList, FmatrixMode::FMATRIX_RIGHT);

        FixpipeParamsV220 fpS{};
        fpS.nSize = static_cast<uint16_t>(Bc);
        fpS.mSize = static_cast<uint16_t>(Br);
        fpS.srcStride = static_cast<uint16_t>(Br);
        fpS.dstStride = Bc;
        fpS.quantPre = QuantMode_t::NoQuant;

        FixpipeParamsV220 fpO{};
        fpO.nSize = static_cast<uint16_t>(dAlign16);
        fpO.mSize = static_cast<uint16_t>(Br);
        fpO.srcStride = static_cast<uint16_t>(Br);
        fpO.dstStride = dAlign16;
        fpO.quantPre = QuantMode_t::NoQuant;

        uint32_t pvKTileMax = 64U;
        if constexpr (std::is_same_v<T, half>) {
            pvKTileMax = (dAlign16 <= 128U) ? 128U : 64U;
        } else {
            pvKTileMax = (dAlign16 > 128U) ? 32U : 64U;
        }

        bool kBusy0 = false, kBusy1 = false;
        bool vBusy0 = false, vBusy1 = false;
        bool qBusy0 = false, qBusy1 = false;
        bool pBusy = false;
        bool l0cSBusy = false;
        bool l0cOBusy = false;

        TaskStep s1 = NextStep(s0, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal);

        // Prologue Stage 0: C1(step=0) -> sWsGm[0], overlapped with V[0] & Q/K[1] MTE2 prefetches
        {
            const uint64_t headOff0 = static_cast<uint64_t>(s0.bh) * headStride;
            const uint32_t curBc0 = GetAicCurBc(s0, S, Bc, isCausal, hasMask);
            const uint32_t qkBc0 = (((curBc0 & 63U) == 0U) && (hasMask == 0U)) ? curBc0 : Bc;

            LoadNd2NzToL1(l1Q0, qGm, headOff0 + static_cast<uint64_t>(s0.qStart) * D, s0.curBr, D, D, Br);
            LoadNd2NzToL1(l1K0, kGm, headOff0, curBc0, D, D, qkBc0);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            LoadVChunkToL1(l1V0, vGm, headOff0, 0U, curBc0, Bc, 0U, D, D);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            if (s1.valid && !(s1.kv == 0U && qSingleBuf)) {
                const uint64_t headOff1 = static_cast<uint64_t>(s1.bh) * headStride;
                const uint32_t kvStart1 = s1.kv * Bc;
                const uint32_t curBc1 = GetAicCurBc(s1, S, Bc, isCausal, hasMask);
                const uint32_t qkBc1 = (((curBc1 & 63U) == 0U) && (hasMask == 0U)) ? curBc1 : Bc;
                if (s1.kv == 0U) {
                    LoadNd2NzToL1(l1Q1, qGm, headOff1 + static_cast<uint64_t>(s1.qStart) * D, s1.curBr, D, D, Br);
                }
                LoadNd2NzToL1(l1K1, kGm, headOff1 + static_cast<uint64_t>(kvStart1) * D, curBc1, D, D, qkBc1);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            const bool relQ0 = (s0.kv + 1U == s0.numKvBlocks);
            ComputeQKAndFixpipe(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, l1Q0, l1K0,
                                sWsGm, fpS, 0U, sSlotElems, false,
                                Br, qkBc0, dAlignC0, EVENT_ID0, relQ0, EVENT_ID5, l0cSBusy, l0cOBusy);
            kBusy0 = true;
            if (relQ0) {
                qBusy0 = true;
            }
        }

        // Prologue Stage 1 (preLaunch = 2): C1(step=1) -> sWsGm[1], overlapped with V[1] load & AIV V1(0)
        if (s1.valid) {
            const uint64_t headOff1 = static_cast<uint64_t>(s1.bh) * headStride;
            const uint32_t kvStart1 = s1.kv * Bc;
            const uint32_t curBc1 = GetAicCurBc(s1, S, Bc, isCausal, hasMask);
            const uint32_t qkBc1 = (((curBc1 & 63U) == 0U) && (hasMask == 0U)) ? curBc1 : Bc;
            const uint32_t qSlot1 = qSingleBuf ? 0U : (s1.taskSeq & 1U);
            const bool relQ1 = (s1.kv + 1U == s1.numKvBlocks);

            if (s1.kv == 0U && qSingleBuf) {
                if (qBusy0) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                    qBusy0 = false;
                }
                LoadNd2NzToL1(l1Q0, qGm, headOff1 + static_cast<uint64_t>(s1.qStart) * D, s1.curBr, D, D, Br);
                LoadNd2NzToL1(l1K1, kGm, headOff1 + static_cast<uint64_t>(kvStart1) * D, curBc1, D, D, qkBc1);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            LoadVChunkToL1(l1V1, vGm, headOff1, kvStart1, curBc1, Bc, 0U, D, D);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            LocalTensor<T>& qBuf1 = (qSlot1 == 0U) ? l1Q0 : l1Q1;
            ComputeQKAndFixpipe(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, qBuf1, l1K1,
                                sWsGm, fpS, 1U, sSlotElems, false,
                                Br, qkBc1, dAlignC0, EVENT_ID1, relQ1, qSlot1 == 0U ? EVENT_ID5 : EVENT_ID6, l0cSBusy, l0cOBusy);
            kBusy1 = true;
            if (relQ1) {
                if (qSlot1 == 0U) qBusy0 = true; else qBusy1 = true;
            }
        }

        // Continuous Cross-Task Main Loop: C2(step) + C1(step + 2)
        uint32_t totalSteps = 0U;
        uint32_t slot = 0U;
        for (uint32_t step = 0U; s0.valid; ++step) {
            totalSteps = step + 1U;
            const uint32_t vSlot = step & 1U;
            const TEventID vEv = (vSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
            const TEventID kEv2 = (vSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            LocalTensor<T>& curL1V = (vSlot == 0U) ? l1V0 : l1V1;
            LocalTensor<T>& nxtL1K = (vSlot == 0U) ? l1K0 : l1K1;

            TaskStep s2{};
            s2.valid = false;
            if (s1.valid) {
                s2 = NextStep(s1, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal);
            }

            // 1) C2(step): Preload V[step] into L0B BEFORE P_READY wait!
            const uint32_t curBc = GetAicCurBc(s0, S, Bc, isCausal, hasMask);
            const uint32_t actualBc = CeilAlignU(curBc, 16U);

            WaitFlag<HardEvent::MTE2_MTE1>(vEv);
            if (splitO) {
                const uint32_t dStep1 = dAlign16 - 128U;
                LoadData3DParamsV2Pro ldV0;
                ldV0.channelSize = 128U;
                ldV0.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                 (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(actualBc) << 16U) |
                                 128ULL;
                ldV0.fMatrixCtrl = true;
                LoadData<T>(l0b0, curL1V, ldV0);

                LoadData3DParamsV2Pro ldV1;
                ldV1.channelSize = static_cast<uint16_t>(dStep1);
                ldV1.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                 (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(actualBc) << 16U) |
                                 static_cast<uint64_t>(dStep1);
                ldV1.fMatrixCtrl = true;
                LoadData<T>(l0b1, curL1V[128U * Bc], ldV1);
                SetFlag<HardEvent::MTE1_MTE2>(vEv);
                if (vSlot == 0U) vBusy0 = true; else vBusy1 = true;
            } else {
                const uint32_t kStep0 = (actualBc < pvKTileMax) ? actualBc : pvKTileMax;
                LoadData3DParamsV2Pro ldV0;
                ldV0.channelSize = static_cast<uint16_t>(dAlign16);
                ldV0.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                 (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(kStep0) << 16U) |
                                 static_cast<uint64_t>(dAlign16);
                ldV0.fMatrixCtrl = true;
                LoadData<T>(l0b0, curL1V, ldV0);
                if (actualBc <= pvKTileMax) {
                    SetFlag<HardEvent::MTE1_MTE2>(vEv);
                    if (vSlot == 0U) vBusy0 = true; else vBusy1 = true;
                }
            }

            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FlagPReady(slot));
            if (pBusy) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                pBusy = false;
            }
            LoadNd2NzToL1(l1P, pWsGm, static_cast<uint64_t>(slot) * pSlotElems, Br, actualBc, Bc, Br);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

            // Issue MTE2 prefetch for Q[step+2] & K[step+2] IMMEDIATELY so it overlaps 100% with ComputePV + Fixpipe(O)!
            uint64_t s2HeadOff = 0ULL;
            uint32_t s2KvStart = 0U;
            uint32_t s2CurBc = 0U;
            uint32_t s2QkBc = Bc;
            uint32_t qSlot2 = 0U;
            if (s2.valid) {
                s2HeadOff = static_cast<uint64_t>(s2.bh) * headStride;
                s2KvStart = s2.kv * Bc;
                s2CurBc = GetAicCurBc(s2, S, Bc, isCausal, hasMask);
                s2QkBc = (((s2CurBc & 63U) == 0U) && (hasMask == 0U)) ? s2CurBc : Bc;
                qSlot2 = qSingleBuf ? 0U : (s2.taskSeq & 1U);
                if (s2.kv == 0U) {
                    if (qSlot2 == 0U) {
                        if (qBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); qBusy0 = false; }
                        LoadNd2NzToL1(l1Q0, qGm, s2HeadOff + static_cast<uint64_t>(s2.qStart) * D, s2.curBr, D, D, Br);
                    } else {
                        if (qBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); qBusy1 = false; }
                        LoadNd2NzToL1(l1Q1, qGm, s2HeadOff + static_cast<uint64_t>(s2.qStart) * D, s2.curBr, D, D, Br);
                    }
                }
                if (vSlot == 0U) {
                    if (kBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); kBusy0 = false; }
                } else {
                    if (kBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); kBusy1 = false; }
                }
                LoadNd2NzToL1(nxtL1K, kGm, s2HeadOff + static_cast<uint64_t>(s2KvStart) * D, s2CurBc, D, D, s2QkBc);
                SetFlag<HardEvent::MTE2_MTE1>(kEv2);
            }

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            if (splitO) {
                const uint32_t dStep1 = dAlign16 - 128U;
                LoadData3DParamsV2Pro ldP;
                ldP.channelSize = static_cast<uint16_t>(actualBc);
                ldP.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(Br) << 16U) |
                                static_cast<uint64_t>(actualBc);
                ldP.fMatrixCtrl = false;
                LoadData<T>(l0a0, l1P, ldP);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                pBusy = true;

                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                if (l0cSBusy) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    l0cSBusy = false;
                }

                MmadParams mp0{};
                mp0.m = static_cast<uint16_t>(Br);
                mp0.n = 128U;
                mp0.k = static_cast<uint16_t>(actualBc);
                mp0.cmatrixInitVal = true;
                Mmad(l0cS, l0a0, l0b0, mp0);

                FixpipeParamsV220 fpO0 = fpO;
                fpO0.nSize = 128U;
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                Fixpipe<float, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems], l0cS, fpO0);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                l0cSBusy = true;

                if (l0cOBusy) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                    l0cOBusy = false;
                }
                MmadParams mp1{};
                mp1.m = static_cast<uint16_t>(Br);
                mp1.n = static_cast<uint16_t>(dStep1);
                mp1.k = static_cast<uint16_t>(actualBc);
                mp1.cmatrixInitVal = true;
                Mmad(l0cO, l0a0, l0b1, mp1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);

                FixpipeParamsV220 fpO1 = fpO;
                fpO1.nSize = static_cast<uint16_t>(dStep1);
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                Fixpipe<float, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems + 128U], l0cO, fpO1);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                l0cOBusy = true;
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagOReady(slot));
            } else {
                ComputePVPreloadedV0(l0cO, l0a0, l0a1, l0b0, l0b1, l1P, curL1V,
                                     Br, actualBc, dAlign16, pvKTileMax, vEv, l0cOBusy);
                pBusy = true;
                if (actualBc > pvKTileMax) {
                    if (vSlot == 0U) vBusy0 = true; else vBusy1 = true;
                }

                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                Fixpipe<float, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems], l0cO, fpO);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                l0cOBusy = true;
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagOReady(slot));
            }

            // 2) C1(step + 2): Launch V[step+2] MTE2 concurrently with ComputeQK(step+2) + Fixpipe(S[step+2])!
            if (s2.valid) {
                const uint32_t slot2 = (slot == 0U) ? 2U : (slot - 1U);
                const bool relQ2 = (s2.kv + 1U == s2.numKvBlocks);

                if (vSlot == 0U) {
                    if (vBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); vBusy0 = false; }
                } else {
                    if (vBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); vBusy1 = false; }
                }
                LoadVChunkToL1(curL1V, vGm, s2HeadOff, s2KvStart, s2CurBc, Bc, 0U, D, D);
                SetFlag<HardEvent::MTE2_MTE1>(vEv);

                WaitFlag<HardEvent::MTE2_MTE1>(kEv2);
                LocalTensor<T>& qBuf2 = (qSlot2 == 0U) ? l1Q0 : l1Q1;
                ComputeQKAndFixpipe(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, qBuf2, nxtL1K,
                                    sWsGm, fpS, slot2, sSlotElems, step >= 1U,
                                    Br, s2QkBc, dAlignC0, kEv2, relQ2, qSlot2 == 0U ? EVENT_ID5 : EVENT_ID6, l0cSBusy, l0cOBusy);
                if (vSlot == 0U) kBusy0 = true; else kBusy1 = true;
                if (relQ2) {
                    if (qSlot2 == 0U) qBusy0 = true; else qBusy1 = true;
                }
            }

            s0 = s1;
            s1 = s2;
            slot = (slot == 2U) ? 0U : (slot + 1U);
        }

        if (totalSteps >= 1U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(0U));
        if (totalSteps >= 2U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(1U));
        if (totalSteps >= 3U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(2U));
        if (l0cSBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (l0cOBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        if (kBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (kBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (vBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (vBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        if (pBusy)    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        if (qBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        if (qBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
    }

    // ------------------------------------------------------------------------
    // AIC Sub-Engine 2 (noinline, 5 args, 0 stack): FP32 Large-D L1 D-Chunked Engine
    // Br=128, Bc=128, 128 < D <= 256: 3-Slot Ring + PreLaunch=2 + Disjoint L0C Overlap
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((noinline)) void RunAicDSplit(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        SetHF32Mode(false);
        SetHF32TransMode(false);

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t Bc = td->Bc;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t totalTasks = td->totalTasks;
        const uint32_t isCausal = td->isCausal;
        const uint32_t hasMask = td->hasMask;
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const bool l2GroupCausal = ShouldGroupCausalHeads(isCausal, numQBlocks, numHeads, usedCores, S, D);

        TaskStep s0{};
        s0.taskSeq = 0U;
        if (!LoadTaskForRound(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal, s0)) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t pSlotBytes = td->pSlotBytes;
        const uint32_t oSlotBytes = td->oSlotBytes;
        const uint32_t sSlotElems = sSlotBytes >> 2U;
        const uint32_t pSlotElems = pSlotBytes / ELEM_BYTES;
        const uint32_t oSlotElems = oSlotBytes >> 2U;
        GM_ADDR sWsBase = wsAddr + wsBase;
        GM_ADDR pWsBase = sWsBase + static_cast<uint64_t>(WS_SLOTS) * sSlotBytes;
        GM_ADDR oWsBase = pWsBase + static_cast<uint64_t>(WS_SLOTS) * pSlotBytes;

        GlobalTensor<float> sWsGm, oWsGm;
        GlobalTensor<T> pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sWsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pWsBase));
        oWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(oWsBase));

        LocalTensor<T> l1Q0(TPosition::A1, 0U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1Q1(TPosition::A1, 65536U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1P(TPosition::A1, 131072U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1K0(TPosition::B1, 196608U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1K1(TPosition::B1, 262144U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V0(TPosition::B1, 327680U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V1(TPosition::B1, 393216U, 65536U / ELEM_BYTES);

        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0cS(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0cO(TPosition::CO1, 65536U, 16384U);

        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(Br), padList, FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1U, static_cast<uint16_t>(Bc), padList, FmatrixMode::FMATRIX_RIGHT);

        const uint32_t dCur1 = D - 128U;
        const uint32_t dAlignC0_1 = CeilAlignU(dCur1, 8U);
        const uint32_t dAlign16_1 = CeilAlignU(dCur1, 16U);

        FixpipeParamsV220 fpS{};
        fpS.nSize = static_cast<uint16_t>(Bc);
        fpS.mSize = static_cast<uint16_t>(Br);
        fpS.srcStride = static_cast<uint16_t>(Br);
        fpS.dstStride = Bc;
        fpS.quantPre = QuantMode_t::NoQuant;

        FixpipeParamsV220 fpO0{};
        fpO0.nSize = 128U;
        fpO0.mSize = static_cast<uint16_t>(Br);
        fpO0.srcStride = static_cast<uint16_t>(Br);
        fpO0.dstStride = dAlign16;
        fpO0.quantPre = QuantMode_t::NoQuant;

        FixpipeParamsV220 fpO1 = fpO0;
        fpO1.nSize = static_cast<uint16_t>(dAlign16_1);

        bool kBusy0 = false, kBusy1 = false;
        bool vBusy0 = false, vBusy1 = false;
        bool qBusy0 = false, qBusy1 = false;
        bool pBusy = false;
        bool l0cSBusy = false;
        bool l0cOBusy = false;

        TaskStep s1 = NextStep(s0, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal);

        // Prologue Stage 0: C1(0) -> sWsGm[0] + prefetch V(0)
        {
            const uint64_t headOff0 = static_cast<uint64_t>(s0.bh) * headStride;
            const uint64_t qOff0 = headOff0 + static_cast<uint64_t>(s0.qStart) * D;
            const uint32_t curBc0 = GetAicCurBc(s0, S, Bc, isCausal, hasMask);
            const bool relQ0 = (s0.kv + 1U == s0.numKvBlocks);

            LoadNd2NzToL1(l1Q0, qGm, qOff0, s0.curBr, 128U, D, Br);
            LoadNd2NzToL1(l1K0, kGm, headOff0, curBc0, 128U, D, Bc);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            LoadNd2NzToL1(l1Q1, qGm, qOff0 + 128U, s0.curBr, dCur1, D, Br);
            LoadNd2NzToL1(l1K1, kGm, headOff0 + 128U, curBc0, dCur1, D, Bc);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

            LoadVChunkToL1(l1V0, vGm, headOff0, 0U, curBc0, Bc, 0U, 128U, D);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            LoadVChunkToL1(l1V1, vGm, headOff0, 0U, curBc0, Bc, 128U, dCur1, D);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            ComputeQKChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1Q0, l1K0,
                           Br, Bc, 128U, true, EVENT_ID0, relQ0, EVENT_ID5, EVENT_ID0, l0cSBusy);
            kBusy0 = true;
            if (relQ0) qBusy0 = true;

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            ComputeQKChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1Q1, l1K1,
                           Br, Bc, dAlignC0_1, false, EVENT_ID1, relQ0, EVENT_ID6, EVENT_ID0, l0cSBusy);
            kBusy1 = true;
            if (relQ0) qBusy1 = true;

            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[0U], l0cS, fpS);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            l0cSBusy = true;
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagSReady(0U));
        }

        // Prologue Stage 1 (preLaunch = 2): C1(1) -> sWsGm[1] while l1V0/l1V1 holds V(0)
        if (s1.valid) {
            const uint64_t headOff1 = static_cast<uint64_t>(s1.bh) * headStride;
            const uint32_t kvStart1 = s1.kv * Bc;
            const uint32_t curBc1 = GetAicCurBc(s1, S, Bc, isCausal, hasMask);
            const uint64_t kOff1 = headOff1 + static_cast<uint64_t>(kvStart1) * D;
            const bool relQ1 = (s1.kv + 1U == s1.numKvBlocks);

            if (s1.kv == 0U) {
                if (qBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); qBusy0 = false; }
                LoadNd2NzToL1(l1Q0, qGm, headOff1 + static_cast<uint64_t>(s1.qStart) * D, s1.curBr, 128U, D, Br);
            }
            if (kBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); kBusy0 = false; }
            LoadNd2NzToL1(l1K0, kGm, kOff1, curBc1, 128U, D, Bc);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            if (s1.kv == 0U) {
                if (qBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); qBusy1 = false; }
                LoadNd2NzToL1(l1Q1, qGm, headOff1 + static_cast<uint64_t>(s1.qStart) * D + 128U, s1.curBr, dCur1, D, Br);
            }
            if (kBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); kBusy1 = false; }
            LoadNd2NzToL1(l1K1, kGm, kOff1 + 128U, curBc1, dCur1, D, Bc);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            ComputeQKChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1Q0, l1K0,
                           Br, Bc, 128U, true, EVENT_ID0, relQ1, EVENT_ID5, EVENT_ID0, l0cSBusy);
            kBusy0 = true;
            if (relQ1) qBusy0 = true;

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            ComputeQKChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1Q1, l1K1,
                           Br, Bc, dAlignC0_1, false, EVENT_ID1, relQ1, EVENT_ID6, EVENT_ID0, l0cSBusy);
            kBusy1 = true;
            if (relQ1) qBusy1 = true;

            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[sSlotElems], l0cS, fpS);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            l0cSBusy = true;
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagSReady(1U));
        }

        // Main Loop: C2(step) + prefetch Q/K(step+2) + prefetch V(step+1) + C1(step+2)
        uint32_t totalSteps = 0U;
        uint32_t slot = 0U;
        for (uint32_t step = 0U; s0.valid; ++step) {
            totalSteps = step + 1U;
            TaskStep s2{};
            s2.valid = false;
            if (s1.valid) {
                s2 = NextStep(s1, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal);
            }

            const uint32_t curBc = GetAicCurBc(s0, S, Bc, isCausal, hasMask);
            const uint32_t actualBc = CeilAlignU(curBc, 16U);

            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FlagPReady(slot));
            if (pBusy) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                pBusy = false;
            }
            LoadNd2NzToL1(l1P, pWsGm, static_cast<uint64_t>(slot) * pSlotElems, Br, actualBc, Bc, Br);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

            // Prefetch Q(step+2) & K(step+2) onto PIPE_MTE2 concurrently with ComputePV(step)!
            if (s2.valid) {
                const uint64_t s2HeadOff = static_cast<uint64_t>(s2.bh) * headStride;
                const uint32_t s2KvStart = s2.kv * Bc;
                const uint32_t s2CurBc = GetAicCurBc(s2, S, Bc, isCausal, hasMask);
                const uint64_t s2KOff = s2HeadOff + static_cast<uint64_t>(s2KvStart) * D;

                if (s2.kv == 0U) {
                    if (qBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); qBusy0 = false; }
                    LoadNd2NzToL1(l1Q0, qGm, s2HeadOff + static_cast<uint64_t>(s2.qStart) * D, s2.curBr, 128U, D, Br);
                }
                if (kBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); kBusy0 = false; }
                LoadNd2NzToL1(l1K0, kGm, s2KOff, s2CurBc, 128U, D, Bc);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                if (s2.kv == 0U) {
                    if (qBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); qBusy1 = false; }
                    LoadNd2NzToL1(l1Q1, qGm, s2HeadOff + static_cast<uint64_t>(s2.qStart) * D + 128U, s2.curBr, dCur1, D, Br);
                }
                if (kBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); kBusy1 = false; }
                LoadNd2NzToL1(l1K1, kGm, s2KOff + 128U, s2CurBc, dCur1, D, Bc);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            // ComputePV chunk 0 -> l0cS [0, 64 KiB)
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            if (l0cSBusy) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                l0cSBusy = false;
            }
            ComputePVChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1P, l1V0, Br, actualBc, 128U, false, EVENT_ID2);
            vBusy0 = true;

            uint64_t s1HeadOff = 0ULL;
            uint32_t s1KvStart = 0U;
            uint32_t s1CurBc = 0U;
            if (s1.valid) {
                s1HeadOff = static_cast<uint64_t>(s1.bh) * headStride;
                s1KvStart = s1.kv * Bc;
                s1CurBc = GetAicCurBc(s1, S, Bc, isCausal, hasMask);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                vBusy0 = false;
                LoadVChunkToL1(l1V0, vGm, s1HeadOff, s1KvStart, s1CurBc, Bc, 0U, 128U, D);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            }

            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            Fixpipe<float, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems], l0cS, fpO0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            l0cSBusy = true;

            // ComputePV chunk 1 -> disjoint l0cO [64 KiB, 128 KiB) overlapped with Fixpipe(fpO0)!
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            if (l0cOBusy) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                l0cOBusy = false;
            }
            ComputePVChunk(l0cO, l0a0, l0a1, l0b0, l0b1, l1P, l1V1, Br, actualBc, dAlign16_1, true, EVENT_ID3);
            pBusy = true;
            vBusy1 = true;

            if (s1.valid) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                vBusy1 = false;
                LoadVChunkToL1(l1V1, vGm, s1HeadOff, s1KvStart, s1CurBc, Bc, 128U, dCur1, D);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            }

            SetFlag<HardEvent::M_FIX>(EVENT_ID1);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
            Fixpipe<float, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems + 128U], l0cO, fpO1);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            l0cOBusy = true;
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagOReady(slot));

            // ComputeQK(step+2) -> l0cS overlapped with Fixpipe(fpO1) & V(step+1) DMA!
            if (s2.valid) {
                const uint32_t slot2 = (slot == 0U) ? 2U : (slot - 1U);
                const bool relQ2 = (s2.kv + 1U == s2.numKvBlocks);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                ComputeQKChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1Q0, l1K0,
                               Br, Bc, 128U, true, EVENT_ID0, relQ2, EVENT_ID5, EVENT_ID0, l0cSBusy);
                kBusy0 = true;
                if (relQ2) qBusy0 = true;

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                ComputeQKChunk(l0cS, l0a0, l0a1, l0b0, l0b1, l1Q1, l1K1,
                               Br, Bc, dAlignC0_1, false, EVENT_ID1, relQ2, EVENT_ID6, EVENT_ID0, l0cSBusy);
                kBusy1 = true;
                if (relQ2) qBusy1 = true;

                if (step >= 1U) {
                    CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(slot2));
                }
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[slot2 * sSlotElems], l0cS, fpS);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                l0cSBusy = true;
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagSReady(slot2));
            }

            s0 = s1;
            s1 = s2;
            slot = (slot == 2U) ? 0U : (slot + 1U);
        }

        if (totalSteps >= 1U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(0U));
        if (totalSteps >= 2U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(1U));
        if (totalSteps >= 3U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(2U));
        if (l0cSBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (l0cOBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        if (kBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (kBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (vBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (vBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        if (pBusy)    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        if (qBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        if (qBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
    }

    // Helper for RunAicKvSplit QK stage: ping-pongs 128-col KV sub-blocks across (l0c0, l0c1) for zero FIX_M stall!
    static __aicore__ __attribute__((always_inline)) inline void RunKvSplitQK(
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K0, LocalTensor<T>& l1K1,
        GlobalTensor<float>& sWsGm, const FixpipeParamsV220& fpSLeft,
        uint32_t wsSlot, uint32_t sSlotElems, bool waitSlotFree,
        uint32_t Br, uint32_t dAlignC0, bool hasSub1,
        bool relQ, TEventID qFreeEv,
        uint32_t& l0cToggle, bool& kBusy0, bool& kBusy1, bool& l0c0Busy, bool& l0c1Busy) {
        {
            LocalTensor<float>& curL0c = (l0cToggle == 0U) ? l0c0 : l0c1;
            const TEventID fixEv = (l0cToggle == 0U) ? EVENT_ID0 : EVENT_ID1;
            bool& curBusy = (l0cToggle == 0U) ? l0c0Busy : l0c1Busy;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            ComputeQKChunk(curL0c, l0a0, l0a1, l0b0, l0b1, l1Q, l1K0,
                           Br, 128U, dAlignC0, true, EVENT_ID0, relQ && !hasSub1, qFreeEv, fixEv, curBusy);
            kBusy0 = true;

            if (waitSlotFree) {
                CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(wsSlot));
            }
            SetFlag<HardEvent::M_FIX>(fixEv);
            WaitFlag<HardEvent::M_FIX>(fixEv);
            Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems], curL0c, fpSLeft);
            SetFlag<HardEvent::FIX_M>(fixEv);
            curBusy = true;
            l0cToggle ^= 1U;
        }

        if (hasSub1) {
            LocalTensor<float>& curL0c = (l0cToggle == 0U) ? l0c0 : l0c1;
            const TEventID fixEv = (l0cToggle == 0U) ? EVENT_ID0 : EVENT_ID1;
            bool& curBusy = (l0cToggle == 0U) ? l0c0Busy : l0c1Busy;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            ComputeQKChunk(curL0c, l0a0, l0a1, l0b0, l0b1, l1Q, l1K1,
                           Br, 128U, dAlignC0, true, EVENT_ID1, relQ, qFreeEv, fixEv, curBusy);
            kBusy1 = true;

            SetFlag<HardEvent::M_FIX>(fixEv);
            WaitFlag<HardEvent::M_FIX>(fixEv);
            Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems + 128U], curL0c, fpSLeft);
            SetFlag<HardEvent::FIX_M>(fixEv);
            curBusy = true;
            l0cToggle ^= 1U;
        }
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagSReady(wsSlot));
    }

    // ------------------------------------------------------------------------
    // AIC Sub-Engine 3 (noinline, 5 args, 0 stack): FP16 Large-D Wide-KV Engine
    // Br=128, Bc=256, 128 < D <= 256: 3-Slot Ring + PreLaunch=2 + 100% Disjoint L0C + Resident L0A P
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((noinline)) void RunAicKvSplit(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t Bc = td->Bc;
        const uint32_t dAlignC0 = td->dAlignC0;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t totalTasks = td->totalTasks;
        const uint32_t isCausal = td->isCausal;
        const uint32_t hasMask = td->hasMask;
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const bool l2GroupCausal = ShouldGroupCausalHeads(isCausal, numQBlocks, numHeads, usedCores, S, D);

        TaskStep s0{};
        s0.taskSeq = 0U;
        if (!LoadTaskForRound(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal, s0)) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t pSlotBytes = td->pSlotBytes;
        const uint32_t oSlotBytes = td->oSlotBytes;
        const uint32_t sSlotElems = sSlotBytes >> 2U;
        const uint32_t pSlotElems = pSlotBytes / ELEM_BYTES;
        const uint32_t oSlotElems = oSlotBytes >> 2U;
        GM_ADDR sWsBase = wsAddr + wsBase;
        GM_ADDR pWsBase = sWsBase + static_cast<uint64_t>(WS_SLOTS) * sSlotBytes;
        GM_ADDR oWsBase = pWsBase + static_cast<uint64_t>(WS_SLOTS) * pSlotBytes;

        GlobalTensor<float> sWsGm, oWsGm;
        GlobalTensor<T> pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sWsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pWsBase));
        oWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(oWsBase));

        LocalTensor<T> l1Q0(TPosition::A1, 0U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1Q1(TPosition::A1, 65536U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1P(TPosition::A1, 131072U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1PRight(TPosition::A1, 131072U + Br * 128U * ELEM_BYTES, 32768U / ELEM_BYTES);
        LocalTensor<T> l1K0(TPosition::B1, 196608U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1K1(TPosition::B1, 262144U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V0(TPosition::B1, 327680U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V1(TPosition::B1, 393216U, 65536U / ELEM_BYTES);

        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0c0(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0c1(TPosition::CO1, 65536U, 16384U);

        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(Br), padList, FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1U, 128U, padList, FmatrixMode::FMATRIX_RIGHT);

        const uint32_t dStep1 = dAlign16 - 128U;

        FixpipeParamsV220 fpSLeft{};
        fpSLeft.nSize = 128U;
        fpSLeft.mSize = static_cast<uint16_t>(Br);
        fpSLeft.srcStride = static_cast<uint16_t>(Br);
        fpSLeft.dstStride = Bc;
        fpSLeft.quantPre = QuantMode_t::NoQuant;

        FixpipeParamsV220 fpO0{};
        fpO0.nSize = 128U;
        fpO0.mSize = static_cast<uint16_t>(Br);
        fpO0.srcStride = static_cast<uint16_t>(Br);
        fpO0.dstStride = dAlign16;
        fpO0.quantPre = QuantMode_t::NoQuant;

        FixpipeParamsV220 fpO1 = fpO0;
        fpO1.nSize = static_cast<uint16_t>(dStep1);

        bool kBusy0 = false, kBusy1 = false;
        bool vBusy0 = false, vBusy1 = false;
        bool qBusy0 = false, qBusy1 = false;
        bool pBusy = false;
        bool l0c0Busy = false;
        bool l0c1Busy = false;
        uint32_t l0cToggle = 0U;

        TaskStep s1 = NextStep(s0, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal);

        // Prologue Stage 0: C1(0) -> sWsGm[0] + prefetch V(0) (+ Q(1) into l1Q1 if new task!)
        {
            const uint64_t headOff0 = static_cast<uint64_t>(s0.bh) * headStride;
            const uint32_t aicBc0 = GetAicCurBc(s0, S, Bc, isCausal, hasMask);
            const uint32_t sub0Bc = (aicBc0 < 128U) ? aicBc0 : 128U;
            const bool hasSub1 = (aicBc0 > 128U);
            const bool relQ0 = (s0.kv + 1U == s0.numKvBlocks);

            LoadNd2NzToL1(l1Q0, qGm, headOff0 + static_cast<uint64_t>(s0.qStart) * D, s0.curBr, D, D, Br);
            LoadNd2NzToL1(l1K0, kGm, headOff0, sub0Bc, D, D, 128U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            if (hasSub1) {
                LoadNd2NzToL1(l1K1, kGm, headOff0 + 128ULL * D, aicBc0 - 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            LoadVChunkToL1(l1V0, vGm, headOff0, 0U, sub0Bc, 128U, 0U, D, D);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            if (hasSub1) {
                LoadVChunkToL1(l1V1, vGm, headOff0, 128U, aicBc0 - 128U, 128U, 0U, D, D);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            }
            if (s1.valid && s1.kv == 0U) {
                const uint64_t headOff1 = static_cast<uint64_t>(s1.bh) * headStride;
                LoadNd2NzToL1(l1Q1, qGm, headOff1 + static_cast<uint64_t>(s1.qStart) * D, s1.curBr, D, D, Br);
            }

            RunKvSplitQK(l0c0, l0c1, l0a0, l0a1, l0b0, l0b1, l1Q0, l1K0, l1K1,
                         sWsGm, fpSLeft, 0U, sSlotElems, false,
                         Br, dAlignC0, hasSub1, relQ0, EVENT_ID5,
                         l0cToggle, kBusy0, kBusy1, l0c0Busy, l0c1Busy);
            if (relQ0) qBusy0 = true;
        }

        // Prologue Stage 1 (preLaunch = 2): C1(1) -> sWsGm[1] while l1V0/l1V1 holds V(0)
        if (s1.valid) {
            const uint64_t headOff1 = static_cast<uint64_t>(s1.bh) * headStride;
            const uint32_t kvStart1 = s1.kv * Bc;
            const uint32_t aicBc1 = GetAicCurBc(s1, S, Bc, isCausal, hasMask);
            const uint32_t sub0Bc1 = (aicBc1 < 128U) ? aicBc1 : 128U;
            const bool hasSub1_1 = (aicBc1 > 128U);
            const uint32_t qSlot1 = s1.taskSeq & 1U;
            const bool relQ1 = (s1.kv + 1U == s1.numKvBlocks);

            if (kBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); kBusy0 = false; }
            LoadNd2NzToL1(l1K0, kGm, headOff1 + static_cast<uint64_t>(kvStart1) * D, sub0Bc1, D, D, 128U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            if (hasSub1_1) {
                if (kBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); kBusy1 = false; }
                LoadNd2NzToL1(l1K1, kGm, headOff1 + static_cast<uint64_t>(kvStart1 + 128U) * D, aicBc1 - 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            LocalTensor<T>& qBuf1 = (qSlot1 == 0U) ? l1Q0 : l1Q1;
            RunKvSplitQK(l0c0, l0c1, l0a0, l0a1, l0b0, l0b1, qBuf1, l1K0, l1K1,
                         sWsGm, fpSLeft, 1U, sSlotElems, false,
                         Br, dAlignC0, hasSub1_1, relQ1, qSlot1 == 0U ? EVENT_ID5 : EVENT_ID6,
                         l0cToggle, kBusy0, kBusy1, l0c0Busy, l0c1Busy);
            if (relQ1) {
                if (qSlot1 == 0U) qBusy0 = true; else qBusy1 = true;
            }
        }

        // Main Loop: C2(step) + prefetch Q/K(step+2) + prefetch V(step+1) + C1(step+2)
        uint32_t totalSteps = 0U;
        uint32_t slot = 0U;
        for (uint32_t step = 0U; s0.valid; ++step) {
            totalSteps = step + 1U;
            TaskStep s2{};
            s2.valid = false;
            if (s1.valid) {
                s2 = NextStep(s1, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal);
            }

            const uint32_t curAicBc = GetAicCurBc(s0, S, Bc, isCausal, hasMask);
            const uint32_t curSub0Bc = (curAicBc < 128U) ? curAicBc : 128U;
            const bool curHasSub1 = (curAicBc > 128U);
            const uint32_t actualBc0 = CeilAlignU(curSub0Bc, 16U);
            const uint32_t actualBc1 = curHasSub1 ? CeilAlignU(curAicBc - 128U, 16U) : 0U;

            // 1) Preload V_left(step) into L0B BEFORE P_READY wait!
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            LoadData3DParamsV2Pro ldV0L;
            ldV0L.channelSize = 128U;
            ldV0L.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                              (static_cast<uint64_t>(0U) << 32U) |
                              (static_cast<uint64_t>(actualBc0) << 16U) |
                              128ULL;
            ldV0L.fMatrixCtrl = true;
            LoadData<T>(l0b0, l1V0, ldV0L);

            if (curHasSub1) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                LoadData3DParamsV2Pro ldV1L;
                ldV1L.channelSize = 128U;
                ldV1L.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                  (static_cast<uint64_t>(0U) << 32U) |
                                  (static_cast<uint64_t>(actualBc1) << 16U) |
                                  128ULL;
                ldV1L.fMatrixCtrl = true;
                LoadData<T>(l0b1, l1V1, ldV1L);
            }

            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FlagPReady(slot));
            if (pBusy) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                pBusy = false;
            }
            const uint32_t pLoadCols = curHasSub1 ? (128U + actualBc1) : actualBc0;
            LoadNd2NzToL1(l1P, pWsGm, static_cast<uint64_t>(slot) * pSlotElems, Br, pLoadCols, Bc, Br);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

            // 2) Prefetch Q(step+2) & K(step+2) onto PIPE_MTE2 concurrently with ComputePV(step)!
            bool s2HasSub1 = false;
            uint32_t qSlot2 = 0U;
            if (s2.valid) {
                const uint64_t s2HeadOff = static_cast<uint64_t>(s2.bh) * headStride;
                const uint32_t s2KvStart = s2.kv * Bc;
                const uint32_t s2AicBc = GetAicCurBc(s2, S, Bc, isCausal, hasMask);
                const uint32_t s2Sub0Bc = (s2AicBc < 128U) ? s2AicBc : 128U;
                s2HasSub1 = (s2AicBc > 128U);
                qSlot2 = s2.taskSeq & 1U;

                if (s2.kv == 0U) {
                    if (qSlot2 == 0U) {
                        if (qBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); qBusy0 = false; }
                        LoadNd2NzToL1(l1Q0, qGm, s2HeadOff + static_cast<uint64_t>(s2.qStart) * D, s2.curBr, D, D, Br);
                    } else {
                        if (qBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); qBusy1 = false; }
                        LoadNd2NzToL1(l1Q1, qGm, s2HeadOff + static_cast<uint64_t>(s2.qStart) * D, s2.curBr, D, D, Br);
                    }
                }
                if (kBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); kBusy0 = false; }
                LoadNd2NzToL1(l1K0, kGm, s2HeadOff + static_cast<uint64_t>(s2KvStart) * D, s2Sub0Bc, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                if (s2HasSub1) {
                    if (kBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); kBusy1 = false; }
                    LoadNd2NzToL1(l1K1, kGm, s2HeadOff + static_cast<uint64_t>(s2KvStart + 128U) * D, s2AicBc - 128U, D, D, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
            }

            // 3) Load P into (l0a0, l0a1) ONCE, release l1P immediately, and compute Left O [128, 128] -> l0cO
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            LoadData3DParamsV2Pro ldP0;
            ldP0.channelSize = static_cast<uint16_t>(curHasSub1 ? 128U : actualBc0);
            ldP0.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                             (static_cast<uint64_t>(0U) << 32U) |
                             (static_cast<uint64_t>(Br) << 16U) |
                             static_cast<uint64_t>(actualBc0);
            ldP0.fMatrixCtrl = false;
            LoadData<T>(l0a0, l1P, ldP0);

            if (curHasSub1) {
                LoadData3DParamsV2Pro ldP1;
                ldP1.channelSize = static_cast<uint16_t>(actualBc1);
                ldP1.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                 (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(Br) << 16U) |
                                 static_cast<uint64_t>(actualBc1);
                ldP1.fMatrixCtrl = false;
                LoadData<T>(l0a1, l1PRight, ldP1);
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            pBusy = true;

            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            {
                LocalTensor<float>& curL0cL = (l0cToggle == 0U) ? l0c0 : l0c1;
                const TEventID fixEvL = (l0cToggle == 0U) ? EVENT_ID0 : EVENT_ID1;
                bool& curBusyL = (l0cToggle == 0U) ? l0c0Busy : l0c1Busy;
                if (curBusyL) {
                    WaitFlag<HardEvent::FIX_M>(fixEvL);
                    curBusyL = false;
                }

                MmadParams mp0L{};
                mp0L.m = static_cast<uint16_t>(Br);
                mp0L.n = 128U;
                mp0L.k = static_cast<uint16_t>(actualBc0);
                mp0L.cmatrixInitVal = true;
                Mmad(curL0cL, l0a0, l0b0, mp0L);
                if (curHasSub1) {
                    MmadParams mp1L{};
                    mp1L.m = static_cast<uint16_t>(Br);
                    mp1L.n = 128U;
                    mp1L.k = static_cast<uint16_t>(actualBc1);
                    mp1L.cmatrixInitVal = false;
                    Mmad(curL0cL, l0a1, l0b1, mp1L);
                }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2);

                SetFlag<HardEvent::M_FIX>(fixEvL);
                WaitFlag<HardEvent::M_FIX>(fixEvL);
                Fixpipe<float, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems], curL0cL, fpO0);
                SetFlag<HardEvent::FIX_M>(fixEvL);
                curBusyL = true;
                l0cToggle ^= 1U;
            }

            // 4) Load V_right(step) into L0B concurrently with Fixpipe(fpO0), release l1V, and prefetch V(step+1)!
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            LoadData3DParamsV2Pro ldV0R;
            ldV0R.channelSize = static_cast<uint16_t>(dStep1);
            ldV0R.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                              (static_cast<uint64_t>(0U) << 32U) |
                              (static_cast<uint64_t>(actualBc0) << 16U) |
                              static_cast<uint64_t>(dStep1);
            ldV0R.fMatrixCtrl = true;
            LoadData<T>(l0b0, l1V0[128U * 128U], ldV0R);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            vBusy0 = true;

            if (curHasSub1) {
                LoadData3DParamsV2Pro ldV1R;
                ldV1R.channelSize = static_cast<uint16_t>(dStep1);
                ldV1R.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                  (static_cast<uint64_t>(0U) << 32U) |
                                  (static_cast<uint64_t>(actualBc1) << 16U) |
                                  static_cast<uint64_t>(dStep1);
                ldV1R.fMatrixCtrl = true;
                LoadData<T>(l0b1, l1V1[128U * 128U], ldV1R);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                vBusy1 = true;
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

            if (s1.valid) {
                const uint64_t s1HeadOff = static_cast<uint64_t>(s1.bh) * headStride;
                const uint32_t s1KvStart = s1.kv * Bc;
                const uint32_t s1AicBc = GetAicCurBc(s1, S, Bc, isCausal, hasMask);
                const uint32_t s1Sub0Bc = (s1AicBc < 128U) ? s1AicBc : 128U;
                const bool s1HasSub1 = (s1AicBc > 128U);

                if (vBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); vBusy0 = false; }
                LoadVChunkToL1(l1V0, vGm, s1HeadOff, s1KvStart, s1Sub0Bc, 128U, 0U, D, D);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                if (s1HasSub1) {
                    if (vBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); vBusy1 = false; }
                    LoadVChunkToL1(l1V1, vGm, s1HeadOff, s1KvStart + 128U, s1AicBc - 128U, 128U, 0U, D, D);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
            }

            // 5) Compute Right O [128, dStep1] into opposite L0C half concurrently with Fixpipe(fpO0)!
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            {
                LocalTensor<float>& curL0cR = (l0cToggle == 0U) ? l0c0 : l0c1;
                const TEventID fixEvR = (l0cToggle == 0U) ? EVENT_ID0 : EVENT_ID1;
                bool& curBusyR = (l0cToggle == 0U) ? l0c0Busy : l0c1Busy;
                if (curBusyR) {
                    WaitFlag<HardEvent::FIX_M>(fixEvR);
                    curBusyR = false;
                }
                MmadParams mp0R{};
                mp0R.m = static_cast<uint16_t>(Br);
                mp0R.n = static_cast<uint16_t>(dStep1);
                mp0R.k = static_cast<uint16_t>(actualBc0);
                mp0R.cmatrixInitVal = true;
                Mmad(curL0cR, l0a0, l0b0, mp0R);
                if (curHasSub1) {
                    if (Br * dStep1 < 2560U) {
                        PipeBarrier<PIPE_M>();
                    }
                    MmadParams mp1R{};
                    mp1R.m = static_cast<uint16_t>(Br);
                    mp1R.n = static_cast<uint16_t>(dStep1);
                    mp1R.k = static_cast<uint16_t>(actualBc1);
                    mp1R.cmatrixInitVal = false;
                    Mmad(curL0cR, l0a1, l0b1, mp1R);
                }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);

                SetFlag<HardEvent::M_FIX>(fixEvR);
                WaitFlag<HardEvent::M_FIX>(fixEvR);
                Fixpipe<float, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems + 128U], curL0cR, fpO1);
                SetFlag<HardEvent::FIX_M>(fixEvR);
                curBusyR = true;
                l0cToggle ^= 1U;
            }
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FlagOReady(slot));

            // 6) C1(step + 2) -> opposite L0C half overlapped with Fixpipe(fpO1) & V(step+1) DMA!
            if (s2.valid) {
                const uint32_t slot2 = (slot == 0U) ? 2U : (slot - 1U);
                const bool relQ2 = (s2.kv + 1U == s2.numKvBlocks);
                LocalTensor<T>& qBuf2 = (qSlot2 == 0U) ? l1Q0 : l1Q1;
                RunKvSplitQK(l0c0, l0c1, l0a0, l0a1, l0b0, l0b1, qBuf2, l1K0, l1K1,
                             sWsGm, fpSLeft, slot2, sSlotElems, step >= 1U,
                             Br, dAlignC0, s2HasSub1, relQ2, qSlot2 == 0U ? EVENT_ID5 : EVENT_ID6,
                             l0cToggle, kBusy0, kBusy1, l0c0Busy, l0c1Busy);
                if (relQ2) {
                    if (qSlot2 == 0U) qBusy0 = true; else qBusy1 = true;
                }
            }

            s0 = s1;
            s1 = s2;
            slot = (slot == 2U) ? 0U : (slot + 1U);
        }

        if (totalSteps >= 1U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(0U));
        if (totalSteps >= 2U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(1U));
        if (totalSteps >= 3U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(FlagSlotFree(2U));
        if (l0c0Busy) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (l0c1Busy) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        if (kBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (kBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (vBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (vBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        if (pBusy)    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        if (qBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        if (qBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
    }

    // ========================================================================
    // AIV Vector Primitives & 3-Slot + 48-Bank Staggered Streaming Engine
    // ========================================================================
    static __aicore__ __attribute__((always_inline)) inline void Muls64(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, float val, uint32_t elems) {
        if (elems <= 8192U) {
            Muls<float, false>(dst, src, val, 64U, static_cast<uint8_t>(elems >> 6U), {1, 1, 8, 8});
        } else {
            Muls<float, false>(dst, src, val, 64U, 128U, {1, 1, 8, 8});
            Muls<float, false>(dst[8192], src[8192], val, 64U, static_cast<uint8_t>((elems - 8192U) >> 6U), {1, 1, 8, 8});
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void Maxs64(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, float val, uint32_t elems) {
        if (elems <= 8192U) {
            Maxs<float, false>(dst, src, val, 64U, static_cast<uint8_t>(elems >> 6U), {1, 1, 8, 8});
        } else {
            Maxs<float, false>(dst, src, val, 64U, 128U, {1, 1, 8, 8});
            Maxs<float, false>(dst[8192], src[8192], val, 64U, static_cast<uint8_t>((elems - 8192U) >> 6U), {1, 1, 8, 8});
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void Add64(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1, uint32_t elems) {
        if (elems <= 8192U) {
            Add<float, false>(dst, src0, src1, 64U, static_cast<uint8_t>(elems >> 6U), {1, 1, 1, 8, 8, 8});
        } else {
            Add<float, false>(dst, src0, src1, 64U, 128U, {1, 1, 1, 8, 8, 8});
            Add<float, false>(dst[8192], src0[8192], src1[8192], 64U, static_cast<uint8_t>((elems - 8192U) >> 6U), {1, 1, 1, 8, 8, 8});
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void Exp64(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t elems) {
        if (elems <= 8192U) {
            Exp<float, false>(dst, src, 64U, static_cast<uint8_t>(elems >> 6U), {1, 1, 8, 8});
        } else {
            Exp<float, false>(dst, src, 64U, 128U, {1, 1, 8, 8});
            Exp<float, false>(dst[8192], src[8192], 64U, static_cast<uint8_t>((elems - 8192U) >> 6U), {1, 1, 8, 8});
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void CastF32ToF16_64(
        const LocalTensor<half>& dst, const LocalTensor<float>& src, uint32_t elems) {
        if (elems <= 8192U) {
            Cast<half, float, false>(dst, src, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(elems >> 6U), {1, 1, 4, 8});
        } else {
            Cast<half, float, false>(dst, src, RoundMode::CAST_NONE, 64U, 128U, {1, 1, 4, 8});
            Cast<half, float, false>(dst[8192], src[8192], RoundMode::CAST_NONE, 64U, static_cast<uint8_t>((elems - 8192U) >> 6U), {1, 1, 4, 8});
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void CastF16ToF32_64(
        const LocalTensor<float>& dst, const LocalTensor<half>& src, uint32_t elems) {
        if (elems <= 8192U) {
            Cast<float, half, false>(dst, src, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(elems >> 6U), {1, 1, 8, 4});
        } else {
            Cast<float, half, false>(dst, src, RoundMode::CAST_NONE, 64U, 128U, {1, 1, 8, 4});
            Cast<float, half, false>(dst[8192], src[8192], RoundMode::CAST_NONE, 64U, static_cast<uint8_t>((elems - 8192U) >> 6U), {1, 1, 8, 4});
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void MulColsByBrcb(
        const LocalTensor<float>& oAcc, const LocalTensor<float>& brcbUb,
        uint32_t BrV, uint32_t dAlign16, uint8_t dBlk, bool dAligned64) {
        const BinaryRepeatParams scP{1, 1, 0, dBlk, dBlk, 1};
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        const uint32_t full64 = dAlign16 & ~63U;
        for (uint32_t dOff = 0U; dOff < full64; dOff += 64U) {
            Mul<float, false>(oAcc[dOff], oAcc[dOff], brcbUb, 64U, static_cast<uint8_t>(BrV), scP);
        }
        if (!dAligned64) {
            const uint32_t rem = dAlign16 - full64;
            SetVectorMask<float>(0ULL, (1ULL << rem) - 1ULL);
            Mul<float, false>(oAcc[full64], oAcc[full64], brcbUb, 64U, static_cast<uint8_t>(BrV), scP);
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunV2StageUnified(
        uint32_t kvIdx, uint32_t slot,
        uint32_t BrV, uint32_t dAlign16, uint8_t dBlk,
        uint32_t oHalfElems, uint32_t oSlotElems, uint32_t v2OIncCap, bool reuseSUbForOInc, bool dAligned64,
        LocalTensor<float>& oAcc, LocalTensor<float>& v2OIncBuf,
        LocalTensor<float>& expScale0, LocalTensor<float>& expScale1, LocalTensor<float>& expScale2,
        LocalTensor<float>& brcbUb, GlobalTensor<float>& oWsGm,
        bool& sUbVBusy, bool& sUbMte3Busy, bool& oIncMte3Busy, bool& oAccVBusy, bool& oAccMte3Busy) {
        const uint32_t oBase = slot * oSlotElems;
        if (kvIdx == 0U) {
            if (oAccVBusy) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                oAccVBusy = false;
            }
            if constexpr (!std::is_same_v<T, half>) {
                if (oAccMte3Busy) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                    oAccMte3Busy = false;
                }
            }
            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FlagOReady(slot));
            DataCopy(oAcc, oWsGm[oBase], oHalfElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            CrossCoreSetFlag<CC_MODE, PIPE_V>(FlagSlotFree(slot));
        } else {
            if (reuseSUbForOInc) {
                if (sUbVBusy) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = false;
                }
                if (sUbMte3Busy) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    sUbMte3Busy = false;
                }
                if (oIncMte3Busy) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                    oIncMte3Busy = false;
                }
            } else {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                if constexpr (std::is_same_v<T, half>) {
                    if (oIncMte3Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                        oIncMte3Busy = false;
                    }
                }
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FlagOReady(slot));
            const uint32_t firstElems = (oHalfElems <= v2OIncCap) ? oHalfElems : v2OIncCap;
            DataCopy(v2OIncBuf, oWsGm[oBase], firstElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            LocalTensor<float>& sc = (slot == 0U) ? expScale0 : ((slot == 1U) ? expScale1 : expScale2);
            Brcb(brcbUb, sc, static_cast<uint8_t>(BrV / 8U), {1, 8});
            PipeBarrier<PIPE_V>();
            MulColsByBrcb(oAcc, brcbUb, BrV, dAlign16, dBlk, dAligned64);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (oHalfElems <= v2OIncCap) {
                CrossCoreSetFlag<CC_MODE, PIPE_V>(FlagSlotFree(slot));
                PipeBarrier<PIPE_V>();
                Add64(oAcc, oAcc, v2OIncBuf, oHalfElems);
                if (reuseSUbForOInc) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                }
            } else {
                PipeBarrier<PIPE_V>();
                Add<float, false>(oAcc, oAcc, v2OIncBuf, 64U, 128U, {1, 1, 1, 8, 8, 8});
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                const uint32_t rem = oHalfElems - 8192U;
                DataCopy(v2OIncBuf, oWsGm[oBase + 8192U], rem);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                CrossCoreSetFlag<CC_MODE, PIPE_V>(FlagSlotFree(slot));
                PipeBarrier<PIPE_V>();
                Add<float, false>(oAcc[8192], oAcc[8192], v2OIncBuf, 64U, static_cast<uint8_t>(rem >> 6U), {1, 1, 1, 8, 8, 8});
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void FinalNormAndCopyOut(
        const TaskStep& st, bool isFinalEpilogue,
        uint32_t subId, uint32_t S, uint32_t D, uint32_t BrV, uint32_t dAlign16,
        uint8_t dBlk, bool dAligned64, bool usePHalfOut, uint64_t headStride,
        uint32_t outRowBytes, uint16_t outSrcGapBlk, bool outAligned32,
        LocalTensor<float>& oAcc, LocalTensor<float>& oOutScratch, LocalTensor<half>& pHalfUb,
        LocalTensor<float>& rowSum, LocalTensor<float>& onesUb, LocalTensor<float>& brcbUb,
        GlobalTensor<T>& oGm,
        bool& oIncMte3Busy, bool& oIncMte3VBusy, bool& pHalfMte3VBusy, bool& oAccVBusy, bool& oAccMte3Busy) {
        const uint32_t myQStart = st.qStart + subId * BrV;
        const uint32_t myValidRows = (myQStart < S) ? ((S - myQStart < BrV) ? (S - myQStart) : BrV) : 0U;
        if (myValidRows == 0U) {
            if (!isFinalEpilogue) {
                if (oAccVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                oAccVBusy = true;
            }
            return;
        }
        PipeBarrier<PIPE_V>();
        Maxs<float, false>(rowSum, rowSum, 1.0e-30f, 64U, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Brcb(brcbUb, rowSum, static_cast<uint8_t>(BrV / 8U), {1, 8});
        PipeBarrier<PIPE_V>();
        MulColsByBrcb(oAcc, brcbUb, BrV, dAlign16, dBlk, dAligned64);
        PipeBarrier<PIPE_V>();

        const uint64_t outOff = static_cast<uint64_t>(st.bh) * headStride + static_cast<uint64_t>(myQStart) * D;
        if constexpr (std::is_same_v<T, half>) {
            if (usePHalfOut) {
                if (pHalfMte3VBusy) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    pHalfMte3VBusy = false;
                }
                CastF32ToF16_64(pHalfUb, oAcc, CeilAlignU(myValidRows * dAlign16, 64U));
                if (!isFinalEpilogue) {
                    if (oAccVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    oAccVBusy = true;
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                if (outAligned32) {
                    DataCopy(oGm[outOff], pHalfUb, myValidRows * D);
                } else {
                    DataCopyExtParams cpOut{static_cast<uint16_t>(myValidRows), outRowBytes, outSrcGapBlk, 0U, 0U};
                    DataCopyPad(oGm[outOff], pHalfUb, cpOut);
                }
                if (!isFinalEpilogue) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    pHalfMte3VBusy = true;
                }
            } else {
                if (oIncMte3VBusy) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    oIncMte3VBusy = false;
                }
                LocalTensor<half> oOutH = oOutScratch.template ReinterpretCast<half>();
                CastF32ToF16_64(oOutH, oAcc, CeilAlignU(myValidRows * dAlign16, 64U));
                if (!isFinalEpilogue) {
                    if (oAccVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    oAccVBusy = true;
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                if (outAligned32) {
                    DataCopy(oGm[outOff], oOutH, myValidRows * D);
                } else {
                    DataCopyExtParams cpOut{static_cast<uint16_t>(myValidRows), outRowBytes, outSrcGapBlk, 0U, 0U};
                    DataCopyPad(oGm[outOff], oOutH, cpOut);
                }
                if (!isFinalEpilogue) {
                    if (oIncMte3Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                    oIncMte3Busy = true;
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    oIncMte3VBusy = true;
                }
            }
        } else {
            if (!isFinalEpilogue) {
                if (oAccVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                oAccVBusy = true;
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            if (outAligned32) {
                DataCopy(oGm[outOff], oAcc, myValidRows * D);
            } else {
                DataCopyExtParams cpOut{static_cast<uint16_t>(myValidRows), outRowBytes, outSrcGapBlk, 0U, 0U};
                DataCopyPad(oGm[outOff], oAcc, cpOut);
            }
            if (!isFinalEpilogue) {
                if (oAccMte3Busy) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                oAccMte3Busy = true;
            }
        }
    }

    // ------------------------------------------------------------------------
    // AIV Sub-Engine (noinline, 4 args, 0 stack):
    // 3-Slot Ring + 48-Bank 256B Staggered UB + Async Mask Prefetch + Non-Blocking FinalNorm
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((noinline)) void RunAiv(
        GM_ADDR maskAddr, GM_ADDR outAddr, GM_ADDR wsAddr,
        const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t subId = static_cast<uint32_t>(get_subblockid());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t Bc = td->Bc;
        const uint32_t BrV = Br >> 1U;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t totalTasks = td->totalTasks;
        const uint32_t isCausal = td->isCausal;
        const uint32_t hasMask = td->hasMask;
        const float scale = td->scale;
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const uint64_t maskBatchStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(S);
        const bool l2GroupCausal = ShouldGroupCausalHeads(isCausal, numQBlocks, numHeads, usedCores, S, D);

        TaskStep cur{};
        cur.taskSeq = 0U;
        if (!LoadTaskForRound(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal, cur)) {
            return;
        }

        GlobalTensor<T> mGm, oGm;
        if (hasMask != 0U) {
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(maskAddr));
        }
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t pSlotBytes = td->pSlotBytes;
        const uint32_t oSlotBytes = td->oSlotBytes;
        const uint32_t sSlotElems = sSlotBytes >> 2U;
        const uint32_t pSlotElems = pSlotBytes / ELEM_BYTES;
        const uint32_t oSlotElems = oSlotBytes >> 2U;
        GM_ADDR sWsBase = wsAddr + wsBase;
        GM_ADDR pWsBase = sWsBase + static_cast<uint64_t>(WS_SLOTS) * sSlotBytes;
        GM_ADDR oWsBase = pWsBase + static_cast<uint64_t>(WS_SLOTS) * pSlotBytes;

        const uint32_t sHalfElems = BrV * Bc;
        const uint32_t oHalfElems = BrV * dAlign16;
        GlobalTensor<float> sWsGm, oWsGm;
        GlobalTensor<T> pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sWsBase) + subId * sHalfElems);
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pWsBase) + subId * sHalfElems);
        oWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(oWsBase) + subId * oHalfElems);

        // 48-Bank 256B Phase-Alternating UB Layout (strictly <= 187,136 B < 187,424 B across ALL configs!):
        const uint32_t tmp64Elems = BrV * 64U;
        const bool reuseSUbForOInc = std::is_same_v<T, half> && (oHalfElems > 8192U) && (sHalfElems >= oHalfElems);
        uint32_t oIncElems = tmp64Elems;
        if (!reuseSUbForOInc) {
            const uint32_t oIncTarget = (!std::is_same_v<T, half> && hasMask != 0U && oHalfElems > 8192U)
                                      ? 8192U
                                      : oHalfElems;
            if (oIncTarget > oIncElems) {
                oIncElems = oIncTarget;
            }
        }

        uint32_t ubOff = 0U;
        LocalTensor<float> oAcc = AllocUbPhase<float>(ubOff, oHalfElems, 0U);
        LocalTensor<float> sUb;
        LocalTensor<float> oInc;
        LocalTensor<half> pHalfUb;
        LocalTensor<float> maskF32;
        if (reuseSUbForOInc) {
            sUb     = AllocUbPhase<float>(ubOff, sHalfElems, 1U); // Phase 1 (disjoint from Phase-0 oAcc!)
            oInc    = AllocUbPhase<float>(ubOff, oIncElems,  0U); // Phase 0 (disjoint from Phase-1 sUb!)
            pHalfUb = AllocUbPhase<half>(ubOff, sHalfElems,  1U); // Phase 1 (disjoint from Phase-0 tmp64!)
        } else {
            oInc = AllocUbPhase<float>(ubOff, oIncElems, 1U);     // Phase 1 (disjoint from Phase-0 oAcc & sUb!)
            sUb  = AllocUbPhase<float>(ubOff, sHalfElems, 0U);    // Phase 0
            if constexpr (std::is_same_v<T, half>) {
                pHalfUb = AllocUbPhase<half>(ubOff, sHalfElems, 0U);
            }
            if constexpr (!std::is_same_v<T, half>) {
                if (hasMask != 0U) {
                    maskF32 = AllocUbPhase<float>(ubOff, sHalfElems, 1U);
                }
            }
        }
        LocalTensor<float> tmp64 = oInc;

        LocalTensor<float> brcbUb       = AllocUbPhase<float>(ubOff, 512U, 1U);
        LocalTensor<float> rowMax       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> blkMax       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> rowSum0      = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> newMax       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> rowSum1      = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> blkSum       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> negMaskUb    = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> expScale0    = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> negPadUb     = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> expScale1    = AllocUb256<float>(ubOff, 64U);
        LocalTensor<uint8_t> diagMaskUb = AllocUb256<uint8_t>(ubOff, 512U);
        LocalTensor<uint8_t> tailMaskUb = AllocUb256<uint8_t>(ubOff, 512U);
        LocalTensor<float> expScale2    = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> onesUb       = AllocUb256<float>(ubOff, 64U);

        LocalTensor<float>& v2OIncBuf = reuseSUbForOInc ? sUb : oInc;
        const uint32_t v2OIncCap = reuseSUbForOInc ? sHalfElems : oIncElems;

        SetMaskNorm();
        const uint32_t tailRem = S % Bc;
        if (isCausal != 0U) {
            LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
            for (uint32_t r = 0U; r < 63U; ++r) {
                dU64.SetValue(r, ~((1ULL << (r + 1U)) - 1ULL));
            }
            dU64.SetValue(63U, 0ULL);
        }
        if (tailRem != 0U) {
            const uint32_t remIn64 = tailRem & 63U;
            if (remIn64 != 0U) {
                LocalTensor<uint64_t> tU64 = tailMaskUb.ReinterpretCast<uint64_t>();
                const uint64_t tMask = ~((1ULL << remIn64) - 1ULL);
                for (uint32_t r = 0U; r < BrV; ++r) {
                    tU64.SetValue(r, tMask);
                }
            }
        }
        if (isCausal != 0U || tailRem != 0U) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        Duplicate(onesUb, 1.0f, 64U);
        if (isCausal != 0U) Duplicate(negMaskUb, NEG_MASK_VAL, 64U);
        if (tailRem != 0U)  Duplicate(negPadUb, NEG_PAD_VAL, 64U);
        if (hasMask != 0U) {
            if constexpr (std::is_same_v<T, half>) {
                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                Duplicate<half, false>(pHalfUb, static_cast<half>(0.0f), 128U, static_cast<uint8_t>(sHalfElems >> 7U), 1U, 8U);
            } else {
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                if (sHalfElems <= 8192U) {
                    Duplicate<float, false>(maskF32, 0.0f, 64U, static_cast<uint8_t>(sHalfElems >> 6U), 1U, 8U);
                } else {
                    Duplicate<float, false>(maskF32, 0.0f, 64U, 128U, 1U, 8U);
                    Duplicate<float, false>(maskF32[8192], 0.0f, 64U, static_cast<uint8_t>((sHalfElems - 8192U) >> 6U), 1U, 8U);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        const uint8_t bcBlk = static_cast<uint8_t>(Bc / 8U);
        const uint8_t dBlk = static_cast<uint8_t>(dAlign16 / 8U);
        const bool dAligned64 = ((dAlign16 & 63U) == 0U);
        const uint32_t outRowBytes = D * ELEM_BYTES;
        const uint32_t outPadBytes = dAlign16 * ELEM_BYTES;
        const uint16_t outSrcGapBlk = static_cast<uint16_t>((outPadBytes - CeilAlignU(outRowBytes, 32U)) / 32U);
        const bool outAligned32 = ((outRowBytes & 31U) == 0U) && (D == dAlign16);

        bool sUbVBusy = false;
        bool sUbMte3Busy = false;
        bool oIncMte3Busy = false;
        bool oIncMte3VBusy = false;
        bool pHalfMte3VBusy = false;
        bool pHalfMte3M2Busy = false;
        bool pHalfVM2Busy = false;
        bool maskVM2Busy = false;
        bool oAccVBusy = false;
        bool oAccMte3Busy = false;

        TaskStep prev{};
        uint32_t totalSteps = 0U;
        uint32_t slot = 0U;
        uint32_t prevSlot = 0U;

        for (uint32_t step = 0U; cur.valid; ++step) {
            totalSteps = step + 1U;
            TaskStep nxt = NextStep(cur, coreIdx, usedCores, totalTasks, numQBlocks, numHeads, S, Br, Bc, isCausal, l2GroupCausal);

            const uint32_t b = cur.bh / N;
            const uint32_t kvStart = cur.kv * Bc;
            const uint32_t curBc = (S - kvStart < Bc) ? (S - kvStart) : Bc;
            const uint32_t aicCurBc = GetAicCurBc(cur, S, Bc, isCausal, hasMask);
            const bool onlyLeft128 = std::is_same_v<T, half> && (Bc == 256U) && (hasMask == 0U) && (aicCurBc <= 128U);
            const uint32_t activeBc = onlyLeft128 ? 128U : Bc;
            const uint32_t effCurBc = (curBc < activeBc) ? curBc : activeBc;
            const uint32_t myQStart = cur.qStart + subId * BrV;
            const uint32_t myValidRows = (myQStart < S) ? ((S - myQStart < BrV) ? (S - myQStart) : BrV) : 0U;

            // --- V1(step): Async Prefetch attn_mask BEFORE CrossCoreWaitFlag(FlagSReady)! ---
            bool maskLoaded = false;
            if (hasMask != 0U && myValidRows > 0U) {
                const uint32_t mBytes = curBc * ELEM_BYTES;
                const uint32_t mSrcStrideBytes = (S - curBc) * ELEM_BYTES;
                const uint32_t mPadBytes = Bc * ELEM_BYTES;
                const uint16_t mDstGapBlk = static_cast<uint16_t>((mPadBytes - CeilAlignU(mBytes, 32U)) / 32U);
                const uint8_t mRightPad = static_cast<uint8_t>((CeilAlignU(mBytes, 32U) - mBytes) / ELEM_BYTES);
                DataCopyExtParams cpM{static_cast<uint16_t>(myValidRows), mBytes, mSrcStrideBytes, mDstGapBlk, 0U};
                DataCopyPadExtParams<T> padM{true, 0U, mRightPad, static_cast<T>(0.0f)};
                const uint64_t mOff = static_cast<uint64_t>(b) * maskBatchStride +
                                      static_cast<uint64_t>(myQStart) * S + kvStart;
                if constexpr (std::is_same_v<T, half>) {
                    if (pHalfMte3M2Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                        pHalfMte3M2Busy = false;
                    }
                    if (pHalfVM2Busy) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = false;
                    }
                    DataCopyPad(pHalfUb, mGm[mOff], cpM, padM);
                } else {
                    if (maskVM2Busy) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        maskVM2Busy = false;
                    }
                    DataCopyPad(maskF32, mGm[mOff], cpM, padM);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                maskLoaded = true;
            }

            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FlagSReady(slot));
            if (sUbVBusy) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                sUbVBusy = false;
            }
            if (sUbMte3Busy) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                sUbMte3Busy = false;
            }
            if (reuseSUbForOInc && oIncMte3Busy) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                oIncMte3Busy = false;
            }
            DataCopy(sUb, sWsGm[slot * sSlotElems], sHalfElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if constexpr (std::is_same_v<T, half>) {
                if (oIncMte3VBusy) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    oIncMte3VBusy = false;
                }
            }

            Muls64(sUb, sUb, scale, sHalfElems);
            PipeBarrier<PIPE_V>();

            // Optional additive attn_mask (zero-scalar full-mask Cast + Add64 + Maxs64!)
            if (maskLoaded) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                const uint32_t maskElems64 = CeilAlignU(myValidRows * Bc, 64U);
                if constexpr (std::is_same_v<T, half>) {
                    for (uint32_t off = 0U; off < maskElems64; off += oIncElems) {
                        const uint32_t cnt = (maskElems64 - off < oIncElems) ? (maskElems64 - off) : oIncElems;
                        CastF16ToF32_64(oInc, pHalfUb[off], cnt);
                        PipeBarrier<PIPE_V>();
                        Add64(sUb[off], sUb[off], oInc, cnt);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    Add64(sUb, sUb, maskF32, maskElems64);
                    if (maskVM2Busy) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    maskVM2Busy = true;
                    PipeBarrier<PIPE_V>();
                }
                Maxs64(sUb, sUb, NEG_MASK_VAL, maskElems64);
                PipeBarrier<PIPE_V>();
            }

            // 0-loop 1-instruction Causal Masking (only fires on diagonal KV block!)
            bool maskDirty = false;
            if (isCausal != 0U && (kvStart + effCurBc - 1U > myQStart)) {
                const uint32_t stripW = (Bc < 64U) ? Bc : 64U;
                for (uint32_t cOff = 0U; cOff < activeBc; cOff += stripW) {
                    const uint32_t colStart = kvStart + cOff;
                    if (colStart + stripW - 1U <= myQStart) {
                        continue;
                    } else if (colStart >= myQStart + BrV) {
                        Duplicate(sUb[cOff], NEG_MASK_VAL, stripW, static_cast<uint8_t>(BrV), 1U, bcBlk);
                    } else {
                        const uint32_t rowBias = myQStart - colStart;
                        Select(sUb[cOff], diagMaskUb[rowBias * 8U], negMaskUb, sUb[cOff],
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, stripW, static_cast<uint8_t>(BrV),
                               {1, 1, 1, bcBlk, 0, bcBlk});
                    }
                }
                PipeBarrier<PIPE_V>();
                maskDirty = true;
            }

            // 0-loop 1-instruction Tail Padding Mask [curBc, activeBc) -> NEG_PAD_VAL (< NEG_MASK_VAL)
            if (curBc < activeBc) {
                const uint32_t stripW = (Bc < 64U) ? Bc : 64U;
                const uint32_t fullStrips = curBc / stripW;
                const uint32_t remCols = curBc - fullStrips * stripW;
                if (remCols != 0U) {
                    Select(sUb[fullStrips * stripW], tailMaskUb, negPadUb, sUb[fullStrips * stripW],
                           SELMODE::VSEL_TENSOR_TENSOR_MODE, stripW, static_cast<uint8_t>(BrV),
                           {1, 1, 1, bcBlk, 0, bcBlk});
                }
                const uint32_t zeroStart = (fullStrips + (remCols != 0U ? 1U : 0U)) * stripW;
                for (uint32_t cOff = zeroStart; cOff < activeBc; cOff += stripW) {
                    Duplicate(sUb[cOff], NEG_PAD_VAL, stripW, static_cast<uint8_t>(BrV), 1U, bcBlk);
                }
                PipeBarrier<PIPE_V>();
                maskDirty = true;
            }
            if (maskDirty) {
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            }

            // Row-wise Block Max
            if constexpr (std::is_same_v<T, half>) {
                if (Bc == 256U && !onlyLeft128) {
                    if (pHalfMte3VBusy) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        pHalfMte3VBusy = false;
                    }
                    LocalTensor<float> tmp64B = pHalfUb.template ReinterpretCast<float>();
                    Max<float, false>(tmp64,  sUb,      sUb[64],  64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, bcBlk, bcBlk});
                    Max<float, false>(tmp64B, sUb[128], sUb[192], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, bcBlk, bcBlk});
                    PipeBarrier<PIPE_V>();
                    Max<float, false>(tmp64, tmp64, tmp64B, 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax<float, false>(blkMax, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                } else if (Bc == 128U || onlyLeft128) {
                    Max<float, false>(tmp64, sUb, sUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, bcBlk, bcBlk});
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax<float, false>(blkMax, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                } else if (Bc == 64U) {
                    WholeReduceMax<float, false>(blkMax, sUb, 64, static_cast<int32_t>(BrV), 1, 1, bcBlk, ReduceOrder::ORDER_ONLY_VALUE);
                } else {
                    WholeReduceMax(blkMax, sUb, Bc, static_cast<int32_t>(BrV), 1, 1, bcBlk, ReduceOrder::ORDER_ONLY_VALUE);
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
            } else {
                if (Bc == 128U) {
                    Max<float, false>(tmp64, sUb, sUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, bcBlk, bcBlk});
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax<float, false>(blkMax, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                } else if (Bc == 64U) {
                    WholeReduceMax<float, false>(blkMax, sUb, 64, static_cast<int32_t>(BrV), 1, 1, bcBlk, ReduceOrder::ORDER_ONLY_VALUE);
                } else {
                    WholeReduceMax(blkMax, sUb, Bc, static_cast<int32_t>(BrV), 1, 1, bcBlk, ReduceOrder::ORDER_ONLY_VALUE);
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
            }
            PipeBarrier<PIPE_V>();

            // Online Softmax max update + fused Brcb(brcbUb, newMax) + barrier-free overlap with Sub(sUb)!
            LocalTensor<float>& curExpScale = (slot == 0U) ? expScale0 : ((slot == 1U) ? expScale1 : expScale2);
            if (cur.kv == 0U) {
                Brcb(brcbUb, blkMax, static_cast<uint8_t>(BrV / 8U), {1, 8});
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Adds<float, false>(rowMax, blkMax, 0.0f, 64U, 1U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
            } else {
                Max<float, false>(newMax, rowMax, blkMax, 64U, 1U, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Sub<float, false>(curExpScale, rowMax, newMax, 64U, 1U, {1, 1, 1, 8, 8, 8});
                Brcb(brcbUb, newMax, static_cast<uint8_t>(BrV / 8U), {1, 8});
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                PipeBarrier<PIPE_V>();
                Exp<float, false>(curExpScale, curExpScale, 64U, 1U, {1, 1, 8, 8});
                Adds<float, false>(rowMax, newMax, 0.0f, 64U, 1U, {1, 1, 8, 8});
            }

            // Subtract rowMax
            if (Bc == 256U && !onlyLeft128) {
                const BinaryRepeatParams subP{1, 1, 0, bcBlk, bcBlk, 1};
                Sub<float, false>(sUb,      sUb,      brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
                Sub<float, false>(sUb[64],  sUb[64],  brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
                Sub<float, false>(sUb[128], sUb[128], brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
                Sub<float, false>(sUb[192], sUb[192], brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
            } else if (Bc == 128U || onlyLeft128) {
                const BinaryRepeatParams subP{1, 1, 0, bcBlk, bcBlk, 1};
                Sub<float, false>(sUb, sUb, brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
                Sub<float, false>(sUb[64], sUb[64], brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
            } else if (Bc == 64U) {
                Sub<float, false>(sUb, sUb, brcbUb, 64U, static_cast<uint8_t>(BrV), {1, 1, 0, bcBlk, bcBlk, 1});
            } else {
                Sub(sUb, sUb, brcbUb, Bc, static_cast<uint8_t>(BrV), {1, 1, 0, bcBlk, bcBlk, 1});
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            }
            PipeBarrier<PIPE_V>();

            LocalTensor<float>& curRowSum = ((cur.taskSeq & 1U) == 0U) ? rowSum0 : rowSum1;
            if constexpr (std::is_same_v<T, half>) {
                Maxs64(sUb, sUb, -20.0f, sHalfElems);
                PipeBarrier<PIPE_V>();
                if (pHalfMte3VBusy) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    pHalfMte3VBusy = false;
                }
                CastF32ToF16_64(pHalfUb, sUb, sHalfElems);
                PipeBarrier<PIPE_V>();
                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                Exp<half, false>(pHalfUb, pHalfUb, 128U, static_cast<uint8_t>(sHalfElems >> 7U), {1, 1, 8, 8});

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(pWsGm[slot * pSlotElems], pHalfUb, sHalfElems);
                PipeBarrier<PIPE_MTE3>();
                CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FlagPReady(slot));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                pHalfMte3VBusy = true;
                if (hasMask != 0U) {
                    if (pHalfMte3M2Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    pHalfMte3M2Busy = true;
                }

                // Compute full-precision FP32 rowSum in parallel with MTE3 & AIC ComputePV!
                if (Bc == 256U && !onlyLeft128) {
                    LocalTensor<half> sum128H = sUb.template ReinterpretCast<half>();
                    const uint32_t f32HalfOff = BrV * 128U;
                    PipeBarrier<PIPE_V>();
                    Add<half, false>(sum128H, pHalfUb, pHalfUb[128], 128U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 16, 16});
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    Cast<float, half, false>(sUb[f32HalfOff], sum128H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(BrV * 2U), {1, 1, 8, 4});
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(tmp64, sUb[f32HalfOff], sUb[f32HalfOff + 64U], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 16, 16});
                    if (sUbVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float, false>(blkSum, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8);
                } else if (Bc == 128U || onlyLeft128) {
                    LocalTensor<half> sum64H = sUb.template ReinterpretCast<half>();
                    const uint8_t pRepBlk = static_cast<uint8_t>(Bc / 16U);
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    Add<half, false>(sum64H, pHalfUb, pHalfUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 4, pRepBlk, pRepBlk});
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    Cast<float, half, false>(tmp64, sum64H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(BrV), {1, 1, 8, 4});
                    if (sUbVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float, false>(blkSum, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8);
                } else if (Bc == 64U) {
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    PipeBarrier<PIPE_V>();
                    CastF16ToF32_64(sUb, pHalfUb, sHalfElems);
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float, false>(blkSum, sUb, 64, static_cast<int32_t>(BrV), 1, 1, bcBlk);
                    if (sUbVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                } else {
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    PipeBarrier<PIPE_V>();
                    CastF16ToF32_64(sUb, pHalfUb, sHalfElems);
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(blkSum, sUb, Bc, static_cast<int32_t>(BrV), 1, 1, bcBlk);
                    if (sUbVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
                if (cur.kv > 0U) {
                    Mul<float, false>(curRowSum, curRowSum, curExpScale, 64U, 1U, {1, 1, 1, 8, 8, 8});
                }
                PipeBarrier<PIPE_V>();
                if (cur.kv == 0U) {
                    Adds<float, false>(curRowSum, blkSum, 0.0f, 64U, 1U, {1, 1, 8, 8});
                } else {
                    Add<float, false>(curRowSum, curRowSum, blkSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                }
            } else {
                Exp64(sUb, sUb, sHalfElems);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(pWsGm[slot * pSlotElems], sUb, sHalfElems);
                PipeBarrier<PIPE_MTE3>();
                CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FlagPReady(slot));
                if (sUbMte3Busy) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                sUbMte3Busy = true;

                PipeBarrier<PIPE_V>();
                if (Bc == 128U) {
                    Add<float, false>(tmp64, sUb, sUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, bcBlk, bcBlk});
                    if (sUbVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float, false>(blkSum, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8);
                } else if (Bc == 64U) {
                    WholeReduceSum<float, false>(blkSum, sUb, 64, static_cast<int32_t>(BrV), 1, 1, bcBlk);
                    if (sUbVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                } else {
                    WholeReduceSum(blkSum, sUb, Bc, static_cast<int32_t>(BrV), 1, 1, bcBlk);
                    if (sUbVBusy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
                if (cur.kv > 0U) {
                    Mul<float, false>(curRowSum, curRowSum, curExpScale, 64U, 1U, {1, 1, 1, 8, 8, 8});
                }
                PipeBarrier<PIPE_V>();
                if (cur.kv == 0U) {
                    Adds<float, false>(curRowSum, blkSum, 0.0f, 64U, 1U, {1, 1, 8, 8});
                } else {
                    Add<float, false>(curRowSum, curRowSum, blkSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                }
            }

            // --- Overlapped V2(step - 1) + Non-Blocking FinalNorm & CopyOut! ---
            const bool usePHalfOut = reuseSUbForOInc && (hasMask == 0U);
            if (step > 0U) {
                RunV2StageUnified(prev.kv, prevSlot,
                                  BrV, dAlign16, dBlk, oHalfElems, oSlotElems, v2OIncCap, reuseSUbForOInc, dAligned64,
                                  oAcc, v2OIncBuf, expScale0, expScale1, expScale2, brcbUb, oWsGm,
                                  sUbVBusy, sUbMte3Busy, oIncMte3Busy, oAccVBusy, oAccMte3Busy);
                if (prev.kv + 1U == prev.numKvBlocks) {
                    LocalTensor<float>& prevRowSum = ((prev.taskSeq & 1U) == 0U) ? rowSum0 : rowSum1;
                    FinalNormAndCopyOut(prev, false,
                                        subId, S, D, BrV, dAlign16, dBlk, dAligned64, usePHalfOut, headStride,
                                        outRowBytes, outSrcGapBlk, outAligned32,
                                        oAcc, v2OIncBuf, pHalfUb, prevRowSum, onesUb, brcbUb, oGm,
                                        oIncMte3Busy, oIncMte3VBusy, pHalfMte3VBusy, oAccVBusy, oAccMte3Busy);
                }
            }

            prev = cur;
            prevSlot = slot;
            cur = nxt;
            slot = (slot == 2U) ? 0U : (slot + 1U);
        }

        // Single Kernel Epilogue: finish final V2(totalSteps - 1) + FinalNorm & CopyOut + drain local flags!
        if (totalSteps > 0U) {
            const bool usePHalfOut = reuseSUbForOInc && (hasMask == 0U);
            RunV2StageUnified(prev.kv, prevSlot,
                              BrV, dAlign16, dBlk, oHalfElems, oSlotElems, v2OIncCap, reuseSUbForOInc, dAligned64,
                              oAcc, v2OIncBuf, expScale0, expScale1, expScale2, brcbUb, oWsGm,
                              sUbVBusy, sUbMte3Busy, oIncMte3Busy, oAccVBusy, oAccMte3Busy);
            LocalTensor<float>& lastRowSum = ((prev.taskSeq & 1U) == 0U) ? rowSum0 : rowSum1;
            FinalNormAndCopyOut(prev, true,
                                subId, S, D, BrV, dAlign16, dBlk, dAligned64, usePHalfOut, headStride,
                                outRowBytes, outSrcGapBlk, outAligned32,
                                oAcc, v2OIncBuf, pHalfUb, lastRowSum, onesUb, brcbUb, oGm,
                                oIncMte3Busy, oIncMte3VBusy, pHalfMte3VBusy, oAccVBusy, oAccMte3Busy);
        }
        if (sUbVBusy)        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if (sUbMte3Busy)     WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (oIncMte3Busy)    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if (oIncMte3VBusy)   WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        if (pHalfMte3VBusy)  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (pHalfMte3M2Busy) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        if (pHalfVM2Busy)    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        if (maskVM2Busy)     WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        if (oAccVBusy)       WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (oAccMte3Busy)    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }

    // ========================================================================
    // Tier-2A: Whole-Head L1-Resident K/V + Zero-SyncAll Per-Head 1D Pre-Pad
    // Phase 1: fullWaves whole heads per core (100% L1 K/V reuse across Q-blocks)
    // Phase 2: remaining tail heads split by Q-block across all cores via snake LPT
    // ========================================================================
    struct HrStep {
        uint32_t hIdx;
        uint32_t bh;
        uint32_t qb;
        uint32_t qStart;
        uint32_t curBr;
        uint32_t curBc;
        uint32_t qkBc;
        uint32_t padS;
        bool isNewHead;
        bool isLastQb;
        bool valid;
    };

    static __aicore__ __attribute__((always_inline)) inline HrStep LoadHrStep(
        uint32_t stepIdx, uint32_t coreIdx, uint32_t usedCores,
        uint32_t numHeads, uint32_t numQBlocks, uint32_t S, uint32_t Br,
        uint32_t isCausal, uint32_t hasMask) {
        HrStep st{};
        const uint32_t hIdx = stepIdx / numQBlocks;
        const uint32_t qb = stepIdx - hIdx * numQBlocks;
        const uint32_t bh = coreIdx + hIdx * usedCores;
        if (bh >= numHeads) {
            st.valid = false;
            return st;
        }
        st.hIdx = hIdx;
        st.bh = bh;
        st.qb = qb;
        st.qStart = qb * Br;
        st.curBr = (S - st.qStart < Br) ? (S - st.qStart) : Br;
        st.curBc = (isCausal != 0U && hasMask == 0U && st.qStart + st.curBr < S)
                 ? (st.qStart + st.curBr) : S;
        st.qkBc = CeilAlignU(st.curBc, 64U);
        st.padS = S;
        st.isNewHead = (qb == 0U);
        st.isLastQb = (qb + 1U == numQBlocks);
        st.valid = true;
        return st;
    }

    static __aicore__ __attribute__((always_inline)) inline HrStep LoadHrPhase2Step(
        uint32_t round, uint32_t coreIdx, uint32_t usedCores,
        uint32_t fullHeads, uint32_t remHeads, uint32_t numQBlocks,
        uint32_t S, uint32_t Br, uint32_t isCausal) {
        HrStep st{};
        const uint32_t remTasks = remHeads * numQBlocks;
        for (; ; ++round) {
            const uint32_t base = round * usedCores;
            if (base >= remTasks) {
                st.valid = false;
                return st;
            }
            const uint32_t offset = ((round & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
            const uint32_t taskIdx = base + offset;
            if (taskIdx >= remTasks) {
                continue;
            }
            const uint32_t revQb = taskIdx / remHeads;
            const uint32_t ti = taskIdx - revQb * remHeads;
            st.hIdx = round;
            st.bh = fullHeads + ti;
            st.qb = (isCausal != 0U) ? ((numQBlocks - 1U) - revQb) : revQb;
            st.qStart = st.qb * Br;
            st.curBr = (S - st.qStart < Br) ? (S - st.qStart) : Br;
            st.curBc = (isCausal != 0U && st.qStart + st.curBr < S) ? (st.qStart + st.curBr) : S;
            st.qkBc = CeilAlignU(st.curBc, 64U);
            st.padS = S;
            st.isNewHead = true;
            st.isLastQb = true;
            st.valid = true;
            return st;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputeQKHeadResident(
        LocalTensor<float>& l0cS, LocalTensor<float>& l0cO,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K,
        GlobalTensor<float>& sWsGm, GlobalTensor<T>& sWsFp16Gm, bool useFp16S,
        uint32_t wsSlot, uint32_t sSlotElems,
        uint32_t Br, uint32_t qkBc, uint32_t headBc, uint32_t dAlignC0,
        bool releaseK, TEventID kFreeEv, TEventID qFreeEv,
        bool& l0cSBusy, bool& l0cOBusy) {
        if constexpr (std::is_same_v<T, half>) {
            if (Br * qkBc * 4U > 65536U) {
                const uint32_t kC0 = dAlignC0 / C0_SIZE;
                const uint32_t rightBc = qkBc - 128U;
                const uint8_t rightFra = static_cast<uint8_t>(rightBc >> 4U);
                const uint32_t rightC0Elems = rightBc * C0_SIZE;

                LoadData3DParamsV2Pro ldQ;
                ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                ldQ.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(Br) << 16U) |
                                static_cast<uint64_t>(dAlignC0);
                ldQ.fMatrixCtrl = false;
                LoadData<T>(l0a0, l1Q, ldQ);
                SetFlag<HardEvent::MTE1_MTE2>(qFreeEv);

                LoadData2DParams ldKLeft(0U, 8U, 1U, 0U, 0U, false, 0U);
                for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                    LoadData(l0b0[c0 * 2048U], l1K[c0 * headBc * C0_SIZE], ldKLeft);
                }
                LoadData2DParams ldKRight(0U, rightFra, 1U, 0U, 0U, false, 0U);
                for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                    LoadData(l0b1[c0 * rightC0Elems], l1K[c0 * headBc * C0_SIZE + 2048U], ldKRight);
                }
                if (releaseK) {
                    SetFlag<HardEvent::MTE1_MTE2>(kFreeEv);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                if (!useFp16S && l0cSBusy) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    l0cSBusy = false;
                }
                MmadParams mpLeft{};
                mpLeft.m = static_cast<uint16_t>(Br);
                mpLeft.n = 128U;
                mpLeft.k = static_cast<uint16_t>(dAlignC0);
                mpLeft.cmatrixInitVal = true;
                mpLeft.unitFlag = useFp16S ? 3U : 0U;
                Mmad(l0cS, l0a0, l0b0, mpLeft);

                if (useFp16S) {
                    DataCopyCO12DstParams fpSLeft{};
                    fpSLeft.nz2ndEn = true;
                    fpSLeft.nSize = 128U;
                    fpSLeft.mSize = static_cast<uint16_t>(Br);
                    fpSLeft.srcStride = static_cast<uint16_t>(Br);
                    fpSLeft.dstStride = qkBc;
                    fpSLeft.quantPre = QuantMode_t::F322F16;
                    fpSLeft.unitFlag = 3U;
                    DataCopy<half, float>(sWsFp16Gm[wsSlot * sSlotElems], l0cS, fpSLeft);

                    if (l0cOBusy) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                        l0cOBusy = false;
                    }
                    MmadParams mpRight{};
                    mpRight.m = static_cast<uint16_t>(Br);
                    mpRight.n = static_cast<uint16_t>(rightBc);
                    mpRight.k = static_cast<uint16_t>(dAlignC0);
                    mpRight.cmatrixInitVal = true;
                    mpRight.unitFlag = 3U;
                    Mmad(l0cO, l0a0, l0b1, mpRight);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);

                    DataCopyCO12DstParams fpSRight = fpSLeft;
                    fpSRight.nSize = static_cast<uint16_t>(rightBc);
                    DataCopy<half, float>(sWsFp16Gm[wsSlot * sSlotElems + 128U], l0cO, fpSRight);
                } else {
                    FixpipeParamsV220 fpSLeft{};
                    fpSLeft.nSize = 128U;
                    fpSLeft.mSize = static_cast<uint16_t>(Br);
                    fpSLeft.srcStride = static_cast<uint16_t>(Br);
                    fpSLeft.dstStride = qkBc;
                    fpSLeft.quantPre = QuantMode_t::NoQuant;
                    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                    Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems], l0cS, fpSLeft);
                    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                    l0cSBusy = true;

                    if (l0cOBusy) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                        l0cOBusy = false;
                    }
                    MmadParams mpRight{};
                    mpRight.m = static_cast<uint16_t>(Br);
                    mpRight.n = static_cast<uint16_t>(rightBc);
                    mpRight.k = static_cast<uint16_t>(dAlignC0);
                    mpRight.cmatrixInitVal = true;
                    Mmad(l0cO, l0a0, l0b1, mpRight);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);

                    FixpipeParamsV220 fpSRight = fpSLeft;
                    fpSRight.nSize = static_cast<uint16_t>(rightBc);
                    SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                    Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems + 128U], l0cO, fpSRight);
                    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                    l0cOBusy = true;
                }
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(wsSlot == 0U ? HR_FLAG_S_READY_0 : HR_FLAG_S_READY_1);
                return;
            }
        }

        const uint32_t kTileMax = std::is_same_v<T, half>
                                ? ((qkBc <= 128U) ? 128U : ((qkBc <= 192U) ? 80U : 64U))
                                : ((qkBc <= 128U) ? 64U : 32U);
        const uint32_t nFra = qkBc / 16U;
        uint32_t bufIdx = 0U;

        for (uint32_t kOff = 0U; kOff < dAlignC0; kOff += kTileMax) {
            const uint32_t kStep = (dAlignC0 - kOff < kTileMax) ? (dAlignC0 - kOff) : kTileMax;
            const uint32_t kC0 = kStep / C0_SIZE;
            const bool isLastK = (kOff + kTileMax >= dAlignC0);
            LocalTensor<T>& l0a = (bufIdx == 0U) ? l0a0 : l0a1;
            LocalTensor<T>& l0b = (bufIdx == 0U) ? l0b0 : l0b1;
            const TEventID evId = (bufIdx == 0U) ? EVENT_ID0 : EVENT_ID1;

            if (kOff >= 2U * kTileMax) {
                WaitFlag<HardEvent::M_MTE1>(evId);
            }

            LoadData3DParamsV2Pro ldQ;
            ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
            ldQ.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                            (static_cast<uint64_t>(kOff) << 32U) |
                            (static_cast<uint64_t>(Br) << 16U) |
                            static_cast<uint64_t>(kStep);
            ldQ.fMatrixCtrl = false;
            LoadData<T>(l0a, l1Q, ldQ);

            if (qkBc == headBc) {
                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFra), 1U, 0U, 0U, false, 0U);
                LoadData(l0b, l1K[kOff * headBc], ldK);
            } else {
                LoadData2DParams ldKC0(0U, static_cast<uint8_t>(nFra), 1U, 0U, 0U, false, 0U);
                for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                    LoadData(l0b[c0 * qkBc * C0_SIZE], l1K[(kOff + c0 * C0_SIZE) * headBc], ldKC0);
                }
            }

            if (isLastK) {
                SetFlag<HardEvent::MTE1_MTE2>(qFreeEv);
                if (releaseK) {
                    SetFlag<HardEvent::MTE1_MTE2>(kFreeEv);
                }
            }

            SetFlag<HardEvent::MTE1_M>(evId);
            WaitFlag<HardEvent::MTE1_M>(evId);

            if (kOff == 0U && !(std::is_same_v<T, half> && useFp16S) && l0cSBusy) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                l0cSBusy = false;
            }

            MmadParams mp{};
            mp.m = static_cast<uint16_t>(Br);
            mp.n = static_cast<uint16_t>(qkBc);
            mp.k = static_cast<uint16_t>(kStep);
            mp.cmatrixInitVal = (kOff == 0U);
            mp.unitFlag = (std::is_same_v<T, half> && useFp16S) ? (isLastK ? 3U : 2U) : 0U;
            Mmad(l0cS, l0a, l0b, mp);
            if (Br * qkBc < 2560U && dAlignC0 > kTileMax) {
                PipeBarrier<PIPE_M>();
            }

            if (kOff + 2U * kTileMax < dAlignC0) {
                SetFlag<HardEvent::M_MTE1>(evId);
            }
            bufIdx ^= 1U;
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);

        if constexpr (std::is_same_v<T, half>) {
            if (useFp16S) {
                DataCopyCO12DstParams fpSCur{};
                fpSCur.nz2ndEn = true;
                fpSCur.nSize = static_cast<uint16_t>(qkBc);
                fpSCur.mSize = static_cast<uint16_t>(Br);
                fpSCur.srcStride = static_cast<uint16_t>(Br);
                fpSCur.dstStride = qkBc;
                fpSCur.quantPre = QuantMode_t::F322F16;
                fpSCur.unitFlag = 3U;
                DataCopy<half, float>(sWsFp16Gm[wsSlot * sSlotElems], l0cS, fpSCur);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(wsSlot == 0U ? HR_FLAG_S_READY_0 : HR_FLAG_S_READY_1);
                return;
            }
        }

        FixpipeParamsV220 fpSCur{};
        fpSCur.nSize = static_cast<uint16_t>(qkBc);
        fpSCur.mSize = static_cast<uint16_t>(Br);
        fpSCur.srcStride = static_cast<uint16_t>(Br);
        fpSCur.dstStride = qkBc;
        fpSCur.quantPre = QuantMode_t::NoQuant;
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        Fixpipe<float, float, CFG_ROW_MAJOR>(sWsGm[wsSlot * sSlotElems], l0cS, fpSCur);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        l0cSBusy = true;
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<CC_MODE, PIPE_FIX>(wsSlot == 0U ? HR_FLAG_S_READY_0 : HR_FLAG_S_READY_1);
    }

    static __aicore__ __attribute__((always_inline)) inline void ComputePVHeadResident(
        LocalTensor<float>& l0cO, LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<T>& l1P, LocalTensor<T>& l1V,
        uint32_t Br, uint32_t actualBc, uint32_t dAlign16, uint32_t kTileMax,
        bool releaseV, TEventID vFreeEv, bool useUnitFlag, bool& l0cOBusy) {
        uint32_t bufIdx = 0U;

        for (uint32_t kOff = 0U; kOff < actualBc; kOff += kTileMax) {
            const uint32_t kStep = (actualBc - kOff < kTileMax) ? (actualBc - kOff) : kTileMax;
            const bool isLastK = (kOff + kTileMax >= actualBc);
            LocalTensor<T>& l0a = (bufIdx == 0U) ? l0a0 : l0a1;
            LocalTensor<T>& l0b = (bufIdx == 0U) ? l0b0 : l0b1;
            const TEventID evId = (bufIdx == 0U) ? EVENT_ID0 : EVENT_ID1;

            if (kOff >= 2U * kTileMax) {
                WaitFlag<HardEvent::M_MTE1>(evId);
            }

            LoadData3DParamsV2Pro ldP;
            ldP.channelSize = static_cast<uint16_t>(actualBc);
            ldP.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                            (static_cast<uint64_t>(kOff) << 32U) |
                            (static_cast<uint64_t>(Br) << 16U) |
                            static_cast<uint64_t>(kStep);
            ldP.fMatrixCtrl = false;
            LoadData<T>(l0a, l1P, ldP);

            if (kOff > 0U) {
                LoadData3DParamsV2Pro ldV;
                ldV.channelSize = static_cast<uint16_t>(dAlign16);
                ldV.extConfig = (static_cast<uint64_t>(kOff) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(kStep) << 16U) |
                                static_cast<uint64_t>(dAlign16);
                ldV.fMatrixCtrl = true;
                LoadData<T>(l0b, l1V, ldV);
            }

            if (isLastK) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                if (releaseV && kOff > 0U) {
                    SetFlag<HardEvent::MTE1_MTE2>(vFreeEv);
                }
            }

            SetFlag<HardEvent::MTE1_M>(evId);
            WaitFlag<HardEvent::MTE1_M>(evId);

            if (kOff == 0U && !(std::is_same_v<T, half> && useUnitFlag) && l0cOBusy) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                l0cOBusy = false;
            }

            MmadParams mp{};
            mp.m = static_cast<uint16_t>(Br);
            mp.n = static_cast<uint16_t>(dAlign16);
            mp.k = static_cast<uint16_t>(kStep);
            mp.cmatrixInitVal = (kOff == 0U);
            mp.unitFlag = (std::is_same_v<T, half> && useUnitFlag) ? (isLastK ? 3U : 2U) : 0U;
            Mmad(l0cO, l0a, l0b, mp);
            if (Br * dAlign16 < 2560U && actualBc > kTileMax) {
                PipeBarrier<PIPE_M>();
            }

            if (kOff + 2U * kTileMax < actualBc) {
                SetFlag<HardEvent::M_MTE1>(evId);
            }
            bufIdx ^= 1U;
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    }

    // ------------------------------------------------------------------------
    // AIC Sub-Engine 4 (noinline, 6 args, 0 stack): Whole-Head L1-Resident K/V
    // Phase 1: fullWaves whole heads per core (100% L1 K/V reuse, 0 barriers)
    // Phase 2 (FP16 headMode=2 with tail heads): 1 SyncAll<false>() + shared pre-pad Q-block snake LPT
    // Direct Fixpipe(oGm) on FP16 headMode=2 eliminates oWsGm & AIV oHalf rescaling!
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicHeadResident(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        if constexpr (!std::is_same_v<T, half>) {
            SetHF32Mode(false);
            SetHF32TransMode(false);
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t Bc = td->Bc;
        const uint32_t dAlignC0 = td->dAlignC0;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t isCausal = td->isCausal;
        const uint32_t hasMask = td->hasMask;
        const uint32_t numHeads = B * N;
        const bool useHeadPad = (td->headMode == 2U);
        const bool useFp16S = std::is_same_v<T, half> && useHeadPad;
        const uint32_t fullWaves = numHeads / usedCores;
        const uint32_t fullHeads = fullWaves * usedCores;
        const uint32_t remHeads = numHeads - fullHeads;
        const bool usePhase2Tail = useFp16S && (fullWaves > 0U) && (remHeads > 0U) && (numQBlocks > 1U);
        const uint32_t p1HeadLimit = usePhase2Tail ? fullHeads : numHeads;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);

        HrStep cur0 = LoadHrStep(0U, coreIdx, usedCores, p1HeadLimit, numQBlocks, S, Br, isCausal, hasMask);
        if (!cur0.valid) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm, oGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t pSlotBytes = td->pSlotBytes;
        const uint32_t oSlotBytes = td->oSlotBytes;
        const uint32_t padTensorBytes = td->padTensorBytes;
        const uint32_t sSlotElems = useFp16S ? (sSlotBytes / ELEM_BYTES) : (sSlotBytes >> 2U);
        const uint32_t pSlotElems = pSlotBytes / ELEM_BYTES;
        const uint32_t oSlotElems = oSlotBytes / ELEM_BYTES;
        const uint32_t padTensorElems = padTensorBytes / ELEM_BYTES;
        GM_ADDR sWsBase = wsAddr + wsBase;
        GM_ADDR pWsBase = useFp16S ? sWsBase : (sWsBase + 2ULL * sSlotBytes);
        GM_ADDR oWsBase = useFp16S ? (sWsBase + 2ULL * sSlotBytes) : (pWsBase + 2ULL * pSlotBytes);

        GlobalTensor<float> sWsGm;
        GlobalTensor<T> sWsFp16Gm, pWsGm, oWsGm, qPadWsGm, kPadWsGm, vPadWsGm, sharedPadGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sWsBase));
        sWsFp16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sWsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pWsBase));
        oWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oWsBase));
        if (useHeadPad) {
            GM_ADDR qPadBase = oWsBase + 2ULL * oSlotBytes;
            GM_ADDR kPadBase = qPadBase + 2ULL * padTensorBytes;
            GM_ADDR vPadBase = kPadBase + 2ULL * padTensorBytes;
            qPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qPadBase));
            kPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kPadBase));
            vPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vPadBase));
            if (usePhase2Tail) {
                sharedPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
                    wsAddr + static_cast<uint64_t>(usedCores) * td->perCoreWsBytes));
            }
        }

        LocalTensor<T> l1Q0(TPosition::A1, 0U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1Q1(TPosition::A1, 65536U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1P(TPosition::A1, 131072U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1K0(TPosition::B1, 196608U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1K1(TPosition::B1, 262144U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V0(TPosition::B1, 327680U, 65536U / ELEM_BYTES);
        LocalTensor<T> l1V1(TPosition::B1, 393216U, 65536U / ELEM_BYTES);

        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0cS(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0cO(TPosition::CO1, 65536U, 16384U);

        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(Br), padList, FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1U, static_cast<uint16_t>(Bc), padList, FmatrixMode::FMATRIX_RIGHT);

        FixpipeParamsV220 fpO{};
        fpO.nSize = static_cast<uint16_t>(dAlign16);
        fpO.mSize = static_cast<uint16_t>(Br);
        fpO.srcStride = static_cast<uint16_t>(Br);
        fpO.dstStride = dAlign16;
        fpO.quantPre = std::is_same_v<T, half> ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;

        uint32_t pvKTileBase = 64U;
        if constexpr (std::is_same_v<T, half>) {
            pvKTileBase = (dAlign16 <= 128U) ? 128U : 64U;
        } else {
            pvKTileBase = (dAlign16 > 128U) ? 32U : 64U;
        }

        const uint32_t numExecPhases = usePhase2Tail ? 2U : 1U;
#pragma clang loop unroll(disable)
        for (uint32_t execPhase = 0U; execPhase < numExecPhases; ++execPhase) {
            if (execPhase == 1U) {
                SyncAll<false>();
            }
            HrStep cur = (execPhase == 0U)
                ? cur0
                : LoadHrPhase2Step(0U, coreIdx, usedCores, fullHeads, remHeads, numQBlocks, S, Br, isCausal);
            if (!cur.valid) {
                break;
            }

            bool kBusy0 = false, kBusy1 = false;
            bool vBusy0 = false, vBusy1 = false;
            bool qBusy0 = false, qBusy1 = false;
            bool pBusy = false;
            bool l0cSBusy = false;
            bool l0cOBusy = false;

            // Prologue: Load Step 0 Q/K/V into l1Q0/l1K0/l1V0 -> C1(step=0)
            {
                if (execPhase == 1U) {
                    const uint32_t ti = cur.bh - fullHeads;
                    const uint32_t kRows0 = CeilAlignU((cur.qkBc < S) ? cur.qkBc : S, 16U);
                    const uint32_t vRows0 = CeilAlignU(cur.curBc, 16U);
                    const uint64_t qBase = static_cast<uint64_t>(3U * ti) * padTensorElems;
                    const uint64_t kBase = static_cast<uint64_t>(3U * ti + 1U) * padTensorElems;
                    const uint64_t vBase = static_cast<uint64_t>(3U * ti + 2U) * padTensorElems;
                    LoadNd2NzToL1(l1Q0, sharedPadGm, qBase + static_cast<uint64_t>(cur.qStart) * dAlign16,
                                  cur.curBr, dAlignC0, dAlign16, Br);
                    LoadNd2NzToL1(l1K0, sharedPadGm, kBase, kRows0, dAlignC0, dAlign16, Bc);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    LoadNd2NzToL1(l1V0, sharedPadGm, vBase, vRows0, dAlign16, dAlign16, Bc);
                } else if (useHeadPad) {
                    const uint32_t padRows0 = CeilAlignU(cur.padS, 16U);
                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(HR_FLAG_PAD_READY_0);
                    LoadNd2NzToL1(l1Q0, qPadWsGm, static_cast<uint64_t>(cur.qStart) * dAlign16, cur.curBr, dAlignC0, dAlign16, Br);
                    LoadNd2NzToL1(l1K0, kPadWsGm, 0ULL, padRows0, dAlignC0, dAlign16, Bc);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    LoadNd2NzToL1(l1V0, vPadWsGm, 0ULL, padRows0, dAlign16, dAlign16, Bc);
                } else {
                    const uint64_t headOff0 = static_cast<uint64_t>(cur.bh) * headStride;
                    LoadNd2NzToL1(l1Q0, qGm, headOff0 + static_cast<uint64_t>(cur.qStart) * D, cur.curBr, D, D, Br);
                    LoadNd2NzToL1(l1K0, kGm, headOff0, cur.padS, D, D, Bc);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    LoadVChunkToL1(l1V0, vGm, headOff0, 0U, cur.padS, Bc, 0U, D, D);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                const bool relK0 = cur.isLastQb;
                const uint32_t mEff0 = (useFp16S && cur.curBr <= (Br >> 1U))
                    ? (2U * CeilAlignU((cur.curBr + 1U) >> 1U, 8U)) : Br;
                ComputeQKHeadResident(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, l1Q0, l1K0,
                                      sWsGm, sWsFp16Gm, useFp16S, 0U, sSlotElems, mEff0, cur.qkBc, Bc, dAlignC0,
                                      relK0, EVENT_ID0, EVENT_ID5, l0cSBusy, l0cOBusy);
                qBusy0 = true;
                if (relK0) {
                    kBusy0 = true;
                }
            }

            uint32_t totalSteps = 0U;

            for (uint32_t step = 0U; cur.valid; ++step) {
                totalSteps = step + 1U;
                const uint32_t slot = step & 1U;
                const uint32_t nextSlot = (step + 1U) & 1U;
                HrStep nxt = (execPhase == 0U)
                    ? LoadHrStep(step + 1U, coreIdx, usedCores, p1HeadLimit, numQBlocks, S, Br, isCausal, hasMask)
                    : LoadHrPhase2Step(cur.hIdx + 1U, coreIdx, usedCores, fullHeads, remHeads, numQBlocks, S, Br, isCausal);
                // When Br>=128 && numQBlocks>=2 on FP16 headMode=2 (#07), AIV uses 2-head lookahead pre-pad so h_{k+1} is ready
                // before h_k ends -> overlap C1(nxtHead) with PV(curHead)! (Br=64 #05 has tiny C1 that cannot hide Pad(h1).)
                const bool stepC1BeforePv = (execPhase == 1U)
                    || (useFp16S ? (!nxt.isNewHead || (numQBlocks >= 2U && Br >= 128U)) : !(useHeadPad && numQBlocks == 1U));

#pragma clang loop unroll(disable)
                for (uint32_t phase = 0U; phase < 2U; ++phase) {
                    const bool doC1 = stepC1BeforePv ? (phase == 0U) : (phase == 1U);
                    if (doC1) {
                        if (nxt.valid) {
                            const uint32_t nxtQSlot = (step + 1U) & 1U;
                            const uint32_t nxtHSlot = (execPhase == 0U) ? (nxt.hIdx & 1U) : ((step + 1U) & 1U);
                            const TEventID qEv = (nxtQSlot == 0U) ? EVENT_ID5 : EVENT_ID6;
                            const TEventID kEv = (nxtHSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                            const TEventID vEvNxt = (nxtHSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                            LocalTensor<T>& qBufNxt = (nxtQSlot == 0U) ? l1Q0 : l1Q1;
                            LocalTensor<T>& kBufNxt = (nxtHSlot == 0U) ? l1K0 : l1K1;
                            LocalTensor<T>& vBufNxt = (nxtHSlot == 0U) ? l1V0 : l1V1;

                            if (nxtQSlot == 0U) {
                                if (qBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); qBusy0 = false; }
                            } else {
                                if (qBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); qBusy1 = false; }
                            }

                            if (nxt.isNewHead) {
                                if (nxtHSlot == 0U) {
                                    if (kBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); kBusy0 = false; }
                                    if (vBusy0) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); vBusy0 = false; }
                                } else {
                                    if (kBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); kBusy1 = false; }
                                    if (vBusy1) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); vBusy1 = false; }
                                }
                                if (execPhase == 1U) {
                                    const uint32_t ti = nxt.bh - fullHeads;
                                    const uint32_t kRowsNxt = CeilAlignU((nxt.qkBc < S) ? nxt.qkBc : S, 16U);
                                    const uint32_t vRowsNxt = CeilAlignU(nxt.curBc, 16U);
                                    const uint64_t qBase = static_cast<uint64_t>(3U * ti) * padTensorElems;
                                    const uint64_t kBase = static_cast<uint64_t>(3U * ti + 1U) * padTensorElems;
                                    const uint64_t vBase = static_cast<uint64_t>(3U * ti + 2U) * padTensorElems;
                                    LoadNd2NzToL1(qBufNxt, sharedPadGm, qBase + static_cast<uint64_t>(nxt.qStart) * dAlign16,
                                                  nxt.curBr, dAlignC0, dAlign16, Br);
                                    LoadNd2NzToL1(kBufNxt, sharedPadGm, kBase, kRowsNxt, dAlignC0, dAlign16, Bc);
                                    SetFlag<HardEvent::MTE2_MTE1>(kEv);
                                    LoadNd2NzToL1(vBufNxt, sharedPadGm, vBase, vRowsNxt, dAlign16, dAlign16, Bc);
                                } else if (useHeadPad) {
                                    const uint32_t padRowsNxt = CeilAlignU(nxt.padS, 16U);
                                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(nxtHSlot == 0U ? HR_FLAG_PAD_READY_0 : HR_FLAG_PAD_READY_1);
                                    const uint64_t padBaseOff = static_cast<uint64_t>(nxtHSlot) * padTensorElems;
                                    LoadNd2NzToL1(qBufNxt, qPadWsGm, padBaseOff + static_cast<uint64_t>(nxt.qStart) * dAlign16,
                                                  nxt.curBr, dAlignC0, dAlign16, Br);
                                    LoadNd2NzToL1(kBufNxt, kPadWsGm, padBaseOff, padRowsNxt, dAlignC0, dAlign16, Bc);
                                    SetFlag<HardEvent::MTE2_MTE1>(kEv);
                                    LoadNd2NzToL1(vBufNxt, vPadWsGm, padBaseOff, padRowsNxt, dAlign16, dAlign16, Bc);
                                } else {
                                    const uint64_t nxtHeadOff = static_cast<uint64_t>(nxt.bh) * headStride;
                                    LoadNd2NzToL1(qBufNxt, qGm, nxtHeadOff + static_cast<uint64_t>(nxt.qStart) * D,
                                                  nxt.curBr, D, D, Br);
                                    LoadNd2NzToL1(kBufNxt, kGm, nxtHeadOff, nxt.padS, D, D, Bc);
                                    SetFlag<HardEvent::MTE2_MTE1>(kEv);
                                    LoadVChunkToL1(vBufNxt, vGm, nxtHeadOff, 0U, nxt.padS, Bc, 0U, D, D);
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(vEvNxt);
                                WaitFlag<HardEvent::MTE2_MTE1>(kEv);
                            } else {
                                if (useHeadPad) {
                                    const uint64_t padQOff = static_cast<uint64_t>(nxtHSlot) * padTensorElems +
                                                             static_cast<uint64_t>(nxt.qStart) * dAlign16;
                                    LoadNd2NzToL1(qBufNxt, qPadWsGm, padQOff, nxt.curBr, dAlignC0, dAlign16, Br);
                                } else {
                                    const uint64_t nxtQOff = static_cast<uint64_t>(nxt.bh) * headStride +
                                                             static_cast<uint64_t>(nxt.qStart) * D;
                                    LoadNd2NzToL1(qBufNxt, qGm, nxtQOff, nxt.curBr, D, D, Br);
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                            }

                            const bool relKNxt = nxt.isLastQb;
                            const uint32_t mEffNxt = (useFp16S && nxt.curBr <= (Br >> 1U))
                                ? (2U * CeilAlignU((nxt.curBr + 1U) >> 1U, 8U)) : Br;
                            ComputeQKHeadResident(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, qBufNxt, kBufNxt,
                                                  sWsGm, sWsFp16Gm, useFp16S, nextSlot, sSlotElems, mEffNxt, nxt.qkBc, Bc, dAlignC0,
                                                  relKNxt, kEv, qEv, l0cSBusy, l0cOBusy);
                            if (nxtQSlot == 0U) qBusy0 = true; else qBusy1 = true;
                            if (relKNxt) {
                                if (nxtHSlot == 0U) kBusy0 = true; else kBusy1 = true;
                            }
                        }
                    } else {
                        const uint32_t curHSlot = (execPhase == 0U) ? (cur.hIdx & 1U) : (step & 1U);
                        const TEventID vEvCur = (curHSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                        LocalTensor<T>& curL1V = (curHSlot == 0U) ? l1V0 : l1V1;
                        const uint32_t actualBc = CeilAlignU(cur.curBc, 16U);
                        const bool relVCur = cur.isLastQb;
                        const uint32_t mEffCur = (useFp16S && cur.curBr <= (Br >> 1U))
                            ? (2U * CeilAlignU((cur.curBr + 1U) >> 1U, 8U)) : Br;

                        uint32_t curPvKTile = pvKTileBase;
                        if constexpr (std::is_same_v<T, half>) {
                            if (actualBc * dAlign16 * 2U <= 32768U && mEffCur * actualBc * 2U <= 32768U) {
                                curPvKTile = actualBc;
                            }
                        }

                        if (cur.isNewHead) {
                            WaitFlag<HardEvent::MTE2_MTE1>(vEvCur);
                        }
                        const uint32_t kStep0 = (actualBc < curPvKTile) ? actualBc : curPvKTile;
                        LoadData3DParamsV2Pro ldV0;
                        ldV0.channelSize = static_cast<uint16_t>(dAlign16);
                        ldV0.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                         (static_cast<uint64_t>(0U) << 32U) |
                                         (static_cast<uint64_t>(kStep0) << 16U) |
                                         static_cast<uint64_t>(dAlign16);
                        ldV0.fMatrixCtrl = true;
                        LoadData<T>(l0b0, curL1V, ldV0);
                        if (relVCur && actualBc <= curPvKTile) {
                            SetFlag<HardEvent::MTE1_MTE2>(vEvCur);
                            if (curHSlot == 0U) vBusy0 = true; else vBusy1 = true;
                        }

                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
                        if (pBusy) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                            pBusy = false;
                        }
                        LoadNd2NzToL1(l1P, pWsGm, static_cast<uint64_t>(slot) * pSlotElems, mEffCur, actualBc, cur.qkBc, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

                        ComputePVHeadResident(l0cO, l0a0, l0a1, l0b0, l0b1, l1P, curL1V,
                                              mEffCur, actualBc, dAlign16, curPvKTile, relVCur, vEvCur, false, l0cOBusy);
                        pBusy = true;
                        if (relVCur && actualBc > curPvKTile) {
                            if (curHSlot == 0U) vBusy0 = true; else vBusy1 = true;
                        }

                        if constexpr (std::is_same_v<T, half>) {
                            if (useFp16S) {
                                // Direct Fixpipe(L0C -> oGm) with nSize=D, dstStride=D (unitFlag=0 since (D&15)!=0)
                                FixpipeParamsV220 fpODir{};
                                fpODir.nSize = static_cast<uint16_t>(D);
                                fpODir.mSize = static_cast<uint16_t>(cur.curBr);
                                fpODir.srcStride = static_cast<uint16_t>(mEffCur);
                                fpODir.dstStride = D;
                                fpODir.quantPre = QuantMode_t::F322F16;
                                fpODir.unitFlag = 0U;
                                const uint64_t oBase = static_cast<uint64_t>(cur.bh) * headStride +
                                                       static_cast<uint64_t>(cur.qStart) * D;
                                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                                Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0cO, fpODir);
                                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                                l0cOBusy = true;
                            } else {
                                if (step >= 2U) {
                                    CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(slot == 0U ? HR_FLAG_O_FREE_0 : HR_FLAG_O_FREE_1);
                                }
                                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                                Fixpipe<T, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems], l0cO, fpO);
                                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                                l0cOBusy = true;
                                PipeBarrier<PIPE_FIX>();
                                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(slot == 0U ? HR_FLAG_O_READY_0 : HR_FLAG_O_READY_1);
                            }
                        } else {
                            if (step >= 2U) {
                                CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(slot == 0U ? HR_FLAG_O_FREE_0 : HR_FLAG_O_FREE_1);
                            }
                            SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                            WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                            Fixpipe<T, float, CFG_ROW_MAJOR>(oWsGm[slot * oSlotElems], l0cO, fpO);
                            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                            l0cOBusy = true;
                            PipeBarrier<PIPE_FIX>();
                            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(slot == 0U ? HR_FLAG_O_READY_0 : HR_FLAG_O_READY_1);
                        }
                    }
                }

                cur = nxt;
            }

            if (!useFp16S) {
                if (totalSteps >= 1U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(HR_FLAG_O_FREE_0);
                if (totalSteps >= 2U) CrossCoreWaitFlag<CC_MODE, PIPE_FIX>(HR_FLAG_O_FREE_1);
            }
            if (l0cSBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            if (l0cOBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            if (useFp16S) PipeBarrier<PIPE_FIX>();
            if (kBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            if (kBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            if (vBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (vBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            if (pBusy)    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            if (qBusy0)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            if (qBusy1)   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        }
    }

    // Intra-group dual-AIV zero-SyncAll per-head 1D-burst pipelined pre-alignment engine for ((D * sizeof(T)) & 31U) == 16U
    // Uses contiguous 1D DataCopyPad bursts (full MTE2 BW vs slow 2D unaligned!) + 3-stage Q->K->V MTE2/V/MTE3 overlap!
    static __aicore__ __attribute__((always_inline)) inline void PadHeadQKVToWs(
        uint32_t bh, uint32_t hSlot, uint32_t subId,
        uint32_t S, uint32_t D, uint32_t dAlign16, uint64_t headStride,
        uint32_t padTensorElems, uint32_t scratchBytes, bool syncEnd,
        LocalTensor<T>& padScratch,
        GlobalTensor<T>& qGm, GlobalTensor<T>& kGm, GlobalTensor<T>& vGm,
        GlobalTensor<T>& qPadWsGm, GlobalTensor<T>& kPadWsGm, GlobalTensor<T>& vPadWsGm,
        bool fuseScaleQ = false, T scaleVal = static_cast<T>(0.0f), bool splitVReady = false,
        bool waitMte3V = false) {
        const uint32_t sPad16 = CeilAlignU(S, 16U);
        const uint32_t halfRows = sPad16 >> 1U;
        const uint32_t myRowStart = subId * halfRows;
        const uint32_t myPadRows = halfRows;
        const uint32_t myValidRows = (myRowStart < S)
                                   ? ((S - myRowStart < myPadRows) ? (S - myRowStart) : myPadRows)
                                   : 0U;
        const uint32_t rowBytes = D * ELEM_BYTES;
        const uint32_t padElemsPerTensor = myPadRows * dAlign16;
        const uint32_t planeElems = CeilAlignU(padElemsPerTensor + 128U, 128U);
        const uint32_t planeBytes = planeElems * ELEM_BYTES;
        const uint64_t srcBaseOff = static_cast<uint64_t>(bh) * headStride + static_cast<uint64_t>(myRowStart) * D;
        const uint64_t dstBaseOff = static_cast<uint64_t>(hSlot) * padTensorElems + static_cast<uint64_t>(myRowStart) * dAlign16;
        const uint8_t pairSrcBlks = static_cast<uint8_t>((2U * rowBytes) >> 5U);
        const uint8_t pairDstBlks = static_cast<uint8_t>((2U * dAlign16 * ELEM_BYTES) >> 5U);
        const UnaryRepeatParams upP{1, 1, pairDstBlks, pairSrcBlks};
        constexpr uint32_t VEC_ELEMS = 256U / ELEM_BYTES;
        const uint32_t evenRows = (myValidRows + 1U) >> 1U;
        const uint32_t oddRows = myValidRows >> 1U;

        if (9U * planeBytes <= scratchBytes) {
            LocalTensor<T> ubDstAll  = padScratch;
            LocalTensor<T> ubRaw0All = padScratch[3U * planeElems];
            LocalTensor<T> ubRaw1All = padScratch[6U * planeElems];

            // Issue Q, K, V 1D contiguous bursts with per-tensor MTE2_V flags so Q's V+MTE3 overlaps K & V's MTE2!
            if (myValidRows > 0U) {
                const uint32_t bBytes0 = myValidRows * rowBytes;
                const bool aligned32 = (((srcBaseOff * ELEM_BYTES) & 31U) == 0U) && ((bBytes0 & 31U) == 0U);
                const uint8_t rPad0 = static_cast<uint8_t>((CeilAlignU(bBytes0, 32U) - bBytes0) / ELEM_BYTES);
                DataCopyExtParams cpB0{1U, bBytes0, 0U, 0U, 0U};
                DataCopyPadExtParams<T> padB0{rPad0 != 0U, 0U, rPad0, static_cast<T>(0.0f)};
                const uint32_t bBytes1 = (myValidRows > 1U) ? ((myValidRows - 1U) * rowBytes) : 0U;
                const uint8_t rPad1 = static_cast<uint8_t>((CeilAlignU(bBytes1, 32U) - bBytes1) / ELEM_BYTES);
                DataCopyExtParams cpB1{1U, bBytes1, 0U, 0U, 0U};
                DataCopyPadExtParams<T> padB1{rPad1 != 0U, 0U, rPad1, static_cast<T>(0.0f)};

                if (aligned32) {
                    const uint32_t validElems = myValidRows * D;
                    DataCopy(ubRaw0All[0U], qGm[srcBaseOff], validElems);
                    if (myValidRows > 1U) DataCopyPad(ubRaw1All[0U], qGm[srcBaseOff + D], cpB1, padB1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    DataCopy(ubRaw0All[planeElems], kGm[srcBaseOff], validElems);
                    if (myValidRows > 1U) DataCopyPad(ubRaw1All[planeElems], kGm[srcBaseOff + D], cpB1, padB1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                    DataCopy(ubRaw0All[2U * planeElems], vGm[srcBaseOff], validElems);
                    if (myValidRows > 1U) DataCopyPad(ubRaw1All[2U * planeElems], vGm[srcBaseOff + D], cpB1, padB1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                } else {
                    DataCopyPad(ubRaw0All[0U], qGm[srcBaseOff], cpB0, padB0);
                    if (myValidRows > 1U) DataCopyPad(ubRaw1All[0U], qGm[srcBaseOff + D], cpB1, padB1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    DataCopyPad(ubRaw0All[planeElems], kGm[srcBaseOff], cpB0, padB0);
                    if (myValidRows > 1U) DataCopyPad(ubRaw1All[planeElems], kGm[srcBaseOff + D], cpB1, padB1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                    DataCopyPad(ubRaw0All[2U * planeElems], vGm[srcBaseOff], cpB0, padB0);
                    if (myValidRows > 1U) DataCopyPad(ubRaw1All[2U * planeElems], vGm[srcBaseOff + D], cpB1, padB1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
            }

            // Hoist all 3 planes' zero-padding BEFORE WaitFlag(MTE2_V) so K/V zeroing overlaps 100% with Q/K/V MTE2!
            if (waitMte3V) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
            SetMaskNorm();
            if constexpr (std::is_same_v<T, half>) {
                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            } else {
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            }
            const uint32_t dupReps = padElemsPerTensor / VEC_ELEMS;
            const uint32_t totDupReps = (3U * planeElems) / VEC_ELEMS;
            if (totDupReps <= 255U) {
                Duplicate<T, false>(ubDstAll, static_cast<T>(0.0f), VEC_ELEMS, static_cast<uint8_t>(totDupReps), 1U, 8U);
            } else {
                Duplicate<T, false>(ubDstAll[0U],             static_cast<T>(0.0f), VEC_ELEMS, static_cast<uint8_t>(dupReps), 1U, 8U);
                Duplicate<T, false>(ubDstAll[planeElems],     static_cast<T>(0.0f), VEC_ELEMS, static_cast<uint8_t>(dupReps), 1U, 8U);
                Duplicate<T, false>(ubDstAll[2U * planeElems],static_cast<T>(0.0f), VEC_ELEMS, static_cast<uint8_t>(dupReps), 1U, 8U);
            }
            if (myValidRows > 0U && D <= VEC_ELEMS) {
                const uint64_t mLo = (D >= 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << D) - 1ULL);
                if constexpr (std::is_same_v<T, half>) {
                    const uint64_t mHi = (D >= 128U) ? 0xFFFFFFFFFFFFFFFFULL
                                       : ((D > 64U) ? ((1ULL << (D - 64U)) - 1ULL) : 0ULL);
                    SetVectorMask<half>(mHi, mLo);
                } else {
                    SetVectorMask<float>(0ULL, mLo);
                }
            }
            PipeBarrier<PIPE_V>();

#pragma clang loop unroll(disable)
            for (uint32_t tIdx = 0U; tIdx < 3U; ++tIdx) {
                const uint32_t bOff = tIdx * planeElems;
                const TEventID ev = (tIdx == 0U) ? EVENT_ID0 : ((tIdx == 1U) ? EVENT_ID1 : EVENT_ID2);
                GlobalTensor<T>& dstTensor = (tIdx == 0U) ? qPadWsGm : ((tIdx == 1U) ? kPadWsGm : vPadWsGm);
                if (myValidRows > 0U) {
                    WaitFlag<HardEvent::MTE2_V>(ev);
                    const bool doScale = (tIdx == 0U) && fuseScaleQ;
                    if (D <= VEC_ELEMS) {
                        if (doScale) {
                            Muls<T, false>(ubDstAll[bOff], ubRaw0All[bOff], scaleVal,
                                           D, static_cast<uint8_t>(evenRows), upP);
                            if (oddRows > 0U) {
                                Muls<T, false>(ubDstAll[bOff + dAlign16], ubRaw1All[bOff], scaleVal,
                                               D, static_cast<uint8_t>(oddRows), upP);
                            }
                        } else {
                            Adds<T, false>(ubDstAll[bOff], ubRaw0All[bOff], static_cast<T>(0.0f),
                                           D, static_cast<uint8_t>(evenRows), upP);
                            if (oddRows > 0U) {
                                Adds<T, false>(ubDstAll[bOff + dAlign16], ubRaw1All[bOff], static_cast<T>(0.0f),
                                               D, static_cast<uint8_t>(oddRows), upP);
                            }
                        }
                    } else {
                        for (uint32_t cOff = 0U; cOff < D; cOff += VEC_ELEMS) {
                            const uint32_t chunk = (D - cOff < VEC_ELEMS) ? (D - cOff) : VEC_ELEMS;
                            const uint64_t mLo = (chunk >= 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << chunk) - 1ULL);
                            if constexpr (std::is_same_v<T, half>) {
                                const uint64_t mHi = (chunk >= 128U) ? 0xFFFFFFFFFFFFFFFFULL
                                                   : ((chunk > 64U) ? ((1ULL << (chunk - 64U)) - 1ULL) : 0ULL);
                                SetVectorMask<half>(mHi, mLo);
                            } else {
                                SetVectorMask<float>(0ULL, mLo);
                            }
                            if (doScale) {
                                Muls<T, false>(ubDstAll[bOff + cOff], ubRaw0All[bOff + cOff], scaleVal,
                                               chunk, static_cast<uint8_t>(evenRows), upP);
                                if (oddRows > 0U) {
                                    Muls<T, false>(ubDstAll[bOff + dAlign16 + cOff], ubRaw1All[bOff + cOff], scaleVal,
                                                   chunk, static_cast<uint8_t>(oddRows), upP);
                                }
                            } else {
                                Adds<T, false>(ubDstAll[bOff + cOff], ubRaw0All[bOff + cOff], static_cast<T>(0.0f),
                                               chunk, static_cast<uint8_t>(evenRows), upP);
                                if (oddRows > 0U) {
                                    Adds<T, false>(ubDstAll[bOff + dAlign16 + cOff], ubRaw1All[bOff + cOff], static_cast<T>(0.0f),
                                                   chunk, static_cast<uint8_t>(oddRows), upP);
                                }
                            }
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE3>(ev);
                WaitFlag<HardEvent::V_MTE3>(ev);
                DataCopy(dstTensor[dstBaseOff], ubDstAll[bOff], padElemsPerTensor);
                if (splitVReady && tIdx == 1U) {
                    PipeBarrier<PIPE_MTE3>();
                    CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(hSlot == 0U ? HR_FLAG_PAD_READY_0 : HR_FLAG_PAD_READY_1);
                }
            }
        } else {
            LocalTensor<T> ubDst  = padScratch;
            LocalTensor<T> ubRaw0 = padScratch[planeElems];
            LocalTensor<T> ubRaw1 = padScratch[2U * planeElems];
#pragma clang loop unroll(disable)
            for (uint32_t tIdx = 0U; tIdx < 3U; ++tIdx) {
                if (tIdx > 0U) {
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                }
                GlobalTensor<T>& srcTensor = (tIdx == 0U) ? qGm : ((tIdx == 1U) ? kGm : vGm);
                GlobalTensor<T>& dstTensor = (tIdx == 0U) ? qPadWsGm : ((tIdx == 1U) ? kPadWsGm : vPadWsGm);
                if (myValidRows > 0U) {
#pragma clang loop unroll(disable)
                    for (uint32_t p = 0U; p < 2U && myValidRows > p; ++p) {
                        const uint32_t bBytes = (myValidRows - p) * rowBytes;
                        const uint8_t rPad = static_cast<uint8_t>((CeilAlignU(bBytes, 32U) - bBytes) / ELEM_BYTES);
                        DataCopyExtParams cpB{1U, bBytes, 0U, 0U, 0U};
                        DataCopyPadExtParams<T> padB{rPad != 0U, 0U, rPad, static_cast<T>(0.0f)};
                        DataCopyPad((p == 0U) ? ubRaw0 : ubRaw1, srcTensor[srcBaseOff + p * D], cpB, padB);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                Duplicate(ubDst, static_cast<T>(0.0f), padElemsPerTensor);
                if (myValidRows > 0U) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    PipeBarrier<PIPE_V>();
                    const bool doScale = (tIdx == 0U) && fuseScaleQ;
                    for (uint32_t cOff = 0U; cOff < D; cOff += VEC_ELEMS) {
                        const uint32_t chunk = (D - cOff < VEC_ELEMS) ? (D - cOff) : VEC_ELEMS;
                        if (doScale) {
                            Muls(ubDst[cOff], ubRaw0[cOff], scaleVal,
                                 chunk, static_cast<uint8_t>(evenRows), upP);
                            if (oddRows > 0U) {
                                Muls(ubDst[dAlign16 + cOff], ubRaw1[cOff], scaleVal,
                                     chunk, static_cast<uint8_t>(oddRows), upP);
                            }
                        } else {
                            Adds(ubDst[cOff], ubRaw0[cOff], static_cast<T>(0.0f),
                                 chunk, static_cast<uint8_t>(evenRows), upP);
                            if (oddRows > 0U) {
                                Adds(ubDst[dAlign16 + cOff], ubRaw1[cOff], static_cast<T>(0.0f),
                                     chunk, static_cast<uint8_t>(oddRows), upP);
                            }
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                DataCopy(dstTensor[dstBaseOff], ubDst, padElemsPerTensor);
                if (splitVReady && tIdx == 1U) {
                    PipeBarrier<PIPE_MTE3>();
                    CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(hSlot == 0U ? HR_FLAG_PAD_READY_0 : HR_FLAG_PAD_READY_1);
                }
            }
        }

        PipeBarrier<PIPE_MTE3>();
        if (splitVReady) {
            CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(hSlot == 0U ? HR_FLAG_O_READY_0 : HR_FLAG_O_READY_1);
        } else {
            CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(hSlot == 0U ? HR_FLAG_PAD_READY_0 : HR_FLAG_PAD_READY_1);
        }
        if (syncEnd) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
    }

    template <bool kAllowMask>
    static __aicore__ __attribute__((always_inline)) inline void HrSoftmaxStep(
        const HrStep& cur, uint32_t slot, uint32_t subId,
        uint32_t N, uint32_t S, uint32_t BrV, uint32_t isCausal, uint32_t hasMask,
        float scale, uint64_t maskBatchStride,
        uint32_t sSlotElems, uint32_t pSlotElems, uint32_t tmp64Cap,
        LocalTensor<float>& sUb, LocalTensor<float>& tmp64, LocalTensor<half>& pHalfUb,
        LocalTensor<float>& maskF32, LocalTensor<float>& blkMax, LocalTensor<float>& curInvSum,
        LocalTensor<float>& onesUb, LocalTensor<float>& brcbUb,
        LocalTensor<float>& negMaskUb, LocalTensor<float>& negPadUb,
        LocalTensor<uint8_t>& diagMaskUb, LocalTensor<uint8_t>& tailMaskUb,
        GlobalTensor<float>& sWsGm, GlobalTensor<T>& pWsGm, GlobalTensor<T>& mGm,
        bool& sUbVBusy, bool& sUbMte3Busy, bool& pHalfMte3VBusy,
        bool& pHalfMte3M2Busy, bool& pHalfVM2Busy, bool& maskVM2Busy) {
        const uint32_t curBc = cur.curBc;
        const uint32_t curStepBc = cur.qkBc;
        const uint32_t curSHalfElems = BrV * curStepBc;
        const uint8_t curBcBlk = static_cast<uint8_t>(curStepBc >> 3U);
        const uint32_t myQStart = cur.qStart + subId * BrV;
        const uint32_t myValidRows = (myQStart < S) ? ((S - myQStart < BrV) ? (S - myQStart) : BrV) : 0U;

        bool maskLoaded = false;
        if constexpr (kAllowMask) {
            if (hasMask != 0U && myValidRows > 0U) {
                const uint32_t b = cur.bh / N;
                const uint32_t mBytes = curBc * ELEM_BYTES;
                const uint32_t mSrcStrideBytes = (S - curBc) * ELEM_BYTES;
                const uint32_t mPadBytes = curStepBc * ELEM_BYTES;
                const uint16_t mDstGapBlk = static_cast<uint16_t>((mPadBytes - CeilAlignU(mBytes, 32U)) / 32U);
                const uint8_t mRightPad = static_cast<uint8_t>((CeilAlignU(mBytes, 32U) - mBytes) / ELEM_BYTES);
                DataCopyExtParams cpM{static_cast<uint16_t>(myValidRows), mBytes, mSrcStrideBytes, mDstGapBlk, 0U};
                DataCopyPadExtParams<T> padM{true, 0U, mRightPad, static_cast<T>(0.0f)};
                const uint64_t mOff = static_cast<uint64_t>(b) * maskBatchStride +
                                      static_cast<uint64_t>(myQStart) * S;
                if constexpr (std::is_same_v<T, half>) {
                    if (pHalfMte3M2Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                        pHalfMte3M2Busy = false;
                    }
                    if (pHalfVM2Busy) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = false;
                    }
                    DataCopyPad(pHalfUb, mGm[mOff], cpM, padM);
                } else {
                    if (maskVM2Busy) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        maskVM2Busy = false;
                    }
                    DataCopyPad(maskF32, mGm[mOff], cpM, padM);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                maskLoaded = true;
            }
        } else {
            (void)N;
            (void)hasMask;
            (void)maskBatchStride;
            (void)tmp64Cap;
            (void)maskF32;
            (void)mGm;
            (void)pHalfMte3M2Busy;
            (void)pHalfVM2Busy;
            (void)maskVM2Busy;
        }

        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(slot == 0U ? HR_FLAG_S_READY_0 : HR_FLAG_S_READY_1);
        if (sUbVBusy) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            sUbVBusy = false;
        }
        if (sUbMte3Busy) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            sUbMte3Busy = false;
        }
        DataCopy(sUb, sWsGm[slot * sSlotElems + subId * curSHalfElems], curSHalfElems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Muls64(sUb, sUb, scale, curSHalfElems);
        PipeBarrier<PIPE_V>();

        if constexpr (kAllowMask) {
            if (maskLoaded) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                const uint32_t maskElems64 = CeilAlignU(myValidRows * curStepBc, 64U);
                if constexpr (std::is_same_v<T, half>) {
                    for (uint32_t off = 0U; off < maskElems64; off += tmp64Cap) {
                        const uint32_t cnt = (maskElems64 - off < tmp64Cap) ? (maskElems64 - off) : tmp64Cap;
                        CastF16ToF32_64(tmp64, pHalfUb[off], cnt);
                        PipeBarrier<PIPE_V>();
                        Add64(sUb[off], sUb[off], tmp64, cnt);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    Add64(sUb, sUb, maskF32, maskElems64);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    maskVM2Busy = true;
                    PipeBarrier<PIPE_V>();
                }
                Maxs64(sUb, sUb, NEG_MASK_VAL, maskElems64);
                PipeBarrier<PIPE_V>();
            }
        }

        bool maskDirty = false;
        if (isCausal != 0U && (curBc - 1U > myQStart)) {
            for (uint32_t cOff = 0U; cOff < curStepBc; cOff += 64U) {
                if (cOff + 63U <= myQStart) {
                    continue;
                } else if (cOff >= myQStart + BrV) {
                    Duplicate(sUb[cOff], NEG_MASK_VAL, 64U, static_cast<uint8_t>(BrV), 1U, curBcBlk);
                } else {
                    const uint32_t rowBias = myQStart - cOff;
                    Select(sUb[cOff], diagMaskUb[rowBias * 8U], negMaskUb, sUb[cOff],
                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(BrV),
                           {1, 1, 1, curBcBlk, 0, curBcBlk});
                }
            }
            PipeBarrier<PIPE_V>();
            maskDirty = true;
        }

        if (curBc < curStepBc) {
            const uint32_t fullStrips = curBc >> 6U;
            const uint32_t remCols = curBc & 63U;
            if (remCols != 0U) {
                Select(sUb[fullStrips * 64U], tailMaskUb, negPadUb, sUb[fullStrips * 64U],
                       SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(BrV),
                       {1, 1, 1, curBcBlk, 0, curBcBlk});
            }
            const uint32_t zeroStart = (fullStrips + (remCols != 0U ? 1U : 0U)) * 64U;
            for (uint32_t cOff = zeroStart; cOff < curStepBc; cOff += 64U) {
                Duplicate(sUb[cOff], NEG_PAD_VAL, 64U, static_cast<uint8_t>(BrV), 1U, curBcBlk);
            }
            PipeBarrier<PIPE_V>();
            maskDirty = true;
        }
        if (maskDirty) {
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        }

        // Row-wise Block Max across {64, 128, 192, 256}
        if (curStepBc == 64U) {
            WholeReduceMax<float, false>(blkMax, sUb, 64, static_cast<int32_t>(BrV), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            Max<float, false>(tmp64, sUb, sUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, curBcBlk, curBcBlk});
            if (curStepBc == 256U) {
                LocalTensor<float> tmp64B = std::is_same_v<T, half>
                                          ? pHalfUb.template ReinterpretCast<float>()
                                          : tmp64[BrV * 64U];
                if constexpr (std::is_same_v<T, half>) {
                    if (pHalfMte3VBusy) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        pHalfMte3VBusy = false;
                    }
                }
                Max<float, false>(tmp64B, sUb[128], sUb[192], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, curBcBlk, curBcBlk});
                PipeBarrier<PIPE_V>();
                Max<float, false>(tmp64, tmp64, tmp64B, 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 8, 8});
            } else if (curStepBc == 192U) {
                PipeBarrier<PIPE_V>();
                Max<float, false>(tmp64, tmp64, sUb[128], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 8, curBcBlk});
            }
            PipeBarrier<PIPE_V>();
            WholeReduceMax<float, false>(blkMax, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        PipeBarrier<PIPE_V>();

        // Single-step exact Softmax: subtract blkMax directly (zero online cross-KV rescaling!)
        Brcb(brcbUb, blkMax, static_cast<uint8_t>(BrV / 8U), {1, 8});
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        const BinaryRepeatParams subP{1, 1, 0, curBcBlk, curBcBlk, 1};
        Sub<float, false>(sUb, sUb, brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
        if (curStepBc >= 128U) {
            Sub<float, false>(sUb[64], sUb[64], brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
        }
        if (curStepBc >= 192U) {
            Sub<float, false>(sUb[128], sUb[128], brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
        }
        if (curStepBc == 256U) {
            Sub<float, false>(sUb[192], sUb[192], brcbUb, 64U, static_cast<uint8_t>(BrV), subP);
        }
        PipeBarrier<PIPE_V>();

        if constexpr (std::is_same_v<T, half>) {
            Maxs64(sUb, sUb, -20.0f, curSHalfElems);
            PipeBarrier<PIPE_V>();
            if (pHalfMte3VBusy) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                pHalfMte3VBusy = false;
            }
            CastF32ToF16_64(pHalfUb, sUb, curSHalfElems);
            PipeBarrier<PIPE_V>();
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            Exp<half, false>(pHalfUb, pHalfUb, 128U, static_cast<uint8_t>(curSHalfElems >> 7U), {1, 1, 8, 8});

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(pWsGm[slot * pSlotElems + subId * curSHalfElems], pHalfUb, curSHalfElems);
            PipeBarrier<PIPE_MTE3>();
            CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            pHalfMte3VBusy = true;
            if constexpr (kAllowMask) {
                if (hasMask != 0U) {
                    if (pHalfMte3M2Busy) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    pHalfMte3M2Busy = true;
                }
            }

            if (curStepBc == 256U) {
                LocalTensor<half> sum128H = sUb.template ReinterpretCast<half>();
                const uint32_t f32HalfOff = BrV * 128U;
                PipeBarrier<PIPE_V>();
                Add<half, false>(sum128H, pHalfUb, pHalfUb[128], 128U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 16, 16});
                if constexpr (kAllowMask) {
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                }
                PipeBarrier<PIPE_V>();
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Cast<float, half, false>(sUb[f32HalfOff], sum128H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(BrV * 2U), {1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
                Add<float, false>(tmp64, sUb[f32HalfOff], sUb[f32HalfOff + 64U], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 16, 16});
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                sUbVBusy = true;
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float, false>(curInvSum, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8);
            } else if (curStepBc == 192U) {
                LocalTensor<half> sum64H = sUb.template ReinterpretCast<half>();
                const uint32_t strip2Off = BrV * 64U;
                PipeBarrier<PIPE_V>();
                SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Add<half, false>(sum64H, pHalfUb, pHalfUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 4, 12, 12});
                PipeBarrier<PIPE_V>();
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Cast<float, half, false>(tmp64, sum64H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(BrV), {1, 1, 8, 4});
                Cast<float, half, false>(sUb[strip2Off], pHalfUb[128], RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(BrV), {1, 1, 8, 12});
                if constexpr (kAllowMask) {
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                }
                PipeBarrier<PIPE_V>();
                Add<float, false>(tmp64, tmp64, sUb[strip2Off], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 8, 8});
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                sUbVBusy = true;
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float, false>(curInvSum, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8);
            } else if (curStepBc == 128U) {
                LocalTensor<half> sum64H = sUb.template ReinterpretCast<half>();
                PipeBarrier<PIPE_V>();
                SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Add<half, false>(sum64H, pHalfUb, pHalfUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 4, 8, 8});
                if constexpr (kAllowMask) {
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                }
                PipeBarrier<PIPE_V>();
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Cast<float, half, false>(tmp64, sum64H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(BrV), {1, 1, 8, 4});
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                sUbVBusy = true;
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float, false>(curInvSum, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8);
            } else {
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                PipeBarrier<PIPE_V>();
                CastF16ToF32_64(sUb, pHalfUb, curSHalfElems);
                if constexpr (kAllowMask) {
                    if (hasMask != 0U) {
                        if (pHalfVM2Busy) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        pHalfVM2Busy = true;
                    }
                }
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float, false>(curInvSum, sUb, 64, static_cast<int32_t>(BrV), 1, 1, 8);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                sUbVBusy = true;
            }
        } else {
            Exp64(sUb, sUb, curSHalfElems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(pWsGm[slot * pSlotElems + subId * curSHalfElems], sUb, curSHalfElems);
            PipeBarrier<PIPE_MTE3>();
            CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            sUbMte3Busy = true;

            PipeBarrier<PIPE_V>();
            if (curStepBc == 64U) {
                WholeReduceSum<float, false>(curInvSum, sUb, 64, static_cast<int32_t>(BrV), 1, 1, 8);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                sUbVBusy = true;
            } else {
                Add<float, false>(tmp64, sUb, sUb[64], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, curBcBlk, curBcBlk});
                if (curStepBc == 256U) {
                    LocalTensor<float> tmp64B = tmp64[BrV * 64U];
                    Add<float, false>(tmp64B, sUb[128], sUb[192], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, curBcBlk, curBcBlk});
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(tmp64, tmp64, tmp64B, 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 8, 8});
                } else if (curStepBc == 192U) {
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(tmp64, tmp64, sUb[128], 64U, static_cast<uint8_t>(BrV), {1, 1, 1, 8, 8, curBcBlk});
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                } else {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    sUbVBusy = true;
                }
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float, false>(curInvSum, tmp64, 64, static_cast<int32_t>(BrV), 1, 1, 8);
            }
        }

        // Precompute 1.0f / rowSum while AIC runs PV Mmad!
        PipeBarrier<PIPE_V>();
        Maxs<float, false>(curInvSum, curInvSum, 1.0e-30f, 64U, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Div<float, false>(curInvSum, onesUb, curInvSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
    }

    static __aicore__ __attribute__((always_inline)) inline void HrNormAndCopyOut(
        const HrStep& st, uint32_t slot, bool isFinalEpilogue,
        uint32_t subId, uint32_t S, uint32_t D, uint32_t BrV, uint32_t dAlign16,
        uint8_t dBlk, bool dAligned64, uint32_t oHalfElems, uint32_t oSlotElems, uint64_t headStride,
        uint32_t outRowBytes, uint16_t outSrcGapBlk, bool outAligned32,
        LocalTensor<float>& oF32, LocalTensor<half>& oHalf,
        LocalTensor<float>& invRowSum, LocalTensor<float>& brcbUb,
        GlobalTensor<T>& oWsGm, GlobalTensor<T>& oGm,
        bool& oOutMte3Busy) {
        const uint32_t myQStart = st.qStart + subId * BrV;
        const uint32_t myValidRows = (myQStart < S) ? ((S - myQStart < BrV) ? (S - myQStart) : BrV) : 0U;
        if (myValidRows == 0U) {
            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(slot == 0U ? HR_FLAG_O_READY_0 : HR_FLAG_O_READY_1);
            CrossCoreSetFlag<CC_MODE, PIPE_V>(slot == 0U ? HR_FLAG_O_FREE_0 : HR_FLAG_O_FREE_1);
            return;
        }

        PipeBarrier<PIPE_V>();
        Brcb(brcbUb, invRowSum, static_cast<uint8_t>(BrV / 8U), {1, 8});
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        if (oOutMte3Busy) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            oOutMte3Busy = false;
        }

        const uint32_t validOElems = myValidRows * dAlign16;
        const uint64_t wsOff = static_cast<uint64_t>(slot) * oSlotElems + static_cast<uint64_t>(subId) * oHalfElems;
        const uint64_t outOff = static_cast<uint64_t>(st.bh) * headStride + static_cast<uint64_t>(myQStart) * D;

        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(slot == 0U ? HR_FLAG_O_READY_0 : HR_FLAG_O_READY_1);
        if constexpr (std::is_same_v<T, half>) {
            const uint32_t castElems = CeilAlignU(validOElems, 64U);
            DataCopy(oHalf, oWsGm[wsOff], validOElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            CrossCoreSetFlag<CC_MODE, PIPE_V>(slot == 0U ? HR_FLAG_O_FREE_0 : HR_FLAG_O_FREE_1);

            CastF16ToF32_64(oF32, oHalf, castElems);
            PipeBarrier<PIPE_V>();
            MulColsByBrcb(oF32, brcbUb, myValidRows, dAlign16, dBlk, dAligned64);
            PipeBarrier<PIPE_V>();
            CastF32ToF16_64(oHalf, oF32, castElems);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            if (outAligned32) {
                DataCopy(oGm[outOff], oHalf, myValidRows * D);
            } else {
                DataCopyExtParams cpOut{static_cast<uint16_t>(myValidRows), outRowBytes, outSrcGapBlk, 0U, 0U};
                DataCopyPad(oGm[outOff], oHalf, cpOut);
            }
        } else {
            DataCopy(oF32, oWsGm[wsOff], validOElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            CrossCoreSetFlag<CC_MODE, PIPE_V>(slot == 0U ? HR_FLAG_O_FREE_0 : HR_FLAG_O_FREE_1);

            MulColsByBrcb(oF32, brcbUb, myValidRows, dAlign16, dBlk, dAligned64);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            if (outAligned32) {
                DataCopy(oGm[outOff], oF32, myValidRows * D);
            } else {
                DataCopyExtParams cpOut{static_cast<uint16_t>(myValidRows), outRowBytes, outSrcGapBlk, 0U, 0U};
                DataCopyPad(oGm[outOff], oF32, cpOut);
            }
        }

        if (!isFinalEpilogue) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            oOutMte3Busy = true;
        }
    }

    // ------------------------------------------------------------------------
    // AIV Sub-Engine 2 (noinline, 4 args, 0 stack): Head-Resident Softmax + Fused Norm
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((noinline)) void RunAivHeadResident(
        GM_ADDR maskAddr, GM_ADDR outAddr, GM_ADDR wsAddr,
        const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t subId = static_cast<uint32_t>(get_subblockid());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t Bc = td->Bc;
        const uint32_t BrV = Br >> 1U;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t isCausal = td->isCausal;
        const uint32_t hasMask = td->hasMask;
        const float scale = td->scale;
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const uint64_t maskBatchStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(S);

        HrStep cur = LoadHrStep(0U, coreIdx, usedCores, numHeads, numQBlocks, S, Br, isCausal, hasMask);
        if (!cur.valid) {
            return;
        }

        GlobalTensor<T> mGm, oGm;
        if (hasMask != 0U) {
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(maskAddr));
        }
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t pSlotBytes = td->pSlotBytes;
        const uint32_t oSlotBytes = td->oSlotBytes;
        const uint32_t sSlotElems = sSlotBytes >> 2U;
        const uint32_t pSlotElems = pSlotBytes / ELEM_BYTES;
        const uint32_t oSlotElems = oSlotBytes / ELEM_BYTES;
        GM_ADDR sWsBase = wsAddr + wsBase;
        GM_ADDR pWsBase = sWsBase + 2ULL * sSlotBytes;
        GM_ADDR oWsBase = pWsBase + 2ULL * pSlotBytes;

        GlobalTensor<float> sWsGm;
        GlobalTensor<T> pWsGm, oWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sWsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pWsBase));
        oWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oWsBase));

        const uint32_t sHalfElems = BrV * Bc;
        const uint32_t oHalfElems = BrV * dAlign16;
        const uint32_t tmp64Cap = BrV * 64U;
        const uint32_t tmpAllocElems = (!std::is_same_v<T, half> && Bc == 256U) ? (2U * tmp64Cap) : tmp64Cap;

        uint32_t ubOff = 0U;
        LocalTensor<float> brcbUb       = AllocUbPhase<float>(ubOff, 512U, 1U);
        LocalTensor<float> rowSum0      = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> rowSum1      = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> blkMax       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> onesUb       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> negMaskUb    = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> negPadUb     = AllocUb256<float>(ubOff, 64U);
        LocalTensor<uint8_t> diagMaskUb = AllocUb256<uint8_t>(ubOff, 512U);
        LocalTensor<uint8_t> tailMaskUb = AllocUb256<uint8_t>(ubOff, 512U);

        LocalTensor<float> sUb     = AllocUbPhase<float>(ubOff, sHalfElems, 0U);
        LocalTensor<float> tmp64   = AllocUbPhase<float>(ubOff, tmpAllocElems, 1U);
        LocalTensor<half>  pHalfUb = std::is_same_v<T, half>
                                   ? AllocUbPhase<half>(ubOff, sHalfElems, 1U)
                                   : LocalTensor<half>(TPosition::VECCALC, 0U, 128U);
        LocalTensor<float> maskF32 = (!std::is_same_v<T, half> && hasMask != 0U)
                                   ? AllocUbPhase<float>(ubOff, sHalfElems, 1U)
                                   : LocalTensor<float>(TPosition::VECCALC, 0U, 64U);
        LocalTensor<float> oF32    = AllocUbPhase<float>(ubOff, oHalfElems, 0U);
        LocalTensor<half>  oHalf   = std::is_same_v<T, half>
                                   ? AllocUbPhase<half>(ubOff, oHalfElems, 1U)
                                   : LocalTensor<half>(TPosition::VECCALC, 0U, 128U);

        SetMaskNorm();
        const uint32_t remIn64 = S & 63U;
        if (isCausal != 0U) {
            LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
            for (uint32_t r = 0U; r < 63U; ++r) {
                dU64.SetValue(r, ~((1ULL << (r + 1U)) - 1ULL));
            }
            dU64.SetValue(63U, 0ULL);
        }
        if (remIn64 != 0U) {
            LocalTensor<uint64_t> tU64 = tailMaskUb.ReinterpretCast<uint64_t>();
            const uint64_t tMask = ~((1ULL << remIn64) - 1ULL);
            for (uint32_t r = 0U; r < BrV; ++r) {
                tU64.SetValue(r, tMask);
            }
        }
        if (isCausal != 0U || remIn64 != 0U) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        Duplicate(onesUb, 1.0f, 64U);
        if (isCausal != 0U) Duplicate(negMaskUb, NEG_MASK_VAL, 64U);
        if (remIn64 != 0U)  Duplicate(negPadUb, NEG_PAD_VAL, 64U);
        if (hasMask != 0U) {
            if constexpr (std::is_same_v<T, half>) {
                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                Duplicate<half, false>(pHalfUb, static_cast<half>(0.0f), 128U, static_cast<uint8_t>(sHalfElems >> 7U), 1U, 8U);
            } else {
                SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Duplicate<float, false>(maskF32, 0.0f, 64U, static_cast<uint8_t>(sHalfElems >> 6U), 1U, 8U);
            }
        }
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        const uint8_t dBlk = static_cast<uint8_t>(dAlign16 >> 3U);
        const bool dAligned64 = ((dAlign16 & 63U) == 0U);
        const uint32_t outRowBytes = D * ELEM_BYTES;
        const uint32_t outPadBytes = dAlign16 * ELEM_BYTES;
        const uint16_t outSrcGapBlk = static_cast<uint16_t>((outPadBytes - CeilAlignU(outRowBytes, 32U)) / 32U);
        const bool outAligned32 = ((outRowBytes & 31U) == 0U) && (D == dAlign16);

        bool sUbVBusy = false;
        bool sUbMte3Busy = false;
        bool pHalfMte3VBusy = false;
        bool pHalfMte3M2Busy = false;
        bool pHalfVM2Busy = false;
        bool maskVM2Busy = false;
        bool oOutMte3Busy = false;

        HrStep prev{};
        uint32_t prevSlot = 0U;
        uint32_t totalSteps = 0U;

        for (uint32_t step = 0U; cur.valid; ++step) {
            totalSteps = step + 1U;
            const uint32_t slot = step & 1U;
            HrStep nxt = LoadHrStep(step + 1U, coreIdx, usedCores, numHeads, numQBlocks, S, Br, isCausal, hasMask);
            LocalTensor<float>& curInvSum = (slot == 0U) ? rowSum0 : rowSum1;

            HrSoftmaxStep<true>(cur, slot, subId, N, S, BrV, isCausal, hasMask, scale, maskBatchStride,
                                sSlotElems, pSlotElems, tmp64Cap, sUb, tmp64, pHalfUb, maskF32,
                                blkMax, curInvSum, onesUb, brcbUb, negMaskUb, negPadUb,
                                diagMaskUb, tailMaskUb, sWsGm, pWsGm, mGm,
                                sUbVBusy, sUbMte3Busy, pHalfMte3VBusy, pHalfMte3M2Busy, pHalfVM2Busy, maskVM2Busy);

            if (step > 0U) {
                LocalTensor<float>& prevInvSum = (prevSlot == 0U) ? rowSum0 : rowSum1;
                HrNormAndCopyOut(prev, prevSlot, false, subId, S, D, BrV, dAlign16,
                                 dBlk, dAligned64, oHalfElems, oSlotElems, headStride,
                                 outRowBytes, outSrcGapBlk, outAligned32,
                                 oF32, oHalf, prevInvSum, brcbUb, oWsGm, oGm, oOutMte3Busy);
            }

            prev = cur;
            prevSlot = slot;
            cur = nxt;
        }

        if (totalSteps > 0U) {
            LocalTensor<float>& lastInvSum = (prevSlot == 0U) ? rowSum0 : rowSum1;
            HrNormAndCopyOut(prev, prevSlot, true, subId, S, D, BrV, dAlign16,
                             dBlk, dAligned64, oHalfElems, oSlotElems, headStride,
                             outRowBytes, outSrcGapBlk, outAligned32,
                             oF32, oHalf, lastInvSum, brcbUb, oWsGm, oGm, oOutMte3Busy);
        }

        if (sUbVBusy)        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if (sUbMte3Busy)     WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (pHalfMte3VBusy)  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (pHalfMte3M2Busy) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        if (pHalfVM2Busy)    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        if (maskVM2Busy)     WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        if (oOutMte3Busy) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    // Zero-stack (6 register args) noinline FP16 head pre-pad helpers so RunAivHeadResidentPad stays < 10 KiB I-cache!
    static constexpr uint32_t HR_FP16_OFF_PAD_BIG   = 6144U;
    static constexpr uint32_t HR_FP16_PAD_BIG_BYTES = 174080U;

    static __aicore__ __attribute__((noinline, aligned(128))) void PadHeadQKVFp16NoInline(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR wsAddr, const FlashAttentionTilingData* td, uint64_t bhSlotPacked) {
        if constexpr (std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t subId = static_cast<uint32_t>(get_subblockid());
            const uint32_t bh = static_cast<uint32_t>(bhSlotPacked & 0xFFFFFFFFULL);
            const uint32_t hSlot = static_cast<uint32_t>((bhSlotPacked >> 32U) & 1ULL);
            const bool fusedDisjoint = (((bhSlotPacked >> 33U) & 1ULL) != 0ULL);
            const bool waitMte3V = (((bhSlotPacked >> 34U) & 1ULL) != 0ULL);
            const uint32_t S = td->S;
            const uint32_t D = td->D;
            const uint32_t dAlign16 = td->dAlign16;
            const float scale = td->scale;
            const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
            const uint32_t padTensorBytes = td->padTensorBytes;
            const uint32_t padTensorElems = padTensorBytes >> 1U;
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            GM_ADDR qPadBase = wsAddr + wsBase + 2ULL * td->sSlotBytes;
            GM_ADDR kPadBase = qPadBase + 2ULL * padTensorBytes;
            GM_ADDR vPadBase = kPadBase + 2ULL * padTensorBytes;

            GlobalTensor<half> qGm, kGm, vGm, qPadWsGm, kPadWsGm, vPadWsGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr));
            qPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qPadBase));
            kPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kPadBase));
            vPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vPadBase));

            const uint32_t sPad16 = CeilAlignU(S, 16U);
            const uint32_t planeElems = CeilAlignU((sPad16 >> 1U) * dAlign16 + 128U, 128U);
            const uint32_t scratchCap = fusedDisjoint ? 140800U : HR_FP16_PAD_BIG_BYTES;
            const bool syncEnd = (!fusedDisjoint) || (3U * planeElems * 2U > 47104U) || (9U * planeElems * 2U > scratchCap);
            LocalTensor<half> padBigScratch(TPosition::VECCALC, HR_FP16_OFF_PAD_BIG, scratchCap >> 1U);
            const bool fuseScaleQ = (scale >= 0.05f) && (scale <= 4.0f);
            PadHeadQKVToWs(bh, hSlot, subId, S, D, dAlign16, headStride,
                           padTensorElems, scratchCap, syncEnd, padBigScratch,
                           qGm, kGm, vGm, qPadWsGm, kPadWsGm, vPadWsGm, fuseScaleQ, static_cast<half>(scale),
                           fusedDisjoint, waitMte3V);
        }
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void PadTailHeadsSharedFp16NoInline(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR wsAddr, const FlashAttentionTilingData* td, uint64_t fullRemPacked) {
        if constexpr (std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t subId = static_cast<uint32_t>(get_subblockid());
            const uint32_t usedCores = td->usedCores;
            const uint32_t fullHeads = static_cast<uint32_t>(fullRemPacked & 0xFFFFFFFFULL);
            const uint32_t remHeads = static_cast<uint32_t>(fullRemPacked >> 32U);
            const uint32_t S = td->S;
            const uint32_t D = td->D;
            const uint32_t dAlign16 = td->dAlign16;
            const float scale = td->scale;
            const bool fuseScaleQ = (scale >= 0.05f) && (scale <= 4.0f);
            const half scaleH = static_cast<half>(scale);
            const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
            const uint32_t padTensorElems = td->padTensorBytes >> 1U;
            const uint32_t outRowBytes = D * 2U;

            GlobalTensor<half> qGm, kGm, vGm, sharedPadGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr));
            sharedPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
                wsAddr + static_cast<uint64_t>(usedCores) * td->perCoreWsBytes));

            LocalTensor<half> padBigScratch(TPosition::VECCALC, HR_FP16_OFF_PAD_BIG, HR_FP16_PAD_BIG_BYTES >> 1U);
            const uint32_t sPad16 = CeilAlignU(S, 16U);
            const uint32_t halfRows = sPad16 >> 1U;
            const uint32_t padElemsHalf = halfRows * dAlign16;
            const uint32_t planeElems = CeilAlignU(padElemsHalf + 128U, 128U);
            const uint8_t pairSrcBlks = static_cast<uint8_t>((2U * outRowBytes) >> 5U);
            const uint8_t pairDstBlks = static_cast<uint8_t>((2U * dAlign16 * 2U) >> 5U);
            const UnaryRepeatParams upP{1, 1, pairDstBlks, pairSrcBlks};
            LocalTensor<half> ubDst  = padBigScratch;
            LocalTensor<half> ubRaw0 = padBigScratch[planeElems];
            LocalTensor<half> ubRaw1 = padBigScratch[2U * planeElems];

            const uint32_t aivId = coreIdx * 2U + subId;
            const uint32_t totalAivs = usedCores * 2U;
            const uint32_t totalJobs = remHeads * 6U;
            bool jobMte3Busy = false;
#pragma clang loop unroll(disable)
            for (uint32_t job = aivId; job < totalJobs; job += totalAivs) {
                if (jobMte3Busy) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    jobMte3Busy = false;
                }
                const uint32_t ti = job / 6U;
                const uint32_t rem = job - ti * 6U;
                const uint32_t tIdx = rem >> 1U;
                const uint32_t halfIdx = rem & 1U;
                const uint32_t bh = fullHeads + ti;
                const uint32_t myRowStart = halfIdx * halfRows;
                const uint32_t myValidRows = (myRowStart < S)
                                           ? ((S - myRowStart < halfRows) ? (S - myRowStart) : halfRows) : 0U;
                const uint32_t evenRows = (myValidRows + 1U) >> 1U;
                const uint32_t oddRows = myValidRows >> 1U;
                GlobalTensor<half>& srcTensor = (tIdx == 0U) ? qGm : ((tIdx == 1U) ? kGm : vGm);
                const uint64_t srcOff = static_cast<uint64_t>(bh) * headStride +
                                        static_cast<uint64_t>(myRowStart) * D;
                const uint64_t dstOff = static_cast<uint64_t>(3U * ti + tIdx) * padTensorElems +
                                        static_cast<uint64_t>(myRowStart) * dAlign16;
                if (myValidRows > 0U) {
#pragma clang loop unroll(disable)
                    for (uint32_t p = 0U; p < 2U && myValidRows > p; ++p) {
                        const uint32_t bBytes = (myValidRows - p) * outRowBytes;
                        const uint8_t rPad = static_cast<uint8_t>((CeilAlignU(bBytes, 32U) - bBytes) >> 1U);
                        DataCopyExtParams cpB{1U, bBytes, 0U, 0U, 0U};
                        DataCopyPadExtParams<half> padB{rPad != 0U, 0U, rPad, static_cast<half>(0.0f)};
                        DataCopyPad((p == 0U) ? ubRaw0 : ubRaw1, srcTensor[srcOff + p * D], cpB, padB);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                Duplicate(ubDst, static_cast<half>(0.0f), padElemsHalf);
                if (myValidRows > 0U) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    PipeBarrier<PIPE_V>();
                    const bool doScale = (tIdx == 0U) && fuseScaleQ;
                    for (uint32_t cOff = 0U; cOff < D; cOff += 128U) {
                        const uint32_t chunk = (D - cOff < 128U) ? (D - cOff) : 128U;
                        if (doScale) {
                            Muls(ubDst[cOff], ubRaw0[cOff], scaleH, chunk, static_cast<uint8_t>(evenRows), upP);
                            if (oddRows > 0U) {
                                Muls(ubDst[dAlign16 + cOff], ubRaw1[cOff], scaleH, chunk, static_cast<uint8_t>(oddRows), upP);
                            }
                        } else {
                            Adds(ubDst[cOff], ubRaw0[cOff], static_cast<half>(0.0f), chunk, static_cast<uint8_t>(evenRows), upP);
                            if (oddRows > 0U) {
                                Adds(ubDst[dAlign16 + cOff], ubRaw1[cOff], static_cast<half>(0.0f), chunk, static_cast<uint8_t>(oddRows), upP);
                            }
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                DataCopy(sharedPadGm[dstOff], ubDst, padElemsHalf);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                jobMte3Busy = true;
            }
            if (jobMte3Busy) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            }
            PipeBarrier<PIPE_MTE3>();
        }
    }

    // ------------------------------------------------------------------------
    // AIV Sub-Engine 3 (noinline, 0 stack): Head-Resident + Per-Head 2D Pre-Pad
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAivHeadResidentPad(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        AscendC::ICachePreLoad(int64_t(4));
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t subId = static_cast<uint32_t>(get_subblockid());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t Bc = td->Bc;
        const uint32_t BrV = Br >> 1U;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t isCausal = td->isCausal;
        const float scale = td->scale;
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);

        const uint32_t fullWaves = numHeads / usedCores;
        const uint32_t fullHeads = fullWaves * usedCores;
        const uint32_t remHeads = numHeads - fullHeads;
        const bool usePhase2Tail = std::is_same_v<T, half> && (fullWaves > 0U) && (remHeads > 0U) && (numQBlocks > 1U);
        const uint32_t p1HeadLimit = usePhase2Tail ? fullHeads : numHeads;

        HrStep cur = LoadHrStep(0U, coreIdx, usedCores, p1HeadLimit, numQBlocks, S, Br, isCausal, 0U);
        if (!cur.valid) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm, oGm, dummyMGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t pSlotBytes = td->pSlotBytes;
        const uint32_t oSlotBytes = td->oSlotBytes;
        const uint32_t padTensorBytes = td->padTensorBytes;
        const uint32_t pSlotElems = pSlotBytes / ELEM_BYTES;
        const uint32_t oSlotElems = oSlotBytes / ELEM_BYTES;
        const uint32_t padTensorElems = padTensorBytes / ELEM_BYTES;
        GM_ADDR sWsBase = wsAddr + wsBase;
        GM_ADDR pWsBase = std::is_same_v<T, half> ? sWsBase : (sWsBase + 2ULL * sSlotBytes);
        GM_ADDR oWsBase = std::is_same_v<T, half> ? (sWsBase + 2ULL * sSlotBytes) : (pWsBase + 2ULL * pSlotBytes);
        GM_ADDR qPadBase = oWsBase + 2ULL * oSlotBytes;
        GM_ADDR kPadBase = qPadBase + 2ULL * padTensorBytes;
        GM_ADDR vPadBase = kPadBase + 2ULL * padTensorBytes;

        GlobalTensor<T> pWsGm, oWsGm, qPadWsGm, kPadWsGm, vPadWsGm, sharedPadGm;
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pWsBase));
        oWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oWsBase));
        qPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qPadBase));
        kPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kPadBase));
        vPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vPadBase));
        if (usePhase2Tail) {
            sharedPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
                wsAddr + static_cast<uint64_t>(usedCores) * td->perCoreWsBytes));
        }

        const uint32_t oHalfElems = BrV * dAlign16;
        const uint32_t outRowBytes = D * ELEM_BYTES;
        const uint32_t outPadBytes = dAlign16 * ELEM_BYTES;
        const uint16_t outSrcGapBlk = static_cast<uint16_t>((outPadBytes - CeilAlignU(outRowBytes, 32U)) / 32U);
        const bool outAligned32 = ((outRowBytes & 31U) == 0U) && (D == dAlign16);

        if constexpr (std::is_same_v<T, half>) {
            // Bank-group-separated (mod 512B phase 0 vs 256) UB layout (Peak = 180,224 B < 187,392 B, 0 bank-group conflicts)
            constexpr uint32_t OFF_DIAG_MASK =     0U; //  1024 B (u8*1024, 16B/row), group 0
            constexpr uint32_t OFF_TAIL_MASK =  1024U; //  1024 B (u8*1024, 16B/row), group 0
            constexpr uint32_t OFF_ROW_MAX   =  2048U; //   256 B (f16*128), group 0
            constexpr uint32_t OFF_ROW_SUM   =  2304U; //   256 B (f32*64), group 8
            constexpr uint32_t OFF_ROW_INV   =  2560U; //   256 B (f16*128), group 0
            constexpr uint32_t OFF_ONES      =  2816U; //   256 B (f32*64), group 8
            constexpr uint32_t OFF_NEG_MASK  =  3072U; //   256 B (f16*128), group 0
            constexpr uint32_t OFF_NEG_PAD   =  3328U; //   256 B (f16*128), group 8
            constexpr uint32_t OFF_BRCB_F16  =  3840U; //  2048 B (f16*1024), group 8 (anti-phase w/ sUb!)
            constexpr uint32_t OFF_PAD_BIG   =  6144U; // 174080 B (170 KiB, ends 180,224 B), group 0
            constexpr uint32_t PAD_BIG_BYTES = 174080U;
            constexpr uint32_t OFF_S_UB_0    =  6144U; //  32768 B (f16*16384), group 0
            constexpr uint32_t OFF_S_UB_1    = 38912U; //  32768 B (f16*16384), group 0
            constexpr uint32_t OFF_TMP0      =  71680U; //  16384 B (f32*4096 / f16*8192), group 0
            constexpr uint32_t OFF_TMP1      =  88320U; //  16384 B (f32*4096 / f16*8192), group 8 (anti-phase w/ tmp0!)
            constexpr uint32_t OFF_BRCB_G0   = 104960U; //   2048 B (f16*1024), group 0 (anti-phase w/ odd rows of sUb!)

            const uint32_t sSlotElems = sSlotBytes >> 1U;
            GlobalTensor<half> sWsHalfGm;
            sWsHalfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sWsBase));

            LocalTensor<half>    padBigScratch(TPosition::VECCALC, OFF_PAD_BIG, PAD_BIG_BYTES >> 1U);
            LocalTensor<half>    sUb0(TPosition::VECCALC, OFF_S_UB_0, 16384U);
            LocalTensor<half>    sUb1(TPosition::VECCALC, OFF_S_UB_1, 16384U);
            LocalTensor<float>   tmp0(TPosition::VECCALC, OFF_TMP0, 4096U);
            LocalTensor<float>   tmp1(TPosition::VECCALC, OFF_TMP1, 4096U);
            LocalTensor<half>    tmp0H(TPosition::VECCALC, OFF_TMP0, 8192U);
            LocalTensor<half>    tmp1H(TPosition::VECCALC, OFF_TMP1, 8192U);
            LocalTensor<half>    brcbF16(TPosition::VECCALC, OFF_BRCB_F16, 1024U);
            LocalTensor<half>    brcbF16G0(TPosition::VECCALC, OFF_BRCB_G0, 1024U);
            LocalTensor<uint8_t> diagMaskUb(TPosition::VECCALC, OFF_DIAG_MASK, 1024U);
            LocalTensor<uint8_t> tailMaskUb(TPosition::VECCALC, OFF_TAIL_MASK, 1024U);
            LocalTensor<half>    rowInvH(TPosition::VECCALC, OFF_ROW_INV, 128U);
            LocalTensor<half>    rowMaxH(TPosition::VECCALC, OFF_ROW_MAX, 128U);
            LocalTensor<float>   rowSum(TPosition::VECCALC, OFF_ROW_SUM, 64U);
            LocalTensor<float>   onesUb(TPosition::VECCALC, OFF_ONES, 64U);
            LocalTensor<half>    negMaskUb(TPosition::VECCALC, OFF_NEG_MASK, 128U);
            LocalTensor<half>    negPadUb(TPosition::VECCALC, OFF_NEG_PAD, 128U);

            // Fuse Q * scale into PadHeadQKVToWs when scale is in normal FP16 range (0 extra vector cycles!)
            const bool fuseScaleQ = (scale >= 0.05f) && (scale <= 4.0f);
            const half scaleH = static_cast<half>(scale);
            const half negMaskH = static_cast<half>(NEG_MASK_VAL_H);
            const half negPadH = static_cast<half>(NEG_PAD_VAL_H);
            const uint32_t remIn64 = S & 63U;

            // Prologue FIRST: Pre-pad Head 0 into hSlot=0 immediately so AIC starts BMM1(0),
            // then for Br>=128 (#07) hide diagMaskUb/tailMaskUb setup + 2-head lookahead Pre-pad(Head 1 -> hSlot=1) under AIC BMM1(h0)!
            const bool useLookaheadPad = (numQBlocks >= 2U) && (Br >= 128U);
            PadHeadQKVFp16NoInline(qAddr, kAddr, vAddr, wsAddr, td, static_cast<uint64_t>(cur.bh));

            SetMaskNorm();
            Duplicate(onesUb, 1.0f, 64U);
            if (isCausal != 0U) {
                Duplicate(negMaskUb, negMaskH, 128U);
                LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
                for (uint32_t r = 0U; r < 63U; ++r) {
                    dU64.SetValue(2U * r, ~((1ULL << (r + 1U)) - 1ULL));
                    dU64.SetValue(2U * r + 1U, 0ULL);
                }
                dU64.SetValue(126U, 0ULL);
                dU64.SetValue(127U, 0ULL);
            }
            if (remIn64 != 0U) {
                Duplicate(negPadUb, negPadH, 128U);
                LocalTensor<uint64_t> tU64 = tailMaskUb.ReinterpretCast<uint64_t>();
                const uint64_t tMask = ~((1ULL << remIn64) - 1ULL);
                for (uint32_t r = 0U; r < BrV; ++r) {
                    tU64.SetValue(2U * r, tMask);
                    tU64.SetValue(2U * r + 1U, 0ULL);
                }
            }
            if (isCausal != 0U || remIn64 != 0U) {
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();
            if (useLookaheadPad && (coreIdx + usedCores < p1HeadLimit)) {
                const uint64_t h1Packed = static_cast<uint64_t>(coreIdx + usedCores) | (1ULL << 32U);
                PadHeadQKVFp16NoInline(qAddr, kAddr, vAddr, wsAddr, td, h1Packed);
            }

            const uint32_t numExecPhases = usePhase2Tail ? 2U : 1U;
#pragma clang loop unroll(disable)
            for (uint32_t execPhase = 0U; execPhase < numExecPhases; ++execPhase) {
                if (execPhase == 1U) {
                    // Collaboratively pre-pad ALL remHeads tail heads across 2*usedCores AIVs in parallel with AIC's
                    // final Phase-1 PV + Fixpipe(oGm), then meet AIC at 1 single SyncAll<false>()!
                    const uint64_t fullRemPacked = static_cast<uint64_t>(fullHeads) | (static_cast<uint64_t>(remHeads) << 32U);
                    PadTailHeadsSharedFp16NoInline(qAddr, kAddr, vAddr, wsAddr, td, fullRemPacked);
                    SyncAll<false>();

                    cur = LoadHrPhase2Step(0U, coreIdx, usedCores, fullHeads, remHeads, numQBlocks, S, Br, isCausal);
                    if (!cur.valid) {
                        break;
                    }
                }

                bool sUbMte3Busy[2] = {false, false};
                for (uint32_t step = 0U; cur.valid; ++step) {
                    const uint32_t slot = step & 1U;
                    const TEventID sEv = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    LocalTensor<half>& sUb = (slot == 0U) ? sUb0 : sUb1;
                    HrStep nxt = (execPhase == 0U)
                        ? LoadHrStep(step + 1U, coreIdx, usedCores, p1HeadLimit, numQBlocks, S, Br, isCausal, 0U)
                        : LoadHrPhase2Step(cur.hIdx + 1U, coreIdx, usedCores, fullHeads, remHeads, numQBlocks, S, Br, isCausal);

                    const uint32_t curBc = cur.curBc;
                    const uint32_t curStepBc = cur.qkBc;
                    // Balance partial tail Q-blocks (e.g., curBr=64 with Br=128) across BOTH AIVs (32+32 instead of 64+0!)
                    const uint32_t curBrV = (cur.curBr <= BrV) ? CeilAlignU((cur.curBr + 1U) >> 1U, 8U) : BrV;
                    const uint32_t curSHalfElems = curBrV * curStepBc;
                    const uint8_t curBcBlkH = static_cast<uint8_t>(curStepBc >> 4U);
                    const uint32_t num128 = curStepBc >> 7U;
                    const bool hasOdd64 = ((curStepBc & 64U) != 0U);
                    const uint32_t myQStart = cur.qStart + subId * curBrV;
                    const uint32_t myValidRows = (myQStart < S) ? ((S - myQStart < curBrV) ? (S - myQStart) : curBrV) : 0U;

                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(slot == 0U ? HR_FLAG_S_READY_0 : HR_FLAG_S_READY_1);
                    if (myValidRows > 0U) {
                        if (sUbMte3Busy[slot]) {
                            WaitFlag<HardEvent::MTE3_MTE2>(sEv);
                            sUbMte3Busy[slot] = false;
                        }
                        DataCopy(sUb, sWsHalfGm[slot * sSlotElems + subId * curSHalfElems], curSHalfElems);
                        SetFlag<HardEvent::MTE2_V>(sEv);
                        WaitFlag<HardEvent::MTE2_V>(sEv);

                        if (!fuseScaleQ) {
                            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                            Muls<half, false>(sUb, sUb, scaleH, 128U, static_cast<uint8_t>(curSHalfElems >> 7U), {1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();
                        }

                        if (isCausal != 0U && (curBc - 1U > myQStart)) {
                            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            for (uint32_t cOff = (myQStart & ~63U); cOff < curStepBc; cOff += 64U) {
                                if (cOff >= myQStart + curBrV) {
                                    Duplicate<half, false>(sUb[cOff], negMaskH, 64U, static_cast<uint8_t>(curBrV), 1U, curBcBlkH);
                                } else if (cOff <= myQStart) {
                                    const uint32_t rowBias = myQStart - cOff;
                                    const uint32_t diagRows = (64U - rowBias < curBrV) ? (64U - rowBias) : curBrV;
                                    Select(sUb[cOff], diagMaskUb[rowBias * 16U], negMaskUb, sUb[cOff],
                                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(diagRows),
                                           {1, 1, 1, curBcBlkH, 0, curBcBlkH});
                                } else {
                                    const uint32_t fullMaskRows = cOff - myQStart;
                                    Duplicate<half, false>(sUb[cOff], negMaskH, 64U, static_cast<uint8_t>(fullMaskRows), 1U, curBcBlkH);
                                    const uint32_t remRows = curBrV - fullMaskRows;
                                    Select(sUb[fullMaskRows * curStepBc + cOff], diagMaskUb, negMaskUb,
                                           sUb[fullMaskRows * curStepBc + cOff],
                                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(remRows),
                                           {1, 1, 1, curBcBlkH, 0, curBcBlkH});
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }

                        if (curBc < curStepBc) {
                            const uint32_t fullStrips = curBc >> 6U;
                            const uint32_t remCols = curBc & 63U;
                            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            if (remCols != 0U) {
                                Select(sUb[fullStrips * 64U], tailMaskUb, negPadUb, sUb[fullStrips * 64U],
                                       SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(curBrV),
                                       {1, 1, 1, curBcBlkH, 0, curBcBlkH});
                            }
                            const uint32_t zeroStart = (fullStrips + (remCols != 0U ? 1U : 0U)) * 64U;
                            for (uint32_t cOff = zeroStart; cOff < curStepBc; cOff += 64U) {
                                Duplicate<half, false>(sUb[cOff], negPadH, 64U, static_cast<uint8_t>(curBrV), 1U, curBcBlkH);
                            }
                            PipeBarrier<PIPE_V>();
                        }

                        FlashAttentionFullS<half>::TreeFoldMaxFp16(rowMaxH, sUb, tmp0H, tmp1H, curBrV, curStepBc, curBcBlkH);
                        PipeBarrier<PIPE_V>();
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbF16.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()),
                              1U, 8U, static_cast<uint8_t>(curBrV >> 3U));
                        if (curStepBc == 128U) {
                            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbF16G0.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()),
                                  1U, 8U, static_cast<uint8_t>(curBrV >> 3U));
                        }
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        PipeBarrier<PIPE_V>();

                        const BinaryRepeatParams rowP{1, 1, 0, curBcBlkH, curBcBlkH, 1};
                        if (curStepBc == 128U) {
                            // Anti-phase even/odd row Sub: even rows (g0) vs brcbF16 (g8), odd rows (g8) vs brcbF16G0 (g0..1)!
                            Sub<half, false>(sUb, sUb, brcbF16, 128U, static_cast<uint8_t>(curBrV >> 1U), {1, 1, 0, 16, 16, 2});
                            Sub<half, false>(sUb[128U], sUb[128U], brcbF16G0[16U], 128U, static_cast<uint8_t>(curBrV >> 1U), {1, 1, 0, 16, 16, 2});
                        } else {
                            for (uint32_t cOff = 0U; cOff < num128 * 128U; cOff += 128U) {
                                Sub<half, false>(sUb[cOff], sUb[cOff], brcbF16, 128U, static_cast<uint8_t>(curBrV), rowP);
                            }
                            if (hasOdd64) {
                                SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                                Sub<half, false>(sUb[num128 * 128U], sUb[num128 * 128U], brcbF16,
                                                 64U, static_cast<uint8_t>(curBrV), rowP);
                                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                            }
                        }
                        PipeBarrier<PIPE_V>();

                        Exp<half, false>(sUb, sUb, 128U, static_cast<uint8_t>(curSHalfElems >> 7U), {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        // FP16-first row-major fold -> single contiguous FP16->FP32 Cast -> 2-stage BlockReduceSum (9x faster!)
                        if (curStepBc == 64U) {
                            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Cast<float, half, false>(tmp1, sUb, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(curBrV), {1, 1, 8, 4});
                            PipeBarrier<PIPE_V>();
                            FlashAttentionFullS<half>::FastRowSum64Fp32(rowSum, tmp1, tmp0, curBrV);
                        } else if (curStepBc == 128U) {
                            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Add<half, false>(tmp0H, sUb, sUb[64U], 64U, static_cast<uint8_t>(curBrV), {1, 1, 1, 4, 8, 8});
                            PipeBarrier<PIPE_V>();
                            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Cast<float, half, false>(tmp1, tmp0H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(curBrV), {1, 1, 8, 4});
                            PipeBarrier<PIPE_V>();
                            FlashAttentionFullS<half>::FastRowSum64Fp32(rowSum, tmp1, tmp0, curBrV);
                        } else if (curStepBc == 192U) {
                            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Add<half, false>(tmp0H, sUb, sUb[64U], 64U, static_cast<uint8_t>(curBrV), {1, 1, 1, 4, 12, 12});
                            PipeBarrier<PIPE_V>();
                            Add<half, false>(tmp0H, tmp0H, sUb[128U], 64U, static_cast<uint8_t>(curBrV), {1, 1, 1, 4, 4, 12});
                            PipeBarrier<PIPE_V>();
                            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Cast<float, half, false>(tmp1, tmp0H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(curBrV), {1, 1, 8, 4});
                            PipeBarrier<PIPE_V>();
                            FlashAttentionFullS<half>::FastRowSum64Fp32(rowSum, tmp1, tmp0, curBrV);
                        } else {
                            Add<half, false>(tmp0H, sUb, sUb[128U], 128U, static_cast<uint8_t>(curBrV), {1, 1, 1, 8, 16, 16});
                            PipeBarrier<PIPE_V>();
                            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Add<half, false>(tmp1H, tmp0H, tmp0H[64U], 64U, static_cast<uint8_t>(curBrV), {1, 1, 1, 4, 8, 8});
                            PipeBarrier<PIPE_V>();
                            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Cast<float, half, false>(tmp0, tmp1H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(curBrV), {1, 1, 8, 4});
                            PipeBarrier<PIPE_V>();
                            FlashAttentionFullS<half>::FastRowSum64Fp32(rowSum, tmp0, tmp1, curBrV);
                        }
                        PipeBarrier<PIPE_V>();
                        // HeadResidentPad is strictly hasMask==0 (rowSum >= 1.0f always) -> skip dead Maxs(1e-30f)!
                        Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
                        PipeBarrier<PIPE_V>();
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbF16.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()),
                              1U, 8U, static_cast<uint8_t>(curBrV >> 3U));
                        if (curStepBc == 128U) {
                            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbF16G0.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()),
                                  1U, 8U, static_cast<uint8_t>(curBrV >> 3U));
                        }
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        PipeBarrier<PIPE_V>();

                        if (curStepBc == 128U) {
                            Mul<half, false>(sUb, sUb, brcbF16, 128U, static_cast<uint8_t>(curBrV >> 1U), {1, 1, 0, 16, 16, 2});
                            Mul<half, false>(sUb[128U], sUb[128U], brcbF16G0[16U], 128U, static_cast<uint8_t>(curBrV >> 1U), {1, 1, 0, 16, 16, 2});
                        } else {
                            for (uint32_t cOff = 0U; cOff < num128 * 128U; cOff += 128U) {
                                Mul<half, false>(sUb[cOff], sUb[cOff], brcbF16, 128U, static_cast<uint8_t>(curBrV), rowP);
                            }
                            if (hasOdd64) {
                                SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                                Mul<half, false>(sUb[num128 * 128U], sUb[num128 * 128U], brcbF16,
                                                 64U, static_cast<uint8_t>(curBrV), rowP);
                                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                            }
                        }

                        SetFlag<HardEvent::V_MTE3>(sEv);
                        WaitFlag<HardEvent::V_MTE3>(sEv);
                        DataCopy(pWsGm[slot * pSlotElems + subId * curSHalfElems], sUb, curSHalfElems);
                        PipeBarrier<PIPE_MTE3>();
                        CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
                        SetFlag<HardEvent::MTE3_MTE2>(sEv);
                        sUbMte3Busy[slot] = true;
                    } else {
                        CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
                    }

                    // Phase 1 only: with 2-head lookahead (numQBlocks>=2), pad h_{k+2} into freed cur.hIdx&1
                    // (skipped completely on fullWaves==2 like #05/#07!); for numQBlocks==1, pad nxt.bh into nxt.hIdx&1.
                    if (execPhase == 0U && cur.isLastQb) {
                        const uint32_t padBh = useLookaheadPad ? (cur.bh + 2U * usedCores) : nxt.bh;
                        const uint32_t padSlot = useLookaheadPad ? (cur.hIdx & 1U) : (nxt.hIdx & 1U);
                        const bool needMidPad = useLookaheadPad ? (padBh < p1HeadLimit) : nxt.valid;
                        if (needMidPad) {
                            if (sUbMte3Busy[0]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); sUbMte3Busy[0] = false; }
                            if (sUbMte3Busy[1]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); sUbMte3Busy[1] = false; }
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            PipeBarrier<PIPE_V>();
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            const uint64_t bhSlotPacked = static_cast<uint64_t>(padBh) |
                                                          (static_cast<uint64_t>(padSlot) << 32U);
                            PadHeadQKVFp16NoInline(qAddr, kAddr, vAddr, wsAddr, td, bhSlotPacked);
                        }
                    }

                    cur = nxt;
                }

                if (sUbMte3Busy[0]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                if (sUbMte3Busy[1]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                PipeBarrier<PIPE_MTE3>();
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                PipeBarrier<PIPE_V>();
            }
            return;
        }

        const uint32_t sSlotElems = sSlotBytes >> 2U;
        GlobalTensor<float> sWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sWsBase));

        const uint32_t sHalfElems = BrV * Bc;
        const uint32_t tmp64Cap = BrV * 64U;
        const uint32_t tmpAllocElems = (!std::is_same_v<T, half> && Bc == 256U) ? (2U * tmp64Cap) : tmp64Cap;

        uint32_t ubOff = 0U;
        LocalTensor<float> brcbUb       = AllocUbPhase<float>(ubOff, 512U, 1U);
        LocalTensor<float> rowSum0      = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> rowSum1      = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> blkMax       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> onesUb       = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> negMaskUb    = AllocUb256<float>(ubOff, 64U);
        LocalTensor<float> negPadUb     = AllocUb256<float>(ubOff, 64U);
        LocalTensor<uint8_t> diagMaskUb = AllocUb256<uint8_t>(ubOff, 512U);
        LocalTensor<uint8_t> tailMaskUb = AllocUb256<uint8_t>(ubOff, 512U);

        const uint32_t scratchBase = CeilAlignU(ubOff, 512U);
        constexpr uint32_t PAD_SCRATCH_BYTES = 174080U; // 170 KiB (ends <= 176 KiB < 187,424 B!)
        LocalTensor<T> padScratch(TPosition::VECCALC, scratchBase, PAD_SCRATCH_BYTES / ELEM_BYTES);

        ubOff = scratchBase;
        LocalTensor<float> sUb     = AllocUbPhase<float>(ubOff, sHalfElems, 0U);
        LocalTensor<float> tmp64   = AllocUbPhase<float>(ubOff, tmpAllocElems, 1U);
        LocalTensor<half>  pHalfUb = LocalTensor<half>(TPosition::VECCALC, 0U, 128U);
        LocalTensor<float> dummyMaskF32(TPosition::VECCALC, 0U, 64U);
        LocalTensor<float> oF32    = AllocUbPhase<float>(ubOff, oHalfElems, 0U);
        LocalTensor<half>  oHalf   = LocalTensor<half>(TPosition::VECCALC, 0U, 128U);

        SetMaskNorm();
        const uint32_t remIn64 = S & 63U;
        if (isCausal != 0U) {
            LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
            for (uint32_t r = 0U; r < 63U; ++r) {
                dU64.SetValue(r, ~((1ULL << (r + 1U)) - 1ULL));
            }
            dU64.SetValue(63U, 0ULL);
        }
        if (remIn64 != 0U) {
            LocalTensor<uint64_t> tU64 = tailMaskUb.ReinterpretCast<uint64_t>();
            const uint64_t tMask = ~((1ULL << remIn64) - 1ULL);
            for (uint32_t r = 0U; r < BrV; ++r) {
                tU64.SetValue(r, tMask);
            }
        }
        if (isCausal != 0U || remIn64 != 0U) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        Duplicate(onesUb, 1.0f, 64U);
        if (isCausal != 0U) Duplicate(negMaskUb, NEG_MASK_VAL, 64U);
        if (remIn64 != 0U)  Duplicate(negPadUb, NEG_PAD_VAL, 64U);
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        // Prologue: Pre-pad Head 0 ONCE into hSlot=0 so AIC loads 32B-aligned Q/K/V at full L2 speed!
        PadHeadQKVToWs(cur.bh, 0U, subId, cur.padS, D, dAlign16, headStride,
                       padTensorElems, PAD_SCRATCH_BYTES, true, padScratch,
                       qGm, kGm, vGm, qPadWsGm, kPadWsGm, vPadWsGm);
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        const uint8_t dBlk = static_cast<uint8_t>(dAlign16 >> 3U);
        const bool dAligned64 = ((dAlign16 & 63U) == 0U);

        bool sUbVBusy = false;
        bool sUbMte3Busy = false;
        bool pHalfMte3VBusy = false;
        bool dummyB0 = false, dummyB1 = false, dummyB2 = false;
        bool oOutMte3Busy = false;

        HrStep prev{};
        uint32_t prevSlot = 0U;
        uint32_t totalSteps = 0U;

        for (uint32_t step = 0U; cur.valid; ++step) {
            totalSteps = step + 1U;
            const uint32_t slot = step & 1U;
            HrStep nxt = LoadHrStep(step + 1U, coreIdx, usedCores, numHeads, numQBlocks, S, Br, isCausal, 0U);
            LocalTensor<float>& curInvSum = (slot == 0U) ? rowSum0 : rowSum1;

            HrSoftmaxStep<false>(cur, slot, subId, N, S, BrV, isCausal, 0U, scale, 0ULL,
                                 sSlotElems, pSlotElems, tmp64Cap, sUb, tmp64, pHalfUb, dummyMaskF32,
                                 blkMax, curInvSum, onesUb, brcbUb, negMaskUb, negPadUb,
                                 diagMaskUb, tailMaskUb, sWsGm, pWsGm, dummyMGm,
                                 sUbVBusy, sUbMte3Busy, pHalfMte3VBusy, dummyB0, dummyB1, dummyB2);

            // Pre-pad NEXT head (or Phase 2 tail Q-block) ONCE at isNewHead!
            if (cur.isNewHead) {
                const uint32_t nxtHeadStepIdx = cur.isLastQb ? (step + 1U) : (step + numQBlocks);
                HrStep nxtHead = LoadHrStep(nxtHeadStepIdx, coreIdx, usedCores, numHeads, numQBlocks, S, Br, isCausal, 0U);
                if (nxtHead.valid) {
                    if (sUbVBusy) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        sUbVBusy = false;
                    }
                    if (sUbMte3Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                        sUbMte3Busy = false;
                    }
                    if (oOutMte3Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        oOutMte3Busy = false;
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);

                    PadHeadQKVToWs(nxtHead.bh, nxtHead.hIdx & 1U, subId, nxtHead.padS, D, dAlign16, headStride,
                                   padTensorElems, PAD_SCRATCH_BYTES, true, padScratch,
                                   qGm, kGm, vGm, qPadWsGm, kPadWsGm, vPadWsGm);
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
            }

            if (step > 0U) {
                LocalTensor<float>& prevInvSum = (prevSlot == 0U) ? rowSum0 : rowSum1;
                HrNormAndCopyOut(prev, prevSlot, false, subId, S, D, BrV, dAlign16,
                                 dBlk, dAligned64, oHalfElems, oSlotElems, headStride,
                                 outRowBytes, outSrcGapBlk, outAligned32,
                                 oF32, oHalf, prevInvSum, brcbUb, oWsGm, oGm, oOutMte3Busy);
            }

            prev = cur;
            prevSlot = slot;
            cur = nxt;
        }

        if (totalSteps > 0U) {
            LocalTensor<float>& lastInvSum = (prevSlot == 0U) ? rowSum0 : rowSum1;
            HrNormAndCopyOut(prev, prevSlot, true, subId, S, D, BrV, dAlign16,
                             dBlk, dAligned64, oHalfElems, oSlotElems, headStride,
                             outRowBytes, outSrcGapBlk, outAligned32,
                             oF32, oHalf, lastInvSum, brcbUb, oWsGm, oGm, oOutMte3Busy);
        }

        if (sUbVBusy)       WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if (sUbMte3Busy)    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (pHalfMte3VBusy) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (oOutMte3Busy) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    // ------------------------------------------------------------------------
    // Tier-2B (headMode == 4): Fused 1-Step/Head Causal FP16 Head-Resident Engine
    // Fuses 64x64 + 64x128 [+ 64x192] into 1 CV round-trip/head (halves CV steps,
    // eliminates 14.3% wasted top-right causal MACs/S/P/Softmax, 50/50 AIV split,
    // zero LoadHrStep udiv, and disjoint sUbMain for 0-drain Pad overlap!).
    // ------------------------------------------------------------------------
    static __aicore__ __attribute__((always_inline)) inline void RunFusedBmm1Fp16(
        LocalTensor<float>& l0cS, LocalTensor<float>& l0cO,
        LocalTensor<half>& l0a0, LocalTensor<half>& l0a1,
        LocalTensor<half>& l0b0, LocalTensor<half>& l0b1,
        LocalTensor<half>& l1Q, LocalTensor<half>& l1K,
        GlobalTensor<half>& sWsFp16Gm, uint32_t wsSlot, uint32_t sSlotElems,
        uint32_t nBlocks, uint32_t Bc, uint32_t dAlignC0,
        TEventID kFreeEv, TEventID qFreeEv, bool& l0cSBusy, bool& l0cOBusy) {
        const uint32_t qBlkElems = 64U * dAlignC0;
        const uint32_t kC0 = dAlignC0 >> 4U;

        // Block 0 (64x64) -> l0a0/l0b0
        LoadData3DParamsV2Pro ldQ{};
        ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
        ldQ.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                        (static_cast<uint64_t>(64U) << 16U) | static_cast<uint64_t>(dAlignC0);
        ldQ.fMatrixCtrl = false;
        LoadData<half>(l0a0, l1Q, ldQ);
        LoadData2DParams ldK4(0U, 4U, 1U, 0U, 0U, false, 0U);
        for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
            LoadData(l0b0[c0 * 1024U], l1K[c0 * Bc * 16U], ldK4);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

        // Block 1 (64x128) -> l0a1/l0b1 (overlapped with Block 0 Mmad!)
        LoadData<half>(l0a1, l1Q[qBlkElems], ldQ);
        if (Bc == 128U) {
            LoadData2DParams ldKAll(0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U);
            LoadData(l0b1, l1K, ldKAll);
        } else {
            LoadData2DParams ldK8(0U, 8U, 1U, 0U, 0U, false, 0U);
            for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                LoadData(l0b1[c0 * 2048U], l1K[c0 * Bc * 16U], ldK8);
            }
        }
        if (nBlocks == 2U) {
            SetFlag<HardEvent::MTE1_MTE2>(qFreeEv);
            SetFlag<HardEvent::MTE1_MTE2>(kFreeEv);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

        // Execute Block 0 Mmad + unitFlag=3 Fixpipe(sWs[0..4095]) (unitFlag=3 hardware-syncs l0cS/l0cO -> zero FIX_M!)
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mp0{};
        mp0.m = 64U; mp0.n = 64U; mp0.k = static_cast<uint16_t>(dAlignC0);
        mp0.cmatrixInitVal = true; mp0.unitFlag = 3U;
        Mmad(l0cS, l0a0, l0b0, mp0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

        DataCopyCO12DstParams fpS{};
        fpS.nz2ndEn = true; fpS.nSize = 64U; fpS.mSize = 64U;
        fpS.srcStride = 64U; fpS.dstStride = 64U;
        fpS.quantPre = QuantMode_t::F322F16; fpS.unitFlag = 3U;
        DataCopy<half, float>(sWsFp16Gm[wsSlot * sSlotElems], l0cS, fpS);

        // Execute Block 1 Mmad + unitFlag=3 Fixpipe(sWs[4096..12287])
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
        MmadParams mp1{};
        mp1.m = 64U; mp1.n = 128U; mp1.k = static_cast<uint16_t>(dAlignC0);
        mp1.cmatrixInitVal = true; mp1.unitFlag = 3U;
        Mmad(l0cO, l0a1, l0b1, mp1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);

        fpS.nSize = 128U; fpS.dstStride = 128U;
        DataCopy<half, float>(sWsFp16Gm[wsSlot * sSlotElems + 4096U], l0cO, fpS);

        if (nBlocks == 3U) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (dAlignC0 <= 80U) {
                LoadData<half>(l0a0, l1Q[2U * qBlkElems], ldQ);
                LoadData2DParams ldK12(0U, static_cast<uint8_t>(kC0 * 12U), 1U, 0U, 0U, false, 0U);
                LoadData(l0b0, l1K, ldK12);
                SetFlag<HardEvent::MTE1_MTE2>(qFreeEv);
                SetFlag<HardEvent::MTE1_MTE2>(kFreeEv);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp2{};
                mp2.m = 64U; mp2.n = 192U; mp2.k = static_cast<uint16_t>(dAlignC0);
                mp2.cmatrixInitVal = true; mp2.unitFlag = 3U;
                Mmad(l0cS, l0a0, l0b0, mp2);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            } else {
                const uint32_t kStep0 = 80U;
                const uint32_t kStep1 = dAlignC0 - 80U;
                LoadData3DParamsV2Pro ldQ0 = ldQ;
                ldQ0.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(64U) << 16U) | static_cast<uint64_t>(kStep0);
                LoadData<half>(l0a0, l1Q[2U * qBlkElems], ldQ0);
                LoadData2DParams ldK0(0U, 60U, 1U, 0U, 0U, false, 0U);
                LoadData(l0b0, l1K, ldK0);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                LoadData3DParamsV2Pro ldQ1 = ldQ;
                ldQ1.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(kStep0) << 32U) |
                                 (static_cast<uint64_t>(64U) << 16U) | static_cast<uint64_t>(kStep1);
                LoadData<half>(l0a1, l1Q[2U * qBlkElems], ldQ1);
                LoadData2DParams ldK1(0U, static_cast<uint8_t>((kStep1 >> 4U) * 12U), 1U, 0U, 0U, false, 0U);
                LoadData(l0b1, l1K[kStep0 * Bc], ldK1);
                SetFlag<HardEvent::MTE1_MTE2>(qFreeEv);
                SetFlag<HardEvent::MTE1_MTE2>(kFreeEv);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp2a{};
                mp2a.m = 64U; mp2a.n = 192U; mp2a.k = static_cast<uint16_t>(kStep0);
                mp2a.cmatrixInitVal = true; mp2a.unitFlag = 2U;
                Mmad(l0cS, l0a0, l0b0, mp2a);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                MmadParams mp2b{};
                mp2b.m = 64U; mp2b.n = 192U; mp2b.k = static_cast<uint16_t>(kStep1);
                mp2b.cmatrixInitVal = false; mp2b.unitFlag = 3U;
                Mmad(l0cS, l0a1, l0b1, mp2b);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }
            fpS.nSize = 192U; fpS.dstStride = 192U;
            DataCopy<half, float>(sWsFp16Gm[wsSlot * sSlotElems + 12288U], l0cS, fpS);
        } else {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        }
        (void)l0cSBusy; (void)l0cOBusy;
    }

    static __aicore__ __attribute__((always_inline)) inline void RunFusedBmm2Fp16(
        LocalTensor<float>& l0cS, LocalTensor<float>& l0cO,
        LocalTensor<half>& l0a0, LocalTensor<half>& l0a1,
        LocalTensor<half>& l0b0, LocalTensor<half>& l0b1,
        LocalTensor<half>& l1P, LocalTensor<half>& l1V,
        GlobalTensor<half>& oGm, uint64_t oHeadBase,
        uint32_t S, uint32_t D, uint32_t dAlign16, uint32_t nBlocks,
        TEventID vFreeEv, bool& l0cSBusy, bool& l0cOBusy) {
        (void)l0cSBusy; (void)l0cOBusy;
        const uint32_t curBr1 = (S - 64U < 64U) ? (S - 64U) : 64U;
        const uint32_t curBr2 = (S > 128U) ? (S - 128U) : 0U;
        const uint32_t m1Align = CeilAlignU(curBr1, 16U);
        const uint32_t m2Align = (curBr2 > 0U) ? CeilAlignU(curBr2, 16U) : 16U;

        // Block 0 (64x64 x 64xD) -> l0a0/l0b0 -> l0cO
        LoadData3DParamsV2Pro ldP0{};
        ldP0.channelSize = 64U;
        ldP0.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                         (static_cast<uint64_t>(64U) << 16U) | 64ULL;
        ldP0.fMatrixCtrl = false;
        LoadData<half>(l0a0, l1P, ldP0);
        LoadData3DParamsV2Pro ldV0{};
        ldV0.channelSize = static_cast<uint16_t>(dAlign16);
        ldV0.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                         (static_cast<uint64_t>(64U) << 16U) | static_cast<uint64_t>(dAlign16);
        ldV0.fMatrixCtrl = true;
        LoadData<half>(l0b0, l1V, ldV0);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

        // Block 1 (m1Alignx128 x 128xD) -> l0a1/l0b1 -> l0cS (overlapped with Block 0 Mmad!)
        LoadData3DParamsV2Pro ldP1{};
        ldP1.channelSize = 128U;
        ldP1.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                         (static_cast<uint64_t>(m1Align) << 16U) | 128ULL;
        ldP1.fMatrixCtrl = false;
        LoadData<half>(l0a1, l1P[4096U], ldP1);
        LoadData3DParamsV2Pro ldV1{};
        ldV1.channelSize = static_cast<uint16_t>(dAlign16);
        ldV1.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                         (static_cast<uint64_t>(128U) << 16U) | static_cast<uint64_t>(dAlign16);
        ldV1.fMatrixCtrl = true;
        LoadData<half>(l0b1, l1V, ldV1);
        if (nBlocks == 2U) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::MTE1_MTE2>(vFreeEv);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

        FixpipeParamsV220 fpO{};
        fpO.nSize = static_cast<uint16_t>(D);
        fpO.mSize = 64U;
        fpO.srcStride = 64U;
        fpO.dstStride = D;
        fpO.quantPre = QuantMode_t::F322F16;
        fpO.unitFlag = 3U;

        // Block 0 Mmad + Fixpipe(oGm[0..63]) (pure unitFlag=3 -> zero FIX_M serialization!)
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mp0{};
        mp0.m = 64U; mp0.n = static_cast<uint16_t>(dAlign16); mp0.k = 64U;
        mp0.cmatrixInitVal = true; mp0.unitFlag = 3U;
        Mmad(l0cO, l0a0, l0b0, mp0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        Fixpipe<half, float, CFG_ROW_MAJOR>(oGm[oHeadBase], l0cO, fpO);

        // Block 1 Mmad + Fixpipe(oGm[64..64+curBr1-1])
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
        MmadParams mp1{};
        mp1.m = static_cast<uint16_t>(m1Align); mp1.n = static_cast<uint16_t>(dAlign16); mp1.k = 128U;
        mp1.cmatrixInitVal = true; mp1.unitFlag = 3U;
        Mmad(l0cS, l0a1, l0b1, mp1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        fpO.mSize = static_cast<uint16_t>(curBr1);
        fpO.srcStride = static_cast<uint16_t>(m1Align);
        Fixpipe<half, float, CFG_ROW_MAJOR>(oGm[oHeadBase + 64ULL * D], l0cS, fpO);

        if (nBlocks == 3U) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (dAlign16 <= 80U) {
                LoadData3DParamsV2Pro ldP2{};
                ldP2.channelSize = 192U;
                ldP2.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(m2Align) << 16U) | 192ULL;
                ldP2.fMatrixCtrl = false;
                LoadData<half>(l0a0, l1P[12288U], ldP2);
                LoadData3DParamsV2Pro ldV2{};
                ldV2.channelSize = static_cast<uint16_t>(dAlign16);
                ldV2.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(192U) << 16U) | static_cast<uint64_t>(dAlign16);
                ldV2.fMatrixCtrl = true;
                LoadData<half>(l0b0, l1V, ldV2);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                SetFlag<HardEvent::MTE1_MTE2>(vFreeEv);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp2{};
                mp2.m = static_cast<uint16_t>(m2Align); mp2.n = static_cast<uint16_t>(dAlign16); mp2.k = 192U;
                mp2.cmatrixInitVal = true; mp2.unitFlag = 3U;
                Mmad(l0cO, l0a0, l0b0, mp2);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            } else {
                LoadData3DParamsV2Pro ldP2a{};
                ldP2a.channelSize = 192U;
                ldP2a.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                                  (static_cast<uint64_t>(m2Align) << 16U) | 128ULL;
                ldP2a.fMatrixCtrl = false;
                LoadData<half>(l0a0, l1P[12288U], ldP2a);
                LoadData3DParamsV2Pro ldV2a{};
                ldV2a.channelSize = static_cast<uint16_t>(dAlign16);
                ldV2a.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                                  (static_cast<uint64_t>(128U) << 16U) | static_cast<uint64_t>(dAlign16);
                ldV2a.fMatrixCtrl = true;
                LoadData<half>(l0b0, l1V, ldV2a);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                LoadData3DParamsV2Pro ldP2b{};
                ldP2b.channelSize = 192U;
                ldP2b.extConfig = (static_cast<uint64_t>(0U) << 48U) | (static_cast<uint64_t>(128U) << 32U) |
                                  (static_cast<uint64_t>(m2Align) << 16U) | 64ULL;
                ldP2b.fMatrixCtrl = false;
                LoadData<half>(l0a1, l1P[12288U], ldP2b);
                LoadData3DParamsV2Pro ldV2b{};
                ldV2b.channelSize = static_cast<uint16_t>(dAlign16);
                ldV2b.extConfig = (static_cast<uint64_t>(128U) << 48U) | (static_cast<uint64_t>(0U) << 32U) |
                                  (static_cast<uint64_t>(64U) << 16U) | static_cast<uint64_t>(dAlign16);
                ldV2b.fMatrixCtrl = true;
                LoadData<half>(l0b1, l1V, ldV2b);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                SetFlag<HardEvent::MTE1_MTE2>(vFreeEv);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp2a{};
                mp2a.m = static_cast<uint16_t>(m2Align); mp2a.n = static_cast<uint16_t>(dAlign16); mp2a.k = 128U;
                mp2a.cmatrixInitVal = true; mp2a.unitFlag = 2U;
                Mmad(l0cO, l0a0, l0b0, mp2a);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                MmadParams mp2b{};
                mp2b.m = static_cast<uint16_t>(m2Align); mp2b.n = static_cast<uint16_t>(dAlign16); mp2b.k = 64U;
                mp2b.cmatrixInitVal = false; mp2b.unitFlag = 3U;
                Mmad(l0cO, l0a1, l0b1, mp2b);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }
            fpO.mSize = static_cast<uint16_t>(curBr2);
            fpO.srcStride = static_cast<uint16_t>(m2Align);
            Fixpipe<half, float, CFG_ROW_MAJOR>(oGm[oHeadBase + 128ULL * D], l0cO, fpO);
        } else {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        }
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicHrFusedFp16(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (std::is_same_v<T, half>) {
            (void)qAddr; (void)kAddr; (void)vAddr;
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            const uint32_t numHeads = td->B * td->N;
            if (coreIdx >= usedCores || coreIdx >= numHeads) {
                return;
            }
            const uint32_t myHeads = (numHeads - 1U - coreIdx) / usedCores + 1U;
            const uint32_t S = td->S;
            const uint32_t D = td->D;
            const uint32_t Bc = td->Bc;
            const uint32_t dAlignC0 = td->dAlignC0;
            const uint32_t dAlign16 = td->dAlign16;
            const uint32_t nBlocks = (S <= 128U) ? 2U : 3U;
            const uint32_t qBlkElems = 64U * dAlignC0;
            const uint32_t padRows = CeilAlignU(S, 16U);
            const uint32_t curBr1 = (S - 64U < 64U) ? (S - 64U) : 64U;
            const uint32_t curBr2 = (S > 128U) ? (S - 128U) : 0U;
            const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);

            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            const uint32_t sSlotBytes = td->sSlotBytes;
            const uint32_t padTensorBytes = td->padTensorBytes;
            const uint32_t sSlotElems = sSlotBytes >> 1U;
            const uint32_t padTensorElems = padTensorBytes >> 1U;
            GM_ADDR sWsBase = wsAddr + wsBase;
            GM_ADDR qPadBase = sWsBase + 2ULL * sSlotBytes;
            GM_ADDR kPadBase = qPadBase + 2ULL * padTensorBytes;
            GM_ADDR vPadBase = kPadBase + 2ULL * padTensorBytes;

            GlobalTensor<half> oGm, sWsFp16Gm, qPadWsGm, kPadWsGm, vPadWsGm;
            oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outAddr));
            sWsFp16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sWsBase));
            qPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qPadBase));
            kPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kPadBase));
            vPadWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vPadBase));

            LocalTensor<half> l1Q0(TPosition::A1, 0U, 32768U);
            LocalTensor<half> l1Q1(TPosition::A1, 65536U, 32768U);
            LocalTensor<half> l1P(TPosition::A1, 131072U, 32768U);
            LocalTensor<half> l1K0(TPosition::B1, 196608U, 32768U);
            LocalTensor<half> l1K1(TPosition::B1, 262144U, 32768U);
            LocalTensor<half> l1V0(TPosition::B1, 327680U, 32768U);
            LocalTensor<half> l1V1(TPosition::B1, 393216U, 32768U);

            LocalTensor<half> l0a0(TPosition::A2, 0U, 16384U);
            LocalTensor<half> l0a1(TPosition::A2, 32768U, 16384U);
            LocalTensor<half> l0b0(TPosition::B2, 0U, 16384U);
            LocalTensor<half> l0b1(TPosition::B2, 32768U, 16384U);
            LocalTensor<float> l0cS(TPosition::CO1, 0U, 16384U);
            LocalTensor<float> l0cO(TPosition::CO1, 65536U, 16384U);

            uint8_t padList[4] = {0, 0, 0, 0};
            SetFmatrix(1U, 64U, padList, FmatrixMode::FMATRIX_LEFT);
            SetFmatrix(1U, static_cast<uint16_t>(Bc), padList, FmatrixMode::FMATRIX_RIGHT);

            bool qBusy[2] = {false, false};
            bool kBusy[2] = {false, false};
            bool vBusy[2] = {false, false};
            bool pBusy = false;
            bool l0cSBusy = false;
            bool l0cOBusy = false;

            // Prologue: head 0 (slot 0)
            {
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(HR_FLAG_PAD_READY_0);
                LocalTensor<half> l1Q0b1 = l1Q0[qBlkElems];
                LoadNd2NzToL1(l1Q0, qPadWsGm, 0ULL, 64U, dAlignC0, dAlign16, 64U);
                LoadNd2NzToL1(l1Q0b1, qPadWsGm, 64ULL * dAlign16, curBr1, dAlignC0, dAlign16, 64U);
                if (nBlocks == 3U) {
                    LocalTensor<half> l1Q0b2 = l1Q0[2U * qBlkElems];
                    LoadNd2NzToL1(l1Q0b2, qPadWsGm, 128ULL * dAlign16, curBr2, dAlignC0, dAlign16, 64U);
                }
                LoadNd2NzToL1(l1K0, kPadWsGm, 0ULL, padRows, dAlignC0, dAlign16, Bc);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(HR_FLAG_O_READY_0);
                LoadNd2NzToL1(l1V0, vPadWsGm, 0ULL, padRows, dAlign16, dAlign16, Bc);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                RunFusedBmm1Fp16(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, l1Q0, l1K0,
                                 sWsFp16Gm, 0U, sSlotElems, nBlocks, Bc, dAlignC0,
                                 EVENT_ID0, EVENT_ID5, l0cSBusy, l0cOBusy);
                qBusy[0] = true; kBusy[0] = true;
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(HR_FLAG_S_READY_0);
            }

            // Clean 12-AIC bulk-only pipeline (Exp R13b V(nxt) overlap kept!)
            for (uint32_t h = 0U; h < myHeads; ++h) {
                const uint32_t slot = h & 1U;
                const uint32_t nxtSlot = slot ^ 1U;
                const uint32_t bh = coreIdx + h * usedCores;
                const bool hasNxt = (h + 1U < myHeads);

                if (hasNxt) {
                    const TEventID qEv = (nxtSlot == 0U) ? EVENT_ID5 : EVENT_ID6;
                    const TEventID kEv = (nxtSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    LocalTensor<half>& l1QNxt = (nxtSlot == 0U) ? l1Q0 : l1Q1;
                    LocalTensor<half>& l1KNxt = (nxtSlot == 0U) ? l1K0 : l1K1;
                    if (qBusy[nxtSlot]) { WaitFlag<HardEvent::MTE1_MTE2>(qEv); qBusy[nxtSlot] = false; }
                    if (kBusy[nxtSlot]) { WaitFlag<HardEvent::MTE1_MTE2>(kEv); kBusy[nxtSlot] = false; }

                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(nxtSlot == 0U ? HR_FLAG_PAD_READY_0 : HR_FLAG_PAD_READY_1);
                    const uint64_t padBaseOff = static_cast<uint64_t>(nxtSlot) * padTensorElems;
                    LocalTensor<half> l1QNb1 = l1QNxt[qBlkElems];
                    LoadNd2NzToL1(l1QNxt, qPadWsGm, padBaseOff, 64U, dAlignC0, dAlign16, 64U);
                    LoadNd2NzToL1(l1QNb1, qPadWsGm, padBaseOff + 64ULL * dAlign16, curBr1, dAlignC0, dAlign16, 64U);
                    if (nBlocks == 3U) {
                        LocalTensor<half> l1QNb2 = l1QNxt[2U * qBlkElems];
                        LoadNd2NzToL1(l1QNb2, qPadWsGm, padBaseOff + 128ULL * dAlign16, curBr2, dAlignC0, dAlign16, 64U);
                    }
                    LoadNd2NzToL1(l1KNxt, kPadWsGm, padBaseOff, padRows, dAlignC0, dAlign16, Bc);
                    SetFlag<HardEvent::MTE2_MTE1>(kEv);

                    WaitFlag<HardEvent::MTE2_MTE1>(kEv);
                    RunFusedBmm1Fp16(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, l1QNxt, l1KNxt,
                                     sWsFp16Gm, nxtSlot, sSlotElems, nBlocks, Bc, dAlignC0,
                                     kEv, qEv, l0cSBusy, l0cOBusy);
                    qBusy[nxtSlot] = true; kBusy[nxtSlot] = true;
                    PipeBarrier<PIPE_FIX>();
                    CrossCoreSetFlag<CC_MODE, PIPE_FIX>(nxtSlot == 0U ? HR_FLAG_S_READY_0 : HR_FLAG_S_READY_1);
                }

                const TEventID vEvCur = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
                LocalTensor<half>& l1VCur = (slot == 0U) ? l1V0 : l1V1;
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
                if (pBusy) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                    pBusy = false;
                }
                const uint64_t pBase = static_cast<uint64_t>(slot) * sSlotElems;
                LocalTensor<half> l1Pb1 = l1P[4096U];
                LoadNd2NzToL1(l1P, sWsFp16Gm, pBase, 64U, 64U, 64U, 64U);
                LoadNd2NzToL1(l1Pb1, sWsFp16Gm, pBase + 4096ULL, 64U, 128U, 128U, 64U);
                if (nBlocks == 3U) {
                    LocalTensor<half> l1Pb2 = l1P[12288U];
                    LoadNd2NzToL1(l1Pb2, sWsFp16Gm, pBase + 12288ULL, 64U, 192U, 192U, 64U);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

                if (hasNxt) {
                    const TEventID vEvNxt = (nxtSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                    LocalTensor<half>& l1VNxt = (nxtSlot == 0U) ? l1V0 : l1V1;
                    if (vBusy[nxtSlot]) { WaitFlag<HardEvent::MTE1_MTE2>(vEvNxt); vBusy[nxtSlot] = false; }
                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(nxtSlot == 0U ? HR_FLAG_O_READY_0 : HR_FLAG_O_READY_1);
                    LoadNd2NzToL1(l1VNxt, vPadWsGm, static_cast<uint64_t>(nxtSlot) * padTensorElems,
                                  padRows, dAlign16, dAlign16, Bc);
                    SetFlag<HardEvent::MTE2_MTE1>(vEvNxt);
                }

                WaitFlag<HardEvent::MTE2_MTE1>(vEvCur);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                RunFusedBmm2Fp16(l0cS, l0cO, l0a0, l0a1, l0b0, l0b1, l1P, l1VCur,
                                 oGm, static_cast<uint64_t>(bh) * headStride,
                                 S, D, dAlign16, nBlocks, vEvCur, l0cSBusy, l0cOBusy);
                pBusy = true;
                vBusy[slot] = true;
            }

            if (l0cSBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            if (l0cOBusy) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            PipeBarrier<PIPE_FIX>();
            if (kBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            if (kBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            if (vBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (vBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            if (pBusy)    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            if (qBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            if (qBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        }
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void RunAivHrFusedFp16(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (std::is_same_v<T, half>) {
            (void)outAddr;
            AscendC::ICachePreLoad(int64_t(4));
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t subId = static_cast<uint32_t>(get_subblockid());
            const uint32_t usedCores = td->usedCores;
            const uint32_t numHeads = td->B * td->N;
            if (coreIdx >= usedCores || coreIdx >= numHeads) {
                return;
            }
            const uint32_t myHeads = (numHeads - 1U - coreIdx) / usedCores + 1U;
            const uint32_t S = td->S;
            const uint32_t dAlign16 = td->dAlign16;
            const float scale = td->scale;
            const uint32_t nBlocks = (S <= 128U) ? 2U : 3U;
            const uint32_t sSlotElems = td->sSlotBytes >> 1U;
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            GlobalTensor<half> sWsHalfGm;
            sWsHalfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsAddr + wsBase));

            // Disjoint anti-phase UB layout (Peak = 171,520 B < 187,392 B):
            // padScratch = [6144..146944) (ubDstAll <= [6144..52992) when D<=80!)
            // tmp0..tmp3 + brcbF16/G0 = [53248..126464) (100% disjoint from ubDstAll!)
            // sUbMain = [146944..171520) (100% disjoint from padScratch -> 0 drain before Pad!)
            constexpr uint32_t OFF_DIAG_MASK =      0U;
            constexpr uint32_t OFF_TAIL_MASK =   1024U;
            constexpr uint32_t OFF_ROW_MAX   =   2048U; // 256 B (f16*128), g0
            constexpr uint32_t OFF_ROW_INV   =   2304U; // 256 B (f16*128), g8
            constexpr uint32_t OFF_ROW_SUM   =   2560U; // 512 B (f32*128), g0
            constexpr uint32_t OFF_ONES      =   3328U; // 256 B (f32*64),  g8 (anti-phase w/ rowSum!)
            constexpr uint32_t OFF_NEG_MASK  =   3584U; // 256 B (f16*128), g0
            constexpr uint32_t OFF_NEG_PAD   =   3840U; // 256 B (f16*128), g8
            constexpr uint32_t OFF_TMP0      =  53248U; // 16384 B, g0
            constexpr uint32_t OFF_TMP1      =  69888U; // 16384 B, g8
            constexpr uint32_t OFF_TMP2      =  86528U; // 16384 B, g0
            constexpr uint32_t OFF_TMP3      = 103168U; // 16384 B, g8
            constexpr uint32_t OFF_BRCB_F16  = 120064U; //  4096 B (f16*2048 = 128 rows), g8
            constexpr uint32_t OFF_BRCB_G0   = 124416U; //  2048 B (f16*1024 = 64 rows),  g0
            constexpr uint32_t OFF_S_MAIN    = 146944U; // 24576 B, g0 -> ends 171520 B

            LocalTensor<half>    sUbMain(TPosition::VECCALC, OFF_S_MAIN, 12288U);
            LocalTensor<float>   tmp0(TPosition::VECCALC, OFF_TMP0, 4096U);
            LocalTensor<float>   tmp1(TPosition::VECCALC, OFF_TMP1, 4096U);
            LocalTensor<float>   tmp2(TPosition::VECCALC, OFF_TMP2, 4096U);
            LocalTensor<float>   tmp3(TPosition::VECCALC, OFF_TMP3, 4096U);
            LocalTensor<half>    tmp0H(TPosition::VECCALC, OFF_TMP0, 8192U);
            LocalTensor<half>    tmp1H(TPosition::VECCALC, OFF_TMP1, 8192U);
            LocalTensor<half>    tmp2H(TPosition::VECCALC, OFF_TMP2, 8192U);
            LocalTensor<half>    tmp3H(TPosition::VECCALC, OFF_TMP3, 8192U);
            // Anti-phase stride-matched vbrcb scratch overlapping tmp0..tmp2 (disjoint from padScratch<=52992 & sUbMain>=146944):
            // brcbWideG8 = [53504..78080) (G8, 24576 B), brcbWideG0 = [78336..102912) (G0, 24576 B)
            LocalTensor<half>    brcbWideG8(TPosition::VECCALC, 53504U, 12288U);
            LocalTensor<half>    brcbWideG0(TPosition::VECCALC, 78336U, 12288U);
            LocalTensor<uint8_t> diagMaskUb(TPosition::VECCALC, OFF_DIAG_MASK, 1024U);
            LocalTensor<uint8_t> tailMaskUb(TPosition::VECCALC, OFF_TAIL_MASK, 1024U);
            LocalTensor<half>    rowInvH(TPosition::VECCALC, OFF_ROW_INV, 128U);
            LocalTensor<half>    rowMaxH(TPosition::VECCALC, OFF_ROW_MAX, 128U);
            LocalTensor<float>   rowSum(TPosition::VECCALC, OFF_ROW_SUM, 128U);
            LocalTensor<float>   onesUb(TPosition::VECCALC, OFF_ONES, 64U);
            LocalTensor<half>    negMaskUb(TPosition::VECCALC, OFF_NEG_MASK, 128U);
            LocalTensor<half>    negPadUb(TPosition::VECCALC, OFF_NEG_PAD, 128U);

            const bool fuseScaleQ = (scale >= 0.05f) && (scale <= 4.0f);
            const half scaleH = static_cast<half>(scale);
            const half negMaskH = static_cast<half>(NEG_MASK_VAL_H);
            const half negPadH = static_cast<half>(NEG_PAD_VAL_H);
            const uint32_t remIn64 = S & 63U;

            const uint32_t sPad16 = CeilAlignU(S, 16U);
            const uint32_t planeElems = CeilAlignU((sPad16 >> 1U) * dAlign16 + 128U, 128U);
            const bool asyncPad = (3U * planeElems * 2U <= 47104U) && (9U * planeElems * 2U <= 140800U);
            constexpr uint64_t FUSED_PAD_BIT = (1ULL << 33U);
            constexpr uint64_t WAIT_MTE3_V_BIT = (1ULL << 34U);

            // Prologue: Pad step 0 immediately (slot 0) -> overlap mask setup -> Pad step 1 (slot 1)!
            PadHeadQKVFp16NoInline(qAddr, kAddr, vAddr, wsAddr, td,
                                   static_cast<uint64_t>(coreIdx) | FUSED_PAD_BIT);
            if (asyncPad) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }

            SetMaskNorm();
            SetVectorMask<uint32_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Duplicate<uint32_t, false>(diagMaskUb.ReinterpretCast<uint32_t>(), 0U, 64U, 4U, 1U, 8U);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            Duplicate(onesUb, 1.0f, 64U);
            Duplicate(rowSum, 1.0f, 128U);
            Duplicate(negMaskUb, negMaskH, 128U);
            if (remIn64 != 0U) {
                Duplicate(negPadUb, negPadH, 128U);
                const uint64_t tMask = ~((1ULL << remIn64) - 1ULL);
                LocalTensor<uint32_t> tU32 = tailMaskUb.ReinterpretCast<uint32_t>();
                SetVectorMask<uint32_t>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                Duplicate<uint32_t, false>(tU32, 0U, 64U, 4U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                SetVectorMask<uint32_t>(0ULL, 0x1111111111111111ULL);
                Duplicate<uint32_t, false>(tU32, static_cast<uint32_t>(tMask & 0xFFFFFFFFULL), 64U, 4U, 1U, 8U);
                SetVectorMask<uint32_t>(0ULL, 0x2222222222222222ULL);
                Duplicate<uint32_t, false>(tU32, static_cast<uint32_t>(tMask >> 32U), 64U, 4U, 1U, 8U);
            }
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            {
                LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
                uint64_t bits = ~1ULL;
                for (uint32_t r = 0U; r < 63U; ++r) {
                    dU64.SetValue(2U * r, bits);
                    bits <<= 1U;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            PipeBarrier<PIPE_V>();

            bool padMte3Busy = asyncPad;
            if (myHeads >= 2U) {
                if (asyncPad) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                }
                const uint64_t wBit = padMte3Busy ? WAIT_MTE3_V_BIT : 0ULL;
                padMte3Busy = false;
                PadHeadQKVFp16NoInline(qAddr, kAddr, vAddr, wsAddr, td,
                                       static_cast<uint64_t>(coreIdx + usedCores) | (1ULL << 32U) | FUSED_PAD_BIT | wBit);
                if (asyncPad) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    padMte3Busy = true;
                }
            } else if (padMte3Busy) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }

            // Balanced compute-matched AIV split:
            // - nBlocks==2 (#05): subId=0 -> 64x64 + 8x128 (5120 halfs),  subId=1 -> 56x128 (7168 halfs)
            // - nBlocks==3 (#07): subId=0 -> 64x64 + 64x128 (12288 halfs), subId=1 -> 64x192 (12288 halfs, 50/50 & 0 s1T!)
            const uint32_t r1 = (nBlocks == 2U) ? 8U : 64U;
            const uint32_t mySElems = (nBlocks == 2U)
                ? ((subId == 0U) ? 5120U : 7168U)
                : 12288U;
            const uint32_t mySOff = (subId == 0U) ? 0U : ((nBlocks == 2U) ? 5120U : 12288U);
            const bool myHasWork = (nBlocks == 3U) || (subId == 0U) || (S > 72U);
            const bool needTail1 = (nBlocks == 2U) && (S < 128U);
            const bool needTail2 = (nBlocks == 3U) && (S < 192U);
            LocalTensor<half> sUbMainWide(TPosition::VECCALC, OFF_S_MAIN, 12288U); // [146944..171520) < 187392 B!
            LocalTensor<half> s1 = sUbMainWide[4096U];

            bool sUbMte3Busy = false;
            for (uint32_t h = 0U; h < myHeads; ++h) {
                const uint32_t slot = h & 1U;
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(slot == 0U ? HR_FLAG_S_READY_0 : HR_FLAG_S_READY_1);

                if (myHasWork) {
                    if (sUbMte3Busy) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                        sUbMte3Busy = false;
                    }
                    DataCopy(sUbMainWide, sWsHalfGm[slot * sSlotElems + mySOff], mySElems);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    if (!fuseScaleQ) {
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Muls<half, false>(sUbMainWide, sUbMainWide, scaleH, 128U, static_cast<uint8_t>(mySElems >> 7U), {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                    }

                    if (subId == 0U) {
                        // Lockstep-batched Block 0 (64x64) + Block 1 (r1x128): halves PipeBarrier<PIPE_V> (32 -> 15)!
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Select(sUbMainWide, diagMaskUb, negMaskUb, sUbMainWide,
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 4, 0, 4});
                        Select(s1[64U], diagMaskUb, negMaskUb, s1[64U],
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(r1), {1, 1, 1, 8, 0, 8});
                        if (needTail1) {
                            PipeBarrier<PIPE_V>();
                            Select(s1[64U], tailMaskUb, negPadUb, s1[64U],
                                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(r1), {1, 1, 1, 8, 0, 8});
                        }
                        PipeBarrier<PIPE_V>();

                        // Lockstep RowMax: native FP16 on nBlocks==3 (r1=64, #07 -2.6% norm), FP32 BRM on r1=8 (#05!)
                        Max<half, false>(tmp2H, s1, s1[64U], 64U, static_cast<uint8_t>(r1), {1, 1, 1, 4, 8, 8});
                        if (nBlocks == 3U) {
                            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                            Max<half, false>(tmp0H, sUbMainWide, sUbMainWide[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                            PipeBarrier<PIPE_V>();
                            Max<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                            Max<half, false>(tmp0H, tmp2H, tmp2H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                            PipeBarrier<PIPE_V>();
                            BlockReduceMax<half, false>(rowMaxH, tmp1H, 8U, 128U, 1U, 1U, 8U);
                            Max<half, false>(tmp2H, tmp0H, tmp0H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                            PipeBarrier<PIPE_V>();
                            BlockReduceMax<half, false>(rowMaxH[64U], tmp2H, 8U, 128U, 1U, 1U, 8U);
                            PipeBarrier<PIPE_V>();
                        } else {
                            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            Cast<float, half, false>(tmp0, sUbMainWide, RoundMode::CAST_NONE, 64U, 64U, {1, 1, 8, 4});
                            PipeBarrier<PIPE_V>();
                            BlockReduceMax<float, false>(tmp1, tmp0, 64U, 64U, 1U, 1U, 8U);
                            Cast<float, half, false>(tmp3, tmp2H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(r1), {1, 1, 8, 4});
                            PipeBarrier<PIPE_V>();
                            BlockReduceMax<float, false>(rowSum, tmp1, 8U, 64U, 1U, 1U, 8U);
                            BlockReduceMax<float, false>(tmp2, tmp3, static_cast<uint8_t>(r1), 64U, 1U, 1U, 8U);
                            PipeBarrier<PIPE_V>();
                            BlockReduceMax<float, false>(rowSum[64U], tmp2, static_cast<uint8_t>(r1 >> 3U), 64U, 1U, 1U, 8U);
                            PipeBarrier<PIPE_V>();
                            Cast<half, float, false>(rowMaxH, rowSum, RoundMode::CAST_NONE, 64U, 2U, {1, 1, 4, 8});
                            PipeBarrier<PIPE_V>();
                        }

                        // Stride-matched 0% bg-cflt vbrcb: s0 (stride=4) in brcbWideG8[0], s1 (stride=8) in brcbWideG8[4096]
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()),
                              4U, 32U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8[4096U].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH[64U].GetPhyAddr()),
                              8U, 64U, static_cast<uint8_t>(r1 >> 3U));
                        PipeBarrier<PIPE_V>();

                        // Batched Sub (0% bg-cflt, single call on s1!) + Single fused Exp across all mySElems!
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(sUbMainWide, sUbMainWide, brcbWideG8, 64U, 64U, {1, 1, 0, 4, 4, 4});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(s1, s1, brcbWideG8[4096U], 128U, static_cast<uint8_t>(r1), {1, 1, 0, 8, 8, 8});
                        PipeBarrier<PIPE_V>();

                        Exp<half, false>(sUbMainWide, sUbMainWide, 128U, static_cast<uint8_t>(mySElems >> 7U), {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        // Lockstep RowSum w/ 64->32->16 FP16 pre-fold (4x fewer Cast<f32,f16> & BRS<f32> reps!)
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp2H, s1, s1[64U], 64U, static_cast<uint8_t>(r1), {1, 1, 1, 4, 8, 8});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp0H, sUbMainWide, sUbMainWide[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Add<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        Add<half, false>(tmp3H, tmp2H, tmp2H[16U], 128U, static_cast<uint8_t>(r1 >> 2U), {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Add<half, false>(tmp2H, tmp3H, tmp3H[16U], 128U, static_cast<uint8_t>(r1 >> 3U), {1, 2, 2, 8, 16, 16});
                        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Cast<float, half, false>(tmp0, tmp1H, RoundMode::CAST_NONE, 64U, 16U, {1, 1, 8, 4});
                        PipeBarrier<PIPE_V>();

                        Cast<float, half, false>(tmp1, tmp2H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(r1 >> 2U), {1, 1, 8, 4});
                        BlockReduceSum<float, false>(tmp3, tmp0, 16U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        BlockReduceSum<float, false>(tmp2, tmp1, static_cast<uint8_t>(r1 >> 2U), 64U, 1U, 1U, 8U);
                        PairReduceSum<float, false>(rowSum, tmp3, 2U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        PairReduceSum<float, false>(rowSum[64U], tmp2, (r1 == 64U) ? 2U : 1U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        Div<float, false>(rowSum, onesUb, rowSum, 64U, 2U, {1, 1, 1, 8, 0, 8});
                        PipeBarrier<PIPE_V>();
                        Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 2U, {1, 1, 4, 8});
                        PipeBarrier<PIPE_V>();

                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()),
                              4U, 32U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8[4096U].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH[64U].GetPhyAddr()),
                              8U, 64U, static_cast<uint8_t>(r1 >> 3U));
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(sUbMainWide, sUbMainWide, brcbWideG8, 64U, 64U, {1, 1, 0, 4, 4, 4});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(s1, s1, brcbWideG8[4096U], 128U, static_cast<uint8_t>(r1), {1, 1, 0, 8, 8, 8});
                    } else if (nBlocks == 2U) {
                        // subId==1, nBlocks==2: 56x128 (diagRowBias=8, 7 vbrcb reps -> exact 50/50 match w/ subId=0!)
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Select(sUbMainWide[64U], diagMaskUb[8U * 16U], negMaskUb, sUbMainWide[64U],
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 56U, {1, 1, 1, 8, 0, 8});
                        if (needTail1) {
                            PipeBarrier<PIPE_V>();
                            Select(sUbMainWide[64U], tailMaskUb, negPadUb, sUbMainWide[64U],
                                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 56U, {1, 1, 1, 8, 0, 8});
                        }
                        PipeBarrier<PIPE_V>();
                        Max<half, false>(tmp0H, sUbMainWide, sUbMainWide[64U], 64U, 56U, {1, 1, 1, 4, 8, 8});
                        PipeBarrier<PIPE_V>();
                        FlashAttentionFullS<half>::FastRowMax64Fp16(rowMaxH, tmp0H, tmp1H, 56U);
                        PipeBarrier<PIPE_V>();
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 8U, 64U, 7U);
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(sUbMainWide, sUbMainWide, brcbWideG8, 128U, 56U, {1, 1, 0, 8, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Exp<half, false>(sUbMainWide, sUbMainWide, 128U, 56U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp0H, sUbMainWide, sUbMainWide[64U], 64U, 56U, {1, 1, 1, 4, 8, 8});
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 14U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();
                        Add<half, false>(tmp0H, tmp1H, tmp1H[16U], 128U, 7U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Cast<float, half, false>(tmp1, tmp0H, RoundMode::CAST_NONE, 64U, 14U, {1, 1, 8, 4});
                        PipeBarrier<PIPE_V>();
                        BlockReduceSum<float, false>(tmp0, tmp1, 14U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();
                        PairReduceSum<float, false>(rowSum, tmp0, 2U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();
                        Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
                        PipeBarrier<PIPE_V>();
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 8U, 64U, 7U);
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(sUbMainWide, sUbMainWide, brcbWideG8, 128U, 56U, {1, 1, 0, 8, 8, 8});
                    } else {
                        // subId==1, nBlocks==3: pure 64x192 (12,288 halfs, exact 50/50 w/ subId=0, ZERO s1T!)
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Select(sUbMainWide[128U], diagMaskUb, negMaskUb, sUbMainWide[128U],
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 12, 0, 12});
                        if (needTail2) {
                            PipeBarrier<PIPE_V>();
                            Select(sUbMainWide[128U], tailMaskUb, negPadUb, sUbMainWide[128U],
                                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 12, 0, 12});
                        }
                        PipeBarrier<PIPE_V>();

                        Max<half, false>(tmp1H, sUbMainWide, sUbMainWide[128U], 64U, 64U, {1, 1, 1, 4, 12, 12});
                        PipeBarrier<PIPE_V>();
                        Max<half, false>(tmp0H, tmp1H, sUbMainWide[64U], 64U, 64U, {1, 1, 1, 4, 4, 12});
                        PipeBarrier<PIPE_V>();
                        FlashAttentionFullS<half>::FastRowMax64Fp16(rowMaxH, tmp0H, tmp1H, 64U);
                        PipeBarrier<PIPE_V>();

                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 12U, 96U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG0.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 12U, 96U, 8U);
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(sUbMainWide,       sUbMainWide,       brcbWideG8, 128U, 64U, {1, 1, 0, 12, 12, 12});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(sUbMainWide[128U], sUbMainWide[128U], brcbWideG0,  64U, 64U, {1, 1, 0, 12, 12, 12});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        PipeBarrier<PIPE_V>();

                        // Single fused Exp across 12,288 halfs (96 reps, -14.3% vs 112 reps!)
                        Exp<half, false>(sUbMainWide, sUbMainWide, 128U, 96U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp1H, sUbMainWide, sUbMainWide[128U], 64U, 64U, {1, 1, 1, 4, 12, 12});
                        PipeBarrier<PIPE_V>();
                        Add<half, false>(tmp0H, tmp1H, sUbMainWide[64U], 64U, 64U, {1, 1, 1, 4, 4, 12});
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();
                        Add<half, false>(tmp0H, tmp1H, tmp1H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Cast<float, half, false>(tmp1, tmp0H, RoundMode::CAST_NONE, 64U, 16U, {1, 1, 8, 4});
                        PipeBarrier<PIPE_V>();
                        BlockReduceSum<float, false>(tmp0, tmp1, 16U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();
                        PairReduceSum<float, false>(rowSum, tmp0, 2U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
                        PipeBarrier<PIPE_V>();

                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG8.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 12U, 96U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbWideG0.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 12U, 96U, 8U);
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(sUbMainWide,       sUbMainWide,       brcbWideG8, 128U, 64U, {1, 1, 0, 12, 12, 12});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(sUbMainWide[128U], sUbMainWide[128U], brcbWideG0,  64U, 64U, {1, 1, 0, 12, 12, 12});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    }

                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(sWsHalfGm[slot * sSlotElems + mySOff], sUbMainWide, mySElems);
                    PipeBarrier<PIPE_MTE3>();
                    CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    sUbMte3Busy = true;
                } else {
                    CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(slot == 0U ? HR_FLAG_P_READY_0 : HR_FLAG_P_READY_1);
                }

                // Lookahead Pad(h + 2 -> slot) overlapped with DataCopy(pWs, sUbMain) MTE3!
                if (h + 2U < myHeads) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    const uint64_t wBit = padMte3Busy ? WAIT_MTE3_V_BIT : 0ULL;
                    padMte3Busy = false;
                    PadHeadQKVFp16NoInline(qAddr, kAddr, vAddr, wsAddr, td,
                                           static_cast<uint64_t>(coreIdx + (h + 2U) * usedCores) | (static_cast<uint64_t>(slot) << 32U) | FUSED_PAD_BIT | wBit);
                    if (asyncPad) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                        padMte3Busy = true;
                    }
                }
            }

            if (sUbMte3Busy) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if (padMte3Busy) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            PipeBarrier<PIPE_MTE3>();
            PipeBarrier<PIPE_V>();
        }
    }
};

} // namespace NsFlashAttention
#endif // FLASHATTENTION_H
