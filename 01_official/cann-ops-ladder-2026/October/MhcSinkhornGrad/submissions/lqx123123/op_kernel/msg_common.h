#ifndef MSG_COMMON_H
#define MSG_COMMON_H

#define K_MAX_SHAPE_DIM 0
#define L2_CACHE_HINT
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mhc_sinkhorn_grad_tiling_data.h"
#include "mhc_sinkhorn_grad_tiling_key.h"

namespace NsMhcSinkhornGrad {

using namespace AscendC;

__aicore__ inline uint32_t UnpackUsedCores(uint32_t meta) { return meta & 0xFFU; }
__aicore__ inline uint32_t UnpackTileSamples(uint32_t meta) { return (meta >> 16U) & 0xFFFFU; }

__aicore__ inline uint32_t CeilAlign4(uint32_t x) { return (x + 3U) & ~3U; }
__aicore__ inline uint32_t CeilAlign8(uint32_t x) { return (x + 7U) & ~7U; }
__aicore__ inline uint32_t CeilAlign16(uint32_t x) { return (x + 15U) & ~15U; }
__aicore__ inline uint32_t CeilAlign64(uint32_t x) { return (x + 63U) & ~63U; }

__aicore__ inline void InitVecCtrlFast()
{
    constexpr uint64_t kResetCtrlBits = (3ULL << 6U) | (1ULL << 56U);
    set_ctrl(get_ctrl() & ~kResetCtrlBits);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void Load1DF32(LocalTensor<float>& dst, const GlobalTensor<float>& src,
                                 uint32_t count, bool aligned32B, float padVal = 0.0f)
{
    if (aligned32B && ((count & 7U) == 0U)) {
        DataCopy(dst, src, count);
    } else {
        const uint8_t rPad = static_cast<uint8_t>((8U - (count & 7U)) & 7U);
        DataCopyExtParams cp{};
        cp.blockCount = 1U;
        cp.blockLen = count * 4U;
        cp.srcStride = 0U;
        cp.dstStride = 0U;
        cp.rsv = 0U;
        DataCopyPadExtParams<float> pp{};
        pp.isPad = (rPad > 0U);
        pp.leftPadding = 0U;
        pp.rightPadding = rPad;
        pp.paddingValue = padVal;
        DataCopyPad(dst, src, cp, pp);
    }
}

__aicore__ inline void Store1DF32(const GlobalTensor<float>& dst, LocalTensor<float>& src,
                                  uint32_t count, bool aligned32B)
{
    if (aligned32B && ((count & 7U) == 0U)) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams cp{};
        cp.blockCount = 1U;
        cp.blockLen = count * 4U;
        cp.srcStride = 0U;
        cp.dstStride = 0U;
        cp.rsv = 0U;
        DataCopyPad(dst, src, cp);
    }
}

__aicore__ inline void IssueDenomStage1NoBarrier(LocalTensor<float>& ubInvS,
                                                 LocalTensor<float>& ubSHi,
                                                 const LocalTensor<float>& ubS,
                                                 const LocalTensor<float>& ubOnes64,
                                                 const LocalTensor<uint16_t>& ubMaskHiU16,
                                                 uint32_t vecElems)
{
    const uint8_t reps64 = static_cast<uint8_t>((vecElems + 63U) >> 6U);
    const BinaryRepeatParams rpOnesBrc{1U, 0U, 1U, 8U, 0U, 8U};
    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};

    Div(ubInvS, ubOnes64, ubS, 64ULL, reps64, rpOnesBrc);
    And<uint16_t>(ubSHi.ReinterpretCast<uint16_t>(), ubS.ReinterpretCast<uint16_t>(),
                  ubMaskHiU16, 128ULL, reps64, rpMask);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
}

// Returns true if any element in ubSrc[0..elemCount) is non-finite (Inf/NaN) or has |x| >= thresh.
// Uses EVENT_ID3 on V_S / S_V so in-flight MTE2_V(EVENT_ID0/1/2) prefetches remain undisturbed.
__aicore__ inline bool HasExtremeOrNonFiniteF32(const LocalTensor<float>& ubSrc,
                                                LocalTensor<float> ubAbsScratch,
                                                LocalTensor<uint8_t> ubSelU8,
                                                uint32_t elemCount,
                                                float thresh = 1e14f)
{
    const uint32_t al256 = (elemCount + 255U) & ~255U;
    const uint32_t maskBytes = al256 >> 3U;
    const uint32_t maskU16 = maskBytes >> 1U;

    LocalTensor<int32_t> s0I32 = ubSelU8.ReinterpretCast<int32_t>();
    LocalTensor<uint16_t> s0U16 = ubSelU8.ReinterpretCast<uint16_t>();
    LocalTensor<uint64_t> s0U64 = ubSelU8.ReinterpretCast<uint64_t>();

    Duplicate<int32_t>(s0I32, -1, static_cast<int32_t>(maskBytes >> 2U));
    if (al256 > elemCount) {
        const uint32_t tailBase = elemCount & ~7U;
        Duplicate<float>(ubAbsScratch[tailBase], 0.0f, al256 - tailBase);
        PipeBarrier<PIPE_V>();
    }
    SetMaskNorm();
    Abs(ubAbsScratch, ubSrc, elemCount);
    PipeBarrier<PIPE_V>();

    Compares(ubSelU8, ubAbsScratch, thresh, CMPMODE::LT, al256);
    PipeBarrier<PIPE_V>();

    uint32_t rem = maskU16;
    #pragma clang loop unroll(disable)
    while (rem > 16U) {
        const uint32_t half = ((rem >> 1U) + 15U) & ~15U;
        And<uint16_t>(s0U16, s0U16, s0U16[half], rem - half);
        PipeBarrier<PIPE_V>();
        rem = half;
    }

    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    const uint64_t allOk = s0U64.GetValue(0U) & s0U64.GetValue(1U) & s0U64.GetValue(2U) & s0U64.GetValue(3U);
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    return (allOk != ~0ULL);
}

__aicore__ inline void SelectSafeFromAbs(LocalTensor<float>& ubGOut,
                                         const LocalTensor<float>& ubQDek,
                                         const LocalTensor<float>& ubQ0,
                                         LocalTensor<float>& ubAbs,
                                         LocalTensor<uint8_t>& ubSel0U8,
                                         LocalTensor<uint8_t>& ubSel1U8,
                                         uint32_t matElems)
{
    const uint32_t al64 = CeilAlign64(matElems);
    const uint32_t maskWords = ((al64 + 255U) & ~255U) >> 4U;
    Abs(ubAbs, ubQDek, al64);
    PipeBarrier<PIPE_V>();
    Compares(ubSel0U8, ubAbs, 1e-30f, CMPMODE::GT, al64);
    Compares(ubSel1U8, ubAbs, 3.402e38f, CMPMODE::LT, al64);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint16_t> s0U16 = ubSel0U8.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> s1U16 = ubSel1U8.ReinterpretCast<uint16_t>();
    And<uint16_t>(s0U16, s0U16, s1U16, maskWords);
    PipeBarrier<PIPE_V>();
    Select(ubGOut, ubSel0U8, ubQDek, ubQ0, SELMODE::VSEL_TENSOR_TENSOR_MODE, al64);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
}

// Disjoint-Bank Flat Dual-Scratch 4-term Dekker exact division:
// Requires: ubG (EVEN), ubQHi (EVEN), ubQLo (EVEN); ubQ0 (ODD), ubT1 (ODD), ubT2 (ODD), ubBrcInv/SHi/SLo (ODD)
__aicore__ inline void DekkerDivFlatDualScratch(LocalTensor<float>& ubG,
                                                const LocalTensor<float>& ubBrcInv,
                                                const LocalTensor<float>& ubBrcSHi,
                                                const LocalTensor<float>& ubBrcSLo,
                                                LocalTensor<float>& ubQ0,
                                                LocalTensor<float>& ubQHi,
                                                LocalTensor<float>& ubQLo,
                                                LocalTensor<float>& ubT1,
                                                LocalTensor<float>& ubT2,
                                                LocalTensor<uint8_t>& ubSel0U8,
                                                LocalTensor<uint8_t>& ubSel1U8,
                                                const LocalTensor<uint16_t>& ubMaskHiU16,
                                                uint8_t reps64,
                                                uint32_t matElems,
                                                bool safeMode)
{
    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};

    And<uint16_t>(ubQHi.ReinterpretCast<uint16_t>(), ubQ0.ReinterpretCast<uint16_t>(),
                  ubMaskHiU16, 128ULL, reps64, rpMask);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    Sub(ubQLo, ubQ0, ubQHi, matElems);
    Mul(ubT1, ubQHi, ubBrcSHi, matElems);
    Mul(ubT2, ubQHi, ubBrcSLo, matElems);
    PipeBarrier<PIPE_V>();

    Sub(ubG, ubG, ubT1, matElems);
    Mul(ubT1, ubQLo, ubBrcSHi, matElems);
    PipeBarrier<PIPE_V>();

    Sub(ubG, ubG, ubT2, matElems);
    Mul(ubT2, ubQLo, ubBrcSLo, matElems);
    PipeBarrier<PIPE_V>();

    Sub(ubG, ubG, ubT1, matElems);
    PipeBarrier<PIPE_V>();
    Sub(ubG, ubG, ubT2, matElems);
    PipeBarrier<PIPE_V>();

    Mul(ubG, ubG, ubBrcInv, matElems);
    PipeBarrier<PIPE_V>();

    if (safeMode) {
        Add(ubT1, ubQ0, ubG, matElems);
        PipeBarrier<PIPE_V>();
        SelectSafeFromAbs(ubG, ubT1, ubQ0, ubQLo, ubSel0U8, ubSel1U8, matElems);
    } else {
        Add(ubG, ubQ0, ubG, matElems);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }
}

} // namespace NsMhcSinkhornGrad

#endif // MSG_COMMON_H
