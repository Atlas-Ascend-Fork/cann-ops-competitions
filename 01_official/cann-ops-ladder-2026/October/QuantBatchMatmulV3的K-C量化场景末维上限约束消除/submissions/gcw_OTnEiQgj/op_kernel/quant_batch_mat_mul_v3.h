#ifndef QUANT_BATCH_MAT_MUL_V3_KERNEL_H
#define QUANT_BATCH_MAT_MUL_V3_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
#include "quant_batch_mat_mul_v3_tiling_key.h"

namespace NsQuantBatchMatMulV3 {

using namespace AscendC;

constexpr uint16_t CubeDoneFlag = 8U;

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline uint32_t Max(uint32_t a, uint32_t b)
{
    return a > b ? a : b;
}

__aicore__ inline uint16_t Align16U(uint32_t n, uint32_t a)
{
    return static_cast<uint16_t>((n + a - 1U) / a * a);
}

__aicore__ inline uint32_t Align32(uint32_t n, uint32_t a)
{
    return (n + a - 1U) / a * a;
}

__aicore__ inline __gm__ const CoreTilingSlot* GetAicTilingSlot(GM_ADDR tiling, uint32_t aicIdx)
{
    return &reinterpret_cast<__gm__ const QuantBatchMatMulV3TilingData*>(tiling)
                ->slots[aicIdx < MaxAicSlots ? aicIdx : 0U];
}

__aicore__ inline __gm__ const CoreTilingSlot* GetAivTilingSlot(GM_ADDR tiling, uint32_t aivIdx)
{
    return &reinterpret_cast<__gm__ const QuantBatchMatMulV3TilingData*>(tiling)
                ->slots[MaxAicSlots + (aivIdx < MaxAivSlots ? aivIdx : 0U)];
}

__aicore__ inline void InitAivState()
{
    SetAtomicNone();
    SetMaskNorm();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    set_vector_mask(~0ULL, ~0ULL);
#endif
}

__aicore__ inline void InitAicState()
{
    SetAtomicNone();
}

__aicore__ inline void ComputeKSlice(uint32_t K, uint32_t kUnit, uint32_t kParts, uint32_t kp,
                                     uint32_t& kStart, uint32_t& myK)
{
    const uint32_t totalUnits = (K + kUnit - 1U) / kUnit;
    const uint32_t baseUnits = totalUnits / kParts;
    const uint32_t remUnits = totalUnits % kParts;
    const uint32_t startUnit = kp * baseUnits + (kp < remUnits ? kp : remUnits);
    const uint32_t myUnits = baseUnits + (kp < remUnits ? 1U : 0U);
    kStart = startUnit * kUnit;
    if (kStart >= K) {
        kStart = K;
        myK = 0U;
    } else {
        const uint32_t end = kStart + myUnits * kUnit;
        myK = (end > K ? K : end) - kStart;
    }
}

__aicore__ inline void SyncAllAicToAllAiv_Aic()
{
    CrossCoreSetFlag<0x0, PIPE_FIX>(6);
    CrossCoreWaitFlag(6);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
}

__aicore__ inline void SyncAllAicToAllAiv_Aiv()
{
    CrossCoreWaitFlag(7);
}

template <bool AllowZStrip = false>
__aicore__ inline void LoadMatrixToL1(
    LocalTensor<int8_t>& l1Dst, const GlobalTensor<int8_t>& gmSrc,
    uint64_t baseOff, uint32_t rows, uint32_t cols, uint32_t ld, uint32_t dstNzRows,
    bool preferZStrip = false)
{
    if (rows == 0U || cols == 0U) {
        return;
    }
    if (ld <= 65535U) {
        if (ld == 32U && cols == 32U && ((baseOff & 31ULL) == 0ULL) && dstNzRows >= rows) {
            DataCopy(l1Dst, gmSrc[baseOff], rows * 32U);
            return;
        }
        if (ld == 16U && rows >= 32U && ((rows & 1U) == 0U) && ((baseOff & 15ULL) == 0ULL)) {
            Nd2NzParams p{1U, static_cast<uint16_t>(rows >> 1U), 16U, 0U,
                          32U, static_cast<uint16_t>(dstNzRows), 2U, 0U};
            DataCopy(l1Dst, gmSrc[baseOff], p);
            DataCopy(l1Dst[32U], gmSrc[baseOff + 16ULL], p);
            return;
        }
        if (rows <= 32U || cols <= 1024U) {
            Nd2NzParams p{1U, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols), 0U,
                          static_cast<uint16_t>(ld), static_cast<uint16_t>(dstNzRows), 1U, 0U};
            DataCopy(l1Dst, gmSrc[baseOff], p);
        } else {
            const uint32_t stripR = ((ld & 255U) == 0U || rows <= 80U) ? 32U : 16U;
            for (uint32_t r = 0U; r < rows; r += stripR) {
                const uint32_t rCnt = Min(stripR, rows - r);
                Nd2NzParams p{1U, static_cast<uint16_t>(rCnt), static_cast<uint16_t>(cols), 0U,
                              static_cast<uint16_t>(ld), static_cast<uint16_t>(dstNzRows), 1U, 0U};
                DataCopy(l1Dst[r * 32U], gmSrc[baseOff + static_cast<uint64_t>(r) * ld], p);
            }
        }
        return;
    }

    if (((baseOff & 3ULL) == 0ULL) && ((ld & 3U) == 0U) && ((cols & 3U) == 0U) && ((ld >> 2U) <= 65535U)) {
        const uint32_t cols32 = cols >> 2U;
        const uint32_t ld32 = ld >> 2U;
        GlobalTensor<int32_t> gm32;
        gm32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            const_cast<__gm__ int8_t*>(gmSrc.GetPhyAddr()) + baseOff));
        LocalTensor<int32_t> l1_32 = l1Dst.ReinterpretCast<int32_t>();
        if (((ld & 31U) == 16U) && ((rows & 1U) == 0U) && (rows >= 4U) &&
            (cols <= 4096U) && ((ld >> 1U) <= 65535U)) {
            Nd2NzParams p{1U, static_cast<uint16_t>(rows >> 1U), static_cast<uint16_t>(cols32), 0U,
                          static_cast<uint16_t>(ld >> 1U), static_cast<uint16_t>(dstNzRows), 2U, 0U};
            DataCopy(l1_32, gm32, p);
            DataCopy(l1_32[8U], gm32[ld32], p);
            return;
        }
        if (rows <= 32U || cols <= 1024U || (rows <= 112U && cols <= 2048U)) {
            Nd2NzParams p{1U, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols32), 0U,
                          static_cast<uint16_t>(ld32), static_cast<uint16_t>(dstNzRows), 1U, 0U};
            DataCopy(l1_32, gm32, p);
        } else {
            const uint32_t stripR = 32U;
            for (uint32_t r = 0U; r < rows; r += stripR) {
                const uint32_t rCnt = Min(stripR, rows - r);
                Nd2NzParams p{1U, static_cast<uint16_t>(rCnt), static_cast<uint16_t>(cols32), 0U,
                              static_cast<uint16_t>(ld32), static_cast<uint16_t>(dstNzRows), 1U, 0U};
                DataCopy(l1_32[r * 8U], gm32[static_cast<uint64_t>(r) * ld32], p);
            }
        }
        return;
    }

    if constexpr (AllowZStrip) {
        if (((baseOff & 1ULL) == 0ULL) && ((ld & 1U) == 0U) && ((cols & 1U) == 0U) && ((ld >> 1U) <= 65535U)) {
            const uint32_t cols16 = cols >> 1U;
            const uint32_t ld16 = ld >> 1U;
            GlobalTensor<int16_t> gm16;
            gm16.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(
                const_cast<__gm__ int8_t*>(gmSrc.GetPhyAddr()) + baseOff));
            LocalTensor<int16_t> l1_16 = l1Dst.ReinterpretCast<int16_t>();
            Nd2NzParams p{1U, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols16), 0U,
                          static_cast<uint16_t>(ld16), static_cast<uint16_t>(dstNzRows), 1U, 0U};
            DataCopy(l1_16, gm16, p);
            return;
        }
        if (preferZStrip && ((baseOff & 31ULL) == 0ULL) && ((ld & 31U) == 0U) && ((cols & 31U) == 0U)) {
            const uint32_t strideBlks = (ld - 32U) >> 5U;
            if (strideBlks <= 65535U) {
                const uint32_t nStrips = cols >> 5U;
                DataCopyParams dp{static_cast<uint16_t>(rows), 1U, static_cast<uint16_t>(strideBlks), 0U};
                for (uint32_t w1 = 0U; w1 < nStrips; ++w1) {
                    DataCopy(l1Dst[w1 * dstNzRows * 32U], gmSrc[baseOff + static_cast<uint64_t>(w1) * 32ULL], dp);
                }
                return;
            }
        }
    }

    Nd2NzParams p{1U, 1U, static_cast<uint16_t>(cols), 0U,
                  static_cast<uint16_t>(cols), static_cast<uint16_t>(dstNzRows), 1U, 0U};
    for (uint32_t r = 0U; r < rows; ++r) {
        DataCopy(l1Dst[r * 32U], gmSrc[baseOff + static_cast<uint64_t>(r) * ld], p);
    }
}

template <bool TX1>
__aicore__ inline void LoadX1TileToL1(
    LocalTensor<int8_t>& l1Dst, const GlobalTensor<int8_t>& aGm,
    uint32_t mOff, uint32_t kOff, uint32_t curM, uint32_t kLen,
    uint32_t M, uint32_t K, bool preferZStrip)
{
    if constexpr (!TX1) {
        const uint32_t curM16 = Align32(curM, 16U);
        const uint64_t off = static_cast<uint64_t>(mOff) * K + kOff;
        LoadMatrixToL1(l1Dst, aGm, off, curM, kLen, K, curM16, preferZStrip);
        if (curM == 1U) {
            LocalTensor<int8_t> row1 = l1Dst[32U];
            LoadMatrixToL1(row1, aGm, off, 1U, kLen, K, curM16, false);
        }
    } else {
        const uint32_t kLen32 = Align32(kLen, 32U);
        LoadMatrixToL1(l1Dst, aGm, static_cast<uint64_t>(kOff) * M + mOff, kLen, curM, M, kLen32, preferZStrip);
    }
}

template <bool TX2>
__aicore__ inline void LoadX2TileToL1(
    LocalTensor<int8_t>& l1Dst, const GlobalTensor<int8_t>& bGm,
    uint32_t kOff, uint32_t nOff, uint32_t kLen, uint32_t curN,
    uint32_t K, uint32_t N, bool preferZStrip)
{
    if constexpr (!TX2) {
        const uint32_t kLen32 = Align32(kLen, 32U);
        LoadMatrixToL1(l1Dst, bGm, static_cast<uint64_t>(kOff) * N + nOff, kLen, curN, N, kLen32, preferZStrip);
    } else {
        const uint32_t curN16 = Align32(curN, 16U);
        LoadMatrixToL1(l1Dst, bGm, static_cast<uint64_t>(nOff) * K + kOff, curN, kLen, K, curN16, preferZStrip);
    }
}

__aicore__ inline void StageFallbackAB(
    LocalTensor<int8_t>& l1A, LocalTensor<int8_t>& l1B,
    const GlobalTensor<int8_t>& aGm, const GlobalTensor<int8_t>& bGm,
    uint32_t row, uint32_t col, uint32_t kOff, uint32_t curM, uint32_t curN, uint32_t depth,
    uint32_t M, uint32_t N, uint32_t K, bool tx1, bool tx2)
{
    if (!tx1) {
        LoadX1TileToL1<false>(l1A, aGm, row, kOff, curM, depth, M, K, false);
    } else {
        LoadX1TileToL1<true>(l1A, aGm, row, kOff, curM, depth, M, K, false);
    }
    if (!tx2) {
        LoadX2TileToL1<false>(l1B, bGm, kOff, col, depth, curN, K, N, false);
    } else {
        LoadX2TileToL1<true>(l1B, bGm, kOff, col, depth, curN, K, N, false);
    }
}

template <bool TX1>
__aicore__ inline void LoadL1AToL0A(
    LocalTensor<int8_t>& l0A, const LocalTensor<int8_t>& l1A,
    uint32_t curM16, uint32_t curM32, uint32_t slabK32, uint32_t kRel, uint32_t curK)
{
    const uint32_t curKBlocks = (curK + 31U) >> 5U;
    if constexpr (!TX1) {
        const uint32_t mBlocks16 = curM16 >> 4U;
        const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks),
                                   static_cast<uint16_t>(mBlocks16), 0U, 0U, false, 0U};
        const uint32_t l1AOff = kRel * curM16;
        for (uint32_t mi = 0U; mi < mBlocks16; ++mi) {
            LoadData(l0A[mi * curKBlocks * 512U], l1A[l1AOff + mi * 512U], pLA);
        }
    } else {
        const uint32_t mBlocks32 = curM32 >> 5U;
        const LoadData2dTransposeParams pLA{0U, static_cast<uint8_t>(curKBlocks), 1U, 0U,
                                            static_cast<uint16_t>(curKBlocks - 1U), 0U};
        const uint32_t srcStep = slabK32 * 32U;
        const uint32_t dstStep = curKBlocks * 1024U;
        const uint32_t l1KOff = kRel * 32U;
        for (uint32_t mi = 0U; mi < mBlocks32; ++mi) {
            LoadDataWithTranspose(l0A[mi * dstStep], l1A[mi * srcStep + l1KOff], pLA);
        }
    }
}

template <bool TX2>
__aicore__ inline void LoadL1BToL0B(
    LocalTensor<int8_t>& l0B, const LocalTensor<int8_t>& l1B,
    uint32_t curN16, uint32_t curN32, uint32_t slabK32, uint32_t kRel, uint32_t curK)
{
    const uint32_t curKBlocks = (curK + 31U) >> 5U;
    if constexpr (!TX2) {
        const uint32_t nBlocks32 = curN32 >> 5U;
        if (nBlocks32 <= curKBlocks) {
            const uint16_t bDstGap = static_cast<uint16_t>(2U * nBlocks32 - 1U);
            const LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(curKBlocks), 1U, bDstGap, 0U, 0U};
            const uint32_t l1BSubOff = kRel * 32U;
            for (uint32_t ni = 0U; ni < nBlocks32; ++ni) {
                LoadDataWithTranspose(l0B[ni * 1024U], l1B[ni * slabK32 * 32U + l1BSubOff], pLB);
            }
        } else {
            const uint32_t dstKStep = (curN32 >> 4U) * 512U;
            const LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nBlocks32),
                                                static_cast<uint16_t>(slabK32 >> 5U), 1U, 0U, 0U};
            const uint32_t l1BSubOff = kRel * 32U;
            for (uint32_t ki = 0U; ki < curKBlocks; ++ki) {
                LoadDataWithTranspose(l0B[ki * dstKStep], l1B[l1BSubOff + ki * 1024U], pLB);
            }
        }
    } else {
        const uint32_t nBlocks16 = curN16 >> 4U;
        const uint32_t totalFra = curKBlocks * nBlocks16;
        const uint32_t l1BOff = kRel * curN16;
        if (totalFra <= 255U) {
            const LoadData2DParams pLB{0U, static_cast<uint8_t>(totalFra), 1U, 0U, 0U, false, 0U};
            LoadData(l0B, l1B[l1BOff], pLB);
        } else {
            for (uint32_t f = 0U; f < totalFra; f += 255U) {
                const uint8_t rep = static_cast<uint8_t>(Min(255U, totalFra - f));
                const LoadData2DParams pLB{0U, rep, 1U, 0U, 0U, false, 0U};
                LoadData(l0B[f * 512U], l1B[l1BOff + f * 512U], pLB);
            }
        }
    }
}

__aicore__ inline void PreZeroAccumAiv(
    GM_ADDR partials, uint32_t M, uint32_t rowStride, uint32_t slotStride, uint32_t atomGroups,
    uint32_t aivIdx, uint32_t aivNum)
{
    const uint32_t totalElems = (atomGroups > 1U)
                                    ? Align32(atomGroups * slotStride, 8U)
                                    : Align32(M * rowStride, 8U);
    const uint32_t totalChunks = (totalElems + 511U) >> 9U;
    const uint32_t activeAivs = Min(aivNum, Min(32U, totalChunks));
    if (aivIdx >= activeAivs) {
        return;
    }
    const uint32_t baseC = totalChunks / activeAivs;
    const uint32_t remC = totalChunks % activeAivs;
    const uint32_t c0 = aivIdx * baseC + Min(aivIdx, remC);
    const uint32_t cCnt = baseC + (aivIdx < remC ? 1U : 0U);
    const uint32_t e0 = c0 << 9U;
    const uint32_t eEnd = Min(totalElems, (c0 + cCnt) << 9U);
    if (eEnd > e0) {
        GlobalTensor<int32_t> partialGm;
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        const uint32_t myElems = eEnd - e0;
        const uint32_t chunkMax = 2048U;
        const uint32_t dupCnt = Min(chunkMax, myElems);
        LocalTensor<int32_t> ubZ(TPosition::VECCALC, 180224U, chunkMax);
        Duplicate(ubZ, 0, dupCnt);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        for (uint32_t done = 0U; done < myElems; done += chunkMax) {
            const uint32_t cur = Min(chunkMax, myElems - done);
            DataCopy(partialGm[e0 + done], ubZ, cur);
        }
    }
}

template <bool EnableBulkTree = false>
__aicore__ inline void EpilogueReduceRowsNN(
    GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR partials,
    uint32_t M, uint32_t N, uint32_t kParts, uint32_t rowStride, uint32_t slotStride,
    uint32_t usedAic, uint32_t grain, uint32_t chCount, uint32_t tkCount,
    uint32_t atomGroups, bool doPreZeroAndSignal, bool alreadyInited = false)
{
    if (!alreadyInited) {
        InitAivState();
    }
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aivNum = usedAic * 2U;

    if (atomGroups > 0U && doPreZeroAndSignal) {
        PreZeroAccumAiv(partials, M, rowStride, slotStride, atomGroups, aivIdx, aivNum);
        CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
        CrossCoreWaitFlag(14);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
    }

    const bool nAligned16 = (N == rowStride);
    uint32_t r0 = 0U, myRows = 0U;
    uint32_t c0 = 0U, myCols = N;
    bool active = false;
    bool singleRowSlice = false;

    if (M * N <= 256U) {
        if (aivIdx == 0U) {
            active = true;
            r0 = 0U;
            myRows = M;
        }
    } else if (M < aivNum && nAligned16 && (N % 16U == 0U)) {
        if (M >= 8U) {
            const uint32_t nChunks = (N >= 128U && M * 2U <= aivNum) ? 2U : 1U;
            const uint32_t totalTasks = M * nChunks;
            if (aivIdx < totalTasks) {
                active = true;
                singleRowSlice = (nChunks > 1U);
                r0 = aivIdx / nChunks;
                myRows = 1U;
                const uint32_t ci = aivIdx % nChunks;
                myCols = N / nChunks;
                c0 = ci * myCols;
            }
        } else {
            const uint32_t colChunks = N / 16U;
            const uint32_t totalTasks = M * colChunks;
            const uint32_t workers = Min(aivNum, totalTasks);
            if (aivIdx < workers) {
                active = true;
                if (M == 1U) {
                    const uint32_t base = colChunks / workers;
                    const uint32_t rem = colChunks % workers;
                    const uint32_t sc = aivIdx * base + Min(aivIdx, rem);
                    const uint32_t cnt = base + (aivIdx < rem ? 1U : 0U);
                    r0 = 0U;
                    myRows = 1U;
                    c0 = sc * 16U;
                    myCols = cnt * 16U;
                    singleRowSlice = true;
                } else if (aivIdx < M) {
                    r0 = aivIdx;
                    myRows = 1U;
                } else {
                    active = false;
                }
            }
        }
    } else {
        const uint32_t totalGroups = (M + grain - 1U) / grain;
        const uint32_t workers = Min(aivNum, totalGroups);
        if (aivIdx < workers) {
            const uint32_t baseG = totalGroups / workers;
            const uint32_t remG = totalGroups % workers;
            const uint32_t g0 = aivIdx * baseG + Min(aivIdx, remG);
            const uint32_t gCnt = baseG + (aivIdx < remG ? 1U : 0U);
            r0 = g0 * grain;
            const uint32_t rEnd = Min(M, (g0 + gCnt) * grain);
            myRows = (rEnd > r0) ? (rEnd - r0) : 0U;
            active = (myRows > 0U);
        }
    }

    if (!active) {
        SyncAllAicToAllAiv_Aiv();
        return;
    }

    GlobalTensor<float> channelGm, tokenGm;
    GlobalTensor<int32_t> partialGm;
    GlobalTensor<bfloat16_t> outGm;
    channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
    partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

    constexpr uint32_t MAX_SLICE = 2048U;
    LocalTensor<float> ubCh(TPosition::VECCALC, 0U, 256U);
    LocalTensor<float> ubTk(TPosition::VECCALC, 1024U, 256U);
    LocalTensor<float> ubScaleTile(TPosition::VECCALC, 2304U, MAX_SLICE);
    LocalTensor<float> ubTokenTile(TPosition::VECCALC, 10752U, MAX_SLICE);
    LocalTensor<int32_t> ubAcc(TPosition::VECCALC, 18944U, MAX_SLICE);
    LocalTensor<int32_t> ubP[4] = {
        LocalTensor<int32_t>(TPosition::VECCALC, 27264U, MAX_SLICE),
        LocalTensor<int32_t>(TPosition::VECCALC, 35584U, MAX_SLICE),
        LocalTensor<int32_t>(TPosition::VECCALC, 43904U, MAX_SLICE),
        LocalTensor<int32_t>(TPosition::VECCALC, 52224U, MAX_SLICE),
    };
    LocalTensor<float> ubF32(TPosition::VECCALC, 60544U, MAX_SLICE);
    LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 68864U, MAX_SLICE);

    const uint32_t stridePerRow = singleRowSlice ? myCols : rowStride;
    const uint32_t sliceElems = myRows * stridePerRow;
    const uint32_t sliceElems8 = Align32(sliceElems, 8U);
    const bool scalarChannel = (chCount == 1U);
    const bool scalarToken = (tkCount == 1U);

    if (sliceElems <= MAX_SLICE) {
        DataCopyPad(ubCh, channelGm, {1U, chCount * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        DataCopyPad(ubTk, tokenGm, {1U, tkCount * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (scalarChannel) {
            Duplicate(ubScaleTile, ubCh.GetValue(0), sliceElems8);
        } else if (singleRowSlice) {
            DataCopy(ubScaleTile, ubCh[c0], myCols);
        } else {
            for (uint32_t r = 0U; r < myRows; ++r) {
                DataCopy(ubScaleTile[r * rowStride], ubCh, rowStride);
            }
        }
        if (scalarToken) {
            Duplicate(ubTokenTile, ubTk.GetValue(0), sliceElems8);
        } else {
            for (uint32_t r = 0U; r < myRows; ++r) {
                Duplicate(ubTokenTile[r * stridePerRow], ubTk.GetValue(r0 + r), stridePerRow);
            }
        }
        PipeBarrier<PIPE_V>();
        Mul(ubScaleTile, ubScaleTile, ubTokenTile, sliceElems8);
        PipeBarrier<PIPE_V>();
    }

    SyncAllAicToAllAiv_Aiv();

    const uint64_t baseOff = static_cast<uint64_t>(r0) * rowStride + c0;
    const uint32_t copyCnt = sliceElems8;
    const uint32_t reduceParts = (atomGroups > 0U) ? atomGroups : kParts;

    if (reduceParts == 1U) {
        DataCopy(ubAcc, partialGm[baseOff], copyCnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else if (M * N <= 256U && baseOff == 0ULL && reduceParts * slotStride <= 16384U &&
               (reduceParts & (reduceParts - 1U)) == 0U && reduceParts >= 2U) {
        LocalTensor<int32_t> ubAll(TPosition::VECCALC, 75776U, 16384U);
        DataCopy(ubAll, partialGm[0], reduceParts * slotStride);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t stride = reduceParts >> 1U; stride > 1U; stride >>= 1U) {
            for (uint32_t j = 0U; j < stride; ++j) {
                Add(ubAll[j * slotStride], ubAll[j * slotStride], ubAll[(j + stride) * slotStride], copyCnt);
            }
            PipeBarrier<PIPE_V>();
        }
        Add(ubAcc, ubAll[0], ubAll[slotStride], copyCnt);
        PipeBarrier<PIPE_V>();
    } else if constexpr (EnableBulkTree) {
        const uint32_t bulkStride = ((copyCnt & 127U) == 0U) ? (copyCnt + 8U) : copyCnt;
        if (reduceParts >= 8U && reduceParts <= 32U && reduceParts * bulkStride <= 28672U) {
            LocalTensor<int32_t> ubBulk(TPosition::VECCALC, 76032U, 28672U);
            const uint32_t pStart = aivIdx % reduceParts;
            const uint32_t numG = (reduceParts + 3U) >> 2U;

            for (uint32_t j = 0U; j < 4U; ++j) {
                uint32_t kp = pStart + j;
                if (kp >= reduceParts) kp -= reduceParts;
                DataCopy(ubBulk[j * bulkStride], partialGm[static_cast<uint64_t>(kp) * slotStride + baseOff], copyCnt);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t g = 0U; g < numG; ++g) {
                if (g + 1U < numG) {
                    const uint32_t baseN = (g + 1U) << 2U;
                    const uint32_t cntN = Min(4U, reduceParts - baseN);
                    for (uint32_t j = 0U; j < cntN; ++j) {
                        uint32_t kp = pStart + baseN + j;
                        if (kp >= reduceParts) kp -= reduceParts;
                        DataCopy(ubBulk[(baseN + j) * bulkStride],
                                 partialGm[static_cast<uint64_t>(kp) * slotStride + baseOff], copyCnt);
                    }
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(g + 1U));
                }
                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(g));
                if (g == 0U) {
                    Add(ubP[0], ubBulk[0U], ubBulk[bulkStride], copyCnt);
                    Add(ubP[1], ubBulk[2U * bulkStride], ubBulk[3U * bulkStride], copyCnt);
                } else if (g == 1U) {
                    Add(ubP[2], ubBulk[4U * bulkStride], ubBulk[5U * bulkStride], copyCnt);
                    Add(ubP[3], ubBulk[6U * bulkStride], ubBulk[7U * bulkStride], copyCnt);
                    PipeBarrier<PIPE_V>();
                } else {
                    const uint32_t base = g << 2U;
                    const uint32_t cnt = Min(4U, reduceParts - base);
                    for (uint32_t j = 0U; j < cnt; ++j) {
                        Add(ubP[j], ubP[j], ubBulk[(base + j) * bulkStride], copyCnt);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            Add(ubP[0], ubP[0], ubP[1], copyCnt);
            Add(ubP[2], ubP[2], ubP[3], copyCnt);
            PipeBarrier<PIPE_V>();
            Add(ubAcc, ubP[0], ubP[2], copyCnt);
            PipeBarrier<PIPE_V>();
        } else {
            const uint32_t pStart = aivIdx % reduceParts;
            const uint32_t preN = Min(4U, reduceParts);
            for (uint32_t i = 0U; i < preN; ++i) {
                uint32_t kp = pStart + i;
                if (kp >= reduceParts) kp -= reduceParts;
                DataCopy(ubP[i], partialGm[static_cast<uint64_t>(kp) * slotStride + baseOff], copyCnt);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(i));
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Add(ubAcc, ubP[0], ubP[1], copyCnt);
            if (reduceParts > 4U) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (reduceParts > 5U) SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 2U; i < reduceParts; ++i) {
                const uint32_t slot = i & 3U;
                const uint32_t pf = i + 2U;
                if (pf < reduceParts && pf >= 4U) {
                    const uint32_t pfSlot = pf & 3U;
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(pfSlot));
                    uint32_t kp = pStart + pf;
                    if (kp >= reduceParts) kp -= reduceParts;
                    DataCopy(ubP[pfSlot], partialGm[static_cast<uint64_t>(kp) * slotStride + baseOff], copyCnt);
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(pfSlot));
                }
                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                Add(ubAcc, ubAcc, ubP[slot], copyCnt);
                if (i + 4U < reduceParts) SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                PipeBarrier<PIPE_V>();
            }
        }
    } else {
        const uint32_t pStart = aivIdx % reduceParts;
        const uint32_t preN = Min(4U, reduceParts);
        for (uint32_t i = 0U; i < preN; ++i) {
            uint32_t kp = pStart + i;
            if (kp >= reduceParts) kp -= reduceParts;
            DataCopy(ubP[i], partialGm[static_cast<uint64_t>(kp) * slotStride + baseOff], copyCnt);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(i));
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Add(ubAcc, ubP[0], ubP[1], copyCnt);
        if (reduceParts > 4U) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if (reduceParts > 5U) SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 2U; i < reduceParts; ++i) {
            const uint32_t slot = i & 3U;
            const uint32_t pf = i + 2U;
            if (pf < reduceParts && pf >= 4U) {
                const uint32_t pfSlot = pf & 3U;
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(pfSlot));
                uint32_t kp = pStart + pf;
                if (kp >= reduceParts) kp -= reduceParts;
                DataCopy(ubP[pfSlot], partialGm[static_cast<uint64_t>(kp) * slotStride + baseOff], copyCnt);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(pfSlot));
            }
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            Add(ubAcc, ubAcc, ubP[slot], copyCnt);
            if (i + 4U < reduceParts) SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
            PipeBarrier<PIPE_V>();
        }
    }

    Cast(ubF32, ubAcc, RoundMode::CAST_NONE, copyCnt);
    PipeBarrier<PIPE_V>();
    Mul(ubF32, ubF32, ubScaleTile, copyCnt);
    PipeBarrier<PIPE_V>();
    Cast(ubOut, ubF32, RoundMode::CAST_RINT, copyCnt);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    if (nAligned16) {
        DataCopy(outGm[static_cast<uint64_t>(r0) * N + c0], ubOut, sliceElems);
    } else if ((N & 15U) == 0U && (rowStride & 15U) == 0U) {
        DataCopyParams pOut{static_cast<uint16_t>(myRows), static_cast<uint16_t>(N >> 4U),
                            static_cast<uint16_t>((rowStride - N) >> 4U), 0U};
        DataCopy(outGm[static_cast<uint64_t>(r0) * N], ubOut, pOut);
    } else {
        for (uint32_t r = 0U; r < myRows; ++r) {
            DataCopyPad(outGm[static_cast<uint64_t>(r0 + r) * N], ubOut[r * rowStride],
                        {1U, N * 2U, 0U, 0U, 0U});
        }
    }
}

__aicore__ inline void RunGeneralFallback(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, const CoreTilingSlot& data)
{
    constexpr uint32_t TM = FallbackTileM;
    constexpr uint32_t TN = FallbackTileN;
    constexpr uint32_t TK = FallbackTileK;
    constexpr uint32_t A_BYTES = TM * TK;
    constexpr uint32_t B_BYTES = TN * TK;
    constexpr uint32_t L1_SLOT = A_BYTES + B_BYTES;
    constexpr uint32_t RING_SLOTS = 2U;
    constexpr uint32_t SLOT_ELEMS = TM * TN;
    constexpr uint32_t RING_STRIDE = RING_SLOTS * SLOT_ELEMS;

    const bool tx1 = (data.txFlags & 1U) != 0U;
    const bool tx2 = (data.txFlags & 2U) != 0U;
    const uint32_t M = data.m;
    const uint32_t N = data.n;
    const uint32_t K = data.k;
    const uint32_t usedAic = data.usedAic;
    const uint32_t nTiles = data.nTiles;
    const uint32_t taskCount = data.taskCount;
    const uint32_t tilesPerTask = data.tilesPerTask;

    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx >= usedAic) {
            return;
        }
        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> pGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

        LocalTensor<int8_t> l1A[2] = {
            LocalTensor<int8_t>(TPosition::A1, 0U, A_BYTES),
            LocalTensor<int8_t>(TPosition::A1, L1_SLOT, A_BYTES)
        };
        LocalTensor<int8_t> l1B[2] = {
            LocalTensor<int8_t>(TPosition::B1, A_BYTES, B_BYTES),
            LocalTensor<int8_t>(TPosition::B1, L1_SLOT + A_BYTES, B_BYTES)
        };
        LocalTensor<int8_t> l0A(TPosition::A2, 0U, A_BYTES);
        LocalTensor<int8_t> l0B(TPosition::B2, 0U, B_BYTES);
        LocalTensor<int32_t> l0C(TPosition::CO1, 0U, SLOT_ELEMS);

        uint32_t tileIter = 0U;
        for (uint32_t task = blkIdx; task < taskCount; task += usedAic) {
            const uint32_t tEnd = (task + 1U) * tilesPerTask;
            for (uint32_t tile = task * tilesPerTask; tile < tEnd; ++tile, ++tileIter) {
                const uint32_t row = (tile / nTiles) * TM;
                const uint32_t col = (tile % nTiles) * TN;
                const uint32_t curM = Min(TM, M - row);
                const uint32_t curN = Min(TN, N - col);
                const uint32_t curM16 = Align32(curM, 16U);
                const uint32_t curM32 = Align32(curM, 32U);
                const uint32_t curN16 = Align32(curN, 16U);
                const uint32_t curN32 = Align32(curN, 32U);

                StageFallbackAB(l1A[0], l1B[0], aGm, bGm, row, col, 0U, curM, curN, Min(TK, K),
                                M, N, K, tx1, tx2);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                uint32_t slot = 0U;
                for (uint32_t kOff = 0U; kOff < K; kOff += TK, slot ^= 1U) {
                    const bool hasNext = (kOff + TK < K);
                    const event_t curEv = static_cast<event_t>(slot);
                    const event_t nxtEv = static_cast<event_t>(slot ^ 1U);
                    if (hasNext) {
                        if (kOff != 0U) {
                            WaitFlag<HardEvent::MTE1_MTE2>(nxtEv);
                        }
                        StageFallbackAB(l1A[slot ^ 1U], l1B[slot ^ 1U], aGm, bGm,
                                        row, col, kOff + TK, curM, curN, Min(TK, K - (kOff + TK)),
                                        M, N, K, tx1, tx2);
                        SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
                    }
                    const uint32_t depth = Min(TK, K - kOff);
                    const uint32_t depth32 = Align32(depth, 32U);
                    WaitFlag<HardEvent::MTE2_MTE1>(curEv);
                    if (kOff != 0U) {
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                    if (!tx1) {
                        LoadL1AToL0A<false>(l0A, l1A[slot], curM16, curM32, depth32, 0U, depth);
                    } else {
                        LoadL1AToL0A<true>(l0A, l1A[slot], curM16, curM32, depth32, 0U, depth);
                    }
                    if (!tx2) {
                        LoadL1BToL0B<false>(l0B, l1B[slot], curN16, curN32, depth32, 0U, depth);
                    } else {
                        LoadL1BToL0B<true>(l0B, l1B[slot], curN16, curN32, depth32, 0U, depth);
                    }
                    if (kOff + 2U * TK < K) {
                        SetFlag<HardEvent::MTE1_MTE2>(curEv);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                    PipeBarrier<PIPE_M>();
                    MmadParams mm{};
                    mm.m = static_cast<uint16_t>(curM == 1U ? 2U : curM);
                    mm.n = static_cast<uint16_t>(tx2 ? curN16 : curN32);
                    mm.k = static_cast<uint16_t>(depth);
                    mm.cmatrixInitVal = (kOff == 0U);
                    Mmad(l0C, l0A, l0B, mm);
                    PipeBarrier<PIPE_M>();
                    if (hasNext) {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                }

                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                if (tileIter >= RING_SLOTS) {
                    CrossCoreWaitFlag(9);
                }
                const uint32_t rSlot = tileIter & 1U;
                FixpipeParamsV220 fx{};
                fx.mSize = static_cast<uint16_t>(curM);
                fx.nSize = static_cast<uint16_t>(curN16);
                fx.srcStride = static_cast<uint16_t>(curM16);
                fx.dstStride = TN;
                fx.ndNum = 1U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pGm[static_cast<uint64_t>(blkIdx) * RING_STRIDE + static_cast<uint64_t>(rSlot) * SLOT_ELEMS],
                    l0C, fx);
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                PipeBarrier<PIPE_ALL>();
            }
        }
        const uint32_t pending = Min(RING_SLOTS, tileIter);
        for (uint32_t d = 0U; d < pending; ++d) {
            CrossCoreWaitFlag(9);
        }
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t core = aivIdx >> 1U;
        const uint32_t peer = aivIdx & 1U;
        if (core >= usedAic) {
            return;
        }

        GlobalTensor<float> channelGm, tokenGm;
        GlobalTensor<int32_t> partialGm;
        GlobalTensor<bfloat16_t> outGm;
        channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<int32_t> ubAcc(TPosition::VECCALC, 0U, TN);
        LocalTensor<float> ubF32(TPosition::VECCALC, 512U, TN);
        LocalTensor<float> ubCh(TPosition::VECCALC, 1024U, TN);
        LocalTensor<float> ubTk(TPosition::VECCALC, 1536U, TM);
        LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 2048U, TN);

        const bool scalarCh = (data.channelScaleCount == 1U);
        const bool scalarTk = (data.tokenScaleCount == 1U);
        float chScalarVal = 1.0f;
        float tkScalarVal = 1.0f;
        if (scalarCh) {
            DataCopyPad(ubCh, channelGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        }
        if (scalarTk) {
            DataCopyPad(ubTk, tokenGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        }
        if (scalarCh || scalarTk) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            if (scalarCh) chScalarVal = ubCh.GetValue(0);
            if (scalarTk) tkScalarVal = ubTk.GetValue(0);
        }

        const uint32_t grain = data.outputRowGrain;
        uint32_t tileIter = 0U;
        for (uint32_t task = core; task < taskCount; task += usedAic) {
            const uint32_t tEnd = (task + 1U) * tilesPerTask;
            for (uint32_t tile = task * tilesPerTask; tile < tEnd; ++tile, ++tileIter) {
                const uint32_t rowBase = (tile / nTiles) * TM;
                const uint32_t col = (tile % nTiles) * TN;
                const uint32_t curM = Min(TM, M - rowBase);
                const uint32_t curN = Min(TN, N - col);
                const uint32_t curN16 = Align32(curN, 16U);

                const uint32_t groups = (curM + grain - 1U) / grain;
                const uint32_t first = (peer * groups / 2U) * grain;
                const uint32_t last = Min(curM, ((peer + 1U) * groups / 2U) * grain);
                const uint32_t rSlot = tileIter & 1U;

                if (first < last) {
                    if (!scalarCh) {
                        DataCopyPad(ubCh, channelGm[col], {1U, curN * 4U, 0U, 0U, 0U},
                                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                    }
                    if (!scalarTk) {
                        DataCopyPad(ubTk, tokenGm[rowBase], {1U, curM * 4U, 0U, 0U, 0U},
                                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                    }
                    if (!scalarCh || !scalarTk) {
                        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    }
                }

                CrossCoreWaitFlag(8);
                const uint64_t slotBase = static_cast<uint64_t>(core) * RING_STRIDE +
                                          static_cast<uint64_t>(rSlot) * SLOT_ELEMS;
                for (uint32_t r = first; r < last; ++r) {
                    DataCopy(ubAcc, partialGm[slotBase + r * TN], curN16);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    Cast(ubF32, ubAcc, RoundMode::CAST_NONE, curN16);
                    PipeBarrier<PIPE_V>();
                    const float tkVal = scalarTk ? tkScalarVal : ubTk.GetValue(r);
                    if (scalarCh) {
                        Muls(ubF32, ubF32, chScalarVal * tkVal, curN16);
                    } else {
                        Mul(ubF32, ubF32, ubCh, curN16);
                        PipeBarrier<PIPE_V>();
                        Muls(ubF32, ubF32, tkVal, curN16);
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(ubOut, ubF32, RoundMode::CAST_RINT, curN16);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopyPad(outGm[static_cast<uint64_t>(rowBase + r) * N + col], ubOut,
                                {1U, curN * 2U, 0U, 0U, 0U});
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
            }
        }
    }
}

}

#include "qbm_bigk.h"
#include "qbm_stream_cv.h"

#endif
