#ifndef QUANT_BATCH_MAT_MUL_V3_KERNEL_H
#define QUANT_BATCH_MAT_MUL_V3_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
#include "quant_batch_mat_mul_v3_tiling_key.h"

namespace NsQuantBatchMatMulV3 {

using namespace AscendC;

constexpr uint32_t ABytes = TileM * TileK;
constexpr uint32_t BBytes = TileN * TileK;
constexpr uint32_t L1SlotBytes = ABytes + BBytes;
constexpr uint16_t CubeDone = 8;

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline uint16_t Align(uint32_t n, uint32_t a)
{
    return static_cast<uint16_t>((n + a - 1U) / a * a);
}

__aicore__ inline uint32_t Align32(uint32_t n, uint32_t a)
{
    return (n + a - 1U) / a * a;
}

__aicore__ inline __gm__ const CoreTilingSlot* GetAicTilingSlot(GM_ADDR tiling, uint32_t aicIdx)
{
    return &reinterpret_cast<__gm__ const QuantBatchMatMulV3TilingData*>(tiling)->slots[aicIdx < 20U ? aicIdx : 0U];
}

__aicore__ inline __gm__ const CoreTilingSlot* GetAivTilingSlot(GM_ADDR tiling, uint32_t aivIdx)
{
    return &reinterpret_cast<__gm__ const QuantBatchMatMulV3TilingData*>(tiling)->slots[20U + (aivIdx < 44U ? aivIdx : 0U)];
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

__aicore__ inline void LoadX1Nd2NzTiled(
    LocalTensor<int8_t>& l1A, GlobalTensor<int8_t>& aGm,
    uint32_t mOff, uint32_t curM, uint32_t curM16, uint32_t kOff, uint32_t kLen, uint32_t K)
{
    const uint32_t stripM = ((K & 255U) == 0U) ? curM : ((curM <= 80U) ? 32U : 16U);
    for (uint32_t r = 0U; r < curM; r += stripM) {
        const uint32_t rCnt = Min(stripM, curM - r);
        Nd2NzParams pA{1U, static_cast<uint16_t>(rCnt), static_cast<uint16_t>(kLen), 0U,
                       static_cast<uint16_t>(K), static_cast<uint16_t>(curM16), 1U, 0U};
        DataCopy(l1A[r * 32U], aGm[static_cast<uint64_t>(mOff + r) * K + kOff], pA);
    }
}

__aicore__ inline void LoadX2Nd2Nz(
    LocalTensor<int8_t>& l1B, GlobalTensor<int8_t>& bGm, GM_ADDR x2,
    uint32_t kOff, uint32_t depth, uint32_t N)
{
    const uint16_t d = static_cast<uint16_t>(depth);
    const uint16_t d32 = Align(depth, 32U);
    if ((N & 31U) == 0U) {
        Nd2NzParams pB{1U, d, static_cast<uint16_t>(N), 0U, static_cast<uint16_t>(N), d32, 1U, 0U};
        DataCopy(l1B, bGm[static_cast<uint64_t>(kOff) * N], pB);
    } else {
        const uint32_t n4 = N >> 2U;
        GlobalTensor<int32_t> bGm32;
        bGm32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x2));
        Nd2NzParams pB{1U, d, static_cast<uint16_t>(n4), 0U, static_cast<uint16_t>(n4), d32, 1U, 0U};
        DataCopy(l1B.ReinterpretCast<int32_t>(), bGm32[static_cast<uint64_t>(kOff) * n4], pB);
    }
}

__aicore__ inline void LoadL1BToL0B(
    LocalTensor<int8_t>& l0B, const LocalTensor<int8_t>& l1B,
    uint32_t nBlocks32, uint32_t curKBlocks, uint32_t slabDepth32, uint32_t l1BSubOff)
{
    if (nBlocks32 <= curKBlocks) {
        const uint16_t bDstGap = static_cast<uint16_t>(2U * nBlocks32 - 1U);
        const LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(curKBlocks), 1U, bDstGap, 0U, 0U};
        for (uint32_t ni = 0U; ni < nBlocks32; ++ni) {
            LoadDataWithTranspose(l0B[ni * 1024U], l1B[ni * slabDepth32 * 32U + l1BSubOff], pLB);
        }
    } else {
        const uint32_t dstKStep = nBlocks32 * 1024U;
        const LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nBlocks32),
                                            static_cast<uint16_t>(slabDepth32 >> 5U), 1U, 0U, 0U};
        for (uint32_t ki = 0U; ki < curKBlocks; ++ki) {
            LoadDataWithTranspose(l0B[ki * dstKStep], l1B[l1BSubOff + ki * 1024U], pLB);
        }
    }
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
            uint32_t nChunks = 1U;
            if (N >= 256U && M * 4U <= aivNum) {
                nChunks = 4U;
            } else if (N >= 128U && M * 2U <= aivNum) {
                nChunks = 2U;
            }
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
        if (reduceParts >= 8U && reduceParts <= 32U && reduceParts * bulkStride <= 28672U &&
            slotStride >= copyCnt && ((slotStride - copyCnt) >> 3U) <= 65535U) {
            LocalTensor<int32_t> ubBulk(TPosition::VECCALC, 76032U, 28672U);
            const uint32_t pStart = aivIdx % reduceParts;
            const uint32_t w0 = reduceParts >> 1U;
            const uint32_t w1 = reduceParts - w0;
            const uint32_t p1 = (pStart + w0 < reduceParts) ? (pStart + w0) : (pStart + w0 - reduceParts);
            const uint16_t blkLen = static_cast<uint16_t>(copyCnt >> 3U);
            const uint16_t srcGap = static_cast<uint16_t>((slotStride - copyCnt) >> 3U);
            const uint16_t dstGap = static_cast<uint16_t>((bulkStride - copyCnt) >> 3U);

            const uint32_t c0A = Min(w0, reduceParts - pStart);
            DataCopy(ubBulk[0U], partialGm[static_cast<uint64_t>(pStart) * slotStride + baseOff],
                     DataCopyParams{static_cast<uint16_t>(c0A), blkLen, srcGap, dstGap});
            if (c0A < w0) {
                DataCopy(ubBulk[c0A * bulkStride], partialGm[baseOff],
                         DataCopyParams{static_cast<uint16_t>(w0 - c0A), blkLen, srcGap, dstGap});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            const uint32_t w1Base = w0 * bulkStride;
            const uint32_t c1A = Min(w1, reduceParts - p1);
            DataCopy(ubBulk[w1Base], partialGm[static_cast<uint64_t>(p1) * slotStride + baseOff],
                     DataCopyParams{static_cast<uint16_t>(c1A), blkLen, srcGap, dstGap});
            if (c1A < w1) {
                DataCopy(ubBulk[w1Base + c1A * bulkStride], partialGm[baseOff],
                         DataCopyParams{static_cast<uint16_t>(w1 - c1A), blkLen, srcGap, dstGap});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            uint32_t rem0 = w0;
            while (rem0 > 1U) {
                const uint32_t h = rem0 >> 1U;
                Add(ubBulk[0U], ubBulk[0U], ubBulk[(rem0 - h) * bulkStride], h * bulkStride);
                PipeBarrier<PIPE_V>();
                rem0 -= h;
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            uint32_t rem1 = w1;
            while (rem1 > 1U) {
                const uint32_t h = rem1 >> 1U;
                Add(ubBulk[w1Base], ubBulk[w1Base], ubBulk[w1Base + (rem1 - h) * bulkStride], h * bulkStride);
                PipeBarrier<PIPE_V>();
                rem1 -= h;
            }
            Add(ubAcc, ubBulk[0U], ubBulk[w1Base], copyCnt);
            PipeBarrier<PIPE_V>();
        } else if (reduceParts == 4U) {
            const uint32_t pStart = aivIdx & 3U;
            for (uint32_t i = 0U; i < 4U; ++i) {
                const uint32_t kp = (pStart + i) & 3U;
                DataCopy(ubP[i], partialGm[static_cast<uint64_t>(kp) * slotStride + baseOff], copyCnt);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(i));
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Add(ubP[0], ubP[0], ubP[1], copyCnt);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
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

__aicore__ inline void RunSplitKL1BStationary(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, blkIdx);
        const uint32_t M = td->m;
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t mParts = (td->mParts > 0U) ? td->mParts : 1U;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t baseK = td->baseK;
        const uint32_t slabK = td->slabK;
        const uint32_t mStrip = td->mStrip;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t atomGroups = td->useAtomic;
        const bool useAtomic = (atomGroups > 0U);

        const uint32_t kp = blkIdx / mParts;
        const uint32_t mTile = blkIdx % mParts;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            GlobalTensor<int8_t> aGm, bGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t n16 = td->n16;
            const uint32_t n32 = td->n32;
            const uint32_t nBlocks32 = n32 >> 5U;
            const bool dbB = (td->nL1Slots == 4U);
            const uint32_t l1BBytes = Align32(slabK * n32, 512U);
            const uint32_t l1ASlotBytes = Align32(mStrip * slabK, 512U);
            const uint32_t l1ABase = dbB ? (2U * l1BBytes) : l1BBytes;

            LocalTensor<int8_t> l1B[2] = {
                LocalTensor<int8_t>(TPosition::B1, 0U, l1BBytes),
                LocalTensor<int8_t>(TPosition::B1, dbB ? l1BBytes : 0U, l1BBytes)
            };
            LocalTensor<int8_t> l1A[2] = {
                LocalTensor<int8_t>(TPosition::A1, l1ABase, l1ASlotBytes),
                LocalTensor<int8_t>(TPosition::A1, l1ABase + l1ASlotBytes, l1ASlotBytes)
            };
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 32768U),
                LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
            };

            const uint32_t numMStrips = (M + mStrip - 1U) / mStrip;
            const uint32_t nKSteps = (myK + slabK - 1U) / slabK;
            const uint32_t stripElems = mStrip * n32;
            const bool singleL0C = (stripElems > 16384U);
            const bool keepDualL0C = (numMStrips == 2U && !singleL0C && (mStrip * rowStride <= 16384U));
            const uint32_t locBufs = singleL0C ? 1U : 2U;
            const uint32_t mPhase = (useAtomic && numMStrips > 1U) ? (kp % numMStrips) : 0U;
            const uint16_t bDstGap = static_cast<uint16_t>(2U * nBlocks32 - 1U);

            uint32_t totalSubStepsAll = 0U;
            for (uint32_t ks = 0U; ks < nKSteps; ++ks) {
                const uint32_t curSlabK = Min(slabK, myK - ks * slabK);
                totalSubStepsAll += numMStrips * ((curSlabK + baseK - 1U) / baseK);
            }

            const uint32_t totalStrips = nKSteps * numMStrips;
            uint32_t subStepGlobal = 0U;
            bool waitedPreZero = false;

            {
                const uint32_t d0 = Min(slabK, myK);
                LoadX2Nd2Nz(l1B[0], bGm, x2, kStart, d0, N);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

                const uint32_t ms0 = mPhase;
                const uint32_t mOff0 = ms0 * mStrip;
                const uint32_t curM0 = Min(mStrip, M - mOff0);
                const uint32_t curM0_16 = Align32(curM0, 16U);
                LoadX1Nd2NzTiled(l1A[0], aGm, mOff0, curM0, curM0_16, kStart, d0, K);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                if (dbB && nKSteps > 1U) {
                    const uint32_t d1 = Min(slabK, myK - slabK);
                    LoadX2Nd2Nz(l1B[1], bGm, x2, kStart + slabK, d1, N);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                }
            }

            for (uint32_t gStrip = 0U; gStrip < totalStrips; ++gStrip) {
                const uint32_t ks = gStrip / numMStrips;
                const uint32_t ms = gStrip % numMStrips;
                const uint32_t kOff = kStart + ks * slabK;
                const uint32_t curSlabK = Min(slabK, myK - ks * slabK);
                const uint32_t curSlabK32 = Align32(curSlabK, 32U);
                const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;

                const uint32_t msReal = (ms + mPhase < numMStrips) ? (ms + mPhase) : (ms + mPhase - numMStrips);
                const uint32_t mOff = msReal * mStrip;
                const uint32_t curM = Min(mStrip, M - mOff);
                const uint32_t curM16 = Align32(curM, 16U);
                const uint32_t mBlocks = curM16 >> 4U;
                const bool smallFractals = (mBlocks * (n32 >> 4U)) < 10U;

                const uint32_t l1Slot = gStrip & 1U;
                const uint32_t nxtSlot = l1Slot ^ 1U;
                const uint32_t bSlot = dbB ? (ks & 1U) : 0U;
                const event_t evB = static_cast<event_t>(4U + bSlot);
                const uint32_t l0CSlot = keepDualL0C ? ms : (singleL0C ? 0U : (gStrip & 1U));
                const event_t evC = static_cast<event_t>(l0CSlot);
                LocalTensor<int32_t> curL0C = l0C[l0CSlot];

                if (gStrip + 1U < totalStrips) {
                    const uint32_t nxtG = gStrip + 1U;
                    const uint32_t nxtKs = nxtG / numMStrips;
                    const uint32_t nxtMs = nxtG % numMStrips;
                    const uint32_t msN = (nxtMs + mPhase < numMStrips)
                                             ? (nxtMs + mPhase)
                                             : (nxtMs + mPhase - numMStrips);
                    const uint32_t mOffN = msN * mStrip;
                    const uint32_t curMN = Min(mStrip, M - mOffN);
                    const uint32_t curMN16 = Align32(curMN, 16U);
                    const uint32_t kOffN = kStart + nxtKs * slabK;
                    const uint32_t curSKN = Min(slabK, myK - nxtKs * slabK);
                    if (nxtG >= 2U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(nxtSlot));
                    }
                    LoadX1Nd2NzTiled(l1A[nxtSlot], aGm, mOffN, curMN, curMN16, kOffN, curSKN, K);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(nxtSlot));
                }

                for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                    const uint32_t l0Slot = subStepGlobal & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    const uint32_t kRel = sub * baseK;
                    const uint32_t curK = Min(baseK, curSlabK - kRel);
                    const uint32_t curKBlocks = (curK + 31U) >> 5U;

                    if (subStepGlobal >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks),
                                               static_cast<uint16_t>(mBlocks), 0U, 0U, false, 0U};
                    const uint32_t l1AOff = kRel * curM16;
                    const LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(curKBlocks), 1U, bDstGap, 0U, 0U};
                    const uint32_t l1BSubOff = kRel * 32U;
                    if (ks == 0U && ms == 0U && sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(evB);
                        for (uint32_t ni = 0U; ni < nBlocks32; ++ni) {
                            LoadDataWithTranspose(l0B[l0Slot][ni * 1024U],
                                                  l1B[bSlot][ni * curSlabK32 * 32U + l1BSubOff], pLB);
                        }
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        for (uint32_t mi = 0U; mi < mBlocks; ++mi) {
                            LoadData(l0A[l0Slot][mi * curKBlocks * 512U], l1A[l1Slot][l1AOff + mi * 512U], pLA);
                        }
                    } else {
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        for (uint32_t mi = 0U; mi < mBlocks; ++mi) {
                            LoadData(l0A[l0Slot][mi * curKBlocks * 512U], l1A[l1Slot][l1AOff + mi * 512U], pLA);
                        }
                        if (ms == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(evB);
                        }
                        for (uint32_t ni = 0U; ni < nBlocks32; ++ni) {
                            LoadDataWithTranspose(l0B[l0Slot][ni * 1024U],
                                                  l1B[bSlot][ni * curSlabK32 * 32U + l1BSubOff], pLB);
                        }
                    }
                    SetFlag<HardEvent::MTE1_M>(evL0);

                    if (sub + 1U == subCount) {
                        if (gStrip + 2U < totalStrips) {
                            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                        }
                        if (ms + 1U == numMStrips) {
                            const uint32_t nxtKsB = dbB ? (ks + 2U) : (ks + 1U);
                            if (nxtKsB < nKSteps) {
                                SetFlag<HardEvent::MTE1_MTE2>(evB);
                                WaitFlag<HardEvent::MTE1_MTE2>(evB);
                                const uint32_t nxtKOff = kStart + nxtKsB * slabK;
                                const uint32_t nxtSlabK = Min(slabK, myK - nxtKsB * slabK);
                                LoadX2Nd2Nz(l1B[bSlot], bGm, x2, nxtKOff, nxtSlabK, N);
                                SetFlag<HardEvent::MTE2_MTE1>(evB);
                            }
                        }
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    if (!keepDualL0C && sub == 0U && gStrip >= locBufs) {
                        WaitFlag<HardEvent::FIX_M>(evC);
                    }
                    if (smallFractals && curK < 512U) {
                        PipeBarrier<PIPE_M>();
                    }
                    MmadParams mm{};
                    mm.m = static_cast<uint16_t>(curM);
                    mm.n = static_cast<uint16_t>(n32);
                    mm.k = static_cast<uint16_t>(curK);
                    mm.cmatrixInitVal = keepDualL0C ? (ks == 0U && sub == 0U) : (sub == 0U);
                    Mmad(curL0C, l0A[l0Slot], l0B[l0Slot], mm);
                    if (smallFractals && curK < 512U) {
                        PipeBarrier<PIPE_M>();
                    }
                    if (subStepGlobal + 2U < totalSubStepsAll) {
                        SetFlag<HardEvent::M_MTE1>(evL0);
                    }
                }

                if (!keepDualL0C || (ks + 1U == nKSteps)) {
                    if (smallFractals) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_FIX>(evC);
                    WaitFlag<HardEvent::M_FIX>(evC);

                    const uint32_t fxCap = singleL0C ? 32768U : 16384U;
                    const uint32_t fxN = (curM16 * rowStride <= fxCap) ? rowStride : n16;
                    FixpipeParamsV220 fx{};
                    fx.mSize = static_cast<uint16_t>(curM);
                    fx.nSize = static_cast<uint16_t>(fxN);
                    fx.srcStride = static_cast<uint16_t>(curM16);
                    fx.dstStride = rowStride;
                    fx.ndNum = 1U;
                    if (useAtomic) {
                        if (!waitedPreZero) {
                            CrossCoreWaitFlag(10);
                            waitedPreZero = true;
                        }
                        SetAtomicAdd<int32_t>();
                        const uint32_t aSlot = (atomGroups > 1U) ? (kp % atomGroups) : 0U;
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            pGm[static_cast<uint64_t>(aSlot) * slotStride + static_cast<uint64_t>(mOff) * rowStride], curL0C, fx);
                        SetAtomicNone();
                    } else if (ks == 0U || keepDualL0C) {
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            pGm[static_cast<uint64_t>(kp) * slotStride + static_cast<uint64_t>(mOff) * rowStride],
                            curL0C, fx);
                    } else {
                        PipeBarrier<PIPE_FIX>();
                        SetAtomicAdd<int32_t>();
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            pGm[static_cast<uint64_t>(kp) * slotStride + static_cast<uint64_t>(mOff) * rowStride],
                            curL0C, fx);
                        SetAtomicNone();
                    }
                    if (!keepDualL0C && gStrip + locBufs < totalStrips) {
                        SetFlag<HardEvent::FIX_M>(evC);
                    }
                }
            }
        } else if (useAtomic) {
            CrossCoreWaitFlag(10);
        }
        SyncAllAicToAllAiv_Aic();
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        EpilogueReduceRowsNN<true>(scale, pertokenScale, out, partials,
                                   td->m, td->n, td->kParts, td->rowStride, td->slotStride, td->usedAic,
                                   td->outputRowGrain, td->channelScaleCount, td->tokenScaleCount,
                                   td->useAtomic, true, false);
    }
}

__aicore__ inline void RunSplitKStreamRepackX2(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, kp);
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t m16 = td->m16;
        const uint32_t n32 = td->n32;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t baseK = td->baseK;
        const uint32_t slabK = td->slabK;
        const uint32_t nL1Slots = td->nL1Slots;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        const uint32_t atomGroups = td->useAtomic;
        const bool useAtomic = (atomGroups > 0U);
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            const uint32_t slotsPerCore = (td->mStrip > 0U) ? td->mStrip : ((nL1Slots == 1U) ? 1U : 2U);
            GlobalTensor<int8_t> aGm, bPadGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * slotsPerCore * x2PadSlotBytes));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t mBlocks = m16 >> 4U;
            const uint32_t nBlocks32 = n32 >> 5U;
            const uint32_t l1ASize = m16 * slabK;
            const uint32_t l1BSize = n32 * slabK;
            const uint32_t l1Stride = l1ASize + l1BSize;

            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 32768U);

            const uint32_t numSlabs = (myK + slabK - 1U) / slabK;

            {
                LocalTensor<int8_t> l1A(TPosition::A1, 0U, l1ASize);
                LocalTensor<int8_t> l1B(TPosition::B1, l1ASize, l1BSize);
                const uint16_t d0 = static_cast<uint16_t>(Min(slabK, myK));
                const uint16_t d0_32 = Align(d0, 32U);
                Nd2NzParams pA{1U, static_cast<uint16_t>(M), d0, 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(m16), 1U, 0U};
                DataCopy(l1A, aGm[kStart], pA);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                CrossCoreWaitFlag(8);
                if (n32 == 32U) {
                    DataCopy(l1B, bPadGm[0], DataCopyParams{1U, d0_32, 0U, 0U});
                } else {
                    Nd2NzParams pB{1U, d0, static_cast<uint16_t>(n32), 0U, static_cast<uint16_t>(n32), d0_32, 1U, 0U};
                    DataCopy(l1B, bPadGm[0], pB);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                if (numSlabs > slotsPerCore) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }
            }

            const uint16_t bDstGap = static_cast<uint16_t>(2U * nBlocks32 - 1U);
            const bool smallFractals = (mBlocks * (n32 >> 4U)) < 10U;
            uint32_t subStepGlobal = 0U;
            const uint32_t totalSubSteps = (myK + baseK - 1U) / baseK;

            for (uint32_t s = 0U; s < numSlabs; ++s) {
                const uint32_t l1Slot = (nL1Slots == 1U) ? 0U : (s % nL1Slots);
                const uint32_t evSlot = s & 3U;
                const uint32_t l1Off = l1Slot * l1Stride;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Off, l1ASize);
                LocalTensor<int8_t> l1B(TPosition::B1, l1Off + l1ASize, l1BSize);

                const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                const uint32_t slabDepth32 = Align32(slabDepth, 32U);
                const uint32_t subCount = (slabDepth + baseK - 1U) / baseK;

                for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                    const uint32_t l0Slot = subStepGlobal & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    const uint32_t curK = Min(baseK, slabDepth - sub * baseK);
                    const uint32_t curKBlocks = (curK + 31U) >> 5U;

                    if (subStepGlobal >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    if (sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(evSlot));
                    }
                    const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks), static_cast<uint16_t>(mBlocks), 0U, 0U, false, 0U};
                    const uint32_t l1AOff = sub * m16 * baseK;
                    for (uint32_t mi = 0U; mi < mBlocks; ++mi) {
                        LoadData(l0A[l0Slot][mi * curKBlocks * 512U], l1A[l1AOff + mi * 512U], pLA);
                    }
                    if (sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + evSlot));
                    }
                    const LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(curKBlocks), 1U, bDstGap, 0U, 0U};
                    const uint32_t l1BSubOff = sub * baseK * 32U;
                    for (uint32_t ni = 0U; ni < nBlocks32; ++ni) {
                        LoadDataWithTranspose(l0B[l0Slot][ni * 1024U], l1B[ni * slabDepth32 * 32U + l1BSubOff], pLB);
                    }
                    SetFlag<HardEvent::MTE1_M>(evL0);
                    if (sub + 1U == subCount && (s + nL1Slots < numSlabs)) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    }

                    if (sub == 0U && (s + 1U < numSlabs)) {
                        const uint32_t pf = s + 1U;
                        const uint32_t pfL1 = (nL1Slots == 1U) ? 0U : (pf % nL1Slots);
                        const uint32_t pfEv = pf & 3U;
                        const uint32_t pfOff = pfL1 * l1Stride;
                        LocalTensor<int8_t> pfA(TPosition::A1, pfOff, l1ASize);
                        if (pf >= nL1Slots) {
                            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfL1));
                        }
                        const uint32_t kOff = kStart + pf * slabK;
                        const uint16_t pfDepth = static_cast<uint16_t>(Min(slabK, myK - pf * slabK));
                        Nd2NzParams pA{1U, static_cast<uint16_t>(M), pfDepth, 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(m16), 1U, 0U};
                        DataCopy(pfA, aGm[kOff], pA);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfEv));
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    if (smallFractals && subStepGlobal > 0U && curK <= 512U) {
                        PipeBarrier<PIPE_M>();
                    }
                    MmadParams mm{};
                    mm.m = static_cast<uint16_t>(M);
                    mm.n = static_cast<uint16_t>(n32);
                    mm.k = static_cast<uint16_t>(curK);
                    mm.cmatrixInitVal = (subStepGlobal == 0U);
                    Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                    if (subStepGlobal + 2U < totalSubSteps) {
                        SetFlag<HardEvent::M_MTE1>(evL0);
                    }

                    if (sub == 0U && (s + 1U < numSlabs)) {
                        const uint32_t pf = s + 1U;
                        const uint32_t pfL1 = (nL1Slots == 1U) ? 0U : (pf % nL1Slots);
                        const uint32_t pfEv = pf & 3U;
                        const uint32_t pfOff = pfL1 * l1Stride;
                        LocalTensor<int8_t> pfB(TPosition::B1, pfOff + l1ASize, l1BSize);
                        const uint16_t pfDepth = static_cast<uint16_t>(Min(slabK, myK - pf * slabK));
                        const uint16_t pfDepth32 = Align(pfDepth, 32U);
                        const uint32_t padSlot = pf % slotsPerCore;
                        CrossCoreWaitFlag(8);
                        if (n32 == 32U) {
                            DataCopy(pfB, bPadGm[padSlot * x2PadSlotBytes], DataCopyParams{1U, pfDepth32, 0U, 0U});
                        } else {
                            Nd2NzParams pB{1U, pfDepth, static_cast<uint16_t>(n32), 0U, static_cast<uint16_t>(n32), pfDepth32, 1U, 0U};
                            DataCopy(pfB, bPadGm[padSlot * x2PadSlotBytes], pB);
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfEv));
                        if (pf + slotsPerCore < numSlabs) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                    }
                }
            }

            if (smallFractals) {
                PipeBarrier<PIPE_M>();
            }
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

            const uint32_t fxN = (useAtomic && m16 * rowStride <= 32768U) ? rowStride : td->n16;
            FixpipeParamsV220 fx{};
            fx.mSize = static_cast<uint16_t>(M);
            fx.nSize = static_cast<uint16_t>(fxN);
            fx.srcStride = static_cast<uint16_t>(m16);
            fx.dstStride = rowStride;
            fx.ndNum = 1U;
            if (useAtomic) {
                CrossCoreWaitFlag(10);
                SetAtomicAdd<int32_t>();
                const uint32_t aSlot = (atomGroups > 1U) ? (kp % atomGroups) : 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(aSlot) * slotStride], l0C, fx);
                SetAtomicNone();
            } else {
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(kp) * slotStride], l0C, fx);
            }
        } else if (useAtomic) {
            CrossCoreWaitFlag(10);
        }
        SyncAllAicToAllAiv_Aic();
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        const uint32_t M = td->m;
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t n32 = td->n32;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t slabK = td->slabK;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        const uint32_t usedAic = td->usedAic;
        const bool useAtomic = (td->useAtomic != 0U);
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        const uint32_t kp = aivIdx >> 1U;
        const uint32_t peer = aivIdx & 1U;
        const uint32_t aivNum = usedAic * 2U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            const uint32_t slotsPerCore = (td->mStrip > 0U) ? td->mStrip : ((td->nL1Slots == 1U) ? 1U : 2U);
            GlobalTensor<int8_t> bSrcGm, bPadGm;
            bSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * slotsPerCore * x2PadSlotBytes));

            const uint32_t numSlabs = (myK + slabK - 1U) / slabK;

            if (N == 16U && (myK & 31U) == 0U && (slabK & 31U) == 0U && slabK <= 1024U) {
                LocalTensor<int8_t> ubEven[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 256U, 8192U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 8960U, 8192U)
                };
                LocalTensor<int8_t> ubOdd[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 17664U, 8192U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 26368U, 8192U)
                };
                LocalTensor<int8_t> ubOut[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 65536U, 16384U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 81920U, 16384U)
                };

                {
                    const uint32_t d0 = Min(slabK, myK);
                    const uint32_t half0 = (d0 >> 1U) & ~15U;
                    const uint32_t r0 = (peer == 0U) ? 0U : half0;
                    const uint32_t mr0 = (peer == 0U) ? half0 : (d0 - half0);
                    const uint32_t inB0 = mr0 * 16U;
                    const uint64_t src0 = static_cast<uint64_t>(kStart + r0) * 16U;
                    DataCopy(ubEven[0], bSrcGm[src0], inB0);
                    DataCopyPad(ubOdd[0], bSrcGm[src0 + 16ULL], {1U, inB0 - 16U, 0U, 0U, 0U},
                                DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }

                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    const uint32_t slot = s & 1U;
                    const uint32_t nxt = slot ^ 1U;

                    if (s >= slotsPerCore) {
                        CrossCoreWaitFlag(9);
                    }
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t half0 = (slabDepth >> 1U) & ~15U;
                    const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                    const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                    const uint32_t l2Off = (s % slotsPerCore) * x2PadSlotBytes;

                    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                    if (s + 1U < numSlabs) {
                        if (s >= 1U) {
                            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                        }
                        const uint32_t dN = Min(slabK, myK - (s + 1U) * slabK);
                        const uint32_t hN = (dN >> 1U) & ~15U;
                        const uint32_t rN = (peer == 0U) ? 0U : hN;
                        const uint32_t mrN = (peer == 0U) ? hN : (dN - hN);
                        const uint32_t inBN = mrN * 16U;
                        const uint64_t srcN = static_cast<uint64_t>(kStart + (s + 1U) * slabK + rN) * 16U;
                        DataCopy(ubEven[nxt], bSrcGm[srcN], inBN);
                        DataCopyPad(ubOdd[nxt], bSrcGm[srcN + 16ULL], {1U, inBN - 16U, 0U, 0U, 0U},
                                    DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                    }
                    if (s >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                    }
                    const uint8_t reps = static_cast<uint8_t>(myRows >> 4U);
                    Copy(ubOut[slot].ReinterpretCast<uint32_t>(), ubEven[slot].ReinterpretCast<uint32_t>(),
                         64U, reps, {2U, 1U, 16U, 8U});
                    Copy(ubOut[slot][32U].ReinterpretCast<uint32_t>(), ubOdd[slot].ReinterpretCast<uint32_t>(),
                         64U, reps, {2U, 1U, 16U, 8U});
                    if (s + 2U < numSlabs) {
                        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                    }
                    SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                    WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                    DataCopy(bPadGm[l2Off + myR0 * 32U], ubOut[slot], myRows * 32U);
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                    if (s + 2U < numSlabs) {
                        SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                    }
                }
            } else if (N == 16U && (myK & 31U) == 0U && (slabK & 31U) == 0U) {
                constexpr uint32_t CHUNK_R = 1024U;
                LocalTensor<int8_t> ubEven(TPosition::VECCALC, 256U, CHUNK_R * 16U);
                LocalTensor<int8_t> ubOdd(TPosition::VECCALC, 33024U, CHUNK_R * 16U);
                LocalTensor<int8_t> ubOut(TPosition::VECCALC, 65536U, CHUNK_R * 32U);

                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    if (s >= slotsPerCore) {
                        CrossCoreWaitFlag(9);
                    }
                    const uint32_t slabKOff = kStart + s * slabK;
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t half0 = (slabDepth >> 1U) & ~15U;
                    const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                    const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                    const uint32_t l2Off = (s % slotsPerCore) * x2PadSlotBytes;

                    for (uint32_t rCur = 0U; rCur < myRows; rCur += CHUNK_R) {
                        const uint32_t bCur = Min(CHUNK_R, myRows - rCur);
                        const uint32_t inBytes = bCur * 16U;
                        const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0 + rCur) * 16U;
                        DataCopy(ubEven, bSrcGm[srcOff], inBytes);
                        DataCopyPad(ubOdd, bSrcGm[srcOff + 16ULL], {1U, inBytes - 16U, 0U, 0U, 0U},
                                    DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                        const uint8_t reps = static_cast<uint8_t>(bCur >> 4U);
                        Copy(ubOut.ReinterpretCast<uint32_t>(), ubEven.ReinterpretCast<uint32_t>(),
                             64U, reps, {2U, 1U, 16U, 8U});
                        Copy(ubOut[32U].ReinterpretCast<uint32_t>(), ubOdd.ReinterpretCast<uint32_t>(),
                             64U, reps, {2U, 1U, 16U, 8U});
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                        DataCopy(bPadGm[l2Off + (myR0 + rCur) * 32U], ubOut, bCur * 32U);
                        if (rCur + CHUNK_R < myRows || s + 1U < numSlabs) {
                            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                        }
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                }
            } else {
                const uint32_t batchR = (n32 <= 64U) ? 256U : 64U;
                const uint32_t nU32 = N >> 2U;
                const uint32_t n32U32 = n32 >> 2U;

                LocalTensor<uint32_t> ubOff(TPosition::VECCALC, 0U, 8192U);
                LocalTensor<int32_t> ubOffI32(TPosition::VECCALC, 0U, 8192U);
                LocalTensor<int8_t> ubIn[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 33024U, 32512U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 65792U, 32512U),
                };
                LocalTensor<int8_t> ubOut[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 98432U, 32640U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 131200U, 32640U),
                };

                for (uint32_t j = 0U; j < n32U32; ++j) {
                    ubOff.SetValue(j, (j < nU32) ? (j << 2U) : (((j - nU32) % nU32) << 2U));
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                for (uint32_t step = 1U; step < batchR; step <<= 1U) {
                    Adds(ubOffI32[step * n32U32], ubOffI32, static_cast<int32_t>(step * N), step * n32U32);
                    PipeBarrier<PIPE_V>();
                }

                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    if (s >= 2U) {
                        CrossCoreWaitFlag(9);
                    }
                    const uint32_t slabKOff = kStart + s * slabK;
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t half0 = (slabDepth >= 16U) ? ((slabDepth >> 1U) & ~7U) : slabDepth;
                    const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                    const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                    const uint32_t l2Off = (s & 1U) * x2PadSlotBytes;

                    if (myRows > 0U) {
                        const uint32_t nBatches = (myRows + batchR - 1U) / batchR;
                        {
                            const uint32_t b0 = Min(batchR, myRows);
                            const uint32_t inB0 = b0 * N;
                            const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0) * N;
                            if ((inB0 & 31U) == 0U) {
                                DataCopy(ubIn[0], bSrcGm[srcOff], inB0);
                            } else {
                                DataCopyPad(ubIn[0], bSrcGm[srcOff], {1U, inB0, 0U, 0U, 0U},
                                            DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                            }
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        }

                        for (uint32_t bi = 0U; bi < nBatches; ++bi) {
                            const uint32_t slot = bi & 1U;
                            const uint32_t nxt = slot ^ 1U;
                            if (bi + 1U < nBatches) {
                                if (bi >= 1U) {
                                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                                }
                                const uint32_t rNext = (bi + 1U) * batchR;
                                const uint32_t bNext = Min(batchR, myRows - rNext);
                                const uint32_t inBN = bNext * N;
                                const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0 + rNext) * N;
                                if ((inBN & 31U) == 0U) {
                                    DataCopy(ubIn[nxt], bSrcGm[srcOff], inBN);
                                } else {
                                    DataCopyPad(ubIn[nxt], bSrcGm[srcOff], {1U, inBN, 0U, 0U, 0U},
                                                DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                                }
                                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                            }

                            const uint32_t rCur = bi * batchR;
                            const uint32_t bCur = Min(batchR, myRows - rCur);
                            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                            if (bi >= 2U) {
                                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                            }
                            Gather(ubOut[slot].ReinterpretCast<uint32_t>(),
                                   ubIn[slot].ReinterpretCast<uint32_t>(),
                                   ubOff, 0U, bCur * n32U32);
                            if (bi + 2U < nBatches) {
                                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                            }
                            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                            DataCopy(bPadGm[l2Off + (myR0 + rCur) * n32], ubOut[slot], bCur * n32);
                            if (bi + 2U < nBatches) {
                                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                            }
                        }
                        if (s + 1U < numSlabs) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        }
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (useAtomic) {
            PreZeroAccumAiv(partials, M, rowStride, slotStride, td->useAtomic, aivIdx, aivNum);
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
            CrossCoreWaitFlag(14);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
        }

        EpilogueReduceRowsNN(scale, pertokenScale, out, partials,
                             M, N, kParts, rowStride, slotStride, usedAic,
                             td->outputRowGrain, td->channelScaleCount, td->tokenScaleCount,
                             td->useAtomic, false, true);
    }
}

__aicore__ inline void RunSplitKL1BStatRepackX2(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, kp);
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t n32 = td->n32;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t baseK = td->baseK;
        const uint32_t slabK = td->slabK;
        const uint32_t mStrip = td->mStrip;
        const uint32_t nL1Slots = td->nL1Slots;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            const uint32_t padSlotsPerCore = (nL1Slots == 1U) ? 1U : 2U;
            GlobalTensor<int8_t> aGm, bPadGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * padSlotsPerCore * x2PadSlotBytes));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t nBlocks32 = n32 >> 5U;
            const uint32_t l1BBytes = Align32(slabK * n32, 512U);
            const uint32_t l1ASlotBytes = Align32(mStrip * slabK, 512U);
            const uint32_t numMStrips = (M + mStrip - 1U) / mStrip;
            const uint32_t numSlabs = (myK + slabK - 1U) / slabK;
            const bool keepDualL0C = (numMStrips <= 2U && numSlabs > 1U);
            const uint16_t bDstGap = static_cast<uint16_t>(2U * nBlocks32 - 1U);

            uint32_t totalSubStepsAll = 0U;
            for (uint32_t ks = 0U; ks < numSlabs; ++ks) {
                const uint32_t curSK = Min(slabK, myK - ks * slabK);
                totalSubStepsAll += numMStrips * ((curSK + baseK - 1U) / baseK);
            }

            LocalTensor<int8_t> l1B(TPosition::B1, 0U, l1BBytes);
            LocalTensor<int8_t> l1A[2] = {
                LocalTensor<int8_t>(TPosition::A1, l1BBytes, l1ASlotBytes),
                LocalTensor<int8_t>(TPosition::A1, l1BBytes + l1ASlotBytes, l1ASlotBytes)
            };
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 16384U),
                LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
            };

            const uint32_t totalStrips = numSlabs * numMStrips;
            {
                const uint32_t curM0 = Min(mStrip, M);
                const uint32_t curM0_16 = Align32(curM0, 16U);
                const uint32_t sk0 = Min(slabK, myK);
                LoadX1Nd2NzTiled(l1A[0], aGm, 0U, curM0, curM0_16, kStart, sk0, K);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }

            uint32_t subStepGlobal = 0U;
            uint32_t gStrip = 0U;
            for (uint32_t ks = 0U; ks < numSlabs; ++ks) {
                const uint32_t curSlabK = Min(slabK, myK - ks * slabK);
                const uint32_t curSlabK32 = Align32(curSlabK, 32U);
                const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;

                CrossCoreWaitFlag(8);
                if (n32 == 32U || n32 == 64U) {
                    DataCopy(l1B, bPadGm[(ks & 1U) * x2PadSlotBytes],
                             DataCopyParams{1U, static_cast<uint16_t>(curSlabK32 * (n32 >> 5U)), 0U, 0U});
                } else {
                    Nd2NzParams pB{1U, static_cast<uint16_t>(curSlabK), static_cast<uint16_t>(n32), 0U,
                                   static_cast<uint16_t>(n32), static_cast<uint16_t>(curSlabK32), 1U, 0U};
                    DataCopy(l1B, bPadGm[(ks & 1U) * x2PadSlotBytes], pB);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                if (ks + 2U < numSlabs) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }

                for (uint32_t ms = 0U; ms < numMStrips; ++ms, ++gStrip) {
                    const uint32_t mOff = ms * mStrip;
                    const uint32_t curM = Min(mStrip, M - mOff);
                    const uint32_t curM16 = Align32(curM, 16U);
                    const uint32_t mBlocks = curM16 >> 4U;
                    const bool smallFractals = (mBlocks * (n32 >> 4U)) < 10U;
                    const uint32_t l1Slot = gStrip & 1U;
                    const uint32_t nxtSlot = l1Slot ^ 1U;
                    const uint32_t l0CSlot = keepDualL0C ? ms : (gStrip & 1U);
                    const event_t evC = static_cast<event_t>(l0CSlot);

                    if (gStrip + 1U < totalStrips) {
                        const uint32_t nxtG = gStrip + 1U;
                        const uint32_t nxtKs = nxtG / numMStrips;
                        const uint32_t nxtMs = nxtG % numMStrips;
                        const uint32_t mOffN = nxtMs * mStrip;
                        const uint32_t curMN = Min(mStrip, M - mOffN);
                        const uint32_t curMN16 = Align32(curMN, 16U);
                        const uint32_t kOffN = kStart + nxtKs * slabK;
                        const uint32_t curSKN = Min(slabK, myK - nxtKs * slabK);
                        if (nxtG >= 2U) {
                            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(nxtSlot));
                        }
                        LoadX1Nd2NzTiled(l1A[nxtSlot], aGm, mOffN, curMN, curMN16, kOffN, curSKN, K);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(nxtSlot));
                    }

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRel = sub * baseK;
                        const uint32_t curK = Min(baseK, curSlabK - kRel);
                        const uint32_t curKBlocks = (curK + 31U) >> 5U;

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks),
                                                   static_cast<uint16_t>(mBlocks), 0U, 0U, false, 0U};
                        const uint32_t l1AOff = kRel * curM16;
                        for (uint32_t mi = 0U; mi < mBlocks; ++mi) {
                            LoadData(l0A[l0Slot][mi * curKBlocks * 512U], l1A[l1Slot][l1AOff + mi * 512U], pLA);
                        }
                        if (ms == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                        }
                        const LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(curKBlocks), 1U, bDstGap, 0U, 0U};
                        const uint32_t l1BSubOff = kRel * 32U;
                        for (uint32_t ni = 0U; ni < nBlocks32; ++ni) {
                            LoadDataWithTranspose(l0B[l0Slot][ni * 1024U],
                                                  l1B[ni * curSlabK32 * 32U + l1BSubOff], pLB);
                        }
                        SetFlag<HardEvent::MTE1_M>(evL0);
                        if (sub + 1U == subCount) {
                            if (gStrip + 2U < totalStrips) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                            }
                            if (ms + 1U == numMStrips && ks + 1U < numSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (!keepDualL0C && sub == 0U && gStrip >= 2U) {
                            WaitFlag<HardEvent::FIX_M>(evC);
                        }
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = static_cast<uint16_t>(curM);
                        mm.n = static_cast<uint16_t>(n32);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = keepDualL0C ? (ks == 0U && sub == 0U) : (sub == 0U);
                        Mmad(l0C[l0CSlot], l0A[l0Slot], l0B[l0Slot], mm);
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        if (subStepGlobal + 2U < totalSubStepsAll) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }

                    if (!keepDualL0C || (ks + 1U == numSlabs)) {
                        if (smallFractals) {
                            PipeBarrier<PIPE_M>();
                        }
                        SetFlag<HardEvent::M_FIX>(evC);
                        WaitFlag<HardEvent::M_FIX>(evC);

                        const uint32_t fxN = (curM16 * rowStride <= 16384U) ? rowStride : td->n16;
                        FixpipeParamsV220 fx{};
                        fx.mSize = static_cast<uint16_t>(curM);
                        fx.nSize = static_cast<uint16_t>(fxN);
                        fx.srcStride = static_cast<uint16_t>(curM16);
                        fx.dstStride = rowStride;
                        fx.ndNum = 1U;
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            pGm[static_cast<uint64_t>(kp) * slotStride + static_cast<uint64_t>(mOff) * rowStride],
                            l0C[l0CSlot], fx);
                        if (!keepDualL0C && gStrip + 2U < totalStrips) {
                            SetFlag<HardEvent::FIX_M>(evC);
                        }
                    }
                }
            }
        }
        SyncAllAicToAllAiv_Aic();
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        const uint32_t M = td->m;
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t n32 = td->n32;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t slabK = td->slabK;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        const uint32_t usedAic = td->usedAic;
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        const uint32_t kp = aivIdx >> 1U;
        const uint32_t peer = aivIdx & 1U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            const uint32_t slotsPerCore = (td->nL1Slots == 1U) ? 1U : 2U;
            GlobalTensor<int8_t> bSrcGm, bPadGm;
            bSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * slotsPerCore * x2PadSlotBytes));

            const uint32_t numSlabs = (myK + slabK - 1U) / slabK;

            if ((N & 31U) == 16U && (myK & 31U) == 0U && (slabK & 31U) == 0U) {
                const uint32_t chunkR = (n32 == 64U) ? 400U : ((16384U / n32) & ~15U);
                const uint16_t b32 = static_cast<uint16_t>(n32 >> 5U);
                const uint16_t srcStr = static_cast<uint16_t>(b32 - 1U);
                LocalTensor<int8_t> ubEven[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 256U, 19456U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 90368U, 19456U)
                };
                LocalTensor<int8_t> ubOdd[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 19968U, 19456U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 110080U, 19456U)
                };
                LocalTensor<int8_t> ubOut[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 39680U, 32768U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 129792U, 32768U)
                };

                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    if (s >= 2U) {
                        CrossCoreWaitFlag(9);
                    }
                    const uint32_t slabKOff = kStart + s * slabK;
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t half0 = (slabDepth >> 1U) & ~15U;
                    const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                    const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                    const uint32_t l2Off = (s & 1U) * x2PadSlotBytes;

                    if (myRows > 0U) {
                        const uint32_t nBatches = (myRows + chunkR - 1U) / chunkR;
                        {
                            const uint32_t b0 = Min(chunkR, myRows);
                            const uint32_t inB0 = b0 * N;
                            const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0) * N;
                            DataCopy(ubEven[0], bSrcGm[srcOff], inB0);
                            DataCopyPad(ubOdd[0], bSrcGm[srcOff + N], {1U, inB0 - N, 0U, 0U, 0U},
                                        DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        }

                        for (uint32_t bi = 0U; bi < nBatches; ++bi) {
                            const uint32_t slot = bi & 1U;
                            const uint32_t nxt = slot ^ 1U;
                            if (bi + 1U < nBatches) {
                                if (bi >= 1U) {
                                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                                }
                                const uint32_t rNext = (bi + 1U) * chunkR;
                                const uint32_t bNext = Min(chunkR, myRows - rNext);
                                const uint32_t inBN = bNext * N;
                                const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0 + rNext) * N;
                                DataCopy(ubEven[nxt], bSrcGm[srcOff], inBN);
                                DataCopyPad(ubOdd[nxt], bSrcGm[srcOff + N], {1U, inBN - N, 0U, 0U, 0U},
                                            DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                            }

                            const uint32_t rCur = bi * chunkR;
                            const uint32_t bCur = Min(chunkR, myRows - rCur);
                            const uint16_t pairs = static_cast<uint16_t>(bCur >> 1U);
                            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                            if (bi >= 2U) {
                                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                            }
                            if (n32 == 64U) {

                                const uint32_t blkOff = bCur * 32U;
                                const uint8_t reps = static_cast<uint8_t>(bCur >> 4U);
                                Copy(ubOut[slot].ReinterpretCast<uint32_t>(),
                                     ubEven[slot].ReinterpretCast<uint32_t>(), 64U, reps, {2U, 3U, 16U, 24U});
                                Copy(ubOut[slot][32U].ReinterpretCast<uint32_t>(),
                                     ubOdd[slot].ReinterpretCast<uint32_t>(), 64U, reps, {2U, 3U, 16U, 24U});
                                Copy(ubOut[slot][blkOff].ReinterpretCast<uint32_t>(),
                                     ubEven[slot][32U].ReinterpretCast<uint32_t>(), 64U, reps, {2U, 3U, 16U, 24U});
                                Copy(ubOut[slot][blkOff + 32U].ReinterpretCast<uint32_t>(),
                                     ubOdd[slot][32U].ReinterpretCast<uint32_t>(), 64U, reps, {2U, 3U, 16U, 24U});
                                if (bi + 2U < nBatches) {
                                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                                }
                                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                                const uint32_t slabDepth32 = Align32(slabDepth, 32U);
                                DataCopy(bPadGm[l2Off + (myR0 + rCur) * 32U], ubOut[slot], blkOff);
                                DataCopy(bPadGm[l2Off + (slabDepth32 + myR0 + rCur) * 32U], ubOut[slot][blkOff], blkOff);
                            } else {
                                DataCopy(ubOut[slot], ubEven[slot], DataCopyParams{pairs, b32, srcStr, b32});
                                DataCopy(ubOut[slot][n32], ubOdd[slot], DataCopyParams{pairs, b32, srcStr, b32});
                                if (bi + 2U < nBatches) {
                                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                                }
                                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                                DataCopy(bPadGm[l2Off + (myR0 + rCur) * n32], ubOut[slot], bCur * n32);
                            }
                            if (bi + 2U < nBatches) {
                                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                            }
                        }
                        if (s + 1U < numSlabs) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        }
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        EpilogueReduceRowsNN<true>(scale, pertokenScale, out, partials,
                             M, N, kParts, rowStride, slotStride, usedAic,
                             td->outputRowGrain, td->channelScaleCount, td->tokenScaleCount,
                             0U, false, true);
    }
}

__aicore__ inline void RunSplitKTinyMNN(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, blkIdx);
        const uint32_t M = td->m;
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t mParts = (td->mParts > 0U) ? td->mParts : 1U;
        const uint32_t kParts = td->kParts;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t atomGroups = td->useAtomic;
        const bool useAtomic = (atomGroups > 0U);

        const uint32_t kp = blkIdx / mParts;
        const uint32_t mTile = blkIdx % mParts;
        const uint32_t tileM = (mParts > 1U && td->mStrip > 0U) ? td->mStrip : M;
        const uint32_t baseMOff = (mParts > 1U) ? (mTile * tileM) : 0U;
        const uint32_t myM = (baseMOff < M) ? Min(tileM, M - baseMOff) : 0U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, td->kUnit, kParts, kp, kStart, myK);

        if (myK > 0U && myM > 0U) {
            GlobalTensor<int8_t> aGm, bGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t n16 = td->n16;
            const uint32_t n32 = td->n32;
            const uint32_t baseK = td->baseK;
            const uint32_t slabK = td->slabK;
            const uint32_t nL1Slots = td->nL1Slots;
            const uint32_t preDepth = td->preDepth;
            const uint32_t nBlocks32 = n32 >> 5U;

            const uint32_t passM = (mParts == 1U && td->mStrip > 0U && td->mStrip < myM) ? td->mStrip : myM;
            const uint32_t mPass = (myM + passM - 1U) / passM;
            const uint32_t passM16 = Align32(passM, 16U);

            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 32768U);

            if (td->nParts == 2U && mPass == 1U) {
                const uint32_t curM = myM;
                const uint32_t curM16 = passM16;
                const uint32_t mBlocks = curM16 >> 4U;
                const bool smallFractals = (mBlocks * (n32 >> 4U)) < 10U;
                const uint16_t effM = (curM == 1U) ? 2U : static_cast<uint16_t>(curM);
                const uint32_t l1ASlotB = Align32(curM16 * slabK, 512U);
                const uint32_t l1BSlotB = Align32(n32 * slabK, 512U);
                const uint32_t l1SlotStride = l1ASlotB + l1BSlotB;
                const uint32_t numSlabs = (myK + slabK - 1U) / slabK;
                const uint32_t preN = Min(nL1Slots, numSlabs);
                const uint32_t totalSubSteps = (myK + baseK - 1U) / baseK;

                for (uint32_t s = 0U; s < preN; ++s) {
                    const uint32_t kOff = kStart + s * slabK;
                    const uint32_t depth = Min(slabK, myK - s * slabK);
                    LocalTensor<int8_t> l1A(TPosition::A1, s * l1SlotStride, l1ASlotB);
                    LocalTensor<int8_t> l1B(TPosition::B1, s * l1SlotStride + l1ASlotB, l1BSlotB);
                    LoadX1Nd2NzTiled(l1A, aGm, baseMOff, curM, curM16, kOff, depth, K);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                    LoadX2Nd2Nz(l1B, bGm, x2, kOff, depth, N);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                }

                uint32_t subStepGlobal = 0U;
                uint32_t l1Slot = 0U;
                const uint32_t fullSubCount = slabK / baseK;
                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    LocalTensor<int8_t> l1A(TPosition::A1, l1Slot * l1SlotStride, l1ASlotB);
                    LocalTensor<int8_t> l1B(TPosition::B1, l1Slot * l1SlotStride + l1ASlotB, l1BSlotB);
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t slabDepth32 = Align32(slabDepth, 32U);
                    const uint32_t subCount = (slabDepth == slabK) ? fullSubCount : ((slabDepth + baseK - 1U) / baseK);

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t curK = Min(baseK, slabDepth - sub * baseK);
                        const uint32_t curKBlocks = (curK + 31U) >> 5U;

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        const uint32_t l1AOff = (sub * baseK) * curM16;
                        if (curKBlocks < mBlocks) {
                            const LoadData2DParams pLA{0U, static_cast<uint8_t>(mBlocks), 1U, 0U,
                                                       static_cast<uint16_t>(curKBlocks - 1U), false, 0U};
                            const uint32_t srcStepA = mBlocks << 9U;
                            for (uint32_t ki = 0U; ki < curKBlocks; ++ki) {
                                LoadData(l0A[l0Slot][ki << 9U], l1A[l1AOff + ki * srcStepA], pLA);
                            }
                        } else {
                            const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks),
                                                       static_cast<uint16_t>(mBlocks), 0U, 0U, false, 0U};
                            const uint32_t dstStepA = curKBlocks << 9U;
                            for (uint32_t mi = 0U; mi < mBlocks; ++mi) {
                                LoadData(l0A[l0Slot][mi * dstStepA], l1A[l1AOff + (mi << 9U)], pLA);
                            }
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                        }
                        const uint32_t l1BSubOff = sub * baseK * 32U;
                        LoadL1BToL0B(l0B[l0Slot], l1B, nBlocks32, curKBlocks, slabDepth32, l1BSubOff);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (sub + 1U == subCount) {
                            const uint32_t pf = s + nL1Slots;
                            if (pf < numSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t kOff = kStart + pf * slabK;
                                const uint32_t pfDepth = Min(slabK, myK - pf * slabK);
                                LoadX1Nd2NzTiled(l1A, aGm, baseMOff, curM, curM16, kOff, pfDepth, K);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                                LoadX2Nd2Nz(l1B, bGm, x2, kOff, pfDepth, N);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (smallFractals && subStepGlobal > 0U && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = effM;
                        mm.n = static_cast<uint16_t>(n32);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (subStepGlobal == 0U);
                        Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }
                    if (++l1Slot == nL1Slots) {
                        l1Slot = 0U;
                    }
                }

                if (smallFractals) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

                const uint32_t fxN = (curM16 * rowStride <= 32768U) ? rowStride : n16;
                FixpipeParamsV220 fx{};
                fx.mSize = static_cast<uint16_t>(curM);
                fx.nSize = static_cast<uint16_t>(fxN);
                fx.srcStride = static_cast<uint16_t>(curM16);
                fx.dstStride = rowStride;
                fx.ndNum = 1U;
                if (useAtomic) {
                    CrossCoreWaitFlag(10);
                    SetAtomicAdd<int32_t>();
                    const uint32_t aSlot = (atomGroups > 1U) ? (kp % atomGroups) : 0U;
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                        pGm[static_cast<uint64_t>(aSlot) * slotStride + static_cast<uint64_t>(baseMOff) * rowStride], l0C, fx);
                    SetAtomicNone();
                } else {
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                        pGm[static_cast<uint64_t>(kp) * slotStride + static_cast<uint64_t>(baseMOff) * rowStride],
                        l0C, fx);
                }
                SyncAllAicToAllAiv_Aic();
                return;
            }

            const uint32_t myK32 = Align32(myK, 32U);
            const uint32_t l1ABytes = Align32(passM16 * myK32, 512U);
            const uint32_t l1BBase = l1ABytes;
            const uint32_t l1BSize = Align32(n32 * slabK, 512U);

            LocalTensor<int8_t> l1A(TPosition::A1, 0U, l1ABytes);

            const bool useFastStart = (M <= 16U && N >= 128U && mPass == 1U && slabK > baseK && myK > baseK);
            const uint32_t firstSlabK = useFastStart ? baseK : slabK;
            const uint32_t numSlabs = (myK <= firstSlabK)
                                          ? 1U
                                          : (1U + (myK - firstSlabK + slabK - 1U) / slabK);
            const uint32_t preN = Min(nL1Slots, numSlabs);

            const uint32_t totalSubSteps = (myK + baseK - 1U) / baseK;

            {
                const uint32_t pIdx0 = (mPass == 2U) ? (kp & 1U) : 0U;
                const uint32_t mOff0 = baseMOff + pIdx0 * passM;
                const uint32_t curM0 = Min(passM, myM - pIdx0 * passM);
                const uint32_t curM0_16 = Align32(curM0, 16U);

                if (useFastStart) {
                    LoadX1Nd2NzTiled(l1A, aGm, mOff0, curM0, curM0_16, kStart, myK, K);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                    LocalTensor<int8_t> l1B0(TPosition::B1, l1BBase, l1BSize);
                    const uint32_t depth0 = Min(firstSlabK, myK);
                    LoadX2Nd2Nz(l1B0, bGm, x2, kStart, depth0, N);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                } else {
                    {
                        LocalTensor<int8_t> l1B0(TPosition::B1, l1BBase, l1BSize);
                        const uint32_t depth0 = Min(firstSlabK, myK);
                        LoadX2Nd2Nz(l1B0, bGm, x2, kStart, depth0, N);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                    }

                    LoadX1Nd2NzTiled(l1A, aGm, mOff0, curM0, curM0_16, kStart, myK, K);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }

                for (uint32_t s = 1U; s < preN; ++s) {
                    LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + s * l1BSize, l1BSize);
                    const uint32_t kRelS = firstSlabK + (s - 1U) * slabK;
                    const uint32_t kOff = kStart + kRelS;
                    const uint32_t depth = Min(slabK, myK - kRelS);
                    LoadX2Nd2Nz(l1B, bGm, x2, kOff, depth, N);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                }
            }

            bool waitedPreZero = false;

            for (uint32_t pass = 0U; pass < mPass; ++pass) {
                const uint32_t pIdx = (mPass == 2U) ? ((pass + (kp & 1U)) & 1U) : pass;
                const uint32_t mOff = baseMOff + pIdx * passM;
                const uint32_t curM = Min(passM, myM - pIdx * passM);
                const uint32_t curM16 = Align32(curM, 16U);
                const uint32_t mBlocks = curM16 >> 4U;
                const bool smallFractals = (mBlocks * (n32 >> 4U)) < 10U;
                const uint16_t effM = (curM == 1U) ? 2U : static_cast<uint16_t>(curM);

                uint32_t subStepGlobal = 0U;
                uint32_t l1Slot = 0U;
                const uint32_t fullSubCount = (slabK + baseK - 1U) / baseK;
                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + l1Slot * l1BSize, l1BSize);

                    const uint32_t kRelSlab = (s == 0U) ? 0U : (firstSlabK + (s - 1U) * slabK);
                    const uint32_t slabDepth = (s == 0U) ? Min(firstSlabK, myK) : Min(slabK, myK - kRelSlab);
                    const uint32_t slabDepth32 = Align32(slabDepth, 32U);
                    const uint32_t subCount = (slabDepth == slabK) ? fullSubCount : ((slabDepth + baseK - 1U) / baseK);

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t curK = Min(baseK, slabDepth - sub * baseK);
                        const uint32_t curKBlocks = (curK + 31U) >> 5U;

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        const uint32_t kRel = kRelSlab + sub * baseK;
                        const uint32_t l1AOff = kRel * curM16;
                        const uint32_t l1BSubOff = sub * baseK * 32U;

                        if (s == 0U && sub == 0U && !useFastStart) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                            LoadL1BToL0B(l0B[l0Slot], l1B, nBlocks32, curKBlocks, slabDepth32, l1BSubOff);
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                            if (curKBlocks < mBlocks) {
                                const LoadData2DParams pLA{0U, static_cast<uint8_t>(mBlocks), 1U, 0U,
                                                           static_cast<uint16_t>(curKBlocks - 1U), false, 0U};
                                const uint32_t srcStepA = mBlocks << 9U;
                                for (uint32_t ki = 0U; ki < curKBlocks; ++ki) {
                                    LoadData(l0A[l0Slot][ki << 9U], l1A[l1AOff + ki * srcStepA], pLA);
                                }
                            } else {
                                const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks),
                                                           static_cast<uint16_t>(mBlocks), 0U, 0U, false, 0U};
                                const uint32_t dstStepA = curKBlocks << 9U;
                                for (uint32_t mi = 0U; mi < mBlocks; ++mi) {
                                    LoadData(l0A[l0Slot][mi * dstStepA], l1A[l1AOff + (mi << 9U)], pLA);
                                }
                            }
                        } else {
                            if (s == 0U && sub == 0U) {
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                            }
                            if (curKBlocks < mBlocks) {
                                const LoadData2DParams pLA{0U, static_cast<uint8_t>(mBlocks), 1U, 0U,
                                                           static_cast<uint16_t>(curKBlocks - 1U), false, 0U};
                                const uint32_t srcStepA = mBlocks << 9U;
                                for (uint32_t ki = 0U; ki < curKBlocks; ++ki) {
                                    LoadData(l0A[l0Slot][ki << 9U], l1A[l1AOff + ki * srcStepA], pLA);
                                }
                            } else {
                                const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks),
                                                           static_cast<uint16_t>(mBlocks), 0U, 0U, false, 0U};
                                const uint32_t dstStepA = curKBlocks << 9U;
                                for (uint32_t mi = 0U; mi < mBlocks; ++mi) {
                                    LoadData(l0A[l0Slot][mi * dstStepA], l1A[l1AOff + (mi << 9U)], pLA);
                                }
                            }
                            if (sub == 0U) {
                                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                            }
                            LoadL1BToL0B(l0B[l0Slot], l1B, nBlocks32, curKBlocks, slabDepth32, l1BSubOff);
                        }
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (sub + 1U == subCount) {
                            const uint32_t pf = s + nL1Slots;
                            if (pf < numSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t kRelPf = firstSlabK + (pf - 1U) * slabK;
                                const uint32_t kOff = kStart + kRelPf;
                                const uint32_t pfDepth = Min(slabK, myK - kRelPf);
                                LoadX2Nd2Nz(l1B, bGm, x2, kOff, pfDepth, N);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                            }
                        }

                        if (pass + 1U < mPass && s + 1U == numSlabs && sub + 1U == subCount) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                            const uint32_t pIdxN = (mPass == 2U) ? ((pass + 1U + (kp & 1U)) & 1U) : (pass + 1U);
                            const uint32_t mOffN = baseMOff + pIdxN * passM;
                            const uint32_t curMN = Min(passM, myM - pIdxN * passM);
                            const uint32_t curMN16 = Align32(curMN, 16U);

                            {
                                LocalTensor<int8_t> pfB0(TPosition::B1, l1BBase, l1BSize);
                                const uint32_t depth0 = Min(slabK, myK);
                                LoadX2Nd2Nz(pfB0, bGm, x2, kStart, depth0, N);
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                            }

                            LoadX1Nd2NzTiled(l1A, aGm, mOffN, curMN, curMN16, kStart, myK, K);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                            for (uint32_t ps = 1U; ps < preN; ++ps) {
                                LocalTensor<int8_t> pfB(TPosition::B1, l1BBase + ps * l1BSize, l1BSize);
                                const uint32_t kOff = kStart + ps * slabK;
                                const uint32_t depth = Min(slabK, myK - ps * slabK);
                                LoadX2Nd2Nz(pfB, bGm, x2, kOff, depth, N);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + ps));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (smallFractals && subStepGlobal > 0U && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = effM;
                        mm.n = static_cast<uint16_t>(n32);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (subStepGlobal == 0U);
                        Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }
                    if (++l1Slot == nL1Slots) {
                        l1Slot = 0U;
                    }
                }

                if (smallFractals) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

                const uint32_t fxN = (curM16 * rowStride <= 32768U) ? rowStride : n16;
                FixpipeParamsV220 fx{};
                fx.mSize = static_cast<uint16_t>(curM);
                fx.nSize = static_cast<uint16_t>(fxN);
                fx.srcStride = static_cast<uint16_t>(curM16);
                fx.dstStride = rowStride;
                fx.ndNum = 1U;
                if (useAtomic) {
                    if (!waitedPreZero) {
                        CrossCoreWaitFlag(10);
                        waitedPreZero = true;
                    }
                    SetAtomicAdd<int32_t>();
                    const uint32_t aSlot = (atomGroups > 1U) ? (kp % atomGroups) : 0U;
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                        pGm[static_cast<uint64_t>(aSlot) * slotStride + static_cast<uint64_t>(mOff) * rowStride], l0C, fx);
                    SetAtomicNone();
                } else {
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                        pGm[static_cast<uint64_t>(kp) * slotStride + static_cast<uint64_t>(mOff) * rowStride],
                        l0C, fx);
                }

                if (pass + 1U < mPass) {
                    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                }
            }
        } else if (useAtomic) {
            CrossCoreWaitFlag(10);
        }
        SyncAllAicToAllAiv_Aic();
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        EpilogueReduceRowsNN<true>(scale, pertokenScale, out, partials,
                                   td->m, td->n, td->kParts, td->rowStride, td->slotStride, td->usedAic,
                                   td->outputRowGrain, td->channelScaleCount, td->tokenScaleCount,
                                   td->useAtomic, true, false);
    }
}

__aicore__ inline void RunPureMSwapN1(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, blkIdx);
        const uint32_t K = td->k;
        const uint32_t kAic = (td->mStrip > 0U && td->mStrip <= K) ? td->mStrip : K;
        const uint32_t mOff = blkIdx * 16U;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> pGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

        constexpr uint32_t BASE_K = 2048U;
        constexpr uint32_t SLAB_K = 4096U;
        constexpr uint32_t N_SLOTS = 4U;
        constexpr uint32_t PRE_DEPTH = 3U;
        constexpr uint32_t L1_A_SIZE = 16U * SLAB_K;
        constexpr uint32_t L1_B_SIZE = 16U * SLAB_K;
        constexpr uint32_t L1_STRIDE = L1_A_SIZE + L1_B_SIZE;

        LocalTensor<int8_t> l0A[2] = {
            LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
            LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
        };
        LocalTensor<int8_t> l0B[2] = {
            LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
            LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
        };
        LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 4096U);

        const uint64_t aRowBase = static_cast<uint64_t>(mOff) * K;
        const uint32_t numSlabs = (kAic + SLAB_K - 1U) / SLAB_K;
        const uint32_t preN = Min(PRE_DEPTH, numSlabs);
        const uint32_t sPhase = blkIdx % numSlabs;

        for (uint32_t s = 0U; s < preN; ++s) {
            const uint32_t sReal = (s + sPhase < numSlabs) ? (s + sPhase) : (s + sPhase - numSlabs);
            const uint32_t l1Off = s * L1_STRIDE;
            LocalTensor<int8_t> l1A(TPosition::A1, l1Off, L1_A_SIZE);
            LocalTensor<int8_t> l1B(TPosition::B1, l1Off + L1_A_SIZE, L1_B_SIZE);
            const uint32_t kOff = sReal * SLAB_K;
            const uint16_t depth = static_cast<uint16_t>(Min(SLAB_K, kAic - kOff));
            Nd2NzParams pA{1U, 1U, depth, 0U, static_cast<uint16_t>(K), 16U, 1U, 0U};
            Nd2NzParams pB{1U, 16U, depth, 0U, static_cast<uint16_t>(K), 16U, 1U, 0U};
            DataCopy(l1A, bGm[kOff], pA);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s & 3U));
            DataCopy(l1B, aGm[aRowBase + kOff], pB);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + (s & 3U)));
        }

        uint32_t subStepGlobal = 0U;
        const uint32_t totalSubSteps = (kAic + BASE_K - 1U) / BASE_K;

        for (uint32_t s = 0U; s < numSlabs; ++s) {
            const uint32_t sReal = (s + sPhase < numSlabs) ? (s + sPhase) : (s + sPhase - numSlabs);
            const uint32_t l1Slot = s & 3U;
            const uint32_t l1Off = l1Slot * L1_STRIDE;
            LocalTensor<int8_t> l1A(TPosition::A1, l1Off, L1_A_SIZE);
            LocalTensor<int8_t> l1B(TPosition::B1, l1Off + L1_A_SIZE, L1_B_SIZE);

            const uint32_t slabDepth = Min(SLAB_K, kAic - sReal * SLAB_K);
            const uint32_t subCount = (slabDepth + BASE_K - 1U) / BASE_K;

            for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                const uint32_t l0Slot = subStepGlobal & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                const uint32_t curK = Min(BASE_K, slabDepth - sub * BASE_K);
                const uint32_t curKBlocks = (curK + 31U) >> 5U;

                if (subStepGlobal >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(evL0);
                }
                if (sub == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                }
                const LoadData2DParams pL{0U, static_cast<uint8_t>(curKBlocks), 1U, 0U, 0U, false, 0U};
                LoadData(l0A[l0Slot], l1A[sub * 16U * BASE_K], pL);
                if (sub == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                }
                LoadData(l0B[l0Slot], l1B[sub * 16U * BASE_K], pL);
                SetFlag<HardEvent::MTE1_M>(evL0);
                if (sub + 1U == subCount && (s + N_SLOTS < numSlabs)) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                }

                if (sub == 0U) {
                    const uint32_t pf = s + PRE_DEPTH;
                    if (pf < numSlabs) {
                        const uint32_t pfReal = (pf + sPhase < numSlabs) ? (pf + sPhase) : (pf + sPhase - numSlabs);
                        const uint32_t pfSlot = pf & 3U;
                        const uint32_t pfOff = pfSlot * L1_STRIDE;
                        LocalTensor<int8_t> pfA(TPosition::A1, pfOff, L1_A_SIZE);
                        LocalTensor<int8_t> pfB(TPosition::B1, pfOff + L1_A_SIZE, L1_B_SIZE);
                        if (pf >= N_SLOTS) {
                            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfSlot));
                        }
                        const uint32_t kOff = pfReal * SLAB_K;
                        const uint16_t pfDepth = static_cast<uint16_t>(Min(SLAB_K, kAic - kOff));
                        Nd2NzParams pA{1U, 1U, pfDepth, 0U, static_cast<uint16_t>(K), 16U, 1U, 0U};
                        Nd2NzParams pB{1U, 16U, pfDepth, 0U, static_cast<uint16_t>(K), 16U, 1U, 0U};
                        DataCopy(pfA, bGm[kOff], pA);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfSlot));
                        DataCopy(pfB, aGm[aRowBase + kOff], pB);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfSlot));
                    }
                }

                WaitFlag<HardEvent::MTE1_M>(evL0);
                if (curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                MmadParams mm{};
                mm.m = 2U;
                mm.n = 16U;
                mm.k = static_cast<uint16_t>(curK);
                mm.cmatrixInitVal = (subStepGlobal == 0U);
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                if (curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                if (subStepGlobal + 2U < totalSubSteps) {
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }
            }
        }

        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

        FixpipeParamsV220 fx{};
        fx.mSize = 1U;
        fx.nSize = 16U;
        fx.srcStride = 16U;
        fx.dstStride = 16U;
        fx.ndNum = 1U;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(blkIdx) * 128U], l0C, fx);
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t aicIdx = aivIdx >> 1U;
        const uint32_t peer = aivIdx & 1U;
        const uint32_t mOff = aicIdx * 16U;
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        const uint32_t K = td->k;
        const uint32_t kAic = (td->mStrip > 0U && td->mStrip <= K) ? td->mStrip : K;
        const uint32_t kAiv = K - kAic;
        const bool scalarTk = (td->tokenScaleCount == 1U);

        if (kAiv == 0U && peer != 0U) {
            CrossCoreWaitFlag(8);
            return;
        }

        GlobalTensor<int32_t> partialGm;
        GlobalTensor<float> channelGm, tokenGm;
        GlobalTensor<bfloat16_t> outGm;
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<float> ubCh(TPosition::VECCALC, 0U, 16U);
        LocalTensor<float> ubTk(TPosition::VECCALC, 512U, 16U);
        LocalTensor<int32_t> ubAcc(TPosition::VECCALC, 1024U, 32U);
        LocalTensor<int32_t> ubAivAcc(TPosition::VECCALC, 1280U, 32U);
        LocalTensor<float> ubF32(TPosition::VECCALC, 1536U, 16U);
        LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 2048U, 16U);

        if (peer == 0U) {
            DataCopyPad(ubCh, channelGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            if (scalarTk) {
                DataCopyPad(ubTk, tokenGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            } else {
                DataCopy(ubTk, tokenGm[mOff], 16U);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        if (kAiv > 0U) {
            GlobalTensor<int8_t> aGm, bGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));

            constexpr uint32_t CHUNK_K = 1024U;
            const uint32_t nChunks = kAiv / CHUNK_K;
            const uint32_t ciPhase = aicIdx % nChunks;
            const uint64_t aRowBase = static_cast<uint64_t>(mOff + peer * 8U) * K;
            const DataCopyParams pA{8U, static_cast<uint16_t>(CHUNK_K >> 5U),
                                    static_cast<uint16_t>((K - CHUNK_K) >> 5U), 0U};

            LocalTensor<int8_t> ubB[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 4096U, CHUNK_K),
                LocalTensor<int8_t>(TPosition::VECCALC, 5376U, CHUNK_K)
            };
            LocalTensor<int8_t> ubA[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 8192U, 8U * CHUNK_K),
                LocalTensor<int8_t>(TPosition::VECCALC, 16640U, 8U * CHUNK_K)
            };
            LocalTensor<float> ubAccF(TPosition::VECCALC, 25088U, 8U * CHUNK_K);
            LocalTensor<half> ubAHalf(TPosition::VECCALC, 65792U, 8U * CHUNK_K);
            LocalTensor<half> ubBHalf(TPosition::VECCALC, 131584U, CHUNK_K);
            LocalTensor<float> ubBlk1(TPosition::VECCALC, 83200U, 1024U);
            LocalTensor<int32_t> ubBlkI32(TPosition::VECCALC, 87552U, 1024U);

            const uint32_t k0 = kAic + ciPhase * CHUNK_K;
            DataCopy(ubB[0], bGm[k0], CHUNK_K);
            DataCopy(ubA[0], aGm[aRowBase + k0], pA);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Duplicate(ubAccF, 0.0f, 8U * CHUNK_K);
            PipeBarrier<PIPE_V>();

            const BinaryRepeatParams mlaP(1U, 1U, 1U, 8U, 4U, 4U);
            for (uint32_t ci = 0U; ci < nChunks; ++ci) {
                const uint32_t slot = ci & 1U;
                const uint32_t nxt = slot ^ 1U;
                if (ci + 1U < nChunks) {
                    if (ci >= 1U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                    }
                    uint32_t ciRealN = ci + 1U + ciPhase;
                    if (ciRealN >= nChunks) ciRealN -= nChunks;
                    const uint32_t kOff = kAic + ciRealN * CHUNK_K;
                    DataCopy(ubB[nxt], bGm[kOff], CHUNK_K);
                    DataCopy(ubA[nxt], aGm[aRowBase + kOff], pA);
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                }

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                Cast(ubBHalf, ubB[slot], RoundMode::CAST_NONE, CHUNK_K);
                Cast(ubAHalf, ubA[slot], RoundMode::CAST_NONE, 8U * CHUNK_K);
                if (ci + 2U < nChunks) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                }
                PipeBarrier<PIPE_V>();

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                set_vector_mask(~0ULL, ~0ULL);
#endif
                for (uint32_t r = 0U; r < 8U; ++r) {
                    MulAddDst<float, half, false>(ubAccF[r * CHUNK_K], ubAHalf[r * CHUNK_K], ubBHalf,
                                                  64U, 16U, mlaP);
                }
                PipeBarrier<PIPE_V>();
            }

            BlockReduceSum<float>(ubBlk1, ubAccF, 128, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Cast(ubBlkI32, ubBlk1, RoundMode::CAST_RINT, 1024U);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams redP(1U, 1U, 1U, 16U, 16U, 16U);
            Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[64], 64U, 8U, redP);
            PipeBarrier<PIPE_V>();
            Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[32], 32U, 8U, redP);
            PipeBarrier<PIPE_V>();
            Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[16], 16U, 8U, redP);
            PipeBarrier<PIPE_V>();
            Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[8], 8U, 8U, redP);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t r = 0U; r < 8U; ++r) {
                int32_t sum = 0;
                const uint32_t base = r * 128U;
                for (uint32_t j = 0U; j < 8U; ++j) {
                    sum += ubBlkI32.GetValue(base + j);
                }
                ubAivAcc.SetValue(r, sum);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            if (peer != 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(partialGm[static_cast<uint64_t>(aicIdx) * 128U + 32U], ubAivAcc, 8U);
                CrossCoreSetFlag<0x1, PIPE_MTE3>(12);
                CrossCoreWaitFlag(12);
                CrossCoreWaitFlag(8);
                return;
            }
            CrossCoreSetFlag<0x1, PIPE_MTE3>(12);
            CrossCoreWaitFlag(12);
            DataCopy(ubAivAcc[8U], partialGm[static_cast<uint64_t>(aicIdx) * 128U + 32U], 8U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        const float chVal = ubCh.GetValue(0);
        const float combinedScalar = scalarTk ? (chVal * ubTk.GetValue(0)) : 0.0f;
        if (!scalarTk) {
            Muls(ubTk, ubTk, chVal, 16U);
            PipeBarrier<PIPE_V>();
        }
        if (kAiv > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        CrossCoreWaitFlag(8);

        DataCopy(ubAcc, partialGm[static_cast<uint64_t>(aicIdx) * 128U], 16U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (kAiv > 0U) {
            Add(ubAcc, ubAcc, ubAivAcc, 16U);
            PipeBarrier<PIPE_V>();
        }
        Cast(ubF32, ubAcc, RoundMode::CAST_NONE, 16U);
        PipeBarrier<PIPE_V>();
        if (scalarTk) {
            Muls(ubF32, ubF32, combinedScalar, 16U);
        } else {
            Mul(ubF32, ubF32, ubTk, 16U);
        }
        PipeBarrier<PIPE_V>();
        Cast(ubOut, ubF32, RoundMode::CAST_RINT, 16U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[mOff], ubOut, 16U);
    }
}

__aicore__ inline void RunPureMSwapSmallN(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, blkIdx);
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t kAic = (td->mStrip > 0U && td->mStrip <= K) ? td->mStrip : K;
        const uint32_t K32 = td->x2PadSlotBytes;
        GM_ADDR x2TBase = partials + td->x2PadBaseBytes;
        const uint32_t mOff = blkIdx * 16U;

        GlobalTensor<int8_t> aGm, bTGm;
        GlobalTensor<int32_t> pGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        bTGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2TBase));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

        constexpr uint32_t BASE_K = 1024U;
        constexpr uint32_t SLAB_K = 4096U;
        constexpr uint32_t N_SLOTS = 4U;
        constexpr uint32_t PRE_DEPTH = 3U;
        constexpr uint32_t L1_A_SIZE = 16U * SLAB_K;
        constexpr uint32_t L1_B_SIZE = 16U * SLAB_K;
        constexpr uint32_t L1_STRIDE = L1_A_SIZE + L1_B_SIZE;

        LocalTensor<int8_t> l0A[2] = {
            LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
            LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
        };
        LocalTensor<int8_t> l0B[2] = {
            LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
            LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
        };
        LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 4096U);

        const uint64_t aRowBase = static_cast<uint64_t>(mOff) * K;
        const uint32_t numSlabs = (kAic + SLAB_K - 1U) / SLAB_K;
        const uint32_t preX1 = Min(N_SLOTS, numSlabs);
        const uint32_t preA = Min(PRE_DEPTH, numSlabs);

        const uint32_t sPhase = blkIdx % numSlabs;

        for (uint32_t s = 0U; s < preX1; ++s) {
            const uint32_t sReal = (s + sPhase < numSlabs) ? (s + sPhase) : (s + sPhase - numSlabs);
            const uint32_t l1Off = s * L1_STRIDE;
            LocalTensor<int8_t> l1B(TPosition::B1, l1Off + L1_A_SIZE, L1_B_SIZE);
            const uint32_t kOff = sReal * SLAB_K;
            const uint16_t depth = static_cast<uint16_t>(Min(SLAB_K, kAic - kOff));
            Nd2NzParams pB{1U, 16U, depth, 0U, static_cast<uint16_t>(K), 16U, 1U, 0U};
            DataCopy(l1B, aGm[aRowBase + kOff], pB);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + (s & 3U)));
        }

        CrossCoreWaitFlag(10);

        for (uint32_t s = 0U; s < preA; ++s) {
            const uint32_t sReal = (s + sPhase < numSlabs) ? (s + sPhase) : (s + sPhase - numSlabs);
            const uint32_t l1Off = s * L1_STRIDE;
            LocalTensor<int8_t> l1A(TPosition::A1, l1Off, L1_A_SIZE);
            const uint32_t kOff = sReal * SLAB_K;
            const uint16_t depth = static_cast<uint16_t>(Min(SLAB_K, kAic - kOff));
            Nd2NzParams pA{1U, static_cast<uint16_t>(N), depth, 0U, static_cast<uint16_t>(K32), 16U, 1U, 0U};
            DataCopy(l1A, bTGm[kOff], pA);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s & 3U));
        }

        uint32_t subStepGlobal = 0U;
        const uint32_t totalSubSteps = (kAic + BASE_K - 1U) / BASE_K;

        for (uint32_t s = 0U; s < numSlabs; ++s) {
            const uint32_t sReal = (s + sPhase < numSlabs) ? (s + sPhase) : (s + sPhase - numSlabs);
            const uint32_t l1Slot = s & 3U;
            const uint32_t l1Off = l1Slot * L1_STRIDE;
            LocalTensor<int8_t> l1A(TPosition::A1, l1Off, L1_A_SIZE);
            LocalTensor<int8_t> l1B(TPosition::B1, l1Off + L1_A_SIZE, L1_B_SIZE);

            const uint32_t slabDepth = Min(SLAB_K, kAic - sReal * SLAB_K);
            const uint32_t subCount = (slabDepth + BASE_K - 1U) / BASE_K;

            for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                const uint32_t l0Slot = subStepGlobal & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                const uint32_t curK = Min(BASE_K, slabDepth - sub * BASE_K);
                const uint32_t curKBlocks = (curK + 31U) >> 5U;

                if (subStepGlobal >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(evL0);
                }
                if (sub == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                }
                const LoadData2DParams pL{0U, static_cast<uint8_t>(curKBlocks), 1U, 0U, 0U, false, 0U};
                LoadData(l0A[l0Slot], l1A[sub * 16U * BASE_K], pL);
                if (sub == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                }
                LoadData(l0B[l0Slot], l1B[sub * 16U * BASE_K], pL);
                SetFlag<HardEvent::MTE1_M>(evL0);
                if (sub + 1U == subCount && (s + N_SLOTS < numSlabs)) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(4U + l1Slot));
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(4U + l1Slot));
                    const uint32_t pfB = s + N_SLOTS;
                    const uint32_t pfBReal = (pfB + sPhase < numSlabs) ? (pfB + sPhase) : (pfB + sPhase - numSlabs);
                    const uint32_t kOffB = pfBReal * SLAB_K;
                    const uint16_t pfDepthB = static_cast<uint16_t>(Min(SLAB_K, kAic - kOffB));
                    Nd2NzParams pB{1U, 16U, pfDepthB, 0U, static_cast<uint16_t>(K), 16U, 1U, 0U};
                    DataCopy(l1B, aGm[aRowBase + kOffB], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                }

                if (sub == 0U) {
                    const uint32_t pf = s + PRE_DEPTH;
                    if (pf < numSlabs) {
                        const uint32_t pfReal = (pf + sPhase < numSlabs) ? (pf + sPhase) : (pf + sPhase - numSlabs);
                        const uint32_t pfSlot = pf & 3U;
                        const uint32_t pfOff = pfSlot * L1_STRIDE;
                        LocalTensor<int8_t> pfA(TPosition::A1, pfOff, L1_A_SIZE);
                        if (pf >= N_SLOTS) {
                            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfSlot));
                        }
                        const uint32_t kOff = pfReal * SLAB_K;
                        const uint16_t pfDepth = static_cast<uint16_t>(Min(SLAB_K, kAic - kOff));
                        Nd2NzParams pA{1U, static_cast<uint16_t>(N), pfDepth, 0U, static_cast<uint16_t>(K32), 16U, 1U, 0U};
                        DataCopy(pfA, bTGm[kOff], pA);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfSlot));
                    }
                }

                WaitFlag<HardEvent::MTE1_M>(evL0);
                if (curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                MmadParams mm{};
                mm.m = static_cast<uint16_t>(N);
                mm.n = 16U;
                mm.k = static_cast<uint16_t>(curK);
                mm.cmatrixInitVal = (subStepGlobal == 0U);
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                if (curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                if (subStepGlobal + 2U < totalSubSteps) {
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }
            }
        }

        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

        FixpipeParamsV220 fx{};
        fx.mSize = static_cast<uint16_t>(N);
        fx.nSize = 16U;
        fx.srcStride = 16U;
        fx.dstStride = 16U;
        fx.ndNum = 1U;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(blkIdx) * 256U], l0C, fx);
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t K32 = td->x2PadSlotBytes;
        const uint32_t usedAic = td->usedAic;
        const uint32_t aivNum = usedAic * 2U;
        GM_ADDR x2TBase = partials + td->x2PadBaseBytes;

        const uint32_t totalG = (K + 127U) >> 7U;
        const uint32_t baseG = totalG / aivNum;
        const uint32_t remG = totalG % aivNum;
        const uint32_t myR0 = (aivIdx * baseG + Min(aivIdx, remG)) << 7U;
        const uint32_t myREnd = Min(K, ((aivIdx + 1U) * baseG + Min(aivIdx + 1U, remG)) << 7U);
        const uint32_t myRows = (myREnd > myR0) ? (myREnd - myR0) : 0U;

        if (myRows > 0U) {
            GlobalTensor<int8_t> bSrcGm, bTGm;
            bSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            bTGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2TBase));

            const uint32_t chunkR = (N <= 8U) ? 1280U : 512U;
            LocalTensor<int8_t> ubIn(TPosition::VECCALC, 0U, 10240U);
            LocalTensor<half> ubHalfIn(TPosition::VECCALC, 16384U, 10240U);
            LocalTensor<half> ubHalfT(TPosition::VECCALC, 49152U, 10240U);
            LocalTensor<int8_t> ubOut(TPosition::VECCALC, 81920U, 10240U);
            LocalTensor<uint32_t> ubOff(TPosition::VECCALC, 98304U, 10240U);
            LocalTensor<int32_t> ubOffI32(TPosition::VECCALC, 98304U, 10240U);

            {
                const uint32_t b0 = Min(chunkR, myRows);
                const uint32_t inBytes0 = b0 * N;
                const uint64_t srcOff0 = static_cast<uint64_t>(myR0) * N;
                if ((inBytes0 & 31U) == 0U) {
                    DataCopy(ubIn, bSrcGm[srcOff0], inBytes0);
                } else {
                    DataCopyPad(ubIn, bSrcGm[srcOff0], {1U, inBytes0, 0U, 0U, 0U},
                                DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            for (uint32_t r = 0U; r < 8U; ++r) {
                ubOff.SetValue(r, r * N * 2U);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            const uint32_t pow2Lim = (chunkR == 1280U) ? 1024U : 512U;
            for (uint32_t step = 8U; step < pow2Lim; step <<= 1U) {
                Adds(ubOffI32[step], ubOffI32, static_cast<int32_t>(step * N * 2U), step);
                PipeBarrier<PIPE_V>();
            }
            if (chunkR == 1280U) {
                Adds(ubOffI32[1024U], ubOffI32, static_cast<int32_t>(1024U * N * 2U), 256U);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t c = 1U; c < N; ++c) {
                Adds(ubOffI32[c * chunkR], ubOffI32, static_cast<int32_t>(c * 2U), chunkR);
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t done = 0U; done < myRows; done += chunkR) {
                const uint32_t bCur = Min(chunkR, myRows - done);
                const uint32_t bCur32 = Align32(bCur, 32U);
                if (done > 0U) {
                    const uint32_t inBytes = bCur * N;
                    const uint64_t srcOff = static_cast<uint64_t>(myR0 + done) * N;
                    if ((inBytes & 31U) == 0U) {
                        DataCopy(ubIn, bSrcGm[srcOff], inBytes);
                    } else {
                        DataCopyPad(ubIn, bSrcGm[srcOff], {1U, inBytes, 0U, 0U, 0U},
                                    DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                Cast(ubHalfIn, ubIn, RoundMode::CAST_NONE, bCur32 * N);
                PipeBarrier<PIPE_V>();
                if (bCur == chunkR) {
                    Gather(ubHalfT.ReinterpretCast<uint16_t>(),
                           ubHalfIn.ReinterpretCast<uint16_t>(),
                           ubOff, 0U, N * chunkR);
                } else {
                    for (uint32_t c = 0U; c < N; ++c) {
                        Gather(ubHalfT[c * bCur32].ReinterpretCast<uint16_t>(),
                               ubHalfIn.ReinterpretCast<uint16_t>(),
                               ubOff[c * chunkR], 0U, bCur32);
                    }
                }
                PipeBarrier<PIPE_V>();
                Cast(ubOut, ubHalfT, RoundMode::CAST_TRUNC, bCur32 * N);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                for (uint32_t c = 0U; c < N; ++c) {
                    const uint64_t dstOff = static_cast<uint64_t>(c) * K32 + myR0 + done;
                    if ((bCur & 31U) == 0U) {
                        DataCopy(bTGm[dstOff], ubOut[c * bCur32], bCur);
                    } else {
                        DataCopyPad(bTGm[dstOff], ubOut[c * bCur32], {1U, bCur, 0U, 0U, 0U});
                    }
                }
                if (done + chunkR < myRows) {
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
        }

        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
        CrossCoreWaitFlag(14);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(10);

        const uint32_t aicIdx = aivIdx >> 1U;
        const uint32_t peer = aivIdx & 1U;
        if (peer != 0U) {
            CrossCoreWaitFlag(8);
            return;
        }

        const uint32_t mOff = aicIdx * 16U;
        const uint32_t chCount = td->channelScaleCount;
        const uint32_t tkCount = td->tokenScaleCount;
        const bool scalarCh = (chCount == 1U);
        const bool scalarTk = (tkCount == 1U);

        GlobalTensor<float> channelGm, tokenGm;
        GlobalTensor<int32_t> partialGm;
        GlobalTensor<bfloat16_t> outGm;
        channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<float> ubCh(TPosition::VECCALC, 0U, 16U);
        LocalTensor<float> ubTk(TPosition::VECCALC, 512U, 16U);
        LocalTensor<float> ubScaleTile(TPosition::VECCALC, 1024U, 256U);
        LocalTensor<float> ubTokenTile(TPosition::VECCALC, 2048U, 256U);
        LocalTensor<int32_t> ubAcc(TPosition::VECCALC, 3072U, 256U);
        LocalTensor<float> ubF32(TPosition::VECCALC, 4096U, 256U);
        LocalTensor<float> ubF32T(TPosition::VECCALC, 5120U, 256U);
        LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 6144U, 256U);
        LocalTensor<uint32_t> ubTransOff(TPosition::VECCALC, 7168U, 256U);

        DataCopyPad(ubCh, channelGm, {1U, chCount * 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        if (scalarTk) {
            DataCopyPad(ubTk, tokenGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        } else {
            DataCopy(ubTk, tokenGm[mOff], 16U);
        }
        for (uint32_t r = 0U; r < 16U; ++r) {
            for (uint32_t c = 0U; c < N; ++c) {
                ubTransOff.SetValue(r * N + c, (c * 16U + r) * 4U);
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        const uint32_t elems = N * 16U;
        if (scalarCh) {
            Duplicate(ubScaleTile, ubCh.GetValue(0), elems);
        } else {
            for (uint32_t c = 0U; c < N; ++c) {
                Duplicate(ubScaleTile[c * 16U], ubCh.GetValue(c), 16U);
            }
        }
        if (scalarTk) {
            Duplicate(ubTokenTile, ubTk.GetValue(0), elems);
        } else {
            for (uint32_t c = 0U; c < N; ++c) {
                DataCopy(ubTokenTile[c * 16U], ubTk, 16U);
            }
        }
        PipeBarrier<PIPE_V>();
        Mul(ubScaleTile, ubScaleTile, ubTokenTile, elems);
        PipeBarrier<PIPE_V>();

        CrossCoreWaitFlag(8);

        DataCopy(ubAcc, partialGm[static_cast<uint64_t>(aicIdx) * 256U], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(ubF32, ubAcc, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Mul(ubF32, ubF32, ubScaleTile, elems);
        PipeBarrier<PIPE_V>();
        Gather(ubF32T.ReinterpretCast<uint32_t>(),
               ubF32.ReinterpretCast<uint32_t>(),
               ubTransOff, 0U, elems);
        PipeBarrier<PIPE_V>();
        Cast(ubOut, ubF32T, RoundMode::CAST_RINT, elems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        DataCopy(outGm[static_cast<uint64_t>(mOff) * N], ubOut, elems);
    }
}

__aicore__ inline void RunPureMSwapNarrowN(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    __gm__ const CoreTilingSlot* td = nullptr;
    if ASCEND_IS_AIC {
        td = GetAicTilingSlot(tiling, blkIdx);
    } else {
        td = GetAivTilingSlot(tiling, blkIdx);
    }
    if (td->n == 1U) {
        RunPureMSwapN1(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else {
        RunPureMSwapSmallN(x1, x2, scale, pertokenScale, out, partials, tiling);
    }
}

__aicore__ inline void RunHybridM1(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, kp);
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t kParts = td->kParts;
        const uint32_t slotStride = td->slotStride;
        const uint32_t activeAivs = (M == 1U) ? 1U : M;
        const uint32_t wakeAics = (activeAivs + 1U) >> 1U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, 32U, kParts, kp, kStart, myK);

        if (myK > 0U) {
            constexpr uint32_t SLAB_K = 256U;
            constexpr uint32_t N_SLOTS = 6U;
            constexpr uint32_t L1_SLOT_BYTES = 65536U;
            const uint32_t numSlabs = (myK + SLAB_K - 1U) >> 8U;
            const uint32_t preN = Min(N_SLOTS, numSlabs);
            const uint16_t effM = (M == 1U) ? 2U : static_cast<uint16_t>(M);

            GlobalTensor<int8_t> aGm, bGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            LocalTensor<int8_t> l1A(TPosition::A1, 0U, 65536U);
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 4096U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 4096U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 4096U);

            {
                Nd2NzParams pA{1U, static_cast<uint16_t>(M), static_cast<uint16_t>(myK), 0U,
                               static_cast<uint16_t>(K), 16U, 1U, 0U};
                DataCopy(l1A, aGm[kStart], pA);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                for (uint32_t s = 0U; s < preN; ++s) {
                    LocalTensor<int8_t> l1B(TPosition::B1, L1_SLOT_BYTES + s * L1_SLOT_BYTES, L1_SLOT_BYTES);
                    const uint32_t kOff = kStart + (s << 8U);
                    const uint16_t d = static_cast<uint16_t>(Min(SLAB_K, myK - (s << 8U)));
                    Nd2NzParams pB{1U, d, 256U, 0U, 256U, d, 1U, 0U};
                    DataCopy(l1B, bGm[static_cast<uint64_t>(kOff) << 8U], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(1U + s));
                }
            }

            uint32_t l1Slot = 0U;
            for (uint32_t s = 0U; s < numSlabs; ++s) {
                const uint32_t aSlot = s & 1U;
                const uint32_t slabDepth = Min(SLAB_K, myK - (s << 8U));
                const uint8_t curKBlks = static_cast<uint8_t>(slabDepth >> 5U);
                const uint32_t colStep = slabDepth << 5U;
                LocalTensor<int8_t> l1B(TPosition::B1, L1_SLOT_BYTES + l1Slot * L1_SLOT_BYTES, L1_SLOT_BYTES);

                if (s >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(2U + aSlot));
                }
                if (s == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }
                LoadData(l0A[aSlot], l1A[s << 12U], LoadData2DParams{0U, curKBlks, 1U, 0U, 0U, false, 0U});

                if (s >= 1U) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(1U + l1Slot));
                const LoadData2dTransposeParams pLB{0U, curKBlks, 1U, 7U, 0U, 0U};
                LoadDataWithTranspose(l0B[0][0U], l1B[0U], pLB);
                LoadDataWithTranspose(l0B[0][1024U], l1B[colStep], pLB);
                LoadDataWithTranspose(l0B[0][2048U], l1B[colStep * 2U], pLB);
                LoadDataWithTranspose(l0B[0][3072U], l1B[colStep * 3U], pLB);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                if (s > 0U && slabDepth < 128U) {
                    PipeBarrier<PIPE_M>();
                }
                MmadParams mm{};
                mm.m = effM;
                mm.n = 128U;
                mm.k = static_cast<uint16_t>(slabDepth);
                mm.cmatrixInitVal = (s == 0U);
                Mmad(l0C[0U], l0A[aSlot], l0B[0], mm);
                if (s + 1U < numSlabs) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                }

                if (s >= 1U) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                }
                LoadDataWithTranspose(l0B[1][0U], l1B[colStep * 4U], pLB);
                LoadDataWithTranspose(l0B[1][1024U], l1B[colStep * 5U], pLB);
                LoadDataWithTranspose(l0B[1][2048U], l1B[colStep * 6U], pLB);
                LoadDataWithTranspose(l0B[1][3072U], l1B[colStep * 7U], pLB);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

                const uint32_t pf = s + N_SLOTS;
                if (pf < numSlabs) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    const uint32_t kOff = kStart + (pf << 8U);
                    const uint16_t pfDepth = static_cast<uint16_t>(Min(SLAB_K, myK - (pf << 8U)));
                    Nd2NzParams pB{1U, pfDepth, 256U, 0U, 256U, pfDepth, 1U, 0U};
                    DataCopy(l1B, bGm[static_cast<uint64_t>(kOff) << 8U], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(1U + l1Slot));
                }

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                if (s > 0U && slabDepth < 128U) {
                    PipeBarrier<PIPE_M>();
                }
                Mmad(l0C[2048U], l0A[aSlot], l0B[1], mm);
                if (s + 1U < numSlabs) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                }
                if (s + 2U < numSlabs) {
                    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(2U + aSlot));
                }

                if (++l1Slot == N_SLOTS) {
                    l1Slot = 0U;
                }
            }

            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

            FixpipeParamsV220 fx{};
            fx.mSize = static_cast<uint16_t>(M);
            fx.nSize = 256U;
            fx.srcStride = 16U;
            fx.dstStride = 256U;
            fx.ndNum = 1U;
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(kp) * slotStride], l0C, fx);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(6);
        CrossCoreWaitFlag(6);
        if (kp < wakeAics) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        const uint32_t M = td->m;
        const uint32_t activeAivs = (M == 1U) ? 1U : M;
        const uint32_t wakeAics = (activeAivs + 1U) >> 1U;
        if (aivIdx >= wakeAics * 2U) {
            return;
        }
        if (aivIdx >= activeAivs) {
            CrossCoreWaitFlag(7);
            return;
        }

        InitAivState();
        const uint32_t kParts = td->kParts;
        const uint32_t slotStride = td->slotStride;
        const uint32_t chCount = td->channelScaleCount;
        const uint32_t tkCount = td->tokenScaleCount;
        const uint32_t row = aivIdx;

        GlobalTensor<float> chGm, tkGm;
        GlobalTensor<int32_t> pGm;
        GlobalTensor<bfloat16_t> outGm;
        chGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<float> ubScale(TPosition::VECCALC, 0U, 256U);
        LocalTensor<float> ubTk(TPosition::VECCALC, 1024U, 16U);
        LocalTensor<float> ubF32(TPosition::VECCALC, 1280U, 256U);
        LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 2304U, 256U);
        LocalTensor<int32_t> ubAll(TPosition::VECCALC, 4096U, 6144U);

        if (chCount == 1U) {
            DataCopyPad(ubScale, chGm, {1U, 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        } else {
            DataCopy(ubScale, chGm[0], 256U);
        }
        DataCopyPad(ubTk, tkGm[tkCount == 1U ? 0U : row], {1U, 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const float tkVal = ubTk.GetValue(0);
        if (chCount == 1U) {
            Duplicate(ubScale, ubScale.GetValue(0) * tkVal, 256U);
        } else {
            Muls(ubScale, ubScale, tkVal, 256U);
        }
        PipeBarrier<PIPE_V>();

        CrossCoreWaitFlag(7);

        if (M == 1U) {
            DataCopy(ubAll, pGm[0], kParts * 256U);
        } else {
            DataCopy(ubAll, pGm[static_cast<uint64_t>(row) * 256U],
                     DataCopyParams{static_cast<uint16_t>(kParts), 32U,
                                    static_cast<uint16_t>((slotStride - 256U) >> 3U), 0U});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t rem = kParts;
        while (rem > 1U) {
            const uint32_t halfR = rem >> 1U;
            Add(ubAll[0], ubAll[0], ubAll[(rem - halfR) * 256U], halfR * 256U);
            PipeBarrier<PIPE_V>();
            rem -= halfR;
        }

        Cast(ubF32, ubAll[0], RoundMode::CAST_NONE, 256U);
        PipeBarrier<PIPE_V>();
        Mul(ubF32, ubF32, ubScale, 256U);
        PipeBarrier<PIPE_V>();
        Cast(ubOut, ubF32, RoundMode::CAST_RINT, 256U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[static_cast<uint64_t>(row) * 256U], ubOut, 256U);
    }
}

__aicore__ inline void RunSmallN16Fast(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, kp);
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            constexpr uint32_t SLAB_K = 2048U;
            constexpr uint32_t BASE_K = 1024U;
            const uint32_t padSlots = (td->mStrip > 0U) ? td->mStrip : 2U;
            const uint32_t numSlabs = (myK + SLAB_K - 1U) / SLAB_K;
            const uint32_t totalSubSteps = (myK + BASE_K - 1U) / BASE_K;
            GlobalTensor<int8_t> aGm, bPadGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * padSlots * x2PadSlotBytes));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            LocalTensor<int8_t> l1A(TPosition::A1, 0U, 65536U);
            LocalTensor<int8_t> l1B[2] = {
                LocalTensor<int8_t>(TPosition::B1, 65536U, 65536U),
                LocalTensor<int8_t>(TPosition::B1, 131072U, 65536U)
            };
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 16384U);

            Nd2NzParams pA{1U, static_cast<uint16_t>(M), static_cast<uint16_t>(myK), 0U,
                           static_cast<uint16_t>(K), 16U, 1U, 0U};
            DataCopy(l1A, aGm[kStart], pA);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            uint32_t subStepGlobal = 0U;
            for (uint32_t s = 0U; s < numSlabs; ++s) {
                const uint32_t slot = s & 1U;
                const uint32_t slabDepth = Min(SLAB_K, myK - s * SLAB_K);
                const uint16_t slabDepth32 = Align(slabDepth, 32U);
                const uint32_t subCount = (slabDepth + BASE_K - 1U) / BASE_K;

                if (s >= 2U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
                }
                CrossCoreWaitFlag(8);
                DataCopy(l1B[slot], bPadGm[(s % padSlots) * x2PadSlotBytes], DataCopyParams{1U, slabDepth32, 0U, 0U});
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + slot));
                if (s + padSlots < numSlabs) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }

                for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                    const uint32_t l0Slot = subStepGlobal & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    const uint32_t curK = Min(BASE_K, slabDepth - sub * BASE_K);
                    const uint8_t curKBlks = static_cast<uint8_t>((curK + 31U) >> 5U);

                    if (subStepGlobal >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    if (s == 0U && sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    }
                    LoadData(l0A[l0Slot], l1A[(s * SLAB_K + sub * BASE_K) * 16U],
                             LoadData2DParams{0U, curKBlks, 1U, 0U, 0U, false, 0U});
                    if (sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + slot));
                    }
                    LoadDataWithTranspose(l0B[l0Slot], l1B[slot][sub * BASE_K * 32U],
                                          LoadData2dTransposeParams{0U, curKBlks, 1U, 1U, 0U, 0U});
                    SetFlag<HardEvent::MTE1_M>(evL0);
                    if (sub + 1U == subCount && (s + 2U < numSlabs)) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    if (subStepGlobal > 0U && curK <= 512U) {
                        PipeBarrier<PIPE_M>();
                    }
                    MmadParams mm{};
                    mm.m = static_cast<uint16_t>(M);
                    mm.n = 32U;
                    mm.k = static_cast<uint16_t>(curK);
                    mm.cmatrixInitVal = (subStepGlobal == 0U);
                    Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                    if (subStepGlobal + 2U < totalSubSteps) {
                        SetFlag<HardEvent::M_MTE1>(evL0);
                    }
                }
            }

            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

            FixpipeParamsV220 fx{};
            fx.mSize = static_cast<uint16_t>(M);
            fx.nSize = 16U;
            fx.srcStride = 16U;
            fx.dstStride = 16U;
            fx.ndNum = 1U;
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(kp) * 256U], l0C, fx);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(6);
        CrossCoreWaitFlag(6);
        if (kp == 0U) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
        }
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        const uint32_t padSlots = (td->mStrip > 0U) ? td->mStrip : 2U;
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        const uint32_t kp = aivIdx >> 1U;
        const uint32_t peer = aivIdx & 1U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            constexpr uint32_t SLAB_K = 2048U;
            const uint32_t numSlabs = (myK + SLAB_K - 1U) / SLAB_K;
            GlobalTensor<int8_t> bSrcGm, bPadGm;
            bSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * padSlots * x2PadSlotBytes));

            LocalTensor<int8_t> ubEven[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 256U, 16384U),
                LocalTensor<int8_t>(TPosition::VECCALC, 16896U, 16384U)
            };
            LocalTensor<int8_t> ubOdd[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 33536U, 16384U),
                LocalTensor<int8_t>(TPosition::VECCALC, 50176U, 16384U)
            };
            LocalTensor<int8_t> ubOut[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 66816U, 32768U),
                LocalTensor<int8_t>(TPosition::VECCALC, 99584U, 32768U)
            };

            {
                const uint32_t d0 = Min(SLAB_K, myK);
                const uint32_t half0 = (d0 >> 1U) & ~15U;
                const uint32_t r0 = (peer == 0U) ? 0U : half0;
                const uint32_t mr0 = (peer == 0U) ? half0 : (d0 - half0);
                const uint32_t inB0 = mr0 * 16U;
                const uint64_t src0 = static_cast<uint64_t>(kStart + r0) * 16U;
                DataCopy(ubEven[0], bSrcGm[src0], inB0);
                DataCopyPad(ubOdd[0], bSrcGm[src0 + 16ULL], {1U, inB0 - 16U, 0U, 0U, 0U},
                            DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            for (uint32_t s = 0U; s < numSlabs; ++s) {
                const uint32_t slot = s & 1U;
                const uint32_t nxt = slot ^ 1U;
                if (s >= padSlots) {
                    CrossCoreWaitFlag(9);
                }
                const uint32_t slabDepth = Min(SLAB_K, myK - s * SLAB_K);
                const uint32_t half0 = (slabDepth >> 1U) & ~15U;
                const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                const uint32_t l2Off = (s % padSlots) * x2PadSlotBytes;

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                if (s + 1U < numSlabs) {
                    if (s >= 1U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                    }
                    const uint32_t dN = Min(SLAB_K, myK - (s + 1U) * SLAB_K);
                    const uint32_t hN = (dN >> 1U) & ~15U;
                    const uint32_t rN = (peer == 0U) ? 0U : hN;
                    const uint32_t mrN = (peer == 0U) ? hN : (dN - hN);
                    const uint32_t inBN = mrN * 16U;
                    const uint64_t srcN = static_cast<uint64_t>(kStart + (s + 1U) * SLAB_K + rN) * 16U;
                    DataCopy(ubEven[nxt], bSrcGm[srcN], inBN);
                    DataCopyPad(ubOdd[nxt], bSrcGm[srcN + 16ULL], {1U, inBN - 16U, 0U, 0U, 0U},
                                DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                }
                if (s >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                }
                const uint8_t reps = static_cast<uint8_t>(myRows >> 4U);
                Copy(ubOut[slot].ReinterpretCast<uint32_t>(), ubEven[slot].ReinterpretCast<uint32_t>(),
                     64U, reps, {2U, 1U, 16U, 8U});
                Copy(ubOut[slot][32U].ReinterpretCast<uint32_t>(), ubOdd[slot].ReinterpretCast<uint32_t>(),
                     64U, reps, {2U, 1U, 16U, 8U});
                if (s + 2U < numSlabs) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                }
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                DataCopy(bPadGm[l2Off + myR0 * 32U], ubOut[slot], myRows * 32U);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                if (s + 2U < numSlabs) {
                    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                }
            }
        }

        if (aivIdx >= 2U) {
            return;
        }
        if (aivIdx == 1U) {
            CrossCoreWaitFlag(7);
            return;
        }

        GlobalTensor<float> chGm, tkGm;
        GlobalTensor<int32_t> pGm;
        GlobalTensor<bfloat16_t> outGm;
        chGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<float> ubCh(TPosition::VECCALC, 133120U, 16U);
        LocalTensor<float> ubTk(TPosition::VECCALC, 133376U, 16U);
        LocalTensor<float> ubScaleTile(TPosition::VECCALC, 133632U, 256U);
        LocalTensor<float> ubTokenTile(TPosition::VECCALC, 134656U, 256U);
        LocalTensor<int32_t> ubAcc(TPosition::VECCALC, 135680U, 256U);
        LocalTensor<float> ubF32(TPosition::VECCALC, 136704U, 256U);
        LocalTensor<bfloat16_t> ubOutEpi(TPosition::VECCALC, 137728U, 256U);
        LocalTensor<int32_t> ubAll(TPosition::VECCALC, 139264U, 8192U);

        const uint32_t elems = M * 16U;
        const uint32_t chCount = td->channelScaleCount;
        const uint32_t tkCount = td->tokenScaleCount;
        DataCopyPad(ubCh, chGm, {1U, chCount * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        DataCopyPad(ubTk, tkGm, {1U, tkCount * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

        if (chCount == 1U) {
            Duplicate(ubScaleTile, ubCh.GetValue(0), elems);
        } else {
            for (uint32_t r = 0U; r < M; ++r) {
                DataCopy(ubScaleTile[r * 16U], ubCh, 16U);
            }
        }
        if (tkCount == 1U) {
            Duplicate(ubTokenTile, ubTk.GetValue(0), elems);
        } else {
            for (uint32_t r = 0U; r < M; ++r) {
                Duplicate(ubTokenTile[r * 16U], ubTk.GetValue(r), 16U);
            }
        }
        PipeBarrier<PIPE_V>();
        Mul(ubScaleTile, ubScaleTile, ubTokenTile, elems);
        PipeBarrier<PIPE_V>();

        SyncAllAicToAllAiv_Aiv();

        DataCopy(ubAll, pGm[0], kParts * 256U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t rem = kParts;
        while (rem > 2U) {
            const uint32_t halfR = rem >> 1U;
            for (uint32_t j = 0U; j < halfR; ++j) {
                Add(ubAll[j * 256U], ubAll[j * 256U], ubAll[(rem - halfR + j) * 256U], elems);
            }
            PipeBarrier<PIPE_V>();
            rem -= halfR;
        }
        Add(ubAcc, ubAll[0], ubAll[256U], elems);
        PipeBarrier<PIPE_V>();

        Cast(ubF32, ubAcc, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Mul(ubF32, ubF32, ubScaleTile, elems);
        PipeBarrier<PIPE_V>();
        Cast(ubOutEpi, ubF32, RoundMode::CAST_RINT, elems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[0], ubOutEpi, elems);
    }
}

__aicore__ inline void StageOperands(const GlobalTensor<int8_t>& a, const GlobalTensor<int8_t>& b,
                                      LocalTensor<int8_t>& l1A, LocalTensor<int8_t>& l1B,
                                      const CoreTilingSlot& data, uint32_t row, uint32_t col,
                                      uint32_t kOffset, uint16_t rows, uint16_t cols, uint16_t depth)
{
    const Nd2NzParams aLayout{1, rows, depth, 0, static_cast<uint16_t>(data.k), Align(rows, 16), 1, 0};
    const Nd2NzParams bLayout{1, depth, cols, 0, static_cast<uint16_t>(data.n), Align(depth, 32), 1, 0};
    const auto left = a[row * data.k + kOffset];
    DataCopy(l1A, left, aLayout);
    if (rows == 1) {
        DataCopy(l1A[32], left, aLayout);
    }
    DataCopy(l1B, b[kOffset * data.n + col], bLayout);
}

__aicore__ inline void LoadOperands(LocalTensor<int8_t>& l0A, LocalTensor<int8_t>& l0B,
                                     const LocalTensor<int8_t>& l1A, const LocalTensor<int8_t>& l1B,
                                     uint16_t rows, uint16_t cols, uint16_t depth)
{
    const uint16_t mBlocks = Align(rows, 16) / 16;
    const uint16_t kBlocks = Align(depth, 32) / 32;
    const auto nBlocks = static_cast<uint8_t>(Align(cols, 32) / 32);
    const LoadData2DParams aLoad{0, static_cast<uint8_t>(kBlocks), mBlocks, 0, 0, false, 0};
    for (uint32_t i = 0; i < mBlocks; ++i) {
        LoadData(l0A[i * kBlocks * 512], l1A[i * 512], aLoad);
    }
    const auto dstGap = static_cast<uint16_t>(2 * nBlocks - 1);
    const LoadData2dTransposeParams bLoad{0, static_cast<uint8_t>(kBlocks), 1, dstGap, 0, 0};
    for (uint32_t i = 0; i < nBlocks; ++i) {
        LoadDataWithTranspose(l0B[i * 1024], l1B[i * kBlocks * 1024], bLoad);
    }
}

__aicore__ inline void RunGeneralFallback(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, const CoreTilingSlot& data)
{
    if ASCEND_IS_AIC {
        InitAicState();
        GlobalTensor<int8_t> a, b;
        GlobalTensor<int32_t> partial;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

        LocalTensor<int8_t> l1A[2] = {
            LocalTensor<int8_t>(TPosition::A1, 0, ABytes),
            LocalTensor<int8_t>(TPosition::A1, L1SlotBytes, ABytes)
        };
        LocalTensor<int8_t> l1B[2] = {
            LocalTensor<int8_t>(TPosition::B1, ABytes, BBytes),
            LocalTensor<int8_t>(TPosition::B1, L1SlotBytes + ABytes, BBytes)
        };
        LocalTensor<int8_t> l0A(TPosition::A2, 0, ABytes);
        LocalTensor<int8_t> l0B(TPosition::B2, 0, BBytes);
        LocalTensor<int32_t> l0C(TPosition::CO1, 0, TileM * TileN);

        for (uint32_t task = GetBlockIdx(); task < data.taskCount; task += data.cubeCores) {
            const uint32_t end = (task + 1) * data.tilesPerTask;
            for (uint32_t tile = task * data.tilesPerTask; tile < end; ++tile) {
                const uint32_t row = tile / data.nTiles * TileM;
                const uint32_t col = tile % data.nTiles * TileN;
                const auto rows = static_cast<uint16_t>(Min(TileM, data.m - row));
                const auto cols = static_cast<uint16_t>(Min(TileN, data.n - col));
                const uint32_t last = data.k;

                StageOperands(a, b, l1A[0], l1B[0], data, row, col, 0, rows, cols,
                              static_cast<uint16_t>(Min(TileK, last)));
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                uint32_t slot = 0;
                for (uint32_t k = 0; k < last; k += TileK, slot ^= 1U) {
                    const bool hasNext = k + TileK < last;
                    const auto current = static_cast<event_t>(slot);
                    const auto next = static_cast<event_t>(slot ^ 1U);
                    if (hasNext) {
                        if (k != 0) {
                            WaitFlag<HardEvent::MTE1_MTE2>(next);
                        }
                        StageOperands(a, b, l1A[slot ^ 1U], l1B[slot ^ 1U], data, row, col, k + TileK, rows, cols,
                                      static_cast<uint16_t>(Min(TileK, last - (k + TileK))));
                        SetFlag<HardEvent::MTE2_MTE1>(next);
                    }

                    const auto depth = static_cast<uint16_t>(Min(TileK, last - k));
                    WaitFlag<HardEvent::MTE2_MTE1>(current);
                    if (k != 0) {
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                    LoadOperands(l0A, l0B, l1A[slot], l1B[slot], rows, cols, depth);
                    if (k + 2 * TileK < last) {
                        SetFlag<HardEvent::MTE1_MTE2>(current);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mm{};
                    mm.m = rows == 1 ? 2 : rows;
                    mm.n = Align(cols, 32);
                    mm.k = depth;
                    mm.cmatrixInitVal = k == 0;
                    Mmad(l0C, l0A, l0B, mm);
                    if (hasNext) {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                }

                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                FixpipeParamsV220 copy{};
                copy.mSize = rows;
                copy.nSize = Align(cols, 16);
                copy.srcStride = Align(rows, 16);
                copy.dstStride = TileN;
                copy.ndNum = 1;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(partial[tile * TileM * TileN], l0C, copy);
                PipeBarrier<PIPE_ALL>();
            }
        }
        CrossCoreSetFlag<2, PIPE_FIX>(CubeDone);
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t core = GetBlockIdx() / 2;
        const uint32_t peer = GetBlockIdx() % 2;

        GlobalTensor<float> channelGm, tokenGm;
        GlobalTensor<int32_t> partial;
        GlobalTensor<bfloat16_t> outGm;
        channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<int32_t> accumulated(TPosition::VECCALC, 0, TileN);
        LocalTensor<float> scaled(TPosition::VECCALC, 256, TileN);
        LocalTensor<float> channel(TPosition::VECCALC, 512, MaxN);
        LocalTensor<float> token(TPosition::VECCALC, 1536, 256);
        LocalTensor<bfloat16_t> result(TPosition::VECCALC, 2560, TileN);
        DataCopyPad(channel, channelGm, {1, data.channelScaleCount * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        DataCopyPad(token, tokenGm, {1, data.tokenScaleCount * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const bool scalarToken = data.tokenScaleCount == 1;
        const bool scalarChannel = data.channelScaleCount == 1;
        const float channelValue = scalarChannel ? channel.GetValue(0) : 0.0f;

        CrossCoreWaitFlag(CubeDone);
        for (uint32_t task = core; task < data.taskCount; task += data.cubeCores) {
            const uint32_t end = (task + 1) * data.tilesPerTask;
            for (uint32_t tile = task * data.tilesPerTask; tile < end; ++tile) {
                const uint32_t rowBase = tile / data.nTiles * TileM;
                const uint32_t col = tile % data.nTiles * TileN;
                const uint32_t rows = Min(TileM, data.m - rowBase);
                const uint32_t cols = Min(TileN, data.n - col);
                const uint32_t grain = data.outputRowGrain;
                const uint32_t groups = (rows + grain - 1) / grain;
                const uint32_t first = (peer * groups / 2) * grain;
                const uint32_t last = Min(rows, ((peer + 1) * groups / 2) * grain);
                for (uint32_t offset = first; offset < last; ++offset) {
                    const uint32_t row = rowBase + offset;
                    const uint32_t workspace = (tile * TileM + offset) * TileN;
                    DataCopy(accumulated, partial[workspace], Align(cols, 16));
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    Cast(scaled, accumulated, RoundMode::CAST_NONE, cols);
                    PipeBarrier<PIPE_V>();
                    if (scalarChannel) {
                        Muls(scaled, scaled, channelValue, cols);
                    } else {
                        Mul(scaled, scaled, channel[col], cols);
                    }
                    PipeBarrier<PIPE_V>();
                    Muls(scaled, scaled, token.GetValue(scalarToken ? 0 : row), cols);
                    PipeBarrier<PIPE_V>();
                    Cast(result, scaled, RoundMode::CAST_RINT, cols);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopyPad(outGm[row * data.n + col], result,
                                {1, cols * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0});
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
        }
    }
}

}

#endif
