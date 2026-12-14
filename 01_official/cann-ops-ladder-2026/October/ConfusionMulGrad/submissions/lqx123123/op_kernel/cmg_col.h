/*!
 * \file cmg_col.h
 * \brief ConfusionMulGrad COL bucket kernels (axis=[0], FP32 & FP16)
 */

#ifndef CMG_COL_H
#define CMG_COL_H

#include "confusion_mul_grad_common.h"

namespace NsConfusionMulGrad {

constexpr uint32_t FP32_COL_SAFE_PLAIN_ROWS = 512U;

// Contiguous balanced binary-tree row folding in UB (ceil(log2(curRows)) vector Adds, zero odd-row branch)
__aicore__ inline void FastFoldRowsInPlace(LocalTensor<float>& ubRows, uint32_t curRows,
                                           uint32_t rowPitch, uint32_t cols)
{
    uint32_t remR = curRows;
    while (remR > 1U) {
        const uint32_t halfR = remR >> 1U;
        const uint32_t rightOff = (remR - halfR) * rowPitch;
        const uint32_t cnt = (halfR == 1U) ? cols : (halfR * rowPitch);
        Add(ubRows, ubRows, ubRows[rightOff], cnt);
        PipeBarrier<PIPE_V>();
        remR -= halfR;
    }
}

__aicore__ inline void FastFoldRowsAdd(LocalTensor<float>& ubAcc, LocalTensor<float>& ubRows,
                                       uint32_t curRows, uint32_t rowPitch, uint32_t cols, bool initAcc)
{
    FastFoldRowsInPlace(ubRows, curRows, rowPitch, cols);
    if (initAcc) {
        Adds(ubAcc, ubRows, 0.0f, cols);
    } else {
        Add(ubAcc, ubAcc, ubRows, cols);
    }
    PipeBarrier<PIPE_V>();
}

// 5-slot 0%-RR-BG Knuth TwoSum (<float, false>, 7 barriers; hi/lo/V=EVEN, x/T=ODD)
__aicore__ inline void FastVecTwoSum5Slot(LocalTensor<float>& hi, LocalTensor<float>& lo,
                                          LocalTensor<float>& x, LocalTensor<float>& scrT,
                                          LocalTensor<float>& scrV, uint8_t rowReps)
{
    BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
    UnaryRepeatParams urp8{1U, 1U, 8U, 8U};
    Add<float, false>(scrT, hi,   x,    64ULL, rowReps, rp8);
    PipeBarrier<PIPE_V>();
    Sub<float, false>(scrV, scrT, hi,   64ULL, rowReps, rp8);
    PipeBarrier<PIPE_V>();
    Sub<float, false>(x,    x,    scrV, 64ULL, rowReps, rp8);
    PipeBarrier<PIPE_V>();
    Sub<float, false>(scrV, scrT, scrV, 64ULL, rowReps, rp8);
    PipeBarrier<PIPE_V>();
    Sub<float, false>(hi,   hi,   scrV, 64ULL, rowReps, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(scrV, hi,   x,    64ULL, rowReps, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(lo,   lo,   scrV, 64ULL, rowReps, rp8);
    Adds<float, false>(hi,  scrT, 0.0f, 64ULL, rowReps, urp8);
    PipeBarrier<PIPE_V>();
}

// 6-slot 0%-RR-BG & 0%-RW-bank conflict zero-copy Knuth TwoSumSwap (<float, false>, 7 ops x rowReps)
__aicore__ inline void FastVecTwoSumSwap0C(LocalTensor<float>& hiOld, LocalTensor<float>& hiNew,
                                           LocalTensor<float>& loOld, LocalTensor<float>& loNew,
                                           LocalTensor<float>& xIn, LocalTensor<float>& tmp,
                                           uint8_t rowReps)
{
    BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
    Add<float, false>(hiNew, hiOld, xIn,   64ULL, rowReps, rp8); // 1: t = hi + x
    PipeBarrier<PIPE_V>();
    Sub<float, false>(tmp,   hiNew, hiOld, 64ULL, rowReps, rp8); // 2: v = t - hi
    PipeBarrier<PIPE_V>();
    Sub<float, false>(loNew, xIn,   tmp,   64ULL, rowReps, rp8); // 3: e1 = x - v
    PipeBarrier<PIPE_V>();
    Sub<float, false>(xIn,   hiNew, tmp,   64ULL, rowReps, rp8); // 4: w = t - v
    PipeBarrier<PIPE_V>();
    Sub<float, false>(tmp,   hiOld, xIn,   64ULL, rowReps, rp8); // 5: e2 = hi - w
    PipeBarrier<PIPE_V>();
    Add<float, false>(xIn,   loNew, tmp,   64ULL, rowReps, rp8); // 6: err = e1 + e2
    PipeBarrier<PIPE_V>();
    Add<float, false>(loNew, loOld, xIn,   64ULL, rowReps, rp8); // 7: loN = lo + err
    PipeBarrier<PIPE_V>();
}

// 7-barrier Knuth TwoSum (merges final independent accLo and accHi updates into one wave; requires distinct tensors)
__aicore__ inline void FastVecTwoSumAdd(LocalTensor<float>& accHi, LocalTensor<float>& accLo,
                                        LocalTensor<float>& x, LocalTensor<float>& scrT,
                                        LocalTensor<float>& scrV, uint32_t count)
{
    Add(scrT, accHi, x, count);
    PipeBarrier<PIPE_V>();
    Sub(scrV, scrT, accHi, count);
    PipeBarrier<PIPE_V>();
    Sub(x, x, scrV, count);
    PipeBarrier<PIPE_V>();
    Sub(scrV, scrT, scrV, count);
    PipeBarrier<PIPE_V>();
    Sub(accHi, accHi, scrV, count);
    PipeBarrier<PIPE_V>();
    Add(scrV, accHi, x, count);
    PipeBarrier<PIPE_V>();
    Add(accLo, accLo, scrV, count);
    Adds(accHi, scrT, 0.0f, count);
    PipeBarrier<PIPE_V>();
}

// Contiguous balanced binary-tree 48-bit Knuth TwoSum row reduction in UB
__aicore__ inline void TreeTwoSumRowsInPlace(LocalTensor<float>& ubHi, LocalTensor<float>& ubLo,
                                             LocalTensor<float>& scrT, LocalTensor<float>& scrV,
                                             uint32_t curRows, uint32_t rowPitch, uint32_t cols)
{
    uint32_t remR = curRows;
    while (remR > 1U) {
        const uint32_t halfR = remR >> 1U;
        const uint32_t rightOff = (remR - halfR) * rowPitch;
        const uint32_t span = (halfR == 1U) ? cols : (halfR * rowPitch);
        LocalTensor<float> hiR = ubHi[rightOff];
        LocalTensor<float> loR = ubLo[rightOff];
        FastVecTwoSumAdd(ubHi, ubLo, hiR, scrT, scrV, span);
        Add(ubLo, ubLo, loR, span);
        PipeBarrier<PIPE_V>();
        remR -= halfR;
    }
    Add(ubHi, ubHi, ubLo, cols);
    PipeBarrier<PIPE_V>();
}

// Decoupled MTE3/MTE2 row-split loader when ubA is reused for out0 (large-N fallback)
template <typename T>
__aicore__ inline void IssueColMainLoad3Decoupled(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                                  const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1,
                                                  const GlobalTensor<T>& gm2,
                                                  uint64_t elemOff, uint32_t curRows, uint32_t N,
                                                  bool row32Aligned, bool waitMte3ForA, uint32_t slot)
{
    if (row32Aligned) {
        const uint32_t cnt = curRows * N;
        DataCopy(ubB, gm1[elemOff], cnt);
        DataCopy(ubC, gm2[elemOff], cnt);
        if (waitMte3ForA) {
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        }
        DataCopy(ubA, gm0[elemOff], cnt);
    } else {
        Load2D<T>(ubB, gm1[elemOff], curRows, N, 0U, 0U, 0U, false);
        Load2D<T>(ubC, gm2[elemOff], curRows, N, 0U, 0U, 0U, false);
        if (waitMte3ForA) {
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        }
        Load2D<T>(ubA, gm0[elemOff], curRows, N, 0U, 0U, 0U, false);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

// Decoupled 3-ring ubAO[3] + 2-ring ubB[2]/ubC[2] loader: issues B/C first, waits MTE3_MTE2(aoRingIdx), then loads AO
template <typename T>
__aicore__ inline void IssueColMainLoad3Ring(LocalTensor<T>& ubAO, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                             const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1,
                                             const GlobalTensor<T>& gm2,
                                             uint64_t elemOff, uint32_t curRows, uint32_t N,
                                             bool row32Aligned, bool waitMte3ForAO,
                                             uint32_t aoRingIdx, uint32_t bcSlot)
{
    if (row32Aligned) {
        const uint32_t cnt = curRows * N;
        DataCopy(ubB, gm1[elemOff], cnt);
        DataCopy(ubC, gm2[elemOff], cnt);
        if (waitMte3ForAO) {
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(aoRingIdx));
        }
        DataCopy(ubAO, gm0[elemOff], cnt);
    } else {
        Load2D<T>(ubB, gm1[elemOff], curRows, N, 0U, 0U, 0U, false);
        Load2D<T>(ubC, gm2[elemOff], curRows, N, 0U, 0U, 0U, false);
        if (waitMte3ForAO) {
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(aoRingIdx));
        }
        Load2D<T>(ubAO, gm0[elemOff], curRows, N, 0U, 0U, 0U, false);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(bcSlot));
}

template <typename T>
__aicore__ inline void CopyGmToUbColTile(LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                         uint32_t curRows, uint32_t curCols, uint32_t gapBytes,
                                         bool aligned2D)
{
    if (aligned2D) {
        if (gapBytes == 0U) {
            DataCopy(dst, src, curRows * curCols);
        } else {
            DataCopyParams cp{
                static_cast<uint16_t>(curRows),
                static_cast<uint16_t>((curCols * static_cast<uint32_t>(sizeof(T))) >> 5U),
                static_cast<uint16_t>(gapBytes >> 5U),
                0U};
            DataCopy(dst, src, cp);
        }
    } else {
        Load2D<T>(dst, src, curRows, curCols, gapBytes, 0U, 0U, false);
    }
}

template <typename T>
__aicore__ inline void CopyUbToGmColTile(const GlobalTensor<T>& dst, LocalTensor<T>& src,
                                         uint32_t curRows, uint32_t curCols, uint32_t gapBytes,
                                         bool aligned2D)
{
    if (aligned2D) {
        if (gapBytes == 0U) {
            DataCopy(dst, src, curRows * curCols);
        } else {
            DataCopyParams cp{
                static_cast<uint16_t>(curRows),
                static_cast<uint16_t>((curCols * static_cast<uint32_t>(sizeof(T))) >> 5U),
                0U,
                static_cast<uint16_t>(gapBytes >> 5U)};
            DataCopy(dst, src, cp);
        }
    } else {
        Store2D<T>(dst, src, curRows, curCols, 0U, gapBytes);
    }
}

template <typename T>
__aicore__ inline void IssueColSplitLoad3(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                          const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1,
                                          const GlobalTensor<T>& gm2,
                                          uint64_t elemOff, uint32_t curRows, uint32_t curCols,
                                          uint32_t gapBytes, bool aligned2D, uint32_t slot)
{
    CopyGmToUbColTile<T>(ubA, gm0[elemOff], curRows, curCols, gapBytes, aligned2D);
    CopyGmToUbColTile<T>(ubB, gm1[elemOff], curRows, curCols, gapBytes, aligned2D);
    CopyGmToUbColTile<T>(ubC, gm2[elemOff], curRows, curCols, gapBytes, aligned2D);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

template <typename T>
__aicore__ inline void IssueColSplitLoad3Decoupled(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                                   const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1,
                                                   const GlobalTensor<T>& gm2,
                                                   uint64_t elemOff, uint32_t curRows, uint32_t curCols,
                                                   uint32_t gapBytes, bool aligned2D, bool waitMte3ForA, uint32_t slot)
{
    CopyGmToUbColTile<T>(ubB, gm1[elemOff], curRows, curCols, gapBytes, aligned2D);
    CopyGmToUbColTile<T>(ubC, gm2[elemOff], curRows, curCols, gapBytes, aligned2D);
    if (waitMte3ForA) {
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
    }
    CopyGmToUbColTile<T>(ubA, gm0[elemOff], curRows, curCols, gapBytes, aligned2D);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

// Cold multi-tile / TwoSum fallback for CMG_TPL_COL_SMALL<float> (isolated for L1I)
static __aicore__ __attribute__((noinline)) void RunColSmall1CF32Fallback(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr, GM_ADDR out0Addr, GM_ADDR out1Addr,
    GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ConfusionMulGradTilingData, td, tiling);
    const uint32_t M = td.mDim;
    const uint32_t N = td.nDim;
    const uint32_t flags = UnpackFlags(td.meta);
    const uint32_t colTile = td.param0;
    const uint32_t rowsPerTile = td.param2;
    const bool row32Aligned = ((flags & 1U) != 0U);
    constexpr uint32_t ALIGN_E = 8U;

    GlobalTensor<float> gm0, gm1, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));

    const uint32_t c0Cols = (colTile < N) ? colTile : N;
    const uint32_t r0Rows = (rowsPerTile < M) ? rowsPerTile : M;
    const uint32_t gap0 = (N - c0Cols) * 4U;
    const bool full1D0 = (c0Cols == N && row32Aligned);

    constexpr uint32_t S_STRIDE = 33024U;
    LocalTensor<float> ubA(TPosition::VECCALC, 0U * S_STRIDE, 8256);
    LocalTensor<float> ubB(TPosition::VECCALC, 1U * S_STRIDE, 8256);
    LocalTensor<float> ubC(TPosition::VECCALC, 2U * S_STRIDE, 8256);
    LocalTensor<float> ubOut(TPosition::VECCALC, 3U * S_STRIDE + 512U, 8256);
    LocalTensor<float> ubAcc(TPosition::VECCALC, 4U * S_STRIDE + 512U, 4160);
    LocalTensor<float> ubAccLo(TPosition::VECCALC, 4U * S_STRIDE + 512U + UB_TILE4K_F32_BYTES, 4160);

    if (full1D0) {
        DataCopy(ubA, gm0, r0Rows * N);
        DataCopy(ubB, gm1, r0Rows * N);
        DataCopy(ubC, gm2, r0Rows * N);
    } else {
        Load2D<float>(ubA, gm0, r0Rows, c0Cols, gap0, 0U, 0U, false);
        Load2D<float>(ubB, gm1, r0Rows, c0Cols, gap0, 0U, 0U, false);
        Load2D<float>(ubC, gm2, r0Rows, c0Cols, gap0, 0U, 0U, false);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    UltraFastInitVecState();

    bool launchedFirst = true;
    for (uint32_t c = 0U; c < N; c += colTile) {
        const uint32_t curCols = (c + colTile <= N) ? colTile : (N - c);
        const uint32_t curPitch = CeilAlignU32(curCols, ALIGN_E);
        const uint32_t srcGapBytes = (N - curCols) * 4U;
        const bool full1D = (c == 0U && curCols == N && row32Aligned);
        if (M > FP32_COL_SAFE_PLAIN_ROWS) {
            Duplicate<float>(ubAcc, 0.0f, curPitch);
            Duplicate<float>(ubAccLo, 0.0f, curPitch);
            PipeBarrier<PIPE_V>();
        }

        for (uint32_t r = 0U; r < M; r += rowsPerTile) {
            const uint32_t curRows = (r + rowsPerTile <= M) ? rowsPerTile : (M - r);
            const uint64_t off = static_cast<uint64_t>(r) * static_cast<uint64_t>(N) + static_cast<uint64_t>(c);
            if (!launchedFirst) {
                if (full1D) {
                    DataCopy(ubA, gm0[off], curRows * N);
                    DataCopy(ubB, gm1[off], curRows * N);
                    DataCopy(ubC, gm2[off], curRows * N);
                } else {
                    Load2D<float>(ubA, gm0[off], curRows, curCols, srcGapBytes, 0U, 0U, false);
                    Load2D<float>(ubB, gm1[off], curRows, curCols, srcGapBytes, 0U, 0U, false);
                    Load2D<float>(ubC, gm2[off], curRows, curCols, srcGapBytes, 0U, 0U, false);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            launchedFirst = false;
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            const uint32_t vecCnt = curRows * curPitch;
            Mul(ubOut, ubA, ubB, vecCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (full1D) {
                DataCopy(gmOut0[off], ubOut, curRows * N);
            } else {
                Store2D<float>(gmOut0[off], ubOut, curRows, curCols, 0U, srcGapBytes);
            }

            Mul(ubC, ubB, ubC, vecCnt);
            PipeBarrier<PIPE_V>();
            if (M <= FP32_COL_SAFE_PLAIN_ROWS) {
                FastFoldRowsAdd(ubAcc, ubC, curRows, curPitch, curCols, r == 0U);
            } else {
                LocalTensor<float> scrT = ubA[0];
                LocalTensor<float> scrV = ubA[2240];
                TwoSumRowsAccum(ubAcc, ubAccLo, ubC, curRows, curPitch, curCols, scrT, scrV, 2240U);
            }

            if (r + rowsPerTile < M || c + colTile < N) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        if (M > FP32_COL_SAFE_PLAIN_ROWS) {
            Add(ubAcc, ubAcc, ubAccLo, curCols);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        Store1D<float>(gmOut1[c], ubAcc, curCols, ((c & 7U) == 0U));
        if (c + colTile < N) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// =============================================================================
// 1. CMG_TPL_COL_SMALL (AIV_ONLY, BlockDim=8 early-exit, <1 KiB hot micro-kernel)
// =============================================================================
template <typename T>
__aicore__ inline void RunColSmall1C(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
                                     GM_ADDR out0Addr, GM_ADDR out1Addr,
                                     GM_ADDR tiling)
{
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    constexpr uint32_t ALIGN_E = AlignElems32B<T>();

    if constexpr (sizeof(T) == 4U) {
        GET_TILING_DATA_PTR_WITH_STRUCT(ConfusionMulGradTilingData, tdPtr, tiling);
        const uint32_t meta = tdPtr->meta;
        if ((meta & (32U << 8U)) != 0U) {
            const uint32_t vecCnt = tdPtr->param1;
            if (blk != 0U) {
                // Compact single-DataCopy idle-AIC L2 warmup (in0 on AIC1=2, in2 on AIC2=4, out0+out1 on AIC3=6);
                // input1 is strictly loaded ONCE by blk==0 only (problem.md §4.3 compliant).
                if (vecCnt >= 1024U && (blk == 2U || blk == 4U || blk == 6U)) {
                    if (blk == 6U) {
                        GlobalTensor<uint64_t> gmOut1Pre;
                        gmOut1Pre.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(out1Addr));
                        DataCachePreload(gmOut1Pre, static_cast<int64_t>(0));
                    }
                    GlobalTensor<float> gmPre;
                    gmPre.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                        (blk == 2U) ? in0Addr : ((blk == 4U) ? in2Addr : out0Addr)));
                    LocalTensor<float> ubPre(TPosition::VECCALC, 0U, 8256);
                    DataCopy(ubPre, gmPre, vecCnt);
                }
                return;
            }
            GlobalTensor<float> gm0, gm1, gm2, gmOut0, gmOut1;
            gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
            gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
            gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
            gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
            gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));

            // 48-bank conflict-free 8256-float slots + ultra-lean hot entry (0% RW bank conflict!)
            LocalTensor<float> ubA(TPosition::VECCALC, 0U, 8256);         //   0 mod 512, bank  0..7
            LocalTensor<float> ubB(TPosition::VECCALC, 33024U, 8256);     // 256 mod 512, bank 24..31
            LocalTensor<float> ubC(TPosition::VECCALC, 66560U, 8256);     //   0 mod 512, bank 16..23
            LocalTensor<float> ubOut(TPosition::VECCALC, 99584U, 8256);   // 256 mod 512, bank 40..47

            // Load gm1 (input1) FIRST while AIC1/AIC2 pull gm0/gm2 from cold HBM into shared L2 in parallel!
            DataCopy(ubB, gm1, vecCnt);
            DataCopy(ubA, gm0, vecCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(ubC, gm2, vecCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            UltraFastInitVecState();

            const uint32_t M = tdPtr->mDim;
            const uint32_t N = tdPtr->nDim;
            BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            const uint8_t fullReps = static_cast<uint8_t>(vecCnt >> 6U);
            const uint32_t rowReps = N >> 6U;

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul<float, false>(ubOut, ubA, ubB, 64ULL, fullReps, rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmOut0, ubOut, vecCnt);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Mul<float, false>(ubA, ubB, ubC, 64ULL, fullReps, rp8);
            uint32_t remR = M;
            while (remR > 1U) {
                PipeBarrier<PIPE_V>();
                const uint32_t halfR = remR >> 1U;
                const uint32_t rightOff = (remR - halfR) * N;
                Add<float, false>(ubA, ubA, ubA[rightOff], 64ULL, static_cast<uint8_t>(halfR * rowReps), rp8);
                remR -= halfR;
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(gmOut1, ubA, N);
            return;
        }
        if (blk != 0U) {
            return;
        }
        RunColSmall1CF32Fallback(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, tiling);
    } else {
        if (blk != 0U) {
            return;
        }
        GET_TILING_DATA_WITH_STRUCT(ConfusionMulGradTilingData, td, tiling);
        const uint32_t M = td.mDim;
        const uint32_t N = td.nDim;
        const uint32_t flags = UnpackFlags(td.meta);
        const uint32_t colTile = td.param0;
        const uint32_t rowsPerTile = td.param2;
        const bool row32Aligned = ((flags & 1U) != 0U);
        GlobalTensor<T> gm0, gm1, gm2, gmOut0, gmOut1;
        gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in0Addr));
        gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
        gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
        gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
        gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out1Addr));

        const uint32_t c0Cols = (colTile < N) ? colTile : N;
        const uint32_t r0Rows = (rowsPerTile < M) ? rowsPerTile : M;
        const uint32_t gap0 = (N - c0Cols) * static_cast<uint32_t>(sizeof(T));
        const bool full1D0 = (c0Cols == N && row32Aligned);
        // Bank-disjoint 10368-half slots + 10368-float MulAddDst accumulator <= 125,952 B
        constexpr uint32_t H_STRIDE = 20736U; // 40*512 + 256 (10368 half)
        LocalTensor<half> ubAH(TPosition::VECCALC, 0U * H_STRIDE, 10368);
        LocalTensor<half> ubBH(TPosition::VECCALC, 1U * H_STRIDE, 10368);
        LocalTensor<half> ubCH(TPosition::VECCALC, 2U * H_STRIDE, 10368);
        LocalTensor<half> ubOutH(TPosition::VECCALC, 3U * H_STRIDE + 512U, 10368);
        LocalTensor<float> ubAccF(TPosition::VECCALC, 4U * H_STRIDE + 1536U, 10368);

        if (r0Rows == M && c0Cols == N) {
            const uint32_t curPitch = CeilAlignU32(N, ALIGN_E);
            const uint32_t vecCnt = M * curPitch;
            if (row32Aligned) {
                DataCopy(ubAH, gm0, vecCnt);
                DataCopy(ubBH, gm1, vecCnt);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(ubCH, gm2, vecCnt);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                Load2D<half>(ubAH, gm0, M, N, 0U, 0U, 0U, false);
                Load2D<half>(ubBH, gm1, M, N, 0U, 0U, 0U, false);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Load2D<half>(ubCH, gm2, M, N, 0U, 0U, 0U, false);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            UltraFastInitVecState();
            Duplicate<float>(ubAccF, 0.0f, vecCnt);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(ubOutH, ubAH, ubBH, vecCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (row32Aligned) {
                DataCopy(gmOut0, ubOutH, vecCnt);
            } else {
                Store2D<half>(gmOut0, ubOutH, M, N, 0U, 0U);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            MulAddDst(ubAccF, ubBH, ubCH, static_cast<int32_t>(vecCnt));
            PipeBarrier<PIPE_V>();
            FastFoldRowsInPlace(ubAccF, M, curPitch, N);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            Cast(ubOutH, ubAccF, RoundMode::CAST_NONE, N);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            Store1D<half>(gmOut1, ubOutH, N, row32Aligned);
            PipeBarrier<PIPE_ALL>();
            return;
        }

        if (full1D0) {
            DataCopy(ubAH, gm0, r0Rows * N);
            DataCopy(ubBH, gm1, r0Rows * N);
            DataCopy(ubCH, gm2, r0Rows * N);
        } else {
            Load2D<half>(ubAH, gm0, r0Rows, c0Cols, gap0, 0U, 0U, false);
            Load2D<half>(ubBH, gm1, r0Rows, c0Cols, gap0, 0U, 0U, false);
            Load2D<half>(ubCH, gm2, r0Rows, c0Cols, gap0, 0U, 0U, false);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        UltraFastInitVecState();

        bool launchedFirst = true;
        for (uint32_t c = 0U; c < N; c += colTile) {
            const uint32_t curCols = (c + colTile <= N) ? colTile : (N - c);
            const uint32_t curPitch = CeilAlignU32(curCols, ALIGN_E);
            const uint32_t srcGapBytes = (N - curCols) * static_cast<uint32_t>(sizeof(T));
            const bool full1D = (c == 0U && curCols == N && row32Aligned);
            const uint32_t foldRows = (M < rowsPerTile) ? M : rowsPerTile;
            Duplicate<float>(ubAccF, 0.0f, foldRows * curPitch);
            PipeBarrier<PIPE_V>();

            for (uint32_t r = 0U; r < M; r += rowsPerTile) {
                const uint32_t curRows = (r + rowsPerTile <= M) ? rowsPerTile : (M - r);
                const uint64_t off = static_cast<uint64_t>(r) * static_cast<uint64_t>(N) + static_cast<uint64_t>(c);
                if (!launchedFirst) {
                    if (full1D) {
                        DataCopy(ubAH, gm0[off], curRows * N);
                        DataCopy(ubBH, gm1[off], curRows * N);
                        DataCopy(ubCH, gm2[off], curRows * N);
                    } else {
                        Load2D<half>(ubAH, gm0[off], curRows, curCols, srcGapBytes, 0U, 0U, false);
                        Load2D<half>(ubBH, gm1[off], curRows, curCols, srcGapBytes, 0U, 0U, false);
                        Load2D<half>(ubCH, gm2[off], curRows, curCols, srcGapBytes, 0U, 0U, false);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                launchedFirst = false;
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                const uint32_t vecCnt = curRows * curPitch;
                Mul(ubOutH, ubAH, ubBH, vecCnt);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                if (full1D) {
                    DataCopy(gmOut0[off], ubOutH, curRows * N);
                } else {
                    Store2D<half>(gmOut0[off], ubOutH, curRows, curCols, 0U, srcGapBytes);
                }
                MulAddDst(ubAccF, ubBH, ubCH, static_cast<int32_t>(vecCnt));
                PipeBarrier<PIPE_V>();

                if (r + rowsPerTile < M || c + colTile < N) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
            }
            FastFoldRowsInPlace(ubAccF, foldRows, curPitch, curCols);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            Cast(ubOutH, ubAccF, RoundMode::CAST_NONE, curCols);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            Store1D<half>(gmOut1[c], ubOutH, curCols, ((c & 15U) == 0U));
            if (c + colTile < N) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 2. CMG_TPL_COL_ROWSPLIT (MIX_AIV_1_0, decoupled double-buffered row-partitioned reduction)
// =============================================================================
template <typename T>
__aicore__ inline void RunColRowSplit(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
                                      GM_ADDR out0Addr, GM_ADDR out1Addr, GM_ADDR workspace,
                                      const ConfusionMulGradTilingData& td)
{
    const uint32_t usedCores = UnpackUsedCores(td.meta);
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    if (blk >= usedCores) {
        return;
    }

    const uint32_t M = td.mDim;
    const uint32_t N = td.nDim;
    const uint32_t flags = UnpackFlags(td.meta);
    const uint32_t baseUnits = td.param0;
    const uint32_t extraUnits = td.param1;
    const uint32_t nPad8F32 = td.param2;
    const uint32_t rowsPerTile = UnpackParam3(td.meta);
    const bool row32Aligned = ((flags & 1U) != 0U);
    const bool evenRowSplit = ((flags & 2U) != 0U);
    const bool super1DRowSplit = ((flags & 4U) != 0U);
    const bool twoSumSlot = ((flags & 32U) != 0U);
    constexpr uint32_t ALIGN_E = AlignElems32B<T>();
    const uint32_t rowPitch = CeilAlignU32(N, ALIGN_E);

    uint32_t rowUnitMult = evenRowSplit ? 2U : 1U;
    if constexpr (sizeof(T) == 2U) {
        if (super1DRowSplit) {
            const uint32_t lowBit = N & (~N + 1U);
            rowUnitMult = (lowBit == 1U) ? 16U : ((lowBit == 2U) ? 8U : ((lowBit == 4U) ? 4U : 2U));
        }
    }
    const uint32_t uStart = blk * baseUnits + ((blk < extraUnits) ? blk : extraUnits);
    const uint32_t myUnits = baseUnits + ((blk < extraUnits) ? 1U : 0U);
    const uint32_t rowStart = uStart * rowUnitMult;
    const uint32_t rawEnd = (uStart + myUnits) * rowUnitMult;
    const uint32_t myRows = (rowStart < M) ? (((rawEnd < M) ? rawEnd : M) - rowStart) : 0U;

    GlobalTensor<T> gm0, gm1, gm1Nc, gm2, gm2Nc, gmOut0, gmOut0Nc, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gm2Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut0Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out1Addr));

    GlobalTensor<float> gmWs;
    gmWs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

    const uint32_t numTiles = super1DRowSplit ? 0U : ((myRows <= rowsPerTile)
        ? ((myRows > 0U) ? 1U : 0U)
        : ((myRows + rowsPerTile - 1U) / rowsPerTile));
    const uint64_t inBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(sizeof(T));
    const uint64_t tileBytes = static_cast<uint64_t>(rowsPerTile) * static_cast<uint64_t>(N) * static_cast<uint64_t>(sizeof(T));
    constexpr uint64_t COL_L2_WARM_CAP_BYTES = 80ULL * 1024ULL * 1024ULL;
    constexpr uint64_t COL_L2_READ_BYPASS_MIN_BYTES = 32ULL * 1024ULL * 1024ULL;
    uint32_t pinTiles1 = numTiles;
    if (!super1DRowSplit && (4ULL * inBytes > COL_L2_WARM_CAP_BYTES)) {
        pinTiles1 = ConfigureCmgL2Cache<T>(gm0, gm1, gm1Nc, gm2, gmOut0, inBytes, usedCores, tileBytes, numTiles, row32Aligned);
    } else if (!super1DRowSplit && row32Aligned && (tileBytes >= 16ULL * 1024ULL) &&
               (4ULL * inBytes > COL_L2_READ_BYPASS_MIN_BYTES)) {
        // Keep read-once 32B-aligned >=16KiB input streams out of 96 MiB L2 so gmOut0 + gmWs stay L2-resident
        gm0.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm1.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm1Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm2.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm2Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    }

    if constexpr (sizeof(T) == 4U) {
        constexpr uint32_t SLOT_STRIDE = UB_BIG24_F32_BYTES;       // 24,832 B (6208 floats, +16 banks, +256B phase)
        constexpr uint32_t PAIR_STRIDE = 3U * UB_BIG24_F32_BYTES;  // 74,496 B

        const bool singleTileDirectWs = (!twoSumSlot) && (numTiles == 1U) && row32Aligned;
        if (singleTileDirectWs) {
            constexpr uint32_t BIG_SINGLE_STRIDE = 57600U;
            LocalTensor<float> ubA0(TPosition::VECCALC, 0U * BIG_SINGLE_STRIDE, 14400);
            LocalTensor<float> ubB0(TPosition::VECCALC, 1U * BIG_SINGLE_STRIDE, 14400);
            LocalTensor<float> ubC0(TPosition::VECCALC, 2U * BIG_SINGLE_STRIDE, 14400);

            const uint32_t cnt0 = myRows * N;
            const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
            const GlobalTensor<float>& gm1Sel = (0U < pinTiles1) ? gm1 : gm1Nc;
            DataCopy(ubA0, gm0[r0Off], cnt0);
            DataCopy(ubB0, gm1Sel[r0Off], cnt0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(ubC0, gm2[r0Off], cnt0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            UltraFastInitVecState();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(ubA0, ubA0, ubB0, cnt0);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmOut0[r0Off], ubA0, cnt0);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Mul(ubC0, ubB0, ubC0, cnt0);
            PipeBarrier<PIPE_V>();
            FastFoldRowsInPlace(ubC0, myRows, N, N);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(gmWs[blk * nPad8F32], ubC0, N);
        } else if (row32Aligned && twoSumSlot && (M <= 8192U) && (rowPitch <= 1032U) && (rowsPerTile == 8U)) {
            // 8-row 33,024 B (32.25 KiB) Law-3 5-Slot Decoupled Pipeline:
            //   ubAO[2] + ubB[2] + ubC[1] = 165,120 B (0 B pad, auto-alternating E/O banks -> 0% RR conflict)
            //   + 5 TwoSum slots (1088f = 4,352 B each, 165,376..187,136 B < 187,424 B TMP_UB_OFFSET guard!)
            constexpr uint32_t F32_5S_CAP    = 8256U;
            constexpr uint32_t F32_5S_STRIDE = 33024U; // 64*512 + 256 B (21*1536 + 768 B, auto-alternates E/O!)
            constexpr uint32_t ACC5_ELEM_CAP = 1088U;
            constexpr uint32_t ACC5_STRIDE   = 4352U;  // 8*512 + 256 B
            constexpr uint32_t ACC5_BASE     = 165376U;

            LocalTensor<float> ubAO0  (TPosition::VECCALC, 0U * F32_5S_STRIDE, F32_5S_CAP); // bk  0.. 7 (E)
            LocalTensor<float> ubB0   (TPosition::VECCALC, 1U * F32_5S_STRIDE, F32_5S_CAP); // bk 24..31 (O)
            LocalTensor<float> ubAO1  (TPosition::VECCALC, 2U * F32_5S_STRIDE, F32_5S_CAP); // bk  0.. 7 (E)
            LocalTensor<float> ubB1   (TPosition::VECCALC, 3U * F32_5S_STRIDE, F32_5S_CAP); // bk 24..31 (O)
            LocalTensor<float> ubC    (TPosition::VECCALC, 4U * F32_5S_STRIDE, F32_5S_CAP); // bk  0.. 7 (E)
            LocalTensor<float> ubAccHi(TPosition::VECCALC, ACC5_BASE + 0U * ACC5_STRIDE, ACC5_ELEM_CAP); // bk 32..39 (E)
            LocalTensor<float> ubXIn  (TPosition::VECCALC, ACC5_BASE + 1U * ACC5_STRIDE, ACC5_ELEM_CAP); // bk 24..31 (O)
            LocalTensor<float> ubAccLo(TPosition::VECCALC, ACC5_BASE + 2U * ACC5_STRIDE, ACC5_ELEM_CAP); // bk 16..23 (E)
            LocalTensor<float> ubScrT (TPosition::VECCALC, ACC5_BASE + 3U * ACC5_STRIDE, ACC5_ELEM_CAP); // bk  8..15 (O)
            LocalTensor<float> ubScrV (TPosition::VECCALC, ACC5_BASE + 4U * ACC5_STRIDE, ACC5_ELEM_CAP); // bk  0.. 7 (E)

            const uint32_t fullTiles = myRows >> 3U;
            const uint32_t remRows = myRows & 7U;
            const uint32_t cnt8 = N << 3U;
            const uint8_t reps8 = static_cast<uint8_t>((cnt8 + 63U) >> 6U);
            const uint8_t rowReps = static_cast<uint8_t>((rowPitch + 63U) >> 6U);
            const uint32_t rowAln64 = static_cast<uint32_t>(rowReps) << 6U;
            const uint32_t quadElems = rowPitch << 2U;
            const uint8_t quadReps = static_cast<uint8_t>((quadElems + 63U) >> 6U);
            const uint8_t pairReps = static_cast<uint8_t>(((rowPitch << 1U) + 63U) >> 6U);
            const uint64_t rStartOff = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
            BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            UnaryRepeatParams urp8{1U, 1U, 8U, 8U};

            if (numTiles > 0U) {
                const uint32_t c0 = (fullTiles > 0U) ? cnt8 : (remRows * N);
                DataCopy(ubB0, (0U < pinTiles1) ? gm1[rStartOff] : gm1Nc[rStartOff], c0);
                DataCopy(ubAO0, gm0[rStartOff], c0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(ubC, gm2[rStartOff], c0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (numTiles > 1U) {
                const uint32_t c1 = (fullTiles > 1U) ? cnt8 : (remRows * N);
                const uint64_t off1 = rStartOff + static_cast<uint64_t>(cnt8);
                DataCopy(ubB1, (1U < pinTiles1) ? gm1[off1] : gm1Nc[off1], c1);
                DataCopy(ubAO1, gm0[off1], c1);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            // Zero 64-float (256 B) guard pad [165,120..165,376) once in MTE2 shadow so quadReps needs 0 tail masking!
            LocalTensor<float> ubCGuard(TPosition::VECCALC, 5U * F32_5S_STRIDE, 64);
            UltraFastInitVecState();
            Duplicate<float>(ubCGuard, 0.0f, 64);
            Duplicate<float>(ubAccHi, 0.0f, rowAln64);
            Duplicate<float>(ubAccLo, 0.0f, rowAln64);
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            uint64_t curOff = rStartOff;
            #pragma clang loop unroll(disable)
            for (uint32_t t = 0U; t < fullTiles; ++t) {
                const uint32_t s = t & 1U;
                LocalTensor<float>& curAO = (s == 0U) ? ubAO0 : ubAO1;
                LocalTensor<float>& curB  = (s == 0U) ? ubB0  : ubB1;
                const uint32_t nt1 = t + 1U;
                const uint32_t nt2 = t + 2U;
                const bool hasNext1 = (nt1 < numTiles);
                const bool hasNext2 = (nt2 < numTiles);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                Mul<float, false>(curAO, curAO, curB, 64ULL, reps8, rp8);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                DataCopy(gmOut0[curOff], curAO, cnt8);
                if (hasNext2) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                }

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                Mul<float, false>(ubC, curB, ubC, 64ULL, reps8, rp8);
                PipeBarrier<PIPE_V>();

                Add<float, false>(curB, ubC, ubC[quadElems], 64ULL, quadReps, rp8);
                PipeBarrier<PIPE_V>();
                Add<float, false>(ubC, curB, curB[rowPitch << 1U], 64ULL, pairReps, rp8);
                PipeBarrier<PIPE_V>();
                Add<float, false>(ubXIn, ubC, ubC[rowPitch], 64ULL, rowReps, rp8);

                // Law 3 MTE2 FIFO Ordering: strictly issue ubC[t+1] BEFORE curB/curAO[t+2]!
                if (hasNext1) {
                    const uint32_t cnt1 = (nt1 < fullTiles) ? cnt8 : (remRows * N);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    DataCopy(ubC, gm2[curOff + static_cast<uint64_t>(cnt8)], cnt1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                if (hasNext2) {
                    const uint32_t cnt2 = (nt2 < fullTiles) ? cnt8 : (remRows * N);
                    const uint64_t pfOff2 = curOff + (static_cast<uint64_t>(cnt8) << 1U);
                    DataCopy(curB, (nt2 < pinTiles1) ? gm1[pfOff2] : gm1Nc[pfOff2], cnt2);
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                    DataCopy(curAO, gm0[pfOff2], cnt2);
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                }
                PipeBarrier<PIPE_V>();
                FastVecTwoSum5Slot(ubAccHi, ubAccLo, ubXIn, ubScrT, ubScrV, rowReps);
                curOff += static_cast<uint64_t>(cnt8);
            }

            if (remRows > 0U) {
                const uint32_t s = fullTiles & 1U;
                LocalTensor<float>& curAO = (s == 0U) ? ubAO0 : ubAO1;
                LocalTensor<float>& curB  = (s == 0U) ? ubB0  : ubB1;
                const uint32_t remCnt = remRows * N;
                const uint8_t remReps = static_cast<uint8_t>((remCnt + 63U) >> 6U);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                Mul<float, false>(curAO, curAO, curB, 64ULL, remReps, rp8);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                DataCopy(gmOut0[curOff], curAO, remCnt);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                Mul<float, false>(ubC, curB, ubC, 64ULL, remReps, rp8);
                PipeBarrier<PIPE_V>();
                FastFoldRowsInPlace(ubC, remRows, rowPitch, N);
                SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
                Adds<float, false>(ubXIn, ubC, 0.0f, 64ULL, rowReps, urp8);
                PipeBarrier<PIPE_V>();
                FastVecTwoSum5Slot(ubAccHi, ubAccLo, ubXIn, ubScrT, ubScrV, rowReps);
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            const uint32_t wsWriteCols = CeilAlignU32(N, 8U);
            const uint32_t wsOff = blk * (2U * nPad8F32);
            DataCopy(gmWs[wsOff], ubAccHi, wsWriteCols);
            DataCopy(gmWs[wsOff + nPad8F32], ubAccLo, wsWriteCols);
        } else if (rowPitch <= 1056U) {
            constexpr uint32_t ACC1_ELEM_CAP  = 1088U;
            constexpr uint32_t ACC1_STRIDE    = 4352U;  // 8*512 + 256 B (cycles through all 6 disjoint 8-bank segments!)
            constexpr uint32_t ACC1_BASE      = 150016U; // bk 32..39 (E), 6 slots end at 176,128 B < 187,424 B

            LocalTensor<float> ubS0(TPosition::VECCALC, ACC1_BASE + 0U * ACC1_STRIDE, ACC1_ELEM_CAP); // HiA (bk 32..39, E)
            LocalTensor<float> ubS1(TPosition::VECCALC, ACC1_BASE + 1U * ACC1_STRIDE, ACC1_ELEM_CAP); // HiB (bk 24..31, O)
            LocalTensor<float> ubS2(TPosition::VECCALC, ACC1_BASE + 2U * ACC1_STRIDE, ACC1_ELEM_CAP); // LoA (bk 16..23, E)
            LocalTensor<float> ubS3(TPosition::VECCALC, ACC1_BASE + 3U * ACC1_STRIDE, ACC1_ELEM_CAP); // LoB (bk  8..15, O)
            LocalTensor<float> ubS4(TPosition::VECCALC, ACC1_BASE + 4U * ACC1_STRIDE, ACC1_ELEM_CAP); // T1/X(bk  0.. 7, E)
            LocalTensor<float> ubS5(TPosition::VECCALC, ACC1_BASE + 5U * ACC1_STRIDE, ACC1_ELEM_CAP); // X/T1(bk 40..47, O)

            const uint8_t rowReps = static_cast<uint8_t>((rowPitch + 63U) >> 6U);
            const uint8_t pairReps = static_cast<uint8_t>(((rowPitch << 1U) + 63U) >> 6U);
            const uint32_t rowAln64 = static_cast<uint32_t>(rowReps) << 6U;
            BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            UnaryRepeatParams urp8{1U, 1U, 8U, 8U};

            // 16.5 KiB (4160-float, 128B-aligned 4-row!) 3-STAGE TRIPLE-BUFFERED RING (ubAO[3]+ubB[3]+ubC[3]):
            // Keeps 2 full tiles in flight on MTE2 + 6-slot 0%-RR/RW bank-conflict TwoSumSwap + early V_MTE2 prefetch!
            constexpr uint32_t F32_TB9_CAP    = 4160U;
            constexpr uint32_t F32_TB9_STRIDE = 16640U; // 32*512 + 256 B (auto-alternating E/O across all 9 slots!)
            constexpr uint32_t STAGE_STRIDE   = 3U * F32_TB9_STRIDE; // 49,920 B (3*49920 = 149,760 B)

            const uint32_t initStages = (numTiles < 3U) ? numTiles : 3U;
            #pragma clang loop unroll(disable)
            for (uint32_t pt = 0U; pt < initStages; ++pt) {
                const uint32_t prOff = pt * rowsPerTile;
                const uint32_t pRows = (prOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - prOff);
                const uint64_t pOff = static_cast<uint64_t>(rowStart + prOff) * static_cast<uint64_t>(N);
                const GlobalTensor<float>& gm1Sp = (pt < pinTiles1) ? gm1 : gm1Nc;
                const uint32_t pBase = pt * STAGE_STRIDE;
                LocalTensor<float> pAO(TPosition::VECCALC, pBase + 0U * F32_TB9_STRIDE, F32_TB9_CAP);
                LocalTensor<float> pB(TPosition::VECCALC,  pBase + 1U * F32_TB9_STRIDE, F32_TB9_CAP);
                LocalTensor<float> pC(TPosition::VECCALC,  pBase + 2U * F32_TB9_STRIDE, F32_TB9_CAP);
                if (row32Aligned) {
                    const uint32_t pCnt = pRows * N;
                    DataCopy(pB, gm1Sp[pOff], pCnt);
                    DataCopy(pAO, gm0[pOff], pCnt);
                    DataCopy(pC, gm2[pOff], pCnt);
                } else {
                    Load2D<float>(pB, gm1Sp[pOff], pRows, N, 0U, 0U, 0U, false);
                    Load2D<float>(pAO, gm0[pOff], pRows, N, 0U, 0U, 0U, false);
                    Load2D<float>(pC, gm2[pOff], pRows, N, 0U, 0U, 0U, false);
                }
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(pt));
            }

            const bool useFold4 = (M <= 8192U) && (rowsPerTile <= 4U);
            bool accParity = false;

            UltraFastInitVecState();
            Duplicate<float>(ubS0, 0.0f, rowAln64);
            if (twoSumSlot) {
                Duplicate<float>(ubS2, 0.0f, rowAln64);
            }
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            uint32_t s = 0U;
            uint32_t sBase = 0U;
            #pragma clang loop unroll(disable)
            for (uint32_t t = 0U; t < numTiles; ++t) {
                LocalTensor<float> curAO(TPosition::VECCALC, sBase + 0U * F32_TB9_STRIDE, F32_TB9_CAP);
                LocalTensor<float> curB(TPosition::VECCALC,  sBase + 1U * F32_TB9_STRIDE, F32_TB9_CAP);
                LocalTensor<float> curC(TPosition::VECCALC,  sBase + 2U * F32_TB9_STRIDE, F32_TB9_CAP);
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);
                const uint32_t vecCnt = curRows * rowPitch;
                const uint8_t vecReps = static_cast<uint8_t>((vecCnt + 63U) >> 6U);
                const bool hasNext3 = (t + 3U < numTiles);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                Mul<float, false>(curAO, curAO, curB, 64ULL, vecReps, rp8);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                Mul<float, false>(curC, curB, curC, 64ULL, vecReps, rp8);
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                {
                    const uint64_t off = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                    if (row32Aligned) {
                        DataCopy(gmOut0[off], curAO, curRows * N);
                    } else {
                        Store2D<float>(gmOut0[off], curAO, curRows, N, 0U, 0U);
                    }
                }
                if (hasNext3) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                }

                PipeBarrier<PIPE_V>();
                if (!twoSumSlot) {
                    FastFoldRowsAdd(ubS0, curC, curRows, rowPitch, N, t == 0U);
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    if (hasNext3) {
                        const uint32_t nt3 = t + 3U;
                        const uint32_t nrOff3 = nt3 * rowsPerTile;
                        const uint32_t nRows3 = (nrOff3 + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff3);
                        const uint64_t nextOff3 = static_cast<uint64_t>(rowStart + nrOff3) * static_cast<uint64_t>(N);
                        const GlobalTensor<float>& gm1S3 = (nt3 < pinTiles1) ? gm1 : gm1Nc;
                        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                        if (row32Aligned) {
                            const uint32_t cnt3 = nRows3 * N;
                            DataCopy(curB, gm1S3[nextOff3], cnt3);
                            DataCopy(curC, gm2[nextOff3], cnt3);
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                            DataCopy(curAO, gm0[nextOff3], cnt3);
                        } else {
                            Load2D<float>(curB, gm1S3[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                            Load2D<float>(curC, gm2[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                            Load2D<float>(curAO, gm0[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                        }
                        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                    }
                } else if (useFold4) {
                    LocalTensor<float>& xIn = accParity ? ubS4 : ubS5;
                    if (curRows == 4U) {
                        Add<float, false>(curB, curC, curC[rowPitch << 1U], 64ULL, pairReps, rp8);
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(xIn, curB, curB[rowPitch], 64ULL, rowReps, rp8);
                    } else if (curRows == 3U) {
                        Add<float, false>(curB, curC, curC[rowPitch << 1U], 64ULL, rowReps, rp8);
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(xIn, curB, curC[rowPitch], 64ULL, rowReps, rp8);
                    } else if (curRows == 2U) {
                        Add<float, false>(xIn, curC, curC[rowPitch], 64ULL, rowReps, rp8);
                    } else {
                        Adds<float, false>(xIn, curC, 0.0f, 64ULL, rowReps, urp8);
                    }
                    // Release curB & curC early so next tile's MTE2 overlaps with TwoSumSwap!
                    if (hasNext3) {
                        const uint32_t nt3 = t + 3U;
                        const uint32_t nrOff3 = nt3 * rowsPerTile;
                        const uint32_t nRows3 = (nrOff3 + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff3);
                        const uint64_t nextOff3 = static_cast<uint64_t>(rowStart + nrOff3) * static_cast<uint64_t>(N);
                        const GlobalTensor<float>& gm1S3 = (nt3 < pinTiles1) ? gm1 : gm1Nc;
                        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                        if (row32Aligned) {
                            const uint32_t cnt3 = nRows3 * N;
                            DataCopy(curB, gm1S3[nextOff3], cnt3);
                            DataCopy(curC, gm2[nextOff3], cnt3);
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                            DataCopy(curAO, gm0[nextOff3], cnt3);
                        } else {
                            Load2D<float>(curB, gm1S3[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                            Load2D<float>(curC, gm2[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                            Load2D<float>(curAO, gm0[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                        }
                        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                    }
                    PipeBarrier<PIPE_V>();
                    if (!accParity) {
                        FastVecTwoSumSwap0C(ubS0, ubS1, ubS2, ubS3, ubS5, ubS4, rowReps);
                    } else {
                        FastVecTwoSumSwap0C(ubS1, ubS0, ubS3, ubS2, ubS4, ubS5, rowReps);
                    }
                    accParity = !accParity;
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint32_t r = 0U; r < curRows; ++r) {
                        LocalTensor<float>& xIn = accParity ? ubS4 : ubS5;
                        Adds<float, false>(xIn, curC[r * rowPitch], 0.0f, 64ULL, rowReps, urp8);
                        PipeBarrier<PIPE_V>();
                        if (!accParity) {
                            FastVecTwoSumSwap0C(ubS0, ubS1, ubS2, ubS3, ubS5, ubS4, rowReps);
                        } else {
                            FastVecTwoSumSwap0C(ubS1, ubS0, ubS3, ubS2, ubS4, ubS5, rowReps);
                        }
                        accParity = !accParity;
                    }
                    if (hasNext3) {
                        const uint32_t nt3 = t + 3U;
                        const uint32_t nrOff3 = nt3 * rowsPerTile;
                        const uint32_t nRows3 = (nrOff3 + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff3);
                        const uint64_t nextOff3 = static_cast<uint64_t>(rowStart + nrOff3) * static_cast<uint64_t>(N);
                        const GlobalTensor<float>& gm1S3 = (nt3 < pinTiles1) ? gm1 : gm1Nc;
                        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                        if (row32Aligned) {
                            const uint32_t cnt3 = nRows3 * N;
                            DataCopy(curB, gm1S3[nextOff3], cnt3);
                            DataCopy(curC, gm2[nextOff3], cnt3);
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                            DataCopy(curAO, gm0[nextOff3], cnt3);
                        } else {
                            Load2D<float>(curB, gm1S3[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                            Load2D<float>(curC, gm2[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                            Load2D<float>(curAO, gm0[nextOff3], nRows3, N, 0U, 0U, 0U, false);
                        }
                        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                    }
                }

                ++s;
                sBase += STAGE_STRIDE;
                if (s == 3U) {
                    s = 0U;
                    sBase = 0U;
                }
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            const uint32_t wsWriteCols = CeilAlignU32(N, 8U);
            if (twoSumSlot) {
                const uint32_t wsOff = blk * (2U * nPad8F32);
                LocalTensor<float>& finHi = accParity ? ubS1 : ubS0;
                LocalTensor<float>& finLo = accParity ? ubS3 : ubS2;
                DataCopy(gmWs[wsOff], finHi, wsWriteCols);
                DataCopy(gmWs[wsOff + nPad8F32], finLo, wsWriteCols);
            } else {
                DataCopy(gmWs[blk * nPad8F32], ubS0, wsWriteCols);
            }
        } else {
            // Wide-N fallback (rowPitch in (1056, 4160])
            constexpr uint32_t ACCHI_OFF = 6U * SLOT_STRIDE;
            constexpr uint32_t ACCLO_OFF = ACCHI_OFF + UB_TILE4K_F32_BYTES;
            LocalTensor<float> ubAccHi(TPosition::VECCALC, ACCHI_OFF, 4160);
            LocalTensor<float> ubAccLo(TPosition::VECCALC, ACCLO_OFF, 4160);

            if (myRows > 0U) {
                const uint32_t r0 = (rowsPerTile < myRows) ? rowsPerTile : myRows;
                const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
                LocalTensor<float> ubA0(TPosition::VECCALC, 0U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubB0(TPosition::VECCALC, 1U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubC0(TPosition::VECCALC, 2U * SLOT_STRIDE, 6208);
                IssueColMainLoad3<float>(ubA0, ubB0, ubC0, gm0, (0U < pinTiles1) ? gm1 : gm1Nc, gm2,
                                         r0Off, r0, N, row32Aligned, 0U);
            }

            UltraFastInitVecState();
            Duplicate<float>(ubAccHi, 0.0f, nPad8F32);
            if (twoSumSlot) {
                Duplicate<float>(ubAccLo, 0.0f, nPad8F32);
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t t = 0U; t < numTiles; ++t) {
                const uint32_t s = t & 1U;
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);

                if (t + 1U < numTiles) {
                    const uint32_t ns = s ^ 1U;
                    const uint32_t nrOff = (t + 1U) * rowsPerTile;
                    const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                    if (t + 1U >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(ns));
                    }
                    const uint32_t nBase = ns * PAIR_STRIDE;
                    LocalTensor<float> ubAn(TPosition::VECCALC, nBase + 0U * SLOT_STRIDE, 6208);
                    LocalTensor<float> ubBn(TPosition::VECCALC, nBase + 1U * SLOT_STRIDE, 6208);
                    LocalTensor<float> ubCn(TPosition::VECCALC, nBase + 2U * SLOT_STRIDE, 6208);
                    const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                    IssueColMainLoad3Decoupled<float>(ubAn, ubBn, ubCn, gm0,
                                                      (((t + 1U) < pinTiles1) ? gm1 : gm1Nc), gm2,
                                                      nextOff, nCurRows, N, row32Aligned, (t + 1U >= 2U), ns);
                }

                const uint32_t sBase = s * PAIR_STRIDE;
                LocalTensor<float> ubAs(TPosition::VECCALC, sBase + 0U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubBs(TPosition::VECCALC, sBase + 1U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubCs(TPosition::VECCALC, sBase + 2U * SLOT_STRIDE, 6208);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                const uint32_t vecCnt = curRows * rowPitch;
                Mul(ubAs, ubAs, ubBs, vecCnt);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                {
                    const uint64_t off = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                    if (row32Aligned) {
                        DataCopy(gmOut0[off], ubAs, curRows * N);
                    } else {
                        Store2D<float>(gmOut0[off], ubAs, curRows, N, 0U, 0U);
                    }
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                }

                Mul(ubCs, ubBs, ubCs, vecCnt);
                PipeBarrier<PIPE_V>();
                if (!twoSumSlot) {
                    FastFoldRowsAdd(ubAccHi, ubCs, curRows, rowPitch, N, t == 0U);
                } else {
                    LocalTensor<float> scrT = ubBs[0];
                    LocalTensor<float> scrV = ubBs[3136];
                    TwoSumRowsAccum(ubAccHi, ubAccLo, ubCs, curRows, rowPitch, N, scrT, scrV, 3072U);
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                }
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            if (twoSumSlot) {
                const uint32_t wsOff = blk * (2U * nPad8F32);
                DataCopy(gmWs[wsOff], ubAccHi, nPad8F32);
                DataCopy(gmWs[wsOff + nPad8F32], ubAccLo, nPad8F32);
            } else {
                DataCopy(gmWs[blk * nPad8F32], ubAccHi, nPad8F32);
            }
        }
    } else {
        // FP16 unaligned pure-1D streaming super-block (8-row zero-Gather MulAddDst + 29.0~29.5 KiB 1D DataCopy bursts)
        constexpr uint32_t F16_NARROW_ACC2_CAP = 4160U;
        constexpr uint32_t F16_MID_ACC2_CAP    = 5120U;
        if (super1DRowSplit) {
            const uint32_t gmPeriodRows = rowUnitMult;
            const uint32_t periodShift = (gmPeriodRows == 16U)
                ? 4U : ((gmPeriodRows == 8U) ? 3U : ((gmPeriodRows == 4U) ? 2U : 1U));
            const uint32_t fullSuperBlocks = myRows >> periodShift;
            const uint32_t tailRows = myRows & (gmPeriodRows - 1U);
            const uint32_t gmPeriodElems = gmPeriodRows * N;
            const bool hasSecondHalf = (gmPeriodRows == 16U);
            const uint32_t accRows = hasSecondHalf ? 8U : gmPeriodRows;
            const uint32_t accPeriod = accRows * N;
            const uint32_t subCap = rowsPerTile;
            const uint32_t totalStreamHalfs = fullSuperBlocks * gmPeriodElems;
            const uint64_t elemStart = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
            const uint32_t headUnal256 = static_cast<uint32_t>(elemStart & 255ULL);
            const uint32_t firstStep = (subCap > headUnal256) ? (subCap - headUnal256) : subCap;
            uint32_t total1DTiles = 0U;
            uint32_t cnt0Init = 0U;
            if (totalStreamHalfs > 0U) {
                cnt0Init = (firstStep <= totalStreamHalfs) ? firstStep : totalStreamHalfs;
                const uint32_t remAfter0 = totalStreamHalfs - cnt0Init;
                total1DTiles = 1U + (remAfter0 + subCap - 1U) / subCap;
            }
            uint32_t pinTilesOut0Super = total1DTiles;
            bool bypassGm2Super = false;
            const uint32_t pinTiles1Super = ConfigureCmgL2Cache<half>(
                gm0, gm1, gm1Nc, gm2, gm2Nc, gmOut0, gmOut0Nc,
                inBytes, usedCores, static_cast<uint64_t>(subCap) * 2ULL, total1DTiles,
                pinTilesOut0Super, bypassGm2Super, true, false);

            const uint32_t superAllocFloats = accPeriod + 24U;
            const uint32_t slotBase = CeilAlignU32(superAllocFloats * 4U, 512U);
            const uint32_t slotStride = (subCap == 10496U) ? 21248U : 9984U;

            LocalTensor<float> ubSuperAccF(TPosition::VECCALC, 0U, superAllocFloats);
            LocalTensor<half> ubAO0(TPosition::VECCALC, slotBase + 0U * slotStride, subCap);
            LocalTensor<half> ubB0(TPosition::VECCALC, slotBase + 1U * slotStride, subCap);
            LocalTensor<half> ubC0(TPosition::VECCALC, slotBase + 2U * slotStride, subCap);
            LocalTensor<half> ubAO1(TPosition::VECCALC, slotBase + 3U * slotStride, subCap);
            LocalTensor<half> ubB1(TPosition::VECCALC, slotBase + 4U * slotStride, subCap);
            LocalTensor<half> ubC1(TPosition::VECCALC, slotBase + 5U * slotStride, subCap);

            uint32_t curStreamOff = 0U;
            uint32_t pfStreamOff = 0U;
            if (total1DTiles > 0U) {
                DataCopy(ubB0, gm1[elemStart], cnt0Init);
                DataCopy(ubAO0, gm0[elemStart], cnt0Init);
                DataCopy(ubC0, gm2[elemStart], cnt0Init);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                pfStreamOff = cnt0Init;
                if (total1DTiles > 1U) {
                    const uint32_t rem1 = totalStreamHalfs - pfStreamOff;
                    const uint32_t cnt1 = (rem1 >= subCap) ? subCap : rem1;
                    const uint64_t off1 = elemStart + static_cast<uint64_t>(pfStreamOff);
                    const bool int1 = (total1DTiles > 2U);
                    DataCopy(ubB1, (int1 && (1U >= pinTiles1Super)) ? gm1Nc[off1] : gm1[off1], cnt1);
                    DataCopy(ubAO1, gm0[off1], cnt1);
                    DataCopy(ubC1, (int1 && bypassGm2Super) ? gm2Nc[off1] : gm2[off1], cnt1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    pfStreamOff += cnt1;
                }
            }

            UltraFastInitVecState();
            if (total1DTiles > 0U) {
                const uint32_t zeroTotal = CeilAlignU32(superAllocFloats, 64U);
                #pragma clang loop unroll(disable)
                for (uint32_t zOff = 0U; zOff < zeroTotal; zOff += 8192U) {
                    const uint32_t zStep = (zOff + 8192U <= zeroTotal) ? 8192U : (zeroTotal - zOff);
                    Duplicate<float>(ubSuperAccF[zOff], 0.0f, zStep);
                }
                PipeBarrier<PIPE_V>();
            }

            uint32_t accPos = 0U;
            #pragma clang loop unroll(disable)
            for (uint32_t t = 0U; t < total1DTiles; ++t) {
                const uint32_t s = t & 1U;
                LocalTensor<half>& curAO = (s == 0U) ? ubAO0 : ubAO1;
                LocalTensor<half>& curB = (s == 0U) ? ubB0 : ubB1;
                LocalTensor<half>& curC = (s == 0U) ? ubC0 : ubC1;
                const uint32_t curCap = (t == 0U) ? cnt0Init : subCap;
                const uint32_t remCur = totalStreamHalfs - curStreamOff;
                const uint32_t curCnt = (remCur >= curCap) ? curCap : remCur;
                const uint64_t curGmOff = elemStart + static_cast<uint64_t>(curStreamOff);
                curStreamOff += curCnt;
                const bool hasNext2 = (t + 2U < total1DTiles);
                uint64_t nGmOff2 = 0ULL;
                uint32_t nCnt2 = 0U;
                if (hasNext2) {
                    const uint32_t rem2 = totalStreamHalfs - pfStreamOff;
                    nCnt2 = (rem2 >= subCap) ? subCap : rem2;
                    nGmOff2 = elemStart + static_cast<uint64_t>(pfStreamOff);
                    pfStreamOff += nCnt2;
                }

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                Mul(curAO, curAO, curB, curCnt);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                const bool useOut0NcSuper = (t >= pinTilesOut0Super) && (t > 0U) && (t + 1U < total1DTiles);
                DataCopy(useOut0NcSuper ? gmOut0Nc[curGmOff] : gmOut0[curGmOff], curAO, curCnt);
                if (hasNext2) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                }

                uint32_t uOff = 0U;
                uint32_t rem = curCnt;
                #pragma clang loop unroll(disable)
                while (rem > 0U) {
                    const uint32_t toWrap = CeilAlignU32(accPeriod - accPos, 16U);
                    const uint32_t step = (toWrap < rem) ? toWrap : rem;
                    MulAddDst(ubSuperAccF[accPos], curB[uOff], curC[uOff], static_cast<int32_t>(step));
                    PipeBarrier<PIPE_V>();
                    uOff += step;
                    rem -= step;
                    accPos += step;
                    if (accPos >= accPeriod) {
                        accPos -= accPeriod;
                    }
                }

                if (hasNext2) {
                    const uint32_t nt2 = t + 2U;
                    const bool int2 = (nt2 + 1U < total1DTiles);
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    DataCopy(curB, (int2 && (nt2 >= pinTiles1Super)) ? gm1Nc[nGmOff2] : gm1[nGmOff2], nCnt2);
                    DataCopy(curC, (int2 && bypassGm2Super) ? gm2Nc[nGmOff2] : gm2[nGmOff2], nCnt2);
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                    DataCopy(curAO, gm0[nGmOff2], nCnt2);
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                }
            }

            PipeBarrier<PIPE_ALL>();

            // Disjoint high-UB scratch strictly below 187,424 B (TMP_UB_OFFSET guard)
            constexpr uint32_t ROW_TMP_OFF   = 135936U; // 265*512 + 256 B (Phase 1, 4160 floats)
            constexpr uint32_t SHIFT_IDX_OFF = 152576U; // 298*512 B       (Phase 0, 4160 int32)
            constexpr uint32_t FINAL_ACC_OFF = 169472U; // 331*512 B       (Phase 0, 4160 floats -> ends 186,112 B)
            LocalTensor<float> ubRowTmp(TPosition::VECCALC, ROW_TMP_OFF, 4160);
            LocalTensor<int32_t> ubShiftIdx(TPosition::VECCALC, SHIFT_IDX_OFF, 4160);
            LocalTensor<float> ubFinalAccF(TPosition::VECCALC, FINAL_ACC_OFF, 4160);

            if (fullSuperBlocks > 0U) {
                if (hasSecondHalf) {
                    Add(ubSuperAccF, ubSuperAccF, ubSuperAccF[8U * N], 8U);
                    PipeBarrier<PIPE_V>();
                }
                Adds(ubFinalAccF, ubSuperAccF, 0.0f, nPad8F32);
                #pragma clang loop unroll(disable)
                for (uint32_t i = 0U; i < 8U; ++i) {
                    ubShiftIdx.SetValue(i, static_cast<int32_t>(i << 2U));
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
                uint32_t built = 8U;
                #pragma clang loop unroll(disable)
                while (built < nPad8F32) {
                    const uint32_t cStep = ((nPad8F32 - built) < built) ? (nPad8F32 - built) : built;
                    Adds<int32_t>(ubShiftIdx[built], ubShiftIdx, static_cast<int32_t>(built << 2U),
                                  static_cast<int32_t>(cStep));
                    PipeBarrier<PIPE_V>();
                    built += cStep;
                }

                int32_t prevShift = 0;
                #pragma clang loop unroll(disable)
                for (uint32_t r = 1U; r < accRows; ++r) {
                    const uint32_t rOff = r * N;
                    const uint32_t baseAln = rOff & ~7U;
                    const int32_t curShift = static_cast<int32_t>((rOff & 7U) << 2U);
                    if (curShift == 0) {
                        Add(ubFinalAccF, ubFinalAccF, ubSuperAccF[baseAln], nPad8F32);
                        PipeBarrier<PIPE_V>();
                    } else {
                        if (curShift != prevShift) {
                            Adds<int32_t>(ubShiftIdx, ubShiftIdx, curShift - prevShift,
                                          static_cast<int32_t>(nPad8F32));
                            prevShift = curShift;
                            PipeBarrier<PIPE_V>();
                        }
                        Gather(ubRowTmp, ubSuperAccF[baseAln], ubShiftIdx.ReinterpretCast<uint32_t>(), 0U, nPad8F32);
                        SetMaskNorm();
                        set_vector_mask(~0ULL, ~0ULL);
                        PipeBarrier<PIPE_V>();
                        Add(ubFinalAccF, ubFinalAccF, ubRowTmp, nPad8F32);
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else {
                Duplicate<float>(ubFinalAccF, 0.0f, nPad8F32);
                PipeBarrier<PIPE_V>();
            }

            if (tailRows > 0U) {
                LocalTensor<half> ubTailAH(TPosition::VECCALC, 0U, 8320);
                LocalTensor<half> ubTailBH(TPosition::VECCALC, 16640U, 8320);
                LocalTensor<half> ubTailCH(TPosition::VECCALC, 33280U, 8320);
                LocalTensor<half> ubTailOutH(TPosition::VECCALC, 49920U, 8320);
                LocalTensor<float> ubTailProdF(TPosition::VECCALC, 66560U, 8320);

                Duplicate<half>(ubTailBH, static_cast<half>(0), 2U * rowPitch);
                Duplicate<half>(ubTailCH, static_cast<half>(0), 2U * rowPitch);
                PipeBarrier<PIPE_V>();
                PipeBarrier<PIPE_ALL>();

                const uint32_t tailRowBase = rowStart + fullSuperBlocks * gmPeriodRows;
                #pragma clang loop unroll(disable)
                for (uint32_t tr = 0U; tr < tailRows; tr += 2U) {
                    const uint32_t curTR = (tr + 2U <= tailRows) ? 2U : 1U;
                    const uint64_t tOff = static_cast<uint64_t>(tailRowBase + tr) * static_cast<uint64_t>(N);
                    Load2D<half>(ubTailAH, gm0[tOff], curTR, N, 0U, 0U, 0U, false);
                    Load2D<half>(ubTailBH, gm1[tOff], curTR, N, 0U, 0U, 0U, false);
                    Load2D<half>(ubTailCH, gm2[tOff], curTR, N, 0U, 0U, 0U, false);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    const uint32_t tVec = curTR * rowPitch;
                    Duplicate<float>(ubTailProdF, 0.0f, tVec);
                    PipeBarrier<PIPE_V>();

                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Mul(ubTailOutH, ubTailAH, ubTailBH, tVec);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    MulAddDst(ubTailProdF, ubTailBH, ubTailCH, static_cast<int32_t>(tVec));
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    Store2D<half>(gmOut0[tOff], ubTailOutH, curTR, N, 0U, 0U);
                    PipeBarrier<PIPE_V>();

                    Add(ubFinalAccF, ubFinalAccF, ubTailProdF, nPad8F32);
                    if (curTR == 2U) {
                        PipeBarrier<PIPE_V>();
                        Add(ubFinalAccF, ubFinalAccF, ubTailProdF[rowPitch], nPad8F32);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(gmWs[blk * nPad8F32], ubFinalAccF, nPad8F32);
        } else if (rowPitch <= (F16_NARROW_ACC2_CAP / 2U)) {
            constexpr uint32_t H_RING_STRIDE = 25088U; // 49*512 B (12544 half >= 12480, +16 banks, same phase)
            constexpr uint32_t BH0_OFF       = 75520U; // 147*512 + 256 B (Bank 8, Phase 1)
            constexpr uint32_t CH0_OFF       = 125952U; // 246*512 B (Bank 0, Phase 0)
            constexpr uint32_t ACCF_OFF      = 177664U; // 347*512 B (Bank 32, Phase 0, 4160 floats -> ends 194,304 B)

            LocalTensor<float> ubAcc2F(TPosition::VECCALC, ACCF_OFF, F16_NARROW_ACC2_CAP);

            const uint32_t pLim = (numTiles < 2U) ? numTiles : 2U;
            for (uint32_t pt = 0U; pt < pLim; ++pt) {
                const uint32_t prOff = pt * rowsPerTile;
                const uint32_t pCurRows = (prOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - prOff);
                const uint64_t pOff = static_cast<uint64_t>(rowStart + prOff) * static_cast<uint64_t>(N);
                LocalTensor<half> pAOH(TPosition::VECCALC, pt * H_RING_STRIDE, 12480);
                LocalTensor<half> pBH(TPosition::VECCALC, BH0_OFF + pt * H_RING_STRIDE, 12480);
                LocalTensor<half> pCH(TPosition::VECCALC, CH0_OFF + pt * H_RING_STRIDE, 12480);
                IssueColMainLoad3<half>(pAOH, pBH, pCH, gm0, (pt < pinTiles1) ? gm1 : gm1Nc, gm2,
                                        pOff, pCurRows, N, row32Aligned, pt);
            }

            const uint32_t twoPitch = rowPitch << 1U;
            UltraFastInitVecState();
            Duplicate<float>(ubAcc2F, 0.0f, twoPitch);
            PipeBarrier<PIPE_V>();

            uint32_t k = 0U;
            for (uint32_t t = 0U; t < numTiles; ++t) {
                const uint32_t s = t & 1U;
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);

                LocalTensor<half> curAOH(TPosition::VECCALC, k * H_RING_STRIDE, 12480);
                LocalTensor<half> ubBHs(TPosition::VECCALC, BH0_OFF + s * H_RING_STRIDE, 12480);
                LocalTensor<half> ubCHs(TPosition::VECCALC, CH0_OFF + s * H_RING_STRIDE, 12480);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                const uint32_t vecCnt = curRows * rowPitch;
                Mul(curAOH, curAOH, ubBHs, vecCnt);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(k));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(k));
                {
                    const uint64_t off = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                    if (row32Aligned) {
                        DataCopy(gmOut0[off], curAOH, curRows * N);
                    } else {
                        Store2D<half>(gmOut0[off], curAOH, curRows, N, 0U, 0U);
                    }
                }
                if (t + 3U < numTiles) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(k));
                }

                uint32_t r = 0U;
                for (; r + 2U <= curRows; r += 2U) {
                    const uint32_t subOff = r * rowPitch;
                    MulAddDst(ubAcc2F, ubBHs[subOff], ubCHs[subOff], static_cast<int32_t>(twoPitch));
                    PipeBarrier<PIPE_V>();
                }
                if (r < curRows) {
                    const uint32_t subOff = r * rowPitch;
                    MulAddDst(ubAcc2F, ubBHs[subOff], ubCHs[subOff], static_cast<int32_t>(rowPitch));
                    PipeBarrier<PIPE_V>();
                }

                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    const uint32_t nt = t + 2U;
                    const uint32_t nk = (k == 0U) ? 2U : (k - 1U);
                    const uint32_t nrOff = nt * rowsPerTile;
                    const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                    const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                    LocalTensor<half> nextAOH(TPosition::VECCALC, nk * H_RING_STRIDE, 12480);
                    IssueColMainLoad3Ring<half>(nextAOH, ubBHs, ubCHs, gm0,
                                                (nt < pinTiles1) ? gm1 : gm1Nc, gm2,
                                                nextOff, nCurRows, N, row32Aligned, (nt >= 3U), nk, s);
                }

                ++k;
                if (k == 3U) {
                    k = 0U;
                }
            }

            Add(ubAcc2F, ubAcc2F, ubAcc2F[rowPitch], nPad8F32);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(gmWs[blk * nPad8F32], ubAcc2F, nPad8F32);
        } else if (rowPitch <= (F16_MID_ACC2_CAP / 2U)) {
            constexpr uint32_t H_STRIDE = 20736U;                // 40*512 + 256 (10368 half, +24 banks, +256B phase)
            constexpr uint32_t H_PAIR   = 3U * H_STRIDE;         // 62,208 B
            constexpr uint32_t OUT0_OFF = 6U * H_STRIDE + 512U;  // 124,928 B (Out0: Bank 16, Out1: Bank 8)
            constexpr uint32_t ACCF_OFF = OUT0_OFF + 2U * H_STRIDE + 1024U; // 167,424 B (Bank 32, 5120 floats -> ends 187,904 B)

            LocalTensor<float> ubAcc2F(TPosition::VECCALC, ACCF_OFF, F16_MID_ACC2_CAP);

            if (myRows > 0U) {
                const uint32_t r0 = (rowsPerTile < myRows) ? rowsPerTile : myRows;
                const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
                LocalTensor<half> ubAH0(TPosition::VECCALC, 0U * H_STRIDE, 10368);
                LocalTensor<half> ubBH0(TPosition::VECCALC, 1U * H_STRIDE, 10368);
                LocalTensor<half> ubCH0(TPosition::VECCALC, 2U * H_STRIDE, 10368);
                IssueColMainLoad3<half>(ubAH0, ubBH0, ubCH0, gm0, (0U < pinTiles1) ? gm1 : gm1Nc, gm2,
                                        r0Off, r0, N, row32Aligned, 0U);
            }

            const uint32_t twoPitch = rowPitch << 1U;
            UltraFastInitVecState();
            Duplicate<float>(ubAcc2F, 0.0f, twoPitch);
            PipeBarrier<PIPE_V>();

            for (uint32_t t = 0U; t < numTiles; ++t) {
                const uint32_t s = t & 1U;
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);

                if (t + 1U < numTiles) {
                    const uint32_t ns = s ^ 1U;
                    const uint32_t nrOff = (t + 1U) * rowsPerTile;
                    const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                    if (t + 1U >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(ns));
                    }
                    const uint32_t nBase = ns * H_PAIR;
                    LocalTensor<half> ubAHn(TPosition::VECCALC, nBase + 0U * H_STRIDE, 10368);
                    LocalTensor<half> ubBHn(TPosition::VECCALC, nBase + 1U * H_STRIDE, 10368);
                    LocalTensor<half> ubCHn(TPosition::VECCALC, nBase + 2U * H_STRIDE, 10368);
                    const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                    IssueColMainLoad3<half>(ubAHn, ubBHn, ubCHn, gm0,
                                            (((t + 1U) < pinTiles1) ? gm1 : gm1Nc), gm2,
                                            nextOff, nCurRows, N, row32Aligned, ns);
                }

                const uint32_t sBase = s * H_PAIR;
                LocalTensor<half> ubAHs(TPosition::VECCALC, sBase + 0U * H_STRIDE, 10368);
                LocalTensor<half> ubBHs(TPosition::VECCALC, sBase + 1U * H_STRIDE, 10368);
                LocalTensor<half> ubCHs(TPosition::VECCALC, sBase + 2U * H_STRIDE, 10368);
                LocalTensor<half> ubOutHs(TPosition::VECCALC, OUT0_OFF + s * H_STRIDE, 10368);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                if (t >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
                }
                const uint32_t vecCnt = curRows * rowPitch;
                Mul(ubOutHs, ubAHs, ubBHs, vecCnt);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                {
                    const uint64_t off = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                    if (row32Aligned) {
                        DataCopy(gmOut0[off], ubOutHs, curRows * N);
                    } else {
                        Store2D<half>(gmOut0[off], ubOutHs, curRows, N, 0U, 0U);
                    }
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
                }

                uint32_t r = 0U;
                for (; r + 2U <= curRows; r += 2U) {
                    const uint32_t subOff = r * rowPitch;
                    MulAddDst(ubAcc2F, ubBHs[subOff], ubCHs[subOff], static_cast<int32_t>(twoPitch));
                    PipeBarrier<PIPE_V>();
                }
                if (r < curRows) {
                    const uint32_t subOff = r * rowPitch;
                    MulAddDst(ubAcc2F, ubBHs[subOff], ubCHs[subOff], static_cast<int32_t>(rowPitch));
                    PipeBarrier<PIPE_V>();
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                }
            }

            Add(ubAcc2F, ubAcc2F, ubAcc2F[rowPitch], nPad8F32);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(gmWs[blk * nPad8F32], ubAcc2F, nPad8F32);
        } else {
            // Wide FP16 (rowPitch in (2560, 4160]): Double-Buffered ubOutH[2] + 8320-float ubAccF <= 167,936 B
            constexpr uint32_t H_STRIDE = 16640U;
            constexpr uint32_t H_PAIR   = 3U * H_STRIDE;
            constexpr uint32_t OUT0_OFF = 6U * H_STRIDE + 512U;
            constexpr uint32_t ACCF_OFF = OUT0_OFF + 2U * H_STRIDE + 1024U;

            LocalTensor<float> ubAccF(TPosition::VECCALC, ACCF_OFF, 8320);

            if (myRows > 0U) {
                const uint32_t r0 = (rowsPerTile < myRows) ? rowsPerTile : myRows;
                const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
                LocalTensor<half> ubAH0(TPosition::VECCALC, 0U * H_STRIDE, 8320);
                LocalTensor<half> ubBH0(TPosition::VECCALC, 1U * H_STRIDE, 8320);
                LocalTensor<half> ubCH0(TPosition::VECCALC, 2U * H_STRIDE, 8320);
                IssueColMainLoad3<half>(ubAH0, ubBH0, ubCH0, gm0, (0U < pinTiles1) ? gm1 : gm1Nc, gm2,
                                        r0Off, r0, N, row32Aligned, 0U);
            }

            const uint32_t foldRows = (myRows < rowsPerTile) ? myRows : rowsPerTile;
            const uint32_t initElems = (foldRows > 0U) ? (foldRows * rowPitch) : nPad8F32;
            UltraFastInitVecState();
            Duplicate<float>(ubAccF, 0.0f, (initElems > nPad8F32) ? initElems : nPad8F32);
            PipeBarrier<PIPE_V>();

            for (uint32_t t = 0U; t < numTiles; ++t) {
                const uint32_t s = t & 1U;
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);

                if (t + 1U < numTiles) {
                    const uint32_t ns = s ^ 1U;
                    const uint32_t nrOff = (t + 1U) * rowsPerTile;
                    const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                    if (t + 1U >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(ns));
                    }
                    const uint32_t nBase = ns * H_PAIR;
                    LocalTensor<half> ubAHn(TPosition::VECCALC, nBase + 0U * H_STRIDE, 8320);
                    LocalTensor<half> ubBHn(TPosition::VECCALC, nBase + 1U * H_STRIDE, 8320);
                    LocalTensor<half> ubCHn(TPosition::VECCALC, nBase + 2U * H_STRIDE, 8320);
                    const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                    IssueColMainLoad3<half>(ubAHn, ubBHn, ubCHn, gm0,
                                            (((t + 1U) < pinTiles1) ? gm1 : gm1Nc), gm2,
                                            nextOff, nCurRows, N, row32Aligned, ns);
                }

                const uint32_t sBase = s * H_PAIR;
                LocalTensor<half> ubAHs(TPosition::VECCALC, sBase + 0U * H_STRIDE, 8320);
                LocalTensor<half> ubBHs(TPosition::VECCALC, sBase + 1U * H_STRIDE, 8320);
                LocalTensor<half> ubCHs(TPosition::VECCALC, sBase + 2U * H_STRIDE, 8320);
                LocalTensor<half> ubOutHs(TPosition::VECCALC, OUT0_OFF + s * H_STRIDE, 8320);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                if (t >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
                }
                const uint32_t vecCnt = curRows * rowPitch;
                Mul(ubOutHs, ubAHs, ubBHs, vecCnt);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                MulAddDst(ubAccF, ubBHs, ubCHs, static_cast<int32_t>(vecCnt));
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                }
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                {
                    const uint64_t off = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                    if (row32Aligned) {
                        DataCopy(gmOut0[off], ubOutHs, curRows * N);
                    } else {
                        Store2D<half>(gmOut0[off], ubOutHs, curRows, N, 0U, 0U);
                    }
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
                }
                PipeBarrier<PIPE_V>();
            }

            if (foldRows > 1U) {
                FastFoldRowsInPlace(ubAccF, foldRows, rowPitch, N);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(gmWs[blk * nPad8F32], ubAccF, nPad8F32);
        }
    }

    if ((flags & 128U) != 0U) {
        CrossCoreSetFlag<0, PIPE_MTE3>(14);
        CrossCoreWaitFlag(14);
    } else {
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        PipeBarrier<PIPE_ALL>();
    }

    // Phase 2: Coalesced 2D DataCopy of all usedCores partial sums -> gmOut1 (zero second SyncAll)
    if constexpr (sizeof(T) == 4U) {
        if (((flags & 64U) != 0U) && !twoSumSlot && (N <= 128U) && ((N & 63U) == 0U)) {
            if (blk == 0U) {
                const uint16_t slotBlocks = static_cast<uint16_t>(nPad8F32 >> 3U);
                const uint16_t myBlocks = static_cast<uint16_t>(N >> 3U);
                DataCopyParams p2Copy{
                    static_cast<uint16_t>(usedCores),
                    myBlocks,
                    static_cast<uint16_t>(slotBlocks - myBlocks),
                    0U};
                LocalTensor<float> ubP2A(TPosition::VECCALC, 0U, 4096);
                LocalTensor<float> ubP2B(TPosition::VECCALC, 16640U, 4096);
                DataCopy(ubP2A, gmWs, p2Copy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
                BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
                const uint32_t rowReps = N >> 6U;
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                uint32_t remR = usedCores;
                bool inA = true;
                while (remR > 1U) {
                    const uint32_t halfR = remR >> 1U;
                    const uint32_t oddR = remR - 2U * halfR;
                    const uint32_t rightOff = (remR - halfR) * N;
                    LocalTensor<float>& src = inA ? ubP2A : ubP2B;
                    LocalTensor<float>& dst = inA ? ubP2B : ubP2A;
                    Add<float, false>(dst, src, src[rightOff], 64ULL, static_cast<uint8_t>(halfR * rowReps), rp8);
                    if (oddR != 0U) {
                        const uint32_t midOff = halfR * N;
                        Adds<float, false>(dst[midOff], src[midOff], 0.0f, 64ULL, static_cast<uint8_t>(rowReps), UnaryRepeatParams{1U, 1U, 8U, 8U});
                    }
                    PipeBarrier<PIPE_V>();
                    inA = !inA;
                    remR -= halfR;
                }
                LocalTensor<float>& fin = inA ? ubP2A : ubP2B;
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(gmOut1, fin, N);
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if (((flags & 64U) != 0U) && twoSumSlot) {
            constexpr uint32_t P2_TARGET = 32U;
            constexpr uint32_t LINE_ELEMS = 64U; // 256B vector-aligned chunk per core (zero tail pad64 skew!)
            const uint32_t p2Chunks = (N + LINE_ELEMS - 1U) / LINE_ELEMS;
            uint32_t p2Cores = (usedCores < P2_TARGET) ? usedCores : P2_TARGET;
            if (p2Chunks < p2Cores) {
                p2Cores = p2Chunks;
            }
            if (p2Cores == 0U) {
                p2Cores = 1U;
            }
            if (blk < p2Cores) {
                const uint32_t baseL = p2Chunks / p2Cores;
                const uint32_t extraL = p2Chunks % p2Cores;
                const uint32_t colStart = (blk * baseL + ((blk < extraL) ? blk : extraL)) * LINE_ELEMS;
                const uint32_t nextStart =
                    ((blk + 1U) * baseL + (((blk + 1U) < extraL) ? (blk + 1U) : extraL)) * LINE_ELEMS;
                const uint32_t colEnd = (nextStart < N) ? nextStart : N;
                const uint32_t myCols = colEnd - colStart;
                const uint32_t myColsPad8 = CeilAlignU32(myCols, 8U);
                const uint32_t myColsPad64 = CeilAlignU32(myCols, 64U);
                const uint16_t slotBlocks = static_cast<uint16_t>((2U * nPad8F32) >> 3U);
                const uint16_t myBlocks = static_cast<uint16_t>(myColsPad8 >> 3U);
                const uint16_t dstGapBlocks = static_cast<uint16_t>((myColsPad64 - myColsPad8) >> 3U);

                DataCopyParams p2Copy{
                    static_cast<uint16_t>(usedCores),
                    myBlocks,
                    static_cast<uint16_t>(slotBlocks - myBlocks),
                    dstGapBlocks};

                LocalTensor<float> ubP2Hi(TPosition::VECCALC, 0U, 12800);
                LocalTensor<float> ubP2Lo(TPosition::VECCALC, 51456U, 12800);
                LocalTensor<float> ubP2ScrT(TPosition::VECCALC, 102912U, 6400);
                LocalTensor<float> ubP2ScrV(TPosition::VECCALC, 128768U, 6400);
                LocalTensor<float> ubP2ScrE(TPosition::VECCALC, 154624U, 6400);

                DataCopy(ubP2Hi, gmWs[colStart], p2Copy);
                DataCopy(ubP2Lo, gmWs[nPad8F32 + colStart], p2Copy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
                BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
                UnaryRepeatParams urp8{1U, 1U, 8U, 8U};

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                uint32_t remR = usedCores;
                #pragma clang loop unroll(disable)
                while (remR > 1U) {
                    const uint32_t halfR = remR >> 1U;
                    const uint32_t rightOff = (remR - halfR) * myColsPad64;
                    const uint8_t reps = static_cast<uint8_t>((halfR * myColsPad64) >> 6U);
                    LocalTensor<float> hiR = ubP2Hi[rightOff];
                    LocalTensor<float> loR = ubP2Lo[rightOff];

                    Add<float, false>(ubP2ScrT, ubP2Hi, hiR, 64ULL, reps, rp8);
                    PipeBarrier<PIPE_V>();
                    Sub<float, false>(ubP2ScrV, ubP2ScrT, ubP2Hi, 64ULL, reps, rp8);
                    PipeBarrier<PIPE_V>();
                    Sub<float, false>(hiR, hiR, ubP2ScrV, 64ULL, reps, rp8);
                    Sub<float, false>(ubP2ScrE, ubP2ScrT, ubP2ScrV, 64ULL, reps, rp8);
                    PipeBarrier<PIPE_V>();
                    Sub<float, false>(ubP2ScrV, ubP2Hi, ubP2ScrE, 64ULL, reps, rp8);
                    Add<float, false>(ubP2Lo, ubP2Lo, loR, 64ULL, reps, rp8);
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(ubP2ScrV, ubP2ScrV, hiR, 64ULL, reps, rp8);
                    Adds<float, false>(ubP2Hi, ubP2ScrT, 0.0f, 64ULL, reps, urp8);
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(ubP2Lo, ubP2Lo, ubP2ScrV, 64ULL, reps, rp8);
                    PipeBarrier<PIPE_V>();
                    remR -= halfR;
                }
                Add<float, false>(ubP2Hi, ubP2Hi, ubP2Lo, 64ULL, static_cast<uint8_t>(myColsPad64 >> 6U), rp8);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                Store1D<float>(gmOut1[colStart], ubP2Hi, myCols, ((myCols & 7U) == 0U));
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
    }
    {
        const uint32_t colChunks = (N + ALIGN_E - 1U) / ALIGN_E;
        uint32_t myCChunkStart = 0U;
        uint32_t myCChunks = 0U;
        if (colChunks <= usedCores) {
            myCChunkStart = blk;
            myCChunks = (blk < colChunks) ? 1U : 0U;
        } else {
            const uint32_t baseCChunks = colChunks / usedCores;
            const uint32_t extraCChunks = colChunks % usedCores;
            myCChunkStart = blk * baseCChunks + ((blk < extraCChunks) ? blk : extraCChunks);
            myCChunks = baseCChunks + ((blk < extraCChunks) ? 1U : 0U);
        }
        const uint32_t colStart = myCChunkStart * ALIGN_E;

        if (myCChunks > 0U && colStart < N) {
            const uint32_t colEnd = (colStart + myCChunks * ALIGN_E > N) ? N : (colStart + myCChunks * ALIGN_E);
            const uint32_t myCols = colEnd - colStart;
            const uint32_t myColsPad8 = CeilAlignU32(myCols, 8U);

            const uint32_t slotFloats = twoSumSlot ? (2U * nPad8F32) : nPad8F32;
            const uint16_t slotBlocks = static_cast<uint16_t>(slotFloats >> 3U);
            const uint16_t myBlocks = static_cast<uint16_t>(myColsPad8 >> 3U);
            DataCopyParams p2Copy{
                static_cast<uint16_t>(usedCores),
                myBlocks,
                static_cast<uint16_t>(slotBlocks - myBlocks),
                0U};

            LocalTensor<float> ubP2AllHi(TPosition::VECCALC, 0U, 6208);
            LocalTensor<float> ubP2AllLo(TPosition::VECCALC, 25344U, 6208);
            LocalTensor<float> ubP2ScrT(TPosition::VECCALC, 50688U, 3200);
            LocalTensor<float> ubP2ScrV(TPosition::VECCALC, 63744U, 3200);
            LocalTensor<half> ubP2OutH(TPosition::VECCALC, 76800U, 4160);

            DataCopy(ubP2AllHi, gmWs[colStart], p2Copy);
            if constexpr (sizeof(T) == 4U) {
                if (twoSumSlot) {
                    DataCopy(ubP2AllLo, gmWs[nPad8F32 + colStart], p2Copy);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if constexpr (sizeof(T) == 4U) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (twoSumSlot) {
                    TreeTwoSumRowsInPlace(ubP2AllHi, ubP2AllLo, ubP2ScrT, ubP2ScrV,
                                          usedCores, myColsPad8, myCols);
                } else {
                    FastFoldRowsInPlace(ubP2AllHi, usedCores, myColsPad8, myCols);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                Store1D<float>(gmOut1[colStart], ubP2AllHi, myCols, ((myCols & 7U) == 0U));
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                FastFoldRowsInPlace(ubP2AllHi, usedCores, myColsPad8, myCols);
                Cast(ubP2OutH, ubP2AllHi, RoundMode::CAST_NONE, myCols);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                Store1D<half>(gmOut1[colStart], ubP2OutH, myCols, ((myCols & 15U) == 0U));
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// =============================================================================
// 3. CMG_TPL_COL_COLSPLIT (AIV_ONLY, Zero-Sync Column Split)
// =============================================================================
template <typename T>
__aicore__ inline void RunColColSplit(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
                                      GM_ADDR out0Addr, GM_ADDR out1Addr,
                                      const ConfusionMulGradTilingData& td)
{
    const uint32_t usedCores = UnpackUsedCores(td.meta);
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    if (blk >= usedCores) {
        return;
    }

    const uint32_t M = td.mDim;
    const uint32_t N = td.nDim;
    const uint32_t baseChunks = td.param0;
    const uint32_t extraChunks = td.param1;
    const uint32_t colTile = td.param2;
    const uint32_t rowsPerTile = UnpackParam3(td.meta);
    constexpr uint32_t ALIGN_E = AlignElems32B<T>();

    const uint32_t chunkStart = blk * baseChunks + ((blk < extraChunks) ? blk : extraChunks);
    const uint32_t myChunks = baseChunks + ((blk < extraChunks) ? 1U : 0U);
    const uint32_t colStart = chunkStart * ALIGN_E;
    if (myChunks == 0U || colStart >= N) {
        return;
    }
    const uint32_t colEnd = (colStart + myChunks * ALIGN_E > N) ? N : (colStart + myChunks * ALIGN_E);

    GlobalTensor<T> gm0, gm1, gm1Nc, gm2, gm2Nc, gmOut0, gmOut0Nc, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gm2Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut0Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out1Addr));

    const uint32_t firstCols = (colStart + colTile <= colEnd) ? colTile : (colEnd - colStart);
    const uint32_t numRowTiles = (M <= rowsPerTile) ? 1U : ((M + rowsPerTile - 1U) / rowsPerTile);
    const uint32_t spanCols = colEnd - colStart;
    const uint32_t numColSteps = (spanCols <= colTile) ? 1U : ((spanCols + colTile - 1U) / colTile);
    const uint32_t totalSubTiles = numRowTiles * numColSteps;
    const uint64_t inBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(sizeof(T));
    const uint64_t tileBytes = static_cast<uint64_t>(rowsPerTile) * static_cast<uint64_t>(firstCols) *
                               static_cast<uint64_t>(sizeof(T));
    constexpr uint64_t COL_L2_WARM_CAP_BYTES = 80ULL * 1024ULL * 1024ULL;
    const uint32_t pinTiles1 = (4ULL * inBytes > COL_L2_WARM_CAP_BYTES)
        ? ConfigureCmgL2Cache<T>(gm0, gm1, gm1Nc, gm2, gmOut0, inBytes, usedCores, tileBytes, totalSubTiles)
        : totalSubTiles;
    uint32_t launchedTiles = 0U;

    UltraFastInitVecState();

    for (uint32_t c = colStart; c < colEnd; c += colTile) {
        const uint32_t curCols = (c + colTile <= colEnd) ? colTile : (colEnd - c);
        const uint32_t curPitch = CeilAlignU32(curCols, ALIGN_E);
        const uint32_t gapBytes = (N - curCols) * static_cast<uint32_t>(sizeof(T));
        const bool aligned2D = ((N % ALIGN_E) == 0U) && ((curCols % ALIGN_E) == 0U) && ((gapBytes >> 5U) <= 65535U);
        const uint32_t numTiles = numRowTiles;
        const uint32_t r0 = (rowsPerTile < M) ? rowsPerTile : M;

        if constexpr (sizeof(T) == 4U) {
            constexpr uint32_t SLOT_STRIDE = UB_BIG24_F32_BYTES;
            constexpr uint32_t PAIR_STRIDE = 3U * UB_BIG24_F32_BYTES;
            constexpr uint32_t ACCHI_OFF   = 6U * UB_BIG24_F32_BYTES;
            constexpr uint32_t ACCLO_OFF   = ACCHI_OFF + 8960U;

            if (numTiles == 1U && M <= FP32_COL_SAFE_PLAIN_ROWS && c == colStart && c + colTile >= colEnd) {
                LocalTensor<float> ubA0(TPosition::VECCALC, 0U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubB0(TPosition::VECCALC, 1U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubC0(TPosition::VECCALC, 2U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubOut0(TPosition::VECCALC, 3U * SLOT_STRIDE + 768U, 6208);

                CopyGmToUbColTile<float>(ubA0, gm0[c], M, curCols, gapBytes, aligned2D);
                CopyGmToUbColTile<float>(ubB0, gm1[c], M, curCols, gapBytes, aligned2D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                CopyGmToUbColTile<float>(ubC0, gm2[c], M, curCols, gapBytes, aligned2D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                const uint32_t vecCnt = M * curPitch;
                Mul(ubOut0, ubA0, ubB0, vecCnt);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyUbToGmColTile<float>(gmOut0[c], ubOut0, M, curCols, gapBytes, aligned2D);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                Mul(ubC0, ubB0, ubC0, vecCnt);
                PipeBarrier<PIPE_V>();
                FastFoldRowsInPlace(ubC0, M, curPitch, curCols);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                Store1D<float>(gmOut1[c], ubC0, curCols, ((curCols & 7U) == 0U));
                PipeBarrier<PIPE_ALL>();
                return;
            }

            LocalTensor<float> ubAccHi(TPosition::VECCALC, ACCHI_OFF, 2240);
            LocalTensor<float> ubAccLo(TPosition::VECCALC, ACCLO_OFF, 2240);

            {
                LocalTensor<float> ubA0(TPosition::VECCALC, 0U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubB0(TPosition::VECCALC, 1U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubC0(TPosition::VECCALC, 2U * SLOT_STRIDE, 6208);
                IssueColSplitLoad3<float>(ubA0, ubB0, ubC0, gm0,
                                          (launchedTiles < pinTiles1) ? gm1 : gm1Nc, gm2,
                                          static_cast<uint64_t>(c), r0, curCols, gapBytes, aligned2D, 0U);
                ++launchedTiles;
            }

            if (M > FP32_COL_SAFE_PLAIN_ROWS) {
                Duplicate<float>(ubAccHi, 0.0f, curPitch);
                Duplicate<float>(ubAccLo, 0.0f, curPitch);
                PipeBarrier<PIPE_V>();
            }

            for (uint32_t t = 0U; t < numTiles; ++t) {
                const uint32_t s = t & 1U;
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= M) ? rowsPerTile : (M - rOff);

                if (t + 1U < numTiles) {
                    const uint32_t ns = s ^ 1U;
                    const uint32_t nrOff = (t + 1U) * rowsPerTile;
                    const uint32_t nCurRows = (nrOff + rowsPerTile <= M) ? rowsPerTile : (M - nrOff);
                    if (t + 1U >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(ns));
                    }
                    const uint32_t nBase = ns * PAIR_STRIDE;
                    LocalTensor<float> ubAn(TPosition::VECCALC, nBase + 0U * SLOT_STRIDE, 6208);
                    LocalTensor<float> ubBn(TPosition::VECCALC, nBase + 1U * SLOT_STRIDE, 6208);
                    LocalTensor<float> ubCn(TPosition::VECCALC, nBase + 2U * SLOT_STRIDE, 6208);
                    const uint64_t nextOff = static_cast<uint64_t>(nrOff) * static_cast<uint64_t>(N) + static_cast<uint64_t>(c);
                    IssueColSplitLoad3Decoupled<float>(ubAn, ubBn, ubCn, gm0,
                                                       (launchedTiles < pinTiles1) ? gm1 : gm1Nc, gm2,
                                                       nextOff, nCurRows, curCols, gapBytes, aligned2D,
                                                       (t + 1U >= 2U), ns);
                    ++launchedTiles;
                }

                const uint32_t sBase = s * PAIR_STRIDE;
                LocalTensor<float> ubAs(TPosition::VECCALC, sBase + 0U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubBs(TPosition::VECCALC, sBase + 1U * SLOT_STRIDE, 6208);
                LocalTensor<float> ubCs(TPosition::VECCALC, sBase + 2U * SLOT_STRIDE, 6208);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                const uint32_t vecCnt = curRows * curPitch;
                Mul(ubAs, ubAs, ubBs, vecCnt);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                {
                    const uint64_t off = static_cast<uint64_t>(rOff) * static_cast<uint64_t>(N) + static_cast<uint64_t>(c);
                    CopyUbToGmColTile<float>(gmOut0[off], ubAs, curRows, curCols, gapBytes, aligned2D);
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                }

                Mul(ubCs, ubBs, ubCs, vecCnt);
                PipeBarrier<PIPE_V>();
                if (M <= FP32_COL_SAFE_PLAIN_ROWS) {
                    FastFoldRowsAdd(ubAccHi, ubCs, curRows, curPitch, curCols, t == 0U);
                } else {
                    LocalTensor<float> scrT = ubBs[0];
                    LocalTensor<float> scrV = ubBs[3136];
                    TwoSumRowsAccum(ubAccHi, ubAccLo, ubCs, curRows, curPitch, curCols, scrT, scrV, 3072U);
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                }
            }
            if (M > FP32_COL_SAFE_PLAIN_ROWS) {
                Add(ubAccHi, ubAccHi, ubAccLo, curCols);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            Store1D<float>(gmOut1[c], ubAccHi, curCols, ((curCols & 7U) == 0U));
            PipeBarrier<PIPE_ALL>();
        } else {
            constexpr uint32_t H_STRIDE = 20736U;
            constexpr uint32_t H_PAIR   = 3U * H_STRIDE;
            constexpr uint32_t OUTH_OFF = 6U * H_STRIDE + 512U;
            constexpr uint32_t ACCF_OFF = 7U * H_STRIDE + 1792U;

            LocalTensor<half> ubOutH(TPosition::VECCALC, OUTH_OFF, 10368);
            LocalTensor<float> ubAccF(TPosition::VECCALC, ACCF_OFF, 10368);

            {
                LocalTensor<half> ubAH0(TPosition::VECCALC, 0U * H_STRIDE, 10368);
                LocalTensor<half> ubBH0(TPosition::VECCALC, 1U * H_STRIDE, 10368);
                LocalTensor<half> ubCH0(TPosition::VECCALC, 2U * H_STRIDE, 10368);
                IssueColSplitLoad3<half>(ubAH0, ubBH0, ubCH0, gm0,
                                         (launchedTiles < pinTiles1) ? gm1 : gm1Nc, gm2,
                                         static_cast<uint64_t>(c), r0, curCols, gapBytes, aligned2D, 0U);
                ++launchedTiles;
            }

            const uint32_t foldRows = (M < rowsPerTile) ? M : rowsPerTile;
            Duplicate<float>(ubAccF, 0.0f, foldRows * curPitch);
            PipeBarrier<PIPE_V>();

            for (uint32_t t = 0U; t < numTiles; ++t) {
                const uint32_t s = t & 1U;
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= M) ? rowsPerTile : (M - rOff);

                if (t + 1U < numTiles) {
                    const uint32_t ns = s ^ 1U;
                    const uint32_t nrOff = (t + 1U) * rowsPerTile;
                    const uint32_t nCurRows = (nrOff + rowsPerTile <= M) ? rowsPerTile : (M - nrOff);
                    if (t + 1U >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(ns));
                    }
                    const uint32_t nBase = ns * H_PAIR;
                    LocalTensor<half> ubAHn(TPosition::VECCALC, nBase + 0U * H_STRIDE, 10368);
                    LocalTensor<half> ubBHn(TPosition::VECCALC, nBase + 1U * H_STRIDE, 10368);
                    LocalTensor<half> ubCHn(TPosition::VECCALC, nBase + 2U * H_STRIDE, 10368);
                    const uint64_t nextOff = static_cast<uint64_t>(nrOff) * static_cast<uint64_t>(N) + static_cast<uint64_t>(c);
                    IssueColSplitLoad3<half>(ubAHn, ubBHn, ubCHn, gm0,
                                             (launchedTiles < pinTiles1) ? gm1 : gm1Nc, gm2,
                                             nextOff, nCurRows, curCols, gapBytes, aligned2D, ns);
                    ++launchedTiles;
                }

                const uint32_t sBase = s * H_PAIR;
                LocalTensor<half> ubAHs(TPosition::VECCALC, sBase + 0U * H_STRIDE, 10368);
                LocalTensor<half> ubBHs(TPosition::VECCALC, sBase + 1U * H_STRIDE, 10368);
                LocalTensor<half> ubCHs(TPosition::VECCALC, sBase + 2U * H_STRIDE, 10368);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                if (t > 0U) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                const uint32_t vecCnt = curRows * curPitch;
                Mul(ubOutH, ubAHs, ubBHs, vecCnt);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                MulAddDst(ubAccF, ubBHs, ubCHs, static_cast<int32_t>(vecCnt));
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                }
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                {
                    const uint64_t off = static_cast<uint64_t>(rOff) * static_cast<uint64_t>(N) + static_cast<uint64_t>(c);
                    CopyUbToGmColTile<half>(gmOut0[off], ubOutH, curRows, curCols, gapBytes, aligned2D);
                }
                if (t + 1U < numTiles) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                PipeBarrier<PIPE_V>();
            }
            if (foldRows > 1U) {
                FastFoldRowsInPlace(ubAccF, foldRows, curPitch, curCols);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            Cast(ubOutH, ubAccF, RoundMode::CAST_NONE, curCols);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            Store1D<half>(gmOut1[c], ubOutH, curCols, ((curCols & 15U) == 0U));
            PipeBarrier<PIPE_ALL>();
        }
    }
}

} // namespace NsConfusionMulGrad

#endif
