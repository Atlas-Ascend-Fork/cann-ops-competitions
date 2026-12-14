/*!
 * \file cmg_row_single_mc.h
 * \brief ConfusionMulGrad single-tile multi-core row reduction micro-kernel (CMG_TPL_ROW_SINGLE_MC)
 */

#ifndef CMG_ROW_SINGLE_MC_H
#define CMG_ROW_SINGLE_MC_H

#include "cmg_row.h"

namespace NsConfusionMulGrad {

// Cold path for CMG_TPL_ROW_SINGLE_MC<half> (isolated out-of-line so hot entry stays <1.3 KiB for L1I)
static __aicore__ __attribute__((noinline)) void RunRowSingleTileMcHalfFallback(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr, GM_ADDR out0Addr, GM_ADDR out1Addr,
    GM_ADDR tiling)
{
    constexpr uint32_t ALIGN_E = 16U;
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    GET_TILING_DATA_PTR_WITH_STRUCT(ConfusionMulGradTilingBuf, tilingBufPtr, tiling);
    const __gm__ ConfusionMulGradTilingData* td = &tilingBufPtr->slots[blk & 15U].data;
    const uint32_t M = td->mDim;
    const uint32_t N = td->nDim;
    const uint32_t flags = UnpackFlags(td->meta);
    const uint32_t base = td->param0;
    const uint32_t extra = td->param1;
    const uint32_t rowPitch = td->param2;
    const bool useBatch64 = ((flags & 2U) != 0U);
    const bool alignedRowSplit = ((flags & 4U) != 0U);

    uint32_t rowStart = 0U;
    uint32_t myRows = 0U;
    if (alignedRowSplit) {
        const uint32_t chunkStart = blk * base + ((blk < extra) ? blk : extra);
        const uint32_t myChunks = base + ((blk < extra) ? 1U : 0U);
        rowStart = chunkStart * ALIGN_E;
        if (rowStart >= M) {
            return;
        }
        const uint32_t rowEnd = (rowStart + myChunks * ALIGN_E > M) ? M : (rowStart + myChunks * ALIGN_E);
        myRows = rowEnd - rowStart;
    } else if ((flags & 32U) != 0U) {
        rowStart = blk * base;
        if (rowStart >= M) {
            return;
        }
        const uint32_t rowEnd = (rowStart + base > M) ? M : (rowStart + base);
        myRows = rowEnd - rowStart;
    } else {
        rowStart = blk * base + ((blk < extra) ? blk : extra);
        myRows = base + ((blk < extra) ? 1U : 0U);
        if (myRows == 0U || rowStart >= M) {
            return;
        }
    }

    GlobalTensor<half> gm0, gm1, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

    const bool direct1D = (N == rowPitch);
    const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);

    constexpr uint32_t UB_ROW_F16_BIG_BYTES = 16640U;
    constexpr uint32_t BIG_F16_OUT_BASE = 6U * UB_ROW_F16_BIG_BYTES + 256U;
    constexpr uint32_t BASE_F32 = 133376U;
    constexpr uint32_t T_BASE = 166400U;
    constexpr uint32_t ROW_F16_OUT1_BATCH = 256U;

    const uint32_t rowPitch32 = CeilAlignU32(N, ALIGN_E);
    const uint8_t rightPadElems = static_cast<uint8_t>(rowPitch32 - N);
    const uint32_t dstGapBlocks = ((rowPitch - rowPitch32) * 2U) >> 5U;
    const bool needPreZero = useBatch64 && (rowPitch > rowPitch32);
    const bool useBatch512Mul = direct1D && !useBatch64 && ((rowPitch & 511U) == 0U) && (rowPitch <= 4096U);

    LocalTensor<half> a0(TPosition::VECCALC, 0U * UB_ROW_F16_BIG_BYTES, 8320);
    LocalTensor<half> b0(TPosition::VECCALC, 1U * UB_ROW_F16_BIG_BYTES, 8320);
    LocalTensor<half> c0(TPosition::VECCALC, 2U * UB_ROW_F16_BIG_BYTES, 8320);
    LocalTensor<float> ubBF(TPosition::VECCALC, 50176U, 8256);
    LocalTensor<half> ubOutH(TPosition::VECCALC, BIG_F16_OUT_BASE, 8320);
    LocalTensor<float> ubAF(TPosition::VECCALC, BASE_F32, 8256);
    LocalTensor<float> ubOut1Pair(TPosition::VECCALC, T_BASE, ROW_F16_OUT1_BATCH * 2U);
    LocalTensor<float> ubOut1F(TPosition::VECCALC, T_BASE + 2048U, ROW_F16_OUT1_BATCH);
    LocalTensor<half> ubOut1H(TPosition::VECCALC, T_BASE + 3072U, ROW_F16_OUT1_BATCH);
    LocalTensor<float> ubTmp(TPosition::VECCALC, T_BASE + 3840U, 2048);

    const uint32_t vecCnt = direct1D ? (myRows * N) : (myRows * rowPitch);
    const bool useSplitCast = (vecCnt > 1152U);

    if (direct1D) {
        DataCopy(b0, gm1[r0Off], vecCnt);
        if (useSplitCast) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        DataCopy(a0, gm0[r0Off], vecCnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(c0, gm2[r0Off], vecCnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        UltraFastInitVecState();
        if (useSplitCast) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            Cast(ubBF, b0, RoundMode::CAST_NONE, vecCnt);
        } else {
            Duplicate<float>(ubAF, 0.0f, vecCnt);
        }
    } else {
        UltraFastInitVecState();
        if (!useSplitCast) {
            Duplicate<float>(ubAF, 0.0f, vecCnt);
        }
        if (needPreZero) {
            Duplicate<half>(b0, static_cast<half>(0.0f), vecCnt);
            Duplicate<half>(c0, static_cast<half>(0.0f), vecCnt);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        if (myRows == 1U && dstGapBlocks == 0U) {
            Load1D<half>(b0, gm1[r0Off], N, false, useBatch64);
            if (useSplitCast) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            Load1D<half>(a0, gm0[r0Off], N, false, false);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Load1D<half>(c0, gm2[r0Off], N, false, useBatch64);
        } else {
            Load2D<half>(b0, gm1[r0Off], myRows, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
            if (useSplitCast) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            Load2D<half>(a0, gm0[r0Off], myRows, N, 0U, dstGapBlocks, rightPadElems, false);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Load2D<half>(c0, gm2[r0Off], myRows, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (useSplitCast) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            Cast(ubBF, b0, RoundMode::CAST_NONE, vecCnt);
        }
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(ubOutH, a0, b0, vecCnt);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (direct1D) {
        DataCopy(gmOut0[r0Off], ubOutH, vecCnt);
    } else if (myRows == 1U && dstGapBlocks == 0U) {
        Store1D<half>(gmOut0[r0Off], ubOutH, N, false);
    } else {
        Store2D<half>(gmOut0[r0Off], ubOutH, myRows, N, dstGapBlocks, 0U);
    }

    LocalTensor<float> ubProdF(TPosition::VECCALC, 0U, 8256);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if (useSplitCast) {
        Cast(ubAF, c0, RoundMode::CAST_NONE, vecCnt);
        PipeBarrier<PIPE_V>();
        Mul(ubProdF, ubBF, ubAF, vecCnt);
        PipeBarrier<PIPE_V>();
    } else {
        PipeBarrier<PIPE_V>();
        MulAddDst(ubAF, b0, c0, static_cast<int32_t>(vecCnt));
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<float>& srcRed = useSplitCast ? ubProdF : ubAF;
    if (useBatch64) {
        BatchReduceRows64(ubOut1F, srcRed, ubTmp, myRows, rowPitch);
    } else if (useBatch512Mul) {
        BatchReduceRows512Multiple(ubOut1F, srcRed, ubTmp, myRows, rowPitch);
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < myRows; ++r) {
            LocalTensor<float> dstS = ubOut1Pair[r * 2U];
            LocalTensor<float> srcS = srcRed[r * rowPitch];
            ReduceRowF32ShortCompact(dstS, srcS, ubTmp, N);
        }
        CompactEvenSlotsF32(ubOut1F, ubOut1Pair, myRows);
    }
    Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, myRows);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    Store1D<half>(gmOut1[rowStart], ubOut1H, myRows,
                  ((rowStart & 15U) == 0U) && ((myRows & 15U) == 0U));
    PipeBarrier<PIPE_ALL>();
}

// Cold path for CMG_TPL_ROW_SINGLE_MC<float> (isolated out-of-line so hot entry stays <1.8 KiB for L1I)
static __aicore__ __attribute__((noinline)) void RunRowSingleTileMcF32Fallback(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr, GM_ADDR out0Addr, GM_ADDR out1Addr,
    GM_ADDR tiling)
{
    constexpr uint32_t ALIGN_E = 8U;
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    GET_TILING_DATA_PTR_WITH_STRUCT(ConfusionMulGradTilingBuf, tilingBufPtr, tiling);
    const __gm__ ConfusionMulGradTilingData* td = &tilingBufPtr->slots[blk & 15U].data;
    const uint32_t M = td->mDim;
    const uint32_t N = td->nDim;
    const uint32_t flags = UnpackFlags(td->meta);
    const uint32_t base = td->param0;
    const uint32_t extra = td->param1;
    const uint32_t rowPitch = td->param2;
    const bool alignedRowSplit = ((flags & 4U) != 0U);

    uint32_t rowStart = 0U;
    uint32_t myRows = 0U;
    if (alignedRowSplit) {
        const uint32_t chunkStart = blk * base + ((blk < extra) ? blk : extra);
        const uint32_t myChunks = base + ((blk < extra) ? 1U : 0U);
        rowStart = chunkStart * ALIGN_E;
        if (rowStart >= M) {
            return;
        }
        const uint32_t rowEnd = (rowStart + myChunks * ALIGN_E > M) ? M : (rowStart + myChunks * ALIGN_E);
        myRows = rowEnd - rowStart;
    } else {
        rowStart = blk * base + ((blk < extra) ? blk : extra);
        myRows = base + ((blk < extra) ? 1U : 0U);
        if (myRows == 0U || rowStart >= M) {
            return;
        }
    }

    GlobalTensor<float> gm0, gm1, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));

    const bool direct1D = (N == rowPitch);
    const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);

    constexpr uint32_t T_ST_BASE = 165888U;
    constexpr uint32_t ST_BATCH = 64U;
    LocalTensor<float> ubA0(TPosition::VECCALC, 0U, 8256);
    LocalTensor<float> ubB0(TPosition::VECCALC, 33024U, 8256);
    LocalTensor<float> ubC0(TPosition::VECCALC, 66560U, 8256);
    LocalTensor<float> ubOut0(TPosition::VECCALC, 99584U, 8256);
    LocalTensor<uint32_t> ubGatherIdx(TPosition::VECCALC, 132864U, 8192);
    LocalTensor<float> ubTot16(TPosition::VECCALC, T_ST_BASE + 0U, ST_BATCH * 16U);
    LocalTensor<float> ubOut1F(TPosition::VECCALC, T_ST_BASE + 4096U, ST_BATCH);
    LocalTensor<float> ubZero16(TPosition::VECCALC, T_ST_BASE + 4352U, 16);
    LocalTensor<float> ubCurBatch(TPosition::VECCALC, T_ST_BASE + 4608U, ST_BATCH * 16U);
    LocalTensor<float> ubLvl0Batch(TPosition::VECCALC, T_ST_BASE + 8704U, ST_BATCH * 16U);

    const uint32_t vecCnt = myRows * rowPitch;
    const uint32_t r0Elems = myRows * N;
    const uint64_t totalElems = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
    const uint64_t r0End = r0Off + static_cast<uint64_t>(r0Elems);
    const uint64_t alnOff = r0Off & ~7ULL;
    const uint32_t headShift = static_cast<uint32_t>(r0Off - alnOff);
    const uint32_t loadElems = headShift + r0Elems;
    const uint32_t loadElemsAln8 = CeilAlignU32(loadElems, 8U);
    const bool canFullAlignedLoad = (alnOff + static_cast<uint64_t>(loadElemsAln8) <= totalElems);
    const bool isLastElemCore = (r0End == totalElems);
    const bool needGather = (!direct1D) && ((myRows > 1U) || (headShift > 0U));

    if (canFullAlignedLoad) {
        DataCopy(ubA0, gm0[alnOff], loadElemsAln8);
        DataCopy(ubB0, gm1[alnOff], loadElemsAln8);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(ubC0, gm2[alnOff], loadElemsAln8);
    } else {
        Load1D<float>(ubA0, gm0[alnOff], loadElems, false, false);
        Load1D<float>(ubB0, gm1[alnOff], loadElems, false, true);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Load1D<float>(ubC0, gm2[alnOff], loadElems, false, true);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    UltraFastInitVecState();
    Duplicate<float>(ubZero16, 0.0f, 16);
    LocalTensor<int32_t> ubIdx = ubGatherIdx.ReinterpretCast<int32_t>();
    if (needGather) {
        Duplicate<float>(ubA0[loadElemsAln8], 0.0f, 16);
        LocalTensor<uint64_t> ubIdx64 = ubGatherIdx.ReinterpretCast<uint64_t>();
        const uint64_t b0 = static_cast<uint64_t>(headShift * 4U);
        const uint64_t p0 = ((b0 + 4ULL) << 32U) | b0;
        constexpr uint64_t kStepPair = (8ULL << 32U) | 8ULL;
        ubIdx64.SetValue(0U, p0);
        ubIdx64.SetValue(1U, p0 + 1ULL * kStepPair);
        ubIdx64.SetValue(2U, p0 + 2ULL * kStepPair);
        ubIdx64.SetValue(3U, p0 + 3ULL * kStepPair);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        uint32_t built = 8U;
        #pragma clang loop unroll(disable)
        while (built < rowPitch) {
            #pragma clang loop unroll(disable)
            for (uint32_t k = 1U; k <= 3U && built * k < rowPitch; ++k) {
                const uint32_t off = built * k;
                const uint32_t cStep = ((rowPitch - off) < built) ? (rowPitch - off) : built;
                Adds<int32_t>(ubIdx[off], ubIdx, static_cast<int32_t>(off * 4U), static_cast<int32_t>(cStep));
            }
            PipeBarrier<PIPE_V>();
            built <<= 2U;
        }
        uint32_t rBuilt = 1U;
        #pragma clang loop unroll(disable)
        while (rBuilt * 4U < myRows) {
            #pragma clang loop unroll(disable)
            for (uint32_t k = 1U; k <= 3U; ++k) {
                const uint32_t rOff = rBuilt * k;
                Adds<int32_t>(ubIdx[rOff * rowPitch], ubIdx,
                              static_cast<int32_t>(rOff * N * 4U), static_cast<int32_t>(rBuilt * rowPitch));
            }
            PipeBarrier<PIPE_V>();
            rBuilt <<= 2U;
        }
        #pragma clang loop unroll(disable)
        for (uint32_t k = 1U; k <= 3U && rBuilt * k < myRows; ++k) {
            const uint32_t rOff = rBuilt * k;
            const uint32_t rStep = ((myRows - rOff) < rBuilt) ? (myRows - rOff) : rBuilt;
            Adds<int32_t>(ubIdx[rOff * rowPitch], ubIdx,
                          static_cast<int32_t>(rOff * N * 4U), static_cast<int32_t>(rStep * rowPitch));
        }
        PipeBarrier<PIPE_V>();
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(ubOut0, ubA0, ubB0, loadElemsAln8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (!isLastElemCore) {
        const uint32_t out0AlnCnt = static_cast<uint32_t>((r0End & ~7ULL) - alnOff);
        if (out0AlnCnt > 0U) {
            DataCopy(gmOut0[alnOff], ubOut0, out0AlnCnt);
        }
    } else {
        Store1D<float>(gmOut0[alnOff], ubOut0, loadElems, ((loadElems & 7U) == 0U));
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Mul(ubA0, ubB0, ubC0, loadElemsAln8);
    if (needGather) {
        PipeBarrier<PIPE_V>();
        Gather(ubC0, ubA0, ubGatherIdx, 0U, vecCnt);
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
    }
    PipeBarrier<PIPE_V>();
    LocalTensor<float> radSrc(TPosition::VECCALC, needGather ? 66560U : 0U, 8256);
    AtenRadix16BatchShortRowsTo16Lanes(ubTot16, radSrc, myRows, rowPitch, N,
                                       ubCurBatch, ubLvl0Batch, ubZero16);
    WholeReduceSum<float>(ubOut1F, ubTot16, 16, static_cast<int32_t>(myRows), 1, 1, 2);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    Store1D<float>(gmOut1[rowStart], ubOut1F, myRows,
                   ((rowStart & 7U) == 0U) && ((myRows & 7U) == 0U));
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void RunRowSingleTileMC(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
                                          GM_ADDR out0Addr, GM_ADDR out1Addr,
                                          GM_ADDR tiling)
{
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    GET_TILING_DATA_PTR_WITH_STRUCT(ConfusionMulGradTilingBuf, tilingBufPtr, tiling);
    const __gm__ ConfusionMulGradTilingData* tdPtr = &tilingBufPtr->slots[blk & 15U].data;
    const uint32_t meta = tdPtr->meta;
    const uint32_t usedCores = UnpackUsedCores(meta);
    if (blk >= usedCores) {
        return;
    }

    const uint32_t M = tdPtr->mDim;
    const uint32_t N = tdPtr->nDim;
    const uint32_t base = tdPtr->param0;

    if constexpr (sizeof(T) == 2U) {
        if ((meta & (128U << 8U)) != 0U) {
            const uint32_t rowStart = blk * base;
            if (rowStart >= M) {
                return;
            }
            const uint32_t remRows = M - rowStart;
            const uint32_t myRows = (base < remRows) ? base : remRows;
            const uint32_t vecCnt = myRows * N;
            GlobalTensor<half> gm0, gm1, gm2, gmOut0, gmOut1;
            gm0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in0Addr));
            gm1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
            gm2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in2Addr));
            gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
            gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

            const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
            constexpr uint32_t UB_ROW_F16_BIG_BYTES = 16640U;
            constexpr uint32_t BIG_F16_OUT_BASE = 6U * UB_ROW_F16_BIG_BYTES + 256U;
            constexpr uint32_t BASE_F32 = 133376U;
            constexpr uint32_t T_BASE = 166400U;

            LocalTensor<half> a0(TPosition::VECCALC, 0U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<half> b0(TPosition::VECCALC, 1U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<half> c0(TPosition::VECCALC, 2U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<float> ubBF(TPosition::VECCALC, 50176U, 8256);
            LocalTensor<half> ubOutH(TPosition::VECCALC, BIG_F16_OUT_BASE, 8320);
            LocalTensor<float> ubAF(TPosition::VECCALC, BASE_F32, 8256);
            LocalTensor<float> ubOut1F(TPosition::VECCALC, T_BASE + 2048U, 256);
            LocalTensor<half> ubOut1H(TPosition::VECCALC, T_BASE + 3072U, 256);
            LocalTensor<float> ubTmp(TPosition::VECCALC, T_BASE + 3840U, 2048);

            DataCopy(b0, gm1[r0Off], vecCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            DataCopy(a0, gm0[r0Off], vecCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(c0, gm2[r0Off], vecCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            UltraFastInitVecState();

            BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            UnaryRepeatParams urpCast{1U, 1U, 8U, 4U};
            const uint8_t repsF32 = static_cast<uint8_t>(vecCnt >> 6U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            Cast<float, half, false>(ubBF, b0, RoundMode::CAST_NONE, 64ULL, repsF32, urpCast);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul<half, false>(ubOutH, a0, b0, 128ULL, static_cast<uint8_t>(vecCnt >> 7U), rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmOut0[r0Off], ubOutH, vecCnt);

            LocalTensor<float> ubProdF(TPosition::VECCALC, 0U, 8256);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast<float, half, false>(ubAF, c0, RoundMode::CAST_NONE, 64ULL, repsF32, urpCast);
            PipeBarrier<PIPE_V>();
            Mul<float, false>(ubProdF, ubBF, ubAF, 64ULL, repsF32, rp8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float, false>(ubTmp, ubProdF, static_cast<int32_t>(repsF32), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();

            const uint32_t colRed = N >> 3U;
            if (colRed == 64U) {
                BlockReduceSum<float, false>(ubOut1F, ubTmp, static_cast<int32_t>(myRows), 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum<float, false>(ubTmp, ubOut1F, static_cast<int32_t>((myRows + 7U) >> 3U), 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Cast<half, float, false>(ubOut1H, ubTmp, RoundMode::CAST_NONE, 64ULL, 1U,
                                         UnaryRepeatParams{1U, 1U, 4U, 8U});
            } else {
                set_vector_mask(0ULL, (1ULL << colRed) - 1ULL);
                WholeReduceSum<float, false>(ubOut1F, ubTmp, 64, static_cast<int32_t>(myRows),
                                             1, 1, static_cast<int32_t>(colRed >> 3U));
                PipeBarrier<PIPE_V>();
                set_vector_mask(~0ULL, ~0ULL);
                Cast<half, float, false>(ubOut1H, ubOut1F, RoundMode::CAST_NONE, 64ULL, 1U,
                                         UnaryRepeatParams{1U, 1U, 4U, 8U});
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopyExtParams stOut1{1U, static_cast<uint32_t>(myRows << 1U), 0U, 0U, 0U};
            DataCopyPad(gmOut1[rowStart], ubOut1H, stOut1);
            return;
        }
        RunRowSingleTileMcHalfFallback(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, tiling);
        return;
    }

    const uint32_t flags = UnpackFlags(meta);
    const uint32_t extra = tdPtr->param1;
    const uint32_t rowPitch = tdPtr->param2;
    const bool alignedRowSplit = ((flags & 4U) != 0U);
    constexpr uint32_t ALIGN_E = AlignElems32B<T>();

    uint32_t rowStart = 0U;
    uint32_t myRows = 0U;
    if (alignedRowSplit) {
        const uint32_t chunkStart = blk * base + ((blk < extra) ? blk : extra);
        const uint32_t myChunks = base + ((blk < extra) ? 1U : 0U);
        rowStart = chunkStart * ALIGN_E;
        if (rowStart >= M) {
            return;
        }
        const uint32_t rowEnd = (rowStart + myChunks * ALIGN_E > M) ? M : (rowStart + myChunks * ALIGN_E);
        myRows = rowEnd - rowStart;
    } else {
        rowStart = blk * base + ((blk < extra) ? blk : extra);
        myRows = base + ((blk < extra) ? 1U : 0U);
        if (myRows == 0U || rowStart >= M) {
            return;
        }
    }

    GlobalTensor<T> gm0, gm1, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out1Addr));

    const bool direct1D = (N == rowPitch);
    const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);

    if constexpr (sizeof(T) == 4U) {
        const uint32_t r0Elems = myRows * N;
        const uint64_t totalElems = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        const uint64_t r0End = r0Off + static_cast<uint64_t>(r0Elems);
        const uint64_t alnOff = r0Off & ~7ULL;
        const uint32_t headShift = static_cast<uint32_t>(r0Off - alnOff);
        const uint32_t loadElems = headShift + r0Elems;
        const uint32_t loadElemsAln8 = CeilAlignU32(loadElems, 8U);
        const bool canFullAlignedLoad = (alnOff + static_cast<uint64_t>(loadElemsAln8) <= totalElems);
        const bool isLastElemCore = (r0End == totalElems);
        const uint32_t full64Mid = (N >= 71U) ? ((N - 7U) >> 6U) : 0U;
        const uint32_t remMid = (N >= 71U) ? ((N - 7U) & 63U) : 0U;

        // 64-wide full-SIMD Gather-free constant-stride row fold (+8-float UB shift, single <=8-row aligned group):
        // For (N & 7) == 7, headShift == 0, myRows <= 8, full64Mid >= 6: unmasked middle [8 .. N+1) and 8-float
        // boundary masks (mH8, mT8) -> 0 Gather, Level-0 <float,false> lean L1I footprint (<1.5 KiB).
        if (!direct1D && (headShift == 0U) && (myRows >= 1U) && (myRows <= 8U) &&
            (full64Mid >= 6U) && (N <= 2039U) && ((N & 7U) == 7U) && (loadElemsAln8 <= 8192U)) {
            LocalTensor<float> ubA0D(TPosition::VECCALC, 32U, 8248);         // ubA0[8]
            LocalTensor<float> ubB0D(TPosition::VECCALC, 33056U, 8248);      // ubB0[8]
            LocalTensor<float> ubC0(TPosition::VECCALC, 66560U, 8256);       // 0 mod 512
            LocalTensor<float> ubC0D(TPosition::VECCALC, 66592U, 8248);      // ubC0[8]
            LocalTensor<float> ubOut0D(TPosition::VECCALC, 99616U, 8248);    // ubOut0[8]
            LocalTensor<float> ubAccA(TPosition::VECCALC, 133120U, 512);     // 0 mod 512
            LocalTensor<float> ubAccB(TPosition::VECCALC, 137472U, 512);     // 256 mod 512
            LocalTensor<float> ubAccC(TPosition::VECCALC, 142080U, 512);     // 256 mod 512
            LocalTensor<float> ubBnd(TPosition::VECCALC, 146432U, 512);      // 0 mod 512
            LocalTensor<float> ubHead8(TPosition::VECCALC, 150784U, 64);     // 256 mod 512
            LocalTensor<float> ubTail8(TPosition::VECCALC, 151040U, 64);     // 0 mod 512
            LocalTensor<float> ubOut1F(TPosition::VECCALC, 151552U, 64);

            if (canFullAlignedLoad) {
                DataCopy(ubA0D, gm0[alnOff], loadElemsAln8);
                DataCopy(ubB0D, gm1[alnOff], loadElemsAln8);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(ubC0D, gm2[alnOff], loadElemsAln8);
            } else {
                const uint8_t rPad = static_cast<uint8_t>(loadElemsAln8 - loadElems);
                DataCopyExtParams cpIn{1U, loadElems << 2U, 0U, 0U, 0U};
                DataCopyPadExtParams<float> ppNo{false, 0U, 0U, 0.0f};
                DataCopyPadExtParams<float> ppZero{rPad > 0U, 0U, rPad, 0.0f};
                DataCopyPad(ubA0D, gm0[alnOff], cpIn, ppNo);
                DataCopyPad(ubB0D, gm1[alnOff], cpIn, ppZero);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopyPad(ubC0D, gm2[alnOff], cpIn, ppZero);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            const uint8_t rReps = static_cast<uint8_t>(myRows);
            // Minimal Level-0 mask & boundary init in MTE2 shadow (zero critical-path cost)
            UltraFastInitVecState();
            Duplicate<float, false>(ubBnd, 0.0f, 64ULL, rReps, 1U, 8U);
            Duplicate<float, false>(ubHead8, 0.0f, 64ULL, 2U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFEFCF8F0E0C08000ULL);
            Duplicate<float, false>(ubHead8, 1.0f, 64ULL, 1U, 1U, 8U);
            set_vector_mask(0ULL, 0x000103070F1F3F7FULL);
            Duplicate<float, false>(ubTail8, 1.0f, 64ULL, 1U, 1U, 8U);
            set_vector_mask(0ULL, 0xFFULL);
            Duplicate<float, false>(ubC0, 0.0f, 64ULL, 1U, 1U, 8U);
            set_vector_mask(0ULL, 0xFFFFULL);
            Duplicate<float, false>(ubC0[8U + loadElemsAln8], 0.0f, 64ULL, 1U, 1U, 8U);
            set_vector_mask(~0ULL, ~0ULL);

            BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            const uint8_t mulReps = static_cast<uint8_t>((loadElemsAln8 + 63U) >> 6U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul<float, false>(ubOut0D, ubA0D, ubB0D, 64ULL, mulReps, rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (!isLastElemCore) {
                const uint32_t out0AlnCnt = static_cast<uint32_t>((r0End & ~7ULL) - alnOff);
                if (out0AlnCnt > 0U) {
                    DataCopy(gmOut0[alnOff], ubOut0D, out0AlnCnt);
                }
            } else {
                DataCopyExtParams stOut0{1U, loadElems << 2U, 0U, 0U, 0U};
                DataCopyPad(gmOut0[alnOff], ubOut0D, stOut0);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            const uint32_t full64 = loadElemsAln8 >> 6U;
            const uint32_t rem64 = loadElemsAln8 & 63U;
            if (full64 > 0U) {
                Mul<float, false>(ubC0D, ubB0D, ubC0D, 64ULL, static_cast<uint8_t>(full64), rp8);
            }
            if (rem64 > 0U) {
                const uint32_t tailPos = 8U + (full64 << 6U);
                set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
                Mul<float, false>(ubC0[tailPos], ubB0D[full64 << 6U], ubC0[tailPos], rem64, 1U, rp8);
                set_vector_mask(~0ULL, ~0ULL);
            }
            PipeBarrier<PIPE_V>();

            const uint8_t rStride = (myRows > 1U) ? static_cast<uint8_t>((N + 1U) >> 3U) : 0U;
            BinaryRepeatParams rpPair{1U, 1U, 1U, 8U, rStride, rStride};
            BinaryRepeatParams rpSrc{1U, 1U, 1U, 8U, 8U, rStride};
            BinaryRepeatParams rpBnd{1U, 1U, 1U, 8U, 1U, rStride};
            UnaryRepeatParams urpRem{1U, 1U, 8U, rStride};

            // Wave 1: 3 conflict-free 64-wide chunk pairs + boundary [head8, tail8, rem<=48]
            Add<float, false>(ubAccA, ubC0[8],   ubC0[72],  64ULL, rReps, rpPair);
            Add<float, false>(ubAccB, ubC0[136], ubC0[200], 64ULL, rReps, rpPair);
            Add<float, false>(ubAccC, ubC0[264], ubC0[328], 64ULL, rReps, rpPair);
            set_vector_mask(0ULL, 0xFFULL);
            Mul<float, false>(ubBnd,    ubHead8, ubC0,          8ULL, rReps, rpBnd);
            Mul<float, false>(ubBnd[8], ubTail8, ubC0[N + 1U],  8ULL, rReps, rpBnd);
            if (remMid > 0U && remMid <= 48U) {
                const uint32_t remSrc = 8U + (full64Mid << 6U);
                set_vector_mask(0ULL, (1ULL << remMid) - 1ULL);
                Adds<float, false>(ubBnd[16], ubC0[remSrc], 0.0f, remMid, rReps, urpRem);
            }
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            #pragma clang loop unroll(disable)
            for (uint32_t c = 6U; c + 1U < full64Mid; c += 2U) {
                const uint32_t o0 = 8U + (c << 6U);
                const uint32_t o1 = 8U + ((c + 1U) << 6U);
                Add<float, false>(ubAccA, ubAccA, ubC0[o0], 64ULL, rReps, rpSrc);
                Add<float, false>(ubAccB, ubAccB, ubC0[o1], 64ULL, rReps, rpSrc);
                PipeBarrier<PIPE_V>();
            }

            // Wave 2: fold A+B and C+Bnd across ALL myRows in 2 contiguous ops (0% RR_BG conflict!)
            Add<float, false>(ubAccA, ubAccA, ubAccB, 64ULL, rReps, rp8);
            Add<float, false>(ubAccC, ubAccC, ubBnd,  64ULL, rReps, rp8);
            PipeBarrier<PIPE_V>();

            // Wave 3: absorb odd 64-chunk and optional 56-elem tail in parallel
            if (((full64Mid & 1U) != 0U) || (remMid == 56U)) {
                if ((full64Mid & 1U) != 0U) {
                    const uint32_t oddOff = 8U + ((full64Mid - 1U) << 6U);
                    Add<float, false>(ubAccC, ubAccC, ubC0[oddOff], 64ULL, rReps, rpSrc);
                }
                if (remMid == 56U) {
                    const uint32_t remSrc = 8U + (full64Mid << 6U);
                    set_vector_mask(0ULL, (1ULL << 56U) - 1ULL);
                    Add<float, false>(ubAccA, ubAccA, ubC0[remSrc], 56ULL, rReps, rpSrc);
                    set_vector_mask(~0ULL, ~0ULL);
                }
                PipeBarrier<PIPE_V>();
            }

            // Wave 4: final 64-wide merge + WholeReduceSum across ALL myRows
            Add<float, false>(ubAccA, ubAccA, ubAccC, 64ULL, rReps, rp8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float, false>(ubOut1F, ubAccA, 64, static_cast<int32_t>(myRows), 1, 1, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyExtParams stOut1{1U, myRows << 2U, 0U, 0U, 0U};
            DataCopyPad(gmOut1[rowStart], ubOut1F, stOut1);
            return;
        }
        RunRowSingleTileMcF32Fallback(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, tiling);
    }
}

} // namespace NsConfusionMulGrad

#endif
