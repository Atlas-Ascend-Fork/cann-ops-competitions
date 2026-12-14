/*!
 * \file cmg_row.h
 * \brief ConfusionMulGrad ROW bucket kernels (axis=[1], FP32 ATen Radix-16 + FP16)
 */

#ifndef CMG_ROW_H
#define CMG_ROW_H

#include "confusion_mul_grad_common.h"

namespace NsConfusionMulGrad {

// Cross-row vectorized 16-lane Radix-16 cascade row reduction
// (mask-guarded on the final 16-lane tail chunk so rowPitch only needs 32B / 8-float alignment)
__aicore__ inline void AtenRadix16BatchShortRowsTo16Lanes(LocalTensor<float>& dstTot16,
                                                          LocalTensor<float>& srcRows,
                                                          uint32_t curRows, uint32_t rowPitch, uint32_t count,
                                                          LocalTensor<float>& ubCurBatch,
                                                          LocalTensor<float>& ubLvl0Batch,
                                                          LocalTensor<float>& ubZero16)
{
    const uint8_t reps = static_cast<uint8_t>(curRows);
    const uint8_t rowRepStride = (curRows > 1U) ? static_cast<uint8_t>(rowPitch >> 3U) : 0U;
    const uint32_t batchVecCnt = curRows * 16U;
    const uint32_t fullBlk = count >> 8U;
    const uint32_t remCnt = count & 255U;
    const uint32_t tailRem = remCnt & 15U;
    const uint64_t lastMask = (tailRem == 0U) ? 16ULL : static_cast<uint64_t>(tailRem);

    if (fullBlk == 1U && remCnt > 0U) {
        const uint32_t num16 = CeilAlignU32(remCnt, 16U) >> 4U;
        BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, rowRepStride, rowRepStride};
        BinaryRepeatParams rpZero{1U, 1U, 1U, 2U, 0U, rowRepStride};
        BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, rowRepStride};
        if (num16 == 1U) {
            if (lastMask < 16ULL) {
                Duplicate<float>(ubCurBatch, 0.0f, batchVecCnt);
                PipeBarrier<PIPE_V>();
            }
            Add(ubLvl0Batch, srcRows[0], srcRows[16], 16ULL, reps, rpInit);
            Add(ubCurBatch, ubZero16, srcRows[256], lastMask, reps, rpZero);
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t q = 1U; q < 15U; ++q) {
                Add(ubLvl0Batch, ubLvl0Batch, srcRows[(q + 1U) * 16U], 16ULL, reps, rpAcc);
                PipeBarrier<PIPE_V>();
            }
        } else {
            set_vector_mask(0ULL, 0xFFFFULL);
            Add<float, false>(ubLvl0Batch, srcRows[0], srcRows[16], 16ULL, reps, rpInit);
            Add<float, false>(ubCurBatch, ubZero16, srcRows[256], 16ULL, reps, rpZero);
            PipeBarrier<PIPE_V>();
            const uint32_t fullRemEnd = num16 - 1U;
            #pragma clang loop unroll(disable)
            for (uint32_t q = 1U; q < fullRemEnd; ++q) {
                Add<float, false>(ubLvl0Batch, ubLvl0Batch, srcRows[(q + 1U) * 16U], 16ULL, reps, rpAcc);
                Add<float, false>(ubCurBatch, ubCurBatch, srcRows[256U + q * 16U], 16ULL, reps, rpAcc);
                PipeBarrier<PIPE_V>();
            }
            if (fullRemEnd < 15U) {
                Add<float, false>(ubLvl0Batch, ubLvl0Batch, srcRows[(fullRemEnd + 1U) * 16U], 16ULL, reps, rpAcc);
            }
            Add(ubCurBatch, ubCurBatch, srcRows[256U + fullRemEnd * 16U], lastMask, reps, rpAcc);
            PipeBarrier<PIPE_V>();
            if (fullRemEnd + 1U < 15U) {
                set_vector_mask(0ULL, 0xFFFFULL);
                #pragma clang loop unroll(disable)
                for (uint32_t q = fullRemEnd + 1U; q < 15U; ++q) {
                    Add<float, false>(ubLvl0Batch, ubLvl0Batch, srcRows[(q + 1U) * 16U], 16ULL, reps, rpAcc);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        Add(dstTot16, ubCurBatch, ubLvl0Batch, batchVecCnt);
        PipeBarrier<PIPE_V>();
        return;
    }

    if (fullBlk > 0U) {
        BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, rowRepStride, rowRepStride};
        BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, rowRepStride};
        LocalTensor<float>& blkAcc = (remCnt == 0U) ? dstTot16 : ubLvl0Batch;
        #pragma clang loop unroll(disable)
        for (uint32_t b = 0U; b < fullBlk; ++b) {
            const uint32_t bOff = b << 8U;
            Add(ubCurBatch, srcRows[bOff], srcRows[bOff + 16U], 16ULL, reps, rpInit);
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t q = 2U; q < 16U; ++q) {
                Add(ubCurBatch, ubCurBatch, srcRows[bOff + q * 16U], 16ULL, reps, rpAcc);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            if (b == 0U) {
                Adds(blkAcc, ubCurBatch, 0.0f, batchVecCnt);
            } else {
                Add(blkAcc, blkAcc, ubCurBatch, batchVecCnt);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    if (remCnt > 0U) {
        const uint32_t baseOff = fullBlk << 8U;
        const uint32_t num16 = CeilAlignU32(remCnt, 16U) >> 4U;
        BinaryRepeatParams rpZero{1U, 1U, 1U, 2U, 0U, rowRepStride};
        BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, rowRepStride};
        LocalTensor<float>& remDst = (fullBlk == 0U) ? dstTot16 : ubCurBatch;
        if (num16 == 1U) {
            if (lastMask < 16ULL) {
                Duplicate<float>(remDst, 0.0f, batchVecCnt);
                PipeBarrier<PIPE_V>();
            }
            Add(remDst, ubZero16, srcRows[baseOff], lastMask, reps, rpZero);
            PipeBarrier<PIPE_V>();
        } else {
            Add(remDst, ubZero16, srcRows[baseOff], 16ULL, reps, rpZero);
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t q = 1U; q + 1U < num16; ++q) {
                Add(remDst, remDst, srcRows[baseOff + q * 16U], 16ULL, reps, rpAcc);
                PipeBarrier<PIPE_V>();
            }
            Add(remDst, remDst, srcRows[baseOff + (num16 - 1U) * 16U], lastMask, reps, rpAcc);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        if (fullBlk > 0U) {
            Add(dstTot16, ubCurBatch, ubLvl0Batch, batchVecCnt);
            PipeBarrier<PIPE_V>();
        }
    }
}

// Compact cross-row 16-lane Radix-16 cascade for multi-tile RunRowMulti<float> (low .text footprint)
__aicore__ inline void AtenRadix16BatchRowsCompact(LocalTensor<float>& dstTot16,
                                                   LocalTensor<float>& srcRows,
                                                   uint32_t curRows, uint32_t rowPitch, uint32_t count,
                                                   LocalTensor<float>& ubCurBatch,
                                                   LocalTensor<float>& ubLvl0Batch,
                                                   LocalTensor<float>& ubZero16)
{
    const uint8_t reps = static_cast<uint8_t>(curRows);
    const uint8_t rowRepStride = (curRows > 1U) ? static_cast<uint8_t>(rowPitch >> 3U) : 0U;
    const uint32_t batchVecCnt = curRows * 16U;
    const uint32_t fullBlk = count >> 8U;
    const uint32_t remCnt = count & 255U;
    const uint32_t tailRem = remCnt & 15U;
    const uint64_t lastMask = (tailRem == 0U) ? 16ULL : static_cast<uint64_t>(tailRem);

    if (fullBlk > 0U) {
        BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, rowRepStride, rowRepStride};
        BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, rowRepStride};
        LocalTensor<float>& blkAcc = (remCnt == 0U) ? dstTot16 : ubLvl0Batch;
        #pragma clang loop unroll(disable)
        for (uint32_t b = 0U; b < fullBlk; ++b) {
            const uint32_t bOff = b << 8U;
            Add(ubCurBatch, srcRows[bOff], srcRows[bOff + 16U], 16ULL, reps, rpInit);
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t q = 2U; q < 16U; ++q) {
                Add(ubCurBatch, ubCurBatch, srcRows[bOff + q * 16U], 16ULL, reps, rpAcc);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            if (b == 0U) {
                Adds(blkAcc, ubCurBatch, 0.0f, batchVecCnt);
            } else {
                Add(blkAcc, blkAcc, ubCurBatch, batchVecCnt);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    if (remCnt > 0U) {
        const uint32_t baseOff = fullBlk << 8U;
        const uint32_t num16 = CeilAlignU32(remCnt, 16U) >> 4U;
        BinaryRepeatParams rpZero{1U, 1U, 1U, 2U, 0U, rowRepStride};
        BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, rowRepStride};
        LocalTensor<float>& remDst = (fullBlk == 0U) ? dstTot16 : ubCurBatch;
        if (num16 == 1U) {
            if (lastMask < 16ULL) {
                Duplicate<float>(remDst, 0.0f, batchVecCnt);
                PipeBarrier<PIPE_V>();
            }
            Add(remDst, ubZero16, srcRows[baseOff], lastMask, reps, rpZero);
            PipeBarrier<PIPE_V>();
        } else {
            Add(remDst, ubZero16, srcRows[baseOff], 16ULL, reps, rpZero);
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t q = 1U; q + 1U < num16; ++q) {
                Add(remDst, remDst, srcRows[baseOff + q * 16U], 16ULL, reps, rpAcc);
                PipeBarrier<PIPE_V>();
            }
            Add(remDst, remDst, srcRows[baseOff + (num16 - 1U) * 16U], lastMask, reps, rpAcc);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        if (fullBlk > 0U) {
            Add(dstTot16, ubCurBatch, ubLvl0Batch, batchVecCnt);
            PipeBarrier<PIPE_V>();
        }
    }
}

// Phase 1 of two-phase ATen Radix-16 row reduction for 1 <= count <= 4352:
// Reads srcRows ONLY here so caller can immediately signal V_MTE2 and re-queue MTE2 before Phase 2!
__aicore__ inline void AtenRadix16LeafPhaseF32(LocalTensor<float>& srcRows,
                                               uint32_t curRows, uint32_t rowPitch, uint32_t count,
                                               LocalTensor<float>& ubCurBatch,
                                               LocalTensor<float>& ubRemBatch,
                                               LocalTensor<float>& ubZero16)
{
    const uint32_t fullBlk = count >> 8U;
    const uint32_t remCnt = count & 255U;

    if (remCnt == 0U && rowPitch == count) {
        const uint8_t totalBlks = static_cast<uint8_t>(curRows * fullBlk);
        BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, 32U, 32U};
        Add(ubCurBatch, srcRows, srcRows[16], 16ULL, totalBlks, rpInit);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, 32U};
        #pragma clang loop unroll(disable)
        for (uint32_t q = 2U; q < 16U; ++q) {
            Add(ubCurBatch, ubCurBatch, srcRows[q * 16U], 16ULL, totalBlks, rpAcc);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        return;
    }

    const uint32_t tailRem = remCnt & 15U;
    const uint64_t lastMask = (tailRem == 0U) ? 16ULL : static_cast<uint64_t>(tailRem);
    const uint32_t baseOff = fullBlk << 8U;
    const uint32_t num16 = CeilAlignU32(remCnt, 16U) >> 4U;

    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < curRows; ++r) {
        LocalTensor<float> srcR = srcRows[r * rowPitch];
        if (fullBlk > 0U) {
            LocalTensor<float> curDst = ubCurBatch[r * fullBlk * 16U];
            BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, 32U, 32U};
            Add(curDst, srcR, srcR[16], 16ULL, static_cast<uint8_t>(fullBlk), rpInit);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, 32U};
            #pragma clang loop unroll(disable)
            for (uint32_t q = 2U; q < 16U; ++q) {
                Add(curDst, curDst, srcR[q * 16U], 16ULL, static_cast<uint8_t>(fullBlk), rpAcc);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
        }
        if (remCnt > 0U) {
            LocalTensor<float> remDst = ubRemBatch[r * 16U];
            if (num16 == 1U) {
                if (lastMask < 16ULL) {
                    Duplicate<float>(remDst, 0.0f, 16);
                    PipeBarrier<PIPE_V>();
                }
                BinaryRepeatParams rpZero{1U, 1U, 1U, 2U, 0U, 2U};
                Add(remDst, ubZero16, srcR[baseOff], lastMask, 1U, rpZero);
                PipeBarrier<PIPE_V>();
            } else {
                Adds(remDst, srcR[baseOff], 0.0f, 16);
                PipeBarrier<PIPE_V>();
                #pragma clang loop unroll(disable)
                for (uint32_t q = 1U; q + 1U < num16; ++q) {
                    Add(remDst, remDst, srcR[baseOff + q * 16U], 16);
                    PipeBarrier<PIPE_V>();
                }
                BinaryRepeatParams rpTail{1U, 1U, 1U, 2U, 2U, 2U};
                Add(remDst, remDst, srcR[baseOff + (num16 - 1U) * 16U], lastMask, 1U, rpTail);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
        }
    }
}

// Phase 2 of two-phase 16-lane Radix-16 cascade row reduction for 1 <= count <= 4352
__aicore__ inline void AtenRadix16CombinePhaseF32(LocalTensor<float>& dstTot16,
                                                  uint32_t curRows, uint32_t count,
                                                  LocalTensor<float>& ubCurBatch,
                                                  LocalTensor<float>& ubRemBatch,
                                                  LocalTensor<float>& ubLvl0,
                                                  LocalTensor<float>& ubLvl1)
{
    const uint32_t fullBlk = count >> 8U;
    const uint32_t remCnt = count & 255U;

    if (fullBlk == 0U) {
        Adds(dstTot16, ubRemBatch, 0.0f, curRows * 16U);
        PipeBarrier<PIPE_V>();
        return;
    }

    if (remCnt == 0U) {
        if (fullBlk == 1U) {
            Adds(dstTot16, ubCurBatch, 0.0f, curRows * 16U);
            PipeBarrier<PIPE_V>();
            return;
        }
        if (fullBlk <= 16U) {
            const uint8_t rReps = static_cast<uint8_t>(curRows);
            const uint8_t rStride = static_cast<uint8_t>(fullBlk * 2U);
            BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, rStride, rStride};
            Add(dstTot16, ubCurBatch, ubCurBatch[16], 16ULL, rReps, rpInit);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, rStride};
            #pragma clang loop unroll(disable)
            for (uint32_t b = 2U; b < fullBlk; ++b) {
                Add(dstTot16, dstTot16, ubCurBatch[b * 16U], 16ULL, rReps, rpAcc);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            return;
        }
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < curRows; ++r) {
            LocalTensor<float> curSrc = ubCurBatch[r * 17U * 16U];
            Adds(ubLvl1, curSrc, 0.0f, 16);
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t b = 1U; b < 16U; ++b) {
                Add(ubLvl1, ubLvl1, curSrc[b * 16U], 16);
                PipeBarrier<PIPE_V>();
            }
            Add(dstTot16[r * 16U], curSrc[256], ubLvl1, 16);
            PipeBarrier<PIPE_V>();
        }
        return;
    }

    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < curRows; ++r) {
        LocalTensor<float> curSrc = ubCurBatch[r * fullBlk * 16U];
        Adds(ubLvl0, curSrc, 0.0f, 16);
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (uint32_t b = 1U; b < fullBlk; ++b) {
            Add(ubLvl0, ubLvl0, curSrc[b * 16U], 16);
            PipeBarrier<PIPE_V>();
        }
        Add(dstTot16[r * 16U], ubRemBatch[r * 16U], ubLvl0, 16);
        PipeBarrier<PIPE_V>();
    }
}

// Barrier-pipelined 16-lane fold to scalar (ubWork >= 1024 floats)
__aicore__ inline void FastFoldTot16ToScalarF32(LocalTensor<float>& dstOut1F, LocalTensor<float>& ubTot16,
                                                LocalTensor<float>& ubWork, uint32_t count)
{
    LocalTensor<float> uBase = ubWork[0];
    LocalTensor<float> c0All = ubWork[512];
    LocalTensor<float> c1All = ubWork[640];
    LocalTensor<float> c2All = ubWork[768];
    LocalTensor<float> c3All = ubWork[896];

    #pragma clang loop unroll(disable)
    for (uint32_t off = 0U; off < count; off += 32U) {
        const uint32_t subCnt = ((count - off) < 32U) ? (count - off) : 32U;
        const uint32_t kAln16 = CeilAlignU32(subCnt, 16U);
        if (kAln16 > subCnt) {
            Duplicate<float>(ubTot16[(off + subCnt) * 16U], 0.0f, (kAln16 - subCnt) * 16U);
            PipeBarrier<PIPE_V>();
        }
        uint64_t rsvdCnt = 0ULL;
        GatherMaskParams gm1{1U, static_cast<uint16_t>(kAln16 >> 2U), 8U, 0U};
        LocalTensor<float> srcSub = ubTot16[off * 16U];
        for (uint32_t p = 0U; p < 4U; ++p) {
            LocalTensor<float> uSub = uBase[p * (kAln16 << 2U)];
            GatherMask(uSub, srcSub, static_cast<uint8_t>(3U + p), false, 0U, gm1, rsvdCnt);
        }
        PipeBarrier<PIPE_V>();

        GatherMaskParams gm2{1U, static_cast<uint16_t>(kAln16 >> 4U), 8U, 0U};
        for (uint32_t p = 0U; p < 4U; ++p) {
            LocalTensor<float> uSub = uBase[p * (kAln16 << 2U)];
            const uint32_t dOff = p * kAln16;
            LocalTensor<float> d0 = c0All[dOff];
            LocalTensor<float> d1 = c1All[dOff];
            LocalTensor<float> d2 = c2All[dOff];
            LocalTensor<float> d3 = c3All[dOff];
            GatherMask(d0, uSub, static_cast<uint8_t>(3U), false, 0U, gm2, rsvdCnt);
            GatherMask(d1, uSub, static_cast<uint8_t>(4U), false, 0U, gm2, rsvdCnt);
            GatherMask(d2, uSub, static_cast<uint8_t>(5U), false, 0U, gm2, rsvdCnt);
            GatherMask(d3, uSub, static_cast<uint8_t>(6U), false, 0U, gm2, rsvdCnt);
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        const uint32_t qCnt = kAln16 << 2U;
        Add(c0All, c0All, c1All, qCnt);
        PipeBarrier<PIPE_V>();
        Add(c0All, c0All, c2All, qCnt);
        PipeBarrier<PIPE_V>();
        Add(c0All, c0All, c3All, qCnt);
        PipeBarrier<PIPE_V>();

        Add(c0All, c0All, c0All[kAln16], kAln16);
        PipeBarrier<PIPE_V>();
        Add(c0All, c0All, c0All[kAln16 * 2U], kAln16);
        PipeBarrier<PIPE_V>();
        LocalTensor<float> dstSub = dstOut1F[off];
        Add(dstSub, c0All, c0All[kAln16 * 3U], kAln16);
        PipeBarrier<PIPE_V>();
    }
}

// Vectorized O(log P + log R) gather-index table builder for 1 <= N <= 256, gatherPitch = CeilAlign(N, 64)
__aicore__ inline void BuildDirectGatherTable(LocalTensor<uint32_t>& ubGatherIdxU32,
                                              uint32_t maxRows, uint32_t N, uint32_t gatherPitch,
                                              uint32_t sentinelByteOff)
{
    LocalTensor<int32_t> ubIdx = ubGatherIdxU32.ReinterpretCast<int32_t>();
    constexpr int32_t kLargeMark = 0x01000000;
    if (N >= 8U) {
        LocalTensor<uint64_t> ubIdx64 = ubGatherIdxU32.ReinterpretCast<uint64_t>();
        ubIdx64.SetValue(0U, (1ULL << 34U) | 0ULL);
        ubIdx64.SetValue(1U, (3ULL << 34U) | 8ULL);
        ubIdx64.SetValue(2U, (5ULL << 34U) | 16ULL);
        ubIdx64.SetValue(3U, (7ULL << 34U) | 24ULL);
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 8U; ++i) {
            ubIdx.SetValue(i, (i < N) ? static_cast<int32_t>(i * 4U) : kLargeMark);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    if (N <= 8U) {
        Duplicate<int32_t>(ubIdx[8], kLargeMark, gatherPitch - 8U);
        PipeBarrier<PIPE_V>();
    } else {
        const uint32_t nAln8 = CeilAlignU32(N, 8U);
        uint32_t built = 8U;
        #pragma clang loop unroll(disable)
        while (built < nAln8) {
            const uint32_t cStep = ((nAln8 - built) < built) ? (nAln8 - built) : built;
            Adds<int32_t>(ubIdx[built], ubIdx[0], static_cast<int32_t>(built * 4U), cStep);
            PipeBarrier<PIPE_V>();
            built += cStep;
        }
        const uint32_t tailKeep = N & 7U;
        if (tailKeep > 0U) {
            uint64_t tailMask[2] = {0xFFULL & ~((1ULL << tailKeep) - 1ULL), 0ULL};
            LocalTensor<int32_t> ubTailBlk = ubIdx[N & ~7U];
            Duplicate<int32_t>(ubTailBlk, kLargeMark, tailMask, 1U, 1U, 8U);
            set_vector_mask(~0ULL, ~0ULL);
        }
        if (gatherPitch > nAln8) {
            Duplicate<int32_t>(ubIdx[nAln8], kLargeMark, gatherPitch - nAln8);
        }
        if (tailKeep > 0U || gatherPitch > nAln8) {
            PipeBarrier<PIPE_V>();
        }
    }

    uint32_t rBuilt = 1U;
    #pragma clang loop unroll(disable)
    while (rBuilt < maxRows) {
        const uint32_t rStep = ((maxRows - rBuilt) < rBuilt) ? (maxRows - rBuilt) : rBuilt;
        Adds<int32_t>(ubIdx[rBuilt * gatherPitch], ubIdx[0],
                      static_cast<int32_t>(rBuilt * N * 4U), rStep * gatherPitch);
        PipeBarrier<PIPE_V>();
        rBuilt += rStep;
    }

    Mins<int32_t>(ubIdx, ubIdx, static_cast<int32_t>(sentinelByteOff), maxRows * gatherPitch);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void BuildMiniGatherTableCompact(LocalTensor<uint32_t>& ubGatherIdx,
                                                   uint32_t maxRows, uint32_t N, uint32_t miniPitch,
                                                   uint32_t blkSumStart, uint32_t sentinelByteOff)
{
    Duplicate<uint32_t>(ubGatherIdx, sentinelByteOff, maxRows * miniPitch);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < maxRows; ++r) {
        const uint32_t L = r * N;
        const uint32_t R = L + N;
        uint32_t dstPos = r * miniPitch;
        if (N < 16U) {
            for (uint32_t i = L; i < R; ++i) {
                ubGatherIdx.SetValue(dstPos++, i * 4U);
            }
        } else {
            const uint32_t firstFullBlk = (L + 7U) >> 3U;
            const uint32_t headEnd = firstFullBlk << 3U;
            const uint32_t endFullBlk = R >> 3U;
            const uint32_t tailStart = endFullBlk << 3U;
            for (uint32_t i = L; i < headEnd; ++i) {
                ubGatherIdx.SetValue(dstPos++, i * 4U);
            }
            for (uint32_t b = firstFullBlk; b < endFullBlk; ++b) {
                ubGatherIdx.SetValue(dstPos++, (blkSumStart + b) * 4U);
            }
            for (uint32_t i = tailStart; i < R; ++i) {
                ubGatherIdx.SetValue(dstPos++, i * 4U);
            }
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void Issue1DLoad3HalfCompact(LocalTensor<half>& ubA, LocalTensor<half>& ubB, LocalTensor<half>& ubC,
                                               const GlobalTensor<half>& gm0, const GlobalTensor<half>& gm1,
                                               const GlobalTensor<half>& gm2,
                                               uint64_t elemOff, uint32_t cnt, bool aligned32B, uint32_t slot)
{
    if (aligned32B) {
        DataCopy(ubA, gm0[elemOff], cnt);
        DataCopy(ubB, gm1[elemOff], cnt);
        DataCopy(ubC, gm2[elemOff], cnt);
    } else {
        DataCopyExtParams cp{1U, cnt * 2U, 0U, 0U, 0U};
        DataCopyPadExtParams<half> pp{false, 0U, 0U, static_cast<half>(0)};
        DataCopyPad(ubA, gm0[elemOff], cp, pp);
        DataCopyPad(ubB, gm1[elemOff], cp, pp);
        DataCopyPad(ubC, gm2[elemOff], cp, pp);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

__aicore__ inline void ReduceRowF32ShortCompact(LocalTensor<float>& dstSlot, LocalTensor<float>& srcF,
                                                LocalTensor<float>& tmpF, uint32_t count)
{
    if (count <= 64U) {
        WholeReduceSum<float>(dstSlot, srcF, static_cast<int32_t>(count), 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    const uint32_t f0 = count >> 6U;
    const uint32_t r0 = count & 63U;
    BlockReduceSum<float>(tmpF, srcF, static_cast<int32_t>(f0), 64, 1, 1, 8);
    uint32_t curCnt = f0 * 8U;
    if (r0 > 0U) {
        WholeReduceSum<float>(tmpF[curCnt], srcF[f0 * 64U], static_cast<int32_t>(r0), 1, 1, 1, 8);
        ++curCnt;
    }
    PipeBarrier<PIPE_V>();

    bool inA = true;
    #pragma clang loop unroll(disable)
    while (curCnt > 64U) {
        LocalTensor<float> cSrc = inA ? tmpF : tmpF[1024];
        LocalTensor<float> cDst = inA ? tmpF[1024] : tmpF;
        const uint32_t f1 = curCnt >> 6U;
        const uint32_t r1 = curCnt & 63U;
        BlockReduceSum<float>(cDst, cSrc, static_cast<int32_t>(f1), 64, 1, 1, 8);
        uint32_t nextCnt = f1 * 8U;
        if (r1 > 0U) {
            WholeReduceSum<float>(cDst[nextCnt], cSrc[f1 * 64U], static_cast<int32_t>(r1), 1, 1, 1, 8);
            ++nextCnt;
        }
        PipeBarrier<PIPE_V>();
        curCnt = nextCnt;
        inA = !inA;
    }
    LocalTensor<float> finalSrc = inA ? tmpF : tmpF[1024];
    WholeReduceSum<float>(dstSlot, finalSrc, static_cast<int32_t>(curCnt), 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
}

// Batch FP32 row reduction for rowPitch in {512, 1024, 1536, 2048, 2560, 3072, 3584, 4096}
__aicore__ inline void BatchReduceRows512Multiple(LocalTensor<float>& dstRowSums,
                                                  LocalTensor<float>& srcF,
                                                  LocalTensor<float>& tmpF,
                                                  uint32_t rows, uint32_t rowPitch)
{
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    const uint32_t reps1 = rows * (rowPitch >> 6U);
    BlockReduceSum<float, false>(tmpF, srcF, static_cast<int32_t>(reps1), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    if (rowPitch == 512U) {
        WholeReduceSum<float, false>(dstRowSums, tmpF, 64, static_cast<int32_t>(rows), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    const uint32_t reps2 = rows * (rowPitch >> 9U);
    BlockReduceSum<float, false>(tmpF[1024], tmpF, static_cast<int32_t>(reps2), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    const uint32_t colReduced2 = rowPitch >> 6U;
    if (colReduced2 < 64U) {
        set_vector_mask(0ULL, (1ULL << colReduced2) - 1ULL);
    }
    WholeReduceSum<float, false>(dstRowSums, tmpF[1024], 64,
                                 static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(colReduced2 >> 3U));
    PipeBarrier<PIPE_V>();
    if (colReduced2 < 64U) {
        set_vector_mask(~0ULL, ~0ULL);
    }
}

// =============================================================================
// 1. CMG_TPL_ROW_SMALL (AIV_ONLY, BlockDim=8 early-exit)
// =============================================================================
// Cold fallbacks for CMG_TPL_ROW_SMALL (isolated out-of-line so hot entry stays < 2.5 KiB for L1I)
static __aicore__ __attribute__((noinline)) void RunRowSmall1CF32Fallback(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr, GM_ADDR out0Addr, GM_ADDR out1Addr,
    GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ConfusionMulGradTilingData, td, tiling);
    const uint32_t M = td.mDim;
    const uint32_t N = td.nDim;
    const uint32_t rowPitch = td.param0;
    const uint32_t rowsPerTile = td.param1;
    const bool direct1D = (N == rowPitch);
    constexpr uint32_t ALIGN_E = 8U;

    GlobalTensor<float> gm0, gm1, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));

    LocalTensor<float> ubA(TPosition::VECCALC, 0U * UB_SLOT_F32_BYTES, 4480);
    LocalTensor<float> ubB(TPosition::VECCALC, 1U * UB_SLOT_F32_BYTES, 4480);
    LocalTensor<float> ubC(TPosition::VECCALC, 2U * UB_SLOT_F32_BYTES, 4480);
    constexpr uint32_t T_BASE = 3U * UB_SLOT_F32_BYTES;
    LocalTensor<float> ubTot16(TPosition::VECCALC, T_BASE + 0U, UB_OUT1_F32_BATCH * 16U);
    LocalTensor<float> ubWork(TPosition::VECCALC, T_BASE + 8192U, 1536);
    LocalTensor<float> ubOut1F(TPosition::VECCALC, T_BASE + 14336U, 128);
    LocalTensor<float> ubLvl0(TPosition::VECCALC, T_BASE + 15872U, 16);
    LocalTensor<float> ubLvl1(TPosition::VECCALC, T_BASE + 15936U, 16);
    LocalTensor<float> ubZero16(TPosition::VECCALC, T_BASE + 16000U, 16);
    LocalTensor<float> ubCurBatch(TPosition::VECCALC, T_BASE + 16384U, UB_OUT1_F32_BATCH * 16U);
    LocalTensor<float> ubLvl0Batch(TPosition::VECCALC, T_BASE + 24832U, UB_OUT1_F32_BATCH * 16U);

    const uint32_t rowPitch32 = CeilAlignU32(N, ALIGN_E);
    const uint32_t dstGapBlocks = ((rowPitch - rowPitch32) * 4U) >> 5U;
    const uint8_t rightPadElems = static_cast<uint8_t>(rowPitch32 - N);
    const bool padTailBC = !direct1D;
    const bool needF32PreZero = (rowPitch > rowPitch32);
    const uint32_t r0Count = (rowsPerTile < M) ? rowsPerTile : M;

    if (!needF32PreZero) {
        IssueRowLoad<float>(ubA, ubB, ubC, gm0, gm1, gm2, 0ULL, r0Count, N,
                            direct1D, padTailBC, dstGapBlocks, rightPadElems, 0U);
        UltraFastInitVecState();
        if (N > 128U) {
            Duplicate<float>(ubZero16, 0.0f, 16);
        }
    } else {
        if (r0Count == 1U && dstGapBlocks == 0U) {
            Load1D<float>(ubA, gm0[0], N, false, false);
        } else {
            Load2D<float>(ubA, gm0[0], r0Count, N, 0U, dstGapBlocks, rightPadElems, false);
        }
        UltraFastInitVecState();
        const uint32_t clrCnt = r0Count * rowPitch;
        Duplicate<float>(ubB, 0.0f, clrCnt);
        Duplicate<float>(ubC, 0.0f, clrCnt);
        if (N > 128U) {
            Duplicate<float>(ubZero16, 0.0f, 16);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if (r0Count == 1U && dstGapBlocks == 0U) {
            Load1D<float>(ubB, gm1[0], N, false, true);
            Load1D<float>(ubC, gm2[0], N, false, true);
        } else {
            Load2D<float>(ubB, gm1[0], r0Count, N, 0U, dstGapBlocks, rightPadElems, true);
            Load2D<float>(ubC, gm2[0], r0Count, N, 0U, dstGapBlocks, rightPadElems, true);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (uint32_t rOff = 0U; rOff < M; rOff += rowsPerTile) {
        const uint32_t curRows = (rOff + rowsPerTile <= M) ? rowsPerTile : (M - rOff);
        if (rOff > 0U) {
            IssueRowLoad<float>(ubA, ubB, ubC, gm0, gm1, gm2,
                                static_cast<uint64_t>(rOff) * static_cast<uint64_t>(N),
                                curRows, N, direct1D, padTailBC, dstGapBlocks, rightPadElems, 0U);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t vecCnt = curRows * rowPitch;
        Mul(ubA, ubA, ubB, vecCnt);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Mul(ubC, ubB, ubC, vecCnt);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        {
            const uint64_t elemOff = static_cast<uint64_t>(rOff) * static_cast<uint64_t>(N);
            if (direct1D) {
                DataCopy(gmOut0[elemOff], ubA, curRows * N);
            } else if (curRows == 1U) {
                Store1D<float>(gmOut0[elemOff], ubA, N, false);
            } else {
                Store2D<float>(gmOut0[elemOff], ubA, curRows, N, dstGapBlocks, 0U);
            }
        }
        PipeBarrier<PIPE_V>();

        if (N <= 64U) {
            WholeReduceSum<float>(ubOut1F, ubC, static_cast<int32_t>(rowPitch),
                                  static_cast<int32_t>(curRows), 1, 1, static_cast<int32_t>(rowPitch >> 3U));
            PipeBarrier<PIPE_V>();
        } else if (N <= 128U) {
            BatchReduceRows64(ubOut1F, ubC, ubWork, curRows, rowPitch);
        } else if (curRows > 1U && N <= 4096U && (rowPitch >> 3U) <= 255U) {
            AtenRadix16BatchShortRowsTo16Lanes(ubTot16, ubC, curRows, rowPitch, N,
                                               ubCurBatch, ubLvl0Batch, ubZero16);
            FastFoldTot16ToScalarF32(ubOut1F, ubTot16, ubWork, curRows);
        } else {
            AtenRadix16LeafPhaseF32(ubC, curRows, rowPitch, N, ubCurBatch, ubLvl0Batch, ubZero16);
            AtenRadix16CombinePhaseF32(ubTot16, curRows, N, ubCurBatch, ubLvl0Batch, ubLvl0, ubLvl1);
            FastFoldTot16ToScalarF32(ubOut1F, ubTot16, ubWork, curRows);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        Store1D<float>(gmOut1[rOff], ubOut1F, curRows, ((rOff & 7U) == 0U));

        if (rOff + rowsPerTile < M) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

static __aicore__ __attribute__((noinline)) void RunRowSmall1CHalfFallback(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr, GM_ADDR out0Addr, GM_ADDR out1Addr,
    GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ConfusionMulGradTilingData, td, tiling);
    const uint32_t M = td.mDim;
    const uint32_t N = td.nDim;
    const uint32_t flags = UnpackFlags(td.meta);
    const uint32_t rowPitch = td.param0;
    const uint32_t rowsPerTile = td.param1;
    const bool useBatch64 = ((flags & 2U) != 0U);
    const bool direct1D = (N == rowPitch);
    constexpr uint32_t ALIGN_E = 16U;

    GlobalTensor<half> gm0, gm1, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

    constexpr uint32_t UB_SM_F16_BYTES = 16640U;
    const bool useBatch512Mul = direct1D && !useBatch64 && ((rowPitch & 511U) == 0U) && (rowPitch <= 4096U);

    LocalTensor<half> ubAH(TPosition::VECCALC, 0U * UB_SM_F16_BYTES, 8320);
    LocalTensor<half> ubBH(TPosition::VECCALC, 1U * UB_SM_F16_BYTES, 8320);
    LocalTensor<half> ubCH(TPosition::VECCALC, 2U * UB_SM_F16_BYTES, 8320);
    LocalTensor<half> ubOutH(TPosition::VECCALC, 3U * UB_SM_F16_BYTES + 128U, 8320);
    constexpr uint32_t BASE_F32 = 4U * UB_SM_F16_BYTES + 384U;
    LocalTensor<float> ubAccF(TPosition::VECCALC, BASE_F32, 8256);
    constexpr uint32_t TAIL_BASE = 100352U;
    LocalTensor<float> ubOut1Pair(TPosition::VECCALC, TAIL_BASE, 512);
    LocalTensor<float> ubOut1F(TPosition::VECCALC, TAIL_BASE + 2048U, 256);
    LocalTensor<half> ubOut1H(TPosition::VECCALC, TAIL_BASE + 3072U, 256);
    LocalTensor<float> ubTmp(TPosition::VECCALC, TAIL_BASE + 3584U, 2048);

    const uint32_t rowPitch32 = CeilAlignU32(N, ALIGN_E);
    const uint32_t dstGapBlocks = ((rowPitch - rowPitch32) * 2U) >> 5U;
    const uint8_t rightPadElems = static_cast<uint8_t>(rowPitch32 - N);
    const bool needPreZero = useBatch64 && (rowPitch > rowPitch32);

    if (M <= rowsPerTile) {
        const uint32_t totalCnt = M * N;
        const uint32_t vecCnt = M * rowPitch;
        if (direct1D) {
            DataCopy(ubAH, gm0, totalCnt);
            DataCopy(ubBH, gm1, totalCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(ubCH, gm2, totalCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            UltraFastInitVecState();
            Duplicate<float>(ubAccF, 0.0f, totalCnt);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(ubOutH, ubAH, ubBH, totalCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmOut0, ubOutH, totalCnt);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            PipeBarrier<PIPE_V>();
            MulAddDst(ubAccF, ubBH, ubCH, static_cast<int32_t>(totalCnt));
            PipeBarrier<PIPE_V>();
        } else {
            if (!needPreZero) {
                if (M == 1U && dstGapBlocks == 0U) {
                    Load1D<half>(ubAH, gm0, N, false, false);
                    Load1D<half>(ubBH, gm1, N, false, useBatch64);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Load1D<half>(ubCH, gm2, N, false, useBatch64);
                } else {
                    Load2D<half>(ubAH, gm0, M, N, 0U, dstGapBlocks, 0U, false);
                    Load2D<half>(ubBH, gm1, M, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Load2D<half>(ubCH, gm2, M, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                UltraFastInitVecState();
                Duplicate<float>(ubAccF, 0.0f, vecCnt);
            } else {
                UltraFastInitVecState();
                Duplicate<float>(ubAccF, 0.0f, vecCnt);
                Duplicate<half>(ubBH, static_cast<half>(0.0f), vecCnt);
                Duplicate<half>(ubCH, static_cast<half>(0.0f), vecCnt);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                if (M == 1U && dstGapBlocks == 0U) {
                    Load1D<half>(ubAH, gm0, N, false, false);
                    Load1D<half>(ubBH, gm1, N, false, useBatch64);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Load1D<half>(ubCH, gm2, N, false, useBatch64);
                } else {
                    Load2D<half>(ubAH, gm0, M, N, 0U, dstGapBlocks, 0U, false);
                    Load2D<half>(ubBH, gm1, M, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Load2D<half>(ubCH, gm2, M, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(ubOutH, ubAH, ubBH, vecCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (M == 1U && dstGapBlocks == 0U) {
                Store1D<half>(gmOut0, ubOutH, N, false);
            } else {
                Store2D<half>(gmOut0, ubOutH, M, N, dstGapBlocks, 0U);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            PipeBarrier<PIPE_V>();
            MulAddDst(ubAccF, ubBH, ubCH, static_cast<int32_t>(vecCnt));
            PipeBarrier<PIPE_V>();
        }

        if (useBatch64) {
            BatchReduceRows64(ubOut1F, ubAccF, ubTmp, M, rowPitch);
        } else if (useBatch512Mul) {
            BatchReduceRows512Multiple(ubOut1F, ubAccF, ubTmp, M, rowPitch);
        } else {
            for (uint32_t r = 0U; r < M; ++r) {
                LocalTensor<float> dstS = ubOut1Pair[r * 2U];
                LocalTensor<float> srcS = ubAccF[r * rowPitch];
                ReduceSumF32ToSlot(dstS, srcS, ubTmp, N);
            }
            CompactEvenSlotsF32(ubOut1F, ubOut1Pair, M);
        }
        Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, M);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        Store1D<half>(gmOut1, ubOut1H, M, ((M & 15U) == 0U));
        PipeBarrier<PIPE_ALL>();
        return;
    }

    for (uint32_t rOff = 0U; rOff < M; rOff += rowsPerTile) {
        const uint32_t curRows = (rOff + rowsPerTile <= M) ? rowsPerTile : (M - rOff);
        const uint32_t curElems = curRows * N;
        const uint32_t vecCnt = curRows * rowPitch;
        const uint64_t elemOff = static_cast<uint64_t>(rOff) * static_cast<uint64_t>(N);

        if (direct1D) {
            DataCopy(ubAH, gm0[elemOff], curElems);
            DataCopy(ubBH, gm1[elemOff], curElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(ubCH, gm2[elemOff], curElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (rOff == 0U) {
                UltraFastInitVecState();
            }
            Duplicate<float>(ubAccF, 0.0f, curElems);
        } else {
            if (rOff == 0U) {
                UltraFastInitVecState();
                if (needPreZero) {
                    Duplicate<half>(ubBH, static_cast<half>(0.0f), vecCnt);
                    Duplicate<half>(ubCH, static_cast<half>(0.0f), vecCnt);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
            }
            Duplicate<float>(ubAccF, 0.0f, vecCnt);
            if (curRows == 1U && dstGapBlocks == 0U) {
                Load1D<half>(ubAH, gm0[elemOff], N, false, false);
                Load1D<half>(ubBH, gm1[elemOff], N, false, useBatch64);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Load1D<half>(ubCH, gm2[elemOff], N, false, useBatch64);
            } else {
                Load2D<half>(ubAH, gm0[elemOff], curRows, N, 0U, dstGapBlocks, 0U, false);
                Load2D<half>(ubBH, gm1[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Load2D<half>(ubCH, gm2[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (direct1D) {
            Mul(ubOutH, ubAH, ubBH, curElems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmOut0[elemOff], ubOutH, curElems);
        } else {
            Mul(ubOutH, ubAH, ubBH, vecCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (curRows == 1U && dstGapBlocks == 0U) {
                Store1D<half>(gmOut0[elemOff], ubOutH, N, false);
            } else {
                Store2D<half>(gmOut0[elemOff], ubOutH, curRows, N, dstGapBlocks, 0U);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        if (direct1D) {
            MulAddDst(ubAccF, ubBH, ubCH, static_cast<int32_t>(curElems));
        } else {
            MulAddDst(ubAccF, ubBH, ubCH, static_cast<int32_t>(vecCnt));
        }
        PipeBarrier<PIPE_V>();

        if (useBatch64) {
            BatchReduceRows64(ubOut1F, ubAccF, ubTmp, curRows, rowPitch);
        } else if (useBatch512Mul) {
            BatchReduceRows512Multiple(ubOut1F, ubAccF, ubTmp, curRows, rowPitch);
        } else {
            for (uint32_t r = 0U; r < curRows; ++r) {
                LocalTensor<float> dstS = ubOut1Pair[r * 2U];
                LocalTensor<float> srcS = ubAccF[r * rowPitch];
                ReduceSumF32ToSlot(dstS, srcS, ubTmp, N);
            }
            CompactEvenSlotsF32(ubOut1F, ubOut1Pair, curRows);
        }
        Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, curRows);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        Store1D<half>(gmOut1[rOff], ubOut1H, curRows, ((rOff & 15U) == 0U));

        if (rOff + rowsPerTile < M) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void RunRowSmall1C(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
                                     GM_ADDR out0Addr, GM_ADDR out1Addr,
                                     GM_ADDR tiling)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(ConfusionMulGradTilingData, tdPtr, tiling);
    const uint32_t meta = tdPtr->meta;

    if constexpr (sizeof(T) == 4U) {
        if ((meta & (32U << 8U)) != 0U) {
            const uint32_t totalCnt = tdPtr->param2;
            GlobalTensor<float> gm0, gm1, gm2, gmOut0, gmOut1;
            gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
            gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
            gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
            gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
            gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));

            LocalTensor<float> ubA(TPosition::VECCALC, 0U * UB_SLOT_F32_BYTES, 4480);
            LocalTensor<float> ubB(TPosition::VECCALC, 1U * UB_SLOT_F32_BYTES, 4480);
            LocalTensor<float> ubC(TPosition::VECCALC, 2U * UB_SLOT_F32_BYTES, 4480);
            LocalTensor<float> ubOut1F(TPosition::VECCALC, 3U * UB_SLOT_F32_BYTES + 14336U, 128);

            DataCopy(ubB, gm1, totalCnt);
            DataCopy(ubA, gm0, totalCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(ubC, gm2, totalCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            UltraFastInitVecState();

            const uint32_t M = tdPtr->mDim;
            const uint32_t N = tdPtr->nDim;
            BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            const uint8_t mulReps = static_cast<uint8_t>((totalCnt + 63U) >> 6U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul<float, false>(ubA, ubA, ubB, 64ULL, mulReps, rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmOut0, ubA, totalCnt);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Mul<float, false>(ubC, ubB, ubC, 64ULL, mulReps, rp8);
            PipeBarrier<PIPE_V>();
            if (N < 64U) {
                set_vector_mask(0ULL, (1ULL << N) - 1ULL);
            }
            WholeReduceSum<float, false>(ubOut1F, ubC, 64, static_cast<int32_t>(M),
                                         1, 1, static_cast<int32_t>(N >> 3U));
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyExtParams stO1{1U, static_cast<uint32_t>(M << 2U), 0U, 0U, 0U};
            DataCopyPad(gmOut1, ubOut1F, stO1);
            return;
        }
        RunRowSmall1CF32Fallback(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, tiling);
    } else {
        if ((meta & (64U << 8U)) != 0U) {
            const uint32_t totalCnt = tdPtr->param2;
            // 1-core direct DataCopyPad (gm1 first) + MulAddDst<false> + constant-stride (N-1)/8 <float,false> fold
            GlobalTensor<half> gm0, gm1, gm2, gmOut0, gmOut1;
            gm0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in0Addr));
            gm1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
            gm2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in2Addr));
            gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
            gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

            LocalTensor<half> ubAH(TPosition::VECCALC, 0U, 4160);           // 0 mod 1536 (E)
            LocalTensor<half> ubBH(TPosition::VECCALC, 8448U, 4160);        // 768 mod 1536 (O)
            LocalTensor<half> ubCH(TPosition::VECCALC, 16896U, 4160);       // 0 mod 1536 (E)
            LocalTensor<half> ubOutH(TPosition::VECCALC, 25600U, 4160);     // 1024 mod 1536 (E)
            LocalTensor<float> ubProdF(TPosition::VECCALC, 34304U, 4160);   // 512 mod 1536 (E)
            LocalTensor<float> ubHeadMask64(TPosition::VECCALC, 51200U, 512);
            LocalTensor<float> ubTailMask64(TPosition::VECCALC, 53248U, 512);
            LocalTensor<float> ubAcc64(TPosition::VECCALC, 55296U, 2048);   // 0 mod 1536 (E)
            LocalTensor<float> ubTmp64(TPosition::VECCALC, 63744U, 2048);   // 768 mod 1536 (O)
            LocalTensor<float> ubSmOut1F(TPosition::VECCALC, 72192U, 256);
            LocalTensor<half> ubSmOut1H(TPosition::VECCALC, 73472U, 256);

            DataCopyExtParams cpIn{1U, static_cast<uint32_t>(totalCnt << 1U), 0U, 0U, 0U};
            DataCopyPadExtParams<half> ppIn{false, 0U, 0U, static_cast<half>(0)};
            DataCopyPad(ubBH, gm1, cpIn, ppIn);
            DataCopyPad(ubAH, gm0, cpIn, ppIn);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopyPad(ubCH, gm2, cpIn, ppIn);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            UltraFastInitVecState();
            const uint32_t M = tdPtr->mDim;
            const uint32_t N = tdPtr->nDim;
            Duplicate<float>(ubProdF, 0.0f, CeilAlignU32(totalCnt + 64U, 64U));
            Duplicate<float>(ubHeadMask64, 1.0f, 512);
            Duplicate<float>(ubTailMask64, 0.0f, 512);
            PipeBarrier<PIPE_V>();
            const uint32_t tailFull = N - 65U;
            uint64_t mHZero[2] = {0x7F3F1F0F07030100ULL, 0ULL};
            Duplicate<float>(ubHeadMask64, 0.0f, mHZero, 1U, 8U, 8U);
            if (tailFull > 0U) {
                uint64_t mTFull[2] = {(1ULL << tailFull) - 1ULL, 0ULL};
                Duplicate<float>(ubTailMask64, 1.0f, mTFull, 8U, 1U, 8U);
            }
            uint64_t mTOne[2] = {0xFF7F3F1F0F070301ULL, 0ULL};
            Duplicate<float>(ubTailMask64[tailFull], 1.0f, mTOne, 1U, 8U, 8U);
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);

            BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            const uint8_t stride8 = static_cast<uint8_t>((N - 1U) >> 3U);
            BinaryRepeatParams rpStr{1U, 1U, 1U, 8U, 8U, stride8};

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul<half, false>(ubOutH, ubAH, ubBH, 128ULL, static_cast<uint8_t>((totalCnt + 127U) >> 7U), rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(gmOut0, ubOutH, cpIn);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            MulAddDst(ubProdF, ubBH, ubCH, static_cast<int32_t>(totalCnt));
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);

            #pragma clang loop unroll(disable)
            for (uint32_t r0 = 0U; r0 < M; r0 += 8U) {
                const uint32_t gRows = (r0 + 8U <= M) ? 8U : (M - r0);
                const uint8_t gReps = static_cast<uint8_t>(gRows);
                const uint32_t srcBase = r0 * N;
                const uint32_t dstBase = r0 * 64U;
                Mul<float, false>(ubAcc64[dstBase], ubHeadMask64, ubProdF[srcBase], 64ULL, gReps, rpStr);
                Mul<float, false>(ubTmp64[dstBase], ubTailMask64, ubProdF[srcBase + 64U], 64ULL, gReps, rpStr);
            }
            PipeBarrier<PIPE_V>();
            Add<float, false>(ubAcc64, ubAcc64, ubTmp64, 64ULL, static_cast<uint8_t>(M), rp8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float, false>(ubTmp64, ubAcc64, static_cast<int32_t>(M), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float, false>(ubSmOut1F, ubTmp64, static_cast<int32_t>((M + 7U) >> 3U), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Cast<half, float, false>(ubSmOut1H, ubSmOut1F, RoundMode::CAST_NONE, 64ULL, 1U,
                                     UnaryRepeatParams{1U, 1U, 4U, 8U});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyExtParams cpOut1{1U, static_cast<uint32_t>(M << 1U), 0U, 0U, 0U};
            DataCopyPad(gmOut1, ubSmOut1H, cpOut1);
            return;
        }
        RunRowSmall1CHalfFallback(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, tiling);
    }
}

// Helper: load one tile for RunRowMulti<float> without MTE3_MTE2 coupling
__aicore__ inline void IssueRowMultiF32TileLoad(LocalTensor<float>& dstA, LocalTensor<float>& dstB,
                                                LocalTensor<float>& dstC,
                                                const GlobalTensor<float>& gm0, const GlobalTensor<float>& gm1Cur,
                                                const GlobalTensor<float>& gm2,
                                                uint64_t elemOff, uint32_t curRows, uint32_t N,
                                                bool direct1D, uint32_t dstGapBlocks, uint8_t rightPadElems,
                                                uint32_t slot)
{
    if (direct1D) {
        const uint32_t cnt = curRows * N;
        DataCopy(dstA, gm0[elemOff], cnt);
        DataCopy(dstB, gm1Cur[elemOff], cnt);
        DataCopy(dstC, gm2[elemOff], cnt);
    } else if (curRows == 1U) {
        Load1D<float>(dstA, gm0[elemOff], N, false, false);
        Load1D<float>(dstB, gm1Cur[elemOff], N, false, true);
        Load1D<float>(dstC, gm2[elemOff], N, false, true);
    } else {
        Load2D<float>(dstA, gm0[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, false);
        Load2D<float>(dstB, gm1Cur[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, true);
        Load2D<float>(dstC, gm2[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, true);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

// Out-of-line 6-arg zero-stack micro-kernel for FP16 512-multiple aligned multi-tile rows (keeps F16_1 < 11 KiB L1I)
static __aicore__ __attribute__((noinline)) void RunRowMultiHalf512Fast(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
    GM_ADDR out0Addr, GM_ADDR out1Addr,
    const ConfusionMulGradTilingData& td)
{
    const uint32_t usedCores = UnpackUsedCores(td.meta);
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t M = td.mDim;
    const uint32_t N = td.nDim;
    const uint32_t flags = UnpackFlags(td.meta);
    const uint32_t base = td.param0;
    const uint32_t extra = td.param1;
    const uint32_t rowsPerTile = UnpackParam3(td.meta);
    const bool alignedRowSplit = ((flags & 4U) != 0U);
    constexpr uint32_t ALIGN_E = 16U;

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
        const uint64_t baseBytes = static_cast<uint64_t>(base) * static_cast<uint64_t>(N) * 2ULL;
        if (extra > 0U && base >= 2U && ((baseBytes & 1048575ULL) == 0ULL)) {
            const uint32_t halfPairs = (usedCores - extra) >> 1U;
            const uint32_t hiEnd = extra + halfPairs;
            const uint32_t loEnd = hiEnd + halfPairs;
            if (blk < hiEnd) {
                rowStart = blk * (base + 1U);
                myRows = base + 1U;
            } else if (blk < loEnd) {
                rowStart = hiEnd * (base + 1U) + (blk - hiEnd) * (base - 1U);
                myRows = base - 1U;
            } else {
                rowStart = M - base;
                myRows = base;
            }
        } else {
            rowStart = blk * base + ((blk < extra) ? blk : extra);
            myRows = base + ((blk < extra) ? 1U : 0U);
        }
        if (myRows == 0U || rowStart >= M) {
            return;
        }
    }

    GlobalTensor<half> gm0, gm1, gm1Nc, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

    const uint32_t numTiles = (myRows + rowsPerTile - 1U) / rowsPerTile;
    const uint32_t r0Count = (rowsPerTile < myRows) ? rowsPerTile : myRows;
    const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
    const uint64_t inBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * 2ULL;
    const uint64_t tileBytes = static_cast<uint64_t>(rowsPerTile) * static_cast<uint64_t>(N) * 2ULL;
    const uint32_t pinTiles1 = ConfigureCmgL2Cache<half>(gm0, gm1, gm1Nc, gm2, gmOut0,
                                                         inBytes, usedCores, tileBytes, numTiles, true);
    if ((4ULL * inBytes >= 32ULL * 1024ULL * 1024ULL) && (4ULL * inBytes <= 80ULL * 1024ULL * 1024ULL)) {
        gm0.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm1.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm1Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm2.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    }
    const GlobalTensor<half>& gm1Init = (0U < pinTiles1) ? gm1 : gm1Nc;

    // 6-slot full DB (in-place curAH + MTE3_MTE2 decoupling) + 1-pass Cast+Cast+Mul + UltraFast (164.25 KiB)
    constexpr uint32_t ROW_F16_FAST_BATCH = 128U;
    constexpr uint32_t F512_STAGE_STRIDE = 50688U; // 33*1536 (0 mod 1536)
    constexpr uint32_t F512_A_OFF = 0U;            // 0 mod 1536 (BG 0..7)
    constexpr uint32_t F512_B_OFF = 16640U;        // 1280 mod 1536 (BG 8..15)
    constexpr uint32_t F512_C_OFF = 33792U;        // 0 mod 1536 (BG 0..7)
    LocalTensor<float> ubBF(TPosition::VECCALC, 101376U, 8192);      // 0 mod 1536 (BG 0..7, 32,768 B)
    LocalTensor<float> ubAF(TPosition::VECCALC, 134400U, 8192);      // 768 mod 1536 (BG 8..15, 32,768 B)
    LocalTensor<float> ubTmp1152(TPosition::VECCALC, 101376U, 1152); // reuses retired ubBF after Mul
    LocalTensor<float> ubFastO1F(TPosition::VECCALC, 167424U, 128);  // 512 B
    LocalTensor<half> ubFastO1H(TPosition::VECCALC, 167936U, 128);   // 256 B (ends 168,192 B < 187,424 B)

    {
        const uint32_t cnt0 = r0Count * N;
        LocalTensor<half> a0(TPosition::VECCALC, F512_A_OFF, 8192);
        LocalTensor<half> b0(TPosition::VECCALC, F512_B_OFF, 8192);
        LocalTensor<half> c0(TPosition::VECCALC, F512_C_OFF, 8192);
        DataCopy(a0, gm0[r0Off], cnt0);
        DataCopy(b0, gm1Init[r0Off], cnt0);
        DataCopy(c0, gm2[r0Off], cnt0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        UltraFastInitVecState();
        if (numTiles > 1U) {
            const uint32_t r1Off = rowsPerTile;
            const uint32_t r1Count = (r1Off + rowsPerTile <= myRows) ? rowsPerTile : (myRows - r1Off);
            const uint64_t r1ElemOff = static_cast<uint64_t>(rowStart + r1Off) * static_cast<uint64_t>(N);
            const uint32_t cnt1 = r1Count * N;
            LocalTensor<half> a1(TPosition::VECCALC, F512_STAGE_STRIDE + F512_A_OFF, 8192);
            LocalTensor<half> b1(TPosition::VECCALC, F512_STAGE_STRIDE + F512_B_OFF, 8192);
            LocalTensor<half> c1(TPosition::VECCALC, F512_STAGE_STRIDE + F512_C_OFF, 8192);
            DataCopy(a1, gm0[r1ElemOff], cnt1);
            DataCopy(b1, ((1U < pinTiles1) ? gm1 : gm1Nc)[r1ElemOff], cnt1);
            DataCopy(c1, gm2[r1ElemOff], cnt1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }

    BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
    UnaryRepeatParams urpCast{1U, 1U, 8U, 4U};
    uint32_t out1Cursor = 0U;
    uint32_t out1Flushed = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t s = t & 1U;
        const uint32_t sBase = s * F512_STAGE_STRIDE;
        const uint32_t rOff = t * rowsPerTile;
        const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);
        const uint32_t vecCnt = curRows * N;
        const uint8_t reps64 = static_cast<uint8_t>(vecCnt >> 6U);
        LocalTensor<half> curAH(TPosition::VECCALC, sBase + F512_A_OFF, 8192);
        LocalTensor<half> curBH(TPosition::VECCALC, sBase + F512_B_OFF, 8192);
        LocalTensor<half> curCH(TPosition::VECCALC, sBase + F512_C_OFF, 8192);

        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        Mul<half, false>(curAH, curAH, curBH, 128ULL, static_cast<uint8_t>(vecCnt >> 7U), rp8);
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
        Cast<float, half, false>(ubBF, curBH, RoundMode::CAST_NONE, 64ULL, reps64, urpCast);
        Cast<float, half, false>(ubAF, curCH, RoundMode::CAST_NONE, 64ULL, reps64, urpCast);
        if (t + 2U < numTiles) {
            SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
        }

        WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
        {
            const uint64_t elemOff = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
            DataCopy(gmOut0[elemOff], curAH, vecCnt);
        }
        if (t + 2U < numTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
            const uint32_t nt = t + 2U;
            const uint32_t nrOff = nt * rowsPerTile;
            const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
            const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
            const uint32_t nCnt = nCurRows * N;
            const GlobalTensor<half>& gm1Next = (nt < pinTiles1) ? gm1 : gm1Nc;
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
            DataCopy(curBH, gm1Next[nextOff], nCnt);
            DataCopy(curCH, gm2[nextOff], nCnt);
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
            DataCopy(curAH, gm0[nextOff], nCnt);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
        }

        PipeBarrier<PIPE_V>();
        Mul<float, false>(ubAF, ubBF, ubAF, 64ULL, reps64, rp8);
        PipeBarrier<PIPE_V>();
        LocalTensor<float> dstS = ubFastO1F[out1Cursor];
        BatchReduceRows512Multiple(dstS, ubAF, ubTmp1152, curRows, N);
        out1Cursor += curRows;

        const bool isLastTile = (t + 1U == numTiles);
        const uint32_t nextRows = isLastTile ? 0U
            : (((rOff + 2U * rowsPerTile) <= myRows) ? rowsPerTile : (myRows - (rOff + rowsPerTile)));
        if (isLastTile || (out1Cursor + nextRows > ROW_F16_FAST_BATCH)) {
            Cast(ubFastO1H, ubFastO1F, RoundMode::CAST_NONE, out1Cursor);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            Store1D<half>(gmOut1[rowStart + out1Flushed], ubFastO1H, out1Cursor,
                          (((rowStart + out1Flushed) & 15U) == 0U) && ((out1Cursor & 15U) == 0U));
            if (!isLastTile) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            }
            out1Flushed += out1Cursor;
            out1Cursor = 0U;
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

// =============================================================================
// 2. CMG_TPL_ROW_MULTI (AIV_ONLY): FP32 Radix-16 cascade / FP16 native Out0 & FP32 batch reduce
// =============================================================================
template <typename T>
__aicore__ inline void RunRowMulti(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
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
    const uint32_t flags = UnpackFlags(td.meta);
    const uint32_t base = td.param0;
    const uint32_t extra = td.param1;
    const uint32_t rowPitch = td.param2;
    const uint32_t rowsPerTile = UnpackParam3(td.meta);
    const bool useBatch64 = ((flags & 2U) != 0U);
    const bool alignedRowSplit = ((flags & 4U) != 0U);
    const bool use1DGather = ((flags & 8U) != 0U);
    if constexpr (sizeof(T) == 2U) {
        if (!use1DGather && !useBatch64 && (N == rowPitch) && ((rowPitch & 511U) == 0U) &&
            (rowPitch <= 4096U) && ((rowsPerTile * rowPitch) <= 8192U)) {
            RunRowMultiHalf512Fast(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, td);
            return;
        }
    }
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
        const uint64_t baseBytes = static_cast<uint64_t>(base) * static_cast<uint64_t>(N) *
                                   static_cast<uint64_t>(sizeof(T));
        if (extra > 0U && base >= 2U && ((baseBytes & 1048575ULL) == 0ULL)) {
            const uint32_t halfPairs = (usedCores - extra) >> 1U;
            const uint32_t hiEnd = extra + halfPairs;
            const uint32_t loEnd = hiEnd + halfPairs;
            if (blk < hiEnd) {
                rowStart = blk * (base + 1U);
                myRows = base + 1U;
            } else if (blk < loEnd) {
                rowStart = hiEnd * (base + 1U) + (blk - hiEnd) * (base - 1U);
                myRows = base - 1U;
            } else {
                rowStart = M - base;
                myRows = base;
            }
        } else {
            rowStart = blk * base + ((blk < extra) ? blk : extra);
            myRows = base + ((blk < extra) ? 1U : 0U);
        }
        if (myRows == 0U || rowStart >= M) {
            return;
        }
    }

    GlobalTensor<T> gm0, gm1, gm1Nc, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out1Addr));

    const uint32_t rowPitch32 = CeilAlignU32(N, ALIGN_E);
    const bool direct1D = (N == rowPitch);
    const uint8_t rightPadElems = static_cast<uint8_t>(rowPitch32 - N);
    const uint32_t numTiles = (myRows + rowsPerTile - 1U) / rowsPerTile;
    const uint32_t r0Count = (rowsPerTile < myRows) ? rowsPerTile : myRows;
    const uint64_t r0Off = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);

    const uint64_t inBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(sizeof(T));
    const uint64_t tileBytes = static_cast<uint64_t>(rowsPerTile) * static_cast<uint64_t>(N) *
                               static_cast<uint64_t>(sizeof(T));
    uint32_t pinTiles1 = ConfigureCmgL2Cache<T>(gm0, gm1, gm1Nc, gm2, gmOut0,
                                                inBytes, usedCores, tileBytes, numTiles, direct1D);
    if constexpr (sizeof(T) == 2U) {
        if ((4ULL * inBytes >= 32ULL * 1024ULL * 1024ULL) && (4ULL * inBytes <= 80ULL * 1024ULL * 1024ULL)) {
            // Mid-size FP16 (32..80 MiB, >=1/3 of 910B4 96 MiB L2): bypass L2 on read-once inputs so gmOut0 stays L2-resident!
            gm0.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            gm1.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            gm1Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            gm2.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        }
    }
    const GlobalTensor<T>& gm1Init = (0U < pinTiles1) ? gm1 : gm1Nc;

    if constexpr (sizeof(T) == 4U) {
        const bool canBatchRadix = (N <= 4096U) && ((rowPitch >> 3U) <= 255U);
        const uint32_t f32GapBlocks = (rowPitch - rowPitch32) >> 3U;

        // Multi-tile N-Stage MTE2 (3-Stage for aligned <=4352f tiles; 2-Stage 24KiB + 3-ring ubAO[3] <= 189,600 B)
        const bool use3Stage = direct1D && (rowsPerTile * rowPitch <= 4352U);
        const bool useAoRing3 = !use3Stage;
        const uint32_t numStages = use3Stage ? 3U : 2U;
        const uint32_t slotBytes = use3Stage ? 17664U : UB_BIG24_F32_BYTES;
        const uint32_t slotElems = use3Stage ? 4416U : 6208U;
        const uint32_t stageStride = useAoRing3 ? (2U * slotBytes) : (3U * slotBytes);
        const uint32_t aoBaseOff = 4U * UB_BIG24_F32_BYTES + 128U; // 99,456 B (BG 4 / BG 12 / BG 4)
        const uint32_t outOffset = use3Stage ? 159104U : aoBaseOff;
        const uint32_t outElems = use3Stage ? 4352U : 6208U;
        constexpr uint32_t out1Batch = 64U;
        constexpr uint32_t totBytes = out1Batch * 64U;
        const uint32_t tBase = use3Stage ? 176640U : 174080U;

        LocalTensor<float> ubTot16(TPosition::VECCALC, tBase + 0U, out1Batch * 16U);
        LocalTensor<float> ubOut1F(TPosition::VECCALC, tBase + totBytes, out1Batch);
        LocalTensor<float> ubZero16(TPosition::VECCALC, tBase + totBytes + 512U, 16);
        LocalTensor<float> ubLvl0(TPosition::VECCALC, tBase + totBytes + 576U, 16);
        LocalTensor<float> ubLvl1(TPosition::VECCALC, tBase + totBytes + 640U, 16);
        LocalTensor<float> ubCurBatch(TPosition::VECCALC, tBase + totBytes + 768U, out1Batch * 16U);
        LocalTensor<float> ubLvl0Batch(TPosition::VECCALC, tBase + 2U * totBytes + 768U, out1Batch * 16U);
        LocalTensor<float> ubWork(TPosition::VECCALC, tBase + totBytes + 768U, 1024);

        const uint32_t initStages = (numTiles < numStages) ? numTiles : numStages;
        {
            const uint32_t a0Off = useAoRing3 ? aoBaseOff : 0U;
            const uint32_t b0Off = useAoRing3 ? (0U * slotBytes) : (1U * slotBytes);
            const uint32_t c0Off = useAoRing3 ? (1U * slotBytes) : (2U * slotBytes);
            LocalTensor<float> a0(TPosition::VECCALC, a0Off, slotElems);
            LocalTensor<float> b0(TPosition::VECCALC, b0Off, slotElems);
            LocalTensor<float> c0(TPosition::VECCALC, c0Off, slotElems);
            IssueRowMultiF32TileLoad(a0, b0, c0, gm0, gm1Init, gm2, r0Off, r0Count, N,
                                     direct1D, f32GapBlocks, rightPadElems, 0U);
        }
        FastInitVecState();
        Duplicate<float>(ubZero16, 0.0f, 16);
        #pragma clang loop unroll(disable)
        for (uint32_t pt = 1U; pt < initStages; ++pt) {
            const uint32_t prOff = pt * rowsPerTile;
            const uint32_t pCurRows = (prOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - prOff);
            const uint64_t pElemOff = static_cast<uint64_t>(rowStart + prOff) * static_cast<uint64_t>(N);
            const uint32_t pBase = pt * stageStride;
            const uint32_t apOff = useAoRing3 ? (aoBaseOff + pt * slotBytes) : (pBase + 0U * slotBytes);
            const uint32_t bpOff = useAoRing3 ? (pBase + 0U * slotBytes) : (pBase + 1U * slotBytes);
            const uint32_t cpOff = useAoRing3 ? (pBase + 1U * slotBytes) : (pBase + 2U * slotBytes);
            LocalTensor<float> ap(TPosition::VECCALC, apOff, slotElems);
            LocalTensor<float> bp(TPosition::VECCALC, bpOff, slotElems);
            LocalTensor<float> cp(TPosition::VECCALC, cpOff, slotElems);
            IssueRowMultiF32TileLoad(ap, bp, cp, gm0, (pt < pinTiles1) ? gm1 : gm1Nc, gm2,
                                     pElemOff, pCurRows, N, direct1D, f32GapBlocks, rightPadElems, pt);
        }

        uint32_t out1Cursor = 0U;
        uint32_t out1Flushed = 0U;
        uint32_t s = 0U;
        uint32_t sBase = 0U;
        uint32_t k = 0U;
        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < numTiles; ++t) {
            const uint32_t rOff = t * rowsPerTile;
            const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);
            const uint32_t curAOff = useAoRing3 ? (aoBaseOff + k * slotBytes) : (sBase + 0U * slotBytes);
            const uint32_t curBOff = useAoRing3 ? (sBase + 0U * slotBytes) : (sBase + 1U * slotBytes);
            const uint32_t curCOff = useAoRing3 ? (sBase + 1U * slotBytes) : (sBase + 2U * slotBytes);
            const uint32_t curOutOff = useAoRing3 ? curAOff : outOffset;
            LocalTensor<float> curA(TPosition::VECCALC, curAOff, slotElems);
            LocalTensor<float> curB(TPosition::VECCALC, curBOff, slotElems);
            LocalTensor<float> curC(TPosition::VECCALC, curCOff, slotElems);
            LocalTensor<float> curOut(TPosition::VECCALC, curOutOff, outElems);

            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            if (!useAoRing3 && t > 0U) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            const uint32_t vecCnt = curRows * rowPitch;
            Mul(curOut, curA, curB, vecCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Mul(curC, curB, curC, vecCnt);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            {
                const uint64_t elemOff = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                if (direct1D) {
                    DataCopy(gmOut0[elemOff], curOut, curRows * N);
                } else if (curRows == 1U) {
                    Store1D<float>(gmOut0[elemOff], curOut, N, false);
                } else {
                    Store2D<float>(gmOut0[elemOff], curOut, curRows, N, f32GapBlocks, 0U);
                }
            }
            if (useAoRing3) {
                if (t + 3U < numTiles) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(k));
                }
            } else if (t + 1U < numTiles) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();

            LocalTensor<float> dstT16 = ubTot16[out1Cursor * 16U];
            const bool needCombine = !(curRows > 1U && canBatchRadix);
            if (!needCombine) {
                AtenRadix16BatchRowsCompact(dstT16, curC, curRows, rowPitch, N,
                                            ubCurBatch, ubLvl0Batch, ubZero16);
            } else {
                AtenRadix16LeafPhaseF32(curC, curRows, rowPitch, N, ubCurBatch, ubLvl0Batch, ubZero16);
            }
            if (t + numStages < numTiles) {
                const uint32_t nt = t + numStages;
                const uint32_t nrOff = nt * rowsPerTile;
                const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                const uint64_t nElemOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                const GlobalTensor<float>& gm1Next = (nt < pinTiles1) ? gm1 : gm1Nc;
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                if (useAoRing3) {
                    const uint32_t nk = (k == 0U) ? 2U : (k - 1U);
                    LocalTensor<float> nextAO(TPosition::VECCALC, aoBaseOff + nk * slotBytes, slotElems);
                    if (direct1D) {
                        const uint32_t nCnt = nCurRows * N;
                        DataCopy(curB, gm1Next[nElemOff], nCnt);
                        DataCopy(curC, gm2[nElemOff], nCnt);
                        if (nt >= 3U) {
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nk));
                        }
                        DataCopy(nextAO, gm0[nElemOff], nCnt);
                    } else if (nCurRows == 1U) {
                        Load1D<float>(curB, gm1Next[nElemOff], N, false, true);
                        Load1D<float>(curC, gm2[nElemOff], N, false, true);
                        if (nt >= 3U) {
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nk));
                        }
                        Load1D<float>(nextAO, gm0[nElemOff], N, false, false);
                    } else {
                        Load2D<float>(curB, gm1Next[nElemOff], nCurRows, N, 0U, f32GapBlocks, rightPadElems, true);
                        Load2D<float>(curC, gm2[nElemOff], nCurRows, N, 0U, f32GapBlocks, rightPadElems, true);
                        if (nt >= 3U) {
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nk));
                        }
                        Load2D<float>(nextAO, gm0[nElemOff], nCurRows, N, 0U, f32GapBlocks, rightPadElems, false);
                    }
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                } else {
                    IssueRowMultiF32TileLoad(curA, curB, curC, gm0, gm1Next, gm2,
                                             nElemOff, nCurRows, N, direct1D, f32GapBlocks, rightPadElems, s);
                }
            }
            if (needCombine) {
                AtenRadix16CombinePhaseF32(dstT16, curRows, N, ubCurBatch, ubLvl0Batch, ubLvl0, ubLvl1);
            }
            out1Cursor += curRows;

            const bool isLastTile = (t + 1U == numTiles);
            const uint32_t nextRows = isLastTile ? 0U
                : (((rOff + 2U * rowsPerTile) <= myRows) ? rowsPerTile : (myRows - (rOff + rowsPerTile)));
            if (isLastTile || (out1Cursor + nextRows > out1Batch)) {
                FastFoldTot16ToScalarF32(ubOut1F, ubTot16, ubWork, out1Cursor);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                Store1D<float>(gmOut1[rowStart + out1Flushed], ubOut1F, out1Cursor,
                               (((rowStart + out1Flushed) & 7U) == 0U) && ((out1Cursor & 7U) == 0U));
                if (!isLastTile) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                }
                out1Flushed += out1Cursor;
                out1Cursor = 0U;
            }

            ++s;
            sBase += stageStride;
            if (s == numStages) {
                s = 0U;
                sBase = 0U;
            }
            ++k;
            if (k == 3U) {
                k = 0U;
            }
        }
        PipeBarrier<PIPE_ALL>();
        return;
    } else {
        if (use1DGather) {
            if (((N & 7U) == 1U) && (N >= 65U) && (N <= 120U) &&
                (rowsPerTile <= 64U) && (rowsPerTile * N <= 7232U)) {
                // Single-pass 64-row Gather-free stride-(N-1)/8 + 0%-bank-conflict 1536B-aligned stages (175.1 KiB)
                constexpr uint32_t S14_SLOT_STRIDE = 15104U;   // 29*512 + 256 (7552 half: A=0, B=1280, C=1024 mod 1536)
                constexpr uint32_t S14_STAGE_STRIDE = 46080U;  // 30*1536 (0 mod 1536 -> BOTH stages 0% bank conflict with ubBFH/ubCFH!)
                constexpr uint32_t S14_A_OFF = 0U;
                constexpr uint32_t S14_B_OFF = 1U * S14_SLOT_STRIDE;
                constexpr uint32_t S14_C_OFF = 2U * S14_SLOT_STRIDE;
                LocalTensor<float> ubBFH(TPosition::VECCALC, 92160U, 7296);         // 0 mod 1536 (E, bank 0..7)
                LocalTensor<float> ubCFH(TPosition::VECCALC, 121600U, 7296);        // 256 mod 1536 (O, bank 8..15)
                LocalTensor<float> ubAcc64(TPosition::VECCALC, 151040U, 4096);      // 512 mod 1536 (E, bank 16..23)
                LocalTensor<float> ubHeadMask64(TPosition::VECCALC, 167680U, 512);  // 256 mod 1536 (O, bank 8..15)
                LocalTensor<float> ubTailMask64(TPosition::VECCALC, 169984U, 512);  // 1024 mod 1536 (E, bank 32..39)
                LocalTensor<float> ubOut1F(TPosition::VECCALC, 172032U, UB_OUT1_BATCH_ELEMS); // 2,048 B
                LocalTensor<half> ubOut1H(TPosition::VECCALC, 174080U, UB_OUT1_BATCH_ELEMS);  // 1,024 B (ends 175,104 B)

                {
                    const uint32_t r0Elems = r0Count * N;
                    const bool r0Aln = ((r0Off & 15ULL) == 0ULL) && ((r0Elems & 15U) == 0U);
                    LocalTensor<half> a0(TPosition::VECCALC, S14_A_OFF, 7296);
                    LocalTensor<half> b0(TPosition::VECCALC, S14_B_OFF, 7296);
                    LocalTensor<half> c0(TPosition::VECCALC, S14_C_OFF, 7296);
                    Issue1DLoad3HalfCompact(a0, b0, c0, gm0, gm1Init, gm2, r0Off, r0Elems, r0Aln, 0U);
                }
                UltraFastInitVecState();
                if (numTiles > 1U) {
                    const uint32_t r1Off = rowsPerTile;
                    const uint32_t r1Count = (r1Off + rowsPerTile <= myRows) ? rowsPerTile : (myRows - r1Off);
                    const uint64_t r1ElemOff = static_cast<uint64_t>(rowStart + r1Off) * static_cast<uint64_t>(N);
                    const uint32_t r1Elems = r1Count * N;
                    const bool r1Aln = ((r1ElemOff & 15ULL) == 0ULL) && ((r1Elems & 15U) == 0U);
                    LocalTensor<half> a1(TPosition::VECCALC, S14_STAGE_STRIDE + S14_A_OFF, 7296);
                    LocalTensor<half> b1(TPosition::VECCALC, S14_STAGE_STRIDE + S14_B_OFF, 7296);
                    LocalTensor<half> c1(TPosition::VECCALC, S14_STAGE_STRIDE + S14_C_OFF, 7296);
                    Issue1DLoad3HalfCompact(a1, b1, c1, gm0, (1U < pinTiles1) ? gm1 : gm1Nc, gm2,
                                            r1ElemOff, r1Elems, r1Aln, 1U);
                }
                Duplicate<float>(ubHeadMask64, 1.0f, 512);
                Duplicate<float>(ubTailMask64, 0.0f, 512);
                PipeBarrier<PIPE_V>();
                const uint32_t tailFull = N - 65U;
                uint64_t mHZero[2] = {0x7F3F1F0F07030100ULL, 0ULL};
                Duplicate<float>(ubHeadMask64, 0.0f, mHZero, 1U, 8U, 8U);
                if (tailFull > 0U) {
                    uint64_t mTFull[2] = {(1ULL << tailFull) - 1ULL, 0ULL};
                    Duplicate<float>(ubTailMask64, 1.0f, mTFull, 8U, 1U, 8U);
                }
                uint64_t mTOne[2] = {0xFF7F3F1F0F070301ULL, 0ULL};
                Duplicate<float>(ubTailMask64[tailFull], 1.0f, mTOne, 1U, 8U, 8U);
                BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
                UnaryRepeatParams urpCast{1U, 1U, 8U, 4U};
                const uint8_t stride8 = static_cast<uint8_t>((N - 1U) >> 3U);
                BinaryRepeatParams rpStr{1U, 1U, 1U, 8U, 8U, stride8};

                uint32_t out1Cursor = 0U;
                uint32_t out1Flushed = 0U;
                #pragma clang loop unroll(disable)
                for (uint32_t t = 0U; t < numTiles; ++t) {
                    const uint32_t s = t & 1U;
                    const uint32_t sBase = s * S14_STAGE_STRIDE;
                    const uint32_t rOff = t * rowsPerTile;
                    const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);
                    const uint32_t curElems = curRows * N;
                    const uint32_t full64 = curElems >> 6U;
                    const uint32_t rem64 = curElems & 63U;
                    const uint32_t tailOff = full64 << 6U;
                    LocalTensor<half> curAH(TPosition::VECCALC, sBase + S14_A_OFF, 7296);
                    LocalTensor<half> curBH(TPosition::VECCALC, sBase + S14_B_OFF, 7296);
                    LocalTensor<half> curCH(TPosition::VECCALC, sBase + S14_C_OFF, 7296);

                    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    Mul<half, false>(curAH, curAH, curBH, 128ULL, static_cast<uint8_t>((curElems + 127U) >> 7U), rp8);
                    SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));

                    if (full64 > 0U) {
                        Cast<float, half, false>(ubBFH, curBH, RoundMode::CAST_NONE,
                                                 64ULL, static_cast<uint8_t>(full64), urpCast);
                        Cast<float, half, false>(ubCFH, curCH, RoundMode::CAST_NONE,
                                                 64ULL, static_cast<uint8_t>(full64), urpCast);
                    }
                    if (rem64 > 0U) {
                        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
                        Cast<float, half, false>(ubBFH[tailOff], curBH[tailOff], RoundMode::CAST_NONE, 64ULL, 1U, urpCast);
                        Cast<float, half, false>(ubCFH[tailOff], curCH[tailOff], RoundMode::CAST_NONE, 64ULL, 1U, urpCast);
                        set_vector_mask(~0ULL, ~0ULL);
                    }
                    if (t + 2U < numTiles) {
                        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    }

                    WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                    {
                        const uint64_t curOff = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                        const bool curAln = ((curOff & 15ULL) == 0ULL) && ((curElems & 15U) == 0U);
                        Store1D<half>(gmOut0[curOff], curAH, curElems, curAln);
                    }
                    if (t + 2U < numTiles) {
                        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                        const uint32_t nt = t + 2U;
                        const uint32_t nrOff = nt * rowsPerTile;
                        const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                        const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                        const uint32_t nElems = nCurRows * N;
                        const bool nAln = ((nextOff & 15ULL) == 0ULL) && ((nElems & 15U) == 0U);
                        const GlobalTensor<half>& gm1Next = (nt < pinTiles1) ? gm1 : gm1Nc;
                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                        Load1D<half>(curBH, gm1Next[nextOff], nElems, nAln, false);
                        Load1D<half>(curCH, gm2[nextOff], nElems, nAln, false);
                        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                        Load1D<half>(curAH, gm0[nextOff], nElems, nAln, false);
                        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                    }

                    PipeBarrier<PIPE_V>();
                    if (full64 > 0U) {
                        Mul<float, false>(ubBFH, ubBFH, ubCFH, 64ULL, static_cast<uint8_t>(full64), rp8);
                    }
                    if (rem64 > 0U) {
                        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
                        Mul<float, false>(ubBFH[tailOff], ubBFH[tailOff], ubCFH[tailOff], 64ULL, 1U, rp8);
                        uint64_t zMask[2] = {~0ULL << rem64, 0ULL};
                        Duplicate<float>(ubBFH[tailOff], 0.0f, zMask, 1U, 1U, 8U);
                        uint64_t all64[2] = {~0ULL, 0ULL};
                        Duplicate<float>(ubBFH[tailOff + 64U], 0.0f, all64, 1U, 1U, 8U);
                        set_vector_mask(~0ULL, ~0ULL);
                    } else {
                        uint64_t all64[2] = {~0ULL, 0ULL};
                        Duplicate<float>(ubBFH[tailOff], 0.0f, all64, 1U, 1U, 8U);
                        set_vector_mask(~0ULL, ~0ULL);
                    }
                    PipeBarrier<PIPE_V>();
                    #pragma clang loop unroll(disable)
                    for (uint32_t r0 = 0U; r0 < curRows; r0 += 8U) {
                        const uint32_t gRows = (r0 + 8U <= curRows) ? 8U : (curRows - r0);
                        const uint8_t gReps = static_cast<uint8_t>(gRows);
                        const uint32_t srcBase = r0 * N;
                        const uint32_t dstBase = r0 * 64U;
                        Mul<float, false>(ubAcc64[dstBase], ubHeadMask64, ubBFH[srcBase], 64ULL, gReps, rpStr);
                        Mul<float, false>(ubCFH[dstBase], ubTailMask64, ubBFH[srcBase + 64U], 64ULL, gReps, rpStr);
                    }
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(ubBFH, ubAcc64, ubCFH, 64ULL, static_cast<uint8_t>(curRows), rp8);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float, false>(ubOut1F[out1Cursor], ubBFH, 64, static_cast<int32_t>(curRows), 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    out1Cursor += curRows;

                    const bool isLastTile = (t + 1U == numTiles);
                    const uint32_t nextRows = isLastTile ? 0U
                        : (((rOff + 2U * rowsPerTile) <= myRows) ? rowsPerTile : (myRows - (rOff + rowsPerTile)));
                    if (isLastTile || (out1Cursor + nextRows > UB_OUT1_BATCH_ELEMS)) {
                        Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, out1Cursor);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                        Store1D<half>(gmOut1[rowStart + out1Flushed], ubOut1H, out1Cursor,
                                      (((rowStart + out1Flushed) & 15U) == 0U) && ((out1Cursor & 15U) == 0U));
                        if (!isLastTile) {
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        }
                        out1Flushed += out1Cursor;
                        out1Cursor = 0U;
                    }
                }
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                return;
            }
            constexpr uint32_t SENTINEL_IDX = 4480U;
            constexpr uint32_t SENTINEL_BYTE = SENTINEL_IDX * 4U;
            constexpr uint32_t G_F16_SLOT_BYTES = 8960U;  // 17*512 + 256 (4480 half, +256B BG skew!)
            constexpr uint32_t G_STAGE_STRIDE = 4U * G_F16_SLOT_BYTES; // 35,840 B
            const bool useDirectGather = ((flags & 32U) != 0U);
            const uint32_t maxR = (rowsPerTile < myRows) ? rowsPerTile : myRows;
            const uint32_t gatherPitch = rowPitch;
            const uint32_t blkSumStart = CeilAlignU32(maxR * N, 64U);

            constexpr uint32_t BASE_F32 = 2U * G_STAGE_STRIDE; // 71,680 B
            LocalTensor<float> ubBF(TPosition::VECCALC, BASE_F32 + 0U * UB_SLOT_F32_BYTES, 4544);
            LocalTensor<float> ubCF(TPosition::VECCALC, BASE_F32 + 1U * UB_SLOT_F32_BYTES, 4544);
            constexpr uint32_t G_BASE = BASE_F32 + 2U * UB_SLOT_F32_BYTES + 256U; // 108,288 B
            LocalTensor<float> ubUnpacked(TPosition::VECCALC, G_BASE, 4096);
            LocalTensor<uint32_t> ubGatherIdx(TPosition::VECCALC, G_BASE + 16384U, 4096);
            LocalTensor<float> ubTmp(TPosition::VECCALC, G_BASE + 32768U, 2048);
            LocalTensor<float> ubOut1F(TPosition::VECCALC, G_BASE + 40960U, UB_OUT1_BATCH_ELEMS);
            LocalTensor<half> ubOut1H(TPosition::VECCALC, G_BASE + 43008U, UB_OUT1_BATCH_ELEMS); // ends 152,320 B

            {
                const uint32_t r0Elems = r0Count * N;
                const bool r0Aln = ((r0Off & 15ULL) == 0ULL) && ((r0Elems & 15U) == 0U);
                LocalTensor<half> a0(TPosition::VECCALC, 0U * G_F16_SLOT_BYTES, 4352);
                LocalTensor<half> b0(TPosition::VECCALC, 1U * G_F16_SLOT_BYTES, 4352);
                LocalTensor<half> c0(TPosition::VECCALC, 2U * G_F16_SLOT_BYTES, 4352);
                Issue1DLoad3HalfCompact(a0, b0, c0, gm0, gm1Init, gm2, r0Off, r0Elems, r0Aln, 0U);
            }
            FastInitVecState();
            if (numTiles > 1U) {
                const uint32_t r1Off = rowsPerTile;
                const uint32_t r1Count = (r1Off + rowsPerTile <= myRows) ? rowsPerTile : (myRows - r1Off);
                const uint64_t r1ElemOff = static_cast<uint64_t>(rowStart + r1Off) * static_cast<uint64_t>(N);
                const uint32_t r1Elems = r1Count * N;
                const bool r1Aln = ((r1ElemOff & 15ULL) == 0ULL) && ((r1Elems & 15U) == 0U);
                LocalTensor<half> a1(TPosition::VECCALC, G_STAGE_STRIDE + 0U * G_F16_SLOT_BYTES, 4352);
                LocalTensor<half> b1(TPosition::VECCALC, G_STAGE_STRIDE + 1U * G_F16_SLOT_BYTES, 4352);
                LocalTensor<half> c1(TPosition::VECCALC, G_STAGE_STRIDE + 2U * G_F16_SLOT_BYTES, 4352);
                Issue1DLoad3HalfCompact(a1, b1, c1, gm0, (1U < pinTiles1) ? gm1 : gm1Nc, gm2,
                                        r1ElemOff, r1Elems, r1Aln, 1U);
            }
            Duplicate<float>(ubCF[SENTINEL_IDX], 0.0f, 8);
            if (useDirectGather) {
                BuildDirectGatherTable(ubGatherIdx, maxR, N, gatherPitch, SENTINEL_BYTE);
            } else {
                BuildMiniGatherTableCompact(ubGatherIdx, maxR, N, gatherPitch, blkSumStart, SENTINEL_BYTE);
            }

            uint32_t out1Cursor = 0U;
            uint32_t out1Flushed = 0U;
            for (uint32_t t = 0U; t < numTiles; ++t) {
                const uint32_t s = t & 1U;
                const uint32_t sBase = s * G_STAGE_STRIDE;
                const uint32_t rOff = t * rowsPerTile;
                const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);
                const uint32_t curElems = curRows * N;
                const uint32_t curElemsAln16 = CeilAlignU32(curElems, 16U);
                LocalTensor<half> curAH(TPosition::VECCALC, sBase + 0U * G_F16_SLOT_BYTES, 4352);
                LocalTensor<half> curBH(TPosition::VECCALC, sBase + 1U * G_F16_SLOT_BYTES, 4352);
                LocalTensor<half> curCH(TPosition::VECCALC, sBase + 2U * G_F16_SLOT_BYTES, 4352);
                LocalTensor<half> curOutH(TPosition::VECCALC, sBase + 3U * G_F16_SLOT_BYTES + 128U, 4352);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                if (t >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
                }
                Mul(curOutH, curAH, curBH, curElemsAln16);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                Cast(ubBF, curBH, RoundMode::CAST_NONE, curElems);
                Cast(ubCF, curCH, RoundMode::CAST_NONE, curElems);
                if (t + 2U < numTiles) {
                    const uint32_t nt = t + 2U;
                    const uint32_t nrOff = nt * rowsPerTile;
                    const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                    const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                    const uint32_t nElems = nCurRows * N;
                    const bool nAln = ((nextOff & 15ULL) == 0ULL) && ((nElems & 15U) == 0U);
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    Issue1DLoad3HalfCompact(curAH, curBH, curCH, gm0, (nt < pinTiles1) ? gm1 : gm1Nc, gm2,
                                            nextOff, nElems, nAln, s);
                }

                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                {
                    const uint64_t curOff = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                    const bool curAln = ((curOff & 15ULL) == 0ULL) && ((curElems & 15U) == 0U);
                    Store1D<half>(gmOut0[curOff], curOutH, curElems, curAln);
                }
                if (t + 2U < numTiles) {
                    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
                }

                PipeBarrier<PIPE_V>();
                Mul(ubCF, ubBF, ubCF, curElems);
                PipeBarrier<PIPE_V>();

                if (!useDirectGather && N >= 16U) {
                    const uint32_t fullBlks = curElems >> 3U;
                    const uint32_t blkReps = (fullBlks + 7U) >> 3U;
                    if (blkReps > 0U) {
                        BlockReduceSum<float>(ubCF[blkSumStart], ubCF, static_cast<int32_t>(blkReps), 64, 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Gather(ubUnpacked, ubCF, ubGatherIdx, 0U, curRows * gatherPitch);
                PipeBarrier<PIPE_V>();

                LocalTensor<float> dstS = ubOut1F[out1Cursor];
                if (gatherPitch <= 64U) {
                    WholeReduceSum<float>(dstS, ubUnpacked, static_cast<int32_t>(gatherPitch),
                                          static_cast<int32_t>(curRows), 1, 1, static_cast<int32_t>(gatherPitch >> 3U));
                } else {
                    BatchReduceRows64(dstS, ubUnpacked, ubTmp, curRows, gatherPitch);
                }
                out1Cursor += curRows;

                const bool isLastTile = (t + 1U == numTiles);
                const uint32_t nextRows = isLastTile ? 0U
                    : (((rOff + 2U * rowsPerTile) <= myRows) ? rowsPerTile : (myRows - (rOff + rowsPerTile)));
                if (isLastTile || (out1Cursor + nextRows > UB_OUT1_BATCH_ELEMS)) {
                    if (gatherPitch <= 64U) {
                        PipeBarrier<PIPE_V>();
                    }
                    Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, out1Cursor);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    Store1D<half>(gmOut1[rowStart + out1Flushed], ubOut1H, out1Cursor,
                                  (((rowStart + out1Flushed) & 15U) == 0U) && ((out1Cursor & 15U) == 0U));
                    if (!isLastTile) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    }
                    out1Flushed += out1Cursor;
                    out1Cursor = 0U;
                }
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }

        constexpr uint32_t UB_ROW_F16_BIG_BYTES = 16640U; // 32*512 + 256 (8320 half, 1280 mod 1536)
        constexpr uint32_t UB_ROW_F32_BIG_BYTES = 33024U; // 64*512 + 256 (8256 float)
        constexpr uint32_t BIG_F16_STAGE_STRIDE = 3U * UB_ROW_F16_BIG_BYTES; // 49,920 B (768 mod 1536)
        constexpr uint32_t BIG_F16_OUT_BASE = 6U * UB_ROW_F16_BIG_BYTES + 256U; // 100,096 B (Out0: 256 mod 1536, Out1: 0 mod 1536!)
        constexpr uint32_t BASE_F32 = 133376U; // 1280 mod 1536 (disjoint from Out0/Out1/a/b/c!)
        constexpr uint32_t T_BASE = 166400U;   // 325*512
        constexpr uint32_t ROW_F16_OUT1_BATCH = 256U;

        const uint32_t dstGapBlocks = ((rowPitch - rowPitch32) * 2U) >> 5U;
        const bool needPreZero = useBatch64 && (rowPitch > rowPitch32);

        LocalTensor<float> ubAF(TPosition::VECCALC, BASE_F32, 8256);                          // 33,024 B
        LocalTensor<float> ubOut1Pair(TPosition::VECCALC, T_BASE, ROW_F16_OUT1_BATCH * 2U);   // 2,048 B
        LocalTensor<float> ubOut1F(TPosition::VECCALC, T_BASE + 2048U, ROW_F16_OUT1_BATCH);   // 1,024 B
        LocalTensor<half> ubOut1H(TPosition::VECCALC, T_BASE + 3072U, ROW_F16_OUT1_BATCH);    // 512 B
        LocalTensor<float> ubTmp(TPosition::VECCALC, T_BASE + 3584U, 2048);                   // 8,192 B (ends 178,176 B)

        // Pre-queue Tile 0 and Tile 1:
        // Dedicated double-buffered ubOutH[2] (zero in-place Mul bank conflict, t>=2 MTE3_V) + MulAddDst + early V_MTE2
        {
            LocalTensor<half> a0(TPosition::VECCALC, 0U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<half> b0(TPosition::VECCALC, 1U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<half> c0(TPosition::VECCALC, 2U * UB_ROW_F16_BIG_BYTES, 8320);
            if (direct1D) {
                const uint32_t cnt0 = r0Count * N;
                DataCopy(a0, gm0[r0Off], cnt0);
                DataCopy(b0, gm1Init[r0Off], cnt0);
                DataCopy(c0, gm2[r0Off], cnt0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                FastInitVecState();
                if (numTiles > 1U) {
                    const uint32_t r1Off = rowsPerTile;
                    const uint32_t r1Count = (r1Off + rowsPerTile <= myRows) ? rowsPerTile : (myRows - r1Off);
                    const uint64_t r1ElemOff = static_cast<uint64_t>(rowStart + r1Off) * static_cast<uint64_t>(N);
                    const uint32_t cnt1 = r1Count * N;
                    LocalTensor<half> a1(TPosition::VECCALC, BIG_F16_STAGE_STRIDE + 0U * UB_ROW_F16_BIG_BYTES, 8320);
                    LocalTensor<half> b1(TPosition::VECCALC, BIG_F16_STAGE_STRIDE + 1U * UB_ROW_F16_BIG_BYTES, 8320);
                    LocalTensor<half> c1(TPosition::VECCALC, BIG_F16_STAGE_STRIDE + 2U * UB_ROW_F16_BIG_BYTES, 8320);
                    DataCopy(a1, gm0[r1ElemOff], cnt1);
                    DataCopy(b1, ((1U < pinTiles1) ? gm1 : gm1Nc)[r1ElemOff], cnt1);
                    DataCopy(c1, gm2[r1ElemOff], cnt1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
            } else {
                Load2D<half>(a0, gm0[r0Off], r0Count, N, 0U, dstGapBlocks, rightPadElems, false);
                FastInitVecState();
                if (needPreZero) {
                    const uint32_t clrCnt0 = r0Count * rowPitch;
                    Duplicate<half>(b0, static_cast<half>(0.0f), clrCnt0);
                    Duplicate<half>(c0, static_cast<half>(0.0f), clrCnt0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
                Load2D<half>(b0, gm1Init[r0Off], r0Count, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                Load2D<half>(c0, gm2[r0Off], r0Count, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (numTiles > 1U) {
                    const uint32_t r1Off = rowsPerTile;
                    const uint32_t r1Count = (r1Off + rowsPerTile <= myRows) ? rowsPerTile : (myRows - r1Off);
                    const uint64_t r1ElemOff = static_cast<uint64_t>(rowStart + r1Off) * static_cast<uint64_t>(N);
                    LocalTensor<half> a1(TPosition::VECCALC, BIG_F16_STAGE_STRIDE + 0U * UB_ROW_F16_BIG_BYTES, 8320);
                    LocalTensor<half> b1(TPosition::VECCALC, BIG_F16_STAGE_STRIDE + 1U * UB_ROW_F16_BIG_BYTES, 8320);
                    LocalTensor<half> c1(TPosition::VECCALC, BIG_F16_STAGE_STRIDE + 2U * UB_ROW_F16_BIG_BYTES, 8320);
                    Load2D<half>(a1, gm0[r1ElemOff], r1Count, N, 0U, dstGapBlocks, rightPadElems, false);
                    if (needPreZero) {
                        const uint32_t clrCnt1 = r1Count * rowPitch;
                        Duplicate<half>(b1, static_cast<half>(0.0f), clrCnt1);
                        Duplicate<half>(c1, static_cast<half>(0.0f), clrCnt1);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    }
                    Load2D<half>(b1, ((1U < pinTiles1) ? gm1 : gm1Nc)[r1ElemOff], r1Count, N,
                                 0U, dstGapBlocks, rightPadElems, useBatch64);
                    Load2D<half>(c1, gm2[r1ElemOff], r1Count, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
            }
        }

        uint32_t out1Cursor = 0U;
        uint32_t out1Flushed = 0U;
        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < numTiles; ++t) {
            const uint32_t s = t & 1U;
            const uint32_t sBase = s * BIG_F16_STAGE_STRIDE;
            const uint32_t rOff = t * rowsPerTile;
            const uint32_t curRows = (rOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff);
            const uint32_t vecCnt = curRows * rowPitch;
            LocalTensor<half> curAH(TPosition::VECCALC, sBase + 0U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<half> curBH(TPosition::VECCALC, sBase + 1U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<half> curCH(TPosition::VECCALC, sBase + 2U * UB_ROW_F16_BIG_BYTES, 8320);
            LocalTensor<half> curOutH(TPosition::VECCALC, BIG_F16_OUT_BASE + s * UB_ROW_F16_BIG_BYTES, 8320);

            Duplicate<float>(ubAF, 0.0f, vecCnt);
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            if (t >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
            }
            Mul(curOutH, curAH, curBH, vecCnt);
            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            PipeBarrier<PIPE_V>();
            MulAddDst(ubAF, curBH, curCH, static_cast<int32_t>(vecCnt));

            if (t + 2U < numTiles) {
                const uint32_t nt = t + 2U;
                const uint32_t nrOff = nt * rowsPerTile;
                const uint32_t nCurRows = (nrOff + rowsPerTile <= myRows) ? rowsPerTile : (myRows - nrOff);
                const uint64_t nextOff = static_cast<uint64_t>(rowStart + nrOff) * static_cast<uint64_t>(N);
                const GlobalTensor<T>& gm1Next = (nt < pinTiles1) ? gm1 : gm1Nc;
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                if (direct1D) {
                    const uint32_t nCnt = nCurRows * N;
                    DataCopy(curAH, gm0[nextOff], nCnt);
                    DataCopy(curBH, gm1Next[nextOff], nCnt);
                    DataCopy(curCH, gm2[nextOff], nCnt);
                } else {
                    Load2D<half>(curAH, gm0[nextOff], nCurRows, N, 0U, dstGapBlocks, rightPadElems, false);
                    Load2D<half>(curBH, gm1Next[nextOff], nCurRows, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                    Load2D<half>(curCH, gm2[nextOff], nCurRows, N, 0U, dstGapBlocks, rightPadElems, useBatch64);
                }
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            }

            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            {
                const uint64_t elemOff = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                if (direct1D) {
                    DataCopy(gmOut0[elemOff], curOutH, curRows * N);
                } else {
                    Store2D<half>(gmOut0[elemOff], curOutH, curRows, N, dstGapBlocks, 0U);
                }
            }
            if (t + 2U < numTiles) {
                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
            }

            PipeBarrier<PIPE_V>();
            if (useBatch64) {
                LocalTensor<float> dstS = ubOut1F[out1Cursor];
                BatchReduceRows64(dstS, ubAF, ubTmp, curRows, rowPitch);
                out1Cursor += curRows;
            } else {
                #pragma clang loop unroll(disable)
                for (uint32_t r = 0U; r < curRows; ++r) {
                    LocalTensor<float> dstS = ubOut1Pair[out1Cursor * 2U];
                    LocalTensor<float> srcS = ubAF[r * rowPitch];
                    ReduceRowF32ShortCompact(dstS, srcS, ubTmp, N);
                    ++out1Cursor;
                }
            }

            const bool isLastTile = (t + 1U == numTiles);
            const uint32_t nextRows = isLastTile ? 0U
                : (((rOff + 2U * rowsPerTile) <= myRows) ? rowsPerTile : (myRows - (rOff + rowsPerTile)));
            if (isLastTile || (out1Cursor + nextRows > ROW_F16_OUT1_BATCH)) {
                if (!useBatch64) {
                    CompactEvenSlotsF32(ubOut1F, ubOut1Pair, out1Cursor);
                }
                Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, out1Cursor);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                Store1D<half>(gmOut1[rowStart + out1Flushed], ubOut1H, out1Cursor,
                              (((rowStart + out1Flushed) & 15U) == 0U) && ((out1Cursor & 15U) == 0U));
                if (!isLastTile) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                }
                out1Flushed += out1Cursor;
                out1Cursor = 0U;
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 3. CMG_TPL_ROW_LONG (AIV_ONLY, zero inter-core sync):
//    FP32: 29/32 KiB 16-lane Radix-16 cascade (cross-row 1D sliding window / cyclic stream)
//    FP16: 10/28 KiB double-buffered stream + native Mul<half> out0 (exact 22-bit product in RNE)
// =============================================================================
__aicore__ inline void RowLongCascadeBlocks256(LocalTensor<float>& ubCur256, LocalTensor<float>& ubLvl0,
                                               LocalTensor<float>& ubLvl1, uint32_t fullBlk,
                                               uint32_t& lvl0Cnt, bool& hasLvl1)
{
    const BinaryRepeatParams rp16{1U, 1U, 1U, 8U, 8U, 8U};
    const UnaryRepeatParams urp16{1U, 1U, 8U, 8U};
    SetMaskNorm();
    set_vector_mask(0ULL, 0xFFFFULL);
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0U; b < fullBlk; ++b) {
        if (lvl0Cnt == 0U) {
            Adds<float, false>(ubLvl0, ubCur256[b * 16U], 0.0f, 16ULL, 1U, urp16);
        } else {
            Add<float, false>(ubLvl0, ubLvl0, ubCur256[b * 16U], 16ULL, 1U, rp16);
        }
        PipeBarrier<PIPE_V>();
        ++lvl0Cnt;
        if (lvl0Cnt == 16U) {
            if (!hasLvl1) {
                Adds<float, false>(ubLvl1, ubLvl0, 0.0f, 16ULL, 1U, urp16);
                hasLvl1 = true;
            } else {
                Add<float, false>(ubLvl1, ubLvl1, ubLvl0, 16ULL, 1U, rp16);
            }
            PipeBarrier<PIPE_V>();
            lvl0Cnt = 0U;
        }
    }
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void RowLongEmitTot16(LocalTensor<float>& ubTot16, LocalTensor<float>& ubRem16,
                                        LocalTensor<float>& ubLvl0, LocalTensor<float>& ubLvl1,
                                        bool hasRem, uint32_t& out1Cursor, uint32_t& lvl0Cnt, bool& hasLvl1)
{
    LocalTensor<float> dstT16 = ubTot16[out1Cursor * 16U];
    bool totInit = false;
    if (hasRem) {
        Adds(dstT16, ubRem16, 0.0f, 16);
        PipeBarrier<PIPE_V>();
        totInit = true;
    }
    if (lvl0Cnt > 0U) {
        if (!totInit) {
            Adds(dstT16, ubLvl0, 0.0f, 16);
            totInit = true;
        } else {
            Add(dstT16, dstT16, ubLvl0, 16);
        }
        PipeBarrier<PIPE_V>();
    }
    if (hasLvl1) {
        if (!totInit) {
            Adds(dstT16, ubLvl1, 0.0f, 16);
        } else {
            Add(dstT16, dstT16, ubLvl1, 16);
        }
        PipeBarrier<PIPE_V>();
    }
    ++out1Cursor;
    lvl0Cnt = 0U;
    hasLvl1 = false;
}

__aicore__ inline void RowLongZeroPadAndReduceRem(LocalTensor<float>& ubRem16, LocalTensor<float>& buf256,
                                                  uint32_t remLen)
{
    const uint32_t lKeep = remLen & 7U;
    if (lKeep > 0U) {
        uint64_t zMask[2] = {0xFFULL & ~((1ULL << lKeep) - 1ULL), 0ULL};
        LocalTensor<float> tailBlk = buf256[remLen & ~7U];
        Duplicate<float>(tailBlk, 0.0f, zMask, 1U, 1U, 8U);
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
    }
    const uint32_t lAln8 = CeilAlignU32(remLen, 8U);
    if ((lAln8 & 15U) != 0U) {
        Duplicate<float>(buf256[lAln8], 0.0f, 8);
    }
    PipeBarrier<PIPE_V>();
    const uint32_t num16 = CeilAlignU32(remLen, 16U) >> 4U;
    const BinaryRepeatParams rp16{1U, 1U, 1U, 8U, 8U, 8U};
    const UnaryRepeatParams urp16{1U, 1U, 8U, 8U};
    SetMaskNorm();
    set_vector_mask(0ULL, 0xFFFFULL);
    Adds<float, false>(ubRem16, buf256, 0.0f, 16ULL, 1U, urp16);
    PipeBarrier<PIPE_V>();
    #pragma clang loop unroll(disable)
    for (uint32_t q = 1U; q < num16; ++q) {
        Add<float, false>(ubRem16, ubRem16, buf256[q * 16U], 16ULL, 1U, rp16);
        PipeBarrier<PIPE_V>();
    }
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void RowLongFlushOut1Now(const GlobalTensor<float>& gmOut1,
                                           LocalTensor<float>& ubOut1F, LocalTensor<float>& ubTot16,
                                           LocalTensor<float>& ubWork,
                                           uint32_t myTotalRows,
                                           uint32_t& outTailRow,
                                           uint32_t& out1Cursor, uint32_t& out1Flushed)
{
    FastFoldTot16ToScalarF32(ubOut1F, ubTot16, ubWork, out1Cursor);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    Store1D<float>(gmOut1[outTailRow], ubOut1F, out1Cursor,
                   (((outTailRow & 7U) == 0U) && ((out1Cursor & 7U) == 0U)));
    outTailRow += out1Cursor;
    out1Flushed += out1Cursor;
    if (out1Flushed < myTotalRows) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    out1Cursor = 0U;
}

__aicore__ inline void RowLongMaybeFlushOut1Batch(const GlobalTensor<float>& gmOut1,
                                                  LocalTensor<float>& ubOut1F, LocalTensor<float>& ubTot16,
                                                  LocalTensor<float>& ubWork,
                                                  uint32_t myTotalRows, uint32_t batchLimit,
                                                  uint32_t& outTailRow,
                                                  uint32_t& out1Cursor, uint32_t& out1Flushed)
{
    if (out1Cursor == batchLimit) {
        RowLongFlushOut1Now(gmOut1, ubOut1F, ubTot16, ubWork,
                            myTotalRows, outTailRow, out1Cursor, out1Flushed);
    }
}

__aicore__ inline uint32_t StepRowLong256Cursor(uint32_t& segIdx, uint64_t& subOff,
                                                uint32_t fullRounds, uint32_t blk, uint32_t usedCores,
                                                uint32_t superRows, uint32_t N,
                                                uint64_t fullSegElems, uint64_t tailElemStart, uint64_t tailSegElems,
                                                uint32_t maxTake, uint64_t& outGmOff)
{
    uint64_t segBase = tailElemStart;
    uint64_t segValid = tailSegElems;
    if (segIdx < fullRounds) {
        segBase = static_cast<uint64_t>((blk + segIdx * usedCores) * superRows) * static_cast<uint64_t>(N);
        segValid = fullSegElems;
    }
    outGmOff = segBase + subOff;
    const uint64_t rem = segValid - subOff;
    const uint32_t cnt = (rem >= static_cast<uint64_t>(maxTake)) ? maxTake : static_cast<uint32_t>(rem);
    subOff += static_cast<uint64_t>(cnt);
    if (subOff >= segValid) {
        ++segIdx;
        subOff = 0ULL;
    }
    return cnt;
}

__aicore__ inline void RowLong256FlushOut1Now(const GlobalTensor<float>& gmOut1,
                                              LocalTensor<float>& ubOut1F, LocalTensor<float>& ubTot16,
                                              LocalTensor<float>& ubWork,
                                              uint32_t blk, uint32_t usedCores, uint32_t superRows,
                                              uint32_t fullRounds, uint32_t myTotalRows,
                                              uint32_t& outSuperIdx, uint32_t& outSuperSub, uint32_t& outTailRow,
                                              uint32_t& out1Cursor, uint32_t& out1Flushed)
{
    FastFoldTot16ToScalarF32(ubOut1F, ubTot16, ubWork, out1Cursor);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    uint32_t g = 0U;
    #pragma clang loop unroll(disable)
    while ((g < out1Cursor) && (outSuperIdx < fullRounds)) {
        const uint32_t remSuper = superRows - outSuperSub;
        const uint32_t take = ((out1Cursor - g) < remSuper) ? (out1Cursor - g) : remSuper;
        LocalTensor<float> subOut1 = ubOut1F[g];
        DataCopy(gmOut1[(blk + outSuperIdx * usedCores) * superRows + outSuperSub], subOut1, take);
        outSuperSub += take;
        if (outSuperSub == superRows) {
            outSuperSub = 0U;
            ++outSuperIdx;
        }
        g += take;
    }
    if (g < out1Cursor) {
        const uint32_t remG = out1Cursor - g;
        LocalTensor<float> subTail = ubOut1F[g];
        Store1D<float>(gmOut1[outTailRow], subTail, remG,
                       (((outTailRow & 7U) == 0U) && ((remG & 7U) == 0U)));
        outTailRow += remG;
    }
    out1Flushed += out1Cursor;
    if (out1Flushed < myTotalRows) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    out1Cursor = 0U;
}

// Out-of-line 6-arg zero-stack 32 KiB (8192f = 32x256) 5-slot split-event stream for 256-aligned FP32 long rows:
// keeps CMG_TPL_ROW_LONG<float> (#9) below 11 KiB L1I and preserves 32 KiB Law-3 mte2=0.99 on #12!
static __aicore__ __attribute__((noinline)) void RunRowLong256F32(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
    GM_ADDR out0Addr, GM_ADDR out1Addr,
    const ConfusionMulGradTilingData& td)
{
    const uint32_t usedCores = UnpackUsedCores(td.meta);
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t M = td.mDim;
    const uint32_t N = td.nDim;
    const uint32_t flags = UnpackFlags(td.meta);
    const uint32_t tileLen = UnpackParam3(td.meta);
    const bool alignedRowSplit = ((flags & 4U) != 0U);
    const bool isGlobalCyclic = ((flags & 64U) != 0U);
    const uint32_t base = td.param0;
    const uint32_t extra = td.param1;
    constexpr uint32_t ALIGN_E = 8U;

    uint32_t rowStart = 0U;
    uint32_t myRows = 0U;
    if (isGlobalCyclic) {
        const uint32_t superRows = base & 0xFFU;
        const uint32_t fullRounds = base >> 8U;
        const uint32_t bulkRows = fullRounds * usedCores * superRows;
        const uint32_t tailBase = extra / usedCores;
        const uint32_t tailExtra = extra % usedCores;
        rowStart = bulkRows + blk * tailBase + ((blk < tailExtra) ? blk : tailExtra);
        myRows = tailBase + ((blk < tailExtra) ? 1U : 0U);
    } else if (alignedRowSplit) {
        const uint32_t chunkStart = blk * base + ((blk < extra) ? blk : extra);
        const uint32_t myChunks = base + ((blk < extra) ? 1U : 0U);
        rowStart = chunkStart * ALIGN_E;
        const uint32_t rowEnd = (rowStart + myChunks * ALIGN_E > M) ? M : (rowStart + myChunks * ALIGN_E);
        myRows = rowEnd - rowStart;
    } else if (extra > 0U && base >= 2U &&
               (((static_cast<uint64_t>(base) * static_cast<uint64_t>(N) * 4ULL) & 1048575ULL) == 0ULL)) {
        const uint32_t halfPairs = (usedCores - extra) >> 1U;
        const uint32_t hiEnd = extra + halfPairs;
        const uint32_t loEnd = hiEnd + halfPairs;
        if (blk < hiEnd) {
            rowStart = blk * (base + 1U);
            myRows = base + 1U;
        } else if (blk < loEnd) {
            rowStart = hiEnd * (base + 1U) + (blk - hiEnd) * (base - 1U);
            myRows = base - 1U;
        } else {
            rowStart = M - base;
            myRows = base;
        }
    } else {
        rowStart = blk * base + ((blk < extra) ? blk : extra);
        myRows = base + ((blk < extra) ? 1U : 0U);
    }

    GlobalTensor<float> gm0, gm1, gm1Nc, gm2, gmOut0, gmOut0Nc, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
    gmOut0Nc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));

    const uint64_t inBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * 4ULL;
    const uint64_t elemStart = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
    const uint64_t myTotalElems = static_cast<uint64_t>(myRows) * static_cast<uint64_t>(N);
    const uint32_t superRows = isGlobalCyclic ? (base & 0xFFU) : 0U;
    const uint32_t fullRounds = isGlobalCyclic ? (base >> 8U) : 0U;
    const uint64_t fullSegElems = static_cast<uint64_t>(superRows) * static_cast<uint64_t>(N);
    const uint32_t myTotalRows = fullRounds * superRows + myRows;
    uint32_t outSuperIdx = 0U;
    uint32_t outSuperSub = 0U;
    uint32_t outTailRow = rowStart;
    uint32_t out1Cursor = 0U;
    uint32_t out1Flushed = 0U;

    constexpr uint32_t ROW_LONG_256_BATCH = 32U;
    constexpr uint32_t TILE_BYTES = 32768U;                                       // 8192 floats (EVEN)
    constexpr uint32_t B_BASE = 3U * TILE_BYTES + 256U;                           // 98,560 B (BG 8, ODD)
    constexpr uint32_t T256_BASE = B_BASE + 2U * TILE_BYTES + 256U;               // 164,352 B (Bank 0, EVEN)

    LocalTensor<float> ubAO0(TPosition::VECCALC, 0U * TILE_BYTES, 8192);          // [0 .. 32,768), Bank 0
    LocalTensor<float> ubAO1(TPosition::VECCALC, 1U * TILE_BYTES, 8192);          // [32,768 .. 65,536), Bank 16
    LocalTensor<float> ubC(TPosition::VECCALC, 2U * TILE_BYTES, 8192);            // [65,536 .. 98,304), Bank 32
    LocalTensor<float> ubB0(TPosition::VECCALC, B_BASE + 0U * TILE_BYTES, 8192);  // [98,560 .. 131,328), Bank 8
    LocalTensor<float> ubB1(TPosition::VECCALC, B_BASE + 1U * TILE_BYTES, 8192);  // [131,328 .. 164,096), Bank 24

    LocalTensor<float> ubTot16(TPosition::VECCALC, T256_BASE + 0U, ROW_LONG_256_BATCH * 16U);
    LocalTensor<float> ubWork(TPosition::VECCALC, T256_BASE + 2048U, 1024);
    LocalTensor<float> ubOut1F(TPosition::VECCALC, T256_BASE + 6144U, ROW_LONG_256_BATCH);
    LocalTensor<float> ubCur256(TPosition::VECCALC, T256_BASE + 6400U, 512);      // ODD (disjoint from ubC EVEN)
    LocalTensor<float> ubLvl0(TPosition::VECCALC, T256_BASE + 8448U, 16);
    LocalTensor<float> ubLvl1(TPosition::VECCALC, T256_BASE + 8512U, 16);
    LocalTensor<float> ubRem16(TPosition::VECCALC, T256_BASE + 8576U, 16);

    const uint32_t tileCap = (tileLen > 8192U || tileLen == 0U) ? 8192U : tileLen;
    uint32_t b256NumTiles = 0U;
    uint32_t firstCap = tileCap;
    if (isGlobalCyclic) {
        const uint32_t fullSuperTiles = static_cast<uint32_t>(
            (fullSegElems + static_cast<uint64_t>(tileCap) - 1ULL) / static_cast<uint64_t>(tileCap));
        const uint32_t tailTiles = (myRows == 0U) ? 0U : static_cast<uint32_t>(
            (myTotalElems + static_cast<uint64_t>(tileCap) - 1ULL) / static_cast<uint64_t>(tileCap));
        b256NumTiles = fullRounds * fullSuperTiles + tailTiles;
    } else {
        const bool skewTile0 = (usedCores > 1U) &&
                               (myTotalElems >= static_cast<uint64_t>(tileCap) * 4ULL);
        firstCap = skewTile0 ? (((blk & 7U) == 0U) ? tileCap : ((blk & 7U) << 10U)) : tileCap;
        const uint32_t cnt0Tmp = (static_cast<uint64_t>(firstCap) < myTotalElems)
            ? firstCap : static_cast<uint32_t>(myTotalElems);
        const uint64_t remAfter0 = myTotalElems - static_cast<uint64_t>(cnt0Tmp);
        b256NumTiles = 1U + static_cast<uint32_t>(
            (remAfter0 + static_cast<uint64_t>(tileCap) - 1ULL) / static_cast<uint64_t>(tileCap));
    }
    const uint64_t capBytes = static_cast<uint64_t>(tileCap) * 4ULL;
    uint32_t pinTilesOut0 = b256NumTiles;
    const uint32_t pinTiles1 = ConfigureCmgL2Cache<float>(
        gm0, gm1, gm1Nc, gm2, gmOut0, gmOut0Nc,
        inBytes, usedCores, capBytes, b256NumTiles, pinTilesOut0, true, true);

    uint32_t curSeg = 0U, cSeg = 0U, abSeg = 0U;
    uint64_t curSub = 0ULL, cSub = 0ULL, abSub = 0ULL;

    {
        uint64_t off0 = 0ULL, cOff0 = 0ULL;
        const uint32_t cnt0 = StepRowLong256Cursor(abSeg, abSub, fullRounds, blk, usedCores, superRows, N,
                                                   fullSegElems, elemStart, myTotalElems, firstCap, off0);
        (void)StepRowLong256Cursor(cSeg, cSub, fullRounds, blk, usedCores, superRows, N,
                                   fullSegElems, elemStart, myTotalElems, firstCap, cOff0);
        DataCopy(ubB0, (0U < pinTiles1) ? gm1[off0] : gm1Nc[off0], cnt0);
        DataCopy(ubAO0, gm0[off0], cnt0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(ubC, gm2[cOff0], cnt0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }
    if (b256NumTiles > 1U) {
        uint64_t off1 = 0ULL;
        const uint32_t cnt1 = StepRowLong256Cursor(abSeg, abSub, fullRounds, blk, usedCores, superRows, N,
                                                   fullSegElems, elemStart, myTotalElems, tileCap, off1);
        DataCopy(ubB1, (1U < pinTiles1) ? gm1[off1] : gm1Nc[off1], cnt1);
        DataCopy(ubAO1, gm0[off1], cnt1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
    FastInitVecState();

    const BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, 32U, 32U};
    const BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, 32U};
    const uint32_t colBlocks = N >> 8U;
    uint32_t blkRem = colBlocks;
    uint32_t lvl0Cnt = 0U;
    bool hasLvl1 = false;

    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < b256NumTiles; ++t) {
        const uint32_t s = t & 1U;
        LocalTensor<float>& curAO = (s == 0U) ? ubAO0 : ubAO1;
        LocalTensor<float>& curB = (s == 0U) ? ubB0 : ubB1;

        uint64_t curGmOff = 0ULL;
        const uint32_t cnt = StepRowLong256Cursor(curSeg, curSub, fullRounds, blk, usedCores, superRows, N,
                                                  fullSegElems, elemStart, myTotalElems,
                                                  (t == 0U) ? firstCap : tileCap, curGmOff);

        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
        Mul(curAO, curAO, curB, cnt);
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
        WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
        DataCopy((t < pinTilesOut0) ? gmOut0[curGmOff] : gmOut0Nc[curGmOff], curAO, cnt);
        if (t + 2U < b256NumTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        Mul(ubC, curB, ubC, cnt);
        if (t + 2U < b256NumTiles) {
            SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
        }
        PipeBarrier<PIPE_V>();

        const uint32_t totalBlks = cnt >> 8U;
        SetMaskNorm();
        set_vector_mask(0ULL, 0xFFFFULL);
        Add<float, false>(ubCur256, ubC, ubC[16], 16ULL, static_cast<uint8_t>(totalBlks), rpInit);
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (uint32_t q = 2U; q < 16U; ++q) {
            Add<float, false>(ubCur256, ubCur256, ubC[q * 16U], 16ULL, static_cast<uint8_t>(totalBlks), rpAcc);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);

        if (t + 1U < b256NumTiles) {
            uint64_t nOff1 = 0ULL;
            const uint32_t nCnt1 = StepRowLong256Cursor(cSeg, cSub, fullRounds, blk, usedCores, superRows, N,
                                                        fullSegElems, elemStart, myTotalElems, tileCap, nOff1);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopy(ubC, gm2[nOff1], nCnt1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        if (t + 2U < b256NumTiles) {
            const uint32_t nt2 = t + 2U;
            uint64_t nOff2 = 0ULL;
            const uint32_t nCnt2 = StepRowLong256Cursor(abSeg, abSub, fullRounds, blk, usedCores, superRows, N,
                                                        fullSegElems, elemStart, myTotalElems, tileCap, nOff2);
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
            DataCopy(curB, (nt2 < pinTiles1) ? gm1[nOff2] : gm1Nc[nOff2], nCnt2);
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
            DataCopy(curAO, gm0[nOff2], nCnt2);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
        }

        uint32_t blkPos = 0U;
        #pragma clang loop unroll(disable)
        while (blkPos < totalBlks) {
            const uint32_t takeBlks = ((totalBlks - blkPos) < blkRem) ? (totalBlks - blkPos) : blkRem;
            LocalTensor<float> curSlice = ubCur256[blkPos * 16U];
            RowLongCascadeBlocks256(curSlice, ubLvl0, ubLvl1, takeBlks, lvl0Cnt, hasLvl1);
            blkPos += takeBlks;
            blkRem -= takeBlks;
            if (blkRem == 0U) {
                RowLongEmitTot16(ubTot16, ubRem16, ubLvl0, ubLvl1, false, out1Cursor, lvl0Cnt, hasLvl1);
                if (out1Cursor == ROW_LONG_256_BATCH) {
                    RowLong256FlushOut1Now(gmOut1, ubOut1F, ubTot16, ubWork,
                                           blk, usedCores, superRows, fullRounds, myTotalRows,
                                           outSuperIdx, outSuperSub, outTailRow, out1Cursor, out1Flushed);
                }
                blkRem = colBlocks;
            }
        }
    }

    if (out1Cursor > 0U) {
        RowLong256FlushOut1Now(gmOut1, ubOut1F, ubTot16, ubWork,
                               blk, usedCores, superRows, fullRounds, myTotalRows,
                               outSuperIdx, outSuperSub, outTailRow, out1Cursor, out1Flushed);
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void RunRowLongStream(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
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
    const uint32_t flags = UnpackFlags(td.meta);
    const uint32_t tileLen = UnpackParam3(td.meta);
    const bool alignedRowSplit = ((flags & 4U) != 0U);
    const bool isGlobalCyclic = (sizeof(T) == 4U) && ((flags & 64U) != 0U);
    const uint32_t base = td.param0;
    const uint32_t extra = td.param1;
    constexpr uint32_t ALIGN_E = AlignElems32B<T>();

    uint32_t rowStart = 0U;
    uint32_t myRows = 0U;
    if (isGlobalCyclic) {
        const uint32_t superRows = base & 0xFFU;
        const uint32_t fullRounds = base >> 8U;
        const uint32_t bulkRows = fullRounds * usedCores * superRows;
        const uint32_t tailBase = extra / usedCores;
        const uint32_t tailExtra = extra % usedCores;
        rowStart = bulkRows + blk * tailBase + ((blk < tailExtra) ? blk : tailExtra);
        myRows = tailBase + ((blk < tailExtra) ? 1U : 0U);
        if (fullRounds == 0U && myRows == 0U) {
            return;
        }
    } else if (alignedRowSplit) {
        const uint32_t chunkStart = blk * base + ((blk < extra) ? blk : extra);
        const uint32_t myChunks = base + ((blk < extra) ? 1U : 0U);
        rowStart = chunkStart * ALIGN_E;
        if (rowStart >= M) {
            return;
        }
        const uint32_t rowEnd = (rowStart + myChunks * ALIGN_E > M) ? M : (rowStart + myChunks * ALIGN_E);
        myRows = rowEnd - rowStart;
    } else {
        const uint64_t baseBytes = static_cast<uint64_t>(base) * static_cast<uint64_t>(N) *
                                   static_cast<uint64_t>(sizeof(T));
        if (extra > 0U && base >= 2U && ((baseBytes & 1048575ULL) == 0ULL)) {
            const uint32_t halfPairs = (usedCores - extra) >> 1U;
            const uint32_t hiEnd = extra + halfPairs;
            const uint32_t loEnd = hiEnd + halfPairs;
            if (blk < hiEnd) {
                rowStart = blk * (base + 1U);
                myRows = base + 1U;
            } else if (blk < loEnd) {
                rowStart = hiEnd * (base + 1U) + (blk - hiEnd) * (base - 1U);
                myRows = base - 1U;
            } else {
                rowStart = M - base;
                myRows = base;
            }
        } else if (extra > 0U && usedCores >= 8U) {
            // Bresenham cluster-spread row partition: distributes extra (base+1) rows evenly across all AICore clusters
            // and HBM channels while keeping each core's rows strictly contiguous (0 B ws, AIV_ONLY, bitDiff == 0).
            rowStart = (blk * M) / usedCores;
            const uint32_t rowEnd = ((blk + 1U) * M) / usedCores;
            myRows = rowEnd - rowStart;
        } else {
            rowStart = blk * base + ((blk < extra) ? blk : extra);
            myRows = base + ((blk < extra) ? 1U : 0U);
        }
        if (myRows == 0U || rowStart >= M) {
            return;
        }
    }

    GlobalTensor<T> gm0, gm1, gm1Nc, gm2, gm2Nc, gmOut0, gmOut0Nc, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gm2Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut0Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out1Addr));

    const uint64_t inBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(sizeof(T));

    if constexpr (sizeof(T) == 2U) {
        if ((flags & 64U) != 0U) {
            const uint32_t rowsPerTile = tileLen;
            const uint32_t b32NumTiles = (myRows + rowsPerTile - 1U) / rowsPerTile;
            const uint64_t b32TileBytes = static_cast<uint64_t>(rowsPerTile) * static_cast<uint64_t>(N) * 2ULL;
            uint32_t pinTilesOut0 = b32NumTiles;
            const uint32_t pinTiles1 = ConfigureCmgL2Cache<half>(
                gm0, gm1, gm1Nc, gm2, gmOut0, gmOut0Nc,
                inBytes, usedCores, b32TileBytes, b32NumTiles, pinTilesOut0, true, true);

            // 5-slot 32 KiB (16384h = 8x4KiB pages) split-event decoupled MTE2/MTE3 + 2x16KiB DB ubC0/ubC1 + 2048-step
            constexpr uint32_t TILE_BYTES = 32768U;                                     // 16384h (32KiB, EVEN)
            constexpr uint32_t B_BASE = 3U * TILE_BYTES + 256U;                         // 98,560 B (BG 8, ODD)
            constexpr uint32_t T_B32 = B_BASE + 2U * TILE_BYTES + 256U;                 // 164,352 B (EVEN)
            LocalTensor<half> ubAO0(TPosition::VECCALC, 0U * TILE_BYTES, 16384);        // [0 .. 32,768), EVEN
            LocalTensor<half> ubAO1(TPosition::VECCALC, 1U * TILE_BYTES, 16384);        // [32,768 .. 65,536), EVEN
            LocalTensor<half> ubC0(TPosition::VECCALC, 2U * TILE_BYTES, 8192);          // [65,536 .. 81,920), EVEN
            LocalTensor<half> ubC1(TPosition::VECCALC, 2U * TILE_BYTES + 16384U, 8192); // [81,920 .. 98,304), EVEN
            LocalTensor<half> ubB0(TPosition::VECCALC, B_BASE + 0U * TILE_BYTES, 16384);// [98,560 .. 131,328), ODD
            LocalTensor<half> ubB1(TPosition::VECCALC, B_BASE + 1U * TILE_BYTES, 16384);// [131,328 .. 164,096), ODD
            LocalTensor<float> ubBF(TPosition::VECCALC, T_B32 + 0U, 2048);              // [164,352 .. 172,544), EVEN
            LocalTensor<float> ubCF(TPosition::VECCALC, T_B32 + 8448U, 2048);           // [172,800 .. 180,992), ODD
            LocalTensor<float> ubRowBlk(TPosition::VECCALC, T_B32 + 16896U, 256);       // [181,248 .. 182,272)
            LocalTensor<float> ubOut1Slot(TPosition::VECCALC, T_B32 + 17920U, 512);     // [182,272 .. 184,320)
            LocalTensor<uint32_t> ubCompactIdx(TPosition::VECCALC, T_B32 + 19968U, 512);// [184,320 .. 186,368) < 187,424 B
            LocalTensor<half> ubOut1H = ubCF.ReinterpretCast<half>();

            {
                const uint32_t r0 = (rowsPerTile < myRows) ? rowsPerTile : myRows;
                const uint64_t off0 = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
                const uint32_t cnt0 = r0 * N;
                const uint32_t h0 = (cnt0 <= 8192U) ? cnt0 : 8192U;
                DataCopy(ubB0, (0U < pinTiles1) ? gm1[off0] : gm1Nc[off0], cnt0);
                DataCopy(ubAO0, gm0[off0], cnt0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(ubC0, gm2[off0], h0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if (cnt0 > 8192U) {
                    DataCopy(ubC1, gm2[off0 + 8192U], cnt0 - 8192U);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
            }
            if (b32NumTiles > 1U) {
                const uint32_t rem1 = myRows - rowsPerTile;
                const uint32_t r1 = (rem1 >= rowsPerTile) ? rowsPerTile : rem1;
                const uint64_t off1 = static_cast<uint64_t>(rowStart + rowsPerTile) * static_cast<uint64_t>(N);
                const uint32_t cnt1 = r1 * N;
                DataCopy(ubB1, (1U < pinTiles1) ? gm1[off1] : gm1Nc[off1], cnt1);
                DataCopy(ubAO1, gm0[off1], cnt1);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            FastInitVecState();

            const uint32_t slotStride = CeilAlignU32(rowsPerTile, 8U);
            const bool noGather = (slotStride == rowsPerTile);
            const uint32_t maxBufTiles = (rowsPerTile <= 8U) ? 16U : ((rowsPerTile <= 16U) ? 8U : 4U);
            if (!noGather) {
                #pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < maxBufTiles; ++g) {
                    #pragma clang loop unroll(disable)
                    for (uint32_t r = 0U; r < rowsPerTile; ++r) {
                        ubCompactIdx.SetValue(g * rowsPerTile + r, (g * slotStride + r) * 4U);
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }

            const uint32_t colRed2 = N >> 6U;
            const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            const UnaryRepeatParams urpCast{1U, 1U, 8U, 4U};
            uint32_t bufTiles = 0U;
            uint32_t out1BufCnt = 0U;
            uint32_t out1RowPos = rowStart;

            #pragma clang loop unroll(disable)
            for (uint32_t t = 0U; t < b32NumTiles; ++t) {
                const uint32_t s = t & 1U;
                LocalTensor<half>& curAO = (s == 0U) ? ubAO0 : ubAO1;
                LocalTensor<half>& curB = (s == 0U) ? ubB0 : ubB1;

                const uint32_t rOff = t * rowsPerTile;
                const uint32_t remCurR = myRows - rOff;
                const uint32_t curRows = (remCurR >= rowsPerTile) ? rowsPerTile : remCurR;
                const uint64_t elemOff = static_cast<uint64_t>(rowStart + rOff) * static_cast<uint64_t>(N);
                const uint32_t vecCnt = curRows * N;
                const uint32_t h0 = (vecCnt <= 8192U) ? vecCnt : 8192U;
                const uint32_t h1 = vecCnt - h0;
                const bool hasNext1 = (t + 1U < b32NumTiles);
                const bool hasNext2 = (t + 2U < b32NumTiles);

                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                Mul<half, false>(curAO, curAO, curB, 128ULL, static_cast<uint8_t>(vecCnt >> 7U), rp8);
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
                DataCopy((t < pinTilesOut0) ? gmOut0[elemOff] : gmOut0Nc[elemOff], curAO, vecCnt);
                if (hasNext2) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                }

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                #pragma clang loop unroll(disable)
                for (uint32_t pos = 0U; pos < h0; pos += 2048U) {
                    const uint32_t step = (pos + 2048U <= h0) ? 2048U : (h0 - pos);
                    const uint8_t sReps = static_cast<uint8_t>(step >> 6U);
                    Cast<float, half, false>(ubBF, curB[pos], RoundMode::CAST_NONE, 64ULL, sReps, urpCast);
                    Cast<float, half, false>(ubCF, ubC0[pos], RoundMode::CAST_NONE, 64ULL, sReps, urpCast);
                    PipeBarrier<PIPE_V>();
                    Mul<float, false>(ubBF, ubBF, ubCF, 64ULL, sReps, rp8);
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum<float, false>(ubCF, ubBF, static_cast<int32_t>(sReps), 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    LocalTensor<float> dstBlk = ubRowBlk[pos >> 6U];
                    BlockReduceSum<float, false>(dstBlk, ubCF, static_cast<int32_t>(step >> 9U), 64, 1, 1, 8);
                }

                uint64_t nOff1 = 0ULL;
                uint32_t nCnt1 = 0U;
                if (hasNext1) {
                    const uint32_t rOff1 = (t + 1U) * rowsPerTile;
                    const uint32_t nRows1 = (rOff1 + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff1);
                    nOff1 = static_cast<uint64_t>(rowStart + rOff1) * static_cast<uint64_t>(N);
                    nCnt1 = nRows1 * N;
                    const uint32_t nh0 = (nCnt1 <= 8192U) ? nCnt1 : 8192U;
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    DataCopy(ubC0, gm2[nOff1], nh0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }

                if (h1 > 0U) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    #pragma clang loop unroll(disable)
                    for (uint32_t pos = 0U; pos < h1; pos += 2048U) {
                        const uint32_t step = (pos + 2048U <= h1) ? 2048U : (h1 - pos);
                        const uint8_t sReps = static_cast<uint8_t>(step >> 6U);
                        Cast<float, half, false>(ubBF, curB[8192U + pos], RoundMode::CAST_NONE, 64ULL, sReps, urpCast);
                        Cast<float, half, false>(ubCF, ubC1[pos], RoundMode::CAST_NONE, 64ULL, sReps, urpCast);
                        PipeBarrier<PIPE_V>();
                        Mul<float, false>(ubBF, ubBF, ubCF, 64ULL, sReps, rp8);
                        PipeBarrier<PIPE_V>();
                        BlockReduceSum<float, false>(ubCF, ubBF, static_cast<int32_t>(sReps), 64, 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        LocalTensor<float> dstBlk = ubRowBlk[(8192U + pos) >> 6U];
                        BlockReduceSum<float, false>(dstBlk, ubCF, static_cast<int32_t>(step >> 9U), 64, 1, 1, 8);
                    }
                }

                if (hasNext1 && nCnt1 > 8192U) {
                    if (h1 > 0U) {
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    }
                    DataCopy(ubC1, gm2[nOff1 + 8192U], nCnt1 - 8192U);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                if (hasNext2) {
                    const uint32_t nt2 = t + 2U;
                    const uint32_t rOff2 = nt2 * rowsPerTile;
                    const uint32_t nRows2 = (rOff2 + rowsPerTile <= myRows) ? rowsPerTile : (myRows - rOff2);
                    const uint64_t nOff2 = static_cast<uint64_t>(rowStart + rOff2) * static_cast<uint64_t>(N);
                    const uint32_t nCnt2 = nRows2 * N;
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                    DataCopy(curB, (nt2 < pinTiles1) ? gm1[nOff2] : gm1Nc[nOff2], nCnt2);
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                    DataCopy(curAO, gm0[nOff2], nCnt2);
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
                }

                PipeBarrier<PIPE_V>();
                LocalTensor<float> dstS = ubOut1Slot[bufTiles * slotStride];
                if (colRed2 < 64U) {
                    set_vector_mask(0ULL, (1ULL << colRed2) - 1ULL);
                }
                WholeReduceSum<float, false>(dstS, ubRowBlk, 64,
                                             static_cast<int32_t>(curRows), 1, 1, static_cast<int32_t>(colRed2 >> 3U));
                if (colRed2 < 64U) {
                    set_vector_mask(~0ULL, ~0ULL);
                }
                PipeBarrier<PIPE_V>();
                ++bufTiles;
                out1BufCnt += curRows;

                const bool isLastB32 = (t + 1U == b32NumTiles);
                if (isLastB32 || (bufTiles == maxBufTiles)) {
                    if (noGather) {
                        Cast(ubOut1H, ubOut1Slot, RoundMode::CAST_NONE, out1BufCnt);
                    } else {
                        const uint32_t alnCnt = CeilAlignU32(out1BufCnt, 8U);
                        Gather(ubBF, ubOut1Slot, ubCompactIdx, 0U, alnCnt);
                        SetMaskNorm();
                        set_vector_mask(~0ULL, ~0ULL);
                        PipeBarrier<PIPE_V>();
                        Cast(ubOut1H, ubBF, RoundMode::CAST_NONE, out1BufCnt);
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    Store1D<half>(gmOut1[out1RowPos], ubOut1H, out1BufCnt,
                                  ((out1RowPos & 15U) == 0U) && ((out1BufCnt & 15U) == 0U));
                    out1RowPos += out1BufCnt;
                    bufTiles = 0U;
                    out1BufCnt = 0U;
                    if (!isLastB32) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    }
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                }
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
    }

    const uint64_t elemStart = static_cast<uint64_t>(rowStart) * static_cast<uint64_t>(N);
    const uint64_t myTotalElems = static_cast<uint64_t>(myRows) * static_cast<uint64_t>(N);
    const bool startAligned32B = (((elemStart * static_cast<uint64_t>(sizeof(T))) & 31ULL) == 0ULL);
    const uint32_t numTiles = static_cast<uint32_t>((myTotalElems + static_cast<uint64_t>(tileLen) - 1ULL) /
                                                    static_cast<uint64_t>(tileLen));
    const uint64_t tileBytes = static_cast<uint64_t>(tileLen) * static_cast<uint64_t>(sizeof(T));
    uint32_t out1Cursor = 0U;
    uint32_t out1Flushed = 0U;
    uint32_t colRem = N;

    if constexpr (sizeof(T) == 4U) {
        (void)flags;
        if ((N & 255U) == 0U) {
            RunRowLong256F32(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, td);
            return;
        }
        const uint32_t myTotalRows = myRows;
        uint32_t outTailRow = rowStart;

        // General cross-row 29 KiB (7424f) sliding window (bit-exact ATen Radix-16 with merged 32-wide mask-free leaf32)
        constexpr uint32_t ROW_LONG_OUT1_BATCH = 32U;
        constexpr uint32_t ROW_LONG_F32_SLOT_BYTES = 29952U; // 58*512 + 256 (24-bank skew between A/B/C)
        constexpr uint32_t STAGE2_STRIDE = 89728U;           // 2804 * 32 B (>= 2*29952 + 7456*4)
        constexpr uint32_t T_BASE = 2U * STAGE2_STRIDE;      // 179,456 B

        LocalTensor<float> ubOut1F(TPosition::VECCALC, T_BASE + 0U, ROW_LONG_OUT1_BATCH);          // 128 B (< 187,424 B!)
        LocalTensor<float> ubTot16(TPosition::VECCALC, T_BASE + 256U, ROW_LONG_OUT1_BATCH * 16U);  // 2048 B
        LocalTensor<float> ubLvl0(TPosition::VECCALC, T_BASE + 2304U, 16);                         // 64 B
        LocalTensor<float> ubLvl1(TPosition::VECCALC, T_BASE + 2368U, 16);                         // 64 B
        LocalTensor<float> ubRem16(TPosition::VECCALC, T_BASE + 2432U, 16);                        // 64 B
        LocalTensor<float> ubCarry(TPosition::VECCALC, T_BASE + 2560U, 512);                       // 2048 B
        LocalTensor<float> ubWork(TPosition::VECCALC, T_BASE + 4608U, 1024);                       // 4096 B (ODD 256 mod 512)
        LocalTensor<float> ubCur256(TPosition::VECCALC, T_BASE + 8704U, 480);                      // 1920 B
        LocalTensor<int32_t> ubIdx0(TPosition::VECCALC, T_BASE + 10624U, 256);                     // 1024 B
        LocalTensor<int32_t> ubIdx32(TPosition::VECCALC, T_BASE + 11648U, 480);                    // 1920 B
        LocalTensor<int32_t> ubIdxShift(TPosition::VECCALC, T_BASE + 13568U, 480);                 // 1920 B (ends 194,944 B < 196,352 B)
        LocalTensor<uint32_t> ubIdxShiftU = ubIdxShift.ReinterpretCast<uint32_t>();

        const uint32_t headUnaligned = static_cast<uint32_t>(elemStart & 127ULL);
        const bool skewSw0 = (usedCores > 1U) &&
                             (myTotalElems >= static_cast<uint64_t>(tileLen) * 4ULL);
        const uint32_t baseFirstCap = skewSw0 ? (4352U + ((blk % 13U) << 8U)) : tileLen;
        const uint32_t firstTileCap = baseFirstCap - headUnaligned;
        const uint32_t cnt0Init = (static_cast<uint64_t>(firstTileCap) < myTotalElems)
            ? firstTileCap : static_cast<uint32_t>(myTotalElems);
        const uint64_t remAfter0 = myTotalElems - static_cast<uint64_t>(cnt0Init);
        const uint32_t swNumTiles = 1U + static_cast<uint32_t>(
            (remAfter0 + static_cast<uint64_t>(tileLen) - 1ULL) / static_cast<uint64_t>(tileLen));
        const bool contigOut0 = startAligned32B && ((N & 7U) == 0U);
        uint32_t pinTilesOut0 = swNumTiles;
        bool bypassGm2 = false;
        const uint32_t pinTiles1 = ConfigureCmgL2Cache<float>(
            gm0, gm1, gm1Nc, gm2, gm2Nc, gmOut0, gmOut0Nc,
            inBytes, usedCores, tileBytes, swNumTiles, pinTilesOut0, bypassGm2, contigOut0, contigOut0);

        uint64_t curOff = 0ULL, pfOff = 0ULL;
        {
            const uint64_t gmOff0 = elemStart;
            const bool aln0 = ((gmOff0 & 7ULL) == 0ULL) && ((cnt0Init & 7U) == 0U);
            LocalTensor<float> a0(TPosition::VECCALC, 0U * ROW_LONG_F32_SLOT_BYTES, 7456);
            LocalTensor<float> b0(TPosition::VECCALC, 1U * ROW_LONG_F32_SLOT_BYTES, 7456);
            LocalTensor<float> c0(TPosition::VECCALC, 2U * ROW_LONG_F32_SLOT_BYTES, 7456);
            Issue1DLoad3<float>(a0, b0, c0, gm0, (contigOut0 && (0U >= pinTiles1)) ? gm1Nc : gm1, gm2,
                                gmOff0, cnt0Init, aln0, 0U, false);
            pfOff = static_cast<uint64_t>(cnt0Init);
        }
        FastInitVecState();
        if (swNumTiles > 1U) {
            const uint64_t gmOff1 = elemStart + pfOff;
            const uint64_t rem1 = myTotalElems - pfOff;
            const uint32_t cnt1 = (rem1 >= static_cast<uint64_t>(tileLen)) ? tileLen : static_cast<uint32_t>(rem1);
            const bool aln1 = ((gmOff1 & 7ULL) == 0ULL) && ((cnt1 & 7U) == 0U);
            const bool int1 = (swNumTiles > 2U) && aln1;
            LocalTensor<float> a1(TPosition::VECCALC, STAGE2_STRIDE + 0U * ROW_LONG_F32_SLOT_BYTES, 7456);
            LocalTensor<float> b1(TPosition::VECCALC, STAGE2_STRIDE + 1U * ROW_LONG_F32_SLOT_BYTES, 7456);
            LocalTensor<float> c1(TPosition::VECCALC, STAGE2_STRIDE + 2U * ROW_LONG_F32_SLOT_BYTES, 7456);
            Issue1DLoad3<float>(a1, b1, c1, gm0,
                                ((contigOut0 || int1) && (1U >= pinTiles1)) ? gm1Nc : gm1,
                                (int1 && bypassGm2) ? gm2Nc : gm2,
                                gmOff1, cnt1, aln1, 1U, false);
            pfOff += static_cast<uint64_t>(cnt1);
        }
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 8U; ++i) {
            ubIdx0.SetValue(i, static_cast<int32_t>(i * 4U));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (uint32_t built = 8U; built < 256U; built <<= 1U) {
            Adds<int32_t>(ubIdx0[built], ubIdx0, static_cast<int32_t>(built * 4U), static_cast<int32_t>(built));
            PipeBarrier<PIPE_V>();
        }
        Adds<int32_t>(ubIdx32, ubIdx0, 0, 16);
        PipeBarrier<PIPE_V>();
        Adds<int32_t>(ubIdx32[16], ubIdx32, 128, 16);
        PipeBarrier<PIPE_V>();
        Adds<int32_t>(ubIdx32[32], ubIdx32, 256, 32);
        PipeBarrier<PIPE_V>();
        Adds<int32_t>(ubIdx32[64], ubIdx32, 512, 64);
        PipeBarrier<PIPE_V>();
        Adds<int32_t>(ubIdx32[128], ubIdx32, 1024, 128);
        PipeBarrier<PIPE_V>();
        Adds<int32_t>(ubIdx32[256], ubIdx32, 2048, 224);
        PipeBarrier<PIPE_V>();

        const BinaryRepeatParams rp16{1U, 1U, 1U, 8U, 8U, 8U};
        const BinaryRepeatParams rpInit16{1U, 1U, 1U, 2U, 32U, 32U};
        const BinaryRepeatParams rpAcc16{1U, 1U, 1U, 2U, 2U, 32U};
        const BinaryRepeatParams rpInit32{1U, 1U, 1U, 4U, 32U, 32U};
        const BinaryRepeatParams rpAcc32{1U, 1U, 1U, 4U, 4U, 32U};
        uint32_t carryLen = 0U;
        uint32_t lvl0Cnt = 0U;
        bool hasLvl1 = false;

        #pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < swNumTiles; ++t) {
            const uint32_t s = t & 1U;
            const uint32_t sBase = s * STAGE2_STRIDE;
            const uint64_t curGmOff = elemStart + curOff;
            const uint32_t curCap = (t == 0U) ? cnt0Init : tileLen;
            const uint64_t remCur = myTotalElems - curOff;
            const uint32_t cnt = (remCur >= static_cast<uint64_t>(curCap)) ? curCap : static_cast<uint32_t>(remCur);
            curOff += static_cast<uint64_t>(cnt);
            const bool alnCur = ((curGmOff & 7ULL) == 0ULL) && ((cnt & 7U) == 0U);
            const uint32_t cntAln8 = CeilAlignU32(cnt, 8U);
            const bool hasNext2 = (t + 2U < swNumTiles);
            uint64_t nGmOff = 0ULL;
            uint32_t nCnt = 0U;
            bool nAln = false;
            if (hasNext2) {
                nGmOff = elemStart + pfOff;
                const uint64_t remN = myTotalElems - pfOff;
                nCnt = (remN >= static_cast<uint64_t>(tileLen)) ? tileLen : static_cast<uint32_t>(remN);
                pfOff += static_cast<uint64_t>(nCnt);
                nAln = ((nGmOff & 7ULL) == 0ULL) && ((nCnt & 7U) == 0U);
            }

            LocalTensor<float> curA(TPosition::VECCALC, sBase + 0U * ROW_LONG_F32_SLOT_BYTES, 7456);
            LocalTensor<float> curB(TPosition::VECCALC, sBase + 1U * ROW_LONG_F32_SLOT_BYTES, 7456);
            LocalTensor<float> curC(TPosition::VECCALC, sBase + 2U * ROW_LONG_F32_SLOT_BYTES, 7456);

            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            if ((cnt & 7U) != 0U) {
                const uint32_t keep = cnt & 7U;
                uint64_t zMask[2] = {0xFFULL & ~((1ULL << keep) - 1ULL), 0ULL};
                Duplicate<float>(curB[cnt & ~7U], 0.0f, zMask, 1U, 1U, 8U);
                Duplicate<float>(curC[cnt & ~7U], 0.0f, zMask, 1U, 1U, 8U);
                SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            }
            Mul(curA, curA, curB, cntAln8);
            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            Mul(curC, curB, curC, cntAln8);
            if (hasNext2) {
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + s));
            }
            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            Store1D<float>((contigOut0 && (t >= pinTilesOut0)) ? gmOut0Nc[curGmOff] : gmOut0[curGmOff],
                           curA, cnt, alnCur);
            const bool intNext = hasNext2 && (t + 3U < swNumTiles) && nAln;
            if (hasNext2) {
                const uint32_t nt = t + 2U;
                const GlobalTensor<float>& gm1Next =
                    ((contigOut0 || intNext) && (nt >= pinTiles1)) ? gm1Nc : gm1;
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + s));
                Load1D<float>(curB, gm1Next[nGmOff], nCnt, nAln, false);
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                Load1D<float>(curA, gm0[nGmOff], nCnt, nAln, false);
            }
            PipeBarrier<PIPE_V>();

            uint32_t pos = 0U;
            #pragma clang loop unroll(disable)
            while (pos < cnt) {
                LocalTensor<float> ubCarryOut = ubWork[0];
                LocalTensor<int32_t> ubDelta = ubWork[256].ReinterpretCast<int32_t>();

                if (carryLen > 0U) {
                    const uint32_t remInRow = carryLen + colRem;
                    const uint32_t targetBlk = (remInRow >= 256U) ? 256U : remInRow;
                    const uint32_t need = targetBlk - carryLen;
                    const uint32_t stitch = ((cnt - pos) < need) ? (cnt - pos) : need;

                    Adds(ubCarry[256], curC[pos], 0.0f, CeilAlignU32(stitch, 8U));
                    Adds<int32_t>(ubIdxShift, ubIdx0, 0, 256);
                    const uint32_t cBlk = carryLen & ~7U;
                    const uint32_t cKeep = carryLen & 7U;
                    const int32_t delta = static_cast<int32_t>((256U - carryLen) * 4U);
                    if (cKeep > 0U) {
                        Duplicate<int32_t>(ubDelta, 0, 8);
                        PipeBarrier<PIPE_V>();
                        uint64_t mArr[2] = {0xFFULL & ~((1ULL << cKeep) - 1ULL), 0ULL};
                        Duplicate<int32_t>(ubDelta, delta, mArr, 1U, 1U, 8U);
                        SetMaskNorm();
                        set_vector_mask(~0ULL, ~0ULL);
                        PipeBarrier<PIPE_V>();
                        Add<int32_t>(ubIdxShift[cBlk], ubIdx0[cBlk], ubDelta, 8);
                        if (cBlk + 8U < 256U) {
                            Adds<int32_t>(ubIdxShift[cBlk + 8U], ubIdx0[cBlk + 8U], delta,
                                          static_cast<int32_t>(256U - (cBlk + 8U)));
                        }
                    } else {
                        PipeBarrier<PIPE_V>();
                        Adds<int32_t>(ubIdxShift[cBlk], ubIdx0[cBlk], delta, static_cast<int32_t>(256U - cBlk));
                    }
                    PipeBarrier<PIPE_V>();
                    Gather(ubCarryOut, ubCarry, ubIdxShiftU, 0U, 256U);
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    PipeBarrier<PIPE_V>();

                    pos += stitch;
                    colRem -= stitch;
                    carryLen += stitch;

                    if (carryLen == 256U) {
                        SetMaskNorm();
                        set_vector_mask(0ULL, 0xFFFFULL);
                        Add<float, false>(ubCur256, ubCarryOut, ubCarryOut[16], 16ULL, 1U, rp16);
                        PipeBarrier<PIPE_V>();
                        #pragma clang loop unroll(disable)
                        for (uint32_t q = 2U; q < 16U; ++q) {
                            Add<float, false>(ubCur256, ubCur256, ubCarryOut[q * 16U], 16ULL, 1U, rp16);
                            PipeBarrier<PIPE_V>();
                        }
                        set_vector_mask(~0ULL, ~0ULL);
                        RowLongCascadeBlocks256(ubCur256, ubLvl0, ubLvl1, 1U, lvl0Cnt, hasLvl1);
                        carryLen = 0U;
                        if (colRem == 0U) {
                            RowLongEmitTot16(ubTot16, ubRem16, ubLvl0, ubLvl1, false, out1Cursor, lvl0Cnt, hasLvl1);
                            RowLongMaybeFlushOut1Batch(gmOut1, ubOut1F, ubTot16, ubWork,
                                                       myTotalRows, ROW_LONG_OUT1_BATCH,
                                                       outTailRow, out1Cursor, out1Flushed);
                            colRem = N;
                        }
                    } else if (colRem == 0U) {
                        RowLongZeroPadAndReduceRem(ubRem16, ubCarryOut, carryLen);
                        RowLongEmitTot16(ubTot16, ubRem16, ubLvl0, ubLvl1, true, out1Cursor, lvl0Cnt, hasLvl1);
                        RowLongMaybeFlushOut1Batch(gmOut1, ubOut1F, ubTot16, ubWork,
                                                   myTotalRows, ROW_LONG_OUT1_BATCH,
                                                   outTailRow, out1Cursor, out1Flushed);
                        carryLen = 0U;
                        colRem = N;
                    } else {
                        Adds(ubCarry, ubCarryOut, 0.0f, CeilAlignU32(carryLen, 8U));
                        PipeBarrier<PIPE_V>();
                    }
                    continue;
                }

                const uint32_t avail = cnt - pos;
                const uint32_t take = (avail < colRem) ? avail : colRem;
                const uint32_t lead = pos & 7U;
                const uint32_t fullBlk = take >> 8U;
                const uint32_t rem = take & 255U;

                if (fullBlk > 0U) {
                    const uint8_t fbReps = static_cast<uint8_t>(fullBlk);
                    if (lead == 0U) {
                        LocalTensor<float> srcAligned = curC[pos];
                        SetMaskNorm();
                        set_vector_mask(0ULL, 0xFFFFULL);
                        Add<float, false>(ubCur256, srcAligned, srcAligned[16], 16ULL, fbReps, rpInit16);
                        PipeBarrier<PIPE_V>();
                        #pragma clang loop unroll(disable)
                        for (uint32_t q = 2U; q < 16U; ++q) {
                            Add<float, false>(ubCur256, ubCur256, srcAligned[q * 16U], 16ULL, fbReps, rpAcc16);
                            PipeBarrier<PIPE_V>();
                        }
                        set_vector_mask(~0ULL, ~0ULL);
                    } else {
                        // Single 32-wide pass computes [leafHi[b], leafLo[b]] side-by-side -> linear shift Gather!
                        LocalTensor<float> srcBase = curC[pos & ~7U];
                        SetMaskNorm();
                        set_vector_mask(0ULL, 0xFFFFFFFFULL);
                        Add<float, false>(ubWork, srcBase, srcBase[16], 32ULL, fbReps, rpInit32);
                        PipeBarrier<PIPE_V>();
                        #pragma clang loop unroll(disable)
                        for (uint32_t q = 2U; q < 16U; ++q) {
                            Add<float, false>(ubWork, ubWork, srcBase[q * 16U], 32ULL, fbReps, rpAcc32);
                            PipeBarrier<PIPE_V>();
                        }
                        set_vector_mask(~0ULL, ~0ULL);
                        Adds<int32_t>(ubIdxShift, ubIdx32, static_cast<int32_t>(lead * 4U),
                                      static_cast<int32_t>(fullBlk * 16U));
                        PipeBarrier<PIPE_V>();
                        Gather(ubCur256, ubWork, ubIdxShiftU, 0U, fullBlk * 16U);
                        SetMaskNorm();
                        set_vector_mask(~0ULL, ~0ULL);
                        PipeBarrier<PIPE_V>();
                    }
                    RowLongCascadeBlocks256(ubCur256, ubLvl0, ubLvl1, fullBlk, lvl0Cnt, hasLvl1);
                }

                if (take == colRem) {
                    if (rem > 0U) {
                        const uint32_t remPos = pos + (fullBlk << 8U);
                        const uint32_t remAln8 = CeilAlignU32(rem, 8U);
                        if (lead == 0U) {
                            Adds(ubCarryOut, curC[remPos], 0.0f, remAln8);
                        } else {
                            Adds<int32_t>(ubIdxShift, ubIdx0, static_cast<int32_t>(lead * 4U),
                                          static_cast<int32_t>(remAln8));
                            PipeBarrier<PIPE_V>();
                            Gather(ubCarryOut, curC[remPos & ~7U], ubIdxShiftU, 0U, remAln8);
                            SetMaskNorm();
                            set_vector_mask(~0ULL, ~0ULL);
                        }
                        PipeBarrier<PIPE_V>();
                        RowLongZeroPadAndReduceRem(ubRem16, ubCarryOut, rem);
                    }
                    RowLongEmitTot16(ubTot16, ubRem16, ubLvl0, ubLvl1, rem > 0U, out1Cursor, lvl0Cnt, hasLvl1);
                    RowLongMaybeFlushOut1Batch(gmOut1, ubOut1F, ubTot16, ubWork,
                                               myTotalRows, ROW_LONG_OUT1_BATCH,
                                               outTailRow, out1Cursor, out1Flushed);
                    colRem = N;
                } else {
                    colRem -= take;
                    if (rem > 0U) {
                        const uint32_t remPos = pos + (fullBlk << 8U);
                        const uint32_t remAln8 = CeilAlignU32(rem, 8U);
                        if (lead == 0U) {
                            Adds(ubCarry, curC[remPos], 0.0f, remAln8);
                        } else {
                            Adds<int32_t>(ubIdxShift, ubIdx0, static_cast<int32_t>(lead * 4U),
                                          static_cast<int32_t>(remAln8));
                            PipeBarrier<PIPE_V>();
                            Gather(ubCarry, curC[remPos & ~7U], ubIdxShiftU, 0U, remAln8);
                            SetMaskNorm();
                            set_vector_mask(~0ULL, ~0ULL);
                        }
                        PipeBarrier<PIPE_V>();
                        carryLen = rem;
                    }
                }
                pos += take;
            }

            if (hasNext2) {
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                Load1D<float>(curC, (intNext && bypassGm2) ? gm2Nc[nGmOff] : gm2[nGmOff], nCnt, nAln, false);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            }
        }

        if (out1Cursor > 0U) {
            RowLongFlushOut1Now(gmOut1, ubOut1F, ubTot16, ubWork,
                                myTotalRows, outTailRow, out1Cursor, out1Flushed);
        }
        PipeBarrier<PIPE_ALL>();
    } else {
        constexpr uint32_t FP16_OUT1_BATCH = 128U;
        constexpr uint32_t STAGE_F16_STRIDE = 4U * UB_BIG_SLOT_F16_BYTES;
        const bool contigOut0 = startAligned32B && ((N & 15U) == 0U);
        const uint32_t pinTiles1 = ConfigureCmgL2Cache<half>(gm0, gm1, gm1Nc, gm2, gmOut0,
                                                             inBytes, usedCores, tileBytes, numTiles, contigOut0);
        constexpr uint32_t BASE_F32 = 8U * UB_BIG_SLOT_F16_BYTES + 256U; // 86,272 B
        LocalTensor<float> ubBF(TPosition::VECCALC, BASE_F32 + 0U * UB_BIG_F32_FOR_F16, 5312);
        LocalTensor<float> ubCF(TPosition::VECCALC, BASE_F32 + 1U * UB_BIG_F32_FOR_F16, 5312);
        constexpr uint32_t TAIL_BASE = BASE_F32 + 2U * UB_BIG_F32_FOR_F16; // 128,768 B
        LocalTensor<float> ubTmp(TPosition::VECCALC, TAIL_BASE, 2048);                 // 8192 B
        LocalTensor<float> ubOut1Blk(TPosition::VECCALC, TAIL_BASE + 8192U, 1024);     // 4096 B (128x32B)
        LocalTensor<float> ubOut1F(TPosition::VECCALC, TAIL_BASE + 12288U, 128);       // 512 B
        LocalTensor<half> ubOut1H(TPosition::VECCALC, TAIL_BASE + 12800U, 128);        // 256 B
        LocalTensor<float> ubPartialSlot(TPosition::VECCALC, TAIL_BASE + 13056U, 64);  // 256 B
        LocalTensor<float> ubRowRun = ubPartialSlot[8];
        LocalTensor<float> ubScratchSlot = ubPartialSlot[16];
        bool hasPending = false;

        {
            const uint32_t cnt0 = (static_cast<uint64_t>(tileLen) < myTotalElems)
                ? tileLen : static_cast<uint32_t>(myTotalElems);
            LocalTensor<half> a0(TPosition::VECCALC, 0U * UB_BIG_SLOT_F16_BYTES, 5376);
            LocalTensor<half> b0(TPosition::VECCALC, 1U * UB_BIG_SLOT_F16_BYTES, 5376);
            LocalTensor<half> c0(TPosition::VECCALC, 2U * UB_BIG_SLOT_F16_BYTES, 5376);
            Issue1DLoad3<half>(a0, b0, c0, gm0, (0U < pinTiles1) ? gm1 : gm1Nc, gm2,
                               elemStart, cnt0, startAligned32B, 0U);
        }
        FastInitVecState();
        if (numTiles > 1U) {
            const uint64_t off1 = static_cast<uint64_t>(tileLen);
            const uint32_t cnt1 = (off1 + static_cast<uint64_t>(tileLen) <= myTotalElems)
                ? tileLen : static_cast<uint32_t>(myTotalElems - off1);
            LocalTensor<half> a1(TPosition::VECCALC, STAGE_F16_STRIDE + 0U * UB_BIG_SLOT_F16_BYTES, 5376);
            LocalTensor<half> b1(TPosition::VECCALC, STAGE_F16_STRIDE + 1U * UB_BIG_SLOT_F16_BYTES, 5376);
            LocalTensor<half> c1(TPosition::VECCALC, STAGE_F16_STRIDE + 2U * UB_BIG_SLOT_F16_BYTES, 5376);
            Issue1DLoad3<half>(a1, b1, c1, gm0, (1U < pinTiles1) ? gm1 : gm1Nc, gm2,
                               elemStart + off1, cnt1, startAligned32B, 1U);
        }

        for (uint32_t t = 0U; t < numTiles; ++t) {
            const uint32_t s = t & 1U;
            const uint32_t sBase = s * STAGE_F16_STRIDE;
            const uint64_t off = static_cast<uint64_t>(t) * static_cast<uint64_t>(tileLen);
            const uint32_t cnt = (off + static_cast<uint64_t>(tileLen) <= myTotalElems)
                ? tileLen : static_cast<uint32_t>(myTotalElems - off);
            const uint32_t cntAln16 = CeilAlignU32(cnt, 16U);
            LocalTensor<half> curAH(TPosition::VECCALC, sBase + 0U * UB_BIG_SLOT_F16_BYTES, 5376);
            LocalTensor<half> curBH(TPosition::VECCALC, sBase + 1U * UB_BIG_SLOT_F16_BYTES, 5376);
            LocalTensor<half> curCH(TPosition::VECCALC, sBase + 2U * UB_BIG_SLOT_F16_BYTES, 5376);
            LocalTensor<half> curOutH(TPosition::VECCALC, sBase + 3U * UB_BIG_SLOT_F16_BYTES + 128U, 5248);

            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            if (t >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
            }
            Mul(curOutH, curAH, curBH, cntAln16);
            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            Cast(ubBF, curBH, RoundMode::CAST_NONE, cnt);
            Cast(ubCF, curCH, RoundMode::CAST_NONE, cnt);
            if (t + 2U < numTiles) {
                const uint32_t nt = t + 2U;
                const uint64_t nOff = static_cast<uint64_t>(nt) * static_cast<uint64_t>(tileLen);
                const uint32_t nCnt = (nOff + static_cast<uint64_t>(tileLen) <= myTotalElems)
                    ? tileLen : static_cast<uint32_t>(myTotalElems - nOff);
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                Issue1DLoad3<half>(curAH, curBH, curCH, gm0,
                                   (nt < pinTiles1) ? gm1 : gm1Nc, gm2,
                                   elemStart + nOff, nCnt, startAligned32B, s);
            }

            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            Store1D<half>(gmOut0[elemStart + off], curOutH, cnt, startAligned32B);
            if (t + 2U < numTiles) {
                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
            }

            PipeBarrier<PIPE_V>();
            Mul(ubCF, ubBF, ubCF, cnt);
            PipeBarrier<PIPE_V>();

            uint32_t pos = 0U;
            while (pos < cnt) {
                const uint32_t take = ((cnt - pos) < colRem) ? (cnt - pos) : colRem;
                ReduceSubSliceF32(ubPartialSlot, ubCF, pos, take, ubTmp, ubScratchSlot);
                if (!hasPending) {
                    if (take == N) {
                        LocalTensor<float> dstS = ubOut1Blk[out1Cursor * 8U];
                        Adds(dstS, ubPartialSlot, 0.0f, 1);
                        PipeBarrier<PIPE_V>();
                        ++out1Cursor;
                    } else {
                        Adds(ubRowRun, ubPartialSlot, 0.0f, 1);
                        PipeBarrier<PIPE_V>();
                        hasPending = true;
                        colRem -= take;
                    }
                } else {
                    colRem -= take;
                    if (colRem == 0U) {
                        LocalTensor<float> dstS = ubOut1Blk[out1Cursor * 8U];
                        Add(dstS, ubRowRun, ubPartialSlot, 1);
                        PipeBarrier<PIPE_V>();
                        ++out1Cursor;
                        colRem = N;
                        hasPending = false;
                    } else {
                        Add(ubRowRun, ubRowRun, ubPartialSlot, 1);
                        PipeBarrier<PIPE_V>();
                    }
                }
                pos += take;

                if (out1Cursor == FP16_OUT1_BATCH) {
                    WholeReduceSum<float>(ubOut1F, ubOut1Blk, 1, static_cast<int32_t>(out1Cursor), 1, 1, 1);
                    PipeBarrier<PIPE_V>();
                    Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, out1Cursor);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    Store1D<half>(gmOut1[rowStart + out1Flushed], ubOut1H, out1Cursor,
                                  (((rowStart + out1Flushed) & 15U) == 0U) && ((out1Cursor & 15U) == 0U));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    out1Flushed += out1Cursor;
                    out1Cursor = 0U;
                }
            }
        }
        if (out1Cursor > 0U) {
            WholeReduceSum<float>(ubOut1F, ubOut1Blk, 1, static_cast<int32_t>(out1Cursor), 1, 1, 1);
            PipeBarrier<PIPE_V>();
            Cast(ubOut1H, ubOut1F, RoundMode::CAST_NONE, out1Cursor);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            Store1D<half>(gmOut1[rowStart + out1Flushed], ubOut1H, out1Cursor,
                          (((rowStart + out1Flushed) & 15U) == 0U) && ((out1Cursor & 15U) == 0U));
        }
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace NsConfusionMulGrad

#endif
