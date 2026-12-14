/*!
 * \file cmg_all.h
 * \brief ConfusionMulGrad ALL bucket kernels (axis=[0,1] / [], FP32 & FP16)
 */

#ifndef CMG_ALL_H
#define CMG_ALL_H

#include "confusion_mul_grad_common.h"

namespace NsConfusionMulGrad {

// Non-overlapping 3-stage fast vector reduction (count <= 16320, reuses retired tmpA/tmpB)
__aicore__ inline void ReduceAccF32ToSlot(LocalTensor<float>& dstSlot, LocalTensor<float>& srcF,
                                          LocalTensor<float>& tmpA, LocalTensor<float>& tmpB,
                                          uint32_t count)
{
    if (count <= 64U) {
        WholeReduceSum<float>(dstSlot, srcF, static_cast<int32_t>(count), 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    const uint32_t fReps0 = count >> 6U;
    const uint32_t rTail0 = count & 63U;
    BlockReduceSum<float>(tmpA, srcF, static_cast<int32_t>(fReps0), 64, 1, 1, 8);
    uint32_t curCnt = fReps0 * 8U;
    if (rTail0 > 0U) {
        WholeReduceSum<float>(tmpA[curCnt], srcF[fReps0 * 64U], static_cast<int32_t>(rTail0), 1, 1, 1, 8);
        curCnt += 1U;
    }
    PipeBarrier<PIPE_V>();
    if (curCnt <= 64U) {
        WholeReduceSum<float>(dstSlot, tmpA, static_cast<int32_t>(curCnt), 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    const uint32_t fReps1 = curCnt >> 6U;
    const uint32_t rTail1 = curCnt & 63U;
    BlockReduceSum<float>(tmpB, tmpA, static_cast<int32_t>(fReps1), 64, 1, 1, 8);
    uint32_t nextCnt = fReps1 * 8U;
    if (rTail1 > 0U) {
        WholeReduceSum<float>(tmpB[nextCnt], tmpA[fReps1 * 64U], static_cast<int32_t>(rTail1), 1, 1, 1, 8);
        nextCnt += 1U;
    }
    PipeBarrier<PIPE_V>();
    if (nextCnt > 64U) {
        const uint32_t fReps2 = nextCnt >> 6U;
        const uint32_t rTail2 = nextCnt & 63U;
        BlockReduceSum<float>(tmpA, tmpB, static_cast<int32_t>(fReps2), 64, 1, 1, 8);
        uint32_t cnt3 = fReps2 * 8U;
        if (rTail2 > 0U) {
            WholeReduceSum<float>(tmpA[cnt3], tmpB[fReps2 * 64U], static_cast<int32_t>(rTail2), 1, 1, 1, 8);
            cnt3 += 1U;
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(dstSlot, tmpA, static_cast<int32_t>(cnt3), 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    WholeReduceSum<float>(dstSlot, tmpB, static_cast<int32_t>(nextCnt), 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Load1DBulkTailF16(LocalTensor<half>& dst, const GlobalTensor<half>& src, uint32_t count)
{
    const uint32_t bulk = count & ~15U;
    if (bulk > 0U) {
        DataCopy(dst, src, bulk);
    }
    const uint32_t tail = count & 15U;
    if (tail > 0U) {
        LocalTensor<half> subDst = dst[bulk];
        Load1D<half>(subDst, src[bulk], tail, false, false);
    }
}

__aicore__ inline void Store1DBulkTailF16(const GlobalTensor<half>& dst, LocalTensor<half>& src, uint32_t count)
{
    const uint32_t bulk = count & ~15U;
    if (bulk > 0U) {
        DataCopy(dst, src, bulk);
    }
    const uint32_t tail = count & 15U;
    if (tail > 0U) {
        LocalTensor<half> subSrc = src[bulk];
        Store1D<half>(dst[bulk], subSrc, tail, false);
    }
}

// Cold tiny fallback for CMG_TPL_ALL_SMALL<half> (total <= 2048 or single-core), isolated out-of-line for L1I
static __aicore__ __attribute__((noinline)) void RunAllSmall1CHalfTinyFallback(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
    GM_ADDR out0Addr, GM_ADDR out1Addr, uint32_t total)
{
    GlobalTensor<half> gm0, gm1, gm2, gmOut0, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

    LocalTensor<half> sAH(TPosition::VECCALC, 0U, 16512);
    LocalTensor<half> sBH(TPosition::VECCALC, 33024U, 16512);
    LocalTensor<half> sCH(TPosition::VECCALC, 66048U, 16512);
    constexpr uint32_t ACC_BASE = 99328U;
    LocalTensor<float> sCF(TPosition::VECCALC, ACC_BASE, 16512);
    LocalTensor<float> sTmp(TPosition::VECCALC, 33024U, 2048);
    constexpr uint32_t OUT1_BASE = ACC_BASE + 66048U;
    LocalTensor<float> sOut1F(TPosition::VECCALC, OUT1_BASE, 16);
    LocalTensor<half> sOut1H(TPosition::VECCALC, OUT1_BASE + 64U, 16);

    Load1DBulkTailF16(sBH, gm1[0], total);
    Load1DBulkTailF16(sAH, gm0[0], total);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Load1DBulkTailF16(sCH, gm2[0], total);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    UltraFastInitVecState();
    uint32_t validAccLen = total;
    Duplicate<float>(sCF, 0.0f, CeilAlignU32(total, 16U));

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(sAH, sAH, sBH, total);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Store1DBulkTailF16(gmOut0[0], sAH, total);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    PipeBarrier<PIPE_V>();
    MulAddDst(sCF, sBH, sCH, static_cast<int32_t>(total));
    PipeBarrier<PIPE_V>();
    if (validAccLen > 8192U) {
        Add(sCF, sCF, sCF[8192], validAccLen - 8192U);
        PipeBarrier<PIPE_V>();
        validAccLen = 8192U;
    }
    ReduceSumF32ToSlot(sOut1F, sCF, sTmp, validAccLen);
    Cast(sOut1H, sOut1F, RoundMode::CAST_NONE, 1U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    Store1D<half>(gmOut1, sOut1H, 1U, false);
    PipeBarrier<PIPE_ALL>();
}

// =============================================================================
// 1. CMG_TPL_ALL_SMALL (AIV_ONLY, zero workspace, zero sync; strict single-load input1 + DB 2048-acc)
// =============================================================================
template <typename T>
__aicore__ inline void RunAllSmall1C(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
                                     GM_ADDR out0Addr, GM_ADDR out1Addr,
                                     GM_ADDR tiling)
{
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    GET_TILING_DATA_PTR_WITH_STRUCT(ConfusionMulGradTilingData, tdPtr, tiling);
    const uint32_t out0Workers = UnpackUsedCores(tdPtr->meta);
    if (blk >= out0Workers) {
        return;
    }
    const uint32_t total = tdPtr->param0;

    if constexpr (sizeof(T) == 4U) {
        if (blk != 0U) {
            return;
        }
        constexpr uint32_t maxTileCap = 8192U;
        const uint32_t tdParam1 = tdPtr->param1;
        const uint32_t tileLen = (tdParam1 > maxTileCap || tdParam1 == 0U) ? maxTileCap : tdParam1;
        GlobalTensor<float> gm0, gm1, gm2, gmOut0, gmOut1;
        gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
        gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
        gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
        gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
        gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));

        const uint32_t c0 = (tileLen < total) ? tileLen : total;
        constexpr uint32_t UB_SM8K_F32_BYTES = 33024U; // 64*512 + 256 (8256 floats, BG staggered)
        LocalTensor<float> ubA(TPosition::VECCALC, 0U * UB_SM8K_F32_BYTES, 8256);
        LocalTensor<float> ubB(TPosition::VECCALC, 1U * UB_SM8K_F32_BYTES, 8256);
        LocalTensor<float> ubC(TPosition::VECCALC, 2U * UB_SM8K_F32_BYTES, 8256);
        LocalTensor<float> ubAcc(TPosition::VECCALC, 3U * UB_SM8K_F32_BYTES, 8256);
        LocalTensor<float> ubOut1F(TPosition::VECCALC, 4U * UB_SM8K_F32_BYTES, 16);

        Issue1DLoad3<float>(ubA, ubB, ubC, gm0, gm1, gm2, 0ULL, c0, true, 0U, false);
        UltraFastInitVecState();
        const uint32_t validAccLen = (total < tileLen) ? total : tileLen;

        for (uint32_t off = 0U; off < total; off += tileLen) {
            const uint32_t cnt = (off + tileLen <= total) ? tileLen : (total - off);
            const bool offAln = (((off * 4U) & 31U) == 0U);
            if (off > 0U) {
                Issue1DLoad3<float>(ubA, ubB, ubC, gm0, gm1, gm2, off, cnt, offAln, 0U, false);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(ubA, ubA, ubB, cnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (off == 0U) {
                Mul(ubAcc, ubB, ubC, cnt);
            } else {
                Mul(ubC, ubB, ubC, cnt);
            }
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Store1D<float>(gmOut0[off], ubA, cnt, offAln);

            if (off > 0U) {
                PipeBarrier<PIPE_V>();
                Add(ubAcc, ubAcc, ubC, cnt);
            }
            PipeBarrier<PIPE_V>();

            if (off + tileLen < total) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
        Pow2FoldReduceF32InPlace(ubOut1F, ubAcc, validAccLen);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        Store1D<float>(gmOut1, ubOut1F, 1U, false);
        PipeBarrier<PIPE_ALL>();
    } else {
        if (out0Workers > 1U && total > 8192U) {
            // Strict single-load input1 on blk==0 (problem.md §4.3); idle AICs (blk=2,4,6) warm gm0/gm2/gmOut0+gmOut1 in L2.
            if (blk != 0U) {
                const uint32_t warmCnt = total & ~15U;
                if (blk == 2U || blk == 4U || blk == 6U) {
                    if (blk == 6U) {
                        GlobalTensor<uint64_t> gmOut1Pre;
                        gmOut1Pre.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(out1Addr));
                        DataCachePreload(gmOut1Pre, static_cast<int64_t>(0));
                    }
                    GlobalTensor<half> gmPre;
                    gmPre.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
                        (blk == 2U) ? in0Addr : ((blk == 4U) ? in2Addr : out0Addr)));
                    LocalTensor<half> ubPre(TPosition::VECCALC, 0U, 16512);
                    DataCopy(ubPre, gmPre[0], warmCnt);
                }
                return;
            }

            GlobalTensor<half> gm0, gm1, gm2, gmOut0, gmOut1;
            gm0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in0Addr));
            gm1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in1Addr));
            gm2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(in2Addr));
            gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
            gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

            // Zero-loop 3-wave contiguous UB (4096 + 4096 + merged tail w2):
            //   - Fast 16 KiB Wave-0 start + back-to-back MTE2 FIFO (0 loop/branch, 3 stores instead of 4!)
            //   - Level-0 MulAddDst<float,half,false> + 4096-float ubAcc -> 3-inst reduction (4096->512->64->1)
            constexpr uint32_t CHUNK = 4096U;
            LocalTensor<half> ubA(TPosition::VECCALC, 0U, 16512);         //    0 mod 1536 (b 0.. 7, E)
            LocalTensor<half> ubB(TPosition::VECCALC, 33024U, 16512);     //  768 mod 1536 (b24..31, O)
            LocalTensor<half> ubC(TPosition::VECCALC, 66176U, 16512);     //  128 mod 1536 (b 4..11, +128B stagger)
            LocalTensor<float> ubAcc(TPosition::VECCALC, 99712U, CHUNK);  // 1408 mod 1536 (b44.. 3, ends 116,096)
            LocalTensor<float> ubTmpA(TPosition::VECCALC, 116224U, 512);  // 1024 mod 1536 (b32..39, E)
            LocalTensor<float> ubTmpB(TPosition::VECCALC, 118528U, 64);   //  256 mod 1536 (b 8..15, O)
            LocalTensor<float> ubOut1F(TPosition::VECCALC, 119040U, 16);  //  768 mod 1536 (b24..31, O)
            LocalTensor<half> ubOut1H(TPosition::VECCALC, 119296U, 16);   // 1024 mod 1536 (b32..39, E)

            const uint32_t w2 = total - 8192U;                            // [1..8192], merges odd tail into wave 2!

            // Issue Wave 0 (4096), Wave 1 (4096), and Wave 2 (w2) back-to-back into MTE2 FIFO (0 stalls!)
            DataCopy(ubB, gm1[0], CHUNK);
            DataCopy(ubA, gm0[0], CHUNK);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(ubC, gm2[0], CHUNK);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            DataCopy(ubB[CHUNK], gm1[CHUNK], CHUNK);
            DataCopy(ubA[CHUNK], gm0[CHUNK], CHUNK);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            DataCopy(ubC[CHUNK], gm2[CHUNK], CHUNK);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);

            DataCopyExtParams cp2{1U, w2 << 1U, 0U, 0U, 0U};
            DataCopyPadExtParams<half> pp2{false, 0U, 0U, static_cast<half>(0)};
            DataCopyPad(ubB[8192], gm1[8192], cp2, pp2);
            DataCopyPad(ubA[8192], gm0[8192], cp2, pp2);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            DataCopyPad(ubC[8192], gm2[8192], cp2, pp2);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);

            UltraFastInitVecState();
            Duplicate<float, false>(ubAcc, 0.0f, 64ULL, 64U, 1U, 8U);
            const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
            const BinaryRepeatParams rpMla{1U, 1U, 1U, 8U, 4U, 4U};

            // Wave 0 compute
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul<half, false>(ubA, ubA, ubB, 128ULL, 32U, rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmOut0[0], ubA, CHUNK);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            PipeBarrier<PIPE_V>();
            MulAddDst<float, half, false>(ubAcc, ubB, ubC, 64ULL, 64U, rpMla);

            // Wave 1 compute
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            Mul<half, false>(ubA[CHUNK], ubA[CHUNK], ubB[CHUNK], 128ULL, 32U, rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(gmOut0[CHUNK], ubA[CHUNK], CHUNK);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            PipeBarrier<PIPE_V>();
            MulAddDst<float, half, false>(ubAcc, ubB[CHUNK], ubC[CHUNK], 64ULL, 64U, rpMla);

            // Wave 2 compute (merges tail cleanly into 4096-float ubAcc!)
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
            Mul<half, false>(ubA[8192], ubA[8192], ubB[8192], 128ULL,
                             static_cast<uint8_t>((w2 + 127U) >> 7U), rp8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopyPad(gmOut0[8192], ubA[8192], cp2);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            PipeBarrier<PIPE_V>();
            uint32_t w2Pos = 8192U;
            uint32_t w2Rem = w2;
            if (w2Rem >= CHUNK) {
                MulAddDst<float, half, false>(ubAcc, ubB[8192], ubC[8192], 64ULL, 64U, rpMla);
                PipeBarrier<PIPE_V>();
                w2Pos = 12288U;
                w2Rem -= CHUNK;
            }
            const uint32_t rFull = w2Rem >> 6U;
            const uint32_t rTail = w2Rem & 63U;
            if (rFull > 0U) {
                MulAddDst<float, half, false>(ubAcc, ubB[w2Pos], ubC[w2Pos], 64ULL,
                                              static_cast<uint8_t>(rFull), rpMla);
            }
            if (rTail > 0U) {
                const uint32_t tOff = w2Pos + (rFull << 6U);
                set_vector_mask(0ULL, (1ULL << rTail) - 1ULL);
                MulAddDst<float, half, false>(ubAcc[rFull << 6U], ubB[tOff], ubC[tOff], rTail, 1U, rpMla);
                set_vector_mask(~0ULL, ~0ULL);
            }
            PipeBarrier<PIPE_V>();

            // 3-instruction zero-branch full-mask reduction: 4096 -> 512 -> 64 -> 1
            BlockReduceSum<float, false>(ubTmpA, ubAcc, 64, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum<float, false>(ubTmpB, ubTmpA, 8, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float, false>(ubOut1F, ubTmpB, 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 1ULL);
            Cast<half, float, false>(ubOut1H, ubOut1F, RoundMode::CAST_NONE, 64ULL, 1U,
                                     UnaryRepeatParams{1U, 1U, 4U, 8U});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopyExtParams stOut1{1U, 2U, 0U, 0U, 0U};
            DataCopyPad(gmOut1, ubOut1H, stOut1);
            return;
        }
        if (blk != 0U) {
            return;
        }
        RunAllSmall1CHalfTinyFallback(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, total);
    }
}

// =============================================================================
// Global 32 KiB (8192f = 2x4096 ATen Level-1 SB) Lockstep Tile-Cyclic Long-Row F32 Kernel
//   - All usedCores sweep [t*usedCores*32KiB .. (t+1)*usedCores*32KiB) in lockstep (exact 32KiB aligned, 0 skewTile0!)
//   - Law-3 ubC[t+1]-first MTE2 FIFO ordering + double-buffered 128B SB writeback to L2-resident gmWs
//   - Parallel Phase 2 across all usedCores (32B-aligned 8-row chunks, exact ATen Radix-16 bitDiff == 0)
// =============================================================================
static __aicore__ __attribute__((noinline)) void RunRowLongBalancedSbF32(
    GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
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
    const uint32_t tilesPerRow = td.param0;
    const uint32_t coreWsStride = td.param1;
    const uint32_t totalTiles = td.param2;
    const uint32_t numTiles = (blk < totalTiles) ? ((totalTiles - 1U - blk) / usedCores + 1U) : 0U;

    const uint64_t elemStart = static_cast<uint64_t>(blk) << 13U;
    const uint64_t tileStep = static_cast<uint64_t>(usedCores) << 13U;
    const uint64_t inBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * 4ULL;
    const uint64_t wsCoreBase = static_cast<uint64_t>(blk) * static_cast<uint64_t>(coreWsStride);

    GlobalTensor<float> gm0, gm1, gm1Nc, gm2, gmOut0, gmOut0Nc, gmOut1, gmWs;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
    gmOut0Nc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out1Addr));
    gmWs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

    constexpr uint32_t TILE_BYTES = 32768U;                      // 8192 floats (EVEN)
    constexpr uint32_t B_BASE = 3U * TILE_BYTES + 256U;          // 98,560 B (ODD)
    constexpr uint32_t T_BASE = B_BASE + 2U * TILE_BYTES;        // 164,096 B (ODD, disjoint from ubC EVEN!)
    constexpr uint32_t SB_BUF_TILES = 128U;                      // 128 tiles x 32f = 4096f = 16 KiB full-line burst!

    LocalTensor<float> ubAO0(TPosition::VECCALC, 0U * TILE_BYTES, 8192);
    LocalTensor<float> ubAO1(TPosition::VECCALC, 1U * TILE_BYTES, 8192);
    LocalTensor<float> ubC(TPosition::VECCALC, 2U * TILE_BYTES, 8192);
    LocalTensor<float> ubB0(TPosition::VECCALC, B_BASE + 0U * TILE_BYTES, 8192);
    LocalTensor<float> ubB1(TPosition::VECCALC, B_BASE + 1U * TILE_BYTES, 8192);
    LocalTensor<float> ubCur256(TPosition::VECCALC, T_BASE + 0U, 512);          // 164,096 .. 166,144 (ODD)
    LocalTensor<float> ubSbBuf(TPosition::VECCALC, T_BASE + 2304U, 4096);       // 166,400 .. 182,784 (EVEN < 187,424 B)

    uint32_t pinTilesOut0 = numTiles;
    const uint32_t pinTiles1 = ConfigureCmgL2Cache<float>(
        gm0, gm1, gm1Nc, gm2, gmOut0, gmOut0Nc,
        inBytes, usedCores, 32768ULL, numTiles, pinTilesOut0, true, true);

    if (numTiles > 0U) {
        DataCopy(ubB0, (0U < pinTiles1) ? gm1[elemStart] : gm1Nc[elemStart], 8192U);
        DataCopy(ubAO0, gm0[elemStart], 8192U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(ubC, gm2[elemStart], 8192U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }
    if (numTiles > 1U) {
        const uint64_t off1 = elemStart + tileStep;
        DataCopy(ubB1, (1U < pinTiles1) ? gm1[off1] : gm1Nc[off1], 8192U);
        DataCopy(ubAO1, gm0[off1], 8192U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
    FastInitVecState();

    const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
    const BinaryRepeatParams rpInit256{1U, 1U, 1U, 2U, 32U, 32U};
    const BinaryRepeatParams rpAcc256{1U, 1U, 1U, 2U, 2U, 32U};

    uint64_t gmOff = elemStart;
    uint32_t sbBufCnt = 0U;
    uint32_t sbFlushed = 0U;

    #pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t s = t & 1U;
        LocalTensor<float>& curAO = (s == 0U) ? ubAO0 : ubAO1;
        LocalTensor<float>& curB = (s == 0U) ? ubB0 : ubB1;
        const bool hasNext1 = (t + 1U < numTiles);
        const bool hasNext2 = (t + 2U < numTiles);

        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
        Mul<float, false>(curAO, curAO, curB, 64ULL, 128U, rp8);
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
        WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
        DataCopy((t < pinTilesOut0) ? gmOut0[gmOff] : gmOut0Nc[gmOff], curAO, 8192U);
        if (hasNext2) {
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        Mul<float, false>(ubC, curB, ubC, 64ULL, 128U, rp8);
        if (hasNext2) {
            SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
        }
        PipeBarrier<PIPE_V>();

        // Level 0: 32 blocks of 256 floats -> 32 x 16 floats in ubCur256
        set_vector_mask(0ULL, 0xFFFFULL);
        Add<float, false>(ubCur256, ubC, ubC[16], 16ULL, 32U, rpInit256);
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (uint32_t q = 2U; q < 16U; ++q) {
            Add<float, false>(ubCur256, ubCur256, ubC[q * 16U], 16ULL, 32U, rpAcc256);
            PipeBarrier<PIPE_V>();
        }

        // Law 3 MTE2 FIFO Ordering: strictly issue ubC[t+1] BEFORE curB/curAO[t+2]
        if (hasNext1) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopy(ubC, gm2[gmOff + tileStep], 8192U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        if (hasNext2) {
            const uint32_t nt2 = t + 2U;
            const uint64_t off2 = gmOff + (tileStep << 1U);
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
            DataCopy(curB, (nt2 < pinTiles1) ? gm1[off2] : gm1Nc[off2], 8192U);
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
            DataCopy(curAO, gm0[off2], 8192U);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
        }

        // Level 1: 2 ATen super-blocks -> accumulate in 16 KiB UB buffer (only 2-3 16 KiB bursts per core!)
        LocalTensor<float> curSbOut = ubSbBuf[sbBufCnt << 5U];
        Add<float, false>(curSbOut, ubCur256, ubCur256[16], 16ULL, 2U, rpInit256);
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (uint32_t b = 2U; b < 16U; ++b) {
            Add<float, false>(curSbOut, curSbOut, ubCur256[b * 16U], 16ULL, 2U, rpAcc256);
            PipeBarrier<PIPE_V>();
        }
        set_vector_mask(~0ULL, ~0ULL);
        ++sbBufCnt;
        if ((sbBufCnt == SB_BUF_TILES) || (!hasNext1)) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
            DataCopy(gmWs[wsCoreBase + (static_cast<uint64_t>(sbFlushed) << 5U)], ubSbBuf, sbBufCnt << 5U);
            sbFlushed += sbBufCnt;
            sbBufCnt = 0U;
            if (hasNext1) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            }
        }

        gmOff += tileStep;
    }

    // Hardware cross-core barrier waits for all cores' gmOut0 and gmWs MTE3 writes
    CrossCoreSetFlag<0, PIPE_MTE3>(14);
    CrossCoreWaitFlag(14);

    // Parallel Phase 2 across ALL usedCores (8-row 32B-aligned contiguous row batches -> bit-exact ATen Level-2)
    const uint32_t groupsPerRound = usedCores / tilesPerRow;
    const uint32_t totalRounds = (M + groupsPerRound - 1U) / groupsPerRound;
    const uint32_t roundUnit = ((groupsPerRound & 7U) == 0U) ? 1U :
                               (((groupsPerRound & 3U) == 0U) ? 2U :
                                (((groupsPerRound & 1U) == 0U) ? 4U : 8U));
    const uint32_t totalChunks = (totalRounds + roundUnit - 1U) / roundUnit;
    const uint32_t baseC = totalChunks / usedCores;
    const uint32_t extraC = totalChunks % usedCores;
    const uint32_t myChunkStart = blk * baseC + ((blk < extraC) ? blk : extraC);
    const uint32_t myChunks = baseC + ((blk < extraC) ? 1U : 0U);
    const uint32_t tStart = myChunkStart * roundUnit;
    if (myChunks == 0U || tStart >= totalRounds) {
        return;
    }
    const uint32_t tEndRaw = tStart + myChunks * roundUnit;
    const uint32_t tEnd = (tEndRaw > totalRounds) ? totalRounds : tEndRaw;

    uint32_t maxBatchT = 32U / groupsPerRound;
    const uint32_t ubBatchCap = 256U / usedCores;
    if (maxBatchT > ubBatchCap) maxBatchT = ubBatchCap;
    if (maxBatchT == 0U) maxBatchT = 1U;
    const uint8_t dstRowStride = static_cast<uint8_t>(groupsPerRound << 1U);
    const BinaryRepeatParams rpP2Init{1U, 1U, 1U, dstRowStride, 4U, 4U};
    const BinaryRepeatParams rpP2Acc{1U, 1U, 1U, dstRowStride, dstRowStride, 4U};

    #pragma clang loop unroll(disable)
    for (uint32_t tPos = tStart; tPos < tEnd; tPos += maxBatchT) {
        const uint32_t curT = (tPos + maxBatchT <= tEnd) ? maxBatchT : (tEnd - tPos);
        const uint32_t rPos = tPos * groupsPerRound;
        const uint32_t remRows = M - rPos;
        const uint32_t curRows = (curT * groupsPerRound <= remRows) ? (curT * groupsPerRound) : remRows;
        const uint32_t sliceElems = curT << 5U;

        #pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < usedCores; ++c) {
            DataCopy(ubB0[c * sliceElems],
                     gmWs[static_cast<uint64_t>(c) * static_cast<uint64_t>(coreWsStride) +
                          (static_cast<uint64_t>(tPos) << 5U)],
                     sliceElems);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

        SetMaskNorm();
        set_vector_mask(0ULL, 0xFFFFULL);
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0U; g < groupsPerRound; ++g) {
            LocalTensor<float> dstG = ubAO0[g * 16U];
            const uint32_t cBase = g * tilesPerRow;
            LocalTensor<float> src0 = ubB0[cBase * sliceElems];
            Add<float, false>(dstG, src0, src0[16], 16ULL, static_cast<uint8_t>(curT), rpP2Init);
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t k = 1U; k < tilesPerRow; ++k) {
                LocalTensor<float> srcK = ubB0[(cBase + k) * sliceElems];
                Add<float, false>(dstG, dstG, srcK, 16ULL, static_cast<uint8_t>(curT), rpP2Acc);
                PipeBarrier<PIPE_V>();
                Add<float, false>(dstG, dstG, srcK[16], 16ULL, static_cast<uint8_t>(curT), rpP2Acc);
                PipeBarrier<PIPE_V>();
            }
        }
        set_vector_mask(~0ULL, ~0ULL);
        FastFoldTot16ToScalarF32(ubB1, ubAO0, ubAO1, curRows);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        Store1D<float>(gmOut1[rPos], ubB1, curRows, ((rPos & 7U) == 0U) && ((curRows & 7U) == 0U));
        if (tPos + maxBatchT < tEnd) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        } else {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
    }
}

// =============================================================================
// 2. CMG_TPL_ALL_MULTI (MIX_AIV_1_0):
//    FP32: 32KiB (8192f = 8x4KiB page) 5-slot split-event decoupled MTE2/MTE3
//          + global cyclic cross-core DRAM row coalescing + 16-tile TwoSum
//    FP16: 11.25KiB double-buffered MulAddDst + fast reduction
//    Also serves axis=[1] M<coreLim row-group fallback (isRowGroup) & 4096-SB balanced long rows
// =============================================================================
template <typename T>
__aicore__ inline void RunAllMulti(GM_ADDR in0Addr, GM_ADDR in1Addr, GM_ADDR in2Addr,
                                   GM_ADDR out0Addr, GM_ADDR out1Addr, GM_ADDR workspace,
                                   const ConfusionMulGradTilingData& td)
{
    if constexpr (sizeof(T) == 4U) {
        if ((UnpackFlags(td.meta) & 32U) != 0U) {
            RunRowLongBalancedSbF32(in0Addr, in1Addr, in2Addr, out0Addr, out1Addr, workspace, td);
            return;
        }
    }
    const uint32_t usedCores = UnpackUsedCores(td.meta);
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    if (blk >= usedCores) {
        return;
    }

    const uint32_t flags = UnpackFlags(td.meta);
    const bool isRowGroup = ((flags & 16U) != 0U);
    const bool isPageSplit = ((flags & 64U) != 0U);
    const uint32_t baseChunks = td.param0;
    const uint32_t extraChunks = td.param1;
    const uint32_t groupSize = td.param2;
    const uint32_t rawTileLen = UnpackParam3(td.meta);
    const uint32_t tileLen = (sizeof(T) == 4U && rawTileLen > 8192U) ? 8192U : rawTileLen;
    constexpr uint32_t ALIGN_E = AlignElems32B<T>();

    const uint32_t rowIdx = isRowGroup ? (blk / groupSize) : 0U;
    const uint32_t gid = isRowGroup ? (blk % groupSize) : blk;

    const uint64_t totalElemsAll = static_cast<uint64_t>(td.mDim) * static_cast<uint64_t>(td.nDim);
    const uint64_t inBytes = totalElemsAll * static_cast<uint64_t>(sizeof(T));
    const bool useGlobalCyclic = (sizeof(T) == 4U) && (!isRowGroup) && isPageSplit;

    uint64_t elemStart = 0ULL;
    uint64_t myLen64 = 0ULL;
    uint64_t tileStep = static_cast<uint64_t>(tileLen);
    uint64_t elemLimit = 0ULL;
    uint32_t numTiles = 0U;
    if (useGlobalCyclic) {
        const uint64_t totalTiles64 = (totalElemsAll + static_cast<uint64_t>(tileLen) - 1ULL) /
                                      static_cast<uint64_t>(tileLen);
        elemStart = static_cast<uint64_t>(gid) * static_cast<uint64_t>(tileLen);
        tileStep = static_cast<uint64_t>(usedCores) * static_cast<uint64_t>(tileLen);
        elemLimit = totalElemsAll;
        numTiles = (static_cast<uint64_t>(gid) < totalTiles64)
            ? static_cast<uint32_t>((totalTiles64 - 1ULL - static_cast<uint64_t>(gid)) /
                                    static_cast<uint64_t>(usedCores) + 1ULL)
            : 0U;
    } else if (!isRowGroup) {
        const uint64_t splitUnit = isPageSplit ? static_cast<uint64_t>(ALIGN_E * 128U)
                                               : static_cast<uint64_t>(ALIGN_E);
        const uint64_t chunkStart = static_cast<uint64_t>(gid) * static_cast<uint64_t>(baseChunks) +
                                    static_cast<uint64_t>((gid < extraChunks) ? gid : extraChunks);
        const uint64_t myChunks = static_cast<uint64_t>(baseChunks) + ((gid < extraChunks) ? 1ULL : 0ULL);
        elemStart = chunkStart * splitUnit;
        const uint64_t elemEnd = (elemStart + myChunks * splitUnit > totalElemsAll)
            ? totalElemsAll : (elemStart + myChunks * splitUnit);
        myLen64 = (elemStart < totalElemsAll) ? (elemEnd - elemStart) : 0ULL;
        elemLimit = elemStart + myLen64;
        numTiles = (myLen64 > 0ULL)
            ? static_cast<uint32_t>((myLen64 + static_cast<uint64_t>(tileLen) - 1ULL) / static_cast<uint64_t>(tileLen))
            : 0U;
    } else {
        const uint32_t N = td.nDim;
        const uint32_t chunkStart = gid * baseChunks + ((gid < extraChunks) ? gid : extraChunks);
        const uint32_t myChunks = baseChunks + ((gid < extraChunks) ? 1U : 0U);
        const uint32_t colStart = chunkStart * ALIGN_E;
        const uint32_t colEnd = (colStart + myChunks * ALIGN_E > N) ? N : (colStart + myChunks * ALIGN_E);
        elemStart = static_cast<uint64_t>(rowIdx) * static_cast<uint64_t>(N) + static_cast<uint64_t>(colStart);
        myLen64 = (colStart < N) ? static_cast<uint64_t>(colEnd - colStart) : 0ULL;
        elemLimit = elemStart + myLen64;
        numTiles = (myLen64 > 0ULL)
            ? static_cast<uint32_t>((myLen64 + static_cast<uint64_t>(tileLen) - 1ULL) / static_cast<uint64_t>(tileLen))
            : 0U;
    }

    GlobalTensor<T> gm0, gm1, gm1Nc, gm2, gmOut0, gmOut0Nc, gmOut1;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in0Addr));
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm1Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in1Addr));
    gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in2Addr));
    gmOut0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut0Nc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out0Addr));
    gmOut1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out1Addr));

    GlobalTensor<float> gmWsF;
    gmWsF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

    const bool startAligned32B = (((elemStart * static_cast<uint64_t>(sizeof(T))) & 31ULL) == 0ULL) &&
                                 (((tileStep * static_cast<uint64_t>(sizeof(T))) & 31ULL) == 0ULL);
    const bool fullAligned32B = startAligned32B && (!isRowGroup) &&
                                (((totalElemsAll * static_cast<uint64_t>(sizeof(T))) & 31ULL) == 0ULL);
    const uint64_t tileBytes = static_cast<uint64_t>(tileLen) * static_cast<uint64_t>(sizeof(T));
    uint32_t pinTilesOut0 = numTiles;
    const uint32_t pinTiles1 = ConfigureCmgL2Cache<T>(
        gm0, gm1, gm1Nc, gm2, gmOut0, gmOut0Nc, inBytes, usedCores, tileBytes, numTiles,
        pinTilesOut0, fullAligned32B, true);

    float myHi = 0.0f;
    float myLo = 0.0f;

    if constexpr (sizeof(T) == 4U) {
        constexpr uint32_t TILE_BYTES = 32768U;                                   // 8192 floats (8x4KiB pages, EVEN)
        constexpr uint32_t B_BASE = 3U * TILE_BYTES + 256U;                       // 98,560 B (BG 8, ODD)
        constexpr uint32_t ACC_BASE = B_BASE + 2U * TILE_BYTES;                   // 164,096 B (BG 8, ODD)
        LocalTensor<float> ubAO0(TPosition::VECCALC, 0U * TILE_BYTES, 8192);      // [0 .. 32,768), EVEN
        LocalTensor<float> ubAO1(TPosition::VECCALC, 1U * TILE_BYTES, 8192);      // [32,768 .. 65,536), EVEN
        LocalTensor<float> ubC(TPosition::VECCALC, 2U * TILE_BYTES, 8192);        // [65,536 .. 98,304), EVEN
        LocalTensor<float> ubB0(TPosition::VECCALC, B_BASE + 0U * TILE_BYTES, 8192); // [98,560 .. 131,328), ODD
        LocalTensor<float> ubB1(TPosition::VECCALC, B_BASE + 1U * TILE_BYTES, 8192); // [131,328 .. 164,096), ODD
        LocalTensor<float> ubFastAcc(TPosition::VECCALC, ACC_BASE + 0U, 2048);    // [164,096 .. 172,288), ODD
        LocalTensor<float> ubAccHi(TPosition::VECCALC, ACC_BASE + 8448U, 256);    // [172,544 .. 173,568), EVEN
        LocalTensor<float> ubAccLo(TPosition::VECCALC, ACC_BASE + 9472U, 256);    // [173,568 .. 174,592), EVEN
        LocalTensor<float> ubScrT(TPosition::VECCALC, ACC_BASE + 10752U, 256);    // [174,848 .. 175,872), ODD
        LocalTensor<float> ubScrV(TPosition::VECCALC, ACC_BASE + 11776U, 256);    // [175,872 .. 176,896), ODD

        if (numTiles > 0U) {
            const uint32_t c0 = (elemStart + static_cast<uint64_t>(tileLen) <= elemLimit)
                ? tileLen : static_cast<uint32_t>(elemLimit - elemStart);
            const bool pad0 = ((c0 & 7U) != 0U);
            Load1D<float>(ubB0, (0U < pinTiles1) ? gm1[elemStart] : gm1Nc[elemStart], c0, startAligned32B, pad0);
            Load1D<float>(ubAO0, gm0[elemStart], c0, startAligned32B, false);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Load1D<float>(ubC, gm2[elemStart], c0, startAligned32B, pad0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        if (numTiles > 1U) {
            const uint64_t off1 = elemStart + tileStep;
            const uint32_t c1 = (off1 + static_cast<uint64_t>(tileLen) <= elemLimit)
                ? tileLen : static_cast<uint32_t>(elemLimit - off1);
            const bool pad1 = ((c1 & 7U) != 0U);
            Load1D<float>(ubB1, (1U < pinTiles1) ? gm1[off1] : gm1Nc[off1], c1, startAligned32B, pad1);
            Load1D<float>(ubAO1, gm0[off1], c1, startAligned32B, false);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        FastInitVecState();
        Duplicate<float>(ubAccHi, 0.0f, 256);
        Duplicate<float>(ubAccLo, 0.0f, 256);
        PipeBarrier<PIPE_V>();

        bool epochEmpty = true;
        for (uint32_t t = 0U; t < numTiles; ++t) {
            const uint32_t s = t & 1U;
            LocalTensor<float>& curAO = (s == 0U) ? ubAO0 : ubAO1;
            LocalTensor<float>& curB = (s == 0U) ? ubB0 : ubB1;

            const uint64_t gmOff = elemStart + static_cast<uint64_t>(t) * tileStep;
            const uint32_t cnt = (gmOff + static_cast<uint64_t>(tileLen) <= elemLimit)
                ? tileLen : static_cast<uint32_t>(elemLimit - gmOff);
            const uint32_t cntAln = CeilAlignU32(cnt, 8U);

            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            Mul(curAO, curAO, curB, cnt);
            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            Store1D<float>((t < pinTilesOut0) ? gmOut0[gmOff] : gmOut0Nc[gmOff], curAO, cnt, startAligned32B);
            if (t + 2U < numTiles) {
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            Mul(ubC, curB, ubC, cntAln);
            if (t + 2U < numTiles) {
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
            }
            PipeBarrier<PIPE_V>();

            if (cntAln == 8192U) {
                if (epochEmpty) {
                    Add(ubFastAcc, ubC, ubC[2048], 2048U);
                    PipeBarrier<PIPE_V>();
                    Add(ubFastAcc, ubFastAcc, ubC[4096], 2048U);
                    PipeBarrier<PIPE_V>();
                    Add(ubFastAcc, ubFastAcc, ubC[6144], 2048U);
                    epochEmpty = false;
                } else {
                    Add(ubFastAcc, ubFastAcc, ubC, 2048U);
                    PipeBarrier<PIPE_V>();
                    Add(ubFastAcc, ubFastAcc, ubC[2048], 2048U);
                    PipeBarrier<PIPE_V>();
                    Add(ubFastAcc, ubFastAcc, ubC[4096], 2048U);
                    PipeBarrier<PIPE_V>();
                    Add(ubFastAcc, ubFastAcc, ubC[6144], 2048U);
                }
                PipeBarrier<PIPE_V>();
            } else {
                if (epochEmpty) {
                    Duplicate<float>(ubFastAcc, 0.0f, 2048);
                    PipeBarrier<PIPE_V>();
                    epochEmpty = false;
                }
                for (uint32_t pos = 0U; pos < cntAln; pos += 2048U) {
                    const uint32_t step = (pos + 2048U <= cntAln) ? 2048U : (cntAln - pos);
                    Add(ubFastAcc, ubFastAcc, ubC[pos], step);
                    PipeBarrier<PIPE_V>();
                }
            }

            if (t + 1U < numTiles) {
                const uint32_t nt1 = t + 1U;
                const uint64_t off1 = elemStart + static_cast<uint64_t>(nt1) * tileStep;
                const uint32_t cnt1 = (off1 + static_cast<uint64_t>(tileLen) <= elemLimit)
                    ? tileLen : static_cast<uint32_t>(elemLimit - off1);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                Load1D<float>(ubC, gm2[off1], cnt1, startAligned32B, ((cnt1 & 7U) != 0U));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (t + 2U < numTiles) {
                const uint32_t nt2 = t + 2U;
                const uint64_t off2 = elemStart + static_cast<uint64_t>(nt2) * tileStep;
                const uint32_t cnt2 = (off2 + static_cast<uint64_t>(tileLen) <= elemLimit)
                    ? tileLen : static_cast<uint32_t>(elemLimit - off2);
                const bool pad2 = ((cnt2 & 7U) != 0U);
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
                Load1D<float>(curB, (nt2 < pinTiles1) ? gm1[off2] : gm1Nc[off2], cnt2, startAligned32B, pad2);
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
                Load1D<float>(curAO, gm0[off2], cnt2, startAligned32B, false);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            }

            if (((t + 1U) & 15U) == 0U || (t + 1U == numTiles)) {
                Add(ubFastAcc, ubFastAcc, ubFastAcc[1024], 1024U);
                PipeBarrier<PIPE_V>();
                Add(ubFastAcc, ubFastAcc, ubFastAcc[512], 512U);
                PipeBarrier<PIPE_V>();
                Add(ubFastAcc, ubFastAcc, ubFastAcc[256], 256U);
                PipeBarrier<PIPE_V>();
                VecTwoSumAddInPlace(ubAccHi, ubAccLo, ubFastAcc, ubScrT, ubScrV, 256U);
                epochEmpty = true;
            }
        }
        if (numTiles > 0U) {
            FinalizeTwoSumVec(ubAccHi, ubAccLo, ubScrT, ubScrV, 256U, 0.0f, 0.0f, myHi, myLo);
        }

        LocalTensor<float>& ubWsBuf = ubFastAcc;
        ubWsBuf.SetValue(0U, myHi);
        ubWsBuf.SetValue(1U, myLo);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        DataCopy(gmWsF[blk * 8U], ubWsBuf, 8U);

        CrossCoreSetFlag<0, PIPE_MTE3>(14);
        CrossCoreWaitFlag(14);

        if (gid == 0U) {
            const uint32_t readFloats = groupSize * 8U;
            DataCopy(ubWsBuf, gmWsF[rowIdx * groupSize * 8U], readFloats);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
            float totHi = 0.0f, totLo = 0.0f;
            for (uint32_t g = 0U; g < groupSize; ++g) {
                ScalarTwoSumMerge(totHi, totLo, ubWsBuf.GetValue(g * 8U), ubWsBuf.GetValue(g * 8U + 1U));
            }
            ubWsBuf.SetValue(0U, totHi + totLo);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
            Store1D<float>(gmOut1[rowIdx], ubWsBuf, 1U, false);
            PipeBarrier<PIPE_ALL>();
        }
    } else {
        constexpr uint32_t UB_SLOT11K_F16_BYTES = 23296U; // 45*512 + 256 (11648 half, BG staggered)
        LocalTensor<half> ubAH[2] = {
            LocalTensor<half>(TPosition::VECCALC, 0U * UB_SLOT11K_F16_BYTES, 11648),
            LocalTensor<half>(TPosition::VECCALC, 3U * UB_SLOT11K_F16_BYTES, 11648)};
        LocalTensor<half> ubBH[2] = {
            LocalTensor<half>(TPosition::VECCALC, 1U * UB_SLOT11K_F16_BYTES, 11648),
            LocalTensor<half>(TPosition::VECCALC, 4U * UB_SLOT11K_F16_BYTES, 11648)};
        LocalTensor<half> ubCH[2] = {
            LocalTensor<half>(TPosition::VECCALC, 2U * UB_SLOT11K_F16_BYTES, 11648),
            LocalTensor<half>(TPosition::VECCALC, 5U * UB_SLOT11K_F16_BYTES, 11648)};
        constexpr uint32_t ACC_BASE = 6U * UB_SLOT11K_F16_BYTES; // 139,776 B (bank 0, disjoint from s=0/1 B/C)
        LocalTensor<float> ubAcc(TPosition::VECCALC, ACC_BASE, 11520);        // 46,080 B -> 185,856 B
        constexpr uint32_t WS_BASE = ACC_BASE + 46080U;                       // 185,856 B
        LocalTensor<float> ubWsBuf(TPosition::VECCALC, WS_BASE, 512);         // 2,048 B -> ends 187,904 B (DataCopy only)
        LocalTensor<float> ubTmpA(TPosition::VECCALC, 1U * UB_SLOT11K_F16_BYTES, 2048);
        LocalTensor<float> ubTmpB(TPosition::VECCALC, 2U * UB_SLOT11K_F16_BYTES, 2048);
        LocalTensor<half> ubOut1H(TPosition::VECCALC, 2U * UB_SLOT11K_F16_BYTES + 8192U, 16); // 54,784 B (< 187,424 B)

        if (numTiles > 0U) {
            const uint32_t cnt0 = (static_cast<uint64_t>(tileLen) < myLen64)
                ? tileLen : static_cast<uint32_t>(myLen64);
            Issue1DLoad3<half>(ubAH[0], ubBH[0], ubCH[0], gm0, (0U < pinTiles1) ? gm1 : gm1Nc, gm2,
                               elemStart, cnt0, startAligned32B, 0U, false);
        }
        FastInitVecState();
        const uint32_t validAccLen = (numTiles == 0U) ? 0U
            : ((numTiles == 1U) ? CeilAlignU32(static_cast<uint32_t>(myLen64), 16U) : tileLen);
        if (validAccLen > 0U) {
            Duplicate<float>(ubAcc, 0.0f, validAccLen);
        }
        Duplicate<float>(ubWsBuf, 0.0f, (gid == 0U) ? 512U : 8U);
        PipeBarrier<PIPE_V>();

        for (uint32_t t = 0U; t < numTiles; ++t) {
            const uint32_t s = t & 1U;
            const uint64_t off = static_cast<uint64_t>(t) * static_cast<uint64_t>(tileLen);
            const uint32_t cnt = (off + static_cast<uint64_t>(tileLen) <= myLen64)
                ? tileLen : static_cast<uint32_t>(myLen64 - off);

            if (t + 1U < numTiles) {
                const uint32_t ns = s ^ 1U;
                const uint64_t nOff = static_cast<uint64_t>(t + 1U) * static_cast<uint64_t>(tileLen);
                const uint32_t nCnt = (nOff + static_cast<uint64_t>(tileLen) <= myLen64)
                    ? tileLen : static_cast<uint32_t>(myLen64 - nOff);
                if (t + 1U >= 2U) {
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(ns));
                }
                Issue1DLoad3Decoupled<half>(ubAH[ns], ubBH[ns], ubCH[ns],
                                            gm0, ((t + 1U) < pinTiles1) ? gm1 : gm1Nc, gm2,
                                            elemStart + nOff, nCnt, startAligned32B, (t + 1U >= 2U),
                                            ns, false);
            }

            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(s));
            Mul(ubAH[s], ubAH[s], ubBH[s], cnt);
            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            MulAddDst(ubAcc, ubBH[s], ubCH[s], static_cast<int32_t>(cnt));
            if (t + 2U < numTiles) {
                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
            }
            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(s));
            Store1D<half>(gmOut0[elemStart + off], ubAH[s], cnt, startAligned32B);
            if (t + 2U < numTiles) {
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
            }
            PipeBarrier<PIPE_V>();
        }
        if (validAccLen > 0U) {
            ReduceAccF32ToSlot(ubWsBuf, ubAcc, ubTmpA, ubTmpB, validAccLen);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(gmWsF[blk * 8U], ubWsBuf, 8U);

        CrossCoreSetFlag<0, PIPE_MTE3>(14);
        CrossCoreWaitFlag(14);

        if (gid == 0U) {
            const uint32_t readFloats = groupSize * 8U;
            DataCopy(ubWsBuf, gmWsF[rowIdx * groupSize * 8U], readFloats);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            if (groupSize <= 8U) {
                WholeReduceSum<float>(ubWsBuf, ubWsBuf, static_cast<int32_t>(readFloats), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            } else {
                const uint32_t reps = (groupSize + 7U) >> 3U;
                BlockReduceSum<float>(ubTmpA, ubWsBuf, static_cast<int32_t>(reps), 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float>(ubWsBuf, ubTmpA, static_cast<int32_t>(reps * 8U), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            Cast(ubOut1H, ubWsBuf, RoundMode::CAST_NONE, 1U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            Store1D<half>(gmOut1[rowIdx], ubOut1H, 1U, false);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

} // namespace NsConfusionMulGrad

#endif
