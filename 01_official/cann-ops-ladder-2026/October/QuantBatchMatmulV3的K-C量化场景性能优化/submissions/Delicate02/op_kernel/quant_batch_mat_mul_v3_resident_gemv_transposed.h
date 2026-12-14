#ifndef QBM_RESIDENT_GEMV_TRANSPOSED_H
#define QBM_RESIDENT_GEMV_TRANSPOSED_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
namespace NsQuantBatchMatMulV3 {
using namespace AscendC;

class QbmResidentGemvTransposed {
    static constexpr uint32_t NK = 16U, FIRST_K = 2048U, L1K = 4096U, TK = 2048U, AK = 64U * 1024U;
    static constexpr uint32_t B1K = NK * L1K, B0K = NK * TK;
    static_assert(AK + 2U * B1K <= 512U * 1024U, "L1 capacity");
    static_assert(2U * B0K <= 64U * 1024U, "L0B capacity");

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

    __aicore__ inline void RowRange(const QbmFastHeader& fh,
        uint32_t core, uint32_t& row0, uint32_t& curM)
    {
        if (fh.rawSplitKBase == 0U) {
            row0 = core * NK;
            curM = NK;
            return;
        }
        const uint32_t baseR = fh.rawSplitKBase;
        const uint32_t extra = fh.rawSplitKExtra;
        const uint32_t smallW = fh.rawSplitKFullWorkers;
        if (extra == 0U || core < smallW) {
            row0 = core * baseR;
            curM = baseR;
        } else {
            row0 = smallW * baseR + (core - smallW) * (baseR + 1U);
            curM = baseR + 1U;
        }
    }

    __aicore__ inline void Compute(GlobalTensor<int8_t> a, GlobalTensor<int8_t> bFull, uint64_t bOff,
        GlobalTensor<int32_t> partial, uint32_t curM, uint32_t k)
    {
        SetMMLayoutTransform(false);
        LocalTensor<int8_t> a1(TPosition::A1, 0U, AK);
        LocalTensor<int8_t> b1(TPosition::B1, AK, 2U * B1K);
        LocalTensor<int8_t> a0(TPosition::A2, 0U, AK);
        LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0K);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, 16U * NK);

        const uint32_t firstK = Min(FIRST_K, k);
        DataCopy(a1, a, k);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (k % 512U == 0U) { bFull.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
        auto b = bFull[bOff];
        GlobalTensor<float> carrier;
        carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(b.GetPhyAddr())));
        Nd2NzParams bp{};
        bp.ndNum = 1U; bp.nValue = static_cast<uint16_t>(curM); bp.dValue = firstK / 4U;
        bp.srcDValue = k / 4U; bp.dstNzC0Stride = NK; bp.dstNzNStride = 1U;
        DataCopy(b1.template ReinterpretCast<float>(), carrier, bp);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData2DParams ap{}; ap.repeatTimes = k / 512U; ap.srcStride = 1U;
        LoadData(a0, a1, ap);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

        uint32_t opIdx = 0U;
        for (uint32_t ki = 0U, s = 0U; ki < k; ++s) {
            const uint32_t slot = s & 1U;
            const uint32_t slabK = (s == 0U) ? firstK : Min(L1K, k - ki);
            const uint32_t nextKi = ki + slabK;
            if (nextKi < k) {
                const uint32_t next = slot ^ 1U;
                const uint32_t nextK = Min(L1K, k - nextKi);
                bp.dValue = nextK / 4U;
                if (next == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    DataCopy(b1.template ReinterpretCast<float>(), carrier[nextKi / 4U], bp);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    DataCopy(b1[B1K].template ReinterpretCast<float>(), carrier[nextKi / 4U], bp);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
            }
            if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
            else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
            for (uint32_t inner = 0U; inner < slabK; inner += TK, ++opIdx) {
                const uint32_t ck = Min(TK, slabK - inner);
                const uint32_t op = opIdx & 1U;
                if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                LoadData2DParams lp{}; lp.repeatTimes = ck / 32U; lp.srcStride = 1U;
                LoadData(b0[op * B0K], b1[slot * B1K + inner * NK], lp);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp{};
                mp.m = 1U; mp.n = NK; mp.k = ck;
                mp.cmatrixInitVal = (ki == 0U && inner == 0U);
                mp.unitFlag = 0U;
                Mmad(c, a0[ki + inner], b0[op * B0K], mp);
                if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
            }
            ki = nextKi;
            if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
            else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 fp{};
        fp.nSize = NK; fp.mSize = 1U; fp.srcStride = 16U;
        fp.dstStride = NK; fp.ndNum = 1U;
        fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        Fixpipe(partial, c, fp);
        PipeBarrier<PIPE_FIX>();
        NotifyEvent<PIPE_FIX>(4U);
    }

public:
    __aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR token,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t n = fh.m, k = fh.k, core = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t cores = fh.usedCoreNum;
        uint32_t row0 = 0U, curM = 0U;
        RowRange(fh, core, row0, curM);
        GlobalTensor<int32_t> p;
        p.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), static_cast<uint64_t>(cores) * NK + 8U);
        if ASCEND_IS_AIC {
            GlobalTensor<int8_t> a, b;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), k);
            b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(k) * n);
            Compute(a, b, static_cast<uint64_t>(row0) * k, p[core * NK], curM, k);
        }
        if ASCEND_IS_AIV {
            GlobalTensor<float> sg, tg;
            GlobalTensor<bfloat16_t> out;
            sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), fh.scaleLen);
            tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(token), n);
            out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), n);
            LocalTensor<int32_t> sums(TPosition::VECCALC, 0U, NK);
            LocalTensor<float> values(TPosition::VECCALC, 64U, NK), sv(TPosition::VECCALC, 128U, NK);
            LocalTensor<bfloat16_t> result(TPosition::VECCALC, 192U, NK);
            LocalTensor<float> chBuf(TPosition::VECCALC, 256U, 8U);
            DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
            if (curM == NK) {
                DataCopy(sv, tg[row0], NK);
            } else {
                DataCopyExtParams tp{1U, static_cast<uint32_t>(curM * sizeof(float)), 0U, 0U, 0U};
                DataCopyPad(sv, tg[row0], tp, pad);
            }
            DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
            DataCopyPad(chBuf, sg, sp, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const float channel = chBuf.GetValue(0U);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Muls(sv, sv, channel, NK);
            PipeBarrier<PIPE_V>();

            WaitEvent(4U);
            DataCopy(sums, p[core * NK], NK);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(values, sums, RoundMode::CAST_RINT, NK);
            PipeBarrier<PIPE_V>();
            Mul(values, values, sv, NK);
            PipeBarrier<PIPE_V>();
            Cast(result, values, RoundMode::CAST_RINT, NK);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (curM == NK) {
                DataCopy(out[row0], result, NK);
            } else {
                DataCopyExtParams op{1U, static_cast<uint32_t>(curM * sizeof(bfloat16_t)), 0U, 0U, 0U};
                DataCopyPad(out[row0], result, op);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
};

class QbmTransposedNarrow8 {
    static constexpr uint32_t MK = 16U, N_REAL = 8U, TK = 256U;

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

    __aicore__ inline void KRange(const QbmFastHeader& fh, uint32_t core, uint32_t k,
        uint32_t& ko, uint32_t& count)
    {
        const uint32_t grain = fh.rawSplitKGrain;
        const uint32_t base = fh.rawSplitKBase;
        const uint32_t extra = fh.rawSplitKExtra;
        const uint32_t full = fh.rawSplitKFullWorkers;
        if (grain == 0U || base == 0U) {
            const uint32_t sk = fh.singleCoreK;
            ko = core * sk;
            count = ko < k ? Min(sk, k - ko) : 0U;
            return;
        }
        if (core < full) {
            const uint32_t add = (core < extra) ? grain : 0U;
            ko = core * base + (core < extra ? core : extra) * grain;
            count = base + add;
        } else {
            ko = full * base + extra * grain;
            count = ko < k ? (k - ko) : 0U;
        }
    }

    // Local/cooperative per-slice transpose: x2[ko..ko+subCount, 8] -> bTrans[8, totalBlks*32] at subOffBlk.
    __aicore__ inline void PackBLocalRm(GlobalTensor<int8_t> bg, GlobalTensor<int8_t> bTransCore,
        uint32_t ko, uint32_t subCount, uint32_t subOffBlk, uint32_t totalBlks, bool crossSync)
    {
        constexpr uint32_t TILE_BLK = 64U;
        constexpr uint32_t SRC_STRIDE = 256U;
        constexpr uint32_t SRC_SLOT = TILE_BLK * SRC_STRIDE;
        constexpr uint32_t TMP_UNIT = 8U * 32U * 32U;
        constexpr uint32_t TMP_TOTAL = 4U * TMP_UNIT;
        constexpr uint32_t DST_ROW_BLKS = TILE_BLK + 1U;
        constexpr uint32_t DST_ROW_BYTES = DST_ROW_BLKS * 32U;
        constexpr uint32_t DST_SLOT = N_REAL * DST_ROW_BYTES;
        LocalTensor<int8_t> srcBuf(TPosition::VECCALC, 0U, 2U * SRC_SLOT);
        LocalTensor<int8_t> tmpBuf(TPosition::VECCALC, 2U * SRC_SLOT, TMP_TOTAL);
        LocalTensor<int8_t> dstBuf(TPosition::VECCALC, 2U * SRC_SLOT + TMP_TOTAL, 2U * DST_SLOT);

        const uint32_t startBlock = ko >> 5;
        const uint32_t myBlocks = subCount >> 5;
        if (myBlocks > 0U) {
            const uint32_t b0 = Min(TILE_BLK, myBlocks);
            DataCopy(srcBuf, bg[static_cast<uint64_t>(startBlock) * SRC_STRIDE], b0 * SRC_STRIDE);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            const uint64_t src0 = reinterpret_cast<uint64_t>(srcBuf.GetPhyAddr());
            const uint64_t src1 = src0 + SRC_SLOT;
            const uint64_t tmp0 = reinterpret_cast<uint64_t>(tmpBuf.GetPhyAddr());
            const uint64_t dst0 = reinterpret_cast<uint64_t>(dstBuf.GetPhyAddr());
            const uint64_t dst1 = dst0 + DST_SLOT;
            uint64_t s1[16], d1Lo[16], d1Hi[16], s2Lo[16], s2Hi[16], d2[16];
            const TransDataTo5HDParams p1Lo{false, false, 8U, 32U, 1U};
            const TransDataTo5HDParams p1Hi{false, true, 8U, 32U, 1U};
            const TransDataTo5HDParams p2Lo{false, false, 8U, DST_ROW_BLKS, 1U};
            const TransDataTo5HDParams p2Hi{true, false, 8U, DST_ROW_BLKS, 1U};
            const uint32_t tiles = Div(myBlocks, TILE_BLK);
            for (uint32_t t = 0U; t < tiles; ++t) {
                const uint32_t slot = t & 1U;
                const uint32_t blkOff = t * TILE_BLK;
                const uint32_t curB = Min(TILE_BLK, myBlocks - blkOff);
                if (t + 1U < tiles) {
                    const uint32_t next = slot ^ 1U;
                    const uint32_t nextBlk = (t + 1U) * TILE_BLK;
                    const uint32_t nextB = Min(TILE_BLK, myBlocks - nextBlk);
                    if (next == 0U) {
                        if (t != 0U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
                        DataCopy(srcBuf, bg[static_cast<uint64_t>(startBlock + nextBlk) * SRC_STRIDE], nextB * SRC_STRIDE);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    } else {
                        if (t != 0U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                        DataCopy(srcBuf[SRC_SLOT], bg[static_cast<uint64_t>(startBlock + nextBlk) * SRC_STRIDE], nextB * SRC_STRIDE);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    }
                }
                if (slot == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                const uint64_t sBase = (slot == 0U) ? src0 : src1;
                const uint64_t dBase = (slot == 0U) ? dst0 : dst1;
                for (uint32_t ci = 0U, c = 0U; c < curB; ++ci, c += 16U) {
                    const uint64_t tBase = tmp0 + ci * TMP_UNIT;
                    for (uint32_t i = 0U; i < 16U; ++i) {
                        const uint32_t idx = (c + i < curB) ? (c + i) : (curB - 1U);
                        s1[i] = sBase + idx * SRC_STRIDE;
                        d1Lo[i] = tBase + i * 32U;
                        d1Hi[i] = tBase + (16U + i) * 32U;
                    }
                    TransDataTo5HD<int8_t>(d1Lo, s1, p1Lo);
                    TransDataTo5HD<int8_t>(d1Hi, s1, p1Hi);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t ci = 0U, c = 0U; c < curB; ++ci, c += 16U) {
                    const uint64_t tBase = tmp0 + ci * TMP_UNIT;
                    for (uint32_t i = 0U; i < 16U; ++i) {
                        s2Lo[i] = tBase + (8U * i) * 32U;
                        d2[i] = dBase + (c + i) * 32U;
                    }
                    TransDataTo5HD<int8_t>(d2, s2Lo, p2Lo);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t ci = 0U, c = 0U; c < curB; ++ci, c += 16U) {
                    const uint64_t tBase = tmp0 + ci * TMP_UNIT;
                    for (uint32_t i = 0U; i < 16U; ++i) {
                        s2Hi[i] = tBase + (8U * (16U + i)) * 32U;
                        d2[i] = dBase + (c + i) * 32U;
                    }
                    TransDataTo5HD<int8_t>(d2, s2Hi, p2Hi);
                }
                const DataCopyParams outCp{static_cast<uint16_t>(N_REAL), static_cast<uint16_t>(curB),
                    static_cast<uint16_t>(DST_ROW_BLKS - curB), static_cast<uint16_t>(totalBlks - curB)};
                const uint64_t gmOff = static_cast<uint64_t>(subOffBlk + blkOff) * 32U;
                if (slot == 0U) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(bTransCore[gmOff], dstBuf, outCp);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                } else {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    DataCopy(bTransCore[gmOff], dstBuf[DST_SLOT], outCp);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
            }
            if (tiles >= 1U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            if (tiles >= 2U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
        }
        if (crossSync) {
            CrossCoreSetFlag<2, PIPE_MTE3>(1U);
        } else {
            NotifyEvent<PIPE_MTE3>(8U);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }

    __aicore__ inline void LoadBTransNd2Nz(LocalTensor<int8_t> a1Dst, GlobalTensor<float> bCarrier, uint32_t count)
    {
        Nd2NzParams ap{};
        ap.ndNum = 1U; ap.nValue = static_cast<uint16_t>(N_REAL);
        ap.dValue = static_cast<uint16_t>(count >> 2);
        ap.srcDValue = static_cast<uint16_t>(count >> 2);
        ap.dstNzC0Stride = MK; ap.dstNzNStride = 1U;
        DataCopy(a1Dst.template ReinterpretCast<float>(), bCarrier, ap);
    }

    __aicore__ inline void RunStripMmad(LocalTensor<int32_t> cDst, LocalTensor<int8_t> a0,
        LocalTensor<int8_t> b1Src, LocalTensor<int8_t> b0, uint32_t curM, uint32_t count,
        uint32_t b0Half, uint32_t& opIdx)
    {
        const uint32_t tk = ((b0Half / curM) / 32U) * 32U;
        const uint32_t nBlocks = curM >> 4;
        for (uint32_t inner = 0U; inner < count; inner += tk, ++opIdx) {
            const uint32_t ck = Min(tk, count - inner);
            const uint32_t op = opIdx & 1U;
            if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
            LoadData2DParams lp{};
            lp.repeatTimes = static_cast<uint8_t>((ck >> 5) * nBlocks);
            lp.srcStride = 1U;
            LoadData(b0[op * b0Half], b1Src[inner * curM], lp);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp{};
            mp.m = MK; mp.n = curM; mp.k = ck;
            mp.cmatrixInitVal = (inner == 0U);
            mp.unitFlag = 0U;
            Mmad(cDst, a0[inner * MK], b0[op * b0Half], mp);
            if (MK * curM < 10U * 256U && inner + ck < count) { PipeBarrier<PIPE_M>(); }
            if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
        }
    }

    __aicore__ inline void Compute(GlobalTensor<int8_t> bTransCore, GlobalTensor<int8_t> aCore,
        GlobalTensor<int32_t> myOut, uint32_t m, uint32_t outStride, uint32_t count, uint32_t k,
        bool crossSync)
    {
        SetMMLayoutTransform(false);
        constexpr uint32_t B0_HALF = 32U * 1024U;
        const uint32_t a1Bytes = MK * count;
        GlobalTensor<float> aCarrier, bCarrier;
        aCarrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(aCore.GetPhyAddr())));
        if ((k & 127U) == 0U && (count & 127U) == 0U &&
            ((reinterpret_cast<uint64_t>(aCore.GetPhyAddr()) & 127ULL) == 0ULL)) {
            aCarrier.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        bCarrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(bTransCore.GetPhyAddr())));
        Nd2NzParams bp{};
        bp.ndNum = 1U;
        bp.dValue = static_cast<uint16_t>(count >> 2);
        bp.srcDValue = static_cast<uint16_t>(k >> 2);
        bp.dstNzNStride = 1U;

        const uint32_t maxB1Rows = ((512U * 1024U - a1Bytes) / count) & ~15U;
        const uint32_t halfM = (m >> 1) & ~15U;
        const uint32_t m0Cand = Min(160U,
            (halfM == 64U && maxB1Rows >= 112U && m > maxB1Rows && (m - maxB1Rows) <= 80U) ? 80U : halfM);
        const uint32_t m1Cand = (m > m0Cand && maxB1Rows > m0Cand) ?
            Min(m - m0Cand, maxB1Rows - m0Cand) : 0U;
        const uint32_t m2Cand = (m > m0Cand + m1Cand) ? (m - m0Cand - m1Cand) : 0U;
        const bool useAsym3 = (m >= 64U) && (m0Cand >= 32U) && (m1Cand >= 16U) &&
            (m2Cand <= m0Cand) && (a1Bytes + (m0Cand + m1Cand) * count <= 512U * 1024U) &&
            (m0Cand <= 256U) && (m1Cand <= 256U);

        if (useAsym3) {
            LocalTensor<int8_t> a1(TPosition::A1, 0U, a1Bytes);
            LocalTensor<int8_t> b1(TPosition::B1, a1Bytes, (m0Cand + m1Cand) * count);
            LocalTensor<int8_t> a0(TPosition::A2, 0U, a1Bytes);
            LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0_HALF);
            LocalTensor<int32_t> c(TPosition::CO1, 0U, MK * m);

            // Prefetch m0 (160 rows = 62.5% of A = 315 KiB on C06) BEFORE WaitEvent(8U): 0 MTE2 idle gap!
            bp.nValue = static_cast<uint16_t>(m0Cand);
            bp.dstNzC0Stride = static_cast<uint16_t>(m0Cand);
            DataCopy(b1.template ReinterpretCast<float>(), aCarrier, bp);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            if (crossSync) { CrossCoreWaitFlag<2, PIPE_MTE2>(1U); }
            else { WaitEvent(8U); }
            LoadBTransNd2Nz(a1, bCarrier, count);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            bp.nValue = static_cast<uint16_t>(m1Cand);
            bp.dstNzC0Stride = static_cast<uint16_t>(m1Cand);
            DataCopy(b1[m0Cand * count].template ReinterpretCast<float>(),
                aCarrier[(static_cast<uint64_t>(m0Cand) * k) >> 2], bp);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadData2DParams ap{};
            ap.repeatTimes = static_cast<uint8_t>(count >> 5);
            ap.srcStride = 1U;
            LoadData(a0, a1, ap);
            const bool m2InA1 = (m2Cand > 0U) && (m2Cand * count <= a1Bytes);
            if (m2InA1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                bp.nValue = static_cast<uint16_t>(m2Cand);
                bp.dstNzC0Stride = static_cast<uint16_t>(m2Cand);
                DataCopy(a1.template ReinterpretCast<float>(),
                    aCarrier[(static_cast<uint64_t>(m0Cand + m1Cand) * k) >> 2], bp);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            uint32_t opIdx = 0U;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            RunStripMmad(c, a0, b1, b0, m0Cand, count, B0_HALF, opIdx);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);

            if (m2Cand > 0U && !m2InA1) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                bp.nValue = static_cast<uint16_t>(m2Cand);
                bp.dstNzC0Stride = static_cast<uint16_t>(m2Cand);
                DataCopy(b1.template ReinterpretCast<float>(),
                    aCarrier[(static_cast<uint64_t>(m0Cand + m1Cand) * k) >> 2], bp);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            }

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            RunStripMmad(c[m0Cand * MK], a0, b1[m0Cand * count], b0, m1Cand, count, B0_HALF, opIdx);

            if (m2Cand > 0U) {
                if (m2InA1) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    RunStripMmad(c[(m0Cand + m1Cand) * MK], a0, a1, b0, m2Cand, count, B0_HALF, opIdx);
                } else {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    RunStripMmad(c[(m0Cand + m1Cand) * MK], a0, b1, b0, m2Cand, count, B0_HALF, opIdx);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                }
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            FixpipeParamsV220 fp{};
            fp.nSize = static_cast<uint16_t>(m); fp.mSize = N_REAL; fp.srcStride = MK;
            fp.dstStride = static_cast<uint16_t>(outStride); fp.ndNum = 1U;
            fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
            Fixpipe(myOut, c, fp);
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<0, PIPE_FIX>(0U);
            CrossCoreWaitFlag(0U);
            NotifyEvent<PIPE_FIX>(4U);
            return;
        }

        uint32_t mStrip = (m < 112U) ? m : 112U;
        while (mStrip > 16U && (a1Bytes + 2U * mStrip * count > 512U * 1024U || 2U * mStrip * TK > 64U * 1024U)) {
            mStrip -= 16U;
        }
        const uint32_t numStrips = Div(m, mStrip);
        const uint32_t b1Slot = mStrip * count;
        LocalTensor<int8_t> a1(TPosition::A1, 0U, a1Bytes);
        LocalTensor<int8_t> b1(TPosition::B1, a1Bytes, 2U * b1Slot);
        LocalTensor<int8_t> a0(TPosition::A2, 0U, a1Bytes);
        LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0_HALF);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, MK * m);

        const uint32_t curM0 = Min(mStrip, m);
        bp.nValue = static_cast<uint16_t>(curM0);
        bp.dstNzC0Stride = static_cast<uint16_t>(curM0);
        DataCopy(b1.template ReinterpretCast<float>(), aCarrier, bp);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        if (crossSync) { CrossCoreWaitFlag<2, PIPE_MTE2>(1U); }
        else { WaitEvent(8U); }
        LoadBTransNd2Nz(a1, bCarrier, count);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        if (numStrips >= 2U) {
            const uint32_t curM1 = Min(mStrip, m - mStrip);
            bp.nValue = static_cast<uint16_t>(curM1);
            bp.dstNzC0Stride = static_cast<uint16_t>(curM1);
            DataCopy(b1[b1Slot].template ReinterpretCast<float>(),
                aCarrier[(static_cast<uint64_t>(mStrip) * k) >> 2], bp);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        }

        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData2DParams ap{};
        ap.repeatTimes = static_cast<uint8_t>(count >> 5);
        ap.srcStride = 1U;
        LoadData(a0, a1, ap);

        uint32_t opIdx = 0U;
        for (uint32_t ms = 0U; ms < numStrips; ++ms) {
            const uint32_t slot = ms & 1U;
            const uint32_t rowStart = ms * mStrip;
            const uint32_t curM = Min(mStrip, m - rowStart);
            if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
            else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
            RunStripMmad(c[rowStart * MK], a0, b1[slot * b1Slot], b0, curM, count, B0_HALF, opIdx);
            if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
            else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
            if (ms + 2U < numStrips) {
                const uint32_t nextRow = (ms + 2U) * mStrip;
                const uint32_t nextM = Min(mStrip, m - nextRow);
                bp.nValue = static_cast<uint16_t>(nextM);
                bp.dstNzC0Stride = static_cast<uint16_t>(nextM);
                if (slot == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    DataCopy(b1.template ReinterpretCast<float>(),
                        aCarrier[(static_cast<uint64_t>(nextRow) * k) >> 2], bp);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    DataCopy(b1[b1Slot].template ReinterpretCast<float>(),
                        aCarrier[(static_cast<uint64_t>(nextRow) * k) >> 2], bp);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (numStrips >= 2U) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 fp{};
        fp.nSize = static_cast<uint16_t>(m); fp.mSize = N_REAL; fp.srcStride = MK;
        fp.dstStride = static_cast<uint16_t>(outStride); fp.ndNum = 1U;
        fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        Fixpipe(myOut, c, fp);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

public:
    __aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR token,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, k = fh.k, sl = fh.scaleLen;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t mTiles = (fh.singleCoreM > 0U && fh.singleCoreM < m) ? (m / fh.singleCoreM) : 1U;
        const uint32_t kSplits = cores / mTiles;
        const uint32_t tileM = (mTiles > 1U) ? fh.singleCoreM : m;
        const uint32_t sk = fh.singleCoreK;
        const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t mi = (mTiles > 1U) ? (core % mTiles) : 0U;
        const uint32_t ki = (mTiles > 1U) ? (core / mTiles) : core;
        const uint32_t rowOff = mi * tileM;
        uint32_t ko = 0U, count = 0U;
        KRange(fh, ki, k, ko, count);

        const uint64_t bCoreBytes = (static_cast<uint64_t>(sk) * N_REAL + 511UL) & ~511ULL;
        const uint64_t bTotalBytes = bCoreBytes * cores;
        const uint64_t planeElems = static_cast<uint64_t>(N_REAL) * m;
        const bool coopPack = false;

        GlobalTensor<int8_t> bTransCore;
        GlobalTensor<int32_t> pg;
        bTransCore.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
            workspace + static_cast<uint64_t>(coopPack ? ki : core) * bCoreBytes), bCoreBytes);
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace + bTotalBytes),
            planeElems * kSplits + 8U);

        if ASCEND_IS_AIC {
            GlobalTensor<int8_t> ag;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            Compute(bTransCore, ag[static_cast<uint64_t>(rowOff) * k + ko],
                pg[static_cast<uint64_t>(ki) * planeElems + rowOff], tileM, m, count, k, coopPack);
        }
        if ASCEND_IS_AIV {
            GlobalTensor<int8_t> bg;
            bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * N_REAL);
            if (mTiles == 1U || coopPack) {
                bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const uint32_t totalBlks = count >> 5;
            if (coopPack) {
                const uint32_t halfBlks = (totalBlks + 1U) >> 1;
                const uint32_t subOff = (mi == 0U) ? 0U : halfBlks;
                const uint32_t subBlks = (mi == 0U) ? halfBlks : (totalBlks - halfBlks);
                PackBLocalRm(bg, bTransCore, ko + (subOff << 5), subBlks << 5, subOff, totalBlks, true);
            } else {
                PackBLocalRm(bg, bTransCore, ko, count, 0U, totalBlks, false);
            }

            const uint32_t numTiles = m >> 4;
            if (core >= numTiles) {
                WaitEvent(4U);
                return;
            }

            GlobalTensor<float> sg, tg;
            GlobalTensor<bfloat16_t> og;
            sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), sl);
            tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(token), m);
            og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * N_REAL);

            LocalTensor<int32_t> sums(TPosition::VECCALC, 0U, 4096U);
            LocalTensor<float> values(TPosition::VECCALC, 16384U, N_REAL * MK);
            LocalTensor<float> scBuf(TPosition::VECCALC, 17408U, 16U);
            LocalTensor<float> scBroad(TPosition::VECCALC, 17920U, 64U);
            LocalTensor<float> tokBuf(TPosition::VECCALC, 18432U, 16U);
            LocalTensor<bfloat16_t> bfRaw(TPosition::VECCALC, 18944U, N_REAL * MK);
            LocalTensor<bfloat16_t> bfOut(TPosition::VECCALC, 19456U, N_REAL * MK);
            LocalTensor<uint32_t> epOff(TPosition::VECCALC, 19968U, N_REAL * MK);

            DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
            if (sl == 1U) {
                DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
                DataCopyPad(scBuf, sg, sp, pad);
            } else {
                DataCopy(scBuf, sg, N_REAL);
            }
            DataCopy(tokBuf, tg[core * MK], MK);
            for (uint32_t r = 0U; r < MK; ++r) {
                for (uint32_t c = 0U; c < N_REAL; ++c) {
                    epOff.SetValue(r * N_REAL + c, (c * MK + r) * sizeof(bfloat16_t));
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID3);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const float chScalar = (sl == 1U) ? scBuf.GetValue(0U) : 0.0f;
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            if (sl != 1U) {
                Brcb(scBroad, scBuf, 1U, {1, 8});
                PipeBarrier<PIPE_V>();
            }

            WaitEvent(4U);
            const DataCopyParams cp{static_cast<uint16_t>(kSplits * N_REAL), 2U,
                static_cast<uint16_t>((m >> 3) - 2U), 0U};
            for (uint32_t tile = core; tile < numTiles; tile += cores) {
                const uint32_t row0 = tile * MK;
                DataCopy(sums, pg[row0], cp);
                if (tile != core) {
                    DataCopy(tokBuf, tg[row0], MK);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                for (uint32_t cnt = kSplits; cnt > 1U;) {
                    const uint32_t upper = (cnt + 1U) / 2U;
                    Add(sums, sums, sums[upper * (N_REAL * MK)], (cnt - upper) * (N_REAL * MK));
                    PipeBarrier<PIPE_V>();
                    cnt = upper;
                }
                Cast(values, sums, RoundMode::CAST_RINT, N_REAL * MK);
                PipeBarrier<PIPE_V>();
                if (sl == 1U) {
                    Muls(values, values, chScalar, N_REAL * MK);
                } else {
                    BinaryRepeatParams p{1, 1, 1, 2, 2, 1};
                    Mul(values, values, scBroad, 8U, N_REAL, p);
                    PipeBarrier<PIPE_V>();
                    Mul(values[8U], values[8U], scBroad, 8U, N_REAL, p);
                }
                PipeBarrier<PIPE_V>();
                BinaryRepeatParams tpMul{1, 1, 1, 2, 2, 0};
                Mul(values, values, tokBuf, MK, N_REAL, tpMul);
                PipeBarrier<PIPE_V>();
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                Cast(bfRaw, values, RoundMode::CAST_RINT, N_REAL * MK);
                PipeBarrier<PIPE_V>();
                Gather(bfOut.template ReinterpretCast<uint16_t>(),
                    bfRaw.template ReinterpretCast<uint16_t>(),
                    epOff, 0U, MK * N_REAL);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(og[static_cast<uint64_t>(row0) * N_REAL], bfOut, MK * N_REAL);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};

}
#endif
