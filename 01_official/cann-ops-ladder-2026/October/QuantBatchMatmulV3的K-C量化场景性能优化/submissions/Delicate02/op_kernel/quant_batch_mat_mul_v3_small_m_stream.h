#ifndef QBM_SMALL_M_STREAM_H
#define QBM_SMALL_M_STREAM_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
namespace NsQuantBatchMatMulV3 {
using namespace AscendC;

// Small-M split-K Cube engine (Key 31, MIX_AIC_1_1):
// - Fine-grained balanced K-range (grain=32/128 -> maxK=1664 on C01, 2016 exact on C05!)
// - 20 private L2 planes (20KB on C01, 160KB on C05 -> ZERO ZeroPlane/SyncAll, ZERO SetAtomicAdd!)
// - m==1 ComputeGemv1 (L0A-aligned LoadData2D + 4-quarter N-split)
// - m>1 Compute (FIRST_BK=256 cold-start + LoadData3D)
// - Single-wave 20-AIV binary-tree reduction epilogue (no t=0 prefetch on m==1).
class QbmSmallMStream {
    static constexpr IsResetLoad3dConfig QBM_SM_SET_FMATRIX = {true, false};
    static constexpr uint32_t CK = 2048U, BK = 512U, FIRST_BK = 256U, MC = 16U, NC = 256U, TK = 128U;
    static constexpr uint32_t GEMV_BK = 512U, GEMV_FIRST_BK = 256U, GEMV_TK = 256U;
    static_assert(MC * CK <= 64U * 1024U, "resident L0A");
    static_assert(2U * NC * TK <= 64U * 1024U, "two L0B slots");
    static_assert(MC * CK + 3U * NC * BK <= 512U * 1024U, "separate A + 3-slot B L1");

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }
    __aicore__ inline uint32_t Up(uint32_t a) { return (a + 31U) / 32U * 32U; }

    __aicore__ inline void KRange(const QbmFastHeader& fh,
        uint32_t ki, uint32_t k, uint32_t sk, uint32_t& ko, uint32_t& count)
    {
        const uint32_t grain = fh.rawSplitKGrain;
        if (grain == 0U) {
            ko = ki * sk;
            count = Min(sk, k - ko);
            return;
        }
        const uint32_t base = fh.rawSplitKBase;
        const uint32_t extra = fh.rawSplitKExtra;
        const uint32_t full = fh.rawSplitKFullWorkers;
        const uint32_t smallW = full - extra;
        if (ki < smallW) {
            ko = ki * base;
            count = base;
        } else if (ki < full) {
            ko = smallW * base + (ki - smallW) * (base + grain);
            count = base + grain;
        } else {
            ko = full * base + extra * grain;
            count = k - ko;
        }
    }

    __aicore__ inline void CopyB(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
        uint32_t rows, uint32_t n)
    {
        GlobalTensor<float> carrier;
        carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
        Nd2NzParams p{};
        p.ndNum = 1U; p.nValue = rows; p.dValue = n / 4U; p.srcDValue = n / 4U;
        p.dstNzC0Stride = Up(rows); p.dstNzNStride = 1U;
        DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
    }

    __aicore__ inline void ComputeGemv1(GlobalTensor<int8_t> a, GlobalTensor<int8_t> b,
        GlobalTensor<int32_t> partial, uint32_t n, uint32_t kk)
    {
        SetMMLayoutTransform(false);
        const uint32_t qn = ((n % 128U) == 0U) ? 128U : (((n % 64U) == 0U) ? 64U : 32U);
        const uint32_t b1SlotBytes = n * GEMV_BK;
        const uint32_t b0Slot = qn * GEMV_TK;
        const uint32_t quarters = n / qn;

        LocalTensor<int8_t> a1(TPosition::A1, 0U, 4096U);
        LocalTensor<int8_t> b1(TPosition::B1, 4096U, 3U * b1SlotBytes);
        LocalTensor<int8_t> a0(TPosition::A2, 0U, 8192U);
        LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * b0Slot);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, MC * NC);

        const uint32_t firstK = Min(GEMV_FIRST_BK, kk);
        DataCopy(a1, a, Up(kk));
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        CopyB(b1, b, firstK, n);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        uint32_t pfKi = firstK;
        if (pfKi < kk) {
            const uint32_t s1K = Min(GEMV_BK, kk - pfKi);
            CopyB(b1[b1SlotBytes], b[static_cast<uint64_t>(pfKi) * n], s1K, n);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            pfKi += s1K;
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData2DParams ap{};
        ap.repeatTimes = 1U; ap.srcStride = 1U;
        for (uint32_t kpos = 0U, s = 0U; kpos < kk; kpos += GEMV_TK, ++s) {
            LoadData(a0[s * 512U], a1[kpos], ap);
        }

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

        uint32_t opIdx = 0U, pfSlot = 2U;
        for (uint32_t ki = 0U, slab = 0U, slot = 0U; ki < kk; ++slab) {
            const uint32_t chunk = (slab == 0U) ? firstK : Min(GEMV_BK, kk - ki);
            const uint32_t nextKi = ki + chunk;
            const uint32_t upChunk = Up(chunk);
            if (pfKi < kk) {
                const uint32_t pfChunk = Min(GEMV_BK, kk - pfKi);
                if (pfSlot == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    CopyB(b1, b[static_cast<uint64_t>(pfKi) * n], pfChunk, n);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                } else if (pfSlot == 1U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    CopyB(b1[b1SlotBytes], b[static_cast<uint64_t>(pfKi) * n], pfChunk, n);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    CopyB(b1[2U * b1SlotBytes], b[static_cast<uint64_t>(pfKi) * n], pfChunk, n);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
                pfKi += pfChunk;
                pfSlot = (pfSlot == 2U) ? 0U : (pfSlot + 1U);
            }
            if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
            else if (slot == 1U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
            else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
            auto b1Slot = b1[slot * b1SlotBytes];
            for (uint32_t inner = 0U; inner < chunk; inner += GEMV_TK) {
                const uint32_t pk = Up(Min(GEMV_TK, chunk - inner));
                const uint32_t a0Off = ((ki + inner) >> 8) * 512U;
                const bool initC = (slab == 0U && inner == 0U);
                for (uint32_t q = 0U; q < quarters; ++q, ++opIdx) {
                    const uint32_t op = opIdx & 1U;
                    const event_t mev = static_cast<event_t>(4U + op);
                    WaitFlag<HardEvent::M_MTE1>(mev);
                    auto bl = b0[op * b0Slot];
                    const uint32_t startCol = q * qn;
                    LoadData2dTransposeParams lp{};
                    lp.dstFracGap = 0U;
                    if (qn < pk) {
                        lp.repeatTimes = pk / 32U;
                        lp.srcStride = 1U;
                        lp.dstGap = qn / 16U - 1U;
                        for (uint32_t col = 0U; col < qn; col += 32U) {
                            LoadDataWithTranspose(bl[col * 32U],
                                b1Slot[(startCol + col) * upChunk + inner * 32U], lp);
                        }
                    } else {
                        lp.repeatTimes = qn / 32U;
                        lp.srcStride = upChunk / 32U;
                        lp.dstGap = 1U;
                        for (uint32_t group = 0U; group < pk / 32U; ++group) {
                            LoadDataWithTranspose(bl[group * qn * 32U],
                                b1Slot[startCol * upChunk + (inner + group * 32U) * 32U], lp);
                        }
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp{};
                    mp.m = 1U; mp.n = qn; mp.k = pk;
                    mp.cmatrixInitVal = initC;
                    mp.unitFlag = 0U;
                    Mmad(c[startCol * 16U], a0[a0Off], bl, mp);
                    if (quarters == 1U) { PipeBarrier<PIPE_M>(); }
                    SetFlag<HardEvent::M_MTE1>(mev);
                }
            }
            ki = nextKi;
            if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); }
            else if (slot == 1U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
            else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
            slot = (slot == 2U) ? 0U : (slot + 1U);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (kk > firstK) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 fp{};
        fp.nSize = n; fp.mSize = 1U; fp.srcStride = 16U; fp.dstStride = n;
        fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        Fixpipe(partial, c, fp);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

    template<bool FULL_CHUNK>
    __aicore__ inline void ComputeChunk(LocalTensor<int8_t> a0, LocalTensor<int8_t> b1,
        LocalTensor<int8_t> b0, LocalTensor<int32_t> c, uint32_t n, uint32_t ki,
        uint32_t chunk, uint32_t slot)
    {
        if (n == 256U) {
            constexpr uint32_t QN = 128U, QTK = 256U;
            const uint32_t upC = FULL_CHUNK ? BK : Up(chunk);
            for (uint32_t inner = 0U; inner < (FULL_CHUNK ? BK : chunk); inner += QTK) {
                const uint32_t pk = FULL_CHUNK ? QTK : Up(Min(QTK, chunk - inner));
                for (uint32_t q = 0U; q < 2U; ++q) {
                    const event_t ev = static_cast<event_t>(4U + q);
                    WaitFlag<HardEvent::M_MTE1>(ev);
                    auto bl = b0[q * QN * QTK];
                    const uint32_t startCol = q * QN;
                    LoadData2dTransposeParams lp{};
                    lp.dstFracGap = 0U;
                    if (QN < pk) {
                        lp.repeatTimes = pk / 32U; lp.srcStride = 1U; lp.dstGap = QN / 16U - 1U;
                        for (uint32_t col = 0U; col < QN; col += 32U) {
                            LoadDataWithTranspose(bl[col * 32U],
                                b1[slot * NC * BK + (startCol + col) * upC + inner * 32U], lp);
                        }
                    } else {
                        lp.repeatTimes = QN / 32U; lp.srcStride = upC / 32U; lp.dstGap = 1U;
                        for (uint32_t group = 0U; group < pk / 32U; ++group) {
                            LoadDataWithTranspose(bl[group * QN * 32U],
                                b1[slot * NC * BK + startCol * upC + (inner + group * 32U) * 32U], lp);
                        }
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp{};
                    mp.m = MC; mp.n = QN; mp.k = pk;
                    mp.cmatrixInitVal = (ki == 0U && inner == 0U); mp.unitFlag = 0U;
                    Mmad(c[startCol * MC], a0[(ki + inner) * MC], bl, mp);
                    SetFlag<HardEvent::M_MTE1>(ev);
                }
            }
            return;
        }
        #pragma unroll 4
        for (uint32_t inner = 0U; inner < (FULL_CHUNK ? BK : chunk); inner += TK) {
            const uint32_t pk = FULL_CHUNK ? TK : Up(Min(TK, chunk - inner)), operand = (inner / TK) & 1U;
            const event_t ev = static_cast<event_t>(4U + operand);
            WaitFlag<HardEvent::M_MTE1>(ev);
            auto bl = b0[operand * NC * TK];
            LoadData2dTransposeParams lp{};
            lp.repeatTimes = n / 32U; lp.srcStride = FULL_CHUNK ? BK / 32U : Up(chunk) / 32U;
            lp.dstGap = 1U; lp.dstFracGap = 0U;
            #pragma unroll 4
            for (uint32_t group = 0U; group < pk / 32U; ++group) {
                LoadDataWithTranspose(bl[group * n * 32U],
                    b1[slot * NC * BK + (inner + group * 32U) * 32U], lp);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp{};
            mp.m = MC; mp.n = n; mp.k = pk; mp.cmatrixInitVal = (ki == 0U && inner == 0U); mp.unitFlag = 0U;
            Mmad(c, a0[(ki + inner) * MC], bl, mp);
            if (MC * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
            SetFlag<HardEvent::M_MTE1>(ev);
        }
    }

    __aicore__ inline void Compute(GlobalTensor<int8_t> a, GlobalTensor<int8_t> bFull, uint64_t bOff,
        GlobalTensor<int32_t> partial, uint32_t m, uint32_t n, uint32_t k, uint32_t kk)
    {
        SetMMLayoutTransform(false);
        LocalTensor<int8_t> a1(TPosition::A1, 0U, MC * CK);
        LocalTensor<int8_t> b1(TPosition::B1, MC * CK, 3U * NC * BK);
        LocalTensor<int8_t> a0(TPosition::A2, 0U, MC * CK);
        LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * NC * TK);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, MC * NC);
        const uint32_t firstK = Min(FIRST_BK, kk);
        Nd2NzParams ap{};
        ap.ndNum = 1U; ap.nValue = m; ap.dValue = kk;
        ap.srcDValue = k; ap.dstNzC0Stride = MC; ap.dstNzNStride = 1U;
        if (m >= 4U && (k % 4U == 0U) && (kk % 4U == 0U) &&
            ((reinterpret_cast<uint64_t>(a.GetPhyAddr()) & 3ULL) == 0ULL)) {
            GlobalTensor<float> carrier;
            carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(a.GetPhyAddr())));
            ap.dValue = kk / 4U; ap.srcDValue = k / 4U;
            DataCopy(a1.template ReinterpretCast<float>(), carrier, ap);
        } else {
            DataCopy(a1, a, ap);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        bFull.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        auto b = bFull[bOff];
        CopyB(b1, b, firstK, n);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        uint32_t pfKi = firstK;
        if (pfKi < kk) {
            const uint32_t s1K = Min(BK, kk - pfKi);
            CopyB(b1[NC * BK], b[static_cast<uint64_t>(pfKi) * n], s1K, n);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            pfKi += s1K;
        }
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData2DParams al{};
        al.repeatTimes = static_cast<uint8_t>(Up(kk) / 32U); al.srcStride = 1U;
        LoadData(a0, a1, al);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        uint32_t pfSlot = 2U;
        for (uint32_t ki = 0U, slab = 0U, slot = 0U; ki < kk; ++slab) {
            const uint32_t chunk = (slab == 0U) ? firstK : Min(BK, kk - ki);
            const uint32_t nextKi = ki + chunk;
            if (pfKi < kk) {
                const uint32_t pfChunk = Min(BK, kk - pfKi);
                if (pfSlot == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    CopyB(b1, b[static_cast<uint64_t>(pfKi) * n], pfChunk, n);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                } else if (pfSlot == 1U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    CopyB(b1[NC * BK], b[static_cast<uint64_t>(pfKi) * n], pfChunk, n);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    CopyB(b1[2U * NC * BK], b[static_cast<uint64_t>(pfKi) * n], pfChunk, n);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
                pfKi += pfChunk;
                pfSlot = (pfSlot == 2U) ? 0U : (pfSlot + 1U);
            }
            if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
            else if (slot == 1U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
            else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
            if (chunk == BK) {
                ComputeChunk<true>(a0, b1, b0, c, n, ki, chunk, slot);
            } else {
                ComputeChunk<false>(a0, b1, b0, c, n, ki, chunk, slot);
            }
            ki = nextKi;
            if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); }
            else if (slot == 1U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
            else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
            slot = (slot == 2U) ? 0U : (slot + 1U);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (kk > firstK) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 fp{};
        fp.nSize = n; fp.mSize = m; fp.srcStride = MC; fp.dstStride = n;
        fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        Fixpipe(partial, c, fp);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

    // 20-private-plane binary-tree reduction epilogue (ZERO ZeroPlane, ZERO SyncAll, ZERO AtomicAdd!).
    template<bool IS_M1>
    __aicore__ inline void PostPrivatePlanes(GlobalTensor<int32_t> p, GM_ADDR scale, GM_ADDR token,
        GM_ADDR out, uint32_t m, uint32_t n, uint32_t cores, uint32_t scaleLen)
    {
        const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t workers = cores * static_cast<uint32_t>(GetTaskRation());
        const uint32_t colsTile = (m * Div(n, 64U) <= workers) ? 64U :
            ((m * Div(n, 128U) <= workers) ? 128U : n);
        const uint32_t packetsPerRow = Div(n, colsTile);
        const uint32_t packets = m * packetsPerRow;
        if (worker >= packets) { WaitEvent(4U); return; }

        GlobalTensor<float> sg, tg;
        GlobalTensor<bfloat16_t> og;
        sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen);
        tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(token), m);
        og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), m * n);
        LocalTensor<int32_t> sums(TPosition::VECCALC, 0U, 20U * NC);
        LocalTensor<float> values(TPosition::VECCALC, 32768U, NC);
        LocalTensor<float> channels(TPosition::VECCALC, 33792U, NC);
        LocalTensor<bfloat16_t> result(TPosition::VECCALC, 34816U, NC);
        LocalTensor<float> tokBuf(TPosition::VECCALC, 35840U, 8U);

        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
        const bool doPre = (packets <= workers);
        if (doPre) {
            const uint32_t row0 = IS_M1 ? 0U : (worker / packetsPerRow);
            const uint32_t col0 = IS_M1 ? (worker * colsTile) : ((worker - row0 * packetsPerRow) * colsTile);
            const uint32_t cols0 = Min(colsTile, n - col0);
            if (scaleLen == 1U) { DataCopyPad(channels, sg, sp, pad); }
            else { DataCopy(channels, sg[col0], cols0); }
            DataCopyPad(tokBuf, tg[row0], sp, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const float tv = tokBuf.GetValue(0U);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            if (scaleLen == 1U) { Duplicate<float>(channels, channels.GetValue(0U) * tv, cols0); }
            else { Muls(channels, channels, tv, cols0); }
            PipeBarrier<PIPE_V>();
        }

        WaitEvent(4U);
        const uint32_t planeElems = m * n;
        for (uint32_t pkt = worker; pkt < packets; pkt += workers) {
            const uint32_t row = IS_M1 ? 0U : (pkt / packetsPerRow);
            const uint32_t col = IS_M1 ? (pkt * colsTile) : ((pkt - row * packetsPerRow) * colsTile);
            const uint32_t cols = Min(colsTile, n - col);
            DataCopyParams cp{static_cast<uint16_t>(cores), static_cast<uint16_t>(cols / 8U),
                static_cast<uint16_t>((planeElems - cols) / 8U), 0U};
            DataCopy(sums, p[row * n + col], cp);
            if (!doPre) {
                if (scaleLen == 1U) { DataCopyPad(channels, sg, sp, pad); }
                else { DataCopy(channels, sg[col], cols); }
                DataCopyPad(tokBuf, tg[row], sp, pad);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            for (uint32_t cnt = cores; cnt > 1U;) {
                const uint32_t upper = (cnt + 1U) / 2U;
                Add(sums, sums, sums[upper * cols], (cnt - upper) * cols);
                PipeBarrier<PIPE_V>();
                cnt = upper;
            }
            Cast(values, sums, RoundMode::CAST_RINT, cols);
            PipeBarrier<PIPE_V>();
            if (doPre) {
                Mul(values, values, channels, cols);
            } else {
                const float tv = tokBuf.GetValue(0U);
                if (scaleLen == 1U) { Muls(values, values, channels.GetValue(0U) * tv, cols); }
                else {
                    Mul(values, values, channels, cols);
                    PipeBarrier<PIPE_V>();
                    Muls(values, values, tv, cols);
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(result, values, RoundMode::CAST_RINT, cols);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(og[row * n + col], result, cols);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

public:
    __aicore__ inline void RunGemv1(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR token,
        GM_ADDR out, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t n = fh.n, k = fh.k, cores = fh.usedCoreNum;
        GlobalTensor<int32_t> p;
        p.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
            static_cast<uint64_t>(cores) * n + 8U);
        if ASCEND_IS_AIC {
            const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
            uint32_t ko = 0U, kk = 0U;
            KRange(fh, core, k, fh.singleCoreK, ko, kk);
            GlobalTensor<int8_t> a, b;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), k);
            b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
            b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            ComputeGemv1(a[ko], b[static_cast<uint64_t>(ko) * n], p[static_cast<uint64_t>(core) * n], n, kk);
        }
        if ASCEND_IS_AIV {
            PostPrivatePlanes<true>(p, scale, token, out, 1U, n, cores, fh.scaleLen);
        }
    }

    __aicore__ inline void RunSmallM(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR token,
        GM_ADDR out, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, cores = fh.usedCoreNum;
        GlobalTensor<int32_t> p;
        p.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
            static_cast<uint64_t>(cores) * m * n + 8U);
        if ASCEND_IS_AIC {
            const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
            uint32_t ko = 0U, kk = 0U;
            KRange(fh, core, k, fh.singleCoreK, ko, kk);
            GlobalTensor<int8_t> a, b;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
            Compute(a[ko], b, static_cast<uint64_t>(ko) * n,
                p[static_cast<uint64_t>(core) * m * n], m, n, k, kk);
        }
        if ASCEND_IS_AIV {
            PostPrivatePlanes<false>(p, scale, token, out, m, n, cores, fh.scaleLen);
        }
    }
};
}
#endif
