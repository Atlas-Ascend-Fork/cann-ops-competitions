#ifndef QBM_RAW_PLANES_H
#define QBM_RAW_PLANES_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
namespace NsQuantBatchMatMulV3 {
using namespace AscendC;

constexpr IsResetLoad3dConfig QBM_LEAN_KEEP_LOAD3D = {false, false};
constexpr IsResetLoad3dConfig QBM_LEAN_SET_FMATRIX = {true, false};

__aicore__ inline bool QbmExactWaveSplit(const QbmFastHeader& fh,
    uint32_t k, uint32_t kSplits, uint32_t numPlanes)
{
    const uint32_t grain = fh.rawSplitKGrain;
    const uint32_t base = fh.rawSplitKBase;
    const uint32_t extra = fh.rawSplitKExtra;
    const uint32_t full = fh.rawSplitKFullWorkers;
    if (grain < 256U || base == 0U || extra == 0U || numPlanes == 0U || kSplits < numPlanes || full < extra) {
        return false;
    }
    const uint64_t fullSpan = static_cast<uint64_t>(full) * base + static_cast<uint64_t>(extra) * grain;
    const uint32_t tailSpan = (k > fullSpan) ? static_cast<uint32_t>(k - fullSpan) : 0U;
    const bool hasExactTail = (kSplits == full + 1U) && (tailSpan == base);
    const uint32_t totalSmall = (full - extra) + (hasExactTail ? 1U : 0U);
    return (totalSmall == numPlanes) && (numPlanes + extra == kSplits);
}

__aicore__ inline void QbmBalancedAscendingKRange(const QbmFastHeader& fh,
    uint32_t ki, uint32_t k, uint32_t sk, uint32_t& ko, uint32_t& count,
    uint32_t leadCap = 4U, bool exactWave = false)
{
    const uint32_t grain = fh.rawSplitKGrain;
    if (grain == 0U) {
        ko = ki * sk;
        count = (k - ko) < sk ? (k - ko) : sk;
        return;
    }
    const uint32_t base = fh.rawSplitKBase;
    const uint32_t extra = fh.rawSplitKExtra;
    const uint32_t full = fh.rawSplitKFullWorkers;
    if (exactWave) {
        if (ki < leadCap) {
            ko = ki * base;
            count = base;
        } else {
            ko = leadCap * base + (ki - leadCap) * (base + grain);
            count = base + grain;
        }
        return;
    }
    const uint32_t smallW = full - extra;
    const uint32_t leadSmall = (smallW >= leadCap) ? leadCap : smallW;
    if (ki < leadSmall) {
        ko = ki * base;
        count = base;
    } else if (ki < leadSmall + extra) {
        ko = leadSmall * base + (ki - leadSmall) * (base + grain);
        count = base + grain;
    } else if (ki < full) {
        ko = ki * base + extra * grain;
        count = base;
    } else {
        ko = full * base + extra * grain;
        count = k - ko;
    }
}

__aicore__ inline void QbmBalancedAscendingKRange(const QuantBatchMatMulV3TilingData* td,
    uint32_t ki, uint32_t k, uint32_t sk, uint32_t& ko, uint32_t& count)
{
    QbmFastHeader fh{};
    fh.rawSplitKGrain = td->rawSplitKGrain;
    fh.rawSplitKBase = td->rawSplitKBase;
    fh.rawSplitKExtra = td->rawSplitKExtra;
    fh.rawSplitKFullWorkers = td->rawSplitKFullWorkers;
    QbmBalancedAscendingKRange(fh, ki, k, sk, ko, count);
}

__aicore__ inline void QbmZeroPlaneAiv(GlobalTensor<int32_t> pg, uint32_t totalElems,
    uint32_t worker, uint32_t workers, uint16_t notifyEv)
{
    const uint32_t totalBlks = totalElems / 8U;
    const uint32_t baseBlks = totalBlks / workers;
    const uint32_t remBlks = totalBlks % workers;
    const uint32_t myBlks = baseBlks + (worker < remBlks ? 1U : 0U);
    if (myBlks > 0U) {
        const uint32_t startElem = (worker * baseBlks + (worker < remBlks ? worker : remBlks)) * 8U;
        const uint32_t myElems = myBlks * 8U;
        constexpr uint32_t MAX_Z = 8192U;
        const uint32_t initElems = myElems < MAX_Z ? myElems : MAX_Z;
        LocalTensor<int32_t> zbuf(TPosition::VECCALC, 0U, MAX_Z);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Duplicate<int32_t>(zbuf, 0, initElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        for (uint32_t off = 0U; off < myElems; off += MAX_Z) {
            const uint32_t cur = (myElems - off) < MAX_Z ? (myElems - off) : MAX_Z;
            DataCopy(pg[startElem + off], zbuf, cur);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }
    SyncAll();
    NotifyEvent<PIPE_MTE3>(notifyEv);
}

class QbmSpatialSplitK {
    static constexpr uint32_t MAX_M = 128U;
    static constexpr uint32_t MAX_N = 256U;
    static constexpr uint32_t MAX_NHALF = 128U;
    static constexpr uint32_t SLAB_K = 512U;
    static constexpr uint32_t K0 = 256U;
    static_assert(2U * MAX_M * SLAB_K + 2U * MAX_N * SLAB_K <= 512U * 1024U, "L1 capacity");
    static_assert(2U * MAX_M * K0 <= 64U * 1024U, "L0A capacity");
    static_assert(2U * MAX_NHALF * K0 <= 64U * 1024U, "L0B capacity");
    static_assert(MAX_M * MAX_N * sizeof(int32_t) <= 128U * 1024U, "L0C capacity");

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

    __aicore__ inline void CopyB32(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
        uint32_t rows, uint32_t cols, uint32_t stride)
    {
        Nd2NzParams p{};
        p.ndNum = 1U; p.nValue = rows; p.dValue = cols / 4U; p.srcDValue = stride / 4U;
        p.dstNzC0Stride = rows; p.dstNzNStride = 1U;
        GlobalTensor<float> carrier;
        carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
            const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
        DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
    }

    __aicore__ inline void LoadBSlice(LocalTensor<int8_t> b0, LocalTensor<int8_t> b1Base,
        uint32_t startCol, uint32_t width, uint32_t curSlabK, uint32_t inner, uint32_t ck)
    {
        LoadData2dTransposeParams bp{};
        bp.dstFracGap = 0U;
        if (width < ck) {
            bp.repeatTimes = ck / 32U;
            bp.srcStride = 1U;
            bp.dstGap = width / 16U - 1U;
            for (uint32_t col = 0U; col < width; col += 32U) {
                LoadDataWithTranspose(b0[col * 32U],
                    b1Base[(startCol + col) * curSlabK + inner * 32U], bp);
            }
        } else {
            bp.repeatTimes = width / 32U;
            bp.srcStride = curSlabK / 32U;
            bp.dstGap = 1U;
            for (uint32_t group = 0U; group < ck / 32U; ++group) {
                LoadDataWithTranspose(b0[group * width * 32U],
                    b1Base[startCol * curSlabK + (inner + group * 32U) * 32U], bp);
            }
        }
    }

    __aicore__ inline void ComputeTile(GlobalTensor<int8_t> a, GlobalTensor<int8_t> b,
        GlobalTensor<int32_t> out, uint32_t tileM, uint32_t n, uint32_t count,
        uint32_t aStride, uint32_t bStride, uint32_t outStride, bool atomicOut, uint32_t firstSlabCap)
    {
        SetMMLayoutTransform(false);
        const uint32_t n0 = ((n / 2U + 31U) / 32U) * 32U;
        const uint32_t n1 = n - n0;
        LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * MAX_M * SLAB_K);
        LocalTensor<int8_t> b1(TPosition::B1, 2U * MAX_M * SLAB_K, 2U * MAX_N * SLAB_K);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * MAX_M * K0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * MAX_NHALF * K0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, MAX_M * MAX_N);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        const uint32_t firstK = Min(firstSlabCap, count);
        CopyB32(a1, a, tileM, firstK, aStride);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        CopyB32(b1, b, firstK, n, bStride);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        uint32_t opIdx = 0U, prevSlabK = 0U;
        for (uint32_t kOff = 0U, slab = 0U; kOff < count; ++slab) {
            const uint32_t slot = slab & 1U;
            const uint32_t curSlabK = (slab == 0U) ? firstK : Min(SLAB_K, count - kOff);
            const uint32_t nextOff = kOff + curSlabK;
            if (nextOff < count) {
                const uint32_t next = slot ^ 1U;
                const event_t nextEv = static_cast<event_t>(2U + next);
                const uint32_t nextK = Min(SLAB_K, count - nextOff);
                WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
                CopyB32(a1[next * MAX_M * SLAB_K], a[nextOff], tileM, nextK, aStride);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(next));
                CopyB32(b1[next * MAX_N * SLAB_K],
                    b[static_cast<uint64_t>(nextOff) * bStride], nextK, n, bStride);
                SetFlag<HardEvent::MTE2_MTE1>(nextEv);
            }
            auto a1Slot = a1[slot * MAX_M * SLAB_K];
            auto b1Slot = b1[slot * MAX_N * SLAB_K];
            for (uint32_t inner = 0U; inner < curSlabK; inner += K0, ++opIdx) {
                const uint32_t ck = Min(K0, curSlabK - inner);
                const uint32_t op = opIdx & 1U;
                const event_t aReady = static_cast<event_t>(6U + op);
                if (inner == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(slot)); }
                WaitFlag<HardEvent::M_MTE1>(aReady);
                auto al = a2[op * MAX_M * K0];
                LoadData3DParamsV2<int8_t> ap{};
                ap.l1H = 1U; ap.l1W = tileM; ap.channelSize = curSlabK;
                ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
                ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
                ap.mStartPt = 0U; ap.kStartPt = inner;
                ap.mExtension = tileM; ap.kExtension = ck;
                if ((kOff == 0U && inner == 0U) || (inner == 0U && curSlabK != prevSlabK)) {
                    LoadData<int8_t, QBM_LEAN_SET_FMATRIX>(al, a1Slot, ap);
                } else {
                    LoadData<int8_t, QBM_LEAN_KEEP_LOAD3D>(al, a1Slot, ap);
                }
                if (inner == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + slot)); }
                const bool first = (kOff == 0U && inner == 0U);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                LoadBSlice(b2, b1Slot, 0U, n0, curSlabK, inner, ck);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp0{};
                mp0.m = tileM; mp0.n = n0; mp0.k = ck;
                mp0.cmatrixInitVal = first; mp0.unitFlag = 0U;
                Mmad(c, al, b2, mp0);
                if (tileM * n0 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                LoadBSlice(b2[MAX_NHALF * K0], b1Slot, n0, n1, curSlabK, inner, ck);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp1{};
                mp1.m = tileM; mp1.n = n1; mp1.k = ck;
                mp1.cmatrixInitVal = first; mp1.unitFlag = 0U;
                Mmad(c[n0 * tileM], al, b2[MAX_NHALF * K0], mp1);
                if (tileM * n1 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                SetFlag<HardEvent::M_MTE1>(aReady);
            }
            prevSlabK = curSlabK;
            kOff = nextOff;
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + slot));
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        if (atomicOut) {
            WaitEvent(5U);
            SetAtomicAdd<int32_t>();
        }
        FixpipeParamsV220 fp{};
        fp.nSize = n; fp.mSize = tileM; fp.srcStride = tileM; fp.dstStride = outStride;
        fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        Fixpipe(out, c, fp);
        if (atomicOut) { SetAtomicNone(); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
        PipeBarrier<PIPE_FIX>();
    }

public:
    __aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, sl = fh.scaleLen;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t kSplits = cores / 2U;
        const bool atomicPlanes = (kSplits >= 4U);
        const uint32_t redPlanes = atomicPlanes ? 2U : kSplits;
        GlobalTensor<int8_t> ag, bg;
        GlobalTensor<int32_t> pg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
            static_cast<uint64_t>(m) * n * redPlanes + 8U);
        if ASCEND_IS_AIC {
            const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
            const uint32_t ki = core / 2U;
            const uint32_t planeKi = atomicPlanes ? (ki & 1U) : ki;
            const uint32_t mi = core % 2U;
            const uint32_t mo = mi * MAX_M;
            const uint32_t tileM = Min(MAX_M, m - mo);
            uint32_t ko = 0U, count = 0U;
            QbmBalancedAscendingKRange(fh, ki, k, fh.singleCoreK, ko, count);
            const uint32_t firstSlabCap = ((k & 511U) == 0U && (ko & 511U) == 256U && count > 256U) ? 256U : SLAB_K;
            if ((k & 511U) == 0U) {
                ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            ComputeTile(ag[static_cast<uint64_t>(mo) * k + ko],
                bg[static_cast<uint64_t>(ko) * n],
                pg[(static_cast<uint64_t>(planeKi) * m + mo) * n],
                tileM, n, count, k, n, n, atomicPlanes, firstSlabCap);
            CrossCoreSetFlag<0, PIPE_FIX>(0U);
            CrossCoreWaitFlag(0U);
            NotifyEvent<PIPE_FIX>(4U);
        }
        if ASCEND_IS_AIV {
            constexpr uint32_t TILE = 4096U;
            constexpr uint32_t VALUE_OFFSET = 4096U;
            constexpr uint32_t SCRATCH = 160U * 1024U;
            static_assert(TILE <= VALUE_OFFSET && (VALUE_OFFSET + TILE) * sizeof(int32_t) <= SCRATCH,
                "Reduced tile and scaled values must not overlap");
            const uint32_t workers = cores * static_cast<uint32_t>(GetTaskRation());
            const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
            if (atomicPlanes) {
                QbmZeroPlaneAiv(pg, m * n * redPlanes, worker, workers, 5U);
            }
            const uint32_t baseRows = m / workers;
            const uint32_t remRows = m % workers;
            const uint32_t myRows = baseRows + (worker < remRows ? 1U : 0U);
            const uint32_t maxRows = Min(16U, Min(TILE / n, SCRATCH / sizeof(int32_t) / redPlanes / n));
            if (myRows == 0U || maxRows == 0U) { WaitEvent(4U); return; }
            const uint32_t rowStart = worker * baseRows + (worker < remRows ? worker : remRows);
            GlobalTensor<float> sg, tg;
            GlobalTensor<bfloat16_t> og;
            sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), sl);
            tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
            og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
            LocalTensor<int32_t> storage(TPosition::VECCALC, 0U, SCRATCH / sizeof(int32_t));
            LocalTensor<float> scales(TPosition::VECCALC, SCRATCH, n + 32U);
            LocalTensor<float> preBroad(TPosition::VECCALC, SCRATCH + 2048U, 128U);

            DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
            if (sl == 1U) {
                DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
                DataCopyPad(scales, sg, sp, pad);
            } else {
                DataCopy(scales, sg, n);
            }
            const uint32_t preRows = Min(maxRows, myRows);
            DataCopyExtParams tp0{1U, static_cast<uint32_t>(preRows * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(scales[n], tg[rowStart], tp0, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const float chScalar = (sl == 1U) ? scales.GetValue(0U) : 0.0f;
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Brcb(preBroad, scales[n], static_cast<uint8_t>(Div(preRows, 8U)), {1, 8});
            PipeBarrier<PIPE_V>();

            WaitEvent(4U);
            for (uint32_t off = 0U; off < myRows; off += maxRows) {
                const uint32_t row = rowStart + off;
                const uint32_t rows = Min(maxRows, myRows - off);
                const uint32_t elems = rows * n;
                DataCopyParams cp{static_cast<uint16_t>(redPlanes), static_cast<uint16_t>(elems / 8U),
                    static_cast<uint16_t>((m * n - elems) / 8U), 0U};
                DataCopy(storage, pg[static_cast<uint64_t>(row) * n], cp);
                if (off != 0U) {
                    DataCopyExtParams tp{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
                    DataCopyPad(scales[n], tg[row], tp, pad);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (uint32_t count = redPlanes; count > 1U;) {
                    const uint32_t upper = (count + 1U) / 2U;
                    Add(storage, storage, storage[upper * elems], (count - upper) * elems);
                    PipeBarrier<PIPE_V>();
                    count = upper;
                }
                auto values = storage[VALUE_OFFSET].template ReinterpretCast<float>();
                Cast(values, storage, RoundMode::CAST_RINT, elems);
                PipeBarrier<PIPE_V>();
                const uint8_t rb = static_cast<uint8_t>(n / 8U);
                if (sl == 1U) {
                    Muls(values, values, chScalar, elems);
                } else {
                    BinaryRepeatParams p{1, 1, 1, rb, rb, 0};
                    for (uint32_t col = 0U; col < n; col += 64U) {
                        Mul(values[col], values[col], scales[col], Min(64U, n - col),
                            static_cast<uint8_t>(rows), p);
                    }
                }
                PipeBarrier<PIPE_V>();
                if (off != 0U) {
                    Brcb(preBroad, scales[n], static_cast<uint8_t>(Div(rows, 8U)), {1, 8});
                    PipeBarrier<PIPE_V>();
                }
                BinaryRepeatParams p{1, 1, 0, rb, rb, 1};
                for (uint32_t col = 0U; col < n; col += 64U) {
                    Mul(values[col], values[col], preBroad, Min(64U, n - col),
                        static_cast<uint8_t>(rows), p);
                }
                PipeBarrier<PIPE_V>();
                auto result = storage.template ReinterpretCast<bfloat16_t>();
                Cast(result, values, RoundMode::CAST_RINT, elems);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(og[static_cast<uint64_t>(row) * n], result, elems);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};

class QbmStreamRawSplitK {
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }
    __aicore__ inline uint32_t Up16(uint32_t a) { return (a + 15U) / 16U * 16U; }
    __aicore__ inline uint32_t Up32(uint32_t a) { return (a + 31U) / 32U * 32U; }

    __aicore__ inline void CopyNd2NzSmart(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
        uint32_t rows, uint32_t cols, uint32_t stride, uint32_t dstC0Stride)
    {
        Nd2NzParams p{};
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(rows);
        p.dstNzC0Stride = static_cast<uint16_t>(dstC0Stride);
        p.dstNzNStride = 1U;
        if ((cols & 3U) == 0U && (stride & 3U) == 0U &&
            ((reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 3ULL) == 0ULL) &&
            (stride >> 2) <= 65535U) {
            p.dValue = static_cast<uint16_t>(cols >> 2);
            p.srcDValue = static_cast<uint16_t>(stride >> 2);
            GlobalTensor<float> car;
            car.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
            DataCopy(dst.template ReinterpretCast<float>(), car, p);
        } else {
            p.dValue = static_cast<uint16_t>(cols);
            p.srcDValue = static_cast<uint16_t>(stride);
            DataCopy(dst, src, p);
        }
    }

    __aicore__ inline void LoadBSlice(LocalTensor<int8_t> b0, LocalTensor<int8_t> b1Base,
        uint32_t startCol, uint32_t width, uint32_t curK, uint32_t inner, uint32_t ck)
    {
        LoadData2dTransposeParams bp{};
        bp.dstFracGap = 0U;
        if (width < ck) {
            bp.repeatTimes = ck / 32U; bp.srcStride = 1U; bp.dstGap = width / 16U - 1U;
            for (uint32_t col = 0U; col < width; col += 32U) {
                LoadDataWithTranspose(b0[col * 32U],
                    b1Base[(startCol + col) * curK + inner * 32U], bp);
            }
        } else {
            bp.repeatTimes = width / 32U; bp.srcStride = curK / 32U; bp.dstGap = 1U;
            for (uint32_t group = 0U; group < ck / 32U; ++group) {
                LoadDataWithTranspose(b0[group * width * 32U],
                    b1Base[startCol * curK + (inner + group * 32U) * 32U], bp);
            }
        }
    }

    __aicore__ inline void LoadASlice(LocalTensor<int8_t> a0, LocalTensor<int8_t> a1Base,
        uint32_t mStart, uint32_t mExt, uint32_t aPitch, uint32_t curK,
        uint32_t inner, uint32_t ck, bool resetConfig)
    {
        LoadData3DParamsV2<int8_t> ap{};
        ap.l1H = 1U; ap.l1W = aPitch; ap.channelSize = curK;
        ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
        ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
        ap.mStartPt = mStart; ap.kStartPt = inner;
        ap.mExtension = mExt; ap.kExtension = ck;
        if (resetConfig) {
            LoadData<int8_t, QBM_LEAN_SET_FMATRIX>(a0, a1Base, ap);
        } else {
            LoadData<int8_t, QBM_LEAN_KEEP_LOAD3D>(a0, a1Base, ap);
        }
    }

    __aicore__ inline void EmitFixTile(GlobalTensor<int32_t> dst, LocalTensor<int32_t> c,
        uint32_t m, uint32_t mExt, uint32_t n, uint32_t dstStride, bool atomic, uint8_t unitFlag = 0U)
    {
        if (atomic) { SetAtomicAdd<int32_t>(); }
        FixpipeParamsV220 fp{};
        fp.nSize = n; fp.mSize = m; fp.srcStride = mExt;
        fp.dstStride = dstStride; fp.ndNum = 1U;
        fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = unitFlag;
        Fixpipe(dst, c, fp);
        if (atomic) { SetAtomicNone(); }
    }

    static __aicore__ inline uint16_t StripFlag(uint32_t ms)
    {
        return (ms < 3U) ? static_cast<uint16_t>(1U + ms) : static_cast<uint16_t>(2U + ms);
    }

    __aicore__ inline void EmitFixAndSync(GlobalTensor<int32_t> pg, LocalTensor<int32_t> c,
        uint32_t m, uint32_t mExt, uint32_t np, uint32_t outStride,
        bool useAtomic, bool useFirstPartial, bool isFirstPartial)
    {
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        if (useFirstPartial) {
            if (isFirstPartial) {
                EmitFixTile(pg, c, m, mExt, np, outStride, false, 0U);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<0, PIPE_FIX>(1U);
                CrossCoreWaitFlag(1U);
            } else {
                CrossCoreWaitFlag(1U);
                EmitFixTile(pg, c, m, mExt, np, outStride, true, 0U);
                PipeBarrier<PIPE_FIX>();
            }
        } else {
            if (useAtomic) { WaitEvent(5U); }
            EmitFixTile(pg, c, m, mExt, np, outStride, useAtomic, 0U);
            PipeBarrier<PIPE_FIX>();
        }
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

    __aicore__ inline uint32_t CalcResASlabK(uint32_t off, uint32_t sIdx,
        uint32_t count, uint32_t slabK, uint32_t firstK)
    {
        if (sIdx == 0U) { return firstK; }
        const uint32_t rem = count - off;
        if (slabK == 512U && rem == 512U) {
            return 256U;
        }
        return Min(slabK, rem);
    }

    template<bool N_SPLIT>
    __aicore__ inline void ComputeResidentA(GlobalTensor<int8_t> a, GlobalTensor<int8_t> b,
        GlobalTensor<int32_t> pg, uint32_t m, uint32_t n, uint32_t outStride, uint32_t count,
        uint32_t aStride, bool useAtomic, bool useFirstPartial, bool isFirstPartial)
    {
        SetMMLayoutTransform(false);
        if (useFirstPartial && !isFirstPartial) {
            CrossCoreSetFlag<0, PIPE_FIX>(1U);
        }
        const uint32_t mExt = Up16(m);
        const uint32_t np = Up32(n);
        const uint32_t upCount = Up32(count);
        const uint32_t aBytes = mExt * upCount;
        const uint32_t n0 = N_SPLIT ? 128U : np;
        const uint32_t n1 = N_SPLIT ? (np - 128U) : 0U;
        const bool canK224 = (2U * mExt * 224U <= 64U * 1024U && 2U * n0 * 224U <= 64U * 1024U);
        const uint32_t slabK = (aBytes + 2U * np * 512U <= 512U * 1024U) ? 512U :
            ((aBytes + 2U * np * 384U <= 512U * 1024U) ? 384U :
            ((aBytes + 2U * np * 256U <= 512U * 1024U) ? 256U :
            ((canK224 && aBytes + 2U * np * 224U <= 512U * 1024U) ? 224U :
            ((aBytes + 2U * np * 192U <= 512U * 1024U) ? 192U : 128U))));
        const uint32_t k0 = (2U * mExt * 256U <= 64U * 1024U && 2U * n0 * 256U <= 64U * 1024U && slabK >= 256U) ?
            256U : ((2U * mExt * 224U <= 64U * 1024U && 2U * n0 * 224U <= 64U * 1024U && slabK == 224U) ? 224U :
            ((2U * mExt * 192U <= 64U * 1024U && 2U * n0 * 192U <= 64U * 1024U && slabK == 192U) ? 192U : 128U));
        const uint32_t bL1Slot = np * slabK;
        const bool fixPadN = (outStride > np) && (mExt * outStride * sizeof(int32_t) <= 128U * 1024U);
        const uint32_t cCols = fixPadN ? outStride : np;

        LocalTensor<int8_t> a1(TPosition::A1, 0U, aBytes);
        LocalTensor<int8_t> b1(TPosition::B1, aBytes, 2U * bL1Slot);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * mExt * k0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * n0 * k0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, mExt * cCols);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if constexpr (N_SPLIT) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        const uint32_t firstK = Min(Min(slabK, 256U), count);
        CopyNd2NzSmart(a1, a, m, count, aStride, mExt);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        CopyNd2NzSmart(b1, b, firstK, n, n, Up32(firstK));
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        uint32_t opIdx = 0U;
        for (uint32_t slab = 0U, kOff = 0U; kOff < count; ++slab) {
            const uint32_t slot = slab & 1U;
            const uint32_t curK = CalcResASlabK(kOff, slab, count, slabK, firstK);
            const uint32_t upCurK = Up32(curK);
            const uint32_t nextOff = kOff + curK;
            if (nextOff < count) {
                const uint32_t next = slot ^ 1U;
                const uint32_t nextK = CalcResASlabK(nextOff, slab + 1U, count, slabK, firstK);
                if (next == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    CopyNd2NzSmart(b1, b[static_cast<uint64_t>(nextOff) * n], nextK, n, n, Up32(nextK));
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    CopyNd2NzSmart(b1[bL1Slot], b[static_cast<uint64_t>(nextOff) * n], nextK, n, n, Up32(nextK));
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
            }
            if (slab > 0U) {
                if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
            }
            auto b1Slot = b1[slot * bL1Slot];
            if constexpr (!N_SPLIT) {
                for (uint32_t inner = 0U; inner < upCurK; inner += k0, ++opIdx) {
                    const uint32_t ck = Min(k0, upCurK - inner);
                    const uint32_t op = opIdx & 1U;
                    const bool first = (slab == 0U && inner == 0U);
                    if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                    auto al = a2[op * mExt * k0];
                    auto bl = b2[op * np * k0];
                    if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                    LoadASlice(al, a1, 0U, mExt, mExt, upCount, kOff + inner, ck, first);
                    if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                    LoadBSlice(bl, b1Slot, 0U, np, upCurK, inner, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp{};
                    mp.m = mExt; mp.n = np; mp.k = ck; mp.cmatrixInitVal = first; mp.unitFlag = 0U;
                    Mmad(c, al, bl, mp);
                    if (mExt * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                }
            } else {
                for (uint32_t inner = 0U; inner < upCurK; inner += k0, ++opIdx) {
                    const uint32_t ck = Min(k0, upCurK - inner);
                    const uint32_t op = opIdx & 1U;
                    const bool first = (slab == 0U && inner == 0U);
                    if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); }
                    else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID7); }
                    auto al = a2[op * mExt * k0];
                    if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                    LoadASlice(al, a1, 0U, mExt, mExt, upCount, kOff + inner, ck, first);
                    if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    LoadBSlice(b2, b1Slot, 0U, n0, upCurK, inner, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp0{};
                    mp0.m = mExt; mp0.n = n0; mp0.k = ck; mp0.cmatrixInitVal = first; mp0.unitFlag = 0U;
                    Mmad(c, al, b2, mp0);
                    if (mExt * n0 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);

                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    LoadBSlice(b2[n0 * k0], b1Slot, n0, n1, upCurK, inner, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    MmadParams mp1{};
                    mp1.m = mExt; mp1.n = n1; mp1.k = ck; mp1.cmatrixInitVal = first; mp1.unitFlag = 0U;
                    Mmad(c[n0 * mExt], al, b2[n0 * k0], mp1);
                    if (mExt * n1 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID6); }
                    else { SetFlag<HardEvent::M_MTE1>(EVENT_ID7); }
                }
            }
            kOff = nextOff;
            if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
            else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if constexpr (N_SPLIT) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
        }
        EmitFixAndSync(pg, c, m, mExt, fixPadN ? outStride : ((n <= 16U) ? 16U : np),
            outStride, useAtomic, useFirstPartial, isFirstPartial);
    }

    __aicore__ inline void ComputeResidentB(GlobalTensor<int8_t> a, GlobalTensor<int8_t> b,
        GlobalTensor<int32_t> pg, uint32_t m, uint32_t n, uint32_t outStride, uint32_t count,
        uint32_t aStride, bool useAtomic, bool useFirstPartial, bool isFirstPartial)
    {
        SetMMLayoutTransform(false);
        if (useFirstPartial && !isFirstPartial) {
            CrossCoreSetFlag<0, PIPE_FIX>(1U);
        }
        const uint32_t mExt = Up16(m);
        const uint32_t np = Up32(n);
        const uint32_t upCount = Up32(count);
        const uint32_t bBytes = np * upCount;
        const uint32_t slabK = (bBytes + 2U * mExt * 1024U <= 512U * 1024U) ? 1024U :
            ((bBytes + 2U * mExt * 512U <= 512U * 1024U) ? 512U : 256U);
        const uint32_t k0 = (2U * mExt * 256U <= 64U * 1024U && 2U * np * 256U <= 64U * 1024U &&
            slabK >= 256U) ? 256U : 128U;
        const uint32_t aL1Slot = mExt * slabK;

        LocalTensor<int8_t> b1(TPosition::B1, 0U, bBytes);
        LocalTensor<int8_t> a1(TPosition::A1, bBytes, 2U * aL1Slot);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * mExt * k0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * np * k0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, mExt * np);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        const uint32_t firstK = Min(Min(slabK, 256U), count);
        const bool splitB = (count > 1024U) && (firstK == 256U) && ((count & 31U) == 0U);
        const uint32_t headB = splitB ? 512U : count;
        CopyNd2NzSmart(b1, b, headB, n, n, upCount);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        CopyNd2NzSmart(a1, a, m, firstK, aStride, mExt);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        if (splitB) {
            CopyNd2NzSmart(b1[headB * 32U], b[static_cast<uint64_t>(headB) * n],
                count - headB, n, n, upCount);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }
        bool waitedB1 = !splitB;

        uint32_t opIdx = 0U, prevUpCurK = 0U;
        for (uint32_t slab = 0U, kOff = 0U; kOff < count; ++slab) {
            const uint32_t slot = slab & 1U;
            const uint32_t curK = (slab == 0U) ? firstK :
                ((slab == 1U && splitB) ? Min(256U, count - kOff) : Min(slabK, count - kOff));
            const uint32_t upCurK = Up32(curK);
            const uint32_t nextOff = kOff + curK;
            if (nextOff < count) {
                const uint32_t next = slot ^ 1U;
                const uint32_t nextK = (slab == 0U && splitB) ?
                    Min(256U, count - nextOff) : Min(slabK, count - nextOff);
                if (next == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    CopyNd2NzSmart(a1, a[nextOff], m, nextK, aStride, mExt);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    CopyNd2NzSmart(a1[aL1Slot], a[nextOff], m, nextK, aStride, mExt);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
            }
            if (slab > 0U) {
                if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
            }
            auto a1Slot = a1[slot * aL1Slot];
            for (uint32_t inner = 0U; inner < upCurK; inner += k0, ++opIdx) {
                const uint32_t ck = Min(k0, upCurK - inner);
                const uint32_t op = opIdx & 1U;
                const bool first = (slab == 0U && inner == 0U);
                if (!waitedB1 && (kOff + inner >= headB)) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    waitedB1 = true;
                }
                if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                auto al = a2[op * mExt * k0];
                auto bl = b2[op * np * k0];
                if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                LoadASlice(al, a1Slot, 0U, mExt, mExt, upCurK, inner, ck,
                    first || (inner == 0U && upCurK != prevUpCurK));
                if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                LoadBSlice(bl, b1, 0U, np, upCount, kOff + inner, ck);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp{};
                mp.m = mExt; mp.n = np; mp.k = ck; mp.cmatrixInitVal = first; mp.unitFlag = 0U;
                Mmad(c, al, bl, mp);
                if (mExt * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
            }
            prevUpCurK = upCurK;
            kOff = nextOff;
            if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
            else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
        }

        if (!waitedB1) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        EmitFixAndSync(pg, c, m, mExt, np, outStride, useAtomic, useFirstPartial, isFirstPartial);
    }

    template<uint32_t K_PASSES>
    __aicore__ inline void ComputeBResidentMStrip(GlobalTensor<int8_t> a, GlobalTensor<int8_t> b,
        GlobalTensor<int32_t> pg, uint32_t m, uint32_t n, uint32_t outStride, uint32_t count,
        uint32_t aStride, bool useAtomic, uint32_t mStrip, uint32_t core = 0U)
    {
        SetMMLayoutTransform(false);
        const uint32_t np = Up32(n);
        const uint32_t pass0K = (K_PASSES == 1U) ? count : Up32((count + 1U) >> 1);
        const uint32_t pass1K = (K_PASSES == 2U) ? (count - pass0K) : 0U;
        const uint32_t upMaxPassK = Up32(pass0K);
        const uint32_t k0 = (2U * mStrip * 256U <= 64U * 1024U && 2U * np * 256U <= 64U * 1024U &&
            upMaxPassK >= 256U) ? 256U : 128U;
        const uint32_t bBytes = np * upMaxPassK;
        const uint32_t aSlotBytes = mStrip * upMaxPassK;
        const uint32_t bHeadBytes = np * 512U;
        const bool hasPreHead = (K_PASSES == 2U) && (pass1K > 1024U) &&
            (bBytes + 2U * aSlotBytes + bHeadBytes <= 512U * 1024U);
        const uint32_t numStrips = Div(m, mStrip);
        const uint32_t stripRot = (useAtomic && numStrips > 1U) ? ((core >> 2) % numStrips) : 0U;
        const bool fixPadN = (outStride > np) &&
            ((K_PASSES == 1U ? 2U : numStrips) * mStrip * outStride * sizeof(int32_t) <= 128U * 1024U);
        const uint32_t cStripElems = mStrip * (fixPadN ? outStride : np);

        LocalTensor<int8_t> b1(TPosition::B1, 0U, bBytes);
        LocalTensor<int8_t> a1(TPosition::A1, bBytes, 2U * aSlotBytes);
        LocalTensor<int8_t> bHead(TPosition::B1, bBytes + 2U * aSlotBytes,
            (K_PASSES == 2U && hasPreHead) ? bHeadBytes : 32U);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * mStrip * k0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * np * k0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, (K_PASSES == 1U ? 2U : numStrips) * cStripElems);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if constexpr (K_PASSES == 1U) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        }

        bool waitedZero = !useAtomic;
        uint32_t opIdx = 0U, prevMExt = 0U, prevUpPassK = 0U;
        uint32_t pass1StartSlot = 0U;

        for (uint32_t pass = 0U; pass < K_PASSES; ++pass) {
            const uint32_t kBase = (K_PASSES == 1U || pass == 0U) ? 0U : pass0K;
            const uint32_t pLen = (K_PASSES == 1U || pass == 0U) ? pass0K : pass1K;
            const uint32_t upPLen = Up32(pLen);
            const bool isLastPass = (K_PASSES == 1U) || (pass + 1U == K_PASSES);
            const bool usePre = (K_PASSES == 2U) && (pass == 1U && hasPreHead);
            const uint32_t startSlot = usePre ? pass1StartSlot : 0U;

            bool splitB = false, splitB3 = false, splitB4 = false;
            uint32_t headB = pLen, midEndB = pLen, tailStartB = pLen;
            bool waitedB1 = true, waitedB2 = true, waitedB3 = true;
            const uint32_t upTailB = usePre ? (upPLen - 512U) : upPLen;

            if (usePre) {
                CopyNd2NzSmart(b1, b[static_cast<uint64_t>(kBase + 512U) * n],
                    pLen - 512U, n, n, upTailB);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                headB = 512U;
                waitedB1 = false;
            } else {
                splitB = (pLen > 1024U) && ((upPLen & 31U) == 0U);
                if constexpr (K_PASSES == 1U) {
                    splitB3 = splitB && (pLen > 2048U);
                    splitB4 = splitB3 && (pLen > 2560U);
                }
                headB = splitB ? 512U : pLen;
                midEndB = splitB3 ? 1536U : pLen;
                tailStartB = splitB4 ? 2560U : pLen;
                CopyNd2NzSmart(b1, b[static_cast<uint64_t>(kBase) * n], headB, n, n, upPLen);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                const uint32_t row0 = stripRot * mStrip;
                const uint32_t curM0 = Min(mStrip, m - row0);
                const uint32_t curMExt0 = Up16(curM0);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                CopyNd2NzSmart(a1, a[static_cast<uint64_t>(row0) * aStride + kBase],
                    curM0, pLen, aStride, curMExt0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                if (splitB) {
                    CopyNd2NzSmart(b1[headB * 32U], b[static_cast<uint64_t>(kBase + headB) * n],
                        midEndB - headB, n, n, upPLen);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    waitedB1 = false;
                }
                if constexpr (K_PASSES == 1U) {
                    if (splitB3) {
                        CopyNd2NzSmart(b1[midEndB * 32U], b[static_cast<uint64_t>(kBase + midEndB) * n],
                            tailStartB - midEndB, n, n, upPLen);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                        waitedB2 = false;
                    }
                    if (splitB4) {
                        CopyNd2NzSmart(b1[tailStartB * 32U], b[static_cast<uint64_t>(kBase + tailStartB) * n],
                            pLen - tailStartB, n, n, upPLen);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                        waitedB3 = false;
                    }
                }
            }

            for (uint32_t ms = 0U; ms < numStrips; ++ms) {
                const uint32_t slot = (startSlot + ms) & 1U;
                const uint32_t stripIdx = (ms + stripRot) % numStrips;
                const uint32_t rowStart = stripIdx * mStrip;
                const uint32_t curM = Min(mStrip, m - rowStart);
                const uint32_t curMExt = Up16(curM);
                if (ms + 1U < numStrips) {
                    const uint32_t next = slot ^ 1U;
                    const uint32_t nextStrip = (ms + 1U + stripRot) % numStrips;
                    const uint32_t nextRow = nextStrip * mStrip;
                    const uint32_t nextM = Min(mStrip, m - nextRow);
                    const uint32_t nextMExt = Up16(nextM);
                    if (next == 0U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        CopyNd2NzSmart(a1, a[static_cast<uint64_t>(nextRow) * aStride + kBase],
                            nextM, pLen, aStride, nextMExt);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    } else {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                        CopyNd2NzSmart(a1[aSlotBytes], a[static_cast<uint64_t>(nextRow) * aStride + kBase],
                            nextM, pLen, aStride, nextMExt);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    }
                } else if constexpr (K_PASSES == 2U) {
                    if (!isLastPass && hasPreHead) {
                        const uint32_t next = slot ^ 1U;
                        pass1StartSlot = next;
                        const uint32_t row0 = stripRot * mStrip;
                        const uint32_t curM0 = Min(mStrip, m - row0);
                        const uint32_t curMExt0 = Up16(curM0);
                        CopyNd2NzSmart(bHead, b[static_cast<uint64_t>(pass0K) * n], 512U, n, n, 512U);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                        if (next == 0U) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                            CopyNd2NzSmart(a1, a[static_cast<uint64_t>(row0) * aStride + pass0K], curM0, pass1K, aStride, curMExt0);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        } else {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                            CopyNd2NzSmart(a1[aSlotBytes], a[static_cast<uint64_t>(row0) * aStride + pass0K], curM0, pass1K, aStride, curMExt0);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        }
                    }
                }
                if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
                auto a1Buf = a1[slot * aSlotBytes];
                const uint32_t cSlot = (K_PASSES == 1U) ? (ms & 1U) : ms;
                auto cStrip = c[cSlot * cStripElems];
                if constexpr (K_PASSES == 1U) {
                    if (cSlot == 0U) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); }
                    else { WaitFlag<HardEvent::FIX_M>(EVENT_ID1); }
                }
                for (uint32_t inner = 0U; inner < upPLen; inner += k0, ++opIdx) {
                    const uint32_t ck = Min(k0, upPLen - inner);
                    const uint32_t op = opIdx & 1U;
                    if (ms == 0U && inner == 0U) {
                        if (usePre) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6); }
                        else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                    }
                    if (!waitedB1 && inner + ck > headB) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        waitedB1 = true;
                    }
                    if constexpr (K_PASSES == 1U) {
                        if (!waitedB2 && inner + ck > midEndB) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                            waitedB2 = true;
                        }
                        if (!waitedB3 && inner + ck > tailStartB) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                            waitedB3 = true;
                        }
                    }
                    if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                    auto al = a2[op * mStrip * k0];
                    auto bl = b2[op * np * k0];
                    if (curMExt <= 32U) {
                        const uint32_t mBlks = curMExt >> 4;
                        LoadData2DParams ap{};
                        ap.repeatTimes = static_cast<uint8_t>(ck >> 5);
                        ap.srcStride = static_cast<uint16_t>(mBlks);
                        for (uint32_t mb = 0U; mb < mBlks; ++mb) {
                            LoadData(al[mb * ck * 16U], a1Buf[inner * curMExt + mb * 512U], ap);
                        }
                    } else {
                        const bool resetFm = (inner == 0U) && (curMExt != prevMExt || upPLen != prevUpPassK);
                        LoadASlice(al, a1Buf, 0U, curMExt, curMExt, upPLen, inner, ck, resetFm);
                    }
                    if (usePre && inner < 512U) {
                        LoadBSlice(bl, bHead, 0U, np, 512U, inner, ck);
                    } else if (usePre) {
                        LoadBSlice(bl, b1, 0U, np, upTailB, inner - 512U, ck);
                    } else {
                        LoadBSlice(bl, b1, 0U, np, upPLen, inner, ck);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp{};
                    mp.m = curMExt; mp.n = np; mp.k = ck;
                    mp.cmatrixInitVal = (pass == 0U && inner == 0U);
                    mp.unitFlag = 0U;
                    Mmad(cStrip, al, bl, mp);
                    if (curMExt * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                }
                prevMExt = curMExt;
                prevUpPassK = upPLen;
                if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
                else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }

                if (isLastPass) {
                    if constexpr (K_PASSES == 1U) {
                        if (cSlot == 0U) {
                            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                        } else {
                            SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                            WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                        }
                    } else {
                        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                    }
                    if (!waitedZero) { WaitEvent(5U); waitedZero = true; }
                    EmitFixTile(pg[static_cast<uint64_t>(rowStart) * outStride], cStrip,
                        curM, curMExt, fixPadN ? outStride : ((n <= 16U) ? 16U : np), outStride, useAtomic, 0U);
                    if constexpr (K_PASSES == 1U) {
                        if (cSlot == 0U) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
                        else { SetFlag<HardEvent::FIX_M>(EVENT_ID1); }
                    }
                }
            }
            if (!waitedB1) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
            if constexpr (K_PASSES == 1U) {
                if (!waitedB2) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6); }
                if (!waitedB3) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7); }
            }
            if constexpr (K_PASSES == 2U) {
                if (!isLastPass) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
            }
        }

        if constexpr (K_PASSES == 1U) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

    __aicore__ inline void ComputeStream(GlobalTensor<int8_t> a, GlobalTensor<int8_t> b,
        GlobalTensor<int32_t> pg, uint32_t m, uint32_t n, uint32_t outStride, uint32_t count,
        uint32_t aStride, bool useAtomic, bool useFirstPartial, bool isFirstPartial)
    {
        SetMMLayoutTransform(false);
        if (useFirstPartial && !isFirstPartial) {
            CrossCoreSetFlag<0, PIPE_FIX>(1U);
        }
        const uint32_t mExt = Up16(m);
        const uint32_t np = Up32(n);
        const bool nSplit = (np > 128U);
        const uint32_t n0 = nSplit ? 128U : np;
        const uint32_t n1 = nSplit ? (np - 128U) : 0U;
        const bool canK256 = (2U * mExt * 256U <= 64U * 1024U && 2U * n0 * 256U <= 64U * 1024U);
        const uint32_t slabK = (2U * (mExt + np) * 1024U <= 512U * 1024U) ? 1024U :
            ((!canK256 && 2U * (mExt + np) * 640U <= 512U * 1024U) ? 640U :
            ((2U * (mExt + np) * 512U <= 512U * 1024U) ? 512U : 256U));
        const uint32_t k0 = (canK256 && slabK >= 256U) ? 256U : 128U;
        const uint32_t aL1Slot = mExt * slabK;
        const uint32_t bL1Slot = np * slabK;

        LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * aL1Slot);
        LocalTensor<int8_t> b1(TPosition::B1, 2U * aL1Slot, 2U * bL1Slot);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * mExt * k0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * n0 * k0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, mExt * np);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        const bool alignedA512 = ((aStride & 511U) == 0U) &&
            ((reinterpret_cast<uint64_t>(a.GetPhyAddr()) & 511ULL) == 0ULL);
        const bool oddHalfA = ((aStride & 511U) == 0U) &&
            ((reinterpret_cast<uint64_t>(a.GetPhyAddr()) & 511ULL) == 256ULL);
        const uint32_t rem1024 = count & 1023U;
        const uint32_t rem640 = (slabK == 640U) ? (count % 640U) : 0U;
        const uint32_t firstK =
            (slabK == 1024U && rem1024 == 256U && count >= 1280U) ? 256U :
            ((slabK == 1024U && count >= 1536U) ? 512U :
            ((slabK == 640U && count > 640U && rem640 >= 128U && (rem640 & 127U) == 0U) ? rem640 :
            ((oddHalfA && count > 256U) ? 256U :
            ((slabK == 512U && count >= 768U) ? 256U : Min(256U, count)))));
        CopyNd2NzSmart(a1, a, m, firstK, aStride, mExt);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        CopyNd2NzSmart(b1, b, firstK, n, n, Up32(firstK));
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        uint32_t opIdx = 0U, prevUpCurK = 0U;
        for (uint32_t slab = 0U, kOff = 0U; kOff < count; ++slab) {
            const uint32_t slot = slab & 1U;
            const uint32_t curK = (slab == 0U) ? firstK : Min(slabK, count - kOff);
            const uint32_t upCurK = Up32(curK);
            const uint32_t nextOff = kOff + curK;
            if (nextOff < count) {
                const uint32_t next = slot ^ 1U;
                const uint32_t nextK = Min(slabK, count - nextOff);
                if (next == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    CopyNd2NzSmart(a1, a[nextOff], m, nextK, aStride, mExt);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    CopyNd2NzSmart(b1, b[static_cast<uint64_t>(nextOff) * n], nextK, n, n, Up32(nextK));
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    CopyNd2NzSmart(a1[aL1Slot], a[nextOff], m, nextK, aStride, mExt);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    CopyNd2NzSmart(b1[bL1Slot], b[static_cast<uint64_t>(nextOff) * n], nextK, n, n, Up32(nextK));
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
            }
            auto a1Slot = a1[slot * aL1Slot];
            auto b1Slot = b1[slot * bL1Slot];
            if (!nSplit) {
                for (uint32_t inner = 0U; inner < upCurK; inner += k0, ++opIdx) {
                    const uint32_t ck = Min(k0, upCurK - inner);
                    const uint32_t op = opIdx & 1U;
                    const bool first = (slab == 0U && inner == 0U);
                    if (inner == 0U) {
                        if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                        else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
                    }
                    if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                    auto al = a2[op * mExt * k0];
                    auto bl = b2[op * np * k0];
                    LoadASlice(al, a1Slot, 0U, mExt, mExt, upCurK, inner, ck,
                        first || (inner == 0U && upCurK != prevUpCurK));
                    if (inner == 0U) {
                        if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                        else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
                    }
                    LoadBSlice(bl, b1Slot, 0U, np, upCurK, inner, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp{};
                    mp.m = mExt; mp.n = np; mp.k = ck; mp.cmatrixInitVal = first; mp.unitFlag = 0U;
                    Mmad(c, al, bl, mp);
                    if (mExt * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                }
            } else {
                for (uint32_t inner = 0U; inner < upCurK; inner += k0, ++opIdx) {
                    const uint32_t ck = Min(k0, upCurK - inner);
                    const uint32_t op = opIdx & 1U;
                    const bool first = (slab == 0U && inner == 0U);
                    if (inner == 0U) {
                        if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                        else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
                    }
                    if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); }
                    else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID7); }
                    auto al = a2[op * mExt * k0];
                    LoadASlice(al, a1Slot, 0U, mExt, mExt, upCurK, inner, ck,
                        first || (inner == 0U && upCurK != prevUpCurK));
                    if (inner == 0U) {
                        if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                        else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
                    }
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    LoadBSlice(b2, b1Slot, 0U, n0, upCurK, inner, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp0{};
                    mp0.m = mExt; mp0.n = n0; mp0.k = ck; mp0.cmatrixInitVal = first; mp0.unitFlag = 0U;
                    Mmad(c, al, b2, mp0);
                    if (mExt * n0 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);

                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    LoadBSlice(b2[n0 * k0], b1Slot, n0, n1, upCurK, inner, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    MmadParams mp1{};
                    mp1.m = mExt; mp1.n = n1; mp1.k = ck; mp1.cmatrixInitVal = first; mp1.unitFlag = 0U;
                    Mmad(c[n0 * mExt], al, b2[n0 * k0], mp1);
                    if (mExt * n1 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID6); }
                    else { SetFlag<HardEvent::M_MTE1>(EVENT_ID7); }
                }
            }
            prevUpCurK = upCurK;
            kOff = nextOff;
            if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
            else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
        EmitFixAndSync(pg, c, m, mExt, (n <= 16U) ? 16U : np, outStride,
            useAtomic, useFirstPartial, isFirstPartial);
    }

    __aicore__ inline void RunPostAiv(GlobalTensor<int32_t> pg, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, uint32_t m, uint32_t n, uint32_t outStride, uint32_t sl,
        uint32_t cores, uint32_t numPlanes, bool useAtomic, bool useFirstPartial)
    {
        constexpr uint32_t SCRATCH = 160U * 1024U;
        const uint64_t planeElems = static_cast<uint64_t>(m) * outStride;
        const uint32_t workers = cores * static_cast<uint32_t>(GetTaskRation());
        const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
        if (useAtomic && !useFirstPartial) {
            QbmZeroPlaneAiv(pg, static_cast<uint32_t>(planeElems * numPlanes), worker, workers, 5U);
        }

        const uint32_t rowUnit = (n % 16U == 0U) ? 1U : ((n % 8U == 0U) ? 2U : 4U);
        const uint32_t totalUnits = m / rowUnit;
        const uint32_t baseU = totalUnits / workers;
        const uint32_t remU = totalUnits % workers;
        const uint32_t myRows = (baseU + (worker < remU ? 1U : 0U)) * rowUnit;
        const uint32_t capByPlanes = SCRATCH / sizeof(int32_t) / numPlanes / outStride;
        const uint32_t capByHalf = (SCRATCH / 2U) / sizeof(int32_t) / outStride;
        const uint32_t maxRows = (Min(16U, Min(capByPlanes, capByHalf)) / rowUnit) * rowUnit;
        if (myRows == 0U || maxRows == 0U) { WaitEvent(4U); return; }
        const uint32_t rowStart = (worker * baseU + (worker < remU ? worker : remU)) * rowUnit;

        GlobalTensor<float> sg, tg;
        GlobalTensor<bfloat16_t> og;
        sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), sl);
        tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
        og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
        LocalTensor<int32_t> storage(TPosition::VECCALC, 0U, SCRATCH / sizeof(int32_t));
        LocalTensor<float> scales(TPosition::VECCALC, SCRATCH, outStride + 32U);
        LocalTensor<float> preBroad(TPosition::VECCALC, SCRATCH + 2048U, 128U);

        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        if (sl == 1U) {
            DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
            DataCopyPad(scales, sg, sp, pad);
        } else if (n % 8U == 0U) {
            DataCopy(scales, sg, n);
        } else {
            DataCopyExtParams sp{1U, static_cast<uint32_t>(n * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(scales, sg, sp, pad);
        }
        const uint32_t preRows = Min(maxRows, myRows);
        DataCopyExtParams tp0{1U, static_cast<uint32_t>(preRows * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(scales[outStride], tg[rowStart], tp0, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        const float chScalar = (sl == 1U) ? scales.GetValue(0U) : 0.0f;
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Brcb(preBroad, scales[outStride], static_cast<uint8_t>(Div(preRows, 8U)), {1, 8});
        PipeBarrier<PIPE_V>();

        WaitEvent(4U);
        const uint32_t valueOffset = SCRATCH / 2U / sizeof(int32_t);
        const uint8_t rb = static_cast<uint8_t>(outStride / 8U);
        for (uint32_t off = 0U; off < myRows; off += maxRows) {
            const uint32_t row = rowStart + off;
            const uint32_t rows = Min(maxRows, myRows - off);
            const uint32_t elems = rows * outStride;
            if (numPlanes == 1U) {
                DataCopy(storage, pg[static_cast<uint64_t>(row) * outStride], elems);
            } else {
                DataCopyParams cp{static_cast<uint16_t>(numPlanes), static_cast<uint16_t>(elems / 8U),
                    static_cast<uint16_t>((planeElems - elems) / 8U), 0U};
                DataCopy(storage, pg[static_cast<uint64_t>(row) * outStride], cp);
            }
            if (off != 0U) {
                DataCopyExtParams tp{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
                DataCopyPad(scales[outStride], tg[row], tp, pad);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            for (uint32_t cnt = numPlanes; cnt > 1U;) {
                const uint32_t upper = (cnt + 1U) / 2U;
                Add(storage, storage, storage[upper * elems], (cnt - upper) * elems);
                PipeBarrier<PIPE_V>();
                cnt = upper;
            }
            auto values = storage[valueOffset].template ReinterpretCast<float>();
            Cast(values, storage, RoundMode::CAST_RINT, elems);
            PipeBarrier<PIPE_V>();
            if (sl == 1U) {
                Muls(values, values, chScalar, elems);
            } else {
                BinaryRepeatParams p{1, 1, 1, rb, rb, 0};
                for (uint32_t col = 0U; col < n; col += 64U) {
                    Mul(values[col], values[col], scales[col], Min(64U, n - col),
                        static_cast<uint8_t>(rows), p);
                }
            }
            PipeBarrier<PIPE_V>();
            if (off != 0U) {
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                Brcb(preBroad, scales[outStride], static_cast<uint8_t>(Div(rows, 8U)), {1, 8});
                PipeBarrier<PIPE_V>();
            }
            BinaryRepeatParams p{1, 1, 0, rb, rb, 1};
            for (uint32_t col = 0U; col < n; col += 64U) {
                Mul(values[col], values[col], preBroad, Min(64U, n - col),
                    static_cast<uint8_t>(rows), p);
            }
            PipeBarrier<PIPE_V>();
            auto result = storage.template ReinterpretCast<bfloat16_t>();
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Cast(result, values, RoundMode::CAST_RINT, elems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (outStride == n) {
                DataCopy(og[static_cast<uint64_t>(row) * n], result, elems);
            } else {
                DataCopyExtParams op{static_cast<uint16_t>(rows),
                    static_cast<uint32_t>(n * sizeof(bfloat16_t)),
                    static_cast<uint32_t>((outStride - Up16(n)) / 16U), 0U, 0U};
                DataCopyPad(og[static_cast<uint64_t>(row) * n], result, op);
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

public:
    template<bool N_SPLIT>
    __aicore__ inline void RunResA(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, sl = fh.scaleLen;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t ff = fh.fastFlags;
        const uint32_t numPlanes = ff & 0xFFU;
        const uint32_t outStride = ((ff >> 16) & 0xFFU) << 4;
        const bool useAtomic = ((ff >> 24) & 1U) != 0U;
        const bool useFirstPartial = ((ff >> 25) & 1U) != 0U;
        const bool hasMTiles2 = ((ff >> 26) & 1U) != 0U;
        const uint64_t planeElems = static_cast<uint64_t>(m) * outStride;

        GlobalTensor<int32_t> pg;
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), planeElems * numPlanes + 8U);

        if ASCEND_IS_AIC {
            const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
            const uint32_t tileM = hasMTiles2 ? fh.singleCoreM : m;
            const uint32_t mi = hasMTiles2 ? (core & 1U) : 0U;
            const uint32_t ki = hasMTiles2 ? (core >> 1) : core;
            const uint32_t mo = mi * tileM;
            uint32_t ko = 0U, count = 0U;
            QbmBalancedAscendingKRange(fh, ki, k, fh.singleCoreK, ko, count,
                useFirstPartial ? numPlanes : 4U, useFirstPartial);
            GlobalTensor<int8_t> ag, bg;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
            if (((k & 255U) == 0U && (ko & 255U) == 0U && (count & 255U) == 0U && count >= 2048U) ||
                ((k & 511U) == 0U && (ko & 511U) == 0U && (count & 511U) == 0U)) {
                ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (!hasMTiles2 &&
                ((static_cast<uint64_t>(ko) * n) & 511ULL) == 0ULL &&
                ((static_cast<uint64_t>(count) * n) & 511ULL) == 0ULL) {
                bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const bool isFirstPartial = useFirstPartial && (ki < numPlanes);
            const uint32_t outPlane = useAtomic ? (ki & (numPlanes - 1U)) : ki;
            auto myOut = pg[static_cast<uint64_t>(outPlane) * planeElems + static_cast<uint64_t>(mo) * outStride];
            ComputeResidentA<N_SPLIT>(ag[static_cast<uint64_t>(mo) * k + ko],
                bg[static_cast<uint64_t>(ko) * n], myOut, tileM, n, outStride, count, k,
                useAtomic, useFirstPartial, isFirstPartial);
        }
        if ASCEND_IS_AIV {
            RunPostAiv(pg, scale, tokens, output, m, n, outStride, sl, cores, numPlanes, useAtomic, useFirstPartial);
        }
    }

    template<uint32_t K_PASSES>
    __aicore__ inline void RunMStrip(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, sl = fh.scaleLen;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t ff = fh.fastFlags;
        const uint32_t numPlanes = ff & 0xFFU;
        const uint32_t mStripSize = (ff >> 8) & 0xFFU;
        const uint32_t outStride = ((ff >> 16) & 0xFFU) << 4;
        const bool useAtomic = ((ff >> 24) & 1U) != 0U;
        const uint64_t planeElems = static_cast<uint64_t>(m) * outStride;

        GlobalTensor<int32_t> pg;
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), planeElems * numPlanes + 8U);

        if ASCEND_IS_AIC {
            const uint32_t ki = static_cast<uint32_t>(GetBlockIdx());
            uint32_t ko = 0U, count = 0U;
            QbmBalancedAscendingKRange(fh, ki, k, fh.singleCoreK, ko, count, 4U, false);
            GlobalTensor<int8_t> ag, bg;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
            if ((k & 511U) == 0U && (ko & 511U) == 0U && (count & 511U) == 0U) {
                ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (((static_cast<uint64_t>(ko) * n) & 511ULL) == 0ULL &&
                ((static_cast<uint64_t>(count) * n) & 511ULL) == 0ULL) {
                bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const uint32_t outPlane = useAtomic ? (ki & (numPlanes - 1U)) : ki;
            ComputeBResidentMStrip<K_PASSES>(ag[ko], bg[static_cast<uint64_t>(ko) * n],
                pg[static_cast<uint64_t>(outPlane) * planeElems], m, n, outStride, count, k,
                useAtomic, mStripSize, ki);
        }
        if ASCEND_IS_AIV {
            RunPostAiv(pg, scale, tokens, output, m, n, outStride, sl, cores, numPlanes, useAtomic, false);
        }
    }

    __aicore__ inline void RunFallback(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, sl = fh.scaleLen;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t ff = fh.fastFlags;
        const uint32_t numPlanes = ff & 0xFFU;
        const uint32_t outStride = ((ff >> 16) & 0xFFU) << 4;
        const bool useAtomic = ((ff >> 24) & 1U) != 0U;
        const bool useResB = ((ff >> 27) & 1U) != 0U;
        const uint64_t planeElems = static_cast<uint64_t>(m) * outStride;

        GlobalTensor<int32_t> pg;
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), planeElems * numPlanes + 8U);

        if ASCEND_IS_AIC {
            const uint32_t ki = static_cast<uint32_t>(GetBlockIdx());
            uint32_t ko = 0U, count = 0U;
            QbmBalancedAscendingKRange(fh, ki, k, fh.singleCoreK, ko, count, 4U, false);
            GlobalTensor<int8_t> ag, bg;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
            if ((k & 511U) == 0U && (ko & 511U) == 0U && (count & 511U) == 0U) {
                ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (((static_cast<uint64_t>(ko) * n) & 511ULL) == 0ULL &&
                ((static_cast<uint64_t>(count) * n) & 511ULL) == 0ULL) {
                bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const uint32_t outPlane = useAtomic ? (ki & (numPlanes - 1U)) : ki;
            auto myOut = pg[static_cast<uint64_t>(outPlane) * planeElems];
            if (useResB) {
                ComputeResidentB(ag[ko], bg[static_cast<uint64_t>(ko) * n], myOut, m, n, outStride,
                    count, k, useAtomic, false, false);
            } else {
                ComputeStream(ag[ko], bg[static_cast<uint64_t>(ko) * n], myOut, m, n, outStride,
                    count, k, useAtomic, false, false);
            }
        }
        if ASCEND_IS_AIV {
            RunPostAiv(pg, scale, tokens, output, m, n, outStride, sl, cores, numPlanes, useAtomic, false);
        }
    }
};

class QbmBResidentTwoPass {
    static constexpr uint32_t M0 = 128U, SLAB = 256U, K0 = 256U;
    static constexpr uint32_t A1_SLOT = M0 * SLAB;
    static constexpr uint32_t A1_TOTAL = 2U * A1_SLOT;
    static constexpr uint32_t HYB_SLAB = 512U;
    static constexpr uint32_t HYB_A1_SLOT = M0 * HYB_SLAB;

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

    __aicore__ inline void CopyB32(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
        uint32_t rows, uint32_t cols, uint32_t stride)
    {
        Nd2NzParams p{};
        p.ndNum = 1U; p.nValue = rows; p.dValue = cols >> 2;
        p.srcDValue = stride >> 2; p.dstNzC0Stride = rows; p.dstNzNStride = 1U;
        GlobalTensor<float> car;
        car.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
        DataCopy(dst.template ReinterpretCast<float>(), car, p);
    }

    __aicore__ inline void LoadBSlice(LocalTensor<int8_t> b0, LocalTensor<int8_t> b1Slab,
        uint32_t startCol, uint32_t width, uint32_t curSlabK, uint32_t inner, uint32_t ck)
    {
        LoadData2dTransposeParams bp{};
        bp.dstFracGap = 0U;
        if (width < ck) {
            bp.repeatTimes = ck / 32U; bp.srcStride = 1U; bp.dstGap = width / 16U - 1U;
            for (uint32_t col = 0U; col < width; col += 32U) {
                LoadDataWithTranspose(b0[col * 32U],
                    b1Slab[(startCol + col) * curSlabK + inner * 32U], bp);
            }
        } else {
            bp.repeatTimes = width / 32U; bp.srcStride = curSlabK / 32U; bp.dstGap = 1U;
            for (uint32_t group = 0U; group < ck / 32U; ++group) {
                LoadDataWithTranspose(b0[group * width * 32U],
                    b1Slab[startCol * curSlabK + (inner + group * 32U) * 32U], bp);
            }
        }
    }

    template<bool FILL_B>
    __aicore__ inline void RunPass(GlobalTensor<int8_t> aGm, GlobalTensor<int8_t> bGm,
        GlobalTensor<int8_t> aGmNext, uint32_t nextPassM,
        LocalTensor<int8_t> a1, LocalTensor<int8_t> b1, LocalTensor<int8_t> a2,
        LocalTensor<int8_t> b2, LocalTensor<int32_t> c, GlobalTensor<int32_t> outGm,
        uint32_t tileM, uint32_t n, uint32_t n0, uint32_t n1, uint32_t count, uint32_t k,
        bool useAtomic, uint32_t startSlot, uint32_t& nextStartSlot)
    {
        uint32_t prevCurK = 0U;
        for (uint32_t ki = 0U, slab = 0U; ki < count; ki += SLAB, ++slab) {
            const uint32_t slot = (startSlot + slab) & 1U;
            const uint32_t curSlabK = Min(SLAB, count - ki);
            const bool isLastSlab = (ki + SLAB >= count);
            if (!isLastSlab) {
                const uint32_t next = slot ^ 1U;
                const event_t nextEv = static_cast<event_t>(2U + next);
                const uint32_t nextK = Min(SLAB, count - (ki + SLAB));
                WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
                CopyB32(a1[next * A1_SLOT], aGm[ki + SLAB], tileM, nextK, k);
                if constexpr (FILL_B) {
                    CopyB32(b1[(ki + SLAB) * n],
                        bGm[static_cast<uint64_t>(ki + SLAB) * n], nextK, n, n);
                }
                SetFlag<HardEvent::MTE2_MTE1>(nextEv);
            } else if constexpr (FILL_B) {
                const uint32_t next = slot ^ 1U;
                const event_t nextEv = static_cast<event_t>(2U + next);
                WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
                CopyB32(a1[next * A1_SLOT], aGmNext, nextPassM, Min(SLAB, count), k);
                SetFlag<HardEvent::MTE2_MTE1>(nextEv);
                nextStartSlot = next;
            }

            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + slot));
            const event_t aReady = static_cast<event_t>(6U + slot);
            WaitFlag<HardEvent::M_MTE1>(aReady);
            auto al = a2[slot * M0 * K0];
            LoadData3DParamsV2<int8_t> ap{};
            ap.l1H = 1U; ap.l1W = tileM; ap.channelSize = curSlabK;
            ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
            ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
            ap.mStartPt = 0U; ap.kStartPt = 0U; ap.mExtension = tileM; ap.kExtension = curSlabK;
            if (ki == 0U || curSlabK != prevCurK) {
                LoadData<int8_t, QBM_LEAN_SET_FMATRIX>(al, a1[slot * A1_SLOT], ap);
            } else {
                LoadData<int8_t, QBM_LEAN_KEEP_LOAD3D>(al, a1[slot * A1_SLOT], ap);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + slot));

            auto b1Slab = b1[ki * n];
            const bool first0 = (ki == 0U);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            LoadBSlice(b2, b1Slab, 0U, n0, curSlabK, 0U, curSlabK);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if constexpr (!FILL_B) {
                if (first0) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); }
            }
            MmadParams mp0{};
            mp0.m = tileM; mp0.n = n0; mp0.k = curSlabK; mp0.cmatrixInitVal = first0; mp0.unitFlag = 0U;
            Mmad(c, al, b2, mp0);
            if (tileM * n0 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);

            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            LoadBSlice(b2[n0 * K0], b1Slab, n0, n1, curSlabK, 0U, curSlabK);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp1{};
            mp1.m = tileM; mp1.n = n1; mp1.k = curSlabK; mp1.cmatrixInitVal = first0; mp1.unitFlag = 0U;
            Mmad(c[n0 * tileM], al, b2[n0 * K0], mp1);
            if (tileM * n1 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            SetFlag<HardEvent::M_MTE1>(aReady);
            prevCurK = curSlabK;
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        if constexpr (FILL_B) {
            if (useAtomic) { WaitEvent(5U); }
        }
        FixpipeParamsV220 fp{};
        fp.nSize = n; fp.mSize = tileM; fp.srcStride = tileM; fp.dstStride = n;
        fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        if (useAtomic) { SetAtomicAdd<int32_t>(); }
        Fixpipe(outGm, c, fp);
        if (useAtomic) { SetAtomicNone(); }
        if constexpr (FILL_B) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
    }

    __aicore__ inline void ReduceRows(GlobalTensor<int32_t> pg, GlobalTensor<float> tg,
        GlobalTensor<bfloat16_t> og, LocalTensor<int32_t> storage, LocalTensor<float> scales,
        LocalTensor<float> preBroad, uint64_t planeElems, uint32_t valueOffset,
        uint32_t n, uint32_t sl, uint32_t numPlanes, uint32_t maxRows, float chScalar,
        uint32_t rStart, uint32_t rTotal, bool preLoaded)
    {
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        const uint8_t rb = static_cast<uint8_t>(n / 8U);
        for (uint32_t off = 0U; off < rTotal; off += maxRows) {
            const uint32_t row = rStart + off;
            const uint32_t rows = Min(maxRows, rTotal - off);
            const uint32_t elems = rows * n;
            if (numPlanes == 1U) {
                DataCopy(storage, pg[static_cast<uint64_t>(row) * n], elems);
            } else {
                DataCopyParams cp{static_cast<uint16_t>(numPlanes), static_cast<uint16_t>(elems / 8U),
                    static_cast<uint16_t>((planeElems - elems) / 8U), 0U};
                DataCopy(storage, pg[static_cast<uint64_t>(row) * n], cp);
            }
            if (!preLoaded || off != 0U) {
                DataCopyExtParams tp{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
                DataCopyPad(scales[n], tg[row], tp, pad);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            for (uint32_t cnt = numPlanes; cnt > 1U;) {
                const uint32_t upper = (cnt + 1U) / 2U;
                Add(storage, storage, storage[upper * elems], (cnt - upper) * elems);
                PipeBarrier<PIPE_V>();
                cnt = upper;
            }
            auto values = storage[valueOffset].template ReinterpretCast<float>();
            Cast(values, storage, RoundMode::CAST_RINT, elems);
            PipeBarrier<PIPE_V>();
            if (sl == 1U) {
                Muls(values, values, chScalar, elems);
            } else {
                BinaryRepeatParams p{1, 1, 1, rb, rb, 0};
                for (uint32_t col = 0U; col < n; col += 64U) {
                    Mul(values[col], values[col], scales[col], Min(64U, n - col),
                        static_cast<uint8_t>(rows), p);
                }
            }
            PipeBarrier<PIPE_V>();
            if (!preLoaded || off != 0U) {
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                Brcb(preBroad, scales[n], static_cast<uint8_t>(Div(rows, 8U)), {1, 8});
                PipeBarrier<PIPE_V>();
            }
            BinaryRepeatParams p{1, 1, 0, rb, rb, 1};
            for (uint32_t col = 0U; col < n; col += 64U) {
                Mul(values[col], values[col], preBroad, Min(64U, n - col),
                    static_cast<uint8_t>(rows), p);
            }
            PipeBarrier<PIPE_V>();
            auto result = storage.template ReinterpretCast<bfloat16_t>();
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Cast(result, values, RoundMode::CAST_RINT, elems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(og[static_cast<uint64_t>(row) * n], result, elems);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, sl = fh.scaleLen;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t sk = fh.singleCoreK;
        const uint64_t planeElems = static_cast<uint64_t>(m) * n;
        constexpr uint32_t SCRATCH = 160U * 1024U;
        const bool useAtomic = true;
        const uint32_t numPlanes = (cores >= 4U) ? 2U : 1U;

        GlobalTensor<int8_t> ag, bg;
        GlobalTensor<int32_t> pg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
        bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
            planeElems * numPlanes + 8U);

        if ASCEND_IS_AIC {
            SetMMLayoutTransform(false);
            const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
            uint32_t ko = 0U, count = 0U;
            QbmBalancedAscendingKRange(fh, core, k, sk, ko, count);
            if ((k & 511U) == 0U && (ko & 511U) == 0U && (count & 511U) == 0U) {
                ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const uint32_t m1 = m - M0;
            const uint32_t n0 = ((n / 2U + 31U) / 32U) * 32U;
            const uint32_t n1 = n - n0;
            const uint32_t outPlane = useAtomic ? (core & (numPlanes - 1U)) : core;
            auto myOut = pg[static_cast<uint64_t>(outPlane) * planeElems];
            auto aPass1 = ag[ko];
            auto aPass2 = ag[static_cast<uint64_t>(M0) * k + ko];
            auto bCore = bg[static_cast<uint64_t>(ko) * n];
            {
                const uint32_t firstK = Min(SLAB, count);
                LocalTensor<int8_t> a1(TPosition::A1, 0U, A1_TOTAL);
                LocalTensor<int8_t> b1(TPosition::B1, A1_TOTAL, count * n);
                LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * M0 * K0);
                LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * n0 * K0);
                LocalTensor<int32_t> c(TPosition::CO1, 0U, M0 * n);

                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID7);

                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                CopyB32(a1, aPass1, M0, firstK, k);
                CopyB32(b1, bCore, firstK, n, n);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                uint32_t pass2StartSlot = 0U;
                RunPass<true>(aPass1, bCore, aPass2, m1,
                    a1, b1, a2, b2, c, myOut, M0, n, n0, n1, count, k, useAtomic, 0U, pass2StartSlot);

                uint32_t dummySlot = 0U;
                RunPass<false>(aPass2, bCore, aPass2, m1,
                    a1, b1, a2, b2, c, myOut[static_cast<uint64_t>(M0) * n], m1, n, n0, n1, count, k,
                    useAtomic, pass2StartSlot, dummySlot);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
            }
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<0, PIPE_FIX>(0U);
            CrossCoreWaitFlag(0U);
            NotifyEvent<PIPE_FIX>(4U);
        }

        if ASCEND_IS_AIV {
            const uint32_t workers = cores * static_cast<uint32_t>(GetTaskRation());
            const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
            if (useAtomic) {
                QbmZeroPlaneAiv(pg, static_cast<uint32_t>(planeElems * numPlanes), worker, workers, 5U);
            }

            const uint32_t baseRows = m / workers;
            const uint32_t remRows = m % workers;
            const uint32_t myRows = baseRows + (worker < remRows ? 1U : 0U);
            const uint32_t capByPlanes = SCRATCH / sizeof(int32_t) / numPlanes / n;
            const uint32_t capByHalf = (SCRATCH / 2U) / sizeof(int32_t) / n;
            const uint32_t maxRows = Min(16U, Min(capByPlanes, capByHalf));
            if (myRows == 0U || maxRows == 0U) { WaitEvent(4U); return; }
            const uint32_t rowStart = worker * baseRows + (worker < remRows ? worker : remRows);

            GlobalTensor<float> sg, tg;
            GlobalTensor<bfloat16_t> og;
            sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), sl);
            tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
            og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
            LocalTensor<int32_t> storage(TPosition::VECCALC, 0U, SCRATCH / sizeof(int32_t));
            LocalTensor<float> scales(TPosition::VECCALC, SCRATCH, n + 32U);
            LocalTensor<float> preBroad(TPosition::VECCALC, SCRATCH + 2048U, 128U);

            DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
            if (sl == 1U) {
                DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
                DataCopyPad(scales, sg, sp, pad);
            } else {
                DataCopy(scales, sg, n);
            }
            const uint32_t preRows = Min(maxRows, myRows);
            DataCopyExtParams tp0{1U, static_cast<uint32_t>(preRows * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(scales[n], tg[rowStart], tp0, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const float chScalar = (sl == 1U) ? scales.GetValue(0U) : 0.0f;
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Brcb(preBroad, scales[n], static_cast<uint8_t>(Div(preRows, 8U)), {1, 8});
            PipeBarrier<PIPE_V>();

            const uint32_t valueOffset = SCRATCH / 2U / sizeof(int32_t);
            WaitEvent(4U);
            ReduceRows(pg, tg, og, storage, scales, preBroad, planeElems, valueOffset,
                n, sl, numPlanes, maxRows, chScalar, rowStart, myRows, true);
        }
    }
};

}
#endif
