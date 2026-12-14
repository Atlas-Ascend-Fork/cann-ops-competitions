#ifndef QBM_HEAD_TAIL_PACK_H
#define QBM_HEAD_TAIL_PACK_H

#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"

namespace NsQuantBatchMatMulV3 {
using namespace AscendC;

constexpr IsResetLoad3dConfig QBM_HT_KEEP_LOAD3D = {false, false};
constexpr IsResetLoad3dConfig QBM_HT_SET_FMATRIX = {true, false};

__aicore__ inline uint32_t QbmHtMin(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t QbmHtDiv(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }
__aicore__ inline uint32_t QbmHtUp16(uint32_t a) { return (a + 15U) / 16U * 16U; }
__aicore__ inline uint32_t QbmHtUp32(uint32_t a) { return (a + 31U) / 32U * 32U; }

__aicore__ inline void QbmHtAscendingKRange(const QbmFastHeader& fh,
    uint32_t ki, uint32_t k, uint32_t sk, uint32_t& ko, uint32_t& count, uint32_t leadCap = 4U)
{
    const uint32_t grain = fh.rawSplitKGrain;
    if (grain == 0U || fh.rawSplitKBase == 0U) {
        ko = ki * sk;
        count = ko < k ? QbmHtMin(sk, k - ko) : 0U;
        return;
    }
    const uint32_t base = fh.rawSplitKBase;
    const uint32_t extra = fh.rawSplitKExtra;
    const uint32_t full = fh.rawSplitKFullWorkers;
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
        count = ko < k ? (k - ko) : 0U;
    }
}

__aicore__ inline void QbmHtCopyB32(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
    uint32_t rows, uint32_t cols, uint32_t stride, uint32_t dstC0Stride)
{
    Nd2NzParams p{};
    p.ndNum = 1U; p.nValue = static_cast<uint16_t>(rows);
    p.dValue = static_cast<uint16_t>(cols >> 2);
    p.srcDValue = static_cast<uint16_t>(stride >> 2);
    p.dstNzC0Stride = static_cast<uint16_t>(dstC0Stride);
    p.dstNzNStride = 1U;
    GlobalTensor<float> car;
    car.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
    DataCopy(dst.template ReinterpretCast<float>(), car, p);
}

__aicore__ inline void QbmHtCopyPackedA(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
    uint32_t rows, uint32_t cols, uint32_t sk, uint32_t aPitch)
{
    Nd2NzParams p{};
    p.ndNum = 1U; p.nValue = static_cast<uint16_t>(rows);
    p.dstNzC0Stride = static_cast<uint16_t>(aPitch); p.dstNzNStride = 1U;
    if ((sk % 256U == 0U) && ((sk / 256U) % 4U != 0U)) {
        p.dValue = static_cast<uint16_t>(cols >> 1);
        p.srcDValue = static_cast<uint16_t>(sk >> 1);
        GlobalTensor<half> car;
        car.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
        DataCopy(dst.template ReinterpretCast<half>(), car, p);
    } else {
        p.dValue = static_cast<uint16_t>(cols >> 2);
        p.srcDValue = static_cast<uint16_t>(sk >> 2);
        GlobalTensor<float> car;
        car.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
        DataCopy(dst.template ReinterpretCast<float>(), car, p);
    }
}

__aicore__ inline void QbmHtCopyPackedASmart(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
    uint32_t rows, uint32_t cols, uint32_t sk, uint32_t aPitch)
{
    if ((cols & 3U) == 0U && (sk & 3U) == 0U &&
        ((reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 3ULL) == 0ULL)) {
        QbmHtCopyPackedA(dst, src, rows, cols, sk, aPitch);
    } else {
        Nd2NzParams p{};
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(rows);
        p.dValue = static_cast<uint16_t>(cols);
        p.srcDValue = static_cast<uint16_t>(sk);
        p.dstNzC0Stride = static_cast<uint16_t>(aPitch);
        p.dstNzNStride = 1U;
        DataCopy(dst, src, p);
    }
}

__aicore__ inline void QbmHtCopyNd2NzSmart(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src,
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
        car.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
        DataCopy(dst.template ReinterpretCast<float>(), car, p);
    } else {
        p.dValue = static_cast<uint16_t>(cols);
        p.srcDValue = static_cast<uint16_t>(stride);
        DataCopy(dst, src, p);
    }
}

__aicore__ inline void QbmHtLoadBSlice(LocalTensor<int8_t> b0, LocalTensor<int8_t> b1Base,
    uint32_t startCol, uint32_t width, uint32_t bC0Stride, uint32_t inner, uint32_t ck)
{
    LoadData2dTransposeParams bp{};
    bp.dstFracGap = 0U;
    if (width < ck) {
        bp.repeatTimes = ck / 32U; bp.srcStride = 1U; bp.dstGap = width / 16U - 1U;
        for (uint32_t col = 0U; col < width; col += 32U) {
            LoadDataWithTranspose(b0[col * 32U],
                b1Base[(startCol + col) * bC0Stride + inner * 32U], bp);
        }
    } else {
        bp.repeatTimes = width / 32U; bp.srcStride = bC0Stride / 32U; bp.dstGap = 1U;
        for (uint32_t group = 0U; group < ck / 32U; ++group) {
            LoadDataWithTranspose(b0[group * width * 32U],
                b1Base[startCol * bC0Stride + (inner + group * 32U) * 32U], bp);
        }
    }
}

__aicore__ inline void QbmHtLoadASlice(LocalTensor<int8_t> a0, LocalTensor<int8_t> a1Base,
    uint32_t mExt, uint32_t aPitch, uint32_t curK, uint32_t inner, uint32_t ck, bool resetConfig)
{
    LoadData3DParamsV2<int8_t> ap{};
    ap.l1H = 1U; ap.l1W = aPitch; ap.channelSize = curK;
    ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
    ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
    ap.mStartPt = 0U; ap.kStartPt = inner;
    ap.mExtension = mExt; ap.kExtension = ck;
    if (resetConfig) {
        LoadData<int8_t, QBM_HT_SET_FMATRIX>(a0, a1Base, ap);
    } else {
        LoadData<int8_t, QBM_HT_KEEP_LOAD3D>(a0, a1Base, ap);
    }
}

__aicore__ inline void QbmHtEmitFix(GlobalTensor<int32_t> dst, LocalTensor<int32_t> c,
    uint32_t m, uint32_t mExt, uint32_t np, uint32_t outStride, bool atomic = false, uint8_t unitFlag = 0U)
{
    if (atomic) { SetAtomicAdd<int32_t>(); }
    FixpipeParamsV220 fp{};
    fp.nSize = np; fp.mSize = m; fp.srcStride = mExt;
    fp.dstStride = outStride; fp.ndNum = 1U;
    fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = unitFlag;
    Fixpipe(dst, c, fp);
    if (atomic) { SetAtomicNone(); }
}

__aicore__ inline void QbmHtZeroPlanesLocal(GlobalTensor<int32_t> pg, uint32_t totalElems,
    uint32_t worker, uint32_t workers)
{
    const uint32_t totalBlks = totalElems / 8U;
    const uint32_t baseBlks = totalBlks / workers;
    const uint32_t remBlks = totalBlks % workers;
    const uint32_t myBlks = baseBlks + (worker < remBlks ? 1U : 0U);
    if (myBlks > 0U) {
        const uint32_t startElem = (worker * baseBlks + (worker < remBlks ? worker : remBlks)) * 8U;
        const uint32_t myElems = myBlks * 8U;
        constexpr uint32_t MAX_Z = 8192U;
        const uint32_t initElems = QbmHtMin(myElems, MAX_Z);
        LocalTensor<int32_t> zbuf(TPosition::VECCALC, 0U, MAX_Z);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Duplicate<int32_t>(zbuf, 0, initElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        for (uint32_t off = 0U; off < myElems; off += MAX_Z) {
            const uint32_t cur = QbmHtMin(MAX_Z, myElems - off);
            DataCopy(pg[startElem + off], zbuf, cur);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    }
}

__aicore__ inline void QbmHtZeroPlanesAiv(GlobalTensor<int32_t> pg, uint32_t totalElems,
    uint32_t worker, uint32_t workers, uint16_t notifyEv)
{
    QbmHtZeroPlanesLocal(pg, totalElems, worker, workers);
    SyncAll();
    NotifyEvent<PIPE_MTE3>(notifyEv);
}

__aicore__ inline void QbmHtLoad1D(LocalTensor<int8_t> dstBank, GlobalTensor<int8_t> bg,
    uint32_t kStart, uint32_t rowIdx, uint32_t curR, uint32_t n)
{
    const uint32_t bytes = curR * n;
    const uint64_t off = static_cast<uint64_t>(kStart + rowIdx) * n;
    if ((bytes & 31U) == 0U && (off & 31ULL) == 0ULL) {
        DataCopy(dstBank, bg[off], bytes);
    } else {
        DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
        DataCopyPadExtParams<int8_t> pad{false, 0U, 0U, 0};
        DataCopyPad(dstBank, bg[off], cp, pad);
    }
}

__aicore__ inline void QbmHtPackBStageNz(GlobalTensor<int8_t> bg, GlobalTensor<int8_t> packedB,
    uint32_t kStart, uint32_t stageK, uint32_t n, uint32_t np, uint32_t worker, uint32_t workers,
    uint32_t forceRows = 0U, uint32_t stage0Rows = 0U, uint16_t stage0Ev = 0U,
    uint32_t stage1Rows = 0U, uint16_t stage1Ev = 0U)
{
    if (stageK == 0U) {
        if (stage0Ev != 0U) { NotifyEvent<PIPE_MTE3>(stage0Ev); }
        if (stage1Ev != 0U) { NotifyEvent<PIPE_MTE3>(stage1Ev); }
        return;
    }
    const uint32_t ROWS = (forceRows != 0U) ? forceRows : ((np < 256U) ? 256U : 128U);
    const uint32_t GROUP_ROWS = ROWS / 16U;
    const uint32_t tiles = QbmHtDiv(stageK, ROWS);
    const uint32_t s0EndTile = (stage0Ev != 0U && stage0Rows > 0U) ? QbmHtDiv(QbmHtMin(stage0Rows, stageK), ROWS) : 0U;
    const uint32_t s1EndTile = (stage1Ev != 0U && stage1Rows > 0U) ? QbmHtDiv(QbmHtMin(stage1Rows, stageK), ROWS) : 0U;
    bool notified0 = (stage0Ev == 0U);
    bool notified1 = (stage1Ev == 0U);
    const uint32_t localTiles = (worker < tiles) ? QbmHtDiv(tiles - worker, workers) : 0U;
    if (!notified0 && worker >= s0EndTile) {
        NotifyEvent<PIPE_MTE3>(stage0Ev);
        notified0 = true;
    }
    if (!notified1 && worker >= s1EndTile) {
        NotifyEvent<PIPE_MTE3>(stage1Ev);
        notified1 = true;
    }
    if (localTiles == 0U) { return; }
    const uint32_t width = n / 2U;
    const uint32_t transCols = width * GROUP_ROWS;
    const uint32_t colTiles = QbmHtDiv(width, 16U);
    LocalTensor<int8_t> storage(TPosition::VECCALC, 0U, 192U * 1024U);
    auto transposed = storage[128U * 1024U];
    const uint32_t rowBytes1 = transCols * 2U;
    {
        const uint32_t row0 = worker * ROWS;
        const uint32_t curR0 = QbmHtMin(ROWS, stageK - row0);
        QbmHtLoad1D(storage, bg, kStart, row0, curR0, n);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    const uint64_t bank0Addr = reinterpret_cast<uint64_t>(storage.GetPhyAddr());
    const uint64_t bank1Addr = bank0Addr + 64U * 1024U;
    const uint64_t transAddr = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
    uint64_t s1[2][16], d1[16], s2[8][16], d2[2][8][16];
    for (uint32_t j = 0U; j < 16U; ++j) {
        s1[0][j] = bank0Addr + j * rowBytes1;
        s1[1][j] = bank1Addr + j * rowBytes1;
        d1[j] = transAddr + j * 32U;
    }
    for (uint32_t col = 0U; col < colTiles; ++col) {
        for (uint32_t j = 0U; j < 16U; ++j) {
            s2[col][j] = transAddr + (col * 256U + j * 16U) * 2U;
            const uint64_t off2 = col * (ROWS + 16U) * 32U + j * (GROUP_ROWS + 1U) * 32U;
            d2[0][col][j] = bank0Addr + off2;
            d2[1][col][j] = bank1Addr + off2;
        }
    }
    TransDataTo5HDParams first{false, false, static_cast<uint8_t>(transCols / 16U), 16U, 1U};
    TransDataTo5HDParams second{false, false, static_cast<uint8_t>(GROUP_ROWS), 1U, static_cast<uint16_t>(width)};
    DataCopyParams outCp{static_cast<uint16_t>((np / 32U) * 16U), static_cast<uint16_t>(GROUP_ROWS), 1U, 0U};
    for (uint32_t it = 0U; it < localTiles; ++it) {
        const uint32_t slot = it & 1U;
        const uint32_t tile = worker + it * workers;
        const uint32_t row = tile * ROWS;
        const event_t ev = static_cast<event_t>(slot);
        auto bank = storage[slot * 64U * 1024U];
        if (it + 1U < localTiles) {
            const uint32_t next = slot ^ 1U;
            const uint32_t nextRow = (worker + (it + 1U) * workers) * ROWS;
            const uint32_t curRN = QbmHtMin(ROWS, stageK - nextRow);
            const event_t nextEv = static_cast<event_t>(next);
            if (it != 0U) { WaitFlag<HardEvent::MTE3_MTE2>(nextEv); }
            QbmHtLoad1D(storage[next * 64U * 1024U], bg, kStart, nextRow, curRN, n);
            SetFlag<HardEvent::MTE2_V>(nextEv);
        }
        WaitFlag<HardEvent::MTE2_V>(ev);
        TransDataTo5HD<uint16_t>(d1, s1[slot], first);
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0U; col < colTiles; ++col) {
            TransDataTo5HD<uint16_t>(d2[slot][col], s2[col], second);
        }
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(packedB[static_cast<uint64_t>(row) * np], bank, outCp);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
        if (!notified0 && (tile + workers >= s0EndTile)) {
            NotifyEvent<PIPE_MTE3>(stage0Ev);
            notified0 = true;
        }
        if (!notified1 && (tile + workers >= s1EndTile)) {
            NotifyEvent<PIPE_MTE3>(stage1Ev);
            notified1 = true;
        }
    }
    for (uint32_t s = 0U; s < QbmHtMin(2U, localTiles); ++s) {
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    if (!notified0) { NotifyEvent<PIPE_MTE3>(stage0Ev); }
    if (!notified1) { NotifyEvent<PIPE_MTE3>(stage1Ev); }
}

__aicore__ inline void QbmHtReduceAtomicPlanes(GlobalTensor<int32_t> pg, GM_ADDR scale, GM_ADDR tokens,
    GM_ADDR output, uint32_t m, uint32_t n, uint32_t outStride, uint32_t sl,
    uint32_t redPlanes, uint32_t cores, uint16_t waitEv)
{
    constexpr uint32_t SCRATCH = 160U * 1024U;
    const uint32_t workers = cores * static_cast<uint32_t>(GetTaskRation());
    const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t rowUnit = (n % 16U == 0U) ? 1U : ((n % 8U == 0U) ? 2U : 4U);
    const uint32_t totalUnits = m / rowUnit;
    const uint32_t baseUnits = totalUnits / workers;
    const uint32_t remUnits = totalUnits % workers;
    const uint32_t myUnits = baseUnits + (worker < remUnits ? 1U : 0U);
    const uint32_t myRows = myUnits * rowUnit;
    const uint32_t capByPlanes = SCRATCH / sizeof(int32_t) / redPlanes / outStride;
    const uint32_t capByHalf = (SCRATCH / 2U) / sizeof(int32_t) / outStride;
    const uint32_t maxRows = QbmHtMin(16U, (QbmHtMin(capByPlanes, capByHalf) / rowUnit) * rowUnit);
    if (myRows == 0U || maxRows == 0U) { WaitEvent(waitEv); return; }
    const uint32_t rowStart = (worker * baseUnits + (worker < remUnits ? worker : remUnits)) * rowUnit;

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
    const uint32_t preRows = QbmHtMin(maxRows, myRows);
    DataCopyExtParams tp0{1U, static_cast<uint32_t>(preRows * sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(scales[outStride], tg[rowStart], tp0, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    const float chScalar = (sl == 1U) ? scales.GetValue(0U) : 0.0f;
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    Brcb(preBroad, scales[outStride], static_cast<uint8_t>(QbmHtDiv(preRows, 8U)), {1, 8});
    PipeBarrier<PIPE_V>();

    WaitEvent(waitEv);
    const uint64_t planeElems = static_cast<uint64_t>(m) * outStride;
    const uint32_t valueOffset = SCRATCH / 2U / sizeof(int32_t);
    const uint8_t rb = static_cast<uint8_t>(outStride / 8U);
    for (uint32_t off = 0U; off < myRows; off += maxRows) {
        const uint32_t row = rowStart + off;
        const uint32_t rows = QbmHtMin(maxRows, myRows - off);
        const uint32_t elems = rows * outStride;
        if (redPlanes == 1U) {
            DataCopy(storage, pg[static_cast<uint64_t>(row) * outStride], elems);
        } else {
            DataCopyParams cp{static_cast<uint16_t>(redPlanes), static_cast<uint16_t>(elems / 8U),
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
        for (uint32_t cnt = redPlanes; cnt > 1U;) {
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
                Mul(values[col], values[col], scales[col], QbmHtMin(64U, n - col),
                    static_cast<uint8_t>(rows), p);
            }
        }
        PipeBarrier<PIPE_V>();
        if (off != 0U) {
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Brcb(preBroad, scales[outStride], static_cast<uint8_t>(QbmHtDiv(rows, 8U)), {1, 8});
            PipeBarrier<PIPE_V>();
        }
        BinaryRepeatParams tp{1, 1, 0, rb, rb, 1};
        for (uint32_t col = 0U; col < n; col += 64U) {
            Mul(values[col], values[col], preBroad, QbmHtMin(64U, n - col),
                static_cast<uint8_t>(rows), tp);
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
                static_cast<uint32_t>((outStride - QbmHtUp16(n)) / 16U), 0U, 0U};
            DataCopyPad(og[static_cast<uint64_t>(row) * n], result, op);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

class QbmStagedWideB {
    static __aicore__ inline uint32_t StageEndRow(uint32_t s, uint32_t count)
    {
        if (s == 0U && 512U < count) { return 512U; }
        if (s == 1U && 1024U < count) { return 1024U; }
        if (s == 2U && 1536U < count) { return 1536U; }
        if (s == 3U && 2560U < count) { return 2560U; }
        return count;
    }

    static __aicore__ inline uint32_t NumStages(uint32_t count)
    {
        if (count == 0U) { return 0U; }
        if (count <= 512U) { return 1U; }
        if (count <= 1024U) { return 2U; }
        if (count <= 1536U) { return 3U; }
        if (count <= 2560U) { return 4U; }
        return 5U;
    }

    static __aicore__ inline uint32_t StageForEnd(uint32_t endRow, uint32_t numStages)
    {
        if (endRow <= 512U) { return 0U; }
        if (endRow <= 1024U) { return QbmHtMin(1U, numStages - 1U); }
        if (endRow <= 1536U) { return QbmHtMin(2U, numStages - 1U); }
        if (endRow <= 2560U) { return QbmHtMin(3U, numStages - 1U); }
        return numStages - 1U;
    }

    __aicore__ inline void PackBStreamedNz(GlobalTensor<int8_t> bg, GlobalTensor<int8_t> packedBCore,
        uint32_t ko, uint32_t count, uint32_t n, uint32_t np, uint32_t sub, uint32_t ratio, uint32_t rowsNz)
    {
        if (count == 0U) { return; }
        const uint32_t totalTiles = QbmHtDiv(count, rowsNz);
        const uint32_t numStages = NumStages(count);
        const uint32_t localTiles = (sub < totalTiles) ? QbmHtDiv(totalTiles - sub, ratio) : 0U;
        uint32_t nextStage = 0U;

        while (nextStage < numStages) {
            const uint32_t stageEndTile = QbmHtDiv(StageEndRow(nextStage, count), rowsNz);
            if (sub >= stageEndTile) {
                NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(5U + nextStage));
                ++nextStage;
            } else {
                break;
            }
        }

        if (localTiles > 0U) {
            const uint32_t GROUP_ROWS = rowsNz / 16U;
            const uint32_t width = n / 2U;
            const uint32_t transCols = width * GROUP_ROWS;
            const uint32_t colTiles = QbmHtDiv(width, 16U);
            LocalTensor<int8_t> storage(TPosition::VECCALC, 0U, 192U * 1024U);
            auto transposed = storage[128U * 1024U];
            const uint32_t rowBytes1 = transCols * 2U;
            {
                const uint32_t row0 = sub * rowsNz;
                const uint32_t curR0 = QbmHtMin(rowsNz, count - row0);
                QbmHtLoad1D(storage, bg, ko, row0, curR0, n);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            const uint64_t bank0Addr = reinterpret_cast<uint64_t>(storage.GetPhyAddr());
            const uint64_t bank1Addr = bank0Addr + 64U * 1024U;
            const uint64_t transAddr = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
            uint64_t s1[2][16], d1[16], s2[8][16], d2[2][8][16];
            for (uint32_t j = 0U; j < 16U; ++j) {
                s1[0][j] = bank0Addr + j * rowBytes1;
                s1[1][j] = bank1Addr + j * rowBytes1;
                d1[j] = transAddr + j * 32U;
            }
            for (uint32_t col = 0U; col < colTiles; ++col) {
                for (uint32_t j = 0U; j < 16U; ++j) {
                    s2[col][j] = transAddr + (col * 256U + j * 16U) * 2U;
                    const uint64_t off2 = col * (rowsNz + 16U) * 32U + j * (GROUP_ROWS + 1U) * 32U;
                    d2[0][col][j] = bank0Addr + off2;
                    d2[1][col][j] = bank1Addr + off2;
                }
            }
            TransDataTo5HDParams first{false, false, static_cast<uint8_t>(transCols / 16U), 16U, 1U};
            TransDataTo5HDParams second{false, false, static_cast<uint8_t>(GROUP_ROWS), 1U, static_cast<uint16_t>(width)};
            DataCopyParams outCp{static_cast<uint16_t>((np / 32U) * 16U), static_cast<uint16_t>(GROUP_ROWS), 1U, 0U};

            for (uint32_t it = 0U; it < localTiles; ++it) {
                const uint32_t slot = it & 1U;
                const uint32_t tile = sub + it * ratio;
                const uint32_t row = tile * rowsNz;
                const event_t ev = static_cast<event_t>(slot);
                auto bank = storage[slot * 64U * 1024U];

                if (it + 1U < localTiles) {
                    const uint32_t next = slot ^ 1U;
                    const uint32_t nextRow = (sub + (it + 1U) * ratio) * rowsNz;
                    const uint32_t curRN = QbmHtMin(rowsNz, count - nextRow);
                    const event_t nextEv = static_cast<event_t>(next);
                    if (it != 0U) { WaitFlag<HardEvent::MTE3_MTE2>(nextEv); }
                    QbmHtLoad1D(storage[next * 64U * 1024U], bg, ko, nextRow, curRN, n);
                    SetFlag<HardEvent::MTE2_V>(nextEv);
                }

                WaitFlag<HardEvent::MTE2_V>(ev);
                TransDataTo5HD<uint16_t>(d1, s1[slot], first);
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < colTiles; ++col) {
                    TransDataTo5HD<uint16_t>(d2[slot][col], s2[col], second);
                }
                SetFlag<HardEvent::V_MTE3>(ev);
                WaitFlag<HardEvent::V_MTE3>(ev);
                DataCopy(packedBCore[static_cast<uint64_t>(row) * np], bank, outCp);
                SetFlag<HardEvent::MTE3_MTE2>(ev);
                while (nextStage < numStages) {
                    const uint32_t stageEndTile = QbmHtDiv(StageEndRow(nextStage, count), rowsNz);
                    if (tile + ratio >= stageEndTile) {
                        NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(5U + nextStage));
                        ++nextStage;
                    } else {
                        break;
                    }
                }
            }
            for (uint32_t s = 0U; s < QbmHtMin(2U, localTiles); ++s) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
        while (nextStage < numStages) {
            NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(5U + nextStage));
            ++nextStage;
        }
    }

    __aicore__ inline void ComputeWideB(GlobalTensor<int8_t> agCore, GlobalTensor<int8_t> packedBCore,
        GlobalTensor<int32_t> myOut, uint32_t m, uint32_t np, uint32_t outStride, uint32_t k, uint32_t count,
        bool useAtomic, bool useFirstPartial, bool isFirstPartial)
    {
        SetMMLayoutTransform(false);
        if (useFirstPartial && !isFirstPartial) {
            CrossCoreSetFlag<0, PIPE_FIX>(1U);
        }
        const uint32_t mExt = QbmHtUp16(m);
        const uint32_t upCount = QbmHtUp32(count);
        const uint32_t rowsNz = (np < 256U) ? 256U : 128U;
        const uint32_t n0 = 128U, n1 = np - 128U;
        const uint32_t bSlabK = (mExt * upCount + 2U * np * 512U <= 512U * 1024U) ? 512U : rowsNz;
        const uint32_t k0 = (2U * mExt * 256U <= 64U * 1024U && 2U * n0 * 256U <= 64U * 1024U && rowsNz >= 256U) ?
            256U : 128U;
        const uint32_t a1Bytes = mExt * upCount;
        const uint32_t bL1Slot = np * bSlabK;
        const uint32_t numStages = NumStages(count);
        uint32_t waitedStages = 0U;

        const bool fixPadN = (outStride > np) && (mExt * outStride * sizeof(int32_t) <= 128U * 1024U);
        const uint32_t cCols = fixPadN ? outStride : np;
        LocalTensor<int8_t> a1(TPosition::A1, 0U, a1Bytes);
        LocalTensor<int8_t> b1(TPosition::B1, a1Bytes, 2U * bL1Slot);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * mExt * k0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * n0 * k0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, mExt * cCols);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);

        if (upCount > 0U) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            const uint32_t firstK = QbmHtMin(rowsNz, upCount);
            const uint32_t firstBLoad = QbmHtDiv(firstK, rowsNz) * rowsNz;
            const uint32_t endK0 = QbmHtMin(firstK, count);
            const uint32_t need0 = StageForEnd(endK0, numStages);
            const uint32_t headA = count;
            QbmHtCopyNd2NzSmart(a1, agCore, m, headA, k, mExt);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            while (waitedStages <= need0) {
                WaitEvent(static_cast<uint16_t>(5U + waitedStages));
                ++waitedStages;
            }
            DataCopy(b1, packedBCore, firstBLoad * np);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            bool waitedA1 = true;

            uint32_t opIdx = 0U;
            for (uint32_t kOff = 0U, slab = 0U; kOff < upCount; ++slab) {
                const uint32_t slot = slab & 1U;
                const uint32_t curK = (slab == 0U) ? firstK : QbmHtMin(bSlabK, upCount - kOff);
                const uint32_t nextOff = kOff + curK;
                if (nextOff < upCount) {
                    const uint32_t next = slot ^ 1U;
                    const uint32_t nextK = QbmHtMin(bSlabK, upCount - nextOff);
                    const uint32_t nextBLoad = QbmHtDiv(nextK, rowsNz) * rowsNz;
                    const uint32_t endK = QbmHtMin(nextOff + nextK, count);
                    const uint32_t needS = StageForEnd(endK, numStages);
                    if (next == 0U) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
                    else { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
                    while (waitedStages <= needS) {
                        WaitEvent(static_cast<uint16_t>(5U + waitedStages));
                        ++waitedStages;
                    }
                    DataCopy(b1[next * bL1Slot], packedBCore[static_cast<uint64_t>(nextOff) * np], nextBLoad * np);
                    if (next == 0U) { SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                    else { SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
                }
                if (slab > 0U) {
                    if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                    else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
                }
                auto b1Slot = b1[slot * bL1Slot];
                for (uint32_t inner = 0U; inner < curK; inner += k0, ++opIdx) {
                    const uint32_t ck = QbmHtMin(k0, curK - inner);
                    const uint32_t op = opIdx & 1U;
                    const bool first = (slab == 0U && inner == 0U);
                    if (!waitedA1 && (kOff + inner >= headA)) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        waitedA1 = true;
                    }
                    const uint32_t tileIdx = inner / rowsNz;
                    const uint32_t tileOff = inner % rowsNz;
                    auto b1Tile = b1Slot[tileIdx * rowsNz * np];
                    if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); }
                    else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID7); }
                    auto al = a2[op * mExt * k0];
                    if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                    QbmHtLoadASlice(al, a1, mExt, mExt, upCount, kOff + inner, ck, first);
                    if (first) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }

                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    QbmHtLoadBSlice(b2, b1Tile, 0U, n0, rowsNz, tileOff, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp0{};
                    mp0.m = mExt; mp0.n = n0; mp0.k = ck; mp0.cmatrixInitVal = first; mp0.unitFlag = 0U;
                    Mmad(c, al, b2, mp0);
                    if (mExt * n0 < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);

                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    QbmHtLoadBSlice(b2[n0 * k0], b1Tile, n0, n1, rowsNz, tileOff, ck);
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
                kOff = nextOff;
                if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
                else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }
            }
            if (!waitedA1) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
            while (waitedStages < numStages) {
                WaitEvent(static_cast<uint16_t>(5U + waitedStages));
                ++waitedStages;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            if (useFirstPartial) {
                if (isFirstPartial) {
                    QbmHtEmitFix(myOut, c, m, mExt, fixPadN ? outStride : np, outStride, false);
                    PipeBarrier<PIPE_FIX>();
                    CrossCoreSetFlag<0, PIPE_FIX>(1U);
                    CrossCoreWaitFlag(1U);
                } else {
                    CrossCoreWaitFlag(1U);
                    QbmHtEmitFix(myOut, c, m, mExt, fixPadN ? outStride : np, outStride, true);
                }
            } else {
                if (useAtomic) { WaitEvent(10U); }
                QbmHtEmitFix(myOut, c, m, mExt, fixPadN ? outStride : np, outStride, useAtomic);
            }
        } else {
            if (useFirstPartial) {
                CrossCoreWaitFlag(1U);
            } else if (useAtomic) {
                WaitEvent(10U);
            }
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

public:
    __aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, sl = fh.scaleLen;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t sk = fh.singleCoreK;
        const uint32_t np = QbmHtUp32(n);
        const uint32_t rowsNz = (np < 256U) ? 256U : 128U;
        const uint32_t upSk = QbmHtDiv(sk, rowsNz) * rowsNz;
        const uint64_t bCoreBytes = (static_cast<uint64_t>(upSk) * np + 511UL) & ~511ULL;
        const uint64_t bTotalBytes = bCoreBytes * cores;
        const uint32_t outStride = (np > 128U && np < 256U) ? 256U : np;
        const uint64_t planeElems = static_cast<uint64_t>(m) * outStride;
        const bool useAtomic = (planeElems * cores * sizeof(int32_t)) > (512UL * 1024UL);
        const uint32_t smallW = (fh.rawSplitKGrain != 0U && fh.rawSplitKFullWorkers >= fh.rawSplitKExtra) ?
            (fh.rawSplitKFullWorkers - fh.rawSplitKExtra) : 0U;
        const bool prefer2ForFp = useAtomic && (cores >= 4U) && (fh.rawSplitKExtra > 0U) &&
            (fh.rawSplitKGrain >= 256U) && (smallW >= 2U) && (smallW < 4U);
        const uint32_t numPlanes = useAtomic ?
            ((!prefer2ForFp && cores >= 8U && planeElems * 4UL * sizeof(int32_t) <= 512UL * 1024UL) ? 4U :
            ((cores >= 4U) ? 2U : 1U)) : cores;
        const uint64_t fullSpan = static_cast<uint64_t>(fh.rawSplitKFullWorkers) * fh.rawSplitKBase +
            static_cast<uint64_t>(fh.rawSplitKExtra) * fh.rawSplitKGrain;
        const bool leadAllNonZero = (fh.rawSplitKGrain != 0U && fh.rawSplitKBase != 0U) ?
            (cores >= numPlanes && (fh.rawSplitKFullWorkers >= numPlanes || fullSpan < k)) :
            (static_cast<uint64_t>(numPlanes - 1U) * sk < k);
        const bool leadHasMargin = (smallW >= numPlanes) && (fh.rawSplitKExtra > 0U) && (fh.rawSplitKGrain >= 256U);
        const bool useFirstPartial = useAtomic && (cores >= numPlanes) && leadAllNonZero && leadHasMargin;

        uint32_t core = static_cast<uint32_t>(GetBlockIdx());
        uint32_t sub = 0U;
        const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
        if ASCEND_IS_AIV {
            sub = (ratio > 1U) ? static_cast<uint32_t>(GetSubBlockIdx()) : 0U;
            core /= ratio;
        }
        uint32_t ko = 0U, count = 0U;
        QbmHtAscendingKRange(fh, core, k, sk, ko, count, useFirstPartial ? numPlanes : 4U);

        GlobalTensor<int8_t> packedBCore;
        GlobalTensor<int32_t> pg;
        packedBCore.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
            workspace + static_cast<uint64_t>(core) * bCoreBytes), bCoreBytes);
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace + bTotalBytes),
            planeElems * numPlanes + 8U);

        if ASCEND_IS_AIV {
            GlobalTensor<int8_t> bg;
            bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
            bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
            const uint32_t workers = cores * ratio;
            PackBStreamedNz(bg, packedBCore, ko, count, n, np, sub, ratio, rowsNz);
            if (useAtomic && !useFirstPartial) {
                QbmHtZeroPlanesAiv(pg, static_cast<uint32_t>(planeElems * numPlanes), worker, workers, 10U);
            }
            QbmHtReduceAtomicPlanes(pg, scale, tokens, output, m, n, outStride, sl, numPlanes, cores, 4U);
        }
        if ASCEND_IS_AIC {
            GlobalTensor<int8_t> ag;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            if ((k & 255U) == 0U && (ko & 255U) == 0U && (count & 255U) == 0U) {
                ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const bool isFirstPartial = useFirstPartial && (core < numPlanes);
            const uint32_t outPlane = useAtomic ? (core & (numPlanes - 1U)) : core;
            auto myOut = pg[static_cast<uint64_t>(outPlane) * planeElems];
            ComputeWideB(ag[ko], packedBCore, myOut, m, np, outStride, k, count,
                useAtomic, useFirstPartial, isFirstPartial);
        }
    }
};

class QbmPackBResidentMStrip {
    static constexpr uint32_t ROWS_NZ = 256U;
    static constexpr uint32_t STAGE0_B = 512U;
    static constexpr uint32_t STAGE1_B = 1536U;

    static __aicore__ inline uint16_t StripFlagHt(uint32_t ms)
    {
        return (ms < 3U) ? static_cast<uint16_t>(1U + ms) : static_cast<uint16_t>(2U + ms);
    }

    __aicore__ inline void Compute(GlobalTensor<int8_t> agCore, GlobalTensor<int8_t> packedBCore,
        GlobalTensor<int32_t> myOut, uint32_t m, uint32_t np, uint32_t outStride, uint32_t k,
        uint32_t valid, uint32_t mStrip, bool useAtomic, bool useFirstPartial, bool isFirstPartial)
    {
        SetMMLayoutTransform(false);
        const uint32_t upValid = QbmHtUp32(valid);
        const uint32_t bTileRows = QbmHtDiv(upValid, ROWS_NZ) * ROWS_NZ;
        const uint32_t b1Bytes = bTileRows * np;
        const uint32_t a1Slot = mStrip * upValid;
        const uint32_t k0 = (2U * mStrip * 256U <= 64U * 1024U && 2U * np * 256U <= 64U * 1024U &&
            upValid >= 256U) ? 256U : 128U;
        const uint32_t numStrips = QbmHtDiv(m, mStrip);
        const uint32_t cStripElems = mStrip * np;
        if (useFirstPartial && !isFirstPartial) {
            for (uint32_t ms = 0U; ms < numStrips; ++ms) {
                CrossCoreSetFlag<0, PIPE_FIX>(StripFlagHt(ms));
            }
        }

        LocalTensor<int8_t> b1(TPosition::B1, 0U, b1Bytes);
        LocalTensor<int8_t> a1(TPosition::A1, b1Bytes, 2U * a1Slot);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * mStrip * k0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * np * k0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * cStripElems);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);

        if (valid > 0U) {
            const uint32_t curM0 = QbmHtMin(mStrip, m);
            const uint32_t curMExt0 = QbmHtUp16(curM0);
            const uint32_t s0Rows = QbmHtMin(STAGE0_B, bTileRows);
            const uint32_t s1Rows = QbmHtMin(STAGE1_B, bTileRows);

            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            QbmHtCopyNd2NzSmart(a1, agCore, curM0, valid, k, curMExt0);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            WaitEvent(8U);
            DataCopy(b1, packedBCore, s0Rows * np);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            bool loadedS1 = (s1Rows <= s0Rows);
            bool loadedS2 = (bTileRows <= s1Rows);
            bool prefetchedStrip1 = false;
            bool waitedZero = !useAtomic;
            uint32_t opIdx = 0U, prevMExt = 0U;

            for (uint32_t ms = 0U; ms < numStrips; ++ms) {
                const uint32_t slot = ms & 1U;
                const uint32_t rowStart = ms * mStrip;
                const uint32_t curM = QbmHtMin(mStrip, m - rowStart);
                const uint32_t curMExt = QbmHtUp16(curM);
                if (ms + 1U < numStrips && (ms > 0U || loadedS2)) {
                    const uint32_t next = slot ^ 1U;
                    const uint32_t nextRow = (ms + 1U) * mStrip;
                    const uint32_t nextM = QbmHtMin(mStrip, m - nextRow);
                    const uint32_t nextMExt = QbmHtUp16(nextM);
                    if (next == 0U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        QbmHtCopyNd2NzSmart(a1, agCore[static_cast<uint64_t>(nextRow) * k],
                            nextM, valid, k, nextMExt);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    } else {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                        QbmHtCopyNd2NzSmart(a1[a1Slot], agCore[static_cast<uint64_t>(nextRow) * k],
                            nextM, valid, k, nextMExt);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    }
                    if (ms == 0U) { prefetchedStrip1 = true; }
                }
                if (slot == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); }
                else { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); }
                auto a1Buf = a1[slot * a1Slot];
                const uint32_t cSlot = ms & 1U;
                auto cStrip = c[cSlot * cStripElems];
                if (cSlot == 0U) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); }
                else { WaitFlag<HardEvent::FIX_M>(EVENT_ID1); }

                for (uint32_t inner = 0U; inner < upValid; inner += k0, ++opIdx) {
                    const uint32_t ck = QbmHtMin(k0, upValid - inner);
                    const uint32_t op = opIdx & 1U;
                    if (ms == 0U && inner == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
                    if (!loadedS1 && inner >= s0Rows) {
                        WaitEvent(10U);
                        DataCopy(b1[s0Rows * np], packedBCore[static_cast<uint64_t>(s0Rows) * np],
                            (s1Rows - s0Rows) * np);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        loadedS1 = true;
                    }
                    if (!loadedS2 && inner >= s1Rows) {
                        WaitEvent(9U);
                        DataCopy(b1[s1Rows * np], packedBCore[static_cast<uint64_t>(s1Rows) * np],
                            (bTileRows - s1Rows) * np);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        if (!prefetchedStrip1 && numStrips > 1U) {
                            const uint32_t nextM = QbmHtMin(mStrip, m - mStrip);
                            const uint32_t nextMExt = QbmHtUp16(nextM);
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                            QbmHtCopyNd2NzSmart(a1[a1Slot], agCore[static_cast<uint64_t>(mStrip) * k],
                                nextM, valid, k, nextMExt);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            prefetchedStrip1 = true;
                        }
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        loadedS2 = true;
                    }
                    if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                    auto al = a2[op * mStrip * k0];
                    auto bl = b2[op * np * k0];
                    const uint32_t tileIdx = inner / ROWS_NZ;
                    const uint32_t tileOff = inner % ROWS_NZ;
                    QbmHtLoadASlice(al, a1Buf, curMExt, curMExt, upValid, inner, ck,
                        inner == 0U && curMExt != prevMExt);
                    QbmHtLoadBSlice(bl, b1[tileIdx * ROWS_NZ * np], 0U, np, ROWS_NZ, tileOff, ck);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mp{};
                    mp.m = curMExt; mp.n = np; mp.k = ck;
                    mp.cmatrixInitVal = (inner == 0U); mp.unitFlag = 0U;
                    Mmad(cStrip, al, bl, mp);
                    if (curMExt * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                    if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
                    else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
                }
                if (ms == 0U && !prefetchedStrip1 && numStrips > 1U) {
                    const uint32_t nextM = QbmHtMin(mStrip, m - mStrip);
                    const uint32_t nextMExt = QbmHtUp16(nextM);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    QbmHtCopyNd2NzSmart(a1[a1Slot], agCore[static_cast<uint64_t>(mStrip) * k],
                        nextM, valid, k, nextMExt);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    prefetchedStrip1 = true;
                }
                prevMExt = curMExt;
                if (slot == 0U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
                else { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); }

                if (cSlot == 0U) {
                    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                } else {
                    SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                }
                if (useFirstPartial) {
                    const uint16_t sf = StripFlagHt(ms);
                    if (isFirstPartial) {
                        QbmHtEmitFix(myOut[static_cast<uint64_t>(rowStart) * outStride], cStrip,
                            curM, curMExt, np, outStride, false, 0U);
                        PipeBarrier<PIPE_FIX>();
                        CrossCoreSetFlag<0, PIPE_FIX>(sf);
                    } else {
                        CrossCoreWaitFlag(sf);
                        QbmHtEmitFix(myOut[static_cast<uint64_t>(rowStart) * outStride], cStrip,
                            curM, curMExt, np, outStride, true, 0U);
                    }
                } else {
                    if (!waitedZero) { WaitEvent(5U); waitedZero = true; }
                    QbmHtEmitFix(myOut[static_cast<uint64_t>(rowStart) * outStride], cStrip,
                        curM, curMExt, np, outStride, useAtomic, 0U);
                }
                if (cSlot == 0U) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
                else { SetFlag<HardEvent::FIX_M>(EVENT_ID1); }
            }
            if (!loadedS1) { WaitEvent(10U); }
            if (!loadedS2) { WaitEvent(9U); }
            if (useFirstPartial && isFirstPartial) {
                for (uint32_t ms = 0U; ms < numStrips; ++ms) {
                    CrossCoreWaitFlag(StripFlagHt(ms));
                }
            }
        } else {
            WaitEvent(8U);
            WaitEvent(10U);
            WaitEvent(9U);
            if (useFirstPartial) {
                for (uint32_t ms = 0U; ms < numStrips; ++ms) {
                    CrossCoreWaitFlag(StripFlagHt(ms));
                }
            } else if (useAtomic) {
                WaitEvent(5U);
            }
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

    __aicore__ inline void ComputeTwoPass(GlobalTensor<int8_t> agCore, GlobalTensor<int8_t> packedBCore,
        GlobalTensor<int32_t> myOut, uint32_t m, uint32_t np, uint32_t outStride, uint32_t k,
        uint32_t valid, uint32_t pass0K, uint32_t mStrip, bool useAtomic,
        bool useFirstPartial, bool isFirstPartial)
    {
        SetMMLayoutTransform(false);
        if (useFirstPartial && !isFirstPartial) {
            CrossCoreSetFlag<0, PIPE_FIX>(1U);
            CrossCoreSetFlag<0, PIPE_FIX>(2U);
        }
        const uint32_t pass1K = valid - pass0K;
        const uint32_t upPass1K = QbmHtUp32(pass1K);
        const uint32_t pass1BTiles = QbmHtDiv(upPass1K, ROWS_NZ) * ROWS_NZ;
        const uint32_t b1Bytes = pass0K * np;
        const uint32_t a1Slot = mStrip * pass0K;
        constexpr uint32_t k0 = 256U;
        const uint32_t cStripElems = mStrip * np;
        const uint32_t m0 = QbmHtMin(mStrip, m);
        const uint32_t m0Ext = QbmHtUp16(m0);
        const uint32_t m1 = m - m0;
        const uint32_t m1Ext = QbmHtUp16(m1);

        LocalTensor<int8_t> b1(TPosition::B1, 0U, b1Bytes);
        LocalTensor<int8_t> a1(TPosition::A1, b1Bytes, 2U * a1Slot);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * mStrip * k0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * np * k0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * cStripElems);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

        uint32_t opIdx = 0U, prevMExt = 0U, prevUpPLen = 0U;
        const uint32_t s0Rows = QbmHtMin(STAGE0_B, pass0K);

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        QbmHtCopyNd2NzSmart(a1, agCore, m0, pass0K, k, m0Ext);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        WaitEvent(8U);
        DataCopy(b1, packedBCore, s0Rows * np);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        bool loadedP0Tail = (pass0K <= s0Rows);
        bool prefetchedStrip1 = false;

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t inner = 0U; inner < pass0K; inner += k0, ++opIdx) {
            const uint32_t ck = QbmHtMin(k0, pass0K - inner);
            const uint32_t op = opIdx & 1U;
            if (inner == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
            if (!loadedP0Tail && inner >= s0Rows) {
                WaitEvent(10U);
                DataCopy(b1[s0Rows * np], packedBCore[static_cast<uint64_t>(s0Rows) * np],
                    (pass0K - s0Rows) * np);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                QbmHtCopyNd2NzSmart(a1[a1Slot], agCore[static_cast<uint64_t>(m0) * k], m1, pass0K, k, m1Ext);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                prefetchedStrip1 = true;
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                loadedP0Tail = true;
            }
            if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
            auto al = a2[op * mStrip * k0];
            auto bl = b2[op * np * k0];
            QbmHtLoadASlice(al, a1, m0Ext, m0Ext, pass0K, inner, ck, inner == 0U);
            QbmHtLoadBSlice(bl, b1[(inner / ROWS_NZ) * ROWS_NZ * np], 0U, np, ROWS_NZ, inner % ROWS_NZ, ck);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp{};
            mp.m = m0Ext; mp.n = np; mp.k = ck; mp.cmatrixInitVal = (inner == 0U); mp.unitFlag = 0U;
            Mmad(c, al, bl, mp);
            if (m0Ext * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
            if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
        }
        if (!prefetchedStrip1) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            QbmHtCopyNd2NzSmart(a1[a1Slot], agCore[static_cast<uint64_t>(m0) * k], m1, pass0K, k, m1Ext);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        }
        prevMExt = m0Ext; prevUpPLen = pass0K;
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        QbmHtCopyNd2NzSmart(a1, agCore[pass0K], m0, pass1K, k, m0Ext);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        for (uint32_t inner = 0U; inner < pass0K; inner += k0, ++opIdx) {
            const uint32_t ck = QbmHtMin(k0, pass0K - inner);
            const uint32_t op = opIdx & 1U;
            if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
            auto al = a2[op * mStrip * k0];
            auto bl = b2[op * np * k0];
            QbmHtLoadASlice(al, a1[a1Slot], m1Ext, m1Ext, pass0K, inner, ck,
                inner == 0U && m1Ext != prevMExt);
            QbmHtLoadBSlice(bl, b1[(inner / ROWS_NZ) * ROWS_NZ * np], 0U, np, ROWS_NZ, inner % ROWS_NZ, ck);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp{};
            mp.m = m1Ext; mp.n = np; mp.k = ck; mp.cmatrixInitVal = (inner == 0U); mp.unitFlag = 0U;
            Mmad(c[cStripElems], al, bl, mp);
            if (m1Ext * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
            if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
        }
        prevMExt = m1Ext;
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);

        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);

        const uint32_t p1Head = QbmHtMin(512U, pass1BTiles);
        WaitEvent(9U);
        DataCopy(b1, packedBCore[static_cast<uint64_t>(pass0K) * np], p1Head * np);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (pass1BTiles > p1Head) {
            DataCopy(b1[p1Head * np], packedBCore[static_cast<uint64_t>(pass0K + p1Head) * np],
                (pass1BTiles - p1Head) * np);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        QbmHtCopyNd2NzSmart(a1[a1Slot], agCore[static_cast<uint64_t>(m0) * k + pass0K],
            m1, pass1K, k, m1Ext);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

        bool waitedP1Tail = (pass1BTiles <= p1Head);

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t inner = 0U; inner < upPass1K; inner += k0, ++opIdx) {
            const uint32_t ck = QbmHtMin(k0, upPass1K - inner);
            const uint32_t op = opIdx & 1U;
            if (inner == 0U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); }
            if (!waitedP1Tail && inner >= p1Head) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                waitedP1Tail = true;
            }
            if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
            auto al = a2[op * mStrip * k0];
            auto bl = b2[op * np * k0];
            QbmHtLoadASlice(al, a1, m0Ext, m0Ext, upPass1K, inner, ck,
                inner == 0U && (m0Ext != prevMExt || upPass1K != prevUpPLen));
            QbmHtLoadBSlice(bl, b1[(inner / ROWS_NZ) * ROWS_NZ * np], 0U, np, ROWS_NZ, inner % ROWS_NZ, ck);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp{};
            mp.m = m0Ext; mp.n = np; mp.k = ck; mp.cmatrixInitVal = false; mp.unitFlag = 0U;
            Mmad(c, al, bl, mp);
            if (m0Ext * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
            if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
        }
        prevMExt = m0Ext; prevUpPLen = upPass1K;
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        if (useFirstPartial) {
            if (isFirstPartial) {
                QbmHtEmitFix(myOut, c, m0, m0Ext, np, outStride, false, 0U);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<0, PIPE_FIX>(1U);
            } else {
                CrossCoreWaitFlag(1U);
                QbmHtEmitFix(myOut, c, m0, m0Ext, np, outStride, true, 0U);
            }
        } else {
            if (useAtomic) { WaitEvent(5U); }
            QbmHtEmitFix(myOut, c, m0, m0Ext, np, outStride, useAtomic, 0U);
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        for (uint32_t inner = 0U; inner < upPass1K; inner += k0, ++opIdx) {
            const uint32_t ck = QbmHtMin(k0, upPass1K - inner);
            const uint32_t op = opIdx & 1U;
            if (op == 0U) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
            auto al = a2[op * mStrip * k0];
            auto bl = b2[op * np * k0];
            QbmHtLoadASlice(al, a1[a1Slot], m1Ext, m1Ext, upPass1K, inner, ck,
                inner == 0U && m1Ext != prevMExt);
            QbmHtLoadBSlice(bl, b1[(inner / ROWS_NZ) * ROWS_NZ * np], 0U, np, ROWS_NZ, inner % ROWS_NZ, ck);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp{};
            mp.m = m1Ext; mp.n = np; mp.k = ck; mp.cmatrixInitVal = false; mp.unitFlag = 0U;
            Mmad(c[cStripElems], al, bl, mp);
            if (m1Ext * np < 10U * 256U) { PipeBarrier<PIPE_M>(); }
            if (op == 0U) { SetFlag<HardEvent::M_MTE1>(EVENT_ID4); }
            else { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        if (useFirstPartial) {
            if (isFirstPartial) {
                QbmHtEmitFix(myOut[static_cast<uint64_t>(m0) * outStride], c[cStripElems],
                    m1, m1Ext, np, outStride, false, 0U);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<0, PIPE_FIX>(2U);
                CrossCoreWaitFlag(1U);
                CrossCoreWaitFlag(2U);
            } else {
                CrossCoreWaitFlag(2U);
                QbmHtEmitFix(myOut[static_cast<uint64_t>(m0) * outStride], c[cStripElems],
                    m1, m1Ext, np, outStride, true, 0U);
            }
        } else {
            QbmHtEmitFix(myOut[static_cast<uint64_t>(m0) * outStride], c[cStripElems],
                m1, m1Ext, np, outStride, useAtomic, 0U);
        }

        if (!waitedP1Tail) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

public:
    template<bool TWO_PASS>
    __aicore__ inline void RunMode(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR output, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, n = fh.n, k = fh.k, sl = fh.scaleLen;
        const uint32_t sk = fh.singleCoreK;
        const uint32_t cores = fh.usedCoreNum;
        const uint32_t np = QbmHtUp32(n);
        const uint32_t upSk = QbmHtDiv(QbmHtUp32(sk), ROWS_NZ) * ROWS_NZ;
        const uint64_t bCoreBytes = (static_cast<uint64_t>(upSk) * np + 511UL) & ~511ULL;
        const uint64_t bTotalBytes = bCoreBytes * cores;
        const uint32_t outStride = (np == 96U) ? 128U : np;
        const uint64_t planeElems = static_cast<uint64_t>(m) * outStride;
        const bool useAtomic = (planeElems * cores * sizeof(int32_t)) > (512UL * 1024UL);
        const uint32_t numPlanes = useAtomic ?
            ((cores >= 8U && planeElems * 4UL * sizeof(int32_t) <= 512UL * 1024UL) ? 4U :
            ((cores >= 4U) ? 2U : 1U)) : cores;

        const uint64_t fullSpan = static_cast<uint64_t>(fh.rawSplitKFullWorkers) * fh.rawSplitKBase +
            static_cast<uint64_t>(fh.rawSplitKExtra) * fh.rawSplitKGrain;
        const uint32_t tailSpan = (k > fullSpan) ? static_cast<uint32_t>(k - fullSpan) : 0U;
        const bool leadAllNonZero = (fh.rawSplitKGrain != 0U && fh.rawSplitKBase != 0U) ?
            (cores >= numPlanes && (fh.rawSplitKFullWorkers >= numPlanes || tailSpan > 0U)) :
            (static_cast<uint64_t>(numPlanes - 1U) * sk < k);
        const uint32_t smallW = (fh.rawSplitKGrain != 0U && fh.rawSplitKFullWorkers >= fh.rawSplitKExtra) ?
            (fh.rawSplitKFullWorkers - fh.rawSplitKExtra) : 0U;
        const bool leadHasMargin = (smallW >= numPlanes) && (fh.rawSplitKExtra > 0U) && (fh.rawSplitKGrain >= 256U);

        const uint32_t maxVal = QbmHtMin(sk, k);
        const uint32_t upMaxVal = QbmHtUp32(maxVal);
        const uint32_t maxBTileRows = QbmHtDiv(upMaxVal, ROWS_NZ) * ROWS_NZ;
        const uint32_t totalBTiles = maxBTileRows / ROWS_NZ;
        const uint32_t pass0K = ((totalBTiles + 1U) / 2U) * ROWS_NZ;
        const uint32_t mStrip2 = QbmHtUp16(QbmHtDiv(m, 2U));
        const uint32_t maxBBytes = maxBTileRows * np;
        const uint32_t mStrip1 = (m >= 64U && maxBBytes + 2U * 64U * upMaxVal <= 512U * 1024U) ? 64U :
            ((m >= 48U && maxBBytes + 2U * 48U * upMaxVal <= 512U * 1024U) ? 48U : 32U);
        const uint32_t numStrips = TWO_PASS ? 2U : QbmHtDiv(m, mStrip1);
        const bool useFirstPartial = useAtomic && (cores >= numPlanes) && leadAllNonZero && leadHasMargin && (numStrips <= 6U);
        const uint32_t stage1Rows = TWO_PASS ? pass0K : STAGE1_B;

        const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
        uint32_t core = static_cast<uint32_t>(GetBlockIdx());
        uint32_t sub = 0U;
        if ASCEND_IS_AIV {
            sub = (ratio > 1U) ? static_cast<uint32_t>(GetSubBlockIdx()) : 0U;
            core /= ratio;
        }
        uint32_t ko = 0U, valid = 0U;
        QbmHtAscendingKRange(fh, core, k, sk, ko, valid, useFirstPartial ? numPlanes : 4U);

        GlobalTensor<int8_t> packedBCore;
        GlobalTensor<int32_t> pg;
        packedBCore.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
            workspace + static_cast<uint64_t>(core) * bCoreBytes), bCoreBytes);
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace + bTotalBytes),
            planeElems * numPlanes + 8U);

        if ASCEND_IS_AIV {
            GlobalTensor<int8_t> bg;
            bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
            bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
            const uint32_t aivW = cores * ratio;
            QbmHtPackBStageNz(bg, packedBCore, ko, valid, n, np, sub, ratio, ROWS_NZ, STAGE0_B, 8U, stage1Rows, 10U);
            NotifyEvent<PIPE_MTE3>(9U);
            if (useAtomic && !useFirstPartial) {
                QbmHtZeroPlanesAiv(pg, static_cast<uint32_t>(planeElems * numPlanes), worker, aivW, 5U);
            }
            QbmHtReduceAtomicPlanes(pg, scale, tokens, output, m, n, outStride, sl, numPlanes, cores, 4U);
        }
        if ASCEND_IS_AIC {
            GlobalTensor<int8_t> ag;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            if ((k & 255U) == 0U && (ko & 255U) == 0U && (valid & 255U) == 0U) {
                ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            const bool isFirstPartial = useFirstPartial && (core < numPlanes);
            const uint32_t outPlane = useAtomic ? (core & (numPlanes - 1U)) : core;
            if constexpr (TWO_PASS) {
                ComputeTwoPass(ag[ko], packedBCore, pg[static_cast<uint64_t>(outPlane) * planeElems],
                    m, np, outStride, k, valid, pass0K, mStrip2, useAtomic, useFirstPartial, isFirstPartial);
            } else {
                Compute(ag[ko], packedBCore, pg[static_cast<uint64_t>(outPlane) * planeElems],
                    m, np, outStride, k, valid, mStrip1, useAtomic, useFirstPartial, isFirstPartial);
            }
        }
    }
};

} // namespace NsQuantBatchMatMulV3
#endif
