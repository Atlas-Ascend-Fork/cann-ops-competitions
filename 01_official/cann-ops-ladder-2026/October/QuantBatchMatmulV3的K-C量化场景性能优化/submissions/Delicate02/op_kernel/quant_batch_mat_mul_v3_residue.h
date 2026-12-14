#ifndef QBM_RESIDUE_GROUPED_GEMM_H
#define QBM_RESIDUE_GROUPED_GEMM_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
namespace NsQuantBatchMatMulV3 {
using namespace AscendC;
// Two K residues give B one 32-byte NZ C0 row. Its contiguous ND bytes
// already have the required single-C0 NZ layout, so a flat DMA suffices.
template<uint32_t ORIGINAL_K = 2048U>
class QbmResidueGroupedGemm {
    static constexpr uint32_t G = 2U, N = 16U, EN = G * N;
    static constexpr uint32_t OK = ORIGINAL_K, PK = OK / G, MAX_EM = OK == 4096U ? 32U : 64U;
    static_assert(MAX_EM * PK <= 64U * 1024U && EN * PK <= 64U * 1024U, "L0 operands");
    static_assert((MAX_EM + EN) * PK <= 512U * 1024U, "L1 operands");
    static_assert(MAX_EM * EN * 4U <= 128U * 1024U, "L0C");

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline void Pack(GlobalTensor<int8_t> input, GlobalTensor<int8_t> packed,
        uint32_t m, uint32_t k, uint32_t core, uint32_t countK)
    {
        // Each AIV owns half the rows and publishes both residues for those rows (2-tile pipelined).
        const uint32_t rows = m / G;
        const uint32_t row = static_cast<uint32_t>(GetSubBlockIdx()) * rows;
        const uint32_t nk = countK / G;
        const uint32_t tileRows = (rows >= 2U && (rows & 1U) == 0U) ? (rows / 2U) : rows;
        const uint32_t tiles = rows / tileRows;
        constexpr uint32_t maxRowBytes = MAX_EM / (G * G) * OK;
        constexpr uint32_t tileBufBytes = (maxRowBytes + 1U) / 2U;
        const uint32_t words = tileRows * nk;
        const bool alignedIn = ((countK & 31U) == 0U) && ((k & 31U) == 0U);
        const bool flatOut = ((nk & 31U) == 0U) && (nk == PK);

        LocalTensor<int8_t> bytes0(TPosition::VECCALC, 0U, tileBufBytes);
        LocalTensor<int8_t> bytes1(TPosition::VECCALC, tileBufBytes, tileBufBytes);
        LocalTensor<int16_t> even(TPosition::VECCALC, 2U * tileBufBytes, tileBufBytes / sizeof(int16_t));
        LocalTensor<int16_t> odd(TPosition::VECCALC, 3U * tileBufBytes, tileBufBytes / sizeof(int16_t));
        LocalTensor<half> evenHalf(TPosition::VECCALC, 4U * tileBufBytes, tileBufBytes / sizeof(half));
        LocalTensor<half> oddHalf(TPosition::VECCALC, 5U * tileBufBytes, tileBufBytes / sizeof(half));
        LocalTensor<int8_t> out0(TPosition::VECCALC, 6U * tileBufBytes, tileBufBytes);
        LocalTensor<int8_t> out1(TPosition::VECCALC, 7U * tileBufBytes, tileBufBytes);
        static_assert(8U * tileBufBytes <= 192U * 1024U, "pipelined residue scratch fits UB");

        DataCopyParams inAligned{static_cast<uint16_t>(tileRows), static_cast<uint16_t>(countK >> 5),
            static_cast<uint16_t>((k - countK) >> 5), 0U};
        DataCopyExtParams inPad{static_cast<uint16_t>(tileRows), countK, k - countK, 0U, 0U};
        DataCopyPadExtParams<int8_t> pad{false, 0U, 0U, 0};
        DataCopyExtParams outPad{static_cast<uint16_t>(tileRows), nk, 0U, PK - nk, 0U};

        auto src0 = input[static_cast<uint64_t>(row) * k + core * OK];
        if (alignedIn) { DataCopy(bytes0, src0, inAligned); }
        else { DataCopyPad(bytes0, src0, inPad, pad); }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t t = 0U; t < tiles; ++t) {
            const uint32_t rOff = t * tileRows;
            if (t + 1U < tiles) {
                auto srcN = input[static_cast<uint64_t>(row + (t + 1U) * tileRows) * k + core * OK];
                if (alignedIn) { DataCopy(bytes1, srcN, inAligned); }
                else { DataCopyPad(bytes1, srcN, inPad, pad); }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (t == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            auto source = (t == 0U ? bytes0 : bytes1).template ReinterpretCast<int16_t>();
            auto curOut = (t == 0U) ? out0 : out1;
            auto evenBytes = curOut;
            auto oddBytes = curOut[words];
            ShiftRight(odd, source, static_cast<int16_t>(8), words);
            ShiftLeft(even, source, static_cast<int16_t>(8), words);
            PipeBarrier<PIPE_V>();
            ShiftRight(even, even, static_cast<int16_t>(8), words);
            Cast(oddHalf, odd, RoundMode::CAST_RINT, words);
            PipeBarrier<PIPE_V>();
            Cast(evenHalf, even, RoundMode::CAST_RINT, words);
            Cast(oddBytes, oddHalf, RoundMode::CAST_TRUNC, words);
            PipeBarrier<PIPE_V>();
            Cast(evenBytes, evenHalf, RoundMode::CAST_TRUNC, words);
            if (t == 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            }
            const uint64_t planeRow = static_cast<uint64_t>(core) * G * m + row + rOff;
            if (flatOut) {
                DataCopy(packed[planeRow * PK], evenBytes, words);
                DataCopy(packed[(planeRow + m) * PK], oddBytes, words);
            } else {
                DataCopyPad(packed[planeRow * PK], evenBytes, outPad);
                DataCopyPad(packed[(planeRow + m) * PK], oddBytes, outPad);
            }
            if (t == 0U) { SetFlag<HardEvent::MTE3_V>(EVENT_ID0); }
            else { SetFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (tiles > 1U) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
    }

    __aicore__ inline void Compute(GlobalTensor<int8_t> packed, GlobalTensor<int8_t> b,
        GlobalTensor<int32_t> partials, uint32_t m, uint32_t core, uint32_t countK)
    {
        SetMMLayoutTransform(false);
        const uint32_t em = m * G, nk = countK / G;
        LocalTensor<int8_t> a1(TPosition::A1, 0U, MAX_EM * PK);
        LocalTensor<int8_t> b1(TPosition::B1, MAX_EM * PK, EN * PK);
        LocalTensor<int8_t> a0(TPosition::A2, 0U, MAX_EM * PK);
        LocalTensor<int8_t> b0(TPosition::B2, 0U, EN * PK);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, MAX_EM * EN);
        DataCopy(b1,b[static_cast<uint64_t>(core)*OK*N],nk*EN);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData2dTransposeParams bl{};
        bl.dstFracGap=0U;
        if(nk>EN){
            bl.repeatTimes=nk/32U;bl.srcStride=1U;bl.dstGap=EN/16U-1U;
            for(uint32_t group=0U;group<EN/32U;++group){
                LoadDataWithTranspose(b0[group*32U*32U],b1[group*PK*32U],bl);
            }
        }else{
            bl.repeatTimes=EN/32U;bl.srcStride=PK/32U;bl.dstGap=1U;
            for(uint32_t group=0U;group<nk/32U;++group){
                LoadDataWithTranspose(b0[group*EN*32U],b1[group*32U*32U],bl);
            }
        }
        WaitEvent(8U);
        Nd2NzParams ap{};
        ap.ndNum = 1U; ap.nValue = em; ap.dValue = nk; ap.srcDValue = PK;
        ap.dstNzC0Stride = em; ap.dstNzNStride = 1U;
        DataCopy(a1, packed[static_cast<uint64_t>(core) * em * PK], ap);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData3DParamsV2<int8_t> al{};
        al.l1H = 1U; al.l1W = em; al.channelSize = nk;
        al.strideH = 1U; al.strideW = 1U; al.filterH = 1U; al.filterW = 1U;
        al.dilationFilterH = 1U; al.dilationFilterW = 1U;
        al.mStartPt = 0U; al.kStartPt = 0U; al.mExtension = em; al.kExtension = nk;
        LoadData(a0, a1, al);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mp{};
        mp.m = em; mp.n = EN; mp.k = nk; mp.cmatrixInitVal = true; mp.unitFlag = 0U;
        Mmad(c, a0, b0, mp);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        SetAtomicNone();
        FixpipeParamsV220 fp{};
        fp.nSize = N; fp.mSize = m; fp.srcStride = em; fp.dstStride = N;
        fp.ndNum = G; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        fp.srcNdStride = (N * em + m * 16U) * sizeof(int32_t) / 1024U;
        fp.dstNdStride = m * N;
        Fixpipe(partials[static_cast<uint64_t>(core) * G * m * N], c, fp);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);
        NotifyEvent<PIPE_FIX>(4U);
    }

    __aicore__ inline void PostSlice4(GlobalTensor<int32_t> partials, GM_ADDR scale,
        GM_ADDR tokens, GM_ADDR out, uint32_t m, uint32_t cores, uint32_t scaleLen, uint32_t sliceId)
    {
        constexpr uint32_t R = 4U;
        const uint32_t row0 = sliceId * R;
        const uint32_t elems = R * N, planes = cores * G;
        GlobalTensor<float> sg, tg; GlobalTensor<bfloat16_t> og;
        sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen);
        tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
        og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), m * N);
        LocalTensor<int32_t> sums(TPosition::VECCALC, 0U, 4096U);
        LocalTensor<float> values(TPosition::VECCALC, 16384U, elems);
        LocalTensor<float> scales(TPosition::VECCALC, 16896U, N);
        LocalTensor<float> tv(TPosition::VECCALC, 17024U, 16U);
        LocalTensor<float> broadcast(TPosition::VECCALC, 17152U, 64U);
        LocalTensor<bfloat16_t> result(TPosition::VECCALC, 17408U, elems);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        if (scaleLen == 1U) {
            DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
            DataCopyPad(scales, sg, sp, pad);
        } else {
            DataCopy(scales, sg, N);
        }
        DataCopyExtParams tp0{1U, static_cast<uint32_t>(R * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(tv, tg[row0], tp0, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const float chScalar = (scaleLen == 1U) ? scales.GetValue(0U) : 0.0f;
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Brcb(broadcast, tv, 1U, {1, 8}); PipeBarrier<PIPE_V>();
        WaitEvent(4U);
        DataCopyParams cp{static_cast<uint16_t>(planes), static_cast<uint16_t>(elems / 8U),
            static_cast<uint16_t>((m * N - elems) / 8U), 0U};
        DataCopy(sums, partials[row0 * N], cp);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t count = planes; count > 1U;) {
            const uint32_t upper = (count + 1U) / 2U;
            Add(sums, sums, sums[upper * elems], (count - upper) * elems);
            PipeBarrier<PIPE_V>(); count = upper;
        }
        Cast(values, sums, RoundMode::CAST_RINT, elems); PipeBarrier<PIPE_V>();
        if (scaleLen == 1U) { Muls(values, values, chScalar, elems); }
        else {
            BinaryRepeatParams p{1, 1, 1, 2, 2, 0};
            Mul(values, values, scales, N, static_cast<uint8_t>(R), p);
        }
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams tp{1, 1, 0, 2, 2, 1};
        Mul(values, values, broadcast, N, static_cast<uint8_t>(R), tp); PipeBarrier<PIPE_V>();
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Cast(result, values, RoundMode::CAST_RINT, elems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(og[row0 * N], result, elems);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void PostWhole(GlobalTensor<int32_t> partials,GM_ADDR scale,
        GM_ADDR tokens,GM_ADDR out,uint32_t m,uint32_t cores,uint32_t scaleLen)
    {
        const uint32_t elems=m*N,planes=cores*G;
        GlobalTensor<float> sg,tg;GlobalTensor<bfloat16_t> og;
        sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale),scaleLen);
        tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens),m);
        og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out),elems);
        LocalTensor<int32_t> sums(TPosition::VECCALC,0U,16384U);
        LocalTensor<float> values(TPosition::VECCALC,65536U,256U);
        LocalTensor<float> scales(TPosition::VECCALC,66560U,N);
        LocalTensor<float> tv(TPosition::VECCALC,66624U,16U);
        LocalTensor<float> broadcast(TPosition::VECCALC,66688U,128U);
        LocalTensor<bfloat16_t> result(TPosition::VECCALC,67200U,256U);
        // Wait for Pack's PIPE_V to finish before MTE2 overwrites UB[66560..]!
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        // Prefetch scale, tokens, and Brcb while AIC runs!
        if(scaleLen!=1U){DataCopy(scales,sg,N);}
        DataCopy(tv,tg,m);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const float chScalar = (scaleLen == 1U) ? sg.GetValue(0U) : 0.0f;
        SetVectorMask<uint64_t,MaskMode::NORMAL>(static_cast<uint64_t>(-1),static_cast<uint64_t>(-1));
        Brcb(broadcast,tv,static_cast<uint8_t>((m+7U)/8U),{1,8});PipeBarrier<PIPE_V>();
        WaitEvent(4U);
        DataCopy(sums,partials,planes*elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t count=planes;count>1U;){
            const uint32_t upper=(count+1U)/2U;
            Add(sums,sums,sums[upper*elems],(count-upper)*elems);
            PipeBarrier<PIPE_V>();count=upper;
        }
        Cast(values,sums,RoundMode::CAST_RINT,elems);PipeBarrier<PIPE_V>();
        if(scaleLen==1U){Muls(values,values,chScalar,elems);}
        else{
            BinaryRepeatParams cp{1,1,1,2,2,0};
            Mul(values,values,scales,N,static_cast<uint8_t>(m),cp);
        }
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams tp{1,1,0,2,2,1};
        Mul(values,values,broadcast,N,static_cast<uint8_t>(m),tp);PipeBarrier<PIPE_V>();
        Cast(result,values,RoundMode::CAST_RINT,elems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(og,result,elems);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void Post(GlobalTensor<int32_t> partials, GM_ADDR scale,
        GM_ADDR tokens, GM_ADDR out, uint32_t m, uint32_t cores, uint32_t scaleLen)
    {
        const uint32_t row = static_cast<uint32_t>(GetBlockIdx());
        if (row >= m) { return; }
        GlobalTensor<float> sg, tg;
        GlobalTensor<bfloat16_t> og;
        sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen);
        tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
        og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), m * N);
        LocalTensor<int32_t> sums(TPosition::VECCALC, 0U, 2048U);
        LocalTensor<float> values(TPosition::VECCALC, 8192U, N);
        LocalTensor<float> scales(TPosition::VECCALC, 8256U, N);
        LocalTensor<bfloat16_t> result(TPosition::VECCALC, 8320U, N);
        const uint32_t planes = cores * G;
        DataCopyParams cp{static_cast<uint16_t>(planes), 2U,
            static_cast<uint16_t>((m * N - N) / 8U), 0U};
        DataCopy(sums, partials[row * N], cp);
        if (scaleLen != 1U) { DataCopy(scales, sg, N); }
        const float token = tg.GetValue(row);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t count = planes; count > 1U;) {
            const uint32_t upper = (count + 1U) / 2U;
            Add(sums, sums, sums[upper * N], (count - upper) * N);
            PipeBarrier<PIPE_V>();
            count = upper;
        }
        Cast(values, sums, RoundMode::CAST_RINT, N);
        PipeBarrier<PIPE_V>();
        if (scaleLen == 1U) { Muls(values, values, sg.GetValue(0U), N); }
        else { Mul(values, values, scales, N); }
        PipeBarrier<PIPE_V>();
        Muls(values, values, token, N);
        PipeBarrier<PIPE_V>();
        Cast(result, values, RoundMode::CAST_RINT, N);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(og[row * N], result, N);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

public:
    __aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
        GM_ADDR out, GM_ADDR workspace, const QbmFastHeader& fh)
    {
        const uint32_t m = fh.m, k = fh.k, cores = fh.usedCoreNum;
        uint32_t core = static_cast<uint32_t>(GetBlockIdx());
        if ASCEND_IS_AIV { core /= static_cast<uint32_t>(GetTaskRation()); }
        const uint32_t countK = Min(OK, k - core * OK);
        const uint64_t aBytes = static_cast<uint64_t>(cores) * m * OK;
        GlobalTensor<int8_t> packed;
        GlobalTensor<int32_t> partials;
        packed.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workspace), aBytes);
        partials.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace + aBytes),
            static_cast<uint64_t>(cores) * G * m * N + 8U);
        if ASCEND_IS_AIC {
            GlobalTensor<int8_t> b;
            b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * N);
            b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            Compute(packed, b, partials, m, core, countK);
        }
        if ASCEND_IS_AIV {
            GlobalTensor<int8_t> a;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
            a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            Pack(a, packed, m, k, core, countK);
            NotifyEvent<PIPE_MTE3>(8U);
            if constexpr (ORIGINAL_K == 4096U) {
                const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
                if (bid < 4U) {
                    PostSlice4(partials, scale, tokens, out, m, cores, fh.scaleLen, bid);
                } else {
                    WaitEvent(4U);
                }
            } else {
                if (m == 16U && cores >= 2U && static_cast<uint64_t>(cores) * G * 64U * sizeof(int32_t) <= 16384U) {
                    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
                    if (bid < 4U) {
                        PostSlice4(partials, scale, tokens, out, m, cores, fh.scaleLen, bid);
                    } else {
                        WaitEvent(4U);
                    }
                } else if (m * N <= 256U && static_cast<uint64_t>(cores) * G * m * N * sizeof(int32_t) <= 65536U) {
                    if (static_cast<uint32_t>(GetBlockIdx()) == 0U) {
                        PostWhole(partials, scale, tokens, out, m, cores, fh.scaleLen);
                    } else {
                        WaitEvent(4U);
                    }
                } else {
                    WaitEvent(4U);
                    Post(partials, scale, tokens, out, m, cores, fh.scaleLen);
                }
            }
        }
    }
};
}
#endif
