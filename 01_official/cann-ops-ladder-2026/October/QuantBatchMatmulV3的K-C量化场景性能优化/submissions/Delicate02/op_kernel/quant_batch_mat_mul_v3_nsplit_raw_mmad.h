#ifndef QBM_NSPLIT_RAW_MMAD_H
#define QBM_NSPLIT_RAW_MMAD_H
#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {
constexpr AscendC::IsResetLoad3dConfig QBM_NSPLIT_RAW_KEEP_LOAD3D_CONFIG = {false, false};

// Resource tiles reuse one A0 operand across two complete N regions.
// Resident A and streaming B retain their original L1 geometry.
template<uint32_t M, uint32_t N, uint32_t L1K, uint32_t K0, bool RESIDENT_A,
    uint32_t RESIDENT_K_CAP = 4U * L1K>
class QbmNSplitRawMmad {
    static constexpr uint32_t N0 = ((N / 2U + 31U) / 32U) * 32U;
    static constexpr uint32_t N1 = N - N0;
    static constexpr uint32_t SLAB = RESIDENT_A ? L1K / 2U : L1K;
    static constexpr uint32_t A_BYTES = RESIDENT_A ? M * RESIDENT_K_CAP : 2U * M * SLAB;
    static_assert(M % 32U == 0U && N % 32U == 0U && N1 >= 32U, "complete matrix regions");
    static_assert(SLAB >= K0 && SLAB % K0 == 0U, "complete A0 periods");
    static_assert(A_BYTES + 2U * N * SLAB <= 512U * 1024U, "L1 capacity");
    static_assert(2U * M * K0 <= 64U * 1024U && 2U * N0 * K0 <= 64U * 1024U, "operand capacity");
    static_assert(M * N * 4U <= 128U * 1024U, "accumulator capacity");

    __aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
        AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride)
    {
        using namespace AscendC;
        Nd2NzParams p{};
        p.ndNum = 1U; p.nValue = rows; p.dValue = cols; p.srcDValue = stride;
        p.dstNzC0Stride = rows; p.dstNzNStride = 1U;
        if (((rows >= 32U && stride >= 32768U) ||
             (rows >= 128U && stride >= 64U && stride <= 256U)) &&
            cols % 4U == 0U && stride % 4U == 0U) {
            GlobalTensor<float> carrier;
            carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
            p.dValue = cols / 4U; p.srcDValue = stride / 4U;
            DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
        } else {
            DataCopy(dst, src, p);
        }
    }

    template<uint32_t START, uint32_t WIDTH>
    __aicore__ inline void Consume(AscendC::LocalTensor<int8_t> a0,
        AscendC::LocalTensor<int8_t> b1, AscendC::LocalTensor<int8_t> b0,
        AscendC::LocalTensor<int32_t> c, uint32_t slot, uint32_t slabK, uint32_t inner, bool first)
    {
        using namespace AscendC;
        constexpr event_t ev = START == 0U ? EVENT_ID4 : EVENT_ID5;
        WaitFlag<HardEvent::M_MTE1>(ev);
        LoadData2dTransposeParams bp{};
        bp.repeatTimes = K0 / 32U; bp.srcStride = 1U;
        bp.dstGap = WIDTH / 16U - 1U; bp.dstFracGap = 0U;
        #pragma unroll
        for (uint32_t col = 0U; col < WIDTH; col += 32U) {
            LoadDataWithTranspose(b0[col * 32U],
                b1[slot * N * SLAB + (START + col) * slabK + inner * 32U], bp);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mp{};
        mp.m = M; mp.n = WIDTH; mp.k = K0;
        mp.cmatrixInitVal = first; mp.unitFlag = 0U;
        Mmad(c[START * M], a0, b0, mp);
        if constexpr (M * WIDTH < 10U * 256U) { PipeBarrier<PIPE_M>(); }
        SetFlag<HardEvent::M_MTE1>(ev);
    }

public:
    __aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
        AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
        uint32_t k, uint32_t aStride, uint32_t bStride, uint32_t outStride, bool atomic)
    {
        using namespace AscendC;
        SetMMLayoutTransform(false);
        LocalTensor<int8_t> a1(TPosition::A1, 0U, A_BYTES);
        LocalTensor<int8_t> b1(TPosition::B1, A_BYTES, 2U * N * SLAB);
        LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * M * K0);
        LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * N0 * K0);
        LocalTensor<int32_t> c(TPosition::CO1, 0U, M * N);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        const uint32_t firstK = k < SLAB ? k : SLAB;
        if constexpr (RESIDENT_A) { Copy(a1, a, M, k, aStride); }
        else { Copy(a1, a, M, firstK, aStride); }
        Copy(b1, b, firstK, N, bStride);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t ki = 0U, slab = 0U; ki < k; ki += SLAB, ++slab) {
            const uint32_t slot = slab & 1U;
            const uint32_t slabK = (k - ki) < SLAB ? (k - ki) : SLAB;
            if (ki + SLAB < k) {
                const uint32_t next = slot ^ 1U;
                const event_t ready = static_cast<event_t>(2U + next);
                const uint32_t nextK = (k - (ki + SLAB)) < SLAB ? (k - (ki + SLAB)) : SLAB;
                WaitFlag<HardEvent::MTE1_MTE2>(ready);
                if constexpr (!RESIDENT_A) {
                    Copy(a1[next * M * SLAB], a[ki + SLAB], M, nextK, aStride);
                }
                Copy(b1[next * N * SLAB], b[static_cast<uint64_t>(ki + SLAB) * bStride], nextK, N, bStride);
                SetFlag<HardEvent::MTE2_MTE1>(ready);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + slot));
            #pragma unroll
            for (uint32_t inner = 0U; inner < slabK; inner += K0) {
                const uint32_t operand = ((ki + inner) / K0) & 1U;
                const event_t aReady = static_cast<event_t>(6U + operand);
                WaitFlag<HardEvent::M_MTE1>(aReady);
                auto al = a2[operand * M * K0];
                LoadData3DParamsV2<int8_t> ap{};
                ap.l1H = 1U; ap.l1W = M; ap.channelSize = RESIDENT_A ? k : slabK;
                ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
                ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
                ap.mStartPt = 0U; ap.kStartPt = RESIDENT_A ? ki + inner : inner; ap.mExtension = M; ap.kExtension = K0;
                if (ki == 0U && inner == 0U) {
                    LoadData(al, a1[RESIDENT_A ? 0U : slot * M * SLAB], ap);
                } else {
                    LoadData<int8_t, QBM_NSPLIT_RAW_KEEP_LOAD3D_CONFIG>(al, a1[RESIDENT_A ? 0U : slot * M * SLAB], ap);
                }
                Consume<0U, N0>(al, b1, b2, c, slot, slabK, inner, ki == 0U && inner == 0U);
                Consume<N0, N1>(al, b1, b2[N0 * K0], c, slot, slabK, inner, ki == 0U && inner == 0U);
                // Both matrix consumers finish before this A0 slot may be reused.
                SetFlag<HardEvent::M_MTE1>(aReady);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + slot));
        }
        // A whole-matrix copy waits for both independently accumulated N regions.
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 fp{};
        fp.nSize = N; fp.mSize = M; fp.srcStride = M; fp.dstStride = outStride;
        fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
        if (atomic) { SetAtomicAdd<int32_t>(); } else { SetAtomicNone(); }
        Fixpipe(out, c, fp);
        SetAtomicNone();
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
        PipeBarrier<PIPE_FIX>();
    }
};
} // namespace NsQuantBatchMatMulV3
#endif
