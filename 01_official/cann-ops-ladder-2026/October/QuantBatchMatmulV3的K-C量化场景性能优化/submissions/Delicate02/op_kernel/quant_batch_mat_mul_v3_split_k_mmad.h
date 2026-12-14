#ifndef QUANT_BATCH_MAT_MUL_V3_SPLIT_K_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_SPLIT_K_MMAD_H

#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_nsplit_raw_mmad.h"

namespace NsQuantBatchMatMulV3 {

constexpr uint32_t QBM_SPLIT_PACK_STAGE_K = 1536U;
constexpr AscendC::IsResetLoad3dConfig QBM_RESOURCE_KEEP_LOAD3D_CONFIG = {false, false};

// One complete aligned output tile per split-K worker. Capacity-bounded K
// slabs and operands stream through two L1 and two L0 slots.
// All M rows share each B slab; no M-tile loop reloads B from GM.
template<bool TRANS_A = false, bool TRANS_B = false, uint32_t M_CAP = 128, uint32_t N_CAP = 128,
    bool SINGLE_COLUMN_B = false, bool PAD_A_NZ_PITCH = false, bool RESOURCE_TILES = false>
class QuantBatchMatMulV3SplitKMmad {
    static constexpr uint32_t MAX_M = M_CAP, MAX_N = N_CAP;
    static constexpr uint32_t L1_K = RESOURCE_TILES ?
        (M_CAP + N_CAP <= 128U ? 2048U : (M_CAP + N_CAP <= 256U ? 1024U : 512U)) :
        (M_CAP <= 32 && N_CAP <= 64 ? 2048 :
        ((M_CAP <= 32 && N_CAP <= 128) || (M_CAP == 128 && N_CAP == 128) ? 1024 : 512));
    static constexpr uint32_t AXIS_CAP = M_CAP > N_CAP ? M_CAP : N_CAP;
    static constexpr uint32_t L0_K = RESOURCE_TILES ?
        (AXIS_CAP <= 32U ? 1024U : (AXIS_CAP <= 64U ? 512U : (AXIS_CAP <= 128U ? 256U : 128U))) :
        (M_CAP <= 32 && N_CAP <= 32 ? 1024 :
        (M_CAP <= 32 && N_CAP <= 64 ? 512 :
        ((M_CAP <= 32 && N_CAP <= 128) || (M_CAP == 128 && N_CAP == 128) ? 256 : 128)));
    static_assert(2 * (MAX_M + MAX_N) * L1_K <= 512 * 1024, "L1 capacity");
    static_assert(2 * MAX_M * L0_K <= 64 * 1024 && 2 * MAX_N * L0_K <= 64 * 1024,
        "L0 operand capacity");
    static_assert(MAX_M * MAX_N * 4 <= 128 * 1024, "L0C capacity");

    static constexpr uint32_t STREAM_K = L1_K / 2U;
    static constexpr bool RESIDENT_A = MAX_M <= MAX_N;
    static constexpr uint32_t RESIDENT_MIN_AXIS = RESIDENT_A ? MAX_M : MAX_N;
    static constexpr uint32_t RESIDENT_MAX_AXIS = RESIDENT_A ? MAX_N : MAX_M;
    static constexpr uint32_t RESIDENT_STREAM_BYTES = 2U * RESIDENT_MAX_AXIS * STREAM_K;
    static constexpr uint32_t RAW_RESIDENT_K = RESIDENT_STREAM_BYTES < 512U * 1024U ?
        ((512U * 1024U - RESIDENT_STREAM_BYTES) / RESIDENT_MIN_AXIS) / STREAM_K * STREAM_K : 0U;
    static constexpr uint32_t RESIDENT_K_CAP = RAW_RESIDENT_K > 4096U ? 4096U : RAW_RESIDENT_K;
    static constexpr uint32_t RESIDENT_A_BYTES = RESIDENT_A ? MAX_M * RESIDENT_K_CAP : RESIDENT_STREAM_BYTES;
    static constexpr uint32_t RESIDENT_B_BYTES = RESIDENT_A ? RESIDENT_STREAM_BYTES : MAX_N * RESIDENT_K_CAP;
    static constexpr bool RESIDENT_FITS = MAX_M > 32U && MAX_N >= 64U &&
        RESIDENT_K_CAP >= 2U * STREAM_K &&
        RESIDENT_A_BYTES + RESIDENT_B_BYTES <= 512U * 1024U &&
        STREAM_K >= L0_K && (STREAM_K / L0_K) % 2U == 0U;

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Up(uint32_t a) { return (a + 31U) / 32U * 32U; }
    __aicore__ inline uint32_t APitch(uint32_t rows)
    {
        if constexpr(PAD_A_NZ_PITCH && !TRANS_A && !TRANS_B && M_CAP>32U){
            if(rows%64U==0U && Up(rows)+32U<=MAX_M){return Up(rows)+32U;}
        }
        return Up(rows);
    }

    __aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
        AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride,
        bool singleB = false)
    {
        AscendC::Nd2NzParams p{};
        p.ndNum = 1; p.nValue = rows; p.dValue = cols;
        p.srcDValue = rows == 1U ? 0U : stride;
        p.dstNzC0Stride = singleB ? 16U : (stride>=32768U ? APitch(rows) : Up(rows)); p.dstNzNStride = 1;
        if constexpr (!TRANS_A && !TRANS_B) {
            if (((RESOURCE_TILES && rows >= 32U && (stride >= 32768U || (stride >= 32U && stride <= 256U))) ||
                 (rows >= 128U && (stride >= 32768U || (stride >= 64U && stride <= 256U)))) &&
                cols % 4U == 0U && stride % 4U == 0U &&
                (reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 3ULL) == 0ULL) {
                AscendC::GlobalTensor<float> carrier;
                carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                    const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
                p.dValue = cols / 4U;
                p.srcDValue = rows == 1U ? 0U : stride / 4U;
                AscendC::DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
                return;
            }
            // The half carrier preserves all source bits. Non-1024B-aligned 256B/512B sectors
            // use a non-power-of-two packed pitch in the supported L1 layout.
            if (rows >= 128U && stride >= 512U && stride < 32768U &&
                stride % 256U == 0U && stride % 1024U != 0U &&
                cols % 2U == 0U) {
                AscendC::GlobalTensor<half> carrier;
                carrier.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
                    const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
                p.dValue = cols / 2U; p.srcDValue = stride / 2U;
                AscendC::DataCopy(dst.template ReinterpretCast<half>(),carrier,p);
                return;
            }
        }
        AscendC::DataCopy(dst, src, p);
    }

    __aicore__ inline void CopyStageB(AscendC::LocalTensor<int8_t> dst,
        AscendC::GlobalTensor<int8_t> src,uint32_t rows,uint32_t cols,
        uint32_t stride,bool singleB,bool nzStage)
    {
        if(!nzStage){Copy(dst,src,rows,cols,stride,singleB);return;}
        // Consecutive capacity-bounded NZ macros merge into the original L1 slab.
        const uint32_t macroK=cols<256U?256U:128U;
        for(uint32_t row=0U;row<rows;row+=macroK){
            const uint32_t count=Min(macroK,Up(rows)-row);
            AscendC::DataCopyParams cp{static_cast<uint16_t>(cols/32U),
                static_cast<uint16_t>(count),static_cast<uint16_t>(macroK-count),
                static_cast<uint16_t>(Up(rows)-count)};
            AscendC::DataCopy(dst[row*32U],src[static_cast<uint64_t>(row)*cols],cp);
        }
    }

public:
    __aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
        AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
        uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
        uint32_t outStride, bool deferStore = false, bool stagedPack = false, bool packedB = false,
        bool atomicStore = true, bool waitPaddedB = false,
        uint32_t bLoadCols = 0U, uint32_t storeCols = 0U, bool nzStageB = false,
        bool prefetchOriginalB = false, bool waitZero5 = false)
    {
        if constexpr (RESOURCE_TILES && !TRANS_A && !TRANS_B && !SINGLE_COLUMN_B &&
            MAX_M > 32U && MAX_N > 128U && MAX_M % 32U == 0U && MAX_N % 32U == 0U &&
            2U * MAX_M * (2U * L0_K) <= 64U * 1024U &&
            2U * ((MAX_N / 2U + 31U) / 32U * 32U) * (2U * L0_K) <= 64U * 1024U &&
            L1_K >= 2U * L0_K && L1_K % (2U * L0_K) == 0U) {
            if (m == MAX_M && n == MAX_N && k <= 131071U &&
                !deferStore && !stagedPack && !packedB && !waitPaddedB && !nzStageB &&
                bLoadCols == 0U && storeCols == 0U && !prefetchOriginalB && !waitZero5) {
                if constexpr (RESIDENT_FITS && RESIDENT_A && STREAM_K >= 2U * L0_K &&
                    STREAM_K % (2U * L0_K) == 0U) {
                    if (k >= 2U * STREAM_K && k <= RESIDENT_K_CAP && k % STREAM_K == 0U) {
                        QbmNSplitRawMmad<MAX_M, MAX_N, L1_K, 2U * L0_K, true, RESIDENT_K_CAP> engine;
                        engine.Compute(a, b, out, k, aStride, bStride, outStride, atomicStore);
                        return;
                    }
                }
                if (k >= 2U * L0_K && k % (2U * L0_K) == 0U) {
                    QbmNSplitRawMmad<MAX_M, MAX_N, L1_K, 2U * L0_K, false, RESIDENT_K_CAP> engine;
                    engine.Compute(a, b, out, k, aStride, bStride, outStride, atomicStore);
                    return;
                }
            }
        }
        if constexpr (RESOURCE_TILES && !TRANS_A && !TRANS_B && !SINGLE_COLUMN_B && RESIDENT_FITS && RESIDENT_A) {
            if (m == MAX_M && n == MAX_N && k >= 2U * STREAM_K && k <= RESIDENT_K_CAP &&
                k % STREAM_K == 0U &&
                !stagedPack && !packedB && !waitPaddedB && !nzStageB && bLoadCols == 0U && storeCols == 0U &&
                !prefetchOriginalB) {
                ComputeResident(a,b,out,k,aStride,bStride,outStride,deferStore,atomicStore,waitZero5);
                return;
            }
        }
        if constexpr (!TRANS_A && !TRANS_B && !SINGLE_COLUMN_B && (RESOURCE_TILES || (M_CAP == 128U && N_CAP == 128U))) {
            if (m == MAX_M && n == MAX_N && !stagedPack && !prefetchOriginalB && k >= L1_K && k % L1_K == 0U) {
                ComputeFull<true>(a,b,out,MAX_M,MAX_N,k,aStride,bStride,outStride,
                    deferStore,stagedPack,packedB,atomicStore,waitPaddedB,waitZero5);
                return;
            }
            if (m == MAX_M && n == MAX_N && !stagedPack && !prefetchOriginalB && k >= L0_K && k % L0_K == 0U) {
                ComputeFull<false>(a,b,out,MAX_M,MAX_N,k,aStride,bStride,outStride,
                    deferStore,stagedPack,packedB,atomicStore,waitPaddedB,waitZero5);
                return;
            }
        }
        ComputeGeneral(a,b,out,m,n,k,aStride,bStride,outStride,
            deferStore,stagedPack,packedB,atomicStore,waitPaddedB,bLoadCols,storeCols,nzStageB,prefetchOriginalB,waitZero5);
    }

    __aicore__ inline void ComputeGeneral(AscendC::GlobalTensor<int8_t> a,
        AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
        uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
        uint32_t outStride, bool deferStore = false, bool stagedPack = false, bool packedB = false,
        bool atomicStore = true, bool waitPaddedB = false, uint32_t bLoadCols = 0U,
        uint32_t storeCols = 0U, bool nzStageB = false, bool prefetchOriginalB = false, bool waitZero5 = false)
    {
        using namespace AscendC;
        SetMMLayoutTransform(false);
        const bool keepGeneralConfig = RESOURCE_TILES && !TRANS_A && !TRANS_B &&
            !SINGLE_COLUMN_B && M_CAP > 32U && !stagedPack && !packedB && !waitPaddedB && !nzStageB;
        if constexpr (RESOURCE_TILES && !TRANS_A && !TRANS_B && !SINGLE_COLUMN_B && M_CAP > 32U) {
            if (keepGeneralConfig) {
                const uint8_t zeroPad[4] = {0U, 0U, 0U, 0U};
                SetFmatrix(1U, static_cast<uint16_t>(APitch(m)), zeroPad, FmatrixMode::FMATRIX_LEFT);
                SetLoadDataPaddingValue<int8_t>(int8_t{0});
            }
        }
        const uint32_t bCols = bLoadCols == 0U ? n : bLoadCols;
        LocalTensor<int8_t> a1(TPosition::A1, 0, 2 * MAX_M * L1_K);
        LocalTensor<int8_t> b1(TPosition::B1, 2 * MAX_M * L1_K, 2 * MAX_N * L1_K);
        LocalTensor<int8_t> a2(TPosition::A2, 0, 2 * MAX_M * L0_K);
        LocalTensor<int8_t> b2(TPosition::B2, 0, 2 * MAX_N * L0_K);
        LocalTensor<int32_t> c(TPosition::CO1, 0, MAX_M * MAX_N);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        const uint32_t firstK = Min(L1_K, k);
        if (stagedPack && !packedB && !waitPaddedB && !prefetchOriginalB) {
            CopyStageB(b1, b, SINGLE_COLUMN_B ? 1U : (TRANS_B ? bCols : firstK),
                TRANS_B ? firstK : bCols, bStride, SINGLE_COLUMN_B, nzStageB);
            WaitEvent(8U);
            Copy(a1, a, TRANS_A ? firstK : m, TRANS_A ? m : firstK, aStride);
        } else {
            if (stagedPack) { WaitEvent(8U); }
            if (!prefetchOriginalB) { Copy(a1, a, TRANS_A ? firstK : m, TRANS_A ? m : firstK, aStride); }
            if (waitPaddedB) { WaitEvent(8U); }
            CopyStageB(b1, b, SINGLE_COLUMN_B ? 1U : (TRANS_B ? bCols : firstK),
                TRANS_B ? firstK : bCols, bStride, SINGLE_COLUMN_B, nzStageB);
            if (prefetchOriginalB) {
                // Whole-row producers publish packed A after filling all planes.
                WaitEvent(8U);
                Copy(a1, a, m, firstK, aStride);
            }
        }
        if (stagedPack && (Min(L1_K, k) == QBM_SPLIT_PACK_STAGE_K || Min(L1_K, k) == k)) {
            NotifyEvent<PIPE_MTE2>(6U);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        uint32_t operation = 0;
        for (uint32_t ki = 0, slab = 0; ki < k; ki += L1_K, ++slab) {
            const uint32_t slot = slab & 1U;
            const uint32_t slabK = Min(L1_K, k - ki);
            if (ki + L1_K < k) {
                const uint32_t next = slot ^ 1U;
                const event_t ev = static_cast<event_t>(2 + next);
                WaitFlag<HardEvent::MTE1_MTE2>(ev);
                const uint32_t nextK = Min(L1_K, k - ki - L1_K);
                const uint32_t nextStart = ki + L1_K;
                if (stagedPack && nextStart % QBM_SPLIT_PACK_STAGE_K == 0U) {
                    WaitEvent(static_cast<uint16_t>(8U + (nextStart / QBM_SPLIT_PACK_STAGE_K & 1U)));
                }
                Copy(a1[next * MAX_M * L1_K],
                    a[stagedPack && !TRANS_A ? static_cast<uint64_t>((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
                        m * QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K :
                        (TRANS_A ? static_cast<uint64_t>(nextStart) * aStride : nextStart)],
                    TRANS_A ? nextK : m, TRANS_A ? m : nextK, aStride);
                CopyStageB(b1[next * MAX_N * L1_K],
                    b[stagedPack && packedB ? (TRANS_B ?
                        static_cast<uint64_t>((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
                            n * QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K :
                        static_cast<uint64_t>(((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
                            QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K) * bStride) :
                        (TRANS_B ? nextStart : static_cast<uint64_t>(nextStart) * bStride)],
                    SINGLE_COLUMN_B ? 1U : (TRANS_B ? bCols : nextK), TRANS_B ? nextK : bCols,
                    bStride, SINGLE_COLUMN_B,nzStageB);
                if (stagedPack && ((nextStart + nextK) % QBM_SPLIT_PACK_STAGE_K == 0U || nextStart + nextK == k)) {
                    NotifyEvent<PIPE_MTE2>(static_cast<uint16_t>(6U + (nextStart / QBM_SPLIT_PACK_STAGE_K & 1U)));
                }
                SetFlag<HardEvent::MTE2_MTE1>(ev);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2 + slot));
            for (uint32_t inner = 0; inner < slabK; inner += L0_K, ++operation) {
                const uint32_t ck = Min(L0_K, slabK - inner);
                const uint32_t pk = Up(ck);
                const uint32_t operand = operation & 1U;
                const event_t ev = static_cast<event_t>(4 + operand);
                WaitFlag<HardEvent::M_MTE1>(ev);
                auto al = a2[operand * MAX_M * L0_K];
                auto bl = b2[operand * MAX_N * L0_K];
                if constexpr (TRANS_A) {
                    LoadData2dTransposeParams ap{};
                    ap.repeatTimes = pk / 32; ap.srcStride = 1;
                    ap.dstGap = 0; ap.dstFracGap = pk / 32 - 1;
                    for (uint32_t row = 0; row < m; row += 32) {
                        LoadDataWithTranspose(al[row * pk],
                            a1[slot * MAX_M * L1_K + row * Up(slabK) + inner * 32], ap);
                    }
                } else if constexpr (SINGLE_COLUMN_B || M_CAP > 32U) {
                    LoadData3DParamsV2<int8_t> ap{};
                    ap.l1H = 1U; ap.l1W = APitch(m); ap.channelSize = Up(slabK);
                    ap.strideH = 1U; ap.strideW = 1U;
                    ap.filterH = 1U; ap.filterW = 1U;
                    ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
                    ap.mStartPt = 0U; ap.kStartPt = inner;
                    ap.mExtension = (m + 15U) / 16U * 16U; ap.kExtension = pk;
                    if constexpr (RESOURCE_TILES && !TRANS_A && !TRANS_B && !SINGLE_COLUMN_B) {
                        if (keepGeneralConfig) {
                            LoadData<int8_t, QBM_RESOURCE_KEEP_LOAD3D_CONFIG>(
                                al, a1[slot * MAX_M * L1_K], ap);
                        } else {
                            LoadData(al, a1[slot * MAX_M * L1_K], ap);
                        }
                    } else {
                        LoadData(al, a1[slot * MAX_M * L1_K], ap);
                    }
                } else {
                    LoadData2DParams ap{};
                    ap.repeatTimes = pk / 32; ap.srcStride = Up(m) / 16;
                    for (uint32_t row = 0; row < m; row += 16) {
                        LoadData(al[row * pk], a1[slot * MAX_M * L1_K + inner * Up(m) + row * 32], ap);
                    }
                }
                if constexpr (TRANS_B) {
                    LoadData2DParams bp{};
                    bp.repeatTimes = (pk / 32) * (n / 16); bp.srcStride = 1;
                    LoadData(bl, b1[slot * MAX_N * L1_K + inner * n], bp);
                } else if (n == 16U) {
                    // Keep only the first 16 columns as contiguous K fractals.
                    // The other half of the first C0 is placed after the payload.
                    LoadData2dTransposeParams bp{};
                    bp.repeatTimes = pk / 32U; bp.srcStride = 1U;
                    bp.dstGap = 0U; bp.dstFracGap = pk / 32U - 1U;
                    LoadDataWithTranspose(bl,
                        b1[slot * MAX_N * L1_K + inner * 32U], bp);
                } else if (n < pk && n % 32U == 0U && pk % 32U == 0U) {
                    LoadData2dTransposeParams bp{};
                    bp.repeatTimes = pk / 32U; bp.srcStride = 1U;
                    bp.dstGap = n / 16U - 1U; bp.dstFracGap = 0U;
                    for (uint32_t col = 0U; col < n; col += 32U) {
                        LoadDataWithTranspose(bl[col * 32U],
                            b1[slot * MAX_N * L1_K + col * Up(slabK) + inner * 32U], bp);
                    }
                } else {
                    LoadData2dTransposeParams bp{};
                    bp.repeatTimes = n / 32; bp.srcStride = Up(slabK) / 32;
                    bp.dstGap = 1; bp.dstFracGap = 0;
                    for (uint32_t group = 0; group < pk / 32; ++group) {
                        LoadDataWithTranspose(bl[group * n * 32],
                            b1[slot * MAX_N * L1_K + (inner + group * 32) * 32], bp);
                    }
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp{};
                // Keep the matrix-mode L0A interpretation for a one-row GEMM;
                // Fixpipe emits only the requested valid M rows.
                mp.m = (m + 15U) / 16U * 16U; mp.n = n; mp.k = pk;
                mp.cmatrixInitVal = ki == 0 && inner == 0;
                mp.unitFlag = m % 16U == 0U ? (ki + inner + ck == k ? 3 : 2) : 0;
                Mmad(c, al, bl, mp);
                if (mp.m * mp.n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                SetFlag<HardEvent::M_MTE1>(ev);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2 + slot));
        }
        if (!deferStore) { Store(out, m, storeCols == 0U ? n : storeCols, outStride, atomicStore, waitZero5); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if (!deferStore) { PipeBarrier<PIPE_FIX>(); }
    }

    __aicore__ inline void ComputeResident(AscendC::GlobalTensor<int8_t> a,
        AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
        uint32_t k, uint32_t aStride, uint32_t bStride, uint32_t outStride,
        bool deferStore, bool atomicStore, bool waitZero5 = false)
    {
        using namespace AscendC;
        SetMMLayoutTransform(false);
        LocalTensor<int8_t> a1(TPosition::A1,0U,RESIDENT_A_BYTES);
        LocalTensor<int8_t> b1(TPosition::B1,RESIDENT_A_BYTES,RESIDENT_B_BYTES);
        LocalTensor<int8_t> a2(TPosition::A2,0U,2U*MAX_M*L0_K);
        LocalTensor<int8_t> b2(TPosition::B2,0U,2U*MAX_N*L0_K);
        LocalTensor<int32_t> c(TPosition::CO1,0U,MAX_M*MAX_N);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if constexpr (RESIDENT_A) {
            Copy(a1,a,MAX_M,k,aStride);
            Copy(b1,b,STREAM_K,MAX_N,bStride);
        } else {
            Copy(b1,b,k,MAX_N,bStride);
            Copy(a1,a,MAX_M,STREAM_K,aStride);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t ki=0U,slab=0U;ki<k;ki+=STREAM_K,++slab) {
            const uint32_t slot=slab&1U;
            if (ki+STREAM_K<k) {
                const uint32_t next=slot^1U;
                const event_t ev=static_cast<event_t>(2U+next);
                WaitFlag<HardEvent::MTE1_MTE2>(ev);
                if constexpr (RESIDENT_A) {
                    Copy(b1[next*MAX_N*STREAM_K],b[static_cast<uint64_t>(ki+STREAM_K)*bStride],
                        STREAM_K,MAX_N,bStride);
                } else {
                    Copy(a1[next*MAX_M*STREAM_K],a[ki+STREAM_K],MAX_M,STREAM_K,aStride);
                }
                SetFlag<HardEvent::MTE2_MTE1>(ev);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U+slot));
            #pragma unroll
            for (uint32_t inner=0U;inner<STREAM_K;inner+=L0_K) {
                const uint32_t operand=(inner/L0_K)&1U;
                const event_t ev=static_cast<event_t>(4U+operand);
                WaitFlag<HardEvent::M_MTE1>(ev);
                auto al=a2[operand*MAX_M*L0_K];
                auto bl=b2[operand*MAX_N*L0_K];
                LoadData3DParamsV2<int8_t> ap{};
                ap.l1H=1U;ap.l1W=MAX_M;ap.channelSize=RESIDENT_A?k:STREAM_K;
                ap.strideH=1U;ap.strideW=1U;ap.filterH=1U;ap.filterW=1U;
                ap.dilationFilterH=1U;ap.dilationFilterW=1U;
                ap.mStartPt=0U;ap.kStartPt=RESIDENT_A?ki+inner:inner;
                ap.mExtension=MAX_M;ap.kExtension=L0_K;
                if (ki==0U && inner==0U) {
                    LoadData(al,a1[RESIDENT_A?0U:slot*MAX_M*STREAM_K],ap);
                } else {
                    LoadData<int8_t,QBM_RESOURCE_KEEP_LOAD3D_CONFIG>(
                        al,a1[RESIDENT_A?0U:slot*MAX_M*STREAM_K],ap);
                }
                if constexpr (MAX_N<L0_K) {
                    LoadData2dTransposeParams bp{};
                    bp.repeatTimes=L0_K/32U;bp.srcStride=1U;
                    bp.dstGap=MAX_N/16U-1U;bp.dstFracGap=0U;
                    #pragma unroll
                    for (uint32_t col=0U;col<MAX_N;col+=32U) {
                        LoadDataWithTranspose(bl[col*32U],
                            b1[(RESIDENT_A?slot*MAX_N*STREAM_K:0U)+
                                col*(RESIDENT_A?STREAM_K:k)+(RESIDENT_A?inner:ki+inner)*32U],bp);
                    }
                } else {
                LoadData2dTransposeParams bp{};
                bp.repeatTimes=MAX_N/32U;bp.srcStride=(RESIDENT_A?STREAM_K:k)/32U;
                bp.dstGap=1U;bp.dstFracGap=0U;
                #pragma unroll
                for (uint32_t group=0U;group<L0_K/32U;++group) {
                    LoadDataWithTranspose(bl[group*MAX_N*32U],
                        b1[(RESIDENT_A?slot*MAX_N*STREAM_K:0U)+
                            ((RESIDENT_A?inner:ki+inner)+group*32U)*32U],bp);
                }
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp{};
                mp.m=MAX_M;mp.n=MAX_N;mp.k=L0_K;
                mp.cmatrixInitVal=ki==0U && inner==0U;
                mp.unitFlag=ki+inner+L0_K==k?3U:2U;
                Mmad(c,al,bl,mp);
                if (MAX_M*MAX_N<10U*256U) { PipeBarrier<PIPE_M>(); }
                SetFlag<HardEvent::M_MTE1>(ev);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U+slot));
        }
        if (!deferStore) { Store(out,MAX_M,MAX_N,outStride,atomicStore,waitZero5); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if (!deferStore) { PipeBarrier<PIPE_FIX>(); }
    }

    template<bool FULL_SLABS>
    __aicore__ inline void ComputeFull(AscendC::GlobalTensor<int8_t> a,
        AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
        uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
        uint32_t outStride, bool deferStore = false, bool stagedPack = false, bool packedB = false, bool atomicStore = true, bool waitPaddedB = false, bool waitZero5 = false)
    {
        using namespace AscendC;
        SetMMLayoutTransform(false);
        static_assert((L1_K / L0_K) % 2U == 0U, "full slab has even operand-slot period");
        const uint32_t firstChunkK = FULL_SLABS ? L1_K : Min(L1_K, k);
        LocalTensor<int8_t> a1(TPosition::A1, 0, 2 * MAX_M * L1_K);
        LocalTensor<int8_t> b1(TPosition::B1, 2 * MAX_M * L1_K, 2 * MAX_N * L1_K);
        LocalTensor<int8_t> a2(TPosition::A2, 0, 2 * MAX_M * L0_K);
        LocalTensor<int8_t> b2(TPosition::B2, 0, 2 * MAX_N * L0_K);
        LocalTensor<int32_t> c(TPosition::CO1, 0, MAX_M * MAX_N);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (stagedPack) { WaitEvent(8U); }
        Copy(a1, a, TRANS_A ? firstChunkK : m, TRANS_A ? m : firstChunkK, aStride);
        if (waitPaddedB) { WaitEvent(8U); }
        Copy(b1, b, SINGLE_COLUMN_B ? 1U : (TRANS_B ? n : firstChunkK),
            TRANS_B ? firstChunkK : n, bStride, SINGLE_COLUMN_B);
        if (stagedPack && (firstChunkK == QBM_SPLIT_PACK_STAGE_K || firstChunkK == k)) {
            NotifyEvent<PIPE_MTE2>(6U);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t ki = 0, slab = 0; ki < k; ki += L1_K, ++slab) {
            const uint32_t slot = slab & 1U;
            const uint32_t slabK = FULL_SLABS ? L1_K : Min(L1_K, k - ki);
            if (ki + L1_K < k) {
                const uint32_t next = slot ^ 1U;
                const event_t ev = static_cast<event_t>(2 + next);
                WaitFlag<HardEvent::MTE1_MTE2>(ev);
                const uint32_t nextK = FULL_SLABS ? L1_K : Min(L1_K, k - ki - L1_K);
                const uint32_t nextStart = ki + L1_K;
                if (stagedPack && nextStart % QBM_SPLIT_PACK_STAGE_K == 0U) {
                    WaitEvent(static_cast<uint16_t>(8U + (nextStart / QBM_SPLIT_PACK_STAGE_K & 1U)));
                }
                Copy(a1[next * MAX_M * L1_K],
                    a[stagedPack && !TRANS_A ? static_cast<uint64_t>((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
                        m * QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K :
                        (TRANS_A ? static_cast<uint64_t>(nextStart) * aStride : nextStart)],
                    TRANS_A ? nextK : m, TRANS_A ? m : nextK, aStride);
                Copy(b1[next * MAX_N * L1_K],
                    b[stagedPack && packedB ? (TRANS_B ?
                        static_cast<uint64_t>((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
                            n * QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K :
                        static_cast<uint64_t>(((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
                            QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K) * bStride) :
                        (TRANS_B ? nextStart : static_cast<uint64_t>(nextStart) * bStride)],
                    SINGLE_COLUMN_B ? 1U : (TRANS_B ? n : nextK), TRANS_B ? nextK : n,
                    bStride, SINGLE_COLUMN_B);
                if (stagedPack && ((nextStart + nextK) % QBM_SPLIT_PACK_STAGE_K == 0U || nextStart + nextK == k)) {
                    NotifyEvent<PIPE_MTE2>(static_cast<uint16_t>(6U + (nextStart / QBM_SPLIT_PACK_STAGE_K & 1U)));
                }
                SetFlag<HardEvent::MTE2_MTE1>(ev);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2 + slot));
            #pragma unroll
            for (uint32_t inner = 0; inner < (FULL_SLABS ? L1_K : slabK); inner += L0_K) {
                const uint32_t ck = FULL_SLABS ? L0_K : Min(L0_K, slabK - inner);
                const uint32_t pk = Up(ck);
                const uint32_t operand = (inner / L0_K) & 1U;
                const event_t ev = static_cast<event_t>(4 + operand);
                WaitFlag<HardEvent::M_MTE1>(ev);
                auto al = a2[operand * MAX_M * L0_K];
                auto bl = b2[operand * MAX_N * L0_K];
                if constexpr (TRANS_A) {
                    LoadData2dTransposeParams ap{};
                    ap.repeatTimes = pk / 32; ap.srcStride = 1;
                    ap.dstGap = 0; ap.dstFracGap = pk / 32 - 1;
                    for (uint32_t row = 0; row < m; row += 32) {
                        LoadDataWithTranspose(al[row * pk],
                            a1[slot * MAX_M * L1_K + row * Up(slabK) + inner * 32], ap);
                    }
                } else if constexpr (SINGLE_COLUMN_B || M_CAP > 32U) {
                    LoadData3DParamsV2<int8_t> ap{};
                    ap.l1H = 1U; ap.l1W = APitch(m); ap.channelSize = Up(slabK);
                    ap.strideH = 1U; ap.strideW = 1U;
                    ap.filterH = 1U; ap.filterW = 1U;
                    ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
                    ap.mStartPt = 0U; ap.kStartPt = inner;
                    ap.mExtension = (m + 15U) / 16U * 16U; ap.kExtension = pk;
                    if constexpr (RESOURCE_TILES && FULL_SLABS) {
                        if (ki == 0U && inner == 0U) {
                            LoadData(al, a1[slot * MAX_M * L1_K], ap);
                        } else {
                            LoadData<int8_t, QBM_RESOURCE_KEEP_LOAD3D_CONFIG>(
                                al, a1[slot * MAX_M * L1_K], ap);
                        }
                    } else {
                        LoadData(al, a1[slot * MAX_M * L1_K], ap);
                    }
                } else {
                    LoadData2DParams ap{};
                    ap.repeatTimes = pk / 32; ap.srcStride = Up(m) / 16;
                    for (uint32_t row = 0; row < m; row += 16) {
                        LoadData(al[row * pk], a1[slot * MAX_M * L1_K + inner * Up(m) + row * 32], ap);
                    }
                }
                if constexpr (TRANS_B) {
                    LoadData2DParams bp{};
                    bp.repeatTimes = (pk / 32) * (n / 16); bp.srcStride = 1;
                    LoadData(bl, b1[slot * MAX_N * L1_K + inner * n], bp);
                } else {
                    if constexpr (RESOURCE_TILES && FULL_SLABS && MAX_N < L0_K) {
                        LoadData2dTransposeParams bp{};
                        bp.repeatTimes=L0_K/32U;bp.srcStride=1U;
                        bp.dstGap=MAX_N/16U-1U;bp.dstFracGap=0U;
                        #pragma unroll
                        for (uint32_t col=0U;col<MAX_N;col+=32U) {
                            LoadDataWithTranspose(bl[col*32U],
                                b1[slot*MAX_N*L1_K+col*Up(slabK)+inner*32U],bp);
                        }
                    } else {
                    LoadData2dTransposeParams bp{};
                    bp.repeatTimes = n / 32; bp.srcStride = Up(slabK) / 32;
                    bp.dstGap = 1; bp.dstFracGap = 0;
                    for (uint32_t group = 0; group < pk / 32; ++group) {
                        LoadDataWithTranspose(bl[group * n * 32],
                            b1[slot * MAX_N * L1_K + (inner + group * 32) * 32], bp);
                    }
                    }
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mp{};
                // Keep the matrix-mode L0A interpretation for a one-row GEMM;
                // Fixpipe emits only the requested valid M rows.
                mp.m = (m + 15U) / 16U * 16U; mp.n = n; mp.k = pk;
                mp.cmatrixInitVal = ki == 0 && inner == 0;
                mp.unitFlag = m % 16U == 0U ? (ki + inner + ck == k ? 3 : 2) : 0;
                Mmad(c, al, bl, mp);
                if (mp.m * mp.n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
                SetFlag<HardEvent::M_MTE1>(ev);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2 + slot));
        }
        if (!deferStore) { Store(out, m, n, outStride, atomicStore, waitZero5); }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if (!deferStore) { PipeBarrier<PIPE_FIX>(); }
    }

    __aicore__ inline void Store(AscendC::GlobalTensor<int32_t> out,
        uint32_t m, uint32_t n, uint32_t outStride, bool atomic, bool waitZero5 = false)
    {
        using namespace AscendC;
        LocalTensor<int32_t> c(TPosition::CO1, 0, MAX_M * MAX_N);
        if (m % 16U != 0U) {
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        }
        FixpipeParamsV220 fp{};
        fp.nSize = n; fp.mSize = m; fp.srcStride = (m + 15U) / 16U * 16U;
        fp.dstStride = outStride; fp.ndNum = 1;
        fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = m % 16U == 0U ? 3 : 0;
        if (waitZero5) { WaitEvent(5U); }
        if (atomic) { SetAtomicAdd<int32_t>(); }
        else { SetAtomicNone(); }
        Fixpipe(out, c, fp);
        SetAtomicNone();
    }
};

} // namespace NsQuantBatchMatMulV3
#endif
