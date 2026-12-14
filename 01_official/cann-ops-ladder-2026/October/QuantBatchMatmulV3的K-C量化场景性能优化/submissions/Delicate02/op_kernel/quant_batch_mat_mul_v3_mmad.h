#ifndef QUANT_BATCH_MAT_MUL_V3_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_MMAD_H

#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {

// Low-level backend. Defaults use individual L1 tiles; the short-K FF
// specialization groups N tiles and optionally prefetches a second L1 group.
// B_PREFILL requires K <= TK; its caller selects that algorithmic domain.
// Physical tiles fit in L0 for all four ND transpose combinations. GM strides
// remain independent of tile dimensions, including physical axes above 65535.
template <bool TRANS_A, bool TRANS_B, uint32_t L1_B_SLOTS = 1, bool B_PREFILL = false,
    bool B_ASYNC = false, bool L0B_DOUBLE = false, uint32_t C_SLOTS = 2,
    uint32_t C_N_TILES = 1, bool UNIT_FLAG = false>
class QuantBatchMatMulV3Mmad {
    using I8 = AscendC::GlobalTensor<int8_t>;
    using I32 = AscendC::GlobalTensor<int32_t>;
    static constexpr uint32_t TM = 32, TN = L0B_DOUBLE ? 128 : 256, TK = 256;
    static constexpr uint32_t B_SLOTS = L0B_DOUBLE ? 2 : 1;
    static_assert(C_SLOTS >= 2 && C_SLOTS <= 4 && C_SLOTS * TM * TN * C_N_TILES * 4 <= 128 * 1024,
        "Accumulator slots must fit L0C and event budget");
    static_assert(C_N_TILES == 1 || (C_N_TILES == 2 && B_PREFILL),
        "Grouped accumulator requires short K");
    static_assert(!L0B_DOUBLE || B_PREFILL, "Double L0B requires resident A and short K");
    static_assert(!UNIT_FLAG || B_PREFILL, "Unit flags require the short-K pipeline");
    static constexpr uint32_t L1_GROUPS = B_ASYNC ? 2 : 1;
    static_assert(L1_B_SLOTS > 0 && TM * TK + L1_GROUPS * L1_B_SLOTS * TN * TK <= 512 * 1024,
        "L1 operands must fit the physical buffer");
    static_assert(!B_PREFILL || (!TRANS_A && !TRANS_B), "Prefill requires FF short K");
    static_assert(!B_ASYNC || B_PREFILL, "Asynchronous groups require prefill");
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }

    __aicore__ inline void CopyNd(AscendC::LocalTensor<int8_t> dst, I8 src,
        uint32_t rows, uint32_t cols, uint32_t stride, uint32_t paddedRows)
    {
        AscendC::Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = cols;
        p.srcDValue = stride;
        p.dstNzC0Stride = paddedRows;
        p.dstNzNStride = 1;
        if (stride <= 65535U) {
            AscendC::DataCopy(dst, src, p);
        } else {
            p.nValue = 1;
            p.srcDValue = 0;
            for (uint32_t row = 0; row < rows; ++row) {
                AscendC::DataCopy(dst[row * 32U], src[static_cast<uint64_t>(row) * stride], p);
            }
        }
    }

public:
    // Pointers already refer to the origin of the requested submatrix.
    __aicore__ inline void Compute(I8 a, I8 b, I32 out, uint32_t m, uint32_t n,
        uint32_t k, uint32_t aStride, uint32_t bStride, uint32_t outStride,
        bool atomic = false)
    {
        using namespace AscendC;
        if constexpr (UNIT_FLAG) {
            // CANN 8.5 name for SetMMRowMajor: match Fixpipe NZ2ND order.
            SetMMLayoutTransform(true);
        }
        LocalTensor<int8_t> a1(TPosition::A1, 0, TM * TK);
        LocalTensor<int8_t> b1(TPosition::B1, TM * TK, L1_GROUPS * L1_B_SLOTS * TN * TK);
        LocalTensor<int8_t> a2(TPosition::A2, 0, TM * TK);
        LocalTensor<int8_t> bStorage(TPosition::B2, 0, B_SLOTS * TN * TK);
        LocalTensor<int32_t> cStorage(TPosition::CO1, 0, C_SLOTS * TM * TN * C_N_TILES);
        // Independent accumulators let FIX drain tile i while M computes i+1.
        if constexpr (!UNIT_FLAG) {
            for (uint32_t i = 0; i < C_SLOTS; ++i) {
                SetFlag<HardEvent::FIX_M>(static_cast<event_t>(i));
            }
        }
        if constexpr (L0B_DOUBLE || UNIT_FLAG) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            if constexpr (L0B_DOUBLE) { SetFlag<HardEvent::M_MTE1>(EVENT_ID5); }
        }
        if constexpr (B_ASYNC) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        }
        uint32_t outputTile = 0;
        for (uint32_t mi = 0; mi < m; mi += TM) {
            const uint32_t cm = Min(TM, m - mi);
            const uint32_t pm = Up(cm, 32);
            for (uint32_t ni = 0; ni < n; ni += TN) {
                const uint32_t l1K = B_PREFILL ? Up(Min(TK, k), 32) : TK;
                const uint32_t groupSlot = B_ASYNC ? (ni / (TN * L1_B_SLOTS) & 1U) : 0;
                auto bTile = b1[groupSlot * L1_B_SLOTS * TN * TK +
                    (ni / TN % L1_B_SLOTS) * TN * l1K];
                const uint32_t bSlot = L0B_DOUBLE ? outputTile % B_SLOTS : 0;
                auto b2 = bStorage[bSlot * TN * TK];
                const event_t bEvent = static_cast<event_t>(4 + bSlot);
                const uint32_t cPart = outputTile % C_N_TILES;
                const uint32_t slot = (outputTile++ / C_N_TILES) % C_SLOTS;
                const event_t cEvent = static_cast<event_t>(slot);
                auto cBase = cStorage[slot * TM * TN * C_N_TILES];
                auto c = cBase[cPart * Up(cm, 16) * TN];
                const uint32_t cn = Min(TN, n - ni);
                const uint32_t pn = Up(cn, 32);
                for (uint32_t ki = 0; ki < k; ki += TK) {
                    const uint32_t ck = Min(TK, k - ki);
                    const uint32_t pk = Up(ck, 32);
                    const uint64_t ao = TRANS_A ? static_cast<uint64_t>(ki) * aStride + mi :
                        static_cast<uint64_t>(mi) * aStride + ki;
                    const uint64_t bo = TRANS_B ? static_cast<uint64_t>(ni) * bStride + ki :
                        static_cast<uint64_t>(ki) * bStride + ni;
                    const bool loadA = k > TK || ni == 0;
                    // A fits in one K tile: retain it in L0A across the N sweep.
                    if (loadA) {
                        CopyNd(a1, a[ao], TRANS_A ? ck : cm, TRANS_A ? cm : ck,
                            aStride, TRANS_A ? pk : pm);
                    }
                    if constexpr (B_PREFILL) {
                        // Short-K specialization: one wide ND2NZ fills a group
                        // whose N subtiles retain the same L0B geometry.
                        if (ni / TN % L1_B_SLOTS == 0) {
                            if constexpr (B_ASYNC) {
                                if (ni == 0) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                    CopyNd(b1, b[bo], ck, Min(L1_B_SLOTS * TN, n), bStride, pk);
                                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                                }
                                const uint32_t nextN = ni + L1_B_SLOTS * TN;
                                if (nextN < n) {
                                    const uint32_t nextSlot = groupSlot ^ 1U;
                                    const event_t nextEvent = static_cast<event_t>(2 + nextSlot);
                                    WaitFlag<HardEvent::MTE1_MTE2>(nextEvent);
                                    CopyNd(b1[nextSlot * L1_B_SLOTS * TN * TK],
                                        b[bo + L1_B_SLOTS * TN], ck,
                                        Min(L1_B_SLOTS * TN, n - nextN), bStride, pk);
                                    SetFlag<HardEvent::MTE2_MTE1>(nextEvent);
                                }
                                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2 + groupSlot));
                            } else {
                                CopyNd(b1, b[bo], ck, Min(L1_B_SLOTS * TN, n - ni), bStride, pk);
                                PipeBarrier<PIPE_MTE2>();
                            }
                        }
                    } else {
                        CopyNd(bTile, b[bo], TRANS_B ? cn : ck, TRANS_B ? ck : cn,
                            bStride, TRANS_B ? pn : pk);
                    }
                    if constexpr (!B_ASYNC) {
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    }
                    if (loadA) {
                        if constexpr (TRANS_A) {
                            LoadData2dTransposeParams p{};
                            p.repeatTimes = pk / 32;
                            p.srcStride = 1;
                            p.dstGap = 0;
                            p.dstFracGap = pk / 32 - 1;
                            for (uint32_t row = 0; row < pm; row += 32) {
                                LoadDataWithTranspose(a2[row * pk], a1[row * pk], p);
                            }
                        } else {
                            LoadData2DParams p{};
                            p.repeatTimes = pk / 32;
                            p.srcStride = pm / 16;
                            for (uint32_t row = 0; row < cm; row += 16) {
                                LoadData(a2[row * pk], a1[row * 32], p);
                            }
                        }
                    }
                    if constexpr (L0B_DOUBLE || UNIT_FLAG) {
                        WaitFlag<HardEvent::M_MTE1>(bEvent);
                    }
                    if constexpr (TRANS_B) {
                        LoadData2DParams p{};
                        p.repeatTimes = pn / 16;
                        p.srcStride = 1;
                        for (uint32_t group = 0; group < pk / 32; ++group) {
                            LoadData(b2[group * pn * 32], bTile[group * pn * 32], p);
                        }
                    } else {
                        LoadData2dTransposeParams p{};
                        p.repeatTimes = pn / 32;
                        p.srcStride = pk / 32;
                        p.dstGap = 1;
                        p.dstFracGap = 0;
                        for (uint32_t group = 0; group < pk / 32; ++group) {
                            LoadDataWithTranspose(b2[group * pn * 32], bTile[group * 1024], p);
                        }
                    }
                    // L1 and L0 have separate consumers: both reuse edges matter.
                    if constexpr (B_ASYNC) {
                        if (ni / TN % L1_B_SLOTS + 1 == L1_B_SLOTS || ni + TN >= n) {
                            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2 + groupSlot));
                        }
                    } else {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    if constexpr (!UNIT_FLAG) {
                        if (ki == 0 && cPart == 0) { WaitFlag<HardEvent::FIX_M>(cEvent); }
                    }
                    MmadParams p{};
                    p.m = cm;
                    p.n = pn;
                    p.k = ck;
                    p.cmatrixInitVal = ki == 0;
                    if constexpr (UNIT_FLAG) {
                        // N subtiles own disjoint 512-byte units. Each subtile
                        // publishes after its final K accumulation, not only
                        // after the last N subtile of the writeback panel.
                        p.unitFlag = ki + TK >= k ? 0b11 : 0b10;
                    }
                    Mmad(c, a2, b2, p);
                    if (Up(cm, 16) * pn < 10U * 16U * 16U) {
                        PipeBarrier<PIPE_M>();
                    }
                    if constexpr (L0B_DOUBLE || UNIT_FLAG) {
                        SetFlag<HardEvent::M_MTE1>(bEvent);
                    } else {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                    if constexpr (B_PREFILL && !L0B_DOUBLE && !UNIT_FLAG) {
                        // Keep a scalar-visible Cube retirement point for the
                        // resident-L1 path. M_MTE1 alone failed validation when
                        // the intermediate GM copies were removed.
                        SetFlag<HardEvent::M_S>(EVENT_ID0);
                        WaitFlag<HardEvent::M_S>(EVENT_ID0);
                    }
                }
                if (cPart + 1 < C_N_TILES && ni + TN < n) { continue; }
                const uint32_t panelN = ni - cPart * TN;
                if constexpr (!UNIT_FLAG) {
                    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                }
                FixpipeParamsV220 p{};
                p.nSize = Min(C_N_TILES * TN, n - panelN);
                if constexpr (UNIT_FLAG) {
                    // Consume every unit produced by the INT8 MMAD, including
                    // the N tail padding. The caller provides a 32-aligned
                    // workspace row pitch; AIV reads only valid columns.
                    p.nSize = Up(p.nSize, 32);
                }
                p.mSize = cm;
                p.srcStride = Up(cm, 16);
                p.dstStride = outStride;
                p.quantPre = QuantMode_t::NoQuant;
                p.ndNum = 1;
                if constexpr (UNIT_FLAG) { p.unitFlag = 0b11; }
                if (atomic) { SetAtomicAdd<int32_t>(); }
                Fixpipe(out[static_cast<uint64_t>(mi) * outStride + panelN], cBase, p);
                if constexpr (!UNIT_FLAG) { SetFlag<HardEvent::FIX_M>(cEvent); }
                SetAtomicNone();
            }
        }
        if constexpr (UNIT_FLAG) {
            // Complete the Fixpipe stream before the caller publishes CUBE_READY
            // on PIPE_FIX. L0B/L1 ownership is drained separately below.
            PipeBarrier<PIPE_FIX>();
        } else {
            for (uint32_t i = 0; i < C_SLOTS; ++i) {
                WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(i));
            }
        }
        if constexpr (L0B_DOUBLE || UNIT_FLAG) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            if constexpr (L0B_DOUBLE) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); }
        }
        if constexpr (B_ASYNC) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        }
    }
};
} // namespace NsQuantBatchMatMulV3
#endif
