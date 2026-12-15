#ifndef GF2_POLY_WIDE_REDUCE_H
#define GF2_POLY_WIDE_REDUCE_H

#include "gf2_poly_tiling_data.h"

namespace NsGf2Poly {
using namespace AscendC;

template <bool Overlaps = true, bool FullRepeats = true, bool CompactScratch = false>
__aicore__ inline void XorWideVectors(LocalTensor<uint32_t> dest, LocalTensor<uint32_t> a,
                                  LocalTensor<uint32_t> b, LocalTensor<uint32_t> scratch, uint32_t count)
{
    auto out = dest.template ReinterpretCast<uint16_t>();
    auto left = a.template ReinterpretCast<uint16_t>();
    auto right = b.template ReinterpretCast<uint16_t>();
    auto aux = scratch.template ReinterpretCast<uint16_t>();
    // With an aliased output, And and Or both need the original input.
    static_assert(!CompactScratch || Overlaps);
    auto either = Overlaps && !CompactScratch ? aux[2U * count] : out;
    const auto repeats = static_cast<uint8_t>(count / 64U);
    if constexpr (FullRepeats) {
        And(aux, left, right, uint64_t{128}, repeats, BinaryRepeatParams());
        if constexpr (CompactScratch) {
            PipeBarrier<PIPE_V>();
        }
        Or(either, left, right, uint64_t{128}, repeats, BinaryRepeatParams());
    } else {
        And(aux, left, right, 2U * count);
        if constexpr (CompactScratch) {
            PipeBarrier<PIPE_V>();
        }
        Or(either, left, right, 2U * count);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (FullRepeats) {
        Sub(out.template ReinterpretCast<int16_t>(), either.template ReinterpretCast<int16_t>(),
            aux.template ReinterpretCast<int16_t>(), uint64_t{128}, repeats, BinaryRepeatParams());
    } else {
        Sub(out.template ReinterpretCast<int16_t>(), either.template ReinterpretCast<int16_t>(),
            aux.template ReinterpretCast<int16_t>(), 2U * count);
    }
    PipeBarrier<PIPE_V>();
}

template <uint32_t Width, bool Fused, uint32_t Rows, uint32_t Batch>
class WideMul;

template <uint32_t Rows, uint32_t Width, bool WideCompact>
class InPlaceWideFold;

struct SparseQuotientPlan {
    uint32_t terms;
    uint32_t count;
    uint32_t rounds;
};

struct GeometricPlan {
    uint32_t gap;
    uint32_t termPattern;
};

template <uint32_t Width, uint32_t Rows = WideReduceRows(Width), uint32_t BasisStride = 64U,
          bool PaddedEntries = false>
class WideReduce {
    template <uint32_t, bool, uint32_t, uint32_t>
    friend class WideMul;
    template <uint32_t, uint32_t, bool>
    friend class InPlaceWideFold;
    static_assert(!PaddedEntries || (Width == 16U && Rows == WideReduceRows(16U) && BasisStride == 64U));
    static constexpr uint32_t Words = Width / 4U;
    static constexpr bool ByteHorner = Width == 32U && Rows <= kHornerReduce256Rows;
    static constexpr uint32_t EntryWords = ByteHorner ? 32U : PositionalEntryWords(Width);
    static constexpr uint32_t EntryShift = ByteHorner ? 7U : Width == 4U ? 5U : Width == 8U ? 6U : 8U;
    static constexpr uint32_t Bits = Width == 32U && !ByteHorner ? 4U : 8U;
    static constexpr uint32_t Entries = 1U << Bits;
    static constexpr uint32_t Groups = Width == 32U && !ByteHorner ? Words : 1U;
    static constexpr uint32_t Digits = ByteHorner ? 4U : Width * 8U / Bits / Groups;
    static_assert(BasisStride >= Digits * Words);
    static constexpr uint32_t EntryStride = EntryWords + (PaddedEntries ? kReduce128PaddingWords : 0U);
    static constexpr uint32_t TableWords = Groups * Entries * EntryStride;
    static constexpr uint32_t TileWords = Rows * Words;
    static constexpr uint32_t WorkTiles = Width < 32U ? 10U : ByteHorner ? 14U : 7U;
    static constexpr bool PrefetchInput = Width == 8U || Width == 16U;
    static constexpr uint32_t MaxSparseTerms = 4U;
    static constexpr uint32_t MaxReciprocalTerms = 8U;

    struct ReciprocalPlan {
        uint64_t modulusTerms = 0U;
        uint64_t inverseTerms = 0U;
        uint32_t modulusCount = 0U;
        uint32_t inverseCount = 0U;
    };

    struct ShortGapPlan {
        uint32_t gap;
        uint32_t lowTerms;
        uint32_t spillBits;
        LocalTensor<uint32_t> correction;
    };

public:
    __aicore__ static inline void RunPrefetchedHornerTile(GM_ADDR input, GM_ADDR modulus, GM_ADDR output,
                                                         uint32_t begin, uint32_t end)
    {
        static_assert(ByteHorner && !PaddedEntries);
        constexpr uint32_t TableOffset = (3U + WorkTiles) * TileWords;
        constexpr uint32_t ArenaWords = TableOffset + TableWords + Groups * Bits * BasisStride;
        static_assert(ArenaWords * sizeof(uint32_t) <= WideReduceBytes(Width));
        static_assert(9U * TileWords + Rows <= TableOffset);
        static_assert(Rows + TableWords / 2U + 128U <= 4U * TileWords);
        static_assert(2U * Width % 32U == 0U);
        LocalTensor<uint8_t> arena(TPosition::VECCALC, 0U, ArenaWords * sizeof(uint32_t));
        auto source = arena.template ReinterpretCast<uint32_t>();
        auto result = source[2U * TileWords];
        auto work = source[3U * TileWords];
        auto table = source[TableOffset];
        auto basis = table[TableWords];

        const uint32_t count = end - begin;
        GlobalTensor<uint8_t> mod;
        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> y;
        mod.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        // Hold the coefficients in the future feedback table while input DMA fills the source.
        DataCopyPad(table.template ReinterpretCast<uint8_t>(), mod,
                    DataCopyExtParams{1, Width + 1U, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        LoadRows(source, t, begin, count);
        ClearInputTail<Rows>(source, count);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        auto coefficients = table.template ReinterpretCast<uint64_t>();
        const uint64_t low = coefficients.GetValue(0U);
        const uint32_t terms = static_cast<uint32_t>(low);
        uint64_t upper = low >> 16U;
        #pragma unroll
        for (uint32_t limb = 1U; limb < Width / 8U; ++limb) {
            upper |= coefficients.GetValue(limb);
        }
        if (upper == 0U && terms != 0U && __builtin_popcount(terms) <= MaxSparseTerms) {
            auto columns = source[2U * TileWords];
            result = columns[2U * TileWords];
            auto scratch = result[TileWords];
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            UnpackColumns<Rows, false>(columns, source);
            FoldSparse(columns, scratch, terms);
            PackColumns<Words>(result, columns);
        } else {
            const bool any = BuildBasis(table, basis);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            if (any) {
                // Keep vector table scratch clear of the scalar row-index seeds.
                BuildTable<true>(table, basis, work[Rows]);
            }
            BuildIndices<true>(work, basis[64U], count);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ReduceByteHorner<true>(source, result, work, table, basis, any, count);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(y[begin * Width], result.template ReinterpretCast<uint8_t>(),
                    DataCopyExtParams{1, count * Width, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool ReuseSparseOutput = false, bool BroadcastBasisBlock = false>
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR modulus, GM_ADDR output, uint32_t begin, uint32_t end,
                               uint32_t totalRows = 0U)
    {
        static_assert(!ReuseSparseOutput || Width == 8U);
        static_assert(!BroadcastBasisBlock || Width == 4U);
        pipe.InitBuffer(arena, PaddedEntries ? PaddedReduce128Bytes() : WideReduceBytes(Width));
        auto storage = arena.Get<uint32_t>();
        auto source = storage;
        auto result = storage[2U * TileWords];
        auto work = storage[3U * TileWords];
        auto table = work[WorkTiles * TileWords];
        auto basis = table[TableWords];

        GlobalTensor<uint8_t> polynomial;
        polynomial.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
        DataCopyPad(source.template ReinterpretCast<uint8_t>(), polynomial,
                    DataCopyExtParams{1, Width + 1U, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if constexpr (Width >= 8U) {
            auto limbs = source.template ReinterpretCast<uint64_t>();
            const uint64_t low = limbs.GetValue(0U);
            const uint32_t terms = static_cast<uint32_t>(low);
            uint64_t upper = low >> 16U;
            #pragma unroll
            for (uint32_t limb = 1U; limb < Width / 8U; ++limb) {
                upper |= limbs.GetValue(limb);
            }
            uint32_t remaining = terms;
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i) {
                remaining &= remaining - 1U;
            }
            if (upper == 0U && terms != 0U && remaining == 0U) {
                constexpr uint32_t SparseRows128 = 1024U;
                const uint32_t blockRows = end - begin;
                if constexpr (Width == 16U && PaddedEntries) {
                    // A compact quotient tile can cover blocks that need
                    // multiple tiles with the direct two-fold layout.
                    if (blockRows > SparseRows128 && blockRows <= 2048U) {
                        SparseQuotientPlan plan;
                        if (PlanSparseQuotient(limbs, plan)) {
                            DispatchReductionPlan(input, output, storage, begin, end, plan);
                            return;
                        }
                    }
                }
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                if (blockRows <= 128U) {
                    RunSparse<128U>(input, output, storage, begin, end, terms);
                } else if constexpr (ByteHorner) {
                    RunSparse<Rows>(input, output, storage, begin, end, terms);
                } else if (Width == 32U || blockRows <= 256U) {
                    RunSparse<256U>(input, output, storage, begin, end, terms);
                } else if constexpr (Width == 16U) {
                    RunSparse<SparseRows128>(input, output, storage, begin, end, terms);
                } else if constexpr (Width == 8U) {
                    constexpr uint32_t SmallRows = WideReduceRows(Width);
                    constexpr uint32_t LargeRows = 2U * SmallRows;
                    const uint32_t smallTiles = (blockRows + SmallRows - 1U) / SmallRows;
                    const uint32_t largeTiles = (blockRows + LargeRows - 1U) / LargeRows;
                    if constexpr (ReuseSparseOutput) {
                        constexpr uint32_t ReuseHighRows = 64U * 64U;
                        const bool indexed = (terms >> 8U) == 0U || __builtin_popcount(terms) > 2;
                        // Reuse the high columns when a single byte table covers the spill.
                        if (indexed && (terms >> 9U) == 0U && largeTiles > 2U && blockRows <= 2U * ReuseHighRows) {
                            RunTwoTileSparse64<ReuseHighRows>(input, output, storage, begin, end, terms);
                            return;
                        }
                    }
                    if (blockRows >= LargeRows && largeTiles * LargeRows <= smallTiles * SmallRows) {
                        // A higher-degree binomial or trinomial can fold the
                        // spill with a few shifts and avoid building a table.
                        if ((terms >> 8U) == 0U || __builtin_popcount(terms) > 2) {
                            RunLongSparse64<LargeRows, true>(input, output, storage, begin, end, terms);
                        } else {
                            RunLongSparse64<LargeRows, false>(input, output, storage, begin, end, terms);
                        }
                    } else {
                        RunSparse<SmallRows>(input, output, storage, begin, end, terms);
                    }
                }
                return;
            }
            if constexpr (Width == 8U || Width == 16U) {
                if (end - begin >= 1024U) {
                    if constexpr (Width == 8U || PaddedEntries) {
                        GeometricPlan geometric;
                        if (PlanGeometric(limbs, low, geometric)) {
                            DispatchReductionPlan(input, output, storage, begin, end, geometric);
                            return;
                        }
                        ReciprocalPlan reciprocal;
                        if (PlanReciprocal(limbs, reciprocal)) {
                            DispatchReductionPlan(input, output, storage, begin, end, reciprocal);
                            return;
                        }
                    }
                    SparseQuotientPlan plan;
                    if (upper != 0U && remaining == 0U && PlanSparseQuotient(limbs, plan)) {
                        DispatchReductionPlan(input, output, storage, begin, end, plan);
                        return;
                    }
                    if constexpr (Width == 8U) {
                        ShortGapPlan shortGap;
                        if (PlanShortGap(low, storage, shortGap)) {
                            DispatchReductionPlan<true, ReuseSparseOutput>(input, output, storage, begin, end, shortGap);
                            return;
                        }
                    }
                }
            }
            if constexpr (Width == 8U || PaddedEntries) {
                if ((terms != 0U || upper != 0U) && end - begin >= 2U * Rows) {
                    if constexpr (Width == 8U) {
                        constexpr uint32_t WindowBits = 13U;
                        constexpr uint32_t SmallTile = WideReduceRows(Width);
                        constexpr uint32_t TableAndMask = (Words << WindowBits) + 64U;
                        constexpr uint32_t WordsPerRow = 6U * Words + 2U;
                        constexpr uint32_t LargeTile =
                            ((WideReduceBytes(Width) / sizeof(uint32_t) - TableAndMask) / WordsPerRow) & ~63U;
                        const uint32_t rows = end - begin;
                        const uint32_t smallTiles = (rows + SmallTile - 1U) / SmallTile;
                        const uint32_t largeTiles = (rows + LargeTile - 1U) / LargeTile;
                        const uint32_t paddedSmall = smallTiles * SmallTile;
                        // A wider tile saves a transpose and writeback when the
                        // additional padded rows are small.
                        if (largeTiles < smallTiles && largeTiles * LargeTile <= paddedSmall + paddedSmall / 16U) {
                            RunWindows<LargeTile, WindowBits>(input, output, storage, begin, end);
                        } else {
                            RunWindows<SmallTile, WindowBits>(input, output, storage, begin, end);
                        }
                    } else {
                        constexpr uint32_t WindowRows = 832U;
                        constexpr uint32_t DenseTileRows = 2U * WindowRows;
                        constexpr uint32_t MinFilledRows = DenseTileRows - DenseTileRows / 8U;
                        const uint32_t blocks = GetBlockNum();
                        // Use one compact tile when the aligned split fits it on
                        // every core and most rows of the tile carry useful work.
                        if (totalRows >= MinFilledRows * blocks && totalRows <= DenseTileRows * blocks) {
                            RunShiftInWindows<DenseTileRows, 12U, true>(input, output, storage, begin, end);
                        } else if (end - begin > DenseTileRows && end - begin <= 2112U) {
                            RunShiftInWindows<2112U, 11U, true>(input, output, storage, begin, end);
                        } else {
                            RunShiftInWindows<WindowRows, 12U>(input, output, storage, begin, end);
                        }
                    }
                    return;
                }
            }
        }
        const bool any = BuildBasis<BroadcastBasisBlock>(source, basis);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> y;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        for (uint32_t row = begin; row < end; row += Rows) {
            const uint32_t remaining = end - row;
            const uint32_t count = remaining < Rows ? remaining : Rows;
            const bool prefetch = PrefetchInput && remaining > Rows;
            if (!PrefetchInput || row == begin) {
                LoadRows(source, t, row, count);
            }
            if (row == begin) {
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                if (any) {
                    if constexpr (BroadcastBasisBlock) {
                        static_assert((EntryWords << (Bits - 1U)) <= TileWords);
                        BuildTable<false, 128U * EntryWords, Bits, true>(table, basis, work[TileWords]);
                    } else {
                        BuildTable(table, basis, work);
                    }
                }
                BuildIndices(work, basis[64U], count);
            }
            if constexpr (PrefetchInput) {
                if (row != begin) {
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (Width == 32U) {
                ClearInputTail<Rows>(source, count);
            } else if constexpr (Width == 4U) {
                // Gather consumes complete vector repeats of row offsets.
                constexpr uint32_t RowsPerBlock = 32U / (2U * Width);
                const uint32_t loaded = (count + RowsPerBlock - 1U) & ~(RowsPerBlock - 1U);
                const uint32_t rounded = (count + 63U) & ~63U;
                if (loaded < rounded) {
                    Duplicate(source[2U * loaded].template ReinterpretCast<int32_t>(), 0, 2U * (rounded - loaded));
                    PipeBarrier<PIPE_V>();
                }
            }
            Compute(source, result, work, table, basis, any, count, prefetch);
            if constexpr (BroadcastBasisBlock) {
                if (!any) {
                    SetMaskNorm();
                    SetVectorMask<uint16_t>(uint64_t{128});
                }
            }
            if constexpr (PrefetchInput) {
                if (prefetch) {
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    const uint32_t next = remaining - Rows < Rows ? remaining - Rows : Rows;
                    LoadRows(source, t, row + Rows, next);
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * Width], result.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * Width, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            if constexpr (!PrefetchInput) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
        }
        if constexpr (PrefetchInput) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    template <uint32_t OutputWords, uint32_t InputRowsPerBlock, bool SeparateHighWord = false>
    __aicore__ static inline void PackInterleavedColumns(LocalTensor<uint32_t> result, LocalTensor<uint32_t> product,
                                                        LocalTensor<uint32_t> highWord = {})
    {
        constexpr uint32_t OutputRowsPerBlock = 8U / OutputWords;
        constexpr uint32_t RowsPerRepeat = 16U * OutputRowsPerBlock;
        constexpr uint32_t SecondRow =
            OutputRowsPerBlock == InputRowsPerBlock ? 8U * InputRowsPerBlock : OutputRowsPerBlock;
        static_assert(OutputRowsPerBlock == InputRowsPerBlock || 2U * OutputRowsPerBlock == InputRowsPerBlock);
        static_assert(Rows % RowsPerRepeat == 0U && Rows / RowsPerRepeat <= 255U);
        uint64_t input[16];
        uint64_t output[16];
        #pragma unroll
        for (uint32_t lane = 0; lane < 16U; ++lane) {
            const uint32_t limb = lane % OutputWords;
            const uint32_t physicalRow = 8U * (lane / OutputWords);
            if constexpr (SeparateHighWord) {
                static_assert(OutputWords == 4U);
                input[lane] = limb + 1U == OutputWords ? highWord[physicalRow].GetPhyAddr() :
                    product[limb * Rows + physicalRow].GetPhyAddr();
            } else {
                input[lane] = product[limb * Rows + physicalRow].GetPhyAddr();
            }
        }
        #pragma unroll
        for (uint32_t block = 0; block < 8U; ++block) {
            const uint32_t row = block * InputRowsPerBlock;
            output[2U * block] = result[row * OutputWords].GetPhyAddr();
            output[2U * block + 1U] = result[(row + SecondRow) * OutputWords].GetPhyAddr();
        }
        TransDataTo5HD<uint32_t>(output, input, TransDataTo5HDParams{
            false, false, static_cast<uint8_t>(Rows / RowsPerRepeat), 16U,
            static_cast<uint16_t>(2U * OutputRowsPerBlock)});
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Stride, bool InterleavedRows = false, bool SplitUpperQuarter = false,
              bool SplitLowerQuarter = false>
    __aicore__ static inline void PackColumns(LocalTensor<uint32_t> result, LocalTensor<uint32_t> product,
                                             LocalTensor<uint32_t> upper = {}, LocalTensor<uint32_t> lower = {})
    {
        static_assert(!(SplitUpperQuarter || SplitLowerQuarter) || (Width == 32U && Stride == 16U && !InterleavedRows));
        #pragma unroll
        for (uint32_t group = 0; group < Stride / 8U; ++group) {
            uint64_t input[16];
            uint64_t output[16];
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                auto column = product[(group * 8U + k) * Rows];
                if constexpr (SplitUpperQuarter) {
                    if (group == 1U && k >= 4U) {
                        column = upper[(k - 4U) * Rows];
                    }
                }
                if constexpr (SplitLowerQuarter) {
                    if (group == 0U && k < 4U) {
                        column = lower[k * Rows];
                    }
                }
                input[k] = column.GetPhyAddr();
                input[k + 8U] = column[8U].GetPhyAddr();
                // A 128-bit input block holds two rows. Unpack puts the
                // even rows in the first half of each transpose group.
                const uint32_t firstRow = InterleavedRows ? 2U * k : k;
                const uint32_t secondRow = InterleavedRows ? firstRow + 1U : k + 8U;
                output[2U * k] = result[firstRow * Stride + group * 8U].GetPhyAddr();
                output[2U * k + 1U] = result[secondRow * Stride + group * 8U].GetPhyAddr();
            }
            TransDataTo5HD<uint32_t>(output, input, TransDataTo5HDParams{
                false, false, static_cast<uint8_t>(Rows / 16U), static_cast<uint16_t>(2U * Stride), 2U});
        }
        PipeBarrier<PIPE_V>();
    }

    template <bool Vectorized = false, uint32_t VectorMinEntries = 8U>
    __aicore__ static inline uint32_t BuildSpillTable(uint32_t terms, LocalTensor<uint32_t> table,
                                                       LocalTensor<uint32_t> scratch = {})
    {
        static_assert(VectorMinEntries >= 8U && VectorMinEntries < kSpillSliceWords &&
                      (VectorMinEntries & (VectorMinEntries - 1U)) == 0U);
        uint32_t degree = 0U;
        for (uint32_t remaining = terms >> 1U; remaining != 0U; remaining >>= 1U) {
            ++degree;
        }
        // Each basis bit represents one of the top `degree` bits of the
        // high half. Fold only the part of its product that spills past m.
        for (uint32_t bit = 0U; bit < degree; ++bit) {
            const uint32_t overflow = (terms << bit) >> degree;
            uint32_t folded = 0U;
            for (uint32_t exponent = 0U; exponent < degree; ++exponent) {
                folded ^= (0U - ((overflow >> exponent) & 1U)) & (terms << exponent);
            }
            auto slice = table[(bit / 8U) * kSpillSliceWords];
            const uint32_t filled = 1U << (bit % 8U);
            if constexpr (Vectorized) {
                if (filled >= VectorMinEntries) {
                    if (filled == VectorMinEntries) {
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    }
                    ExtendXorTable(slice, scratch, scratch[kSpillSliceWords / 2U], filled, folded);
                    continue;
                }
            }
            if (filled == 1U) {
                slice.SetValue(0U, 0U);
            }
            for (uint32_t key = 0U; key < filled; ++key) {
                slice.SetValue(filled + key, slice.GetValue(key) ^ folded);
            }
        }
        return degree;
    }

    template <bool Indexed = false, bool ReuseFullMask = false, bool CompactScratch = false,
              bool ShareSpillScratch = false, bool SeparateHighHalf = false>
    __aicore__ static inline void FoldSparse(LocalTensor<uint32_t> product, LocalTensor<uint32_t> work,
                                             uint32_t terms, LocalTensor<uint32_t> table = {},
                                             uint32_t spillBits = 0U, LocalTensor<uint32_t> highHalf = {})
    {
        if (terms == 0U) {
            return;
        }
        constexpr uint32_t Span = TileWords;
        static_assert(!ShareSpillScratch || Indexed);
        auto high = SeparateHighHalf ? highHalf : product[Span];
        auto overflow = work[Span];
        auto spill = work[2U * Span];
        auto scratch = ShareSpillScratch ? spill : spill[Rows];
        if constexpr (!Indexed) {
            Duplicate(spill.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), Rows);
            PipeBarrier<PIPE_V>();
        }
        if ((terms & 1U) != 0U) {
            XorWideVectors<true, true, CompactScratch>(product, product, high, scratch, Span);
        }
        for (uint32_t bit = 1U; bit < 16U; ++bit) {
            if ((terms & (1U << bit)) != 0U) {
                if constexpr (ReuseFullMask) {
                    static_assert(Span % 64U == 0U);
                    ShiftLeft<uint32_t, false>(work, high, bit, uint64_t{64},
                        static_cast<uint8_t>(Span / 64U), UnaryRepeatParams());
                } else {
                    ShiftLeft(work, high, bit, Span);
                }
                if constexpr (!Indexed || Span > Rows) {
                    constexpr uint32_t CarrySpan = Indexed ? Span - Rows : Span;
                    if constexpr (ReuseFullMask) {
                        static_assert(CarrySpan % 64U == 0U);
                        ShiftRight<uint32_t, false>(overflow, high, 32U - bit, uint64_t{64},
                            static_cast<uint8_t>(CarrySpan / 64U), UnaryRepeatParams());
                    } else {
                        ShiftRight(overflow, high, 32U - bit, CarrySpan);
                    }
                }
                PipeBarrier<PIPE_V>();
                if constexpr (Span > Rows) {
                    // The lower bits are empty after the left shift, so
                    // inter-limb carry bits can be attached with OR.
                    auto upper = work[Rows].template ReinterpretCast<uint16_t>();
                    if constexpr (ReuseFullMask) {
                        Or<uint16_t, false>(upper, upper, overflow.template ReinterpretCast<uint16_t>(),
                            uint64_t{128}, static_cast<uint8_t>((Span - Rows) / 64U), BinaryRepeatParams());
                    } else {
                        Or(upper, upper, overflow.template ReinterpretCast<uint16_t>(), (Span - Rows) * 2U);
                    }
                    PipeBarrier<PIPE_V>();
                }
                XorWideVectors<true, true, CompactScratch>(product, product, work, scratch, Span);
                if constexpr (!Indexed) {
                    XorWideVectors<true, Rows % 64U == 0U>(spill, spill, overflow[Span - Rows], scratch, Rows);
                }
            }
        }
        if constexpr (Indexed) {
            if (spillBits != 0U) {
                FoldSpill(product, high[Span - Rows], work, table, spillBits);
            }
        } else {
            // With deg(p) < 16, a second fold is shorter than every supported m.
            if ((terms & 1U) != 0U) {
                XorWideVectors<true, Rows % 64U == 0U>(product, product, spill, scratch, Rows);
            }
            for (uint32_t bit = 1U; bit < 16U; ++bit) {
                if ((terms & (1U << bit)) != 0U) {
                    ShiftLeft(work, spill, bit, Rows);
                    PipeBarrier<PIPE_V>();
                    XorWideVectors<true, Rows % 64U == 0U>(product, product, work, scratch, Rows);
                }
            }
        }
    }

    template <bool BroadcastBasisBlock = false>
    __aicore__ static inline bool BuildBasis(LocalTensor<uint32_t> source, LocalTensor<uint32_t> basis)
    {
        if constexpr (Width >= 8U) {
            return BuildBasisWords(source.ReinterpretCast<uint64_t>(), basis.ReinterpretCast<uint64_t>());
        } else {
            return BuildBasisWords<BroadcastBasisBlock>(source, basis);
        }
    }

    template <bool BroadcastBasisBlock = false, typename T>
    __aicore__ static inline bool BuildBasisWords(LocalTensor<T> source, LocalTensor<T> basis)
    {
        constexpr uint32_t Limbs = Width / sizeof(T);
        constexpr uint32_t Stride = BasisStride * sizeof(uint32_t) / sizeof(T);
        constexpr uint32_t Top = 8U * sizeof(T) - 1U;
        T polynomial[Limbs];
        T current[Limbs];
        T any = 0;
        #pragma unroll
        for (uint32_t limb = 0; limb < Limbs; ++limb) {
            polynomial[limb] = source.GetValue(limb);
            current[limb] = polynomial[limb];
            any |= polynomial[limb];
        }
        if (any == 0) {
            return false;
        }
        // Position d, bit k contains x^(m+Bits*d+k) mod P.
        for (uint32_t group = 0; group < Groups; ++group) {
            for (uint32_t digit = 0; digit < Digits; ++digit) {
                #pragma unroll
                for (uint32_t bit = 0; bit < Bits; ++bit) {
                    #pragma unroll
                    for (uint32_t limb = 0; limb < Limbs; ++limb) {
                        const uint32_t index = (group * Bits + bit) * Stride + digit * Limbs + limb;
                        basis.SetValue(index, current[limb]);
                        if constexpr (BroadcastBasisBlock) {
                            static_assert(Width == 4U && Limbs == 1U && EntryWords == 2U * Digits);
                            basis.SetValue(index + Digits, current[limb]);
                        }
                    }
                    const T feedback = static_cast<T>(0) - (current[Limbs - 1U] >> Top);
                    #pragma unroll
                    for (uint32_t limb = Limbs - 1U; limb > 0U; --limb) {
                        current[limb] = (current[limb] << 1U | current[limb - 1U] >> Top) ^
                            (feedback & polynomial[limb]);
                    }
                    current[0] = (current[0] << 1U) ^ (feedback & polynomial[0]);
                }
            }
        }
        return true;
    }

    template <bool FixedIndices = false, uint32_t BroadcastOffset = 128U * EntryWords, uint32_t TableBits = Bits,
              bool BroadcastBasisBlock = false>
    __aicore__ static inline void BuildTable(LocalTensor<uint32_t> table, LocalTensor<uint32_t> basis,
                                             LocalTensor<uint32_t> scratch)
    {
        static_assert(TableBits == Bits || (Width == 8U && TableBits == 9U && Groups == 1U && !PaddedEntries));
        constexpr uint32_t TableEntries = 1U << TableBits;
        if constexpr (PaddedEntries) {
            BuildPaddedTable(table, basis, scratch);
            return;
        }
        if constexpr (Width == 32U && !ByteHorner) {
            BuildBlockTable(table, basis, scratch);
            return;
        }
        LocalTensor<uint32_t> broadcastOffsets;
        LocalTensor<uint32_t> broadcastBasis;
        if constexpr (EntryWords < 64U && !BroadcastBasisBlock) {
            constexpr uint32_t UsedBits = ByteHorner ? 5U : Width == 4U ? 2U : 4U;
            broadcastOffsets = scratch[BroadcastOffset];
            broadcastBasis = broadcastOffsets[64U];
            auto index = broadcastOffsets.template ReinterpretCast<int32_t>();
            if constexpr (FixedIndices) {
                FillHornerIndices<64U>(index);
            } else {
                CreateVecIndex(index, static_cast<int32_t>(0), 64U);
                PipeBarrier<PIPE_V>();
            }
            ShiftLeft(broadcastOffsets, broadcastOffsets, 32U - UsedBits, 64U);
            PipeBarrier<PIPE_V>();
            ShiftRight(broadcastOffsets, broadcastOffsets, 30U - UsedBits, 64U);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t group = 0; group < Groups; ++group) {
            auto segment = table[group * EntryWords * TableEntries];
            Duplicate(segment.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), EntryWords);
            PipeBarrier<PIPE_V>();
            for (uint32_t bit = 0; bit < TableBits; ++bit) {
                const uint32_t entries = EntryWords << bit;
                auto half = segment[entries];
                const auto mask = static_cast<uint64_t>(entries < 64U ? entries * 2U : 128U);
                const auto repeat = static_cast<uint8_t>((entries + 63U) / 64U);
                // In the word-broadcast path each basis block contains both copies of the positions.
                const BinaryRepeatParams broadcast{1U, 1U, BroadcastBasisBlock ? 0U : 1U, 8U, 8U, 0U};
                auto left = segment.template ReinterpretCast<uint16_t>();
                auto bitBasis = basis[(group * TableBits + bit) * BasisStride];
                if constexpr (EntryWords < 64U && !BroadcastBasisBlock) {
                    Gather(broadcastBasis, bitBasis, broadcastOffsets, 0U, 64U);
                    PipeBarrier<PIPE_V>();
                    bitBasis = broadcastBasis;
                }
                auto right = bitBasis.template ReinterpretCast<uint16_t>();
                And(scratch.ReinterpretCast<uint16_t>(), left, right, mask, repeat, broadcast);
                Or(half.template ReinterpretCast<uint16_t>(), left, right, mask, repeat, broadcast);
                PipeBarrier<PIPE_V>();
                Sub(half.template ReinterpretCast<int16_t>(), half.template ReinterpretCast<int16_t>(),
                    scratch.ReinterpretCast<int16_t>(), entries * 2U);
                PipeBarrier<PIPE_V>();
            }
        }
        Duplicate(basis.ReinterpretCast<int32_t>(), static_cast<int32_t>((TableEntries - 1U) << EntryShift), 64U);
        PipeBarrier<PIPE_V>();
    }

    template <bool FixedIndices = false>
    __aicore__ static inline void BuildIndices(LocalTensor<uint32_t> work, LocalTensor<uint32_t> lanePattern,
                                               uint32_t rows)
    {
        if constexpr (Width == 4U) {
            const uint32_t count = (rows + 63U) & ~63U;
            CreateVecIndex(work.template ReinterpretCast<int32_t>(), int32_t{0}, count);
            PipeBarrier<PIPE_V>();
            ShiftLeft(work, work, 3U, count);
            PipeBarrier<PIPE_V>();
            return;
        }
        if constexpr (Width == 32U) {
            const uint32_t indexCount = ByteHorner ? Rows : (rows + 63U) & ~63U;
            auto index = work.template ReinterpretCast<int32_t>();
            if constexpr (FixedIndices) {
                FillHornerIndices<Rows, 2U * Width>(index);
            } else {
                CreateVecIndex(index, static_cast<int32_t>(0), indexCount);
                PipeBarrier<PIPE_V>();
                ShiftLeft(work, work, 6U, indexCount);
                PipeBarrier<PIPE_V>();
            }
            return;
        }
        auto low = work.template ReinterpretCast<int32_t>();
        auto high = work[TileWords].template ReinterpretCast<int32_t>();
        auto lane = work[2U * TileWords];
        const uint32_t count = ((rows + 63U) & ~63U) * Words;
        CreateVecIndex(low, static_cast<int32_t>(0), count);
        PipeBarrier<PIPE_V>();
        if constexpr (Words > 1U) {
            constexpr uint32_t WordBits = Words == 2U ? 1U : Words == 4U ? 2U : 3U;
            ShiftLeft(lane, low.ReinterpretCast<uint32_t>(), 32U - WordBits, count);
            PipeBarrier<PIPE_V>();
            ShiftRight(lane, lane, 30U - WordBits, count);
        } else {
            Duplicate(lane.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), count);
        }
        Muls(low, low, static_cast<int32_t>(4), count);
        PipeBarrier<PIPE_V>();
        Sub(high, low, lane.template ReinterpretCast<int32_t>(), count);
        PipeBarrier<PIPE_V>();
        Muls(high, high, static_cast<int32_t>(2), count);
        PipeBarrier<PIPE_V>();
        if constexpr (Words > 1U) {
            auto pattern = lanePattern.template ReinterpretCast<uint16_t>();
            auto values = lane.template ReinterpretCast<uint16_t>();
            Or(pattern, values, values, 128U);
        }
        Add(low, high, lane.template ReinterpretCast<int32_t>(), count);
        Adds(high, high, static_cast<int32_t>(Width), count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void Compute(LocalTensor<uint32_t> input, LocalTensor<uint32_t> output,
                                           LocalTensor<uint32_t> work, LocalTensor<uint32_t> table,
                                           LocalTensor<uint32_t> mask, bool reduce, uint32_t rows, bool prefetch)
    {
        if constexpr (Width == 32U) {
            if constexpr (ByteHorner) {
                ReduceByteHorner(input, output, work, table, mask, reduce, rows);
            } else {
                ReduceBlocks(input, output, work, table, mask, reduce, rows);
            }
            return;
        }
        const uint32_t count = ((rows + 63U) & ~63U) * Words;
        Gather(output, input, work, 0U, count);
        if (reduce) {
            if constexpr (Width == 4U) {
                ReduceHighWords(input, output, work, mask[64U], work[2U * TileWords],
                                table, sizeof(uint32_t), sizeof(uint32_t), count);
            } else {
                ReduceHighWords<PrefetchInput>(
                    input, output, work[TileWords], mask[64U], work[2U * TileWords],
                    table, 0U, sizeof(uint32_t), count, prefetch);
            }
        } else if constexpr (PrefetchInput) {
            if (prefetch) {
                SetFlag<HardEvent::V_S>(EVENT_ID4);
            }
        }
    }

    __aicore__ static inline void ReduceColumns(LocalTensor<uint32_t> input, LocalTensor<uint32_t> output,
                                                 LocalTensor<uint32_t> low, LocalTensor<uint32_t> high,
                                                 LocalTensor<uint32_t> lane, LocalTensor<uint32_t> work,
                                                 LocalTensor<uint32_t> table, uint32_t rows)
    {
        const uint32_t count = ((rows + 63U) & ~63U) * Words;
        if constexpr (Words == 1U) {
            // Both columns use the same row order, so the complete
            // remainder can be assembled before the output gather.
            ReduceDigitBatch(input, input[Rows], lane, work, table, 0U, count);
            Gather(output, input, low, 0U, count);
        } else {
            Gather(output, input, low, 0U, count);
            ReduceHighWords(input, output, high, lane, work, table, Words * Rows * 4U, Rows * 4U, count);
        }
    }

private:
    template <uint32_t Count, uint32_t Step = 1U>
    __aicore__ static inline void FillHornerIndices(LocalTensor<int32_t> index)
    {
        static_assert(ByteHorner && Count >= 8U && Count % 8U == 0U);
        auto pairs = index.template ReinterpretCast<uint64_t>();
        #pragma unroll
        for (uint32_t pair = 0U; pair < 4U; ++pair) {
            const uint32_t first = 2U * pair * Step;
            pairs.SetValue(pair, first | (static_cast<uint64_t>(first + Step) << 32U));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Each step expands the completed prefix, with one barrier per doubling.
        #pragma unroll
        for (uint32_t filled = 8U; filled < Count; filled *= 2U) {
            const uint32_t remaining = Count - filled;
            Adds(index[filled], index, static_cast<int32_t>(filled * Step),
                 remaining < filled ? remaining : filled);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ static inline void LoadRows(LocalTensor<uint32_t> dst, GlobalTensor<uint8_t> src,
                                           uint32_t row, uint32_t count)
    {
        DataCopyPad(dst.template ReinterpretCast<uint8_t>(), src[row * 2U * Width],
                    DataCopyExtParams{1, count * 2U * Width, 0, 0, 0},
                    InputDmaPadding(count));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ static inline DataCopyPadExtParams<uint8_t> InputDmaPadding(uint32_t count)
    {
        if constexpr (Width == 4U) {
            const uint32_t bytes = 2U * Width * count;
            const auto padding = static_cast<uint8_t>(Align32(bytes) - bytes);
            return {padding != 0U, 0U, padding, 0U};
        }
        return {false, 0U, 0U, 0U};
    }

    template <uint32_t TileRows>
    __aicore__ static inline void ClearInputTail(LocalTensor<uint32_t> source, uint32_t count)
    {
        if (count < TileRows) {
            auto padding = source[count * 2U * Words].template ReinterpretCast<int32_t>();
            Duplicate(padding, static_cast<int32_t>(0), (TileRows - count) * 2U * Words);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ static inline void BuildPaddedTable(
        LocalTensor<uint32_t> table, LocalTensor<uint32_t> basis, LocalTensor<uint32_t> scratch)
    {
        constexpr uint8_t Stride = EntryStride / 8U;
        auto entries = table.template ReinterpretCast<uint16_t>();
        auto temporary = scratch.template ReinterpretCast<uint16_t>();
        Duplicate(table.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), EntryWords);
        PipeBarrier<PIPE_V>();
        for (uint32_t bit = 0; bit < Bits; ++bit) {
            const auto repeats = static_cast<uint8_t>(1U << bit);
            auto half = table[repeats * EntryStride].template ReinterpretCast<uint16_t>();
            auto bitBasis = basis[bit * BasisStride].template ReinterpretCast<uint16_t>();
            // The ninth datablock is padding. Each repeat updates only
            // the eight blocks carrying the sixteen position corrections.
            And(temporary, entries, bitBasis, uint64_t{128}, repeats,
                BinaryRepeatParams{1U, 1U, 1U, 8U, Stride, 0U});
            Or(half, entries, bitBasis, uint64_t{128}, repeats,
               BinaryRepeatParams{1U, 1U, 1U, Stride, Stride, 0U});
            PipeBarrier<PIPE_V>();
            auto right = half.template ReinterpretCast<int16_t>();
            Sub(right, right, temporary.template ReinterpretCast<int16_t>(), uint64_t{128}, repeats,
                BinaryRepeatParams{1U, 1U, 1U, Stride, Stride, 8U});
            PipeBarrier<PIPE_V>();
        }
        Duplicate(basis.template ReinterpretCast<int32_t>(), static_cast<int32_t>(Entries - 1U), 64U);
        PipeBarrier<PIPE_V>();
    }

    template <bool SeparateBases = false>
    __aicore__ static inline void ReduceHighWords(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, LocalTensor<uint32_t> high,
        LocalTensor<uint32_t> lane, LocalTensor<uint32_t> work, LocalTensor<uint32_t> table,
        uint32_t base, uint32_t stride, uint32_t count, bool prefetch = false)
    {
        // Gather directly into the index plane that uses an unshifted word.
        constexpr uint32_t WordPlane = PaddedEntries ? 0U : EntryShift == 8U ? 2U : 4U;
        auto word = work[WordPlane * count];
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            Gather(word, input, high, base + limb * stride, count);
            PipeBarrier<PIPE_V>();
            if constexpr (SeparateBases) {
                if (limb + 1U == Words && prefetch) {
                    // The remaining lookup and XORs only read the gathered word.
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                }
            }
            ReduceDigitBatch<SeparateBases>(output, word, lane, work, table, limb * 4U * Width, count);
        }
    }

    template <bool SeparateBases = false>
    __aicore__ static inline void ReduceDigitBatch(
        LocalTensor<uint32_t> output, LocalTensor<uint32_t> word, LocalTensor<uint32_t> lane,
        LocalTensor<uint32_t> work, LocalTensor<uint32_t> table, uint32_t base, uint32_t count)
    {
        auto correction = work[4U * count];
        auto bias = table[TableWords];
        // Put the two left summands first, so one vector XOR combines
        // both pairs after the table read.
        if constexpr (PaddedEntries) {
            ShiftRight(work[count], word, 16U, count);
            ShiftRight(work[2U * count], word, 8U, count);
            ShiftRight(work[3U * count], word, 24U, count);
        } else {
            ShiftLeft(work, word, EntryShift, count);
            ShiftRight(work[count], word, 16U - EntryShift, count);
            if constexpr (EntryShift != 8U) {
                ShiftRight(work[2U * count], word, 8U - EntryShift, count);
            }
            ShiftRight(work[3U * count], word, 24U - EntryShift, count);
        }
        PipeBarrier<PIPE_V>();
        auto digits = work.template ReinterpretCast<uint16_t>();
        And(digits, digits, bias.template ReinterpretCast<uint16_t>(), uint64_t{128},
            static_cast<uint8_t>(4U * count / 64U), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        if constexpr (PaddedEntries) {
            auto indices = work.template ReinterpretCast<int32_t>();
            Muls(indices, indices, static_cast<int32_t>(EntryStride * sizeof(uint32_t)), 4U * count);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Words > 1U) {
            Or(digits, digits, lane.template ReinterpretCast<uint16_t>(), uint64_t{128},
               static_cast<uint8_t>(4U * count / 64U), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
            PipeBarrier<PIPE_V>();
        }
        if constexpr (SeparateBases) {
            // Position biases are constant within each gather. Attach them
            // to the base address instead of writing them into the offsets.
            Gather(correction, table, work, base, count);
            Gather(correction[count], table, work[count], base + 2U * Width, count);
            Gather(correction[2U * count], table, work[2U * count], base + Width, count);
            Gather(correction[3U * count], table, work[3U * count], base + 3U * Width, count);
        } else {
            auto offsets = work.template ReinterpretCast<int32_t>();
            Adds(offsets[count], offsets[count], static_cast<int32_t>(2U * Width), count);
            Adds(offsets[2U * count], offsets[2U * count], static_cast<int32_t>(Width), count);
            Adds(offsets[3U * count], offsets[3U * count], static_cast<int32_t>(3U * Width), count);
            PipeBarrier<PIPE_V>();
            Gather(correction, table, work, base, 4U * count);
        }
        PipeBarrier<PIPE_V>();
        // Offsets are finished after the gather and can hold both pairs
        // and the two XOR temporaries.
        auto pairs = work;
        auto scratch = pairs[2U * count];
        XorWideVectors<false>(pairs, correction, correction[2U * count], scratch, 2U * count);
        XorWideVectors(pairs, pairs, pairs[count], scratch, count);
        XorWideVectors(output, output, pairs, scratch, count);
    }

    __aicore__ static inline void FoldSpill(LocalTensor<uint32_t> product, LocalTensor<uint32_t> high,
                                            LocalTensor<uint32_t> work, LocalTensor<uint32_t> table,
                                            uint32_t bits)
    {
        auto lowOffset = work;
        auto highOffset = work[Rows];
        auto low = work[2U * Rows];
        auto highCorrection = work[3U * Rows];
        auto scratch = work[4U * Rows];
        ShiftRight(lowOffset, high, 32U - bits, Rows);
        PipeBarrier<PIPE_V>();
        if (bits > 8U) {
            ShiftRight(highOffset, lowOffset, 8U, Rows);
            ShiftLeft(lowOffset, lowOffset, 24U, Rows);
            PipeBarrier<PIPE_V>();
            ShiftLeft(highOffset, highOffset, 2U, Rows);
            ShiftRight(lowOffset, lowOffset, 22U, Rows);
            PipeBarrier<PIPE_V>();
            Gather(highCorrection, table[kSpillSliceWords], highOffset, 0U, Rows);
        } else {
            ShiftLeft(lowOffset, lowOffset, 2U, Rows);
            PipeBarrier<PIPE_V>();
        }
        Gather(low, table, lowOffset, 0U, Rows);
        PipeBarrier<PIPE_V>();
        XorWideVectors(product, product, low, scratch, Rows);
        if (bits > 8U) {
            XorWideVectors(product, product, highCorrection, scratch, Rows);
        }
    }

    template <uint32_t TileRows>
    __aicore__ static inline void UnpackInterleaved64(LocalTensor<uint32_t> columns, LocalTensor<uint32_t> source)
    {
        static_assert(Width == 8U && TileRows % 32U == 0U && TileRows / 32U <= 255U);
        uint64_t input[16];
        uint64_t output[16];
        #pragma unroll
        for (uint32_t k = 0U; k < 8U; ++k) {
            // Each input block contains two 16-byte rows. Read alternating
            // blocks so the four row positions have contiguous columns.
            input[k] = source[16U * k].GetPhyAddr();
            input[k + 8U] = source[16U * k + 8U].GetPhyAddr();
            auto column = columns[(k % 4U) * TileRows + 8U * (k / 4U)];
            output[2U * k] = column.GetPhyAddr();
            output[2U * k + 1U] = column[16U].GetPhyAddr();
        }
        TransDataTo5HD<uint32_t>(output, input, TransDataTo5HDParams{
            false, false, static_cast<uint8_t>(TileRows / 32U), 4U, 16U});
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t TileRows, bool InterleavedRows = false>
    __aicore__ static inline void UnpackColumns(LocalTensor<uint32_t> columns, LocalTensor<uint32_t> source)
    {
        // Transpose each 32-byte block of a row into word columns.
        constexpr uint32_t InputWords = 2U * Words;
        #pragma unroll
        for (uint32_t part = 0; part < InputWords / 8U; ++part) {
            uint64_t input[16];
            uint64_t output[16];
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                const uint32_t firstRow = InterleavedRows ? 2U * k : k;
                const uint32_t secondRow = InterleavedRows ? firstRow + 1U : k + 8U;
                input[k] = source[InputWords * firstRow + 8U * part].GetPhyAddr();
                input[k + 8U] = source[InputWords * secondRow + 8U * part].GetPhyAddr();
                auto column = columns[(8U * part + k) * TileRows];
                output[2U * k] = column.GetPhyAddr();
                output[2U * k + 1U] = column[8U].GetPhyAddr();
            }
            TransDataTo5HD<uint32_t>(output, input, TransDataTo5HDParams{
                false, false, static_cast<uint8_t>(TileRows / 16U), 2U, 2U * InputWords});
        }
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t TileRows>
    __aicore__ static inline void BuildPackOffsets(LocalTensor<uint32_t> offsets, LocalTensor<uint32_t> scratch)
    {
        constexpr uint32_t Span = TileRows * Words;
        constexpr uint32_t WordBits = Width == 8U ? 1U : 2U;
        auto index = offsets.template ReinterpretCast<int32_t>();
        auto lane = scratch.template ReinterpretCast<int32_t>();
        CreateVecIndex(index, static_cast<int32_t>(0), Span);
        PipeBarrier<PIPE_V>();
        ShiftLeft(scratch, offsets, 32U - WordBits, Span);
        ShiftRight(offsets, offsets, WordBits, Span);
        PipeBarrier<PIPE_V>();
        ShiftRight(scratch, scratch, 32U - WordBits, Span);
        ShiftLeft(offsets, offsets, 2U, Span);
        PipeBarrier<PIPE_V>();
        Muls(lane, lane, static_cast<int32_t>(4U * TileRows), Span);
        PipeBarrier<PIPE_V>();
        Add(index, index, lane, Span);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline uint32_t ShiftPasses(uint32_t shift)
    {
        const uint32_t active = Words - shift / 32U;
        return shift % 32U == 0U ? 3U * active : 6U * active - 2U;
    }

    __aicore__ static inline uint32_t SparseTerm(SparseQuotientPlan plan, uint32_t index)
    {
        return (plan.terms >> (8U * index)) & 255U;
    }

    __aicore__ static inline bool PlanSparseQuotient(LocalTensor<uint64_t> polynomial, SparseQuotientPlan& plan)
    {
        constexpr uint32_t Degree = 8U * Width;
        plan.terms = 0U;
        plan.count = 0U;
        plan.rounds = 0U;
        uint32_t passes = 0U;
        for (uint32_t limb = 0; limb < Width / 8U; ++limb) {
            uint64_t value = polynomial.GetValue(limb);
            while (value != 0U) {
                if (plan.count == MaxSparseTerms) {
                    return false;
                }
                const uint32_t term = limb * 64U + static_cast<uint32_t>(__builtin_ctzll(value));
                plan.terms |= term << (8U * plan.count);
                ++plan.count;
                passes += ShiftPasses(term);
                value &= value - 1U;
            }
        }
        if (plan.count == 0U) {
            return false;
        }
        const uint32_t firstGap = Degree - SparseTerm(plan, plan.count - 1U);
        for (uint32_t scale = 1U; firstGap * scale < Degree; scale <<= 1U) {
            ++plan.rounds;
            passes += Words;
            for (uint32_t i = 0; i < plan.count; ++i) {
                const uint32_t shift = (Degree - SparseTerm(plan, i)) * scale;
                if (shift < Degree) {
                    passes += ShiftPasses(shift);
                }
            }
        }
        return passes <= Degree;
    }

    template <uint32_t TileRows, bool Right, bool CompactScratch = false>
    __aicore__ static inline void XorShiftedWords(LocalTensor<uint32_t> dest, LocalTensor<uint32_t> source,
                                                  LocalTensor<uint32_t> shifted, LocalTensor<uint32_t> scratch,
                                                  uint32_t shift)
    {
        const uint32_t wordOffset = (shift / 32U) * TileRows;
        const uint32_t bits = shift % 32U;
        const uint32_t count = TileRows * Words - wordOffset;
        auto from = source[Right ? wordOffset : 0U];
        auto to = dest[Right ? 0U : wordOffset];
        if (bits == 0U) {
            XorWideVectors<true, true, CompactScratch>(to, to, from, scratch, count);
            return;
        }
        if constexpr (Right) {
            ShiftRight(shifted, from, bits, count);
        } else {
            ShiftLeft(shifted, from, bits, count);
        }
        if (count > TileRows) {
            if constexpr (Right) {
                ShiftLeft(scratch, from[TileRows], 32U - bits, count - TileRows);
            } else {
                ShiftRight(scratch, from, 32U - bits, count - TileRows);
            }
        }
        PipeBarrier<PIPE_V>();
        if (count > TileRows) {
            auto join = shifted[Right ? 0U : TileRows].template ReinterpretCast<uint16_t>();
            Or(join, join, scratch.template ReinterpretCast<uint16_t>(), 2U * (count - TileRows));
            PipeBarrier<PIPE_V>();
        }
        XorWideVectors<true, true, CompactScratch>(to, to, shifted, scratch, count);
    }

    template <uint32_t TileRows, bool CompactScratch = false>
    __aicore__ static inline void ApplyReductionPlan(LocalTensor<uint32_t> low, LocalTensor<uint32_t> high,
                                                     LocalTensor<uint32_t> alternate, LocalTensor<uint32_t> shifted,
                                                     LocalTensor<uint32_t> scratch, SparseQuotientPlan plan)
    {
        constexpr uint32_t Degree = 8U * Width;
        constexpr uint32_t Span = TileRows * Words;
        auto quotient = high;
        // The reversed divisor is 1+C. Its inverse modulo x^m is the product
        // of (1+C^(2^i)), where Frobenius doubles all gaps at each round.
        for (uint32_t round = 0; round < plan.rounds; ++round) {
            auto dest = alternate.template ReinterpretCast<uint16_t>();
            auto from = quotient.template ReinterpretCast<uint16_t>();
            Or(dest, from, from, 2U * Span);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < plan.count; ++i) {
                const uint32_t shift = (Degree - SparseTerm(plan, i)) << round;
                if (shift < Degree) {
                    XorShiftedWords<TileRows, true, CompactScratch>(alternate, quotient, shifted, scratch, shift);
                }
            }
            auto previous = quotient;
            quotient = alternate;
            alternate = previous;
        }
        #pragma nounroll
        for (uint32_t i = 0; i < plan.count; ++i) {
            XorShiftedWords<TileRows, false, CompactScratch>(low, quotient, shifted, scratch, SparseTerm(plan, i));
        }
    }

    __aicore__ static inline uint32_t GetPackedTerm(uint64_t terms, uint32_t index)
    {
        return static_cast<uint32_t>((terms >> (8U * index)) & 255U);
    }

    __aicore__ static inline bool PlanReciprocal(LocalTensor<uint64_t> polynomial, ReciprocalPlan& plan)
    {
        constexpr uint32_t Degree = 8U * Width;
        uint32_t termCount = 0U;
        #pragma unroll
        for (uint32_t limb = 0U; limb < Width / 8U; ++limb) {
            termCount += static_cast<uint32_t>(__builtin_popcountll(polynomial.GetValue(limb)));
        }
        if (termCount == 0U || termCount > MaxReciprocalTerms) {
            return false;
        }
        uint32_t remainderPasses = 0U;
        for (uint32_t limb = 0U; limb < Width / 8U; ++limb) {
            uint64_t value = polynomial.GetValue(limb);
            while (value != 0U) {
                const uint32_t term = limb * 64U + static_cast<uint32_t>(__builtin_ctzll(value));
                plan.modulusTerms |= static_cast<uint64_t>(term) << (8U * plan.modulusCount);
                ++plan.modulusCount;
                remainderPasses += ShiftPasses(term);
                value &= value - 1U;
            }
        }
        if (remainderPasses >= Degree) {
            return false;
        }

        const uint32_t firstGap = Degree - GetPackedTerm(plan.modulusTerms, plan.modulusCount - 1U);
        uint32_t factoredPasses = remainderPasses;
        uint64_t inverseLow = 1U;
        uint64_t inverseHigh = 0U;
        // Multiply the Frobenius factors on the scalar pipe once for the block.
        for (uint32_t scale = 1U; firstGap * scale < Degree; scale <<= 1U) {
            uint64_t nextLow = inverseLow;
            uint64_t nextHigh = inverseHigh;
            factoredPasses += Words;
            for (uint32_t i = 0U; i < plan.modulusCount; ++i) {
                const uint32_t shift = (Degree - GetPackedTerm(plan.modulusTerms, i)) * scale;
                if (shift >= Degree) {
                    continue;
                }
                factoredPasses += ShiftPasses(shift);
                if (shift < 64U) {
                    nextLow ^= inverseLow << shift;
                    if constexpr (Width == 16U) {
                        nextHigh ^= (inverseHigh << shift) | (inverseLow >> (64U - shift));
                    }
                } else if constexpr (Width == 16U) {
                    nextHigh ^= inverseLow << (shift - 64U);
                }
            }
            inverseLow = nextLow;
            inverseHigh = nextHigh;
        }

        uint32_t directPasses = remainderPasses + Words;
        for (uint32_t limb = 0U; limb < Width / 8U; ++limb) {
            uint64_t value = limb == 0U ? inverseLow & ~1ULL : inverseHigh;
            while (value != 0U) {
                if (plan.inverseCount == MaxReciprocalTerms) {
                    return false;
                }
                const uint32_t shift = limb * 64U + static_cast<uint32_t>(__builtin_ctzll(value));
                plan.inverseTerms |= static_cast<uint64_t>(shift) << (8U * plan.inverseCount);
                ++plan.inverseCount;
                directPasses += ShiftPasses(shift);
                value &= value - 1U;
            }
        }
        const bool useFactored = plan.modulusCount <= MaxSparseTerms && factoredPasses <= directPasses;
        return directPasses <= Degree && !useFactored;
    }

    template <uint32_t TileRows, bool Compact>
    __aicore__ static inline void ApplyReductionPlan(LocalTensor<uint32_t> low, LocalTensor<uint32_t> high,
                                                     LocalTensor<uint32_t> quotient, LocalTensor<uint32_t> shifted,
                                                     LocalTensor<uint32_t> scratch, ReciprocalPlan plan)
    {
        constexpr uint32_t Span = TileRows * Words;
        auto copy = quotient.template ReinterpretCast<uint16_t>();
        auto input = high.template ReinterpretCast<uint16_t>();
        Or(copy, input, input, 2U * Span);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0U; i < plan.inverseCount; ++i) {
            XorShiftedWords<TileRows, true, Compact>(quotient, high, shifted, scratch,
                                                   GetPackedTerm(plan.inverseTerms, i));
        }
        for (uint32_t i = 0U; i < plan.modulusCount; ++i) {
            XorShiftedWords<TileRows, false, Compact>(low, quotient, shifted, scratch,
                                                    GetPackedTerm(plan.modulusTerms, i));
        }
    }

    __aicore__ static inline bool PlanShortGap(
        uint64_t polynomial, LocalTensor<uint32_t> storage, ShortGapPlan& plan)
    {
        static_assert(Width == 8U);
        constexpr uint64_t ShortMask = 0xffffU;
        constexpr uint32_t TableStart = WideReduceBytes(Width) / sizeof(uint32_t) - 2U * kSpillSliceWords;
        constexpr uint32_t ScratchStart = 5U * 4096U * Words;
        static_assert(ScratchStart + kSpillSliceWords / 2U + 64U <= TableStart);
        const uint32_t terms = static_cast<uint32_t>(polynomial & ShortMask);
        const uint64_t upper = polynomial & ~ShortMask;
        if (terms <= 1U || upper == 0U || (upper & (upper - 1U)) != 0U) {
            return false;
        }
        const auto gap = 64U - static_cast<uint32_t>(__builtin_ctzll(upper));
        if (gap > 8U || __builtin_popcount(terms) >= MaxSparseTerms) {
            return false;
        }
        const auto degree = 31U - static_cast<uint32_t>(__builtin_clz(terms));
        auto correction = storage[TableStart];
        auto scratch = storage[ScratchStart];
        auto broadcast = scratch[kSpillSliceWords / 2U];
        // Inverting the upper term maps the short spill back into the
        // same low bits. Multiplying that correction by the short divisor
        // has degree less than m, so no further quotient correction is needed.
        for (uint32_t bit = 0U; bit < degree; ++bit) {
            uint32_t value = (terms << bit) >> degree;
            for (uint32_t shift = gap; shift < degree; shift <<= 1U) {
                value ^= value >> shift;
            }
            auto slice = correction[(bit / 8U) * kSpillSliceWords];
            const uint32_t entries = 1U << (bit % 8U);
            if (entries == 1U) {
                slice.SetValue(0U, 0U);
            }
            if (entries < 8U) {
                for (uint32_t digit = 0U; digit < entries; ++digit) {
                    slice.SetValue(entries + digit, slice.GetValue(digit) ^ value);
                }
            } else {
                if (entries == 8U) {
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
                ExtendXorTable(slice, scratch, broadcast, entries, value);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        plan = {gap, terms, degree, correction};
        return true;
    }

    template <uint32_t TileRows, bool Compact>
    __aicore__ static inline void ApplyReductionPlan(
        LocalTensor<uint32_t> low, LocalTensor<uint32_t> quotient, LocalTensor<uint32_t> correction,
        LocalTensor<uint32_t> shifted, LocalTensor<uint32_t> scratch, ShortGapPlan plan)
    {
        static_assert(Width == 8U);
        constexpr uint32_t Span = TileRows * Words;
        auto upper = quotient[TileRows];
        if ((plan.gap & (plan.gap - 1U)) == 0U) {
            // A digit divides a word, so evaluate each word first and
            // broadcast its carry to the lower word in one instruction.
            for (uint32_t shift = plan.gap; shift < 32U; shift <<= 1U) {
                ShiftRight(shifted, quotient, shift, Span);
                PipeBarrier<PIPE_V>();
                XorWideVectors<true, true, Compact>(quotient, quotient, shifted, scratch, Span);
            }
            const uint32_t mask = (1U << plan.gap) - 1U;
            Duplicate(scratch.template ReinterpretCast<int32_t>(), static_cast<int32_t>(mask), 64U);
            PipeBarrier<PIPE_V>();
            And(shifted.template ReinterpretCast<uint16_t>(), upper.template ReinterpretCast<uint16_t>(),
                scratch.template ReinterpretCast<uint16_t>(), uint64_t{128},
                static_cast<uint8_t>(TileRows / 64U), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
            PipeBarrier<PIPE_V>();
            Muls(shifted.template ReinterpretCast<int32_t>(), shifted.template ReinterpretCast<int32_t>(),
                 static_cast<int32_t>(0xffffffffU / mask), TileRows);
            PipeBarrier<PIPE_V>();
            XorWideVectors<true, true, Compact>(quotient, quotient, shifted, scratch, TileRows);
        } else {
            for (uint32_t shift = plan.gap; shift < 64U; shift <<= 1U) {
                XorShiftedWords<TileRows, true, Compact>(quotient, quotient, shifted, scratch, shift);
            }
        }

        ShiftRight(shifted, upper, 32U - plan.spillBits, TileRows);
        PipeBarrier<PIPE_V>();
        if (plan.spillBits > 8U) {
            auto upperIndex = shifted[TileRows];
            ShiftRight(upperIndex, shifted, 8U, TileRows);
            ShiftLeft(shifted, shifted, 24U, TileRows);
            PipeBarrier<PIPE_V>();
            ShiftLeft(upperIndex, upperIndex, 2U, TileRows);
            ShiftRight(shifted, shifted, 22U, TileRows);
            PipeBarrier<PIPE_V>();
            Gather(correction[TileRows], plan.correction[kSpillSliceWords], upperIndex, 0U, TileRows);
        } else {
            ShiftLeft(shifted, shifted, 2U, TileRows);
            PipeBarrier<PIPE_V>();
        }
        Gather(correction, plan.correction, shifted, 0U, TileRows);
        PipeBarrier<PIPE_V>();
        XorWideVectors<true, true, Compact>(quotient, quotient, correction, scratch, TileRows);
        if (plan.spillBits > 8U) {
            XorWideVectors<true, true, Compact>(quotient, quotient, correction[TileRows], scratch, TileRows);
        }
        XorShiftedWords<TileRows, false, Compact>(low, quotient, shifted, scratch, 64U - plan.gap);
        for (uint32_t remaining = plan.lowTerms; remaining != 0U; remaining &= remaining - 1U) {
            const auto bit = static_cast<uint32_t>(__builtin_ctz(remaining));
            XorShiftedWords<TileRows, false, Compact>(low, quotient, shifted, scratch, bit);
        }
    }

    __aicore__ static inline bool PlanGeometric(LocalTensor<uint64_t> polynomial, uint64_t low,
                                                GeometricPlan& plan)
    {
        const uint32_t expectedWord = static_cast<uint32_t>(low);
        uint32_t gap;
        switch (expectedWord) {
            case 0xffffffffU: gap = 1U; break;
            case 0x55555555U: gap = 2U; break;
            case 0x11111111U: gap = 4U; break;
            case 0x01010101U: gap = 8U; break;
            case 0x00010001U: gap = 16U; break;
            default: return false;
        }
        const uint64_t expected = (static_cast<uint64_t>(expectedWord) << 32U) | expectedWord;
        if (low != expected) {
            return false;
        }
        if constexpr (Width == 16U) {
            if (polynomial.GetValue(1U) != expected) {
                return false;
            }
        }
        plan = {gap, expectedWord};
        return true;
    }

    template <uint32_t TileRows, bool Compact>
    __aicore__ static inline void ApplyReductionPlan(LocalTensor<uint32_t> low, LocalTensor<uint32_t> high,
                                                     LocalTensor<uint32_t> correction, LocalTensor<uint32_t> shifted,
                                                     LocalTensor<uint32_t> scratch, GeometricPlan plan)
    {
        constexpr uint32_t Span = TileRows * Words;
        // For P = 1 + x^s + ... + x^m, multiplication by 1+x^s shows that
        // x^(m+s) is one modulo P. The last digit repeats every s bits.
        XorShiftedWords<TileRows, true, Compact>(low, high, shifted, scratch, plan.gap);
        const uint32_t mask = (1U << plan.gap) - 1U;
        Duplicate(scratch.template ReinterpretCast<int32_t>(), static_cast<int32_t>(mask), 64U);
        PipeBarrier<PIPE_V>();
        And(shifted.template ReinterpretCast<uint16_t>(), high.template ReinterpretCast<uint16_t>(),
            scratch.template ReinterpretCast<uint16_t>(), uint64_t{128}, static_cast<uint8_t>(TileRows / 64U),
            BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        // Each copy of the digit occupies disjoint bits in the integer product.
        Muls(correction.template ReinterpretCast<int32_t>(), shifted.template ReinterpretCast<int32_t>(),
             static_cast<int32_t>(plan.termPattern), TileRows);
        PipeBarrier<PIPE_V>();
        auto first = correction.template ReinterpretCast<uint16_t>();
        #pragma unroll
        for (uint32_t word = 1U; word < Words; ++word) {
            Or(correction[word * TileRows].template ReinterpretCast<uint16_t>(), first, first, 2U * TileRows);
        }
        PipeBarrier<PIPE_V>();
        XorWideVectors<true, true, Compact>(low, low, correction, scratch, Span);
    }

    template <bool PadInput = false, bool StaggerPlanBanks = false, typename Plan>
    __aicore__ static inline void DispatchReductionPlan(GM_ADDR input, GM_ADDR output, LocalTensor<uint32_t> storage,
                                                  uint32_t begin, uint32_t end, Plan plan)
    {
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        if constexpr (Width == 8U) {
            // Each transpose consumes a whole number of hardware blocks.
            const uint32_t blockRows = end - begin;
            if (blockRows <= 2U * 1664U) {
                RunPlannedReduction<1664U, PadInput>(input, output, storage, begin, end, plan);
            } else if (blockRows <= 2U * 3328U) {
                RunPlannedReduction<3328U, PadInput>(input, output, storage, begin, end, plan);
            } else {
                RunPlannedReduction<4096U, PadInput, StaggerPlanBanks>(input, output, storage, begin, end, plan);
            }
        } else if constexpr (PaddedEntries) {
            constexpr uint32_t ShortRows = 1664U;
            constexpr uint32_t LongRows = 2048U;
            const uint32_t blockRows = end - begin;
            const uint32_t shortTiles = (blockRows + ShortRows - 1U) / ShortRows;
            const uint32_t longTiles = (blockRows + LongRows - 1U) / LongRows;
            if (shortTiles <= longTiles) {
                RunPlannedReduction<ShortRows>(input, output, storage, begin, end, plan);
            } else {
                RunPlannedReduction<LongRows>(input, output, storage, begin, end, plan);
            }
        } else {
            RunPlannedReduction<1280U>(input, output, storage, begin, end, plan);
        }
    }

    template <uint32_t TileRows, bool PadInput = false, bool StaggerPlanBanks = false, typename Plan>
    __aicore__ static inline void RunPlannedReduction(GM_ADDR input, GM_ADDR output, LocalTensor<uint32_t> storage,
                                                   uint32_t begin, uint32_t end, Plan plan)
    {
        constexpr uint32_t Span = TileRows * Words;
        constexpr uint32_t ArenaBytes = PaddedEntries ? PaddedReduce128Bytes() : WideReduceBytes(Width);
        constexpr uint32_t BankWords = StaggerPlanBanks ? 256U / sizeof(uint32_t) : 0U;
        constexpr uint32_t StorageWords = 5U * Span + 3U * BankWords;
        static_assert(StorageWords * sizeof(uint32_t) <= ArenaBytes);
        static_assert(TileRows % 64U == 0U && Span / 64U <= 255U);
        static_assert(Width == 8U || Width == 16U);
        static_assert(!StaggerPlanBanks || (Width == 8U && PadInput &&
            StorageWords + 2U * kSpillSliceWords <= ArenaBytes / sizeof(uint32_t)));
        auto scratch = storage[Span + BankWords];
        auto columns = storage[2U * (Span + BankWords)];
        auto alternate = columns[2U * Span + BankWords];
        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> y;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        for (uint32_t row = begin; row < end; row += TileRows) {
            const uint32_t remaining = end - row;
            const uint32_t count = remaining < TileRows ? remaining : TileRows;
            if constexpr (PadInput) {
                static_assert(Width == 8U);
                LoadFoldRows64(storage, t, row, count);
            } else {
                LoadRows(storage, t, row, count);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (PadInput) {
                ClearInputTail<TileRows>(storage, (count + 1U) & ~1U);
            }
            if constexpr (Width == 8U) {
                UnpackInterleaved64<TileRows>(columns, storage);
            } else {
                UnpackColumns<TileRows, true>(columns, storage);
            }
            ApplyReductionPlan<TileRows, true>(columns, columns[Span], alternate, storage, scratch, plan);
            WideReduce<Width, TileRows>::template PackInterleavedColumns<Width / 4U, 32U / Width>(storage, columns);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * Width], storage.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * Width, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    __aicore__ static inline void AdvanceWindowBasis(const uint32_t (&low)[Words], uint32_t (&power)[Words])
    {
        const uint32_t overflow = 0U - (power[Words - 1U] >> 31U);
        #pragma unroll
        for (uint32_t limb = Words - 1U; limb > 0U; --limb) {
            power[limb] = ((power[limb] << 1U) | (power[limb - 1U] >> 31U)) ^ (low[limb] & overflow);
        }
        power[0] = (power[0] << 1U) ^ (low[0] & overflow);
    }

    __aicore__ static inline void ExtendXorTable(LocalTensor<uint32_t> table, LocalTensor<uint32_t> scratch,
                                                 LocalTensor<uint32_t> broadcast, uint32_t half, uint32_t term)
    {
        Duplicate(broadcast.template ReinterpretCast<int32_t>(), static_cast<int32_t>(term), 64U);
        PipeBarrier<PIPE_V>();
        auto value = broadcast.template ReinterpretCast<uint16_t>();
        auto first = table.template ReinterpretCast<uint16_t>();
        auto second = table[half].template ReinterpretCast<uint16_t>();
        auto intersection = scratch.template ReinterpretCast<uint16_t>();
        const uint64_t mask = half < 64U ? 2U * half : 128U;
        const auto repeats = static_cast<uint8_t>(half < 64U ? 1U : half / 64U);
        const BinaryRepeatParams params{1U, 1U, 1U, 8U, 8U, 0U};
        And(intersection, first, value, mask, repeats, params);
        Or(second, first, value, mask, repeats, params);
        PipeBarrier<PIPE_V>();
        auto dest = second.template ReinterpretCast<int16_t>();
        Sub(dest, dest, intersection.template ReinterpretCast<int16_t>(), mask, repeats, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t WindowBits, uint32_t FirstBit = 0U>
    __aicore__ static inline void BuildWindowTable(const uint32_t (&low)[Words], LocalTensor<uint32_t> table,
                                                  LocalTensor<uint32_t> scratch, LocalTensor<uint32_t> broadcast)
    {
        constexpr uint32_t Keys = 1U << WindowBits;
        uint32_t power[Words];
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            power[limb] = low[limb];
            table.SetValue(limb * Keys, 0U);
        }
        for (uint32_t shift = 0; shift < FirstBit; ++shift) {
            AdvanceWindowBasis(low, power);
        }
        for (uint32_t bit = 0; bit < WindowBits; ++bit) {
            const uint32_t half = 1U << bit;
            if (half == 8U) {
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
            #pragma unroll
            for (uint32_t limb = 0; limb < Words; ++limb) {
                auto first = table[limb * Keys];
                auto second = first[half];
                if (half < 8U) {
                    for (uint32_t key = 0; key < half; ++key) {
                        second.SetValue(key, first.GetValue(key) ^ power[limb]);
                    }
                } else {
                    ExtendXorTable(first, scratch, broadcast, half, power[limb]);
                }
            }
            AdvanceWindowBasis(low, power);
        }
    }

    template <uint32_t WindowBits, uint32_t LeadingBits>
    __aicore__ static inline void BuildLeadingTable(LocalTensor<uint32_t> leading, LocalTensor<uint32_t> table,
                                                   LocalTensor<uint32_t> scratch, LocalTensor<uint32_t> mask)
    {
        constexpr uint32_t Keys = 1U << WindowBits;
        constexpr uint32_t LeadingKeys = 1U << LeadingBits;
        constexpr uint32_t LeadingSpan = LeadingKeys * Words;
        auto index = scratch[LeadingSpan];
        auto correction = scratch[2U * LeadingSpan];
        // Multiply the existing short-key entries by x^WindowBits and reduce their spill.
        ShiftRight(index, table[(Words - 1U) * Keys], 30U - WindowBits, LeadingKeys);
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            ShiftLeft(leading[limb * LeadingKeys], table[limb * Keys], WindowBits, LeadingKeys);
            if (limb + 1U < Words) {
                ShiftRight(scratch[limb * LeadingKeys], table[limb * Keys], 32U - WindowBits, LeadingKeys);
            }
        }
        PipeBarrier<PIPE_V>();
        auto key = index.template ReinterpretCast<uint16_t>();
        And(key, key, mask.template ReinterpretCast<uint16_t>(), uint64_t{128},
            static_cast<uint8_t>(LeadingKeys / 64U), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        auto upper = leading[LeadingKeys].template ReinterpretCast<uint16_t>();
        Or(upper, upper, scratch.template ReinterpretCast<uint16_t>(), 2U * (LeadingSpan - LeadingKeys));
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            Gather(correction[limb * LeadingKeys], table, index, limb * Keys * sizeof(uint32_t), LeadingKeys);
        }
        PipeBarrier<PIPE_V>();
        XorWideVectors(leading, leading, correction, scratch, LeadingSpan);
    }

    template <uint32_t WindowBits>
    __aicore__ static inline void BuildPackedWindowTable(const uint32_t (&polynomial)[Words],
                                                         LocalTensor<uint32_t> table, LocalTensor<uint32_t> scratch)
    {
        constexpr uint32_t WordBits = Width == 8U ? 1U : 2U;
        constexpr uint32_t BasisPitch = 8U;
        auto basis = scratch[(Words << WindowBits) / 2U];
        auto broadcast = basis[128U];
        auto offsets = broadcast[64U];
        uint32_t power[Words];
        #pragma unroll
        for (uint32_t word = 0; word < Words; ++word) {
            power[word] = polynomial[word];
            table.SetValue(word, 0U);
        }
        constexpr uint32_t SeedBits = 3U - WordBits;
        for (uint32_t bit = 0U; bit < WindowBits; ++bit) {
            if (bit < SeedBits) {
                const uint32_t words = Words << bit;
                for (uint32_t i = 0; i < words; ++i) {
                    table.SetValue(words + i, table.GetValue(i) ^ power[i % Words]);
                }
            } else {
                #pragma unroll
                for (uint32_t word = 0; word < Words; ++word) {
                    basis.SetValue(bit * BasisPitch + word, power[word]);
                }
            }
            AdvanceWindowBasis(polynomial, power);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        CreateVecIndex(offsets.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), 64U);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offsets, offsets, 32U - WordBits, 64U);
        PipeBarrier<PIPE_V>();
        ShiftRight(offsets, offsets, 30U - WordBits, 64U);
        PipeBarrier<PIPE_V>();
        for (uint32_t bit = SeedBits; bit < WindowBits; ++bit) {
            const uint32_t words = Words << bit;
            Gather(broadcast, basis, offsets, bit * BasisPitch * sizeof(uint32_t), 64U);
            PipeBarrier<PIPE_V>();
            const uint64_t mask = words < 64U ? 2U * words : 128U;
            const auto repeats = static_cast<uint8_t>(words < 64U ? 1U : words / 64U);
            const BinaryRepeatParams reuse{1U, 1U, 1U, 8U, 8U, 0U};
            auto seed = table.template ReinterpretCast<uint16_t>();
            auto upper = table[words].template ReinterpretCast<uint16_t>();
            auto toggle = broadcast.template ReinterpretCast<uint16_t>();
            auto both = scratch.template ReinterpretCast<uint16_t>();
            And(both, seed, toggle, mask, repeats, reuse);
            Or(upper, seed, toggle, mask, repeats, reuse);
            PipeBarrier<PIPE_V>();
            auto dest = upper.template ReinterpretCast<int16_t>();
            Sub(dest, dest, both.template ReinterpretCast<int16_t>(), mask, repeats, BinaryRepeatParams());
            PipeBarrier<PIPE_V>();
        }
    }

    template <uint32_t TileRows, uint32_t WindowBits, bool Packed = false>
    __aicore__ static inline void GatherWindow(LocalTensor<uint32_t> result, LocalTensor<uint32_t> table,
                                               LocalTensor<uint32_t> index, LocalTensor<uint32_t> mask)
    {
        auto key = index.template ReinterpretCast<uint16_t>();
        And(key, key, mask.template ReinterpretCast<uint16_t>(), uint64_t{128},
            static_cast<uint8_t>(TileRows / 64U), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            Gather(result[limb * TileRows], table, index, limb * (Packed ? 4U : (4U << WindowBits)), TileRows);
        }
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t TileRows, uint32_t WindowBits, uint32_t Digit,
              bool First = (Digit + 1U) * WindowBits >= Width * 8U, bool HasLeadingCorrection = false>
    __aicore__ static inline LocalTensor<uint32_t> ApplyWindow(
        LocalTensor<uint32_t> remainder, LocalTensor<uint32_t> shifted, LocalTensor<uint32_t> high,
        LocalTensor<uint32_t> carry, LocalTensor<uint32_t> index, LocalTensor<uint32_t> part,
        LocalTensor<uint32_t> mask, LocalTensor<uint32_t> table)
    {
        constexpr uint32_t Span = TileRows * Words;
        constexpr uint32_t Limb = Digit * WindowBits / 32U;
        constexpr uint32_t Shift = Digit * WindowBits % 32U;
        static_assert(!HasLeadingCorrection || First);
        constexpr bool CrossesWord = Shift + WindowBits > 32U && Limb + 1U < Words;
        auto word = high[Limb * TileRows];
        if constexpr (Shift < 2U) {
            ShiftLeft(index, word, 2U - Shift, TileRows);
        } else {
            ShiftRight(index, word, Shift - 2U, TileRows);
        }
        if constexpr (CrossesWord) {
            ShiftLeft(part, high[(Limb + 1U) * TileRows], 34U - Shift, TileRows);
        }
        if constexpr (!First) {
            // Compute both directions from the same remainder before overwriting it.
            ShiftRight(carry, remainder, 32U - WindowBits, Span - TileRows);
            ShiftRight(carry[Span - TileRows], remainder[Span - TileRows], 30U - WindowBits, TileRows);
            ShiftLeft(shifted, remainder, WindowBits, Span);
        }
        PipeBarrier<PIPE_V>();
        if constexpr (CrossesWord) {
            auto key = index.template ReinterpretCast<uint16_t>();
            Or(key, key, part.template ReinterpretCast<uint16_t>(), 2U * TileRows);
        }
        if constexpr (!First) {
            auto upper = shifted[TileRows].template ReinterpretCast<uint16_t>();
            Or(upper, upper, carry.template ReinterpretCast<uint16_t>(), 2U * (Span - TileRows));
            if constexpr (CrossesWord) {
                PipeBarrier<PIPE_V>();
            }
            XorWideVectors(index, index, carry[Span - TileRows], carry[Span], TileRows);
        } else if constexpr (CrossesWord) {
            PipeBarrier<PIPE_V>();
        }
        // Both the discarded high bits and the next input digit multiply x^m mod P.
        GatherWindow<TileRows, WindowBits>(remainder, table, index, mask);
        if constexpr (HasLeadingCorrection) {
            XorWideVectors(remainder, remainder, shifted, carry, Span);
        } else if constexpr (!First) {
            XorWideVectors(shifted, shifted, remainder, carry, Span);
        }
        auto next = First ? remainder : shifted;
        if constexpr (Digit != 0U) {
            auto free = First ? shifted : remainder;
            return ApplyWindow<TileRows, WindowBits, Digit - 1U>(next, free, high, carry, index, part, mask, table);
        }
        return next;
    }

    template <uint32_t TileRows, uint32_t WindowBits>
    __aicore__ static inline void PrepareInputWindows(LocalTensor<uint32_t> input, LocalTensor<uint32_t> windows,
                                                       LocalTensor<uint32_t> scratch, LocalTensor<uint32_t> mask)
    {
        constexpr uint32_t LastDigit = (Width * 8U - 1U) / WindowBits;
        #pragma unroll
        for (uint32_t digit = 1U; digit <= LastDigit; ++digit) {
            const uint32_t limb = digit * WindowBits / 32U;
            const uint32_t shift = digit * WindowBits % 32U;
            ShiftRight(windows[(digit - 1U) * TileRows], input[limb * TileRows], shift, TileRows);
            if (shift + WindowBits > 32U && limb + 1U < Words) {
                ShiftLeft(scratch[limb * TileRows], input[(limb + 1U) * TileRows], 32U - shift, TileRows);
            }
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t digit = 1U; digit <= LastDigit; ++digit) {
            const uint32_t limb = digit * WindowBits / 32U;
            const uint32_t shift = digit * WindowBits % 32U;
            if (shift + WindowBits > 32U && limb + 1U < Words) {
                auto value = windows[(digit - 1U) * TileRows].template ReinterpretCast<uint16_t>();
                Or(value, value, scratch[limb * TileRows].template ReinterpretCast<uint16_t>(), 2U * TileRows);
            }
        }
        PipeBarrier<PIPE_V>();
        auto values = windows.template ReinterpretCast<uint16_t>();
        auto first = input.template ReinterpretCast<uint16_t>();
        auto bits = mask.template ReinterpretCast<uint16_t>();
        const BinaryRepeatParams broadcast{1U, 1U, 1U, 8U, 8U, 0U};
        And(values, values, bits, uint64_t{128}, static_cast<uint8_t>(LastDigit * TileRows / 64U), broadcast);
        And(first, first, bits, uint64_t{128}, static_cast<uint8_t>(TileRows / 64U), broadcast);
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t TileRows, uint32_t WindowBits, uint32_t Digit, bool Compact>
    __aicore__ static inline LocalTensor<uint32_t> ShiftInWindow(
        LocalTensor<uint32_t> remainder, LocalTensor<uint32_t> shifted, LocalTensor<uint32_t> input,
        LocalTensor<uint32_t> windows, LocalTensor<uint32_t> carry, LocalTensor<uint32_t> index,
        LocalTensor<uint32_t> table, LocalTensor<uint32_t> keyMask, LocalTensor<uint32_t> digitMask)
    {
        constexpr uint32_t Span = TileRows * Words;
        constexpr uint32_t Start = Digit * WindowBits;
        constexpr uint32_t Remaining = Width * 8U - Start;
        constexpr uint32_t Bits = Remaining < WindowBits ? Remaining : WindowBits;
        constexpr uint32_t KeyShift = Width == 8U ? 3U : 4U;
        constexpr uint32_t Limb = Start / 32U;
        constexpr uint32_t Shift = Start % 32U;
        constexpr bool CrossesWord = Shift + Bits > 32U;

        if constexpr (Compact) {
            if constexpr (Shift != 0U) {
                ShiftRight(carry, input[Limb * TileRows], Shift, TileRows);
            }
            if constexpr (CrossesWord) {
                ShiftLeft(windows, input[(Limb + 1U) * TileRows], 32U - Shift, TileRows);
            }
            ShiftRight(carry[TileRows], remainder, 32U - Bits, Span - TileRows);
        } else {
            ShiftRight(carry, remainder, 32U - Bits, Span - TileRows);
        }
        ShiftLeft(shifted, remainder, Bits, Span);
        ShiftRight(index, remainder[Span - TileRows], 32U - KeyShift - Bits, TileRows);
        PipeBarrier<PIPE_V>();

        auto joined = shifted.template ReinterpretCast<uint16_t>();
        if constexpr (Compact) {
            auto digit = carry.template ReinterpretCast<uint16_t>();
            if constexpr (CrossesWord) {
                Or(digit, digit, windows.template ReinterpretCast<uint16_t>(), 2U * TileRows);
                PipeBarrier<PIPE_V>();
            }
            auto unmasked = Shift == 0U ? input[Limb * TileRows] : carry;
            And(digit, unmasked.template ReinterpretCast<uint16_t>(), digitMask.template ReinterpretCast<uint16_t>(),
                uint64_t{128}, static_cast<uint8_t>(TileRows / 64U), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
            PipeBarrier<PIPE_V>();
            Or(joined, joined, carry.template ReinterpretCast<uint16_t>(), 2U * Span);
        } else {
            auto digit = input;
            if constexpr (Digit != 0U) {
                digit = windows[(Digit - 1U) * TileRows];
            }
            auto upper = shifted[TileRows].template ReinterpretCast<uint16_t>();
            Or(joined, joined, digit.template ReinterpretCast<uint16_t>(), 2U * TileRows);
            Or(upper, upper, carry.template ReinterpretCast<uint16_t>(), 2U * (Span - TileRows));
        }

        GatherWindow<TileRows, WindowBits, true>(remainder, table, index, keyMask);
        if constexpr (Compact) {
            // Use one scratch plane by consuming the intersection before the OR.
            auto both = carry.template ReinterpretCast<uint16_t>();
            auto other = remainder.template ReinterpretCast<uint16_t>();
            And(both, joined, other, 2U * Span);
            PipeBarrier<PIPE_V>();
            Or(joined, joined, other, 2U * Span);
            PipeBarrier<PIPE_V>();
            auto value = joined.template ReinterpretCast<int16_t>();
            Sub(value, value, both.template ReinterpretCast<int16_t>(), 2U * Span);
            PipeBarrier<PIPE_V>();
        } else {
            XorWideVectors(shifted, shifted, remainder, carry, Span);
        }

        if constexpr (Digit != 0U) {
            return ShiftInWindow<TileRows, WindowBits, Digit - 1U, Compact>(
                shifted, remainder, input, windows, carry, index, table, keyMask, digitMask);
        }
        return shifted;
    }

    template <uint32_t TileRows, uint32_t WindowBits, bool Compact = false>
    __aicore__ static inline void RunShiftInWindows(GM_ADDR input, GM_ADDR output, LocalTensor<uint32_t> storage,
                                            uint32_t begin, uint32_t end)
    {
        static_assert(Width == 16U);
        constexpr uint32_t Span = TileRows * Words;
        constexpr uint32_t DataSpans = Compact ? 4U : 6U;
        constexpr uint32_t IndexPlanes = Compact ? 2U : 1U;
        constexpr uint32_t TableStart = DataSpans * Span + IndexPlanes * TileRows + 128U;
        constexpr uint32_t LastDigit = (Width * 8U - 1U) / WindowBits;
        constexpr uint32_t WindowsStart = TableStart + (Words << WindowBits);
        constexpr uint32_t ArenaBytes = PaddedEntries ? PaddedReduce128Bytes() : WideReduceBytes(Width);
        constexpr uint32_t WindowWords = Compact ? 0U : LastDigit * TileRows;
        static_assert((WindowsStart + WindowWords) * sizeof(uint32_t) <= ArenaBytes);
        static_assert((DataSpans - 2U) * Span >= (Words << (WindowBits - 1U)) + 256U);
        auto source = storage;
        auto columns = source[2U * Span];
        auto high = columns[Span];
        auto alternate = Compact ? source : high[Span];
        auto carry = Compact ? source[Span] : source;
        auto index = storage[DataSpans * Span];
        auto keyMask = index[IndexPlanes * TileRows];
        auto digitMask = keyMask[64U];
        auto table = storage[TableStart];
        auto windows = Compact ? index[TileRows] : storage[WindowsStart];

        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> y;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        uint32_t polynomial[Words];
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            polynomial[limb] = source.GetValue(limb);
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        const uint32_t first = end - begin < TileRows ? end - begin : TileRows;
        LoadRows(source, t, begin, first);
        BuildPackedWindowTable<WindowBits>(polynomial, table, columns);
        constexpr uint32_t Mask = (1U << WindowBits) - 1U;
        constexpr uint32_t KeyShift = 4U;
        Duplicate(keyMask.template ReinterpretCast<int32_t>(), static_cast<int32_t>(Mask << KeyShift), 64U);
        Duplicate(digitMask.template ReinterpretCast<int32_t>(), static_cast<int32_t>(Mask), 64U);

        for (uint32_t row = begin; row < end; row += TileRows) {
            const uint32_t remaining = end - row;
            const uint32_t count = remaining < TileRows ? remaining : TileRows;
            if (row != begin) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ClearInputTail<TileRows>(source, count);
            UnpackColumns<TileRows, true>(columns, source);
            if constexpr (!Compact) {
                PrepareInputWindows<TileRows, WindowBits>(columns, windows, source, digitMask);
            }
            // Start with the high half as the remainder and consume the low
            // half from high to low. Only the spill selects a table entry.
            auto reduced = ShiftInWindow<TileRows, WindowBits, LastDigit, Compact>(
                high, alternate, columns, windows, carry, index, table, keyMask, digitMask);
            WideReduce<Width, TileRows>::template PackInterleavedColumns<Words, 32U / Width>(columns, reduced);
            if (remaining > TileRows) {
                SetFlag<HardEvent::V_S>(EVENT_ID4);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * Width], columns.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * Width, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            if (remaining > TileRows) {
                // The packed output occupies the column buffer while the next input fills the source buffer.
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                const uint32_t next = remaining - TileRows < TileRows ? remaining - TileRows : TileRows;
                LoadRows(source, t, row + TileRows, next);
            }
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <uint32_t TileRows, uint32_t WindowBits>
    __aicore__ static inline void RunWindows(GM_ADDR input, GM_ADDR output, LocalTensor<uint32_t> storage,
                                            uint32_t begin, uint32_t end)
    {
        constexpr uint32_t Span = TileRows * Words;
        constexpr uint32_t LeadingBits = (Width * 8U) % WindowBits;
        constexpr bool CombineLeading = Width == 16U && LeadingBits == 8U;
        constexpr uint32_t LeadingTableWords = CombineLeading ? (Words << LeadingBits) : 0U;
        // The 64-bit transpose packs directly from the reduced columns.
        // Larger tiles give the unused offset plane back to the row buffers.
        constexpr bool Compact64 = Width == 8U && TileRows > WideReduceRows(Width);
        constexpr uint32_t IndexStart = (Compact64 ? 6U : 7U) * Span;
        constexpr uint32_t TableStart = IndexStart + 2U * TileRows + 64U;
        constexpr uint32_t ArenaBytes = PaddedEntries ? PaddedReduce128Bytes() : WideReduceBytes(Width);
        static_assert((TableStart + (Words << WindowBits) + LeadingTableWords) * sizeof(uint32_t) <= ArenaBytes);
        static_assert(2U * Span >= (1U << (WindowBits - 1U)));
        auto source = storage;
        auto columns = storage[2U * Span];
        auto carry = storage[4U * Span];
        auto offsets = storage[6U * Span];
        auto index = storage[IndexStart];
        auto part = index[TileRows];
        auto mask = part[TileRows];
        auto table = storage[TableStart];
        auto leadingTable = table[Words << WindowBits];

        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> y;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        uint32_t low[Words];
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            low[limb] = source.GetValue(limb);
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        const uint32_t first = end - begin < TileRows ? end - begin : TileRows;
        if constexpr (Width == 8U) {
            LoadFoldRows64(source, t, begin, first);
        } else {
            LoadRows(source, t, begin, first);
        }
        BuildWindowTable<WindowBits>(low, table, columns, mask);
        Duplicate(mask.template ReinterpretCast<int32_t>(), static_cast<int32_t>(((1U << WindowBits) - 1U) << 2U),
                  64U);
        if constexpr (CombineLeading) {
            static_assert(2U * Span >= 3U * LeadingTableWords);
            BuildLeadingTable<WindowBits, LeadingBits>(leadingTable, table, columns, mask);
        }
        if constexpr (Width != 8U) {
            BuildPackOffsets<TileRows>(offsets, carry);
        }
        auto remainder = source;
        auto correction = source[Span];
        constexpr uint32_t LastDigit = (Width * 8U - 1U) / WindowBits;
        for (uint32_t row = begin; row < end; row += TileRows) {
            const uint32_t remaining = end - row;
            const uint32_t count = remaining < TileRows ? remaining : TileRows;
            if (row != begin) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (Width == 8U) {
                // The DMA pads a partial two-row block. Clear the remaining
                // blocks before the fixed-size transpose reads them.
                ClearInputTail<TileRows>(source, (count + 1U) & ~1U);
                UnpackInterleaved64<TileRows>(columns, source);
            } else {
                UnpackColumns<TileRows>(columns, source);
            }
            auto high = columns[Span];
            LocalTensor<uint32_t> reduced;
            if constexpr (CombineLeading) {
                // Precompute x^WindowBits times the leading partial digit before combining it with the next digit.
                ShiftRight(index, high[Span - TileRows], 30U - LeadingBits, TileRows);
                PipeBarrier<PIPE_V>();
                GatherWindow<TileRows, LeadingBits>(correction, leadingTable, index, mask);
                reduced = ApplyWindow<TileRows, WindowBits, LastDigit - 1U, true, true>(
                    remainder, correction, high, carry, index, part, mask, table);
            } else {
                reduced = ApplyWindow<TileRows, WindowBits, LastDigit>(
                    remainder, correction, high, carry, index, part, mask, table);
            }
            XorWideVectors(reduced, reduced, columns, carry, Span);
            if constexpr (Width == 8U) {
                WideReduce<Width, TileRows>::template PackInterleavedColumns<Words, 32U / Width>(columns, reduced);
            } else {
                Gather(columns, reduced, offsets, 0U, Span);
            }
            if (remaining > TileRows) {
                SetFlag<HardEvent::V_S>(EVENT_ID4);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * Width], columns.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * Width, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            if (remaining > TileRows) {
                // Output occupies the columns while the next input fills the source buffer.
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                const uint32_t next = remaining - TileRows < TileRows ? remaining - TileRows : TileRows;
                if constexpr (Width == 8U) {
                    LoadFoldRows64(source, t, row + TileRows, next);
                } else {
                    LoadRows(source, t, row + TileRows, next);
                }
            }
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ static inline void LoadFoldRows64(LocalTensor<uint32_t> storage, GlobalTensor<uint8_t> input,
                                                 uint32_t row, uint32_t count)
    {
        const uint32_t bytes = 2U * Width * count;
        const auto padding = static_cast<uint8_t>(Align32(bytes) - bytes);
        DataCopyPad(storage.template ReinterpretCast<uint8_t>(), input[row * 2U * Width],
                    DataCopyExtParams{1, bytes, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{padding != 0U, 0, padding, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    template <uint32_t TileRows>
    __aicore__ __attribute__((noinline)) static void RunTwoTileSparse64(
        GM_ADDR input, GM_ADDR output, LocalTensor<uint32_t> storage, uint32_t begin,
        uint32_t end, uint32_t terms)
    {
        RunLongSparse64<TileRows, true, true>(input, output, storage, begin, end, terms);
    }

    template <uint32_t TileRows, bool Indexed, bool ReuseHigh = false>
    __aicore__ static inline void RunLongSparse64(GM_ADDR input, GM_ADDR output, LocalTensor<uint32_t> storage,
                                                  uint32_t begin, uint32_t end, uint32_t terms)
    {
        constexpr uint32_t Span = TileRows * Words;
        constexpr uint32_t FoldWork = 3U * Span + TileRows + 64U;
        constexpr uint32_t BankWords = 256U / sizeof(uint32_t);
        constexpr uint32_t TableBase = 2U * Span + (ReuseHigh ? BankWords : 0U);
        constexpr uint32_t StorageWords = FoldWork + TableBase + 2U * kSpillSliceWords +
            (ReuseHigh ? 0U : Span);
        static_assert(Width == 8U && TileRows % 64U == 0U && Span / 64U <= 255U);
        static_assert(StorageWords * sizeof(uint32_t) <= WideReduceBytes(Width));
        static_assert(FoldWork >= 2U * Span);
        auto columns = storage[FoldWork];
        auto table = columns[TableBase];
        auto packed = ReuseHigh ? columns[Span + BankWords] : table[2U * kSpillSliceWords];
        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> y;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));

        const uint32_t first = end - begin < TileRows ? end - begin : TileRows;
        LoadFoldRows64(storage, t, begin, first);
        uint32_t degree = 0U;
        if constexpr (Indexed) {
            // Use the inactive columns for table expansion during input DMA.
            degree = BuildSpillTable<ReuseHigh, 32U>(terms, table, columns);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        using Fold = WideReduce<Width, TileRows>;
        for (uint32_t row = begin; row < end; row += TileRows) {
            const uint32_t remaining = end - row;
            const uint32_t count = remaining < TileRows ? remaining : TileRows;
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            const uint32_t loaded = Align32(2U * Width * count) / sizeof(uint32_t);
            if (loaded < 2U * Span) {
                Duplicate(storage[loaded].template ReinterpretCast<int32_t>(), int32_t{0}, 2U * Span - loaded);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (ReuseHigh) {
                // Transposition will overwrite the previous tile's packed slot.
                if (row != begin) {
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
            UnpackInterleaved64<TileRows>(columns, storage);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            Fold::template FoldSparse<Indexed, true, true>(columns, storage, terms, table, degree);
            if (remaining > TileRows) {
                // After the fold, only the column and packed regions are live.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                const uint32_t next = remaining - TileRows;
                LoadFoldRows64(storage, t, row + TileRows, next < TileRows ? next : TileRows);
            }
            if constexpr (!ReuseHigh) {
                if (row != begin) {
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
            Fold::template PackInterleavedColumns<Words, 32U / Width>(packed, columns);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * Width], packed.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * Width, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <uint32_t TileRows>
    __aicore__ static inline void RunSparse(GM_ADDR input, GM_ADDR output, LocalTensor<uint32_t> storage,
                                         uint32_t begin, uint32_t end, uint32_t terms)
    {
        constexpr uint32_t Span = TileRows * Words;
        static_assert((9U * Span + TileRows) * sizeof(uint32_t) <= WideReduceBytes(Width));
        auto source = storage;
        auto columns = source[2U * Span];
        auto result = columns[2U * Span];
        auto scratch = result[Span];

        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> y;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        for (uint32_t row = begin; row < end; row += TileRows) {
            const uint32_t remaining = end - row;
            const uint32_t count = remaining < TileRows ? remaining : TileRows;
            if constexpr (Width == 8U) {
                LoadFoldRows64(source, t, row, count);
            } else {
                DataCopyPad(source.template ReinterpretCast<uint8_t>(), t[row * Width * 2U],
                            DataCopyExtParams{1, count * Width * 2U, 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (Width == 8U) {
                // The DMA clears the possible half block at the odd tail.
                ClearInputTail<TileRows>(source, (count + 1U) & ~1U);
                UnpackInterleaved64<TileRows>(columns, source);
            } else {
                ClearInputTail<TileRows>(source, count);
                UnpackColumns<TileRows, Width == 16U>(columns, source);
            }
            WideReduce<Width, TileRows>::FoldSparse(columns, scratch, terms);
            if constexpr (Width == 32U) {
                WideReduce<Width, TileRows>::template PackColumns<8U>(result, columns);
            } else {
                WideReduce<Width, TileRows>::template PackInterleavedColumns<Words, 32U / Width>(result, columns);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * Width], result.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * Width, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    __aicore__ static inline void BuildBlockTable(LocalTensor<uint32_t> table, LocalTensor<uint32_t> basis,
                                                  LocalTensor<uint32_t> scratch)
    {
        constexpr uint16_t TableStep = Entries * EntryWords / 8U;
        constexpr uint16_t BasisStep = Bits * EntryWords / 8U;
        constexpr uint8_t GroupRepeats = Groups;
        constexpr uint32_t HalfWords = 2U * EntryWords;
        constexpr uint64_t Mask = 128U;

        Duplicate(table.template ReinterpretCast<int32_t>(), 0, uint64_t{64}, GroupRepeats, 1U, TableStep);
        PipeBarrier<PIPE_V>();
        auto entries = table.template ReinterpretCast<uint16_t>();
        auto overlap = scratch.template ReinterpretCast<uint16_t>();
        // Each repeat addresses one of the eight independent groups.
        for (uint32_t bit = 0; bit < Bits; ++bit) {
            const uint32_t half = 1U << bit;
            auto term = basis[bit * EntryWords].template ReinterpretCast<uint16_t>();
            for (uint32_t digit = 0; digit < half; ++digit) {
                auto left = entries[digit * HalfWords];
                auto dest = entries[(half + digit) * HalfWords];
                auto tmp = overlap[digit * Groups * HalfWords];
                And(tmp, left, term, Mask, GroupRepeats, BinaryRepeatParams{1U, 1U, 1U, 8U, TableStep, BasisStep});
                Or(dest, left, term, Mask, GroupRepeats,
                   BinaryRepeatParams{1U, 1U, 1U, TableStep, TableStep, BasisStep});
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t digit = 0; digit < half; ++digit) {
                auto dest = entries[(half + digit) * HalfWords].template ReinterpretCast<int16_t>();
                auto tmp = overlap[digit * Groups * HalfWords].template ReinterpretCast<int16_t>();
                Sub(dest, dest, tmp, Mask, GroupRepeats, BinaryRepeatParams{1U, 1U, 1U, TableStep, TableStep, 8U});
            }
            PipeBarrier<PIPE_V>();
        }
        Duplicate(basis.ReinterpretCast<int32_t>(), static_cast<int32_t>((Entries - 1U) << EntryShift), 64U);
        PipeBarrier<PIPE_V>();
    }

    template <bool FixedIndices = false>
    __aicore__ static inline void ReduceByteHorner(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, LocalTensor<uint32_t> work,
        LocalTensor<uint32_t> table, LocalTensor<uint32_t> mask, bool reduce, uint32_t rows)
    {
        constexpr uint32_t Batch = 4U;
        constexpr uint8_t LookupRepeats = Batch * (Rows / 8U);
        constexpr uint8_t IndexRepeats = Batch * Rows / 64U;
        constexpr uint32_t TailKeys = Batch * Rows % 64U;
        static_assert(Rows % 8U == 0U && TileWords % 64U == 0U);
        static_assert((3U + WorkTiles) * TileWords * sizeof(uint32_t) +
                      (TableWords + Groups * Bits * 64U) * sizeof(uint32_t) <= WideReduceBytes(Width));
        const GatherRepeatParams blocks{1U, 8U};
        if (!reduce) {
            Gatherb(output, input, work, static_cast<uint8_t>((rows + 7U) / 8U), blocks);
            return;
        }

        auto rowOffsets = work[Rows];
        auto digit = work[2U * Rows];
        auto feedback = work[3U * Rows];
        auto offsets = work[4U * Rows];
        auto padded = work[TileWords];
        auto rem = padded[8U];
        auto shifted = work[3U * TileWords];
        auto shiftMap = work[4U * TileWords];
        auto correction = work[5U * TileWords];
        auto pairs = work[9U * TileWords];
        auto scratch = work[11U * TileWords];
        auto position = work[13U * TileWords].template ReinterpretCast<int32_t>();

        // Skip the zero block when gathering the discarded high word.
        // The shift map uses that zero block for each row's new low word.
        ShiftRight(rowOffsets, work, 1U, Rows);
        auto map = shiftMap.template ReinterpretCast<int32_t>();
        if constexpr (FixedIndices) {
            FillHornerIndices<TileWords>(map);
        } else {
            CreateVecIndex(map, static_cast<int32_t>(0), TileWords);
        }
        Duplicate(padded.template ReinterpretCast<int32_t>(), 0, 8U);
        #pragma unroll
        for (uint32_t part = 0; part < Batch; ++part) {
            Duplicate(position[part * Rows], static_cast<int32_t>((part % 2U * 2U + part / 2U) * Width), Rows);
        }
        PipeBarrier<PIPE_V>();
        ShiftLeft(scratch, shiftMap, 29U, TileWords);
        Adds(map, map, 7, TileWords);
        PipeBarrier<PIPE_V>();
        ShiftRight(scratch, scratch, 29U, TileWords);
        PipeBarrier<PIPE_V>();
        auto active = scratch.template ReinterpretCast<int32_t>();
        Adds(active, active, 7, TileWords);
        PipeBarrier<PIPE_V>();
        ShiftRight(scratch, scratch, 3U, TileWords);
        PipeBarrier<PIPE_V>();
        Mul(map, map, active, TileWords);
        PipeBarrier<PIPE_V>();
        ShiftLeft(shiftMap, shiftMap, 2U, TileWords);
        PipeBarrier<PIPE_V>();

        for (uint32_t word = Words; word > 0U; --word) {
            Gather(digit, input, work, Width + (word - 1U) * 4U, Rows);
            if (word != Words) {
                Gather(feedback, rem, rowOffsets, Width - 4U, Rows);
                Gather(shifted, padded, shiftMap, 0U, TileWords);
                PipeBarrier<PIPE_V>();
                XorWideVectors<true, Rows % 64U == 0U>(digit, digit, feedback, scratch, Rows);
            } else {
                PipeBarrier<PIPE_V>();
            }
            ShiftLeft(offsets, digit, EntryShift, Rows);
            ShiftRight(offsets[Rows], digit, 16U - EntryShift, Rows);
            ShiftRight(offsets[2U * Rows], digit, 8U - EntryShift, Rows);
            ShiftRight(offsets[3U * Rows], digit, 24U - EntryShift, Rows);
            PipeBarrier<PIPE_V>();
            auto keys = offsets.template ReinterpretCast<uint16_t>();
            const BinaryRepeatParams broadcast{1U, 1U, 1U, 8U, 8U, 0U};
            auto keyMask = mask.template ReinterpretCast<uint16_t>();
            And(keys, keys, keyMask, uint64_t{128}, IndexRepeats, broadcast);
            if constexpr (TailKeys != 0U) {
                auto tail = keys[2U * (Batch * Rows - TailKeys)];
                And(tail, tail, keyMask, uint64_t{2U * TailKeys}, 1U, broadcast);
            }
            PipeBarrier<PIPE_V>();
            Or(keys, keys, position.template ReinterpretCast<uint16_t>(), 2U * Batch * Rows);
            PipeBarrier<PIPE_V>();
            Gatherb(correction, table, offsets, LookupRepeats, blocks);
            PipeBarrier<PIPE_V>();
            XorWideVectors<false>(pairs, correction, correction[2U * TileWords], scratch, 2U * TileWords);
            if (word == Words) {
                XorWideVectors<false>(rem, pairs, pairs[TileWords], scratch, TileWords);
            } else {
                XorWideVectors(pairs, pairs, pairs[TileWords], scratch, TileWords);
                XorWideVectors<false>(rem, shifted, pairs, scratch, TileWords);
            }
        }
        Gatherb(output, input, work, static_cast<uint8_t>(Rows / 8U), blocks);
        PipeBarrier<PIPE_V>();
        XorWideVectors(output, output, rem, scratch, TileWords);
    }
    __aicore__ static inline void ReduceBlocks(LocalTensor<uint32_t> input, LocalTensor<uint32_t> output,
                                                LocalTensor<uint32_t> work, LocalTensor<uint32_t> table,
                                                LocalTensor<uint32_t> mask, bool reduce, uint32_t rows)
    {
        const uint32_t indexCount = (rows + 63U) & ~63U;
        const auto repeats = static_cast<uint8_t>((rows + 7U) / 8U);
        const GatherRepeatParams blocks{1U, 8U};
        auto word = work[Rows];
        auto digit = work[2U * Rows];
        auto correction = work[TileWords];
        auto intersection = work[2U * TileWords].template ReinterpretCast<uint16_t>();
        auto combined = work[3U * TileWords].template ReinterpretCast<uint16_t>();
        auto result = output.template ReinterpretCast<uint16_t>();
        Gatherb(output, input, work, repeats, blocks);
        if (!reduce) {
            return;
        }
        for (uint32_t limb = 0; limb < Words; ++limb) {
            Gather(word, input, work, Width + limb * 4U, indexCount);
            PipeBarrier<PIPE_V>();
            auto segment = table[limb * Entries * EntryWords];
            #pragma unroll
            for (uint32_t position = 0; position < 32U / Bits; ++position) {
                const uint32_t from = position * Bits;
                auto shifted = word;
                if (from != EntryShift) {
                    if (from < EntryShift) {
                        ShiftLeft(digit, word, EntryShift - from, indexCount);
                    } else {
                        ShiftRight(digit, word, from - EntryShift, indexCount);
                    }
                    PipeBarrier<PIPE_V>();
                    shifted = digit;
                }
                And(digit.template ReinterpretCast<uint16_t>(), shifted.template ReinterpretCast<uint16_t>(),
                    mask.template ReinterpretCast<uint16_t>(), uint64_t{128}, static_cast<uint8_t>(indexCount / 64U),
                    BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
                PipeBarrier<PIPE_V>();
                Gatherb(correction, segment[position * Words], digit, repeats, blocks);
                PipeBarrier<PIPE_V>();
                auto other = correction.template ReinterpretCast<uint16_t>();
                And(intersection, result, other, uint64_t{128}, repeats, BinaryRepeatParams());
                Or(combined, result, other, uint64_t{128}, repeats, BinaryRepeatParams());
                PipeBarrier<PIPE_V>();
                Sub(result.template ReinterpretCast<int16_t>(), combined.template ReinterpretCast<int16_t>(),
                    intersection.template ReinterpretCast<int16_t>(), uint64_t{128}, repeats, BinaryRepeatParams());
                PipeBarrier<PIPE_V>();
            }
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
};
} // namespace NsGf2Poly
#endif
