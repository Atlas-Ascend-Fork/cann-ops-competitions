#ifndef GF2_POLY_WIDE_MUL_H
#define GF2_POLY_WIDE_MUL_H

#include "gf2_poly_tiling_data.h"

namespace NsGf2Poly {
using namespace AscendC;

template <uint32_t Rows>
class InPlaceFullProduct256;

template <uint32_t Rows>
class InPlaceCrt256;

template <uint32_t Rows, uint32_t Width = 16U, bool WideCompact = false>
class InPlaceWideFold {
    template <uint32_t, uint32_t, bool>
    friend class InPlaceWideFold;
    template <uint32_t>
    friend class InPlaceFullProduct256;
    template <uint32_t>
    friend class InPlaceCrt256;

    using Layout = InPlaceFoldLayout<Rows, Width, WideCompact>;
    static constexpr uint32_t Words = Layout::Words;
    static constexpr uint32_t InputRowsPerBlock = 32U / Width;
    static constexpr uint32_t BankWords = Layout::BankWords;
    static constexpr uint32_t Batch = Layout::Batch;
    static constexpr uint32_t Leaves = Layout::Leaves;
    static constexpr bool PositionalWindows = Width == 8U && !Layout::Compact64;
    static constexpr uint32_t PositionalKeyShift = 2U;
    static constexpr uint32_t WindowBits = Layout::Compact64 ? 8U : kFusedWindowBits;
    static_assert(Rows % BankWords == 0U && 9U * Rows / BankWords <= 255U);
    using Reduction = WideReduce<Width, Rows, Width == 4U ? kFused32BasisStride : 64U>;
    using Tensor = LocalTensor<uint32_t>;

public:
    __aicore__ static inline void RunCompact(GM_ADDR first, GM_ADDR second, GM_ADDR modulus, GM_ADDR output,
                                             uint32_t begin, uint32_t end)
    {
        static_assert(Layout::Compact64 && Batch == Leaves);
        LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, Layout::Bytes);
        auto arena = storage.template ReinterpretCast<uint32_t>();
        auto modulusSlot = arena[2U * Words * Rows];
        auto masks = arena[Layout::IoWords + Layout::LeafWords];
        auto work = masks[Layout::MaskWords];
        auto table = work[Layout::WorkWords];
        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> mod;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        mod.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
        DataCopyPad(modulusSlot.template ReinterpretCast<uint8_t>(), mod,
            DataCopyExtParams{1, Width + 1U, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        LoadTile(a, b, arena, arena[Words * Rows], begin, end - begin);
        InitializeMasks(masks);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t polynomial = modulusSlot.GetValue(0U);
        const uint32_t upper = modulusSlot.GetValue(1U) | (polynomial >> 16U);
        SparseQuotientPlan quotient{};
        GeometricPlan geometric{};
        if (upper != 0U) {
            auto coefficients = modulusSlot.template ReinterpretCast<uint64_t>();
            if (end - begin < Rows ||
                (!Reduction::PlanGeometric(coefficients, coefficients.GetValue(0U), geometric) &&
                 !Reduction::PlanSparseQuotient(coefficients, quotient))) {
                work.SetValue(0U, polynomial);
                work.SetValue(1U, modulusSlot.GetValue(1U));
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                WideMul<Width, true, Rows, Batch>::template BuildFusedWindows<WindowBits>(work, table, work);
                RunTiles<false, true, false, false, true>(
                    first, second, output, begin, end, arena, masks, table, 0U, 0U, false, {}, {});
                return;
            }
        }
        const uint32_t spillBits = upper == 0U ? BuildCompactSpillTable(polynomial, table) : 0U;
        const bool foldConstant = upper == 0U && (polynomial & 1U) != 0U;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        RunTiles<false, false, false, false, true>(
            first, second, output, begin, end, arena, masks, table, polynomial ^ static_cast<uint32_t>(foldConstant),
            spillBits, foldConstant, quotient, geometric);
    }

    __aicore__ static inline void RunFullCompact(GM_ADDR first, GM_ADDR second, GM_ADDR modulus, GM_ADDR output,
                                                 uint32_t begin)
    {
        static_assert(Layout::Compact64 && Batch == Leaves);
        LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, Layout::Bytes);
        auto arena = storage.template ReinterpretCast<uint32_t>();
        auto right = arena[Words * Rows];
        auto packed = right[Words * Rows];
        auto leaves = arena[Layout::IoWords];
        auto masks = leaves[Layout::LeafWords];
        auto work = masks[Layout::MaskWords];
        auto table = work[Layout::WorkWords];
        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> mod;
        GlobalTensor<uint8_t> result;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        mod.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
        result.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        DataCopyPad(packed.template ReinterpretCast<uint8_t>(), mod,
            DataCopyExtParams{1, Width + 1U, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        LoadTile(a, b, arena, right, begin, Rows);
        InitializeMasks(masks);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint64_t lowTerms = packed.template ReinterpretCast<uint64_t>().GetValue(0U);
        const uint32_t polynomial = static_cast<uint32_t>(lowTerms);
        const bool shortModulus = (lowTerms >> 16U) == 0U;
        uint32_t spillBits = 0U;
        if (shortModulus) {
            spillBits = BuildCompactSpillTable(polynomial, table);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Unpack(arena, right, leaves);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        constexpr EvaluationTerm operands[] = {{2U, 0U, 1U}, {8U, 6U, 7U}, {3U, 0U, 6U}, {4U, 1U, 7U}};
        EvaluateIndependent<1U>(leaves, work, operands);
        EvaluateSum(leaves, work, 5U, 2U, 8U);
        constexpr uint32_t TableUsed = FusedWindowWords(Width, WindowBits);
        static_assert(TableUsed >= 2U * kSpillSliceWords);
        static_assert(TableUsed + Batch * Rows + BankWords <= Layout::TableWords);
        MultiplyLeaves<Batch, Layout, false, true, true>(leaves, masks, work, arena, false, table[TableUsed]);
        const bool foldConstant = shortModulus && (polynomial & 1U) != 0U;
        Interpolate<Layout, true, true, false, true>(leaves, packed[Words * Rows], work, false);
        // The grouped product leaves its top word in the high child's slot.
        auto highWord = Term(leaves, 7U);
        BitOr<Rows>(Term(leaves, 3U), highWord, highWord);
        PipeBarrier<PIPE_V>();
        if (foldConstant) {
            BitXor<Words * Rows, true>(leaves, leaves, Term(leaves, 2U), work);
        }
        if (shortModulus) {
            FoldCompactShort(leaves, work, table, polynomial ^ static_cast<uint32_t>(foldConstant), spillBits);
            Reduction::template PackInterleavedColumns<Words, InputRowsPerBlock>(packed, leaves);
        } else {
            PackCompactGeneral(leaves, work, packed, table, lowTerms);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(result[begin * Width], packed.template ReinterpretCast<uint8_t>(),
                    DataCopyExtParams{1, Rows * Width, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool Grouped = false, bool SeparateParityBanks = false, bool EarlyPadding = false>
    __aicore__ static inline void RunSingleTileProduct(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                                     uint32_t begin, uint32_t end)
    {
        using Single = SingleTileProduct64Layout;
        static_assert(Width == 8U && Rows == kSingleTileProductRows64 && Leaves % Single::Batch == 1U);
        static_assert(!SeparateParityBanks || Grouped);
        static_assert(4U * Words * Rows <= Single::IoWords);
        static_assert((Leaves / 3U) * Rows + BankWords <= Single::WorkWords);
        LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, Single::Bytes);
        auto arena = storage.template ReinterpretCast<uint32_t>();
        auto right = arena[Words * Rows];
        auto packed = right[Words * Rows];
        auto leaves = arena[Single::IoWords];
        auto masks = leaves[Single::LeafWords];
        auto work = masks[Single::MaskWords];
        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        const uint32_t count = end - begin;
        LoadTile(a, b, arena, right, begin, count);
        if constexpr (EarlyPadding) {
            // The aligned tail is outside the padded DMA extent. Mask setup fences both writes.
            ClearInputTail<false>(arena, right, count);
        }
        InitializeMasks<Single::Batch>(masks);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!EarlyPadding) {
            ClearInputTail(arena, right, count);
        }
        Unpack(arena, right, leaves);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        if constexpr (Grouped) {
            if constexpr (SeparateParityBanks) {
                constexpr EvaluationTerm operands[] = {{2U, 0U, 1U}, {8U, 6U, 7U}};
                EvaluateIndependent<1U>(leaves, work, operands);
                EvaluateSum<2U>(leaves, work, 3U, 0U, 6U);
            } else {
                static_assert(Single::WorkWords >= 4U * (Rows + BankWords));
                constexpr EvaluationTerm operands[] = {{2U, 0U, 1U}, {8U, 6U, 7U}, {3U, 0U, 6U}, {4U, 1U, 7U}};
                EvaluateIndependent<1U>(leaves, work, operands);
            }
            EvaluateSum(leaves, work, 5U, 2U, 8U);
        } else {
            Evaluate<true>(leaves, work);
        }
        // Adjacent leaf pairs stay within a bank group. The last leaf
        // uses only one plane of the same scratch.
        #pragma unroll 1
        for (uint32_t leaf = 0U; leaf + Single::Batch <= Leaves; leaf += Single::Batch) {
            MultiplyLeaves<Single::Batch, Single, false, false, SeparateParityBanks>(
                Term(leaves, leaf), masks, work, arena);
        }
        MultiplyLeaves<1U, Single, false, false, SeparateParityBanks>(
            Term(leaves, Leaves - 1U), masks, work, arena);
        constexpr bool KeepHighWord = Grouped && !SeparateParityBanks;
        Interpolate<Single, KeepHighWord, true, false, Grouped>(leaves, arena, work, false);
        if constexpr (KeepHighWord) {
            Reduction::template PackInterleavedColumns<2U * Words, InputRowsPerBlock, true>(
                packed, leaves, Term(leaves, 7U));
        } else {
            Reduction::template PackInterleavedColumns<2U * Words, InputRowsPerBlock>(packed, leaves);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(y[begin * 2U * Width], packed.template ReinterpretCast<uint8_t>(),
                    DataCopyExtParams{1, count * 2U * Width, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ static inline void RunFullInPlaceProduct128(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                                          uint32_t begin)
    {
        using Single = InPlaceProduct128Layout<Rows>;
        static_assert(Width == 16U && Leaves % Single::Batch == 3U);
        static_assert(2U * Leaves / 3U % Single::Batch == 0U);
        static_assert(Single::IoWords >= 2U * Words * Rows);
        LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, Single::Bytes);
        auto arena = storage.ReinterpretCast<uint32_t>();
        auto right = arena[Words * Rows];
        auto leaves = arena[Single::IoWords];
        auto masks = leaves[Single::LeafWords];
        auto work = masks[Single::MaskWords];
        auto spare = work[Single::WorkWords];
        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first) + begin * Width, Rows * Width);
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second) + begin * Width, Rows * Width);
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output) + begin * 2U * Width, Rows * 2U * Width);
        LoadTile(a, b, arena, right, 0U, Rows);
        InitializeMasks<Single::Batch>(masks);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Unpack(arena, right, leaves);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        EvaluateChildBatched<Single>(leaves, work);
        #pragma unroll 1
        for (uint32_t leaf = 0U; leaf + Single::Batch <= Leaves; leaf += Single::Batch) {
            MultiplyLeaves<Single::Batch, Single, false, true, true>(
                Term(leaves, leaf), masks, work, arena, false, spare);
        }
        MultiplyLeaves<3U, Single, false, true, true>(
            Term(leaves, Leaves - 3U), masks, work, arena, false, spare);
        Interpolate<Single, false, true, true, false, true>(leaves, arena, work, false);
        // Both input tensors are dead after interpolation. Pack directly into their storage.
        Reduction::template PackInterleavedColumns<2U * Words, InputRowsPerBlock>(arena, leaves);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(y, storage, DataCopyExtParams{1, Rows * 2U * Width, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ static inline void RunFullProduct(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                                uint32_t begin, uint32_t end)
    {
        static_assert(Width == 8U && Rows > kCompactMulRows);
        constexpr uint32_t TailRows = ((5U * Rows / 8U + BankWords - 1U) / BankWords) * BankWords;
        using Tail = InPlaceWideFold<TailRows, Width>;
        static_assert(TailRows > kCompactMulRows && Tail::Batch == Batch);
        static_assert(Tail::Layout::IoWords + Tail::Layout::LeafWords <= Layout::IoWords + Layout::LeafWords);
        static_assert(Tail::Layout::WorkWords <= Layout::WorkWords);
        LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, Layout::ProductBytes);
        auto arena = storage.template ReinterpretCast<uint32_t>();
        auto masks = arena[Layout::IoWords + Layout::LeafWords];
        auto work = masks[Layout::MaskWords];
        const uint32_t rows = end - begin;
        const uint32_t tail = rows % Rows;
        if (rows >= Rows && tail != 0U && tail <= TailRows) {
            RunTiles<true, false, true, true>(first, second, output, begin, end - tail, arena, masks,
                                            {}, 0U, 0U, false, {}, {}, work);
            Tail::template RunTiles<false, false, true, true>(first, second, output, end - tail, end, arena,
                                                             masks, {}, 0U, 0U, false, {}, {}, work);
        } else {
            RunTiles<true, false, true, true>(first, second, output, begin, end, arena, masks,
                                            {}, 0U, 0U, false, {}, {}, work);
        }
    }

    template <bool KeyMajor = false>
    __aicore__ static inline void RunFiveBlock(GM_ADDR first, GM_ADDR second, GM_ADDR output,
        uint32_t begin, uint32_t end, Tensor arena, uint32_t polynomialLow, uint32_t polynomialHigh)
    {
        using Five = FiveBlockFold64Layout;
        static_assert(Width == 8U && Rows == Five::MainRows);
        constexpr uint32_t MaskAt = Five::IoWords + Five::LeafWords;
        constexpr uint32_t TableAt = MaskAt + Five::MaskWords + Five::WorkWords;
        auto masks = arena[MaskAt];
        auto table = arena[TableAt];
        auto basis = table[Five::TableWords];
        if constexpr (!KeyMajor) {
            BuildFiveBlockTable<false>(arena, table, basis, polynomialLow, polynomialHigh);
            InitializeMasks<2U>(masks);
        }
        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        auto right = arena[2U * Five::MainRows];
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        if constexpr (!KeyMajor) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        LoadTile(a, b, arena, right, begin, Rows);
        if constexpr (KeyMajor) {
            // Table generation uses the retired output area, separate from both inputs.
            BuildFiveBlockTable<true>(arena[4U * Five::MainRows], table, basis, polynomialLow, polynomialHigh);
            InitializeMasks<2U>(masks);
        }

        const uint32_t tail = begin + Five::MainBlocks * Rows;
        #pragma unroll 1
        for (uint32_t row = begin; row < tail; row += Rows) {
            RunFiveBlockTile<false, KeyMajor>(a, b, y, row, Rows, TileCount(end - (row + Rows)),
                row != begin, arena, masks, table, basis);
        }
        InPlaceWideFold<Five::TailRows, 8U>::template RunFiveBlockTile<true, KeyMajor>(
            a, b, y, tail, end - tail, 0U, true, arena, masks, table, basis);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool Windowed = false, bool BatchChildren = false, bool GroupedStream64 = false>
    __aicore__ static inline bool Run(GM_ADDR first, GM_ADDR second, GM_ADDR output, uint32_t begin,
                                     uint32_t end, Tensor arena, uint32_t polynomial,
                                     SparseQuotientPlan quotient = {}, GeometricPlan geometric = {})
    {
        static_assert(Width == 8U || Width == 16U);
        static_assert(!BatchChildren || (Width == 16U && !Windowed));
        static_assert(!GroupedStream64 || (Windowed && PositionalWindows));
        constexpr uint32_t MaskOffset = Layout::IoWords + Layout::LeafWords;
        auto masks = arena[MaskOffset];
        auto work = masks[Layout::MaskWords];
        auto table = work[Layout::WorkWords];
        constexpr bool Preload = !Windowed && (Width == 16U || Rows <= kCompactMulRows);
        if constexpr (Preload) {
            GlobalTensor<uint8_t> a;
            GlobalTensor<uint8_t> b;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
            b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            LoadTile(a, b, arena, arena[Words * Rows], begin, TileCount(end - begin));
        }
        uint32_t spillBits = 0U;
        if constexpr (Windowed) {
            static_assert(Width == 8U);
            if constexpr (PositionalWindows) {
                Reduction::BuildBasis(arena, table[Reduction::TableWords]);
            } else {
                // Preserve the divisor before the operand DMA reuses its slot.
                work.SetValue(0U, arena.GetValue(0U));
                work.SetValue(1U, arena.GetValue(1U));
            }
        } else if (quotient.count == 0U && geometric.gap == 0U) {
            if constexpr (Width == 16U) {
                static_assert(Layout::WorkWords >= kSpillSliceWords / 2U + BankWords);
                spillBits = Reduction::template BuildSpillTable<true>(polynomial, table, work);
            } else {
                spillBits = Reduction::BuildSpillTable(polynomial, table);
            }
        }
        const bool shortModulus = !Windowed && quotient.count == 0U && geometric.gap == 0U;
        const bool foldConstant = (Width == 16U || shortModulus) && (polynomial & 1U) != 0U;
        const uint32_t terms = polynomial ^ static_cast<uint32_t>(foldConstant);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if constexpr (!Preload) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }

        if constexpr (Rows > kCompactMulRows) {
            constexpr uint32_t TailRows = ((Rows / 2U + BankWords - 1U) / BankWords) * BankWords;
            using TailLayout = InPlaceFoldLayout<TailRows, Width>;
            static_assert(TailLayout::IoWords + TailLayout::LeafWords + TailLayout::MaskWords +
                          TailLayout::WorkWords <= MaskOffset);
            const uint32_t blockRows = end - begin;
            const uint32_t tail = blockRows % Rows;
            if (blockRows >= Rows && tail != 0U && tail <= TailRows) {
                // The tail borrows the tables built for this invocation.
                RunTiles<true, Windowed, !Preload, false, false, BatchChildren, GroupedStream64>(
                    first, second, output, begin, end - tail, arena, masks, table,
                    terms, spillBits, foldConstant, quotient, geometric);
                if constexpr (BatchChildren) {
                    static_assert(kShortFoldTailRows128 < TailRows);
                    if (tail <= kShortFoldTailRows128) {
                        InPlaceWideFold<kShortFoldTailRows128, Width>::RunBatchedShortTail(
                            first, second, output, end - tail, end, arena, masks, table,
                            terms, spillBits, foldConstant);
                        return true;
                    }
                }
                if constexpr (Width == 8U && Rows > kInPlaceFoldRows64) {
                    constexpr uint32_t ShortTailRows = 4U * BankWords;
                    static_assert(ShortTailRows < TailRows);
                    if (tail <= ShortTailRows) {
                        InPlaceWideFold<ShortTailRows, Width>::template RunTiles<false, Windowed>(
                            first, second, output, end - tail, end, arena, masks, table,
                            terms, spillBits, foldConstant, quotient, geometric);
                        return true;
                    }
                }
                InPlaceWideFold<TailRows, Width>::template RunTiles<false, Windowed, true, false, false, BatchChildren>(
                    first, second, output, end - tail, end, arena, masks, table,
                    terms, spillBits, foldConstant, quotient, geometric);
                return true;
            }
        }
        RunTiles<true, Windowed, !Preload, false, false, BatchChildren, GroupedStream64>(
            first, second, output, begin, end, arena, masks, table,
            terms, spillBits, foldConstant, quotient, geometric);
        return true;
    }

    __aicore__ __attribute__((noinline, aligned(256))) static bool RunBatchedChildFold(
        GM_ADDR first, GM_ADDR second, GM_ADDR output, uint32_t begin, uint32_t end,
        Tensor arena, uint32_t polynomial)
    {
        static_assert(Width == 16U && Rows == kBatchedFoldRows128);
        return Run<false, true>(first, second, output, begin, end, arena, polynomial);
    }

    __aicore__ __attribute__((noinline, aligned(128))) static void RunBatchedShortTail(
        GM_ADDR first, GM_ADDR second, GM_ADDR output, uint32_t begin, uint32_t end, Tensor arena, Tensor masks,
        Tensor table, uint32_t terms, uint32_t spillBits, bool foldConstant)
    {
        static_assert(Width == 16U && Rows == kShortFoldTailRows128);
        RunTiles<false, false, true, false, true, true>(first, second, output, begin, end, arena, masks, table,
                                                       terms, spillBits, foldConstant, {}, {});
    }

    template <bool Fused = true, bool SeparateParityBanks = false, bool LongStream = false>
    __aicore__ static inline void RunNarrow(GM_ADDR first, GM_ADDR second, GM_ADDR modulus, GM_ADDR output,
                                            uint32_t begin, uint32_t end)
    {
        static_assert(Width == 4U && Leaves == Batch);
        static_assert(!LongStream || (Fused && SeparateParityBanks));
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, Fused ? Layout::Bytes : Layout::ProductBytes);
        auto storage = buffer.Get<uint8_t>();
        auto arena = storage.ReinterpretCast<uint32_t>();
        auto left = arena;
        auto right = left[Rows];
        auto leaves = arena[Layout::IoWords];
        auto masks = leaves[Layout::LeafWords];
        auto work = masks[Layout::MaskWords];
        Tensor table;
        Tensor basis;

        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> result;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        result.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        uint32_t polynomial = 0U;
        uint32_t spillBits = 0U;
        bool fold = false;
        bool foldConstant = false;
        bool windowed = false;
        if constexpr (Fused) {
            table = work[Layout::WorkWords];
            basis = table[256U * PositionalEntryWords(Width)];
            GlobalTensor<uint8_t> mod;
            mod.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
            DataCopyPad(storage, mod, DataCopyExtParams{1, Width + 1U, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            polynomial = arena.GetValue(0U);
            fold = polynomial != 0U && (polynomial >> 16U) == 0U;
            if constexpr (SeparateParityBanks) {
                // Each nonconstant term needs a shift and an XOR in every tile.
                // Long streams with many terms can amortize the three positional lookups.
                constexpr uint32_t MaxFoldShifts = 4U;
                if (fold && (LongStream || end - begin >= kNarrowWindowMinTiles * Rows)) {
                    fold = static_cast<uint32_t>(__builtin_popcount(polynomial >> 1U)) <= MaxFoldShifts;
                }
            }
            foldConstant = fold && (polynomial & 1U) != 0U;
            // Amortize the larger positional tables across several full tiles.
            windowed = !fold && polynomial != 0U && (LongStream || end - begin >= kNarrowWindowMinTiles * Rows);
            if (fold) {
                spillBits = Reduction::BuildSpillTable(polynomial, table);
            } else if constexpr (!LongStream) {
                if (polynomial != 0U && !windowed) {
                    Reduction::BuildBasis(arena, basis);
                }
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
        LoadTile(a, b, left, right, begin, TileCount(end - begin));
        if constexpr (Fused) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            if (windowed) {
                BuildNarrowWindows<LongStream>(polynomial, table, work);
            } else if constexpr (!LongStream) {
                if (polynomial != 0U && !fold) {
                    Reduction::BuildTable(table, basis, work);
                }
            }
        }
        InitializeMasks(masks);

        // The smaller tile shares the table, masks and work from the main layout.
        constexpr uint32_t TailRows = ((Rows / 2U + BankWords - 1U) / BankWords) * BankWords;
        using Tail = InPlaceWideFold<TailRows, Width>;
        static_assert(Tail::Layout::IoWords + Tail::Layout::LeafWords <= Layout::IoWords + Layout::LeafWords);
        static_assert(Tail::Layout::WorkWords <= Layout::WorkWords);
        const uint32_t blockRows = end - begin;
        const uint32_t remaining = blockRows % Rows;
        const uint32_t tail = blockRows >= Rows && remaining <= TailRows ? remaining : 0U;
        const uint32_t mainEnd = end - tail;
        RunNarrowTiles<Fused, SeparateParityBanks, LongStream>(
            a, b, result, begin, mainEnd, arena, masks, work, table, polynomial, spillBits, fold, foldConstant, windowed);
        if (tail > 0U) {
            Tail::LoadTile(a, b, arena, arena[TailRows], mainEnd, tail);
            Tail::template RunNarrowTiles<Fused, SeparateParityBanks, LongStream>(
                a, b, result, mainEnd, end, arena, masks, work, table, polynomial, spillBits, fold, foldConstant,
                windowed);
        }
    }

private:
    // General moduli build their reduction state only after the product has retired its scratch.
    __aicore__ __attribute__((noinline, aligned(128))) static void PackCompactGeneral(
        Tensor product, Tensor work, Tensor packed, Tensor table, uint64_t lowTerms)
    {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        auto coefficients = work.template ReinterpretCast<uint64_t>();
        coefficients.SetValue(0U, lowTerms);
        SparseQuotientPlan quotient{};
        GeometricPlan geometric{};
        if (Reduction::PlanGeometric(coefficients, lowTerms, geometric) ||
            Reduction::PlanSparseQuotient(coefficients, quotient)) {
            ApplyFold<false, true>(product, work, packed, table, 0U, 0U, quotient, geometric);
            Reduction::template PackInterleavedColumns<Words, InputRowsPerBlock>(packed, product);
            return;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        WideMul<Width, true, Rows, Batch>::template BuildFusedWindows<WindowBits>(work, table, work);
        PipeBarrier<PIPE_V>();
        const auto remainder = ApplyFold<true, true>(product, work, packed, table, 0U, 0U, {}, {});
        Reduction::template PackInterleavedColumns<Words, InputRowsPerBlock>(packed, remainder);
    }

    __aicore__ static inline uint32_t BuildCompactSpillTable(uint32_t polynomial, Tensor table)
    {
        if (polynomial <= 1U) {
            return 0U;
        }
        const uint32_t degree = 31U - static_cast<uint32_t>(__builtin_clz(polynomial));
        constexpr uint32_t SeedBits = 4U;
        if (degree > SeedBits) {
            return Reduction::BuildSpillTable(polynomial, table);
        }
        uint32_t basis[SeedBits];
        basis[0] = polynomial;
        // Shifting the previous overflow appends one coefficient of the
        // runtime divisor. Its folded value follows the same recurrence.
        #pragma unroll
        for (uint32_t bit = 1U; bit < SeedBits; ++bit) {
            const uint32_t feed = ((polynomial << bit) >> degree) & 1U;
            basis[bit] = (basis[bit - 1U] << 1U) ^ ((0U - feed) & polynomial);
        }
        #pragma unroll
        for (uint32_t key = 0U; key < (1U << SeedBits); ++key) {
            uint32_t folded = 0U;
            #pragma unroll
            for (uint32_t bit = 0U; bit < SeedBits; ++bit) {
                if ((key & (1U << bit)) != 0U) {
                    folded ^= basis[bit];
                }
            }
            table.SetValue(key, folded);
        }
        return degree;
    }

    template <bool Fused, bool SeparateParityBanks, bool LongStream>
    __aicore__ static inline void RunNarrowTiles(
        GlobalTensor<uint8_t> a, GlobalTensor<uint8_t> b, GlobalTensor<uint8_t> result,
        uint32_t begin, uint32_t end, Tensor arena, Tensor masks, Tensor work, Tensor table,
        uint32_t polynomial, uint32_t spillBits, bool fold, bool foldConstant, bool windowed)
    {
        constexpr uint32_t OutputWords = Fused ? Words : 2U * Words;
        constexpr uint32_t OutputWidth = OutputWords * sizeof(uint32_t);
        constexpr uint32_t PackRows = Fused ? (Rows + BankWords) / (2U * BankWords) * (2U * BankWords) : Rows;
        // The one-word transpose reads a whole 128-row group. The final
        // half-group may read the initialized high product, but DMA writes
        // only the valid low words.
        static_assert(!Fused || PackRows <= 2U * Rows);
        using Packer = WideReduce<Width, PackRows, kFused32BasisStride>;
        static_assert(!Fused || Layout::WorkWords >= 8U * Rows);
        // Write back from the third temporary product plane.
        // Leave room for either bank placement of that plane.
        constexpr uint32_t WritebackOffset = 2U * Batch * Rows + 2U * BankWords;
        static_assert(WritebackOffset + OutputWords * PackRows <= 3U * Batch * Rows);
        static_assert(WritebackOffset + (OutputWords + 2U) * Rows + BankWords <= Layout::IoWords);
        static_assert(!LongStream || WritebackOffset + (OutputWords + 4U) * Rows + 2U * BankWords <= Layout::IoWords);
        auto left = arena;
        auto right = left[Rows];
        auto packed = arena[WritebackOffset];
        auto leaves = arena[Layout::IoWords];
        for (uint32_t row = begin; row < end; row += Rows) {
            const uint32_t remaining = end - row;
            const uint32_t count = TileCount(remaining);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ClearInputTail(left, right, count);
            Unpack(left, right, leaves);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            BitXor<Rows>(Term(leaves, 2U), leaves, Term(leaves, 1U), work);
            MultiplyLeaves<Batch, Layout, true, false, SeparateParityBanks, SeparateParityBanks>(
                leaves, masks, work, arena, row != begin);

            if (remaining > Rows) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                LoadTile(a, b, left, right, row + Rows, TileCount(remaining - Rows));
            }
            // Interpolation uses the space after the input and result slots.
            auto interpolation = packed[OutputWords * Rows];
            auto product = leaves;
            if (foldConstant) {
                InterpolateNarrow<true>(leaves, interpolation, work);
            } else {
                if constexpr (LongStream) {
                    // Retired operand storage holds both corrected product words.
                    product = SelectBank<false>(interpolation[2U * Rows + BankWords], leaves);
                    InterpolateNarrow<false, true, true>(leaves, interpolation, work, product);
                } else {
                    InterpolateNarrow(leaves, interpolation, work);
                }
            }
            if constexpr (Fused) {
                if (fold) {
                    const uint32_t terms = polynomial ^ static_cast<uint32_t>(foldConstant);
                    Reduction::template FoldSparse<true, true, true>(product, work, terms, table, spillBits);
                } else if (windowed) {
                    ReduceNarrowWindows<SeparateParityBanks>(product, work, table);
                } else if constexpr (!LongStream) {
                    if (polynomial != 0U) {
                        Reduction::template ReduceDigitBatch<true>(leaves, leaves[Rows], {}, work, table, 0U, Rows);
                    }
                }
            }
            Packer::template PackInterleavedColumns<OutputWords, InputRowsPerBlock>(packed, product);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(result[row * OutputWidth], packed.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * OutputWidth, 0, 0, 0});
            if (remaining <= Rows) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool DeriveTables = false>
    __aicore__ static inline void BuildNarrowWindows(uint32_t polynomial, Tensor table, Tensor work)
    {
        static_assert(Width == 4U && Layout::TableWords >= kNarrowWindowWords + BankWords);
        const uint32_t low[] = {polynomial};
        auto mask = table[kNarrowWindowWords];
        Reduction::template BuildWindowTable<kNarrowWindowBits>(low, table, work, mask);
        if constexpr (DeriveTables) {
            constexpr uint32_t Entries = kNarrowWindowEntries;
            static_assert(kNarrowTopBits == kNarrowWindowBits + 1U);
            static_assert(Layout::WorkWords >= 2U * Entries + 2U * BankWords);
            // Advancing each remainder by one window spills at most one digit.
            // The first table also reduces that spill.
            for (uint32_t window = 1U; window <= 2U; ++window) {
                auto previous = table[(window - 1U) * Entries];
                auto current = table[window * Entries];
                auto spill = SelectBank(work[Entries + BankWords], current);
                ShiftRight(work, previous, 32U - kNarrowWindowBits, Entries);
                ShiftLeft(current, previous, kNarrowWindowBits, Entries);
                PipeBarrier<PIPE_V>();
                ShiftLeft(work, work, 2U, Entries);
                PipeBarrier<PIPE_V>();
                Gather(spill, table, work, 0U, Entries);
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                SetVectorMask<uint16_t>(uint64_t{128});
                BitXor<Entries, true>(current, current, spill, work);
            }
            uint32_t leading[] = {polynomial};
            for (uint32_t bit = 0U; bit < 3U * kNarrowWindowBits; ++bit) {
                Reduction::AdvanceWindowBasis(low, leading);
            }
            Reduction::ExtendXorTable(table[2U * Entries], work, mask, Entries, leading[0]);
        } else {
            Reduction::template BuildWindowTable<kNarrowWindowBits, kNarrowWindowBits>(
                low, table[kNarrowWindowEntries], work, mask);
            Reduction::template BuildWindowTable<kNarrowTopBits, 2U * kNarrowWindowBits>(
                low, table[2U * kNarrowWindowEntries], work, mask);
        }
        Duplicate(mask.template ReinterpretCast<int32_t>(), static_cast<int32_t>((kNarrowWindowEntries - 1U) << 2U),
            BankWords);
        PipeBarrier<PIPE_V>();
    }

    template <bool SeparatePairs = false>
    __aicore__ static inline void ReduceNarrowWindows(Tensor product, Tensor work, Tensor table)
    {
        static_assert(Width == 4U && Layout::WorkWords >= 8U * Rows + 3U * BankWords);
        static_assert(!SeparatePairs || Layout::WorkWords >= 8U * Rows + 4U * BankWords);
        auto high = product[Rows];
        ShiftLeft(work, high, 2U, Rows);
        ShiftRight(work[Rows], high, kNarrowWindowBits - 2U, Rows);
        // The product degree is at most 62, so the leading digit fits eleven bits.
        ShiftRight(work[2U * Rows], high, 2U * kNarrowWindowBits, Rows);
        PipeBarrier<PIPE_V>();
        ShiftLeft(work[2U * Rows], work[2U * Rows], 2U, Rows);
        auto offsets = work.template ReinterpretCast<uint16_t>();
        And(offsets, offsets, table[kNarrowWindowWords].template ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(2U * Rows / BankWords), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        auto low = work[3U * Rows];
        auto middle = SelectBank(low[Rows], low);
        auto top = SelectBank(middle[Rows], product);
        Gather(low, table, work, 0U, Rows);
        Gather(middle, table[kNarrowWindowEntries], work[Rows], 0U, Rows);
        Gather(top, table[2U * kNarrowWindowEntries], work[2U * Rows], 0U, Rows);
        PipeBarrier<PIPE_V>();

        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        // Keep the two inputs of each OR and AND in opposite bank groups.
        // An odd number of bank spans already puts the next plane in the other group.
        constexpr bool PadPairs = SeparatePairs && Rows % (2U * BankWords) == 0U;
        auto secondPair = PadPairs ? SelectBank(work[Rows], work) : work[Rows];
        auto scratch = SelectBank(top[Rows], work);
        auto secondScratch = PadPairs ? SelectBank(scratch[Rows], secondPair) : scratch[Rows];
        Intersection(scratch, low, middle);
        BitOr<Rows>(work, low, middle);
        Intersection(secondScratch, product, top);
        BitOr<Rows>(secondPair, product, top);
        PipeBarrier<PIPE_V>();
        if constexpr (PadPairs) {
            // The final XOR reads the two completed pairs from opposite UB bank groups.
            FinishIntersections<1U, false>(work, scratch);
            FinishIntersections<1U>(secondPair, secondScratch);
        } else {
            FinishIntersections<2U>(work, scratch);
        }
        BitXor<Rows>(product, work, secondPair, scratch);
    }

    template <bool Initialize, bool Windowed, bool LoadFirst = true, bool FullProduct = false,
              bool SingleTile = false, bool BatchChildren = false, bool GroupedStream64 = false>
    __aicore__ static inline void RunTiles(
        GM_ADDR first, GM_ADDR second, GM_ADDR output, uint32_t begin, uint32_t end,
        Tensor arena, Tensor masks, Tensor table, uint32_t terms, uint32_t spillBits, bool foldConstant,
        SparseQuotientPlan quotient, GeometricPlan geometric, Tensor productWork = {})
    {
        static_assert(!FullProduct || (Width == 8U && !Windowed));
        constexpr uint32_t OutputWords = FullProduct ? 2U * Words : Words;
        constexpr uint32_t OutputWidth = OutputWords * sizeof(uint32_t);
        static_assert(Width != 8U || Layout::IoWords >= (3U * Words + Leaves / 3U) * Rows + BankWords);
        static_assert(Layout::IoWords >= (2U * Words + OutputWords) * Rows);
        auto left = arena;
        auto right = left[Words * Rows];
        auto packed = right[Words * Rows];
        auto leaves = arena[Layout::IoWords];
        auto work = FullProduct ? productWork : leaves[Layout::LeafWords + Layout::MaskWords];
        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> result;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        result.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        if constexpr (LoadFirst) {
            LoadTile(a, b, left, right, begin, TileCount(end - begin));
        }
        if constexpr (Initialize) {
            if constexpr (Windowed) {
                if constexpr (PositionalWindows) {
                    static_assert(Reduction::EntryWords == 16U);
                    static_assert(Layout::WorkWords >=
                        Reduction::TableWords + 128U * Reduction::EntryWords + 2U * BankWords);
                    auto basis = table[Reduction::TableWords];
                    Reduction::BuildTable(work, basis, work[Reduction::TableWords]);
                    // The same position and word are consecutive across byte keys.
                    WideReduce<32U>::template UnpackColumns<Reduction::Entries>(table, work);
                    Duplicate(basis.template ReinterpretCast<int32_t>(),
                              static_cast<int32_t>((Reduction::Entries - 1U) << PositionalKeyShift), BankWords);
                    PipeBarrier<PIPE_V>();
                } else {
                    static_assert(Layout::WorkWords >= (1U << (WindowBits - 1U)));
                    WideMul<Width, true, Rows, Batch>::template BuildFusedWindows<WindowBits>(work, table, work);
                }
            }
            InitializeMasks(masks);
        }
        for (uint32_t row = begin; row < end; row += Rows) {
            const uint32_t remaining = end - row;
            const uint32_t count = SingleTile ? remaining : TileCount(remaining);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ClearInputTail(left, right, count);
            Unpack(left, right, leaves);
            if constexpr (Width == 16U && !BatchChildren) {
                if (row != begin) {
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            if constexpr (BatchChildren) {
                EvaluateChildBatched<Layout>(leaves, work);
            } else if constexpr (GroupedStream64) {
                static_assert(Layout::WorkWords >= 4U * (Rows + BankWords));
                constexpr EvaluationTerm pairs[] = {{2U, 0U, 1U}, {8U, 6U, 7U}, {3U, 0U, 6U}, {4U, 1U, 7U}};
                EvaluateIndependent<1U>(leaves, work, pairs);
                EvaluateSum(leaves, work, 5U, 2U, 8U);
            } else {
                Evaluate(leaves, work);
            }
            if constexpr (Width == 8U || BatchChildren) {
                if (row != begin) {
                    // The multiplication borrows the previous output slot.
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
            constexpr bool SeparateParityBanks = BatchChildren || GroupedStream64;
            if constexpr (BatchChildren) {
                static_assert(Width == 16U && Batch == 3U && Leaves == 27U);
                // Odd spans keep the final parity in product2, adjacent to the
                // next mask. Start with the higher IO addresses to avoid overlap.
                // Even spans use product1, which is clear of both initial masks.
                constexpr bool OddSpans = Rows / BankWords % 2U == 1U;
                constexpr uint8_t OddSpanGroups[] = {0U, 2U, 4U, 7U, 1U, 3U, 5U, 6U, 8U};
                #pragma unroll 1
                for (uint32_t group = 0U; group < Leaves / Batch; ++group) {
                    const uint32_t leaf = Batch * (OddSpans ? OddSpanGroups[group] : group);
                    MultiplyLeaves<Batch, Layout, false, false, true, true, true, false, !OddSpans>(
                        Term(leaves, leaf), masks, work, arena);
                }
                PipeBarrier<PIPE_V>();
            } else {
                #pragma unroll 1
                for (uint32_t leaf = 0U; leaf < Leaves; leaf += Batch) {
                    MultiplyLeaves<Batch, Layout, false, false, SeparateParityBanks, SeparateParityBanks>(
                        Term(leaves, leaf), masks, work, arena);
                }
            }
            if constexpr (Width == 16U || FullProduct) {
                Interpolate<Layout, false, false, BatchChildren>(leaves, arena, work, foldConstant);
            }

            if (!SingleTile && remaining > Rows) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                LoadTile(a, b, left, right, row + Rows, TileCount(remaining - Rows));
            }
            auto product = leaves;
            if constexpr (!FullProduct) {
                if constexpr (Width == 8U) {
                    static_assert(!GroupedStream64 || Layout::IoWords >=
                        (3U * Words + 2U * Leaves / 3U) * Rows + 3U * BankWords);
                    Interpolate<Layout, Windowed && PositionalWindows, GroupedStream64, false, GroupedStream64>(
                        leaves, packed[Words * Rows], work, foldConstant);
                }
                product = ApplyFold<Windowed, SingleTile, BatchChildren, GroupedStream64>(
                    leaves, work, packed, table, terms, spillBits, quotient, geometric);
            }
            Reduction::template PackInterleavedColumns<OutputWords, InputRowsPerBlock>(packed, product);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(result[row * OutputWidth], packed.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * OutputWidth, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            if constexpr (SingleTile) {
                break;
            }
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool Windowed, bool Compact = false, bool BatchChildren = false, bool BankedPositionalFold = false>
    __aicore__ static inline Tensor ApplyFold(Tensor product, Tensor work, Tensor packed, Tensor table, uint32_t terms,
                                             uint32_t spillBits, SparseQuotientPlan quotient, GeometricPlan geometric)
    {
        if constexpr (Width == 8U) {
            constexpr uint32_t Span = Words * Rows;
            static_assert(Layout::WorkWords >= 4U * Span + 2U * Rows);
            if constexpr (Windowed) {
                if constexpr (PositionalWindows) {
                    return ApplyPositionalWindows<BankedPositionalFold>(product, work, packed, table);
                } else {
                    return WideMul<Width, true, Rows, Batch>::template ReduceFusedWindows<
                        4U * Span + 2U * Rows, WindowBits>(product, work, table);
                }
            }
            if (geometric.gap != 0U) {
                Reduction::template ApplyReductionPlan<Rows, false>(
                    product, product[Span], work, work[Span], work[2U * Span], geometric);
                return product;
            }
            if (quotient.count != 0U) {
                Reduction::template ApplyReductionPlan<Rows>(
                    product, product[Span], work, work[Span], work[2U * Span], quotient);
                return product;
            }
            if constexpr (Compact) {
                return FoldCompactSparse(product, work, table, terms, spillBits);
            }
        }
        if constexpr (Width == 16U) {
            static_assert(Layout::WorkWords >= 3U * Words * Rows + BankWords);
            // Each shifted contribution is XORed with the low product.
            // The indexed fold shares the spill slot with the XOR scratch,
            // keeping both the shifted words and intersections bank-separated.
            work = SelectBank(work, product);
            if constexpr (BatchChildren) {
                return FoldBatchedChildren(product, work, table, terms, spillBits);
            } else {
                Reduction::template FoldSparse<true, true, true, true>(product, work, terms, table, spillBits);
            }
        } else {
            Reduction::template FoldSparse<true, true, true>(product, work, terms, table, spillBits);
        }
        return product;
    }

    __aicore__ static inline Tensor FoldBatchedChildren(Tensor product, Tensor work, Tensor table,
                                                       uint32_t terms, uint32_t spillBits)
    {
        constexpr uint32_t Span = Words * Rows;
        constexpr uint32_t CarrySpan = Span - Rows;
        constexpr auto Repeats = static_cast<uint8_t>(Rows / BankWords);
        static_assert(Width == 16U && Layout::WorkWords >= 3U * Span + BankWords &&
                      Layout::LeafWords >= 3U * Span);
        auto high = product[Span];
        auto shifted = work;
        auto carry = work[Span];
        auto alternate = high[Span];
        auto scratch = work[2U * Span];
        auto remainder = product;
        // Both remainder slots are opposite the shifted contribution in UB.
        for (uint32_t pending = terms; pending != 0U; pending &= pending - 1U) {
            const auto bit = static_cast<uint32_t>(__builtin_ctz(pending));
            ShiftLeft<uint32_t, false>(shifted, high, bit, uint64_t{64}, Words * Repeats, UnaryRepeatParams());
            ShiftRight<uint32_t, false>(carry, high, 32U - bit, uint64_t{64}, (Words - 1U) * Repeats,
                UnaryRepeatParams());
            PipeBarrier<PIPE_V>();
            BitOr<CarrySpan>(shifted[Rows], shifted[Rows], carry);
            PipeBarrier<PIPE_V>();
            BitXor<Span>(alternate, remainder, shifted, scratch);
            auto previous = remainder;
            remainder = alternate;
            alternate = previous;
        }
        if (spillBits != 0U) {
            Reduction::FoldSpill(remainder, high[CarrySpan], work, table, spillBits);
        }
        return remainder;
    }

    __aicore__ static inline Tensor FoldCompactSparse(Tensor product, Tensor work, Tensor table,
                                                       uint32_t terms, uint32_t spillBits)
    {
        constexpr uint32_t Span = 2U * Rows;
        constexpr auto Repeats = static_cast<uint8_t>(Rows / BankWords);
        static_assert(Layout::WorkWords >= 8U * Span);
        auto high = product[Span];
        auto shifted = work;
        auto carry = work[Span];
        auto alternate = work[2U * Span];
        auto scratch = work[3U * Span];
        auto remainder = product;
        // The constant term was merged into the low half during interpolation.
        // Alternate the outputs so the two inputs of each XOR stay live.
        for (uint32_t pending = terms; pending != 0U; pending &= pending - 1U) {
            const auto bit = static_cast<uint32_t>(__builtin_ctz(pending));
            ShiftLeft<uint32_t, false>(shifted, high, bit, uint64_t{64}, 2U * Repeats, UnaryRepeatParams());
            ShiftRight<uint32_t, false>(carry, high, 32U - bit, uint64_t{64}, Repeats, UnaryRepeatParams());
            PipeBarrier<PIPE_V>();
            BitOr<Rows>(shifted[Rows], shifted[Rows], carry);
            PipeBarrier<PIPE_V>();
            BitXor<Span>(alternate, remainder, shifted, scratch);
            auto previous = remainder;
            remainder = alternate;
            alternate = previous;
        }
        if (spillBits != 0U) {
            Reduction::FoldSpill(remainder, high[Rows], work[4U * Span], table, spillBits);
        }
        return remainder;
    }

    __aicore__ static inline void FoldCompactShort(Tensor product, Tensor work, Tensor table,
                                                     uint32_t terms, uint32_t spillBits)
    {
        const uint32_t afterFirst = terms & (terms - 1U);
        const uint32_t afterSecond = afterFirst & (afterFirst - 1U);
        if (afterSecond != 0U && (afterSecond & (afterSecond - 1U)) == 0U) {
            const uint32_t shifts[] = {static_cast<uint32_t>(__builtin_ctz(terms)),
                                       static_cast<uint32_t>(__builtin_ctz(afterFirst)),
                                       static_cast<uint32_t>(__builtin_ctz(afterSecond))};
            FoldCompactThreeTerms(product, product[2U * Rows], work, shifts);
            Reduction::FoldSpill(product, product[3U * Rows], work, table, spillBits);
            return;
        }
        Reduction::template FoldSparse<true, true, true>(product, work, terms, table, spillBits);
    }

    __aicore__ static inline void FoldCompactThreeTerms(Tensor product, Tensor high, Tensor work,
                                                        const uint32_t (&shifts)[3])
    {
        constexpr uint32_t Span = 2U * Rows;
        constexpr auto Repeats = static_cast<uint8_t>(Rows / BankWords);
        static_assert(Layout::WorkWords >= 9U * Span + BankWords);
        auto carry = SelectBank(work[3U * Span], work);
        auto pairs = work[5U * Span];
        auto intersections = SelectBank(work[7U * Span], pairs);
        #pragma unroll
        for (uint32_t i = 0U; i < 3U; ++i) {
            ShiftLeft<uint32_t, false>(work[i * Span], high, shifts[i], uint64_t{64}, 2U * Repeats,
                UnaryRepeatParams());
            ShiftRight<uint32_t, false>(carry[i * Rows], high, 32U - shifts[i], uint64_t{64}, Repeats,
                UnaryRepeatParams());
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t i = 0U; i < 3U; ++i) {
            auto upper = work[i * Span + Rows];
            BitOr<Rows>(upper, upper, carry[i * Rows]);
        }
        PipeBarrier<PIPE_V>();
        // Both pairwise combinations have independent sources and destinations.
        Intersection<2U>(intersections, product, work);
        BitOr<Span>(pairs, product, work);
        Intersection<2U>(intersections[Span], work[Span], work[2U * Span]);
        BitOr<Span>(pairs[Span], work[Span], work[2U * Span]);
        PipeBarrier<PIPE_V>();
        FinishIntersections<4U>(pairs, intersections);
        BitXor<Span>(product, pairs, pairs[Span], intersections);
    }

    template <bool KeyMajor>
    __aicore__ static inline void BuildFiveBlockTable(Tensor staging, Tensor table, Tensor basis,
        uint32_t polynomialLow, uint32_t polynomialHigh)
    {
        using Five = FiveBlockFold64Layout;
        using WindowTable = WideReduce<8U, Rows, Five::TableColumns>;
        constexpr uint32_t TableAt = Five::IoWords + Five::LeafWords + Five::MaskWords + Five::WorkWords;
        constexpr uint32_t BroadcastAt = Five::TableWords + Five::TableWords / 2U;
        static_assert(Five::TableColumns == WindowTable::EntryWords && Five::Windows * Five::WindowBits == 63U);
        static_assert(Five::WindowBits * Five::TableColumns <= Five::ExtraWords &&
            BroadcastAt + 2U * BankWords <= TableAt);
        static_assert(!KeyMajor || 4U * Five::MainRows + BroadcastAt - Five::TableWords + 2U * BankWords <=
            Five::IoWords);

        const uint64_t polynomial = static_cast<uint64_t>(polynomialHigh) << 32U | polynomialLow;
        uint64_t power = polynomial;
        auto powers = basis.template ReinterpretCast<uint64_t>();
        #pragma unroll 1
        for (uint32_t digit = 0; digit < Five::Windows; ++digit) {
            #pragma unroll
            for (uint32_t bit = 0; bit < Five::WindowBits; ++bit) {
                powers.SetValue(bit * (Five::TableColumns / 2U) + digit, power);
                power = (power << 1U) ^ ((uint64_t{0} - (power >> 63U)) & polynomial);
            }
        }
        #pragma unroll
        for (uint32_t bit = 0; bit < Five::WindowBits; ++bit) {
            powers.SetValue(bit * (Five::TableColumns / 2U) + Five::Windows, 0U);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if constexpr (KeyMajor) {
            WindowTable::template BuildTable<false, BroadcastAt - Five::TableWords, Five::WindowBits>(
                table, basis, staging);
        } else {
            WindowTable::template BuildTable<false, BroadcastAt - Five::TableWords, Five::WindowBits>(
                staging, basis, staging[Five::TableWords]);
            WideReduce<32U>::template UnpackColumns<Five::TableEntries>(table, staging);
            Duplicate(basis.template ReinterpretCast<int32_t>(),
                static_cast<int32_t>((Five::TableEntries - 1U) << PositionalKeyShift), BankWords);
        }
    }

    template <bool Tail, bool KeyMajor>
    __aicore__ static inline void RunFiveBlockTile(GlobalTensor<uint8_t> a, GlobalTensor<uint8_t> b,
        GlobalTensor<uint8_t> y, uint32_t row, uint32_t count, uint32_t nextCount, bool pendingWriteback,
        Tensor arena, Tensor masks, Tensor table, Tensor offsetMask)
    {
        using Five = FiveBlockFold64Layout;
        constexpr uint32_t InterpolationSlot = 3U * Rows + BankWords;
        static_assert(Width == 8U && (Tail ? Rows == Five::TailRows : Rows == Five::MainRows));
        static_assert(Batch == 3U && Leaves == 9U && 9U * Rows + BankWords <= Five::LeafWords);
        static_assert(3U * InterpolationSlot <= Five::WorkWords &&
            4U * Five::MainRows + InterpolationSlot <= Five::IoWords);
        static_assert(10U * Rows <= Five::WorkWords);
        auto right = arena[2U * Five::MainRows];
        auto packed = arena[4U * Five::MainRows];
        auto leaves = arena[Five::IoWords];
        auto work = masks[Five::MaskWords];

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ClearInputTail(arena, right, count);
        Unpack(arena, right, leaves);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        constexpr EvaluationTerm Pairs[] = {{2U, 0U, 1U}, {8U, 6U, 7U}, {3U, 0U, 6U}, {4U, 1U, 7U}};
        EvaluateIndependent<1U>(leaves, work, Pairs);
        EvaluateSum(leaves, work, 5U, 2U, 8U);
        if (pendingWriteback) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        // The pairs on each side of the bank gap are contiguous.
        #pragma unroll 1
        for (uint32_t leaf = 0U; leaf < 8U; leaf += 2U) {
            MultiplyLeaves<2U, Five, false, false, true, true>(Term(leaves, leaf), masks, work, arena);
        }
        MultiplyLeaves<1U, Five, false, false, true, true>(Term(leaves, 8U), masks, work, arena);
        if constexpr (!Tail) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            LoadTile(a, b, arena, right, row + Rows, nextCount);
        }
        // Work holds the shifts and first intersection. The second intersection
        // borrows packed storage while the next DMA fills the two input slots.
        Interpolate<Five, true, true, false, true, false, false, false, true>(
            leaves, work, work[2U * InterpolationSlot], false, {}, packed);
        BuildFiveBlockIndices<KeyMajor>(leaves, work, offsetMask);
        ApplyFiveBlockWindows<KeyMajor>(leaves, packed, work, table);
        Reduction::template PackInterleavedColumns<2U, 4U>(packed, leaves);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(y[row * Width], packed.template ReinterpretCast<uint8_t>(),
            DataCopyExtParams{1, count * Width, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool KeyMajor>
    __aicore__ static inline void BuildFiveBlockIndices(Tensor leaves, Tensor indices, Tensor offsetMask)
    {
        using Five = FiveBlockFold64Layout;
        constexpr auto Repeats = static_cast<uint8_t>(Rows / BankWords);
        constexpr uint32_t IndexShift = KeyMajor ? 6U : PositionalKeyShift;
        static_assert(!KeyMajor || (1U << IndexShift) == Five::TableColumns * sizeof(uint32_t));
        constexpr int32_t RightShifts[] = {9, 18, 27, 4, 13, 22};
        auto highLow = Term(leaves, 2U);
        auto highHigh = Term(leaves, 7U);
        auto carry = indices[Five::Windows * Rows];
        ShiftLeft<uint32_t, false>(indices, highLow, IndexShift, uint64_t{64}, Repeats, UnaryRepeatParams());
        #pragma unroll
        for (uint32_t digit = 1U; digit < Five::Windows; ++digit) {
            const int32_t shift = RightShifts[digit - 1U] - static_cast<int32_t>(IndexShift);
            if (shift >= 0) {
                ShiftRight<uint32_t, false>(indices[digit * Rows], digit < 4U ? highLow : highHigh,
                    static_cast<uint32_t>(shift), uint64_t{64}, Repeats, UnaryRepeatParams());
            } else {
                ShiftLeft<uint32_t, false>(indices[digit * Rows], highHigh,
                    static_cast<uint32_t>(-shift), uint64_t{64}, Repeats, UnaryRepeatParams());
            }
        }
        ShiftLeft<uint32_t, false>(carry, highHigh, 5U + IndexShift, uint64_t{64}, Repeats, UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        // The fourth window straddles H0/H1. All indices are byte offsets.
        auto crossWord = indices[3U * Rows];
        BitOr<Rows>(crossWord, crossWord, carry);
        PipeBarrier<PIPE_V>();
        auto bits = indices.template ReinterpretCast<uint16_t>();
        And<uint16_t, false>(bits, bits, offsetMask.template ReinterpretCast<uint16_t>(), uint64_t{128},
            static_cast<uint8_t>(Five::Windows * Repeats), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Planes>
    __aicore__ static inline void SubtractFiveBlockIntersections(Tensor dest, Tensor unions, Tensor intersections)
    {
        Sub<int16_t, false>(dest.template ReinterpretCast<int16_t>(), unions.template ReinterpretCast<int16_t>(),
            intersections.template ReinterpretCast<int16_t>(), uint64_t{128},
            static_cast<uint8_t>(Planes * Rows / BankWords), BinaryRepeatParams());
    }

    template <bool KeyMajor>
    __aicore__ static inline void ApplyFiveBlockWindows(Tensor leaves, Tensor packed, Tensor indices, Tensor table)
    {
        using Five = FiveBlockFold64Layout;
        constexpr uint32_t FirstGroup = 4U;
        constexpr uint32_t SecondGroup = Five::Windows - FirstGroup;
        constexpr uint32_t ColumnBytes = (KeyMajor ? 1U : Five::TableEntries) * sizeof(uint32_t);
        constexpr uint32_t WindowBytes = 2U * ColumnBytes;
        constexpr uint32_t HighThreeAt = Five::Windows * Rows + 2U * BankWords;
        constexpr auto Repeats = static_cast<uint8_t>(Rows / BankWords);
        static_assert(Width == 8U && Batch == 3U && Leaves == 9U && SecondGroup == 3U);
        static_assert(Rows == Five::MainRows || Rows == Five::TailRows);
        static_assert(Five::Bytes == 195072U && 4U * Five::MainRows + FirstGroup * Rows <= Five::IoWords);
        static_assert(HighThreeAt + SecondGroup * Rows <= Five::WorkWords);
        static_assert(9U * Rows + BankWords <= Five::LeafWords);
        static_assert(Five::Windows * WindowBytes <= Five::TableWords * sizeof(uint32_t));
        static_assert(Rows % (2U * BankWords) == BankWords);

        // The index already includes the key stride. Add the column displacement within each group.
        auto offsets = indices.template ReinterpretCast<int32_t>();
        #pragma unroll
        for (uint32_t index = 1U; index < FirstGroup; ++index) {
            auto plane = offsets[index * Rows];
            Adds<int32_t, false>(plane, plane, static_cast<int32_t>(index * WindowBytes),
                uint64_t{64}, Repeats, UnaryRepeatParams());
        }
        #pragma unroll
        for (uint32_t index = 1U; index < SecondGroup; ++index) {
            auto plane = offsets[(FirstGroup + index) * Rows];
            Adds<int32_t, false>(plane, plane, static_cast<int32_t>(index * WindowBytes),
                uint64_t{64}, Repeats, UnaryRepeatParams());
        }
        PipeBarrier<PIPE_V>();

        // The preceding tile's writeback and this tile's interpolation have retired.
        auto lowFour = Term(leaves, 2U);
        auto lowThree = Term(leaves, 6U);
        auto highFour = packed;
        auto highThree = indices[HighThreeAt];
        auto secondOffsets = indices[FirstGroup * Rows];
        Gather(lowFour, table, indices, 0U, FirstGroup * Rows);
        Gather(lowThree, table, secondOffsets, 2U * FirstGroup * ColumnBytes, SecondGroup * Rows);
        Gather(highFour, table, indices, ColumnBytes, FirstGroup * Rows);
        Gather(highThree, table, secondOffsets, (2U * FirstGroup + 1U) * ColumnBytes, SecondGroup * Rows);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});

        auto lowWord = Term(leaves, 0U);
        auto highWord = Term(leaves, 1U);
        auto lowIntersections = indices;
        auto highIntersections = indices[4U * Rows + BankWords];

        // First layer pairs windows 0..2 with 4..6 and window 3 with the old low product.
        Intersection<3U>(lowIntersections, lowFour, lowThree);
        Intersection(lowIntersections[3U * Rows], lowFour[3U * Rows], lowWord);
        Intersection<3U>(highIntersections, highFour, highThree);
        PipeBarrier<PIPE_V>();

        BitOr<3U * Rows>(lowFour, lowFour, lowThree);
        BitOr<Rows>(lowFour[3U * Rows], lowFour[3U * Rows], lowWord);
        BitOr<3U * Rows>(highFour, highFour, highThree);
        PipeBarrier<PIPE_V>();

        // Retired windows 4..6 supply disjoint destinations for the remaining pairs.
        FinishIntersections<2U, false>(lowFour, lowIntersections);
        SubtractFiveBlockIntersections<2U>(lowThree, lowFour[2U * Rows], lowIntersections[2U * Rows]);
        FinishIntersections<2U, false>(highFour, highIntersections);
        SubtractFiveBlockIntersections<1U>(highThree, highFour[2U * Rows], highIntersections[2U * Rows]);
        Intersection(highThree[2U * Rows], highFour[3U * Rows], highWord);
        BitOr<Rows>(highThree[Rows], highFour[3U * Rows], highWord);
        PipeBarrier<PIPE_V>();

        FinishIntersections<1U, false>(highThree[Rows], highThree[2U * Rows]);
        PipeBarrier<PIPE_V>();

        // Combine matching pairs in two contiguous planes per word.
        auto lowPairs = indices;
        auto highPairs = indices[2U * Rows];
        auto highPairIntersections = lowFour[2U * Rows];
        BitOr<2U * Rows>(lowPairs, lowFour, lowThree);
        BitOr<2U * Rows>(highPairs, highFour, highThree);
        Intersection<2U>(highIntersections, lowFour, lowThree);
        Intersection<2U>(highPairIntersections, highFour, highThree);
        PipeBarrier<PIPE_V>();

        FinishIntersections<2U, false>(lowPairs, highIntersections);
        FinishIntersections<2U, false>(highPairs, highPairIntersections);
        PipeBarrier<PIPE_V>();

        // Reuse the two retired low-word spans to merge into adjacent T0/T1.
        BitOr<Rows>(lowFour, lowPairs, lowPairs[Rows]);
        BitOr<Rows>(lowFour[Rows], highPairs, highPairs[Rows]);
        Intersection(lowThree, lowPairs, lowPairs[Rows]);
        Intersection(lowThree[Rows], highPairs, highPairs[Rows]);
        PipeBarrier<PIPE_V>();

        SubtractFiveBlockIntersections<2U>(lowWord, lowFour, lowThree);
        PipeBarrier<PIPE_V>();
    }

    template <bool SplitBanks = false>
    __aicore__ static inline Tensor ApplyPositionalWindows(Tensor product, Tensor indices, Tensor contributions,
                                                            Tensor table)
    {
        // Eight byte positions are independent. Reuse the writeback area
        // before packing the result, while the next input fills its own slots.
        constexpr uint32_t Count = Width * Rows;
        constexpr uint32_t WordTableBytes = Reduction::Entries * sizeof(uint32_t);
        static_assert(Width == 8U && Layout::IoWords >= 2U * Words * Rows + Count);
        static_assert(Layout::WorkWords >= Count + Count / 2U + BankWords);
        static_assert(Layout::TableWords >= Reduction::TableWords + 8U * BankWords);
        static_assert(!SplitBanks || Layout::IoWords >= 2U * Words * Rows + Count + BankWords);
        static_assert(!SplitBanks || Layout::WorkWords >= Count + Count / 2U + Words * Rows);
        static_assert(!SplitBanks || Layout::LeafWords >= Words * Rows + Count / 2U + BankWords);
        // Interpolation leaves a full normal-mode vector mask active.
        constexpr auto Repeats = static_cast<uint8_t>(Rows / BankWords);
        auto high = product[Words * Rows];
        auto highEnd = Term(product, 7U);
        #pragma unroll
        for (uint32_t digit = 0; digit < Width; ++digit) {
            auto column = digit < 4U ? high : highEnd;
            auto offset = indices[digit * Rows];
            if (digit % 4U == 0U) {
                ShiftLeft<uint32_t, false>(offset, column, PositionalKeyShift, uint64_t{64}, Repeats,
                    UnaryRepeatParams());
            } else {
                ShiftRight<uint32_t, false>(offset, column, 8U * (digit % 4U) - PositionalKeyShift,
                    uint64_t{64}, Repeats, UnaryRepeatParams());
            }
        }
        PipeBarrier<PIPE_V>();
        auto bits = indices.template ReinterpretCast<uint16_t>();
        auto mask = table[Reduction::TableWords].template ReinterpretCast<uint16_t>();
        And<uint16_t, false>(bits, bits, mask, uint64_t{128}, static_cast<uint8_t>(Count / BankWords),
            BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        auto offsets = indices.template ReinterpretCast<int32_t>();
        #pragma unroll
        for (uint32_t digit = 1; digit < Width; ++digit) {
            auto digitOffsets = offsets[digit * Rows];
            Adds<int32_t, false>(digitOffsets, digitOffsets, static_cast<int32_t>(digit * Words * WordTableBytes),
                uint64_t{64}, Repeats, UnaryRepeatParams());
        }
        PipeBarrier<PIPE_V>();
        auto partial = indices[Count];
        auto remainder = partial[Count / 2U];
        auto scratch = SplitBanks ? product[Words * Rows] : partial;
        auto upper = contributions[Count / 2U + BankWords];
        #pragma unroll
        for (uint32_t word = 0; word < Words; ++word) {
            if constexpr (SplitBanks) {
                // The offset vectors are complete. Put the two gathered halves
                // on opposite banks and use retired product words for intersections.
                Gather(contributions, table, indices, word * WordTableBytes, Count / 2U);
                Gather(upper, table, indices[Count / 2U], word * WordTableBytes, Count / 2U);
            } else {
                Gather(contributions, table, indices, word * WordTableBytes, Count);
            }
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            auto low = product[word * Rows];
            if constexpr (SplitBanks) {
                BitXor<4U * Rows>(partial, contributions, upper, scratch);
                BitXor<2U * Rows>(contributions, partial, partial[2U * Rows], scratch);
                BitXor<Rows>(partial, contributions, contributions[Rows], scratch);
                BitXor<Rows>(remainder[word * Rows], low, partial, scratch);
            } else {
                BitXor<4U * Rows, true>(contributions, contributions, contributions[4U * Rows], scratch);
                BitXor<2U * Rows, true>(contributions, contributions, contributions[2U * Rows], scratch);
                BitXor<Rows, true>(contributions, contributions, contributions[Rows], scratch);
                BitXor<Rows, true>(low, low, contributions, scratch);
            }
        }
        return SplitBanks ? remainder : product;
    }

    __aicore__ static inline uint32_t TileCount(uint32_t remaining)
    {
        return remaining < Rows ? remaining : Rows;
    }

    template <bool Fence = true>
    __aicore__ static inline void ClearInputTail(Tensor left, Tensor right, uint32_t count)
    {
        if (count < Rows) {
            // LoadTile clears the partial DMA block. Clear the remaining
            // blocks before transposing the fixed number of vector repeats.
            const uint32_t loadedWords = ((count + InputRowsPerBlock - 1U) & ~(InputRowsPerBlock - 1U)) * Words;
            const uint32_t tailWords = Rows * Words - loadedWords;
            if (tailWords != 0U) {
                Duplicate(left[loadedWords].template ReinterpretCast<int32_t>(), 0, tailWords);
                Duplicate(right[loadedWords].template ReinterpretCast<int32_t>(), 0, tailWords);
                if constexpr (Fence) {
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    }

    __aicore__ static inline void LoadTile(GlobalTensor<uint8_t> first, GlobalTensor<uint8_t> second,
                                          Tensor left, Tensor right, uint32_t row, uint32_t count)
    {
        const auto tailBytes = static_cast<uint8_t>(
            ((InputRowsPerBlock - count % InputRowsPerBlock) % InputRowsPerBlock) * Width);
        const DataCopyPadExtParams<uint8_t> padding{tailBytes != 0U, 0, tailBytes, 0};
        const DataCopyExtParams transfer{1, count * Width, 0, 0, 0};
        DataCopyPad(left.template ReinterpretCast<uint8_t>(), first[row * Width], transfer, padding);
        DataCopyPad(right.template ReinterpretCast<uint8_t>(), second[row * Width], transfer, padding);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    template <bool Opposite = true>
    __aicore__ static inline Tensor SelectBank(Tensor buffer, Tensor other)
    {
        constexpr auto BankBit = BankWords * sizeof(uint32_t);
        const bool sameBank = ((buffer.GetPhyAddr() ^ other.GetPhyAddr()) & BankBit) == 0U;
        return buffer[sameBank == Opposite ? BankWords : 0U];
    }

    __aicore__ static inline Tensor Term(Tensor leaves, uint32_t index)
    {
        return leaves[index * Rows + (Width >= 8U && Batch == 3U && index >= 2U * Leaves / 3U ? BankWords : 0U)];
    }

    template <uint32_t ActiveLeaves = Batch>
    __aicore__ static inline void InitializeMasks(Tensor masks)
    {
        constexpr uint32_t CoefficientMasks[] = {0x49249249U, 0x92492492U, 0x24924924U, 0x9249U, 0x2492U, 0x4924U};
        constexpr auto Repeats = static_cast<uint8_t>(ActiveLeaves * Rows / BankWords + 1U);
        #pragma unroll
        for (uint32_t phase = 0U; phase < 6U; ++phase) {
            auto block = masks[8U * phase].template ReinterpretCast<int32_t>();
            Duplicate<int32_t, true>(block, static_cast<int32_t>(CoefficientMasks[phase]),
                uint64_t{8}, Repeats, 1U, 8U);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline uint32_t OperandTerm(uint32_t limb)
    {
        if constexpr (Width == 4U) {
            return limb;
        } else if constexpr (Width == 8U) {
            return (limb & 1U) * (2U * Leaves / 3U) + (limb >> 1U);
        }
        return (limb & 1U) * 18U + ((limb >> 1U) & 1U) * 3U + (limb >> 2U);
    }

    __aicore__ static inline void Unpack(Tensor a, Tensor b, Tensor leaves)
    {
        uint64_t input[16];
        uint64_t output[16];
        #pragma unroll
        for (uint32_t block = 0; block < 8U; ++block) {
            input[2U * block] = a[block * 8U].GetPhyAddr();
            input[2U * block + 1U] = b[block * 8U].GetPhyAddr();
        }
        #pragma unroll
        for (uint32_t column = 0; column < 16U; ++column) {
            constexpr uint32_t Limbs = 2U * Words;
            const uint32_t limb = column % Limbs;
            const uint32_t term = OperandTerm(limb);
            output[column] = Term(leaves, term)[(column / Limbs) * 8U].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(output, input,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(Rows / (8U * InputRowsPerBlock)),
                InputRowsPerBlock, 8U});
        PipeBarrier<PIPE_V>();
    }

    template <bool FoldConstant = false, bool BankedCross = false, bool SeparateOutput = false>
    __aicore__ static inline void InterpolateNarrow(Tensor leaves, Tensor io, Tensor work, Tensor output = {})
    {
        static_assert(!BankedCross || (!FoldConstant && Layout::WorkWords >= 2U * Rows + BankWords));
        static_assert(!SeparateOutput || !FoldConstant);
        auto low = leaves;
        auto high = Term(leaves, 1U);
        auto cross = Term(leaves, 2U);
        auto shared = FoldConstant ? low : BankedCross ? SelectBank(io, cross) : io;
        BitXor<Rows, FoldConstant>(shared, low, high, work);
        if constexpr (BankedCross) {
            // Keep the two reads on different banks and leave the mixed
            // leaf untouched until both reads finish.
            auto combined = work[Rows + BankWords];
            BitXor<Rows>(combined, cross, shared, work);
            cross = combined;
        } else {
            BitXor<Rows, true>(cross, cross, shared, work);
        }
        constexpr auto Repeats = static_cast<uint8_t>(Rows / BankWords);
        auto lowShift = SelectBank(io, low);
        // Keep both corrections in the same order as the two product planes.
        auto highShift = lowShift[Rows];
        ShiftLeft<uint32_t, false>(lowShift, cross, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
        ShiftRight<uint32_t, false>(highShift, cross, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        if constexpr (FoldConstant) {
            // Fold H into L using the shared outer product and both disjoint halfwords.
            BitOr<Rows>(lowShift, lowShift, highShift);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (SeparateOutput) {
            BitXor<2U * Rows>(output, low, lowShift, work);
        } else {
            BitXor<2U * Rows, true>(low, low, lowShift, work);
        }
    }

    template <uint32_t Count>
    __aicore__ static inline void BitOr(Tensor dest, Tensor first, Tensor second)
    {
        Or<uint16_t, false>(dest.template ReinterpretCast<uint16_t>(), first.template ReinterpretCast<uint16_t>(),
            second.template ReinterpretCast<uint16_t>(), uint64_t{128}, static_cast<uint8_t>(Count / BankWords),
            BinaryRepeatParams());
    }

    template <uint32_t Count, bool Aliased = false>
    __aicore__ static inline void BitXor(Tensor dest, Tensor first, Tensor second, Tensor work)
    {
        auto intersection = SelectBank(work, dest);
        And<uint16_t, false>(intersection.template ReinterpretCast<uint16_t>(),
            first.template ReinterpretCast<uint16_t>(), second.template ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(Count / BankWords), BinaryRepeatParams());
        if constexpr (Aliased) {
            PipeBarrier<PIPE_V>();
        }
        BitOr<Count>(dest, first, second);
        PipeBarrier<PIPE_V>();
        auto bits = dest.template ReinterpretCast<int16_t>();
        Sub<int16_t, false>(bits, bits, intersection.template ReinterpretCast<int16_t>(), uint64_t{128},
            static_cast<uint8_t>(Count / BankWords), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Planes = 1U>
    __aicore__ static inline void EvaluateSum(Tensor leaves, Tensor work, uint32_t dest, uint32_t a, uint32_t b)
    {
        BitXor<Planes * Rows>(Term(leaves, dest), Term(leaves, a), Term(leaves, b), work);
    }

    template <bool PairMiddle = false>
    __aicore__ static inline void Evaluate(Tensor leaves, Tensor work)
    {
        if constexpr (Width == 8U) {
            EvaluateSum(leaves, work, 2U, 0U, 1U);
            EvaluateSum(leaves, work, 8U, 6U, 7U);
            if constexpr (PairMiddle) {
                EvaluateSum<2U>(leaves, work, 3U, 0U, 6U);
            } else {
                EvaluateSum(leaves, work, 3U, 0U, 6U);
                EvaluateSum(leaves, work, 4U, 1U, 7U);
            }
            EvaluateSum(leaves, work, 5U, 2U, 8U);
            return;
        }
        // Lay out the low, mixed and high leaves of each 16-bit product
        // group together, so interpolation can combine whole planes.
        EvaluateSum<2U>(leaves, work, 9U, 0U, 18U);
        EvaluateSum<2U>(leaves, work, 12U, 3U, 21U);
        EvaluateSum<2U>(leaves, work, 6U, 0U, 3U);
        EvaluateSum<2U>(leaves, work, 24U, 18U, 21U);
        EvaluateSum<2U>(leaves, work, 15U, 6U, 24U);
        EvaluateSum(leaves, work, 2U, 0U, 1U);
        EvaluateSum(leaves, work, 20U, 18U, 19U);
        EvaluateSum(leaves, work, 11U, 2U, 20U);
        EvaluateSum(leaves, work, 5U, 3U, 4U);
        EvaluateSum(leaves, work, 23U, 21U, 22U);
        EvaluateSum(leaves, work, 14U, 5U, 23U);
        EvaluateSum(leaves, work, 8U, 2U, 5U);
        EvaluateSum(leaves, work, 26U, 20U, 23U);
        EvaluateSum(leaves, work, 17U, 8U, 26U);
    }

    template <uint32_t Count, bool Prebanked = false>
    __aicore__ static inline void Mask(Tensor dest, Tensor src, Tensor masks, uint32_t phase)
    {
        auto mask = masks[8U * phase];
        if constexpr (!Prebanked) {
            mask = SelectBank(mask, src);
        }
        And<uint16_t, false>(dest.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
            mask.template ReinterpretCast<uint16_t>(), uint64_t{128}, static_cast<uint8_t>(Count / BankWords),
            BinaryRepeatParams{1U, 1U, 0U, 8U, 8U, 8U});
    }

    struct EvaluationTerm {
        uint32_t dest;
        uint32_t first;
        uint32_t second;
    };

    template <uint32_t Planes, uint32_t Count>
    __aicore__ static inline void EvaluateIndependent(Tensor leaves, Tensor work,
                                                     const EvaluationTerm (&terms)[Count])
    {
        constexpr uint32_t Span = Planes * Rows;
        constexpr uint32_t Slot = Span + BankWords;
        #pragma unroll
        for (uint32_t i = 0U; i < Count; ++i) {
            auto dest = Term(leaves, terms[i].dest);
            auto first = Term(leaves, terms[i].first);
            auto second = Term(leaves, terms[i].second);
            auto intersection = SelectBank(work[i * Slot], dest);
            Intersection<Planes>(intersection, first, second);
            BitOr<Span>(dest, first, second);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t i = 0U; i < Count; ++i) {
            auto dest = Term(leaves, terms[i].dest);
            FinishIntersections<Planes, false>(dest, SelectBank(work[i * Slot], dest));
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename Bounds>
    __aicore__ static inline void EvaluateChildBatched(Tensor leaves, Tensor work)
    {
        static_assert(Width == 16U && Bounds::WorkWords >= 4U * (2U * Rows + BankWords));
        // Each group has disjoint destinations and reads only completed terms.
        constexpr EvaluationTerm OperandPairs[] = {{9U, 0U, 18U}, {12U, 3U, 21U}, {6U, 0U, 3U}, {24U, 18U, 21U}};
        constexpr EvaluationTerm HalfwordPairs[] = {{2U, 0U, 1U}, {20U, 18U, 19U}, {5U, 3U, 4U}, {23U, 21U, 22U}};
        constexpr EvaluationTerm CrossPairs[] = {{11U, 2U, 20U}, {14U, 5U, 23U}, {8U, 2U, 5U}, {26U, 20U, 23U}};
        EvaluateIndependent<2U>(leaves, work, OperandPairs);
        EvaluateIndependent<1U>(leaves, work, HalfwordPairs);
        EvaluateSum<2U>(leaves, work, 15U, 6U, 24U);
        EvaluateIndependent<1U>(leaves, work, CrossPairs);
        EvaluateSum(leaves, work, 17U, 8U, 26U);
    }

    template <uint32_t Count>
    __aicore__ static inline void Multiply(Tensor dest, Tensor a, Tensor b)
    {
        Mul<int32_t, false>(dest.template ReinterpretCast<int32_t>(), a.template ReinterpretCast<int32_t>(),
            b.template ReinterpretCast<int32_t>(), uint64_t{64}, static_cast<uint8_t>(Count / BankWords),
            BinaryRepeatParams());
    }

    template <uint32_t Count>
    __aicore__ static inline void AddBatch(Tensor dest, Tensor src)
    {
        auto sum = dest.template ReinterpretCast<int32_t>();
        Add<int32_t, false>(sum, sum, src.template ReinterpretCast<int32_t>(), uint64_t{64},
            static_cast<uint8_t>(3U * Count / BankWords), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t ActiveLeaves = Batch, typename Bounds = Layout, bool ReusesWriteback = false,
              bool ParallelMiddleProducts = false, bool SeparateParityBanks = false, bool SeparateOddPhases = false,
              bool EarlyMiddleProduct = false, bool FenceResult = true, bool ReuseMaskBanks = false>
    __aicore__ static inline void MultiplyLeaves(Tensor left, Tensor masks, Tensor work, Tensor io,
                                                bool pendingWriteback = false, Tensor spare = {})
    {
        constexpr uint32_t Count = ActiveLeaves * Rows;
        constexpr uint32_t Period = 2U * BankWords;
        constexpr uint32_t Stride = (Count + Period - 1U) / Period * Period;
        constexpr uint32_t ProductPad = Stride == Count ? BankWords : 0U;
        constexpr uint32_t SecondLeft = (ProductPad + 3U * Count + Period - 1U) / Period * Period;
        static_assert(!EarlyMiddleProduct || (!ReusesWriteback && !ParallelMiddleProducts));
        static_assert(FenceResult || (Width == 16U && EarlyMiddleProduct &&
            (Stride == Count ? SeparateParityBanks : SeparateOddPhases)));
        static_assert(!ReuseMaskBanks || (Stride == Count && SeparateParityBanks));
        static_assert(SecondLeft + Count + BankWords <= Bounds::IoWords);
        static_assert(5U * Count + (Stride - Count) + 2U * BankWords <= Bounds::WorkWords);
        static_assert(3U * Count / BankWords <= 255U);
        constexpr auto Repeats = static_cast<uint8_t>(Count / BankWords);
        auto first0 = SelectBank<false>(io, left);
        auto first1 = first0[SecondLeft];
        auto product0 = first0[ProductPad];
        auto product2 = product0[Count];
        auto product1 = product2[Count];
        auto second1 = SelectBank(work, first0);
        auto second2 = second1[Stride];
        auto partial0 = SelectBank(second2[Count], product0);
        auto partial2 = partial0[Count];
        auto partial1 = partial2[Count];
        // Whole pairs of bank spans keep all three sums on the left operand's
        // bank and all three products on the other bank.
        auto partialMasks = ReuseMaskBanks ? SelectBank(masks, left) : masks;
        auto productMasks = ReuseMaskBanks ? SelectBank<false>(masks, left) : masks;

        ShiftRight<uint32_t, false>(partial2, left, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
        Mask<Count, ReuseMaskBanks>(first0, left, partialMasks, 3U);
        Mask<Count, ReuseMaskBanks>(first1, left, partialMasks, 4U);
        PipeBarrier<PIPE_V>();
        // Both original halves have been read. The last left phase reuses
        // the packed operand, and the first right phase reuses a product slot.
        Mask<Count, ReuseMaskBanks>(left, left, partialMasks, 5U);
        Mask<Count, ReuseMaskBanks>(product2, partial2, partialMasks, 0U);
        Mask<Count, ReuseMaskBanks>(second1, partial2, partialMasks, 1U);
        Mask<Count, ReuseMaskBanks>(second2, partial2, partialMasks, 2U);
        PipeBarrier<PIPE_V>();

        Multiply<Count>(partial0, first0, product2);
        Multiply<Count>(partial1, first0, second1);
        Multiply<Count>(partial2, first0, second2);
        if constexpr (EarlyMiddleProduct) {
            // The result slot is free. Read the shared right operand before
            // the projection fence so the next group may overwrite it directly.
            Multiply<Count>(product1, first1, product2);
        }
        PipeBarrier<PIPE_V>();
        Mask<Count, ReuseMaskBanks>(partial0, partial0, partialMasks, 0U);
        Mask<Count, ReuseMaskBanks>(partial1, partial1, partialMasks, 1U);
        Mask<Count, ReuseMaskBanks>(partial2, partial2, partialMasks, 2U);

        Multiply<Count>(product0, left, second1);
        if constexpr (ReusesWriteback) {
            if (pendingWriteback) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        if constexpr (!EarlyMiddleProduct) {
            Multiply<Count>(product1, first1, product2);
        }
        auto middlePhase2 = product2;
        if constexpr (ParallelMiddleProducts) {
            // Preserve the shared right operand until both products finish.
            middlePhase2 = SelectBank(spare, product2);
        } else if constexpr (!EarlyMiddleProduct) {
            PipeBarrier<PIPE_V>();
        }
        Multiply<Count>(middlePhase2, left, product2);
        PipeBarrier<PIPE_V>();
        // The first two products contribute at most one to each digit after
        // projection. Each third product uses a class of at most five bits.
        // The final base-eight digit is at most seven, so there is no carry.
        Mask<Count, ReuseMaskBanks>(product0, product0, productMasks, 0U);
        Mask<Count, ReuseMaskBanks>(product1, product1, productMasks, 1U);
        Mask<Count, ReuseMaskBanks>(product2, middlePhase2, productMasks, 2U);
        PipeBarrier<PIPE_V>();
        AddBatch<Count>(partial0, product0);
        Multiply<Count>(product0, first1, second2);
        Multiply<Count>(product2, first1, second1);
        Multiply<Count>(product1, left, second2);
        PipeBarrier<PIPE_V>();
        AddBatch<Count>(partial0, product0);
        // The retired products are opposite the sums when each phase occupies whole bank pairs.
        constexpr bool ProjectToProducts = SeparateParityBanks && Stride == Count;
        constexpr bool ProjectOddPhases = SeparateOddPhases && Stride != Count;
        auto parity1 = ProjectToProducts ? product1 : ProjectOddPhases ? product2 : partial1;
        auto parity2 = ProjectToProducts ? product2 : ProjectOddPhases ? product0 : partial2;
        Mask<Count, ReuseMaskBanks>(partial0, partial0, partialMasks, 0U);
        Mask<Count, ReuseMaskBanks>(parity1, partial1, partialMasks, 1U);
        Mask<Count, ReuseMaskBanks>(parity2, partial2, partialMasks, 2U);
        PipeBarrier<PIPE_V>();
        BitOr<Count>(left, partial0, parity2);
        PipeBarrier<PIPE_V>();
        BitOr<Count>(left, left, parity1);
        if constexpr (FenceResult) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <uint32_t ActiveLeaves, typename Bounds>
    __aicore__ static inline void MultiplyLeavesSequentialLeft(Tensor left, Tensor masks, Tensor work,
                                                               Tensor io, Tensor spare)
    {
        constexpr uint32_t Count = ActiveLeaves * Rows;
        constexpr uint32_t Stride = (Count + 2U * BankWords - 1U) / (2U * BankWords) * (2U * BankWords);
        static_assert(Stride != Count && 3U * Count + BankWords <= Bounds::IoWords);
        static_assert(5U * Count + Stride - Count + 2U * BankWords <= Bounds::WorkWords);
        auto product0 = SelectBank<false>(io, left);
        auto product2 = product0[Count];
        auto product1 = product2[Count];
        auto right0 = SelectBank(spare, left);
        auto right1 = SelectBank(work, left);
        auto right2 = right1[Stride];
        auto sum0 = SelectBank(right2[Count], product0);
        auto sum2 = sum0[Count];
        auto sum1 = sum2[Count];

        ShiftRight<uint32_t, false>(sum2, left, 16U, uint64_t{64},
            static_cast<uint8_t>(Count / BankWords), UnaryRepeatParams());
        Mask<Count>(product0, left, masks, 3U);
        PipeBarrier<PIPE_V>();
        Mask<Count>(right0, sum2, masks, 0U);
        Mask<Count>(right1, sum2, masks, 1U);
        Mask<Count>(right2, sum2, masks, 2U);
        PipeBarrier<PIPE_V>();

        // Keep only one left coefficient class live. It uses a product
        // slot before that slot is needed by the next addition.
        Multiply<Count>(sum0, product0, right0);
        Multiply<Count>(sum1, product0, right1);
        Multiply<Count>(sum2, product0, right2);
        PipeBarrier<PIPE_V>();
        Mask<Count>(sum0, sum0, masks, 0U);
        Mask<Count>(sum1, sum1, masks, 1U);
        Mask<Count>(sum2, sum2, masks, 2U);
        Mask<Count>(product1, left, masks, 4U);
        PipeBarrier<PIPE_V>();

        Multiply<Count>(product0, product1, right2);
        Multiply<Count>(product2, product1, right1);
        PipeBarrier<PIPE_V>();
        Multiply<Count>(product1, product1, right0);
        Mask<Count>(left, left, masks, 5U);
        PipeBarrier<PIPE_V>();
        Mask<Count>(product0, product0, masks, 0U);
        Mask<Count>(product1, product1, masks, 1U);
        Mask<Count>(product2, product2, masks, 2U);
        PipeBarrier<PIPE_V>();
        AddBatch<Count>(sum0, product0);

        Multiply<Count>(product0, left, right1);
        Multiply<Count>(product1, left, right2);
        Multiply<Count>(product2, left, right0);
        PipeBarrier<PIPE_V>();
        AddBatch<Count>(sum0, product0);
        Mask<Count>(sum0, sum0, masks, 0U);
        Mask<Count>(sum1, sum1, masks, 1U);
        Mask<Count>(sum2, sum2, masks, 2U);
        PipeBarrier<PIPE_V>();
        BitOr<Count>(left, sum0, sum2);
        PipeBarrier<PIPE_V>();
        BitOr<Count>(left, left, sum1);
        PipeBarrier<PIPE_V>();
    }

    template <typename Bounds = Layout, bool KeepHighWord = false, bool ParallelShifts = false,
              bool BatchChild = false, bool Grouped64 = false, bool PairProduct128 = false,
              bool DirectChildOutput = false, bool CopyOuterPairs = false, bool HighIntersectionInPacked = false>
    __aicore__ static inline void Interpolate(Tensor leaves, Tensor io, Tensor work, bool foldConstant,
                                              Tensor childOutput = {}, Tensor packed = {})
    {
        // The outer plane groups hold the two words of each 32-bit
        // Karatsuba product. Reuse the middle group for cross terms.
        constexpr uint32_t ChildLeaves = Leaves / 3U;
        constexpr uint32_t PairSpan = ChildLeaves * Rows;
        constexpr auto Repeats = static_cast<uint8_t>(PairSpan / BankWords);
        static_assert(!PairProduct128 || (Width == 16U && BatchChild));
        static_assert(!DirectChildOutput || (Width == 16U && BatchChild &&
            Bounds::WorkWords >= 17U * Rows + BankWords));
        auto low = Term(leaves, 0U);
        auto mixed = Term(leaves, ChildLeaves);
        auto high = Term(leaves, 2U * ChildLeaves);
        auto shared = SelectBank(io, mixed);
        BitXor<PairSpan>(shared, low, high, work);
        auto cross = mixed;
        if constexpr (PairProduct128) {
            static_assert(Bounds::WorkWords >= 2U * (PairSpan + BankWords));
            cross = SelectBank(work[PairSpan + BankWords], mixed);
            BitXor<PairSpan>(cross, mixed, shared, work);
        } else {
            BitXor<PairSpan, true>(mixed, mixed, shared, work);
        }
        constexpr bool SeparateShifts = (Width == 16U || ParallelShifts) &&
            Bounds::IoWords >= 2U * (PairSpan + BankWords);
        auto lowShift = SelectBank(io, low);
        ShiftLeft<uint32_t, false>(lowShift, cross, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
        if constexpr (SeparateShifts) {
            auto highShift = SelectBank(io[PairSpan + BankWords], high);
            ShiftRight<uint32_t, false>(highShift, cross, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
            PipeBarrier<PIPE_V>();
            if constexpr (Grouped64 || PairProduct128) {
                static_assert((Width == 8U || PairProduct128) && Bounds::WorkWords >= 2U * (PairSpan + BankWords));
                auto lowBits = SelectBank(work, low);
                auto highBits = SelectBank(HighIntersectionInPacked ? packed : work[PairSpan + BankWords], high);
                Intersection<ChildLeaves>(lowBits, low, lowShift);
                Intersection<ChildLeaves>(highBits, high, highShift);
                PipeBarrier<PIPE_V>();
                BitOr<PairSpan>(low, low, lowShift);
                BitOr<PairSpan>(high, high, highShift);
                PipeBarrier<PIPE_V>();
                FinishIntersections<ChildLeaves, false>(low, lowBits);
                FinishIntersections<ChildLeaves>(high, highBits);
            } else {
                BitXor<PairSpan, true>(low, low, lowShift, work);
                BitXor<PairSpan, true>(high, high, highShift, work);
            }
        } else if constexpr (BatchChild) {
            static_assert(Width == 16U && ChildLeaves == 9U);
            static_assert(Bounds::IoWords >= 12U * Rows + 2U * BankWords);
            static_assert(Bounds::WorkWords >= 15U * Rows + 2U * BankWords);
            constexpr uint32_t Split = 6U * Rows;
            auto highShift = SelectBank(work, high);
            auto highBits = SelectBank(work[PairSpan + BankWords], high);
            auto highTail = SelectBank(io[PairSpan + BankWords], high[Split]);
            ShiftRight<uint32_t, false>(highShift, mixed, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
            PipeBarrier<PIPE_V>();
            // Both shifts have read the mixed child. Reuse its planes for the intersections.
            Intersection<9U>(mixed, low, lowShift);
            Intersection<6U>(highBits, high, highShift);
            Intersection<3U>(highTail, high[Split], highShift[Split]);
            PipeBarrier<PIPE_V>();
            BitOr<PairSpan>(low, low, lowShift);
            BitOr<PairSpan>(high, high, highShift);
            PipeBarrier<PIPE_V>();
            FinishIntersections<9U, false>(low, mixed);
            FinishIntersections<6U, false>(high, highBits);
            FinishIntersections<3U>(high[Split], highTail);
        } else {
            PipeBarrier<PIPE_V>();
            BitXor<PairSpan, true>(low, low, lowShift, work);
            auto highShift = SelectBank(io, high);
            ShiftRight<uint32_t, false>(highShift, mixed, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
            PipeBarrier<PIPE_V>();
            BitXor<PairSpan, true>(high, high, highShift, work);
        }

        if constexpr (Grouped64) {
            InterpolateGroupedProduct64<KeepHighWord>(leaves, io, work);
            return;
        } else if constexpr (Width == 8U) {
            auto overlap = io;
            auto lower = io[Rows];
            auto upper = io[2U * Rows];
            BitXor<Rows>(overlap, Term(leaves, 1U), high, work);
            if (foldConstant) {
                // Factor the shared outer terms in both L ^ H words.
                BitXor<Rows>(lower, overlap, Term(leaves, 7U), work);
                BitXor<Rows>(overlap, lower, low, work);
                BitXor<Rows>(Term(leaves, 1U), overlap, Term(leaves, 2U), work);
                BitXor<Rows>(Term(leaves, 2U), lower, Term(leaves, 8U), work);
                BitXor<Rows>(low, overlap, Term(leaves, 8U), work);
            } else {
                BitXor<Rows>(lower, low, Term(leaves, 2U), work);
                BitXor<Rows>(upper, Term(leaves, 7U), Term(leaves, 8U), work);
                BitXor<Rows>(Term(leaves, 1U), overlap, lower, work);
                BitXor<Rows>(Term(leaves, 2U), overlap, upper, work);
            }
            // Positional reduction consumes the high word from its child
            // column, so it needs no copy here.
            if constexpr (!KeepHighWord) {
                BitOr<Rows>(Term(leaves, 3U), Term(leaves, 7U), Term(leaves, 7U));
                PipeBarrier<PIPE_V>();
            }
            return;
        }

        if constexpr (BatchChild) {
            static_assert(Width == 16U);
            static_assert(Bounds::WorkWords >= 15U * Rows + BankWords);
            constexpr bool EvenFold = Rows == kBatchedFoldRows128 && Rows % (2U * BankWords) == 0U;
            InterpolateMiddleBatched<CopyOuterPairs, EvenFold>(leaves, work, io);
            if constexpr (Bounds::WorkWords >= 17U * Rows + BankWords) {
                FinishChildProductBatched<DirectChildOutput, CopyOuterPairs>(
                    leaves, work, work[11U * Rows + BankWords], childOutput);
            } else {
                static_assert(Bounds::IoWords >= 6U * Rows);
                if (foldConstant) {
                    FinishProduct(leaves, work, work[11U * Rows + BankWords], true);
                } else {
                    FinishChildProductBatched(leaves, work, io);
                }
            }
            return;
        }

        constexpr uint32_t WordSpan = 3U * Rows;
        BitXor<WordSpan>(io, Term(leaves, 3U), high, work);
        BitXor<WordSpan, true>(Term(leaves, 6U), Term(leaves, 6U), low, work);
        BitXor<WordSpan, true>(Term(leaves, 24U), Term(leaves, 24U), Term(leaves, 21U), work);
        BitXor<WordSpan>(high, Term(leaves, 6U), io, work);
        BitXor<WordSpan>(Term(leaves, 3U), Term(leaves, 24U), io, work);

        auto sharedWords = work[11U * Rows + BankWords];
        FinishProduct(leaves, work, sharedWords, foldConstant);
    }

    template <bool KeepHighWord>
    __aicore__ static inline void InterpolateGroupedProduct64(Tensor leaves, Tensor io, Tensor work)
    {
        auto overlap = io;
        auto lower = io[Rows];
        auto upper = io[2U * Rows];
        auto intersection = SelectBank(work, io);
        Intersection(intersection, Term(leaves, 1U), Term(leaves, 6U));
        BitOr<Rows>(overlap, Term(leaves, 1U), Term(leaves, 6U));
        Intersection(intersection[Rows], leaves, Term(leaves, 2U));
        BitOr<Rows>(lower, leaves, Term(leaves, 2U));
        Intersection(intersection[2U * Rows], Term(leaves, 7U), Term(leaves, 8U));
        BitOr<Rows>(upper, Term(leaves, 7U), Term(leaves, 8U));
        if constexpr (!KeepHighWord) {
            BitOr<Rows>(Term(leaves, 3U), Term(leaves, 7U), Term(leaves, 7U));
        }
        PipeBarrier<PIPE_V>();
        FinishIntersections<3U>(io, intersection);

        auto middle = Term(leaves, 1U);
        intersection = SelectBank(work, middle);
        Intersection(intersection, overlap, lower);
        BitOr<Rows>(middle, overlap, lower);
        Intersection(intersection[Rows], overlap, upper);
        BitOr<Rows>(middle[Rows], overlap, upper);
        PipeBarrier<PIPE_V>();
        FinishIntersections<2U>(middle, intersection);
    }

    template <bool RebankOperands = false, bool EvenFold = false>
    __aicore__ static inline void InterpolateMiddleBatched(Tensor leaves, Tensor work, Tensor io)
    {
        constexpr uint32_t Span = 3U * Rows;
        auto mixed = Term(leaves, 9U);
        auto overlap = EvenFold ? work[3U * Span + 3U * BankWords] : mixed[Span];
        auto upperCross = mixed[2U * Span];
        auto lowMiddle = Term(leaves, 3U);
        auto lowTail = Term(leaves, 6U);
        auto high = Term(leaves, 18U);
        auto highMiddle = Term(leaves, 21U);
        auto highTail = Term(leaves, 24U);
        auto intersection = EvenFold ? work[BankWords] : SelectBank(work, mixed);
        auto overlapBits = EvenFold ? work[Span + 2U * BankWords] : intersection[Span];
        auto upperCrossBits = EvenFold ? work[2U * Span + 3U * BankWords] : intersection[2U * Span];
        auto outerLow = leaves;
        auto outerHigh = high;
        if constexpr (EvenFold) {
            static_assert(Layout::IoWords >= 2U * Span + 2U * BankWords);
            static_assert(Layout::WorkWords >= 4U * Span + 4U * BankWords);
            static_assert(Rows % (2U * BankWords) == 0U && Layout::IoWords % (2U * BankWords) == BankWords);
            static_assert((Layout::LeafWords + Layout::MaskWords) % (2U * BankWords) == 0U);
            // Retired shift storage puts the two conflicting child reads in opposite banks.
            outerLow = io;
            auto upperOperand = io[Span + BankWords];
            DataCopy(outerLow, leaves, Span);
            DataCopy(upperOperand, highMiddle, Span);
            highMiddle = upperOperand;
            PipeBarrier<PIPE_V>();
        } else if constexpr (RebankOperands) {
            // The paired layout otherwise reads the same bank for both
            // inputs of these two three-plane XORs.
            outerLow = SelectBank(work[3U * Span + BankWords], lowTail);
            outerHigh = SelectBank(work[4U * Span + 2U * BankWords], lowMiddle);
            DataCopy(outerLow, leaves, Span);
            DataCopy(outerHigh, high, Span);
            PipeBarrier<PIPE_V>();
        }
        // The middle child has supplied both shifts. Its slots can hold
        // all three independent XORs until the next stage uses them.
        Intersection<3U>(intersection, lowTail, outerLow);
        BitOr<Span>(mixed, lowTail, outerLow);
        Intersection<3U>(overlapBits, lowMiddle, outerHigh);
        BitOr<Span>(overlap, lowMiddle, outerHigh);
        Intersection<3U>(upperCrossBits, highTail, highMiddle);
        BitOr<Span>(upperCross, highTail, highMiddle);
        PipeBarrier<PIPE_V>();
        if constexpr (EvenFold) {
            FinishIntersections<3U, false>(mixed, intersection);
            FinishIntersections<3U, false>(overlap, overlapBits);
            FinishIntersections<3U>(upperCross, upperCrossBits);
        } else {
            FinishIntersections<9U>(mixed, intersection);
        }

        auto upperBits = EvenFold ? work : SelectBank(work, high);
        auto lowerBits = EvenFold ? work[Span + BankWords] : SelectBank(work[Span + BankWords], lowMiddle);
        Intersection<3U>(upperBits, mixed, overlap);
        BitOr<Span>(high, mixed, overlap);
        Intersection<3U>(lowerBits, upperCross, overlap);
        BitOr<Span>(lowMiddle, upperCross, overlap);
        PipeBarrier<PIPE_V>();
        FinishIntersections<3U, false>(high, upperBits);
        FinishIntersections<3U>(lowMiddle, lowerBits);
    }

    template <uint32_t Planes = 1U>
    __aicore__ static inline void Intersection(Tensor dest, Tensor a, Tensor b)
    {
        And<uint16_t, false>(dest.template ReinterpretCast<uint16_t>(),
            a.template ReinterpretCast<uint16_t>(), b.template ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(Planes * Rows / BankWords), BinaryRepeatParams());
    }

    __aicore__ static inline void AssembleProductMiddle(Tensor middle, Tensor low, Tensor high, Tensor mixed,
                                                        Tensor scratch, Tensor work)
    {
        static_assert(Width == 16U);
        constexpr uint32_t Span = Words * Rows;
        auto prefixes = SelectBank(scratch, low);
        auto shared = SelectBank(prefixes[2U * Span], prefixes);
        auto intersections = SelectBank(work, prefixes);
        auto sharedIntersection = SelectBank(intersections[2U * Span], shared);

        // If A, B and M are the low, high and mixed products, the two
        // middle quarters share A1 ^ B0.
        Intersection<Words>(intersections, low, mixed);
        BitOr<Span>(prefixes, low, mixed);
        Intersection<Words>(intersections[Span], high[Span], mixed[Span]);
        BitOr<Span>(prefixes[Span], high[Span], mixed[Span]);
        Intersection<Words>(sharedIntersection, low[Span], high);
        BitOr<Span>(shared, low[Span], high);
        PipeBarrier<PIPE_V>();
        FinishIntersections<2U * Words, false>(prefixes, intersections);
        FinishIntersections<Words>(shared, sharedIntersection);

        intersections = SelectBank(work, middle);
        Intersection<Words>(intersections, prefixes, shared);
        BitOr<Span>(middle, prefixes, shared);
        Intersection<Words>(intersections[Span], prefixes[Span], shared);
        BitOr<Span>(middle[Span], prefixes[Span], shared);
        PipeBarrier<PIPE_V>();
        FinishIntersections<2U * Words>(middle, intersections);
    }

    template <uint32_t Planes, bool Fence = true>
    __aicore__ static inline void FinishIntersections(Tensor dest, Tensor intersections)
    {
        auto out = dest.template ReinterpretCast<int16_t>();
        Sub<int16_t, false>(out, out, intersections.template ReinterpretCast<int16_t>(),
            uint64_t{128}, static_cast<uint8_t>(Planes * Rows / BankWords), BinaryRepeatParams());
        if constexpr (Fence) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool DirectOutput = false, bool CopyOuterPairs = false>
    __aicore__ static inline void FinishChildProductBatched(Tensor leaves, Tensor work, Tensor temp,
                                                            Tensor childOutput = {})
    {
        auto output = DirectOutput ? childOutput : leaves;
        auto lower = temp;
        auto upper = temp[2U * Rows];
        auto shared = temp[4U * Rows];
        auto intersection = SelectBank(work, temp);
        // The two middle output pairs both contain the XOR of the
        // inner words. Compute that contribution once per word.
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            const uint32_t group = 18U * word;
            const uint32_t offset = word * Rows;
            auto lo = Term(leaves, group);
            auto loInner = Term(leaves, group + 1U);
            auto lowCross = Term(leaves, group + 2U);
            auto hiInner = Term(leaves, group + 3U);
            auto hi = Term(leaves, group + 4U);
            auto highCross = Term(leaves, group + 5U);
            Intersection(intersection[offset], lo, lowCross);
            BitOr<Rows>(lower[offset], lo, lowCross);
            Intersection(intersection[2U * Rows + offset], hi, highCross);
            BitOr<Rows>(upper[offset], hi, highCross);
            Intersection(intersection[4U * Rows + offset], loInner, hiInner);
            BitOr<Rows>(shared[offset], loInner, hiInner);
            if constexpr (!CopyOuterPairs) {
                BitOr<Rows>(output[(6U + word) * Rows], hi, hi);
            }
        }
        if constexpr (CopyOuterPairs) {
            static_assert(Width == 16U && Batch == 3U && Rows * sizeof(uint32_t) % 32U == 0U);
            constexpr uint16_t PlaneBlocks = Rows * sizeof(uint32_t) / 32U;
            constexpr uint16_t BankBlocks = BankWords * sizeof(uint32_t) / 32U;
            // The two outer words are 18 planes and one bank apart.
            // The strided copy places them side by side in the child output.
            const DataCopyParams pairs{2U, PlaneBlocks, 17U * PlaneBlocks + BankBlocks, 0U};
            DataCopy(output[6U * Rows], Term(leaves, 4U), pairs);
            if constexpr (DirectOutput) {
                DataCopy(output, leaves, pairs);
            }
        } else if constexpr (DirectOutput) {
            BitOr<Rows>(output, leaves, leaves);
        }
        PipeBarrier<PIPE_V>();
        FinishIntersections<6U>(temp, intersection);

        auto middle = output[2U * Rows];
        intersection = SelectBank(work, middle);
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            const uint32_t offset = word * Rows;
            Intersection(intersection[offset], lower[offset], shared[offset]);
            BitOr<Rows>(middle[offset], lower[offset], shared[offset]);
            Intersection(intersection[2U * Rows + offset], upper[offset], shared[offset]);
            BitOr<Rows>(middle[2U * Rows + offset], upper[offset], shared[offset]);
        }
        if constexpr (!CopyOuterPairs || !DirectOutput) {
            auto nextOuter = Term(leaves, 18U);
            BitOr<Rows>(output[Rows], nextOuter, nextOuter);
        }
        PipeBarrier<PIPE_V>();
        FinishIntersections<4U>(middle, intersection);
    }

    __aicore__ static inline void FinishFoldedProduct(Tensor leaves, Tensor work, Tensor temp)
    {
        // The top interpolation uses the same overlap for each low and high
        // word pair. Process both pairs together and reuse the intersections.
        static_assert(6U * Rows + BankWords <= 11U * Rows && 15U * Rows + BankWords <= Layout::WorkWords);
        auto middle = temp;
        auto shared = temp[2U * Rows];
        auto intersection = SelectBank(work, middle);
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            const uint32_t group = 18U * word;
            auto low = Term(leaves, group + 1U);
            auto high = Term(leaves, group + 3U);
            Intersection(intersection[word * Rows], low, high);
            BitOr<Rows>(middle[word * Rows], low, high);
        }
        PipeBarrier<PIPE_V>();
        FinishIntersections<2U>(middle, intersection);

        intersection = SelectBank(work, shared);
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            auto last = Term(leaves, 18U * word + 4U);
            auto overlap = middle[word * Rows];
            Intersection(intersection[word * Rows], overlap, last);
            BitOr<Rows>(shared[word * Rows], overlap, last);
            BitOr<Rows>(Term(leaves, 6U + word), last, last);
        }
        PipeBarrier<PIPE_V>();
        FinishIntersections<2U>(shared, intersection);

        intersection = SelectBank(work, middle);
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            auto overlap = shared[word * Rows];
            auto low = Term(leaves, 18U * word);
            Intersection(intersection[word * Rows], overlap, low);
            BitOr<Rows>(middle[word * Rows], overlap, low);
        }
        PipeBarrier<PIPE_V>();
        FinishIntersections<2U>(middle, intersection);

        intersection = SelectBank(work, leaves);
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            const uint32_t group = 18U * word;
            const uint32_t offset = word * Rows;
            Intersection(intersection[offset], middle[offset], Term(leaves, group + 5U));
            Intersection(intersection[2U * Rows + offset], middle[offset], Term(leaves, group + 2U));
            Intersection(intersection[4U * Rows + offset], shared[offset], Term(leaves, group + 5U));
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            const uint32_t group = 18U * word;
            const uint32_t offset = word * Rows;
            BitOr<Rows>(Term(leaves, word), middle[offset], Term(leaves, group + 5U));
            BitOr<Rows>(Term(leaves, 2U + word), middle[offset], Term(leaves, group + 2U));
        }
        BitOr<Rows>(Term(leaves, 4U), shared, Term(leaves, 5U));
        PipeBarrier<PIPE_V>();
        // Word five is a source of the preceding ORs, so write it last.
        BitOr<Rows>(Term(leaves, 5U), shared[Rows], Term(leaves, 23U));
        PipeBarrier<PIPE_V>();
        FinishIntersections<6U>(leaves, intersection);
    }

    __aicore__ static inline void FinishProduct(Tensor leaves, Tensor work, Tensor temp, bool foldConstant)
    {
        if (foldConstant) {
            FinishFoldedProduct(leaves, work, temp);
            return;
        }
        // Each pair combines low and high coefficients of the same word
        // position. Preserve the two outer high words until they are copied.
        #pragma unroll
        for (uint32_t word = 0U; word < 2U; ++word) {
            const uint32_t offset = 18U * word;
            auto lo = Term(leaves, offset);
            auto loMixed = Term(leaves, offset + 1U);
            auto lowCross = Term(leaves, offset + 2U);
            auto hi = Term(leaves, offset + 3U);
            auto hiLast = Term(leaves, offset + 4U);
            auto highCross = Term(leaves, offset + 5U);
            auto first = temp[2U * word * Rows];
            auto second = first[Rows];
            BitXor<Rows>(first, lowCross, lo, work);
            BitXor<Rows, true>(first, first, loMixed, work);
            BitXor<Rows>(second, highCross, hi, work);
            BitXor<Rows, true>(second, second, hiLast, work);
            BitXor<Rows>(Term(leaves, 2U + word), hi, first, work);
            BitOr<Rows>(Term(leaves, 6U + word), hiLast, hiLast);
            PipeBarrier<PIPE_V>();
            BitXor<Rows>(Term(leaves, 4U + word), second, loMixed, work);
            if (word != 0U) {
                BitOr<Rows>(Term(leaves, word), lo, lo);
                PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
    }
};

template <uint32_t Rows>
class InPlaceFullProduct256 {
    template <uint32_t>
    friend class InPlaceFullProduct256;

    using Layout = InPlaceMulLayout256<Rows>;
    using Half = InPlaceWideFold<Rows>;
    using Tensor = LocalTensor<uint32_t>;
    static constexpr uint32_t Width = 32U;
    static constexpr uint32_t Words = Width / sizeof(uint32_t);
    static constexpr uint32_t HalfWords = Words / 2U;
    static constexpr uint32_t GroupWords = Layout::Half::LeafWords;
    static_assert(Layout::IoWords >= 4U * Words * Rows);
    static_assert(Half::Leaves % Layout::Batch == 0U);

public:
    template <bool BatchProduct = false>
    __aicore__ static inline void Run(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                     uint32_t begin, uint32_t end)
    {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, Layout::BufferedProductBytes);
        RunProduct<false, BatchProduct>(first, second, output, begin, end, buffer.Get<uint32_t>(), 0U);
    }

    template <bool BatchProduct, bool BankedFold = false>
    __aicore__ static inline bool RunFolded(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                           uint32_t begin, uint32_t end, Tensor arena, uint32_t polynomial)
    {
        RunProduct<true, BatchProduct, BankedFold>(first, second, output, begin, end, arena, polynomial);
        return true;
    }

private:
    template <bool Fused, bool BatchProduct = false, bool BankedFold = false>
    __aicore__ static inline void RunProduct(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                             uint32_t begin, uint32_t end, Tensor arena, uint32_t polynomial)
    {
        static_assert(Rows == kInPlaceMulRows256);
        constexpr uint32_t MaskOffset = Layout::IoWords + Layout::LeafWords;
        auto masks = arena[MaskOffset];
        auto work = masks[Layout::MaskWords];
        Tensor table;
        Tensor writeback;
        uint32_t spillBits = 0U;
        bool foldConstant = false;
        uint32_t terms = 0U;
        if constexpr (Fused) {
            table = work[Layout::WorkWords];
            writeback = table[2U * kSpillSliceWords];
            spillBits = WideReduce<Width, Rows>::BuildSpillTable(polynomial, table);
            foldConstant = (polynomial & 1U) != 0U;
            terms = polynomial ^ static_cast<uint32_t>(foldConstant);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        } else {
            writeback = work[Layout::WorkWords];
        }
        const uint32_t remaining = end - begin;
        const uint32_t tail = remaining % Rows;
        if (remaining <= Rows || tail == 0U || tail > kInPlaceMulLargeTail256) {
            RunTiles<true, Fused, BatchProduct, BankedFold>(first, second, output, begin, end, arena, masks, work,
                table, writeback, terms, spillBits, foldConstant);
            return;
        }

        using SmallTail = InPlaceMulLayout256<kInPlaceMulSmallTail256>;
        using LargeTail = InPlaceMulLayout256<kInPlaceMulLargeTail256>;
        static_assert(SmallTail::IoWords + SmallTail::LeafWords <= MaskOffset &&
                      LargeTail::IoWords + LargeTail::LeafWords <= MaskOffset);
        static_assert(SmallTail::WorkWords <= Layout::WorkWords && LargeTail::WorkWords <= Layout::WorkWords);
        const uint32_t tailBegin = end - tail;
        RunTiles<true, Fused, BatchProduct, BankedFold>(first, second, output, begin, tailBegin, arena, masks, work,
            table, writeback, terms, spillBits, foldConstant);
        if (tail <= kInPlaceMulSmallTail256) {
            InPlaceFullProduct256<kInPlaceMulSmallTail256>::template RunTiles<false, Fused, BatchProduct, BankedFold>(
                first, second, output, tailBegin, end, arena, masks, work, table, writeback, terms, spillBits,
                foldConstant);
        } else {
            InPlaceFullProduct256<kInPlaceMulLargeTail256>::template RunTiles<false, Fused, BatchProduct, BankedFold>(
                first, second, output, tailBegin, end, arena, masks, work, table, writeback, terms, spillBits,
                foldConstant);
        }
    }

    template <bool Initialize, bool Fused, bool BatchProduct, bool BankedFold>
    __aicore__ static inline void RunTiles(GM_ADDR first, GM_ADDR second, GM_ADDR output, uint32_t begin,
                                          uint32_t end, Tensor arena, Tensor masks, Tensor work, Tensor table,
                                          Tensor packed, uint32_t terms, uint32_t spillBits, bool foldConstant)
    {
        constexpr uint32_t OutputWords = Fused ? Words : 2U * Words;
        constexpr uint32_t OutputWidth = OutputWords * sizeof(uint32_t);
        static_assert(!Fused || Layout::WorkWords >= (3U * Words + 1U) * Rows);
        constexpr bool KeepUpperQuarter = !Fused && BatchProduct;
        using Reduction = WideReduce<Width, Rows>;
        auto left = arena;
        auto right = left[Words * Rows];
        auto leaves = arena[Layout::IoWords];
        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        Load(a, b, left, right, begin, TileCount(end - begin));
        if constexpr (Initialize) {
            Half::template InitializeMasks<Layout::Batch>(masks);
        }

        for (uint32_t row = begin; row < end; row += Rows) {
            const uint32_t remaining = end - row;
            const uint32_t count = TileCount(remaining);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (count < Rows) {
                const uint32_t words = (Rows - count) * Words;
                Duplicate(left[count * Words].template ReinterpretCast<int32_t>(), 0, words);
                Duplicate(right[count * Words].template ReinterpretCast<int32_t>(), 0, words);
                PipeBarrier<PIPE_V>();
            }
            UnpackOperands(leaves, left, right);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            ComputeProduct<BatchProduct, KeepUpperQuarter>(leaves, masks, work, arena, foldConstant);
            if (remaining > Rows) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                Load(a, b, left, right, row + Rows, TileCount(remaining - Rows));
            }
            if constexpr (Fused) {
                if constexpr (BankedFold) {
                    static_assert(Layout::WorkWords >= 3U * Words * Rows + Layout::BankWords);
                    // Keep the shifted words and the product in different UB bank groups.
                    Reduction::template FoldSparse<true, true, true, true>(
                        leaves, Half::SelectBank(work, leaves), terms, table, spillBits);
                } else {
                    Reduction::template FoldSparse<true, true, true>(leaves, work, terms, table, spillBits);
                }
            }
            if (row != begin) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            if constexpr (KeepUpperQuarter) {
                Reduction::template PackColumns<OutputWords, false, true>(
                    packed, leaves, leaves[GroupWords + HalfWords * Rows]);
            } else {
                Reduction::template PackColumns<OutputWords>(packed, leaves);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * OutputWidth], packed.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * OutputWidth, 0, 0, 0});
            if (remaining <= Rows) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ static inline uint32_t TileCount(uint32_t remaining)
    {
        return remaining < Rows ? remaining : Rows;
    }

    __aicore__ static inline void Load(GlobalTensor<uint8_t> a, GlobalTensor<uint8_t> b,
                                      Tensor left, Tensor right, uint32_t row, uint32_t count)
    {
        const DataCopyExtParams transfer{1, count * Width, 0, 0, 0};
        const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
        DataCopyPad(left.template ReinterpretCast<uint8_t>(), a[row * Width], transfer, padding);
        DataCopyPad(right.template ReinterpretCast<uint8_t>(), b[row * Width], transfer, padding);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ static inline void UnpackOperands(Tensor leaves, Tensor left, Tensor right)
    {
        uint64_t source[16];
        uint64_t dest[16];
        #pragma unroll
        for (uint32_t block = 0; block < 8U; ++block) {
            source[2U * block] = left[block * Words].GetPhyAddr();
            source[2U * block + 1U] = right[block * Words].GetPhyAddr();
        }
        #pragma unroll
        for (uint32_t limb = 0; limb < 2U * Words; ++limb) {
            const auto group = leaves[(limb / Words) * GroupWords];
            dest[limb] = Half::Term(group, Half::OperandTerm(limb % Words)).GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(dest, source,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(Rows / 8U), 1U, 8U});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void AssembleFullProduct(Tensor low, Tensor high, Tensor mixed, Tensor io, Tensor work)
    {
        constexpr uint32_t Span = HalfWords * Rows;
        static_assert(3U * Span + 2U * Layout::BankWords <= Layout::IoWords);
        static_assert(3U * Span + 2U * Layout::BankWords <= Layout::WorkWords);
        Half::AssembleProductMiddle(low[Span], low, high, mixed, io, work);
    }

    template <bool BatchProduct, bool KeepUpperQuarter>
    __aicore__ static inline void ComputeProduct(Tensor leaves, Tensor masks, Tensor work, Tensor io,
                                                 bool foldConstant)
    {
        auto low = leaves;
        auto high = leaves[GroupWords];
        auto mixed = leaves[2U * GroupWords];
        // The upper four input words occupy the next plane of each lower word.
        if constexpr (BatchProduct) {
            constexpr uint32_t ScratchStride = 2U * Rows + Layout::BankWords;
            static_assert(HalfWords * ScratchStride <= Layout::WorkWords);
            #pragma unroll
            for (uint32_t limb = 0; limb < HalfWords; ++limb) {
                const uint32_t term = Half::OperandTerm(limb);
                auto dest = Half::Term(mixed, term);
                auto intersection = Half::SelectBank(work[limb * ScratchStride], dest);
                Half::template Intersection<2U>(intersection, Half::Term(low, term), Half::Term(high, term));
                Half::template BitOr<2U * Rows>(dest, Half::Term(low, term), Half::Term(high, term));
            }
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (uint32_t limb = 0; limb < HalfWords; ++limb) {
                auto dest = Half::Term(mixed, Half::OperandTerm(limb));
                auto intersection = Half::SelectBank(work[limb * ScratchStride], dest);
                Half::template FinishIntersections<2U, false>(dest, intersection);
            }
            PipeBarrier<PIPE_V>();
        } else {
            #pragma unroll
            for (uint32_t limb = 0; limb < HalfWords; ++limb) {
                const uint32_t term = Half::OperandTerm(limb);
                Half::template BitXor<2U * Rows>(
                    Half::Term(mixed, term), Half::Term(low, term), Half::Term(high, term), work);
            }
        }

        #pragma unroll 1
        for (uint32_t index = 0; index < 3U; ++index) {
            auto group = leaves[index * GroupWords];
            Half::template EvaluateChildBatched<Layout>(group, work);
            Tensor spare;
            if constexpr (BatchProduct) {
                // The unevaluated high child has unused middle planes.
                // After the first child is done, borrow its retired leaves.
                static_assert((2U * HalfWords + Layout::Batch) * Rows + Layout::BankWords <= 18U * Rows);
                spare = index == 0U ? Half::Term(high, 6U) : Half::Term(low, 2U * HalfWords);
            }
            #pragma unroll 1
            for (uint32_t leaf = 0; leaf < Half::Leaves; leaf += Layout::Batch) {
                Half::template MultiplyLeaves<Layout::Batch, Layout, false, BatchProduct, BatchProduct>(
                    Half::Term(group, leaf), masks, work, io, false, spare);
            }
            Half::template Interpolate<Layout, false, false, true>(group, io, work, false);
        }

        if constexpr (KeepUpperQuarter) {
            AssembleFullProduct(low, high, mixed, io, work);
            return;
        }

        // Assemble the three child products in a single contiguous column
        // region. Both outer products are read before their overlap changes.
        constexpr uint32_t Span = HalfWords * Rows;
        Half::template BitXor<2U * Span>(io, low, high, work);
        Half::template BitXor<2U * Span, true>(mixed, mixed, io, work);
        if constexpr (BatchProduct) {
            // Compute all intersections before overwriting the low product words.
            static_assert(3U * Span + Layout::BankWords <= Layout::WorkWords);
            auto intersection = Half::SelectBank(work, low);
            auto lowMiddle = foldConstant ? io[Span] : low[Span];
            if (foldConstant) {
                Half::template Intersection<HalfWords>(intersection, io, mixed[Span]);
            }
            Half::template Intersection<HalfWords>(intersection[Span], lowMiddle, mixed);
            Half::template Intersection<HalfWords>(intersection[2U * Span], high, mixed[Span]);
            PipeBarrier<PIPE_V>();
            if (foldConstant) {
                Half::template BitOr<Span>(low, io, mixed[Span]);
            }
            Half::template BitOr<Span>(low[Span], lowMiddle, mixed);
            Half::template BitOr<Span>(low[2U * Span], high, mixed[Span]);
            Half::template BitOr<Span>(low[3U * Span], high[Span], high[Span]);
            PipeBarrier<PIPE_V>();
            if (foldConstant) {
                Half::template FinishIntersections<3U * HalfWords>(low, intersection);
            } else {
                Half::template FinishIntersections<2U * HalfWords>(low[Span], intersection[Span]);
            }
        } else {
            Half::template BitXor<Span>(low[2U * Span], high, mixed[Span], work);
            Half::template BitOr<Span>(low[3U * Span], high[Span], high[Span]);
            PipeBarrier<PIPE_V>();
            if (foldConstant) {
                // The shared outer words also contribute the constant term of H*q.
                Half::template BitXor<Span>(low, io, mixed[Span], work);
                Half::template BitXor<Span>(low[Span], io[Span], mixed, work);
            } else {
                Half::template BitXor<Span, true>(low[Span], low[Span], mixed, work);
            }
        }
    }
};

template <>
class InPlaceFullProduct256<kReusedChildRows256> {
    static constexpr uint32_t Rows = kReusedChildRows256;
    static constexpr uint32_t Width = 32U;
    static constexpr uint32_t Words = Width / sizeof(uint32_t);
    static constexpr uint32_t HalfWords = Words / 2U;
    using Layout = InPlaceMulLayout256<Rows>;
    using Half = InPlaceWideFold<Rows>;
    using Reduction = WideReduce<Width, Rows>;
    using Tensor = LocalTensor<uint32_t>;
    using RegularProduct = InPlaceFullProduct256<kInPlaceMulRows256>;

    static_assert(4U * Words * Rows <= Layout::IoWords);
    static_assert(3U * Words * Rows <= Layout::Half::LeafWords);
    static_assert(Layout::WorkWords >= 3U * Words * Rows + Layout::BankWords);
    static_assert(Layout::ChildWords >= Layout::LeafCount + Layout::BankWords);

public:
    __aicore__ static inline void Run(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                     uint32_t begin, uint32_t end)
    {
        const uint32_t span = end - begin;
        const uint32_t tail = span % Rows;
        const uint32_t fullRows = span - tail;
        const bool compactTail = tail > kInPlaceMulRows256;
        const uint32_t paddedTail = compactTail ? Rows : InPlaceMulPaddedRows256(tail);
        if (fullRows < 4U * Rows || fullRows + paddedTail > InPlaceMulPaddedRows256(span)) {
            RegularProduct::Run<true>(first, second, output, begin, end);
            return;
        }

        constexpr uint32_t ArenaBytes = InPlaceMulLayout256<kInPlaceMulRows256>::BufferedProductBytes;
        static_assert(Layout::Bytes <= ArenaBytes);
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, ArenaBytes);
        auto arena = buffer.Get<uint32_t>();
        const uint32_t mainEnd = compactTail ? end : begin + fullRows;
        RunTiles<false>(first, second, output, begin, mainEnd, arena, 0U);
        if (mainEnd < end) {
            // The main loop has drained both transfers, so the tail can reuse the arena.
            if (tail <= kInPlaceMulSmallTail256) {
                RunTail<kInPlaceMulSmallTail256>(first, second, output, mainEnd, end, arena);
            } else if (tail <= kInPlaceMulLargeTail256) {
                RunTail<kInPlaceMulLargeTail256>(first, second, output, mainEnd, end, arena);
            } else {
                RunTail<kInPlaceMulRows256>(first, second, output, mainEnd, end, arena);
            }
        }
    }

    template <bool CopyOuterPairs>
    __aicore__ static inline bool RunFolded(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                           uint32_t begin, uint32_t end, Tensor arena, uint32_t polynomial)
    {
        RunTiles<true, CopyOuterPairs>(first, second, output, begin, end, arena, polynomial);
        return true;
    }

private:
    template <uint32_t TailRows>
    __aicore__ static inline void RunTail(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                         uint32_t begin, uint32_t end, Tensor arena)
    {
        using Tail = InPlaceMulLayout256<TailRows>;
        static_assert(Tail::BufferedProductBytes <= InPlaceMulLayout256<kInPlaceMulRows256>::BufferedProductBytes);
        auto masks = arena[Tail::IoWords + Tail::LeafWords];
        auto work = masks[Tail::MaskWords];
        InPlaceFullProduct256<TailRows>::template RunTiles<true, false, true, false>(
            first, second, output, begin, end, arena, masks, work, {}, work[Tail::WorkWords], 0U, 0U, false);
    }

    template <bool Fused, bool CopyOuterPairs = false>
    __aicore__ static inline void RunTiles(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                          uint32_t begin, uint32_t end, Tensor arena, uint32_t polynomial)
    {
        constexpr uint32_t OutputWords = Fused ? Words : 2U * Words;
        constexpr uint32_t OutputWidth = OutputWords * sizeof(uint32_t);
        auto left = arena;
        auto right = left[Words * Rows];
        // The next input DMA covers just the first two operand spans.
        auto packed = arena[2U * Words * Rows];
        auto leaves = arena[Layout::IoWords];
        auto masks = leaves[Layout::LeafWords];
        auto work = masks[Layout::MaskWords];
        auto table = work[Layout::WorkWords];
        uint32_t spillBits = 0U;
        bool foldConstant = false;
        uint32_t terms = 0U;
        if constexpr (Fused) {
            spillBits = Reduction::BuildSpillTable(polynomial, table);
            foldConstant = (polynomial & 1U) != 0U;
            terms = polynomial ^ static_cast<uint32_t>(foldConstant);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }

        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        RegularProduct::Load(a, b, left, right, begin, TileCount(end - begin));
        Half::template InitializeMasks<Layout::Batch>(masks);

        for (uint32_t row = begin; row < end; row += Rows) {
            const uint32_t remaining = end - row;
            const uint32_t count = TileCount(remaining);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (count < Rows) {
                const uint32_t words = (Rows - count) * Words;
                Duplicate(left[count * Words].template ReinterpretCast<int32_t>(), 0, words);
                Duplicate(right[count * Words].template ReinterpretCast<int32_t>(), 0, words);
                PipeBarrier<PIPE_V>();
            }
            UnpackOperands<CopyOuterPairs>(leaves, left, right);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            const bool pendingWriteback = row != begin;
            auto low = ComputeChildren<true, Fused, CopyOuterPairs>(leaves, masks, work, arena, pendingWriteback);
            auto high = low[Layout::ChildWords];
            if constexpr (Fused) {
                AssembleFoldedProduct(low, high, leaves, work, arena, foldConstant);
            }
            if (remaining > Rows) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                RegularProduct::Load(a, b, left, right, row + Rows, TileCount(remaining - Rows));
            }
            if constexpr (Fused) {
                Reduction::template FoldSparse<true, true, true, true, true>(
                    low, Half::SelectBank(work, low), terms, table, spillBits, high);
                Reduction::template PackColumns<OutputWords>(packed, low);
            } else {
                // The two independent scratch spans keep assembly outside the input DMA region.
                constexpr uint32_t ScratchWords = 3U * HalfWords * Rows + 2U * Layout::BankWords;
                static_assert(2U * ScratchWords <= Layout::WorkWords);
                auto product = leaves[Words * Rows];
                Half::AssembleProductMiddle(product[HalfWords * Rows], low, high, leaves, work[ScratchWords], work);
                auto upper = high[HalfWords * Rows];
                Reduction::template PackColumns<OutputWords, false, true, true>(packed, product, upper, low);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * OutputWidth], packed.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * OutputWidth, 0, 0, 0});
            if (remaining <= Rows) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ static inline uint32_t TileCount(uint32_t remaining)
    {
        return remaining < Rows ? remaining : Rows;
    }

    template <bool BankOperandPairs>
    __aicore__ static inline uint32_t RawChildOffset(uint32_t limb)
    {
        if constexpr (BankOperandPairs) {
            // Each strided transfer still reads two pairs. The extra bank
            // places pairs 1 and 2 opposite their low-child counterparts.
            constexpr uint32_t Offsets[] = {0U, 4U * Rows + Layout::BankWords,
                2U * Rows + Layout::BankWords, 6U * Rows + 2U * Layout::BankWords};
            static_assert(8U * Rows + 2U * Layout::BankWords <= Layout::ChildWords);
            return Offsets[limb];
        }
        return 2U * limb * Rows;
    }

    template <bool BankOperandPairs>
    __aicore__ static inline void UnpackOperands(Tensor leaves, Tensor left, Tensor right)
    {
        uint64_t source[16];
        uint64_t dest[16];
        auto high = leaves[Layout::Half::LeafWords + Layout::ChildWords];
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            source[2U * limb] = left[limb * Words].GetPhyAddr();
            source[2U * limb + 1U] = right[limb * Words].GetPhyAddr();
            dest[limb] = Half::Term(leaves, Half::OperandTerm(limb)).GetPhyAddr();
            const uint32_t offset = RawChildOffset<BankOperandPairs>(limb % HalfWords) + limb / HalfWords * Rows;
            dest[Words + limb] = high[offset].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(dest, source,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(Rows / 8U), 1U, 8U});
        PipeBarrier<PIPE_V>();
    }

    template <bool BankOperandPairs>
    __aicore__ static inline void EvaluateMixedOperands(Tensor leaves, Tensor high, Tensor mixed, Tensor work)
    {
        constexpr uint32_t Span = 2U * Rows;
        constexpr uint32_t ScratchStride = Span + Layout::BankWords;
        static_assert(HalfWords * ScratchStride <= Layout::WorkWords);
        #pragma unroll
        for (uint32_t limb = 0; limb < HalfWords; ++limb) {
            auto lower = Half::Term(leaves, Half::OperandTerm(limb));
            const uint32_t offset = RawChildOffset<BankOperandPairs>(limb);
            auto upper = high[offset];
            auto dest = mixed[offset];
            auto intersection = Half::SelectBank(work[limb * ScratchStride], dest);
            Half::template Intersection<2U>(intersection, lower, upper);
            Half::template BitOr<Span>(dest, lower, upper);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t limb = 0; limb < HalfWords; ++limb) {
            auto dest = mixed[RawChildOffset<BankOperandPairs>(limb)];
            auto intersection = Half::SelectBank(work[limb * ScratchStride], dest);
            Half::template FinishIntersections<2U, false>(dest, intersection);
        }
        PipeBarrier<PIPE_V>();
    }

    template <bool DirectOutput = false, bool WaitForWriteback = false, bool CopyOuterPairs = false>
    __aicore__ static inline void ComputeChildProduct(Tensor child, Tensor masks, Tensor work, Tensor io, Tensor spare,
                                                     bool pendingWriteback = false)
    {
        Half::template EvaluateChildBatched<Layout>(child, work);
        if constexpr (WaitForWriteback) {
            // Evaluation uses only the leaf and work planes. Wait before the
            // multiply starts reusing the arena that holds the packed output.
            if (pendingWriteback) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        #pragma unroll 1
        for (uint32_t leaf = 0; leaf < Half::Leaves; leaf += Layout::Batch) {
            if constexpr (CopyOuterPairs) {
                Half::template MultiplyLeavesSequentialLeft<Layout::Batch, Layout>(
                    Half::Term(child, leaf), masks, work, io, spare);
            } else {
                Half::template MultiplyLeaves<Layout::Batch, Layout, false, true, true>(
                    Half::Term(child, leaf), masks, work, io, false, spare);
            }
        }
        Half::template Interpolate<Layout, false, false, true, false, false, DirectOutput, CopyOuterPairs>(
            child, io, work, false, spare);
    }

    template <bool StridedCopy, bool BankOperandPairs>
    __aicore__ static inline void LoadChildOperands(Tensor leaves, Tensor operands)
    {
        if constexpr (StridedCopy) {
            static_assert(HalfWords == 4U && Half::Batch == 3U && Rows * sizeof(uint32_t) % 32U == 0U);
            constexpr uint16_t PlaneBlocks = Rows * sizeof(uint32_t) / 32U;
            constexpr uint16_t PairBlocks = 2U * PlaneBlocks;
            // Each transfer takes two alternating operand pairs and leaves one evaluation plane between them.
            constexpr uint16_t SourceGap = BankOperandPairs ? Layout::BankWords * sizeof(uint32_t) / 32U : PairBlocks;
            const DataCopyParams params{2U, PairBlocks, SourceGap, PlaneBlocks};
            DataCopy(Half::Term(leaves, Half::OperandTerm(0U)), operands, params);
            DataCopy(Half::Term(leaves, Half::OperandTerm(1U)), operands[RawChildOffset<BankOperandPairs>(1U)], params);
        } else {
            #pragma unroll
            for (uint32_t limb = 0; limb < HalfWords; ++limb) {
                auto pair = operands[2U * limb * Rows];
                Half::template BitOr<2U * Rows>(Half::Term(leaves, Half::OperandTerm(limb)), pair, pair);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    template <bool DirectChildOutput, bool StridedCopy, bool CopyOuterPairs>
    __aicore__ static inline Tensor ComputeChildren(Tensor leaves, Tensor masks, Tensor work, Tensor io,
                                                    bool pendingWriteback)
    {
        auto low = leaves[Layout::Half::LeafWords];
        auto high = low[Layout::ChildWords];
        auto mixed = high[Layout::ChildWords];

        // Each saved slot becomes spare scratch once its operands are in the leaf planes.
        EvaluateMixedOperands<CopyOuterPairs>(leaves, high, mixed, work);
        ComputeChildProduct<DirectChildOutput, DirectChildOutput, CopyOuterPairs>(
            leaves, masks, work, io, low, pendingWriteback);
        if constexpr (!DirectChildOutput) {
            Half::template BitOr<Words * Rows>(low, leaves, leaves);
            PipeBarrier<PIPE_V>();
        }
        LoadChildOperands<StridedCopy, CopyOuterPairs>(leaves, high);
        ComputeChildProduct<DirectChildOutput, false, CopyOuterPairs>(leaves, masks, work, io, high);
        if constexpr (!DirectChildOutput) {
            Half::template BitOr<Words * Rows>(high, leaves, leaves);
            PipeBarrier<PIPE_V>();
        }
        LoadChildOperands<StridedCopy, CopyOuterPairs>(leaves, mixed);
        ComputeChildProduct<false, false, CopyOuterPairs>(leaves, masks, work, io, mixed);

        return low;
    }

    __aicore__ static inline void AssembleFoldedProduct(Tensor low, Tensor high, Tensor mixed,
                                                        Tensor work, Tensor io, bool foldConstant)
    {
        constexpr uint32_t Span = HalfWords * Rows;
        static_assert(3U * Span + 2U * Layout::BankWords <= Layout::WorkWords);
        Half::template BitXor<2U * Span>(io, low, high, work);
        Half::template BitXor<2U * Span, true>(mixed, mixed, io, work);
        // Retain the two end quarters in their child slots and assemble the overlap in place.
        auto intersection = Half::SelectBank(work, low);
        auto highIntersection = Half::SelectBank(work[2U * Span + Layout::BankWords], high);
        auto lowMiddle = foldConstant ? io[Span] : low[Span];
        if (foldConstant) {
            Half::template Intersection<HalfWords>(intersection, io, mixed[Span]);
        }
        Half::template Intersection<HalfWords>(intersection[Span], lowMiddle, mixed);
        Half::template Intersection<HalfWords>(highIntersection, high, mixed[Span]);
        PipeBarrier<PIPE_V>();
        if (foldConstant) {
            Half::template BitOr<Span>(low, io, mixed[Span]);
        }
        Half::template BitOr<Span>(low[Span], lowMiddle, mixed);
        Half::template BitOr<Span>(high, high, mixed[Span]);
        PipeBarrier<PIPE_V>();
        if (foldConstant) {
            Half::template FinishIntersections<Words, false>(low, intersection);
        } else {
            Half::template FinishIntersections<HalfWords, false>(low[Span], intersection[Span]);
        }
        Half::template FinishIntersections<HalfWords>(high, highIntersection);
    }
};

template <uint32_t Rows>
class InPlaceCrt256 {
    friend class InPlaceWideFold<Rows>;
    using Layout = InPlaceCrtLayout256<Rows>;
    static constexpr uint32_t Width = 32U;
    static constexpr uint32_t Words = Layout::Words;
    static constexpr uint32_t Batch = Layout::Batch;
    static constexpr uint32_t Leaves = Layout::Leaves;
    static constexpr uint32_t BatchWords = Layout::BatchWords;
    static constexpr uint32_t BankWords = Layout::BankWords;
    static constexpr uint32_t WorkWords = Layout::WorkWords;
    static constexpr uint32_t SpareWords = Layout::SpareWords;
    static_assert(Words * sizeof(uint32_t) == Width && Leaves % Batch == 0U);
    using Tensor = LocalTensor<uint32_t>;
    using Half = InPlaceWideFold<Rows>;
    using Reduction = WideReduce<Width, Rows>;

    struct LinearGate {
        uint32_t destination;
        uint32_t left;
        uint32_t right;
    };

    static constexpr uint32_t LinearScratchOffset(uint32_t destination, uint32_t gate)
    {
        const uint32_t relative = gate * (Rows + BankWords);
        const uint32_t scratchBank = (Layout::StoragePlanes * Rows + relative) / BankWords;
        const uint32_t destinationBank = destination * Rows / BankWords;
        // Both buffers start in the same arena and their offsets are
        // whole bank spans, so the relative bank is known at compilation.
        return relative + ((scratchBank ^ destinationBank) & 1U ? 0U : BankWords);
    }

    template <uint32_t Count>
    __aicore__ static inline void RunLinearGates(Tensor slots, Tensor scratch, const LinearGate (&gates)[Count])
    {
        constexpr uint32_t ScratchStride = Rows + BankWords;
        static_assert(Count * ScratchStride <= WorkWords);
        #pragma unroll
        for (uint32_t i = 0U; i < Count; ++i) {
            auto dest = slots[gates[i].destination * Rows];
            auto first = slots[gates[i].left * Rows];
            auto second = slots[gates[i].right * Rows];
            auto both = scratch[LinearScratchOffset(gates[i].destination, i)];
            Half::template Intersection<1U>(both, first, second);
            Half::template BitOr<Rows>(dest, first, second);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t i = 0U; i < Count; ++i) {
            auto dest = slots[gates[i].destination * Rows];
            auto both = scratch[LinearScratchOffset(gates[i].destination, i)];
            Half::template FinishIntersections<1U, false>(dest, both);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void CopyPlane(Tensor destination, Tensor source)
    {
        Half::template BitOr<Rows>(destination, source, source);
    }

    // Confluent CRT schedule for sixteen halfword coefficients.
    static constexpr uint32_t FirstCoefficient = 56U;
    static constexpr uint32_t RawSlots[] = {1U, 0U, 4U, 10U, 63U, 64U, 65U, 66U, 67U, 68U, 69U, 70U, 17U, 18U, 11U, 16U};

    __aicore__ __attribute__((noinline, aligned(128), minsize)) static void EvaluateCrt(Tensor slots, Tensor scratch)
    {
        ICachePreLoad(4);
        {
            constexpr LinearGate Gates[] = {{71U, 65U, 70U}, {6U, 1U, 4U}, {2U, 1U, 0U}, {8U, 0U, 4U}, {3U, 1U, 10U}, {20U, 18U, 11U}, {22U, 17U, 16U}, {15U, 18U, 16U}, {13U, 11U, 16U}, {72U, 66U, 11U}, {73U, 4U, 68U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{65U, 63U, 18U}, {74U, 10U, 69U}, {75U, 64U, 17U}, {76U, 1U, 16U}, {77U, 0U, 67U}, {78U, 10U, 17U}, {79U, 4U, 11U}, {80U, 63U, 70U}, {81U, 68U, 17U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{63U, 73U, 65U}, {82U, 72U, 74U}, {83U, 78U, 79U}, {84U, 1U, 80U}, {85U, 73U, 80U}, {86U, 77U, 80U}, {88U, 77U, 6U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{39U, 83U, 86U}, {65U, 76U, 82U}, {80U, 73U, 82U}, {87U, 75U, 63U}, {89U, 71U, 63U}, {91U, 67U, 83U}, {90U, 75U, 84U}, {92U, 71U, 82U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{36U, 74U, 89U}, {34U, 82U, 90U}, {14U, 87U, 88U}, {63U, 69U, 92U}, {71U, 79U, 80U}, {28U, 75U, 89U}, {30U, 84U, 80U}, {73U, 77U, 89U}, {76U, 64U, 91U}, {83U, 67U, 65U}, {86U, 89U, 90U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{69U, 91U, 90U}, {74U, 64U, 80U}, {79U, 11U, 91U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{40U, 67U, 74U}, {47U, 83U, 81U}, {64U, 78U, 73U}, {82U, 92U, 69U}, {55U, 87U, 83U}, {56U, 76U, 83U}, {54U, 87U, 76U}, {31U, 72U, 86U}, {21U, 80U, 86U}, {88U, 65U, 73U}, {89U, 76U, 92U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{5U, 75U, 88U}, {45U, 55U, 71U}, {67U, 66U, 89U}, {69U, 68U, 89U}, {60U, 72U, 64U}, {29U, 88U, 85U}, {73U, 72U, 88U}, {74U, 18U, 64U}, {76U, 70U, 88U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{19U, 65U, 69U}, {23U, 73U, 86U}, {35U, 18U, 67U}, {50U, 70U, 74U}, {32U, 84U, 73U}, {25U, 73U, 80U}, {12U, 73U, 82U}, {64U, 77U, 74U}, {66U, 91U, 76U}, {62U, 91U, 74U}, {57U, 55U, 60U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{9U, 5U, 14U}, {46U, 47U, 45U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{33U, 23U, 85U}, {58U, 64U, 63U}, {44U, 64U, 66U}, {61U, 60U, 62U}, {41U, 35U, 40U}, {26U, 10U, 66U}, {59U, 62U, 56U}, {7U, 5U, 12U}, {49U, 50U, 45U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{53U, 41U, 79U}, {38U, 44U, 39U}, {43U, 39U, 41U}, {37U, 35U, 44U}, {24U, 26U, 19U}, {27U, 36U, 33U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{42U, 40U, 38U}, {48U, 46U, 53U}, {52U, 50U, 53U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{51U, 47U, 52U}};
            RunLinearGates(slots, scratch, Gates);
        }
    }
    __aicore__ __attribute__((noinline, aligned(128), minsize)) static void ResolveCrtResidues(Tensor slots, Tensor scratch)
    {
        ICachePreLoad(4);
        {
            constexpr LinearGate Gates[] = {{63U, 17U, 22U}, {64U, 9U, 14U}, {65U, 10U, 3U}, {66U, 16U, 11U}, {67U, 1U, 0U}, {68U, 60U, 62U}, {69U, 57U, 58U}, {70U, 49U, 52U}, {71U, 44U, 41U}, {72U, 38U, 39U}, {73U, 34U, 33U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{0U, 61U, 62U}, {10U, 58U, 59U}, {3U, 21U, 32U}, {9U, 54U, 56U}, {14U, 55U, 56U}, {11U, 51U, 50U}, {17U, 48U, 53U}, {22U, 47U, 49U}, {33U, 45U, 48U}, {39U, 44U, 37U}, {41U, 42U, 35U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{32U, 38U, 42U}, {44U, 46U, 51U}, {35U, 46U, 47U}, {45U, 37U, 43U}, {49U, 40U, 43U}, {48U, 36U, 31U}, {50U, 36U, 29U}, {53U, 34U, 27U}, {52U, 23U, 30U}, {55U, 23U, 28U}, {54U, 19U, 26U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{26U, 19U, 24U}, {23U, 12U, 7U}, {28U, 5U, 12U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{12U, 64U, 28U}, {7U, 50U, 53U}, {19U, 39U, 32U}, {24U, 17U, 35U}, {30U, 21U, 52U}, {34U, 20U, 63U}, {36U, 8U, 65U}, {29U, 18U, 66U}, {31U, 4U, 67U}, {38U, 3U, 55U}, {40U, 73U, 48U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{4U, 27U, 73U}, {8U, 25U, 3U}, {18U, 13U, 66U}, {20U, 2U, 67U}, {17U, 72U, 49U}, {21U, 72U, 41U}, {28U, 71U, 45U}, {32U, 44U, 33U}, {42U, 44U, 22U}, {35U, 70U, 11U}, {37U, 69U, 9U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{2U, 69U, 0U}, {3U, 68U, 14U}, {9U, 68U, 10U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{0U, 71U, 21U}, {10U, 70U, 24U}, {14U, 31U, 36U}, {11U, 29U, 34U}, {13U, 15U, 29U}, {22U, 6U, 31U}};
            RunLinearGates(slots, scratch, Gates);
        }
    }
    __aicore__ __attribute__((noinline, aligned(128), minsize)) static void ReconstructCrt(Tensor slots, Tensor scratch)
    {
        ICachePreLoad(4);
        {
            constexpr LinearGate Gates[] = {{6U, 7U, 30U}, {15U, 19U, 54U}, {24U, 40U, 23U}, {21U, 8U, 4U}, {25U, 26U, 5U}, {34U, 9U, 42U}, {27U, 23U, 38U}, {36U, 17U, 42U}, {29U, 5U, 37U}, {31U, 2U, 3U}, {33U, 10U, 37U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{8U, 17U, 2U}, {7U, 38U, 37U}, {9U, 1U, 16U}, {19U, 35U, 3U}, {26U, 28U, 3U}, {23U, 17U, 32U}, {40U, 5U, 10U}, {44U, 14U, 5U}, {39U, 20U, 35U}, {41U, 11U, 28U}, {43U, 18U, 11U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{2U, 22U, 35U}, {3U, 1U, 54U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{17U, 8U, 3U}, {37U, 24U, 32U}, {45U, 4U, 27U}, {46U, 12U, 21U}, {47U, 15U, 10U}, {49U, 21U, 30U}, {48U, 38U, 6U}, {51U, 25U, 35U}, {50U, 9U, 43U}, {53U, 33U, 41U}, {52U, 25U, 0U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{4U, 27U, 11U}, {8U, 0U, 33U}, {10U, 15U, 32U}, {3U, 13U, 34U}, {12U, 28U, 34U}, {24U, 6U, 42U}, {30U, 25U, 21U}, {38U, 20U, 31U}, {35U, 28U, 15U}, {41U, 0U, 15U}, {43U, 25U, 32U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{15U, 34U, 9U}, {28U, 42U, 26U}, {25U, 0U, 44U}, {32U, 21U, 36U}, {27U, 9U, 19U}, {33U, 36U, 19U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{0U, 26U, 41U}, {9U, 5U, 48U}, {19U, 6U, 37U}, {21U, 31U, 52U}, {34U, 29U, 24U}, {42U, 54U, 12U}, {55U, 39U, 35U}, {88U, 40U, 51U}, {87U, 49U, 44U}, {89U, 36U, 43U}, {91U, 46U, 3U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{6U, 18U, 37U}, {5U, 52U, 39U}, {12U, 8U, 15U}, {24U, 18U, 33U}, {26U, 29U, 10U}, {31U, 30U, 4U}, {44U, 47U, 30U}, {35U, 3U, 23U}, {41U, 10U, 4U}, {43U, 36U, 47U}, {46U, 29U, 38U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{61U, 31U, 28U}, {69U, 52U, 35U}, {4U, 45U, 34U}, {10U, 54U, 21U}, {15U, 41U, 32U}, {30U, 50U, 91U}, {29U, 23U, 88U}, {33U, 3U, 44U}, {37U, 36U, 55U}, {74U, 42U, 25U}, {71U, 26U, 27U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{3U, 42U, 89U}, {21U, 14U, 19U}, {23U, 6U, 7U}, {28U, 6U, 40U}, {25U, 16U, 5U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{76U, 8U, 15U}, {6U, 17U, 28U}, {66U, 21U, 0U}, {73U, 10U, 2U}, {64U, 4U, 25U}, {62U, 4U, 33U}, {5U, 21U, 38U}, {7U, 21U, 26U}, {19U, 10U, 43U}, {32U, 12U, 71U}, {34U, 23U, 24U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{70U, 24U, 3U}, {0U, 9U, 74U}, {72U, 29U, 46U}, {2U, 46U, 37U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{63U, 49U, 6U}, {81U, 7U, 29U}, {4U, 30U, 5U}, {68U, 53U, 2U}, {79U, 3U, 64U}, {8U, 87U, 66U}, {10U, 37U, 72U}, {77U, 2U, 62U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{78U, 19U, 63U}, {80U, 8U, 73U}, {60U, 4U, 73U}, {2U, 0U, 81U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{67U, 2U, 60U}, {65U, 32U, 80U}};
            RunLinearGates(slots, scratch, Gates);
        }
        {
            constexpr LinearGate Gates[] = {{82U, 10U, 67U}, {75U, 34U, 67U}};
            RunLinearGates(slots, scratch, Gates);
        }
        CopyPlane(slots[56U * Rows], slots[1U * Rows]);
        CopyPlane(slots[57U * Rows], slots[20U * Rows]);
        CopyPlane(slots[58U * Rows], slots[22U * Rows]);
        CopyPlane(slots[59U * Rows], slots[14U * Rows]);
        CopyPlane(slots[83U * Rows], slots[11U * Rows]);
        CopyPlane(slots[84U * Rows], slots[13U * Rows]);
        CopyPlane(slots[85U * Rows], slots[18U * Rows]);
        CopyPlane(slots[86U * Rows], slots[16U * Rows]);
    }

public:
    static constexpr uint32_t Bytes = Layout::FoldedBytes;

    __aicore__ static inline bool Run(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                     uint32_t begin, uint32_t end, Tensor arena, uint32_t polynomial)
    {
        RunTiles<true>(first, second, output, begin, end, arena, polynomial);
        return true;
    }

    __aicore__ static inline void RunFullProduct(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                                uint32_t begin, uint32_t end)
    {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, Layout::ProductBytes);
        RunTiles<false>(first, second, output, begin, end, buffer.Get<uint32_t>(), 0U);
    }

private:
    template <bool Fold>
    __aicore__ static inline void RunTiles(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                          uint32_t begin, uint32_t end, Tensor arena, uint32_t polynomial)
    {
        constexpr uint32_t OutputWords = Fold ? Words : 2U * Words;
        constexpr uint32_t OutputWidth = OutputWords * sizeof(uint32_t);
        auto left = arena;
        auto right = left[Words * Rows];
        auto packed = right[Words * Rows];
        auto slots = packed[OutputWords * Rows];
        auto linear = slots[Layout::StoragePlanes * Rows];
        // Evaluation leaves only the first 63 planes live before the
        // leaf products. The linear stages can reuse the same arena later.
        auto work = slots[Leaves * Rows];
        auto spare = work[WorkWords];
        auto masks = slots[Layout::SlotWords];
        Tensor table;
        uint32_t spill = 0U;
        if constexpr (Fold) {
            table = masks[Layout::MaskWords];
            spill = Reduction::BuildSpillTable(polynomial, table);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }

        GlobalTensor<uint8_t> a;
        GlobalTensor<uint8_t> b;
        GlobalTensor<uint8_t> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        Load(a, b, left, right, begin, TileCount(end - begin));
        Half::template InitializeMasks<Batch>(masks);

        for (uint32_t row = begin; row < end; row += Rows) {
            const uint32_t remaining = end - row;
            const uint32_t count = TileCount(remaining);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (count < Rows) {
                const uint32_t padding = (Rows - count) * Words;
                Duplicate(left[count * Words].template ReinterpretCast<int32_t>(), 0, padding);
                Duplicate(right[count * Words].template ReinterpretCast<int32_t>(), 0, padding);
                PipeBarrier<PIPE_V>();
            }
            Unpack(slots, left, right);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            EvaluateCrt(slots, linear);
            if (row != begin) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            #pragma unroll 1
            for (uint32_t leaf = 0U; leaf < Leaves; leaf += Batch) {
                Half::template MultiplyLeavesSequentialLeft<Batch, Layout>(
                    slots[leaf * Rows], masks, work, arena, spare);
            }
            if (remaining > Rows) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                Load(a, b, left, right, row + Rows, TileCount(remaining - Rows));
            }
            ResolveCrtResidues(slots, linear);
            ReconstructCrt(slots, linear);
            PipeBarrier<PIPE_V>();
            Assemble(slots, work);
            if constexpr (Fold) {
                Reduction::template FoldSparse<true, true, true, true>(
                    slots, Half::SelectBank(work, slots), polynomial, table, spill);
            }
            Reduction::template PackColumns<OutputWords>(packed, slots);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[row * OutputWidth], packed.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * OutputWidth, 0, 0, 0});
            if (remaining <= Rows) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ static inline uint32_t TileCount(uint32_t remaining)
    {
        return remaining < Rows ? remaining : Rows;
    }

    __aicore__ static inline void Load(GlobalTensor<uint8_t> a, GlobalTensor<uint8_t> b,
                                      Tensor left, Tensor right, uint32_t row, uint32_t count)
    {
        const DataCopyExtParams transfer{1, count * Width, 0, 0, 0};
        const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
        DataCopyPad(left.template ReinterpretCast<uint8_t>(), a[row * Width], transfer, padding);
        DataCopyPad(right.template ReinterpretCast<uint8_t>(), b[row * Width], transfer, padding);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ static inline void Unpack(Tensor slots, Tensor left, Tensor right)
    {
        uint64_t source[16];
        uint64_t destination[16];
        #pragma unroll
        for (uint32_t i = 0U; i < Words; ++i) {
            source[2U * i] = left[i * Words].GetPhyAddr();
            source[2U * i + 1U] = right[i * Words].GetPhyAddr();
            destination[i] = slots[RawSlots[i] * Rows].GetPhyAddr();
            destination[Words + i] = slots[RawSlots[Words + i] * Rows].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(destination, source,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(Rows / 8U), 1U, 8U});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void Assemble(Tensor slots, Tensor work)
    {
        constexpr uint32_t ProductWords = 2U * Words;
        constexpr uint32_t OddWords = ProductWords - 1U;
        constexpr uint16_t Blocks = Rows * sizeof(uint32_t) / 32U;
        constexpr uint8_t Repeats = OddWords * Rows / BankWords;
        static_assert(ProductWords + OddWords <= FirstCoefficient);
        auto coefficients = slots[FirstCoefficient * Rows];
        auto odd = slots[ProductWords * Rows];
        auto extra = Half::SelectBank(slots[(ProductWords + OddWords) * Rows], slots);
        auto upper = slots[(2U * ProductWords + OddWords + 1U) * Rows];
        DataCopy(slots, coefficients, DataCopyParams{ProductWords, Blocks, Blocks, 0U});
        DataCopy(odd, coefficients[Rows], DataCopyParams{OddWords, Blocks, Blocks, 0U});
        PipeBarrier<PIPE_V>();
        ShiftLeft<uint32_t, false>(extra, odd, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
        ShiftRight<uint32_t, false>(upper, odd, 16U, uint64_t{64}, Repeats, UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        Half::template BitOr<(OddWords - 1U) * Rows>(extra[Rows], extra[Rows], upper);
        CopyPlane(extra[OddWords * Rows], upper[(OddWords - 1U) * Rows]);
        PipeBarrier<PIPE_V>();
        Half::template BitXor<ProductWords * Rows, true>(slots, slots, extra, work);
    }
};

template <uint32_t Width, bool Fused, uint32_t Rows = WideMulRows(Width, Fused),
          uint32_t Batch = WideMulBatch(Width)>
class WideMul {
    static constexpr uint32_t Leaves = WideMulLeaves(Width);
    static constexpr uint32_t Limbs = Width / 2U;
    static constexpr uint32_t LimbBits = Width == 4U ? 1U : Width == 8U ? 2U : Width == 16U ? 3U : 4U;
    static constexpr bool CompactFusedLayout = (Width == 8U || Width == 16U) && Fused;
    static constexpr bool SingleTile128 = UsesSingleTileMul128(Width, Fused, Batch);
    static constexpr bool TransposeMulOutput = !Fused && Width <= 8U;
    static constexpr bool NeedsRowMap = Width < 32U && !SingleTile128 && !CompactFusedLayout &&
        !TransposeMulOutput;
    static constexpr bool TransientLeft = Width != 16U || CompactFusedLayout || SingleTile128;
    static constexpr bool FullCompact64Batch = Width == 8U && Fused && Batch == kCompactMul64Batch;
    static constexpr bool ReuseOperandSlots = !FullCompact64Batch &&
        (Width == 4U || Width == 32U || CompactFusedLayout || SingleTile128);
    // Pipeline input transfers with reduction in the 32-bit fused path.
    static constexpr bool DoubleBuffered = Width == 4U && Fused;
    static constexpr bool PrefetchFullProduct = Width == 8U && !Fused && Rows > kCompactMulRows;
    static constexpr bool PrefetchWide = Width >= 4U &&
        (Width == 32U || (Fused && Width >= 8U && Rows > kCompactMulRows) ||
         (!Fused && Width == 4U) || PrefetchFullProduct);
    static_assert(!PrefetchFullProduct || !ReuseOperandSlots);
    static constexpr uint32_t PrefetchResultOffset = Width == 32U ? 0U : 8U * Rows * (Width / 4U);
    static constexpr uint32_t MaskWords = WideMulMaskWords(Width, Fused);
    static_assert(WideMulScratch(Width, Fused, Batch) >= (Width == 32U ? 1U : 2U) * Leaves / 3U);
    static_assert(!Fused || Width == 32U || WideMulScratch(Width, Fused, Batch) >= 8U * (Width / 4U));
    static_assert(!ReuseOperandSlots || 2U * Width + sizeof(uint32_t) >= Batch * sizeof(uint32_t));
    static_assert(!PrefetchWide || PrefetchResultOffset + Rows * OutputWidth(Width, Fused ? kMulReduce : kMul) / 4U
                  <= Rows * WideMulScratch(Width, Fused, Batch));
    // The four positions of a fused 32-bit basis fit in one aligned block.
    using Reduction = WideReduce<Width, Rows, DoubleBuffered ? kFused32BasisStride : 64U>;

public:
    template <bool EnableInPlaceFold = false, bool EnableInPlaceFold64 = false,
              uint32_t StreamRows64 = kInPlaceFoldRows64, bool BatchFused256Product = false, bool BankedFold256 = false,
              bool BatchedChildFold128 = false, bool CopyOuterPairs = false, bool GroupedStream64 = false,
              bool FiveBlockFold64 = false, bool KeyMajorFiveBlock = false>
    __aicore__ inline bool Run(GM_ADDR first, GM_ADDR second, GM_ADDR modulus, GM_ADDR output,
                               uint32_t begin, uint32_t end)
    {
        constexpr uint32_t DefaultBytes = WideMulBytes(Width, Fused, Rows, Batch);
        constexpr uint32_t BankedRows64 = Rows <= kCompactMulRows ? kCompactMulRows : StreamRows64;
        constexpr uint32_t FoldRows128 = BatchedChildFold128 ? kBatchedFoldRows128 : kInPlaceFoldRows128;
        constexpr uint32_t InPlaceBytes = EnableInPlaceFold ? InPlaceFoldLayout<FoldRows128>::Bytes :
            EnableInPlaceFold64 ? InPlaceFoldLayout<BankedRows64, 8U>::Bytes : 0U;
        static_assert(!EnableInPlaceFold || (Width == 16U && Fused));
        static_assert(!EnableInPlaceFold64 || (Width == 8U && Fused));
        static_assert(!BatchFused256Product || (Width == 32U && Fused));
        static_assert(!BankedFold256 || BatchFused256Product);
        static_assert(!BatchedChildFold128 || EnableInPlaceFold);
        static_assert(!CopyOuterPairs || BankedFold256);
        static_assert(!GroupedStream64 || (EnableInPlaceFold64 && BankedRows64 > kCompactMulRows));
        constexpr uint32_t BaseBytes = InPlaceBytes > DefaultBytes ? InPlaceBytes : DefaultBytes;
        static_assert(!FiveBlockFold64 || (GroupedStream64 && BankedRows64 == kInPlaceFoldRows64 &&
            FiveBlockFold64Layout::Bytes >= BaseBytes));
        static_assert(!KeyMajorFiveBlock || FiveBlockFold64);
        pipe.InitBuffer(arena, FiveBlockFold64 ? FiveBlockFold64Layout::Bytes : BaseBytes);
        auto buffer = arena.Get<uint32_t>();
        bool fold = false;
        uint32_t lowPolynomial = 0U;
        SparseQuotientPlan quotient{};
        GeometricPlan geometric{};
        if constexpr (Fused) {
            GlobalTensor<uint8_t> mod;
            mod.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
            DataCopyPad(buffer.template ReinterpretCast<uint8_t>(), mod,
                DataCopyExtParams{1, Width + 1U, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            lowPolynomial = buffer.GetValue(0);
            uint32_t upper = lowPolynomial >> 16U;
            for (uint32_t i = 1; i < Width / 4U; ++i) {
                upper |= buffer.GetValue(i);
            }
            fold = upper == 0U;
            if constexpr (Width == 32U) {
                if (!fold) {
                    constexpr uint32_t DenseRows = 128U;
                    constexpr uint32_t SpillBytes = 2U * kSpillSliceWords * sizeof(uint32_t);
                    constexpr uint32_t WindowBytes = FusedWindowWords(Width) * sizeof(uint32_t);
                    static_assert(WideMulBytes(Width, Fused, DenseRows) - SpillBytes + WindowBytes
                                  <= WideMulBytes(Width, Fused, Rows, Batch));
                    return WideMul<Width, Fused, DenseRows>::template RunTiles<false, true>(
                        first, second, output, begin, end, buffer, false, lowPolynomial, quotient);
                }
                if constexpr (DefaultBytes >= InPlaceMulLayout256<kInPlaceMulRows256>::BufferedFoldedBytes) {
                    const uint32_t blockRows = end - begin;
                    const uint32_t paddedRows = (blockRows + Rows - 1U) / Rows * Rows;
                    if (blockRows >= 4U * kInPlaceMulRows256 &&
                        InPlaceMulPaddedRows256(blockRows) <= paddedRows) {
                        if constexpr (BankedFold256) {
                            constexpr uint32_t ReuseRows = kReusedChildRows256;
                            static_assert(InPlaceMulLayout256<ReuseRows>::FoldedBytes <= DefaultBytes);
                            if (UseReusedChildFold256(blockRows)) {
                                if constexpr (CopyOuterPairs) {
                                    using Crt = InPlaceCrt256<kReusedChildRows256>;
                                    static_assert(Crt::Bytes <= DefaultBytes);
                                    return Crt::Run(first, second, output, begin, end, buffer, lowPolynomial);
                                }
                                return InPlaceFullProduct256<ReuseRows>::template RunFolded<CopyOuterPairs>(
                                    first, second, output, begin, end, buffer, lowPolynomial);
                            }
                        }
                        return InPlaceFullProduct256<kInPlaceMulRows256>::template RunFolded<
                            BatchFused256Product, BankedFold256>(
                            first, second, output, begin, end, buffer, lowPolynomial);
                    }
                }
            } else if constexpr (Width == 8U) {
                if (!fold && end - begin >= Rows) {
                    auto polynomial = buffer.template ReinterpretCast<uint64_t>();
                    fold = Reduction::PlanGeometric(polynomial, polynomial.GetValue(0), geometric) ||
                        Reduction::PlanSparseQuotient(polynomial, quotient);
                    if (!fold) {
                        quotient = {};
                    }
                }
                if constexpr (EnableInPlaceFold64) {
                    if (fold) {
                        return InPlaceWideFold<BankedRows64, 8U>::Run(
                            first, second, output, begin, end, buffer, lowPolynomial, quotient, geometric);
                    }
                    if constexpr (FiveBlockFold64) {
                        InPlaceWideFold<FiveBlockFold64Layout::MainRows, 8U>::template RunFiveBlock<KeyMajorFiveBlock>(
                            first, second, output, begin, end, buffer, lowPolynomial, buffer.GetValue(1U));
                        return true;
                    } else {
                        return InPlaceWideFold<BankedRows64, 8U>::template Run<true, false, GroupedStream64>(
                            first, second, output, begin, end, buffer, lowPolynomial);
                    }
                }
            } else if constexpr (Width == 16U) {
                if constexpr (EnableInPlaceFold) {
                    if (fold && UseInPlaceFoldTile128<FoldRows128>(end - begin)) {
                        if constexpr (BatchedChildFold128) {
                            return InPlaceWideFold<FoldRows128>::RunBatchedChildFold(
                                first, second, output, begin, end, buffer, lowPolynomial);
                        } else {
                            return InPlaceWideFold<FoldRows128>::Run(
                                first, second, output, begin, end, buffer, lowPolynomial);
                        }
                    }
                }
                constexpr uint32_t SparseRows = 448U;
                constexpr uint32_t SparseBatch = 7U;
                // Sparse folding shares the same arena and only needs
                // the output offsets and the small spill table.
                constexpr uint32_t SparseBytes = SparseRows * (3U * Width + sizeof(uint32_t) *
                    (1U + Leaves + WideMulIntermediate(Width) + WideMulScratch(Width, Fused, SparseBatch))) +
                    (6U * MaskWords + 2U * kSpillSliceWords) * sizeof(uint32_t);
                static_assert(SparseBytes <= WideMulBytes(Width, Fused, Rows, Batch));
                if (end - begin >= SparseRows) {
                    auto polynomial = buffer.template ReinterpretCast<uint64_t>();
                    const bool periodic = !fold &&
                        Reduction::PlanGeometric(polynomial, polynomial.GetValue(0), geometric);
                    uint32_t remaining = lowPolynomial;
                    #pragma unroll
                    for (uint32_t bit = 0U; bit < 4U; ++bit) {
                        remaining &= remaining - 1U;
                    }
                    const bool useQuotient = !fold && !periodic && remaining == 0U &&
                        Reduction::PlanSparseQuotient(polynomial, quotient);
                    if (fold || periodic || useQuotient) {
                        return WideMul<Width, Fused, SparseRows, SparseBatch>::template RunTiles<true>(
                            first, second, output, begin, end, buffer, true, lowPolynomial, quotient, geometric);
                    }
                }
            }
        }
        return RunTiles(first, second, output, begin, end, buffer, fold, lowPolynomial, quotient, geometric);
    }

private:
    template <uint32_t, bool, uint32_t, uint32_t>
    friend class WideMul;
    template <uint32_t, uint32_t, bool>
    friend class InPlaceWideFold;

    __aicore__ static inline void LoadFullProductOperands(
        LocalTensor<uint32_t> a, LocalTensor<uint32_t> b, GlobalTensor<uint8_t> first,
        GlobalTensor<uint8_t> second, uint32_t row, uint32_t remaining)
    {
        const uint32_t count = remaining < Rows ? remaining : Rows;
        const uint32_t bytes = count * Width;
        const auto padding = static_cast<uint8_t>(Align32(bytes) - bytes);
        const DataCopyExtParams transfer{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<uint8_t> pad{padding != 0U, 0, padding, 0};
        DataCopyPad(a.template ReinterpretCast<uint8_t>(), first[row * Width], transfer, pad);
        DataCopyPad(b.template ReinterpretCast<uint8_t>(), second[row * Width], transfer, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    template <bool SparseOnly = false, bool Dense256 = false>
    __aicore__ static inline bool RunTiles(GM_ADDR first, GM_ADDR second, GM_ADDR output,
                                          uint32_t begin, uint32_t end, LocalTensor<uint32_t> buffer,
                                          bool fold, uint32_t lowPolynomial, SparseQuotientPlan quotient,
                                          GeometricPlan geometric = {})
    {
        constexpr uint32_t ResultOffset = Dense256 ? 5U * Rows * (Width / sizeof(uint32_t)) : PrefetchResultOffset;
        static_assert(!Dense256 || (Width == 32U && Fused));
        static_assert(!Dense256 || ResultOffset + Rows * Width / sizeof(uint32_t) <=
                      Rows * WideMulScratch(Width, Fused, Batch));
        auto a = buffer;
        auto b = a[Rows * Width / 4U];
        auto rowMap = b[Rows * Width / 4U];
        LocalTensor<uint32_t> aAlt;
        LocalTensor<uint32_t> bAlt;
        LocalTensor<uint32_t> outFirst;
        LocalTensor<uint32_t> outSecond;
        if constexpr (DoubleBuffered) {
            // Each DMA slot contains a, b and y in one contiguous span.
            // The leaf multiply borrows that span after unpacking the inputs.
            outFirst = rowMap;
            aAlt = outFirst[Rows * Width / 4U];
            bAlt = aAlt[Rows * Width / 4U];
            outSecond = bAlt[Rows * Width / 4U];
            rowMap = outSecond[Rows * Width / 4U];
        }
        auto pack = SingleTile128 ? rowMap : rowMap[Rows];
        auto left = Width == 32U || (Width == 4U && Fused) || CompactFusedLayout || SingleTile128 || TransposeMulOutput
            ? pack : pack[Rows * Limbs];
        auto right = left[Rows * Leaves];
        auto work = right[Rows * WideMulIntermediate(Width)];
        auto masks = work[Rows * WideMulScratch(Width, Fused, Batch)];
        // The interpolation destination is free while multiplying leaves.
        auto multiplicationScratch = right;
        LocalTensor<uint32_t> shortPack;
        LocalTensor<uint32_t> highOffsets;
        LocalTensor<uint32_t> laneOffsets;
        LocalTensor<uint32_t> table;
        uint32_t spillBits = 0U;
        if constexpr (Fused) {
            if constexpr (Width < 32U) {
                shortPack = masks[6U * MaskWords];
            }
            if constexpr (Dense256) {
                table = masks[6U * MaskWords];
                BuildFusedWindows(a, table, work);
            } else if constexpr (Width < 32U && !SparseOnly) {
                if (!fold) {
                    table = shortPack[Rows * Limbs / 2U];
                    if constexpr (CompactFusedLayout) {
                        BuildFusedWindows(a, table, work);
                    } else {
                        highOffsets = pack;
                        laneOffsets = pack[Rows * Limbs / 2U];
                        auto basis = table[256U * PositionalEntryWords(Width)];
                        Reduction::BuildBasis(a, basis);
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                        Reduction::BuildTable(table, basis, work);
                    }
                }
            }
            if (fold && quotient.count == 0U && geometric.gap == 0U) {
                if constexpr (Width == 32U) {
                    table = masks[6U * MaskWords];
                } else {
                    table = shortPack[Rows * Limbs / 2U];
                }
                spillBits = Reduction::BuildSpillTable(lowPolynomial, table);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
        GlobalTensor<uint8_t> firstGm;
        GlobalTensor<uint8_t> secondGm;
        GlobalTensor<uint8_t> outputGm;
        firstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
        secondGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));

        uint32_t tileIndex = 0;
        if constexpr (PrefetchFullProduct) {
            LoadFullProductOperands(a, b, firstGm, secondGm, begin, end - begin);
        } else if constexpr (DoubleBuffered || PrefetchWide) {
            // The first tile is fetched up front so that the transfer of
            // tile i overlaps the arithmetic of tile i - 1.
            const uint32_t count = (end - begin) < Rows ? (end - begin) : Rows;
            const DataCopyExtParams transfer{1, count * Width, 0, 0, 0};
            const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
            DataCopyPad(a.template ReinterpretCast<uint8_t>(), firstGm[begin * Width], transfer, padding);
            DataCopyPad(b.template ReinterpretCast<uint8_t>(), secondGm[begin * Width], transfer, padding);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        for (uint32_t row = begin; row < end; row += Rows) {
            const uint32_t remaining = end - row;
            const uint32_t count = remaining < Rows ? remaining : Rows;
            const bool ping = (tileIndex & 1U) != 0U;
            const DataCopyExtParams transfer{1, count * Width, 0, 0, 0};
            const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
            auto aCur = a;
            auto bCur = b;
            auto result = PrefetchWide ? work[ResultOffset] : a;
            auto operandScratch = a;
            if constexpr (DoubleBuffered) {
                aCur = ping ? aAlt : a;
                bCur = ping ? bAlt : b;
                result = ping ? outSecond : outFirst;
                operandScratch = aCur;
                if (remaining > Rows) {
                    // Fetch the next tile while this one is reduced.
                    if (tileIndex != 0U) {
                        WaitFlag<HardEvent::V_S>(ping ? EVENT_ID4 : EVENT_ID5);
                    }
                    const uint32_t nextCount = remaining - Rows < Rows ? remaining - Rows : Rows;
                    const DataCopyExtParams next{1, nextCount * Width, 0, 0, 0};
                    auto aNext = ping ? a : aAlt;
                    auto bNext = ping ? b : bAlt;
                    DataCopyPad(aNext.template ReinterpretCast<uint8_t>(),
                                firstGm[(row + Rows) * Width], next, padding);
                    DataCopyPad(bNext.template ReinterpretCast<uint8_t>(),
                                secondGm[(row + Rows) * Width], next, padding);
                    SetFlag<HardEvent::MTE2_V>(ping ? EVENT_ID0 : EVENT_ID1);
                }
            } else if constexpr (!PrefetchWide) {
                DataCopyPad(aCur.template ReinterpretCast<uint8_t>(), firstGm[row * Width], transfer, padding);
                DataCopyPad(bCur.template ReinterpretCast<uint8_t>(), secondGm[row * Width], transfer, padding);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            if (row == begin) {
                Initialize(rowMap, masks, work);
                if constexpr (NeedsRowMap) {
                    if constexpr (Fused) {
                        BuildPack<LimbBits - 1U>(shortPack, rowMap, work);
                    } else {
                        BuildPack<LimbBits>(pack, rowMap, work);
                    }
                }
            }
            if constexpr (DoubleBuffered) {
                // The output transfer of tile i - 2 read the buffer that
                // this tile is about to overwrite.
                if (tileIndex >= 2U) {
                    WaitFlag<HardEvent::MTE3_S>(ping ? EVENT_ID3 : EVENT_ID2);
                }
                WaitFlag<HardEvent::MTE2_V>(ping ? EVENT_ID1 : EVENT_ID0);
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            if constexpr (PrefetchFullProduct) {
                const uint32_t loaded = Align32(count * Width) / sizeof(uint32_t);
                const uint32_t capacity = Rows * Width / sizeof(uint32_t);
                if (loaded < capacity) {
                    Duplicate(aCur[loaded].template ReinterpretCast<int32_t>(), 0, capacity - loaded);
                    Duplicate(bCur[loaded].template ReinterpretCast<int32_t>(), 0, capacity - loaded);
                    PipeBarrier<PIPE_V>();
                }
            }
            Unpack(aCur, bCur, left);
            if constexpr (PrefetchFullProduct) {
                if (remaining > Rows) {
                    // The leaf products use a separate arena once unpacking is complete.
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    LoadFullProductOperands(a, b, firstGm, secondGm, row + Rows, remaining - Rows);
                }
            }
            if constexpr (PrefetchWide) {
                if (tileIndex != 0U) {
                    // The previous output is read from work. Unpack uses
                    // the operand slots and can run before this wait.
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
                }
            }
            if constexpr (SingleTile128) {
                PrepareLevel<0U, Leaves / 3U>(left, work);
            } else {
                Prepare<Leaves>(left, work);
            }
            for (uint32_t leaf = 0; leaf + Batch <= Leaves; leaf += Batch) {
                MultiplyLeaves<Batch>(left[leaf * Rows], masks, multiplicationScratch, operandScratch);
            }
            if constexpr (PrefetchWide && !PrefetchFullProduct) {
                if (remaining > Rows) {
                    // The full batches are done with the input slots.
                    // A smaller final batch uses the unused work area.
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    const uint32_t nextCount = remaining - Rows < Rows ? remaining - Rows : Rows;
                    const DataCopyExtParams next{1, nextCount * Width, 0, 0, 0};
                    DataCopyPad(a.template ReinterpretCast<uint8_t>(), firstGm[(row + Rows) * Width], next, padding);
                    DataCopyPad(b.template ReinterpretCast<uint8_t>(), secondGm[(row + Rows) * Width], next, padding);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
            if constexpr (Leaves % Batch != 0U) {
                constexpr uint32_t Tail = Leaves % Batch;
                auto tailScratch = operandScratch;
                if constexpr (PrefetchWide) {
                    static_assert(TransientLeft && ReuseOperandSlots && 10U * Tail <= 9U * Batch);
                    tailScratch = multiplicationScratch[9U * Tail * Rows];
                }
                MultiplyLeaves<Tail>(left[(Leaves - Tail) * Rows], masks, multiplicationScratch, tailScratch);
            }
            if constexpr (DoubleBuffered) {
                if (remaining > 2U * Rows) {
                    SetFlag<HardEvent::V_S>(ping ? EVENT_ID5 : EVENT_ID4);
                }
            }
            auto product = Reconstruct(left, right, work);
            const uint32_t packedWords = ((count + 63U) & ~63U) * Limbs;
            if constexpr (Width == 32U) {
                if constexpr (Dense256) {
                    auto reduced = ReduceFusedWindows<ResultOffset>(product, work, table);
                    Reduction::template PackColumns<8U>(result, reduced);
                } else {
                    if constexpr (Fused) {
                        Reduction::template FoldSparse<true>(product, work, lowPolynomial, table, spillBits);
                    }
                    Reduction::template PackColumns<Fused ? 8U : 16U>(result, product);
                }
            } else if constexpr (Fused) {
                if (fold) {
                    FoldFusedColumns<SparseOnly>(product, work, lowPolynomial, table, spillBits, quotient, geometric);
                    PackFusedResult(result, product, shortPack, packedWords / 2U);
                } else if constexpr (!SparseOnly) {
                    if constexpr (CompactFusedLayout) {
                        auto reduced = ReduceFusedWindows(product, work, table);
                        PackFusedResult(result, reduced, shortPack, packedWords / 2U);
                    } else {
                        Reduction::ReduceColumns(product, result, shortPack, highOffsets, laneOffsets,
                                                 work, table, count);
                    }
                }
            } else if constexpr (SingleTile128) {
                Reduction::template PackColumns<8U, true>(result, product);
            } else if constexpr (TransposeMulOutput) {
                Reduction::template PackInterleavedColumns<Limbs, 32U / Width>(result, product);
            } else {
                Gather(result, product, pack, 0U, packedWords);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            constexpr uint32_t OutputBytes = Fused ? Width : 2U * Width;
            DataCopyPad(outputGm[row * OutputBytes], result.template ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, count * OutputBytes, 0, 0, 0});
            if constexpr (DoubleBuffered) {
                SetFlag<HardEvent::MTE3_S>(ping ? EVENT_ID3 : EVENT_ID2);
            } else if constexpr (PrefetchWide) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
            } else {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
            ++tileIndex;
        }
        if constexpr (DoubleBuffered) {
            // The last two output transfers may still be in flight.
            const uint32_t tiles = (end - begin + Rows - 1U) / Rows;
            if (tiles >= 2U) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
            } else if (tiles == 1U) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            }
        } else if constexpr (PrefetchWide) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
        }
        return true;
    }

    __aicore__ static inline void PackFusedResult(LocalTensor<uint32_t> result, LocalTensor<uint32_t> columns,
                                                  LocalTensor<uint32_t> offsets, uint32_t count)
    {
        if constexpr (CompactFusedLayout) {
            Reduction::template PackInterleavedColumns<Width / 4U, 32U / Width>(result, columns);
        } else {
            Gather(result, columns, offsets, 0U, count);
        }
    }

    template <bool SparseOnly>
    __aicore__ static inline void FoldFusedColumns(
        LocalTensor<uint32_t> product, LocalTensor<uint32_t> work, uint32_t lowPolynomial,
        LocalTensor<uint32_t> table, uint32_t spillBits, SparseQuotientPlan quotient, GeometricPlan geometric)
    {
        if constexpr (SparseOnly || Width == 8U) {
            constexpr uint32_t Span = Rows * (Width / sizeof(uint32_t));
            static_assert(PrefetchResultOffset >= 5U * Span);
            if (geometric.gap != 0U) {
                Reduction::template ApplyReductionPlan<Rows, false>(
                    product, product[Span], work, work[Span], work[2U * Span], geometric);
                return;
            }
            if (quotient.count != 0U) {
                Reduction::template ApplyReductionPlan<Rows>(
                    product, product[Span], work, work[Span], work[2U * Span], quotient);
                return;
            }
        }
        Reduction::template FoldSparse<true>(product, work, lowPolynomial, table, spillBits);
    }

    template <uint32_t Bits = kFusedWindowBits>
    __aicore__ static inline void BuildFusedWindows(LocalTensor<uint32_t> polynomial,
                                                    LocalTensor<uint32_t> table, LocalTensor<uint32_t> scratch)
    {
        constexpr uint32_t Words = Width / sizeof(uint32_t);
        constexpr uint32_t LeadingBits = (8U * Width) % Bits;
        constexpr uint32_t MaskStart = FusedWindowWords(Width, Bits) - 64U;
        auto mask = table[MaskStart];
        uint32_t low[Words];
        #pragma unroll
        for (uint32_t limb = 0; limb < Words; ++limb) {
            low[limb] = polynomial.GetValue(limb);
        }
        Reduction::template BuildWindowTable<Bits>(low, table, scratch, mask);
        Duplicate(mask.template ReinterpretCast<int32_t>(), static_cast<int32_t>(((1U << Bits) - 1U) << 2U), 64U);
        if constexpr (Width == 16U) {
            Reduction::template BuildLeadingTable<Bits, LeadingBits>(table[Words << Bits], table, scratch, mask);
        }
    }

    template <uint32_t ResultOffset = PrefetchResultOffset, uint32_t Bits = kFusedWindowBits>
    __aicore__ static inline LocalTensor<uint32_t> ReduceFusedWindows(
        LocalTensor<uint32_t> product, LocalTensor<uint32_t> work, LocalTensor<uint32_t> table)
    {
        constexpr uint32_t Words = Width / sizeof(uint32_t);
        constexpr uint32_t Span = Words * Rows;
        constexpr uint32_t LeadingBits = (8U * Width) % Bits;
        constexpr uint32_t LastDigit = (8U * Width - 1U) / Bits;
        static_assert(ResultOffset >= 4U * Span + 2U * Rows);
        auto high = product[Span];
        auto alternate = work[Span];
        auto carry = work[2U * Span];
        auto index = work[4U * Span];
        auto mask = table[FusedWindowWords(Width, Bits) - 64U];
        LocalTensor<uint32_t> reduced;
        if constexpr (Width == 16U) {
            ShiftRight(index, high[Span - Rows], 30U - LeadingBits, Rows);
            PipeBarrier<PIPE_V>();
            Reduction::template GatherWindow<Rows, LeadingBits>(alternate, table[Words << Bits], index, mask);
            reduced = Reduction::template ApplyWindow<Rows, Bits, LastDigit - 1U, true, true>(
                work, alternate, high, carry, index, index[Rows], mask, table);
        } else {
            reduced = Reduction::template ApplyWindow<Rows, Bits, LastDigit>(
                work, alternate, high, carry, index, index[Rows], mask, table);
        }
        XorWideVectors(reduced, reduced, product, carry, Span);
        return reduced;
    }

    __aicore__ static inline void Initialize(LocalTensor<uint32_t> rowMap, LocalTensor<uint32_t> masks,
                                              LocalTensor<uint32_t> scratch)
    {
        if constexpr (NeedsRowMap) {
            auto index = rowMap.template ReinterpretCast<int32_t>();
            CreateVecIndex(index, static_cast<int32_t>(0), Rows);
        }
        Duplicate(masks.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x49249249U), MaskWords);
        Duplicate(masks[1U * MaskWords].template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x92492492U), MaskWords);
        Duplicate(masks[2U * MaskWords].template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x24924924U), MaskWords);
        Duplicate(masks[3U * MaskWords].template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x9249U), MaskWords);
        Duplicate(masks[4U * MaskWords].template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x2492U), MaskWords);
        Duplicate(masks[5U * MaskWords].template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x4924U), MaskWords);
        PipeBarrier<PIPE_V>();
        // Within each transpose repeat, the rows are ordered first by
        // their position inside a 32-byte input block, then by block.
        if constexpr (NeedsRowMap) {
            constexpr uint32_t InnerBits = 4U - LimbBits;
            auto inner = scratch;
            auto block = scratch[Rows];
            auto outer = scratch[2U * Rows];
            ShiftLeft(inner, rowMap, 32U - InnerBits, Rows);
            ShiftLeft(block, rowMap, 29U - InnerBits, Rows);
            ShiftRight(outer, rowMap, InnerBits + 3U, Rows);
            PipeBarrier<PIPE_V>();
            ShiftRight(inner, inner, 27U - InnerBits, Rows);
            ShiftRight(block, block, 29U, Rows);
            ShiftLeft(outer, outer, InnerBits + 5U, Rows);
            PipeBarrier<PIPE_V>();
            ShiftLeft(block, block, 2U, Rows);
            PipeBarrier<PIPE_V>();
            auto out = rowMap.template ReinterpretCast<uint16_t>();
            Or(out, inner.template ReinterpretCast<uint16_t>(), block.template ReinterpretCast<uint16_t>(),
               Rows * 2U);
            PipeBarrier<PIPE_V>();
            Or(out, out, outer.template ReinterpretCast<uint16_t>(), Rows * 2U);
        }
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Bits>
    __aicore__ static inline void BuildPack(LocalTensor<uint32_t> offsets, LocalTensor<uint32_t> rowMap,
                                             LocalTensor<uint32_t> scratch)
    {
        constexpr uint32_t Count = Rows * (1U << Bits);
        auto logical = scratch[Count];
        auto offsetInt = logical.template ReinterpretCast<int32_t>();
        CreateVecIndex(offsetInt, static_cast<int32_t>(0), Count);
        PipeBarrier<PIPE_V>();
        if constexpr (Bits != 0U) {
            ShiftLeft(scratch, logical, 32U - Bits, Count);
            PipeBarrier<PIPE_V>();
            ShiftRight(scratch, scratch, 32U - Bits, Count);
            ShiftRight(logical, logical, static_cast<uint32_t>(Bits), Count);
            PipeBarrier<PIPE_V>();
            auto limb = scratch.template ReinterpretCast<int32_t>();
            Muls(limb, limb, static_cast<int32_t>(Rows * 4U), Count);
        }
        ShiftLeft(logical, logical, static_cast<uint32_t>(2U), Count);
        PipeBarrier<PIPE_V>();
        Gather(offsets, rowMap, logical, 0U, Count);
        PipeBarrier<PIPE_V>();
        if constexpr (Bits != 0U) {
            auto out = offsets.template ReinterpretCast<int32_t>();
            Add(out, out, scratch.template ReinterpretCast<int32_t>(), Count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline uint32_t LeafIndex(uint32_t limb)
    {
        uint32_t result = 0;
        #pragma unroll
        for (uint32_t bit = 0; bit < LimbBits; ++bit) {
            result = 3U * result + ((limb >> bit) & 1U);
        }
        return result;
    }

    __aicore__ static inline void Unpack(LocalTensor<uint32_t> a, LocalTensor<uint32_t> b,
                                         LocalTensor<uint32_t> limbs)
    {
        uint64_t input[16];
        uint64_t output[16];
        constexpr uint32_t RowsPerBlock = 16U / Limbs;
        #pragma unroll
        for (uint32_t block = 0; block < 8U; ++block) {
            input[2U * block] = a[block * 8U].GetPhyAddr();
            input[2U * block + 1U] = b[block * 8U].GetPhyAddr();
        }
        #pragma unroll
        for (uint32_t column = 0; column < 16U; ++column) {
            const uint32_t word = LeafIndex(column % Limbs) * Rows + (column / Limbs) * 8U;
            output[column] = limbs[word].GetPhyAddr();
        }
        const TransDataTo5HDParams transpose{false, false, static_cast<uint8_t>(Rows / (8U * RowsPerBlock)),
            RowsPerBlock, 8U};
        TransDataTo5HD<uint16_t>(output, input, transpose);
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Count>
    __aicore__ static inline void Prepare(LocalTensor<uint32_t> leaves, LocalTensor<uint32_t> scratch)
    {
        if constexpr (Count > 1U) {
            constexpr uint32_t Child = Count / 3U;
            Prepare<Child>(leaves, scratch);
            Prepare<Child>(leaves[Child * Rows], scratch);
            XorWideVectors<false>(leaves[2U * Child * Rows], leaves, leaves[Child * Rows], scratch, Child * Rows);
        }
    }

    template <uint32_t Level, uint32_t Child>
    __aicore__ static inline void PrepareLevel(LocalTensor<uint32_t> leaves, LocalTensor<uint32_t> scratch)
    {
        if constexpr (Child > 1U) {
            PrepareLevel<Level + 1U, Child / 3U>(leaves, scratch);
        }
        constexpr uint32_t Nodes = 1U << Level;
        constexpr uint32_t Span = Child * Rows;
        static_assert(Nodes * Child <= WideMulScratch(Width, Fused, Batch));
        // Independent nodes at this level share two vector barriers.
        // All lower subtrees have already supplied their operand sums.
        #pragma unroll
        for (uint32_t node = 0; node < Nodes; ++node) {
            const uint32_t offset = LeafIndex(node) * Rows;
            auto low = leaves[offset];
            auto high = low[Span];
            XorParts<Span>(high[Span], scratch[node * Span], low, high);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t node = 0; node < Nodes; ++node) {
            const uint32_t offset = LeafIndex(node) * Rows;
            auto mixed = leaves[offset + 2U * Span];
            FinishXor<Span>(mixed, mixed, scratch[node * Span]);
        }
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Count>
    __aicore__ static inline void Mask(
        LocalTensor<uint32_t> dest, LocalTensor<uint32_t> src, LocalTensor<uint32_t> mask)
    {
        And(dest.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
            mask.template ReinterpretCast<uint16_t>(), uint64_t{128},
            static_cast<uint8_t>(Count / 64U), BinaryRepeatParams{1U, 1U, MaskWords == 8U ? 0U : 1U, 8U, 8U, 0U});
    }

    template <uint32_t ActiveLeaves>
    __aicore__ static inline void MultiplyLeaves(LocalTensor<uint32_t> left,
                                                 LocalTensor<uint32_t> masks, LocalTensor<uint32_t> work,
                                                 LocalTensor<uint32_t> operandScratch)
    {
        constexpr uint32_t Count = ActiveLeaves * Rows;
        auto a = work;
        auto b = TransientLeft ? work : work[3U * Count];
        auto corr = b[3U * Count];
        auto partial = corr[3U * Count];
        auto transient = ReuseOperandSlots ? operandScratch : partial[3U * Count];
        ShiftRight(partial, left, 16U, Count);
        if constexpr (TransientLeft) {
            Mask<Count>(transient, left, masks[3U * MaskWords]);
        } else {
            #pragma unroll
            for (uint32_t phase = 0; phase < 3U; ++phase) {
                Mask<Count>(a[phase * Count], left, masks[(phase + 3U) * MaskWords]);
            }
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t phase = 0; phase < 3U; ++phase) {
            Mask<Count>(b[phase * Count], partial, masks[phase * MaskWords]);
        }
        PipeBarrier<PIPE_V>();

        // Each phase puts binary coefficients three bits apart. A single
        // phase convolution has at most six contributions per digit, so
        // every digit sum is isolated. The previous partial sum contains
        // only parity bits. Adding it to a product keeps each digit at
        // most seven, so parity can be projected after the addition.
        constexpr auto Repeats = static_cast<uint8_t>(Count / 64U);
        #pragma unroll
        for (uint32_t lhs = 0; lhs < 3U; ++lhs) {
            auto maskedLeft = a[lhs * Count];
            if constexpr (TransientLeft) {
                maskedLeft = transient;
            }
            auto term = lhs == 0U ? corr : partial;
            #pragma unroll
            for (uint32_t phase = 0; phase < 3U; ++phase) {
                const uint32_t rhs = (3U + phase - lhs) % 3U;
                Mul(term[phase * Count].template ReinterpretCast<int32_t>(),
                    maskedLeft.template ReinterpretCast<int32_t>(),
                    b[rhs * Count].template ReinterpretCast<int32_t>(), uint64_t{64}, Repeats,
                    BinaryRepeatParams());
            }
            PipeBarrier<PIPE_V>();
            if constexpr (TransientLeft) {
                if (lhs + 1U < 3U) {
                    Mask<Count>(transient, left, masks[(lhs + 4U) * MaskWords]);
                }
            }
            if (lhs > 0U) {
                Add(corr.template ReinterpretCast<int32_t>(), corr.template ReinterpretCast<int32_t>(),
                    partial.template ReinterpretCast<int32_t>(), uint64_t{64},
                    static_cast<uint8_t>(Repeats * 3U), BinaryRepeatParams());
                PipeBarrier<PIPE_V>();
            }
            #pragma unroll
            for (uint32_t phase = 0; phase < 3U; ++phase) {
                auto parity = corr[phase * Count];
                Mask<Count>(parity, parity, masks[phase * MaskWords]);
            }
            PipeBarrier<PIPE_V>();
        }
        auto result = left.template ReinterpretCast<uint16_t>();
        Or(result, corr.template ReinterpretCast<uint16_t>(),
           corr[Count].template ReinterpretCast<uint16_t>(), uint64_t{128}, Repeats, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        Or(result, result, corr[2U * Count].template ReinterpretCast<uint16_t>(),
           uint64_t{128}, Repeats, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void Copy(LocalTensor<uint32_t> dst, LocalTensor<uint32_t> src, uint32_t count)
    {
        Or(dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
            src.template ReinterpretCast<uint16_t>(), uint64_t{128}, static_cast<uint8_t>(count / 64U),
            BinaryRepeatParams());
    }

    template <uint32_t Count>
    __aicore__ static inline void XorParts(LocalTensor<uint32_t> either, LocalTensor<uint32_t> both,
                                          LocalTensor<uint32_t> first, LocalTensor<uint32_t> second)
    {
        static_assert(Count % 64U == 0U && Count / 64U <= 255U);
        constexpr auto Repeats = static_cast<uint8_t>(Count / 64U);
        auto a = first.template ReinterpretCast<uint16_t>();
        auto b = second.template ReinterpretCast<uint16_t>();
        And(both.template ReinterpretCast<uint16_t>(), a, b, uint64_t{128}, Repeats, BinaryRepeatParams());
        Or(either.template ReinterpretCast<uint16_t>(), a, b, uint64_t{128}, Repeats, BinaryRepeatParams());
    }

    template <uint32_t Count>
    __aicore__ static inline void FinishXor(LocalTensor<uint32_t> dest, LocalTensor<uint32_t> either,
                                           LocalTensor<uint32_t> both)
    {
        static_assert(Count % 64U == 0U && Count / 64U <= 255U);
        constexpr auto Repeats = static_cast<uint8_t>(Count / 64U);
        Sub(dest.template ReinterpretCast<int16_t>(), either.template ReinterpretCast<int16_t>(),
            both.template ReinterpretCast<int16_t>(), uint64_t{128}, Repeats, BinaryRepeatParams());
    }

    // Reversed ternary leaf order puts the low, high and mixed products of
    // every node in adjacent planes. Interpolate a whole level in vectors.
    template <uint32_t Nodes, uint32_t ProductWords>
    __aicore__ static inline LocalTensor<uint32_t> ReconstructLevel(
        LocalTensor<uint32_t> first, LocalTensor<uint32_t> second, LocalTensor<uint32_t> work)
    {
        constexpr uint32_t Span = Nodes * Rows;
        if constexpr (ProductWords == 1U) {
            auto auxiliary = Width == 32U ? work : work[Span];
            auto low = first;
            auto high = low[Span];
            auto mixed = high[Span];
            auto cross = Width == 32U ? mixed : work;
            if constexpr (Width == 32U) {
                XorWideVectors(mixed, mixed, low, auxiliary, Span);
                XorWideVectors(mixed, mixed, high, auxiliary, Span);
            } else {
                XorWideVectors<false>(cross, low, high, auxiliary, Span);
                XorWideVectors(cross, cross, mixed, auxiliary, Span);
            }
            auto upper = second[Span];
            ShiftLeft(second, cross, 16U, Span);
            ShiftRight(upper, cross, 16U, Span);
            PipeBarrier<PIPE_V>();
            static_assert(WideMulScratch(Width, Fused, Batch) >= 3U * Nodes);
            // After shifting, the mixed product is dead and can hold the
            // high word's OR while the two XORs are issued together.
            XorParts<Span>(work[Span], work, second, low);
            XorParts<Span>(mixed, work[2U * Span], upper, high);
            PipeBarrier<PIPE_V>();
            FinishXor<Span>(second, work[Span], work);
            FinishXor<Span>(upper, mixed, work[2U * Span]);
            PipeBarrier<PIPE_V>();
        } else {
            constexpr uint32_t Half = ProductWords / 2U;
            constexpr uint32_t Quarter = Half * Span;
            static_assert(WideMulScratch(Width, Fused, Batch) >= 6U * Half * Nodes);
            auto temporary = work[3U * Quarter];
            #pragma unroll
            for (uint32_t word = 0; word < Half; ++word) {
                const uint32_t offset = word * Span;
                auto lo = first[3U * offset];
                auto hi = first[3U * (Quarter + offset)];
                Copy(second[offset], lo, Span);
                Copy(second[3U * Quarter + offset], hi[Span], Span);

                // Both middle quarters use the same overlap. Store each
                // prefix in contiguous planes to finish the XORs in one pass.
                XorParts<Span>(work[offset], temporary[offset], hi, lo[Span]);
                XorParts<Span>(work[Quarter + offset], temporary[Quarter + offset], lo, lo[2U * Span]);
                XorParts<Span>(work[2U * Quarter + offset], temporary[2U * Quarter + offset], hi[Span], hi[2U * Span]);
            }
            PipeBarrier<PIPE_V>();
            FinishXor<3U * Quarter>(work, work, temporary);
            PipeBarrier<PIPE_V>();

            auto middle = second[Quarter];
            XorParts<Quarter>(middle, temporary, work, work[Quarter]);
            XorParts<Quarter>(middle[Quarter], temporary[Quarter], work, work[2U * Quarter]);
            PipeBarrier<PIPE_V>();
            FinishXor<2U * Quarter>(middle, middle, temporary);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Nodes == 1U) {
            return second;
        } else {
            return ReconstructLevel<Nodes / 3U, 2U * ProductWords>(second, first, work);
        }
    }

    __aicore__ static inline LocalTensor<uint32_t> Reconstruct(
        LocalTensor<uint32_t> first, LocalTensor<uint32_t> second, LocalTensor<uint32_t> work)
    {
        return ReconstructLevel<Leaves / 3U, 1U>(first, second, work);
    }


    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
};

} // namespace NsGf2Poly
#endif
