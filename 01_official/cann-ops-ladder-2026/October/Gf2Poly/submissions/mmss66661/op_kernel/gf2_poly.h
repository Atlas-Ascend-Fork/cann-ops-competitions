#ifndef GF2POLY_H
#define GF2POLY_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#define GF2POLY_DEVICE
#include "gf2_poly_tiling_data.h"
#undef GF2POLY_DEVICE
#include "gf2_poly_wide_reduce.h"
#include "gf2_poly_wide_mul.h"

namespace NsGf2Poly {
using namespace AscendC;

template <bool SmallTable>
__aicore__ inline uint64_t MultiplyWord(uint32_t a, uint32_t b)
{
    const uint64_t a0 = a;
    const uint64_t a1 = a0 << 1U;
    const uint64_t a2 = a0 << 2U;
    uint64_t result = 0;
    if constexpr (SmallTable) {
        const uint64_t table[8] = {0, a0, a1, a0 ^ a1, a2, a0 ^ a2, a1 ^ a2, a0 ^ a1 ^ a2};
        for (uint32_t shift = 0; shift < 32U; shift += 3U) {
            result ^= table[(b >> shift) & 7U] << shift;
        }
    } else {
        const uint64_t a3 = a0 << 3U;
        const uint64_t table[16] = {
            0, a0, a1, a0 ^ a1, a2, a0 ^ a2, a1 ^ a2, a0 ^ a1 ^ a2,
            a3, a0 ^ a3, a1 ^ a3, a0 ^ a1 ^ a3, a2 ^ a3, a0 ^ a2 ^ a3,
            a1 ^ a2 ^ a3, a0 ^ a1 ^ a2 ^ a3
        };
        for (uint32_t shift = 0; shift < 32U; shift += 4U) {
            result ^= table[(b >> shift) & 15U] << shift;
        }
    }
    return result;
}

__aicore__ inline uint64_t MultiplyPackedWord(uint32_t a, uint32_t b)
{
    constexpr uint64_t Mask = 0x1111111111111111ULL;
    const uint64_t a0 = a & Mask;
    const uint64_t a1 = a & (Mask << 1U);
    const uint64_t a2 = a & (Mask << 2U);
    const uint64_t a3 = a & (Mask << 3U);
    const uint64_t b0 = b & Mask;
    const uint64_t b1 = b & (Mask << 1U);
    const uint64_t b2 = b & (Mask << 2U);
    const uint64_t b3 = b & (Mask << 3U);
    // Each product has at most eight terms per coefficient. Four bits
    // between coefficients keep carries from reaching the next coefficient.
    const uint64_t p0 = a0 * b0 ^ a1 * b3 ^ a2 * b2 ^ a3 * b1;
    const uint64_t p1 = a0 * b1 ^ a1 * b0 ^ a2 * b3 ^ a3 * b2;
    const uint64_t p2 = a0 * b2 ^ a1 * b1 ^ a2 * b0 ^ a3 * b3;
    const uint64_t p3 = a0 * b3 ^ a1 * b2 ^ a2 * b1 ^ a3 * b0;
    return (p0 & Mask) | (p1 & (Mask << 1U)) | (p2 & (Mask << 2U)) | (p3 & (Mask << 3U));
}

template <uint32_t Words, bool SmallTable, bool PackedLeaf = false, typename ProductWord>
__aicore__ inline void Multiply(const uint32_t* a, const uint32_t* b, ProductWord* result)
{
    constexpr bool WideProduct = sizeof(ProductWord) == sizeof(uint64_t);
    static_assert(WideProduct || sizeof(ProductWord) == sizeof(uint32_t));
    if constexpr (Words == 1U) {
        const uint64_t value = PackedLeaf || WideProduct ? MultiplyPackedWord(a[0], b[0]) :
            MultiplyWord<SmallTable>(a[0], b[0]);
        if constexpr (WideProduct) {
            result[0] = value;
        } else {
            result[0] = static_cast<uint32_t>(value);
            result[1] = static_cast<uint32_t>(value >> 32U);
        }
    } else {
        constexpr uint32_t Half = Words / 2U;
        constexpr uint32_t ChildWords = WideProduct ? Half : Words;
        uint32_t left[Half];
        uint32_t right[Half];
        ProductWord middle[ChildWords];
        #pragma unroll
        for (uint32_t i = 0; i < Half; ++i) {
            left[i] = a[i] ^ a[i + Half];
            right[i] = b[i] ^ b[i + Half];
        }
        Multiply<Half, SmallTable, PackedLeaf>(a, b, result);
        Multiply<Half, SmallTable, PackedLeaf>(a + Half, b + Half, result + ChildWords);
        Multiply<Half, SmallTable, PackedLeaf>(left, right, middle);
        #pragma unroll
        for (uint32_t i = 0; i < ChildWords; ++i) {
            middle[i] ^= result[i] ^ result[ChildWords + i];
        }
        if constexpr (WideProduct && Words == 2U) {
            // A one-limb child places the cross product at a 32-bit offset.
            result[0] ^= middle[0] << 32U;
            result[1] ^= middle[0] >> 32U;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < ChildWords; ++i) {
                result[ChildWords / 2U + i] ^= middle[i];
            }
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void MultiplyPackedChild128(
    uint64_t aLow, uint64_t aHigh, uint64_t bLow, uint64_t bHigh, __ubuf__ uint64_t* result)
{
    const uint32_t a[] = {static_cast<uint32_t>(aLow), static_cast<uint32_t>(aLow >> 32U),
        static_cast<uint32_t>(aHigh), static_cast<uint32_t>(aHigh >> 32U)};
    const uint32_t b[] = {static_cast<uint32_t>(bLow), static_cast<uint32_t>(bLow >> 32U),
        static_cast<uint32_t>(bHigh), static_cast<uint32_t>(bHigh >> 32U)};
    uint64_t words[4];
    Multiply<4U, false, true>(a, b, words);
    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        result[i] = words[i];
    }
}

__aicore__ inline void MultiplyPackedRow256(__ubuf__ uint64_t* first, const __ubuf__ uint64_t* second,
                                            __ubuf__ uint64_t* product)
{
    constexpr uint32_t Words = 4U;
    struct Operands {
        uint64_t aLow;
        uint64_t aHigh;
        uint64_t bLow;
        uint64_t bHigh;
    };
    Operands current{first[0], first[1], second[0], second[1]};
    Operands next{first[2], first[3], second[2], second[3]};
    const Operands mixed{current.aLow ^ next.aLow, current.aHigh ^ next.aHigh,
                         current.bLow ^ next.bLow, current.bHigh ^ next.bHigh};
    #pragma unroll 1
    for (uint32_t child = 0; child < 3U; ++child) {
        // After loading the operands, the input slot can hold the mixed child.
        auto dest = child < 2U ? product + child * Words : first;
        MultiplyPackedChild128(current.aLow, current.aHigh, current.bLow, current.bHigh, dest);
        current = next;
        next = mixed;
    }
    uint64_t middle[Words];
    #pragma unroll
    for (uint32_t i = 0; i < Words; ++i) {
        middle[i] = first[i] ^ product[i] ^ product[Words + i];
    }
    #pragma unroll
    for (uint32_t i = 0; i < Words; ++i) {
        product[Words / 2U + i] ^= middle[i];
    }
}

template <typename ProductWord = uint32_t, bool SharedChild = false>
__aicore__ inline void RunShortMul256(GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t rows)
{
    constexpr uint32_t Width = 32U;
    constexpr uint32_t Words = Width / sizeof(uint32_t);
    constexpr uint32_t SlotBytes = kShortMul256Rows * Width;
    constexpr uint32_t InputWords = Width / sizeof(ProductWord);
    constexpr uint32_t SlotWords = kShortMul256Rows * InputWords;
    static_assert(!SharedChild || sizeof(ProductWord) == sizeof(uint64_t));
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint32_t base = rows / blocks;
    const uint32_t extra = rows % blocks;
    const uint32_t begin = block * base + (block < extra ? block : extra);
    const uint32_t count = base + (block < extra ? 1U : 0U);
    const uint32_t bytes = count * Width;
    LocalTensor<uint8_t> arena(TPosition::VECCALC, 0U, ArenaBytes(kShortMul256Rows, Width, kMul));
    GlobalTensor<uint8_t> lhs;
    GlobalTensor<uint8_t> rhs;
    GlobalTensor<uint8_t> output;
    lhs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a) + begin * Width, bytes);
    rhs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b) + begin * Width, bytes);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + begin * 2U * Width, 2U * bytes);
    const DataCopyExtParams inputCopy{1, bytes, 0, 0, 0};
    const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
    DataCopyPad(arena, lhs, inputCopy, padding);
    DataCopyPad(arena[SlotBytes], rhs, inputCopy, padding);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    auto first = arena.ReinterpretCast<ProductWord>();
    auto second = first[SlotWords];
    auto result = second[SlotWords];
    for (uint32_t row = 0; row < count; ++row) {
        if constexpr (SharedChild) {
            MultiplyPackedRow256(
                reinterpret_cast<__ubuf__ uint64_t*>(first.GetPhyAddr(row * InputWords)),
                reinterpret_cast<const __ubuf__ uint64_t*>(second.GetPhyAddr(row * InputWords)),
                reinterpret_cast<__ubuf__ uint64_t*>(result.GetPhyAddr(2U * row * InputWords)));
        } else {
            uint32_t left[Words];
            uint32_t right[Words];
            ProductWord product[2U * InputWords];
            if constexpr (sizeof(ProductWord) == sizeof(uint64_t)) {
                #pragma unroll
                for (uint32_t i = 0; i < InputWords; ++i) {
                    const uint64_t lhsWord = first.GetValue(row * InputWords + i);
                    const uint64_t rhsWord = second.GetValue(row * InputWords + i);
                    left[2U * i] = static_cast<uint32_t>(lhsWord);
                    left[2U * i + 1U] = static_cast<uint32_t>(lhsWord >> 32U);
                    right[2U * i] = static_cast<uint32_t>(rhsWord);
                    right[2U * i + 1U] = static_cast<uint32_t>(rhsWord >> 32U);
                }
            } else {
                #pragma unroll
                for (uint32_t i = 0; i < Words; ++i) {
                    left[i] = first.GetValue(row * Words + i);
                    right[i] = second.GetValue(row * Words + i);
                }
            }
            Multiply<Words, false, true>(left, right, product);
            #pragma unroll
            for (uint32_t i = 0; i < 2U * InputWords; ++i) {
                result.SetValue(2U * row * InputWords + i, product[i]);
            }
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(output, arena[2U * SlotBytes], {1, 2U * bytes, 0, 0, 0});
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__aicore__ inline uint16_t MultiplyByte(uint32_t a, uint32_t b)
{
    uint32_t result = 0;
    #pragma unroll
    for (uint32_t bit = 0; bit < 8U; ++bit) {
        result ^= ((0U - ((b >> bit) & 1U)) & a) << bit;
    }
    return static_cast<uint16_t>(result);
}

__aicore__ inline uint8_t ReduceSingleByteProduct(uint32_t product, uint32_t lowTerms)
{
    // Position degree 14 at the top of the word. Each left shift drops
    // the leading coefficient, and its sign mask selects the feedback.
    uint32_t state = product << 17U;
    const uint32_t feedback = lowTerms << 24U;
    #pragma unroll
    for (uint32_t bit = 0U; bit < 7U; ++bit) {
        const uint32_t mask = 0U - (state >> 31U);
        state = (state << 1U) ^ (feedback & mask);
    }
    return static_cast<uint8_t>(state >> 24U);
}

__aicore__ inline void RunSingleByteMulReduce(GM_ADDR a, GM_ADDR b, GM_ADDR modulus, GM_ADDR y)
{
    constexpr uint32_t SlotBytes = 32U;
    LocalTensor<uint8_t> arena(TPosition::VECCALC, 0U, kSingleByteMulReduceArenaBytes);
    GlobalTensor<uint8_t> left;
    GlobalTensor<uint8_t> right;
    GlobalTensor<uint8_t> polynomial;
    GlobalTensor<uint8_t> output;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), 1U);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), 1U);
    polynomial.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), 2U);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y), 1U);
    const DataCopyExtParams transfer{1U, 1U, 0U, 0U, 0U};
    const DataCopyPadExtParams<uint8_t> padding{false, 0U, 0U, 0U};
    DataCopyPad(arena, left, transfer, padding);
    DataCopyPad(arena[SlotBytes], right, transfer, padding);
    DataCopyPad(arena[2U * SlotBytes], polynomial, transfer, padding);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const uint32_t product = MultiplyByte(arena.GetValue(0U), arena.GetValue(SlotBytes));
    arena.SetValue(0U, ReduceSingleByteProduct(product, arena.GetValue(2U * SlotBytes)));
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(output, arena, transfer);
}

__aicore__ inline void RunShortByteMulReduce(GM_ADDR a, GM_ADDR b, GM_ADDR modulus, GM_ADDR y, uint32_t rows)
{
    constexpr uint32_t SlotBytes = 32U;
    LocalTensor<uint8_t> arena(TPosition::VECCALC, 0U, kShortByteArenaBytes);
    GlobalTensor<uint8_t> left;
    GlobalTensor<uint8_t> right;
    GlobalTensor<uint8_t> polynomial;
    GlobalTensor<uint8_t> output;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), rows);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), rows);
    polynomial.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), 2U);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y), rows);
    const DataCopyExtParams copy{1, rows, 0, 0, 0};
    const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
    DataCopyPad(arena, left, copy, padding);
    DataCopyPad(arena[SlotBytes], right, copy, padding);
    DataCopyPad(arena[2U * SlotBytes], polynomial, DataCopyExtParams{1, 1U, 0, 0, 0}, padding);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const uint32_t p = 256U | arena.GetValue(2U * SlotBytes);
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t product = MultiplyByte(arena.GetValue(row), arena.GetValue(SlotBytes + row));
        // An 8-bit product has degree at most fourteen.
        #pragma unroll
        for (int32_t shift = 6; shift >= 0; --shift) {
            product ^= (0U - ((product >> (8U + shift)) & 1U)) & (p << shift);
        }
        arena.SetValue(3U * SlotBytes + row, static_cast<uint8_t>(product));
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(output, arena[3U * SlotBytes], copy);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

struct RowRange {
    uint32_t begin;
    uint32_t end;
};

__aicore__ inline RowRange RowsForBlock(uint32_t rows, uint32_t group)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t block = GetBlockIdx();
    const uint32_t groups = (rows + group - 1U) / group;
    const uint32_t base = groups / blocks;
    const uint32_t extra = groups % blocks;
    const uint32_t begin = (block * base + (block < extra ? block : extra)) * group;
    const uint32_t limit = begin + (base + (block < extra ? 1U : 0U)) * group;
    return {begin, limit < rows ? limit : rows};
}

template <uint32_t Width, uint32_t Mode, uint32_t ReduceRows = 0U, bool PaddedReduce = false,
          bool HalfwordStream = false, bool PackedHalfword = false>
class Kernel {
    static_assert(!PackedHalfword || HalfwordStream);
    static constexpr uint32_t Words = Width == 1 ? 1 : Width / 4U;
    static constexpr uint32_t OutWidth = OutputWidth(Width, Mode);
    enum class Reduction { Zero, Sparse, Low16, Nibble, Byte, Sliced, ByteDivision };
    struct SparseTerms {
        uint64_t mask[4] = {};
        uint32_t shift[4] = {};
    };

public:
    template <bool InterleaveFourRows = false, bool PrefetchFeedback = false, bool SingleRowTail = false>
    __aicore__ static inline void RunShortReduce(
        GM_ADDR input, GM_ADDR modulus, GM_ADDR output, uint32_t rows)
    {
        static_assert(Mode == kReduce && Width >= 8U);
        static_assert(!InterleaveFourRows || Width == 16U);
        static_assert(!PrefetchFeedback || InterleaveFourRows);
        static_assert(!SingleRowTail || InterleaveFourRows);
        constexpr uint32_t Limbs = Width / sizeof(uint64_t);
        constexpr uint32_t Span = kShortReduceInputBytes / (2U * Width);
        const uint32_t block = GetBlockIdx();
        const uint32_t begin = block * Span;
        const uint32_t count = SingleRowTail ? (block + 1U == GetBlockNum() ? 1U : Span) :
            (rows - begin < Span ? rows - begin : Span);
        LocalTensor<uint8_t> arena(TPosition::VECCALC, 0U, ShortReduceBytes(Width));
        auto polynomial = arena[kShortReduceInputBytes];
        GlobalTensor<uint8_t> t;
        GlobalTensor<uint8_t> p;
        GlobalTensor<uint8_t> y;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input) + 2U * Width * begin, 2U * Width * count);
        p.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
        y.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output) + Width * begin, Width * count);

        CopyIn(polynomial, p, Width);
        if constexpr (Width == 16U) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        }
        CopyIn(arena, t, 2U * Width * count);
        if constexpr (Width == 16U) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        } else {
            WaitForInput();
        }
        const auto mod = polynomial.template ReinterpretCast<uint64_t>();
        auto limbs = arena.template ReinterpretCast<uint64_t>();
        uint64_t coefficients[Limbs];
        uint64_t upper = 0U;
        #pragma unroll
        for (uint32_t limb = 0; limb < Limbs; ++limb) {
            coefficients[limb] = mod.GetValue(limb);
            upper |= limb == 0U ? coefficients[limb] >> 16U : coefficients[limb];
        }
        if constexpr (Width == 16U) {
            // The feedback table and operand DMA use disjoint UB ranges.
            if (upper != 0U && (InterleaveFourRows || count > 1U)) {
                auto feedback = arena[kShortReduceBytes].template ReinterpretCast<uint64_t>();
                // Expand the lookup when more than half the block's rows can reuse it.
                if (count > Span / 2U) {
                    BuildShortByteWindows<true, PrefetchFeedback>(coefficients, feedback);
                } else {
                    BuildShortByteWindows<false>(coefficients, feedback);
                }
            }
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        if (upper != 0U) {
            if constexpr (Width == 16U) {
                if (InterleaveFourRows || count > 1U) {
                    if (count > Span / 2U) {
                        auto feedback =
                            arena[kShortReduceBytes + kShortByteSeedBytes].template ReinterpretCast<uint64_t>();
                        if constexpr (SingleRowTail) {
                            ReduceExpandedShortFour<PrefetchFeedback>(limbs, feedback);
                        } else {
                            ReduceShortByteWindows<true, InterleaveFourRows, PrefetchFeedback>(limbs, feedback, count);
                        }
                    } else {
                        auto feedback = arena[kShortReduceBytes].template ReinterpretCast<uint64_t>();
                        ReduceShortByteWindows<false>(limbs, feedback, count);
                    }
                } else {
                    ReduceShortHorner(limbs, coefficients, count);
                }
            } else {
                ReduceShortHorner(limbs, coefficients, count);
            }
        } else if (coefficients[0] > 1U) {
            ReduceShortLow(limbs, coefficients[0], count);
        } else {
            const uint64_t mask = 0ULL - coefficients[0];
            for (uint32_t row = coefficients[0] == 0U ? 1U : 0U; row < count; ++row) {
                #pragma unroll
                for (uint32_t limb = 0; limb < Limbs; ++limb) {
                    const uint32_t index = 2U * Limbs * row + limb;
                    limbs.SetValue(Limbs * row + limb,
                        limbs.GetValue(index) ^ (limbs.GetValue(index + Limbs) & mask));
                }
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(y, arena, DataCopyExtParams{1, Width * count, 0, 0, 0});
        if constexpr (!PrefetchFeedback) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    __aicore__ static inline void RunSingleTileMul8(GM_ADDR a, GM_ADDR b, GM_ADDR y,
                                                       uint32_t rows, uint32_t group)
    {
        static_assert(Width == 1U && Mode == kMul);
        constexpr uint32_t Rows = kSingleTileMul8Rows;
        const auto range = RowsForBlock(rows, group);
        const uint32_t begin = range.begin;
        if (begin >= range.end) {
            return;
        }
        const uint32_t count = range.end - begin;
        LocalTensor<uint8_t> arena(TPosition::VECCALC, 0U, kSingleTileMul8ArenaBytes);
        GlobalTensor<uint8_t> first;
        GlobalTensor<uint8_t> second;
        GlobalTensor<uint8_t> output;
        first.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a) + begin, count);
        second.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b) + begin, count);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + 2U * begin, 2U * count);
        auto result = arena[2U * Rows];
        auto scratch = arena[4U * Rows];
        CopyByteTile(arena, first, second, Rows, 0U, count, EVENT_ID0);
        FillByteMulMasks(scratch[24U * Rows]);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        MultiplyVectorByte<Rows, false>(arena, arena[Rows], result, scratch, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(output, result, DataCopyExtParams{1, 2U * count, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool SharedOutput = false>
    __aicore__ static inline void RunSustainedByteProduct(
        GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t rows, RowRange range)
    {
        static_assert(Width == 1U && Mode == kMul);
        constexpr uint32_t Tile = SharedOutput ? kSharedOutputByteProductTile : kByteMulTile;
        constexpr uint32_t SlotBytes = InputBytes(Tile, Width, Mode) + (SharedOutput ? 0U : Align32(Tile * OutWidth));
        constexpr uint32_t ScratchBytes = VectorBytes(Tile, kByteMulSchedule);
        if (range.begin >= range.end) {
            return;
        }
        LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, 2U * SlotBytes + ScratchBytes);
        auto scratch = storage[SlotBytes];
        auto shadow = scratch[ScratchBytes];
        GlobalTensor<uint8_t> first;
        GlobalTensor<uint8_t> second;
        GlobalTensor<uint8_t> output;
        first.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), rows);
        second.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), rows);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y), rows * OutWidth);
        RunByteTiles<true, false, true, SharedOutput>(storage, shadow, scratch, {}, first, second, output,
                                                     Tile, range.begin, range.end, 0U, false, true);
    }

    __aicore__ static inline void RunHalfwordByteStream(
        GM_ADDR input, GM_ADDR modulus, GM_ADDR output, uint32_t rows, uint32_t group)
    {
        static_assert(HalfwordStream && Width == 1U && Mode == kReduce);
        constexpr uint32_t Tile = kByteHalfwordTile;
        constexpr uint32_t SlotBytes = InputBytes(Tile, Width, Mode) + Align32(Tile * OutWidth);
        const auto range = RowsForBlock(rows, group);
        if (range.begin >= range.end) {
            return;
        }
        LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, ByteHalfwordArenaBytes(Tile));
        auto table = storage[SlotBytes].template ReinterpretCast<uint32_t>();
        auto scratch = storage[SlotBytes + TableBytes(Width, Mode) + TableBuildBytes(Width, Mode)];
        auto shadow = scratch[ByteHalfwordScratchBytes(Tile)];
        GlobalTensor<uint8_t> source;
        GlobalTensor<uint8_t> mod;
        GlobalTensor<uint8_t> result;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input), 2U * rows);
        mod.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
        result.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output), rows);
        uint32_t polynomial;
        if constexpr (PackedHalfword) {
            static_assert(kByteFeedbackIndexBase >= 32U);
            // This slot lies in the gap before the first gatherable table entry.
            // Input DMA can start before the scalar pipe reads the modulus.
            auto modulusSlot = scratch[ByteFeedbackOffset(Tile)];
            CopyIn(modulusSlot, mod, Width + 1U);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            const uint32_t count = range.end - range.begin;
            CopyByteTile(storage, source, {}, Tile, range.begin, count < Tile ? count : Tile, EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            polynomial = modulusSlot.GetValue(0U);
        } else {
            CopyIn(storage, mod, Width + 1U);
            WaitForInput();
            polynomial = storage.GetValue(0U);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
        RunByteTiles<false, true>(storage, shadow, scratch, table, source, {}, result,
                                  Tile, range.begin, range.end, polynomial, true, false);
    }

    __aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR modulus, GM_ADDR y,
                               const Gf2PolyTilingData& data)
    {
        const uint32_t rows = data.totalNum;
        const uint32_t group = data.blockFactor;
        uint32_t tile = data.ubFactor;
        uint32_t schedule = data.schedule;
        const auto range = RowsForBlock(rows, group);
        const uint32_t begin = range.begin;
        const uint32_t end = range.end;
        if (begin >= end) {
            return;
        }
        if constexpr (Mode == kReduce && Width >= 4U) {
            if constexpr (ReduceRows != 0U) {
                WideReduce<Width, ReduceRows, 64U, PaddedReduce> vector;
                vector.Run(t, modulus, y, begin, end, rows);
                return;
            } else if (schedule == kWideReduceSchedule) {
                if constexpr (Width == 32U) {
                    if (end - begin <= kCompactReduce256Rows) {
                        WideReduce<Width, kCompactReduce256Rows> vector;
                        vector.Run(t, modulus, y, begin, end);
                        return;
                    }
                    if (end - begin <= 128U) {
                        WideReduce<Width, 128U> vector;
                        vector.Run(t, modulus, y, begin, end);
                        return;
                    }
                }
                WideReduce<Width> vector;
                vector.Run(t, modulus, y, begin, end);
                return;
            }
        }
        if constexpr (Mode != kReduce && Width >= 4U) {
            if constexpr (Mode == kMul && Width == 16U) {
                if (schedule == kSingleTileMul128Schedule) {
                    if (end - begin <= kSingleTileMul128Rows) {
                        WideMul<Width, false, kSingleTileMul128Rows, kSingleTileMul128Batch> vector;
                        vector.Run(a, b, modulus, y, begin, end);
                    } else {
                        WideMul<Width, false, kLargeSingleTileMul128Rows, kLargeSingleTileMul128Batch> vector;
                        vector.Run(a, b, modulus, y, begin, end);
                    }
                    return;
                }
            }
            if constexpr (Width <= 8U) {
                if (schedule == kCompactMulSchedule) {
                    constexpr uint32_t Batch = Width == 8U && Mode == kMulReduce
                        ? kCompactMul64Batch : WideMulBatch(Width);
                    WideMul<Width, Mode == kMulReduce, kCompactMulRows, Batch> vector;
                    vector.Run(a, b, modulus, y, begin, end);
                    return;
                }
            }
            if constexpr (Width == 8U && Mode == kMul) {
                if (schedule == kInPlaceProduct64Schedule) {
                    if (tile > kInPlaceProductRows64) {
                        InPlaceWideFold<kSingleTileProductRows64, Width>::RunSingleTileProduct(a, b, y, begin, end);
                    } else {
                        InPlaceWideFold<kInPlaceProductRows64, Width>::RunFullProduct(a, b, y, begin, end);
                    }
                    return;
                }
            }
            if (schedule == kWideMulSchedule) {
                if constexpr (Width == 8U && Mode == kMul) {
                    constexpr uint32_t DefaultRows = WideMulRows(Width, false);
                    constexpr uint32_t ShortRows = DefaultRows - 2U * 64U;
                    const uint32_t blockRows = end - begin;
                    const uint32_t defaultTiles = (blockRows + DefaultRows - 1U) / DefaultRows;
                    const uint32_t shortTiles = (blockRows + ShortRows - 1U) / ShortRows;
                    // Reduce padded vector work when the shorter tile fits
                    // without increasing the number of transfers.
                    if (shortTiles <= defaultTiles) {
                        WideMul<Width, false, ShortRows> vector;
                        vector.Run(a, b, modulus, y, begin, end);
                        return;
                    }
                }
                {
                    WideMul<Width, Mode == kMulReduce> vector;
                    if (vector.Run(a, b, modulus, y, begin, end)) {
                        return;
                    }
                }
                schedule = kScalarSchedule;
                tile = 512U;
            }
        }

        const uint32_t inputBytes = InputBytes(tile, Width, Mode);
        const uint32_t outputBytes = Align32(tile * OutWidth);
        pipe.InitBuffer(arena, ArenaBytes(tile, Width, Mode, schedule));
        auto input = arena.Get<uint8_t>();
        auto output = input[inputBytes];
        LocalTensor<uint8_t> second;
        if constexpr (Mode != kReduce) {
            second = input[Align32(tile * Width)];
        }
        LocalTensor<uint32_t> table;
        Reduction reduction = Reduction::Zero;
        SparseTerms sparse;
        const bool vectorByte = Width == 1U && (schedule == kByteStreamSchedule || schedule == kByteMulSchedule);
        // A block amortizes the table when it has several full vector batches.
        constexpr uint32_t ByteLookupRowsPerBlock = 16U * 128U;
        const bool byteLookup = Mode == kReduce && vectorByte && end - begin >= ByteLookupRowsPerBlock;
        const bool deferModulus = Mode != kMul && !vectorByte && end - begin <= 8U;
        LocalTensor<uint8_t> tinyMod;
        uint32_t byteModulus = 0;
        if constexpr (Mode != kMul) {
            table = input[inputBytes + outputBytes].template ReinterpretCast<uint32_t>();
            auto buildScratch = input[inputBytes + outputBytes + TableBytes(Width, Mode)]
                                    .template ReinterpretCast<uint32_t>();
            GlobalTensor<uint8_t> mod;
            mod.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(modulus), Width + 1U);
            if (deferModulus) {
                // One tile owns all these rows. Issue the modulus and
                // operand copies together, then wait for both at once.
                tinyMod = input[inputBytes + outputBytes + TableBytes(Width, Mode) - 64U];
                CopyIn(tinyMod, mod, Width + 1U);
            } else {
                CopyIn(input, mod, Width + 1U);
                WaitForInput();
                if (vectorByte) {
                    byteModulus = input.GetValue(0);
                } else {
                    reduction = InitTable(input, table, false, sparse, buildScratch);
                }
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            }
        }

        GlobalTensor<uint8_t> firstGlobal;
        GlobalTensor<uint8_t> secondGlobal;
        GlobalTensor<uint8_t> outputGlobal;
        if constexpr (Mode == kReduce) {
            firstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(t), rows * 2U * Width);
        } else {
            firstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), rows * Width);
            secondGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), rows * Width);
        }
        outputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y), rows * OutWidth);
        if constexpr (Width == 1U) {
            if (vectorByte) {
                auto scratch = input[inputBytes + outputBytes + TableBytes(Width, Mode) +
                                     TableBuildBytes(Width, Mode)];
                auto shadow = scratch[VectorBytes(tile, schedule)];
                if constexpr (Mode == kMul) {
                    if (schedule == kByteMulSchedule) {
                        RunByteTiles<true>(input, shadow, scratch, table, firstGlobal, secondGlobal, outputGlobal,
                                           tile, begin, end, byteModulus, false, true);
                        return;
                    }
                } else if constexpr (Mode == kReduce) {
                    if (byteLookup && byteModulus != 0U && end - begin > tile) {
                        RunByteTiles<false, true>(input, shadow, scratch, table, firstGlobal, secondGlobal,
                                                  outputGlobal, tile, begin, end, byteModulus, true, false);
                        return;
                    }
                }
                RunByteTiles(input, shadow, scratch, table, firstGlobal, secondGlobal, outputGlobal,
                             tile, begin, end, byteModulus, byteLookup, schedule == kByteMulSchedule);
                return;
            }
        }

        for (uint32_t start = begin; start < end; start += tile) {
            const uint32_t count = end - start < tile ? end - start : tile;
            constexpr uint32_t FirstWidth = Mode == kReduce ? 2U * Width : Width;
            CopyIn(input, firstGlobal[start * FirstWidth], count * FirstWidth);
            if constexpr (Mode != kReduce) {
                CopyIn(second, secondGlobal[start * Width], count * Width);
            }
            WaitForInput();
            if constexpr (Mode != kMul) {
                if (deferModulus && start == begin) {
                    if constexpr (Width == 1U) {
                        table.SetValue(0, 256U | tinyMod.GetValue(0));
                        reduction = Reduction::ByteDivision;
                    } else {
                        reduction = InitTable(tinyMod, table, true, sparse);
                    }
                }
            }
            Compute(input, second, output, table, reduction, sparse, count);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyPad(outputGlobal[start * OutWidth], output, {1, count * OutWidth, 0, 0, 0});
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

private:
    static constexpr uint64_t ShortProductMask = 0x9249249249249249ULL;

    __aicore__ static inline uint64_t ShortProduct(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t b)
    {
        const uint64_t b0 = b & ShortProductMask;
        const uint64_t b1 = b & (ShortProductMask << 1U);
        const uint64_t b2 = b & (ShortProductMask << 2U);
        // Each coefficient of a residue-class product has at most six terms.
        // Three-bit spacing isolates its parity from integer carries.
        const uint64_t p0 = a0 * b0 ^ a1 * b2 ^ a2 * b1;
        const uint64_t p1 = a0 * b1 ^ a1 * b0 ^ a2 * b2;
        const uint64_t p2 = a0 * b2 ^ a1 * b1 ^ a2 * b0;
        return (p0 & ShortProductMask) | (p1 & (ShortProductMask << 1U)) | (p2 & (ShortProductMask << 2U));
    }

    __aicore__ static inline void ReduceShortLow(LocalTensor<uint64_t> input, uint64_t p, uint32_t rows)
    {
        constexpr uint32_t Limbs = Width / sizeof(uint64_t);
        const uint64_t a0 = p & ShortProductMask;
        const uint64_t a1 = p & (ShortProductMask << 1U);
        const uint64_t a2 = p & (ShortProductMask << 2U);
        for (uint32_t row = 0; row < rows; ++row) {
            auto source = input[2U * Limbs * row];
            uint64_t high[Limbs];
            uint64_t spill[Limbs];
            #pragma unroll
            for (uint32_t limb = 0; limb < Limbs; ++limb) {
                high[limb] = source.GetValue(Limbs + limb);
            }
            // Only the top 16 bits of each limb can contribute to its spill.
            // Pack two of those products in disjoint 32-bit slots.
            if constexpr (Limbs == 1U) {
                spill[0] = ShortProduct(a0, a1, a2, high[0] >> 48U) >> 16U;
            } else {
                #pragma unroll
                for (uint32_t limb = 0; limb < Limbs; limb += 2U) {
                    const uint64_t top = (high[limb] >> 48U) | ((high[limb + 1U] >> 48U) << 32U);
                    const uint64_t product = ShortProduct(a0, a1, a2, top);
                    spill[limb] = (product >> 16U) & 0xffffU;
                    spill[limb + 1U] = product >> 48U;
                }
            }
            // For deg(p) < 16, the spill times p fits below the top limb.
            high[0] ^= spill[Limbs - 1U];
            #pragma unroll
            for (uint32_t limb = 0; limb < Limbs; ++limb) {
                const uint64_t carry = limb == 0U ? 0U : spill[limb - 1U];
                input.SetValue(Limbs * row + limb,
                    source.GetValue(limb) ^ ShortProduct(a0, a1, a2, high[limb]) ^ carry);
            }
        }
    }

    __aicore__ static inline void ReduceShortHorner(LocalTensor<uint64_t> input, const uint64_t* p,
                                                    uint32_t rows)
    {
        constexpr uint32_t Limbs = Width / sizeof(uint64_t);
        uint64_t basis[4][Limbs];
        #pragma unroll
        for (uint32_t limb = 0; limb < Limbs; ++limb) {
            basis[0][limb] = p[limb];
        }
        #pragma unroll
        for (uint32_t bit = 1U; bit < 4U; ++bit) {
            const uint64_t feedback = 0ULL - (basis[bit - 1U][Limbs - 1U] >> 63U);
            #pragma unroll
            for (uint32_t limb = 0; limb < Limbs; ++limb) {
                const uint64_t carry = limb == 0U ? 0U : basis[bit - 1U][limb - 1U] >> 63U;
                basis[bit][limb] = ((basis[bit - 1U][limb] << 1U) | carry) ^ (p[limb] & feedback);
            }
        }
        for (uint32_t row = 0; row < rows; ++row) {
            auto source = input[2U * Limbs * row];
            uint64_t remainder[Limbs];
            #pragma unroll
            for (uint32_t limb = 0; limb < Limbs; ++limb) {
                remainder[limb] = source.GetValue(Limbs + limb);
            }
            #pragma unroll 1
            for (uint32_t step = 0; step < 2U * Width; ++step) {
                const uint64_t digit = remainder[Limbs - 1U] >> 60U;
                uint64_t mask[4];
                #pragma unroll
                for (uint32_t bit = 0; bit < 4U; ++bit) {
                    mask[bit] = 0ULL - ((digit >> bit) & 1U);
                }
                #pragma unroll
                for (uint32_t i = Limbs; i > 0U; --i) {
                    const uint32_t limb = i - 1U;
                    const uint64_t carry = limb == 0U ? 0U : remainder[limb - 1U] >> 60U;
                    remainder[limb] = (remainder[limb] << 4U) | carry;
                    #pragma unroll
                    for (uint32_t bit = 0; bit < 4U; ++bit) {
                        remainder[limb] ^= basis[bit][limb] & mask[bit];
                    }
                }
            }
            #pragma unroll
            for (uint32_t limb = 0; limb < Limbs; ++limb) {
                input.SetValue(Limbs * row + limb, source.GetValue(limb) ^ remainder[limb]);
            }
        }
    }

    template <bool Expand, bool DeferFeedbackWait = false>
    __aicore__ static inline void BuildShortByteWindows(const uint64_t* modulus, LocalTensor<uint64_t> feedback)
    {
        static_assert(Width == 16U);
        uint64_t basis[8][2];
        basis[0][0] = modulus[0];
        basis[0][1] = modulus[1];
        #pragma unroll
        for (uint32_t bit = 1U; bit < 8U; ++bit) {
            const uint64_t low = basis[bit - 1U][0];
            const uint64_t high = basis[bit - 1U][1];
            const uint64_t mask = 0ULL - (high >> 63U);
            basis[bit][0] = (low << 1U) ^ (modulus[0] & mask);
            basis[bit][1] = ((high << 1U) | (low >> 63U)) ^ (modulus[1] & mask);
        }
        // A byte correction is the XOR of the two nibble corrections.
        #pragma unroll
        for (uint32_t position = 0U; position < 2U; ++position) {
            #pragma unroll
            for (uint32_t key = 0U; key < 16U; ++key) {
                uint64_t low = 0U;
                uint64_t high = 0U;
                #pragma unroll
                for (uint32_t bit = 0U; bit < 4U; ++bit) {
                    if ((key & (1U << bit)) != 0U) {
                        low ^= basis[4U * position + bit][0];
                        high ^= basis[4U * position + bit][1];
                    }
                }
                if constexpr (!Expand) {
                    feedback.SetValue(32U * position + key, low);
                    feedback.SetValue(32U * position + 16U + key, high);
                } else if (position == 0U) {
                    feedback.SetValue(2U * key, low);
                    feedback.SetValue(2U * key + 1U, high);
                } else {
                    // Fill a full vector datablock for the broadcast operand.
                    const uint32_t offset = 32U + 4U * key;
                    feedback.SetValue(offset, low);
                    feedback.SetValue(offset + 1U, high);
                    feedback.SetValue(offset + 2U, low);
                    feedback.SetValue(offset + 3U, high);
                }
            }
        }
        if constexpr (Expand) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            auto low = feedback.template ReinterpretCast<uint16_t>();
            auto high = feedback[32U].template ReinterpretCast<uint16_t>();
            auto lookup = feedback[kShortByteSeedBytes / sizeof(uint64_t)];
            auto result = lookup.template ReinterpretCast<uint16_t>();
            auto overlap = lookup[kShortByteLookupScratchOffset / sizeof(uint64_t)].template ReinterpretCast<uint16_t>();
            const BinaryRepeatParams broadcast{1U, 1U, 0U, 8U, 0U, 1U};
            And<uint16_t, false>(overlap, low, high, uint64_t{128}, 16U, broadcast);
            Or<uint16_t, false>(result, low, high, uint64_t{128}, 16U, broadcast);
            PipeBarrier<PIPE_V>();
            auto words = result.template ReinterpretCast<int16_t>();
            Sub<int16_t, false>(words, words, overlap.template ReinterpretCast<int16_t>(),
                uint64_t{128}, 16U, BinaryRepeatParams());
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            if constexpr (!DeferFeedbackWait) {
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }
        }
    }

    template <bool WaitForFeedback = false>
    __aicore__ static inline void ReduceExpandedShortPair(LocalTensor<uint64_t> source,
                                                          LocalTensor<uint64_t> output,
                                                          LocalTensor<uint64_t> feedback)
    {
        uint64_t firstLow = source.GetValue(2U);
        uint64_t firstHigh = source.GetValue(3U);
        uint64_t secondLow = source.GetValue(6U);
        uint64_t secondHigh = source.GetValue(7U);
        if constexpr (WaitForFeedback) {
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        #pragma unroll 2
        for (uint32_t step = 0U; step < Width; ++step) {
            // Both offsets and all four corrections are independent within a step.
            const uint32_t firstOffset = 2U * static_cast<uint32_t>(firstHigh >> 56U);
            const uint32_t secondOffset = 2U * static_cast<uint32_t>(secondHigh >> 56U);
            const uint64_t firstLowFeedback = feedback.GetValue(firstOffset);
            const uint64_t firstHighFeedback = feedback.GetValue(firstOffset + 1U);
            const uint64_t secondLowFeedback = feedback.GetValue(secondOffset);
            const uint64_t secondHighFeedback = feedback.GetValue(secondOffset + 1U);
            firstHigh = ((firstHigh << 8U) | (firstLow >> 56U)) ^ firstHighFeedback;
            firstLow = (firstLow << 8U) ^ firstLowFeedback;
            secondHigh = ((secondHigh << 8U) | (secondLow >> 56U)) ^ secondHighFeedback;
            secondLow = (secondLow << 8U) ^ secondLowFeedback;
        }
        output.SetValue(0U, source.GetValue(0U) ^ firstLow);
        output.SetValue(1U, source.GetValue(1U) ^ firstHigh);
        output.SetValue(2U, source.GetValue(4U) ^ secondLow);
        output.SetValue(3U, source.GetValue(5U) ^ secondHigh);
    }

    template <bool WaitForFeedback = false>
    __aicore__ static inline void ReduceExpandedShortFour(LocalTensor<uint64_t> input,
                                                          LocalTensor<uint64_t> feedback)
    {
        constexpr uint32_t Rows = 4U;
        uint64_t low[Rows];
        uint64_t high[Rows];
        #pragma unroll
        for (uint32_t row = 0U; row < Rows; ++row) {
            low[row] = input.GetValue(4U * row + 2U);
            high[row] = input.GetValue(4U * row + 3U);
        }
        if constexpr (WaitForFeedback) {
            // The input DMA has completed. Its scalar loads can overlap
            // expansion of the feedback table in the separate workspace.
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        #pragma unroll 2
        for (uint32_t step = 0U; step < Width; ++step) {
            uint64_t correctionLow[Rows];
            uint64_t correctionHigh[Rows];
            #pragma unroll
            for (uint32_t row = 0U; row < Rows; ++row) {
                const uint32_t offset = 2U * static_cast<uint32_t>(high[row] >> 56U);
                correctionLow[row] = feedback.GetValue(offset);
                correctionHigh[row] = feedback.GetValue(offset + 1U);
            }
            #pragma unroll
            for (uint32_t row = 0U; row < Rows; ++row) {
                high[row] = ((high[row] << 8U) | (low[row] >> 56U)) ^ correctionHigh[row];
                low[row] = (low[row] << 8U) ^ correctionLow[row];
            }
        }
        #pragma unroll
        for (uint32_t row = 0U; row < Rows; ++row) {
            input.SetValue(2U * row, input.GetValue(4U * row) ^ low[row]);
            input.SetValue(2U * row + 1U, input.GetValue(4U * row + 1U) ^ high[row]);
        }
    }

    template <bool Expanded, bool InterleaveFourRows = false, bool WaitForFeedback = false>
    __aicore__ static inline void ReduceShortByteWindows(LocalTensor<uint64_t> input,
                                                         LocalTensor<uint64_t> feedback, uint32_t rows)
    {
        static_assert(Width == 16U);
        static_assert(!WaitForFeedback || (Expanded && InterleaveFourRows));
        if constexpr (Expanded && InterleaveFourRows) {
            constexpr uint32_t Span = kShortReduceInputBytes / (2U * Width);
            static_assert(Span == 4U);
            if (rows == Span) {
                ReduceExpandedShortFour<WaitForFeedback>(input, feedback);
                return;
            }
        }
        uint32_t row = 0U;
        if constexpr (Expanded) {
            if constexpr (WaitForFeedback) {
                // The expanded short block has three rows here.
                ReduceExpandedShortPair<true>(input, input, feedback);
                row = 2U;
            } else {
                for (; row + 1U < rows; row += 2U) {
                    ReduceExpandedShortPair(input[4U * row], input[2U * row], feedback);
                }
            }
        }
        for (; row < rows; ++row) {
            auto source = input[4U * row];
            uint64_t low = source.GetValue(2U);
            uint64_t high = source.GetValue(3U);
            #pragma unroll 2
            for (uint32_t step = 0U; step < Width; ++step) {
                if constexpr (Expanded) {
                    const uint32_t offset = 2U * static_cast<uint32_t>(high >> 56U);
                    high = ((high << 8U) | (low >> 56U)) ^ feedback.GetValue(offset + 1U);
                    low = (low << 8U) ^ feedback.GetValue(offset);
                } else {
                    const auto first = static_cast<uint32_t>(high >> 56U) & 15U;
                    const auto second = static_cast<uint32_t>(high >> 60U);
                    high = ((high << 8U) | (low >> 56U)) ^
                        feedback.GetValue(first + 16U) ^ feedback.GetValue(second + 48U);
                    low = (low << 8U) ^ feedback.GetValue(first) ^ feedback.GetValue(second + 32U);
                }
            }
            input.SetValue(2U * row, source.GetValue(0U) ^ low);
            input.SetValue(2U * row + 1U, source.GetValue(1U) ^ high);
        }
    }

    template <bool PairBanks = false>
    __aicore__ static inline uint32_t ByteLanes(uint32_t count)
    {
        const uint32_t rounded = (count + 127U) & ~127U;
        return PairBanks ? rounded | (kByteMulBankBytes / sizeof(uint16_t)) : rounded;
    }

    static constexpr uint32_t BytePackRows = 256U;

    __aicore__ static inline uint32_t ByteReductionLanes(uint32_t count)
    {
        static_assert(kByteVectorTile % BytePackRows == 0U);
        return (count + BytePackRows - 1U) & ~(BytePackRows - 1U);
    }

    template <bool PackOperands = false, bool PairBanks = false>
    __aicore__ static inline void CopyByteTile(
        LocalTensor<uint8_t> dest, GlobalTensor<uint8_t> first, GlobalTensor<uint8_t> second,
        uint32_t tile, uint32_t start, uint32_t count, int32_t event)
    {
        if constexpr (PackOperands) {
            static_assert(Mode == kMul);
            const auto padding = static_cast<uint8_t>(Align32(count) - count);
            const DataCopyExtParams copy{1, count, 0, 0, 0};
            const DataCopyPadExtParams<uint8_t> pad{padding != 0U, 0, padding, 0};
            DataCopyPad(dest, first[start], copy, pad);
            DataCopyPad(dest[ByteLanes<PairBanks>(count)], second[start], copy, pad);
        } else if constexpr (Mode == kReduce) {
            const uint32_t bytes = count * 2U;
            const auto padding = static_cast<uint8_t>(Align32(bytes) - bytes);
            if constexpr (HalfwordStream) {
                if (padding != 0U && bytes >= 32U) {
                    const uint32_t prefix = bytes & ~31U;
                    DataCopyPad(dest, first[start * 2U], DataCopyExtParams{1, prefix, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                    DataCopyPad(dest[prefix], first[start * 2U + prefix],
                        DataCopyExtParams{1, bytes - prefix, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{true, 0, padding, 0});
                    SetFlag<HardEvent::MTE2_V>(event);
                    return;
                }
            }
            DataCopyPad(dest, first[start * 2U], DataCopyExtParams{1, bytes, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{padding != 0U, 0, padding, 0});
        } else {
            CopyIn(dest, first[start], count);
            CopyIn(dest[tile], second[start], count);
        }
        SetFlag<HardEvent::MTE2_V>(event);
    }

    template <bool PairBanks = false, bool StreamLookup = false, bool SustainedProduct = false,
              bool SharedOutput = false>
    __aicore__ static inline void RunByteTiles(
        LocalTensor<uint8_t> input, LocalTensor<uint8_t> shadow, LocalTensor<uint8_t> scratch,
        LocalTensor<uint32_t> table, GlobalTensor<uint8_t> first, GlobalTensor<uint8_t> second,
        GlobalTensor<uint8_t> output, uint32_t tile, uint32_t begin, uint32_t end, uint32_t p,
        bool lookup, bool byteMultiply)
    {
        constexpr uint32_t ProductTile = SharedOutput ? kSharedOutputByteProductTile : kByteMulTile;
        constexpr uint32_t OutputOffset = 18U * ProductTile + kByteMulBankBytes;
        const uint32_t total = end - begin;
        if constexpr (!PackedHalfword) {
            CopyByteTile<Mode == kMul, PairBanks>(input, first, second, tile, begin,
                                                total < tile ? total : tile, EVENT_ID0);
        }
        if constexpr (HalfwordStream) {
            if (total > tile) {
                const uint32_t next = total - tile;
                CopyByteTile(shadow, first, second, tile, begin + tile,
                    next < tile ? next : tile, EVENT_ID1);
            }
        }
        if constexpr (Mode == kReduce) {
            if (lookup) {
                static_assert(TableBuildBytes(1U, kReduce) >= 256U * sizeof(uint32_t));
                if constexpr (StreamLookup && !HalfwordStream) {
                    SetDeqScale(1.0F, 0, false);
                }
                // Build the feedback table while DMA fills its separate input slot.
                auto build = table[256U];
                if (p != 0U) {
                    if constexpr (PackedHalfword) {
                        auto digits = scratch[ByteFeedbackOffset(tile) + kByteFeedbackIndexBase]
                            .ReinterpretCast<uint16_t>();
                        BuildHalfwordByteTable(p, digits, table, build);
                    } else {
                        BuildByteTable(p, table, build);
                        if constexpr (HalfwordStream) {
                            Cast(scratch[ByteFeedbackOffset(tile) + kByteFeedbackIndexBase].ReinterpretCast<int16_t>(),
                                table.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, 256U);
                        } else {
                            Duplicate(build.ReinterpretCast<int32_t>(), 0x3fc, 64U);
                        }
                    }
                }
                Duplicate(build[64U].ReinterpretCast<int32_t>(), 0x00ff00ff, 64U);
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (Mode == kMul) {
            if (byteMultiply) {
                FillByteMulMasks<SustainedProduct>(scratch[24U * ProductTile + kByteMulBankPadding]);
            }
        }

        bool ping = false;
        for (uint32_t start = begin; start < end; start += tile) {
            const uint32_t remaining = end - start;
            const uint32_t count = remaining < tile ? remaining : tile;
            const auto current = ping ? EVENT_ID1 : EVENT_ID0;
            const auto following = ping ? EVENT_ID0 : EVENT_ID1;
            auto active = ping ? shadow : input;
            auto alternate = ping ? input : shadow;
            WaitFlag<HardEvent::MTE2_V>(current);
            if (remaining > tile && (!HalfwordStream || start != begin)) {
                if (start != begin) {
                    // Finish the previous vector reads before issuing a DMA
                    // into this slot again.
                    WaitFlag<HardEvent::V_S>(following);
                }
                const uint32_t next = remaining - tile;
                CopyByteTile<Mode == kMul, PairBanks>(alternate, first, second, tile, start + tile,
                                                    next < tile ? next : tile, following);
            }
            if (!StreamLookup && !SharedOutput && start - begin >= 2U * tile) {
                WaitFlag<HardEvent::MTE3_V>(current);
            }
            uint32_t secondOffset = tile;
            if constexpr (Mode == kMul) {
                secondOffset = ByteLanes<PairBanks>(count);
                const uint32_t copied = Align32(count);
                if (copied < secondOffset) {
                    // The DMA cleared the last partial block. Clear the rest
                    // of both operands' vector tails at the same relative offset.
                    Duplicate(active[copied].ReinterpretCast<int16_t>(), int16_t{0},
                        static_cast<uint64_t>((secondOffset - copied) / 2U), 2U, 1U,
                        static_cast<uint8_t>(secondOffset / 32U));
                    PipeBarrier<PIPE_V>();
                }
            } else if constexpr (Mode == kReduce && !HalfwordStream) {
                const uint32_t copied = Align32(count * 2U);
                const uint32_t bytes = 2U * (StreamLookup ? ByteReductionLanes(count) : ByteLanes(count));
                if (copied < bytes) {
                    Duplicate(active[copied].ReinterpretCast<int16_t>(), int16_t{0}, (bytes - copied) / 2U);
                    PipeBarrier<PIPE_V>();
                }
            }
            auto result = SharedOutput ? scratch[OutputOffset] : active[2U * tile];
            if (lookup) {
                const int32_t releaseInput = StreamLookup && remaining > 2U * tile ? current : -1;
                const int32_t waitOutput = StreamLookup && start - begin >= 2U * tile ? current : -1;
                if constexpr (HalfwordStream) {
                    ReduceByteStreamTile(active, result, scratch, table, p != 0U, tile, count,
                        releaseInput, waitOutput);
                } else {
                    ReduceVectorByte<StreamLookup>(active, result, scratch, table, p != 0U, count,
                        releaseInput, waitOutput);
                }
            } else if (byteMultiply) {
                MultiplyVectorByte<ProductTile, true, PairBanks, SustainedProduct, SharedOutput>(
                    active, active[secondOffset], result, scratch, count, start != begin);
            } else {
                ComputeVectorByte(active, active[secondOffset], result, scratch, p, count);
            }
            const bool reuse = remaining > 2U * tile;
            if (!StreamLookup && reuse) {
                SetFlag<HardEvent::V_S>(current);
            }
            SetFlag<HardEvent::V_MTE3>(current);
            WaitFlag<HardEvent::V_MTE3>(current);
            DataCopyPad(output[start * OutWidth], result,
                        DataCopyExtParams{1, count * OutWidth, 0, 0, 0});
            if constexpr (SharedOutput) {
                if (remaining > tile) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                }
            } else if (reuse) {
                SetFlag<HardEvent::MTE3_V>(current);
            }
            ping = !ping;
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    template <bool BroadcastBlock = false>
    __aicore__ static inline void FillByteMulMasks(LocalTensor<uint8_t> storage)
    {
        if constexpr (BroadcastBlock) {
            // The vector operand broadcasts one initialized 32-byte block.
            constexpr uint64_t RepeatHalfword = 0x0001000100010001ULL;
            constexpr uint64_t Coefficients[] = {0x1249U, 0x2492U, 0x4924U};
            auto masks = storage.ReinterpretCast<uint64_t>();
            #pragma unroll
            for (uint32_t phase = 0U; phase < 3U; ++phase) {
                const uint64_t pattern = Coefficients[phase] * RepeatHalfword;
                #pragma unroll
                for (uint32_t word = 0U; word < 32U / sizeof(uint64_t); ++word) {
                    masks.SetValue(phase * kByteMulBankBytes / sizeof(uint64_t) + word, pattern);
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        } else {
            auto masks = storage.ReinterpretCast<int16_t>();
            Duplicate(masks, static_cast<int16_t>(0x1249U), 128U);
            Duplicate(masks[128U], static_cast<int16_t>(0x2492U), 128U);
            Duplicate(masks[256U], static_cast<int16_t>(0x4924U), 128U);
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool ReuseFullMask = false, bool BroadcastBlock = false>
    __aicore__ static inline void MaskBytePlane(LocalTensor<uint16_t> dst, LocalTensor<uint16_t> src,
                                                LocalTensor<uint16_t> mask, uint32_t lanes)
    {
        And<uint16_t, !ReuseFullMask>(dst, src, mask, uint64_t{128}, static_cast<uint8_t>(lanes / 128U),
            BinaryRepeatParams{1U, 1U, BroadcastBlock ? 0U : 1U, 8U, 8U, 0U});
    }

    template <uint32_t Tile = kByteMulTile, bool Streaming = true, bool PairBanks = false,
              bool SustainedProduct = false, bool SharedOutput = false>
    __aicore__ static inline void MultiplyVectorByte(
        LocalTensor<uint8_t> first, LocalTensor<uint8_t> second, LocalTensor<uint8_t> output,
        LocalTensor<uint8_t> scratch, uint32_t count, bool pendingOutput = false)
    {
        const uint32_t lanes = ByteLanes<PairBanks>(count);
        constexpr bool Banked = Streaming && Mode == kMul;
        constexpr uint32_t BankLanes = kByteMulBankBytes / sizeof(uint16_t);
        constexpr uint32_t GroupLanes = 2U * BankLanes;
        static_assert(!Banked || kByteMulBankPadding >= 8U * kByteMulBankBytes);
        static_assert(!Banked || 3U * Tile / 128U <= 255U);
        static_assert(!PairBanks || (Banked && Tile % GroupLanes == BankLanes));
        static_assert(!SustainedProduct || PairBanks);
        static_assert(!SharedOutput || SustainedProduct);
        const auto repeats = static_cast<uint8_t>(lanes / 128U);
        const uint32_t groupedLanes = Banked ? (lanes + GroupLanes - 1U) & ~(GroupLanes - 1U) : lanes;
        const uint32_t pitch = PairBanks ? 2U * lanes : groupedLanes;
        auto a = scratch.ReinterpretCast<uint16_t>();
        auto b = PairBanks ? a[lanes] : a[3U * pitch + (Banked ? BankLanes : 0U)];
        auto accum = PairBanks ? a[3U * pitch + BankLanes] : b[3U * pitch];
        // Keep the operands on opposite banks across all residue classes.
        // The grouped additions also read two independent bank groups.
        const uint32_t gap = Banked && !PairBanks && (lanes & BankLanes) == 0U ? BankLanes : 0U;
        auto temp = SharedOutput ? a[9U * Tile + BankLanes] : accum[3U * lanes + gap];
        auto masks = a[12U * Tile + (Banked ? kByteMulBankPadding / sizeof(uint16_t) : 0U)];
        auto left = accum;
        auto right = accum[lanes];
        auto halves = (SharedOutput ? a : temp).ReinterpretCast<half>();

        if constexpr (Banked) {
            // Both operands are adjacent and padded to whole vector repeats.
            // Keep this vector mask active through conversion and writeback.
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            const auto operandRepeats = static_cast<uint8_t>(2U * repeats);
            Cast<half, uint8_t, false>(halves, first, RoundMode::CAST_NONE, uint64_t{128},
                operandRepeats, UnaryRepeatParams{1U, 1U, 8U, 4U});
            PipeBarrier<PIPE_V>();
            Cast<int16_t, half, false>(left.ReinterpretCast<int16_t>(), halves, RoundMode::CAST_RINT,
                uint64_t{128}, operandRepeats, UnaryRepeatParams());
        } else if (count >= Tile) {
            Cast(halves, first, RoundMode::CAST_NONE, 2U * lanes);
            PipeBarrier<PIPE_V>();
            Cast(left.ReinterpretCast<int16_t>(), halves, RoundMode::CAST_RINT, 2U * lanes);
        } else {
            Cast(halves, first, RoundMode::CAST_NONE, lanes);
            PipeBarrier<PIPE_V>();
            Cast(left.ReinterpretCast<int16_t>(), halves, RoundMode::CAST_RINT, lanes);
            PipeBarrier<PIPE_V>();
            Cast(halves, second, RoundMode::CAST_NONE, lanes);
            PipeBarrier<PIPE_V>();
            Cast(right.ReinterpretCast<int16_t>(), halves, RoundMode::CAST_RINT, lanes);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t phase = 0; phase < 3U; ++phase) {
            if constexpr (PairBanks) {
                // Adjacent operands occupy opposite bank groups after padding to odd repeats.
                MaskBytePlane<Banked, SustainedProduct>(a[phase * pitch], left, masks[phase * 128U], 2U * lanes);
            } else {
                MaskBytePlane<Banked>(a[phase * pitch], left, masks[phase * 128U], lanes);
                MaskBytePlane<Banked>(b[phase * pitch], right, masks[phase * 128U], lanes);
            }
        }
        PipeBarrier<PIPE_V>();

        // A byte product has at most seven terms per coefficient except
        // at degree seven. Only that coefficient's plane needs an
        // intermediate parity projection to avoid a radix-eight carry.
        #pragma unroll
        for (uint32_t lhs = 0; lhs < 3U; ++lhs) {
            if constexpr (SharedOutput) {
                if (lhs == 1U && pendingOutput) {
                    // The previous DMA still owns the shared partial-product slot.
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                }
            }
            auto dest = lhs == 0U ? accum : temp;
            #pragma unroll
            for (uint32_t phase = 0; phase < 3U; ++phase) {
                const uint32_t rhs = (3U + phase - lhs) % 3U;
                auto plane = dest[phase * lanes].template ReinterpretCast<int16_t>();
                auto lhsPlane = a[lhs * pitch].template ReinterpretCast<int16_t>();
                auto rhsPlane = b[rhs * pitch].template ReinterpretCast<int16_t>();
                if constexpr (Banked) {
                    Mul<int16_t, false>(plane, lhsPlane, rhsPlane, uint64_t{128}, repeats, BinaryRepeatParams());
                } else {
                    Mul(plane, lhsPlane, rhsPlane, lanes);
                }
            }
            if (!PairBanks || lhs != 0U) {
                // The first two groups write different product planes.
                PipeBarrier<PIPE_V>();
            }
            if (lhs != 0U) {
                auto total = accum.ReinterpretCast<int16_t>();
                if constexpr (Banked) {
                    Add<int16_t, false>(total, total, temp.ReinterpretCast<int16_t>(), uint64_t{128},
                        static_cast<uint8_t>(3U * repeats), BinaryRepeatParams());
                } else {
                    Add(total, total, temp.ReinterpretCast<int16_t>(), 3U * lanes);
                }
                PipeBarrier<PIPE_V>();
            }
            if (lhs == 1U) {
                if constexpr (Streaming) {
                    auto sum = accum[lanes];
                    MaskBytePlane<Banked, SustainedProduct>(sum, sum, masks[128U], lanes);
                } else {
                    for (uint32_t phase = 0; phase < 3U; ++phase) {
                        auto sum = accum[phase * lanes];
                        MaskBytePlane(sum, sum, masks[phase * 128U], lanes);
                    }
                }
                if constexpr (!SustainedProduct) {
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        #pragma unroll
        for (uint32_t phase = 0; phase < 3U; ++phase) {
            auto parity = accum[phase * lanes];
            MaskBytePlane<Banked, SustainedProduct>(parity, parity, masks[phase * 128U], lanes);
        }
        PipeBarrier<PIPE_V>();
        auto result = output.ReinterpretCast<uint16_t>();
        if constexpr (Banked) {
            auto merged = SharedOutput ? a : PairBanks ? temp : result;
            Or<uint16_t, false>(merged, accum, accum[lanes], uint64_t{128}, repeats, BinaryRepeatParams());
            PipeBarrier<PIPE_V>();
            Or<uint16_t, false>(result, merged, accum[2U * lanes], uint64_t{128}, repeats, BinaryRepeatParams());
        } else {
            Or(result, accum, accum[lanes], lanes);
            PipeBarrier<PIPE_V>();
            Or(result, result, accum[2U * lanes], lanes);
        }
    }

    __aicore__ static inline void XorVector(
        LocalTensor<uint16_t> target, LocalTensor<uint16_t> other,
        LocalTensor<uint16_t> scratch, uint32_t count)
    {
        And(scratch, target, other, count);
        PipeBarrier<PIPE_V>();
        Or(target, target, other, count);
        PipeBarrier<PIPE_V>();
        // These lanes hold nonnegative 15-bit products or 8-bit remainders.
        Sub(target.ReinterpretCast<int16_t>(), target.ReinterpretCast<int16_t>(),
            scratch.ReinterpretCast<int16_t>(), count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void ReduceByteStreamTile(
        LocalTensor<uint8_t> input, LocalTensor<uint8_t> output, LocalTensor<uint8_t> scratch,
        LocalTensor<uint32_t> table, bool nonzero, uint32_t tile, uint32_t count,
        int32_t releaseInput, int32_t waitOutput)
    {
        constexpr uint32_t RepeatLanes = 128U;
        constexpr int16_t HalfwordIndexExponent = 0x6800;
        static_assert(kByteVectorTile % RepeatLanes == 0U && kByteHalfwordTile % RepeatLanes == 0U);
        const uint32_t lanes = (count + RepeatLanes - 1U) & ~(RepeatLanes - 1U);
        const uint32_t loaded = Align32(count * sizeof(uint16_t)) / sizeof(uint16_t);
        auto source = input.ReinterpretCast<uint16_t>();
        if (loaded < lanes) {
            // The DMA initializes only the last partial datablock. Fill the
            // rest of its vector repeat before any of the passes read it.
            Duplicate(source[loaded].ReinterpretCast<int16_t>(), int16_t{0}, lanes - loaded);
            PipeBarrier<PIPE_V>();
        }
        auto low = scratch.ReinterpretCast<uint16_t>();
        auto temporary = scratch[2U * tile + kByteHalfwordBankBytes].ReinterpretCast<uint16_t>();
        auto feedback = scratch[4U * tile + kByteHalfwordBankBytes].ReinterpretCast<uint16_t>();
        if (nonzero) {
            ShiftRight(feedback, source, uint16_t{8U}, lanes);
            PipeBarrier<PIPE_V>();
            // Consecutive half encodings at 2048 yield offsets two bytes apart.
            auto indexBits = feedback.ReinterpretCast<int16_t>();
            Adds(indexBits, indexBits, HalfwordIndexExponent, lanes);
            PipeBarrier<PIPE_V>();
            auto offsets = scratch.ReinterpretCast<uint32_t>();
            Cast(offsets.ReinterpretCast<int32_t>(), feedback.ReinterpretCast<half>(), RoundMode::CAST_RINT, lanes);
            PipeBarrier<PIPE_V>();
            auto halfwordTable = scratch[ByteFeedbackOffset(tile)].ReinterpretCast<uint16_t>();
            Gather(feedback, halfwordTable, offsets, 0U, lanes);
            PipeBarrier<PIPE_V>();
        }
        // As soon as the gather consumes the offsets, reuse that space for
        // the low bytes, the XOR intersection, and the conversion scratch.
        auto masks = table[256U].ReinterpretCast<uint16_t>();
        MaskBytePlane(low, source, masks[128U], lanes);
        if (releaseInput >= 0) {
            SetFlag<HardEvent::V_S>(releaseInput);
        }
        PipeBarrier<PIPE_V>();
        if (nonzero) {
            XorVector(low, feedback, temporary, lanes);
            PipeBarrier<PIPE_V>();
        }
        auto halves = temporary.ReinterpretCast<half>();
        Cast(halves, low.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, lanes);
        PipeBarrier<PIPE_V>();
        if (waitOutput >= 0) {
            WaitFlag<HardEvent::MTE3_V>(waitOutput);
        }
        Cast(output, halves, RoundMode::CAST_RINT, lanes);
    }

    template <bool StreamLookup>
    __aicore__ static inline void ReduceVectorByte(
        LocalTensor<uint8_t> input, LocalTensor<uint8_t> output, LocalTensor<uint8_t> scratch,
        LocalTensor<uint32_t> table, bool nonzero, uint32_t count, int32_t releaseInput, int32_t waitOutput)
    {
        constexpr uint32_t Stride = kByteVectorTile / 2U;
        constexpr uint32_t BankWords = 256U / sizeof(uint32_t);
        static_assert(BytePackRows / 2U == 2U * BankWords);
        static_assert((5U * Stride + BankWords) * sizeof(uint32_t) <=
                      VectorBytes(kByteVectorTile, kByteStreamSchedule));
        const uint32_t lanes = StreamLookup ? ByteReductionLanes(count) : ByteLanes(count);
        const uint32_t words = lanes / 2U;
        auto source = input.ReinterpretCast<uint32_t>();
        auto work = scratch.ReinterpretCast<uint32_t>();
        auto offsets = work;
        auto correction = work[2U * Stride];
        auto low = work[4U * Stride + (StreamLookup ? BankWords : 0U)].template ReinterpretCast<uint16_t>();
        // Both correction planes begin in the same bank group. Reuse the
        // consumed indices for the intersection in the opposite bank group.
        auto temporary = work[StreamLookup ? BankWords : 5U * Stride].template ReinterpretCast<uint16_t>();
        auto masks = table[256U].template ReinterpretCast<uint16_t>();
        MaskBytePlane(low, source.ReinterpretCast<uint16_t>(), masks[128U], lanes);
        if (nonzero) {
            // A 32-bit input word contains two rows. Both feedback indices
            // share the same table, so issue one contiguous gather.
            ShiftRight(offsets, source, 6U, words);
            ShiftRight(offsets[words], source, 22U, words);
            if (StreamLookup && releaseInput >= 0) {
                // The input is consumed when the indices and low bytes are ready.
                SetFlag<HardEvent::V_S>(releaseInput);
            }
            PipeBarrier<PIPE_V>();
            auto offsetBits = offsets.ReinterpretCast<uint16_t>();
            MaskBytePlane(offsetBits, offsetBits, masks, 2U * lanes);
            PipeBarrier<PIPE_V>();
            Gather(correction, table, offsets, 0U, lanes);
            PipeBarrier<PIPE_V>();
            auto odd = correction[words];
            ShiftLeft(odd, odd, 16U, words);
            PipeBarrier<PIPE_V>();
            auto feedback = correction.ReinterpretCast<uint16_t>();
            auto either = odd.ReinterpretCast<uint16_t>();
            Or(feedback, feedback, either, lanes);
            PipeBarrier<PIPE_V>();
            And(temporary, low, feedback, lanes);
            Or(either, low, feedback, lanes);
            PipeBarrier<PIPE_V>();
            Sub(low.ReinterpretCast<int16_t>(), either.ReinterpretCast<int16_t>(),
                temporary.ReinterpretCast<int16_t>(), lanes);
        }
        PipeBarrier<PIPE_V>();
        auto remainders = low.ReinterpretCast<int16_t>();
        if constexpr (StreamLookup) {
            // Convert successive input blocks into the low and high halves of each output block.
            const auto repeats = static_cast<uint8_t>(lanes / BytePackRows);
            const UnaryRepeatParams stride{1U, 2U, 8U, 16U};
            if (waitOutput >= 0) {
                WaitFlag<HardEvent::MTE3_V>(waitOutput);
            }
            CastDequant<uint8_t, int16_t, true, false, false>(output, remainders, 128, repeats, stride);
            PipeBarrier<PIPE_V>();
            CastDequant<uint8_t, int16_t, true, false, true>(output, remainders[16U], 128, repeats, stride);
        } else {
            auto halves = temporary.ReinterpretCast<half>();
            Cast(halves, remainders, RoundMode::CAST_NONE, lanes);
            PipeBarrier<PIPE_V>();
            Cast(output, halves, RoundMode::CAST_RINT, lanes);
        }
    }

    __aicore__ static inline void ComputeVectorByte(
        LocalTensor<uint8_t> first, LocalTensor<uint8_t> second,
        LocalTensor<uint8_t> output, LocalTensor<uint8_t> scratch, uint32_t p, uint32_t count)
    {
        constexpr uint32_t Stride = kByteVectorTile;
        const uint32_t lanes = (count + 127U) & ~127U;
        auto work = scratch.ReinterpretCast<uint16_t>();
        auto left = work;
        auto right = work[Stride];
        auto product = work[2U * Stride];
        auto ones = work[3U * Stride];
        auto chosen = work[4U * Stride];
        auto temporary = work[5U * Stride];
        auto halves = temporary.ReinterpretCast<half>();
        Duplicate(ones.ReinterpretCast<int16_t>(), static_cast<int16_t>(1), lanes);
        if constexpr (Mode == kReduce) {
            product = first.ReinterpretCast<uint16_t>();
        } else {
            if constexpr (Mode == kMul) {
                product = output.ReinterpretCast<uint16_t>();
            }
            Cast(halves, first, RoundMode::CAST_NONE, lanes);
            PipeBarrier<PIPE_V>();
            Cast(left.ReinterpretCast<int16_t>(), halves, RoundMode::CAST_RINT, lanes);
            PipeBarrier<PIPE_V>();
            Cast(halves, second, RoundMode::CAST_NONE, lanes);
            PipeBarrier<PIPE_V>();
            Cast(right.ReinterpretCast<int16_t>(), halves, RoundMode::CAST_RINT, lanes);
            Duplicate(product.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), lanes);
            PipeBarrier<PIPE_V>();
            for (uint32_t bit = 8U; bit > 0; --bit) {
                ShiftRight(chosen, right, static_cast<uint16_t>(bit - 1U), lanes);
                ShiftLeft(product, product, static_cast<uint16_t>(1), lanes);
                PipeBarrier<PIPE_V>();
                And(chosen, chosen, ones, lanes);
                PipeBarrier<PIPE_V>();
                // Each multiplier is a coefficient bit (zero or one).
                Mul(chosen.ReinterpretCast<int16_t>(), chosen.ReinterpretCast<int16_t>(),
                    left.ReinterpretCast<int16_t>(), lanes);
                PipeBarrier<PIPE_V>();
                XorVector(product, chosen, temporary, lanes);
            }
        }
        if constexpr (Mode != kMul) {
            Duplicate(left.ReinterpretCast<int16_t>(), static_cast<int16_t>(255), lanes);
            PipeBarrier<PIPE_V>();
            And(right, product, left, lanes);
            PipeBarrier<PIPE_V>();
            uint32_t basis = p;
            for (uint32_t bit = 0; bit < 8U && p != 0; ++bit) {
                ShiftRight(chosen, product, static_cast<uint16_t>(8U + bit), lanes);
                PipeBarrier<PIPE_V>();
                And(chosen, chosen, ones, lanes);
                PipeBarrier<PIPE_V>();
                Muls(chosen.ReinterpretCast<int16_t>(), chosen.ReinterpretCast<int16_t>(),
                     static_cast<int16_t>(basis), lanes);
                PipeBarrier<PIPE_V>();
                XorVector(right, chosen, temporary, lanes);
                basis = ((basis << 1U) & 255U) ^ ((0U - (basis >> 7U)) & p);
            }
            Cast(halves, right.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, lanes);
            PipeBarrier<PIPE_V>();
            Cast(output, halves, RoundMode::CAST_RINT, lanes);
        }
    }

    __aicore__ static inline void CopyIn(LocalTensor<uint8_t> dest, GlobalTensor<uint8_t> src, uint32_t bytes)
    {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(dest, src, copy, pad);
    }

    __aicore__ static inline void WaitForInput()
    {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    __aicore__ static inline bool PrepareSparseTerms(uint32_t polynomial, SparseTerms& sparse)
    {
        for (uint32_t term = 0U; term < 4U && polynomial != 0U; ++term) {
            sparse.shift[term] = static_cast<uint32_t>(__builtin_ctz(polynomial));
            sparse.mask[term] = ~0ULL;
            polynomial &= polynomial - 1U;
        }
        return polynomial == 0U;
    }

    __aicore__ static inline Reduction InitWideNibbleTable(LocalTensor<uint64_t> input,
                                                           LocalTensor<uint64_t> digits, SparseTerms& sparse)
    {
        constexpr uint32_t Limbs = Width / 8U;
        uint64_t p[Limbs];
        uint64_t basis[Limbs];
        #pragma unroll
        for (uint32_t i = 0; i < Limbs; ++i) {
            p[i] = input.GetValue(i);
            basis[i] = p[i];
        }
        uint64_t upper = p[0] >> 16U;
        #pragma unroll
        for (uint32_t i = 1U; i < Limbs; ++i) {
            upper |= p[i];
        }
        if (upper == 0U) {
            if (p[0] == 0U) {
                return Reduction::Zero;
            }
            if (PrepareSparseTerms(static_cast<uint32_t>(p[0]), sparse)) {
                return Reduction::Sparse;
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < Limbs; ++i) {
            digits.SetValue(i, 0U);
        }
        for (uint32_t step = 1U; step < 16U; step <<= 1U) {
            for (uint32_t key = 0; key < step; ++key) {
                #pragma unroll
                for (uint32_t i = 0; i < Limbs; ++i) {
                    digits.SetValue((step + key) * Limbs + i, digits.GetValue(key * Limbs + i) ^ basis[i]);
                }
            }
            const uint64_t feedback = 0ULL - (basis[Limbs - 1U] >> 63U);
            #pragma unroll
            for (uint32_t i = Limbs - 1U; i > 0U; --i) {
                basis[i] = ((basis[i] << 1U) | (basis[i - 1U] >> 63U)) ^ (feedback & p[i]);
            }
            basis[0] = (basis[0] << 1U) ^ (feedback & p[0]);
        }
        return Reduction::Nibble;
    }

    __aicore__ static inline void GetByteBasis(uint32_t p, uint32_t* basis)
    {
        basis[0] = p;
        for (uint32_t bit = 1; bit < 8U; ++bit) {
            const uint32_t prior = basis[bit - 1U];
            basis[bit] = ((prior << 1U) & 255U) ^ ((0U - (prior >> 7U)) & p);
        }
    }

    __aicore__ static inline void BuildHalfwordByteTable(
        uint32_t p, LocalTensor<uint16_t> digits, LocalTensor<uint32_t> work, LocalTensor<uint32_t> seed)
    {
        uint32_t basis[8];
        GetByteBasis(p, basis);
        constexpr uint64_t Replicate = 0x0001000100010001ULL;
        auto lowBlock = seed.ReinterpretCast<uint64_t>();
        auto highSeed = seed[8U];
        auto highPairs = highSeed.ReinterpretCast<uint64_t>();
        // Pack successive low-nibble entries four at a time.
        const uint64_t lowBase = (static_cast<uint64_t>(basis[0]) << 16U) |
            (static_cast<uint64_t>(basis[1]) << 32U) | (static_cast<uint64_t>(basis[0] ^ basis[1]) << 48U);
        const uint64_t lowTwo = basis[2] * Replicate;
        const uint64_t lowThree = basis[3] * Replicate;
        lowBlock.SetValue(0U, lowBase);
        lowBlock.SetValue(1U, lowBase ^ lowTwo);
        lowBlock.SetValue(2U, lowBase ^ lowThree);
        lowBlock.SetValue(3U, lowBase ^ lowTwo ^ lowThree);
        // Each 32-bit entry repeats its correction in both halfwords for Brcb.
        const uint64_t highBase = static_cast<uint64_t>(basis[4] | (basis[4] << 16U)) << 32U;
        const uint64_t highOne = basis[5] * Replicate;
        const uint64_t highTwo = basis[6] * Replicate;
        const uint64_t highThree = basis[7] * Replicate;
        #pragma unroll
        for (uint32_t pair = 0U; pair < 8U; ++pair) {
            highPairs.SetValue(pair, highBase ^ ((pair & 1U) != 0U ? highOne : 0U) ^
                ((pair & 2U) != 0U ? highTwo : 0U) ^ ((pair & 4U) != 0U ? highThree : 0U));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Repeat each high nibble's correction across one 32-byte block.
        Brcb(work, highSeed, 1U, BrcbRepeatParams());
        Brcb(work[64U], highSeed[8U], 1U, BrcbRepeatParams());
        PipeBarrier<PIPE_V>();
        auto highBlocks = work.ReinterpretCast<uint16_t>();
        auto intersections = work[128U].ReinterpretCast<uint16_t>();
        auto lowSeed = seed.ReinterpretCast<uint16_t>();
        const BinaryRepeatParams lowBroadcast{1U, 1U, 0U, 8U, 8U, 0U};
        And(intersections, highBlocks, lowSeed, uint64_t{128}, 2U, lowBroadcast);
        Or(digits, highBlocks, lowSeed, uint64_t{128}, 2U, lowBroadcast);
        PipeBarrier<PIPE_V>();
        auto result = digits.ReinterpretCast<int16_t>();
        Sub(result, result, intersections.ReinterpretCast<int16_t>(), 256U);
    }

    __aicore__ static inline void BuildByteTable(
        uint32_t p, LocalTensor<uint32_t> table, LocalTensor<uint32_t> buildScratch)
    {
        // Once the seed fills an aligned UB block, extend it with vectors.
        constexpr uint32_t SeedEntries = 32U / sizeof(uint32_t);
        uint32_t byteBasis[8];
        byteBasis[0] = p;
        for (uint32_t bit = 1; bit < 8U; ++bit) {
            const uint32_t feedback = 0U - (byteBasis[bit - 1U] >> 7U);
            byteBasis[bit] = ((byteBasis[bit - 1U] << 1U) & 255U) ^ (feedback & p);
        }
        auto digits = table;
        digits.SetValue(0U, 0U);
        auto broadcast = buildScratch;
        auto temporary = buildScratch[128U];
        for (uint32_t bit = 0; bit < 8U; ++bit) {
            const uint32_t half = 1U << bit;
            if (half < SeedEntries) {
                for (uint32_t k = 0; k < half; ++k) {
                    digits.SetValue(half + k, digits.GetValue(k) ^ byteBasis[bit]);
                }
            } else {
                if (half == SeedEntries) {
                    // Publish the scalar seed before the vector pipe reads it.
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
                Duplicate(broadcast, byteBasis[bit], half);
                PipeBarrier<PIPE_V>();
                XorWideVectors<false, false>(digits[half], digits, broadcast, temporary, half);
            }
        }
    }

    __aicore__ static inline Reduction InitTable(
        LocalTensor<uint8_t> input, LocalTensor<uint32_t> table, bool small, SparseTerms& sparse,
        LocalTensor<uint32_t> buildScratch = {})
    {
        if constexpr (Width >= 8U) {
            if (small) {
                return InitWideNibbleTable(input.ReinterpretCast<uint64_t>(), table.ReinterpretCast<uint64_t>(),
                                           sparse);
            }
        }
        uint32_t p[Words];
        uint32_t basis[Words];
        uint32_t nonzero = 0;
        auto inputWords = input.ReinterpretCast<uint32_t>();
        for (uint32_t i = 0; i < Words; ++i) {
            p[i] = Width == 1 ? input.GetValue(0) : inputWords.GetValue(i);
            basis[i] = p[i];
            nonzero |= p[i];
        }
        if (nonzero == 0) {
            return Reduction::Zero;
        }

        if constexpr (Width > 1) {
            uint32_t upper = p[0] >> 16U;
            for (uint32_t i = 1; i < Words; ++i) {
                upper |= p[i];
            }
            if (upper == 0 && !small) {
                if (PrepareSparseTerms(p[0], sparse)) {
                    return Reduction::Sparse;
                }
                table.SetValue(0, 0);
                for (uint32_t step = 1, value = p[0]; step < 256U; step <<= 1U, value <<= 1U) {
                    for (uint32_t k = 0; k < step; ++k) {
                        table.SetValue(step + k, table.GetValue(k) ^ value);
                    }
                }
                return Reduction::Low16;
            }
        }

        const uint32_t entries = small ? 16U : 256U;
        const uint32_t slices = (Width == 1 || small) ? 1U : kReductionSlices;
        // Slice s gives the remainder of a digit times x^(m+8s).
        constexpr uint32_t Top = Width == 1 ? 7U : 31U;
        constexpr uint32_t Mask = Width == 1 ? 255U : 0xffffffffU;
        if constexpr (Width == 1U) {
            BuildByteTable(p[0], table, buildScratch);
            return Reduction::Byte;
        }
        for (uint32_t slice = 0; slice < slices; ++slice) {
            auto digits = table[slice * 256U * Words];
            for (uint32_t i = 0; i < Words; ++i) {
                digits.SetValue(i, 0);
            }
            for (uint32_t step = 1; step < entries; step <<= 1U) {
                for (uint32_t k = 0; k < step; ++k) {
                    #pragma unroll
                    for (uint32_t i = 0; i < Words; ++i) {
                        digits.SetValue((step + k) * Words + i, digits.GetValue(k * Words + i) ^ basis[i]);
                    }
                }
                const uint32_t feedback = 0U - (basis[Words - 1U] >> Top);
                #pragma unroll
                for (uint32_t i = Words - 1U; i > 0; --i) {
                    basis[i] = ((basis[i] << 1U) | (basis[i - 1U] >> 31U)) ^ (feedback & p[i]);
                }
                basis[0] = ((basis[0] << 1U) & Mask) ^ (feedback & p[0]);
            }
        }
        return small ? Reduction::Nibble : (Width == 1 ? Reduction::Byte : Reduction::Sliced);
    }

    __aicore__ static inline uint64_t FoldSparse(uint64_t value, const SparseTerms& sparse)
    {
        return ((value << sparse.shift[0]) & sparse.mask[0]) ^
            ((value << sparse.shift[1]) & sparse.mask[1]) ^
            ((value << sparse.shift[2]) & sparse.mask[2]) ^
            ((value << sparse.shift[3]) & sparse.mask[3]);
    }

    __aicore__ static inline void ReduceSparse(uint32_t* product, const SparseTerms& sparse)
    {
        uint32_t carry = 0;
        #pragma unroll
        for (uint32_t i = 0; i < Words; ++i) {
            const uint64_t folded = FoldSparse(product[Words + i], sparse);
            product[i] ^= carry ^ static_cast<uint32_t>(folded);
            carry = static_cast<uint32_t>(folded >> 32U);
        }
        product[0] ^= static_cast<uint32_t>(FoldSparse(carry, sparse));
    }

    __aicore__ static inline void ReduceLow16(uint32_t* product, LocalTensor<uint32_t> table)
    {
        // P = x^m + p with deg(p) < 16. Folding the high half once can
        // leave up to 15 overflow bits. Their second fold fits below m.
        uint32_t carry = 0;
        #pragma unroll
        for (uint32_t i = 0; i < Words; ++i) {
            const uint32_t high = product[Words + i];
            const uint32_t top = table.GetValue(high >> 24U);
            const uint32_t mid = table.GetValue((high >> 16U) & 255U);
            product[i] ^= carry ^ table.GetValue(high & 255U) ^
                (table.GetValue((high >> 8U) & 255U) << 8U) ^ (mid << 16U) ^ (top << 24U);
            carry = (top >> 8U) ^ (mid >> 16U);
        }
        product[0] ^= table.GetValue(carry & 255U) ^ (table.GetValue(carry >> 8U) << 8U);
    }

    __aicore__ static inline void ReduceNibblesWide(uint32_t* product, LocalTensor<uint64_t> table)
    {
        constexpr uint32_t Limbs = Width / 8U;
        uint64_t rem[Limbs] = {};
        for (uint32_t limb = Limbs; limb > 0U; --limb) {
            const uint32_t word = Words + 2U * (limb - 1U);
            uint64_t high = product[word] | static_cast<uint64_t>(product[word + 1U]) << 32U;
            for (uint32_t i = 0; i < 16U; ++i) {
                const uint32_t correction = static_cast<uint32_t>((rem[Limbs - 1U] ^ high) >> 60U) * Limbs;
                #pragma unroll
                for (uint32_t j = Limbs - 1U; j > 0U; --j) {
                    rem[j] = ((rem[j] << 4U) | (rem[j - 1U] >> 60U)) ^ table.GetValue(correction + j);
                }
                rem[0] = (rem[0] << 4U) ^ table.GetValue(correction);
                high <<= 4U;
            }
        }
        #pragma unroll
        for (uint32_t limb = 0; limb < Limbs; ++limb) {
            product[2U * limb] ^= static_cast<uint32_t>(rem[limb]);
            product[2U * limb + 1U] ^= static_cast<uint32_t>(rem[limb] >> 32U);
        }
    }

    __aicore__ static inline void ReduceNibbles(uint32_t* product, LocalTensor<uint32_t> table)
    {
        uint32_t rem[Words] = {};
        for (uint32_t digit = 2U * Width; digit > 0; --digit) {
            const uint32_t i = digit - 1U;
            const uint32_t high = (product[Words + i / 8U] >> (4U * (i % 8U))) & 15U;
            const uint32_t correction = ((rem[Words - 1U] >> 28U) ^ high) * Words;
            #pragma unroll
            for (uint32_t j = Words - 1U; j > 0; --j) {
                rem[j] = ((rem[j] << 4U) | (rem[j - 1U] >> 28U)) ^ table.GetValue(correction + j);
            }
            rem[0] = (rem[0] << 4U) ^ table.GetValue(correction);
        }
        #pragma unroll
        for (uint32_t j = 0; j < Words; ++j) {
            product[j] ^= rem[j];
        }
    }

    __aicore__ static inline void ReduceSliced(uint32_t* product, LocalTensor<uint32_t> table)
    {
        uint32_t rem[Words] = {};
        // Shift the remainder by a full limb and fold the outgoing limb
        // together with the next high input limb via four independent lookups.
        #pragma unroll
        for (uint32_t i = Words; i > 0; --i) {
            const uint32_t digit = rem[Words - 1U] ^ product[Words + i - 1U];
            const uint32_t c0 = (digit & 255U) * Words;
            const uint32_t c1 = (256U + ((digit >> 8U) & 255U)) * Words;
            const uint32_t c2 = (512U + ((digit >> 16U) & 255U)) * Words;
            const uint32_t c3 = (768U + (digit >> 24U)) * Words;
            #pragma unroll
            for (uint32_t j = Words; j > 0; --j) {
                const uint32_t k = j - 1U;
                rem[k] = (k == 0 ? 0 : rem[k - 1U]) ^ table.GetValue(c0 + k) ^
                    table.GetValue(c1 + k) ^ table.GetValue(c2 + k) ^ table.GetValue(c3 + k);
            }
        }
        #pragma unroll
        for (uint32_t j = 0; j < Words; ++j) {
            product[j] ^= rem[j];
        }
    }

    __aicore__ static inline void Compute(LocalTensor<uint8_t> first, LocalTensor<uint8_t> second,
                                         LocalTensor<uint8_t> output, LocalTensor<uint32_t> table,
                                         Reduction reduction, const SparseTerms& sparse, uint32_t rows)
    {
        if constexpr (Width == 1) {
            auto wideInput = first.ReinterpretCast<uint16_t>();
            auto wideOutput = output.ReinterpretCast<uint16_t>();
            for (uint32_t row = 0; row < rows; ++row) {
                uint16_t product;
                if constexpr (Mode == kReduce) {
                    product = wideInput.GetValue(row);
                } else {
                    product = MultiplyByte(first.GetValue(row), second.GetValue(row));
                }
                if constexpr (Mode == kMul) {
                    wideOutput.SetValue(row, product);
                } else {
                    if (reduction == Reduction::ByteDivision) {
                        const uint32_t p = table.GetValue(0);
                        uint32_t rem = product;
                        #pragma unroll
                        for (uint32_t i = 8U; i > 0U; --i) {
                            rem ^= (p << (i - 1U)) & (0U - ((rem >> (i + 7U)) & 1U));
                        }
                        output.SetValue(row, static_cast<uint8_t>(rem));
                        continue;
                    }
                    const uint32_t high = product >> 8U;
                    uint32_t folded = 0;
                    if (reduction == Reduction::Nibble) {
                        folded = table.GetValue(high >> 4U);
                        folded = ((folded << 4U) & 255U) ^ table.GetValue((folded >> 4U) ^ (high & 15U));
                    } else if (reduction == Reduction::Byte) {
                        folded = table.GetValue(high);
                    }
                    output.SetValue(row, static_cast<uint8_t>(product ^ folded));
                }
            }
        } else {
            auto left = first.ReinterpretCast<uint32_t>();
            LocalTensor<uint32_t> right;
            if constexpr (Mode != kReduce) {
                right = second.ReinterpretCast<uint32_t>();
            }
            auto destination = output.ReinterpretCast<uint32_t>();
            for (uint32_t row = 0; row < rows; ++row) {
                uint32_t product[2U * Words];
                if constexpr (Mode == kReduce) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 2U * Words; ++i) {
                        product[i] = left.GetValue(row * 2U * Words + i);
                    }
                } else {
                    uint32_t a[Words];
                    uint32_t b[Words];
                    #pragma unroll
                    for (uint32_t i = 0; i < Words; ++i) {
                        a[i] = left.GetValue(row * Words + i);
                        b[i] = right.GetValue(row * Words + i);
                    }
                    Multiply<Words, Width == 16 && Mode == kMul>(a, b, product);
                }
                if constexpr (Mode != kMul) {
                    if (reduction == Reduction::Sparse) {
                        ReduceSparse(product, sparse);
                    } else if (reduction == Reduction::Low16) {
                        ReduceLow16(product, table);
                    } else if (reduction == Reduction::Nibble) {
                        if constexpr (Width >= 8U) {
                            ReduceNibblesWide(product, table.ReinterpretCast<uint64_t>());
                        } else {
                            ReduceNibbles(product, table);
                        }
                    } else if (reduction == Reduction::Sliced) {
                        ReduceSliced(product, table);
                    }
                }
                constexpr uint32_t OutWords = OutWidth / 4U;
                #pragma unroll
                for (uint32_t i = 0; i < OutWords; ++i) {
                    destination.SetValue(row * OutWords + i, product[i]);
                }
            }
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
};
} // namespace NsGf2Poly
#endif
