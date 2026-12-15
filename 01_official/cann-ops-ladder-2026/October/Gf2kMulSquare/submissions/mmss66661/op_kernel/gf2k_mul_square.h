#ifndef GF2K_MUL_SQUARE_H
#define GF2K_MUL_SQUARE_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gf2k_mul_square_tiling_data.h"
#include "gf2k_mul_square_tiling_key.h"
#include "gf2k_mul_square_tail.h"

namespace NsGf2kMulSquare {

using namespace AscendC;

// Space the coefficients four bits apart. The product has at most eight
// contributions to any coefficient, so its integer digits cannot carry.
__aicore__ inline uint8_t MultiplyScalarByte(uint8_t left, uint8_t right)
{
    uint64_t lanes = left | (static_cast<uint64_t>(right) << 32U);
    lanes = (lanes | (lanes << 12U)) & 0x000f000f000f000fULL;
    lanes = (lanes | (lanes << 6U)) & 0x0303030303030303ULL;
    lanes = (lanes | (lanes << 3U)) & 0x1111111111111111ULL;
    const uint64_t product = ((lanes & 0xffffffffULL) * (lanes >> 32U)) &
        0x1111111111111111ULL;
    // Reduce modulo x^8 + x^4 + x^3 + x + 1 while the coefficients
    // are still spaced. Only the reduced low word needs to be compacted.
    const uint32_t high = static_cast<uint32_t>(product >> 32U);
    const uint32_t fold = high ^ (high >> 16U) ^ (high >> 20U);
    uint32_t low = static_cast<uint32_t>(product) ^ fold ^ (fold << 4U) ^ (fold << 12U) ^ (fold << 16U);
    low = (low | (low >> 3U)) & 0x03030303U;
    low = (low | (low >> 6U)) & 0x000f000fU;
    return static_cast<uint8_t>(low | (low >> 12U));
}

template <uint32_t Rows, bool Square>
__aicore__ inline void ProcessScalarBytes(GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    static_assert(Rows > 0U && Rows <= kScalarByteRows);
    constexpr uint32_t alignedBytes = 32U;
    LocalTensor<uint8_t> firstBytes(TPosition::VECCALC, 0U, (Square ? 1U : 2U) * alignedBytes);
    GlobalTensor<uint8_t> first;
    GlobalTensor<uint8_t> destination;
    first.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), Rows);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c), Rows);
    const DataCopyExtParams transfer{1U, Rows, 0U, 0U, 0U};
    const DataCopyPadExtParams<uint8_t> padding{false, 0U, 0U, 0U};
    DataCopyPad(firstBytes, first, transfer, padding);
    if constexpr (!Square) {
        GlobalTensor<uint8_t> second;
        second.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), Rows);
        DataCopyPad(firstBytes[alignedBytes], second, transfer, padding);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
#pragma unroll
    for (uint32_t row = 0; row < Rows; ++row) {
        const uint8_t left = firstBytes.GetValue(row);
        const uint8_t right = Square ? left : firstBytes.GetValue(alignedBytes + row);
        firstBytes.SetValue(row, MultiplyScalarByte(left, right));
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    // This is the final writeback, with no subsequent reuse of the UB slot.
    DataCopyPad(destination, firstBytes, transfer);
}

__aicore__ inline uint64_t SpreadSquareWord(uint32_t value)
{
    uint64_t word = value;
    word = (word | (word << 16U)) & 0x0000ffff0000ffffULL;
    word = (word | (word << 8U)) & 0x00ff00ff00ff00ffULL;
    word = (word | (word << 4U)) & 0x0f0f0f0f0f0f0f0fULL;
    word = (word | (word << 2U)) & 0x3333333333333333ULL;
    return (word | (word << 1U)) & 0x5555555555555555ULL;
}

__aicore__ inline void ProcessScalar128Square(GM_ADDR a, GM_ADDR c, uint32_t rows)
{
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    // Split on 32-byte DMA boundaries so adjacent cores write distinct blocks.
    const uint32_t groups = (rows + 1U) / 2U;
    const uint32_t extra = groups % blocks;
    const uint32_t begin = (block * (groups / blocks) + (block < extra ? block : extra)) * 2U;
    const uint32_t limit = begin + 2U * (groups / blocks + (block < extra ? 1U : 0U));
    const uint32_t count = (limit < rows ? limit : rows) - begin;
    const uint32_t bytes = count * 16U;
    LocalTensor<uint8_t> local(TPosition::VECCALC, 0U, ((bytes + 31U) / 32U) * 32U);
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a) + begin * 16U);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c) + begin * 16U);
    const DataCopyExtParams params{1U, bytes, 0U, 0U, 0U};
    if ((count & 1U) == 0U) {
        DataCopy(local, input, bytes);
    } else {
        DataCopyPad(local, input, params, ZeroDmaPadding(bytes));
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    auto words = local.ReinterpretCast<uint64_t>();
    for (uint32_t row = 0U; row < count; ++row) {
        const uint64_t aLo = words.GetValue(2U * row);
        const uint64_t aHi = words.GetValue(2U * row + 1U);
        const uint64_t p0 = SpreadSquareWord(static_cast<uint32_t>(aLo));
        const uint64_t p1 = SpreadSquareWord(static_cast<uint32_t>(aLo >> 32U));
        const uint64_t p2 = SpreadSquareWord(static_cast<uint32_t>(aHi));
        const uint64_t p3 = SpreadSquareWord(static_cast<uint32_t>(aHi >> 32U));
        // Fold the high half by x^7 + x^2 + x + 1. The spread words occupy
        // even bits, so only the x^7 and x^2 terms can cross a 64-bit boundary.
        const uint64_t carry = (p3 >> 57U) | (p3 >> 62U);
        const uint64_t lo = p0 ^ p2 ^ (p2 << 1U) ^ (p2 << 2U) ^ (p2 << 7U) ^
            carry ^ (carry << 1U) ^ (carry << 2U) ^ (carry << 7U);
        const uint64_t hi = p1 ^ p3 ^ (p3 << 1U) ^ (p3 << 2U) ^ (p3 << 7U) ^
            (p2 >> 62U) ^ (p2 >> 57U);
        words.SetValue(2U * row, lo);
        words.SetValue(2U * row + 1U, hi);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    if ((count & 1U) == 0U) {
        DataCopy(output, local, bytes);
    } else {
        DataCopyPad(output, local, params);
    }
}


struct NoQueuePipe {};

template <uint32_t FieldBits, bool Square, bool Small, bool UseQueuePipe = true, bool BankAwareMultiply = false>
class Gf2kMulSquare {
public:
    __aicore__ static inline void MultiplyScalar128(
        uint64_t low, uint64_t high, uint64_t otherLow, uint64_t otherHigh,
        uint64_t& outputLow, uint64_t& outputHigh)
    {
        ScalarMultiply128(low, high, otherLow, otherHigh, outputLow, outputHigh);
    }

    struct ShortPackedOperands {
        uint64_t lowParts;
        uint64_t highParts;
    };

    __aicore__ static inline ShortPackedOperands PackShortOperands(uint64_t a, uint64_t b)
    {
        constexpr uint64_t lowHalves = 0x0000ffff0000ffffULL;
        return {(a & lowHalves) | ((b & lowHalves) << 16U),
            ((a >> 16U) & lowHalves) | (b & ~lowHalves)};
    }

    __aicore__ static inline void StoreShortLeaves(__ubuf__ uint64_t* terms, ShortPackedOperands packed, uint32_t pad = 0U)
    {
        // Each scalar store supplies two adjacent lanes of the vector leaf multiply.
        const uint64_t lower = packed.lowParts ^ (packed.lowParts >> 32U);
        const uint64_t upper = packed.highParts ^ (packed.highParts << 32U);
        terms[0] = packed.lowParts;
        terms[1] = packed.highParts;
        terms[2] = packed.lowParts ^ packed.highParts;
        terms[3] = static_cast<uint32_t>(lower) | (upper & 0xffffffff00000000ULL);
        terms[4] = static_cast<uint32_t>(lower ^ (upper >> 32U)) | (static_cast<uint64_t>(pad) << 32U);
    }

    __aicore__ static inline void RestoreShortWords(uint64_t even, uint64_t odd,
        uint64_t adjacentTerms, uint64_t paired, uint32_t total, uint64_t& low, uint64_t& high)
    {
        constexpr uint64_t upperWord = 0xffffffff00000000ULL;
        const uint64_t diagonal = even ^ odd;
        const uint64_t adjacent = adjacentTerms ^ diagonal;
        const uint64_t secondAndFourth = paired ^ diagonal ^ ((even >> 32U) | (odd << 32U));
        const uint64_t pairAndAdjacent = paired ^ adjacent;
        const uint64_t third = static_cast<uint32_t>(total ^ pairAndAdjacent ^ (pairAndAdjacent >> 32U));
        // Interpolate the degree-six polynomial before combining its
        // overlapping 32-bit coefficients, spaced every 16 bits.
        low = static_cast<uint32_t>(even) ^ (static_cast<uint64_t>(static_cast<uint32_t>(adjacent)) << 16U) ^
            (secondAndFourth << 32U) ^ (third << 48U);
        high = (third >> 16U) ^ (secondAndFourth >> 32U) ^ ((adjacent >> 32U) << 16U) ^ (odd & upperWord);
    }

    __aicore__ static inline void RestoreShortLeaves(const __ubuf__ uint64_t* terms,
        uint64_t& low, uint64_t& high)
    {
        RestoreShortWords(terms[0], terms[1], terms[2], terms[3], static_cast<uint32_t>(terms[4]), low, high);
    }

    __aicore__ static inline void FillShortLeafMask(LocalTensor<uint32_t> masks, uint32_t index,
        int32_t pattern, uint8_t stripes)
    {
        // Bank selection can move the first mask forward by one vector repeat.
        Duplicate<int32_t, true>(masks[index * 8U].ReinterpretCast<int32_t>(), pattern,
            uint64_t{8}, stripes, 1U, 8U);
    }

    __aicore__ static inline void MultiplyPackedLeafPhase(uint64_t packed, uint64_t masks)
    {
        constexpr uint64_t stride = 256U;
        constexpr uint64_t maskStride = 32U;
        const uint64_t upper = packed + stride;
        const uint64_t a0 = packed + 2U * stride;
        const uint64_t b0 = packed + 3U * stride;
        const uint64_t a1 = packed + 4U * stride;
        const uint64_t b1 = packed + 5U * stride;
        const uint64_t a2 = packed + 6U * stride;
        const uint64_t b2 = packed + 7U * stride;
        const uint64_t p0 = packed + 8U * stride;
        const uint64_t p1 = p0 + 3U * stride;
        const uint64_t p2 = p1 + 3U * stride;

        vshr(reinterpret_cast<__ubuf__ uint32_t*>(upper), reinterpret_cast<__ubuf__ uint32_t*>(packed),
            16U, 1U, 1, 1, 8, 8, false);
        LeafMask(a0, packed, masks + 3U * maskStride, 1U);
        LeafMask(a1, packed, masks + 4U * maskStride, 1U);
        LeafMask(a2, packed, masks + 5U * maskStride, 1U);
        PipeBarrier<PIPE_V>();
        LeafMask(b0, upper, masks, 1U);
        LeafMask(b1, upper, masks + maskStride, 1U);
        LeafMask(b2, upper, masks + 2U * maskStride, 1U);
        PipeBarrier<PIPE_V>();

        // Product groups are contiguous in residue order 0, 2, 1.
        // Each multiply has its own destination until the first sums.
        LeafMul(p0, a0, b0, 1U);
        LeafMul(p0 + stride, a0, b2, 1U);
        LeafMul(p0 + 2U * stride, a0, b1, 1U);
        LeafMul(p1, a2, b1, 1U);
        LeafMul(p1 + stride, a2, b0, 1U);
        LeafMul(p1 + 2U * stride, a1, b0, 1U);
        LeafMul(p2, a1, b2, 1U);
        LeafMul(p2 + stride, a1, b1, 1U);
        LeafMul(p2 + 2U * stride, a2, b2, 1U);
        PipeBarrier<PIPE_V>();

        LeafMask(p0, p0, masks, 1U);
        LeafMask(p0 + stride, p0 + stride, masks + 2U * maskStride, 1U);
        LeafMask(p0 + 2U * stride, p0 + 2U * stride, masks + maskStride, 1U);
        LeafMask(p1, p1, masks, 1U);
        LeafMask(p1 + stride, p1 + stride, masks + 2U * maskStride, 1U);
        LeafMask(p1 + 2U * stride, p1 + 2U * stride, masks + maskStride, 1U);
        PipeBarrier<PIPE_V>();
        LeafAdd(p1, p0, p1, 3U);
        PipeBarrier<PIPE_V>();
        // The unmasked group contributes at most five per base-8 digit.
        // Its other two addends contribute at most one each.
        LeafAdd(p0, p1, p2, 3U);
        PipeBarrier<PIPE_V>();
        LeafMask(p0, p0, masks, 1U);
        LeafMask(p0 + stride, p0 + stride, masks + 2U * maskStride, 1U);
        LeafMask(p0 + 2U * stride, p0 + 2U * stride, masks + maskStride, 1U);
        PipeBarrier<PIPE_V>();
        LeafOr(upper, p0, p0 + stride, 1U);
        PipeBarrier<PIPE_V>();
        LeafOr(packed, upper, p0 + 2U * stride, 1U);
        PipeBarrier<PIPE_V>();
    }

    struct ScalarHalfProduct {
        uint64_t low;
        uint64_t high;
    };

    template <uint32_t Row, bool ScalarHigh>
    __aicore__ static inline ScalarHalfProduct MultiplyThreeRowHalf(
        LocalTensor<uint64_t> a, LocalTensor<uint64_t> b)
    {
        constexpr uint32_t index = 2U * Row;
        uint64_t first = a.GetValue(index + 1U);
        uint64_t second = b.GetValue(index + 1U);
        if constexpr (!ScalarHigh) {
            first ^= a.GetValue(index);
            second ^= b.GetValue(index);
        }
        ScalarHalfProduct result;
        ScalarClmul64(first, second, result.low, result.high);
        return result;
    }

    template <uint32_t Row, bool ScalarHigh>
    __aicore__ static inline void RestoreThreeRowProduct(const __ubuf__ uint64_t* leaves,
        ScalarHalfProduct scalar, LocalTensor<uint64_t> output)
    {
        constexpr uint32_t index = 2U * Row;
        const auto* terms = leaves + 10U * Row;
        ScalarHalfProduct low, vector;
        RestoreShortLeaves(terms, low.low, low.high);
        RestoreShortLeaves(terms + 5U, vector.low, vector.high);
        const ScalarHalfProduct high = ScalarHigh ? scalar : vector;
        const ScalarHalfProduct cross = ScalarHigh ? vector : scalar;
        uint64_t resultLow, resultHigh;
        ReduceScalarProduct128(low.low, low.high, high.low, high.high, cross.low, cross.high,
            resultLow, resultHigh);
        output.SetValue(index, resultLow);
        output.SetValue(index + 1U, resultHigh);
    }

    struct SeventhLeafWords {
        uint64_t even;
        uint64_t odd;
        uint64_t adjacent;
        uint64_t separated;
        uint64_t total;
    };

    __aicore__ static inline SeventhLeafWords PrepareSeventhLeaf(ShortPackedOperands packed)
    {
        const uint64_t lower = packed.lowParts ^ (packed.lowParts >> 32U);
        const uint64_t upper = packed.highParts ^ (packed.highParts << 32U);
        return {packed.lowParts, packed.highParts, packed.lowParts ^ packed.highParts,
            static_cast<uint32_t>(lower) | (upper & 0xffffffff00000000ULL),
            static_cast<uint32_t>(lower ^ (upper >> 32U))};
    }

    __aicore__ static inline uint64_t LoadSpareLeafPair(const __ubuf__ uint64_t* packed, uint32_t offset)
    {
        return (packed[offset] >> 32U) | (packed[offset + 5U] & 0xffffffff00000000ULL);
    }

    __aicore__ static inline ScalarHalfProduct RestoreSeventhLeaf(const __ubuf__ uint64_t* packed)
    {
        ScalarHalfProduct result;
        RestoreShortWords(LoadSpareLeafPair(packed, 4U), LoadSpareLeafPair(packed, 14U),
            LoadSpareLeafPair(packed, 24U), packed[30], static_cast<uint32_t>(packed[31]),
            result.low, result.high);
        return result;
    }

    template <uint32_t Row>
    __aicore__ static inline void PackThreeRowLeaves(__ubuf__ uint64_t* packed,
        LocalTensor<uint64_t> a, LocalTensor<uint64_t> b, uint64_t extra)
    {
        constexpr uint32_t word = Row * 2U;
        const auto low = PackShortOperands(a.GetValue(word), b.GetValue(word));
        const auto high = PackShortOperands(a.GetValue(word + 1U), b.GetValue(word + 1U));
        auto terms = packed + Row * 10U;
        StoreShortLeaves(terms, low, static_cast<uint32_t>(extra));
        StoreShortLeaves(terms + 5U, {low.lowParts ^ high.lowParts, low.highParts ^ high.highParts},
            static_cast<uint32_t>(extra >> 32U));
    }

    template <bool ScalarHigh>
    __aicore__ static inline void MultiplyThreeRows(LocalTensor<uint8_t> input,
        LocalTensor<uint8_t> output, uint32_t inputBytes)
    {
        constexpr uint32_t planes = kShortMultiplyLeafPlaneWords;
        LocalTensor<uint32_t> arena(TPosition::VECCALC, kShortMultiplyIoBytes, kShortMultiplyLeafWords);
        auto leaves = arena;
        auto masks = arena[15U * planes];
        FillShortLeafMask(masks, 0U, 0x49249249, 2U);
        FillShortLeafMask(masks, 1U, static_cast<int32_t>(0x92492492U), 2U);
        FillShortLeafMask(masks, 2U, 0x24924924, 2U);
        FillShortLeafMask(masks, 3U, 0x9249, 2U);
        FillShortLeafMask(masks, 4U, 0x2492, 2U);
        FillShortLeafMask(masks, 5U, 0x4924, 2U);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        const auto a = input.ReinterpretCast<uint64_t>();
        const auto b = input[inputBytes].ReinterpretCast<uint64_t>();
        static_assert(ScalarHigh, "The spare lanes provide the third row's high product");
        auto packed = reinterpret_cast<__ubuf__ uint64_t*>(leaves.GetPhyAddr());
        const auto extra = PrepareSeventhLeaf(PackShortOperands(a.GetValue(5U), b.GetValue(5U)));
        PackThreeRowLeaves<0U>(packed, a, b, extra.even);
        PackThreeRowLeaves<1U>(packed, a, b, extra.odd);
        PackThreeRowLeaves<2U>(packed, a, b, extra.adjacent);
        packed[30] = extra.separated;
        packed[31] = extra.total;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        MultiplyPackedLeafPhase(leaves.GetPhyAddr(), masks.GetPhyAddr());
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);

        // Each row computes one 64-bit polynomial product in scalar while
        // the vector pipeline computes both other products from its UB arena.
        const auto s0 = MultiplyThreeRowHalf<0U, ScalarHigh>(a, b);
        const auto s1 = MultiplyThreeRowHalf<1U, ScalarHigh>(a, b);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const auto s2 = RestoreSeventhLeaf(packed);
        auto result = output.ReinterpretCast<uint64_t>();
        RestoreThreeRowProduct<0U, ScalarHigh>(packed, s0, result);
        RestoreThreeRowProduct<1U, ScalarHigh>(packed, s1, result);
        RestoreThreeRowProduct<2U, ScalarHigh>(packed, s2, result);
    }

    template <uint32_t Row>
    __aicore__ static inline void PackStreamRow(__ubuf__ uint64_t* terms,
        LocalTensor<uint64_t> a, LocalTensor<uint64_t> b)
    {
        const auto low = PackShortOperands(a.GetValue(2U * Row), b.GetValue(2U * Row));
        const auto high = PackShortOperands(a.GetValue(2U * Row + 1U), b.GetValue(2U * Row + 1U));
        StoreShortLeaves(terms, low);
        StoreShortLeaves(terms + 5U, high);
        StoreShortLeaves(terms + 10U, {low.lowParts ^ high.lowParts, low.highParts ^ high.highParts});
    }

    template <uint32_t Row>
    __aicore__ static inline void RestoreStreamRow(const __ubuf__ uint64_t* terms, LocalTensor<uint64_t> result)
    {
        uint64_t p0, p1, p2, p3, mixed0, mixed1;
        RestoreShortLeaves(terms, p0, p1);
        RestoreShortLeaves(terms + 5U, p2, p3);
        RestoreShortLeaves(terms + 10U, mixed0, mixed1);
        uint64_t low, high;
        ReduceScalarProduct128(p0, p1, p2, p3, mixed0, mixed1, low, high);
        result.SetValue(Row * 2U, low);
        result.SetValue(Row * 2U + 1U, high);
    }

    template <bool Stream>
    __aicore__ static inline void MultiplyStagedShortBatch(LocalTensor<uint8_t> input,
        LocalTensor<uint8_t> output, uint32_t inputBytes, uint32_t count)
    {
        constexpr uint32_t lanes = 64U;
        constexpr uint32_t planes = kShortMultiplyLeafPlaneWords;
        LocalTensor<uint32_t> arena(TPosition::VECCALC, kShortMultiplyIoBytes, kShortMultiplyLeafWords);
        // Both leaf planes have the same bank alignment. The second is separated
        // from the first and from the vector pipeline's reusable scratch.
        auto leading = arena;
        auto trailing = arena[planes];
        auto scratch = arena[2U * planes];
        auto work = arena[7U * planes];
        auto masks = arena[15U * planes];
        FillShortLeafMask(masks, 0U, 0x49249249, 2U);
        FillShortLeafMask(masks, 1U, static_cast<int32_t>(0x92492492U), 2U);
        FillShortLeafMask(masks, 2U, 0x24924924, 2U);
        FillShortLeafMask(masks, 3U, 0x9249, 2U);
        FillShortLeafMask(masks, 4U, 0x2492, 2U);
        FillShortLeafMask(masks, 5U, 0x4924, 2U);
        // For a one-row tail, the scalar writes lanes 0 through 15 and the
        // vector pipeline initializes lanes 16 through 63 before reusing them.
        if (count == 3U) {
            Duplicate(trailing[16U].ReinterpretCast<int32_t>(), 0, lanes - 16U);
        }
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        const auto a = input.ReinterpretCast<uint64_t>();
        const auto b = input[inputBytes].ReinterpretCast<uint64_t>();
        auto front = reinterpret_cast<__ubuf__ uint64_t*>(leading.GetPhyAddr());
        auto back = reinterpret_cast<__ubuf__ uint64_t*>(trailing.GetPhyAddr());
        PackStreamRow<0U>(front, a, b);
        PackStreamRow<1U>(front + 15U, a, b);
        front[30] = 0ULL;
        front[31] = 0ULL;
        if constexpr (Stream) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            Clmul16BankRaw(leading.GetPhyAddr(), lanes, scratch.GetPhyAddr(), work.GetPhyAddr(), masks.GetPhyAddr());
            SetFlag<HardEvent::V_S>(EVENT_ID0);
        }
        PackStreamRow<2U>(back, a, b);
        if (count == 4U) {
            PackStreamRow<3U>(back + 15U, a, b);
            back[30] = 0ULL;
            back[31] = 0ULL;
        } else {
            back[15] = 0ULL;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        if constexpr (!Stream) {
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            Clmul16BankRaw(leading.GetPhyAddr(), lanes, scratch.GetPhyAddr(), work.GetPhyAddr(), masks.GetPhyAddr());
        }
        Clmul16BankRaw(trailing.GetPhyAddr(), lanes, scratch.GetPhyAddr(), work.GetPhyAddr(), masks.GetPhyAddr());
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        if constexpr (Stream) {
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }
        auto result = output.ReinterpretCast<uint64_t>();
        RestoreStreamRow<0U>(front, result);
        RestoreStreamRow<1U>(front + 15U, result);
        if constexpr (Stream) {
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }
        RestoreStreamRow<2U>(back, result);
        if (count == 4U) {
            RestoreStreamRow<3U>(back + 15U, result);
        }
    }

    template <uint32_t rows = kWideSingleTileRows, uint32_t blockRows = kWideSingleTileRows>
    __aicore__ inline void ProcessWideSingleTile(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t count = rows)
    {
        static_assert(rows % kDenseSquareVectorRows == 0U && rows <= blockRows);
        constexpr uint32_t wordsPerInput = 4U * rows;
        constexpr uint32_t batchRows = kWideSingleTileBatch * rows;
        tileRows_ = rows;
        capacity_ = rows;
        inputBytes_ = rows * 16U;
        mulBatch_ = kWideSingleTileBatch;
        const uint32_t offset = GetBlockIdx() * blockRows * 16U;
        GlobalTensor<uint8_t> first;
        GlobalTensor<uint8_t> second;
        GlobalTensor<uint8_t> output;
        first.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        second.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        constexpr uint32_t arenaWords =
            (kWideSingleTileIoSlots + kWideSingleTileWorkSlots + kWideSingleTileValueSlots) *
            rows + kWideSingleTileWorkPadWords + kWideSingleTileReductionWords;
        rawBuffer_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, arenaWords * sizeof(uint32_t));
        auto storage = rawBuffer_.ReinterpretCast<uint32_t>();
        auto workspace = storage[kWideSingleTileIoSlots * rows];
        values_ = workspace[kWideSingleTileWorkSlots * rows + kWideSingleTileWorkPadWords];
        constant_ = workspace;
        xorScratch_ = workspace[4U * batchRows];
        temporary0_ = xorScratch_[4U * rows];
        feedback_ = xorScratch_[9U * rows];
        selected_ = xorScratch_[10U * rows];
        const uint32_t bytes = count * 16U;
        const DataCopyExtParams transfer{1U, bytes, 0U, 0U, 0U};
        if (count == rows) {
            DataCopy(rawBuffer_, first[offset], inputBytes_);
            DataCopy(rawBuffer_[inputBytes_], second[offset], inputBytes_);
        } else {
            const auto padding = ZeroDmaPadding(bytes);
            DataCopyPad(rawBuffer_, first[offset], transfer, padding);
            DataCopyPad(rawBuffer_[inputBytes_], second[offset], transfer, padding);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        FillAlignedMask(constant_, 0x49249249U, batchRows);
        FillAlignedMask(constant_[batchRows], 0x92492492U, batchRows);
        FillAlignedMask(constant_[2U * batchRows], 0x24924924U, batchRows);
        FillAlignedMask(constant_[3U * batchRows], 0xffffU, batchRows);
        // All possible overflow polynomials have at most seven coefficients.
        // Build their residues for this launch in the unused end of the arena.
        reduction_ = values_[kWideSingleTileValueSlots * rows];
        auto pairs = reduction_.ReinterpretCast<uint64_t>();
        useMulReductionTable_ = true;
#pragma unroll
        for (uint32_t pair = 0U; pair < kWideSingleTileReductionWords / 2U; ++pair) {
            const uint32_t high = 2U * pair;
            const uint32_t fold = high ^ (high >> 5U) ^ (high >> 6U);
            const uint32_t low = fold ^ (fold << 1U) ^ (fold << 2U) ^ (fold << 7U);
            const uint64_t highWord = static_cast<uint64_t>(low ^ 0x87U) << 32U;
            pairs.SetValue(pair, highWord | low);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);

        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ClearVectorTail<true>(rawBuffer_, bytes, inputBytes_, inputBytes_);
        Multiply128<rows>(storage, storage[2U * wordsPerInput], rows);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (count == rows) {
            DataCopy(output[offset], rawBuffer_[2U * inputBytes_], inputBytes_);
        } else {
            DataCopyPad(output[offset], rawBuffer_[2U * inputBytes_], transfer);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    template <uint32_t Rows>
    __aicore__ inline void InitFixedRows(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        const uint32_t block = GetBlockIdx();
        begin_ = block * 2U;
        const uint32_t limit = begin_ + 2U;
        end_ = limit < Rows ? limit : Rows;
        tileRows_ = 2U;
        inputBytes_ = tileRows_ * (FieldBits / 8U);
        capacity_ = tileRows_;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        rawBuffer_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U,
            inputBytes_ * (Square ? 2U : 3U));
    }

    __aicore__ inline void ProcessCompactSquare(GM_ADDR a, GM_ADDR c, uint32_t rows)
    {
        constexpr uint32_t tile = kCompactSquareRows;
        constexpr uint32_t tileBytes = tile * 16U;
        constexpr uint32_t maskWords = 64U;
        constexpr uint32_t workWords = 11U * tile + 5U * maskWords;
        constexpr uint32_t correctionWords = 64U;
        constexpr uint32_t arenaBytes =
            2U * tileBytes + (workWords + 12U * tile + correctionWords) * sizeof(uint32_t);
        GlobalTensor<uint8_t> inputGlobal;
        GlobalTensor<uint8_t> outputGlobal;
        inputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        outputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        LocalTensor<uint8_t> input(TPosition::VECCALC, 0U, arenaBytes);
        auto output = input[tileBytes];
        DataCopyExtParams parameters{1, rows * 16U, 0, 0, 0};
        DataCopyPad(input, inputGlobal, parameters, ZeroDmaPadding(parameters.blockLen));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        auto work = input[2U * tileBytes].ReinterpretCast<uint32_t>();
        values_ = work[workWords];
        correctionTable_ = values_[12U * tile];
        temporary0_ = work;
        temporary1_ = work[4U * tile];
        selected_ = work[6U * tile];
        xorScratch_ = work[8U * tile];
        feedback_ = work[9U * tile];
        auto masks = work[11U * tile];
        spreadMask0_ = masks;
        spreadMask1_ = masks[maskWords];
        spreadMask2_ = masks[2U * maskWords];
        spreadMask3_ = masks[3U * maskWords];
        oddMask_ = masks[4U * maskWords];
        Duplicate(values_.ReinterpretCast<int32_t>(), int32_t{0}, 4U * tile);
        Duplicate(spreadMask0_.ReinterpretCast<int32_t>(), int32_t{0x00ff00ff}, maskWords);
        Duplicate(spreadMask1_.ReinterpretCast<int32_t>(), int32_t{0x0f0f0f0f}, maskWords);
        Duplicate(spreadMask2_.ReinterpretCast<int32_t>(), int32_t{0x33333333}, maskWords);
        Duplicate(spreadMask3_.ReinterpretCast<int32_t>(), int32_t{0x55555555}, maskWords);
        Duplicate(oddMask_.ReinterpretCast<int32_t>(), static_cast<int32_t>(0xaaaaaaaaU), maskWords);
        // A square has only the three even-degree coefficients that can
        // overflow the last word. Fill the corresponding polynomial residues.
#pragma unroll
        for (uint32_t bits = 0U; bits < 8U; ++bits) {
            const uint32_t index = ((bits & 1U) << 1U) | ((bits & 2U) << 2U) | ((bits & 4U) << 3U);
            const uint32_t overflow = index | (index >> 5U);
            correctionTable_.SetValue(overflow, overflow ^ (overflow << 1U) ^
                (overflow << 2U) ^ (overflow << 7U));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        ClearVectorTail(input, parameters.blockLen, tileBytes);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Square128CompactVector(input.ReinterpretCast<uint32_t>(), output.ReinterpretCast<uint32_t>());
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(outputGlobal, output, parameters);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void ProcessDenseSquarePaired(GM_ADDR a, GM_ADDR c, uint64_t plan)
    {
        const uint32_t rows = static_cast<uint32_t>(plan);
        const uint32_t base = static_cast<uint32_t>(plan >> 32U) & 0xffffU;
        const uint32_t extra = static_cast<uint32_t>(plan >> 48U) & 0xffU;
        const uint32_t block = GetBlockIdx();
        tileRows_ = static_cast<uint32_t>(plan >> 56U) * kDenseSquareVectorRows;
        begin_ = (block * base + (block < extra ? block : extra)) * kDenseSquareVectorRows;
        const uint32_t limit = begin_ + (base + (block < extra ? 1U : 0U)) * kDenseSquareVectorRows;
        end_ = limit < rows ? limit : rows;
        inputBytes_ = 16U * tileRows_;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));

        constexpr uint32_t maskWords = 64U;
        constexpr uint32_t tableWords = 32U;
        const uint32_t ioBytes = 2U * inputBytes_ + kDenseSquareIoGapBytes;
        const uint32_t ioWords = ioBytes / sizeof(uint32_t);
        const uint32_t workWords = 8U * tileRows_ + kStreamingCarryGapWords;
        const uint32_t defaultValueOffset = 6U * maskWords + tileRows_;
        const uint32_t valueOffset = defaultValueOffset < kPlanarSquareConstantsWords
            ? kPlanarSquareConstantsWords : defaultValueOffset;
        const uint32_t valueWords = valueOffset + 8U * tileRows_;
        auto arena = LocalTensor<uint32_t>(TPosition::VECCALC, 0U,
            ioWords + workWords + valueWords + tableWords);
        auto work = arena[ioWords];
        auto masks = work[workWords];
        values_ = masks[valueOffset];
        temporary0_ = work;
        feedback_ = work;
        selected_ = work[4U * tileRows_];
        xorScratch_ = work[5U * tileRows_];
        auto input = arena.ReinterpretCast<uint8_t>();
        CopyDenseSquareInput(input, begin_, tileRows_, EVENT_ID0);
        CopyDenseSquareInput(input[inputBytes_], begin_ + tileRows_, end_ - begin_ - tileRows_, EVENT_ID1);
        InitializePlanarSquareConstants(masks);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);

        // Each result stays in its own dead input region. The first
        // outbound transfer can continue through the second tile's pack.
        auto second = input[inputBytes_];
        const uint32_t secondRow = begin_ + tileRows_;
        const uint32_t count = end_ - secondRow;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ComputePlanarSquareTile<false, true>(input, input, input, input, tileRows_, 0U, 0U, EVENT_ID0, false);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[static_cast<uint64_t>(begin_) * 16U], input, tileRows_ * 16U);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        ComputePlanarSquareTile<false, true>(second, second, second, second, count, 0U, 0U, EVENT_ID1, false);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        auto destination = cGlobal_[static_cast<uint64_t>(secondRow) * 16U];
        if ((count & 1U) == 0U) {
            DataCopy(destination, second, count * 16U);
        } else {
            DataCopyPad(destination, second, DataCopyExtParams{1U, count * 16U, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void ProcessStreamingSquare(
        GM_ADDR a, GM_ADDR c, const Gf2kMulSquareTilingData* tiling)
    {
        constexpr uint32_t rowStride = kDenseSquareStreamingTileRows;
        tileRows_ = rowStride;
        inputBytes_ = 16U * tileRows_;
        AssignRows(tiling, kDenseSquareVectorRows);
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));

        constexpr uint32_t maskWords = 64U;
        constexpr uint32_t tableWords = 32U;
        const uint32_t ioWords = 3U * inputBytes_ / sizeof(uint32_t);
        const uint32_t workWords = 8U * tileRows_ + kStreamingCarryGapWords;
        const uint32_t valueWords = 9U * tileRows_;
        auto arena = LocalTensor<uint32_t>(TPosition::VECCALC, 0U,
            ioWords + workWords + valueWords + 6U * maskWords + tableWords);
        auto work = arena[ioWords];
        auto masks = work[workWords];
        values_ = masks[6U * maskWords + tileRows_];
        temporary0_ = work;
        feedback_ = work;
        selected_ = work[4U * tileRows_];
        xorScratch_ = work[5U * tileRows_];
        auto input = arena.ReinterpretCast<uint8_t>();
        auto output = input[2U * inputBytes_];
        CopyStreamingSquareInput(input, begin_, TileCount(begin_), EVENT_ID0);
        static_assert(kPlanarSquareConstantsWords <= 6U * maskWords + rowStride);
        InitializePlanarSquareConstants(masks);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);

        bool second = false;
        for (uint32_t row = begin_; row < end_; row += rowStride, second = !second) {
            const int32_t inputEvent = second ? EVENT_ID1 : EVENT_ID0;
            const int32_t refillEvent = second ? EVENT_ID0 : EVENT_ID1;
            WaitFlag<HardEvent::MTE2_V>(inputEvent);
            const uint32_t count = TileCount(row);
            const uint32_t next = row + rowStride;
            const uint32_t refillRows = next < end_ ? TileCount(next) : 0U;
            auto source = input[second ? inputBytes_ : 0U];
            auto refillSlot = input[second ? 0U : inputBytes_];
            ComputePlanarSquareTile(source, output, input, refillSlot, count,
                next, refillRows, refillEvent, row != begin_);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(cGlobal_[static_cast<uint64_t>(row) * 16U], output,
                DataCopyExtParams{1U, count * 16U, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    template <uint32_t FixedRows, bool SingleTile = false, bool CompactPlan = false>
    __aicore__ inline void ProcessDenseSquare(
        GM_ADDR a, GM_ADDR c, const Gf2kMulSquareTilingData* tiling, uint64_t plan = 0U)
    {
        if constexpr (CompactPlan) {
            const uint32_t rows = static_cast<uint32_t>(plan);
            const uint32_t baseRows = static_cast<uint16_t>(plan >> 32U);
            const uint32_t extraBlocks = static_cast<uint8_t>(plan >> 48U);
            const uint32_t tileAndAlignment = static_cast<uint8_t>(plan >> 56U);
            const bool vectorAligned = (tileAndAlignment & kDenseSquareCompactVectorAlignment) != 0U;
            const uint32_t alignment = vectorAligned ? kDenseSquareVectorRows : 2U;
            const uint32_t block = GetBlockIdx();
            tileRows_ = (tileAndAlignment & (kDenseSquareCompactVectorAlignment - 1U)) * kDenseSquareVectorRows;
            begin_ = block * baseRows + (block < extraBlocks ? block : extraBlocks) * alignment;
            const uint32_t limit = begin_ + baseRows + (block < extraBlocks ? alignment : 0U);
            end_ = limit < rows ? limit : rows;
        } else {
            tileRows_ = FixedRows != 0U ? FixedRows : tiling->ubFactor;
            if constexpr (SingleTile && FixedRows != 0U) {
                begin_ = GetBlockIdx() * FixedRows;
                end_ = begin_ + FixedRows;
            } else {
                const uint32_t alignment = tiling->rowCount / tiling->blockCount >=
                    kDenseSquareAlignMinRowsPerBlock ? kDenseSquareVectorRows : 2U;
                AssignRows(tiling, alignment);
            }
        }
        inputBytes_ = 16U * tileRows_;
        const uint32_t rowStride = tileRows_;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));

        constexpr uint32_t maskWords = 64U;
        constexpr uint32_t tableWords = 32U;
        // Stagger the DMA regions and vector workspace across UB banks.
        const uint32_t ioStride = inputBytes_ + kDenseSquareIoGapBytes;
        const uint32_t ioBytes = SingleTile ? 2U * ioStride + kDenseSquareIoGapBytes : 3U * ioStride;
        const uint32_t ioWords = ioBytes / sizeof(uint32_t);
        const uint32_t workWords = 8U * tileRows_ + (SingleTile ? kStreamingCarryGapWords : 0U);
        // Fixed tiles have an even repeat count. Put the spread values
        // across the bank boundary from their vector scratch.
        constexpr uint32_t valueGap = SingleTile && FixedRows != 0U
            ? kDenseSquareIoGapBytes / sizeof(uint32_t) : 0U;
        const uint32_t defaultValueOffset = 6U * maskWords + tileRows_;
        const uint32_t valueOffset = SingleTile && defaultValueOffset < kPlanarSquareConstantsWords
            ? kPlanarSquareConstantsWords : defaultValueOffset;
        const uint32_t valueEnd = valueOffset + valueGap + 8U * tileRows_;
        auto arena = LocalTensor<uint32_t>(TPosition::VECCALC, 0U,
            ioWords + workWords + valueEnd + tableWords);
        auto work = arena[ioWords];
        auto masks = work[workWords];
        values_ = masks[valueOffset + valueGap];
        temporary0_ = work;
        feedback_ = work;
        selected_ = work[4U * tileRows_];
        xorScratch_ = work[5U * tileRows_];
        if constexpr (!SingleTile) {
            correctionTable_ = masks[valueEnd];
            spreadMask1_ = masks[maskWords];
            spreadMask2_ = masks[2U * maskWords];
            spreadMask3_ = masks[3U * maskWords];
            oddMask_ = masks[4U * maskWords];
        }
        auto input = arena.ReinterpretCast<uint8_t>();
        auto output = input[SingleTile ? ioStride : 2U * ioStride];
        if constexpr (SingleTile && FixedRows != 0U) {
            CopyDenseSquareInput(input, begin_, FixedRows, EVENT_ID0);
        } else {
            CopyDenseSquareInput(input, begin_, TileCount(begin_), EVENT_ID0);
        }
        if constexpr (SingleTile) {
            InitializePlanarSquareConstants(masks);
        } else {
            FillAlignedMask(spreadMask1_, 0x0f0f0f0fU, maskWords);
            FillAlignedMask(spreadMask2_, 0x33333333U, maskWords);
            FillAlignedMask(spreadMask3_, 0x55555555U, maskWords);
            FillAlignedMask(oddMask_, 0xaaaaaaaaU, maskWords);
            FillAlignedMask(oddMask_[maskWords], 0x7cU, maskWords);
            PipeBarrier<PIPE_V>();
            LoadSquareCorrectionTable();
        }

        if constexpr (SingleTile) {
            const uint32_t count = FixedRows != 0U ? FixedRows : TileCount(begin_);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ComputePlanarSquareTile<true>(input, output, input, input, count, 0U, 0U, EVENT_ID0, false);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            auto destination = cGlobal_[static_cast<uint64_t>(begin_) * 16U];
            if ((count & 1U) == 0U) {
                DataCopy(destination, output, count * 16U);
            } else {
                DataCopyPad(destination, output, DataCopyExtParams{1U, count * 16U, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            return;
        }

        // Alternate two input regions. The previous writeback can continue
        // until the current result is ready to be packed into the output region.
        bool secondInput = false;
        for (uint32_t row = begin_; row < end_; row += rowStride) {
            const uint32_t count = TileCount(row);
            const uint32_t next = row + rowStride;
            const int32_t event = secondInput ? EVENT_ID1 : EVENT_ID0;
            const int32_t nextEvent = secondInput ? EVENT_ID0 : EVENT_ID1;
            auto source = input[secondInput ? ioStride : 0U];
            if (next < end_) {
                if (row != begin_) {
                    WaitFlag<HardEvent::V_MTE2>(nextEvent);
                }
                CopyDenseSquareInput(input[secondInput ? 0U : ioStride],
                    next, TileCount(next), nextEvent);
            }
            WaitFlag<HardEvent::MTE2_V>(event);
            const bool reloadInput = next < end_ && end_ - next > rowStride;
            ComputeDenseSquareTile(source, output, count, event, reloadInput, row != begin_);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            auto destination = cGlobal_[static_cast<uint64_t>(row) * 16U];
            if ((count & 1U) == 0U) {
                DataCopy(destination, output, count * 16U);
            } else {
                DataCopyPad(destination, output, DataCopyExtParams{1U, count * 16U, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            secondInput = !secondInput;
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR c, const Gf2kMulSquareTilingData* tiling)
    {
        tileRows_ = static_cast<uint32_t>(tiling->ubFactor);
        mulBatch_ = BankAwareMultiply ? 3U :
            (tiling->rowCount <= kCompactMultiplyThresholdRows ? 9U : 3U);
        inputBytes_ = tileRows_ * (FieldBits / 8U);
        capacity_ = FieldBits == 8U ? tileRows_ / 4U : tileRows_;
        maskRows_ = UseCompactMultiply() ? 64U :
            (((mulBatch_ * capacity_ / 64U + 7U) * 8U + 63U) / 64U) * 64U;
        AssignRows(tiling, 256U / FieldBits);
        // The dense square layout pays for itself on every GF(2^128) square:
        // the fp16 cast replaces the first byte-spreading stage, so the spread
        // costs two stages instead of four.  The host reserves the matching
        // (smaller) arena whenever the field is 128 bits and the operation is a
        // square, so both sides always agree on the layout.
        useSquareTable_ = FieldBits == 128U && Square;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        if constexpr (Small) {
            if constexpr (FieldBits == 128U && Square) {
                // Small GF(2^128) squares run on the vector pipe: one block
                // copies the rows once and reuses Square128Base on a single
                // 64-row transpose tile.  The work slots are laid out exactly
                // like the non-small square (capacity = tileRows_ = 64), behind
                // the input and output regions of the small path.
                const uint32_t workPad = 12U * tileRows_ % 256U;
                const uint32_t maskPad = tileRows_ < 384U ? 384U - tileRows_ : 0U;
                const uint32_t workWords = 12U * tileRows_ +
                    (workPad > maskPad ? workPad : maskPad);
                // One raw UB arena instead of two queued buffers: the small
                // square runs on a single block and never needs the queue.
                // The work region starts after the input and output regions and
                // the value region follows it; both offsets stay 32 byte
                // aligned, which the vector pipe requires.
                const uint32_t inputWords = 2U * inputBytes_ / sizeof(uint32_t);
                const uint32_t paddedWorkWords = (workWords + 7U) / 8U * 8U;
                rawBuffer_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U,
                    (inputWords + paddedWorkWords + 13U * tileRows_) * sizeof(uint32_t));
                auto arena = rawBuffer_.ReinterpretCast<uint32_t>();
                auto work = arena[inputWords];
                capacity_ = tileRows_;
                values_ = arena[inputWords + paddedWorkWords + tileRows_];
                temporary0_ = work;
                temporary1_ = work[4U * tileRows_];
                selected_ = work[6U * tileRows_];
                xorScratch_ = work[8U * tileRows_];
                feedback_ = work[9U * tileRows_];
                spreadMask0_ = work[11U * tileRows_];
                spreadMask1_ = work[11U * tileRows_ + 64U];
                spreadMask2_ = work[11U * tileRows_ + 128U];
                spreadMask3_ = work[11U * tileRows_ + 192U];
                oddMask_ = work[11U * tileRows_ + 256U];
                Fill(values_, 0U, 4U * tileRows_);
                Fill(spreadMask0_, 0x00ff00ffU, 64U);
                Fill(spreadMask1_, 0x0f0f0f0fU, 64U);
                Fill(spreadMask2_, 0x33333333U, 64U);
                Fill(spreadMask3_, 0x55555555U, 64U);
                Fill(oddMask_, 0xaaaaaaaaU, 64U);
                return;
            }
            rawBuffer_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U,
                inputBytes_ * (Square ? 2U : 3U));
            return;
        }
        if (FieldBits == 128U && !Square && UseCompactMultiply()) {
            if constexpr (BankAwareMultiply) {
                pipe_.InitBuffer(ioBuffer_, (12U * tileRows_ + kLeafInputPadWords) * sizeof(uint32_t));
            } else {
                pipe_.InitBuffer(ioBuffer_, 3U * inputBytes_ + 3U * tileRows_ * sizeof(uint32_t));
            }
        } else {
            pipe_.InitBuffer(inputQueue_, 2, inputBytes_ * (Square ? 1U : 2U));
            pipe_.InitBuffer(outputQueue_, 2, inputBytes_);
        }
        const uint32_t workSlots = FieldBits == 8U ? (Square ? 7U : 4U) :
            (Square ? (useSquareTable_ ? 8U : 12U) : (UseCompactMultiply() ? 9U : 16U) * mulBatch_);
        const uint32_t bankPadding = 12U * capacity_ % 256U;
        const uint32_t maskPadding = capacity_ < 384U ? 384U - capacity_ : 0U;
        const uint32_t workPadding = FieldBits == 128U && Square ?
            (useSquareTable_ ? 384U :
                (bankPadding > maskPadding ? bankPadding : maskPadding)) * sizeof(uint32_t) : 0U;
        pipe_.InitBuffer(workBuffer_, (FieldBits == 128U && !Square && UseCompactMultiply() ?
            5U * mulBatch_ * capacity_ + ClassMaskWords() +
                (BankAwareMultiply ? kLeafWorkPadWords + kXorWorkPadWords : 0U) :
            workSlots * capacity_) * sizeof(uint32_t) + workPadding);
        auto work = workBuffer_.Get<uint32_t>();
        constant_ = work;
        if constexpr (FieldBits == 128U) {
            if constexpr (Square) {
                constant_ = work[8U * capacity_];
            }
            xorScratch_ = work[(Square ? (useSquareTable_ ? 5U : 8U) : 4U * mulBatch_) * capacity_];
            temporary0_ = work[(Square ? 0U : 4U * mulBatch_ + 4U) * capacity_];
            temporary1_ = work[(Square ? 4U : 4U * mulBatch_ + 8U) * capacity_];
            if constexpr (Square) {
                // The masks follow the spread workspace. On the dense path,
                // selected_ is dead before xorScratch_ uses the same slots.
                auto masks = work[(useSquareTable_ ? 8U : 11U) * capacity_];
                spreadMask0_ = masks;
                spreadMask1_ = masks[64U];
                spreadMask2_ = masks[128U];
                spreadMask3_ = masks[192U];
                oddMask_ = masks[256U];
            }
            feedback_ = work[(Square ? (useSquareTable_ ? 0U : 9U) : 4U * mulBatch_ + 9U) * capacity_];
            selected_ = work[(Square ? (useSquareTable_ ? 4U : 6U) : 4U * mulBatch_ + 10U) * capacity_];
            indices_ = work[(Square ? 7U : 4U * mulBatch_ + 14U) * capacity_];
        } else if constexpr (Square) {
            indices_ = work;
            selected_ = work[capacity_];
            constant_ = work[2U * capacity_];
            xorScratch_ = work[3U * capacity_];
            temporary0_ = work[4U * capacity_];
            temporary1_ = work[5U * capacity_];
            byteOnes_ = work[6U * capacity_];
            Fill(indices_, 0x0f0f0f0fU, capacity_);
            Fill(selected_, 0x33333333U, capacity_);
            Fill(constant_, 0x55555555U, capacity_);
            Fill(byteOnes_, 0x01010101U, capacity_);
        } else {
            xorScratch_ = work;
            temporary1_ = work[capacity_];
            // feedback_ only lives between its computation and the fold of the low
            // half, and the loop order below consumes it before temporary1_ is
            // written, so the two can share one slot (multiply: 4 work slots).
            feedback_ = work[capacity_];
            byteOnes_ = work[2U * capacity_];
            byteLowMask_ = work[3U * capacity_];
            Fill(byteOnes_, 0x01010101U, capacity_);
            Fill(byteLowMask_, 0xfefefefeU, capacity_);
        }
        if constexpr (FieldBits == 128U) {
            const uint32_t valueSlots = Square ? (useSquareTable_ ? 9U : 13U) : 27U;
            pipe_.InitBuffer(valueBuffer_, (valueSlots * tileRows_ +
                (BankAwareMultiply ? kUpperGroupPadWords : 0U)) * sizeof(uint32_t));
            values_ = valueBuffer_.Get<uint32_t>()[Square ? tileRows_ : 0U];
            if constexpr (!Square) {
                const uint32_t batchRows = UseCompactMultiply() ?
                    maskRows_ : mulBatch_ * tileRows_;
                if (UseCompactMultiply()) {
                    auto scratch = work[ClassMaskWords()];
                    xorScratch_ = scratch;
                    if constexpr (BankAwareMultiply) {
                        scratch = scratch[kXorWorkPadWords];
                    }
                    temporary0_ = scratch[4U * capacity_];
                    temporary1_ = scratch[8U * capacity_];
                    feedback_ = scratch[9U * capacity_];
                    selected_ = scratch[10U * capacity_];
                    indices_ = scratch[13U * capacity_];
                }
                if constexpr (BankAwareMultiply) {
                    FillStripedMultiplyMasks();
                } else {
                    Fill(constant_, 0x49249249U, batchRows);
                    Fill(constant_[batchRows], 0x92492492U, batchRows);
                    Fill(constant_[2U * batchRows], 0x24924924U, batchRows);
                }
                if (UseCompactMultiply()) {
                    if constexpr (!BankAwareMultiply) {
                        Fill(constant_[3U * batchRows], 0x9249U, batchRows);
                        Fill(constant_[4U * batchRows], 0x2492U, batchRows);
                        Fill(constant_[5U * batchRows], 0x4924U, batchRows);
                    }
                    useMulReductionTable_ = end_ - begin_ > 4U * tileRows_;
                    if (useMulReductionTable_) {
                        pipe_.InitBuffer(reductionBuffer_, (BankAwareMultiply ? 256U : 128U) * sizeof(uint32_t));
                        reduction_ = reductionBuffer_.Get<uint32_t>();
#pragma unroll 8
                        for (uint32_t high = 0U; high < 128U; ++high) {
                            const uint32_t overflow = high ^ (high >> 5U) ^ (high >> 6U);
                            if constexpr (BankAwareMultiply) {
                                reduction_.SetValue(128U + high, overflow);
                            }
                            reduction_.SetValue(high, overflow ^ (overflow << 1U) ^
                                (overflow << 2U) ^ (overflow << 7U));
                        }
                        SetFlag<HardEvent::S_V>(EVENT_ID1);
                        WaitFlag<HardEvent::S_V>(EVENT_ID1);
                    }
                } else {
                    Fill(constant_[3U * batchRows], 0xffffU, batchRows);
                }
            } else {
                if (!useSquareTable_) {
                    Fill(values_, 0U, 4U * tileRows_);
                    Fill(spreadMask0_, 0x00ff00ffU, 64U);
                }
                if (useSquareTable_) {
                    pipe_.InitBuffer(tableBuffer_, 32U * sizeof(uint32_t));
                    correctionTable_ = tableBuffer_.Get<uint32_t>();
                    LoadSquareCorrectionTable();
                }
                Fill(spreadMask1_, 0x0f0f0f0fU, 64U);
                Fill(spreadMask2_, 0x33333333U, 64U);
                Fill(spreadMask3_, 0x55555555U, 64U);
                Fill(oddMask_, 0xaaaaaaaaU, 64U);
                if (useSquareTable_) {
                    Fill(oddMask_[64U], 0x7cU, 64U);
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (begin_ >= end_) {
            return;
        }
        if constexpr (Small) {
            if constexpr (FieldBits == 128U && Square) {
                ProcessSmallSquare();
                return;
            }
            auto input = rawBuffer_;
            auto output = input[inputBytes_ * (Square ? 1U : 2U)];
            const uint32_t count = end_ - begin_;
            DataCopyExtParams parameters{1, count * (FieldBits / 8U), 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
            const uint64_t offset = static_cast<uint64_t>(begin_) * (FieldBits / 8U);
            DataCopyPad(input, aGlobal_[offset], parameters, padding);
            if constexpr (!Square) {
                DataCopyPad(input[inputBytes_], bGlobal_[offset], parameters, padding);
            }
            ComputeSmall(input, output, count);
            DataCopyPad(cGlobal_[offset], output, parameters);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
            return;
        }
        if constexpr (FieldBits == 128U && !Square) {
            if (UseCompactMultiply()) {
                ProcessReuseIo();
                return;
            }
        }
        CopyIn(begin_, TileCount(begin_));
        for (uint32_t row = begin_; row < end_; row += tileRows_) {
            const uint32_t next = row + tileRows_;
            if (next < end_) {
                CopyIn(next, TileCount(next));
            }
            const uint32_t count = TileCount(row);
            Compute(count);
            CopyOut(row, count);
        }
    }

private:
    // These instructions reuse the full vector mask set before arithmetic.
    template <typename T>
    __aicore__ static inline __ubuf__ T* VectorAddress(LocalTensor<uint32_t> tensor)
    {
        return reinterpret_cast<__ubuf__ T*>(tensor.GetPhyAddr());
    }

    static constexpr bool kDirectWideMultiply = FieldBits == 128U && !Square && !Small && (!UseQueuePipe || BankAwareMultiply);
    static constexpr bool kRawDenseSquare = FieldBits == 128U && Square && !Small && !UseQueuePipe;
    static constexpr bool kSetVectorMask = !(FieldBits == 128U && !Square && !Small) && !kRawDenseSquare;

    __aicore__ inline void ComputeDenseSquareTile(LocalTensor<uint8_t> source,
        LocalTensor<uint8_t> output, uint32_t count, int32_t event,
        bool reloadInput, bool pendingOutput)
    {
        const uint32_t rounded = (count + 63U) / 64U * 64U;
        ClearVectorTail<false>(source, 16U * count, 16U * rounded);
        ReduceDenseSquare(source.ReinterpretCast<uint32_t>(), rounded);
        if (reloadInput) {
            SetFlag<HardEvent::V_MTE2>(event);
        }
        if (pendingOutput) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        Pack128(output.ReinterpretCast<uint32_t>(), values_, rounded, rounded);
    }

    template <bool SingleTile = false, bool Paired = false>
    __aicore__ inline void ComputePlanarSquareTile(LocalTensor<uint8_t> source,
        LocalTensor<uint8_t> output, LocalTensor<uint8_t> spreadSlots, LocalTensor<uint8_t> refillSlot,
        uint32_t count, uint32_t refillRow, uint32_t refillRows, int32_t refillEvent, bool pendingOutput)
    {
        const uint32_t rounded = (count + 63U) / 64U * 64U;
        ClearVectorTail<false>(source, 16U * count, 16U * rounded);
        ReduceDenseSquare16<SingleTile, Paired>(source, spreadSlots, refillSlot, rounded,
            refillRow, refillRows, refillEvent, output);
        if (pendingOutput) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        PackDenseSquare16<SingleTile>(output.ReinterpretCast<uint16_t>(), rounded);
    }

    __aicore__ inline void CopyStreamingSquareInput(
        LocalTensor<uint8_t> input, uint32_t row, uint32_t count, int32_t event)
    {
        const DataCopyExtParams parameters{1U, count * 16U, 0U, 0U, 0U};
        DataCopyPad(input, aGlobal_[static_cast<uint64_t>(row) * 16U], parameters,
            ZeroDmaPadding(parameters.blockLen));
        SetFlag<HardEvent::MTE2_V>(event);
    }

    __aicore__ inline void AssignRows(const Gf2kMulSquareTilingData* tiling, uint32_t rowAlignment)
    {
        const uint32_t groups = (tiling->rowCount + rowAlignment - 1U) / rowAlignment;
        const uint32_t block = GetBlockIdx();
        const uint32_t base = groups / tiling->blockCount;
        const uint32_t extra = groups % tiling->blockCount;
        begin_ = (block * base + (block < extra ? block : extra)) * rowAlignment;
        const uint32_t limit = begin_ + (base + (block < extra ? 1U : 0U)) * rowAlignment;
        end_ = limit < tiling->rowCount ? limit : tiling->rowCount;
    }

    __aicore__ inline void LoadSquareCorrectionTable()
    {
        correctionTable_.SetValue(0, 0x00000000U);
        correctionTable_.SetValue(1, 0x0000010eU);
        correctionTable_.SetValue(2, 0x00000000U);
        correctionTable_.SetValue(3, 0x0000010eU);
        correctionTable_.SetValue(4, 0x00000438U);
        correctionTable_.SetValue(5, 0x00000536U);
        correctionTable_.SetValue(6, 0x00000438U);
        correctionTable_.SetValue(7, 0x00000536U);
        correctionTable_.SetValue(8, 0x00000000U);
        correctionTable_.SetValue(9, 0x0000010eU);
        correctionTable_.SetValue(10, 0x00000000U);
        correctionTable_.SetValue(11, 0x0000010eU);
        correctionTable_.SetValue(12, 0x00000438U);
        correctionTable_.SetValue(13, 0x00000536U);
        correctionTable_.SetValue(14, 0x00000438U);
        correctionTable_.SetValue(15, 0x00000536U);
        correctionTable_.SetValue(16, 0x00001067U);
        correctionTable_.SetValue(17, 0x00001169U);
        correctionTable_.SetValue(18, 0x00001067U);
        correctionTable_.SetValue(19, 0x00001169U);
        correctionTable_.SetValue(20, 0x0000145fU);
        correctionTable_.SetValue(21, 0x00001551U);
        correctionTable_.SetValue(22, 0x0000145fU);
        correctionTable_.SetValue(23, 0x00001551U);
        correctionTable_.SetValue(24, 0x00001067U);
        correctionTable_.SetValue(25, 0x00001169U);
        correctionTable_.SetValue(26, 0x00001067U);
        correctionTable_.SetValue(27, 0x00001169U);
        correctionTable_.SetValue(28, 0x0000145fU);
        correctionTable_.SetValue(29, 0x00001551U);
        correctionTable_.SetValue(30, 0x0000145fU);
        correctionTable_.SetValue(31, 0x00001551U);
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
    }

    __aicore__ inline void CopyDenseSquareInput(
        LocalTensor<uint8_t> input, uint32_t row, uint32_t count, int32_t event)
    {
        const DataCopyExtParams parameters{1U, count * 16U, 0U, 0U, 0U};
        auto origin = aGlobal_[static_cast<uint64_t>(row) * 16U];
        if ((count & 1U) == 0U) {
            DataCopy(input, origin, parameters.blockLen);
        } else {
            DataCopyPad(input, origin, parameters, ZeroDmaPadding(parameters.blockLen));
        }
        SetFlag<HardEvent::MTE2_V>(event);
    }

    __aicore__ inline bool UseCompactMultiply() const
    {
        return BankAwareMultiply || mulBatch_ == 3U;
    }

    __aicore__ inline uint32_t ExpandedMaskWords() const
    {
        return BankAwareMultiply ? mulBatch_ * capacity_ : 0U;
    }

    __aicore__ inline uint32_t ClassMaskWords() const
    {
        return 6U * maskRows_ + ExpandedMaskWords();
    }

    __aicore__ inline LocalTensor<uint32_t> ClassMask(uint32_t index)
    {
        return constant_[index * 8U];
    }

    __aicore__ inline void FillStripedMultiplyMasks()
    {
        const auto repeats = static_cast<uint8_t>(ExpandedMaskWords() / 64U + 1U);
        Duplicate<int32_t, true>(ClassMask(0U).template ReinterpretCast<int32_t>(), 0x49249249,
            uint64_t{8}, repeats, 1U, 8U);
        Duplicate<int32_t, true>(ClassMask(1U).template ReinterpretCast<int32_t>(), static_cast<int32_t>(0x92492492U),
            uint64_t{8}, repeats, 1U, 8U);
        Duplicate<int32_t, true>(ClassMask(2U).template ReinterpretCast<int32_t>(), 0x24924924,
            uint64_t{8}, repeats, 1U, 8U);
        Duplicate<int32_t, true>(ClassMask(3U).template ReinterpretCast<int32_t>(), 0x9249,
            uint64_t{8}, repeats, 1U, 8U);
        Duplicate<int32_t, true>(ClassMask(4U).template ReinterpretCast<int32_t>(), 0x2492,
            uint64_t{8}, repeats, 1U, 8U);
        Duplicate<int32_t, true>(ClassMask(5U).template ReinterpretCast<int32_t>(), 0x4924,
            uint64_t{8}, repeats, 1U, 8U);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
    }

    __aicore__ inline LocalTensor<uint32_t> OppositeBank(
        LocalTensor<uint32_t> buffer, LocalTensor<uint32_t> readPeer)
    {
        constexpr auto bankBit = kLeafBankOffsetWords * sizeof(uint32_t);
        const auto shared = ((buffer.GetPhyAddr() ^ readPeer.GetPhyAddr()) & bankBit) == 0U;
        return buffer[shared ? kLeafBankOffsetWords : 0U];
    }

    __aicore__ inline void ProcessReuseIo()
    {
        auto input = ioBuffer_.Get<uint8_t>();
        auto output = input[2U * inputBytes_];
        if constexpr (BankAwareMultiply) {
            xorUnion_ = output.ReinterpretCast<uint32_t>();
        }
        leafScratch_ = input.ReinterpretCast<uint32_t>();
        // Input and output copies use distinct MTE queues. The bank-aware
        // path prefetches after interpolation has released the input arena,
        // while this loop drains the previous writeback before reusing output.
        // The other compact path prefetches after issuing the current store.
        CopyCompactMultiplyInputs(input, begin_, TileCount(begin_));
        for (uint32_t row = begin_; row < end_; row += tileRows_) {
            const uint32_t count = TileCount(row);
            const uint64_t offset = static_cast<uint64_t>(row) * 16U;
            DataCopyExtParams parameters{1, count * 16U, 0, 0, 0};
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (row != begin_) {
                // The output copy of the previous tile is still running; it has
                // to be done before the vector pipe overwrites the output
                // region below.
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            const uint32_t next = row + tileRows_;
            const uint32_t nextCount = next < end_ ? TileCount(next) : 0U;
            const uint32_t savedRows = tileRows_;
            tileRows_ = ((count + 63U) / 64U) * 64U;
            ClearVectorTail<true>(input, parameters.blockLen, tileRows_ * 16U, inputBytes_);
            Multiply128(input.ReinterpretCast<uint32_t>(),
                output.ReinterpretCast<uint32_t>(), count, next, nextCount);
            tileRows_ = savedRows;
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(cGlobal_[offset], output, parameters);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            if constexpr (!BankAwareMultiply) {
                if (nextCount != 0U) {
                    CopyCompactMultiplyInputs(input, next, nextCount);
                }
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // Small GF(2^128) squares use one initialized transpose tile.
    __aicore__ inline void ProcessSmallSquare()
    {
        auto input = rawBuffer_;
        auto output = input[inputBytes_];
        const uint32_t count = end_ - begin_;
        DataCopyExtParams parameters{1, count * 16U, 0, 0, 0};
        const auto padding = ZeroDmaPadding(parameters.blockLen);
        const uint64_t offset = static_cast<uint64_t>(begin_) * 16U;
        DataCopyPad(input, aGlobal_[offset], parameters, padding);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ClearVectorTail(input, parameters.blockLen, inputBytes_);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Square128SmallVector(input.ReinterpretCast<uint32_t>(),
            output.ReinterpretCast<uint32_t>());
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(cGlobal_[offset], output, parameters);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline uint32_t TileCount(uint32_t row) const
    {
        const uint32_t remaining = end_ - row;
        return remaining < tileRows_ ? remaining : tileRows_;
    }

    __aicore__ inline void Fill(
        LocalTensor<uint32_t> destination, uint32_t value, uint32_t count)
    {
        if constexpr (!Small) {
            Duplicate<int32_t, true>(destination.ReinterpretCast<int32_t>(),
                static_cast<int32_t>(value), uint64_t{64},
                static_cast<uint8_t>(count / 64U), 1U, 8U);
        } else {
            Duplicate(destination.ReinterpretCast<int32_t>(), static_cast<int32_t>(value), count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FillAlignedMask(
        LocalTensor<uint32_t> destination, uint32_t value, uint32_t count)
    {
        Duplicate<int32_t, true>(destination.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(value), uint64_t{64},
            static_cast<uint8_t>(count / 64U), 1U, 8U);
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitAnd(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        if constexpr (kDirectWideMultiply) {
            vand(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(left),
                VectorAddress<uint16_t>(right), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        } else if constexpr (!Small) {
            And<uint16_t, kSetVectorMask>(destination.ReinterpretCast<uint16_t>(),
                left.ReinterpretCast<uint16_t>(), right.ReinterpretCast<uint16_t>(),
                uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        } else {
            And(destination.ReinterpretCast<uint16_t>(), left.ReinterpretCast<uint16_t>(),
                right.ReinterpretCast<uint16_t>(), count * 2U);
        }
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void BitAndScalar(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t value, uint32_t count)
    {
        Fill(constant_, value, count);
        BitAnd(destination, source, constant_, count);
    }

    __aicore__ inline void BitAndBroadcast(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        LocalTensor<uint32_t> mask, uint32_t count)
    {
        if constexpr (kDirectWideMultiply) {
            vand(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(source),
                VectorAddress<uint16_t>(mask), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 0U);
        } else {
            And<uint16_t, kSetVectorMask>(destination.ReinterpretCast<uint16_t>(),
                source.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                uint64_t{128}, static_cast<uint8_t>(count / 64U),
                BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BitAndBroadcast(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source, uint32_t count)
    {
        BitAndBroadcast(destination, source, constant_, count);
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitOr(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        if constexpr (kDirectWideMultiply) {
            vor(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(left),
                VectorAddress<uint16_t>(right), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        } else if constexpr (!Small) {
            Or<uint16_t, kSetVectorMask>(destination.ReinterpretCast<uint16_t>(),
                left.ReinterpretCast<uint16_t>(), right.ReinterpretCast<uint16_t>(),
                uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        } else {
            Or(destination.ReinterpretCast<uint16_t>(), left.ReinterpretCast<uint16_t>(),
               right.ReinterpretCast<uint16_t>(), count * 2U);
        }
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Disjoint = false>
    __aicore__ inline void BitXor(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        auto intersection = xorScratch_;
        if constexpr (BankAwareMultiply) {
            intersection = OppositeBank(intersection, destination);
        }
        if constexpr (BankAwareMultiply && !Disjoint) {
            if (count <= 4U * capacity_) {
                // The previous store is drained before Multiply128 runs, and
                // Pack128 starts only after all the XORs consume this scratch.
                intersection = OppositeBank(xorScratch_, xorUnion_);
                BitAnd<false>(intersection, left, right, count);
                BitOr(xorUnion_, left, right, count);
                vsub(VectorAddress<int16_t>(destination), VectorAddress<int16_t>(xorUnion_),
                    VectorAddress<int16_t>(intersection), static_cast<uint8_t>(count / 64U),
                    1U, 1U, 1U, 8U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        BitAnd<!Disjoint>(intersection, left, right, count);
        BitOr(destination, left, right, count);
        if constexpr (kDirectWideMultiply) {
            vsub(VectorAddress<int16_t>(destination), VectorAddress<int16_t>(destination),
                VectorAddress<int16_t>(intersection), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        } else if constexpr (!Small) {
            Sub<int16_t, kSetVectorMask>(destination.ReinterpretCast<int16_t>(),
                destination.ReinterpretCast<int16_t>(), intersection.ReinterpretCast<int16_t>(),
                uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        } else {
            Sub(destination.ReinterpretCast<int32_t>(), destination.ReinterpretCast<int32_t>(),
                intersection.ReinterpretCast<int32_t>(), count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Left(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        if constexpr (kDirectWideMultiply) {
            vshl(VectorAddress<uint32_t>(destination), VectorAddress<uint32_t>(source),
                shift, static_cast<uint8_t>(count / 64U), 1U, 1U, 8U, 8U);
        } else if constexpr (!Small) {
            ShiftLeft<uint32_t, kSetVectorMask>(destination, source, shift, uint64_t{64},
                static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        } else {
            ShiftLeft(destination, source, shift, count);
        }
        PipeBarrier<PIPE_V>();
    }

    template <bool Synchronize = true>
    __aicore__ inline void Right(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        if constexpr (kDirectWideMultiply) {
            vshr(VectorAddress<uint32_t>(destination), VectorAddress<uint32_t>(source),
                shift, static_cast<uint8_t>(count / 64U), 1U, 1U, 8U, 8U, false);
        } else if constexpr (!Small) {
            ShiftRight<uint32_t, kSetVectorMask>(destination, source, shift, uint64_t{64},
                static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        } else {
            ShiftRight(destination, source, shift, count);
        }
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyIn(uint32_t row, uint32_t count)
    {
        auto input = inputQueue_.AllocTensor<uint8_t>();
        DataCopyExtParams parameters{1, count * (FieldBits / 8U), 0, 0, 0};
        const auto padding = ZeroDmaPadding(parameters.blockLen);
        const uint64_t offset = static_cast<uint64_t>(row) * (FieldBits / 8U);
        DataCopyPad(input, aGlobal_[offset], parameters, padding);
        if constexpr (!Square) {
            DataCopyPad(input[inputBytes_], bGlobal_[offset], parameters, padding);
        }
        inputQueue_.EnQue(input);
    }

    __aicore__ inline void CopyOut(uint32_t row, uint32_t count)
    {
        auto output = outputQueue_.DeQue<uint8_t>();
        DataCopyExtParams parameters{1, count * (FieldBits / 8U), 0, 0, 0};
        const uint64_t offset = static_cast<uint64_t>(row) * (FieldBits / 8U);
        DataCopyPad(cGlobal_[offset], output, parameters);
        outputQueue_.FreeTensor(output);
    }

    __aicore__ inline void ByteMask(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t bit, uint32_t count)
    {
        Right(temporary0_, source, bit, count);
        BitAnd(temporary0_, temporary0_, byteOnes_, count);
        IntegerScale(destination, temporary0_, int32_t{255}, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Multiply8(
        LocalTensor<uint32_t> source, LocalTensor<uint32_t> other,
        LocalTensor<uint32_t> output, uint32_t count)
    {
        BitAnd(temporary1_, other, byteOnes_, count);
        IntegerScale(temporary1_, temporary1_, int32_t{255}, count);
        PipeBarrier<PIPE_V>();
        BitAnd(output, temporary1_, source, count);
#pragma unroll 7
        for (uint32_t bit = 1U; bit < 8U; ++bit) {
            // feedback_ shares its slot with temporary1_, so it is computed and
            // folded into source before temporary1_ is overwritten.
            Right(feedback_, source, 7U, count);
            BitAnd(feedback_, feedback_, byteOnes_, count);
            IntegerScale(feedback_, feedback_, int32_t{27}, count);
            PipeBarrier<PIPE_V>();
            Left(source, source, 1U, count);
            BitAnd(source, source, byteLowMask_, count);
            BitXor(source, source, feedback_, count);
            Right(temporary1_, other, bit, count);
            BitAnd(temporary1_, temporary1_, byteOnes_, count);
            IntegerScale(temporary1_, temporary1_, int32_t{255}, count);
            PipeBarrier<PIPE_V>();
            BitAnd(temporary1_, temporary1_, source, count);
            BitXor(output, output, temporary1_, count);
        }
    }

    __aicore__ inline void Square8(
        LocalTensor<uint32_t> source, LocalTensor<uint32_t> output, uint32_t count)
    {
        BitAnd(output, source, indices_, count);
        Left(temporary0_, output, 2U, count);
        BitOr(output, output, temporary0_, count);
        BitAnd(output, output, selected_, count);
        Left(temporary0_, output, 1U, count);
        BitOr(output, output, temporary0_, count);
        BitAnd(output, output, constant_, count);
#pragma unroll 4
        for (uint32_t bit = 4U; bit < 8U; ++bit) {
            Right(temporary1_, source, bit, count);
            BitAnd(temporary1_, temporary1_, byteOnes_, count);
            const int32_t basis = bit == 4U ? 0x1b :
                (bit == 5U ? 0x6c : (bit == 6U ? 0xab : 0x9a));
            IntegerScale(temporary1_, temporary1_, basis, count);
            PipeBarrier<PIPE_V>();
            BitXor(output, output, temporary1_, count);
        }
    }

    __aicore__ inline LocalTensor<uint32_t> Term(uint32_t index)
    {
        if constexpr (BankAwareMultiply) {
            const uint32_t gap = index >= 18U ? kUpperGroupPadWords : 0U;
            return values_[index * tileRows_ + gap];
        }
        return values_[index * tileRows_];
    }

    template <bool Synchronize = true>
    __aicore__ inline void IntegerMultiply(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        if constexpr (kDirectWideMultiply) {
            vmul(VectorAddress<int32_t>(destination), VectorAddress<int32_t>(left),
                VectorAddress<int32_t>(right), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            Mul<int32_t, kSetVectorMask>(destination.ReinterpretCast<int32_t>(),
                left.ReinterpretCast<int32_t>(), right.ReinterpretCast<int32_t>(),
                uint64_t{64}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        }
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void IntegerScale(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        int32_t value, uint32_t count)
    {
        Muls<int32_t, kSetVectorMask>(destination.ReinterpretCast<int32_t>(),
            source.ReinterpretCast<int32_t>(), value, uint64_t{64},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    template <bool Synchronize = true>
    __aicore__ inline void IntegerAdd(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        if constexpr (kDirectWideMultiply) {
            vadd(VectorAddress<int32_t>(destination), VectorAddress<int32_t>(left),
                VectorAddress<int32_t>(right), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            Add<int32_t, kSetVectorMask>(destination.ReinterpretCast<int32_t>(),
                left.ReinterpretCast<int32_t>(), right.ReinterpretCast<int32_t>(),
                uint64_t{64}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        }
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitAndClass(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t maskIndex, uint32_t count)
    {
        if (UseCompactMultiply()) {
            LocalTensor<uint32_t> mask = BankAwareMultiply ? ClassMask(maskIndex) : constant_[maskIndex * maskRows_];
            uint8_t maskBlockStride = 1U;
            uint8_t maskRepeatStride = 0U;
            if constexpr (BankAwareMultiply) {
                mask = OppositeBank(mask, source);
                maskBlockStride = 0U;
                maskRepeatStride = 8U;
            }
            And<uint16_t, false>(destination.ReinterpretCast<uint16_t>(),
                source.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                uint64_t{128}, static_cast<uint8_t>(count / 64U),
                BinaryRepeatParams{1U, 1U, maskBlockStride, 8U, 8U, maskRepeatStride});
            if constexpr (Synchronize) {
                PipeBarrier<PIPE_V>();
            }
        } else {
            BitAnd<Synchronize>(
                destination, source,
                constant_[maskIndex * mulBatch_ * capacity_], count);
        }
    }

    static constexpr uint64_t kLeafBankBytes = kLeafBankOffsetWords * sizeof(uint32_t);

    __aicore__ static inline uint64_t OtherLeafBank(uint64_t address, uint64_t peer)
    {
        return address + (((address ^ peer) & kLeafBankBytes) ^ kLeafBankBytes);
    }

    __aicore__ static inline void LeafMask(uint64_t dst, uint64_t src, uint64_t mask, uint8_t repeats)
    {
        vand(reinterpret_cast<__ubuf__ uint16_t*>(dst), reinterpret_cast<__ubuf__ uint16_t*>(src),
            reinterpret_cast<__ubuf__ uint16_t*>(OtherLeafBank(mask, src)), repeats, 1, 1, 0, 8, 8, 8);
    }

    __aicore__ static inline void LeafMul(uint64_t dst, uint64_t a, uint64_t b, uint8_t repeats)
    {
        vmul(reinterpret_cast<__ubuf__ int32_t*>(dst), reinterpret_cast<__ubuf__ int32_t*>(a),
            reinterpret_cast<__ubuf__ int32_t*>(b), repeats, 1, 1, 1, 8, 8, 8);
    }

    __aicore__ static inline void LeafAdd(uint64_t dst, uint64_t a, uint64_t b, uint8_t repeats)
    {
        vadd(reinterpret_cast<__ubuf__ int32_t*>(dst), reinterpret_cast<__ubuf__ int32_t*>(a),
            reinterpret_cast<__ubuf__ int32_t*>(b), repeats, 1, 1, 1, 8, 8, 8);
    }

    __aicore__ static inline void LeafOr(uint64_t dst, uint64_t a, uint64_t b, uint8_t repeats)
    {
        vor(reinterpret_cast<__ubuf__ uint16_t*>(dst), reinterpret_cast<__ubuf__ uint16_t*>(a),
            reinterpret_cast<__ubuf__ uint16_t*>(b), repeats, 1, 1, 1, 8, 8, 8);
    }

    // The multiply path already sets a full vector mask. Work in UB byte
    // addresses here so each leaf batch can issue vector instructions directly.
    template <bool Fast = false>
    __aicore__ static inline void Clmul16BankRaw(uint64_t destination, uint32_t count, uint64_t scratch,
        uint64_t work, uint64_t masks)
    {
        constexpr uint32_t phase = 2U * kLeafBankBytes;
        constexpr uint32_t maskStep = 8U * sizeof(uint32_t);
        const uint32_t bytes = count * sizeof(uint32_t);
        const uint32_t stride = (bytes + phase - 1U) / phase * phase;
        const auto repeats = static_cast<uint8_t>(count / 64U);
        const auto wideRepeats = static_cast<uint8_t>(3U * repeats);
        const uint32_t productStart = stride == bytes ? kLeafBankBytes : 0U;

        // Each A plane starts in the same bank half as the packed input.
        // The B planes start in the other half, including for an even repeat count.
        const auto first0 = scratch + ((scratch ^ destination) & kLeafBankBytes);
        const auto product0 = first0 + productStart;
        const auto product2 = product0 + bytes;
        const auto product1 = product2 + bytes;
        const auto first1 = (productStart + 3U * bytes + phase - 1U) / phase * phase + first0;
        const auto first2 = destination;
        const auto second0 = product2;
        const auto second1 = OtherLeafBank(work, first0);
        const auto second2 = second1 + stride;
        const auto partial0 = OtherLeafBank(second2 + bytes, product0);
        const auto partial2 = partial0 + bytes;
        const auto partial1 = partial2 + bytes;

        vshr(reinterpret_cast<__ubuf__ uint32_t*>(partial2),
            reinterpret_cast<__ubuf__ uint32_t*>(destination), 16U, repeats, 1, 1, 8, 8, false);
        LeafMask(first0, destination, masks + 3U * maskStep, repeats);
        LeafMask(first1, destination, masks + 4U * maskStep, repeats);
        PipeBarrier<PIPE_V>();
        LeafMask(first2, destination, masks + 5U * maskStep, repeats);
        LeafMask(second0, partial2, masks, repeats);
        LeafMask(second1, partial2, masks + maskStep, repeats);
        LeafMask(second2, partial2, masks + 2U * maskStep, repeats);
        PipeBarrier<PIPE_V>();

        LeafMul(partial0, first0, second0, repeats);
        LeafMul(partial1, first0, second1, repeats);
        LeafMul(partial2, first0, second2, repeats);
        if constexpr (!Fast) {
            PipeBarrier<PIPE_V>();
        }
        LeafMask(partial0, partial0, masks, repeats);
        LeafMask(partial1, partial1, masks + maskStep, repeats);
        LeafMask(partial2, partial2, masks + 2U * maskStep, repeats);
        LeafMul(product0, first2, second1, repeats);
        LeafMul(product1, first1, second0, repeats);
        LeafMul(product2, first2, second0, repeats);
        if constexpr (!Fast) {
            PipeBarrier<PIPE_V>();
        }
        LeafMask(product0, product0, masks, repeats);
        LeafMask(product1, product1, masks + maskStep, repeats);
        LeafMask(product2, product2, masks + 2U * maskStep, repeats);
        PipeBarrier<PIPE_V>();
        // The three residue planes are contiguous in order 0, 2, 1.
        // Keep the first two groups' sum in the product slots while the last
        // three integer multiplies reuse the former partial slots.
        LeafAdd(product0, partial0, product0, wideRepeats);
        PipeBarrier<PIPE_V>();
        LeafMul(partial0, first1, second2, repeats);
        LeafMul(partial2, first1, second1, repeats);
        LeafMul(partial1, first2, second2, repeats);
        PipeBarrier<PIPE_V>();
        LeafAdd(partial0, partial0, product0, wideRepeats);
        if constexpr (!Fast) {
            PipeBarrier<PIPE_V>();
        }
        LeafMask(partial0, partial0, masks, repeats);
        LeafMask(partial1, partial1, masks + maskStep, repeats);
        LeafMask(product0, partial2, masks + 2U * maskStep, repeats);
        PipeBarrier<PIPE_V>();
        LeafOr(product0, partial0, product0, repeats);
        if constexpr (!Fast) {
            PipeBarrier<PIPE_V>();
        }
        LeafOr(destination, product0, partial1, repeats);
        if constexpr (!Fast) {
            PipeBarrier<PIPE_V>();
        }
    }


    __aicore__ inline void Clmul16Reuse(
        LocalTensor<uint32_t> destination, uint32_t count)
    {
        auto work = workBuffer_.Get<uint32_t>()[ClassMaskWords()];
        auto first0 = leafScratch_[0U * count];
        auto second0 = leafScratch_[1U * count];
        auto product1 = leafScratch_[2U * count];
        auto first1 = leafScratch_[3U * count];
        auto first2 = leafScratch_[4U * count];
        auto second1 = work[0U * count];
        auto second2 = work[1U * count];
        auto partial0 = work[2U * count];
        auto partial2 = work[3U * count];
        auto partial1 = work[4U * count];

        auto product0 = first0;
        if constexpr (BankAwareMultiply) {
            constexpr uint32_t bankWords = kLeafBankOffsetWords;
            constexpr uint32_t phasePeriod = 2U * bankWords;
            constexpr auto bankBit = bankWords * sizeof(uint32_t);
            const uint32_t stride = (count + phasePeriod - 1U) / phasePeriod * phasePeriod;
            const uint32_t productStart = stride == count ? bankWords : 0U;
            const uint32_t leftBase = ((leafScratch_.GetPhyAddr() ^ destination.GetPhyAddr()) & bankBit) == 0U
                ? 0U : bankWords;
            first0 = leafScratch_[leftBase];
            product0 = first0[productStart];
            second0 = product0[count];
            product1 = product0[2U * count];

            // Preserve the product slots for the batched adds. Each A
            // plane starts in the first bank half and each B plane in
            // the opposite half, regardless of the final repeat count.
            const uint32_t afterProducts = productStart + 3U * count;
            first1 = first0[(afterProducts + phasePeriod - 1U) / phasePeriod * phasePeriod];
            first2 = destination;
            second1 = OppositeBank(work, first0);
            second2 = second1[stride];

            // The third group of multiply results is added to these
            // partials. Separate the two sources of those adds as well.
            partial0 = OppositeBank(second2[count], product0);
            partial2 = partial0[count];
            partial1 = partial2[count];
        }

        auto right = partial2;
        Right<false>(right, destination, 16U, count);
        BitAndClass<false>(first0, destination, 3U, count);
        BitAndClass<false>(first1, destination, 4U, count);
        if constexpr (BankAwareMultiply) {
            // The packed operand has no remaining readers after these
            // two masks and the right shift. Reuse it for the last class.
            PipeBarrier<PIPE_V>();
        }
        BitAndClass<false>(first2, destination, 5U, count);
        PipeBarrier<PIPE_V>();
        BitAndClass<false>(second0, right, 0U, count);
        BitAndClass<false>(second1, right, 1U, count);
        BitAndClass<false>(second2, right, 2U, count);
        PipeBarrier<PIPE_V>();

        IntegerMultiply<false>(partial0, first0, second0, count);
        IntegerMultiply<false>(partial1, first0, second1, count);
        IntegerMultiply<false>(partial2, first0, second2, count);
        PipeBarrier<PIPE_V>();
        BitAndClass<false>(partial0, partial0, 0U, count);
        BitAndClass<false>(partial1, partial1, 1U, count);
        BitAndClass<false>(partial2, partial2, 2U, count);
        auto product2 = second0;
        IntegerMultiply<false>(product0, first2, second1, count);
        IntegerMultiply<false>(product1, first1, second0, count);
        IntegerMultiply<false>(product2, first2, second0, count);
        PipeBarrier<PIPE_V>();
        BitAndClass<false>(product0, product0, 0U, count);
        BitAndClass<false>(product1, product1, 1U, count);
        BitAndClass<false>(product2, product2, 2U, count);
        PipeBarrier<PIPE_V>();
        // Both buffers use the same contiguous class order: 0, 2, 1.
        IntegerAdd(partial0, partial0, product0, 3U * count);
        IntegerMultiply<false>(product0, first1, second2, count);
        IntegerMultiply<false>(product2, first1, second1, count);
        IntegerMultiply(product1, first2, second2, count);
        IntegerAdd(partial0, partial0, product0, 3U * count);
        BitAndClass<false>(partial0, partial0, 0U, count);
        BitAndClass<false>(partial1, partial1, 1U, count);
        BitAndClass<false>(partial2, partial2, 2U, count);
        PipeBarrier<PIPE_V>();
        if constexpr (BankAwareMultiply) {
            // Odd repeat counts alternate the bank half of adjacent planes.
            // Read the middle plane with either outer plane in the first OR.
            BitOr<false>(destination, partial0, partial2, count);
            BitOr<false>(destination, destination, partial1, count);
        } else {
            BitOr<false>(destination, partial0, partial1, count);
            BitOr<false>(destination, destination, partial2, count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline LocalTensor<uint32_t> MultiplyWorkspace()
    {
        if constexpr (UseQueuePipe) {
            return workBuffer_.Get<uint32_t>();
        } else {
            return rawBuffer_.ReinterpretCast<uint32_t>()[kWideSingleTileIoSlots * capacity_];
        }
    }

    struct WideLeafLayout {
        uint32_t stride;
        uint32_t left;
        uint32_t right;
        uint32_t partials;
        uint32_t products;
    };

    __aicore__ static inline WideLeafLayout WideLeafLayoutFor(uint32_t count)
    {
        if constexpr (UseQueuePipe) {
            return {count, 4U * count, 7U * count, 10U * count, 13U * count};
        } else {
            constexpr uint32_t halfBank = kLeafBankOffsetWords;
            constexpr uint32_t period = 2U * halfBank;
            const uint32_t stride = (count + period - 1U) / period * period;
            const uint32_t left = 4U * count;
            // All operand planes keep the same phase within each group.
            const uint32_t right = left + 3U * stride + halfBank;
            const uint32_t partials = right + 3U * stride;
            const uint32_t products = partials + 3U * count + (stride == count ? halfBank : 0U);
            return {stride, left, right, partials, products};
        }
    }

    __aicore__ inline void Clmul16Wide(
        LocalTensor<uint32_t> left, LocalTensor<uint32_t> right,
        LocalTensor<uint32_t> destination, uint32_t count)
    {
        auto work = workBuffer_.Get<uint32_t>()[4U * mulBatch_ * (capacity_ - tileRows_)];
        auto first0 = work[4U * count];
        auto first1 = work[5U * count];
        auto first2 = work[6U * count];
        auto second0 = work[7U * count];
        auto second1 = work[8U * count];
        auto second2 = work[9U * count];
        auto partial0 = work[10U * count];
        auto partial1 = work[11U * count];
        auto partial2 = work[12U * count];
        auto product0 = work[13U * count];
        auto product1 = work[14U * count];
        auto product2 = work[15U * count];
        BitAnd<false>(first0, left, constant_, count);
        BitAnd<false>(first1, left, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(first2, left, constant_[2U * mulBatch_ * capacity_], count);
        BitAnd<false>(second0, right, constant_, count);
        BitAnd<false>(second1, right, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(second2, right, constant_[2U * mulBatch_ * capacity_], count);
        PipeBarrier<PIPE_V>();
        IntegerMultiply(product0, first0, second0, count);
        IntegerMultiply(product1, first0, second1, count);
        IntegerMultiply(product2, first0, second2, count);
        BitAnd<false>(partial0, product0, constant_, count);
        BitAnd<false>(partial1, product1, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(partial2, product2, constant_[2U * mulBatch_ * capacity_], count);
        IntegerMultiply(product0, first2, second1, count);
        IntegerMultiply(product1, first1, second0, count);
        IntegerMultiply(product2, first2, second0, count);
        BitAnd<false>(product0, product0, constant_, count);
        BitAnd<false>(product1, product1, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(product2, product2, constant_[2U * mulBatch_ * capacity_], count);
        IntegerAdd(partial0, partial0, product0, count);
        IntegerAdd(partial1, partial1, product1, count);
        IntegerAdd(partial2, partial2, product2, count);
        IntegerMultiply(product0, first1, second2, count);
        IntegerMultiply(product1, first2, second2, count);
        IntegerMultiply(product2, first1, second1, count);
        IntegerAdd(partial0, partial0, product0, count);
        IntegerAdd(partial1, partial1, product1, count);
        IntegerAdd(partial2, partial2, product2, count);
        BitAnd<false>(partial0, partial0, constant_, count);
        BitAnd<false>(partial1, partial1, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(partial2, partial2, constant_[2U * mulBatch_ * capacity_], count);
        PipeBarrier<PIPE_V>();
        BitOr(destination, partial0, partial1, count);
        BitOr(destination, destination, partial2, count);
    }

    __aicore__ inline void Clmul16Aligned(
        LocalTensor<uint32_t> left, LocalTensor<uint32_t> right,
        LocalTensor<uint32_t> destination, uint32_t count)
    {
        auto work = MultiplyWorkspace()[4U * mulBatch_ * (capacity_ - tileRows_)];
        const auto layout = WideLeafLayoutFor(count);
        auto first0 = work[layout.left];
        auto first1 = work[layout.left + layout.stride];
        auto first2 = work[layout.left + 2U * layout.stride];
        auto second0 = work[layout.right];
        auto second1 = work[layout.right + layout.stride];
        auto second2 = work[layout.right + 2U * layout.stride];
        auto partial0 = work[layout.partials];
        auto partial1 = work[layout.partials + count];
        auto partial2 = work[layout.partials + 2U * count];
        auto product0 = work[layout.products];
        auto product1 = work[layout.products + count];
        auto product2 = work[layout.products + 2U * count];
        BitAnd<false>(first0, left, constant_, count);
        BitAnd<false>(first1, left, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(first2, left, constant_[2U * mulBatch_ * capacity_], count);
        BitAnd<false>(second0, right, constant_, count);
        BitAnd<false>(second1, right, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(second2, right, constant_[2U * mulBatch_ * capacity_], count);
        PipeBarrier<PIPE_V>();
        IntegerMultiply<false>(product0, first0, second0, count);
        IntegerMultiply<false>(product1, first0, second1, count);
        IntegerMultiply<false>(product2, first0, second2, count);
        PipeBarrier<PIPE_V>();
        BitAnd<false>(partial0, product0, constant_, count);
        BitAnd<false>(partial1, product1, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(partial2, product2, constant_[2U * mulBatch_ * capacity_], count);
        PipeBarrier<PIPE_V>();
        IntegerMultiply<false>(product0, first2, second1, count);
        IntegerMultiply<false>(product1, first1, second0, count);
        IntegerMultiply<false>(product2, first2, second0, count);
        PipeBarrier<PIPE_V>();
        BitAnd<false>(product0, product0, constant_, count);
        BitAnd<false>(product1, product1, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(product2, product2, constant_[2U * mulBatch_ * capacity_], count);
        PipeBarrier<PIPE_V>();
        IntegerAdd(partial0, partial0, product0, 3U * count);
        IntegerMultiply<false>(product0, first1, second2, count);
        IntegerMultiply<false>(product1, first2, second2, count);
        IntegerMultiply<false>(product2, first1, second1, count);
        PipeBarrier<PIPE_V>();
        IntegerAdd(partial0, partial0, product0, 3U * count);
        BitAnd<false>(partial0, partial0, constant_, count);
        BitAnd<false>(partial1, partial1, constant_[mulBatch_ * capacity_], count);
        BitAnd<false>(partial2, partial2, constant_[2U * mulBatch_ * capacity_], count);
        PipeBarrier<PIPE_V>();
        BitOr(destination, partial0, partial1, count);
        BitOr(destination, destination, partial2, count);
    }

    // The batched interpolation uses a fixed bank gap between consecutive intersections.
    static constexpr uint32_t kBulkXorMinRows = 256U;

    struct BulkXor {
        LocalTensor<uint32_t> destination;
        LocalTensor<uint32_t> left;
        LocalTensor<uint32_t> right;
    };

    template <bool Disjoint, uint32_t N>
    __aicore__ inline void CombineBulkXors(const BulkXor (&tasks)[N], uint32_t count,
        LocalTensor<uint32_t> unionScratch = {})
    {
        // Keep each intersection opposite its union. An in-place result uses separate union scratch
        // so all reads of the original operands finish before any result is written.
        const uint32_t stride = count + kLeafBankOffsetWords;
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) {
            auto either = Disjoint ? tasks[i].destination : unionScratch[i * count];
            auto common = OppositeBank(xorScratch_[i * stride], either);
            BitAnd<false>(common, tasks[i].left, tasks[i].right, count);
            BitOr<false>(either, tasks[i].left, tasks[i].right, count);
        }
        PipeBarrier<PIPE_V>();
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) {
            auto either = Disjoint ? tasks[i].destination : unionScratch[i * count];
            auto common = OppositeBank(xorScratch_[i * stride], either);
            vsub(VectorAddress<int16_t>(tasks[i].destination), VectorAddress<int16_t>(either),
                VectorAddress<int16_t>(common), count / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PrepareBulkLeafRoots(uint32_t count)
    {
        const BulkXor roots[] = {
            {Term(9U), Term(0U), Term(18U)}, {Term(12U), Term(3U), Term(21U)},
            {Term(6U), Term(0U), Term(3U)}, {Term(24U), Term(18U), Term(21U)},
        };
        CombineBulkXors<true>(roots, 2U * count);
        Transform(15U, 6U, 24U, 2U, count);
    }

    __aicore__ inline void PrepareBulkLeafTerms(uint32_t count)
    {
        PrepareBulkLeafRoots(count);
        const BulkXor pairs[] = {
            {Term(2U), Term(0U), Term(1U)}, {Term(5U), Term(3U), Term(4U)},
            {Term(8U), Term(6U), Term(7U)}, {Term(11U), Term(9U), Term(10U)},
            {Term(14U), Term(12U), Term(13U)}, {Term(17U), Term(15U), Term(16U)},
            {Term(20U), Term(18U), Term(19U)}, {Term(23U), Term(21U), Term(22U)},
            {Term(26U), Term(24U), Term(25U)},
        };
        CombineBulkXors<true>(pairs, count);
    }

    __aicore__ inline void Transform(
        uint32_t destination, uint32_t first, uint32_t second,
        uint32_t length, uint32_t count)
    {
        BitXor<true>(Term(destination), Term(first), Term(second), length * count);
    }

    template <uint32_t Rows>
    __aicore__ inline void BuildAlignedLeafSums()
    {
        constexpr uint32_t vectorRows = kDenseSquareVectorRows;
        constexpr uint8_t terms = kWideSingleTileBatch;
        constexpr uint8_t scratchStride = Rows * sizeof(uint32_t) / 32U;
        constexpr uint8_t planeStride = 3U * scratchStride;
        const LocalTensor<uint32_t> even = Term(0U);
        const LocalTensor<uint32_t> odd = Term(1U);
        const LocalTensor<uint32_t> mixed = Term(2U);
        // Every third plane is a pair sum. A strided repeat handles all
        // independent pairs for one vector-width slice.
#pragma unroll
        for (uint32_t row = 0U; row < Rows; row += vectorRows) {
            And<uint16_t, false>(xorScratch_[row].ReinterpretCast<uint16_t>(),
                even[row].ReinterpretCast<uint16_t>(), odd[row].ReinterpretCast<uint16_t>(),
                uint64_t{128}, terms, BinaryRepeatParams{1, 1, 1, scratchStride, planeStride, planeStride});
            Or<uint16_t, false>(mixed[row].ReinterpretCast<uint16_t>(),
                even[row].ReinterpretCast<uint16_t>(), odd[row].ReinterpretCast<uint16_t>(),
                uint64_t{128}, terms, BinaryRepeatParams{1, 1, 1, planeStride, planeStride, planeStride});
        }
        PipeBarrier<PIPE_V>();
#pragma unroll
        for (uint32_t row = 0U; row < Rows; row += vectorRows) {
            auto plane = mixed[row].ReinterpretCast<int16_t>();
            Sub<int16_t, false>(plane, plane, xorScratch_[row].ReinterpretCast<int16_t>(),
                uint64_t{128}, terms, BinaryRepeatParams{1, 1, 1, planeStride, planeStride, scratchStride});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Accumulate(uint32_t source, bool first, uint32_t count)
    {
        auto accumulator = indices_[count];
        if (first) {
            BitOr(accumulator, Term(source), Term(source), count);
        } else {
            BitXor(accumulator, accumulator, Term(source), count);
        }
    }

    __aicore__ inline void Fold(
        uint32_t destination, uint32_t shift, bool right, bool first, uint32_t count)
    {
        auto source = indices_[count];
        if (shift != 0U) {
            if (right) {
                Right(temporary0_, source, shift, count);
            } else {
                Left(temporary0_, source, shift, count);
            }
            source = temporary0_;
        }
        if (first) {
            BitOr(Term(destination), source, source, count);
        } else {
            BitXor(Term(destination), Term(destination), source, count);
        }
    }





    __aicore__ inline void TreeLevel2(uint32_t count)
    {
        const uint32_t wide = 9U * count;
        if constexpr (BankAwareMultiply || !UseQueuePipe) {
            const auto low = Term(0U);
            const auto middle = Term(9U);
            const auto high = Term(18U);
            // The low and high leaf groups are separated by a bank offset.
            // Place each transient operand in the opposite half to its peer.
            const auto extremes = OppositeBank(treeShift_, middle);
            BitXor<true>(extremes, low, high, wide);
            BitXor(middle, middle, extremes, wide);

            const auto lowShift = OppositeBank(treeShift_, low);
            Left(lowShift, middle, 16U, wide);
            BitXor(low, low, lowShift, wide);
            const auto highShift = OppositeBank(treeShift_, high);
            Right(highShift, middle, 16U, wide);
            BitXor(high, high, highShift, wide);
            return;
        }
        BitXor(Term(9U), Term(9U), Term(0U), wide);
        BitXor(Term(9U), Term(9U), Term(18U), wide);
        Left(treeShift_, Term(9U), 16U, wide);
        BitXor(Term(0U), Term(0U), treeShift_, wide);
        Right(treeShift_, Term(9U), 16U, wide);
        BitXor(Term(18U), Term(18U), treeShift_, wide);
    }

    template <bool FixedTile>
    __aicore__ inline void TreeLevel4(uint32_t count)
    {
        const uint32_t wide = 3U * count;
        if constexpr (BankAwareMultiply || FixedTile) {
            if (FixedTile || capacity_ >= kBulkXorMinRows) {
                const BulkXor first[] = {
                    {treeShift_, Term(3U), Term(18U)}, {Term(6U), Term(6U), Term(0U)},
                    {Term(24U), Term(24U), Term(21U)},
                };
                // Put the unions after the shared XOR in the retired input arena.
                CombineBulkXors<false>(first, wide, treeShift_[wide]);
                const BulkXor second[] = {
                    {Term(18U), Term(6U), treeShift_}, {Term(3U), Term(24U), treeShift_},
                };
                CombineBulkXors<true>(second, wide);
                return;
            }
        }
        if constexpr (BankAwareMultiply || !UseQueuePipe) {
            // The two middle blocks share the inner high and low products.
            BitXor<true>(treeShift_, Term(3U), Term(18U), wide);
            BitXor(Term(6U), Term(6U), Term(0U), wide);
            BitXor(Term(24U), Term(24U), Term(21U), wide);
            BitXor<true>(Term(18U), Term(6U), treeShift_, wide);
            BitXor<true>(Term(3U), Term(24U), treeShift_, wide);
            return;
        }
        BitXor(Term(0U + 6U), Term(0U + 6U), Term(0U), wide);
        BitXor(Term(0U + 6U), Term(0U + 6U), Term(0U + 3U), wide);
        BitXor(Term(18U + 6U), Term(18U + 6U), Term(18U), wide);
        BitXor(Term(18U + 6U), Term(18U + 6U), Term(18U + 3U), wide);
        BitXor(Term(18U), Term(18U), Term(0U + 6U), wide);
        BitXor(Term(0U + 3U), Term(0U + 3U), Term(18U + 6U), wide);
    }

    __aicore__ inline void InterpolateBulkWords(uint32_t count)
    {
        const auto unionScratch = BankAwareMultiply ? leafScratch_ : treeShift_;
        auto evenShared = treeWord_;
        auto evenReduced = treeWord_[count];
        auto oddShared = treeWord_[2U * count];
        auto oddReduced = treeWord_[3U * count];
        const BulkXor first[] = {
            {evenShared, Term(1U), Term(3U)}, {oddShared, Term(19U), Term(21U)},
        };
        CombineBulkXors<true>(first, count);
        const BulkXor second[] = {
            {evenShared, evenShared, Term(4U)}, {oddShared, oddShared, Term(22U)},
        };
        CombineBulkXors<false>(second, count, unionScratch);
        const BulkXor third[] = {
            {evenReduced, evenShared, Term(0U)}, {oddReduced, oddShared, Term(18U)},
        };
        CombineBulkXors<true>(third, count);
        // Move the two high words before their original planes are reused by the last batch.
        BitOr<false>(Term(6U), Term(4U), Term(4U), count);
        BitOr<false>(Term(7U), Term(22U), Term(22U), count);
        const BulkXor output[] = {
            {Term(0U), evenReduced, Term(5U)}, {Term(1U), oddReduced, Term(23U)},
            {Term(2U), evenReduced, Term(2U)}, {Term(3U), oddReduced, Term(20U)},
            {Term(4U), evenShared, Term(5U)}, {Term(5U), oddShared, Term(23U)},
        };
        CombineBulkXors<false>(output, count, unionScratch);
    }

    template <bool FixedTile>
    __aicore__ inline void TreeLevel8(uint32_t count)
    {
        if constexpr (BankAwareMultiply || FixedTile) {
            if (FixedTile || capacity_ >= kBulkXorMinRows) {
                InterpolateBulkWords(count);
                return;
            }
        }
        if constexpr (BankAwareMultiply || !UseQueuePipe) {
            // Fold the unshifted high product into the low words as part of
            // interpolation. The shifted contributions still use the high words.
            auto evenShared = treeWord_;
            auto evenReduced = treeWord_[count];
            auto oddShared = treeWord_[2U * count];
            auto oddReduced = treeWord_[3U * count];
            BitXor<true>(evenShared, Term(1U), Term(3U), count);
            BitXor(evenShared, evenShared, Term(4U), count);
            BitXor<true>(oddShared, Term(19U), Term(21U), count);
            BitXor(oddShared, oddShared, Term(22U), count);
            BitXor<true>(evenReduced, evenShared, Term(0U), count);
            BitXor<true>(oddReduced, oddShared, Term(18U), count);
            BitXor<true>(Term(0U), evenReduced, Term(5U), count);
            BitXor<true>(Term(1U), oddReduced, Term(23U), count);
            BitXor(Term(2U), evenReduced, Term(2U), count);
            BitXor<true>(Term(3U), oddReduced, Term(20U), count);
            BitOr(Term(6U), Term(4U), Term(4U), count);
            BitXor<true>(Term(4U), evenShared, Term(5U), count);
            BitXor<true>(Term(5U), oddShared, Term(23U), count);
            BitOr(Term(7U), Term(22U), Term(22U), count);
            return;
        }
        BitXor<true>(treeWord_, Term(2U), Term(0U), count);
        BitXor(treeWord_, treeWord_, Term(1U), count);
        BitXor<true>(treeWord_[count], Term(20U), Term(18U), count);
        BitXor(treeWord_[count], treeWord_[count], Term(19U), count);
        BitXor<true>(treeWord_[2U * count], Term(5U), Term(3U), count);
        BitXor(treeWord_[2U * count], treeWord_[2U * count], Term(4U), count);
        BitXor<true>(treeWord_[3U * count], Term(23U), Term(21U), count);
        BitXor(treeWord_[3U * count], treeWord_[3U * count], Term(22U), count);
        BitXor<true>(Term(2U), Term(3U), treeWord_, count);
        BitXor<true>(Term(3U), Term(21U), treeWord_[count], count);
        BitOr(Term(6U), Term(4U), Term(4U), count);
        BitXor<true>(Term(4U), treeWord_[2U * count], Term(1U), count);
        BitXor<true>(Term(5U), treeWord_[3U * count], Term(19U), count);
        BitOr(Term(1U), Term(18U), Term(18U), count);
        BitOr(Term(7U), Term(22U), Term(22U), count);
    }

    template <bool FixedTile>
    __aicore__ inline void Interpolate(uint32_t count)
    {
        TreeLevel2(count);
        TreeLevel4<FixedTile>(count);
        TreeLevel8<FixedTile>(count);
    }

    __aicore__ inline void Coefficient(
        LocalTensor<uint32_t> destination, uint32_t degree, uint32_t count)
    {
        switch (degree) {
            case 0U:
                BitOr(destination, Term(0U), Term(0U), count);
                break;
            case 1U:
                BitXor(destination, Term(14U), Term(27U), count);
                break;
            case 2U:
                BitXor(destination, Term(2U), Term(12U), count);
                BitXor(destination, destination, Term(27U), count);
                break;
            case 3U:
                BitXor(destination, Term(31U), Term(45U), count);
                break;
            case 4U:
                BitXor(destination, Term(4U), Term(13U), count);
                BitXor(destination, destination, Term(33U), count);
                break;
            case 5U:
                BitXor(destination, Term(9U), Term(19U), count);
                BitXor(destination, destination, Term(24U), count);
                BitXor(destination, destination, Term(29U), count);
                BitXor(destination, destination, Term(33U), count);
                BitXor(destination, destination, Term(36U), count);
                break;
            case 6U:
                BitXor(destination, Term(6U), Term(12U), count);
                BitXor(destination, destination, Term(17U), count);
                BitXor(destination, destination, Term(29U), count);
                BitXor(destination, destination, Term(44U), count);
                break;
            case 7U:
                BitXor(destination, Term(24U), Term(25U), count);
                BitXor(destination, destination, Term(26U), count);
                BitXor(destination, destination, Term(40U), count);
                BitXor(destination, destination, Term(41U), count);
                BitXor(destination, destination, Term(43U), count);
                BitXor(destination, destination, Term(44U), count);
                BitXor(destination, destination, Term(45U), count);
                break;
            case 8U:
                BitXor(destination, Term(1U), Term(13U), count);
                BitXor(destination, destination, Term(18U), count);
                BitXor(destination, destination, Term(28U), count);
                BitXor(destination, destination, Term(35U), count);
                BitXor(destination, destination, Term(43U), count);
                break;
            case 9U:
                BitXor(destination, Term(10U), Term(15U), count);
                BitXor(destination, destination, Term(25U), count);
                BitXor(destination, destination, Term(28U), count);
                BitXor(destination, destination, Term(34U), count);
                BitXor(destination, destination, Term(37U), count);
                break;
            case 10U:
                BitXor(destination, Term(3U), Term(17U), count);
                BitXor(destination, destination, Term(34U), count);
                break;
            case 11U:
                BitXor(destination, Term(32U), Term(40U), count);
                BitXor(destination, destination, Term(41U), count);
                break;
            case 12U:
                BitXor(destination, Term(5U), Term(18U), count);
                BitXor(destination, destination, Term(30U), count);
                break;
            case 13U:
                BitXor(destination, Term(20U), Term(30U), count);
                break;
            default:
                BitOr(destination, Term(7U), Term(7U), count);
                break;
        }
    }

    __aicore__ inline void CopyCompactMultiplyInputs(LocalTensor<uint8_t> input,
        uint32_t row, uint32_t count)
    {
        const uint64_t offset = static_cast<uint64_t>(row) * 16U;
        const DataCopyExtParams parameters{1U, count * 16U, 0U, 0U, 0U};
        const auto padding = ZeroDmaPadding(parameters.blockLen);
        DataCopyPad(input, aGlobal_[offset], parameters, padding);
        DataCopyPad(input[inputBytes_], bGlobal_[offset], parameters, padding);
    }

    template <uint32_t FixedRows>
    __aicore__ inline void PrepareStandardLeafTerms(uint32_t count)
    {
        if constexpr (FixedRows != 0U) {
            PrepareBulkLeafRoots(count);
        } else {
            Transform(9U, 0U, 18U, 2U, count);
            Transform(12U, 3U, 21U, 2U, count);
            Transform(6U, 0U, 3U, 2U, count);
            Transform(24U, 18U, 21U, 2U, count);
            Transform(15U, 6U, 24U, 2U, count);
        }
        if constexpr (!UseQueuePipe) {
            BuildAlignedLeafSums<FixedRows>();
        } else {
            Transform(0U + 2U, 0U, 0U + 1U, 1U, count);
            Transform(18U + 2U, 18U, 18U + 1U, 1U, count);
            Transform(9U + 2U, 0U + 2U, 18U + 2U, 1U, count);
            Transform(0U + 5U, 0U + 3U, 0U + 4U, 1U, count);
            Transform(18U + 5U, 18U + 3U, 18U + 4U, 1U, count);
            Transform(9U + 5U, 0U + 5U, 18U + 5U, 1U, count);
            Transform(0U + 8U, 0U + 2U, 0U + 5U, 1U, count);
            Transform(18U + 8U, 18U + 2U, 18U + 5U, 1U, count);
            Transform(9U + 8U, 0U + 8U, 18U + 8U, 1U, count);
        }
    }

    template <bool Fast>
    __aicore__ inline void MultiplyBankAwareLeaves(uint32_t count)
    {
        const uint32_t batchRows = 3U * count;
        const uint64_t work = workBuffer_.Get<uint32_t>()[ClassMaskWords()].GetPhyAddr();
        const uint64_t scratch = leafScratch_.GetPhyAddr();
        const uint64_t masks = constant_.GetPhyAddr();
#pragma unroll 1
        for (uint32_t leaf = 0; leaf < 27U; leaf += 3U) {
            Clmul16BankRaw<Fast>(Term(leaf).GetPhyAddr(), batchRows, scratch, work, masks);
        }
    }

    template <uint32_t FixedRows = 0U>
    __aicore__ inline void Multiply128(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, uint32_t count,
        uint32_t next = 0U, uint32_t nextCount = 0U)
    {
        count = FixedRows != 0U ? FixedRows : tileRows_;
        UnpackMultiply128(input, input[inputBytes_ / sizeof(uint32_t)], count);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        if constexpr (BankAwareMultiply) {
            if (capacity_ >= kBulkXorMinRows) {
                PrepareBulkLeafTerms(count);
            } else {
                PrepareStandardLeafTerms<FixedRows>(count);
            }
        } else {
            PrepareStandardLeafTerms<FixedRows>(count);
        }
        if constexpr (BankAwareMultiply) {
            // Shortened spans need the fences before the aliased leaf planes can be reused.
            if (count == capacity_ && count >= kBulkXorMinRows) {
                MultiplyBankAwareLeaves<true>(count);
            } else {
                MultiplyBankAwareLeaves<false>(count);
            }
        } else {
#pragma unroll 1
            for (uint32_t leaf = 0; leaf < 27U; leaf += mulBatch_) {
                const uint32_t batchRows = mulBatch_ * count;
                if (UseCompactMultiply()) {
                    Clmul16Reuse(Term(leaf), batchRows);
                } else {
                    auto wideWork = MultiplyWorkspace()[4U * mulBatch_ * (capacity_ - tileRows_)];
                    const uint32_t operands = UseQueuePipe ? 10U * batchRows :
                        WideLeafLayoutFor(batchRows).products;
                    auto first = wideWork[operands];
                    auto second = wideWork[operands + batchRows];
                    BitAndClass<FixedRows == 0U>(first, Term(leaf), 3U, batchRows);
                    Right(second, Term(leaf), 16U, batchRows);
                    if constexpr (UseQueuePipe) {
                        Clmul16Wide(first, second, Term(leaf), batchRows);
                    } else {
                        Clmul16Aligned(first, second, Term(leaf), batchRows);
                    }
                }
            }
        }
        if (UseCompactMultiply()) {
            treeShift_ = leafScratch_;
            treeWord_ = MultiplyWorkspace()[ClassMaskWords() + 11U * capacity_ +
                (BankAwareMultiply ? kXorWorkPadWords : 0U)];
        } else {
            treeShift_ = MultiplyWorkspace()[(4U * mulBatch_ + 12U) * capacity_];
            treeWord_ = MultiplyWorkspace()[(4U * mulBatch_ + 21U) * capacity_];
        }
        Interpolate<FixedRows != 0U>(count);
        if constexpr (BankAwareMultiply) {
            if (nextCount != 0U) {
                // Interpolation is the final consumer of the old input arena.
                // Let the next input DMA run alongside reduction and packing.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                CopyCompactMultiplyInputs(input.ReinterpretCast<uint8_t>(), next, nextCount);
            }
        }
        auto product = values_;
        auto high = product[4U * count];
        if constexpr (BankAwareMultiply || !UseQueuePipe) {
            const auto lowShift = OppositeBank(temporary0_, product);
            const auto wordCarry = OppositeBank(treeWord_, lowShift[count]);
            if constexpr (BankAwareMultiply) {
                if (useMulReductionTable_) {
                    // The high word's overflow reduces into word zero. The other high words
                    // contribute to words one through three using the second half of the table.
                    Right<false>(lowShift, high[3U * count], 25U, count);
                    auto crossWord = lowShift[count].template ReinterpretCast<int32_t>();
                    Right(lowShift[count], high, 25U, 3U * count);
                    Adds<int32_t, false>(crossWord, crossWord, int32_t{128}, uint64_t{64},
                        static_cast<uint8_t>(3U * count / 64U), UnaryRepeatParams());
                    PipeBarrier<PIPE_V>();
                    Left(lowShift, lowShift, 2U, 4U * count);
                    Gather(wordCarry, reduction_, lowShift, 0U, 4U * count);
                    PipeBarrier<PIPE_V>();
                    SetMaskNorm();
                    SetVectorMask<uint16_t>(uint64_t{128});
                    BitXor(product, product, wordCarry, 4U * count);
                }
            }
            for (uint32_t term = 0U; term < 3U; ++term) {
                const uint32_t shift = term == 0U ? 1U : (term == 1U ? 2U : 7U);
                Left(lowShift, high, shift, 4U * count);
                if (!BankAwareMultiply || !useMulReductionTable_) {
                    Right(wordCarry, high, 32U - shift, 3U * count);
                    // The carry fragment occupies bits cleared by the left shift.
                    BitOr(lowShift[count], lowShift[count], wordCarry, 3U * count);
                }
                BitXor(product, product, lowShift, 4U * count);
            }
        } else {
            BitXor(product, product, high, 4U * count);
            for (uint32_t term = 0U; term < 3U; ++term) {
                const uint32_t shift = term == 0U ? 1U : (term == 1U ? 2U : 7U);
                Left(temporary0_, high, shift, 4U * count);
                BitXor(product, product, temporary0_, 4U * count);
                Right(temporary0_, high, 32U - shift, 3U * count);
                BitXor(product[count], product[count], temporary0_, 3U * count);
            }
        }
        if (useMulReductionTable_) {
            if constexpr (!BankAwareMultiply) {
                Right(feedback_, product[7U * count], 25U, count);
                Left(feedback_, feedback_, 2U, count);
                if constexpr (!UseQueuePipe) {
                    WaitFlag<HardEvent::S_V>(EVENT_ID1);
                }
                Gather(selected_, reduction_, feedback_, 0U, count);
                PipeBarrier<PIPE_V>();
                // Restore the full halfword mask used by the remaining bit operations.
                SetMaskNorm();
                SetVectorMask<uint16_t>(uint64_t{128});
                BitXor(product, product, selected_, count);
            }
        } else {
            Right(feedback_, product[7U * count], 31U, count);
            Right(temporary0_, product[7U * count], 30U, count);
            BitXor(feedback_, feedback_, temporary0_, count);
            Right(temporary0_, product[7U * count], 25U, count);
            BitXor(feedback_, feedback_, temporary0_, count);
            BitXor(product, product, feedback_, count);
            for (uint32_t term = 0; term < 3U; ++term) {
                const uint32_t shift = term == 0U ? 1U : (term == 1U ? 2U : 7U);
                Left(temporary0_, feedback_, shift, count);
                BitXor(product, product, temporary0_, count);
            }
        }
        Pack128<true>(output, product, count, count);
    }

    __aicore__ inline void Spread16(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        bool upper, uint32_t count)
    {
        if (upper) {
            Right(destination, source, 16U, count);
        } else {
            BitAndScalar(destination, source, 0x0000ffffU, count);
        }
        for (uint32_t stage = 0; stage < 4U; ++stage) {
            const uint32_t shift = 8U >> stage;
            const uint32_t mask = stage == 0U ? 0x00ff00ffU :
                (stage == 1U ? 0x0f0f0f0fU : (stage == 2U ? 0x33333333U : 0x55555555U));
            Left(temporary0_, destination, shift, count);
            BitOr(destination, destination, temporary0_, count);
            BitAndScalar(destination, destination, mask, count);
        }
    }

    __aicore__ inline void Unpack128(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source, uint32_t count)
    {
        uint64_t sourceList[16];
        uint64_t destinationList[16];
#pragma unroll 16
        for (uint32_t block = 0; block < 16U; ++block) {
            sourceList[block] = source[block * 8U].GetPhyAddr();
        }
#pragma unroll 8
        for (uint32_t column = 0; column < 8U; ++column) {
            const uint32_t offset = (column % 4U) * count + (column / 4U) * 16U;
            destinationList[2U * column] = destination[offset].GetPhyAddr();
            destinationList[2U * column + 1U] = destination[offset + 8U].GetPhyAddr();
        }
        TransDataTo5HD<uint32_t>(destinationList, sourceList,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 32U), 4U, 16U});
        PipeBarrier<PIPE_V>();
    }

    template <bool HalfRows = false, bool SingleRepeat = false>
    __aicore__ inline void Pack128(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t count, uint32_t stride)
    {
        uint64_t sourceList[16];
        uint64_t destinationList[16];
#pragma unroll 8
        for (uint32_t column = 0; column < 8U; ++column) {
            const uint32_t offset =
                (column % 4U) * stride + (column / 4U) * (HalfRows ? 8U : 16U);
            sourceList[column] = source[offset].GetPhyAddr();
            sourceList[column + 8U] = source[offset + (HalfRows ? 16U : 8U)].GetPhyAddr();
        }
#pragma unroll 8
        for (uint32_t block = 0; block < 8U; ++block) {
            destinationList[2U * block] = destination[block * 8U].GetPhyAddr();
            destinationList[2U * block + 1U] = destination[(block + 8U) * 8U].GetPhyAddr();
        }
        if constexpr (SingleRepeat) {
            TransDataTo5HD<uint32_t>(destinationList, sourceList,
                TransDataTo5HDParams{false, false, 1U, 0U, 0U});
        } else {
            TransDataTo5HD<uint32_t>(destinationList, sourceList,
                TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 32U), 16U, 4U});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void UnpackMultiply128(
        LocalTensor<uint32_t> left, LocalTensor<uint32_t> right, uint32_t count)
    {
        auto leftWords = left.ReinterpretCast<uint16_t>();
        auto rightWords = right.ReinterpretCast<uint16_t>();
        uint64_t sourceList[16];
        uint64_t destinationList[16];
#pragma unroll 8
        for (uint32_t block = 0; block < 8U; ++block) {
            sourceList[2U * block] = leftWords[block * 16U].GetPhyAddr();
            sourceList[2U * block + 1U] = rightWords[block * 16U].GetPhyAddr();
        }
        // A source block holds two rows. Alternating the two input blocks
        // makes each destination uint32_t contain one limb from each input.
#pragma unroll 16
        for (uint32_t column = 0; column < 16U; ++column) {
            const uint32_t limb = column % 8U;
            const uint32_t term = (limb & 1U) * 18U +
                ((limb >> 1U) & 1U) * 3U + (limb >> 2U);
            destinationList[column] = Term(term)[(column / 8U) * 8U].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(destinationList, sourceList,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 16U), 2U, 8U});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void UnpackSquare128(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t count, uint32_t stride)
    {
        auto input = source.ReinterpretCast<uint16_t>();
        auto zeros = values_.ReinterpretCast<uint16_t>();
        uint64_t sourceList[16];
        uint64_t destinationList[16];
#pragma unroll 8
        for (uint32_t block = 0; block < 8U; ++block) {
            sourceList[2U * block] = input[block * 16U].GetPhyAddr();
            sourceList[2U * block + 1U] = zeros[block * 16U].GetPhyAddr();
        }
#pragma unroll 16
        for (uint32_t column = 0; column < 16U; ++column) {
            const uint32_t offset = (column % 8U) * stride + (column / 8U) * 8U;
            destinationList[column] = destination[offset].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(destinationList, sourceList,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 16U), 2U, 8U});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Square128Base(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, uint32_t count)
    {
        count = ((count + 63U) / 64U) * 64U;
        if (count > tileRows_) {
            count = tileRows_;
        }
        const uint32_t stride = count;
        auto product = values_[4U * stride];
        UnpackSquare128(product, input, count, stride);
#pragma unroll 4
        for (uint32_t stage = 0; stage < 4U; ++stage) {
            const uint32_t shift = 8U >> stage;
            Left(temporary0_, product, shift, 8U * count);
            BitOr(product, product, temporary0_, 8U * count);
            if (stage == 0U) {
                BitAndBroadcast(product, product, spreadMask0_, 8U * count);
            } else if (stage == 1U) {
                BitAndBroadcast(product, product, spreadMask1_, 8U * count);
            } else if (stage == 2U) {
                BitAndBroadcast(product, product, spreadMask2_, 8U * count);
            } else {
                BitAndBroadcast(product, product, spreadMask3_, 8U * count);
            }
        }
        auto high = product[4U * stride];
        IntegerScale(temporary0_, high, 5, 4U * count);
        IntegerAdd(temporary0_, temporary0_, product, 4U * count);
        BitAndBroadcast(product, temporary0_, spreadMask3_, 4U * count);
        IntegerScale(temporary0_, high, 130, 4U * count);
        BitAndBroadcast(temporary0_, temporary0_, oddMask_, 4U * count);
        BitOr(product, product, temporary0_, 4U * count);
        Right(temporary0_, high, 30U, 4U * count);
        Right(selected_, high, 25U, 4U * count);
        BitOr(temporary0_, temporary0_, selected_, 4U * count);
        BitXor(product[stride], product[stride], temporary0_, 3U * count);
        auto feedback = temporary0_[3U * count];
        Left(selected_, feedback, 2U, count);
        BitXor(feedback_, feedback, selected_, count);
        IntegerScale(temporary1_, feedback, 130, count);
        BitXor(feedback_, feedback_, temporary1_, count);
        BitXor(product, product, feedback_, count);
        Pack128<true>(output, product, count, stride);
    }

    __aicore__ inline void Square128Table(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, uint32_t count)
    {
        count = ((count + 63U) / 64U) * 64U;
        if (count > tileRows_) {
            count = tileRows_;
        }
        ReduceDenseSquare(input, count);
        Pack128(output, values_, count, count);
    }

    template <bool SourceOppositeMask = false>
    __aicore__ static inline void AndPlanarMask(__ubuf__ uint16_t* dest,
        __ubuf__ uint16_t* source, __ubuf__ uint16_t* mask, uint8_t repeats)
    {
        constexpr uint32_t lanes = 128U;
        const auto evenMask = mask + (SourceOppositeMask ? 0U : lanes);
        const auto oddMask = mask + (SourceOppositeMask ? lanes : 0U);
        vand(dest, source, evenMask, repeats / 2U, 1, 1, 1, 16, 16, 0);
        vand(dest + lanes, source + lanes, oddMask, repeats / 2U, 1, 1, 1, 16, 16, 0);
    }

    template <bool SingleTile = false>
    __aicore__ inline void PackDenseSquare16(LocalTensor<uint16_t> output, uint32_t count)
    {
        auto product = temporary0_.ReinterpretCast<uint16_t>();
        uint64_t sourceList[16];
        uint64_t destinationList[16];
#pragma unroll 16
        for (uint32_t index = 0; index < 16U; ++index) {
            const uint32_t limb = index % 8U;
            const uint32_t plane = (limb / 2U) + (limb % 2U) * 4U;
            sourceList[index] = product[plane * count + (index / 8U) * 16U].GetPhyAddr();
            destinationList[index] = output[index * 16U].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(destinationList, sourceList,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 32U), 16U, 2U});
        if constexpr (!SingleTile) {
            PipeBarrier<PIPE_V>();
        }
        // The single-tile caller issues V_MTE3 immediately after the transpose.
    }

    static constexpr uint32_t kPlanarSquareMaskPageWords = 128U;
    static constexpr uint32_t kPlanarSquareConstantsWords = 5U * kPlanarSquareMaskPageWords + 64U;

    __aicore__ inline void InitializePlanarSquareConstants(LocalTensor<uint32_t> masks)
    {
        constexpr uint32_t pageWords = kPlanarSquareMaskPageWords;
        spreadMask0_ = masks[4U * pageWords];
        spreadMask1_ = masks;
        spreadMask2_ = masks[pageWords];
        spreadMask3_ = masks[2U * pageWords];
        oddMask_ = masks[3U * pageWords];
        SetMaskNorm();
        SetVectorMask<uint32_t>(uint64_t{64});
        Duplicate<int32_t, false>(spreadMask0_.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(0x00ff00ffU), uint64_t{64}, 2U, 1U, 8U);
        Duplicate<int32_t, false>(spreadMask1_.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(0x0f0f0f0fU), uint64_t{64}, 2U, 1U, 8U);
        Duplicate<int32_t, false>(spreadMask2_.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(0x4e4e4e4eU), uint64_t{64}, 2U, 1U, 8U);
        Duplicate<int32_t, false>(spreadMask3_.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(0x55555555U), uint64_t{64}, 2U, 1U, 8U);
        Duplicate<int32_t, false>(oddMask_.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(0xaaaaaaaaU), uint64_t{64}, 2U, 1U, 8U);
        correctionTable_ = masks[5U * pageWords];
        auto pairTable = correctionTable_.ReinterpretCast<uint64_t>();
        pairTable.SetValue(0U, 0x0000010e00000000ULL);
        pairTable.SetValue(1U, 0x010e010e010e0000ULL);
        pairTable.SetValue(2U, 0x0000053600000438ULL);
        pairTable.SetValue(3U, 0x010e0536010e0438ULL);
        pairTable.SetValue(4U, 0x0438010e04380000ULL);
        pairTable.SetValue(5U, 0x0536010e05360000ULL);
        pairTable.SetValue(6U, 0x0438053604380438ULL);
        pairTable.SetValue(7U, 0x0536053605360438ULL);
        pairTable.SetValue(8U, 0x0000116900001067ULL);
        pairTable.SetValue(9U, 0x010e1169010e1067ULL);
        pairTable.SetValue(10U, 0x000015510000145fULL);
        pairTable.SetValue(11U, 0x010e1551010e145fULL);
        pairTable.SetValue(12U, 0x0438116904381067ULL);
        pairTable.SetValue(13U, 0x0536116905361067ULL);
        pairTable.SetValue(14U, 0x043815510438145fULL);
        pairTable.SetValue(15U, 0x053615510536145fULL);
        pairTable.SetValue(16U, 0x1067010e10670000ULL);
        pairTable.SetValue(17U, 0x1169010e11690000ULL);
        pairTable.SetValue(18U, 0x1067053610670438ULL);
        pairTable.SetValue(19U, 0x1169053611690438ULL);
        pairTable.SetValue(20U, 0x145f010e145f0000ULL);
        pairTable.SetValue(21U, 0x1551010e15510000ULL);
        pairTable.SetValue(22U, 0x145f0536145f0438ULL);
        pairTable.SetValue(23U, 0x1551053615510438ULL);
        pairTable.SetValue(24U, 0x1067116910671067ULL);
        pairTable.SetValue(25U, 0x1169116911691067ULL);
        pairTable.SetValue(26U, 0x106715511067145fULL);
        pairTable.SetValue(27U, 0x116915511169145fULL);
        pairTable.SetValue(28U, 0x145f1169145f1067ULL);
        pairTable.SetValue(29U, 0x1551116915511067ULL);
        pairTable.SetValue(30U, 0x145f1551145f145fULL);
        pairTable.SetValue(31U, 0x155115511551145fULL);
        SetFlag<HardEvent::S_V>(EVENT_ID1);
    }

    static constexpr uint32_t kStreamingCarryBankHalfwords = 128U;
    static constexpr uint32_t kStreamingCarryGapWords = 128U;

    template <bool SingleTile = false, bool Paired = false>
    __aicore__ inline void ReduceDenseSquare16(LocalTensor<uint8_t> input, LocalTensor<uint8_t> spreadSlots,
        LocalTensor<uint8_t> refillSlot, uint32_t count, uint32_t refillRow,
        uint32_t refillRows, int32_t refillEvent, LocalTensor<uint8_t> output)
    {
        auto input16 = input.ReinterpretCast<uint16_t>();
        auto dense = temporary0_.ReinterpretCast<uint16_t>();
        uint64_t sourceList[16];
        uint64_t destinationList[16];
#pragma unroll 16
        for (uint32_t index = 0; index < 16U; ++index) {
            sourceList[index] = input16[index * 16U].GetPhyAddr();
            destinationList[index] = dense[(index % 8U) * count + (index / 8U) * 16U].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(destinationList, sourceList,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 32U), 2U, 16U});
        PipeBarrier<PIPE_V>();

        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        const auto product = reinterpret_cast<__ubuf__ uint16_t*>(values_.GetPhyAddr());
        const auto scratch = reinterpret_cast<__ubuf__ uint16_t*>(temporary0_.GetPhyAddr());
        const auto mask0 = reinterpret_cast<__ubuf__ uint16_t*>(spreadMask0_.GetPhyAddr());
        const auto mask1 = reinterpret_cast<__ubuf__ uint16_t*>(spreadMask1_.GetPhyAddr());
        const auto mask2 = reinterpret_cast<__ubuf__ uint16_t*>(spreadMask2_.GetPhyAddr());
        const auto evenMask = reinterpret_cast<__ubuf__ uint16_t*>(spreadMask3_.GetPhyAddr());
        const auto oddMask = reinterpret_cast<__ubuf__ uint16_t*>(oddMask_.GetPhyAddr());
        const auto spread = static_cast<uint8_t>(count / 8U);
        const auto foldRepeats = static_cast<uint8_t>(count / 16U);
        // One plane may occupy half of a 128-lane repeat. Treat each carry
        // slice as exactly its rounded number of 16-bit elements.
        const auto four = static_cast<uint8_t>(count / 32U);
        const auto three = static_cast<uint8_t>((3U * count + 127U) / 128U);
        const bool halfRepeat = (count & 64U) != 0U;
        // Protect the packed input in scratch until all four operations retire.
        AndPlanarMask(product, scratch, mask0, four);
        vshr(product + 4U * count, scratch, uint16_t{8U}, four, 1U, 1U, 8U, 8U, false);
        AndPlanarMask(product + 8U * count, scratch + 4U * count, mask0, four);
        vshr(product + 12U * count, scratch + 4U * count, uint16_t{8U}, four, 1U, 1U, 8U, 8U, false);
        PipeBarrier<PIPE_V>();

        // The transposed input is dead. Spread all sixteen planes together
        // using the full scratch span, with one barrier per vector dependency.
        vshl(scratch, product, uint16_t{4U}, spread, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        // Single-tile IO starts in the opposite bank group from the masks.
        auto spreadTemporary = Paired ? product :
            reinterpret_cast<__ubuf__ uint16_t*>(spreadSlots.GetPhyAddr());
        vor(spreadTemporary, product, scratch, spread, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        if constexpr (Paired) {
            // The peer tile DMA owns the other input slot. Finish expansion in the two work spans.
            AndPlanarMask<true>(product, spreadTemporary, mask1, spread);
            spreadTemporary = scratch;
        } else {
            AndPlanarMask<SingleTile>(product, spreadTemporary, mask1, spread);
        }
        PipeBarrier<PIPE_V>();
        // In each byte, x has only its bottom four coefficients. Adding
        // 56 and selecting bits 1–3 and 6 makes x plus the selected terms
        // equal to its even-bit expansion plus a transient bit in bit 3.
        auto signedProduct = reinterpret_cast<__ubuf__ int16_t*>(product);
        auto signedScratch = reinterpret_cast<__ubuf__ int16_t*>(scratch);
        vadds(signedScratch, signedProduct, int16_t{0x3838}, spread, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        AndPlanarMask(spreadTemporary, scratch, mask2, spread);
        PipeBarrier<PIPE_V>();
        vadd(signedScratch, signedProduct, reinterpret_cast<__ubuf__ int16_t*>(spreadTemporary),
            spread, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        if (refillRows != 0U) {
            SetFlag<HardEvent::V_MTE2>(refillEvent);
            WaitFlag<HardEvent::V_MTE2>(refillEvent);
            CopyStreamingSquareInput(refillSlot, refillRow, refillRows, refillEvent);
        }

        AndPlanarMask(product, scratch, evenMask, spread);
        PipeBarrier<PIPE_V>();

        const auto high = product + 8U * count;
        const auto highSigned = reinterpret_cast<__ubuf__ int16_t*>(high);
        const auto accum = reinterpret_cast<__ubuf__ int16_t*>(scratch);
        // Offset both carry vectors by a bank group from the accumulator.
        const auto oddCarry = scratch + 8U * tileRows_ + kStreamingCarryBankHalfwords;
        const auto signedOddCarry = reinterpret_cast<__ubuf__ int16_t*>(oddCarry);
        // The terminal odd spill selects the correction and has no following plane.
        const uint32_t offsetWords =
            (8U * tileRows_ + kStreamingCarryBankHalfwords + 7U * count) / 2U;
        auto offsetPlane = temporary0_[offsetWords];
        const auto offsets = reinterpret_cast<__ubuf__ uint32_t*>(offsetPlane.GetPhyAddr());
        const auto spills = reinterpret_cast<__ubuf__ int32_t*>(oddCarry + 7U * count);
        // For a single tile the output slot is free after expansion,
        // and sits across the bank boundary from the shifted odd carry.
        const auto oddAccumulator = reinterpret_cast<__ubuf__ int16_t*>(
            (SingleTile ? output : input).GetPhyAddr());
        vshr(oddCarry, high, uint16_t{9U}, foldRepeats, 1, 1, 8, 8, false);
        vmuls(accum, highSigned, int16_t{5}, foldRepeats, 1, 1, 8, 8);
        vmuls(oddAccumulator, highSigned, int16_t{130}, foldRepeats, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(accum, accum, signedProduct, foldRepeats, 1, 1, 1, 8, 8, 8);
        SetMaskCount();
        SetVectorMask<uint32_t, MaskMode::COUNTER>(count / 2U);
        vmuls(reinterpret_cast<__ubuf__ int32_t*>(offsets), spills,
            int32_t{32769}, 1U, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(offsets, offsets, 14U, 1U, 1, 1, 8, 8, false);
        SetVectorMask<uint16_t, MaskMode::COUNTER>(7U * count);
        // The low product has been added. Reuse it for the first seven even carries.
        vshr(product, oddCarry, uint16_t{5U}, 1U, 1, 1, 8, 8, false);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        if constexpr (SingleTile) {
            // The shifted even carries retire while the odd half is accumulated.
            vadd(oddAccumulator + 4U * count, oddAccumulator + 4U * count, signedOddCarry,
                four, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vadd(accum + 4U * count, accum + 4U * count, signedProduct,
                four, 1U, 1U, 1U, 8U, 8U, 8U);
            SetMaskCount();
            SetVectorMask<int16_t, MaskMode::COUNTER>(3U * count);
            vadd(oddAccumulator + count, oddAccumulator + count, signedOddCarry + 4U * count,
                1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(accum + count, accum + count, signedProduct + 4U * count,
                1U, 1U, 1U, 1U, 8U, 8U, 8U);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
        } else {
            AddDenseSquare16Carry(oddAccumulator, signedOddCarry, count, four, three, halfRepeat);
            PipeBarrier<PIPE_V>();
            AddDenseSquare16Carry(accum, signedProduct, count, four, three, halfRepeat);
        }
        const auto odd = reinterpret_cast<__ubuf__ uint16_t*>(oddAccumulator);
        PipeBarrier<PIPE_V>();
        AndPlanarMask(high, scratch, evenMask, foldRepeats);
        auto correctionPlane = values_;
        if constexpr (SingleTile) {
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }
        SetMaskCount();
        SetVectorMask<uint32_t, MaskMode::COUNTER>(count / 2U);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(correctionPlane.GetPhyAddr()),
            offsets, static_cast<uint32_t>(correctionTable_.GetPhyAddr()), 8U, 1U);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        PipeBarrier<PIPE_V>();
        AndPlanarMask(scratch, odd, oddMask, foldRepeats);
        PipeBarrier<PIPE_V>();
        vor(scratch, high, scratch, foldRepeats, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        const auto correction = reinterpret_cast<__ubuf__ uint16_t*>(correctionPlane.GetPhyAddr());
        const auto intersection = product + 2U * count;
        SetMaskCount();
        SetVectorMask<uint16_t, MaskMode::COUNTER>(count);
        vand(intersection, scratch, correction, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(product, scratch, correction, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vsub(accum, signedProduct, reinterpret_cast<__ubuf__ int16_t*>(intersection),
            1U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AddDenseSquare16Carry(__ubuf__ int16_t* accum,
        __ubuf__ int16_t* carry, uint32_t count, uint8_t four, uint8_t three, bool halfRepeat)
    {
        vadd(accum + 4U * count, accum + 4U * count, carry, four, 1U, 1U, 1U, 8U, 8U, 8U);
        if (halfRepeat) {
            if (three > 1U) {
                vadd(accum + count, accum + count, carry + 4U * count,
                    three - 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            }
            const uint32_t tail = (three - 1U) * 128U;
            SetVectorMask<int16_t>(uint64_t{64});
            vadd(accum + count + tail, accum + count + tail, carry + 4U * count + tail,
                1U, 1U, 1U, 1U, 0U, 0U, 0U);
            SetVectorMask<int16_t>(uint64_t{128});
        } else {
            vadd(accum + count, accum + count, carry + 4U * count,
                three, 1U, 1U, 1U, 8U, 8U, 8U);
        }
    }

    __aicore__ inline void ReduceDenseSquare(LocalTensor<uint32_t> input, uint32_t count)
    {
        const uint32_t stride = count;
        auto product = values_;
        // Transpose 32 rows as eight dense halfword planes, keeping even
        // rows ahead of odd rows in each 32-row group. Widen the bytes to
        // halfwords so the first byte-spreading step is implicit.
        auto input16 = input.ReinterpretCast<uint16_t>();
        auto dense = values_.ReinterpretCast<uint16_t>();
        uint64_t sourceList[16];
        uint64_t destinationList[16];
#pragma unroll 16
        for (uint32_t block = 0; block < 16U; ++block) {
            sourceList[block] = input16[block * 16U].GetPhyAddr();
            destinationList[block] = dense[(block % 8U) * stride + (block / 8U) * 16U].GetPhyAddr();
        }
        TransDataTo5HD<uint16_t>(destinationList, sourceList,
            TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 32U), 2U, 16U});
        PipeBarrier<PIPE_V>();
        // The widening consumes the dense bytes before product reuses their space.
        auto converted = temporary0_.ReinterpretCast<half>();
        if constexpr (kRawDenseSquare) {
            // All arithmetic covers complete vector repeats. Reuse the full
            // 16-bit lane mask, whose lower half also enables every 32-bit lane.
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
            const auto repeats = static_cast<uint8_t>(count / 8U);
            Cast<half, uint8_t, false>(converted, dense.ReinterpretCast<uint8_t>(),
                RoundMode::CAST_NONE, uint64_t{128}, repeats, UnaryRepeatParams{1U, 1U, 8U, 4U});
            PipeBarrier<PIPE_V>();
            Cast<int16_t, half, false>(product.ReinterpretCast<int16_t>(), converted,
                RoundMode::CAST_RINT, uint64_t{128}, repeats, UnaryRepeatParams());
        } else {
            Cast(converted, dense.ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, 16U * count);
            PipeBarrier<PIPE_V>();
            Cast(product.ReinterpretCast<int16_t>(), converted, RoundMode::CAST_RINT, 16U * count);
        }
        PipeBarrier<PIPE_V>();
        Left(temporary0_, product, 4U, 8U * count);
        BitOr(product, product, temporary0_, 8U * count);
        BitAndBroadcast(product, product, spreadMask1_, 8U * count);
        Left(temporary0_, product, 2U, 8U * count);
        BitOr(product, product, temporary0_, 8U * count);
        BitAndBroadcast(product, product, spreadMask2_, 8U * count);
        // Each nibble now holds two bits. Adding two moves the upper bit into bit 2.
        auto halfwords = product.ReinterpretCast<int16_t>();
        Adds<int16_t, kSetVectorMask>(halfwords, halfwords, int16_t{0x2222}, uint64_t{128},
            static_cast<uint8_t>(8U * count / 64U), UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        BitAndBroadcast(product, product, spreadMask3_, 8U * count);

        auto high = product[4U * stride];
        // The lowest even digit lacks the within-word x^2 term. Its carry fits
        // in that base-four digit. The x^7 spill fits below the first shifted odd digit.
        Right<false>(selected_, high, 30U, 3U * count);
        IntegerScale(temporary0_, high, 5, 4U * count);
        IntegerAdd(temporary0_, temporary0_, product, 4U * count);
        IntegerAdd(temporary0_[stride], temporary0_[stride], selected_, 3U * count);
        BitAndBroadcast(product, temporary0_, spreadMask3_, 4U * count);
        Right<false>(selected_, high, 25U, 3U * count);
        IntegerScale(temporary0_, high, 130, 4U * count);
        IntegerAdd(temporary0_[stride], temporary0_[stride], selected_, 3U * count);
        BitAndBroadcast(temporary0_, temporary0_, oddMask_, 4U * count);
        BitOr(product, product, temporary0_, 4U * count);
        Right(feedback_, product[7U * stride], 24U, count);
        And<uint16_t, kSetVectorMask>(feedback_.ReinterpretCast<uint16_t>(),
            feedback_.ReinterpretCast<uint16_t>(), oddMask_[64U].ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U),
            BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        Gather(selected_, correctionTable_, feedback_, 0U, count);
        if constexpr (kRawDenseSquare) {
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
        }
        BitXor(product, product, selected_, count);
    }

    __aicore__ inline void Square128(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, uint32_t count)
    {
        if (useSquareTable_) {
            Square128Table(input, output, count);
        } else {
            Square128Base(input, output, count);
        }
    }

    __aicore__ inline void Square128CompactVector(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output)
    {
        constexpr uint32_t rows = kCompactSquareRows;
        constexpr uint32_t spreadWords = 8U * rows;
        constexpr uint32_t foldWords = 4U * rows;
        auto product = values_[4U * rows];
        UnpackSquare128(product, input, rows, rows);

        // All 256 input limbs fill four repeats of 64 words.
        static_assert(spreadWords == 256U);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        auto limbs = VectorAddress<uint32_t>(product);
        auto scratch = VectorAddress<uint32_t>(temporary0_);
        auto packed = reinterpret_cast<__ubuf__ uint16_t*>(limbs);
        auto shifted = reinterpret_cast<__ubuf__ uint16_t*>(scratch);
#pragma unroll
        for (uint32_t stage = 0; stage < 3U; ++stage) {
            const auto mask = stage == 0U ? spreadMask0_ :
                stage == 1U ? spreadMask1_ : spreadMask2_;
            vshl(scratch, limbs, 8U >> stage, 4U, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vor(packed, packed, shifted, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vand(packed, packed, VectorAddress<uint16_t>(mask), 4U, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
        }
        auto signedPacked = reinterpret_cast<__ubuf__ int16_t*>(packed);
        vadds(signedPacked, signedPacked, int16_t{0x2222}, 4U, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vand(packed, packed, VectorAddress<uint16_t>(spreadMask3_), 4U, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();

        // The transpose input and zero planes are free after spreading.
        // Compute both parity contributions and both word spills together.
        static_assert(foldWords == 128U);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        const auto high = VectorAddress<uint32_t>(product[foldWords]);
        const auto highLane = reinterpret_cast<__ubuf__ int32_t*>(high);
        const auto low = VectorAddress<int32_t>(product);
        const auto even = VectorAddress<int32_t>(temporary0_);
        const auto odd = VectorAddress<int32_t>(values_);
        const auto a = VectorAddress<uint32_t>(input);
        const auto b = VectorAddress<uint32_t>(output);
        const auto carry = VectorAddress<uint16_t>(selected_);
        vmuls(even, highLane, int32_t{5}, 2U, 1U, 1U, 8U, 8U);
        vmuls(odd, highLane, int32_t{130}, 2U, 1U, 1U, 8U, 8U);
        vshr(a, high, 30U, 2U, 1U, 1U, 8U, 8U, false);
        vshr(b, high, 25U, 2U, 1U, 1U, 8U, 8U, false);
        PipeBarrier<PIPE_V>();
        vadd(even, even, low, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        auto evenHalf = reinterpret_cast<__ubuf__ uint16_t*>(even);
        auto oddHalf = reinterpret_cast<__ubuf__ uint16_t*>(odd);
        auto lowHalf = reinterpret_cast<__ubuf__ uint16_t*>(low);
        vand(oddHalf, oddHalf, VectorAddress<uint16_t>(oddMask_), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vor(carry + 2U * rows, reinterpret_cast<__ubuf__ uint16_t*>(a),
            reinterpret_cast<__ubuf__ uint16_t*>(b), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        // The fourth spill already holds the full polynomial overflow (0..43).
        // Scale it to a byte offset while the even plane is masked.
        SetVectorMask<uint32_t>(uint64_t{32});
        vshl(a, VectorAddress<uint32_t>(selected_[4U * rows]), 2U, 1U, 1U, 1U, 8U, 8U);
        SetVectorMask<uint16_t>(uint64_t{128});
        vand(evenHalf, evenHalf, VectorAddress<uint16_t>(spreadMask3_), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();
        vor(lowHalf, evenHalf, oddHalf, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        // Prepend the top limb's polynomial correction to the ordinary spills.
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        Gather(selected_, correctionTable_, input, 0U, rows);
        PipeBarrier<PIPE_V>();
        // The usual XOR helper aliases the spill array; use the retired IO slots.
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        auto intersection = reinterpret_cast<__ubuf__ uint16_t*>(a);
        auto either = reinterpret_cast<__ubuf__ uint16_t*>(b);
        vand(intersection, lowHalf, carry, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(either, lowHalf, carry, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vsub(reinterpret_cast<__ubuf__ int16_t*>(lowHalf), reinterpret_cast<__ubuf__ int16_t*>(either),
            reinterpret_cast<__ubuf__ int16_t*>(intersection), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        ResetMask();
        Pack128<true, true>(output, product, rows, rows);
    }

    // Small-shape variant of Square128Base: the tile is always the 64-row
    // transpose tile, so every repeat count below is a compile-time constant.
    // The generic helpers would take their Small branches, which compute the
    // repeat layout at run time for every single call; spelling the big-path
    // repeat forms out keeps the instruction stream constant.
    __aicore__ inline void Square128SmallVector(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output)
    {
        const uint32_t count = tileRows_;
        const uint32_t stride = count;
        auto product = values_[4U * stride];
        UnpackSquare128(product, input, count, stride);
        for (uint32_t stage = 0U; stage < 4U; ++stage) {
            const uint32_t shift = 8U >> stage;
            ShiftLeft<uint32_t, true>(temporary0_, product, shift, uint64_t{64}, 8U,
                UnaryRepeatParams());
            PipeBarrier<PIPE_V>();
            Or<uint16_t, true>(product.ReinterpretCast<uint16_t>(),
                product.ReinterpretCast<uint16_t>(), temporary0_.ReinterpretCast<uint16_t>(),
                uint64_t{128}, 8U, BinaryRepeatParams());
            PipeBarrier<PIPE_V>();
            const LocalTensor<uint32_t> mask = stage == 0U ? spreadMask0_ :
                stage == 1U ? spreadMask1_ : stage == 2U ? spreadMask2_ : spreadMask3_;
            And<uint16_t, true>(product.ReinterpretCast<uint16_t>(),
                product.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                uint64_t{128}, 8U, BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
            PipeBarrier<PIPE_V>();
        }
        auto high = product[4U * stride];
        Muls<int32_t, true>(temporary0_.ReinterpretCast<int32_t>(),
            high.ReinterpretCast<int32_t>(), 5, uint64_t{64}, 4U, UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        Add<int32_t, true>(temporary0_.ReinterpretCast<int32_t>(),
            temporary0_.ReinterpretCast<int32_t>(), product.ReinterpretCast<int32_t>(),
            uint64_t{64}, 4U, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        And<uint16_t, true>(product.ReinterpretCast<uint16_t>(),
            temporary0_.ReinterpretCast<uint16_t>(), spreadMask3_.ReinterpretCast<uint16_t>(),
            uint64_t{128}, 4U, BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        Muls<int32_t, true>(temporary0_.ReinterpretCast<int32_t>(),
            high.ReinterpretCast<int32_t>(), 130, uint64_t{64}, 4U, UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        And<uint16_t, true>(temporary0_.ReinterpretCast<uint16_t>(),
            temporary0_.ReinterpretCast<uint16_t>(), oddMask_.ReinterpretCast<uint16_t>(),
            uint64_t{128}, 4U, BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
        Or<uint16_t, true>(product.ReinterpretCast<uint16_t>(),
            product.ReinterpretCast<uint16_t>(), temporary0_.ReinterpretCast<uint16_t>(),
            uint64_t{128}, 4U, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        ShiftRight<uint32_t, true>(temporary0_, high, 30U, uint64_t{64}, 4U,
            UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        ShiftRight<uint32_t, true>(selected_, high, 25U, uint64_t{64}, 4U,
            UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
        Or<uint16_t, true>(temporary0_.ReinterpretCast<uint16_t>(),
            temporary0_.ReinterpretCast<uint16_t>(), selected_.ReinterpretCast<uint16_t>(),
            uint64_t{128}, 4U, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        auto upper = product[stride];
        And<uint16_t, true>(xorScratch_.ReinterpretCast<uint16_t>(),
            upper.ReinterpretCast<uint16_t>(), temporary0_.ReinterpretCast<uint16_t>(),
            uint64_t{128}, 3U, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        Or<uint16_t, true>(upper.ReinterpretCast<uint16_t>(),
            upper.ReinterpretCast<uint16_t>(), temporary0_.ReinterpretCast<uint16_t>(),
            uint64_t{128}, 3U, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        Sub<int16_t, true>(upper.ReinterpretCast<int16_t>(),
            upper.ReinterpretCast<int16_t>(), xorScratch_.ReinterpretCast<int16_t>(),
            uint64_t{128}, 3U, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        auto feedback = temporary0_[3U * count];
        Left(selected_, feedback, 2U, count);
        BitXor(feedback_, feedback, selected_, count);
        IntegerScale(temporary1_, feedback, 130, count);
        BitXor(feedback_, feedback_, temporary1_, count);
        BitXor(product, product, feedback_, count);
        Pack128<true>(output, product, count, stride);
    }

    __aicore__ inline uint64_t Spread32(uint32_t source)
    {
        uint64_t value = source;
        value = (value | (value << 16U)) & 0x0000ffff0000ffffULL;
        value = (value | (value << 8U)) & 0x00ff00ff00ff00ffULL;
        value = (value | (value << 4U)) & 0x0f0f0f0f0f0f0f0fULL;
        value = (value | (value << 2U)) & 0x3333333333333333ULL;
        return (value | (value << 1U)) & 0x5555555555555555ULL;
    }

    __aicore__ inline void ScalarSquare128(
        uint64_t low, uint64_t high, uint64_t& outputLow, uint64_t& outputHigh)
    {
        const uint64_t product0 = Spread32(static_cast<uint32_t>(low));
        const uint64_t product1 = Spread32(static_cast<uint32_t>(low >> 32U));
        const uint64_t product2 = Spread32(static_cast<uint32_t>(high));
        const uint64_t product3 = Spread32(static_cast<uint32_t>(high >> 32U));
        outputLow = product0 ^ product2 ^ (product2 << 1U) ^
                    (product2 << 2U) ^ (product2 << 7U);
        outputHigh = product1 ^ product3 ^ (product3 << 1U) ^
                     (product3 << 2U) ^ (product3 << 7U) ^
                     (product2 >> 63U) ^ (product2 >> 62U) ^ (product2 >> 57U);
        const uint64_t overflow = (product3 >> 63U) ^ (product3 >> 62U) ^ (product3 >> 57U);
        outputLow ^= overflow ^ (overflow << 1U) ^ (overflow << 2U) ^ (overflow << 7U);
    }

    __aicore__ static inline uint64_t ScalarClmul32(uint32_t first, uint32_t second)
    {
        const uint64_t first0 = first & 0x11111111U;
        const uint64_t first1 = first & 0x22222222U;
        const uint64_t first2 = first & 0x44444444U;
        const uint64_t first3 = first & 0x88888888U;
        const uint64_t second0 = second & 0x11111111U;
        const uint64_t second1 = second & 0x22222222U;
        const uint64_t second2 = second & 0x44444444U;
        const uint64_t second3 = second & 0x88888888U;
        const uint64_t lower = (first0 * second0 ^ first1 * second3 ^
            first2 * second2 ^ first3 * second1) & 0x1111111111111111ULL;
        const uint64_t middle0 = (first0 * second1 ^ first1 * second0 ^
            first2 * second3 ^ first3 * second2) & 0x2222222222222222ULL;
        const uint64_t middle1 = (first0 * second2 ^ first1 * second1 ^
            first2 * second0 ^ first3 * second3) & 0x4444444444444444ULL;
        const uint64_t upper = (first0 * second3 ^ first1 * second2 ^
            first2 * second1 ^ first3 * second0) & 0x8888888888888888ULL;
        return lower | middle0 | middle1 | upper;
    }

    __aicore__ static inline void ScalarClmul64(
        uint64_t first, uint64_t second, uint64_t& outputLow, uint64_t& outputHigh)
    {
        const uint32_t firstLow = static_cast<uint32_t>(first);
        const uint32_t firstHigh = static_cast<uint32_t>(first >> 32U);
        const uint32_t secondLow = static_cast<uint32_t>(second);
        const uint32_t secondHigh = static_cast<uint32_t>(second >> 32U);
        const uint64_t lower = ScalarClmul32(firstLow, secondLow);
        const uint64_t upper = ScalarClmul32(firstHigh, secondHigh);
        const uint64_t middle = ScalarClmul32(firstLow ^ firstHigh, secondLow ^ secondHigh) ^
            lower ^ upper;
        outputLow = lower ^ (middle << 32U);
        outputHigh = upper ^ (middle >> 32U);
    }

    __aicore__ static inline void ScalarMultiply128(
        uint64_t low, uint64_t high, uint64_t otherLow, uint64_t otherHigh,
        uint64_t& outputLow, uint64_t& outputHigh)
    {
        uint64_t product0 = 0ULL;
        uint64_t product1 = 0ULL;
        uint64_t product2 = 0ULL;
        uint64_t product3 = 0ULL;
        uint64_t middleLow = 0ULL;
        uint64_t middleHigh = 0ULL;
        ScalarClmul64(low, otherLow, product0, product1);
        ScalarClmul64(high, otherHigh, product2, product3);
        ScalarClmul64(low ^ high, otherLow ^ otherHigh, middleLow, middleHigh);
        ReduceScalarProduct128(product0, product1, product2, product3, middleLow, middleHigh,
            outputLow, outputHigh);
    }

    __aicore__ static inline void ReduceScalarProduct128(uint64_t product0, uint64_t product1,
        uint64_t product2, uint64_t product3, uint64_t middleLow, uint64_t middleHigh,
        uint64_t& outputLow, uint64_t& outputHigh)
    {
        middleLow ^= product0 ^ product2;
        middleHigh ^= product1 ^ product3;
        product1 ^= middleLow;
        product2 ^= middleHigh;
        outputLow = product0 ^ product2 ^ (product2 << 1U) ^
            (product2 << 2U) ^ (product2 << 7U);
        outputHigh = product1 ^ product3 ^ (product3 << 1U) ^
            (product3 << 2U) ^ (product3 << 7U) ^
            (product2 >> 63U) ^ (product2 >> 62U) ^ (product2 >> 57U);
        const uint64_t overflow = (product3 >> 63U) ^ (product3 >> 62U) ^ (product3 >> 57U);
        outputLow ^= overflow ^ (overflow << 1U) ^ (overflow << 2U) ^ (overflow << 7U);
    }

    __aicore__ inline void ComputeSmall(
        LocalTensor<uint8_t> input, LocalTensor<uint8_t> output, uint32_t count)
    {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        if constexpr (FieldBits == 8U) {
            for (uint32_t row = 0; row < count; ++row) {
                const uint32_t left = input.GetValue(row);
                const uint32_t right = Square ? left : input.GetValue(inputBytes_ + row);
                output.SetValue(row, MultiplyScalarByte(left, right));
            }
        } else {
            auto words = input.ReinterpretCast<uint64_t>();
            auto result = output.ReinterpretCast<uint64_t>();
            for (uint32_t row = 0; row < count; ++row) {
                uint64_t low = 0ULL;
                uint64_t high = 0ULL;
                if constexpr (Square) {
                    ScalarSquare128(words.GetValue(row * 2U), words.GetValue(row * 2U + 1U),
                                    low, high);
                } else {
                    ScalarMultiply128(
                        words.GetValue(row * 2U), words.GetValue(row * 2U + 1U),
                        words.GetValue(inputBytes_ / sizeof(uint64_t) + row * 2U),
                        words.GetValue(inputBytes_ / sizeof(uint64_t) + row * 2U + 1U),
                        low, high);
                }
                result.SetValue(row * 2U, low);
                result.SetValue(row * 2U + 1U, high);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto input = inputQueue_.DeQue<uint8_t>();
        auto output = outputQueue_.AllocTensor<uint8_t>();
        if constexpr (Small) {
            ComputeSmall(input, output, count);
            outputQueue_.EnQue(output);
            inputQueue_.FreeTensor(input);
            return;
        }
        auto source = input.ReinterpretCast<uint32_t>();
        auto destination = output.ReinterpretCast<uint32_t>();
        constexpr uint32_t vectorRows = FieldBits == 8U ? 256U : 64U;
        constexpr uint32_t rowBytes = FieldBits / 8U;
        const uint32_t roundedRows = (count + vectorRows - 1U) / vectorRows * vectorRows;
        ClearVectorTail<!Square>(input, count * rowBytes, roundedRows * rowBytes, inputBytes_);
        if constexpr (FieldBits == 8U) {
            uint32_t words = capacity_;
            const uint32_t needed = (count + 3U) / 4U;
            if (needed < words) {
                words = ((needed + 63U) / 64U) * 64U;
            }
            if constexpr (Square) {
                Square8(source, destination, words);
            } else {
                Multiply8(source, source[inputBytes_ / sizeof(uint32_t)], destination, words);
            }
        } else {
            if constexpr (Square) {
                Square128(source, destination, count);
            } else {
                const uint32_t savedRows = tileRows_;
                tileRows_ = ((count + 63U) / 64U) * 64U;
                Multiply128(source, destination, count);
                tileRows_ = savedRows;
            }
        }
        outputQueue_.EnQue(output);
        inputQueue_.FreeTensor(input);
    }

    std::conditional_t<UseQueuePipe, TPipe, NoQueuePipe> pipe_;
    TQue<QuePosition::VECIN, 2> inputQueue_;
    TQue<QuePosition::VECOUT, 2> outputQueue_;
    LocalTensor<uint8_t> rawBuffer_;
    TBuf<QuePosition::VECCALC> workBuffer_;
    TBuf<QuePosition::VECCALC> ioBuffer_;
    TBuf<QuePosition::VECCALC> tableBuffer_;
    TBuf<QuePosition::VECCALC> reductionBuffer_;
    TBuf<QuePosition::VECCALC> valueBuffer_;
    GlobalTensor<uint8_t> aGlobal_;
    GlobalTensor<uint8_t> bGlobal_;
    GlobalTensor<uint8_t> cGlobal_;
    LocalTensor<uint32_t> constant_;
    LocalTensor<uint32_t> leafScratch_;
    LocalTensor<uint32_t> treeShift_;
    LocalTensor<uint32_t> treeWord_;
    LocalTensor<uint32_t> spreadMask0_;
    LocalTensor<uint32_t> spreadMask1_;
    LocalTensor<uint32_t> spreadMask2_;
    LocalTensor<uint32_t> spreadMask3_;
    LocalTensor<uint32_t> oddMask_;
    LocalTensor<uint32_t> xorScratch_;
    LocalTensor<uint32_t> xorUnion_;
    LocalTensor<uint32_t> temporary0_;
    LocalTensor<uint32_t> temporary1_;
    LocalTensor<uint32_t> feedback_;
    LocalTensor<uint32_t> selected_;
    LocalTensor<uint32_t> indices_;
    LocalTensor<uint32_t> table_;
    LocalTensor<uint32_t> correctionTable_;
    LocalTensor<uint32_t> values_;
    LocalTensor<uint32_t> reduction_;
    LocalTensor<uint32_t> byteOnes_;
    LocalTensor<uint32_t> byteLowMask_;
    uint32_t tileRows_ = 0;
    uint32_t inputBytes_ = 0;
    uint32_t capacity_ = 0;
    uint32_t maskRows_ = 0;
    bool useSquareTable_ = false;
    bool useMulReductionTable_ = false;
    uint32_t mulBatch_ = 3U;
    uint32_t tileShift_ = 0;
    uint32_t begin_ = 0;
    uint32_t end_ = 0;
};

template <uint32_t Count>
__aicore__ inline void ProcessShortSpan(GM_ADDR first, GM_ADDR second, GM_ADDR destination, uint32_t begin)
{
    constexpr uint32_t count = Count;
    constexpr uint32_t tileRows = (Count + 1U) & ~1U;
    const uint32_t inputBytes = tileRows * 16U;
    const uint64_t offset = static_cast<uint64_t>(begin) * 16U;
    GlobalTensor<uint8_t> firstGlobal;
    GlobalTensor<uint8_t> secondGlobal;
    GlobalTensor<uint8_t> outputGlobal;
    firstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
    secondGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
    outputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(destination));
    LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, 3U * inputBytes);
    auto output = storage[2U * inputBytes];
    DataCopyExtParams parameters{1, count * 16U, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
    DataCopyPad(storage, firstGlobal[offset], parameters, padding);
    DataCopyPad(storage[inputBytes], secondGlobal[offset], parameters, padding);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    if constexpr (Count == 4U) {
        Gf2kMulSquare<128U, false, true>::MultiplyStagedShortBatch<true>(storage, output, inputBytes, count);
    } else if constexpr (Count == 3U) {
        Gf2kMulSquare<128U, false, true>::MultiplyThreeRows<true>(storage, output, inputBytes);
    } else {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        auto words = storage.ReinterpretCast<uint64_t>();
        auto result = output.ReinterpretCast<uint64_t>();
        const uint32_t otherOffset = inputBytes / sizeof(uint64_t);
#pragma unroll
        for (uint32_t row = 0; row < count; ++row) {
            uint64_t low = 0ULL;
            uint64_t high = 0ULL;
            Gf2kMulSquare<128U, false, true>::MultiplyScalar128(
                words.GetValue(row * 2U), words.GetValue(row * 2U + 1U),
                words.GetValue(otherOffset + row * 2U),
                words.GetValue(otherOffset + row * 2U + 1U),
                low, high);
            result.SetValue(row * 2U, low);
            result.SetValue(row * 2U + 1U, high);
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    DataCopyPad(outputGlobal[offset], output, parameters);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

template <uint32_t Rows, bool UsePackedMultiply = true>
__aicore__ inline void ProcessSmallRows(
    GM_ADDR first, GM_ADDR second, GM_ADDR destination, uint32_t rows = Rows)
{
    const uint32_t block = GetBlockIdx();
    if constexpr (Rows != 0U && UsePackedMultiply) {
        constexpr auto plan = WeightedShortPlanFor<Rows>::value;
        constexpr uint32_t endFour = plan.four;
        constexpr uint32_t endThree = endFour + plan.three;
        constexpr uint32_t endTwo = endThree + plan.two;
        if constexpr (plan.four != 0U) {
            if (block < endFour) {
                ProcessShortSpan<4U>(first, second, destination, 4U * block);
                return;
            }
        }
        if constexpr (plan.three != 0U) {
            if (block < endThree) {
                ProcessShortSpan<3U>(first, second, destination, endFour + 3U * block);
                return;
            }
        }
        if constexpr (plan.two != 0U) {
            if (block < endTwo) {
                ProcessShortSpan<2U>(first, second, destination, endFour + endThree + 2U * block);
                return;
            }
        }
        if constexpr (plan.one != 0U) {
            ProcessShortSpan<1U>(first, second, destination, endFour + endThree + endTwo + block);
        }
        return;
    }
    uint32_t begin, count, tileRows;
    if constexpr (Rows == 0U) {
        const uint32_t blocks = GetBlockNum();
        const uint32_t base = rows / blocks;
        const uint32_t extra = rows % blocks;
        begin = block * base + (block < extra ? block : extra);
        count = base + (block < extra ? 1U : 0U);
        tileRows = (base + (extra != 0U ? 1U : 0U) + 1U) & ~1U;
    } else {
        constexpr auto plan = WeightedShortPlanFor<Rows>::value;
        constexpr uint32_t endFour = plan.four;
        constexpr uint32_t endThree = endFour + plan.three;
        constexpr uint32_t endTwo = endThree + plan.two;
        begin = block + (block < endFour ? block : endFour) +
            (block < endThree ? block : endThree) + (block < endTwo ? block : endTwo);
        count = 1U + (block < endFour) + (block < endThree) + (block < endTwo);
        tileRows = endThree != 0U ? 4U : 2U;
    }
    const uint32_t inputBytes = tileRows * 16U;
    const uint64_t offset = static_cast<uint64_t>(begin) * 16U;
    GlobalTensor<uint8_t> firstGlobal;
    GlobalTensor<uint8_t> secondGlobal;
    GlobalTensor<uint8_t> outputGlobal;
    firstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
    secondGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(second));
    outputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(destination));
    LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, 3U * inputBytes);
    auto output = storage[2U * inputBytes];
    DataCopyExtParams parameters{1, count * 16U, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
    DataCopyPad(storage, firstGlobal[offset], parameters, padding);
    DataCopyPad(storage[inputBytes], secondGlobal[offset], parameters, padding);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    if (UsePackedMultiply && count == 4U) {
        Gf2kMulSquare<128U, false, true>::MultiplyStagedShortBatch<true>(storage, output, inputBytes, count);
    } else if (UsePackedMultiply && count == 3U) {
        Gf2kMulSquare<128U, false, true>::MultiplyThreeRows<true>(storage, output, inputBytes);
    } else {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        auto words = storage.ReinterpretCast<uint64_t>();
        auto result = output.ReinterpretCast<uint64_t>();
        const uint32_t otherOffset = inputBytes / sizeof(uint64_t);
        for (uint32_t row = 0; row < count; ++row) {
            uint64_t low = 0ULL;
            uint64_t high = 0ULL;
            Gf2kMulSquare<128U, false, true>::MultiplyScalar128(
                words.GetValue(row * 2U), words.GetValue(row * 2U + 1U),
                words.GetValue(otherOffset + row * 2U),
                words.GetValue(otherOffset + row * 2U + 1U),
                low, high);
            result.SetValue(row * 2U, low);
            result.SetValue(row * 2U + 1U, high);
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    DataCopyPad(outputGlobal[offset], output, parameters);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

}

#endif
