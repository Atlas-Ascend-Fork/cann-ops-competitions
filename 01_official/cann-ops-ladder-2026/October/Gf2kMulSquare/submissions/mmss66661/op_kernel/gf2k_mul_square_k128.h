#ifndef GF2K_MUL_SQUARE_K128_H
#define GF2K_MUL_SQUARE_K128_H

// The GF(2^128) paths of the operator: the Karatsuba multiply, the dense
// square and the transposes they share.

#include "kernel_operator.h"

namespace NsGf2kMulSquare {

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Unpack128(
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

template <uint32_t FieldBits, bool Square, bool Small>
template <bool HalfRows>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Pack128(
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
    TransDataTo5HD<uint32_t>(destinationList, sourceList,
        TransDataTo5HDParams{false, false, static_cast<uint8_t>(count / 32U), 16U, 4U});
    PipeBarrier<PIPE_V>();
}

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::UnpackMultiply128(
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

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::UnpackSquare128(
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

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Square128Base(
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

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Square128Table(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, uint32_t count)
{
    count = ((count + 63U) / 64U) * 64U;
    if (count > tileRows_) {
        count = tileRows_;
    }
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
    Cast(converted, dense.ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, 16U * count);
    PipeBarrier<PIPE_V>();
    Cast(product.ReinterpretCast<int16_t>(), converted, RoundMode::CAST_RINT, 16U * count);
    PipeBarrier<PIPE_V>();
    Left(temporary0_, product, 4U, 8U * count);
    BitOr(product, product, temporary0_, 8U * count);
    BitAndBroadcast(product, product, spreadMask1_, 8U * count);
    Left(temporary0_, product, 2U, 8U * count);
    BitOr(product, product, temporary0_, 8U * count);
    BitAndBroadcast(product, product, spreadMask2_, 8U * count);
    // Each nibble now holds two bits. Adding two moves the upper bit into bit 2.
    auto halfwords = product.ReinterpretCast<int16_t>();
    Adds<int16_t, true>(halfwords, halfwords, int16_t{0x2222}, uint64_t{128},
        static_cast<uint8_t>(8U * count / 64U), UnaryRepeatParams());
    PipeBarrier<PIPE_V>();
    BitAndBroadcast(product, product, spreadMask3_, 8U * count);

    auto high = product[4U * stride];
    IntegerScale(temporary0_, high, 5, 4U * count);
    IntegerAdd(temporary0_, temporary0_, product, 4U * count);
    // The lowest even digit lacks the within-word x^2 term. Its carry fits
    // in that base-four digit. The x^7 spill fits below the first shifted odd digit.
    Right(selected_, high, 30U, 3U * count);
    IntegerAdd(temporary0_[stride], temporary0_[stride], selected_, 3U * count);
    BitAndBroadcast(product, temporary0_, spreadMask3_, 4U * count);
    IntegerScale(temporary0_, high, 130, 4U * count);
    Right(selected_, high, 25U, 3U * count);
    IntegerAdd(temporary0_[stride], temporary0_[stride], selected_, 3U * count);
    BitAndBroadcast(temporary0_, temporary0_, oddMask_, 4U * count);
    BitOr(product, product, temporary0_, 4U * count);
    Right(feedback_, product[7U * stride], 24U, count);
    And<uint16_t, true>(feedback_.ReinterpretCast<uint16_t>(),
        feedback_.ReinterpretCast<uint16_t>(), oddMask_[64U].ReinterpretCast<uint16_t>(),
        uint64_t{128}, static_cast<uint8_t>(count / 64U),
        BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
    PipeBarrier<PIPE_V>();
    Gather(selected_, correctionTable_, feedback_, 0U, count);
    BitXor(product, product, selected_, count);
    Pack128(output, product, count, stride);
}

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Square128SmallVector(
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

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Multiply128(
        LocalTensor<uint32_t> input, LocalTensor<uint32_t> output, uint32_t count)
{
    count = tileRows_;
    UnpackMultiply128(input, input[inputBytes_ / sizeof(uint32_t)], count);
    SetMaskNorm();
    SetVectorMask<uint16_t>(uint64_t{128});
    Transform(9U, 0U, 18U, 2U, count);
    Transform(12U, 3U, 21U, 2U, count);
    Transform(6U, 0U, 3U, 2U, count);
    Transform(24U, 18U, 21U, 2U, count);
    Transform(15U, 6U, 24U, 2U, count);
    Transform(0U + 2U, 0U, 0U + 1U, 1U, count);
    Transform(18U + 2U, 18U, 18U + 1U, 1U, count);
    Transform(9U + 2U, 0U + 2U, 18U + 2U, 1U, count);
    Transform(0U + 5U, 0U + 3U, 0U + 4U, 1U, count);
    Transform(18U + 5U, 18U + 3U, 18U + 4U, 1U, count);
    Transform(9U + 5U, 0U + 5U, 18U + 5U, 1U, count);
    Transform(0U + 8U, 0U + 2U, 0U + 5U, 1U, count);
    Transform(18U + 8U, 18U + 2U, 18U + 5U, 1U, count);
    Transform(9U + 8U, 0U + 8U, 18U + 8U, 1U, count);
#pragma unroll 1
    for (uint32_t leaf = 0; leaf < 27U; leaf += mulBatch_) {
        const uint32_t batchRows = mulBatch_ * count;
        if (mulBatch_ == 3U) {
            Clmul16Reuse(Term(leaf), batchRows);
        } else {
            auto wideWork = workBuffer_.Get<uint32_t>()[4U * mulBatch_ * (capacity_ - tileRows_)];
            auto first = wideWork[10U * batchRows];
            auto second = wideWork[11U * batchRows];
            BitAndClass(first, Term(leaf), 3U, batchRows);
            Right(second, Term(leaf), 16U, batchRows);
            Clmul16Wide(first, second, Term(leaf), batchRows);
        }
    }
    if (mulBatch_ == 3U) {
        treeShift_ = leafScratch_;
        treeWord_ = workBuffer_.Get<uint32_t>()[6U * maskRows_ + 11U * capacity_];
    } else {
        treeShift_ = workBuffer_.Get<uint32_t>()[(4U * mulBatch_ + 12U) * capacity_];
        treeWord_ = workBuffer_.Get<uint32_t>()[(4U * mulBatch_ + 21U) * capacity_];
    }
    Interpolate(count);
    auto product = values_;
    auto high = product[4U * count];
    BitXor(product, product, high, 4U * count);
    for (uint32_t term = 0; term < 3U; ++term) {
        const uint32_t shift = term == 0U ? 1U : (term == 1U ? 2U : 7U);
        Left(temporary0_, high, shift, 4U * count);
        BitXor(product, product, temporary0_, 4U * count);
        Right(temporary0_, high, 32U - shift, 3U * count);
        BitXor(product[count], product[count], temporary0_, 3U * count);
    }
    if (useMulReductionTable_) {
        Right(feedback_, product[7U * count], 25U, count);
        Left(feedback_, feedback_, 2U, count);
        Gather(selected_, reduction_, feedback_, 0U, count);
        PipeBarrier<PIPE_V>();
        // Restore the full halfword mask used by the remaining bit operations.
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        BitXor(product, product, selected_, count);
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

}  // namespace NsGf2kMulSquare

#endif
