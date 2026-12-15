#ifndef GF2K_MUL_SQUARE_K8_H
#define GF2K_MUL_SQUARE_K8_H

// The GF(2^8) paths of the operator: the byte multiply and the byte
// square.  They live in their own header so that the field width paths
// can be read and changed independently, the way the champion's kernel
// splits its paths.

#include "kernel_operator.h"

namespace NsGf2kMulSquare {

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Multiply8(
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

template <uint32_t FieldBits, bool Square, bool Small>
__aicore__ inline void NsGf2kMulSquare::Gf2kMulSquare<FieldBits, Square, Small>::Square8(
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

}  // namespace NsGf2kMulSquare

#endif
