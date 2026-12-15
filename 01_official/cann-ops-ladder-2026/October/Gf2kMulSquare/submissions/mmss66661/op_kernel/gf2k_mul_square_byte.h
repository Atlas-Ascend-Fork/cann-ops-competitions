#ifndef GF2K_MUL_SQUARE_BYTE_H
#define GF2K_MUL_SQUARE_BYTE_H

#include "kernel_operator.h"
#include "gf2k_mul_square_tiling_data.h"
#include "gf2k_mul_square_tail.h"

namespace NsGf2kMulSquare {

using namespace AscendC;

// Double-buffered GF(2^8) multiplication with a managed UB buffer.
class Gf2kByteMulPipeline {
public:
    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR c, const Gf2kMulSquareTilingData* tiling)
    {
        tileRows_ = static_cast<uint32_t>(tiling->ubFactor);
        inputBytes_ = tileRows_;
        capacity_ = tileRows_ / 4U;
        const uint32_t rowAlignment = 256U / 8U;
        const uint32_t groups = (tiling->rowCount + rowAlignment - 1U) / rowAlignment;
        const uint32_t block = GetBlockIdx();
        const uint32_t base = groups / tiling->blockCount;
        const uint32_t extra = groups % tiling->blockCount;
        begin_ = (block * base + (block < extra ? block : extra)) * rowAlignment;
        const uint32_t limit = begin_ + (base + (block < extra ? 1U : 0U)) * rowAlignment;
        end_ = limit < tiling->rowCount ? limit : tiling->rowCount;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        // Two input tiles and two output slots share one arena.
        pipe_.InitBuffer(ioBuffer_, 7U * inputBytes_);
        pipe_.InitBuffer(workBuffer_,
            (4U * capacity_) * sizeof(uint32_t) + kDirectByteMultiplyMaskBytes);
        auto work = workBuffer_.Get<uint32_t>();
        temporary1_ = work;
        xorScratch_ = work[2U * capacity_];
        auto masks = work[4U * capacity_];
        byteOnes_ = masks;
        byteLowMask_ = masks[64U];
        byteHighMask_ = masks[128U];
        byteNibbleMask_ = masks[192U];
    }

    __aicore__ inline void Process()
    {
        auto io = ioBuffer_.Get<uint8_t>();
        const uint32_t second = begin_ + tileRows_;
        CopyByteTile(io, begin_, TileCount(begin_), EVENT_ID0);
        if (second < end_) {
            CopyByteTile(io[2U * inputBytes_], second, TileCount(second), EVENT_ID1);
        }
        InitMasks();
        for (uint32_t row = begin_, tile = 0U; row < end_; row += tileRows_, ++tile) {
            const uint32_t count = TileCount(row);
            const uint32_t rows = ((count + 255U) / 256U) * 256U;
            const bool highFirst = (tile & 1U) != 0U;
            const int32_t event = highFirst ? EVENT_ID1 : EVENT_ID0;
            auto input = io[(highFirst ? 2U : 0U) * inputBytes_];

            // The two output slots are separated by a shared high accumulator.
            // Position each pair using the active vector length, including tails.
            auto pair = io[(highFirst ? 6U : 5U) * inputBytes_ - rows];
            auto output = highFirst ? pair[rows] : pair;
            WaitFlag<HardEvent::MTE2_V>(event);
            if (tile >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(event);
            }
            ClearVectorTail<true>(input, count, rows, inputBytes_);
            if (highFirst) {
                Multiply8Horner<true>(input.ReinterpretCast<uint32_t>(),
                    input[inputBytes_].ReinterpretCast<uint32_t>(),
                    pair.ReinterpretCast<uint32_t>(), rows / 4U);
            } else {
                Multiply8Horner<false>(input.ReinterpretCast<uint32_t>(),
                    input[inputBytes_].ReinterpretCast<uint32_t>(),
                    pair.ReinterpretCast<uint32_t>(), rows / 4U);
            }
            const uint32_t next = row + 2U * tileRows_;
            if (next < end_) {
                SetFlag<HardEvent::V_MTE2>(event);
            }
            SetFlag<HardEvent::V_MTE3>(event);
            WaitFlag<HardEvent::V_MTE3>(event);
            DataCopyExtParams parameters{1, count, 0, 0, 0};
            DataCopyPad(cGlobal_[row], output, parameters);
            SetFlag<HardEvent::MTE3_V>(event);
            if (next < end_) {
                WaitFlag<HardEvent::V_MTE2>(event);
                CopyByteTile(input, next, TileCount(next), event);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (second < end_) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

private:
    // The masks are only needed by the multiply.  Filling them after the two
    // input copies have been issued lets the UB writes overlap the global
    // memory latency of the first tile instead of delaying it.
    __aicore__ inline void InitMasks()
    {
        Fill(byteOnes_, 0x01010101U, 64U);
        Fill(byteLowMask_, 0xfefefefeU, 64U);
        Fill(byteHighMask_, 0xf0f0f0f0U, 64U);
        Fill(byteNibbleMask_, 0x0f0f0f0fU, 64U);
    }

    __aicore__ inline uint32_t TileCount(uint32_t row) const
    {
        const uint32_t remaining = end_ - row;
        return remaining < tileRows_ ? remaining : tileRows_;
    }

    __aicore__ inline void Fill(
        LocalTensor<uint32_t> destination, uint32_t value, uint32_t count)
    {
        Duplicate<int32_t, true>(destination.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(value), uint64_t{64},
            static_cast<uint8_t>(count / 64U), 1U, 8U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void IntegerScale(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        int32_t value, uint32_t count)
    {
        Muls<int32_t, true>(destination.ReinterpretCast<int32_t>(),
            source.ReinterpretCast<int32_t>(), value, uint64_t{64},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyByteTile(
        LocalTensor<uint8_t> input, uint32_t row, uint32_t count, int32_t event)
    {
        DataCopyExtParams parameters{1, count, 0, 0, 0};
        const auto padding = ZeroDmaPadding(count);
        DataCopyPad(input, aGlobal_[row], parameters, padding);
        DataCopyPad(input[inputBytes_], bGlobal_[row], parameters, padding);
        SetFlag<HardEvent::MTE2_V>(event);
    }

    // The XOR of two words costs three instructions on this platform: there is
    // no bitwise XOR, so the difference of the union and the intersection is
    // used.  The subtraction runs on 16 bit lanes, which is exact here because
    // every byte of the union holds the matching byte of the intersection.
    template <bool Synchronize = true>
    __aicore__ inline void BitAnd(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        And<uint16_t, true>(destination.ReinterpretCast<uint16_t>(),
            left.ReinterpretCast<uint16_t>(), right.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void BitAndBroadcast(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        LocalTensor<uint32_t> mask, uint32_t count)
    {
        And<uint16_t, true>(destination.ReinterpretCast<uint16_t>(),
            source.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U),
            BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitOr(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        Or<uint16_t, true>(destination.ReinterpretCast<uint16_t>(),
            left.ReinterpretCast<uint16_t>(), right.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void BitXor(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        BitAnd<true>(xorScratch_, left, right, count);
        BitOr(destination, left, right, count);
        Sub<int16_t, true>(destination.ReinterpretCast<int16_t>(),
            destination.ReinterpretCast<int16_t>(), xorScratch_.ReinterpretCast<int16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    template <bool Synchronize = true>
    __aicore__ inline void Left(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        ShiftLeft<uint32_t, true>(destination, source, shift, uint64_t{64},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Synchronize = true>
    __aicore__ inline void Right(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        ShiftRight<uint32_t, true>(destination, source, shift, uint64_t{64},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ShiftByteNibble(
        LocalTensor<uint32_t> value, LocalTensor<uint32_t> scratch, uint32_t count)
    {
        // The AES feedback polynomial is (1 + x) * (1 + x^3) over GF(2).
        // The four spilled bits times that polynomial fit within one byte.
        Right(temporary1_, value, 4U, count);
        BitAndBroadcast(temporary1_, temporary1_, byteNibbleMask_, count);
        Left(scratch, temporary1_, 3U, count);
        BitXor(temporary1_, temporary1_, scratch, count);
        Left(scratch, temporary1_, 1U, count);
        BitXor(temporary1_, temporary1_, scratch, count);
        Left(value, value, 4U, count);
        BitAndBroadcast(value, value, byteHighMask_, count);
        BitXor(value, value, temporary1_, count);
    }

    template <bool HighFirst>
    __aicore__ inline void SelectByteProductPair(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> multiplicand,
        LocalTensor<uint32_t> multiplier, uint32_t bit, uint32_t count)
    {
        auto low = HighFirst ? temporary1_[count] : temporary1_;
        auto high = HighFirst ? temporary1_ : temporary1_[count];
        if (bit == 0U) {
            BitOr<false>(low, multiplier, multiplier, count);
        } else {
            Right<false>(low, multiplier, bit, count);
        }
        Right(high, multiplier, bit + 4U, count);
        BitAndBroadcast(temporary1_, temporary1_, byteOnes_, 2U * count);
        IntegerScale(temporary1_, temporary1_, 255, 2U * count);
        BitAnd<false>(destination, multiplicand, temporary1_, count);
        BitAnd(destination[count], multiplicand, temporary1_[count], count);
    }

    // Horner evaluation of the GF(2^8) product. The multiplier contributes one
    // nibble of the multiplicand per step, so the reduction happens once at the
    // end instead of after every bit.
    template <bool HighFirst>
    __aicore__ inline void Multiply8Horner(
        LocalTensor<uint32_t> source, LocalTensor<uint32_t> other,
        LocalTensor<uint32_t> output, uint32_t count)
    {
        // The accumulation and selection buffers have a low and high half.
        SelectByteProductPair<HighFirst>(output, source, other, 0U, count);
#pragma unroll 3
        for (uint32_t bit = 1U; bit < 4U; ++bit) {
            Right(temporary1_, source, 7U, count);
            BitAndBroadcast(temporary1_, temporary1_, byteOnes_, count);
            IntegerScale(temporary1_, temporary1_, 27, count);
            Left(source, source, 1U, count);
            BitAndBroadcast(source, source, byteLowMask_, count);
            BitXor(source, source, temporary1_, count);
            SelectByteProductPair<HighFirst>(temporary1_, source, other, bit, count);
            BitXor(output, output, temporary1_, 2U * count);
        }
        auto high = HighFirst ? output : output[count];
        auto low = HighFirst ? output[count] : output;
        ShiftByteNibble(high, source, count);
        BitXor(low, low, high, count);
    }

private:
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> ioBuffer_;
    TBuf<QuePosition::VECCALC> workBuffer_;
    GlobalTensor<uint8_t> aGlobal_;
    GlobalTensor<uint8_t> bGlobal_;
    GlobalTensor<uint8_t> cGlobal_;
    LocalTensor<uint32_t> temporary1_;
    LocalTensor<uint32_t> xorScratch_;
    LocalTensor<uint32_t> byteOnes_;
    LocalTensor<uint32_t> byteLowMask_;
    LocalTensor<uint32_t> byteHighMask_;
    LocalTensor<uint32_t> byteNibbleMask_;
    uint32_t tileRows_ = 0;
    uint32_t inputBytes_ = 0;
    uint32_t capacity_ = 0;
    uint32_t begin_ = 0;
    uint32_t end_ = 0;
};

}  // namespace NsGf2kMulSquare

#endif
