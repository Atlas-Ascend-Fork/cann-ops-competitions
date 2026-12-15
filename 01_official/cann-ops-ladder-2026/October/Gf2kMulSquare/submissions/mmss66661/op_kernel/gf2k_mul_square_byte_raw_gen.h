#ifndef GF2K_MUL_SQUARE_BYTE_RAW_GEN_H
#define GF2K_MUL_SQUARE_BYTE_RAW_GEN_H

#include "kernel_operator.h"
#include "gf2k_mul_square_tiling_data.h"
#include "gf2k_mul_square_tail.h"

namespace NsGf2kMulSquare {

using namespace AscendC;

// Double-buffered GF(2^8) multiplication with length-limited DMA.
class Gf2kByteMulRaw {
public:
    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR c, const Gf2kMulSquareTilingData* tiling)
    {
        tileRows_ = static_cast<uint32_t>(tiling->ubFactor);
        inputBytes_ = tileRows_;
        const uint32_t rowAlignment = 256U / 8U;
        const uint32_t groups = (tiling->rowCount + rowAlignment - 1U) / rowAlignment;
        const uint32_t block = GetBlockIdx();
        const uint32_t base = groups / tiling->blockCount;
        const uint32_t extra = groups % tiling->blockCount;
        begin_ = (block * base + (block < extra ? block : extra)) * rowAlignment;
        const uint32_t limit = begin_ + (base + (block < extra ? 1U : 0U)) * rowAlignment;
        end_ = limit < tiling->rowCount ? limit : tiling->rowCount;
        singleTile_ = tileRows_ >= kByteMultiplySingleMinRows && end_ - begin_ <= tileRows_;
        InitBuffers(a, b, c);
    }

    __aicore__ __attribute__((always_inline)) inline void InitAligned(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        tileRows_ = kAlignedByteMultiplyTileRows;
        inputBytes_ = tileRows_;
        begin_ = GetBlockIdx() * tileRows_;
        InitBuffers(a, b, c);
    }

    __aicore__ __attribute__((always_inline)) inline void ProcessAligned()
    {
        auto input = rawIo_;
        auto output = rawIo_[4U * kAlignedByteMultiplyTileRows];
        DataCopy(input, aGlobal_[begin_], kAlignedByteMultiplyTileRows);
        DataCopy(input[kAlignedByteMultiplyTileRows], bGlobal_[begin_], kAlignedByteMultiplyTileRows);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        InitMasks();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Multiply8Horner<false>(input.ReinterpretCast<uint32_t>(),
            input[kAlignedByteMultiplyTileRows].ReinterpretCast<uint32_t>(),
            output.ReinterpretCast<uint32_t>(), kAlignedByteMultiplyTileRows / sizeof(uint32_t));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[begin_], output, kAlignedByteMultiplyTileRows);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        ResetMask();
    }

    template <uint32_t CoreRows>
    __aicore__ inline void ProcessUniform(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        constexpr uint32_t firstRows =
            (CoreRows / (2U * kByteVectorBytes) + 1U) * kByteVectorBytes;
        constexpr uint32_t secondRows = CoreRows - firstRows;
        static_assert(CoreRows % kByteVectorBytes == 0U && secondRows > 0U && secondRows <= firstRows);
        const uint32_t begin = GetBlockIdx() * CoreRows;
        inputBytes_ = firstRows;
        InitBuffers(a, b, c);

        auto first = rawIo_;
        auto second = rawIo_[2U * firstRows];
        auto firstPair = rawIo_[4U * firstRows];
        auto secondPair = rawIo_[6U * firstRows - secondRows];
        CopyByteTile(first, begin, firstRows, EVENT_ID0);
        InitMasks();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto source = first.ReinterpretCast<uint32_t>();
        auto pair = firstPair.ReinterpretCast<uint32_t>();
        constexpr uint32_t words = firstRows / sizeof(uint32_t);
        Accumulate8<false, true>(source, first[firstRows].ReinterpretCast<uint32_t>(),
            pair, words, second.ReinterpretCast<uint32_t>());
        // Retire the first tile's use of the second input region, then issue
        // its DMA alongside the first tile's modular reduction.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        CopyByteTile(second, begin + firstRows, secondRows, EVENT_ID1);
        Finish8<false>(source, pair, words);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[begin], firstPair, firstRows);

        // The second result starts beyond the first store's source range.
        // Its scratch may reuse the first tile's retired input planes.
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Multiply8Horner<true, true>(second.ReinterpretCast<uint32_t>(),
            second[firstRows].ReinterpretCast<uint32_t>(), secondPair.ReinterpretCast<uint32_t>(),
            secondRows / sizeof(uint32_t), first.ReinterpretCast<uint32_t>());
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(cGlobal_[begin + firstRows], secondPair[secondRows], secondRows);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        ResetMask();
    }

    template <uint32_t CoreRows, uint32_t TileRows>
    __aicore__ inline void ProcessRemainder(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rowCount)
    {
        begin_ = GetBlockIdx() * CoreRows;
        if (rowCount - begin_ == CoreRows) {
            ProcessUniform<CoreRows>(a, b, c);
            return;
        }
        end_ = rowCount;
        tileRows_ = TileRows;
        inputBytes_ = TileRows;
        InitBuffers(a, b, c);
        Process();
    }

    template <uint32_t FirstRows, uint32_t SecondRows, bool Partial = false, bool EarlyCopy = true,
        bool FoldInParallel = false>
    __aicore__ inline void ProcessPhasedStream(GM_ADDR a, GM_ADDR b, GM_ADDR c,
        uint32_t secondCount = SecondRows)
    {
        constexpr uint32_t firstRows = FirstRows;
        constexpr uint32_t secondRows = SecondRows;
        static_assert(firstRows >= secondRows && secondRows >= kByteVectorBytes);
        static_assert(firstRows % kByteVectorBytes == 0U && secondRows % kByteVectorBytes == 0U);
        constexpr uint32_t firstWords = firstRows / sizeof(uint32_t);
        constexpr uint32_t secondWords = secondRows / sizeof(uint32_t);
        const uint32_t begin = GetBlockIdx() * (firstRows + secondRows);
        BindGlobals(a, b, c);
        rawIo_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U,
            kBytePhasedArenaBytes<FirstRows, SecondRows>);
        auto first = rawIo_;
        auto second = rawIo_[2U * firstRows];
        auto firstPair = rawIo_[4U * firstRows];
        auto secondPair = rawIo_[5U * firstRows];
        // The masks follow the largest live layout and are shared by both tiles.
        constexpr uint32_t maskOffset = kBytePhasedWorkEnd<FirstRows, SecondRows>;
        BindMasks(rawIo_[maskOffset].ReinterpretCast<uint32_t>());
        // Keep the first work planes opposite the input bank group.
        BindWork(rawIo_[6U * firstRows + kByteVectorBytes].ReinterpretCast<uint32_t>(), firstWords);
        inputBytes_ = firstRows;
        CopyByteTile(first, begin, firstRows, EVENT_ID0);
        InitMasks();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto source = first.ReinterpretCast<uint32_t>();
        auto pair = firstPair.ReinterpretCast<uint32_t>();
        if constexpr (EarlyCopy) {
            AccumulateAndPrefetch(source, first[firstRows].ReinterpretCast<uint32_t>(), pair, firstWords,
                second, begin + firstRows, secondRows, secondCount);
        } else {
            Accumulate8<false, true, true>(source, first[firstRows].ReinterpretCast<uint32_t>(), pair,
                firstWords, second.ReinterpretCast<uint32_t>());
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            inputBytes_ = secondRows;
            CopyByteTile(second, begin + firstRows, secondCount, EVENT_ID1);
        }
        Finish8<false, true, FoldInParallel>(source, pair, firstWords);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[begin], firstPair, firstRows);

        // Only the first result remains live. The second pair begins in the
        // retired high accumulator, and its work planes use the smaller stride.
        BindWork(rawIo_[5U * firstRows + 2U * secondRows + kByteVectorBytes].ReinterpretCast<uint32_t>(), secondWords);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if constexpr (Partial) {
            if ((secondCount + 31U) / 32U * 32U < secondRows) {
                ClearVectorTail<true>(second, secondCount, secondRows, secondRows);
                SetMaskNorm();
                SetVectorMask<uint16_t>(uint64_t{128});
            }
        }
        Multiply8Horner<true, true, true, FoldInParallel>(second.ReinterpretCast<uint32_t>(),
            second[secondRows].ReinterpretCast<uint32_t>(), secondPair.ReinterpretCast<uint32_t>(),
            secondWords, source);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        auto result = secondPair[secondRows];
        if constexpr (Partial) {
            if ((secondCount & 31U) != 0U) {
                DataCopyExtParams parameters{1, secondCount, 0, 0, 0};
                DataCopyPad(cGlobal_[begin + firstRows], result, parameters);
            } else {
                DataCopy(cGlobal_[begin + firstRows], result, secondCount);
            }
        } else {
            DataCopy(cGlobal_[begin + firstRows], result, secondRows);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        ResetMask();
    }

    template <uint32_t FirstRows, uint32_t SecondRows>
    __aicore__ inline void ProcessPhasedFull(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        ProcessPhasedStream<FirstRows, SecondRows>(a, b, c);
    }

    template <uint32_t FirstRows, uint32_t SecondRows, bool EarlyCopy = true, bool FoldInParallel = false>
    __aicore__ inline void ProcessPhasedTail(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rows)
    {
        constexpr uint32_t span = FirstRows + SecondRows;
        begin_ = GetBlockIdx() * span;
        const uint32_t remaining = rows - begin_;
        if (remaining == span) {
            ProcessPhasedStream<FirstRows, SecondRows, false, EarlyCopy, FoldInParallel>(a, b, c);
            return;
        }
        // The last repeat is partial, but both tiles still occupy their full
        // vector layouts. Both DMA directions use the actual byte count.
        if (remaining > span - kByteVectorBytes) {
            ProcessPhasedStream<FirstRows, SecondRows, true, EarlyCopy, FoldInParallel>(a, b, c, remaining - FirstRows);
            return;
        }
        end_ = rows;
        tileRows_ = SecondRows;
        inputBytes_ = tileRows_;
        InitBuffers(a, b, c);
        Process();
    }

    template <uint32_t SpanRows>
    __aicore__ inline void ProcessCompactFoldTail(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rows)
    {
        begin_ = GetBlockIdx() * SpanRows;
        end_ = rows;
        const uint32_t tail = end_ - begin_;
        tileRows_ = (tail + kByteVectorBytes - 1U) / kByteVectorBytes * kByteVectorBytes;
        inputBytes_ = tileRows_;
        singleTile_ = true;
        InitBuffers(a, b, c);
        ProcessSingleTile();
    }

    __aicore__ inline void Process()
    {
        if (singleTile_) {
            ProcessSingleTile();
            return;
        }
        auto io = rawIo_;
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
            if ((count + 31U) / 32U * 32U < rows) {
                ClearVectorTail<true>(input, count, rows, inputBytes_);
                SetMaskNorm();
                SetVectorMask<uint16_t>(uint64_t{128});
            }
            auto source = input.ReinterpretCast<uint32_t>();
            auto multiplier = input[inputBytes_].ReinterpretCast<uint32_t>();
            auto accumulators = pair.ReinterpretCast<uint32_t>();
            if (tile != 0U && row + tileRows_ >= end_) {
                // The previous tile completed its vector reads. No later
                // prefetch can reuse its two input regions on this block.
                auto spare = io[(highFirst ? 0U : 2U) * inputBytes_].ReinterpretCast<uint32_t>();
                if (highFirst) {
                    Multiply8Horner<true, true>(source, multiplier, accumulators, rows / 4U, spare);
                } else {
                    Multiply8Horner<false, true>(source, multiplier, accumulators, rows / 4U, spare);
                }
            } else if (highFirst) {
                Multiply8Horner<true>(source, multiplier, accumulators, rows / 4U);
            } else {
                Multiply8Horner<false>(source, multiplier, accumulators, rows / 4U);
            }
            const uint32_t next = row + 2U * tileRows_;
            if (next < end_) {
                SetFlag<HardEvent::V_MTE2>(event);
            }
            SetFlag<HardEvent::V_MTE3>(event);
            WaitFlag<HardEvent::V_MTE3>(event);
            if ((count & 31U) == 0U) {
                DataCopy(cGlobal_[row], output, count);
            } else {
                DataCopyExtParams parameters{1, count, 0, 0, 0};
                DataCopyPad(cGlobal_[row], output, parameters);
            }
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
        ResetMask();
    }

private:
    __aicore__ inline void BindGlobals(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
    }

    __aicore__ inline void BindWork(LocalTensor<uint32_t> work, uint32_t words)
    {
        capacity_ = words;
        temporary1_ = work;
        xorScratch_ = work[2U * words];
    }

    __aicore__ inline void BindMasks(LocalTensor<uint32_t> masks)
    {
        byteOnes_ = masks;
        byteLowMask_ = masks[8U];
        byteHighMask_ = masks[16U];
        byteNibbleMask_ = masks[24U];
    }

    __aicore__ inline void InitBuffers(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        BindGlobals(a, b, c);
        const uint32_t dataBytes = (singleTile_ ? 4U : 7U) * inputBytes_;
        const uint32_t planeBytes = singleTile_
            ? (tileRows_ + kByteVectorBytes) / (2U * kByteVectorBytes) * kByteVectorBytes
            : inputBytes_;
        rawIo_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U,
            dataBytes + 4U * planeBytes + kByteRawBroadcastMaskBytes);
        auto work = rawIo_[dataBytes].ReinterpretCast<uint32_t>();
        BindWork(work, planeBytes / sizeof(uint32_t));
        BindMasks(work[4U * capacity_]);
    }

    // The masks are only needed by the multiply.  Filling them after the two
    // input copies have been issued lets the UB writes overlap the global
    // memory latency of the first tile instead of delaying it.
    __aicore__ inline void InitMasks()
    {
        SetMaskNorm();
        Fill(byteOnes_, int16_t{0x0101});
        Fill(byteLowMask_, static_cast<int16_t>(0xfefeU));
        Fill(byteHighMask_, static_cast<int16_t>(0xf0f0U));
        Fill(byteNibbleMask_, int16_t{0x0f0f});
        SetVectorMask<uint16_t>(uint64_t{128});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline uint32_t TileCount(uint32_t row) const
    {
        const uint32_t remaining = end_ - row;
        return remaining < tileRows_ ? remaining : tileRows_;
    }

    __aicore__ inline void Fill(LocalTensor<uint32_t> destination, int16_t value)
    {
        Duplicate<int16_t, true>(destination.ReinterpretCast<int16_t>(), value, uint64_t{16}, 1U, 1U, 8U);
    }

    template <bool Synchronize = true>
    __aicore__ inline void IntegerScale(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        int32_t value, uint32_t count)
    {
        // Both byte flags fit in one halfword. Scaling keeps the low 16 bits,
        // so 255 expands each flag independently and 27 forms AES feedback.
        Muls<int16_t, false>(destination.ReinterpretCast<int16_t>(),
            source.ReinterpretCast<int16_t>(), static_cast<int16_t>(value), uint64_t{128},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyByteTile(
        LocalTensor<uint8_t> input, uint32_t row, uint32_t count, int32_t event)
    {
        if ((count & 31U) == 0U) {
            DataCopy(input, aGlobal_[row], count);
            DataCopy(input[inputBytes_], bGlobal_[row], count);
        } else {
            DataCopyExtParams parameters{1, count, 0, 0, 0};
            const auto padding = ZeroDmaPadding(count);
            DataCopyPad(input, aGlobal_[row], parameters, padding);
            DataCopyPad(input[inputBytes_], bGlobal_[row], parameters, padding);
        }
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
        And<uint16_t, false>(destination.ReinterpretCast<uint16_t>(),
            left.ReinterpretCast<uint16_t>(), right.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitAndBroadcast(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        LocalTensor<uint32_t> mask, uint32_t count)
    {
        And<uint16_t, false>(destination.ReinterpretCast<uint16_t>(),
            source.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U),
            BinaryRepeatParams{1U, 1U, 0U, 8U, 8U, 0U});
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitOr(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        Or<uint16_t, false>(destination.ReinterpretCast<uint16_t>(),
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
        Sub<int16_t, false>(destination.ReinterpretCast<int16_t>(),
            destination.ReinterpretCast<int16_t>(), xorScratch_.ReinterpretCast<int16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BitXorSeparate(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, LocalTensor<uint32_t> either, uint32_t count)
    {
        BitAnd<false>(xorScratch_, left, right, count);
        BitOr(either, left, right, count);
        Sub<int16_t, false>(destination.ReinterpretCast<int16_t>(),
            either.ReinterpretCast<int16_t>(), xorScratch_.ReinterpretCast<int16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    // A single plane can use both scratch halves.
    __aicore__ inline void BitXorPlane(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        BitXorSeparate(destination, left, right, xorScratch_[capacity_], count);
    }

    template <bool Synchronize = true>
    __aicore__ inline void Left(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        ShiftLeft<uint16_t, false>(destination.ReinterpretCast<uint16_t>(),
            source.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(shift), uint64_t{128},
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
        ShiftRight<uint16_t, false>(destination.ReinterpretCast<uint16_t>(),
            source.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(shift), uint64_t{128},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool SpareFinish>
    __aicore__ inline void ShiftByteNibble(
        LocalTensor<uint32_t> value, LocalTensor<uint32_t> scratch, uint32_t count)
    {
        // The AES feedback polynomial is (1 + x) * (1 + x^3) over GF(2).
        // The four spilled bits times that polynomial fit within one byte.
        // Both input planes have retired. The second can hold the XOR
        // union while the first holds the shifted reduction operand.
        auto either = SpareFinish ? scratch[count] : xorScratch_[capacity_];
        Right(temporary1_, value, 4U, count);
        // The low nibble can be shifted while the independent spill is masked.
        Left<false>(value, value, 4U, count);
        BitAndBroadcast(temporary1_, temporary1_, byteNibbleMask_, count);
        Left<false>(scratch, temporary1_, 3U, count);
        BitAndBroadcast(value, value, byteHighMask_, count);
        BitXorSeparate(temporary1_, temporary1_, scratch, either, count);
        Left(scratch, temporary1_, 1U, count);
        BitXorSeparate(temporary1_, temporary1_, scratch, either, count);
        BitXorSeparate(value, value, temporary1_, either, count);
    }

    template <bool HighFirst>
    __aicore__ inline void SelectByteProductPair(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> multiplicand,
        LocalTensor<uint32_t> multiplier, uint32_t bit, uint32_t count)
    {
        auto low = HighFirst ? temporary1_[count] : temporary1_;
        auto high = HighFirst ? temporary1_ : temporary1_[count];
        if (bit == 0U) {
            // The low selection already lines up with the byte mask.
            BitAndBroadcast<false>(low, multiplier, byteOnes_, count);
            Right(high, multiplier, 4U, count);
            BitAndBroadcast(high, high, byteOnes_, count);
        } else {
            Right<false>(low, multiplier, bit, count);
            Right(high, multiplier, bit + 4U, count);
            BitAndBroadcast(temporary1_, temporary1_, byteOnes_, 2U * count);
        }
        IntegerScale(temporary1_, temporary1_, 255, 2U * count);
        SelectWithMasks(destination, multiplicand, count);
    }

    __aicore__ inline void SelectWithMasks(LocalTensor<uint32_t> destination,
        LocalTensor<uint32_t> multiplicand, uint32_t count)
    {
        BitAnd<false>(destination, multiplicand, temporary1_, count);
        BitAnd(destination[count], multiplicand, temporary1_[count], count);
    }

    template <bool HighFirst, bool Prefetch = false>
    __aicore__ inline void AdvanceAndSelect(LocalTensor<uint32_t> source,
        LocalTensor<uint32_t> multiplier, LocalTensor<uint32_t> shifted, uint32_t bit, uint32_t count,
        uint32_t nextRow = 0U, uint32_t nextRows = 0U, uint32_t nextCount = 0U)
    {
        // The phased path sets capacity_ to count. Its two selection planes
        // and the first XOR scratch plane form one contiguous mask input.
        auto feedback = xorScratch_;
        auto common = xorScratch_[count];
        auto low = HighFirst ? temporary1_[count] : temporary1_;
        auto high = HighFirst ? temporary1_ : temporary1_[count];
        Right<false>(feedback, source, 7U, count);
        Right<false>(low, multiplier, bit, count);
        Right<false>(high, multiplier, bit + 4U, count);
        Left(shifted, source, 1U, count);
        BitAndBroadcast<false>(shifted, shifted, byteLowMask_, count);
        BitAndBroadcast(temporary1_, temporary1_, byteOnes_, 3U * count);
        IntegerScale<false>(feedback, feedback, 27, count);
        IntegerScale(temporary1_, temporary1_, 255, 2U * count);

        // The original multiplicand has been consumed by both shifts.
        // Write the union there while retaining the intersection separately.
        BitAnd<false>(common, shifted, feedback, count);
        BitOr(source, shifted, feedback, count);
        if constexpr (Prefetch) {
            // The second tile can take this scratch slot after its final vector read.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            inputBytes_ = nextRows;
            CopyByteTile(shifted.ReinterpretCast<uint8_t>(), nextRow, nextCount, EVENT_ID1);
        }
        Sub<int16_t, false>(source.ReinterpretCast<int16_t>(), source.ReinterpretCast<int16_t>(),
            common.ReinterpretCast<int16_t>(), uint64_t{128}, static_cast<uint8_t>(count / 64U),
            BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        SelectWithMasks(temporary1_, source, count);
    }

    __aicore__ inline void AccumulateAndPrefetch(LocalTensor<uint32_t> source, LocalTensor<uint32_t> other,
        LocalTensor<uint32_t> output, uint32_t count, LocalTensor<uint8_t> nextInput,
        uint32_t nextRow, uint32_t nextRows, uint32_t nextCount)
    {
        auto spare = nextInput.ReinterpretCast<uint32_t>();
        SelectByteProductPair<false>(output, source, other, 0U, count);
#pragma unroll 2
        for (uint32_t bit = 1U; bit < 3U; ++bit) {
            AdvanceAndSelect<false>(source, other, spare, bit, count);
            BitXorSeparate(output, output, temporary1_, spare, 2U * count);
        }
        AdvanceAndSelect<false, true>(source, other, spare, 3U, count, nextRow, nextRows, nextCount);
        // Both first-tile inputs have retired, leaving enough space for the XOR union.
        BitXorSeparate(output, output, temporary1_, source, 2U * count);
    }

    // Horner evaluation of the GF(2^8) product. The multiplier contributes one
    // nibble of the multiplicand per step, so the reduction happens once at the
    // end instead of after every bit.
    template <bool HighFirst, bool HasSpare = false, bool SpareFeedback = false, bool FoldInParallel = false>
    __aicore__ inline void Multiply8Horner(
        LocalTensor<uint32_t> source, LocalTensor<uint32_t> other,
        LocalTensor<uint32_t> output, uint32_t count, LocalTensor<uint32_t> spare = {})
    {
        Accumulate8<HighFirst, HasSpare, SpareFeedback>(source, other, output, count, spare);
        Finish8<HighFirst, SpareFeedback, FoldInParallel>(source, output, count);
    }

    template <bool HighFirst, bool HasSpare, bool SpareFeedback = false>
    __aicore__ inline void Accumulate8(LocalTensor<uint32_t> source, LocalTensor<uint32_t> other,
        LocalTensor<uint32_t> output, uint32_t count, LocalTensor<uint32_t> spare)
    {
        // The accumulation and selection buffers have a low and high half.
        SelectByteProductPair<HighFirst>(output, source, other, 0U, count);
#pragma unroll 3
        for (uint32_t bit = 1U; bit < 4U; ++bit) {
            if constexpr (SpareFeedback) {
                static_assert(HasSpare);
                AdvanceAndSelect<HighFirst>(source, other, spare, bit, count);
            } else {
                Right(temporary1_, source, 7U, count);
                BitAndBroadcast(temporary1_, temporary1_, byteOnes_, count);
                IntegerScale<false>(temporary1_, temporary1_, 27, count);
                Left(source, source, 1U, count);
                BitAndBroadcast(source, source, byteLowMask_, count);
                BitXorPlane(source, source, temporary1_, count);
                SelectByteProductPair<HighFirst>(temporary1_, source, other, bit, count);
            }
            if constexpr (HasSpare) {
                BitXorSeparate(output, output, temporary1_, spare, 2U * count);
            } else if (bit == 3U) {
                // The final selection consumed both input planes.
                BitXorSeparate(output, output, temporary1_, source, 2U * count);
            } else {
                BitXor(output, output, temporary1_, 2U * count);
            }
        }
    }

    __aicore__ inline void FinishPhasedPair(LocalTensor<uint32_t> low, LocalTensor<uint32_t> high,
        LocalTensor<uint32_t> scratch, uint32_t count)
    {
        auto feedback = temporary1_;
        auto feedbackUnion = scratch[count];
        auto shiftedUnion = temporary1_[count];
        auto shiftedIntersection = xorScratch_[count];

        Right(feedback, high, 4U, count);
        Left<false>(high, high, 4U, count);
        BitAndBroadcast(feedback, feedback, byteNibbleMask_, count);
        Left<false>(scratch, feedback, 3U, count);
        BitAndBroadcast(high, high, byteHighMask_, count);

        // Fold x^4 into the low accumulator while the spilled nibble starts reduction.
        BitAnd<false>(xorScratch_, feedback, scratch, count);
        BitOr<false>(feedbackUnion, feedback, scratch, count);
        BitAnd<false>(shiftedIntersection, low, high, count);
        BitOr(shiftedUnion, low, high, count);
        const auto repeats = static_cast<uint8_t>(count / 64U);
        Sub<int16_t, false>(feedback.ReinterpretCast<int16_t>(), feedbackUnion.ReinterpretCast<int16_t>(),
            xorScratch_.ReinterpretCast<int16_t>(), uint64_t{128}, repeats, BinaryRepeatParams());
        Sub<int16_t, false>(low.ReinterpretCast<int16_t>(), shiftedUnion.ReinterpretCast<int16_t>(),
            shiftedIntersection.ReinterpretCast<int16_t>(), uint64_t{128}, repeats, BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
        Left(scratch, feedback, 1U, count);
        BitXorSeparate(feedback, feedback, scratch, feedbackUnion, count);
        BitXorSeparate(low, low, feedback, feedbackUnion, count);
    }

    template <bool HighFirst, bool SpareFinish = false, bool FoldInParallel = false>
    __aicore__ inline void Finish8(LocalTensor<uint32_t> source, LocalTensor<uint32_t> output,
        uint32_t count)
    {
        auto high = HighFirst ? output : output[count];
        auto low = HighFirst ? output[count] : output;
        if constexpr (FoldInParallel) {
            static_assert(SpareFinish);
            FinishPhasedPair(low, high, source, count);
        } else {
            ShiftByteNibble<SpareFinish>(high, source, count);
            auto either = SpareFinish ? source[count] : xorScratch_[capacity_];
            BitXorSeparate(low, low, high, either, count);
        }
    }

    __aicore__ inline void ProcessSingleTile()
    {
        const uint32_t count = end_ - begin_;
        const uint32_t rows = (count + kByteVectorBytes - 1U) / kByteVectorBytes * kByteVectorBytes;
        auto input = rawIo_;
        auto output = rawIo_[2U * inputBytes_];
        CopyByteTile(input, begin_, count, EVENT_ID0);
        InitMasks();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if ((count + 31U) / 32U * 32U < rows) {
            ClearVectorTail<true>(input, count, rows, inputBytes_);
            SetMaskNorm();
            SetVectorMask<uint16_t>(uint64_t{128});
        }
        const uint32_t firstRows = rows / (2U * kByteVectorBytes) * kByteVectorBytes;
        const uint32_t secondRows = rows - firstRows;
        auto a = input;
        auto b = input[inputBytes_];
        // The upper output arena is free during the first portion. Its
        // final value occupies the first part of the DMA output.
        Multiply8Horner<false, true>(a.ReinterpretCast<uint32_t>(),
            b.ReinterpretCast<uint32_t>(), output.ReinterpretCast<uint32_t>(),
            firstRows / sizeof(uint32_t), output[inputBytes_].ReinterpretCast<uint32_t>());
        // Reuse the first portion's dead high accumulator for the next
        // low output. The two low outputs are contiguous.
        Multiply8Horner<false>(a[firstRows].ReinterpretCast<uint32_t>(),
            b[firstRows].ReinterpretCast<uint32_t>(), output[firstRows].ReinterpretCast<uint32_t>(),
            secondRows / sizeof(uint32_t));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if ((count & 31U) == 0U) {
            DataCopy(cGlobal_[begin_], output, count);
        } else {
            DataCopyExtParams parameters{1, count, 0, 0, 0};
            DataCopyPad(cGlobal_[begin_], output, parameters);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        ResetMask();
    }

private:
    LocalTensor<uint8_t> rawIo_;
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
    bool singleTile_ = false;
};

}  // namespace NsGf2kMulSquare

#endif
