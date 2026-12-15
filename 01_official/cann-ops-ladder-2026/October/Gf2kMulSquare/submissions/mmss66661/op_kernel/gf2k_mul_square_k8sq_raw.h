#ifndef GF2K_MUL_SQUARE_K8SQ_RAW_H
#define GF2K_MUL_SQUARE_K8SQ_RAW_H

#include "kernel_operator.h"
#include "gf2k_mul_square_tiling_data.h"
#include "gf2k_mul_square_tail.h"

namespace NsGf2kMulSquare {

using namespace AscendC;

// GF(2^8) squaring with a packed UB arena and two input/output slots.
template <bool BroadcastMasks>
class Gf2kK8SquareRaw {
public:
    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR c, const Gf2kMulSquareTilingData* tiling)
    {
        (void)b;
        tileRows_ = static_cast<uint32_t>(tiling->ubFactor);
        inputBytes_ = tileRows_;
        capacity_ = tileRows_ / 4U;
        const uint32_t rowAlignment = 256U / 8U;
        const uint32_t groups =
            (tiling->rowCount + rowAlignment - 1U) / rowAlignment;
        const uint32_t block = GetBlockIdx();
        const uint32_t base = groups / tiling->blockCount;
        const uint32_t extra = groups % tiling->blockCount;
        begin_ = (block * base + (block < extra ? block : extra)) * rowAlignment;
        const uint32_t limit =
            begin_ + (base + (block < extra ? 1U : 0U)) * rowAlignment;
        end_ = limit < tiling->rowCount ? limit : tiling->rowCount;
        InitBuffers(a, c, end_ - begin_ <= tileRows_ ? 1U : 2U);
    }

    template <uint32_t Rows>
    __aicore__ __attribute__((always_inline)) inline void InitAligned(GM_ADDR a, GM_ADDR c)
    {
        tileRows_ = Rows;
        inputBytes_ = tileRows_;
        capacity_ = tileRows_ / sizeof(uint32_t);
        begin_ = GetBlockIdx() * tileRows_;
        end_ = begin_ + tileRows_;
        InitBuffers(a, c, 1U);
    }

    template <uint32_t Rows, bool SeparateXor = false>
    __aicore__ __attribute__((always_inline)) inline void ProcessAligned()
    {
        DataCopy(inputA_, aGlobal_[begin_], Rows);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        InitMasks();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Square8<SeparateXor>(inputA_.ReinterpretCast<uint32_t>(), outputA_.ReinterpretCast<uint32_t>(),
            Rows / sizeof(uint32_t));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[begin_], outputA_, Rows);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    template <bool Banked = false, uint32_t FixedRows = 0U, bool Tail = false>
    __aicore__ inline void ProcessUniform(GM_ADDR a, GM_ADDR c, uint32_t validRows = FixedRows)
    {
        constexpr uint32_t stride = FixedRows ? ((FixedRows / kByteVectorBytes + 1U) | 1U) * kByteVectorBytes :
            (Banked ? kByteSquareBankedRegionStride : kByteSquareRegionStride);
        constexpr uint32_t arenaBytes = FixedRows ? 5U * stride + 10U * kByteVectorBytes :
            (Banked ? kByteSquareBankedRegionArenaBytes : kByteSquareRegionArenaBytes);
        const auto arena = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, arenaBytes);
        inputA_ = arena;
        outputA_ = arena[stride];
        constexpr uint32_t strideWords = stride / sizeof(uint32_t);
        auto words = arena.ReinterpretCast<uint32_t>();
        temporary0_ = words[2U * strideWords];
        constexpr uint32_t bankWords = kByteVectorBytes / sizeof(uint32_t);
        // The accumulated square and the correction term occupy opposite banks.
        temporary1_ = words[3U * strideWords + bankWords];
        xorScratch_ = temporary0_;
        xorUnion_ = words[4U * strideWords + bankWords];
        auto masks = words[5U * strideWords];
        indices_ = masks;
        selected_ = masks[(Banked ? 2U : 1U) * bankWords];
        constant_ = masks[(Banked ? 4U : 3U) * bankWords];
        byteOnes_ = masks[(Banked ? 6U : 4U) * bankWords];
        byteTwos_ = masks[(Banked ? 8U : 5U) * bankWords];
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        if constexpr (FixedRows != 0U) {
            begin_ = GetBlockIdx() * FixedRows;
            ProcessRegionalTile<Banked, Tail>(validRows);
        } else {
            ProcessBalancedRegion<Banked>();
        }
    }

private:
    template <bool Banked>
    __aicore__ inline void ProcessBalancedRegion()
    {
        constexpr uint32_t extraBlocks = kByteSquareRegionExtraBlocks;
        constexpr uint32_t divisor = kByteSquareRegionCores;
        constexpr uint32_t repeats = kByteSquareRegionRepeats;
        static_assert(divisor == 7U && extraBlocks < divisor && repeats / divisor < 256U);
        // Store the base tile size for each legal complete-region count in one word.
        constexpr uint32_t baseSizes = (repeats / (divisor + extraBlocks)) |
            ((2U * repeats / (2U * divisor + extraBlocks)) << 8U) |
            ((3U * repeats / (3U * divisor + extraBlocks)) << 16U) |
            ((4U * repeats / (4U * divisor + extraBlocks)) << 24U);
        const uint32_t blocks = GetBlockNum();
        // The launch grid is at most 32, so the narrow reciprocal divides it by seven exactly.
        const uint32_t regions = (blocks * 37U) >> 8U;
        const uint32_t base = (baseSizes >> (8U * (regions - 1U))) & 0xffU;
        const uint32_t longBlocks = regions * repeats - blocks * base;
        const uint32_t block = GetBlockIdx();
        const bool longer = block < longBlocks;
        const uint32_t rows = (base + static_cast<uint32_t>(longer)) * kByteVectorBytes;
        begin_ = (block * base + (longer ? block : longBlocks)) * kByteVectorBytes;
        ProcessRegionalTile<Banked>(rows);
    }

public:
    __aicore__ inline void ProcessUniformTile(GM_ADDR a, GM_ADDR c)
    {
        static_assert(BroadcastMasks);
        constexpr uint32_t stride = kByteSquareUniformStride;
        constexpr uint32_t rows = kByteSquareUniformRows;
        const auto arena = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kByteSquareUniformArenaBytes);
        inputA_ = arena;
        outputA_ = arena[stride];
        constexpr uint32_t strideWords = stride / sizeof(uint32_t);
        auto words = arena.ReinterpretCast<uint32_t>();
        temporary0_ = words[2U * strideWords];
        constexpr uint32_t bankWords = kByteVectorBytes / sizeof(uint32_t);
        // The accumulated square and the correction term occupy opposite banks.
        temporary1_ = words[3U * strideWords + bankWords];
        xorScratch_ = temporary0_;
        xorUnion_ = words[4U * strideWords + bankWords];
        auto masks = words[5U * strideWords];
        indices_ = masks;
        selected_ = masks[bankWords];
        constant_ = masks[3U * bankWords];
        byteOnes_ = masks[4U * bankWords];
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        begin_ = GetBlockIdx() * rows;
        ProcessAligned<rows, true>();
    }

    __aicore__ inline void ProcessTail(uint32_t totalRows)
    {
        end_ = totalRows;
        ProcessSingleTile();
    }

private:
    __aicore__ inline void InitBuffers(GM_ADDR a, GM_ADDR c, uint32_t bufferTiles)
    {
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        // The aligned entry broadcasts a single repeat of each mask.
        const uint32_t maskWords = BroadcastMasks ? 64U : capacity_;
        auto arena = LocalTensor<uint8_t>(TPosition::VECCALC, 0U,
            (2U * bufferTiles + 3U) * inputBytes_ + 4U * maskWords * sizeof(uint32_t));
        inputA_ = arena;
        outputA_ = arena[bufferTiles * inputBytes_];
        if (bufferTiles > 1U) {
            inputB_ = arena[inputBytes_];
            outputB_ = outputA_[inputBytes_];
        }
        auto words = arena.ReinterpretCast<uint32_t>();
        const uint32_t work = 2U * bufferTiles * capacity_;
        temporary0_ = words[work];
        temporary1_ = words[work + capacity_];
        xorScratch_ = words[work + 2U * capacity_];
        auto masks = words[work + 3U * capacity_];
        indices_ = masks;
        selected_ = masks[maskWords];
        constant_ = masks[2U * maskWords];
        byteOnes_ = masks[3U * maskWords];
    }

    template <bool Banked, bool Tail = false>
    __aicore__ __attribute__((always_inline)) inline void ProcessRegionalTile(uint32_t rows)
    {
        DataCopy(inputA_, aGlobal_[begin_], rows);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint32_t repeats = rows / kByteVectorBytes;
        if constexpr (Tail) {
            repeats = (rows + kByteVectorBytes - 1U) / kByteVectorBytes;
            ClearVectorTail(inputA_, rows, repeats * kByteVectorBytes);
        }
        InitPairMasks<Banked>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SquareAlignedPairs<Banked, Tail>(static_cast<uint8_t>(repeats));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[begin_], outputA_, rows);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        ResetMask();
    }

    template <bool Banked>
    __aicore__ inline void InitPairMasks()
    {
        SetVectorMask<uint16_t>(128);
        FillUniformMask<Banked>(indices_, Banked ? 0x0f0f : 0x0303);
        FillUniformMask<Banked>(selected_, Banked ? 0x4e4e : 0x0c0c);
        FillUniformMask<Banked>(constant_, 0x5555);
        FillUniformMask<Banked>(byteOnes_, 0x0101);
        FillUniformMask<Banked>(byteTwos_, 0x0202);
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ static inline __ubuf__ T* SquareAddress(LocalTensor<uint32_t> value)
    {
        return reinterpret_cast<__ubuf__ T*>(value.GetPhyAddr());
    }

    template <bool Banked, bool Tail>
    __aicore__ inline void SquareAlignedPairs(uint8_t repeats)
    {
        const auto input = reinterpret_cast<__ubuf__ uint16_t*>(inputA_.GetPhyAddr());
        const auto output = reinterpret_cast<__ubuf__ uint16_t*>(outputA_.GetPhyAddr());
        const auto outLane = reinterpret_cast<__ubuf__ int16_t*>(output);
        const auto scratch = SquareAddress<uint16_t>(xorScratch_);
        const auto term = SquareAddress<uint16_t>(temporary1_);
        const auto termLane = reinterpret_cast<__ubuf__ int16_t*>(term);
        const auto either = SquareAddress<uint16_t>(xorUnion_);
        const auto lowMask = SquareAddress<uint16_t>(indices_);
        const auto spreadMask = SquareAddress<uint16_t>(selected_);
        const auto even = SquareAddress<uint16_t>(constant_);
        const auto one = SquareAddress<uint16_t>(byteOnes_);
        const auto two = SquareAddress<uint16_t>(byteTwos_);

        if constexpr (Banked) {
            // Bias and add each low nibble to place its four bits at even positions.
            AndRegionalMask<Banked, false, Tail>(output, input, lowMask, repeats);
            PipeBarrier<PIPE_V>();
            const auto biased = reinterpret_cast<__ubuf__ int16_t*>(either);
            vadds(biased, outLane, int16_t{0x3838}, repeats, 1U, 1U, 8U, 8U);
            vshr(input, input, 4U, repeats, 1U, 1U, 8U, 8U, false);
            PipeBarrier<PIPE_V>();
            AndRegionalMask<Banked, true, Tail>(scratch, either, spreadMask, repeats);
            AndRegionalMask<Banked, false, Tail>(term, input, one, repeats);
            PipeBarrier<PIPE_V>();
            vadd(biased, outLane, reinterpret_cast<__ubuf__ int16_t*>(scratch),
                repeats, 1U, 1U, 1U, 8U, 8U, 8U);
            vmuls(termLane, termLane, int16_t{0x1b}, repeats, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            AndRegionalMask<Banked, true, Tail>(output, either, even, repeats);
            PipeBarrier<PIPE_V>();
        } else {
            vand(output, input, lowMask, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
            vand(scratch, input, spreadMask, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
            vshl(scratch, scratch, 2U, repeats, 1U, 1U, 8U, 8U);
            vshr(input, input, 4U, repeats, 1U, 1U, 8U, 8U, false);
            PipeBarrier<PIPE_V>();
            vor(output, output, scratch, repeats, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(term, input, one, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
            vadds(outLane, outLane, int16_t{0x2222}, repeats, 1U, 1U, 8U, 8U);
            vmuls(termLane, termLane, int16_t{0x1b}, repeats, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vand(output, output, even, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
        }
        CombineCorrection(output, term, scratch, either, repeats);
        AndRegionalMask<Banked, false, Tail>(term, input, two, repeats);
        PipeBarrier<PIPE_V>();
        vmuls(termLane, termLane, int16_t{0x36}, repeats, 1U, 1U, 8U, 8U);
        vshr(input, input, 2U, repeats, 1U, 1U, 8U, 8U, false);
        PipeBarrier<PIPE_V>();

        CombineCorrection(output, term, scratch, either, repeats);
        AndRegionalMask<Banked, false, Tail>(term, input, one, repeats);
        PipeBarrier<PIPE_V>();
        vmuls(termLane, termLane, int16_t{0xab}, repeats, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        CombineCorrection(output, term, scratch, either, repeats);
        AndRegionalMask<Banked, false, Tail>(term, input, two, repeats);
        PipeBarrier<PIPE_V>();
        vmuls(termLane, termLane, int16_t{0x4d}, repeats, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        CombineCorrection(output, term, scratch, either, repeats);
        PipeBarrier<PIPE_V>();
    }

    template <bool Banked, bool SourceHighBank, bool Tail>
    __aicore__ static inline void AndRegionalMask(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
        __ubuf__ uint16_t* mask, uint8_t repeats)
    {
        if constexpr (Banked) {
            // Adjacent repeats alternate banks. Read the opposite mask page for each group.
            constexpr uint32_t lanes = kByteVectorBytes / sizeof(uint16_t);
            constexpr uint32_t firstPage = SourceHighBank ? lanes : 0U;
            constexpr uint32_t secondPage = SourceHighBank ? 0U : lanes;
            vand(dst, src, mask + firstPage, (repeats + 1U) / 2U, 1U, 1U, 1U, 16U, 16U, 0U);
            if (!Tail || repeats >= 2U) {
                vand(dst + lanes, src + lanes, mask + secondPage, repeats / 2U, 1U, 1U, 1U, 16U, 16U, 0U);
            }
        } else {
            vand(dst, src, mask, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
        }
    }

    // The caller shares the barrier after this subtraction with selection of
    // the next independent coefficient in the retired correction plane.
    __aicore__ static inline void CombineCorrection(__ubuf__ uint16_t* output, __ubuf__ uint16_t* term,
        __ubuf__ uint16_t* scratch, __ubuf__ uint16_t* either, uint8_t repeats)
    {
        vand(scratch, output, term, repeats, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(either, output, term, repeats, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vsub(reinterpret_cast<__ubuf__ int16_t*>(output), reinterpret_cast<__ubuf__ int16_t*>(either),
            reinterpret_cast<__ubuf__ int16_t*>(scratch), repeats, 1U, 1U, 1U, 8U, 8U, 8U);
    }

    template <bool Banked>
    __aicore__ inline void FillUniformMask(LocalTensor<uint32_t> target, int16_t value)
    {
        Duplicate<int16_t, false>(target.ReinterpretCast<int16_t>(), value, uint64_t{128}, Banked ? 2U : 1U, 1U, 8U);
    }


    __aicore__ inline void InitMasks()
    {
        // Mask regions are disjoint from the input DMA slots.
        FillMask(indices_, 0x0f0f0f0fU);
        FillMask(selected_, 0x33333333U);
        FillMask(constant_, BroadcastMasks ? 0x22222222U : 0x55555555U);
        FillMask(byteOnes_, 0x01010101U);
        if constexpr (BroadcastMasks) {
            PipeBarrier<PIPE_V>();
        }
    }

public:
    __aicore__ inline void Process()
    {
        const uint32_t second = begin_ + tileRows_;
        if (second >= end_) {
            ProcessSingleTile();
            return;
        }
        CopyTile(inputA_, begin_, TileCount(begin_), EVENT_ID0);
        CopyTile(inputB_, second, TileCount(second), EVENT_ID1);
        InitMasks();
        for (uint32_t row = begin_, tile = 0U; row < end_; row += tileRows_, ++tile) {
            const uint32_t count = TileCount(row);
            const uint32_t words = ((count + 255U) / 256U) * 256U / 4U;
            const bool highFirst = (tile & 1U) != 0U;
            const int32_t event = highFirst ? EVENT_ID1 : EVENT_ID0;
            auto input = highFirst ? inputB_ : inputA_;
            auto output = highFirst ? outputB_ : outputA_;
            WaitFlag<HardEvent::MTE2_V>(event);
            if (tile >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(event);
            }
            ClearVectorTail(input, count, words * sizeof(uint32_t));
            Square8(input.ReinterpretCast<uint32_t>(),
                output.ReinterpretCast<uint32_t>(), words);
            const uint32_t next = row + 2U * tileRows_;
            if (next < end_) {
                SetFlag<HardEvent::V_MTE2>(event);
            }
            SetFlag<HardEvent::V_MTE3>(event);
            WaitFlag<HardEvent::V_MTE3>(event);
            StoreTile(output, row, count);
            SetFlag<HardEvent::MTE3_V>(event);
            if (next < end_) {
                WaitFlag<HardEvent::V_MTE2>(event);
                CopyTile(input, next, TileCount(next), event);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

private:
    __aicore__ inline void ProcessSingleTile()
    {
        const uint32_t count = end_ - begin_;
        const uint32_t bytes = (count + 255U) / 256U * 256U;
        CopyTile(inputA_, begin_, count, EVENT_ID0);
        InitMasks();
        ClearVectorTail(inputA_, count, bytes);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Square8(inputA_.ReinterpretCast<uint32_t>(), outputA_.ReinterpretCast<uint32_t>(),
            bytes / sizeof(uint32_t));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        StoreTile(outputA_, begin_, count);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void StoreTile(LocalTensor<uint8_t> output, uint32_t row, uint32_t count)
    {
        if (((row | count) & 31U) == 0U) {
            DataCopy(cGlobal_[row], output, count);
        } else {
            DataCopyExtParams parameters{1, count, 0, 0, 0};
            DataCopyPad(cGlobal_[row], output, parameters);
        }
    }

    __aicore__ inline uint32_t TileCount(uint32_t row) const
    {
        const uint32_t remaining = end_ - row;
        return remaining < tileRows_ ? remaining : tileRows_;
    }

    __aicore__ inline void CopyTile(
        LocalTensor<uint8_t> input, uint32_t row, uint32_t count, int32_t event)
    {
        if ((count & 31U) == 0U && ((row | begin_) & 31U) == 0U) {
            DataCopy(input, aGlobal_[row], count);
        } else {
            DataCopyExtParams parameters{1, count, 0, 0, 0};
            const auto padding = ZeroDmaPadding(count);
            DataCopyPad(input, aGlobal_[row], parameters, padding);
        }
        SetFlag<HardEvent::MTE2_V>(event);
    }

    __aicore__ inline void FillMask(LocalTensor<uint32_t> destination, uint32_t value)
    {
        const uint32_t repeats = BroadcastMasks ? 1U : capacity_ / 64U;
        Duplicate<int32_t, true>(destination.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(value), uint64_t{64}, static_cast<uint8_t>(repeats), 1U, 8U);
        if constexpr (!BroadcastMasks) {
            PipeBarrier<PIPE_V>();
        }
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

    __aicore__ inline void BitAnd(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        And<uint16_t, true>(destination.ReinterpretCast<uint16_t>(),
            left.ReinterpretCast<uint16_t>(), right.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BitOr(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        Or<uint16_t, true>(destination.ReinterpretCast<uint16_t>(),
            left.ReinterpretCast<uint16_t>(), right.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BitAndMask(LocalTensor<uint32_t> destination,
        LocalTensor<uint32_t> source, LocalTensor<uint32_t> mask, uint32_t count)
    {
        And<uint16_t, true>(destination.ReinterpretCast<uint16_t>(),
            source.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U),
            BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, BroadcastMasks ? 0U : 8U});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BitXor(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        BitAnd(xorScratch_, left, right, count);
        BitOr(destination, left, right, count);
        Sub<int16_t, true>(destination.ReinterpretCast<int16_t>(),
            destination.ReinterpretCast<int16_t>(),
            xorScratch_.ReinterpretCast<int16_t>(),
            uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Left(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        ShiftLeft<uint32_t, true>(destination, source, shift, uint64_t{64},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Right(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        ShiftRight<uint32_t, true>(destination, source, shift, uint64_t{64},
            static_cast<uint8_t>(count / 64U), UnaryRepeatParams());
        PipeBarrier<PIPE_V>();
    }

    template <bool SeparateXor = false>
    __aicore__ inline void Square8(
        LocalTensor<uint32_t> source, LocalTensor<uint32_t> output, uint32_t count)
    {
        BitAndMask(output, source, indices_, count);
        Left(temporary0_, output, 2U, count);
        BitOr(output, output, temporary0_, count);
        BitAndMask(output, output, selected_, count);
        if constexpr (BroadcastMasks) {
            // Adding the upper bit of each nibble moves that bit one place
            // left without affecting any neighboring nibble.
            BitAndMask(temporary0_, output, constant_, count);
            auto lanes = output.ReinterpretCast<int16_t>();
            Add<int16_t, true>(lanes, lanes, temporary0_.ReinterpretCast<int16_t>(),
                uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
            PipeBarrier<PIPE_V>();
        } else {
            Left(temporary0_, output, 1U, count);
            BitOr(output, output, temporary0_, count);
            BitAndMask(output, output, constant_, count);
        }
#pragma unroll 4
        for (uint32_t bit = 4U; bit < 8U; ++bit) {
            Right(temporary1_, source, bit, count);
            BitAndMask(temporary1_, temporary1_, byteOnes_, count);
            const int32_t basis = bit == 4U ? 0x1b :
                (bit == 5U ? 0x6c : (bit == 6U ? 0xab : 0x9a));
            IntegerScale(temporary1_, temporary1_, basis, count);
            if constexpr (SeparateXor) {
                // The OR and AND write disjoint scratch regions and can share one fence.
                And<uint16_t, true>(xorScratch_.ReinterpretCast<uint16_t>(),
                    output.ReinterpretCast<uint16_t>(), temporary1_.ReinterpretCast<uint16_t>(),
                    uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
                Or<uint16_t, true>(xorUnion_.ReinterpretCast<uint16_t>(),
                    output.ReinterpretCast<uint16_t>(), temporary1_.ReinterpretCast<uint16_t>(),
                    uint64_t{128}, static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
                PipeBarrier<PIPE_V>();
                Sub<int16_t, true>(output.ReinterpretCast<int16_t>(), xorUnion_.ReinterpretCast<int16_t>(),
                    xorScratch_.ReinterpretCast<int16_t>(), uint64_t{128},
                    static_cast<uint8_t>(count / 64U), BinaryRepeatParams());
                PipeBarrier<PIPE_V>();
            } else {
                BitXor(output, output, temporary1_, count);
            }
        }
    }

    LocalTensor<uint8_t> inputA_;
    LocalTensor<uint8_t> inputB_;
    LocalTensor<uint8_t> outputA_;
    LocalTensor<uint8_t> outputB_;
    LocalTensor<uint32_t> temporary0_;
    LocalTensor<uint32_t> temporary1_;
    LocalTensor<uint32_t> xorScratch_;
    LocalTensor<uint32_t> xorUnion_;
    LocalTensor<uint32_t> indices_;
    LocalTensor<uint32_t> selected_;
    LocalTensor<uint32_t> constant_;
    LocalTensor<uint32_t> byteOnes_;
    LocalTensor<uint32_t> byteTwos_;
    GlobalTensor<uint8_t> aGlobal_;
    GlobalTensor<uint8_t> cGlobal_;
    uint32_t tileRows_ = 0;
    uint32_t inputBytes_ = 0;
    uint32_t capacity_ = 0;
    uint32_t begin_ = 0;
    uint32_t end_ = 0;
};

// Full regions use paired halfword reductions in an independent UB arena.
class Gf2kK8SquareRegion {
public:
    __aicore__ inline void Process(GM_ADDR a, GM_ADDR c)
    {
        InitArena<kByteSquareRegionStride>(a, c);
        const uint32_t block = GetBlockIdx();
        const uint32_t region = block / kByteSquareRegionCores;
        const uint32_t part = block % kByteSquareRegionCores;
        const uint32_t repeats = part * kByteSquareBaseRepeats +
            (part < kByteSquareExtraRepeats ? part : kByteSquareExtraRepeats);
        begin_ = region * kByteSquareRegionRows + repeats * kByteVectorBytes;
        if (part < kByteSquareExtraRepeats) {
            ProcessTile<kByteSquareRegionRowsPerCore>();
        } else {
            ProcessTile<kByteSquareBaseRepeats * kByteVectorBytes>();
        }
    }

    template <uint32_t Rows>
    __aicore__ inline void ProcessAligned(GM_ADDR a, GM_ADDR c)
    {
        static_assert(Rows % kByteVectorBytes == 0U);
        InitArena<Rows + kByteVectorBytes>(a, c);
        begin_ = GetBlockIdx() * Rows;
        ProcessTile<Rows>();
    }

private:
    template <uint32_t Stride>
    __aicore__ inline void InitArena(GM_ADDR a, GM_ADDR c)
    {
        const auto arena = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kPairedByteSquareArenaBytes<Stride>);
        inputA_ = arena;
        outputA_ = arena[Stride];
        constexpr uint32_t strideWords = Stride / sizeof(uint32_t);
        auto words = arena.ReinterpretCast<uint32_t>();
        temporary0_ = words[2U * strideWords];
        constexpr uint32_t bankWords = kByteVectorBytes / sizeof(uint32_t);
        // The accumulated square and the correction term occupy opposite banks.
        temporary1_ = words[3U * strideWords + bankWords];
        xorScratch_ = temporary0_;
        xorUnion_ = words[4U * strideWords + bankWords];
        auto masks = words[5U * strideWords];
        indices_ = masks;
        selected_ = masks[bankWords];
        constant_ = masks[3U * bankWords];
        byteOnes_ = masks[4U * bankWords];
        byteTwos_ = masks[5U * bankWords];
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
    }

    template <uint32_t Rows>
    __aicore__ inline void ProcessTile()
    {
        DataCopy(inputA_, aGlobal_[begin_], Rows);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        InitPairMasks();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SquareAlignedPairs<Rows>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[begin_], outputA_, Rows);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        ResetMask();
    }

    __aicore__ inline void InitPairMasks()
    {
        SetVectorMask<uint16_t>(128);
        FillUniformMask(indices_, 0x0f0f);
        FillUniformMask(selected_, 0x3333);
        FillUniformMask(constant_, 0x5555);
        FillUniformMask(byteOnes_, 0x0101);
        FillUniformMask(byteTwos_, 0x0202);
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ static inline __ubuf__ T* SquareAddress(LocalTensor<uint32_t> value)
    {
        return reinterpret_cast<__ubuf__ T*>(value.GetPhyAddr());
    }

    template <uint32_t Rows>
    __aicore__ inline void SquareAlignedPairs()
    {
        constexpr uint8_t repeats = Rows / kByteVectorBytes;
        const auto input = reinterpret_cast<__ubuf__ uint16_t*>(inputA_.GetPhyAddr());
        const auto output = reinterpret_cast<__ubuf__ uint16_t*>(outputA_.GetPhyAddr());
        const auto outLane = reinterpret_cast<__ubuf__ int16_t*>(output);
        const auto scratch = SquareAddress<uint16_t>(xorScratch_);
        const auto term = SquareAddress<uint16_t>(temporary1_);
        const auto termLane = reinterpret_cast<__ubuf__ int16_t*>(term);
        const auto either = SquareAddress<uint16_t>(xorUnion_);
        const auto lowNibble = SquareAddress<uint16_t>(indices_);
        const auto quads = SquareAddress<uint16_t>(selected_);
        const auto even = SquareAddress<uint16_t>(constant_);
        const auto one = SquareAddress<uint16_t>(byteOnes_);
        const auto two = SquareAddress<uint16_t>(byteTwos_);

        vand(output, input, lowNibble, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();
        // Starting the first correction here hides its shifts and mask
        // operations behind the remaining low-nibble expansion.
        vshl(scratch, output, 2U, repeats, 1U, 1U, 8U, 8U);
        vshr(input, input, 4U, repeats, 1U, 1U, 8U, 8U, false);
        PipeBarrier<PIPE_V>();
        vor(output, output, scratch, repeats, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(term, input, one, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();
        vand(output, output, quads, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
        vmuls(termLane, termLane, int16_t{0x1b}, repeats, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        // Each nibble contains two bits. Add two and keep even positions
        // to move the upper bit without affecting a neighboring nibble.
        vadds(outLane, outLane, int16_t{0x2222}, repeats, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vand(output, output, even, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();
        XorCorrection(output, term, scratch, either, repeats);

        vand(term, input, two, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();
        vmuls(termLane, termLane, int16_t{0x36}, repeats, 1U, 1U, 8U, 8U);
        vshr(input, input, 2U, repeats, 1U, 1U, 8U, 8U, false);
        PipeBarrier<PIPE_V>();
        XorCorrection(output, term, scratch, either, repeats);

        SelectCorrection(input, term, one, int16_t{0xab}, repeats);
        XorCorrection(output, term, scratch, either, repeats);
        SelectCorrection(input, term, two, int16_t{0x4d}, repeats);
        XorCorrection(output, term, scratch, either, repeats);
    }

    __aicore__ static inline void SelectCorrection(__ubuf__ uint16_t* input, __ubuf__ uint16_t* term,
        __ubuf__ uint16_t* mask, int16_t basis, uint8_t repeats)
    {
        vand(term, input, mask, repeats, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();
        auto signedTerm = reinterpret_cast<__ubuf__ int16_t*>(term);
        vmuls(signedTerm, signedTerm, basis, repeats, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void XorCorrection(__ubuf__ uint16_t* output, __ubuf__ uint16_t* term,
        __ubuf__ uint16_t* scratch, __ubuf__ uint16_t* either, uint8_t repeats)
    {
        vand(scratch, output, term, repeats, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(either, output, term, repeats, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vsub(reinterpret_cast<__ubuf__ int16_t*>(output), reinterpret_cast<__ubuf__ int16_t*>(either),
            reinterpret_cast<__ubuf__ int16_t*>(scratch), repeats, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FillUniformMask(LocalTensor<uint32_t> target, int16_t value)
    {
        Duplicate<int16_t, false>(target.ReinterpretCast<int16_t>(), value, uint64_t{128}, 1U, 1U, 8U);
    }


    LocalTensor<uint8_t> inputA_;
    LocalTensor<uint8_t> outputA_;
    LocalTensor<uint32_t> temporary0_;
    LocalTensor<uint32_t> temporary1_;
    LocalTensor<uint32_t> xorScratch_;
    LocalTensor<uint32_t> xorUnion_;
    LocalTensor<uint32_t> indices_;
    LocalTensor<uint32_t> selected_;
    LocalTensor<uint32_t> constant_;
    LocalTensor<uint32_t> byteOnes_;
    LocalTensor<uint32_t> byteTwos_;
    GlobalTensor<uint8_t> aGlobal_;
    GlobalTensor<uint8_t> cGlobal_;
    uint32_t begin_ = 0;
};

}  // namespace NsGf2kMulSquare

#endif
