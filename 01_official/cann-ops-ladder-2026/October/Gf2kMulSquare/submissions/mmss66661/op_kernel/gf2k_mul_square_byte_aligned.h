#ifndef GF2K_MUL_SQUARE_BYTE_ALIGNED_H
#define GF2K_MUL_SQUARE_BYTE_ALIGNED_H

#include "kernel_operator.h"
#include "gf2k_mul_square_tiling_data.h"

namespace NsGf2kMulSquare {

using namespace AscendC;

// Each block computes one aligned tile from the current inputs.
template <uint32_t TileBytes = kAlignedByteMultiplyTileRows>
class Gf2kByteMulAlignedTile {
public:
    __aicore__ __attribute__((always_inline)) inline void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        begin_ = GetBlockIdx() * kTileBytes;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c));
        rawIo_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U,
            kAlignedByteMultiplyArenaBytes<TileBytes>);
        auto work = rawIo_[17U * kTileBytes + 3U * kByteVectorBytes].ReinterpretCast<uint32_t>();
        temporary1_ = work;
        xorScratch_ = work[2U * kTileWords];
        auto masks = work[6U * kTileWords];
        byteOnes_ = masks;
        byteLowMask_ = masks[64U];
        byteHighMask_ = masks[128U];
        byteNibbleMask_ = masks[192U];
        const uint32_t padWords = kByteVectorBytes / sizeof(uint32_t);
        xorUnion_ = masks[5U * padWords];
    }

    __aicore__ __attribute__((always_inline)) inline void Process()
    {
        auto input = rawIo_;
        auto output = rawIo_[9U * kTileBytes + 2U * kByteVectorBytes];
        CopyByteTile(input, begin_, kTileBytes, EVENT_ID0);
        SetMaskNorm();
        SetVectorMask<uint16_t>(uint64_t{128});
        InitMasks();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto multiplier = input[kTileBytes + kByteVectorBytes].ReinterpretCast<uint32_t>();
        auto outputWords = output.ReinterpretCast<uint32_t>();
        PrepareMultiplierPlanes(multiplier, kTileWords);
        Multiply8Horner(input.ReinterpretCast<uint32_t>(), multiplier, outputWords, kTileWords);
        ResetMask();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(cGlobal_[begin_], output, kTileBytes);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    // These instructions reuse the full vector mask set before arithmetic.
    template <typename T>
    __aicore__ static inline __ubuf__ T* VectorAddress(LocalTensor<uint32_t> tensor)
    {
        return reinterpret_cast<__ubuf__ T*>(tensor.GetPhyAddr());
    }

    static constexpr uint32_t kTileBytes = TileBytes;
    static constexpr uint32_t kTileWords = kTileBytes / sizeof(uint32_t);

    // The masks are only needed by the multiply.  Filling them after the two
    // input copies have been issued lets the UB writes overlap the global
    // memory latency of the first tile instead of delaying it.
    __aicore__ inline void InitMasks()
    {
        Fill(byteOnes_, 0x01010101U, 64U);
        Fill(byteLowMask_, 0xfefefefeU, 64U);
        Fill(byteHighMask_, 0xf0f0f0f0U, 64U);
        Fill(byteNibbleMask_, 0x0f0f0f0fU, 64U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Fill(
        LocalTensor<uint32_t> destination, uint32_t value, uint32_t count)
    {
        Duplicate<int16_t, false>(destination.ReinterpretCast<int16_t>(),
            static_cast<int16_t>(value), uint64_t{128},
            static_cast<uint8_t>(count / 64U), 1U, 8U);
    }

    __aicore__ inline void IntegerScale(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        int16_t value, uint32_t count)
    {
        vmuls(VectorAddress<int16_t>(destination), VectorAddress<int16_t>(source),
            value, static_cast<uint8_t>(count / 64U), 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyByteTile(
        LocalTensor<uint8_t> input, uint32_t row, uint32_t count, int32_t event)
    {
        // Both the global offset and transfer length are 32-byte aligned.
        DataCopy(input, aGlobal_[row], count);
        DataCopy(input[kTileBytes + kByteVectorBytes], bGlobal_[row], count);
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
        vand(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(left),
            VectorAddress<uint16_t>(right), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitAndBroadcast(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        LocalTensor<uint32_t> mask, uint32_t count)
    {
        vand(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(source),
            VectorAddress<uint16_t>(mask), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 0U);
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Synchronize = true>
    __aicore__ inline void BitOr(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        vor(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(left),
            VectorAddress<uint16_t>(right), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void BitXor(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> left,
        LocalTensor<uint32_t> right, uint32_t count)
    {
        // The intersection and union are independent and share one vector fence.
        BitAnd<false>(xorScratch_, left, right, count);
        BitOr(xorUnion_, left, right, count);
        vsub(VectorAddress<int16_t>(destination), VectorAddress<int16_t>(xorUnion_),
            VectorAddress<int16_t>(xorScratch_), static_cast<uint8_t>(count / 64U), 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    template <bool Synchronize = true>
    __aicore__ inline void Left(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        vshl(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(source),
            static_cast<uint16_t>(shift), static_cast<uint8_t>(count / 64U), 1U, 1U, 8U, 8U);
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool Synchronize = true>
    __aicore__ inline void Right(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> source,
        uint32_t shift, uint32_t count)
    {
        vshr(VectorAddress<uint16_t>(destination), VectorAddress<uint16_t>(source),
            static_cast<uint16_t>(shift), static_cast<uint8_t>(count / 64U), 1U, 1U, 8U, 8U, false);
        if constexpr (Synchronize) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ShiftByteNibble(
        LocalTensor<uint32_t> value, LocalTensor<uint32_t> scratch, uint32_t count)
    {
        // The AES feedback polynomial is (1 + x) * (1 + x^3) over GF(2).
        // The four spilled bits times that polynomial fit within one byte.
        auto shifted = temporary1_[count];
        Right<false>(temporary1_, value, 4U, count);
        Left(shifted, value, 4U, count);
        BitAndBroadcast<false>(temporary1_, temporary1_, byteNibbleMask_, count);
        BitAndBroadcast(shifted, shifted, byteHighMask_, count);
        Left(scratch, temporary1_, 3U, count);
        BitXor(temporary1_, temporary1_, scratch, count);
        Left(scratch, temporary1_, 1U, count);
        BitXor(temporary1_, temporary1_, scratch, count);
        BitXor(value, shifted, temporary1_, count);
    }

    __aicore__ inline void PrepareMultiplierPlanes(
        LocalTensor<uint32_t> planes, uint32_t count)
    {
        // Align both groups of four multiplier bits before clearing the
        // other bits in each byte.
        Right(planes[count], planes, 4U, count);
        Right<false>(planes[2U * count], planes, 1U, 2U * count);
        Right<false>(planes[4U * count], planes, 2U, 2U * count);
        Right(planes[6U * count], planes, 3U, 2U * count);
        const uint32_t planeCount = 8U * count;
        BitAndBroadcast(planes, planes, byteOnes_, planeCount);
        // The two flags are f0 + 256*f1. A low-halfword multiply by
        // 255 produces 255*f0 - 256*f1 modulo 2^16.
        IntegerScale(planes, planes, 255, planeCount);
    }

    template <bool Synchronize = true>
    __aicore__ inline void SelectByteProductPair(
        LocalTensor<uint32_t> destination, LocalTensor<uint32_t> multiplicand,
        LocalTensor<uint32_t> mask, uint32_t count)
    {
        BitAnd<false>(destination, multiplicand, mask, count);
        BitAnd<Synchronize>(destination[count], multiplicand, mask[count], count);
    }

    __aicore__ inline void AdvanceMultiplicand(LocalTensor<uint32_t> source, uint32_t count)
    {
        // The selection and both shifts read the same input and write separate spans.
        auto shifted = temporary1_[count];
        Right<false>(temporary1_, source, 7U, count);
        Left(shifted, source, 1U, count);
        BitAndBroadcast<false>(temporary1_, temporary1_, byteOnes_, count);
        BitAndBroadcast(shifted, shifted, byteLowMask_, count);
        IntegerScale(temporary1_, temporary1_, 27, count);
        BitXor(source, shifted, temporary1_, count);
    }

    __aicore__ inline void Multiply8Horner(
        LocalTensor<uint32_t> source, LocalTensor<uint32_t> planes,
        LocalTensor<uint32_t> output, uint32_t count)
    {
        SelectByteProductPair<false>(output, source, planes, count);
        AdvanceMultiplicand(source, count);
        SelectByteProductPair<false>(output[2U * count], source, planes[2U * count], count);
        AdvanceMultiplicand(source, count);
        // A vector-sized gap gives the two inputs to the first reduction
        // round distinct UB bank groups.
        auto upperProducts = output[4U * count + kByteVectorBytes / sizeof(uint32_t)];
        SelectByteProductPair<false>(upperProducts, source, planes[4U * count], count);
        AdvanceMultiplicand(source, count);
        SelectByteProductPair(upperProducts[2U * count], source, planes[6U * count], count);

        // Reduce the four low/high product pairs in two vector rounds.
        BitXor(output, output, upperProducts, 4U * count);
        BitXor(output, output, output[2U * count], 2U * count);
        auto high = output[count];
        ShiftByteNibble(high, source, count);
        BitXor(output, output, high, count);
    }

    LocalTensor<uint8_t> rawIo_;
    GlobalTensor<uint8_t> aGlobal_;
    GlobalTensor<uint8_t> bGlobal_;
    GlobalTensor<uint8_t> cGlobal_;
    LocalTensor<uint32_t> temporary1_;
    LocalTensor<uint32_t> xorScratch_;
    LocalTensor<uint32_t> xorUnion_;
    LocalTensor<uint32_t> byteOnes_;
    LocalTensor<uint32_t> byteLowMask_;
    LocalTensor<uint32_t> byteHighMask_;
    LocalTensor<uint32_t> byteNibbleMask_;
    uint32_t begin_ = 0;
};

}  // namespace NsGf2kMulSquare

#endif
