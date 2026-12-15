#include "gf2k_mul_square.h"
#include "gf2k_mul_square_k8sq_raw.h"
#include "gf2k_mul_square_byte_raw_gen.h"
#include "gf2k_mul_square_byte_aligned.h"

template <uint32_t FirstRows, uint32_t SecondRows>
__aicore__ __attribute__((noinline, aligned(4096))) void RunFullSpanByteMultiply(GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    NsGf2kMulSquare::Gf2kByteMulRaw op;
    op.ProcessPhasedStream<FirstRows, SecondRows, false, false>(a, b, c);
}

template <uint32_t FirstRows, uint32_t SecondRows>
__aicore__ __attribute__((noinline, aligned(4096))) void RunFoldedByteMultiply(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tiling)
{
    NsGf2kMulSquare::Gf2kByteMulRaw op;
    if (AscendC::GetBlockIdx() + 1U == AscendC::GetBlockNum()) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> words;
        words.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        op.ProcessPhasedTail<FirstRows, SecondRows, false, true>(a, b, c, words.GetValue(0U));
    } else {
        op.ProcessPhasedStream<FirstRows, SecondRows, false, false, true>(a, b, c);
    }
}

template <uint32_t FirstRows, uint32_t SecondRows>
__aicore__ __attribute__((noinline, aligned(4096))) void RunCompactFoldedByteMultiply(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tiling)
{
    NsGf2kMulSquare::Gf2kByteMulRaw op;
    if (AscendC::GetBlockIdx() + 1U == AscendC::GetBlockNum()) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> words;
        words.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        op.ProcessCompactFoldTail<FirstRows + SecondRows>(a, b, c, words.GetValue(0U));
    } else {
        op.ProcessPhasedStream<FirstRows, SecondRows, false, false, true>(a, b, c);
    }
}

template <uint32_t schMode>
__global__ __aicore__ void gf2k_mul_square(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    // TPipe initializes the queued entries, while static tensors need an
    // explicit device-state initialization before they use the pipelines.
    if constexpr (schMode == 3U || schMode == 6U || (schMode >= 8U && schMode != 80U)) {
        AscendC::InitSocState();
    }
    if constexpr (schMode >= kScalarByteFirstMode && schMode < kScalarByteModeEnd) {
        constexpr uint32_t mode = schMode - kScalarByteFirstMode;
        NsGf2kMulSquare::ProcessScalarBytes<mode / 2U + 1U, mode % 2U != 0U>(a, b, c);
    } else if constexpr (schMode == kDenseSquareFullTileMode) {
        NsGf2kMulSquare::Gf2kMulSquare<128U, true, false, false> op;
        op.ProcessDenseSquare<kDenseSquareFullTileRows, true>(a, c, nullptr);
    } else if constexpr (schMode == kDenseSquareCompactTilingMode) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint64_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(tiling));
        const uint64_t payload = tilingWords.GetValue(0U);
        NsGf2kMulSquare::Gf2kMulSquare<128U, true, false, false> op;
        op.ProcessDenseSquare<0U, true, true>(a, c, nullptr, payload);
    } else if constexpr (schMode == kDenseSquarePairedTileMode) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint64_t> words;
        words.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(tiling));
        NsGf2kMulSquare::Gf2kMulSquare<128U, true, false, false> op;
        op.ProcessDenseSquarePaired(a, c, words.GetValue(0U));
    } else if constexpr (schMode == 3U || schMode == 73U || schMode == kDenseSquareSingleTileMode) {
        // Dense GF(2^128) squares stream complete transpose tiles directly.
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        Gf2kMulSquareTilingData tilingData;
        tilingData.rowCount = tilingWords.GetValue(0U);
        tilingData.blockCount = tilingWords.GetValue(1U);
        if constexpr (schMode != 3U) {
            tilingData.ubFactor = tilingWords.GetValue(2U);
        }
        NsGf2kMulSquare::Gf2kMulSquare<128U, true, false, false> op;
        if constexpr (schMode == 3U) {
            op.ProcessStreamingSquare(a, c, &tilingData);
        } else {
            op.ProcessDenseSquare<0U, schMode == kDenseSquareSingleTileMode>(a, c, &tilingData);
        }
    } else if constexpr (schMode >= 8U && schMode <= 71U) {
        constexpr uint32_t rowCount = schMode - 7U;
        NsGf2kMulSquare::ProcessSmallRows<rowCount>(a, b, c);
    } else if constexpr (schMode == kShortMultiplyFallbackMode) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> words;
        words.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        NsGf2kMulSquare::ProcessSmallRows<0U, false>(a, b, c, words.GetValue(0U));
    } else if constexpr (schMode <= 71U && schMode != 6U) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        // This entry uses only the first three words of the tiling block.
        AscendC::GlobalTensor<uint32_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        Gf2kMulSquareTilingData tilingData;
        tilingData.rowCount = tilingWords.GetValue(0U);
        tilingData.blockCount = tilingWords.GetValue(1U);
        tilingData.ubFactor = static_cast<int64_t>(tilingWords.GetValue(2U));
        NsGf2kMulSquare::Gf2kMulSquare<(schMode % 4U < 2U ? 8U : 128U),
                                      (schMode % 2U != 0U), (schMode >= 4U)> op;
        op.Init(a, b, c, &tilingData);
        op.Process();
    } else if constexpr (schMode == 6U) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        Gf2kMulSquareTilingData tilingData;
        tilingData.rowCount = tilingWords.GetValue(0U);
        tilingData.blockCount = tilingWords.GetValue(1U);
        tilingData.ubFactor = static_cast<int64_t>(tilingWords.GetValue(2U));
        NsGf2kMulSquare::Gf2kByteMulRaw op;
        op.Init(a, b, c, &tilingData);
        op.Process();
    } else if constexpr (schMode == 72U) {
        NsGf2kMulSquare::Gf2kByteMulRaw op;
        op.InitAligned(a, b, c);
        op.ProcessAligned();
    } else if constexpr (schMode == 74U) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        Gf2kMulSquareTilingData tilingData;
        tilingData.rowCount = tilingWords.GetValue(0U);
        tilingData.blockCount = tilingWords.GetValue(1U);
        tilingData.ubFactor = static_cast<int64_t>(tilingWords.GetValue(2U));
        NsGf2kMulSquare::Gf2kK8SquareRaw<false> op;
        op.Init(a, b, c, &tilingData);
        op.Process();
    } else if constexpr (schMode == 75U) {
        NsGf2kMulSquare::Gf2kK8SquareRegion op;
        op.ProcessAligned<kAlignedByteSquareTileRows>(a, c);
    } else if constexpr (schMode == 76U || schMode == 77U) {
        if constexpr (schMode == 77U) {
            REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
            if (AscendC::GetBlockIdx() + 1U == AscendC::GetBlockNum()) {
                AscendC::GlobalTensor<uint32_t> tilingWords;
                tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
                NsGf2kMulSquare::Gf2kK8SquareRaw<true> tail;
                const uint32_t remaining = tilingWords.GetValue(0U) -
                    AscendC::GetBlockIdx() * kWideByteSquareTileRows;
                tail.ProcessUniform<true, kWideByteSquareTileRows, true>(a, c, remaining);
                return;
            }
        }
        NsGf2kMulSquare::Gf2kK8SquareRaw<true> op;
        op.ProcessUniform<true, kWideByteSquareTileRows>(a, c);
    } else if constexpr (schMode == 78U || schMode == kAlignedByteMediumMode || schMode == kNarrowByteMultiplyMode) {
        constexpr uint32_t tileRows = schMode == kAlignedByteMediumMode ? kAlignedByteMediumTileRows :
            (schMode == kNarrowByteMultiplyMode ? kNarrowByteMultiplyRows : kAlignedByteMultiplyTileRows);
        NsGf2kMulSquare::Gf2kByteMulAlignedTile<tileRows> op;
        op.Init(a, b, c);
        op.Process();
    } else if constexpr (schMode == kShortSquareVectorMode) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        NsGf2kMulSquare::Gf2kMulSquare<128U, true, true, false> op;
        op.ProcessCompactSquare(a, c, tilingWords.GetValue(0U));
    } else if constexpr (schMode == 79U) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        NsGf2kMulSquare::ProcessScalar128Square(a, c, tilingWords.GetValue(0U));
    } else if constexpr (schMode == kWideSingleTileMode) {
        NsGf2kMulSquare::Gf2kMulSquare<128U, false, false, false> op;
        op.ProcessWideSingleTile(a, b, c);
    } else if constexpr (schMode == kWideShortTileMode) {
        NsGf2kMulSquare::Gf2kMulSquare<128U, false, false, false> op;
        op.ProcessWideSingleTile<kWideShortTileRows, kWideShortTileRows>(a, b, c);
    } else if constexpr (schMode == kWideSingleTailMode) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        NsGf2kMulSquare::Gf2kMulSquare<128U, false, false, false> op;
        const uint32_t block = AscendC::GetBlockIdx();
        if (block + 1U == AscendC::GetBlockNum()) {
            AscendC::GlobalTensor<uint32_t> tilingWords;
            tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
            const uint32_t count = tilingWords.GetValue(0U) - block * kWideSingleTileRows;
            if (count <= kDenseSquareVectorRows) {
                op.ProcessWideSingleTile<kDenseSquareVectorRows>(a, b, c, count);
            } else if (count <= 2U * kDenseSquareVectorRows) {
                op.ProcessWideSingleTile<2U * kDenseSquareVectorRows>(a, b, c, count);
            } else {
                op.ProcessWideSingleTile(a, b, c, count);
            }
        } else {
            op.ProcessWideSingleTile(a, b, c);
        }
    } else if constexpr (schMode == kByteSquareUniformMode) {
        NsGf2kMulSquare::Gf2kK8SquareRaw<true> op;
        op.ProcessUniformTile(a, c);
    } else if constexpr (schMode == kByteSquareRegionMode) {
        NsGf2kMulSquare::Gf2kK8SquareRegion op;
        op.Process(a, c);
    } else if constexpr (schMode == kByteSquareBalancedRegionMode) {
        NsGf2kMulSquare::Gf2kK8SquareRaw<true> op;
        op.ProcessUniform(a, c);
    } else if constexpr (schMode == kByteSquareBankedRegionMode) {
        NsGf2kMulSquare::Gf2kK8SquareRaw<true> op;
        op.ProcessUniform<true>(a, c);
    } else if constexpr (schMode == kByteMulStreamMode) {
        NsGf2kMulSquare::Gf2kByteMulRaw op;
        if (AscendC::GetBlockIdx() + 1U == AscendC::GetBlockNum()) {
            REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
            AscendC::GlobalTensor<uint32_t> words;
            words.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
            op.ProcessRemainder<kByteMulStreamCoreRows, kByteMulStreamFirstRows>(a, b, c, words.GetValue(0U));
        } else {
            op.ProcessUniform<kByteMulStreamCoreRows>(a, b, c);
        }
    } else if constexpr (schMode == kByteFoldMode) {
        RunFoldedByteMultiply<kByteFoldFirstRows, kByteFoldSecondRows>(a, b, c, tiling);
    } else if constexpr (schMode == kByteCompactTailFoldMode) {
        RunCompactFoldedByteMultiply<kByteFoldFirstRows, kByteFoldSecondRows>(a, b, c, tiling);
    } else if constexpr (schMode == kBytePhasedFullSpanMode) {
        RunFullSpanByteMultiply<kBytePhasedFirstRows, kBytePhasedSecondRows>(a, b, c);
    } else if constexpr (schMode == kBytePhasedMode || schMode == kByteParallelMode) {
        constexpr uint32_t firstRows = schMode == kByteParallelMode ? kByteParallelFirstRows : kBytePhasedFirstRows;
        constexpr uint32_t secondRows = schMode == kByteParallelMode ? kByteParallelSecondRows : kBytePhasedSecondRows;
        NsGf2kMulSquare::Gf2kByteMulRaw op;
        if (AscendC::GetBlockIdx() + 1U == AscendC::GetBlockNum()) {
            REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
            AscendC::GlobalTensor<uint32_t> words;
            words.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
            op.ProcessPhasedTail<firstRows, secondRows>(a, b, c, words.GetValue(0U));
        } else {
            op.ProcessPhasedFull<firstRows, secondRows>(a, b, c);
        }
    } else if constexpr (schMode == 80U) {
        REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
        AscendC::GlobalTensor<uint32_t> tilingWords;
        tilingWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling));
        Gf2kMulSquareTilingData tilingData;
        tilingData.rowCount = tilingWords.GetValue(0U);
        tilingData.blockCount = tilingWords.GetValue(1U);
        tilingData.ubFactor = tilingWords.GetValue(2U);
        NsGf2kMulSquare::Gf2kMulSquare<128U, false, false, true, true> op;
        op.Init(a, b, c, &tilingData);
        op.Process();
    }
}
