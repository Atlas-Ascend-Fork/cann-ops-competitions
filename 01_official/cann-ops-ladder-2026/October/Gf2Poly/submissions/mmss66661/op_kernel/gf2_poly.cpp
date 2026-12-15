#include "gf2_poly.h"
#include "gf2_poly_tiling_key.h"

// CANN names each generated wrapper by its index in the tiling selection list.
#if defined(auto_gen_gf2_poly_kernel) && defined(TILING_KEY_VAR) && \
    (TILING_KEY_VAR == 58 || TILING_KEY_VAR == 59 || TILING_KEY_VAR == 60)
extern "C" __attribute__((cce_kernel, aligned(256), section(".text.gf2poly_additions"))) __aicore__
void auto_gen_gf2_poly_kernel(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);
#elif defined(auto_gen_gf2_poly_kernel) && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 61
extern "C" __attribute__((cce_kernel, aligned(256), section(".text.gf2poly_key_major_fold"))) __aicore__
void auto_gen_gf2_poly_kernel(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);
#endif

namespace {
__aicore__ __attribute__((noinline, aligned(256), section(".text.gf2poly_additions"))) void RunAlignedBroadcastReduce32(
    GM_ADDR input, GM_ADDR modulus, GM_ADDR output, uint32_t begin, uint32_t end)
{
    NsGf2Poly::WideReduce<4U> kernel;
    kernel.Run<false, true>(input, modulus, output, begin, end);
}

__aicore__ __attribute__((noinline, aligned(256), section(".text.gf2poly_additions"))) void RunAlignedDualWordFold64(
    GM_ADDR first, GM_ADDR second, GM_ADDR modulus, GM_ADDR output, uint32_t begin, uint32_t end)
{
    NsGf2Poly::WideMul<8U, true> kernel;
    kernel.template Run<false, true, NsGf2Poly::kInPlaceFoldRows64, false, false, false,
                        false, true, true>(first, second, modulus, output, begin, end);
}
}

namespace {
__aicore__ __attribute__((noinline, aligned(256), section(".text.gf2poly_additions"))) void RunAlignedSharedOutputByteProduct(
    GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t rows, uint32_t begin, uint32_t end)
{
    NsGf2Poly::Kernel<1U, NsGf2Poly::kMul>::RunSustainedByteProduct<true>(a, b, y, rows, {begin, end});
}
}

template <uint32_t schMode>
__global__ __aicore__ void gf2_poly(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly,
                                  GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Gf2PolyTilingData);
    // Read the tiling scalars without a separate DMA.
    const auto* fields = reinterpret_cast<__gm__ uint32_t*>(tiling);
    if constexpr (schMode == NsGf2Poly::kSingleByteMulReduceKey) {
        AscendC::InitSocState();
        NsGf2Poly::RunSingleByteMulReduce(a, b, mod_poly, y);
    } else if constexpr (schMode == NsGf2Poly::kPlannedByteProductKey ||
                         schMode == NsGf2Poly::kSharedOutputByteProductKey) {
        AscendC::InitSocState();
        constexpr uint32_t Group = NsGf2Poly::kSustainedByteProductGroupRows;
        const uint32_t rows = fields[0];
        const uint32_t baseRows = fields[4];
        const uint32_t extraBlocks = fields[5];
        const uint32_t block = AscendC::GetBlockIdx();
        const bool hasExtra = block < extraBlocks;
        const uint32_t begin = block * baseRows + (hasExtra ? block : extraBlocks) * Group;
        const uint32_t limit = begin + baseRows + (hasExtra ? Group : 0U);
        const uint32_t end = limit < rows ? limit : rows;
        if constexpr (schMode == NsGf2Poly::kSharedOutputByteProductKey) {
            RunAlignedSharedOutputByteProduct(a, b, y, rows, begin, end);
        } else {
            NsGf2Poly::Kernel<1U, NsGf2Poly::kMul>::RunSustainedByteProduct(a, b, y, rows, {begin, end});
        }
    } else if constexpr (schMode == NsGf2Poly::kFullInPlaceProduct128Key) {
        constexpr uint32_t Rows = NsGf2Poly::kLargeSingleTileMul128Rows;
        const uint32_t begin = static_cast<uint32_t>(AscendC::GetBlockIdx()) * Rows;
        NsGf2Poly::InPlaceWideFold<Rows>::RunFullInPlaceProduct128(a, b, y, begin);
    } else if constexpr (schMode == NsGf2Poly::kFullCompactFold64Key) {
        constexpr uint32_t Rows = NsGf2Poly::kCompactFusedRows64;
        const uint32_t begin = static_cast<uint32_t>(AscendC::GetBlockIdx()) * Rows;
        NsGf2Poly::InPlaceWideFold<Rows, 8U, true>::RunFullCompact(a, b, mod_poly, y, begin);
    } else if constexpr (schMode == NsGf2Poly::kSingleTileProduct64Key ||
                         schMode == NsGf2Poly::kAlignedBankedProduct64Key) {
        constexpr bool AlignedBanked = schMode == NsGf2Poly::kAlignedBankedProduct64Key;
        constexpr uint32_t Rows = NsGf2Poly::kSingleTileProductRows64;
        const uint32_t rows = fields[0];
        const uint32_t group = AlignedBanked ? NsGf2Poly::kProduct64OutputGroupRows : fields[2];
        const uint32_t baseRows = fields[4];
        const uint32_t extraBlocks = fields[5];
        const uint32_t block = AscendC::GetBlockIdx();
        const bool hasExtra = block < extraBlocks;
        const uint32_t begin = block * baseRows + (hasExtra ? block : extraBlocks) * group;
        const uint32_t limit = begin + baseRows + (hasExtra ? group : 0U);
        const uint32_t end = limit < rows ? limit : rows;
        if (begin < end) {
            NsGf2Poly::InPlaceWideFold<Rows, 8U>::RunSingleTileProduct<true, AlignedBanked, AlignedBanked>(
                a, b, y, begin, end);
        }
    } else if constexpr (schMode == NsGf2Poly::kRegionalHornerReduce256Key) {
        constexpr uint32_t Rows = NsGf2Poly::kHornerReduce256Rows;
        constexpr uint32_t RegionTiles = NsGf2Poly::kHornerReduce256RegionTiles;
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t region = block / RegionTiles;
        const uint32_t tile = block % RegionTiles;
        const uint32_t begin = region * NsGf2Poly::kHornerReduce256RegionRows + tile * Rows;
        const uint32_t count = tile + 1U == RegionTiles ? NsGf2Poly::kHornerReduce256RegionTail : Rows;
        NsGf2Poly::WideReduce<32U, Rows>::RunPrefetchedHornerTile(t, mod_poly, y, begin, begin + count);
    } else if constexpr (schMode == NsGf2Poly::kPrefetchedHornerReduce256Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::WideReduce<32U, NsGf2Poly::kHornerReduce256Rows>::RunPrefetchedHornerTile(
                t, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kBroadcastBasisReduce32Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            RunAlignedBroadcastReduce32(t, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kTwoTileSparseReduce64Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::WideReduce<8U> kernel;
            kernel.Run<true>(t, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kBatchedFused256Key || schMode == NsGf2Poly::kBankedFold256Key ||
                         schMode == NsGf2Poly::kPairedOutputFold256Key) {
        constexpr bool PairedOutput = schMode == NsGf2Poly::kPairedOutputFold256Key;
        constexpr bool BankedFold = schMode == NsGf2Poly::kBankedFold256Key || PairedOutput;
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::WideMul<32U, true> kernel;
            kernel.template Run<false, false, NsGf2Poly::kInPlaceFoldRows64, true, BankedFold, false, PairedOutput>(
                a, b, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kShortMul256Key) {
        NsGf2Poly::RunShortMul256(a, b, y, fields[0]);
    } else if constexpr (schMode == NsGf2Poly::kPackedShortMul256Key) {
        NsGf2Poly::RunShortMul256<uint64_t>(a, b, y, fields[0]);
    } else if constexpr (schMode == NsGf2Poly::kSharedChildShortMul256Key) {
        NsGf2Poly::RunShortMul256<uint64_t, true>(a, b, y, fields[0]);
    } else if constexpr (schMode == NsGf2Poly::kCrtMul256Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::InPlaceCrt256<NsGf2Poly::kReusedChildRows256>::RunFullProduct(a, b, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kInPlaceMul256Key || schMode == NsGf2Poly::kBankedMul256Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            constexpr uint32_t Rows = schMode == NsGf2Poly::kBankedMul256Key ?
                NsGf2Poly::kReusedChildRows256 : NsGf2Poly::kInPlaceMulRows256;
            NsGf2Poly::InPlaceFullProduct256<Rows>::Run(a, b, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kShortByteMulReduceKey) {
        NsGf2Poly::RunShortByteMulReduce(a, b, mod_poly, y, fields[0]);
    } else if constexpr (schMode == NsGf2Poly::kSingleTileMul8Key) {
        NsGf2Poly::Kernel<1U, NsGf2Poly::kMul>::RunSingleTileMul8(a, b, y, fields[0], fields[2]);
    } else if constexpr (schMode == NsGf2Poly::kRangeReduce128Key) {
        const Gf2PolyTilingData data{fields[0], fields[2], fields[4], fields[5]};
        NsGf2Poly::Kernel<16U, NsGf2Poly::kReduce, NsGf2Poly::WideReduceRows(16U), true> kernel;
        kernel.Run(a, b, t, mod_poly, y, data);
    } else if constexpr (schMode == NsGf2Poly::kLargeFused64Key) {
        const Gf2PolyTilingData data{fields[0], fields[2], fields[4], fields[5]};
        NsGf2Poly::Kernel<8U, NsGf2Poly::kMulReduce> kernel;
        kernel.Run(a, b, t, mod_poly, y, data);
    } else if constexpr (schMode == NsGf2Poly::kInPlaceCompactFold64Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::InPlaceWideFold<NsGf2Poly::kCompactFusedRows64, 8U, true>::RunCompact(
                a, b, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kInPlaceStreamFold64Key ||
                         schMode == NsGf2Poly::kGroupedStreamFold64Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            constexpr bool Grouped = schMode == NsGf2Poly::kGroupedStreamFold64Key;
            NsGf2Poly::WideMul<8U, true> kernel;
            if (fields[4] > NsGf2Poly::kInPlaceFoldRows64) {
                kernel.template Run<false, true, NsGf2Poly::kWideInPlaceFoldRows64, false, false, false, false, Grouped>(
                    a, b, mod_poly, y, range.begin, range.end);
                return;
            }
            kernel.template Run<false, true, NsGf2Poly::kInPlaceFoldRows64, false, false, false, false, Grouped>(
                a, b, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kInPlaceFold128Key ||
                         schMode == NsGf2Poly::kBatchedChildFold128Key) {
        constexpr bool BatchChildren = schMode == NsGf2Poly::kBatchedChildFold128Key;
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::WideMul<16U, true> kernel;
            kernel.Run<true, false, NsGf2Poly::kInPlaceFoldRows64, false, false, BatchChildren>(
                a, b, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kInPlaceFused32Key || schMode == NsGf2Poly::kBankedFused32Key ||
                         schMode == NsGf2Poly::kWideBankedFused32Key) {
        constexpr bool LongStream = schMode == NsGf2Poly::kWideBankedFused32Key;
        constexpr uint32_t Rows = LongStream ?
            NsGf2Poly::kWideInPlaceFusedRows32 : NsGf2Poly::kInPlaceFusedRows32;
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            using Product = NsGf2Poly::InPlaceWideFold<Rows, 4U>;
            Product::template RunNarrow<true, schMode != NsGf2Poly::kInPlaceFused32Key, LongStream>(
                a, b, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kInPlaceMul32Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::InPlaceWideFold<NsGf2Poly::kInPlaceMulRows32, 4U>::template RunNarrow<false>(
                a, b, nullptr, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kKeyMajorFold64Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            NsGf2Poly::WideMul<8U, true> kernel;
            kernel.template Run<false, true, NsGf2Poly::kInPlaceFoldRows64, false, false, false,
                                false, true, true, true>(a, b, mod_poly, y, range.begin, range.end);
        }
    } else if constexpr (schMode == NsGf2Poly::kFiveBlockFold64Key) {
        const auto range = NsGf2Poly::RowsForBlock(fields[0], fields[2]);
        if (range.begin < range.end) {
            if (fields[4] == NsGf2Poly::kInPlaceFoldRows64) {
                RunAlignedDualWordFold64(a, b, mod_poly, y, range.begin, range.end);
            } else {
                NsGf2Poly::WideMul<8U, true> kernel;
                kernel.template Run<false, true, NsGf2Poly::kWideInPlaceFoldRows64, false, false, false,
                                    false, true>(a, b, mod_poly, y, range.begin, range.end);
            }
        }
    } else if constexpr (schMode == NsGf2Poly::kSingleTailReduce128Key) {
        NsGf2Poly::Kernel<16U, NsGf2Poly::kReduce>::RunShortReduce<true, true, true>(t, mod_poly, y, 0U);
    } else if constexpr (schMode == NsGf2Poly::kFourRowReduce128Key) {
        NsGf2Poly::Kernel<16U, NsGf2Poly::kReduce>::RunShortReduce<true>(t, mod_poly, y, fields[0]);
    } else if constexpr (schMode >= NsGf2Poly::kShortReduce64Key &&
                         schMode <= NsGf2Poly::kShortReduce256Key) {
        constexpr uint32_t width = 8U << (schMode - NsGf2Poly::kShortReduce64Key);
        NsGf2Poly::Kernel<width, NsGf2Poly::kReduce>::RunShortReduce(t, mod_poly, y, fields[0]);
    } else {
        const Gf2PolyTilingData data{fields[0], fields[2], fields[4], fields[5]};
        if constexpr (schMode == NsGf2Poly::kPaddedReduce128Key) {
            NsGf2Poly::Kernel<16U, NsGf2Poly::kReduce, NsGf2Poly::WideReduceRows(16U), true> kernel;
            kernel.Run(a, b, t, mod_poly, y, data);
        } else if constexpr (schMode == NsGf2Poly::kHornerReduce256Key) {
            NsGf2Poly::Kernel<32U, NsGf2Poly::kReduce, NsGf2Poly::kHornerReduce256Rows> kernel;
            kernel.Run(a, b, t, mod_poly, y, data);
        } else if constexpr (schMode == NsGf2Poly::kSustainedByteProductKey) {
            const uint32_t rows = fields[0];
            NsGf2Poly::Kernel<1U, NsGf2Poly::kMul>::RunSustainedByteProduct(
                a, b, y, rows, NsGf2Poly::RowsForBlock(rows, fields[2]));
        } else if constexpr (schMode == NsGf2Poly::kHalfwordByteReduceKey ||
                             schMode == NsGf2Poly::kPackedHalfwordByteReduceKey ||
                             schMode == NsGf2Poly::kInitializedHalfwordByteReduceKey ||
                             schMode == NsGf2Poly::kInitializedPackedHalfwordByteReduceKey) {
            if constexpr (schMode == NsGf2Poly::kInitializedHalfwordByteReduceKey ||
                          schMode == NsGf2Poly::kInitializedPackedHalfwordByteReduceKey) {
                AscendC::InitSocState();
            }
            constexpr bool Packed = schMode == NsGf2Poly::kPackedHalfwordByteReduceKey ||
                                    schMode == NsGf2Poly::kInitializedPackedHalfwordByteReduceKey;
            NsGf2Poly::Kernel<1U, NsGf2Poly::kReduce, 0U, false, true, Packed>::RunHalfwordByteStream(
                t, mod_poly, y, data.totalNum, data.blockFactor);
        } else {
            constexpr uint32_t index = (schMode - 1U) / 3U;
            constexpr uint32_t width = index == 0 ? 1U : 1U << (index + 1U);
            constexpr uint32_t mode = (schMode - 1U) % 3U;
            NsGf2Poly::Kernel<width, mode> kernel;
            kernel.Run(a, b, t, mod_poly, y, data);
        }
    }
}
