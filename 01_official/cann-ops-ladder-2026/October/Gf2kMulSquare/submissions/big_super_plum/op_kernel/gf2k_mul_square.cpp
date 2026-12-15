/*!
 * \file gf2k_mul_square.cpp
 * \brief Gf2kMulSquare operator kernel entry point
 */

#include "gf2k_mul_square.h"

template <uint32_t schMode>
__global__ __aicore__ void gf2k_mul_square(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Gf2kMulSquareTilingData);
    if constexpr (schMode == 128U || schMode == 129U) {
        NsGf2kMulSquare::RunK128Pair<schMode == 129U>(a, b, c);
        return;
    }
    if constexpr (schMode >= 80U && schMode < 128U) {
        constexpr uint32_t sub = (schMode - 80U) % 16U, family = (schMode - 80U) / 16U;
        constexpr uint32_t rows = (1U + sub / 2U) * (1U << 17) - sub % 2U;
        const uint32_t blocks = static_cast<uint32_t>(AscendC::GetBlockNum());
        Gf2kMulSquareTilingData span{};
        span.n = rows; span.coreNum = blocks;
        if constexpr (family == 2U) {
            // The striped GF128 bulk engine needs only n and its real grid.
            NsGf2kMulSquare::RunK128Mul2048(a,b,c,span);
        } else {
            constexpr uint32_t align = rows >= (1U << 19) ? 4096U : 512U;
            constexpr uint32_t stride20 = ((rows + 19U) / 20U + align - 1U) / align * align;
            constexpr uint32_t grid20 = (rows + stride20 - 1U) / stride20;
            const uint32_t stride = blocks == grid20 ? stride20 :
                ((rows + blocks - 1U) / blocks + align - 1U) / align * align;
            span.rowsPerCore = stride;
            const bool full = blocks == grid20 &&
                static_cast<uint32_t>(AscendC::GetBlockIdx()) < rows / stride20;
            if constexpr (family == 0U) {
                if (full) NsGf2kMulSquare::RunK8Mul<stride20>(a,b,c,{});
                else NsGf2kMulSquare::RunK8Mul(a,b,c,span);
            } else {
                if (full) NsGf2kMulSquare::RunK8Square<stride20>(a,c,{});
                else NsGf2kMulSquare::RunK8Square(a,c,span);
            }
        }
        return;
    }
    if constexpr (schMode >= 64U && schMode < 80U) {
        constexpr uint32_t layout = (schMode - 64U) / 4U;
        constexpr uint32_t trim = (schMode - 64U) % 4U;
        constexpr uint32_t stride = layout == 0U ? 3584U : layout == 1U ? 896U : layout == 2U ? 13312U : 3328U;
        constexpr uint32_t quantum = layout == 0U ? 4096U : layout == 1U ? 1024U : layout == 2U ? 16384U : 4096U;
        static_assert(stride <= quantum, "at most one aligned endpoint per last block");
        const uint32_t blocks = static_cast<uint32_t>(AscendC::GetBlockNum());
        const bool last = static_cast<uint32_t>(AscendC::GetBlockIdx()) + 1U == blocks;
        Gf2kMulSquareTilingData span{};
        span.n = ((blocks * stride + trim) & ~(quantum - 1U)) - trim;
        span.rowsPerCore = stride;
        span.coreNum = blocks;
        if constexpr (layout == 0U) {
            if (last) NsGf2kMulSquare::RunK8MulDilated(a,b,c,span);
            else NsGf2kMulSquare::RunK8MulDilated<stride>(a,b,c,{});
        } else if constexpr (layout == 1U) {
            if (last) NsGf2kMulSquare::RunK128SquareSingleTile(a,c,span);
            else NsGf2kMulSquare::RunK128SquareSingleTile<stride>(a,c,{});
        } else if constexpr (layout == 2U) {
            if (last) NsGf2kMulSquare::RunK8Square(a,c,span);
            else NsGf2kMulSquare::RunK8Square<stride>(a,c,{});
        } else {
            if (last) NsGf2kMulSquare::RunK128Square(a,c,span);
            else NsGf2kMulSquare::RunK128Square<stride>(a,c,{});
        }
        return;
    }
    if constexpr (schMode == 14U) {
        NsGf2kMulSquare::RunK8MulOneByte(a, b, c);
        return;
    } else if constexpr (schMode == 15U) {
        NsGf2kMulSquare::RunK128MulFullB256(a, b, c);
        return;
    } else if constexpr (schMode == 16U) {
        NsGf2kMulSquare::RunK8MulDilated<1024U>(a, b, c, {});
        return;
    } else if constexpr (schMode == 17U) {
        NsGf2kMulSquare::RunK8Square<4096U>(a, c, {});
        return;
    } else if constexpr (schMode == 18U) {
        NsGf2kMulSquare::RunK128SquareSingleTile<1024U>(a, c, {});
        return;
    } else if constexpr (schMode == 23U) {
        NsGf2kMulSquare::RunK8MulDilated<4096U>(a, b, c, {});
        return;
    } else if constexpr (schMode >= 24U && schMode < 32U) {
        NsGf2kMulSquare::RunK128MulShard8(a, b, c, schMode - 23U);
        return;
    } else if constexpr (schMode >= 32U && schMode < 64U) {
        NsGf2kMulSquare::RunK128SquareShard32(a, c, schMode - 31U);
        return;
    } else if constexpr (schMode >= 19U && schMode <= 22U) {
        if (AscendC::GetBlockIdx() + 1 < AscendC::GetBlockNum()) {
            if constexpr (schMode == 19U) {
                NsGf2kMulSquare::RunK8MulDilated<3584U>(a, b, c, {});
            } else if constexpr (schMode == 20U) {
                NsGf2kMulSquare::RunK128SquareSingleTile<896U>(a, c, {});
            } else if constexpr (schMode == 21U) {
                NsGf2kMulSquare::RunK8Square<13312U>(a, c, {});
            } else {
                NsGf2kMulSquare::RunK128Square<3328U>(a, c, {});
            }
            return;
        }
    }
    GET_TILING_DATA_WITH_STRUCT(Gf2kMulSquareTilingData, td, tiling);
    (void)workspace;

    if constexpr (schMode == 0U) {
        NsGf2kMulSquare::RunTinyK8Mul(a, b, c, td);
    } else if constexpr (schMode == 1U || schMode == 21U) {
        NsGf2kMulSquare::RunK8Square(a, c, td);
    } else if constexpr (schMode == 2U) {
        NsGf2kMulSquare::RunK8Mul(a, b, c, td);
    } else if constexpr (schMode == 3U || schMode == 22U) {
        NsGf2kMulSquare::RunK128Square(a, c, td);
    } else if constexpr (schMode == 4U) {
        NsGf2kMulSquare::RunK128MulB256OneShot(a, b, c, td);
    } else if constexpr (schMode == 5U) {
        NsGf2kMulSquare::RunK128Mul2048(a, b, c, td);
    } else if constexpr (schMode == 6U) {
        NsGf2kMulSquare::RunK128MulSmall<512U>(a, b, c, td);
    } else if constexpr (schMode == 7U) {
        NsGf2kMulSquare::RunK128MulNib64(a, b, c, td);
    } else if constexpr (schMode == 8U || schMode == 19U) {
        NsGf2kMulSquare::RunK8MulDilated(a, b, c, td);
    } else if constexpr (schMode == 9U) {
        NsGf2kMulSquare::RunTinyK128Mul1(a, b, c, td);
    } else if constexpr (schMode == 10U) {
        NsGf2kMulSquare::RunTinyK128Mul(a, b, c, td);
    } else if constexpr (schMode == 11U) {
        NsGf2kMulSquare::RunTinyK8Sq(a, c, td);
    } else if constexpr (schMode == 12U) {
        NsGf2kMulSquare::RunTinyK128Sq(a, c, td);
    } else if constexpr (schMode == 13U || schMode == 20U) {
        NsGf2kMulSquare::RunK128SquareSingleTile(a, c, td);
    }
}
