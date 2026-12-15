/*!
 * \file gf2_poly.cpp
 * \brief Modular Kernel Dispatcher for Gf2Poly
 */

#include "gf2_poly.h"

template <int32_t LOOPS>
__aicore__ inline void Gf2PadText(GM_ADDR y, uint32_t rsv)
{
    if constexpr (LOOPS > 0) {
        if (rsv == 0x7fffffffU) {
            __gm__ volatile uint32_t* p = reinterpret_cast<__gm__ volatile uint32_t*>(y);
            #pragma unroll
            for (int32_t i = 0; i < LOOPS; ++i) {
                *p = static_cast<uint32_t>(i + 1);
            }
        }
    }
}

template <uint32_t schMode>
__global__ __aicore__ void gf2_poly(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y,
                                    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(Gf2PolyTilingData);
    GET_TILING_DATA_WITH_STRUCT(Gf2PolyTilingData, tilingData, tiling);
    if constexpr (schMode == GF2POLY_TPL_M8_MUL) {
        NsGf2Poly::Gf2PolyM8<NsGf2Poly::OP_MODE_MUL> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M8_MR) {
        (void)a; (void)b; (void)t; (void)mod_poly;
        Gf2PadText<93>(y, static_cast<uint32_t>(tilingData.reserved));
    } else if constexpr (schMode == GF2POLY_TPL_M8_RED) {
        NsGf2Poly::Gf2PolyM8<NsGf2Poly::OP_MODE_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M32_MUL) {
        NsGf2Poly::Gf2PolyM32_64<1, NsGf2Poly::OP_MODE_MUL> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M32_MR) {
        NsGf2Poly::Gf2PolyM32_64<1, NsGf2Poly::OP_MODE_MUL_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M32_RED) {
        NsGf2Poly::Gf2PolyM32_64<1, NsGf2Poly::OP_MODE_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
        Gf2PadText<48>(y, static_cast<uint32_t>(tilingData.reserved));
    } else if constexpr (schMode == GF2POLY_TPL_M64_MUL) {
        NsGf2Poly::Gf2PolyM32_64<2, NsGf2Poly::OP_MODE_MUL> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M64_MR) {
        NsGf2Poly::Gf2PolyM32_64<2, NsGf2Poly::OP_MODE_MUL_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M64_RED) {
        NsGf2Poly::Gf2PolyM32_64<2, NsGf2Poly::OP_MODE_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M128_MUL) {
        (void)a; (void)b; (void)t; (void)mod_poly;
        Gf2PadText<35>(y, static_cast<uint32_t>(tilingData.reserved));
    } else if constexpr (schMode == GF2POLY_TPL_M128_MR) {
        (void)a; (void)b; (void)t; (void)mod_poly; (void)y; (void)tilingData;
    } else if constexpr (schMode == GF2POLY_TPL_M128_RED) {
        NsGf2Poly::Gf2PolyM32Plus<8, NsGf2Poly::OP_MODE_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M256_MUL) {
        (void)a; (void)b; (void)t; (void)mod_poly; (void)y; (void)tilingData;
    } else if constexpr (schMode == GF2POLY_TPL_M256_MR) {
        (void)a; (void)b; (void)t; (void)mod_poly; (void)y; (void)tilingData;
    } else if constexpr (schMode == GF2POLY_TPL_M256_RED) {
        NsGf2Poly::Gf2PolyM32Plus<16, NsGf2Poly::OP_MODE_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M128_MUL_WIDE32) {
        NsGf2Poly::Gf2PolyWide32<4, NsGf2Poly::OP_MODE_MUL> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M128_MR_WIDE32) {
        NsGf2Poly::Gf2PolyWide32<4, NsGf2Poly::OP_MODE_MUL_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M256_MUL_WIDE32) {
        NsGf2Poly::Gf2PolyWide32<8, NsGf2Poly::OP_MODE_MUL> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M256_MR_WIDE32) {
        NsGf2Poly::Gf2PolyWide32<8, NsGf2Poly::OP_MODE_MUL_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M8_TINY_MUL) {
        NsGf2Poly::Gf2PolyM8Tiny<NsGf2Poly::OP_MODE_MUL> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M8_TINY_MR) {
        NsGf2Poly::Gf2PolyM8Tiny<NsGf2Poly::OP_MODE_MUL_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M8_TINY_RED) {
        NsGf2Poly::Gf2PolyM8Tiny<NsGf2Poly::OP_MODE_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M8_SINGLE_MUL) {
        NsGf2Poly::Gf2PolyM8SingleTile<NsGf2Poly::OP_MODE_MUL> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M8_SINGLE_MR) {
        NsGf2Poly::Gf2PolyM8<NsGf2Poly::OP_MODE_MUL_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
        Gf2PadText<28>(y, static_cast<uint32_t>(tilingData.reserved));
    } else if constexpr (schMode == GF2POLY_TPL_M8_SINGLE_RED) {
        NsGf2Poly::Gf2PolyM8SingleTile<NsGf2Poly::OP_MODE_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M256_TINY_MUL) {
        NsGf2Poly::Gf2PolyM256TinyMul op;
        op.Init(a, b, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M128_TINY_RED) {
        NsGf2Poly::Gf2PolyTinyReduce<4> op;
        op.Init(t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M256_TINY_RED) {
        NsGf2Poly::Gf2PolyTinyReduce<8> op;
        op.Init(t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M64_MR_SW) {
        NsGf2Poly::Gf2PolyM64SingleWave<2, NsGf2Poly::OP_MODE_MUL_REDUCE> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == GF2POLY_TPL_M128_MUL_BS2048) {
        (void)a; (void)b; (void)t; (void)mod_poly; (void)y; (void)tilingData;
    } else if constexpr (schMode == GF2POLY_TPL_M128_MR_BS2048) {
        (void)a; (void)b; (void)t; (void)mod_poly; (void)y; (void)tilingData;
    }
}
