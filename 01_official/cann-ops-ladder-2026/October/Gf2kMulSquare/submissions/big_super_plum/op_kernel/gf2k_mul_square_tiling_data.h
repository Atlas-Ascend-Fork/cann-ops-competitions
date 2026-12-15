/*!
 * \file gf2k_mul_square_tiling_data.h
 * \brief Tiling data struct for Gf2kMulSquare
 */

#ifndef _GF2KMULSQUARE_TILING_DATA_H_
#define _GF2KMULSQUARE_TILING_DATA_H_

#include <cstdint>

struct Gf2kMulSquareTilingData {
    int64_t n = 0;           // number of rows
    int64_t coreNum = 1;     // active AIV cores
    int64_t rowsPerCore = 0; // rows assigned per core (aligned for 32B GM writes)
    int32_t k = 8;           // 8 or 128
    int32_t isSquare = 0;    // 0 = mul, 1 = square
};

#endif
