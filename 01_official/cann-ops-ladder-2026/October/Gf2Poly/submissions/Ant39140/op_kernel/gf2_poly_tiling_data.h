/*!
 * \file gf2_poly_tiling_data.h
 * \brief tiling data struct
 */
#ifndef _GF2POLY_TILING_DATA_H_
#define _GF2POLY_TILING_DATA_H_
#include <cstdint>
struct Gf2PolyTilingData {
    int64_t totalRows = 0;     // n: 多项式批次大小
    int64_t coreAlign = 64;    // 核间切分对齐粒度（行数）
    int64_t ubTileRows = 128;  // 单核每次 UB Tile 处理的最大行数
    int32_t mBits = 8;         // 8, 32, 64, 128, 256
    int32_t opMode = 1;        // 0: mul, 1: mul_reduce, 2: reduce
    int32_t usedCores = 1;     // 实际启用的 AIV 核数
    int32_t reserved = 0;      // 对齐保留字段
};
#endif
