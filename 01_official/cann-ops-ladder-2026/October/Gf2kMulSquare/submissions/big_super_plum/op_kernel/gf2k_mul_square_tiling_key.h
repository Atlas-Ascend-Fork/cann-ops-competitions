/*!
 * \file gf2k_mul_square_tiling_key.h
 * \brief Tiling template parameter definitions for Gf2kMulSquare
 */

#ifndef __GF2KMULSQUARE_TILING_KEY_H__
#define __GF2KMULSQUARE_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// 0:  k=8,   mul tiny leaf scalar SWAR64 (n <= 256)
// 1:  k=8,   square (raw-intrinsic 8-BAR WAVES_8BAR_29OP uint16, 22016B tile, double buffered)
// 2:  k=8,   mul    (raw-intrinsic Swar8 + packed 3xSb4FastZeroRR + factored Reduce8, 16KB tile)
// 3:  k=128, square (raw-intrinsic TransDataTo5HD + 4-slot Morton + H*130 + aligned carries, 1792-row)
// 4:  k=128, mul    (raw-intrinsic One-Shot 243-leaf SWAR 16x16 + Sb4Fast7Scr0RR, B=256)
// 5:  k=128, mul    (raw-intrinsic zero-spill 9xMul32(3xMul16(9xSb4FastZeroRR)), B=2048, overlapped DMA)
// 6:  k=128, mul    (raw-intrinsic zero-MOVEMASK-XOR SWAR 16x16 + 3xMul64, B=512 + Nib64/B256 tail)
// 7:  k=128, mul    (raw-intrinsic 4-bit-spaced int32 vmul 27-leaf Karatsuba, B=64 1-pass)
// 8:  k=8,   mul    (raw-intrinsic vadd-fused dilated int16 3x vmul + 2x vmuls, 4KB double buffered)
// 9:  k=128, mul tiny leaf 1-row-per-core branchless 4-bit (rowsPerCore == 1)
// 10: k=128, mul tiny leaf scalar (rowsPerCore >= 2)
// 11: k=8,   square tiny leaf scalar SWAR64 (n <= 256)
// 12: k=128, square tiny leaf scalar (n <= 8)
// 13: k=128, square single-tile (TransDataTo5HD + 4-slot Morton, rowsPerCore <= 1664)
// 14: k=8, mul one byte, no tiling GM read
// 15: k=128, mul uniform full 256-row blocks, no tiling GM read
// 16, 17, 18: uniform shards, k=8 mul/1024, k=8 square/4096, k=128 square/1024
// 19..22: full interior blocks; dynamic last block. 23: full 4 KiB k=8 mul tile. 24..31: B8 mul residual 1..8.
// 32..63: B32 square residual 1..32. Each residual calls a shared compute leaf.
// 64..79: regular spans with an implicit aligned endpoint and up to three tail rows.
// 128..129: GF128 multiplication in two-row shards with an optional final row.
// 80..127: regular 128-Kirow slabs (GF8 mul/square or GF128 mul) with bounded tail.
ASCENDC_TPL_ARGS_DECL(
    Gf2kMulSquare,
    ASCENDC_TPL_UINT_DECL(schMode, 8, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY)));

#endif
