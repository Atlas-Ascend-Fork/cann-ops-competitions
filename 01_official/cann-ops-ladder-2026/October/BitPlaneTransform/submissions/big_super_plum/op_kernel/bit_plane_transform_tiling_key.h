/*!
 * \file bit_plane_transform_tiling_key.h
 * \brief Tiling template parameter definitions for BitPlaneTransform (V10)
 */

#ifndef __BITPLANETRANSFORM_TILING_KEY_H__
#define __BITPLANETRANSFORM_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// 0:     Tiny scalar transpose (n * c <= 64)
// 1:     Tiny scalar inverse   (n * c <= 64)
// 2..6:  OneShot transpose for C in {1, 4, 8, 16, 32}
// 7..11: OneShot inverse   for C in {1, 4, 8, 16, 32}
// 12..16: DoubleBuffer transpose for C in {1, 4, 8, 16, 32}
// 22..31: As keys 2..11 with a compile-time 2 KiB tile.
// 17..21: DoubleBuffer inverse   for C in {1, 4, 8, 16, 32}
// 338..347: one-row matrices by channel count and direction.
// 282..337: bank-split wide OneShot for C>=4, odd 17..29 units.
// 212..281: exact even OneShot extents (2..14 units).
// 142..211: single-transfer grids with one tail and a fixed 3..15-PV extent.
// 92..141: odd streaming tile widths of 7..15 units of 2 KiB.
// 32..91: six exact tile widths, each with the same ten (C,direction) modes.
ASCENDC_TPL_ARGS_DECL(
    BitPlaneTransform,
    ASCENDC_TPL_UINT_DECL(schMode, 9, ASCENDC_TPL_UI_RANGE, 1, 0, 347));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_RANGE, 1, 0, 347),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY)));

#endif
