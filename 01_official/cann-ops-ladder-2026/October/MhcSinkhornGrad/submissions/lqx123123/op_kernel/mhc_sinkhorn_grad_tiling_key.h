/*!
 * \file mhc_sinkhorn_grad_tiling_key.h
 * \brief Compact 5-key AIV_ONLY template dispatch for MhcSinkhornGrad (100% L1 I-Cache resident)
 */

#ifndef __MHCSINKHORNGRAD_TILING_KEY_H__
#define __MHCSINKHORNGRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define MSG_TPL_N8       0
#define MSG_TPL_N4_SMALL 1
#define MSG_TPL_N4_LARGE 2
#define MSG_TPL_N6_SMALL 3
#define MSG_TPL_N6_LARGE 4
#define MSG_TPL_N4_TINY  5
#define MSG_TPL_N6_TINY  6
#define MSG_TPL_N8_TINY  7
#define MSG_TPL_N6_EXTRA 9
#define MSG_TPL_N8_FAST  10
#define MSG_TPL_N6_P64   11
#define MSG_TPL_N8_ROT2D 12
#define MSG_TPL_N4_FAST  13

ASCENDC_TPL_ARGS_DECL(
    MhcSinkhornGrad,
    ASCENDC_TPL_UINT_DECL(
        schMode, 4, ASCENDC_TPL_UI_LIST,
        MSG_TPL_N8, MSG_TPL_N4_SMALL, MSG_TPL_N4_LARGE, MSG_TPL_N6_SMALL, MSG_TPL_N6_LARGE,
        MSG_TPL_N4_TINY, MSG_TPL_N6_TINY, MSG_TPL_N8_TINY,
        MSG_TPL_N6_EXTRA, MSG_TPL_N8_FAST, MSG_TPL_N6_P64, MSG_TPL_N8_ROT2D, MSG_TPL_N4_FAST));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(
            schMode, ASCENDC_TPL_UI_LIST,
            MSG_TPL_N8, MSG_TPL_N4_SMALL, MSG_TPL_N4_LARGE, MSG_TPL_N6_SMALL, MSG_TPL_N6_LARGE,
            MSG_TPL_N4_TINY, MSG_TPL_N6_TINY, MSG_TPL_N8_TINY,
            MSG_TPL_N6_EXTRA, MSG_TPL_N8_FAST, MSG_TPL_N6_P64, MSG_TPL_N8_ROT2D, MSG_TPL_N4_FAST)));

#endif
