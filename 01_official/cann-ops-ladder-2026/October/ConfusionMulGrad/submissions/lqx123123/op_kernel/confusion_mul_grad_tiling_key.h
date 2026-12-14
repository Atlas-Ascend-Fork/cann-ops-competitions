/*!
 * \file confusion_mul_grad_tiling_key.h
 * \brief ConfusionMulGrad geometric schedule template keys (7 AIV_ONLY + 2 MIX_AIV_1_0)
 */

#ifndef __CONFUSIONMULGRAD_TILING_KEY_H__
#define __CONFUSIONMULGRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CMG_TPL_ROW_SMALL      0   // [AIV_ONLY] axis=[1] compact single-core row reduction
#define CMG_TPL_ROW_MULTI      1   // [AIV_ONLY] axis=[1] multi-core multi-row batched reduction
#define CMG_TPL_ROW_LONG       2   // [AIV_ONLY] axis=[1] multi-core streaming long-row reduction
#define CMG_TPL_COL_SMALL      3   // [AIV_ONLY] axis=[0] compact single-core column reduction
#define CMG_TPL_COL_ROWSPLIT   4   // [MIX_AIV_1_0] axis=[0] row-partitioned reduction with cross-core merge
#define CMG_TPL_COL_COLSPLIT   5   // [AIV_ONLY] axis=[0] column-partitioned zero-sync reduction
#define CMG_TPL_ALL_MULTI      6   // [MIX_AIV_1_0] axis=[0,1] multi-core streaming full/group reduction
#define CMG_TPL_ALL_SMALL      7   // [AIV_ONLY] axis=[0,1] compact single-core full reduction
#define CMG_TPL_ROW_SINGLE_MC  8   // [AIV_ONLY] axis=[1] multi-core single-tile row reduction

ASCENDC_TPL_ARGS_DECL(
    ConfusionMulGrad,
    ASCENDC_TPL_UINT_DECL(
        schMode, 4, ASCENDC_TPL_UI_LIST,
        CMG_TPL_ROW_SMALL, CMG_TPL_ROW_MULTI, CMG_TPL_ROW_LONG,
        CMG_TPL_COL_SMALL, CMG_TPL_COL_ROWSPLIT, CMG_TPL_COL_COLSPLIT,
        CMG_TPL_ALL_MULTI, CMG_TPL_ALL_SMALL, CMG_TPL_ROW_SINGLE_MC));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(
            schMode, ASCENDC_TPL_UI_LIST,
            CMG_TPL_ROW_SMALL, CMG_TPL_COL_SMALL, CMG_TPL_ALL_SMALL,
            CMG_TPL_ROW_SINGLE_MC, CMG_TPL_ROW_MULTI, CMG_TPL_ROW_LONG,
            CMG_TPL_COL_COLSPLIT)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
        ASCENDC_TPL_UINT_SEL(
            schMode, ASCENDC_TPL_UI_LIST,
            CMG_TPL_COL_ROWSPLIT, CMG_TPL_ALL_MULTI)));

#endif
