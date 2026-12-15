/*!
 * \file gf2_poly_tiling.h
 * \brief Gf2Poly tiling 数据定义
 */

#ifndef _I_GF2POLY_TILING_H_
#define _I_GF2POLY_TILING_H_

#include <cstdint>
#include <cstring>
#include "../../../op_kernel/gf2_poly_tiling_data.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "graph/c_types.h"
#include "ascendc/host_api/tiling/template_argument.h"

#ifndef __aicore__
#define __aicore__
#endif

#ifndef __gm__
#define __gm__
#endif

#ifndef __ubuf__
#define __ubuf__
#endif

inline void InitTilingData(uint8_t *tiling, Gf2PolyTilingData *constData)
{
    memcpy(constData, tiling, sizeof(Gf2PolyTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    Gf2PolyTilingData tilingData;          \
    InitTilingData(tilingArg, &tilingData)

#endif
