#ifndef CONVTRANSPOSE2D_H
#define CONVTRANSPOSE2D_H

#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "conv_transpose2_d_tiling_data.h"
#include "conv_transpose2_d_tiling_key.h"
#include "ct2d_aiv_fast.h"
#include "ct2d_p1_aiv.h"
#include "ct2d_polyphase_mix.h"
#include "ct2d_poly_ring.h"
#include "ct2d_poly_split_row.h"
#include "ct2d_poly_stream_weights.h"
#include "ct2d_poly_pinned.h"
#include "ct2d_poly_nd2nz.h"
#include "ct2d_poly_nd2nz_dw0.h"
#include "ct2d_s1_dual.h"

#endif
