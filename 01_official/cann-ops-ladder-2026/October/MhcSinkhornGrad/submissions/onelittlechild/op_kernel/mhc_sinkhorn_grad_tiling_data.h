/*!
 * \file mhc_sinkhorn_grad_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _MHCSINKHORNGRAD_TILING_DATA_H_
#define _MHCSINKHORNGRAD_TILING_DATA_H_

struct MhcSinkhornGradTilingData {
    int64_t totalT = 0;
    int64_t n = 0;
    int64_t numIters = 0;
    int64_t usedCoreNum = 1;
    int64_t baseT = 0;
    int64_t extraCores = 0;
    int64_t maxTileT = 64;
};
#endif
