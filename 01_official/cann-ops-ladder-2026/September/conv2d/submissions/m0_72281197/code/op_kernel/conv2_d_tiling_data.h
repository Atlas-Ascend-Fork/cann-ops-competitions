#ifndef SCRATCH_CONV2D_TILING_DATA_H
#define SCRATCH_CONV2D_TILING_DATA_H
#include <cstdint>
struct Conv2DTilingData {
    uint32_t N;
    uint32_t CIn;
    uint32_t HIn;
    uint32_t WIn;
    uint32_t COut;
    uint32_t HOut;
    uint32_t WOut;
    uint32_t KH;
    uint32_t KW;
    uint32_t strideH;
    uint32_t strideW;
    uint32_t dilationH;
    uint32_t dilationW;
    uint32_t padTop;
    uint32_t padLeft;
    uint32_t hasBias;
    uint32_t blockDim;
    uint32_t aivWorkers;
    uint32_t useCube;
    uint32_t load3dRows;
    uint32_t load3dM;
    uint32_t load3dPatchRows;
    uint32_t load3dCubeN;
    TCubeTiling cubeTiling;
};
#endif
