#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "../op_kernel/conv2_d_tiling_data.h"
#include "../op_kernel/conv2_d_tiling_key.h"
namespace optiling {
using namespace matmul_tiling;
static int64_t CalcOutSize(int64_t input, int64_t kernel, int64_t stride, int64_t dilation,
                           int64_t padBefore, int64_t padAfter) {
    return (input + padBefore + padAfter - dilation * (kernel - 1) - 1) / stride + 1;
}
static ge::graphStatus SelectMode(gert::TilingContext *context, Conv2DTilingData *t,
                                  uint32_t useCube, uint32_t blockDim, uint32_t aivWorkers,
                                  size_t workspaceBytes, uint32_t mode) {
    t->useCube = useCube;
    t->blockDim = blockDim;
    t->aivWorkers = aivWorkers;
    context->SetBlockDim(blockDim);
    if (size_t *workspace = context->GetWorkspaceSizes(1); workspace != nullptr) {
        workspace[0] = workspaceBytes;
    }
    ASCENDC_TPL_SEL_PARAM(context, mode);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Conv2DTilingFunc(gert::TilingContext *context) {
    const auto *inputShape = context->GetInputShape(0);
    const auto *weightShape = context->GetInputShape(1);
    if (inputShape == nullptr || weightShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &x = inputShape->GetStorageShape();
    const auto &w = weightShape->GetStorageShape();
    if (x.GetDimNum() != 4 || w.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    int64_t strideH = 1, strideW = 1, padH = 0, padW = 0, dilationH = 1, dilationW = 1, groups = 1;
    bool useBias = false;
    const auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (const auto *v = attrs->GetListInt(0); v != nullptr && v->GetSize() >= 2) {
            strideH = v->GetData()[0];
            strideW = v->GetData()[1];
        }
        if (const auto *v = attrs->GetListInt(1); v != nullptr && v->GetSize() >= 2) {
            padH = v->GetData()[0];
            padW = v->GetData()[1];
        }
        if (const auto *v = attrs->GetInt(2); v != nullptr) {
            groups = *v;
        }
        if (const auto *v = attrs->GetListInt(3); v != nullptr && v->GetSize() >= 2) {
            dilationH = v->GetData()[0];
            dilationW = v->GetData()[1];
        }
        if (const auto *v = attrs->GetBool(4); v != nullptr) {
            useBias = *v;
        }
    }
    if (groups != 1 || strideH < 1 || strideW < 1 || dilationH < 1 || dilationW < 1) {
        return ge::GRAPH_FAILED;
    }
    auto *t = context->GetTilingData<Conv2DTilingData>();
    if (t == nullptr) {
        return ge::GRAPH_FAILED;
    }
    t->N = static_cast<uint32_t>(x.GetDim(0));
    t->CIn = static_cast<uint32_t>(x.GetDim(1));
    t->HIn = static_cast<uint32_t>(x.GetDim(2));
    t->WIn = static_cast<uint32_t>(x.GetDim(3));
    t->COut = static_cast<uint32_t>(w.GetDim(0));
    t->KH = static_cast<uint32_t>(w.GetDim(2));
    t->KW = static_cast<uint32_t>(w.GetDim(3));
    t->strideH = static_cast<uint32_t>(strideH);
    t->strideW = static_cast<uint32_t>(strideW);
    t->dilationH = static_cast<uint32_t>(dilationH);
    t->dilationW = static_cast<uint32_t>(dilationW);
    t->padTop = static_cast<uint32_t>(padH);
    t->padLeft = static_cast<uint32_t>(padW);
    t->HOut = static_cast<uint32_t>(CalcOutSize(t->HIn, t->KH, strideH, dilationH, padH, padH));
    t->WOut = static_cast<uint32_t>(CalcOutSize(t->WIn, t->KW, strideW, dilationW, padW, padW));
    t->hasBias = useBias && context->GetOptionalInputTensor(2) != nullptr ? 1U : 0U;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const size_t libWorkspace = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
    const ge::DataType dtype = context->GetInputDesc(0)->GetDataType();
    const uint32_t spatial = t->HOut * t->WOut;
    const uint32_t reduction = t->CIn * t->KH * t->KW;
    t->load3dRows = 0U;
    t->load3dM = 0U;
    t->load3dPatchRows = 0U;
    t->load3dCubeN = 0U;
    uint32_t aivCores = static_cast<uint32_t>(platform.GetCoreNumAiv());
    if (aivCores == 0U) {
        aivCores = 1U;
    }
    const uint32_t lowOutputSpatialBlocks = (t->WOut + 255U) / 256U;
    const uint64_t lowOutputTileCount =
        static_cast<uint64_t>(t->N) * t->HOut * lowOutputSpatialBlocks;
    const uint64_t lowOutputRequiredWidth = static_cast<uint64_t>(255U) * t->strideW +
                                            static_cast<uint64_t>(t->KW - 1U) * t->dilationW + 1U;
    const uint64_t lowOutputLast = static_cast<uint64_t>(t->WOut - 1U) * t->strideW +
                                   static_cast<uint64_t>(t->KW - 1U) * t->dilationW;
    const uint64_t lowOutputRightPad =
        lowOutputLast >= t->padLeft + t->WIn ? lowOutputLast - (t->padLeft + t->WIn) + 1U : 0U;
    const uint64_t lowOutputPartialElems = lowOutputTileCount * 7U * t->COut * 256U;
    const bool lowOutputParallel =
        dtype == ge::DT_FLOAT16 && t->hasBias == 1U && t->CIn >= 8U && t->CIn <= 64U &&
        (t->CIn % 8U) == 0U && t->COut >= 1U && t->COut <= 2U && t->KH >= 1U && t->KH <= 3U &&
        t->KW >= 1U && t->KW <= 3U && t->WOut >= 1U && lowOutputTileCount >= 1U &&
        lowOutputPartialElems <= 20480U && 8U * lowOutputTileCount <= aivCores &&
        t->padLeft <= 240U && lowOutputRightPad <= 240U && lowOutputRequiredWidth <= 8192U;
    if (lowOutputParallel) {
        const uint32_t workers = 8U * static_cast<uint32_t>(lowOutputTileCount);
        const size_t syncBytes = 7U * 40U * 8U * sizeof(int32_t);
        const size_t partialBytes = 20480U * sizeof(float);
        return SelectMode(context, t, 0U, workers, workers, libWorkspace + syncBytes + partialBytes,
                          CONV2D_TPL_SCH_MODE_FP16_LOW_OUTPUT_PARALLEL);
    }
    uint32_t dilatedAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (dilatedAic == 0U) {
        dilatedAic = 1U;
    }
    const uint64_t dilatedJobs =
        static_cast<uint64_t>(t->N) * (t->COut / 32U) * t->HOut * ((t->WOut + 511U) / 512U);
    const bool dilatedK2Geometry = t->KH == 2U && t->KW == 2U && t->strideH == 1U &&
                                   t->strideW == 1U && t->dilationH == 2U && t->dilationW == 2U &&
                                   t->padTop == 1U && t->padLeft == 1U && t->HOut == t->HIn &&
                                   t->WOut == t->WIn;
    const bool dilatedK2Layout = (t->CIn % 16U) == 0U && t->CIn >= 16U && t->CIn <= 32U &&
                                 (t->COut % 32U) == 0U && t->COut >= 32U;
    const uint64_t dilatedInputPlane = static_cast<uint64_t>(t->HIn) * t->WIn;
    const bool dilatedK2Capacity =
        t->WIn <= 1056U && dilatedInputPlane <= static_cast<uint64_t>(256U) * 1056U;
    const bool dilatedK2Protocol = dilatedJobs >= dilatedAic;
    const bool fp16DilatedK2 = dtype == ge::DT_FLOAT16 && t->hasBias == 1U && dilatedK2Geometry &&
                               dilatedK2Layout && dilatedK2Capacity && dilatedK2Protocol;
    if (fp16DilatedK2) {
        const size_t fmapBytes =
            static_cast<size_t>(t->N) * t->CIn * t->HIn * t->WIn * sizeof(uint16_t);
        const size_t weightBytes =
            static_cast<size_t>(t->COut / 32U) * (t->CIn / 16U) * 64U * 32U * sizeof(uint16_t);
        const size_t cubeBytes = 20U * 2U * 512U * 32U * sizeof(uint16_t);
        return SelectMode(context, t, 4U, 20U, 40U,
                          libWorkspace + fmapBytes + weightBytes + cubeBytes + 128U,
                          CONV2D_TPL_SCH_MODE_FP16_DILATED_K2_LOAD3D);
    }
    const uint32_t pointwiseCoBlocks = t->COut / 64U;
    const bool pointwiseGeometry = t->KH == 1U && t->KW == 1U && t->strideH == 1U &&
                                   t->strideW == 1U && t->dilationH == 1U && t->dilationW == 1U &&
                                   t->padTop == 0U && t->padLeft == 0U && t->HIn == t->HOut &&
                                   t->WIn == t->WOut;
    const bool pointwiseLayout = t->hasBias == 1U && (t->CIn % 16U) == 0U && t->CIn >= 16U &&
                                 (t->COut % 64U) == 0U && t->COut >= 64U;
    const bool pointwiseCapacity =
        t->N >= 1U && t->N <= 16U && spatial <= 256U && pointwiseCoBlocks <= 20U;
    const bool pointwise =
        dtype == ge::DT_FLOAT16 && pointwiseGeometry && pointwiseLayout && pointwiseCapacity;
    if (pointwise) {
        const uint32_t aligned = (spatial + 15U) & ~15U;
        const uint32_t packed = t->N * aligned;
        MatmulApiTiling cube;
        cube.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        cube.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        cube.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        cube.SetOrgShape(t->COut, packed, t->CIn);
        cube.SetShape(t->COut, packed, t->CIn);
        cube.SetFixSplit(64, packed < 128U ? packed : 128U, t->CIn < 64U ? t->CIn : 64U);
        cube.SetBias(false);
        cube.SetBufferSpace(-1, -1, -1);
        if (cube.GetTiling(t->cubeTiling) == -1) {
            return ge::GRAPH_FAILED;
        }
        const size_t packedBytes = static_cast<size_t>(t->CIn) * packed * sizeof(uint16_t);
        const size_t scratchBytes = static_cast<size_t>(t->COut) * packed * sizeof(uint16_t);
        return SelectMode(context, t, 1U, pointwiseCoBlocks, pointwiseCoBlocks * 2U,
                          libWorkspace + packedBytes + scratchBytes + 40U * 512U + 512U,
                          CONV2D_TPL_SCH_MODE_FP16_POINTWISE);
    }
    if (dtype == ge::DT_FLOAT16 && (t->CIn % 16U) == 0U && t->CIn <= 512U &&
        (t->COut % 128U) == 0U && reduction < 4096U && t->KH * t->KW <= 9U && t->WOut <= 64U) {
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        uint32_t wideRows = 224U / t->WOut;
        if (wideRows == 0U) {
            wideRows = 1U;
        }
        if (wideRows > t->HOut) {
            wideRows = t->HOut;
        }
        uint32_t widePow2 = 1U;
        while ((widePow2 << 1U) <= wideRows) {
            widePow2 <<= 1U;
        }
        wideRows = widePow2;
        const uint32_t wideJobs = t->N * ((t->HOut + wideRows - 1U) / wideRows) * (t->COut / 128U);
        if (wideJobs < 8U) {
            uint32_t rows = 64U / t->WOut;
            if (rows == 0U) {
                rows = 1U;
            }
            if (rows > t->HOut) {
                rows = t->HOut;
            }
            uint32_t powerOfTwoRows = 1U;
            while ((powerOfTwoRows << 1U) <= rows) {
                powerOfTwoRows <<= 1U;
            }
            rows = powerOfTwoRows;
            const uint32_t tileM = rows * t->WOut;
            const uint32_t patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
            const uint32_t patchElems = patchRows * t->WIn * 16U;
            const uint32_t jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / 64U);
            if (tileM != 0U && tileM <= 64U && patchElems <= 32768U && jobs != 0U) {
                t->load3dRows = rows;
                t->load3dM = tileM;
                t->load3dPatchRows = patchRows;
                t->load3dCubeN = 64U;
                const uint32_t paddedH = t->HIn + 2U * t->padTop;
                const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * paddedH * t->WIn;
                const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
                const size_t cubeElems = static_cast<size_t>(aic) * 2U * 64U * 64U;
                return SelectMode(context, t, 4U, aic, aic * 2U,
                                  libWorkspace +
                                      (inputElems + weightElems + cubeElems) * sizeof(uint16_t),
                                  CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_KWIDE);
            }
        }
    }
    if (dtype == ge::DT_FLOAT16 && (t->CIn % 16U) == 0U && t->CIn <= 512U &&
        (t->COut % 128U) == 0U && reduction < 4096U && t->KH * t->KW <= 9U && t->WOut <= 128U) {
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint64_t inputSpatial = static_cast<uint64_t>(t->HIn) * t->WIn;
        const uint32_t coBlocks = t->COut / 128U;
        const uint32_t maxRows = std::min(t->HOut, 224U / t->WOut);
        const uint64_t capacityJobs =
            maxRows == 0U
                ? 0U
                : static_cast<uint64_t>(t->N) * ((t->HOut + maxRows - 1U) / maxRows) * coBlocks;
        const bool balanceSpatial = inputSpatial >= 2048U && (inputSpatial % 16U) == 0U &&
                                    capacityJobs > aic;
        uint32_t cand[224];
        uint32_t nc = 0U;
        if (balanceSpatial) {
            for (uint32_t r = 1U; r <= maxRows; ++r) {
                cand[nc++] = r;
            }
        } else {
            for (uint32_t r = 1U; r <= t->HOut && nc < 16U; r = r * 2U) {
                cand[nc++] = r;
            }
            if (nc > 0U && cand[nc - 1U] != t->HOut && nc < 16U) {
                cand[nc++] = t->HOut;
            }
        }
        uint32_t rows = 1U, tileM = 0U, patchRows = 0U, patchElems = 0U, jobs = 0U, blocks = 0U;
        uint64_t bestCost = ~uint64_t{0};
        constexpr uint32_t kRowJobOverheadM = 64U;
        for (uint32_t ci = 0U; ci < nc; ++ci) {
            const uint32_t r = cand[ci];
            const uint32_t tm = r * t->WOut;
            if (tm == 0U || tm > 224U) {
                continue;
            }
            const uint32_t pr = (r - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
            const uint32_t pe = pr * t->WIn * 16U;
            if (pe > 32768U) {
                continue;
            }
            const uint32_t spatialJobs = t->N * ((t->HOut + r - 1U) / r);
            const uint32_t j = spatialJobs * coBlocks;
            if (j == 0U) {
                continue;
            }
            const uint32_t blk = j < aic ? j : aic;
            if (balanceSpatial) {
                const uint32_t owners = blk / coBlocks;
                if (owners == 0U) {
                    continue;
                }
                const uint32_t peakJobs = (spatialJobs + owners - 1U) / owners;
                const uint64_t cost = static_cast<uint64_t>(peakJobs) *
                                      (((tm + 15U) & ~15U) + kRowJobOverheadM);
                const bool better = cost < bestCost || (cost == bestCost && tm > tileM);
                if (better) {
                    rows = r;
                    tileM = tm;
                    patchRows = pr;
                    patchElems = pe;
                    jobs = j;
                    blocks = blk;
                    bestCost = cost;
                }
            } else {
                if (j > aic) {
                    continue;
                }
                if (blk > blocks || (blk == blocks && tm > tileM)) {
                    rows = r;
                    tileM = tm;
                    patchRows = pr;
                    patchElems = pe;
                    jobs = j;
                    blocks = blk;
                }
            }
        }
        if (tileM == 0U) {
            uint32_t fr = 224U / t->WOut;
            if (fr == 0U) {
                fr = 1U;
            }
            if (fr > t->HOut) {
                fr = t->HOut;
            }
            rows = fr;
            tileM = fr * t->WOut;
            if (tileM > 224U) {
                tileM = t->WOut;
                rows = 1U;
            }
            patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
            patchElems = patchRows * t->WIn * 16U;
            jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / 128U);
            blocks = jobs < aic ? jobs : aic;
        }
        const uint32_t alignedTileM = (tileM + 15U) & ~15U;
        const bool stridedLayoutValid =
            (t->strideH == 1U && t->strideW == 1U) ||
            ((alignedTileM % 32U) == 0U && (t->HOut % rows) == 0U);
        if (tileM != 0U && tileM <= 224U && patchElems <= 32768U && jobs != 0U &&
            stridedLayoutValid) {
            t->load3dRows = rows;
            t->load3dM = tileM;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = 128U;
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * paddedH * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(blocks) * 2U * 224U * 128U;
            uint32_t schedule = inputSpatial >= 2048U
                                    ? CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_LARGE_SPATIAL
                                    : CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D;
            if (inputSpatial >= 2048U) {
                const uint32_t inputBlocks = t->N * (t->CIn / 16U);
                const uint32_t aivWorkers = blocks * 2U;
                const uint32_t weightTasks = coBlocks * (t->CIn / 16U) * 2U;
                const uint32_t inputWorkers =
                    weightTasks < aivWorkers ? aivWorkers - weightTasks : aivWorkers;
                const uint32_t desiredChunks =
                    inputBlocks == 0U ? 1U : (inputWorkers + inputBlocks - 1U) / inputBlocks;
                uint32_t chunkSpatial = 1152U;
                if (desiredChunks > 1U) {
                    const uint32_t balanced =
                        ((static_cast<uint32_t>(inputSpatial) + desiredChunks - 1U) /
                             desiredChunks +
                         15U) &
                        ~15U;
                    if (balanced < chunkSpatial) {
                        chunkSpatial = balanced;
                    }
                }
                const uint32_t chunks =
                    (static_cast<uint32_t>(inputSpatial) + chunkSpatial - 1U) / chunkSpatial;
                if (chunks > inputBlocks) {
                    schedule = CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_SPATIAL_MAJOR;
                }
            }
            return SelectMode(
                context, t, 4U, blocks, blocks * 2U,
                libWorkspace + (inputElems + weightElems + cubeElems) * sizeof(uint16_t), schedule);
        }
    }
    if (dtype == ge::DT_FLOAT16 && (t->CIn % 16U) == 0U && t->CIn <= 512U &&
        (t->COut % 32U) == 0U && reduction >= 4096U && t->KH * t->KW <= 9U && t->WOut <= 64U) {
        const uint32_t cubeN = (t->COut % 64U) == 0U ? 64U : 32U;
        uint32_t rows = 32U / t->WOut;
        if (rows == 0U) {
            rows = 1U;
        }
        if (rows > t->HOut) {
            rows = t->HOut;
        }
        uint32_t powerOfTwoRows = 1U;
        while ((powerOfTwoRows << 1U) <= rows) {
            powerOfTwoRows <<= 1U;
        }
        rows = powerOfTwoRows;
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint32_t tileM = rows * t->WOut;
        const uint32_t patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
        const uint32_t patchElems = patchRows * t->WIn * 16U;
        const uint32_t jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / cubeN);
        if (tileM != 0U && tileM <= 32U && patchElems <= 32768U && jobs != 0U && jobs <= aic &&
            (t->HOut % rows) == 0U) {
            t->load3dRows = rows;
            t->load3dM = tileM;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = cubeN;
            const uint32_t blocks = aic;
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * paddedH * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems =
                static_cast<size_t>(blocks) * 2U * (cubeN == 64U ? 64U * 64U : 32U * 32U);
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace +
                                  (inputElems + weightElems + cubeElems) * sizeof(uint16_t),
                              cubeN == 64U ? CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_K9_GROUP4
                                           : CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_N32);
        }
    }
    if (dtype == ge::DT_FLOAT16 && (t->CIn % 16U) == 0U && t->CIn <= 512U &&
        (t->COut % 64U) == 0U && t->KH * t->KW <= 25U && t->WOut <= 64U) {
        uint32_t rows = 64U / t->WOut;
        if (rows == 0U) {
            rows = 1U;
        }
        if (rows > t->HOut) {
            rows = t->HOut;
        }
        uint32_t powerOfTwoRows = 1U;
        while ((powerOfTwoRows << 1U) <= rows) {
            powerOfTwoRows <<= 1U;
        }
        rows = powerOfTwoRows;
        const uint32_t tileM = rows * t->WOut;
        const uint32_t patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
        const uint32_t patchElems = patchRows * t->WIn * 16U;
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint32_t jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / 64U);
        if (tileM != 0U && tileM <= 64U && patchElems <= 32768U && jobs != 0U && jobs <= aic &&
            (t->HOut % rows) == 0U) {
            t->load3dRows = rows;
            t->load3dM = tileM;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = 64U;
            const uint32_t inputChunks =
                (static_cast<uint32_t>(t->HIn * t->WIn) + 255U) / 256U;
            const uint32_t transformTasks =
                t->N * (t->CIn / 16U) * inputChunks + (t->COut / 64U) * (t->CIn / 16U);
            uint32_t blocks = aic;
            if (transformTasks <= 2U * jobs) {
                blocks = jobs;
            }
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * paddedH * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(blocks) * 2U * 64U * 64U;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace +
                                  (inputElems + weightElems + cubeElems) * sizeof(uint16_t),
                              CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_KWIDE);
        }
    }
    if (dtype == ge::DT_BF16 && (t->CIn % 16U) == 0U && t->CIn <= 512U && (t->COut % 64U) == 0U &&
        t->KH * t->KW <= 9U && t->WOut <= 32U && static_cast<uint64_t>(t->N) * t->HOut <= 32U) {
        uint32_t rows = 128U / t->WOut;
        if (rows == 0U) {
            rows = 1U;
        }
        if (rows > t->HOut) {
            rows = t->HOut;
        }
        uint32_t powerOfTwoRows = 1U;
        while ((powerOfTwoRows << 1U) <= rows) {
            powerOfTwoRows <<= 1U;
        }
        rows = powerOfTwoRows;
        const uint32_t tileM = rows * t->WOut;
        const uint32_t patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
        const uint32_t patchElems = patchRows * t->WIn * 16U;
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint32_t jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / 64U);
        if (tileM != 0U && tileM <= 128U && patchElems <= 32768U && jobs != 0U) {
            t->load3dRows = rows;
            t->load3dM = tileM;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = 64U;
            const uint32_t transformTasks =
                t->N * (t->CIn / 16U) + (t->COut / 64U) * (t->CIn / 16U);
            const uint32_t transformFloor = (transformTasks + 3U) / 4U;
            uint32_t blocks = jobs > transformFloor ? jobs : transformFloor;
            if (blocks > aic) {
                blocks = aic;
            }
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * paddedH * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(blocks) * 2U * 64U * 128U;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace + (inputElems + weightElems + cubeElems + t->COut) *
                                                 sizeof(uint16_t),
                              CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_SMALL);
        }
    }
    if (dtype == ge::DT_FLOAT && (t->CIn % 8U) == 0U && t->CIn <= 32U && (t->COut % 32U) == 0U &&
        t->KH * t->KW <= 9U && t->WOut <= 28U &&
        (static_cast<uint64_t>(t->HIn) * t->WIn % 8U) == 0U &&
        static_cast<uint64_t>(t->N) * t->HOut <= 32U) {
        uint32_t rows = 112U / t->WOut;
        if (rows == 0U) {
            rows = 1U;
        }
        if (rows > t->HOut) {
            rows = t->HOut;
        }
        uint32_t powerOfTwoRows = 1U;
        while ((powerOfTwoRows << 1U) <= rows) {
            powerOfTwoRows <<= 1U;
        }
        rows = powerOfTwoRows;
        const uint32_t tileM = rows * t->WOut;
        const uint32_t patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
        const uint32_t patchElems = patchRows * t->WIn * 8U;
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint32_t jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / 32U);
        if (tileM != 0U && tileM <= 112U && patchElems <= 32768U && jobs != 0U) {
            t->load3dRows = rows;
            t->load3dM = tileM;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = 32U;
            const uint32_t topologyInputChunks = (t->HIn * t->WIn + 112U - 1U) / 112U;
            const uint32_t transformTasks =
                t->N * (t->CIn / 8U) * topologyInputChunks +
                (t->COut / 32U) * (t->CIn / 8U);
            uint32_t blocks = aic;
            if (transformTasks <= aic) {
                blocks = (transformTasks + 1U) / 2U;
                if (blocks < jobs) {
                    blocks = jobs;
                }
                if (jobs < blocks && transformTasks <= 3U * jobs) {
                    blocks = jobs;
                }
            }
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems =
                static_cast<size_t>(t->N) * (t->CIn / 8U) * paddedH * t->WIn * 8U;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(blocks) * 2U * 112U * 32U;
            const uint32_t actualInputChunks = (t->HIn * t->WIn + 256U - 1U) / 256U;
            const uint32_t scheduleMode = actualInputChunks >= 4U && actualInputChunks < 7U
                                              ? CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_MEDIUM_INPUT
                                              : CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_SMALL;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace + (inputElems + weightElems + cubeElems) * sizeof(float),
                              scheduleMode);
        }
    }
    if (dtype == ge::DT_BF16 && (t->CIn % 16U) == 0U && t->CIn <= 256U && (t->COut % 64U) == 0U &&
        reduction >= 4096U && t->KH * t->KW <= 49U &&
        (static_cast<uint64_t>(t->HIn) * t->WIn % 16U) == 0U &&
        static_cast<uint64_t>(t->HIn) * t->WIn <= 1024U &&
        static_cast<uint64_t>(t->HOut) * t->WOut >= 256U &&
        static_cast<uint64_t>(t->HOut) * t->WOut <= 1024U &&
        (static_cast<uint64_t>(t->HOut) * t->WOut % 16U) == 0U && t->WOut <= 32U &&
        static_cast<uint64_t>(t->N) * t->HOut <= 32U) {
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint64_t outputSpatial = static_cast<uint64_t>(t->N) * t->HOut * t->WOut;
        const uint64_t totalUnits = (t->COut / 64U) * outputSpatial;
        const uint32_t blocks = static_cast<uint32_t>(totalUnits < aic ? totalUnits : aic);
        const uint64_t totalGroups = totalUnits / 16U;
        const uint64_t maxSegment = ((totalGroups + blocks - 1U) / blocks) * 16U;
        if (blocks != 0U && maxSegment <= 352U) {
            t->load3dRows = 1U;
            t->load3dM = 32U;
            t->load3dPatchRows = t->KH;
            t->load3dCubeN = 64U;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * t->HIn * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(t->N) * t->COut * t->HOut * t->WOut;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace + (inputElems + weightElems) * sizeof(uint16_t) +
                                  (cubeElems + t->COut) * sizeof(float),
                              CONV2D_TPL_SCH_MODE_BF16_NATIVE_WIDE);
        }
    }
    if (dtype == ge::DT_FLOAT16 && (t->CIn % 16U) == 0U && t->CIn <= 256U &&
        (t->COut % 64U) == 0U && reduction >= 4096U && t->KH * t->KW <= 49U &&
        (static_cast<uint64_t>(t->HIn) * t->WIn % 16U) == 0U &&
        static_cast<uint64_t>(t->HIn) * t->WIn <= 1024U &&
        static_cast<uint64_t>(t->HOut) * t->WOut >= 256U &&
        static_cast<uint64_t>(t->HOut) * t->WOut <= 1024U &&
        (static_cast<uint64_t>(t->HOut) * t->WOut % 16U) == 0U && t->WOut <= 32U &&
        static_cast<uint64_t>(t->N) * t->HOut <= 32U) {
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 20U;
        }
        const uint64_t outputSpatial = static_cast<uint64_t>(t->N) * t->HOut * t->WOut;
        const uint64_t totalUnits = (t->COut / 64U) * outputSpatial;
        const uint32_t blocks = static_cast<uint32_t>(totalUnits < aic ? totalUnits : aic);
        const uint64_t totalGroups = totalUnits / 16U;
        const uint64_t maxSegment = ((totalGroups + blocks - 1U) / blocks) * 16U;
        if (blocks != 0U && maxSegment <= 352U) {
            t->load3dRows = 1U;
            t->load3dM = 32U;
            t->load3dPatchRows = t->KH;
            t->load3dCubeN = 64U;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * t->HIn * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(t->N) * t->COut * t->HOut * t->WOut;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace + (inputElems + weightElems) * sizeof(uint16_t) +
                                  (cubeElems + t->COut) * sizeof(float),
                              CONV2D_TPL_SCH_MODE_FP16_NATIVE_WIDE);
        }
    }
    if (dtype == ge::DT_BF16 && (t->CIn % 16U) == 0U && t->CIn <= 256U && (t->COut % 64U) == 0U &&
        reduction >= 4096U && t->KH * t->KW <= 49U && t->WOut <= 32U &&
        static_cast<uint64_t>(t->N) * t->HOut <= 32U) {
        uint32_t rows = 32U / t->WOut;
        if (rows == 0U) {
            rows = 1U;
        }
        if (rows > t->HOut) {
            rows = t->HOut;
        }
        uint32_t powerOfTwoRows = 1U;
        while ((powerOfTwoRows << 1U) <= rows) {
            powerOfTwoRows <<= 1U;
        }
        rows = powerOfTwoRows;
        const uint32_t tileM = rows * t->WOut;
        const uint32_t patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
        const uint32_t patchElems = patchRows * t->WIn * 16U;
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint32_t jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / 64U);
        const uint32_t maxTasks = (jobs + aic - 1U) / aic;
        const uint64_t groupedA1Elems = static_cast<uint64_t>(maxTasks) * patchElems;
        const uint64_t groupedC0Elems = static_cast<uint64_t>(maxTasks) * tileM * 64U;
        if (tileM != 0U && tileM <= 32U && patchElems <= 32768U && jobs != 0U &&
            groupedA1Elems <= 131072U && groupedC0Elems <= 32768U) {
            t->load3dRows = rows;
            t->load3dM = tileM;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = 64U;
            const uint32_t blocks = jobs < aic ? jobs : aic;
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * paddedH * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(blocks) * 2U * 32U * 64U;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace +
                                  (inputElems + weightElems + cubeElems) * sizeof(uint16_t),
                              CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_N64);
        }
    }
    if (dtype == ge::DT_BF16 && (t->CIn % 16U) == 0U && t->CIn <= 256U && (t->COut % 32U) == 0U &&
        reduction >= 4096U && t->KH * t->KW <= 49U && t->WOut <= 32U &&
        static_cast<uint64_t>(t->N) * t->HOut <= 32U) {
        uint32_t rows = 32U / t->WOut;
        if (rows == 0U) {
            rows = 1U;
        }
        if (rows > t->HOut) {
            rows = t->HOut;
        }
        uint32_t powerOfTwoRows = 1U;
        while ((powerOfTwoRows << 1U) <= rows) {
            powerOfTwoRows <<= 1U;
        }
        rows = powerOfTwoRows;
        const uint32_t tileM = rows * t->WOut;
        const uint32_t patchRows = (rows - 1U) * t->strideH + (t->KH - 1U) * t->dilationH + 1U;
        const uint32_t patchElems = patchRows * t->WIn * 16U;
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint32_t jobs = t->N * ((t->HOut + rows - 1U) / rows) * (t->COut / 32U);
        const uint32_t maxTasks = (jobs + aic - 1U) / aic;
        const uint64_t groupedA1Elems = static_cast<uint64_t>(maxTasks) * patchElems;
        const uint64_t groupedC0Elems = static_cast<uint64_t>(maxTasks) * tileM * 32U;
        if (tileM != 0U && tileM <= 32U && patchElems <= 32768U && jobs != 0U &&
            groupedA1Elems <= 131072U && groupedC0Elems <= 32768U) {
            t->load3dRows = rows;
            t->load3dM = tileM;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = 32U;
            const uint32_t blocks = jobs < aic ? jobs : aic;
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems = static_cast<size_t>(t->N) * t->CIn * paddedH * t->WIn;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(blocks) * 2U * 32U * 32U;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace +
                                  (inputElems + weightElems + cubeElems) * sizeof(uint16_t),
                              CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_N32);
        }
    }
    if (dtype == ge::DT_FLOAT && (t->CIn % 8U) == 0U && t->CIn <= 32U && (t->COut % 32U) == 0U &&
        t->KH * t->KW <= 25U && t->WOut > 28U &&
        (static_cast<uint64_t>(t->HIn) * t->WIn % 8U) == 0U) {
        const uint32_t rows = 1U;
        const uint32_t cols = t->WOut < 64U ? t->WOut : 64U;
        const uint32_t patchRows = (t->KH - 1U) * t->dilationH + 1U;
        const uint32_t patchElems = patchRows * t->WIn * 8U;
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        if (aic == 0U) {
            aic = 1U;
        }
        const uint32_t spatialJobs = t->N * t->HOut * ((t->WOut + cols - 1U) / cols);
        const uint32_t jobs = spatialJobs * (t->COut / 32U);
        if (cols != 0U && patchElems <= 32768U && jobs != 0U) {
            t->load3dRows = rows;
            t->load3dM = cols;
            t->load3dPatchRows = patchRows;
            t->load3dCubeN = 32U;
            const uint32_t blocks = aic;
            const uint32_t paddedH = t->HIn + 2U * t->padTop;
            const size_t inputElems =
                static_cast<size_t>(t->N) * (t->CIn / 8U) * paddedH * t->WIn * 8U;
            const size_t weightElems = static_cast<size_t>(t->COut) * t->CIn * t->KH * t->KW;
            const size_t cubeElems = static_cast<size_t>(blocks) * 2U * 64U * 32U;
            constexpr size_t refineCountBytes = 40U * 32U;
            constexpr size_t refineDescBytes = 40U * 512U * 16U;
            return SelectMode(context, t, 4U, blocks, blocks * 2U,
                              libWorkspace + (inputElems + weightElems + cubeElems) * sizeof(float) +
                                  refineCountBytes + refineDescBytes,
                              CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_KWIDE);
        }
    }
    const bool fp16TinyHighReductionDirect =
        dtype == ge::DT_FLOAT16 && reduction >= 4096U && spatial < 16U;
    if (fp16TinyHighReductionDirect) {
        uint32_t cores = static_cast<uint32_t>(platform.GetCoreNumAiv());
        if (cores == 0U) {
            cores = 1U;
        }
        uint32_t jobs = t->N * t->COut;
        uint32_t blocks = jobs < cores ? jobs : cores;
        if (blocks == 0U) {
            blocks = 1U;
        }
        return SelectMode(context, t, 0U, blocks, blocks, 0U, CONV2D_TPL_SCH_MODE_FP16_DIRECT);
    }
    const bool fp32UnitStrideUndilated = dtype == ge::DT_FLOAT && t->N >= 1U && t->strideH == 1U &&
                                         t->strideW == 1U && t->dilationH == 1U &&
                                         t->dilationW == 1U;
    const bool fp32Compact3x3 = fp32UnitStrideUndilated && t->KH == 3U && t->KW == 3U &&
                                t->padTop == 1U && t->padLeft == 1U && spatial <= 2048U;
    const bool fp32LargeK5 = fp32UnitStrideUndilated && t->KH == 5U && t->KW == 5U &&
                             t->padTop == 2U && t->padLeft == 2U && spatial > 8192U &&
                             spatial <= 65536U;
    const bool useIm2Col =
        dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16 || fp32Compact3x3 || fp32LargeK5;
    if (!useIm2Col) {
        uint32_t cores = static_cast<uint32_t>(platform.GetCoreNumAiv());
        if (cores == 0U) {
            cores = 1U;
        }
        uint32_t jobs = t->N * t->COut;
        uint32_t blocks = jobs < cores ? jobs : cores;
        if (blocks == 0U) {
            blocks = 1U;
        }
        const uint32_t mode = dtype == ge::DT_FLOAT
                                  ? CONV2D_TPL_SCH_MODE_FP32_DIRECT
                                  : (dtype == ge::DT_BF16 ? CONV2D_TPL_SCH_MODE_BF16_DIRECT
                                                          : CONV2D_TPL_SCH_MODE_FP16_DIRECT);
        return SelectMode(context, t, 0U, blocks, blocks, 0U, mode);
    }
    MatmulApiTiling cube;
    const DataType inputType =
        dtype == ge::DT_FLOAT
            ? DataType::DT_FLOAT
            : (dtype == ge::DT_FLOAT16 ? DataType::DT_FLOAT16 : DataType::DT_BF16);
    cube.SetAType(TPosition::GM, CubeFormat::ND, inputType);
    cube.SetBType(TPosition::GM, CubeFormat::ND, inputType);
    cube.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    const uint32_t baseM = t->COut < 128U ? t->COut : 128U;
    uint32_t cubeCores = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (cubeCores == 0U) {
        cubeCores = 1U;
    }
    const bool occupancyTiled =
        t->WOut >= 256U || spatial > 8192U || (spatial <= 128U && reduction >= 2048U);
    uint32_t baseN = dtype == ge::DT_BF16
                         ? 16U
                         : (dtype == ge::DT_FLOAT ? (spatial <= 2048U ? 64U : 224U) : 64U);
    if (occupancyTiled) {
        const uint32_t targetNBlocks = (cubeCores + t->N - 1U) / t->N;
        const uint32_t rawBaseN = (spatial + targetNBlocks - 1U) / targetNBlocks;
        baseN = rawBaseN < 16U ? 16U : ((rawBaseN + 15U) & ~15U);
        if (baseN > 512U) {
            baseN = 512U;
        }
        const uint32_t alignedRow = (t->WOut + 15U) & ~15U;
        if (t->WOut < 256U && baseN > alignedRow) {
            baseN = alignedRow;
        }
    }
    if (fp32LargeK5 && (t->WOut % 4U) == 0U && t->WOut <= 320U) {
        baseN = t->WOut <= 160U ? 2U * t->WOut : t->WOut;
    }
    const bool twoRowVectorTile = dtype != ge::DT_FLOAT && t->strideW == 1U &&
                                  (t->WOut % 8U) == 0U && (t->WOut % 16U) != 0U &&
                                  t->WOut <= 256U && t->N * ((t->HOut + 1U) / 2U) >= cubeCores;
    const bool fourRowVectorTile = dtype != ge::DT_FLOAT && t->strideW == 1U &&
                                   (t->WOut % 4U) == 0U && (t->WOut % 8U) != 0U &&
                                   t->WOut <= 256U && reduction >= 4096U;
    if (twoRowVectorTile) {
        baseN = 2U * t->WOut;
    } else if (fourRowVectorTile) {
        baseN = 4U * t->WOut;
    }
    if (spatial < baseN) {
        baseN = spatial;
    }
    const uint32_t baseK = reduction < 64U ? reduction : 64U;
    cube.SetOrgShape(t->COut, baseN, reduction);
    cube.SetShape(baseM, baseN, reduction);
    cube.SetFixSplit(baseM, baseN, baseK);
    cube.SetBias(false);
    cube.SetBufferSpace(-1, -1, -1);
    if (cube.GetTiling(t->cubeTiling) == -1) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t runtimeBaseM = static_cast<uint32_t>(t->cubeTiling.baseM);
    const uint32_t runtimeBaseN = static_cast<uint32_t>(t->cubeTiling.baseN);
    if (runtimeBaseM == 0U || runtimeBaseN == 0U) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t tileCount = t->N * ((spatial + runtimeBaseN - 1U) / runtimeBaseN);
    uint32_t blocks = tileCount < cubeCores ? tileCount : cubeCores;
    if (blocks == 0U) {
        blocks = 1U;
    }
    t->useCube = dtype == ge::DT_FLOAT ? 3U : 2U;
    t->blockDim = blocks;
    t->aivWorkers = 1U;
    context->SetBlockDim(blocks);
    if (size_t *workspace = context->GetWorkspaceSizes(1); workspace != nullptr) {
        const size_t im2colCount = static_cast<size_t>(blocks) * reduction * runtimeBaseN;
        const size_t elemBytes = dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
        const size_t im2colBytes = (im2colCount * elemBytes + 31U) & ~static_cast<size_t>(31U);
        const size_t mBlocks = (t->COut + runtimeBaseM - 1U) / runtimeBaseM;
        const size_t outputBlockElems =
            (mBlocks * runtimeBaseM * runtimeBaseN + 7U) & ~static_cast<size_t>(7U);
        workspace[0] = libWorkspace + im2colBytes +
                       static_cast<size_t>(blocks) * outputBlockElems * sizeof(float);
    }
    const uint32_t mode = dtype == ge::DT_FLOAT
                              ? CONV2D_TPL_SCH_MODE_FP32_IM2COL_CUBE
                              : (dtype == ge::DT_BF16 ? CONV2D_TPL_SCH_MODE_BF16_IM2COL_CUBE
                                                      : CONV2D_TPL_SCH_MODE_FP16_IM2COL_CUBE);
    ASCENDC_TPL_SEL_PARAM(context, mode);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse([[maybe_unused]] gert::TilingParseContext *context) {
    return ge::GRAPH_SUCCESS;
}
struct Conv2DCompileInfo {};
IMPL_OP_OPTILING(Conv2D).Tiling(Conv2DTilingFunc).TilingParse<Conv2DCompileInfo>(Parse);
}
