/*!
 * \file mhc_sinkhorn_grad_tiling.cpp
 * \brief MhcSinkhornGrad 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/mhc_sinkhorn_grad_tiling_data.h"
#include "../op_kernel/mhc_sinkhorn_grad_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MhcSinkhornGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* gradStorageShape = context->GetInputShape(0);
    const gert::StorageShape* normStorageShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, normStorageShape);

    const gert::Shape& gradShape = gradStorageShape->GetStorageShape();
    const gert::Shape& normShape = normStorageShape->GetStorageShape();

    int64_t gradDimNum = static_cast<int64_t>(gradShape.GetDimNum());
    OP_CHECK_IF(gradDimNum < 2, OP_LOGE(context, "gradOutput dimNum < 2"), return ge::GRAPH_FAILED);

    int64_t n = gradShape.GetDim(gradDimNum - 1);
    int64_t totalT = 1;
    for (int64_t i = 0; i < gradDimNum - 2; ++i) {
        totalT *= gradShape.GetDim(i);
    }
    int64_t numIters = (normShape.GetDimNum() > 0) ? (normShape.GetDim(0) / 2) : 1;

    bool useFast = ((totalT * numIters * n < 200000LL) && (numIters <= 20) && !(n == 8 && numIters >= 20)) ||
                   (n == 4 && totalT >= 4096);

    MhcSinkhornGradTilingData* tiling = context->GetTilingData<MhcSinkhornGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // Universal Zero-TPipe BareVec fast path for small shapes (n=4 T<=16*coreNum, n=6 T<=4*coreNum, n=8 T<=8*coreNum)
    bool useBareVec = useFast && (numIters <= 20) && (
        (n == 4 && totalT <= 16 * coreNum) ||
        (n == 6 && totalT <= 4 * coreNum) ||
        (n == 8 && totalT <= 8 * coreNum));
    if (useBareVec) {
        int64_t usedCoreNum = 1;
        int64_t baseT = 1;
        int64_t extraCores = 0;
        if (totalT == 1) {
            usedCoreNum = 1;
            baseT = 1;
            extraCores = 0;
        } else if ((n == 4 || n == 6) && totalT == 2) {
            usedCoreNum = 1;
            baseT = 2;
            extraCores = 0;
        } else if ((n == 4 || n == 6) && ((totalT & 1) == 0)) {
            int64_t totalPairs = totalT / 2;
            usedCoreNum = std::min(totalPairs, coreNum);
            baseT = (totalPairs / usedCoreNum) * 2;
            extraCores = totalPairs % usedCoreNum;
        } else {
            usedCoreNum = std::min(totalT, coreNum);
            baseT = totalT / usedCoreNum;
            extraCores = totalT % usedCoreNum;
        }
        tiling->totalT = totalT;
        tiling->n = n;
        tiling->numIters = numIters;
        tiling->usedCoreNum = usedCoreNum;
        tiling->baseT = baseT;
        tiling->extraCores = extraCores;
        tiling->maxTileT = 16;
        uint32_t launchCores = static_cast<uint32_t>((usedCoreNum < 8) ? 8 : usedCoreNum);
        context->SetBlockDim(launchCores);
        context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_5));
        return ge::GRAPH_SUCCESS;
    }

    // Dedicated Zero-TPipe 2D-Preload Fast N=6 Mid kernel (C06 T=500 K=10, C08 T=512 K=15: 4*coreNum < T <= 16*coreNum)
    if (useFast && n == 6 && totalT <= 16 * coreNum && numIters <= 20) {
        int64_t usedCoreNum = 1;
        int64_t baseT = 1;
        int64_t extraCores = 0;
        if ((totalT & 1) == 0) {
            int64_t totalPairs = totalT / 2;
            usedCoreNum = std::min(totalPairs, coreNum);
            baseT = (totalPairs / usedCoreNum) * 2;
            extraCores = totalPairs % usedCoreNum;
        } else {
            usedCoreNum = std::min(totalT, coreNum);
            baseT = totalT / usedCoreNum;
            extraCores = totalT % usedCoreNum;
        }
        tiling->totalT = totalT;
        tiling->n = n;
        tiling->numIters = numIters;
        tiling->usedCoreNum = usedCoreNum;
        tiling->baseT = baseT;
        tiling->extraCores = extraCores;
        tiling->maxTileT = 16;
        context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
        context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_7));
        return ge::GRAPH_SUCCESS;
    }

    // Dedicated Zero-TPipe 2D-Preload Exact N=8 kernel (C07: T<=8*coreNum, numIters<=34)
    if (!useFast && n == 8 && totalT <= 8 * coreNum && numIters <= 34) {
        int64_t usedCoreNum = (totalT == 1) ? 1 : std::min(totalT, coreNum);
        int64_t baseT = (totalT == 1) ? 1 : (totalT / usedCoreNum);
        int64_t extraCores = (totalT == 1) ? 0 : (totalT % usedCoreNum);
        tiling->totalT = totalT;
        tiling->n = n;
        tiling->numIters = numIters;
        tiling->usedCoreNum = usedCoreNum;
        tiling->baseT = baseT;
        tiling->extraCores = extraCores;
        tiling->maxTileT = 8;
        context->SetBlockDim(static_cast<uint32_t>((usedCoreNum < 8) ? 8 : usedCoreNum));
        context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_6));
        return ge::GRAPH_SUCCESS;
    }

    int64_t usedCoreNum = (totalT == 1) ? 1 : std::min(totalT, coreNum);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }
    int64_t baseT = totalT / usedCoreNum;
    int64_t extraCores = totalT % usedCoreNum;
    if (totalT == 1) {
        baseT = 1;
        extraCores = 0;
    } else if (n == 6 && ((totalT & 3) == 0) && totalT >= usedCoreNum * 4) {
        int64_t totalG = totalT / 4;
        baseT = (totalG / usedCoreNum) * 4;
        extraCores = totalG % usedCoreNum;
    }

    int64_t maxTileT = 64;
    if (n == 4) {
        maxTileT = 448;
    } else if (!useFast && n == 8) {
        maxTileT = 104;
    } else if (n == 6) {
        maxTileT = 128;
    }

    tiling->totalT = totalT;
    tiling->n = n;
    tiling->numIters = numIters;
    tiling->usedCoreNum = usedCoreNum;
    tiling->baseT = baseT;
    tiling->extraCores = extraCores;
    tiling->maxTileT = maxTileT;

    context->SetBlockDim(static_cast<uint32_t>((usedCoreNum < 8) ? 8 : usedCoreNum));
    if (n == 4) {
        context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_0));
    } else if (useFast) {
        if (n == 6) {
            context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_3));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_4));
        }
    } else if (n == 8) {
        context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_1));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(MHCSINKHORNGRAD_TPL_SCH_MODE_2));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMhcSinkhornGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MhcSinkhornGradCompileInfo {};

IMPL_OP_OPTILING(MhcSinkhornGrad).Tiling(MhcSinkhornGradTilingFunc).TilingParse<MhcSinkhornGradCompileInfo>(TilingParseForMhcSinkhornGrad);

} // namespace optiling
