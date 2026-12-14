/*!
 * \file confusion_mul_grad_tiling.cpp
 * \brief ConfusionMulGrad modular host tiling dispatcher (dynamic topology, <=24B TilingData)
 */

#include "tiling/platform/platform_ascendc.h"
#include "cmg_host_all.h"
#include "cmg_host_row.h"
#include "cmg_host_col.h"

#define CMG_CHECK_NULL(ptr) \
    do {                    \
        if ((ptr) == nullptr) { \
            return ge::GRAPH_FAILED; \
        }                   \
    } while (0)

namespace optiling {

static ge::graphStatus ConfusionMulGradTilingFunc(gert::TilingContext* context)
{
    CMG_CHECK_NULL(context);

    static const uint32_t kCachedCoreNumAiv = [&]() -> uint32_t {
        auto platformInfo = context->GetPlatformInfo();
        if (platformInfo == nullptr) {
            return 40U;
        }
        platform_ascendc::PlatformAscendC plat(platformInfo);
        uint32_t c = plat.GetCoreNumAiv();
        return (c > 0U) ? c : 40U;
    }();
#ifdef LOCAL_CAP_AIV
    const uint32_t coreLim = std::min<uint32_t>(
        std::min<uint32_t>(kCachedCoreNumAiv, static_cast<uint32_t>(LOCAL_CAP_AIV)), 64U);
#else
    const uint32_t coreLim = std::min<uint32_t>(kCachedCoreNumAiv, 64U);
#endif

    const gert::StorageShape* in0Shape = context->GetInputShape(0);
    CMG_CHECK_NULL(in0Shape);
    const gert::Shape& storageShape = in0Shape->GetStorageShape();
    if (storageShape.GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    const int64_t mDim64 = storageShape.GetDim(0);
    const int64_t nDim64 = storageShape.GetDim(1);
    if (mDim64 <= 0 || nDim64 <= 0 || mDim64 > 65536 || nDim64 > 65536) {
        return ge::GRAPH_FAILED;
    }

    const gert::CompileTimeTensorDesc* in0Desc = context->GetInputDesc(0);
    CMG_CHECK_NULL(in0Desc);
    const ge::DataType dtype = in0Desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const bool isFp16 = (dtype == ge::DT_FLOAT16);

    bool hasAxis0 = false;
    bool hasAxis1 = false;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const gert::TypedContinuousVector<int64_t>* axisVec = attrs->GetListInt(0);
        if (axisVec == nullptr || axisVec->GetSize() == 0U) {
            hasAxis0 = true;
            hasAxis1 = true;
        } else {
            const int64_t* data = axisVec->GetData();
            const size_t sz = axisVec->GetSize();
            for (size_t i = 0; i < sz; ++i) {
                int64_t v = data[i];
                if (v < 0) {
                    v += 2;
                }
                if (v == 0) {
                    hasAxis0 = true;
                } else if (v == 1) {
                    hasAxis1 = true;
                } else {
                    return ge::GRAPH_FAILED;
                }
            }
        }
    } else {
        hasAxis0 = true;
        hasAxis1 = true;
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    CMG_CHECK_NULL(currentWorkspace);
    currentWorkspace[0] = 0U;

    ConfusionMulGradTilingBuf* tilingBuf = context->GetTilingData<ConfusionMulGradTilingBuf>();
    CMG_CHECK_NULL(tilingBuf);
    ConfusionMulGradTilingData* tiling = &tilingBuf->slots[0].data;

    CmgHostShapeCtx sc{};
    sc.M = static_cast<uint32_t>(mDim64);
    sc.N = static_cast<uint32_t>(nDim64);
    sc.totalElems = static_cast<uint64_t>(sc.M) * static_cast<uint64_t>(sc.N);
    sc.elemSize = isFp16 ? 2U : 4U;
    sc.alignElems = isFp16 ? 16U : 8U;
    sc.isFp16 = isFp16;
    sc.row32Aligned = ((sc.N % sc.alignElems) == 0U);
    sc.workingSetBytes = sc.totalElems * static_cast<uint64_t>(sc.elemSize) * 4ULL;
    sc.coreLim = coreLim;
    // Scale active AIV cap with working-set footprint (<=20 for <1 MiB L2-resident, <=32 for 1..8 MiB 8-AIV-aligned window)
    sc.activeCoreLim = (sc.workingSetBytes > 8ULL * 1024ULL * 1024ULL)
        ? coreLim
        : ((sc.workingSetBytes >= 1024ULL * 1024ULL) ? std::min<uint32_t>(coreLim, 32U)
                                                     : std::min<uint32_t>(coreLim, 20U));
    sc.baseFlags = sc.row32Aligned ? 1U : 0U;

    tiling->mDim = sc.M;
    tiling->nDim = sc.N;
    tiling->param0 = 0U;
    tiling->param1 = 0U;
    tiling->param2 = 0U;

    ge::graphStatus status = ge::GRAPH_FAILED;
    if (hasAxis0 && hasAxis1) {
        status = ComputeTilingAll(context, tiling, currentWorkspace, sc);
    } else if (hasAxis1) {
        status = ComputeTilingRow(context, tiling, currentWorkspace, sc);
    } else {
        status = ComputeTilingCol(context, tiling, currentWorkspace, sc);
    }
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    const uint64_t tKey = context->GetTilingKey();
    if (tKey == GET_TPL_TILING_KEY(CMG_TPL_ROW_SMALL) ||
        tKey == GET_TPL_TILING_KEY(CMG_TPL_COL_SMALL) ||
        tKey == GET_TPL_TILING_KEY(CMG_TPL_ALL_SMALL)) {
        context->GetRawTilingData()->SetDataSize(sizeof(ConfusionMulGradTilingData));
    } else {
        for (uint32_t i = 1U; i < 16U; ++i) {
            tilingBuf->slots[i].data = tilingBuf->slots[0].data;
        }
        context->GetRawTilingData()->SetDataSize(sizeof(ConfusionMulGradTilingBuf));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionMulGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionMulGradCompileInfo {};

IMPL_OP_OPTILING(ConfusionMulGrad)
    .Tiling(ConfusionMulGradTilingFunc)
    .TilingParse<ConfusionMulGradCompileInfo>(TilingParseForConfusionMulGrad);

} // namespace optiling
