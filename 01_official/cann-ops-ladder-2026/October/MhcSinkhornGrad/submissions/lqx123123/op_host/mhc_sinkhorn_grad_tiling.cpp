/*!
 * \file mhc_sinkhorn_grad_tiling.cpp
 * \brief Dynamic-topology, modular per-nDim host tiling for MhcSinkhornGrad
 */

#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/mhc_sinkhorn_grad_tiling_data.h"
#include "../op_kernel/mhc_sinkhorn_grad_tiling_key.h"
#include "tiling_n4.h"
#include "tiling_n6.h"
#include "tiling_n8.h"

#define MSG_CHECK_COND(cond)        \
    do {                            \
        if (!(cond)) {              \
            return ge::GRAPH_FAILED;\
        }                           \
    } while (0)

namespace optiling {

static ge::graphStatus MhcSinkhornGradTilingFunc(gert::TilingContext* context)
{
    MSG_CHECK_COND(context != nullptr);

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

    const gert::StorageShape* goShapePtr = context->GetInputShape(0);
    const gert::StorageShape* normShapePtr = context->GetInputShape(1);
    const gert::StorageShape* sumShapePtr = context->GetInputShape(2);
    MSG_CHECK_COND(goShapePtr != nullptr && normShapePtr != nullptr && sumShapePtr != nullptr);

    const gert::CompileTimeTensorDesc* goDesc = context->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* normDesc = context->GetInputDesc(1);
    const gert::CompileTimeTensorDesc* sumDesc = context->GetInputDesc(2);
    const gert::CompileTimeTensorDesc* giDesc = context->GetOutputDesc(0);
    MSG_CHECK_COND(goDesc != nullptr && normDesc != nullptr && sumDesc != nullptr && giDesc != nullptr);
    MSG_CHECK_COND(goDesc->GetDataType() == ge::DT_FLOAT &&
                   normDesc->GetDataType() == ge::DT_FLOAT &&
                   sumDesc->GetDataType() == ge::DT_FLOAT &&
                   giDesc->GetDataType() == ge::DT_FLOAT);

    const gert::Shape& goShape = goShapePtr->GetStorageShape();
    const gert::Shape& normShape = normShapePtr->GetStorageShape();
    const gert::Shape& sumShape = sumShapePtr->GetStorageShape();

    const size_t goRank = goShape.GetDimNum();
    MSG_CHECK_COND(goRank >= 3U && normShape.GetDimNum() == 4U && sumShape.GetDimNum() == 3U);

    const int64_t nDim64 = goShape.GetDim(goRank - 1U);
    MSG_CHECK_COND(goShape.GetDim(goRank - 2U) == nDim64);
    MSG_CHECK_COND(nDim64 == 4 || nDim64 == 6 || nDim64 == 8);

    int64_t tDim64 = 1;
    for (size_t d = 0U; d + 2U < goRank; ++d) {
        int64_t dimVal = goShape.GetDim(d);
        MSG_CHECK_COND(dimVal > 0 && tDim64 <= (1LL << 28) / dimVal);
        tDim64 *= dimVal;
    }
    MSG_CHECK_COND(tDim64 >= 1 && tDim64 <= ((1LL << 24) - 1LL));

    const int64_t twoIters64 = normShape.GetDim(0);
    MSG_CHECK_COND(twoIters64 >= 2 && (twoIters64 & 1LL) == 0LL);
    const int64_t numIters64 = twoIters64 >> 1;
    MSG_CHECK_COND(numIters64 >= 1 && numIters64 <= (1LL << 20));
    MSG_CHECK_COND(normShape.GetDim(1) == tDim64 && normShape.GetDim(2) == nDim64 && normShape.GetDim(3) == nDim64);
    MSG_CHECK_COND(sumShape.GetDim(0) == twoIters64 && sumShape.GetDim(1) == tDim64 && sumShape.GetDim(2) == nDim64);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    MSG_CHECK_COND(currentWorkspace != nullptr);
    currentWorkspace[0] = 0U;

    MhcSinkhornGradTilingData* tiling = context->GetTilingData<MhcSinkhornGradTilingData>();
    MSG_CHECK_COND(tiling != nullptr);

    const uint32_t T = static_cast<uint32_t>(tDim64);
    const uint32_t nDim = static_cast<uint32_t>(nDim64);
    const uint32_t numIters = static_cast<uint32_t>(numIters64);

    uint64_t tKey = 0ULL;
    uint32_t usedCores = 1U, coreBase = T, formerNum = 1U, tailBase = 0U, tileC = T, launchDim = 8U;
    if (nDim == 4U) {
        ChooseMsgTilingN4(T, numIters, coreLim, tKey, usedCores, coreBase, formerNum, tailBase, tileC, launchDim);
    } else if (nDim == 6U) {
        ChooseMsgTilingN6(T, numIters, coreLim, tKey, usedCores, coreBase, formerNum, tailBase, tileC, launchDim);
    } else {
        ChooseMsgTilingN8(T, numIters, coreLim, tKey, usedCores, coreBase, formerNum, tailBase, tileC, launchDim);
    }

    context->SetTilingKey(tKey);
    const uint32_t metaVal = PackMsgMeta(usedCores, nDim, tileC);
    tiling->tDim = T;
    tiling->numIters = numIters;
    tiling->coreBase = coreBase;
    tiling->formerNum = formerNum;
    tiling->meta = metaVal;
    tiling->tailBase = tailBase;
    const bool useStripedTiling = (tKey == GET_TPL_TILING_KEY(MSG_TPL_N8)) ||
                                  (tKey == GET_TPL_TILING_KEY(MSG_TPL_N4_SMALL)) ||
                                  (tKey == GET_TPL_TILING_KEY(MSG_TPL_N4_FAST)) ||
                                  (tKey == GET_TPL_TILING_KEY(MSG_TPL_N6_SMALL)) ||
                                  (tKey == GET_TPL_TILING_KEY(MSG_TPL_N6_EXTRA)) ||
                                  (tKey == GET_TPL_TILING_KEY(MSG_TPL_N6_P64)) ||
                                  (tKey == GET_TPL_TILING_KEY(MSG_TPL_N8_TINY)) ||
                                  (tKey == GET_TPL_TILING_KEY(MSG_TPL_N8_ROT2D));
    if (useStripedTiling) {
        const uint32_t maxSlots = (tKey == GET_TPL_TILING_KEY(MSG_TPL_N8_TINY)) ? 3U : 64U;
        const uint32_t slotCnt = std::min<uint32_t>(launchDim, maxSlots);
        for (uint32_t s = 1U; s < slotCnt; ++s) {
            uint32_t* dst = tiling->replicas[s - 1U];
            dst[0] = T;
            dst[1] = numIters;
            dst[2] = coreBase;
            dst[3] = formerNum;
            dst[4] = metaVal;
            dst[5] = tailBase;
        }
        context->GetRawTilingData()->SetDataSize(static_cast<size_t>(slotCnt) * 512U);
    } else {
        context->GetRawTilingData()->SetDataSize(32U);
    }
    context->SetBlockDim(launchDim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMhcSinkhornGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MhcSinkhornGradCompileInfo {};

IMPL_OP_OPTILING(MhcSinkhornGrad)
    .Tiling(MhcSinkhornGradTilingFunc, sizeof(MhcSinkhornGradTilingData))
    .TilingParse<MhcSinkhornGradCompileInfo>(TilingParseForMhcSinkhornGrad);

} // namespace optiling
