#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/quant_matmul_sigmoid_mul_quant_tiling_data.h"
#include "../op_kernel/quant_matmul_sigmoid_mul_quant_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;

static inline uint32_t PackAux0(
    QmsPanel panel, bool tx1, bool tx2, bool padCube,
    uint32_t usedAic, uint32_t mCnt, uint32_t nCnt, uint32_t kParts, uint32_t spillWaves)
{
    return (static_cast<uint32_t>(panel) & 0x7U) |
           ((tx1 ? 1U : 0U) << 3U) |
           ((tx2 ? 1U : 0U) << 4U) |
           ((padCube ? 1U : 0U) << 5U) |
           ((usedAic & 0x3FU) << 6U) |
           ((mCnt & 0x3FU) << 12U) |
           ((nCnt & 0x3FU) << 18U) |
           ((kParts & 0xFU) << 24U) |
           (((spillWaves >> 1U) & 0xFU) << 28U);
}

static inline uint32_t PackAux1(uint32_t singleCoreK, uint32_t tileRows, uint32_t tileCols)
{
    return (singleCoreK & 0xFFFFU) |
           ((tileRows & 0xFFU) << 16U) |
           ((tileCols & 0xFFU) << 24U);
}

static inline uint32_t PackAux2(uint32_t uBlk512, uint32_t amaxBlk512)
{
    return (uBlk512 & 0xFFFFU) | ((amaxBlk512 & 0xFFFFU) << 16U);
}

static ge::graphStatus QuantMatmulSigmoidMulQuantTilingFunc(gert::TilingContext* context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    static const uint32_t aivCount = ascendcPlatform.GetCoreNumAiv();
    static const uint32_t cores = std::min({static_cast<uint32_t>(ascendcPlatform.GetCoreNumAic()), aivCount / 2U, QMS_MAX_CORES});
    static const uint64_t sysWs = ascendcPlatform.GetLibApiWorkSpaceSize();
    if (!cores) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* x1ShapePtr = context->GetInputShape(0);
    const gert::StorageShape* x2ShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1ShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2ShapePtr);
    const gert::Shape& x1Shape = x1ShapePtr->GetStorageShape();
    const gert::Shape& x2Shape = x2ShapePtr->GetStorageShape();
    if (x1Shape.GetDimNum() != 2 || x2Shape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    bool tx1 = false;
    bool tx2 = false;
    if (attrs != nullptr) {
        const bool* p1 = attrs->GetAttrPointer<bool>(0);
        const bool* p2 = attrs->GetAttrPointer<bool>(1);
        if (p1 != nullptr) tx1 = *p1;
        if (p2 != nullptr) tx2 = *p2;
    }

    int64_t M = tx1 ? x1Shape.GetDim(1) : x1Shape.GetDim(0);
    int64_t K = tx1 ? x1Shape.GetDim(0) : x1Shape.GetDim(1);
    int64_t N = tx2 ? x2Shape.GetDim(0) : x2Shape.GetDim(1);
    if (M <= 0 || K <= 0 || N <= 0 || K != x2Shape.GetDim(tx2 ? 1 : 0)) {
        return ge::GRAPH_FAILED;
    }

    QuantMatmulSigmoidMulQuantTilingData* tiling = context->GetTilingData<QuantMatmulSigmoidMulQuantTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    const uint32_t layout = (tx1 ? 1U : 0U) | (tx2 ? 2U : 0U);
    const uint64_t mn = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
    const uint32_t m = static_cast<uint32_t>(M);
    const uint32_t n = static_cast<uint32_t>(N);
    const uint32_t k = static_cast<uint32_t>(K);
    const auto up = [](uint32_t v, uint32_t unit) { return CeilAlign(v, unit); };
    const auto up64 = [](uint64_t v, uint64_t unit) { return CeilAlign(v, unit); };
    const auto div = [](uint32_t v, uint32_t unit) { return CeilDiv(v, unit); };
    const uint32_t kp = up(k, 32U);

    tiling->m = m;
    tiling->k = k;
    tiling->n = n;
    tiling->aux0 = 0U;
    tiling->aux1 = 0U;
    tiling->aux2 = 0U;

    const bool tiny = !(tx1 && tx2) &&
        ((mn <= 256U && k <= 64U && mn * k <= 8192U && m * k <= 2048U && k * n <= 4096U) ||
        (!tx1 && tx2 && m <= 32U && n <= 64U && mn <= 512U && k <= 64U && k % 8U == 0U));
    if (tiny) {
        currentWorkspace[0] = 0U;
        context->SetBlockDim(std::min(8U, aivCount));
        context->SetTilingKey(GET_TPL_TILING_KEY(layout));
        return ge::GRAPH_SUCCESS;
    }

    if (mn <= 4096ULL && kp == k && k <= 128U && up(m, 32U) * k <= 16384U &&
        up(n, 32U) * k <= 16384U && up(m, 16U) * up(n, 32U) <= 8192U) {
        tiling->aux0 = PackAux0(QmsPanel::Direct, tx1, tx2, false, 1U, 1U, 1U, 1U, 0U);
        currentWorkspace[0] = static_cast<size_t>(up64(mn * 4ULL + 64ULL, 512ULL));
        context->SetBlockDim(std::min(4U, cores));
        context->SetScheduleMode(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(8U));
        return ge::GRAPH_SUCCESS;
    }

    uint32_t mCnt = 1U;
    uint32_t nCnt = 1U;
    uint32_t usedAic = 1U;
    uint32_t kParts = 1U;
    uint32_t spillWaves = 0U;
    uint32_t singleCoreK = (k <= 65535U) ? k : 0U;
    uint32_t tileRows = 0U;
    uint32_t tileCols = 0U;
    bool padCube = false;
    uint64_t pOff = 0ULL;

    auto grid = [&](uint32_t rows, uint32_t cols) {
        mCnt = rows;
        nCnt = cols;
        usedAic = rows * cols;
    };
    auto tryLaunch = [&](QmsPanel panel, uint64_t productBytes, uint64_t intermediateBytes = 0ULL) -> bool {
        const uint64_t uOff = pOff + up64(productBytes, 512ULL);
        const uint64_t amaxOff = uOff + up64(intermediateBytes, 512ULL);
        const uint64_t uBlk = uOff >> 9U;
        const uint64_t amaxBlk = amaxOff >> 9U;
        if (uBlk > 65535ULL || amaxBlk > 65535ULL || mCnt > 63U || nCnt > 63U || usedAic > QMS_MAX_CORES) {
            return false;
        }
        tiling->aux0 = PackAux0(panel, tx1, tx2, padCube, usedAic, mCnt, nCnt, kParts, spillWaves);
        tiling->aux1 = PackAux1(singleCoreK, tileRows, tileCols);
        tiling->aux2 = PackAux2(static_cast<uint32_t>(uBlk), static_cast<uint32_t>(amaxBlk));
        const uint64_t amaxTail = (panel == QmsPanel::SplitK) ? 4096ULL : 512ULL;
        currentWorkspace[0] = static_cast<size_t>(sysWs + amaxOff + amaxTail);
        context->SetBlockDim(usedAic);
        context->SetTilingKey(GET_TPL_TILING_KEY(panel == QmsPanel::Stream ? 3U : (4U | layout)));
        return true;
    };

    const uint32_t spatial = div(m, 128U) * div(n, 128U);
    if (!tx1 && tx2 && m % 128U == 0U && n % 128U == 0U && k % 256U == 0U &&
        spatial * 4U <= cores && k / 256U >= 8U) {
        const uint32_t slabs = k / 256U;
        const uint32_t parts = (spatial * 5U <= cores && slabs % 5U == 0U && slabs % 4U != 0U) ? 5U : 4U;
        grid(m / 128U, n / 128U);
        kParts = parts;
        usedAic = spatial * parts;
        if (tryLaunch(QmsPanel::SplitK, (mn + 128ULL) * parts * sizeof(int32_t))) {
            return ge::GRAPH_SUCCESS;
        }
    }

    const uint32_t sm = mn <= 8192U ? 32U : 64U;
    const uint32_t sn = mn <= 8192U ? 32U : (n % 128U == 0U ? 128U : 64U);
    const uint32_t mc = div(m, sm), nc = div(n, sn);
    const bool nnNeedsPacking = !tx1 && !tx2 && (k % 32U != 0U || n % 32U != 0U);
    if (!nnNeedsPacking && mc * nc <= cores && kp * std::max(sm, sn) <= 65536U && kp <= 512U && m % sm != 1U) {
        grid(mc, nc);
        tileRows = sm;
        tileCols = sn;
        padCube = ((tx1 && (m % 32U || k % 32U)) || (!tx2 && (n % 32U || k % 32U)));
        pOff = padCube ? (up64(static_cast<uint64_t>(mc * sm) * kp, 512ULL) +
                          up64(static_cast<uint64_t>(nc * sn) * kp, 512ULL)) : 0ULL;
        if (tryLaunch(QmsPanel::Direct, uint64_t(mc * nc) * (sm * sn + 128U) * sizeof(int32_t))) {
            return ge::GRAPH_SUCCESS;
        }
        padCube = false;
        pOff = 0ULL;
        tileRows = 0U;
        tileCols = 0U;
    }

    if (tx1 && tx2 && m % 128U == 0U && n % 128U == 0U && k % 256U == 0U &&
        k >= 512U && spatial <= cores) {
        grid(m / 128U, n / 128U);
        if (tryLaunch(QmsPanel::TransposedSlabs, uint64_t(spatial) * 16512U * sizeof(int32_t))) {
            return ge::GRAPH_SUCCESS;
        }
    }

    const uint32_t panelRows = div(m, 96U);
    const uint32_t panelCols = div(n, 96U);
    if (!tx1 && !tx2 && panelRows * panelCols <= cores && m % 96U != 1U && m >= 2U) {
        const uint32_t groups = std::min(cores / panelRows, std::max(panelCols, (n + 32U) / 64U));
        const bool twoWaveB = (k > 512U && kp <= 800U && m > 192U && m <= 384U && (m - 192U) >= 98U && groups <= 4U);
        const uint32_t mGridUse = twoWaveB ? 2U : panelRows;
        grid(mGridUse, groups);
        tileRows = twoWaveB ? 192U : 96U;
        const uint32_t slabs = div(k, 320U);
        singleCoreK = up(div(k, slabs), 32U);
        const uint64_t pElems = twoWaveB ? (uint64_t(usedAic) * 18432ULL) : (uint64_t(usedAic) * 9216ULL);
        if (tryLaunch(QmsPanel::RowMajorSlabs, pElems * sizeof(int32_t))) {
            return ge::GRAPH_SUCCESS;
        }
        tileRows = 0U;
        singleCoreK = (k <= 65535U) ? k : 0U;
    }

    const uint32_t rowTiles = div(m, 128U), colTiles = div(n, 160U);
    const uint32_t endRows = m - (rowTiles - 1U) * 128U;
    const uint32_t endCols = n - (colTiles - 1U) * 160U;
    if (!tx1 && tx2 && rowTiles % 2U == 0U && endRows >= 66U && endCols >= 128U &&
        (rowTiles / 2U) * colTiles <= cores && k > 192U && kp <= 544U) {
        grid(rowTiles / 2U, colTiles);
        if (tryLaunch(QmsPanel::PairedRows, uint64_t(usedAic) * 41344U * sizeof(int32_t))) {
            return ge::GRAPH_SUCCESS;
        }
    }

    if (kp == k && m % 16U == 0U) {
        if (tx2 && tx1 && m % 64U == 0U && n % 128U == 0U && k <= 128U) {
            const uint32_t rg = m / 64U, waves = n / 128U;
            const uint32_t cg = std::min(cores / rg, waves / 2U);
            if (cg && div(waves, cg) <= 13U) {
                grid(rg, cg);
                if (tryLaunch(QmsPanel::Stationary, uint64_t(usedAic) * 13U * 8320U * sizeof(int32_t))) {
                    return ge::GRAPH_SUCCESS;
                }
            }
        }
        if (!tx2 && n % (tx1 ? 512U : 256U) == 0U && k <= (tx1 ? 256U : 128U)) {
            const uint32_t cg = n / (tx1 ? 512U : 256U);
            const uint32_t rg = std::min(cores / cg, tx1 ? (m / 64U) : (m / 16U));
            const uint32_t rowCapacity = tx1 ? 224U : 416U;
            if (rg && div(m / 16U, rg) * 16U <= rowCapacity) {
                grid(rg, cg);
                if (tryLaunch(QmsPanel::Stationary, uint64_t(usedAic) * (tx1 ? 115328U : 115840U) * sizeof(int32_t))) {
                    return ge::GRAPH_SUCCESS;
                }
            }
        }
    }

    const uint32_t rows = std::min(cores, m / 32U);
    if (!tx1 && !tx2 && rows && kp <= 256U && up(n, 32U) <= 2080U && n / 128U >= 3U) {
        const uint32_t maxRows = div(div(m, 16U), rows) * 16U;
        const uint32_t halfRows = maxRows / 2U;
        const uint32_t full = n / 128U;
        uint32_t spill = 2U;
        while (spill < full && uint64_t(up(n, 32U) - 128U * spill) * halfRows > 60928ULL) {
            spill += 2U;
        }
        if (maxRows <= 224U && spill <= full && spill < div(n, 128U)) {
            grid(rows, 1U);
            spillWaves = spill;
            if (tryLaunch(QmsPanel::Stream, uint64_t(rows) * 115328U * sizeof(int32_t),
                          uint64_t(rows) * 2U * (uint64_t(spill) * 14336ULL + 256ULL) * sizeof(uint16_t))) {
                return ge::GRAPH_SUCCESS;
            }
            spillWaves = 0U;
        }
    }

    const uint64_t mGen = up64(m, 64ULL);
    const uint64_t kGen = up64(k, 32ULL);
    const uint64_t nGen = up64(n, 64ULL);
    const uint64_t totalTiles = (mGen / 64ULL) * (nGen / 64ULL);
    const uint32_t genAic = static_cast<uint32_t>(std::min<uint64_t>(cores, totalTiles));
    const bool needPad = (m != mGen) || (k != kGen) || (n != nGen);
    const uint64_t padBytes = needPad ? (up64(mGen * kGen, 512ULL) + up64(nGen * kGen, 512ULL)) : 0ULL;
    const uint64_t mnGen = mGen * nGen;
    const uint64_t amaxGenOff = padBytes + up64(mnGen * sizeof(int32_t), 512ULL) + up64(mnGen * sizeof(uint16_t), 512ULL);

    tiling->aux0 = PackAux0(QmsPanel::General, tx1, tx2, needPad, genAic, 1U, 1U, 1U, 0U);
    tiling->aux1 = PackAux1(0U, 64U, 64U);
    tiling->aux2 = 0U;
    currentWorkspace[0] = static_cast<size_t>(sysWs + amaxGenOff + 512ULL);
    context->SetBlockDim(genAic);
    context->SetTilingKey(GET_TPL_TILING_KEY(9U));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantMatmulSigmoidMulQuant([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantMatmulSigmoidMulQuantCompileInfo {};

IMPL_OP_OPTILING(QuantMatmulSigmoidMulQuant).Tiling(QuantMatmulSigmoidMulQuantTilingFunc).TilingParse<QuantMatmulSigmoidMulQuantCompileInfo>(TilingParseForQuantMatmulSigmoidMulQuant);

}
