/*!
 * \file group_norm_silu_quant_tiling.cpp
 * \brief GroupNormSiluQuant v5 host tiling (64B single-cache-line ABI, adaptive small-workload core coalescing, zero-RMW stats alignment).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/group_norm_silu_quant_tiling_data.h"
#include "../op_kernel/group_norm_silu_quant_tiling_key.h"

namespace optiling {
namespace {

constexpr uint64_t kMaxGmElements = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(float);
constexpr uint64_t kMicroUbMin = 186368ULL;      // ~182 KB
constexpr uint64_t kRes32KUbMin = 194560ULL;     // ~190 KB
constexpr uint64_t kRes64KF16UbMin = 194560ULL;  // ~190 KB
constexpr uint64_t kStream8KUbMin = 163840ULL;   // 160 KB

uint64_t CeilDiv(uint64_t a, uint64_t b)
{
    return (b == 0ULL) ? 0ULL : (a / b + ((a % b) != 0ULL ? 1ULL : 0ULL));
}

uint64_t CeilAlign(uint64_t a, uint64_t align)
{
    return CeilDiv(a, align) * align;
}

uint64_t FloorAlign(uint64_t a, uint64_t align)
{
    return (a / align) * align;
}

uint64_t Gcd(uint64_t a, uint64_t b)
{
    while (b != 0ULL) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

bool IsChannelVector(const gert::StorageShape* shape, int64_t channels)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        shape->GetStorageShape().GetDim(0) == channels;
}

ge::graphStatus GroupNormSiluQuantTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* self = context->GetInputShape(0);
    const auto* scale = context->GetInputShape(3);
    const auto* attrs = context->GetAttrs();
    if (self == nullptr || scale == nullptr || attrs == nullptr || attrs->GetAttrNum() == 0 ||
        self->GetStorageShape().GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }

    const auto& shape = self->GetStorageShape();
    const size_t dimNum = shape.GetDimNum();
    const int64_t batch = shape.GetDim(0);
    const int64_t channels = shape.GetDim(1);
    const auto* groupPtr = attrs->GetInt(0);
    if (groupPtr == nullptr || *groupPtr <= 0 || batch < 0 || channels <= 0 ||
        channels % *groupPtr != 0 ||
        !IsChannelVector(context->GetInputShape(1), channels) ||
        !IsChannelVector(context->GetInputShape(2), channels)) {
        return ge::GRAPH_FAILED;
    }

    uint64_t spatial = 1ULL;
    for (size_t d = 2; d < dimNum; ++d) {
        const int64_t dimVal = shape.GetDim(d);
        if (dimVal <= 0) {
            return ge::GRAPH_FAILED;
        }
        const uint64_t uDim = static_cast<uint64_t>(dimVal);
        if (spatial > kMaxGmElements / uDim) {
            return ge::GRAPH_FAILED;
        }
        spatial *= uDim;
    }

    const uint64_t uBatch = static_cast<uint64_t>(batch);
    const uint64_t uChannels = static_cast<uint64_t>(channels);
    const uint64_t uGroup = static_cast<uint64_t>(*groupPtr);
    const uint64_t uCpg = uChannels / uGroup;
    if (uChannels > kMaxGmElements / spatial ||
        (uBatch > 0ULL && uBatch > kMaxGmElements / (uChannels * spatial))) {
        return ge::GRAPH_FAILED;
    }

    const auto& scaleShape = scale->GetStorageShape();
    const bool scalarScale = scaleShape.GetDimNum() == 0 ||
        (scaleShape.GetDimNum() == 1 && scaleShape.GetDim(0) == 1);
    if (!scalarScale && !IsChannelVector(scale, channels)) {
        return ge::GRAPH_FAILED;
    }

    const auto* selfDesc = context->GetInputDesc(0);
    const auto* gammaDesc = context->GetInputDesc(1);
    const auto* betaDesc = context->GetInputDesc(2);
    const auto* scaleDesc = context->GetInputDesc(3);
    if (selfDesc == nullptr || gammaDesc == nullptr || betaDesc == nullptr || scaleDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = selfDesc->GetDataType();
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) || gammaDesc->GetDataType() != dtype ||
        betaDesc->GetDataType() != dtype || scaleDesc->GetDataType() != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }

    const auto* epsilonAttr = attrs->GetAttrNum() > 1 ? attrs->GetFloat(1) : nullptr;
    const auto* siluAttr = attrs->GetAttrNum() > 2 ? attrs->GetBool(2) : nullptr;
    const float epsilon = (epsilonAttr == nullptr) ? 1.0e-5f : *epsilonAttr;
    if (!(epsilon >= 0.0f) || !std::isfinite(epsilon)) {
        return ge::GRAPH_FAILED;
    }
    const bool activateSilu = (siluAttr == nullptr) || *siluAttr;
    const bool isFp32 = (dtype == ge::DT_FLOAT);
    const uint64_t typeBytes = isFp32 ? 4ULL : 2ULL;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint64_t vectorCores = static_cast<uint64_t>(platform.GetCoreNumAiv());
    uint64_t ubBytes = 0ULL;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);

    auto* tiling = context->GetTilingData<GroupNormSiluQuantTilingData>();
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr || vectorCores == 0ULL || ubBytes < 8192ULL) {
        return ge::GRAPH_FAILED;
    }

    const uint16_t ubSize256 = static_cast<uint16_t>(std::min<uint64_t>(ubBytes >> 8, 65535ULL));

    // Handle zero-batch tensor cleanly
    if (uBatch == 0ULL) {
        *tiling = {};
        tiling->groupElements = uCpg * spatial;
        tiling->spatial = spatial;
        tiling->groupCount = 0ULL;
        tiling->groupsPerBatch = static_cast<uint32_t>(uGroup);
        tiling->channelsPerGroup = static_cast<uint32_t>(uCpg);
        tiling->usedCores = 1U;
        tiling->groupGran = 1U;
        tiling->tileElems = 64U;
        tiling->ubSize256 = ubSize256;
        tiling->epsilon = epsilon;
        tiling->flags = static_cast<uint16_t>((activateSilu ? GNSQ_FLAG_SILU : 0U) | (scalarScale ? 0U : GNSQ_FLAG_PER_CH_SC) |
                        (isFp32 ? GNSQ_FLAG_FP32 : 0U) | (((uGroup & (uGroup - 1ULL)) == 0ULL) ? GNSQ_FLAG_POW2_G : 0U));
        workspace[0] = 0;
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(GROUPNORMSILUQUANT_TPL_SCH_MODE_5));
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t M = uCpg * spatial;
    const uint64_t NG = uBatch * uGroup;
    const uint64_t totalElems = NG * M;
    const bool pow2M = (M & (M - 1ULL)) == 0ULL;
    const bool pow2G = (uGroup & (uGroup - 1ULL)) == 0ULL;

    uint32_t flags = 0U;
    if (activateSilu) flags |= GNSQ_FLAG_SILU;
    if (!scalarScale) flags |= GNSQ_FLAG_PER_CH_SC;
    if (pow2M) flags |= GNSQ_FLAG_POW2_M;
    if (spatial == 1ULL) flags |= GNSQ_FLAG_S_EQ_1;
    if (isFp32) flags |= GNSQ_FLAG_FP32;
    if ((spatial > 1ULL) && ((spatial & 7ULL) == 0ULL) && (spatial < 64ULL)) flags |= GNSQ_FLAG_SMALL_S;
    if ((M & 63ULL) == 0ULL) flags |= GNSQ_FLAG_ALIGNED_M;
    if (pow2G) flags |= GNSQ_FLAG_POW2_G;

    const bool sAligned8 = (spatial == 1ULL) || ((spatial & 7ULL) == 0ULL);

    // =========================================================================
    // Regime Selection (7 Pure-AIVEC Specialized Keys, intercoreSync=0, ws=0)
    // =========================================================================
    uint32_t schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_5;
    uint32_t tileElems = 64U;
    size_t wsBytes = 0;

    const uint64_t sAl = CeilAlign(spatial, 16ULL);
    if (NG <= vectorCores && M <= 4096ULL && uCpg <= 64ULL &&
        (sAligned8 || (uCpg <= 2ULL && M <= 1024ULL)) && ubBytes >= 98304ULL) {
        schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_6;
        tileElems = static_cast<uint32_t>(CeilAlign(M, 64ULL));
    } else if (!isFp32 && !sAligned8 && spatial > 1ULL && spatial < 64ULL && uCpg <= 4095ULL &&
        (uCpg * sAl) <= 4096ULL && ubBytes >= kMicroUbMin) {
        schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_4;
        flags |= GNSQ_FLAG_PAD2D;
        tileElems = static_cast<uint32_t>(sAl);
    } else if (M <= 4096ULL && uCpg <= 4096ULL && ubBytes >= kMicroUbMin) {
        schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_0;
        tileElems = static_cast<uint32_t>(CeilAlign(M, 64ULL));
    } else if (M <= 32768ULL && uCpg <= 1024ULL && ubBytes >= kRes32KUbMin) {
        schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_1;
        tileElems = 4096U;
    } else if (!isFp32 && M <= 65536ULL && uCpg <= 1024ULL && ubBytes >= kRes64KF16UbMin) {
        schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_2;
        tileElems = 4096U;
    } else if ((!isFp32 && ubBytes >= kStream8KUbMin) || (isFp32 && ubBytes >= 184320ULL)) {
        schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_3;
        tileElems = 8192U;
    } else {
        schMode = GROUPNORMSILUQUANT_TPL_SCH_MODE_5;
        const uint64_t fixedUb = 7168ULL;
        const uint64_t perElem = 2ULL * typeBytes + 2ULL * sizeof(float) + 2ULL;
        const uint64_t maxTile = (ubBytes > fixedUb) ? FloorAlign((ubBytes - fixedUb) / perElem, 64ULL) : 64ULL;
        tileElems = static_cast<uint32_t>(std::max<uint64_t>(64ULL, std::min<uint64_t>(4096ULL, maxTile)));
    }

    // =========================================================================
    // Full-Core Wave-Balanced Partitioning & Zero-RMW Aligned Granularity
    //   + Small-Launch Floor (8 cores on >=8-core platforms for fast AIV RTS dispatch)
    // =========================================================================
    const uint64_t desiredCores = std::max<uint64_t>(1ULL, std::min<uint64_t>(vectorCores, NG));

    // Strict zero-imbalance groupGran alignment (never inflate maxGroups/core or drop active cores)
    const uint64_t baseMaxGroups = CeilDiv(NG, desiredCores);
    auto granSafe = [&](uint64_t g) -> bool {
        if (g <= 1ULL || g > 64ULL || NG < g * desiredCores) {
            return false;
        }
        const uint64_t units = CeilDiv(NG, g);
        const uint64_t maxU = CeilDiv(units, desiredCores);
        return (maxU * g <= baseMaxGroups);
    };
    const uint64_t granStats32 = 32ULL / typeBytes; // 16 (fp16) or 8 (fp32)
    const uint64_t granOut32 = 32ULL / Gcd(M, 32ULL);
    const uint64_t granOut512 = 512ULL / Gcd(M, 512ULL);
    const uint64_t gran32Both = (granStats32 * granOut32) / Gcd(granStats32, granOut32);
    const uint64_t gran512Both = (gran32Both * granOut512) / Gcd(gran32Both, granOut512);

    uint64_t groupGran = 1ULL;
    if (granSafe(gran512Both)) {
        groupGran = gran512Both;
    } else if (granSafe(gran32Both)) {
        groupGran = gran32Both;
    } else if (granSafe(granStats32)) {
        groupGran = granStats32;
    } else if (granSafe(granOut32)) {
        groupGran = granOut32;
    } else {
        groupGran = 1ULL;
    }

    const uint64_t totalUnits = CeilDiv(NG, groupGran);
    uint64_t workerCores = std::max<uint64_t>(1ULL, std::min<uint64_t>(desiredCores, totalUnits));
    const uint64_t maxU = CeilDiv(totalUnits, workerCores);
    workerCores = std::max<uint64_t>(1ULL, CeilDiv(totalUnits, maxU));
    const uint64_t baseUnits = totalUnits / workerCores;
    const uint64_t remUnits = totalUnits % workerCores;
    const uint64_t launchCores = (workerCores < 8ULL && vectorCores >= 8ULL) ? 8ULL : workerCores;

    tiling->groupElements = M;
    tiling->spatial = spatial;
    tiling->groupCount = NG;
    tiling->baseUnits = baseUnits;
    tiling->remUnits = static_cast<uint16_t>(remUnits);
    tiling->groupsPerBatch = static_cast<uint32_t>(uGroup);
    tiling->channelsPerGroup = static_cast<uint32_t>(uCpg);
    tiling->usedCores = static_cast<uint16_t>(workerCores);
    tiling->groupGran = static_cast<uint16_t>(groupGran);
    tiling->tileElems = static_cast<uint16_t>(tileElems);
    tiling->ubSize256 = ubSize256;
    tiling->epsilon = epsilon;
    tiling->flags = static_cast<uint16_t>(flags);

    workspace[0] = wsBytes;
    context->SetBlockDim(static_cast<uint32_t>(launchCores));
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParseForGroupNormSiluQuant([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GroupNormSiluQuantCompileInfo {};
} // namespace

IMPL_OP_OPTILING(GroupNormSiluQuant)
    .Tiling(GroupNormSiluQuantTilingFunc)
    .TilingParse<GroupNormSiluQuantCompileInfo>(TilingParseForGroupNormSiluQuant);
} // namespace optiling
