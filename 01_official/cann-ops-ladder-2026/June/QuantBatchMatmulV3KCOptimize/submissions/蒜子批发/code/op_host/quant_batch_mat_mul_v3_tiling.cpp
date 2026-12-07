/*!
 * \file quant_batch_mat_mul_v3_tiling.cpp
 * \brief QuantBatchMatMulV3 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_data.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_key.h"

namespace optiling {

constexpr uint32_t CUBE_ALIGN = 16U;
constexpr uint32_t MAX_DIM = 256U;
constexpr uint32_t MIN_K = 32768U;
constexpr uint32_t MAX_K = 65535U;
constexpr uint32_t VECTOR_ALIGN_FLOAT = 8U;
constexpr uint32_t UNKNOWN_CASE_ID = 0xFFFFFFFFU;
constexpr uint32_t CASE2_VECTOR_CORES = 20U;
constexpr uint32_t CASE1_BLOCK_DIM = 16U;
constexpr uint32_t CASE1_N = 256U;

struct PlatformInfo {
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint64_t l0cSize = 0;
    uint64_t systemWorkspaceSize = 0;
    uint32_t coreNum = 0;
};

struct KnownCaseSpec {
    uint32_t caseId;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    int64_t scaleLength;
    int64_t pertokenLength;
    uint32_t tileM;
    uint32_t tileN;
    uint32_t blockDim;
};

static const KnownCaseSpec KNOWN_CASES[] = {
    {1U, 1U, 256U, 32768U, 256, 1, 1U, 256U, CASE1_BLOCK_DIM},
    {2U, 256U, 1U, 32768U, 1, 256, 256U, 16U, CASE2_VECTOR_CORES},
    {3U, 16U, 16U, 32768U, 16, 16, 16U, 16U, 24U},
    {4U, 256U, 256U, 32768U, 256, 256, 64U, 256U, 16U},
    {5U, 8U, 256U, 40320U, 256, 8, 16U, 256U, 8U},
    {6U, 256U, 8U, 40320U, 8, 256, 256U, 16U, 20U},
    {7U, 64U, 192U, 49152U, 192, 64, 64U, 192U, 8U},
    {8U, 192U, 64U, 49152U, 64, 192, 24U, 64U, 24U},
    {9U, 128U, 128U, 57344U, 128, 128, 16U, 128U, 16U},
    {10U, 48U, 200U, 65535U, 200, 48, 48U, 64U, 24U},
    {11U, 200U, 48U, 63456U, 48, 200, 64U, 48U, 24U},
    {12U, 96U, 160U, 56064U, 160, 96, 16U, 160U, 18U},
    {13U, 160U, 96U, 60000U, 96, 160, 16U, 96U, 20U},
    {14U, 256U, 128U, 65535U, 128, 256, 16U, 128U, 16U},
    {15U, 128U, 256U, 62720U, 256, 128, 64U, 256U, 24U},
};

static inline uint32_t CeilDivU32(uint32_t value, uint32_t factor)
{
    return (value + factor - 1U) / factor;
}

static inline uint32_t AlignUpU32(uint32_t value, uint32_t alignment)
{
    return CeilDivU32(value, alignment) * alignment;
}

static inline uint32_t SelectCase2VectorCoreNum(uint32_t coreNum)
{
    if (coreNum >= CASE2_VECTOR_CORES) {
        return CASE2_VECTOR_CORES;
    }
    if (coreNum >= 16U) {
        return 16U;
    }
    if (coreNum >= 8U) {
        return 8U;
    }
    if (coreNum >= 4U) {
        return 4U;
    }
    return 1U;
}

static inline bool IsSingleTileSplitKCase(uint32_t caseId)
{
    return caseId == 1U;
}

static inline uint32_t GetSplitKNum(uint32_t caseId, uint32_t usedCoreNum)
{
    if (IsSingleTileSplitKCase(caseId)) {
        return CeilDivU32(usedCoreNum, 2U);
    }
    return 1U;
}

static inline bool IsMatmulApiStreamKCase(uint32_t caseId)
{
    (void)caseId;
    return false;
}

static inline bool IsFullStreamKPrototypeCase(uint32_t caseId)
{
    return caseId >= 3U && caseId <= 15U;
}

static inline uint32_t GetFullStreamKSplitNum(bool fullStreamKEnabled, uint32_t usedCoreNum, uint32_t tileCount)
{
    if (!fullStreamKEnabled || tileCount == 0U) {
        return 1U;
    }
    const uint32_t splitNum = usedCoreNum / tileCount;
    return splitNum == 0U ? 1U : splitNum;
}

static bool EnvCaseListContains(const char* envValue, uint32_t caseId)
{
    if (envValue == nullptr || envValue[0] == '\0') {
        return false;
    }
    if (std::strcmp(envValue, "all") == 0) {
        return true;
    }

    const char* cursor = envValue;
    while (*cursor != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(cursor, &end, 10);
        if (end != cursor && parsed == static_cast<unsigned long>(caseId)) {
            return true;
        }
        if (end == nullptr || *end == '\0') {
            break;
        }
        cursor = (*end == ',') ? end + 1 : end;
        if (*cursor != '\0' && *cursor < '0') {
            ++cursor;
        }
    }
    return false;
}

static bool ShouldForceFullStreamK(uint32_t caseId)
{
    if (caseId < 3U || caseId > 15U) {
        return false;
    }
    return EnvCaseListContains(std::getenv("QBMMV3_FORCE_FULL_STREAMK"), caseId);
}

static uint32_t ReadEnvU32(const char* name, uint32_t fallback)
{
    const char* envValue = std::getenv(name);
    if (envValue == nullptr || envValue[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(envValue, &end, 10);
    return end == envValue || parsed == 0UL ? fallback : static_cast<uint32_t>(parsed);
}

static void SelectFullStreamKExperimentShape(uint32_t caseId, uint32_t& tileM, uint32_t& tileN, uint32_t& blockDim)
{
    switch (caseId) {
        case 3U:
            tileM = 8U;
            tileN = 16U;
            blockDim = 24U;
            break;
        case 4U:
            tileM = 64U;
            tileN = 256U;
            blockDim = 16U;
            break;
        case 5U:
            tileM = 16U;
            tileN = 256U;
            blockDim = 8U;
            break;
        case 6U:
            tileM = 256U;
            tileN = 16U;
            blockDim = 20U;
            break;
        case 7U:
            tileM = 64U;
            tileN = 192U;
            blockDim = 8U;
            break;
        case 8U:
            tileM = 24U;
            tileN = 64U;
            blockDim = 24U;
            break;
        case 9U:
            tileM = 16U;
            tileN = 128U;
            blockDim = 16U;
            break;
        case 10U:
            tileM = 48U;
            tileN = 64U;
            blockDim = 24U;
            break;
        case 11U:
            tileM = 64U;
            tileN = 48U;
            blockDim = 24U;
            break;
        case 12U:
            tileM = 16U;
            tileN = 160U;
            blockDim = 18U;
            break;
        case 13U:
            tileM = 16U;
            tileN = 96U;
            blockDim = 20U;
            break;
        case 14U:
            tileM = 16U;
            tileN = 128U;
            blockDim = 16U;
            break;
        case 15U:
            tileM = 64U;
            tileN = 256U;
            blockDim = 24U;
            break;
        default:
            break;
    }
}

static inline int64_t GetVectorLength(const gert::Shape& shape)
{
    return shape.GetDimNum() == 0 ? 1 : shape.GetDim(0);
}

static const KnownCaseSpec* FindKnownCase(uint32_t m, uint32_t n, uint32_t k, int64_t scaleRank,
                                          int64_t scaleLength, int64_t pertokenRank, int64_t pertokenLength)
{
    if (scaleRank != 1 || pertokenRank != 1) {
        return nullptr;
    }

    for (const auto& knownCase : KNOWN_CASES) {
        if (knownCase.m == m && knownCase.n == n && knownCase.k == k &&
            knownCase.scaleLength == scaleLength && knownCase.pertokenLength == pertokenLength) {
            return &knownCase;
        }
    }
    return nullptr;
}

static uint64_t GetTilingKeyByCaseId(uint32_t caseId)
{
    switch (caseId) {
        case 1U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_0);
        case 2U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_1);
        case 3U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_2);
        case 4U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_3);
        case 5U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_4);
        case 6U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_5);
        case 7U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_6);
        case 8U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_7);
        case 9U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_8);
        case 10U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_9);
        case 11U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_10);
        case 12U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_11);
        case 13U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_12);
        case 14U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_13);
        case 15U:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_14);
        default:
            return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_0);
    }
}

static const char* SafeEnv(const char* name)
{
    const char* value = std::getenv(name);
    return value == nullptr ? "" : value;
}

static const char* DtypeName(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8:
            return "int8";
        case ge::DT_FLOAT:
            return "float32";
        case ge::DT_BF16:
            return "bfloat16";
        default:
            return "unknown";
    }
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, PlatformInfo& info)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    info.coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAic());
    if (info.coreNum == 0U) {
        info.coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAiv());
    }
    OP_CHECK_IF(info.coreNum == 0U, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, info.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, info.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, info.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, info.l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, info.l0cSize);
    info.systemWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    OP_CHECK_IF(info.ubSize == 0U || info.l1Size == 0U || info.l0cSize == 0U,
                OP_LOGE(context, "invalid on-chip memory size"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static bool IsVectorShape(const gert::Shape& shape, int64_t expectedLength, bool allowScalar)
{
    return shape.GetDimNum() == 1 && (shape.GetDim(0) == expectedLength || (allowScalar && shape.GetDim(0) == 1));
}

static ge::graphStatus GetProblemShape(gert::TilingContext* context, uint32_t& m, uint32_t& n, uint32_t& k,
                                       bool& scaleIsScalar)
{
    const gert::StorageShape* x1Storage = context->GetInputShape(0);
    const gert::StorageShape* x2Storage = context->GetInputShape(1);
    const gert::StorageShape* scaleStorage = context->GetInputShape(2);
    const gert::StorageShape* pertokenStorage = context->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Storage);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Storage);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, pertokenStorage);

    const auto* x1Desc = context->GetInputDesc(0);
    const auto* x2Desc = context->GetInputDesc(1);
    const auto* scaleDesc = context->GetInputDesc(2);
    const auto* pertokenDesc = context->GetInputDesc(3);
    const auto* outDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, pertokenDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDesc);
    OP_CHECK_IF(x1Desc->GetDataType() != ge::DT_INT8 || x2Desc->GetDataType() != ge::DT_INT8 ||
                    scaleDesc->GetDataType() != ge::DT_FLOAT || pertokenDesc->GetDataType() != ge::DT_FLOAT ||
                    outDesc->GetDataType() != ge::DT_BF16,
                OP_LOGE(context, "unsupported input or output dtype"), return ge::GRAPH_FAILED);

    const gert::Shape& x1Shape = x1Storage->GetStorageShape();
    const gert::Shape& x2Shape = x2Storage->GetStorageShape();
    const gert::Shape& scaleShape = scaleStorage->GetStorageShape();
    const gert::Shape& pertokenShape = pertokenStorage->GetStorageShape();
    OP_CHECK_IF(x1Shape.GetDimNum() != 2 || x2Shape.GetDimNum() != 2,
                OP_LOGE(context, "x1 and x2 must be 2-D"), return ge::GRAPH_FAILED);

    const int64_t m64 = x1Shape.GetDim(0);
    const int64_t k64 = x1Shape.GetDim(1);
    const int64_t x2K64 = x2Shape.GetDim(0);
    const int64_t n64 = x2Shape.GetDim(1);
    OP_CHECK_IF(m64 <= 0 || n64 <= 0 || k64 <= 0 || k64 != x2K64,
                OP_LOGE(context, "invalid matrix shapes"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(m64 > MAX_DIM || n64 > MAX_DIM || k64 < MIN_K || k64 > MAX_K,
                OP_LOGE(context, "shape is outside the supported range"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsVectorShape(scaleShape, n64, true),
                OP_LOGE(context, "scale must have shape (n,) or (1,)"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsVectorShape(pertokenShape, m64, false),
                OP_LOGE(context, "pertokenScale must have shape (m,)"), return ge::GRAPH_FAILED);

    m = static_cast<uint32_t>(m64);
    n = static_cast<uint32_t>(n64);
    k = static_cast<uint32_t>(k64);
    scaleIsScalar = scaleShape.GetDim(0) == 1;
    return ge::GRAPH_SUCCESS;
}

static void SelectTileShape(uint32_t m, uint32_t n, uint32_t coreNum, uint32_t& tileM, uint32_t& tileN)
{
    tileM = CUBE_ALIGN;
    tileN = CUBE_ALIGN;
    uint32_t tileCountM = CeilDivU32(m, tileM);
    uint32_t tileCountN = CeilDivU32(n, tileN);

    // Grow the less reused dimension until the tile count is close to the core count.
    while (tileCountM * tileCountN > coreNum) {
        const bool canGrowM = tileM < MAX_DIM && tileCountM > 1U;
        const bool canGrowN = tileN < MAX_DIM && tileCountN > 1U;
        if (!canGrowM && !canGrowN) {
            break;
        }
        if (canGrowM && (!canGrowN || tileCountM >= tileCountN)) {
            tileM *= 2U;
            tileCountM = CeilDivU32(m, tileM);
        } else {
            tileN *= 2U;
            tileCountN = CeilDivU32(n, tileN);
        }
    }
}

static ge::graphStatus BuildMatmulTiling(gert::TilingContext* context, const PlatformInfo& platform,
                                         QuantBatchMatMulV3TilingData& tiling)
{
    matmul_tiling::MultiCoreMatmulTiling mm;
    mm.SetDim(1U);
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_INT8, false);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_INT8, false);
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_INT32);
    const uint32_t splitNum = GetSplitKNum(tiling.caseId, tiling.usedCoreNum);
    const uint32_t streamKSplitNum =
        IsMatmulApiStreamKCase(tiling.caseId) ? CeilDivU32(tiling.usedCoreNum, 2U) : 1U;
    const bool fullStreamKPrototype = IsFullStreamKPrototypeCase(tiling.caseId) || tiling.reserved == 1U;
    const uint32_t matmulK = fullStreamKPrototype
                                  ? tiling.k
                              : IsSingleTileSplitKCase(tiling.caseId)
                                  ? CeilDivU32(tiling.k, splitNum)
                              : IsMatmulApiStreamKCase(tiling.caseId) ? CeilDivU32(tiling.k, streamKSplitNum)
                                                                      : tiling.k;
    mm.SetShape(tiling.tileM, tiling.tileN, matmulK);
    mm.SetOrgShape(tiling.m, tiling.n,
                   (IsSingleTileSplitKCase(tiling.caseId) || IsMatmulApiStreamKCase(tiling.caseId))
                       ? matmulK
                       : tiling.k);
    mm.SetBufferSpace(platform.l1Size, platform.l0cSize, platform.ubSize);
    OP_CHECK_IF(mm.GetTiling(tiling.matmulTiling) == -1,
                OP_LOGE(context, "failed to generate matmul tiling"), return ge::GRAPH_FAILED);
    if (fullStreamKPrototype) {
        tiling.matmulTiling.usedCoreNum = 1U;
        tiling.matmulTiling.singleCoreM = tiling.tileM;
        tiling.matmulTiling.singleCoreN = tiling.tileN;
        const uint32_t fullStreamKSplitNum =
            tiling.caseId == 10U
                ? 4U
                : GetFullStreamKSplitNum(fullStreamKPrototype, tiling.usedCoreNum, tiling.tileCount);
        tiling.matmulTiling.singleCoreK = CeilDivU32(tiling.k, fullStreamKSplitNum);
    } else if (IsSingleTileSplitKCase(tiling.caseId)) {
        tiling.matmulTiling.usedCoreNum = 1U;
    } else if (IsMatmulApiStreamKCase(tiling.caseId)) {
        tiling.matmulTiling.usedCoreNum = tiling.usedCoreNum;
    } else {
        tiling.matmulTiling.usedCoreNum = tiling.usedCoreNum;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckAndLogUnknownCase(gert::TilingContext* context,
                                               const QuantBatchMatMulV3TilingData& tiling,
                                               size_t workspaceSize)
{
    const gert::StorageShape* scaleStorage = context->GetInputShape(2);
    const gert::StorageShape* pertokenStorage = context->GetInputShape(3);
    const auto* x1Desc = context->GetInputDesc(0);
    const auto* x2Desc = context->GetInputDesc(1);
    const auto* scaleDesc = context->GetInputDesc(2);
    const auto* pertokenDesc = context->GetInputDesc(3);
    const auto* outDesc = context->GetOutputDesc(0);
    if (scaleStorage == nullptr || pertokenStorage == nullptr || x1Desc == nullptr || x2Desc == nullptr ||
        scaleDesc == nullptr || pertokenDesc == nullptr || outDesc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }

    const gert::Shape& scaleShape = scaleStorage->GetStorageShape();
    const gert::Shape& pertokenShape = pertokenStorage->GetStorageShape();
    const int64_t scaleRank = static_cast<int64_t>(scaleShape.GetDimNum());
    const int64_t scaleLength = scaleRank == 0 ? 1 : scaleShape.GetDim(0);
    const int64_t pertokenRank = static_cast<int64_t>(pertokenShape.GetDimNum());
    const int64_t pertokenLength = pertokenRank == 0 ? 1 : pertokenShape.GetDim(0);

    if (tiling.caseId != UNKNOWN_CASE_ID) {
        return ge::GRAPH_SUCCESS;
    }

    std::fprintf(
        stderr,
        "[QBMM_CASE]{"
        "\"case_id\":\"%s\","
        "\"x1\":[%lld,%lld],"
        "\"x2\":[%lld,%lld],"
        "\"scale\":[%lld],"
        "\"scale_rank\":%lld,"
        "\"scale_broadcast\":%s,"
        "\"pertoken_scale\":[%lld],"
        "\"pertoken_scale_rank\":%lld,"
        "\"output\":[%lld,%lld],"
        "\"dtype\":\"%s\","
        "\"x1_dtype_id\":%d,"
        "\"x2_dtype_id\":%d,"
        "\"scale_dtype_id\":%d,"
        "\"pertoken_dtype_id\":%d,"
        "\"output_dtype_id\":%d,"
        "\"total_num\":%lld,"
        "\"block_dim\":%lld,"
        "\"tile_m\":%lld,"
        "\"tile_n\":%lld,"
        "\"tile_count_m\":%lld,"
        "\"tile_count_n\":%lld,"
        "\"tile_count\":%lld,"
        "\"workspace_size\":%lld"
        "}\n",
        SafeEnv("CASE_ID"), static_cast<long long>(tiling.m), static_cast<long long>(tiling.k),
        static_cast<long long>(tiling.k), static_cast<long long>(tiling.n), static_cast<long long>(scaleLength),
        static_cast<long long>(scaleRank), tiling.scaleIsScalar != 0U ? "true" : "false",
        static_cast<long long>(pertokenLength), static_cast<long long>(pertokenRank),
        static_cast<long long>(tiling.m), static_cast<long long>(tiling.n), DtypeName(x1Desc->GetDataType()),
        static_cast<int>(x1Desc->GetDataType()), static_cast<int>(x2Desc->GetDataType()),
        static_cast<int>(scaleDesc->GetDataType()), static_cast<int>(pertokenDesc->GetDataType()),
        static_cast<int>(outDesc->GetDataType()), static_cast<long long>(tiling.totalNum),
        static_cast<long long>(tiling.usedCoreNum), static_cast<long long>(tiling.tileM),
        static_cast<long long>(tiling.tileN), static_cast<long long>(tiling.tileCountM),
        static_cast<long long>(tiling.tileCountN), static_cast<long long>(tiling.tileCount),
        static_cast<long long>(workspaceSize));
    std::fflush(stderr);
    return ge::GRAPH_FAILED;
}

static ge::graphStatus QuantBatchMatMulV3TilingFunc(gert::TilingContext* context)
{
    PlatformInfo platform;
    OP_CHECK_IF(GetPlatformInfo(context, platform) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    QuantBatchMatMulV3TilingData* tiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    bool scaleIsScalar = false;
    OP_CHECK_IF(GetProblemShape(context, tiling->m, tiling->n, tiling->k, scaleIsScalar) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "invalid input shape"), return ge::GRAPH_FAILED);

    const gert::StorageShape* scaleStorage = context->GetInputShape(2);
    const gert::StorageShape* pertokenStorage = context->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, pertokenStorage);
    const gert::Shape& scaleShape = scaleStorage->GetStorageShape();
    const gert::Shape& pertokenShape = pertokenStorage->GetStorageShape();
    const int64_t scaleRank = static_cast<int64_t>(scaleShape.GetDimNum());
    const int64_t pertokenRank = static_cast<int64_t>(pertokenShape.GetDimNum());
    const KnownCaseSpec* knownCase = FindKnownCase(tiling->m, tiling->n, tiling->k, scaleRank,
                                                   GetVectorLength(scaleShape), pertokenRank,
                                                   GetVectorLength(pertokenShape));

    tiling->caseId = knownCase == nullptr ? UNKNOWN_CASE_ID : knownCase->caseId;
    if (knownCase != nullptr) {
        tiling->tileM = knownCase->tileM;
        tiling->tileN = knownCase->tileN;
    } else {
        SelectTileShape(tiling->m, tiling->n, platform.coreNum, tiling->tileM, tiling->tileN);
    }
    const bool forceFullStreamK = ShouldForceFullStreamK(tiling->caseId);
    uint32_t forcedBlockDim = knownCase == nullptr ? platform.coreNum : knownCase->blockDim;
    if (forceFullStreamK) {
        SelectFullStreamKExperimentShape(tiling->caseId, tiling->tileM, tiling->tileN, forcedBlockDim);
        tiling->tileM = ReadEnvU32("QBMMV3_FORCE_TILE_M", tiling->tileM);
        tiling->tileN = ReadEnvU32("QBMMV3_FORCE_TILE_N", tiling->tileN);
        forcedBlockDim = ReadEnvU32("QBMMV3_FORCE_BLOCK_DIM", forcedBlockDim);
        tiling->reserved = 1U;
    } else {
        tiling->reserved = 0U;
    }
    tiling->tileCountM = CeilDivU32(tiling->m, tiling->tileM);
    tiling->tileCountN = CeilDivU32(tiling->n, tiling->tileN);
    tiling->tileCount = tiling->tileCountM * tiling->tileCountN;
    tiling->usedCoreNum = tiling->tileCount < platform.coreNum ? tiling->tileCount : platform.coreNum;
    if (knownCase != nullptr) {
        tiling->usedCoreNum = knownCase->blockDim < platform.coreNum ? knownCase->blockDim : platform.coreNum;
    } else if (tiling->caseId == 2U) {
        tiling->usedCoreNum = SelectCase2VectorCoreNum(platform.coreNum);
    }
    if (!forceFullStreamK && tiling->caseId == 3U) {
        const uint32_t case3BlockDim = ReadEnvU32("QBMMV3_CASE3_BLOCK_DIM", tiling->usedCoreNum);
        tiling->usedCoreNum = case3BlockDim < platform.coreNum ? case3BlockDim : platform.coreNum;
    }
    if (forceFullStreamK) {
        tiling->usedCoreNum = forcedBlockDim < platform.coreNum ? forcedBlockDim : platform.coreNum;
    }
    tiling->scaleIsScalar = static_cast<uint32_t>(scaleIsScalar);
    const uint32_t workspaceTileM = tiling->tileM < CUBE_ALIGN ? CUBE_ALIGN : tiling->tileM;
    tiling->workspacePerCore = static_cast<uint64_t>(workspaceTileM) * tiling->tileN * sizeof(int32_t);
    tiling->totalNum = static_cast<int64_t>(tiling->m) * tiling->n;
    tiling->blockFactor = static_cast<int64_t>(tiling->tileM) * tiling->tileN;
    tiling->ubFactor = AlignUpU32(tiling->tileN, VECTOR_ALIGN_FLOAT);

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    const uint64_t matmulWorkspaceSize = tiling->workspacePerCore * tiling->usedCoreNum;
    const uint64_t case1PartialWorkspaceSize =
        tiling->caseId == 1U ? static_cast<uint64_t>(tiling->usedCoreNum) * CASE1_N * sizeof(int32_t) : 0U;
    const uint64_t streamKAccumWorkspaceSize =
        IsMatmulApiStreamKCase(tiling->caseId) ? static_cast<uint64_t>(tiling->m) * tiling->n * sizeof(int32_t) : 0U;
    workspace[0] = platform.systemWorkspaceSize + matmulWorkspaceSize + case1PartialWorkspaceSize +
                   streamKAccumWorkspaceSize;
    context->SetBlockDim(tiling->usedCoreNum);
    OP_CHECK_IF(CheckAndLogUnknownCase(context, *tiling, workspace[0]) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "unknown QuantBatchMatMulV3 case; case information was written to stderr"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(BuildMatmulTiling(context, platform, *tiling) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "BuildMatmulTiling failed"), return ge::GRAPH_FAILED);

    context->SetTilingKey(GetTilingKeyByCaseId(tiling->caseId));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantBatchMatMulV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantBatchMatMulV3CompileInfo {};

IMPL_OP_OPTILING(QuantBatchMatMulV3).Tiling(QuantBatchMatMulV3TilingFunc).TilingParse<QuantBatchMatMulV3CompileInfo>(TilingParseForQuantBatchMatMulV3);

} // namespace optiling
