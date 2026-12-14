/*!
 * \file quant_batch_mat_mul_v3_tiling.cpp
 * \brief QuantBatchMatMulV3 tiling implementation.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/tiling_api.h"
#if __has_include("quant_batch_mat_mul_v3_tiling_data.h")
#include "quant_batch_mat_mul_v3_tiling_data.h"
#include "quant_batch_mat_mul_v3_tiling_key.h"
#else
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_data.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_key.h"
#endif

#include <algorithm>
#include <climits>
#include <cstdint>

namespace optiling {

using Ops::Base::CeilDiv;

constexpr int64_t COL_TILE = 8;
constexpr uint64_t A_COMPACT_K_STEP = 1024;
constexpr int64_t LARGE_K_CHUNK_LIMIT = 64512;
constexpr int64_t MAX_SKEWED_K_SPLITS = 10;
constexpr int64_t SKEWED_ASPECT_RATIO = 3;
constexpr int64_t MAX_SKEWED_OUTPUT_TILE = 256;
constexpr int64_t COMPACT_M_TILING_SIZE = 1024;
constexpr int64_t AXIS_API_LIMIT = 65535;
constexpr int64_t DATA_COPY_BLOCK_BYTES = 32;
constexpr int64_t DATA_COPY_MAX_GAP_BLOCKS = 65535;
constexpr int64_t COMPACT_AXIS_SHORT_LIMIT = 1024;
constexpr int64_t COMPACT_AXIS_K_LIMIT = 1024;
constexpr int64_t SINGLE_WAVE_OUTPUT_BYTES_PER_CORE_LIMIT = 512 * 1024;
constexpr uint64_t L1_CAPACITY_BYTES = 512UL * 1024UL - 256UL;
constexpr uint64_t L1_RESIDENT_RESERVE_BYTES = 32UL * 1024UL;
constexpr uint64_t L1_LONG_M_BUFFER_COUNT = 2UL;
constexpr uint64_t L0C_CAPACITY_BYTES = 128UL * 1024UL;
constexpr int64_t L1_RESIDENT_LONG_TILE_LIMIT = 2048;
constexpr int32_t LARGE_N_ROW_MAJOR_M_TILE = 16;
constexpr int32_t LARGE_N_REUSE_M_TILE = 128;
constexpr int32_t LARGE_N_DIRECT_N_TILE = 256;
constexpr int32_t LARGE_N_REUSE_SINGLE_N_TILE = 512;
constexpr int32_t LARGE_M_SMALL_N_M_TILE = 576;
constexpr int32_t LARGE_M_SMALL_N_TRANS_B_M_TILE = 256;
constexpr int32_t LARGE_M_WIDE_N_M_TILE = 256;
constexpr int32_t LARGE_M_SMALL_N_SINGLE_M_TILE = 1024;
constexpr int32_t LARGE_M_WIDE_N_SINGLE_M_TILE = 512;
constexpr int64_t ROW_MAJOR_WIDE_M_LIMIT = 64;
constexpr int64_t ROW_MAJOR_WIDE_M_START = 32;
constexpr int64_t ROW_MAJOR_WIDE_N_START = 128;
constexpr int64_t ROW_MAJOR_TALL_M_START = 160;
constexpr int64_t ROW_MAJOR_TALL_N_START = 32;
constexpr int64_t ROW_MAJOR_TALL_N_LIMIT = 64;
constexpr int32_t ROW_MAJOR_WIDE_N_TILE = 64;
constexpr int32_t TRANS_B_LARGE_K_N_TILE = 16;
constexpr int64_t CUBE_MIN_AXIS = 16;
constexpr int64_t SPLIT_K_L0C_CAPACITY_BYTES = 128 * 1024;
constexpr int64_t SPLIT_K_MTE2_K_TARGET = 4096;
constexpr uint64_t PACKED_WORKSPACE_ALIGN = 512;
constexpr uint64_t PACKED_A_K_STRIDE_ALIGN = 512;
constexpr uint64_t PACKED_B_PER_PANEL_LIMIT = 1024UL * 1024UL;
constexpr uint64_t PACKED_B_WORKSPACE_LIMIT = 32UL * 1024UL * 1024UL;
constexpr uint64_t PACKED_LONG_AXIS_INPUT_LIMIT = 128UL * 1024UL * 1024UL;
constexpr int32_t SINGLE_COLUMN_VECTOR_BASE_M_CAP = 256;
constexpr int64_t PACK_DMA_SLOT_BYTES = 64 * 1024;
constexpr int64_t PACK_DMA_ROWS_PER_TILE = 16;
constexpr int64_t COMPACT_OUTPUT_PANEL_M = 1024;
constexpr int64_t COMPACT_OUTPUT_PANEL_N = 2048;
constexpr int64_t ALIGNED_PACK_A_OUTPUT_PANEL_M = 512;
constexpr int64_t ALIGNED_PACK_B_OUTPUT_PANEL_N = 1024;
constexpr int64_t PACKED_B_PANEL_RING_SLOTS = 2;
constexpr int64_t PACKED_A_PIPELINE_SLOTS = 2;
constexpr uint64_t C_PANEL_PREFETCH_PRIMARY_BYTES = 128UL * 1024UL;
constexpr int64_t C_PANEL_PREFETCH_AIV_COUNT = 2;
constexpr int64_t MIN_PACKED_AXIS_CORE_UTIL_NUM = 4;
constexpr int64_t MIN_PACKED_AXIS_CORE_UTIL_DEN = 5;
constexpr int64_t REDUCED_SPLIT_K_CORE_UTIL_NUM = 4;
constexpr int64_t REDUCED_SPLIT_K_CORE_UTIL_DEN = 5;
constexpr int64_t NARROW_PAD_INPUT_MIN_BYTES = 32;
constexpr int64_t NARROW_PAD_INPUT_ROW_BYTES = 64;
constexpr int64_t FIRST_PARTIAL_K_TILE_LIMIT = 9 * 512;
constexpr int64_t PHYSICAL_AIC_CORE_NUM = 20;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context,
    fe::PlatFormInfos*& platformInfoPtr,
    int64_t& coreNum,
    int64_t& aivCoreNum)
{
    platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t aicNum = ascendcPlatform.GetCoreNumAic();
    const int64_t aivNum = ascendcPlatform.GetCoreNumAiv();
    coreNum = aicNum > 0 ? aicNum : aivNum;
    aivCoreNum = aivNum;
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, size_t workspaceSize)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = workspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetMatrixShape(
    gert::TilingContext* context,
    const gert::StorageShape* storageShape,
    int64_t& dim0,
    int64_t& dim1,
    const char* name)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
    const gert::Shape& shape = storageShape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 2, OP_LOGE(context, "%s must be 2D", name), return ge::GRAPH_FAILED);
    dim0 = shape.GetDim(0);
    dim1 = shape.GetDim(1);
    OP_CHECK_IF(dim0 <= 0 || dim1 <= 0, OP_LOGE(context, "%s dims must be positive", name), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetVectorLength(
    gert::TilingContext* context,
    const gert::StorageShape* storageShape,
    int64_t& length,
    const char* name)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
    const gert::Shape& shape = storageShape->GetStorageShape();
    if (shape.GetDimNum() == 0) {
        length = 1;
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(shape.GetDimNum() != 1, OP_LOGE(context, "%s must be 1D", name), return ge::GRAPH_FAILED);
    length = shape.GetDim(0);
    OP_CHECK_IF(length <= 0, OP_LOGE(context, "%s length must be positive", name), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetMatmulTiling(
    gert::TilingContext* context,
    const platform_ascendc::PlatformAscendC& ascendcPlatform,
    int64_t m,
    int64_t n,
    int64_t k,
    bool transposeX1,
    bool transposeX2,
    AscendC::tiling::TCubeTiling& matmulTiling,
    bool useFixpipeColumnScale = false)
{
    OP_CHECK_IF(
        m > static_cast<int64_t>(INT32_MAX) || n > static_cast<int64_t>(INT32_MAX) ||
            k > static_cast<int64_t>(INT32_MAX),
        OP_LOGE(context, "m/n/k exceed int32 range for matmul tiling"),
        return ge::GRAPH_FAILED);

    matmul_tiling::MatmulApiTiling mmTiling(ascendcPlatform);
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_INT8, transposeX1);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_INT8, transposeX2);
    mmTiling.SetCType(
        useFixpipeColumnScale ? matmul_tiling::TPosition::VECIN : matmul_tiling::TPosition::GM,
        matmul_tiling::CubeFormat::ND,
        useFixpipeColumnScale ? matmul_tiling::DataType::DT_FLOAT16 : matmul_tiling::DataType::DT_INT32);
    mmTiling.SetBias(false);
    mmTiling.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
    mmTiling.SetOrgShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
    mmTiling.SetBufferSpace(-1, -1, -1);
    OP_CHECK_IF(
        mmTiling.GetTiling(matmulTiling) == -1,
        OP_LOGE(context, "Get matmul tiling failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        matmulTiling.usedCoreNum <= 0 || matmulTiling.singleCoreM <= 0 ||
            matmulTiling.singleCoreN <= 0 || matmulTiling.baseM <= 0 ||
            matmulTiling.baseN <= 0,
        OP_LOGE(context, "matmul tiling result is invalid"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetL1ResidentMatmulTiling(
    gert::TilingContext* context,
    const platform_ascendc::PlatformAscendC& ascendcPlatform,
    int64_t m,
    int64_t n,
    int64_t k,
    bool transposeX1,
    bool transposeX2,
    AscendC::tiling::TCubeTiling& matmulTiling)
{
    matmul_tiling::MatmulApiTiling mmTiling(ascendcPlatform);
    mmTiling.SetAType(matmul_tiling::TPosition::A1, matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_INT8, transposeX1);
    mmTiling.SetBType(matmul_tiling::TPosition::A1, matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_INT8, transposeX2);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_INT32);
    mmTiling.SetBias(false);
    mmTiling.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
    mmTiling.SetOrgShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
    mmTiling.SetBufferSpace(static_cast<int32_t>(L1_CAPACITY_BYTES),
        static_cast<int32_t>(L0C_CAPACITY_BYTES));
    OP_CHECK_IF(
        mmTiling.GetTiling(matmulTiling) == -1,
        OP_LOGE(context, "Get L1-resident matmul tiling failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        matmulTiling.baseM <= 0 || matmulTiling.baseN <= 0 || matmulTiling.baseK <= 0,
        OP_LOGE(context, "L1-resident matmul tiling result is invalid"),
        return ge::GRAPH_FAILED);
    matmulTiling.shareL1Size = 0;
    return ge::GRAPH_SUCCESS;
}

static uint64_t AlignUp(uint64_t value, uint64_t align)
{
    return (value + align - 1) / align * align;
}

static uint64_t AlignDown(uint64_t value, uint64_t align)
{
    return value / align * align;
}

static int32_t SelectWaveTile(int64_t extent, int64_t otherBlockNum, int64_t coreNum, int32_t maxTile)
{
    const int64_t safeOtherBlockNum = std::max<int64_t>(1, otherBlockNum);
    const int64_t parallelSlices = std::max<int64_t>(1, coreNum / safeOtherBlockNum);
    const int64_t waveTile = CeilDiv(extent, parallelSlices);
    return static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(maxTile, waveTile)));
}

static uint32_t SelectTilingKey(
    bool useVectorLargeM,
    bool useSplitKLargeK,
    bool usePackedASplitK,
    bool useCompactLongAxis,
    bool useAlignedPackedBTransfer,
    bool useL1ResidentLongAxis,
    bool useSingleColumnDualVector)
{
    (void)useVectorLargeM;
    (void)useCompactLongAxis;
    (void)useAlignedPackedBTransfer;
    (void)useL1ResidentLongAxis;
    if (useSingleColumnDualVector) {
        return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_13);
    }
    if (usePackedASplitK) {
        return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_8);
    }
    if (useSplitKLargeK) {
        return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_5);
    }
    return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_0);
}

static inline uint32_t PackFastFlags(uint32_t numPlanes, uint32_t mStripSize, uint32_t outStride,
    bool useAtomic, bool useFirstPartial, bool hasMTiles2, bool useResB)
{
    return (numPlanes & 0xFFU) | ((mStripSize & 0xFFU) << 8) | (((outStride >> 4) & 0xFFU) << 16) |
        (useAtomic ? (1U << 24) : 0U) | (useFirstPartial ? (1U << 25) : 0U) |
        (hasMTiles2 ? (1U << 26) : 0U) | (useResB ? (1U << 27) : 0U);
}

static inline bool HostExactWaveSplit(const QuantBatchMatMulV3TilingData& t,
    uint32_t k, uint32_t kSplits, uint32_t numPlanes)
{
    const uint32_t grain = t.rawSplitKGrain;
    const uint32_t base = t.rawSplitKBase;
    const uint32_t extra = t.rawSplitKExtra;
    const uint32_t full = t.rawSplitKFullWorkers;
    if (grain < 512U || base == 0U || extra == 0U || numPlanes == 0U || kSplits < numPlanes || full < extra) {
        return false;
    }
    const uint64_t fullSpan = static_cast<uint64_t>(full) * base + static_cast<uint64_t>(extra) * grain;
    const uint32_t tailSpan = (k > fullSpan) ? static_cast<uint32_t>(k - fullSpan) : 0U;
    const bool hasExactTail = (kSplits == full + 1U) && (tailSpan == base);
    const uint32_t totalSmall = (full - extra) + (hasExactTail ? 1U : 0U);
    return (totalSmall == numPlanes) && (numPlanes + extra == kSplits);
}

static inline void FillFastHeader(QuantBatchMatMulV3TilingData& t)
{
    t.fast.m = static_cast<uint32_t>(t.m);
    t.fast.n = static_cast<uint32_t>(t.n);
    t.fast.k = static_cast<uint32_t>(t.k);
    t.fast.scaleLen = static_cast<uint32_t>(t.scaleLen);
    t.fast.usedCoreNum = static_cast<uint32_t>(t.matmulTiling.usedCoreNum);
    t.fast.singleCoreM = static_cast<uint32_t>(t.matmulTiling.singleCoreM);
    t.fast.singleCoreN = static_cast<uint32_t>(t.matmulTiling.singleCoreN);
    t.fast.singleCoreK = static_cast<uint32_t>(t.matmulTiling.singleCoreK);
    t.fast.rawSplitKBase = t.rawSplitKBase;
    t.fast.rawSplitKExtra = t.rawSplitKExtra;
    t.fast.rawSplitKFullWorkers = t.rawSplitKFullWorkers;
    t.fast.rawSplitKGrain = t.rawSplitKGrain;
}

static ge::graphStatus QuantBatchMatMulV3TilingFunc(gert::TilingContext* context)
{
    int64_t coreNum = 0;
    int64_t aivCoreNum = 0;
    fe::PlatFormInfos* platformInfoPtr = nullptr;
    OP_CHECK_IF(
        GetPlatformInfo(context, platformInfoPtr, coreNum, aivCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    int64_t x1Dim0 = 0;
    int64_t x1Dim1 = 0;
    int64_t x2Dim0 = 0;
    int64_t x2Dim1 = 0;
    OP_CHECK_IF(
        GetMatrixShape(context, context->GetInputShape(0), x1Dim0, x1Dim1, "x1") != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "invalid x1 shape"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetMatrixShape(context, context->GetInputShape(1), x2Dim0, x2Dim1, "x2") != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "invalid x2 shape"),
        return ge::GRAPH_FAILED);

    int64_t scaleLen = 0;
    int64_t pertokenScaleLen = 0;
    OP_CHECK_IF(
        GetVectorLength(context, context->GetInputShape(2), scaleLen, "scale") != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "invalid scale shape"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetVectorLength(context, context->GetInputShape(3), pertokenScaleLen, "pertokenScale") != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "invalid pertokenScale shape"),
        return ge::GRAPH_FAILED);

    constexpr bool transposeX1 = false;
    constexpr bool transposeX2 = false;

    const int64_t m = transposeX1 ? x1Dim1 : x1Dim0;
    const int64_t k1 = transposeX1 ? x1Dim0 : x1Dim1;
    const int64_t k2 = transposeX2 ? x2Dim1 : x2Dim0;
    const int64_t n = transposeX2 ? x2Dim0 : x2Dim1;
    OP_CHECK_IF(k1 != k2, OP_LOGE(context, "x1/x2 K dims mismatch"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleLen != 1 && scaleLen != n, OP_LOGE(context, "scale length must be 1 or n"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        pertokenScaleLen != m,
        OP_LOGE(context, "pertokenScale length must match m"),
        return ge::GRAPH_FAILED);
    const int64_t nTileNum = CeilDiv(n, COL_TILE);
    const int64_t totalNum = m * nTileNum;
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "work size is invalid"), return ge::GRAPH_FAILED);

    QuantBatchMatMulV3TilingData tiling;
    if (n == 1 && m >= 32 && m <= 256 && m % 16 == 0 &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT && k1 % 2048 == 0) {
        const int64_t cap = std::min<int64_t>(coreNum, 20);
        const int64_t workers = m / 16;
        if (workers >= 1 && workers <= cap) {
            const uint32_t uWorkers = static_cast<uint32_t>(workers);
            tiling.m = m; tiling.n = n; tiling.k = k1; tiling.totalNum = totalNum;
            tiling.blockFactor = CeilDiv(totalNum, workers);
            tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
            tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
            tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
            tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
            tiling.matmulTiling.singleCoreM = 16;
            tiling.matmulTiling.singleCoreN = 1;
            tiling.matmulTiling.singleCoreK = static_cast<int32_t>(k1);
            tiling.matmulTiling.baseM = 1;
            tiling.matmulTiling.baseN = 16;
            tiling.matmulTiling.baseK = 2048;
            tiling.matmulTiling.usedCoreNum = uWorkers;
            tiling.rawSplitKBase = 0U;
            tiling.rawSplitKExtra = 0U;
            tiling.rawSplitKFullWorkers = 0U;
            tiling.rawSplitKGrain = 0U;
            FillFastHeader(tiling);
            auto* result = context->GetTilingData<QuantBatchMatMulV3TilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(context, result); *result = tiling;
            const uint64_t bytes = AlignUp(static_cast<uint64_t>(uWorkers) * 16UL * sizeof(int32_t) + 32UL, 512UL);
            OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() + bytes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
            context->SetBlockDim(uWorkers);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_32));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (n == 8 && m >= 16 && m <= 256 && m % 16 == 0 &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT && k1 % 32 == 0) {
        const int64_t cap = std::min<int64_t>(coreNum, 20);
        const int64_t mTiles = (m == 256 && cap >= 4 && (CeilDiv(k1 / 32, cap / 2) * 32) <= 4096) ? 2 : 1;
        const int64_t ksCap = cap / mTiles;
        const int64_t maxK128 = (k1 % 128 == 0) ? (CeilDiv(k1 / 128, ksCap) * 128) : (k1 + 1);
        const int64_t maxK32 = CeilDiv(k1 / 32, ksCap) * 32;
        const int64_t grain = (k1 % 128 == 0 && maxK32 + 64 > maxK128) ? 128 : 32;
        const int64_t totalU = k1 / grain;
        const int64_t kSplits = std::min<int64_t>(ksCap, totalU);
        const int64_t fullW = kSplits - 1;
        const int64_t lastU = kSplits > 0 ? (totalU / kSplits) : 0;
        const int64_t remU = totalU - lastU;
        const int64_t baseU = fullW > 0 ? (remU / fullW) : totalU;
        const int64_t extraU = fullW > 0 ? (remU % fullW) : 0;
        const int64_t maxCoreK = kSplits > 1 ?
            std::max<int64_t>((baseU + (extraU > 0 ? 1 : 0)) * grain,
                k1 - (fullW * baseU + extraU) * grain) : k1;
        if (kSplits >= 2 && mTiles * kSplits <= cap && baseU >= 1 && lastU >= 1 && maxCoreK <= 4096) {
            const uint32_t uWorkers = static_cast<uint32_t>(mTiles * kSplits);
            const int64_t tileM = m / mTiles;
            tiling.m = m; tiling.n = n; tiling.k = k1; tiling.totalNum = totalNum;
            tiling.blockFactor = CeilDiv(totalNum, static_cast<int64_t>(uWorkers)); tiling.ubFactor = COL_TILE;
            tiling.scaleLen = scaleLen; tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
            tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1; tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
            tiling.matmulTiling.singleCoreM = static_cast<int32_t>(tileM);
            tiling.matmulTiling.singleCoreN = 8;
            tiling.matmulTiling.singleCoreK = static_cast<int32_t>(maxCoreK);
            tiling.matmulTiling.baseM = 16; tiling.matmulTiling.baseN = static_cast<int32_t>(tileM); tiling.matmulTiling.baseK = 256;
            tiling.matmulTiling.usedCoreNum = uWorkers;
            tiling.rawSplitKBase = static_cast<uint32_t>(baseU * grain);
            tiling.rawSplitKExtra = static_cast<uint32_t>(extraU);
            tiling.rawSplitKFullWorkers = static_cast<uint32_t>(fullW);
            tiling.rawSplitKGrain = static_cast<uint32_t>(grain);
            FillFastHeader(tiling);
            auto* result = context->GetTilingData<QuantBatchMatMulV3TilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(context, result); *result = tiling;
            const uint64_t bCoreBytes = AlignUp(static_cast<uint64_t>(maxCoreK) * 8UL, 512UL);
            const uint64_t bTotalBytes = bCoreBytes * uWorkers;
            const uint64_t outBytes = AlignUp(
                static_cast<uint64_t>(kSplits) * 8UL * static_cast<uint64_t>(m) * sizeof(int32_t) + 32UL, 512UL);
            OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() + bTotalBytes + outBytes) !=
                ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
            context->SetBlockDim(uWorkers);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_6));
            return ge::GRAPH_SUCCESS;
        }
    }

    const int64_t smallMCap = std::min<int64_t>(20, coreNum);
    const bool smallMExact16 = (m == 1) && (smallMCap >= 16) && (k1 == 16 * 2048);
    const int64_t smallMRequested = smallMExact16 ? 16 : smallMCap;
    const int64_t smallMGrain = smallMExact16 ? 2048 : 32;
    const int64_t smallMUnits = k1 / smallMGrain;
    const int64_t smallMWorkers = std::min<int64_t>(smallMUnits, smallMRequested);
    const int64_t smallMMaxK = smallMWorkers > 0 ? (CeilDiv(smallMUnits, smallMWorkers) * smallMGrain) : k1;
    if (m >= 1 && m < CUBE_MIN_AXIS && n >= 160 && n <= 256 && n % 32 == 0 &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT && k1 % 32 == 0 &&
        smallMWorkers >= 2 && smallMWorkers <= smallMRequested && smallMMaxK <= 2048) {
        const uint32_t workers = static_cast<uint32_t>(smallMWorkers);
        const int64_t fullW = smallMWorkers - 1;
        const int64_t lastU = smallMUnits / smallMWorkers;
        const int64_t remU = smallMUnits - lastU;
        const int64_t baseU = fullW > 0 ? (remU / fullW) : smallMUnits;
        const int64_t extraU = fullW > 0 ? (remU % fullW) : 0;
        tiling.m = m; tiling.n = n; tiling.k = k1; tiling.totalNum = totalNum;
        tiling.blockFactor = CeilDiv(totalNum, smallMWorkers); tiling.ubFactor = COL_TILE;
        tiling.scaleLen = scaleLen; tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
        tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1; tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
        tiling.matmulTiling.singleCoreM = m; tiling.matmulTiling.singleCoreN = n;
        tiling.matmulTiling.singleCoreK = static_cast<int32_t>(smallMMaxK); tiling.matmulTiling.baseM = 16;
        tiling.matmulTiling.baseN = n; tiling.matmulTiling.baseK = 128;
        tiling.matmulTiling.usedCoreNum = workers;
        tiling.rawSplitKBase = static_cast<uint32_t>(baseU * smallMGrain);
        tiling.rawSplitKExtra = static_cast<uint32_t>(extraU);
        tiling.rawSplitKFullWorkers = static_cast<uint32_t>(fullW);
        tiling.rawSplitKGrain = static_cast<uint32_t>(smallMGrain);
        FillFastHeader(tiling);
        auto* result = context->GetTilingData<QuantBatchMatMulV3TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, result); *result = tiling;
        const uint64_t bytes = AlignUp(
            static_cast<uint64_t>(m) * static_cast<uint64_t>(n) * workers * sizeof(int32_t) + 32UL, 512UL);
        OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() + bytes) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
        context->SetBlockDim(workers);
        context->SetTilingKey((m == 1) ?
            GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_31) :
            GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_3));
        return ge::GRAPH_SUCCESS;
    }
    const int64_t residueCap = std::min<int64_t>(20, coreNum);
    const int64_t residueK = m <= CUBE_MIN_AXIS ? 4096 : 2048;
    const int64_t residueWorkers = CeilDiv(k1, residueK);
    if (n == CUBE_MIN_AXIS && m >= CUBE_MIN_AXIS && m <= 2 * CUBE_MIN_AXIS &&
        m % CUBE_MIN_AXIS == 0 && k1 >= 32768 && k1 <= AXIS_API_LIMIT &&
        k1 % 128 == 0 && residueWorkers <= residueCap) {
        const uint32_t workers = static_cast<uint32_t>(residueWorkers);
        tiling.m = m; tiling.n = n; tiling.k = k1;
        tiling.totalNum = totalNum; tiling.blockFactor = CeilDiv(totalNum, residueWorkers);
        tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
        tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
        tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
        tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
        tiling.matmulTiling.singleCoreM = static_cast<int32_t>(m);
        tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
        tiling.matmulTiling.singleCoreK = static_cast<int32_t>(residueK);
        tiling.matmulTiling.baseM = static_cast<int32_t>(2 * m);
        tiling.matmulTiling.baseN = 32;
        tiling.matmulTiling.baseK = static_cast<int32_t>(residueK / 2);
        tiling.matmulTiling.usedCoreNum = workers;
        FillFastHeader(tiling);
        auto* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
        *outputTiling = tiling;
        const uint64_t aBytes = static_cast<uint64_t>(workers) * m * residueK;
        const uint64_t partialBytes = AlignUp(static_cast<uint64_t>(workers) * 2 * m * n *
            sizeof(int32_t) + 32UL, PACKED_WORKSPACE_ALIGN);
        OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() + aBytes + partialBytes) !=
            ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
        context->SetBlockDim(workers);
        context->SetTilingKey((residueK == 4096) ?
            GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_26) :
            GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_9));
        return ge::GRAPH_SUCCESS;
    }

    if (m > 128 && m <= 256 && m % 32 == 0 && n > 128 && n <= 256 && n % 32 == 0 &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT && k1 % 32 == 0 &&
        m * n * static_cast<int64_t>(sizeof(int32_t)) > SPLIT_K_L0C_CAPACITY_BYTES) {
        const int64_t cap = std::min<int64_t>(coreNum, 20);
        if (m == 256 && cap >= 4) {
            const int64_t rGrain = (k1 % 256 == 0) ? 256 : 32;
            const int64_t rTotal = k1 / rGrain;
            const int64_t rKSplits = std::min<int64_t>(rTotal, cap / 2);
            const int64_t rLast = rKSplits > 0 ? (rTotal / rKSplits) : 0;
            const int64_t rFull = rKSplits - 1;
            const int64_t rRem = rTotal - rLast;
            const int64_t rBase = rFull > 0 ? (rRem / rFull) : rTotal;
            const int64_t rExtra = rFull > 0 ? (rRem % rFull) : 0;
            const int64_t rMaxK = rKSplits > 1 ?
                std::max<int64_t>((rBase + (rExtra > 0 ? 1 : 0)) * rGrain,
                    k1 - (rFull * rBase + rExtra) * rGrain) : k1;
            const uint64_t rUpK = AlignUp(static_cast<uint64_t>(rMaxK), 32UL);
            const uint64_t rOutStride = (n > 128 && n < 256) ? 256UL : static_cast<uint64_t>(n);
            const uint64_t rPlaneBytes = static_cast<uint64_t>(m) * rOutStride * sizeof(int32_t);
            const bool rCanPriv = (rPlaneBytes * static_cast<uint64_t>(rKSplits) <= 512UL * 1024UL);
            const uint64_t rNumPlanes = rCanPriv ? static_cast<uint64_t>(rKSplits) :
                ((rKSplits >= 8 && rPlaneBytes * 4UL <= 512UL * 1024UL) ? 4UL : ((rKSplits >= 4) ? 2UL : 1UL));
            const bool rResAFits = (rKSplits >= 2 && rKSplits <= 10 && rBase >= 1 && rLast >= 1) &&
                (128UL * rUpK + 2UL * static_cast<uint64_t>(n) * 128UL <= 512UL * 1024UL) &&
                ((160UL * 1024UL / sizeof(int32_t) / rNumPlanes / rOutStride) >= 1UL);
            if (rResAFits) {
                const uint32_t workers = static_cast<uint32_t>(2 * rKSplits);
                tiling.m = m; tiling.n = n; tiling.k = k1;
                tiling.totalNum = totalNum; tiling.blockFactor = CeilDiv(totalNum, static_cast<int64_t>(workers));
                tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
                tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
                tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
                tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
                tiling.matmulTiling.singleCoreM = 128;
                tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
                tiling.matmulTiling.singleCoreK = static_cast<int32_t>(rMaxK);
                tiling.matmulTiling.baseM = 128;
                tiling.matmulTiling.baseN = static_cast<int32_t>(n);
                tiling.matmulTiling.baseK = 128;
                tiling.matmulTiling.usedCoreNum = workers;
                tiling.rawSplitKBase = static_cast<uint32_t>(rBase * rGrain);
                tiling.rawSplitKExtra = static_cast<uint32_t>(rExtra);
                tiling.rawSplitKFullWorkers = static_cast<uint32_t>(rFull);
                tiling.rawSplitKGrain = static_cast<uint32_t>(rGrain);
                FillFastHeader(tiling);
                const bool rUseAtomic = !rCanPriv;
                const bool rUseFp = rUseAtomic && HostExactWaveSplit(tiling,
                    static_cast<uint32_t>(k1), static_cast<uint32_t>(rKSplits), static_cast<uint32_t>(rNumPlanes));
                tiling.fast.fastFlags = PackFastFlags(static_cast<uint32_t>(rNumPlanes), 0U,
                    static_cast<uint32_t>(rOutStride), rUseAtomic, rUseFp, true, false);
                auto* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
                OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
                *outputTiling = tiling;
                const uint64_t outputBytes = AlignUp(
                    rPlaneBytes * rNumPlanes + 32UL, 512UL);
                OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() + outputBytes) !=
                    ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
                context->SetBlockDim(workers);
                context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_11));
                return ge::GRAPH_SUCCESS;
            }
        }
        const int64_t bResGrain = (k1 % 128 == 0) ? 128 : 32;
        const int64_t bResSlabs = k1 / bResGrain;
        const int64_t bResW = std::min<int64_t>(bResSlabs, cap);
        const int64_t bResMaxK = bResW > 0 ? (CeilDiv(bResSlabs, bResW) * bResGrain) : k1;
        const bool resident20Fits = (bResW >= 2) && (bResW <= cap) &&
            (static_cast<uint64_t>(bResMaxK) * static_cast<uint64_t>(n) + 2UL * 128UL * 256UL <= 512UL * 1024UL);
        if (resident20Fits) {
            const uint32_t workers = static_cast<uint32_t>(bResW);
            const int64_t fullW = bResW - 1;
            const int64_t lastU = bResSlabs / bResW;
            const int64_t remU = bResSlabs - lastU;
            const int64_t baseU = fullW > 0 ? (remU / fullW) : bResSlabs;
            const int64_t extraU = fullW > 0 ? (remU % fullW) : 0;
            const uint64_t resPlanes = (bResW >= 4) ? 2UL : 1UL;
            tiling.m = m; tiling.n = n; tiling.k = k1;
            tiling.totalNum = totalNum; tiling.blockFactor = CeilDiv(totalNum, bResW);
            tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
            tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
            tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
            tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
            tiling.matmulTiling.singleCoreM = static_cast<int32_t>(m);
            tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
            tiling.matmulTiling.singleCoreK = static_cast<int32_t>(bResMaxK);
            tiling.matmulTiling.baseM = 128;
            tiling.matmulTiling.baseN = static_cast<int32_t>(n);
            tiling.matmulTiling.baseK = 256;
            tiling.matmulTiling.usedCoreNum = workers;
            tiling.rawSplitKBase = static_cast<uint32_t>(baseU * bResGrain);
            tiling.rawSplitKExtra = static_cast<uint32_t>(extraU);
            tiling.rawSplitKFullWorkers = static_cast<uint32_t>(fullW);
            tiling.rawSplitKGrain = static_cast<uint32_t>(bResGrain);
            FillFastHeader(tiling);
            auto* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
            *outputTiling = tiling;
            const uint64_t outputBytes = AlignUp(
                static_cast<uint64_t>(m) * static_cast<uint64_t>(n) * resPlanes * sizeof(int32_t) + 32UL, 512UL);
            OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() + outputBytes) !=
                ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
            context->SetBlockDim(workers);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_30));
            return ge::GRAPH_SUCCESS;
        }
        const bool exactSpatial16 = false;
        const int64_t grain = exactSpatial16 ? 512 : ((k1 % 256 == 0) ? 256 : 32);
        const int64_t maxKSplits = exactSpatial16 ? 8 : (cap / 2);
        const int64_t totalSlabs = k1 / grain;
        const int64_t kSplits = std::min<int64_t>(totalSlabs, maxKSplits);
        const int64_t lastSlabs = kSplits > 0 ? totalSlabs / kSplits : 0;
        const int64_t fullW = kSplits - 1;
        const int64_t remSlabs = totalSlabs - lastSlabs;
        const int64_t baseSlabs = fullW > 0 ? remSlabs / fullW : totalSlabs;
        const int64_t extraSlabs = fullW > 0 ? remSlabs % fullW : 0;
        const int64_t maxCoreK = kSplits > 1 ?
            std::max<int64_t>((baseSlabs + (extraSlabs > 0 ? 1 : 0)) * grain,
                k1 - (fullW * baseSlabs + extraSlabs) * grain) : k1;
        const uint64_t redPlanes = (kSplits >= 4) ? 2UL : static_cast<uint64_t>(kSplits);
        const bool ubFits = kSplits >= 1 && kSplits <= 20 &&
            (160UL * 1024UL / sizeof(int32_t) / redPlanes / static_cast<uint64_t>(n)) >= 1UL;
        if (ubFits && baseSlabs >= 2 && lastSlabs >= 1) {
            const uint32_t workers = static_cast<uint32_t>(2 * kSplits);
            tiling.m = m; tiling.n = n; tiling.k = k1;
            tiling.totalNum = totalNum; tiling.blockFactor = CeilDiv(totalNum, static_cast<int64_t>(workers));
            tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
            tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
            tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
            tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
            tiling.matmulTiling.singleCoreM = 128;
            tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
            tiling.matmulTiling.singleCoreK = static_cast<int32_t>(maxCoreK);
            tiling.matmulTiling.baseM = 128;
            tiling.matmulTiling.baseN = static_cast<int32_t>(n);
            tiling.matmulTiling.baseK = 256;
            tiling.matmulTiling.usedCoreNum = workers;
            tiling.rawSplitKBase = static_cast<uint32_t>(baseSlabs * grain);
            tiling.rawSplitKExtra = static_cast<uint32_t>(extraSlabs);
            tiling.rawSplitKFullWorkers = static_cast<uint32_t>(fullW);
            tiling.rawSplitKGrain = static_cast<uint32_t>(grain);
            FillFastHeader(tiling);
            auto* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
            *outputTiling = tiling;
            const uint64_t outputBytes = AlignUp(
                static_cast<uint64_t>(m) * static_cast<uint64_t>(n) *
                redPlanes * sizeof(int32_t) + 32UL, 512UL);
            OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() + outputBytes) !=
                ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
            context->SetBlockDim(workers);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_30));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (!transposeX1 && !transposeX2 &&
        m >= CUBE_MIN_AXIS && m <= 256 && m % 8 == 0 &&
        n >= 32 && n <= 128 && n % 8 == 0 && n % 32 != 0 &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT) {
        const int64_t cap = std::min<int64_t>(coreNum, 20);
        const uint64_t np = AlignUp(static_cast<uint64_t>(n), 32UL);
        const uint64_t mExtP = AlignUp(static_cast<uint64_t>(m), 16UL);
        const uint64_t rowUnit = (n % 16 == 0) ? 1UL : 2UL;
        const int64_t grain = (CeilDiv(k1 / 128, cap) * 128 < CeilDiv(k1 / 256, cap) * 256) ? 128 : 256;
        const int64_t totalU = k1 / grain;
        const int64_t tailK = k1 % grain;
        const int64_t workers = std::min<int64_t>(totalU, cap);
        const int64_t targetK = workers > 0 ? (k1 / workers) : k1;
        int64_t lastU = std::max<int64_t>(1, (targetK - tailK) / grain);
        if (lastU > totalU - (workers - 1)) {
            lastU = std::max<int64_t>(1, totalU - (workers - 1));
        }
        const int64_t fullW = workers - 1;
        const int64_t remU = totalU - lastU;
        const int64_t baseU = fullW > 0 ? (remU / fullW) : totalU;
        const int64_t extraU = fullW > 0 ? (remU % fullW) : 0;
        const int64_t maxCoreK = workers > 1 ?
            std::max<int64_t>((baseU + (extraU > 0 ? 1 : 0)) * grain,
                k1 - (fullW * baseU + extraU) * grain) : k1;
        const uint64_t upMaxK = AlignUp(static_cast<uint64_t>(maxCoreK), 32UL);
        const uint64_t upSk = CeilDiv(upMaxK, 256UL) * 256UL;
        const uint64_t outStride = (np == 96UL) ? 128UL : np;
        const bool useAtomic = (static_cast<uint64_t>(m) * outStride * static_cast<uint64_t>(workers) *
            sizeof(int32_t)) > (512UL * 1024UL);
        const uint64_t numPlanes = useAtomic ?
            ((workers >= 8 && static_cast<uint64_t>(m) * outStride * 4UL * sizeof(int32_t) <= 512UL * 1024UL) ? 4UL :
            ((workers >= 4) ? 2UL : 1UL)) : static_cast<uint64_t>(workers);
        const bool fits = (workers >= 2 && workers <= cap && baseU >= 1 && lastU >= 1) &&
            (static_cast<uint64_t>(m) % rowUnit == 0UL) &&
            (upSk * np + 2UL * 32UL * upMaxK <= 512UL * 1024UL) &&
            (2UL * 64UL * np * sizeof(int32_t) <= 128UL * 1024UL) &&
            ((160UL * 1024UL / 2UL / sizeof(int32_t) / outStride) >= rowUnit) &&
            ((160UL * 1024UL / sizeof(int32_t) / numPlanes / outStride) >= rowUnit);
        if (fits) {
            const uint32_t uWorkers = static_cast<uint32_t>(workers);
            const uint64_t bTotalBytes = AlignUp(upSk * np, 512UL) * uWorkers;
            const uint64_t cTotalBytes = AlignUp(
                static_cast<uint64_t>(m) * outStride * numPlanes * sizeof(int32_t) + 32UL, 512UL);
            tiling.m = m; tiling.n = n; tiling.k = k1;
            tiling.totalNum = totalNum; tiling.blockFactor = CeilDiv(totalNum, workers);
            tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
            tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
            tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
            tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
            tiling.matmulTiling.singleCoreM = static_cast<int32_t>(m);
            tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
            tiling.matmulTiling.singleCoreK = static_cast<int32_t>(maxCoreK);
            tiling.matmulTiling.baseM = static_cast<int32_t>(mExtP);
            tiling.matmulTiling.baseN = static_cast<int32_t>(np);
            tiling.matmulTiling.baseK = 512;
            tiling.matmulTiling.usedCoreNum = uWorkers;
            tiling.rawSplitKBase = static_cast<uint32_t>(baseU * grain);
            tiling.rawSplitKExtra = static_cast<uint32_t>(extraU);
            tiling.rawSplitKFullWorkers = static_cast<uint32_t>(fullW);
            tiling.rawSplitKGrain = static_cast<uint32_t>(grain);
            FillFastHeader(tiling);
            auto* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
            *outputTiling = tiling;
            OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() +
                bTotalBytes + cTotalBytes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
            const uint64_t fullSpanP = static_cast<uint64_t>(fullW) * static_cast<uint64_t>(baseU * grain) +
                static_cast<uint64_t>(extraU) * static_cast<uint64_t>(grain);
            const uint64_t tailSpanP = (static_cast<uint64_t>(k1) > fullSpanP) ?
                (static_cast<uint64_t>(k1) - fullSpanP) : 0UL;
            const uint64_t minCoreKP = (static_cast<uint64_t>(workers) > static_cast<uint64_t>(fullW)) ?
                std::min<uint64_t>(static_cast<uint64_t>(baseU * grain), tailSpanP) :
                static_cast<uint64_t>(baseU * grain);
            const uint64_t maxBTilesP = CeilDiv(upMaxK, 256UL);
            const uint64_t pass0KP = ((maxBTilesP + 1UL) / 2UL) * 256UL;
            const uint64_t mStrip2P = AlignUp(CeilDiv(static_cast<uint64_t>(m), 2UL), 16UL);
            const bool useTwoPassP = (m > 128) && (minCoreKP > pass0KP + 256UL) && (pass0KP >= 1024UL) &&
                (mStrip2P <= 128UL) && (2UL * mStrip2P * 256UL <= 64UL * 1024UL) &&
                (2UL * np * 256UL <= 64UL * 1024UL) &&
                (pass0KP * np + 2UL * mStrip2P * pass0KP <= 512UL * 1024UL) &&
                (2UL * mStrip2P * np * sizeof(int32_t) <= 128UL * 1024UL);
            context->SetBlockDim(uWorkers);
            context->SetTilingKey(useTwoPassP ?
                GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_14) :
                GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_7));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (!transposeX1 && !transposeX2 &&
        m >= 16 && m <= 128 && m % 16 == 0 && n > 128 && n <= 256 && n % 8 == 0 && n % 32 != 0 &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT) {
        const int64_t cap = std::min<int64_t>(20, coreNum);
        const uint64_t np = AlignUp(static_cast<uint64_t>(n), 32UL);
        const uint64_t mExtW = AlignUp(static_cast<uint64_t>(m), 16UL);
        const uint64_t rowUnit = (n % 16 == 0) ? 1UL : 2UL;
        constexpr int64_t grain = 256;
        const int64_t totalU = k1 / grain;
        const int64_t tailK = k1 % grain;
        const int64_t stagedW = std::min<int64_t>(totalU, cap);
        const int64_t targetK = stagedW > 0 ? (k1 / stagedW) : k1;
        int64_t lastU = std::max<int64_t>(1, (targetK - tailK) / grain);
        if (lastU > totalU - (stagedW - 1)) {
            lastU = std::max<int64_t>(1, totalU - (stagedW - 1));
        }
        const int64_t fullW = stagedW - 1;
        const int64_t remU = totalU - lastU;
        const int64_t baseU = fullW > 0 ? (remU / fullW) : totalU;
        const int64_t extraU = fullW > 0 ? (remU % fullW) : 0;
        const int64_t stagedSk = stagedW > 1 ?
            std::max<int64_t>((baseU + (extraU > 0 ? 1 : 0)) * grain,
                k1 - (fullW * baseU + extraU) * grain) : k1;
        const uint64_t rowsNz = (np < 256UL) ? 256UL : 128UL;
        const uint64_t upSk = CeilDiv(static_cast<uint64_t>(stagedSk), rowsNz) * rowsNz;
        const uint64_t outStride = (np > 128UL && np < 256UL) ? 256UL : np;
        const bool useAtomic = (static_cast<uint64_t>(m) * outStride * static_cast<uint64_t>(stagedW) *
            sizeof(int32_t)) > (512UL * 1024UL);
        const int64_t stagedSmallW = fullW - extraU;
        const bool stagedPrefer2ForFp = useAtomic && (stagedW >= 4) && (extraU > 0) &&
            (stagedSmallW >= 2) && (stagedSmallW < 4);
        const uint64_t numPlanes = useAtomic ?
            ((!stagedPrefer2ForFp && stagedW >= 8 && static_cast<uint64_t>(m) * outStride * 4UL * sizeof(int32_t) <= 512UL * 1024UL) ? 4UL :
            ((stagedW >= 4) ? 2UL : 1UL)) : static_cast<uint64_t>(stagedW);
        const bool useStaged = (stagedW >= 2) && (stagedW <= cap) && (baseU >= 2) && (lastU >= 1) &&
            (m % rowUnit == 0) &&
            (mExtW * AlignUp(static_cast<uint64_t>(stagedSk), 32UL) + 2UL * np * rowsNz <= 512UL * 1024UL) &&
            (mExtW * np * sizeof(int32_t) <= 128UL * 1024UL) &&
            ((160UL * 1024UL / 2UL / sizeof(int32_t) / outStride) >= rowUnit) &&
            ((160UL * 1024UL / sizeof(int32_t) / numPlanes / outStride) >= rowUnit);
        if (useStaged) {
            const uint32_t workers = static_cast<uint32_t>(stagedW);
            tiling.m = m; tiling.n = n; tiling.k = k1; tiling.totalNum = totalNum;
            tiling.blockFactor = CeilDiv(totalNum, stagedW); tiling.ubFactor = COL_TILE;
            tiling.scaleLen = scaleLen; tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
            tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1; tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
            tiling.matmulTiling.singleCoreM = m; tiling.matmulTiling.singleCoreN = n;
            tiling.matmulTiling.singleCoreK = static_cast<int32_t>(stagedSk);
            tiling.matmulTiling.baseM = static_cast<int32_t>(mExtW);
            tiling.matmulTiling.baseN = static_cast<int32_t>(np);
            tiling.matmulTiling.baseK = 256;
            tiling.matmulTiling.usedCoreNum = workers;
            tiling.rawSplitKBase = static_cast<uint32_t>(baseU * grain);
            tiling.rawSplitKExtra = static_cast<uint32_t>(extraU);
            tiling.rawSplitKFullWorkers = static_cast<uint32_t>(fullW);
            tiling.rawSplitKGrain = static_cast<uint32_t>(grain);
            FillFastHeader(tiling);
            auto* result = context->GetTilingData<QuantBatchMatMulV3TilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(context, result); *result = tiling;
            const uint64_t bTotalBytes = AlignUp(upSk * np, 512UL) * workers;
            const uint64_t cTotalBytes = AlignUp(
                numPlanes * static_cast<uint64_t>(m) * outStride * sizeof(int32_t) + 32UL, 512UL);
            OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() +
                bTotalBytes + cTotalBytes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
            context->SetBlockDim(workers);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_29));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (!transposeX1 && !transposeX2 &&
        m >= CUBE_MIN_AXIS && m <= 256 && m % 8 == 0 &&
        n >= 32 && n <= 256 && n % 32 == 0 &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT) {
        const int64_t cap = std::min<int64_t>(coreNum, 20);
        const uint64_t mExtStream = AlignUp(static_cast<uint64_t>(m), 16UL);
        const uint64_t npStream = AlignUp(static_cast<uint64_t>(n), 32UL);
        const uint64_t rowUnit = (n % 16 == 0) ? 1UL : ((n % 8 == 0) ? 2UL : 4UL);
        const int64_t targetW = cap;
        int64_t grain = 32;
        if (k1 % 512 == 0) {
            const int64_t max512 = CeilDiv(k1 / 512, targetW) * 512;
            const int64_t max256 = CeilDiv(k1 / 256, targetW) * 256;
            grain = (max256 < max512) ? 256 : 512;
        } else if (k1 % 32 == 0) {
            const int64_t max256 = CeilDiv(k1 / 256, targetW) * 256;
            const int64_t max32 = CeilDiv(k1 / 32, targetW) * 32;
            grain = (mExtStream > npStream && max32 + 64 <= max256) ? 32 : 256;
        }
        const int64_t totalSlabs = k1 / grain;
        const int64_t tailK = k1 % grain;
        const int64_t kSplits = std::min<int64_t>(totalSlabs, targetW);
        const uint64_t pow2Stride = (npStream > 128UL && npStream < 256UL) ? 256UL :
            ((npStream == 96UL) ? 128UL : npStream);
        const uint64_t outStride = pow2Stride;
        const uint64_t planeBytes = static_cast<uint64_t>(m) * outStride * sizeof(int32_t);
        const bool useAtomic = (planeBytes * static_cast<uint64_t>(kSplits)) > (512UL * 1024UL);
        const bool exact8Wave512 = (grain == 512) && (tailK == 0) && (kSplits >= 16) &&
            ((totalSlabs % kSplits) != 0) && ((kSplits - (totalSlabs % kSplits)) == 8);
        const uint64_t numPlanes = useAtomic ?
            ((kSplits >= 16 && exact8Wave512 && planeBytes * 8UL <= 512UL * 1024UL) ? 8UL :
            ((kSplits >= 8 && planeBytes * 4UL <= 512UL * 1024UL &&
              (planeBytes <= 96UL * 1024UL || (k1 & 255) == 0)) ? 4UL :
            ((kSplits >= 4) ? 2UL : 1UL))) : static_cast<uint64_t>(kSplits);
        const bool streamFits = (kSplits >= 2) && (kSplits <= 20) &&
            (static_cast<uint64_t>(m) % rowUnit == 0UL) &&
            (mExtStream * npStream * sizeof(int32_t) <= 128UL * 1024UL) &&
            (2UL * (mExtStream + npStream) * 256UL <= 512UL * 1024UL) &&
            ((160UL * 1024UL / 2UL / sizeof(int32_t) / outStride) >= rowUnit) &&
            ((160UL * 1024UL / sizeof(int32_t) / numPlanes / outStride) >= rowUnit);
        if (streamFits) {
            const int64_t targetK = k1 / kSplits;
            int64_t lastSlabs = std::max<int64_t>(1, (targetK - tailK) / grain);
            if (lastSlabs > totalSlabs - (kSplits - 1)) {
                lastSlabs = std::max<int64_t>(1, totalSlabs - (kSplits - 1));
            }
            const int64_t fullW = kSplits - 1;
            const int64_t remSlabs = totalSlabs - lastSlabs;
            const int64_t baseSlabs = fullW > 0 ? (remSlabs / fullW) : totalSlabs;
            const int64_t extraSlabs = fullW > 0 ? (remSlabs % fullW) : 0;
            const int64_t singleK = kSplits > 1 ?
                std::max<int64_t>((baseSlabs + (extraSlabs > 0 ? 1 : 0)) * grain,
                    k1 - (fullW * baseSlabs + extraSlabs) * grain) : k1;
            if (kSplits >= 2 && baseSlabs >= 1 && lastSlabs >= 1) {
                const uint32_t workers = static_cast<uint32_t>(kSplits);
                tiling.m = m; tiling.n = n; tiling.k = k1;
                tiling.totalNum = totalNum; tiling.blockFactor = CeilDiv(totalNum, static_cast<int64_t>(workers));
                tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
                tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
                tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
                tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
                tiling.matmulTiling.singleCoreM = static_cast<int32_t>(m);
                tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
                tiling.matmulTiling.singleCoreK = static_cast<int32_t>(singleK);
                tiling.matmulTiling.baseM = static_cast<int32_t>(mExtStream);
                tiling.matmulTiling.baseN = static_cast<int32_t>(npStream);
                tiling.matmulTiling.baseK = 512;
                tiling.matmulTiling.usedCoreNum = workers;
                tiling.rawSplitKBase = static_cast<uint32_t>(baseSlabs * grain);
                tiling.rawSplitKExtra = static_cast<uint32_t>(extraSlabs);
                tiling.rawSplitKFullWorkers = static_cast<uint32_t>(fullW);
                tiling.rawSplitKGrain = static_cast<uint32_t>(grain);
                FillFastHeader(tiling);
                const uint64_t maxCountU = std::min<uint64_t>(static_cast<uint64_t>(singleK), static_cast<uint64_t>(k1));
                const uint64_t upMaxCountU = AlignUp(maxCountU, 32UL);
                const uint64_t fullSpanU = static_cast<uint64_t>(fullW) * static_cast<uint64_t>(baseSlabs * grain) +
                    static_cast<uint64_t>(extraSlabs) * static_cast<uint64_t>(grain);
                const uint64_t tailSpanU = (static_cast<uint64_t>(k1) > fullSpanU) ?
                    (static_cast<uint64_t>(k1) - fullSpanU) : 0UL;
                const uint64_t minCoreKU = (static_cast<uint64_t>(kSplits) > static_cast<uint64_t>(fullW)) ?
                    std::min<uint64_t>(static_cast<uint64_t>(baseSlabs * grain), tailSpanU) :
                    static_cast<uint64_t>(baseSlabs * grain);
                const uint64_t minResASlabU = (mExtStream > npStream) ? 192UL : 128UL;
                const bool preferBResMStrip = (mExtStream > 2UL * npStream) && (npStream >= 32UL && npStream <= 128UL) &&
                    (npStream * upMaxCountU + 2UL * 64UL * upMaxCountU <= 512UL * 1024UL);
                const bool canResA = !preferBResMStrip && (mExtStream <= 192UL) &&
                    (mExtStream * upMaxCountU + 2UL * npStream * minResASlabU <= 512UL * 1024UL);
                uint32_t mStripPasses = 0U, mStripSize = 0U;
                if (!canResA && mExtStream > npStream && npStream >= 32UL && npStream <= 128UL) {
                    const uint64_t halfK = AlignUp((maxCountU + 1UL) >> 1, 32UL);
                    const uint64_t pass1K = (maxCountU > halfK) ? (maxCountU - halfK) : 0UL;
                    const uint64_t mStrip2 = AlignUp(CeilDiv(static_cast<uint64_t>(m), 2UL), 16UL);
                    const bool onePassWideFits = (npStream * upMaxCountU + 2UL * 48UL * upMaxCountU <= 512UL * 1024UL);
                    const bool onePass32Fits = (npStream * upMaxCountU + 2UL * 32UL * upMaxCountU <= 512UL * 1024UL) &&
                        (2UL * 32UL * npStream * sizeof(int32_t) <= 128UL * 1024UL);
                    const bool twoPassTwoStripFits = (minCoreKU > 64UL) && (pass1K > 1024UL) &&
                        (mStrip2 >= 64UL) && (mStrip2 <= 128UL) &&
                        (2UL * mStrip2 * 256UL <= 64UL * 1024UL) &&
                        (2UL * mStrip2 * npStream * sizeof(int32_t) <= 128UL * 1024UL) &&
                        (npStream * halfK + 2UL * mStrip2 * halfK + npStream * 512UL <= 512UL * 1024UL);
                    if (onePassWideFits) {
                        mStripPasses = 1U;
                        mStripSize = (mExtStream >= 96UL && 2UL * 96UL * npStream * sizeof(int32_t) <= 128UL * 1024UL &&
                            npStream * upMaxCountU + 2UL * 96UL * upMaxCountU <= 512UL * 1024UL) ? 96U :
                            ((mExtStream >= 64UL && npStream * upMaxCountU + 2UL * 64UL * upMaxCountU <= 512UL * 1024UL) ? 64U : 48U);
                    } else if (twoPassTwoStripFits) {
                        mStripPasses = 2U;
                        mStripSize = static_cast<uint32_t>(mStrip2);
                    } else if (onePass32Fits) {
                        mStripPasses = 1U;
                        mStripSize = 32U;
                    } else if (minCoreKU > 64UL && mExtStream * npStream * sizeof(int32_t) <= 128UL * 1024UL &&
                        npStream * halfK + 2UL * 32UL * halfK <= 512UL * 1024UL) {
                        const uint64_t candStrip = (mExtStream >= 64UL && npStream * halfK + 2UL * 64UL * halfK <= 512UL * 1024UL) ? 64UL :
                            ((mExtStream >= 48UL && npStream * halfK + 2UL * 48UL * halfK <= 512UL * 1024UL) ? 48UL : 32UL);
                        if (CeilDiv(static_cast<uint64_t>(m), candStrip) * candStrip * npStream * sizeof(int32_t) <= 128UL * 1024UL) {
                            mStripPasses = 2U;
                            mStripSize = static_cast<uint32_t>(candStrip);
                        }
                    }
                }
                const bool canResB = (mStripPasses == 0U) && (npStream < mExtStream) && (npStream <= 32UL) &&
                    (npStream * upMaxCountU + 2UL * mExtStream * 512UL <= 512UL * 1024UL);
                const bool useFp = canResA && useAtomic && HostExactWaveSplit(tiling,
                    static_cast<uint32_t>(k1), static_cast<uint32_t>(kSplits), static_cast<uint32_t>(numPlanes));
                tiling.fast.fastFlags = PackFastFlags(static_cast<uint32_t>(numPlanes), mStripSize,
                    static_cast<uint32_t>(outStride), useAtomic, useFp, false, !canResA && canResB);
                auto* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
                OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
                *outputTiling = tiling;
                const uint64_t outputBytes = AlignUp(
                    static_cast<uint64_t>(m) * outStride * numPlanes * sizeof(int32_t) + 32UL, 512UL);
                OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() +
                    outputBytes) !=
                    ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
                context->SetBlockDim(workers);
                if (canResA) {
                    context->SetTilingKey((npStream > 128UL) ?
                        GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_11) :
                        GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_22));
                } else if (mStripPasses == 1U) {
                    context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_1));
                } else if (mStripPasses == 2U) {
                    context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_12));
                } else {
                    context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_2));
                }
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    const bool oneOversizedOutputAxis = (m > AXIS_API_LIMIT) != (n > AXIS_API_LIMIT);
    const bool longM = m > AXIS_API_LIMIT;
    const uint64_t residentMatrixBytes = longM ?
        (transposeX2 ? AlignUp(static_cast<uint64_t>(n), 32UL) * static_cast<uint64_t>(k1) :
            AlignUp(static_cast<uint64_t>(k1), 32UL) * static_cast<uint64_t>(n)) :
        (transposeX1 ? AlignUp(static_cast<uint64_t>(k1), 32UL) * static_cast<uint64_t>(m) :
            AlignUp(static_cast<uint64_t>(m), 32UL) * static_cast<uint64_t>(k1));
    const uint64_t l1LongTileBudget = residentMatrixBytes + L1_RESIDENT_RESERVE_BYTES < L1_CAPACITY_BYTES ?
        L1_CAPACITY_BYTES - residentMatrixBytes - L1_RESIDENT_RESERVE_BYTES : 0UL;
    const bool doubleBufferedLongM = longM && transposeX1 && !transposeX2 &&
        residentMatrixBytes <= L1_CAPACITY_BYTES / L1_LONG_M_BUFFER_COUNT / L1_LONG_M_BUFFER_COUNT;
    const uint64_t l1LongAxisBufferCount = doubleBufferedLongM ? L1_LONG_M_BUFFER_COUNT : 1UL;
    const int64_t l1ResidentLongTile = static_cast<int64_t>(std::min<uint64_t>(
        L1_RESIDENT_LONG_TILE_LIMIT,
        AlignDown(k1 > 0 ? l1LongTileBudget / (l1LongAxisBufferCount * static_cast<uint64_t>(k1)) : 0UL,
            32UL)));
    const int64_t streamedPhysicalStride = longM && transposeX1 ? m :
        (!longM && !transposeX2 ? n : k1);
    const bool streamedMatrixRequiresCompaction = (longM && transposeX1) ||
        (!longM && !transposeX2);
    const bool stridedNzCopySupported = std::max(m, n) % DATA_COPY_BLOCK_BYTES == 0 &&
        streamedPhysicalStride / DATA_COPY_BLOCK_BYTES - 1 <= DATA_COPY_MAX_GAP_BLOCKS;
    const bool l1ResidentLayoutSupported = streamedMatrixRequiresCompaction && stridedNzCopySupported;
    const bool usePackedTransposedALongM = longM && transposeX1 &&
        m % 16 == 0 && n % 16 == 0 && k1 % 32 == 0 &&
        n <= COMPACT_AXIS_SHORT_LIMIT && k1 <= COMPACT_AXIS_K_LIMIT &&
        static_cast<uint64_t>(m) * static_cast<uint64_t>(k1) <= PACKED_LONG_AXIS_INPUT_LIMIT;
    const bool usePackedRowMajorBLongN = !longM && !transposeX1 && !transposeX2 &&
        m % 16 == 0 && n % 16 == 0 && k1 % 32 == 0 &&
        m <= COMPACT_AXIS_SHORT_LIMIT && k1 <= COMPACT_AXIS_K_LIMIT &&
        static_cast<uint64_t>(n) * static_cast<uint64_t>(k1) <= PACKED_LONG_AXIS_INPUT_LIMIT;
    const bool useL1ResidentLongAxis = false && !usePackedTransposedALongM && !usePackedRowMajorBLongN &&
        l1ResidentLayoutSupported && oneOversizedOutputAxis &&
        m % 16 == 0 && n % 16 == 0 &&
        k1 % 32 == 0 && k1 <= COMPACT_AXIS_K_LIMIT && std::min(m, n) >= CUBE_MIN_AXIS &&
        residentMatrixBytes <= L1_CAPACITY_BYTES / 2 && l1ResidentLongTile >= 32;
    const int64_t l1ResidentTilingM = longM ? l1ResidentLongTile : m;
    const int64_t l1ResidentTilingN = longM ? n : l1ResidentLongTile;
    const int64_t outputBytesPerCore = CeilDiv(m * n * static_cast<int64_t>(sizeof(int32_t)), coreNum);
    const bool transposedBLargeN = !transposeX1 && transposeX2 && n > AXIS_API_LIMIT;
    const bool useCompactLongAxis = false && !useL1ResidentLongAxis && oneOversizedOutputAxis && m % 16 == 0 && n % 16 == 0 &&
        std::min(m, n) <= COMPACT_AXIS_SHORT_LIMIT &&
        k1 <= COMPACT_AXIS_K_LIMIT &&
        CeilDiv(std::max(m, n), coreNum) <= AXIS_API_LIMIT &&
        (outputBytesPerCore <= SINGLE_WAVE_OUTPUT_BYTES_PER_CORE_LIMIT || transposedBLargeN ||
            usePackedTransposedALongM || usePackedRowMajorBLongN);
    const bool compactMForTiling = (transposeX1 && m > AXIS_API_LIMIT && !(n > AXIS_API_LIMIT && !transposeX2)) ||
        (useCompactLongAxis && m > AXIS_API_LIMIT);
    const bool compactNForTiling = useCompactLongAxis && n > AXIS_API_LIMIT;
    const bool useVectorLargeM = false;
    const uint64_t compactAxisMAlignment = usePackedTransposedALongM && !transposeX2 && m % 32 == 0 ? 32UL : 16UL;
    const uint64_t compactAxisNAlignment = usePackedRowMajorBLongN &&
        (n % 32 == 0 || (m == 16 && k1 <= 256)) ? 32UL : 16UL;
    const int64_t defaultCompactAxisTilingM = static_cast<int64_t>(AlignUp(
        static_cast<uint64_t>(m > AXIS_API_LIMIT ? CeilDiv(m, coreNum) : m), compactAxisMAlignment));
    const int64_t packedATransposedBPanelTilingM = static_cast<int64_t>(AlignUp(
        static_cast<uint64_t>(m > AXIS_API_LIMIT ? CeilDiv(m, coreNum) : m),
        static_cast<uint64_t>(COMPACT_OUTPUT_PANEL_M)));
    const int64_t packedATransposedBPanelBlocks = CeilDiv(m, packedATransposedBPanelTilingM);
    const bool usePackedATransposedBPanelTiling = usePackedTransposedALongM && transposeX2 &&
        packedATransposedBPanelTilingM <= AXIS_API_LIMIT &&
        packedATransposedBPanelBlocks <= coreNum &&
        packedATransposedBPanelBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
            coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
    const int64_t alignedPackAxisTile = PACK_DMA_SLOT_BYTES / PACK_DMA_ROWS_PER_TILE;
    const int64_t alignedPackMBlocks = CeilDiv(m, alignedPackAxisTile);
    const int64_t alignedPackNBlocks = CeilDiv(n, alignedPackAxisTile);
    const bool useExactPackedATiling = usePackedTransposedALongM && !transposeX2 &&
        m % alignedPackAxisTile == 0 && alignedPackMBlocks <= coreNum &&
        alignedPackMBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
            coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
    const bool useExactPackedBTiling = usePackedRowMajorBLongN &&
        n % alignedPackAxisTile == 0 && alignedPackNBlocks <= coreNum &&
        alignedPackNBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
            coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
    const int64_t compactAxisTilingM = useExactPackedATiling ? alignedPackAxisTile :
        (usePackedATransposedBPanelTiling ? packedATransposedBPanelTilingM : defaultCompactAxisTilingM);
    const int64_t defaultCompactAxisTilingN = static_cast<int64_t>(AlignUp(
        static_cast<uint64_t>(n > AXIS_API_LIMIT ? CeilDiv(n, coreNum) : n), compactAxisNAlignment));
    const int64_t directTransposedBPanelCount = CeilDiv(n, COMPACT_OUTPUT_PANEL_N);
    const int64_t directTransposedBPanelsPerCore = CeilDiv(directTransposedBPanelCount, coreNum);
    const int64_t directTransposedBTile = directTransposedBPanelsPerCore * COMPACT_OUTPUT_PANEL_N;
    const int64_t directTransposedBBlocks = CeilDiv(n, directTransposedBTile);
    const bool useExactDirectTransposedBPanelTiling = useCompactLongAxis && !transposeX1 && transposeX2 &&
        k1 * COMPACT_OUTPUT_PANEL_N <= static_cast<int64_t>(PACKED_B_PER_PANEL_LIMIT) &&
        n % COMPACT_OUTPUT_PANEL_N == 0 && n % directTransposedBTile == 0 &&
        directTransposedBTile <= AXIS_API_LIMIT && directTransposedBBlocks <= coreNum &&
        directTransposedBBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
            coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
    const int64_t compactAxisTilingN = useExactPackedBTiling ? alignedPackAxisTile :
        (useExactDirectTransposedBPanelTiling ? directTransposedBTile : defaultCompactAxisTilingN);
    const int64_t matmulTilingM = useL1ResidentLongAxis ? l1ResidentTilingM :
        (useCompactLongAxis ? compactAxisTilingM :
            (compactMForTiling ? std::min(m, COMPACT_M_TILING_SIZE) : m));
    const int64_t matmulTilingN = useL1ResidentLongAxis ? l1ResidentTilingN :
        (useCompactLongAxis ? compactAxisTilingN :
            (compactNForTiling ? std::min(n, COMPACT_M_TILING_SIZE) : n));
    const bool useSingleColumnAivOnly = !transposeX1 && !transposeX2 && n == 1 &&
        k1 > AXIS_API_LIMIT && aivCoreNum > 0 && m >= aivCoreNum;
    const int64_t schedulingCoreNum = useSingleColumnAivOnly ? aivCoreNum : coreNum;
    const ge::graphStatus matmulTilingStatus = useL1ResidentLongAxis ?
        GetL1ResidentMatmulTiling(context, ascendcPlatform, matmulTilingM, matmulTilingN, k1,
            transposeX1, transposeX2, tiling.matmulTiling) :
        GetMatmulTiling(context, ascendcPlatform, matmulTilingM, matmulTilingN, k1,
            transposeX1, transposeX2, tiling.matmulTiling);
    OP_CHECK_IF(
        matmulTilingStatus != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetMatmulTiling error"),
        return ge::GRAPH_FAILED);
    const bool rowMajorLargeK = !transposeX1 && !transposeX2 &&
        (k1 > AXIS_API_LIMIT || (k1 >= 32768 && n >= COL_TILE && n % COL_TILE == 0));
    const bool transBLargeK = transposeX2 && k1 > 65535;
    const bool transALargeK = transposeX1 && !transposeX2 && k1 > 65535;
    if (rowMajorLargeK && n == 1) {
        tiling.matmulTiling.baseM =
            std::min<int32_t>(tiling.matmulTiling.baseM, SINGLE_COLUMN_VECTOR_BASE_M_CAP);
    }
    if (!useL1ResidentLongAxis && !transposeX1 && !transposeX2 && n > 65535 && k1 <= 1024) {
        const int32_t targetM = (m >= LARGE_N_REUSE_M_TILE && k1 >= 512) ?
            LARGE_N_REUSE_M_TILE : LARGE_N_ROW_MAJOR_M_TILE;
        tiling.matmulTiling.baseM =
            std::min<int32_t>(tiling.matmulTiling.baseM, targetM);
        const int64_t curBaseK = static_cast<int64_t>(tiling.matmulTiling.baseK);
        const int64_t curBaseM = static_cast<int64_t>(tiling.matmulTiling.baseM);
        const int64_t targetN = static_cast<int64_t>(LARGE_N_DIRECT_N_TILE);
        const bool l0bFits =
            curBaseK <= 0 || curBaseK * targetN * 2 <= 64 * 1024;
        const bool l0cFits =
            curBaseM <= 0 || curBaseM * targetN * 4 <= 128 * 1024;
        if (l0bFits && l0cFits) {
            tiling.matmulTiling.baseN =
                std::max<int32_t>(tiling.matmulTiling.baseN, LARGE_N_DIRECT_N_TILE);
        }
    }
    if (!useL1ResidentLongAxis && !useCompactLongAxis && transposeX1 && m > 65535 && k1 <= 1024 && n <= 64 &&
        !useVectorLargeM) {
        const int32_t targetM = transposeX2 ? LARGE_M_SMALL_N_TRANS_B_M_TILE : LARGE_M_SMALL_N_M_TILE;
        const int64_t curBaseK = static_cast<int64_t>(tiling.matmulTiling.baseK);
        const int64_t curBaseN = static_cast<int64_t>(tiling.matmulTiling.baseN);
        const bool l0aFits =
            curBaseK <= 0 || static_cast<int64_t>(targetM) * curBaseK * 2 <= 64 * 1024;
        const bool l0cFits =
            curBaseN <= 0 || static_cast<int64_t>(targetM) * curBaseN * 4 <= 128 * 1024;
        if (l0aFits && l0cFits) {
            tiling.matmulTiling.baseM = std::max<int32_t>(tiling.matmulTiling.baseM, targetM);
        }
    }
    if (!useL1ResidentLongAxis && !useCompactLongAxis && transposeX1 && m > 65535 && k1 <= 1024 && n > 64 &&
        n <= 128) {
        const int64_t curBaseK = static_cast<int64_t>(tiling.matmulTiling.baseK);
        const int64_t curBaseN = static_cast<int64_t>(tiling.matmulTiling.baseN);
        const int64_t targetM = static_cast<int64_t>(LARGE_M_WIDE_N_M_TILE);
        const bool l0aFits =
            curBaseK <= 0 || targetM * curBaseK * 2 <= 64 * 1024;
        const bool l0cFits =
            curBaseN <= 0 || targetM * curBaseN * 4 <= 128 * 1024;
        if (l0aFits && l0cFits) {
            tiling.matmulTiling.baseM = std::max<int32_t>(tiling.matmulTiling.baseM, LARGE_M_WIDE_N_M_TILE);
        }
    }
    int32_t singleCoreM = tiling.matmulTiling.baseM;
    const bool transBOriginalStrideCube = !transposeX1 && transposeX2 && k1 > 65535 &&
        m >= TRANS_B_LARGE_K_N_TILE && n >= TRANS_B_LARGE_K_N_TILE;
    if (transBOriginalStrideCube) {
        const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(TRANS_B_LARGE_K_N_TILE));
        const int64_t mGroups = std::max<int64_t>(1, coreNum / nBlockNum);
        singleCoreM = static_cast<int32_t>(std::min<int64_t>(singleCoreM, CeilDiv(m, mGroups)));
    } else if (rowMajorLargeK) {
        if (m >= ROW_MAJOR_WIDE_M_START && m <= ROW_MAJOR_WIDE_M_LIMIT &&
            n >= ROW_MAJOR_WIDE_N_START) {
            const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(ROW_MAJOR_WIDE_N_TILE));
            const int64_t mGroups = std::max<int64_t>(1, coreNum / nBlockNum);
            singleCoreM = static_cast<int32_t>(std::min<int64_t>(singleCoreM, CeilDiv(m, mGroups)));
        } else if (m >= ROW_MAJOR_TALL_M_START && n > ROW_MAJOR_TALL_N_START &&
            n <= ROW_MAJOR_TALL_N_LIMIT) {
            const int64_t mGroups = std::max<int64_t>(1, coreNum / 2);
            singleCoreM = static_cast<int32_t>(std::min<int64_t>(singleCoreM, CeilDiv(m, mGroups)));
        } else {
            const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(tiling.matmulTiling.baseN));
            singleCoreM = SelectWaveTile(m, nBlockNum, schedulingCoreNum, singleCoreM);
        }
    }
    if (!useL1ResidentLongAxis && transposeX1 && m > 65535 && k1 <= 1024) {
        const int32_t targetSingleM = n <= 32 ? LARGE_M_SMALL_N_SINGLE_M_TILE :
            LARGE_M_WIDE_N_SINGLE_M_TILE;
        singleCoreM = std::max<int32_t>(singleCoreM, targetSingleM);
    }
    tiling.matmulTiling.singleCoreM = singleCoreM;
    int32_t singleCoreN = tiling.matmulTiling.baseN;
    if (transBOriginalStrideCube) {
        singleCoreN = std::min<int32_t>(singleCoreN, TRANS_B_LARGE_K_N_TILE);
    } else if (transBLargeK) {
        const int64_t mBlockNum = CeilDiv(m, static_cast<int64_t>(singleCoreM));
        singleCoreN = SelectWaveTile(n, mBlockNum, coreNum, singleCoreN);
    }
    if (rowMajorLargeK && m >= ROW_MAJOR_WIDE_M_START && m <= ROW_MAJOR_WIDE_M_LIMIT &&
        n >= ROW_MAJOR_WIDE_N_START) {
        singleCoreN = std::min<int32_t>(singleCoreN, ROW_MAJOR_WIDE_N_TILE);
    }
    if (!useL1ResidentLongAxis && !transposeX1 && !transposeX2 && n > 65535 && m >= LARGE_N_REUSE_M_TILE && k1 >= 512 &&
        k1 <= 1024) {
        singleCoreN = std::max<int32_t>(singleCoreN, LARGE_N_REUSE_SINGLE_N_TILE);
    }
    if (useCompactLongAxis) {
        if (m > AXIS_API_LIMIT) {
            singleCoreM = static_cast<int32_t>(compactAxisTilingM);
            singleCoreN = static_cast<int32_t>(AlignUp(static_cast<uint64_t>(n), 16UL));
        } else {
            singleCoreM = static_cast<int32_t>(AlignUp(static_cast<uint64_t>(m), 16UL));
            singleCoreN = static_cast<int32_t>(compactAxisTilingN);
        }
    }
    if (useL1ResidentLongAxis) {
        singleCoreM = static_cast<int32_t>(l1ResidentTilingM);
        singleCoreN = static_cast<int32_t>(l1ResidentTilingN);
    }
    tiling.matmulTiling.singleCoreN = singleCoreN;
    tiling.matmulTiling.singleCoreM = singleCoreM;
    if (useCompactLongAxis) {
        const int64_t compactMBlocks = CeilDiv(m, static_cast<int64_t>(singleCoreM));
        const int64_t compactNBlocks = CeilDiv(n, static_cast<int64_t>(singleCoreN));
        const int64_t compactTaskBlocks = compactMBlocks * compactNBlocks;
        OP_CHECK_IF(
            compactTaskBlocks > coreNum,
            OP_LOGE(context, "compact long-axis tiling exceeds physical core count"),
            return ge::GRAPH_FAILED);
        tiling.matmulTiling.M = static_cast<int32_t>(compactMBlocks * singleCoreM);
        tiling.matmulTiling.N = static_cast<int32_t>(compactNBlocks * singleCoreN);
        tiling.matmulTiling.Ka = static_cast<int32_t>(k1);
        tiling.matmulTiling.Kb = static_cast<int32_t>(k1);
        tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(compactTaskBlocks);
    }

    const int64_t shortAxis = std::min(m, n);
    const int64_t longAxis = std::max(m, n);

    const bool paddedRowMajorSplit = rowMajorLargeK &&
        m >= CUBE_MIN_AXIS && m <= MAX_SKEWED_OUTPUT_TILE &&
        n >= COL_TILE && n <= MAX_SKEWED_OUTPUT_TILE &&
        n % DATA_COPY_BLOCK_BYTES != 0 && (m <= 128 || n <= 128) &&
        m * n * static_cast<int64_t>(sizeof(int32_t)) <= SPLIT_K_L0C_CAPACITY_BYTES &&
        k1 >= 32768 && k1 <= AXIS_API_LIMIT;

    bool useSplitKLargeK = false;
    bool usePackedASplitK = false;
    const bool splitKOutputSupported = rowMajorLargeK ?
        (m > 0 && n > 0 && n % COL_TILE == 0) :
        (m >= CUBE_MIN_AXIS && n >= CUBE_MIN_AXIS);
    if ((rowMajorLargeK || transBLargeK || transALargeK) &&
        splitKOutputSupported && m <= 65535 && n <= 65535) {
        const int64_t normalMBlocks = CeilDiv(m, static_cast<int64_t>(singleCoreM));
        const int64_t normalNBlocks = CeilDiv(n, static_cast<int64_t>(singleCoreN));
        const int64_t normalOutputBlocks = normalMBlocks * normalNBlocks;
        const int64_t minimumKSplits = CeilDiv(k1, LARGE_K_CHUNK_LIMIT);
        const int64_t splitNBlocks = CeilDiv(n, static_cast<int64_t>(tiling.matmulTiling.baseN));
        const bool skewedOutput = longAxis >= shortAxis * SKEWED_ASPECT_RATIO;
        const bool l0cResidentOutput = m * n * static_cast<int64_t>(sizeof(int32_t)) <=
            SPLIT_K_L0C_CAPACITY_BYTES;
        const bool searchKDominantSplit = skewedOutput || l0cResidentOutput;
        const int64_t outputPartialBytes = m * n * static_cast<int64_t>(sizeof(int32_t));
        const int64_t reducedSplitKTaskBudget = std::max<int64_t>(
            1, coreNum * REDUCED_SPLIT_K_CORE_UTIL_NUM / REDUCED_SPLIT_K_CORE_UTIL_DEN);
        const bool reduceTransASyncFanout = transALargeK && l0cResidentOutput &&
            outputPartialBytes <= SPLIT_K_L0C_CAPACITY_BYTES / 8;
        const bool reducePackedAPanelFanout = rowMajorLargeK &&
            m >= CUBE_MIN_AXIS && n >= CUBE_MIN_AXIS && l0cResidentOutput &&
            outputPartialBytes <= SPLIT_K_L0C_CAPACITY_BYTES / 2 &&
            CeilDiv(k1, reducedSplitKTaskBudget) <= SPLIT_K_MTE2_K_TARGET;
        const bool reducePackedBPanelFanout = transposeX1 && transposeX2 && l0cResidentOutput &&
            outputPartialBytes <= SPLIT_K_L0C_CAPACITY_BYTES / 4;
        const bool reduceSyncFanout = reduceTransASyncFanout ||
            reducePackedAPanelFanout || reducePackedBPanelFanout;
        const int64_t maxTaskBlocks = reduceSyncFanout ?
            reducedSplitKTaskBudget :
            coreNum;
        const int64_t maximumKSplits = searchKDominantSplit ? maxTaskBlocks : minimumKSplits;
        int64_t selectedKSplits = 0;
        int64_t selectedSingleM = 0;
        int64_t selectedSingleN = 0;
        int64_t selectedTaskBlocks = 0;
        int64_t selectedInputWork = LLONG_MAX;
        if (searchKDominantSplit) {
            const int64_t maxSingleM = MAX_SKEWED_OUTPUT_TILE;
            const int64_t maxSingleN = MAX_SKEWED_OUTPUT_TILE;
            for (int64_t kSplits = minimumKSplits; kSplits <= maximumKSplits; ++kSplits) {
                const int64_t maxOutputBlocks = maxTaskBlocks / kSplits;
                for (int64_t mBlockBudget = 1; mBlockBudget <= maxOutputBlocks; ++mBlockBudget) {
                    const int64_t candidateSingleM = static_cast<int64_t>(AlignUp(
                        static_cast<uint64_t>(CeilDiv(m, mBlockBudget)), 16UL));
                    if (candidateSingleM > maxSingleM) {
                        continue;
                    }
                    const int64_t candidateMBlocks = CeilDiv(m, candidateSingleM);
                    for (int64_t nBlockBudget = 1; nBlockBudget <= maxOutputBlocks; ++nBlockBudget) {
                        const int64_t candidateSingleN = static_cast<int64_t>(AlignUp(
                            static_cast<uint64_t>(CeilDiv(n, nBlockBudget)), 16UL));
                        if (candidateSingleN > maxSingleN) {
                            continue;
                        }
                        const int64_t candidateNBlocks = CeilDiv(n, candidateSingleN);
                        const int64_t candidateOutputBlocks = candidateMBlocks * candidateNBlocks;
                        const int64_t candidateTaskBlocks = candidateOutputBlocks * kSplits;
                        if (candidateTaskBlocks > maxTaskBlocks || candidateTaskBlocks * 5 < coreNum * 4) {
                            continue;
                        }
                        const int64_t candidateKTile = static_cast<int64_t>(AlignUp(
                            static_cast<uint64_t>(CeilDiv(k1, kSplits)), 32UL));
                        if (candidateSingleM * candidateSingleN * 4 > 128 * 1024) {
                            continue;
                        }
                        if (rowMajorLargeK && m >= CUBE_MIN_AXIS && n >= CUBE_MIN_AXIS &&
                            minimumKSplits >= 2) {
                            const int64_t packedKTile = static_cast<int64_t>(AlignUp(
                                static_cast<uint64_t>(CeilDiv(k1, kSplits)), PACKED_A_K_STRIDE_ALIGN));
                            if (packedKTile > 0) {
                                const int64_t packedKBlocks = CeilDiv(k1, packedKTile);
                                const int64_t packedKTail = k1 - (packedKBlocks - 1) * packedKTile;
                                if (packedKTail * 2 < packedKTile) {
                                    continue;
                                }
                            }
                        }
                        const int64_t candidateInputWork =
                            (candidateSingleM + candidateSingleN) * candidateKTile;
                        if (candidateInputWork < selectedInputWork ||
                            (candidateInputWork == selectedInputWork && candidateTaskBlocks > selectedTaskBlocks)) {
                            selectedKSplits = kSplits;
                            selectedSingleM = candidateSingleM;
                            selectedSingleN = candidateSingleN;
                            selectedTaskBlocks = candidateTaskBlocks;
                            selectedInputWork = candidateInputWork;
                        }
                    }
                }
            }
        } else {
            const int64_t maxOutputBlocks = coreNum / minimumKSplits;
            if (maxOutputBlocks >= splitNBlocks) {
                const int64_t mBlockBudget = maxOutputBlocks / splitNBlocks;
                const int64_t candidateSingleM = static_cast<int64_t>(AlignUp(
                    static_cast<uint64_t>(CeilDiv(m, mBlockBudget)), 16UL));
                const int64_t candidateOutputBlocks = CeilDiv(m, candidateSingleM) * splitNBlocks;
                const int64_t candidateTaskBlocks = candidateOutputBlocks * minimumKSplits;
                if (candidateSingleM <= tiling.matmulTiling.baseM && candidateTaskBlocks <= coreNum) {
                    selectedKSplits = minimumKSplits;
                    selectedSingleM = candidateSingleM;
                    selectedSingleN = tiling.matmulTiling.baseN;
                    selectedTaskBlocks = candidateTaskBlocks;
                }
            }
        }
        const bool improvesWaveCount = selectedTaskBlocks * 2 >= normalOutputBlocks * 3;
        const bool improvesSkewedReuse = skewedOutput && selectedTaskBlocks * 5 >= coreNum * 4;
        const bool improvesResidentOutputReuse = l0cResidentOutput &&
            CeilDiv(k1, coreNum) <= SPLIT_K_MTE2_K_TARGET && selectedTaskBlocks * 5 >= coreNum * 4;
        const bool improvesTransposeStrideReuse = transposeX2 && l0cResidentOutput &&
            selectedTaskBlocks * 5 >= coreNum * 4;
        const bool packedASplitRemovesOriginalStride = !transposeX1 &&
            (k1 > AXIS_API_LIMIT || rowMajorLargeK) &&
            (minimumKSplits >= 2 || paddedRowMajorSplit) &&
            m >= CUBE_MIN_AXIS && (n >= CUBE_MIN_AXIS || paddedRowMajorSplit) &&
            selectedTaskBlocks * 5 >= coreNum * 4;
        if (selectedKSplits > 1 &&
            (packedASplitRemovesOriginalStride || improvesWaveCount || improvesSkewedReuse || improvesResidentOutputReuse ||
                improvesTransposeStrideReuse)) {
            const bool selectedUsesPackedA = packedASplitRemovesOriginalStride;
            const uint64_t singleKAlign = selectedUsesPackedA ? PACKED_A_K_STRIDE_ALIGN : 32UL;
            const int64_t selectedSingleK = static_cast<int64_t>(AlignUp(
                static_cast<uint64_t>(CeilDiv(k1, selectedKSplits)), singleKAlign));
            const int64_t actualSingleM = std::min(selectedSingleM, m);
            const int64_t actualSingleN = std::min(selectedSingleN, n);
            AscendC::tiling::TCubeTiling splitTiling;
            ge::graphStatus splitStatus = GetMatmulTiling(context, ascendcPlatform, actualSingleM,
                actualSingleN, selectedSingleK, transposeX1, transposeX2, splitTiling);
            OP_CHECK_IF(
                splitStatus != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Get split-K matmul tiling error"),
                return ge::GRAPH_FAILED);
            const bool apiOutputFits = actualSingleM <= splitTiling.baseM &&
                actualSingleN <= splitTiling.baseN;
            const bool handPackedOutputFits = selectedUsesPackedA &&
                actualSingleM == m && actualSingleN == n && m <= 256 && n <= 256 &&
                selectedSingleK % 32 == 0 && selectedSingleK <= AXIS_API_LIMIT &&
                ((n % 32 != 0 && (m <= 128 || n <= 128)) ||
                 (m <= 256 && n <= 128 && m % CUBE_MIN_AXIS == 0 && n % DATA_COPY_BLOCK_BYTES == 0));
            if (apiOutputFits || handPackedOutputFits) {
            tiling.matmulTiling = splitTiling;
            singleCoreM = static_cast<int32_t>(actualSingleM);
            singleCoreN = static_cast<int32_t>(actualSingleN);
            tiling.matmulTiling.singleCoreM = singleCoreM;
            tiling.matmulTiling.singleCoreN = singleCoreN;
            tiling.matmulTiling.singleCoreK = static_cast<int32_t>(selectedSingleK);
            useSplitKLargeK = true;
            usePackedASplitK = selectedUsesPackedA;
            }
        }
    }

    const int64_t mBlockNum = CeilDiv(m, static_cast<int64_t>(tiling.matmulTiling.singleCoreM));
    const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(tiling.matmulTiling.singleCoreN));
    const int64_t kBlockNum = useSplitKLargeK ?
        CeilDiv(k1, static_cast<int64_t>(tiling.matmulTiling.singleCoreK)) : 1;
    const int64_t taskBlockNum = std::max<int64_t>(1, mBlockNum * nBlockNum * kBlockNum);
    const uint32_t blockDim = static_cast<uint32_t>(std::min(schedulingCoreNum, taskBlockNum));
    const uint64_t packedBBytesPerBlock =
        static_cast<uint64_t>(singleCoreN) * static_cast<uint64_t>(k1);
    const bool usePackedBPanelRing = useCompactLongAxis && usePackedRowMajorBLongN &&
        !transposeX1 && !transposeX2 &&
        m % 16 == 0 && n % DATA_COPY_BLOCK_BYTES == 0 && k1 % DATA_COPY_BLOCK_BYTES == 0 &&
        m <= COMPACT_AXIS_SHORT_LIMIT && k1 <= COMPACT_AXIS_K_LIMIT &&
        singleCoreN % DATA_COPY_BLOCK_BYTES == 0 &&
        n / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS &&
        static_cast<uint64_t>(n) * static_cast<uint64_t>(k1) <= PACKED_LONG_AXIS_INPUT_LIMIT &&
        static_cast<int64_t>(blockDim) * MIN_PACKED_AXIS_CORE_UTIL_DEN <=
            PHYSICAL_AIC_CORE_NUM * MIN_PACKED_AXIS_CORE_UTIL_NUM &&
        singleCoreN >= 3 * ALIGNED_PACK_B_OUTPUT_PANEL_N &&
        singleCoreN % ALIGNED_PACK_B_OUTPUT_PANEL_N == 0 &&
        n % static_cast<int64_t>(singleCoreN) == 0 &&
        packedBBytesPerBlock >= 4UL * 1024UL * 1024UL;
    const bool useNarrowPaddedTransASplitK = useSplitKLargeK && transposeX1 && !transposeX2 &&
        !usePackedASplitK && mBlockNum == 1 && nBlockNum == 1 &&
        taskBlockNum == kBlockNum && static_cast<int64_t>(blockDim) == kBlockNum &&
        (m == NARROW_PAD_INPUT_MIN_BYTES || n == NARROW_PAD_INPUT_MIN_BYTES);
    const bool useAlignedFirstPartialTransASplitK = useSplitKLargeK && transposeX1 && !transposeX2 &&
        !usePackedASplitK && mBlockNum == 1 && nBlockNum == 1 &&
        m % CUBE_MIN_AXIS == 0 && n % CUBE_MIN_AXIS == 0 &&
        tiling.matmulTiling.singleCoreK <= FIRST_PARTIAL_K_TILE_LIMIT;
    tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(blockDim);
    const uint64_t alignedTransposedBN = AlignUp(static_cast<uint64_t>(n), 32UL);
    const bool padTransposedBPanelN = useSplitKLargeK && transposeX1 && transposeX2 &&
        n == singleCoreN && n % 16 == 0 && n % DATA_COPY_BLOCK_BYTES != 0 && n <= 256 &&
        static_cast<uint64_t>(kBlockNum) * alignedTransposedBN *
            static_cast<uint64_t>(tiling.matmulTiling.singleCoreK) <= PACKED_B_WORKSPACE_LIMIT;
    const uint64_t packedBPanelN = padTransposedBPanelN ? alignedTransposedBN :
        static_cast<uint64_t>(tiling.matmulTiling.singleCoreN);
    const uint64_t packedBPanelWorkspace = useSplitKLargeK && transposeX1 && transposeX2 ? AlignUp(
        packedBPanelN *
            static_cast<uint64_t>(tiling.matmulTiling.singleCoreK),
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t packedBPanelCount = useSplitKLargeK ?
        static_cast<uint64_t>(nBlockNum) * static_cast<uint64_t>(kBlockNum) : 0UL;
    const bool packedBWorkspaceFits = packedBPanelWorkspace > 0 &&
        packedBPanelWorkspace <= PACKED_B_PER_PANEL_LIMIT &&
        packedBPanelCount <= PACKED_B_WORKSPACE_LIMIT / packedBPanelWorkspace;
    const uint64_t packedBWorkspace = packedBWorkspaceFits ?
        packedBPanelWorkspace * packedBPanelCount : 0UL;
    const bool usePackedBSplitK = packedBWorkspaceFits && transposeX1 && transposeX2 &&
        taskBlockNum <= coreNum && packedBWorkspace <= PACKED_B_WORKSPACE_LIMIT;
    const uint64_t matmulWorkspacePerCore = AlignUp(
        static_cast<uint64_t>(std::max(tiling.matmulTiling.singleCoreM, tiling.matmulTiling.baseM)) *
            static_cast<uint64_t>(std::max(tiling.matmulTiling.singleCoreN, tiling.matmulTiling.baseN)) *
            sizeof(int32_t),
        32UL);
    const uint64_t aCompactWorkspacePerCore =
        AlignUp(AlignUp(static_cast<uint64_t>(tiling.matmulTiling.baseM), 32UL) * A_COMPACT_K_STEP *
            sizeof(int8_t), 32UL);
    const uint64_t cWorkspacePerCore = matmulWorkspacePerCore;
    const uint64_t workspacePerCore = matmulWorkspacePerCore + cWorkspacePerCore + aCompactWorkspacePerCore;
    const uint64_t normalUserWorkspace =
        workspacePerCore * static_cast<uint64_t>(std::max(1, tiling.matmulTiling.usedCoreNum));
    const uint64_t packedAWorkspace = usePackedASplitK ? AlignUp(
        static_cast<uint64_t>(m) * static_cast<uint64_t>(kBlockNum) *
            static_cast<uint64_t>(tiling.matmulTiling.singleCoreK),
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t paddedRowMajorBStride = n <= 64 ? 64UL : (n <= 128 ? 128UL : 256UL);
    const bool usePaddedRowMajorB = usePackedASplitK && !transposeX2 &&
        n % DATA_COPY_BLOCK_BYTES != 0 && n <= MAX_SKEWED_OUTPUT_TILE &&
        n == tiling.matmulTiling.singleCoreN &&
        static_cast<uint64_t>(k1) * paddedRowMajorBStride <= PACKED_B_WORKSPACE_LIMIT;
    const uint64_t splitKOutputStride = usePaddedRowMajorB ? paddedRowMajorBStride :
        (usePackedBSplitK && padTransposedBPanelN ? alignedTransposedBN : static_cast<uint64_t>(n));
    const uint64_t splitKOutputWorkspace = useSplitKLargeK ? AlignUp(
        static_cast<uint64_t>(m) * splitKOutputStride * sizeof(int32_t) + 32UL,
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t paddedRowMajorBWorkspace = usePaddedRowMajorB ? AlignUp(
        static_cast<uint64_t>(kBlockNum) * static_cast<uint64_t>(tiling.matmulTiling.singleCoreK) *
            paddedRowMajorBStride, PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t transposedBKSplitBytes = AlignUp(
        static_cast<uint64_t>(n) * static_cast<uint64_t>(kBlockNum) *
            static_cast<uint64_t>(tiling.matmulTiling.singleCoreK), PACKED_WORKSPACE_ALIGN);
    const bool useTransposedBKSplit = usePackedASplitK && transposeX2 &&
        k1 % DATA_COPY_BLOCK_BYTES != 0 && n <= MAX_SKEWED_OUTPUT_TILE &&
        transposedBKSplitBytes <= PACKED_B_WORKSPACE_LIMIT;
    const uint64_t transposedBKSplitWorkspace = useTransposedBKSplit ? transposedBKSplitBytes : 0UL;
    const uint64_t narrowPaddedInputRows = useNarrowPaddedTransASplitK ?
        static_cast<uint64_t>((m == NARROW_PAD_INPUT_MIN_BYTES ? NARROW_PAD_INPUT_ROW_BYTES : 0) +
            (n == NARROW_PAD_INPUT_MIN_BYTES ? NARROW_PAD_INPUT_ROW_BYTES : 0)) : 0UL;
    const uint64_t narrowPaddedInputWorkspace = useNarrowPaddedTransASplitK ? AlignUp(
        static_cast<uint64_t>(kBlockNum) * static_cast<uint64_t>(tiling.matmulTiling.singleCoreK) *
            narrowPaddedInputRows,
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t compactAxisMBlocks = useCompactLongAxis ?
        static_cast<uint64_t>(CeilDiv(m, static_cast<int64_t>(singleCoreM))) : 0UL;
    const uint64_t compactAxisNBlocks = useCompactLongAxis ?
        static_cast<uint64_t>(CeilDiv(n, static_cast<int64_t>(singleCoreN))) : 0UL;
    const bool useFullPackedAPanelPipeline = useCompactLongAxis && usePackedTransposedALongM &&
        transposeX1 && !transposeX2 && nBlockNum == 1 &&
        m % static_cast<int64_t>(singleCoreM) == 0 &&
        singleCoreM >= 8 * ALIGNED_PACK_A_OUTPUT_PANEL_M &&
        singleCoreM <= 30 * ALIGNED_PACK_A_OUTPUT_PANEL_M && singleCoreN <= 256 &&
        static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(singleCoreN) *
            sizeof(int32_t) >= 1024UL * 1024UL &&
        static_cast<uint64_t>(k1) * ALIGNED_PACK_A_OUTPUT_PANEL_M >= 4UL * 64UL * 1024UL &&
        singleCoreM % ALIGNED_PACK_A_OUTPUT_PANEL_M == 0 &&
        m % DATA_COPY_BLOCK_BYTES == 0 && singleCoreM % DATA_COPY_BLOCK_BYTES == 0 &&
        m / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS &&
        static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(k1) >= 4UL * 1024UL * 1024UL;
    const bool useFullPackedATransposedBPanelPipeline = useCompactLongAxis &&
        usePackedTransposedALongM && transposeX1 && transposeX2 && nBlockNum == 1 &&
        singleCoreM >= 4 * COMPACT_OUTPUT_PANEL_M &&
        singleCoreM % COMPACT_OUTPUT_PANEL_M == 0 &&
        m % COMPACT_OUTPUT_PANEL_M == 0 &&
        compactAxisMBlocks <= static_cast<uint64_t>(coreNum) &&
        compactAxisMBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
            static_cast<uint64_t>(coreNum) * MIN_PACKED_AXIS_CORE_UTIL_NUM &&
        n == static_cast<int64_t>(singleCoreN) && n <= 128 && n % 16 == 0 &&
        static_cast<uint64_t>(CeilDiv(COMPACT_OUTPUT_PANEL_M, C_PANEL_PREFETCH_AIV_COUNT)) *
                static_cast<uint64_t>(n) * sizeof(int32_t) == C_PANEL_PREFETCH_PRIMARY_BYTES &&
        m % DATA_COPY_BLOCK_BYTES == 0 && singleCoreM % DATA_COPY_BLOCK_BYTES == 0 &&
        m / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS &&
        static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(k1) >= 2UL * 1024UL * 1024UL;
    const uint64_t compactAxisPackedAStride = useFullPackedAPanelPipeline ?
        static_cast<uint64_t>(PACKED_A_PIPELINE_SLOTS * ALIGNED_PACK_A_OUTPUT_PANEL_M) :
        (useFullPackedATransposedBPanelPipeline ?
            static_cast<uint64_t>(PACKED_A_PIPELINE_SLOTS * COMPACT_OUTPUT_PANEL_M) :
            static_cast<uint64_t>(singleCoreM));
    const uint64_t compactAxisPackedAWorkspace = useCompactLongAxis && transposeX1 && m > AXIS_API_LIMIT ? AlignUp(
        compactAxisMBlocks * compactAxisPackedAStride * static_cast<uint64_t>(k1),
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t compactAxisPackedBStride = usePackedBPanelRing ?
        static_cast<uint64_t>(PACKED_B_PANEL_RING_SLOTS * ALIGNED_PACK_B_OUTPUT_PANEL_N) :
        static_cast<uint64_t>(singleCoreN);
    const uint64_t compactAxisPackedBWorkspace = useCompactLongAxis && !transposeX2 && n > AXIS_API_LIMIT ? AlignUp(
        compactAxisNBlocks * compactAxisPackedBStride * static_cast<uint64_t>(k1),
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t compactAxisOutputStrideM = useFullPackedATransposedBPanelPipeline ?
        static_cast<uint64_t>(2 * COMPACT_OUTPUT_PANEL_M) : static_cast<uint64_t>(singleCoreM);
    const uint64_t compactAxisOutputWorkspace = useCompactLongAxis ? AlignUp(
        compactAxisMBlocks * compactAxisNBlocks * compactAxisOutputStrideM *
            static_cast<uint64_t>(singleCoreN) * sizeof(int32_t),
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t compactAxisWorkspace = compactAxisPackedAWorkspace + compactAxisPackedBWorkspace +
        compactAxisOutputWorkspace;
    const uint64_t l1ResidentOutputWorkspace = useL1ResidentLongAxis ? AlignUp(
        static_cast<uint64_t>(mBlockNum) * static_cast<uint64_t>(nBlockNum) *
            static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(singleCoreN) * sizeof(int32_t),
        PACKED_WORKSPACE_ALIGN) : 0UL;
    const uint64_t splitKWorkspace = packedAWorkspace + narrowPaddedInputWorkspace + splitKOutputWorkspace +
        (usePackedBSplitK ? packedBWorkspace : 0UL) + paddedRowMajorBWorkspace + transposedBKSplitWorkspace;
    const uint64_t userWorkspace = std::max(normalUserWorkspace,
        std::max(splitKWorkspace, std::max(compactAxisWorkspace, l1ResidentOutputWorkspace)));
    const size_t workspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize() + userWorkspace);
    const bool useAlignedPackedATransfer = useCompactLongAxis && usePackedTransposedALongM &&
        transposeX1 && !transposeX2 && m % DATA_COPY_BLOCK_BYTES == 0 &&
        singleCoreM % DATA_COPY_BLOCK_BYTES == 0 &&
        m / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS;
    const bool useAlignedPackedBTransfer = useCompactLongAxis && usePackedRowMajorBLongN &&
        !transposeX1 && !transposeX2 && n % DATA_COPY_BLOCK_BYTES == 0 &&
        singleCoreN % DATA_COPY_BLOCK_BYTES == 0 &&
        n / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS;
    const bool useCompactLongAxisStaticBase = useCompactLongAxis && !transposeX1 && transposeX2 &&
        tiling.matmulTiling.baseM == 64 && tiling.matmulTiling.baseN == 256 &&
        tiling.matmulTiling.baseK == 128;

    tiling.totalNum = totalNum;
    tiling.blockFactor = CeilDiv(totalNum, static_cast<int64_t>(std::max<uint32_t>(1, blockDim)));
    tiling.ubFactor = COL_TILE;
    tiling.m = m;
    tiling.n = n;
    tiling.k = k1;
    tiling.x1Dim0 = x1Dim0;
    tiling.x1Dim1 = x1Dim1;
    tiling.x2Dim0 = x2Dim0;
    tiling.x2Dim1 = x2Dim1;
    tiling.scaleLen = scaleLen;
    tiling.transposeX1 = transposeX1 ? 1 : 0;
    tiling.transposeX2 = transposeX2 ? 1 : 0;
    tiling.nTileNum = nTileNum;
    tiling.colTile = COL_TILE;
    tiling.workspacePerCore = workspacePerCore;

    QuantBatchMatMulV3TilingData* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
    *outputTiling = tiling;

    OP_CHECK_IF(
        SetWorkspaceSize(context, workspaceSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(
        SelectTilingKey(useVectorLargeM, useSplitKLargeK, usePackedASplitK,
            useCompactLongAxis, useAlignedPackedBTransfer,
            useL1ResidentLongAxis, useSingleColumnAivOnly));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantBatchMatMulV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantBatchMatMulV3CompileInfo {};

IMPL_OP_OPTILING(QuantBatchMatMulV3)
    .Tiling(QuantBatchMatMulV3TilingFunc)
    .TilingParse<QuantBatchMatMulV3CompileInfo>(TilingParseForQuantBatchMatMulV3);

} // namespace optiling
