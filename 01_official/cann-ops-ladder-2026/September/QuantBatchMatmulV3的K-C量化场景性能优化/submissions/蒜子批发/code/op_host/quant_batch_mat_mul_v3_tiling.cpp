/*!
 * \file quant_batch_mat_mul_v3_tiling.cpp
 * \brief QuantBatchMatMulV3 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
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
constexpr uint32_t DMA_BLOCK_BYTES = 32U;
constexpr uint32_t K_SPLIT_MIN_ALIGN = 256U;
constexpr uint32_t K_SPLIT_MAX_ALIGN = 512U;
constexpr uint32_t K_SPLIT_FINE_ALIGN = 128U;
constexpr uint32_t K_SPLIT_TAIL_ALIGN = 32U;
constexpr uint32_t TRANSPOSE_COLUMN_CAPACITY = CUBE_ALIGN;
constexpr uint32_t TRANSPOSE_TILE_K = 2048U;
constexpr uint32_t MIN_COMPUTE_TO_TRAFFIC_RATIO = 3U;
constexpr uint32_t UB_BUDGET_NUMERATOR = 7U;
constexpr uint32_t UB_BUDGET_DENOMINATOR = 8U;
constexpr uint32_t STREAM_K_L1_WAVES_PER_CORE = 4U;
constexpr uint32_t BALANCED_TRAFFIC_NUMERATOR = 3U;
constexpr uint32_t BALANCED_TRAFFIC_DENOMINATOR = 2U;
constexpr uint32_t MIN_STREAM_K_BYTES_PER_CORE = 6U * 1024U;
constexpr uint32_t MIN_TAIL_SPLIT_L1_WAVES = 2U;
constexpr uint32_t DIRECT_MIN_MACS_PER_INPUT_BYTE = MIN_COMPUTE_TO_TRAFFIC_RATIO * CUBE_ALIGN;
constexpr uint32_t DIRECT_INPUT_TRAFFIC_IMBALANCE = 4U;

struct PlatformInfo {
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint64_t l0cSize = 0;
    uint64_t systemWorkspaceSize = 0;
    uint32_t coreNum = 0;
    uint32_t vectorCoreNum = 0;
};

static inline uint32_t CeilDivU32(uint32_t value, uint32_t factor)
{
    return (value + factor - 1U) / factor;
}

static inline uint32_t AlignUpU32(uint32_t value, uint32_t alignment)
{
    return CeilDivU32(value, alignment) * alignment;
}

static uint32_t MaxAlignedSplitK(uint32_t k, uint32_t coreCount,
                                 uint32_t alignment)
{
    if (coreCount == 0U) {
        return k;
    }
    uint32_t maximum = 0U;
    for (uint32_t core = 0U; core < coreCount; ++core) {
        const uint32_t start = static_cast<uint32_t>(
            (static_cast<uint64_t>(k) * core / coreCount) /
            alignment * alignment);
        const uint32_t end = core + 1U == coreCount ? k :
            static_cast<uint32_t>(
                (static_cast<uint64_t>(k) * (core + 1U) /
                 coreCount) / alignment * alignment);
        maximum = std::max(maximum, AlignUpU32(end - start, alignment));
    }
    return maximum;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, PlatformInfo& info)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    info.coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAic());
    info.vectorCoreNum =
        static_cast<uint32_t>(ascendcPlatform.GetCoreNumAiv());
    if (info.coreNum == 0U) {
        info.coreNum = info.vectorCoreNum;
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

static void SelectTileShape(uint32_t m, uint32_t n, uint64_t ubSize, uint64_t l0cSize,
                            uint32_t& tileM, uint32_t& tileN)
{
    constexpr uint64_t kBytesPerElement = sizeof(int32_t) * 2U + sizeof(float) + sizeof(uint16_t);
    const uint64_t maxTileElements = ubSize / (kBytesPerElement * 2U);
    tileM = m;
    tileN = n;

    while (static_cast<uint64_t>(tileM) * tileN > maxTileElements) {
        const bool canShrinkM = tileM > CUBE_ALIGN;
        const bool canShrinkN = tileN > CUBE_ALIGN;
        if (!canShrinkM && !canShrinkN) {
            break;
        }
        if (canShrinkN && (!canShrinkM || tileN >= tileM)) {
            tileN = (tileN + 1U) / 2U;
        } else {
            tileM = (tileM + 1U) / 2U;
        }
    }

    const uint64_t maxStreamTileElements = l0cSize / (sizeof(int32_t) * 2U);
    if (tileN < n && static_cast<uint64_t>(tileM) * n <= maxStreamTileElements) {
        tileN = n;
    }
    const uint64_t fullOutputElements = static_cast<uint64_t>(m) * n;
    const uint32_t minOutputDim = m < n ? m : n;
    const bool favorFullNarrowTile = minOutputDim < 4U * CUBE_ALIGN;
    const bool favorFullSquareTile = m == n;
    const bool favorSmallWideTile = n > m;
    const bool favorModeratelyTallTile =
        m > n && m < 2U * n && minOutputDim >= 4U * CUBE_ALIGN;
    if (fullOutputElements <= maxStreamTileElements &&
        (favorFullNarrowTile || favorFullSquareTile || favorSmallWideTile ||
         favorModeratelyTallTile)) {
        tileM = m;
        tileN = n;
    }

    // Matmul's INT8 Cube path is physically 16-column aligned.  Keep the
    // logical N tail unchanged, but do not ask the tiler to build an N=1/8
    // tile: that produces a severely under-utilized configuration for the
    // skinny-N shapes in this problem.
    if (tileN < CUBE_ALIGN) {
        tileN = CUBE_ALIGN;
    }
}

static uint32_t LargestPowerOfTwo(uint32_t value)
{
    uint32_t result = 1U;
    while (result <= value / 2U) {
        result *= 2U;
    }
    return result;
}

static bool CanUseScalarColumnTranspose(const QuantBatchMatMulV3TilingData& tiling, bool scaleIsScalar,
                                        const PlatformInfo& platform)
{
    const uint64_t outputElements = tiling.m;
    const uint64_t requiredUbBytes = outputElements *
        (sizeof(int32_t) + 2U * sizeof(int32_t) + sizeof(uint16_t) + sizeof(float));
    const bool fitsUb = requiredUbBytes * UB_BUDGET_DENOMINATOR <=
                        platform.ubSize * UB_BUDGET_NUMERATOR;
    const bool dmaAligned = outputElements * sizeof(float) % DMA_BLOCK_BYTES == 0U &&
                            outputElements * sizeof(uint16_t) % DMA_BLOCK_BYTES == 0U;
    const uint32_t requiredCoreNum = CeilDivU32(tiling.k, TRANSPOSE_TILE_K);
    const uint32_t alignedKPerCore = AlignUpU32(CeilDivU32(tiling.k, requiredCoreNum), K_SPLIT_MIN_ALIGN);
    const bool splitFitsPerCore = requiredCoreNum <= platform.coreNum && alignedKPerCore <= TRANSPOSE_TILE_K;
    return scaleIsScalar && tiling.n == 1U && tiling.m > CUBE_ALIGN &&
           tiling.m % CUBE_ALIGN == 0U && tiling.k % K_SPLIT_MIN_ALIGN == 0U &&
           fitsUb && dmaAligned && splitFitsPerCore;
}

static bool CanUseNarrowTranspose(const QuantBatchMatMulV3TilingData& tiling, bool scaleIsScalar,
                                  const PlatformInfo& platform)
{
    const uint64_t outputElements = static_cast<uint64_t>(tiling.m) * tiling.n;
    const uint64_t transposeInputBytes = static_cast<uint64_t>(TRANSPOSE_TILE_K) * DMA_BLOCK_BYTES;
    const uint64_t transposeOutputBytes = static_cast<uint64_t>(TRANSPOSE_TILE_K) *
                                          TRANSPOSE_COLUMN_CAPACITY * sizeof(int8_t);
    const uint64_t outputWorkBytes = outputElements *
                                     (sizeof(uint32_t) + sizeof(int32_t) + sizeof(float) + sizeof(uint16_t));
    const uint64_t pertokenBytes = static_cast<uint64_t>(tiling.m) * sizeof(float);
    const uint64_t requiredUbBytes = transposeInputBytes + transposeOutputBytes +
                                     outputWorkBytes + pertokenBytes;
    const bool fitsUb = requiredUbBytes * UB_BUDGET_DENOMINATOR <=
                        platform.ubSize * UB_BUDGET_NUMERATOR;

    const uint32_t rowBytes = tiling.n * sizeof(int8_t);
    const uint32_t paddedRowBytes = AlignUpU32(rowBytes, DMA_BLOCK_BYTES);
    const bool improvesContinuity = rowBytes < DMA_BLOCK_BYTES && paddedRowBytes >= 2U * rowBytes;
    const bool dmaAligned = pertokenBytes % DMA_BLOCK_BYTES == 0U &&
                            outputElements * sizeof(uint16_t) % DMA_BLOCK_BYTES == 0U &&
                            tiling.k * sizeof(int8_t) % DMA_BLOCK_BYTES == 0U;

    const uint64_t matrixInputBytes = static_cast<uint64_t>(tiling.k) * (tiling.m + tiling.n);
    const uint64_t transposeTrafficBytes = 2U * static_cast<uint64_t>(tiling.k) * tiling.n;
    const uint64_t scaleBytes = static_cast<uint64_t>(tiling.m + tiling.n) * sizeof(float);
    const uint64_t outputBytes = outputElements * sizeof(uint16_t);
    const uint64_t modeledTrafficBytes = matrixInputBytes + transposeTrafficBytes + scaleBytes + outputBytes;
    const uint64_t macCount = outputElements * tiling.k;
    const bool computePaysForTranspose =
        macCount >= modeledTrafficBytes * MIN_COMPUTE_TO_TRAFFIC_RATIO;

    const uint32_t requiredCoreNum = CeilDivU32(tiling.k, TRANSPOSE_TILE_K);
    const uint32_t alignedKPerCore = AlignUpU32(CeilDivU32(tiling.k, requiredCoreNum), K_SPLIT_FINE_ALIGN);
    const bool splitFitsPerCore = requiredCoreNum <= platform.coreNum && alignedKPerCore <= TRANSPOSE_TILE_K;

    return !scaleIsScalar && tiling.n > 1U && tiling.n <= TRANSPOSE_COLUMN_CAPACITY && fitsUb &&
           improvesContinuity && dmaAligned && computePaysForTranspose && splitFitsPerCore &&
           tiling.k % K_SPLIT_FINE_ALIGN == 0U;
}

static bool ShouldUseDirectStreamK(const QuantBatchMatMulV3TilingData& tiling,
                                   const PlatformInfo& platform)
{
    if (tiling.streamKMode != 2U || tiling.tileN % CUBE_ALIGN != 0U ||
        tiling.tileN != tiling.n || tiling.m < CUBE_ALIGN) {
        return false;
    }
    if (tiling.k % CUBE_ALIGN != 0U && tiling.tileCount == 1U) {
        return false;
    }

    const uint32_t splitNum = tiling.usedCoreNum / tiling.tileCount;
    if (splitNum <= 1U) {
        return false;
    }
    const uint32_t alignedTileN = AlignUpU32(tiling.tileN, CUBE_ALIGN);
    const uint64_t vectorElements = static_cast<uint64_t>(tiling.vectorM) * alignedTileN;
    const uint64_t requiredUbBytes = vectorElements *
        (sizeof(int32_t) + sizeof(float) + sizeof(uint16_t)) +
        static_cast<uint64_t>(alignedTileN) * sizeof(float);
    const bool fitsUb = requiredUbBytes * UB_BUDGET_DENOMINATOR <=
                        platform.ubSize * UB_BUDGET_NUMERATOR;
    const bool dmaAligned = tiling.tileN * sizeof(uint16_t) % DMA_BLOCK_BYTES == 0U &&
                            tiling.tileN * sizeof(int32_t) % DMA_BLOCK_BYTES == 0U;

    const uint64_t aInputBytes = static_cast<uint64_t>(tiling.m) * tiling.k * sizeof(int8_t);
    const uint64_t bInputBytes = static_cast<uint64_t>(tiling.n) * tiling.k * sizeof(int8_t);
    const uint64_t matrixInputBytes = aInputBytes + bInputBytes;
    const uint64_t macCount = static_cast<uint64_t>(tiling.m) * tiling.n * tiling.k;
    const bool computeDense = macCount > matrixInputBytes * DIRECT_MIN_MACS_PER_INPUT_BYTE;
    const uint64_t smallerInputBytes = aInputBytes < bInputBytes ? aInputBytes : bInputBytes;
    const uint64_t largerInputBytes = aInputBytes < bInputBytes ? bInputBytes : aInputBytes;
    const bool inputTrafficImbalanced =
        largerInputBytes >= smallerInputBytes * DIRECT_INPUT_TRAFFIC_IMBALANCE;

    const uint64_t tileElements = static_cast<uint64_t>(tiling.tileM) * tiling.tileN;
    const uint64_t reductionTrafficBytes = tileElements * sizeof(int32_t) * splitNum;
    const uint64_t tileMacCount = tileElements * tiling.k;
    const bool computeAmortizesReduction =
        tileMacCount >= reductionTrafficBytes * CUBE_ALIGN;
    return fitsUb && dmaAligned && computeAmortizesReduction &&
           (computeDense || inputTrafficImbalanced);
}

static ge::graphStatus BuildMatmulTiling(gert::TilingContext* context, const PlatformInfo& platform,
                                         QuantBatchMatMulV3TilingData& tiling)
{
    const bool transposeOperands = false;
    const uint32_t matmulM = tiling.tileM;
    const uint32_t matmulN = tiling.tileN;
    matmul_tiling::MultiCoreMatmulTiling mm;
    mm.SetDim(1U);
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_INT8, transposeOperands);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_INT8, transposeOperands);
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_INT32);
    mm.SetShape(matmulM, matmulN, tiling.k);
    mm.SetOrgShape(matmulM, matmulN, tiling.k);
    mm.SetBufferSpace(platform.l1Size, platform.l0cSize, platform.ubSize);
    const bool useVecND2NZ = tiling.n < CUBE_ALIGN && tiling.tileM >= 8U * CUBE_ALIGN;
    if (useVecND2NZ) {
        mm.SetMatmulConfigParams(matmul_tiling::MatmulConfigParams(
            1, false, matmul_tiling::ScheduleType::INNER_PRODUCT,
            matmul_tiling::MatrixTraverse::NOSET, true));
    }
    OP_CHECK_IF(mm.GetTiling(tiling.matmulTiling) == -1,
                OP_LOGE(context, "failed to generate matmul tiling"), return ge::GRAPH_FAILED);
    if (tiling.streamKMode == 2U) {
        const uint32_t splitNum = tiling.usedCoreNum / tiling.tileCount;
        const bool useASideLoadAlign = tiling.tileM > tiling.tileN && tiling.tileN < DMA_BLOCK_BYTES;
        const uint32_t loadK = useASideLoadAlign ? tiling.matmulTiling.baseK * tiling.matmulTiling.stepKa :
                                                   K_SPLIT_MIN_ALIGN;
        const uint32_t loadAlignedK =
            loadK < K_SPLIT_MIN_ALIGN ? K_SPLIT_MIN_ALIGN : AlignUpU32(loadK, K_SPLIT_MIN_ALIGN);
        const bool useFineKSplitAlign = tiling.tileN <= CUBE_ALIGN;
        const bool useTailFriendlySplit = splitNum >= 6U && tiling.m > tiling.n &&
                                          tiling.k % K_SPLIT_MIN_ALIGN != 0U;
        const uint32_t kSplitAlign =
            useTailFriendlySplit ? K_SPLIT_TAIL_ALIGN :
            (useFineKSplitAlign ? K_SPLIT_FINE_ALIGN :
             (loadAlignedK < K_SPLIT_MAX_ALIGN ? loadAlignedK : K_SPLIT_MAX_ALIGN));
        tiling.kSplitAlign = kSplitAlign;
        tiling.matmulTiling.usedCoreNum = 1U;
        tiling.matmulTiling.singleCoreM = matmulM;
        tiling.matmulTiling.singleCoreN = matmulN;
        tiling.matmulTiling.singleCoreK =
            AlignUpU32(CeilDivU32(tiling.k, splitNum), kSplitAlign);
    } else {
        tiling.matmulTiling.usedCoreNum = tiling.usedCoreNum;
    }
    return ge::GRAPH_SUCCESS;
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

    // A(M,K) * b(K,1) is evaluated as b^T(1,K) * A^T(K,M).  This route is
    // selected by layout/alignment/capacity constraints; all other legal
    // shapes continue through the generic path below.
    if (CanUseScalarColumnTranspose(*tiling, scaleIsScalar, platform)) {
        tiling->tileM = 1U;
        tiling->tileN = tiling->m;
        tiling->tileCountM = 1U;
        tiling->tileCountN = 1U;
        tiling->tileCount = 1U;
        tiling->usedCoreNum = CeilDivU32(tiling->k, TRANSPOSE_TILE_K);
        tiling->streamKMode = 2U;
        tiling->scaleIsScalar = 1U;
        tiling->vectorM = 1U;
        tiling->kSplitAlign = K_SPLIT_MIN_ALIGN;
        tiling->workspacePerCore = static_cast<uint64_t>(CUBE_ALIGN) *
                                   AlignUpU32(tiling->tileN, CUBE_ALIGN) * sizeof(int32_t);
        tiling->totalNum = static_cast<int64_t>(tiling->m) * tiling->n;
        tiling->blockFactor = static_cast<int64_t>(tiling->tileM) * tiling->tileN;
        tiling->ubFactor = AlignUpU32(tiling->tileN, VECTOR_ALIGN_FLOAT);

        matmul_tiling::MultiCoreMatmulTiling mm;
        mm.SetDim(1U);
        mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_INT8, false);
        mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_INT8, true);
        mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_INT32);
        mm.SetShape(1U, tiling->m, tiling->k);
        mm.SetOrgShape(1U, tiling->m, tiling->k);
        mm.SetBufferSpace(platform.l1Size, platform.l0cSize, platform.ubSize);
        OP_CHECK_IF(mm.GetTiling(tiling->matmulTiling) == -1,
                    OP_LOGE(context, "failed to generate scalar-column transpose tiling"),
                    return ge::GRAPH_FAILED);
        tiling->matmulTiling.usedCoreNum = 1U;
        tiling->matmulTiling.singleCoreM = 1U;
        tiling->matmulTiling.singleCoreN = tiling->m;
        tiling->matmulTiling.singleCoreK =
            AlignUpU32(CeilDivU32(tiling->k, tiling->usedCoreNum), K_SPLIT_MIN_ALIGN);

        size_t* workspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
        workspace[0] = platform.systemWorkspaceSize + tiling->workspacePerCore * tiling->usedCoreNum;
        context->SetBlockDim(tiling->usedCoreNum);
        const bool useMdl = tiling->matmulTiling.stepKa > 1 || tiling->matmulTiling.stepKb > 1;
        context->SetTilingKey(useMdl ? GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_4) :
                                       GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_2));
        return ge::GRAPH_SUCCESS;
    }

    // Transpose a short, padded B row only when the complete vector workspace
    // fits the UB budget, all bulk copies are DMA aligned, the K slice fits one
    // transpose tile per core, and the modeled MAC/byte ratio repays the extra
    // GM round trip.  The resulting B^T rows are contiguous for Cube loading.
    if (CanUseNarrowTranspose(*tiling, scaleIsScalar, platform)) {
        const uint32_t cubeCores = CeilDivU32(tiling->k, TRANSPOSE_TILE_K);
        const uint32_t outputElements = tiling->n * tiling->m;
        tiling->tileM = tiling->n;
        tiling->tileN = tiling->m;
        tiling->tileCountM = 1U;
        tiling->tileCountN = 1U;
        tiling->tileCount = 1U;
        tiling->usedCoreNum = cubeCores;
        tiling->streamKMode = 2U;
        tiling->scaleIsScalar = 0U;
        tiling->vectorM = tiling->n;
        tiling->kSplitAlign = K_SPLIT_FINE_ALIGN;
        tiling->workspacePerCore =
            static_cast<uint64_t>(CUBE_ALIGN) * AlignUpU32(tiling->m, CUBE_ALIGN) * sizeof(int32_t);
        tiling->totalNum = static_cast<int64_t>(tiling->m) * tiling->n;
        tiling->blockFactor = outputElements;
        tiling->ubFactor = AlignUpU32(tiling->m, VECTOR_ALIGN_FLOAT);

        matmul_tiling::MultiCoreMatmulTiling mm;
        mm.SetDim(1U);
        mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_INT8, false);
        mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_INT8, true);
        mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_INT32);
        mm.SetShape(tiling->n, tiling->m, tiling->k);
        mm.SetOrgShape(tiling->n, tiling->m, tiling->k);
        mm.SetBufferSpace(platform.l1Size, platform.l0cSize, platform.ubSize);
        OP_CHECK_IF(mm.GetTiling(tiling->matmulTiling) == -1,
                    OP_LOGE(context, "failed to generate narrow-column transpose tiling"),
                    return ge::GRAPH_FAILED);
        tiling->matmulTiling.usedCoreNum = 1U;
        tiling->matmulTiling.singleCoreM = tiling->n;
        tiling->matmulTiling.singleCoreN = tiling->m;
        tiling->matmulTiling.singleCoreK =
            AlignUpU32(CeilDivU32(tiling->k, cubeCores), K_SPLIT_FINE_ALIGN);

        size_t* workspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
        const uint64_t matmulWorkspaceSize = tiling->workspacePerCore * cubeCores;
        const uint64_t atomicWorkspaceSize = static_cast<uint64_t>(outputElements) * sizeof(int32_t);
        const uint64_t transposeWorkspaceSize = static_cast<uint64_t>(tiling->n) * tiling->k * sizeof(int8_t);
        workspace[0] = platform.systemWorkspaceSize + matmulWorkspaceSize +
                       atomicWorkspaceSize + transposeWorkspaceSize;
        context->SetBlockDim(cubeCores);
        context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_5));
        return ge::GRAPH_SUCCESS;
    }

    // These schedules are selected by operand residency and on-chip memory
    // bounds.  They cover continuous shape families; dimensions and all tails
    // are consumed dynamically by the device kernel.
    constexpr uint32_t minAsymmetricCoreCount = 20U;
    constexpr uint32_t minAsymmetricPanelK = 128U;
    constexpr uint32_t maxAsymmetricPanelK = 1024U;
    constexpr uint64_t l1PipelineReserve = 4U * 1024U;
    const uint32_t paddedM = AlignUpU32(tiling->m, CUBE_ALIGN);
    const uint32_t paddedN = AlignUpU32(tiling->n, CUBE_ALIGN);
    const uint32_t paddedBCols = AlignUpU32(tiling->n, 2U * CUBE_ALIGN);
    const bool preferRawTallA =
        tiling->m >= 144U && paddedM <= 192U &&
        tiling->n >= 32U && tiling->n <= 64U &&
        tiling->n % CUBE_ALIGN == 0U &&
        tiling->k % (2U * CUBE_ALIGN) == 0U;
    const bool skinnyWideOperand =
        tiling->m <= CUBE_ALIGN / 2U &&
        tiling->n >= 8U * CUBE_ALIGN;
    const uint32_t skinnyWideCoreCount =
        tiling->m <= CUBE_ALIGN / 4U ? 12U : 16U;
    const bool mediumWideOperand =
        tiling->m >= 64U && tiling->m <= 128U &&
        tiling->n >= 8U * CUBE_ALIGN && tiling->n <= 12U * CUBE_ALIGN &&
        tiling->n % CUBE_ALIGN == 0U && tiling->m <= tiling->n;
    const uint32_t maxAsymmetricCoreCount =
        (preferRawTallA || mediumWideOperand) ? 24U :
        (skinnyWideOperand ? skinnyWideCoreCount : 22U);
    const uint32_t asymmetricKSplitAlign = mediumWideOperand ? 128U :
        (preferRawTallA ? 128U : 32U);
    const uint32_t asymmetricCoreCount =
        platform.coreNum < maxAsymmetricCoreCount ?
            platform.coreNum : maxAsymmetricCoreCount;
    const uint32_t maxSplitK = MaxAlignedSplitK(
        tiling->k, asymmetricCoreCount, asymmetricKSplitAlign);
    const uint64_t usableL1Bytes = platform.l1Size > l1PipelineReserve ?
        platform.l1Size - l1PipelineReserve : 0U;
    const uint64_t wideResidentBytes =
        static_cast<uint64_t>(paddedM) * maxSplitK;
    const uint64_t tallResidentBytes =
        static_cast<uint64_t>(maxSplitK) * paddedBCols;
    uint32_t widePanelK = 0U;
    uint32_t tallPanelK = 0U;
    uint32_t mediumTallPanelK = 0U;
    uint32_t largeTallPanelK = 0U;
    const uint32_t largeTallCoreCount =
        platform.coreNum < 24U ? platform.coreNum : 24U;
    const uint32_t largeTallSplitK = MaxAlignedSplitK(
        tiling->k, largeTallCoreCount, 2U * CUBE_ALIGN);
    const uint64_t largeTallResidentBytes =
        static_cast<uint64_t>(largeTallSplitK) * paddedBCols;
    if (usableL1Bytes > wideResidentBytes) {
        const uint64_t capacity =
            (usableL1Bytes - wideResidentBytes) /
            (2ULL * paddedBCols);
        widePanelK = static_cast<uint32_t>(
            capacity > maxAsymmetricPanelK ? maxAsymmetricPanelK : capacity);
        widePanelK = widePanelK / (2U * CUBE_ALIGN) * (2U * CUBE_ALIGN);
        if (mediumWideOperand) {
            const uint32_t panelAlign = widePanelK >= 512U ? 256U : 128U;
            widePanelK = widePanelK / panelAlign * panelAlign;
        }
    }
    if (usableL1Bytes > tallResidentBytes) {
        const uint64_t capacity =
            (usableL1Bytes - tallResidentBytes) /
            (2ULL * paddedM);
        tallPanelK = static_cast<uint32_t>(
            capacity > maxAsymmetricPanelK ? maxAsymmetricPanelK : capacity);
        tallPanelK = tallPanelK / (2U * CUBE_ALIGN) * (2U * CUBE_ALIGN);
        const uint64_t mediumCapacity =
            (usableL1Bytes - tallResidentBytes) / (2ULL * 80U);
        constexpr uint32_t mediumCubeKTile = 320U;
        constexpr uint32_t mediumMaxPanelK = 4U * mediumCubeKTile;
        mediumTallPanelK = static_cast<uint32_t>(
            mediumCapacity > mediumMaxPanelK ?
                mediumMaxPanelK : mediumCapacity);
        mediumTallPanelK = mediumTallPanelK /
            mediumCubeKTile * mediumCubeKTile;
    }
    if (usableL1Bytes > largeTallResidentBytes) {
        const uint64_t capacity =
            (usableL1Bytes - largeTallResidentBytes) / (2ULL * 64U);
        largeTallPanelK = static_cast<uint32_t>(
            capacity > maxAsymmetricPanelK ? maxAsymmetricPanelK : capacity);
        largeTallPanelK = largeTallPanelK /
            (2U * CUBE_ALIGN) * (2U * CUBE_ALIGN);
    }
    // A short final panel borrows K positions from its predecessor.  Reserve
    // two minimum panels so that the aligned borrowed tail fits either buffer.
    const bool useMediumWideOutputResident =
        platform.coreNum >= minAsymmetricCoreCount &&
        tiling->k >= asymmetricCoreCount * minAsymmetricPanelK &&
        widePanelK >= 2U * minAsymmetricPanelK &&
        mediumWideOperand &&
        platform.l0aSize >= 2U * 128U * 256U &&
        platform.l0bSize >= 2U * 128U * 256U &&
        platform.l0cSize >= 128U * 192U * sizeof(int32_t) &&
        static_cast<uint64_t>(paddedM) * paddedN * sizeof(int32_t) <=
            platform.l0cSize;
    const bool useWideOutputResident = useMediumWideOutputResident ||
        platform.coreNum >= minAsymmetricCoreCount &&
        tiling->k >= asymmetricCoreCount * minAsymmetricPanelK &&
        widePanelK >= minAsymmetricPanelK && tiling->m <= 48U &&
        tiling->n >= CUBE_ALIGN && tiling->n <= 256U &&
        (tiling->n > 128U || tiling->m >= CUBE_ALIGN) &&
        tiling->n % VECTOR_ALIGN_FLOAT == 0U;
    const bool useMediumTallOutputResident =
        platform.coreNum >= minAsymmetricCoreCount &&
        tiling->k >= asymmetricCoreCount * minAsymmetricPanelK &&
        mediumTallPanelK >= minAsymmetricPanelK &&
        tiling->m >= 112U && tiling->m <= 160U &&
        tiling->n > 4U * CUBE_ALIGN && tiling->n <= 6U * CUBE_ALIGN &&
        tiling->n % CUBE_ALIGN == 0U && tiling->m > tiling->n &&
        platform.l0aSize >= 160U * 320U &&
        platform.l0bSize >= 2U * 320U * 96U &&
        static_cast<uint64_t>(paddedM) * paddedN * sizeof(int32_t) <=
            platform.l0cSize;
    const bool useLargeTallOutputResident =
        platform.coreNum >= minAsymmetricCoreCount &&
        tiling->k >= largeTallCoreCount * minAsymmetricPanelK &&
        largeTallPanelK >= minAsymmetricPanelK &&
        tiling->m >= 240U && tiling->m <= 256U &&
        tiling->n >= 64U && tiling->n <= 128U &&
        tiling->n % (2U * CUBE_ALIGN) == 0U &&
        platform.l0aSize >= 128U * 256U &&
        platform.l0bSize >= 2U * 256U * 128U &&
        platform.l0cSize >= 128U * 128U * sizeof(int32_t);
    const bool useTallOutputResident =
        useMediumTallOutputResident || useLargeTallOutputResident ||
        platform.coreNum >= minAsymmetricCoreCount &&
        tiling->k >= asymmetricCoreCount * minAsymmetricPanelK &&
        tallPanelK >= minAsymmetricPanelK &&
        tiling->m >= 144U && tiling->m <= 208U &&
        tiling->n >= 32U && tiling->n <= 64U &&
        tiling->n % CUBE_ALIGN == 0U;
    if (useWideOutputResident || useTallOutputResident) {
        const uint32_t residentCoreCount = useLargeTallOutputResident ?
            largeTallCoreCount : asymmetricCoreCount;
        const uint32_t partialRows = useTallOutputResident ? 256U : paddedM;
        tiling->tileM = tiling->m;
        tiling->tileN = tiling->n;
        tiling->tileCountM = 1U;
        tiling->tileCountN = 1U;
        tiling->tileCount = 1U;
        tiling->usedCoreNum = residentCoreCount;
        tiling->scaleIsScalar = static_cast<uint32_t>(scaleIsScalar);
        tiling->vectorM = CeilDivU32(tiling->m, CUBE_ALIGN);
        tiling->streamKMode = 2U;
        tiling->kSplitAlign = asymmetricKSplitAlign;
        const uint64_t rawTallResidentBytes =
            static_cast<uint64_t>(paddedM + paddedBCols) * maxSplitK;
        const bool useRawTallA = useTallOutputResident && preferRawTallA &&
            rawTallResidentBytes <= usableL1Bytes;
        const bool hasDualVectorCores =
            platform.vectorCoreNum >= 2U * residentCoreCount;
        const bool packTallBOnVector = useTallOutputResident &&
            !useRawTallA && tiling->n > 2U * CUBE_ALIGN &&
            tiling->n < 4U * CUBE_ALIGN &&
            tiling->n % sizeof(uint32_t) == 0U &&
            tiling->n % (2U * CUBE_ALIGN) != 0U &&
            tiling->k % (2U * CUBE_ALIGN) == 0U &&
            platform.ubSize >=
                (hasDualVectorCores ? 160U : 192U) * 1024U;
        const bool packWideBOnVector = useWideOutputResident &&
            !useMediumWideOutputResident &&
            tiling->m >= 2U * CUBE_ALIGN &&
            tiling->n > 8U * CUBE_ALIGN &&
            tiling->n < 16U * CUBE_ALIGN &&
            tiling->n % VECTOR_ALIGN_FLOAT == 0U &&
            tiling->k >= asymmetricCoreCount * maxAsymmetricPanelK &&
            maxSplitK <= 16U * widePanelK &&
            hasDualVectorCores &&
            platform.ubSize >= 190U * 1024U;
        tiling->useDirectStreamK = packWideBOnVector ? 5U :
            (useRawTallA ? 3U :
                 (packTallBOnVector ? 4U : 2U));
        tiling->atomicGroupCount = residentCoreCount;
        tiling->workspacePerCore =
            static_cast<uint64_t>(partialRows) * paddedN * sizeof(int32_t);
        tiling->totalNum = static_cast<int64_t>(tiling->m) * tiling->n;
        tiling->blockFactor = tiling->totalNum;
        tiling->ubFactor = useLargeTallOutputResident ? largeTallPanelK :
            (useMediumTallOutputResident ? mediumTallPanelK :
            (useTallOutputResident ? tallPanelK : widePanelK));

        size_t* workspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
        workspace[0] = platform.systemWorkspaceSize +
                       tiling->workspacePerCore * residentCoreCount +
                       (packTallBOnVector || packWideBOnVector ?
                            static_cast<uint64_t>(residentCoreCount) *
                                maxSplitK * paddedBCols : 0ULL);
        context->SetBlockDim(residentCoreCount);
        if (useTallOutputResident) {
            context->SetTilingKey(
                useLargeTallOutputResident ?
                    GET_TPL_TILING_KEY(
                        QUANTBATCHMATMULV3_TPL_SCH_MODE_13) :
                useMediumTallOutputResident ?
                    GET_TPL_TILING_KEY(
                        QUANTBATCHMATMULV3_TPL_SCH_MODE_10) :
                (packTallBOnVector &&
                        hasDualVectorCores ?
                    GET_TPL_TILING_KEY(
                        QUANTBATCHMATMULV3_TPL_SCH_MODE_8) :
                    GET_TPL_TILING_KEY(
                        QUANTBATCHMATMULV3_TPL_SCH_MODE_7)));
        } else {
            context->SetTilingKey(
                useMediumWideOutputResident ?
                    GET_TPL_TILING_KEY(
                        QUANTBATCHMATMULV3_TPL_SCH_MODE_11) :
                packWideBOnVector ?
                    GET_TPL_TILING_KEY(
                        QUANTBATCHMATMULV3_TPL_SCH_MODE_9) :
                    GET_TPL_TILING_KEY(
                        QUANTBATCHMATMULV3_TPL_SCH_MODE_6));
        }
        return ge::GRAPH_SUCCESS;
    }

    SelectTileShape(tiling->m, tiling->n, platform.ubSize, platform.l0cSize, tiling->tileM, tiling->tileN);
    constexpr uint32_t kResidentWideTileM = 8U * CUBE_ALIGN;
    if (tiling->m >= kResidentWideTileM && tiling->n >= kResidentWideTileM &&
        tiling->tileN == tiling->n && tiling->tileM < kResidentWideTileM &&
        static_cast<uint64_t>(kResidentWideTileM) * tiling->tileN *
            sizeof(int32_t) <= platform.l0cSize) {
        tiling->tileM = kResidentWideTileM;
    }
    // Tall matrices with a non-Cube-aligned K benefit from two M tiles.  This
    // keeps each K partition useful while bounding the vector reduction fan-in.
    const bool useTailFriendlyTiles = tiling->m >= 2U * tiling->n &&
                                      tiling->n >= 4U * CUBE_ALIGN &&
                                      tiling->k % CUBE_ALIGN != 0U;
    if (useTailFriendlyTiles) {
        tiling->tileM = AlignUpU32(CeilDivU32(tiling->m, 2U), CUBE_ALIGN);
        tiling->tileN = tiling->n;
    }

    tiling->tileCountM = CeilDivU32(tiling->m, tiling->tileM);
    tiling->tileCountN = CeilDivU32(tiling->n, tiling->tileN);
    tiling->tileCount = tiling->tileCountM * tiling->tileCountN;
    const uint32_t baseCoreNum = LargestPowerOfTwo(platform.coreNum);
    const uint32_t candidateSplitNum = platform.coreNum / tiling->tileCount;
    const uint32_t candidateKPerCore = candidateSplitNum == 0U ? tiling->k :
                                        CeilDivU32(tiling->k, candidateSplitNum);
    const uint32_t minOutputDim = tiling->m < tiling->n ? tiling->m : tiling->n;
    const bool preferAllCoresForSmallDim = tiling->m >= CUBE_ALIGN && minOutputDim < 4U * CUBE_ALIGN;
    const bool preferAllCoresForLongK = tiling->m != tiling->n &&
                                        static_cast<uint64_t>(candidateKPerCore) * sizeof(int8_t) >=
                                            MIN_STREAM_K_BYTES_PER_CORE;
    const bool preferAllCoresForDenseAsymmetric =
        tiling->tileCount == 1U && tiling->m != tiling->n &&
        minOutputDim >= 4U * CUBE_ALIGN &&
        static_cast<uint64_t>(tiling->tileM) * tiling->tileN >
            static_cast<uint64_t>(tiling->tileM + tiling->tileN) *
                MIN_COMPUTE_TO_TRAFFIC_RATIO * CUBE_ALIGN;
    const uint32_t streamCoreNum = (preferAllCoresForSmallDim ||
                                   preferAllCoresForLongK ||
                                   preferAllCoresForDenseAsymmetric) ?
                                   platform.coreNum : baseCoreNum;
    if (tiling->tileCount < streamCoreNum) {
        tiling->streamKMode = 2U;
        tiling->usedCoreNum = tiling->tileCount * (streamCoreNum / tiling->tileCount);
    } else {
        tiling->streamKMode = 0U;
        tiling->usedCoreNum = tiling->tileCount < platform.coreNum ? tiling->tileCount : platform.coreNum;
    }
    // The generic Matmul template cannot safely rendezvous a multi-core
    // Stream-K job when both output dimensions fit in one Cube tile.  Shapes
    // that meet the stable transpose/split constraints have already returned
    // above; the remaining small-output family uses a full-K fallback.
    const bool useSingleCoreSmallOutput = tiling->m <= CUBE_ALIGN && tiling->n <= CUBE_ALIGN;
    if (useSingleCoreSmallOutput) {
        tiling->streamKMode = 0U;
        tiling->usedCoreNum = 1U;
    }
    // For compute-dense tiles with balanced A/B traffic, derive a finer
    // Stream-K split from the bytes consumed by one K position.  Four L1-sized
    // waves per core keep each split large enough to amortize synchronization.
    const uint64_t aInputBytes = static_cast<uint64_t>(tiling->m) * tiling->k * sizeof(int8_t);
    const uint64_t bInputBytes = static_cast<uint64_t>(tiling->n) * tiling->k * sizeof(int8_t);
    const uint64_t smallerInputBytes = aInputBytes < bInputBytes ? aInputBytes : bInputBytes;
    const uint64_t largerInputBytes = aInputBytes < bInputBytes ? bInputBytes : aInputBytes;
    const bool balancedInputTraffic = largerInputBytes * BALANCED_TRAFFIC_DENOMINATOR <=
                                      smallerInputBytes * BALANCED_TRAFFIC_NUMERATOR;
    const uint64_t macCount = static_cast<uint64_t>(tiling->m) * tiling->n * tiling->k;
    const bool computeDense = macCount >= (aInputBytes + bInputBytes) * CUBE_ALIGN;
    const uint64_t tileAccumulatorBytes = static_cast<uint64_t>(tiling->tileM) *
                                          tiling->tileN * sizeof(int32_t);
    const bool usesL0cEffectively = tileAccumulatorBytes * 2U >= platform.l0cSize;
    const uint64_t tileInputBytesPerK = static_cast<uint64_t>(tiling->tileM + tiling->tileN) * sizeof(int8_t);
    const uint64_t targetSplitBytes = platform.l1Size * STREAM_K_L1_WAVES_PER_CORE;
    const uint32_t targetKPerSplit = AlignUpU32(static_cast<uint32_t>(
        (targetSplitBytes + tileInputBytesPerK - 1U) / tileInputBytesPerK), K_SPLIT_MIN_ALIGN);
    const uint32_t capacitySplitNum = CeilDivU32(tiling->k, targetKPerSplit);
    const uint32_t capacityCoreNum = tiling->tileCount * capacitySplitNum;
    const bool useCapacityCoreCount = tiling->streamKMode == 2U && tiling->tileCount > 1U &&
                                      tiling->k % K_SPLIT_MIN_ALIGN == 0U && balancedInputTraffic &&
                                      computeDense && usesL0cEffectively &&
                                      capacityCoreNum > tiling->usedCoreNum && capacityCoreNum <= platform.coreNum;
    if (useCapacityCoreCount) {
        tiling->usedCoreNum = capacityCoreNum;
    }
    // A non-aligned K tail benefits from using the largest complete
    // tile-by-split core grid only when each split still carries enough L1
    // traffic and Cube work to amortize the extra partial-sum reduction.
    const uint32_t fullCoreNum = tiling->tileCount <= platform.coreNum ?
        tiling->tileCount * (platform.coreNum / tiling->tileCount) : tiling->usedCoreNum;
    const uint32_t fullSplitNum = fullCoreNum >= tiling->tileCount ?
        fullCoreNum / tiling->tileCount : 1U;
    const uint32_t fullKPerSplit = CeilDivU32(tiling->k, fullSplitNum);
    const uint64_t fullSplitInputBytes = static_cast<uint64_t>(tiling->tileM + tiling->tileN) *
                                         fullKPerSplit * sizeof(int8_t);
    const uint64_t fullSplitMacCount = static_cast<uint64_t>(tiling->tileM) *
                                       tiling->tileN * fullKPerSplit;
    const uint64_t fullReductionBytes = static_cast<uint64_t>(tiling->tileM) *
                                        tiling->tileN * sizeof(int32_t) * fullSplitNum;
    const bool useFullCoreTailGrid = tiling->streamKMode == 2U && tiling->tileCount > 1U &&
                                     fullCoreNum > tiling->usedCoreNum &&
                                     tiling->k % K_SPLIT_MIN_ALIGN != 0U &&
                                     fullSplitInputBytes >= platform.l1Size * MIN_TAIL_SPLIT_L1_WAVES &&
                                     fullSplitMacCount >= fullReductionBytes * CUBE_ALIGN;
    if (useFullCoreTailGrid) {
        tiling->streamKMode = 2U;
        tiling->usedCoreNum = fullCoreNum;
    }
    // The generic Stream-K rendezvous operates on complete groups of eight
    // cores.  Use a complete tile-by-split grid, or fall back to independent
    // output tiles when no such grid fits the available cores.
    if (tiling->streamKMode == 2U &&
        tiling->usedCoreNum % 8U != 0U) {
        uint32_t safeCoreNum = tiling->usedCoreNum / 8U * 8U;
        while (safeCoreNum >= 8U &&
               safeCoreNum % tiling->tileCount != 0U) {
            safeCoreNum -= 8U;
        }
        if (safeCoreNum > tiling->tileCount) {
            tiling->usedCoreNum = safeCoreNum;
        } else {
            tiling->streamKMode = 0U;
            tiling->usedCoreNum = tiling->tileCount < platform.coreNum ?
                tiling->tileCount : platform.coreNum;
        }
    }
    tiling->scaleIsScalar = static_cast<uint32_t>(scaleIsScalar);
    if (tiling->streamKMode == 2U) {
        const uint32_t rowPartsPerTile = tiling->usedCoreNum / tiling->tileCount;
        tiling->vectorM = CeilDivU32(tiling->tileM, rowPartsPerTile);
    } else {
        tiling->vectorM = tiling->tileM;
    }
    const uint32_t workspaceTileM = tiling->tileM < CUBE_ALIGN ? CUBE_ALIGN : tiling->tileM;
    tiling->workspacePerCore = static_cast<uint64_t>(workspaceTileM) * tiling->tileN * sizeof(int32_t);
    tiling->totalNum = static_cast<int64_t>(tiling->m) * tiling->n;
    tiling->blockFactor = static_cast<int64_t>(tiling->tileM) * tiling->tileN;
    tiling->ubFactor = AlignUpU32(tiling->tileN, VECTOR_ALIGN_FLOAT);

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    const uint64_t matmulWorkspaceSize = tiling->workspacePerCore * tiling->usedCoreNum;
    workspace[0] = platform.systemWorkspaceSize + matmulWorkspaceSize;
    context->SetBlockDim(tiling->usedCoreNum);

    const ge::graphStatus buildStatus =
        BuildMatmulTiling(context, platform, *tiling);
    OP_CHECK_IF(buildStatus != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "BuildMatmulTiling failed"), return ge::GRAPH_FAILED);

    OP_LOGI(context,
            "QBMM shape=(%u,%u,%u) tile=(%u,%u) cores=%u split=%u "
            "single=(%d,%d,%d) base=(%d,%d,%d) step=(%d,%d,%d,%d) depth=(%d,%d) db=(%d,%d,%d)",
            tiling->m, tiling->n, tiling->k, tiling->tileM, tiling->tileN,
            tiling->usedCoreNum, tiling->usedCoreNum / tiling->tileCount,
            tiling->matmulTiling.singleCoreM, tiling->matmulTiling.singleCoreN,
            tiling->matmulTiling.singleCoreK,
            tiling->matmulTiling.baseM, tiling->matmulTiling.baseN, tiling->matmulTiling.baseK,
            tiling->matmulTiling.stepM, tiling->matmulTiling.stepN,
            tiling->matmulTiling.stepKa, tiling->matmulTiling.stepKb,
            tiling->matmulTiling.depthA1, tiling->matmulTiling.depthB1,
            tiling->matmulTiling.dbL0A, tiling->matmulTiling.dbL0B, tiling->matmulTiling.dbL0C);

    const bool useMdl = tiling->matmulTiling.stepKa > 1 || tiling->matmulTiling.stepKb > 1;
    tiling->useDirectStreamK =
        static_cast<uint32_t>(ShouldUseDirectStreamK(*tiling, platform));
    context->SetTilingKey(tiling->useDirectStreamK != 0U ?
                           GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_3) :
                           (useMdl ? GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_1) :
                                     GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_0)));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantBatchMatMulV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantBatchMatMulV3CompileInfo {};

IMPL_OP_OPTILING(QuantBatchMatMulV3).Tiling(QuantBatchMatMulV3TilingFunc).TilingParse<QuantBatchMatMulV3CompileInfo>(TilingParseForQuantBatchMatMulV3);

} // namespace optiling
