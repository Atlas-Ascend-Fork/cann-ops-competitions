/*!
 * \file chunk_gated_delta_rule_fwd_h_tiling.cpp
 * \brief ChunkGatedDeltaRuleFwdH tiling for CANN 8.5
 */

#include <algorithm>
#include <tiling/tiling_api.h>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/chunk_gated_delta_rule_fwd_h_tiling_data.h"
#include "../op_kernel/chunk_gated_delta_rule_fwd_h_tiling_key.h"

namespace optiling {

constexpr int64_t AIV_ALIGN_ELEMENTS = 16;
constexpr int64_t CHUNK_SIZE = 64;
constexpr int64_t CUBE_ALIGN_BYTES = 512;

static int64_t AlignUp(int64_t value, int64_t align)
{
    return ((value + align - 1) / align) * align;
}

static ge::graphStatus ChunkGatedDeltaRuleFwdHTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t coreNum = platform.GetCoreNumAic();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "AIC core number is invalid"), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0CSize = 0;
    const uint64_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSize);

    const gert::StorageShape* kStorage = context->GetInputShape(0);
    const gert::StorageShape* wStorage = context->GetInputShape(1);
    const gert::StorageShape* initialStorage = context->GetInputShape(4);
    const gert::StorageShape* cuStorage = context->GetInputShape(5);
    const gert::StorageShape* chunkStorage = context->GetInputShape(6);
    const gert::StorageShape* finalStorage = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, kStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, wStorage);
    const gert::Shape& kShape = kStorage->GetStorageShape();
    const gert::Shape& wShape = wStorage->GetStorageShape();
    OP_CHECK_IF(kShape.GetDimNum() != 4 || wShape.GetDimNum() != 4,
        OP_LOGE(context, "k and w must be rank 4"), return ge::GRAPH_FAILED);

    int64_t chunkSize = 64;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* chunkAttr = attrs->GetAttrPointer<int64_t>(0);
        if (chunkAttr != nullptr && *chunkAttr > 0) {
            chunkSize = *chunkAttr;
        }
    }

    const int64_t t = kShape.GetDim(1);
    const int64_t hg = kShape.GetDim(2);
    const int64_t keyDim = kShape.GetDim(3);
    const int64_t heads = wShape.GetDim(1);
    const int64_t valueDim = wShape.GetDim(3);
    OP_CHECK_IF(kShape.GetDim(0) != 1 || wShape.GetDim(0) != 1,
        OP_LOGE(context, "B must be 1"), return ge::GRAPH_FAILED);
    // Support up to 512 attention heads.  Task mapping and workspace sizing
    // are derived from runtime shapes across the full supported range.
    OP_CHECK_IF(t < 1024 || t > 262144 || heads < 1 || heads > 512 ||
        hg < 1 || hg > 32 || keyDim < 32 || keyDim > 256 ||
        valueDim != keyDim || wShape.GetDim(2) != t || heads % hg != 0,
        OP_LOGE(context, "shape is outside the supported CGDRF domain"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(chunkSize != CHUNK_SIZE,
        OP_LOGE(context, "chunk_size must be 64"), return ge::GRAPH_FAILED);
    int64_t tokenBatch = 1;
    if (initialStorage != nullptr && initialStorage->GetStorageShape().GetDimNum() == 4) {
        tokenBatch = initialStorage->GetStorageShape().GetDim(0);
    } else if (cuStorage != nullptr && cuStorage->GetStorageShape().GetDimNum() == 1) {
        tokenBatch = cuStorage->GetStorageShape().GetDim(0) - 1;
    }
    int64_t nt = (t + chunkSize - 1) / chunkSize;
    if (chunkStorage != nullptr && chunkStorage->GetStorageShape().GetDimNum() >= 1) {
        nt = chunkStorage->GetStorageShape().GetDim(0);
    }

    // Choose the 16-element-aligned boundary nearest to D/2.  Rounding only
    // upward leaves severe tails such as D=129 -> 80+49; nearest rounding
    // gives 64+65 while preserving aligned GM slice starts.
    const int64_t valueBlockSize =
        ((valueDim / 2 + AIV_ALIGN_ELEMENTS / 2) / AIV_ALIGN_ELEMENTS) *
        AIV_ALIGN_ELEMENTS;
    const int64_t valueBlockNum = (valueDim + valueBlockSize - 1) / valueBlockSize;
    const int64_t taskNum = tokenBatch * heads;
    const int64_t blockDim = std::max<int64_t>(1, std::min<int64_t>(coreNum, taskNum));
    OP_CHECK_IF(tokenBatch < 1 || tokenBatch > CGDRF_MAX_TOKEN_BATCH,
        OP_LOGE(context, "token_batch must be in [1, 4]"), return ge::GRAPH_FAILED);
    ChunkGatedDeltaRuleFwdHTilingData* tiling = context->GetTilingData<ChunkGatedDeltaRuleFwdHTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = t * heads * keyDim * valueDim;
    tiling->blockFactor = (taskNum + blockDim - 1) / blockDim;
    tiling->ubFactor = valueBlockSize;
    tiling->taskNum = taskNum;
    tiling->t = t;
    tiling->h = heads;
    tiling->hg = hg;
    tiling->k = keyDim;
    tiling->v = valueDim;
    tiling->nt = nt;
    tiling->tokenBatch = tokenBatch;
    tiling->chunkSize = chunkSize;
    tiling->valueBlockSize = valueBlockSize;
    tiling->valueBlockNum = valueBlockNum;
    tiling->hasInitialState = initialStorage != nullptr ? 1 : 0;
    tiling->hasCuSeqlens = cuStorage != nullptr ? 1 : 0;
    tiling->hasChunkIndices = chunkStorage != nullptr ? 1 : 0;
    tiling->storeFinalState = finalStorage != nullptr ? 1 : 0;
    // The mixed kernel launches one AIC and two AIV sub-blocks per logical
    // block.  Store the launched logical block count (rather than the
    // physical AIC count) so both sides use the same task stride and the
    // same per-core workspace range.
    tiling->aicCoreNum = blockDim;

    const int64_t elementBytes = 2;
    const int64_t floatBytes = 4;
    tiling->wsOffset = 0;
    tiling->vDecayOffset = AlignUp(CHUNK_SIZE * valueDim * floatBytes, CUBE_ALIGN_BYTES);
    tiling->kGatherOffset = tiling->vDecayOffset +
        AlignUp(CHUNK_SIZE * valueDim * elementBytes, CUBE_ALIGN_BYTES);
    tiling->updateOffset = tiling->kGatherOffset +
        AlignUp(CHUNK_SIZE * keyDim * elementBytes, CUBE_ALIGN_BYTES);
    tiling->workspacePerCore = tiling->updateOffset +
        AlignUp(keyDim * valueDim * floatBytes, CUBE_ALIGN_BYTES);

    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(0);
    const bool isFp16 = inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_FLOAT16;
    matmul_tiling::MultiCoreMatmulTiling mm;
    mm.SetBufferSpace(l1Size, l0CSize, ubSize);
    const auto abType = isFp16 ? matmul_tiling::DataType::DT_FLOAT16
                               : matmul_tiling::DataType::DT_BFLOAT16;
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, abType, false);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, abType, false);
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_FLOAT);
    mm.SetBias(false);
    mm.SetDim(1);
    const uint32_t shapeM = static_cast<uint32_t>(std::max<int64_t>(CHUNK_SIZE, keyDim));
    const uint32_t shapeN = static_cast<uint32_t>(valueDim);
    const uint32_t shapeK = static_cast<uint32_t>(std::max<int64_t>(CHUNK_SIZE, keyDim));
    mm.SetShape(shapeM, shapeN, shapeK);
    mm.SetOrgShape(shapeM, shapeN, shapeK);
    mm.SetFixSplit(std::min<uint32_t>(shapeM, 128U), std::min<uint32_t>(shapeN, 128U),
        std::min<uint32_t>(shapeK, 128U));
    OP_CHECK_IF(mm.GetTiling(tiling->cubeTiling) == -1,
        OP_LOGE(context, "Cube Matmul tiling failed"), return ge::GRAPH_FAILED);
    tiling->cubeTiling.dbL0C = 1;
    tiling->cubeTiling.stepKa = 1;
    tiling->cubeTiling.stepKb = 1;
    tiling->cubeTiling.depthA1 = 1;
    tiling->cubeTiling.depthB1 = 1;
    tiling->cubeTiling.stepM = 1;
    tiling->cubeTiling.stepN = 1;

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    // GetUserWorkspace() skips the runtime-reserved Matmul API workspace.
    // The allocation therefore has to contain that prefix before our own
    // per-core buffers.
    workspace[0] = static_cast<size_t>(sysWorkspaceSize) +
        static_cast<size_t>(blockDim * tiling->workspacePerCore);
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(isFp16
        ? GET_TPL_TILING_KEY(CHUNKGATEDDELTARULEFWDH_TPL_SCH_MODE_1)
        : GET_TPL_TILING_KEY(CHUNKGATEDDELTARULEFWDH_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForChunkGatedDeltaRuleFwdH([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ChunkGatedDeltaRuleFwdHCompileInfo {};

IMPL_OP_OPTILING(ChunkGatedDeltaRuleFwdH)
    .Tiling(ChunkGatedDeltaRuleFwdHTilingFunc)
    .TilingParse<ChunkGatedDeltaRuleFwdHCompileInfo>(TilingParseForChunkGatedDeltaRuleFwdH);

} // namespace optiling
