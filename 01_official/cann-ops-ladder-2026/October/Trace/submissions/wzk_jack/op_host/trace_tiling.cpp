#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/trace_tiling_data.h"
#include "../op_kernel/trace_tiling_key.h"

namespace optiling {
static ge::graphStatus TraceTilingFunc(gert::TilingContext* context) {
    auto shape = context->GetInputShape(0);
    auto desc = context->GetInputDesc(0);
    auto info = context->GetPlatformInfo();
    auto tiling = context->GetTilingData<TracePackedTilingData>();
    auto ws = context->GetWorkspaceSizes(1);
    if (!shape || !desc || !info || !tiling || !ws) return ge::GRAPH_FAILED;

    const auto& dims = shape->GetStorageShape();
    constexpr int64_t MAX_DIM = 16384;
    if (dims.GetDimNum() != 2) return ge::GRAPH_FAILED;
    const int64_t m = dims.GetDim(0), n = dims.GetDim(1);
    if (m < 1 || n < 1 || m > MAX_DIM || n > MAX_DIM) return ge::GRAPH_FAILED;

    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) return ge::GRAPH_FAILED;

    auto platform = platform_ascendc::PlatformAscendC(info);
    const int64_t availableAiv = platform.GetCoreNumAiv();
    const int64_t availableAic = platform.GetCoreNumAic();
    if (availableAiv < 1) return ge::GRAPH_FAILED;

    const int64_t length = std::min(m, n);
    const int64_t elemBytes = (dtype == ge::DT_FLOAT) ? int64_t(sizeof(float)) : int64_t(sizeof(uint16_t));
    ws[0] = 0;

    // 1. Identity (L == 1): 4-AIC dispatch (bid==0 ld_dev+st_dev) for both FP16 and FP32.
    if (length == 1) {
        if (availableAic < 1) return ge::GRAPH_FAILED;
        context->SetBlockDim(availableAic >= 4 ? 4 : 1);
        context->SetTilingKey(GET_TPL_TILING_KEY(6));
        return ge::GRAPH_SUCCESS;
    }

    // 2. Two-term FP16 (L == 2): 4-AIC dispatch weak-sync Cube with dynamic stride.
    if (dtype == ge::DT_FLOAT16 && length == 2 && (n + 1) <= 65535) {
        if (availableAic < 1) return ge::GRAPH_FAILED;
        tiling->packed = uint64_t(length) | (uint64_t(2) << 16) | (uint64_t(n + 1) << 32);
        context->SetBlockDim(availableAic >= 4 ? 4 : 1);
        context->SetTilingKey(GET_TPL_TILING_KEY(7));
        if (context->SetNeedAtomic(true) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
        return ge::GRAPH_SUCCESS;
    }

    // 3. Short bounded-prefix scalar (2 <= L <= 8, prefix <= 256B): 4-AIC dispatch (bid==0).
    const uint64_t prefixBytes = uint64_t((length - 1) * (n + 1) + 1) * uint64_t(elemBytes);
    if (length <= 8 && prefixBytes <= 256 && availableAic >= 1) {
        tiling->packed = uint64_t(length) | (uint64_t(length) << 16) | (uint64_t(n + 1) << 32);
        context->SetBlockDim(availableAic >= 4 ? 4 : 1);
        context->SetTilingKey(GET_TPL_TILING_KEY(8));
        if (context->SetNeedAtomic(true) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
        return ge::GRAPH_SUCCESS;
    }

    // 4. Medium FP16 (32 <= L <= 2048): dynamic multi-AIC Cube with Fixpipe SetAtomicAdd<half>().
    if (dtype == ge::DT_FLOAT16 && length >= 32 && length <= 2048 && (n + 1) <= 65535) {
        const int64_t wantAic = (length <= 288) ? 4 : ((length <= 1024) ? 8 : 16);
        if (availableAic >= wantAic) {
            const int64_t aicBlock = (length + wantAic - 1) / wantAic;
            const int64_t aicCores = (length + aicBlock - 1) / aicBlock;
            const uint64_t kAligned = ((uint64_t(aicBlock) + 15) / 16) * 16;
            const uint64_t cubeBytes = kAligned * 16 * sizeof(uint16_t);
            uint64_t l1 = 0, l0a = 0, l0b = 0, l0c = 0;
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0a);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0b);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0c);
            if (aicBlock <= 128 && l1 >= cubeBytes && l0a >= cubeBytes && l0b >= cubeBytes && l0c >= 1024) {
                tiling->packed = uint64_t(length) |
                    (uint64_t(aicBlock) << 16) | (uint64_t(n + 1) << 32);
                if (length > 64 && context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
                context->SetBlockDim(aicCores);
                const bool exact16 = (aicCores > 1) && (aicBlock == 16) && (aicCores * 16 == length);
                context->SetTilingKey(exact16 ? GET_TPL_TILING_KEY(9) : GET_TPL_TILING_KEY(10));
                if (aicCores > 1 && context->SetNeedAtomic(true) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // 5. General AIV paths (short fallback and large multi-AIV double-buffered parallel paths).
    constexpr int64_t SHORT_TRACE_LIMIT = 128;
    constexpr int64_t MEDIUM_TRACE_LIMIT = 1024;
    constexpr int64_t DEFAULT_DIAGONALS_PER_CORE = 128;
    constexpr int64_t LARGE_FLOAT_TRACE_LIMIT = 6144;
    constexpr int64_t LARGE_FLOAT_DIAGONALS_PER_CORE = 512;
    constexpr int64_t LARGE_STRIDE_ALIGNMENT_BYTES = 32768;
    constexpr int64_t SINGLE_AIV_HALF_LIMIT = 288;
    constexpr int64_t SHORT_PARALLEL_MIN = 129;
    constexpr int64_t SHORT_PARALLEL_PER_CORE = 32;
    constexpr int64_t SHORT_HALF_PARALLEL_MIN = 97;
    constexpr int64_t SHORT_HALF_PARALLEL_PER_CORE = 16;

    const bool largeFloat = dtype == ge::DT_FLOAT && length >= LARGE_FLOAT_TRACE_LIMIT &&
        ((n + 1) * int64_t(sizeof(float))) % LARGE_STRIDE_ALIGNMENT_BYTES == 0;
    const int64_t diagonalsPerCore = largeFloat ? LARGE_FLOAT_DIAGONALS_PER_CORE : DEFAULT_DIAGONALS_PER_CORE;
    const bool shortHalfParallel = dtype == ge::DT_FLOAT16 &&
        length >= SHORT_HALF_PARALLEL_MIN && length <= SHORT_TRACE_LIMIT && availableAiv >= 2;
    const bool shortParallel = length >= SHORT_PARALLEL_MIN && length <= SINGLE_AIV_HALF_LIMIT;

    int64_t cores = shortHalfParallel
        ? std::min(availableAiv, (length + SHORT_HALF_PARALLEL_PER_CORE - 1) / SHORT_HALF_PARALLEL_PER_CORE)
        : (shortParallel
        ? std::min(availableAiv, (length + SHORT_PARALLEL_PER_CORE - 1) / SHORT_PARALLEL_PER_CORE)
        : ((length <= SHORT_TRACE_LIMIT) ? 1 :
           std::min(availableAiv, (length + diagonalsPerCore - 1) / diagonalsPerCore)));

    if (dtype == ge::DT_FLOAT && length <= MEDIUM_TRACE_LIMIT && cores > 1)
        cores = std::max(cores, std::min(availableAiv, int64_t(4)));
    if (dtype == ge::DT_FLOAT16 && length > SINGLE_AIV_HALF_LIMIT && length <= MEDIUM_TRACE_LIMIT && cores > 1)
        cores = std::max(cores, std::min(availableAiv, int64_t(8)));
    if (dtype == ge::DT_FLOAT && length <= 8192 && cores > 32)
        cores = 32;

    int64_t block = (length + cores - 1) / cores;
    cores = (length + block - 1) / block;

    if ((length > 128 || cores > 1) && (cores < 2 || cores > 40 ||
        block > (dtype == ge::DT_FLOAT16 ? 128 : 512))) return ge::GRAPH_FAILED;
    if (dtype == ge::DT_FLOAT && length <= 128) {
        const uint64_t pitch = ((uint64_t(n + 2) * sizeof(float) + 31) / 32) * 32;
        const uint64_t inputBytes = uint64_t(length / 2) * pitch + (length % 2 ? 32 : 0);
        if (inputBytes > 8192) return ge::GRAPH_FAILED;
    }

    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint64_t requiredUb = (length > 128 || cores > 1) ? 38176 : 26656;
    if (requiredUb > ub) return ge::GRAPH_FAILED;

    tiling->packed = uint64_t(length) | (uint64_t(block) << 16) | (uint64_t(n + 1) << 32);
    if (length > 128 && context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    context->SetBlockDim(cores);

    if (dtype == ge::DT_FLOAT16) {
        if (cores > 1) {
            context->SetTilingKey(length < 2048 ? GET_TPL_TILING_KEY(2) : GET_TPL_TILING_KEY(4));
        } else if (length >= 33 && prefixBytes <= 65536 && ub >= 66880) {
            context->SetTilingKey(GET_TPL_TILING_KEY(5));
        } else if (length <= 64) {
            context->SetTilingKey(GET_TPL_TILING_KEY(0));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(1));
        }
    } else {
        if (cores > 1) {
            context->SetTilingKey(length < 2048 ? GET_TPL_TILING_KEY(3) : GET_TPL_TILING_KEY(5));
        } else if ((length - 1) * (n + 1) + 1 <= 64) {
            uint64_t selection = 0;
            for (int64_t i = 0; i < length; ++i) selection |= 1ULL << (i * (n + 1));
            tiling->packed = selection;
            context->SetTilingKey(GET_TPL_TILING_KEY(0));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(1));
        }
    }

    if (cores > 1 && context->SetNeedAtomic(true) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTrace(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct TraceCompileInfo {};
IMPL_OP_OPTILING(Trace).Tiling(TraceTilingFunc).TilingParse<TraceCompileInfo>(TilingParseForTrace);
}
