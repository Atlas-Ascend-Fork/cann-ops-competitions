#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/trace_tiling_data.h"
#include "../op_kernel/trace_tiling_key.h"

namespace optiling
{
static ge::graphStatus TraceTiling(gert::TilingContext *ctx)
{
    const auto *shape = ctx->GetInputShape(0);
    const auto *desc = ctx->GetInputDesc(0);
    auto *data = ctx->GetTilingData<TraceTilingData>();
    auto *ws = ctx->GetWorkspaceSizes(1);
    if (!shape || !desc || !data || !ws || !ctx->GetPlatformInfo())
        return ge::GRAPH_FAILED;
    const auto &dims = shape->GetStorageShape();
    if (dims.GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    const auto m = dims.GetDim(0), n = dims.GetDim(1);
    const auto dtype = desc->GetDataType();
    if (m < 1 || n < 1 || m > 16384 || n > 16384 || (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16))
        return ge::GRAPH_FAILED;

    data->length = static_cast<uint32_t>(std::min(m, n));
    data->stride = static_cast<uint32_t>(n + 1);
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const uint32_t available = platform.GetCoreNumAiv();
    const uint32_t cubes = platform.GetCoreNumAic();
    if (!available)
        return ge::GRAPH_FAILED;
    const uint32_t length = data->length, cols = static_cast<uint32_t>(n);
    const uint32_t elemBytes = dtype == ge::DT_FLOAT16 ? 2U : 4U;
    const bool powers = (length & (length - 1)) == 0 && (cols & (cols - 1)) == 0;
    uint32_t workers = 1, launch = std::min(available, 8U), mode = trace_key::Serial;
    if (length == 1 && cubes > 0) {
        launch = std::min(cubes, (cubes + 4U) / 5U);
        mode = trace_key::Copy;
    } else if (length == 2 && cubes > 0) {
        launch = std::min(cubes, (cubes + 4U) / 5U);
        mode = trace_key::Tiny;
    } else if (length <= (dtype == ge::DT_FLOAT16 ? 16U : 12U)) {
        mode = 8;
    } else if (length <= 128 || available < 8) {
        if (length >= 16 && length <= 128 && powers && length == cols)
            mode = trace_key::ShortPower + __builtin_ctz(length) - 4;
    } else if (length <= 384) {
        launch = 8;
        mode = trace_key::Prefetch;
        if (length == 256 && powers)
            mode = trace_key::MediumPower + __builtin_ctz(cols) - 8;
    } else if (dtype == ge::DT_FLOAT && length >= 3072 && available >= 32) {
        workers = length >= 8192 ? std::min(available / 8 * 8, 40U) : 32U;
        launch = workers;
        mode = (workers >= 40 && length >= 8192) ? 7 : 6;
        if (powers && length >= 4096)
            mode = trace_key::LargePower + 4 * (__builtin_ctz(cols) - 11) + __builtin_ctz(length) - 11;
    } else {
        workers = std::min(available / 8 * 8, length <= 512 ? 8U : 16U);
        launch = workers;
        mode = trace_key::ParallelRows;
        if (powers && length >= 512 && length <= 2048)
            mode = trace_key::MediumPower + 7 * (__builtin_ctz(length) - 8) + __builtin_ctz(cols) - 8;
    }
    if (available >= 8 && length >= 96 && length <= 128 && mode == trace_key::Serial &&
        data->stride * elemBytes >= 1024) {
        mode = trace_key::Prefetch;
        launch = 8;
    }
    ctx->SetTilingKey(GET_TPL_TILING_KEY(mode));
    ctx->SetBlockDim(launch);
    ws[0] = workers == 1 ? 0 : platform.GetLibApiWorkSpaceSize() + workers * 128;
    return ge::GRAPH_SUCCESS;
}
struct TraceCompileInfo {
};
static ge::graphStatus ParseTrace(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(Trace).Tiling(TraceTiling).TilingParse<TraceCompileInfo>(ParseTrace);
} // namespace optiling
