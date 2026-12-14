#include "trace.h"

template <uint32_t mode>
__global__ __aicore__ void trace(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(TraceTilingData);
    using T = DTYPE_SELF;
    auto x = reinterpret_cast<__gm__ T *>(self);
    auto y = reinterpret_cast<__gm__ T *>(out);
    const auto *shape = reinterpret_cast<const __gm__ TraceTilingData *>(tiling);
    if constexpr (mode == trace_key::Copy || mode == trace_key::Tiny) {
        if ASC_IS_AIC {
            if (asc_get_block_idx() != 0)
                return;
            if constexpr (mode == trace_key::Copy)
                trace_impl::CopyOneAIC(x, y);
            else
                trace_impl::PairAIC(x, y, shape->stride);
        }
    } else {
        if ASC_IS_AIV {
            if constexpr (mode == trace_key::Serial || mode == 8 ||
                          (mode >= trace_key::ShortPower && mode < trace_key::MediumPower)) {
                if (asc_get_block_idx() != 0)
                    return;
            }
            asc_init();
            if constexpr (mode >= trace_key::LargePower) {
                constexpr uint32_t cols = 1U << (11 + (mode - trace_key::LargePower) / 4);
                constexpr uint32_t len = 1U << (11 + (mode - trace_key::LargePower) % 4);
                if constexpr (sizeof(T) == 4)
                    trace_impl::RunParallelTrace<cols, len, float, false, 32, true,
                                                 (len >= 8192 ? 2U : 0U), (len >= 4096)>(
                        x, y, workspace, nullptr);
            } else if constexpr (mode >= trace_key::MediumPower) {
                constexpr uint32_t len = 1U << (8 + (mode - trace_key::MediumPower) / 7);
                constexpr uint32_t cols = 1U << (8 + (mode - trace_key::MediumPower) % 7);
                if constexpr (len == 256)
                    trace_impl::PrefetchedTrace<T, cols, len>(x, y, nullptr);
                else
                    trace_impl::RunParallelTrace<cols, len, T, true, 32, false>(x, y, workspace, nullptr);
            } else if constexpr (mode >= trace_key::ShortPower) {
                constexpr uint32_t n = 1U << (4 + mode - trace_key::ShortPower);
                trace_impl::RunSerial(x, y, n, n + 1);
            } else if constexpr (mode == 9) {
                trace_impl::RunParallelTrace<0, 0, T, false, 32, true, 1, true>(x, y, workspace, shape);
            } else if constexpr (mode == 8) {
                trace_impl::Narrow(x, y, shape->length, shape->stride);
            } else if constexpr (mode == 7) {
                trace_impl::RunParallelTrace<0, 0, T, false, 32, true, 2, true>(x, y, workspace, shape);
            } else if constexpr (mode == 6) {
                trace_impl::RunParallelTrace<0, 0, T, false, 32, true, 0, true>(x, y, workspace, shape);
            } else if constexpr (mode == trace_key::ParallelResidues) {
                trace_impl::RunParallelTrace<0, 0, T, false, 32, true, 0, false>(x, y, workspace, shape);
            } else if constexpr (mode == trace_key::ParallelRows) {
                trace_impl::RunParallelTrace<0, 0, T, true, 32, false>(x, y, workspace, shape);
            } else if constexpr (mode == trace_key::Prefetch) {
                trace_impl::PrefetchedTrace(x, y, shape);
            } else {
                trace_impl::RunSerial(x, y, shape->length, shape->stride);
            }
        }
    }
}
