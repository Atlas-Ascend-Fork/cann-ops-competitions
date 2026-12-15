#include <type_traits>
#include "multi_add_rms_norm_dynamic_quant.h"

#ifndef DTYPE_X1A
#define DTYPE_X1A half
#endif

#if defined(ASCENDC_CPU_DEBUG) || !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 2201)
namespace {
template <typename Input>
__aicore__ __attribute__((noinline)) void FallbackFlatOrdinaryRows(
    GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
    GM_ADDR gamma, GM_ADDR smoothScale1, GM_ADDR smoothScale2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    const MultiAddRmsNormDynamicQuantTilingData* data)
{
    MultiAddRmsNormDynamicQuantTilingData fb = *data;
    fb.batchRows = 0U;
    fb.cacheRow = 0U;
    fb.cacheWeights = 0U;
    if (fb.tileLength == 0U || fb.tileLength > 4096U || (fb.tileLength & 255U) != 0U) {
        fb.tileLength = 2048U;
    }
    NsMultiAddRmsNormDynamicQuant::MultiAddRmsNormDynamicQuant<Input, false, false, false> op;
    op.Init(x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &fb);
    op.Process();
}
} // namespace
#endif

#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
static __aicore__ __attribute__((noinline, used, aligned(2048))) void _marn_icache_align_stub() {}
#endif

template <uint32_t schMode>
__global__ __aicore__ void multi_add_rms_norm_dynamic_quant(
    GM_ADDR x1a, GM_ADDR x1b, GM_ADDR x1c, GM_ADDR x1d, GM_ADDR x1e, GM_ADDR x2,
    GM_ADDR gamma, GM_ADDR smoothScale1, GM_ADDR smoothScale2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    if constexpr (schMode == 0 || schMode == 1) {
        if (static_cast<uint32_t>(AscendC::GetBlockIdx()) != 0U) {
            return;
        }
    }
    if constexpr (schMode == 0 || schMode == 1) {
        AscendC::ICachePreLoad(1);
    } else if constexpr (schMode == 4) {
        AscendC::ICachePreLoad(2);
    } else if constexpr (schMode == 5) {
        AscendC::ICachePreLoad(5);
    } else if constexpr (schMode == 6) {
        AscendC::ICachePreLoad(4);
    }
#endif
    REGISTER_TILING_DEFAULT(MultiAddRmsNormDynamicQuantTilingData);
    if constexpr (schMode == 0) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        NsMultiAddRmsNormDynamicQuant::RawRegimeA::RunRawScalarH1<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, tiling);
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else if constexpr (schMode == 1) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        NsMultiAddRmsNormDynamicQuant::RawRegimeA::RunRawShortRow1Vec64<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, tiling);
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else if constexpr (schMode == 2) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        NsMultiAddRmsNormDynamicQuant::RawRegimeA::RunRawMultiShortPow2<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, tiling);
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else if constexpr (schMode == 3) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        NsMultiAddRmsNormDynamicQuant::RawRegimeA::RunRawMultiShortRow<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, tiling);
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else if constexpr (schMode == 4) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!NsMultiAddRmsNormDynamicQuant::RunRaw2LanePow256<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling)) {
            NsMultiAddRmsNormDynamicQuant::RawLarge::RawStreamFallback<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling);
        }
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else if constexpr (schMode == 5 || schMode == 6) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        constexpr bool kUsePack = (schMode == 6);
        NsMultiAddRmsNormDynamicQuant::RunRaw1Lane<DTYPE_X1A, kUsePack>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, tiling);
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else if constexpr (schMode == 7) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!NsMultiAddRmsNormDynamicQuant::RawLarge::RunRawMediumBatch<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling)) {
            NsMultiAddRmsNormDynamicQuant::RawLarge::RawStreamFallback<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling);
        }
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else if constexpr (schMode == 9) {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!NsMultiAddRmsNormDynamicQuant::RawLarge::RunRawCachedWide<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling)) {
            NsMultiAddRmsNormDynamicQuant::RawLarge::RawStreamFallback<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling);
        }
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    } else {
#if !defined(ASCENDC_CPU_DEBUG) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if (!NsMultiAddRmsNormDynamicQuant::RawLarge::RunRawWideOrdinary<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling)) {
            NsMultiAddRmsNormDynamicQuant::RawLarge::RawStreamFallback<DTYPE_X1A>(
                x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
                y1, y2, x, y, scale1, scale2, tiling);
        }
#else
        GET_TILING_DATA_WITH_STRUCT(MultiAddRmsNormDynamicQuantTilingData, data, tiling);
        FallbackFlatOrdinaryRows<DTYPE_X1A>(
            x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
            y1, y2, x, y, scale1, scale2, &data);
#endif
    }
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(__CCE_KT_TEST__) && !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON)
namespace AscendC {
__aicore__ inline void SkipSysWorkspaceInit(GM_ADDR) {}
__aicore__ inline GM_ADDR PassThroughUserWorkspace(GM_ADDR ws) { return ws; }
} // namespace AscendC
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce SkipSysWorkspaceInit
#undef GetUserWorkspace
#define GetUserWorkspace PassThroughUserWorkspace
#endif
