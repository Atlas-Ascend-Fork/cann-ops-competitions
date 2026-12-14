/*!
 * \file flash_attention.cpp
 * \brief FlashAttention kernel entry (Ascend 910B / DAV_2201)
 */

#include "flash_attention.h"

#ifdef DTYPE_Q
using FaKernelDType = DTYPE_Q;
#elif defined(__CCE_AICORE__)
#error "DTYPE_Q macro must be provided by AscendC kernel build"
#else
using FaKernelDType = half;
#endif

template <uint32_t schMode>
__attribute__((aligned(128)))
__global__ __aicore__ void flash_attention(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR attn_mask, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // §29: Skip ICachePreLoad on <1.6 KiB tiny/single64 micro-kernels (and before idle-core early-exit!);
    // keep ICachePreLoad(2) on >2 KiB PC0 kernels (PURE_AIV #03, SMALL_FP32_1_1 #06).
    if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_PURE_AIV ||
                  schMode == FLASHATTENTION_TPL_SCH_MODE_SMALL_FP32_1_1) {
        AscendC::ICachePreLoad(int64_t(2));
    }
    REGISTER_TILING_DEFAULT(FlashAttentionTilingData);

    // Compact 1-cache-line (<=32B) tiling read + immediate idle-core exit on PureAiv-Causal64, Tiny, Single64, & SmallFp32
    if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_PURE_AIV) {
        if constexpr (std::is_same_v<FaKernelDType, half>) {
            AscendC::GlobalTensor<uint32_t> tU32;
            tU32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling), 8U);
            const uint32_t S = tU32.GetValue(1U);
            if (S > 32U) {
                const uint32_t totalTasks = tU32.GetValue(0U);
                if (static_cast<uint32_t>(get_block_idx()) >= totalTasks) {
                    return;
                }
                AscendC::GlobalTensor<float> tF32;
                tF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tiling), 8U);
                const float scale = tF32.GetValue(5U);
                (void)attn_mask;
                (void)workspace;
                NsFlashAttention::FlashAttentionPureAiv<FaKernelDType>::RunSmallCausalD64Aiv(
                    q, k, v, out, totalTasks, S, scale);
                return;
            }
        }
    }
    if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_TINY_NOMASK ||
                  schMode == FLASHATTENTION_TPL_SCH_MODE_TINY_MASKED) {
        AscendC::GlobalTensor<uint32_t> tU32;
        tU32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling), 8U);
        const uint32_t totalTasks = tU32.GetValue(0U);
        if (static_cast<uint32_t>(get_block_idx()) >= totalTasks) {
            return;
        }
        AscendC::GlobalTensor<float> tF32;
        tF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tiling), 8U);
        const uint32_t S = tU32.GetValue(1U);
        const uint32_t D = tU32.GetValue(2U);
        const uint32_t isCausal = tU32.GetValue(4U);
        const float scale = tF32.GetValue(5U);
        (void)workspace;
        if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_TINY_NOMASK) {
            (void)attn_mask;
            NsFlashAttention::FlashAttentionPureAiv<FaKernelDType>::RunTinyNoMask(
                q, k, v, out, totalTasks, S, D, isCausal, scale);
        } else {
            const uint32_t N = tU32.GetValue(3U);
            NsFlashAttention::FlashAttentionPureAiv<FaKernelDType>::RunTinyMasked(
                q, k, v, attn_mask, out, totalTasks, N, S, D, isCausal, scale);
        }
        return;
    } else if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_SMALL_FP32_1_1) {
        if constexpr (!std::is_same_v<FaKernelDType, half>) {
            AscendC::GlobalTensor<uint32_t> tU32;
            tU32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling), 8U);
            const uint32_t totalTasks = tU32.GetValue(0U);
            const uint32_t usedCores = tU32.GetValue(7U);
            const uint32_t cid = static_cast<uint32_t>(get_block_idx());
            if (cid >= usedCores || cid >= totalTasks) {
                return;
            }
            AscendC::GlobalTensor<float> tF32;
            tF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tiling), 8U);
            FlashAttentionTilingData tdVal;
            tdVal.totalTasks = totalTasks;
            tdVal.S = tU32.GetValue(1U);
            tdVal.D = tU32.GetValue(2U);
            tdVal.N = tU32.GetValue(3U);
            tdVal.scale = tF32.GetValue(5U);
            tdVal.perCoreWsBytes = tU32.GetValue(6U);
            tdVal.usedCores = usedCores;
            tdVal.sSlotBytes = tdVal.S * tdVal.S * 4U;
            NsFlashAttention::FlashAttentionFullS<FaKernelDType>::RunSmallFp32Mix11(
                q, k, v, attn_mask, out, workspace, &tdVal);
        }
        return;
    } else if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_SINGLE64) {
        AscendC::GlobalTensor<uint32_t> tU32;
        tU32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling), 8U);
        const uint32_t totalTasks = tU32.GetValue(0U);
        if (static_cast<uint32_t>(get_block_idx()) >= totalTasks) {
            return;
        }
        AscendC::GlobalTensor<float> tF32;
        tF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tiling), 8U);
        FlashAttentionTilingData tdVal;
        tdVal.totalTasks = totalTasks;
        tdVal.S = tU32.GetValue(1U);
        tdVal.D = tU32.GetValue(2U);
        if constexpr (!std::is_same_v<FaKernelDType, half>) {
            tdVal.N = tU32.GetValue(3U);
        }
        tdVal.isCausal = tU32.GetValue(4U);
        tdVal.scale = tF32.GetValue(5U);
        tdVal.perCoreWsBytes = tU32.GetValue(6U);
        if constexpr (std::is_same_v<FaKernelDType, half>) {
            (void)attn_mask;
            NsFlashAttention::FlashAttentionFullS<FaKernelDType>::template RunSingle64<false>(
                q, k, v, attn_mask, out, workspace, &tdVal);
        } else {
            NsFlashAttention::FlashAttentionFullS<FaKernelDType>::template RunSingle64<true>(
                q, k, v, attn_mask, out, workspace, &tdVal);
        }
        return;
    }

    if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_FULL_S_SINGLE) {
        if ASCEND_IS_AIV {
            if (attn_mask != nullptr) {
                AscendC::GlobalTensor<uint64_t> pm;
                pm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(attn_mask));
                AscendC::DataCachePreload(pm, int16_t{0});
            }
        }
    }
    GET_TILING_DATA_WITH_STRUCT(FlashAttentionTilingData, tdVal, tiling);
    const FlashAttentionTilingData* td = &tdVal;

    if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_PURE_AIV) {
        (void)workspace;
        NsFlashAttention::FlashAttentionPureAiv<FaKernelDType>::RunGeneral(q, k, v, attn_mask, out, td);
    } else if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_FULL_S_SINGLE) {
        NsFlashAttention::FlashAttentionFullS<FaKernelDType>::RunSingleStep(
            q, k, v, attn_mask, out, workspace, td);
    } else if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_FULL_S_NOMASK) {
        NsFlashAttention::FlashAttentionFullS<FaKernelDType>::template RunMultiStep<false>(
            q, k, v, attn_mask, out, workspace, td);
    } else if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_FULL_S_MASKED) {
        NsFlashAttention::FlashAttentionFullS<FaKernelDType>::template RunMultiStep<true>(
            q, k, v, attn_mask, out, workspace, td);
    } else if constexpr (schMode == FLASHATTENTION_TPL_SCH_MODE_SPLIT_AND_HR) {
        NsFlashAttention::FlashAttentionCV<FaKernelDType>::RunSplitAndHr(
            q, k, v, attn_mask, out, workspace, td);
    }
}

// Bypass CANN auto-generated SetSysWorkspaceForce / +16 MiB GetUserWorkspace / matmul::clearWorkspace
#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && !defined(__CCE_KT_TEST__)
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
} // namespace AscendC
namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
} // namespace matmul
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#endif
