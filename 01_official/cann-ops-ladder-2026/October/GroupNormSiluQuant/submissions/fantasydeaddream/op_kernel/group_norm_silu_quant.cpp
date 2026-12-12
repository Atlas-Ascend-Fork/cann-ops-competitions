/*!
 * \file group_norm_silu_quant.cpp
 * \brief GroupNormSiluQuant v1 kernel entry (6 DTYPE_SELF-specialized pure-AIVEC regimes, intercoreSync=0).
 */

#include "group_norm_silu_quant.h"

#if defined(DTYPE_SELF)
using KernelElemT = DTYPE_SELF;
#else
using KernelElemT = half;
#endif

enum class GroupNormSiluQuantTilingKey : uint32_t
{
    TILING_KEY_MICRO_RESIDENT      = 0,
    TILING_KEY_RESIDENT_32K        = 1,
    TILING_KEY_RESIDENT_64K_F16    = 2,
    TILING_KEY_STREAMING_2PASS     = 3,
    TILING_KEY_PAD2D_RESIDENT      = 4,
    TILING_KEY_UNIVERSAL_STREAM    = 5,
    TILING_KEY_TINY_1G             = 6,
};

template <uint32_t schMode>
__global__ __aicore__ void group_norm_silu_quant(
    GM_ADDR self, GM_ADDR gamma, GM_ADDR beta, GM_ADDR quantScale,
    GM_ADDR out, GM_ADDR meanOut, GM_ADDR rstdOut, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(GroupNormSiluQuantTilingData);
#if defined(__CCE_AICORE__) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
    GET_TILING_DATA_PTR_WITH_STRUCT(GroupNormSiluQuantTilingData, tilingPtr, tiling);
    using ElemT = KernelElemT;
    if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_TINY_1G)) {
        NsGroupNormSiluQuant::Tiny1GKernel<ElemT> op;
        op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_MICRO_RESIDENT)) {
        NsGroupNormSiluQuant::MicroResidentKernel<ElemT> op;
        op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_RESIDENT_32K)) {
        NsGroupNormSiluQuant::Resident32KKernel<ElemT> op;
        op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_RESIDENT_64K_F16)) {
        if constexpr (sizeof(ElemT) == 2) {
            NsGroupNormSiluQuant::Resident64KF16Kernel op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        } else {
            NsGroupNormSiluQuant::Streaming2PassKernel<ElemT> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        }
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_STREAMING_2PASS)) {
        NsGroupNormSiluQuant::Streaming2PassKernel<ElemT> op;
        op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_PAD2D_RESIDENT)) {
        NsGroupNormSiluQuant::Pad2DResidentKernel<ElemT> op;
        op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_UNIVERSAL_STREAM)) {
        NsGroupNormSiluQuant::UniversalStreamKernel<ElemT> op;
        op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
    }
#else
    const GroupNormSiluQuantTilingData* tilingPtr =
        reinterpret_cast<const GroupNormSiluQuantTilingData*>(tiling);
    const bool isFp32 = (tilingPtr->flags & GNSQ_FLAG_FP32) != 0U;
    if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_TINY_1G)) {
        if (isFp32) {
            NsGroupNormSiluQuant::Tiny1GKernel<float> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        } else {
            NsGroupNormSiluQuant::Tiny1GKernel<half> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        }
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_MICRO_RESIDENT)) {
        if (isFp32) {
            NsGroupNormSiluQuant::MicroResidentKernel<float> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        } else {
            NsGroupNormSiluQuant::MicroResidentKernel<half> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        }
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_RESIDENT_32K)) {
        if (isFp32) {
            NsGroupNormSiluQuant::Resident32KKernel<float> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        } else {
            NsGroupNormSiluQuant::Resident32KKernel<half> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        }
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_RESIDENT_64K_F16)) {
        NsGroupNormSiluQuant::Resident64KF16Kernel op;
        op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_STREAMING_2PASS)) {
        if (isFp32) {
            NsGroupNormSiluQuant::Streaming2PassKernel<float> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        } else {
            NsGroupNormSiluQuant::Streaming2PassKernel<half> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        }
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_PAD2D_RESIDENT)) {
        if (isFp32) {
            NsGroupNormSiluQuant::Pad2DResidentKernel<float> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        } else {
            NsGroupNormSiluQuant::Pad2DResidentKernel<half> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        }
    } else if constexpr (schMode == static_cast<uint32_t>(GroupNormSiluQuantTilingKey::TILING_KEY_UNIVERSAL_STREAM)) {
        if (isFp32) {
            NsGroupNormSiluQuant::UniversalStreamKernel<float> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        } else {
            NsGroupNormSiluQuant::UniversalStreamKernel<half> op;
            op.Run(self, gamma, beta, quantScale, out, meanOut, rstdOut, tilingPtr);
        }
    }
#endif
}
