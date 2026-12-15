#include "conv_transpose2_d.h"

namespace NsConvTranspose2D {
template <uint32_t family, uint32_t layout, typename T>
__aicore__ inline void DispatchConvTranspose(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if constexpr (family == CT2D_VECTOR_SMALL) {
        const uint64_t packed = reinterpret_cast<const __gm__ uint64_t*>(tiling)[14];
        if constexpr (layout == 2U) {
            if constexpr (sizeof(T) == 2U) {
                RunNarrowPhasePlane(x, w, b, y, packed, reinterpret_cast<const __gm__ uint64_t*>(tiling)[15]);
            }
        } else if constexpr (layout == 1U) {
            if constexpr (sizeof(T) == 4U) {
                RunFullWidthPhasePlane(x, w, b, y, packed);
            }
        } else {
            if constexpr (sizeof(T) == 4U) {
                RunSmallStrideOnePacked(x, w, b, y, packed);
            }
        }
    } else {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, td, tiling);
        if constexpr (family == CT2D_VECTOR_GENERAL) {
            RunGeneralAiv<T>(x, w, b, y, td);
        } else if constexpr (family == CT2D_DIRECT_ND) {
            if constexpr (layout == 1U) {
                if constexpr (sizeof(T) == 4U) {
                    RunPolyNd2NzDw0ConvTranspose2D(x, w, b, y, workspace, td);
                }
            } else {
                RunPolyNd2NzConvTranspose2D<T>(x, w, b, y, workspace, td);
            }
        } else if constexpr (family == CT2D_S1_DUAL) {
            if constexpr (sizeof(T) == 2U) {
                RunS1DualConvTranspose2D(x, w, b, y, workspace, td);
            }
        } else if constexpr (family == CT2D_POLY_PINNED) {
            if constexpr (sizeof(T) == 4U) {
                RunPolyphasePinnedConvTranspose2D(x, w, b, y, workspace, td);
            }
        } else if constexpr (family == CT2D_STREAM_WEIGHTS) {
            if constexpr (sizeof(T) == 4U) {
                if constexpr (layout == 1U) {
                    RunPolyphaseSplitRowConvTranspose2D(x, w, b, y, workspace, td);
                } else {
                    RunPolyphaseStreamWeightConvTranspose2D(x, w, b, y, workspace, td);
                }
            }
        } else if constexpr (family == CT2D_SPATIAL_RING) {
            if constexpr (sizeof(T) == 2U) {
                RunPolyRingConvTranspose2D(x, w, b, y, workspace, td);
            }
        } else if constexpr (family == CT2D_POLYPHASE) {
            constexpr uint32_t uStride = (layout == CT2D_SINGLE_LATTICE) ? 1U : 2U;
            constexpr bool earlyFlush = (layout == CT2D_PHASE_PAIR_FLUSH);
            RunPolyphaseMixConvTranspose2D<T, uStride, earlyFlush>(x, w, b, y, workspace, td);
        }
    }
}
}

template <uint32_t family, uint32_t layout>
__global__ __aicore__ __attribute__((aligned(4096))) void conv_transpose2_d(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConvTranspose2DTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(16, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(32, KERNEL_TYPE_AIV_ONLY);
    if constexpr (family != CT2D_VECTOR_SMALL) {
        AscendC::DisableDmaAtomic();
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        if ASCEND_IS_AIV {
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
        }
#endif
    }
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    if ASCEND_IS_AIC {
        AscendC::SetHF32Mode(false);
        AscendC::SetHF32TransMode(false);
    }
#endif
#ifdef DTYPE_X
    NsConvTranspose2D::DispatchConvTranspose<family, layout, DTYPE_X>(x, w, b, y, workspace, tiling);
#else
    GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, td, tiling);
    if (td.isFp16) NsConvTranspose2D::DispatchConvTranspose<family, layout, half>(x, w, b, y, workspace, tiling);
    else NsConvTranspose2D::DispatchConvTranspose<family, layout, float>(x, w, b, y, workspace, tiling);
#endif
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON)
namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
}
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#endif
