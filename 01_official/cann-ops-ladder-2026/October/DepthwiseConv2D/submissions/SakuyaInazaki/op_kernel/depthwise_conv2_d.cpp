/*!
 * \file depthwise_conv2_d.cpp
 * \brief Unified DepthwiseConv2D Ascend C kernel entry point (day2_unified_v6: AIV_ONLY + MIX_AIC_1_2, 64B zero-stack-copy tiling):
 *        - MIX_AIC_1_2 FP16 Cube v4 9Z Spatial Toeplitz (schMode 80=bias, 81=nobias)
 *        - TINY_FAST & K1_FAST (leaf TINY_K3S1_SINGLE, K1_SINGLE/FAST, TINY_BATCH/S1D1/S2D1, leaf TINY_S2D1_K3P1 22)
 *        - CHANNEL_VEC v10 (GuardS2-Quad, +64B GuardS1 bank shift, zero-transpose RunK1Batch, skip InitSocState)
 *        - SPATIAL Ultra (upgraded 18U/19U/3U K3S1_CONTIG, leaf S2_CONTIG_K3 17 w/ B-batching, leaf S2_CONTIG_K57 21, S1_CONTIG, S2_GATHER, K3S1_PADDED, SPATIAL_GEN)
 */

#include "depthwise_conv2_d.h"

template <uint32_t schMode>
__global__ __aicore__ void depthwise_conv2_d(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(DepthwiseConv2DTilingData);
    AscendC::InitSocState();

    // MIX_AIC_1_2 Zero-Img2Col Spatial Toeplitz Cube FP16 Hetero (80/81) + 16-Ch Img2Col Cube v2 (92/93)
    if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_80) {
        NsDepthwiseConv2D::RunCubeAicOnlyK3S1<true>(x, w, b, y, workspace, tiling);
        return;
    } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_81) {
        NsDepthwiseConv2D::RunCubeAicOnlyK3S1<false>(x, w, b, y, workspace, tiling);
        return;
    } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_92) {
        NsDepthwiseConv2D::RunCubeImg2Col16Entry<true>(x, w, b, y, workspace, tiling);
        return;
    } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_93) {
        NsDepthwiseConv2D::RunCubeImg2Col16Entry<false>(x, w, b, y, workspace, tiling);
        return;
    } else {
        constexpr uint32_t algoMode = schMode >> 2;
        constexpr bool hasBias = ((schMode >> 1) & 1U) == 0U;
        constexpr bool isFp32 = (schMode & 1U) == 1U;
        using T = typename AscendC::Std::conditional<isFp32, float, half>::type;

#if DW_DAV220_NPU
        // Ultra-low-latency dedicated leaf entries (skip InitSocState!)
        if constexpr (algoMode == 1U) {
            NsDepthwiseConv2D::RunTinyK3S1Single<T, hasBias>(
                reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), tiling);
            return;
        } else if constexpr (algoMode == 2U) {
            NsDepthwiseConv2D::RunK1ZeroSpill<T, hasBias>(
                reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), tiling);
            return;
        } else if constexpr (algoMode == 7U) {
            NsDepthwiseConv2D::RunTinyK3S1Batch<T, hasBias>(
                reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), tiling);
            return;
        } else if constexpr (algoMode == 8U) {
            const __gm__ DepthwiseConv2DTilingData* td8 =
                reinterpret_cast<const __gm__ DepthwiseConv2DTilingData*>(tiling);
            if (td8->useGuardPad != 0U) {
                NsDepthwiseConv2D::RunS1Batch1DEntry<T, hasBias>(
                    reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                    reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), td8);
            } else {
                NsDepthwiseConv2D::RunTinyS1D1Entry<T, hasBias>(
                    reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                    reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), tiling);
            }
            return;
        } else if constexpr (algoMode == 9U) {
            NsDepthwiseConv2D::RunTinyS2D1Entry<T, hasBias>(
                reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), tiling);
            return;
        } else if constexpr (algoMode == 22U) {
            NsDepthwiseConv2D::RunTinyS2D1MultiEntry<T, hasBias>(
                reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), tiling);
            return;
        } else if constexpr (algoMode == 10U) {
            NsDepthwiseConv2D::RunK1Single<T, hasBias>(
                reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<const __gm__ T*>(w),
                reinterpret_cast<const __gm__ float*>(b), reinterpret_cast<__gm__ T*>(y), tiling);
            return;
        } else if constexpr (algoMode == 3U) {
            NsDepthwiseConv2D::RunK3S1ContigPartialEntry<T, hasBias>(x, w, b, y, tiling);
            return;
        } else if constexpr (algoMode == 17U) {
            NsDepthwiseConv2D::RunS2ContigK3Entry<T, hasBias>(x, w, b, y, tiling);
            return;
        } else if constexpr (algoMode == 21U) {
            NsDepthwiseConv2D::RunS2ContigK57Entry<T, hasBias>(x, w, b, y, tiling);
            return;
        } else if constexpr (algoMode == 18U) {
            NsDepthwiseConv2D::RunK3S1BatchVredEntry<T, hasBias>(x, w, b, y, tiling);
            return;
        } else if constexpr (algoMode == 19U) {
            NsDepthwiseConv2D::RunK3S1Batch3MteEntry<T, hasBias>(x, w, b, y, tiling);
            return;
        } else if constexpr (algoMode == 11U || algoMode == 12U || algoMode == 13U ||
                             algoMode == 14U || algoMode == 15U || algoMode == 16U ||
                             schMode == DEPTHWISECONV2D_TPL_SCH_MODE_82 ||
                             schMode == DEPTHWISECONV2D_TPL_SCH_MODE_83) {
            // cvec_v13: every CVEC entry calls InitSprs() directly -> skip InitSocState()!
            const __gm__ DepthwiseConv2DTilingData* tPtr =
                reinterpret_cast<const __gm__ DepthwiseConv2DTilingData*>(tiling);
            AscendC::TPipe* pipePtr = nullptr;
            if constexpr (algoMode == 11U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunDirect(x, w, b, y, tPtr, pipePtr);
            } else if constexpr (algoMode == 12U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuard(x, w, b, y, tPtr, pipePtr);
            } else if constexpr (algoMode == 13U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuardS2(x, w, b, y, tPtr, pipePtr);
            } else if constexpr (algoMode == 14U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuardSingle(x, w, b, y, tPtr, pipePtr);
            } else if constexpr (algoMode == 15U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuardS2Single(x, w, b, y, tPtr, pipePtr);
            } else if constexpr (algoMode == 16U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunDirectSingle(x, w, b, y, tPtr, pipePtr);
            } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_82) {
                if (tPtr->hasBias != 0U) {
                    NsDepthwiseConv2D::DepthwiseConv2DChannelVec<half, true>::RunSub(x, w, b, y, tPtr, pipePtr);
                } else {
                    NsDepthwiseConv2D::DepthwiseConv2DChannelVec<half, false>::RunSub(x, w, b, y, tPtr, pipePtr);
                }
            } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_83) {
                if (tPtr->hasBias != 0U) {
                    NsDepthwiseConv2D::DepthwiseConv2DChannelVec<float, true>::RunSub(x, w, b, y, tPtr, pipePtr);
                } else {
                    NsDepthwiseConv2D::DepthwiseConv2DChannelVec<float, false>::RunSub(x, w, b, y, tPtr, pipePtr);
                }
            }
            return;
        }

        const __gm__ DepthwiseConv2DTilingData* tPtr = reinterpret_cast<const __gm__ DepthwiseConv2DTilingData*>(tiling);
        AscendC::TPipe* pipePtr = nullptr;
#else
        GET_TILING_DATA_WITH_STRUCT(DepthwiseConv2DTilingData, tilingData, tiling);
        const DepthwiseConv2DTilingData* tPtr = &tilingData;
        AscendC::TPipe pipe;
        AscendC::TPipe* pipePtr = &pipe;
        if constexpr (algoMode == 1U || algoMode == 7U || algoMode == 8U || algoMode == 9U || algoMode == 22U) {
            NsDepthwiseConv2D::RunTinyEntryCpu<T, hasBias>(x, w, b, y, tPtr);
            return;
        } else if constexpr (algoMode == 2U || algoMode == 10U) {
            NsDepthwiseConv2D::RunK1EntryCpu<T, hasBias>(x, w, b, y, tPtr);
            return;
        }
#endif

        if constexpr (algoMode == 0U) {
            NsDepthwiseConv2D::DepthwiseConv2DSpatialGen<T, hasBias> op;
            op.Init(x, w, b, y, tPtr);
            op.Process();
        } else if constexpr (algoMode == 3U || algoMode == 4U || algoMode == 5U || algoMode == 6U ||
                             algoMode == 17U || algoMode == 18U || algoMode == 19U || algoMode == 21U) {
            if (tPtr->N == 0U || tPtr->C == 0U || tPtr->H == 0U || tPtr->W == 0U) return;
            const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
            const int64_t usedCores = static_cast<int64_t>(tPtr->usedCores);
            if (blockIdx >= usedCores) return;
            const int64_t baseTasks = static_cast<int64_t>(tPtr->tasksPerCore);
            const int64_t formerNum = static_cast<int64_t>(tPtr->formerCores);
            const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
            if (myTasks <= 0) return;
            const int64_t taskStart = (blockIdx < formerNum)
                ? (blockIdx * (baseTasks + 1))
                : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);
            if constexpr (algoMode == 3U || algoMode == 18U || algoMode == 19U) {
                NsDepthwiseConv2D::RunK3S1Contig<T, hasBias>(x, w, b, y, tPtr, taskStart, myTasks);
            } else if constexpr (algoMode == 4U) {
                NsDepthwiseConv2D::RunGatherMaskS1Contig<T, hasBias>(x, w, b, y, tPtr, taskStart, myTasks);
            } else if constexpr (algoMode == 5U) {
                NsDepthwiseConv2D::RunGatherMaskS2<T, hasBias>(x, w, b, y, tPtr, taskStart, myTasks);
            } else if constexpr (algoMode == 17U || algoMode == 21U) {
                NsDepthwiseConv2D::RunGatherMaskS2<T, hasBias>(x, w, b, y, tPtr, taskStart, myTasks);
            } else {
                NsDepthwiseConv2D::RunK3S1Padded<T, hasBias>(x, w, b, y, tPtr, taskStart, myTasks);
            }
        } else if constexpr (algoMode == 11U) {
            NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunDirect(x, w, b, y, tPtr, pipePtr);
        } else if constexpr (algoMode == 12U) {
            NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuard(x, w, b, y, tPtr, pipePtr);
        } else if constexpr (algoMode == 13U) {
            NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuardS2(x, w, b, y, tPtr, pipePtr);
        } else if constexpr (algoMode == 14U) {
            NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuardSingle(x, w, b, y, tPtr, pipePtr);
        } else if constexpr (algoMode == 15U) {
            NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunGuardS2Single(x, w, b, y, tPtr, pipePtr);
        } else if constexpr (algoMode == 16U) {
            NsDepthwiseConv2D::DepthwiseConv2DChannelVec<T, hasBias>::RunDirectSingle(x, w, b, y, tPtr, pipePtr);
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_82) {
            if (tPtr->hasBias != 0U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<half, true>::RunSub(x, w, b, y, tPtr, pipePtr);
            } else {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<half, false>::RunSub(x, w, b, y, tPtr, pipePtr);
            }
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SCH_MODE_83) {
            if (tPtr->hasBias != 0U) {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<float, true>::RunSub(x, w, b, y, tPtr, pipePtr);
            } else {
                NsDepthwiseConv2D::DepthwiseConv2DChannelVec<float, false>::RunSub(x, w, b, y, tPtr, pipePtr);
            }
        }
    }
}
