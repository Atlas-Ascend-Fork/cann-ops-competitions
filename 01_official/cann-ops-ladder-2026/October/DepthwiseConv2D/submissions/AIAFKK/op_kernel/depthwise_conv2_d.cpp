/*!
 * \file depthwise_conv2_d.cpp
 * \brief 设备入口。模板键选定计算族，layoutMode 只在该族内解释。偏移表紧随紧凑头部。
 */

#include <type_traits>
#include "lib/matmul_intf.h"
#include "dw2d_vec_common.h"
// 各专用内核依赖公共向量工具，入口统一解包后再分派。
#include "depthwise_conv2_d.h"
#include "depthwise_conv2_d_fast.h"
#include "dw2d_kernel_cube_fp32.h"
#include "dw2d_kernel_pw.h"
#include "dw2d_kernel_small.h"
#include "dw2d_group_window.h"
#include "dw2d_kernel_strided.h"
using namespace AscendC;

namespace
{
__aicore__ __attribute__((noinline)) void RunNchwHalfK3FallbackCold(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                    const DepthwiseConv2DTilingData* tilingData)
{
    NsDepthwiseConv2D::DepthwiseConv2D<half> op;
    if (tilingData->layoutMode == DwLayout::kSampledStrip)
        op.RunSampledPlanarStrips(x, w, b, y, tilingData);
    else if (tilingData->layoutMode == DwLayout::kPlanarStrip)
        op.RunPlanarStrips(x, w, b, y, tilingData);
    else
        op.RunNchwHalfAlternateStoreWb(x, w, b, y, tilingData);
}

__aicore__ __attribute__((noinline)) void RunNchwFloatK3NoBiasFast(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                   const DepthwiseConv2DTilingData* tilingData)
{
    NsDepthwiseConv2D::DepthwiseConv2D<float> op;
    op.template RunNchwAlternateStoreWb<false>(x, w, b, y, tilingData);
}

__aicore__ __attribute__((noinline)) void RunNchwFloatK3FallbackCold(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                     const DepthwiseConv2DTilingData* tilingData)
{
    NsDepthwiseConv2D::DepthwiseConv2D<float> op;
    if (tilingData->layoutMode == DwLayout::kSampledStrip)
        op.RunSampledPlanarStrips(x, w, b, y, tilingData);
    else if (tilingData->layoutMode == DwLayout::kPlanarStrip)
        op.RunPlanarStrips(x, w, b, y, tilingData);
    else
        op.template RunNchwAlternateStoreWb<true>(x, w, b, y, tilingData);
}

__aicore__ __attribute__((noinline)) void RunHalfRotK57FallbackCold(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                    const DepthwiseConv2DTilingData* tilingData)
{
    NsDepthwiseConv2D::DepthwiseConv2D<half> op;
    if (tilingData->kh == 5) {
        op.template RunNchwHalfAlternateStoreWb<5>(x, w, b, y, tilingData);
    } else {
        op.template RunNchwHalfAlternateStoreWb<7>(x, w, b, y, tilingData);
    }
}
} // namespace
enum class DepthwiseConv2DTilingKey : uint32_t {
    TILING_KEY_DEPTHWISECONV2D_MODE_0 = 0,
    TILING_KEY_DEPTHWISECONV2D_MODE_1 = 1,
    TILING_KEY_DEPTHWISECONV2D_TINY_HALF = DEPTHWISECONV2D_TPL_TINY_HALF,
    TILING_KEY_DEPTHWISECONV2D_TINY_FLOAT = DEPTHWISECONV2D_TPL_TINY_FLOAT,
};

template <uint32_t schMode>
__global__ __aicore__ void depthwise_conv2_d(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    // 框架按最大包分配容量；Host 为普通路径只传 64 B 头部，有索引时按实际长度传输。
    REGISTER_TILING_DEFAULT(GroupWindowPacket);
    GET_TILING_DATA_WITH_STRUCT(DepthwiseConv2DCompact64, compact64, tiling);
    DepthwiseConv2DTilingData tilingData;
    constexpr bool kAllowHugeGeom =
        (schMode == static_cast<uint32_t>(DepthwiseConv2DTilingKey::TILING_KEY_DEPTHWISECONV2D_MODE_0)) ||
        (schMode == static_cast<uint32_t>(DepthwiseConv2DTilingKey::TILING_KEY_DEPTHWISECONV2D_MODE_1));
    UnpackTiling64<kAllowHugeGeom>(compact64, tilingData);
    if constexpr (schMode == DEPTHWISECONV2D_TPL_SMALL_MAP_HALF || schMode == DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT) {
        using Elem = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_SMALL_MAP_HALF, half, float>;
        if (tilingData.layoutMode == kGroupWindowMode) {
            NsDepthwiseConv2D::RunGroupWindow<Elem>(x, w, b, y, tilingData, tiling + sizeof(compact64));
            return;
        }
        if (tilingData.layoutMode == kSmallMapOffsetsMode) {
            NsDepthwiseConv2D::RunSmallMapped<Elem, true>(x, w, b, y, &tilingData, tiling + sizeof(compact64));
            return;
        }
        if (tilingData.layoutMode == DwLayout::kMicroK3) {
            NsDepthwiseConv2D::RunMicroK3Single<Elem>(x, w, b, y, &tilingData);
            return;
        }
        if (tilingData.layoutMode == DwLayout::kUnalignedK3) {
            NsDepthwiseConv2D::RunSmallK3UnalignedZeroTable<Elem>(x, w, b, y, &tilingData);
            return;
        }
        if (tilingData.layoutMode == DwLayout::kUltraTiny) {
            NsDepthwiseConv2D::RunUltraTinyK3V3<Elem>(x, w, b, y, &tilingData);
            return;
        }
        if (tilingData.layoutMode == DwLayout::kAlignedAxpy) {
            if (tilingData.kh == 5)
                NsDepthwiseConv2D::RunFastL0W8<Elem, 5>(x, w, b, y, &tilingData);
            else
                NsDepthwiseConv2D::RunFastL0W8<Elem, 3>(x, w, b, y, &tilingData);
            return;
        }
        if (tilingData.layoutMode == DwLayout::kShiftedAxpy) {
            if (tilingData.kh == 5)
                NsDepthwiseConv2D::RunFastL0W4<Elem, 5>(x, w, b, y, &tilingData);
            else
                NsDepthwiseConv2D::RunFastL0W4<Elem, 3>(x, w, b, y, &tilingData);
            return;
        }
        if (tilingData.layoutMode == DwLayout::kBurstK3) {
            NsDepthwiseConv2D::RunBurstK3ZeroTPipe<Elem>(x, w, b, y, &tilingData);
        } else if (tilingData.layoutMode == DwLayout::kStripK3) {
            NsDepthwiseConv2D::RunStripK3ZeroTPipe<Elem>(x, w, b, y, &tilingData);
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_SMALL_MAP_HALF) {
            if (tilingData.layoutMode == DwLayout::kChannelBatchK3) {
                if (tilingData.w == tilingData.layoutWidth)
                    NsDepthwiseConv2D::RunChannelBatchK3ZeroTPipe<true>(x, w, b, y, &tilingData);
                else
                    NsDepthwiseConv2D::RunChannelBatchK3ZeroTPipe<false>(x, w, b, y, &tilingData);
            } else if (tilingData.layoutMode == DwLayout::kChannelBatchK5) {
                if (tilingData.w == tilingData.layoutWidth)
                    NsDepthwiseConv2D::RunChannelBatchK5ZeroTPipe<true>(x, w, b, y, &tilingData);
                else
                    NsDepthwiseConv2D::RunChannelBatchK5ZeroTPipe<false>(x, w, b, y, &tilingData);
            } else if (tilingData.layoutMode == DwLayout::kMapBurst) {
                NsDepthwiseConv2D::RunSmallMappedBurst<Elem>(x, w, b, y, &tilingData);
            } else {
                NsDepthwiseConv2D::RunSmallMapped<Elem>(x, w, b, y, &tilingData);
            }
        } else {
            if (tilingData.layoutMode == DwLayout::kBatchAxpy) {
                NsDepthwiseConv2D::RunFastL0BatchFusedK3Float(x, w, b, y, &tilingData);
            } else if (tilingData.layoutMode == DwLayout::kStreamK3) {
                NsDepthwiseConv2D::RunBurstK3StreamZeroTPipeFloat(x, w, b, y, &tilingData);
            } else if (tilingData.layoutMode == DwLayout::kMapBurst) {
                NsDepthwiseConv2D::RunSmallMappedBurst<Elem>(x, w, b, y, &tilingData);
            } else {
                NsDepthwiseConv2D::RunSmallMapped<Elem>(x, w, b, y, &tilingData);
            }
        }
        return;
    } else {
        if constexpr (schMode == DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_HALF) {
            NsDepthwiseConv2D::DepthwiseConv2DToeplitzLeanHalf op;
            op.Run(x, w, b, y, workspace, &tilingData);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_1_1_HALF) {
            NsDepthwiseConv2D::DepthwiseConv2DToeplitzLeanHalf op;
            op.Run1To1(x, w, b, y, workspace, &tilingData);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_AIC_ONLY_HALF) {
            NsDepthwiseConv2D::DepthwiseConv2DToeplitzLeanHalf op;
            op.RunAicOnly(x, w, b, y, workspace, &tilingData);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_AIC_ONLY_FLOAT) {
            NsDepthwiseConv2D::DepthwiseConv2DToeplitzCubeV2<float> op;
            op.RunAicOnly(x, w, b, y, workspace, &tilingData);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_S2_ALIGNED_HALF ||
                             schMode == DEPTHWISECONV2D_TPL_S2_ALIGNED_FLOAT) {
            using Elem = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_S2_ALIGNED_HALF, half, float>;
            if constexpr (schMode == DEPTHWISECONV2D_TPL_S2_ALIGNED_HALF) {
                if (tilingData.layoutMode == DwLayout::kStrideTwoBatch) {
                    if (tilingData.kh == 5)
                        NsDepthwiseConv2D::RunChannelBatchS2ZeroTPipe<5>(x, w, b, y, &tilingData);
                    else
                        NsDepthwiseConv2D::RunChannelBatchS2ZeroTPipe<3>(x, w, b, y, &tilingData);
                    return;
                }
            }
            if (tilingData.layoutMode == DwLayout::kStrideTwoBurst)
                NsDepthwiseConv2D::RunBurstS2K3ZeroTPipe<Elem>(x, w, b, y, &tilingData);
            else if (tilingData.kh == 3)
                NsDepthwiseConv2D::RunS2AlignedV3<Elem, 3>(x, w, b, y, &tilingData);
            else if (tilingData.kh == 5)
                NsDepthwiseConv2D::RunS2AlignedV3<Elem, 5>(x, w, b, y, &tilingData);
            else
                NsDepthwiseConv2D::RunS2AlignedV3<Elem, 7>(x, w, b, y, &tilingData);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_C16_STRIDED_HALF) {
            if (tilingData.stride == 1)
                NsDepthwiseConv2D::RunC16StridedHalf<0, true>(x, w, b, y, &tilingData);
            else if (tilingData.kh == 3)
                NsDepthwiseConv2D::RunC16StridedHalf<3, false>(x, w, b, y, &tilingData);
            else
                NsDepthwiseConv2D::RunC16StridedHalf<0, false>(x, w, b, y, &tilingData);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_S2_UNALIGNED_FLOAT) {
            if (tilingData.stride == 1)
                NsDepthwiseConv2D::RunC8StridedFloat<true>(x, w, b, y, &tilingData);
            else
                NsDepthwiseConv2D::RunC8StridedFloat<false>(x, w, b, y, &tilingData);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_TOEPLITZ_V2_1_1_FLOAT ||
                             schMode == DEPTHWISECONV2D_TPL_CUBE_PAIRED_WEIGHTS) {
            NsDepthwiseConv2D::DepthwiseConv2DToeplitzCubeV2<float> op;
            op.Run1To1(x, w, b, y, workspace, &tilingData, schMode == DEPTHWISECONV2D_TPL_CUBE_PAIRED_WEIGHTS);
            return;
        } else if constexpr (schMode == DEPTHWISECONV2D_TPL_TOEPLITZ_V2_HALF ||
                             schMode == DEPTHWISECONV2D_TPL_TOEPLITZ_V2_FLOAT) {
            using Elem = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_TOEPLITZ_V2_HALF, half, float>;
            NsDepthwiseConv2D::DepthwiseConv2DToeplitzCubeV2<Elem> op;
            op.Run(x, w, b, y, workspace, &tilingData);
            return;
        } else {
            if constexpr (schMode ==
                          static_cast<uint32_t>(DepthwiseConv2DTilingKey::TILING_KEY_DEPTHWISECONV2D_MODE_0)) {
                NsDepthwiseConv2D::DepthwiseConv2D<half> op;
                op.Init(x, w, b, y, &tilingData);
                op.Process();
            }
            if constexpr (schMode ==
                          static_cast<uint32_t>(DepthwiseConv2DTilingKey::TILING_KEY_DEPTHWISECONV2D_MODE_1)) {
                NsDepthwiseConv2D::DepthwiseConv2D<float> op;
                op.Init(x, w, b, y, &tilingData);
                op.Process();
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_AXIS_HALF || schMode == DEPTHWISECONV2D_TPL_AXIS_FLOAT) {
                using Element = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_AXIS_HALF, half, float>;
                if (tilingData.layoutMode == DwLayout::kAxisTranspose) {
                    NsDepthwiseConv2D::RunHorizTrans1D<Element>(x, w, b, y, &tilingData);
                } else if (tilingData.layoutMode == DwLayout::kPlaneTranspose) {
                    NsDepthwiseConv2D::RunTrans2DUnaligned<Element>(x, w, b, y, &tilingData);
                } else {
                    NsDepthwiseConv2D::DepthwiseConv2D<Element> op;
                    op.template RunTinyPaddedVector<true>(x, w, b, y, &tilingData);
                }
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_NCHW_HALF_K3_ALT) {
                if (tilingData.layoutMode == DwLayout::kContiguousShift) {
                    NsDepthwiseConv2D::RunContigBurstShifted<half, 3>(x, w, b, y, &tilingData);
                } else if (tilingData.layoutMode == DwLayout::kUnalignedShift) {
                    NsDepthwiseConv2D::RunUnalignedShiftedHalf<3>(x, w, b, y, &tilingData);
                } else {
                    RunNchwHalfK3FallbackCold(x, w, b, y, &tilingData);
                }
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_NCHW_K3_WB_FIRST) {
                if (tilingData.layoutMode == DwLayout::kContiguousShift) {
                    NsDepthwiseConv2D::RunContigBurstShifted<float, 3>(x, w, b, y, &tilingData);
                } else if (tilingData.layoutMode != DwLayout::kPlanarStrip &&
                           tilingData.layoutMode != DwLayout::kSampledStrip && !tilingData.hasBias) {
                    RunNchwFloatK3NoBiasFast(x, w, b, y, &tilingData);
                } else {
                    RunNchwFloatK3FallbackCold(x, w, b, y, &tilingData);
                }
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_HALF_ROT_WB_K57) {
                if (tilingData.layoutMode == DwLayout::kContiguousShift) {
                    if (tilingData.kh == 5) {
                        NsDepthwiseConv2D::RunContigBurstShifted<half, 5>(x, w, b, y, &tilingData);
                    } else {
                        NsDepthwiseConv2D::RunContigBurstShifted<half, 7>(x, w, b, y, &tilingData);
                    }
                } else {
                    RunHalfRotK57FallbackCold(x, w, b, y, &tilingData);
                }
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_PIPELINED_WINDOWS_HALF ||
                          schMode == DEPTHWISECONV2D_TPL_PIPELINED_WINDOWS_FLOAT) {
                using Element = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_PIPELINED_WINDOWS_HALF, half, float>;
                NsDepthwiseConv2D::DepthwiseConv2D<Element> op;
                op.RunPipelinedTailWindows(x, w, b, y, &tilingData);
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_C8_SLIDE_V2_HALF ||
                          schMode == DEPTHWISECONV2D_TPL_C8_SLIDE_V2_FLOAT) {
                using Element = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_C8_SLIDE_V2_HALF, half, float>;
                NsDepthwiseConv2D::DepthwiseConv2D<Element> op;
                op.RunC8SlideV2(x, w, b, y, &tilingData);
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_PW_FAST_HALF || schMode == DEPTHWISECONV2D_TPL_PW_FAST_FLOAT) {
                using Element = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_PW_FAST_HALF, half, float>;
                if (tilingData.layoutMode == DwLayout::kPwMini) {
                    NsDepthwiseConv2D::RunPwZeroTPipeMini<Element>(x, w, b, y, &tilingData);
                } else if (tilingData.layoutMode == DwLayout::kPwUnaligned) {
                    NsDepthwiseConv2D::RunPwUnalignedZeroTPipe<Element>(x, w, b, y, &tilingData);
                } else if (tilingData.layoutMode == DwLayout::kPwSampled) {
                    NsDepthwiseConv2D::RunPwStridedZeroTPipe<Element>(x, w, b, y, &tilingData);
                } else if (tilingData.layoutMode == DwLayout::kPwStream) {
                    NsDepthwiseConv2D::RunPwStreamZeroTPipe<Element>(x, w, b, y, &tilingData);
                } else if (tilingData.layoutMode == DwLayout::kPwSingleBurst) {
                    NsDepthwiseConv2D::RunPwFastV3Lean<Element>(x, w, b, y, &tilingData);
                } else {
                    NsDepthwiseConv2D::RunPwFastV3<Element>(x, w, b, y, &tilingData);
                }
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_ORDERED_DOT_V2_HALF ||
                          schMode == DEPTHWISECONV2D_TPL_ORDERED_DOT_V2_FLOAT) {
                using Element = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_ORDERED_DOT_V2_HALF, half, float>;
                NsDepthwiseConv2D::RunOrderedDotFastV3<Element>(x, w, b, y, &tilingData);
            }
            if constexpr (schMode == DEPTHWISECONV2D_TPL_TINY_FAST_HALF ||
                          schMode == DEPTHWISECONV2D_TPL_TINY_FAST_FLOAT) {
                using Element = std::conditional_t<schMode == DEPTHWISECONV2D_TPL_TINY_FAST_HALF, half, float>;
                if (tilingData.layoutMode == DwLayout::kTinyChannel) {
                    NsDepthwiseConv2D::RunTinyC16C8Fast<Element>(x, w, b, y, &tilingData);
                } else {
                    NsDepthwiseConv2D::RunTinyPaddedZeroTPipe<Element>(x, w, b, y, &tilingData);
                }
            }
        }
    }
}
