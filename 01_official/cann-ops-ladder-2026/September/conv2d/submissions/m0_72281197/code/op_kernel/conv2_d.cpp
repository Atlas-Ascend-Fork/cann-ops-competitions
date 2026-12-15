#include "conv2_d.h"
#include "conv2_d_tiling_key.h"
#include "lib/matmul_intf.h"
template <uint32_t schMode>
__global__ __aicore__ void conv2_d(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                   GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_BF16_IM2COL_CUBE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_IM2COL_CUBE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP32_IM2COL_CUBE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_POINTWISE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_LARGE_SPATIAL,
                     KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_KWIDE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_K9_GROUP4, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_N32, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_N32, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_SMALL, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_SMALL, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_MEDIUM_INPUT,
                     KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_KWIDE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_DILATED_K2_LOAD3D, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_N64, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_BF16_NATIVE_WIDE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_NATIVE_WIDE, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_SPLIT_K,
                     KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_SPATIAL_MAJOR,
                     KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(Conv2DTilingData);
    GET_TILING_DATA_WITH_STRUCT(Conv2DTilingData, tilingData, tiling);
    if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP32_IM2COL_CUBE) {
        AscendC::TPipe pipe;
        ScratchConv2D::CubeConvIm2Col<float, float, false> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_IM2COL_CUBE) {
        AscendC::TPipe pipe;
        ScratchConv2D::CubeConvIm2Col<half, half> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_BF16_IM2COL_CUBE) {
        AscendC::TPipe pipe;
        ScratchConv2D::CubeConvIm2Col<bfloat16_t, bfloat16_t> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_POINTWISE) {
        AscendC::TPipe pipe;
        ScratchConv2D::PointwiseGemm<half> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<half, 128U, 9U, 224U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_LARGE_SPATIAL) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<half, 128U, 9U, 224U, 1152U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_SPLIT_K) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<half, 128U, 9U, 224U, 1152U, true> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode ==
                         CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_SPATIAL_MAJOR) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<half, 128U, 9U, 224U, 1152U, false, true> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_KWIDE) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<half, 64U, 25U, 64U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_K9_GROUP4) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<half, 64U, 9U, 64U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_RUNTIME_LOAD3D_N32) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<half, 32U, 9U, 64U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_N32) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<bfloat16_t, 32U, 49U, 32U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_N64) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<bfloat16_t, 64U, 49U, 32U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_BF16_NATIVE_WIDE) {
        AscendC::TPipe pipe;
        ScratchConv2D::NativeWideConv<bfloat16_t, 49U, 1024U, 352U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_NATIVE_WIDE) {
        AscendC::TPipe pipe;
        ScratchConv2D::NativeWideConv<half, 49U, 1024U, 352U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_BF16_RUNTIME_LOAD3D_SMALL) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<bfloat16_t, 64U, 9U, 256U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_SMALL) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<float, 32U, 9U, 112U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_MEDIUM_INPUT) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<float, 32U, 9U, 112U, 256U, false, false, true> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP32_RUNTIME_LOAD3D_KWIDE) {
        AscendC::TPipe pipe;
        ScratchConv2D::RuntimeLoad3DConv<float, 32U, 25U, 64U, 256U> op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_LOW_OUTPUT_PARALLEL) {
        AscendC::TPipe pipe;
        ScratchConv2D::Fp16LowOutputParallel op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &tilingData,
                &pipe);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_DILATED_K2_LOAD3D) {
        AscendC::TPipe pipe;
        ScratchConv2D::Fp16DilatedK2Load3D op;
        op.Init(input, weight, bias, output, AscendC::GetUserWorkspace(workspace), &pipe,
                &tilingData);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP16_DIRECT) {
        ScratchConv2D::DirectConv2D<half, half> op;
        op.Init(input, weight, bias, output, &tilingData);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_FP32_DIRECT) {
        ScratchConv2D::DirectConv2D<float, float, false, 1U> op;
        op.Init(input, weight, bias, output, &tilingData);
        op.Process();
    } else if constexpr (schMode == CONV2D_TPL_SCH_MODE_BF16_DIRECT) {
        ScratchConv2D::DirectConv2D<bfloat16_t, bfloat16_t> op;
        op.Init(input, weight, bias, output, &tilingData);
        op.Process();
    }
}
