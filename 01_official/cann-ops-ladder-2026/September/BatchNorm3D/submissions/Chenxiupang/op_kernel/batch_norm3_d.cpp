/*!
 * \file batch_norm3_d.cpp
 * \brief BatchNorm3D 算子 kernel 入口
 */

#include "batch_norm3_d.h"

enum class BatchNorm3DTilingKey : uint32_t
{
    FP16_GENERIC = 0,
    FP32_GENERIC = 1,
    FP16_TINY = 2,
    FP32_TINY = 3,
    FP16_RESIDENT = 4,
    FP32_RESIDENT = 5,
    FP16_LARGE_RESIDENT = 6,
    FP32_TINY_SCALAR8 = 7,
    FP32_FULL_PACKED_PIPELINE = 8,
    FP32_TINY_BATCHED_CHANNELS = 9,
    FP16_MID_RESIDENT = 10,
    FP16_LARGE_HALF_AFFINE = 11,
    FP32_GENERIC_BATCHED_SIDEBANDS = 12,
    FP16_RESIDENT_OVERLAPPED_PARAMETERS = 13,
    FP16_RESIDENT_MASKED_PADDING = 14,
    FP32_TINY_BLOCK_GROUP_DIRECT_TILING = 15,
    FP16_TINY_DIRECT_TILING = 16,
    FP32_TINY_CHANNEL_GROUP_DIRECT_TILING = 17,
    FP16_SMALL_RESIDENT_DIRECT_TILING = 18,
    FP32_SMALL_RESIDENT_DIRECT_TILING = 19,
    FP16_MASKED_RESIDENT_DIRECT_TILING = 20,
    FP16_WIDE_MASKED_RESIDENT_DIRECT_TILING = 21,
    FP32_COMPACT_RESIDENT_DIRECT_TILING = 22,
};

__aicore__ inline void LoadResidentDirectTiling(
    BatchNorm3DTilingData &dst, GM_ADDR tiling)
{
    const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
    dst.batch = src->batch;
    dst.channels = src->channels;
    dst.spatial = src->spatial;
    dst.reductionElements = dst.batch * dst.spatial;
    dst.totalElements = dst.reductionElements * dst.channels;
    dst.epsilon = src->epsilon;
    dst.invReductionElements = src->invReductionElements;
}

template <uint32_t schMode>
__global__ __aicore__ void batch_norm3_d(GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y, GM_ADDR save_mean, GM_ADDR save_variance, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(BatchNorm3DTilingData);
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_TINY_BLOCK_GROUP_DIRECT_TILING)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        const uint32_t owner = AscendC::GetBlockIdx();
        if (owner == 0U) {
            // The resource gate guarantees four complete 32B channel blocks.
            BatchNorm3DTilingData tilingData;
            tilingData.channels = 4U;
            tilingData.totalElements = 32U;
            tilingData.batch = 1U;
            tilingData.spatial = 8U;
            tilingData.invReductionElements = 0.125F;
            tilingData.epsilon = src->epsilon;
            AscendC::InitSocState();
            NsBatchNorm3D::Fp32TinyStaticBatchNorm3D<true> op;
            op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
            op.Process();
        } else if (owner >= 4U && owner < src->channels) {
            BatchNorm3DTilingData tilingData;
            tilingData.channels = src->channels;
            tilingData.totalElements = tilingData.channels * 8U;
            tilingData.batch = 1U;
            tilingData.spatial = 8U;
            tilingData.invReductionElements = 0.125F;
            tilingData.epsilon = src->epsilon;
            AscendC::InitSocState();
            NsBatchNorm3D::Fp32TinyStaticBatchNorm3D<true, false> op;
            op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
            op.Process();
        }
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_TINY_DIRECT_TILING)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        if (AscendC::GetBlockIdx() >= src->channels) {
            return;
        }
        BatchNorm3DTilingData tilingData;
        tilingData.channels = src->channels;
        tilingData.spatial = src->spatial;
        tilingData.totalElements = tilingData.channels * tilingData.spatial;
        tilingData.invReductionElements = src->invReductionElements;
        tilingData.epsilon = src->epsilon;
        AscendC::InitSocState();
        NsBatchNorm3D::TinyStaticBatchNorm3D<half> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_TINY_CHANNEL_GROUP_DIRECT_TILING)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        const uint32_t owner = AscendC::GetBlockIdx();
        if (owner < 2U) {
            // Two packed owners cover the first sixteen 64-element channels.
            BatchNorm3DTilingData tilingData;
            tilingData.channels = 16U;
            tilingData.totalElements = 1024U;
            tilingData.invReductionElements = 1.0F / 64.0F;
            tilingData.epsilon = src->epsilon;
            AscendC::InitSocState();
            NsBatchNorm3D::Fp32TinyBatchedChannelsBatchNorm3D<2U> op;
            op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
            op.Process();
        } else if (owner + 14U < src->channels) {
            BatchNorm3DTilingData tilingData;
            tilingData.channels = src->channels;
            tilingData.totalElements = tilingData.channels * 64U;
            tilingData.spatial = 64U;
            tilingData.invReductionElements = 1.0F / 64.0F;
            tilingData.epsilon = src->epsilon;
            AscendC::InitSocState();
            NsBatchNorm3D::Fp32TinyStaticBatchNorm3D<false> op;
            op.Init(x, scale, offset, y, save_mean, save_variance,
                &tilingData, 14U);
            op.Process();
        }
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_SMALL_RESIDENT_DIRECT_TILING)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        if (AscendC::GetBlockIdx() >= src->channels) {
            return;
        }
        BatchNorm3DTilingData tilingData;
        LoadResidentDirectTiling(tilingData, tiling);
        tilingData.blockDim = 8U;
        AscendC::InitSocState();
        NsBatchNorm3D::Fp16ResidentBatchNorm3D<false, false, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.ProcessSingleChannel();
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_SMALL_RESIDENT_DIRECT_TILING)) {
        BatchNorm3DTilingData tilingData;
        LoadResidentDirectTiling(tilingData, tiling);
        tilingData.blockDim = 8U;
        AscendC::InitSocState();
        NsBatchNorm3D::Fp32ResidentBatchNorm3D<false, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_COMPACT_RESIDENT_DIRECT_TILING)) {
        BatchNorm3DTilingData tilingData;
        LoadResidentDirectTiling(tilingData, tiling);
        tilingData.blockDim =
            reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling)->blockDim;
        AscendC::InitSocState();
        NsBatchNorm3D::Fp32ResidentBatchNorm3D<false> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_MASKED_RESIDENT_DIRECT_TILING)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        if (AscendC::GetBlockIdx() >= src->channels) {
            return;
        }
        BatchNorm3DTilingData tilingData;
        LoadResidentDirectTiling(tilingData, tiling);
        tilingData.blockDim = (tilingData.channels + 7U) / 8U * 8U;
        AscendC::InitSocState();
        NsBatchNorm3D::Fp16ResidentBatchNorm3D<false, false, true, false, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.ProcessSingleChannel();
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_RESIDENT_OVERLAPPED_PARAMETERS)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        if (AscendC::GetBlockIdx() >= src->channels) {
            return;
        }
        BatchNorm3DTilingData tilingData;
        LoadResidentDirectTiling(tilingData, tiling);
        tilingData.blockDim = src->blockDim;
        AscendC::InitSocState();
        NsBatchNorm3D::Fp16ResidentBatchNorm3D<false, false, true, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        if (tilingData.blockDim >= tilingData.channels) {
            op.ProcessSingleChannel();
        } else {
            op.Process();
        }
    } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_WIDE_MASKED_RESIDENT_DIRECT_TILING)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        if (AscendC::GetBlockIdx() >= src->channels) {
            return;
        }
        BatchNorm3DTilingData tilingData;
        LoadResidentDirectTiling(tilingData, tiling);
        tilingData.blockDim = 8U;
        AscendC::InitSocState();
        NsBatchNorm3D::Fp16ResidentBatchNorm3D<false, false, true,
            false, false, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.ProcessSingleChannel();
    } else if constexpr (
        schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_LARGE_RESIDENT) ||
        schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_MID_RESIDENT) ||
        schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_LARGE_HALF_AFFINE)) {
        const auto *src = reinterpret_cast<const __gm__ BatchNorm3DTilingData *>(tiling);
        if (AscendC::GetBlockIdx() >= src->channels) {
            return;
        }
        BatchNorm3DTilingData tilingData;
        LoadResidentDirectTiling(tilingData, tiling);
        tilingData.blockDim = src->blockDim;
        AscendC::InitSocState();
        if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_MID_RESIDENT)) {
            NsBatchNorm3D::Fp16ResidentBatchNorm3D<true, true, true,
                false, false, false, true> op;
            op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
            op.Process();
        } else if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_LARGE_RESIDENT)) {
            NsBatchNorm3D::Fp16ResidentBatchNorm3D<true, false, true,
                false, false, false, true> op;
            op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
            op.Process();
        } else {
            NsBatchNorm3D::Fp16ResidentBatchNorm3D<true, false, true,
                false, false, false, false, true> op;
            op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
            op.Process();
        }
    } else {
        GET_TILING_DATA_WITH_STRUCT(BatchNorm3DTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_TINY)) {
        AscendC::InitSocState();
        NsBatchNorm3D::TinyStaticBatchNorm3D<half> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_TINY)) {
        AscendC::InitSocState();
        NsBatchNorm3D::Fp32TinyStaticBatchNorm3D<false> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_TINY_SCALAR8)) {
        AscendC::InitSocState();
        NsBatchNorm3D::Fp32TinyStaticBatchNorm3D<true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_TINY_BATCHED_CHANNELS)) {
        AscendC::InitSocState();
        NsBatchNorm3D::Fp32TinyBatchedChannelsBatchNorm3D<4U> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_RESIDENT)) {
        AscendC::InitSocState();
        NsBatchNorm3D::Fp16ResidentBatchNorm3D<false, false, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_RESIDENT_MASKED_PADDING)) {
        AscendC::InitSocState();
        NsBatchNorm3D::Fp16ResidentBatchNorm3D<false, false, true, false, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_RESIDENT)) {
        AscendC::InitSocState();
        NsBatchNorm3D::Fp32ResidentBatchNorm3D<false> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_FULL_PACKED_PIPELINE)) {
        AscendC::InitSocState();
        NsBatchNorm3D::Fp32ResidentBatchNorm3D<true, true> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP16_GENERIC)) {
        NsBatchNorm3D::BatchNorm3D<half> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_GENERIC)) {
        NsBatchNorm3D::BatchNorm3D<float> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BatchNorm3DTilingKey::FP32_GENERIC_BATCHED_SIDEBANDS)) {
        NsBatchNorm3D::BatchNorm3D<float> op;
        op.Init(x, scale, offset, y, save_mean, save_variance, &tilingData);
        op.Process();
    }
    }
}

// The generated entry follows this source. BN3D only uses per-core UB, so its
// workspace argument needs no system setup or user-workspace adjustment.
namespace AscendC {
__aicore__ inline void BatchNorm3DNoWorkspaceSetup(GM_ADDR) {}
__aicore__ inline GM_ADDR BatchNorm3DUnusedWorkspace(GM_ADDR workspace)
{
    return workspace;
}
} // namespace AscendC

#define SetSysWorkspaceForce BatchNorm3DNoWorkspaceSetup
#define GetUserWorkspace BatchNorm3DUnusedWorkspace
