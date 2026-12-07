/*!
 * \file batch_norm3_d.h
 * \brief NCDHW BatchNorm3D owner-path kernel.
 */

#ifndef BATCH_NORM3D_H
#define BATCH_NORM3D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "batch_norm3_d_tiling_data.h"
#include "batch_norm3_d_tiling_key.h"

namespace NsBatchNorm3D {

using namespace AscendC;

constexpr int32_t BLOCK_BYTES = 32;
constexpr int32_t TINY_STATIC_MAX_ELEMENTS = 64;
constexpr int32_t REDUCE_SRC_REP_STRIDE = BLOCK_BYTES / sizeof(float);
constexpr uint32_t TINY_SLOT0_ADDR = 0U;
constexpr uint32_t TINY_SLOT1_ADDR = 512U;
constexpr uint32_t TINY_SLOT2_ADDR = 1024U;
constexpr uint32_t TINY_SLOT3_ADDR = 1536U;
constexpr uint32_t TINY_SLOT4_ADDR = 2048U;
constexpr uint32_t TINY_SLOT5_ADDR = 2304U;
constexpr int32_t TINY_STATIC_MAX_CHANNELS = 64;
constexpr uint8_t TINY_EVENT_IO = 0U;
constexpr uint8_t TINY_EVENT_REDUCE = 1U;
constexpr uint8_t FP32_EVENT_OUTPUT_SLOT0 = 2U;
constexpr uint8_t FP32_EVENT_OUTPUT_SLOT1 = 3U;
constexpr uint8_t FP32_EVENT_INPUT_PREFETCH = 4U;
constexpr uint32_t FP32_TINY_BATCHED_MAX_CHANNELS = 64U;
constexpr uint32_t FP32_TINY_BATCHED_SPATIAL = 64U;
constexpr uint32_t FP32_TINY_BATCHED_MAX_ELEMENTS =
    FP32_TINY_BATCHED_MAX_CHANNELS * FP32_TINY_BATCHED_SPATIAL;
constexpr uint32_t FP32_TINY_BATCHED_VALUE_ADDR = 0U;
constexpr uint32_t FP32_TINY_BATCHED_WORK_ADDR = 16U * 1024U;
constexpr uint32_t FP32_TINY_BATCHED_MEAN_ADDR = 32U * 1024U;
constexpr uint32_t FP32_TINY_BATCHED_VARIANCE_ADDR =
    FP32_TINY_BATCHED_MEAN_ADDR + FP32_TINY_BATCHED_MAX_CHANNELS * sizeof(float);
constexpr uint32_t FP32_TINY_BATCHED_SCALE_ADDR =
    FP32_TINY_BATCHED_VARIANCE_ADDR + FP32_TINY_BATCHED_MAX_CHANNELS * sizeof(float);
constexpr uint32_t FP32_TINY_BATCHED_OFFSET_ADDR =
    FP32_TINY_BATCHED_SCALE_ADDR + FP32_TINY_BATCHED_MAX_CHANNELS * sizeof(float);
constexpr uint32_t FP16_RESIDENT_MAX_ELEMENTS = 27648U;
constexpr uint32_t FP16_RESIDENT_RAW_ADDR = 0U;
constexpr uint32_t FP16_RESIDENT_VALUE_ADDR = 56U * 1024U;
constexpr uint32_t FP16_RESIDENT_REDUCE_ADDR = 168U * 1024U;
constexpr uint32_t FP16_RESIDENT_SCALE_ADDR =
    FP16_RESIDENT_REDUCE_ADDR + 2U * BLOCK_BYTES;
constexpr uint32_t FP16_RESIDENT_OFFSET_ADDR =
    FP16_RESIDENT_SCALE_ADDR + BLOCK_BYTES;
constexpr uint32_t FP16_RESIDENT_MEAN_ADDR =
    FP16_RESIDENT_OFFSET_ADDR + BLOCK_BYTES;
constexpr uint32_t FP16_RESIDENT_VARIANCE_ADDR =
    FP16_RESIDENT_MEAN_ADDR + BLOCK_BYTES;
constexpr uint32_t FP16_MID_VALUE_ADDR = 0U;
constexpr uint32_t FP16_MID_RAW_ADDR = 112U * 1024U;
constexpr uint32_t FP16_MID_REDUCE_ADDR = 190U * 1024U;
constexpr uint32_t FP16_MID_SCALE_ADDR =
    FP16_MID_REDUCE_ADDR + 2U * BLOCK_BYTES;
constexpr uint32_t FP16_MID_OFFSET_ADDR = FP16_MID_SCALE_ADDR + BLOCK_BYTES;
constexpr uint32_t FP16_MID_MEAN_ADDR = FP16_MID_OFFSET_ADDR + BLOCK_BYTES;
constexpr uint32_t FP16_MID_VARIANCE_ADDR = FP16_MID_MEAN_ADDR + BLOCK_BYTES;
constexpr uint8_t FP16_EVENT_PARAMETER = 2U;
constexpr uint8_t FP16_EVENT_PREFETCH = 3U;
constexpr uint32_t FP32_RESIDENT_MAX_ELEMENTS = 8192U;
constexpr uint32_t FP32_RESIDENT_RAW_ADDR = 0U;
constexpr uint32_t FP32_RESIDENT_VALUE_ADDR = 32U * 1024U;
constexpr uint32_t FP32_RESIDENT_REDUCE_ADDR = 64U * 1024U;
#if ORIG_DTYPE_X == DT_FLOAT
constexpr uint32_t FP32_TRIPLE_BUFFER2_ADDR = 64U * 1024U;
constexpr uint32_t FP32_TRIPLE_REDUCE_ADDR = 96U * 1024U;
constexpr uint32_t FP32_RESIDENT_MAX_OWNED_CHANNELS = 128U;
constexpr uint32_t FP32_TRIPLE_SCALE_ADDR =
    FP32_TRIPLE_REDUCE_ADDR + 16U * BLOCK_BYTES;
constexpr uint32_t FP32_TRIPLE_OFFSET_ADDR = FP32_TRIPLE_SCALE_ADDR +
    FP32_RESIDENT_MAX_OWNED_CHANNELS * sizeof(float);
constexpr uint32_t FP32_TRIPLE_MEAN_ADDR = FP32_TRIPLE_OFFSET_ADDR +
    FP32_RESIDENT_MAX_OWNED_CHANNELS * sizeof(float);
constexpr uint32_t FP32_TRIPLE_VARIANCE_ADDR = FP32_TRIPLE_MEAN_ADDR +
    FP32_RESIDENT_MAX_OWNED_CHANNELS * sizeof(float);
constexpr uint32_t FP32_RESIDENT_SCALE_ADDR =
    FP32_RESIDENT_REDUCE_ADDR + 16U * BLOCK_BYTES;
constexpr uint32_t FP32_RESIDENT_OFFSET_ADDR = FP32_RESIDENT_SCALE_ADDR +
    FP32_RESIDENT_MAX_OWNED_CHANNELS * sizeof(float);
constexpr uint32_t FP32_RESIDENT_MEAN_ADDR = FP32_RESIDENT_OFFSET_ADDR +
    FP32_RESIDENT_MAX_OWNED_CHANNELS * sizeof(float);
constexpr uint32_t FP32_RESIDENT_VARIANCE_ADDR = FP32_RESIDENT_MEAN_ADDR +
    FP32_RESIDENT_MAX_OWNED_CHANNELS * sizeof(float);
#endif
#line 37

__aicore__ inline bool NeedsCenteredAffine(
    float mean, float variance, float epsilon, float normalizationScale)
{
    const float translated = mean * normalizationScale;
    return mean * mean > 256.0F * (variance + epsilon) ||
        translated > 64.0F || translated < -64.0F;
}

__aicore__ inline bool NeedsSplitAffine(float normalizationScale)
{
    return normalizationScale > 1.0e30F ||
        normalizationScale < -1.0e30F;
}

__aicore__ inline void MultiplyByNormalizationScale(
    const LocalTensor<float>& local, uint32_t count,
    float normalizationScale, float inverseStandardDeviation,
    float scale)
{
    if (NeedsSplitAffine(normalizationScale)) {
        Muls(local, local, inverseStandardDeviation, count);
        PipeBarrier<PIPE_V>();
        Muls(local, local, scale, count);
    } else {
        Muls(local, local, normalizationScale, count);
    }
}

template <typename T>
class TinyStaticBatchNorm3D {
public:
    __aicore__ inline TinyStaticBatchNorm3D() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y,
        GM_ADDR saveMean, GM_ADDR saveVariance,
        const BatchNorm3DTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        xGm_.SetGlobalBuffer((__gm__ T*)x, tiling_->totalElements);
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale, tiling_->channels);
        offsetGm_.SetGlobalBuffer((__gm__ float*)offset, tiling_->channels);
        yGm_.SetGlobalBuffer((__gm__ T*)y, tiling_->totalElements);
        saveMeanGm_.SetGlobalBuffer((__gm__ float*)saveMean, tiling_->channels);
        saveVarianceGm_.SetGlobalBuffer((__gm__ float*)saveVariance, tiling_->channels);
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tiling_->channels) {
            return;
        }
        const uint32_t count = static_cast<uint32_t>(tiling_->spatial);
        const uint64_t gmOffset = blockIdx_ * tiling_->spatial;
        LocalTensor<T> ioLocal(
            TPosition::VECCALC, TINY_SLOT0_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> valueLocal(
            TPosition::VECCALC, TINY_SLOT1_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> workLocal(
            TPosition::VECCALC, TINY_SLOT2_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, TINY_SLOT3_ADDR, 2 * BLOCK_BYTES / sizeof(float));
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, TINY_SLOT4_ADDR, TINY_STATIC_MAX_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, TINY_SLOT5_ADDR, TINY_STATIC_MAX_CHANNELS);

        DataCopyPad(ioLocal, xGm_[gmOffset],
            {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        DataCopyPad(scaleLocal, scaleGm_,
            {1, static_cast<uint16_t>(tiling_->channels * sizeof(float)), 0, 0},
            {false, 0, 0, 0});
        DataCopyPad(offsetLocal, offsetGm_,
            {1, static_cast<uint16_t>(tiling_->channels * sizeof(float)), 0, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        if constexpr (sizeof(T) == sizeof(float)) {
            Adds(valueLocal, ioLocal, 0.0F, count);
        } else {
            Cast(valueLocal, ioLocal, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();

        WholeReduceSum(reduceLocal, valueLocal, static_cast<int32_t>(count),
            1, 1, 1, REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        const float sum = reduceLocal.GetValue(0);
        const float countFloat = static_cast<float>(static_cast<int32_t>(count));
        const bool rescaleMean = !(sum < 3.0e38F && sum > -3.0e38F);
        float tileMean = sum / countFloat;
        if (rescaleMean) {
            Muls(workLocal, valueLocal,
                tiling_->invReductionElements, count);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(reduceLocal, workLocal,
                static_cast<int32_t>(count), 1, 1, 1,
                REDUCE_SRC_REP_STRIDE);
            SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            tileMean = reduceLocal.GetValue(0);
        }
        Adds(workLocal, valueLocal, -tileMean, count);
        PipeBarrier<PIPE_V>();
        Mul(workLocal, workLocal, workLocal, count);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(reduceLocal, workLocal, static_cast<int32_t>(count),
            1, 1, 1, REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        const float variance = reduceLocal.GetValue(0) / countFloat;
        const float mean = rescaleMean ? tileMean :
            sum * tiling_->invReductionElements;

        const DataCopyExtParams scalarCopy{
            1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        reduceLocal.SetValue(0, mean);
        reduceLocal.SetValue(BLOCK_BYTES / sizeof(float), variance);
        SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        DataCopyPad(saveMeanGm_[blockIdx_], reduceLocal, scalarCopy);
        DataCopyPad(saveVarianceGm_[blockIdx_],
            reduceLocal[BLOCK_BYTES / sizeof(float)], scalarCopy);
        SetFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);

        WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        const float scale = scaleLocal.GetValue(blockIdx_);
        const float offset = offsetLocal.GetValue(blockIdx_);
        const float inverseStandardDeviation = 1.0F / sqrt(variance + tiling_->epsilon);
        const float normalizationScale = inverseStandardDeviation * scale;
        const float normalizationOffset = offset - mean * normalizationScale;
        const bool splitAffine = NeedsSplitAffine(normalizationScale);
        const bool useCenteredAffine = splitAffine || NeedsCenteredAffine(
            mean, variance, tiling_->epsilon, normalizationScale);
        if (useCenteredAffine) {
            Adds(valueLocal, valueLocal, -mean, count);
            PipeBarrier<PIPE_V>();
        }
        if (splitAffine) {
            Muls(valueLocal, valueLocal,
                inverseStandardDeviation, count);
            PipeBarrier<PIPE_V>();
            Muls(valueLocal, valueLocal, scale, count);
        } else {
            Muls(valueLocal, valueLocal, normalizationScale, count);
        }
        PipeBarrier<PIPE_V>();
        Adds(valueLocal, valueLocal,
            useCenteredAffine ? offset : normalizationOffset, count);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == sizeof(float)) {
            Adds(ioLocal, valueLocal, 0.0F, count);
        } else {
            Cast(ioLocal, valueLocal, OutputRoundMode(), count);
        }
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        DataCopyPad(yGm_[gmOffset], ioLocal,
            {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
    }

private:
    __aicore__ inline RoundMode OutputRoundMode() const
    {
#if __CCE_AICORE__ == 220 || __CCE_AICORE__ == 310 || \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        return RoundMode::CAST_RINT;
#else
        return RoundMode::CAST_NONE;
#endif
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> offsetGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveVarianceGm_;
    const BatchNorm3DTilingData* tiling_ = nullptr;
    uint64_t blockIdx_ = 0U;
};

template <bool UseScalar8, bool EnableBlockGroup = true>
class Fp32TinyStaticBatchNorm3D {
public:
    __aicore__ inline Fp32TinyStaticBatchNorm3D() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y,
        GM_ADDR saveMean, GM_ADDR saveVariance,
        const BatchNorm3DTilingData* tilingData,
        uint32_t channelOffset = 0U)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx() + channelOffset;
        xGm_.SetGlobalBuffer((__gm__ float*)x, tiling_->totalElements);
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale, tiling_->channels);
        offsetGm_.SetGlobalBuffer((__gm__ float*)offset, tiling_->channels);
        yGm_.SetGlobalBuffer((__gm__ float*)y, tiling_->totalElements);
        saveMeanGm_.SetGlobalBuffer((__gm__ float*)saveMean, tiling_->channels);
        saveVarianceGm_.SetGlobalBuffer((__gm__ float*)saveVariance, tiling_->channels);
    }

    __aicore__ inline void Process()
    {
        bool useBlockGrouped = false;
        if constexpr (UseScalar8 && EnableBlockGroup) {
            useBlockGrouped = tiling_->batch == 1U &&
                tiling_->channels <= 8U && tiling_->spatial == 8U;
        }
        if (useBlockGrouped) {
            if (blockIdx_ == 0U) {
                ProcessBlockGrouped();
            }
        } else {
        if (blockIdx_ >= tiling_->channels) {
            return;
        }
        const uint32_t count = static_cast<uint32_t>(tiling_->spatial);
        const uint64_t gmOffset = blockIdx_ * tiling_->spatial;
        LocalTensor<float> valueLocal(
            TPosition::VECCALC, TINY_SLOT0_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> workLocal(
            TPosition::VECCALC, TINY_SLOT1_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, TINY_SLOT2_ADDR, 2 * BLOCK_BYTES / sizeof(float));
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, TINY_SLOT4_ADDR, TINY_STATIC_MAX_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, TINY_SLOT5_ADDR, TINY_STATIC_MAX_CHANNELS);

        const DataCopyExtParams parameterCopy{
            1, static_cast<uint32_t>(tiling_->channels * sizeof(float)), 0, 0, 0};
        DataCopyPad(valueLocal, xGm_[gmOffset],
            {1, static_cast<uint16_t>(count * sizeof(float)), 0, 0},
            {false, 0, 0, 0});
        DataCopyPad(scaleLocal, scaleGm_, parameterCopy, {false, 0, 0, 0});
        DataCopyPad(offsetLocal, offsetGm_, parameterCopy, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        if constexpr (UseScalar8) {
            constexpr uint32_t scalarCount = REDUCE_SRC_REP_STRIDE;
            float sum = 0.0F;
#pragma unroll
            for (uint32_t index = 0U; index < scalarCount; ++index) {
                sum += valueLocal.GetValue(index);
            }
            float mean = sum * tiling_->invReductionElements;
            if (!(sum < 3.0e38F && sum > -3.0e38F)) {
                mean = 0.0F;
#pragma unroll
                for (uint32_t index = 0U; index < scalarCount; ++index) {
                    mean += valueLocal.GetValue(index) *
                        tiling_->invReductionElements;
                }
            }
            float varianceSum = 0.0F;
#pragma unroll
            for (uint32_t index = 0U; index < scalarCount; ++index) {
                const float centered = valueLocal.GetValue(index) - mean;
                varianceSum += centered * centered;
            }
            const float variance = varianceSum * tiling_->invReductionElements;
            const DataCopyExtParams scalarCopy{
                1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            reduceLocal.SetValue(0, mean);
            reduceLocal.SetValue(BLOCK_BYTES / sizeof(float), variance);
            SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
            DataCopyPad(saveMeanGm_[blockIdx_], reduceLocal, scalarCopy);
            DataCopyPad(saveVarianceGm_[blockIdx_],
                reduceLocal[BLOCK_BYTES / sizeof(float)], scalarCopy);

            const float scale = scaleLocal.GetValue(blockIdx_);
            const float offset = offsetLocal.GetValue(blockIdx_);
            const float inverseStandardDeviation =
                1.0F / sqrt(variance + tiling_->epsilon);
#pragma unroll
            for (uint32_t index = 0U; index < scalarCount; ++index) {
                float normalized = valueLocal.GetValue(index) - mean;
                normalized *= inverseStandardDeviation;
                normalized *= scale;
                valueLocal.SetValue(index, normalized + offset);
            }
            SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
            DataCopyPad(yGm_[gmOffset], valueLocal,
                {1, static_cast<uint16_t>(count * sizeof(float)), 0, 0});
        } else {
        WholeReduceSum(reduceLocal, valueLocal, static_cast<int32_t>(count),
            1, 1, 1, REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        const float sum = reduceLocal.GetValue(0);
        const float countFloat = static_cast<float>(static_cast<int32_t>(count));
        const bool rescaleMean = !(sum < 3.0e38F && sum > -3.0e38F);
        float tileMean = sum / countFloat;
        if (rescaleMean) {
            Muls(workLocal, valueLocal,
                tiling_->invReductionElements, count);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(reduceLocal, workLocal,
                static_cast<int32_t>(count), 1, 1, 1,
                REDUCE_SRC_REP_STRIDE);
            SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            tileMean = reduceLocal.GetValue(0);
        }
        Adds(workLocal, valueLocal, -tileMean, count);
        PipeBarrier<PIPE_V>();
        Mul(workLocal, workLocal, workLocal, count);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(reduceLocal, workLocal, static_cast<int32_t>(count),
            1, 1, 1, REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        const float variance = reduceLocal.GetValue(0) / countFloat;
        const float mean = rescaleMean ? tileMean :
            sum * tiling_->invReductionElements;

        const DataCopyExtParams scalarCopy{
            1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        reduceLocal.SetValue(0, mean);
        reduceLocal.SetValue(BLOCK_BYTES / sizeof(float), variance);
        SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        DataCopyPad(saveMeanGm_[blockIdx_], reduceLocal, scalarCopy);
        DataCopyPad(saveVarianceGm_[blockIdx_],
            reduceLocal[BLOCK_BYTES / sizeof(float)], scalarCopy);
        SetFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);

        const float scale = scaleLocal.GetValue(blockIdx_);
        const float offset = offsetLocal.GetValue(blockIdx_);
        const float inverseStandardDeviation = 1.0F / sqrt(variance + tiling_->epsilon);
        const float normalizationScale = inverseStandardDeviation * scale;
        const float normalizationOffset = offset - mean * normalizationScale;
        const bool splitAffine = NeedsSplitAffine(normalizationScale);
        const bool useCenteredAffine = splitAffine || NeedsCenteredAffine(
            mean, variance, tiling_->epsilon, normalizationScale);
        if (useCenteredAffine) {
            Adds(valueLocal, valueLocal, -mean, count);
            PipeBarrier<PIPE_V>();
        }
        if (splitAffine) {
            Muls(valueLocal, valueLocal,
                inverseStandardDeviation, count);
            PipeBarrier<PIPE_V>();
            Muls(valueLocal, valueLocal, scale, count);
        } else {
            Muls(valueLocal, valueLocal, normalizationScale, count);
        }
        PipeBarrier<PIPE_V>();
        Adds(valueLocal, valueLocal,
            useCenteredAffine ? offset : normalizationOffset, count);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        DataCopyPad(yGm_[gmOffset], valueLocal,
            {1, static_cast<uint16_t>(count * sizeof(float)), 0, 0});
        }
        }
    }

private:
    __aicore__ inline void ProcessBlockGrouped() const
    {
        const uint32_t channels = static_cast<uint32_t>(tiling_->channels);
        constexpr uint32_t spatial = 8U;
        const uint32_t totalElements = channels * spatial;
        LocalTensor<float> valueLocal(
            TPosition::VECCALC, TINY_SLOT0_ADDR, 64U);
        LocalTensor<float> workLocal(
            TPosition::VECCALC, TINY_SLOT1_ADDR, 128U);
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, TINY_SLOT2_ADDR, 64U);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, TINY_SLOT3_ADDR, 64U);
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, TINY_SLOT4_ADDR, TINY_STATIC_MAX_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, TINY_SLOT5_ADDR, TINY_STATIC_MAX_CHANNELS);
        const DataCopyExtParams valueCopy{
            1U, totalElements * static_cast<uint32_t>(sizeof(float)),
            0U, 0U, 0U};
        const DataCopyExtParams parameterCopy{
            1U, channels * static_cast<uint32_t>(sizeof(float)),
            0U, 0U, 0U};
        DataCopyPad(valueLocal, xGm_, valueCopy, {false, 0U, 0U, 0.0F});
        DataCopyPad(scaleLocal, scaleGm_, parameterCopy,
            {false, 0U, 0U, 0.0F});
        DataCopyPad(offsetLocal, offsetGm_, parameterCopy,
            {false, 0U, 0U, 0.0F});
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);

        Muls(workLocal, valueLocal, tiling_->invReductionElements,
            totalElements);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(meanLocal, workLocal, 1,
            static_cast<int32_t>(totalElements), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Brcb(workLocal, meanLocal, 1U, {1U, 8U});
        PipeBarrier<PIPE_V>();
        Sub(workLocal, valueLocal, workLocal, totalElements);
        PipeBarrier<PIPE_V>();
        Mul(workLocal, workLocal, workLocal, totalElements);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(varianceLocal, workLocal, 1,
            static_cast<int32_t>(totalElements), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(varianceLocal, varianceLocal,
            tiling_->invReductionElements, channels);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        DataCopyPad(saveMeanGm_, meanLocal, parameterCopy);
        DataCopyPad(saveVarianceGm_, varianceLocal, parameterCopy);
        SetFlag<HardEvent::MTE3_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE3_V>(TINY_EVENT_IO);
        Brcb(workLocal, meanLocal, 1U, {1U, 8U});
        PipeBarrier<PIPE_V>();
        Sub(valueLocal, valueLocal, workLocal, totalElements);
        PipeBarrier<PIPE_V>();
        Adds(workLocal, varianceLocal, tiling_->epsilon, channels);
        PipeBarrier<PIPE_V>();
        Sqrt(workLocal, workLocal, channels);
        PipeBarrier<PIPE_V>();
        Adds(meanLocal, scaleLocal, 0.0F, channels);
        PipeBarrier<PIPE_V>();
        Duplicate(scaleLocal, 1.0F, channels);
        PipeBarrier<PIPE_V>();
        Div(scaleLocal, scaleLocal, workLocal, channels);
        PipeBarrier<PIPE_V>();
        Brcb(workLocal, scaleLocal, 1U, {1U, 8U});
        PipeBarrier<PIPE_V>();
        Mul(valueLocal, valueLocal, workLocal, totalElements);
        PipeBarrier<PIPE_V>();
        Brcb(workLocal, meanLocal, 1U, {1U, 8U});
        Brcb(workLocal[64U], offsetLocal, 1U, {1U, 8U});
        PipeBarrier<PIPE_V>();
        FusedMulAdd(valueLocal, workLocal, workLocal[64U], totalElements);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        DataCopyPad(yGm_, valueLocal, valueCopy);
    }

    GlobalTensor<float> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> offsetGm_;
    GlobalTensor<float> yGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveVarianceGm_;
    const BatchNorm3DTilingData* tiling_ = nullptr;
    uint64_t blockIdx_ = 0U;
};

template <uint32_t ActiveOwners>
class Fp32TinyBatchedChannelsBatchNorm3D {
public:
    __aicore__ inline Fp32TinyBatchedChannelsBatchNorm3D() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y,
        GM_ADDR saveMean, GM_ADDR saveVariance,
        const BatchNorm3DTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        xGm_.SetGlobalBuffer((__gm__ float*)x, tiling_->totalElements);
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale, tiling_->channels);
        offsetGm_.SetGlobalBuffer((__gm__ float*)offset, tiling_->channels);
        yGm_.SetGlobalBuffer((__gm__ float*)y, tiling_->totalElements);
        saveMeanGm_.SetGlobalBuffer((__gm__ float*)saveMean, tiling_->channels);
        saveVarianceGm_.SetGlobalBuffer((__gm__ float*)saveVariance, tiling_->channels);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t activeOwners = ActiveOwners;
        if (blockIdx_ >= activeOwners) {
            return;
        }
        const uint32_t channels = static_cast<uint32_t>(tiling_->channels);
        const uint32_t channelsPerOwner =
            (channels + activeOwners - 1U) / activeOwners;
        const uint32_t channelBegin =
            static_cast<uint32_t>(blockIdx_) * channelsPerOwner;
        if (channelBegin >= channels) {
            return;
        }
        const uint32_t channelEndCandidate = channelBegin + channelsPerOwner;
        const uint32_t channelEnd =
            channelEndCandidate < channels ? channelEndCandidate : channels;
        const uint32_t ownedChannels = channelEnd - channelBegin;
        const uint32_t totalElements =
            ownedChannels * FP32_TINY_BATCHED_SPATIAL;
        const uint64_t gmOffset =
            static_cast<uint64_t>(channelBegin) * FP32_TINY_BATCHED_SPATIAL;
        LocalTensor<float> valueLocal(
            TPosition::VECCALC, FP32_TINY_BATCHED_VALUE_ADDR,
            FP32_TINY_BATCHED_MAX_ELEMENTS);
        LocalTensor<float> workLocal(
            TPosition::VECCALC, FP32_TINY_BATCHED_WORK_ADDR,
            FP32_TINY_BATCHED_MAX_ELEMENTS);
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_TINY_BATCHED_MEAN_ADDR,
            FP32_TINY_BATCHED_MAX_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_TINY_BATCHED_VARIANCE_ADDR,
            FP32_TINY_BATCHED_MAX_CHANNELS);
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_TINY_BATCHED_SCALE_ADDR,
            FP32_TINY_BATCHED_MAX_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_TINY_BATCHED_OFFSET_ADDR,
            FP32_TINY_BATCHED_MAX_CHANNELS);

        const DataCopyExtParams valueCopy{
            1, totalElements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        const DataCopyExtParams parameterCopy{
            1, ownedChannels * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(valueLocal, xGm_[gmOffset], valueCopy, {false, 0, 0, 0});
        const bool useVectorAffine = ActiveOwners <= 2U && ownedChannels == 8U;
        if (useVectorAffine) {
            SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        }
        DataCopyPad(scaleLocal, scaleGm_[channelBegin], parameterCopy,
            {false, 0, 0, 0});
        DataCopyPad(offsetLocal, offsetGm_[channelBegin], parameterCopy,
            {false, 0, 0, 0});
        if (useVectorAffine) {
            SetFlag<HardEvent::MTE2_V>(TINY_EVENT_REDUCE);
        } else {
            SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
            SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        }
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        if (!useVectorAffine) {
            WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        }

        if (useVectorAffine) {
            constexpr uint32_t vectorElements =
                8U * FP32_TINY_BATCHED_SPATIAL;
            constexpr uint32_t broadcastOffset = vectorElements;
            Muls(workLocal, valueLocal,
                tiling_->invReductionElements, vectorElements);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(meanLocal, workLocal,
                static_cast<int32_t>(FP32_TINY_BATCHED_SPATIAL), 8, 1, 1,
                REDUCE_SRC_REP_STRIDE);
            PipeBarrier<PIPE_V>();
            Brcb(workLocal[broadcastOffset], meanLocal, 1U, {1U, 8U});
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams centerParams{8U, 8U, 1U,
                1U, 1U, 0U};
            Sub(workLocal, valueLocal, workLocal[broadcastOffset],
                64U, 8U, centerParams);
            PipeBarrier<PIPE_V>();
            Mul(valueLocal, workLocal, workLocal, vectorElements);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(varianceLocal, valueLocal,
                static_cast<int32_t>(FP32_TINY_BATCHED_SPATIAL), 8, 1, 1,
                REDUCE_SRC_REP_STRIDE);
            PipeBarrier<PIPE_V>();
            Muls(varianceLocal, varianceLocal,
                tiling_->invReductionElements, 8U);
            PipeBarrier<PIPE_V>();
            Adds(valueLocal, varianceLocal, tiling_->epsilon, 8U);
            PipeBarrier<PIPE_V>();
            Sqrt(valueLocal, valueLocal, 8U);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_REDUCE);
            Brcb(workLocal[broadcastOffset], scaleLocal,
                1U, {1U, 8U});
            PipeBarrier<PIPE_V>();
            Duplicate(scaleLocal, 1.0F, 8U);
            PipeBarrier<PIPE_V>();
            Div(scaleLocal, scaleLocal, valueLocal, 8U);
            PipeBarrier<PIPE_V>();
            Brcb(workLocal[broadcastOffset + 128U], scaleLocal,
                1U, {1U, 8U});
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams normalizeParams{8U, 8U, 1U,
                1U, 1U, 0U};
            Mul(workLocal, workLocal,
                workLocal[broadcastOffset + 128U],
                64U, 8U, normalizeParams);
            PipeBarrier<PIPE_V>();
            Brcb(workLocal[broadcastOffset + 256U], offsetLocal,
                1U, {1U, 8U});
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams affineParams{8U, 1U, 1U,
                1U, 0U, 0U};
            FusedMulAdd(workLocal, workLocal[broadcastOffset],
                workLocal[broadcastOffset + 256U], 64U, 8U, affineParams);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
            DataCopyPad(saveMeanGm_[channelBegin], meanLocal, parameterCopy);
            DataCopyPad(saveVarianceGm_[channelBegin], varianceLocal,
                parameterCopy);
            DataCopyPad(yGm_[gmOffset], workLocal, valueCopy);
            return;
        }

        Mul(workLocal, valueLocal, valueLocal, totalElements);
        WholeReduceSum(meanLocal, valueLocal,
            static_cast<int32_t>(FP32_TINY_BATCHED_SPATIAL),
            static_cast<int32_t>(ownedChannels), 1, 1, REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(varianceLocal, workLocal,
            static_cast<int32_t>(FP32_TINY_BATCHED_SPATIAL),
            static_cast<int32_t>(ownedChannels), 1, 1, REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        if (useVectorAffine) {
            WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_REDUCE);
        }
        bool anyCentered = false;
        for (uint32_t channel = 0U; channel < ownedChannels; ++channel) {
            const float trialMean = meanLocal.GetValue(channel) *
                tiling_->invReductionElements;
            const float trialVariance = varianceLocal.GetValue(channel) *
                tiling_->invReductionElements - trialMean * trialMean;
            const float scaledMean =
                trialMean * scaleLocal.GetValue(channel);
            anyCentered = anyCentered || !(trialVariance > 0.0F) ||
                trialMean * trialMean > 256.0F * trialVariance ||
                scaledMean * scaledMean >
                    4096.0F * (trialVariance + tiling_->epsilon);
        }
        const bool takeVectorAffine = useVectorAffine && !anyCentered;
        if (takeVectorAffine) {
            Muls(meanLocal, meanLocal, tiling_->invReductionElements,
                ownedChannels);
            Muls(varianceLocal, varianceLocal, tiling_->invReductionElements,
                ownedChannels);
            PipeBarrier<PIPE_V>();
            Mul(workLocal, meanLocal, meanLocal, ownedChannels);
            PipeBarrier<PIPE_V>();
            Sub(varianceLocal, varianceLocal, workLocal, ownedChannels);
            PipeBarrier<PIPE_V>();
            Maxs(varianceLocal, varianceLocal, 0.0F, ownedChannels);
            PipeBarrier<PIPE_V>();
            Adds(workLocal, varianceLocal, tiling_->epsilon, ownedChannels);
            PipeBarrier<PIPE_V>();
            Sqrt(workLocal, workLocal, ownedChannels);
            PipeBarrier<PIPE_V>();
            Div(scaleLocal, scaleLocal, workLocal, ownedChannels);
            PipeBarrier<PIPE_V>();
            Mul(workLocal, meanLocal, scaleLocal, ownedChannels);
            PipeBarrier<PIPE_V>();
            Sub(offsetLocal, offsetLocal, workLocal, ownedChannels);
            PipeBarrier<PIPE_V>();
            Brcb(workLocal, scaleLocal, ownedChannels / 8U, {1U, 8U});
            Brcb(workLocal[128U], offsetLocal, ownedChannels / 8U, {1U, 8U});
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams affineParams{8U, 1U, 1U,
                1U, 0U, 0U};
            FusedMulAdd(valueLocal, workLocal, workLocal[128U],
                64U, 8U, affineParams);
        } else {
            for (uint32_t channel = 0U; channel < ownedChannels; ++channel) {
                const uint32_t localOffset =
                    channel * FP32_TINY_BATCHED_SPATIAL;
                const float rawSum = meanLocal.GetValue(channel);
                float mean = rawSum * tiling_->invReductionElements;
                if (!(rawSum < 3.0e38F && rawSum > -3.0e38F)) {
                    Muls(workLocal[localOffset], valueLocal[localOffset],
                        tiling_->invReductionElements,
                        FP32_TINY_BATCHED_SPATIAL);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(meanLocal[channel], workLocal[localOffset],
                        static_cast<int32_t>(FP32_TINY_BATCHED_SPATIAL),
                        1, 1, 1, REDUCE_SRC_REP_STRIDE);
                    SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                    WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                    mean = meanLocal.GetValue(channel);
                }
                float variance = varianceLocal.GetValue(channel) *
                    tiling_->invReductionElements - mean * mean;
                const bool useCentered = !(variance > 0.0F) ||
                    mean * mean > 256.0F * variance;
                if (useCentered) {
                    Adds(workLocal[localOffset], valueLocal[localOffset],
                        -mean, FP32_TINY_BATCHED_SPATIAL);
                    PipeBarrier<PIPE_V>();
                    Mul(workLocal[localOffset], workLocal[localOffset],
                        workLocal[localOffset], FP32_TINY_BATCHED_SPATIAL);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(varianceLocal[channel], workLocal[localOffset],
                        static_cast<int32_t>(FP32_TINY_BATCHED_SPATIAL),
                        1, 1, 1, REDUCE_SRC_REP_STRIDE);
                    SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                    WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                    variance = varianceLocal.GetValue(channel) *
                        tiling_->invReductionElements;
                }
                variance = variance < 0.0F ? 0.0F : variance;
                const float inverseStandardDeviation =
                    1.0F / sqrt(variance + tiling_->epsilon);
                const float normalizationScale =
                    inverseStandardDeviation * scaleLocal.GetValue(channel);
                const float offset = offsetLocal.GetValue(channel);
                const float normalizationOffset =
                    offset - mean * normalizationScale;
                const bool splitAffine = NeedsSplitAffine(normalizationScale);
                const bool useCenteredAffine = useCentered || splitAffine || NeedsCenteredAffine(
                    mean, variance, tiling_->epsilon, normalizationScale);
                meanLocal.SetValue(channel, mean);
                varianceLocal.SetValue(channel, variance);
                if (useCenteredAffine) {
                    Adds(valueLocal[localOffset], valueLocal[localOffset],
                        -mean, FP32_TINY_BATCHED_SPATIAL);
                    PipeBarrier<PIPE_V>();
                }
                if (splitAffine) {
                    Muls(valueLocal[localOffset], valueLocal[localOffset],
                        inverseStandardDeviation,
                        FP32_TINY_BATCHED_SPATIAL);
                    PipeBarrier<PIPE_V>();
                    Muls(valueLocal[localOffset], valueLocal[localOffset],
                        scaleLocal.GetValue(channel),
                        FP32_TINY_BATCHED_SPATIAL);
                } else {
                    Muls(valueLocal[localOffset], valueLocal[localOffset],
                        normalizationScale, FP32_TINY_BATCHED_SPATIAL);
                }
                PipeBarrier<PIPE_V>();
                Adds(valueLocal[localOffset], valueLocal[localOffset],
                    useCenteredAffine ? offset : normalizationOffset,
                    FP32_TINY_BATCHED_SPATIAL);
            }
        }
        PipeBarrier<PIPE_V>();
        if (!takeVectorAffine) {
            SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        }
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
        if (!takeVectorAffine) {
            WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        }
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
        DataCopyPad(saveMeanGm_[channelBegin], meanLocal, parameterCopy);
        DataCopyPad(saveVarianceGm_[channelBegin], varianceLocal, parameterCopy);
        DataCopyPad(yGm_[gmOffset], valueLocal, valueCopy);
    }

private:
    GlobalTensor<float> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> offsetGm_;
    GlobalTensor<float> yGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveVarianceGm_;
    const BatchNorm3DTilingData* tiling_ = nullptr;
    uint64_t blockIdx_ = 0U;
};

template <bool UseFullAffine, bool UseMidLayout = false,
    bool UseHalfAffine = false, bool OverlapInputParameters = false,
    bool UseMaskedPaddingVariance = false,
    bool UseWideMaskedPaddingVariance = false,
    bool EnablePingPong = false,
    bool EnableLargePrefetch = false>
class Fp16ResidentBatchNorm3D {
public:
    static_assert(!EnablePingPong || UseFullAffine);
    static_assert(!EnableLargePrefetch ||
        (UseFullAffine && UseHalfAffine && !UseMidLayout));
    __aicore__ inline Fp16ResidentBatchNorm3D() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y,
        GM_ADDR saveMean, GM_ADDR saveVariance,
        const BatchNorm3DTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        xGm_.SetGlobalBuffer((__gm__ half*)x, tiling_->totalElements);
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale, tiling_->channels);
        offsetGm_.SetGlobalBuffer((__gm__ float*)offset, tiling_->channels);
        yGm_.SetGlobalBuffer((__gm__ half*)y, tiling_->totalElements);
        saveMeanGm_.SetGlobalBuffer((__gm__ float*)saveMean, tiling_->channels);
        saveVarianceGm_.SetGlobalBuffer((__gm__ float*)saveVariance, tiling_->channels);
    }

    __aicore__ inline void Process()
    {
        const bool contiguousOwners = UseFullAffine && !UseMidLayout &&
            tiling_->channels >= tiling_->blockDim;
        const uint64_t channelBegin = contiguousOwners ?
            tiling_->channels * blockIdx_ / tiling_->blockDim : blockIdx_;
        const uint64_t channelEnd = contiguousOwners ?
            tiling_->channels * (blockIdx_ + 1U) / tiling_->blockDim :
            tiling_->channels;
        const uint64_t channelStep = contiguousOwners ? 1U :
            tiling_->blockDim;
        const uint64_t rawBytes = tiling_->batch * AlignedSpatial() *
            sizeof(half);
        const uint64_t rawCapacity = UseMidLayout ?
            FP16_MID_REDUCE_ADDR - FP16_MID_RAW_ADDR :
            FP16_RESIDENT_VALUE_ADDR - FP16_RESIDENT_RAW_ADDR;
        // Alternate input buffers only when both fit before the next UB region.
        const bool usePingPong = EnablePingPong && UseFullAffine &&
            2U * rawBytes <= rawCapacity;
        const uint64_t packedCount = tiling_->batch * AlignedSpatial();
        const uint64_t paddedCount = (packedCount + 63U) / 64U * 64U;
        const uint64_t reductionScratchBytes =
            paddedCount / 64U * 8U * sizeof(float);
        const bool useAlternateLarge = EnableLargePrefetch &&
            !usePingPong &&
            rawBytes <= FP16_RESIDENT_VALUE_ADDR &&
            FP16_MID_RAW_ADDR + rawBytes <= FP16_RESIDENT_REDUCE_ADDR &&
            packedCount * sizeof(float) <= FP16_MID_RAW_ADDR &&
            paddedCount * sizeof(float) + reductionScratchBytes >
                FP16_RESIDENT_REDUCE_ADDR - FP16_RESIDENT_VALUE_ADDR;
        bool inputPrefetched = false;
        nextInputInValue_ = false;
        uint32_t channelOrdinal = 0U;
        for (uint64_t channel = channelBegin; channel < channelEnd;
             channel += channelStep, ++channelOrdinal) {
            const uint64_t nextChannel = channel + channelStep;
            const bool prefetchNext =
                UseFullAffine && nextChannel < channelEnd;
            ProcessChannel(channel, inputPrefetched,
                nextChannel, prefetchNext, usePingPong,
                (channelOrdinal & 1U) != 0U, useAlternateLarge);
            inputPrefetched = prefetchNext;
        }
    }

    __aicore__ inline void ProcessSingleChannel()
    {
        ProcessChannel(blockIdx_, false, 0U, false, false, false, false);
    }

private:
    __aicore__ inline uint32_t AlignedSpatial() const
    {
        constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(half);
        return static_cast<uint32_t>(
            (tiling_->spatial + elementsPerBlock - 1U) / elementsPerBlock *
            elementsPerBlock);
    }

    __aicore__ inline float ReduceCount(
        const LocalTensor<float>& srcLocal, uint32_t count,
        uint32_t valueAddr) const
    {
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC,
            UseMidLayout ? FP16_MID_REDUCE_ADDR : FP16_RESIDENT_REDUCE_ADDR,
            2 * BLOCK_BYTES / sizeof(float));
        if constexpr (UseMidLayout) {
            // The mid layout has free UB after the populated float values.
            constexpr uint32_t elementsPerRepeat = 64U;
            constexpr uint32_t partialsPerRepeat = 8U;
            constexpr uint32_t maxRepeats = 255U;
            if (count >= 4096U && count % elementsPerRepeat == 0U) {
                LocalTensor<float> partialLocal(
                    TPosition::VECCALC,
                    FP16_MID_VALUE_ADDR + count * sizeof(float),
                    count / elementsPerRepeat * partialsPerRepeat);
                const uint32_t repeats = count / elementsPerRepeat;
                for (uint32_t done = 0U; done < repeats;) {
                    const uint32_t chunk = repeats - done > maxRepeats ?
                        maxRepeats : repeats - done;
                    BlockReduceSum(partialLocal[done * partialsPerRepeat],
                        srcLocal[done * elementsPerRepeat],
                        static_cast<int32_t>(chunk),
                        static_cast<int32_t>(elementsPerRepeat), 1, 1,
                        REDUCE_SRC_REP_STRIDE);
                    done += chunk;
                }
                PipeBarrier<PIPE_V>();
                set_mask_count();
                set_vector_mask(0U, repeats * partialsPerRepeat);
                vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(partialLocal.GetPhyAddr()),
                    1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
                SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                int64_t accumulator = get_acc_val();
                set_mask_norm();
                set_vector_mask(static_cast<uint64_t>(-1),
                    static_cast<uint64_t>(-1));
                return *(reinterpret_cast<float*>(&accumulator));
            }
        } else if constexpr (UseHalfAffine) {
            // Keep the partial sums after the populated float values when UB permits.
            constexpr uint32_t elementsPerRepeat = 64U;
            constexpr uint32_t partialsPerRepeat = 8U;
            constexpr uint32_t maxRepeats = 255U;
            const uint32_t nextAddr = valueAddr == FP16_MID_VALUE_ADDR ?
                FP16_MID_RAW_ADDR : FP16_RESIDENT_REDUCE_ADDR;
            const uint32_t paddedCount =
                (count + elementsPerRepeat - 1U) /
                elementsPerRepeat * elementsPerRepeat;
            const uint32_t partialCount =
                paddedCount / elementsPerRepeat * partialsPerRepeat;
            constexpr uint32_t postSidebandScratchAddr = 176U * 1024U;
            static_assert(postSidebandScratchAddr +
                FP16_RESIDENT_MAX_ELEMENTS / elementsPerRepeat *
                    partialsPerRepeat * sizeof(float) <=
                FP16_MID_REDUCE_ADDR);
            const uint32_t valueScratchAddr =
                valueAddr + paddedCount * sizeof(float);
            const bool valueScratchFits =
                valueScratchAddr + partialCount * sizeof(float) <= nextAddr;
            const bool postSidebandScratchFits =
                postSidebandScratchAddr + partialCount * sizeof(float) <=
                    FP16_MID_REDUCE_ADDR;
            if (count >= 8192U &&
                paddedCount <= FP16_RESIDENT_MAX_ELEMENTS &&
                (valueScratchFits || postSidebandScratchFits)) {
                if (paddedCount > count) {
                    LocalTensor<float> paddingLocal(
                        TPosition::VECCALC,
                        valueAddr + count * sizeof(float),
                        paddedCount - count);
                    Duplicate(paddingLocal, 0.0F, paddedCount - count);
                    PipeBarrier<PIPE_V>();
                }
                LocalTensor<float> partialLocal(
                    TPosition::VECCALC,
                    valueScratchFits ? valueScratchAddr :
                        postSidebandScratchAddr,
                    partialCount);
                const uint32_t repeats = paddedCount / elementsPerRepeat;
                for (uint32_t done = 0U; done < repeats;) {
                    const uint32_t chunk = repeats - done > maxRepeats ?
                        maxRepeats : repeats - done;
                    BlockReduceSum(partialLocal[done * partialsPerRepeat],
                        srcLocal[done * elementsPerRepeat],
                        static_cast<int32_t>(chunk),
                        static_cast<int32_t>(elementsPerRepeat), 1, 1,
                        REDUCE_SRC_REP_STRIDE);
                    done += chunk;
                }
                PipeBarrier<PIPE_V>();
                set_mask_count();
                set_vector_mask(0U, repeats * partialsPerRepeat);
                vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(partialLocal.GetPhyAddr()),
                    1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
                SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                int64_t accumulator = get_acc_val();
                set_mask_norm();
                set_vector_mask(static_cast<uint64_t>(-1),
                    static_cast<uint64_t>(-1));
                return *(reinterpret_cast<float*>(&accumulator));
            }
        }
        set_mask_count();
        set_vector_mask(0U, count);
        vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(srcLocal.GetPhyAddr()),
            1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        int64_t accumulator = get_acc_val();
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        return *(reinterpret_cast<float*>(&accumulator));
    }

    __aicore__ inline void CopyIn(
        LocalTensor<half>& rawLocal, uint64_t channel,
        uint32_t alignedSpatial) const
    {
        const uint8_t rightPadding = static_cast<uint8_t>(
            alignedSpatial - tiling_->spatial);
        const uint32_t sourceStride = static_cast<uint32_t>(
            (tiling_->channels - 1U) * tiling_->spatial * sizeof(half));
        DataCopyPad(rawLocal, xGm_[channel * tiling_->spatial],
            {static_cast<uint16_t>(tiling_->batch),
                static_cast<uint32_t>(tiling_->spatial * sizeof(half)),
                sourceStride, 0U, 0U},
            {true, 0U, rightPadding, static_cast<half>(0.0F)});
    }

    __aicore__ inline void CopyOut(
        const LocalTensor<half>& rawLocal, uint64_t channel) const
    {
        const uint32_t destinationStride = static_cast<uint32_t>(
            (tiling_->channels - 1U) * tiling_->spatial * sizeof(half));
        DataCopyPad(yGm_[channel * tiling_->spatial], rawLocal,
            {static_cast<uint16_t>(tiling_->batch),
                static_cast<uint32_t>(tiling_->spatial * sizeof(half)),
                0U, destinationStride, 0U});
        SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
    }

    __aicore__ inline void EnsureResidentInput(
        LocalTensor<half>& rawLocal, uint64_t channel,
        uint32_t alignedSpatial, bool inputPrefetched) const
    {
        if (!inputPrefetched) {
            CopyIn(rawLocal, channel, alignedSpatial);
            SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
            if constexpr (!OverlapInputParameters) {
                WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
            }
        }
    }

    __aicore__ inline void ProcessChannel(
        uint64_t channel, bool inputPrefetched,
        uint64_t nextChannel, bool prefetchNext,
        bool usePingPong, bool alternateRaw, bool useAlternateLarge)
    {
        constexpr uint32_t baseRawAddr =
            UseMidLayout ? FP16_MID_RAW_ADDR : FP16_RESIDENT_RAW_ADDR;
        constexpr uint32_t baseValueAddr =
            UseMidLayout ? FP16_MID_VALUE_ADDR : FP16_RESIDENT_VALUE_ADDR;
        const uint32_t rawAddr = useAlternateLarge && alternateRaw ?
            FP16_MID_RAW_ADDR : baseRawAddr;
        const uint32_t valueAddr = useAlternateLarge && alternateRaw ?
            FP16_MID_VALUE_ADDR : baseValueAddr;
        constexpr uint32_t reduceAddr =
            UseMidLayout ? FP16_MID_REDUCE_ADDR : FP16_RESIDENT_REDUCE_ADDR;
        constexpr uint32_t scaleAddr =
            UseMidLayout ? FP16_MID_SCALE_ADDR : FP16_RESIDENT_SCALE_ADDR;
        constexpr uint32_t offsetAddr =
            UseMidLayout ? FP16_MID_OFFSET_ADDR : FP16_RESIDENT_OFFSET_ADDR;
        constexpr uint32_t meanAddr =
            UseMidLayout ? FP16_MID_MEAN_ADDR : FP16_RESIDENT_MEAN_ADDR;
        constexpr uint32_t varianceAddr =
            UseMidLayout ? FP16_MID_VARIANCE_ADDR : FP16_RESIDENT_VARIANCE_ADDR;
        const uint32_t alignedSpatial = AlignedSpatial();
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * alignedSpatial);
        const uint32_t rawBufferBytes = packedCount * sizeof(half);
        LocalTensor<half> rawLocal(
            TPosition::VECCALC,
            rawAddr + (usePingPong && alternateRaw ? rawBufferBytes : 0U),
            packedCount);
        LocalTensor<float> valueLocal(
            TPosition::VECCALC, valueAddr,
            FP16_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, reduceAddr,
            2 * BLOCK_BYTES / sizeof(float));
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, scaleAddr,
            BLOCK_BYTES / sizeof(float));
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, offsetAddr,
            BLOCK_BYTES / sizeof(float));
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, meanAddr,
            BLOCK_BYTES / sizeof(float));
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, varianceAddr,
            BLOCK_BYTES / sizeof(float));
        const uint32_t spatial = static_cast<uint32_t>(tiling_->spatial);
        const float countFloat = static_cast<float>(
            static_cast<int32_t>(tiling_->reductionElements));

        if constexpr (EnableLargePrefetch) {
            if (inputPrefetched && nextInputInValue_) {
                // The prior output must release rawLocal before the UB copy.
                WaitFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
                if (!useAlternateLarge) {
                    LocalTensor<half> prefetchedRaw(
                        TPosition::VECCALC, valueAddr, packedCount);
                    DataCopy(rawLocal, prefetchedRaw, packedCount);
                    PipeBarrier<PIPE_V>();
                }
                nextInputInValue_ = false;
            }
        }
        EnsureResidentInput(rawLocal, channel, alignedSpatial, inputPrefetched);
        const DataCopyExtParams scalarCopy{
            1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(scaleLocal, scaleGm_[channel], scalarCopy, {false, 0, 0, 0});
        DataCopyPad(offsetLocal, offsetGm_[channel], scalarCopy, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(FP16_EVENT_PARAMETER);
        if constexpr (OverlapInputParameters) {
            if (!inputPrefetched) {
                WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
            }
        }
        Cast(valueLocal, rawLocal, RoundMode::CAST_NONE, packedCount);
        PipeBarrier<PIPE_V>();
        const float mean = ReduceCount(valueLocal, packedCount,
            valueAddr) / countFloat;
        float variance = 0.0F;
        if constexpr (UseFullAffine) {
#if ORIG_DTYPE_X == DT_FLOAT
            Mul(valueLocal, valueLocal, valueLocal, packedCount);
            PipeBarrier<PIPE_V>();
            const float secondMoment =
                ReduceCount(valueLocal, packedCount, valueAddr) / countFloat;
#else
            float secondMoment = 0.0F;
            if constexpr (UseHalfAffine) {
                Mul(valueLocal, valueLocal, valueLocal, packedCount);
                PipeBarrier<PIPE_V>();
                secondMoment = ReduceCount(valueLocal, packedCount,
                    valueAddr) /
                    countFloat;
            } else {
                constexpr uint32_t scratchElements = UseMidLayout ?
                    (FP16_MID_REDUCE_ADDR - FP16_MID_RAW_ADDR) / sizeof(float) :
                    FP16_RESIDENT_VALUE_ADDR / sizeof(float);
                LocalTensor<float> workLocal(
                    TPosition::VECCALC, rawAddr, scratchElements);
                const uint32_t firstCount =
                    packedCount < scratchElements ? packedCount : scratchElements;
                Mul(workLocal, valueLocal, valueLocal, firstCount);
                PipeBarrier<PIPE_V>();
                float secondMomentSum = ReduceCount(workLocal, firstCount,
                    valueAddr);
                if (firstCount < packedCount) {
                    const uint32_t tailCount = packedCount - firstCount;
                    Mul(workLocal, valueLocal[firstCount], valueLocal[firstCount], tailCount);
                    PipeBarrier<PIPE_V>();
                    secondMomentSum += ReduceCount(workLocal, tailCount,
                        valueAddr);
                }
                secondMoment = secondMomentSum / countFloat;
            }
#endif
            variance = secondMoment - mean * mean;
            if (!(variance > 0.0F) || mean * mean > 256.0F * variance) {
                Cast(valueLocal, rawLocal, RoundMode::CAST_NONE, packedCount);
                PipeBarrier<PIPE_V>();
                for (uint64_t n = 0U; n < tiling_->batch; ++n) {
                    Adds(valueLocal[n * alignedSpatial],
                        valueLocal[n * alignedSpatial], -mean, spatial);
                }
                PipeBarrier<PIPE_V>();
                for (uint64_t n = 0U; n < tiling_->batch; ++n) {
                    Mul(valueLocal[n * alignedSpatial],
                        valueLocal[n * alignedSpatial],
                        valueLocal[n * alignedSpatial], spatial);
                }
                PipeBarrier<PIPE_V>();
                variance = ReduceCount(valueLocal, packedCount,
                    valueAddr) / countFloat;
            }
            variance = variance < 0.0F ? 0.0F : variance;
        } else {
            constexpr uint32_t fp32ElementsPerBlock = BLOCK_BYTES / sizeof(float);
            bool useCenteredVariance = true;
            if constexpr (UseHalfAffine) {
                Mul(valueLocal, valueLocal, valueLocal, packedCount);
                PipeBarrier<PIPE_V>();
                variance = ReduceCount(valueLocal, packedCount,
                    valueAddr) / countFloat -
                    mean * mean;
                useCenteredVariance = !(variance > 0.0F) ||
                    mean * mean > 256.0F * variance;
                if (useCenteredVariance) {
                    Cast(valueLocal, rawLocal, RoundMode::CAST_NONE, packedCount);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (useCenteredVariance) {
                if constexpr (UseMaskedPaddingVariance || UseWideMaskedPaddingVariance) {
                    if constexpr (UseWideMaskedPaddingVariance) {
                        const uint32_t padding = alignedSpatial - spatial;
                        uint64_t tailMask[2] = {
                            ((1ULL << padding) - 1ULL) << (16U - padding), 0ULL};
                        Duplicate(valueLocal[alignedSpatial - 2U * fp32ElementsPerBlock],
                            mean, tailMask, static_cast<uint8_t>(tiling_->batch),
                            1U, static_cast<uint8_t>(alignedSpatial / fp32ElementsPerBlock));
                    } else {
                        uint64_t tailMask[2] = {0xFEULL, 0ULL};
                        Duplicate(valueLocal[alignedSpatial - fp32ElementsPerBlock],
                            mean, tailMask, static_cast<uint8_t>(tiling_->batch),
                            1U, static_cast<uint8_t>(alignedSpatial / fp32ElementsPerBlock));
                    }
                    PipeBarrier<PIPE_V>();
                    Adds(valueLocal, valueLocal, -mean, packedCount);
                    PipeBarrier<PIPE_V>();
                    Mul(valueLocal, valueLocal, valueLocal, packedCount);
                } else {
                    for (uint64_t n = 0U; n < tiling_->batch; ++n) {
                        Adds(valueLocal[n * alignedSpatial], valueLocal[n * alignedSpatial],
                            -mean, spatial);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint64_t n = 0U; n < tiling_->batch; ++n) {
                        Mul(valueLocal[n * alignedSpatial], valueLocal[n * alignedSpatial],
                            valueLocal[n * alignedSpatial], spatial);
                    }
                }
                PipeBarrier<PIPE_V>();
                variance = ReduceCount(valueLocal, packedCount,
                    valueAddr) / countFloat;
            }
            variance = variance < 0.0F ? 0.0F : variance;
        }

        WaitFlag<HardEvent::MTE2_S>(FP16_EVENT_PARAMETER);
        const float scale = scaleLocal.GetValue(0);
        const float offset = offsetLocal.GetValue(0);

        meanLocal.SetValue(0, mean);
        varianceLocal.SetValue(0, variance);
        SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        DataCopyPad(saveMeanGm_[channel], meanLocal, scalarCopy);
        DataCopyPad(saveVarianceGm_[channel], varianceLocal, scalarCopy);
        const float inverseStandardDeviation =
            1.0F / sqrt(variance + tiling_->epsilon);

#if ORIG_DTYPE_X == DT_FLOAT
        Cast(valueLocal, rawLocal, RoundMode::CAST_NONE, packedCount);
        PipeBarrier<PIPE_V>();
        const float normalizationScale = inverseStandardDeviation * scale;
        const float normalizationOffset = offset - mean * normalizationScale;
        Muls(valueLocal, valueLocal, normalizationScale, packedCount);
        PipeBarrier<PIPE_V>();
        Adds(valueLocal, valueLocal, normalizationOffset, packedCount);
        PipeBarrier<PIPE_V>();
        Cast(rawLocal, valueLocal, RoundMode::CAST_NONE, packedCount);
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        CopyOut(rawLocal, channel);
#else
        const float normalizationScale = inverseStandardDeviation * scale;
        const float normalizationOffset = offset - mean * normalizationScale;
        const bool useCenteredAffine = NeedsSplitAffine(normalizationScale) || NeedsCenteredAffine(
            mean, variance, tiling_->epsilon, normalizationScale);
        const bool largeAffineScalar =
            normalizationScale > 64.0F || normalizationScale < -64.0F ||
            normalizationOffset > 64.0F || normalizationOffset < -64.0F ||
            scale > 64.0F || scale < -64.0F ||
            offset > 64.0F || offset < -64.0F;
        const bool useFloatAffine = useCenteredAffine || largeAffineScalar;
        const bool useHalfResidentAffine = UseHalfAffine && !useFloatAffine &&
            (UseFullAffine || tiling_->reductionElements >= 4096U);
        const bool useLargePrefetch = EnableLargePrefetch &&
            useHalfResidentAffine && prefetchNext;
        if (useLargePrefetch) {
            LocalTensor<half> nextRawLocal(
                TPosition::VECCALC,
                useAlternateLarge ?
                    (alternateRaw ? FP16_RESIDENT_RAW_ADDR :
                        FP16_MID_RAW_ADDR) : valueAddr,
                packedCount);
            CopyIn(nextRawLocal, nextChannel, alignedSpatial);
            SetFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
        }
        if (usePingPong) {
            if (inputPrefetched) {
                WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
            }
            if (prefetchNext) {
                LocalTensor<half> nextRawLocal(
                    TPosition::VECCALC,
                    rawAddr + (alternateRaw ? 0U : rawBufferBytes),
                    packedCount);
                CopyIn(nextRawLocal, nextChannel, alignedSpatial);
                SetFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
            }
        }
        if constexpr (!UseFullAffine) {
            if (!useHalfResidentAffine) {
                Cast(valueLocal, rawLocal, RoundMode::CAST_NONE, packedCount);
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (UseFullAffine) {
            const uint64_t rowsPerGroup =
                UseMidLayout || alignedSpatial <= 4096U ? 2U : 1U;
            const DataCopyExtParams rowCopy{
                1U, static_cast<uint32_t>(spatial * sizeof(half)), 0U, 0U, 0U};
            for (uint64_t n = 0U; n < tiling_->batch; n += rowsPerGroup) {
                const uint64_t localOffset = n * alignedSpatial;
                const uint32_t rowsInGroup = static_cast<uint32_t>(
                    tiling_->batch - n < rowsPerGroup ?
                        tiling_->batch - n : rowsPerGroup);
                const uint32_t affineCount = rowsInGroup * alignedSpatial;
                if constexpr (UseHalfAffine) {
                    if (useFloatAffine) {
                        Cast(valueLocal[localOffset], rawLocal[localOffset],
                            RoundMode::CAST_NONE, affineCount);
                        PipeBarrier<PIPE_V>();
                        if (useCenteredAffine) {
                            Adds(valueLocal[localOffset], valueLocal[localOffset],
                                -mean, affineCount);
                            PipeBarrier<PIPE_V>();
                        }
                        MultiplyByNormalizationScale(valueLocal[localOffset],
                            affineCount, normalizationScale,
                            inverseStandardDeviation, scale);
                        PipeBarrier<PIPE_V>();
                        Adds(valueLocal[localOffset], valueLocal[localOffset],
                            useCenteredAffine ? offset : normalizationOffset,
                            affineCount);
                        PipeBarrier<PIPE_V>();
                        Cast(rawLocal[localOffset], valueLocal[localOffset],
                            RoundMode::CAST_NONE, affineCount);
                    } else {
                        Muls(rawLocal[localOffset], rawLocal[localOffset],
                            static_cast<half>(normalizationScale), affineCount);
                        PipeBarrier<PIPE_V>();
                        Adds(rawLocal[localOffset], rawLocal[localOffset],
                            static_cast<half>(normalizationOffset), affineCount);
                    }
                } else {
                    if (useCenteredAffine) {
                        Adds(valueLocal[localOffset], valueLocal[localOffset],
                            -mean, affineCount);
                        PipeBarrier<PIPE_V>();
                    }
                    MultiplyByNormalizationScale(valueLocal[localOffset],
                        affineCount, normalizationScale,
                        inverseStandardDeviation, scale);
                    PipeBarrier<PIPE_V>();
                    Adds(valueLocal[localOffset], valueLocal[localOffset],
                        useCenteredAffine ? offset : normalizationOffset,
                        affineCount);
                    PipeBarrier<PIPE_V>();
                    Cast(rawLocal[localOffset], valueLocal[localOffset],
                        RoundMode::CAST_NONE, affineCount);
                }
                SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
                WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
                for (uint32_t row = 0U; row < rowsInGroup; ++row) {
                    const uint64_t rowOffset = row * alignedSpatial;
                    const uint64_t gmOffset =
                        ((n + row) * tiling_->channels + channel) *
                        tiling_->spatial;
                    DataCopyPad(yGm_[gmOffset],
                        rawLocal[localOffset + rowOffset], rowCopy);
                }
                if (prefetchNext && !usePingPong && !useLargePrefetch &&
                    !useAlternateLarge) {
                    SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                    WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                    const uint8_t rightPadding = static_cast<uint8_t>(
                        alignedSpatial - spatial);
                    for (uint32_t row = 0U; row < rowsInGroup; ++row) {
                        const uint64_t rowOffset = row * alignedSpatial;
                        const uint64_t nextGmOffset =
                            ((n + row) * tiling_->channels + nextChannel) *
                            tiling_->spatial;
                        DataCopyPad(rawLocal[localOffset + rowOffset],
                            xGm_[nextGmOffset], rowCopy,
                            {true, 0U, rightPadding,
                                static_cast<half>(0.0F)});
                    }
                }
            }
            if (usePingPong) {
                SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                if (prefetchNext) {
                    WaitFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
                } else {
                    WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                }
            } else if (useLargePrefetch) {
                SetFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
                WaitFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
                nextInputInValue_ = true;
            } else if (prefetchNext && useAlternateLarge) {
                SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                LocalTensor<half> nextRawLocal(
                    TPosition::VECCALC,
                    alternateRaw ? FP16_RESIDENT_RAW_ADDR :
                        FP16_MID_RAW_ADDR,
                    packedCount);
                CopyIn(nextRawLocal, nextChannel, alignedSpatial);
                SetFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
                SetFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
                WaitFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
                nextInputInValue_ = true;
            } else if (prefetchNext) {
                SetFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
                WaitFlag<HardEvent::MTE2_V>(FP16_EVENT_PREFETCH);
            } else {
                SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
            }
        } else {
            if (useHalfResidentAffine) {
                Muls(rawLocal, rawLocal,
                    static_cast<half>(normalizationScale), packedCount);
                PipeBarrier<PIPE_V>();
                Adds(rawLocal, rawLocal,
                    static_cast<half>(normalizationOffset), packedCount);
            } else {
                if (useCenteredAffine) {
                    Adds(valueLocal, valueLocal, -mean, packedCount);
                    PipeBarrier<PIPE_V>();
                }
                MultiplyByNormalizationScale(valueLocal, packedCount,
                    normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(valueLocal, valueLocal,
                    useCenteredAffine ? offset : normalizationOffset,
                    packedCount);
                PipeBarrier<PIPE_V>();
                Cast(rawLocal, valueLocal, RoundMode::CAST_NONE, packedCount);
            }
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            CopyOut(rawLocal, channel);
        }
#endif
    }

    GlobalTensor<half> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> offsetGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveVarianceGm_;
    const BatchNorm3DTilingData* tiling_ = nullptr;
    uint64_t blockIdx_ = 0U;
    bool nextInputInValue_ = false;
};

template <bool UseFullPackedPipeline, bool UseTripleFullPacked = false>
class Fp32ResidentBatchNorm3D {
public:
    __aicore__ inline Fp32ResidentBatchNorm3D() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y,
        GM_ADDR saveMean, GM_ADDR saveVariance,
        const BatchNorm3DTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        xGm_.SetGlobalBuffer((__gm__ float*)x, tiling_->totalElements);
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale, tiling_->channels);
        offsetGm_.SetGlobalBuffer((__gm__ float*)offset, tiling_->channels);
        yGm_.SetGlobalBuffer((__gm__ float*)y, tiling_->totalElements);
        saveMeanGm_.SetGlobalBuffer((__gm__ float*)saveMean, tiling_->channels);
        saveVarianceGm_.SetGlobalBuffer((__gm__ float*)saveVariance, tiling_->channels);
    }

    __aicore__ inline void Process()
    {
#if ORIG_DTYPE_X == DT_FLOAT
        if (ChannelBegin() >= tiling_->channels) {
            return;
        }
        if constexpr (UseTripleFullPacked) {
            const uint32_t packedCount = static_cast<uint32_t>(
                tiling_->batch * AlignedSpatial());
            if (CanBatchSidebands() && packedCount >= 4096U &&
                packedCount <= FP32_RESIDENT_MAX_ELEMENTS) {
                ProcessTripleFullPackedChannels();
                return;
            }
        }
        if (tiling_->batch == 1U && tiling_->reductionElements == 1024U &&
            tiling_->blockDim == 8U &&
            OwnedChannels() == 8U) {
            if (ProcessSingleBatchPackedGroup()) {
                return;
            }
        }
        if (tiling_->batch == 2U && tiling_->reductionElements == 1024U &&
            tiling_->blockDim == 8U &&
            OwnedChannels() == 4U) {
            if (ProcessTwoBatchPackedGroup()) {
                return;
            }
        }
        if constexpr (UseFullPackedPipeline) {
            if (CanPipelineFullPackedChannels()) {
                ProcessFullPackedChannels();
                return;
            }
        }
        if (CanPrefetchHalfPackedChannels()) {
            ProcessPrefetchedHalfPackedChannels();
            return;
        }
        const bool batchSidebands = CanBatchSidebands();
        if (batchSidebands) {
            PreloadOwnedParameters();
            const bool pipelineChannels = CanPipelineChannels();
            uint32_t channelOrdinal = 0U;
            for (uint64_t channel = ChannelBegin(); channel < ChannelEnd(); ++channel) {
                const uint32_t bufferSlot = pipelineChannels ? channelOrdinal % 2U : 0U;
                if (pipelineChannels && channelOrdinal >= 2U) {
                    WaitOutputSlot(bufferSlot);
                }
                ProcessChannel(channel, true, bufferSlot, pipelineChannels);
                ++channelOrdinal;
            }
            WriteBatchedStatistics();
            if (pipelineChannels) {
                WaitOutputSlot(0U);
                WaitOutputSlot(1U);
            }
        } else {
            for (uint64_t channel = ChannelBegin(); channel < ChannelEnd();
                 ++channel) {
                ProcessChannel(channel, false, 0U, false);
            }
        }
#else
#line 490
        for (uint64_t channel = blockIdx_; channel < tiling_->channels;
             channel += tiling_->blockDim) {
            ProcessChannel(channel);
        }
#endif
    }

#line 496
private:
#if ORIG_DTYPE_X == DT_FLOAT
    __aicore__ inline uint64_t ChannelsPerOwner() const
    {
        return (tiling_->channels + tiling_->blockDim - 1U) / tiling_->blockDim;
    }

    __aicore__ inline uint64_t ChannelBegin() const
    {
        return blockIdx_ * ChannelsPerOwner();
    }

    __aicore__ inline uint64_t ChannelEnd() const
    {
        const uint64_t end = ChannelBegin() + ChannelsPerOwner();
        return end < tiling_->channels ? end : tiling_->channels;
    }

    __aicore__ inline uint32_t OwnedChannels() const
    {
        return static_cast<uint32_t>(ChannelEnd() - ChannelBegin());
    }

    __aicore__ inline bool CanBatchSidebands() const
    {
        return ChannelBegin() < tiling_->channels &&
            OwnedChannels() > 1U &&
            ChannelsPerOwner() <= FP32_RESIDENT_MAX_OWNED_CHANNELS;
    }

    __aicore__ inline bool CanPipelineChannels() const
    {
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * AlignedSpatial());
        return OwnedChannels() > 1U &&
            (packedCount >= 4096U ||
                (tiling_->batch == 1U && packedCount >= 1024U)) &&
            2U * packedCount <= FP32_RESIDENT_MAX_ELEMENTS;
    }

    __aicore__ inline bool CanPipelineFullPackedChannels() const
    {
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * AlignedSpatial());
        return CanBatchSidebands() &&
            packedCount == FP32_RESIDENT_MAX_ELEMENTS;
    }

    __aicore__ inline bool CanPrefetchHalfPackedChannels() const
    {
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * AlignedSpatial());
        return CanBatchSidebands() && packedCount >= 4096U &&
            2U * packedCount <= FP32_RESIDENT_MAX_ELEMENTS;
    }

    __aicore__ inline bool ProcessSingleBatchPackedGroup() const
    {
        constexpr uint32_t channelsPerOwner = 8U;
        constexpr uint32_t spatial = 1024U;
        constexpr uint32_t totalElements = channelsPerOwner * spatial;
        constexpr uint32_t reduceWidth = 64U;
        constexpr uint32_t partialsPerChannel = spatial / reduceWidth;
        constexpr uint32_t partialCount = channelsPerOwner * partialsPerChannel;
        constexpr uint32_t blockPartialsPerChannel = spatial / REDUCE_SRC_REP_STRIDE;
        constexpr uint32_t blockPartialCount = channelsPerOwner * blockPartialsPerChannel;

        LocalTensor<float> valueLocal(
            TPosition::VECCALC, FP32_RESIDENT_RAW_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> workLocal(
            TPosition::VECCALC, FP32_RESIDENT_VALUE_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> blockPartialLocal(
            TPosition::VECCALC, 96U * 1024U, blockPartialCount);
        LocalTensor<float> sumPartialLocal(
            TPosition::VECCALC, 100U * 1024U,
            channelsPerOwner * reduceWidth);
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_RESIDENT_SCALE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_RESIDENT_OFFSET_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_RESIDENT_MEAN_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_RESIDENT_VARIANCE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);

        const uint64_t channelBegin = ChannelBegin();
        const uint64_t gmOffset = channelBegin * spatial;
        const DataCopyExtParams valueCopy{
            1U, totalElements * static_cast<uint32_t>(sizeof(float)),
            0U, 0U, 0U};
        const DataCopyExtParams parameterCopy{
            1U, channelsPerOwner * static_cast<uint32_t>(sizeof(float)),
            0U, 0U, 0U};
        DataCopyPad(valueLocal, xGm_[gmOffset], valueCopy,
            {false, 0U, 0U, 0.0F});
        DataCopyPad(scaleLocal, scaleGm_[channelBegin], parameterCopy,
            {false, 0U, 0U, 0.0F});
        DataCopyPad(offsetLocal, offsetGm_[channelBegin], parameterCopy,
            {false, 0U, 0U, 0.0F});
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);

        Mul(workLocal, valueLocal, valueLocal, totalElements);
        BlockReduceSum(blockPartialLocal, valueLocal,
            static_cast<int32_t>(partialCount),
            static_cast<int32_t>(reduceWidth), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams partialAddParams{1U, 1U, 1U,
            8U, 16U, 16U};
        Add(sumPartialLocal, blockPartialLocal,
            blockPartialLocal[reduceWidth], reduceWidth,
            channelsPerOwner, partialAddParams);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(meanLocal, sumPartialLocal,
            static_cast<int32_t>(reduceWidth),
            static_cast<int32_t>(channelsPerOwner), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(blockPartialLocal, workLocal,
            static_cast<int32_t>(partialCount),
            static_cast<int32_t>(reduceWidth), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        Add(sumPartialLocal, blockPartialLocal,
            blockPartialLocal[reduceWidth], reduceWidth,
            channelsPerOwner, partialAddParams);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(varianceLocal, sumPartialLocal,
            static_cast<int32_t>(reduceWidth),
            static_cast<int32_t>(channelsPerOwner), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);

        for (uint32_t channel = 0U; channel < channelsPerOwner; ++channel) {
            const float mean = meanLocal.GetValue(channel) *
                tiling_->invReductionElements;
            float variance = varianceLocal.GetValue(channel) *
                tiling_->invReductionElements - mean * mean;
            const float inverseStandardDeviation =
                1.0F / sqrt((variance > 0.0F ? variance : 0.0F) +
                    tiling_->epsilon);
            const float normalizationScale = inverseStandardDeviation *
                scaleLocal.GetValue(channel);
            if (!(variance > 0.0F) ||
                NeedsSplitAffine(normalizationScale) || NeedsCenteredAffine(
                mean, variance, tiling_->epsilon, normalizationScale)) {
                PipeBarrier<PIPE_V>();
                return false;
            }
            const float normalizationOffset = offsetLocal.GetValue(channel) -
                mean * normalizationScale;
            meanLocal.SetValue(channel, mean);
            varianceLocal.SetValue(channel, variance);
            Muls(valueLocal[channel * spatial],
                valueLocal[channel * spatial], normalizationScale, spatial);
            PipeBarrier<PIPE_V>();
            Adds(valueLocal[channel * spatial],
                valueLocal[channel * spatial], normalizationOffset, spatial);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
        DataCopyPad(saveMeanGm_[channelBegin], meanLocal, parameterCopy);
        DataCopyPad(saveVarianceGm_[channelBegin], varianceLocal, parameterCopy);
        DataCopyPad(yGm_[gmOffset], valueLocal, valueCopy);
        return true;
    }

    __aicore__ inline bool ProcessTwoBatchPackedGroup() const
    {
        constexpr uint32_t channelsPerOwner = 4U;
        constexpr uint32_t spatial = 512U;
        constexpr uint32_t packedPerChannel = 1024U;
        constexpr uint32_t totalElements = channelsPerOwner * packedPerChannel;
        constexpr uint32_t reduceWidth = 64U;
        constexpr uint32_t partialCount =
            totalElements / reduceWidth;
        constexpr uint32_t blockPartialsPerChannel =
            packedPerChannel / REDUCE_SRC_REP_STRIDE;
        constexpr uint32_t blockPartialCount =
            channelsPerOwner * blockPartialsPerChannel;

        LocalTensor<float> valueLocal(
            TPosition::VECCALC, FP32_RESIDENT_RAW_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> workLocal(
            TPosition::VECCALC, FP32_RESIDENT_VALUE_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> partialLocal(
            TPosition::VECCALC, FP32_RESIDENT_REDUCE_ADDR,
            16U * BLOCK_BYTES / sizeof(float));
        LocalTensor<float> blockPartialLocal(
            TPosition::VECCALC, 96U * 1024U, blockPartialCount);
        LocalTensor<float> sumPartialLocal(
            TPosition::VECCALC, 100U * 1024U,
            channelsPerOwner * reduceWidth);
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_RESIDENT_SCALE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_RESIDENT_OFFSET_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_RESIDENT_MEAN_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_RESIDENT_VARIANCE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);

        const uint64_t channelBegin = ChannelBegin();
        const DataCopyExtParams parameterCopy{
            1U, channelsPerOwner * static_cast<uint32_t>(sizeof(float)),
            0U, 0U, 0U};
        for (uint32_t channel = 0U; channel < channelsPerOwner; ++channel) {
            LocalTensor<float> channelLocal =
                valueLocal[channel * packedPerChannel];
            CopyIn(channelLocal, channelBegin + channel, spatial);
        }
        DataCopyPad(scaleLocal, scaleGm_[channelBegin], parameterCopy,
            {false, 0U, 0U, 0.0F});
        DataCopyPad(offsetLocal, offsetGm_[channelBegin], parameterCopy,
            {false, 0U, 0U, 0.0F});
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);

        Mul(workLocal, valueLocal, valueLocal, totalElements);
        BlockReduceSum(blockPartialLocal, valueLocal,
            static_cast<int32_t>(partialCount),
            static_cast<int32_t>(reduceWidth), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams partialAddParams{1U, 1U, 1U,
            8U, 16U, 16U};
        Add(sumPartialLocal, blockPartialLocal,
            blockPartialLocal[reduceWidth], reduceWidth,
            channelsPerOwner, partialAddParams);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(meanLocal, sumPartialLocal,
            static_cast<int32_t>(reduceWidth),
            static_cast<int32_t>(channelsPerOwner), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(blockPartialLocal, workLocal,
            static_cast<int32_t>(partialCount),
            static_cast<int32_t>(reduceWidth), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        Add(sumPartialLocal, blockPartialLocal,
            blockPartialLocal[reduceWidth], reduceWidth,
            channelsPerOwner, partialAddParams);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(varianceLocal, sumPartialLocal,
            static_cast<int32_t>(reduceWidth),
            static_cast<int32_t>(channelsPerOwner), 1, 1,
            REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        Muls(meanLocal, meanLocal, tiling_->invReductionElements,
            channelsPerOwner);
        Muls(varianceLocal, varianceLocal, tiling_->invReductionElements,
            channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Mul(partialLocal, meanLocal, meanLocal, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Sub(varianceLocal, varianceLocal, partialLocal, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Maxs(varianceLocal, varianceLocal, 0.0F, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Adds(partialLocal, varianceLocal, tiling_->epsilon, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Sqrt(partialLocal, partialLocal, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Div(scaleLocal, scaleLocal, partialLocal, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Mul(partialLocal, meanLocal, scaleLocal, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        Sub(offsetLocal, offsetLocal, partialLocal, channelsPerOwner);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);

        for (uint32_t channel = 0U; channel < channelsPerOwner; ++channel) {
            const float mean = meanLocal.GetValue(channel);
            const float variance = varianceLocal.GetValue(channel);
            const float channelScale = scaleLocal.GetValue(channel);
            if (!(variance > 0.0F) ||
                NeedsSplitAffine(channelScale) || NeedsCenteredAffine(
                mean, variance, tiling_->epsilon, channelScale)) {
                PipeBarrier<PIPE_V>();
                return false;
            }
            const float channelOffset = offsetLocal.GetValue(channel);
            Muls(valueLocal[channel * packedPerChannel],
                valueLocal[channel * packedPerChannel],
                channelScale, packedPerChannel);
            PipeBarrier<PIPE_V>();
            Adds(valueLocal[channel * packedPerChannel],
                valueLocal[channel * packedPerChannel],
                channelOffset, packedPerChannel);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_REDUCE);
        const uint32_t destinationStride = static_cast<uint32_t>(
            (tiling_->channels - 1U) * spatial * sizeof(float));
        for (uint32_t channel = 0U; channel < channelsPerOwner; ++channel) {
            const uint64_t globalChannel = channelBegin + channel;
            DataCopyPad(yGm_[globalChannel * spatial],
                valueLocal[channel * packedPerChannel],
                {2U, spatial * static_cast<uint32_t>(sizeof(float)),
                    0U, destinationStride, 0U});
        }
        DataCopyPad(saveMeanGm_[channelBegin], meanLocal, parameterCopy);
        DataCopyPad(saveVarianceGm_[channelBegin], varianceLocal, parameterCopy);
        return true;
    }

    __aicore__ inline void WaitOutputSlot(uint32_t bufferSlot) const
    {
        const uint8_t eventId = bufferSlot == 0U ?
            FP32_EVENT_OUTPUT_SLOT0 : FP32_EVENT_OUTPUT_SLOT1;
        WaitFlag<HardEvent::MTE3_MTE2>(eventId);
    }

    __aicore__ inline void WaitFullPackedOutputSlot(uint32_t bufferSlot) const
    {
        const uint8_t eventId = bufferSlot == 0U ?
            FP32_EVENT_OUTPUT_SLOT0 : FP32_EVENT_OUTPUT_SLOT1;
        WaitFlag<HardEvent::MTE3_V>(eventId);
    }

    __aicore__ inline uint32_t SidebandSlot(uint64_t channel) const
    {
        return static_cast<uint32_t>(channel - ChannelBegin());
    }

    __aicore__ inline void PreloadOwnedParameters() const
    {
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_RESIDENT_SCALE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_RESIDENT_OFFSET_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(float);
        const uint8_t rightPadding = static_cast<uint8_t>(
            (elementsPerBlock - OwnedChannels() % elementsPerBlock) %
            elementsPerBlock);
        const DataCopyExtParams parameterCopy{
            1U, static_cast<uint32_t>(OwnedChannels() * sizeof(float)),
            0U, 0U, 0U};
        const DataCopyPadExtParams<float> parameterPad{
            true, 0U, rightPadding, 0.0F};
        DataCopyPad(
            scaleLocal, scaleGm_[ChannelBegin()], parameterCopy, parameterPad);
        DataCopyPad(
            offsetLocal, offsetGm_[ChannelBegin()], parameterCopy, parameterPad);
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
    }

    __aicore__ inline void WriteBatchedStatistics() const
    {
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_RESIDENT_MEAN_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_RESIDENT_VARIANCE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        const DataCopyExtParams statisticsCopy{
            1U, static_cast<uint32_t>(OwnedChannels() * sizeof(float)),
            0U, 0U, 0U};
        SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        DataCopyPad(saveMeanGm_[ChannelBegin()], meanLocal, statisticsCopy);
        DataCopyPad(saveVarianceGm_[ChannelBegin()], varianceLocal, statisticsCopy);
        SetFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
    }

    __aicore__ inline void CopyOutFullPacked(
        const LocalTensor<float>& outputLocal, uint64_t channel,
        uint32_t bufferSlot) const
    {
        const uint32_t destinationStride = static_cast<uint32_t>(
            (tiling_->channels - 1U) * tiling_->spatial * sizeof(float));
        DataCopyPad(yGm_[channel * tiling_->spatial], outputLocal,
            {static_cast<uint16_t>(tiling_->batch),
                static_cast<uint32_t>(tiling_->spatial * sizeof(float)),
                0U, destinationStride, 0U});
        const uint8_t eventId = bufferSlot == 0U ?
            FP32_EVENT_OUTPUT_SLOT0 : FP32_EVENT_OUTPUT_SLOT1;
        SetFlag<HardEvent::MTE3_V>(eventId);
    }

    __aicore__ inline void ProcessFullPackedChannels() const
    {
        PreloadOwnedParameters();
        LocalTensor<float> buffer0(
            TPosition::VECCALC, FP32_RESIDENT_RAW_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> buffer1(
            TPosition::VECCALC, FP32_RESIDENT_VALUE_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_RESIDENT_SCALE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_RESIDENT_OFFSET_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_RESIDENT_MEAN_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_RESIDENT_VARIANCE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        const uint32_t alignedSpatial = AlignedSpatial();
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * alignedSpatial);
        const float countFloat = static_cast<float>(
            static_cast<int32_t>(tiling_->reductionElements));

        CopyIn(buffer0, ChannelBegin(), alignedSpatial);
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        uint32_t channelOrdinal = 0U;
        for (uint64_t channel = ChannelBegin(); channel < ChannelEnd();
             ++channel, ++channelOrdinal) {
            const uint32_t currentSlot = channelOrdinal % 2U;
            const uint32_t workSlot = 1U - currentSlot;
            LocalTensor<float> current = currentSlot == 0U ? buffer0 : buffer1;
            LocalTensor<float> work = currentSlot == 0U ? buffer1 : buffer0;
            const float rawSum = ReduceFp32Count(current, packedCount);
            if (channelOrdinal > 0U) {
                WaitFullPackedOutputSlot(workSlot);
            }
            float mean = rawSum / countFloat;
            if (!(rawSum < 3.0e38F && rawSum > -3.0e38F)) {
                const float anchorHalf = 0.5F * current.GetValue(0);
                Muls(work, current, 0.5F, packedCount);
                PipeBarrier<PIPE_V>();
                Adds(work, work, -anchorHalf, packedCount);
                PipeBarrier<PIPE_V>();
                Muls(work, work, tiling_->invReductionElements,
                    packedCount);
                PipeBarrier<PIPE_V>();
                mean = 2.0F * (anchorHalf +
                    ReduceFp32Count(work, packedCount));
            }
            Mul(work, current, current, packedCount);
            PipeBarrier<PIPE_V>();
            const float secondMoment =
                ReduceFp32Count(work, packedCount) / countFloat;
            float variance = secondMoment - mean * mean;
            const bool useCentered = !(variance > 0.0F) ||
                mean * mean > 256.0F * variance;
            if (useCentered) {
                Adds(work, current, -mean, packedCount);
                PipeBarrier<PIPE_V>();
                Mul(work, work, work, packedCount);
                PipeBarrier<PIPE_V>();
                variance = ReduceFp32Count(work, packedCount) / countFloat;
            }
            variance = variance < 0.0F ? 0.0F : variance;

            const uint32_t sidebandSlot = SidebandSlot(channel);
            meanLocal.SetValue(sidebandSlot, mean);
            varianceLocal.SetValue(sidebandSlot, variance);
            const float scale = scaleLocal.GetValue(sidebandSlot);
            const float offset = offsetLocal.GetValue(sidebandSlot);

            if (channel + 1U < ChannelEnd()) {
                SetFlag<HardEvent::V_MTE2>(TINY_EVENT_REDUCE);
                WaitFlag<HardEvent::V_MTE2>(TINY_EVENT_REDUCE);
                CopyIn(work, channel + 1U, alignedSpatial);
                SetFlag<HardEvent::MTE2_V>(FP32_EVENT_INPUT_PREFETCH);
            }

            const float inverseStandardDeviation =
                1.0F / sqrt(variance + tiling_->epsilon);
            const float normalizationScale = inverseStandardDeviation * scale;
            const float normalizationOffset =
                offset - mean * normalizationScale;
            const bool useCenteredAffine = useCentered || NeedsSplitAffine(normalizationScale) || NeedsCenteredAffine(
                mean, variance, tiling_->epsilon, normalizationScale);
            if (useCenteredAffine) {
                Adds(current, current, -mean, packedCount);
                PipeBarrier<PIPE_V>();
                MultiplyByNormalizationScale(current, packedCount, normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(current, current, offset, packedCount);
            } else {
                MultiplyByNormalizationScale(current, packedCount, normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(current, current, normalizationOffset, packedCount);
            }
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            CopyOutFullPacked(current, channel, currentSlot);
            if (channel + 1U < ChannelEnd()) {
                WaitFlag<HardEvent::MTE2_V>(FP32_EVENT_INPUT_PREFETCH);
            }
        }
        WaitFullPackedOutputSlot((OwnedChannels() - 1U) % 2U);
        WriteBatchedStatistics();
    }

    __aicore__ inline void ProcessPrefetchedHalfPackedChannels() const
    {
        LocalTensor<float> rawStorage(
            TPosition::VECCALC, FP32_RESIDENT_RAW_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> valueStorage(
            TPosition::VECCALC, FP32_RESIDENT_VALUE_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_RESIDENT_SCALE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_RESIDENT_OFFSET_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_RESIDENT_MEAN_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_RESIDENT_VARIANCE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        const uint32_t alignedSpatial = AlignedSpatial();
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * alignedSpatial);
        const float countFloat = static_cast<float>(
            static_cast<int32_t>(tiling_->reductionElements));

        CopyIn(rawStorage, ChannelBegin(), alignedSpatial);
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(float);
        const uint8_t rightPadding = static_cast<uint8_t>(
            (elementsPerBlock - OwnedChannels() % elementsPerBlock) %
            elementsPerBlock);
        const DataCopyExtParams parameterCopy{
            1U, static_cast<uint32_t>(OwnedChannels() * sizeof(float)),
            0U, 0U, 0U};
        const DataCopyPadExtParams<float> parameterPad{
            true, 0U, rightPadding, 0.0F};
        DataCopyPad(scaleLocal, scaleGm_[ChannelBegin()],
            parameterCopy, parameterPad);
        DataCopyPad(offsetLocal, offsetGm_[ChannelBegin()],
            parameterCopy, parameterPad);
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        uint32_t channelOrdinal = 0U;
        for (uint64_t channel = ChannelBegin(); channel < ChannelEnd();
             ++channel, ++channelOrdinal) {
            const uint32_t currentSlot = channelOrdinal % 2U;
            const uint32_t nextSlot = 1U - currentSlot;
            LocalTensor<float> current =
                rawStorage[currentSlot * packedCount];
            LocalTensor<float> work =
                valueStorage[currentSlot * packedCount];
            const float rawSum = ReduceFp32Count(current, packedCount);
            float mean = rawSum / countFloat;
            if (!(rawSum < 3.0e38F && rawSum > -3.0e38F)) {
                const float anchorHalf = 0.5F * current.GetValue(0);
                Muls(work, current, 0.5F, packedCount);
                PipeBarrier<PIPE_V>();
                Adds(work, work, -anchorHalf, packedCount);
                PipeBarrier<PIPE_V>();
                Muls(work, work, tiling_->invReductionElements,
                    packedCount);
                PipeBarrier<PIPE_V>();
                mean = 2.0F * (anchorHalf +
                    ReduceFp32Count(work, packedCount));
            }
            const bool hasNext = channel + 1U < ChannelEnd();
            if (hasNext) {
                if (channelOrdinal > 0U) {
                    WaitOutputSlot(nextSlot);
                }
                LocalTensor<float> next =
                    rawStorage[nextSlot * packedCount];
                CopyIn(next, channel + 1U, alignedSpatial);
                SetFlag<HardEvent::MTE2_V>(FP32_EVENT_INPUT_PREFETCH);
            }
            Mul(work, current, current, packedCount);
            PipeBarrier<PIPE_V>();
            const float secondMoment =
                ReduceFp32Count(work, packedCount) / countFloat;
            float variance = secondMoment - mean * mean;
            const bool useCentered = !(variance > 0.0F) ||
                mean * mean > 256.0F * variance;
            if (useCentered) {
                Adds(work, current, -mean, packedCount);
                PipeBarrier<PIPE_V>();
                Mul(work, work, work, packedCount);
                PipeBarrier<PIPE_V>();
                variance = ReduceFp32Count(work, packedCount) / countFloat;
            }
            variance = variance < 0.0F ? 0.0F : variance;

            const uint32_t sidebandSlot = SidebandSlot(channel);
            meanLocal.SetValue(sidebandSlot, mean);
            varianceLocal.SetValue(sidebandSlot, variance);
            if (channelOrdinal == 0U) {
                WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
            }
            const float scale = scaleLocal.GetValue(sidebandSlot);
            const float offset = offsetLocal.GetValue(sidebandSlot);

            const float inverseStandardDeviation =
                1.0F / sqrt(variance + tiling_->epsilon);
            const float normalizationScale = inverseStandardDeviation * scale;
            const float normalizationOffset =
                offset - mean * normalizationScale;
            const bool useCenteredAffine = useCentered || NeedsSplitAffine(normalizationScale) || NeedsCenteredAffine(
                mean, variance, tiling_->epsilon, normalizationScale);
            if (useCenteredAffine) {
                Adds(current, current, -mean, packedCount);
                PipeBarrier<PIPE_V>();
                MultiplyByNormalizationScale(current, packedCount, normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(current, current, offset, packedCount);
            } else {
                MultiplyByNormalizationScale(current, packedCount, normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(current, current, normalizationOffset, packedCount);
            }
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            CopyOut(current, channel, currentSlot, true);
            if (hasNext) {
                WaitFlag<HardEvent::MTE2_V>(FP32_EVENT_INPUT_PREFETCH);
            }
        }
        WaitOutputSlot(0U);
        WaitOutputSlot(1U);
        WriteBatchedStatistics();
    }

    __aicore__ inline void WaitTripleOutputSlot(uint32_t bufferSlot) const
    {
        const uint8_t eventId = bufferSlot == 1U ?
            FP32_EVENT_OUTPUT_SLOT1 : FP32_EVENT_OUTPUT_SLOT0;
        WaitFlag<HardEvent::MTE3_V>(eventId);
    }

    __aicore__ inline float ReduceFp32TripleCount(
        const LocalTensor<float>& srcLocal, uint32_t count) const
    {
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, FP32_TRIPLE_REDUCE_ADDR,
            2 * BLOCK_BYTES / sizeof(float));
        if (count == FP32_RESIDENT_MAX_ELEMENTS) {
            LocalTensor<float> blockPartial(
                TPosition::VECCALC, 104U * 1024U, 1024U);
            LocalTensor<float> finalPartial(
                TPosition::VECCALC, 108U * 1024U, 128U);
            BlockReduceSum(blockPartial, srcLocal, 128, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(finalPartial, blockPartial, 16, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(finalPartial, finalPartial, finalPartial[64U], 64U);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(reduceLocal, finalPartial, 64, 1, 1, 1, 8);
            SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            return reduceLocal.GetValue(0);
        }
        set_mask_count();
        set_vector_mask(0U, count);
        vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(srcLocal.GetPhyAddr()),
            1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        int64_t accumulator = get_acc_val();
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        return *(reinterpret_cast<float*>(&accumulator));
    }

    __aicore__ inline float ReduceFp32TripleFastCount(
        const LocalTensor<float>& srcLocal, uint32_t count) const
    {
        if (count < 4096U || count % 64U != 0U) {
            return ReduceFp32TripleCount(srcLocal, count);
        }
        LocalTensor<float> partialLocal(
            TPosition::VECCALC, 104U * 1024U, 1024U);
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, FP32_TRIPLE_REDUCE_ADDR,
            2 * BLOCK_BYTES / sizeof(float));
        BlockReduceSum(partialLocal, srcLocal,
            static_cast<int32_t>(count / 64U),
            64, 1, 1, REDUCE_SRC_REP_STRIDE);
        PipeBarrier<PIPE_V>();
        set_mask_count();
        set_vector_mask(0U, count / REDUCE_SRC_REP_STRIDE);
        vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(partialLocal.GetPhyAddr()),
            1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        int64_t accumulator = get_acc_val();
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1),
            static_cast<uint64_t>(-1));
        return *(reinterpret_cast<float*>(&accumulator));
    }

    __aicore__ inline void PreloadTripleOwnedParameters() const
    {
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_TRIPLE_SCALE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_TRIPLE_OFFSET_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(float);
        const uint8_t rightPadding = static_cast<uint8_t>(
            (elementsPerBlock - OwnedChannels() % elementsPerBlock) %
            elementsPerBlock);
        const DataCopyExtParams parameterCopy{
            1U, static_cast<uint32_t>(OwnedChannels() * sizeof(float)),
            0U, 0U, 0U};
        const DataCopyPadExtParams<float> parameterPad{
            true, 0U, rightPadding, 0.0F};
        DataCopyPad(scaleLocal, scaleGm_[ChannelBegin()],
            parameterCopy, parameterPad);
        DataCopyPad(offsetLocal, offsetGm_[ChannelBegin()],
            parameterCopy, parameterPad);
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
    }

    __aicore__ inline void WriteTripleBatchedStatistics() const
    {
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_TRIPLE_MEAN_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_TRIPLE_VARIANCE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        const DataCopyExtParams statisticsCopy{
            1U, static_cast<uint32_t>(OwnedChannels() * sizeof(float)),
            0U, 0U, 0U};
        SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        DataCopyPad(saveMeanGm_[ChannelBegin()], meanLocal, statisticsCopy);
        DataCopyPad(saveVarianceGm_[ChannelBegin()], varianceLocal,
            statisticsCopy);
        SetFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE3_S>(TINY_EVENT_IO);
    }

    __aicore__ inline void CopyOutTripleFullPacked(
        const LocalTensor<float>& outputLocal, uint64_t channel,
        uint32_t bufferSlot) const
    {
        const uint32_t destinationStride = static_cast<uint32_t>(
            (tiling_->channels - 1U) * tiling_->spatial * sizeof(float));
        DataCopyPad(yGm_[channel * tiling_->spatial], outputLocal,
            {static_cast<uint16_t>(tiling_->batch),
                static_cast<uint32_t>(tiling_->spatial * sizeof(float)),
                0U, destinationStride, 0U});
        const uint8_t eventId = bufferSlot == 1U ?
            FP32_EVENT_OUTPUT_SLOT1 : FP32_EVENT_OUTPUT_SLOT0;
        SetFlag<HardEvent::MTE3_V>(eventId);
    }

    __aicore__ inline void ProcessTripleFullPackedChannels() const
    {
        LocalTensor<float> buffer0(
            TPosition::VECCALC, FP32_RESIDENT_RAW_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> buffer1(
            TPosition::VECCALC, FP32_RESIDENT_VALUE_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> buffer2(
            TPosition::VECCALC, FP32_TRIPLE_BUFFER2_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> scaleLocal(
            TPosition::VECCALC, FP32_TRIPLE_SCALE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> offsetLocal(
            TPosition::VECCALC, FP32_TRIPLE_OFFSET_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> meanLocal(
            TPosition::VECCALC, FP32_TRIPLE_MEAN_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        LocalTensor<float> varianceLocal(
            TPosition::VECCALC, FP32_TRIPLE_VARIANCE_ADDR,
            FP32_RESIDENT_MAX_OWNED_CHANNELS);
        const uint32_t alignedSpatial = AlignedSpatial();
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * alignedSpatial);
        const float countFloat = static_cast<float>(
            static_cast<int32_t>(tiling_->reductionElements));

        CopyIn(buffer0, ChannelBegin(), alignedSpatial);
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(float);
        const uint8_t rightPadding = static_cast<uint8_t>(
            (elementsPerBlock - OwnedChannels() % elementsPerBlock) %
            elementsPerBlock);
        const DataCopyExtParams parameterCopy{
            1U, static_cast<uint32_t>(OwnedChannels() * sizeof(float)),
            0U, 0U, 0U};
        const DataCopyPadExtParams<float> parameterPad{
            true, 0U, rightPadding, 0.0F};
        DataCopyPad(scaleLocal, scaleGm_[ChannelBegin()],
            parameterCopy, parameterPad);
        DataCopyPad(offsetLocal, offsetGm_[ChannelBegin()],
            parameterCopy, parameterPad);
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        uint32_t channelOrdinal = 0U;
        for (uint64_t channel = ChannelBegin(); channel < ChannelEnd();
             ++channel, ++channelOrdinal) {
            const uint32_t currentSlot = (2U * channelOrdinal) % 3U;
            const uint32_t workSlot = (currentSlot + 1U) % 3U;
            const uint32_t nextSlot = (currentSlot + 2U) % 3U;
            LocalTensor<float> current = currentSlot == 0U ? buffer0 :
                (currentSlot == 1U ? buffer1 : buffer2);
            LocalTensor<float> work = workSlot == 0U ? buffer0 :
                (workSlot == 1U ? buffer1 : buffer2);
            LocalTensor<float> next = nextSlot == 0U ? buffer0 :
                (nextSlot == 1U ? buffer1 : buffer2);
            const float rawSum =
                ReduceFp32TripleFastCount(current, packedCount);
            const bool hasNext = channel + 1U < ChannelEnd();
            if (hasNext) {
                if (channelOrdinal > 0U) {
                    SetFlag<HardEvent::V_MTE2>(TINY_EVENT_REDUCE);
                    WaitFlag<HardEvent::V_MTE2>(TINY_EVENT_REDUCE);
                }
                CopyIn(next, channel + 1U, alignedSpatial);
                SetFlag<HardEvent::MTE2_V>(FP32_EVENT_INPUT_PREFETCH);
            }
            if (channelOrdinal > 0U) {
                WaitTripleOutputSlot(workSlot);
            }
            float mean = rawSum / countFloat;
            if (!(rawSum < 3.0e38F && rawSum > -3.0e38F)) {
                const float anchorHalf = 0.5F * current.GetValue(0);
                Muls(work, current, 0.5F, packedCount);
                PipeBarrier<PIPE_V>();
                Adds(work, work, -anchorHalf, packedCount);
                PipeBarrier<PIPE_V>();
                Muls(work, work, tiling_->invReductionElements,
                    packedCount);
                PipeBarrier<PIPE_V>();
                mean = 2.0F * (anchorHalf +
                    ReduceFp32TripleCount(work, packedCount));
            }
            Mul(work, current, current, packedCount);
            PipeBarrier<PIPE_V>();
            const float secondMoment =
                ReduceFp32TripleFastCount(work, packedCount) / countFloat;
            float variance = secondMoment - mean * mean;
            const bool useCentered = !(variance > 0.0F) ||
                mean * mean > 256.0F * variance ||
                secondMoment > 4096.0F * 4096.0F;
            if (useCentered) {
                if (rawSum < 3.0e38F && rawSum > -3.0e38F) {
                    mean = ReduceFp32TripleCount(current, packedCount) /
                        countFloat;
                }
                Adds(work, current, -mean, packedCount);
                PipeBarrier<PIPE_V>();
                Mul(work, work, work, packedCount);
                PipeBarrier<PIPE_V>();
                variance = ReduceFp32TripleCount(work, packedCount) / countFloat;
            }
            variance = variance < 0.0F ? 0.0F : variance;

            const uint32_t sidebandSlot = SidebandSlot(channel);
            meanLocal.SetValue(sidebandSlot, mean);
            varianceLocal.SetValue(sidebandSlot, variance);
            if (channelOrdinal == 0U) {
                WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
            }
            const float scale = scaleLocal.GetValue(sidebandSlot);
            const float offset = offsetLocal.GetValue(sidebandSlot);
            const float inverseStandardDeviation =
                1.0F / sqrt(variance + tiling_->epsilon);
            const float normalizationScale = inverseStandardDeviation * scale;
            const float normalizationOffset =
                offset - mean * normalizationScale;
            const bool useCenteredAffine = useCentered || NeedsSplitAffine(normalizationScale) || NeedsCenteredAffine(
                mean, variance, tiling_->epsilon, normalizationScale);
            if (useCenteredAffine) {
                Adds(current, current, -mean, packedCount);
                PipeBarrier<PIPE_V>();
                MultiplyByNormalizationScale(current, packedCount, normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(current, current, offset, packedCount);
            } else {
                MultiplyByNormalizationScale(current, packedCount, normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(current, current, normalizationOffset, packedCount);
            }
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            CopyOutTripleFullPacked(current, channel, currentSlot);
            if (hasNext) {
                WaitFlag<HardEvent::MTE2_V>(FP32_EVENT_INPUT_PREFETCH);
            }
        }
        WaitTripleOutputSlot((2U * (OwnedChannels() - 1U)) % 3U);
        WriteTripleBatchedStatistics();
    }
#endif
#line 497
    __aicore__ inline uint32_t AlignedSpatial() const
    {
        constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(float);
        return static_cast<uint32_t>(
            (tiling_->spatial + elementsPerBlock - 1U) / elementsPerBlock *
            elementsPerBlock);
    }

    __aicore__ inline float ReduceFp32Count(
        const LocalTensor<float>& srcLocal, uint32_t count) const
    {
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, FP32_RESIDENT_REDUCE_ADDR,
            2 * BLOCK_BYTES / sizeof(float));
        if (count >= 4096U && count % 64U == 0U) {
            LocalTensor<float> partialLocal(
                TPosition::VECCALC, 96U * 1024U,
                FP32_RESIDENT_MAX_ELEMENTS / REDUCE_SRC_REP_STRIDE);
            BlockReduceSum(partialLocal, srcLocal,
                static_cast<int32_t>(count / 64U), 64, 1, 1,
                REDUCE_SRC_REP_STRIDE);
            PipeBarrier<PIPE_V>();
            set_mask_count();
            set_vector_mask(0U, count / REDUCE_SRC_REP_STRIDE);
            vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(partialLocal.GetPhyAddr()),
                1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
            SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            int64_t accumulator = get_acc_val();
            set_mask_norm();
            set_vector_mask(static_cast<uint64_t>(-1),
                static_cast<uint64_t>(-1));
            return *(reinterpret_cast<float*>(&accumulator));
        }
        set_mask_count();
        set_vector_mask(0U, count);
        vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(srcLocal.GetPhyAddr()),
            1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
        SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
        int64_t accumulator = get_acc_val();
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        return *(reinterpret_cast<float*>(&accumulator));
    }

    __aicore__ inline void CopyIn(
        LocalTensor<float>& rawLocal, uint64_t channel,
        uint32_t alignedSpatial) const
    {
        const uint8_t rightPadding = static_cast<uint8_t>(
            alignedSpatial - tiling_->spatial);
        const uint32_t sourceStride = static_cast<uint32_t>(
            (tiling_->channels - 1U) * tiling_->spatial * sizeof(float));
        DataCopyPad(rawLocal, xGm_[channel * tiling_->spatial],
            {static_cast<uint16_t>(tiling_->batch),
                static_cast<uint32_t>(tiling_->spatial * sizeof(float)),
                sourceStride, 0U, 0U},
            {true, 0U, rightPadding, 0.0F});
    }

    __aicore__ inline void CopyOut(
        const LocalTensor<float>& rawLocal, uint64_t channel,
        uint32_t bufferSlot, bool pipelineOutput) const
    {
        const uint32_t destinationStride = static_cast<uint32_t>(
            (tiling_->channels - 1U) * tiling_->spatial * sizeof(float));
        DataCopyPad(yGm_[channel * tiling_->spatial], rawLocal,
            {static_cast<uint16_t>(tiling_->batch),
                static_cast<uint32_t>(tiling_->spatial * sizeof(float)),
                0U, destinationStride, 0U});
        if (pipelineOutput) {
            const uint8_t eventId = bufferSlot == 0U ?
                FP32_EVENT_OUTPUT_SLOT0 : FP32_EVENT_OUTPUT_SLOT1;
            SetFlag<HardEvent::MTE3_MTE2>(eventId);
        } else {
            SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
            WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
        }
    }

#if ORIG_DTYPE_X == DT_FLOAT
    __aicore__ inline void ProcessChannel(
        uint64_t channel, bool batchSidebands,
        uint32_t bufferSlot, bool pipelineOutput)
#else
#line 552
    __aicore__ inline void ProcessChannel(uint64_t channel)
#endif
#line 553
    {
#if ORIG_DTYPE_X != DT_FLOAT
        constexpr uint32_t bufferSlot = 0U;
        constexpr bool pipelineOutput = false;
#endif
        LocalTensor<float> rawStorage(
            TPosition::VECCALC, FP32_RESIDENT_RAW_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> valueStorage(
            TPosition::VECCALC, FP32_RESIDENT_VALUE_ADDR,
            FP32_RESIDENT_MAX_ELEMENTS);
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, FP32_RESIDENT_REDUCE_ADDR,
            2 * BLOCK_BYTES / sizeof(float));
        const uint32_t alignedSpatial = AlignedSpatial();
        const uint32_t packedCount = static_cast<uint32_t>(
            tiling_->batch * alignedSpatial);
        LocalTensor<float> rawLocal = rawStorage[bufferSlot * packedCount];
        LocalTensor<float> valueLocal = valueStorage[bufferSlot * packedCount];
        const float countFloat = static_cast<float>(
            static_cast<int32_t>(tiling_->reductionElements));

        CopyIn(rawLocal, channel, alignedSpatial);
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        const float rawSum = ReduceFp32Count(rawLocal, packedCount);
        float mean = rawSum / countFloat;
        if (!(rawSum < 3.0e38F && rawSum > -3.0e38F)) {
            const float anchorHalf = 0.5F * rawLocal.GetValue(0);
            Muls(valueLocal, rawLocal, 0.5F, packedCount);
            PipeBarrier<PIPE_V>();
            Adds(valueLocal, valueLocal, -anchorHalf, packedCount);
            PipeBarrier<PIPE_V>();
            Muls(valueLocal, valueLocal,
                tiling_->invReductionElements, packedCount);
            PipeBarrier<PIPE_V>();
            mean = 2.0F * (anchorHalf +
                ReduceFp32Count(valueLocal, packedCount));
        }
        Mul(valueLocal, rawLocal, rawLocal, packedCount);
        PipeBarrier<PIPE_V>();
        const float secondMoment =
            ReduceFp32Count(valueLocal, packedCount) / countFloat;
        float variance = secondMoment - mean * mean;
        const bool useCentered = !(variance > 0.0F) ||
            mean * mean > 256.0F * variance;
        if (useCentered) {
            Adds(valueLocal, rawLocal, -mean, packedCount);
            PipeBarrier<PIPE_V>();
            Mul(valueLocal, valueLocal, valueLocal, packedCount);
            PipeBarrier<PIPE_V>();
            variance = ReduceFp32Count(valueLocal, packedCount) / countFloat;
        }
        variance = variance < 0.0F ? 0.0F : variance;

#if ORIG_DTYPE_X == DT_FLOAT
        float scale = 0.0F;
        float offset = 0.0F;
        if (batchSidebands) {
            const uint32_t slot = SidebandSlot(channel);
            LocalTensor<float> scaleLocal(
                TPosition::VECCALC, FP32_RESIDENT_SCALE_ADDR,
                FP32_RESIDENT_MAX_OWNED_CHANNELS);
            LocalTensor<float> offsetLocal(
                TPosition::VECCALC, FP32_RESIDENT_OFFSET_ADDR,
                FP32_RESIDENT_MAX_OWNED_CHANNELS);
            LocalTensor<float> meanLocal(
                TPosition::VECCALC, FP32_RESIDENT_MEAN_ADDR,
                FP32_RESIDENT_MAX_OWNED_CHANNELS);
            LocalTensor<float> varianceLocal(
                TPosition::VECCALC, FP32_RESIDENT_VARIANCE_ADDR,
                FP32_RESIDENT_MAX_OWNED_CHANNELS);
            meanLocal.SetValue(slot, mean);
            varianceLocal.SetValue(slot, variance);
            scale = scaleLocal.GetValue(slot);
            offset = offsetLocal.GetValue(slot);
        } else {
            const DataCopyExtParams scalarCopy{
                1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            reduceLocal.SetValue(0, mean);
            reduceLocal.SetValue(REDUCE_SRC_REP_STRIDE, variance);
            SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
            DataCopyPad(saveMeanGm_[channel], reduceLocal, scalarCopy);
            DataCopyPad(saveVarianceGm_[channel],
                reduceLocal[REDUCE_SRC_REP_STRIDE], scalarCopy);
            SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
            WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);

            DataCopyPad(
                reduceLocal, scaleGm_[channel], scalarCopy, {false, 0, 0, 0});
            DataCopyPad(reduceLocal[REDUCE_SRC_REP_STRIDE],
                offsetGm_[channel], scalarCopy, {false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
            scale = reduceLocal.GetValue(0);
            offset = reduceLocal.GetValue(REDUCE_SRC_REP_STRIDE);
        }
#else
#line 592
        const DataCopyExtParams scalarCopy{
            1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        reduceLocal.SetValue(0, mean);
        reduceLocal.SetValue(REDUCE_SRC_REP_STRIDE, variance);
        SetFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::S_MTE3>(TINY_EVENT_IO);
        DataCopyPad(saveMeanGm_[channel], reduceLocal, scalarCopy);
        DataCopyPad(saveVarianceGm_[channel],
            reduceLocal[REDUCE_SRC_REP_STRIDE], scalarCopy);
        SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);

        DataCopyPad(reduceLocal, scaleGm_[channel], scalarCopy, {false, 0, 0, 0});
        DataCopyPad(reduceLocal[REDUCE_SRC_REP_STRIDE],
            offsetGm_[channel], scalarCopy, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        const float scale = reduceLocal.GetValue(0);
        const float offset = reduceLocal.GetValue(REDUCE_SRC_REP_STRIDE);
#endif
#line 611
        const float inverseStandardDeviation =
            1.0F / sqrt(variance + tiling_->epsilon);
        const float normalizationScale = inverseStandardDeviation * scale;
        const float normalizationOffset = offset - mean * normalizationScale;
        const bool useCenteredAffine = useCentered || NeedsSplitAffine(normalizationScale) || NeedsCenteredAffine(
            mean, variance, tiling_->epsilon, normalizationScale);

        if (useCenteredAffine) {
            Adds(rawLocal, rawLocal, -mean, packedCount);
            PipeBarrier<PIPE_V>();
            MultiplyByNormalizationScale(rawLocal, packedCount, normalizationScale, inverseStandardDeviation, scale);
            PipeBarrier<PIPE_V>();
            Adds(rawLocal, rawLocal, offset, packedCount);
        } else {
            MultiplyByNormalizationScale(rawLocal, packedCount, normalizationScale, inverseStandardDeviation, scale);
            PipeBarrier<PIPE_V>();
            Adds(rawLocal, rawLocal, normalizationOffset, packedCount);
        }
        SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
        CopyOut(rawLocal, channel, bufferSlot, pipelineOutput);
    }

    GlobalTensor<float> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> offsetGm_;
    GlobalTensor<float> yGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveVarianceGm_;
    const BatchNorm3DTilingData* tiling_ = nullptr;
    uint64_t blockIdx_ = 0U;
};

template <typename T>
class BatchNorm3D {
public:
    __aicore__ inline BatchNorm3D() = default;
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y,
        GM_ADDR saveMean, GM_ADDR saveVariance,
        const BatchNorm3DTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline RoundMode OutputRoundMode() const
    {
#if __CCE_AICORE__ == 220 || __CCE_AICORE__ == 310 || \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        return RoundMode::CAST_RINT;
#else
        return RoundMode::CAST_NONE;
#endif
    }

    __aicore__ inline uint64_t GmOffset(
        uint64_t n, uint64_t channel, uint64_t spatialOffset) const;
    __aicore__ inline bool UseBatchPipeline() const;
    __aicore__ inline bool UseBatchedGenericSidebands() const;
    __aicore__ inline bool UseCachedLastBatch() const;
    __aicore__ inline bool UseThreeCachedLastBatches() const;
    __aicore__ inline uint32_t GenericOwnerCapacity() const;
    __aicore__ inline uint64_t GenericChannelBegin() const;
    __aicore__ inline uint64_t GenericChannelEnd() const;
    __aicore__ inline uint32_t GenericSidebandStride() const;
    __aicore__ inline void LoadAsFloat(uint64_t gmOffset, uint32_t count);
    __aicore__ inline void CopyInPipelineTile(uint64_t gmOffset, uint32_t count);
    __aicore__ inline void LoadPrefetchedAsFloat(uint32_t count);
    __aicore__ inline float ReduceFp32Tile(
        const LocalTensor<float>& sourceLocal, uint32_t count);
    __aicore__ inline float ReduceTile(uint32_t count);
    __aicore__ inline void KahanAdd(float value, float& sum, float& correction) const;
    __aicore__ inline void AccumulatePrefetchedStatisticsTile(
        uint32_t count, float& sum, float& correction,
        float& mergedVariance, int64_t& processed, bool cacheInput,
        bool cacheInOutputQueue = false);
    __aicore__ inline void ComputeStatistics(
        uint64_t channel, float& mean, float& variance);
    __aicore__ inline void RecomputeExtremeStatistics(
        uint64_t channel, float& mean, float& variance);
    __aicore__ inline void WriteStatistics(
        uint64_t channel, float mean, float variance);
    __aicore__ inline void ComputeNormalizePipelineTile(
        uint32_t count, float mean, float normalizationScale,
        float inverseStandardDeviation, float scale, float offset,
        bool useCenteredAffine,
        float originalOffset);
    __aicore__ inline void CopyOutPipelineTile(uint64_t gmOffset, uint32_t count);
    __aicore__ inline void NormalizeChannel(uint64_t channel, float mean, float variance);
    __aicore__ inline void NormalizeChannelWithParameters(
        uint64_t channel, float mean, float variance, float scale, float offset);

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> offsetGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveVarianceGm_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inputQueue_;
    TQue<QuePosition::VECOUT, 2> outputQueue_;
    TBuf<TPosition::VECCALC> valueBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> sidebandBuf_;
    TBuf<TPosition::VECCALC> cacheBuf_;
    LocalTensor<float> valueLocal_;
    LocalTensor<float> workLocal_;
    LocalTensor<float> reduceLocal_;
    LocalTensor<float> sidebandLocal_;
    LocalTensor<float> cacheLocal_;

    const BatchNorm3DTilingData* tiling_ = nullptr;
    uint64_t blockIdx_ = 0;
};

template <typename T>
__aicore__ inline void BatchNorm3D<T>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR y,
    GM_ADDR saveMean, GM_ADDR saveVariance,
    const BatchNorm3DTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer((__gm__ T*)x, tiling_->totalElements);
    scaleGm_.SetGlobalBuffer((__gm__ float*)scale, tiling_->channels);
    offsetGm_.SetGlobalBuffer((__gm__ float*)offset, tiling_->channels);
    yGm_.SetGlobalBuffer((__gm__ T*)y, tiling_->totalElements);
    saveMeanGm_.SetGlobalBuffer((__gm__ float*)saveMean, tiling_->channels);
    saveVarianceGm_.SetGlobalBuffer((__gm__ float*)saveVariance, tiling_->channels);

    uint32_t ioBufferCount = 2U;
    if constexpr (sizeof(T) == sizeof(float)) {
        ioBufferCount = UseBatchPipeline() ? 2U : 1U;
    }
    pipe_.InitBuffer(inputQueue_, ioBufferCount, tiling_->tileElements * sizeof(T));
    pipe_.InitBuffer(outputQueue_, ioBufferCount, tiling_->tileElements * sizeof(T));
    if constexpr (sizeof(T) != sizeof(float)) {
        pipe_.InitBuffer(valueBuf_, tiling_->tileElements * sizeof(float));
        pipe_.InitBuffer(workBuf_, tiling_->tileElements * sizeof(float));
    }
    pipe_.InitBuffer(reduceBuf_, 2 * BLOCK_BYTES);
    if (UseBatchedGenericSidebands()) {
        pipe_.InitBuffer(sidebandBuf_,
            4U * GenericSidebandStride() * sizeof(float));
        sidebandLocal_ = sidebandBuf_.Get<float>();
    }
    if (UseCachedLastBatch()) {
        pipe_.InitBuffer(cacheBuf_, tiling_->tileElements * sizeof(float));
        cacheLocal_ = cacheBuf_.Get<float>();
    }
    if constexpr (sizeof(T) != sizeof(float)) {
        valueLocal_ = valueBuf_.Get<float>();
        workLocal_ = workBuf_.Get<float>();
    }
    reduceLocal_ = reduceBuf_.Get<float>();
}

template <typename T>
__aicore__ inline uint64_t BatchNorm3D<T>::GmOffset(
    uint64_t n, uint64_t channel, uint64_t spatialOffset) const
{
    return (n * tiling_->channels + channel) * tiling_->spatial + spatialOffset;
}

template <typename T>
__aicore__ inline bool BatchNorm3D<T>::UseBatchPipeline() const
{
    if constexpr (sizeof(T) == sizeof(float)) {
        return tiling_->batch >= 2U && tiling_->spatial <= tiling_->tileElements;
    }
    return tiling_->batch >= 3U && tiling_->spatial <= tiling_->tileElements;
}

template <typename T>
__aicore__ inline bool BatchNorm3D<T>::UseBatchedGenericSidebands() const
{
    return sizeof(T) == sizeof(float) && tiling_->scheduleMode == 12U;
}

template <typename T>
__aicore__ inline bool BatchNorm3D<T>::UseCachedLastBatch() const
{
    constexpr uint32_t maxCachedTileElements = 8192U;
    return sizeof(T) == sizeof(float) && tiling_->scheduleMode == 12U &&
        tiling_->batch >= 3U && tiling_->spatial <= tiling_->tileElements &&
        tiling_->tileElements <= maxCachedTileElements;
}

template <typename T>
__aicore__ inline bool BatchNorm3D<T>::UseThreeCachedLastBatches() const
{
    return UseCachedLastBatch() && tiling_->batch >= 5U;
}

template <typename T>
__aicore__ inline uint32_t BatchNorm3D<T>::GenericOwnerCapacity() const
{
    return static_cast<uint32_t>(
        (tiling_->channels + tiling_->blockDim - 1U) / tiling_->blockDim);
}

template <typename T>
__aicore__ inline uint64_t BatchNorm3D<T>::GenericChannelBegin() const
{
    return tiling_->channels * blockIdx_ / tiling_->blockDim;
}

template <typename T>
__aicore__ inline uint64_t BatchNorm3D<T>::GenericChannelEnd() const
{
    return tiling_->channels * (blockIdx_ + 1U) / tiling_->blockDim;
}

template <typename T>
__aicore__ inline uint32_t BatchNorm3D<T>::GenericSidebandStride() const
{
    constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(float);
    return (GenericOwnerCapacity() + elementsPerBlock - 1U) /
        elementsPerBlock * elementsPerBlock;
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::LoadAsFloat(uint64_t gmOffset, uint32_t count)
{
    LocalTensor<T> inputLocal = inputQueue_.template AllocTensor<T>();
    DataCopyPad(inputLocal, xGm_[gmOffset],
        {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0},
        {false, 0, 0, 0});
    inputQueue_.EnQue(inputLocal);
    inputLocal = inputQueue_.template DeQue<T>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(valueLocal_, inputLocal, 0.0F, count);
    } else {
        Cast(valueLocal_, inputLocal, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();
    inputQueue_.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::CopyInPipelineTile(
    uint64_t gmOffset, uint32_t count)
{
    LocalTensor<T> inputLocal = inputQueue_.template AllocTensor<T>();
    DataCopyPad(inputLocal, xGm_[gmOffset],
        {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0},
        {false, 0, 0, 0});
    inputQueue_.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::LoadPrefetchedAsFloat(uint32_t count)
{
    LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(valueLocal_, inputLocal, 0.0F, count);
    } else {
        Cast(valueLocal_, inputLocal, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();
    inputQueue_.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline float BatchNorm3D<T>::ReduceFp32Tile(
    const LocalTensor<float>& sourceLocal, uint32_t count)
{
    set_mask_count();
    set_vector_mask(0U, count);
    vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal_.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(sourceLocal.GetPhyAddr()),
        1, 1, 1, REDUCE_SRC_REP_STRIDE, 1);
    const event_t eventId = static_cast<event_t>(0);
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
    int64_t accumulator = get_acc_val();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    return *(reinterpret_cast<float*>(&accumulator));
}

template <typename T>
__aicore__ inline float BatchNorm3D<T>::ReduceTile(uint32_t count)
{
    float result = 0.0F;
    if constexpr (sizeof(T) == sizeof(float)) {
        result = ReduceFp32Tile(valueLocal_, count);
    } else {
        AscendC::ReduceSum<float, true>(reduceLocal_, valueLocal_, workLocal_, count);
        PipeBarrier<PIPE_V>();
        const event_t eventId = static_cast<event_t>(0);
        SetFlag<HardEvent::V_S>(eventId);
        WaitFlag<HardEvent::V_S>(eventId);
        result = reduceLocal_.GetValue(0);
    }
    return result;
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::KahanAdd(
    float value, float& sum, float& correction) const
{
    const float adjusted = value - correction;
    const float next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::AccumulatePrefetchedStatisticsTile(
    uint32_t count, float& sum, float& correction,
    float& mergedVariance, int64_t& processed, bool cacheInput,
    bool cacheInOutputQueue)
{
    const int32_t signedCount = static_cast<int32_t>(count);
    const float countFloat = static_cast<float>(signedCount);
    float tileSum = 0.0F;
    float tileVariance = 0.0F;
    if constexpr (sizeof(T) == sizeof(float)) {
        LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
        if (cacheInput) {
            Adds(cacheLocal_, inputLocal, 0.0F, count);
            PipeBarrier<PIPE_V>();
        }
        if (cacheInOutputQueue) {
            LocalTensor<T> resident = outputQueue_.template AllocTensor<T>();
            Adds(resident, inputLocal, 0.0F, count);
            PipeBarrier<PIPE_V>();
            outputQueue_.EnQue(resident);
        }
        tileSum = ReduceFp32Tile(inputLocal, count);
        Mul(inputLocal, inputLocal, inputLocal, count);
        PipeBarrier<PIPE_V>();
        tileVariance = ReduceFp32Tile(inputLocal, count);
        inputQueue_.FreeTensor(inputLocal);
    } else {
        LoadPrefetchedAsFloat(count);
        tileSum = ReduceTile(count);
        const float tileMean = tileSum / countFloat;
        Adds(valueLocal_, valueLocal_, -tileMean, count);
        PipeBarrier<PIPE_V>();
        Mul(valueLocal_, valueLocal_, valueLocal_, count);
        PipeBarrier<PIPE_V>();
        tileVariance = ReduceTile(count) / countFloat;
    }
    const float tileMean = tileSum / countFloat;

    if constexpr (sizeof(T) == sizeof(float)) {
        KahanAdd(tileSum, sum, correction);
        mergedVariance += tileVariance;
        processed += signedCount;
        return;
    }

    if (processed == 0) {
        mergedVariance = tileVariance;
    } else {
        const float processedFloat = static_cast<float>(processed);
        const float newCount = processedFloat + countFloat;
        const float weightA = processedFloat / newCount;
        const float weightB = countFloat / newCount;
        const float previousMean = sum / processedFloat;
        const float delta = previousMean - tileMean;
        mergedVariance = mergedVariance * weightA + tileVariance * weightB +
            weightA * weightB * delta * delta;
    }
    KahanAdd(tileSum, sum, correction);
    processed += signedCount;
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::ComputeStatistics(
    uint64_t channel, float& mean, float& variance)
{
    float sum = 0.0F;
    float correction = 0.0F;
    float mergedVariance = 0.0F;
    int64_t processed = 0;
    if (UseBatchPipeline()) {
        const uint32_t count = static_cast<uint32_t>(tiling_->spatial);
        CopyInPipelineTile(GmOffset(0U, channel, 0U), count);
        for (uint64_t n = 0U; n + 1U < tiling_->batch; ++n) {
            CopyInPipelineTile(GmOffset(n + 1U, channel, 0U), count);
            AccumulatePrefetchedStatisticsTile(
                count, sum, correction, mergedVariance, processed, false,
                UseThreeCachedLastBatches() && n + 3U >= tiling_->batch);
        }
        AccumulatePrefetchedStatisticsTile(
            count, sum, correction, mergedVariance, processed,
            UseCachedLastBatch());
        mean = sum * tiling_->invReductionElements;
        if constexpr (sizeof(T) == sizeof(float)) {
            variance = mergedVariance * tiling_->invReductionElements -
                mean * mean;
            if (!(variance > 0.0F) || mean * mean > 256.0F * variance) {
                float centeredSum = 0.0F;
                for (uint64_t n = 0U; n < tiling_->batch; ++n) {
                    CopyInPipelineTile(GmOffset(n, channel, 0U), count);
                    LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
                    Adds(inputLocal, inputLocal, -mean, count);
                    PipeBarrier<PIPE_V>();
                    Mul(inputLocal, inputLocal, inputLocal, count);
                    PipeBarrier<PIPE_V>();
                    centeredSum += ReduceFp32Tile(inputLocal, count);
                    inputQueue_.FreeTensor(inputLocal);
                }
                variance = centeredSum * tiling_->invReductionElements;
            }
            variance = variance < 0.0F ? 0.0F : variance;
        } else {
            variance = mergedVariance;
        }
        return;
    }
    if constexpr (sizeof(T) != sizeof(float)) {
        if (tiling_->scheduleMode == 16U) {
            const uint64_t tilesPerBatch =
                (tiling_->spatial + tiling_->tileElements - 1U) /
                tiling_->tileElements;
            const uint64_t totalTiles = tiling_->batch * tilesPerBatch;
            CopyInPipelineTile(GmOffset(0U, channel, 0U),
                static_cast<uint32_t>(Min(tiling_->tileElements, tiling_->spatial)));
            for (uint64_t tile = 0U; tile < totalTiles; ++tile) {
                if (tile + 1U < totalTiles) {
                    const uint64_t nextBatch = (tile + 1U) / tilesPerBatch;
                    const uint64_t nextSpatial =
                        ((tile + 1U) % tilesPerBatch) * tiling_->tileElements;
                    const uint32_t nextCount = static_cast<uint32_t>(
                        Min(tiling_->tileElements,
                            tiling_->spatial - nextSpatial));
                    CopyInPipelineTile(
                        GmOffset(nextBatch, channel, nextSpatial), nextCount);
                }
                const uint64_t spatialOffset =
                    (tile % tilesPerBatch) * tiling_->tileElements;
                const uint32_t count = static_cast<uint32_t>(
                    Min(tiling_->tileElements,
                        tiling_->spatial - spatialOffset));
                const float countFloat =
                    static_cast<float>(static_cast<int32_t>(count));
                LoadPrefetchedAsFloat(count);
                const float tileSum = ReduceTile(count);
                const float tileMean = tileSum / countFloat;
                Adds(valueLocal_, valueLocal_, -tileMean, count);
                PipeBarrier<PIPE_V>();
                Mul(valueLocal_, valueLocal_, valueLocal_, count);
                PipeBarrier<PIPE_V>();
                const float tileVariance = ReduceTile(count) / countFloat;
                if (processed == 0) {
                    mergedVariance = tileVariance;
                } else {
                    const float processedFloat = static_cast<float>(processed);
                    const float newCount = processedFloat + countFloat;
                    const float weightA = processedFloat / newCount;
                    const float weightB = countFloat / newCount;
                    const float previousMean = sum / processedFloat;
                    const float delta = previousMean - tileMean;
                    mergedVariance = mergedVariance * weightA +
                        tileVariance * weightB +
                        weightA * weightB * delta * delta;
                }
                KahanAdd(tileSum, sum, correction);
                processed += static_cast<int64_t>(count);
            }
            mean = sum * tiling_->invReductionElements;
            variance = mergedVariance;
            return;
        }
    }
    for (uint64_t n = 0; n < tiling_->batch; ++n) {
        for (uint64_t s = 0; s < tiling_->spatial; s += tiling_->tileElements) {
            const uint32_t count = static_cast<uint32_t>(
                Min(tiling_->tileElements, tiling_->spatial - s));
            const int32_t signedCount = static_cast<int32_t>(count);
            const float countFloat = static_cast<float>(signedCount);
            float tileSum = 0.0F;
            float tileVariance = 0.0F;
            if constexpr (sizeof(T) == sizeof(float)) {
                CopyInPipelineTile(GmOffset(n, channel, s), count);
                LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
                tileSum = ReduceFp32Tile(inputLocal, count);
                const float tileMean = tileSum / countFloat;
                Adds(inputLocal, inputLocal, -tileMean, count);
                PipeBarrier<PIPE_V>();
                Mul(inputLocal, inputLocal, inputLocal, count);
                PipeBarrier<PIPE_V>();
                tileVariance = ReduceFp32Tile(inputLocal, count) / countFloat;
                inputQueue_.FreeTensor(inputLocal);
            } else {
                LoadAsFloat(GmOffset(n, channel, s), count);
                tileSum = ReduceTile(count);
                const float tileMean = tileSum / countFloat;
                Adds(valueLocal_, valueLocal_, -tileMean, count);
                PipeBarrier<PIPE_V>();
                Mul(valueLocal_, valueLocal_, valueLocal_, count);
                PipeBarrier<PIPE_V>();
                tileVariance = ReduceTile(count) / countFloat;
            }
            const float tileMean = tileSum / countFloat;

            if (processed == 0) {
                mergedVariance = tileVariance;
            } else {
                const float processedFloat = static_cast<float>(processed);
                const float newCount = processedFloat + countFloat;
                const float weightA = processedFloat / newCount;
                const float weightB = countFloat / newCount;
                const float previousMean = sum / processedFloat;
                const float delta = previousMean - tileMean;
                mergedVariance = mergedVariance * weightA + tileVariance * weightB +
                    weightA * weightB * delta * delta;
            }
            KahanAdd(tileSum, sum, correction);
            processed += signedCount;
        }
    }
    mean = sum * tiling_->invReductionElements;
    variance = mergedVariance;
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::RecomputeExtremeStatistics(
    uint64_t channel, float& mean, float& variance)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        if (mean < 3.0e38F && mean > -3.0e38F &&
            variance >= 0.0F && variance < 3.0e38F) {
            return;
        }
        const DataCopyExtParams anchorCopy{
            1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(reduceLocal_, xGm_[GmOffset(0U, channel, 0U)],
            anchorCopy, {false, 0U, 0U, 0.0F});
        const event_t anchorEvent = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE2_S>(anchorEvent);
        WaitFlag<HardEvent::MTE2_S>(anchorEvent);
        const float anchorHalf = 0.5F * reduceLocal_.GetValue(0);
        float correctedDeltaHalf = 0.0F;
        float meanCorrection = 0.0F;
        for (uint64_t n = 0U; n < tiling_->batch; ++n) {
            for (uint64_t s = 0U; s < tiling_->spatial;
                 s += tiling_->tileElements) {
                const uint32_t count = static_cast<uint32_t>(
                    Min(tiling_->tileElements, tiling_->spatial - s));
                CopyInPipelineTile(GmOffset(n, channel, s), count);
                LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
                Muls(inputLocal, inputLocal, 0.5F, count);
                PipeBarrier<PIPE_V>();
                Adds(inputLocal, inputLocal, -anchorHalf, count);
                PipeBarrier<PIPE_V>();
                Muls(inputLocal, inputLocal,
                    tiling_->invReductionElements, count);
                PipeBarrier<PIPE_V>();
                KahanAdd(ReduceFp32Tile(inputLocal, count),
                    correctedDeltaHalf, meanCorrection);
                inputQueue_.FreeTensor(inputLocal);
            }
        }
        mean = 2.0F * (anchorHalf + correctedDeltaHalf);
        const float varianceScale =
            sqrt(tiling_->invReductionElements);
        float correctedVariance = 0.0F;
        float varianceCorrection = 0.0F;
        for (uint64_t n = 0U; n < tiling_->batch; ++n) {
            for (uint64_t s = 0U; s < tiling_->spatial;
                 s += tiling_->tileElements) {
                const uint32_t count = static_cast<uint32_t>(
                    Min(tiling_->tileElements, tiling_->spatial - s));
                CopyInPipelineTile(GmOffset(n, channel, s), count);
                LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
                Adds(inputLocal, inputLocal, -mean, count);
                PipeBarrier<PIPE_V>();
                Muls(inputLocal, inputLocal, varianceScale, count);
                PipeBarrier<PIPE_V>();
                Mul(inputLocal, inputLocal, inputLocal, count);
                PipeBarrier<PIPE_V>();
                KahanAdd(ReduceFp32Tile(inputLocal, count),
                    correctedVariance, varianceCorrection);
                inputQueue_.FreeTensor(inputLocal);
            }
        }
        variance = correctedVariance;
    }
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::WriteStatistics(
    uint64_t channel, float mean, float variance)
{
    reduceLocal_.SetValue(0, mean);
    reduceLocal_.SetValue(BLOCK_BYTES / sizeof(float), variance);
    const event_t eventId = static_cast<event_t>(0);
    SetFlag<HardEvent::S_MTE3>(eventId);
    WaitFlag<HardEvent::S_MTE3>(eventId);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(saveMeanGm_[channel], reduceLocal_, copyParams);
    DataCopyPad(saveVarianceGm_[channel],
        reduceLocal_[BLOCK_BYTES / sizeof(float)], copyParams);
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::ComputeNormalizePipelineTile(
    uint32_t count, float mean, float normalizationScale,
    float inverseStandardDeviation, float scale, float offset,
    bool useCenteredAffine,
    float originalOffset)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
        LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
        if (useCenteredAffine) {
            Adds(outputLocal, inputLocal, -mean, count);
            PipeBarrier<PIPE_V>();
            inputQueue_.FreeTensor(inputLocal);
            MultiplyByNormalizationScale(outputLocal, count,
                normalizationScale, inverseStandardDeviation, scale);
            PipeBarrier<PIPE_V>();
            Adds(outputLocal, outputLocal, originalOffset, count);
        } else {
            Muls(outputLocal, inputLocal, normalizationScale, count);
            PipeBarrier<PIPE_V>();
            inputQueue_.FreeTensor(inputLocal);
            Adds(outputLocal, outputLocal, offset, count);
        }
        PipeBarrier<PIPE_V>();
        outputQueue_.EnQue(outputLocal);
    } else {
        LoadPrefetchedAsFloat(count);
        Adds(valueLocal_, valueLocal_, -mean, count);
        PipeBarrier<PIPE_V>();
        Muls(valueLocal_, valueLocal_, inverseStandardDeviation, count);
        PipeBarrier<PIPE_V>();
        Muls(valueLocal_, valueLocal_, scale, count);
        PipeBarrier<PIPE_V>();
        Adds(valueLocal_, valueLocal_, offset, count);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
        Cast(outputLocal, valueLocal_, OutputRoundMode(), count);
        PipeBarrier<PIPE_V>();
        outputQueue_.EnQue(outputLocal);
    }
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::CopyOutPipelineTile(
    uint64_t gmOffset, uint32_t count)
{
    LocalTensor<T> outputLocal = outputQueue_.template DeQue<T>();
    DataCopyPad(yGm_[gmOffset], outputLocal,
        {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
    outputQueue_.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::NormalizeChannel(
    uint64_t channel, float mean, float variance)
{
    const DataCopyExtParams scalarCopy{
        1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(reduceLocal_, scaleGm_[channel], scalarCopy, {false, 0, 0, 0});
    DataCopyPad(reduceLocal_[REDUCE_SRC_REP_STRIDE],
        offsetGm_[channel], scalarCopy, {false, 0, 0, 0});
    const event_t eventId = static_cast<event_t>(0);
    SetFlag<HardEvent::MTE2_S>(eventId);
    WaitFlag<HardEvent::MTE2_S>(eventId);
    const float scale = reduceLocal_.GetValue(0);
    const float offset = reduceLocal_.GetValue(REDUCE_SRC_REP_STRIDE);
    NormalizeChannelWithParameters(channel, mean, variance, scale, offset);
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::NormalizeChannelWithParameters(
    uint64_t channel, float mean, float variance, float scale, float offset)
{
    const float inverseStandardDeviation = 1.0F / sqrt(variance + tiling_->epsilon);
    float normalizationScale = inverseStandardDeviation;
    float normalizationOffset = offset;
    if constexpr (sizeof(T) == sizeof(float)) {
        normalizationScale *= scale;
        normalizationOffset -= mean * normalizationScale;
    } else if (tiling_->scheduleMode == 16U) {
        normalizationScale *= scale;
        normalizationOffset -= mean * normalizationScale;
    }
    const bool useCenteredAffine = NeedsSplitAffine(normalizationScale) || NeedsCenteredAffine(
        mean, variance, tiling_->epsilon, normalizationScale);
    if (UseBatchPipeline()) {
        const uint32_t count = static_cast<uint32_t>(tiling_->spatial);
        if constexpr (sizeof(T) == sizeof(float)) {
        if (UseThreeCachedLastBatches()) {
            const uint64_t uncachedBatchCount = tiling_->batch - 3U;
            LocalTensor<T> cachedFirst = outputQueue_.template DeQue<T>();
            LocalTensor<T> cachedSecond = outputQueue_.template DeQue<T>();
            if (useCenteredAffine) {
                Adds(cachedFirst, cachedFirst, -mean, count);
                Adds(cachedSecond, cachedSecond, -mean, count);
                PipeBarrier<PIPE_V>();
            }
            MultiplyByNormalizationScale(cachedFirst, count, normalizationScale, inverseStandardDeviation, scale);
            PipeBarrier<PIPE_V>();
            Adds(cachedFirst, cachedFirst,
                useCenteredAffine ? offset : normalizationOffset, count);
            PipeBarrier<PIPE_V>();
            MultiplyByNormalizationScale(cachedSecond, count, normalizationScale, inverseStandardDeviation, scale);
            PipeBarrier<PIPE_V>();
            Adds(cachedSecond, cachedSecond,
                useCenteredAffine ? offset : normalizationOffset, count);
            outputQueue_.EnQue(cachedFirst);
            outputQueue_.EnQue(cachedSecond);
            CopyOutPipelineTile(GmOffset(uncachedBatchCount,
                channel, 0U), count);
            CopyOutPipelineTile(GmOffset(uncachedBatchCount + 1U,
                channel, 0U), count);
            CopyInPipelineTile(GmOffset(0U, channel, 0U), count);
            for (uint64_t n = 0U; n + 1U < uncachedBatchCount; ++n) {
                CopyInPipelineTile(GmOffset(n + 1U, channel, 0U), count);
                ComputeNormalizePipelineTile(count, mean,
                    normalizationScale, inverseStandardDeviation, scale, normalizationOffset,
                    useCenteredAffine, offset);
                if (n > 0U) {
                    CopyOutPipelineTile(GmOffset(n - 1U, channel, 0U), count);
                }
            }
            ComputeNormalizePipelineTile(count, mean,
                normalizationScale, inverseStandardDeviation, scale, normalizationOffset,
                    useCenteredAffine, offset);
            CopyOutPipelineTile(GmOffset(uncachedBatchCount - 2U,
                channel, 0U), count);
            LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
            if (useCenteredAffine) {
                Adds(outputLocal, cacheLocal_, -mean, count);
                PipeBarrier<PIPE_V>();
                MultiplyByNormalizationScale(outputLocal, count, normalizationScale, inverseStandardDeviation, scale);
            } else {
                Muls(outputLocal, cacheLocal_, normalizationScale, count);
            }
            PipeBarrier<PIPE_V>();
            Adds(outputLocal, outputLocal,
                useCenteredAffine ? offset : normalizationOffset, count);
            PipeBarrier<PIPE_V>();
            outputQueue_.EnQue(outputLocal);
            CopyOutPipelineTile(GmOffset(uncachedBatchCount - 1U,
                channel, 0U), count);
            CopyOutPipelineTile(GmOffset(tiling_->batch - 1U,
                channel, 0U), count);
            return;
        }
        if (UseCachedLastBatch()) {
            CopyInPipelineTile(GmOffset(0U, channel, 0U), count);
            for (uint64_t n = 0U; n + 2U < tiling_->batch; ++n) {
                CopyInPipelineTile(GmOffset(n + 1U, channel, 0U), count);
                ComputeNormalizePipelineTile(count, mean,
                    normalizationScale, inverseStandardDeviation, scale, normalizationOffset,
                    useCenteredAffine, offset);
                if (n > 0U) {
                    CopyOutPipelineTile(GmOffset(n - 1U, channel, 0U), count);
                }
            }
            ComputeNormalizePipelineTile(count, mean,
                normalizationScale, inverseStandardDeviation, scale, normalizationOffset,
                    useCenteredAffine, offset);
            CopyOutPipelineTile(GmOffset(tiling_->batch - 3U,
                channel, 0U), count);
            LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
            if (useCenteredAffine) {
                Adds(outputLocal, cacheLocal_, -mean, count);
                PipeBarrier<PIPE_V>();
                MultiplyByNormalizationScale(outputLocal, count, normalizationScale, inverseStandardDeviation, scale);
            } else {
                Muls(outputLocal, cacheLocal_, normalizationScale, count);
            }
            PipeBarrier<PIPE_V>();
            Adds(outputLocal, outputLocal,
                useCenteredAffine ? offset : normalizationOffset, count);
            PipeBarrier<PIPE_V>();
            outputQueue_.EnQue(outputLocal);
            CopyOutPipelineTile(GmOffset(tiling_->batch - 2U,
                channel, 0U), count);
            CopyOutPipelineTile(GmOffset(tiling_->batch - 1U,
                channel, 0U), count);
            return;
        }
        }
        CopyInPipelineTile(GmOffset(0U, channel, 0U), count);
        for (uint64_t n = 0U; n + 1U < tiling_->batch; ++n) {
            CopyInPipelineTile(GmOffset(n + 1U, channel, 0U), count);
            ComputeNormalizePipelineTile(
                count, mean, normalizationScale, inverseStandardDeviation, scale, normalizationOffset,
                    useCenteredAffine, offset);
            if (n > 0U) {
                CopyOutPipelineTile(GmOffset(n - 1U, channel, 0U), count);
            }
        }
        ComputeNormalizePipelineTile(
            count, mean, normalizationScale, inverseStandardDeviation, scale, normalizationOffset,
                    useCenteredAffine, offset);
        CopyOutPipelineTile(
            GmOffset(tiling_->batch - 2U, channel, 0U), count);
        CopyOutPipelineTile(
            GmOffset(tiling_->batch - 1U, channel, 0U), count);
        return;
    }
    if constexpr (sizeof(T) != sizeof(float)) {
        if (tiling_->scheduleMode == 16U) {
            const uint64_t tilesPerBatch =
                (tiling_->spatial + tiling_->tileElements - 1U) /
                tiling_->tileElements;
            const uint64_t totalTiles = tiling_->batch * tilesPerBatch;
            CopyInPipelineTile(GmOffset(0U, channel, 0U),
                static_cast<uint32_t>(Min(tiling_->tileElements, tiling_->spatial)));
            uint64_t previousOffset = 0U;
            uint32_t previousCount = 0U;
            for (uint64_t tile = 0U; tile < totalTiles; ++tile) {
                if (tile + 1U < totalTiles) {
                    const uint64_t nextBatch = (tile + 1U) / tilesPerBatch;
                    const uint64_t nextSpatial =
                        ((tile + 1U) % tilesPerBatch) * tiling_->tileElements;
                    const uint32_t nextCount = static_cast<uint32_t>(
                        Min(tiling_->tileElements,
                            tiling_->spatial - nextSpatial));
                    CopyInPipelineTile(
                        GmOffset(nextBatch, channel, nextSpatial), nextCount);
                }
                const uint64_t batch = tile / tilesPerBatch;
                const uint64_t spatialOffset =
                    (tile % tilesPerBatch) * tiling_->tileElements;
                const uint32_t count = static_cast<uint32_t>(
                    Min(tiling_->tileElements,
                        tiling_->spatial - spatialOffset));
                const uint64_t gmOffset =
                    GmOffset(batch, channel, spatialOffset);
                LoadPrefetchedAsFloat(count);
                if (useCenteredAffine) {
                    Adds(valueLocal_, valueLocal_, -mean, count);
                    PipeBarrier<PIPE_V>();
                }
                MultiplyByNormalizationScale(valueLocal_, count,
                    normalizationScale, inverseStandardDeviation, scale);
                PipeBarrier<PIPE_V>();
                Adds(valueLocal_, valueLocal_,
                    useCenteredAffine ? offset : normalizationOffset, count);
                PipeBarrier<PIPE_V>();
                LocalTensor<T> outputLocal =
                    outputQueue_.template AllocTensor<T>();
                Cast(outputLocal, valueLocal_, OutputRoundMode(), count);
                PipeBarrier<PIPE_V>();
                outputQueue_.EnQue(outputLocal);
                if (tile > 0U) {
                    CopyOutPipelineTile(previousOffset, previousCount);
                }
                previousOffset = gmOffset;
                previousCount = count;
            }
            CopyOutPipelineTile(previousOffset, previousCount);
            return;
        }
    }
    for (uint64_t n = 0; n < tiling_->batch; ++n) {
        for (uint64_t s = 0; s < tiling_->spatial; s += tiling_->tileElements) {
            const uint32_t count = static_cast<uint32_t>(
                Min(tiling_->tileElements, tiling_->spatial - s));
            const uint64_t gmOffset = GmOffset(n, channel, s);
            if constexpr (sizeof(T) == sizeof(float)) {
                CopyInPipelineTile(gmOffset, count);
                LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
                LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
                if (useCenteredAffine) {
                    Adds(outputLocal, inputLocal, -mean, count);
                    PipeBarrier<PIPE_V>();
                    inputQueue_.FreeTensor(inputLocal);
                    MultiplyByNormalizationScale(outputLocal, count, normalizationScale, inverseStandardDeviation, scale);
                    PipeBarrier<PIPE_V>();
                    Adds(outputLocal, outputLocal, offset, count);
                } else {
                    Muls(outputLocal, inputLocal, normalizationScale, count);
                    PipeBarrier<PIPE_V>();
                    inputQueue_.FreeTensor(inputLocal);
                    Adds(outputLocal, outputLocal, normalizationOffset, count);
                }
                PipeBarrier<PIPE_V>();
                outputQueue_.EnQue(outputLocal);
            } else {
                LoadAsFloat(gmOffset, count);
                Adds(valueLocal_, valueLocal_, -mean, count);
                PipeBarrier<PIPE_V>();
                Muls(valueLocal_, valueLocal_, normalizationScale, count);
                PipeBarrier<PIPE_V>();
                Muls(valueLocal_, valueLocal_, scale, count);
                PipeBarrier<PIPE_V>();
                Adds(valueLocal_, valueLocal_, offset, count);
                PipeBarrier<PIPE_V>();
                LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
                Cast(outputLocal, valueLocal_, OutputRoundMode(), count);
                PipeBarrier<PIPE_V>();
                outputQueue_.EnQue(outputLocal);
            }
            LocalTensor<T> outputLocal = outputQueue_.template DeQue<T>();
            DataCopyPad(yGm_[gmOffset], outputLocal,
                {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
            outputQueue_.FreeTensor(outputLocal);
        }
    }
}

template <typename T>
__aicore__ inline void BatchNorm3D<T>::Process()
{
    if (UseBatchedGenericSidebands()) {
        const uint64_t channelBegin = GenericChannelBegin();
        const uint64_t channelEnd = GenericChannelEnd();
        if (channelBegin >= channelEnd) {
            return;
        }
        const uint32_t ownedChannels = static_cast<uint32_t>(
            channelEnd - channelBegin);
        const uint32_t sidebandStride = GenericSidebandStride();
        LocalTensor<float> scaleLocal = sidebandLocal_;
        LocalTensor<float> offsetLocal = sidebandLocal_[sidebandStride];
        LocalTensor<float> meanLocal = sidebandLocal_[2U * sidebandStride];
        LocalTensor<float> varianceLocal = sidebandLocal_[3U * sidebandStride];
        const DataCopyExtParams sidebandCopy{
            1U, ownedChannels * static_cast<uint32_t>(sizeof(float)),
            0U, 0U, 0U};
        const DataCopyPadExtParams<float> sidebandPad{
            true, 0U, static_cast<uint8_t>(sidebandStride - ownedChannels),
            0.0F};
        DataCopyPad(scaleLocal, scaleGm_[channelBegin],
            sidebandCopy, sidebandPad);
        DataCopyPad(offsetLocal, offsetGm_[channelBegin],
            sidebandCopy, sidebandPad);
        const event_t eventId = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE2_S>(eventId);
        WaitFlag<HardEvent::MTE2_S>(eventId);

        for (uint64_t channel = channelBegin; channel < channelEnd; ++channel) {
            const uint32_t ordinal = static_cast<uint32_t>(
                channel - channelBegin);
            float mean = 0.0F;
            float variance = 0.0F;
            ComputeStatistics(channel, mean, variance);
            RecomputeExtremeStatistics(channel, mean, variance);
            meanLocal.SetValue(ordinal, mean);
            varianceLocal.SetValue(ordinal, variance);
            NormalizeChannelWithParameters(channel, mean, variance,
                scaleLocal.GetValue(ordinal), offsetLocal.GetValue(ordinal));
        }

        SetFlag<HardEvent::S_MTE3>(eventId);
        WaitFlag<HardEvent::S_MTE3>(eventId);
        DataCopyPad(saveMeanGm_[channelBegin], meanLocal, sidebandCopy);
        DataCopyPad(saveVarianceGm_[channelBegin], varianceLocal, sidebandCopy);
        SetFlag<HardEvent::MTE3_S>(eventId);
        WaitFlag<HardEvent::MTE3_S>(eventId);
        return;
    }
    for (uint64_t channel = blockIdx_; channel < tiling_->channels;
         channel += tiling_->blockDim) {
        float mean = 0.0F;
        float variance = 0.0F;
        ComputeStatistics(channel, mean, variance);
        RecomputeExtremeStatistics(channel, mean, variance);
        WriteStatistics(channel, mean, variance);
        NormalizeChannel(channel, mean, variance);
    }
}

} // namespace NsBatchNorm3D
#endif // BATCH_NORM3D_H
