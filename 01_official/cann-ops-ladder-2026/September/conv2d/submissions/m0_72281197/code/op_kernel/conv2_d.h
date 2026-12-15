#ifndef SCRATCH_CONV2D_H
#define SCRATCH_CONV2D_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "conv2_d_tiling_data.h"
namespace ScratchConv2D {
using namespace AscendC;
using namespace matmul;
static constexpr uint64_t kCubeToVectorFlag = 8UL;
static constexpr uint64_t kVectorToCubeFlag = 10UL;
static constexpr uint64_t kCubeOutputToVectorFlag = 12UL;
static constexpr uint64_t kVectorGatherDoneFlag = 14UL;
static constexpr uint64_t kSyncModeLocalPair = 2UL;
static constexpr uint16_t kPwInputReadyFlag = 8U;
static constexpr uint16_t kPwWeightReadyFlag = 10U;
static constexpr uint16_t kPwCubeReadyFlag = 12U;
static constexpr uint16_t kRuntimeCubeReady1 = 16U;
static constexpr uint16_t kRuntimeCubeReady0Sub1 = 13U;
static constexpr uint16_t kRuntimeCubeReady1Sub1 = 17U;
static constexpr uint16_t kRuntimeStoreDone1 = 18U;
static constexpr uint16_t kRuntimeFullInputReady = 9U;
static constexpr uint16_t kRuntimeBfEpoch2Ready = 11U;
static constexpr uint16_t kRuntimeBfEpoch3Ready = 13U;
static constexpr uint16_t kDilatedInputGoFlag = 2U;
static constexpr uint16_t kDilatedTransformsReadyFlag = 4U;
static constexpr uint16_t kDilatedCubeReadyFlag0 = 12U;
static constexpr uint16_t kDilatedCubeReadyFlag1 = 13U;
static constexpr uint16_t kDilatedOutputDoneFlag0 = 14U;
static constexpr uint16_t kDilatedOutputDoneFlag1 = 15U;
static constexpr uint32_t kStoreChannelBatch = 8U;
static __aicore__ inline float Bf16ToFloat(bfloat16_t value) {
    uint16_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    uint32_t floatBits = static_cast<uint32_t>(bits) << 16;
    float result;
    __builtin_memcpy(&result, &floatBits, sizeof(result));
    return result;
}
static __aicore__ inline bfloat16_t FloatToBf16(float value) {
    uint32_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    const uint16_t bf16Bits = static_cast<uint16_t>(bits >> 16U);
    bfloat16_t result;
    __builtin_memcpy(&result, &bf16Bits, sizeof(result));
    return result;
}
template <typename T> static __aicore__ inline float ToFloat(T value) {
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        return Bf16ToFloat(value);
    }
    return static_cast<float>(value);
}
template <typename T> static __aicore__ inline T FromFloat(float value) {
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        return FloatToBf16(value);
    }
    return static_cast<T>(value);
}
template <typename InT, typename OutT, bool FullReduction = false, uint32_t SpatialBatch = 1U,
          bool VectorWide = false, uint32_t InputChannelBatch = 1U, bool DoubleBuffer = false,
          bool CacheWeights = false>
class DirectConv2D {
  public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                const Conv2DTilingData *tiling) {
        t_ = tiling;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(input));
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(weight));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT *>(output));
        if (t_->hasBias != 0) {
            bias_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(bias));
        }
        pipe_.InitBuffer(outputBuffer_, kOutputTile * sizeof(OutT));
        if constexpr (VectorWide) {
            pipe_.InitBuffer(vectorAccumBuffer_, SpatialBatch * sizeof(float));
            pipe_.InitBuffer(vectorInputBuffer_, SpatialBatch * InputChannelBatch * sizeof(float));
            if constexpr (DoubleBuffer) {
                pipe_.InitBuffer(vectorInputQueue_, 2, SpatialBatch * sizeof(float));
                vectorToScalarEvent_ = pipe_.AllocEventID<HardEvent::V_S>();
            }
            if constexpr (CacheWeights) {
                pipe_.InitBuffer(weightCacheBuffer_, kMaxCachedWeights * sizeof(float));
                mte2ToScalarWeightEvent_ = pipe_.AllocEventID<HardEvent::MTE2_S>();
            }
        }
    }
    __aicore__ inline void Process() {
        const uint32_t spatialOut = t_->HOut * t_->WOut;
        const uint32_t spatialIn = t_->HIn * t_->WIn;
        const uint32_t kernelSize = t_->KH * t_->KW;
        const uint32_t channelJobs = t_->N * t_->COut;
        const uint32_t workerId = GetBlockIdx();
        for (uint32_t channelJob = workerId; channelJob < channelJobs;
             channelJob += t_->aivWorkers) {
            const uint32_t batch = channelJob / t_->COut;
            const uint32_t co = channelJob - batch * t_->COut;
            const uint64_t inputBatchBase = static_cast<uint64_t>(batch) * t_->CIn * spatialIn;
            const uint64_t weightCoBase = static_cast<uint64_t>(co) * t_->CIn * kernelSize;
            const uint64_t outputCoBase =
                (static_cast<uint64_t>(batch) * t_->COut + co) * spatialOut;
            const float biasValue = t_->hasBias != 0 ? ToFloat(bias_.GetValue(co)) : 0.0f;
            LocalTensor<float> cachedWeight;
            if constexpr (CacheWeights) {
                cachedWeight = weightCacheBuffer_.Get<float>();
                DataCopyExtParams weightCopyParams{
                    1, static_cast<uint32_t>(t_->CIn * kernelSize * sizeof(float)), 0, 0, 0};
                const DataCopyPadExtParams<float> weightPadParams{false, 0, 0, 0.0f};
                DataCopyPad(cachedWeight, weight_[weightCoBase], weightCopyParams, weightPadParams);
                SetFlag<HardEvent::MTE2_S>(mte2ToScalarWeightEvent_);
                WaitFlag<HardEvent::MTE2_S>(mte2ToScalarWeightEvent_);
            }
            for (uint32_t tileStart = 0U; tileStart < spatialOut; tileStart += kOutputTile) {
                const uint32_t tileCount =
                    tileStart + kOutputTile < spatialOut ? kOutputTile : spatialOut - tileStart;
                LocalTensor<OutT> outputLocal = outputBuffer_.Get<OutT>();
                for (uint32_t m = 0; m < tileCount;) {
                    const uint32_t outputIndex = tileStart + m;
                    const uint32_t ho = outputIndex / t_->WOut;
                    const uint32_t wo = outputIndex - ho * t_->WOut;
                    if constexpr (FullReduction && VectorWide) {
                        const uint32_t rowRemain = t_->WOut - wo;
                        const uint32_t tileRemain = tileCount - m;
                        const int64_t firstKernelWi = static_cast<int64_t>(wo) - t_->padLeft;
                        const int64_t lastKernelWi =
                            static_cast<int64_t>(wo) +
                            static_cast<int64_t>(t_->KW - 1U) * t_->dilationW - t_->padLeft;
                        uint32_t laneCount = 0U;
                        if (firstKernelWi >= 0 && lastKernelWi < static_cast<int64_t>(t_->WIn)) {
                            const uint32_t inputRemain =
                                t_->WIn - static_cast<uint32_t>(lastKernelWi);
                            laneCount = rowRemain < tileRemain ? rowRemain : tileRemain;
                            laneCount = laneCount < SpatialBatch ? laneCount : SpatialBatch;
                            laneCount = laneCount < inputRemain ? laneCount : inputRemain;
                            if constexpr (InputChannelBatch > 1U) {
                                if (laneCount >= 8U) {
                                    laneCount &= ~7U;
                                }
                            }
                        }
                        if (laneCount == 0U) {
                            float acc = biasValue;
                            for (uint32_t kh = 0; kh < t_->KH; ++kh) {
                                const int64_t hi = static_cast<int64_t>(ho) * t_->strideH +
                                                   static_cast<int64_t>(kh) * t_->dilationH -
                                                   t_->padTop;
                                if (hi < 0 || hi >= static_cast<int64_t>(t_->HIn)) {
                                    continue;
                                }
                                for (uint32_t kw = 0; kw < t_->KW; ++kw) {
                                    const int64_t wi = static_cast<int64_t>(wo) +
                                                       static_cast<int64_t>(kw) * t_->dilationW -
                                                       t_->padLeft;
                                    if (wi < 0 || wi >= static_cast<int64_t>(t_->WIn)) {
                                        continue;
                                    }
                                    for (uint32_t ci = 0; ci < t_->CIn; ++ci) {
                                        const uint64_t inputOffset =
                                            inputBatchBase + static_cast<uint64_t>(ci) * spatialIn +
                                            static_cast<uint64_t>(hi) * t_->WIn +
                                            static_cast<uint64_t>(wi);
                                        const uint64_t weightOffset =
                                            weightCoBase + static_cast<uint64_t>(ci) * kernelSize +
                                            static_cast<uint64_t>(kh) * t_->KW + kw;
                                        const float weightValue =
                                            GetWideWeight(cachedWeight, weightOffset, weightCoBase);
                                        acc += ToFloat(input_.GetValue(inputOffset)) * weightValue;
                                    }
                                }
                            }
                            outputLocal.SetValue(m, FromFloat<OutT>(acc));
                            ++m;
                        } else {
                            LocalTensor<float> vectorAccum = vectorAccumBuffer_.Get<float>();
                            LocalTensor<float> vectorInput = vectorInputBuffer_.Get<float>();
                            Duplicate(vectorAccum, biasValue, laneCount);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            for (uint32_t kh = 0; kh < t_->KH; ++kh) {
                                const int64_t hi = static_cast<int64_t>(ho) * t_->strideH +
                                                   static_cast<int64_t>(kh) * t_->dilationH -
                                                   t_->padTop;
                                if (hi < 0 || hi >= static_cast<int64_t>(t_->HIn)) {
                                    continue;
                                }
                                for (uint32_t kw = 0; kw < t_->KW; ++kw) {
                                    const uint32_t wi = static_cast<uint32_t>(
                                        static_cast<int64_t>(wo) +
                                        static_cast<int64_t>(kw) * t_->dilationW - t_->padLeft);
                                    if constexpr (InputChannelBatch > 1U) {
                                        if ((laneCount & 7U) == 0U) {
                                            for (uint32_t ciBase = 0; ciBase < t_->CIn;
                                                 ciBase += InputChannelBatch) {
                                                const uint32_t ciCount =
                                                    ciBase + InputChannelBatch < t_->CIn
                                                        ? InputChannelBatch
                                                        : t_->CIn - ciBase;
                                                const uint64_t inputOffset =
                                                    inputBatchBase +
                                                    static_cast<uint64_t>(ciBase) * spatialIn +
                                                    static_cast<uint64_t>(hi) * t_->WIn + wi;
                                                DataCopyExtParams inputCopyParams;
                                                inputCopyParams.blockCount =
                                                    static_cast<uint16_t>(ciCount);
                                                inputCopyParams.blockLen =
                                                    laneCount * sizeof(float);
                                                inputCopyParams.srcStride =
                                                    (spatialIn - laneCount) * sizeof(float);
                                                inputCopyParams.dstStride = 0;
                                                inputCopyParams.rsv = 0;
                                                const DataCopyPadExtParams<float> inputPadParams{
                                                    false, 0, 0, 0.0f};
                                                DataCopyPad(vectorInput, input_[inputOffset],
                                                            inputCopyParams, inputPadParams);
                                                AscendC::PipeBarrier<PIPE_ALL>();
                                                for (uint32_t ci = 0; ci < ciCount; ++ci) {
                                                    const uint64_t weightOffset =
                                                        weightCoBase +
                                                        static_cast<uint64_t>(ciBase + ci) *
                                                            kernelSize +
                                                        static_cast<uint64_t>(kh) * t_->KW + kw;
                                                    const float weightValue = GetWideWeight(
                                                        cachedWeight, weightOffset, weightCoBase);
                                                    Axpy(vectorAccum, vectorInput[ci * laneCount],
                                                         weightValue, laneCount);
                                                }
                                                AscendC::PipeBarrier<PIPE_ALL>();
                                            }
                                        } else {
                                            for (uint32_t ci = 0; ci < t_->CIn; ++ci) {
                                                const uint64_t inputOffset =
                                                    inputBatchBase +
                                                    static_cast<uint64_t>(ci) * spatialIn +
                                                    static_cast<uint64_t>(hi) * t_->WIn + wi;
                                                DataCopyExtParams inputCopyParams{
                                                    1,
                                                    static_cast<uint32_t>(laneCount *
                                                                          sizeof(float)),
                                                    0, 0, 0};
                                                const DataCopyPadExtParams<float> inputPadParams{
                                                    false, 0, 0, 0.0f};
                                                DataCopyPad(vectorInput, input_[inputOffset],
                                                            inputCopyParams, inputPadParams);
                                                AscendC::PipeBarrier<PIPE_ALL>();
                                                const uint64_t weightOffset =
                                                    weightCoBase +
                                                    static_cast<uint64_t>(ci) * kernelSize +
                                                    static_cast<uint64_t>(kh) * t_->KW + kw;
                                                const float weightValue = GetWideWeight(
                                                    cachedWeight, weightOffset, weightCoBase);
                                                Axpy(vectorAccum, vectorInput, weightValue,
                                                     laneCount);
                                                AscendC::PipeBarrier<PIPE_ALL>();
                                            }
                                        }
                                    } else {
                                        if constexpr (DoubleBuffer) {
                                            DataCopyExtParams inputCopyParams{
                                                1, static_cast<uint32_t>(laneCount * sizeof(float)),
                                                0, 0, 0};
                                            const DataCopyPadExtParams<float> inputPadParams{
                                                false, 0, 0, 0.0f};
                                            LocalTensor<float> firstInput =
                                                vectorInputQueue_.AllocTensor<float>();
                                            const uint64_t firstInputOffset =
                                                inputBatchBase +
                                                static_cast<uint64_t>(hi) * t_->WIn + wi;
                                            DataCopyPad(firstInput, input_[firstInputOffset],
                                                        inputCopyParams, inputPadParams);
                                            vectorInputQueue_.EnQue(firstInput);
                                            for (uint32_t ci = 0; ci < t_->CIn; ++ci) {
                                                LocalTensor<float> currentInput =
                                                    vectorInputQueue_.DeQue<float>();
                                                if (ci + 1U < t_->CIn) {
                                                    LocalTensor<float> nextInput =
                                                        vectorInputQueue_.AllocTensor<float>();
                                                    const uint64_t nextInputOffset =
                                                        inputBatchBase +
                                                        static_cast<uint64_t>(ci + 1U) * spatialIn +
                                                        static_cast<uint64_t>(hi) * t_->WIn + wi;
                                                    DataCopyPad(nextInput, input_[nextInputOffset],
                                                                inputCopyParams, inputPadParams);
                                                    vectorInputQueue_.EnQue(nextInput);
                                                }
                                                const uint64_t weightOffset =
                                                    weightCoBase +
                                                    static_cast<uint64_t>(ci) * kernelSize +
                                                    static_cast<uint64_t>(kh) * t_->KW + kw;
                                                const float weightValue = GetWideWeight(
                                                    cachedWeight, weightOffset, weightCoBase);
                                                Axpy(vectorAccum, currentInput, weightValue,
                                                     laneCount);
                                                SetFlag<HardEvent::V_S>(vectorToScalarEvent_);
                                                WaitFlag<HardEvent::V_S>(vectorToScalarEvent_);
                                                vectorInputQueue_.FreeTensor(currentInput);
                                            }
                                        } else {
                                            for (uint32_t ci = 0; ci < t_->CIn; ++ci) {
                                                const uint64_t inputOffset =
                                                    inputBatchBase +
                                                    static_cast<uint64_t>(ci) * spatialIn +
                                                    static_cast<uint64_t>(hi) * t_->WIn + wi;
                                                DataCopyExtParams inputCopyParams{
                                                    1,
                                                    static_cast<uint32_t>(laneCount *
                                                                          sizeof(float)),
                                                    0, 0, 0};
                                                const DataCopyPadExtParams<float> inputPadParams{
                                                    false, 0, 0, 0.0f};
                                                DataCopyPad(vectorInput, input_[inputOffset],
                                                            inputCopyParams, inputPadParams);
                                                AscendC::PipeBarrier<PIPE_ALL>();
                                                const uint64_t weightOffset =
                                                    weightCoBase +
                                                    static_cast<uint64_t>(ci) * kernelSize +
                                                    static_cast<uint64_t>(kh) * t_->KW + kw;
                                                const float weightValue = GetWideWeight(
                                                    cachedWeight, weightOffset, weightCoBase);
                                                Axpy(vectorAccum, vectorInput, weightValue,
                                                     laneCount);
                                                AscendC::PipeBarrier<PIPE_ALL>();
                                            }
                                        }
                                    }
                                }
                            }
                            if constexpr (DoubleBuffer) {
                                SetFlag<HardEvent::V_S>(vectorToScalarEvent_);
                                WaitFlag<HardEvent::V_S>(vectorToScalarEvent_);
                            }
                            for (uint32_t lane = 0; lane < laneCount; ++lane) {
                                outputLocal.SetValue(m + lane,
                                                     FromFloat<OutT>(vectorAccum.GetValue(lane)));
                            }
                            m += laneCount;
                        }
                    } else if constexpr (FullReduction && SpatialBatch > 1U) {
                        const uint32_t rowRemain = t_->WOut - wo;
                        const uint32_t tileRemain = tileCount - m;
                        const uint32_t laneCount =
                            rowRemain < tileRemain
                                ? (rowRemain < SpatialBatch ? rowRemain : SpatialBatch)
                                : (tileRemain < SpatialBatch ? tileRemain : SpatialBatch);
                        float accumulators[SpatialBatch];
#pragma unroll
                        for (uint32_t lane = 0; lane < SpatialBatch; ++lane) {
                            accumulators[lane] = biasValue;
                        }
                        for (uint32_t kh = 0; kh < t_->KH; ++kh) {
                            const int64_t hi = static_cast<int64_t>(ho) * t_->strideH +
                                               static_cast<int64_t>(kh) * t_->dilationH -
                                               t_->padTop;
                            if (hi < 0 || hi >= static_cast<int64_t>(t_->HIn)) {
                                continue;
                            }
                            for (uint32_t kw = 0; kw < t_->KW; ++kw) {
                                for (uint32_t ci = 0; ci < t_->CIn; ++ci) {
                                    const uint64_t weightOffset =
                                        weightCoBase + static_cast<uint64_t>(ci) * kernelSize +
                                        static_cast<uint64_t>(kh) * t_->KW + kw;
                                    const float weightValue =
                                        ToFloat(weight_.GetValue(weightOffset));
#pragma unroll
                                    for (uint32_t lane = 0; lane < SpatialBatch; ++lane) {
                                        if (lane < laneCount) {
                                            const int64_t wi =
                                                static_cast<int64_t>(wo + lane) * t_->strideW +
                                                static_cast<int64_t>(kw) * t_->dilationW -
                                                t_->padLeft;
                                            if (wi >= 0 && wi < static_cast<int64_t>(t_->WIn)) {
                                                const uint64_t inputOffset =
                                                    inputBatchBase +
                                                    static_cast<uint64_t>(ci) * spatialIn +
                                                    static_cast<uint64_t>(hi) * t_->WIn +
                                                    static_cast<uint64_t>(wi);
                                                accumulators[lane] +=
                                                    ToFloat(input_.GetValue(inputOffset)) *
                                                    weightValue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for (uint32_t lane = 0; lane < laneCount; ++lane) {
                            outputLocal.SetValue(m + lane, FromFloat<OutT>(accumulators[lane]));
                        }
                        m += laneCount;
                    } else if constexpr (FullReduction) {
                        float acc = biasValue;
                        for (uint32_t kh = 0; kh < t_->KH; ++kh) {
                            const int64_t hi = static_cast<int64_t>(ho) * t_->strideH +
                                               static_cast<int64_t>(kh) * t_->dilationH -
                                               t_->padTop;
                            if (hi < 0 || hi >= static_cast<int64_t>(t_->HIn)) {
                                continue;
                            }
                            for (uint32_t kw = 0; kw < t_->KW; ++kw) {
                                const int64_t wi = static_cast<int64_t>(wo) * t_->strideW +
                                                   static_cast<int64_t>(kw) * t_->dilationW -
                                                   t_->padLeft;
                                if (wi < 0 || wi >= static_cast<int64_t>(t_->WIn)) {
                                    continue;
                                }
                                for (uint32_t ci = 0; ci < t_->CIn; ++ci) {
                                    const uint64_t inputOffset =
                                        inputBatchBase + static_cast<uint64_t>(ci) * spatialIn +
                                        static_cast<uint64_t>(hi) * t_->WIn +
                                        static_cast<uint64_t>(wi);
                                    const uint64_t weightOffset =
                                        weightCoBase + static_cast<uint64_t>(ci) * kernelSize +
                                        static_cast<uint64_t>(kh) * t_->KW + kw;
                                    acc += ToFloat(input_.GetValue(inputOffset)) *
                                           ToFloat(weight_.GetValue(weightOffset));
                                }
                            }
                        }
                        outputLocal.SetValue(m, FromFloat<OutT>(acc));
                        ++m;
                    } else {
                        float acc = biasValue;
                        for (uint32_t ci = 0; ci < t_->CIn; ++ci) {
                            const uint64_t inputChannelBase =
                                inputBatchBase + static_cast<uint64_t>(ci) * spatialIn;
                            const uint64_t weightChannelBase =
                                weightCoBase + static_cast<uint64_t>(ci) * kernelSize;
                            for (uint32_t kh = 0; kh < t_->KH; ++kh) {
                                const int64_t hi = static_cast<int64_t>(ho) * t_->strideH +
                                                   static_cast<int64_t>(kh) * t_->dilationH -
                                                   t_->padTop;
                                if (hi < 0 || hi >= static_cast<int64_t>(t_->HIn)) {
                                    continue;
                                }
                                for (uint32_t kw = 0; kw < t_->KW; ++kw) {
                                    const int64_t wi = static_cast<int64_t>(wo) * t_->strideW +
                                                       static_cast<int64_t>(kw) * t_->dilationW -
                                                       t_->padLeft;
                                    if (wi < 0 || wi >= static_cast<int64_t>(t_->WIn)) {
                                        continue;
                                    }
                                    const uint64_t inputOffset =
                                        inputChannelBase + static_cast<uint64_t>(hi) * t_->WIn +
                                        static_cast<uint64_t>(wi);
                                    const uint64_t weightOffset =
                                        weightChannelBase + static_cast<uint64_t>(kh) * t_->KW + kw;
                                    acc += ToFloat(input_.GetValue(inputOffset)) *
                                           ToFloat(weight_.GetValue(weightOffset));
                                }
                            }
                        }
                        outputLocal.SetValue(m, FromFloat<OutT>(acc));
                        ++m;
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopyExtParams copyParams;
                copyParams.blockCount = 1;
                copyParams.blockLen = tileCount * sizeof(OutT);
                copyParams.srcStride = 0;
                copyParams.dstStride = 0;
                copyParams.rsv = 0;
                DataCopyPad(output_[outputCoBase + tileStart], outputLocal, copyParams);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
  private:
    __aicore__ inline float GetWideWeight(const LocalTensor<float> &cachedWeight,
                                          uint64_t weightOffset, uint64_t weightCoBase) {
        if constexpr (CacheWeights) {
            return cachedWeight.GetValue(weightOffset - weightCoBase);
        }
        return ToFloat(weight_.GetValue(weightOffset));
    }
    static constexpr uint32_t kOutputTile = 512;
    static constexpr uint32_t kMaxCachedWeights = 4096;
    const Conv2DTilingData *t_ = nullptr;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> outputBuffer_;
    TBuf<TPosition::VECCALC> vectorAccumBuffer_;
    TBuf<TPosition::VECCALC> vectorInputBuffer_;
    TBuf<TPosition::VECCALC> weightCacheBuffer_;
    TQue<QuePosition::VECIN, 2> vectorInputQueue_;
    TEventID vectorToScalarEvent_ = 0;
    TEventID mte2ToScalarWeightEvent_ = 0;
    GlobalTensor<InT> input_;
    GlobalTensor<InT> weight_;
    GlobalTensor<InT> bias_;
    GlobalTensor<OutT> output_;
};
template <typename DataT, uint32_t CubeN, uint32_t MaxKernelArea, uint32_t MaxM,
          uint32_t InputChunkSpatial = 256U, bool SplitKOverlap = false,
          bool SpatialMajorInputTasks = false, bool MediumInputB32 = false>
class RuntimeLoad3DConv {
  public:
    using InternalT = typename std::conditional<IsSameType<DataT, float>::value, float, half>::type;
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                GM_ADDR scratch, const Conv2DTilingData *tiling, TPipe *pipe) {
        t_ = tiling;
        pipe_ = pipe;
        spatialIn_ = t_->HIn * t_->WIn;
        spatialOut_ = t_->HOut * t_->WOut;
        kernelArea_ = t_->KH * t_->KW;
        cinBlocks_ = t_->CIn / kC0;
        coutBlocks_ = t_->COut / kCubeN;
        paddedH_ = t_->HIn + 2U * t_->padTop;
        rowElems_ = t_->WIn * kC0;
        weightBlockElems_ = kC0 * kernelArea_ * kCubeN;
        taskRows_ = (t_->HOut + t_->load3dRows - 1U) / t_->load3dRows;
        tileCols_ = t_->load3dM / t_->load3dRows;
        if (tileCols_ == 0U) {
            tileCols_ = t_->WOut;
        }
        taskCols_ = (t_->WOut + tileCols_ - 1U) / tileCols_;
        spatialTasks_ = t_->N * taskRows_ * taskCols_;
        totalJobs_ = spatialTasks_ * coutBlocks_;
        inputChunkSpatial_ = kInputChunkSpatial;
        if constexpr (IsSameType<DataT, half>::value && kCubeN == 128U &&
                      InputChunkSpatial > 256U) {
            const uint32_t inputBlocks = t_->N * cinBlocks_;
            constexpr uint32_t kTransformWeightSlices = 2U;
            const uint32_t weightTasks = coutBlocks_ * cinBlocks_ * kTransformWeightSlices;
            const uint32_t inputWorkers =
                weightTasks < t_->aivWorkers ? t_->aivWorkers - weightTasks : t_->aivWorkers;
            const uint32_t desiredChunks =
                inputBlocks == 0U ? 1U : (inputWorkers + inputBlocks - 1U) / inputBlocks;
            if (desiredChunks > 1U) {
                const uint32_t balanced =
                    ((spatialIn_ + desiredChunks - 1U) / desiredChunks + 15U) & ~15U;
                if (balanced < inputChunkSpatial_) {
                    inputChunkSpatial_ = balanced;
                }
            }
        }
        chunksPerInputBlock_ = (spatialIn_ + inputChunkSpatial_ - 1U) / inputChunkSpatial_;
        const uint32_t maxFirstRowTask = (t_->blockDim - 1U) / coutBlocks_ < taskRows_
                                             ? (t_->blockDim - 1U) / coutBlocks_
                                             : taskRows_ - 1U;
        const uint32_t initialRows =
            maxFirstRowTask * t_->load3dRows * t_->strideH + t_->load3dPatchRows;
        const uint32_t initialSpatial = (initialRows < t_->HIn ? initialRows : t_->HIn) * t_->WIn;
        initialChunksPerBlock_ = (initialSpatial + inputChunkSpatial_ - 1U) / inputChunkSpatial_;
        if (initialChunksPerBlock_ > chunksPerInputBlock_) {
            initialChunksPerBlock_ = chunksPerInputBlock_;
        }
        if constexpr (IsSameType<DataT, bfloat16_t>::value || IsSameType<DataT, float>::value) {
            initialChunksPerBlock_ = chunksPerInputBlock_;
        }
        const uint64_t inputCount = static_cast<uint64_t>(t_->N) * t_->CIn * spatialIn_;
        const uint64_t paddedInputCount =
            static_cast<uint64_t>(t_->N) * cinBlocks_ * paddedH_ * rowElems_;
        const uint64_t weightCount = static_cast<uint64_t>(t_->COut) * t_->CIn * kernelArea_;
        const uint64_t packedWeightCount =
            static_cast<uint64_t>(coutBlocks_) * cinBlocks_ * weightBlockElems_;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(input), inputCount);
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(weight), weightCount);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(output),
                                static_cast<uint64_t>(t_->N) * t_->COut * spatialOut_);
        if (t_->hasBias != 0U) {
            bias_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(bias), t_->COut);
        }
        fmap_.SetGlobalBuffer(reinterpret_cast<__gm__ InternalT *>(scratch), paddedInputCount);
        const uint64_t fmapBytes = paddedInputCount * sizeof(InternalT);
        weightK_.SetGlobalBuffer(reinterpret_cast<__gm__ InternalT *>(scratch + fmapBytes),
                                 packedWeightCount);
        const uint64_t weightBytes = packedWeightCount * sizeof(InternalT);
        const uint64_t biasHalfBytes =
            kFuseBf16Bias ? static_cast<uint64_t>(t_->COut) * sizeof(half) : 0U;
        if constexpr (kFuseBf16Bias) {
            biasHalf_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half *>(scratch + fmapBytes + weightBytes), t_->COut);
        }
        cube_.SetGlobalBuffer(
            reinterpret_cast<__gm__ InternalT *>(scratch + fmapBytes + weightBytes + biasHalfBytes),
            static_cast<uint64_t>(t_->blockDim) * 2U * kMaxM * kCubeN);
        if constexpr (kDeferredFp32Refine) {
            const uint64_t cubeBytes =
                static_cast<uint64_t>(t_->blockDim) * 2U * kMaxM * kCubeN * sizeof(InternalT);
            GM_ADDR refineBase = scratch + fmapBytes + weightBytes + biasHalfBytes + cubeBytes;
            refineCounts_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(refineBase),
                                          kMaxAivWorkers * kCountSlotWords);
            refineDesc_.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint32_t *>(refineBase + kRefineCountBytes),
                kMaxAivWorkers * kMaxDeferredGroups * kDescriptorWords);
        }
        if ASCEND_IS_AIC {
            pipe_->InitBuffer(a1_, kA1BufferElems * sizeof(InternalT));
            pipe_->InitBuffer(b1_, kB1Slots * kMaxWeightBlockElems * sizeof(InternalT));
            pipe_->InitBuffer(a2_, kA2Slots * kMaxM * kMaxKBlock * sizeof(InternalT));
            pipe_->InitBuffer(b2_, kMaxKBlock * kCubeN * sizeof(InternalT));
            pipe_->InitBuffer(c0_, kC0JobSlots * kMaxM * kCubeN * sizeof(float));
            if constexpr ((IsSameType<DataT, half>::value && CubeN != 64U) || kFuseBf16Bias) {
                pipe_->InitBuffer(biasC1_, kCubeN * sizeof(half));
                pipe_->InitBuffer(biasC2_, kCubeN * sizeof(float));
            }
            mte2ToMte1Event_[0] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
            mte2ToMte1Event_[1] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
            if constexpr (IsSameType<DataT, bfloat16_t>::value || SplitKOverlap) {
                mte1ToMEvent_[0] = pipe_->AllocEventID<HardEvent::MTE1_M>();
                mte1ToMEvent_[1] = pipe_->AllocEventID<HardEvent::MTE1_M>();
            }
            if constexpr (IsSameType<DataT, bfloat16_t>::value) {
                mToMte1Event_[0] = pipe_->AllocEventID<HardEvent::M_MTE1>();
                mToMte1Event_[1] = pipe_->AllocEventID<HardEvent::M_MTE1>();
            }
        }
        if ASCEND_IS_AIV {
            pipe_->InitBuffer(vecSrc_, kVecSrcElems * sizeof(DataT));
            pipe_->InitBuffer(vecDst_, kVecDstBytes);
            pipe_->InitBuffer(offsets_, kOffsetElems * sizeof(uint32_t));
            if constexpr (kDeferredFp32Refine) {
                pipe_->InitBuffer(refineList_, kRefineListWords * sizeof(uint32_t));
            }
            storeMte2ToVEvent_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
            storeVToMte3Event_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
            storeVToSEvent_ = pipe_->AllocEventID<HardEvent::V_S>();
            storeSToMte3Event_ = pipe_->AllocEventID<HardEvent::S_MTE3>();
            refineVToMte2Event_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
            refineMte2ToSEvent_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
            refineSToMte2Event_ = pipe_->AllocEventID<HardEvent::S_MTE2>();
            if constexpr (kDeferredFp32Refine) {
                deferredMte2ToSEvent_[0] = pipe_->AllocEventID<HardEvent::MTE2_S>();
                deferredMte2ToSEvent_[1] = pipe_->AllocEventID<HardEvent::MTE2_S>();
                deferredSToMte2Event_[0] = pipe_->AllocEventID<HardEvent::S_MTE2>();
                deferredSToMte2Event_[1] = pipe_->AllocEventID<HardEvent::S_MTE2>();
            }
        }
    }
    __aicore__ inline void Process() {
        if ASCEND_IS_AIV {
            if constexpr (kGroupedBf16) {
                ProcessAivGrouped();
            } else {
                ProcessAiv();
            }
        }
        if ASCEND_IS_AIC {
            if constexpr (kGroupedBf16) {
                ProcessAicGrouped();
            } else {
                ProcessAic();
            }
        }
    }
  private:
    __aicore__ inline uint32_t Parent() const {
        if ASCEND_IS_AIV {
            const uint32_t ratio = GetTaskRation();
            return ratio == 0U ? 0U : GetBlockIdx() / ratio;
        }
        return GetBlockIdx();
    }
    __aicore__ inline uint32_t ComputeBlocks() const {
        if constexpr (IsSameType<DataT, half>::value && kCubeN == 128U &&
                      InputChunkSpatial <= 256U) {
            const uint32_t halfJobs = totalJobs_ >> 1U;
            const bool balancedTwoWave =
                spatialIn_ <= 512U && t_->N > 1U && totalJobs_ > t_->blockDim &&
                totalJobs_ <= 2U * t_->blockDim && (totalJobs_ & 1U) == 0U &&
                halfJobs >= coutBlocks_ && (halfJobs % coutBlocks_) == 0U;
            if (balancedTwoWave) {
                return halfJobs;
            }
        }
        return t_->blockDim;
    }
    __aicore__ inline void TransformInputChunk(uint32_t task) {
        const uint32_t block = task / chunksPerInputBlock_;
        const uint32_t chunk = task - block * chunksPerInputBlock_;
        const uint32_t batch = block / cinBlocks_;
        const uint32_t ciBlock = block - batch * cinBlocks_;
        LocalTensor<DataT> src = vecSrc_.Get<DataT>();
        LocalTensor<InternalT> converted = vecSrc_.Get<InternalT>();
        LocalTensor<float> floatStage = vecDst_.Get<float>();
        LocalTensor<InternalT> dst = vecDst_.Get<InternalT>();
        const uint64_t fmapBase = static_cast<uint64_t>(block) * paddedH_ * rowElems_;
        if (chunk == 0U) {
            Duplicate(dst, static_cast<InternalT>(0.0f), rowElems_);
            SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            const DataCopyParams zeroCopy{
                1U, static_cast<uint16_t>(rowElems_ * sizeof(InternalT) / 32U), 0U, 0U};
            for (uint32_t row = 0U; row < t_->padTop; ++row) {
                DataCopy(fmap_[fmapBase + static_cast<uint64_t>(row) * rowElems_], dst, zeroCopy);
                DataCopy(fmap_[fmapBase + static_cast<uint64_t>(paddedH_ - 1U - row) * rowElems_],
                         dst, zeroCopy);
            }
            PipeBarrier<PIPE_ALL>();
        }
        const uint32_t spatialStart = chunk * inputChunkSpatial_;
        const uint32_t count = spatialStart + inputChunkSpatial_ < spatialIn_
                                   ? inputChunkSpatial_
                                   : spatialIn_ - spatialStart;
        const uint64_t inputBase = static_cast<uint64_t>(batch) * t_->CIn * spatialIn_ +
                                   static_cast<uint64_t>(ciBlock) * kC0 * spatialIn_ + spatialStart;
        if constexpr (IsSameType<DataT, float>::value) {
            DataCopyParams in;
            in.blockCount = kC0;
            in.blockLen = static_cast<uint16_t>(count * sizeof(DataT) / 32U);
            in.srcStride = static_cast<uint16_t>((spatialIn_ - count) * sizeof(DataT) / 32U);
            in.dstStride = 0U;
            DataCopy(src, input_[inputBase], in);
            const bool useB32 = chunksPerInputBlock_ >= 7U ||
                                (MediumInputB32 && chunksPerInputBlock_ >= 4U);
            if (useB32 && (count & 15U) == 0U) {
                SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
                uint64_t srcAddr[16];
                uint64_t dstAddr[16];
#pragma unroll
                for (uint32_t i = 0U; i < kC0; ++i) {
                    srcAddr[i] = reinterpret_cast<uint64_t>(src[i * count].GetPhyAddr());
                    srcAddr[kC0 + i] =
                        reinterpret_cast<uint64_t>(src[i * count + 8U].GetPhyAddr());
                    dstAddr[2U * i] =
                        reinterpret_cast<uint64_t>(dst[i * kC0].GetPhyAddr());
                    dstAddr[2U * i + 1U] =
                        reinterpret_cast<uint64_t>(dst[(8U + i) * kC0].GetPhyAddr());
                }
                WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
                TransDataTo5HDParams trans;
                trans.repeatTimes = static_cast<uint16_t>(count / 16U);
                trans.srcRepStride = trans.repeatTimes == 1U ? 0U : 2U;
                trans.dstRepStride = trans.repeatTimes == 1U ? 0U : 16U;
                TransDataTo5HD<float>(dstAddr, srcAddr, trans);
                SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                const DataCopyParams out{
                    1U, static_cast<uint16_t>(kC0 * count * sizeof(InternalT) / 32U), 0U, 0U};
                DataCopy(fmap_[fmapBase + static_cast<uint64_t>(t_->padTop) * rowElems_ +
                               static_cast<uint64_t>(spatialStart) * kC0],
                         dst, out);
                PipeBarrier<PIPE_ALL>();
                return;
            }
            PipeBarrier<PIPE_ALL>();
            LocalTensor<int32_t> inputOff = offsets_.Get<int32_t>();
            LocalTensor<int32_t> posIndex = vecDst_.Get<int32_t>();
            LocalTensor<int32_t> alignedIndex = posIndex[kMaxInputChunkElems];
            const uint32_t transformElems = kC0 * count;
            ArithProgression(inputOff, static_cast<int32_t>(0), static_cast<int32_t>(1),
                             transformElems);
            PipeBarrier<PIPE_V>();
            ShiftRight(posIndex, inputOff, static_cast<int32_t>(3), transformElems);
            PipeBarrier<PIPE_V>();
            ShiftLeft(alignedIndex, posIndex, static_cast<int32_t>(3), transformElems);
            PipeBarrier<PIPE_V>();
            Sub(inputOff, inputOff, alignedIndex, transformElems);
            PipeBarrier<PIPE_V>();
            Muls(inputOff, inputOff, static_cast<int32_t>(count * sizeof(DataT)), transformElems);
            Muls(posIndex, posIndex, static_cast<int32_t>(sizeof(DataT)), transformElems);
            PipeBarrier<PIPE_V>();
            Add(inputOff, inputOff, posIndex, transformElems);
            PipeBarrier<PIPE_V>();
            Gather(dst, src, inputOff.ReinterpretCast<uint32_t>(), 0U, transformElems);
            PipeBarrier<PIPE_ALL>();
            const DataCopyParams out{
                1U, static_cast<uint16_t>(transformElems * sizeof(InternalT) / 32U), 0U, 0U};
            DataCopy(fmap_[fmapBase + static_cast<uint64_t>(t_->padTop) * rowElems_ +
                           static_cast<uint64_t>(spatialStart) * kC0],
                     dst, out);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        const uint32_t transformSpatial = (count + 15U) & ~15U;
        if (transformSpatial == count) {
            DataCopyParams in;
            in.blockCount = kC0;
            in.blockLen = static_cast<uint16_t>(count * sizeof(DataT) / 32U);
            in.srcStride = static_cast<uint16_t>((spatialIn_ - count) * sizeof(DataT) / 32U);
            in.dstStride = 0U;
            DataCopy(src, input_[inputBase], in);
        } else {
            Duplicate(src, static_cast<DataT>(0.0f), kC0 * transformSpatial);
            PipeBarrier<PIPE_ALL>();
            const DataCopyExtParams in{1U, static_cast<uint32_t>(count * sizeof(DataT)), 0U, 0U,
                                       0U};
            const DataCopyPadExtParams<DataT> pad{
                true, 0U, static_cast<uint8_t>(transformSpatial - count), static_cast<DataT>(0.0f)};
            for (uint32_t ci = 0U; ci < kC0; ++ci) {
                DataCopyPad(src[ci * transformSpatial],
                            input_[inputBase + static_cast<uint64_t>(ci) * spatialIn_], in, pad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        if constexpr (IsSameType<DataT, bfloat16_t>::value) {
            Cast(floatStage, src, RoundMode::CAST_NONE, kC0 * transformSpatial);
            PipeBarrier<PIPE_ALL>();
            Cast(converted, floatStage, RoundMode::CAST_NONE, kC0 * transformSpatial);
            PipeBarrier<PIPE_ALL>();
        }
        uint64_t srcAddr[kC0];
        uint64_t dstAddr[kC0];
        for (uint32_t i = 0U; i < kC0; ++i) {
            srcAddr[i] = reinterpret_cast<uint64_t>(converted[i * transformSpatial].GetPhyAddr());
            dstAddr[i] = reinterpret_cast<uint64_t>(dst[i * kC0].GetPhyAddr());
        }
        TransDataTo5HDParams trans;
        trans.repeatTimes = static_cast<uint16_t>(transformSpatial / kC0);
        trans.srcRepStride = 1U;
        trans.dstRepStride = kC0;
        if constexpr (IsSameType<DataT, bfloat16_t>::value) {
            if (transformSpatial == kC0) {
                SetFlag<HardEvent::V_S>(storeVToSEvent_);
                WaitFlag<HardEvent::V_S>(storeVToSEvent_);
                for (uint32_t spatial = 0U; spatial < kC0; ++spatial) {
                    for (uint32_t ci = 0U; ci < kC0; ++ci) {
                        dst.SetValue(spatial * kC0 + ci, converted.GetValue(ci * kC0 + spatial));
                    }
                }
                SetFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
                WaitFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
            } else {
                TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
                SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            }
        } else {
            TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
            SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
        }
        const DataCopyParams out{1U, static_cast<uint16_t>(count * kC0 * sizeof(InternalT) / 32U),
                                 0U, 0U};
        DataCopy(fmap_[fmapBase + static_cast<uint64_t>(t_->padTop) * rowElems_ +
                       static_cast<uint64_t>(spatialStart) * kC0],
                 dst, out);
        if constexpr (IsSameType<DataT, half>::value && kCubeN == 128U &&
                      InputChunkSpatial > 256U) {
            if (singleTransformWave_) {
                PipeBarrier<PIPE_MTE3>();
            } else {
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void TransformWeightBlock(uint32_t block) {
        const uint32_t coBlock = block / cinBlocks_;
        const uint32_t ciBlock = block - coBlock * cinBlocks_;
        LocalTensor<DataT> src = vecSrc_.Get<DataT>();
        LocalTensor<InternalT> converted = vecSrc_.Get<InternalT>();
        LocalTensor<float> floatStage = vecDst_.Get<float>();
        LocalTensor<InternalT> dst = vecDst_.Get<InternalT>();
        const uint32_t kBlock = kC0 * kernelArea_;
        if constexpr (IsSameType<DataT, bfloat16_t>::value && kCubeN > 32U) {
            for (uint32_t slice = 0U; slice < 2U; ++slice) {
                DataCopyParams splitIn;
                splitIn.blockCount = 32U;
                splitIn.blockLen = static_cast<uint16_t>(kBlock * sizeof(DataT) / 32U);
                splitIn.srcStride =
                    static_cast<uint16_t>((t_->CIn - kC0) * kernelArea_ * sizeof(DataT) / 32U);
                splitIn.dstStride = 0U;
                const uint64_t splitSource =
                    static_cast<uint64_t>(coBlock) * kCubeN * t_->CIn * kernelArea_ +
                    static_cast<uint64_t>(slice) * 32U * t_->CIn * kernelArea_ +
                    static_cast<uint64_t>(ciBlock) * kC0 * kernelArea_;
                DataCopy(src, weight_[splitSource], splitIn);
                SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
                WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
                const uint32_t splitElems = 32U * kBlock;
                Cast(floatStage, src, RoundMode::CAST_NONE, splitElems);
                PipeBarrier<PIPE_ALL>();
                Cast(converted, floatStage, RoundMode::CAST_NONE, splitElems);
                PipeBarrier<PIPE_ALL>();
                TransDataTo5HDParams splitTrans;
                splitTrans.repeatTimes = static_cast<uint16_t>(kernelArea_);
                splitTrans.srcRepStride = 1U;
                splitTrans.dstRepStride = 32U;
                for (uint32_t coGroup = 0U; coGroup < 2U; ++coGroup) {
                    uint64_t srcAddr[kC0];
                    uint64_t dstAddr[kC0];
                    for (uint32_t i = 0U; i < kC0; ++i) {
                        srcAddr[i] = reinterpret_cast<uint64_t>(
                            converted[(coGroup * kC0 + i) * kBlock].GetPhyAddr());
                        dstAddr[i] =
                            reinterpret_cast<uint64_t>(dst[i * 32U + coGroup * kC0].GetPhyAddr());
                    }
                    TransDataTo5HD<InternalT>(dstAddr, srcAddr, splitTrans);
                }
                PipeBarrier<PIPE_ALL>();
                const DataCopyParams splitReorder{
                    static_cast<uint16_t>(kC0),
                    static_cast<uint16_t>(32U * sizeof(InternalT) / 32U),
                    static_cast<uint16_t>((kernelArea_ - 1U) * 32U * sizeof(InternalT) / 32U), 0U};
                for (uint32_t p = 0U; p < kernelArea_; ++p) {
                    DataCopy(converted[p * kC0 * 32U], dst[p * 32U], splitReorder);
                }
                SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                const DataCopyParams splitOut{static_cast<uint16_t>(kernelArea_ * kC0),
                                              static_cast<uint16_t>(32U * sizeof(InternalT) / 32U),
                                              0U,
                                              static_cast<uint16_t>(32U * sizeof(InternalT) / 32U)};
                DataCopy(weightK_[static_cast<uint64_t>(block) * weightBlockElems_ + slice * 32U],
                         converted, splitOut);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        DataCopyParams in;
        in.blockCount = kCubeN;
        in.blockLen = static_cast<uint16_t>(kBlock * sizeof(DataT) / 32U);
        in.srcStride = static_cast<uint16_t>((t_->CIn - kC0) * kernelArea_ * sizeof(DataT) / 32U);
        in.dstStride = 0U;
        const uint64_t source = static_cast<uint64_t>(coBlock) * kCubeN * t_->CIn * kernelArea_ +
                                static_cast<uint64_t>(ciBlock) * kC0 * kernelArea_;
        DataCopy(src, weight_[source], in);
        SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        if constexpr (IsSameType<DataT, float>::value) {
            LocalTensor<int32_t> off = offsets_.Get<int32_t>();
            for (uint32_t ci = 0U; ci < kC0; ++ci) {
                ArithProgression(off[ci * kCubeN],
                                 static_cast<int32_t>(ci * kernelArea_ * sizeof(DataT)),
                                 static_cast<int32_t>(kC0 * kernelArea_ * sizeof(DataT)), kCubeN);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t p = 0U; p < kernelArea_; ++p) {
                Gather(dst[p * kC0 * kCubeN], src, off.ReinterpretCast<uint32_t>(),
                       p * sizeof(DataT), kC0 * kCubeN);
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyParams out{
                1U, static_cast<uint16_t>(weightBlockElems_ * sizeof(InternalT) / 32U), 0U, 0U};
            DataCopy(weightK_[static_cast<uint64_t>(block) * weightBlockElems_], dst, out);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if constexpr (IsSameType<DataT, bfloat16_t>::value) {
            Cast(floatStage, src, RoundMode::CAST_NONE, weightBlockElems_);
            PipeBarrier<PIPE_ALL>();
            Cast(converted, floatStage, RoundMode::CAST_NONE, weightBlockElems_);
            PipeBarrier<PIPE_ALL>();
        }
        TransDataTo5HDParams trans;
        trans.repeatTimes = static_cast<uint16_t>(kernelArea_);
        trans.srcRepStride = 1U;
        trans.dstRepStride = kCubeN;
        for (uint32_t coGroup = 0U; coGroup < kCubeN / kC0; ++coGroup) {
            uint64_t srcAddr[kC0];
            uint64_t dstAddr[kC0];
            for (uint32_t i = 0U; i < kC0; ++i) {
                srcAddr[i] = reinterpret_cast<uint64_t>(
                    converted[(coGroup * kC0 + i) * kBlock].GetPhyAddr());
                dstAddr[i] =
                    reinterpret_cast<uint64_t>(dst[i * kCubeN + coGroup * kC0].GetPhyAddr());
            }
            TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
        }
        PipeBarrier<PIPE_ALL>();
        const DataCopyParams reorder{
            static_cast<uint16_t>(kC0), static_cast<uint16_t>(kCubeN * sizeof(InternalT) / 32U),
            static_cast<uint16_t>((kernelArea_ - 1U) * kCubeN * sizeof(InternalT) / 32U), 0U};
        for (uint32_t p = 0U; p < kernelArea_; ++p) {
            DataCopy(converted[p * kC0 * kCubeN], dst[p * kCubeN], reorder);
        }
        SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
        const DataCopyParams out{
            1U, static_cast<uint16_t>(weightBlockElems_ * sizeof(InternalT) / 32U), 0U, 0U};
        DataCopy(weightK_[static_cast<uint64_t>(block) * weightBlockElems_], converted, out);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void TransformWeightBlocks(uint32_t firstBlock, uint32_t blockCount) {
        if (blockCount == 1U) {
            TransformWeightBlock(firstBlock);
            return;
        }
        if constexpr (IsSameType<DataT, bfloat16_t>::value && kCubeN == 64U &&
                      MaxKernelArea <= 9U) {
            const uint32_t coBlock = firstBlock / cinBlocks_;
            const uint32_t ciBlock = firstBlock - coBlock * cinBlocks_;
            LocalTensor<DataT> src = vecSrc_.Get<DataT>();
            LocalTensor<InternalT> converted = vecSrc_.Get<InternalT>();
            LocalTensor<float> floatStage = vecDst_.Get<float>();
            LocalTensor<InternalT> dst = vecDst_.Get<InternalT>();
            const uint32_t kBlock = kC0 * kernelArea_;
            const uint32_t groupedK = blockCount * kBlock;
            const uint32_t groupedElems = kCubeN * groupedK;
            DataCopyParams in;
            in.blockCount = kCubeN;
            in.blockLen = static_cast<uint16_t>(groupedK * sizeof(DataT) / 32U);
            in.srcStride = static_cast<uint16_t>((t_->CIn - blockCount * kC0) * kernelArea_ *
                                                 sizeof(DataT) / 32U);
            in.dstStride = 0U;
            const uint64_t source =
                static_cast<uint64_t>(coBlock) * kCubeN * t_->CIn * kernelArea_ +
                static_cast<uint64_t>(ciBlock) * kC0 * kernelArea_;
            DataCopy(src, weight_[source], in);
            SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
            WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
            Cast(floatStage, src, RoundMode::CAST_NONE, groupedElems);
            PipeBarrier<PIPE_ALL>();
            Cast(converted, floatStage, RoundMode::CAST_NONE, groupedElems);
            PipeBarrier<PIPE_ALL>();
            TransDataTo5HDParams trans;
            trans.repeatTimes = static_cast<uint16_t>(kernelArea_);
            trans.srcRepStride = 1U;
            trans.dstRepStride = kCubeN;
            for (uint32_t group = 0U; group < blockCount; ++group) {
                for (uint32_t coGroup = 0U; coGroup < kCubeN / kC0; ++coGroup) {
                    uint64_t srcAddr[kC0];
                    uint64_t dstAddr[kC0];
                    for (uint32_t i = 0U; i < kC0; ++i) {
                        srcAddr[i] = reinterpret_cast<uint64_t>(
                            converted[(coGroup * kC0 + i) * groupedK + group * kBlock]
                                .GetPhyAddr());
                        dstAddr[i] = reinterpret_cast<uint64_t>(
                            dst[group * weightBlockElems_ + i * kCubeN + coGroup * kC0]
                                .GetPhyAddr());
                    }
                    TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
                }
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyParams reorder{
                static_cast<uint16_t>(kC0),
                static_cast<uint16_t>(kCubeN * sizeof(InternalT) / 32U),
                static_cast<uint16_t>((kernelArea_ - 1U) * kCubeN * sizeof(InternalT) / 32U),
                0U};
            for (uint32_t group = 0U; group < blockCount; ++group) {
                for (uint32_t p = 0U; p < kernelArea_; ++p) {
                    DataCopy(converted[group * weightBlockElems_ + p * kC0 * kCubeN],
                             dst[group * weightBlockElems_ + p * kCubeN], reorder);
                }
            }
            SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            const DataCopyParams out{
                1U,
                static_cast<uint16_t>(blockCount * weightBlockElems_ * sizeof(InternalT) / 32U),
                0U, 0U};
            DataCopy(weightK_[static_cast<uint64_t>(firstBlock) * weightBlockElems_], converted,
                     out);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if constexpr (IsSameType<DataT, bfloat16_t>::value && kCubeN == 64U) {
            const uint32_t coBlock = firstBlock / cinBlocks_;
            const uint32_t ciBlock = firstBlock - coBlock * cinBlocks_;
            LocalTensor<DataT> src = vecSrc_.Get<DataT>();
            LocalTensor<InternalT> converted = vecSrc_.Get<InternalT>();
            LocalTensor<float> floatStage = vecDst_.Get<float>();
            LocalTensor<InternalT> dst = vecDst_.Get<InternalT>();
            const uint32_t kBlock = kC0 * kernelArea_;
            const uint32_t groupedK = blockCount * kBlock;
            const uint32_t splitElemsPerBlock = 32U * kBlock;
            for (uint32_t slice = 0U; slice < 2U; ++slice) {
                DataCopyParams in;
                in.blockCount = 32U;
                in.blockLen = static_cast<uint16_t>(groupedK * sizeof(DataT) / 32U);
                in.srcStride = static_cast<uint16_t>((t_->CIn - blockCount * kC0) * kernelArea_ *
                                                     sizeof(DataT) / 32U);
                in.dstStride = 0U;
                const uint64_t source =
                    static_cast<uint64_t>(coBlock) * kCubeN * t_->CIn * kernelArea_ +
                    static_cast<uint64_t>(slice) * 32U * t_->CIn * kernelArea_ +
                    static_cast<uint64_t>(ciBlock) * kC0 * kernelArea_;
                DataCopy(src, weight_[source], in);
                SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
                WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
                const uint32_t splitElems = blockCount * splitElemsPerBlock;
                Cast(floatStage, src, RoundMode::CAST_NONE, splitElems);
                PipeBarrier<PIPE_ALL>();
                Cast(converted, floatStage, RoundMode::CAST_NONE, splitElems);
                PipeBarrier<PIPE_ALL>();
                TransDataTo5HDParams trans;
                trans.repeatTimes = static_cast<uint16_t>(kernelArea_);
                trans.srcRepStride = 1U;
                trans.dstRepStride = 32U;
                for (uint32_t group = 0U; group < blockCount; ++group) {
                    for (uint32_t coGroup = 0U; coGroup < 2U; ++coGroup) {
                        uint64_t srcAddr[kC0];
                        uint64_t dstAddr[kC0];
                        for (uint32_t i = 0U; i < kC0; ++i) {
                            srcAddr[i] = reinterpret_cast<uint64_t>(
                                converted[(coGroup * kC0 + i) * groupedK + group * kBlock]
                                    .GetPhyAddr());
                            dstAddr[i] = reinterpret_cast<uint64_t>(
                                dst[group * splitElemsPerBlock + i * 32U + coGroup * kC0]
                                    .GetPhyAddr());
                        }
                        TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                const DataCopyParams reorder{
                    static_cast<uint16_t>(kC0),
                    static_cast<uint16_t>(32U * sizeof(InternalT) / 32U),
                    static_cast<uint16_t>((kernelArea_ - 1U) * 32U * sizeof(InternalT) / 32U), 0U};
                for (uint32_t group = 0U; group < blockCount; ++group) {
                    for (uint32_t p = 0U; p < kernelArea_; ++p) {
                        DataCopy(converted[group * splitElemsPerBlock + p * kC0 * 32U],
                                 dst[group * splitElemsPerBlock + p * 32U], reorder);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                const DataCopyParams out{static_cast<uint16_t>(blockCount * kernelArea_ * kC0),
                                         static_cast<uint16_t>(32U * sizeof(InternalT) / 32U), 0U,
                                         static_cast<uint16_t>(32U * sizeof(InternalT) / 32U)};
                DataCopy(
                    weightK_[static_cast<uint64_t>(firstBlock) * weightBlockElems_ + slice * 32U],
                    converted, out);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        if constexpr (IsSameType<DataT, half>::value &&
                      (kCubeN == 64U || (kCubeN == 128U && InputChunkSpatial <= 256U))) {
            const uint32_t coBlock = firstBlock / cinBlocks_;
            const uint32_t ciBlock = firstBlock - coBlock * cinBlocks_;
            LocalTensor<InternalT> src = vecSrc_.Get<InternalT>();
            LocalTensor<InternalT> dst = vecDst_.Get<InternalT>();
            const uint32_t kBlock = kC0 * kernelArea_;
            const uint32_t groupedK = blockCount * kBlock;
            DataCopyParams in;
            in.blockCount = kCubeN;
            in.blockLen = static_cast<uint16_t>(groupedK * sizeof(DataT) / 32U);
            in.srcStride = static_cast<uint16_t>((t_->CIn - blockCount * kC0) * kernelArea_ *
                                                 sizeof(DataT) / 32U);
            in.dstStride = 0U;
            const uint64_t source =
                static_cast<uint64_t>(coBlock) * kCubeN * t_->CIn * kernelArea_ +
                static_cast<uint64_t>(ciBlock) * kC0 * kernelArea_;
            DataCopy(src, weight_[source], in);
            SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
            WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
            TransDataTo5HDParams trans;
            trans.repeatTimes = static_cast<uint16_t>(kernelArea_);
            trans.srcRepStride = 1U;
            trans.dstRepStride = kCubeN;
            for (uint32_t group = 0U; group < blockCount; ++group) {
                for (uint32_t coGroup = 0U; coGroup < kCubeN / kC0; ++coGroup) {
                    uint64_t srcAddr[kC0];
                    uint64_t dstAddr[kC0];
                    for (uint32_t i = 0U; i < kC0; ++i) {
                        srcAddr[i] = reinterpret_cast<uint64_t>(
                            src[(coGroup * kC0 + i) * groupedK + group * kBlock].GetPhyAddr());
                        dstAddr[i] = reinterpret_cast<uint64_t>(
                            dst[group * weightBlockElems_ + i * kCubeN + coGroup * kC0]
                                .GetPhyAddr());
                    }
                    TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
                }
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyParams reorder{
                static_cast<uint16_t>(kC0), static_cast<uint16_t>(kCubeN * sizeof(InternalT) / 32U),
                static_cast<uint16_t>((kernelArea_ - 1U) * kCubeN * sizeof(InternalT) / 32U), 0U};
            for (uint32_t group = 0U; group < blockCount; ++group) {
                for (uint32_t p = 0U; p < kernelArea_; ++p) {
                    DataCopy(src[group * weightBlockElems_ + p * kC0 * kCubeN],
                             dst[group * weightBlockElems_ + p * kCubeN], reorder);
                }
            }
            SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            const DataCopyParams out{
                1U, static_cast<uint16_t>(blockCount * weightBlockElems_ * sizeof(InternalT) / 32U),
                0U, 0U};
            DataCopy(weightK_[static_cast<uint64_t>(firstBlock) * weightBlockElems_], src, out);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        for (uint32_t group = 0U; group < blockCount; ++group) {
            TransformWeightBlock(firstBlock + group);
        }
    }
    __aicore__ inline void TransformWeightHalf(uint32_t block, uint32_t halfIndex) {
        constexpr uint32_t kHalfWeightN = 64U;
        const uint32_t coBlock = block / cinBlocks_;
        const uint32_t ciBlock = block - coBlock * cinBlocks_;
        LocalTensor<InternalT> src = vecSrc_.Get<InternalT>();
        LocalTensor<InternalT> reordered = vecSrc_.Get<InternalT>();
        LocalTensor<InternalT> dst = vecDst_.Get<InternalT>();
        const uint32_t kBlock = kC0 * kernelArea_;
        DataCopyParams in;
        in.blockCount = kHalfWeightN;
        in.blockLen = static_cast<uint16_t>(kBlock * sizeof(DataT) / 32U);
        in.srcStride =
            static_cast<uint16_t>((t_->CIn - kC0) * kernelArea_ * sizeof(DataT) / 32U);
        in.dstStride = 0U;
        const uint64_t source =
            static_cast<uint64_t>(coBlock) * kCubeN * t_->CIn * kernelArea_ +
            static_cast<uint64_t>(halfIndex) * kHalfWeightN * t_->CIn * kernelArea_ +
            static_cast<uint64_t>(ciBlock) * kC0 * kernelArea_;
        DataCopy(src, weight_[source], in);
        SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        TransDataTo5HDParams trans;
        trans.repeatTimes = static_cast<uint16_t>(kernelArea_);
        trans.srcRepStride = 1U;
        trans.dstRepStride = kHalfWeightN;
        for (uint32_t coGroup = 0U; coGroup < kHalfWeightN / kC0; ++coGroup) {
            uint64_t srcAddr[kC0];
            uint64_t dstAddr[kC0];
            for (uint32_t i = 0U; i < kC0; ++i) {
                srcAddr[i] = reinterpret_cast<uint64_t>(
                    src[(coGroup * kC0 + i) * kBlock].GetPhyAddr());
                dstAddr[i] = reinterpret_cast<uint64_t>(
                    dst[i * kHalfWeightN + coGroup * kC0].GetPhyAddr());
            }
            TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
        }
        PipeBarrier<PIPE_ALL>();
        const DataCopyParams reorder{
            static_cast<uint16_t>(kC0),
            static_cast<uint16_t>(kHalfWeightN * sizeof(InternalT) / 32U),
            static_cast<uint16_t>((kernelArea_ - 1U) * kHalfWeightN * sizeof(InternalT) / 32U),
            0U};
        for (uint32_t p = 0U; p < kernelArea_; ++p) {
            DataCopy(reordered[p * kC0 * kHalfWeightN], dst[p * kHalfWeightN], reorder);
        }
        SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
        const DataCopyParams out{
            static_cast<uint16_t>(kBlock),
            static_cast<uint16_t>(kHalfWeightN * sizeof(InternalT) / 32U), 0U,
            static_cast<uint16_t>((kCubeN - kHalfWeightN) * sizeof(InternalT) / 32U)};
        DataCopy(weightK_[static_cast<uint64_t>(block) * weightBlockElems_ +
                          halfIndex * kHalfWeightN],
                 reordered, out);
        if constexpr (IsSameType<DataT, half>::value && kCubeN == 128U &&
                      InputChunkSpatial > 256U) {
            if (singleTransformWave_) {
                PipeBarrier<PIPE_MTE3>();
            } else {
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void TransformBiasGroup(uint32_t group) {
        if constexpr (kFuseBf16Bias) {
            const uint32_t firstBlock = group * kBiasBlocksPerTask;
            const uint32_t blockCount = firstBlock + kBiasBlocksPerTask < coutBlocks_
                                            ? kBiasBlocksPerTask
                                            : coutBlocks_ - firstBlock;
            const uint32_t count = blockCount * kCubeN;
            LocalTensor<DataT> src = vecSrc_.Get<DataT>();
            LocalTensor<half> converted = vecSrc_.Get<half>();
            LocalTensor<float> floatStage = vecDst_.Get<float>();
            const DataCopyParams in{1U, static_cast<uint16_t>(count * sizeof(DataT) / 32U), 0U, 0U};
            DataCopy(src, bias_[firstBlock * kCubeN], in);
            SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
            WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
            Cast(floatStage, src, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Cast(converted, floatStage, RoundMode::CAST_NONE, count);
            SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            const DataCopyParams out{1U, static_cast<uint16_t>(count * sizeof(half) / 32U), 0U, 0U};
            DataCopy(biasHalf_[firstBlock * kCubeN], converted, out);
        }
    }
    __aicore__ inline void RefineInline(LocalTensor<float> planar, const bool *laneNeed,
                                        uint32_t firstCo, uint32_t batch, uint32_t row,
                                        uint32_t col, uint32_t validM, uint32_t alignedM, float thr,
                                        uint32_t kernelArea) {
        const uint32_t stageW = validM + t_->KW - 1U;
        const uint32_t stageStride = (stageW + 7U) & ~7U;
        LocalTensor<float> stage = vecSrc_.Get<float>();
        LocalTensor<float> wcache = vecSrc_.Get<float>()[t_->CIn * stageStride];
        const int32_t stageBase =
            static_cast<int32_t>(col) - static_cast<int32_t>(t_->padLeft);
        for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
            if (!laneNeed[lane]) {
                continue;
            }
            const uint32_t co = firstCo + lane;
            DataCopyExtParams wcp{1U,
                                  static_cast<uint32_t>(t_->CIn * kernelArea * sizeof(float)), 0U,
                                  0U, 0U};
            DataCopyPadExtParams<float> wpp{false, 0U, 0U, 0.0f};
            DataCopyPad(wcache, weight_[static_cast<uint64_t>(co) * t_->CIn * kernelArea], wcp,
                        wpp);
            SetFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
            WaitFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
            const float biasValue = t_->hasBias != 0U ? ToFloat(bias_.GetValue(co)) : 0.0f;
            uint32_t candJ[64];
            float candA[64];
            uint32_t nc = 0U;
            for (uint32_t j = 0U; j < validM; ++j) {
                const float v = planar.GetValue((co - firstCo) * alignedM + j);
                if ((v < 0.0f ? -v : v) < thr) {
                    candJ[nc] = j;
                    candA[nc] = biasValue;
                    ++nc;
                }
            }
            if (nc == 0U) {
                continue;
            }
            for (uint32_t kh = 0U; kh < t_->KH; ++kh) {
                const int32_t hi = static_cast<int32_t>(row) + static_cast<int32_t>(kh) -
                                   static_cast<int32_t>(t_->padTop);
                if (hi < 0 || hi >= static_cast<int32_t>(t_->HIn)) {
                    continue;
                }
                const int32_t lo = stageBase < 0 ? -stageBase : 0;
                const int32_t right =
                    stageBase + static_cast<int32_t>(stageW) < static_cast<int32_t>(t_->WIn)
                        ? static_cast<int32_t>(stageW)
                        : static_cast<int32_t>(t_->WIn) - stageBase;
                if (lo >= right) {
                    continue;
                }
                const uint32_t copyLen = static_cast<uint32_t>(right - lo);
                const uint64_t rowBase =
                    static_cast<uint64_t>(batch) * t_->CIn * t_->HIn * t_->WIn +
                    static_cast<uint64_t>(hi) * t_->WIn + (stageBase + lo);
                DataCopyExtParams cp{
                    static_cast<uint16_t>(t_->CIn),
                    static_cast<uint32_t>(copyLen * sizeof(float)),
                    static_cast<uint32_t>((t_->HIn * t_->WIn - copyLen) * sizeof(float)), 0U,
                    0U};
                DataCopyPadExtParams<float> cpp{true, static_cast<uint8_t>(lo),
                                                static_cast<uint8_t>(stageW - right), 0.0f};
                SetFlag<HardEvent::S_MTE2>(refineSToMte2Event_);
                WaitFlag<HardEvent::S_MTE2>(refineSToMte2Event_);
                DataCopyPad(stage, input_[rowBase], cp, cpp);
                SetFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
                WaitFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
                for (uint32_t c = 0U; c < nc; ++c) {
                    const uint32_t j = candJ[c];
                    float a = candA[c];
                    const uint32_t kb = kh * t_->KW;
                    for (uint32_t kw = 0U; kw < t_->KW; ++kw) {
                        const uint32_t so = j + kw;
                        const uint32_t wo = kb + kw;
                        for (uint32_t ci = 0U; ci < t_->CIn; ci += 16U) {
                            float xs[16];
                            float ws[16];
#pragma unroll
                            for (uint32_t u = 0U; u < 16U; ++u) {
                                xs[u] = stage.GetValue((ci + u) * stageStride + so);
                                ws[u] = wcache.GetValue((ci + u) * kernelArea + wo);
                            }
#pragma unroll
                            for (uint32_t u = 0U; u < 16U; ++u) {
                                a += xs[u] * ws[u];
                            }
                        }
                    }
                    candA[c] = a;
                }
            }
            for (uint32_t c = 0U; c < nc; ++c) {
                planar.SetValue((co - firstCo) * alignedM + candJ[c], candA[c]);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void RefineDeferredDescriptor(uint32_t spatialJob, uint32_t co,
                                                    uint32_t maskLo, uint32_t maskHi) {
        const uint32_t tasksPerBatch = taskRows_ * taskCols_;
        const uint32_t batch = spatialJob / tasksPerBatch;
        const uint32_t batchTask = spatialJob - batch * tasksPerBatch;
        const uint32_t rowTask = batchTask / taskCols_;
        const uint32_t colTask = batchTask - rowTask * taskCols_;
        const uint32_t row = rowTask * t_->load3dRows;
        const uint32_t col = colTask * tileCols_;
        const uint32_t validRows =
            row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
        const uint32_t validCols = col + tileCols_ < t_->WOut ? tileCols_ : t_->WOut - col;
        const uint32_t validM = validRows * validCols;
        const uint32_t kernelArea = t_->KH * t_->KW;
        const uint32_t stageW = validM + t_->KW - 1U;
        const uint32_t stageStride = (stageW + 7U) & ~7U;
        const int32_t stageBase =
            static_cast<int32_t>(col) - static_cast<int32_t>(t_->padLeft);
        const uint32_t stageElems = t_->CIn * stageStride;
        LocalTensor<float> stage0 = vecSrc_.Get<float>();
        LocalTensor<float> stage1 = vecSrc_.Get<float>()[stageElems];
        LocalTensor<float> wcache = vecSrc_.Get<float>()[2U * stageElems];
        LocalTensor<uint32_t> local = refineList_.Get<uint32_t>();
        uint32_t candJ[64];
        float candA[64];
        uint32_t nc = 0U;
        uint32_t remaining = maskLo;
        while (remaining != 0U) {
            const uint32_t j = static_cast<uint32_t>(__builtin_ctz(remaining));
            candJ[nc] = j;
            candA[nc] = t_->hasBias != 0U ? ToFloat(bias_.GetValue(co)) : 0.0f;
            ++nc;
            remaining &= remaining - 1U;
        }
        remaining = maskHi;
        while (remaining != 0U) {
            const uint32_t j = 32U + static_cast<uint32_t>(__builtin_ctz(remaining));
            candJ[nc] = j;
            candA[nc] = t_->hasBias != 0U ? ToFloat(bias_.GetValue(co)) : 0.0f;
            ++nc;
            remaining &= remaining - 1U;
        }
        if (nc == 0U) {
            return;
        }
        DataCopyExtParams wcp{1U,
                              static_cast<uint32_t>(t_->CIn * kernelArea * sizeof(float)), 0U, 0U,
                              0U};
        DataCopyPadExtParams<float> wpp{false, 0U, 0U, 0.0f};
        DataCopyPad(wcache, weight_[static_cast<uint64_t>(co) * t_->CIn * kernelArea], wcp, wpp);
        SetFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
        WaitFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
        const uint32_t khBegin = row < t_->padTop ? t_->padTop - row : 0U;
        const uint32_t inputKhEnd =
            row < t_->HIn + t_->padTop ? t_->HIn + t_->padTop - row : 0U;
        const uint32_t khEnd = inputKhEnd < t_->KH ? inputKhEnd : t_->KH;
        const uint32_t validKhCount = khEnd > khBegin ? khEnd - khBegin : 0U;
        const int32_t lo = stageBase < 0 ? -stageBase : 0;
        const int32_t right =
            stageBase + static_cast<int32_t>(stageW) < static_cast<int32_t>(t_->WIn)
                ? static_cast<int32_t>(stageW)
                : static_cast<int32_t>(t_->WIn) - stageBase;
        if (lo < right && validKhCount != 0U) {
            const uint32_t copyLen = static_cast<uint32_t>(right - lo);
            const DataCopyExtParams cp{
                static_cast<uint16_t>(t_->CIn), static_cast<uint32_t>(copyLen * sizeof(float)),
                static_cast<uint32_t>((t_->HIn * t_->WIn - copyLen) * sizeof(float)), 0U, 0U};
            const DataCopyPadExtParams<float> cpp{true, static_cast<uint8_t>(lo),
                                                  static_cast<uint8_t>(stageW - right), 0.0f};
            const uint64_t batchBase =
                static_cast<uint64_t>(batch) * t_->CIn * t_->HIn * t_->WIn;
            WaitFlag<HardEvent::S_MTE2>(deferredSToMte2Event_[0]);
            uint64_t rowBase =
                batchBase + static_cast<uint64_t>(row + khBegin - t_->padTop) * t_->WIn +
                (stageBase + lo);
            DataCopyPad(stage0, input_[rowBase], cp, cpp);
            SetFlag<HardEvent::MTE2_S>(deferredMte2ToSEvent_[0]);
            for (uint32_t k = 0U; k < validKhCount; ++k) {
                const uint32_t slot = k & 1U;
                if (k + 1U < validKhCount) {
                    const uint32_t nextSlot = slot ^ 1U;
                    WaitFlag<HardEvent::S_MTE2>(deferredSToMte2Event_[nextSlot]);
                    rowBase = batchBase +
                              static_cast<uint64_t>(row + khBegin + k + 1U - t_->padTop) *
                                  t_->WIn +
                              (stageBase + lo);
                    DataCopyPad(nextSlot == 0U ? stage0 : stage1, input_[rowBase], cp, cpp);
                    SetFlag<HardEvent::MTE2_S>(deferredMte2ToSEvent_[nextSlot]);
                }
                WaitFlag<HardEvent::MTE2_S>(deferredMte2ToSEvent_[slot]);
                LocalTensor<float> stage = slot == 0U ? stage0 : stage1;
                for (uint32_t c = 0U; c < nc; ++c) {
                    const uint32_t j = candJ[c];
                    float a = candA[c];
                    const uint32_t kb = (khBegin + k) * t_->KW;
                    for (uint32_t kw = 0U; kw < t_->KW; ++kw) {
                        const uint32_t so = j + kw;
                        const uint32_t wo = kb + kw;
#pragma unroll 2
                        for (uint32_t ci = 0U; ci < t_->CIn; ci += 16U) {
                            float xs[16];
                            float ws[16];
#pragma unroll
                            for (uint32_t u = 0U; u < 16U; ++u) {
                                xs[u] = stage.GetValue((ci + u) * stageStride + so);
                                ws[u] = wcache.GetValue((ci + u) * kernelArea + wo);
                            }
#pragma unroll
                            for (uint32_t u = 0U; u < 16U; ++u) {
                                a += xs[u] * ws[u];
                            }
                        }
                    }
                    candA[c] = a;
                }
                SetFlag<HardEvent::S_MTE2>(deferredSToMte2Event_[slot]);
            }
        }
        LocalTensor<float> out = local.ReinterpretCast<float>();
        for (uint32_t c = 0U; c < nc; ++c) {
            out.SetValue(c * 8U, candA[c]);
        }
        SetFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
        WaitFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
        const DataCopyExtParams outCp{1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        for (uint32_t c = 0U; c < nc; ++c) {
            const uint64_t outOffset =
                (static_cast<uint64_t>(batch) * t_->COut + co) * spatialOut_ +
                static_cast<uint64_t>(row) * t_->WOut + col + candJ[c];
            DataCopyPad(output_[outOffset], out[c * 8U], outCp);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ProcessDeferredRefine(uint32_t logical) {
        LocalTensor<uint32_t> local = refineList_.Get<uint32_t>();
        if (deferredGroupCount_ != 0U) {
            SetFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
            WaitFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
            const DataCopyExtParams descOut{
                1U, deferredGroupCount_ * kDescriptorWords * static_cast<uint32_t>(sizeof(uint32_t)),
                0U, 0U, 0U};
            DataCopyPad(refineDesc_[logical * kMaxDeferredGroups * kDescriptorWords], local,
                        descOut);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t i = 0U; i < kCountSlotWords; ++i) {
            local.SetValue(i, 0U);
        }
        local.SetValue(0U, deferredGroupCount_);
        SetFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
        WaitFlag<HardEvent::S_MTE3>(storeSToMte3Event_);
        const DataCopyParams countOut{1U, 1U, 0U, 0U};
        DataCopy(refineCounts_[logical * kCountSlotWords], local, countOut);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        const DataCopyParams countIn{1U, static_cast<uint16_t>(t_->aivWorkers), 0U, 0U};
        DataCopy(local, refineCounts_, countIn);
        SetFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
        WaitFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
        uint32_t sourceCounts[kMaxAivWorkers];
        for (uint32_t source = 0U; source < t_->aivWorkers; ++source) {
            sourceCounts[source] = local.GetValue(source * kCountSlotWords);
        }
        LocalTensor<uint32_t> descriptorLocal = offsets_.Get<uint32_t>();
        uint32_t prefix = 0U;
        SetFlag<HardEvent::S_MTE2>(deferredSToMte2Event_[0]);
        SetFlag<HardEvent::S_MTE2>(deferredSToMte2Event_[1]);
        for (uint32_t source = 0U; source < t_->aivWorkers; ++source) {
            const uint32_t count = sourceCounts[source];
            const uint32_t rem = prefix % t_->aivWorkers;
            const uint32_t first =
                logical >= rem ? logical - rem : logical + t_->aivWorkers - rem;
            if (first < count) {
                const uint32_t assigned = (count - 1U - first) / t_->aivWorkers + 1U;
                const uint32_t descriptorBase =
                    (source * kMaxDeferredGroups + first) * kDescriptorWords;
                const DataCopyExtParams descriptorIn{
                    static_cast<uint16_t>(assigned),
                    kDescriptorWords * static_cast<uint32_t>(sizeof(uint32_t)),
                    (t_->aivWorkers - 1U) * kDescriptorWords *
                        static_cast<uint32_t>(sizeof(uint32_t)),
                    0U, 0U};
                const DataCopyPadExtParams<uint32_t> descriptorPad{
                    true, 0U, static_cast<uint8_t>(kCountSlotWords - kDescriptorWords), 0U};
                SetFlag<HardEvent::S_MTE2>(refineSToMte2Event_);
                WaitFlag<HardEvent::S_MTE2>(refineSToMte2Event_);
                DataCopyPad(descriptorLocal, refineDesc_[descriptorBase], descriptorIn,
                            descriptorPad);
                SetFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
                WaitFlag<HardEvent::MTE2_S>(refineMte2ToSEvent_);
                for (uint32_t k = 0U; k < assigned; ++k) {
                    const uint32_t base = k * kCountSlotWords;
                    const uint32_t spatialJob = descriptorLocal.GetValue(base);
                    const uint32_t co = descriptorLocal.GetValue(base + 1U);
                    const uint32_t maskLo = descriptorLocal.GetValue(base + 2U);
                    const uint32_t maskHi = descriptorLocal.GetValue(base + 3U);
                    RefineDeferredDescriptor(spatialJob, co, maskLo, maskHi);
                }
            }
            prefix += count;
        }
        WaitFlag<HardEvent::S_MTE2>(deferredSToMte2Event_[0]);
        WaitFlag<HardEvent::S_MTE2>(deferredSToMte2Event_[1]);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline uint32_t ReadCandidateBits(LocalTensor<uint32_t> words,
                                                uint32_t firstBit, uint32_t count) {
        if (count == 0U) {
            return 0U;
        }
        const uint32_t wordIndex = firstBit >> 5U;
        const uint32_t shift = firstBit & 31U;
        uint32_t bits = words.GetValue(wordIndex) >> shift;
        if (shift + count > 32U) {
            bits |= words.GetValue(wordIndex + 1U) << (32U - shift);
        }
        if (count < 32U) {
            bits &= (static_cast<uint32_t>(1U) << count) - 1U;
        }
        return bits;
    }
    __aicore__ inline void PublishDeferredCandidateMask(LocalTensor<uint8_t> mask,
                                                       uint32_t spatialJob, uint32_t firstCo,
                                                       uint32_t validM, uint32_t alignedM) {
        LocalTensor<uint32_t> words = mask.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> list = refineList_.Get<uint32_t>();
        const uint32_t lowCount = validM < 32U ? validM : 32U;
        const uint32_t highCount = validM > 32U ? validM - 32U : 0U;
        for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
            const uint32_t firstBit = lane * alignedM;
            const uint32_t maskLo = ReadCandidateBits(words, firstBit, lowCount);
            const uint32_t maskHi = ReadCandidateBits(words, firstBit + 32U, highCount);
            if ((maskLo | maskHi) != 0U) {
                const uint32_t base = deferredGroupCount_ * kDescriptorWords;
                list.SetValue(base, spatialJob);
                list.SetValue(base + 1U, firstCo + lane);
                list.SetValue(base + 2U, maskLo);
                list.SetValue(base + 3U, maskHi);
                ++deferredGroupCount_;
            }
        }
    }
    __aicore__ inline void StoreJob(uint32_t job, uint32_t sub, uint32_t taskSlot) {
        const uint32_t coBlock = job % coutBlocks_;
        const uint32_t spatialJob = job / coutBlocks_;
        const uint32_t tasksPerBatch = taskRows_ * taskCols_;
        const uint32_t batch = spatialJob / tasksPerBatch;
        const uint32_t batchTask = spatialJob - batch * tasksPerBatch;
        const uint32_t rowTask = batchTask / taskCols_;
        const uint32_t colTask = batchTask - rowTask * taskCols_;
        const uint32_t row = rowTask * t_->load3dRows;
        const uint32_t col = colTask * tileCols_;
        const uint32_t validRows =
            row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
        const uint32_t validCols = col + tileCols_ < t_->WOut ? tileCols_ : t_->WOut - col;
        const uint32_t validM = validRows * validCols;
        const uint32_t alignedM = (validM + 15U) & ~15U;
        LocalTensor<InternalT> interleaved = vecSrc_.Get<InternalT>();
        LocalTensor<InternalT> planar = vecDst_.Get<InternalT>();
        const uint64_t cubeBase =
            (static_cast<uint64_t>(Parent()) * 2U + (taskSlot & 1U)) * kMaxM * kCubeN;
        if constexpr (IsSameType<DataT, half>::value && kCubeN == 64U && MaxKernelArea == 25U) {
            const DataCopyParams in{
                1U, static_cast<uint16_t>(validM * kCubeN * sizeof(InternalT) / 32U), 0U, 0U};
            DataCopy(interleaved, cube_[cubeBase], in);
        } else if constexpr (IsSameType<DataT, half>::value && kCubeN == 128U) {
            const DataCopyParams in{
                1U, static_cast<uint16_t>(validM * kHalfN * sizeof(InternalT) / 32U), 0U, 0U};
            DataCopy(interleaved, cube_[cubeBase + sub * kMaxM * kHalfN], in);
        } else {
            const DataCopyExtParams in{static_cast<uint16_t>(validM), kHalfN * sizeof(InternalT),
                                       (kCubeN - kHalfN) * sizeof(InternalT), 0U, 0U};
            const DataCopyPadExtParams<InternalT> noPad{false, 0U, 0U,
                                                        static_cast<InternalT>(0.0f)};
            DataCopyPad(interleaved, cube_[cubeBase + sub * kHalfN], in, noPad);
        }
        SetFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(storeMte2ToVEvent_);
        if constexpr (IsSameType<DataT, float>::value) {
            LocalTensor<int32_t> off = offsets_.Get<int32_t>();
            ArithProgression(off, static_cast<int32_t>(0),
                             static_cast<int32_t>(kHalfN * sizeof(InternalT)), validM);
            PipeBarrier<PIPE_V>();
            for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                Gather(planar[lane * alignedM], interleaved, off.ReinterpretCast<uint32_t>(),
                       lane * sizeof(InternalT), validM);
            }
            PipeBarrier<PIPE_ALL>();
            if (t_->hasBias != 0U) {
                for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                    const uint32_t co = coBlock * kCubeN + sub * kHalfN + lane;
                    Adds(planar[lane * alignedM], planar[lane * alignedM], bias_.GetValue(co),
                         validM);
                }
                PipeBarrier<PIPE_ALL>();
            }
            const uint32_t firstCo = coBlock * kCubeN + sub * kHalfN;
            const uint64_t outputBase =
                (static_cast<uint64_t>(batch) * t_->COut + firstCo) * spatialOut_ +
                static_cast<uint64_t>(row) * t_->WOut + col;
            if constexpr (MaxKernelArea == 25U) {
                const uint32_t kernelArea = t_->KH * t_->KW;
                const uint32_t total = kHalfN * alignedM;
                LocalTensor<float> absBuf = vecSrc_.Get<float>();
                LocalTensor<float> redTmp = vecSrc_.Get<float>()[total];
                LocalTensor<float> redDst = vecSrc_.Get<float>()[total + 264U];
                LocalTensor<uint8_t> candMask = vecSrc_.Get<uint8_t>()[
                    static_cast<uint32_t>((total + 272U) * sizeof(float))];
                Abs(absBuf, planar, static_cast<int32_t>(total));
                PipeBarrier<PIPE_V>();
                ReduceMax(redDst, absBuf, redTmp, static_cast<int32_t>(total), false);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(storeVToSEvent_);
                WaitFlag<HardEvent::V_S>(storeVToSEvent_);
                const float tileMax = redDst.GetValue(0);
                const float relativeRisk = tileMax * 0.00005f;
                const float thr = relativeRisk > 0.01f ? relativeRisk : 0.01f;
                const bool refineBand = t_->strideH == 1U && t_->strideW == 1U &&
                                        t_->dilationH == 1U && t_->dilationW == 1U;
                if (thr > 0.0f && refineBand && validM <= kMaxM) {
                    Compares<float, uint8_t>(candMask, absBuf, thr, CMPMODE::LT,
                                             static_cast<int32_t>(total));
                    PipeBarrier<PIPE_ALL>();
                    bool inlineRefine = true;
                    if constexpr (kDeferredFp32Refine) {
                        if (deferRefine_) {
                            PublishDeferredCandidateMask(candMask, spatialJob, firstCo, validM,
                                                          alignedM);
                            inlineRefine = false;
                        }
                    }
                    if (inlineRefine) {
                        bool laneNeed[64];
                        for (uint32_t l = 0U; l < kHalfN; ++l) {
                            laneNeed[l] = false;
                        }
                        LocalTensor<uint64_t> maskWords = candMask.ReinterpretCast<uint64_t>();
                        const uint32_t wordCount = (total + 63U) >> 6U;
                        for (uint32_t wi = 0U; wi < wordCount; ++wi) {
                            uint64_t word = maskWords.GetValue(wi);
                            while (word != 0U) {
                                uint32_t bit = 0U;
                                while ((word & (static_cast<uint64_t>(1U) << bit)) == 0U) {
                                    ++bit;
                                }
                                word &= (word - 1U);
                                const uint32_t lane = ((wi << 6U) + bit) / alignedM;
                                if (lane < kHalfN) {
                                    laneNeed[lane] = true;
                                }
                            }
                        }
                        RefineInline(planar, laneNeed, firstCo, batch, row, col, validM, alignedM,
                                     thr, kernelArea);
                    }
                }
            }
            const DataCopyExtParams out{
                static_cast<uint16_t>(kHalfN), static_cast<uint32_t>(validM * sizeof(DataT)),
                static_cast<uint32_t>((alignedM - validM) * sizeof(DataT)),
                static_cast<uint32_t>((spatialOut_ - validM) * sizeof(DataT)), 0U};
            DataCopyPad(output_[outputBase], planar, out);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        TransDataTo5HDParams trans;
        trans.repeatTimes = static_cast<uint16_t>(alignedM / 16U);
        trans.dstRepStride = 1U;
        if constexpr (IsSameType<DataT, half>::value && kCubeN == 64U && MaxKernelArea == 25U) {
            trans.srcRepStride = static_cast<uint16_t>(16U * kCubeN * sizeof(InternalT) / 32U);
#pragma unroll 2
            for (uint32_t group = 0U; group < kHalfN / kC0; ++group) {
                uint64_t srcAddr[kC0];
                uint64_t dstAddr[kC0];
#pragma unroll 16
                for (uint32_t i = 0U; i < kC0; ++i) {
                    srcAddr[i] = reinterpret_cast<uint64_t>(
                        interleaved[i * kCubeN + sub * kHalfN + group * kC0].GetPhyAddr());
                    dstAddr[i] = reinterpret_cast<uint64_t>(
                        planar[(group * kC0 + i) * alignedM].GetPhyAddr());
                }
                TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
            }
        } else {
            trans.srcRepStride = static_cast<uint16_t>(16U * kHalfN * sizeof(InternalT) / 32U);
            for (uint32_t group = 0U; group < kHalfN / kC0; ++group) {
                uint64_t srcAddr[kC0];
                uint64_t dstAddr[kC0];
                for (uint32_t i = 0U; i < kC0; ++i) {
                    srcAddr[i] = reinterpret_cast<uint64_t>(
                        interleaved[i * kHalfN + group * kC0].GetPhyAddr());
                    dstAddr[i] = reinterpret_cast<uint64_t>(
                        planar[(group * kC0 + i) * alignedM].GetPhyAddr());
                }
                TransDataTo5HD<InternalT>(dstAddr, srcAddr, trans);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if constexpr (IsSameType<DataT, bfloat16_t>::value) {
            LocalTensor<float> outputFloat = vecSrc_.Get<float>();
            LocalTensor<DataT> convertedOutput = vecDst_.Get<DataT>();
            if constexpr (kFuseBf16Bias) {
                LocalTensor<DataT> planarBf16 = planar.template ReinterpretCast<DataT>();
                Cast(outputFloat, planarBf16, RoundMode::CAST_NONE, kHalfN * alignedM);
                PipeBarrier<PIPE_V>();
                Cast(convertedOutput, outputFloat, RoundMode::CAST_ROUND, kHalfN * alignedM);
                SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
                WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            } else if constexpr (MaxKernelArea <= 9U) {
                LocalTensor<DataT> planarBf16 = planar.template ReinterpretCast<DataT>();
                Cast(outputFloat, planarBf16, RoundMode::CAST_NONE, kHalfN * alignedM);
                PipeBarrier<PIPE_ALL>();
                if (t_->hasBias != 0U) {
                    for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                        const uint32_t co = coBlock * kCubeN + sub * kHalfN + lane;
                        Adds(outputFloat[lane * alignedM], outputFloat[lane * alignedM],
                             ToFloat(bias_.GetValue(co)), validM);
                    }
                }
            } else {
                if (t_->hasBias != 0U) {
                    for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                        const uint32_t co = coBlock * kCubeN + sub * kHalfN + lane;
                        Adds(planar[lane * alignedM], planar[lane * alignedM],
                             static_cast<InternalT>(ToFloat(bias_.GetValue(co))), validM);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                Cast(outputFloat, planar, RoundMode::CAST_NONE, kHalfN * alignedM);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(convertedOutput, outputFloat, RoundMode::CAST_ROUND, kHalfN * alignedM);
            SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
        } else {
            if (t_->hasBias != 0U && !(IsSameType<DataT, half>::value && CubeN != 64U)) {
#pragma unroll 4
                for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                    const uint32_t co = coBlock * kCubeN + sub * kHalfN + lane;
                    Adds(planar[lane * alignedM], planar[lane * alignedM], bias_.GetValue(co),
                         validM);
                }
                PipeBarrier<PIPE_ALL>();
            }
            SetFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(storeVToMte3Event_);
        }
        const uint32_t firstCo = coBlock * kCubeN + sub * kHalfN;
        const uint64_t outputBase =
            (static_cast<uint64_t>(batch) * t_->COut + firstCo) * spatialOut_ +
            static_cast<uint64_t>(row) * t_->WOut;
        const uint64_t outputColBase = outputBase + col;
        if constexpr (IsSameType<DataT, bfloat16_t>::value) {
            LocalTensor<DataT> convertedOutput = vecDst_.Get<DataT>();
            if (validM == alignedM) {
                const DataCopyExtParams out{
                    static_cast<uint16_t>(kHalfN), static_cast<uint32_t>(validM * sizeof(DataT)),
                    0U, static_cast<uint32_t>((spatialOut_ - validM) * sizeof(DataT)), 0U};
                DataCopyPad(output_[outputColBase], convertedOutput, out);
            } else {
                const DataCopyExtParams out{1U, static_cast<uint32_t>(validM * sizeof(DataT)), 0U,
                                            0U, 0U};
                for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                    DataCopyPad(output_[outputColBase + static_cast<uint64_t>(lane) * spatialOut_],
                                convertedOutput[lane * alignedM], out);
                }
            }
        } else {
            if (validM == alignedM) {
                const DataCopyExtParams out{
                    static_cast<uint16_t>(kHalfN), static_cast<uint32_t>(validM * sizeof(DataT)),
                    0U, static_cast<uint32_t>((spatialOut_ - validM) * sizeof(DataT)), 0U};
                DataCopyPad(output_[outputColBase], planar, out);
            } else {
                const DataCopyExtParams out{1U, static_cast<uint32_t>(validM * sizeof(DataT)), 0U,
                                            0U, 0U};
                for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                    DataCopyPad(output_[outputColBase + static_cast<uint64_t>(lane) * spatialOut_],
                                planar[lane * alignedM], out);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ProcessAiv() {
        const uint32_t logical = GetBlockIdx();
        if constexpr (kDeferredFp32Refine) {
            const uint32_t parentsPerCo = t_->blockDim / coutBlocks_;
            const uint32_t maxJobsPerAiv =
                parentsPerCo == 0U ? spatialTasks_
                                   : (spatialTasks_ + parentsPerCo - 1U) / parentsPerCo;
            deferRefine_ = maxJobsPerAiv * kHalfN <= kMaxDeferredGroups;
            deferredGroupCount_ = 0U;
        }
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeToVectorFlag);
        const uint32_t inputBlocks = t_->N * cinBlocks_;
        const uint32_t firstInputTasks = inputBlocks * initialChunksPerBlock_;
        uint32_t weightGroupSize = IsSameType<DataT, half>::value && kCubeN == 64U
                                       ? kWeightVectorElems / weightBlockElems_
                                       : (IsSameType<DataT, half>::value && kCubeN == 128U &&
                                                  InputChunkSpatial <= 256U
                                              ? kWeightVectorElems / weightBlockElems_
                                       : (IsSameType<DataT, bfloat16_t>::value && kCubeN == 64U
                                              ? 2U * kWeightVectorElems / weightBlockElems_
                                              : 1U));
        const uint32_t maxWeightGroup =
            IsSameType<DataT, half>::value && kCubeN == 64U && MaxKernelArea == 9U
                ? 4U
                : (IsSameType<DataT, half>::value && kCubeN == 128U &&
                           InputChunkSpatial <= 256U
                       ? 2U
                       : 3U);
        if (weightGroupSize > maxWeightGroup) {
            weightGroupSize = maxWeightGroup;
        }
        const uint32_t firstWeightCinBlocks =
            kEpochWeightFp16 && cinBlocks_ > 16U ? 16U : cinBlocks_;
        const uint32_t weightGroupsPerCo =
            (firstWeightCinBlocks + weightGroupSize - 1U) / weightGroupSize;
        constexpr uint32_t kWeightSlices =
            IsSameType<DataT, half>::value && kCubeN == 128U && InputChunkSpatial > 256U ? 2U
                                                                                         : 1U;
        const uint32_t weightTasks = coutBlocks_ * weightGroupsPerCo * kWeightSlices;
        const uint32_t biasTasks =
            kFuseBf16Bias && t_->hasBias != 0U
                ? (coutBlocks_ + kBiasBlocksPerTask - 1U) / kBiasBlocksPerTask
                : 0U;
        const uint32_t firstWaveTasks = firstInputTasks + weightTasks + biasTasks;
        singleTransformWave_ = firstWaveTasks <= t_->aivWorkers &&
                               chunksPerInputBlock_ == initialChunksPerBlock_;
        for (uint32_t task = logical; task < firstWaveTasks;
             task += t_->aivWorkers) {
            uint32_t scheduledTask = task;
            if constexpr (kWeightSlices == 2U) {
                if (firstInputTasks == t_->aivWorkers) {
                    scheduledTask = task < weightTasks ? firstInputTasks + task
                                                       : task - weightTasks;
                }
            }
            if (scheduledTask < firstInputTasks) {
                uint32_t block;
                uint32_t chunk;
                if constexpr (SpatialMajorInputTasks) {
                    if (singleTransformWave_) {
                        block = scheduledTask % inputBlocks;
                        chunk = scheduledTask / inputBlocks;
                    } else {
                        block = scheduledTask / initialChunksPerBlock_;
                        chunk = scheduledTask - block * initialChunksPerBlock_;
                    }
                } else {
                    block = scheduledTask / initialChunksPerBlock_;
                    chunk = scheduledTask - block * initialChunksPerBlock_;
                }
                TransformInputChunk(block * chunksPerInputBlock_ + chunk);
            } else if (scheduledTask < firstInputTasks + weightTasks) {
                const uint32_t compact = scheduledTask - firstInputTasks;
                const uint32_t weightGroup = compact / kWeightSlices;
                const uint32_t slice = compact - weightGroup * kWeightSlices;
                const uint32_t co = weightGroup / weightGroupsPerCo;
                const uint32_t group = weightGroup - co * weightGroupsPerCo;
                const uint32_t firstCi = group * weightGroupSize;
                const uint32_t count = firstCi + weightGroupSize < cinBlocks_
                                           ? weightGroupSize
                                           : firstWeightCinBlocks - firstCi;
                if constexpr (kWeightSlices == 2U) {
                    TransformWeightHalf(co * cinBlocks_ + firstCi, slice);
                } else {
                    TransformWeightBlocks(co * cinBlocks_ + firstCi, count);
                }
            } else {
                TransformBiasGroup(scheduledTask - firstInputTasks - weightTasks);
            }
        }
        if constexpr (!(IsSameType<DataT, half>::value && kCubeN == 128U &&
                        InputChunkSpatial > 256U)) {
            PipeBarrier<PIPE_ALL>();
        }
        SyncAll<true>();
        if constexpr (IsSameType<DataT, float>::value) {
            SyncAll<true>();
        }
        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorToCubeFlag);
        const uint32_t remainingChunks = chunksPerInputBlock_ - initialChunksPerBlock_;
        const uint32_t remainingTasks = inputBlocks * remainingChunks;
        if (remainingChunks != 0U) {
            for (uint32_t task = logical; task < remainingTasks; task += t_->aivWorkers) {
                const uint32_t block = task / remainingChunks;
                const uint32_t chunk = task - block * remainingChunks + initialChunksPerBlock_;
                TransformInputChunk(block * chunksPerInputBlock_ + chunk);
            }
        }
        if constexpr (kEpochWeightFp16) {
            const uint32_t deferredCinBlocks = cinBlocks_ - firstWeightCinBlocks;
            const uint32_t deferredGroupsPerCo =
                (deferredCinBlocks + weightGroupSize - 1U) / weightGroupSize;
            const uint32_t deferredWeightTasks = coutBlocks_ * deferredGroupsPerCo;
            for (uint32_t task = logical; task < deferredWeightTasks; task += t_->aivWorkers) {
                const uint32_t co = task / deferredGroupsPerCo;
                const uint32_t group = task - co * deferredGroupsPerCo;
                const uint32_t firstCi = firstWeightCinBlocks + group * weightGroupSize;
                const uint32_t count =
                    firstCi + weightGroupSize < cinBlocks_ ? weightGroupSize : cinBlocks_ - firstCi;
                TransformWeightBlocks(co * cinBlocks_ + firstCi, count);
            }
        }
        const bool hasDeferredChunks = chunksPerInputBlock_ > initialChunksPerBlock_;
        const bool hasDeferredWeights = kEpochWeightFp16 && cinBlocks_ > firstWeightCinBlocks;
        if constexpr (!IsSameType<DataT, float>::value) {
            if (hasDeferredChunks || hasDeferredWeights) {
                PipeBarrier<PIPE_ALL>();
                SyncAll<true>();
                if constexpr (IsSameType<DataT, float>::value) {
                    SyncAll<true>();
                }
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeFullInputReady);
            }
        }
        const uint32_t parent = Parent();
        const uint32_t sub = GetSubBlockIdx();
        const uint32_t computeBlocks = ComputeBlocks();
        if (parent >= computeBlocks) {
            return;
        }
        const uint32_t coBlock = parent % coutBlocks_;
        const uint32_t firstRowJob = parent / coutBlocks_;
        const uint32_t rowJobStep = (computeBlocks - 1U - coBlock) / coutBlocks_ + 1U;
        uint32_t taskSlot = 0U;
        for (uint32_t rowJob = firstRowJob; rowJob < spatialTasks_;
             rowJob += rowJobStep, ++taskSlot) {
            const bool evenSlot = (taskSlot & 1U) == 0U;
            const uint64_t firstReady = evenSlot ? kCubeOutputToVectorFlag : kRuntimeCubeReady1;
            const uint64_t secondReady =
                evenSlot ? kRuntimeCubeReady0Sub1 : kRuntimeCubeReady1Sub1;
            if constexpr (SpatialMajorInputTasks && IsSameType<DataT, half>::value &&
                          kCubeN == 128U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(firstReady);
                if (sub != 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(secondReady);
                }
            } else if (evenSlot) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeOutputToVectorFlag);
            } else {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kRuntimeCubeReady1);
            }
            StoreJob(rowJob * coutBlocks_ + coBlock, sub, taskSlot);
            if constexpr (SpatialMajorInputTasks && IsSameType<DataT, half>::value &&
                          kCubeN == 128U) {
                if (sub == 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(secondReady);
                }
            }
            if ((taskSlot & 1U) == 0U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorGatherDoneFlag);
            } else {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeStoreDone1);
            }
        }
        if constexpr (kDeferredFp32Refine) {
            if (deferRefine_) {
                ProcessDeferredRefine(logical);
            }
        }
    }
    __aicore__ inline void PublishGroupedEpoch(uint32_t epoch) {
        if (epoch == 0U) {
            CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorToCubeFlag);
        } else if (epoch == 1U) {
            CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeFullInputReady);
        } else if (epoch == 2U) {
            CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeBfEpoch2Ready);
        } else {
            CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeBfEpoch3Ready);
        }
    }
    __aicore__ inline void ProcessAivGrouped() {
        const uint32_t logical = GetBlockIdx();
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeToVectorFlag);
        constexpr uint32_t kCinBlocksPerEpoch = 4U;
        const uint32_t epochCount = (cinBlocks_ + kCinBlocksPerEpoch - 1U) / kCinBlocksPerEpoch;
        for (uint32_t epoch = 0U; epoch < epochCount; ++epoch) {
            const uint32_t firstCi = epoch * kCinBlocksPerEpoch;
            const uint32_t ciCount = firstCi + kCinBlocksPerEpoch < cinBlocks_
                                         ? kCinBlocksPerEpoch
                                         : cinBlocks_ - firstCi;
            const uint32_t inputTasks = t_->N * ciCount * chunksPerInputBlock_;
            const uint32_t weightTasks = coutBlocks_ * ciCount;
            for (uint32_t task = logical; task < inputTasks + weightTasks; task += t_->aivWorkers) {
                if (task < inputTasks) {
                    const uint32_t compactBlock = task / chunksPerInputBlock_;
                    const uint32_t chunk = task - compactBlock * chunksPerInputBlock_;
                    const uint32_t batch = compactBlock / ciCount;
                    const uint32_t ci = compactBlock - batch * ciCount + firstCi;
                    TransformInputChunk((batch * cinBlocks_ + ci) * chunksPerInputBlock_ + chunk);
                } else {
                    const uint32_t compact = task - inputTasks;
                    const uint32_t co = compact / ciCount;
                    const uint32_t ci = compact - co * ciCount + firstCi;
                    TransformWeightBlock(co * cinBlocks_ + ci);
                }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            SyncAll<true>();
            PublishGroupedEpoch(epoch);
        }
        const uint32_t parent = Parent();
        const uint32_t sub = GetSubBlockIdx();
        const uint32_t coBlock = parent % coutBlocks_;
        const uint32_t firstRowJob = parent / coutBlocks_;
        const uint32_t rowJobStep = (t_->blockDim - 1U - coBlock) / coutBlocks_ + 1U;
        uint32_t taskSlot = 0U;
        for (uint32_t rowJob = firstRowJob; rowJob < spatialTasks_;
             rowJob += rowJobStep, ++taskSlot) {
            if ((taskSlot & 1U) == 0U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeOutputToVectorFlag);
            } else {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kRuntimeCubeReady1);
            }
            StoreJob(rowJob * coutBlocks_ + coBlock, sub, taskSlot);
            if ((taskSlot & 1U) == 0U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorGatherDoneFlag);
            } else {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeStoreDone1);
            }
        }
    }
    __aicore__ inline void ProcessAivGroupedBalanced() {
        const uint32_t logical = GetBlockIdx();
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeToVectorFlag);
        constexpr uint32_t kCinBlocksPerEpoch = 4U;
        const uint32_t epochCount = (cinBlocks_ + kCinBlocksPerEpoch - 1U) / kCinBlocksPerEpoch;
        for (uint32_t epoch = 0U; epoch < epochCount; ++epoch) {
            const uint32_t firstCi = epoch * kCinBlocksPerEpoch;
            const uint32_t ciCount = firstCi + kCinBlocksPerEpoch < cinBlocks_
                                         ? kCinBlocksPerEpoch
                                         : cinBlocks_ - firstCi;
            const uint32_t inputTasks = t_->N * ciCount * chunksPerInputBlock_;
            const uint32_t weightTasks = coutBlocks_ * ciCount;
            for (uint32_t task = logical; task < inputTasks + weightTasks; task += t_->aivWorkers) {
                if (task < inputTasks) {
                    const uint32_t compactBlock = task / chunksPerInputBlock_;
                    const uint32_t chunk = task - compactBlock * chunksPerInputBlock_;
                    const uint32_t batch = compactBlock / ciCount;
                    const uint32_t ci = compactBlock - batch * ciCount + firstCi;
                    TransformInputChunk((batch * cinBlocks_ + ci) * chunksPerInputBlock_ + chunk);
                } else {
                    const uint32_t compact = task - inputTasks;
                    const uint32_t co = compact / ciCount;
                    const uint32_t ci = compact - co * ciCount + firstCi;
                    TransformWeightBlock(co * cinBlocks_ + ci);
                }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            SyncAll<true>();
            PublishGroupedEpoch(epoch);
        }
        const uint32_t parent = Parent();
        const uint32_t sub = GetSubBlockIdx();
        const uint32_t firstFlat = static_cast<uint64_t>(parent) * totalJobs_ / t_->blockDim;
        const uint32_t endFlat = static_cast<uint64_t>(parent + 1U) * totalJobs_ / t_->blockDim;
        uint32_t taskSlot = 0U;
        for (uint32_t flat = firstFlat; flat < endFlat; ++flat, ++taskSlot) {
            if ((taskSlot & 1U) == 0U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeOutputToVectorFlag);
            } else {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kRuntimeCubeReady1);
            }
            const uint32_t coBlock = flat / spatialTasks_;
            const uint32_t spatialJob = flat - coBlock * spatialTasks_;
            StoreJob(spatialJob * coutBlocks_ + coBlock, sub, taskSlot);
            if ((taskSlot & 1U) == 0U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorGatherDoneFlag);
            } else {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeStoreDone1);
            }
        }
    }
    __aicore__ inline void ProcessAicGroupedBalanced() {
        const uint32_t parent = GetBlockIdx();
        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeToVectorFlag);
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorToCubeFlag);
        LocalTensor<InternalT> a1 = a1_.Get<InternalT>();
        LocalTensor<InternalT> b1 = b1_.Get<InternalT>();
        LocalTensor<InternalT> a2 = a2_.Get<InternalT>();
        LocalTensor<InternalT> b2 = b2_.Get<InternalT>();
        LocalTensor<float> c0 = c0_.Get<float>();
        uint8_t fmapPads[PAD_SIZE] = {static_cast<uint8_t>(t_->padLeft),
                                      static_cast<uint8_t>(t_->padLeft), 0U, 0U};
        uint8_t weightPads[PAD_SIZE] = {0U, 0U, 0U, 255U};
        SetLoadDataPaddingValue<InternalT>(static_cast<InternalT>(0.0f));
        const uint32_t firstFlat = static_cast<uint64_t>(parent) * totalJobs_ / t_->blockDim;
        const uint32_t endFlat = static_cast<uint64_t>(parent + 1U) * totalJobs_ / t_->blockDim;
        const uint32_t taskCount = endFlat - firstFlat;
        const uint32_t a1TaskStride = t_->load3dPatchRows * rowElems_;
        const uint32_t fullKBlock = kC0 * kernelArea_;
        Nd2NzParams nz;
        nz.ndNum = 1U;
        nz.nValue = kC0 * kernelArea_;
        nz.dValue = kCubeN;
        nz.srcNdMatrixStride = 0U;
        nz.srcDValue = kCubeN;
        nz.dstNzC0Stride = kC0 * kernelArea_;
        nz.dstNzNStride = 1U;
        nz.dstNzMatrixStride = 0U;
        SetFlag<HardEvent::M_MTE1>(mToMte1Event_[0]);
        SetFlag<HardEvent::M_MTE1>(mToMte1Event_[1]);
        const uint32_t firstCo = firstFlat / spatialTasks_;
        const uint32_t lastCo = (endFlat - 1U) / spatialTasks_;
        for (uint32_t ciBlock = 0U; ciBlock < cinBlocks_; ++ciBlock) {
            if (ciBlock == 4U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeFullInputReady);
            } else if (ciBlock == 8U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeBfEpoch2Ready);
            } else if (ciBlock == 12U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeBfEpoch3Ready);
            }
            for (uint32_t taskSlot = 0U; taskSlot < taskCount; ++taskSlot) {
                const uint32_t flat = firstFlat + taskSlot;
                const uint32_t co = flat / spatialTasks_;
                const uint32_t spatialJob = flat - co * spatialTasks_;
                const uint32_t batch = spatialJob / taskRows_;
                const uint32_t rowTask = spatialJob - batch * taskRows_;
                const uint32_t row = rowTask * t_->load3dRows;
                const uint32_t validRows =
                    row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
                const uint32_t patchRows =
                    (validRows - 1U) * t_->strideH + (t_->KH - 1U) * t_->dilationH + 1U;
                const uint64_t fmapBase =
                    ((static_cast<uint64_t>(batch) * cinBlocks_ + ciBlock) * paddedH_ +
                     static_cast<uint64_t>(row) * t_->strideH) *
                    rowElems_;
                const DataCopyParams fmapCopy{
                    1U, static_cast<uint16_t>(patchRows * rowElems_ * sizeof(InternalT) / 32U), 0U,
                    0U};
                DataCopy(a1[static_cast<uint64_t>(taskSlot) * a1TaskStride], fmap_[fmapBase],
                         fmapCopy);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t coBlock = firstCo; coBlock <= lastCo; ++coBlock) {
                const uint64_t weightBase =
                    (static_cast<uint64_t>(coBlock) * cinBlocks_ + ciBlock) * weightBlockElems_;
                DataCopy(b1, weightK_[weightBase], nz);
                PipeBarrier<PIPE_ALL>();
                const uint32_t coFlatBegin = coBlock * spatialTasks_;
                const uint32_t coFlatEnd = coFlatBegin + spatialTasks_;
                const uint32_t slotBegin =
                    (firstFlat > coFlatBegin ? firstFlat : coFlatBegin) - firstFlat;
                const uint32_t slotEnd = (endFlat < coFlatEnd ? endFlat : coFlatEnd) - firstFlat;
                for (uint32_t kStart = 0U; kStart < fullKBlock; kStart += kMaxKBlock) {
                    const uint32_t kPart =
                        kStart + kMaxKBlock < fullKBlock ? kMaxKBlock : fullKBlock - kStart;
                    LoadData3DParamsV2<InternalT> loadB(
                        weightPads, kernelArea_, kC0, kCubeN, kCubeN, kPart, 0U, kStart, 1U, 1U, 1U,
                        1U, 1U, 1U, true, false, static_cast<InternalT>(0.0f));
                    LoadData(b2, b1, loadB);
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t taskSlot = slotBegin; taskSlot < slotEnd; ++taskSlot) {
                        const uint32_t flat = firstFlat + taskSlot;
                        const uint32_t spatialJob = flat - coBlock * spatialTasks_;
                        const uint32_t rowTask = spatialJob % taskRows_;
                        const uint32_t row = rowTask * t_->load3dRows;
                        const uint32_t validRows =
                            row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
                        const uint32_t validM = validRows * t_->WOut;
                        const uint32_t alignedM = (validM + 15U) & ~15U;
                        const uint32_t patchRows =
                            (validRows - 1U) * t_->strideH + (t_->KH - 1U) * t_->dilationH + 1U;
                        SetFmatrix(patchRows, t_->WIn, fmapPads, FmatrixMode::FMATRIX_LEFT);
                        const uint32_t slot = taskSlot & 1U;
                        WaitFlag<HardEvent::M_MTE1>(mToMte1Event_[slot]);
                        LoadData3DParamsV2<InternalT> loadA(
                            fmapPads, patchRows, t_->WIn, kC0, kPart, alignedM, kStart, 0U,
                            t_->strideW, t_->strideH, t_->KW, t_->KH, t_->dilationW, t_->dilationH,
                            false, false, static_cast<InternalT>(0.0f));
                        LoadData(a2[static_cast<uint64_t>(slot) * kMaxM * kMaxKBlock],
                                 a1[static_cast<uint64_t>(taskSlot) * a1TaskStride], loadA);
                        SetFlag<HardEvent::MTE1_M>(mte1ToMEvent_[slot]);
                        WaitFlag<HardEvent::MTE1_M>(mte1ToMEvent_[slot]);
                        MmadParams mad;
                        mad.m = alignedM;
                        mad.n = kCubeN;
                        mad.k = kPart;
                        mad.cmatrixInitVal = ciBlock == 0U && kStart == 0U;
                        mad.cmatrixSource = false;
                        mad.isBias = false;
                        Mmad<float, InternalT, InternalT>(
                            c0[static_cast<uint64_t>(taskSlot) * kMaxM * kCubeN],
                            a2[static_cast<uint64_t>(slot) * kMaxM * kMaxKBlock], b2, mad);
                        SetFlag<HardEvent::M_MTE1>(mToMte1Event_[slot]);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        for (uint32_t taskSlot = 0U; taskSlot < taskCount; ++taskSlot) {
            if (taskSlot >= 2U) {
                if ((taskSlot & 1U) == 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
                } else {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
                }
            }
            const uint32_t flat = firstFlat + taskSlot;
            const uint32_t coBlock = flat / spatialTasks_;
            const uint32_t spatialJob = flat - coBlock * spatialTasks_;
            const uint32_t rowTask = spatialJob % taskRows_;
            const uint32_t row = rowTask * t_->load3dRows;
            const uint32_t validRows =
                row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
            const uint32_t validM = validRows * t_->WOut;
            const uint32_t alignedM = (validM + 15U) & ~15U;
            FixpipeParamsV220 fix;
            fix.nSize = kCubeN;
            fix.mSize = validM;
            fix.srcStride = alignedM;
            fix.dstStride = kCubeN;
            fix.ndNum = 1U;
            fix.srcNdStride = 0U;
            fix.dstNdStride = 0U;
            fix.quantPre = QuantMode_t::F322F16;
            fix.isChannelSplit = false;
            Fixpipe<InternalT, float, CFG_ROW_MAJOR>(
                cube_[(static_cast<uint64_t>(parent) * 2U + (taskSlot & 1U)) * kMaxM * kCubeN],
                c0[static_cast<uint64_t>(taskSlot) * kMaxM * kCubeN], fix);
            PipeBarrier<PIPE_FIX>();
            if ((taskSlot & 1U) == 0U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeOutputToVectorFlag);
            } else {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kRuntimeCubeReady1);
            }
        }
        if (taskCount > 0U) {
            const uint32_t last = taskCount - 1U;
            if ((last & 1U) == 0U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
            } else {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
            }
            if (taskCount > 1U) {
                const uint32_t previous = taskCount - 2U;
                if ((previous & 1U) == 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
                } else {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
                }
            }
        }
    }
    template <uint32_t CiBlock>
    __aicore__ inline void
    ComputeResidentCin4(uint64_t fmapJobBase, uint64_t fmapPlaneStride,
                        LocalTensor<InternalT> a1, LocalTensor<InternalT> b1,
                        LocalTensor<InternalT> a2, LocalTensor<InternalT> b2,
                        LocalTensor<float> c0, const DataCopyParams &fmapCopy,
                        const LoadData3DParamsV2<InternalT> &loadA,
                        const LoadData3DParamsV2<InternalT> &loadB, MmadParams &mad) {
        static_assert(CiBlock < 4U, "resident Cin4 index out of range");
        const uint64_t fmapBase = fmapJobBase + CiBlock * fmapPlaneStride;
        if constexpr (CiBlock == 0U) {
            DataCopy(a1, fmap_[fmapBase], fmapCopy);
            SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1Event_[0]);
        }
        if constexpr (CiBlock + 1U < 4U) {
            constexpr uint32_t kNext = CiBlock + 1U;
            constexpr uint32_t kNextSlot = kNext & 1U;
            const uint64_t nextFmapBase = fmapJobBase + kNext * fmapPlaneStride;
            DataCopy(a1[static_cast<uint64_t>(kNextSlot) * kMaxA1Elems], fmap_[nextFmapBase],
                     fmapCopy);
            SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1Event_[kNextSlot]);
        }
        constexpr uint32_t kCurrentSlot = CiBlock & 1U;
        WaitFlag<HardEvent::MTE2_MTE1>(mte2ToMte1Event_[kCurrentSlot]);
        LocalTensor<InternalT> currentA1 = a1[static_cast<uint64_t>(kCurrentSlot) * kMaxA1Elems];
        LocalTensor<InternalT> currentB1 =
            b1[static_cast<uint64_t>(CiBlock) * kMaxWeightBlockElems];
        LoadData(a2, currentA1, loadA);
        LoadData(b2, currentB1, loadB);
        PipeBarrier<PIPE_ALL>();
        mad.cmatrixInitVal = CiBlock == 0U;
        Mmad<float, InternalT, InternalT>(c0, a2, b2, mad);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ProcessAic() {
        const uint32_t parent = GetBlockIdx();
        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeToVectorFlag);
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorToCubeFlag);
        const uint32_t computeBlocks = ComputeBlocks();
        if (parent >= computeBlocks) {
            return;
        }
        LocalTensor<InternalT> a1 = a1_.Get<InternalT>();
        LocalTensor<InternalT> b1 = b1_.Get<InternalT>();
        LocalTensor<InternalT> a2 = a2_.Get<InternalT>();
        LocalTensor<InternalT> b2 = b2_.Get<InternalT>();
        LocalTensor<float> c0 = c0_.Get<float>();
        uint8_t fmapPads[PAD_SIZE] = {static_cast<uint8_t>(t_->padLeft),
                                      static_cast<uint8_t>(t_->padLeft), 0U, 0U};
        uint8_t weightPads[PAD_SIZE] = {0U, 0U, 0U, 255U};
        SetLoadDataPaddingValue<InternalT>(static_cast<InternalT>(0.0f));
        const uint32_t coBlock = parent % coutBlocks_;
        LocalTensor<float> cubeBias;
        if constexpr ((IsSameType<DataT, half>::value && CubeN != 64U) || kFuseBf16Bias) {
            cubeBias = biasC2_.Get<float>();
            if (t_->hasBias != 0U) {
                LocalTensor<half> biasInput = biasC1_.Get<half>();
                const DataCopyParams biasIn{1U, static_cast<uint16_t>(kCubeN * sizeof(half) / 32U),
                                            0U, 0U};
                if constexpr (kFuseBf16Bias) {
                    DataCopy(biasInput, biasHalf_[coBlock * kCubeN], biasIn);
                } else {
                    DataCopy(biasInput, bias_[coBlock * kCubeN], biasIn);
                }
                PipeBarrier<PIPE_ALL>();
                const DataCopyParams biasToC2{
                    1U, static_cast<uint16_t>(kCubeN * sizeof(float) / 64U), 0U, 0U};
                DataCopy(cubeBias, biasInput, biasToC2);
                PipeBarrier<PIPE_ALL>();
            }
        }
        Nd2NzParams nz;
        nz.ndNum = 1U;
        nz.nValue = kC0 * kernelArea_;
        nz.dValue = kCubeN;
        nz.srcNdMatrixStride = 0U;
        nz.srcDValue = kCubeN;
        nz.dstNzC0Stride = kC0 * kernelArea_;
        nz.dstNzNStride = 1U;
        nz.dstNzMatrixStride = 0U;
        uint32_t residentBlocks = kB1ResidentCapacityElems / weightBlockElems_;
        if (residentBlocks > kResidentCinBlocks) {
            residentBlocks = kResidentCinBlocks;
        }
        if (residentBlocks > cinBlocks_) {
            residentBlocks = cinBlocks_;
        }
        for (uint32_t ciBlock = 0U; ciBlock < residentBlocks; ++ciBlock) {
            const uint64_t weightBase =
                (static_cast<uint64_t>(coBlock) * cinBlocks_ + ciBlock) * weightBlockElems_;
            DataCopy(b1[static_cast<uint64_t>(ciBlock) * weightBlockElems_], weightK_[weightBase],
                     nz);
        }
        PipeBarrier<PIPE_ALL>();
        const uint32_t firstRowJob = parent / coutBlocks_;
        const uint32_t rowJobStep = (computeBlocks - 1U - coBlock) / coutBlocks_ + 1U;
        uint32_t taskSlot = 0U;
        bool deferredWeightsReady = !kEpochWeightFp16 || cinBlocks_ <= 16U;
        for (uint32_t rowJob = firstRowJob; rowJob < spatialTasks_;
             rowJob += rowJobStep, ++taskSlot) {
            if constexpr (!IsSameType<DataT, float>::value) {
                if (!kEpochWeightFp16 && taskSlot == 1U &&
                    chunksPerInputBlock_ > initialChunksPerBlock_) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeFullInputReady);
                }
            }
            if (taskSlot >= 2U) {
                if ((taskSlot & 1U) == 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
                } else {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
                }
            }
            const uint32_t job = rowJob * coutBlocks_ + coBlock;
            const uint32_t tasksPerBatch = taskRows_ * taskCols_;
            const uint32_t batch = rowJob / tasksPerBatch;
            const uint32_t batchTask = rowJob - batch * tasksPerBatch;
            const uint32_t rowTask = batchTask / taskCols_;
            const uint32_t colTask = batchTask - rowTask * taskCols_;
            const uint32_t row = rowTask * t_->load3dRows;
            const uint32_t col = colTask * tileCols_;
            const uint32_t validRows =
                row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
            const uint32_t validCols = col + tileCols_ < t_->WOut ? tileCols_ : t_->WOut - col;
            const uint32_t validM = validRows * validCols;
            const uint32_t alignedM = (validM + 15U) & ~15U;
            const uint32_t patchRows =
                (validRows - 1U) * t_->strideH + (t_->KH - 1U) * t_->dilationH + 1U;
            SetFmatrix(patchRows, t_->WIn, fmapPads, FmatrixMode::FMATRIX_LEFT);
            bool usedResidentCin4 = false;
            if constexpr (IsSameType<DataT, half>::value && kCubeN == 64U && MaxKernelArea == 25U) {
                if (kernelArea_ == MaxKernelArea && cinBlocks_ == 4U && residentBlocks == 4U &&
                    kC0 * kernelArea_ <= kMaxKBlock) {
                    constexpr uint32_t kResidentFullK = kC0 * MaxKernelArea;
                    const uint32_t patchElems = patchRows * rowElems_;
                    const DataCopyParams residentFmapCopy{
                        1U, static_cast<uint16_t>(patchElems * sizeof(InternalT) / 32U), 0U, 0U};
                    const LoadData3DParamsV2<InternalT> residentLoadA(
                        fmapPads, patchRows, t_->WIn, kC0, kResidentFullK, alignedM, 0U, col,
                        t_->strideW, t_->strideH, t_->KW, t_->KH, t_->dilationW, t_->dilationH,
                        false, false, static_cast<InternalT>(0.0f));
                    const LoadData3DParamsV2<InternalT> residentLoadB(
                        weightPads, MaxKernelArea, kC0, kCubeN, kCubeN, kResidentFullK, 0U, 0U, 1U,
                        1U, 1U, 1U, 1U, 1U, true, false, static_cast<InternalT>(0.0f));
                    MmadParams residentMad;
                    residentMad.m = alignedM;
                    residentMad.n = kCubeN;
                    residentMad.k = kResidentFullK;
                    residentMad.cmatrixSource = false;
                    residentMad.isBias = false;
                    const uint64_t fmapPlaneStride =
                        static_cast<uint64_t>(paddedH_) * rowElems_;
                    const uint64_t fmapJobBase =
                        (static_cast<uint64_t>(batch) * cinBlocks_ * paddedH_ +
                         static_cast<uint64_t>(row) * t_->strideH) *
                        rowElems_;
                    ComputeResidentCin4<0U>(fmapJobBase, fmapPlaneStride, a1, b1, a2, b2, c0,
                                            residentFmapCopy, residentLoadA, residentLoadB,
                                            residentMad);
                    ComputeResidentCin4<1U>(fmapJobBase, fmapPlaneStride, a1, b1, a2, b2, c0,
                                            residentFmapCopy, residentLoadA, residentLoadB,
                                            residentMad);
                    ComputeResidentCin4<2U>(fmapJobBase, fmapPlaneStride, a1, b1, a2, b2, c0,
                                            residentFmapCopy, residentLoadA, residentLoadB,
                                            residentMad);
                    ComputeResidentCin4<3U>(fmapJobBase, fmapPlaneStride, a1, b1, a2, b2, c0,
                                            residentFmapCopy, residentLoadA, residentLoadB,
                                            residentMad);
                    usedResidentCin4 = true;
                }
            }
            if (!usedResidentCin4) {
#pragma unroll 4
                for (uint32_t ciBlock = 0U; ciBlock < cinBlocks_; ++ciBlock) {
                    if constexpr (kEpochWeightFp16) {
                        if (!deferredWeightsReady && ciBlock == 16U) {
                            CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeFullInputReady);
                            deferredWeightsReady = true;
                        }
                    }
                    const uint64_t fmapBase =
                        ((static_cast<uint64_t>(batch) * cinBlocks_ + ciBlock) * paddedH_ +
                         static_cast<uint64_t>(row) * t_->strideH) *
                        rowElems_;
                    const uint32_t patchElems = patchRows * rowElems_;
                    const DataCopyParams fmapCopy{
                        1U, static_cast<uint16_t>(patchElems * sizeof(InternalT) / 32U), 0U, 0U};
                    if (ciBlock == 0U) {
                        DataCopy(a1, fmap_[fmapBase], fmapCopy);
                        SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1Event_[0]);
                    }
                    const uint32_t nextCiBlock = ciBlock + 1U;
                    if (nextCiBlock < cinBlocks_) {
                        const uint32_t nextSlot = nextCiBlock & 1U;
                        const uint64_t nextFmapBase =
                            ((static_cast<uint64_t>(batch) * cinBlocks_ + nextCiBlock) * paddedH_ +
                             static_cast<uint64_t>(row) * t_->strideH) *
                            rowElems_;
                        DataCopy(a1[static_cast<uint64_t>(nextSlot) * kMaxA1Elems],
                                 fmap_[nextFmapBase], fmapCopy);
                        if (nextCiBlock >= residentBlocks) {
                            const uint64_t nextWeightBase =
                                (static_cast<uint64_t>(coBlock) * cinBlocks_ + nextCiBlock) *
                                weightBlockElems_;
                            DataCopy(b1[static_cast<uint64_t>(residentBlocks + nextSlot) *
                                        weightBlockElems_],
                                     weightK_[nextWeightBase], nz);
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1Event_[nextSlot]);
                    }
                    const uint32_t currentSlot = ciBlock & 1U;
                    WaitFlag<HardEvent::MTE2_MTE1>(mte2ToMte1Event_[currentSlot]);
                    LocalTensor<InternalT> currentA1 =
                        a1[static_cast<uint64_t>(currentSlot) * kMaxA1Elems];
                    LocalTensor<InternalT> currentB1 =
                        ciBlock < residentBlocks
                            ? b1[static_cast<uint64_t>(ciBlock) * weightBlockElems_]
                            : b1[static_cast<uint64_t>(residentBlocks + currentSlot) *
                                 weightBlockElems_];
                    const uint32_t fullKBlock = kC0 * kernelArea_;
                    if constexpr (SplitKOverlap) {
                        constexpr uint32_t kFirstPart = 80U;
                        const uint32_t kSecondPart = fullKBlock - kFirstPart;
                        LoadData3DParamsV2<InternalT> loadA0(
                            fmapPads, patchRows, t_->WIn, kC0, kFirstPart, alignedM, 0U, col,
                            t_->strideW, t_->strideH, t_->KW, t_->KH, t_->dilationW,
                            t_->dilationH, false, false, static_cast<InternalT>(0.0f));
                        LoadData3DParamsV2<InternalT> loadB0(
                            weightPads, kernelArea_, kC0, kCubeN, kCubeN, kFirstPart, 0U, 0U, 1U,
                            1U, 1U, 1U, 1U, 1U, true, false, static_cast<InternalT>(0.0f));
                        LoadData(a2, currentA1, loadA0);
                        LoadData(b2, currentB1, loadB0);
                        SetFlag<HardEvent::MTE1_M>(mte1ToMEvent_[0]);
                        WaitFlag<HardEvent::MTE1_M>(mte1ToMEvent_[0]);
                        MmadParams mad0;
                        mad0.m = alignedM;
                        mad0.n = kCubeN;
                        mad0.k = kFirstPart;
                        mad0.cmatrixInitVal = ciBlock == 0U;
                        mad0.cmatrixSource = false;
                        mad0.isBias = false;
                        if (ciBlock == 0U && t_->hasBias != 0U) {
                            mad0.cmatrixInitVal = false;
                            mad0.isBias = true;
                            Mmad(c0, a2, b2, cubeBias, mad0);
                        } else {
                            Mmad<float, InternalT, InternalT>(c0, a2, b2, mad0);
                        }
                        LoadData3DParamsV2<InternalT> loadA1(
                            fmapPads, patchRows, t_->WIn, kC0, kSecondPart, alignedM, kFirstPart,
                            col, t_->strideW, t_->strideH, t_->KW, t_->KH, t_->dilationW,
                            t_->dilationH, false, false, static_cast<InternalT>(0.0f));
                        LoadData3DParamsV2<InternalT> loadB1(
                            weightPads, kernelArea_, kC0, kCubeN, kCubeN, kSecondPart, 0U,
                            kFirstPart, 1U, 1U, 1U, 1U, 1U, 1U, true, false,
                            static_cast<InternalT>(0.0f));
                        LoadData(a2[static_cast<uint64_t>(kMaxM) * kFirstPart], currentA1, loadA1);
                        LoadData(b2[static_cast<uint64_t>(kCubeN) * kFirstPart], currentB1, loadB1);
                        SetFlag<HardEvent::MTE1_M>(mte1ToMEvent_[1]);
                        WaitFlag<HardEvent::MTE1_M>(mte1ToMEvent_[1]);
                        PipeBarrier<PIPE_M>();
                        MmadParams mad1;
                        mad1.m = alignedM;
                        mad1.n = kCubeN;
                        mad1.k = kSecondPart;
                        mad1.cmatrixInitVal = false;
                        mad1.cmatrixSource = false;
                        mad1.isBias = false;
                        Mmad<float, InternalT, InternalT>(
                            c0, a2[static_cast<uint64_t>(kMaxM) * kFirstPart],
                            b2[static_cast<uint64_t>(kCubeN) * kFirstPart], mad1);
                        PipeBarrier<PIPE_ALL>();
                    } else {
                        for (uint32_t kStart = 0U; kStart < fullKBlock;
                             kStart += kMaxKBlock) {
                            const uint32_t kPart = kStart + kMaxKBlock < fullKBlock
                                                       ? kMaxKBlock
                                                       : fullKBlock - kStart;
                            LoadData3DParamsV2<InternalT> loadA(
                                fmapPads, patchRows, t_->WIn, kC0, kPart, alignedM, kStart, col,
                                t_->strideW, t_->strideH, t_->KW, t_->KH, t_->dilationW,
                                t_->dilationH, false, false, static_cast<InternalT>(0.0f));
                            LoadData3DParamsV2<InternalT> loadB(
                                weightPads, kernelArea_, kC0, kCubeN, kCubeN, kPart, 0U, kStart,
                                1U, 1U, 1U, 1U, 1U, 1U, true, false,
                                static_cast<InternalT>(0.0f));
                            LoadData(a2, currentA1, loadA);
                            LoadData(b2, currentB1, loadB);
                            PipeBarrier<PIPE_ALL>();
                            MmadParams mad;
                            mad.m = alignedM;
                            mad.n = kCubeN;
                            mad.k = kPart;
                            mad.cmatrixInitVal = ciBlock == 0U && kStart == 0U;
                            mad.cmatrixSource = false;
                            mad.isBias = false;
                            if constexpr ((IsSameType<DataT, half>::value && CubeN != 64U) ||
                                          kFuseBf16Bias) {
                                if (ciBlock == 0U && kStart == 0U && t_->hasBias != 0U) {
                                    mad.cmatrixInitVal = false;
                                    mad.isBias = true;
                                    Mmad(c0, a2, b2, cubeBias, mad);
                                } else {
                                    Mmad<float, InternalT, InternalT>(c0, a2, b2, mad);
                                }
                            } else {
                                Mmad<float, InternalT, InternalT>(c0, a2, b2, mad);
                            }
                            PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
            }
            FixpipeParamsV220 fix;
            fix.mSize = validM;
            fix.srcStride = alignedM;
            fix.ndNum = 1U;
            fix.srcNdStride = 0U;
            fix.dstNdStride = 0U;
            fix.quantPre = IsSameType<DataT, float>::value
                               ? QuantMode_t::NoQuant
                               : (IsSameType<DataT, bfloat16_t>::value && MaxKernelArea <= 9U
                                      ? QuantMode_t::F322BF16
                                      : QuantMode_t::F322F16);
            fix.isChannelSplit = false;
            const uint64_t cubeBase =
                (static_cast<uint64_t>(parent) * 2U + (taskSlot & 1U)) * kMaxM * kCubeN;
            if constexpr (IsSameType<DataT, half>::value && kCubeN == 128U) {
                fix.nSize = kHalfN;
                fix.dstStride = kHalfN;
                for (uint32_t sub = 0U; sub < 2U; ++sub) {
                    Fixpipe<InternalT, float, CFG_ROW_MAJOR>(cube_[cubeBase + sub * kMaxM * kHalfN],
                                                             c0[sub * alignedM * kHalfN], fix);
                    if constexpr (SpatialMajorInputTasks) {
                        PipeBarrier<PIPE_FIX>();
                        const uint64_t ready =
                            (taskSlot & 1U) == 0U
                                ? (sub == 0U ? kCubeOutputToVectorFlag
                                             : kRuntimeCubeReady0Sub1)
                                : (sub == 0U ? kRuntimeCubeReady1
                                             : kRuntimeCubeReady1Sub1);
                        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(ready);
                    }
                }
            } else {
                fix.nSize = kCubeN;
                fix.dstStride = kCubeN;
                Fixpipe<InternalT, float, CFG_ROW_MAJOR>(cube_[cubeBase], c0, fix);
            }
            if constexpr (!(SpatialMajorInputTasks && IsSameType<DataT, half>::value &&
                            kCubeN == 128U)) {
                PipeBarrier<PIPE_FIX>();
                if ((taskSlot & 1U) == 0U) {
                    CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeOutputToVectorFlag);
                } else {
                    CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kRuntimeCubeReady1);
                }
            }
        }
        if (taskSlot > 0U) {
            const uint32_t last = taskSlot - 1U;
            if ((last & 1U) == 0U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
            } else {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
            }
            if (taskSlot > 1U) {
                const uint32_t previous = taskSlot - 2U;
                if ((previous & 1U) == 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
                } else {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
                }
            }
        }
    }
    __aicore__ inline void ProcessAicGrouped() {
        const uint32_t parent = GetBlockIdx();
        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeToVectorFlag);
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorToCubeFlag);
        LocalTensor<InternalT> a1 = a1_.Get<InternalT>();
        LocalTensor<InternalT> b1 = b1_.Get<InternalT>();
        LocalTensor<InternalT> a2 = a2_.Get<InternalT>();
        LocalTensor<InternalT> b2 = b2_.Get<InternalT>();
        LocalTensor<float> c0 = c0_.Get<float>();
        uint8_t fmapPads[PAD_SIZE] = {static_cast<uint8_t>(t_->padLeft),
                                      static_cast<uint8_t>(t_->padLeft), 0U, 0U};
        uint8_t weightPads[PAD_SIZE] = {0U, 0U, 0U, 255U};
        SetLoadDataPaddingValue<InternalT>(static_cast<InternalT>(0.0f));
        const uint32_t coBlock = parent % coutBlocks_;
        const uint32_t firstRowJob = parent / coutBlocks_;
        const uint32_t rowJobStep = (t_->blockDim - 1U - coBlock) / coutBlocks_ + 1U;
        uint32_t taskCount = 0U;
        for (uint32_t rowJob = firstRowJob; rowJob < t_->N * taskRows_; rowJob += rowJobStep) {
            ++taskCount;
        }
        Nd2NzParams nz;
        nz.ndNum = 1U;
        nz.nValue = kC0 * kernelArea_;
        nz.dValue = kCubeN;
        nz.srcNdMatrixStride = 0U;
        nz.srcDValue = kCubeN;
        nz.dstNzC0Stride = kC0 * kernelArea_;
        nz.dstNzNStride = 1U;
        nz.dstNzMatrixStride = 0U;
        const uint32_t fullKBlock = kC0 * kernelArea_;
        const uint32_t a1TaskStride = t_->load3dPatchRows * rowElems_;
        const bool cacheAllA1 = static_cast<uint64_t>(taskCount) * a1TaskStride <=
                                static_cast<uint64_t>(kA1BufferElems);
        const bool uniformPatchRows = (t_->HOut % t_->load3dRows) == 0U;
        if (uniformPatchRows) {
            SetFmatrix(t_->load3dPatchRows, t_->WIn, fmapPads, FmatrixMode::FMATRIX_LEFT);
        }
        SetFlag<HardEvent::M_MTE1>(mToMte1Event_[0]);
        SetFlag<HardEvent::M_MTE1>(mToMte1Event_[1]);
        for (uint32_t ciBlock = 0U; ciBlock < cinBlocks_; ++ciBlock) {
            if (ciBlock == 4U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeFullInputReady);
            } else if (ciBlock == 8U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeBfEpoch2Ready);
            } else if (ciBlock == 12U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeBfEpoch3Ready);
            }
            const uint64_t weightBase =
                (static_cast<uint64_t>(coBlock) * cinBlocks_ + ciBlock) * weightBlockElems_;
            DataCopy(b1, weightK_[weightBase], nz);
            if (cacheAllA1) {
                uint32_t preloadSlot = 0U;
                for (uint32_t rowJob = firstRowJob; rowJob < t_->N * taskRows_;
                     rowJob += rowJobStep, ++preloadSlot) {
                    const uint32_t batch = rowJob / taskRows_;
                    const uint32_t rowTask = rowJob - batch * taskRows_;
                    const uint32_t row = rowTask * t_->load3dRows;
                    const uint32_t validRows =
                        row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
                    const uint32_t patchRows =
                        (validRows - 1U) * t_->strideH + (t_->KH - 1U) * t_->dilationH + 1U;
                    const uint64_t fmapBase =
                        ((static_cast<uint64_t>(batch) * cinBlocks_ + ciBlock) * paddedH_ +
                         static_cast<uint64_t>(row) * t_->strideH) *
                        rowElems_;
                    const DataCopyParams fmapCopy{
                        1U, static_cast<uint16_t>(patchRows * rowElems_ * sizeof(InternalT) / 32U),
                        0U, 0U};
                    DataCopy(a1[static_cast<uint64_t>(preloadSlot) * a1TaskStride], fmap_[fmapBase],
                             fmapCopy);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t kStart = 0U; kStart < fullKBlock; kStart += kMaxKBlock) {
                const uint32_t kPart =
                    kStart + kMaxKBlock < fullKBlock ? kMaxKBlock : fullKBlock - kStart;
                LoadData3DParamsV2<InternalT> loadB(weightPads, kernelArea_, kC0, kCubeN, kCubeN,
                                                    kPart, 0U, kStart, 1U, 1U, 1U, 1U, 1U, 1U, true,
                                                    false, static_cast<InternalT>(0.0f));
                LoadData(b2, b1, loadB);
                PipeBarrier<PIPE_ALL>();
                uint32_t taskSlot = 0U;
                for (uint32_t rowJob = firstRowJob; rowJob < t_->N * taskRows_;
                     rowJob += rowJobStep, ++taskSlot) {
                    const uint32_t batch = rowJob / taskRows_;
                    const uint32_t rowTask = rowJob - batch * taskRows_;
                    const uint32_t row = rowTask * t_->load3dRows;
                    const uint32_t validRows =
                        row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
                    const uint32_t validM = validRows * t_->WOut;
                    const uint32_t alignedM = (validM + 15U) & ~15U;
                    const uint32_t patchRows =
                        (validRows - 1U) * t_->strideH + (t_->KH - 1U) * t_->dilationH + 1U;
                    if (!uniformPatchRows) {
                        SetFmatrix(patchRows, t_->WIn, fmapPads, FmatrixMode::FMATRIX_LEFT);
                    }
                    const uint64_t fmapBase =
                        ((static_cast<uint64_t>(batch) * cinBlocks_ + ciBlock) * paddedH_ +
                         static_cast<uint64_t>(row) * t_->strideH) *
                        rowElems_;
                    const DataCopyParams fmapCopy{
                        1U, static_cast<uint16_t>(patchRows * rowElems_ * sizeof(InternalT) / 32U),
                        0U, 0U};
                    if (!cacheAllA1) {
                        DataCopy(a1, fmap_[fmapBase], fmapCopy);
                        PipeBarrier<PIPE_ALL>();
                    }
                    LoadData3DParamsV2<InternalT> loadA(
                        fmapPads, patchRows, t_->WIn, kC0, kPart, alignedM, kStart, 0U, t_->strideW,
                        t_->strideH, t_->KW, t_->KH, t_->dilationW, t_->dilationH, false, false,
                        static_cast<InternalT>(0.0f));
                    const uint32_t slot = taskSlot & 1U;
                    WaitFlag<HardEvent::M_MTE1>(mToMte1Event_[slot]);
                    LocalTensor<InternalT> currentA1 =
                        cacheAllA1 ? a1[static_cast<uint64_t>(taskSlot) * a1TaskStride] : a1;
                    LoadData(a2[static_cast<uint64_t>(slot) * kMaxM * kMaxKBlock], currentA1,
                             loadA);
                    SetFlag<HardEvent::MTE1_M>(mte1ToMEvent_[slot]);
                    if (taskSlot > 0U) {
                        const uint32_t previous = taskSlot - 1U;
                        const uint32_t previousSlot = previous & 1U;
                        const uint32_t previousRowJob = firstRowJob + previous * rowJobStep;
                        const uint32_t previousRowTask = previousRowJob % taskRows_;
                        const uint32_t previousRow = previousRowTask * t_->load3dRows;
                        const uint32_t previousRows = previousRow + t_->load3dRows < t_->HOut
                                                          ? t_->load3dRows
                                                          : t_->HOut - previousRow;
                        const uint32_t previousM = (previousRows * t_->WOut + 15U) & ~15U;
                        WaitFlag<HardEvent::MTE1_M>(mte1ToMEvent_[previousSlot]);
                        MmadParams mad;
                        mad.m = previousM;
                        mad.n = kCubeN;
                        mad.k = kPart;
                        mad.cmatrixInitVal = ciBlock == 0U && kStart == 0U;
                        mad.cmatrixSource = false;
                        mad.isBias = false;
                        Mmad<float, InternalT, InternalT>(
                            c0[static_cast<uint64_t>(previous) * kMaxM * kCubeN],
                            a2[static_cast<uint64_t>(previousSlot) * kMaxM * kMaxKBlock], b2, mad);
                        SetFlag<HardEvent::M_MTE1>(mToMte1Event_[previousSlot]);
                    }
                }
                if (taskCount > 0U) {
                    const uint32_t last = taskCount - 1U;
                    const uint32_t slot = last & 1U;
                    const uint32_t lastRowJob = firstRowJob + last * rowJobStep;
                    const uint32_t lastRowTask = lastRowJob % taskRows_;
                    const uint32_t lastRow = lastRowTask * t_->load3dRows;
                    const uint32_t lastRows =
                        lastRow + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - lastRow;
                    const uint32_t lastM = (lastRows * t_->WOut + 15U) & ~15U;
                    WaitFlag<HardEvent::MTE1_M>(mte1ToMEvent_[slot]);
                    MmadParams mad;
                    mad.m = lastM;
                    mad.n = kCubeN;
                    mad.k = kPart;
                    mad.cmatrixInitVal = ciBlock == 0U && kStart == 0U;
                    mad.cmatrixSource = false;
                    mad.isBias = false;
                    Mmad<float, InternalT, InternalT>(
                        c0[static_cast<uint64_t>(last) * kMaxM * kCubeN],
                        a2[static_cast<uint64_t>(slot) * kMaxM * kMaxKBlock], b2, mad);
                    SetFlag<HardEvent::M_MTE1>(mToMte1Event_[slot]);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        uint32_t taskSlot = 0U;
        for (uint32_t rowJob = firstRowJob; rowJob < t_->N * taskRows_;
             rowJob += rowJobStep, ++taskSlot) {
            if (taskSlot >= 2U) {
                if ((taskSlot & 1U) == 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
                } else {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
                }
            }
            const uint32_t rowTask = rowJob % taskRows_;
            const uint32_t row = rowTask * t_->load3dRows;
            const uint32_t validRows =
                row + t_->load3dRows < t_->HOut ? t_->load3dRows : t_->HOut - row;
            const uint32_t validM = validRows * t_->WOut;
            const uint32_t alignedM = (validM + 15U) & ~15U;
            FixpipeParamsV220 fix;
            fix.nSize = kCubeN;
            fix.mSize = validM;
            fix.srcStride = alignedM;
            fix.dstStride = kCubeN;
            fix.ndNum = 1U;
            fix.srcNdStride = 0U;
            fix.dstNdStride = 0U;
            fix.quantPre = QuantMode_t::F322F16;
            fix.isChannelSplit = false;
            Fixpipe<InternalT, float, CFG_ROW_MAJOR>(
                cube_[(static_cast<uint64_t>(parent) * 2U + (taskSlot & 1U)) * kMaxM * kCubeN],
                c0[static_cast<uint64_t>(taskSlot) * kMaxM * kCubeN], fix);
            PipeBarrier<PIPE_FIX>();
            if ((taskSlot & 1U) == 0U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeOutputToVectorFlag);
            } else {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kRuntimeCubeReady1);
            }
        }
        if (taskCount > 0U) {
            const uint32_t last = taskCount - 1U;
            if ((last & 1U) == 0U) {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
            } else {
                CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
            }
            if (taskCount > 1U) {
                const uint32_t previous = taskCount - 2U;
                if ((previous & 1U) == 0U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
                } else {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeStoreDone1);
                }
            }
        }
    }
    static constexpr uint32_t kC0 = IsSameType<DataT, float>::value ? 8U : 16U;
    static constexpr uint32_t kCubeN = CubeN;
    static constexpr uint32_t kHalfN = CubeN / 2U;
    static constexpr uint32_t kMaxM = MaxM;
    static constexpr uint32_t kMaxKernelArea = MaxKernelArea;
    static constexpr bool kDeferredFp32Refine =
        IsSameType<DataT, float>::value && kCubeN == 32U && kMaxKernelArea == 25U && kMaxM == 64U;
    static constexpr uint32_t kMaxAivWorkers = 40U;
    static constexpr uint32_t kMaxDeferredGroups = 512U;
    static constexpr uint32_t kDescriptorWords = 4U;
    static constexpr uint32_t kCountSlotWords = 8U;
    static constexpr uint32_t kRefineCountBytes =
        kMaxAivWorkers * kCountSlotWords * sizeof(uint32_t);
    static constexpr uint32_t kRefineListWords = kMaxDeferredGroups * kDescriptorWords;
    static constexpr uint32_t kResidentCinBlocks =
        IsSameType<DataT, float>::value
            ? 4U
            : (IsSameType<DataT, bfloat16_t>::value && kCubeN > 32U ? 4U : 6U);
    static constexpr bool kGroupedBf16 = IsSameType<DataT, bfloat16_t>::value && MaxKernelArea > 9U;
    static constexpr bool kEpochWeightFp16 =
        IsSameType<DataT, half>::value && kCubeN == 64U && MaxKernelArea == 9U;
    static constexpr bool kFuseBf16Bias =
        IsSameType<DataT, bfloat16_t>::value && MaxKernelArea <= 9U;
    static constexpr uint32_t kBiasBlocksPerTask = 4U;
    static constexpr uint32_t kB1Slots =
        kGroupedBf16 ? 1U : (IsSameType<DataT, float>::value ? 4U : kResidentCinBlocks + 2U);
    static constexpr uint32_t kC0JobSlots = kGroupedBf16 ? 32768U / (kMaxM * kCubeN) : 1U;
    static constexpr uint32_t kA2Slots =
        IsSameType<DataT, bfloat16_t>::value && MaxKernelArea > 9U ? 2U : 1U;
    static constexpr uint32_t kFullMaxKBlock = kC0 * kMaxKernelArea;
    static constexpr uint32_t kMaxKBlock =
        IsSameType<DataT, bfloat16_t>::value ? (kFullMaxKBlock < 400U ? kFullMaxKBlock : 400U)
        : kCubeN <= 32U                      ? kFullMaxKBlock
                                             : (kFullMaxKBlock < 400U ? kFullMaxKBlock : 400U);
    static constexpr uint32_t kMaxWeightBlockElems = kFullMaxKBlock * kCubeN;
    static constexpr uint32_t kWeightVectorElems =
        IsSameType<DataT, bfloat16_t>::value && kCubeN > 32U
            ? kMaxWeightBlockElems
            : (IsSameType<DataT, half>::value &&kCubeN == 64U && MaxKernelArea == 9U
                   ? 4U * kMaxWeightBlockElems
                   : (IsSameType<DataT, half>::value && kCubeN == 64U && MaxKernelArea == 25U &&
                              kMaxWeightBlockElems < 27648U
                          ? 27648U
                          : kMaxWeightBlockElems));
    static constexpr uint32_t kWeightStagingElems =
        IsSameType<DataT, bfloat16_t>::value && kCubeN == 64U && MaxKernelArea <= 9U
            ? 2U * kMaxWeightBlockElems
            : kWeightVectorElems;
    static constexpr uint32_t kB1ResidentCapacityElems =
        IsSameType<DataT, float>::value
            ? 16384U
            : (InputChunkSpatial > 256U ? kResidentCinBlocks * kMaxWeightBlockElems : 65536U);
    static constexpr uint32_t kMaxA1Elems = 32768U;
    static constexpr uint32_t kA1BufferElems =
        IsSameType<DataT, bfloat16_t>::value ? 131072U : 2U * kMaxA1Elems;
    static constexpr uint32_t kInputChunkSpatial = InputChunkSpatial;
    static constexpr uint32_t kMaxInputChunkElems = kC0 * kInputChunkSpatial;
    static constexpr uint32_t kVecSrcWorkElems =
        kWeightStagingElems > kMaxInputChunkElems ? kWeightStagingElems : kMaxInputChunkElems;
    static constexpr uint32_t kOutputFloatStageElems =
        IsSameType<DataT, bfloat16_t>::value && MaxKernelArea <= 9U ? 2U * kHalfN * kMaxM : 0U;
    static constexpr uint32_t kVecSrcElems =
        kVecSrcWorkElems > kOutputFloatStageElems ? kVecSrcWorkElems : kOutputFloatStageElems;
    static constexpr uint32_t kVecDstFloatElems = 2U * kMaxInputChunkElems > kWeightStagingElems
                                                      ? 2U * kMaxInputChunkElems
                                                      : kWeightStagingElems;
    static constexpr uint32_t kVecDstBytes =
        IsSameType<DataT, float>::value
            ? kVecDstFloatElems * sizeof(float)
            : kWeightStagingElems *
                  (IsSameType<DataT, bfloat16_t>::value ? sizeof(float) : sizeof(DataT));
    static constexpr uint32_t kOffsetElems =
        kMaxInputChunkElems > kC0 *kCubeN ? kMaxInputChunkElems : kC0 *kCubeN;
    const Conv2DTilingData *t_ = nullptr;
    TPipe *pipe_ = nullptr;
    uint32_t spatialIn_ = 0U, spatialOut_ = 0U, kernelArea_ = 0U;
    uint32_t cinBlocks_ = 0U, coutBlocks_ = 0U, paddedH_ = 0U, rowElems_ = 0U;
    uint32_t weightBlockElems_ = 0U, taskRows_ = 0U, totalJobs_ = 0U;
    uint32_t tileCols_ = 0U, taskCols_ = 0U, spatialTasks_ = 0U;
    uint32_t inputChunkSpatial_ = kInputChunkSpatial;
    uint32_t chunksPerInputBlock_ = 0U, initialChunksPerBlock_ = 0U;
    TBuf<TPosition::A1> a1_;
    TBuf<TPosition::B1> b1_;
    TBuf<TPosition::A2> a2_;
    TBuf<TPosition::B2> b2_;
    TBuf<TPosition::CO1> c0_;
    TBuf<TPosition::C1> biasC1_;
    TBuf<TPosition::C2> biasC2_;
    TBuf<TPosition::VECCALC> vecSrc_, vecDst_, offsets_, refineList_;
    TEventID mte2ToMte1Event_[2];
    TEventID mte1ToMEvent_[2], mToMte1Event_[2];
    TEventID storeMte2ToVEvent_, storeVToMte3Event_;
    TEventID storeVToSEvent_, storeSToMte3Event_, refineVToMte2Event_, refineMte2ToSEvent_,
        refineSToMte2Event_;
    TEventID deferredMte2ToSEvent_[2], deferredSToMte2Event_[2];
    GlobalTensor<DataT> input_, weight_, bias_, output_;
    GlobalTensor<half> biasHalf_;
    GlobalTensor<InternalT> fmap_, weightK_, cube_;
    GlobalTensor<uint32_t> refineCounts_, refineDesc_;
    uint32_t deferredGroupCount_ = 0U;
    bool deferRefine_ = false;
    bool singleTransformWave_ = false;
};
template <typename DataT, uint32_t MaxKernelArea, uint32_t MaxSpatial, uint32_t MaxSegment>
class NativeWideConv {
  public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                GM_ADDR scratch, const Conv2DTilingData *tiling, TPipe *pipe) {
        t_ = tiling;
        pipe_ = pipe;
        spatialIn_ = t_->HIn * t_->WIn;
        spatialOut_ = t_->HOut * t_->WOut;
        batchSpatial_ = t_->N * spatialOut_;
        kernelArea_ = t_->KH * t_->KW;
        cinBlocks_ = t_->CIn / kC0;
        coutBlocks_ = t_->COut / kCubeN;
        inputBlockElems_ = spatialIn_ * kC0;
        weightBlockElems_ = kernelArea_ * kC0 * kCubeN;
        const uint64_t inputElems = static_cast<uint64_t>(t_->N) * t_->CIn * spatialIn_;
        const uint64_t weightElems = static_cast<uint64_t>(t_->COut) * t_->CIn * kernelArea_;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(input), inputElems);
        inputBits_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(input), inputElems);
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(weight), weightElems);
        weightBits_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight), weightElems);
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(bias), t_->COut);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(output),
                                static_cast<uint64_t>(t_->N) * t_->COut * spatialOut_);
        fmap_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(scratch), inputElems);
        fmapBits_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scratch), inputElems);
        const uint64_t inputBytes = inputElems * sizeof(DataT);
        weightK_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT *>(scratch + inputBytes),
                                 weightElems);
        weightKBits_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scratch + inputBytes),
                                     weightElems);
        const uint64_t weightBytes = weightElems * sizeof(DataT);
        biasFloat_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(scratch + inputBytes + weightBytes), t_->COut);
        const uint64_t biasBytes = static_cast<uint64_t>(t_->COut) * sizeof(float);
        cube_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(scratch + inputBytes + weightBytes + biasBytes),
            static_cast<uint64_t>(coutBlocks_) * batchSpatial_ * kCubeN);
        if ASCEND_IS_AIC {
            pipe_->InitBuffer(a1Queue_, 2U, kMaxInputBlockElems * sizeof(DataT));
            pipe_->InitBuffer(b1Queue_, 2U, kMaxWeightBlockElems * sizeof(DataT));
            pipe_->InitBuffer(a2Queue_, 2U, kMaxM * kKPart * sizeof(DataT));
            pipe_->InitBuffer(b2Queue_, 1U, kKPart * kCubeN * sizeof(DataT));
            pipe_->InitBuffer(c0_, kMaxTiles * kMaxM * kCubeN * sizeof(float));
            pipe_->InitBuffer(biasC1_, kCubeN * sizeof(float));
            pipe_->InitBuffer(biasC2_, kCubeN * sizeof(float));
            mToFixEvent_ = pipe_->AllocEventID<HardEvent::M_FIX>();
            biasMte2ToMte1Event_ = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
            biasMte1ToMEvent_ = pipe_->AllocEventID<HardEvent::MTE1_M>();
        }
        if ASCEND_IS_AIV {
            pipe_->InitBuffer(vecSrc_, kVecSrcBytes);
            pipe_->InitBuffer(vecDst_, kVecDstBytes);
            pipe_->InitBuffer(offsets_, kMaxM * sizeof(uint32_t));
            mte2ToVEvent_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
            vToMte3Event_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
            for (uint32_t slot = 0U; slot < 2U; ++slot) {
                outputMte2ToVEvent_[slot] = pipe_->AllocEventID<HardEvent::MTE2_V>();
                outputVToMte3Event_[slot] = pipe_->AllocEventID<HardEvent::V_MTE3>();
                outputMte3ToMte2Event_[slot] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
            }
        }
    }
    __aicore__ inline void Process() {
        if ASCEND_IS_AIV {
            ProcessAiv();
        }
        if ASCEND_IS_AIC {
            ProcessAic();
        }
    }
  private:
    __aicore__ inline uint32_t Parent() const {
        if ASCEND_IS_AIV {
            const uint32_t ratio = GetTaskRation();
            return ratio == 0U ? 0U : GetBlockIdx() / ratio;
        }
        return GetBlockIdx();
    }
    __aicore__ inline void TransformInputBlock(uint32_t block) {
        LocalTensor<half> src = vecSrc_.Get<half>();
        LocalTensor<half> dst = vecDst_.Get<half>();
        DataCopyParams in{1U, static_cast<uint16_t>(inputBlockElems_ * sizeof(half) / 32U), 0U, 0U};
        const uint32_t batch = block / cinBlocks_;
        const uint32_t ciBlock = block - batch * cinBlocks_;
        const uint64_t source = static_cast<uint64_t>(batch) * t_->CIn * spatialIn_ +
                                static_cast<uint64_t>(ciBlock) * kC0 * spatialIn_;
        DataCopy(src, inputBits_[source], in);
        SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
        uint64_t srcAddr[kC0];
        uint64_t dstAddr[kC0];
        for (uint32_t i = 0U; i < kC0; ++i) {
            srcAddr[i] = reinterpret_cast<uint64_t>(src[i * spatialIn_].GetPhyAddr());
            dstAddr[i] = reinterpret_cast<uint64_t>(dst[i * kC0].GetPhyAddr());
        }
        TransDataTo5HDParams trans;
        trans.repeatTimes = static_cast<uint16_t>(spatialIn_ / kC0);
        trans.srcRepStride = 1U;
        trans.dstRepStride = kC0;
        TransDataTo5HD<half>(dstAddr, srcAddr, trans);
        SetFlag<HardEvent::V_MTE3>(vToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3Event_);
        const DataCopyParams out{1U, static_cast<uint16_t>(inputBlockElems_ * sizeof(half) / 32U),
                                 0U, 0U};
        DataCopy(fmapBits_[static_cast<uint64_t>(block) * inputBlockElems_], dst, out);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void TransformWeightBlock(uint32_t block) {
        const uint32_t coBlock = block / cinBlocks_;
        const uint32_t ciBlock = block - coBlock * cinBlocks_;
        const uint32_t kBlock = kC0 * kernelArea_;
        LocalTensor<half> src = vecSrc_.Get<half>();
        LocalTensor<half> dst = vecDst_.Get<half>();
        uint64_t srcAddr[kC0];
        uint64_t dstAddr[kC0];
        TransDataTo5HDParams trans;
        trans.repeatTimes = static_cast<uint16_t>(kernelArea_);
        trans.srcRepStride = 1U;
        trans.dstRepStride = kCubeN;
        for (uint32_t slice = 0U; slice < 2U; ++slice) {
            DataCopyParams in{
                32U, static_cast<uint16_t>(kBlock * sizeof(half) / 32U),
                static_cast<uint16_t>((t_->CIn - kC0) * kernelArea_ * sizeof(half) / 32U), 0U};
            const uint64_t source =
                static_cast<uint64_t>(coBlock) * kCubeN * t_->CIn * kernelArea_ +
                static_cast<uint64_t>(slice) * kHalfN * t_->CIn * kernelArea_ +
                static_cast<uint64_t>(ciBlock) * kC0 * kernelArea_;
            DataCopy(src, weightBits_[source], in);
            SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
            for (uint32_t group = 0U; group < 2U; ++group) {
                for (uint32_t i = 0U; i < kC0; ++i) {
                    srcAddr[i] =
                        reinterpret_cast<uint64_t>(src[(group * kC0 + i) * kBlock].GetPhyAddr());
                    dstAddr[i] = reinterpret_cast<uint64_t>(
                        dst[i * kCubeN + slice * kHalfN + group * kC0].GetPhyAddr());
                }
                TransDataTo5HD<half>(dstAddr, srcAddr, trans);
            }
            PipeBarrier<PIPE_ALL>();
        }
        const uint64_t target = static_cast<uint64_t>(block) * weightBlockElems_;
        for (uint32_t pBegin = 0U; pBegin < kernelArea_; pBegin += kWeightChunkP) {
            const uint32_t pCount =
                pBegin + kWeightChunkP < kernelArea_ ? kWeightChunkP : kernelArea_ - pBegin;
            const DataCopyParams reorder{
                static_cast<uint16_t>(pCount), static_cast<uint16_t>(kCubeN * sizeof(half) / 32U),
                0U, static_cast<uint16_t>((kC0 - 1U) * kCubeN * sizeof(half) / 32U)};
            for (uint32_t ci = 0U; ci < kC0; ++ci) {
                DataCopy(src[ci * kCubeN], dst[(ci * kernelArea_ + pBegin) * kCubeN], reorder);
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyParams out{
                1U, static_cast<uint16_t>(pCount * kC0 * kCubeN * sizeof(half) / 32U), 0U, 0U};
            DataCopy(weightKBits_[target + static_cast<uint64_t>(pBegin) * kC0 * kCubeN], src, out);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void TransformBiasBlock(uint32_t coBlock) {
        LocalTensor<DataT> src = vecSrc_.Get<DataT>();
        LocalTensor<float> dst = vecDst_.Get<float>();
        if (t_->hasBias != 0U) {
            const DataCopyParams in{1U, static_cast<uint16_t>(kCubeN * sizeof(DataT) / 32U),
                                    0U, 0U};
            DataCopy(src, bias_[coBlock * kCubeN], in);
            SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
            Cast(dst, src, RoundMode::CAST_NONE, kCubeN);
        } else {
            Duplicate(dst, 0.0f, kCubeN);
        }
        SetFlag<HardEvent::V_MTE3>(vToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3Event_);
        const DataCopyParams out{1U, static_cast<uint16_t>(kCubeN * sizeof(float) / 32U), 0U, 0U};
        DataCopy(biasFloat_[coBlock * kCubeN], dst, out);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ComputeSegment(uint32_t coBlock, uint32_t batch, uint32_t firstSpatial,
                                          uint32_t segmentLength, bool consumeEpochFlags) {
        LocalTensor<float> c0 = c0_.Get<float>();
        uint8_t fmapPads[PAD_SIZE] = {
            static_cast<uint8_t>(t_->padLeft), static_cast<uint8_t>(t_->padLeft),
            static_cast<uint8_t>(t_->padTop), static_cast<uint8_t>(t_->padTop)};
        uint8_t weightPads[PAD_SIZE] = {0U, 0U, 0U, 255U};
        SetFmatrix(t_->HIn, t_->WIn, fmapPads, FmatrixMode::FMATRIX_LEFT);
        SetLoadDataPaddingValue<DataT>(static_cast<DataT>(0.0f));
        Nd2NzParams nz;
        nz.ndNum = 1U;
        nz.nValue = kC0 * kernelArea_;
        nz.dValue = kCubeN;
        nz.srcNdMatrixStride = 0U;
        nz.srcDValue = kCubeN;
        nz.dstNzC0Stride = kC0 * kernelArea_;
        nz.dstNzNStride = 1U;
        nz.dstNzMatrixStride = 0U;
        LocalTensor<float> biasC1 = biasC1_.Get<float>();
        LocalTensor<float> biasC2 = biasC2_.Get<float>();
        const DataCopyParams biasIn{1U, static_cast<uint16_t>(kCubeN * sizeof(float) / 32U), 0U,
                                    0U};
        DataCopy(biasC1, biasFloat_[coBlock * kCubeN], biasIn);
        SetFlag<HardEvent::MTE2_MTE1>(biasMte2ToMte1Event_);
        WaitFlag<HardEvent::MTE2_MTE1>(biasMte2ToMte1Event_);
        const DataCopyParams biasToC2{1U, static_cast<uint16_t>(kCubeN * sizeof(float) / 64U), 0U,
                                      0U};
        DataCopy(biasC2, biasC1, biasToC2);
        SetFlag<HardEvent::MTE1_M>(biasMte1ToMEvent_);
        WaitFlag<HardEvent::MTE1_M>(biasMte1ToMEvent_);
        LocalTensor<DataT> firstA1 = a1Queue_.AllocTensor<DataT>();
        DataCopyParams fmapCopy{
            1U, static_cast<uint16_t>(inputBlockElems_ * sizeof(DataT) / 32U), 0U, 0U};
        DataCopy(firstA1, fmap_[(static_cast<uint64_t>(batch) * cinBlocks_) * inputBlockElems_],
                 fmapCopy);
        a1Queue_.EnQue(firstA1);
        LocalTensor<DataT> firstB1 = b1Queue_.AllocTensor<DataT>();
        DataCopy(firstB1, weightK_[static_cast<uint64_t>(coBlock) * cinBlocks_ * weightBlockElems_],
                 nz);
        b1Queue_.EnQue(firstB1);
        const uint32_t tileCount = (segmentLength + kMaxM - 1U) / kMaxM;
        for (uint32_t ciBlock = 0U; ciBlock < cinBlocks_; ++ciBlock) {
            LocalTensor<DataT> a1 = a1Queue_.DeQue<DataT>();
            LocalTensor<DataT> b1 = b1Queue_.DeQue<DataT>();
            if (ciBlock + 1U < cinBlocks_) {
                if (consumeEpochFlags && ciBlock == 3U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeFullInputReady);
                } else if (consumeEpochFlags && ciBlock == 7U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeBfEpoch2Ready);
                } else if (consumeEpochFlags && ciBlock == 11U) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kRuntimeBfEpoch3Ready);
                }
                LocalTensor<DataT> nextA1 = a1Queue_.AllocTensor<DataT>();
                DataCopy(nextA1,
                         fmap_[(static_cast<uint64_t>(batch) * cinBlocks_ + ciBlock + 1U) *
                               inputBlockElems_],
                         fmapCopy);
                a1Queue_.EnQue(nextA1);
                LocalTensor<DataT> nextB1 = b1Queue_.AllocTensor<DataT>();
                DataCopy(nextB1,
                         weightK_[(static_cast<uint64_t>(coBlock) * cinBlocks_ + ciBlock + 1U) *
                                  weightBlockElems_],
                         nz);
                b1Queue_.EnQue(nextB1);
            }
            for (uint32_t kStart = 0U; kStart < kC0 * kernelArea_; kStart += kKPart) {
                const uint32_t kPart =
                    kStart + kKPart < kC0 * kernelArea_ ? kKPart : kC0 * kernelArea_ - kStart;
                LoadData3DParamsV2<DataT> loadB(weightPads, kernelArea_, kC0, kCubeN, kCubeN,
                                                     kPart, 0U, kStart, 1U, 1U, 1U, 1U, 1U, 1U,
                                                     true, false, static_cast<DataT>(0.0f));
                LocalTensor<DataT> producedB2 = b2Queue_.AllocTensor<DataT>();
                LoadData(producedB2, b1, loadB);
                b2Queue_.EnQue(producedB2);
                LocalTensor<DataT> b2 = b2Queue_.DeQue<DataT>();
                const uint32_t preloadCount = tileCount < 2U ? tileCount : 2U;
                for (uint32_t tile = 0U; tile < preloadCount; ++tile) {
                    const uint32_t local = tile * kMaxM;
                    const uint32_t currentM =
                        local + kMaxM <= segmentLength ? kMaxM : segmentLength - local;
                    LocalTensor<DataT> producedA2 = a2Queue_.AllocTensor<DataT>();
                    LoadData3DParamsV2<DataT> loadA(
                        fmapPads, t_->HIn, t_->WIn, kC0, kPart, currentM, kStart,
                        firstSpatial + local, t_->strideW, t_->strideH, t_->KW, t_->KH,
                        t_->dilationW, t_->dilationH, false, false, static_cast<DataT>(0.0f));
                    LoadData(producedA2, a1, loadA);
                    a2Queue_.EnQue(producedA2);
                }
                for (uint32_t tile = 0U; tile < tileCount; ++tile) {
                    const uint32_t local = tile * kMaxM;
                    const uint32_t currentM =
                        local + kMaxM <= segmentLength ? kMaxM : segmentLength - local;
                    LocalTensor<DataT> a2 = a2Queue_.DeQue<DataT>();
                    MmadParams mad;
                    mad.m = currentM;
                    mad.n = kCubeN;
                    mad.k = kPart;
                    const bool firstAccum = ciBlock == 0U && kStart == 0U;
                    mad.cmatrixInitVal = false;
                    mad.cmatrixSource = false;
                    mad.isBias = firstAccum;
                    if (firstAccum) {
                        Mmad(c0[static_cast<uint64_t>(tile) * kMaxM * kCubeN], a2, b2, biasC2, mad);
                    } else {
                        Mmad<float, DataT, DataT>(
                            c0[static_cast<uint64_t>(tile) * kMaxM * kCubeN], a2, b2, mad);
                    }
                    a2Queue_.FreeTensor(a2);
                    if (tile + 2U < tileCount) {
                        const uint32_t refill = (tile + 2U) * kMaxM;
                        const uint32_t refillM =
                            refill + kMaxM <= segmentLength ? kMaxM : segmentLength - refill;
                        LocalTensor<DataT> nextA2 = a2Queue_.AllocTensor<DataT>();
                        LoadData3DParamsV2<DataT> loadA(
                            fmapPads, t_->HIn, t_->WIn, kC0, kPart, refillM, kStart,
                            firstSpatial + refill, t_->strideW, t_->strideH, t_->KW, t_->KH,
                            t_->dilationW, t_->dilationH, false, false,
                            static_cast<DataT>(0.0f));
                        LoadData(nextA2, a1, loadA);
                        a2Queue_.EnQue(nextA2);
                    }
                }
                b2Queue_.FreeTensor(b2);
            }
            a1Queue_.FreeTensor(a1);
            b1Queue_.FreeTensor(b1);
        }
        SetFlag<HardEvent::M_FIX>(mToFixEvent_);
        WaitFlag<HardEvent::M_FIX>(mToFixEvent_);
        const uint64_t cubeBase = (static_cast<uint64_t>(coBlock) * batchSpatial_ +
                                   static_cast<uint64_t>(batch) * spatialOut_ + firstSpatial) *
                                  kCubeN;
        for (uint32_t tile = 0U; tile < tileCount; ++tile) {
            const uint32_t local = tile * kMaxM;
            const uint32_t currentM =
                local + kMaxM <= segmentLength ? kMaxM : segmentLength - local;
            FixpipeParamsV220 fix;
            fix.nSize = kCubeN;
            fix.mSize = currentM;
            fix.srcStride = currentM;
            fix.dstStride = kCubeN;
            fix.ndNum = 1U;
            fix.srcNdStride = 0U;
            fix.dstNdStride = 0U;
            fix.quantPre = QuantMode_t::NoQuant;
            fix.isChannelSplit = true;
            Fixpipe<float, float, CFG_ROW_MAJOR>(
                cube_[cubeBase + static_cast<uint64_t>(local) * kCubeN],
                c0[static_cast<uint64_t>(tile) * kMaxM * kCubeN], fix);
            PipeBarrier<PIPE_FIX>();
        }
    }
    __aicore__ inline void StoreSegment(uint32_t coBlock, uint32_t batch, uint32_t firstSpatial,
                                        uint32_t segmentLength, uint32_t sub) {
        LocalTensor<float> interleaved = vecSrc_.Get<float>();
        LocalTensor<float> planar = vecDst_.Get<float>();
        LocalTensor<DataT> converted = vecSrc_.Get<DataT>();
        const uint32_t fullLength = (segmentLength / kMaxM) * kMaxM;
        const uint32_t split = ((fullLength / 2U) / kMaxM) * kMaxM;
        const uint32_t subBegin = sub == 0U ? 0U : split;
        const uint32_t subEnd = sub == 0U ? split : fullLength;
        const uint32_t fullTileCount = (subEnd - subBegin) / kMaxM;
        if (fullTileCount != 0U) {
            constexpr uint32_t kTileElems = kMaxM * kCubeN;
            const DataCopyParams tileIn{1U, static_cast<uint16_t>(kTileElems * sizeof(float) / 32U),
                                        0U, 0U};
            const uint64_t firstCubeBase =
                (static_cast<uint64_t>(coBlock) * batchSpatial_ +
                 static_cast<uint64_t>(batch) * spatialOut_ + firstSpatial + subBegin) *
                kCubeN;
            DataCopy(interleaved, cube_[firstCubeBase], tileIn);
            SetFlag<HardEvent::MTE2_V>(outputMte2ToVEvent_[0]);
            for (uint32_t tile = 0U; tile < fullTileCount; ++tile) {
                const uint32_t slot = tile & 1U;
                const uint32_t local = subBegin + tile * kMaxM;
                WaitFlag<HardEvent::MTE2_V>(outputMte2ToVEvent_[slot]);
                if (tile + 1U < fullTileCount) {
                    const uint32_t next = tile + 1U;
                    const uint32_t nextSlot = next & 1U;
                    if (next >= 2U) {
                        WaitFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[nextSlot]);
                    }
                    const uint32_t nextLocal = subBegin + next * kMaxM;
                    const uint64_t nextCubeBase =
                        (static_cast<uint64_t>(coBlock) * batchSpatial_ +
                         static_cast<uint64_t>(batch) * spatialOut_ + firstSpatial + nextLocal) *
                        kCubeN;
                    DataCopy(interleaved[nextSlot * kTileElems], cube_[nextCubeBase], tileIn);
                    SetFlag<HardEvent::MTE2_V>(outputMte2ToVEvent_[nextSlot]);
                }
                LocalTensor<float> src = interleaved[slot * kTileElems];
                LocalTensor<float> dst = planar[slot * kTileElems];
                uint64_t srcAddr[kC0];
                uint64_t dstAddr[kC0];
                TransDataTo5HDParams trans;
                trans.repeatTimes = 4U;
                trans.srcRepStride = 1U;
                trans.dstRepStride = kMaxM;
                for (uint32_t coHalf = 0U; coHalf < 2U; ++coHalf) {
                    for (uint32_t group = 0U; group < kMaxM / kC0; ++group) {
                        for (uint32_t i = 0U; i < kC0; ++i) {
                            srcAddr[i] = reinterpret_cast<uint64_t>(
                                src[group * kC0 * kCubeN + i * kCubeN + coHalf * kHalfN]
                                    .GetPhyAddr());
                            dstAddr[i] = reinterpret_cast<uint64_t>(
                                dst[coHalf * kHalfN * kMaxM + group * kC0 + (i / 2U) * kMaxM +
                                    (i % 2U) * 8U]
                                    .GetPhyAddr());
                        }
                        TransDataTo5HD<float>(dstAddr, srcAddr, trans);
                    }
                }
                PipeBarrier<PIPE_V>();
                LocalTensor<DataT> tileOutput = src.ReinterpretCast<DataT>();
                Cast(tileOutput, dst, RoundMode::CAST_RINT, kTileElems);
                SetFlag<HardEvent::V_MTE3>(outputVToMte3Event_[slot]);
                WaitFlag<HardEvent::V_MTE3>(outputVToMte3Event_[slot]);
                const uint64_t outputBase =
                    (static_cast<uint64_t>(batch) * t_->COut + coBlock * kCubeN) * spatialOut_ +
                    firstSpatial + local;
                const DataCopyParams out{
                    static_cast<uint16_t>(kCubeN),
                    static_cast<uint16_t>(kMaxM * sizeof(DataT) / 32U), 0U,
                    static_cast<uint16_t>((spatialOut_ - kMaxM) * sizeof(DataT) / 32U)};
                DataCopy(output_[outputBase], tileOutput, out);
                SetFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[slot]);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[0]);
            if (fullTileCount > 1U) {
                WaitFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[1]);
            }
        }
        if (fullLength < segmentLength) {
            const uint32_t validM = segmentLength - fullLength;
            const uint64_t cubeBase =
                (static_cast<uint64_t>(coBlock) * batchSpatial_ +
                 static_cast<uint64_t>(batch) * spatialOut_ + firstSpatial + fullLength) *
                    kCubeN +
                sub * kHalfN;
            const DataCopyExtParams in{static_cast<uint16_t>(validM), kHalfN * sizeof(float),
                                       kHalfN * sizeof(float), 0U, 0U};
            const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
            DataCopyPad(interleaved, cube_[cubeBase], in, pad);
            SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_);
            LocalTensor<int32_t> off = offsets_.Get<int32_t>();
            ArithProgression(off, static_cast<int32_t>(0),
                             static_cast<int32_t>(kHalfN * sizeof(float)), validM);
            PipeBarrier<PIPE_V>();
            for (uint32_t lane = 0U; lane < kHalfN; ++lane) {
                Gather(planar[lane * validM], interleaved, off.ReinterpretCast<uint32_t>(),
                       lane * sizeof(float), validM);
            }
            PipeBarrier<PIPE_V>();
            Cast(converted, planar, RoundMode::CAST_RINT, kHalfN * validM);
            SetFlag<HardEvent::V_MTE3>(vToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3Event_);
            const uint64_t outputBase =
                (static_cast<uint64_t>(batch) * t_->COut + coBlock * kCubeN + sub * kHalfN) *
                    spatialOut_ +
                firstSpatial + fullLength;
            const DataCopyExtParams out{
                static_cast<uint16_t>(kHalfN), static_cast<uint32_t>(validM * sizeof(DataT)),
                0U, static_cast<uint32_t>((spatialOut_ - validM) * sizeof(DataT)), 0U};
            DataCopyPad(output_[outputBase], converted, out);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void ProcessAiv() {
        const uint32_t logical = GetBlockIdx();
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeToVectorFlag);
        constexpr uint32_t kCinBlocksPerEpoch = 4U;
        const uint32_t epochCount = (cinBlocks_ + kCinBlocksPerEpoch - 1U) / kCinBlocksPerEpoch;
        for (uint32_t epoch = 0U; epoch < epochCount; ++epoch) {
            const uint32_t firstCi = epoch * kCinBlocksPerEpoch;
            const uint32_t ciCount = firstCi + kCinBlocksPerEpoch < cinBlocks_
                                         ? kCinBlocksPerEpoch
                                         : cinBlocks_ - firstCi;
            const uint32_t inputTasks = t_->N * ciCount;
            const uint32_t weightTasks = coutBlocks_ * ciCount;
            const uint32_t biasTasks = epoch == 0U ? coutBlocks_ : 0U;
            for (uint32_t task = logical; task < inputTasks + weightTasks + biasTasks;
                 task += t_->aivWorkers) {
                if (task < inputTasks) {
                    const uint32_t batch = task / ciCount;
                    const uint32_t ci = task - batch * ciCount + firstCi;
                    TransformInputBlock(batch * cinBlocks_ + ci);
                } else if (task < inputTasks + weightTasks) {
                    const uint32_t compact = task - inputTasks;
                    const uint32_t co = compact / ciCount;
                    const uint32_t ci = compact - co * ciCount + firstCi;
                    TransformWeightBlock(co * cinBlocks_ + ci);
                } else {
                    TransformBiasBlock(task - inputTasks - weightTasks);
                }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            if (epoch == 0U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorToCubeFlag);
            } else if (epoch == 1U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeFullInputReady);
            } else if (epoch == 2U) {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeBfEpoch2Ready);
            } else {
                CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kRuntimeBfEpoch3Ready);
            }
        }
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeOutputToVectorFlag);
        const uint32_t parent = Parent();
        const uint32_t groupsPerCo = batchSpatial_ / 16U;
        constexpr uint32_t maxGroups = MaxSegment / 16U;
        const bool pairedOwnership =
            batchSpatial_ == spatialOut_ && t_->blockDim * 2U == coutBlocks_ * 5U &&
            groupsPerCo > 2U * maxGroups - 1U && groupsPerCo <= 3U * maxGroups - 1U;
        if (pairedOwnership) {
            const uint32_t pair = parent / 5U;
            const uint32_t lane = parent - pair * 5U;
            const uint32_t co0 = pair * 2U;
            const uint32_t co1 = co0 + 1U;
            const uint32_t edge = maxGroups - 1U;
            const uint32_t bridge = groupsPerCo - edge - maxGroups;
            const uint32_t sub = GetSubBlockIdx();
            if (lane == 0U) {
                StoreSegment(co0, 0U, 0U, edge * 16U, sub);
            } else if (lane == 1U) {
                StoreSegment(co0, 0U, edge * 16U, maxGroups * 16U, sub);
            } else if (lane == 2U) {
                StoreSegment(co0, 0U, (edge + maxGroups) * 16U, bridge * 16U, sub);
                StoreSegment(co1, 0U, 0U, bridge * 16U, sub);
            } else if (lane == 3U) {
                StoreSegment(co1, 0U, bridge * 16U, maxGroups * 16U, sub);
            } else {
                StoreSegment(co1, 0U, (bridge + maxGroups) * 16U, edge * 16U, sub);
            }
            CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorGatherDoneFlag);
            return;
        }
        const uint64_t total = static_cast<uint64_t>(coutBlocks_) * batchSpatial_;
        const uint64_t groups = total / 16U;
        uint64_t flat = (static_cast<uint64_t>(parent) * groups / t_->blockDim) * 16U;
        const uint64_t end = (static_cast<uint64_t>(parent + 1U) * groups / t_->blockDim) * 16U;
        const uint32_t sub = GetSubBlockIdx();
        while (flat < end) {
            const uint32_t coBlock = flat / batchSpatial_;
            const uint32_t batchOffset = flat - static_cast<uint64_t>(coBlock) * batchSpatial_;
            const uint32_t batch = batchOffset / spatialOut_;
            const uint32_t first = batchOffset - batch * spatialOut_;
            uint32_t count = spatialOut_ - first;
            if (flat + count > end) {
                count = static_cast<uint32_t>(end - flat);
            }
            StoreSegment(coBlock, batch, first, count, sub);
            flat += count;
        }
        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorGatherDoneFlag);
    }
    __aicore__ inline void ProcessAic() {
        const uint32_t parent = GetBlockIdx();
        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeToVectorFlag);
        CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorToCubeFlag);
        const uint32_t groupsPerCo = batchSpatial_ / 16U;
        constexpr uint32_t maxGroups = MaxSegment / 16U;
        const bool pairedOwnership =
            batchSpatial_ == spatialOut_ && t_->blockDim * 2U == coutBlocks_ * 5U &&
            groupsPerCo > 2U * maxGroups - 1U && groupsPerCo <= 3U * maxGroups - 1U;
        if (pairedOwnership) {
            const uint32_t pair = parent / 5U;
            const uint32_t lane = parent - pair * 5U;
            const uint32_t co0 = pair * 2U;
            const uint32_t co1 = co0 + 1U;
            const uint32_t edge = maxGroups - 1U;
            const uint32_t bridge = groupsPerCo - edge - maxGroups;
            if (lane == 0U) {
                ComputeSegment(co0, 0U, 0U, edge * 16U, true);
            } else if (lane == 1U) {
                ComputeSegment(co0, 0U, edge * 16U, maxGroups * 16U, true);
            } else if (lane == 2U) {
                ComputeSegment(co0, 0U, (edge + maxGroups) * 16U, bridge * 16U, true);
                ComputeSegment(co1, 0U, 0U, bridge * 16U, false);
            } else if (lane == 3U) {
                ComputeSegment(co1, 0U, bridge * 16U, maxGroups * 16U, true);
            } else {
                ComputeSegment(co1, 0U, (bridge + maxGroups) * 16U, edge * 16U, true);
            }
            CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeOutputToVectorFlag);
            return;
        }
        const uint64_t total = static_cast<uint64_t>(coutBlocks_) * batchSpatial_;
        const uint64_t groups = total / 16U;
        uint64_t flat = (static_cast<uint64_t>(parent) * groups / t_->blockDim) * 16U;
        const uint64_t end = (static_cast<uint64_t>(parent + 1U) * groups / t_->blockDim) * 16U;
        bool consumeEpochFlags = true;
        while (flat < end) {
            const uint32_t coBlock = flat / batchSpatial_;
            const uint32_t batchOffset = flat - static_cast<uint64_t>(coBlock) * batchSpatial_;
            const uint32_t batch = batchOffset / spatialOut_;
            const uint32_t first = batchOffset - batch * spatialOut_;
            uint32_t count = spatialOut_ - first;
            if (flat + count > end) {
                count = static_cast<uint32_t>(end - flat);
            }
            ComputeSegment(coBlock, batch, first, count, consumeEpochFlags);
            consumeEpochFlags = false;
            flat += count;
        }
        CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeOutputToVectorFlag);
    }
    static constexpr uint32_t kC0 = 16U, kCubeN = 64U, kHalfN = 32U, kMaxM = 32U;
    static constexpr uint32_t kKPart = 400U, kWeightChunkP = 25U;
    static constexpr uint32_t kMaxTiles = (MaxSegment + kMaxM - 1U) / kMaxM;
    static constexpr uint32_t kMaxInputBlockElems = kC0 * MaxSpatial;
    static constexpr uint32_t kMaxWeightBlockElems = kC0 * MaxKernelArea * kCubeN;
    static constexpr uint32_t kVecSrcBytes = kWeightChunkP * kC0 * kCubeN * sizeof(half);
    static constexpr uint32_t kVecDstBytes = kMaxWeightBlockElems * sizeof(half);
    const Conv2DTilingData *t_ = nullptr;
    TPipe *pipe_ = nullptr;
    uint32_t spatialIn_ = 0U, spatialOut_ = 0U, batchSpatial_ = 0U, kernelArea_ = 0U;
    uint32_t cinBlocks_ = 0U, coutBlocks_ = 0U, inputBlockElems_ = 0U, weightBlockElems_ = 0U;
    TQue<QuePosition::A1, 1> a1Queue_;
    TQue<QuePosition::B1, 1> b1Queue_;
    TQue<TPosition::A2, 2> a2Queue_;
    TQue<TPosition::B2, 1> b2Queue_;
    TBuf<TPosition::CO1> c0_;
    TBuf<TPosition::VECCALC> vecSrc_, vecDst_, offsets_;
    TBuf<TPosition::C1> biasC1_;
    TBuf<TPosition::C2> biasC2_;
    TEventID mToFixEvent_, mte2ToVEvent_, vToMte3Event_;
    TEventID outputMte2ToVEvent_[2], outputVToMte3Event_[2], outputMte3ToMte2Event_[2];
    TEventID biasMte2ToMte1Event_, biasMte1ToMEvent_;
    GlobalTensor<DataT> input_, weight_, bias_, output_, fmap_, weightK_;
    GlobalTensor<half> inputBits_, weightBits_, fmapBits_, weightKBits_;
    GlobalTensor<float> biasFloat_, cube_;
};
template <typename InT, typename OutT, bool EnableHF32 = false> class CubeConvIm2Col {
  public:
    using AType = MatmulType<TPosition::GM, CubeFormat::ND, InT>;
    using BType = MatmulType<TPosition::GM, CubeFormat::ND, InT>;
    using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    MatmulImpl<AType, BType, CType, BiasType> matmulObj;
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                GM_ADDR scratch, const Conv2DTilingData *tiling, TPipe *pipe) {
        t_ = tiling;
        pipe_ = pipe;
        const uint64_t inputCount = static_cast<uint64_t>(t_->N) * t_->CIn * t_->HIn * t_->WIn;
        const uint64_t k = static_cast<uint64_t>(t_->CIn) * t_->KH * t_->KW;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(input), inputCount);
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(weight),
                                static_cast<uint64_t>(t_->COut) * k);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT *>(output),
                                static_cast<uint64_t>(t_->N) * t_->COut * t_->HOut * t_->WOut);
        const uint64_t im2colCount = static_cast<uint64_t>(t_->blockDim) * k * t_->cubeTiling.baseN;
        scratch_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(scratch), im2colCount);
        const uint64_t im2colBytes = (im2colCount * sizeof(InT) + 31U) & ~31ULL;
        const uint64_t mBlocks = (t_->COut + t_->cubeTiling.baseM - 1U) / t_->cubeTiling.baseM;
        const uint64_t outputBlockElems =
            (mBlocks * t_->cubeTiling.baseM * t_->cubeTiling.baseN + 7U) & ~7ULL;
        outputScratch_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + im2colBytes),
                                       static_cast<uint64_t>(t_->blockDim) * outputBlockElems);
        if (t_->hasBias != 0U) {
            bias_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(bias), t_->COut);
        }
        if ASCEND_IS_AIC {
            matmulObj.SetSubBlockIdx(0);
            matmulObj.Init(&t_->cubeTiling, pipe_);
            if constexpr (IsSameType<InT, float>::value) {
                matmulObj.SetHF32(EnableHF32, 0);
            }
        }
        if ASCEND_IS_AIV {
            const bool smallPadded3x3 = t_->KH == 3U && t_->KW == 3U && t_->strideH == 1U &&
                                        t_->strideW == 1U && t_->dilationH == 1U &&
                                        t_->dilationW == 1U && t_->HIn <= 16U && t_->WIn <= 16U &&
                                        t_->HOut * t_->WOut <= 256U && t_->HOut + 2U <= 32U &&
                                        t_->WOut + 2U <= 32U && t_->cubeTiling.baseN <= 64U;
            const bool segmentedRowGather =
                t_->WOut >= (IsSameType<InT, float>::value ? 16U : 30U) &&
                t_->cubeTiling.baseN <= 512U &&
                (AlignUp16(static_cast<uint32_t>(t_->cubeTiling.baseN) * t_->strideW) +
                 4U * AlignUp16(static_cast<uint32_t>(t_->cubeTiling.baseN))) *
                        sizeof(InT) <=
                    kSegmentedGatherBufferBytes;
            const bool vectorRows =
                t_->strideW == 1U && t_->WOut <= static_cast<uint32_t>(t_->cubeTiling.baseN) &&
                (IsSameType<InT, float>::value ? t_->WOut % 4U == 0U : t_->WOut % 16U == 0U) &&
                static_cast<uint32_t>(t_->cubeTiling.baseN) % t_->WOut == 0U;
            const uint32_t vectorBufferBytes =
                CalcIm2ColKBatch(static_cast<uint32_t>(t_->cubeTiling.baseN)) *
                AlignUp16(static_cast<uint32_t>(t_->cubeTiling.baseN)) * sizeof(InT);
            const uint32_t im2colBufferBytes =
                smallPadded3x3 ? kSmallIm2ColBufferBytes
                               : (vectorRows ? vectorBufferBytes
                                             : (segmentedRowGather ? kSegmentedGatherBufferBytes
                                                                   : vectorBufferBytes));
            pipe_->InitBuffer(im2colVecBuf_, im2colBufferBytes);
            const uint32_t outputBufferChannels = kStoreChannelBatch;
            pipe_->InitBuffer(outputFloatBuf_,
                              outputBufferChannels *
                                  AlignUp16(static_cast<uint32_t>(t_->cubeTiling.baseN)) *
                                  sizeof(float));
            pipe_->InitBuffer(outputVecBuf_,
                              outputBufferChannels *
                                  AlignUp16(static_cast<uint32_t>(t_->cubeTiling.baseN)) *
                                  sizeof(OutT));
        }
    }
    __aicore__ inline void Process() {
        const uint64_t m = t_->COut;
        const uint64_t n = static_cast<uint64_t>(t_->HOut) * t_->WOut;
        const uint64_t k = static_cast<uint64_t>(t_->CIn) * t_->KH * t_->KW;
        const uint64_t baseM = t_->cubeTiling.baseM;
        const uint64_t baseN = t_->cubeTiling.baseN;
        const uint64_t mBlocks = (m + baseM - 1) / baseM;
        const uint64_t nBlocks = (n + baseN - 1) / baseN;
        const uint64_t totalJobs = static_cast<uint64_t>(t_->N) * nBlocks;
        if ASCEND_IS_AIC {
            matmulObj.DisableBias();
        }
        if ASCEND_IS_AIV {
            if constexpr (!IsSameType<InT, float>::value) {
                if (t_->WOut >= 30U && baseN <= 512U &&
                    (AlignUp16(static_cast<uint32_t>(baseN) * t_->strideW) +
                     4U * AlignUp16(static_cast<uint32_t>(baseN))) *
                            sizeof(InT) <=
                        kSegmentedGatherBufferBytes) {
                    const uint32_t baseN32 = static_cast<uint32_t>(baseN);
                    const uint32_t maxSourceElems = AlignUp16(baseN32 * t_->strideW);
                    const uint32_t offsetHalf = maxSourceElems + 2U * AlignUp16(baseN32);
                    LocalTensor<InT> storage = im2colVecBuf_.Get<InT>();
                    LocalTensor<uint32_t> gatherOffsets =
                        storage[offsetHalf].template ReinterpretCast<uint32_t>();
                    for (uint32_t i = 0U; i < baseN32; ++i) {
                        gatherOffsets.SetValue(i, i * t_->strideW * sizeof(InT));
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        const uint64_t rounds = (totalJobs + t_->blockDim - 1) / t_->blockDim;
        for (uint64_t round = 0; round < rounds; ++round) {
            uint64_t parentBlock = GetBlockIdx();
            if ASCEND_IS_AIV {
                const uint32_t taskRatio = GetTaskRation();
                if (taskRatio != 0) {
                    parentBlock = GetBlockIdx() / taskRatio;
                }
            }
            const uint64_t job = parentBlock + round * t_->blockDim;
            const bool active = job < totalJobs;
            const uint64_t safeJob = active ? job : 0;
            const uint32_t batch = static_cast<uint32_t>(safeJob / nBlocks);
            const uint64_t nIndex = safeJob % nBlocks;
            const uint64_t nOffset = nIndex * baseN;
            const uint64_t curN = nOffset + baseN < n ? baseN : n - nOffset;
            if ASCEND_IS_AIV {
                if (active) {
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeToVectorFlag);
                    BuildIm2ColNd(batch, nOffset, curN, k, baseN,
                                  static_cast<uint32_t>(parentBlock), GetSubBlockIdx());
                    CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorToCubeFlag);
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kCubeOutputToVectorFlag);
                    StoreOutput(batch, nOffset, curN, static_cast<uint32_t>(parentBlock),
                                GetSubBlockIdx(), true);
                    CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kVectorGatherDoneFlag);
                }
            }
            if ASCEND_IS_AIC {
                if (active) {
                    CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeToVectorFlag);
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorToCubeFlag);
                    const uint64_t scratchBase = parentBlock * k * baseN;
                    const uint64_t outputBlockElems = (mBlocks * baseM * baseN + 7U) & ~7ULL;
                    const uint64_t outputScratchBase = parentBlock * outputBlockElems;
                    for (uint64_t mIndex = 0; mIndex < mBlocks; ++mIndex) {
                        const uint64_t mOffset = mIndex * baseM;
                        const uint64_t curM = mOffset + baseM < m ? baseM : m - mOffset;
                        matmulObj.SetOrgShape(m, baseN, k, k, baseN);
                        matmulObj.SetSingleShape(curM, curN, k);
                        matmulObj.SetTensorA(weight_[mOffset * k], false);
                        matmulObj.SetTensorB(scratch_[scratchBase], false);
                        matmulObj.template IterateAll<false>(
                            outputScratch_[outputScratchBase + mIndex * baseM * baseN], 0, false);
                    }
                    CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kCubeOutputToVectorFlag);
                    CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kVectorGatherDoneFlag);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
  private:
    static constexpr uint32_t kSmallIm2ColBufferBytes = 8192U;
    static constexpr uint32_t kSegmentedGatherBufferBytes = 12288U;
    static __aicore__ inline uint32_t AlignUp16(uint32_t value) {
        return (value + 15U) & ~15U;
    }
    static __aicore__ inline uint32_t CalcIm2ColKBatch(uint32_t baseN) {
        const uint32_t alignedBaseN = AlignUp16(baseN);
        constexpr uint32_t kUbBudgetBytes = 188416U;
        const uint32_t outputBytes =
            kStoreChannelBatch * alignedBaseN * (sizeof(float) + sizeof(OutT));
        const uint32_t available = outputBytes < kUbBudgetBytes ? kUbBudgetBytes - outputBytes
                                                                : 32U * alignedBaseN * sizeof(InT);
        uint32_t batch = available / (alignedBaseN * sizeof(InT));
        if (batch > 256U) {
            batch = 256U;
        }
        batch = (batch / 32U) * 32U;
        return batch < 32U ? 32U : batch;
    }
    __aicore__ inline void BuildIm2ColNd(uint32_t batch, uint64_t nOffset, uint64_t curN,
                                         uint64_t k, uint64_t baseN, uint32_t parentBlock,
                                         uint32_t subBlock) {
        if constexpr (!IsSameType<InT, float>::value) {
            const bool smallPadded3x3 = t_->KH == 3U && t_->KW == 3U && t_->strideH == 1U &&
                                        t_->strideW == 1U && t_->dilationH == 1U &&
                                        t_->dilationW == 1U && t_->HIn <= 16U && t_->WIn <= 16U &&
                                        t_->HOut * t_->WOut <= 256U && t_->HOut + 2U <= 32U &&
                                        t_->WOut + 2U <= 32U && baseN <= 64U;
            if (smallPadded3x3) {
                BuildIm2ColSmallPadded3x3(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
                return;
            }
            const bool alignedRowPair = t_->strideW == 1U && (t_->WOut % 8U) == 0U &&
                                        (t_->WOut % 16U) != 0U && baseN == 2U * t_->WOut &&
                                        nOffset % t_->WOut == 0U;
            const bool alignedRowQuad = t_->strideW == 1U && (t_->WOut % 4U) == 0U &&
                                        (t_->WOut % 8U) != 0U && baseN == 4U * t_->WOut &&
                                        nOffset % t_->WOut == 0U;
            if (alignedRowPair) {
                BuildIm2ColAlignedRows<2U>(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
                return;
            }
            if (alignedRowQuad) {
                BuildIm2ColAlignedRows<4U>(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
                return;
            }
            const bool rowVectorEligible = t_->strideW == 1U && t_->WOut <= baseN &&
                                           (t_->WOut % 16U == 0U) && baseN % t_->WOut == 0U &&
                                           nOffset % t_->WOut == 0U;
            if (!rowVectorEligible && t_->WOut >= 30U && baseN <= 512U &&
                (AlignUp16(static_cast<uint32_t>(baseN) * t_->strideW) +
                 4U * AlignUp16(static_cast<uint32_t>(baseN))) *
                        sizeof(InT) <=
                    kSegmentedGatherBufferBytes) {
                BuildIm2ColSegmentedRows(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
                return;
            }
        }
        if constexpr (IsSameType<InT, float>::value) {
            const bool smallPadded3x3 = t_->KH == 3U && t_->KW == 3U && t_->strideH == 1U &&
                                        t_->strideW == 1U && t_->dilationH == 1U &&
                                        t_->dilationW == 1U && t_->HIn <= 16U && t_->WIn <= 16U &&
                                        t_->HOut * t_->WOut <= 256U && t_->HOut + 2U <= 32U &&
                                        t_->WOut + 2U <= 32U && baseN <= 64U;
            if (smallPadded3x3) {
                BuildIm2ColSmallPadded3x3(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
                return;
            }
            const bool rowVectorEligible = t_->strideW == 1U && t_->WOut <= baseN &&
                                           (t_->WOut % 4U == 0U) && baseN % t_->WOut == 0U &&
                                           nOffset % t_->WOut == 0U;
            if (!rowVectorEligible && t_->WOut >= 16U && baseN <= 512U &&
                (AlignUp16(static_cast<uint32_t>(baseN) * t_->strideW) +
                 4U * AlignUp16(static_cast<uint32_t>(baseN))) *
                        sizeof(InT) <=
                    kSegmentedGatherBufferBytes) {
                BuildIm2ColSegmentedRows(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
                return;
            }
        }
        if (t_->KH == 1U && t_->KW == 1U && t_->strideH == 1U && t_->strideW == 1U &&
            t_->padTop == 0U && t_->padLeft == 0U && t_->dilationH == 1U && t_->dilationW == 1U) {
            BuildIm2ColIdentity(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
            return;
        }
        if (t_->strideW == 1U && t_->WOut <= baseN &&
            (t_->WOut % 16U == 0U || (IsSameType<InT, float>::value && t_->WOut % 4U == 0U)) &&
            baseN % t_->WOut == 0U && nOffset % t_->WOut == 0U) {
            BuildIm2ColVector(batch, nOffset, curN, k, baseN, parentBlock, subBlock);
            return;
        }
        const uint64_t scratchBase = static_cast<uint64_t>(parentBlock) * k * baseN;
        const uint64_t inputBatchBase = static_cast<uint64_t>(batch) * t_->CIn * t_->HIn * t_->WIn;
        const uint32_t kernelArea = t_->KH * t_->KW;
        const uint32_t firstHalfK = (static_cast<uint32_t>(k) + 1U) / 2U;
        const uint32_t kBegin = subBlock == 0U ? 0U : firstHalfK;
        const uint32_t kEnd = subBlock == 0U ? firstHalfK : static_cast<uint32_t>(k);
        for (uint32_t kk = kBegin; kk < kEnd; ++kk) {
            for (uint32_t col = 0; col < baseN; ++col) {
                InT value = static_cast<InT>(0.0f);
                if (col < curN) {
                    const uint64_t outputIndex = nOffset + col;
                    const uint32_t ho = static_cast<uint32_t>(outputIndex / t_->WOut);
                    const uint32_t wo =
                        static_cast<uint32_t>(outputIndex - static_cast<uint64_t>(ho) * t_->WOut);
                    const uint32_t ci = kk / kernelArea;
                    const uint32_t kernelIndex = kk - ci * kernelArea;
                    const uint32_t kh = kernelIndex / t_->KW;
                    const uint32_t kw = kernelIndex - kh * t_->KW;
                    const int32_t hi = static_cast<int32_t>(ho * t_->strideH + kh * t_->dilationH) -
                                       static_cast<int32_t>(t_->padTop);
                    const int32_t wi = static_cast<int32_t>(wo * t_->strideW + kw * t_->dilationW) -
                                       static_cast<int32_t>(t_->padLeft);
                    if (hi >= 0 && hi < static_cast<int32_t>(t_->HIn) && wi >= 0 &&
                        wi < static_cast<int32_t>(t_->WIn)) {
                        const uint64_t inputOffset =
                            inputBatchBase +
                            (static_cast<uint64_t>(ci) * t_->HIn + static_cast<uint32_t>(hi)) *
                                t_->WIn +
                            static_cast<uint32_t>(wi);
                        value = input_.GetValue(inputOffset);
                    }
                }
                scratch_.SetValue(scratchBase + static_cast<uint64_t>(kk) * baseN + col, value);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCacheCleanAndInvalid<InT, CacheLine::ENTIRE_DATA_CACHE>(scratch_);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void BuildIm2ColSegmentedRows(uint32_t batch, uint64_t nOffset, uint64_t curN,
                                                    uint64_t k, uint64_t baseN,
                                                    uint32_t parentBlock, uint32_t subBlock) {
        const uint32_t baseN32 = static_cast<uint32_t>(baseN);
        const uint32_t alignedBaseN = AlignUp16(baseN32);
        const uint32_t maxSourceElems = AlignUp16(baseN32 * t_->strideW);
        const uint32_t rowHalf = maxSourceElems + alignedBaseN;
        const uint32_t offsetHalf = maxSourceElems + 2U * alignedBaseN;
        LocalTensor<InT> storage = im2colVecBuf_.Get<InT>();
        LocalTensor<InT> source = storage;
        LocalTensor<InT> gathered = storage[maxSourceElems];
        LocalTensor<InT> assembledRow = storage[rowHalf];
        LocalTensor<uint32_t> gatherOffsets =
            storage[offsetHalf].template ReinterpretCast<uint32_t>();
        if constexpr (IsSameType<InT, float>::value) {
            for (uint32_t i = 0U; i < baseN32; ++i) {
                gatherOffsets.SetValue(i, i * t_->strideW * sizeof(InT));
            }
            PipeBarrier<PIPE_ALL>();
        }
        const uint64_t scratchBase = static_cast<uint64_t>(parentBlock) * k * baseN;
        const uint64_t inputBatchBase = static_cast<uint64_t>(batch) * t_->CIn * t_->HIn * t_->WIn;
        const uint32_t kernelArea = t_->KH * t_->KW;
        const uint32_t firstHalfK = (static_cast<uint32_t>(k) + 1U) / 2U;
        const uint32_t kBegin = subBlock == 0U ? 0U : firstHalfK;
        const uint32_t kEnd = subBlock == 0U ? firstHalfK : static_cast<uint32_t>(k);
        const DataCopyPadExtParams<InT> noPad{false, 0U, 0U, static_cast<InT>(0.0f)};
        const TEventID mte2ToVector = pipe_->AllocEventID<HardEvent::MTE2_V>();
        const TEventID vectorToMte2 = pipe_->AllocEventID<HardEvent::V_MTE2>();
        const TEventID vectorToMte3 = pipe_->AllocEventID<HardEvent::V_MTE3>();
        const TEventID mte3ToVector = pipe_->AllocEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::V_MTE2>(vectorToMte2);
        SetFlag<HardEvent::MTE3_V>(mte3ToVector);
        const uint32_t tileHo = static_cast<uint32_t>(nOffset / t_->WOut);
        const uint32_t tileWo =
            static_cast<uint32_t>(nOffset - static_cast<uint64_t>(tileHo) * t_->WOut);
        const bool singleOutputRow = static_cast<uint32_t>(curN) <= t_->WOut - tileWo;
        for (uint32_t kk = kBegin; kk < kEnd; ++kk) {
            const uint32_t ci = kk / kernelArea;
            const uint32_t kernelIndex = kk - ci * kernelArea;
            const uint32_t kh = kernelIndex / t_->KW;
            const uint32_t kw = kernelIndex - kh * t_->KW;
            const int32_t validWoNumerator = static_cast<int32_t>(t_->WIn) +
                                             static_cast<int32_t>(t_->padLeft) -
                                             static_cast<int32_t>(kw * t_->dilationW);
            const uint32_t globalWoBegin =
                kw * t_->dilationW < t_->padLeft
                    ? (t_->padLeft - kw * t_->dilationW + t_->strideW - 1U) / t_->strideW
                    : 0U;
            uint32_t globalWoEnd =
                validWoNumerator > 0
                    ? static_cast<uint32_t>(
                          (validWoNumerator + static_cast<int32_t>(t_->strideW) - 1) /
                          static_cast<int32_t>(t_->strideW))
                    : 0U;
            globalWoEnd = globalWoEnd < t_->WOut ? globalWoEnd : t_->WOut;
            const int32_t tileHi = static_cast<int32_t>(tileHo * t_->strideH + kh * t_->dilationH) -
                                   static_cast<int32_t>(t_->padTop);
            const bool fullTileValid =
                singleOutputRow && tileHi >= 0 && tileHi < static_cast<int32_t>(t_->HIn) &&
                tileWo >= globalWoBegin && tileWo + static_cast<uint32_t>(curN) <= globalWoEnd;
            if (fullTileValid) {
                const uint32_t firstWi = tileWo * t_->strideW + kw * t_->dilationW - t_->padLeft;
                const uint32_t sourceElems = (static_cast<uint32_t>(curN) - 1U) * t_->strideW + 1U;
                const uint64_t inputOffset =
                    inputBatchBase +
                    (static_cast<uint64_t>(ci) * t_->HIn + static_cast<uint32_t>(tileHi)) *
                        t_->WIn +
                    firstWi;
                const DataCopyExtParams copyIn{1U, sourceElems * static_cast<uint32_t>(sizeof(InT)),
                                               0U, 0U, 0U};
                WaitFlag<HardEvent::V_MTE2>(vectorToMte2);
                DataCopyPad(source, input_[inputOffset], copyIn, noPad);
                SetFlag<HardEvent::MTE2_V>(mte2ToVector);
                WaitFlag<HardEvent::MTE2_V>(mte2ToVector);
                WaitFlag<HardEvent::MTE3_V>(mte3ToVector);
                Gather(gathered, source, gatherOffsets, 0U, static_cast<uint32_t>(curN));
                SetFlag<HardEvent::V_MTE2>(vectorToMte2);
                SetFlag<HardEvent::V_MTE3>(vectorToMte3);
                WaitFlag<HardEvent::V_MTE3>(vectorToMte3);
                const DataCopyExtParams copyOut{
                    1U, static_cast<uint32_t>(curN) * static_cast<uint32_t>(sizeof(InT)), 0U, 0U,
                    0U};
                DataCopyPad(scratch_[scratchBase + static_cast<uint64_t>(kk) * baseN], gathered,
                            copyOut);
                SetFlag<HardEvent::MTE3_V>(mte3ToVector);
                continue;
            }
            WaitFlag<HardEvent::MTE3_V>(mte3ToVector);
            Duplicate(assembledRow, static_cast<InT>(0.0f), alignedBaseN);
            PipeBarrier<PIPE_ALL>();
            uint32_t consumed = 0U;
            while (consumed < static_cast<uint32_t>(curN)) {
                const uint64_t outputIndex = nOffset + consumed;
                const uint32_t ho = static_cast<uint32_t>(outputIndex / t_->WOut);
                const uint32_t wo =
                    static_cast<uint32_t>(outputIndex - static_cast<uint64_t>(ho) * t_->WOut);
                const uint32_t segmentElems =
                    (static_cast<uint32_t>(curN) - consumed < t_->WOut - wo)
                        ? static_cast<uint32_t>(curN) - consumed
                        : t_->WOut - wo;
                const int32_t hi = static_cast<int32_t>(ho * t_->strideH + kh * t_->dilationH) -
                                   static_cast<int32_t>(t_->padTop);
                if (hi >= 0 && hi < static_cast<int32_t>(t_->HIn)) {
                    const uint32_t segmentEnd = wo + segmentElems;
                    const uint32_t validBegin = wo > globalWoBegin ? wo : globalWoBegin;
                    const uint32_t validEnd = segmentEnd < globalWoEnd ? segmentEnd : globalWoEnd;
                    if (validBegin < validEnd) {
                        const uint32_t validElems = validEnd - validBegin;
                        const uint32_t firstWi =
                            validBegin * t_->strideW + kw * t_->dilationW - t_->padLeft;
                        const uint32_t sourceElems = (validElems - 1U) * t_->strideW + 1U;
                        const uint64_t inputOffset =
                            inputBatchBase +
                            (static_cast<uint64_t>(ci) * t_->HIn + static_cast<uint32_t>(hi)) *
                                t_->WIn +
                            firstWi;
                        const DataCopyExtParams copyIn{
                            1U, sourceElems * static_cast<uint32_t>(sizeof(InT)), 0U, 0U, 0U};
                        WaitFlag<HardEvent::V_MTE2>(vectorToMte2);
                        DataCopyPad(source, input_[inputOffset], copyIn, noPad);
                        SetFlag<HardEvent::MTE2_V>(mte2ToVector);
                        WaitFlag<HardEvent::MTE2_V>(mte2ToVector);
                        PipeBarrier<PIPE_ALL>();
                        const uint32_t rowOffset = consumed + validBegin - wo;
                        const uint32_t prefix = (16U - (rowOffset & 15U)) & 15U;
                        const uint32_t prefixElems = prefix < validElems ? prefix : validElems;
                        for (uint32_t i = 0U; i < prefixElems; ++i) {
                            assembledRow.SetValue(rowOffset + i, source.GetValue(i * t_->strideW));
                        }
                        const uint32_t remaining = validElems - prefixElems;
                        const uint32_t vectorElems = remaining & ~15U;
                        if (vectorElems != 0U) {
                            PipeBarrier<PIPE_ALL>();
                            Gather(assembledRow[rowOffset + prefixElems], source, gatherOffsets,
                                   prefixElems * t_->strideW * sizeof(InT), vectorElems);
                            PipeBarrier<PIPE_ALL>();
                        }
                        const uint32_t tailBegin = prefixElems + vectorElems;
                        for (uint32_t i = tailBegin; i < validElems; ++i) {
                            assembledRow.SetValue(rowOffset + i, source.GetValue(i * t_->strideW));
                        }
                        SetFlag<HardEvent::V_MTE2>(vectorToMte2);
                    }
                }
                consumed += segmentElems;
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyExtParams copyRow{1U, baseN32 * static_cast<uint32_t>(sizeof(InT)), 0U,
                                            0U, 0U};
            DataCopyPad(scratch_[scratchBase + static_cast<uint64_t>(kk) * baseN], assembledRow,
                        copyRow);
            SetFlag<HardEvent::MTE3_V>(mte3ToVector);
        }
        WaitFlag<HardEvent::V_MTE2>(vectorToMte2);
        WaitFlag<HardEvent::MTE3_V>(mte3ToVector);
        DataCacheCleanAndInvalid<InT, CacheLine::ENTIRE_DATA_CACHE>(scratch_);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void BuildIm2ColIdentity(uint32_t batch, uint64_t nOffset, uint64_t curN,
                                               uint64_t k, uint64_t baseN, uint32_t parentBlock,
                                               uint32_t subBlock) {
        const uint64_t scratchBase = static_cast<uint64_t>(parentBlock) * k * baseN;
        const uint64_t spatial = static_cast<uint64_t>(t_->HIn) * t_->WIn;
        const uint64_t inputBase = static_cast<uint64_t>(batch) * t_->CIn * spatial + nOffset;
        const uint32_t rowStride = AlignUp16(static_cast<uint32_t>(curN));
        const uint32_t firstHalfK = (static_cast<uint32_t>(k) + 1U) / 2U;
        const uint32_t kBegin = subBlock == 0U ? 0U : firstHalfK;
        const uint32_t kEnd = subBlock == 0U ? firstHalfK : static_cast<uint32_t>(k);
        LocalTensor<InT> tile = im2colVecBuf_.Get<InT>();
        const uint32_t kBatch = CalcIm2ColKBatch(static_cast<uint32_t>(baseN));
        for (uint32_t kkBase = kBegin; kkBase < kEnd; kkBase += kBatch) {
            const uint32_t kkCount = kkBase + kBatch < kEnd ? kBatch : kEnd - kkBase;
            const uint32_t srcStrideBytes =
                static_cast<uint32_t>((spatial - static_cast<uint64_t>(curN)) * sizeof(InT));
            const DataCopyExtParams copyIn{static_cast<uint16_t>(kkCount),
                                           static_cast<uint32_t>(curN * sizeof(InT)),
                                           srcStrideBytes, 0U, 0U};
            const DataCopyPadExtParams<InT> pad{
                true, 0U, static_cast<uint8_t>(rowStride - static_cast<uint32_t>(curN)),
                static_cast<InT>(0.0f)};
            DataCopyPad(tile, input_[inputBase + static_cast<uint64_t>(kkBase) * spatial], copyIn,
                        pad);
            PipeBarrier<PIPE_ALL>();
            const uint32_t dstStrideBytes =
                static_cast<uint32_t>((static_cast<uint64_t>(baseN) - rowStride) * sizeof(InT));
            const DataCopyExtParams copyOut{static_cast<uint16_t>(kkCount),
                                            rowStride * static_cast<uint32_t>(sizeof(InT)), 0U,
                                            dstStrideBytes, 0U};
            DataCopyPad(scratch_[scratchBase + static_cast<uint64_t>(kkBase) * baseN], tile,
                        copyOut);
            PipeBarrier<PIPE_ALL>();
        }
        DataCacheCleanAndInvalid<InT, CacheLine::ENTIRE_DATA_CACHE>(scratch_);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void BuildIm2ColSmallPadded3x3(uint32_t batch, uint64_t nOffset,
                                                     uint64_t curN, uint64_t k, uint64_t baseN,
                                                     uint32_t parentBlock, uint32_t subBlock) {
        constexpr uint32_t kKernelArea = 9U;
        constexpr uint32_t kPlaneCapacity = 1024U;
        constexpr uint32_t kPackedOffset = kPlaneCapacity;
        constexpr uint32_t kPackedCapacity = kKernelArea * 64U;
        constexpr uint32_t kOffsetsHalfOffset = kPackedOffset + kPackedCapacity;
        const uint32_t planeW = (t_->WOut - 1U) * t_->strideW + (t_->KW - 1U) * t_->dilationW + 1U;
        const uint32_t planeH = (t_->HOut - 1U) * t_->strideH + (t_->KH - 1U) * t_->dilationH + 1U;
        const uint32_t rowStride =
            IsSameType<InT, float>::value ? ((planeW + 7U) & ~7U) : AlignUp16(planeW);
        const uint32_t planeElems = planeH * rowStride;
        const uint64_t scratchBase = static_cast<uint64_t>(parentBlock) * k * baseN;
        const uint64_t inputBatchBase = static_cast<uint64_t>(batch) * t_->CIn * t_->HIn * t_->WIn;
        const uint32_t ciMid = (t_->CIn + 1U) / 2U;
        const uint32_t ciBegin = subBlock == 0U ? 0U : ciMid;
        const uint32_t ciEnd = subBlock == 0U ? ciMid : t_->CIn;
        LocalTensor<InT> storage = im2colVecBuf_.Get<InT>();
        LocalTensor<InT> plane = storage;
        LocalTensor<InT> packed = storage[kPackedOffset];
        LocalTensor<uint32_t> offsets =
            storage[kOffsetsHalfOffset].template ReinterpretCast<uint32_t>();
        for (uint32_t kernelIndex = 0U; kernelIndex < kKernelArea; ++kernelIndex) {
            const uint32_t kh = kernelIndex / 3U;
            const uint32_t kw = kernelIndex - kh * 3U;
            for (uint32_t col = 0U; col < static_cast<uint32_t>(curN); ++col) {
                const uint64_t outIndex = nOffset + col;
                const uint32_t ho = static_cast<uint32_t>(outIndex / t_->WOut);
                const uint32_t wo =
                    static_cast<uint32_t>(outIndex - static_cast<uint64_t>(ho) * t_->WOut);
                offsets.SetValue(kernelIndex * static_cast<uint32_t>(baseN) + col,
                                 ((ho * t_->strideH + kh * t_->dilationH) * rowStride +
                                  wo * t_->strideW + kw * t_->dilationW) *
                                     sizeof(InT));
            }
        }
        PipeBarrier<PIPE_ALL>();
        const uint32_t rightPad = rowStride - t_->padLeft - t_->WIn;
        const DataCopyExtParams copyIn{static_cast<uint16_t>(t_->HIn),
                                       t_->WIn * static_cast<uint32_t>(sizeof(InT)), 0U, 0U, 0U};
        const DataCopyPadExtParams<InT> inputPad{true, static_cast<uint8_t>(t_->padLeft),
                                                 static_cast<uint8_t>(rightPad),
                                                 static_cast<InT>(0.0f)};
        const DataCopyExtParams copyOut{
            1U, kKernelArea * static_cast<uint32_t>(baseN) * static_cast<uint32_t>(sizeof(InT)), 0U,
            0U, 0U};
        for (uint32_t ci = ciBegin; ci < ciEnd; ++ci) {
            Duplicate(plane, static_cast<InT>(0.0f), planeElems);
            Duplicate(packed, static_cast<InT>(0.0f), kKernelArea * static_cast<uint32_t>(baseN));
            PipeBarrier<PIPE_ALL>();
            const uint64_t inputOffset =
                inputBatchBase + static_cast<uint64_t>(ci) * t_->HIn * t_->WIn;
            DataCopyPad(plane[t_->padTop * rowStride], input_[inputOffset], copyIn, inputPad);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t kernelIndex = 0U; kernelIndex < kKernelArea; ++kernelIndex) {
                Gather(packed[kernelIndex * static_cast<uint32_t>(baseN)], plane,
                       offsets[kernelIndex * static_cast<uint32_t>(baseN)], 0U,
                       static_cast<uint32_t>(curN));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(scratch_[scratchBase + static_cast<uint64_t>(ci * kKernelArea) * baseN],
                        packed, copyOut);
            PipeBarrier<PIPE_ALL>();
        }
        DataCacheCleanAndInvalid<InT, CacheLine::ENTIRE_DATA_CACHE>(scratch_);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void BuildIm2ColVector(uint32_t batch, uint64_t nOffset, uint64_t curN,
                                             uint64_t k, uint64_t baseN, uint32_t parentBlock,
                                             uint32_t subBlock) {
        const uint64_t scratchBase = static_cast<uint64_t>(parentBlock) * k * baseN;
        const uint64_t inputBatchBase = static_cast<uint64_t>(batch) * t_->CIn * t_->HIn * t_->WIn;
        const uint32_t kernelArea = t_->KH * t_->KW;
        const uint32_t firstHalfK = (static_cast<uint32_t>(k) + 1U) / 2U;
        const uint32_t kBegin = subBlock == 0U ? 0U : firstHalfK;
        const uint32_t kEnd = subBlock == 0U ? firstHalfK : static_cast<uint32_t>(k);
        const uint32_t firstHo = static_cast<uint32_t>(nOffset / t_->WOut);
        const uint32_t rowCount = static_cast<uint32_t>((curN + t_->WOut - 1U) / t_->WOut);
        LocalTensor<InT> tile = im2colVecBuf_.Get<InT>();
        const uint32_t kBatch = CalcIm2ColKBatch(static_cast<uint32_t>(baseN));
        for (uint32_t kkBase = kBegin; kkBase < kEnd; kkBase += kBatch) {
            const uint32_t kkCount = kkBase + kBatch < kEnd ? kBatch : kEnd - kkBase;
            Duplicate(tile, static_cast<InT>(0.0f), kkCount * static_cast<uint32_t>(baseN));
            PipeBarrier<PIPE_ALL>();
            for (uint32_t kkLocal = 0; kkLocal < kkCount; ++kkLocal) {
                const uint32_t kk = kkBase + kkLocal;
                const uint32_t ci = kk / kernelArea;
                const uint32_t kernelIndex = kk - ci * kernelArea;
                const uint32_t kh = kernelIndex / t_->KW;
                const uint32_t kw = kernelIndex - kh * t_->KW;
                const uint64_t tileKOffset = static_cast<uint64_t>(kkLocal) * baseN;
                if (rowCount == 2U && curN == 2U * t_->WOut && t_->strideW == 1U) {
                    const int32_t firstHi = static_cast<int32_t>(firstHo + kh * t_->dilationH) -
                                            static_cast<int32_t>(t_->padTop);
                    const int32_t secondHi = firstHi + static_cast<int32_t>(t_->strideH);
                    if (firstHi >= 0 && secondHi < static_cast<int32_t>(t_->HIn)) {
                        const uint32_t woBegin = kw * t_->dilationW < t_->padLeft
                                                     ? t_->padLeft - kw * t_->dilationW
                                                     : 0U;
                        const uint32_t rightExcess =
                            t_->WOut + kw * t_->dilationW > t_->padLeft + t_->WIn
                                ? t_->WOut + kw * t_->dilationW - t_->padLeft - t_->WIn
                                : 0U;
                        const uint32_t woEnd = t_->WOut - rightExcess;
                        if (woBegin < woEnd) {
                            const uint32_t firstWi = woBegin + kw * t_->dilationW - t_->padLeft;
                            const uint32_t validElems = woEnd - woBegin;
                            const uint64_t inputOffset = inputBatchBase +
                                                         (static_cast<uint64_t>(ci) * t_->HIn +
                                                          static_cast<uint32_t>(firstHi)) *
                                                             t_->WIn +
                                                         firstWi;
                            if (t_->strideH == 1U && woBegin == 0U && woEnd == t_->WOut &&
                                firstWi == 0U) {
                                const DataCopyExtParams copyTwoRows{
                                    1U, 2U * t_->WOut * static_cast<uint32_t>(sizeof(InT)), 0U, 0U,
                                    0U};
                                const DataCopyPadExtParams<InT> noPad{false, 0U, 0U,
                                                                      static_cast<InT>(0.0f)};
                                DataCopyPad(tile[tileKOffset], input_[inputOffset], copyTwoRows,
                                            noPad);
                            } else {
                                const DataCopyExtParams copyTwoRows{
                                    2U, validElems * static_cast<uint32_t>(sizeof(InT)),
                                    (t_->WIn - validElems) * static_cast<uint32_t>(sizeof(InT)), 0U,
                                    0U};
                                const DataCopyPadExtParams<InT> rowPad{
                                    false, static_cast<uint8_t>(woBegin),
                                    static_cast<uint8_t>(t_->WOut - woEnd), static_cast<InT>(0.0f)};
                                DataCopyPad(tile[tileKOffset], input_[inputOffset], copyTwoRows,
                                            rowPad);
                            }
                            continue;
                        }
                    }
                }
                for (uint32_t row = 0; row < rowCount; ++row) {
                    const uint32_t ho = firstHo + row;
                    const uint32_t rowElems =
                        (static_cast<uint64_t>(row + 1U) * t_->WOut <= curN)
                            ? t_->WOut
                            : static_cast<uint32_t>(curN - static_cast<uint64_t>(row) * t_->WOut);
                    const int32_t hi = static_cast<int32_t>(ho * t_->strideH + kh * t_->dilationH) -
                                       static_cast<int32_t>(t_->padTop);
                    if (hi < 0 || hi >= static_cast<int32_t>(t_->HIn)) {
                        continue;
                    }
                    uint32_t woBegin = 0;
                    while (woBegin < rowElems) {
                        const int32_t wi =
                            static_cast<int32_t>(woBegin * t_->strideW + kw * t_->dilationW) -
                            static_cast<int32_t>(t_->padLeft);
                        if (wi >= 0 && wi < static_cast<int32_t>(t_->WIn)) {
                            break;
                        }
                        ++woBegin;
                    }
                    uint32_t woEnd = rowElems;
                    while (woEnd > woBegin) {
                        const uint32_t wo = woEnd - 1U;
                        const int32_t wi =
                            static_cast<int32_t>(wo * t_->strideW + kw * t_->dilationW) -
                            static_cast<int32_t>(t_->padLeft);
                        if (wi >= 0 && wi < static_cast<int32_t>(t_->WIn)) {
                            break;
                        }
                        --woEnd;
                    }
                    if (woBegin == woEnd) {
                        continue;
                    }
                    const int32_t firstWi =
                        static_cast<int32_t>(woBegin * t_->strideW + kw * t_->dilationW) -
                        static_cast<int32_t>(t_->padLeft);
                    const uint32_t validElems = woEnd - woBegin;
                    const uint64_t inputOffset =
                        inputBatchBase +
                        (static_cast<uint64_t>(ci) * t_->HIn + static_cast<uint32_t>(hi)) *
                            t_->WIn +
                        static_cast<uint32_t>(firstWi);
                    const DataCopyExtParams copyInParams{
                        1, validElems * static_cast<uint32_t>(sizeof(InT)), 0, 0, 0};
                    const DataCopyPadExtParams<InT> padParams{
                        false, static_cast<uint8_t>(woBegin),
                        static_cast<uint8_t>(rowElems - woEnd), static_cast<InT>(0.0f)};
                    DataCopyPad(tile[tileKOffset + static_cast<uint64_t>(row) * t_->WOut],
                                input_[inputOffset], copyInParams, padParams);
                }
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyExtParams copyOutParams{
                1, kkCount * static_cast<uint32_t>(baseN * sizeof(InT)), 0, 0, 0};
            DataCopyPad(scratch_[scratchBase + static_cast<uint64_t>(kkBase) * baseN], tile,
                        copyOutParams);
            PipeBarrier<PIPE_ALL>();
        }
    }
    template <uint32_t RowGroup>
    __aicore__ inline void BuildIm2ColAlignedRows(uint32_t batch, uint64_t nOffset, uint64_t curN,
                                                  uint64_t k, uint64_t baseN, uint32_t parentBlock,
                                                  uint32_t subBlock) {
        const uint32_t width = t_->WOut;
        const uint32_t alignedWidth = AlignUp16(width);
        const uint64_t scratchBase = static_cast<uint64_t>(parentBlock) * k * baseN;
        const uint64_t inputBatchBase = static_cast<uint64_t>(batch) * t_->CIn * t_->HIn * t_->WIn;
        const uint32_t kernelArea = t_->KH * t_->KW;
        const uint32_t firstHalfK = (static_cast<uint32_t>(k) + 1U) / 2U;
        const uint32_t kBegin = subBlock == 0U ? 0U : firstHalfK;
        const uint32_t kEnd = subBlock == 0U ? firstHalfK : static_cast<uint32_t>(k);
        const uint32_t firstHo = static_cast<uint32_t>(nOffset / width);
        const uint32_t rowCount =
            curN == baseN ? RowGroup : static_cast<uint32_t>((curN + width - 1U) / width);
        LocalTensor<InT> rows = im2colVecBuf_.Get<InT>();
        for (uint32_t kk = kBegin; kk < kEnd; ++kk) {
            const uint32_t ci = kk / kernelArea;
            const uint32_t kernelIndex = kk - ci * kernelArea;
            const uint32_t kh = kernelIndex / t_->KW;
            const uint32_t kw = kernelIndex - kh * t_->KW;
            for (uint32_t row = 0U; row < rowCount; ++row) {
                const uint32_t ho = firstHo + row;
                const int32_t hi = static_cast<int32_t>(ho * t_->strideH + kh * t_->dilationH) -
                                   static_cast<int32_t>(t_->padTop);
                if (hi < 0 || hi >= static_cast<int32_t>(t_->HIn)) {
                    Duplicate(rows[row * alignedWidth], static_cast<InT>(0.0f), alignedWidth);
                    continue;
                }
                const uint32_t woBegin =
                    kw * t_->dilationW < t_->padLeft ? t_->padLeft - kw * t_->dilationW : 0U;
                const uint32_t rightExcess =
                    width + kw * t_->dilationW > t_->padLeft + t_->WIn
                        ? width + kw * t_->dilationW - t_->padLeft - t_->WIn
                        : 0U;
                const uint32_t woEnd = width - rightExcess;
                if (woBegin >= woEnd) {
                    Duplicate(rows[row * alignedWidth], static_cast<InT>(0.0f), alignedWidth);
                    continue;
                }
                const uint32_t firstWi = woBegin + kw * t_->dilationW - t_->padLeft;
                const uint32_t validElems = woEnd - woBegin;
                const uint64_t inputOffset =
                    inputBatchBase +
                    (static_cast<uint64_t>(ci) * t_->HIn + static_cast<uint32_t>(hi)) * t_->WIn +
                    firstWi;
                const DataCopyExtParams copyIn{1U, validElems * static_cast<uint32_t>(sizeof(InT)),
                                               0U, 0U, 0U};
                const DataCopyPadExtParams<InT> rowPad{true, static_cast<uint8_t>(woBegin),
                                                       static_cast<uint8_t>(alignedWidth - woEnd),
                                                       static_cast<InT>(0.0f)};
                DataCopyPad(rows[row * alignedWidth], input_[inputOffset], copyIn, rowPad);
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyExtParams copyOut{1U, width * static_cast<uint32_t>(sizeof(InT)), 0U, 0U,
                                            0U};
            for (uint32_t row = 0U; row < rowCount; ++row) {
                DataCopyPad(scratch_[scratchBase + static_cast<uint64_t>(kk) * baseN +
                                     static_cast<uint64_t>(row) * width],
                            rows[row * alignedWidth], copyOut);
            }
            if (curN < baseN) {
                const uint32_t tail = static_cast<uint32_t>(baseN - curN);
                Duplicate(rows, static_cast<InT>(0.0f), AlignUp16(tail));
                PipeBarrier<PIPE_ALL>();
                const DataCopyExtParams zeroOut{1U, tail * static_cast<uint32_t>(sizeof(InT)), 0U,
                                                0U, 0U};
                DataCopyPad(scratch_[scratchBase + static_cast<uint64_t>(kk) * baseN + curN], rows,
                            zeroOut);
            }
            PipeBarrier<PIPE_ALL>();
        }
        DataCacheCleanAndInvalid<InT, CacheLine::ENTIRE_DATA_CACHE>(scratch_);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void StoreOutput(uint32_t batch, uint64_t nOffset, uint64_t curN,
                                       uint32_t parentBlock, uint32_t subBlock,
                                       bool finalBlockJob) {
        const uint64_t spatial = static_cast<uint64_t>(t_->HOut) * t_->WOut;
        const bool parallelStore = spatial * sizeof(OutT) >= 32U;
        if (!parallelStore && subBlock != 0U) {
            return;
        }
        const uint64_t baseM = t_->cubeTiling.baseM;
        const uint64_t baseN = t_->cubeTiling.baseN;
        const uint32_t split = (t_->COut + 1U) / 2U;
        const uint32_t coBegin = parallelStore && subBlock != 0U ? split : 0U;
        const uint32_t coEnd = parallelStore && subBlock == 0U ? split : t_->COut;
        const uint64_t batchBase = static_cast<uint64_t>(batch) * t_->COut * spatial;
        const uint64_t mBlocks = (t_->COut + baseM - 1U) / baseM;
        const uint64_t outputBlockElems = (mBlocks * baseM * baseN + 7U) & ~7ULL;
        const uint64_t srcBlockBase = static_cast<uint64_t>(parentBlock) * outputBlockElems;
        LocalTensor<float> outputFloatTile = outputFloatBuf_.Get<float>();
        LocalTensor<OutT> outputTile = outputVecBuf_.Get<OutT>();
        const DataCopyPadExtParams<float> inputPadParams{false, 0U, 0U, 0.0f};
        const uint32_t channelBatch =
            (((curN * sizeof(float)) & 31U) == 0U && ((curN * sizeof(OutT)) & 31U) == 0U &&
             ((spatial * sizeof(OutT)) & 31U) == 0U)
                ? kStoreChannelBatch
                : 1U;
        for (uint32_t co = coBegin; co < coEnd; co += channelBatch) {
            const uint32_t channelCount = co + channelBatch < coEnd ? channelBatch : coEnd - co;
            const uint64_t mIndex = co / baseM;
            const uint64_t mInner = co - mIndex * baseM;
            const uint64_t srcBase = srcBlockBase + mIndex * baseM * baseN + mInner * baseN;
            const uint64_t outputBase = batchBase + static_cast<uint64_t>(co) * spatial + nOffset;
            const DataCopyExtParams copyInParams{
                static_cast<uint16_t>(channelCount), static_cast<uint32_t>(curN * sizeof(float)),
                static_cast<uint32_t>((baseN - curN) * sizeof(float)), 0, 0};
            DataCopyPad(outputFloatTile, outputScratch_[srcBase], copyInParams, inputPadParams);
            PipeBarrier<PIPE_ALL>();
            const uint32_t localRowStride = static_cast<uint32_t>(curN);
            for (uint32_t channel = 0; channel < channelCount; ++channel) {
                const float biasValue =
                    t_->hasBias != 0U ? ToFloat(bias_.GetValue(co + channel)) : 0.0f;
                Adds(outputFloatTile[static_cast<uint64_t>(channel) * localRowStride],
                     outputFloatTile[static_cast<uint64_t>(channel) * localRowStride], biasValue,
                     static_cast<int32_t>(curN));
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyExtParams copyOutParams{
                static_cast<uint16_t>(channelCount), static_cast<uint32_t>(curN * sizeof(OutT)), 0,
                static_cast<uint32_t>((spatial - curN) * sizeof(OutT)), 0};
            if constexpr (IsSameType<OutT, float>::value) {
                DataCopyPad(output_[outputBase], outputFloatTile, copyOutParams);
            } else {
                if constexpr (IsSameType<OutT, bfloat16_t>::value) {
                    Cast(outputTile, outputFloatTile, RoundMode::CAST_ROUND,
                         static_cast<int32_t>(channelCount * curN));
                } else {
                    Cast(outputTile, outputFloatTile, RoundMode::CAST_NONE,
                         static_cast<int32_t>(channelCount * curN));
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(output_[outputBase], outputTile, copyOutParams);
            }
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
    }
    const Conv2DTilingData *t_ = nullptr;
    TPipe *pipe_ = nullptr;
    TBuf<QuePosition::VECCALC> im2colVecBuf_;
    TBuf<QuePosition::VECCALC> outputFloatBuf_;
    TBuf<QuePosition::VECCALC> outputVecBuf_;
    GlobalTensor<InT> input_;
    GlobalTensor<InT> weight_;
    GlobalTensor<InT> bias_;
    GlobalTensor<OutT> output_;
    GlobalTensor<InT> scratch_;
    GlobalTensor<float> outputScratch_;
};
template <typename InT> class PointwiseGemm {
  public:
    using AType = MatmulType<TPosition::GM, CubeFormat::ND, InT>;
    using BType = MatmulType<TPosition::GM, CubeFormat::ND, InT>;
    using CType = MatmulType<TPosition::GM, CubeFormat::ND, InT>;
    using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, InT>;
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                GM_ADDR workspace, const Conv2DTilingData *tiling, TPipe *pipe) {
        t_ = tiling;
        pipe_ = pipe;
        rN = t_->N;
        rCin = t_->CIn;
        rCout = t_->COut;
        rSpatial = t_->HOut * t_->WOut;
        rAlignedSpatial = (rSpatial + 15U) & ~15U;
        rPackOutput = rAlignedSpatial == kPackedStoreSpatial && rSpatial < rAlignedSpatial;
        rPackedSpatial = rN * rAlignedSpatial;
        rAivCores = t_->aivWorkers;
        rCoBlocks = rCout / kCubeM;
        rPackedInputBytes = static_cast<uint64_t>(rCin) * rPackedSpatial * sizeof(InT);
        rScratchBytes = static_cast<uint64_t>(rCout) * rPackedSpatial * sizeof(InT);
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(input),
                               static_cast<uint64_t>(rN) * rCin * rSpatial);
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(weight),
                                static_cast<uint64_t>(rCout) * rCin);
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(bias), rCout);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(output),
                                static_cast<uint64_t>(rN) * rCout * rSpatial);
        packedInput_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(workspace),
                                     static_cast<uint64_t>(rCin) * rPackedSpatial);
        scratch_.SetGlobalBuffer(reinterpret_cast<__gm__ InT *>(workspace + rPackedInputBytes),
                                 static_cast<uint64_t>(rCout) * rPackedSpatial);
        barrierWorkspace_ = workspace + rPackedInputBytes + rScratchBytes;
        barrierWords_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(barrierWorkspace_),
                                      kGroupBarrierBytes / sizeof(uint32_t));
        if ASCEND_IS_AIC {
            matmul_.SetSubBlockIdx(0);
            matmul_.Init(&t_->cubeTiling, pipe_);
        }
        if ASCEND_IS_AIV {
            const uint32_t stageElems = (rN > kHalfChannels ? rN : kHalfChannels) * rAlignedSpatial;
            rStageElems = stageElems;
            pipe_->InitBuffer(outputHalf_, 2U * stageElems * sizeof(InT));
            pipe_->InitBuffer(biasExpanded_, kHalfChannels * rAlignedSpatial * sizeof(float));
            pipe_->InitBuffer(biasInput_, kHalfChannels * sizeof(InT));
            pipe_->InitBuffer(outputCompact_, 2U * kHalfChannels * rSpatial * sizeof(InT));
            for (uint32_t slot = 0U; slot < 2U; ++slot) {
                inputMte2ToMte3Event_[slot] = pipe_->AllocEventID<HardEvent::MTE2_MTE3>();
                inputMte3ToMte2Event_[slot] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
                outputMte2ToVEvent_[slot] = pipe_->AllocEventID<HardEvent::MTE2_V>();
                outputVToMte3Event_[slot] = pipe_->AllocEventID<HardEvent::V_MTE3>();
                outputMte3ToMte2Event_[slot] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
            }
        }
    }
    __aicore__ inline void Process() {
        if ASCEND_IS_AIV {
            ProcessAiv();
        }
        if ASCEND_IS_AIC {
            ProcessAic();
        }
    }
  private:
    __aicore__ inline uint32_t Parent() const {
        if ASCEND_IS_AIV {
            const uint32_t ratio = AscendC::GetTaskRation();
            return ratio == 0U ? 0U : AscendC::GetBlockIdx() / ratio;
        }
        return AscendC::GetBlockIdx();
    }
    __aicore__ inline void ProcessAic() {
        const uint32_t parent = AscendC::GetBlockIdx();
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const uint32_t producer = parent * 2U + sub;
            const uint32_t line = producer * kBarrierCacheLineWords;
            barrierWords_.SetValue(line, 0U);
            barrierWords_.SetValue(line + kBarrierWaitWordOffset, 0U);
            AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(barrierWords_[line]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kPwInputReadyFlag);
        AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kPwWeightReadyFlag);
        matmul_.DisableBias();
        matmul_.SetOrgShape(kCubeM, rPackedSpatial, rCin, rCin, rPackedSpatial);
        matmul_.SetSingleShape(kCubeM, rPackedSpatial, rCin);
        matmul_.SetTensorA(weight_[static_cast<uint64_t>(parent) * kCubeM * rCin], false);
        matmul_.SetTensorB(packedInput_, false);
        matmul_.template IterateAll<false>(
            scratch_[static_cast<uint64_t>(parent) * kCubeM * rPackedSpatial], 0U, false);
        AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kPwCubeReadyFlag);
    }
    __aicore__ inline void ProcessAiv() {
        const uint32_t logical = AscendC::GetBlockIdx();
        const uint32_t parent = Parent();
        const uint32_t sub = AscendC::GetSubBlockIdx();
        const uint32_t coBase = parent * kCubeM + sub * kHalfChannels;
        AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kPwInputReadyFlag);
        TransformInput(logical, 0U, rCin);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GroupBarrier<AscendC::PipeMode::MTE3_MODE> inputBarrier(barrierWorkspace_,
                                                                         rAivCores, rAivCores);
        inputBarrier.Arrive(logical);
        inputBarrier.Wait(logical);
        AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kPwWeightReadyFlag);
        AscendC::LocalTensor<InT> out = outputHalf_.Get<InT>();
        AscendC::LocalTensor<InT> expanded = biasExpanded_.Get<InT>();
        AscendC::LocalTensor<InT> biasHalf = biasInput_.Get<InT>();
        const AscendC::DataCopyParams biasCopy{
            1U, static_cast<uint16_t>(kHalfChannels * sizeof(InT) / 32U), 0U, 0U};
        AscendC::DataCopy<InT>(biasHalf, bias_[coBase], biasCopy);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t lane = 0U; lane < kHalfChannels; ++lane) {
            AscendC::Duplicate(expanded[lane * rAlignedSpatial], biasHalf.GetValue(lane),
                               rAlignedSpatial);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        const AscendC::DataCopyExtParams load{
            static_cast<uint16_t>(kHalfChannels), rSpatial * static_cast<uint32_t>(sizeof(InT)),
            (rPackedSpatial - rSpatial) * static_cast<uint32_t>(sizeof(InT)), 0U, 0U};
        const AscendC::DataCopyPadExtParams<InT> pad{
            true, 0U, static_cast<uint8_t>(rAlignedSpatial - rSpatial), static_cast<InT>(0.0f)};
        const AscendC::DataCopyExtParams store{static_cast<uint16_t>(kHalfChannels),
                                               rSpatial * static_cast<uint32_t>(sizeof(InT)), 0U,
                                               0U, 0U};
        const AscendC::DataCopyExtParams packedStore{
            1U, kHalfChannels * rSpatial * static_cast<uint32_t>(sizeof(InT)), 0U, 0U, 0U};
        AscendC::LocalTensor<InT> compact = outputCompact_.Get<InT>();
        const uint32_t compactStageElems = kHalfChannels * rSpatial;
        AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kPwCubeReadyFlag);
        for (uint32_t batch = 0U; batch < rN; ++batch) {
            const uint32_t slot = batch & 1U;
            if (batch >= 2U) {
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[slot]);
            }
            const uint64_t scratchBase =
                static_cast<uint64_t>(coBase) * rPackedSpatial + batch * rAlignedSpatial;
            const uint64_t outputBase = (static_cast<uint64_t>(batch) * rCout + coBase) * rSpatial;
            AscendC::LocalTensor<InT> slotOut = out[slot * rStageElems];
            AscendC::DataCopyPad(slotOut, scratch_[scratchBase], load, pad);
            AscendC::SetFlag<HardEvent::MTE2_V>(outputMte2ToVEvent_[slot]);
            AscendC::WaitFlag<HardEvent::MTE2_V>(outputMte2ToVEvent_[slot]);
            AscendC::Add(slotOut, slotOut, expanded, kHalfChannels * rAlignedSpatial);
            AscendC::LocalTensor<InT> storeTensor = slotOut;
            if (rPackOutput) {
                AscendC::PipeBarrier<PIPE_V>();
                storeTensor = compact[slot * compactStageElems];
                uint64_t packedCount = 0U;
                AscendC::GatherMask(storeTensor, slotOut, static_cast<uint8_t>(7U), true, rSpatial,
                                    {1U, static_cast<uint16_t>(kHalfChannels),
                                     static_cast<uint16_t>(rAlignedSpatial * sizeof(InT) / 32U),
                                     0U},
                                    packedCount);
            }
            AscendC::SetFlag<HardEvent::V_MTE3>(outputVToMte3Event_[slot]);
            AscendC::WaitFlag<HardEvent::V_MTE3>(outputVToMte3Event_[slot]);
            if (rPackOutput) {
                AscendC::DataCopyPad(output_[outputBase], storeTensor, packedStore);
            } else {
                AscendC::DataCopyPad(output_[outputBase], storeTensor, store);
            }
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[slot]);
        }
        if (rN != 0U) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[(rN - 1U) & 1U]);
        }
        if (rN > 1U) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(outputMte3ToMte2Event_[(rN - 2U) & 1U]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void TransformInput(uint32_t worker, uint32_t beginCi, uint32_t endCi) {
        AscendC::LocalTensor<InT> stage = outputHalf_.Get<InT>();
        const AscendC::DataCopyExtParams load{
            static_cast<uint16_t>(rN), rSpatial * static_cast<uint32_t>(sizeof(InT)),
            (rCin - 1U) * rSpatial * static_cast<uint32_t>(sizeof(InT)), 0U, 0U};
        const AscendC::DataCopyPadExtParams<InT> pad{
            true, 0U, static_cast<uint8_t>(rAlignedSpatial - rSpatial), static_cast<InT>(0.0f)};
        const AscendC::DataCopyParams store{
            1U, static_cast<uint16_t>(rPackedSpatial * sizeof(InT) / 32U), 0U, 0U};
        uint32_t taskSlot = 0U;
        for (uint32_t ci = beginCi + worker; ci < endCi; ci += rAivCores, ++taskSlot) {
            const uint32_t slot = taskSlot & 1U;
            if (taskSlot >= 2U) {
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(inputMte3ToMte2Event_[slot]);
            }
            AscendC::LocalTensor<InT> slotStage = stage[slot * rStageElems];
            AscendC::DataCopyPad(slotStage, input_[ci * rSpatial], load, pad);
            AscendC::SetFlag<HardEvent::MTE2_MTE3>(inputMte2ToMte3Event_[slot]);
            AscendC::WaitFlag<HardEvent::MTE2_MTE3>(inputMte2ToMte3Event_[slot]);
            AscendC::DataCopy<InT>(packedInput_[static_cast<uint64_t>(ci) * rPackedSpatial],
                                   slotStage, store);
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(inputMte3ToMte2Event_[slot]);
        }
        if (taskSlot != 0U) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(inputMte3ToMte2Event_[(taskSlot - 1U) & 1U]);
        }
        if (taskSlot > 1U) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(inputMte3ToMte2Event_[(taskSlot - 2U) & 1U]);
        }
    }
    static constexpr uint32_t kCubeM = 64U;
    static constexpr uint32_t kHalfChannels = kCubeM / 2U;
    static constexpr uint32_t kPackedStoreSpatial = 64U;
    static constexpr uint32_t kBarrierCacheLineBytes = 512U;
    static constexpr uint32_t kBarrierCacheLineWords = kBarrierCacheLineBytes / sizeof(uint32_t);
    static constexpr uint32_t kBarrierWaitWordOffset = 64U / sizeof(uint32_t);
    static constexpr uint32_t kGroupBarrierBytes = 40U * kBarrierCacheLineBytes;
    const Conv2DTilingData *t_ = nullptr;
    TPipe *pipe_ = nullptr;
    uint32_t rN = 0U;
    uint32_t rCin = 0U;
    uint32_t rCout = 0U;
    uint32_t rSpatial = 0U;
    uint32_t rAlignedSpatial = 0U;
    uint32_t rPackedSpatial = 0U;
    uint32_t rAivCores = 1U;
    uint32_t rCoBlocks = 0U;
    uint32_t rStageElems = 0U;
    bool rPackOutput = false;
    uint64_t rPackedInputBytes = 0U;
    uint64_t rScratchBytes = 0U;
    MatmulImpl<AType, BType, CType, BiasType> matmul_;
    TBuf<TPosition::VECCALC> outputHalf_;
    TBuf<TPosition::VECCALC> biasExpanded_;
    TBuf<TPosition::VECCALC> biasInput_;
    TBuf<TPosition::VECCALC> outputCompact_;
    TEventID inputMte2ToMte3Event_[2];
    TEventID inputMte3ToMte2Event_[2];
    TEventID outputMte2ToVEvent_[2];
    TEventID outputVToMte3Event_[2];
    TEventID outputMte3ToMte2Event_[2];
    GlobalTensor<InT> input_, weight_, bias_, output_, packedInput_;
    GlobalTensor<InT> scratch_;
    GlobalTensor<uint32_t> barrierWords_;
    GM_ADDR barrierWorkspace_ = nullptr;
};
class Fp16DilatedK2Load3D {
  public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                GM_ADDR workspace, AscendC::TPipe *pipe,
                                const Conv2DTilingData *tiling) {
        t_ = tiling;
        const uint32_t h = t_->HIn;
        const uint32_t w = t_->WIn;
        const uint32_t spatial = h * w;
        const uint32_t rowAligned = (w + 15U) & ~15U;
        rCin = t_->CIn;
        rCout = t_->COut;
        rCinBlocks = rCin / kC0;
        rCoBlocks = rCout / kCubeN;
        rWeightCount = rCout * rCin * kKernelArea;
        rWeightKCount = rCoBlocks * rCinBlocks * kWeightBlockElems;
        rWeightKBytes = static_cast<uint64_t>(rWeightKCount) * sizeof(half);
        const uint64_t fmapCount = static_cast<uint64_t>(t_->N) * rCinBlocks * h * w * kC0;
        const uint64_t fmapBytes = fmapCount * sizeof(half);
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(input),
                               static_cast<uint64_t>(t_->N) * rCin * spatial);
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight), rWeightCount);
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(bias), rCout);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output),
                                static_cast<uint64_t>(t_->N) * rCout * t_->HOut * t_->WOut);
        fmap_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(workspace), fmapCount);
        weightK_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(workspace + fmapBytes),
                                 rWeightKCount);
        cube_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(workspace + fmapBytes + rWeightKBytes), kCubeCount);
        cubeData_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(workspace + fmapBytes + rWeightKBytes), kCubeCount);
        inputBits_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(input),
                                   static_cast<uint64_t>(t_->N) * rCin * spatial / 4U);
        weightBits_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(weight), rWeightCount / 4U);
        biasBits_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(bias), rCout / 4U);
        if ASCEND_IS_AIC {
            pipe->InitBuffer(a1_, 2U * kMaxPatchElems * sizeof(half));
            pipe->InitBuffer(weightB1_, kCinBlocksMax * kWeightBlockElems * sizeof(half));
            pipe->InitBuffer(a2_, kTileM * kKBlock * sizeof(half));
            pipe->InitBuffer(b2_, kKBlock * kCubeN * sizeof(half));
            pipe->InitBuffer(c0_, kTileM * kCubeN * sizeof(float));
            pipe->InitBuffer(biasB1_, kCubeN * sizeof(half));
            pipe->InitBuffer(biasB2_, kCubeN * sizeof(float));
            mte2ToMte1Event_[0] = pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
            mte2ToMte1Event_[1] = pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        }
        if ASCEND_IS_AIV {
            pipe->InitBuffer(vecSrc_, kC0 * rowAligned * sizeof(half));
            pipe->InitBuffer(vecDst_, kC0 * rowAligned * sizeof(half));
            pipe->InitBuffer(offsets_, kOffsetsBytes);
            pipe->InitBuffer(outFloat_, kCubeTileElems * sizeof(half));
            pipe->InitBuffer(outPlanar_, kHalfChannels * kTileM * sizeof(half));
        }
    }
    __aicore__ inline void Process() {
        if ASCEND_IS_AIV {
            ProcessAiv();
        }
        if ASCEND_IS_AIC {
            ProcessAic();
        }
    }
  private:
    __aicore__ inline uint32_t Parent() const {
        if ASCEND_IS_AIV {
            const uint32_t ratio = AscendC::GetTaskRation();
            return ratio == 0U ? 0U : AscendC::GetBlockIdx() / ratio;
        }
        return AscendC::GetBlockIdx();
    }
    __aicore__ inline void ProcessAiv() {
        const uint32_t logical = AscendC::GetBlockIdx();
        const uint32_t parent = Parent();
        {
            AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kDilatedInputGoFlag);
            const uint32_t inputRowTasks = t_->N * rCinBlocks * t_->HIn;
            const uint32_t weightTasks = rCoBlocks * rCinBlocks;
            for (uint32_t task = logical; task < inputRowTasks + weightTasks; task += kAivCores) {
                if (task < inputRowTasks) {
                    TransformInputRow(task);
                } else {
                    TransformWeightBlock(task - inputRowTasks);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<true>();
            AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kDilatedTransformsReadyFlag);
        }
        StoreTiles(parent, AscendC::GetSubBlockIdx());
    }
    __aicore__ inline void TransformInputRow(uint32_t task) {
        const uint32_t h = t_->HIn;
        const uint32_t w = t_->WIn;
        const uint32_t spatial = h * w;
        const uint32_t rowAligned = (w + 15U) & ~15U;
        const uint32_t rowPlanarElems = kC0 * rowAligned;
        const uint32_t planeBlock = task / h;
        const uint32_t row = task - planeBlock * h;
        const uint32_t n = planeBlock / rCinBlocks;
        const uint32_t ciBlock = planeBlock - n * rCinBlocks;
        AscendC::LocalTensor<half> src = vecSrc_.Get<half>();
        AscendC::LocalTensor<half> dst = vecDst_.Get<half>();
        AscendC::Duplicate(src, static_cast<half>(0.0f), rowPlanarElems);
        AscendC::PipeBarrier<PIPE_ALL>();
        const AscendC::DataCopyExtParams in{1U, static_cast<uint32_t>(w * sizeof(half)), 0U, 0U,
                                            0U};
        const AscendC::DataCopyPadExtParams<half> pad{false, 0U, 0U, static_cast<half>(0.0f)};
        const uint64_t blockBase =
            (static_cast<uint64_t>(n) * rCinBlocks + ciBlock) * kC0 * spatial +
            static_cast<uint64_t>(row) * w;
        for (uint32_t ci = 0U; ci < kC0; ++ci) {
            AscendC::DataCopyPad(src[ci * rowAligned],
                                 input_[blockBase + static_cast<uint64_t>(ci) * spatial], in, pad);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        uint64_t srcAddr[16];
        uint64_t dstAddr[16];
        AscendC::TransDataTo5HDParams trans;
        trans.repeatTimes = rowAligned / 16U;
        trans.srcRepStride = 1;
        trans.dstRepStride = 16;
        for (uint32_t i = 0U; i < kC0; ++i) {
            srcAddr[i] = reinterpret_cast<uint64_t>(src[i * rowAligned].GetPhyAddr());
            dstAddr[i] = reinterpret_cast<uint64_t>(dst[i * kC0].GetPhyAddr());
        }
        AscendC::TransDataTo5HD<half>(dstAddr, srcAddr, trans);
        AscendC::PipeBarrier<PIPE_ALL>();
        const AscendC::DataCopyExtParams out{1U, static_cast<uint32_t>(w * kC0 * sizeof(half)), 0U,
                                             0U, 0U};
        AscendC::DataCopyPad(
            fmap_[((static_cast<uint64_t>(n) * rCinBlocks + ciBlock) * h + row) * w * kC0], dst,
            out);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void TransformWeightBlock(uint32_t task) {
        const uint32_t coBlock = task / rCinBlocks;
        const uint32_t ciBlock = task - coBlock * rCinBlocks;
        AscendC::LocalTensor<half> src = vecSrc_.Get<half>();
        AscendC::LocalTensor<half> dst = vecDst_.Get<half>();
        AscendC::LocalTensor<int32_t> off = offsets_.Get<int32_t>();
        AscendC::DataCopyParams in;
        in.blockCount = kCubeN;
        in.blockLen = kC0 * kKernelArea * sizeof(half) / 32U;
        in.srcStride = (rCin - kC0) * kKernelArea * sizeof(half) / 32U;
        in.dstStride = 0U;
        const uint64_t source =
            (static_cast<uint64_t>(coBlock) * kCubeN * rCin + ciBlock * kC0) * kKernelArea;
        AscendC::DataCopy<half>(src, weight_[source], in);
        for (uint32_t ci = 0U; ci < kC0; ++ci) {
            AscendC::ArithProgression(
                off[ci * kCubeN], static_cast<int32_t>(ci * kKernelArea * sizeof(half)),
                static_cast<int32_t>(kC0 * kKernelArea * sizeof(half)), kCubeN);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t p = 0U; p < kKernelArea; ++p) {
            AscendC::Gather(dst[p * kC0 * kCubeN], src, off.ReinterpretCast<uint32_t>(),
                            p * sizeof(half), kC0 * kCubeN);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyParams out{
            1U, static_cast<uint16_t>(kWeightBlockElems * sizeof(half) / 32U), 0U, 0U};
        const uint64_t destination =
            (static_cast<uint64_t>(coBlock) * rCinBlocks + ciBlock) * kWeightBlockElems;
        AscendC::DataCopy<half>(weightK_[destination], dst, out);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    template <uint32_t CiBlock, bool PrefetchTwo>
    __aicore__ inline void ComputeChannelPanel(
        uint64_t firstFmapBase, uint64_t channelBlockStride,
        const AscendC::DataCopyParams &fmapCopy,
        const AscendC::LoadData3DParamsV2<half> &loadA,
        const AscendC::LocalTensor<half> &weightCache,
        const AscendC::LocalTensor<float> &cubeBias,
        const AscendC::LocalTensor<float> &c0, uint32_t mAligned) {
        static_assert(CiBlock < 2U && (PrefetchTwo || CiBlock == 0U),
                      "Cin panel must fit the existing one/two-panel capacity");
        AscendC::LocalTensor<half> a1All = a1_.Get<half>();
        AscendC::LocalTensor<half> a1 = a1All;
        if constexpr (PrefetchTwo) {
            if constexpr (CiBlock == 0U) {
                AscendC::DataCopy<half>(a1All, fmap_[firstFmapBase], fmapCopy);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1Event_[0]);
                AscendC::DataCopy<half>(a1All[kMaxPatchElems],
                                      fmap_[firstFmapBase + channelBlockStride], fmapCopy);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1Event_[1]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2ToMte1Event_[CiBlock]);
            a1 = a1All[CiBlock * kMaxPatchElems];
        } else {
            AscendC::DataCopy<half>(a1, fmap_[firstFmapBase], fmapCopy);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::LocalTensor<half> a2 = a2_.Get<half>();
        AscendC::LoadData<half>(a2, a1, loadA);
        AscendC::LocalTensor<half> b2 = b2_.Get<half>();
        uint8_t weightPads[AscendC::PAD_SIZE] = {0U, 0U, 0U, 255U};
        AscendC::LoadData3DParamsV2<half> loadB(weightPads, kKernelArea, kC0, kCubeN,
                                             kCubeN, kKBlock, 0U, 0U, 1U, 1U, 1U, 1U, 1U,
                                             1U, true, false, static_cast<half>(0.0f));
        AscendC::LoadData<half>(b2, weightCache[CiBlock * kWeightBlockElems], loadB);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::MmadParams mad;
        mad.m = mAligned;
        mad.n = kCubeN;
        mad.k = kKBlock;
        mad.cmatrixInitVal = false;
        mad.cmatrixSource = false;
        mad.isBias = CiBlock == 0U;
        if constexpr (CiBlock == 0U) {
            AscendC::Mmad(c0, a2, b2, cubeBias, mad);
        } else {
            AscendC::Mmad<float, half, half>(c0, a2, b2, mad);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ProcessAic() {
        const uint32_t parent = AscendC::GetBlockIdx();
        const uint32_t h = t_->HIn;
        const uint32_t w = t_->WIn;
        const uint32_t widthTiles = (w + kTileM - 1U) / kTileM;
        const uint32_t spatialTasks = h * widthTiles;
        const uint32_t tasks = t_->N * rCoBlocks * spatialTasks;
        {
            AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kDilatedInputGoFlag);
            AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kDilatedTransformsReadyFlag);
        }
        AscendC::LocalTensor<half> weightCache = weightB1_.Get<half>();
        AscendC::LocalTensor<half> biasInput = biasB1_.Get<half>();
        AscendC::LocalTensor<float> cubeBias = biasB2_.Get<float>();
        AscendC::DataCopyParams biasIn{1U, static_cast<uint16_t>(kCubeN * sizeof(half) / 32U), 0U,
                                       0U};
        AscendC::DataCopy<half>(biasInput, bias_, biasIn);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyParams biasToC2{1U, static_cast<uint16_t>(kCubeN * sizeof(float) / 64U),
                                         0U, 0U};
        AscendC::DataCopy(cubeBias, biasInput, biasToC2);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Nd2NzParams nz;
        nz.ndNum = 1U;
        nz.nValue = kKBlock;
        nz.dValue = kCubeN;
        nz.srcNdMatrixStride = 0U;
        nz.srcDValue = kCubeN;
        nz.dstNzC0Stride = kKBlock;
        nz.dstNzNStride = 1U;
        nz.dstNzMatrixStride = 0U;
        for (uint32_t ciBlock = 0U; ciBlock < rCinBlocks; ++ciBlock) {
            AscendC::DataCopy<half>(weightCache[ciBlock * kWeightBlockElems],
                                    weightK_[ciBlock * kWeightBlockElems], nz);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        uint32_t loadedCoBlock = 0U;
        for (uint32_t slot = 0U;; ++slot) {
            const uint32_t task = parent + slot * kAicCores;
            if (task >= tasks)
                break;
            const uint32_t n = task / (rCoBlocks * spatialTasks);
            const uint32_t nTask = task - n * rCoBlocks * spatialTasks;
            const uint32_t coBlock = nTask / spatialTasks;
            const uint32_t spatialTask = nTask - coBlock * spatialTasks;
            const uint32_t row = spatialTask / widthTiles;
            const uint32_t xTile = spatialTask - row * widthTiles;
            if (coBlock != loadedCoBlock) {
                AscendC::DataCopy<half>(biasInput, bias_[coBlock * kCubeN], biasIn);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(cubeBias, biasInput, biasToC2);
                for (uint32_t ciBlock = 0U; ciBlock < rCinBlocks; ++ciBlock) {
                    AscendC::DataCopy<half>(
                        weightCache[ciBlock * kWeightBlockElems],
                        weightK_[(coBlock * rCinBlocks + ciBlock) * kWeightBlockElems], nz);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                loadedCoBlock = coBlock;
            }
            const uint32_t x = xTile * kTileM;
            const uint32_t curM = x + kTileM < w ? kTileM : w - x;
            const uint32_t mAligned = (curM + 15U) & ~15U;
            const uint32_t padLeft = x == 0U ? 1U : 0U;
            const uint32_t padRight = x + curM == w ? 1U : 0U;
            const uint32_t patchX = x == 0U ? 0U : x - 1U;
            const uint32_t patchW = curM + 2U - padLeft - padRight;
            const uint32_t padTop = row == 0U ? 1U : 0U;
            const uint32_t padBottom = row + 1U == h ? 1U : 0U;
            const uint32_t patchY = row == 0U ? 0U : row - 1U;
            const uint32_t patchH = 3U - padTop - padBottom;
            uint8_t fmapPads[AscendC::PAD_SIZE] = {
                static_cast<uint8_t>(padLeft), static_cast<uint8_t>(padRight),
                static_cast<uint8_t>(padTop), static_cast<uint8_t>(padBottom)};
            AscendC::SetFmatrix(patchH, patchW, fmapPads, AscendC::FmatrixMode::FMATRIX_LEFT);
            AscendC::SetLoadDataPaddingValue<half>(static_cast<half>(0.0f));
            AscendC::LocalTensor<float> c0 = c0_.Get<float>();
            AscendC::DataCopyParams fmapCopy;
            fmapCopy.blockCount = static_cast<uint16_t>(patchH);
            fmapCopy.blockLen = static_cast<uint16_t>(patchW);
            fmapCopy.srcStride = static_cast<uint16_t>(w - patchW);
            fmapCopy.dstStride = 0U;
            const uint64_t firstFmapBase =
                (static_cast<uint64_t>(n) * rCinBlocks * h + patchY) * w * kC0 +
                patchX * kC0;
            const uint64_t channelBlockStride = static_cast<uint64_t>(h) * w * kC0;
            AscendC::LoadData3DParamsV2<half> loadA(fmapPads, patchH, patchW, kC0, kKBlock,
                                                 mAligned, 0U, 0U, 1U, 1U, 2U, 2U, 2U, 2U,
                                                 false, false, static_cast<half>(0.0f));
            if (rCinBlocks == 2U) {
                ComputeChannelPanel<0U, true>(firstFmapBase, channelBlockStride, fmapCopy,
                                             loadA, weightCache, cubeBias, c0, mAligned);
                ComputeChannelPanel<1U, true>(firstFmapBase, channelBlockStride, fmapCopy,
                                             loadA, weightCache, cubeBias, c0, mAligned);
            } else {
                ComputeChannelPanel<0U, false>(firstFmapBase, channelBlockStride, fmapCopy,
                                              loadA, weightCache, cubeBias, c0, mAligned);
            }
            if (slot >= 2U) {
                if ((slot & 1U) == 0U) {
                    AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kDilatedOutputDoneFlag0);
                } else {
                    AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_M>(kDilatedOutputDoneFlag1);
                }
            }
            AscendC::FixpipeParamsV220 fix;
            fix.nSize = kCubeN;
            fix.mSize = curM;
            fix.srcStride = mAligned;
            fix.dstStride = kCubeN;
            fix.ndNum = 1U;
            fix.srcNdStride = 0U;
            fix.dstNdStride = 0U;
            fix.quantPre = QuantMode_t::F322F16;
            fix.isChannelSplit = false;
            const uint32_t cubeSlot = (parent * 2U + (slot & 1U)) * kCubeTileElems;
            AscendC::Fixpipe<half, float, AscendC::CFG_ROW_MAJOR>(cubeData_[cubeSlot], c0, fix);
            AscendC::PipeBarrier<PIPE_FIX>();
            if ((slot & 1U) == 0U) {
                AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kDilatedCubeReadyFlag0);
            } else {
                AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_FIX>(kDilatedCubeReadyFlag1);
            }
        }
    }
    __aicore__ inline void StoreTiles(uint32_t parent, uint32_t sub) {
        const uint32_t h = t_->HOut;
        const uint32_t w = t_->WOut;
        const uint32_t spatial = h * w;
        const uint32_t widthTiles = (w + kTileM - 1U) / kTileM;
        const uint32_t spatialTasks = h * widthTiles;
        const uint32_t tasks = t_->N * rCoBlocks * spatialTasks;
        AscendC::LocalTensor<half> src = outFloat_.Get<half>();
        AscendC::LocalTensor<half> planar = outPlanar_.Get<half>();
        AscendC::LocalTensor<int32_t> off = offsets_.Get<int32_t>();
        AscendC::ArithProgression(off, static_cast<int32_t>(0),
                                  static_cast<int32_t>(kCubeN * sizeof(half)), kTileM);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t slot = 0U;; ++slot) {
            const uint32_t task = parent + slot * kAicCores;
            if (task >= tasks)
                break;
            if ((slot & 1U) == 0U) {
                AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kDilatedCubeReadyFlag0);
            } else {
                AscendC::CrossCoreWaitFlag<kSyncModeLocalPair, PIPE_MTE2>(kDilatedCubeReadyFlag1);
            }
            const uint32_t n = task / (rCoBlocks * spatialTasks);
            const uint32_t nTask = task - n * rCoBlocks * spatialTasks;
            const uint32_t coBlock = nTask / spatialTasks;
            const uint32_t spatialTask = nTask - coBlock * spatialTasks;
            const uint32_t row = spatialTask / widthTiles;
            const uint32_t xTile = spatialTask - row * widthTiles;
            const uint32_t x = xTile * kTileM;
            const uint32_t curM = x + kTileM < w ? kTileM : w - x;
            const uint32_t cubeSlot = (parent * 2U + (slot & 1U)) * kCubeTileElems;
            const uint32_t blockM = (curM + 15U) & ~15U;
            const AscendC::DataCopyExtParams in{
                1U, static_cast<uint32_t>(blockM * kCubeN * sizeof(half)), 0U, 0U, 0U};
            const AscendC::DataCopyPadExtParams<half> inPad{false, 0U, 0U, static_cast<half>(0.0f)};
            AscendC::DataCopyPad(src, cubeData_[cubeSlot], in, inPad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::TransDataTo5HDParams trans;
            trans.repeatTimes = static_cast<uint16_t>(blockM / 16U);
            trans.dstRepStride = 1U;
            trans.srcRepStride = static_cast<uint16_t>(16U * kCubeN * sizeof(half) / 32U);
            for (uint32_t group = 0U; group < kHalfChannels / kC0; ++group) {
                uint64_t srcAddr[kC0];
                uint64_t dstAddr[kC0];
                for (uint32_t i = 0U; i < kC0; ++i) {
                    srcAddr[i] = reinterpret_cast<uint64_t>(
                        src[i * kCubeN + sub * kHalfChannels + group * kC0].GetPhyAddr());
                    dstAddr[i] = reinterpret_cast<uint64_t>(
                        planar[(group * kC0 + i) * kTileM].GetPhyAddr());
                }
                AscendC::TransDataTo5HD<half>(dstAddr, srcAddr, trans);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            const AscendC::DataCopyExtParams copyOut{1U, static_cast<uint32_t>(curM * sizeof(half)),
                                                     0U, 0U, 0U};
            for (uint32_t lane = 0U; lane < kHalfChannels; ++lane) {
                const uint32_t co = coBlock * kCubeN + sub * kHalfChannels + lane;
                const uint64_t laneDst = (static_cast<uint64_t>(n) * rCout + co) * spatial +
                                         static_cast<uint64_t>(row) * w + x;
                AscendC::DataCopyPad(output_[laneDst], planar[lane * kTileM], copyOut);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            if ((slot & 1U) == 0U) {
                AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kDilatedOutputDoneFlag0);
            } else {
                AscendC::CrossCoreSetFlag<kSyncModeLocalPair, PIPE_MTE3>(kDilatedOutputDoneFlag1);
            }
        }
    }
    static constexpr uint32_t kCinBlocksMax = 2U;
    static constexpr uint32_t kC0 = 16U, kCubeN = 32U, kKernelArea = 4U;
    static constexpr uint32_t kKBlock = kC0 * kKernelArea;
    static constexpr uint32_t kTileM = 512U;
    static constexpr uint32_t kAicCores = 20U, kAivCores = 40U;
    static constexpr uint32_t kWeightBlockElems = kKBlock * kCubeN;
    static constexpr uint32_t kWeightOffsetCount = kC0 * kCubeN;
    static constexpr uint32_t kOffsetsBytes = kTileM * sizeof(uint32_t) + 256U;
    static constexpr uint32_t kMaxPatchElems = 3U * 514U * kC0;
    static constexpr uint32_t kCubeTileElems = kTileM * kCubeN;
    static constexpr uint32_t kHalfChannels = 16U;
    static constexpr uint32_t kCubeCount = kAicCores * 2U * kCubeTileElems;
    AscendC::TBuf<AscendC::TPosition::A1> a1_, weightB1_;
    AscendC::TBuf<AscendC::TPosition::A2> a2_;
    AscendC::TBuf<AscendC::TPosition::B2> b2_;
    AscendC::TBuf<AscendC::TPosition::CO1> c0_;
    AscendC::TBuf<AscendC::TPosition::C1> biasB1_;
    AscendC::TBuf<AscendC::TPosition::C2> biasB2_;
    TEventID mte2ToMte1Event_[2];
    AscendC::TBuf<AscendC::TPosition::VECCALC> vecSrc_, vecDst_, offsets_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outFloat_, outPlanar_, outHalf_;
    AscendC::GlobalTensor<half> input_, weight_, bias_, output_;
    AscendC::GlobalTensor<half> fmap_, weightK_, cubeData_;
    AscendC::GlobalTensor<float> cube_;
    AscendC::GlobalTensor<uint64_t> inputBits_, weightBits_, biasBits_;
    uint32_t rCin = 0U, rCout = 0U, rCinBlocks = 0U, rCoBlocks = 0U, rWeightCount = 0U,
             rWeightKCount = 0U;
    uint64_t rWeightKBytes = 0U;
    const Conv2DTilingData *t_ = nullptr;
};
class Fp16LowOutputParallel {
  public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                GM_ADDR workspace, const Conv2DTilingData *tiling, TPipe *pipe) {
        t_ = tiling;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(input),
                               static_cast<uint64_t>(t_->CIn) * t_->HIn * t_->WIn);
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight),
                                static_cast<uint64_t>(t_->COut) * t_->CIn * t_->KH * t_->KW);
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(bias), t_->COut);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output),
                                static_cast<uint64_t>(t_->N) * t_->COut * t_->HOut * t_->WOut);
        sync_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspace),
                              kReductionGroupsMinusOne * kSyncGroupElems);
        partial_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + kSyncBytes),
                                 kPartialCapacity);
        pipe->InitBuffer(raw_, kRawCapacity * sizeof(half));
        pipe->InitBuffer(values_, kMaxKernelWidth * kTile * sizeof(half));
        pipe->InitBuffer(valuesFloat_, kMaxKernelWidth * kTile * sizeof(float));
        pipe->InitBuffer(accum_, kMaxOutputChannels * kTile * sizeof(float));
        pipe->InitBuffer(weightsHalf_, kWeightStorage * sizeof(half));
        pipe->InitBuffer(weightsFloat_, kWeightStorage * sizeof(float));
        pipe->InitBuffer(outputHalf_, kTile * sizeof(half));
        pipe->InitBuffer(biasHalf_, 16U * sizeof(half));
        pipe->InitBuffer(syncLocal_, kSyncWordsPerCore * sizeof(int32_t));
        pipe->InitBuffer(gatherOffsets_, kMaxKernelWidth * kTile * sizeof(uint32_t));
    }
    __aicore__ inline void Process() {
        const uint32_t spatialBlocks = (t_->WOut + kTile - 1U) / kTile;
        const uint32_t tileCount = t_->N * t_->HOut * spatialBlocks;
        const uint32_t workers = kReductionGroups * tileCount;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) {
            return;
        }
        const uint32_t group = worker / tileCount;
        const uint32_t tileTask = worker - group * tileCount;
        const uint32_t outputPlane = tileTask / spatialBlocks;
        const uint32_t spatial = tileTask - outputPlane * spatialBlocks;
        const uint32_t n = outputPlane / t_->HOut;
        const uint32_t ho = outputPlane - n * t_->HOut;
        LocalTensor<int32_t> syncLocal = syncLocal_.Get<int32_t>();
        if (group != 0U) {
            Duplicate(syncLocal, static_cast<int32_t>(0), kSyncWordsPerCore);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy<int32_t>(sync_[(group - 1U) * kSyncGroupElems + tileTask * kSyncWordsPerCore],
                              syncLocal, kSyncWordsPerCore);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        const uint32_t channelsPerGroup = t_->CIn / kReductionGroups;
        const uint32_t globalCiBegin = group * channelsPerGroup;
        const uint32_t start = spatial * kTile;
        const uint32_t count = start + kTile <= t_->WOut ? kTile : t_->WOut - start;
        const uint32_t kernelArea = t_->KH * t_->KW;
        const uint32_t weightElems = channelsPerGroup * kernelArea;
        const uint32_t channelStride = t_->HIn * t_->WIn;
        LocalTensor<half> rawCache = raw_.Get<half>();
        LocalTensor<half> vals = values_.Get<half>();
        LocalTensor<float> valsF = valuesFloat_.Get<float>();
        LocalTensor<float> accAll = accum_.Get<float>();
        LocalTensor<float> acc0 = accAll;
        LocalTensor<float> acc1 = accAll[kTile];
        LocalTensor<half> weightsH = weightsHalf_.Get<half>();
        LocalTensor<float> weightsF = weightsFloat_.Get<float>();
        LocalTensor<half> out = outputHalf_.Get<half>();
        LocalTensor<half> biasH = biasHalf_.Get<half>();
        LocalTensor<int32_t> offsetsI = gatherOffsets_.Get<int32_t>();
        LocalTensor<uint32_t> offsets = gatherOffsets_.Get<uint32_t>();
        const uint64_t weightBase0 = static_cast<uint64_t>(globalCiBegin) * kernelArea;
        const DataCopyExtParams weightCopy{1U, static_cast<uint32_t>(weightElems * sizeof(half)),
                                           0U, 0U, 0U};
        const DataCopyPadExtParams<half> noWeightPad{false, 0U, 0U, static_cast<half>(0.0f)};
        DataCopyPad(weightsH, weight_[weightBase0], weightCopy, noWeightPad);
        if (t_->COut > 1U) {
            const uint64_t weightBase1 =
                static_cast<uint64_t>(t_->CIn + globalCiBegin) * kernelArea;
            DataCopyPad(weightsH[kWeightStride], weight_[weightBase1], weightCopy, noWeightPad);
        }
        if (group == 0U) {
            const DataCopyExtParams biasCopy{1U, static_cast<uint32_t>(t_->COut * sizeof(half)), 0U,
                                             0U, 0U};
            const DataCopyPadExtParams<half> biasPad{true, 0U, static_cast<uint8_t>(16U - t_->COut),
                                                     static_cast<half>(0.0f)};
            DataCopyPad(biasH, bias_, biasCopy, biasPad);
        }
        SetFlag<HardEvent::MTE2_V>(0);
        const int32_t first =
            static_cast<int32_t>(start * t_->strideW) - static_cast<int32_t>(t_->padLeft);
        const int32_t last = static_cast<int32_t>((start + count - 1U) * t_->strideW +
                                                  (t_->KW - 1U) * t_->dilationW) -
                             static_cast<int32_t>(t_->padLeft);
        const uint32_t wiLoadStart = first < 0 ? 0U : static_cast<uint32_t>(first);
        const uint32_t wiLoadEnd =
            last >= static_cast<int32_t>(t_->WIn) ? t_->WIn - 1U : static_cast<uint32_t>(last);
        const uint32_t curWi = wiLoadEnd - wiLoadStart + 1U;
        const uint32_t left = first < 0 ? static_cast<uint32_t>(-first) : 0U;
        const uint32_t requiredWidth =
            (count - 1U) * t_->strideW + (t_->KW - 1U) * t_->dilationW + 1U;
        const uint32_t rawStride = (requiredWidth + 15U) & ~15U;
        const uint32_t right = rawStride - left - curWi;
        for (uint32_t kw = 0U; kw < t_->KW; ++kw) {
            ArithProgression(offsetsI[kw * kTile],
                             static_cast<int32_t>(kw * t_->dilationW * sizeof(half)),
                             static_cast<int32_t>(t_->strideW * sizeof(half)), count);
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(weightsF, weightsH, RoundMode::CAST_NONE, weightElems);
        if (t_->COut > 1U) {
            Cast(weightsF[kWeightStride], weightsH[kWeightStride], RoundMode::CAST_NONE,
                 weightElems);
        }
        Duplicate(acc0, 0.0f, kTile);
        if (t_->COut > 1U) {
            Duplicate(acc1, 0.0f, kTile);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t payloadBytes = curWi * sizeof(half);
        const uint32_t paddedBlockBytes =
            ((left + right) * sizeof(half) + payloadBytes + 31U) / 32U * 32U;
        const DataCopyExtParams inputCopy{
            static_cast<uint16_t>(channelsPerGroup), payloadBytes,
            static_cast<uint32_t>(channelStride * sizeof(half) - payloadBytes),
            static_cast<uint32_t>((rawStride * sizeof(half) - paddedBlockBytes) / 32U), 0U};
        const DataCopyPadExtParams<half> inputPad{
            true, static_cast<uint8_t>(left), static_cast<uint8_t>(right), static_cast<half>(0.0f)};
        for (uint32_t kh = 0U; kh < t_->KH; ++kh) {
            const int32_t inputRow = static_cast<int32_t>(ho * t_->strideH + kh * t_->dilationH) -
                                     static_cast<int32_t>(t_->padTop);
            if (inputRow < 0 || inputRow >= static_cast<int32_t>(t_->HIn)) {
                continue;
            }
            const uint64_t source =
                (static_cast<uint64_t>(n) * t_->CIn + globalCiBegin) * channelStride +
                static_cast<uint32_t>(inputRow) * t_->WIn + wiLoadStart;
            DataCopyPad(rawCache, input_[source], inputCopy, inputPad);
            SetFlag<HardEvent::MTE2_V>(1);
            WaitFlag<HardEvent::MTE2_V>(1);
#pragma unroll 4
            for (uint32_t localCi = 0U; localCi < channelsPerGroup; ++localCi) {
                LocalTensor<half> channel = rawCache[localCi * rawStride];
                for (uint32_t kw = 0U; kw < t_->KW; ++kw) {
                    Gather(vals[kw * kTile], channel, offsets[kw * kTile], 0U, count);
                }
                PipeBarrier<PIPE_V>();
                Cast(valsF, vals, RoundMode::CAST_NONE, t_->KW * kTile);
                for (uint32_t kw = 0U; kw < t_->KW; ++kw) {
                    const uint32_t wi = localCi * kernelArea + kh * t_->KW + kw;
                    Axpy(acc0, valsF[kw * kTile], weightsF.GetValue(wi), count);
                    if (t_->COut > 1U) {
                        Axpy(acc1, valsF[kw * kTile], weightsF.GetValue(kWeightStride + wi), count);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE2>(2);
            WaitFlag<HardEvent::V_MTE2>(2);
        }
        const uint32_t outputSpan = t_->COut * kTile;
        const DataCopyParams partialCopy{
            1U, static_cast<uint16_t>(outputSpan * sizeof(float) / 32U), 0U, 0U};
        if (group != 0U) {
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            const uint32_t slot = tileTask * kReductionGroupsMinusOne + group - 1U;
            DataCopy<float>(partial_[slot * outputSpan], accAll, partialCopy);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            IBSet<true>(sync_[(group - 1U) * kSyncGroupElems], syncLocal,
                        static_cast<int32_t>(tileTask), 0);
            return;
        }
        for (uint32_t producer = 0U; producer < kReductionGroupsMinusOne; ++producer) {
            IBWait<true>(sync_[producer * kSyncGroupElems], syncLocal,
                         static_cast<int32_t>(tileTask), 0);
        }
        LocalTensor<float> otherAll = rawCache.ReinterpretCast<float>();
        const uint32_t firstSlot = tileTask * kReductionGroupsMinusOne;
        const DataCopyParams mergedPartialCopy{
            1U, static_cast<uint16_t>(kReductionGroupsMinusOne * outputSpan * sizeof(float) / 32U),
            0U, 0U};
        DataCopy<float>(otherAll, partial_[firstSlot * outputSpan], mergedPartialCopy);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        for (uint32_t producer = 0U; producer < kReductionGroupsMinusOne; ++producer) {
            Add(accAll, accAll, otherAll[producer * outputSpan], outputSpan);
            PipeBarrier<PIPE_V>();
        }
        Adds(acc0, acc0, static_cast<float>(biasH.GetValue(0U)), count);
        if (t_->COut > 1U) {
            Adds(acc1, acc1, static_cast<float>(biasH.GetValue(1U)), count);
        }
        PipeBarrier<PIPE_V>();
        const DataCopyExtParams store{1U, static_cast<uint32_t>(count * sizeof(half)), 0U, 0U, 0U};
        Cast(out, acc0, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const uint64_t outputBase = (static_cast<uint64_t>(n) * t_->COut) * t_->HOut * t_->WOut +
                                    static_cast<uint64_t>(ho) * t_->WOut + start;
        DataCopyPad(output_[outputBase], out, store);
        if (t_->COut > 1U) {
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            Cast(out, acc1, RoundMode::CAST_RINT, count);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(output_[outputBase + static_cast<uint64_t>(t_->HOut) * t_->WOut], out,
                        store);
        }
    }
  private:
    static constexpr uint32_t kReductionGroups = 8U;
    static constexpr uint32_t kReductionGroupsMinusOne = kReductionGroups - 1U;
    static constexpr uint32_t kMaxChannelsPerGroup = 8U;
    static constexpr uint32_t kMaxOutputChannels = 2U;
    static constexpr uint32_t kMaxKernelArea = 9U;
    static constexpr uint32_t kMaxKernelWidth = 3U;
    static constexpr uint32_t kWeightStride = 80U;
    static constexpr uint32_t kWeightStorage = kMaxOutputChannels * kWeightStride;
    static constexpr uint32_t kTile = 256U;
    static constexpr uint32_t kRawCapacity = kMaxChannelsPerGroup * 8192U;
    static constexpr uint32_t kSyncWordsPerCore = 8U;
    static constexpr uint32_t kSyncBlockCapacity = 40U;
    static constexpr uint32_t kSyncGroupElems = kSyncBlockCapacity * kSyncWordsPerCore;
    static constexpr uint32_t kSyncBytes =
        kReductionGroupsMinusOne * kSyncGroupElems * sizeof(int32_t);
    static constexpr uint32_t kPartialCapacity = 20480U;
    const Conv2DTilingData *t_ = nullptr;
    TBuf<TPosition::VECCALC> raw_, values_, valuesFloat_, accum_;
    TBuf<TPosition::VECCALC> weightsHalf_, weightsFloat_, outputHalf_, biasHalf_;
    TBuf<TPosition::VECCALC> syncLocal_, gatherOffsets_;
    GlobalTensor<half> input_, weight_, bias_, output_;
    GlobalTensor<int32_t> sync_;
    GlobalTensor<float> partial_;
};
}
#endif
