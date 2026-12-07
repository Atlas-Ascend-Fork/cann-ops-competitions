/*!
 * \file causal_conv1d_update.h
 * \brief CausalConv1dUpdate 算子 kernel 类定义
 */

#ifndef CAUSALCONV1DUPDATE_H
#define CAUSALCONV1DUPDATE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "causal_conv1d_update_tiling_data.h"
#include "causal_conv1d_update_tiling_key.h"

namespace NsCausalConv1dUpdate {

using namespace AscendC;

constexpr int64_t VECTOR_FP32_LANES = 64;
constexpr int64_t MAX_CONTIGUOUS_VECTOR_SEGMENTS = 3;
constexpr int64_t DMA_FEATURE_ALIGNMENT = 16;
constexpr int64_t MAX_VECTOR_REPEAT = 255;

__aicore__ inline float ScalarToFloat(const bfloat16_t value)
{
    return AscendC::ToFloat(value);
}

__aicore__ inline float ScalarToFloat(const float value)
{
    return value;
}

__aicore__ inline bfloat16_t FloatToScalar(float value, bfloat16_t*)
{
    return AscendC::ToBfloat16(value);
}

__aicore__ inline float FloatToScalar(float value, float*)
{
    return value;
}

__aicore__ inline void LoadBlockToFloat(LocalTensor<float>& dstLocal, LocalTensor<bfloat16_t>& tmpLocal, GlobalTensor<bfloat16_t>& srcGm, uint64_t offset, int64_t count)
{
    DataCopy(tmpLocal, srcGm[offset], static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
    Cast<float, bfloat16_t>(dstLocal, tmpLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void LoadBlockToFloat(LocalTensor<float>& dstLocal, LocalTensor<float>& tmpLocal, GlobalTensor<float>& srcGm, uint64_t offset, int64_t count)
{
    (void)tmpLocal;
    DataCopy(dstLocal, srcGm[offset], static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void LocalBlockToFloat(LocalTensor<float>& dstLocal, LocalTensor<bfloat16_t>& srcLocal, int64_t count)
{
    Cast<float, bfloat16_t>(dstLocal, srcLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void LocalBlockToFloat(LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal, int64_t count)
{
    Adds<float>(dstLocal, srcLocal, 0.0f, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreFloatBlock(LocalTensor<bfloat16_t>& dstLocal, LocalTensor<float>& srcLocal, int64_t count)
{
    Cast<bfloat16_t, float>(dstLocal, srcLocal, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreFloatBlock(LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal, int64_t count)
{
    Adds<float>(dstLocal, srcLocal, 0.0f, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
}

// Evaluate one complete sequence in a single Vector repeat over native
// 64-column feature blocks.  Each task owns disjoint feature columns in both
// output and conv_state, so the same geometry covers the complete short
// speculative-decoding family without cross-core state ownership.
template <int64_t WIDTH>
class CausalConv1dUpdateSingleRepeatFeature {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR convState, GM_ADDR weight, GM_ADDR bias,
        GM_ADDR queryStartLoc, GM_ADDR numAcceptedTokens,
        GM_ADDR convStateIndices, GM_ADDR output,
        const CausalConv1dUpdateTilingData* tilingData)
    {
        (void)queryStartLoc;
        rows_ = tilingData->totalTokens;
        dim_ = tilingData->dim;
        stateLen_ = tilingData->stateLen;
        cacheLines_ = tilingData->cacheLines;
        hasAccepted_ =
            tilingData->hasNumAcceptedTokens;
        hasIndices_ =
            tilingData->hasConvStateIndices;
        padSlotId_ = tilingData->padSlotId;
        xGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(x));
        stateGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(convState));
        weightGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(weight));
        biasGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(bias));
        if (numAcceptedTokens != nullptr) {
            acceptedGM_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(
                    numAcceptedTokens));
        }
        if (convStateIndices != nullptr) {
            stateIndicesGM_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(
                    convStateIndices));
        }
        outputGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(output));

        const int64_t sourceElems =
            (rows_ + kHistory) * kDimTile;
        const int64_t inputSlotElems =
            sourceElems > kParamElems ?
                sourceElems : kParamElems;
        const int64_t outputElems =
            rows_ * kDimTile;
        pipe_.InitBuffer(inputQueue_, 2,
            inputSlotElems *
                sizeof(bfloat16_t));
        pipe_.InitBuffer(outputQueue_, 1,
            outputElems * sizeof(bfloat16_t));
        pipe_.InitBuffer(calcBuf_,
            outputElems * sizeof(float));
        pipe_.InitBuffer(sourceBuf_,
            sourceElems * sizeof(float));
        pipe_.InitBuffer(paramBuf_,
            kParamElems * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const int64_t blockIdx =
            static_cast<int64_t>(GetBlockIdx());
        const int64_t blockNum =
            static_cast<int64_t>(GetBlockNum());
        const int64_t dimBlockCount =
            dim_ / kDimTile;
        for (int64_t dimBlockIdx = blockIdx;
            dimBlockIdx < dimBlockCount;
            dimBlockIdx += blockNum) {
            ProcessFeatureBlock(
                dimBlockIdx * kDimTile);
        }
    }

private:
    __aicore__ inline void CopyInput(
        int64_t dimStart, uint16_t rowGap)
    {
        LocalTensor<bfloat16_t> input =
            inputQueue_.AllocTensor<bfloat16_t>();
        const DataCopyParams load {
            static_cast<uint16_t>(rows_),
            kBlockLen, rowGap, 0
        };
        DataCopy(input, xGM_[dimStart], load);
        inputQueue_.EnQue(input);
        input = inputQueue_.DeQue<bfloat16_t>();
        const DataCopyParams store {
            static_cast<uint16_t>(rows_),
            kBlockLen, 0, rowGap
        };
        SetFlag<HardEvent::MTE2_MTE3>(
            EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(
            EVENT_ID0);
        DataCopy(outputGM_[dimStart], input, store);
        SetFlag<HardEvent::MTE3_MTE2>(
            EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(
            EVENT_ID0);
        inputQueue_.FreeTensor(input);
    }

    __aicore__ inline void ProcessFeatureBlock(
        int64_t dimStart)
    {
        const uint16_t rowGap = static_cast<uint16_t>(
            (dim_ - kDimTile) /
                DMA_FEATURE_ALIGNMENT);
        const int64_t stateLine =
            hasIndices_ != 0 ?
                static_cast<int64_t>(
                    stateIndicesGM_.GetValue(0)) :
                0;
        if (stateLine == padSlotId_ ||
            stateLine < 0 ||
            stateLine >= cacheLines_) {
            CopyInput(dimStart, rowGap);
            return;
        }

        int64_t accepted = 1;
        if (hasAccepted_ != 0) {
            accepted = static_cast<int64_t>(
                acceptedGM_.GetValue(0));
            if (accepted < 1) {
                accepted = 1;
            }
        }
        const int64_t maxAccepted =
            stateLen_ - WIDTH + 2;
        if (accepted >= maxAccepted) {
            accepted = maxAccepted;
        }
        const int64_t historyOffset =
            accepted - 1;

        LocalTensor<bfloat16_t> rawParams =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        const DataCopyParams weightCopy {
            static_cast<uint16_t>(WIDTH),
            kBlockLen, rowGap, 0
        };
        DataCopy(rawParams,
            weightGM_[dimStart], weightCopy);
        DataCopy(
            rawParams[WIDTH * kDimTile],
            biasGM_[dimStart],
            static_cast<uint32_t>(kDimTile));
        inputQueue_.EnQue(rawParams);

        LocalTensor<bfloat16_t> input =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        const DataCopyParams stateCopy {
            static_cast<uint16_t>(kHistory),
            kBlockLen, rowGap, 0
        };
        DataCopy(input,
            stateGM_[
                (stateLine * stateLen_ +
                    historyOffset) *
                    dim_ + dimStart],
            stateCopy);
        const DataCopyParams xCopy {
            static_cast<uint16_t>(rows_),
            kBlockLen, rowGap, 0
        };
        DataCopy(input[kHistory * kDimTile],
            xGM_[dimStart], xCopy);
        inputQueue_.EnQue(input);

        rawParams =
            inputQueue_.
                DeQue<bfloat16_t>();
        LocalTensor<float> params =
            paramBuf_.Get<float>();
        Cast<float, bfloat16_t>(
            params, rawParams,
            RoundMode::CAST_NONE,
            static_cast<uint32_t>(
                kParamElems));
        PipeBarrier<PIPE_V>();
        inputQueue_.FreeTensor(rawParams);
        input =
            inputQueue_.
                DeQue<bfloat16_t>();

        LocalTensor<float> source =
            sourceBuf_.Get<float>();
        LocalTensor<float> calc =
            calcBuf_.Get<float>();
        LocalTensor<bfloat16_t> output =
            outputQueue_.
                AllocTensor<bfloat16_t>();
        Cast<float, bfloat16_t>(
            source, input,
            RoundMode::CAST_NONE,
            static_cast<uint32_t>(
                (rows_ + kHistory) *
                    kDimTile));
        PipeBarrier<PIPE_V>();

        const UnaryRepeatParams biasParams {
            1, 1, kRepStride, 0
        };
        const BinaryRepeatParams fmaParams {
            1, 1, 1,
            kRepStride, kRepStride, 0
        };
        const uint8_t repeats =
            static_cast<uint8_t>(rows_);
        Adds<float>(calc,
            params[WIDTH * kDimTile], 0.0f,
            static_cast<uint64_t>(kDimTile),
            repeats, biasParams);
        PipeBarrier<PIPE_V>();
        if constexpr (WIDTH >= 1) {
            MulAddDst<float, float>(
                calc, source, params,
                static_cast<uint64_t>(kDimTile),
                repeats, fmaParams);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (WIDTH >= 2) {
            MulAddDst<float, float>(
                calc, source[kDimTile],
                params[kDimTile],
                static_cast<uint64_t>(kDimTile),
                repeats, fmaParams);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (WIDTH >= 3) {
            MulAddDst<float, float>(
                calc, source[2 * kDimTile],
                params[2 * kDimTile],
                static_cast<uint64_t>(kDimTile),
                repeats, fmaParams);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (WIDTH >= 4) {
            MulAddDst<float, float>(
                calc, source[3 * kDimTile],
                params[3 * kDimTile],
                static_cast<uint64_t>(kDimTile),
                repeats, fmaParams);
            PipeBarrier<PIPE_V>();
        }
        Cast<bfloat16_t, float>(
            output, calc,
            RoundMode::CAST_RINT,
            static_cast<uint32_t>(
                rows_ * kDimTile));
        PipeBarrier<PIPE_V>();

        outputQueue_.EnQue(output);
        output =
            outputQueue_.
                DeQue<bfloat16_t>();
        const DataCopyParams outputCopy {
            static_cast<uint16_t>(rows_),
            kBlockLen, 0, rowGap
        };
        DataCopy(outputGM_[dimStart],
            output, outputCopy);
        outputQueue_.FreeTensor(output);

        // Both state transitions are contiguous in the loaded [history, x]
        // window: speculative decoding keeps WIDTH-2 history rows and appends
        // x from row one, while ordinary decoding keeps the final WIDTH-1
        // rows beginning at sequence row `rows_`.  Long speculative streams
        // retain their established no-update behavior when the cache cannot
        // hold the prefix.
        if (hasAccepted_ == 0 ||
            rows_ <= maxAccepted) {
            const int64_t stateRows =
                hasAccepted_ != 0 ?
                    kHistory + rows_ - 1 :
                    kHistory;
            const int64_t stateSourceRow =
                hasAccepted_ != 0 ?
                    1 : rows_;
            const DataCopyParams stateStore {
                static_cast<uint16_t>(
                    stateRows),
                kBlockLen, 0, rowGap
            };
            SetFlag<HardEvent::V_MTE3>(
                EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(
                EVENT_ID0);
            DataCopy(
                stateGM_[stateLine * stateLen_ *
                    dim_ + dimStart],
                input[stateSourceRow *
                    kDimTile],
                stateStore);
            SetFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
        }
        inputQueue_.FreeTensor(input);
    }

    static constexpr int64_t kDimTile =
        VECTOR_FP32_LANES;
    static constexpr int64_t kHistory =
        WIDTH - 1;
    static constexpr int64_t kParamElems =
        (WIDTH + 1) * kDimTile;
    static constexpr uint16_t kBlockLen =
        static_cast<uint16_t>(
            kDimTile /
                DMA_FEATURE_ALIGNMENT);
    static constexpr uint8_t kRepStride =
        static_cast<uint8_t>(
            kDimTile / 8);

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2>
        inputQueue_;
    TQue<QuePosition::VECOUT, 1>
        outputQueue_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> sourceBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    GlobalTensor<bfloat16_t> xGM_;
    GlobalTensor<bfloat16_t> stateGM_;
    GlobalTensor<bfloat16_t> weightGM_;
    GlobalTensor<bfloat16_t> biasGM_;
    GlobalTensor<int32_t> acceptedGM_;
    GlobalTensor<int32_t> stateIndicesGM_;
    GlobalTensor<bfloat16_t> outputGM_;
    int64_t rows_ = 0;
    int64_t dim_ = 0;
    int64_t stateLen_ = 0;
    int64_t cacheLines_ = 0;
    int64_t hasAccepted_ = 0;
    int64_t hasIndices_ = 0;
    int64_t padSlotId_ = -1;
};

// When an aligned feature row divides one FP32 Vector lane, replicate every
// parameter row across the lane and evaluate several adjacent token windows
// per instruction. DIM is the aligned hardware geometry; WIDTH and activation
// cover their complete API axes while sequence/cache extents stay runtime.
template <int64_t DIM, int64_t WIDTH, bool APPLY_SILU>
class CausalConv1dUpdatePackedAlignedVarLen {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR convState, GM_ADDR weight, GM_ADDR bias,
        GM_ADDR queryStartLoc, GM_ADDR numAcceptedTokens,
        GM_ADDR convStateIndices, GM_ADDR output,
        const CausalConv1dUpdateTilingData* tilingData)
    {
        totalTokens_ = tilingData->totalTokens;
        batch_ = tilingData->batch;
        stateLen_ = tilingData->stateLen;
        cacheLines_ = tilingData->cacheLines;
        taskNum_ = tilingData->taskNum;
        tokenBlockNum_ = tilingData->tokenBlockNum;
        hasIndices_ = tilingData->hasConvStateIndices;
        padSlotId_ = tilingData->padSlotId;
        xGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(x));
        stateGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(convState));
        weightGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(weight));
        biasGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(bias));
        queryGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(queryStartLoc));
        acceptedGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(numAcceptedTokens));
        if (convStateIndices != nullptr) {
            stateIndicesGM_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(convStateIndices));
        }
        outputGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(output));
    }

    __aicore__ inline void Process()
    {
        BeginLoadParams();
        if constexpr (!APPLY_SILU) {
            FinishLoadParams();
        }
        const int64_t blockIdx =
            static_cast<int64_t>(GetBlockIdx());
        const int64_t blockNum =
            static_cast<int64_t>(GetBlockNum());
        for (int64_t taskIdx = blockIdx;
            taskIdx < taskNum_; taskIdx += blockNum) {
            ProcessTask(taskIdx);
        }
    }

private:
    __aicore__ inline void BeginLoadParams()
    {
        LocalTensor<bfloat16_t> raw(
            TPosition::VECCALC, kRawParamOffset,
            kParamElems);
        DataCopy(raw, weightGM_,
            static_cast<uint32_t>(WIDTH * kDim));
        DataCopy(raw[WIDTH * kDim], biasGM_,
            static_cast<uint32_t>(kDim));
        paramsReady_ = 0;
    }

    __aicore__ inline void FinishLoadParams()
    {
        LocalTensor<bfloat16_t> raw(
            TPosition::VECCALC, kRawParamOffset,
            kParamElems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        LocalTensor<float> params(
            TPosition::VECCALC, kParamOffset,
            kPackedParamElems);
        if constexpr (APPLY_SILU) {
            LocalTensor<float> rawFloat(
                TPosition::VECCALC, kPackedParamOffset,
                kParamElems);
            Cast<float, bfloat16_t>(rawFloat, raw,
                RoundMode::CAST_NONE,
                static_cast<uint32_t>(kParamElems));
            PipeBarrier<PIPE_V>();
            const CopyRepeatParams packCopy {
                1, 1, kFloatRowBlocks, 0
            };
            for (int64_t row = 0;
                row < WIDTH + 1; ++row) {
                Copy<float>(
                    params[row * kPackedParamStride],
                    rawFloat[row * kDim],
                    static_cast<uint64_t>(kDim),
                    static_cast<uint8_t>(
                        kRowsPerVector),
                    packCopy);
            }
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<bfloat16_t> packed(
                TPosition::VECCALC, kPackedParamOffset,
                kPackedParamElems);
            const CopyRepeatParams packCopy {
                1, 1, kBfloat16RowBlocks, 0
            };
            for (int64_t row = 0;
                row < WIDTH + 1; ++row) {
                Copy<bfloat16_t>(
                    packed[row * kPackedParamStride],
                    raw[row * kDim],
                    static_cast<uint64_t>(kDim),
                    static_cast<uint8_t>(
                        kRowsPerVector),
                    packCopy);
            }
            PipeBarrier<PIPE_V>();
            Cast<float, bfloat16_t>(params, packed,
                RoundMode::CAST_NONE,
                static_cast<uint32_t>(
                    kPackedParamElems));
            PipeBarrier<PIPE_V>();
        }
        paramsReady_ = 1;
    }

    __aicore__ inline void CopyInput(
        int64_t firstToken, int64_t rows)
    {
        int64_t copied = 0;
        while (copied < rows) {
            int64_t chunkRows = rows - copied;
            if (chunkRows > kTileRows) {
                chunkRows = kTileRows;
            }
            LocalTensor<bfloat16_t> input(
                TPosition::VECCALC, kIoOffset,
                kSourceElems);
            DataCopy(input,
                xGM_[(firstToken + copied) * kDim],
                static_cast<uint32_t>(
                    chunkRows * kDim));
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(
                outputGM_[(firstToken + copied) *
                    kDim],
                input,
                static_cast<uint32_t>(
                    chunkRows * kDim));
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            copied += chunkRows;
        }
    }

    __aicore__ inline void UpdateState(
        int64_t seqStart, int64_t seqCount,
        int64_t stateLine, int64_t historyOffset)
    {
        int64_t copyCount =
            kHistory + seqCount;
        if (copyCount > stateLen_ + 1) {
            copyCount = stateLen_ + 1;
        }
        copyCount -= 1;
        if (copyCount > stateLen_) {
            copyCount = stateLen_;
        }
        constexpr int64_t historyRows =
            WIDTH > 1 ? WIDTH - 2 : 0;
        const int64_t xRows =
            copyCount - historyRows;
        if (copyCount <= 0 || xRows < 0 ||
            xRows > seqCount ||
            historyOffset + historyRows >= stateLen_) {
            return;
        }

        LocalTensor<bfloat16_t> state(
            TPosition::VECCALC, kIoOffset,
            kSourceElems);
        if constexpr (historyRows > 0) {
            DataCopy(state,
                stateGM_[(stateLine * stateLen_ +
                    historyOffset + 1) * kDim],
                static_cast<uint32_t>(
                    historyRows * kDim));
        }
        if (xRows > 0) {
            DataCopy(state[historyRows * kDim],
                xGM_[seqStart * kDim],
                static_cast<uint32_t>(
                    xRows * kDim));
        }
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(
            stateGM_[stateLine * stateLen_ * kDim],
            state,
            static_cast<uint32_t>(
                copyCount * kDim));
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void ProcessSegment(
        int64_t seqStart, int64_t tokenBegin,
        int64_t tokenEnd, int64_t stateLine,
        int64_t historyOffset,
        int64_t fusedStateCopyCount)
    {
        LocalTensor<bfloat16_t> stateScratch(
            TPosition::VECCALC, kStateScratchOffset,
            kPackedParamElems);
        bool pendingStateStore = false;
        int64_t localToken = tokenBegin;
        while (localToken < tokenEnd) {
            int64_t rows = tokenEnd - localToken;
            if (rows > kTileRows) {
                rows = kTileRows;
            }
            LocalTensor<bfloat16_t> input(
                TPosition::VECCALC, kIoOffset,
                kSourceElems);
            if (localToken < kHistory) {
                const int64_t stateRows =
                    kHistory - localToken;
                DataCopy(input,
                    stateGM_[(stateLine * stateLen_ +
                        historyOffset + localToken) *
                        kDim],
                    static_cast<uint32_t>(
                        stateRows * kDim));
                DataCopy(input[stateRows * kDim],
                    xGM_[seqStart * kDim],
                    static_cast<uint32_t>(
                        (rows + localToken) * kDim));
            } else {
                DataCopy(input,
                    xGM_[(seqStart + localToken -
                        kHistory) * kDim],
                    static_cast<uint32_t>(
                        (rows + kHistory) * kDim));
            }
            if constexpr (APPLY_SILU) {
                if (paramsReady_ == 0) {
                    // The raw parameter DMA and this first source DMA share
                    // one MTE2->Vector dependency. Later tasks reuse params.
                    FinishLoadParams();
                } else {
                    SetFlag<HardEvent::MTE2_V>(
                        EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(
                        EVENT_ID0);
                }
            } else {
                SetFlag<HardEvent::MTE2_V>(
                    EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(
                    EVENT_ID0);
            }

            if (localToken == 0 &&
                fusedStateCopyCount > 0) {
                DataCopy(stateScratch, input[kDim],
                    static_cast<uint32_t>(
                        fusedStateCopyCount * kDim));
                SetFlag<HardEvent::MTE2_MTE3>(
                    EVENT_ID0);
                pendingStateStore = true;
            }

            LocalTensor<float> source(
                TPosition::VECCALC, kSourceOffset,
                kSourceElems);
            LocalTensor<float> calc(
                TPosition::VECCALC, kCalcOffset,
                kOutputElems);
            LocalTensor<float> params(
                TPosition::VECCALC, kParamOffset,
                kPackedParamElems);
            Cast<float, bfloat16_t>(source, input,
                RoundMode::CAST_NONE,
                static_cast<uint32_t>(
                    (rows + kHistory) * kDim));
            PipeBarrier<PIPE_V>();

            const UnaryRepeatParams packedBias {
                1, 1, 8, 0
            };
            const BinaryRepeatParams packedFma {
                1, 1, 1, 8, 8, 0
            };
            const UnaryRepeatParams tailBias {
                1, 1, kFloatRowBlocks, 0
            };
            const BinaryRepeatParams tailFma {
                1, 1, 1, kFloatRowBlocks,
                kFloatRowBlocks, 0
            };
            int64_t rowOffset = 0;
            while (rowOffset +
                kRowsPerVector <= rows) {
                int64_t repeats =
                    (rows - rowOffset) /
                        kRowsPerVector;
                if (repeats > 255) {
                    repeats = 255;
                }
                const int64_t offset =
                    rowOffset * kDim;
                Adds<float>(calc[offset],
                    params[WIDTH *
                        kPackedParamStride],
                    0.0f,
                    static_cast<uint64_t>(
                        kPackedParamStride),
                    static_cast<uint8_t>(repeats),
                    packedBias);
                PipeBarrier<PIPE_V>();
                for (int64_t tap = 0;
                    tap < WIDTH; ++tap) {
                    MulAddDst<float, float>(
                        calc[offset],
                        source[offset +
                            tap * kDim],
                        params[tap *
                            kPackedParamStride],
                        static_cast<uint64_t>(
                            kPackedParamStride),
                        static_cast<uint8_t>(
                            repeats),
                        packedFma);
                    PipeBarrier<PIPE_V>();
                }
                rowOffset +=
                    repeats * kRowsPerVector;
            }
            const int64_t tailRows =
                rows - rowOffset;
            if (tailRows > 0) {
                const int64_t offset =
                    rowOffset * kDim;
                const uint8_t repeats =
                    static_cast<uint8_t>(
                        tailRows);
                Adds<float>(calc[offset],
                    params[WIDTH *
                        kPackedParamStride],
                    0.0f,
                    static_cast<uint64_t>(kDim),
                    repeats, tailBias);
                PipeBarrier<PIPE_V>();
                for (int64_t tap = 0;
                    tap < WIDTH; ++tap) {
                    MulAddDst<float, float>(
                        calc[offset],
                        source[offset +
                            tap * kDim],
                        params[tap *
                            kPackedParamStride],
                        static_cast<uint64_t>(kDim),
                        repeats, tailFma);
                    PipeBarrier<PIPE_V>();
                }
            }

            const uint32_t elementCount =
                static_cast<uint32_t>(
                    rows * kDim);
            Cast<bfloat16_t, float>(input, calc,
                RoundMode::CAST_RINT,
                elementCount);
            PipeBarrier<PIPE_V>();
            if constexpr (APPLY_SILU) {
                Cast<float, bfloat16_t>(calc, input,
                    RoundMode::CAST_NONE,
                    elementCount);
                PipeBarrier<PIPE_V>();
                Silu<float>(source, calc,
                    elementCount);
                PipeBarrier<PIPE_V>();
                Cast<bfloat16_t, float>(input, source,
                    RoundMode::CAST_RINT,
                    elementCount);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (pendingStateStore) {
                WaitFlag<HardEvent::MTE2_MTE3>(
                    EVENT_ID0);
            }
            DataCopy(outputGM_[
                (seqStart + localToken) * kDim],
                input, elementCount);
            if (pendingStateStore) {
                DataCopy(
                    stateGM_[stateLine *
                        stateLen_ * kDim],
                    stateScratch,
                    static_cast<uint32_t>(
                        fusedStateCopyCount * kDim));
                pendingStateStore = false;
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            localToken += rows;
        }
    }

    __aicore__ inline void ProcessTask(
        int64_t taskIdx)
    {
        const int64_t tokenBlockCount =
            tokenBlockNum_;
        if (tokenBlockCount <= 0) {
            return;
        }
        const int64_t seqIdx =
            taskIdx / tokenBlockCount;
        const int64_t tokenBlockIdx =
            taskIdx -
                seqIdx * tokenBlockCount;
        if (seqIdx >= batch_) {
            return;
        }

        int64_t seqStart = static_cast<int64_t>(
            queryGM_.GetValue(
                static_cast<uint64_t>(seqIdx)));
        int64_t seqEnd = static_cast<int64_t>(
            queryGM_.GetValue(
                static_cast<uint64_t>(seqIdx + 1)));
        if (seqStart < 0) {
            seqStart = 0;
        }
        if (seqEnd > totalTokens_) {
            seqEnd = totalTokens_;
        }
        if (seqEnd <= seqStart) {
            return;
        }
        const int64_t seqCount =
            seqEnd - seqStart;
        int64_t tokenBegin = 0;
        int64_t tokenEnd = seqCount;
        if constexpr (APPLY_SILU) {
            const int64_t tailCount =
                seqCount - kHistory;
            if (tokenBlockCount > 1) {
                if (tailCount <= 0) {
                    if (tokenBlockIdx != 0) {
                        return;
                    }
                } else {
                    constexpr int64_t taskWorkUnits =
                        WIDTH +
                            SILU_EQUIVALENT_VECTOR_PASSES;
                    const int64_t weightedBlocks =
                        taskWorkUnits *
                            tokenBlockCount - 1;
                    tokenBegin =
                        tokenBlockIdx == 0 ? 0 :
                        kHistory + tailCount *
                            (taskWorkUnits *
                                tokenBlockIdx - 1) /
                            weightedBlocks;
                    tokenEnd = kHistory +
                        tailCount *
                            (taskWorkUnits *
                                tokenBlockIdx +
                                taskWorkUnits - 1) /
                        weightedBlocks;
                }
            }
        } else {
            tokenBegin =
                seqCount * tokenBlockIdx /
                    tokenBlockCount;
            tokenEnd =
                seqCount * (tokenBlockIdx + 1) /
                    tokenBlockCount;
        }
        if (tokenEnd > seqCount) {
            tokenEnd = seqCount;
        }
        if (tokenEnd <= tokenBegin) {
            return;
        }

        const int64_t stateLine =
            hasIndices_ != 0 ?
                static_cast<int64_t>(
                    stateIndicesGM_.GetValue(
                        static_cast<uint64_t>(seqIdx))) :
                seqIdx;
        if (stateLine == padSlotId_ ||
            stateLine < 0 ||
            stateLine >= cacheLines_) {
            CopyInput(seqStart + tokenBegin,
                tokenEnd - tokenBegin);
            return;
        }
        int64_t accepted = static_cast<int64_t>(
            acceptedGM_.GetValue(
                static_cast<uint64_t>(seqIdx)));
        if (accepted < 1) {
            accepted = 1;
        }
        const int64_t maxAccepted =
            stateLen_ - WIDTH + 2;
        if (accepted >= maxAccepted) {
            accepted = maxAccepted;
        }
        const int64_t historyOffset =
            accepted - 1;
        const bool updateDecodeState =
            seqCount <= stateLen_ - WIDTH + 2;
        // A request longer than the state window is outside the documented
        // update contract.  Keep its input state immutable independently of
        // cache capacity so platform topology cannot change semantics.
        const bool deferStateUpdate =
            !updateDecodeState;
        int64_t fusedStateCopyCount = 0;
        if (tokenBlockIdx == 0 &&
            !deferStateUpdate) {
            int64_t copyCount =
                kHistory + seqCount;
            if (copyCount > stateLen_ + 1) {
                copyCount = stateLen_ + 1;
            }
            copyCount -= 1;
            if (copyCount > stateLen_) {
                copyCount = stateLen_;
            }
            constexpr int64_t historyRows =
                WIDTH > 1 ? WIDTH - 2 : 0;
            const int64_t xRows =
                copyCount - historyRows;
            const int64_t availableRows =
                tokenEnd + kHistory - 1;
            int64_t firstTileRows =
                tokenEnd - tokenBegin;
            if (firstTileRows > kTileRows) {
                firstTileRows = kTileRows;
            }
            constexpr int64_t scratchRows =
                kPackedParamElems / kDim;
            if (copyCount > 0 && xRows >= 0 &&
                xRows <= seqCount &&
                historyOffset + historyRows <
                    stateLen_ &&
                copyCount * kDim <=
                    kPackedParamElems &&
                copyCount <= availableRows &&
                firstTileRows + kHistory +
                    scratchRows <=
                    kSourceElems / kDim) {
                fusedStateCopyCount =
                    copyCount;
            }
        }
        ProcessSegment(seqStart, tokenBegin,
            tokenEnd, stateLine, historyOffset,
            fusedStateCopyCount);

        if (tokenBlockIdx == 0 &&
            !deferStateUpdate &&
            fusedStateCopyCount == 0) {
            UpdateState(seqStart, seqCount,
                stateLine, historyOffset);
        }
    }

    static constexpr int64_t kDim = DIM;
    static constexpr int64_t kHistory = WIDTH - 1;
    static constexpr int64_t kRowsPerVector =
        VECTOR_FP32_LANES / kDim;
    static constexpr uint8_t kFloatRowBlocks =
        static_cast<uint8_t>(kDim / 8);
    static constexpr uint8_t kBfloat16RowBlocks =
        static_cast<uint8_t>(kDim / 16);
    static constexpr int64_t SILU_EQUIVALENT_VECTOR_PASSES = 6;
    // Each variant holds a constant number of elements. Activation tiles stop
    // at the repeat limit; the no-activation variant admits one tail group.
    static constexpr int64_t kTileRows =
        APPLY_SILU ?
            255 * kRowsPerVector :
            256 * kRowsPerVector;
    static constexpr int64_t kPackedParamStride =
        kRowsPerVector * kDim;
    static constexpr int64_t kSourceElems =
        (kTileRows + kHistory) * kDim;
    static constexpr int64_t kOutputElems =
        kTileRows * kDim;
    static constexpr int64_t kParamElems =
        (WIDTH + 1) * kDim;
    static constexpr int64_t kPackedParamElems =
        (WIDTH + 1) * kPackedParamStride;
    static constexpr uint32_t kIoOffset = 0;
    static constexpr uint32_t kStateScratchOffset =
        (kSourceElems - kPackedParamElems) *
        sizeof(bfloat16_t);
    static constexpr uint32_t kPackedParamOffset =
        kSourceElems * sizeof(bfloat16_t);
    static constexpr uint32_t kRawParamOffset =
        kPackedParamOffset +
        kPackedParamElems * sizeof(bfloat16_t);
    static constexpr uint32_t kCalcOffset =
        kRawParamOffset +
        kParamElems * sizeof(bfloat16_t);
    static constexpr uint32_t kSourceOffset =
        kCalcOffset +
        kOutputElems * sizeof(float);
    static constexpr uint32_t kParamOffset =
        kSourceOffset +
        kSourceElems * sizeof(float);

    GlobalTensor<bfloat16_t> xGM_;
    GlobalTensor<bfloat16_t> stateGM_;
    GlobalTensor<bfloat16_t> weightGM_;
    GlobalTensor<bfloat16_t> biasGM_;
    GlobalTensor<bfloat16_t> outputGM_;
    GlobalTensor<int32_t> queryGM_;
    GlobalTensor<int32_t> acceptedGM_;
    GlobalTensor<int32_t> stateIndicesGM_;
    int64_t totalTokens_ = 0;
    int64_t batch_ = 0;
    int64_t stateLen_ = 0;
    int64_t cacheLines_ = 0;
    int64_t taskNum_ = 0;
    int64_t tokenBlockNum_ = 1;
    int64_t hasIndices_ = 0;
    int64_t padSlotId_ = -1;
    int64_t paramsReady_ = 0;
};

// Pair two native 64-column Vector planes in one coalesced DMA row for
// no-activation convolution while all tensor extents remain runtime values.
class CausalConv1dUpdatePairedFeatureNoAct {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR convState, GM_ADDR weight, GM_ADDR bias,
        GM_ADDR queryStartLoc, GM_ADDR numAcceptedTokens,
        GM_ADDR convStateIndices, GM_ADDR output,
        const CausalConv1dUpdateTilingData* tilingData)
    {
        totalTokens_ = tilingData->totalTokens;
        batch_ = tilingData->batch;
        dim_ = tilingData->dim;
        stateLen_ = tilingData->stateLen;
        cacheLines_ = tilingData->cacheLines;
        sourceRows_ = tilingData->tokenTileRows;
        groupCount_ = tilingData->tokenBlockNum;
        hasIndices_ =
            tilingData->hasConvStateIndices;
        metadataStride_ =
            (batch_ + kInt32PerDmaBlock - 1) /
                kInt32PerDmaBlock *
                kInt32PerDmaBlock;
        padSlotId_ = tilingData->padSlotId;
        xGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(x));
        stateGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(convState));
        weightGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(weight));
        biasGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(bias));
        queryGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(queryStartLoc));
        acceptedGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(numAcceptedTokens));
        if (convStateIndices != nullptr) {
            stateIndicesGM_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(
                    convStateIndices));
        }
        outputGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(output));
        if (tilingData->bypassOutputCache != 0) {
            outputGM_.SetL2CacheHint(
                CacheMode::CACHE_MODE_DISABLE);
        }

        const int64_t inputSlotRows =
            sourceRows_ > kWidth + 1 ?
                sourceRows_ : kWidth + 1;
        const int64_t packedElems =
            inputSlotRows * kPackedWidth;
        const int64_t planeElems =
            sourceRows_ * kPlaneWidth;
        pipe_.InitBuffer(inputQueue_, 2,
            packedElems * sizeof(bfloat16_t));
        pipe_.InitBuffer(calcBuf_,
            planeElems * sizeof(float));
        pipe_.InitBuffer(sourceBuf_,
            planeElems * sizeof(float));
        pipe_.InitBuffer(paramBuf_,
            (kWidth + 1) * kPackedWidth *
                sizeof(float));
        pipe_.InitBuffer(metadataBuf_,
            3 * metadataStride_ *
                sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<int32_t> metadata =
            metadataBuf_.Get<int32_t>();
        queryLocal_ = metadata;
        acceptedLocal_ =
            metadata[metadataStride_];
        indicesLocal_ =
            metadata[2 * metadataStride_];
        LoadMetadata(queryLocal_, queryGM_);
        LoadMetadata(acceptedLocal_, acceptedGM_);
        if (hasIndices_ != 0) {
            LoadMetadata(
                indicesLocal_, stateIndicesGM_);
        }

        const int64_t blockIdx =
            static_cast<int64_t>(GetBlockIdx());
        const int64_t blockNum =
            static_cast<int64_t>(GetBlockNum());
        const int64_t featureBlocks =
            dim_ / kPackedWidth;
        const int64_t taskCount =
            groupCount_ * featureBlocks;
        for (int64_t taskIdx = blockIdx;
            taskIdx < taskCount;
            taskIdx += blockNum) {
            const int64_t groupIdx =
                taskIdx / featureBlocks;
            const int64_t featureIdx =
                taskIdx -
                    groupIdx * featureBlocks;
            ProcessTask(groupIdx,
                featureIdx * kPackedWidth);
        }
    }

private:
    __aicore__ inline void LoadMetadata(
        LocalTensor<int32_t>& local,
        GlobalTensor<int32_t>& global)
    {
        if (batch_ % kInt32PerDmaBlock == 0) {
            DataCopy(local, global,
                static_cast<uint32_t>(batch_));
            SetFlag<HardEvent::MTE2_S>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(
                EVENT_ID0);
            return;
        }
        // The scalar tail-safe form avoids over-reading optional metadata for
        // batches whose byte size is not one complete DMA block.  Aligned
        // batches retain the coalesced transfer used by the streaming path.
        for (int64_t index = 0;
            index < batch_; ++index) {
            local.SetValue(
                static_cast<uint32_t>(index),
                global.GetValue(
                    static_cast<uint64_t>(index)));
        }
    }

    __aicore__ inline int64_t QueryStart(
        int64_t seqIdx) const
    {
        return static_cast<int64_t>(
            queryLocal_.GetValue(
                static_cast<uint32_t>(seqIdx)));
    }

    __aicore__ inline int64_t QueryEnd(
        int64_t seqIdx) const
    {
        if (seqIdx + 1 >= batch_) {
            return totalTokens_;
        }
        return static_cast<int64_t>(
            queryLocal_.GetValue(
                static_cast<uint32_t>(
                    seqIdx + 1)));
    }

    __aicore__ inline int64_t StateLine(
        int64_t seqIdx) const
    {
        if (hasIndices_ == 0) {
            return seqIdx;
        }
        return static_cast<int64_t>(
            indicesLocal_.GetValue(
                static_cast<uint32_t>(
                    seqIdx)));
    }

    __aicore__ inline void LoadRows(
        LocalTensor<bfloat16_t>& dst,
        int64_t firstToken, int64_t rows,
        int64_t dimStart)
    {
        const DataCopyParams copy {
            static_cast<uint16_t>(rows),
            kPackedBlockLen,
            static_cast<uint16_t>(
                (dim_ - kPackedWidth) / 16),
            0
        };
        DataCopy(dst,
            xGM_[firstToken * dim_ + dimStart],
            copy);
    }

    __aicore__ inline void StoreRows(
        int64_t firstToken,
        LocalTensor<bfloat16_t>& src,
        int64_t rows, int64_t dimStart)
    {
        const DataCopyParams copy {
            static_cast<uint16_t>(rows),
            kPackedBlockLen, 0,
            static_cast<uint16_t>(
                (dim_ - kPackedWidth) / 16)
        };
        DataCopy(
            outputGM_[firstToken * dim_ +
                dimStart],
            src, copy);
    }

    __aicore__ inline void LoadParams(
        int64_t dimStart)
    {
        LocalTensor<bfloat16_t> raw =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        const DataCopyParams weightCopy {
            static_cast<uint16_t>(kWidth),
            kPackedBlockLen,
            static_cast<uint16_t>(
                (dim_ - kPackedWidth) / 16),
            0
        };
        DataCopy(raw,
            weightGM_[dimStart],
            weightCopy);
        DataCopy(raw[kWidth * kPackedWidth],
            biasGM_[dimStart],
            static_cast<uint32_t>(
                kPackedWidth));
        inputQueue_.EnQue(raw);
        raw = inputQueue_.
            DeQue<bfloat16_t>();
        LocalTensor<float> params =
            paramBuf_.Get<float>();
        Cast<float, bfloat16_t>(params, raw,
            RoundMode::CAST_NONE,
            static_cast<uint32_t>(
                (kWidth + 1) *
                    kPackedWidth));
        PipeBarrier<PIPE_V>();
        inputQueue_.FreeTensor(raw);
    }

    __aicore__ inline void CopyInput(
        int64_t firstToken, int64_t rows,
        int64_t dimStart)
    {
        const int64_t maxRows =
            sourceRows_ - kHistory;
        int64_t copied = 0;
        while (copied < rows) {
            int64_t chunkRows =
                rows - copied;
            if (chunkRows > maxRows) {
                chunkRows = maxRows;
            }
            LocalTensor<bfloat16_t> input =
                inputQueue_.
                    AllocTensor<bfloat16_t>();
            LoadRows(input,
                firstToken + copied,
                chunkRows, dimStart);
            inputQueue_.EnQue(input);
            input = inputQueue_.
                DeQue<bfloat16_t>();
            SetFlag<HardEvent::MTE2_MTE3>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(
                EVENT_ID0);
            StoreRows(firstToken + copied,
                input, chunkRows, dimStart);
            SetFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            inputQueue_.FreeTensor(input);
            copied += chunkRows;
        }
    }

    __aicore__ inline void ProcessSegment(
        int64_t seqIdx, int64_t seqStart,
        int64_t seqCount, int64_t tokenBegin,
        int64_t tokenEnd, int64_t dimStart)
    {
        const int64_t stateLine =
            StateLine(seqIdx);
        if (stateLine == padSlotId_ ||
            stateLine < 0 ||
            stateLine >= cacheLines_) {
            CopyInput(seqStart + tokenBegin,
                tokenEnd - tokenBegin,
                dimStart);
            return;
        }
        int64_t accepted =
            static_cast<int64_t>(
                acceptedLocal_.GetValue(
                    static_cast<uint32_t>(
                        seqIdx)));
        if (accepted < 1) {
            accepted = 1;
        }
        const int64_t maxAccepted =
            stateLen_ - kWidth + 2;
        if (accepted >= maxAccepted) {
            accepted = maxAccepted;
        }
        const int64_t historyOffset =
            accepted - 1;
        const int64_t maxRows =
            sourceRows_ - kHistory;

        int64_t localToken = tokenBegin;
        int64_t currentRows =
            tokenEnd - localToken;
        if (currentRows > maxRows) {
            currentRows = maxRows;
        }
        LocalTensor<bfloat16_t> firstInput =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        LoadSource(firstInput, seqStart,
            localToken, currentRows, stateLine,
            historyOffset, dimStart);
        inputQueue_.EnQue(firstInput);

        LocalTensor<float> calc =
            calcBuf_.Get<float>();
        LocalTensor<float> source =
            sourceBuf_.Get<float>();
        LocalTensor<float> params =
            paramBuf_.Get<float>();
        const UnaryRepeatParams unpack {
            1, 1, kPlaneRepStride,
            kPackedRepStride
        };
        const UnaryRepeatParams pack {
            1, 1, kPackedRepStride,
            kPlaneRepStride
        };
        const UnaryRepeatParams bias {
            1, 1, kPlaneRepStride, 0
        };
        const BinaryRepeatParams fma {
            1, 1, 1, kPlaneRepStride,
            kPlaneRepStride, 0
        };

        while (localToken < tokenEnd) {
            const int64_t rows = currentRows;
            const uint8_t sourceRepeats =
                static_cast<uint8_t>(
                    rows + kHistory);
            const uint8_t outputRepeats =
                static_cast<uint8_t>(rows);
            LocalTensor<bfloat16_t> input =
                inputQueue_.
                    DeQue<bfloat16_t>();
            const int64_t nextLocalToken =
                localToken + rows;
            int64_t nextRows =
                tokenEnd - nextLocalToken;
            if (nextRows > maxRows) {
                nextRows = maxRows;
            }
            if (nextRows > 0) {
                LocalTensor<bfloat16_t> next =
                    inputQueue_.
                        AllocTensor<bfloat16_t>();
                LoadSource(next, seqStart,
                    nextLocalToken, nextRows,
                    stateLine, historyOffset,
                    dimStart);
                inputQueue_.EnQue(next);
            }

            for (int64_t plane = 0;
                plane < 2; ++plane) {
                const int64_t planeOffset =
                    plane * kPlaneWidth;
                Cast<float, bfloat16_t>(source,
                    input[planeOffset],
                    RoundMode::CAST_NONE,
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    sourceRepeats, unpack);
                PipeBarrier<PIPE_V>();
                Adds<float>(calc,
                    params[kWidth *
                        kPackedWidth +
                        planeOffset],
                    0.0f,
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, bias);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float>(calc,
                    source,
                    params[planeOffset],
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, fma);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float>(calc,
                    source[kPlaneWidth],
                    params[kPackedWidth +
                        planeOffset],
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, fma);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float>(calc,
                    source[2 * kPlaneWidth],
                    params[2 * kPackedWidth +
                        planeOffset],
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, fma);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float>(calc,
                    source[3 * kPlaneWidth],
                    params[3 * kPackedWidth +
                        planeOffset],
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, fma);
                PipeBarrier<PIPE_V>();
                Cast<bfloat16_t, float>(
                    input[planeOffset], calc,
                    RoundMode::CAST_RINT,
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, pack);
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_MTE3>(
                EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(
                EVENT_ID0);
            StoreRows(seqStart + localToken,
                input, rows, dimStart);
            SetFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            inputQueue_.FreeTensor(input);
            localToken = nextLocalToken;
            currentRows = nextRows;
        }
    }

    __aicore__ inline void LoadSource(
        LocalTensor<bfloat16_t>& input,
        int64_t seqStart, int64_t localToken,
        int64_t rows, int64_t stateLine,
        int64_t historyOffset,
        int64_t dimStart)
    {
        if (localToken < kHistory) {
            const int64_t stateRows =
                kHistory - localToken;
            const DataCopyParams stateCopy {
                static_cast<uint16_t>(
                    stateRows),
                kPackedBlockLen,
                static_cast<uint16_t>(
                    (dim_ - kPackedWidth) /
                        16),
                0
            };
            DataCopy(input,
                stateGM_[(stateLine * stateLen_ +
                    historyOffset + localToken) *
                    dim_ + dimStart],
                stateCopy);
            LocalTensor<bfloat16_t> xPart =
                input[stateRows *
                    kPackedWidth];
            LoadRows(xPart, seqStart,
                rows + localToken, dimStart);
        } else {
            LoadRows(input,
                seqStart + localToken -
                    kHistory,
                rows + kHistory, dimStart);
        }
    }

    __aicore__ inline void UpdateState(
        int64_t seqIdx, int64_t seqStart,
        int64_t seqCount, int64_t dimStart)
    {
        const int64_t stateLine =
            StateLine(seqIdx);
        if (stateLine == padSlotId_ ||
            stateLine < 0 ||
            stateLine >= cacheLines_) {
            return;
        }
        int64_t accepted =
            static_cast<int64_t>(
                acceptedLocal_.GetValue(
                    static_cast<uint32_t>(
                        seqIdx)));
        if (accepted < 1) {
            accepted = 1;
        }
        const int64_t maxAccepted =
            stateLen_ - kWidth + 2;
        if (accepted >= maxAccepted) {
            accepted = maxAccepted;
        }
        const int64_t historyOffset =
            accepted - 1;
        int64_t copyCount =
            kHistory + seqCount - 1;
        if (copyCount > stateLen_) {
            copyCount = stateLen_;
        }
        const int64_t retainedHistoryRows =
            kHistory - 1;
        if (copyCount <=
            retainedHistoryRows) {
            return;
        }
        const uint16_t featureGap =
            static_cast<uint16_t>(
                (dim_ - kPackedWidth) / 16);

        // Retain the two history rows following the accepted cache position.
        // Stage them in UB before writing row zero so overlapping GM ranges
        // are well-defined for accepted == 1.
        LocalTensor<bfloat16_t> history =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        const DataCopyParams historyLoad {
            static_cast<uint16_t>(
                retainedHistoryRows),
            kPackedBlockLen, featureGap, 0
        };
        DataCopy(history,
            stateGM_[
                (stateLine * stateLen_ +
                    historyOffset + 1) *
                    dim_ + dimStart],
            historyLoad);
        inputQueue_.EnQue(history);
        history = inputQueue_.
            DeQue<bfloat16_t>();
        const DataCopyParams historyStore {
            static_cast<uint16_t>(
                retainedHistoryRows),
            kPackedBlockLen, 0, featureGap
        };
        SetFlag<HardEvent::MTE2_MTE3>(
            EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(
            EVENT_ID0);
        DataCopy(
            stateGM_[stateLine * stateLen_ *
                dim_ + dimStart],
            history, historyStore);
        SetFlag<HardEvent::MTE3_MTE2>(
            EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(
            EVENT_ID0);
        inputQueue_.FreeTensor(history);

        const int64_t xRows =
            copyCount -
                retainedHistoryRows;
        int64_t copied = 0;
        while (copied < xRows) {
            int64_t chunkRows =
                xRows - copied;
            if (chunkRows > sourceRows_) {
                chunkRows = sourceRows_;
            }
            LocalTensor<bfloat16_t> xPart =
                inputQueue_.
                    AllocTensor<bfloat16_t>();
            LoadRows(xPart,
                seqStart + copied,
                chunkRows, dimStart);
            inputQueue_.EnQue(xPart);
            xPart = inputQueue_.
                DeQue<bfloat16_t>();
            const DataCopyParams xStore {
                static_cast<uint16_t>(
                    chunkRows),
                kPackedBlockLen, 0,
                featureGap
            };
            SetFlag<HardEvent::MTE2_MTE3>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(
                EVENT_ID0);
            DataCopy(
                stateGM_[
                    (stateLine * stateLen_ +
                        retainedHistoryRows +
                        copied) *
                        dim_ + dimStart],
                xPart, xStore);
            SetFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            inputQueue_.FreeTensor(xPart);
            copied += chunkRows;
        }
    }

    __aicore__ inline void ProcessTask(
        int64_t groupIdx, int64_t dimStart)
    {
        LoadParams(dimStart);
        if (hasIndices_ == 0) {
            // Without an explicit cache mapping, every sequence owns one
            // distinct state line.  Partition complete sequences across
            // groups so exactly one task updates each feature slice.
            const int64_t firstSeq =
                batch_ * groupIdx /
                    groupCount_;
            const int64_t endSeq =
                batch_ * (groupIdx + 1) /
                    groupCount_;
            for (int64_t seqIdx = firstSeq;
                seqIdx < endSeq; ++seqIdx) {
                const int64_t seqStart =
                    QueryStart(seqIdx);
                const int64_t seqEnd =
                    QueryEnd(seqIdx);
                if (seqEnd <= seqStart) {
                    continue;
                }
                const int64_t seqCount =
                    seqEnd - seqStart;
                ProcessSegment(seqIdx, seqStart,
                    seqCount, 0, seqCount,
                    dimStart);
                UpdateState(seqIdx, seqStart,
                    seqCount, dimStart);
            }
            return;
        }

        const int64_t firstToken =
            totalTokens_ * groupIdx /
                groupCount_;
        const int64_t endToken =
            totalTokens_ * (groupIdx + 1) /
                groupCount_;
        int64_t low = 0;
        int64_t high = batch_;
        while (low < high) {
            const int64_t middle =
                (low + high) >> 1;
            if (QueryEnd(middle) <= firstToken) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        int64_t seqIdx = low;
        int64_t token = firstToken;
        while (token < endToken &&
            seqIdx < batch_) {
            const int64_t seqStart =
                QueryStart(seqIdx);
            const int64_t seqEnd =
                QueryEnd(seqIdx);
            if (seqEnd <= token) {
                ++seqIdx;
                continue;
            }
            if (token < seqStart) {
                token = seqStart;
            }
            int64_t segmentEnd = seqEnd;
            if (segmentEnd > endToken) {
                segmentEnd = endToken;
            }
            if (segmentEnd <= token) {
                ++seqIdx;
                continue;
            }
            ProcessSegment(seqIdx, seqStart,
                seqEnd - seqStart,
                token - seqStart,
                segmentEnd - seqStart,
                dimStart);
            token = segmentEnd;
            if (token >= seqEnd) {
                ++seqIdx;
            }
        }
    }

    static constexpr int64_t kWidth = 4;
    static constexpr int64_t kHistory = 3;
    static constexpr int64_t kPlaneWidth = 64;
    static constexpr int64_t kPackedWidth = 128;
    static constexpr uint16_t kPackedBlockLen = 8;
    static constexpr int64_t kInt32PerDmaBlock = 8;
    static constexpr uint8_t kPlaneRepStride = 8;
    static constexpr uint8_t kPackedRepStride = 8;

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inputQueue_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> sourceBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> metadataBuf_;
    GlobalTensor<bfloat16_t> xGM_;
    GlobalTensor<bfloat16_t> stateGM_;
    GlobalTensor<bfloat16_t> weightGM_;
    GlobalTensor<bfloat16_t> biasGM_;
    GlobalTensor<bfloat16_t> outputGM_;
    GlobalTensor<int32_t> queryGM_;
    GlobalTensor<int32_t> acceptedGM_;
    GlobalTensor<int32_t> stateIndicesGM_;
    LocalTensor<int32_t> queryLocal_;
    LocalTensor<int32_t> acceptedLocal_;
    LocalTensor<int32_t> indicesLocal_;
    int64_t totalTokens_ = 0;
    int64_t batch_ = 0;
    int64_t dim_ = 0;
    int64_t stateLen_ = 0;
    int64_t cacheLines_ = 0;
    int64_t sourceRows_ = 0;
    int64_t groupCount_ = 1;
    int64_t metadataStride_ = 0;
    int64_t hasIndices_ = 0;
    int64_t padSlotId_ = -1;
};

// Feed four native 64-column Vector planes from one coalesced DMA row while
// keeping the BF16-rounded SiLU chain resident in local memory.
class CausalConv1dUpdateQuadPlaneSilu {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR convState, GM_ADDR weight, GM_ADDR bias,
        GM_ADDR queryStartLoc, GM_ADDR numAcceptedTokens,
        GM_ADDR convStateIndices, GM_ADDR output,
        const CausalConv1dUpdateTilingData* tilingData)
    {
        totalTokens_ = tilingData->totalTokens;
        batch_ = tilingData->batch;
        dim_ = tilingData->dim;
        stateLen_ = tilingData->stateLen;
        cacheLines_ = tilingData->cacheLines;
        dimBlockCount_ = tilingData->dimBlockNum;
        groupCount_ = tilingData->tokenBlockNum;
        taskCount_ = tilingData->taskNum;
        tileRows_ = tilingData->tokenTileRows;
        groupBaseRows_ = tilingData->blockFactor;
        hasAccepted_ =
            tilingData->hasNumAcceptedTokens;
        hasIndices_ =
            tilingData->hasConvStateIndices;
        padSlotId_ = tilingData->padSlotId;
        xGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(x));
        stateGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(convState));
        weightGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(weight));
        biasGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(bias));
        queryGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(queryStartLoc));
        if (numAcceptedTokens != nullptr) {
            acceptedGM_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(
                    numAcceptedTokens));
        }
        if (convStateIndices != nullptr) {
            stateIndicesGM_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(
                    convStateIndices));
        }
        outputGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(output));

        const int64_t inputElems =
            (tileRows_ + kHistory) * kPackedWidth;
        const int64_t planeSourceElems =
            (tileRows_ + kHistory) * kPlaneWidth;
        const int64_t planeOutputElems =
            tileRows_ * kPlaneWidth;
        pipe_.InitBuffer(inputQueue_, 2,
            inputElems * sizeof(bfloat16_t));
        pipe_.InitBuffer(calcBuf_,
            planeOutputElems * sizeof(float));
        pipe_.InitBuffer(sourceBuf_,
            planeSourceElems * sizeof(float));
        // Reserve the following bank span so parameter traffic does not
        // contend with the long-running activation stream.
        pipe_.InitBuffer(bankPadBuf_,
            planeOutputElems * sizeof(bfloat16_t));
        pipe_.InitBuffer(paramBuf_,
            (kWidth + 1) * kPackedWidth *
                sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const int64_t blockIdx =
            static_cast<int64_t>(GetBlockIdx());
        const int64_t blockNum =
            static_cast<int64_t>(GetBlockNum());
        for (int64_t taskIdx = blockIdx;
            taskIdx < taskCount_;
            taskIdx += blockNum) {
            int64_t groupIdx = 0;
            int64_t dimBlockIdx = taskIdx;
            while (dimBlockIdx >= dimBlockCount_) {
                dimBlockIdx -= dimBlockCount_;
                ++groupIdx;
            }
            ProcessTask(groupIdx,
                dimBlockIdx * kPackedWidth);
        }
    }

private:
    __aicore__ inline int64_t QueryStart(
        int64_t seqIdx) const
    {
        return static_cast<int64_t>(
            queryGM_.GetValue(
                static_cast<uint64_t>(seqIdx)));
    }

    __aicore__ inline int64_t QueryEnd(
        int64_t seqIdx) const
    {
        if (seqIdx + 1 >= batch_) {
            return totalTokens_;
        }
        return static_cast<int64_t>(
            queryGM_.GetValue(
                static_cast<uint64_t>(seqIdx + 1)));
    }

    __aicore__ inline int64_t StateLine(
        int64_t seqIdx) const
    {
        if (hasIndices_ == 0) {
            return seqIdx;
        }
        return static_cast<int64_t>(
            stateIndicesGM_.GetValue(
                static_cast<uint64_t>(
                    seqIdx)));
    }

    __aicore__ inline int64_t HistoryOffset(
        int64_t seqIdx) const
    {
        if (hasAccepted_ == 0) {
            return 0;
        }
        int64_t accepted =
            static_cast<int64_t>(
                acceptedGM_.GetValue(
                    static_cast<uint64_t>(
                        seqIdx)));
        if (accepted < 1) {
            accepted = 1;
        }
        const int64_t maxAccepted =
            stateLen_ - kWidth + 2;
        if (accepted >= maxAccepted) {
            accepted = maxAccepted;
        }
        return accepted - 1;
    }

    __aicore__ inline void LoadParams(
        int64_t dimStart)
    {
        LocalTensor<bfloat16_t> raw =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        const DataCopyParams weightCopy {
            static_cast<uint16_t>(kWidth),
            kPackedBlockLen,
            static_cast<uint16_t>(
                (dim_ - kPackedWidth) / 16),
            0
        };
        DataCopy(raw, weightGM_[dimStart],
            weightCopy);
        DataCopy(raw[kWidth * kPackedWidth],
            biasGM_[dimStart],
            static_cast<uint32_t>(
                kPackedWidth));
        inputQueue_.EnQue(raw);
        raw = inputQueue_.
            DeQue<bfloat16_t>();
        LocalTensor<float> params =
            paramBuf_.Get<float>();
        Cast<float, bfloat16_t>(params, raw,
            RoundMode::CAST_NONE,
            static_cast<uint32_t>(
                (kWidth + 1) *
                    kPackedWidth));
        PipeBarrier<PIPE_V>();
        inputQueue_.FreeTensor(raw);
    }

    __aicore__ inline void LoadXRows(
        LocalTensor<bfloat16_t>& dst,
        int64_t firstToken, int64_t rows,
        int64_t dimStart)
    {
        const DataCopyParams copy {
            static_cast<uint16_t>(rows),
            kPackedBlockLen,
            static_cast<uint16_t>(
                (dim_ - kPackedWidth) / 16),
            0
        };
        DataCopy(dst,
            xGM_[firstToken * dim_ + dimStart],
            copy);
    }

    __aicore__ inline void StoreRows(
        int64_t firstToken,
        LocalTensor<bfloat16_t>& src,
        int64_t rows, int64_t dimStart)
    {
        const DataCopyParams copy {
            static_cast<uint16_t>(rows),
            kPackedBlockLen, 0,
            static_cast<uint16_t>(
                (dim_ - kPackedWidth) / 16)
        };
        DataCopy(
            outputGM_[firstToken * dim_ +
                dimStart],
            src, copy);
    }

    __aicore__ inline void CopyInput(
        int64_t firstToken, int64_t rows,
        int64_t dimStart)
    {
        int64_t copied = 0;
        while (copied < rows) {
            int64_t chunkRows = rows - copied;
            if (chunkRows > tileRows_) {
                chunkRows = tileRows_;
            }
            LocalTensor<bfloat16_t> input =
                inputQueue_.
                    AllocTensor<bfloat16_t>();
            LoadXRows(input,
                firstToken + copied,
                chunkRows, dimStart);
            inputQueue_.EnQue(input);
            input = inputQueue_.
                DeQue<bfloat16_t>();
            SetFlag<HardEvent::MTE2_MTE3>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(
                EVENT_ID0);
            StoreRows(firstToken + copied,
                input, chunkRows, dimStart);
            SetFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            inputQueue_.FreeTensor(input);
            copied += chunkRows;
        }
    }

    __aicore__ inline void LoadSource(
        LocalTensor<bfloat16_t>& input,
        int64_t seqStart, int64_t localToken,
        int64_t rows, int64_t stateLine,
        int64_t historyOffset,
        int64_t dimStart)
    {
        if (localToken == 0) {
            const DataCopyParams stateCopy {
                static_cast<uint16_t>(1),
                kPackedBlockLen,
                static_cast<uint16_t>(
                    (dim_ - kPackedWidth) / 16),
                0
            };
            DataCopy(input,
                stateGM_[(stateLine * stateLen_ +
                    historyOffset) * dim_ +
                    dimStart],
                stateCopy);
            LocalTensor<bfloat16_t> xPart =
                input[kPackedWidth];
            LoadXRows(xPart, seqStart,
                rows, dimStart);
        } else {
            LoadXRows(input,
                seqStart + localToken -
                    kHistory,
                rows + kHistory, dimStart);
        }
    }

    __aicore__ inline void ProcessSegment(
        int64_t seqIdx, int64_t seqStart,
        int64_t tokenBegin, int64_t tokenEnd,
        int64_t dimStart)
    {
        const int64_t stateLine =
            StateLine(seqIdx);
        if (stateLine == padSlotId_ ||
            stateLine < 0 ||
            stateLine >= cacheLines_) {
            CopyInput(seqStart + tokenBegin,
                tokenEnd - tokenBegin,
                dimStart);
            return;
        }

        const int64_t historyOffset =
            HistoryOffset(seqIdx);

        LocalTensor<float> params =
            paramBuf_.Get<float>();
        LocalTensor<float> source =
            sourceBuf_.Get<float>();
        LocalTensor<float> calc =
            calcBuf_.Get<float>();
        LocalTensor<bfloat16_t> rounded =
            bankPadBuf_.Get<bfloat16_t>();
        const UnaryRepeatParams unpack {
            1, 1, kFloatPlaneRepStride,
            kBf16RowRepStride
        };
        const UnaryRepeatParams pack {
            1, 1, kBf16RowRepStride,
            kFloatPlaneRepStride
        };
        const CopyRepeatParams bias {
            1, 1, kFloatPlaneRepStride, 0
        };
        const BinaryRepeatParams fma {
            1, 1, 1, kFloatPlaneRepStride,
            kFloatPlaneRepStride, 0
        };

        int64_t localToken = tokenBegin;
        int64_t currentRows =
            tokenEnd - localToken;
        if (currentRows > tileRows_) {
            currentRows = tileRows_;
        }
        LocalTensor<bfloat16_t> firstInput =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        LoadSource(firstInput, seqStart,
            localToken, currentRows, stateLine,
            historyOffset, dimStart);
        inputQueue_.EnQue(firstInput);
        while (localToken < tokenEnd) {
            const int64_t rows = currentRows;
            LocalTensor<bfloat16_t> input =
                inputQueue_.
                    DeQue<bfloat16_t>();
            const int64_t nextLocalToken =
                localToken + rows;
            int64_t nextRows =
                tokenEnd - nextLocalToken;
            if (nextRows > tileRows_) {
                nextRows = tileRows_;
            }
            if (nextRows > 0) {
                LocalTensor<bfloat16_t> next =
                    inputQueue_.
                        AllocTensor<bfloat16_t>();
                LoadSource(next, seqStart,
                    nextLocalToken, nextRows,
                    stateLine, historyOffset,
                    dimStart);
                inputQueue_.EnQue(next);
            }

            const uint8_t sourceRepeats =
                static_cast<uint8_t>(
                    rows + kHistory);
            const uint8_t outputRepeats =
                static_cast<uint8_t>(rows);
            const uint32_t planeElements =
                static_cast<uint32_t>(
                    rows * kPlaneWidth);
            for (int64_t planeStart = 0;
                planeStart < kPackedWidth;
                planeStart += kPlaneWidth) {
                Cast<float, bfloat16_t>(source,
                    input[planeStart],
                    RoundMode::CAST_NONE,
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    sourceRepeats, unpack);
                Copy<float>(calc,
                    params[kWidth *
                        kPackedWidth +
                        planeStart],
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, bias);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float>(calc,
                    source,
                    params[planeStart],
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, fma);
                PipeBarrier<PIPE_V>();
                MulAddDst<float, float>(calc,
                    source[kPlaneWidth],
                    params[kPackedWidth +
                        planeStart],
                    static_cast<uint64_t>(
                        kPlaneWidth),
                        outputRepeats, fma);
                PipeBarrier<PIPE_V>();
                Cast<bfloat16_t, float>(
                    rounded, calc,
                    RoundMode::CAST_RINT,
                    planeElements);
                PipeBarrier<PIPE_V>();
                Cast<float, bfloat16_t>(
                    calc, rounded,
                    RoundMode::CAST_NONE,
                    planeElements);
                PipeBarrier<PIPE_V>();
                Silu<float>(source, calc,
                    planeElements);
                Cast<bfloat16_t, float>(
                    input[planeStart], source,
                    RoundMode::CAST_RINT,
                    static_cast<uint64_t>(
                        kPlaneWidth),
                    outputRepeats, pack);
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_MTE3>(
                EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(
                EVENT_ID0);
            StoreRows(seqStart + localToken,
                input, rows, dimStart);
            SetFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(
                EVENT_ID0);
            inputQueue_.FreeTensor(input);
            localToken = nextLocalToken;
            currentRows = nextRows;
        }
    }

    __aicore__ inline void UpdateState(
        int64_t seqIdx, int64_t seqStart,
        int64_t seqCount, int64_t dimStart)
    {
        const int64_t stateLine =
            StateLine(seqIdx);
        if (seqCount <= 0 ||
            stateLine == padSlotId_ ||
            stateLine < 0 ||
            stateLine >= cacheLines_) {
            return;
        }
        LocalTensor<bfloat16_t> lastRow =
            inputQueue_.
                AllocTensor<bfloat16_t>();
        LoadXRows(lastRow,
            seqStart + seqCount - 1,
            1, dimStart);
        inputQueue_.EnQue(lastRow);
        lastRow = inputQueue_.
            DeQue<bfloat16_t>();
        SetFlag<HardEvent::MTE2_MTE3>(
            EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(
            EVENT_ID0);
        DataCopy(
            stateGM_[stateLine * stateLen_ *
                dim_ + dimStart],
            lastRow,
            static_cast<uint32_t>(
                kPackedWidth));
        SetFlag<HardEvent::MTE3_MTE2>(
            EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(
            EVENT_ID0);
        inputQueue_.FreeTensor(lastRow);
    }

    __aicore__ inline void ProcessTask(
        int64_t groupIdx, int64_t dimStart)
    {
        LoadParams(dimStart);
        if (hasAccepted_ == 0 &&
            hasIndices_ == 0) {
            // The ordinary width-2 API maps sequence i to cache line i.
            // Sequence groups therefore have exclusive state ownership and
            // can update the final history row without synchronization.
            const int64_t firstSeq =
                batch_ * groupIdx /
                    groupCount_;
            const int64_t endSeq =
                batch_ * (groupIdx + 1) /
                    groupCount_;
            for (int64_t seqIdx = firstSeq;
                seqIdx < endSeq; ++seqIdx) {
                const int64_t seqStart =
                    QueryStart(seqIdx);
                const int64_t seqEnd =
                    QueryEnd(seqIdx);
                if (seqEnd <= seqStart) {
                    continue;
                }
                ProcessSegment(seqIdx, seqStart,
                    0, seqEnd - seqStart,
                    dimStart);
                UpdateState(seqIdx, seqStart,
                    seqEnd - seqStart,
                    dimStart);
            }
            return;
        }

        const int64_t remainder =
            totalTokens_ -
                groupBaseRows_ * groupCount_;
        const int64_t firstToken =
            groupIdx * groupBaseRows_ +
            (groupIdx < remainder ?
                groupIdx : remainder);
        const int64_t endToken =
            firstToken + groupBaseRows_ +
            (groupIdx < remainder ? 1 : 0);

        int64_t seqIdx =
            batch_ * groupIdx / groupCount_;
        int64_t seqStart =
            QueryStart(seqIdx);
        while (seqIdx > 0 &&
            seqStart > firstToken) {
            --seqIdx;
            seqStart = QueryStart(seqIdx);
        }
        int64_t seqEnd = QueryEnd(seqIdx);
        while (seqIdx < batch_ &&
            seqEnd <= firstToken) {
            ++seqIdx;
            seqStart = seqEnd;
            if (seqIdx < batch_) {
                seqEnd = QueryEnd(seqIdx);
            }
        }
        int64_t token = firstToken;
        while (token < endToken &&
            seqIdx < batch_) {
            if (seqEnd <= token) {
                ++seqIdx;
                seqStart = seqEnd;
                if (seqIdx < batch_) {
                    seqEnd = QueryEnd(seqIdx);
                }
                continue;
            }
            if (token < seqStart) {
                token = seqStart;
            }
            int64_t segmentEnd = seqEnd;
            if (segmentEnd > endToken) {
                segmentEnd = endToken;
            }
            if (segmentEnd <= token) {
                ++seqIdx;
                continue;
            }
            ProcessSegment(seqIdx, seqStart,
                token - seqStart,
                segmentEnd - seqStart,
                dimStart);
            token = segmentEnd;
            ++seqIdx;
            seqStart = seqEnd;
            if (seqIdx < batch_) {
                seqEnd = QueryEnd(seqIdx);
            }
        }
    }

    static constexpr int64_t kWidth = 2;
    static constexpr int64_t kHistory = 1;
    static constexpr int64_t kPackedWidth = 256;
    static constexpr int64_t kPlaneWidth = 64;
    static constexpr uint16_t kPackedBlockLen = 16;
    static constexpr uint8_t kBf16RowRepStride = 16;
    static constexpr uint8_t kFloatPlaneRepStride = 8;

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> sourceBuf_;
    TBuf<TPosition::VECCALC> bankPadBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    GlobalTensor<bfloat16_t> xGM_;
    GlobalTensor<bfloat16_t> stateGM_;
    GlobalTensor<bfloat16_t> weightGM_;
    GlobalTensor<bfloat16_t> biasGM_;
    GlobalTensor<bfloat16_t> outputGM_;
    GlobalTensor<int32_t> queryGM_;
    GlobalTensor<int32_t> acceptedGM_;
    GlobalTensor<int32_t> stateIndicesGM_;
    int64_t totalTokens_ = 0;
    int64_t batch_ = 0;
    int64_t dim_ = 0;
    int64_t stateLen_ = 0;
    int64_t cacheLines_ = 0;
    int64_t dimBlockCount_ = 1;
    int64_t groupCount_ = 1;
    int64_t taskCount_ = 0;
    int64_t tileRows_ = 0;
    int64_t groupBaseRows_ = 0;
    int64_t hasAccepted_ = 0;
    int64_t hasIndices_ = 0;
    int64_t padSlotId_ = -1;
};

template <typename T, uint32_t PATH_ID>
class CausalConv1dUpdate {
public:
    __aicore__ inline CausalConv1dUpdate(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR conv_state, GM_ADDR weight, GM_ADDR bias, GM_ADDR query_start_loc, GM_ADDR num_accepted_tokens, GM_ADDR conv_state_indices, GM_ADDR output, const CausalConv1dUpdateTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t SeqStart(int64_t seqIdx) const;
    __aicore__ inline int64_t SeqEnd(int64_t seqIdx) const;
    __aicore__ inline int64_t StateLine(int64_t seqIdx) const;
    __aicore__ inline bool CanUseContiguousRowTiles(
        int64_t dimStart, int64_t dimCount,
        int64_t tokenRows) const;
    __aicore__ inline uint64_t XOffset(int64_t tokenIdx, int64_t dimIdx) const;
    __aicore__ inline uint64_t StateOffset(int64_t stateLine, int64_t statePos, int64_t dimIdx) const;
    __aicore__ inline uint64_t WeightOffset(int64_t widthIdx, int64_t dimIdx) const;
    __aicore__ inline float ReadState(int64_t stateLine, int64_t statePos, int64_t dimIdx) const;
    __aicore__ inline float ReadX(int64_t tokenIdx, int64_t dimIdx) const;
    __aicore__ inline float ReadXCat(int64_t seqStart, int64_t seqCount, int64_t stateLine, int64_t xCatPos, int64_t dimIdx, int64_t historyOffset) const;
    __aicore__ inline int64_t AcceptedHistoryOffset(int64_t seqIdx) const;
    __aicore__ inline void CacheWeights(int64_t dimStart, int64_t dimCount);
    __aicore__ inline void CacheBias(int64_t dimStart, int64_t dimCount);
    __aicore__ inline void ProcessVectorTiles(int64_t seqStart, int64_t seqCount, int64_t tokenBegin, int64_t tokenEnd, int64_t stateLine, int64_t dimStart, int64_t dimCount, int64_t historyOffset);
    template <int64_t WIDTH, bool APPLY_SILU>
    __aicore__ inline void ProcessContiguousRowTiles(
        int64_t seqStart, int64_t tokenBegin, int64_t tokenEnd,
        int64_t stateLine, int64_t dimStart, int64_t dimCount,
        int64_t historyOffset);
    __aicore__ inline void DispatchContiguousRowTiles(
        int64_t seqStart, int64_t tokenBegin, int64_t tokenEnd,
        int64_t stateLine, int64_t dimStart, int64_t dimCount,
        int64_t historyOffset);
    __aicore__ inline void StoreOutputBlock(LocalTensor<T>& dstLocal, LocalTensor<float>& srcLocal, int64_t dimCount, int64_t localToken);
    __aicore__ inline void WriteOutputBlock(int64_t tokenIdx, int64_t dimStart, int64_t dimCount, int64_t localToken);
    __aicore__ inline void CopyInputRange(int64_t seqStart, int64_t seqEnd, int64_t dimStart, int64_t dimCount);
    __aicore__ inline void LoadXRows(LocalTensor<T>& dstLocal, int64_t firstToken, int64_t rows, int64_t dimStart, int64_t dimCount);
    __aicore__ inline void StoreOutputRows(int64_t firstToken, LocalTensor<T>& srcLocal, int64_t rows, int64_t dimStart, int64_t dimCount);
    __aicore__ inline void UpdateState(int64_t seqStart, int64_t seqCount, int64_t stateLine, int64_t dimStart, int64_t dimCount, int64_t historyOffset, bool specMode);
    __aicore__ inline void ComputeTokenVector(int64_t seqStart, int64_t seqCount, int64_t localToken, int64_t stateLine, int64_t dimStart, int64_t dimCount, int64_t historyOffset);
    __aicore__ inline void ProcessSequence(int64_t seqIdx, int64_t tokenBlockIdx, int64_t dimStart, int64_t dimCount, bool reuseCachedParams = false, bool deferStateUpdate = false);
    __aicore__ inline void UpdateSequenceState(
        int64_t seqIdx, int64_t dimStart, int64_t dimCount);
    __aicore__ inline void UpdateIndexedStateGroup(
        int64_t ownerSeq, int64_t dimStart, int64_t dimCount);
    __aicore__ inline void ProcessTask(
        int64_t taskIdx, bool reuseCachedParams = false);
    __aicore__ inline void ProcessTokenFeatureShards();
    __aicore__ inline void ProcessStateSafeFeatureBlocks();

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> actBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> inputBuf_;
    TBuf<TPosition::VECCALC> weightBuf_;
    TBuf<TPosition::VECCALC> xFloatBuf_;
    TBuf<TPosition::VECCALC> wFloatBuf_;
    TBuf<TPosition::VECCALC> hist0Buf_;
    TBuf<TPosition::VECCALC> hist1Buf_;
    TBuf<TPosition::VECCALC> hist2Buf_;
    TBuf<TPosition::VECCALC> biasBuf_;
    TQue<QuePosition::VECIN, 2> xQueue_;
    TQue<QuePosition::VECOUT, 2> yQueue_;

    GlobalTensor<T> xGM_;
    GlobalTensor<T> convStateGM_;
    GlobalTensor<T> weightGM_;
    GlobalTensor<T> biasGM_;
    GlobalTensor<T> outputGM_;
    GlobalTensor<int32_t> queryStartLocGM_;
    GlobalTensor<int32_t> numAcceptedTokensGM_;
    GlobalTensor<int32_t> convStateIndicesGM_;

    int64_t blockFactor_ = 1;
    int64_t ubFactor_ = 16;
    int64_t taskNum_ = 0;
    int64_t xDimNum_ = 2;
    int64_t batch_ = 1;
    int64_t totalTokens_ = 0;
    int64_t seqLen_ = 1;
    int64_t dim_ = 0;
    int64_t cacheLines_ = 0;
    int64_t stateLen_ = 0;
    int64_t width_ = 0;
    int64_t dimBlockNum_ = 1;
    int64_t tokenBlockNum_ = 1;
    int64_t tokenTileRows_ = 1;
    int64_t queueDepth_ = 1;
    int64_t hasBias_ = 0;
    int64_t hasQueryStartLoc_ = 0;
    int64_t hasNumAcceptedTokens_ = 0;
    int64_t hasConvStateIndices_ = 0;
    int64_t useActivation_ = 0;
    int64_t padSlotId_ = -1;
    int64_t stateLayout_ = 0;
    int64_t weightLayout_ = 0;
    int64_t bypassOutputCache_ = 0;
    int64_t scheduleMode_ = 0;
    int64_t cachedWeights_ = 0;
};

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::Init(GM_ADDR x, GM_ADDR conv_state, GM_ADDR weight, GM_ADDR bias, GM_ADDR query_start_loc, GM_ADDR num_accepted_tokens, GM_ADDR conv_state_indices, GM_ADDR output, const CausalConv1dUpdateTilingData* tilingData)
{
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;
    taskNum_ = tilingData->taskNum;
    xDimNum_ = tilingData->xDimNum;
    batch_ = tilingData->batch;
    totalTokens_ = tilingData->totalTokens;
    seqLen_ = tilingData->seqLen;
    dim_ = tilingData->dim;
    cacheLines_ = tilingData->cacheLines;
    stateLen_ = tilingData->stateLen;
    width_ = tilingData->width;
    dimBlockNum_ = tilingData->dimBlockNum;
    tokenBlockNum_ = tilingData->tokenBlockNum;
    tokenTileRows_ = tilingData->tokenTileRows;
    queueDepth_ = tilingData->queueDepth;
    hasBias_ = tilingData->hasBias;
    hasQueryStartLoc_ = tilingData->hasQueryStartLoc;
    hasNumAcceptedTokens_ = tilingData->hasNumAcceptedTokens;
    hasConvStateIndices_ = tilingData->hasConvStateIndices;
    useActivation_ = tilingData->useActivation;
    padSlotId_ = tilingData->padSlotId;
    stateLayout_ = tilingData->stateLayout;
    weightLayout_ = tilingData->weightLayout;
    bypassOutputCache_ =
        tilingData->bypassOutputCache;
    scheduleMode_ = tilingData->scheduleMode;
    if (ubFactor_ <= 0) {
        ubFactor_ = 16;
    }
    if (blockFactor_ <= 0) {
        blockFactor_ = 1;
    }
    if (tokenTileRows_ <= 0) {
        tokenTileRows_ = 1;
    }
    if (tokenBlockNum_ <= 0) {
        tokenBlockNum_ = 1;
    }
    if (queueDepth_ < 1 || queueDepth_ > 2) {
        queueDepth_ = 1;
    }

    xGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    convStateGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(conv_state));
    weightGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    const bool useStreamingOutput =
        stateLayout_ == 0 && weightLayout_ == 0 &&
        bypassOutputCache_ != 0;
    if (useStreamingOutput) {
        // Long varlen workloads stream write-once output in sub-cache-line
        // feature fragments. Bypass L2 write allocation without changing the
        // cached input path.
        outputGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    if (bias != nullptr) {
        biasGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(bias));
    } else {
        hasBias_ = 0;
    }
    if (query_start_loc != nullptr) {
        queryStartLocGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(query_start_loc));
    } else {
        hasQueryStartLoc_ = 0;
    }
    if (num_accepted_tokens != nullptr) {
        numAcceptedTokensGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_accepted_tokens));
    } else {
        hasNumAcceptedTokens_ = 0;
    }
    if (conv_state_indices != nullptr) {
        convStateIndicesGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(conv_state_indices));
    } else {
        hasConvStateIndices_ = 0;
    }

    const int64_t dynamicDim = ubFactor_;
    const int64_t vectorTileElems = dynamicDim * tokenTileRows_;
    const int64_t staticFeatureElems = ubFactor_;
    pipe.InitBuffer(calcBuf_, vectorTileElems * sizeof(float));
    pipe.InitBuffer(actBuf_, vectorTileElems * sizeof(float));
    pipe.InitBuffer(outBuf_, staticFeatureElems * sizeof(T));
    pipe.InitBuffer(inputBuf_, staticFeatureElems * sizeof(T));
    pipe.InitBuffer(weightBuf_, ubFactor_ * sizeof(T));
    pipe.InitBuffer(xFloatBuf_, staticFeatureElems * sizeof(float));
    pipe.InitBuffer(wFloatBuf_, staticFeatureElems * sizeof(float));
    pipe.InitBuffer(hist0Buf_, staticFeatureElems * sizeof(float));
    pipe.InitBuffer(hist1Buf_, staticFeatureElems * sizeof(float));
    pipe.InitBuffer(hist2Buf_, staticFeatureElems * sizeof(float));
    pipe.InitBuffer(biasBuf_, staticFeatureElems * sizeof(float));
    pipe.InitBuffer(xQueue_, static_cast<uint8_t>(queueDepth_),
        vectorTileElems * sizeof(T));
    const uint8_t outputQueueDepth =
        static_cast<uint8_t>(tilingData->outputQueueDepth);
    pipe.InitBuffer(yQueue_, outputQueueDepth,
        vectorTileElems * sizeof(T));
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline int64_t CausalConv1dUpdate<T, PATH_ID>::SeqStart(int64_t seqIdx) const
{
    if (hasQueryStartLoc_ != 0) {
        return static_cast<int64_t>(queryStartLocGM_.GetValue(static_cast<uint64_t>(seqIdx)));
    }
    if (xDimNum_ == 3) {
        return seqIdx * seqLen_;
    }
    return seqIdx;
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline int64_t CausalConv1dUpdate<T, PATH_ID>::SeqEnd(int64_t seqIdx) const
{
    if (hasQueryStartLoc_ != 0) {
        return static_cast<int64_t>(queryStartLocGM_.GetValue(static_cast<uint64_t>(seqIdx + 1)));
    }
    return SeqStart(seqIdx) + (xDimNum_ == 3 ? seqLen_ : 1);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline int64_t CausalConv1dUpdate<T, PATH_ID>::StateLine(int64_t seqIdx) const
{
    int64_t rawStateLine = seqIdx;
    if (hasConvStateIndices_ != 0) {
        rawStateLine = static_cast<int64_t>(
            convStateIndicesGM_.GetValue(static_cast<uint64_t>(seqIdx)));
    }
    return rawStateLine;
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline bool
CausalConv1dUpdate<T, PATH_ID>::CanUseContiguousRowTiles(
    int64_t dimStart, int64_t dimCount,
    int64_t tokenRows) const
{
    const int64_t historyLen = width_ - 1;
    const bool wholeFeatureRow =
        dimStart == 0 && dimCount == dim_;
    const bool enoughWorkToAmortizeFeatureSplit =
        tokenRows > MAX_VECTOR_REPEAT;
    return stateLayout_ == 0 && weightLayout_ == 0 &&
        dimStart % DMA_FEATURE_ALIGNMENT == 0 &&
        dimCount >= DMA_FEATURE_ALIGNMENT &&
        dimCount % DMA_FEATURE_ALIGNMENT == 0 &&
        dimCount <=
            MAX_CONTIGUOUS_VECTOR_SEGMENTS *
                VECTOR_FP32_LANES &&
        (wholeFeatureRow ||
            enoughWorkToAmortizeFeatureSplit) &&
        tokenTileRows_ > historyLen;
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline uint64_t CausalConv1dUpdate<T, PATH_ID>::XOffset(int64_t tokenIdx, int64_t dimIdx) const
{
    return static_cast<uint64_t>(tokenIdx * dim_ + dimIdx);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline uint64_t CausalConv1dUpdate<T, PATH_ID>::StateOffset(int64_t stateLine, int64_t statePos, int64_t dimIdx) const
{
    if (stateLayout_ == 0) {
        return static_cast<uint64_t>((stateLine * stateLen_ + statePos) * dim_ + dimIdx);
    }
    return static_cast<uint64_t>((stateLine * dim_ + dimIdx) * stateLen_ + statePos);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline uint64_t CausalConv1dUpdate<T, PATH_ID>::WeightOffset(int64_t widthIdx, int64_t dimIdx) const
{
    if (weightLayout_ == 0) {
        return static_cast<uint64_t>(widthIdx * dim_ + dimIdx);
    }
    return static_cast<uint64_t>(dimIdx * width_ + widthIdx);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline float CausalConv1dUpdate<T, PATH_ID>::ReadState(int64_t stateLine, int64_t statePos, int64_t dimIdx) const
{
    if (statePos < 0 || statePos >= stateLen_ || stateLine < 0 || stateLine >= cacheLines_) {
        return 0.0f;
    }
    return ScalarToFloat(convStateGM_.GetValue(StateOffset(stateLine, statePos, dimIdx)));
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline float CausalConv1dUpdate<T, PATH_ID>::ReadX(int64_t tokenIdx, int64_t dimIdx) const
{
    if (tokenIdx < 0 || tokenIdx >= totalTokens_) {
        return 0.0f;
    }
    return ScalarToFloat(xGM_.GetValue(XOffset(tokenIdx, dimIdx)));
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline float CausalConv1dUpdate<T, PATH_ID>::ReadXCat(int64_t seqStart, int64_t seqCount, int64_t stateLine, int64_t xCatPos, int64_t dimIdx, int64_t historyOffset) const
{
    const int64_t historyLen = width_ - 1;
    if (xCatPos < historyLen) {
        return ReadState(stateLine, historyOffset + xCatPos, dimIdx);
    }
    const int64_t tokenOffset = xCatPos - historyLen;
    if (tokenOffset < 0 || tokenOffset >= seqCount) {
        return 0.0f;
    }
    return ReadX(seqStart + tokenOffset, dimIdx);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline int64_t CausalConv1dUpdate<T, PATH_ID>::AcceptedHistoryOffset(int64_t seqIdx) const
{
    int64_t accepted = static_cast<int64_t>(
        numAcceptedTokensGM_.GetValue(static_cast<uint64_t>(seqIdx)));
    const int64_t maxAccepted = stateLen_ - width_ + 2;
    if (accepted >= maxAccepted) {
        accepted = maxAccepted;
    }
    int64_t historyOffset = accepted - 1;
    if (historyOffset < 0) {
        historyOffset = 0;
    }
    return historyOffset;
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::CacheWeights(int64_t dimStart, int64_t dimCount)
{
    LocalTensor<float> weight0Local = hist0Buf_.Get<float>();
    LocalTensor<float> weight1Local = hist1Buf_.Get<float>();
    LocalTensor<float> weight2Local = hist2Buf_.Get<float>();
    LocalTensor<float> weight3Local = wFloatBuf_.Get<float>();
    LocalTensor<float> biasLocal = biasBuf_.Get<float>();
    LocalTensor<T> paramLocal = xQueue_.AllocTensor<T>();

    if (dimCount == dim_) {
        DataCopy(paramLocal, weightGM_[WeightOffset(0, dimStart)],
            static_cast<uint32_t>(width_ * dimCount));
    } else {
        const DataCopyParams weightCopy {
            static_cast<uint16_t>(width_),
            static_cast<uint16_t>(dimCount / 16),
            static_cast<uint16_t>((dim_ - dimCount) / 16),
            0
        };
        DataCopy(paramLocal, weightGM_[WeightOffset(0, dimStart)], weightCopy);
    }
    if (hasBias_ != 0) {
        DataCopy(paramLocal[width_ * dimCount], biasGM_[static_cast<uint64_t>(dimStart)],
            static_cast<uint32_t>(dimCount));
    }
    xQueue_.EnQue(paramLocal);
    paramLocal = xQueue_.DeQue<T>();

    if constexpr (PATH_ID != 1) {
        if (width_ >= 1) {
            Cast<float, T>(weight0Local, paramLocal, RoundMode::CAST_NONE,
                static_cast<uint32_t>(dimCount));
        }
        if (width_ >= 2) {
            Cast<float, T>(weight1Local, paramLocal[dimCount], RoundMode::CAST_NONE,
                static_cast<uint32_t>(dimCount));
        }
        if (width_ >= 3) {
            Cast<float, T>(weight2Local, paramLocal[2 * dimCount], RoundMode::CAST_NONE,
                static_cast<uint32_t>(dimCount));
        }
        if (width_ >= 4) {
            Cast<float, T>(weight3Local, paramLocal[3 * dimCount], RoundMode::CAST_NONE,
                static_cast<uint32_t>(dimCount));
        }
        if (hasBias_ != 0) {
            Cast<float, T>(biasLocal, paramLocal[width_ * dimCount], RoundMode::CAST_NONE,
                static_cast<uint32_t>(dimCount));
        }
    } else {
        if (width_ >= 1) {
            Adds<float>(weight0Local, paramLocal, 0.0f, static_cast<uint32_t>(dimCount));
        }
        if (width_ >= 2) {
            Adds<float>(weight1Local, paramLocal[dimCount], 0.0f,
                static_cast<uint32_t>(dimCount));
        }
        if (width_ >= 3) {
            Adds<float>(weight2Local, paramLocal[2 * dimCount], 0.0f,
                static_cast<uint32_t>(dimCount));
        }
        if (width_ >= 4) {
            Adds<float>(weight3Local, paramLocal[3 * dimCount], 0.0f,
                static_cast<uint32_t>(dimCount));
        }
        if (hasBias_ != 0) {
            Adds<float>(biasLocal, paramLocal[width_ * dimCount], 0.0f,
                static_cast<uint32_t>(dimCount));
        }
    }
    PipeBarrier<PIPE_V>();
    xQueue_.FreeTensor(paramLocal);
    cachedWeights_ = 1;
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::CacheBias(int64_t dimStart, int64_t dimCount)
{
    if (hasBias_ == 0) {
        return;
    }
    if (cachedWeights_ == 1 && weightLayout_ == 0) {
        return;
    }
    LocalTensor<float> biasLocal = biasBuf_.Get<float>();
    LocalTensor<T> inputLocal = inputBuf_.Get<T>();
    LoadBlockToFloat(biasLocal, inputLocal, biasGM_, static_cast<uint64_t>(dimStart), dimCount);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::StoreOutputBlock(LocalTensor<T>& dstLocal, LocalTensor<float>& srcLocal, int64_t dimCount, int64_t localToken)
{
    (void)localToken;
    StoreFloatBlock(dstLocal, srcLocal, dimCount);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::WriteOutputBlock(int64_t tokenIdx, int64_t dimStart, int64_t dimCount, int64_t localToken)
{
    LocalTensor<float> calcLocal = calcBuf_.Get<float>();
    LocalTensor<float> actLocal = actBuf_.Get<float>();
    LocalTensor<T> outLocal = outBuf_.Get<T>();
    if (useActivation_ != 0) {
        StoreOutputBlock(outLocal, calcLocal, dimCount, localToken);
        LocalBlockToFloat(calcLocal, outLocal, dimCount);
        Silu<float>(actLocal, calcLocal, static_cast<uint32_t>(dimCount));
        PipeBarrier<PIPE_ALL>();
        StoreOutputBlock(outLocal, actLocal, dimCount, localToken);
    } else {
        StoreOutputBlock(outLocal, calcLocal, dimCount, localToken);
    }
    DataCopy(outputGM_[XOffset(tokenIdx, dimStart)], outLocal, static_cast<uint32_t>(dimCount));
    PipeBarrier<PIPE_ALL>();
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::CopyInputRange(int64_t seqStart, int64_t seqEnd, int64_t dimStart, int64_t dimCount)
{
    LocalTensor<T> outLocal = outBuf_.Get<T>();
    for (int64_t tokenIdx = seqStart; tokenIdx < seqEnd; ++tokenIdx) {
        DataCopy(outLocal, xGM_[XOffset(tokenIdx, dimStart)], static_cast<uint32_t>(dimCount));
        PipeBarrier<PIPE_ALL>();
        DataCopy(outputGM_[XOffset(tokenIdx, dimStart)], outLocal, static_cast<uint32_t>(dimCount));
        PipeBarrier<PIPE_ALL>();
    }
}

// A feature tile is contiguous within a token but is separated from the next
// token by the remainder of the original feature dimension.  Use 2D DMA for
// feature-split tasks so a vector tile never reads through an adjacent row.
template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::LoadXRows(LocalTensor<T>& dstLocal, int64_t firstToken, int64_t rows, int64_t dimStart, int64_t dimCount)
{
    if (dimCount == dim_) {
        DataCopy(dstLocal, xGM_[XOffset(firstToken, dimStart)], static_cast<uint32_t>(rows * dimCount));
        return;
    }
    const uint16_t blockCount = static_cast<uint16_t>(rows);
    const uint16_t blockLen = static_cast<uint16_t>(dimCount / 16);
    const uint16_t srcGap = static_cast<uint16_t>((dim_ - dimCount) / 16);
    const DataCopyParams copyParams {blockCount, blockLen, srcGap, 0};
    DataCopy(dstLocal, xGM_[XOffset(firstToken, dimStart)], copyParams);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::StoreOutputRows(int64_t firstToken, LocalTensor<T>& srcLocal, int64_t rows, int64_t dimStart, int64_t dimCount)
{
    if (dimCount == dim_) {
        DataCopy(outputGM_[XOffset(firstToken, dimStart)], srcLocal, static_cast<uint32_t>(rows * dimCount));
        return;
    }
    const uint16_t blockCount = static_cast<uint16_t>(rows);
    const uint16_t blockLen = static_cast<uint16_t>(dimCount / 16);
    const uint16_t dstGap = static_cast<uint16_t>((dim_ - dimCount) / 16);
    const DataCopyParams copyParams {blockCount, blockLen, 0, dstGap};
    DataCopy(outputGM_[XOffset(firstToken, dimStart)], srcLocal, copyParams);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::UpdateState(int64_t seqStart, int64_t seqCount, int64_t stateLine, int64_t dimStart, int64_t dimCount, int64_t historyOffset, bool specMode)
{
    LocalTensor<T> outLocal = outBuf_.Get<T>();
    const int64_t historyLen = width_ - 1;
    int64_t copyCount = historyLen;
    if (specMode) {
        copyCount = historyLen + seqCount;
        if (copyCount > stateLen_ + 1) {
            copyCount = stateLen_ + 1;
        }
        copyCount -= 1;
    }
    if (copyCount > stateLen_) {
        copyCount = stateLen_;
    }

    // In speculative mode, the first historyLen-1 cache rows are retained
    // and the rest comes from a contiguous prefix of x.  Copy the prefix
    // rows normally, then use a single 2-D DMA pair for the contiguous part.
    // This is selected by layout and capacity rather than a concrete shape.
    const int64_t historyRows = historyLen > 0 ? historyLen - 1 : 0;
    const int64_t xRows = copyCount - historyRows;
    const bool useQueuedWideStateUpdate =
        specMode && stateLayout_ == 0 && dimCount == dim_ &&
        dimCount > 64 && dimStart == 0 && historyRows > 0 &&
        historyOffset + historyRows < stateLen_ &&
        copyCount == stateLen_ && xRows > 0 &&
        copyCount <= tokenTileRows_ && xRows <= seqCount &&
        copyCount == historyRows + xRows;
    if (useQueuedWideStateUpdate) {
        LocalTensor<T> stateLocal = xQueue_.AllocTensor<T>();
        if (historyRows > 0) {
            DataCopy(stateLocal,
                convStateGM_[StateOffset(stateLine, historyOffset + 1,
                    dimStart)],
                static_cast<uint32_t>(historyRows * dimCount));
        }
        LocalTensor<T> xPart = stateLocal[historyRows * dimCount];
        LoadXRows(xPart, seqStart, xRows, dimStart, dimCount);
        xQueue_.EnQue(stateLocal);
        stateLocal = xQueue_.DeQue<T>();
        const event_t mte2ToMte3 = static_cast<event_t>(
            pipe.FetchEventID(HardEvent::MTE2_MTE3));
        SetFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
        WaitFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
        DataCopy(convStateGM_[StateOffset(stateLine, 0, dimStart)],
            stateLocal, static_cast<uint32_t>(copyCount * dimCount));
        PipeBarrier<PIPE_ALL>();
        xQueue_.FreeTensor(stateLocal);
        return;
    }
    const bool canBatchWideStateUpdate = specMode && stateLayout_ == 0 &&
        dimCount > 64 && dimCount == dim_ && xRows > 0 &&
        xRows <= tokenTileRows_ && xRows <= seqCount &&
        historyOffset + historyRows < stateLen_;
    if (canBatchWideStateUpdate) {
        // Fine-grained MTE2/MTE3 events pay off when every phase of the
        // double-buffer handshake fits inside one token tile.  Larger state
        // transfers use the coarser all-pipe barrier path below.
        const int64_t eventPipelinePhases =
            2 * queueDepth_;
        const bool useWideStateHardEvents =
            queueDepth_ > 1 &&
            copyCount * eventPipelinePhases <=
                tokenTileRows_;
        if (useWideStateHardEvents) {
            const event_t mte2ToMte3 = static_cast<event_t>(
                pipe.FetchEventID(HardEvent::MTE2_MTE3));
            const event_t mte3ToMte2 = static_cast<event_t>(
                pipe.FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            for (int64_t statePos = 0; statePos < historyRows; ++statePos) {
                const int64_t sourceStatePos = historyOffset + statePos + 1;
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
                LocalTensor<T> rowLocal = inputBuf_.Get<T>();
                DataCopy(rowLocal,
                    convStateGM_[StateOffset(stateLine, sourceStatePos,
                        dimStart)],
                    static_cast<uint32_t>(dimCount));
                SetFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
                WaitFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
                DataCopy(
                    convStateGM_[StateOffset(stateLine, statePos, dimStart)],
                    rowLocal, static_cast<uint32_t>(dimCount));
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            LocalTensor<T> stateLocal = xQueue_.AllocTensor<T>();
            LoadXRows(stateLocal, seqStart, xRows, dimStart, dimCount);
            xQueue_.EnQue(stateLocal);
            stateLocal = xQueue_.DeQue<T>();
            SetFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
            WaitFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
            DataCopy(
                convStateGM_[StateOffset(stateLine, historyRows, dimStart)],
                stateLocal, static_cast<uint32_t>(xRows * dimCount));
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            xQueue_.FreeTensor(stateLocal);
            return;
        }
        for (int64_t statePos = 0; statePos < historyRows; ++statePos) {
            const int64_t sourceStatePos = historyOffset + statePos + 1;
            LocalTensor<T> rowLocal = inputBuf_.Get<T>();
            DataCopy(rowLocal,
                convStateGM_[StateOffset(stateLine, sourceStatePos, dimStart)],
                static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
            DataCopy(convStateGM_[StateOffset(stateLine, statePos, dimStart)],
                rowLocal, static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
        }
        LocalTensor<T> stateLocal = xQueue_.AllocTensor<T>();
        LoadXRows(stateLocal, seqStart, xRows, dimStart, dimCount);
        xQueue_.EnQue(stateLocal);
        stateLocal = xQueue_.DeQue<T>();
        DataCopy(convStateGM_[StateOffset(stateLine, historyRows, dimStart)],
            stateLocal, static_cast<uint32_t>(xRows * dimCount));
        PipeBarrier<PIPE_ALL>();
        xQueue_.FreeTensor(stateLocal);
        return;
    }
    const bool canBatchStateUpdate = specMode && stateLayout_ == 0 &&
        dimCount <= 64 && xRows > 0 && xRows <= tokenTileRows_ &&
        xRows <= seqCount && historyOffset + historyRows < stateLen_;
    if (canBatchStateUpdate) {
        const bool useMergedSmallStateUpdate =
            dimCount % 16 == 0 &&
            seqCount > MAX_VECTOR_REPEAT &&
            copyCount == historyRows + xRows &&
            copyCount <= tokenTileRows_;
        if (useMergedSmallStateUpdate) {
            LocalTensor<T> stateLocal = xQueue_.AllocTensor<T>();
            const uint16_t blockLen =
                static_cast<uint16_t>(dimCount / 16);
            const uint16_t featureGap =
                static_cast<uint16_t>((dim_ - dimCount) / 16);
            if (historyRows > 0) {
                const DataCopyParams historyCopy {
                    static_cast<uint16_t>(historyRows), blockLen,
                    featureGap, 0
                };
                DataCopy(stateLocal,
                    convStateGM_[StateOffset(stateLine, historyOffset + 1,
                        dimStart)],
                    historyCopy);
            }
            LocalTensor<T> xPart = stateLocal[historyRows * dimCount];
            LoadXRows(xPart, seqStart, xRows, dimStart, dimCount);
            if (queueDepth_ > 1) {
                const event_t mte2ToMte3 = static_cast<event_t>(
                    pipe.FetchEventID(HardEvent::MTE2_MTE3));
                const event_t mte3ToMte2 = static_cast<event_t>(
                    pipe.FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
                WaitFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
                const DataCopyParams stateCopy {
                    static_cast<uint16_t>(copyCount), blockLen, 0,
                    featureGap
                };
                DataCopy(
                    convStateGM_[StateOffset(stateLine, 0, dimStart)],
                    stateLocal, stateCopy);
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
                xQueue_.FreeTensor(stateLocal);
                return;
            }
            xQueue_.EnQue(stateLocal);
            stateLocal = xQueue_.DeQue<T>();
            const DataCopyParams stateCopy {
                static_cast<uint16_t>(copyCount), blockLen, 0, featureGap
            };
            DataCopy(convStateGM_[StateOffset(stateLine, 0, dimStart)],
                stateLocal, stateCopy);
            PipeBarrier<PIPE_ALL>();
            xQueue_.FreeTensor(stateLocal);
            return;
        }
        LocalTensor<T> stateLocal = inputBuf_.Get<T>();
        for (int64_t statePos = 0; statePos < historyRows; ++statePos) {
            const int64_t sourceStatePos = historyOffset + statePos + 1;
            DataCopy(stateLocal, convStateGM_[StateOffset(stateLine, sourceStatePos, dimStart)],
                static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
            DataCopy(convStateGM_[StateOffset(stateLine, statePos, dimStart)], stateLocal,
                static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
        }
        LoadXRows(stateLocal, seqStart, xRows, dimStart, dimCount);
        PipeBarrier<PIPE_ALL>();
        const uint16_t blockLen = static_cast<uint16_t>(dimCount / 16);
        const uint16_t dstGap = static_cast<uint16_t>((dim_ - dimCount) / 16);
        const DataCopyParams stateCopy {static_cast<uint16_t>(xRows), blockLen, 0, dstGap};
        DataCopy(convStateGM_[StateOffset(stateLine, historyRows, dimStart)], stateLocal, stateCopy);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    T* typeTag = nullptr;
    for (int64_t statePos = 0; statePos < copyCount; ++statePos) {
        const int64_t srcPos = specMode ? statePos + 1 : seqCount + statePos;
        for (int64_t d = 0; d < dimCount; ++d) {
            const int64_t dimIdx = dimStart + d;
            const float value = ReadXCat(seqStart, seqCount, stateLine, srcPos, dimIdx, historyOffset);
            outLocal.SetValue(static_cast<uint32_t>(d), FloatToScalar(value, typeTag));
        }
        PipeBarrier<PIPE_ALL>();
        if (stateLayout_ == 0) {
            DataCopy(convStateGM_[StateOffset(stateLine, statePos, dimStart)], outLocal, static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
        } else {
            for (int64_t d = 0; d < dimCount; ++d) {
                convStateGM_.SetValue(StateOffset(stateLine, statePos, dimStart + d), outLocal.GetValue(static_cast<uint32_t>(d)));
            }
        }
    }
}

// The generic [state, x] convolution has no dependency between output tokens:
// each token only reads x/state.  Once the first width-1 history positions are
// handled, consecutive rows can therefore be copied and computed together.
// Weight and bias are kept as one feature row and broadcast by the vector unit.
template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::ProcessVectorTiles(
    int64_t seqStart, int64_t seqCount, int64_t tokenBegin, int64_t tokenEnd,
    int64_t stateLine, int64_t dimStart, int64_t dimCount, int64_t historyOffset)
{
    LocalTensor<float> calcLocal = calcBuf_.Get<float>();
    LocalTensor<float> prodLocal = actBuf_.Get<float>();
    LocalTensor<float> weight0Local = hist0Buf_.Get<float>();
    LocalTensor<float> weight1Local = hist1Buf_.Get<float>();
    LocalTensor<float> weight2Local = hist2Buf_.Get<float>();
    LocalTensor<float> weight3Local = wFloatBuf_.Get<float>();
    LocalTensor<float> biasLocal = biasBuf_.Get<float>();
    const int64_t historyLen = width_ - 1;
    const uint8_t repStride = static_cast<uint8_t>(dimCount / 8);
    int64_t maxTileRows = tokenTileRows_ - historyLen;
    if (maxTileRows < 1) {
        maxTileRows = 1;
    }
    // Combining the small state prefix with the first x rows saves separate
    // scalar tiles once a sequence is long enough to amortize one strided DMA.
    // The decision depends only on vector width and interval length.
    const bool mergeHistoryPrefix =
        dimCount <= 64 && dimCount % 16 == 0 &&
        seqCount > MAX_VECTOR_REPEAT &&
        tokenTileRows_ > historyLen;
    const bool ownsWholeSequence =
        tokenBegin == 0 && tokenEnd == seqCount;
    const bool prefetchLongInput =
        queueDepth_ > 1 &&
        tokenEnd - tokenBegin > maxTileRows &&
        ownsWholeSequence;
    if (prefetchLongInput) {
        int64_t firstRows = tokenEnd - tokenBegin;
        if (firstRows > maxTileRows) {
            firstRows = maxTileRows;
        }
        LocalTensor<T> firstInput = xQueue_.AllocTensor<T>();
        if (tokenBegin < historyLen) {
            const int64_t stateRows =
                historyLen - tokenBegin;
            const DataCopyParams stateCopy {
                static_cast<uint16_t>(stateRows),
                static_cast<uint16_t>(dimCount / 16),
                static_cast<uint16_t>(
                    (dim_ - dimCount) / 16),
                0
            };
            DataCopy(firstInput,
                convStateGM_[StateOffset(stateLine,
                    historyOffset + tokenBegin,
                    dimStart)],
                stateCopy);
            LocalTensor<T> firstX =
                firstInput[stateRows * dimCount];
            LoadXRows(firstX, seqStart,
                firstRows + tokenBegin,
                dimStart, dimCount);
        } else {
            const int64_t firstSourceToken =
                seqStart + tokenBegin - historyLen;
            LoadXRows(firstInput, firstSourceToken,
                firstRows + historyLen,
                dimStart, dimCount);
        }
        xQueue_.EnQue(firstInput);
    }
    int64_t localToken = tokenBegin;
    for (; localToken < tokenEnd; ) {
        int64_t rows = tokenEnd - localToken;
        if (rows > maxTileRows) {
            rows = maxTileRows;
        }
        if (!mergeHistoryPrefix && localToken < historyLen) {
            const int64_t prefixRows = historyLen - localToken;
            if (rows > prefixRows) {
                rows = prefixRows;
            }
        }
        const int64_t elementCount = rows * dimCount;
        const BinaryRepeatParams broadcastParams {1, 1, 1, repStride, repStride, 0};

        LocalTensor<T> inputLocal = prefetchLongInput ?
            xQueue_.DeQue<T>() : xQueue_.AllocTensor<T>();
        if (!prefetchLongInput) {
            if (localToken < historyLen) {
                const int64_t stateRows = historyLen - localToken;
                if (dimCount == dim_) {
                    DataCopy(inputLocal,
                        convStateGM_[StateOffset(stateLine,
                            historyOffset + localToken, dimStart)],
                        static_cast<uint32_t>(stateRows * dimCount));
                } else {
                    const DataCopyParams stateCopy {
                        static_cast<uint16_t>(stateRows),
                        static_cast<uint16_t>(dimCount / 16),
                        static_cast<uint16_t>((dim_ - dimCount) / 16),
                        0
                    };
                    DataCopy(inputLocal,
                        convStateGM_[StateOffset(stateLine,
                            historyOffset + localToken, dimStart)],
                        stateCopy);
                }
                LocalTensor<T> xPart =
                    inputLocal[stateRows * dimCount];
                LoadXRows(xPart, seqStart, rows + localToken,
                    dimStart, dimCount);
            } else {
                const int64_t sourceToken =
                    seqStart + localToken - historyLen;
                LoadXRows(inputLocal, sourceToken,
                    rows + historyLen, dimStart, dimCount);
            }
            xQueue_.EnQue(inputLocal);
            inputLocal = xQueue_.DeQue<T>();
        }

        const int64_t nextLocalToken = localToken + rows;
        if (prefetchLongInput && nextLocalToken < tokenEnd) {
            int64_t nextRows = tokenEnd - nextLocalToken;
            if (nextRows > maxTileRows) {
                nextRows = maxTileRows;
            }
            LocalTensor<T> nextInput = xQueue_.AllocTensor<T>();
            const int64_t nextSourceToken =
                seqStart + nextLocalToken - historyLen;
            LoadXRows(nextInput, nextSourceToken,
                nextRows + historyLen, dimStart, dimCount);
            xQueue_.EnQue(nextInput);
        }

        LocalTensor<T> outLocal = yQueue_.AllocTensor<T>();
        const bool useFma = seqCount >= 32 &&
            (mergeHistoryPrefix || localToken >= historyLen);
        if (useFma) {
            const int64_t sourceElementCount = (rows + historyLen) * dimCount;
            Cast<float, T>(prodLocal, inputLocal, RoundMode::CAST_NONE,
                static_cast<uint32_t>(sourceElementCount));
            PipeBarrier<PIPE_V>();
        }

        // The vector mask is 64 fp32 elements.  Keep each column fragment
        // within that width and use repeat strides to advance between rows.
        const BinaryRepeatParams rowParams {1, 1, 1, repStride, repStride, repStride};
        if (hasBias_ != 0) {
            const UnaryRepeatParams biasParams {1, 1, repStride, 0};
            for (int64_t col = 0; col < dimCount; col += 64) {
                int64_t colCount = dimCount - col;
                if (colCount > 64) {
                    colCount = 64;
                }
                if constexpr (PATH_ID != 2) {
                    Adds<float>(calcLocal[col], biasLocal[col], 0.0f,
                        static_cast<uint64_t>(colCount), static_cast<uint8_t>(rows), biasParams);
                    PipeBarrier<PIPE_V>();
                } else {
                    for (int64_t rowOffset = 0; rowOffset < rows; rowOffset += 255) {
                        int64_t rowCount = rows - rowOffset;
                        if (rowCount > 255) {
                            rowCount = 255;
                        }
                        Adds<float>(calcLocal[rowOffset * dimCount + col], biasLocal[col], 0.0f,
                            static_cast<uint64_t>(colCount), static_cast<uint8_t>(rowCount), biasParams);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        } else {
            Duplicate<float>(calcLocal, 0.0f, static_cast<uint32_t>(elementCount));
            PipeBarrier<PIPE_V>();
        }

        for (int64_t k = 0; k < width_; ++k) {
            if (!useFma) {
                Cast<float, T>(prodLocal, inputLocal[k * dimCount], RoundMode::CAST_NONE,
                    static_cast<uint32_t>(elementCount));
                PipeBarrier<PIPE_V>();
            }
            for (int64_t col = 0; col < dimCount; col += 64) {
                int64_t colCount = dimCount - col;
                if (colCount > 64) {
                    colCount = 64;
                }
                if constexpr (PATH_ID != 2) {
                    const uint8_t repeatTimes = static_cast<uint8_t>(rows);
                    if (useFma) {
                        if (k == 0) {
                            MulAddDst<float, float>(calcLocal[col],
                                prodLocal[k * dimCount + col], weight0Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        } else if (k == 1) {
                            MulAddDst<float, float>(calcLocal[col],
                                prodLocal[k * dimCount + col], weight1Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        } else if (k == 2) {
                            MulAddDst<float, float>(calcLocal[col],
                                prodLocal[k * dimCount + col], weight2Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        } else {
                            MulAddDst<float, float>(calcLocal[col],
                                prodLocal[k * dimCount + col], weight3Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        }
                        PipeBarrier<PIPE_V>();
                    } else {
                        if (k == 0) {
                            Mul<float>(prodLocal[col], prodLocal[col], weight0Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        } else if (k == 1) {
                            Mul<float>(prodLocal[col], prodLocal[col], weight1Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        } else if (k == 2) {
                            Mul<float>(prodLocal[col], prodLocal[col], weight2Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        } else {
                            Mul<float>(prodLocal[col], prodLocal[col], weight3Local[col],
                                static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                        }
                        PipeBarrier<PIPE_V>();
                        Add<float>(calcLocal[col], calcLocal[col], prodLocal[col],
                            static_cast<uint64_t>(colCount), repeatTimes, rowParams);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    for (int64_t rowOffset = 0; rowOffset < rows; rowOffset += 255) {
                        int64_t rowCount = rows - rowOffset;
                        if (rowCount > 255) {
                            rowCount = 255;
                        }
                        const int64_t rowElementOffset = rowOffset * dimCount;
                        const uint8_t repeatTimes = static_cast<uint8_t>(rowCount);
                        if (useFma) {
                            if (k == 0) {
                                MulAddDst<float, float>(calcLocal[rowElementOffset + col],
                                    prodLocal[k * dimCount + rowElementOffset + col], weight0Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            } else if (k == 1) {
                                MulAddDst<float, float>(calcLocal[rowElementOffset + col],
                                    prodLocal[k * dimCount + rowElementOffset + col], weight1Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            } else if (k == 2) {
                                MulAddDst<float, float>(calcLocal[rowElementOffset + col],
                                    prodLocal[k * dimCount + rowElementOffset + col], weight2Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            } else {
                                MulAddDst<float, float>(calcLocal[rowElementOffset + col],
                                    prodLocal[k * dimCount + rowElementOffset + col], weight3Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            }
                            PipeBarrier<PIPE_V>();
                        } else {
                            if (k == 0) {
                                Mul<float>(prodLocal[rowElementOffset + col],
                                    prodLocal[rowElementOffset + col], weight0Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            } else if (k == 1) {
                                Mul<float>(prodLocal[rowElementOffset + col],
                                    prodLocal[rowElementOffset + col], weight1Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            } else if (k == 2) {
                                Mul<float>(prodLocal[rowElementOffset + col],
                                    prodLocal[rowElementOffset + col], weight2Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            } else {
                                Mul<float>(prodLocal[rowElementOffset + col],
                                    prodLocal[rowElementOffset + col], weight3Local[col],
                                    static_cast<uint64_t>(colCount), repeatTimes, broadcastParams);
                            }
                            PipeBarrier<PIPE_V>();
                            Add<float>(calcLocal[rowElementOffset + col],
                                calcLocal[rowElementOffset + col], prodLocal[rowElementOffset + col],
                                static_cast<uint64_t>(colCount), repeatTimes, rowParams);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
            }
        }

        if (useActivation_ != 0) {
            Cast<T, float>(outLocal, calcLocal, RoundMode::CAST_RINT,
                static_cast<uint32_t>(elementCount));
            PipeBarrier<PIPE_V>();
            Cast<float, T>(calcLocal, outLocal, RoundMode::CAST_NONE,
                static_cast<uint32_t>(elementCount));
            PipeBarrier<PIPE_V>();
            const int64_t fullMaskRepeats =
                elementCount / VECTOR_FP32_LANES;
            const bool useFullMaskSilu =
                elementCount % VECTOR_FP32_LANES == 0 &&
                fullMaskRepeats > 0 &&
                fullMaskRepeats <= MAX_VECTOR_REPEAT;
            if (useFullMaskSilu) {
                const UnaryRepeatParams unaryParams;
                const BinaryRepeatParams binaryParams;
                const uint8_t repeatTimes =
                    static_cast<uint8_t>(
                        fullMaskRepeats);
                Muls<float, false>(prodLocal, calcLocal, -1.0f,
                    MASK_PLACEHOLDER, repeatTimes, unaryParams);
                PipeBarrier<PIPE_V>();
                Exp<float, false>(prodLocal, prodLocal, MASK_PLACEHOLDER,
                    repeatTimes, unaryParams);
                PipeBarrier<PIPE_V>();
                Adds<float, false>(prodLocal, prodLocal, 1.0f,
                    MASK_PLACEHOLDER, repeatTimes, unaryParams);
                PipeBarrier<PIPE_V>();
                Div<float, false>(prodLocal, calcLocal, prodLocal,
                    MASK_PLACEHOLDER, repeatTimes, binaryParams);
                PipeBarrier<PIPE_V>();
            } else {
                Silu<float>(prodLocal, calcLocal,
                    static_cast<uint32_t>(elementCount));
                PipeBarrier<PIPE_V>();
            }
            Cast<T, float>(outLocal, prodLocal, RoundMode::CAST_RINT,
                static_cast<uint32_t>(elementCount));
            PipeBarrier<PIPE_V>();
        } else {
            Cast<T, float>(outLocal, calcLocal, RoundMode::CAST_RINT,
                static_cast<uint32_t>(elementCount));
            PipeBarrier<PIPE_V>();
        }

        xQueue_.FreeTensor(inputLocal);
        yQueue_.EnQue(outLocal);
        outLocal = yQueue_.DeQue<T>();
        StoreOutputRows(seqStart + localToken, outLocal, rows, dimStart, dimCount);
        yQueue_.FreeTensor(outLocal);
        localToken += rows;
    }
}

// Contiguous-row execution is selected only from DMA alignment, Vector
// segment count and UB tile capacity. WIDTH and activation are instantiated
// over their complete API domains so the computation semantics stay
// compile-time while geometry selection remains shape-agnostic.
template <typename T, uint32_t PATH_ID>
template <int64_t WIDTH, bool APPLY_SILU>
__aicore__ inline void
CausalConv1dUpdate<T, PATH_ID>::ProcessContiguousRowTiles(
    int64_t seqStart, int64_t tokenBegin, int64_t tokenEnd,
    int64_t stateLine, int64_t dimStart, int64_t dimCount,
    int64_t historyOffset)
{
    constexpr int64_t historyLen = WIDTH - 1;
    const int64_t rowWidth = dimCount;
    const uint8_t rowRepStride =
        static_cast<uint8_t>(rowWidth / 8);
    const uint64_t firstSegmentWidth =
        static_cast<uint64_t>(
            rowWidth < VECTOR_FP32_LANES ?
                rowWidth : VECTOR_FP32_LANES);
    const uint64_t secondSegmentWidth =
        rowWidth > VECTOR_FP32_LANES ?
            static_cast<uint64_t>(
                rowWidth - VECTOR_FP32_LANES <
                    VECTOR_FP32_LANES ?
                    rowWidth - VECTOR_FP32_LANES :
                    VECTOR_FP32_LANES) : 0U;
    const uint64_t thirdSegmentWidth =
        rowWidth > 2 * VECTOR_FP32_LANES ?
            static_cast<uint64_t>(
                rowWidth -
                    2 * VECTOR_FP32_LANES) : 0U;

    LocalTensor<float> calcLocal = calcBuf_.Get<float>();
    LocalTensor<float> sourceLocal = actBuf_.Get<float>();
    LocalTensor<float> weight0Local = hist0Buf_.Get<float>();
    LocalTensor<float> weight1Local = hist1Buf_.Get<float>();
    LocalTensor<float> weight2Local = hist2Buf_.Get<float>();
    LocalTensor<float> weight3Local = wFloatBuf_.Get<float>();
    LocalTensor<float> biasLocal = biasBuf_.Get<float>();
    const BinaryRepeatParams broadcastParams {
        1, 1, 1, rowRepStride, rowRepStride, 0
    };
    const UnaryRepeatParams biasParams {
        1, 1, rowRepStride, 0
    };

    int64_t maxRows = tokenTileRows_ - historyLen;
    if (maxRows < 1) {
        maxRows = 1;
    }
    int64_t localToken = tokenBegin;
    int64_t rows = tokenEnd - localToken;
    if (rows > maxRows) {
        rows = maxRows;
    }

    LocalTensor<T> firstInput = xQueue_.AllocTensor<T>();
    if (localToken < historyLen) {
        const int64_t stateRows =
            historyLen - localToken;
        if (dimCount == dim_) {
            DataCopy(firstInput,
                convStateGM_[StateOffset(
                    stateLine,
                    historyOffset + localToken,
                    dimStart)],
                static_cast<uint32_t>(
                    stateRows * dimCount));
        } else {
            const DataCopyParams stateCopy {
                static_cast<uint16_t>(stateRows),
                static_cast<uint16_t>(
                    dimCount / DMA_FEATURE_ALIGNMENT),
                static_cast<uint16_t>(
                    (dim_ - dimCount) /
                        DMA_FEATURE_ALIGNMENT),
                0
            };
            DataCopy(firstInput,
                convStateGM_[StateOffset(
                    stateLine,
                    historyOffset + localToken,
                    dimStart)],
                stateCopy);
        }
        LocalTensor<T> xPart =
            firstInput[stateRows * dimCount];
        LoadXRows(xPart, seqStart,
            rows + localToken, dimStart, dimCount);
    } else {
        const int64_t sourceToken =
            seqStart + localToken - historyLen;
        LoadXRows(firstInput, sourceToken,
            rows + historyLen, dimStart, dimCount);
    }
    xQueue_.EnQue(firstInput);

    while (localToken < tokenEnd) {
        const int64_t sourceRows = rows + historyLen;
        LocalTensor<T> inputLocal = xQueue_.DeQue<T>();
        const int64_t nextLocalToken =
            localToken + rows;
        int64_t nextRows =
            tokenEnd - nextLocalToken;
        if (nextRows > maxRows) {
            nextRows = maxRows;
        }
        if (nextRows > 0 && queueDepth_ > 1) {
            LocalTensor<T> nextInput =
                xQueue_.AllocTensor<T>();
            if (nextLocalToken < historyLen) {
                const int64_t stateRows =
                    historyLen - nextLocalToken;
                if (dimCount == dim_) {
                    DataCopy(nextInput,
                        convStateGM_[StateOffset(
                            stateLine,
                            historyOffset +
                                nextLocalToken,
                            dimStart)],
                        static_cast<uint32_t>(
                            stateRows * dimCount));
                } else {
                    const DataCopyParams stateCopy {
                        static_cast<uint16_t>(
                            stateRows),
                        static_cast<uint16_t>(
                            dimCount /
                                DMA_FEATURE_ALIGNMENT),
                        static_cast<uint16_t>(
                            (dim_ - dimCount) /
                                DMA_FEATURE_ALIGNMENT),
                        0
                    };
                    DataCopy(nextInput,
                        convStateGM_[StateOffset(
                            stateLine,
                            historyOffset +
                                nextLocalToken,
                            dimStart)],
                        stateCopy);
                }
                LocalTensor<T> nextX =
                    nextInput[stateRows * dimCount];
                LoadXRows(nextX, seqStart,
                    nextRows + nextLocalToken,
                    dimStart, dimCount);
            } else {
                const int64_t nextSourceToken =
                    seqStart + nextLocalToken -
                        historyLen;
                LoadXRows(nextInput,
                    nextSourceToken,
                    nextRows + historyLen,
                    dimStart, dimCount);
            }
            xQueue_.EnQue(nextInput);
        }

        Cast<float, T>(sourceLocal, inputLocal,
            RoundMode::CAST_NONE,
            static_cast<uint32_t>(
                sourceRows * rowWidth));
        PipeBarrier<PIPE_V>();

        for (int64_t rowOffset = 0;
            rowOffset < rows;
            rowOffset += MAX_VECTOR_REPEAT) {
            int64_t repeatRows = rows - rowOffset;
            if (repeatRows > MAX_VECTOR_REPEAT) {
                repeatRows = MAX_VECTOR_REPEAT;
            }
            const uint8_t repeats =
                static_cast<uint8_t>(repeatRows);
            const int64_t calcOffset =
                rowOffset * rowWidth;
            if (hasBias_ != 0) {
                Adds<float>(calcLocal[calcOffset],
                    biasLocal, 0.0f,
                    firstSegmentWidth, repeats,
                    biasParams);
                if (secondSegmentWidth > 0U) {
                    Adds<float>(
                        calcLocal[
                            calcOffset +
                                VECTOR_FP32_LANES],
                        biasLocal[
                            VECTOR_FP32_LANES],
                        0.0f, secondSegmentWidth,
                        repeats, biasParams);
                }
                if (thirdSegmentWidth > 0U) {
                    Adds<float>(
                        calcLocal[
                            calcOffset +
                                2 *
                                    VECTOR_FP32_LANES],
                        biasLocal[
                            2 * VECTOR_FP32_LANES],
                        0.0f, thirdSegmentWidth,
                        repeats, biasParams);
                }
            } else {
                Duplicate<float>(
                    calcLocal[calcOffset], 0.0f,
                    static_cast<uint32_t>(
                        repeatRows * rowWidth));
            }
            PipeBarrier<PIPE_V>();

            for (int64_t tap = 0;
                tap < WIDTH; ++tap) {
                LocalTensor<float> weightLocal =
                    tap == 0 ? weight0Local :
                        (tap == 1 ? weight1Local :
                            (tap == 2 ?
                                weight2Local :
                                weight3Local));
                const int64_t sourceOffset =
                    (rowOffset + tap) *
                        rowWidth;
                MulAddDst<float, float>(
                    calcLocal[calcOffset],
                    sourceLocal[sourceOffset],
                    weightLocal,
                    firstSegmentWidth, repeats,
                    broadcastParams);
                if (secondSegmentWidth > 0U) {
                    MulAddDst<float, float>(
                        calcLocal[
                            calcOffset +
                                VECTOR_FP32_LANES],
                        sourceLocal[
                            sourceOffset +
                                VECTOR_FP32_LANES],
                        weightLocal[
                            VECTOR_FP32_LANES],
                        secondSegmentWidth,
                        repeats, broadcastParams);
                }
                if (thirdSegmentWidth > 0U) {
                    MulAddDst<float, float>(
                        calcLocal[
                            calcOffset +
                                2 *
                                    VECTOR_FP32_LANES],
                        sourceLocal[
                            sourceOffset +
                                2 *
                                    VECTOR_FP32_LANES],
                        weightLocal[
                            2 * VECTOR_FP32_LANES],
                        thirdSegmentWidth,
                        repeats, broadcastParams);
                }
                PipeBarrier<PIPE_V>();
            }
        }

        const int64_t elementCount =
            rows * rowWidth;
        LocalTensor<T> outLocal =
            yQueue_.AllocTensor<T>();
        if constexpr (APPLY_SILU) {
            Cast<T, float>(outLocal, calcLocal,
                RoundMode::CAST_RINT,
                static_cast<uint32_t>(
                    elementCount));
            PipeBarrier<PIPE_V>();
            Cast<float, T>(calcLocal, outLocal,
                RoundMode::CAST_NONE,
                static_cast<uint32_t>(
                    elementCount));
            PipeBarrier<PIPE_V>();
            Silu<float>(sourceLocal, calcLocal,
                static_cast<uint32_t>(
                    elementCount));
            PipeBarrier<PIPE_V>();
            Cast<T, float>(outLocal, sourceLocal,
                RoundMode::CAST_RINT,
                static_cast<uint32_t>(
                    elementCount));
            PipeBarrier<PIPE_V>();
        } else {
            Cast<T, float>(outLocal, calcLocal,
                RoundMode::CAST_RINT,
                static_cast<uint32_t>(
                    elementCount));
            PipeBarrier<PIPE_V>();
        }

        xQueue_.FreeTensor(inputLocal);
        yQueue_.EnQue(outLocal);
        outLocal = yQueue_.DeQue<T>();
        StoreOutputRows(
            seqStart + localToken, outLocal,
            rows, dimStart, dimCount);
        yQueue_.FreeTensor(outLocal);

        if (nextRows > 0 && queueDepth_ == 1) {
            LocalTensor<T> nextInput =
                xQueue_.AllocTensor<T>();
            if (nextLocalToken < historyLen) {
                const int64_t stateRows =
                    historyLen - nextLocalToken;
                if (dimCount == dim_) {
                    DataCopy(nextInput,
                        convStateGM_[StateOffset(
                            stateLine,
                            historyOffset +
                                nextLocalToken,
                            dimStart)],
                        static_cast<uint32_t>(
                            stateRows * dimCount));
                } else {
                    const DataCopyParams stateCopy {
                        static_cast<uint16_t>(
                            stateRows),
                        static_cast<uint16_t>(
                            dimCount /
                                DMA_FEATURE_ALIGNMENT),
                        static_cast<uint16_t>(
                            (dim_ - dimCount) /
                                DMA_FEATURE_ALIGNMENT),
                        0
                    };
                    DataCopy(nextInput,
                        convStateGM_[StateOffset(
                            stateLine,
                            historyOffset +
                                nextLocalToken,
                            dimStart)],
                        stateCopy);
                }
                LocalTensor<T> nextX =
                    nextInput[stateRows * dimCount];
                LoadXRows(nextX, seqStart,
                    nextRows + nextLocalToken,
                    dimStart, dimCount);
            } else {
                const int64_t nextSourceToken =
                    seqStart + nextLocalToken -
                        historyLen;
                LoadXRows(nextInput,
                    nextSourceToken,
                    nextRows + historyLen,
                    dimStart, dimCount);
            }
            xQueue_.EnQue(nextInput);
        }
        localToken = nextLocalToken;
        rows = nextRows;
    }
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void
CausalConv1dUpdate<T, PATH_ID>::
DispatchContiguousRowTiles(
    int64_t seqStart, int64_t tokenBegin,
    int64_t tokenEnd, int64_t stateLine,
    int64_t dimStart, int64_t dimCount,
    int64_t historyOffset)
{
    if (width_ == 2) {
        if (useActivation_ != 0) {
            ProcessContiguousRowTiles<2, true>(
                seqStart, tokenBegin, tokenEnd,
                stateLine, dimStart, dimCount,
                historyOffset);
        } else {
            ProcessContiguousRowTiles<2, false>(
                seqStart, tokenBegin, tokenEnd,
                stateLine, dimStart, dimCount,
                historyOffset);
        }
    } else if (width_ == 3) {
        if (useActivation_ != 0) {
            ProcessContiguousRowTiles<3, true>(
                seqStart, tokenBegin, tokenEnd,
                stateLine, dimStart, dimCount,
                historyOffset);
        } else {
            ProcessContiguousRowTiles<3, false>(
                seqStart, tokenBegin, tokenEnd,
                stateLine, dimStart, dimCount,
                historyOffset);
        }
    } else if (useActivation_ != 0) {
        ProcessContiguousRowTiles<4, true>(
            seqStart, tokenBegin, tokenEnd,
            stateLine, dimStart, dimCount,
            historyOffset);
    } else {
        ProcessContiguousRowTiles<4, false>(
            seqStart, tokenBegin, tokenEnd,
            stateLine, dimStart, dimCount,
            historyOffset);
    }
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::ComputeTokenVector(int64_t seqStart, int64_t seqCount, int64_t localToken, int64_t stateLine, int64_t dimStart, int64_t dimCount, int64_t historyOffset)
{
    LocalTensor<float> calcLocal = calcBuf_.Get<float>();
    LocalTensor<float> prodLocal = actBuf_.Get<float>();
    LocalTensor<float> xFloatLocal = xFloatBuf_.Get<float>();
    LocalTensor<float> wFloatLocal = wFloatBuf_.Get<float>();
    LocalTensor<float> weight0Local = hist0Buf_.Get<float>();
    LocalTensor<float> weight1Local = hist1Buf_.Get<float>();
    LocalTensor<float> weight2Local = hist2Buf_.Get<float>();
    LocalTensor<T> inputLocal = inputBuf_.Get<T>();
    LocalTensor<T> weightLocal = weightBuf_.Get<T>();
    const int64_t historyLen = width_ - 1;
    if (hasBias_ != 0) {
        LoadBlockToFloat(calcLocal, inputLocal, biasGM_, static_cast<uint64_t>(dimStart), dimCount);
    } else {
        Duplicate<float>(calcLocal, 0.0f, static_cast<uint32_t>(dimCount));
        PipeBarrier<PIPE_ALL>();
    }

    for (int64_t k = 0; k < width_; ++k) {
        const int64_t xCatPos = localToken + k;
        if (xCatPos < historyLen) {
            LoadBlockToFloat(xFloatLocal, inputLocal, convStateGM_,
                StateOffset(stateLine, historyOffset + xCatPos, dimStart), dimCount);
            PipeBarrier<PIPE_ALL>();
        } else {
            LoadBlockToFloat(xFloatLocal, inputLocal, xGM_, XOffset(seqStart + xCatPos - historyLen, dimStart), dimCount);
        }
        if (cachedWeights_ != 0) {
            if (k == 0) {
                Mul<float>(prodLocal, xFloatLocal, weight0Local, static_cast<uint32_t>(dimCount));
            } else if (k == 1) {
                Mul<float>(prodLocal, xFloatLocal, weight1Local, static_cast<uint32_t>(dimCount));
            } else if (k == 2) {
                Mul<float>(prodLocal, xFloatLocal, weight2Local, static_cast<uint32_t>(dimCount));
            } else {
                Mul<float>(prodLocal, xFloatLocal, wFloatLocal, static_cast<uint32_t>(dimCount));
            }
            PipeBarrier<PIPE_ALL>();
            Add<float>(calcLocal, calcLocal, prodLocal, static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
        } else {
            LoadBlockToFloat(wFloatLocal, weightLocal, weightGM_, WeightOffset(k, dimStart), dimCount);
            Mul<float>(prodLocal, xFloatLocal, wFloatLocal, static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
            Add<float>(calcLocal, calcLocal, prodLocal, static_cast<uint32_t>(dimCount));
            PipeBarrier<PIPE_ALL>();
        }
    }
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::ProcessSequence(
    int64_t seqIdx, int64_t tokenBlockIdx, int64_t dimStart, int64_t dimCount,
    bool reuseCachedParams, bool deferStateUpdate)
{
    if (!reuseCachedParams) {
        cachedWeights_ = 0;
    }
    if (seqIdx >= batch_) {
        return;
    }
    int64_t seqStart = SeqStart(seqIdx);
    int64_t seqEnd = SeqEnd(seqIdx);
    if (seqStart < 0) {
        seqStart = 0;
    }
    if (seqEnd > totalTokens_) {
        seqEnd = totalTokens_;
    }
    if (seqEnd <= seqStart) {
        return;
    }

    const int64_t seqCount = seqEnd - seqStart;
    const int64_t historyLen = width_ - 1;
    const int64_t prefixCount = seqCount < historyLen ? seqCount : historyLen;
    const int64_t tailCount = seqCount - prefixCount;
    const int64_t tokenBegin = tokenBlockIdx == 0 ? 0 :
        prefixCount +
            tailCount * tokenBlockIdx /
                tokenBlockNum_;
    const int64_t tokenEnd = prefixCount +
        tailCount * (tokenBlockIdx + 1) /
            tokenBlockNum_;
    if (tokenEnd <= tokenBegin) {
        return;
    }

    const int64_t stateLine = StateLine(seqIdx);
    if (stateLine == padSlotId_ || stateLine < 0 || stateLine >= cacheLines_) {
        CopyInputRange(seqStart + tokenBegin, seqStart + tokenEnd, dimStart, dimCount);
        return;
    }

    bool specMode = false;
    int64_t historyOffset = 0;
    if (hasNumAcceptedTokens_ != 0) {
        int64_t accepted = static_cast<int64_t>(
            numAcceptedTokensGM_.GetValue(static_cast<uint64_t>(seqIdx)));
        // The public MTP contract maps both 0 and 1 to offset 0.
        if (accepted < 1) {
            accepted = 1;
        }
        const int64_t maxAccepted = stateLen_ - width_ + 2;
        if (!(xDimNum_ == 2 && hasQueryStartLoc_ == 0) && accepted >= maxAccepted) {
            accepted = maxAccepted;
        }
        historyOffset = accepted - 1;
        specMode = true;
    }

    // The public contract guarantees enough state rows for a complete update.
    // If a caller exceeds that window, preserve the incoming state instead of
    // letting a platform cache-size heuristic alter observable semantics.
    const bool updateDecodeState =
        specMode && seqCount <= stateLen_ - width_ + 2;
    const bool deferSpecStateUpdate =
        specMode && !updateDecodeState;
    if (stateLayout_ == 0 && weightLayout_ == 0) {
        if (cachedWeights_ == 0) {
            CacheWeights(dimStart, dimCount);
            CacheBias(dimStart, dimCount);
        }
        if (CanUseContiguousRowTiles(
            dimStart, dimCount,
            tokenEnd - tokenBegin)) {
            DispatchContiguousRowTiles(
                seqStart, tokenBegin, tokenEnd,
                stateLine, dimStart, dimCount,
                historyOffset);
        } else {
            ProcessVectorTiles(
                seqStart, seqCount,
                tokenBegin, tokenEnd,
                stateLine, dimStart, dimCount,
                historyOffset);
        }
        if (tokenBlockIdx == 0 && !deferSpecStateUpdate &&
            !deferStateUpdate) {
            UpdateState(seqStart, seqCount, stateLine, dimStart,
                dimCount, historyOffset, specMode);
        }
        return;
    }
    for (int64_t localToken = tokenBegin; localToken < tokenEnd; ++localToken) {
        const int64_t tokenIdx = seqStart + localToken;
        ComputeTokenVector(seqStart, seqCount, localToken, stateLine, dimStart, dimCount, historyOffset);
        WriteOutputBlock(tokenIdx, dimStart, dimCount, localToken);
    }
    if (tokenBlockIdx == 0 && !deferSpecStateUpdate &&
        !deferStateUpdate) {
        UpdateState(seqStart, seqCount, stateLine, dimStart, dimCount, historyOffset, specMode);
    }
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void
CausalConv1dUpdate<T, PATH_ID>::UpdateSequenceState(
    int64_t seqIdx, int64_t dimStart, int64_t dimCount)
{
    int64_t seqStart = SeqStart(seqIdx);
    int64_t seqEnd = SeqEnd(seqIdx);
    if (seqStart < 0) {
        seqStart = 0;
    }
    if (seqEnd > totalTokens_) {
        seqEnd = totalTokens_;
    }
    if (seqEnd <= seqStart) {
        return;
    }
    const int64_t stateLine = StateLine(seqIdx);
    if (stateLine == padSlotId_ ||
        stateLine < 0 || stateLine >= cacheLines_) {
        return;
    }

    bool specMode = false;
    int64_t historyOffset = 0;
    if (hasNumAcceptedTokens_ != 0) {
        int64_t accepted = static_cast<int64_t>(
            numAcceptedTokensGM_.GetValue(
                static_cast<uint64_t>(seqIdx)));
        if (accepted < 1) {
            accepted = 1;
        }
        const int64_t maxAccepted =
            stateLen_ - width_ + 2;
        if (!(xDimNum_ == 2 &&
            hasQueryStartLoc_ == 0) &&
            accepted >= maxAccepted) {
            accepted = maxAccepted;
        }
        historyOffset = accepted - 1;
        specMode = true;
    }
    UpdateState(seqStart, seqEnd - seqStart,
        stateLine, dimStart, dimCount,
        historyOffset, specMode);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void
CausalConv1dUpdate<T, PATH_ID>::UpdateIndexedStateGroup(
    int64_t ownerSeq, int64_t dimStart, int64_t dimCount)
{
    const int64_t stateLine = StateLine(ownerSeq);
    if (stateLine == padSlotId_ ||
        stateLine < 0 || stateLine >= cacheLines_) {
        return;
    }

    bool hasAlias = false;
    for (int64_t seqIdx = ownerSeq + 1;
        seqIdx < batch_; ++seqIdx) {
        if (StateLine(seqIdx) == stateLine) {
            hasAlias = true;
            break;
        }
    }
    if (!hasAlias) {
        UpdateSequenceState(ownerSeq,
            dimStart, dimCount);
        return;
    }

    const int64_t historyLen = width_ - 1;
    int64_t scratchRows = historyLen;
    int64_t maxWriteRows = 0;
    for (int64_t seqIdx = ownerSeq;
        seqIdx < batch_; ++seqIdx) {
        if (StateLine(seqIdx) != stateLine) {
            continue;
        }
        int64_t seqStart = SeqStart(seqIdx);
        int64_t seqEnd = SeqEnd(seqIdx);
        if (seqStart < 0) {
            seqStart = 0;
        }
        if (seqEnd > totalTokens_) {
            seqEnd = totalTokens_;
        }
        if (seqEnd <= seqStart) {
            continue;
        }
        const int64_t seqCount =
            seqEnd - seqStart;
        int64_t historyOffset = 0;
        bool specMode = false;
        if (hasNumAcceptedTokens_ != 0) {
            int64_t accepted =
                static_cast<int64_t>(
                    numAcceptedTokensGM_.GetValue(
                        static_cast<uint64_t>(
                            seqIdx)));
            if (accepted < 1) {
                accepted = 1;
            }
            const int64_t maxAccepted =
                stateLen_ - width_ + 2;
            if (!(xDimNum_ == 2 &&
                hasQueryStartLoc_ == 0) &&
                accepted >= maxAccepted) {
                accepted = maxAccepted;
            }
            historyOffset = accepted - 1;
            specMode = true;
        }
        int64_t copyCount = historyLen;
        if (specMode) {
            copyCount =
                historyLen + seqCount;
            if (copyCount > stateLen_ + 1) {
                copyCount = stateLen_ + 1;
            }
            copyCount -= 1;
            const int64_t requiredRows =
                historyOffset + historyLen;
            if (scratchRows < requiredRows) {
                scratchRows = requiredRows;
            }
        }
        if (copyCount > stateLen_) {
            copyCount = stateLen_;
        }
        if (maxWriteRows < copyCount) {
            maxWriteRows = copyCount;
        }
    }
    if (scratchRows > stateLen_) {
        scratchRows = stateLen_;
    }
    if (scratchRows < maxWriteRows) {
        scratchRows = maxWriteRows;
    }
    if (scratchRows <= 0 ||
        maxWriteRows <= 0 ||
        scratchRows > tokenTileRows_) {
        // This guard is outside the documented short-sequence domain, where
        // at most eight state rows are required by width <= 4 and seqlen <= 6.
        for (int64_t seqIdx = ownerSeq;
            seqIdx < batch_; ++seqIdx) {
            if (StateLine(seqIdx) == stateLine) {
                UpdateSequenceState(seqIdx,
                    dimStart, dimCount);
            }
        }
        return;
    }

    LocalTensor<T> packedState =
        xQueue_.AllocTensor<T>();
    const uint16_t blockLen =
        static_cast<uint16_t>(
            dimCount / 16);
    const uint16_t featureGap =
        static_cast<uint16_t>(
            (dim_ - dimCount) / 16);
    if (dimCount == dim_) {
        DataCopy(packedState,
            convStateGM_[StateOffset(
                stateLine, 0, dimStart)],
            static_cast<uint32_t>(
                scratchRows * dimCount));
    } else {
        const DataCopyParams stateLoad {
            static_cast<uint16_t>(scratchRows),
            blockLen, featureGap, 0
        };
        DataCopy(packedState,
            convStateGM_[StateOffset(
                stateLine, 0, dimStart)],
            stateLoad);
    }
    xQueue_.EnQue(packedState);
    packedState = xQueue_.DeQue<T>();

    LocalTensor<float> stateLocal =
        calcBuf_.Get<float>();
    Cast<float, T>(stateLocal, packedState,
        RoundMode::CAST_NONE,
        static_cast<uint32_t>(
            scratchRows * dimCount));
    PipeBarrier<PIPE_V>();

    for (int64_t seqIdx = ownerSeq;
        seqIdx < batch_; ++seqIdx) {
        if (StateLine(seqIdx) != stateLine) {
            continue;
        }
        int64_t seqStart = SeqStart(seqIdx);
        int64_t seqEnd = SeqEnd(seqIdx);
        if (seqStart < 0) {
            seqStart = 0;
        }
        if (seqEnd > totalTokens_) {
            seqEnd = totalTokens_;
        }
        if (seqEnd <= seqStart) {
            continue;
        }
        const int64_t seqCount =
            seqEnd - seqStart;
        int64_t historyOffset = 0;
        bool specMode = false;
        if (hasNumAcceptedTokens_ != 0) {
            int64_t accepted =
                static_cast<int64_t>(
                    numAcceptedTokensGM_.GetValue(
                        static_cast<uint64_t>(
                            seqIdx)));
            if (accepted < 1) {
                accepted = 1;
            }
            const int64_t maxAccepted =
                stateLen_ - width_ + 2;
            if (!(xDimNum_ == 2 &&
                hasQueryStartLoc_ == 0) &&
                accepted >= maxAccepted) {
                accepted = maxAccepted;
            }
            historyOffset = accepted - 1;
            specMode = true;
        }
        int64_t copyCount = historyLen;
        if (specMode) {
            copyCount =
                historyLen + seqCount;
            if (copyCount > stateLen_ + 1) {
                copyCount = stateLen_ + 1;
            }
            copyCount -= 1;
        }
        if (copyCount > stateLen_) {
            copyCount = stateLen_;
        }

        for (int64_t statePos = 0;
            statePos < copyCount; ++statePos) {
            const int64_t srcPos =
                specMode ?
                    statePos + 1 :
                    seqCount + statePos;
            if (srcPos < historyLen) {
                const int64_t sourceStatePos =
                    historyOffset + srcPos;
                Adds<float>(
                    stateLocal[
                        statePos * dimCount],
                    stateLocal[
                        sourceStatePos *
                            dimCount],
                    0.0f,
                    static_cast<uint32_t>(
                        dimCount));
                PipeBarrier<PIPE_V>();
            } else {
                const int64_t tokenOffset =
                    srcPos - historyLen;
                LoadXRows(packedState,
                    seqStart + tokenOffset, 1,
                    dimStart, dimCount);
                PipeBarrier<PIPE_ALL>();
                Cast<float, T>(
                    stateLocal[
                        statePos * dimCount],
                    packedState,
                    RoundMode::CAST_NONE,
                    static_cast<uint32_t>(
                        dimCount));
                PipeBarrier<PIPE_V>();
            }
        }
    }

    Cast<T, float>(packedState, stateLocal,
        RoundMode::CAST_RINT,
        static_cast<uint32_t>(
            maxWriteRows * dimCount));
    PipeBarrier<PIPE_V>();
    if (dimCount == dim_) {
        DataCopy(
            convStateGM_[StateOffset(
                stateLine, 0, dimStart)],
            packedState,
            static_cast<uint32_t>(
                maxWriteRows * dimCount));
    } else {
        const DataCopyParams stateStore {
            static_cast<uint16_t>(
                maxWriteRows),
            blockLen, 0, featureGap
        };
        DataCopy(
            convStateGM_[StateOffset(
                stateLine, 0, dimStart)],
            packedState, stateStore);
    }
    PipeBarrier<PIPE_ALL>();
    xQueue_.FreeTensor(packedState);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::ProcessTask(
    int64_t taskIdx, bool reuseCachedParams)
{
    const int64_t sequenceGroupCount =
        dimBlockNum_ > 0 && taskNum_ % dimBlockNum_ == 0 ?
            taskNum_ / dimBlockNum_ : 0;
    const bool useSequenceGroups =
        scheduleMode_ == 3 &&
        tokenBlockNum_ == 1 && stateLayout_ == 0 && weightLayout_ == 0 &&
        hasQueryStartLoc_ != 0 && hasNumAcceptedTokens_ != 0 &&
        hasBias_ != 0 &&
        sequenceGroupCount > 0 &&
        sequenceGroupCount < batch_;
    if (useSequenceGroups) {
        const int64_t seqGroupIdx = taskIdx / dimBlockNum_;
        const int64_t dimBlockIdx = taskIdx -
            seqGroupIdx * dimBlockNum_;
        const int64_t dimStart = dimBlockIdx * ubFactor_;
        int64_t dimCount = dim_ - dimStart;
        if (dimCount > ubFactor_) {
            dimCount = ubFactor_;
        }
        const int64_t firstSeq =
            batch_ * seqGroupIdx / sequenceGroupCount;
        const int64_t endSeq =
            batch_ * (seqGroupIdx + 1) / sequenceGroupCount;
        for (int64_t seqIdx = firstSeq; seqIdx < endSeq; ++seqIdx) {
            ProcessSequence(seqIdx, 0, dimStart, dimCount,
                reuseCachedParams || seqIdx != firstSeq);
        }
        return;
    }
    const int64_t seqDimTask = taskIdx / tokenBlockNum_;
    const int64_t tokenBlockIdx = taskIdx - seqDimTask * tokenBlockNum_;
    const int64_t seqIdx = seqDimTask / dimBlockNum_;
    const int64_t dimBlockIdx = seqDimTask - seqIdx * dimBlockNum_;
    const int64_t dimStart = dimBlockIdx * ubFactor_;
    if (seqIdx >= batch_ || dimStart >= dim_) {
        return;
    }
    int64_t dimCount = dim_ - dimStart;
    if (dimCount > ubFactor_) {
        dimCount = ubFactor_;
    }

    ProcessSequence(seqIdx, tokenBlockIdx, dimStart, dimCount,
        reuseCachedParams);
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void
CausalConv1dUpdate<T, PATH_ID>::ProcessStateSafeFeatureBlocks()
{
    const int64_t blockIdx =
        static_cast<int64_t>(GetBlockIdx());
    const int64_t blockNum =
        static_cast<int64_t>(GetBlockNum());
    for (int64_t taskIdx = blockIdx;
        taskIdx < taskNum_;
        taskIdx += blockNum) {
        const int64_t seqIdx =
            taskIdx / dimBlockNum_;
        const int64_t dimBlockIdx =
            taskIdx -
                seqIdx * dimBlockNum_;
        if (seqIdx >= batch_) {
            continue;
        }
        const int64_t dimStart =
            dimBlockIdx * ubFactor_;
        int64_t dimCount = dim_ - dimStart;
        if (dimCount > ubFactor_) {
            dimCount = ubFactor_;
        }
        if (dimCount <= 0) {
            continue;
        }

        const int64_t stateLine =
            StateLine(seqIdx);
        bool ownsStateGroup = true;
        for (int64_t previousSeq = 0;
            previousSeq < seqIdx;
            ++previousSeq) {
            if (StateLine(previousSeq) ==
                stateLine) {
                ownsStateGroup = false;
                break;
            }
        }
        if (!ownsStateGroup) {
            continue;
        }

        cachedWeights_ = 0;
        bool reuseCachedParams = false;
        // The first sequence mapped to a cache row owns the group. All group
        // outputs consume the incoming cache before the owner applies one
        // ordered UB-resident state update.
        for (int64_t memberSeq = seqIdx;
            memberSeq < batch_;
            ++memberSeq) {
            if (StateLine(memberSeq) !=
                stateLine) {
                continue;
            }
            ProcessSequence(memberSeq, 0,
                dimStart, dimCount,
                reuseCachedParams, true);
            reuseCachedParams = true;
        }
        UpdateIndexedStateGroup(seqIdx,
            dimStart, dimCount);
    }
}

template <typename T, uint32_t PATH_ID>
__aicore__ inline void
CausalConv1dUpdate<T, PATH_ID>::ProcessTokenFeatureShards()
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    const int64_t dimBlockCount = dimBlockNum_;
    if (dimBlockCount <= 0 || blockNum < dimBlockCount ||
        blockNum % dimBlockCount != 0) {
        return;
    }
    const int64_t tokenShardCount =
        blockNum / dimBlockCount;
    const int64_t dimBlockIdx = blockIdx % dimBlockCount;
    const int64_t tokenShardIdx = blockIdx / dimBlockCount;
    if (tokenShardIdx >= tokenShardCount) {
        return;
    }
    const int64_t dimStart = dimBlockIdx * ubFactor_;
    int64_t dimCount = dim_ - dimStart;
    if (dimCount > ubFactor_) {
        dimCount = ubFactor_;
    }
    if (dimCount <= 0) {
        return;
    }
    const int64_t firstToken =
        totalTokens_ * tokenShardIdx / tokenShardCount;
    const int64_t endToken =
        totalTokens_ * (tokenShardIdx + 1) / tokenShardCount;
    if (endToken <= firstToken) {
        return;
    }

    cachedWeights_ = 0;
    CacheWeights(dimStart, dimCount);

    int64_t low = 0;
    int64_t high = batch_;
    while (low < high) {
        const int64_t middle = (low + high) >> 1;
        if (SeqEnd(middle) <= firstToken) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    int64_t seqIdx = low;
    int64_t token = firstToken;
    while (token < endToken && seqIdx < batch_) {
        int64_t seqStart = SeqStart(seqIdx);
        int64_t seqEnd = SeqEnd(seqIdx);
        if (seqStart < 0) {
            seqStart = 0;
        }
        if (seqEnd > totalTokens_) {
            seqEnd = totalTokens_;
        }
        if (seqEnd <= token) {
            ++seqIdx;
            continue;
        }
        if (token < seqStart) {
            token = seqStart;
        }
        int64_t segmentEnd = seqEnd;
        if (segmentEnd > endToken) {
            segmentEnd = endToken;
        }
        if (segmentEnd <= token) {
            ++seqIdx;
            continue;
        }

        const int64_t stateLine = StateLine(seqIdx);
        if (stateLine == padSlotId_ || stateLine < 0 ||
            stateLine >= cacheLines_) {
            CopyInputRange(token, segmentEnd, dimStart, dimCount);
        } else {
            const int64_t seqCount = seqEnd - seqStart;
            const int64_t maxAccepted =
                stateLen_ - width_ + 2;
            const bool updatesState =
                seqCount <= maxAccepted;
            const bool crossesShardBoundary =
                seqStart < firstToken || seqEnd > endToken;
            // A sequence that mutates its cache row has a single owner.
            // The shard containing its prefix processes the whole sequence;
            // later shards skip it. Long sequences do not update state and
            // remain safely splittable across token shards.
            if (updatesState && crossesShardBoundary) {
                if (token != seqStart) {
                    token = seqEnd;
                    if (token >= seqEnd) {
                        ++seqIdx;
                    }
                    continue;
                }
                segmentEnd = seqEnd;
            }
            const int64_t historyOffset =
                AcceptedHistoryOffset(seqIdx);
            const bool ownsSequencePrefix = token == seqStart;
            const int64_t tokenBegin = token - seqStart;
            const int64_t tokenEnd = segmentEnd - seqStart;
            if (CanUseContiguousRowTiles(
                dimStart, dimCount,
                tokenEnd - tokenBegin)) {
                DispatchContiguousRowTiles(
                    seqStart, tokenBegin, tokenEnd,
                    stateLine, dimStart, dimCount,
                    historyOffset);
            } else {
                ProcessVectorTiles(seqStart, seqCount,
                    tokenBegin, tokenEnd, stateLine,
                    dimStart, dimCount, historyOffset);
            }
            if (ownsSequencePrefix && updatesState) {
                UpdateState(seqStart, seqEnd - seqStart, stateLine,
                    dimStart, dimCount, historyOffset, true);
            }
        }
        token = segmentEnd;
        if (token >= seqEnd) {
            ++seqIdx;
        }
    }
}


template <typename T, uint32_t PATH_ID>
__aicore__ inline void CausalConv1dUpdate<T, PATH_ID>::Process()
{
    if (scheduleMode_ == 2) {
        ProcessStateSafeFeatureBlocks();
        return;
    }
    if (scheduleMode_ == 1) {
        ProcessTokenFeatureShards();
        return;
    }
    const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t tokenDimGroup =
        tokenBlockNum_ * dimBlockNum_;
    const bool rotateTokenBlocks =
        tokenBlockNum_ > 1 &&
        tokenDimGroup > 0 &&
        blockNum % tokenDimGroup == 0 &&
        taskNum_ % tokenDimGroup == 0 &&
        taskNum_ > blockNum;
    const bool alternateUnevenPair = dimBlockNum_ == 2 && tokenBlockNum_ == 1 &&
        dim_ % ubFactor_ != 0;
    const int64_t baseTokenBlock =
        tokenBlockNum_ > 0 ?
            blockIdx -
                blockIdx / tokenBlockNum_ *
                    tokenBlockNum_ : 0;
    int64_t tokenRotation = 0;
    int64_t taskRound = 0;
    for (int64_t logicalTask = blockIdx; logicalTask < taskNum_;
        logicalTask += blockNum, ++taskRound) {
        int64_t taskIdx = logicalTask;
        if (rotateTokenBlocks) {
            int64_t rotatedTokenBlock =
                baseTokenBlock + tokenRotation;
            if (rotatedTokenBlock >= tokenBlockNum_) {
                rotatedTokenBlock -= tokenBlockNum_;
            }
            taskIdx +=
                rotatedTokenBlock - baseTokenBlock;
            ++tokenRotation;
            if (tokenRotation == tokenBlockNum_) {
                tokenRotation = 0;
            }
        }
        if (alternateUnevenPair && (taskRound & 1) != 0) {
            taskIdx ^= 1;
        }
        ProcessTask(taskIdx);
    }
}

} // namespace NsCausalConv1dUpdate
#endif // CAUSALCONV1DUPDATE_H
