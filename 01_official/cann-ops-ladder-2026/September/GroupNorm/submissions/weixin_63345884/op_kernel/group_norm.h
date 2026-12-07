/*!
 * \file group_norm.h
 * \brief Generic correctness-first GroupNorm kernel for Ascend 910B.
 */

#ifndef GROUP_NORM_H
#define GROUP_NORM_H

#include "kernel_operator.h"
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"
#include "group_norm_tiling_data.h"
#include "group_norm_tiling_key.h"

namespace NsGroupNorm {

using namespace AscendC;

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_9
using GroupNormActiveTilingData = GroupNormStaticShiftedTilingData;
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
using GroupNormActiveTilingData = GroupNormStaticRawTilingData;
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
using GroupNormActiveTilingData = GroupNormStaticPairTilingData;
#else
using GroupNormActiveTilingData = GroupNormTilingData;
#endif

constexpr int32_t REDUCE_HALF_ELEMENTS = 4096;
constexpr int32_t REDUCE_MAX_ELEMENTS = 8192;
constexpr int32_t REDUCE_DOUBLE_ELEMENTS = 16384;
constexpr int32_t BLOCK_BYTES = 32;
constexpr int32_t TINY_STATIC_MAX_ELEMENTS = 64;
constexpr int32_t TINY_STATIC_MAX_CHANNELS = 512;
constexpr uint32_t TINY_X_ADDR = 0;
constexpr uint32_t TINY_X1_ADDR = 512;
constexpr uint32_t TINY_X2_ADDR = 1024;
constexpr uint32_t TINY_REDUCE_ADDR = 1536;
constexpr uint32_t TINY_GAMMA_ADDR = 2048;
constexpr uint32_t TINY_BETA_ADDR = 4096;
constexpr uint8_t TINY_EVENT_IO = 0;
constexpr uint8_t TINY_EVENT_REDUCE = 1;

template <typename T>
class TinyStaticGroupNorm {
public:
    __aicore__ inline TinyStaticGroupNorm() = default;
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
        const GroupNormTinyTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        if (blockIdx_ >= tiling_->totalGroups) {
            return;
        }
        groupStart_ = blockIdx_ * tiling_->blockFactor;
        const int64_t gmOffset = groupStart_ * tiling_->groupElements;
        xGm_.SetGlobalBuffer((__gm__ T*)x + gmOffset);
        yGm_.SetGlobalBuffer((__gm__ T*)y + gmOffset);
        gammaGm_.SetGlobalBuffer((__gm__ float*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ float*)beta);
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tiling_->totalGroups) {
            return;
        }
        const int64_t count = tiling_->groupElements;
        const int64_t channelStart =
            (groupStart_ % tiling_->numGroups) * tiling_->channelsPerGroup;
        LocalTensor<T> ioLocal(TPosition::VECCALC, TINY_X_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> x1Local(
            TPosition::VECCALC, TINY_X1_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> x2Local(
            TPosition::VECCALC, TINY_X2_ADDR, TINY_STATIC_MAX_ELEMENTS);
        LocalTensor<float> reduceLocal(
            TPosition::VECCALC, TINY_REDUCE_ADDR, 2 * BLOCK_BYTES / sizeof(float));
        LocalTensor<float> gammaLocal(
            TPosition::VECCALC, TINY_GAMMA_ADDR, TINY_STATIC_MAX_CHANNELS);
        LocalTensor<float> betaLocal(
            TPosition::VECCALC, TINY_BETA_ADDR, TINY_STATIC_MAX_CHANNELS);

        DataCopyPad(ioLocal, xGm_,
            {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0}, {false, 0, 0, 0});
        DataCopyPad(gammaLocal, gammaGm_,
            {1, static_cast<uint16_t>(tiling_->channels * sizeof(float)), 0, 0},
            {false, 0, 0, 0});
        DataCopyPad(betaLocal, betaGm_,
            {1, static_cast<uint16_t>(tiling_->channels * sizeof(float)), 0, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        SetFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);
        WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
        WaitFlag<HardEvent::MTE2_S>(TINY_EVENT_REDUCE);

        if constexpr (sizeof(T) == sizeof(float)) {
            x1Local = ioLocal;
        } else {
            Cast(x1Local, ioLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }

        float mean;
        float variance;
        const float invCount = tiling_->invGroupElements;
        if constexpr (sizeof(T) == sizeof(float)) {
            WholeReduceSum(reduceLocal, x1Local, static_cast<int32_t>(count), 1, 1, 1, 8);
            Mul(x2Local, x1Local, x1Local, count);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(reduceLocal[BLOCK_BYTES / sizeof(float)], x2Local,
                static_cast<int32_t>(count), 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            mean = reduceLocal.GetValue(0) * invCount;
            const float secondMoment =
                reduceLocal.GetValue(BLOCK_BYTES / sizeof(float)) * invCount;
            variance = secondMoment - mean * mean;
            if (variance <= secondMoment * 0.01f) {
                Adds(x2Local, x1Local, -mean, count);
                PipeBarrier<PIPE_V>();
                Mul(x2Local, x2Local, x2Local, count);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(reduceLocal, x2Local,
                    static_cast<int32_t>(count), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
                variance = reduceLocal.GetValue(0) * invCount;
            }
        } else {
            WholeReduceSum(reduceLocal, x1Local, static_cast<int32_t>(count), 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            mean = reduceLocal.GetValue(0) * invCount;
            Adds(x2Local, x1Local, -mean, count);
            PipeBarrier<PIPE_V>();
            Mul(x2Local, x2Local, x2Local, count);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(reduceLocal, x2Local, static_cast<int32_t>(count), 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            WaitFlag<HardEvent::V_S>(TINY_EVENT_REDUCE);
            variance = reduceLocal.GetValue(0) * invCount;
        }
        const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);

        if (tiling_->spatial % (BLOCK_BYTES / sizeof(float)) == 0) {
            for (int64_t channel = 0; channel < tiling_->channelsPerGroup; ++channel) {
                const float gamma = gammaLocal.GetValue(channelStart + channel);
                const float beta = betaLocal.GetValue(channelStart + channel);
                const float scale = rstd * gamma;
                const float bias = beta - mean * scale;
                const int64_t localOffset = channel * tiling_->spatial;
                Muls(x1Local[localOffset], x1Local[localOffset], scale, tiling_->spatial);
                Adds(x1Local[localOffset], x1Local[localOffset], bias, tiling_->spatial);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(T) != sizeof(float)) {
                Store(ioLocal, x1Local, count);
            }
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            DataCopyPad(yGm_, ioLocal,
                {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
            return;
        }

        if constexpr (sizeof(T) == sizeof(float)) {
            // A group that fits in one FP32 vector block needs no aligned
            // channel offsets or split head/tail masks.
            if (count <= BLOCK_BYTES / sizeof(float)) {
                const UnaryRepeatParams repeatParams(1, 1, 8, 8);
                const uint64_t rowBits =
                    (static_cast<uint64_t>(1) << tiling_->spatial) - 1;
                for (int64_t channel = 0; channel < tiling_->channelsPerGroup; ++channel) {
                    const float gamma = gammaLocal.GetValue(channelStart + channel);
                    const float beta = betaLocal.GetValue(channelStart + channel);
                    const float scale = rstd * gamma;
                    const float bias = beta - mean * scale;
                    uint64_t mask[2] = {
                        rowBits << (channel * tiling_->spatial), 0};
                    Muls(x1Local, x1Local, scale, mask, 1, repeatParams);
                    Adds(x1Local, x1Local, bias, mask, 1, repeatParams);
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
                WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
                DataCopyPad(yGm_, ioLocal,
                    {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
                return;
            }
            // The initial Tiny load already made the complete resident group
            // available in x1Local.  For sub-block channel rows, keep Vector
            // operands 32-byte aligned and select only the logical row with a
            // mask; this avoids reloading every channel from GM.
            constexpr int32_t FP32_ELEMENTS_PER_BLOCK = BLOCK_BYTES / sizeof(float);
            constexpr int32_t FP32_ELEMENTS_PER_REPEAT = 256 / sizeof(float);
            const UnaryRepeatParams repeatParams(1, 1, 8, 8);
            for (int64_t channel = 0; channel < tiling_->channelsPerGroup; ++channel) {
                const float gamma = gammaLocal.GetValue(channelStart + channel);
                const float beta = betaLocal.GetValue(channelStart + channel);
                const float scale = rstd * gamma;
                const float bias = beta - mean * scale;
                const int64_t channelOffset = channel * tiling_->spatial;
                const int32_t leading = static_cast<int32_t>(
                    channelOffset % FP32_ELEMENTS_PER_BLOCK);
                if (leading == 0) {
                    Muls(x1Local[channelOffset], x1Local[channelOffset],
                        scale, tiling_->spatial);
                    Adds(x1Local[channelOffset], x1Local[channelOffset],
                        bias, tiling_->spatial);
                    continue;
                }
                const int64_t alignedOffset = channelOffset - leading;
                const int32_t repeatHead = FP32_ELEMENTS_PER_REPEAT - leading;
                const int32_t spatialCount = static_cast<int32_t>(tiling_->spatial);
                const int32_t headCount =
                    spatialCount < repeatHead ? spatialCount : repeatHead;
                const uint64_t headBits =
                    (static_cast<uint64_t>(1) << headCount) - 1;
                uint64_t headMask[2] = {headBits << leading, 0};
                Muls(x1Local[alignedOffset], x1Local[alignedOffset],
                    scale, headMask, 1, repeatParams);
                Adds(x1Local[alignedOffset], x1Local[alignedOffset],
                    bias, headMask, 1, repeatParams);
                const int32_t tailCount =
                    spatialCount - headCount;
                if (tailCount > 0) {
                    const int64_t tailOffset = channelOffset + headCount;
                    Muls(x1Local[tailOffset], x1Local[tailOffset], scale, tailCount);
                    Adds(x1Local[tailOffset], x1Local[tailOffset], bias, tailCount);
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            DataCopyPad(yGm_, ioLocal,
                {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
            return;
        }

        SetFlag<HardEvent::V_MTE2>(TINY_EVENT_IO);
        WaitFlag<HardEvent::V_MTE2>(TINY_EVENT_IO);
        for (int64_t channel = 0; channel < tiling_->channelsPerGroup; ++channel) {
            const int64_t channelOffset = channel * tiling_->spatial;
            if (channel != 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
                DataCopyPad(ioLocal, xGm_[channelOffset],
                    {1, static_cast<uint16_t>(tiling_->spatial * sizeof(T)), 0, 0},
                    {false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
                WaitFlag<HardEvent::MTE2_V>(TINY_EVENT_IO);
                if constexpr (sizeof(T) == sizeof(float)) {
                    Adds(x1Local, ioLocal, 0.0f, tiling_->spatial);
                } else {
                    Cast(x1Local, ioLocal, RoundMode::CAST_NONE, tiling_->spatial);
                }
                PipeBarrier<PIPE_V>();
            }
            const float gamma = gammaLocal.GetValue(channelStart + channel);
            const float beta = betaLocal.GetValue(channelStart + channel);
            const float scale = rstd * gamma;
            const float bias = beta - mean * scale;
            Muls(x1Local, x1Local, scale, tiling_->spatial);
            Adds(x1Local, x1Local, bias, tiling_->spatial);
            PipeBarrier<PIPE_V>();
            Store(ioLocal, x1Local, tiling_->spatial);
            SetFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            WaitFlag<HardEvent::V_MTE3>(TINY_EVENT_IO);
            DataCopyPad(yGm_[channelOffset], ioLocal,
                {1, static_cast<uint16_t>(tiling_->spatial * sizeof(T)), 0, 0});
            SetFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(TINY_EVENT_IO);
    }

private:
    __aicore__ inline void Store(
        const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count)
    {
        if constexpr (sizeof(T) == sizeof(float)) {
            Adds(dst, src, 0.0f, count);
        } else {
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
            Cast(dst, src, RoundMode::CAST_RINT, count);
#else
            Cast(dst, src, RoundMode::CAST_NONE, count);
#endif
        }
        PipeBarrier<PIPE_V>();
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> gammaGm_;
    GlobalTensor<float> betaGm_;
    const GroupNormTinyTilingData* tiling_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t groupStart_ = 0;
};

template <typename T, bool SINGLE_GROUP>
class StaticResidentGroupNorm {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
        const GroupNormTinyTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        const int64_t activeBlocks = SINGLE_GROUP ? tiling_->totalGroups :
            (tiling_->totalGroups + tiling_->blockFactor - 1) / tiling_->blockFactor;
        if (blockIdx_ >= activeBlocks) {
            return;
        }
        groupStart_ = SINGLE_GROUP ? blockIdx_ : blockIdx_ * tiling_->blockFactor;
        const int64_t offset = groupStart_ * tiling_->groupElements;
        xGm_.SetGlobalBuffer((__gm__ T*)x + offset);
        yGm_.SetGlobalBuffer((__gm__ T*)y + offset);
        gammaGm_.SetGlobalBuffer((__gm__ float*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ float*)beta);
    }

    __aicore__ inline void Process()
    {
        const int64_t activeBlocks = SINGLE_GROUP ? tiling_->totalGroups :
            (tiling_->totalGroups + tiling_->blockFactor - 1) / tiling_->blockFactor;
        if (blockIdx_ >= activeBlocks) {
            return;
        }
        constexpr int64_t CAPACITY = REDUCE_MAX_ELEMENTS;
        LocalTensor<T> ioLocal(TPosition::VECCALC, 0, CAPACITY);
        LocalTensor<float> x1Buffer(TPosition::VECCALC, 32768, CAPACITY);
        LocalTensor<float> x2Local(TPosition::VECCALC, 65536, CAPACITY);
        LocalTensor<float> reduceLocal(TPosition::VECCALC, 98304, 16);
        LocalTensor<float> gammaLocal(TPosition::VECCALC, 98368, 512);
        LocalTensor<float> betaLocal(TPosition::VECCALC, 100416, 512);
        LocalTensor<float> workLocal(TPosition::VECCALC, 102464, 128);
        const int64_t paramStart = SINGLE_GROUP ?
            (groupStart_ % tiling_->numGroups) * tiling_->channelsPerGroup : 0;
        const int64_t paramCount = SINGLE_GROUP ?
            tiling_->channelsPerGroup : tiling_->channels;
        DataCopyPad(gammaLocal, gammaGm_[paramStart],
            {1, static_cast<uint16_t>(paramCount * sizeof(float)), 0, 0},
            {false, 0, 0, 0});
        DataCopyPad(betaLocal, betaGm_[paramStart],
            {1, static_cast<uint16_t>(paramCount * sizeof(float)), 0, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(1);
        const int64_t groupCount = SINGLE_GROUP ? 1 :
            (tiling_->totalGroups - groupStart_ < tiling_->blockFactor ?
                tiling_->totalGroups - groupStart_ : tiling_->blockFactor);
        for (int64_t localGroup = 0; localGroup < groupCount; ++localGroup) {
            const int64_t groupOffset = localGroup * tiling_->groupElements;
            const int32_t count = static_cast<int32_t>(tiling_->groupElements);
            DataCopyPad(ioLocal, xGm_[groupOffset],
                {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0},
                {false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            if (localGroup == 0) {
                WaitFlag<HardEvent::MTE2_S>(1);
            }
            LocalTensor<float> x1Local = x1Buffer;
            if constexpr (sizeof(T) == sizeof(float)) {
                x1Local = ioLocal;
            } else {
                Cast(x1Local, ioLocal, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
            }
            ReduceSumSmall(reduceLocal, x1Local, x2Local, count);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(1);
            WaitFlag<HardEvent::V_S>(1);
            float sum = reduceLocal.GetValue(0);
            if (count > 4096) {
                sum += reduceLocal.GetValue(8);
            }
            const float mean = sum / static_cast<float>(count);
            Adds(x2Local, x1Local, -mean, count);
            PipeBarrier<PIPE_V>();
            Mul(x2Local, x2Local, x2Local, count);
            PipeBarrier<PIPE_V>();
            ReduceSumSmall(reduceLocal, x2Local, workLocal, count);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(1);
            WaitFlag<HardEvent::V_S>(1);
            float squareSum = reduceLocal.GetValue(0);
            if (count > 4096) {
                squareSum += reduceLocal.GetValue(8);
            }
            const float variance = squareSum / static_cast<float>(count);
            const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
            const int64_t channelStart = SINGLE_GROUP ? 0 :
                ((groupStart_ + localGroup) % tiling_->numGroups) *
                    tiling_->channelsPerGroup;
            for (int64_t channel = 0; channel < tiling_->channelsPerGroup; ++channel) {
                const float gamma = gammaLocal.GetValue(channelStart + channel);
                const float beta = betaLocal.GetValue(channelStart + channel);
                const float scale = rstd * gamma;
                const float bias = beta - mean * scale;
                Affine(x1Local, channel * tiling_->spatial,
                    static_cast<int32_t>(tiling_->spatial), scale, bias);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(T) != sizeof(float)) {
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
                Cast(ioLocal, x1Local, RoundMode::CAST_RINT, count);
#else
                Cast(ioLocal, x1Local, RoundMode::CAST_NONE, count);
#endif
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm_[groupOffset], ioLocal,
                {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
    }

private:
    __aicore__ inline void ReduceSumSmall(
        const LocalTensor<float>& dst, const LocalTensor<float>& src,
        const LocalTensor<float>& work, int32_t count)
    {
        const int32_t repeat = count / 64;
        const int32_t tail = count % 64;
        if (repeat > 0) {
            WholeReduceSum(work, src, 64, repeat, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        if (tail != 0) {
            WholeReduceSum(work[repeat], src[count - tail], tail, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        const int32_t partialCount = repeat + (tail != 0);
        if (partialCount <= 64) {
            WholeReduceSum(dst, work, partialCount, 1, 1, 1, 8);
        } else {
            const int32_t finalTail = partialCount - 64;
            WholeReduceSum(dst, work, 64, 1, 1, 1, 8);
            WholeReduceSum(dst[8], work[64], finalTail, 1, 1, 1, 8);
        }
    }

    __aicore__ inline void Affine(
        const LocalTensor<float>& tensor, int64_t offset, int32_t count,
        float scale, float bias)
    {
        const int32_t leading = static_cast<int32_t>(offset % 8);
        if (leading == 0) {
            Muls(tensor[offset], tensor[offset], scale, count);
            Adds(tensor[offset], tensor[offset], bias, count);
            return;
        }
        const int64_t alignedOffset = offset - leading;
        const int32_t headCount = count < 64 - leading ? count : 64 - leading;
        const uint64_t headBits = (static_cast<uint64_t>(1) << headCount) - 1;
        uint64_t headMask[2] = {headBits << leading, 0};
        const UnaryRepeatParams repeatParams(1, 1, 8, 8);
        Muls(tensor[alignedOffset], tensor[alignedOffset],
            scale, headMask, 1, repeatParams);
        Adds(tensor[alignedOffset], tensor[alignedOffset],
            bias, headMask, 1, repeatParams);
        if (count > headCount) {
            Muls(tensor[offset + headCount], tensor[offset + headCount],
                scale, count - headCount);
            Adds(tensor[offset + headCount], tensor[offset + headCount],
                bias, count - headCount);
        }
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> gammaGm_;
    GlobalTensor<float> betaGm_;
    const GroupNormTinyTilingData* tiling_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t groupStart_ = 0;
};

template <uint32_t Address, uint32_t Bytes>
class StaticStorage {
public:
    template <typename U>
    __aicore__ inline LocalTensor<U> Get()
    {
        return LocalTensor<U>(TPosition::VECCALC, Address, Bytes / sizeof(U));
    }
};

// One fixed UB input slot.  Parameter slots are copied once and consumed by
// Scalar; the streaming input slot is released by Vector before the next DMA.
template <uint32_t Address, uint32_t Bytes, uint8_t EventId, bool Scalar = false>
class StaticInputSlot : public StaticStorage<Address, Bytes> {
public:
    template <typename U>
    __aicore__ inline LocalTensor<U> AllocTensor()
    {
        Drain();
        return this->template Get<U>();
    }
    template <typename U>
    __aicore__ inline void EnQue(const LocalTensor<U>&)
    {
        if constexpr (Scalar) {
            SetFlag<HardEvent::MTE2_S>(EventId);
        } else {
            SetFlag<HardEvent::MTE2_V>(EventId);
        }
    }
    template <typename U>
    __aicore__ inline LocalTensor<U> DeQue()
    {
        if constexpr (Scalar) {
            WaitFlag<HardEvent::MTE2_S>(EventId);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EventId);
        }
        return this->template Get<U>();
    }
    template <typename U>
    __aicore__ inline void FreeTensor(const LocalTensor<U>&)
    {
        if constexpr (!Scalar) {
            SetFlag<HardEvent::V_MTE2>(EventId);
            released_ = true;
        }
    }
    __aicore__ inline void Drain()
    {
        if constexpr (!Scalar) {
            if (released_) {
                WaitFlag<HardEvent::V_MTE2>(EventId);
                released_ = false;
            }
        }
    }
private:
    bool released_ = false;
};

template <uint32_t Address, uint32_t Bytes, uint8_t EventId>
class StaticOutputSlot : public StaticStorage<Address, Bytes> {
public:
    template <typename U>
    __aicore__ inline LocalTensor<U> AllocTensor()
    {
        Drain();
        return this->template Get<U>();
    }
    template <typename U>
    __aicore__ inline void EnQue(const LocalTensor<U>&)
    {
        SetFlag<HardEvent::V_MTE3>(EventId);
    }
    template <typename U>
    __aicore__ inline LocalTensor<U> DeQue()
    {
        WaitFlag<HardEvent::V_MTE3>(EventId);
        return this->template Get<U>();
    }
    template <typename U>
    __aicore__ inline void FreeTensor(const LocalTensor<U>&)
    {
        SetFlag<HardEvent::MTE3_V>(EventId);
        released_ = true;
    }
    __aicore__ inline void Drain()
    {
        if (released_) {
            WaitFlag<HardEvent::MTE3_V>(EventId);
            released_ = false;
        }
    }
private:
    bool released_ = false;
};

// Two fixed 64KiB slots bind input and output without a TPipe allocator.
// Every slot is reused only after its previous Vector or MTE3 consumer ends.
class StaticBoundQueue {
public:
    template <typename U>
    __aicore__ inline LocalTensor<U> AllocTensor()
    {
        allocatedSlot_ = writeSlot_;
        DrainSlot(allocatedSlot_);
        writeSlot_ ^= 1;
        return Tensor<U>(allocatedSlot_);
    }
    template <QuePosition Source, QuePosition Destination, typename U>
    __aicore__ inline void EnQue(const LocalTensor<U>&)
    {
        if constexpr (Source == QuePosition::GM) {
            SetFlag<HardEvent::MTE2_V>(allocatedSlot_);
        } else {
            SetFlag<HardEvent::V_MTE3>(liveSlot_);
        }
    }
    template <QuePosition Source, QuePosition Destination, typename U>
    __aicore__ inline LocalTensor<U> DeQue()
    {
        if constexpr (Source == QuePosition::GM) {
            liveSlot_ = readSlot_;
            readSlot_ ^= 1;
            outputPhase_ = false;
            WaitFlag<HardEvent::MTE2_V>(liveSlot_);
        } else {
            WaitFlag<HardEvent::V_MTE3>(liveSlot_);
            outputPhase_ = true;
        }
        return Tensor<U>(liveSlot_);
    }
    template <typename U>
    __aicore__ inline void FreeTensor(const LocalTensor<U>&)
    {
        if (outputPhase_) {
            SetFlag<HardEvent::MTE3_MTE2>(liveSlot_);
            released_[liveSlot_] = 2;
        } else {
            SetFlag<HardEvent::V_MTE2>(liveSlot_);
            released_[liveSlot_] = 1;
        }
    }
    __aicore__ inline void Drain()
    {
        DrainSlot(0);
        DrainSlot(1);
    }
private:
    template <typename U>
    __aicore__ inline LocalTensor<U> Tensor(uint8_t slot)
    {
        return LocalTensor<U>(TPosition::VECCALC, static_cast<uint32_t>(slot) * 65536,
            65536 / sizeof(U));
    }
    __aicore__ inline void DrainSlot(uint8_t slot)
    {
        if (released_[slot] == 1) {
            WaitFlag<HardEvent::V_MTE2>(slot);
        } else if (released_[slot] == 2) {
            WaitFlag<HardEvent::MTE3_MTE2>(slot);
        }
        released_[slot] = 0;
    }
    uint8_t released_[2] = {0, 0};
    uint8_t allocatedSlot_ = 0;
    uint8_t writeSlot_ = 0;
    uint8_t readSlot_ = 0;
    uint8_t liveSlot_ = 0;
    bool outputPhase_ = false;
};

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
// Keep the distinct static member layout out of shared worker symbols.
namespace StaticPair {
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
namespace StaticBound {
#endif

template <typename T>
class GroupNorm {
public:
    __aicore__ inline GroupNorm() = default;
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, const GroupNormActiveTilingData* tilingData);
    __aicore__ inline void Process();
#if GROUPNORM_TPL_IS_BOUND_MODE
    __aicore__ inline void ProcessLowAFirstTile();
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_5 || \
    TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_6
    __aicore__ inline void ProcessRawFp32();
#endif
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_4
    __aicore__ inline void ProcessResidentF32();
    __aicore__ inline void ComputeResidentStatistics(
        int64_t groupOffset, float& mean, float& meanCorrection, float& variance);
    __aicore__ inline void NormalizeResident(
        int64_t localGroup, int64_t globalGroup, float mean, float meanCorrection, float rstd,
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal);
#endif
#endif
#if GROUPNORM_TPL_IS_TWOBYTE_STREAM_MODE
    __aicore__ inline void ProcessTwoByteShiftedMoments();
    __aicore__ inline void ProcessTwoByteRawMoments();
#endif
#if GROUPNORM_TPL_IS_STATIC_STORAGE_MODE
    __aicore__ inline void FinishStatic()
    {
        inputQueueX_.Drain();
        outputQueueY_.Drain();
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
        inOutQueue_.Drain();
#endif
    }
#endif

private:
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
    __aicore__ __attribute__((noinline)) void RefineFp32Mean(
        int64_t groupOffset, float& mean, float& rstd)
    {
        // Recompute only cancellation-prone groups about a representable
        // anchor. Keep the small mean correction separate through affine.
        meanAnchor_ = mean;
        float sum = 0.0f;
        float correction = 0.0f;
        float mergedVariance = 0.0f;
        int64_t processed = 0;
        CopyInX(groupOffset, Min(tiling_->ubFactor, tiling_->groupElements));
        for (int64_t offset = 0; offset < tiling_->groupElements;
             offset += tiling_->ubFactor) {
            const int32_t count = static_cast<int32_t>(
                Min(tiling_->ubFactor, tiling_->groupElements - offset));
            inputLocal_ = inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, T>();
            x1Local_ = inputLocal_;
            const int64_t nextOffset = offset + tiling_->ubFactor;
            if (nextOffset < tiling_->groupElements) {
                CopyInX(groupOffset + nextOffset,
                    Min(tiling_->ubFactor, tiling_->groupElements - nextOffset));
            }
            Adds(x1Local_, x1Local_, -meanAnchor_, count);
            PipeBarrier<PIPE_V>();
            ReduceSum(reduceLocal_, x1Local_, x2Local_, count);
            const float tileSum = ReadReduceResult(count);
            const float tileMean = tileSum / static_cast<float>(count);
            Adds(x1Local_, x1Local_, -tileMean, count);
            PipeBarrier<PIPE_V>();
            Mul(x1Local_, x1Local_, x1Local_, count);
            PipeBarrier<PIPE_V>();
            ReduceSum(reduceLocal_, x1Local_, x2Local_, count);
            const float tileVariance = ReadReduceResult(count) / static_cast<float>(count);
            ReleaseStatisticsInput();
            if (processed == 0) {
                mergedVariance = tileVariance;
            } else {
                const float newCount = static_cast<float>(processed + count);
                const float weightA = static_cast<float>(processed) / newCount;
                const float weightB = static_cast<float>(count) / newCount;
                const float delta = sum / static_cast<float>(processed) - tileMean;
                mergedVariance = mergedVariance * weightA + tileVariance * weightB +
                    weightA * weightB * delta * delta;
            }
            KahanAdd(tileSum, sum, correction);
            processed += count;
        }
        mean = sum / static_cast<float>(tiling_->groupElements);
        rstd = 1.0f / sqrt(mergedVariance + tiling_->epsilon);
    }
    float meanAnchor_ = 0.0f;
#endif
    __aicore__ inline int64_t CeilDiv(int64_t value, int64_t divisor) const
    {
        return (value + divisor - 1) / divisor;
    }

    __aicore__ inline int64_t Min(int64_t lhs, int64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
    __aicore__ inline bool UseUniformPaddedOutput() const
    {
        constexpr int64_t elementsPerBlock = BLOCK_BYTES / sizeof(T);
        // At least two padded channel rows fit in one output tile.
        return tiling_->channelsPerGroup > 1 &&
            tiling_->spatial % elementsPerBlock != 0 &&
            CeilDiv(tiling_->spatial, elementsPerBlock) * elementsPerBlock <=
                tiling_->outputFactor / 2;
    }
    __aicore__ inline void PrefetchRawOutput(int64_t groupOffset)
    {
        if (!UseUniformPaddedOutput()) {
            CopyInX(groupOffset, FirstOutputCount());
            return;
        }
        constexpr int64_t elementsPerBlock = BLOCK_BYTES / sizeof(T);
        const int64_t packedRowStride =
            CeilDiv(tiling_->spatial, elementsPerBlock) * elementsPerBlock;
        const int64_t coefficientElements = CeilDiv(tiling_->channelsPerGroup, 8) * 64;
        const int64_t biasOffset = (coefficientElements / 128) * 128 + 64;
        const bool coefficientsFit = biasOffset + coefficientElements <= REDUCE_MAX_ELEMENTS;
        const int64_t gapBlocks = tiling_->channelsPerGroup >= 8 && coefficientsFit &&
            packedRowStride / 8 <= 252 && (packedRowStride / 8) % 4 == 0 ? 1 : 0;
        const int64_t rowStride = packedRowStride + gapBlocks * elementsPerBlock;
        const int64_t channelCount = Min(
            tiling_->channelsPerGroup, tiling_->outputFactor / rowStride);
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(channelCount);
        params.blockLen = static_cast<uint32_t>(tiling_->spatial * sizeof(T));
        params.srcStride = 0;
        params.dstStride = static_cast<uint32_t>(gapBlocks);
        DataCopyPadExtParams<T> padding;
        padding.isPad = true;
        padding.leftPadding = 0;
        padding.rightPadding = static_cast<uint8_t>(packedRowStride - tiling_->spatial);
        padding.paddingValue = static_cast<T>(0);
        LocalTensor<T> batch = inputQueueX_.AllocTensor<T>();
        DataCopyPad(batch, xGm_[groupOffset], params, padding);
        inputQueueX_.EnQue(batch);
    }
#endif

    __aicore__ inline RoundMode OutputRoundMode() const
    {
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        return RoundMode::CAST_RINT;
#else
        return RoundMode::CAST_NONE;
#endif
    }

    __aicore__ inline void CopyInAffine();
    __aicore__ inline void CopyInX(int64_t offset, int64_t count);
    __aicore__ inline void CopyOutY(int64_t offset, int64_t count);
    __aicore__ inline void LoadAsFloat(int64_t offset, int64_t count);
    __aicore__ inline void LoadPrefetchedAsFloat(int64_t count);
    __aicore__ inline int64_t FirstOutputCount() const;
    __aicore__ inline void LoadStatisticsAsFloat(int64_t offset, int64_t count);
    __aicore__ inline void ReleaseStatisticsInput();
    __aicore__ inline void StoreFromFloat(int64_t offset, int64_t count);
    __aicore__ inline void ReduceSumSmall(
        const LocalTensor<float>& dst, const LocalTensor<float>& src,
        const LocalTensor<float>& work, int32_t count);
    __aicore__ inline void ReduceSum(
        const LocalTensor<float>& dst, const LocalTensor<float>& src,
        const LocalTensor<float>& work, int32_t count);
    __aicore__ inline float ReadReduceResult(int32_t count);
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
    __aicore__ inline float ReduceResidentSum(const LocalTensor<float>& src, int32_t count)
    {
        // Use the same counter-mode accumulator as the 910B ReduceSum API.
        // The consumer is Scalar, so no UB publication or TPipe event pool
        // is needed. Preserve the vendor reduction association and mask reset.
        set_mask_count();
        set_vector_mask(0, count);
        vcadd(reinterpret_cast<__ubuf__ float*>(reduceLocal_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr()), 1, 1, 1, 8, 1);
        SetFlag<HardEvent::V_S>(1);
        WaitFlag<HardEvent::V_S>(1);
        const float result = GetReduceRepeatSumSpr<float>();
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        return result;
    }
#endif
    __aicore__ inline void KahanAdd(float value, float& sum, float& correction) const;
    __aicore__ inline float ComputeMean(int64_t groupOffset);
    __aicore__ inline float ComputeVariance(int64_t groupOffset, float mean);
    template <int32_t PrefetchMode, bool FirstInputReady, bool PrefetchFirstOutput>
    __aicore__ inline void ComputeStatistics(
        int64_t groupOffset, float& mean, float& variance);
#if GROUPNORM_TPL_IS_STATIC_STORAGE_MODE
    __aicore__ __attribute__((always_inline)) inline void RecomputeShiftedStatistics(
#else
    __aicore__ __attribute__((noinline)) void RecomputeShiftedStatistics(
#endif
        int64_t groupOffset, float& mean, float& variance);
#if GROUPNORM_TPL_IS_BOUND_MODE
    __aicore__ inline void ComputeLowATwoByteMoments(float& mean, float& variance);
#endif
    __aicore__ inline void ProcessFullGroup(
        int64_t localGroup, int64_t globalGroup,
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal);
    __aicore__ inline void ProcessResidentPair(
        int64_t globalGroup,
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal);
    __aicore__ inline void AffineUnalignedResidentSlice(
        const LocalTensor<float>& tensor, int64_t offset, int32_t count,
        float scale, float bias);
    template <bool FirstInputReady>
    __aicore__ inline void NormalizeGroup(
        int64_t localGroup, int64_t globalGroup, float mean, float rstd,
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal);

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_4
    static constexpr int32_t RESIDENT_TILE_DEPTH = 4;
    static constexpr int32_t RESIDENT_WORK_ELEMENTS = 2048;
    LocalTensor<float> residentTiles_[RESIDENT_TILE_DEPTH];
    int64_t residentTileCount_ = 0;
#endif

private:
#if GROUPNORM_TPL_IS_STATIC_STORAGE_MODE
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
    StaticBoundQueue inOutQueue_;
#endif
    StaticInputSlot<0, 32768, 0> inputQueueX_;
    StaticOutputSlot<32768, 32768, 0> outputQueueY_;
    StaticStorage<65536, 65536> x1Buf_;
    StaticStorage<131072, 32768> x2Buf_;
    StaticStorage<163840, 32> reduceBuf_;
    StaticInputSlot<163872, 2048, 2, true> inputQueueGamma_;
    StaticInputSlot<165920, 2048, 3, true> inputQueueBeta_;
#else
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQueueX_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> inOutQueue_;
    TQue<QuePosition::VECIN, 1> inputQueueGamma_;
    TQue<QuePosition::VECIN, 1> inputQueueBeta_;
    TQue<QuePosition::VECOUT, 1> outputQueueY_;
    TBuf<QuePosition::VECCALC> x1Buf_;
    TBuf<QuePosition::VECCALC> x2Buf_;
    TBuf<QuePosition::VECCALC> reduceBuf_;
#endif

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> gammaGm_;
    GlobalTensor<float> betaGm_;

    LocalTensor<float> x1Local_;
    LocalTensor<float> x2Local_;
    LocalTensor<float> reduceLocal_;
    LocalTensor<T> inputLocal_;

    const GroupNormActiveTilingData* tiling_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t groupStart_ = 0;
    int64_t outputChannelBegin_ = 0;
    int64_t outputChannelEnd_ = 0;

    constexpr static int64_t ELEMENTS_PER_BLOCK = BLOCK_BYTES / sizeof(T);
};

template <typename T>
__aicore__ inline void GroupNorm<T>::Init(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, const GroupNormActiveTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = GetBlockIdx();
    const int64_t activeBlockCount = tiling_->outputSplitWorkers == 2 ?
        tiling_->totalGroups * 2 :
        CeilDiv(tiling_->totalGroups, tiling_->blockFactor);
    if (blockIdx_ >= activeBlockCount) {
        return;
    }
    const int64_t logicalBlockIdx = blockIdx_ / tiling_->outputSplitWorkers;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_5
    groupStart_ = logicalBlockIdx;
#else
    groupStart_ = logicalBlockIdx * tiling_->blockFactor;
#endif
    outputChannelBegin_ = 0;
    outputChannelEnd_ = tiling_->channelsPerGroup;
    if (tiling_->outputSplitWorkers == 2) {
        const int64_t channelsPerWorker = tiling_->channelsPerGroup / 2;
        outputChannelBegin_ = (blockIdx_ % 2) * channelsPerWorker;
        outputChannelEnd_ = outputChannelBegin_ + channelsPerWorker;
    }
    const int64_t gmOffset = groupStart_ * tiling_->groupElements;

    xGm_.SetGlobalBuffer((__gm__ T*)x + gmOffset);
    yGm_.SetGlobalBuffer((__gm__ T*)y + gmOffset);
#if GROUPNORM_TPL_IS_STATIC_STREAM_MODE
    const int64_t paramStart = (groupStart_ % tiling_->numGroups) * tiling_->channelsPerGroup;
    gammaGm_.SetGlobalBuffer((__gm__ float*)gamma + paramStart);
    betaGm_.SetGlobalBuffer((__gm__ float*)beta + paramStart);
#else
    gammaGm_.SetGlobalBuffer((__gm__ float*)gamma);
    betaGm_.SetGlobalBuffer((__gm__ float*)beta);
#endif

#if !GROUPNORM_TPL_IS_STATIC_STORAGE_MODE
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) == sizeof(float)) {
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_4
        pipe_.InitBuffer(inOutQueue_,
            RESIDENT_TILE_DEPTH, tiling_->outputFactor * sizeof(T));
#else
        pipe_.InitBuffer(inOutQueue_, 2, tiling_->outputFactor * sizeof(T));
#endif
    } else {
#endif
        const int32_t inputQueueDepth = tiling_->statisticsPrefetchMode == 2 ? 2 : 1;
        pipe_.InitBuffer(inputQueueX_, inputQueueDepth, tiling_->outputFactor * sizeof(T));
        pipe_.InitBuffer(outputQueueY_, 1, tiling_->outputFactor * sizeof(T));
#if GROUPNORM_TPL_IS_BOUND_MODE
    }
#endif
    pipe_.InitBuffer(inputQueueGamma_, 1, tiling_->channelsAlign * sizeof(float));
    pipe_.InitBuffer(inputQueueBeta_, 1, tiling_->channelsAlign * sizeof(float));
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) != sizeof(float)) {
#endif
        pipe_.InitBuffer(x1Buf_, tiling_->outputFactor * sizeof(float));
#if GROUPNORM_TPL_IS_BOUND_MODE
    }
#endif
    pipe_.InitBuffer(x2Buf_, Min(tiling_->ubFactor, REDUCE_MAX_ELEMENTS) * sizeof(float)
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_4
        + RESIDENT_WORK_ELEMENTS * sizeof(float)
#endif
    );
    pipe_.InitBuffer(reduceBuf_, BLOCK_BYTES);
#endif

#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) != sizeof(float)) {
#endif
        x1Local_ = x1Buf_.Get<float>();
#if GROUPNORM_TPL_IS_BOUND_MODE
    }
#endif
    x2Local_ = x2Buf_.Get<float>();
    reduceLocal_ = reduceBuf_.Get<float>();
}

template <typename T>
__aicore__ inline void GroupNorm<T>::CopyInAffine()
{
    LocalTensor<float> gammaLocal = inputQueueGamma_.AllocTensor<float>();
    LocalTensor<float> betaLocal = inputQueueBeta_.AllocTensor<float>();
#if GROUPNORM_TPL_IS_STATIC_STREAM_MODE
    const int64_t paramCount = tiling_->channelsPerGroup;
#else
    const int64_t paramCount = tiling_->channels;
#endif
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    DataCopyPad(gammaLocal, gammaGm_,
        {1, static_cast<uint16_t>(paramCount * sizeof(float)), 0, 0}, {false, 0, 0, 0});
    DataCopyPad(betaLocal, betaGm_,
        {1, static_cast<uint16_t>(paramCount * sizeof(float)), 0, 0}, {false, 0, 0, 0});
#else
    DataCopy(gammaLocal, gammaGm_, tiling_->channelsAlign);
    DataCopy(betaLocal, betaGm_, tiling_->channelsAlign);
#endif
    inputQueueGamma_.EnQue(gammaLocal);
    inputQueueBeta_.EnQue(betaLocal);
}

template <typename T>
__aicore__ inline void GroupNorm<T>::CopyInX(int64_t offset, int64_t count)
{
#if GROUPNORM_TPL_IS_BOUND_MODE
    LocalTensor<T> xLocal;
    if constexpr (sizeof(T) == sizeof(float)) {
        xLocal = inOutQueue_.AllocTensor<T>();
    } else {
        xLocal = inputQueueX_.AllocTensor<T>();
    }
#else
    LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
#endif
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    if constexpr (sizeof(T) == sizeof(float)) {
        if (count == REDUCE_DOUBLE_ELEMENTS) {
            // 16K FP32 is 65536B, one byte beyond uint16 blockLen.  Express
            // the same contiguous transfer as two legal 32KiB blocks.
            DataCopyPad(xLocal, xGm_[offset],
                {2, static_cast<uint16_t>(32768), 0, 0}, {false, 0, 0, 0});
        } else {
            DataCopyPad(xLocal, xGm_[offset],
                {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0}, {false, 0, 0, 0});
        }
    } else {
        DataCopyPad(xLocal, xGm_[offset],
            {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0}, {false, 0, 0, 0});
    }
#else
    const int64_t alignedCount = CeilDiv(count, ELEMENTS_PER_BLOCK) * ELEMENTS_PER_BLOCK;
    DataCopy(xLocal, xGm_[offset], alignedCount);
#endif
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) == sizeof(float)) {
        inOutQueue_.template EnQue<QuePosition::GM, QuePosition::VECIN, T>(xLocal);
    } else {
        inputQueueX_.EnQue(xLocal);
    }
#else
    inputQueueX_.EnQue(xLocal);
#endif
}

template <typename T>
__aicore__ inline void GroupNorm<T>::CopyOutY(int64_t offset, int64_t count)
{
    LocalTensor<T> yLocal = outputQueueY_.DeQue<T>();
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    DataCopyPad(yGm_[offset], yLocal,
        {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
#else
    const int64_t alignedCount = CeilDiv(count, ELEMENTS_PER_BLOCK) * ELEMENTS_PER_BLOCK;
    if (count == alignedCount) {
        DataCopy(yGm_[offset], yLocal, count);
    } else {
        const int64_t prefix = alignedCount - ELEMENTS_PER_BLOCK;
        if (prefix > 0) {
            DataCopy(yGm_[offset], yLocal, prefix);
        }
        SetAtomicAdd<T>();
        DataCopy(yGm_[offset + prefix], yLocal[prefix], ELEMENTS_PER_BLOCK);
        SetAtomicNone();
    }
#endif
    outputQueueY_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void GroupNorm<T>::LoadAsFloat(int64_t offset, int64_t count)
{
    CopyInX(offset, count);
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) == sizeof(float)) {
        inputLocal_ = inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, T>();
        x1Local_ = inputLocal_;
        return;
    }
#endif
    LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(x1Local_, xLocal, 0.0f, count);
    } else {
        Cast(x1Local_, xLocal, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();
    inputQueueX_.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void GroupNorm<T>::LoadPrefetchedAsFloat(int64_t count)
{
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) == sizeof(float)) {
        inputLocal_ =
            inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, T>();
        x1Local_ = inputLocal_;
        return;
    }
#endif
    LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    Cast(x1Local_, xLocal, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    inputQueueX_.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline int64_t GroupNorm<T>::FirstOutputCount() const
{
    if (tiling_->spatial % (BLOCK_BYTES / sizeof(float)) == 0 &&
        tiling_->spatial < tiling_->outputFactor) {
        const int64_t channelsPerTile = tiling_->outputFactor / tiling_->spatial;
        return Min(channelsPerTile, tiling_->channelsPerGroup) * tiling_->spatial;
    }
    return Min(tiling_->outputFactor, tiling_->spatial);
}

template <typename T>
__aicore__ inline void GroupNorm<T>::LoadStatisticsAsFloat(int64_t offset, int64_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        CopyInX(offset, count);
        inputLocal_ = inputQueueX_.DeQue<T>();
        x1Local_ = inputLocal_;
    } else {
        LoadAsFloat(offset, count);
    }
}

template <typename T>
__aicore__ inline void GroupNorm<T>::ReleaseStatisticsInput()
{
    if constexpr (sizeof(T) == sizeof(float)) {
#if GROUPNORM_TPL_IS_BOUND_MODE
        inOutQueue_.FreeTensor(inputLocal_);
#else
        inputQueueX_.FreeTensor(inputLocal_);
        x1Local_ = x1Buf_.Get<float>();
#endif
    }
}

template <typename T>
__aicore__ inline void GroupNorm<T>::StoreFromFloat(int64_t offset, int64_t count)
{
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) == sizeof(float)) {
        inOutQueue_.template EnQue<QuePosition::VECOUT, QuePosition::GM, T>(inputLocal_);
        LocalTensor<T> yLocal =
            inOutQueue_.template DeQue<QuePosition::VECOUT, QuePosition::GM, T>();
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        if (count == REDUCE_DOUBLE_ELEMENTS) {
            DataCopyPad(yGm_[offset], yLocal,
                {2, static_cast<uint16_t>(32768), 0, 0});
        } else {
            DataCopyPad(yGm_[offset], yLocal,
                {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
        }
#else
        const int64_t alignedCount = CeilDiv(count, ELEMENTS_PER_BLOCK) * ELEMENTS_PER_BLOCK;
        if (count == alignedCount) {
            DataCopy(yGm_[offset], yLocal, count);
        } else {
            const int64_t prefix = alignedCount - ELEMENTS_PER_BLOCK;
            if (prefix > 0) {
                DataCopy(yGm_[offset], yLocal, prefix);
            }
            SetAtomicAdd<T>();
            DataCopy(yGm_[offset + prefix], yLocal[prefix], ELEMENTS_PER_BLOCK);
            SetAtomicNone();
        }
#endif
        inOutQueue_.FreeTensor(yLocal);
        return;
    }
#endif
    LocalTensor<T> yLocal = outputQueueY_.AllocTensor<T>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(yLocal, x1Local_, 0.0f, count);
    } else {
        Cast(yLocal, x1Local_, OutputRoundMode(), count);
    }
    PipeBarrier<PIPE_V>();
    outputQueueY_.EnQue(yLocal);
    CopyOutY(offset, count);
}

template <typename T>
__aicore__ inline void GroupNorm<T>::ReduceSumSmall(
    const LocalTensor<float>& dst, const LocalTensor<float>& src,
    const LocalTensor<float>& work, int32_t count)
{
    const int32_t repeat = count / 64;
    const int32_t tail = count % 64;
    if (repeat > 0) {
        WholeReduceSum(work, src, 64, repeat, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }
    if (tail != 0) {
        WholeReduceSum(work[repeat], src[count - tail], tail, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, work, repeat + 1, 1, 1, 1, 8);
    } else {
        WholeReduceSum(dst, work, repeat, 1, 1, 1, 8);
    }
}

template <typename T>
__aicore__ inline void GroupNorm<T>::ReduceSum(
    const LocalTensor<float>& dst, const LocalTensor<float>& src,
    const LocalTensor<float>& work, int32_t count)
{
    if (tiling_->groupElements <= REDUCE_MAX_ELEMENTS) {
        // Whole-group resident inputs use the vendor reduction directly.
        // Keep the hand-tuned tree for large-group full/tail tiles, where the
        // generic API previously regressed MTE/Vector-heavy cases.
        AscendC::ReduceSum<float, true>(dst, src, work, count);
        PipeBarrier<PIPE_V>();
        return;
    }
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (sizeof(T) == sizeof(float)) {
        if (count == REDUCE_DOUBLE_ELEMENTS) {
            // Keep both 8K first-level trees in the existing 8K scratch and
            // reduce their concatenated partials together.  Each 8K half
            // produces 1024 FP32 partial elements, so the two ranges are
            // disjoint and occupy only the first quarter of `work`.
            constexpr int32_t HALF_PARTIAL_ELEMENTS =
                REDUCE_MAX_ELEMENTS / (BLOCK_BYTES / sizeof(float));
            BlockReduceSum(work, src, 128, 64, 1, 1, 8);
            BlockReduceSum(work[HALF_PARTIAL_ELEMENTS], src[REDUCE_MAX_ELEMENTS],
                128, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(work, work, 32, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, work, 64, 4, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            return;
        }
    }
#endif
    if (count > REDUCE_MAX_ELEMENTS) {
        BlockReduceSum(work, src, 128, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(work, work, 16, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, work, 64, 2, 1, 1, 8);
        PipeBarrier<PIPE_V>();

        const int32_t tailCount = count - REDUCE_MAX_ELEMENTS;
        if (tailCount == REDUCE_MAX_ELEMENTS) {
            BlockReduceSum(work, src[REDUCE_MAX_ELEMENTS], 128, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(work, work, 16, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst[2], work, 64, 2, 1, 1, 8);
        } else if (tailCount <= REDUCE_HALF_ELEMENTS) {
            dst(3) = 0.0f;
            ReduceSumSmall(dst[2], src[REDUCE_MAX_ELEMENTS], work, tailCount);
        } else {
            BlockReduceSum(work, src[REDUCE_MAX_ELEMENTS], 64, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(work, work, 8, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst[2], work, 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            ReduceSumSmall(dst[3], src[REDUCE_MAX_ELEMENTS + REDUCE_HALF_ELEMENTS],
                work, tailCount - REDUCE_HALF_ELEMENTS);
        }
    } else if (count == REDUCE_MAX_ELEMENTS) {
        BlockReduceSum(work, src, 128, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(work, work, 16, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, work, 64, 2, 1, 1, 8);
    } else if (count <= REDUCE_HALF_ELEMENTS) {
        ReduceSumSmall(dst, src, work, count);
    } else {
        BlockReduceSum(work, src, 64, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(work, work, 8, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, work, 64, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        ReduceSumSmall(dst[1], src[REDUCE_HALF_ELEMENTS], work, count - REDUCE_HALF_ELEMENTS);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline float GroupNorm<T>::ReadReduceResult(int32_t count)
{
    const event_t eventId = static_cast<event_t>(0);
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
    const float first = reduceLocal_.GetValue(0);
    if (tiling_->groupElements <= REDUCE_MAX_ELEMENTS) {
        return first;
    }
    if (count <= REDUCE_HALF_ELEMENTS) {
        return first;
    }
    const float firstPair = first + reduceLocal_.GetValue(1);
    return count > REDUCE_MAX_ELEMENTS ?
        firstPair + reduceLocal_.GetValue(2) + reduceLocal_.GetValue(3) : firstPair;
}

template <typename T>
__aicore__ inline void GroupNorm<T>::KahanAdd(float value, float& sum, float& correction) const
{
    const float adjusted = value - correction;
    const float next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
}

template <typename T>
__aicore__ inline float GroupNorm<T>::ComputeMean(int64_t groupOffset)
{
    float sum = 0.0f;
    float correction = 0.0f;
    for (int64_t offset = 0; offset < tiling_->groupElements; offset += tiling_->ubFactor) {
        const int64_t count = Min(tiling_->ubFactor, tiling_->groupElements - offset);
        LoadAsFloat(groupOffset + offset, count);
        ReduceSum(reduceLocal_, x1Local_, x2Local_, static_cast<int32_t>(count));
        const float tileSum = ReadReduceResult(static_cast<int32_t>(count));
        KahanAdd(tileSum, sum, correction);
    }
    return sum / static_cast<float>(tiling_->groupElements);
}

template <typename T>
__aicore__ inline float GroupNorm<T>::ComputeVariance(int64_t groupOffset, float mean)
{
    float sum = 0.0f;
    float correction = 0.0f;
    for (int64_t offset = 0; offset < tiling_->groupElements; offset += tiling_->ubFactor) {
        const int64_t count = Min(tiling_->ubFactor, tiling_->groupElements - offset);
        LoadAsFloat(groupOffset + offset, count);
        Adds(x2Local_, x1Local_, -mean, count);
        PipeBarrier<PIPE_V>();
        Mul(x2Local_, x2Local_, x2Local_, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_, x2Local_, x1Local_, static_cast<int32_t>(count));
        const float tileSum = ReadReduceResult(static_cast<int32_t>(count));
        KahanAdd(tileSum, sum, correction);
    }
    return sum / static_cast<float>(tiling_->groupElements);
}

template <typename T>
template <int32_t PrefetchMode, bool FirstInputReady, bool PrefetchFirstOutput>
__aicore__ inline void GroupNorm<T>::ComputeStatistics(
    int64_t groupOffset, float& mean, float& variance)
{
    float sum = 0.0f;
    float correction = 0.0f;
    float mergedVariance = 0.0f;
    int64_t processed = 0;
    float anchor = 0.0f;
    bool anchorReady = false;
    float shiftedSum = 0.0f;
    float shiftedSumCorrection = 0.0f;
    float shiftedSquareSum = 0.0f;
    float shiftedSquareCorrection = 0.0f;
    if constexpr ((PrefetchMode == 2 && sizeof(T) == sizeof(float)) ||
                  (PrefetchMode == 3 && sizeof(T) != sizeof(float))) {
        if constexpr (!FirstInputReady) {
            const int64_t firstCount = Min(tiling_->ubFactor, tiling_->groupElements);
            CopyInX(groupOffset, firstCount);
        }
    }
    for (int64_t offset = 0; offset < tiling_->groupElements; offset += tiling_->ubFactor) {
        const int64_t count = Min(tiling_->ubFactor, tiling_->groupElements - offset);
        if constexpr (PrefetchMode == 2 && sizeof(T) == sizeof(float)) {
#if GROUPNORM_TPL_IS_BOUND_MODE
            inputLocal_ =
                inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, T>();
#else
            inputLocal_ = inputQueueX_.DeQue<T>();
#endif
            x1Local_ = inputLocal_;
            const int64_t nextOffset = offset + tiling_->ubFactor;
            if (nextOffset < tiling_->groupElements) {
                const int64_t nextCount = Min(
                    tiling_->ubFactor, tiling_->groupElements - nextOffset);
                CopyInX(groupOffset + nextOffset, nextCount);
            } else if constexpr (PrefetchFirstOutput) {
                CopyInX(groupOffset, FirstOutputCount());
            }
        } else if constexpr (PrefetchMode == 3 && sizeof(T) != sizeof(float)) {
            inputLocal_ = inputQueueX_.DeQue<T>();
            Cast(x1Local_, inputLocal_, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            inputQueueX_.FreeTensor(inputLocal_);
            const int64_t nextOffset = offset + tiling_->ubFactor;
            if (nextOffset < tiling_->groupElements) {
                const int64_t nextCount = Min(
                    tiling_->ubFactor, tiling_->groupElements - nextOffset);
                CopyInX(groupOffset + nextOffset, nextCount);
            } else if constexpr (PrefetchFirstOutput) {
                // The mode-3 input slot is free after the final Cast.  Refill
                // it with the first normalization tile while the final FP32
                // reductions are still running, without allocating more UB.
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
                PrefetchRawOutput(groupOffset);
#else
                CopyInX(groupOffset, FirstOutputCount());
#endif
            }
        } else {
            LoadStatisticsAsFloat(groupOffset + offset, count);
        }
        if constexpr (PrefetchMode == 3 && sizeof(T) != sizeof(float)) {
            // Two-byte generic statistics share the single-publication shifted
            // moments: the loop-invariant anchor removes the scalar-to-vector
            // dependency, and the z / z-square reductions publish once.
            if (!anchorReady) {
                const event_t anchorEventId = static_cast<event_t>(1);
                SetFlag<HardEvent::V_S>(anchorEventId);
                WaitFlag<HardEvent::V_S>(anchorEventId);
                const int32_t sampleStride = count / 8;
                float anchorSum = 0.0f;
                for (int32_t sample = 0; sample < 8; ++sample) {
                    anchorSum += x1Local_.GetValue(sample * sampleStride);
                }
                anchor = anchorSum * 0.125f;
                // Near-zero-centered inputs do not need a translation.  Skip
                // the extra vector pass in that common regime; large DC
                // offsets retain the shifted formula for numerical safety.
                if (anchor >= -4.0f && anchor <= 4.0f) {
                    anchor = 0.0f;
                }
                anchorReady = true;
            }
            if (anchor != 0.0f) {
                Adds(x1Local_, x1Local_, -anchor, count);
                PipeBarrier<PIPE_V>();
            }
            if (count == REDUCE_DOUBLE_ELEMENTS) {
                constexpr int32_t HALF_PARTIAL_ELEMENTS =
                    REDUCE_MAX_ELEMENTS / (BLOCK_BYTES / sizeof(float));
                constexpr int32_t MOMENT_PARTIAL_ELEMENTS =
                    2 * HALF_PARTIAL_ELEMENTS;
                BlockReduceSum(x2Local_, x1Local_, 128, 64, 1, 1, 8);
                BlockReduceSum(x2Local_[HALF_PARTIAL_ELEMENTS],
                    x1Local_[REDUCE_MAX_ELEMENTS], 128, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Mul(x1Local_, x1Local_, x1Local_, count);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(x2Local_[MOMENT_PARTIAL_ELEMENTS],
                    x1Local_, 128, 64, 1, 1, 8);
                BlockReduceSum(
                    x2Local_[MOMENT_PARTIAL_ELEMENTS + HALF_PARTIAL_ELEMENTS],
                    x1Local_[REDUCE_MAX_ELEMENTS], 128, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(x2Local_, x2Local_, 32, 64, 1, 1, 8);
                BlockReduceSum(x2Local_[MOMENT_PARTIAL_ELEMENTS],
                    x2Local_[MOMENT_PARTIAL_ELEMENTS], 32, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(reduceLocal_, x2Local_, 64, 4, 1, 1, 8);
                WholeReduceSum(reduceLocal_[4],
                    x2Local_[MOMENT_PARTIAL_ELEMENTS], 64, 4, 1, 1, 8);
            } else {
                ReduceSum(reduceLocal_, x1Local_, x2Local_,
                    static_cast<int32_t>(count));
                Mul(x1Local_, x1Local_, x1Local_, count);
                PipeBarrier<PIPE_V>();
                ReduceSum(reduceLocal_[4], x1Local_, x2Local_,
                    static_cast<int32_t>(count));
            }
            const event_t eventId = static_cast<event_t>(0);
            SetFlag<HardEvent::V_S>(eventId);
            WaitFlag<HardEvent::V_S>(eventId);
            float tileSum = reduceLocal_.GetValue(0);
            float tileSquareSum = reduceLocal_.GetValue(4);
            if (count > REDUCE_HALF_ELEMENTS) {
                tileSum += reduceLocal_.GetValue(1);
                tileSquareSum += reduceLocal_.GetValue(5);
            }
            if (count > REDUCE_MAX_ELEMENTS) {
                tileSum += reduceLocal_.GetValue(2) + reduceLocal_.GetValue(3);
                tileSquareSum += reduceLocal_.GetValue(6) + reduceLocal_.GetValue(7);
            }
            ReleaseStatisticsInput();
            KahanAdd(tileSum, shiftedSum, shiftedSumCorrection);
            KahanAdd(tileSquareSum, shiftedSquareSum, shiftedSquareCorrection);
            continue;
        }

        ReduceSum(reduceLocal_, x1Local_, x2Local_, static_cast<int32_t>(count));
        const float tileSum = ReadReduceResult(static_cast<int32_t>(count));
        const float tileMean = tileSum / static_cast<float>(count);
        Adds(x1Local_, x1Local_, -tileMean, count);
        PipeBarrier<PIPE_V>();
        Mul(x1Local_, x1Local_, x1Local_, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_, x1Local_, x2Local_, static_cast<int32_t>(count));
        const float tileVariance = ReadReduceResult(static_cast<int32_t>(count)) /
            static_cast<float>(count);
        ReleaseStatisticsInput();

        if (processed == 0) {
            mergedVariance = tileVariance;
        } else {
            const float newCount = static_cast<float>(processed + count);
            const float weightA = static_cast<float>(processed) / newCount;
            const float weightB = static_cast<float>(count) / newCount;
            const float meanA = sum / static_cast<float>(processed);
            const float delta = meanA - tileMean;
            mergedVariance = mergedVariance * weightA + tileVariance * weightB +
                weightA * weightB * delta * delta;
        }
        KahanAdd(tileSum, sum, correction);
        processed += count;
    }
    mean = sum / static_cast<float>(tiling_->groupElements);
    variance = mergedVariance;
    if constexpr (PrefetchMode == 3 && sizeof(T) != sizeof(float)) {
        const float total = static_cast<float>(tiling_->groupElements);
        const float shiftedMean = shiftedSum / total;
        mean = anchor + shiftedMean;
        variance = shiftedSquareSum / total - shiftedMean * shiftedMean;
        if (variance < 0.0f) {
            variance = 0.0f;
        }
    }
}

template <typename T>
#if GROUPNORM_TPL_IS_STATIC_STORAGE_MODE
__aicore__ __attribute__((always_inline)) inline void GroupNorm<T>::RecomputeShiftedStatistics(
#else
__aicore__ __attribute__((noinline)) void GroupNorm<T>::RecomputeShiftedStatistics(
#endif
    int64_t groupOffset, float& mean, float& variance)
{
    // The speculative output fragment may be shorter than a statistics tile.
    // Release it and reload the full first tile before the stable replay.
    inputLocal_ = inputQueueX_.DeQue<T>();
    inputQueueX_.FreeTensor(inputLocal_);
    mean = 0.0f;
    variance = 0.0f;
    ComputeStatistics<3, false, true>(groupOffset, mean, variance);
}

#if GROUPNORM_TPL_IS_BOUND_MODE
template <typename T>
__aicore__ inline void GroupNorm<T>::ComputeLowATwoByteMoments(
    float& mean, float& variance)
{
    float anchor = 0.0f;
    bool anchorReady = false;
    float shiftedSum = 0.0f;
    float shiftedSumCorrection = 0.0f;
    float shiftedSquareSum = 0.0f;
    float shiftedSquareCorrection = 0.0f;
    for (int64_t offset = 0; offset < tiling_->groupElements; offset += tiling_->ubFactor) {
        const int64_t count = Min(tiling_->ubFactor, tiling_->groupElements - offset);
        inputLocal_ = inputQueueX_.DeQue<T>();
        Cast(x1Local_, inputLocal_, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        inputQueueX_.FreeTensor(inputLocal_);

        const int64_t nextOffset = offset + tiling_->ubFactor;
        if (nextOffset < tiling_->groupElements) {
            const int64_t nextCount = Min(
                tiling_->ubFactor, tiling_->groupElements - nextOffset);
            CopyInX(nextOffset, nextCount);
        } else {
            CopyInX(0, FirstOutputCount());
        }

        if (!anchorReady) {
            // Reuse the Cast-completion event and sample the first tile at
            // uniform offsets.  This is more robust to one arbitrary outlier
            // than x[0], without adding a Vector reduction or GM traffic.
            const event_t anchorEventId = static_cast<event_t>(0);
            SetFlag<HardEvent::V_S>(anchorEventId);
            WaitFlag<HardEvent::V_S>(anchorEventId);
            const int64_t sampleStride = count / 8;
            float anchorSum = 0.0f;
            for (int32_t sample = 0; sample < 8; ++sample) {
                anchorSum += x1Local_.GetValue(sample * sampleStride);
            }
            anchor = anchorSum * 0.125f;
            anchorReady = true;
        }

        // Reduce z=x-anchor instead of raw x.  The shift preserves variance
        // accuracy for large-offset inputs while two reduction results still
        // share one Vector-to-Scalar publication per tile.
        Adds(x1Local_, x1Local_, -anchor, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_, x1Local_, x2Local_, static_cast<int32_t>(count));
        Mul(x1Local_, x1Local_, x1Local_, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_[4], x1Local_, x2Local_, static_cast<int32_t>(count));

        const event_t eventId = static_cast<event_t>(0);
        SetFlag<HardEvent::V_S>(eventId);
        WaitFlag<HardEvent::V_S>(eventId);
        float tileSum = reduceLocal_.GetValue(0);
        float tileSquareSum = reduceLocal_.GetValue(4);
        if (count > REDUCE_HALF_ELEMENTS) {
            tileSum += reduceLocal_.GetValue(1);
            tileSquareSum += reduceLocal_.GetValue(5);
        }
        if (count > REDUCE_MAX_ELEMENTS) {
            tileSum += reduceLocal_.GetValue(2) + reduceLocal_.GetValue(3);
            tileSquareSum += reduceLocal_.GetValue(6) + reduceLocal_.GetValue(7);
        }
        KahanAdd(tileSum, shiftedSum, shiftedSumCorrection);
        KahanAdd(tileSquareSum, shiftedSquareSum, shiftedSquareCorrection);
    }
    const float invCount = 1.0f / static_cast<float>(tiling_->groupElements);
    const float shiftedMean = shiftedSum * invCount;
    mean = anchor + shiftedMean;
    variance = shiftedSquareSum * invCount - shiftedMean * shiftedMean;
    if (variance < 0.0f) {
        variance = 0.0f;
    }
}
#endif

template <typename T>
__aicore__ inline void GroupNorm<T>::AffineUnalignedResidentSlice(
    const LocalTensor<float>& tensor, int64_t offset, int32_t count,
    float scale, float bias)
{
    constexpr int32_t FP32_ELEMENTS_PER_BLOCK = BLOCK_BYTES / sizeof(float);
    constexpr int32_t FP32_ELEMENTS_PER_REPEAT = 256 / sizeof(float);
    const int32_t leading = static_cast<int32_t>(offset % FP32_ELEMENTS_PER_BLOCK);
    if (leading == 0) {
        Muls(tensor[offset], tensor[offset], scale, count);
        Adds(tensor[offset], tensor[offset], bias, count);
        return;
    }

    // Vector sources must start on a 32-byte boundary.  Cover the unaligned
    // channel head from the preceding aligned address with a bit mask, then
    // continue from the next 256-byte repeat boundary with the count API.
    const int64_t alignedOffset = offset - leading;
    const int32_t headCount = Min(count, FP32_ELEMENTS_PER_REPEAT - leading);
    const uint64_t headBits = (static_cast<uint64_t>(1) << headCount) - 1;
    uint64_t headMask[2] = {headBits << leading, 0};
    const UnaryRepeatParams repeatParams(1, 1, 8, 8);
    Muls(tensor[alignedOffset], tensor[alignedOffset], scale, headMask, 1, repeatParams);
    Adds(tensor[alignedOffset], tensor[alignedOffset], bias, headMask, 1, repeatParams);

    const int32_t tailCount = count - headCount;
    if (tailCount > 0) {
        const int64_t tailOffset = offset + headCount;
        Muls(tensor[tailOffset], tensor[tailOffset], scale, tailCount);
        Adds(tensor[tailOffset], tensor[tailOffset], bias, tailCount);
    }
}

template <typename T>
__aicore__ inline void GroupNorm<T>::ProcessFullGroup(
    int64_t localGroup, int64_t globalGroup,
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal)
{
    const int64_t count = tiling_->groupElements;
    const int64_t groupOffset = localGroup * count;
    LoadAsFloat(groupOffset, count);

    // Keep the original FP32 input in x1.  x2 is first the reduction
    // workspace, then the centered square buffer and its in-place workspace.
    ReduceSum(reduceLocal_, x1Local_, x2Local_, static_cast<int32_t>(count));
    const float mean = ReadReduceResult(static_cast<int32_t>(count)) / static_cast<float>(count);
    Adds(x2Local_, x1Local_, -mean, count);
    PipeBarrier<PIPE_V>();
    Mul(x2Local_, x2Local_, x2Local_, count);
    PipeBarrier<PIPE_V>();
    ReduceSum(reduceLocal_, x2Local_, x2Local_, static_cast<int32_t>(count));
    const float variance = ReadReduceResult(static_cast<int32_t>(count)) / static_cast<float>(count);
    const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);

    // A local tensor slice used by vector instructions must start at a 32-byte
    // boundary.  When one channel is FP32-aligned, normalize the resident group
    // in place.  Otherwise retain the one-load statistics path and reuse the
    // aligned per-channel output path.
    if (tiling_->spatial % (BLOCK_BYTES / sizeof(float)) == 0) {
        const int64_t channelStart =
            (globalGroup % tiling_->numGroups) * tiling_->channelsPerGroup;
        for (int64_t channel = 0; channel < tiling_->channelsPerGroup; ++channel) {
            const float gamma = gammaLocal.GetValue(channelStart + channel);
            const float beta = betaLocal.GetValue(channelStart + channel);
            const float scale = rstd * gamma;
            const float bias = beta - mean * scale;
            const int64_t channelOffset = channel * tiling_->spatial;
            Muls(x1Local_[channelOffset], x1Local_[channelOffset], scale, tiling_->spatial);
            Adds(x1Local_[channelOffset], x1Local_[channelOffset], bias, tiling_->spatial);
        }
        PipeBarrier<PIPE_V>();
        StoreFromFloat(groupOffset, count);
    } else if constexpr (sizeof(T) == sizeof(uint16_t)) {
        // Resident two-byte groups already keep the original FP32 input in
        // x1Local_.  Preserve that load for non-aligned channels as well:
        // masked aligned heads avoid illegal UB addresses, and one contiguous
        // output Cast/copy replaces the padded GM reload plus per-row Casts.
        const int64_t channelStart =
            (globalGroup % tiling_->numGroups) * tiling_->channelsPerGroup;
        for (int64_t channel = 0; channel < tiling_->channelsPerGroup; ++channel) {
            const float gamma = gammaLocal.GetValue(channelStart + channel);
            const float beta = betaLocal.GetValue(channelStart + channel);
            const float scale = rstd * gamma;
            const float bias = beta - mean * scale;
            AffineUnalignedResidentSlice(
                x1Local_, channel * tiling_->spatial,
                static_cast<int32_t>(tiling_->spatial), scale, bias);
        }
        PipeBarrier<PIPE_V>();
        StoreFromFloat(groupOffset, count);
    } else {
        NormalizeGroup<false>(localGroup, globalGroup, mean, rstd, gammaLocal, betaLocal);
    }
}

template <typename T>
__aicore__ inline void GroupNorm<T>::ProcessResidentPair(
    int64_t globalGroup,
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal)
{
    const int64_t count = tiling_->groupElements;
    const int64_t pairCount = count * 2;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
    // This leaf owns one resident FP32 pair. Retain its input slot through
    // normalization and the final DMA instead of copying through work/output UB.
    CopyInX(0, pairCount);
    x1Local_ = inputQueueX_.DeQue<float>();
#else
    LoadAsFloat(0, pairCount);
#endif

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
    const float mean0 = ReduceResidentSum(x1Local_, count) / static_cast<float>(count);
    const float mean1 = ReduceResidentSum(x1Local_[count], count) / static_cast<float>(count);
#else
    ReduceSum(reduceLocal_, x1Local_, x2Local_, static_cast<int32_t>(count));
    const float mean0 =
        ReadReduceResult(static_cast<int32_t>(count)) / static_cast<float>(count);
    ReduceSum(reduceLocal_, x1Local_[count], x2Local_, static_cast<int32_t>(count));
    const float mean1 =
        ReadReduceResult(static_cast<int32_t>(count)) / static_cast<float>(count);
#endif

    Adds(x2Local_, x1Local_, -mean0, count);
    Adds(x2Local_[count], x1Local_[count], -mean1, count);
    PipeBarrier<PIPE_V>();
    Mul(x2Local_, x2Local_, x2Local_, pairCount);
    PipeBarrier<PIPE_V>();

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
    const float variance0 = ReduceResidentSum(x2Local_, count) / static_cast<float>(count);
    const float variance1 = ReduceResidentSum(x2Local_[count], count) / static_cast<float>(count);
#else
    ReduceSum(reduceLocal_, x2Local_, x2Local_, static_cast<int32_t>(count));
    const float variance0 =
        ReadReduceResult(static_cast<int32_t>(count)) / static_cast<float>(count);
    ReduceSum(reduceLocal_, x2Local_[count], x2Local_, static_cast<int32_t>(count));
    const float variance1 =
        ReadReduceResult(static_cast<int32_t>(count)) / static_cast<float>(count);
#endif
    const float rstd0 = 1.0f / sqrt(variance0 + tiling_->epsilon);
    const float rstd1 = 1.0f / sqrt(variance1 + tiling_->epsilon);

    const int64_t channel0 = globalGroup % tiling_->numGroups;
    const int64_t channel1 = (globalGroup + 1) % tiling_->numGroups;
    const float gamma0 = gammaLocal.GetValue(channel0);
    const float gamma1 = gammaLocal.GetValue(channel1);
    const float scale0 = rstd0 * gamma0;
    const float scale1 = rstd1 * gamma1;
    Muls(x1Local_, x1Local_, scale0, count);
    Adds(x1Local_, x1Local_, betaLocal.GetValue(channel0) - mean0 * scale0, count);
    Muls(x1Local_[count], x1Local_[count], scale1, count);
    Adds(x1Local_[count], x1Local_[count],
        betaLocal.GetValue(channel1) - mean1 * scale1, count);
    PipeBarrier<PIPE_V>();
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(yGm_, x1Local_,
        {1, static_cast<uint16_t>(pairCount * sizeof(float)), 0, 0});
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
#else
    StoreFromFloat(0, pairCount);
#endif
}

template <typename T>
template <bool FirstInputReady>
__aicore__ inline void GroupNorm<T>::NormalizeGroup(
    int64_t localGroup, int64_t globalGroup, float mean, float rstd,
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal)
{
#if GROUPNORM_TPL_IS_STATIC_STREAM_MODE
    const int64_t channelStart = 0;
#else
    const int64_t channelStart =
        (globalGroup % tiling_->numGroups) * tiling_->channelsPerGroup;
#endif
    const int64_t groupOffset = localGroup * tiling_->groupElements;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
    // Bound cancellation in the affine transform just as in raw moments.
    // For large normalized offsets, subtract the mean before scaling.
    const float normalizedMean = mean * rstd;
    const bool centerAffine = normalizedMean < -4.0f || normalizedMean > 4.0f;
    const float affineMean = centerAffine ? 0.0f : mean;
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
    const bool centerAffine = meanAnchor_ != 0.0f;
    const float affineMean = centerAffine ? 0.0f : mean;
#else
    constexpr bool centerAffine = false;
    const float affineMean = mean;
#endif
    if constexpr (sizeof(T) == sizeof(float)) {
        // For unaligned FP32 rows, walk one contiguous flat tile instead of
        // issuing one padded GM transaction per channel.  Masked aligned heads
        // keep every Vector operand legal while adjacent channel fragments
        // share the same input/output queue transaction.
        if (tiling_->spatial % (BLOCK_BYTES / sizeof(float)) != 0 &&
            tiling_->groupElements > tiling_->outputFactor) {
            for (int64_t flat = 0; flat < tiling_->groupElements;
                 flat += tiling_->outputFactor) {
                const int64_t count = Min(
                    tiling_->outputFactor, tiling_->groupElements - flat);
                if constexpr (FirstInputReady) {
                    if (flat == 0) {
                        LoadPrefetchedAsFloat(count);
                    } else {
                        LoadAsFloat(groupOffset + flat, count);
                    }
                } else {
                    LoadAsFloat(groupOffset + flat, count);
                }
                if (centerAffine) {
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
                    Adds(x1Local_, x1Local_, -meanAnchor_, count);
                    PipeBarrier<PIPE_V>();
#endif
                    Adds(x1Local_, x1Local_, -mean, count);
                    PipeBarrier<PIPE_V>();
                }
                int64_t channel = flat / tiling_->spatial;
                const int64_t tileEnd = flat + count;
                while (channel * tiling_->spatial < tileEnd) {
                    const int64_t sliceBegin = channel * tiling_->spatial;
                    const int64_t sliceEnd =
                        Min(tileEnd, sliceBegin + tiling_->spatial);
                    const int64_t begin = sliceBegin < flat ? flat : sliceBegin;
                    const int32_t length = static_cast<int32_t>(sliceEnd - begin);
                    if (length > 0) {
                        const float gamma = gammaLocal.GetValue(channelStart + channel);
                        const float beta = betaLocal.GetValue(channelStart + channel);
                        const float scale = rstd * gamma;
                        const float bias = beta - affineMean * scale;
                        AffineUnalignedResidentSlice(
                            x1Local_, begin - flat, length, scale, bias);
                    }
                    ++channel;
                }
                PipeBarrier<PIPE_V>();
                StoreFromFloat(groupOffset + flat, count);
            }
            return;
        }
    }
    if constexpr (sizeof(T) == sizeof(uint16_t)) {
        // A non-aligned channel normally pays one GM->UB and one UB->GM queue
        // transaction per channel.  Batch consecutive channels with
        // DataCopyPad's row layout: every UB row is 32-byte aligned while the
        // DMA excludes padding from the logical output; affine parameters
        // remain channel-specific.
        if (tiling_->spatial % ELEMENTS_PER_BLOCK != 0 &&
            tiling_->spatial < tiling_->outputFactor) {
            const int64_t packedRowStride =
                CeilDiv(tiling_->spatial, ELEMENTS_PER_BLOCK) * ELEMENTS_PER_BLOCK;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
            const int64_t coefficientElements = CeilDiv(tiling_->channelsPerGroup, 8) * 64;
            // Separate scale and bias by eight bank groups in the FMA inputs.
            const int64_t biasOffset = (coefficientElements / 128) * 128 + 64;
            const bool coefficientsFit = biasOffset + coefficientElements <= REDUCE_MAX_ELEMENTS;
            // Eight channel blocks must reach eight different UB bank groups.
            // A two-block step modulo four visits eight of the sixteen groups.
            const int64_t gapBlocks = tiling_->channelsPerGroup >= 8 && coefficientsFit &&
                packedRowStride / 8 <= 252 && (packedRowStride / 8) % 4 == 0 ? 1 : 0;
#else
            constexpr int64_t gapBlocks = 0;
#endif
            const int64_t rowStride = packedRowStride + gapBlocks * ELEMENTS_PER_BLOCK;
            const int64_t channelsPerTile = tiling_->outputFactor / rowStride;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
            const bool firstRowPrefetched = FirstInputReady && !UseUniformPaddedOutput();
#else
            constexpr bool firstRowPrefetched = FirstInputReady;
#endif
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
            // Each vector block handles one channel and successive repeats
            // walk its spatial elements. Both strides and repeat count fit
            // the hardware's 8-bit fields; the two broadcast arrays reuse x2.
            const bool vectorAffine = tiling_->channelsPerGroup >= 8 && coefficientsFit &&
                rowStride / (BLOCK_BYTES / sizeof(float)) <= 255;
            float firstScale = 0.0f;
            float firstBias = 0.0f;
            if (vectorAffine) {
                if (firstRowPrefetched) {
                    firstScale = rstd * gammaLocal.GetValue(channelStart);
                    firstBias = betaLocal.GetValue(channelStart) - affineMean * firstScale;
                }
                SetFlag<HardEvent::MTE2_V>(2);
                WaitFlag<HardEvent::MTE2_V>(2);
                Muls(gammaLocal, gammaLocal, rstd, tiling_->channelsPerGroup);
                PipeBarrier<PIPE_V>();
                Axpy(betaLocal, gammaLocal, -affineMean, tiling_->channelsPerGroup);
                PipeBarrier<PIPE_V>();
                const uint8_t repeats = static_cast<uint8_t>(CeilDiv(tiling_->channelsPerGroup, 8));
                Brcb(x2Local_, gammaLocal, repeats, {1, 8});
                Brcb(x2Local_[biasOffset], betaLocal, repeats, {1, 8});
                PipeBarrier<PIPE_V>();
            }
#endif
            int64_t channelBase = 0;
            if (firstRowPrefetched) {
                // Some layouts already prefetched channel zero.
                LoadPrefetchedAsFloat(tiling_->spatial);
                if (centerAffine) {
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
                    Adds(x1Local_, x1Local_, -meanAnchor_, tiling_->spatial);
                    PipeBarrier<PIPE_V>();
#endif
                    Adds(x1Local_, x1Local_, -mean, tiling_->spatial);
                    PipeBarrier<PIPE_V>();
                }
                float scale;
                float bias;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
                if (vectorAffine) {
                    scale = firstScale;
                    bias = firstBias;
                } else
#endif
                {
                    const float gamma = gammaLocal.GetValue(channelStart);
                    const float beta = betaLocal.GetValue(channelStart);
                    scale = rstd * gamma;
                    bias = beta - affineMean * scale;
                }
                Muls(x1Local_, x1Local_, scale, tiling_->spatial);
                Adds(x1Local_, x1Local_, bias, tiling_->spatial);
                PipeBarrier<PIPE_V>();
                if (tiling_->channelsPerGroup == 1) {
                    StoreFromFloat(groupOffset, tiling_->spatial);
                    return;
                }
                if (channelsPerTile == 1) {
                    StoreFromFloat(groupOffset, tiling_->spatial);
                }
                channelBase = 1;
            }
            for (; channelBase < tiling_->channelsPerGroup;) {
                const int64_t localRowBase =
                    firstRowPrefetched && channelsPerTile > 1 && channelBase == 1 ? 1 : 0;
                const int64_t channelCount = Min(
                    channelsPerTile - localRowBase,
                    tiling_->channelsPerGroup - channelBase);
                const int64_t channelOffset = groupOffset + channelBase * tiling_->spatial;
                DataCopyExtParams copyParams;
                copyParams.blockCount = static_cast<uint16_t>(channelCount);
                copyParams.blockLen = static_cast<uint32_t>(tiling_->spatial * sizeof(T));
                copyParams.srcStride = 0;
                copyParams.dstStride = static_cast<uint32_t>(gapBlocks);
                DataCopyPadExtParams<T> padParams;
                padParams.isPad = true;
                padParams.leftPadding = 0;
                padParams.rightPadding = static_cast<uint8_t>(packedRowStride - tiling_->spatial);
                padParams.paddingValue = static_cast<T>(0);

                LocalTensor<T> xBatch;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
                if (FirstInputReady && !firstRowPrefetched && channelBase == 0) {
                    xBatch = inputQueueX_.DeQue<T>();
                } else
#endif
                {
                    xBatch = inputQueueX_.AllocTensor<T>();
                    DataCopyPad(xBatch, xGm_[channelOffset], copyParams, padParams);
                    inputQueueX_.EnQue(xBatch);
                    xBatch = inputQueueX_.DeQue<T>();
                }
                const int64_t paddedCount = channelCount * rowStride;
                if constexpr (FirstInputReady) {
                    Cast(x1Local_[localRowBase * rowStride], xBatch,
                        RoundMode::CAST_NONE, paddedCount);
                } else {
                    for (int64_t channel = 0; channel < channelCount; ++channel) {
                        const int64_t sourceOffset = channel * rowStride;
                        const int64_t localOffset = channel * rowStride;
                        Cast(x1Local_[localOffset], xBatch[sourceOffset],
                            RoundMode::CAST_NONE, tiling_->spatial);
                    }
                }
                PipeBarrier<PIPE_V>();
                inputQueueX_.FreeTensor(xBatch);
                if (centerAffine) {
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
                    Adds(x1Local_[localRowBase * rowStride], x1Local_[localRowBase * rowStride], -meanAnchor_, paddedCount);
                    PipeBarrier<PIPE_V>();
#endif
                    Adds(x1Local_[localRowBase * rowStride], x1Local_[localRowBase * rowStride], -mean, paddedCount);
                    PipeBarrier<PIPE_V>();
                }

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
                if (vectorAffine) {
                    const uint8_t rowBlocks = static_cast<uint8_t>(rowStride / 8);
                    const BinaryRepeatParams repeatParams(rowBlocks, 1, 1, 1, 0, 0);
                    for (int64_t row = 0; row < channelCount; row += 8) {
                        const uint64_t mask = static_cast<uint64_t>(Min(8, channelCount - row) * 8);
                        const int64_t localOffset = (localRowBase + row) * rowStride;
                        const int64_t parameterOffset = (channelBase + row) * 8;
                        FusedMulAdd(x1Local_[localOffset], x2Local_[parameterOffset],
                            x2Local_[biasOffset + parameterOffset], mask, rowBlocks, repeatParams);
                    }
                } else
#endif
                {
                    for (int64_t channel = 0; channel < channelCount; ++channel) {
                        const float gamma =
                            gammaLocal.GetValue(channelStart + channelBase + channel);
                        const float beta =
                            betaLocal.GetValue(channelStart + channelBase + channel);
                        const float scale = rstd * gamma;
                        const float bias = beta - affineMean * scale;
                        const int64_t localOffset = (localRowBase + channel) * rowStride;
                        Muls(x1Local_[localOffset], x1Local_[localOffset],
                            scale, tiling_->spatial);
                        Adds(x1Local_[localOffset], x1Local_[localOffset],
                            bias, tiling_->spatial);
                    }
                }
                PipeBarrier<PIPE_V>();

                LocalTensor<T> yBatch = outputQueueY_.AllocTensor<T>();
                const int64_t outputCount = (localRowBase + channelCount) * rowStride;
                if constexpr (FirstInputReady) {
                    Cast(yBatch, x1Local_, OutputRoundMode(), outputCount);
                } else {
                    for (int64_t channel = 0; channel < channelCount; ++channel) {
                        const int64_t localOffset = channel * rowStride;
                        Cast(yBatch[localOffset], x1Local_[localOffset],
                            OutputRoundMode(), tiling_->spatial);
                    }
                }
                PipeBarrier<PIPE_V>();
                outputQueueY_.EnQue(yBatch);
                yBatch = outputQueueY_.DeQue<T>();
                DataCopyExtParams outputParams = copyParams;
                outputParams.srcStride = static_cast<uint32_t>(gapBlocks);
                outputParams.dstStride = 0;
                outputParams.blockCount =
                    static_cast<uint16_t>(localRowBase + channelCount);
                const int64_t outputOffset =
                    localRowBase == 0 ? channelOffset : groupOffset;
                DataCopyPad(yGm_[outputOffset], yBatch, outputParams);
                outputQueueY_.FreeTensor(yBatch);
                channelBase += channelCount;
            }
            return;
        }
    }
    if (tiling_->spatial % (BLOCK_BYTES / sizeof(float)) == 0 &&
        tiling_->spatial < tiling_->outputFactor) {
        const int64_t channelsPerTile = tiling_->outputFactor / tiling_->spatial;
        for (int64_t channelBase = 0; channelBase < tiling_->channelsPerGroup;
             channelBase += channelsPerTile) {
            const int64_t channelCount = Min(
                channelsPerTile, tiling_->channelsPerGroup - channelBase);
            const int64_t count = channelCount * tiling_->spatial;
            const int64_t channelOffset = groupOffset + channelBase * tiling_->spatial;
            if constexpr (FirstInputReady) {
                if (channelBase == 0) {
                    LoadPrefetchedAsFloat(count);
                } else {
                    LoadAsFloat(channelOffset, count);
                }
            } else {
                LoadAsFloat(channelOffset, count);
            }
            if (centerAffine) {
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
                Adds(x1Local_, x1Local_, -meanAnchor_, count);
                PipeBarrier<PIPE_V>();
#endif
                Adds(x1Local_, x1Local_, -mean, count);
                PipeBarrier<PIPE_V>();
            }
            for (int64_t channel = 0; channel < channelCount; ++channel) {
                const float gamma = gammaLocal.GetValue(channelStart + channelBase + channel);
                const float beta = betaLocal.GetValue(channelStart + channelBase + channel);
                const float scale = rstd * gamma;
                const float bias = beta - affineMean * scale;
                const int64_t localOffset = channel * tiling_->spatial;
                Muls(x1Local_[localOffset], x1Local_[localOffset], scale, tiling_->spatial);
                Adds(x1Local_[localOffset], x1Local_[localOffset], bias, tiling_->spatial);
            }
            PipeBarrier<PIPE_V>();
            StoreFromFloat(channelOffset, count);
        }
        return;
    }
    for (int64_t channel = outputChannelBegin_; channel < outputChannelEnd_; ++channel) {
        const float gamma = gammaLocal.GetValue(channelStart + channel);
        const float beta = betaLocal.GetValue(channelStart + channel);
        const float scale = rstd * gamma;
        const float bias = beta - affineMean * scale;
        const int64_t channelOffset = groupOffset + channel * tiling_->spatial;
        for (int64_t offset = 0; offset < tiling_->spatial; offset += tiling_->outputFactor) {
            const int64_t count = Min(tiling_->outputFactor, tiling_->spatial - offset);
            if constexpr (FirstInputReady) {
                if (channel == 0 && offset == 0) {
                    LoadPrefetchedAsFloat(count);
                } else {
                    LoadAsFloat(channelOffset + offset, count);
                }
            } else {
                LoadAsFloat(channelOffset + offset, count);
            }
            if (centerAffine) {
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
                Adds(x1Local_, x1Local_, -meanAnchor_, count);
                PipeBarrier<PIPE_V>();
#endif
                Adds(x1Local_, x1Local_, -mean, count);
                PipeBarrier<PIPE_V>();
            }
            Muls(x1Local_, x1Local_, scale, count);
            Adds(x1Local_, x1Local_, bias, count);
            PipeBarrier<PIPE_V>();
            StoreFromFloat(channelOffset + offset, count);
        }
    }
}

template <typename T>
__aicore__ inline void GroupNorm<T>::Process()
{
    if (blockIdx_ >= tiling_->totalGroups * tiling_->outputSplitWorkers) {
        return;
    }
    CopyInAffine();
    LocalTensor<float> gammaLocal = inputQueueGamma_.DeQue<float>();
    LocalTensor<float> betaLocal = inputQueueBeta_.DeQue<float>();

    const int64_t groupCount = tiling_->outputSplitWorkers == 2 ? 1 :
        ((blockIdx_ == GetBlockNum() - 1) ?
            tiling_->lastCoreGroups : tiling_->blockFactor);
    if (tiling_->groupElements <= REDUCE_MAX_ELEMENTS) {
        if constexpr (sizeof(T) == sizeof(float)) {
            // Fuse only the two already-owned adjacent single-channel groups.
            // Per-group reductions and formulas remain independent; the pair
            // shares the existing UB allocation and one GM queue transaction.
            if (groupCount == 2 && tiling_->channelsPerGroup == 1 &&
                tiling_->spatial % ELEMENTS_PER_BLOCK == 0 &&
                tiling_->groupElements * 2 <= tiling_->outputFactor) {
                ProcessResidentPair(groupStart_, gammaLocal, betaLocal);
                inputQueueGamma_.FreeTensor(gammaLocal);
                inputQueueBeta_.FreeTensor(betaLocal);
                return;
            }
        }
        for (int64_t localGroup = 0; localGroup < groupCount; ++localGroup) {
            ProcessFullGroup(localGroup, groupStart_ + localGroup, gammaLocal, betaLocal);
        }
    } else {
        for (int64_t localGroup = 0; localGroup < groupCount; ++localGroup) {
            const int64_t groupOffset = localGroup * tiling_->groupElements;
            float mean = 0.0f;
            float variance = 0.0f;
            if (tiling_->statisticsPrefetchMode == 2) {
                ComputeStatistics<2, false, false>(groupOffset, mean, variance);
            } else if (tiling_->statisticsPrefetchMode == 3) {
                ComputeStatistics<3, false, false>(groupOffset, mean, variance);
            } else {
                ComputeStatistics<1, false, false>(groupOffset, mean, variance);
            }
            const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
            NormalizeGroup<false>(
                localGroup, groupStart_ + localGroup, mean, rstd, gammaLocal, betaLocal);
        }
    }

    inputQueueGamma_.FreeTensor(gammaLocal);
    inputQueueBeta_.FreeTensor(betaLocal);
}

#if GROUPNORM_TPL_IS_TWOBYTE_STREAM_MODE
template <typename T>
__aicore__ inline void GroupNorm<T>::ProcessTwoByteRawMoments()
{
    if (blockIdx_ >= CeilDiv(tiling_->totalGroups, tiling_->blockFactor)) {
        return;
    }
    CopyInAffine();
    LocalTensor<float> gammaLocal = inputQueueGamma_.DeQue<float>();
    LocalTensor<float> betaLocal = inputQueueBeta_.DeQue<float>();
#if GROUPNORM_TPL_IS_STATIC_STREAM_MODE
    const int64_t groupCount = 1;
#else
    const int64_t groupCount =
        Min(tiling_->blockFactor, tiling_->totalGroups - groupStart_);
#endif

    for (int64_t localGroup = 0; localGroup < groupCount; ++localGroup) {
        const int64_t groupOffset = localGroup * tiling_->groupElements;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
        constexpr bool useMixedFp16 = std::is_same<T, half>::value;
#else
        constexpr bool useMixedFp16 = false;
#endif
        const int64_t statisticsTile = useMixedFp16 ? REDUCE_MAX_ELEMENTS : tiling_->ubFactor;
        const int64_t firstCount = Min(statisticsTile, tiling_->groupElements);
        CopyInX(groupOffset, firstCount);
        float sum = 0.0f;
        float sumCorrection = 0.0f;
        float squareSum = 0.0f;
        float squareCorrection = 0.0f;

        if constexpr (useMixedFp16) {
            // Mixed FP16-input/FP32-destination vmla accumulates moments
            // directly. The otherwise free lower x1 half supplies a second
            // input slot; its upper half stores sums.
            LocalTensor<T> secondInput = x1Local_.template ReinterpretCast<T>();
            LocalTensor<float> sumLanes = x1Local_[REDUCE_MAX_ELEMENTS];
            bool secondaryReleased = false;
            int64_t tile = 0;
            for (int64_t offset = 0; offset < tiling_->groupElements;
                 offset += statisticsTile, ++tile) {
                const int64_t count = Min(statisticsTile, tiling_->groupElements - offset);
                LocalTensor<T> input;
                if (tile % 2 == 0) {
                    input = inputQueueX_.DeQue<T>();
                } else {
                    WaitFlag<HardEvent::MTE2_V>(4);
                    input = secondInput;
                }
                const int64_t nextOffset = offset + statisticsTile;
                if (nextOffset < tiling_->groupElements) {
                    const int64_t nextCount = Min(statisticsTile, tiling_->groupElements - nextOffset);
                    if (tile % 2 != 0) {
                        CopyInX(groupOffset + nextOffset, nextCount);
                    } else {
                        if (secondaryReleased) {
                            WaitFlag<HardEvent::V_MTE2>(4);
                            secondaryReleased = false;
                        }
                        DataCopyPad(secondInput, xGm_[groupOffset + nextOffset],
                            {1, static_cast<uint16_t>(nextCount * sizeof(T)), 0, 0},
                            {false, 0, 0, 0});
                        SetFlag<HardEvent::MTE2_V>(4);
                    }
                }
                if (tile == 0) {
                    // Raw static workers have at least two full 8K tiles.
                    // Seed both accumulators without clearing then adding zero.
                    Cast(sumLanes, input, RoundMode::CAST_NONE, count);
                    PipeBarrier<PIPE_V>();
                    Mul(x2Local_, sumLanes, sumLanes, count);
                } else {
                    Axpy(sumLanes, input, static_cast<T>(1.0f), static_cast<int32_t>(count));
                    MulAddDst(x2Local_, input, input, static_cast<int32_t>(count));
                }
                PipeBarrier<PIPE_V>();
                if (tile % 2 == 0) {
                    inputQueueX_.FreeTensor(input);
                } else {
                    SetFlag<HardEvent::V_MTE2>(4);
                    secondaryReleased = true;
                }
            }
            if (secondaryReleased) {
                WaitFlag<HardEvent::V_MTE2>(4);
            }
            this->PrefetchRawOutput(groupOffset);
            ReduceSum(reduceLocal_, sumLanes, x1Local_, REDUCE_MAX_ELEMENTS);
            ReduceSum(reduceLocal_[4], x2Local_, x1Local_, REDUCE_MAX_ELEMENTS);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            sum = reduceLocal_.GetValue(0) + reduceLocal_.GetValue(1);
            squareSum = reduceLocal_.GetValue(4) + reduceLocal_.GetValue(5);
        } else {
            for (int64_t offset = 0; offset < tiling_->groupElements;
                 offset += tiling_->ubFactor) {
                const int64_t count = Min(
                    tiling_->ubFactor, tiling_->groupElements - offset);
                inputLocal_ = inputQueueX_.DeQue<T>();
                Cast(x1Local_, inputLocal_, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                inputQueueX_.FreeTensor(inputLocal_);
                const int64_t nextOffset = offset + tiling_->ubFactor;
                if (nextOffset < tiling_->groupElements) {
                    const int64_t nextCount = Min(
                        tiling_->ubFactor, tiling_->groupElements - nextOffset);
                    CopyInX(groupOffset + nextOffset, nextCount);
                } else {
                    // Prefetch output while final statistics are reduced.
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
                    PrefetchRawOutput(groupOffset);
#else
                    CopyInX(groupOffset, FirstOutputCount());
#endif
                }

                if (count == REDUCE_DOUBLE_ELEMENTS) {
                    constexpr int32_t HALF_PARTIAL_ELEMENTS =
                        REDUCE_MAX_ELEMENTS / (BLOCK_BYTES / sizeof(float));
                    constexpr int32_t MOMENT_PARTIAL_ELEMENTS =
                        2 * HALF_PARTIAL_ELEMENTS;
                    BlockReduceSum(x2Local_, x1Local_, 128, 64, 1, 1, 8);
                    BlockReduceSum(x2Local_[HALF_PARTIAL_ELEMENTS],
                        x1Local_[REDUCE_MAX_ELEMENTS], 128, 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    Mul(x1Local_, x1Local_, x1Local_, count);
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum(x2Local_[MOMENT_PARTIAL_ELEMENTS],
                        x1Local_, 128, 64, 1, 1, 8);
                    BlockReduceSum(
                        x2Local_[MOMENT_PARTIAL_ELEMENTS + HALF_PARTIAL_ELEMENTS],
                        x1Local_[REDUCE_MAX_ELEMENTS], 128, 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum(x2Local_, x2Local_, 32, 64, 1, 1, 8);
                    BlockReduceSum(x2Local_[MOMENT_PARTIAL_ELEMENTS],
                        x2Local_[MOMENT_PARTIAL_ELEMENTS], 32, 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(reduceLocal_, x2Local_, 64, 4, 1, 1, 8);
                    WholeReduceSum(reduceLocal_[4],
                        x2Local_[MOMENT_PARTIAL_ELEMENTS], 64, 4, 1, 1, 8);
                } else {
                    ReduceSum(reduceLocal_, x1Local_, x2Local_,
                        static_cast<int32_t>(count));
                    Mul(x1Local_, x1Local_, x1Local_, count);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(reduceLocal_[4], x1Local_, x2Local_,
                        static_cast<int32_t>(count));
                }
                const event_t eventId = static_cast<event_t>(0);
                SetFlag<HardEvent::V_S>(eventId);
                WaitFlag<HardEvent::V_S>(eventId);

                float tileSum = reduceLocal_.GetValue(0);
                float tileSquareSum = reduceLocal_.GetValue(4);
                if (count > REDUCE_HALF_ELEMENTS) {
                    tileSum += reduceLocal_.GetValue(1);
                    tileSquareSum += reduceLocal_.GetValue(5);
                }
                if (count > REDUCE_MAX_ELEMENTS) {
                    tileSum += reduceLocal_.GetValue(2) + reduceLocal_.GetValue(3);
                    tileSquareSum += reduceLocal_.GetValue(6) + reduceLocal_.GetValue(7);
                }
                KahanAdd(tileSum, sum, sumCorrection);
                KahanAdd(tileSquareSum, squareSum, squareCorrection);
            }

        }

        const float invCount = 1.0f / static_cast<float>(tiling_->groupElements);
        float mean = sum * invCount;
        const float secondMoment = squareSum * invCount;
        float variance = secondMoment - mean * mean;
        // Recompute centered moments before raw subtraction loses more
        // than four bits of relative precision.
        const float cancellationLimit = secondMoment * 0.0625f;
        if (variance < 0.0f || variance <= cancellationLimit) {
            RecomputeShiftedStatistics(groupOffset, mean, variance);
        }
        const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
        NormalizeGroup<true>(
            localGroup, groupStart_ + localGroup, mean, rstd, gammaLocal, betaLocal);
    }

    inputQueueGamma_.FreeTensor(gammaLocal);
    inputQueueBeta_.FreeTensor(betaLocal);
}

template <typename T>
__aicore__ inline void GroupNorm<T>::ProcessTwoByteShiftedMoments()
{
    if constexpr (sizeof(T) != sizeof(uint16_t)) {
        Process();
        return;
    }
    if (tiling_->statisticsPrefetchMode == 6) {
        ProcessTwoByteRawMoments();
        return;
    }
    if (blockIdx_ >= tiling_->totalGroups) {
        return;
    }

    CopyInAffine();
    LocalTensor<float> gammaLocal = inputQueueGamma_.DeQue<float>();
    LocalTensor<float> betaLocal = inputQueueBeta_.DeQue<float>();

    // Use the already-proven shifted-moment organization from the Low-A leaf,
    // but retain this leaf's original affine-first issue order.  The anchor
    // keeps the first and second moments well conditioned, while both tile
    // reductions share one Vector-to-Scalar publication.
    const int64_t firstCount = Min(tiling_->ubFactor, tiling_->groupElements);
    CopyInX(0, firstCount);
    float anchor = 0.0f;
    bool anchorReady = false;
    float shiftedSum = 0.0f;
    float shiftedSumCorrection = 0.0f;
    float shiftedSquareSum = 0.0f;
    float shiftedSquareCorrection = 0.0f;
    for (int64_t offset = 0; offset < tiling_->groupElements; offset += tiling_->ubFactor) {
        const int64_t count = Min(tiling_->ubFactor, tiling_->groupElements - offset);
        inputLocal_ = inputQueueX_.DeQue<T>();
        Cast(x1Local_, inputLocal_, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        inputQueueX_.FreeTensor(inputLocal_);

        const int64_t nextOffset = offset + tiling_->ubFactor;
        if (nextOffset < tiling_->groupElements) {
            const int64_t nextCount = Min(
                tiling_->ubFactor, tiling_->groupElements - nextOffset);
            CopyInX(nextOffset, nextCount);
        } else {
            // The one-slot input queue is free after the final Cast.  Refill
            // it with the first output tile while the final reductions run.
            CopyInX(0, FirstOutputCount());
        }

        if (!anchorReady) {
            const event_t anchorEventId = static_cast<event_t>(0);
            SetFlag<HardEvent::V_S>(anchorEventId);
            WaitFlag<HardEvent::V_S>(anchorEventId);
            const int64_t sampleStride = count / 8;
            float anchorSum = 0.0f;
            for (int32_t sample = 0; sample < 8; ++sample) {
                anchorSum += x1Local_.GetValue(sample * sampleStride);
            }
            anchor = anchorSum * 0.125f;
            anchorReady = true;
        }

        Adds(x1Local_, x1Local_, -anchor, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_, x1Local_, x2Local_, static_cast<int32_t>(count));
        Mul(x1Local_, x1Local_, x1Local_, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_[4], x1Local_, x2Local_, static_cast<int32_t>(count));

        const event_t eventId = static_cast<event_t>(0);
        SetFlag<HardEvent::V_S>(eventId);
        WaitFlag<HardEvent::V_S>(eventId);
        float tileSum = reduceLocal_.GetValue(0);
        float tileSquareSum = reduceLocal_.GetValue(4);
        if (count > REDUCE_HALF_ELEMENTS) {
            tileSum += reduceLocal_.GetValue(1);
            tileSquareSum += reduceLocal_.GetValue(5);
        }
        if (count > REDUCE_MAX_ELEMENTS) {
            tileSum += reduceLocal_.GetValue(2) + reduceLocal_.GetValue(3);
            tileSquareSum += reduceLocal_.GetValue(6) + reduceLocal_.GetValue(7);
        }
        KahanAdd(tileSum, shiftedSum, shiftedSumCorrection);
        KahanAdd(tileSquareSum, shiftedSquareSum, shiftedSquareCorrection);
    }

    const float invCount = 1.0f / static_cast<float>(tiling_->groupElements);
    const float shiftedMean = shiftedSum * invCount;
    const float mean = anchor + shiftedMean;
    float variance = shiftedSquareSum * invCount - shiftedMean * shiftedMean;
    if (variance < 0.0f) {
        variance = 0.0f;
    }
    const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
    NormalizeGroup<true>(0, groupStart_, mean, rstd, gammaLocal, betaLocal);
    inputQueueGamma_.FreeTensor(gammaLocal);
    inputQueueBeta_.FreeTensor(betaLocal);
}
#endif

#if GROUPNORM_TPL_IS_BOUND_MODE
template <typename T>
__aicore__ inline void GroupNorm<T>::ProcessLowAFirstTile()
{
    const int64_t activeBlockCount = tiling_->outputSplitWorkers == 2 ?
        tiling_->totalGroups * 2 :
        CeilDiv(tiling_->totalGroups, tiling_->blockFactor);
    if (blockIdx_ >= activeBlockCount) {
        return;
    }
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_4
    if constexpr (sizeof(T) == sizeof(float)) {
        ProcessResidentF32();
        return;
    }
#endif
    const int64_t firstCount = Min(tiling_->ubFactor, tiling_->groupElements);
    CopyInX(0, firstCount);
    CopyInAffine();
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_6
    if constexpr (sizeof(T) == sizeof(float)) {
        ProcessRawFp32();
        return;
    }
#endif
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_5
    if constexpr (sizeof(T) == sizeof(float)) {
        ProcessRawFp32();
        return;
    }
#endif
    if constexpr (sizeof(T) == sizeof(float)) {
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_5
        const int64_t groupCount = tiling_->outputSplitWorkers == 2 ? 1 :
            ((blockIdx_ == GetBlockNum() - 1) ?
                tiling_->lastCoreGroups : tiling_->blockFactor);
        const int64_t groupStride = GetBlockNum();
#else
        const int64_t groupCount = tiling_->outputSplitWorkers == 2 ? 1 :
            ((blockIdx_ == GetBlockNum() - 1) ?
                tiling_->lastCoreGroups : tiling_->blockFactor);
        constexpr int64_t groupStride = 1;
#endif
        float mean = 0.0f;
        float variance = 0.0f;
        ComputeStatistics<2, true, false>(0, mean, variance);
        LocalTensor<float> gammaLocal = inputQueueGamma_.DeQue<float>();
        LocalTensor<float> betaLocal = inputQueueBeta_.DeQue<float>();
        float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
        meanAnchor_ = 0.0f;
        const float normalizedMean = mean * rstd;
        if (normalizedMean < -4.0f || normalizedMean > 4.0f) {
            RefineFp32Mean(0, mean, rstd);
        }
#endif
        NormalizeGroup<false>(0, groupStart_, mean, rstd, gammaLocal, betaLocal);
        for (int64_t localGroup = 1; localGroup < groupCount; ++localGroup) {
            const int64_t stridedGroup = localGroup * groupStride;
            const int64_t groupOffset = stridedGroup * tiling_->groupElements;
            mean = 0.0f;
            variance = 0.0f;
            ComputeStatistics<2, false, false>(groupOffset, mean, variance);
            rstd = 1.0f / sqrt(variance + tiling_->epsilon);
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
            meanAnchor_ = 0.0f;
            const float normalizedMean = mean * rstd;
            if (normalizedMean < -4.0f || normalizedMean > 4.0f) {
                RefineFp32Mean(groupOffset, mean, rstd);
            }
#endif
            NormalizeGroup<false>(
                stridedGroup, groupStart_ + stridedGroup,
                mean, rstd, gammaLocal, betaLocal);
        }
        inputQueueGamma_.FreeTensor(gammaLocal);
        inputQueueBeta_.FreeTensor(betaLocal);
    } else {
        // Low-A 2-byte groups retain O37's first-tile ordering.
        float mean = 0.0f;
        float variance = 0.0f;
        ComputeLowATwoByteMoments(mean, variance);
        LocalTensor<float> gammaLocal = inputQueueGamma_.DeQue<float>();
        LocalTensor<float> betaLocal = inputQueueBeta_.DeQue<float>();
        const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
        NormalizeGroup<true>(0, groupStart_, mean, rstd, gammaLocal, betaLocal);
        inputQueueGamma_.FreeTensor(gammaLocal);
        inputQueueBeta_.FreeTensor(betaLocal);
    }
}

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_4
template <typename T>
__aicore__ inline void GroupNorm<T>::ProcessResidentF32()
{
    CopyInAffine();
    LocalTensor<float> gammaLocal = inputQueueGamma_.DeQue<float>();
    LocalTensor<float> betaLocal = inputQueueBeta_.DeQue<float>();
    const int64_t groupCount =
        Min(tiling_->blockFactor, tiling_->totalGroups - groupStart_);
    for (int64_t localGroup = 0; localGroup < groupCount; ++localGroup) {
        const int64_t groupOffset = localGroup * tiling_->groupElements;
        float mean = 0.0f;
        float variance = 0.0f;
        float meanCorrection = 0.0f;
        ComputeResidentStatistics(groupOffset, mean, meanCorrection, variance);
        const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
        NormalizeResident(
            localGroup, groupStart_ + localGroup, mean, meanCorrection, rstd, gammaLocal, betaLocal);
    }
    inputQueueGamma_.FreeTensor(gammaLocal);
    inputQueueBeta_.FreeTensor(betaLocal);
}

template <typename T>
__aicore__ inline void GroupNorm<T>::ComputeResidentStatistics(
    int64_t groupOffset, float& mean, float& meanCorrection, float& variance)
{
    // A retained FP32 group contains at most four 8K tiles. Accumulate
    // their first-level block sums in the existing 2K-float reduce workspace,
    // then publish both moments to Scalar once per group.
    constexpr int32_t PARTIAL_ELEMENTS = REDUCE_MAX_ELEMENTS / 8;
    LocalTensor<float> sumPartials = x2Local_[REDUCE_MAX_ELEMENTS];
    LocalTensor<float> squarePartials = x2Local_[REDUCE_MAX_ELEMENTS + PARTIAL_ELEMENTS];
    residentTileCount_ = 0;
    CopyInX(groupOffset, Min(tiling_->ubFactor, tiling_->groupElements));
    for (int64_t offset = 0; offset < tiling_->groupElements;
         offset += tiling_->ubFactor) {
        const int32_t count = static_cast<int32_t>(
            Min(tiling_->ubFactor, tiling_->groupElements - offset));
        LocalTensor<float> tile =
            inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, float>();
        residentTiles_[residentTileCount_] = tile;
        ++residentTileCount_;
        const int64_t nextOffset = offset + tiling_->ubFactor;
        if (nextOffset < tiling_->groupElements) {
            const int64_t nextCount = Min(
                tiling_->ubFactor, tiling_->groupElements - nextOffset);
            CopyInX(groupOffset + nextOffset, nextCount);
        }
        const int32_t repeats = count / 64;
        const int32_t tail = count % 64;
        LocalTensor<float> partial = offset == 0 ? sumPartials : x2Local_;
        if (repeats > 0) {
            BlockReduceSum(partial, tile, repeats, 64, 1, 1, 8);
        }
        if (tail != 0) {
            BlockReduceSum(partial[repeats * 8], tile[repeats * 64],
                1, tail, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        if (offset != 0) {
            Add(sumPartials, sumPartials, partial, count / 8);
            PipeBarrier<PIPE_V>();
        }
        Mul(x2Local_, tile, tile, count);
        PipeBarrier<PIPE_V>();
        partial = offset == 0 ? squarePartials : x2Local_;
        if (repeats > 0) {
            BlockReduceSum(partial, x2Local_, repeats, 64, 1, 1, 8);
        }
        if (tail != 0) {
            BlockReduceSum(partial[repeats * 8], x2Local_[repeats * 64],
                1, tail, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        if (offset != 0) {
            Add(squarePartials, squarePartials, partial, count / 8);
            PipeBarrier<PIPE_V>();
        }
    }
    ReduceSumSmall(reduceLocal_, sumPartials, x2Local_, PARTIAL_ELEMENTS);
    PipeBarrier<PIPE_V>();
    ReduceSumSmall(reduceLocal_[4], squarePartials, x2Local_, PARTIAL_ELEMENTS);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    float sum = reduceLocal_.GetValue(0);
    const float squareSum = reduceLocal_.GetValue(4);
    float sumCorrection = 0.0f;
    const float invCount = 1.0f / static_cast<float>(tiling_->groupElements);
    mean = sum * invCount;
    const float secondMoment = squareSum * invCount;
    variance = secondMoment - mean * mean;
    const float cancellationLimit = secondMoment * 0.0625f;
    if (variance >= 0.0f && variance > cancellationLimit) {
        return;
    }

    // Preserve a split mean in cancellation-prone groups. Shifting by a
    // retained input value keeps the reduction small; a second centered pass
    // avoids cancellation in the variance and needs no additional GM traffic.
    mean = residentTiles_[0].GetValue(0);
    sum = 0.0f;
    sumCorrection = 0.0f;
    int64_t flat = 0;
    for (int64_t tileIndex = 0; tileIndex < residentTileCount_; ++tileIndex) {
        const int32_t count = static_cast<int32_t>(
            Min(tiling_->ubFactor, tiling_->groupElements - flat));
        Adds(x2Local_, residentTiles_[tileIndex], -mean, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_, x2Local_, x2Local_[REDUCE_MAX_ELEMENTS], count);
        KahanAdd(ReadReduceResult(count), sum, sumCorrection);
        flat += count;
    }
    meanCorrection = sum * invCount;
    float centeredSquareSum = 0.0f;
    float centeredSquareCorrection = 0.0f;
    flat = 0;
    for (int64_t tileIndex = 0; tileIndex < residentTileCount_; ++tileIndex) {
        const int32_t count = static_cast<int32_t>(
            Min(tiling_->ubFactor, tiling_->groupElements - flat));
        Adds(x2Local_, residentTiles_[tileIndex], -mean, count);
        PipeBarrier<PIPE_V>();
        Adds(x2Local_, x2Local_, -meanCorrection, count);
        PipeBarrier<PIPE_V>();
        Mul(x2Local_, x2Local_, x2Local_, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceLocal_, x2Local_, x2Local_[REDUCE_MAX_ELEMENTS], count);
        KahanAdd(ReadReduceResult(count), centeredSquareSum, centeredSquareCorrection);
        flat += count;
    }
    variance = centeredSquareSum * invCount;

}

template <typename T>
__aicore__ inline void GroupNorm<T>::NormalizeResident(
    int64_t localGroup, int64_t globalGroup, float mean, float meanCorrection, float rstd,
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal)
{
    const int64_t groupOffset = localGroup * tiling_->groupElements;
    const int64_t channelStart =
        (globalGroup % tiling_->numGroups) * tiling_->channelsPerGroup;
    const bool centerAffine = meanCorrection != 0.0f ||
        mean * rstd > 4.0f || mean * rstd < -4.0f;
    int64_t flat = 0;
    for (int64_t tile = 0; tile < residentTileCount_; ++tile) {
        const int64_t count = Min(tiling_->ubFactor, tiling_->groupElements - flat);
        inputLocal_ = residentTiles_[tile];
        x1Local_ = inputLocal_;
        if (centerAffine) {
            Adds(x1Local_, x1Local_, -mean, static_cast<int32_t>(count));
            PipeBarrier<PIPE_V>();
            if (meanCorrection != 0.0f) {
                Adds(x1Local_, x1Local_, -meanCorrection, static_cast<int32_t>(count));
                PipeBarrier<PIPE_V>();
            }
        }
        int64_t channel = flat / tiling_->spatial;
        const int64_t tileEnd = flat + count;
        while (channel * tiling_->spatial < tileEnd) {
            const int64_t sliceBegin = channel * tiling_->spatial;
            const int64_t sliceEnd = Min(tileEnd, sliceBegin + tiling_->spatial);
            const int64_t lo = sliceBegin < flat ? flat : sliceBegin;
            const int64_t local = lo - flat;
            const int32_t len = static_cast<int32_t>(sliceEnd - lo);
            if (len > 0) {
                const float gamma = gammaLocal.GetValue(channelStart + channel);
                const float beta = betaLocal.GetValue(channelStart + channel);
                const float scale = rstd * gamma;
                const float bias = centerAffine ? beta : beta - mean * scale;
                Muls(x1Local_[local], x1Local_[local], scale, len);
                Adds(x1Local_[local], x1Local_[local], bias, len);
            }
            ++channel;
        }
        PipeBarrier<PIPE_V>();
        StoreFromFloat(groupOffset + flat, count);
        flat += count;
    }
}
#endif

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_5 || \
    TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_6
template <typename T>
__aicore__ inline void GroupNorm<T>::ProcessRawFp32()
{
    LocalTensor<float> gammaLocal;
    LocalTensor<float> betaLocal;
    const bool prefetchFirstOutput =
        tiling_->groupElements % tiling_->ubFactor == 0 &&
        FirstOutputCount() == tiling_->ubFactor;
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_5
    const int64_t groupCount = (blockIdx_ == GetBlockNum() - 1) ?
        tiling_->lastCoreGroups : tiling_->blockFactor;
    const int64_t groupStride = GetBlockNum();
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_6
    const int64_t groupCount =
        Min(tiling_->blockFactor, tiling_->totalGroups - groupStart_);
    constexpr int64_t groupStride = 1;
#else
    const int64_t groupCount = (blockIdx_ == GetBlockNum() - 1) ?
        tiling_->lastCoreGroups : tiling_->blockFactor;
    constexpr int64_t groupStride = 1;
#endif
    for (int64_t localGroup = 0; localGroup < groupCount; ++localGroup) {
        const int64_t stridedGroup = localGroup * groupStride;
        const int64_t groupOffset = stridedGroup * tiling_->groupElements;
        if (localGroup != 0) {
            CopyInX(groupOffset, Min(tiling_->ubFactor, tiling_->groupElements));
        }
        float sum = 0.0f;
        float sumCorrection = 0.0f;
        float squareSum = 0.0f;
        float squareCorrection = 0.0f;
        for (int64_t offset = 0; offset < tiling_->groupElements;
             offset += tiling_->ubFactor) {
            const int64_t count = Min(
                tiling_->ubFactor, tiling_->groupElements - offset);
            inputLocal_ =
                inOutQueue_.template DeQue<QuePosition::GM, QuePosition::VECIN, T>();
            x1Local_ = inputLocal_;
            const int64_t nextOffset = offset + tiling_->ubFactor;
            if (nextOffset < tiling_->groupElements) {
                CopyInX(groupOffset + nextOffset,
                    Min(tiling_->ubFactor, tiling_->groupElements - nextOffset));
            } else if (prefetchFirstOutput) {
                CopyInX(groupOffset, FirstOutputCount());
            }
            if (count == REDUCE_DOUBLE_ELEMENTS) {
                // Build the first- and second-moment trees side by side. The
                // two trees keep the same reduction order as separate calls,
                // but share their last two vector-pipeline barriers.
                constexpr int32_t HALF_PARTIAL_ELEMENTS =
                    REDUCE_MAX_ELEMENTS / (BLOCK_BYTES / sizeof(float));
                constexpr int32_t MOMENT_PARTIAL_ELEMENTS =
                    2 * HALF_PARTIAL_ELEMENTS;
                BlockReduceSum(x2Local_, x1Local_, 128, 64, 1, 1, 8);
                BlockReduceSum(x2Local_[HALF_PARTIAL_ELEMENTS],
                    x1Local_[REDUCE_MAX_ELEMENTS], 128, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Mul(x1Local_, x1Local_, x1Local_, count);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(x2Local_[MOMENT_PARTIAL_ELEMENTS],
                    x1Local_, 128, 64, 1, 1, 8);
                BlockReduceSum(
                    x2Local_[MOMENT_PARTIAL_ELEMENTS + HALF_PARTIAL_ELEMENTS],
                    x1Local_[REDUCE_MAX_ELEMENTS], 128, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(x2Local_, x2Local_, 32, 64, 1, 1, 8);
                BlockReduceSum(x2Local_[MOMENT_PARTIAL_ELEMENTS],
                    x2Local_[MOMENT_PARTIAL_ELEMENTS], 32, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(reduceLocal_, x2Local_, 64, 4, 1, 1, 8);
                WholeReduceSum(reduceLocal_[4],
                    x2Local_[MOMENT_PARTIAL_ELEMENTS], 64, 4, 1, 1, 8);
            } else {
                ReduceSum(reduceLocal_, x1Local_, x2Local_,
                    static_cast<int32_t>(count));
                Mul(x1Local_, x1Local_, x1Local_, count);
                PipeBarrier<PIPE_V>();
                ReduceSum(reduceLocal_[4], x1Local_, x2Local_,
                    static_cast<int32_t>(count));
            }
            const event_t eventId = static_cast<event_t>(0);
            SetFlag<HardEvent::V_S>(eventId);
            WaitFlag<HardEvent::V_S>(eventId);
            float tileSum = reduceLocal_.GetValue(0);
            float tileSquareSum = reduceLocal_.GetValue(4);
            if (count > REDUCE_HALF_ELEMENTS) {
                tileSum += reduceLocal_.GetValue(1);
                tileSquareSum += reduceLocal_.GetValue(5);
            }
            if (count > REDUCE_MAX_ELEMENTS) {
                tileSum += reduceLocal_.GetValue(2) + reduceLocal_.GetValue(3);
                tileSquareSum += reduceLocal_.GetValue(6) + reduceLocal_.GetValue(7);
            }
            ReleaseStatisticsInput();
            KahanAdd(tileSum, sum, sumCorrection);
            KahanAdd(tileSquareSum, squareSum, squareCorrection);
        }
        const float invCount = 1.0f / static_cast<float>(tiling_->groupElements);
        float mean = sum * invCount;
        const float secondMoment = squareSum * invCount;
        float variance = secondMoment - mean * mean;
        const float cancellationLimit = secondMoment * 0.0009765625f;
        if (variance < 0.0f || variance <= cancellationLimit) {
            mean = 0.0f;
            variance = 0.0f;
            if (prefetchFirstOutput) {
                ComputeStatistics<2, true, true>(groupOffset, mean, variance);
            } else {
                ComputeStatistics<2, false, false>(groupOffset, mean, variance);
            }
        }
        if (localGroup == 0) {
            gammaLocal = inputQueueGamma_.DeQue<float>();
            betaLocal = inputQueueBeta_.DeQue<float>();
        }
        const float rstd = 1.0f / sqrt(variance + tiling_->epsilon);
        if (prefetchFirstOutput) {
            NormalizeGroup<true>(
                stridedGroup, groupStart_ + stridedGroup,
                mean, rstd, gammaLocal, betaLocal);
        } else {
            NormalizeGroup<false>(
                stridedGroup, groupStart_ + stridedGroup,
                mean, rstd, gammaLocal, betaLocal);
        }
    }
    inputQueueGamma_.FreeTensor(gammaLocal);
    inputQueueBeta_.FreeTensor(betaLocal);
}
#endif
#endif

#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
} // namespace StaticPair
using StaticPair::GroupNorm;
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
} // namespace StaticBound
using StaticBound::GroupNorm;
#endif

} // namespace NsGroupNorm

#endif // GROUP_NORM_H
