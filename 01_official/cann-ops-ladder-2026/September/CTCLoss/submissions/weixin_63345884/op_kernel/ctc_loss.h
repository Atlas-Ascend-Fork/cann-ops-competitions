/*
 * Copyright (c) 2026.
 * CTCLoss forward kernel for Ascend 910B.
 */

#ifndef CTCLOSS_H
#define CTCLOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "impl/dav_c220/kernel_operator_reg_others_impl.h"
#include "ctc_loss_tiling_data.h"
#include "ctc_loss_tiling_key.h"

#include <type_traits>

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace NsCtcLoss {

using namespace AscendC;

namespace {
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t VECTOR_ALIGN = 64;
constexpr int64_t PAIR_MIN_TIME = 2 * BLOCK_BYTES / sizeof(float);
constexpr int64_t REDUCTION_NONE = 0;
constexpr int64_t REDUCTION_MEAN = 1;
constexpr uint16_t MIDPOINT_SYNC_FLAG = 8;
constexpr uint16_t LOSS_SYNC_FLAG = 9;
constexpr uint16_t TILE_SYNC_FLAG = 10;
constexpr int64_t STATE_TILE_STEPS = 64;
constexpr float FLOAT_LOWEST = -3.402823466e+38F;

struct DirectArenaScope {
    __aicore__ inline ~DirectArenaScope()
    {
        PipeBarrier<PIPE_ALL>();
    }
};
struct EmptyArenaStorage {};

template <typename T1, typename T2>
__aicore__ inline T1 AlignUp(T1 value, T2 align)
{
    return align == 0 ? 0 : (value + align - 1) / align * align;
}
} // namespace

template <typename TProb, typename TTarget, bool PAIR_COMPILED, bool ASYM_PAIR_COMPILED,
          bool SERIAL_REDUCTION_COMPILED, bool NO_SYNC_COMPILED = false, bool DIRECT_PAIR_COMPILED = false,
          bool DIRECT_ASYM_COMPILED = false>
class CtcLoss {
    static constexpr bool DIRECT_OUTPUT_COMPILED = SERIAL_REDUCTION_COMPILED || NO_SYNC_COMPILED;
    static constexpr bool NO_PIPE_COMPILED = DIRECT_OUTPUT_COMPILED || DIRECT_PAIR_COMPILED || DIRECT_ASYM_COMPILED;
public:
    __aicore__ inline CtcLoss() {}

    __aicore__ inline void Init(GM_ADDR log_probs, GM_ADDR targets, GM_ADDR input_lengths,
                                GM_ADDR target_lengths, GM_ADDR neg_log_likelihood, GM_ADDR workspace,
                                const CtcLossTilingData* tiling_data)
    {
        timeStep_ = tiling_data->timeStep;
        batchSize_ = tiling_data->batchSize;
        numClasses_ = tiling_data->numClasses;
        maxTargetLength_ = tiling_data->maxTargetLength;
        targetStride_ = tiling_data->targetStride;
        alphaAlign_ = tiling_data->alphaAlign;
        targetAlign_ = tiling_data->targetAlign;
        sliceLength_ = tiling_data->sliceLength;
        sliceAlign_ = tiling_data->sliceAlign;
        sliceCount_ = tiling_data->sliceCount;
        sliceTail_ = tiling_data->sliceTail;
        tasksPerCore_ = tiling_data->tasksPerCore;
        tailCoreCount_ = tiling_data->tailCoreCount;
        reduction_ = tiling_data->reduction;
        blank_ = tiling_data->blank;
        zeroInfinity_ = tiling_data->zeroInfinity;
        probPingPong_ = tiling_data->probPingPong;
        probRowAlign_ = tiling_data->probRowAlign;
        probBandRows_ = tiling_data->probBandRows;
        if constexpr (SERIAL_REDUCTION_COMPILED) {
            fusedShortSerial_ = tiling_data->fusedShortSerial != 0;
        }
        tiledPair_ = tiling_data->pairMode == 4;
        stateWorkerCount_ = 4;

        const int64_t block_idx = GetBlockIdx();
        if constexpr (SERIAL_REDUCTION_COMPILED) {
            taskCount_ = batchSize_;
            firstBatch_ = 0;
            reverseCore_ = false;
        } else if constexpr (PAIR_COMPILED) {
            if (tiledPair_) {
                const int64_t group_size = 2 * stateWorkerCount_;
                taskCount_ = block_idx < group_size * batchSize_ ? 1 : 0;
                firstBatch_ = block_idx / group_size;
                reverseCore_ = ((block_idx / stateWorkerCount_) & 1) != 0;
                stateWorker_ = block_idx % stateWorkerCount_;
            } else {
                taskCount_ = block_idx < 2 * batchSize_ ? 1 : 0;
                firstBatch_ = block_idx / 2;
                reverseCore_ = (block_idx & 1) != 0;
            }
        } else if constexpr (ASYM_PAIR_COMPILED) {
            if (block_idx < batchSize_) {
                taskCount_ = 1;
                firstBatch_ = block_idx;
                reverseCore_ = false;
            } else {
                const int64_t reverse_idx = block_idx - batchSize_;
                reverseCore_ = true;
                if (reverse_idx < tailCoreCount_) {
                    taskCount_ = tasksPerCore_ + 1;
                    firstBatch_ = reverse_idx * taskCount_;
                } else {
                    taskCount_ = tasksPerCore_;
                    firstBatch_ = reverse_idx * tasksPerCore_ + tailCoreCount_;
                }
            }
        } else if (block_idx >= batchSize_) {
            taskCount_ = 0;
            firstBatch_ = 0;
        } else if (block_idx < tailCoreCount_) {
            taskCount_ = tasksPerCore_ + 1;
            firstBatch_ = block_idx * taskCount_;
        } else {
            taskCount_ = tasksPerCore_;
            firstBatch_ = block_idx * tasksPerCore_ + tailCoreCount_;
        }

        if constexpr (!DIRECT_OUTPUT_COMPILED) {
            fusedEligible_ = tiling_data->fusedReverse != 0;
            fusedReverse_ = fusedEligible_ && reverseCore_ && taskCount_ > 1;
        }

        logProbsGm_.SetGlobalBuffer((__gm__ TProb*)log_probs, timeStep_ * batchSize_ * numClasses_);
        targetsGm_.SetGlobalBuffer((__gm__ TTarget*)targets, batchSize_ * targetStride_);
        inputLengthsGm_.SetGlobalBuffer((__gm__ int32_t*)input_lengths, batchSize_);
        targetLengthsGm_.SetGlobalBuffer((__gm__ int32_t*)target_lengths, batchSize_);
        outputGm_.SetGlobalBuffer((__gm__ float*)neg_log_likelihood,
                                  reduction_ == REDUCTION_NONE ? batchSize_ : 1);
        if constexpr (!DIRECT_OUTPUT_COMPILED) {
            tempLossGm_.SetGlobalBuffer((__gm__ float*)workspace, batchSize_);
        }
        const int64_t temp_loss_align = AlignUp(batchSize_, BLOCK_BYTES / sizeof(float));
        if constexpr (PAIR_COMPILED || ASYM_PAIR_COMPILED) {
            midpointGm_.SetGlobalBuffer((__gm__ float*)workspace + temp_loss_align, batchSize_ * alphaAlign_);
        }
        if constexpr (PAIR_COMPILED) {
            if (tiledPair_) {
                tileGm_.SetGlobalBuffer((__gm__ float*)workspace + temp_loss_align + batchSize_ * alphaAlign_,
                                        4 * batchSize_ * alphaAlign_);
            }
        }

        const int64_t target_bytes = timeStep_ > 1 ? targetAlign_ * sizeof(TTarget) : BLOCK_BYTES;
        const int64_t alpha_aux_bytes = timeStep_ > 1 ? 3 * alphaAlign_ * sizeof(float) : 0;
        const int64_t alpha_b_bytes = timeStep_ > 1 ? alphaAlign_ * sizeof(float) : 0;
        const int64_t gather_index_bytes = timeStep_ > 1 ? alphaAlign_ * sizeof(uint32_t) : 0;
        const int64_t transition_index_bytes = timeStep_ > 1 ? 2 * alphaAlign_ * sizeof(uint32_t) : 0;
        const int64_t generic_prob_storage = timeStep_ > 1 ?
                                         (probBandRows_ > 1 ? 2 * probBandRows_ * probRowAlign_ :
                                          (probPingPong_ != 0 ? 2 * probRowAlign_ : sliceAlign_)) : 0;
        int64_t prob_storage = generic_prob_storage;
        if constexpr (SERIAL_REDUCTION_COMPILED) {
            if (fusedShortSerial_) {
                const int64_t packed_prob_storage = AlignUp(timeStep_ * batchSize_ * numClasses_, VECTOR_ALIGN);
                prob_storage = packed_prob_storage > generic_prob_storage ? packed_prob_storage : generic_prob_storage;
            }
        }
        const int64_t prob_slice_bytes = prob_storage * sizeof(TProb);
        constexpr int64_t prob_scalar_bytes = 2 * BLOCK_BYTES;
        const int64_t max_task_count = tasksPerCore_ + (tailCoreCount_ > 0 ? 1 : 0);
        const int64_t result_bytes = AlignUp(max_task_count, BLOCK_BYTES / sizeof(float)) * sizeof(float);
        const int64_t reduction_bytes = !DIRECT_OUTPUT_COMPILED && reduction_ != REDUCTION_NONE && batchSize_ > 1 ?
                                            AlignUp(batchSize_, VECTOR_ALIGN) * sizeof(float) : 0;
        const int64_t arena_bytes = target_bytes + alpha_aux_bytes + alpha_b_bytes + gather_index_bytes +
                                    transition_index_bytes + prob_slice_bytes + prob_scalar_bytes + result_bytes +
                                    reduction_bytes;
        LocalTensor<uint8_t> arena = MakeArena(arena_bytes);
        int64_t arena_offset = 0;
        targets_ = arena[arena_offset].ReinterpretCast<TTarget>();
        arena_offset += target_bytes;
        if (timeStep_ > 1) {
            alphaA_ = arena[arena_offset].ReinterpretCast<float>();
            arena_offset += alpha_aux_bytes;
            alphaB_ = arena[arena_offset].ReinterpretCast<float>();
            arena_offset += alpha_b_bytes;
            aux_ = alphaA_[alphaAlign_];
            max_ = alphaA_[2 * alphaAlign_];
            gatherIndex_ = arena[arena_offset].ReinterpretCast<uint32_t>();
            arena_offset += gather_index_bytes;
            transitionIndex_ = arena[arena_offset].ReinterpretCast<uint32_t>();
            arena_offset += transition_index_bytes;
            transitionIndex2_ = transitionIndex_[alphaAlign_];
            probSlice_ = arena[arena_offset].ReinterpretCast<TProb>();
            arena_offset += prob_slice_bytes;
        }
        probScalar_ = arena[arena_offset].ReinterpretCast<TProb>();
        arena_offset += prob_scalar_bytes;
        result_ = arena[arena_offset].ReinterpretCast<float>();
        arena_offset += result_bytes;
        if (!DIRECT_OUTPUT_COMPILED && reduction_ != REDUCTION_NONE && batchSize_ > 1) {
            reductionTensor_ = arena[arena_offset].ReinterpretCast<float>();
        }

        if constexpr (ASYM_PAIR_COMPILED) {
            if (fusedReverse_) {
                fusedStateSpan_ = taskCount_ * alphaAlign_;
                fusedProbSpan_ = taskCount_ * probRowAlign_;
                const int64_t fused_bytes = 7 * fusedStateSpan_ * sizeof(float) +
                                            2 * fusedProbSpan_ * sizeof(TProb);
                LocalTensor<uint8_t> fused = MakeFusedArena(arena_bytes, fused_bytes);
                int64_t offset = 0;
                fusedAlphaA_ = fused[offset].ReinterpretCast<float>();
                offset += fusedStateSpan_ * sizeof(float);
                fusedAux_ = fused[offset].ReinterpretCast<float>();
                offset += fusedStateSpan_ * sizeof(float);
                fusedMax_ = fused[offset].ReinterpretCast<float>();
                offset += fusedStateSpan_ * sizeof(float);
                fusedAlphaB_ = fused[offset].ReinterpretCast<float>();
                offset += fusedStateSpan_ * sizeof(float);
                fusedGatherIndex_ = fused[offset].ReinterpretCast<uint32_t>();
                offset += fusedStateSpan_ * sizeof(uint32_t);
                fusedTransitionIndex_ = fused[offset].ReinterpretCast<uint32_t>();
                offset += fusedStateSpan_ * sizeof(uint32_t);
                fusedTransitionIndex2_ = fused[offset].ReinterpretCast<uint32_t>();
                offset += fusedStateSpan_ * sizeof(uint32_t);
                fusedProbSlice_ = fused[offset].ReinterpretCast<TProb>();
            }
        }

    }

    __aicore__ inline void Process()
    {
        if constexpr (SERIAL_REDUCTION_COMPILED) {
            float sum = 0.0f;
            if (TryFusedTinySerial(sum) || TryFusedShortSerial(sum)) {
                WriteOne(outputGm_, 0, sum);
                return;
            }
            for (int64_t batch = 0; batch < batchSize_; ++batch) {
                const int64_t target_length = targetLengthsGm_.GetValue(batch);
                float loss = ComputeBatchChecked(batch, inputLengthsGm_.GetValue(batch), target_length);
                if (reduction_ == REDUCTION_MEAN) {
                    float divisor = target_length > 0 ? static_cast<float>(target_length) : 1.0f;
                    divisor *= static_cast<float>(batchSize_);
                    loss /= divisor;
                }
                sum += loss;
            }
            WriteOne(outputGm_, 0, sum);
        } else if constexpr (PAIR_COMPILED) {
            if (tiledPair_) {
                ProcessStateTiled();
            } else {
                ProcessPaired();
            }
        } else if constexpr (ASYM_PAIR_COMPILED) {
            ProcessAsymmetricPaired();
        } else {
            GlobalTensor<float> loss_dst = reduction_ == REDUCTION_NONE || batchSize_ == 1 ? outputGm_ : tempLossGm_;
            for (int64_t task = 0; task < taskCount_; ++task) {
                const int64_t batch_id = firstBatch_ + task;
                const int64_t target_length = targetLengthsGm_.GetValue(batch_id);
                float loss = ComputeBatchChecked(batch_id, inputLengthsGm_.GetValue(batch_id), target_length);
                if (reduction_ == REDUCTION_MEAN) {
                    float divisor = target_length > 0 ? static_cast<float>(target_length) : 1.0f;
                    if (batchSize_ > 1) {
                        divisor *= static_cast<float>(batchSize_);
                    }
                    loss /= divisor;
                }
                result_.SetValue(task, loss);
            }
            if (taskCount_ > 0) {
                SToMte3();
                DataCopyParams copy_params{1, static_cast<uint16_t>(taskCount_ * sizeof(float)), 0, 0};
                DataCopyPad(loss_dst[firstBatch_], result_, copy_params);
            }

            if (reduction_ != REDUCTION_NONE && batchSize_ > 1) {
                SyncMte3Published<LOSS_SYNC_FLAG>();
                if (GetBlockIdx() == 0) {
                    ReduceLosses();
                }
            }
        }
    }

private:
    __aicore__ inline bool TryFusedTinySerial(float& sum)
    {
        if (batchSize_ != 2 || timeStep_ < 3 || timeStep_ > 8 || targetStride_ < 1 || targetStride_ > 15 ||
            probBandRows_ < timeStep_) {
            return false;
        }
        const int64_t input_lengths[2] = {inputLengthsGm_.GetValue(0), inputLengthsGm_.GetValue(1)};
        if (input_lengths[0] < 1 || input_lengths[0] > timeStep_ ||
            input_lengths[1] < 1 || input_lengths[1] > timeStep_) {
            return false;
        }
        const int64_t target_lengths[2] = {targetLengthsGm_.GetValue(0), targetLengthsGm_.GetValue(1)};
        if (target_lengths[0] < 0 || target_lengths[0] > targetStride_ ||
            target_lengths[1] < 0 || target_lengths[1] > targetStride_) {
            return false;
        }

        SToMte2();
        const uint32_t prob_bytes = static_cast<uint32_t>(timeStep_ * 2 * numClasses_ * sizeof(TProb));
        DataCopyExtParams prob_copy{1, prob_bytes, 0, 0, 0};
        DataCopyPadExtParams<TProb> prob_pad{false, 0, 0, 0};
        DataCopyPad(probSlice_, logProbsGm_, prob_copy, prob_pad);
        const uint32_t target_bytes = static_cast<uint32_t>(2 * targetStride_ * sizeof(TTarget));
        DataCopyExtParams target_copy{1, target_bytes, 0, 0, 0};
        DataCopyPadExtParams<TTarget> target_pad{false, 0, 0, 0};
        DataCopyPad(targets_, targetsGm_, target_copy, target_pad);
        Mte2ToS();

        Duplicate(alphaA_, FLOAT_LOWEST, VECTOR_ALIGN);
        IndexProgression(transitionIndex_.ReinterpretCast<int32_t>(),
                                  -static_cast<int32_t>(sizeof(float)), static_cast<int32_t>(sizeof(float)),
                                  VECTOR_ALIGN);
        PipeBarrier<PIPE_V>();
        for (int64_t batch = 0; batch < 2; ++batch) {
            const int64_t base = batch * (VECTOR_ALIGN / 2);
            const int64_t state_count = 2 * target_lengths[batch] + 1;
            const uint32_t sentinel = static_cast<uint32_t>((base + state_count) * sizeof(float));
            const int64_t aligned_tail = AlignUp(state_count, BLOCK_BYTES / sizeof(uint32_t));
            if (aligned_tail < VECTOR_ALIGN / 2) {
                Duplicate(transitionIndex_[base + aligned_tail], sentinel, VECTOR_ALIGN / 2 - aligned_tail);
            }
            Duplicate(transitionIndex2_[base], sentinel, VECTOR_ALIGN / 2);
            Duplicate(gatherIndex_[base], static_cast<uint32_t>((batch * numClasses_ + blank_) * sizeof(TProb)),
                      VECTOR_ALIGN / 2);
        }
        VToS();
        for (int64_t batch = 0; batch < 2; ++batch) {
            const int64_t base = batch * (VECTOR_ALIGN / 2);
            const int64_t state_count = 2 * target_lengths[batch] + 1;
            const uint32_t sentinel = static_cast<uint32_t>((base + state_count) * sizeof(float));
            transitionIndex_.SetValue(base, sentinel);
            const int64_t aligned_tail = AlignUp(state_count, BLOCK_BYTES / sizeof(uint32_t));
            for (int64_t lane = state_count; lane < aligned_tail; ++lane) {
                transitionIndex_.SetValue(base + lane, sentinel);
            }
            alphaA_.SetValue(base, static_cast<float>(probSlice_.GetValue(batch * numClasses_ + blank_)));
            int64_t previous_label = 0;
            for (int64_t target_id = 0; target_id < target_lengths[batch]; ++target_id) {
                const int64_t state = base + 2 * target_id + 1;
                const int64_t label = static_cast<int64_t>(targets_.GetValue(batch * targetStride_ + target_id));
                gatherIndex_.SetValue(state, static_cast<uint32_t>((batch * numClasses_ + label) *
                                                                     sizeof(TProb)));
                if (target_id == 0) {
                    alphaA_.SetValue(state, static_cast<float>(probSlice_.GetValue(batch * numClasses_ + label)));
                } else if (label != previous_label) {
                    transitionIndex2_.SetValue(state, static_cast<uint32_t>((state - 2) * sizeof(float)));
                }
                previous_label = label;
            }
        }
        SToV();
        float losses[2] = {0.0f, 0.0f};
        if (input_lengths[0] == 1 || input_lengths[1] == 1) {
            VToS();
            for (int64_t batch = 0; batch < 2; ++batch) {
                if (input_lengths[batch] == 1) {
                    losses[batch] = FinalLoss<false>(alphaA_[batch * (VECTOR_ALIGN / 2)],
                                                     target_lengths[batch], false);
                }
            }
        }
        const int64_t max_input_length = input_lengths[0] > input_lengths[1] ?
                                         input_lengths[0] : input_lengths[1];
        // Save each result at its own last frame. Later lanes of a finished batch are ignored.
        for (int64_t time = 1; time < max_input_length; ++time) {
            Gather(aux_, alphaA_, transitionIndex_, 0, 2 * VECTOR_ALIGN);
            PipeBarrier<PIPE_V>();
            LogAddThree<false>(alphaA_, aux_, max_, alphaB_, VECTOR_ALIGN);
            LocalTensor<TProb> prob_row = probSlice_[time * 2 * numClasses_];
            if constexpr (std::is_same<TProb, half>::value) {
                GatherHalfProbAndAdd(alphaA_, prob_row, gatherIndex_, VECTOR_ALIGN, VECTOR_ALIGN);
            } else {
                GatherFloatProbAndAddAligned(alphaA_, aux_, prob_row, gatherIndex_, VECTOR_ALIGN, VECTOR_ALIGN);
            }
            PipeBarrier<PIPE_V>();
            if (time + 1 == input_lengths[0] || time + 1 == input_lengths[1]) {
                VToS();
                for (int64_t batch = 0; batch < 2; ++batch) {
                    if (time + 1 == input_lengths[batch]) {
                        losses[batch] = FinalLoss<false>(alphaA_[batch * (VECTOR_ALIGN / 2)],
                                                         target_lengths[batch], false);
                    }
                }
            }
        }
        for (int64_t batch = 0; batch < 2; ++batch) {
            float loss = losses[batch];
            if (loss != loss) {
                loss = ComputeBatchStable(batch, input_lengths[batch], target_lengths[batch]);
            }
            if (reduction_ == REDUCTION_MEAN) {
                const float divisor = target_lengths[batch] > 0 ? static_cast<float>(target_lengths[batch]) : 1.0f;
                loss /= 2.0f * divisor;
            }
            sum += loss;
        }
        return true;
    }

    __aicore__ inline bool TryFusedShortSerial(float& sum)
    {
        if (!fusedShortSerial_) {
            return false;
        }
        int64_t input_lengths[4] = {0, 0, 0, 0};
        int64_t target_lengths[4] = {0, 0, 0, 0};
        int64_t max_input_length = 0;
        bool initial_loss = false;
        for (int64_t batch = 0; batch < batchSize_; ++batch) {
            input_lengths[batch] = inputLengthsGm_.GetValue(batch);
            target_lengths[batch] = targetLengthsGm_.GetValue(batch);
            if (input_lengths[batch] < 1 || input_lengths[batch] > timeStep_ ||
                target_lengths[batch] < 0 || target_lengths[batch] > targetStride_) {
                return false;
            }
            max_input_length = max_input_length > input_lengths[batch] ? max_input_length : input_lengths[batch];
            initial_loss = initial_loss || input_lengths[batch] == 1;
        }

        SToMte2();
        const uint32_t prob_bytes = static_cast<uint32_t>(timeStep_ * batchSize_ * numClasses_ * sizeof(TProb));
        DataCopyExtParams prob_copy{1, prob_bytes, 0, 0, 0};
        DataCopyPadExtParams<TProb> prob_pad{false, 0, 0, 0};
        DataCopyPad(probSlice_, logProbsGm_, prob_copy, prob_pad);
        const uint32_t target_bytes = static_cast<uint32_t>(batchSize_ * targetStride_ * sizeof(TTarget));
        DataCopyExtParams target_copy{1, target_bytes, 0, 0, 0};
        DataCopyPadExtParams<TTarget> target_pad{false, 0, 0, 0};
        DataCopyPad(targets_, targetsGm_, target_copy, target_pad);
        Mte2ToS();

        // States 1..2*S are packed into alphaA_[0..63]. The independent
        // initial blank states live in max_[0..63]. Two adjacent 64-lane
        // predecessor planes use alphaA_[64..127] and aux_[0..63].
        const int64_t blank_plane_offset = 2 * alphaAlign_;
        const uint32_t sentinel = static_cast<uint32_t>((blank_plane_offset + VECTOR_ALIGN - 1) * sizeof(float));
        Duplicate(alphaA_, FLOAT_LOWEST, VECTOR_ALIGN);
        Duplicate(max_, FLOAT_LOWEST, VECTOR_ALIGN);
        IndexProgression(transitionIndex_.ReinterpretCast<int32_t>(),
                                  -static_cast<int32_t>(sizeof(float)), static_cast<int32_t>(sizeof(float)),
                                  VECTOR_ALIGN);
        Duplicate(transitionIndex_[VECTOR_ALIGN], sentinel, VECTOR_ALIGN);
        Duplicate(gatherIndex_, static_cast<uint32_t>(blank_ * sizeof(TProb)), 2 * VECTOR_ALIGN);
        const bool aligned_metadata = 2 * targetStride_ % (BLOCK_BYTES / sizeof(uint32_t)) == 0;
        if (aligned_metadata) {
            PipeBarrier<PIPE_V>();
            for (int64_t batch = 0; batch < batchSize_; ++batch) {
                Duplicate(gatherIndex_[batch * 2 * targetStride_],
                          static_cast<uint32_t>((batch * numClasses_ + blank_) * sizeof(TProb)),
                          2 * targetStride_);
            }
        }
        VToS();
        for (int64_t lane = 2 * batchSize_ * targetStride_; lane < VECTOR_ALIGN; ++lane) {
            transitionIndex_.SetValue(lane, sentinel);
        }
        for (int64_t batch = 0; batch < batchSize_; ++batch) {
            const int64_t base = batch * 2 * targetStride_;
            const int64_t state_count = 2 * target_lengths[batch];
            max_.SetValue(batch, static_cast<float>(probSlice_.GetValue(batch * numClasses_ + blank_)));
            gatherIndex_.SetValue(VECTOR_ALIGN + batch,
                static_cast<uint32_t>((batch * numClasses_ + blank_) * sizeof(TProb)));
            transitionIndex_.SetValue(base, static_cast<uint32_t>((blank_plane_offset + batch) * sizeof(float)));
            for (int64_t lane = state_count; lane < 2 * targetStride_; ++lane) {
                transitionIndex_.SetValue(base + lane, sentinel);
            }
            if (!aligned_metadata) {
                for (int64_t lane = 0; lane < 2 * targetStride_; ++lane) {
                    gatherIndex_.SetValue(base + lane,
                        static_cast<uint32_t>((batch * numClasses_ + blank_) * sizeof(TProb)));
                }
            }
            int64_t previous_label = 0;
            for (int64_t target_id = 0; target_id < target_lengths[batch]; ++target_id) {
                const int64_t state = base + 2 * target_id;
                const int64_t label = static_cast<int64_t>(targets_.GetValue(batch * targetStride_ + target_id));
                gatherIndex_.SetValue(state, static_cast<uint32_t>((batch * numClasses_ + label) * sizeof(TProb)));
                if (target_id == 0) {
                    alphaA_.SetValue(state, static_cast<float>(probSlice_.GetValue(batch * numClasses_ + label)));
                } else if (label != previous_label) {
                    transitionIndex_.SetValue(VECTOR_ALIGN + state,
                                               static_cast<uint32_t>((state - 2) * sizeof(float)));
                }
                previous_label = label;
            }
        }
        SToV();
        float terminal_left[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float terminal_right[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (initial_loss) {
            VToS();
            for (int64_t batch = 0; batch < batchSize_; ++batch) {
                if (input_lengths[batch] == 1) {
                    const int64_t last_state = batch * 2 * targetStride_ + 2 * target_lengths[batch] - 1;
                    terminal_left[batch] = target_lengths[batch] > 0 ?
                                              alphaA_.GetValue(last_state) : max_.GetValue(batch);
                    terminal_right[batch] = target_lengths[batch] > 0 ?
                                               alphaA_.GetValue(last_state - 1) : FLOAT_LOWEST;
                }
            }
        }
        // Save each result at its own last frame. Later lanes of a finished batch are ignored.
        for (int64_t time = 1; time < max_input_length; ++time) {
            Gather(alphaA_[VECTOR_ALIGN], alphaA_, transitionIndex_, 0, 2 * VECTOR_ALIGN);
            PipeBarrier<PIPE_V>();
            LogAddThree<false>(alphaA_, alphaA_[VECTOR_ALIGN], aux_, alphaB_, VECTOR_ALIGN, true);
            LocalTensor<TProb> prob_row = probSlice_[time * batchSize_ * numClasses_];
            constexpr uint8_t state_plane_stride = 4 * VECTOR_ALIGN * sizeof(float) / BLOCK_BYTES;
            if constexpr (std::is_same<TProb, half>::value) {
                LocalTensor<TProb> emission = alphaB_.ReinterpretCast<TProb>();
                Gather(emission, prob_row, gatherIndex_, 0, 2 * VECTOR_ALIGN);
                PipeBarrier<PIPE_V>();
                const UnaryRepeatParams params(1, 1, state_plane_stride, HALF_DEFAULT_REPEAT_STRIDE);
                Axpy<float, TProb, true>(alphaA_, emission, static_cast<TProb>(1.0f),
                                        static_cast<uint64_t>(VECTOR_ALIGN), 2, params);
            } else {
                Gather(alphaB_, prob_row, gatherIndex_, 0, 2 * VECTOR_ALIGN);
                PipeBarrier<PIPE_V>();
                const BinaryRepeatParams params(1, 1, 1, state_plane_stride, state_plane_stride,
                                                 DEFAULT_REPEAT_STRIDE);
                Add<float, false>(alphaA_, alphaA_, alphaB_, static_cast<uint64_t>(VECTOR_ALIGN), 2, params);
            }
            PipeBarrier<PIPE_V>();
            bool finished_batch = false;
            for (int64_t batch = 0; batch < batchSize_; ++batch) {
                finished_batch = finished_batch || time + 1 == input_lengths[batch];
            }
            if (finished_batch) {
                VToS();
                for (int64_t batch = 0; batch < batchSize_; ++batch) {
                    if (time + 1 == input_lengths[batch]) {
                        const int64_t last_state = batch * 2 * targetStride_ + 2 * target_lengths[batch] - 1;
                        terminal_left[batch] = target_lengths[batch] > 0 ?
                                                  alphaA_.GetValue(last_state) : max_.GetValue(batch);
                        terminal_right[batch] = target_lengths[batch] > 0 ?
                                                   alphaA_.GetValue(last_state - 1) : FLOAT_LOWEST;
                    }
                }
            }
        }
        // Combine all saved terminal pairs together, after every sequence has
        // finished, instead of issuing a separate vector logarithm per batch.
        for (int64_t lane = 0; lane < BLOCK_BYTES / sizeof(float); ++lane) {
            max_.SetValue(lane, lane < batchSize_ ? terminal_left[lane] : FLOAT_LOWEST);
            aux_.SetValue(lane, lane < batchSize_ ? terminal_right[lane] : FLOAT_LOWEST);
        }
        SToV();
        LogAddTwo<false>(max_, aux_, alphaB_, BLOCK_BYTES / sizeof(float));
        VToS();
        float losses[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t batch = 0; batch < batchSize_; ++batch) {
            const float likelihood = max_.GetValue(batch);
            losses[batch] = likelihood <= FLOAT_LOWEST ?
                                (zeroInfinity_ != 0 ? 0.0f : INFINITY) : -likelihood;
        }
        for (int64_t batch = 0; batch < batchSize_; ++batch) {
            float loss = losses[batch];
            if (loss != loss) {
                loss = ComputeBatchStable(batch, input_lengths[batch], target_lengths[batch]);
            }
            if (reduction_ == REDUCTION_MEAN) {
                const float divisor = target_lengths[batch] > 0 ? static_cast<float>(target_lengths[batch]) : 1.0f;
                loss /= static_cast<float>(batchSize_) * divisor;
            }
            sum += loss;
        }
        return true;
    }

    __aicore__ inline void IndexProgression(LocalTensor<int32_t> dst, int32_t first,
                                             int32_t step, int64_t count)
    {
        if constexpr (!NO_PIPE_COMPILED) {
            ArithProgression<int32_t>(dst, first, step, static_cast<int32_t>(count));
        } else {
            // Basic vector operations and fixed event IDs avoid the high-level
            // progression API's implicit dependency on an initialized TPipe.
            const int64_t seed_count = count < BLOCK_BYTES / sizeof(int32_t) ?
                                          count : BLOCK_BYTES / sizeof(int32_t);
            VToS();
            for (int64_t i = 0; i < seed_count; ++i) {
                dst.SetValue(i, first + static_cast<int32_t>(i) * step);
            }
            SToV();
            for (int64_t filled = seed_count; filled < count; filled *= 2) {
                const int64_t tail = count - filled < filled ? count - filled : filled;
                Adds(dst[filled], dst, static_cast<int32_t>(filled) * step, static_cast<int32_t>(tail));
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline LocalTensor<uint8_t> MakeArena(int64_t bytes)
    {
        if constexpr (NO_PIPE_COMPILED) {
            return LocalTensor<uint8_t>(TPosition::VECCALC, 0, static_cast<uint32_t>(bytes));
        } else {
            pipe_.InitBuffer(arenaBuf_, bytes);
            return arenaBuf_.template Get<uint8_t>();
        }
    }

    __aicore__ inline LocalTensor<uint8_t> MakeFusedArena(int64_t offset, int64_t bytes)
    {
        if constexpr (NO_PIPE_COMPILED) {
            // The host bounds the sum of both arenas. Every constituent
            // allocation is block-aligned, so the second arena starts aligned.
            return LocalTensor<uint8_t>(TPosition::VECCALC, static_cast<uint32_t>(offset),
                                        static_cast<uint32_t>(bytes));
        } else {
            pipe_.InitBuffer(fusedBuf_, bytes);
            return fusedBuf_.template Get<uint8_t>();
        }
    }

    template <HardEvent EVENT>
    __aicore__ inline event_t EventId()
    {
        if constexpr (NO_PIPE_COMPILED) {
            return static_cast<event_t>(0);
        } else {
            return static_cast<event_t>(GetTPipePtr()->FetchEventID(EVENT));
        }
    }

    template <uint16_t FLAG_ID>
    __aicore__ inline void SyncMte3Published()
    {
        CrossCoreSetFlag<0, PIPE_MTE3>(FLAG_ID);
        CrossCoreWaitFlag(FLAG_ID);
    }

    __aicore__ inline void Mte2ToS()
    {
        event_t id = EventId<HardEvent::MTE2_S>();
        SetFlag<HardEvent::MTE2_S>(id);
        WaitFlag<HardEvent::MTE2_S>(id);
    }

    __aicore__ inline void SToMte2()
    {
        event_t id = EventId<HardEvent::S_MTE2>();
        SetFlag<HardEvent::S_MTE2>(id);
        WaitFlag<HardEvent::S_MTE2>(id);
    }

    __aicore__ inline void Mte2ToV()
    {
        event_t id = EventId<HardEvent::MTE2_V>();
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
    }

    __aicore__ inline void VToMte2()
    {
        event_t id = EventId<HardEvent::V_MTE2>();
        SetFlag<HardEvent::V_MTE2>(id);
        WaitFlag<HardEvent::V_MTE2>(id);
    }

    __aicore__ inline void SToV()
    {
        event_t id = EventId<HardEvent::S_V>();
        SetFlag<HardEvent::S_V>(id);
        WaitFlag<HardEvent::S_V>(id);
    }

    __aicore__ inline void VToS()
    {
        event_t id = EventId<HardEvent::V_S>();
        SetFlag<HardEvent::V_S>(id);
        WaitFlag<HardEvent::V_S>(id);
    }

    __aicore__ inline void SToMte3()
    {
        event_t id = EventId<HardEvent::S_MTE3>();
        SetFlag<HardEvent::S_MTE3>(id);
        WaitFlag<HardEvent::S_MTE3>(id);
    }

    __aicore__ inline void VToMte3()
    {
        event_t id = EventId<HardEvent::V_MTE3>();
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
    }

    __aicore__ inline void Mte3ToV()
    {
        event_t id = EventId<HardEvent::MTE3_V>();
        SetFlag<HardEvent::MTE3_V>(id);
        WaitFlag<HardEvent::MTE3_V>(id);
    }

    __aicore__ inline float ReadProb(int64_t time, int64_t batch, int64_t label)
    {
        SToMte2();
        DataCopyParams copy_params{1, static_cast<uint16_t>(sizeof(TProb)), 0, 0};
        DataCopyPadParams pad_params{false, 0, 0, 0};
        const int64_t offset = (time * batchSize_ + batch) * numClasses_ + label;
        DataCopyPad(probScalar_, logProbsGm_[offset], copy_params, pad_params);
        Mte2ToS();
        return static_cast<float>(probScalar_.GetValue(0));
    }

    __aicore__ inline void BeginLoadInitialProbs(int64_t batch, int64_t target_length)
    {
        SToMte2();
        DataCopyParams copy_params{1, static_cast<uint16_t>(sizeof(TProb)), 0, 0};
        DataCopyPadParams pad_params{false, 0, 0, 0};
        const int64_t row_offset = batch * numClasses_;
        DataCopyPad(probScalar_, logProbsGm_[row_offset + blank_], copy_params, pad_params);
        if (target_length > 0) {
            constexpr int64_t second_slot = BLOCK_BYTES / sizeof(TProb);
            const int64_t label = static_cast<int64_t>(targets_.GetValue(0));
            DataCopyPad(probScalar_[second_slot], logProbsGm_[row_offset + label], copy_params, pad_params);
        }
    }

    __aicore__ inline void EndLoadInitialProbs(int64_t target_length)
    {
        Mte2ToS();
        alphaA_.SetValue(0, static_cast<float>(probScalar_.GetValue(0)));
        if (target_length > 0) {
            constexpr int64_t second_slot = BLOCK_BYTES / sizeof(TProb);
            alphaA_.SetValue(1, static_cast<float>(probScalar_.GetValue(second_slot)));
        }
    }

    __aicore__ inline void LoadTargets(int64_t batch, int64_t target_length)
    {
        if (target_length == 0) {
            return;
        }
        SToMte2();
        DataCopyExtParams copy_params{1, static_cast<uint32_t>(target_length * sizeof(TTarget)), 0, 0, 0};
        DataCopyPadExtParams<TTarget> pad_params{false, 0, 0, 0};
        DataCopyPad(targets_, targetsGm_[batch * targetStride_], copy_params, pad_params);
        Mte2ToS();
    }

    __aicore__ inline void BeginLoadProbSlice(int64_t time, int64_t batch, int64_t slice_id,
                                              int64_t slice_length)
    {
        BeginLoadProbSliceTo(time, batch, slice_id, slice_length, 0);
    }

    __aicore__ inline void BeginLoadProbSliceTo(int64_t time, int64_t batch, int64_t slice_id,
                                                int64_t slice_length, int64_t local_offset)
    {
        VToMte2();
        const int64_t offset = (time * batchSize_ + batch) * numClasses_ + slice_id * sliceLength_;
        DataCopyExtParams copy_params{1, static_cast<uint32_t>(slice_length * sizeof(TProb)), 0, 0, 0};
        DataCopyPadExtParams<TProb> pad_params{false, 0, 0, 0};
        DataCopyPad(probSlice_[local_offset], logProbsGm_[offset], copy_params, pad_params);
    }

    __aicore__ inline void EndLoadProbSlice(int64_t slice_length)
    {
        Mte2ToV();
    }

    __aicore__ inline void BeginLoadProbBand(int64_t time, int64_t batch, int64_t row_count,
                                             int64_t slot)
    {
        VToMte2();
        const int64_t row_bytes = numClasses_ * sizeof(TProb);
        const int64_t offset = (time * batchSize_ + batch) * numClasses_;
        const uint32_t src_stride = static_cast<uint32_t>((batchSize_ - 1) * row_bytes);
        const uint32_t dst_stride = static_cast<uint32_t>((probRowAlign_ * sizeof(TProb) - row_bytes) /
                                                          BLOCK_BYTES);
        DataCopyExtParams copy_params{static_cast<uint16_t>(row_count), static_cast<uint32_t>(row_bytes),
                                      src_stride, dst_stride, 0};
        DataCopyPadExtParams<TProb> pad_params{false, 0, 0, 0};
        const int64_t slot_offset = slot * probBandRows_ * probRowAlign_;
        DataCopyPad(probSlice_[slot_offset], logProbsGm_[offset], copy_params, pad_params);
    }

    __aicore__ inline void GatherProb(LocalTensor<float> dst, LocalTensor<TProb> src,
                                      LocalTensor<uint32_t> indices, int64_t count)
    {
        if constexpr (std::is_same<TProb, float>::value) {
            Gather(dst, src, indices, 0, count);
        } else {
            LocalTensor<TProb> gathered = alphaB_.ReinterpretCast<TProb>();
            PipeBarrier<PIPE_V>();
            Gather(gathered, src, indices, 0, count);
            PipeBarrier<PIPE_V>();
            Cast(dst, gathered, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GatherHalfProbAndAdd(LocalTensor<float> dst, LocalTensor<TProb> src,
                                                LocalTensor<uint32_t> indices, int64_t active_count,
                                                int64_t vector_count)
    {
        LocalTensor<TProb> gathered = alphaB_.ReinterpretCast<TProb>();
        PipeBarrier<PIPE_V>();
        const int64_t repeat_count = vector_count / VECTOR_ALIGN;
        if (vector_count > 0 && vector_count % VECTOR_ALIGN == 0 && repeat_count <= 255) {
            Gather(gathered, src, indices, 0, vector_count);
            PipeBarrier<PIPE_V>();
            constexpr uint64_t full_fp32_mask = VECTOR_ALIGN;
            const UnaryRepeatParams axpy_params(1, 1, DEFAULT_REPEAT_STRIDE, HALF_DEFAULT_REPEAT_STRIDE);
            if (vector_count % (2 * VECTOR_ALIGN) == VECTOR_ALIGN) {
                Axpy<float, TProb, false>(dst, gathered, static_cast<TProb>(1.0f), full_fp32_mask,
                                          static_cast<uint8_t>(repeat_count), axpy_params);
            } else {
                Axpy<float, TProb, true>(dst, gathered, static_cast<TProb>(1.0f), full_fp32_mask,
                                         static_cast<uint8_t>(repeat_count), axpy_params);
            }
            return;
        }
        Gather(gathered, src, indices, 0, active_count);
        PipeBarrier<PIPE_V>();
        Axpy(dst, gathered, static_cast<TProb>(1.0f), static_cast<int32_t>(active_count));
    }

    __aicore__ inline void GatherFloatProbAndAddAligned(LocalTensor<float> dst, LocalTensor<float> gathered,
                                                        LocalTensor<TProb> src, LocalTensor<uint32_t> indices,
                                                        int64_t active_count, int64_t vector_count)
    {
        const int64_t repeat_count = vector_count / VECTOR_ALIGN;
        if (vector_count > 0 && vector_count % VECTOR_ALIGN == 0 && repeat_count <= 255) {
            GatherProb(gathered, src, indices, vector_count);
            constexpr uint64_t full_fp32_mask = VECTOR_ALIGN;
            const BinaryRepeatParams binary_params;
            Add<float, false>(dst, dst, gathered, full_fp32_mask, static_cast<uint8_t>(repeat_count), binary_params);
            return;
        }
        GatherProb(gathered, src, indices, active_count);
        Add(dst, dst, gathered, active_count);
    }

    __aicore__ inline void LoadProbSlice(int64_t time, int64_t batch, int64_t slice_id, int64_t slice_length)
    {
        BeginLoadProbSlice(time, batch, slice_id, slice_length);
        EndLoadProbSlice(slice_length);
    }

    __aicore__ inline float GatherTargetProbs(int64_t time, int64_t batch, int64_t target_length)
    {
        Duplicate(max_, 0.0f, targetAlign_);
        PipeBarrier<PIPE_V>();
        VToS();
        float blank_prob = -INFINITY;
        for (int64_t slice_id = 0; slice_id < sliceCount_; ++slice_id) {
            const int64_t slice_start = slice_id * sliceLength_;
            const int64_t slice_length = slice_id == sliceCount_ - 1 ? sliceTail_ : sliceLength_;
            const int64_t slice_end = slice_start + slice_length;
            for (int64_t i = 0; i < target_length; ++i) {
                const int64_t label = static_cast<int64_t>(targets_.GetValue(i));
                const uint32_t byte_offset = (label >= slice_start && label < slice_end)
                                                 ? static_cast<uint32_t>((label - slice_start) * sizeof(TProb))
                                                 : 0U;
                gatherIndex_.SetValue(i, byte_offset);
            }
            if (slice_id == 0) {
                EndLoadProbSlice(slice_length);
            } else {
                LoadProbSlice(time, batch, slice_id, slice_length);
            }
            SToV();
            GatherProb(aux_, probSlice_, gatherIndex_, target_length);
            VToS();
            if (blank_ >= slice_start && blank_ < slice_end) {
                blank_prob = static_cast<float>(probSlice_.GetValue(blank_ - slice_start));
            }
            for (int64_t i = 0; i < target_length; ++i) {
                const int64_t label = static_cast<int64_t>(targets_.GetValue(i));
                if (label >= slice_start && label < slice_end) {
                    max_.SetValue(i, aux_.GetValue(i));
                }
            }
        }
        return blank_prob;
    }

    __aicore__ inline void BuildStateMetadata(int64_t target_length, int64_t state_count, int64_t state_align,
                                              bool exact_mode, int64_t first_target = 0,
                                              int64_t end_target = -1)
    {
        if (end_target < 0) {
            end_target = target_length;
        }
        const uint32_t sentinel_offset = static_cast<uint32_t>(state_count * sizeof(float));
        const int64_t metadata_count = exact_mode ? state_count : state_align;
        IndexProgression(transitionIndex_.ReinterpretCast<int32_t>(), -static_cast<int32_t>(sizeof(float)),
                                  static_cast<int32_t>(sizeof(float)), metadata_count);
        Duplicate(transitionIndex2_, sentinel_offset, metadata_count);
        if (sliceCount_ == 1) {
            Duplicate(gatherIndex_, static_cast<uint32_t>(blank_ * sizeof(TProb)), metadata_count);
        }
        VToS();
        transitionIndex_.SetValue(0, sentinel_offset);
        for (int64_t state = state_count; state < metadata_count; ++state) {
            transitionIndex_.SetValue(state, sentinel_offset);
        }
        int64_t previous_label = first_target > 0 ? static_cast<int64_t>(targets_.GetValue(first_target - 1)) : 0;
        for (int64_t target_id = first_target; target_id < end_target; ++target_id) {
            const int64_t state = 2 * target_id + 1;
            const int64_t label = static_cast<int64_t>(targets_.GetValue(target_id));
            if (sliceCount_ == 1) {
                gatherIndex_.SetValue(state, static_cast<uint32_t>(label * sizeof(TProb)));
            }
            if (target_id > 0 && label != previous_label) {
                transitionIndex2_.SetValue(state, static_cast<uint32_t>((state - 2) * sizeof(float)));
            }
            previous_label = label;
        }
        SToV();
    }

    __aicore__ inline void BuildReverseMetadata(int64_t target_length, int64_t state_count, int64_t state_align,
                                               int64_t first_target = 0, int64_t end_target = -1)
    {
        if (end_target < 0) {
            end_target = target_length;
        }
        const uint32_t sentinel_offset = static_cast<uint32_t>(state_count * sizeof(float));
        IndexProgression(transitionIndex_.ReinterpretCast<int32_t>(), static_cast<int32_t>(sizeof(float)),
                                  static_cast<int32_t>(sizeof(float)), state_align);
        Duplicate(transitionIndex2_, sentinel_offset, state_align);
        Duplicate(gatherIndex_, static_cast<uint32_t>(blank_ * sizeof(TProb)), state_align);
        VToS();
        for (int64_t state = state_count - 1; state < state_align; ++state) {
            transitionIndex_.SetValue(state, sentinel_offset);
        }
        int64_t label = first_target < target_length ?
            static_cast<int64_t>(targets_.GetValue(first_target)) : 0;
        for (int64_t target_id = first_target; target_id < end_target; ++target_id) {
            const int64_t state = 2 * target_id + 1;
            gatherIndex_.SetValue(state, static_cast<uint32_t>(label * sizeof(TProb)));
            if (target_id + 1 < target_length) {
                const int64_t next_label = static_cast<int64_t>(targets_.GetValue(target_id + 1));
                if (label != next_label) {
                    transitionIndex2_.SetValue(state, static_cast<uint32_t>((state + 2) * sizeof(float)));
                }
                label = next_label;
            }
        }
        SToV();
    }

    __aicore__ inline bool UseCompactPredecessors(int64_t count) const
    {
        return alphaAlign_ >= 2 * VECTOR_ALIGN && count > 0 && count < alphaAlign_ &&
               count % VECTOR_ALIGN == 0 && 2 * count / VECTOR_ALIGN <= 255;
    }

    __aicore__ inline void CompactPredecessorLogAdd(LocalTensor<float> a, LocalTensor<float> scratch,
                                                    LocalTensor<float> source,
                                                    LocalTensor<uint32_t> index1,
                                                    LocalTensor<uint32_t> index2, int64_t count)
    {
        // The predecessor planes occupy disjoint ranges of contiguous aux/max.
        LocalTensor<float> b = aux_;
        LocalTensor<float> c = aux_[count];
        Gather(b, source, index1, 0, count);
        Gather(c, source, index2, 0, count);
        PipeBarrier<PIPE_V>();
        constexpr uint64_t mask = VECTOR_ALIGN;
        const uint8_t repeats = static_cast<uint8_t>(count / VECTOR_ALIGN);
        const BinaryRepeatParams binary;
        const UnaryRepeatParams unary;
        Max<float, false>(scratch, a, b, mask, repeats, binary);
        PipeBarrier<PIPE_V>();
        Min<float, false>(b, a, b, mask, repeats, binary);
        PipeBarrier<PIPE_V>();
        Max<float, false>(a, scratch, c, mask, repeats, binary);
        PipeBarrier<PIPE_V>();
        Min<float, false>(c, scratch, c, mask, repeats, binary);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(b, b, a, mask, repeats, binary);
        Sub<float, false>(c, c, a, mask, repeats, binary);
        PipeBarrier<PIPE_V>();
        Exp<float, false>(b, b, mask, static_cast<uint8_t>(2 * repeats), unary);
        PipeBarrier<PIPE_V>();
        Add<float, false>(b, b, c, mask, repeats, binary);
        PipeBarrier<PIPE_V>();
        Adds<float, false>(b, b, 1.0f, mask, repeats, unary);
        PipeBarrier<PIPE_V>();
        Ln<float, false>(b, b, mask, repeats, unary);
        PipeBarrier<PIPE_V>();
        Add<float, false>(a, a, b, mask, repeats, binary);
        PipeBarrier<PIPE_V>();
    }

    template <bool STABLE>
    __aicore__ inline void LogAddThree(LocalTensor<float> a, LocalTensor<float> b, LocalTensor<float> c,
                                       LocalTensor<float> scratch, int64_t count, bool fused_planes = false,
                                       bool separate_planes = false)
    {
        const int64_t repeat_count = count / VECTOR_ALIGN;
        const bool use_normal_mask = count > 0 && count % VECTOR_ALIGN == 0 && repeat_count <= 255 &&
                                     (separate_planes || (count != alphaAlign_ && !fused_planes) ||
                                      3 * repeat_count <= 255);
        // The implicit exp(max-max)=1 term requires a finite maximum.
        // Stable replay retains all three exponentials for all-minus-infinity inputs.
        if (!STABLE && use_normal_mask && alphaAlign_ >= 256 && count < alphaAlign_) {
            constexpr uint64_t full_fp32_mask = VECTOR_ALIGN;
            const uint8_t repeats = static_cast<uint8_t>(repeat_count);
            const BinaryRepeatParams binary_params;
            const UnaryRepeatParams unary_params;
            Max<float, false>(scratch, a, b, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Min<float, false>(b, a, b, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Max<float, false>(a, scratch, c, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Min<float, false>(c, scratch, c, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            if constexpr (STABLE) {
                Maxs<float, false>(a, a, FLOAT_LOWEST, full_fp32_mask, repeats, unary_params);
                PipeBarrier<PIPE_V>();
            }
            Sub<float, false>(b, b, a, full_fp32_mask, repeats, binary_params);
            Sub<float, false>(c, c, a, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Exp<float, false>(b, b, full_fp32_mask, repeats, unary_params);
            Exp<float, false>(c, c, full_fp32_mask, repeats, unary_params);
            PipeBarrier<PIPE_V>();
            Add<float, false>(b, b, c, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Adds<float, false>(b, b, 1.0f, full_fp32_mask, repeats, unary_params);
            PipeBarrier<PIPE_V>();
            Ln<float, false>(b, b, full_fp32_mask, repeats, unary_params);
            PipeBarrier<PIPE_V>();
            Add<float, false>(a, a, b, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            return;
        }
        if (use_normal_mask) {
            constexpr uint64_t full_fp32_mask = VECTOR_ALIGN;
            const uint8_t repeats = static_cast<uint8_t>(repeat_count);
            const BinaryRepeatParams binary_params;
            const UnaryRepeatParams unary_params;
            Max<float, false>(scratch, a, b, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Max<float, false>(scratch, scratch, c, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            if constexpr (STABLE) {
                Maxs<float, false>(scratch, scratch, FLOAT_LOWEST, full_fp32_mask, repeats, unary_params);
                PipeBarrier<PIPE_V>();
            }
            if (!separate_planes && count == VECTOR_ALIGN && (alphaAlign_ == VECTOR_ALIGN || fused_planes)) {
                const BinaryRepeatParams plane_broadcast_params(1, 1, 1, DEFAULT_REPEAT_STRIDE,
                                                                 DEFAULT_REPEAT_STRIDE, 0);
                Sub<float, false>(a, a, scratch, full_fp32_mask, 3, plane_broadcast_params);
            } else if (!separate_planes && count == 2 * VECTOR_ALIGN && alphaAlign_ == 2 * VECTOR_ALIGN) {
                const BinaryRepeatParams plane_broadcast_params(1, 1, 1, 2 * DEFAULT_REPEAT_STRIDE,
                                                                 2 * DEFAULT_REPEAT_STRIDE, 0);
                Sub<float, false>(a, a, scratch, full_fp32_mask, 3, plane_broadcast_params);
                Sub<float, false>(a[VECTOR_ALIGN], a[VECTOR_ALIGN], scratch[VECTOR_ALIGN], full_fp32_mask, 3,
                                  plane_broadcast_params);
            } else {
                Sub<float, false>(a, a, scratch, full_fp32_mask, repeats, binary_params);
                Sub<float, false>(b, b, scratch, full_fp32_mask, repeats, binary_params);
                Sub<float, false>(c, c, scratch, full_fp32_mask, repeats, binary_params);
            }
            PipeBarrier<PIPE_V>();
            if (!separate_planes && (count == alphaAlign_ || fused_planes)) {
                Exp<float, false>(a, a, full_fp32_mask, static_cast<uint8_t>(3 * repeat_count), unary_params);
            } else {
                Exp<float, false>(a, a, full_fp32_mask, repeats, unary_params);
                Exp<float, false>(b, b, full_fp32_mask, repeats, unary_params);
                Exp<float, false>(c, c, full_fp32_mask, repeats, unary_params);
            }
            PipeBarrier<PIPE_V>();
            Add<float, false>(b, a, b, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Add<float, false>(c, b, c, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            Ln<float, false>(a, c, full_fp32_mask, repeats, unary_params);
            PipeBarrier<PIPE_V>();
            Add<float, false>(a, a, scratch, full_fp32_mask, repeats, binary_params);
            PipeBarrier<PIPE_V>();
            return;
        }

        Max(scratch, a, b, count);
        PipeBarrier<PIPE_V>();
        Max(scratch, scratch, c, count);
        PipeBarrier<PIPE_V>();
        if constexpr (STABLE) {
            Maxs(scratch, scratch, FLOAT_LOWEST, count);
            PipeBarrier<PIPE_V>();
        }
        Sub(a, a, scratch, count);
        Sub(b, b, scratch, count);
        Sub(c, c, scratch, count);
        PipeBarrier<PIPE_V>();
        if (!separate_planes && (count == alphaAlign_ || fused_planes)) {
            Exp(a, a, 3 * count);
        } else {
            Exp(a, a, count);
            Exp(b, b, count);
            Exp(c, c, count);
        }
        PipeBarrier<PIPE_V>();
        Add(b, a, b, count);
        PipeBarrier<PIPE_V>();
        Add(c, b, c, count);
        PipeBarrier<PIPE_V>();
        Log(a, c, count);
        PipeBarrier<PIPE_V>();
        Add(a, a, scratch, count);
        PipeBarrier<PIPE_V>();
    }

    template <bool STABLE>
    __aicore__ inline void LogAddTwo(LocalTensor<float> a, LocalTensor<float> b,
                                     LocalTensor<float> scratch, int64_t count)
    {
        Max(scratch, a, b, count);
        PipeBarrier<PIPE_V>();
        if constexpr (STABLE) {
            Maxs(scratch, scratch, FLOAT_LOWEST, count);
            PipeBarrier<PIPE_V>();
        }
        Sub(a, a, scratch, count);
        Sub(b, b, scratch, count);
        PipeBarrier<PIPE_V>();
        Exp(a, a, count);
        Exp(b, b, count);
        PipeBarrier<PIPE_V>();
        Add(b, a, b, count);
        PipeBarrier<PIPE_V>();
        Log(a, b, count);
        PipeBarrier<PIPE_V>();
        Add(a, a, scratch, count);
        PipeBarrier<PIPE_ALL>();
    }

    template <bool STABLE, bool TWO_WAY>
    __aicore__ inline void AdvanceAlpha(LocalTensor<float> alpha, LocalTensor<float> scratch,
                                        int64_t time, int64_t batch, int64_t target_length,
                                        int64_t active_count, bool exact_mode)
    {
        const int64_t vector_count = exact_mode ? active_count : AlignUp(active_count, VECTOR_ALIGN);
        if (sliceCount_ == 1 || target_length > 0) {
            const int64_t first_slice_length = sliceCount_ == 1 ? numClasses_ : sliceLength_;
            BeginLoadProbSlice(time, batch, 0, first_slice_length);
        }
        if constexpr (TWO_WAY) {
            Gather(aux_, alpha, transitionIndex_, 0, vector_count);
            PipeBarrier<PIPE_V>();
            LogAddTwo<STABLE>(alpha, aux_, scratch, vector_count);
        } else if (!exact_mode && vector_count == alphaAlign_ && active_count == 2 * target_length + 1) {
            Gather(aux_, alpha, transitionIndex_, 0, 2 * vector_count);
            PipeBarrier<PIPE_V>();
            LogAddThree<STABLE>(alpha, aux_, max_, scratch, vector_count);
        } else if (!STABLE && UseCompactPredecessors(vector_count)) {
            CompactPredecessorLogAdd(alpha, scratch, alpha, transitionIndex_, transitionIndex2_, vector_count);
        } else {
            Gather(aux_, alpha, transitionIndex_, 0, vector_count);
            Gather(max_, alpha, transitionIndex2_, 0, vector_count);
            PipeBarrier<PIPE_V>();
            LogAddThree<STABLE>(alpha, aux_, max_, scratch, vector_count);
        }

        if (sliceCount_ == 1) {
            EndLoadProbSlice(numClasses_);
            if constexpr (std::is_same<TProb, half>::value) {
                GatherHalfProbAndAdd(alpha, probSlice_, gatherIndex_, active_count, vector_count);
            } else {
                GatherFloatProbAndAddAligned(alpha, aux_, probSlice_, gatherIndex_, active_count, vector_count);
            }
        } else {
            const int64_t active_target_count = active_count / 2;
            const float blank_prob = target_length == 0 ? ReadProb(time, batch, blank_) :
                                                          GatherTargetProbs(time, batch, active_target_count);
            Duplicate(aux_, blank_prob, vector_count);
            PipeBarrier<PIPE_V>();
            VToS();
            for (int64_t target_id = 0; target_id < active_target_count; ++target_id) {
                aux_.SetValue(2 * target_id + 1, max_.GetValue(target_id));
            }
            SToV();
            Add(alpha, alpha, aux_, active_count);
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool STABLE, bool TWO_WAY>
    __aicore__ inline void AdvanceAlphaPingPong(LocalTensor<float> alpha, LocalTensor<float> scratch,
                                                int64_t time, int64_t batch, int64_t target_length,
                                                int64_t active_count, bool exact_mode)
    {
        const int64_t vector_count = exact_mode ? active_count : AlignUp(active_count, VECTOR_ALIGN);
        if constexpr (TWO_WAY) {
            Gather(aux_, alpha, transitionIndex_, 0, vector_count);
            PipeBarrier<PIPE_V>();
            LogAddTwo<STABLE>(alpha, aux_, scratch, vector_count);
        } else if (!exact_mode && vector_count == alphaAlign_ && active_count == 2 * target_length + 1) {
            Gather(aux_, alpha, transitionIndex_, 0, 2 * vector_count);
            PipeBarrier<PIPE_V>();
            LogAddThree<STABLE>(alpha, aux_, max_, scratch, vector_count);
        } else if (!STABLE && UseCompactPredecessors(vector_count)) {
            CompactPredecessorLogAdd(alpha, scratch, alpha, transitionIndex_, transitionIndex2_, vector_count);
        } else {
            Gather(aux_, alpha, transitionIndex_, 0, vector_count);
            Gather(max_, alpha, transitionIndex2_, 0, vector_count);
            PipeBarrier<PIPE_V>();
            LogAddThree<STABLE>(alpha, aux_, max_, scratch, vector_count);
        }

        EndLoadProbSlice(numClasses_);
        const int64_t current_slot = (time - 1) & 1;
        if (time + 1 < inputLength_) {
            const int64_t next_slot = current_slot ^ 1;
            BeginLoadProbSliceTo(time + 1, batch, 0, numClasses_, next_slot * probRowAlign_);
        }
        if constexpr (std::is_same<TProb, half>::value) {
            GatherHalfProbAndAdd(alpha, probSlice_[current_slot * probRowAlign_], gatherIndex_, active_count,
                                 vector_count);
        } else {
            GatherFloatProbAndAddAligned(alpha, aux_, probSlice_[current_slot * probRowAlign_], gatherIndex_,
                                         active_count, vector_count);
        }
        PipeBarrier<PIPE_V>();
    }

    template <bool STABLE, bool TWO_WAY>
    __aicore__ inline void AdvanceAlphaBand(LocalTensor<float> alpha, LocalTensor<float> scratch,
                                            int64_t batch, int64_t target_length, int64_t active_count,
                                            bool exact_mode, LocalTensor<TProb> prob_row, bool first_in_band,
                                            int64_t next_time, int64_t next_count, int64_t next_slot)
    {
        const int64_t vector_count = exact_mode ? active_count : AlignUp(active_count, VECTOR_ALIGN);
        if constexpr (TWO_WAY) {
            Gather(aux_, alpha, transitionIndex_, 0, vector_count);
            PipeBarrier<PIPE_V>();
            LogAddTwo<STABLE>(alpha, aux_, scratch, vector_count);
        } else if (!exact_mode && vector_count == alphaAlign_ && active_count == 2 * target_length + 1) {
            Gather(aux_, alpha, transitionIndex_, 0, 2 * vector_count);
            PipeBarrier<PIPE_V>();
            LogAddThree<STABLE>(alpha, aux_, max_, scratch, vector_count);
        } else if (!STABLE && UseCompactPredecessors(vector_count)) {
            CompactPredecessorLogAdd(alpha, scratch, alpha, transitionIndex_, transitionIndex2_, vector_count);
        } else {
            Gather(aux_, alpha, transitionIndex_, 0, vector_count);
            Gather(max_, alpha, transitionIndex2_, 0, vector_count);
            PipeBarrier<PIPE_V>();
            LogAddThree<STABLE>(alpha, aux_, max_, scratch, vector_count);
        }

        if (first_in_band) {
            EndLoadProbSlice(numClasses_);
            if (next_count > 0) {
                BeginLoadProbBand(next_time, batch, next_count, next_slot);
            }
        }
        if constexpr (std::is_same<TProb, half>::value) {
            GatherHalfProbAndAdd(alpha, prob_row, gatherIndex_, active_count, vector_count);
        } else {
            GatherFloatProbAndAddAligned(alpha, aux_, prob_row, gatherIndex_, active_count, vector_count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void UpdateForwardFrontier(int64_t& frontier, int64_t state_count)
    {
        if (frontier + 1 >= state_count) {
            return;
        }
        if ((frontier & 1) != 0 && frontier + 2 < state_count &&
            targets_.GetValue(frontier / 2) != targets_.GetValue(frontier / 2 + 1)) {
            frontier += 2;
        } else {
            frontier += 1;
        }
    }

    __aicore__ inline void ReduceAlphaMax(LocalTensor<float> source, int64_t count)
    {
        if (count > 0 && count % VECTOR_ALIGN == 0 && count <= VECTOR_ALIGN * VECTOR_ALIGN) {
            const int32_t repeats = static_cast<int32_t>(count / VECTOR_ALIGN);
            if (repeats == 1) {
                WholeReduceMax(max_, source, VECTOR_ALIGN, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            } else {
                WholeReduceMax(aux_, source, VECTOR_ALIGN, repeats, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                WholeReduceMax(max_, aux_, repeats, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            }
        } else {
            ReduceMax(max_, source, aux_, static_cast<uint32_t>(count), false);
        }
    }

    __aicore__ inline void ReduceAlphaSum(LocalTensor<float> source, int64_t count)
    {
        if (count > 0 && count % VECTOR_ALIGN == 0 && count <= VECTOR_ALIGN * VECTOR_ALIGN) {
            const int32_t repeats = static_cast<int32_t>(count / VECTOR_ALIGN);
            if (repeats == 1) {
                WholeReduceSum(max_, source, VECTOR_ALIGN, 1, 1, 1, 8);
            } else {
                WholeReduceSum(aux_, source, VECTOR_ALIGN, repeats, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(max_, aux_, repeats, 1, 1, 1, 8);
            }
        } else {
            ReduceSum<float, true>(max_, source, aux_, static_cast<int32_t>(count));
        }
    }

    __aicore__ inline void RecenterPairedAlpha(int64_t state_count, int64_t state_align,
                                               int64_t transition_steps, float& center_scale)
    {
        if constexpr (std::is_same<TProb, float>::value) {
            if (transition_steps % VECTOR_ALIGN != 0) {
                return;
            }
            float center = FLOAT_LOWEST;
            if (alphaAlign_ >= 8 * VECTOR_ALIGN) {
                VToS();
                const int64_t anchor_state = reverseCore_ ?
                                                         (state_count - 1 - transition_steps > 0 ?
                                                              state_count - 1 - transition_steps : 0) :
                                                         (transition_steps < state_count ?
                                                              transition_steps : state_count - 1);
                center = alphaA_.GetValue(anchor_state);
                if (!(center > FLOAT_LOWEST)) {
                    ReduceAlphaMax(alphaA_, state_align);
                    VToS();
                    center = max_.GetValue(0);
                }
            } else {
                ReduceAlphaMax(alphaA_, state_align);
                VToS();
                center = max_.GetValue(0);
            }
            if (center > FLOAT_LOWEST) {
                center_scale += center;
                Adds(alphaA_, alphaA_, -center, state_align);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void RestorePairedCenter(int64_t state_align, float center_scale)
    {
        if constexpr (std::is_same<TProb, float>::value) {
            if (center_scale != 0.0f) {
                Adds(alphaA_, alphaA_, center_scale, state_align);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void ComputeForwardMidpoint(int64_t batch, int64_t input_length, int64_t target_length,
                                                   int64_t midpoint)
    {
        inputLength_ = midpoint + 1;
        const int64_t state_count = 2 * target_length + 1;
        const int64_t state_align = AlignUp(state_count, VECTOR_ALIGN);
        LoadTargets(batch, target_length);
        BeginLoadInitialProbs(batch, target_length);
        BuildStateMetadata(target_length, state_count, state_align, false);
        Duplicate(alphaA_, FLOAT_LOWEST, state_align);
        PipeBarrier<PIPE_V>();
        VToS();
        EndLoadInitialProbs(target_length);

        int64_t frontier = 1;
        int64_t transition_steps = 0;
        float center_scale = 0.0f;
        if (probBandRows_ > 1) {
            int64_t band_start = 1;
            int64_t band_count = midpoint < probBandRows_ ? midpoint : probBandRows_;
            int64_t slot = 0;
            BeginLoadProbBand(band_start, batch, band_count, slot);
            while (band_start <= midpoint) {
                const int64_t next_start = band_start + band_count;
                const int64_t next_remaining = midpoint - next_start + 1;
                const int64_t next_count = next_remaining > 0 ?
                                               (next_remaining < probBandRows_ ? next_remaining : probBandRows_) : 0;
                const int64_t next_slot = slot ^ 1;
                const int64_t slot_offset = slot * probBandRows_ * probRowAlign_;
                for (int64_t row = 0; row < band_count; ++row) {
                    UpdateForwardFrontier(frontier, state_count);
                    AdvanceAlphaBand<false, false>(alphaA_, alphaB_, batch, target_length, frontier + 1, false,
                                                   probSlice_[slot_offset + row * probRowAlign_], row == 0,
                                                   next_start, next_count, next_slot);
                    ++transition_steps;
                    RecenterPairedAlpha(state_count, state_align, transition_steps, center_scale);
                }
                band_start = next_start;
                band_count = next_count;
                slot = next_slot;
            }
            RestorePairedCenter(state_align, center_scale);
            return;
        }

        BeginLoadProbSliceTo(1, batch, 0, numClasses_, 0);
        for (int64_t time = 1; time <= midpoint; ++time) {
            UpdateForwardFrontier(frontier, state_count);
            AdvanceAlphaPingPong<false, false>(alphaA_, alphaB_, time, batch, target_length, frontier + 1,
                                                false);
            ++transition_steps;
            RecenterPairedAlpha(state_count, state_align, transition_steps, center_scale);
        }
        RestorePairedCenter(state_align, center_scale);
    }

    __aicore__ inline int64_t ReverseVectorStart(int64_t state_count, int64_t transition_steps) const
    {
        int64_t semantic_start = state_count - 2 - 2 * transition_steps;
        if (semantic_start < 0) {
            semantic_start = 0;
        }
        return semantic_start / VECTOR_ALIGN * VECTOR_ALIGN;
    }

    __aicore__ inline int64_t ReverseLogAdd(int64_t state_count, int64_t state_align, int64_t transition_steps)
    {
        const int64_t vector_start = ReverseVectorStart(state_count, transition_steps);
        const int64_t vector_count = state_align - vector_start;
        if (UseCompactPredecessors(vector_count)) {
            CompactPredecessorLogAdd(alphaA_[vector_start], alphaB_[vector_start], alphaA_,
                                      transitionIndex_[vector_start], transitionIndex2_[vector_start], vector_count);
            return vector_start;
        }
        if (vector_start == 0 && vector_count == alphaAlign_) {
            Gather(aux_, alphaA_, transitionIndex_, 0, 2 * vector_count);
        } else {
            Gather(aux_[vector_start], alphaA_, transitionIndex_[vector_start], 0, vector_count);
            Gather(max_[vector_start], alphaA_, transitionIndex2_[vector_start], 0, vector_count);
        }
        PipeBarrier<PIPE_V>();
        LogAddThree<false>(alphaA_[vector_start], aux_[vector_start], max_[vector_start], alphaB_[vector_start],
                           vector_count);
        return vector_start;
    }

    __aicore__ inline void AddReverseEmission(LocalTensor<TProb> prob_row, int64_t state_count,
                                               int64_t state_align, int64_t vector_start)
    {
        const int64_t active_count = state_count - vector_start;
        const int64_t vector_count = state_align - vector_start;
        if constexpr (std::is_same<TProb, half>::value) {
            GatherHalfProbAndAdd(alphaA_[vector_start], prob_row, gatherIndex_[vector_start], active_count,
                                 vector_count);
        } else {
            GatherFloatProbAndAddAligned(alphaA_[vector_start], aux_[vector_start], prob_row,
                                         gatherIndex_[vector_start], active_count, vector_count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitializeReverse(LocalTensor<TProb> final_row, int64_t target_length,
                                              int64_t state_count, int64_t state_align)
    {
        Duplicate(alphaA_, FLOAT_LOWEST, state_align);
        PipeBarrier<PIPE_V>();
        GatherProb(aux_, final_row, gatherIndex_, state_count);
        VToS();
        alphaA_.SetValue(state_count - 2, aux_.GetValue(state_count - 2));
        alphaA_.SetValue(state_count - 1, aux_.GetValue(state_count - 1));
        SToV();
    }

    __aicore__ inline void ComputeBackwardSuffix(int64_t batch, int64_t input_length, int64_t target_length,
                                                  int64_t midpoint)
    {
        inputLength_ = input_length;
        const int64_t state_count = 2 * target_length + 1;
        const int64_t state_align = AlignUp(state_count, VECTOR_ALIGN);
        LoadTargets(batch, target_length);
        BuildReverseMetadata(target_length, state_count, state_align);
        int64_t transition_steps = 0;
        float center_scale = 0.0f;

        if (probBandRows_ > 1) {
            int64_t band_end = input_length;
            int64_t band_start = band_end - probBandRows_;
            if (band_start < midpoint + 1) {
                band_start = midpoint + 1;
            }
            int64_t band_count = band_end - band_start;
            int64_t slot = 0;
            BeginLoadProbBand(band_start, batch, band_count, slot);
            EndLoadProbSlice(numClasses_);
            int64_t slot_offset = slot * probBandRows_ * probRowAlign_;
            InitializeReverse(probSlice_[slot_offset + (band_count - 1) * probRowAlign_], target_length,
                              state_count, state_align);
            int64_t first_row = band_count - 2;

            while (true) {
                const int64_t previous_end = band_start;
                int64_t previous_start = previous_end - probBandRows_;
                if (previous_start < midpoint + 1) {
                    previous_start = midpoint + 1;
                }
                const int64_t previous_count = previous_end - previous_start;
                const int64_t previous_slot = slot ^ 1;
                if (previous_count > 0) {
                    BeginLoadProbBand(previous_start, batch, previous_count, previous_slot);
                }
                for (int64_t row = first_row; row >= 0; --row) {
                    ++transition_steps;
                    const int64_t vector_start = ReverseLogAdd(state_count, state_align, transition_steps);
                    AddReverseEmission(probSlice_[slot_offset + row * probRowAlign_], state_count, state_align,
                                       vector_start);
                    RecenterPairedAlpha(state_count, state_align, transition_steps, center_scale);
                }
                if (previous_count == 0) {
                    break;
                }
                EndLoadProbSlice(numClasses_);
                band_end = previous_end;
                band_start = previous_start;
                band_count = previous_count;
                slot = previous_slot;
                slot_offset = slot * probBandRows_ * probRowAlign_;
                first_row = band_count - 1;
            }
        } else {
            BeginLoadProbSliceTo(input_length - 1, batch, 0, numClasses_, 0);
            EndLoadProbSlice(numClasses_);
            InitializeReverse(probSlice_, target_length, state_count, state_align);
            if (input_length - 2 > midpoint) {
                BeginLoadProbSliceTo(input_length - 2, batch, 0, numClasses_, probRowAlign_);
            }
            for (int64_t time = input_length - 2; time > midpoint; --time) {
                ++transition_steps;
                const int64_t slot = (input_length - 1 - time) & 1;
                EndLoadProbSlice(numClasses_);
                if (time - 1 > midpoint) {
                    BeginLoadProbSliceTo(time - 1, batch, 0, numClasses_, (slot ^ 1) * probRowAlign_);
                }
                const int64_t vector_start = ReverseLogAdd(state_count, state_align, transition_steps);
                AddReverseEmission(probSlice_[slot * probRowAlign_], state_count, state_align, vector_start);
                RecenterPairedAlpha(state_count, state_align, transition_steps, center_scale);
            }
        }

        ++transition_steps;
        ReverseLogAdd(state_count, state_align, transition_steps);
        RecenterPairedAlpha(state_count, state_align, transition_steps, center_scale);
        RestorePairedCenter(state_align, center_scale);
    }

    __aicore__ inline float CombineMidpoint(int64_t batch, int64_t target_length)
    {
        const int64_t state_count = 2 * target_length + 1;
        const int64_t state_align = AlignUp(state_count, VECTOR_ALIGN);
        VToMte2();
        DataCopyExtParams copy_params{1, static_cast<uint32_t>(state_align * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad_params{false, 0, 0, 0};
        DataCopyPad(alphaB_, midpointGm_[batch * alphaAlign_], copy_params, pad_params);
        Mte2ToV();
        Add(alphaA_, alphaA_, alphaB_, state_align);
        PipeBarrier<PIPE_V>();
        ReduceAlphaMax(alphaA_, state_align);
        VToS();
        const float max_value = max_.GetValue(0);
        if (max_value <= FLOAT_LOWEST) {
            return zeroInfinity_ != 0 ? 0.0f : INFINITY;
        }
        Duplicate(aux_, max_value, state_align);
        PipeBarrier<PIPE_V>();
        Sub(alphaA_, alphaA_, aux_, state_align);
        PipeBarrier<PIPE_V>();
        Exp(alphaA_, alphaA_, state_align);
        PipeBarrier<PIPE_V>();
        ReduceAlphaSum(alphaA_, state_align);
        VToS();
        max_.SetValue(8, max_.GetValue(0));
        SToV();
        Log(max_[8], max_[8], 8);
        VToS();
        return -(max_.GetValue(8) + max_value);
    }

    __aicore__ inline void WriteMidpoint(int64_t batch, int64_t state_align)
    {
        VToMte3();
        DataCopyParams copy_params{1, static_cast<uint16_t>(state_align * sizeof(float)), 0, 0};
        DataCopyPad(midpointGm_[batch * alphaAlign_], alphaA_, copy_params);
    }

    __aicore__ inline int64_t StateTileOffset(int64_t direction, int64_t slot, int64_t batch) const
    {
        return ((direction * 2 + slot) * batchSize_ + batch) * alphaAlign_;
    }

    __aicore__ inline void PublishStateBand(int64_t slot)
    {
        const int64_t band_size = alphaAlign_ / stateWorkerCount_;
        const int64_t start = stateWorker_ * band_size;
        const int64_t offset = StateTileOffset(reverseCore_ ? 1 : 0, slot, firstBatch_);
        VToMte3();
        DataCopyParams copy_params{1, static_cast<uint16_t>(band_size * sizeof(float)), 0, 0};
        DataCopyPad(tileGm_[offset + start], alphaA_[start], copy_params);
    }

    __aicore__ inline float LoadStateHalo(int64_t slot, int64_t steps, int64_t& read_start,
                                          int64_t& read_end)
    {
        const int64_t band_size = alphaAlign_ / stateWorkerCount_;
        const int64_t band_start = stateWorker_ * band_size;
        const int64_t band_end = band_start + band_size;
        const int64_t raw_start = reverseCore_ ? band_start :
                                  (band_start > 2 * steps ? band_start - 2 * steps : 0);
        const int64_t raw_end = reverseCore_ ?
            (band_end + 2 * steps < alphaAlign_ ? band_end + 2 * steps : alphaAlign_) : band_end;
        read_start = raw_start / VECTOR_ALIGN * VECTOR_ALIGN;
        read_end = AlignUp(raw_end, VECTOR_ALIGN);
        if (read_end > alphaAlign_) {
            read_end = alphaAlign_;
        }
        Duplicate(alphaA_, FLOAT_LOWEST, alphaAlign_);
        PipeBarrier<PIPE_V>();
        VToMte2();
        DataCopyExtParams copy_params{1, static_cast<uint32_t>((read_end - read_start) * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad_params{false, 0, 0, 0};
        const int64_t offset = StateTileOffset(reverseCore_ ? 1 : 0, slot, firstBatch_);
        DataCopyPad(alphaA_[read_start], tileGm_[offset + read_start], copy_params, pad_params);
        Mte2ToV();
        ReduceAlphaMax(alphaA_[read_start], read_end - read_start);
        VToS();
        const float center = max_.GetValue(0);
        if (center > FLOAT_LOWEST) {
            Adds(alphaA_[read_start], alphaA_[read_start], -center, read_end - read_start);
            PipeBarrier<PIPE_V>();
        }
        return center;
    }

    __aicore__ inline void StateTileLogAdd(int64_t vector_start, int64_t vector_end)
    {
        const int64_t count = vector_end - vector_start;
        if (count > 0 && count % VECTOR_ALIGN == 0 && 2 * count <= alphaAlign_ &&
            2 * count / VECTOR_ALIGN <= 255) {
            // Pack both predecessor planes into the existing auxiliary arena.
            // Their independent exponentials then use one contiguous instruction.
            LocalTensor<float> a = alphaA_[vector_start];
            LocalTensor<float> b = aux_;
            LocalTensor<float> c = aux_[count];
            LocalTensor<float> scratch = alphaB_[vector_start];
            Gather(b, alphaA_, transitionIndex_[vector_start], 0, count);
            Gather(c, alphaA_, transitionIndex2_[vector_start], 0, count);
            PipeBarrier<PIPE_V>();
            constexpr uint64_t mask = VECTOR_ALIGN;
            const uint8_t repeats = static_cast<uint8_t>(count / VECTOR_ALIGN);
            const BinaryRepeatParams binary;
            const UnaryRepeatParams unary;
            Max<float, false>(scratch, a, b, mask, repeats, binary);
            PipeBarrier<PIPE_V>();
            Min<float, false>(b, a, b, mask, repeats, binary);
            PipeBarrier<PIPE_V>();
            Max<float, false>(a, scratch, c, mask, repeats, binary);
            PipeBarrier<PIPE_V>();
            Min<float, false>(c, scratch, c, mask, repeats, binary);
            PipeBarrier<PIPE_V>();
            Sub<float, false>(b, b, a, mask, repeats, binary);
            Sub<float, false>(c, c, a, mask, repeats, binary);
            PipeBarrier<PIPE_V>();
            Exp<float, false>(b, b, mask, static_cast<uint8_t>(2 * repeats), unary);
            PipeBarrier<PIPE_V>();
            Add<float, false>(b, b, c, mask, repeats, binary);
            PipeBarrier<PIPE_V>();
            Adds<float, false>(b, b, 1.0f, mask, repeats, unary);
            PipeBarrier<PIPE_V>();
            Ln<float, false>(b, b, mask, repeats, unary);
            PipeBarrier<PIPE_V>();
            Add<float, false>(a, a, b, mask, repeats, binary);
            PipeBarrier<PIPE_V>();
            return;
        }
        Gather(aux_[vector_start], alphaA_, transitionIndex_[vector_start], 0, count);
        Gather(max_[vector_start], alphaA_, transitionIndex2_[vector_start], 0, count);
        PipeBarrier<PIPE_V>();
        LogAddThree<false>(alphaA_[vector_start], aux_[vector_start], max_[vector_start],
                           alphaB_[vector_start], count);
    }

    __aicore__ inline void StateTileEmission(LocalTensor<TProb> prob_row,
                                             int64_t vector_start, int64_t vector_end)
    {
        const int64_t count = vector_end - vector_start;
        if constexpr (std::is_same<TProb, half>::value) {
            GatherHalfProbAndAdd(alphaA_[vector_start], prob_row, gatherIndex_[vector_start], count, count);
        } else {
            GatherFloatProbAndAddAligned(alphaA_[vector_start], aux_[vector_start], prob_row,
                                         gatherIndex_[vector_start], count, count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AdvanceStateTileStep(int64_t step, int64_t steps, int64_t step_base,
                                               int64_t state_count, int64_t band_start, int64_t band_end,
                                               LocalTensor<TProb> prob_row, bool add_emission)
    {
        const int64_t remaining = steps - step;
        int64_t vector_start = reverseCore_ ? band_start :
            ((band_start > 2 * remaining ? band_start - 2 * remaining : 0) / VECTOR_ALIGN * VECTOR_ALIGN);
        int64_t vector_end = reverseCore_ ?
            AlignUp((band_end + 2 * remaining < alphaAlign_ ? band_end + 2 * remaining : alphaAlign_),
                    VECTOR_ALIGN) : band_end;
        if (vector_end > alphaAlign_) {
            vector_end = alphaAlign_;
        }
        const int64_t global_step = step_base + step;
        if (reverseCore_) {
            const int64_t earliest_state = state_count - 2 - 2 * global_step;
            if (earliest_state > vector_start) {
                vector_start = earliest_state / VECTOR_ALIGN * VECTOR_ALIGN;
            }
        } else {
            const int64_t reachable_end = 2 * global_step + 2;
            if (reachable_end < vector_end) {
                vector_end = AlignUp(reachable_end, VECTOR_ALIGN);
            }
        }
        if (vector_start >= vector_end) {
            return;
        }
        StateTileLogAdd(vector_start, vector_end);
        if (add_emission) {
            StateTileEmission(prob_row, vector_start, vector_end);
        }
    }

    __aicore__ inline void ComputeStateTile(int64_t input_length, int64_t target_length, int64_t midpoint,
                                            int64_t tile_index, int64_t steps)
    {
        const int64_t source_slot = tile_index & 1;
        const int64_t destination_slot = source_slot ^ 1;
        const int64_t band_size = alphaAlign_ / stateWorkerCount_;
        const int64_t band_start = stateWorker_ * band_size;
        const int64_t band_end = band_start + band_size;
        int64_t read_start = 0;
        int64_t read_end = 0;
        const float center = LoadStateHalo(source_slot, steps, read_start, read_end);
        const int64_t step_base = tile_index * STATE_TILE_STEPS;
        const int64_t state_count = 2 * target_length + 1;

        if (probBandRows_ > 1) {
            int64_t band_step = 1;
            int64_t band_count = steps < probBandRows_ ? steps : probBandRows_;
            int64_t slot = 0;
            int64_t band_time = reverseCore_ ? input_length - 1 - step_base - band_count :
                                                    step_base + band_step;
            if (tile_index == 0) {
                BeginLoadProbBand(band_time, firstBatch_, band_count, slot);
                EndLoadProbSlice(numClasses_);
            }
            while (band_step <= steps) {
                const int64_t next_step = band_step + band_count;
                const int64_t next_remaining = steps - next_step + 1;
                const int64_t next_count = next_remaining > 0 ?
                                               (next_remaining < probBandRows_ ? next_remaining : probBandRows_) : 0;
                const int64_t next_slot = slot ^ 1;
                if (next_count > 0) {
                    const int64_t next_time = reverseCore_ ?
                        input_length - 1 - step_base - (next_step + next_count - 1) : step_base + next_step;
                    BeginLoadProbBand(next_time, firstBatch_, next_count, next_slot);
                }
                const int64_t slot_offset = slot * probBandRows_ * probRowAlign_;
                for (int64_t row = 0; row < band_count; ++row) {
                    const int64_t step = band_step + row;
                    const int64_t time = reverseCore_ ? input_length - 1 - step_base - step : step_base + step;
                    const bool add_emission = !reverseCore_ || time > midpoint;
                    const int64_t source_row = reverseCore_ ? band_count - 1 - row : row;
                    AdvanceStateTileStep(step, steps, step_base, state_count, band_start, band_end,
                                         probSlice_[slot_offset + source_row * probRowAlign_], add_emission);
                }
                if (next_count > 0) {
                    EndLoadProbSlice(numClasses_);
                }
                band_step = next_step;
                band_count = next_count;
                slot = next_slot;
            }
            // Queue the next tile's first probability band before publishing
            // this frontier. Its DMA can overlap center restoration and the
            // inter-core barrier. The next LoadStateHalo MTE2_V event also
            // completes this earlier transfer before any vector reads it.
            const int64_t total_steps = reverseCore_ ? input_length - 1 - midpoint : midpoint;
            const int64_t next_base = step_base + STATE_TILE_STEPS;
            if (next_base < total_steps) {
                const int64_t remaining_steps = total_steps - next_base;
                const int64_t next_steps = remaining_steps < STATE_TILE_STEPS ?
                                               remaining_steps : STATE_TILE_STEPS;
                const int64_t next_count = next_steps < probBandRows_ ? next_steps : probBandRows_;
                const int64_t next_time = reverseCore_ ? input_length - 1 - next_base - next_count :
                                                        next_base + 1;
                BeginLoadProbBand(next_time, firstBatch_, next_count, 0);
            }
        } else {
            const int64_t first_time = reverseCore_ ? input_length - 2 - step_base : step_base + 1;
            if (!reverseCore_ || first_time > midpoint) {
                BeginLoadProbSliceTo(first_time, firstBatch_, 0, numClasses_, 0);
            }
            for (int64_t step = 1; step <= steps; ++step) {
                const int64_t time = reverseCore_ ? input_length - 1 - step_base - step : step_base + step;
                const bool add_emission = !reverseCore_ || time > midpoint;
                const int64_t slot = (step - 1) & 1;
                if (add_emission) {
                    EndLoadProbSlice(numClasses_);
                    const int64_t next_time = reverseCore_ ? time - 1 : time + 1;
                    if (step < steps && (!reverseCore_ || next_time > midpoint)) {
                        BeginLoadProbSliceTo(next_time, firstBatch_, 0, numClasses_,
                                             (slot ^ 1) * probRowAlign_);
                    }
                }
                AdvanceStateTileStep(step, steps, step_base, state_count, band_start, band_end,
                                     probSlice_[slot * probRowAlign_], add_emission);
            }
        }
        if (center > FLOAT_LOWEST && center != 0.0f) {
            Adds(alphaA_[band_start], alphaA_[band_start], center, band_size);
            PipeBarrier<PIPE_V>();
        }
        PublishStateBand(destination_slot);
    }

    __aicore__ inline float CombineStateTiles(int64_t target_length,
                                              int64_t forward_slot, int64_t reverse_slot)
    {
        const int64_t state_count = 2 * target_length + 1;
        const int64_t state_align = AlignUp(state_count, VECTOR_ALIGN);
        VToMte2();
        DataCopyExtParams copy_params{1, static_cast<uint32_t>(state_align * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad_params{false, 0, 0, 0};
        DataCopyPad(alphaA_, tileGm_[StateTileOffset(0, forward_slot, firstBatch_)], copy_params, pad_params);
        DataCopyPad(alphaB_, tileGm_[StateTileOffset(1, reverse_slot, firstBatch_)], copy_params, pad_params);
        Mte2ToV();
        Add(alphaA_, alphaA_, alphaB_, state_align);
        PipeBarrier<PIPE_V>();
        ReduceAlphaMax(alphaA_, state_align);
        VToS();
        const float max_value = max_.GetValue(0);
        if (max_value <= FLOAT_LOWEST) {
            return zeroInfinity_ != 0 ? 0.0f : INFINITY;
        }
        Duplicate(aux_, max_value, state_align);
        PipeBarrier<PIPE_V>();
        Sub(alphaA_, alphaA_, aux_, state_align);
        PipeBarrier<PIPE_V>();
        Exp(alphaA_, alphaA_, state_align);
        PipeBarrier<PIPE_V>();
        ReduceAlphaSum(alphaA_, state_align);
        VToS();
        max_.SetValue(8, max_.GetValue(0));
        SToV();
        Log(max_[8], max_[8], 8);
        VToS();
        return -(max_.GetValue(8) + max_value);
    }

    __aicore__ inline void ProcessStateTiled()
    {
        const bool active = taskCount_ > 0;
        int64_t input_length = 0;
        int64_t target_length = 0;
        int64_t midpoint = 0;
        int64_t total_steps = 0;
        bool pair_runtime = false;
        float loss = 0.0f;
        if (active) {
            input_length = inputLengthsGm_.GetValue(firstBatch_);
            target_length = targetLengthsGm_.GetValue(firstBatch_);
            pair_runtime = input_length >= PAIR_MIN_TIME && input_length <= timeStep_ &&
                           target_length >= 2 && target_length <= maxTargetLength_;
            if (pair_runtime) {
                midpoint = (input_length - 1) / 2;
                total_steps = reverseCore_ ? input_length - 1 - midpoint : midpoint;
                const int64_t state_count = 2 * target_length + 1;
                const int64_t band_size = alphaAlign_ / stateWorkerCount_;
                const int64_t band_start = stateWorker_ * band_size;
                const int64_t band_end = band_start + band_size;
                const int64_t span_start = reverseCore_ ? band_start :
                    (band_start > 2 * STATE_TILE_STEPS ? band_start - 2 * STATE_TILE_STEPS : 0);
                const int64_t span_end = reverseCore_ ?
                    (band_end + 2 * STATE_TILE_STEPS < alphaAlign_ ?
                         band_end + 2 * STATE_TILE_STEPS : alphaAlign_) : band_end;
                const int64_t first_target = span_start / 2 < target_length ? span_start / 2 : target_length;
                const int64_t end_target = span_end / 2 < target_length ? span_end / 2 : target_length;
                LoadTargets(firstBatch_, target_length);
                if (reverseCore_) {
                    BuildReverseMetadata(target_length, state_count, alphaAlign_, first_target, end_target);
                    BeginLoadProbSliceTo(input_length - 1, firstBatch_, 0, numClasses_, 0);
                    EndLoadProbSlice(numClasses_);
                    InitializeReverse(probSlice_, target_length, state_count, alphaAlign_);
                } else {
                    BeginLoadInitialProbs(firstBatch_, target_length);
                    BuildStateMetadata(target_length, state_count, alphaAlign_, false,
                                       first_target, end_target);
                    Duplicate(alphaA_, FLOAT_LOWEST, alphaAlign_);
                    PipeBarrier<PIPE_V>();
                    VToS();
                    EndLoadInitialProbs(target_length);
                }
                PublishStateBand(0);
            } else if (!reverseCore_ && stateWorker_ == 0) {
                loss = ComputeBatchChecked(firstBatch_, input_length, target_length);
            }
        }
        SyncMte3Published<TILE_SYNC_FLAG>();

        const int64_t max_tiles = AlignUp(timeStep_ / 2, STATE_TILE_STEPS) / STATE_TILE_STEPS;
        for (int64_t tile = 0; tile < max_tiles; ++tile) {
            const int64_t step_base = tile * STATE_TILE_STEPS;
            if (active && pair_runtime && step_base < total_steps) {
                const int64_t remaining = total_steps - step_base;
                const int64_t steps = remaining < STATE_TILE_STEPS ? remaining : STATE_TILE_STEPS;
                ComputeStateTile(input_length, target_length, midpoint, tile, steps);
            }
            SyncMte3Published<TILE_SYNC_FLAG>();
        }

        if (active && !reverseCore_ && stateWorker_ == 0) {
            if (pair_runtime) {
                const int64_t forward_tiles = AlignUp(midpoint, STATE_TILE_STEPS) / STATE_TILE_STEPS;
                const int64_t reverse_steps = input_length - midpoint - 1;
                const int64_t reverse_tiles = AlignUp(reverse_steps, STATE_TILE_STEPS) / STATE_TILE_STEPS;
                loss = CombineStateTiles(target_length, forward_tiles & 1, reverse_tiles & 1);
                loss = RetryStableIfNaN(loss, firstBatch_, input_length, target_length);
            }
            if (reduction_ == REDUCTION_MEAN) {
                float divisor = target_length > 0 ? static_cast<float>(target_length) : 1.0f;
                if (batchSize_ > 1) {
                    divisor *= static_cast<float>(batchSize_);
                }
                loss /= divisor;
            }
            GlobalTensor<float> loss_dst = reduction_ == REDUCTION_NONE || batchSize_ == 1 ?
                                            outputGm_ : tempLossGm_;
            WriteOne(loss_dst, firstBatch_, loss);
        }
        if (reduction_ != REDUCTION_NONE && batchSize_ > 1) {
            SyncMte3Published<LOSS_SYNC_FLAG>();
            if (GetBlockIdx() == 0) {
                ReduceLosses();
            }
        }
    }

    __aicore__ inline void ProcessPaired()
    {
        const int64_t batch = firstBatch_;
        int64_t input_length = 0;
        int64_t target_length = 0;
        bool pair_runtime = false;
        float loss = 0.0f;
        if (taskCount_ > 0) {
            input_length = inputLengthsGm_.GetValue(batch);
            target_length = targetLengthsGm_.GetValue(batch);
            pair_runtime = input_length >= PAIR_MIN_TIME && input_length <= timeStep_ &&
                           target_length >= 2 && target_length <= maxTargetLength_;
            if (pair_runtime) {
                const int64_t midpoint = (input_length - 1) / 2;
                if (reverseCore_) {
                    ComputeBackwardSuffix(batch, input_length, target_length, midpoint);
                    WriteMidpoint(batch, AlignUp(2 * target_length + 1, VECTOR_ALIGN));
                } else {
                    ComputeForwardMidpoint(batch, input_length, target_length, midpoint);
                }
            } else if (!reverseCore_) {
                loss = ComputeBatchChecked(batch, input_length, target_length);
            }
        }

        SyncMte3Published<MIDPOINT_SYNC_FLAG>();
        if (taskCount_ > 0 && !reverseCore_) {
            if (pair_runtime) {
                loss = CombineMidpoint(batch, target_length);
                loss = RetryStableIfNaN(loss, batch, input_length, target_length);
            }
            if (reduction_ == REDUCTION_MEAN) {
                float divisor = target_length > 0 ? static_cast<float>(target_length) : 1.0f;
                if (batchSize_ > 1) {
                    divisor *= static_cast<float>(batchSize_);
                }
                loss /= divisor;
            }
            GlobalTensor<float> loss_dst = reduction_ == REDUCTION_NONE || batchSize_ == 1 ? outputGm_ : tempLossGm_;
            WriteOne(loss_dst, batch, loss);
        }

        if (reduction_ != REDUCTION_NONE && batchSize_ > 1) {
            SyncMte3Published<LOSS_SYNC_FLAG>();
            if (GetBlockIdx() == 0) {
                ReduceLosses();
            }
        }
    }

    __aicore__ inline int64_t AsymmetricReverseTaskCount(int64_t batch) const
    {
        const int64_t wide_batch_count = (tasksPerCore_ + 1) * tailCoreCount_;
        return batch < wide_batch_count ? tasksPerCore_ + 1 : tasksPerCore_;
    }

    __aicore__ inline int64_t AsymmetricMidpoint(int64_t input_length, int64_t reverse_task_count,
                                                bool fused_runtime) const
    {
        const int64_t nominal = reverse_task_count * (input_length - 1) / (reverse_task_count + 1);
        return fused_runtime ? nominal - (reverse_task_count - 1) * (input_length - 1) / 24 : nominal;
    }

    __aicore__ inline bool CanPairRuntime(int64_t input_length, int64_t target_length) const
    {
        return input_length >= VECTOR_ALIGN && input_length <= timeStep_ &&
               target_length >= 2 && target_length <= maxTargetLength_;
    }

    __aicore__ inline bool ForwardFusedGroupReady(int64_t batch, int64_t input_length,
                                                   int64_t target_length)
    {
        if (!fusedEligible_) {
            return false;
        }
        const int64_t wide_batch_count = (tasksPerCore_ + 1) * tailCoreCount_;
        const int64_t count = batch < wide_batch_count ? tasksPerCore_ + 1 : tasksPerCore_;
        if (count <= 1) {
            return false;
        }
        const int64_t first = batch < wide_batch_count ?
                                  batch / count * count :
                                  wide_batch_count + (batch - wide_batch_count) / count * count;
        for (int64_t task = 0; task < count; ++task) {
            const int64_t peer = first + task;
            if (peer == batch) {
                continue;
            }
            if (!CanPairRuntime(inputLengthsGm_.GetValue(peer),
                                targetLengthsGm_.GetValue(peer))) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void BuildFusedReverseTaskMetadata(int64_t task, int64_t target_length,
                                                         int64_t prob_offset, int64_t batch)
    {
        const int64_t state_offset = task * alphaAlign_;
        const int64_t state_count = 2 * target_length + 1;
        const uint32_t sentinel = static_cast<uint32_t>((state_offset + state_count) * sizeof(float));
        LoadTargets(batch, target_length);
        IndexProgression(fusedTransitionIndex_[state_offset].ReinterpretCast<int32_t>(),
                                  static_cast<int32_t>((state_offset + 1) * sizeof(float)),
                                  static_cast<int32_t>(sizeof(float)), alphaAlign_);
        Duplicate(fusedTransitionIndex2_[state_offset], sentinel, alphaAlign_);
        Duplicate(fusedGatherIndex_[state_offset],
                  static_cast<uint32_t>((prob_offset + blank_) * sizeof(TProb)), alphaAlign_);
        VToS();
        for (int64_t state = state_count - 1; state < alphaAlign_; ++state) {
            fusedTransitionIndex_.SetValue(state_offset + state, sentinel);
        }
        int64_t label = target_length > 0 ? static_cast<int64_t>(targets_.GetValue(0)) : 0;
        for (int64_t target_id = 0; target_id < target_length; ++target_id) {
            const int64_t state = 2 * target_id + 1;
            fusedGatherIndex_.SetValue(state_offset + state,
                static_cast<uint32_t>((prob_offset + label) * sizeof(TProb)));
            if (target_id + 1 < target_length) {
                const int64_t next_label = static_cast<int64_t>(targets_.GetValue(target_id + 1));
                if (label != next_label) {
                    fusedTransitionIndex2_.SetValue(state_offset + state,
                        static_cast<uint32_t>((state_offset + state + 2) * sizeof(float)));
                }
                label = next_label;
            }
        }
        SToV();
    }

    __aicore__ inline void BuildFusedReverseTaskMetadata(int64_t task, int64_t target_length,
                                                         int64_t prob_offset)
    {
        BuildFusedReverseTaskMetadata(task, target_length, prob_offset, firstBatch_ + task);
    }

    __aicore__ inline void BuildFusedReverseMetadata(int64_t target_length)
    {
        for (int64_t task = 0; task < taskCount_; ++task) {
            BuildFusedReverseTaskMetadata(task, target_length, task * numClasses_);
        }
    }

    __aicore__ inline void BeginLoadFusedProbRow(int64_t time, int64_t slot)
    {
        VToMte2();
        const int64_t offset = (time * batchSize_ + firstBatch_) * numClasses_;
        const uint32_t row_bytes = static_cast<uint32_t>(taskCount_ * numClasses_ * sizeof(TProb));
        DataCopyExtParams copy_params{1, row_bytes, 0, 0, 0};
        DataCopyPadExtParams<TProb> pad_params{false, 0, 0, 0};
        DataCopyPad(fusedProbSlice_[slot * fusedProbSpan_], logProbsGm_[offset], copy_params, pad_params);
    }

    __aicore__ inline void FusedReverseLogAdd(int64_t state_span)
    {
        if (state_span == fusedStateSpan_) {
            Gather(fusedAux_, fusedAlphaA_, fusedTransitionIndex_, 0, 2 * state_span);
        } else {
            Gather(fusedAux_, fusedAlphaA_, fusedTransitionIndex_, 0, state_span);
            Gather(fusedMax_, fusedAlphaA_, fusedTransitionIndex2_, 0, state_span);
        }
        PipeBarrier<PIPE_V>();
        LogAddThree<false>(fusedAlphaA_, fusedAux_, fusedMax_, fusedAlphaB_, state_span,
                           state_span == fusedStateSpan_, state_span != fusedStateSpan_);
    }

    __aicore__ inline void FusedReverseLogAdd()
    {
        FusedReverseLogAdd(fusedStateSpan_);
    }

    __aicore__ inline void AddFusedReverseEmission(int64_t slot, int64_t state_span)
    {
        const LocalTensor<TProb> row = fusedProbSlice_[slot * fusedProbSpan_];
        if constexpr (std::is_same<TProb, half>::value) {
            LocalTensor<TProb> gathered = fusedAlphaB_.ReinterpretCast<TProb>();
            Gather(gathered, row, fusedGatherIndex_, 0, state_span);
            PipeBarrier<PIPE_V>();
            constexpr uint64_t full_fp32_mask = VECTOR_ALIGN;
            const uint8_t repeats = static_cast<uint8_t>(state_span / VECTOR_ALIGN);
            const UnaryRepeatParams axpy_params(1, 1, DEFAULT_REPEAT_STRIDE, HALF_DEFAULT_REPEAT_STRIDE);
            if (state_span % (2 * VECTOR_ALIGN) == VECTOR_ALIGN) {
                Axpy<float, TProb, false>(fusedAlphaA_, gathered, static_cast<TProb>(1.0f), full_fp32_mask,
                                          repeats, axpy_params);
            } else {
                Axpy<float, TProb, true>(fusedAlphaA_, gathered, static_cast<TProb>(1.0f), full_fp32_mask,
                                         repeats, axpy_params);
            }
        } else {
            Gather(fusedAlphaB_, row, fusedGatherIndex_, 0, state_span);
            PipeBarrier<PIPE_V>();
            Add(fusedAlphaA_, fusedAlphaA_, fusedAlphaB_, state_span);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AddFusedReverseEmission(int64_t slot)
    {
        AddFusedReverseEmission(slot, fusedStateSpan_);
    }

    __aicore__ inline bool CanFuseReverseRuntime(int64_t& input_length, int64_t& target_length)
    {
        if (!fusedReverse_) {
            return false;
        }
        input_length = inputLengthsGm_.GetValue(firstBatch_);
        target_length = targetLengthsGm_.GetValue(firstBatch_);
        if (!CanPairRuntime(input_length, target_length)) {
            return false;
        }
        for (int64_t task = 1; task < taskCount_; ++task) {
            const int64_t batch = firstBatch_ + task;
            if (inputLengthsGm_.GetValue(batch) != input_length ||
                targetLengthsGm_.GetValue(batch) != target_length) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline bool CanFuseRaggedRuntime(int64_t input_lengths[4], int64_t target_lengths[4])
    {
        if (!fusedReverse_) {
            return false;
        }
        for (int64_t task = 0; task < taskCount_; ++task) {
            const int64_t batch = firstBatch_ + task;
            input_lengths[task] = inputLengthsGm_.GetValue(batch);
            target_lengths[task] = targetLengthsGm_.GetValue(batch);
            if (!CanPairRuntime(input_lengths[task], target_lengths[task])) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void BeginLoadFusedRaggedProbRow(const int64_t ordered_batches[4],
                                                        const int64_t input_lengths[4],
                                                        const int64_t reverse_steps[4],
                                                        int64_t step, int64_t slot)
    {
        VToMte2();
        const uint32_t row_bytes = static_cast<uint32_t>(numClasses_ * sizeof(TProb));
        DataCopyExtParams copy_params{1, row_bytes, 0, 0, 0};
        DataCopyPadExtParams<TProb> pad_params{false, 0, 0, 0};
        for (int64_t task = 0; task < taskCount_; ++task) {
            if (step < reverse_steps[task]) {
                const int64_t time = input_lengths[task] - 1 - step;
                const int64_t offset = (time * batchSize_ + ordered_batches[task]) * numClasses_;
                DataCopyPad(fusedProbSlice_[slot * fusedProbSpan_ + task * probRowAlign_],
                            logProbsGm_[offset], copy_params, pad_params);
            }
        }
    }

    __aicore__ inline void ComputeFusedBackwardRagged(const int64_t input_lengths[4],
                                                       const int64_t target_lengths[4])
    {
        int64_t ordered_batches[4] = {0, 0, 0, 0};
        int64_t ordered_input_lengths[4] = {0, 0, 0, 0};
        int64_t ordered_target_lengths[4] = {0, 0, 0, 0};
        int64_t reverse_steps[4] = {0, 0, 0, 0};
        int64_t max_steps = 0;
        for (int64_t task = 0; task < taskCount_; ++task) {
            const int64_t midpoint = AsymmetricMidpoint(input_lengths[task], taskCount_, true);
            const int64_t steps = input_lengths[task] - midpoint - 1;
            int64_t insert = task;
            while (insert > 0 && reverse_steps[insert - 1] < steps) {
                ordered_batches[insert] = ordered_batches[insert - 1];
                ordered_input_lengths[insert] = ordered_input_lengths[insert - 1];
                ordered_target_lengths[insert] = ordered_target_lengths[insert - 1];
                reverse_steps[insert] = reverse_steps[insert - 1];
                --insert;
            }
            ordered_batches[insert] = firstBatch_ + task;
            ordered_input_lengths[insert] = input_lengths[task];
            ordered_target_lengths[insert] = target_lengths[task];
            reverse_steps[insert] = steps;
            max_steps = max_steps > steps ? max_steps : steps;
        }
        for (int64_t task = 0; task < taskCount_; ++task) {
            BuildFusedReverseTaskMetadata(task, ordered_target_lengths[task],
                                          task * probRowAlign_, ordered_batches[task]);
        }
        Duplicate(fusedAlphaA_, FLOAT_LOWEST, fusedStateSpan_);
        PipeBarrier<PIPE_V>();
        VToS();
        BeginLoadFusedRaggedProbRow(ordered_batches, ordered_input_lengths, reverse_steps, 0, 0);
        Mte2ToS();
        for (int64_t task = 0; task < taskCount_; ++task) {
            const int64_t state_offset = task * alphaAlign_;
            const int64_t state_count = 2 * ordered_target_lengths[task] + 1;
            const int64_t prob_offset = task * probRowAlign_;
            const int64_t label = static_cast<int64_t>(
                targetsGm_.GetValue(ordered_batches[task] * targetStride_ + ordered_target_lengths[task] - 1));
            fusedAlphaA_.SetValue(state_offset + state_count - 2,
                                  static_cast<float>(fusedProbSlice_.GetValue(prob_offset + label)));
            fusedAlphaA_.SetValue(state_offset + state_count - 1,
                                  static_cast<float>(fusedProbSlice_.GetValue(prob_offset + blank_)));
        }
        SToV();
        int64_t active_task_count = taskCount_;
        for (int64_t step = 1; step <= max_steps; ++step) {
            while (active_task_count > 0 && step > reverse_steps[active_task_count - 1]) {
                --active_task_count;
            }
            const int64_t active_span = active_task_count * alphaAlign_;
            const int64_t slot = step & 1;
            if (step < max_steps) {
                BeginLoadFusedRaggedProbRow(ordered_batches, ordered_input_lengths, reverse_steps, step, slot);
            }
            FusedReverseLogAdd(active_span);
            bool published = false;
            for (int64_t task = 0; task < taskCount_; ++task) {
                if (step == reverse_steps[task]) {
                    if (!published) {
                        VToMte3();
                        published = true;
                    }
                    DataCopyParams copy_params{1, static_cast<uint16_t>(alphaAlign_ * sizeof(float)), 0, 0};
                    DataCopyPad(midpointGm_[ordered_batches[task] * alphaAlign_],
                                fusedAlphaA_[task * alphaAlign_], copy_params);
                }
            }
            if (published) {
                Mte3ToV();
            }
            if (step < max_steps) {
                Mte2ToV();
                AddFusedReverseEmission(slot, active_span);
            }
        }
    }

    __aicore__ inline void ComputeFusedBackwardSuffix(int64_t input_length, int64_t target_length)
    {
        const int64_t state_count = 2 * target_length + 1;
        const int64_t midpoint = AsymmetricMidpoint(input_length, taskCount_, true);
        BuildFusedReverseMetadata(target_length);
        Duplicate(fusedAlphaA_, FLOAT_LOWEST, fusedStateSpan_);
        PipeBarrier<PIPE_V>();
        VToS();
        BeginLoadFusedProbRow(input_length - 1, 0);
        Mte2ToS();
        for (int64_t task = 0; task < taskCount_; ++task) {
            const int64_t state_offset = task * alphaAlign_;
            const int64_t prob_offset = task * numClasses_;
            const int64_t label = static_cast<int64_t>(
                targetsGm_.GetValue((firstBatch_ + task) * targetStride_ + target_length - 1));
            fusedAlphaA_.SetValue(state_offset + state_count - 2,
                                  static_cast<float>(fusedProbSlice_.GetValue(prob_offset + label)));
            fusedAlphaA_.SetValue(state_offset + state_count - 1,
                                  static_cast<float>(fusedProbSlice_.GetValue(prob_offset + blank_)));
        }
        SToV();
        if (input_length - 2 > midpoint) {
            BeginLoadFusedProbRow(input_length - 2, 1);
        }
        for (int64_t time = input_length - 2; time > midpoint; --time) {
            const int64_t slot = (input_length - 1 - time) & 1;
            Mte2ToV();
            if (time - 1 > midpoint) {
                BeginLoadFusedProbRow(time - 1, slot ^ 1);
            }
            FusedReverseLogAdd();
            AddFusedReverseEmission(slot);
        }
        FusedReverseLogAdd();
        VToMte3();
        DataCopyParams copy_params{1, static_cast<uint16_t>(fusedStateSpan_ * sizeof(float)), 0, 0};
        DataCopyPad(midpointGm_[firstBatch_ * alphaAlign_], fusedAlphaA_, copy_params);
    }

    __aicore__ inline void ProcessAsymmetricPaired()
    {
        float loss = 0.0f;
        bool pair_runtime = false;
        int64_t forward_batch = firstBatch_;
        int64_t forward_target_length = 0;

        if (reverseCore_) {
            int64_t fused_input_length = 0;
            int64_t fused_target_length = 0;
            if (CanFuseReverseRuntime(fused_input_length, fused_target_length)) {
                ComputeFusedBackwardSuffix(fused_input_length, fused_target_length);
            } else {
                int64_t input_lengths[4] = {0, 0, 0, 0};
                int64_t target_lengths[4] = {0, 0, 0, 0};
                if (CanFuseRaggedRuntime(input_lengths, target_lengths)) {
                    ComputeFusedBackwardRagged(input_lengths, target_lengths);
                } else {
                for (int64_t task = 0; task < taskCount_; ++task) {
                    const int64_t batch = firstBatch_ + task;
                    const int64_t input_length = inputLengthsGm_.GetValue(batch);
                    const int64_t target_length = targetLengthsGm_.GetValue(batch);
                    if (CanPairRuntime(input_length, target_length)) {
                        const int64_t midpoint = AsymmetricMidpoint(input_length, taskCount_, false);
                        ComputeBackwardSuffix(batch, input_length, target_length, midpoint);
                        WriteMidpoint(batch, AlignUp(2 * target_length + 1, VECTOR_ALIGN));
                        if (task + 1 < taskCount_) {
                            Mte3ToV();
                        }
                    }
                }
                }
            }
        } else {
            const int64_t input_length = inputLengthsGm_.GetValue(forward_batch);
            forward_target_length = targetLengthsGm_.GetValue(forward_batch);
            pair_runtime = CanPairRuntime(input_length, forward_target_length);
            if (pair_runtime) {
                const int64_t reverse_task_count = AsymmetricReverseTaskCount(forward_batch);
                const bool fused_runtime = ForwardFusedGroupReady(forward_batch, input_length,
                                                                    forward_target_length);
                const int64_t midpoint = AsymmetricMidpoint(input_length, reverse_task_count, fused_runtime);
                ComputeForwardMidpoint(forward_batch, input_length, forward_target_length, midpoint);
            } else {
                loss = ComputeBatchChecked(forward_batch, input_length, forward_target_length);
            }
        }

        SyncMte3Published<MIDPOINT_SYNC_FLAG>();
        if (!reverseCore_) {
            if (pair_runtime) {
                loss = CombineMidpoint(forward_batch, forward_target_length);
                const int64_t input_length = inputLengthsGm_.GetValue(forward_batch);
                loss = RetryStableIfNaN(loss, forward_batch, input_length, forward_target_length);
            }
            if (reduction_ == REDUCTION_MEAN) {
                float divisor = forward_target_length > 0 ? static_cast<float>(forward_target_length) : 1.0f;
                if (batchSize_ > 1) {
                    divisor *= static_cast<float>(batchSize_);
                }
                loss /= divisor;
            }
            GlobalTensor<float> loss_dst = reduction_ == REDUCTION_NONE || batchSize_ == 1 ? outputGm_ : tempLossGm_;
            WriteOne(loss_dst, forward_batch, loss);
        }

        if (reduction_ != REDUCTION_NONE && batchSize_ > 1) {
            SyncMte3Published<LOSS_SYNC_FLAG>();
            if (GetBlockIdx() == 0) {
                ReduceLosses();
            }
        }
    }

    template <bool STABLE>
    __aicore__ inline float FinalLoss(LocalTensor<float> alpha, int64_t target_length, bool need_vector_sync)
    {
        if (need_vector_sync) {
            VToS();
        }
        if (target_length == 0) {
            const float log_likelihood = alpha.GetValue(0);
            const bool impossible = STABLE ? log_likelihood == -INFINITY : log_likelihood <= FLOAT_LOWEST;
            return zeroInfinity_ != 0 && impossible ? 0.0f : -log_likelihood;
        }
        const float l1 = alpha.GetValue(2 * target_length);
        const float l2 = alpha.GetValue(2 * target_length - 1);
        float max_value = l1 > l2 ? l1 : l2;
        if (STABLE ? max_value == -INFINITY : max_value <= FLOAT_LOWEST) {
            return zeroInfinity_ != 0 ? 0.0f : INFINITY;
        }
        max_.SetValue(0, l1 - max_value);
        max_.SetValue(8, l2 - max_value);
        SToV();
        Exp(max_, max_, 16);
        PipeBarrier<PIPE_V>();
        Add(max_, max_, max_[8], 8);
        PipeBarrier<PIPE_V>();
        Log(max_[8], max_, 8);
        PipeBarrier<PIPE_V>();
        VToS();
        const float log_likelihood = max_.GetValue(8) + max_value;
        const bool impossible = STABLE ? log_likelihood == -INFINITY : log_likelihood <= FLOAT_LOWEST;
        return zeroInfinity_ != 0 && impossible ? 0.0f : -log_likelihood;
    }

    template <bool STABLE>
    __aicore__ inline float ComputeBatch(int64_t batch, int64_t input_length, int64_t target_length)
    {
        inputLength_ = input_length;
        if (input_length < 0 || input_length > timeStep_ || target_length < 0 ||
            target_length > maxTargetLength_) {
            return zeroInfinity_ != 0 ? 0.0f : INFINITY;
        }
        if (input_length == 0) {
            const float log_likelihood = target_length == 0 ? 0.0f : -INFINITY;
            return zeroInfinity_ != 0 && log_likelihood == -INFINITY ? 0.0f : -log_likelihood;
        }

        LoadTargets(batch, target_length);
        BeginLoadInitialProbs(batch, target_length);
        if (target_length == 0) {
            Mte2ToS();
            float log_likelihood = static_cast<float>(probScalar_.GetValue(0));
            for (int64_t time = 1; time < input_length; ++time) {
                log_likelihood += ReadProb(time, batch, blank_);
            }
            return zeroInfinity_ != 0 && log_likelihood == -INFINITY ? 0.0f : -log_likelihood;
        }
        if (input_length <= 2 * target_length - 1) {
            int64_t repeat_count = 0;
            for (int64_t target_id = 1; target_id < target_length; ++target_id) {
                repeat_count += targets_.GetValue(target_id) == targets_.GetValue(target_id - 1) ? 1 : 0;
            }
            const int64_t min_input_length = target_length + repeat_count;
            if (input_length <= min_input_length) {
                if (input_length < min_input_length) {
                    Mte2ToS();
                    return zeroInfinity_ != 0 ? 0.0f : INFINITY;
                }
                constexpr int64_t second_slot = BLOCK_BYTES / sizeof(TProb);
                if (input_length == 2 && target_length == 2 && repeat_count == 0) {
                    const int64_t label = static_cast<int64_t>(targets_.GetValue(1));
                    const int64_t offset = (batchSize_ + batch) * numClasses_ + label;
                    DataCopyParams copy_params{1, static_cast<uint16_t>(sizeof(TProb)), 0, 0};
                    DataCopyPadParams pad_params{false, 0, 0, 0};
                    DataCopyPad(probScalar_, logProbsGm_[offset], copy_params, pad_params);
                    Mte2ToS();
                    const float log_likelihood = static_cast<float>(probScalar_.GetValue(second_slot)) +
                                                 static_cast<float>(probScalar_.GetValue(0));
                    return zeroInfinity_ != 0 && log_likelihood == -INFINITY ? 0.0f : -log_likelihood;
                }
                Mte2ToS();
                float log_likelihood = static_cast<float>(probScalar_.GetValue(second_slot));
                int64_t time = 1;
                for (int64_t target_id = 1; target_id < target_length; ++target_id) {
                    const int64_t label = static_cast<int64_t>(targets_.GetValue(target_id));
                    if (label == static_cast<int64_t>(targets_.GetValue(target_id - 1))) {
                        log_likelihood += ReadProb(time++, batch, blank_);
                    }
                    log_likelihood += ReadProb(time++, batch, label);
                }
                return zeroInfinity_ != 0 && log_likelihood == -INFINITY ? 0.0f : -log_likelihood;
            }
        }
        const int64_t state_count = 2 * target_length + 1;
        const int64_t state_align = AlignUp(state_count, VECTOR_ALIGN);
        const bool exact_mode = input_length <= 5 && state_count < VECTOR_ALIGN;
        if (input_length > 1) {
            BuildStateMetadata(target_length, state_count, state_align, exact_mode);
            Duplicate(alphaA_, STABLE ? -INFINITY : FLOAT_LOWEST, state_align);
            PipeBarrier<PIPE_V>();
            VToS();
        }
        if (input_length == 1) {
            Mte2ToS();
            constexpr int64_t second_slot = BLOCK_BYTES / sizeof(TProb);
            const float log_likelihood = static_cast<float>(probScalar_.GetValue(second_slot));
            return zeroInfinity_ != 0 && log_likelihood == -INFINITY ? 0.0f : -log_likelihood;
        }
        EndLoadInitialProbs(target_length);
        const bool use_prob_band = probBandRows_ > 1 && input_length > probBandRows_ + 1;
        if (use_prob_band) {
            BeginLoadProbBand(1, batch, probBandRows_, 0);
        } else if (probPingPong_ != 0 && input_length > 2) {
            BeginLoadProbSliceTo(1, batch, 0, numClasses_, 0);
        }

        if (target_length == 1) {
            if (use_prob_band) {
                int64_t band_start = 1;
                int64_t band_count = probBandRows_;
                int64_t slot = 0;
                while (band_start < input_length) {
                    const int64_t next_start = band_start + band_count;
                    const int64_t next_remaining = input_length - next_start;
                    const int64_t next_count = next_remaining > 0 ?
                                                   (next_remaining < probBandRows_ ? next_remaining : probBandRows_) : 0;
                    const int64_t next_slot = slot ^ 1;
                    const int64_t slot_offset = slot * probBandRows_ * probRowAlign_;
                    for (int64_t row = 0; row < band_count; ++row) {
                        AdvanceAlphaBand<STABLE, true>(alphaA_, alphaB_, batch, target_length, 3, exact_mode,
                                               probSlice_[slot_offset + row * probRowAlign_], row == 0,
                                               next_start, next_count, next_slot);
                    }
                    band_start = next_start;
                    band_count = next_count;
                    slot = next_slot;
                }
            } else {
                for (int64_t time = 1; time < input_length; ++time) {
                    if (probPingPong_ != 0 && input_length > 2) {
                        AdvanceAlphaPingPong<STABLE, true>(alphaA_, alphaB_, time, batch, target_length, 3,
                                                          exact_mode);
                    } else {
                        AdvanceAlpha<STABLE, true>(alphaA_, alphaB_, time, batch, target_length, 3, exact_mode);
                    }
                }
            }
        } else {
            int64_t frontier = 1;
            if (use_prob_band) {
                int64_t band_start = 1;
                int64_t band_count = probBandRows_;
                int64_t slot = 0;
                while (band_start < input_length) {
                    const int64_t next_start = band_start + band_count;
                    const int64_t next_remaining = input_length - next_start;
                    const int64_t next_count = next_remaining > 0 ?
                                                   (next_remaining < probBandRows_ ? next_remaining : probBandRows_) : 0;
                    const int64_t next_slot = slot ^ 1;
                    const int64_t slot_offset = slot * probBandRows_ * probRowAlign_;
                    for (int64_t row = 0; row < band_count; ++row) {
                        if (frontier + 1 < state_count) {
                            if ((frontier & 1) != 0 && frontier + 2 < state_count &&
                                targets_.GetValue(frontier / 2) != targets_.GetValue(frontier / 2 + 1)) {
                                frontier += 2;
                            } else {
                                frontier += 1;
                            }
                        }
                        AdvanceAlphaBand<STABLE, false>(alphaA_, alphaB_, batch, target_length, frontier + 1,
                                                        exact_mode,
                                                probSlice_[slot_offset + row * probRowAlign_], row == 0,
                                                next_start, next_count, next_slot);
                    }
                    band_start = next_start;
                    band_count = next_count;
                    slot = next_slot;
                }
            } else {
                for (int64_t time = 1; time < input_length; ++time) {
                    if (frontier + 1 < state_count) {
                        if ((frontier & 1) != 0 && frontier + 2 < state_count &&
                            targets_.GetValue(frontier / 2) != targets_.GetValue(frontier / 2 + 1)) {
                            frontier += 2;
                        } else {
                            frontier += 1;
                        }
                    }
                    const int64_t active_count = frontier + 1;
                    if (probPingPong_ != 0 && input_length > 2) {
                        AdvanceAlphaPingPong<STABLE, false>(alphaA_, alphaB_, time, batch, target_length,
                                                           active_count, exact_mode);
                    } else {
                        AdvanceAlpha<STABLE, false>(alphaA_, alphaB_, time, batch, target_length, active_count,
                                                    exact_mode);
                    }
                }
            }
        }
        return FinalLoss<STABLE>(alphaA_, target_length, input_length > 1);
    }

    __aicore__ inline float RetryStableIfNaN(float loss, int64_t batch, int64_t input_length,
                                              int64_t target_length)
    {
        if (loss == loss) {
            return loss;
        }
        return ComputeBatchStable(batch, input_length, target_length);
    }

    __aicore__ __attribute__((noinline)) float ComputeBatchStable(int64_t batch, int64_t input_length,
                                                                  int64_t target_length)
    {
        return ComputeBatch<true>(batch, input_length, target_length);
    }

    __aicore__ inline float ComputeBatchChecked(int64_t batch, int64_t input_length, int64_t target_length)
    {
        return RetryStableIfNaN(ComputeBatch<false>(batch, input_length, target_length), batch, input_length,
                                target_length);
    }

    __aicore__ inline void WriteOne(GlobalTensor<float> dst, int64_t index, float value)
    {
        result_.SetValue(0, value);
        SToMte3();
        DataCopyParams copy_params{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
        DataCopyPad(dst[index], result_, copy_params);
    }

    __aicore__ inline void ReduceLosses()
    {
        DataCopyExtParams copy_params{1, static_cast<uint32_t>(batchSize_ * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad_params{false, 0, 0, 0};
        DataCopyPad(reductionTensor_, tempLossGm_, copy_params, pad_params);
        Mte2ToS();
        float sum = 0.0f;
        for (int64_t i = 0; i < batchSize_; ++i) {
            sum += reductionTensor_.GetValue(i);
        }
        WriteOne(outputGm_, 0, sum);
    }

private:
    typename std::conditional<NO_PIPE_COMPILED, DirectArenaScope, TPipe>::type pipe_;
    GlobalTensor<TProb> logProbsGm_;
    GlobalTensor<TTarget> targetsGm_;
    GlobalTensor<int32_t> inputLengthsGm_;
    GlobalTensor<int32_t> targetLengthsGm_;
    GlobalTensor<float> outputGm_;
    GlobalTensor<float> tempLossGm_;
    GlobalTensor<float> midpointGm_;
    GlobalTensor<float> tileGm_;

    using ArenaStorage = typename std::conditional<NO_PIPE_COMPILED,
                                                   EmptyArenaStorage, TBuf<TPosition::VECCALC>>::type;
    ArenaStorage arenaBuf_;
    ArenaStorage fusedBuf_;

    LocalTensor<float> alphaA_;
    LocalTensor<float> alphaB_;
    LocalTensor<float> aux_;
    LocalTensor<float> max_;
    LocalTensor<TTarget> targets_;
    LocalTensor<uint32_t> gatherIndex_;
    LocalTensor<uint32_t> transitionIndex_;
    LocalTensor<uint32_t> transitionIndex2_;
    LocalTensor<TProb> probSlice_;
    LocalTensor<TProb> probScalar_;
    LocalTensor<float> result_;
    LocalTensor<float> reductionTensor_;
    LocalTensor<float> fusedAlphaA_;
    LocalTensor<float> fusedAlphaB_;
    LocalTensor<float> fusedAux_;
    LocalTensor<float> fusedMax_;
    LocalTensor<uint32_t> fusedGatherIndex_;
    LocalTensor<uint32_t> fusedTransitionIndex_;
    LocalTensor<uint32_t> fusedTransitionIndex2_;
    LocalTensor<TProb> fusedProbSlice_;

    int64_t timeStep_ = 0;
    int64_t batchSize_ = 0;
    int64_t numClasses_ = 0;
    int64_t maxTargetLength_ = 0;
    int64_t targetStride_ = 0;
    int64_t alphaAlign_ = 0;
    int64_t targetAlign_ = 0;
    int64_t sliceLength_ = 0;
    int64_t sliceAlign_ = 0;
    int64_t sliceCount_ = 0;
    int64_t sliceTail_ = 0;
    int64_t tasksPerCore_ = 0;
    int64_t tailCoreCount_ = 0;
    int64_t reduction_ = 0;
    int64_t blank_ = 0;
    int64_t zeroInfinity_ = 0;
    int64_t probPingPong_ = 0;
    int64_t probRowAlign_ = 0;
    int64_t probBandRows_ = 0;
    int64_t fusedStateSpan_ = 0;
    int64_t fusedProbSpan_ = 0;
    int64_t inputLength_ = 0;
    int64_t taskCount_ = 0;
    int64_t firstBatch_ = 0;
    bool reverseCore_ = false;
    bool fusedReverse_ = false;
    bool fusedEligible_ = false;
    bool fusedShortSerial_ = false;
    bool tiledPair_ = false;
    int64_t stateWorker_ = 0;
    int64_t stateWorkerCount_ = 2;
};

} // namespace NsCtcLoss

#endif // CTCLOSS_H
