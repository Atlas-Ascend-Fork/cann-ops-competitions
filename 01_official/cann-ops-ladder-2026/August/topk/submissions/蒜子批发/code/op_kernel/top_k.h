/*!
 * \file top_k.h
 * \brief TopK operator kernel implementation
 */

#ifndef TOPK_H
#define TOPK_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "top_k_tiling_data.h"
#include "top_k_tiling_key.h"

#include <cstdint>

namespace NsTopK {

using namespace AscendC;

template <typename T>
struct LocalOrderTraits {
    using Type = uint32_t;
    static constexpr uint32_t CAPACITY = 128U;
};

template <>
struct LocalOrderTraits<uint16_t> {
    using Type = uint16_t;
    static constexpr uint32_t CAPACITY = 4096U;
};

template <typename T>
struct HalfOrderStorage {};

template <>
struct HalfOrderStorage<uint16_t> {
    union {
        struct {
            uint16_t order[LocalOrderTraits<uint16_t>::CAPACITY];
            uint16_t keys[LocalOrderTraits<uint16_t>::CAPACITY];
        } separate;
        uint32_t packed[LocalOrderTraits<uint16_t>::CAPACITY];
    } data;
};

template <typename T>
__aicore__ inline bool IsStrictlyBetter(T candidate, T current, bool useLargest)
{
    return useLargest ? candidate > current : candidate < current;
}

__aicore__ inline bool IsFloatNan(float value)
{
    union FloatBits {
        float value;
        uint32_t bits;
    } converted;
    converted.value = value;
    return (converted.bits & 0x7fffffffU) > 0x7f800000U;
}

__aicore__ inline bool IsStrictlyBetter(float candidate, float current, bool useLargest)
{
    const bool candidateNan = IsFloatNan(candidate);
    const bool currentNan = IsFloatNan(current);
    if (candidateNan || currentNan) {
        return candidateNan != currentNan && (useLargest ? candidateNan : !candidateNan);
    }
    return useLargest ? candidate > current : candidate < current;
}

__aicore__ inline bool IsHalfNan(uint16_t bits)
{
    return (bits & 0x7fffU) > 0x7c00U;
}

__aicore__ inline uint32_t HalfOrderKey(uint16_t bits)
{
    const uint32_t magnitude = static_cast<uint32_t>(bits & 0x7fffU);
    const uint32_t sign = static_cast<uint32_t>(bits >> 15U);
    const uint32_t signMask = 0U - sign;
    // Adding magnitude for positive values and its two's-complement negative
    // for negative values also maps both signed zeros to the same midpoint.
    return static_cast<uint16_t>(
        0x8000U + ((magnitude ^ signMask) + sign));
}

__aicore__ __attribute__((always_inline)) inline uint16_t HalfOrderKeyWithNan(uint16_t bits)
{
    const uint32_t magnitude = static_cast<uint32_t>(bits & 0x7fffU);
    if (__builtin_expect(magnitude > 0x7c00U, 0)) {
        return 0xffffU;
    }
    const uint32_t sign = static_cast<uint32_t>(bits >> 15U);
    const uint32_t signMask = 0U - sign;
    return static_cast<uint16_t>(
        0x8000U + ((magnitude ^ signMask) + sign));
}

__aicore__ inline bool IsStrictlyBetter(uint16_t candidate, uint16_t current, bool useLargest)
{
    const bool candidateNan = IsHalfNan(candidate);
    const bool currentNan = IsHalfNan(current);
    if (candidateNan || currentNan) {
        return candidateNan != currentNan && (useLargest ? candidateNan : !candidateNan);
    }
    const uint32_t candidateKey = HalfOrderKey(candidate);
    const uint32_t currentKey = HalfOrderKey(current);
    return useLargest ? candidateKey > currentKey : candidateKey < currentKey;
}

// FP16 direct selection reuses these strict comparisons, preserving
// generic select_nth boundary-tie behavior.

__aicore__ inline bool HalfOrderBeforeKey(const uint16_t* keys, uint16_t left, uint16_t right)
{
    return keys[left] > keys[right];
}

__aicore__ inline void HalfOrderSwap(uint16_t* order, uint32_t left, uint32_t right)
{
    if (left == right) {
        return;
    }
    const uint16_t value = order[left];
    order[left] = order[right];
    order[right] = value;
}

__aicore__ inline void HalfOrderMoveMedianToFirst(
    uint16_t* order, const uint16_t* keys, uint32_t result,
    uint32_t a, uint32_t b, uint32_t c)
{
    if (HalfOrderBeforeKey(keys, order[a], order[b])) {
        if (HalfOrderBeforeKey(keys, order[b], order[c])) {
            HalfOrderSwap(order, result, b);
        } else if (HalfOrderBeforeKey(keys, order[a], order[c])) {
            HalfOrderSwap(order, result, c);
        } else {
            HalfOrderSwap(order, result, a);
        }
    } else if (HalfOrderBeforeKey(keys, order[a], order[c])) {
        HalfOrderSwap(order, result, a);
    } else if (HalfOrderBeforeKey(keys, order[b], order[c])) {
        HalfOrderSwap(order, result, c);
    } else {
        HalfOrderSwap(order, result, b);
    }
}

__aicore__ inline uint32_t HalfOrderPartition(
    uint16_t* order, const uint16_t* keys, uint32_t first, uint32_t last)
{
    const uint32_t pivot = first;
    uint32_t left = first + 1U;
    uint32_t right = last;
    while (true) {
        while (left < last && HalfOrderBeforeKey(keys, order[left], order[pivot])) {
            ++left;
        }
        do {
            --right;
        } while (right > pivot && HalfOrderBeforeKey(keys, order[pivot], order[right]));
        if (left >= right) {
            return left;
        }
        HalfOrderSwap(order, left, right);
        ++left;
    }
}

__aicore__ inline void HalfOrderInsertionSort(
    uint16_t* order, const uint16_t* keys, uint32_t first, uint32_t last)
{
    for (uint32_t position = first + 1U; position < last; ++position) {
        const uint16_t value = order[position];
        uint32_t destination = position;
        while (destination > first && HalfOrderBeforeKey(keys, value, order[destination - 1U])) {
            order[destination] = order[destination - 1U];
            --destination;
        }
        order[destination] = value;
    }
}

__aicore__ inline void HalfOrderPushHeap(
    uint16_t* order, const uint16_t* keys, uint32_t first,
    uint32_t hole, uint32_t top, uint16_t value)
{
    uint32_t parent = (hole - 1U) / 2U;
    while (hole > top && HalfOrderBeforeKey(keys, order[first + parent], value)) {
        order[first + hole] = order[first + parent];
        hole = parent;
        parent = (hole - 1U) / 2U;
    }
    order[first + hole] = value;
}

__aicore__ inline void HalfOrderAdjustHeap(
    uint16_t* order, const uint16_t* keys, uint32_t first,
    uint32_t hole, uint32_t length, uint16_t value)
{
    const uint32_t top = hole;
    uint32_t secondChild = hole;
    while (secondChild < (length - 1U) / 2U) {
        secondChild = 2U * (secondChild + 1U);
        if (HalfOrderBeforeKey(keys, order[first + secondChild], order[first + secondChild - 1U])) {
            --secondChild;
        }
        order[first + hole] = order[first + secondChild];
        hole = secondChild;
    }
    if ((length & 1U) == 0U && secondChild == (length - 2U) / 2U) {
        secondChild = 2U * (secondChild + 1U);
        order[first + hole] = order[first + secondChild - 1U];
        hole = secondChild - 1U;
    }
    HalfOrderPushHeap(order, keys, first, hole, top, value);
}

__aicore__ inline void HalfOrderMakeHeap(
    uint16_t* order, const uint16_t* keys, uint32_t first, uint32_t last)
{
    if (last - first < 2U) {
        return;
    }
    uint32_t parent = (last - first - 2U) / 2U;
    while (true) {
        const uint16_t value = order[first + parent];
        HalfOrderAdjustHeap(order, keys, first, parent, last - first, value);
        if (parent == 0U) {
            return;
        }
        --parent;
    }
}

__aicore__ inline void HalfOrderPopHeap(
    uint16_t* order, const uint16_t* keys, uint32_t first, uint32_t last, uint32_t result)
{
    const uint16_t value = order[result];
    order[result] = order[first];
    HalfOrderAdjustHeap(order, keys, first, 0U, last - first, value);
}

__aicore__ inline void HalfOrderHeapSelect(
    uint16_t* order, const uint16_t* keys, uint32_t first, uint32_t middle, uint32_t last)
{
    HalfOrderMakeHeap(order, keys, first, middle);
    for (uint32_t position = middle; position < last; ++position) {
        if (HalfOrderBeforeKey(keys, order[position], order[first])) {
            HalfOrderPopHeap(order, keys, first, middle, position);
        }
    }
}

__aicore__ inline uint32_t HalfOrderFloorLog2(uint32_t value)
{
    uint32_t result = 0U;
    while (value > 1U) {
        value >>= 1U;
        ++result;
    }
    return result;
}

// The packed representation keeps the ordering key and source index in the
// same local word.  Comparisons deliberately use only the high key bits so
// equal-key partition and insertion behavior remains identical to the
// separate key/index implementation.
__aicore__ inline bool HalfPackedBefore(uint32_t left, uint32_t right)
{
    // The low half stores an index and must not break equal-value ties.
    // Raising every right-hand index bit makes a single unsigned comparison
    // equivalent to comparing only the high 16-bit order keys.
    return left > (right | 0xffffU);
}

__aicore__ __attribute__((always_inline)) inline void HalfPackedSwap(
    uint32_t* entries, uint32_t left, uint32_t right)
{
    const uint32_t value = entries[left];
    entries[left] = entries[right];
    entries[right] = value;
}

__aicore__ __attribute__((always_inline)) inline void HalfPackedMoveLoadedToFirst(
    uint32_t* entries, uint32_t result, uint32_t source, uint32_t sourceValue)
{
    const uint32_t resultValue = entries[result];
    entries[result] = sourceValue;
    entries[source] = resultValue;
}

__aicore__ __attribute__((always_inline)) inline void HalfPackedMoveMedianToFirst(
    uint32_t* entries, uint32_t result, uint32_t a, uint32_t b, uint32_t c)
{
    const uint32_t valueA = entries[a];
    const uint32_t valueB = entries[b];
    const uint32_t valueC = entries[c];
    const uint32_t keyA = valueA & 0xffff0000U;
    const uint32_t keyB = valueB & 0xffff0000U;
    if (keyA > valueB) {
        if (keyB > valueC) {
            HalfPackedMoveLoadedToFirst(entries, result, b, valueB);
        } else if (keyA > valueC) {
            HalfPackedMoveLoadedToFirst(entries, result, c, valueC);
        } else {
            HalfPackedMoveLoadedToFirst(entries, result, a, valueA);
        }
    } else if (keyA > valueC) {
        HalfPackedMoveLoadedToFirst(entries, result, a, valueA);
    } else if (keyB > valueC) {
        HalfPackedMoveLoadedToFirst(entries, result, c, valueC);
    } else {
        HalfPackedMoveLoadedToFirst(entries, result, b, valueB);
    }
}

__aicore__ __attribute__((always_inline)) inline uint32_t HalfPackedPartition(
    uint32_t* entries, uint32_t first, uint32_t last)
{
    const uint32_t pivot = first;
    const uint32_t pivotValue = entries[pivot];
    const uint32_t pivotUpper = pivotValue | 0xffffU;
    const uint32_t pivotKey = pivotValue & 0xffff0000U;
    uint32_t left = first + 1U;
    uint32_t right = last;
    while (true) {
        // Median-of-three leaves one sample no better and one sample no worse
        // than the pivot inside this interval.  Those are sentinels for the
        // two scans, so bounds checks in the hottest partition loop are
        // redundant.
        while (entries[left] > pivotUpper) {
            ++left;
        }
        do {
            --right;
        } while (pivotKey > entries[right]);
        if (left >= right) {
            return left;
        }
        HalfPackedSwap(entries, left, right);
        ++left;
    }
}

__aicore__ __attribute__((always_inline)) inline void HalfPackedInsertionSort(
    uint32_t* entries, uint32_t first, uint32_t last)
{
    for (uint32_t position = first + 1U; position < last; ++position) {
        const uint32_t value = entries[position];
        const uint32_t valueKey = value & 0xffff0000U;
        uint32_t destination = position;
        while (destination > first && valueKey > entries[destination - 1U]) {
            entries[destination] = entries[destination - 1U];
            --destination;
        }
        entries[destination] = value;
    }
}

constexpr uint32_t HALF_PACKED_INSERTION_THRESHOLD = 16U;

__aicore__ __attribute__((always_inline)) inline void HalfPackedFinalInsertionSort(
    uint32_t* entries, uint32_t first, uint32_t last)
{
    if (last - first <= HALF_PACKED_INSERTION_THRESHOLD) {
        HalfPackedInsertionSort(entries, first, last);
        return;
    }
    const uint32_t guardedLast = first + HALF_PACKED_INSERTION_THRESHOLD;
    HalfPackedInsertionSort(entries, first, guardedLast);
    // Introsort partitioning has already placed the global leading element
    // in the first small partition. Once that prefix is sorted it is a
    // sentinel, so the remaining insertions need no destination-bound check.
    for (uint32_t position = guardedLast; position < last; ++position) {
        const uint32_t value = entries[position];
        const uint32_t valueKey = value & 0xffff0000U;
        uint32_t destination = position;
        while (valueKey > entries[destination - 1U]) {
            entries[destination] = entries[destination - 1U];
            --destination;
        }
        entries[destination] = value;
    }
}

__aicore__ inline void HalfPackedPushHeap(
    uint32_t* entries, uint32_t first, uint32_t hole, uint32_t top, uint32_t value)
{
    const uint32_t valueUpper = value | 0xffffU;
    uint32_t parent = (hole - 1U) / 2U;
    while (hole > top && entries[first + parent] > valueUpper) {
        entries[first + hole] = entries[first + parent];
        hole = parent;
        parent = (hole - 1U) / 2U;
    }
    entries[first + hole] = value;
}

__aicore__ inline void HalfPackedAdjustHeap(
    uint32_t* entries, uint32_t first, uint32_t hole, uint32_t length, uint32_t value)
{
    const uint32_t top = hole;
    uint32_t secondChild = hole;
    while (secondChild < (length - 1U) / 2U) {
        secondChild = 2U * (secondChild + 1U);
        if (HalfPackedBefore(entries[first + secondChild], entries[first + secondChild - 1U])) {
            --secondChild;
        }
        entries[first + hole] = entries[first + secondChild];
        hole = secondChild;
    }
    if ((length & 1U) == 0U && secondChild == (length - 2U) / 2U) {
        secondChild = 2U * (secondChild + 1U);
        entries[first + hole] = entries[first + secondChild - 1U];
        hole = secondChild - 1U;
    }
    HalfPackedPushHeap(entries, first, hole, top, value);
}

__aicore__ inline void HalfPackedMakeHeap(
    uint32_t* entries, uint32_t first, uint32_t last)
{
    if (last - first < 2U) {
        return;
    }
    uint32_t parent = (last - first - 2U) / 2U;
    while (true) {
        const uint32_t value = entries[first + parent];
        HalfPackedAdjustHeap(entries, first, parent, last - first, value);
        if (parent == 0U) {
            return;
        }
        --parent;
    }
}

__aicore__ inline void HalfPackedPopHeap(
    uint32_t* entries, uint32_t first, uint32_t last, uint32_t result)
{
    const uint32_t value = entries[result];
    entries[result] = entries[first];
    HalfPackedAdjustHeap(entries, first, 0U, last - first, value);
}

__aicore__ inline void HalfPackedHeapSelect(
    uint32_t* entries, uint32_t first, uint32_t middle, uint32_t last)
{
    HalfPackedMakeHeap(entries, first, middle);
    for (uint32_t position = middle; position < last; ++position) {
        if (HalfPackedBefore(entries[position], entries[first])) {
            HalfPackedPopHeap(entries, first, middle, position);
        }
    }
}

class TopKFloatSmallRowsCapacity {
public:
    static constexpr uint32_t SORT_CAPACITY = 64U;
    static constexpr uint32_t OUTPUT_CAPACITY = 8U;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR values, GM_ADDR indices,
        uint64_t geometry)
    {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        values_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(values));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        dimSize_ = static_cast<uint32_t>(geometry & 0xffffU);
        topK_ = static_cast<uint32_t>((geometry >> 16U) & 0xffffU);
        totalRows_ = static_cast<uint32_t>(geometry >> 32U);
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> inputLocal(TPosition::VECIN, 0, SORT_CAPACITY);
        LocalTensor<int32_t> inputIndexSigned(
            TPosition::VECIN, 256, SORT_CAPACITY);
        LocalTensor<uint32_t> inputIndex = inputIndexSigned.ReinterpretCast<uint32_t>();
        LocalTensor<float> sortedLocal(
            TPosition::VECCALC, 512, SORT_CAPACITY * 2U);
        LocalTensor<float> mergedLocal(TPosition::VECCALC, 1024, 16U);
        LocalTensor<float> outputValues(TPosition::VECOUT, 1088, OUTPUT_CAPACITY);
        LocalTensor<int32_t> outputIndices(TPosition::VECOUT, 1120, OUTPUT_CAPACITY);

        const uint32_t copyAligned = (dimSize_ + 7U) / 8U * 8U;
        const DataCopyExtParams inputCopy{
            1U, dimSize_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const DataCopyPadExtParams<float> inputPad{
            true, 0U, static_cast<uint8_t>(copyAligned - dimSize_),
            3.402823466e+38F};
        const UnaryRepeatParams indexAddParams{};
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        for (uint32_t row = blockIdx; row < totalRows_; row += blockNum) {
            DataCopyPad(inputLocal, input_[static_cast<uint64_t>(row) * dimSize_],
                        inputCopy, inputPad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (row == blockIdx) {
#pragma unroll
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    inputIndexSigned.SetValue(lane, static_cast<int32_t>(lane));
                }
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
#pragma unroll
                for (uint32_t block = 1U; block < 8U; ++block) {
                    Adds<int32_t>(
                        inputIndexSigned[block * 8U],
                        inputIndexSigned[(block - 1U) * 8U], 8, 8U, 1U,
                        indexAddParams);
                    PipeBarrier<PIPE_V>();
                }
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Muls(inputLocal, inputLocal, -1.0F, copyAligned);
            if (copyAligned < SORT_CAPACITY) {
                Duplicate<float>(inputLocal[copyAligned], -3.402823466e+38F,
                                 SORT_CAPACITY - copyAligned);
            }
            PipeBarrier<PIPE_V>();
            Sort32<float>(sortedLocal, inputLocal, inputIndex, 2);
            PipeBarrier<PIPE_V>();

            MrgSortSrcList<float> sourceList;
            sourceList.src1 = sortedLocal[0U];
            sourceList.src2 = sortedLocal[64U];
            MrgSort4Info mergeInfo;
            mergeInfo.elementLengths[0] = topK_;
            mergeInfo.elementLengths[1] = topK_;
            mergeInfo.elementLengths[2] = 0U;
            mergeInfo.elementLengths[3] = 0U;
            mergeInfo.ifExhaustedSuspension = false;
            mergeInfo.validBit = 3U;
            mergeInfo.repeatTimes = 1U;
            MrgSort<float>(mergedLocal, sourceList, mergeInfo);
            Muls<int32_t>(inputIndexSigned, inputIndexSigned, 8, 8U);
            PipeBarrier<PIPE_V>();
            Gather(outputValues, mergedLocal, inputIndex, 0U, topK_);
            Gather(outputIndices.ReinterpretCast<float>(), mergedLocal[1U],
                   inputIndex, 0U, topK_);
            Muls(outputValues, outputValues, -1.0F, topK_);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            const DataCopyExtParams valueCopy{
                1U, topK_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            const DataCopyExtParams indexCopy{
                1U, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            const uint64_t outputBase = static_cast<uint64_t>(row) * topK_;
            DataCopyPad(values_[outputBase], outputValues, valueCopy);
            DataCopyPad(indices_[outputBase], outputIndices, indexCopy);
            if (row + blockNum < totalRows_) {
#pragma unroll
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    inputIndexSigned.SetValue(lane, static_cast<int32_t>(lane));
                }
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
            }
        }
    }

private:
    GlobalTensor<float> input_;
    GlobalTensor<float> values_;
    GlobalTensor<int32_t> indices_;
    uint32_t dimSize_ = 0U;
    uint32_t totalRows_ = 0U;
    uint32_t topK_ = 0U;
};

class TopKFloat128Capacity {
public:
    static constexpr uint32_t ROW_CAPACITY = 128U;
    static constexpr uint32_t OUTPUT_CAPACITY = 8U;
    static constexpr uint32_t LOW_K_CAPACITY = 5U;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR tiling,
        uint64_t geometry)
    {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        values_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(values));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        capacityIndexTable_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(
                tiling + __builtin_offsetof(TopKOpParaData, float128Indices)));
        dimSize_ = static_cast<uint32_t>(geometry & 0xffffU);
        topK_ = static_cast<uint32_t>((geometry >> 16U) & 0xffffU);
    }

    __aicore__ inline void Process()
    {
        ProcessImpl<false>();
    }

    __aicore__ inline void ProcessUpperLowKTier()
    {
        ProcessImpl<true>();
    }

    template <bool UPPER_LOW_K_TIER>
    __aicore__ inline void ProcessImpl()
    {
        // Static absolute UB placement avoids six runtime InitBuffer metadata
        // updates on this single-row hot path.
        LocalTensor<float> inputLocal(TPosition::VECIN, 0, ROW_CAPACITY);
        LocalTensor<int32_t> inputIndexSigned(
            TPosition::VECIN, 512, ROW_CAPACITY);
        LocalTensor<uint32_t> inputIndex = inputIndexSigned.ReinterpretCast<uint32_t>();
        LocalTensor<float> sortedLocal(
            TPosition::VECCALC, 1024, ROW_CAPACITY * 2U);
        LocalTensor<float> mergedLocal(TPosition::VECCALC, 2048, 128U);
        LocalTensor<float> outputValues(TPosition::VECOUT, 2560, 64U);
        LocalTensor<int32_t> outputIndices(TPosition::VECOUT, 2816, 64U);

        const uint32_t copyAligned = (dimSize_ + 7U) / 8U * 8U;
        const DataCopyExtParams inputCopy{
            1U, dimSize_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const DataCopyPadExtParams<float> inputPad{
            true, 0U, static_cast<uint8_t>(copyAligned - dimSize_),
            -3.402823466e+38F};
        if constexpr (UPPER_LOW_K_TIER) {
            if ((dimSize_ & 31U) == 0U) {
                DataCopy(inputLocal, input_, ROW_CAPACITY);
            } else {
                DataCopyPad(inputLocal, input_, inputCopy, inputPad);
            }
        } else if ((dimSize_ & 7U) == 0U) {
            DataCopy(inputLocal, input_, dimSize_);
        } else {
            DataCopyPad(inputLocal, input_, inputCopy, inputPad);
        }
        DataCopy(inputIndexSigned, capacityIndexTable_, ROW_CAPACITY);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (copyAligned < ROW_CAPACITY) {
            Duplicate<float>(inputLocal[copyAligned], -3.402823466e+38F,
                             ROW_CAPACITY - copyAligned);
            PipeBarrier<PIPE_V>();
        }
        Sort32<float>(sortedLocal, inputLocal, inputIndex, 4);
        PipeBarrier<PIPE_V>();

        MrgSortSrcList<float> sourceList;
        sourceList.src1 = sortedLocal[0U];
        sourceList.src2 = sortedLocal[64U];
        sourceList.src3 = sortedLocal[128U];
        sourceList.src4 = sortedLocal[192U];
        MrgSort4Info mergeInfo;
        const uint32_t mergeCapacity = UPPER_LOW_K_TIER
            ? LOW_K_CAPACITY : topK_;
        mergeInfo.elementLengths[0] = mergeCapacity;
        mergeInfo.elementLengths[1] = mergeCapacity;
        mergeInfo.elementLengths[2] = mergeCapacity;
        mergeInfo.elementLengths[3] = mergeCapacity;
        // Only the first five merged proposals are consumed.  Each source
        // contributes exactly five candidates, so exhausting any source
        // proves that at least five global outputs have been produced.
        mergeInfo.ifExhaustedSuspension = true;
        mergeInfo.validBit = 15U;
        mergeInfo.repeatTimes = 1U;
        MrgSort<float>(mergedLocal, sourceList, mergeInfo);
        const GatherMaskParams gatherParams(
            DEFAULT_BLK_STRIDE, 1U, DEFAULT_REPEAT_STRIDE,
            DEFAULT_BLK_STRIDE);
        // Keep the ABI-default 128-lane mask. Both gathers still issue one
        // vreducev2 and the first five fields are identical, while avoiding a
        // scalar set-mask instruction on this launch-latency-bound kernel.
        GatherMask<float>(
            outputValues, mergedLocal, REDUCEV2_MODE_ONE, gatherParams);
        GatherMask<float>(
            outputIndices.ReinterpretCast<float>(), mergedLocal,
            REDUCEV2_MODE_TWO, gatherParams);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(values_, outputValues, 8U);
        DataCopy(indices_, outputIndices, 8U);
    }

private:
    GlobalTensor<float> input_;
    GlobalTensor<float> values_;
    GlobalTensor<int32_t> indices_;
    GlobalTensor<int32_t> capacityIndexTable_;
    uint32_t dimSize_ = 0U;
    uint32_t topK_ = 0U;
};

class TopKFloatCapacity1184 {
public:
    static constexpr uint32_t VECTOR_INNER = 1184U;
    static constexpr uint32_t VALUE_COUNT = 352U;
    static constexpr uint32_t INDEX_COUNT = 352U;
    static constexpr uint32_t TMP_BYTES = 18944U;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR values, GM_ADDR indices,
        uint64_t geometry)
    {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        values_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(values));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        dimSize_ = static_cast<uint32_t>(geometry & 0xffffU);
        topK_ = static_cast<uint32_t>((geometry >> 16U) & 0xffffU);
    }

    __aicore__ inline void Process()
    {
        constexpr uint32_t inputBytes = VECTOR_INNER * sizeof(float);
        constexpr uint32_t valueBytes = VALUE_COUNT * sizeof(float);
        LocalTensor<float> inputLocal(
            TPosition::VECIN, 0U, VECTOR_INNER);
        LocalTensor<int32_t> inputIndexLocal(
            TPosition::VECIN, inputBytes, VECTOR_INNER);
        LocalTensor<float> valueLocal(
            TPosition::VECOUT, inputBytes * 2U, VALUE_COUNT);
        LocalTensor<int32_t> outputIndexLocal(
            TPosition::VECOUT, inputBytes * 2U + valueBytes, INDEX_COUNT);
        LocalTensor<uint8_t> tmpLocal(
            TPosition::VECCALC,
            inputBytes * 2U + valueBytes + INDEX_COUNT * sizeof(int32_t),
            TMP_BYTES);
        const uint32_t copyAligned = (dimSize_ + 7U) / 8U * 8U;
        const DataCopyExtParams inputCopy{
            1U, dimSize_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const DataCopyPadExtParams<float> inputPad{
            true, 0U, static_cast<uint8_t>(copyAligned - dimSize_),
            -3.402823466e+38F};
        DataCopyPad(inputLocal, input_, inputCopy, inputPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        // Build 0..63 once, then derive the remaining 64-element groups from
        // that completed source.  The independent group Adds need only one
        // final barrier instead of ArithProgression's barrier per group.
#pragma unroll
        for (uint32_t lane = 0U; lane < 8U; ++lane) {
            inputIndexLocal.SetValue(lane, static_cast<int32_t>(lane));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        const UnaryRepeatParams indexAddParams{};
#pragma unroll
        for (uint32_t block = 1U; block < 8U; ++block) {
            Adds<int32_t>(
                inputIndexLocal[block * 8U],
                inputIndexLocal[(block - 1U) * 8U], 8, 8U, 1U,
                indexAddParams);
            PipeBarrier<PIPE_V>();
        }
#pragma unroll
        for (uint32_t group = 1U; group < 18U; ++group) {
            Adds<int32_t>(
                inputIndexLocal[group * 64U], inputIndexLocal,
                static_cast<int32_t>(group * 64U), 64U, 1U,
                indexAddParams);
        }
        Adds<int32_t>(
            inputIndexLocal[1152U], inputIndexLocal,
            static_cast<int32_t>(1152U), 32U, 1U, indexAddParams);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (copyAligned < VECTOR_INNER) {
            Duplicate<float>(
                inputLocal[copyAligned], -3.402823466e+38F,
                VECTOR_INNER - copyAligned);
        }
        PipeBarrier<PIPE_V>();

        // Capacity-specialized expansion of the v220 TopK merge tree. The generic
        // implementation copies all 1184 proposals after Sort32 and after
        // both four-way merge levels so that the unmerged tail exists in
        // both ping-pong buffers.  Here each destination is pre-populated
        // with only the tail that its next level needs: 32 proposals before
        // the 32-way queues and 160 before the 128-way queues.
        LocalTensor<float> proposalLocal = tmpLocal.ReinterpretCast<float>();
        LocalTensor<uint32_t> inputIndexUnsigned =
            inputIndexLocal.ReinterpretCast<uint32_t>();
        Sort32<float>(proposalLocal, inputLocal, inputIndexUnsigned, 37U);
        PipeBarrier<PIPE_V>();

        constexpr uint32_t PROPOSAL_STRIDE = 2U;
        constexpr uint32_t PING_PONG_OFFSET = VECTOR_INNER * PROPOSAL_STRIDE;
        const DataCopyParams copyTail32Params{8U, 1U, 0U, 0U};
        DataCopy(
            proposalLocal[PING_PONG_OFFSET + 1152U * PROPOSAL_STRIDE],
            proposalLocal[1152U * PROPOSAL_STRIDE], copyTail32Params);
        PipeBarrier<PIPE_V>();

        MrgSortSrcList<float> merge32Sources;
        merge32Sources.src1 = proposalLocal;
        merge32Sources.src2 = proposalLocal[64U];
        merge32Sources.src3 = proposalLocal[128U];
        merge32Sources.src4 = proposalLocal[192U];
        MrgSort4Info merge32Info;
        merge32Info.elementLengths[0] = 32U;
        merge32Info.elementLengths[1] = 32U;
        merge32Info.elementLengths[2] = 32U;
        merge32Info.elementLengths[3] = 32U;
        merge32Info.ifExhaustedSuspension = false;
        merge32Info.validBit = 15U;
        merge32Info.repeatTimes = 9U;
        MrgSort<float>(proposalLocal[PING_PONG_OFFSET], merge32Sources, merge32Info);
        PipeBarrier<PIPE_V>();

        const DataCopyParams copyTail160Params{40U, 1U, 0U, 0U};
        DataCopy(
            proposalLocal[1024U * PROPOSAL_STRIDE],
            proposalLocal[PING_PONG_OFFSET + 1024U * PROPOSAL_STRIDE],
            copyTail160Params);
        PipeBarrier<PIPE_V>();

        MrgSortSrcList<float> merge128Sources;
        merge128Sources.src1 = proposalLocal[PING_PONG_OFFSET];
        merge128Sources.src2 = proposalLocal[PING_PONG_OFFSET + 256U];
        merge128Sources.src3 = proposalLocal[PING_PONG_OFFSET + 512U];
        merge128Sources.src4 = proposalLocal[PING_PONG_OFFSET + 768U];
        MrgSort4Info merge128Info;
        merge128Info.elementLengths[0] = 128U;
        merge128Info.elementLengths[1] = 128U;
        merge128Info.elementLengths[2] = 128U;
        merge128Info.elementLengths[3] = 128U;
        merge128Info.ifExhaustedSuspension = false;
        merge128Info.validBit = 15U;
        merge128Info.repeatTimes = 2U;
        MrgSort<float>(proposalLocal, merge128Sources, merge128Info);
        PipeBarrier<PIPE_V>();

        MrgSort4Info mergeTwoInfo;
        mergeTwoInfo.elementLengths[0] = topK_;
        mergeTwoInfo.elementLengths[1] = topK_;
        mergeTwoInfo.elementLengths[2] = 0U;
        mergeTwoInfo.elementLengths[3] = 0U;
        mergeTwoInfo.ifExhaustedSuspension = false;
        mergeTwoInfo.validBit = 3U;
        mergeTwoInfo.repeatTimes = 1U;
        MrgSortSrcList<float> mergeTwoSources;
        mergeTwoSources.src1 = proposalLocal;
        mergeTwoSources.src2 = proposalLocal[512U * PROPOSAL_STRIDE];
        MrgSort<float>(proposalLocal[PING_PONG_OFFSET], mergeTwoSources, mergeTwoInfo);
        PipeBarrier<PIPE_V>();

        mergeTwoInfo.elementLengths[1] = 128U;
        mergeTwoSources.src1 = proposalLocal[PING_PONG_OFFSET];
        mergeTwoSources.src2 =
            proposalLocal[PING_PONG_OFFSET + 1024U * PROPOSAL_STRIDE];
        MrgSort<float>(proposalLocal, mergeTwoSources, mergeTwoInfo);
        PipeBarrier<PIPE_V>();

        mergeTwoInfo.elementLengths[1] = 32U;
        mergeTwoSources.src1 = proposalLocal;
        mergeTwoSources.src2 = proposalLocal[1152U * PROPOSAL_STRIDE];
        MrgSort<float>(proposalLocal[PING_PONG_OFFSET], mergeTwoSources, mergeTwoInfo);
        PipeBarrier<PIPE_V>();

        const GatherMaskParams gatherParams(
            DEFAULT_BLK_STRIDE, 1U, DEFAULT_REPEAT_STRIDE,
            DEFAULT_BLK_STRIDE);
        uint64_t gatheredCount = 0U;
        GatherMask<float>(
            valueLocal, proposalLocal[PING_PONG_OFFSET], REDUCEV2_MODE_ONE,
            true, topK_ * PROPOSAL_STRIDE, gatherParams, gatheredCount);
        PipeBarrier<PIPE_V>();
        GatherMask<float>(
            outputIndexLocal.ReinterpretCast<float>(),
            proposalLocal[PING_PONG_OFFSET], REDUCEV2_MODE_TWO, true,
            topK_ * PROPOSAL_STRIDE, gatherParams, gatheredCount);
        PipeBarrier<PIPE_V>();
        SetMaskCount();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const DataCopyExtParams valueCopy{
            1U, topK_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const DataCopyExtParams indexCopy{
            1U, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(values_, valueLocal, valueCopy);
        DataCopyPad(indices_, outputIndexLocal, indexCopy);
    }

private:
    GlobalTensor<float> input_;
    GlobalTensor<float> values_;
    GlobalTensor<int32_t> indices_;
    uint32_t dimSize_ = 0U;
    uint32_t topK_ = 0U;
};

class TopKHalfSmallRowsCapacity {
public:
    static constexpr uint32_t ROW_CAPACITY = 64U;
    static constexpr uint32_t OUTPUT_CAPACITY = 16U;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR values, GM_ADDR indices,
        uint64_t geometry)
    {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
        values_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(values));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        dimSize_ = static_cast<uint32_t>(geometry & 0xffffU);
        topK_ = static_cast<uint32_t>((geometry >> 16U) & 0xffffU);
        totalRows_ = static_cast<uint32_t>(geometry >> 32U);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        for (uint32_t row = blockIdx; row < totalRows_; row += blockNum) {
            ProcessRow<false>(row);
        }
    }

    __aicore__ inline void ProcessUpperAxisTier()
    {
        const uint32_t row = GetBlockIdx();
        // The upper bucket has at most one row per AIV.  A 128-byte-aligned
        // FP16 row can use the compile-time axis width; tail rows retain the
        // runtime-width implementation.
        if ((dimSize_ * sizeof(uint16_t) & 127U) == 0U) {
            ProcessRow<true>(row);
        } else {
            ProcessRow<false>(row);
        }
    }

private:
    template <bool ALIGNED_UPPER_AXIS>
    __aicore__ inline void ProcessRow(uint32_t row)
    {
        const uint32_t axisSize = ALIGNED_UPPER_AXIS ? ROW_CAPACITY : dimSize_;
        const uint64_t inputBase = static_cast<uint64_t>(row) * dimSize_;
        uint32_t entries[ROW_CAPACITY];
#pragma unroll 8
        for (uint32_t inputPos = 0U; inputPos < axisSize; ++inputPos) {
            const uint16_t bits = input_.GetValue(inputBase + inputPos);
            const uint16_t key = HalfOrderKeyWithNan(bits);
            entries[inputPos] =
                (static_cast<uint32_t>(key) << 16U) | inputPos;
        }

        uint32_t first = 0U;
        uint32_t last = axisSize;
        uint32_t depthLimit = HalfOrderFloorLog2(axisSize) * 2U;
        bool usedHeapFallback = false;
        while (last - first > 3U) {
            if (depthLimit == 0U) {
                HalfPackedHeapSelect(entries, first, topK_, last);
                HalfPackedSwap(entries, first, topK_ - 1U);
                usedHeapFallback = true;
                break;
            }
            --depthLimit;
            const uint32_t middle = first + (last - first) / 2U;
            HalfPackedMoveMedianToFirst(
                entries, first, first + 1U, middle, last - 1U);
            const uint32_t cut = HalfPackedPartition(entries, first, last);
            if (cut <= topK_ - 1U) {
                first = cut;
            } else {
                last = cut;
            }
        }
        if (!usedHeapFallback) {
            HalfPackedInsertionSort(entries, first, last);
        }

        LocalTensor<uint16_t> outputValues(TPosition::VECOUT, 0, OUTPUT_CAPACITY);
        LocalTensor<int32_t> outputIndices(TPosition::VECOUT, 32, OUTPUT_CAPACITY);
#pragma unroll 4
        for (uint32_t outputPos = 0U; outputPos < topK_; ++outputPos) {
            const uint16_t source = static_cast<uint16_t>(entries[outputPos]);
            outputValues.SetValue(outputPos, input_.GetValue(inputBase + source));
            outputIndices.SetValue(outputPos, static_cast<int32_t>(source));
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams valueCopy{
            1U, topK_ * static_cast<uint32_t>(sizeof(uint16_t)), 0U, 0U, 0U};
        const DataCopyExtParams indexCopy{
            1U, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        const uint64_t outputBase = static_cast<uint64_t>(row) * topK_;
        DataCopyPad(values_[outputBase], outputValues, valueCopy);
        DataCopyPad(indices_[outputBase], outputIndices, indexCopy);
    }

    GlobalTensor<uint16_t> input_;
    GlobalTensor<uint16_t> values_;
    GlobalTensor<int32_t> indices_;
    uint32_t dimSize_ = 0U;
    uint32_t totalRows_ = 0U;
    uint32_t topK_ = 0U;
};

template <typename T, bool USE_INT64_TOP_ONE_CAPACITY = false,
          bool USE_INT64_DENSE_CAPACITY = false,
          uint32_t HALF_DIM_CAPACITY = 0U,
          uint32_t HALF_OUTPUT_CAPACITY = 0U>
class TopK {
public:
    using LocalOrderType = typename LocalOrderTraits<T>::Type;
    static constexpr uint32_t LOCAL_ORDER_CAPACITY = LocalOrderTraits<T>::CAPACITY;
    // A 1024-row vector tile and its 9-element int64 input slab fit together
    // in UB while keeping every vector repeat eight-lane aligned.
    static constexpr uint32_t LOCAL_INPUT_CAPACITY = 10368U;
    static constexpr uint32_t INT64_VECTOR_TILE_ROWS = 1152U;
    static constexpr uint32_t INT64_TOP_ONE_AXIS_CAPACITY = 9U;
    static constexpr uint32_t INT64_TOP_ONE_VECTOR_TILE_ROWS = 1472U;
    static constexpr uint32_t INT64_TOP_ONE_VECTOR_SCRATCH_SLOTS = 14U;
    // Reserved scratch geometry for the vectorized short-axis implementation.
    // The active dispatch uses the scalar compact-axis route below.
    static constexpr uint32_t INT64_SMALL_AXIS_VECTOR_ROWS = 128U;
    static constexpr uint32_t INT64_SMALL_AXIS_VECTOR_SCRATCH_SLOTS = 68U;
    // A few hundred rows per AIV with small k can otherwise force every core
    // through a second short batch when the output stage is too small.
    // 2048 elements keep the whole per-core row range in one MTE2/MTE3 batch
    // while retaining the hardware-friendly power-of-two UB geometry.
    static constexpr uint32_t INT64_OUTPUT_STAGE_CAPACITY = 2048U;
    static constexpr uint32_t INT64_DENSE_AXIS_CAPACITY = 9U;
    static constexpr uint32_t INT64_DENSE_OUTPUT_CAPACITY = 8U;
    static constexpr uint32_t INT64_COMPACT_AXIS_CAPACITY = 12U;
    static constexpr uint32_t INT64_SMALL_AXIS_CAPACITY = 16U;
    static constexpr uint32_t HALF_DIRECT_SORT_STACK_CAPACITY = 16U;

    __aicore__ inline void InitInt64TopOneCapacity(
        GM_ADDR x, GM_ADDR values, GM_ADDR indices, uint64_t rowSchedule)
    {
        static_assert(USE_INT64_TOP_ONE_CAPACITY,
                      "the compact initializer requires the matching capacity kernel");
        inputWords_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x));
        valueWords_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(values));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));

        dimSize_ = static_cast<uint32_t>(rowSchedule & 0xffU);
        innerSize_ = 1U;
        totalRows_ = static_cast<uint32_t>(rowSchedule >> 32U);
        topK_ = 1U;
        rowsPerBlock_ = static_cast<uint32_t>((rowSchedule >> 8U) & 0xffffffU);

        constexpr uint32_t inputCapacity =
            INT64_TOP_ONE_AXIS_CAPACITY * INT64_TOP_ONE_VECTOR_TILE_ROWS;
        pipe_.InitBuffer(inputBuffer_, inputCapacity * sizeof(int64_t));
        localInputWords_ = inputBuffer_.Get<uint32_t>();
        constexpr uint32_t scratchBytes =
            INT64_TOP_ONE_VECTOR_SCRATCH_SLOTS *
            INT64_TOP_ONE_VECTOR_TILE_ROWS * sizeof(uint32_t);
        pipe_.InitBuffer(int64VectorScratchBuffer_, scratchBytes);
    }

    __aicore__ inline void InitInt64DenseCapacity(
        GM_ADDR x, GM_ADDR values, GM_ADDR indices, uint64_t geometry)
    {
        static_assert(USE_INT64_DENSE_CAPACITY,
                      "the compact initializer requires the matching capacity kernel");
        inputWords_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x));
        valueWords_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(values));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));

        dimSize_ = static_cast<uint32_t>(geometry & 0xffffU);
        topK_ = static_cast<uint32_t>((geometry >> 16U) & 0xffffU);
        totalRows_ = static_cast<uint32_t>(geometry >> 32U);
        innerSize_ = 1U;
        const uint32_t blockNum = GetBlockNum();
        rowsPerBlock_ = (totalRows_ + blockNum - 1U) / blockNum;
        rowsPerOutputBatch_ = INT64_OUTPUT_STAGE_CAPACITY / topK_;

        pipe_.InitBuffer(inputBuffer_, LOCAL_INPUT_CAPACITY * sizeof(int64_t));
        localInputWords_ = inputBuffer_.Get<uint32_t>();
        pipe_.InitBuffer(
            int64OutputValueBuffer_, INT64_OUTPUT_STAGE_CAPACITY * sizeof(int64_t));
        pipe_.InitBuffer(
            int64OutputIndexBuffer_, INT64_OUTPUT_STAGE_CAPACITY * sizeof(int32_t));
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
        const TopKTilingData* tilingData)
    {
        (void)k;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        inputHalf_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
        inputFloat_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        inputWords_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x));
        values_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(values));
        valuesHalf_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values));
        valuesFloat_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(values));
        valueWords_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(values));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        order_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));

        if constexpr (sizeof(T) == sizeof(int64_t)) {
            constexpr uint32_t inputCapacity = USE_INT64_TOP_ONE_CAPACITY
                ? INT64_TOP_ONE_AXIS_CAPACITY * INT64_TOP_ONE_VECTOR_TILE_ROWS
                : LOCAL_INPUT_CAPACITY;
            pipe_.InitBuffer(inputBuffer_, inputCapacity * sizeof(int64_t));
            localInputWords_ = inputBuffer_.Get<uint32_t>();
        }

        if (tilingData == nullptr) {
            return;
        }
        const int64_t dimSize = tilingData->dimSize;
        const int64_t innerSize = tilingData->innerSize;
        const int64_t totalRows = tilingData->totalRows;
        const int64_t topK = tilingData->kValue;
        dimSize_ = dimSize > 0 ? static_cast<uint32_t>(dimSize) : 0U;
        innerSize_ = innerSize > 0 ? static_cast<uint32_t>(innerSize) : 0U;
        totalRows_ = totalRows > 0 ? static_cast<uint32_t>(totalRows) : 0U;
        topK_ = topK > 0 ? static_cast<uint32_t>(topK) : 0U;
        rowsPerBlock_ = tilingData->blockFactor > 0
            ? static_cast<uint32_t>(tilingData->blockFactor) : 1U;
        rowsPerOutputBatch_ = tilingData->ubFactor > 0
            ? static_cast<uint32_t>(tilingData->ubFactor) : 1U;
        if (topK_ > dimSize_) {
            topK_ = dimSize_;
        }
        useLocalOrderStorage_ = dimSize_ <= LOCAL_ORDER_CAPACITY ||
                                (topK_ <= LOCAL_ORDER_CAPACITY &&
                                 static_cast<uint64_t>(topK_) * 64U <= dimSize_);
        useLocalInputStorage_ = innerSize_ == 1U && dimSize_ <= LOCAL_INPUT_CAPACITY;
        useLargest_ = tilingData->largest != 0;
        sorted_ = tilingData->sorted != 0;
        if constexpr (HALF_DIM_CAPACITY != 0U) {
            // HALF_DIM_CAPACITY/HALF_OUTPUT_CAPACITY describe UB capacities,
            // not runtime shapes. Host tiling guarantees N/K fit the bucket.
            useVectorTopK_ = false;
            return;
        }
        if constexpr (sizeof(T) != sizeof(int64_t)) {
            useVectorTopK_ = tilingData->useVectorTopK != 0;
                if (useVectorTopK_) {
                    vectorInner_ = tilingData->vectorInner;
                    vectorTmpBytes_ = tilingData->vectorTmpBytes;
                    vectorValueCount_ = tilingData->vectorValueCount;
                    vectorIndexCount_ = tilingData->vectorIndexCount;
                    vectorTopkTiling_ =
                        *reinterpret_cast<const TopkTiling*>(tilingData->topkApiTiling);
                    pipe_.InitBuffer(
                        vectorInputBuffer_, totalRows_ * vectorInner_ * sizeof(T));
                    pipe_.InitBuffer(vectorInputIndexBuffer_, vectorInner_ * sizeof(int32_t));
                    pipe_.InitBuffer(
                        vectorValueBuffer_, totalRows_ * vectorValueCount_ * sizeof(T));
                    pipe_.InitBuffer(
                        vectorOutputIndexBuffer_, totalRows_ * vectorIndexCount_ * sizeof(int32_t));
                    pipe_.InitBuffer(vectorTmpBuffer_, vectorTmpBytes_);
                }
            if constexpr (sizeof(T) == sizeof(uint16_t)) {
                    useLocalSmallInput_ = false;
                    // Small, contiguous unsorted rows are independent.  Process
                    // one row at a time and use MTE3 output staging to avoid
                    // scalar GM-store contention between cores.
                    useHalfSmallRowSelection_ = innerSize_ == 1U && dimSize_ <= 64U &&
                                                topK_ > 0U && topK_ <= 16U &&
                                                useLargest_ && !sorted_;
                    if (useHalfSmallRowSelection_) {
                        const uint32_t valueStageBytes =
                            (topK_ * static_cast<uint32_t>(sizeof(T)) + 31U) / 32U * 32U;
                        const uint32_t indexStageBytes =
                            (topK_ * static_cast<uint32_t>(sizeof(int32_t)) + 31U) / 32U * 32U;
                        pipe_.InitBuffer(halfSmallRowValueBuffer_, valueStageBytes);
                        pipe_.InitBuffer(halfSmallRowIndexBuffer_, indexStageBytes);
                    }
                    // For a single sorted FP16 row, stage scalar results in UB
                    // and issue two MTE3 writes instead of full-cache DCCI.
                    useHalfOutputStaging_ = !useVectorTopK_ && innerSize_ == 1U && totalRows_ == 1U &&
                                            sorted_ && topK_ > 0U &&
                                            topK_ <= LOCAL_ORDER_CAPACITY;
                    useHalfDirectSpecialized_ = useHalfOutputStaging_ && useLargest_;
                    if (useHalfOutputStaging_) {
                        const uint32_t valueStageBytes =
                            (topK_ * static_cast<uint32_t>(sizeof(T)) + 31U) / 32U * 32U;
                        const uint32_t indexStageBytes =
                            (topK_ * static_cast<uint32_t>(sizeof(int32_t)) + 31U) / 32U * 32U;
                        pipe_.InitBuffer(
                            halfOutputValueBuffer_, valueStageBytes);
                        pipe_.InitBuffer(halfOutputIndexBuffer_, indexStageBytes);
                    }
                    if (useLocalSmallInput_) {
                        pipe_.InitBuffer(inputBuffer_, totalRows_ * dimSize_ * sizeof(T));
                        localSmallInput_ = inputBuffer_.Get<T>();
                    }
            }
        } else {
            if constexpr (USE_INT64_TOP_ONE_CAPACITY) {
                useInt64SmallAxisSelection_ = false;
                useVectorInt64TopOne_ = true;
                constexpr uint32_t scratchBytes =
                    INT64_TOP_ONE_VECTOR_SCRATCH_SLOTS *
                    INT64_TOP_ONE_VECTOR_TILE_ROWS * sizeof(uint32_t);
                pipe_.InitBuffer(int64VectorScratchBuffer_, scratchBytes);
            } else if constexpr (USE_INT64_DENSE_CAPACITY) {
                useInt64SmallAxisSelection_ = true;
                useVectorInt64TopOne_ = false;
                pipe_.InitBuffer(
                    int64OutputValueBuffer_, INT64_OUTPUT_STAGE_CAPACITY * sizeof(int64_t));
                pipe_.InitBuffer(
                    int64OutputIndexBuffer_, INT64_OUTPUT_STAGE_CAPACITY * sizeof(int32_t));
            } else {
                // For small axes whose sorted result retains at least half of the
                // input, direct local ordering plus contiguous MTE3 output avoids
                // repeated scalar GM stores.
                useInt64SmallAxisSelection_ = innerSize_ == 1U && dimSize_ <= 16U &&
                                             topK_ > 0U && topK_ * 2U >= dimSize_ &&
                                             useLargest_ && sorted_;
                // For a contiguous int64 axis with one requested value, the
                // vector reduction amortizes scalar GM traffic across rows.
                useVectorInt64TopOne_ = innerSize_ == 1U && dimSize_ >= 2U &&
                                        dimSize_ <= 64U && topK_ == 1U && useLargest_;
                if (useInt64SmallAxisSelection_) {
                    pipe_.InitBuffer(
                        int64OutputValueBuffer_, INT64_OUTPUT_STAGE_CAPACITY * sizeof(int64_t));
                    pipe_.InitBuffer(
                        int64OutputIndexBuffer_, INT64_OUTPUT_STAGE_CAPACITY * sizeof(int32_t));
                } else if (useVectorInt64TopOne_) {
                    constexpr uint32_t scratchBytes =
                        23U * INT64_VECTOR_TILE_ROWS * sizeof(uint32_t);
                    pipe_.InitBuffer(int64VectorScratchBuffer_, scratchBytes);
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (dimSize_ == 0U || innerSize_ == 0U || totalRows_ == 0U || topK_ == 0U) {
            return;
        }
        if constexpr (USE_INT64_TOP_ONE_CAPACITY) {
            ProcessVectorInt64TopOne<false>();
            return;
        }
        if constexpr (USE_INT64_DENSE_CAPACITY) {
            ProcessInt64SmallAxisImpl<
                INT64_DENSE_AXIS_CAPACITY,
                INT64_DENSE_OUTPUT_CAPACITY, false>();
            return;
        }
        if constexpr (HALF_DIM_CAPACITY != 0U) {
            ProcessHalfCapacityDirectLocal();
            return;
        }
        if constexpr (sizeof(T) != sizeof(int64_t)) {
            if constexpr (sizeof(T) == sizeof(uint16_t)) {
                if (useHalfSmallRowSelection_) {
                    ProcessHalfSmallRows();
                    return;
                }
                if (useHalfOutputStaging_) {
                    ProcessHalfOutputStaged();
                    return;
                }
            }
            if (useVectorTopK_) {
                if constexpr (sizeof(T) == sizeof(half)) {
                    ProcessVectorTopK(inputHalf_, valuesHalf_);
                } else {
                    ProcessVectorTopK(inputFloat_, valuesFloat_);
                }
                return;
            }
            if constexpr (sizeof(T) == sizeof(uint16_t)) {
                if (useLocalSmallInput_) {
                    ProcessLocalSmallInput();
                    return;
                }
            }
        } else {
            if (useInt64SmallAxisSelection_) {
                ProcessInt64SmallAxis();
                return;
            }
            if (useVectorInt64TopOne_) {
                ProcessVectorInt64TopOne<false>();
                return;
            }
        }
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t rowsPerBlock = (rowsPerBlock_ + 31U) / 32U * 32U;
        const uint32_t rowBegin = blockIdx * rowsPerBlock;
        uint32_t rowEnd = rowBegin + rowsPerBlock;
        if (rowEnd > totalRows_) {
            rowEnd = totalRows_;
        }
        if constexpr (sizeof(T) == sizeof(int64_t)) {
            if (useLocalInputStorage_) {
                const uint32_t rowsPerInputBatch = LOCAL_INPUT_CAPACITY / dimSize_;
                for (uint32_t batchBegin = rowBegin; batchBegin < rowEnd;
                     batchBegin += rowsPerInputBatch) {
                    uint32_t batchRows = rowEnd - batchBegin;
                    if (batchRows > rowsPerInputBatch) {
                        batchRows = rowsPerInputBatch;
                    }
                    LoadLocalInput(InputBase(batchBegin), batchRows);
                    for (uint32_t batchRow = 0U; batchRow < batchRows; ++batchRow) {
                        localInputWordOffset_ = batchRow * dimSize_ * 2U;
                        ComputeRow(batchBegin + batchRow, true);
                    }
                }
                if (rowBegin < rowEnd) {
                    DataCacheCleanAndInvalid<T,
                                             CacheLine::ENTIRE_DATA_CACHE,
                                             DcciDst::CACHELINE_OUT>(values_);
                }
                return;
            }
        }
        for (uint32_t row = rowBegin; row < rowEnd; ++row) {
            ComputeRow(row, false);
        }
        if (innerSize_ == 1U && rowBegin < rowEnd) {
            DataCacheCleanAndInvalid<T,
                                     CacheLine::ENTIRE_DATA_CACHE,
                                     DcciDst::CACHELINE_OUT>(values_);
            // With one row per AIV, values and indices are produced by
            // different cache owners.  Make both result tensors visible
            // before the task completes; the single-core path happened to
            // flush both through its shared cache, but that is not a valid
            // multi-core synchronization guarantee.
            DataCacheCleanAndInvalid<int32_t,
                                     CacheLine::ENTIRE_DATA_CACHE,
                                     DcciDst::CACHELINE_OUT>(indices_);
        }
    }

    __aicore__ inline void ProcessInt64TopOneCapacity()
    {
        static_assert(USE_INT64_TOP_ONE_CAPACITY,
                      "the direct entry requires the matching capacity kernel");
        ProcessVectorInt64TopOne<false>();
    }

    __aicore__ inline void ProcessInt64DenseCapacity()
    {
        static_assert(USE_INT64_DENSE_CAPACITY,
                      "the direct entry requires the matching capacity kernel");
        // A full 32-byte index row implies k=8 in this bucket.  Since k cannot
        // exceed the runtime axis, the input row's DMA alignment then
        // distinguishes the two legal capacity tiers (8 and 9 elements).
        // Select once per AIV so aligned dense transfers retain compile-time
        // loop extents without comparing runtime usage against UB capacity.
        const bool outputRowAligned =
            (topK_ * static_cast<uint32_t>(sizeof(int32_t)) & 31U) == 0U;
        if (outputRowAligned) {
            const bool inputRowAligned =
                (dimSize_ * static_cast<uint32_t>(sizeof(int64_t)) & 31U) == 0U;
            if (inputRowAligned) {
                ProcessInt64SmallAxisImpl<
                    INT64_DENSE_OUTPUT_CAPACITY,
                    INT64_DENSE_OUTPUT_CAPACITY, true, true>();
            } else {
                ProcessInt64SmallAxisImpl<
                    INT64_DENSE_AXIS_CAPACITY,
                    INT64_DENSE_OUTPUT_CAPACITY, true, true>();
            }
            return;
        }
        ProcessInt64SmallAxisImpl<
            INT64_DENSE_AXIS_CAPACITY,
            INT64_DENSE_OUTPUT_CAPACITY, false, false>();
    }

private:
    __aicore__ inline void AndInt32(
        LocalTensor<int32_t> dst, LocalTensor<int32_t> src0,
        LocalTensor<int32_t> src1, uint32_t count)
    {
        And(dst.ReinterpretCast<uint16_t>(), src0.ReinterpretCast<uint16_t>(),
            src1.ReinterpretCast<uint16_t>(), count * 2U);
    }

    __aicore__ inline void OrInt32(
        LocalTensor<int32_t> dst, LocalTensor<int32_t> src0,
        LocalTensor<int32_t> src1, uint32_t count)
    {
        Or(dst.ReinterpretCast<uint16_t>(), src0.ReinterpretCast<uint16_t>(),
           src1.ReinterpretCast<uint16_t>(), count * 2U);
    }

    __aicore__ inline void NotInt32(
        LocalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t count)
    {
        Not(dst.ReinterpretCast<uint16_t>(), src.ReinterpretCast<uint16_t>(), count * 2U);
    }

    __aicore__ inline void XorInt32(
        LocalTensor<int32_t> dst, LocalTensor<int32_t> src0,
        LocalTensor<int32_t> src1, LocalTensor<int32_t> tmp, uint32_t count)
    {
        OrInt32(tmp, src0, src1, count);
        AndInt32(dst, src0, src1, count);
        PipeBarrier<PIPE_V>();
        Sub(dst, tmp, dst, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool Int64SmallAxisBefore(
        const uint64_t* ordered, uint8_t left, uint8_t right) const
    {
        return ordered[left] > ordered[right];
    }

    __aicore__ inline void Int64SmallAxisSwap(
        uint8_t* order, uint32_t left, uint32_t right) const
    {
        if (left == right) {
            return;
        }
        const uint8_t value = order[left];
        order[left] = order[right];
        order[right] = value;
    }

    __aicore__ inline void Int64SmallAxisMoveMedianToFirst(
        uint8_t* order, const uint64_t* ordered, uint32_t result,
        uint32_t a, uint32_t b, uint32_t c) const
    {
        if (Int64SmallAxisBefore(ordered, order[a], order[b])) {
            if (Int64SmallAxisBefore(ordered, order[b], order[c])) {
                Int64SmallAxisSwap(order, result, b);
            } else if (Int64SmallAxisBefore(ordered, order[a], order[c])) {
                Int64SmallAxisSwap(order, result, c);
            } else {
                Int64SmallAxisSwap(order, result, a);
            }
        } else if (Int64SmallAxisBefore(ordered, order[a], order[c])) {
            Int64SmallAxisSwap(order, result, a);
        } else if (Int64SmallAxisBefore(ordered, order[b], order[c])) {
            Int64SmallAxisSwap(order, result, c);
        } else {
            Int64SmallAxisSwap(order, result, b);
        }
    }

    __aicore__ inline uint32_t Int64SmallAxisPartition(
        uint8_t* order, const uint64_t* ordered,
        uint32_t first, uint32_t last) const
    {
        const uint32_t pivot = first;
        uint32_t left = first + 1U;
        uint32_t right = last;
        while (true) {
            while (left < last &&
                   Int64SmallAxisBefore(ordered, order[left], order[pivot])) {
                ++left;
            }
            do {
                --right;
            } while (right > pivot &&
                     Int64SmallAxisBefore(ordered, order[pivot], order[right]));
            if (left >= right) {
                return left;
            }
            Int64SmallAxisSwap(order, left, right);
            ++left;
        }
    }

    __aicore__ inline void Int64SmallAxisInsertionSort(
        uint8_t* order, const uint64_t* ordered,
        uint32_t first, uint32_t last) const
    {
        for (uint32_t position = first + 1U; position < last; ++position) {
            const uint8_t value = order[position];
            uint32_t destination = position;
            while (destination > first &&
                   Int64SmallAxisBefore(ordered, value, order[destination - 1U])) {
                order[destination] = order[destination - 1U];
                --destination;
            }
            order[destination] = value;
        }
    }

    __aicore__ inline void Int64SmallAxisSelectNth(
        uint8_t* order, const uint64_t* ordered,
        uint32_t nth, uint32_t axisSize) const
    {
        uint32_t first = 0U;
        uint32_t last = axisSize;
        uint32_t depthLimit = FloorLog2(axisSize) * 2U;
        while (last - first > 3U) {
            if (depthLimit == 0U) {
                // The small-axis range is bounded, so fully order the
                // remaining selection interval as the guaranteed-progress
                // fallback for adversarial value distributions.
                Int64SmallAxisInsertionSort(order, ordered, first, last);
                return;
            }
            --depthLimit;
            const uint32_t middle = first + (last - first) / 2U;
            Int64SmallAxisMoveMedianToFirst(
                order, ordered, first, first + 1U, middle, last - 1U);
            const uint32_t cut = Int64SmallAxisPartition(order, ordered, first, last);
            if (cut <= nth) {
                first = cut;
            } else {
                last = cut;
            }
        }
        Int64SmallAxisInsertionSort(order, ordered, first, last);
    }

    template <uint32_t Position, uint32_t AxisCapacity>
    __aicore__ __attribute__((always_inline)) inline void LoadInt64DenseAxis(
        __ubuf__ const uint32_t* localInputPtr, uint64_t* ordered,
        uint8_t* order, uint32_t inputWordOffset, uint32_t axisSize)
    {
        if (Position < axisSize) {
            const uint32_t inputWord = inputWordOffset + Position * 2U;
            const uint64_t raw =
                (static_cast<uint64_t>(localInputPtr[inputWord + 1U]) << 32U) |
                localInputPtr[inputWord];
            ordered[Position] = raw ^ 0x8000000000000000ULL;
            order[Position] = static_cast<uint8_t>(Position);
        }
        if constexpr (Position + 1U < AxisCapacity) {
            LoadInt64DenseAxis<Position + 1U, AxisCapacity>(
                localInputPtr, ordered, order, inputWordOffset, axisSize);
        }
    }

    template <uint32_t Position, uint32_t AxisCapacity>
    __aicore__ __attribute__((always_inline)) inline void LoadInt64DenseAxisCapacity(
        __ubuf__ const uint32_t* localInputPtr, uint64_t* ordered,
        uint8_t* order, uint32_t inputWordOffset)
    {
        // The dense bucket's batched UB buffer always leaves at least one
        // capacity-width tail.  Loading the complete register capacity avoids
        // a per-element bounds branch; selection still uses the runtime axis
        // length, so tail entries are never candidates.
        const uint32_t inputWord = inputWordOffset + Position * 2U;
        const uint64_t raw =
            (static_cast<uint64_t>(localInputPtr[inputWord + 1U]) << 32U) |
            localInputPtr[inputWord];
        ordered[Position] = raw ^ 0x8000000000000000ULL;
        order[Position] = static_cast<uint8_t>(Position);
        if constexpr (Position + 1U < AxisCapacity) {
            LoadInt64DenseAxisCapacity<Position + 1U, AxisCapacity>(
                localInputPtr, ordered, order, inputWordOffset);
        }
    }

    template <uint32_t Position, uint32_t AxisCapacity>
    __aicore__ __attribute__((always_inline)) inline void StageInt64DenseOutput(
        __ubuf__ uint32_t* stagedValuePtr, __ubuf__ int32_t* stagedIndexPtr,
        const uint64_t* ordered, const uint8_t* order, uint32_t outputBase,
        uint32_t outputK)
    {
        if (Position < outputK) {
            const uint8_t source = order[Position];
            const uint64_t raw = ordered[source] ^ 0x8000000000000000ULL;
            stagedValuePtr[outputBase * 2U + Position * 2U] =
                static_cast<uint32_t>(raw);
            stagedValuePtr[outputBase * 2U + Position * 2U + 1U] =
                static_cast<uint32_t>(raw >> 32U);
            stagedIndexPtr[outputBase + Position] = static_cast<int32_t>(source);
        }
        if constexpr (Position + 1U < AxisCapacity) {
            StageInt64DenseOutput<Position + 1U, AxisCapacity>(
                stagedValuePtr, stagedIndexPtr, ordered, order, outputBase, outputK);
        }
    }

    template <uint32_t Position, uint32_t OutputCapacity>
    __aicore__ __attribute__((always_inline)) inline void StageInt64DenseOutputCapacity(
        __ubuf__ uint32_t* stagedValuePtr, __ubuf__ int32_t* stagedIndexPtr,
        const uint64_t* ordered, const uint8_t* order, uint32_t outputBase)
    {
        // Staging beyond runtime k is harmless: rows are packed at runtime-k
        // strides, later rows overwrite the overlap, and MTE3 copies only the
        // valid prefix.  This keeps every supported k on one unrolled path.
        const uint8_t source = order[Position];
        const uint64_t raw = ordered[source] ^ 0x8000000000000000ULL;
        stagedValuePtr[outputBase * 2U + Position * 2U] =
            static_cast<uint32_t>(raw);
        stagedValuePtr[outputBase * 2U + Position * 2U + 1U] =
            static_cast<uint32_t>(raw >> 32U);
        stagedIndexPtr[outputBase + Position] = static_cast<int32_t>(source);
        if constexpr (Position + 1U < OutputCapacity) {
            StageInt64DenseOutputCapacity<Position + 1U, OutputCapacity>(
                stagedValuePtr, stagedIndexPtr, ordered, order, outputBase);
        }
    }

    template <uint32_t AxisCapacity, uint32_t OutputCapacity = 0U,
              bool USE_STATIC_AXIS = false, bool USE_STATIC_OUTPUT = false>
    __aicore__ inline void ProcessInt64SmallAxisImpl()
    {
        const uint32_t axisSize = USE_STATIC_AXIS ? AxisCapacity : dimSize_;
        const uint32_t outputK = USE_STATIC_OUTPUT ? OutputCapacity : topK_;
        LocalTensor<uint32_t> stagedValues = int64OutputValueBuffer_.Get<uint32_t>();
        LocalTensor<int32_t> stagedIndices = int64OutputIndexBuffer_.Get<int32_t>();
        __ubuf__ uint32_t* const localInputPtr =
            reinterpret_cast<__ubuf__ uint32_t*>(localInputWords_.GetPhyAddr());
        __ubuf__ uint32_t* const stagedValuePtr =
            reinterpret_cast<__ubuf__ uint32_t*>(stagedValues.GetPhyAddr());
        __ubuf__ int32_t* const stagedIndexPtr =
            reinterpret_cast<__ubuf__ int32_t*>(stagedIndices.GetPhyAddr());
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        const uint32_t rowsPerBlock = rowsPerBlock_;
        const uint32_t rowBegin = blockIdx * rowsPerBlock;
        uint32_t rowEnd = rowBegin + rowsPerBlock;
        if (rowEnd > totalRows_) {
            rowEnd = totalRows_;
        }
        const uint32_t rowsPerOutputBatch = rowsPerOutputBatch_;
        for (uint32_t batchBegin = rowBegin; batchBegin < rowEnd;
             batchBegin += rowsPerOutputBatch) {
            uint32_t batchRows = rowEnd - batchBegin;
            if (batchRows > rowsPerOutputBatch) {
                batchRows = rowsPerOutputBatch;
            }
            LoadLocalInput(InputBase(batchBegin), batchRows);
            for (uint32_t batchRow = 0U; batchRow < batchRows; ++batchRow) {
                uint64_t ordered[AxisCapacity];
                uint8_t order[AxisCapacity];
                localInputWordOffset_ = batchRow * axisSize * 2U;
                if constexpr (USE_STATIC_AXIS) {
#pragma unroll
                    for (uint32_t inputPos = 0U;
                         inputPos < AxisCapacity; ++inputPos) {
                        const uint32_t inputWord =
                            localInputWordOffset_ + inputPos * 2U;
                        const uint64_t raw =
                            (static_cast<uint64_t>(localInputPtr[inputWord + 1U]) << 32U) |
                            localInputPtr[inputWord];
                        ordered[inputPos] = raw ^ 0x8000000000000000ULL;
                        order[inputPos] = static_cast<uint8_t>(inputPos);
                    }
                } else if constexpr (OutputCapacity != 0U) {
                    LoadInt64DenseAxisCapacity<0U, AxisCapacity>(
                        localInputPtr, ordered, order, localInputWordOffset_);
                } else {
                    LoadInt64DenseAxis<0U, AxisCapacity>(
                        localInputPtr, ordered, order,
                        localInputWordOffset_, axisSize);
                }
                // Keep the same select_nth and prefix-sort behavior as the
                // generic path. In particular, this preserves its boundary
                // tie/index semantics instead of imposing a stable full-row
                // order on equal int64 values.
                Int64SmallAxisSelectNth(
                    order, ordered, outputK - 1U, axisSize);
                Int64SmallAxisInsertionSort(order, ordered, 0U, outputK - 1U);
                const uint32_t outputBase = batchRow * outputK;
                if constexpr (USE_STATIC_OUTPUT) {
#pragma unroll
                    for (uint32_t outputPos = 0U;
                         outputPos < OutputCapacity; ++outputPos) {
                        const uint8_t source = order[outputPos];
                        const uint64_t raw =
                            ordered[source] ^ 0x8000000000000000ULL;
                        stagedValuePtr[outputBase * 2U + outputPos * 2U] =
                            static_cast<uint32_t>(raw);
                        stagedValuePtr[outputBase * 2U + outputPos * 2U + 1U] =
                            static_cast<uint32_t>(raw >> 32U);
                        stagedIndexPtr[outputBase + outputPos] =
                            static_cast<int32_t>(source);
                    }
                } else if constexpr (OutputCapacity != 0U) {
                    StageInt64DenseOutputCapacity<0U, OutputCapacity>(
                        stagedValuePtr, stagedIndexPtr, ordered, order, outputBase);
                } else {
                    StageInt64DenseOutput<0U, AxisCapacity>(
                        stagedValuePtr, stagedIndexPtr, ordered, order,
                        outputBase, outputK);
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            const uint32_t valueWords = batchRows * outputK * 2U;
            const uint32_t indexWords = batchRows * outputK;
            if ((valueWords & 7U) == 0U) {
                DataCopy(
                    valueWords_[static_cast<uint64_t>(batchBegin) * outputK * 2U],
                    stagedValues, valueWords);
            } else {
                const DataCopyExtParams valueCopy{
                    1U, valueWords * static_cast<uint32_t>(sizeof(uint32_t)),
                    0U, 0U, 0U};
                DataCopyPad(
                    valueWords_[static_cast<uint64_t>(batchBegin) * outputK * 2U],
                    stagedValues, valueCopy);
            }
            if ((indexWords & 7U) == 0U) {
                DataCopy(indices_[static_cast<uint64_t>(batchBegin) * outputK],
                         stagedIndices, indexWords);
            } else {
                const DataCopyExtParams indexCopy{
                    1U, indexWords * static_cast<uint32_t>(sizeof(int32_t)),
                    0U, 0U, 0U};
                DataCopyPad(indices_[static_cast<uint64_t>(batchBegin) * outputK],
                            stagedIndices, indexCopy);
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    __aicore__ inline void ProcessInt64SmallAxis()
    {
        // Twelve int64 elements occupy three 32-byte input blocks.  Keep
        // this compact working set separate from the wider, still-small
        // axis path so the local selection state remains register-resident.
        if (dimSize_ <= INT64_COMPACT_AXIS_CAPACITY) {
            ProcessInt64SmallAxisImpl<INT64_COMPACT_AXIS_CAPACITY>();
            return;
        }
        ProcessInt64SmallAxisImpl<INT64_SMALL_AXIS_CAPACITY>();
    }

    __aicore__ inline void BuildSignedGeMask(
        LocalTensor<int32_t> dst, LocalTensor<int32_t> lhs,
        LocalTensor<int32_t> rhs, LocalTensor<int32_t> tmp0,
        LocalTensor<int32_t> tmp1, LocalTensor<int32_t> tmp2,
        LocalTensor<int32_t> tmp3, uint32_t count)
    {
        // Correct the wrapped subtraction sign when lhs-rhs has signed overflow.
        Sub(tmp0, lhs, rhs, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        XorInt32(tmp1, lhs, rhs, tmp2, count);
        XorInt32(tmp2, lhs, tmp0, tmp3, count);
        AndInt32(tmp3, tmp1, tmp2, count);
        PipeBarrier<PIPE_V>();
        XorInt32(tmp1, tmp0, tmp3, tmp2, count);
        ShiftRight(tmp1, tmp1, static_cast<int32_t>(31), static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        NotInt32(dst, tmp1, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SelectByMask(
        LocalTensor<int32_t> dst, LocalTensor<int32_t> candidate,
        LocalTensor<int32_t> mask, LocalTensor<int32_t> invertedMask,
        LocalTensor<int32_t> tmp0, LocalTensor<int32_t> tmp1, uint32_t count)
    {
        AndInt32(tmp0, candidate, mask, count);
        AndInt32(tmp1, dst, invertedMask, count);
        PipeBarrier<PIPE_V>();
        OrInt32(dst, tmp0, tmp1, count);
        PipeBarrier<PIPE_V>();
    }

    // For short contiguous int64 axes, sort the same axis position across a
    // tile of rows in parallel. This route is selected from axis extent,
    // output density, and row count rather than from a concrete shape. Rows
    // containing an equal value are replayed by the scalar select_nth path,
    // because that path defines the required equal-key permutation.
    __aicore__ inline void ProcessVectorInt64SmallAxis()
    {
        LocalTensor<uint32_t> scratch = int64VectorScratchBuffer_.Get<uint32_t>();
        LocalTensor<uint32_t> low[INT64_COMPACT_AXIS_CAPACITY];
        LocalTensor<int32_t> high[INT64_COMPACT_AXIS_CAPACITY];
        LocalTensor<int32_t> source[INT64_COMPACT_AXIS_CAPACITY];
        for (uint32_t axis = 0U; axis < INT64_COMPACT_AXIS_CAPACITY; ++axis) {
            low[axis] = scratch[axis * INT64_SMALL_AXIS_VECTOR_ROWS];
            high[axis] = scratch[(INT64_COMPACT_AXIS_CAPACITY + axis) *
                                 INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
            source[axis] = scratch[(2U * INT64_COMPACT_AXIS_CAPACITY + axis) *
                                   INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        }
        LocalTensor<int32_t> gatherOffsetSigned =
            scratch[36U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> gatherOffset = gatherOffsetSigned.ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> selectMask =
            scratch[37U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp0 =
            scratch[38U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp1 =
            scratch[39U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp2 =
            scratch[40U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp3 =
            scratch[41U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> highGe =
            scratch[42U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> reverseHighGe =
            scratch[43U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> highEqual =
            scratch[44U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> candidateLowSigned =
            scratch[45U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> bestLowSigned =
            scratch[46U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> lowGe =
            scratch[47U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> invertedMask =
            scratch[48U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> signBit =
            scratch[49U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> reverseLowGe =
            scratch[50U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tieMask =
            scratch[51U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> fullEqual =
            scratch[52U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> swapLow = scratch[53U * INT64_SMALL_AXIS_VECTOR_ROWS];
        LocalTensor<int32_t> swapHigh =
            scratch[54U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> swapIndex =
            scratch[55U * INT64_SMALL_AXIS_VECTOR_ROWS].ReinterpretCast<int32_t>();

        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        const uint32_t rowsPerBlock = (rowsPerBlock_ + 31U) / 32U * 32U;
        const uint32_t rowBegin = blockIdx * rowsPerBlock;
        uint32_t rowEnd = rowBegin + rowsPerBlock;
        if (rowEnd > totalRows_) {
            rowEnd = totalRows_;
        }

        for (uint32_t tileBegin = rowBegin; tileBegin < rowEnd;
             tileBegin += INT64_SMALL_AXIS_VECTOR_ROWS) {
            uint32_t tileRows = rowEnd - tileBegin;
            if (tileRows > INT64_SMALL_AXIS_VECTOR_ROWS) {
                tileRows = INT64_SMALL_AXIS_VECTOR_ROWS;
            }
            // Most vector instructions consume a whole eight-int32 repeat.
            // Keep the logical tail length for scalar stores, but pad the
            // vector lane count so the final partial repeat cannot leave the
            // last row with stale temporary data.
            const uint32_t validTileRows = tileRows;
            tileRows = (tileRows + 7U) / 8U * 8U;
            LoadLocalInput(InputBase(tileBegin), validTileRows);
            const uint32_t validInputWords = validTileRows * dimSize_ * 2U;
            // LoadLocalInput already pads through alignedInputWords. Start
            // the explicit vector padding there: LocalTensor offsets must be
            // 32B aligned.
            const uint32_t alignedInputWords = (validInputWords + 7U) / 8U * 8U;
            const uint32_t paddedInputWords = tileRows * dimSize_ * 2U - alignedInputWords;
            if (paddedInputWords != 0U) {
                Duplicate<uint32_t>(localInputWords_[alignedInputWords], 0U, paddedInputWords);
                PipeBarrier<PIPE_V>();
            }
            ArithProgression<int32_t>(
                gatherOffsetSigned, 0, static_cast<int32_t>(dimSize_ * sizeof(int64_t)),
                static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
            for (uint32_t axis = 0U; axis < dimSize_; ++axis) {
                const uint32_t valueBase = axis * sizeof(int64_t);
                Gather(low[axis], localInputWords_, gatherOffset, valueBase, tileRows);
                Gather(high[axis], localInputWords_.ReinterpretCast<int32_t>(), gatherOffset,
                       valueBase + sizeof(uint32_t), tileRows);
                Duplicate<int32_t>(source[axis], static_cast<int32_t>(axis), tileRows);
            }
            Duplicate<int32_t>(signBit, static_cast<int32_t>(0x80000000U), tileRows);
            Duplicate<int32_t>(tieMask, 0, tileRows);
            PipeBarrier<PIPE_V>();

            // Stable bubble sort: the right item moves left only when it is
            // strictly larger. Any equality is recorded for scalar replay.
            for (uint32_t pass = 0U; pass + 1U < dimSize_; ++pass) {
                for (uint32_t axis = 0U; axis + 1U < dimSize_ - pass; ++axis) {
                    const uint32_t next = axis + 1U;
                    BuildSignedGeMask(highGe, high[next], high[axis],
                                      tmp0, tmp1, tmp2, tmp3, tileRows);
                    BuildSignedGeMask(reverseHighGe, high[axis], high[next],
                                      tmp0, tmp1, tmp2, tmp3, tileRows);
                    AndInt32(highEqual, highGe, reverseHighGe, tileRows);
                    PipeBarrier<PIPE_V>();
                    XorInt32(candidateLowSigned, low[next].ReinterpretCast<int32_t>(),
                             signBit, tmp0, tileRows);
                    XorInt32(bestLowSigned, low[axis].ReinterpretCast<int32_t>(),
                             signBit, tmp0, tileRows);
                    BuildSignedGeMask(lowGe, candidateLowSigned, bestLowSigned,
                                      tmp0, tmp1, tmp2, tmp3, tileRows);
                    BuildSignedGeMask(reverseLowGe, bestLowSigned, candidateLowSigned,
                                      tmp0, tmp1, tmp2, tmp3, tileRows);
                    NotInt32(tmp0, highEqual, tileRows);
                    PipeBarrier<PIPE_V>();
                    AndInt32(tmp1, highGe, tmp0, tileRows);
                    AndInt32(tmp2, highEqual, lowGe, tileRows);
                    PipeBarrier<PIPE_V>();
                    OrInt32(selectMask, tmp1, tmp2, tileRows);
                    PipeBarrier<PIPE_V>();
                    AndInt32(tmp0, lowGe, reverseLowGe, tileRows);
                    PipeBarrier<PIPE_V>();
                    AndInt32(fullEqual, highEqual, tmp0, tileRows);
                    OrInt32(tieMask, tieMask, fullEqual, tileRows);
                    NotInt32(tmp0, fullEqual, tileRows);
                    PipeBarrier<PIPE_V>();
                    AndInt32(selectMask, selectMask, tmp0, tileRows);
                    NotInt32(invertedMask, selectMask, tileRows);
                    PipeBarrier<PIPE_V>();

                    Adds(swapLow.ReinterpretCast<int32_t>(),
                         low[axis].ReinterpretCast<int32_t>(), static_cast<int32_t>(0), tileRows);
                    Adds(swapHigh, high[axis], static_cast<int32_t>(0), tileRows);
                    Adds(swapIndex, source[axis], static_cast<int32_t>(0), tileRows);
                    PipeBarrier<PIPE_V>();
                    SelectByMask(high[axis], high[next], selectMask, invertedMask,
                                 tmp0, tmp1, tileRows);
                    SelectByMask(low[axis].ReinterpretCast<int32_t>(),
                                 low[next].ReinterpretCast<int32_t>(), selectMask, invertedMask,
                                 tmp0, tmp1, tileRows);
                    SelectByMask(source[axis], source[next], selectMask, invertedMask,
                                 tmp0, tmp1, tileRows);
                    SelectByMask(high[next], swapHigh, selectMask, invertedMask,
                                 tmp0, tmp1, tileRows);
                    SelectByMask(low[next].ReinterpretCast<int32_t>(),
                                 swapLow.ReinterpretCast<int32_t>(), selectMask, invertedMask,
                                 tmp0, tmp1, tileRows);
                    SelectByMask(source[next], swapIndex, selectMask, invertedMask,
                                 tmp0, tmp1, tileRows);
                }
            }

            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            for (uint32_t tileRow = 0U; tileRow < validTileRows; ++tileRow) {
                const uint32_t outputRow = tileBegin + tileRow;
                if (tieMask.GetValue(tileRow) != 0) {
                    localInputWordOffset_ = tileRow * dimSize_ * 2U;
                    ComputeRow(outputRow, true);
                    continue;
                }
                const uint64_t outputWord = static_cast<uint64_t>(outputRow) * topK_ * 2U;
                const uint64_t outputIndex = static_cast<uint64_t>(outputRow) * topK_;
                for (uint32_t outputPos = 0U; outputPos < topK_; ++outputPos) {
                    valueWords_.SetValue(outputWord + outputPos * 2U,
                                         low[outputPos].GetValue(tileRow));
                    valueWords_.SetValue(outputWord + outputPos * 2U + 1U,
                                         static_cast<uint32_t>(high[outputPos].GetValue(tileRow)));
                    indices_.SetValue(outputIndex + outputPos,
                                      source[outputPos].GetValue(tileRow));
                }
            }
        }
        if (rowBegin < rowEnd) {
            DataCacheCleanAndInvalid<T,
                                     CacheLine::ENTIRE_DATA_CACHE,
                                     DcciDst::CACHELINE_OUT>(values_);
            DataCacheCleanAndInvalid<int32_t,
                                     CacheLine::ENTIRE_DATA_CACHE,
                                     DcciDst::CACHELINE_OUT>(indices_);
        }
    }

    template <uint32_t InputPos, bool CHECK_BOUNDS>
    __aicore__ __attribute__((always_inline)) inline void ReduceCompactInt64TopOne(
        LocalTensor<uint32_t> gatherOffset, LocalTensor<uint32_t> candidateLow,
        LocalTensor<uint32_t> bestLow, LocalTensor<int32_t> candidateIndex,
        LocalTensor<int32_t> bestIndex, LocalTensor<int32_t> tmp0,
        LocalTensor<int32_t> tmp1, LocalTensor<int32_t> tmp2,
        LocalTensor<int32_t> tmp3, LocalTensor<int32_t> fullEqual,
        LocalTensor<int32_t> invertedMask, LocalTensor<int32_t> tieMask,
        uint32_t tileRows)
    {
        if (!CHECK_BOUNDS || InputPos < dimSize_) {
            constexpr uint32_t valueBase = InputPos * sizeof(int64_t);
            Gather(candidateLow, localInputWords_, gatherOffset, valueBase, tileRows);
            Duplicate<int32_t>(candidateIndex, static_cast<int32_t>(InputPos), tileRows);
            PipeBarrier<PIPE_V>();
            Sub(tmp0, candidateLow.ReinterpretCast<int32_t>(),
                bestLow.ReinterpretCast<int32_t>(), static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
            Sub(tmp1, tmp3, tmp0, static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
            OrInt32(tmp2, tmp0, tmp1, tileRows);
            ShiftRight(tmp1, tmp1, static_cast<int32_t>(31), tileRows);
            PipeBarrier<PIPE_V>();
            ShiftRight(tmp2, tmp2, static_cast<int32_t>(31), tileRows);
            PipeBarrier<PIPE_V>();
            NotInt32(fullEqual, tmp2, tileRows);
            NotInt32(invertedMask, tmp1, tileRows);
            PipeBarrier<PIPE_V>();
            AndInt32(tmp0, tieMask, invertedMask, tileRows);
            PipeBarrier<PIPE_V>();
            OrInt32(tieMask, tmp0, fullEqual, tileRows);
            Max<int32_t>(bestLow.ReinterpretCast<int32_t>(),
                         bestLow.ReinterpretCast<int32_t>(),
                         candidateLow.ReinterpretCast<int32_t>(),
                         static_cast<int32_t>(tileRows));
            SelectByMask(bestIndex, candidateIndex, tmp1, invertedMask,
                         tmp0, tmp2, tileRows);
        }
        if constexpr (InputPos + 1U < INT64_TOP_ONE_AXIS_CAPACITY) {
            ReduceCompactInt64TopOne<InputPos + 1U, CHECK_BOUNDS>(
                gatherOffset, candidateLow, bestLow, candidateIndex, bestIndex,
                tmp0, tmp1, tmp2, tmp3, fullEqual, invertedMask, tieMask, tileRows);
        }
    }

    // Sort one pair of int64 vectors in descending order.  The comparison is
    // strict so equal values retain their original order, matching the stable
    // ordering of the scalar insertion-sort fallback.
    template <bool USE_FULL_AXIS_CAPACITY>
    __aicore__ inline void ProcessVectorInt64TopOne()
    {
        const uint32_t axisSize = USE_FULL_AXIS_CAPACITY
            ? INT64_TOP_ONE_AXIS_CAPACITY : dimSize_;
        constexpr uint32_t vectorTileCapacity = USE_INT64_TOP_ONE_CAPACITY
            ? INT64_TOP_ONE_VECTOR_TILE_ROWS
            : INT64_VECTOR_TILE_ROWS;
        constexpr uint32_t candidateIndexSlot = USE_INT64_TOP_ONE_CAPACITY ? 5U : 6U;
        constexpr uint32_t selectMaskSlot = USE_INT64_TOP_ONE_CAPACITY ? 6U : 7U;
        constexpr uint32_t tmp0Slot = USE_INT64_TOP_ONE_CAPACITY ? 6U : 8U;
        constexpr uint32_t tmp1Slot = USE_INT64_TOP_ONE_CAPACITY ? 7U : 9U;
        constexpr uint32_t tmp2Slot = USE_INT64_TOP_ONE_CAPACITY ? 8U : 10U;
        constexpr uint32_t tmp3Slot = USE_INT64_TOP_ONE_CAPACITY ? 10U : 11U;
        constexpr uint32_t highGeSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 12U;
        constexpr uint32_t reverseHighGeSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 13U;
        constexpr uint32_t highEqualSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 14U;
        constexpr uint32_t candidateLowSignedSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 15U;
        constexpr uint32_t bestLowSignedSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 16U;
        constexpr uint32_t lowGeSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 17U;
        constexpr uint32_t invertedMaskSlot = USE_INT64_TOP_ONE_CAPACITY ? 9U : 18U;
        constexpr uint32_t signBitSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 19U;
        constexpr uint32_t reverseLowGeSlot = USE_INT64_TOP_ONE_CAPACITY ? 0U : 20U;
        constexpr uint32_t tieMaskSlot = USE_INT64_TOP_ONE_CAPACITY ? 12U : 21U;
        constexpr uint32_t fullEqualSlot = USE_INT64_TOP_ONE_CAPACITY ? 13U : 22U;
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t rowsPerBlock = (rowsPerBlock_ + 31U) / 32U * 32U;
        const uint32_t rowBegin = blockIdx * rowsPerBlock;
        uint32_t rowEnd = rowBegin + rowsPerBlock;
        if (rowEnd > totalRows_) {
            rowEnd = totalRows_;
        }

        LocalTensor<uint32_t> scratch = int64VectorScratchBuffer_.Get<uint32_t>();
        LocalTensor<int32_t> gatherOffsetSigned = scratch.ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> gatherOffset = gatherOffsetSigned.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> bestLow = scratch[vectorTileCapacity];
        LocalTensor<int32_t> bestHigh =
            scratch[2U * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> bestIndex =
            scratch[3U * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> candidateLow = scratch[4U * vectorTileCapacity];
        LocalTensor<int32_t> candidateHigh =
            scratch[5U * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> candidateIndex =
            scratch[candidateIndexSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> selectMask =
            scratch[selectMaskSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp0 =
            scratch[tmp0Slot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp1 =
            scratch[tmp1Slot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp2 =
            scratch[tmp2Slot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tmp3 =
            scratch[tmp3Slot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> highGe =
            scratch[highGeSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> reverseHighGe =
            scratch[reverseHighGeSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> highEqual =
            scratch[highEqualSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> candidateLowSigned =
            scratch[candidateLowSignedSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> bestLowSigned =
            scratch[bestLowSignedSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> lowGe =
            scratch[lowGeSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> invertedMask =
            scratch[invertedMaskSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> signBit =
            scratch[signBitSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> reverseLowGe =
            scratch[reverseLowGeSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> tieMask =
            scratch[tieMaskSlot * vectorTileCapacity].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> fullEqual =
            scratch[fullEqualSlot * vectorTileCapacity].ReinterpretCast<int32_t>();

        uint32_t vectorTileRows = vectorTileCapacity;
        if constexpr (!USE_INT64_TOP_ONE_CAPACITY) {
            vectorTileRows = LOCAL_INPUT_CAPACITY / axisSize;
        }
        if (vectorTileRows > vectorTileCapacity) {
            vectorTileRows = vectorTileCapacity;
        }
        for (uint32_t tileBegin = rowBegin; tileBegin < rowEnd;
             tileBegin += vectorTileRows) {
            uint32_t tileRows = rowEnd - tileBegin;
            if (tileRows > vectorTileRows) {
                tileRows = vectorTileRows;
            }
            if constexpr (USE_INT64_TOP_ONE_CAPACITY) {
                LoadLocalInputForVector(
                    static_cast<uint64_t>(tileBegin) * axisSize,
                    tileRows, axisSize);
            } else {
                LoadLocalInput(InputBase(tileBegin), tileRows);
            }
            ArithProgression<int32_t>(
                gatherOffsetSigned, 0, static_cast<int32_t>(axisSize * sizeof(int64_t)),
                static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
            Gather(bestLow, localInputWords_, gatherOffset, 0U, tileRows);
            Duplicate<int32_t>(bestIndex, 0, tileRows);
            Duplicate<int32_t>(tieMask, 0, tileRows);
            if constexpr (!USE_INT64_TOP_ONE_CAPACITY) {
                Gather(bestHigh, localInputWords_.ReinterpretCast<int32_t>(), gatherOffset,
                       sizeof(uint32_t), tileRows);
                Duplicate<int32_t>(signBit, static_cast<int32_t>(0x80000000U), tileRows);
            }
            PipeBarrier<PIPE_V>();

            if constexpr (USE_INT64_TOP_ONE_CAPACITY) {
                Duplicate<int32_t>(tmp3, 0, tileRows);
                PipeBarrier<PIPE_V>();
                if constexpr (USE_FULL_AXIS_CAPACITY) {
                    for (uint32_t inputPos = 1U;
                         inputPos < INT64_TOP_ONE_AXIS_CAPACITY; ++inputPos) {
                        const uint32_t valueBase = inputPos * sizeof(int64_t);
                        Gather(candidateLow, localInputWords_, gatherOffset,
                               valueBase, tileRows);
                        Duplicate<int32_t>(candidateIndex,
                                           static_cast<int32_t>(inputPos), tileRows);
                        PipeBarrier<PIPE_V>();
                        Sub(tmp0, candidateLow.ReinterpretCast<int32_t>(),
                            bestLow.ReinterpretCast<int32_t>(),
                            static_cast<int32_t>(tileRows));
                        PipeBarrier<PIPE_V>();
                        Sub(tmp1, tmp3, tmp0, static_cast<int32_t>(tileRows));
                        PipeBarrier<PIPE_V>();
                        OrInt32(tmp2, tmp0, tmp1, tileRows);
                        ShiftRight(tmp1, tmp1, static_cast<int32_t>(31), tileRows);
                        PipeBarrier<PIPE_V>();
                        ShiftRight(tmp2, tmp2, static_cast<int32_t>(31), tileRows);
                        PipeBarrier<PIPE_V>();
                        NotInt32(fullEqual, tmp2, tileRows);
                        NotInt32(invertedMask, tmp1, tileRows);
                        PipeBarrier<PIPE_V>();
                        AndInt32(tmp0, tieMask, invertedMask, tileRows);
                        PipeBarrier<PIPE_V>();
                        OrInt32(tieMask, tmp0, fullEqual, tileRows);
                        Max<int32_t>(bestLow.ReinterpretCast<int32_t>(),
                                     bestLow.ReinterpretCast<int32_t>(),
                                     candidateLow.ReinterpretCast<int32_t>(),
                                     static_cast<int32_t>(tileRows));
                        SelectByMask(bestIndex, candidateIndex, tmp1, invertedMask,
                                     tmp0, tmp2, tileRows);
                    }
                } else {
                    ReduceCompactInt64TopOne<1U, true>(
                        gatherOffset, candidateLow, bestLow, candidateIndex, bestIndex,
                        tmp0, tmp1, tmp2, tmp3, fullEqual, invertedMask, tieMask, tileRows);
                }
            }

            if constexpr (USE_INT64_TOP_ONE_CAPACITY) {
                // high == low >> 30 proves every value is in
                // [-2^30, 2^30), so candidate-best cannot overflow int32.
                ShiftRight(bestHigh, bestLow.ReinterpretCast<int32_t>(),
                           static_cast<int32_t>(31), tileRows);
                PipeBarrier<PIPE_V>();
            } else {
#pragma unroll 8
              for (uint32_t inputPos = 1U; inputPos < dimSize_; ++inputPos) {
                const uint32_t valueBase = inputPos * sizeof(int64_t);
                Gather(candidateLow, localInputWords_, gatherOffset, valueBase, tileRows);
                Gather(candidateHigh, localInputWords_.ReinterpretCast<int32_t>(),
                       gatherOffset, valueBase + sizeof(uint32_t), tileRows);
                Duplicate<int32_t>(candidateIndex, static_cast<int32_t>(inputPos), tileRows);
                PipeBarrier<PIPE_V>();

                BuildSignedGeMask(highGe, candidateHigh, bestHigh,
                                  tmp0, tmp1, tmp2, tmp3, tileRows);
                BuildSignedGeMask(reverseHighGe, bestHigh, candidateHigh,
                                  tmp0, tmp1, tmp2, tmp3, tileRows);
                AndInt32(highEqual, highGe, reverseHighGe, tileRows);
                PipeBarrier<PIPE_V>();
                XorInt32(candidateLowSigned, candidateLow.ReinterpretCast<int32_t>(),
                         signBit, tmp0, tileRows);
                XorInt32(bestLowSigned, bestLow.ReinterpretCast<int32_t>(),
                         signBit, tmp0, tileRows);
                BuildSignedGeMask(lowGe, candidateLowSigned, bestLowSigned,
                                  tmp0, tmp1, tmp2, tmp3, tileRows);
                BuildSignedGeMask(reverseLowGe, bestLowSigned, candidateLowSigned,
                                  tmp0, tmp1, tmp2, tmp3, tileRows);

                NotInt32(tmp0, highEqual, tileRows);
                PipeBarrier<PIPE_V>();
                AndInt32(tmp1, highGe, tmp0, tileRows);
                AndInt32(tmp2, highEqual, lowGe, tileRows);
                PipeBarrier<PIPE_V>();
                OrInt32(selectMask, tmp1, tmp2, tileRows);
                PipeBarrier<PIPE_V>();

                AndInt32(tmp0, lowGe, reverseLowGe, tileRows);
                PipeBarrier<PIPE_V>();
                AndInt32(fullEqual, highEqual, tmp0, tileRows);
                PipeBarrier<PIPE_V>();
                NotInt32(tmp0, fullEqual, tileRows);
                PipeBarrier<PIPE_V>();
                AndInt32(tmp1, selectMask, tmp0, tileRows);
                PipeBarrier<PIPE_V>();

                NotInt32(tmp0, tmp1, tileRows);
                PipeBarrier<PIPE_V>();
                AndInt32(tmp2, tieMask, tmp0, tileRows);
                PipeBarrier<PIPE_V>();
                OrInt32(tieMask, tmp2, fullEqual, tileRows);
                NotInt32(invertedMask, tmp1, tileRows);
                PipeBarrier<PIPE_V>();
                SelectByMask(bestHigh, candidateHigh, tmp1, invertedMask,
                             tmp0, tmp2, tileRows);
                SelectByMask(bestLow.ReinterpretCast<int32_t>(),
                             candidateLow.ReinterpretCast<int32_t>(), tmp1,
                             invertedMask, tmp0, tmp2, tileRows);
                SelectByMask(bestIndex, candidateIndex, tmp1, invertedMask,
                             tmp0, tmp2, tileRows);
              }
            }

            if constexpr (USE_INT64_TOP_ONE_CAPACITY) {
                // Candidate low/high storage is dead after the reduction.
                // Reuse those two slots for interleaved int64 output and
                // write the already-contiguous best-index slot directly.
                LocalTensor<uint32_t> stagedValues =
                    scratch[4U * vectorTileCapacity];
                LocalTensor<int32_t> stagedIndices = bestIndex;
                // Build the low/high interleave gather map directly.  The
                // base byte offsets are 2*q; only odd lanes need the constant
                // jump from bestLow[] into the adjacent bestHigh[] slab.
                const uint32_t outputWordCount = tileRows * 2U;
                const uint32_t alignedOutputWordCount =
                    (outputWordCount + 63U) / 64U * 64U;
                LocalTensor<int32_t> outputOffsetSigned =
                    scratch[6U * vectorTileCapacity].ReinterpretCast<int32_t>();
                LocalTensor<uint32_t> outputOffset =
                    outputOffsetSigned.ReinterpretCast<uint32_t>();
                ArithProgression<int32_t>(
                    outputOffsetSigned, 0, 2,
                    static_cast<int32_t>(alignedOutputWordCount));
                PipeBarrier<PIPE_V>();
                uint64_t oddLaneMask[2] = {0xAAAAAAAAAAAAAAAAULL, 0ULL};
                const UnaryRepeatParams addOddParams{1U, 1U, 8U, 8U};
                Adds<int32_t>(
                    outputOffsetSigned, outputOffsetSigned,
                    static_cast<int32_t>(
                        vectorTileCapacity * sizeof(uint32_t) - 2U),
                    oddLaneMask,
                    static_cast<uint8_t>(alignedOutputWordCount / 64U),
                    addOddParams);
                PipeBarrier<PIPE_V>();
                Gather(stagedValues, bestLow, outputOffset, 0U,
                       outputWordCount);
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);

                __ubuf__ uint64_t* const tiePairs =
                    reinterpret_cast<__ubuf__ uint64_t*>(tieMask.GetPhyAddr());
                uint32_t tileRow = 0U;
                for (; tileRow + 7U < tileRows; tileRow += 8U) {
                    const uint32_t pairIndex = tileRow / 2U;
                    const uint64_t pair0 = tiePairs[pairIndex];
                    const uint64_t pair1 = tiePairs[pairIndex + 1U];
                    const uint64_t pair2 = tiePairs[pairIndex + 2U];
                    const uint64_t pair3 = tiePairs[pairIndex + 3U];
                    if ((pair0 | pair1 | pair2 | pair3) == 0U) {
                        continue;
                    }
                    if (static_cast<uint32_t>(pair0) != 0U) {
                        localInputWordOffset_ = tileRow * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow);
                    }
                    if (static_cast<uint32_t>(pair0 >> 32U) != 0U) {
                        localInputWordOffset_ = (tileRow + 1U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 1U);
                    }
                    if (static_cast<uint32_t>(pair1) != 0U) {
                        localInputWordOffset_ = (tileRow + 2U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 2U);
                    }
                    if (static_cast<uint32_t>(pair1 >> 32U) != 0U) {
                        localInputWordOffset_ = (tileRow + 3U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 3U);
                    }
                    if (static_cast<uint32_t>(pair2) != 0U) {
                        localInputWordOffset_ = (tileRow + 4U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 4U);
                    }
                    if (static_cast<uint32_t>(pair2 >> 32U) != 0U) {
                        localInputWordOffset_ = (tileRow + 5U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 5U);
                    }
                    if (static_cast<uint32_t>(pair3) != 0U) {
                        localInputWordOffset_ = (tileRow + 6U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 6U);
                    }
                    if (static_cast<uint32_t>(pair3 >> 32U) != 0U) {
                        localInputWordOffset_ = (tileRow + 7U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 7U);
                    }
                }
                for (; tileRow + 3U < tileRows; tileRow += 4U) {
                    const uint32_t pairIndex = tileRow / 2U;
                    const uint64_t pair0 = tiePairs[pairIndex];
                    const uint64_t pair1 = tiePairs[pairIndex + 1U];
                    if ((pair0 | pair1) == 0U) {
                        continue;
                    }
                    if (static_cast<uint32_t>(pair0) != 0U) {
                        localInputWordOffset_ = tileRow * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow);
                    }
                    if (static_cast<uint32_t>(pair0 >> 32U) != 0U) {
                        localInputWordOffset_ = (tileRow + 1U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 1U);
                    }
                    if (static_cast<uint32_t>(pair1) != 0U) {
                        localInputWordOffset_ = (tileRow + 2U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 2U);
                    }
                    if (static_cast<uint32_t>(pair1 >> 32U) != 0U) {
                        localInputWordOffset_ = (tileRow + 3U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 3U);
                    }
                }
                if (tileRow + 1U < tileRows) {
                    const uint64_t pair = tiePairs[tileRow / 2U];
                    if (static_cast<uint32_t>(pair) != 0U) {
                        localInputWordOffset_ = tileRow * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow);
                    }
                    if (static_cast<uint32_t>(pair >> 32U) != 0U) {
                        localInputWordOffset_ = (tileRow + 1U) * axisSize * 2U;
                        ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow + 1U);
                    }
                    tileRow += 2U;
                }
                if (tileRow < tileRows && tieMask.GetValue(tileRow) != 0) {
                    localInputWordOffset_ = tileRow * axisSize * 2U;
                    ComputeInt32TopOneCapacityTieTo(stagedIndices, tileRow);
                }
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopy(valueWords_[static_cast<uint64_t>(tileBegin) * 2U],
                         stagedValues, tileRows * 2U);
                DataCopy(indices_[tileBegin], stagedIndices, tileRows);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                for (uint32_t tileRow = 0U; tileRow < tileRows; ++tileRow) {
                    const uint64_t outputRow =
                        static_cast<uint64_t>(tileBegin) + tileRow;
                    if (tieMask.GetValue(tileRow) != 0) {
                        localInputWordOffset_ = tileRow * axisSize * 2U;
                        ComputeRow(static_cast<uint32_t>(outputRow), true, true);
                        continue;
                    }
                    valueWords_.SetValue(outputRow * 2U, bestLow.GetValue(tileRow));
                    valueWords_.SetValue(
                        outputRow * 2U + 1U,
                        static_cast<uint32_t>(bestHigh.GetValue(tileRow)));
                    indices_.SetValue(outputRow, bestIndex.GetValue(tileRow));
                }
            }
        }
        if constexpr (!USE_INT64_TOP_ONE_CAPACITY) {
            if (rowBegin >= rowEnd) {
                return;
            }
            DataCacheCleanAndInvalid<T,
                                     CacheLine::ENTIRE_DATA_CACHE,
                                     DcciDst::CACHELINE_OUT>(values_);
        }
    }

    template <typename ValueT>
    __aicore__ inline int32_t CompareInt64TopOneCapacity(
        const ValueT* ordered, uint32_t left, uint32_t right) const
    {
        const ValueT leftValue = ordered[left];
        const ValueT rightValue = ordered[right];
        if (leftValue != rightValue) {
            return leftValue > rightValue ? 1 : -1;
        }
        return 0;
    }

    template <typename ValueT>
    __aicore__ inline bool Int64TopOneCapacityBefore(
        const ValueT* ordered, uint32_t left, uint32_t right) const
    {
        return CompareInt64TopOneCapacity(ordered, left, right) > 0;
    }

    template <typename ValueT>
    __aicore__ inline void Int64TopOneCapacitySwap(
        ValueT* ordered, uint8_t* sources,
        uint32_t left, uint32_t right)
    {
        if (left == right) {
            return;
        }
        const ValueT value = ordered[left];
        ordered[left] = ordered[right];
        ordered[right] = value;
        const uint8_t source = sources[left];
        sources[left] = sources[right];
        sources[right] = source;
    }

    template <typename ValueT>
    __aicore__ inline void Int64TopOneCapacityMoveMedian(
        ValueT* ordered, uint8_t* sources,
        uint32_t result, uint32_t a, uint32_t b, uint32_t c)
    {
        if (Int64TopOneCapacityBefore(ordered, a, b)) {
            if (Int64TopOneCapacityBefore(ordered, b, c)) {
                Int64TopOneCapacitySwap(ordered, sources, result, b);
            } else if (Int64TopOneCapacityBefore(ordered, a, c)) {
                Int64TopOneCapacitySwap(ordered, sources, result, c);
            } else {
                Int64TopOneCapacitySwap(ordered, sources, result, a);
            }
        } else if (Int64TopOneCapacityBefore(ordered, a, c)) {
            Int64TopOneCapacitySwap(ordered, sources, result, a);
        } else if (Int64TopOneCapacityBefore(ordered, b, c)) {
            Int64TopOneCapacitySwap(ordered, sources, result, c);
        } else {
            Int64TopOneCapacitySwap(ordered, sources, result, b);
        }
    }

    template <typename ValueT>
    __aicore__ inline uint32_t Int64TopOneCapacityPartition(
        ValueT* ordered, uint8_t* sources, uint32_t last)
    {
        constexpr uint32_t pivot = 0U;
        uint32_t left = 1U;
        uint32_t right = last;
        while (true) {
            while (left < last && Int64TopOneCapacityBefore(ordered, left, pivot)) {
                ++left;
            }
            do {
                --right;
            } while (right > pivot && Int64TopOneCapacityBefore(ordered, pivot, right));
            if (left >= right) {
                return left;
            }
            Int64TopOneCapacitySwap(ordered, sources, left, right);
            ++left;
        }
    }

    template <typename ValueT>
    __aicore__ inline void Int64TopOneCapacityInsertionSort(
        ValueT* ordered, uint8_t* sources, uint32_t last)
    {
        for (uint32_t position = 1U; position < last; ++position) {
            const ValueT value = ordered[position];
            const uint8_t source = sources[position];
            uint32_t destination = position;
            while (destination > 0U && value > ordered[destination - 1U]) {
                ordered[destination] = ordered[destination - 1U];
                sources[destination] = sources[destination - 1U];
                --destination;
            }
            ordered[destination] = value;
            sources[destination] = source;
        }
    }

    __aicore__ __attribute__((noinline)) void ComputeInt64TopOneCapacityTieTo(
        LocalTensor<uint32_t> stagedValues,
        LocalTensor<int32_t> stagedIndices,
        uint32_t outputOffset)
    {
        uint64_t ordered[INT64_TOP_ONE_AXIS_CAPACITY];
#pragma unroll
        for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
            const uint32_t inputWord = localInputWordOffset_ + inputPos * 2U;
            const uint32_t low = localInputWords_.GetValue(inputWord);
            const uint32_t high = localInputWords_.GetValue(inputWord + 1U) ^ 0x80000000U;
            ordered[inputPos] =
                (static_cast<uint64_t>(high) << 32U) | static_cast<uint64_t>(low);
        }
        uint8_t sources[INT64_TOP_ONE_AXIS_CAPACITY];
#pragma unroll
        for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
            sources[inputPos] = static_cast<uint8_t>(inputPos);
        }
        uint32_t last = dimSize_;
        while (last > 3U) {
            const uint32_t middle = last / 2U;
            Int64TopOneCapacityMoveMedian(
                ordered, sources, 0U, 1U, middle, last - 1U);
            last = Int64TopOneCapacityPartition(ordered, sources, last);
        }
        Int64TopOneCapacityInsertionSort(ordered, sources, last);
        const uint32_t source = sources[0];
        const uint64_t sourceValue = ordered[0];
        stagedValues.SetValue(outputOffset * 2U,
                              static_cast<uint32_t>(sourceValue));
        stagedValues.SetValue(
            outputOffset * 2U + 1U,
            static_cast<uint32_t>(sourceValue >> 32U) ^ 0x80000000U);
        stagedIndices.SetValue(outputOffset, static_cast<int32_t>(source));
    }

    __aicore__ inline void ComputeInt32TopOneCapacityTieTo(
        LocalTensor<int32_t> stagedIndices,
        uint32_t outputOffset)
    {
        int32_t ordered[INT64_TOP_ONE_AXIS_CAPACITY];
#pragma unroll
        for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
            ordered[inputPos] = static_cast<int32_t>(localInputWords_.GetValue(
                localInputWordOffset_ + inputPos * 2U));
        }
        uint8_t sources[INT64_TOP_ONE_AXIS_CAPACITY];
#pragma unroll
        for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
            sources[inputPos] = static_cast<uint8_t>(inputPos);
        }
        uint32_t last = dimSize_;
        while (last > 3U) {
            const uint32_t middle = last / 2U;
            Int64TopOneCapacityMoveMedian(
                ordered, sources, 0U, 1U, middle, last - 1U);
            last = Int64TopOneCapacityPartition(ordered, sources, last);
        }
        Int64TopOneCapacityInsertionSort(ordered, sources, last);
        const uint32_t source = sources[0];
        stagedIndices.SetValue(outputOffset, static_cast<int32_t>(source));
    }

    template <typename V>
    __aicore__ inline void ProcessVectorTopK(
        GlobalTensor<V>& inputGlobal, GlobalTensor<V>& valuesGlobal)
    {
        const uint32_t globalRowBegin = 0U;
        const uint32_t processRows = totalRows_;
        LocalTensor<V> inputLocal = vectorInputBuffer_.Get<V>();
        LocalTensor<int32_t> inputIndexLocal = vectorInputIndexBuffer_.Get<int32_t>();
        LocalTensor<V> valueLocal = vectorValueBuffer_.Get<V>();
        LocalTensor<int32_t> outputIndexLocal = vectorOutputIndexBuffer_.Get<int32_t>();
        LocalTensor<uint8_t> tmpLocal = vectorTmpBuffer_.Get<uint8_t>();
        LocalTensor<bool> finishLocal;
        LocalTensor<V> topkInput = inputLocal;

        V paddingValue;
        if constexpr (sizeof(V) == sizeof(half)) {
            paddingValue = useLargest_ ? static_cast<V>(-65504.0F) : static_cast<V>(65504.0F);
        } else {
            paddingValue = useLargest_
                ? static_cast<V>(-3.402823466e+38F)
                : static_cast<V>(3.402823466e+38F);
        }
        const uint32_t blockElements = 32U / sizeof(V);
        const uint32_t copyAligned =
            (dimSize_ + blockElements - 1U) / blockElements * blockElements;
        const uint8_t rightPadding = static_cast<uint8_t>(copyAligned - dimSize_);
        for (uint32_t row = 0U; row < processRows; ++row) {
            DataCopyExtParams inputCopy{
                1U, dimSize_ * static_cast<uint32_t>(sizeof(V)), 0U, 0U, 0U};
            DataCopyPadExtParams<V> inputPad{
                true, 0U, rightPadding, paddingValue};
            DataCopyPad(
                inputLocal[row * vectorInner_],
                inputGlobal[static_cast<uint64_t>(globalRowBegin + row) * dimSize_],
                inputCopy, inputPad);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (copyAligned < vectorInner_) {
            for (uint32_t row = 0U; row < processRows; ++row) {
                Duplicate<V>(
                    inputLocal[row * vectorInner_ + copyAligned], paddingValue,
                    vectorInner_ - copyAligned);
            }
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Keep source positions in ascending order.  The vector sort uses
        // them as its deterministic secondary key for equal FP16 values.
        ArithProgression<int32_t>(
            inputIndexLocal, static_cast<int32_t>(0), static_cast<int32_t>(1),
            static_cast<int32_t>(vectorInner_));
        PipeBarrier<PIPE_V>();

        if constexpr (false) {
            // The vector library is non-stable for equal FP16 order keys.
            // Detect every key before dispatch; an open-addressed 64-entry
            // table keeps the common unique-input path bounded and exact.
            bool hasAmbiguousKey = false;
            for (uint32_t row = 0U; row < totalRows_; ++row) {
                for (uint32_t bucket = 0U; bucket < dimSize_; ++bucket) {
                    HalfOrderKeys()[bucket] = 0xffffU;
                }
                const uint64_t inputBase = InputBase(row);
                for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
                    const uint16_t bits = InputValue(inputBase, inputPos);
                    // NaNs and +Inf share the table sentinel. Both are sent
                    // to the scalar path, which defines their tie behavior.
                    if (IsHalfNan(bits) || bits == 0x7c00U) {
                        hasAmbiguousKey = true;
                        break;
                    }
                    const uint16_t key = static_cast<uint16_t>(HalfOrderKey(bits));
                    uint32_t bucket = static_cast<uint32_t>(key) & (dimSize_ - 1U);
                    while (HalfOrderKeys()[bucket] != 0xffffU) {
                        if (HalfOrderKeys()[bucket] == key) {
                            hasAmbiguousKey = true;
                            break;
                        }
                        bucket = (bucket + 1U) & (dimSize_ - 1U);
                    }
                    if (hasAmbiguousKey) {
                        break;
                    }
                    HalfOrderKeys()[bucket] = key;
                }
                if (hasAmbiguousKey) {
                    break;
                }
            }
            if (false && hasAmbiguousKey) {
                for (uint32_t row = 0U; row < totalRows_; ++row) {
                    ComputeRow(row, false);
                }
                DataCacheCleanAndInvalid<T,
                                         CacheLine::ENTIRE_DATA_CACHE,
                                         DcciDst::CACHELINE_OUT>(values_);
                return;
            }
        }

        TopKInfo topKInfo;
        topKInfo.outter = static_cast<int32_t>(processRows);
        topKInfo.inner = static_cast<int32_t>(vectorInner_);
        topKInfo.n = static_cast<int32_t>(dimSize_);
        AscendC::TopK<V, true, false, false, TopKMode::TOPK_NORMAL>(
            valueLocal, outputIndexLocal, topkInput, inputIndexLocal, finishLocal,
            tmpLocal, static_cast<int32_t>(topK_), vectorTopkTiling_, topKInfo,
            useLargest_);

        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            // Sort32 cannot resolve an equal key that straddles the kth
            // boundary in the same way as scalar select_nth. Detect that
            // boundary entirely on the vector unit, then replace only the
            // ambiguous result with the established scalar implementation.
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            const uint16_t thresholdBits =
                valueLocal.template ReinterpretCast<uint16_t>().GetValue(topK_ - 1U);
            const half threshold = valueLocal.GetValue(topK_ - 1U);
            bool useScalarFallback = IsHalfNan(thresholdBits);
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            if (!useScalarFallback) {
                LocalTensor<uint8_t> matchMask = tmpLocal;
                CompareScalar(matchMask, inputLocal, threshold, CMPMODE::EQ, vectorInner_);
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                useScalarFallback = HasAtLeastTwoMatches(matchMask, vectorInner_ / 8U);
            }
            if (!useScalarFallback && topK_ > 1U) {
                // Output is sorted, so selected equal keys are adjacent. A
                // sequential scalar read avoids an unaligned vector-compare
                // source while remaining much lighter than a hash scan.
                useScalarFallback = HasAdjacentHalfSelectedTie(
                    valueLocal.template ReinterpretCast<uint16_t>());
            }
            if (useScalarFallback) {
                ComputeHalfLargeDirectTo(
                    valueLocal.template ReinterpretCast<uint16_t>(), outputIndexLocal);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t row = 0U; row < processRows; ++row) {
            DataCopyExtParams valueCopy{
                1U, topK_ * static_cast<uint32_t>(sizeof(V)), 0U, 0U, 0U};
            DataCopyExtParams indexCopy{
                1U, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPad(
                valuesGlobal[static_cast<uint64_t>(globalRowBegin + row) * topK_],
                valueLocal[row * vectorValueCount_], valueCopy);
            DataCopyPad(
                indices_[static_cast<uint64_t>(globalRowBegin + row) * topK_],
                outputIndexLocal[row * vectorIndexCount_], indexCopy);
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void ProcessHalfCapacityDirectLocal()
    {
        constexpr uint32_t inputBytes =
            (HALF_DIM_CAPACITY * sizeof(uint16_t) + 31U) / 32U * 32U;
        constexpr uint32_t valueBytes =
            (HALF_OUTPUT_CAPACITY * sizeof(uint16_t) + 31U) / 32U * 32U;
        constexpr uint32_t indexBytes =
            (HALF_OUTPUT_CAPACITY * sizeof(int32_t) + 31U) / 32U * 32U;
        constexpr uint32_t keyBytes =
            (HALF_DIM_CAPACITY * sizeof(int16_t) + 31U) / 32U * 32U;
        constexpr uint32_t scratchOffset = inputBytes + valueBytes + indexBytes;
        LocalTensor<uint16_t> inputLocal(
            TPosition::VECIN, 0U, inputBytes / sizeof(uint16_t));
        LocalTensor<uint16_t> outputValues(
            TPosition::VECOUT, inputBytes, valueBytes / sizeof(uint16_t));
        LocalTensor<int32_t> outputIndices(
            TPosition::VECOUT, inputBytes + valueBytes,
            indexBytes / sizeof(int32_t));
        LocalTensor<int16_t> orderKeys(
            TPosition::VECCALC, scratchOffset,
            keyBytes / sizeof(int16_t));
        LocalTensor<int16_t> vectorTmp(
            TPosition::VECCALC, scratchOffset + keyBytes,
            keyBytes / sizeof(int16_t));
        LocalTensor<uint8_t> normalMask(
            TPosition::VECCALC, scratchOffset + keyBytes * 2U,
            keyBytes / sizeof(uint8_t));
        constexpr uint32_t blockElements = 32U / sizeof(uint16_t);
        const uint32_t copyAligned =
            (dimSize_ + blockElements - 1U) / blockElements * blockElements;
        const DataCopyExtParams inputCopy{
            1U, dimSize_ * static_cast<uint32_t>(sizeof(uint16_t)), 0U, 0U, 0U};
        const DataCopyPadExtParams<uint16_t> inputPad{
            true, 0U, static_cast<uint8_t>(copyAligned - dimSize_), 0U};
        DataCopyPad(inputLocal, input_, inputCopy, inputPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t outputBegin = 0U;
        uint32_t outputCount = topK_;
        ComputeHalfCapacityLargeDirectLocalTo(
            outputValues, outputIndices, inputLocal,
            orderKeys, vectorTmp, normalMask, outputBegin, outputCount);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const DataCopyExtParams valueCopy{
            1U, outputCount * static_cast<uint32_t>(sizeof(uint16_t)), 0U, 0U, 0U};
        const DataCopyExtParams indexCopy{
            1U, outputCount * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(values_[outputBegin], outputValues, valueCopy);
        DataCopyPad(indices_[outputBegin], outputIndices, indexCopy);
    }

    __aicore__ inline void ProcessHalfSmallRows()
    {
        LocalTensor<T> stagedValues = halfSmallRowValueBuffer_.Get<T>();
        LocalTensor<int32_t> stagedIndices = halfSmallRowIndexBuffer_.Get<int32_t>();
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        for (uint32_t row = blockIdx; row < totalRows_; row += blockNum) {
            uint16_t keys[64];
            uint16_t order[64];
            const uint64_t inputBase = static_cast<uint64_t>(row) * dimSize_;
            for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
                const uint16_t bits = input_.GetValue(inputBase + inputPos);
                keys[inputPos] = HalfOrderKeyWithNan(bits);
                order[inputPos] = static_cast<uint16_t>(inputPos);
            }

            uint32_t first = 0U;
            uint32_t last = dimSize_;
            uint32_t depthLimit = HalfOrderFloorLog2(dimSize_) * 2U;
            bool usedHeapFallback = false;
            while (last - first > 3U) {
                if (depthLimit == 0U) {
                    HalfOrderHeapSelect(order, keys, first, topK_, last);
                    HalfOrderSwap(order, first, topK_ - 1U);
                    usedHeapFallback = true;
                    break;
                }
                --depthLimit;
                const uint32_t middle = first + (last - first) / 2U;
                HalfOrderMoveMedianToFirst(
                    order, keys, first, first + 1U, middle, last - 1U);
                const uint32_t cut = HalfOrderPartition(order, keys, first, last);
                if (cut <= topK_ - 1U) {
                    first = cut;
                } else {
                    last = cut;
                }
            }
            if (!usedHeapFallback) {
                HalfOrderInsertionSort(order, keys, first, last);
            }

            for (uint32_t outputPos = 0U; outputPos < topK_; ++outputPos) {
                const uint16_t source = order[outputPos];
                stagedValues.SetValue(outputPos, input_.GetValue(inputBase + source));
                stagedIndices.SetValue(outputPos, static_cast<int32_t>(source));
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            const DataCopyExtParams valueCopy{
                1U, topK_ * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
            const DataCopyExtParams indexCopy{
                1U, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            const uint64_t outputBase = static_cast<uint64_t>(row) * topK_;
            DataCopyPad(values_[outputBase], stagedValues, valueCopy);
            DataCopyPad(indices_[outputBase], stagedIndices, indexCopy);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    __aicore__ inline void ProcessLocalSmallInput()
    {
        DataCopyExtParams copyParams{
            1U, totalRows_ * dimSize_ * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
        DataCopyPad(localSmallInput_, input_[0], copyParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        for (uint32_t row = 0U; row < totalRows_; ++row) {
            localSmallInputOffset_ = row * dimSize_;
            ComputeRow(row, true);
        }
        DataCacheCleanAndInvalid<T,
                                 CacheLine::ENTIRE_DATA_CACHE,
                                 DcciDst::CACHELINE_OUT>(values_);
    }

    __aicore__ inline uint64_t InputBase(uint32_t row) const
    {
        if (innerSize_ == 1U) {
            return static_cast<uint64_t>(row) * dimSize_;
        }
        const uint32_t outerIdx = row / innerSize_;
        const uint32_t innerIdx = row - outerIdx * innerSize_;
        return static_cast<uint64_t>(outerIdx) * dimSize_ * innerSize_ + innerIdx;
    }

    __aicore__ inline uint64_t OutputBase(uint32_t row) const
    {
        if (innerSize_ == 1U) {
            return static_cast<uint64_t>(row) * topK_;
        }
        const uint32_t outerIdx = row / innerSize_;
        const uint32_t innerIdx = row - outerIdx * innerSize_;
        return static_cast<uint64_t>(outerIdx) * topK_ * innerSize_ + innerIdx;
    }

    __aicore__ inline T InputValue(uint64_t inputBase, uint32_t inputPos) const
    {
        if (useLocalSmallInput_) {
            return localSmallInput_.GetValue(localSmallInputOffset_ + inputPos);
        }
        return input_.GetValue(inputBase + static_cast<uint64_t>(inputPos) * innerSize_);
    }

    __aicore__ inline int32_t CompareInt64Index(
        uint64_t inputBase, uint32_t leftIdx, uint32_t rightIdx) const
    {
        const uint64_t leftWord = useLocalInputStorage_
            ? localInputWordOffset_ + static_cast<uint64_t>(leftIdx) * 2U
            : (inputBase + static_cast<uint64_t>(leftIdx) * innerSize_) * 2U;
        const uint64_t rightWord = useLocalInputStorage_
            ? localInputWordOffset_ + static_cast<uint64_t>(rightIdx) * 2U
            : (inputBase + static_cast<uint64_t>(rightIdx) * innerSize_) * 2U;
        const uint32_t leftHighBits = useLocalInputStorage_
            ? localInputWords_.GetValue(leftWord + 1U)
            : inputWords_.GetValue(leftWord + 1U);
        const uint32_t rightHighBits = useLocalInputStorage_
            ? localInputWords_.GetValue(rightWord + 1U)
            : inputWords_.GetValue(rightWord + 1U);
        const int32_t leftHigh = static_cast<int32_t>(leftHighBits);
        const int32_t rightHigh = static_cast<int32_t>(rightHighBits);
        if (leftHigh != rightHigh) {
            return leftHigh > rightHigh ? 1 : -1;
        }
        const uint32_t leftLow = useLocalInputStorage_
            ? localInputWords_.GetValue(leftWord)
            : inputWords_.GetValue(leftWord);
        const uint32_t rightLow = useLocalInputStorage_
            ? localInputWords_.GetValue(rightWord)
            : inputWords_.GetValue(rightWord);
        if (leftLow != rightLow) {
            return leftLow > rightLow ? 1 : -1;
        }
        return 0;
    }

    __aicore__ inline uint32_t Int64Word(
        uint64_t inputBase, uint32_t inputIdx, uint32_t wordOffset) const
    {
        const uint64_t wordIndex = useLocalInputStorage_
            ? localInputWordOffset_ + static_cast<uint64_t>(inputIdx) * 2U + wordOffset
            : (inputBase + static_cast<uint64_t>(inputIdx) * innerSize_) * 2U + wordOffset;
        return useLocalInputStorage_
            ? localInputWords_.GetValue(wordIndex)
            : inputWords_.GetValue(wordIndex);
    }

    __aicore__ inline bool BeforeIndex(uint64_t inputBase, uint32_t leftIdx, uint32_t rightIdx) const
    {
        if constexpr (sizeof(T) == sizeof(int64_t)) {
            const int32_t relation = CompareInt64Index(inputBase, leftIdx, rightIdx);
            return useLargest_ ? relation > 0 : relation < 0;
        } else if constexpr (sizeof(T) == sizeof(uint16_t)) {
            if (useHalfOrderKeys_) {
                const uint16_t leftKey = HalfOrderKeys()[leftIdx];
                const uint16_t rightKey = HalfOrderKeys()[rightIdx];
                return useLargest_ ? leftKey > rightKey : leftKey < rightKey;
            }
            return IsStrictlyBetter(
                InputValue(inputBase, leftIdx), InputValue(inputBase, rightIdx), useLargest_);
        } else {
            return IsStrictlyBetter(
                InputValue(inputBase, leftIdx), InputValue(inputBase, rightIdx), useLargest_);
        }
    }

    __aicore__ inline uint32_t WorkIndex(uint64_t orderBase, uint32_t position) const
    {
        if (UseLocalOrder()) {
            return LocalOrderData()[position];
        }
        return static_cast<uint32_t>(order_.GetValue(orderBase + position));
    }

    __aicore__ inline void SetWorkIndex(uint64_t orderBase, uint32_t position, uint32_t value)
    {
        if (UseLocalOrder()) {
            LocalOrderData()[position] = static_cast<LocalOrderType>(value);
            return;
        }
        order_.SetValue(orderBase + position, static_cast<int32_t>(value));
    }

    __aicore__ inline bool UseLocalOrder() const
    {
        return useLocalOrderStorage_;
    }

    __aicore__ inline LocalOrderType* LocalOrderData()
    {
        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            return halfOrderStorage_.data.separate.order;
        }
        return localOrder_;
    }

    __aicore__ inline const LocalOrderType* LocalOrderData() const
    {
        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            return halfOrderStorage_.data.separate.order;
        }
        return localOrder_;
    }

    __aicore__ inline uint16_t* HalfOrderKeys()
    {
        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            return halfOrderStorage_.data.separate.keys;
        }
        return nullptr;
    }

    __aicore__ inline const uint16_t* HalfOrderKeys() const
    {
        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            return halfOrderStorage_.data.separate.keys;
        }
        return nullptr;
    }

    __aicore__ inline bool BeforePosition(
        uint64_t orderBase, uint64_t inputBase, uint32_t left, uint32_t right) const
    {
        return BeforeIndex(inputBase, WorkIndex(orderBase, left), WorkIndex(orderBase, right));
    }

    __aicore__ inline void SwapPosition(uint64_t orderBase, uint32_t left, uint32_t right)
    {
        if (left == right) {
            return;
        }
        const uint32_t value = WorkIndex(orderBase, left);
        SetWorkIndex(orderBase, left, WorkIndex(orderBase, right));
        SetWorkIndex(orderBase, right, value);
    }

    __aicore__ inline void MoveMedianToFirst(
        uint64_t orderBase, uint64_t inputBase, uint32_t result,
        uint32_t a, uint32_t b, uint32_t c)
    {
        if (BeforePosition(orderBase, inputBase, a, b)) {
            if (BeforePosition(orderBase, inputBase, b, c)) {
                SwapPosition(orderBase, result, b);
            } else if (BeforePosition(orderBase, inputBase, a, c)) {
                SwapPosition(orderBase, result, c);
            } else {
                SwapPosition(orderBase, result, a);
            }
        } else if (BeforePosition(orderBase, inputBase, a, c)) {
            SwapPosition(orderBase, result, a);
        } else if (BeforePosition(orderBase, inputBase, b, c)) {
            SwapPosition(orderBase, result, c);
        } else {
            SwapPosition(orderBase, result, b);
        }
    }

    __aicore__ inline uint32_t Partition(
        uint64_t orderBase, uint64_t inputBase, uint32_t first, uint32_t last)
    {
        const uint32_t pivot = first;
        uint32_t left = first + 1U;
        uint32_t right = last;
        while (true) {
            while (left < last && BeforePosition(orderBase, inputBase, left, pivot)) {
                ++left;
            }
            do {
                --right;
            } while (right > pivot && BeforePosition(orderBase, inputBase, pivot, right));
            if (left >= right) {
                return left;
            }
            SwapPosition(orderBase, left, right);
            ++left;
        }
    }

    __aicore__ inline void InsertionSort(
        uint64_t orderBase, uint64_t inputBase, uint32_t first, uint32_t last)
    {
        for (uint32_t position = first + 1U; position < last; ++position) {
            const uint32_t value = WorkIndex(orderBase, position);
            uint32_t destination = position;
            while (destination > first &&
                   BeforeIndex(inputBase, value, WorkIndex(orderBase, destination - 1U))) {
                SetWorkIndex(
                    orderBase, destination, WorkIndex(orderBase, destination - 1U));
                --destination;
            }
            SetWorkIndex(orderBase, destination, value);
        }
    }

    __aicore__ inline void PushHeap(
        uint64_t orderBase, uint64_t inputBase, uint32_t first,
        uint32_t hole, uint32_t top, uint32_t value)
    {
        uint32_t parent = (hole - 1U) / 2U;
        while (hole > top &&
               BeforeIndex(inputBase, WorkIndex(orderBase, first + parent), value)) {
            SetWorkIndex(orderBase, first + hole, WorkIndex(orderBase, first + parent));
            hole = parent;
            parent = (hole - 1U) / 2U;
        }
        SetWorkIndex(orderBase, first + hole, value);
    }

    __aicore__ inline void AdjustHeap(
        uint64_t orderBase, uint64_t inputBase, uint32_t first,
        uint32_t hole, uint32_t length, uint32_t value)
    {
        const uint32_t top = hole;
        uint32_t secondChild = hole;
        while (secondChild < (length - 1U) / 2U) {
            secondChild = 2U * (secondChild + 1U);
            if (BeforePosition(
                    orderBase, inputBase, first + secondChild, first + secondChild - 1U)) {
                --secondChild;
            }
            SetWorkIndex(
                orderBase, first + hole, WorkIndex(orderBase, first + secondChild));
            hole = secondChild;
        }
        if ((length & 1U) == 0U && secondChild == (length - 2U) / 2U) {
            secondChild = 2U * (secondChild + 1U);
            SetWorkIndex(
                orderBase, first + hole, WorkIndex(orderBase, first + secondChild - 1U));
            hole = secondChild - 1U;
        }
        PushHeap(orderBase, inputBase, first, hole, top, value);
    }

    __aicore__ inline void PopHeap(
        uint64_t orderBase, uint64_t inputBase,
        uint32_t first, uint32_t last, uint32_t result)
    {
        const uint32_t value = WorkIndex(orderBase, result);
        SetWorkIndex(orderBase, result, WorkIndex(orderBase, first));
        AdjustHeap(orderBase, inputBase, first, 0U, last - first, value);
    }

    __aicore__ inline void MakeHeap(
        uint64_t orderBase, uint64_t inputBase, uint32_t first, uint32_t last)
    {
        if (last - first < 2U) {
            return;
        }
        const uint32_t length = last - first;
        uint32_t parent = (length - 2U) / 2U;
        while (true) {
            const uint32_t value = WorkIndex(orderBase, first + parent);
            AdjustHeap(orderBase, inputBase, first, parent, length, value);
            if (parent == 0U) {
                return;
            }
            --parent;
        }
    }

    __aicore__ inline void HeapSelect(
        uint64_t orderBase, uint64_t inputBase,
        uint32_t first, uint32_t middle, uint32_t last)
    {
        MakeHeap(orderBase, inputBase, first, middle);
        for (uint32_t position = middle; position < last; ++position) {
            if (BeforePosition(orderBase, inputBase, position, first)) {
                PopHeap(orderBase, inputBase, first, middle, position);
            }
        }
    }

    __aicore__ inline void SortHeap(
        uint64_t orderBase, uint64_t inputBase, uint32_t first, uint32_t last)
    {
        while (last - first > 1U) {
            --last;
            PopHeap(orderBase, inputBase, first, last, last);
        }
    }

    __aicore__ inline void PartialSort(
        uint64_t orderBase, uint64_t inputBase,
        uint32_t first, uint32_t middle, uint32_t last)
    {
        HeapSelect(orderBase, inputBase, first, middle, last);
        SortHeap(orderBase, inputBase, first, middle);
    }

    __aicore__ inline void PartialSortStreaming(uint64_t orderBase, uint64_t inputBase)
    {
        for (uint32_t inputPos = 0U; inputPos < topK_; ++inputPos) {
            SetWorkIndex(orderBase, inputPos, inputPos);
        }
        MakeHeap(orderBase, inputBase, 0U, topK_);
        for (uint32_t inputPos = topK_; inputPos < dimSize_; ++inputPos) {
            if (BeforeIndex(inputBase, inputPos, WorkIndex(orderBase, 0U))) {
                AdjustHeap(orderBase, inputBase, 0U, 0U, topK_, inputPos);
            }
        }
        SortHeap(orderBase, inputBase, 0U, topK_);
    }

    __aicore__ inline bool TrySelectUniqueTopOne(uint64_t orderBase, uint64_t inputBase)
    {
        uint32_t bestIndex = 0U;
        bool hasBestTie = false;
        if constexpr (sizeof(T) == sizeof(int64_t)) {
            uint32_t bestLow = Int64Word(inputBase, 0U, 0U);
            int32_t bestHigh = static_cast<int32_t>(Int64Word(inputBase, 0U, 1U));
            for (uint32_t inputPos = 1U; inputPos < dimSize_; ++inputPos) {
                const uint32_t candidateLow = Int64Word(inputBase, inputPos, 0U);
                const int32_t candidateHigh =
                    static_cast<int32_t>(Int64Word(inputBase, inputPos, 1U));
                const int32_t relation = candidateHigh != bestHigh
                    ? (candidateHigh > bestHigh ? 1 : -1)
                    : (candidateLow == bestLow ? 0 : (candidateLow > bestLow ? 1 : -1));
                const bool isBetter = useLargest_ ? relation > 0 : relation < 0;
                if (isBetter) {
                    bestIndex = inputPos;
                    bestLow = candidateLow;
                    bestHigh = candidateHigh;
                    hasBestTie = false;
                } else if (relation == 0) {
                    hasBestTie = true;
                }
            }
            if (hasBestTie) {
                return false;
            }
            SetWorkIndex(orderBase, 0U, bestIndex);
            return true;
        }
        for (uint32_t inputPos = 1U; inputPos < dimSize_; ++inputPos) {
            if (BeforeIndex(inputBase, inputPos, bestIndex)) {
                bestIndex = inputPos;
                hasBestTie = false;
            } else if (!BeforeIndex(inputBase, bestIndex, inputPos)) {
                hasBestTie = true;
            }
        }
        if (hasBestTie) {
            return false;
        }
        SetWorkIndex(orderBase, 0U, bestIndex);
        return true;
    }

    __aicore__ inline uint32_t FloorLog2(uint32_t value) const
    {
        uint32_t result = 0U;
        while (value > 1U) {
            value >>= 1U;
            ++result;
        }
        return result;
    }

    __aicore__ inline void SelectNth(
        uint64_t orderBase, uint64_t inputBase, uint32_t nth)
    {
        uint32_t first = 0U;
        uint32_t last = dimSize_;
        uint32_t depthLimit = FloorLog2(dimSize_) * 2U;
        while (last - first > 3U) {
            if (depthLimit == 0U) {
                HeapSelect(orderBase, inputBase, first, nth + 1U, last);
                SwapPosition(orderBase, first, nth);
                return;
            }
            --depthLimit;
            const uint32_t middle = first + (last - first) / 2U;
            MoveMedianToFirst(orderBase, inputBase, first, first + 1U, middle, last - 1U);
            const uint32_t cut = Partition(orderBase, inputBase, first, last);
            if (cut <= nth) {
                first = cut;
            } else {
                last = cut;
            }
        }
        InsertionSort(orderBase, inputBase, first, last);
    }

    __aicore__ inline void SortRange(
        uint64_t orderBase, uint64_t inputBase, uint32_t first, uint32_t last)
    {
        if (last - first < 2U) {
            return;
        }
        const uint32_t originalFirst = first;
        const uint32_t originalLast = last;
        uint32_t depthLimit = FloorLog2(last - first) * 2U;
        uint32_t stackFirst[64];
        uint32_t stackLast[64];
        uint32_t stackDepth[64];
        uint32_t stackSize = 0U;

        while (true) {
            while (last - first > 16U) {
                if (depthLimit == 0U) {
                    PartialSort(orderBase, inputBase, first, last, last);
                    break;
                }
                --depthLimit;
                const uint32_t middle = first + (last - first) / 2U;
                MoveMedianToFirst(orderBase, inputBase, first, first + 1U, middle, last - 1U);
                const uint32_t cut = Partition(orderBase, inputBase, first, last);
                if (stackSize < 64U) {
                    stackFirst[stackSize] = first;
                    stackLast[stackSize] = cut;
                    stackDepth[stackSize] = depthLimit;
                    ++stackSize;
                }
                first = cut;
            }
            if (stackSize == 0U) {
                break;
            }
            --stackSize;
            first = stackFirst[stackSize];
            last = stackLast[stackSize];
            depthLimit = stackDepth[stackSize];
        }
        InsertionSort(orderBase, inputBase, originalFirst, originalLast);
    }

    __aicore__ inline void WriteSelected(
        uint64_t outputBase, uint32_t outputPos, uint64_t inputBase, uint32_t inputPos)
    {
        const uint64_t outputOffset =
            outputBase + static_cast<uint64_t>(outputPos) * innerSize_;
        if constexpr (sizeof(T) == sizeof(int64_t)) {
            const uint64_t inputWord = useLocalInputStorage_
                ? localInputWordOffset_ + static_cast<uint64_t>(inputPos) * 2U
                : (inputBase + static_cast<uint64_t>(inputPos) * innerSize_) * 2U;
            const uint64_t outputWord = outputOffset * 2U;
            const uint32_t lowWord = useLocalInputStorage_
                ? localInputWords_.GetValue(inputWord)
                : inputWords_.GetValue(inputWord);
            const uint32_t highWord = useLocalInputStorage_
                ? localInputWords_.GetValue(inputWord + 1U)
                : inputWords_.GetValue(inputWord + 1U);
            valueWords_.SetValue(outputWord, lowWord);
            valueWords_.SetValue(outputWord + 1U, highWord);
        } else {
            if constexpr (sizeof(T) == sizeof(uint16_t)) {
                if (useHalfOutputStaging_) {
                    halfOutputValues_.SetValue(outputPos, InputValue(inputBase, inputPos));
                    halfOutputIndices_.SetValue(outputPos, static_cast<int32_t>(inputPos));
                    return;
                }
            }
            values_.SetValue(outputOffset, InputValue(inputBase, inputPos));
        }
        indices_.SetValue(outputOffset, static_cast<int32_t>(inputPos));
    }

    __aicore__ inline void ProcessHalfOutputStaged()
    {
        halfOutputValues_ = halfOutputValueBuffer_.Get<T>();
        halfOutputIndices_ = halfOutputIndexBuffer_.Get<int32_t>();
        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            if (useHalfDirectSpecialized_) {
                ComputeHalfLargeDirect();
            } else {
                ComputeRow(0U, false);
            }
        } else {
            ComputeRow(0U, false);
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams valueCopy{
            1U, topK_ * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
        const DataCopyExtParams indexCopy{
            1U, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(values_, halfOutputValues_, valueCopy);
        DataCopyPad(indices_, halfOutputIndices_, indexCopy);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void HalfDirectSortHeap(
        uint16_t* order, const uint16_t* keys, uint32_t first, uint32_t last)
    {
        while (last - first > 1U) {
            --last;
            HalfOrderPopHeap(order, keys, first, last, last);
        }
    }

    __aicore__ inline void HalfDirectPartialSort(
        uint16_t* order, const uint16_t* keys,
        uint32_t first, uint32_t middle, uint32_t last)
    {
        HalfOrderHeapSelect(order, keys, first, middle, last);
        HalfDirectSortHeap(order, keys, first, middle);
    }

    __aicore__ inline void HalfDirectSelectNth(
        uint16_t* order, const uint16_t* keys, uint32_t nth)
    {
        uint32_t first = 0U;
        uint32_t last = dimSize_;
        uint32_t depthLimit = HalfOrderFloorLog2(dimSize_) * 2U;
        while (last - first > 3U) {
            if (depthLimit == 0U) {
                HalfOrderHeapSelect(order, keys, first, nth + 1U, last);
                HalfOrderSwap(order, first, nth);
                return;
            }
            --depthLimit;
            const uint32_t middle = first + (last - first) / 2U;
            HalfOrderMoveMedianToFirst(order, keys, first, first + 1U, middle, last - 1U);
            const uint32_t cut = HalfOrderPartition(order, keys, first, last);
            if (cut <= nth) {
                first = cut;
            } else {
                last = cut;
            }
        }
        HalfOrderInsertionSort(order, keys, first, last);
    }

    __aicore__ inline void HalfDirectSelectPacked(uint32_t* entries, uint32_t nth)
    {
        uint32_t first = 0U;
        uint32_t last = dimSize_;
        uint32_t depthLimit = HalfOrderFloorLog2(dimSize_) * 2U;
        while (last - first > 3U) {
            if (depthLimit == 0U) {
                HalfPackedHeapSelect(entries, first, nth + 1U, last);
                HalfPackedSwap(entries, first, nth);
                return;
            }
            --depthLimit;
            const uint32_t middle = first + (last - first) / 2U;
            HalfPackedMoveMedianToFirst(entries, first, first + 1U, middle, last - 1U);
            const uint32_t cut = HalfPackedPartition(entries, first, last);
            if (cut <= nth) {
                first = cut;
            } else {
                last = cut;
            }
        }
        HalfPackedInsertionSort(entries, first, last);
    }

    __aicore__ inline void HalfDirectSortRangePacked(
        uint32_t* entries, uint32_t first, uint32_t last)
    {
        if (last - first < 2U) {
            return;
        }
        const uint32_t originalFirst = first;
        const uint32_t originalLast = last;
        uint32_t depthLimit = HalfOrderFloorLog2(last - first) * 2U;
        uint32_t stackState[HALF_DIRECT_SORT_STACK_CAPACITY];
        uint32_t stackSize = 0U;

        while (true) {
            while (last - first > HALF_PACKED_INSERTION_THRESHOLD) {
                if (depthLimit == 0U) {
                    HalfPackedHeapSelect(entries, first, last, last);
                    uint32_t heapLast = last;
                    while (heapLast - first > 1U) {
                        --heapLast;
                        HalfPackedPopHeap(entries, first, heapLast, heapLast);
                    }
                    break;
                }
                --depthLimit;
                const uint32_t middle = first + (last - first) / 2U;
                HalfPackedMoveMedianToFirst(entries, first, first + 1U, middle, last - 1U);
                const uint32_t cut = HalfPackedPartition(entries, first, last);
                if (stackSize == HALF_DIRECT_SORT_STACK_CAPACITY) {
                    HalfPackedInsertionSort(entries, originalFirst, originalLast);
                    return;
                }
                stackState[stackSize] = first | (cut << 12U) | (depthLimit << 24U);
                ++stackSize;
                first = cut;
            }
            if (stackSize == 0U) {
                break;
            }
            --stackSize;
            const uint32_t state = stackState[stackSize];
            first = state & 0xfffU;
            last = (state >> 12U) & 0xfffU;
            depthLimit = state >> 24U;
        }
        HalfPackedFinalInsertionSort(entries, originalFirst, originalLast);
    }

    __aicore__ inline void HalfDirectSplitPackedCapacity(
        uint32_t* entries, uint32_t& taskFirst,
        uint32_t& taskSplit, uint32_t& taskLast)
    {
        static_assert(HALF_DIM_CAPACITY != 0U && HALF_OUTPUT_CAPACITY != 0U,
                      "parallel split requires a capacity-specialized binary");
        constexpr uint32_t maxTaskCount = 4U;
        const uint32_t taskCount = GetBlockNum();
        uint16_t taskFirsts[maxTaskCount] = {0U, 0U, 0U, 0U};
        uint16_t taskLasts[maxTaskCount] = {
            static_cast<uint16_t>(topK_ - 1U), 0U, 0U, 0U};
        uint16_t taskSplits[maxTaskCount] = {
            static_cast<uint16_t>(topK_ - 1U), 0U, 0U, 0U};

        if (taskCount == 2U) {
            const uint32_t first = 0U;
            const uint32_t last = topK_ - 1U;
            const uint32_t middle = first + (last - first) / 2U;
            // This is exactly the first partition performed by the serial
            // sorter, preserving its ordering for equal keys and NaNs.
            HalfPackedMoveMedianToFirst(
                entries, first, first + 1U, middle, last - 1U);
            const uint32_t cut = HalfPackedPartition(entries, first, last);

            const bool tuneLoadBalance =
                topK_ * 5U <= dimSize_ * 3U ||
                topK_ * 10U >= dimSize_ * 9U;
            if (tuneLoadBalance) {
                const uint32_t desired = topK_ * 5U <= dimSize_ * 3U
                    ? first + (last - first) * 4U / 5U
                    : first + (last - first) * 2U / 3U;
                const uint32_t childFirst = desired < cut ? first : cut;
                const uint32_t childLast = desired < cut ? cut : last;
                const uint32_t childMiddle =
                    childFirst + (childLast - childFirst) / 2U;
                HalfPackedMoveMedianToFirst(
                    entries, childFirst, childFirst + 1U,
                    childMiddle, childLast - 1U);
                const uint32_t childCut =
                    HalfPackedPartition(entries, childFirst, childLast);
                const uint32_t boundary0 = childCut < cut ? childCut : cut;
                const uint32_t boundary1 = childCut < cut ? cut : childCut;
                const uint32_t distance0 = boundary0 > desired
                    ? boundary0 - desired : desired - boundary0;
                const uint32_t distance1 = boundary1 > desired
                    ? boundary1 - desired : desired - boundary1;
                if (distance0 <= distance1) {
                    taskFirsts[1U] = static_cast<uint16_t>(boundary0);
                    taskSplits[1U] = static_cast<uint16_t>(boundary1);
                    taskLasts[1U] = static_cast<uint16_t>(last);
                    taskLasts[0U] = static_cast<uint16_t>(boundary0);
                    taskSplits[0U] = static_cast<uint16_t>(boundary0);
                } else {
                    taskFirsts[1U] = static_cast<uint16_t>(boundary1);
                    taskSplits[1U] = static_cast<uint16_t>(last);
                    taskLasts[1U] = static_cast<uint16_t>(last);
                    taskSplits[0U] = static_cast<uint16_t>(boundary0);
                    taskLasts[0U] = static_cast<uint16_t>(boundary1);
                }
            } else {
                taskFirsts[1U] = static_cast<uint16_t>(cut);
                taskSplits[1U] = static_cast<uint16_t>(last);
                taskLasts[1U] = static_cast<uint16_t>(last);
                taskSplits[0U] = static_cast<uint16_t>(cut);
                taskLasts[0U] = static_cast<uint16_t>(cut);
            }
            const uint32_t task = GetBlockIdx();
            taskFirst = taskFirsts[task];
            taskSplit = taskSplits[task];
            taskLast = taskLasts[task];
            return;
        }

        for (uint32_t count = 1U; count < taskCount; ++count) {
            uint32_t largestTask = 0U;
            uint32_t largestLength = 0U;
            for (uint32_t task = 0U; task < count; ++task) {
                const uint32_t length =
                    static_cast<uint32_t>(taskLasts[task] - taskFirsts[task]);
                if (length > largestLength) {
                    largestLength = length;
                    largestTask = task;
                }
            }
            const uint32_t first = taskFirsts[largestTask];
            const uint32_t last = taskLasts[largestTask];
            const uint32_t middle = first + (last - first) / 2U;
            HalfPackedMoveMedianToFirst(
                entries, first, first + 1U, middle, last - 1U);
            const uint32_t cut = HalfPackedPartition(entries, first, last);
            taskFirsts[count] = static_cast<uint16_t>(cut);
            taskLasts[count] = static_cast<uint16_t>(last);
            taskLasts[largestTask] = static_cast<uint16_t>(cut);
        }

        const uint32_t task = GetBlockIdx();
        taskFirst = taskFirsts[task];
        taskSplit = taskLasts[task];
        taskLast = taskLasts[task];
    }

    __aicore__ inline void HalfDirectSortRange(
        uint16_t* order, const uint16_t* keys, uint32_t first, uint32_t last)
    {
        if (last - first < 2U) {
            return;
        }
        const uint32_t originalFirst = first;
        const uint32_t originalLast = last;
        uint32_t depthLimit = HalfOrderFloorLog2(last - first) * 2U;
        uint32_t stackFirst[HALF_DIRECT_SORT_STACK_CAPACITY];
        uint32_t stackLast[HALF_DIRECT_SORT_STACK_CAPACITY];
        uint32_t stackDepth[HALF_DIRECT_SORT_STACK_CAPACITY];
        uint32_t stackSize = 0U;

        while (true) {
            while (last - first > 16U) {
                if (depthLimit == 0U) {
                    HalfDirectPartialSort(order, keys, first, last, last);
                    break;
                }
                --depthLimit;
                const uint32_t middle = first + (last - first) / 2U;
                HalfOrderMoveMedianToFirst(order, keys, first, first + 1U, middle, last - 1U);
                const uint32_t cut = HalfOrderPartition(order, keys, first, last);
                if (stackSize == HALF_DIRECT_SORT_STACK_CAPACITY) {
                    // Median partitioning keeps the normal depth logarithmic.
                    // Preserve correctness for an adversarial partition tree
                    // without reserving a large stack for every invocation.
                    HalfOrderInsertionSort(order, keys, originalFirst, originalLast);
                    return;
                }
                stackFirst[stackSize] = first;
                stackLast[stackSize] = cut;
                stackDepth[stackSize] = depthLimit;
                ++stackSize;
                first = cut;
            }
            if (stackSize == 0U) {
                break;
            }
            --stackSize;
            first = stackFirst[stackSize];
            last = stackLast[stackSize];
            depthLimit = stackDepth[stackSize];
        }
        HalfOrderInsertionSort(order, keys, originalFirst, originalLast);
    }

    __aicore__ inline void ComputeHalfLargeDirectTo(
        LocalTensor<uint16_t> outputValues, LocalTensor<int32_t> outputIndices)
    {
        // For long rows, retain the original strict comparison and exact
        // partition sequence while carrying each key with its source index.
        // The storage overlays the ordinary order/key arrays, so this does
        // not increase the kernel's local-memory footprint.
        if (dimSize_ >= 256U) {
            uint32_t* const entries = halfOrderStorage_.data.packed;
            for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
                const uint16_t bits = InputValue(0U, inputPos);
                const uint16_t key = HalfOrderKeyWithNan(bits);
                entries[inputPos] = (static_cast<uint32_t>(key) << 16U) | inputPos;
            }
            HalfDirectSelectPacked(entries, topK_ - 1U);
            HalfDirectSortRangePacked(entries, 0U, topK_ - 1U);
            for (uint32_t outputPos = 0U; outputPos < topK_; ++outputPos) {
                const uint16_t source = static_cast<uint16_t>(entries[outputPos]);
                outputValues.SetValue(outputPos, InputValue(0U, source));
                outputIndices.SetValue(outputPos, static_cast<int32_t>(source));
            }
            return;
        }
        uint16_t* const order = LocalOrderData();
        uint16_t* const keys = HalfOrderKeys();
        for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
            const uint16_t bits = InputValue(0U, inputPos);
            keys[inputPos] = HalfOrderKeyWithNan(bits);
            order[inputPos] = static_cast<uint16_t>(inputPos);
        }
        HalfDirectSelectNth(order, keys, topK_ - 1U);
        HalfDirectSortRange(order, keys, 0U, topK_ - 1U);
        for (uint32_t outputPos = 0U; outputPos < topK_; ++outputPos) {
            const uint16_t source = order[outputPos];
            outputValues.SetValue(outputPos, InputValue(0U, source));
            outputIndices.SetValue(outputPos, static_cast<int32_t>(source));
        }
    }

    __aicore__ inline void ComputeHalfLargeDirect()
    {
        ComputeHalfLargeDirectTo(halfOutputValues_, halfOutputIndices_);
    }

    __aicore__ __attribute__((noinline)) void ComputeHalfLargeDirectLocalTo(
        LocalTensor<uint16_t> outputValues, LocalTensor<int32_t> outputIndices,
        LocalTensor<uint16_t> inputValues)
    {
        uint32_t* const entries = halfOrderStorage_.data.packed;
        for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
            const uint16_t bits = inputValues.GetValue(inputPos);
            const uint16_t key = HalfOrderKeyWithNan(bits);
            entries[inputPos] = (static_cast<uint32_t>(key) << 16U) | inputPos;
        }
        HalfDirectSelectPacked(entries, topK_ - 1U);
        HalfDirectSortRangePacked(entries, 0U, topK_ - 1U);
        for (uint32_t outputPos = 0U; outputPos < topK_; ++outputPos) {
            const uint16_t source = static_cast<uint16_t>(entries[outputPos]);
            outputValues.SetValue(outputPos, inputValues.GetValue(source));
            outputIndices.SetValue(outputPos, static_cast<int32_t>(source));
        }
    }

    __aicore__ inline void ComputeHalfCapacityLargeDirectLocalTo(
        LocalTensor<uint16_t> outputValues, LocalTensor<int32_t> outputIndices,
        LocalTensor<uint16_t> inputValues, LocalTensor<int16_t> orderKeys,
        LocalTensor<int16_t> vectorTmp, LocalTensor<uint8_t> normalMask,
        uint32_t& outputBegin, uint32_t& outputCount)
    {
        static_assert(HALF_DIM_CAPACITY != 0U && HALF_OUTPUT_CAPACITY != 0U,
                      "FP16 local selection requires compile-time UB capacities");
        uint32_t* const entries = halfOrderStorage_.data.packed;
        __ubuf__ uint16_t* const inputPtr =
            reinterpret_cast<__ubuf__ uint16_t*>(inputValues.GetPhyAddr());
        {
            const uint32_t vectorCount = dimSize_ / 128U * 128U;
            LocalTensor<int16_t> inputBits =
                inputValues.template ReinterpretCast<int16_t>();

            // Map each FP16 bit pattern to the exact unsigned ordering key used by
            // the scalar selector.  For a sign mask of 0/-1, multiplying the
            // magnitude by (1 + 2 * signMask) adds/subtracts it from 0x8000.
            Duplicate(vectorTmp, static_cast<int16_t>(0x7fffU), vectorCount);
            And(orderKeys, inputBits, vectorTmp, static_cast<int32_t>(vectorCount));
            ShiftRight(
                vectorTmp, inputBits, static_cast<int16_t>(15),
                static_cast<int32_t>(vectorCount));
            Add(vectorTmp, vectorTmp, vectorTmp, static_cast<int32_t>(vectorCount));
            Adds(
                vectorTmp, vectorTmp, static_cast<int16_t>(1),
                static_cast<int32_t>(vectorCount));
            Mul(orderKeys, orderKeys, vectorTmp, static_cast<int32_t>(vectorCount));
            Adds(
                orderKeys, orderKeys, static_cast<int16_t>(0x8000U),
                static_cast<int32_t>(vectorCount));

            // IEEE comparisons reject every NaN.  Use that fact to replace all
            // NaN payload/sign variants by the common 0xffff key.
            Compare(
                normalMask, inputValues.template ReinterpretCast<half>(),
                inputValues.template ReinterpretCast<half>(), CMPMODE::EQ,
                vectorCount);
            Duplicate(vectorTmp, static_cast<int16_t>(-1), vectorCount);
            Select(
                orderKeys.template ReinterpretCast<half>(), normalMask,
                orderKeys.template ReinterpretCast<half>(),
                vectorTmp.template ReinterpretCast<half>(),
                SELMODE::VSEL_TENSOR_TENSOR_MODE, vectorCount);

            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);

            __ubuf__ uint16_t* const keyPtr =
                reinterpret_cast<__ubuf__ uint16_t*>(orderKeys.GetPhyAddr());
            for (uint32_t inputPos = vectorCount;
                 inputPos < dimSize_; ++inputPos) {
                keyPtr[inputPos] = HalfOrderKeyWithNan(inputPtr[inputPos]);
            }
#pragma unroll 4
            for (uint32_t inputPos = 0U;
                 inputPos < dimSize_; ++inputPos) {
                entries[inputPos] =
                    (static_cast<uint32_t>(keyPtr[inputPos]) << 16U) | inputPos;
            }
        }
        HalfDirectSelectPacked(entries, topK_ - 1U);
        uint32_t sortFirst = 0U;
        uint32_t sortLast = topK_ - 1U;
        uint32_t sortSplit = sortLast;
        HalfDirectSplitPackedCapacity(
            entries, sortFirst, sortSplit, sortLast);
        HalfDirectSortRangePacked(entries, sortFirst, sortSplit);
        HalfDirectSortRangePacked(entries, sortSplit, sortLast);
        outputBegin = sortFirst;
        const uint32_t outputEnd =
            sortLast == topK_ - 1U && sortFirst < sortLast ? topK_ : sortLast;
        outputCount = outputEnd - outputBegin;
        __ubuf__ int32_t* const outputIndexPtr =
            reinterpret_cast<__ubuf__ int32_t*>(outputIndices.GetPhyAddr());
#pragma unroll 4
        for (uint32_t localPos = 0U; localPos < outputCount; ++localPos) {
            const uint16_t source =
                static_cast<uint16_t>(entries[outputBegin + localPos]);
            outputIndexPtr[localPos] = static_cast<int32_t>(source) << 1U;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        Gather(
            outputValues.ReinterpretCast<half>(), inputValues.ReinterpretCast<half>(),
            outputIndices.ReinterpretCast<uint32_t>(), 0U, outputCount);
        PipeBarrier<PIPE_V>();
        ShiftRight(
            outputIndices, outputIndices, static_cast<int32_t>(1),
            static_cast<int32_t>(outputCount));
    }

    __aicore__ inline bool HasAtLeastTwoMatches(
        LocalTensor<uint8_t> matchMask, uint32_t maskBytes)
    {
        uint32_t matchCount = 0U;
        for (uint32_t byte = 0U; byte < maskBytes; ++byte) {
            uint8_t bits = matchMask.GetValue(byte);
            while (bits != 0U) {
                matchCount += static_cast<uint32_t>(bits & 1U);
                if (matchCount >= 2U) {
                    return true;
                }
                bits >>= 1U;
            }
        }
        return false;
    }

    __aicore__ inline bool HasAdjacentHalfSelectedTie(LocalTensor<uint16_t> selectedValues)
    {
        uint16_t previous = selectedValues.GetValue(0U);
        uint16_t previousKey = IsHalfNan(previous) ? 0xffffU
                                                    : static_cast<uint16_t>(HalfOrderKey(previous));
        for (uint32_t outputPos = 1U; outputPos < topK_; ++outputPos) {
            const uint16_t current = selectedValues.GetValue(outputPos);
            const uint16_t currentKey = IsHalfNan(current) ? 0xffffU
                                                           : static_cast<uint16_t>(HalfOrderKey(current));
            if (currentKey == previousKey) {
                return true;
            }
            previousKey = currentKey;
        }
        return false;
    }

    __aicore__ inline void LoadLocalInput(uint64_t inputBase, uint32_t rowCount)
    {
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        const uint32_t validWords = rowCount * dimSize_ * 2U;
        const uint32_t alignedWords = (validWords + 7U) / 8U * 8U;
        DataCopyExtParams copyParams{
            1U,
            rowCount * dimSize_ * static_cast<uint32_t>(sizeof(int64_t)),
            0U,
            0U,
            0U};
        DataCopyPadExtParams<uint32_t> padParams{
            false, 0U, static_cast<uint8_t>(alignedWords - validWords), 0U};
        DataCopyPad(localInputWords_, inputWords_[inputBase * 2U], copyParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    __aicore__ inline void LoadLocalInputForVector(
        uint64_t inputBase, uint32_t rowCount, uint32_t axisSize)
    {
        const uint32_t validWords = rowCount * axisSize * 2U;
        const uint32_t alignedWords = (validWords + 7U) / 8U * 8U;
        DataCopyExtParams copyParams{
            1U,
            rowCount * axisSize * static_cast<uint32_t>(sizeof(int64_t)),
            0U,
            0U,
            0U};
        DataCopyPadExtParams<uint32_t> padParams{
            false, 0U, static_cast<uint8_t>(alignedWords - validWords), 0U};
        DataCopyPad(localInputWords_, inputWords_[inputBase * 2U], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void ComputeRow(
        uint32_t row, bool inputLoaded, bool skipUniqueTopOne = false)
    {
        const uint64_t inputBase = InputBase(row);
        const uint64_t outputBase = OutputBase(row);
        const uint64_t orderBase = static_cast<uint64_t>(row) * dimSize_;
        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            useHalfOrderKeys_ = dimSize_ <= LOCAL_ORDER_CAPACITY;
            if (useHalfOrderKeys_) {
                for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
                    const uint16_t bits = InputValue(inputBase, inputPos);
                    HalfOrderKeys()[inputPos] = HalfOrderKeyWithNan(bits);
                }
            }
        }
        if constexpr (sizeof(T) == sizeof(int64_t)) {
            if (!inputLoaded && useLocalInputStorage_) {
                localInputWordOffset_ = 0U;
                LoadLocalInput(inputBase, 1U);
            }
        }
        const bool usePartialSort = static_cast<uint64_t>(topK_) * 64U <= dimSize_;
        if (usePartialSort) {
            PartialSortStreaming(orderBase, inputBase);
        } else {
            const bool selectedUniqueTopOne = !skipUniqueTopOne &&
                topK_ == 1U && TrySelectUniqueTopOne(orderBase, inputBase);
            if (!selectedUniqueTopOne) {
                for (uint32_t inputPos = 0U; inputPos < dimSize_; ++inputPos) {
                    SetWorkIndex(orderBase, inputPos, inputPos);
                }
                SelectNth(orderBase, inputBase, topK_ - 1U);
                if (sorted_) {
                    SortRange(orderBase, inputBase, 0U, topK_ - 1U);
                }
            }
        }
        for (uint32_t outputPos = 0U; outputPos < topK_; ++outputPos) {
            const uint32_t inputPos = WorkIndex(orderBase, outputPos);
            WriteSelected(outputBase, outputPos, inputBase, inputPos);
        }
        if (innerSize_ != 1U) {
            DataCacheCleanAndInvalid<T,
                                     CacheLine::SINGLE_CACHE_LINE,
                                     DcciDst::CACHELINE_OUT>(values_[outputBase]);
            DataCacheCleanAndInvalid<int32_t,
                                     CacheLine::SINGLE_CACHE_LINE,
                                     DcciDst::CACHELINE_OUT>(indices_[outputBase]);
            if (topK_ > 1U) {
                const uint64_t outputLast =
                    outputBase + static_cast<uint64_t>(topK_ - 1U) * innerSize_;
                DataCacheCleanAndInvalid<T,
                                         CacheLine::SINGLE_CACHE_LINE,
                                         DcciDst::CACHELINE_OUT>(values_[outputLast]);
                DataCacheCleanAndInvalid<int32_t,
                                         CacheLine::SINGLE_CACHE_LINE,
                                         DcciDst::CACHELINE_OUT>(indices_[outputLast]);
            }
        }
    }

private:
    GlobalTensor<T> input_;
    GlobalTensor<half> inputHalf_;
    GlobalTensor<float> inputFloat_;
    GlobalTensor<uint32_t> inputWords_;
    GlobalTensor<T> values_;
    GlobalTensor<half> valuesHalf_;
    GlobalTensor<float> valuesFloat_;
    GlobalTensor<uint32_t> valueWords_;
    GlobalTensor<int32_t> indices_;
    GlobalTensor<int32_t> order_;
    TPipe pipe_;
    TBuf<TPosition::VECIN> inputBuffer_;
    TBuf<TPosition::VECIN> vectorInputBuffer_;
    TBuf<TPosition::VECIN> vectorInputIndexBuffer_;
    TBuf<TPosition::VECOUT> vectorValueBuffer_;
    TBuf<TPosition::VECOUT> vectorOutputIndexBuffer_;
    TBuf<TPosition::VECOUT> halfSmallRowValueBuffer_;
    TBuf<TPosition::VECOUT> halfSmallRowIndexBuffer_;
    TBuf<TPosition::VECOUT> halfOutputValueBuffer_;
    TBuf<TPosition::VECOUT> halfOutputIndexBuffer_;
    TBuf<TPosition::VECOUT> int64OutputValueBuffer_;
    TBuf<TPosition::VECOUT> int64OutputIndexBuffer_;
    TBuf<TPosition::VECCALC> vectorTmpBuffer_;
    TBuf<TPosition::VECCALC> int64VectorScratchBuffer_;
    LocalTensor<uint32_t> localInputWords_;
    LocalTensor<T> localSmallInput_;
    LocalTensor<T> halfOutputValues_;
    LocalTensor<int32_t> halfOutputIndices_;
    TopkTiling vectorTopkTiling_;
    LocalOrderType localOrder_[sizeof(T) == sizeof(uint16_t) ? 1U : LOCAL_ORDER_CAPACITY];
    HalfOrderStorage<T> halfOrderStorage_;
    uint32_t localInputWordOffset_ = 0U;
    uint32_t localSmallInputOffset_ = 0U;
    uint32_t dimSize_ = 0U;
    uint32_t innerSize_ = 0U;
    uint32_t totalRows_ = 0U;
    uint32_t topK_ = 0U;
    uint32_t rowsPerBlock_ = 1U;
    uint32_t rowsPerOutputBatch_ = 1U;
    bool useLargest_ = true;
    bool sorted_ = true;
    bool useLocalOrderStorage_ = true;
    bool useLocalInputStorage_ = false;
    bool useHalfOrderKeys_ = false;
    bool useVectorTopK_ = false;
    bool useHalfSmallRowSelection_ = false;
    bool useHalfOutputStaging_ = false;
    bool useHalfDirectSpecialized_ = false;
    bool useLocalSmallInput_ = false;
    bool useInt64SmallAxisSelection_ = false;
    bool useVectorInt64TopOne_ = false;
    uint32_t vectorInner_ = 0U;
    uint32_t vectorTmpBytes_ = 0U;
    uint32_t vectorValueCount_ = 0U;
    uint32_t vectorIndexCount_ = 0U;
};

} // namespace NsTopK
#endif // TOPK_H
