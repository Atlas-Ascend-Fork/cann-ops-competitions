#pragma once
#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "trace_tiling_data.h"
#include "trace_tiling_key.h"

namespace trace_impl
{

template <pipe_t from, pipe_t to> __aicore__ inline void Fence()
{
    asc_sync_notify(from, to, EVENT_ID0);
    asc_sync_wait(from, to, EVENT_ID0);
}

union FloatBits {
    float value;
    uint32_t bits;
};

__aicore__ inline void SumDense(__ubuf__ float *dst, __ubuf__ float *values, uint32_t count,
                                __ubuf__ float *scratch)
{
    if (count > 64) {
        asc_repeat_reduce_sum(scratch, values, count);
        asc_sync_pipe(PIPE_V);
        asc_repeat_reduce_sum(dst, scratch, (count + 63) / 64);
    } else {
        asc_repeat_reduce_sum(dst, values, count);
    }
}

// Reduce `count` floats stored one per 32-byte block at fixed `lane` (0..7).
__aicore__ inline void ReduceMaskedFloat(__ubuf__ float *sum, __ubuf__ float *blocks, uint32_t count,
                                         uint32_t lane, __ubuf__ float *partial, __ubuf__ float *scratch)
{
    if (count == 0) {
        asc_duplicate(sum, 0.0f, 8U);
        return;
    }
    const uint64_t mask = 0x0101010101010101ULL << lane;
    const uint32_t groups = count / 8;
    const uint32_t rem = count & 7U;
    if (groups > 0) {
        asc_set_vector_mask(0, mask);
        for (uint32_t off = 0; off < groups; off += 248) {
            const uint32_t chunk = groups - off < 248 ? groups - off : 248;
            asc_repeat_reduce_sum(partial + off, blocks + off * 64, static_cast<uint8_t>(chunk), 1, 1, 8);
        }
    }
    __ubuf__ float *remDst = groups > 0 ? scratch : sum;
    if (rem > 0) {
        const uint64_t valid = (1ULL << (8 * rem)) - 1;
        asc_set_vector_mask(0, mask & valid);
        asc_repeat_reduce_sum(remDst, blocks + groups * 64, 1, 1, 1, 8);
    }
    asc_set_vector_mask(~0ULL, ~0ULL);
    if (groups > 0) {
        asc_sync_pipe(PIPE_V);
        SumDense(sum, partial, groups, scratch + 32);
        if (rem > 0) {
            asc_sync_pipe(PIPE_V);
            asc_add(sum, sum, remDst, 1U);
        }
    }
}

// Pack one half per 32-byte block at `lane` (0..15), promote to FP32, and sum.
__aicore__ inline void ReduceMaskedHalf(__ubuf__ float *sum, __ubuf__ half *blocks, uint32_t count,
                                        uint32_t lane, __ubuf__ half *packed, __ubuf__ float *floats,
                                        __ubuf__ float *scratch)
{
    if (count == 0) {
        asc_duplicate(sum, 0.0f, 8U);
        return;
    }
    const uint64_t bits = 0x0001000100010001ULL << lane;
    asc_set_vector_mask(bits, bits);
    for (uint32_t off = 0; off < count; off += 1920) {
        const uint32_t chunk = count - off < 1920 ? count - off : 1920;
        asc_datablock_reduce_sum(packed + off, blocks + off * 16, (chunk + 7) / 8, 1, 1, 8);
    }
    asc_set_vector_mask(~0ULL, ~0ULL);
    asc_sync_pipe(PIPE_V);
    asc_half2float(floats, packed, count);
    asc_sync_pipe(PIPE_V);
    SumDense(sum, floats, count, scratch);
}

template <typename T>
__aicore__ inline void StoreFromVec(__gm__ T *output, __ubuf__ float *sum)
{
    if constexpr (sizeof(T) == 2) {
        auto native = reinterpret_cast<__ubuf__ half *>(sum + 16);
        asc_sync_pipe(PIPE_V);
        asc_float2half_rn(native, sum, 1U);
        Fence<PIPE_V, PIPE_MTE3>();
        asc_copy_ub2gm_align(output, native, 2);
    } else {
        Fence<PIPE_V, PIPE_MTE3>();
        asc_copy_ub2gm_align(output, sum, 4);
    }
}

template <typename T> __aicore__ inline void CopyOne(__gm__ T *x, __gm__ T *y)
{
    auto raw = reinterpret_cast<__ubuf__ T *>(0);
    asc_copy_gm2ub_align(raw, x, sizeof(T));
    Fence<PIPE_MTE2, PIPE_MTE3>();
    asc_copy_ub2gm_align(y, raw, sizeof(T));
}

template <typename W> __aicore__ inline void StoreScalarAIC(__gm__ W *yp, W src)
{
    if ((reinterpret_cast<uint64_t>(yp) & 127U) <= 32U - sizeof(W)) {
        AscendC::WriteGmByPassDCache(yp, src);
        dsb(DSB_DDR);
        return;
    }
    AscendC::GlobalTensor<W> target;
    target.SetGlobalBuffer(yp);
    AscendC::DataCacheCleanAndInvalid<W, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(target);
    dsb(DSB_DDR);
    target.SetValue(0, src);
    dsb(DSB_DDR);
    AscendC::DataCacheCleanAndInvalid<W, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(target);
    dsb(DSB_DDR);
}

template <typename T> __aicore__ inline void CopyOneAIC(__gm__ T *x, __gm__ T *y)
{
    using W = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    const W value = AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ W *>(x));
    StoreScalarAIC(reinterpret_cast<__gm__ W *>(y), value);
}

template <typename T, typename W> __aicore__ inline float LoadScalarFloat(__gm__ W *xp, uint32_t offset)
{
    union {
        W bits;
        T val;
    } u;
    u.bits = AscendC::ReadGmByPassDCache(xp + offset);
    return static_cast<float>(u.val);
}

template <typename T> __aicore__ inline void PairAIC(__gm__ T *x, __gm__ T *y, uint32_t stride)
{
    using W = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    auto xp = reinterpret_cast<__gm__ W *>(x);
    auto yp = reinterpret_cast<__gm__ W *>(y);
    const float total = LoadScalarFloat<T>(xp, 0) + LoadScalarFloat<T>(xp, stride);
    union {
        W bits;
        T val;
    } out;
    out.val = static_cast<T>(total);
    StoreScalarAIC(yp, out.bits);
}

template <typename T> __aicore__ inline void SmallAIC(__gm__ T *x, __gm__ T *y, uint32_t length, uint32_t stride)
{
    using W = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    auto xp = reinterpret_cast<__gm__ W *>(x);
    auto yp = reinterpret_cast<__gm__ W *>(y);
    float total = 0.0f;
    for (uint32_t i = 0; i < length; ++i)
        total += LoadScalarFloat<T>(xp, i * stride);
    union {
        W bits;
        T val;
    } out;
    out.val = static_cast<T>(total);
    StoreScalarAIC(yp, out.bits);
}

template <typename T> __aicore__ inline void StoreTiny(__gm__ T *y, float value)
{
    auto word = reinterpret_cast<__ubuf__ T *>(1024);
    word[0] = static_cast<T>(value);
    Fence<PIPE_S, PIPE_MTE3>();
    asc_copy_ub2gm_align(y, word, sizeof(T));
}

template <typename T> __aicore__ inline void Narrow(__gm__ T *x, __gm__ T *y, uint32_t n, uint32_t stride)
{
    auto raw = reinterpret_cast<__ubuf__ T *>(0);
    uint32_t step = 32 / sizeof(T);
    const uint32_t span = (n - 1) * stride + 1;
    if (span * sizeof(T) <= 256 || (sizeof(T) == 4 && n == 8 && stride <= 17)) {
        asc_copy_gm2ub_align(raw, x, span * sizeof(T));
        step = stride;
    } else {
        asc_copy_gm2ub_align(raw, x, n, sizeof(T), 0, 0, (stride - 1) * sizeof(T), 0);
    }
    Fence<PIPE_MTE2, PIPE_S>();
    if (n == 2) {
        StoreTiny(y, static_cast<float>(raw[0]) + static_cast<float>(raw[step]));
        return;
    }
    float total = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
        total += static_cast<float>(raw[i * step]);
    StoreTiny(y, total);
}

template <typename T>
__aicore__ inline void ReduceShort(__gm__ T *input, uint32_t stride, uint32_t count, __ubuf__ float *sum)
{
    auto raw = reinterpret_cast<__ubuf__ T *>(0);
    auto partial = reinterpret_cast<__ubuf__ float *>(72 * 1024);
    auto scratch = reinterpret_cast<__ubuf__ float *>(76 * 1024);
    asc_copy_gm2ub_align(raw, input, count, sizeof(T), 0, 0, (stride - 1) * sizeof(T), 0);
    Fence<PIPE_MTE2, PIPE_V>();
    if constexpr (sizeof(T) == 2) {
        auto packed = reinterpret_cast<__ubuf__ half *>(64 * 1024);
        auto floats = reinterpret_cast<__ubuf__ float *>(68 * 1024);
        ReduceMaskedHalf(sum, raw, count, 0, packed, floats, scratch);
    } else {
        ReduceMaskedFloat(sum, raw, count, 0, partial, scratch);
    }
}

template <typename T>
__aicore__ inline void RunSerial(__gm__ T *input, __gm__ T *output, uint32_t length, uint32_t stride)
{
    if (stride * sizeof(T) >= 1024) {
        AscendC::GlobalTensor<T> tensor;
        tensor.SetGlobalBuffer(input);
        tensor.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        input = const_cast<__gm__ T *>(tensor.GetPhyAddr(0));
    }
    auto sum = reinterpret_cast<__ubuf__ float *>(80 * 1024);
    auto tileSum = sum + 8;
    const uint32_t firstCount = length > 1024 ? 1024 : length;
    ReduceShort(input, stride, firstCount, sum);
    for (uint32_t i = 1024; i < length; i += 1024) {
        Fence<PIPE_V, PIPE_MTE2>();
        const uint32_t cnt = length - i > 1024 ? 1024 : length - i;
        ReduceShort(input + i * stride, stride, cnt, tileSum);
        asc_sync_pipe(PIPE_V);
        asc_add(sum, sum, tileSum, 1U);
    }
    StoreFromVec(output, sum);
}

// Residue-8 aligned partition for FP32. Every 8th diagonal element is `stride`
// 32B blocks apart and sits at the identical intra-block `lane`.
// If `cores % 8 == 1`, Core 0 is a dedicated coordinator (0 elements) and cores 1..cores-1
// form `(cores - 1) / 8` residue-8 groups. If `lightRoot > 0` and `cores % 8 == 0`,
// Core 0 takes `0` elements (when `lightRoot == 1`) or `64` elements (`lightRoot == 64`).
template <uint32_t columns, uint32_t diagonal, uint32_t lightRoot = 0, bool pipelined = false>
__aicore__ inline void ReduceResiduesFloat(__gm__ float *input, uint32_t id, uint32_t cores, uint32_t stride,
                                           uint32_t length, __ubuf__ float *sum)
{
    if constexpr (columns != 0)
        stride = columns + 1;
    if constexpr (diagonal != 0)
        length = diagonal;
    uint32_t residue, group, groups, begin, count;
    if ((cores & 7U) == 1U) {
        if (id == 0) {
            asc_duplicate(sum, 0.0f, 8U);
            return;
        }
        const uint32_t wid = id - 1;
        residue = wid & 7U;
        group = wid >> 3;
        groups = (cores - 1) >> 3;
        const uint32_t items = (length + 7 - residue) / 8;
        begin = items * group / groups;
        count = items * (group + 1) / groups - begin;
    } else {
        residue = id & 7U;
        group = id >> 3;
        groups = cores >> 3;
        const uint32_t items = (length + 7 - residue) / 8;
        if constexpr (lightRoot > 0) {
            const uint32_t rootTake = lightRoot == 1 ? 0U : (lightRoot == 2 ? (items * 5U / 32U) : lightRoot);
            if (residue == 0 && groups >= 4 && items > rootTake) {
                if (group == 0) {
                    begin = 0;
                    count = rootTake;
                } else {
                    const uint32_t rem = items - rootTake;
                    begin = rootTake + rem * (group - 1) / (groups - 1);
                    count = rootTake + rem * group / (groups - 1) - begin;
                }
            } else {
                begin = items * group / groups;
                count = items * (group + 1) / groups - begin;
            }
        } else {
            begin = items * group / groups;
            count = items * (group + 1) / groups - begin;
        }
    }
    auto blocks = reinterpret_cast<__ubuf__ float *>(0);
    auto partial = reinterpret_cast<__ubuf__ float *>(72 * 1024);
    auto scratch = reinterpret_cast<__ubuf__ float *>(76 * 1024);
    if (count == 0) {
        asc_duplicate(sum, 0.0f, 8U);
        return;
    }
    const uint32_t first = (residue + 8 * begin) * stride;
    const uint32_t lane = ((reinterpret_cast<uint64_t>(input) >> 2) + first) & 7U;
    const uint32_t last = first + (count - 1) * 8 * stride;
    const bool head = first == 0 && lane != 0;
    const bool tail = last + 7 - lane > (length - 1) * stride;
    if constexpr (pipelined) {
        if (count > 128) {
            const uint32_t cut = count > 160 ? ((count - 80) / 8) * 8 : ((count / 16) * 8);
            if (head)
                asc_copy_gm2ub_align(blocks, input, 1, 4, lane, 7 - lane, 0, 0);
            if (cut > head)
                asc_copy_gm2ub(blocks + 8 * head, input + (first + head * 8 * stride - lane), cut - head, 1,
                               stride - 1, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
            const uint32_t c2 = count - cut;
            const uint32_t first2 = first + cut * 8 * stride;
            if (c2 > tail)
                asc_copy_gm2ub(blocks + 8 * cut, input + (first2 - lane), c2 - tail, 1, stride - 1, 0);
            if (tail)
                asc_copy_gm2ub_align(blocks + 8 * (count - 1), input + last, 1, 4, lane, 7 - lane, 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
            ReduceMaskedFloat(sum, blocks, cut, lane, partial, scratch);
            asc_sync_pipe(PIPE_V);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
            auto remSum = sum + 8;
            ReduceMaskedFloat(remSum, blocks + 8 * cut, c2, lane, partial, scratch);
            asc_sync_pipe(PIPE_V);
            asc_add(sum, sum, remSum, 1U);
            return;
        }
    }
    if (count == 1 && head && tail) {
        asc_copy_gm2ub_align(blocks, input, 1, 4, lane, 7 - lane, 0, 0);
    } else {
        if (head)
            asc_copy_gm2ub_align(blocks, input, 1, 4, lane, 7 - lane, 0, 0);
        if (count > head + tail)
            asc_copy_gm2ub(blocks + 8 * head, input + (first + head * 8 * stride - lane), count - head - tail,
                           1, stride - 1, 0);
        if (tail)
            asc_copy_gm2ub_align(blocks + 8 * (count - 1), input + last, 1, 4, lane, 7 - lane, 0, 0);
    }
    Fence<PIPE_MTE2, PIPE_V>();
    ReduceMaskedFloat(sum, blocks, count, lane, partial, scratch);
}

// Residue-16 aligned partition for FP16. Every 16th diagonal element is `stride`
// 32B blocks apart and sits at the identical intra-block `lane`.
template <uint32_t columns, uint32_t diagonal>
__aicore__ inline void ReduceResiduesHalf(__gm__ half *input, uint32_t id, uint32_t cores, uint32_t stride,
                                          uint32_t length, __ubuf__ float *sum)
{
    if constexpr (columns != 0)
        stride = columns + 1;
    if constexpr (diagonal != 0)
        length = diagonal;
    uint32_t residue, group, groups, begin, count;
    if ((cores & 15U) == 1U) {
        if (id == 0) {
            asc_duplicate(sum, 0.0f, 8U);
            return;
        }
        const uint32_t wid = id - 1;
        residue = wid & 15U;
        group = wid >> 4;
        groups = (cores - 1) >> 4;
    } else {
        residue = id & 15U;
        group = id >> 4;
        groups = cores >> 4;
    }
    const uint32_t items = (length + 15 - residue) / 16;
    begin = items * group / groups;
    count = items * (group + 1) / groups - begin;
    auto blocks = reinterpret_cast<__ubuf__ half *>(0);
    auto packed = reinterpret_cast<__ubuf__ half *>(64 * 1024);
    auto floats = reinterpret_cast<__ubuf__ float *>(68 * 1024);
    auto scratch = reinterpret_cast<__ubuf__ float *>(76 * 1024);
    if (count == 0) {
        asc_duplicate(sum, 0.0f, 8U);
        return;
    }
    const uint32_t first = (residue + 16 * begin) * stride;
    const uint32_t lane = ((reinterpret_cast<uint64_t>(input) >> 1) + first) & 15U;
    const uint32_t last = first + (count - 1) * 16 * stride;
    const bool head = first == 0 && lane != 0;
    const bool tail = last + 15 - lane > (length - 1) * stride;
    if (count == 1 && head && tail) {
        asc_copy_gm2ub_align(blocks, input, 1, 2, lane, 15 - lane, 0, 0);
    } else {
        if (head)
            asc_copy_gm2ub_align(blocks, input, 1, 2, lane, 15 - lane, 0, 0);
        if (count > head + tail)
            asc_copy_gm2ub(blocks + 16 * head, input + (first + head * 16 * stride - lane), count - head - tail,
                           1, stride - 1, 0);
        if (tail)
            asc_copy_gm2ub_align(blocks + 16 * (count - 1), input + last, 1, 2, lane, 15 - lane, 0, 0);
    }
    Fence<PIPE_MTE2, PIPE_V>();
    ReduceMaskedHalf(sum, blocks, count, lane, packed, floats, scratch);
}

template <typename T, uint32_t columns, uint32_t diagonal>
__aicore__ inline void ReduceContiguous(__gm__ T *source, uint32_t id, uint32_t cores, uint32_t stride,
                                        uint32_t length, __ubuf__ float *sum)
{
    if constexpr (columns != 0)
        stride = columns + 1;
    if constexpr (diagonal != 0)
        length = diagonal;
    uint32_t begin, count;
    if ((cores & 7U) == 1U) {
        if (id == 0) {
            asc_duplicate(sum, 0.0f, 8U);
            return;
        }
        begin = length * (id - 1) / (cores - 1);
        count = length * id / (cores - 1) - begin;
    } else {
        begin = length * id / cores;
        count = length * (id + 1) / cores - begin;
    }
    if (count == 0) {
        asc_duplicate(sum, 0.0f, 8U);
        return;
    }
    const uint32_t firstCount = count > 1024 ? 1024 : count;
    ReduceShort(source + begin * stride, stride, firstCount, sum);
    auto tileSum = sum + 8;
    for (uint32_t i = 1024; i < count; i += 1024) {
        Fence<PIPE_V, PIPE_MTE2>();
        const uint32_t cnt = count - i > 1024 ? 1024 : count - i;
        ReduceShort(source + (begin + i) * stride, stride, cnt, tileSum);
        asc_sync_pipe(PIPE_V);
        asc_add(sum, sum, tileSum, 1U);
    }
}

template <typename T, uint32_t columns = 0, uint32_t diagonal = 0>
__aicore__ inline void PrefetchedTrace(__gm__ T *input, __gm__ T *output, const __gm__ TraceTilingData *data)
{
    uint32_t id = asc_get_block_idx(), cores = asc_get_block_num();
    const uint32_t length = diagonal ? diagonal : data->length, stride = columns ? columns + 1 : data->stride;
    auto raw = reinterpret_cast<__ubuf__ T *>(0);
    if (id) {
        uint32_t lo = length * id / cores, hi = length * (id + 1) / cores;
        asc_copy_gm2ub_align(raw, input + lo * stride, hi - lo, sizeof(T), 0, 0, (stride - 1) * sizeof(T), 0);
        Fence<PIPE_MTE2, PIPE_S>();
        return;
    }
    RunSerial(input, output, length, stride);
}

template <uint32_t columns, uint32_t diagonal, typename T = float, bool contiguous = false,
          uint32_t slotFloats = 8, bool disableL2 = true, uint32_t lightRoot = 0, bool pipelined = false>
__aicore__ inline void ComputePartition(__gm__ T *source, uint32_t id, uint32_t cores, uint32_t stride,
                                        uint32_t length, __ubuf__ float *sum)
{
    if constexpr (sizeof(T) == 4 && !contiguous) {
        if (((cores & 7U) == 0 || (cores & 7U) == 1U) && (stride & 7U) != 0)
            ReduceResiduesFloat<columns, diagonal, lightRoot, pipelined>(source, id, cores, stride, length, sum);
        else
            ReduceContiguous<T, columns, diagonal>(source, id, cores, stride, length, sum);
    } else if constexpr (sizeof(T) == 2 && !contiguous) {
        if (((cores & 15U) == 0 || (cores & 15U) == 1U) && (stride & 15U) != 0)
            ReduceResiduesHalf<columns, diagonal>(source, id, cores, stride, length, sum);
        else
            ReduceContiguous<T, columns, diagonal>(source, id, cores, stride, length, sum);
    } else {
        ReduceContiguous<T, columns, diagonal>(source, id, cores, stride, length, sum);
    }
}

template <uint32_t columns, uint32_t diagonal, typename T = float, bool contiguous = false,
          uint32_t slotFloats = 8, bool disableL2 = true, uint32_t lightRoot = 0, bool pipelined = false>
__aicore__ inline void RunParallelTrace(__gm__ T *input, __gm__ T *output, GM_ADDR workspace,
                                        const __gm__ TraceTilingData *data)
{
    const uint32_t id = asc_get_block_idx();
    const uint32_t cores = asc_get_block_num();
    const uint32_t length = diagonal ? diagonal : data->length;
    const uint32_t stride = columns ? columns + 1 : data->stride;
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(input);
    if constexpr (disableL2) {
        if (stride * sizeof(T) >= 1024)
            tensor.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    auto source = const_cast<__gm__ T *>(tensor.GetPhyAddr(0));
    auto sum = reinterpret_cast<__ubuf__ float *>(80 * 1024);
    if (cores == 1) {
        ComputePartition<columns, diagonal, T, contiguous, slotFloats, disableL2, lightRoot, pipelined>(
            source, 0, 1, stride, length, sum);
        StoreFromVec(output, sum);
        return;
    }
    auto slots = reinterpret_cast<__gm__ int32_t *>(AscendC::GetUserWorkspace(workspace));
    const uint32_t compactBytes = ((cores - 1) * 4 + 31) / 32 * 32;
    if (id == 0) {
        auto clear = reinterpret_cast<__ubuf__ uint32_t *>(84 * 1024);
        if constexpr (slotFloats == 1) {
            asc_duplicate(clear, 0x7fffffffU, compactBytes / 4);
            Fence<PIPE_V, PIPE_MTE3>();
            asc_set_atomic_max_int();
            asc_copy_ub2gm(slots, clear, compactBytes);
            asc_set_atomic_none();
        } else if constexpr (slotFloats == 8) {
            asc_duplicate(clear, 0x7fffffffU, (cores - 1) * 8);
            Fence<PIPE_V, PIPE_MTE3>();
            asc_set_atomic_max_int();
            asc_copy_ub2gm(slots, clear, (cores - 1) * 32);
            asc_set_atomic_none();
        } else {
            asc_duplicate(clear, 0x7fffffffU, (cores - 1) * 8);
            Fence<PIPE_V, PIPE_MTE3>();
            asc_set_atomic_max_int();
            asc_copy_ub2gm(slots, clear, cores - 1, 1, 0, slotFloats / 8 - 1);
            asc_set_atomic_none();
        }
    }
    ComputePartition<columns, diagonal, T, contiguous, slotFloats, disableL2, lightRoot, pipelined>(
        source, id, cores, stride, length, sum);

    if (id != 0) {
        Fence<PIPE_V, PIPE_MTE3>();
        asc_set_atomic_min_int();
        asc_copy_ub2gm_align(slots + (id - 1) * slotFloats, reinterpret_cast<__ubuf__ int32_t *>(sum), 4);
        asc_set_atomic_none();
        return;
    }

    Fence<PIPE_MTE3, PIPE_MTE2>();
    auto records = reinterpret_cast<__ubuf__ float *>(88 * 1024);
    auto total = reinterpret_cast<__ubuf__ float *>(92 * 1024);
    const uint32_t groups = (cores + 7) / 8;
    const uint64_t workerMask = (cores - 1) >= 64 ? ~0ULL : ((1ULL << (cores - 1)) - 1ULL);
    if constexpr (slotFloats != 1) {
        Fence<PIPE_V, PIPE_S>();
        const float local0 = sum[0];
        if (cores & 7U) {
            asc_duplicate(records + cores * 8, 0.0f, (groups * 8 - cores) * 8);
            asc_sync_pipe(PIPE_V);
        }
        records[0] = local0;
        Fence<PIPE_S, PIPE_MTE2>();
    }
    for (uint32_t poll = 0; poll < 40; ++poll) {
        if constexpr (slotFloats == 1) {
            asc_copy_gm2ub(records, slots, compactBytes);
            Fence<PIPE_MTE2, PIPE_V>();
            asc_set_vector_mask(0, workerMask);
            asc_repeat_reduce_sum(total, records, 1, 1, 1, 8);
            asc_set_vector_mask(~0ULL, ~0ULL);
            asc_sync_pipe(PIPE_V);
            asc_add(total, total, sum, 1U);
        } else {
            if constexpr (slotFloats == 8) {
                asc_copy_gm2ub(records + 8, slots, (cores - 1) * 32);
            } else {
                asc_copy_gm2ub(records + 8, slots, cores - 1, 1, slotFloats / 8 - 1, 0);
            }
            Fence<PIPE_MTE2, PIPE_V>();
            if (groups > 1) {
                asc_set_vector_mask(0, 0x0101010101010101ULL);
                asc_repeat_reduce_sum(total + 8, records, groups, 1, 1, 8);
                asc_set_vector_mask(~0ULL, ~0ULL);
                asc_sync_pipe(PIPE_V);
                asc_repeat_reduce_sum(total, total + 8, groups);
            } else {
                asc_set_vector_mask(0, 0x0101010101010101ULL);
                asc_repeat_reduce_sum(total, records, 1, 1, 1, 8);
                asc_set_vector_mask(~0ULL, ~0ULL);
            }
        }
        Fence<PIPE_V, PIPE_S>();
        FloatBits ans;
        ans.value = total[0];
        if ((ans.bits & 0x7fffffffU) <= 0x7f800000U) {
            StoreFromVec(output, total);
            return;
        }
        if (poll == 1 || poll == 6 || poll == 15) {
            auto rawBits = reinterpret_cast<__ubuf__ uint32_t *>(records);
            uint32_t missing = 0;
            if constexpr (slotFloats == 1) {
                for (uint32_t j = 1; j < cores; ++j)
                    missing |= (rawBits[j - 1] == 0x7fffffffU);
            } else {
                for (uint32_t j = 1; j < cores; ++j)
                    missing |= (rawBits[j * 8] == 0x7fffffffU);
            }
            if (!missing) {
                StoreFromVec(output, total);
                return;
            }
        }
        Fence<PIPE_S, PIPE_MTE2>();
    }
    auto tmpSum = sum + 8;
    auto rawBits = reinterpret_cast<__ubuf__ uint32_t *>(records);
    for (uint32_t j = 1; j < cores; ++j) {
        const bool empty = slotFloats == 1 ? (rawBits[j - 1] == 0x7fffffffU) : (rawBits[j * 8] == 0x7fffffffU);
        if (empty) {
            ComputePartition<columns, diagonal, T, contiguous, slotFloats, disableL2, lightRoot, pipelined>(
                source, j, cores, stride, length, tmpSum);
            Fence<PIPE_V, PIPE_S>();
            if constexpr (slotFloats == 1)
                records[j - 1] = tmpSum[0];
            else
                records[j * 8] = tmpSum[0];
        }
    }
    Fence<PIPE_S, PIPE_V>();
    if constexpr (slotFloats == 1) {
        asc_set_vector_mask(0, workerMask);
        asc_repeat_reduce_sum(total, records, 1, 1, 1, 8);
        asc_set_vector_mask(~0ULL, ~0ULL);
        asc_sync_pipe(PIPE_V);
        asc_add(total, total, sum, 1U);
    } else if (groups > 1) {
        asc_set_vector_mask(0, 0x0101010101010101ULL);
        asc_repeat_reduce_sum(total + 8, records, groups, 1, 1, 8);
        asc_set_vector_mask(~0ULL, ~0ULL);
        asc_sync_pipe(PIPE_V);
        asc_repeat_reduce_sum(total, total + 8, groups);
    } else {
        asc_set_vector_mask(0, 0x0101010101010101ULL);
        asc_repeat_reduce_sum(total, records, 1, 1, 1, 8);
        asc_set_vector_mask(~0ULL, ~0ULL);
    }
    StoreFromVec(output, total);
}

template <uint32_t columns, uint32_t diagonal, typename T = float, bool contiguous = false,
          bool disableL2 = true, uint32_t lightRoot = 0, bool pipelined = false>
__aicore__ inline void RunParallelMix(__gm__ T *input, __gm__ T *output, GM_ADDR workspace,
                                      const __gm__ TraceTilingData *data)
{
    const uint32_t id = asc_get_block_idx();
    const uint32_t cores = asc_get_block_num();
    const uint32_t length = diagonal ? diagonal : data->length;
    const uint32_t stride = columns ? columns + 1 : data->stride;
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(input);
    if constexpr (disableL2) {
        if (stride * sizeof(T) >= 1024)
            tensor.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    auto source = const_cast<__gm__ T *>(tensor.GetPhyAddr(0));
    auto sum = reinterpret_cast<__ubuf__ float *>(80 * 1024);
    ComputePartition<columns, diagonal, T, contiguous, 8, disableL2, lightRoot, pipelined>(
        source, id, cores, stride, length, sum);
    if (cores == 1) {
        StoreFromVec(output, sum);
        return;
    }
    auto slots = reinterpret_cast<__gm__ float *>(AscendC::GetUserWorkspace(workspace));
    Fence<PIPE_V, PIPE_MTE3>();
    asc_copy_ub2gm(slots + id * 8, sum, 32);
    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(8);
    AscendC::CrossCoreWaitFlag(8);
    if (id != 0)
        return;
    Fence<PIPE_MTE3, PIPE_MTE2>();
    auto records = reinterpret_cast<__ubuf__ float *>(88 * 1024);
    auto total = reinterpret_cast<__ubuf__ float *>(92 * 1024);
    const uint32_t groups = (cores + 7) / 8;
    if (cores & 7U) {
        asc_duplicate(records + cores * 8, 0.0f, (groups * 8 - cores) * 8);
        asc_sync_pipe(PIPE_V);
    }
    asc_copy_gm2ub(records, slots, cores * 32);
    Fence<PIPE_MTE2, PIPE_V>();
    if (groups > 1) {
        asc_set_vector_mask(0, 0x0101010101010101ULL);
        asc_repeat_reduce_sum(total + 8, records, groups, 1, 1, 8);
        asc_set_vector_mask(~0ULL, ~0ULL);
        asc_sync_pipe(PIPE_V);
        asc_repeat_reduce_sum(total, total + 8, groups);
    } else {
        asc_set_vector_mask(0, 0x0101010101010101ULL);
        asc_repeat_reduce_sum(total, records, 1, 1, 1, 8);
        asc_set_vector_mask(~0ULL, ~0ULL);
    }
    StoreFromVec(output, total);
}

} // namespace trace_impl
