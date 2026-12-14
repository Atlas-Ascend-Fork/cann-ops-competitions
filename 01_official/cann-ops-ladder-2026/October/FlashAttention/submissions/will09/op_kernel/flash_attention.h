#ifndef FLASH_ATTENTION_H
#define FLASH_ATTENTION_H

#include "kernel_operator.h"
#include "flash_attention_tiling_data.h"

namespace NsFlashAttention {
using namespace AscendC;

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t Align(uint32_t a, uint32_t n) { return (a + n - 1) / n * n; }

__aicore__ inline bool UseWideSplitCube(const FlashAttentionTilingData& t) {
    return t.br == 128 && t.bc == 512 && t.seq % 128 == 0 && t.dim % 64 == 0 && t.dPad <= 128;
}

// A pair is one high and one low query block of a head. The two costs
// sum to the same causal column count for each pair.
__aicore__ inline uint32_t HalfDirectRows(uint32_t qs, const FlashAttentionTilingData& t) {
    // A half-full aligned final query block needs no padded QK/PV rows.
    return t.br == 128 && t.seq - qs == 64 ? 64 : t.br;
}
__aicore__ inline bool UseHalfPair(const FlashAttentionTilingData& t) {
    return t.qBlocks >= 2 && t.qBlocks % 2 == 0 && t.br == 128 &&
        (t.qBlocks / 2) * t.br <= t.bc && t.dPad <= 128 &&
        t.batches * t.heads * (t.qBlocks / 2) >= t.cores;
}
__aicore__ inline uint32_t HalfPairBoundary(uint32_t core, uint32_t heads,
    const FlashAttentionTilingData& t) {
    const uint32_t pairs = heads * (t.qBlocks / 2);
    if (pairs % t.cores == 0) return 2 * (uint64_t(core) * pairs / t.cores);
    if (t.qBlocks != 2) {
        const uint32_t weight = (uint64_t(core) * pairs * (t.seq + t.br + 256) + t.cores / 2) / t.cores;
        const uint32_t sum = t.seq + t.br + 256;
        const uint32_t k = weight / sum % (t.qBlocks / 2);
        const uint32_t hi = t.seq - k * t.br + 128, lo = (k + 1) * t.br + 128;
        const uint32_t tail = weight % sum;
        return 2 * (weight / sum) + (tail < hi / 2 ? 0 : tail < hi + lo / 2 ? 1 : 2);
    }
    const uint32_t hi = Align(t.seq, 64) + 128, lo = t.br + 128, sum = hi + lo;
    const uint32_t weight = (uint64_t(core) * pairs * sum + t.cores / 2) / t.cores;
    const uint32_t tail = weight % sum;
    return 2 * (weight / sum) + (tail < hi / 2 ? 0 : tail < hi + lo / 2 ? 1 : 2);
}
__aicore__ inline uint32_t HalfPairTask(uint32_t ordinal, uint32_t heads,
    const FlashAttentionTilingData& t) {
    const uint32_t pair = ordinal / 2;
    const uint32_t k = pair % (t.qBlocks / 2);
    return (ordinal % 2 ? t.qBlocks - 1 - k : k) * heads + pair / (t.qBlocks / 2);
}

__aicore__ inline bool UseWideHalfPair(const FlashAttentionTilingData& t) {
    return UseWideSplitCube(t) && UseHalfPair(t) && t.seq > t.bc && t.seq <= t.bc + 256;
}
template <bool Causal>
__aicore__ inline bool UseAlternatingFloatKv(const FlashAttentionTilingData& t) {
    return t.br == 128 && t.bc == 256 && t.seq > t.bc
        && t.seq <= t.bc + (Causal ? t.br : t.bc)
        && t.dim == t.dPad && t.dim <= 128 && t.dim % 32 == 0;
}

// Each AIV owns a 64-row sub-tile. On an aligned causal diagonal the
// first sub-tile does not need the final 64 columns. Compact its GM
// score/probability rows and omit those PV K panels on the cube.
__aicore__ inline uint32_t FloatCausalSubWidth(const FlashAttentionTilingData& t,
    uint32_t qs, uint32_t ks, uint32_t width) {
    if (t.seq % 64 != 0 || ks >= qs + 64) return width;
    return Min(width, Align(qs + 64 - ks, 64));
}

__aicore__ inline bool UseStreamFloatKvReuse(const FlashAttentionTilingData& t) {
    return t.br == 128 && t.bc == 256 && t.seq > t.bc && t.seq <= 2 * t.bc
        && t.dim == t.dPad && t.dim > 128 && t.dim <= 256 && t.dim % 32 == 0;
}

template <bool Causal>
__aicore__ inline uint32_t FloatKvTaskBoundary(uint32_t core, uint32_t heads,
    const FlashAttentionTilingData& t) {
    if constexpr (Causal) {
        // The largest query blocks use two KV steps, then the remaining blocks use one.
        const uint32_t doubleBlocks = t.qBlocks - t.bc / t.br;
        const uint32_t perHead = t.qBlocks + doubleBlocks;
        const uint32_t weight = (uint64_t(core) * heads * perHead + t.cores / 2) / t.cores;
        const uint32_t tail = weight % perHead;
        const uint32_t qBlock = tail < 2 * doubleBlocks ? (tail + 1) / 2 : tail - doubleBlocks;
        return weight / perHead * t.qBlocks + qBlock;
    }
    return uint64_t(core) * heads * t.qBlocks / t.cores;
}

__aicore__ inline uint32_t FloatKvTask(uint32_t ordinal, uint32_t heads,
    const FlashAttentionTilingData& t) {
    return ordinal % t.qBlocks * heads + ordinal / t.qBlocks;
}

template <bool Causal>
__aicore__ inline bool ReverseFloatKv(uint32_t qs, uint32_t end, const FlashAttentionTilingData& t) {
    if constexpr (Causal) return end > t.bc && ((qs / t.br - t.bc / t.br) & 1) == 0;
    return (qs / t.br & 1) != 0;
}


// Keep complete heads resident, splitting only the final partial wave across idle cubes.
struct FusedHeadTask {
    uint32_t head, begin, end;
};
__aicore__ inline uint32_t FusedHeadCount(uint32_t core, const FlashAttentionTilingData& t) {
    const uint32_t heads = t.batches * t.heads, rem = heads % t.cores;
    return heads / t.cores + (core < Min(t.cores, rem * 2));
}
__aicore__ inline FusedHeadTask FusedHeadAt(uint32_t core, uint32_t step, const FlashAttentionTilingData& t) {
    const uint32_t heads = t.batches * t.heads, full = heads / t.cores, rem = heads % t.cores;
    if (step < full) return {step * t.cores + core, 0, t.seq};
    const uint32_t combined = rem * 2 > t.cores ? rem * 2 - t.cores : 0;
    if (core < combined) return {full * t.cores + core, 0, t.seq};
    const uint32_t tail = core - combined;
    return {full * t.cores + combined + tail / 2, (tail & 1) * 128, tail & 1 ? t.seq : 128};
}

template <HardEvent event>
__aicore__ inline void Sync() {
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

__aicore__ inline uint32_t EarlyScoreWidth(const FlashAttentionTilingData& t) {
    return t.br;
}

template <bool HalfScore, typename T>
struct ScoreType { using Type = float; };
template <typename T>
struct ScoreType<true, T> { using Type = T; };

template <typename T, bool Causal, bool HasMask, bool DirectOnly, bool HalfScore = false, bool ScaledWide = false, bool DeepHalf = false>
class TileWorkspace {
protected:
    using Score = typename ScoreType<HalfScore, T>::Type;
    GlobalTensor<Score> scoreGm;
    GlobalTensor<T> probGm, outputGm;
    GlobalTensor<float> earlyScoreGm;
    uint32_t outStride;
    __aicore__ inline void BindWorkspace(GM_ADDR ws, uint32_t core, const FlashAttentionTilingData& t) {
        outStride = Align(t.dPad, 16);
        const uint32_t n = t.br * t.bc, o = t.br * outStride;
        const uint32_t outputBytes = DirectOnly ? 0 : sizeof(T) * o;
        const uint32_t earlyBytes = ScaledWide && Causal ? sizeof(float) * t.br * EarlyScoreWidth(t) : 0;
        const uint32_t scoreProbOutputBytes = (sizeof(Score) + sizeof(T)) * n + outputBytes;
        auto ptr = GetUserWorkspace(ws) + 2ULL * core * (scoreProbOutputBytes + earlyBytes);
        scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ Score*>(ptr));
        probGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr + 2 * sizeof(Score) * n));
        if constexpr (!DirectOnly)
            outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr + (2 * sizeof(Score) + 2 * sizeof(T)) * n));
        if constexpr (ScaledWide && Causal)
            earlyScoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ptr + 2 * scoreProbOutputBytes));
    }
    __aicore__ inline bool DirectTaskOutput(uint32_t kvEnd, const FlashAttentionTilingData& t) {
        return DirectOnly || (kvEnd <= t.bc && t.dim == outStride);
    }
    __aicore__ inline uint32_t TaskIndex(uint32_t waveStart, uint32_t core, bool reverse,
        uint32_t tasks, uint32_t cores) {
        if constexpr (Causal) {
            // Alternate core order so a core that receives heavy tasks in one wave
            // receives lighter tasks in the next.
            if (reverse) return waveStart + Min(cores, tasks - waveStart) - 1 - core;
        }
        return waveStart + core;
    }
    __aicore__ inline uint32_t QStart(uint32_t task, uint32_t heads, const FlashAttentionTilingData& t) {
        const uint32_t qb = task / heads;
        return (Causal ? t.qBlocks - 1 - qb : qb) * t.br;
    }
    __aicore__ inline uint32_t KvEnd(uint32_t qStart, const FlashAttentionTilingData& t) {
        return Causal ? Min(qStart + t.br, t.seq) : t.seq;
    }
    __aicore__ inline uint32_t KvWidth(uint32_t start, uint32_t end, uint32_t width) {
        return Min(width, Align(end - start, 64));
    }
};

#if defined(__DAV_C220_VEC__)
__aicore__ inline void RefinedReciprocal(const LocalTensor<float>& result,
    const LocalTensor<float>& denom, const LocalTensor<float>& scratch, uint32_t count) {
    Reciprocal(result, denom, count);
    Muls(scratch, denom, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Mul(scratch, result, scratch, count);
    PipeBarrier<PIPE_V>();
    Adds(scratch, scratch, 2.0f, count);
    PipeBarrier<PIPE_V>();
    Mul(result, result, scratch, count);
}


template <typename T, uint32_t Rows = 0, uint32_t D = 0, bool DenseCausal = false>
__aicore__ inline void RunRawTiny(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
    const FlashAttentionTilingData& t) {
    constexpr uint32_t seq = 8;
    const uint32_t dim = D ? D : t.dPad, qRows = Rows ? Rows : t.br;
    const uint32_t liveSeq = DenseCausal ? seq : t.seq;
    const uint32_t liveDim = DenseCausal ? dim : t.dim;
    const bool hasMask = !DenseCausal && t.hasMask;
    const uint32_t span = seq * dim, qCount = qRows * dim;
    GlobalTensor<T> q, k, v, out, mask;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qq));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kk));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vv));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oo));
    if (hasMask) mask.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mm));

    const LocalTensor<float> input(TPosition::VECCALC, 0, 768);
    const LocalTensor<float> work(TPosition::VECCALC, 3072, 2048);
    const LocalTensor<float> prob(TPosition::VECCALC, 11264, 64);
    const LocalTensor<float> stat(TPosition::VECCALC, 11520, 8);
    const LocalTensor<float> broadcast(TPosition::VECCALC, 11552, 512);
    constexpr uint32_t maskStride = 32 / sizeof(T);
    const LocalTensor<T> rawMask(TPosition::VECCALC, 13600, 8 * maskStride);
    const auto keys = input[qCount], values = keys[span];
    const auto raw = sizeof(T) == 2 ? LocalTensor<T>(TPosition::VECCALC, 13856, 768)
                                   : input.template ReinterpretCast<T>();
    const auto rawKeys = raw[qCount], rawValues = rawKeys[span];
    const auto stride = uint8_t(dim / 8), workStride = uint8_t(span / 8);
    const uint32_t blocks = DenseCausal ? seq / qRows : t.qBlocks;
    const uint32_t tasks = t.batches * t.heads * blocks;
    for (uint32_t task = GetBlockIdx(); task < tasks; task += t.cores) {
        const uint32_t bh = task / blocks, first = (task % blocks) * qRows;
        const uint32_t liveRows = DenseCausal || Rows == 1 ? qRows : Min(qRows, liveSeq - first);
        const int64_t offset = int64_t(bh) * liveSeq * liveDim;
        const int64_t qOffset = offset + first * liveDim;
        if (liveDim == dim) {
            DataCopy(raw, q[qOffset], liveRows * dim);
            DataCopy(rawKeys, k[offset], liveSeq * dim);
            DataCopy(rawValues, v[offset], liveSeq * dim);
        } else {
            DataCopyExtParams copy{uint16_t(liveRows), uint32_t(liveDim * sizeof(T)), 0, 0, 0};
            const DataCopyPadExtParams<T> pad{true, 0, uint8_t(dim - liveDim), T(0)};
            DataCopyPad(raw, q[qOffset], copy, pad);
            copy.blockCount = liveSeq;
            DataCopyPad(rawKeys, k[offset], copy, pad);
            DataCopyPad(rawValues, v[offset], copy, pad);
        }
        if (hasMask) {
            const int64_t maskOffset = (int64_t(bh / t.heads) * liveSeq + first) * liveSeq;
            DataCopyPad(rawMask, mask[maskOffset],
                {uint16_t(liveRows), uint32_t(liveSeq * sizeof(T)), 0, 0, 0},
                {true, 0, uint8_t(maskStride - liveSeq), T(0)});
        }
        Sync<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            if constexpr (DenseCausal) {
                Cast(input, raw, RoundMode::CAST_NONE, qCount + 2 * span);
            } else {
                Cast(input, raw, RoundMode::CAST_NONE, liveRows * dim);
                Cast(keys, rawKeys, RoundMode::CAST_NONE, liveSeq * dim);
                Cast(values, rawValues, RoundMode::CAST_NONE, liveSeq * dim);
            }
            PipeBarrier<PIPE_V>();
        }
        if (liveSeq < seq) Duplicate(values[liveSeq * dim], 0.0f, (seq - liveSeq) * dim);
        #pragma unroll
        for (uint32_t row = 0; row < (Rows ? Rows : liveRows); ++row)
            Mul(work[row * span], keys, input[row * dim], dim, seq, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(prob, work, dim, liveRows * seq, 1, 1, stride);
        PipeBarrier<PIPE_V>();
        Muls(prob, prob, t.scale, liveRows * seq);
        if constexpr (DenseCausal) {
            PipeBarrier<PIPE_V>();
            constexpr uint64_t rowBits = ~uint64_t(0) >> (64 - Rows * seq);
            uint64_t bits[2] = {(0x0080c0e0f0f8fcfeULL >> (first * seq)) & rowBits, 0};
            Duplicate(prob, -1.0e30f, bits, 1, 1, 8);
        } else {
            if (hasMask) {
                if constexpr (sizeof(T) == 2) {
                    for (uint32_t row = 0; row < liveRows; ++row)
                        Cast(work[row * seq], rawMask[row * maskStride], RoundMode::CAST_NONE, seq);
                    PipeBarrier<PIPE_V>();
                    Add(prob, prob, work, liveRows * seq);
                } else {
                    PipeBarrier<PIPE_V>();
                    Add(prob, prob, rawMask.template ReinterpretCast<float>(), liveRows * seq);
                }
            }
            if (t.causal) {
                PipeBarrier<PIPE_V>();
                for (uint32_t row = 0; row < liveRows; ++row) {
                    const uint32_t firstMasked = first + row + 1;
                    if (firstMasked < liveSeq) {
                        uint64_t bits[2] = {((1ULL << liveSeq) - 1) & (~0ULL << firstMasked), 0};
                        if (hasMask) Adds(prob[row * seq], prob[row * seq], -10000.0f, bits, 1, {1, 1, 8, 8});
                        else Duplicate(prob[row * seq], -1.0e30f, bits, 1, 1, 8);
                    }
                }
            }
            if (liveSeq < seq) {
                PipeBarrier<PIPE_V>();
                uint64_t bits[2] = {0xffULL & (~0ULL << liveSeq), 0};
                Duplicate(prob, -1.0e30f, bits, liveRows, 1, 1);
            }
        }
        PipeBarrier<PIPE_V>();
        WholeReduceMax(stat, prob, seq, liveRows, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, stat, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(prob, prob, broadcast, seq, liveRows, {1, 1, 1, 1, 1, 1});
        PipeBarrier<PIPE_V>();
        Exp(prob, prob, liveRows * seq);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(stat, prob, seq, liveRows, 1, 1, 1);
        Brcb(broadcast, prob, liveRows, {1, 8});
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t row = 0; row < (Rows ? Rows : liveRows); ++row)
            Mul(work[row * span], values, broadcast[row * seq * 8], dim, seq,
                {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < 4 * dim; col += 64)
            Add(work[col], work[col], work[4 * dim + col], Min(64, 4 * dim - col), liveRows,
                {1, 1, 1, workStride, workStride, workStride});
        PipeBarrier<PIPE_V>();
        Add(work, work, work[2 * dim], 2 * dim, liveRows, {1, 1, 1, workStride, workStride, workStride});
        Brcb(broadcast, stat, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Add(input, work, work[dim], dim, liveRows, {1, 1, 1, stride, workStride, workStride});
        PipeBarrier<PIPE_V>();
        Div(input, input, broadcast, dim, liveRows, {1, 1, 0, stride, stride, 1});
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(raw, input, RoundMode::CAST_RINT, liveRows * dim);
        }
        Sync<HardEvent::V_MTE3>();
        if (liveDim == dim) DataCopy(out[qOffset], raw, liveRows * dim);
        else DataCopyPad(out[qOffset], raw, {uint16_t(liveRows), uint32_t(liveDim * sizeof(T)), 0, 0, 0});
        if (task + t.cores < tasks) {
            Sync<HardEvent::MTE3_MTE2>();
            Sync<HardEvent::V_MTE2>();
        }
    }
}

template <typename T, uint32_t Rows = 0, uint32_t D = 0, bool DenseCausal = false, bool MaskedOnly = false>
__aicore__ inline void RunMicroTiny(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
    const FlashAttentionTilingData& t) {
    constexpr uint32_t seq = 8;
    const uint32_t dim = D ? D : t.dPad, qRows = Rows ? Rows : t.br;
    const uint32_t liveSeq = DenseCausal ? seq : t.seq;
    const uint32_t liveDim = DenseCausal || MaskedOnly ? dim : t.dim;
    const bool hasMask = MaskedOnly || (!DenseCausal && t.hasMask);
    const uint32_t span = seq * dim, qCount = qRows * dim;
    GlobalTensor<T> q, k, v, out, mask;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qq));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kk));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vv));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oo));
    if (hasMask) mask.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mm));

    const LocalTensor<float> input(TPosition::VECCALC, 0, 768);
    const LocalTensor<float> work(TPosition::VECCALC, 3072, 2048);
    const LocalTensor<float> probBuf(TPosition::VECCALC, 11264, 64);
    const LocalTensor<float> stat(TPosition::VECCALC, 11520, 8);
    const LocalTensor<float> broadcast(TPosition::VECCALC, 11552, 512);
    constexpr uint32_t maskStride = 32 / sizeof(T);
    const LocalTensor<T> rawMask(TPosition::VECCALC, 13600, 8 * maskStride);
    const auto keys = input[qCount], values = keys[span];
    const auto raw = sizeof(T) == 2 ? LocalTensor<T>(TPosition::VECCALC, 13856, 768)
                                   : input.template ReinterpretCast<T>();
    const auto rawKeys = raw[qCount], rawValues = rawKeys[span];
    const auto stride = uint8_t(dim / 8), workStride = uint8_t(span / 8);
    const uint32_t blocks = DenseCausal ? seq / qRows : t.qBlocks;
    const uint32_t task = GetBlockIdx();
    {
        auto prob=probBuf;
        const uint32_t bh = task / blocks, first = (task % blocks) * qRows;
        const uint32_t liveRows = DenseCausal || Rows == 1 ? qRows : Min(qRows, liveSeq - first);
        const int64_t offset = int64_t(bh) * liveSeq * liveDim;
        const int64_t qOffset = offset + first * liveDim;
        if (liveDim == dim) {
            DataCopy(raw, q[qOffset], liveRows * dim);
            DataCopy(rawKeys, k[offset], liveSeq * dim);
            if constexpr (MaskedOnly) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(rawValues, v[offset], liveSeq * dim);
        } else {
            DataCopyExtParams copy{uint16_t(liveRows), uint32_t(liveDim * sizeof(T)), 0, 0, 0};
            const DataCopyPadExtParams<T> pad{true, 0, uint8_t(dim - liveDim), T(0)};
            DataCopyPad(raw, q[qOffset], copy, pad);
            copy.blockCount = liveSeq;
            DataCopyPad(rawKeys, k[offset], copy, pad);
            DataCopyPad(rawValues, v[offset], copy, pad);
        }
        if (hasMask) {
            const int64_t maskOffset = (int64_t(bh / t.heads) * liveSeq + first) * liveSeq;
            DataCopyPad(rawMask, mask[maskOffset],
                {uint16_t(liveRows), uint32_t(liveSeq * sizeof(T)), 0, 0, 0},
                {true, 0, uint8_t(maskStride - liveSeq), T(0)});
        }
        if constexpr (MaskedOnly) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else Sync<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            if constexpr (DenseCausal) {
                Cast(input, raw, RoundMode::CAST_NONE, qCount + 2 * span);
            } else {
                Cast(input, raw, RoundMode::CAST_NONE, liveRows * dim);
                Cast(keys, rawKeys, RoundMode::CAST_NONE, liveSeq * dim);
                Cast(values, rawValues, RoundMode::CAST_NONE, liveSeq * dim);
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!MaskedOnly) {
            if (liveSeq < seq) Duplicate(values[liveSeq * dim], 0.0f, (seq - liveSeq) * dim);
        }
        #pragma unroll
        for (uint32_t row = 0; row < (Rows ? Rows : liveRows); ++row)
            Mul(work[row * span], keys, input[row * dim], dim, seq, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        const uint32_t pairs=liveRows*seq;
        if (dim == 8) BlockReduceSum(prob, work, pairs/8, 64, 1, 1, 8);
        else {
            BlockReduceSum(broadcast, work, pairs*dim/64, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            if (dim == 16)
                PairReduceSum(prob, broadcast, (pairs*2+63)/64, Min(64,pairs*2), 1, 1, 8);
            else {
                PairReduceSum(work, broadcast, (pairs*4+63)/64, Min(64,pairs*4), 1, 1, 8);
                PipeBarrier<PIPE_V>();
                PairReduceSum(prob, work, (pairs*2+63)/64, Min(64,pairs*2), 1, 1, 8);
            }
        }
        PipeBarrier<PIPE_V>();
        if (!hasMask) Muls(prob, prob, t.scale, liveRows * seq);
        if constexpr (DenseCausal) {
            PipeBarrier<PIPE_V>();
            constexpr uint64_t rowBits = ~uint64_t(0) >> (64 - Rows * seq);
            uint64_t bits[2] = {(0x0080c0e0f0f8fcfeULL >> (first * seq)) & rowBits, 0};
            Duplicate(prob, -1.0e30f, bits, 1, 1, 8);
        } else {
            if (hasMask) {
                if constexpr (sizeof(T) == 2) {
                    for (uint32_t row = 0; row < liveRows; ++row)
                        Cast(work[row * seq], rawMask[row * maskStride], RoundMode::CAST_NONE, seq);
                    PipeBarrier<PIPE_V>();
                    Muls(prob, prob, t.scale, liveRows * seq);
                    PipeBarrier<PIPE_V>();
                    Add(prob, prob, work, liveRows * seq);
                } else {
                    if constexpr (MaskedOnly) {
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        if (liveSeq < seq) Duplicate(values[liveSeq * dim],0.0f,(seq-liveSeq)*dim);
                    }
                    PipeBarrier<PIPE_V>();
                    Axpy(rawMask.template ReinterpretCast<float>(), prob, t.scale, liveRows * seq);
                    prob=rawMask.template ReinterpretCast<float>();
                }
            }
            if (!MaskedOnly && t.causal) {
                PipeBarrier<PIPE_V>();
                for (uint32_t row = 0; row < liveRows; ++row) {
                    const uint32_t firstMasked = first + row + 1;
                    if (firstMasked < liveSeq) {
                        uint64_t bits[2] = {((1ULL << liveSeq) - 1) & (~0ULL << firstMasked), 0};
                        if (hasMask) Adds(prob[row * seq], prob[row * seq], -10000.0f, bits, 1, {1, 1, 8, 8});
                        else Duplicate(prob[row * seq], -1.0e30f, bits, 1, 1, 8);
                    }
                }
            }
            if (liveSeq < seq) {
                PipeBarrier<PIPE_V>();
                uint64_t bits[2] = {0xffULL & (~0ULL << liveSeq), 0};
                Duplicate(prob, -1.0e30f, bits, liveRows, 1, 1);
            }
        }
        PipeBarrier<PIPE_V>();
        BlockReduceMax(stat, prob, 1, liveRows * seq, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, stat, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(prob, prob, broadcast, seq, liveRows, {1, 1, 1, 1, 1, 1});
        PipeBarrier<PIPE_V>();
        Exp(prob, prob, liveRows * seq);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(stat, prob, 1, liveRows * seq, 1, 1, 8);
        Brcb(broadcast, prob, liveRows, {1, 8});
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t row = 0; row < (Rows ? Rows : liveRows); ++row)
            Mul(work[row * span], values, broadcast[row * seq * 8], dim, seq,
                {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < 4 * dim; col += 64)
            Add(work[col], work[col], work[4 * dim + col], Min(64, 4 * dim - col), liveRows,
                {1, 1, 1, workStride, workStride, workStride});
        PipeBarrier<PIPE_V>();
        Add(work, work, work[2 * dim], 2 * dim, liveRows, {1, 1, 1, workStride, workStride, workStride});
        Brcb(broadcast, stat, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Add(input, work, work[dim], dim, liveRows, {1, 1, 1, stride, workStride, workStride});
        PipeBarrier<PIPE_V>();
        Div(input, input, broadcast, dim, liveRows, {1, 1, 0, stride, stride, 1});
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(raw, input, RoundMode::CAST_RINT, liveRows * dim);
        }
        Sync<HardEvent::V_MTE3>();
        if (liveDim == dim) DataCopy(out[qOffset], raw, liveRows * dim);
        else DataCopyPad(out[qOffset], raw, {uint16_t(liveRows), uint32_t(liveDim * sizeof(T)), 0, 0, 0});
    }
}


template <typename T>
__aicore__ inline void DispatchRawTiny(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR out,
    const FlashAttentionTilingData& t) {
    const bool denseCausal = !t.hasMask && t.causal && t.seq == 8 && t.dim == t.dPad;
    if (denseCausal && t.br == 2 && t.dPad == 16)
        RunRawTiny<T, 2, 16, true>(q, k, v, mask, out, t);
    else if (t.br == 1 && t.dPad == 32)
        RunRawTiny<T, 1, 32>(q, k, v, mask, out, t);
    else
        RunRawTiny<T>(q, k, v, mask, out, t);
}

// Balance causal row groups by the padded QK/PV work, not by the raw row count.
__aicore__ inline void RunBalancedHalf(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo,
    const FlashAttentionTilingData& t) {
    GlobalTensor<half> q,k,v,out;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qq));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kk));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vv));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(oo));
    const LocalTensor<float> keys(TPosition::VECCALC,0,4096);
    const LocalTensor<float> values(TPosition::VECCALC,16384,4096);
    const LocalTensor<float> query(TPosition::VECCALC,32768,1024);
    const LocalTensor<float> work(TPosition::VECCALC,36864,32768);
    const auto rawKeys=work.template ReinterpretCast<half>();
    const auto rawValues=rawKeys[4096];
    const auto rawQuery=rawValues[4096];
    const auto halfOut=rawKeys;
    const LocalTensor<float> prob(TPosition::VECCALC,167936,512);
    const LocalTensor<float> stat(TPosition::VECCALC,169984,16);
    const LocalTensor<float> broadcast(TPosition::VECCALC,170048,4096);
    const uint32_t dim=t.dPad,tasks=t.batches*t.heads*t.qBlocks;
    const uint8_t stride=dim/8;
    for(uint32_t task=GetBlockIdx();task<tasks;task+=t.cores) {
        const uint32_t bh=task/t.qBlocks,ordinal=task%t.qBlocks;
        // Pair large and small causal prefixes on adjacent vector cores.
        const uint32_t block=(ordinal&1) ? t.qBlocks-1-ordinal/2 : ordinal/2;
        uint32_t end=t.seq;
        for(uint32_t i=0;i<block;++i) end-=Min(end,Min(16,t.br/Align(end,8)));
        const uint32_t rows=Min(end,Min(16,t.br/Align(end,8))), first=end-rows;
        const uint32_t seq=Align(end,8),span=seq*dim,pairs=rows*seq,count=rows*dim;
        const uint8_t sStride=seq/8,pvStride=count/8;
        const int64_t offset=int64_t(bh)*t.seq*t.dim,qOffset=offset+first*t.dim;
        if(end<seq) {
            Duplicate(rawKeys[end*dim],half(0),(seq-end)*dim);
            Duplicate(rawValues[end*dim],half(0),(seq-end)*dim);
            Sync<HardEvent::V_MTE2>();
        }
        if(t.dim==dim) {
            DataCopy(rawQuery,q[qOffset],count);
            DataCopy(rawKeys,k[offset],end*dim);
            DataCopy(rawValues,v[offset],end*dim);
        } else {
            const DataCopyPadExtParams<half> pad{true,0,uint8_t(dim-t.dim),half(0)};
            DataCopyExtParams cp{uint16_t(rows),uint32_t(t.dim*2),0,0,0};
            DataCopyPad(rawQuery,q[qOffset],cp,pad);
            cp.blockCount=end;
            DataCopyPad(rawKeys,k[offset],cp,pad);
            DataCopyPad(rawValues,v[offset],cp,pad);
        }
        Sync<HardEvent::MTE2_V>();
        Cast(keys,rawKeys,RoundMode::CAST_NONE,seq*dim);
        Cast(values,rawValues,RoundMode::CAST_NONE,seq*dim);
        Cast(query,rawQuery,RoundMode::CAST_NONE,count);
        PipeBarrier<PIPE_V>();
        const uint8_t fdStride=dim/8;
        for(uint32_t r=0;r<rows;++r)
            Mul(work[r*span],keys,query[r*dim],dim,seq,{1,1,1,fdStride,fdStride,0});
        PipeBarrier<PIPE_V>();
        if(dim==64) {
            const auto intermediate=broadcast;
            for(uint32_t i=0;i<pairs;i+=248)
                BlockReduceSum(intermediate[i*8],work[i*dim],Min(248,pairs-i),64,1,1,8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(prob,intermediate,pairs/8,64,1,1,8);
        } else {
            for(uint32_t i=0;i<pairs;i+=128)
                WholeReduceSum(prob[i],work[i*dim],dim,Min(128,pairs-i),1,1,fdStride);
        }
        PipeBarrier<PIPE_V>();
        Muls(prob,prob,t.scale,pairs);
        PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<rows;++r) {
            const uint32_t valid=first+r+1;
            if(valid<seq) {
                uint64_t bits[2]={~0ULL<<valid,0};
                if(seq<64) bits[0]&=(1ULL<<seq)-1;
                Duplicate(prob[r*seq],-1.0e30f,bits,1,1,8);
            }
        }
        PipeBarrier<PIPE_V>();
        WholeReduceMax(stat,prob,seq,rows,1,1,sStride,ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast,stat,Align(rows,8)/8,{1,8});
        PipeBarrier<PIPE_V>();
        Sub(prob,prob,broadcast,seq,rows,{1,1,0,sStride,sStride,1});
        PipeBarrier<PIPE_V>();
        Exp(prob,prob,pairs);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(stat,prob,seq,rows,1,1,sStride);
        Brcb(broadcast,prob,pairs/8,{1,8});
        PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<rows;++r)
            Mul(work[r*dim],values,broadcast[r*seq*8],dim,seq,{1,1,0,pvStride,stride,1});
        PipeBarrier<PIPE_V>();
        uint32_t power=seq>=64?64:seq>=32?32:seq>=16?16:8;
        if(power<seq) {
            Add(work,work,work[power*count],(seq-power)*count);
            PipeBarrier<PIPE_V>();
        }
        for(uint32_t len=power*count/2;len>count;len/=2) {
            Add(work,work,work[len],len);
            PipeBarrier<PIPE_V>();
        }
        Brcb(broadcast,stat,Align(rows,8)/8,{1,8});
        Add(query,work,work[count],count);
        PipeBarrier<PIPE_V>();
        Div(query,query,broadcast,dim,rows,{1,1,0,stride,stride,1});
        PipeBarrier<PIPE_V>();
        Cast(halfOut,query,RoundMode::CAST_RINT,count);
        Sync<HardEvent::V_MTE3>();
        if(dim==t.dim) DataCopy(out[qOffset],halfOut,count);
        else DataCopyPad(out[qOffset],halfOut,{uint16_t(rows),uint32_t(t.dim*2),0,0,0});
        if(task+t.cores<tasks) {
            Sync<HardEvent::MTE3_MTE2>();
            Sync<HardEvent::V_MTE2>();
        }
    }
}


template <typename T>
class SmallAttention {
    TPipe pipe;
    TBuf<TPosition::VECCALC> kBuf, rawBuf;
    GlobalTensor<T> q, k, v, mask, out;

public:
    template <uint32_t S = 0, uint32_t D = 0, bool Causal = false, uint32_t Rows = 0>
    __aicore__ inline void RunTiny(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
        const FlashAttentionTilingData& t) {
        q.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qq));
        k.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kk));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vv));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oo));
        const bool hasMask = S == 0 && t.hasMask;
        if (hasMask) mask.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mm));
        const uint32_t liveSeq = S == 0 ? t.seq : S;
        const uint32_t liveDim = D == 0 ? t.dim : D;
        const uint32_t seq = S == 0 ? (liveSeq > 16 ? 32 : liveSeq > 8 || (hasMask && sizeof(T) == 2) ? 16 : 8) : S;
        const uint32_t dim = D == 0 ? t.dPad : D;
        const uint32_t count = seq * dim;
        const uint32_t qRows = Rows == 0 ? t.br : Rows;
        const uint32_t qCount = qRows * dim;
        const uint32_t inputCount = qCount + 2 * count;
        const uint32_t statPad = Align(qRows, 8);
        const bool causal = S == 0 ? t.causal : Causal;
        const uint32_t pairs = qRows * seq;
        const uint32_t probOffset = inputCount + pairs * dim;
        const uint32_t statOffset = probOffset + pairs;
        const uint32_t floatBytes = (statOffset + statPad + pairs * 8) * sizeof(float);
        pipe.InitBuffer(kBuf, floatBytes + (sizeof(T) == 2 ? inputCount * sizeof(T) : 0));
        if (hasMask) pipe.InitBuffer(rawBuf, pairs * sizeof(T));
        auto input = kBuf.Get<float>();
        auto keys = input[qCount];
        auto values = keys[count];
        auto work = input[inputCount];
        auto prob = input[probOffset];
        auto stat = input[statOffset];
        auto broadcast = stat[statPad];
        const uint8_t scoreStride = seq / 8, valueStride = dim / 8, queryStride = count / 8;
        const BinaryRepeatParams scaleRows{1, 1, 0, scoreStride, scoreStride, 1};
        const uint32_t blocks = Rows == 0 ? t.qBlocks : S / Rows;
        const uint32_t tasks = t.batches * t.heads * blocks;
        for (uint32_t task = GetBlockIdx(); task < tasks; task += t.cores) {
            const uint32_t bh = task / blocks, qFirst = (task % blocks) * qRows;
            const uint32_t liveRows = Rows == 0 ? Min(qRows, liveSeq - qFirst) : Rows;
            const int64_t offset = int64_t(bh) * liveSeq * liveDim;
            const int64_t qOffset = offset + qFirst * liveDim;
            LocalTensor<T> raw;
            if constexpr (sizeof(T) == 2) raw = kBuf.Get<T>()[floatBytes / sizeof(T)];
            else raw = input;
            if (liveSeq != seq || liveRows != qRows) {
                Duplicate(raw, T(0), inputCount);
                Sync<HardEvent::V_MTE2>();
            }
            if (liveDim == dim) {
                DataCopy(raw, q[qOffset], liveRows * dim);
                DataCopy(raw[qCount], k[offset], liveSeq * dim);
                DataCopy(raw[qCount + count], v[offset], liveSeq * dim);
            } else {
                DataCopyExtParams copy{uint16_t(liveRows), uint32_t(liveDim * sizeof(T)), 0, 0, 0};
                const DataCopyPadExtParams<T> pad{true, 0, uint8_t(dim - liveDim), T(0)};
                DataCopyPad(raw, q[qOffset], copy, pad);
                copy.blockCount = liveSeq;
                DataCopyPad(raw[qCount], k[offset], copy, pad);
                DataCopyPad(raw[qCount + count], v[offset], copy, pad);
            }
            if (hasMask) {
                constexpr uint32_t c0 = 32 / sizeof(T);
                const int64_t maskOffset = (int64_t(bh / t.heads) * liveSeq + qFirst) * liveSeq;
                DataCopyPad(rawBuf.Get<T>(), mask[maskOffset],
                    {uint16_t(liveRows), uint32_t(liveSeq * sizeof(T)), 0, (seq - Align(liveSeq, c0)) / c0, 0},
                    {true, 0, uint8_t(Align(liveSeq, c0) - liveSeq), T(0)});
            }
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                Cast(input, raw, RoundMode::CAST_NONE, inputCount);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t col = 0; col < dim; col += 64) {
                const uint32_t width = Min(64, dim - col);
                #pragma unroll
                for (uint32_t row = 0; row < qRows; ++row)
                    Mul(work[row * count], keys[col], input[row * dim + col], width, seq,
                        {1, 1, 1, valueStride, valueStride, 0});
                PipeBarrier<PIPE_V>();
                auto sums = col == 0 ? prob : broadcast;
                for (uint32_t i = 0; i < pairs; i += 128)
                    WholeReduceSum(sums[i], work[i * dim], width, Min(128, pairs - i), 1, 1, valueStride);
                if (col != 0) {
                    PipeBarrier<PIPE_V>();
                    Add(prob, prob, sums, pairs);
                }
                PipeBarrier<PIPE_V>();
            }
            Muls(prob, prob, t.scale, pairs);
            if constexpr (S == 8 && Causal) {
                PipeBarrier<PIPE_V>();
                uint64_t bits[2] = {0x0080c0e0f0f8fcfeULL >> (qFirst * 8), 0};
                if constexpr (Rows != 0) bits[0] &= (1ULL << (Rows * S)) - 1;
                Duplicate(prob, -1.0e30f, bits, 1, 1, 8);
            } else if (causal) {
                PipeBarrier<PIPE_V>();
                for (uint32_t row = 0; row < qRows; ++row) {
                    const uint32_t firstMasked = qFirst + row + 1;
                    if (firstMasked < liveSeq) {
                        uint64_t bits[2] = {((1ULL << liveSeq) - 1) & (~0ULL << firstMasked), 0};
                        auto scores = prob[row * seq];
                        if (hasMask) Adds(scores, scores, -10000.0f, bits, 1, {1, 1, 8, 8});
                        else Duplicate(scores, -1.0e30f, bits, 1, 1, 8);
                    }
                }
            }
            if (hasMask) {
                auto rawMask = rawBuf.Get<T>();
                auto maskValues = work;
                if constexpr (sizeof(T) == 2) Cast(maskValues, rawMask, RoundMode::CAST_NONE, liveRows * seq);
                else maskValues = rawMask;
                PipeBarrier<PIPE_V>();
                Add(prob, prob, maskValues, liveRows * seq);
            }
            if (liveSeq != seq) {
                PipeBarrier<PIPE_V>();
                uint64_t bits[2] = {((1ULL << seq) - 1) & (~0ULL << liveSeq), 0};
                Duplicate(prob, -1.0e30f, bits, qRows, 1, scoreStride);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceMax(stat, prob, seq, qRows, 1, 1, scoreStride, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Brcb(broadcast, stat, statPad / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            Sub(prob, prob, broadcast, seq, qRows, scaleRows);
            PipeBarrier<PIPE_V>();
            Exp(prob, prob, pairs);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(stat, prob, seq, qRows, 1, 1, scoreStride);
            if constexpr (S == 0) {
                PipeBarrier<PIPE_V>();
                if constexpr (sizeof(T) == 4) {
                    RefinedReciprocal(work, stat, work[statPad], statPad);
                    PipeBarrier<PIPE_V>();
                    Brcb(broadcast, work, statPad / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    Mul(prob, prob, broadcast, seq, qRows, scaleRows);
                } else {
                    Brcb(broadcast, stat, statPad / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    Div(prob, prob, broadcast, seq, qRows, scaleRows);
                }
                PipeBarrier<PIPE_V>();
            }
            Brcb(broadcast, prob, pairs / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0; col < dim; col += 64) {
                #pragma unroll
                for (uint32_t row = 0; row < qRows; ++row)
                    Mul(work[row * count + col], values[col], broadcast[row * seq * 8], Min(64, dim - col), seq,
                        {1, 1, 0, valueStride, valueStride, 1});
            }
            PipeBarrier<PIPE_V>();
            if ((S != 0 && D != 0) || count / 8 <= 255) {
                for (uint32_t span = count / 2; span > dim; span /= 2) {
                    for (uint32_t col = 0; col < span; col += 64)
                        Add(work[col], work[col], work[span + col], Min(64, span - col), qRows,
                            {1, 1, 1, queryStride, queryStride, queryStride});
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t col = 0; col < dim; col += 64)
                    Add(input[col], work[col], work[dim + col], Min(64, dim - col), qRows,
                        {1, 1, 1, valueStride, queryStride, queryStride});
            } else {
                for (uint32_t span = count / 2; span > dim; span /= 2) {
                    for (uint32_t row = 0; row < qRows; ++row) {
                        auto sum = work[row * count];
                        Add(sum, sum, sum[span], span);
                    }
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t row = 0; row < qRows; ++row) {
                    auto sum = work[row * count];
                    Add(input[row * dim], sum, sum[dim], dim);
                }
            }
            if constexpr (S != 0) {
                Brcb(broadcast, stat, statPad / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Div(input, input, broadcast, dim, qRows, {1, 1, 0, valueStride, valueStride, 1});
            }
            if constexpr (sizeof(T) == 2) {
                PipeBarrier<PIPE_V>();
                Cast(raw, input, RoundMode::CAST_RINT, qCount);
            } else {
                raw = input;
            }
            Sync<HardEvent::V_MTE3>();
            if (liveDim == dim) DataCopy(out[qOffset], raw, liveRows * dim);
            else DataCopyPad(out[qOffset], raw,
                {uint16_t(liveRows), uint32_t(liveDim * sizeof(T)), 0, 0, 0});
            if (task + t.cores < tasks) {
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_MTE2>();
            }
        }
    }

    __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
        const FlashAttentionTilingData& t) {
        const bool denseTiny = !t.hasMask && t.causal && t.seq <= 8 && t.seq % 8 == 0
            && t.dPad <= 32 && t.dim == t.dPad && t.dPad % 16 == 0;
        if (denseTiny && t.br >= 2 && t.br <= 4) {
            if (t.dPad <= 16) {
                if (t.br == 2) RunTiny<8, 16, true, 2>(qq, kk, vv, mm, oo, t);
                else RunTiny<8, 16, true, 4>(qq, kk, vv, mm, oo, t);
            } else {
                if (t.br == 2) RunTiny<8, 32, true, 2>(qq, kk, vv, mm, oo, t);
                else RunTiny<8, 32, true, 4>(qq, kk, vv, mm, oo, t);
            }
        } else {
            RunTiny(qq, kk, vv, mm, oo, t);
        }
    }
};

template <typename T, bool Causal, bool HasMask, bool DirectOnly, bool Wide = false, bool ScaledWide = false, bool DeepHalf = false>
class AttentionVector : private TileWorkspace<T, Causal, HasMask, DirectOnly, ScaledWide, ScaledWide, DeepHalf> {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scoresBuf, probBuf, maskBuf, deltaBuf, accumBuf, stateBuf, causalBuf, foldBuf, outputBuf;
    GlobalTensor<T> mask, out;
    FlashAttentionTilingData t;
    uint32_t subRows;
    using TileWorkspace<T, Causal, HasMask, DirectOnly, ScaledWide, ScaledWide, DeepHalf>::outStride;

    template <bool Subtract>
    __aicore__ inline void RowOp(const LocalTensor<float>& dst, const LocalTensor<float>& src,
        const LocalTensor<float>& broadcast, uint32_t width, uint32_t liveWidth) {
        const BinaryRepeatParams params{1, 1, 0, uint8_t(width / 8), uint8_t(width / 8), 1};
        for (uint32_t col = 0; col < liveWidth; col += 64) {
            if constexpr (Subtract) Sub(dst[col], src[col], broadcast, Min(liveWidth - col, 64), subRows, params);
            else Mul(dst[col], src[col], broadcast, Min(liveWidth - col, 64), subRows, params);
        }
    }

    __aicore__ inline void InitCausalMask(uint32_t sub) {
        pipe.InitBuffer(causalBuf, subRows * 64 * sizeof(float));
        auto tile = causalBuf.Get<float>();
        auto state = stateBuf.Get<float>();
        auto columns = state[2 * subRows];
        auto rows = state[8 * subRows];
        constexpr float fill = HasMask ? -3.402823466e38f : -1.0e30f;
        const uint32_t shift = (sub * subRows) % 64;
        CreateVecIndex(state, static_cast<float>(static_cast<int32_t>(shift)), subRows);
        CreateVecIndex(columns, 0.0f, 64);
        PipeBarrier<PIPE_V>();
        Brcb(rows, state, subRows / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(tile, columns, rows, 64, subRows, {1, 1, 0, 8, 0, 1});
        PipeBarrier<PIPE_V>();
        Maxs(tile, tile, 0.0f, subRows * 64);
        PipeBarrier<PIPE_V>();
        Mins(tile, tile, 1.0f, subRows * 64);
        PipeBarrier<PIPE_V>();
        Muls(tile, tile, fill, subRows * 64);
        PipeBarrier<PIPE_V>();
        if constexpr (HasMask) {
            // Double the finite negative sentinel to get -inf without forming 0 * -inf.
            Add(tile, tile, tile, subRows * 64);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CausalMask(const LocalTensor<float>& scores, uint32_t first,
        uint32_t ks, uint32_t width, uint32_t subWidth, uint32_t rowOffset = 0) {
        const uint32_t diagonal = first / 64 * 64;
        const uint8_t stride = width / 8;
        if (ks <= diagonal && diagonal < ks + subWidth) {
            Add(scores[diagonal - ks], scores[diagonal - ks], causalBuf.Get<float>()[rowOffset * 64], 64, subRows,
                {1, 1, 1, stride, stride, 8});
        }
    }

    template <bool maximum>
    __aicore__ inline void ReduceRows(const LocalTensor<float>& result, const LocalTensor<float>& scores,
        const LocalTensor<float>& fold, uint32_t width, uint32_t subWidth) {
        uint8_t stride = width / 8;
        auto src = scores;
        if (subWidth > 64) {
            const uint8_t foldedStride = subWidth == 256 ? 16 : 8;
            const BinaryRepeatParams first{1, 1, 1, foldedStride, stride, stride};
            if constexpr (maximum) Max(fold, scores, scores[subWidth == 256 ? 128 : 64], 64, subRows, first);
            else Add(fold, scores, scores[subWidth == 256 ? 128 : 64], 64, subRows, first);
            if (subWidth == 256) {
                if constexpr (maximum) Max(fold[64], scores[64], scores[192], 64, subRows, first);
                else Add(fold[64], scores[64], scores[192], 64, subRows, first);
                PipeBarrier<PIPE_V>();
                const BinaryRepeatParams second{1, 1, 1, 16, 16, 16};
                if constexpr (maximum) Max(fold, fold, fold[64], 64, subRows, second);
                else Add(fold, fold, fold[64], 64, subRows, second);
            } else if (subWidth == 192) {
                PipeBarrier<PIPE_V>();
                const BinaryRepeatParams second{1, 1, 1, 8, 8, stride};
                if constexpr (maximum) Max(fold, fold, scores[128], 64, subRows, second);
                else Add(fold, fold, scores[128], 64, subRows, second);
            }
            PipeBarrier<PIPE_V>();
            src = fold;
            stride = foldedStride;
        }
        if constexpr (maximum) {
            WholeReduceMax(result, src, 64, subRows, 1, 1, stride, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            WholeReduceSum(result, src, 64, subRows, 1, 1, stride);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ConsumeOutput(uint32_t slot, bool active, bool first,
        uint32_t sub, const LocalTensor<float>& accum, const LocalTensor<float>& delta) {
        CrossCoreWaitFlag<2>(4 + slot);
        const uint32_t size = subRows * outStride;
        LocalTensor<T> output;
        if (active) {
            Sync<HardEvent::V_MTE2>();
            if constexpr (sizeof(T) == 2)
                output = ScaledWide ? probBuf.Get<T>() : outStride <= 2 * t.bc ? scoresBuf.Get<T>() : outputBuf.Get<T>();
            else output = first ? accum : delta;
            DataCopy(output, this->outputGm[(2 * slot + sub) * size], size);
        }
        CrossCoreSetFlag<2, PIPE_MTE2>(8 + slot);
        if (active) {
            Sync<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                Cast(first ? accum : delta, output, RoundMode::CAST_NONE, size);
                if (!first) PipeBarrier<PIPE_V>();
            }
            if (!first) Add(accum, accum, delta, size);
        }
    }

    __aicore__ inline void Finalize(const LocalTensor<float>& accum, const LocalTensor<float>& rowSum,
        const LocalTensor<float>& next, const LocalTensor<float>& broadcast, const LocalTensor<float>& ones,
        uint32_t bh, uint32_t first, uint32_t live) {
        constexpr uint32_t c0 = 32 / sizeof(T);
        PipeBarrier<PIPE_V>();
        if constexpr (HasMask) {
            Maxs(next, rowSum, 1.0e-30f, subRows);
            PipeBarrier<PIPE_V>();
            Div(next, ones, next, subRows);
        } else {
            Div(next, ones, rowSum, subRows);
        }
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, next, subRows / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        RowOp<false>(accum, accum, broadcast, outStride, outStride);
        LocalTensor<T> result;
        if constexpr (sizeof(T) == 2) {
            if constexpr (!DeepHalf) Sync<HardEvent::MTE3_V>();
            PipeBarrier<PIPE_V>();
            result = DeepHalf ? foldBuf.Get<T>() : probBuf.Get<T>();
            Cast(result, accum, RoundMode::CAST_RINT, subRows * outStride);
        } else {
            result = accum;
        }
        Sync<HardEvent::V_MTE3>();
        const auto target = out[(int64_t(bh) * t.seq + first) * t.dim];
        if (outStride == t.dim) DataCopy(target, result, live * outStride);
        else DataCopyPad(target, result,
            {uint16_t(live), uint32_t(t.dim * sizeof(T)), (outStride - Align(t.dim, c0)) / c0, 0, 0});
        Sync<HardEvent::MTE3_V>();
    }

public:


    __aicore__ inline void RunFusedHeadVector64(uint32_t core, uint32_t sub) {
        subRows = 64;
        const uint32_t smallSize = subRows * 128, largeSize = subRows * t.bc;
        const uint32_t headSize = t.br * t.bc;
        pipe.InitBuffer(scoresBuf, (smallSize + largeSize) * sizeof(float));
        pipe.InitBuffer(probBuf, largeSize * sizeof(T));
        pipe.InitBuffer(foldBuf, subRows * 128 * sizeof(float));
        pipe.InitBuffer(stateBuf, 18 * subRows * sizeof(float));
        InitCausalMask(sub);
        const auto scores = scoresBuf.Get<float>();
        const auto p = probBuf.Get<T>();
        const auto fold = foldBuf.Get<float>();
        const auto state = stateBuf.Get<float>();
        const auto rowMax = state, rowSum = state[16 * subRows];
        const auto next = state[2 * subRows], scratch = state[5 * subRows], broadcast = state[8 * subRows];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        const uint32_t steps = FusedHeadCount(core, t);
        for (uint32_t step = 0; step < steps; ++step) {
            const auto group = FusedHeadAt(core, step, t);
            const uint32_t slot = step & 1;
            CrossCoreWaitFlag<2>(slot);
            // Submit the two independent DMA loads before the first strip's math.
            for (uint32_t qs = group.begin; qs < group.end; qs += 128) {
                const uint32_t width = qs + 128, first = qs + (sub ^ (qs != 0)) * subRows;
                const auto event = qs ? EVENT_ID1 : EVENT_ID0;
                const uint32_t offset = slot * headSize + qs * t.bc + (first - qs) * width;
                WaitFlag<HardEvent::V_MTE2>(event);
                DataCopy(scores[qs ? smallSize : 0], this->scoreGm[offset], subRows * width);
                SetFlag<HardEvent::MTE2_V>(event);
            }
            for (uint32_t qs = group.begin; qs < group.end; qs += 128) {
                const uint32_t width = qs + 128, first = qs + (sub ^ (qs != 0)) * subRows;
                const auto event = qs ? EVENT_ID1 : EVENT_ID0;
                const uint32_t subWidth = first + subRows, count = subRows * width;
                const uint32_t offset = slot * headSize + qs * t.bc + (first - qs) * width;
                const auto tile = scores[qs ? smallSize : 0];
                const uint8_t stride = width / 8;
                WaitFlag<HardEvent::MTE2_V>(event);
                if (subWidth == width) Muls(tile, tile, t.scale, count);
                else for (uint32_t col = 0; col < subWidth; col += 64)
                    Muls(tile[col], tile[col], t.scale, 64, subRows, {1, 1, stride, stride});
                PipeBarrier<PIPE_V>();
                CausalMask(tile, first, 0, width, subWidth);
                PipeBarrier<PIPE_V>();
                ReduceRows<true>(rowMax, tile, fold, width, subWidth);
                Brcb(broadcast, rowMax, subRows / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                RowOp<true>(tile, tile, broadcast, width, subWidth);
                PipeBarrier<PIPE_V>();
                if (subWidth == width) Exp(tile, tile, count);
                else for (uint32_t col = 0; col < subWidth; col += 64)
                    Exp(tile[col], tile[col], 64, subRows, {1, 1, stride, stride});
                PipeBarrier<PIPE_V>();
                ReduceRows<false>(rowSum, tile, fold, width, subWidth);
                RefinedReciprocal(next, rowSum, scratch, subRows);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast, next, subRows / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                RowOp<false>(tile, tile, broadcast, width, subWidth);
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                if (subWidth == width) Cast(p, tile, RoundMode::CAST_RINT, count);
                else for (uint32_t col = 0; col < subWidth; col += 64)
                    Cast(p[col], tile[col], RoundMode::CAST_RINT, 64, subRows,
                        {1, 1, uint8_t(width / 16), stride});
                SetFlag<HardEvent::V_MTE2>(event);
                for (uint32_t col = subWidth; col < width; col += 64)
                    Duplicate(p[col], T(0), 64, subRows, 1, width / 16);
                SetFlag<HardEvent::V_MTE3>(event);
                WaitFlag<HardEvent::V_MTE3>(event);
                DataCopy(this->probGm[offset], p, count);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void RunFusedHeadVector(GM_ADDR oo, GM_ADDR ws, const FlashAttentionTilingData& td) {
        t = td;
        const uint32_t core = GetBlockIdx() / 2, sub = GetBlockIdx() & 1;
        this->BindWorkspace(ws, core, t);
        if (t.seq % 128 == 0) { RunFusedHeadVector64(core, sub); return; }
        subRows = 32;
        const uint32_t stripSize = subRows * t.bc, headSize = t.br * t.bc;
        pipe.InitBuffer(scoresBuf, 2 * stripSize * sizeof(float));
        pipe.InitBuffer(probBuf, 2 * stripSize * sizeof(T));
        pipe.InitBuffer(foldBuf, subRows * 128 * sizeof(float));
        pipe.InitBuffer(stateBuf, 18 * subRows * sizeof(float));
        InitCausalMask(sub);
        const auto scores = scoresBuf.Get<float>();
        const auto probs = probBuf.Get<T>();
        const auto fold = foldBuf.Get<float>();
        const auto state = stateBuf.Get<float>();
        const auto rowMax = state, rowSum = state[16 * subRows];
        const auto next = state[2 * subRows], scratch = state[5 * subRows], broadcast = state[8 * subRows];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        const uint32_t steps = FusedHeadCount(core, t);
        for (uint32_t step = 0; step < steps; ++step) {
            const auto group = FusedHeadAt(core, step, t);
            const uint32_t slot = step & 1, strips = (group.end - group.begin) / 64;
            CrossCoreWaitFlag<2>(slot);
            for (uint32_t strip = 0; strip <= strips; ++strip) {
                const auto bank = strip & 1;
                const auto event = bank ? EVENT_ID1 : EVENT_ID0;
                if (strip < strips) {
                    const uint32_t first = group.begin + strip * 64 + sub * 32;
                    const uint32_t qs = first / 128 * 128, width = Min(qs + 128, t.seq);
                    const uint32_t offset = slot * headSize + qs * t.bc + (first - qs) * width;
                    WaitFlag<HardEvent::V_MTE2>(event);
                    DataCopy(scores[bank * stripSize], this->scoreGm[offset], subRows * width);
                    SetFlag<HardEvent::MTE2_V>(event);
                }
                if (strip == 0) continue;
                const uint32_t prev = bank ^ 1;
                const auto prevEvent = prev ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE2_V>(prevEvent);
                const uint32_t first = group.begin + (strip - 1) * 64 + sub * 32;
                const uint32_t qs = first / 128 * 128, width = Min(qs + 128, t.seq);
                const uint32_t subWidth = Align(first + subRows, 64);
                const uint32_t count = subRows * width;
                const uint32_t offset = slot * headSize + qs * t.bc + (first - qs) * width;
                const auto tile = scores[prev * stripSize];
                const auto p = probs[prev * stripSize];
                const uint8_t stride = width / 8;
                if (subWidth == width) Muls(tile, tile, t.scale, count);
                else for (uint32_t col = 0; col < subWidth; col += 64)
                    Muls(tile[col], tile[col], t.scale, 64, subRows, {1, 1, stride, stride});
                PipeBarrier<PIPE_V>();
                CausalMask(tile, first, 0, width, subWidth);
                PipeBarrier<PIPE_V>();
                ReduceRows<true>(rowMax, tile, fold, width, subWidth);
                Brcb(broadcast, rowMax, subRows / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                RowOp<true>(tile, tile, broadcast, width, subWidth);
                PipeBarrier<PIPE_V>();
                if (subWidth == width) Exp(tile, tile, count);
                else for (uint32_t col = 0; col < subWidth; col += 64)
                    Exp(tile[col], tile[col], 64, subRows, {1, 1, stride, stride});
                PipeBarrier<PIPE_V>();
                ReduceRows<false>(rowSum, tile, fold, width, subWidth);
                RefinedReciprocal(next, rowSum, scratch, subRows);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast, next, subRows / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                RowOp<false>(tile, tile, broadcast, width, subWidth);
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(prevEvent);
                if (subWidth == width) Cast(p, tile, RoundMode::CAST_RINT, count);
                else for (uint32_t col = 0; col < subWidth; col += 64)
                    Cast(p[col], tile[col], RoundMode::CAST_RINT, 64, subRows,
                        {1, 1, uint8_t(width / 16), stride});
                SetFlag<HardEvent::V_MTE2>(prevEvent);
                for (uint32_t col = subWidth; col < width; col += 64)
                    Duplicate(p[col], T(0), 64, subRows, 1, width / 16);
                SetFlag<HardEvent::V_MTE3>(prevEvent);
                WaitFlag<HardEvent::V_MTE3>(prevEvent);
                DataCopy(this->probGm[offset], p, count);
                SetFlag<HardEvent::MTE3_V>(prevEvent);
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    __aicore__ inline void Run(GM_ADDR mm, GM_ADDR oo, GM_ADDR ws, const FlashAttentionTilingData& td, GM_ADDR qq) {
        t = td;
        const uint32_t core = GetBlockIdx() / 2;
        const uint32_t sub = GetBlockIdx() & 1;
        this->BindWorkspace(ws, core, t);
        if constexpr (HasMask) mask.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mm));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oo));
        if constexpr (ScaledWide) {
            if constexpr (DeepHalf) RunDeepHalfVec(core, sub);
            else RunWideFP16(core, sub);
        } else if constexpr (Wide) {
            RunWide(core, sub);
        } else {
            RunNarrow(core, sub);
        }
    }

private:
    __aicore__ inline void RunNarrow(uint32_t core, uint32_t sub) {
        subRows = t.br / 2;
        const uint32_t scoreSize = subRows * t.bc, outSize = subRows * outStride;
        pipe.InitBuffer(scoresBuf, scoreSize * 4);
        const uint32_t deltaSize = scoreSize > outSize ? scoreSize : outSize;
        const uint32_t foldSize = t.bc > 128 ? subRows * 128 : t.bc > 64 ? subRows * 64 : 0;
        const bool stripMask = sizeof(T) == 2 && HasMask && !DirectOnly && t.br == 128 && t.bc == 256;
        const bool aliasDelta = sizeof(T) == 4 && !HasMask && !DirectOnly
            && t.seq > 256 && t.br == 128 && t.bc == 256 && t.dim == t.dPad
            && t.dPad > 128 && t.dPad <= 256 && t.dPad % 32 == 0;
        if constexpr (HasMask) {
            if (!stripMask)
                pipe.InitBuffer(maskBuf, sizeof(T) == 4 ? (DirectOnly ? scoreSize : deltaSize) * 4 : scoreSize * 2);
        }
        if constexpr ((!DirectOnly && (sizeof(T) == 2 || !HasMask)) || (HasMask && sizeof(T) == 2)) {
            const uint32_t size = HasMask && !stripMask ? deltaSize : outSize;
            if (aliasDelta) pipe.InitBuffer(foldBuf, foldSize * 4);
            else pipe.InitBuffer(deltaBuf, (size > foldSize ? size : foldSize) * 4);
        }
        if constexpr (DirectOnly && !HasMask) {
            if (foldSize) pipe.InitBuffer(foldBuf, foldSize * 4);
        }
        if constexpr (!DirectOnly) pipe.InitBuffer(accumBuf, outSize * 4);
        pipe.InitBuffer(stateBuf, 18 * subRows * 4);
        if constexpr (sizeof(T) == 2) {
            const uint32_t elements = !DirectOnly && outSize > scoreSize ? outSize : scoreSize;
            pipe.InitBuffer(probBuf, elements * sizeof(T));
            if constexpr (!DirectOnly) {
                if (outStride > 2 * t.bc) pipe.InitBuffer(outputBuf, outSize * sizeof(T));
            }
        }
        if constexpr (Causal) InitCausalMask(sub);
        auto scores = scoresBuf.Get<float>();
        LocalTensor<T> probs;
        if constexpr (sizeof(T) == 2) {
            probs = probBuf.Get<T>();
        }
        LocalTensor<float> delta;
        if constexpr (sizeof(T) == 4 && HasMask) {
            if constexpr (!DirectOnly) delta = maskBuf.Get<float>();
        } else if constexpr (!DirectOnly || HasMask) {
            if (aliasDelta) delta = scores;
            else delta = deltaBuf.Get<float>();
        }
        auto fold = delta;
        if (aliasDelta) fold = foldBuf.Get<float>();
        if constexpr (DirectOnly && !HasMask) {
            if (foldSize) fold = foldBuf.Get<float>();
        } else if constexpr (sizeof(T) == 4 && HasMask) {
            fold = maskBuf.Get<float>();
        }
        LocalTensor<float> accum;
        if constexpr (!DirectOnly) accum = accumBuf.Get<float>();
        auto state = stateBuf.Get<float>();
        auto rowMax = state[0];
        auto next = state[2 * subRows];
        auto alpha = state[3 * subRows];
        auto sum = state[4 * subRows];
        auto scratch = state[5 * subRows];
        auto broadcast = state[8 * subRows];
        const uint32_t heads = t.batches * t.heads;
        const uint32_t tasks = heads * t.qBlocks;
        constexpr uint32_t c0 = 32 / sizeof(T);
        auto rowSum = state[16 * subRows];
        auto prevRowSum = state[subRows];
        const auto ones = state[17 * subRows];
        if constexpr (!DirectOnly) Duplicate(ones, 1.0f, subRows);
        uint32_t slot = 0;
        uint32_t prevBh = 0, prevFirstRow = 0, prevLive = 0;
        bool pending = false, prevActive = false, prevIsFirst = false;
        const bool alternateKv = sizeof(T) == 4 && !DirectOnly
            && (HasMask ? UseAlternatingFloatKv<Causal>(t) : (Causal && UseStreamFloatKvReuse(t)));
        const bool pair = sizeof(T) == 2 && Causal && DirectOnly && !HasMask && UseHalfPair(t) && (heads * (t.qBlocks / 2)) % t.cores == 0;
        const uint32_t firstTask = pair ? HalfPairBoundary(core, heads, t) : alternateKv ? FloatKvTaskBoundary<Causal>(core, heads, t) : 0;
        const uint32_t endTask = pair ? HalfPairBoundary(core + 1, heads, t) : alternateKv ? FloatKvTaskBoundary<Causal>(core + 1, heads, t) : tasks - core;
        const uint32_t stride = pair || alternateKv ? 1 : t.cores;
        bool reverse = false;
        for (uint32_t wave = firstTask; wave < endTask; wave += stride, reverse = !reverse) {
            const uint32_t task = pair ? HalfPairTask(wave, heads, t) : alternateKv ? FloatKvTask(wave, heads, t)
                : this->TaskIndex(wave, core, reverse, tasks, t.cores);
            if constexpr (!DirectOnly) {
                const auto oldSum = rowSum;
                rowSum = prevRowSum;
                prevRowSum = oldSum;
            }
            const uint32_t bh = task % heads;
            const uint32_t qStart = this->QStart(task, heads, t);
            if constexpr (sizeof(T)==2 && DirectOnly && Causal && !HasMask)
                subRows = HalfDirectRows(qStart, t) / 2;
            const uint32_t first = qStart + sub * subRows;
            const uint32_t live = first < t.seq ? Min(subRows, t.seq - first) : 0;
            const uint32_t kvEnd = this->KvEnd(qStart, t);
            const uint32_t blocks = DirectOnly ? 1 : (kvEnd + t.bc - 1) / t.bc;
            const bool taskDirect = this->DirectTaskOutput(kvEnd, t);
            const bool reverseKv = alternateKv && ReverseFloatKv<Causal>(qStart, kvEnd, t);
            for (uint32_t j = 0; j < blocks; ++j, slot ^= 1) {
                const uint32_t ks = (reverseKv ? blocks - 1 - j : j) * t.bc;
                const uint32_t fullWidth = this->KvWidth(ks, kvEnd, t.bc);
                uint32_t width = fullWidth, valid = Min(t.bc, kvEnd - ks);
                if constexpr (sizeof(T) == 4 && HasMask && Causal && !DirectOnly) {
                    if (alternateKv && sub == 0) {
                        width = FloatCausalSubWidth(t, qStart, ks, fullWidth);
                        valid = Min(valid, width);
                    }
                }
                const uint32_t scoreCount = subRows * width;
                const uint32_t sOff = slot * 2 * scoreSize + sub * subRows * fullWidth;
                const bool active = live && (!Causal || ks < first + live);
                const uint32_t subWidth = active && Causal
                    ? Min(width, Align(first + live - ks, 64)) : width;
                // The mask depends only on the tile coordinates, not on QK completion.
                // Queue the GM->UB transfer before the score handshake; the old mask
                // / delta buffer is released by the previous vector operations.
                const bool directFullMask = sizeof(T)==4 && DirectOnly && HasMask && !Causal
                    && tasks==t.cores && width==64 && t.seq==width && live==subRows && valid==width;
                const bool preMask = directFullMask || (sizeof(T) == 4 && HasMask && !DirectOnly && alternateKv && active);
                if (preMask) {
                    Sync<HardEvent::V_MTE2>();
                    const int64_t offset = (int64_t(bh / t.heads) * t.seq + first) * t.seq + ks;
                    if (directFullMask) {
                        DataCopy(maskBuf.Get<T>(),mask[offset],scoreCount);
                        Duplicate(ones,1.0f,subRows);
                    }
                    else DataCopyPad(maskBuf.Get<T>(), mask[offset],
                        {uint16_t(live), uint32_t(valid * sizeof(T)), uint32_t((t.seq - valid) * sizeof(T)),
                            (width - Align(valid, c0)) / c0, 0},
                        {true, 0, static_cast<uint8_t>(Align(valid, c0) - valid), T(0)});
                }
                CrossCoreWaitFlag<2>(slot);
                const bool splitFloatMask = sizeof(T) == 4 && HasMask && t.br == 128
                    && t.dPad <= 128 && (width == 128 || width == 256);
                const bool directFloatStrip = sizeof(T) == 4 && DirectOnly && HasMask && !Causal
                    && t.br == 128 && t.dPad <= 64 && width == 128;
                const bool directHalfStrip = sizeof(T) == 2 && DirectOnly && Causal && !HasMask;
                const bool pingPong = (((sizeof(T) == 2 && (!HasMask || (stripMask && width == 256))) || splitFloatMask) && !DirectOnly || directFloatStrip || directHalfStrip)
                    && active && subRows == 64 && live == subRows && valid == width;
                if (pingPong) {
                    const uint32_t halfRows = subRows / 2, halfCount = scoreCount / 2;
                    int64_t maskOffset = 0;
                    if constexpr (HasMask) {
                        if (pending) Sync<HardEvent::MTE3_MTE2>();
                        maskOffset = (int64_t(bh / t.heads) * t.seq + first) * t.seq + ks;
                    }
                    if (!preMask) Sync<HardEvent::V_MTE2>();
                    DataCopy(scores, this->scoreGm[sOff], halfCount);
                    if constexpr (HasMask) if (!preMask) {
                        const auto rawMask = sizeof(T) == 2 ? probs : maskBuf.Get<T>();
                        if (directFloatStrip && t.seq == width) DataCopy(rawMask, mask[maskOffset], halfCount);
                        else DataCopyPad(rawMask, mask[maskOffset],
                            {uint16_t(halfRows), uint32_t(width * sizeof(T)), uint32_t((t.seq - width) * sizeof(T)), 0, 0}, {});
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    DataCopy(scores[halfCount], this->scoreGm[sOff + halfCount], halfCount);
                    if constexpr (HasMask) if (!preMask) {
                        const auto rawMask = sizeof(T) == 2 ? probs : maskBuf.Get<T>();
                        if (directFloatStrip && t.seq == width) DataCopy(rawMask[halfCount], mask[maskOffset + halfRows * t.seq], halfCount);
                        else DataCopyPad(rawMask[halfCount], mask[maskOffset + halfRows * t.seq],
                            {uint16_t(halfRows), uint32_t(width * sizeof(T)), uint32_t((t.seq - width) * sizeof(T)), 0, 0}, {});
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    CrossCoreSetFlag<2, PIPE_MTE2>(6 + slot);
                    subRows = halfRows;
                    for (uint32_t h = 0; h < 2; ++h) {
                        if (h == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        else WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        const uint32_t row = h * halfRows, offset = h * halfCount;
                        const uint32_t subWidth = Causal ? Min(width, Align(first + row + halfRows - ks, 64)) : width;
                        const uint8_t stride = width / 8;
                        auto tile = scores[offset];
                        LocalTensor<T> p;
                        if constexpr (sizeof(T) == 4) p = scores[offset];
                        else p = probs[offset];
                        auto tileFold = fold;
                        if constexpr (sizeof(T) == 4 && HasMask) tileFold = maskBuf.Get<float>()[offset];
                        auto max = j == 0 ? rowMax[row] : next[row];
                        auto denom = j == 0 ? rowSum[row] : sum[row];
                        if constexpr (HasMask && (sizeof(T) == 2 || (!Causal && DirectOnly))) {
                            if constexpr (sizeof(T) == 2) {
                                Cast(tileFold, p, RoundMode::CAST_NONE, halfCount);
                                PipeBarrier<PIPE_V>();
                            } else {
                                p = tileFold;
                            }
                            Axpy(tileFold, tile, t.scale, halfCount);
                            const auto rawScores = tile;
                            tile = tileFold;
                            tileFold = rawScores;
                        } else {
                            if (subWidth == width) Muls(tile, tile, t.scale, halfCount);
                            else for (uint32_t col = 0; col < subWidth; col += 64)
                                Muls(tile[col], tile[col], t.scale, 64, halfRows, {1, 1, stride, stride});
                        }
                        if constexpr (Causal) {
                            if (ks + subWidth > first + row + 1) {
                                PipeBarrier<PIPE_V>();
                                CausalMask(tile, first + row, ks, width, subWidth, row);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        if constexpr (sizeof(T) == 4 && HasMask && (Causal || !DirectOnly)) {
                            Add(tile, tile, tileFold, halfCount);
                            PipeBarrier<PIPE_V>();
                        }
                        ReduceRows<true>(max, tile, tileFold, width, subWidth);
                        if constexpr (HasMask) {
                            Maxs(max, max, -1.0e30f, halfRows);
                            PipeBarrier<PIPE_V>();
                        }
                        if (j != 0) {
                            Max(max, rowMax[row], max, halfRows);
                            PipeBarrier<PIPE_V>();
                            Sub(alpha[row], rowMax[row], max, halfRows);
                        }
                        Brcb(broadcast, max, halfRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        if (j != 0) Exp(alpha[row], alpha[row], halfRows);
                        RowOp<true>(tile, tile, broadcast, width, subWidth);
                        PipeBarrier<PIPE_V>();
                        if (subWidth == width) Exp(tile, tile, halfCount);
                        else for (uint32_t col = 0; col < subWidth; col += 64)
                            Exp(tile[col], tile[col], 64, halfRows, {1, 1, stride, stride});
                        PipeBarrier<PIPE_V>();
                        ReduceRows<false>(denom, tile, tileFold, width, subWidth);
                        if (taskDirect) {
                            if constexpr (HasMask) {
                                Maxs(denom, denom, 1.0e-30f, halfRows);
                                PipeBarrier<PIPE_V>();
                            }
                            if constexpr (DirectOnly) RefinedReciprocal(next[row], denom, scratch[row], halfRows);
                            else Div(next[row], ones[row], denom, halfRows);
                            PipeBarrier<PIPE_V>();
                            Brcb(broadcast, next[row], halfRows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            RowOp<false>(tile, tile, broadcast, width, subWidth);
                            PipeBarrier<PIPE_V>();
                        }
                        if constexpr (sizeof(T) == 2) {
                            if (h == 0 && pending) Sync<HardEvent::MTE3_V>();
                            if (subWidth == width) Cast(p, tile, RoundMode::CAST_RINT, halfCount);
                            else {
                                for (uint32_t col = 0; col < subWidth; col += 64)
                                    Cast(p[col], tile[col], RoundMode::CAST_RINT, 64, halfRows,
                                        {1, 1, uint8_t(width / c0), stride});
                            }
                        }
                        for (uint32_t col = subWidth; col < width; col += 64)
                            Duplicate(p[col], T(0), 64, halfRows, 1, width / c0);
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(this->probGm[sOff + offset], p, halfCount);
                    }
                    subRows = 2 * halfRows;
                    if (j != 0) {
                        const auto oldMax = rowMax;
                        rowMax = next;
                        next = oldMax;
                    }
                } else {
                    if constexpr (sizeof(T) == 4) {
                        if (pending) Sync<HardEvent::MTE3_MTE2>();
                    }
                    if (active) {
                        if (!preMask) Sync<HardEvent::V_MTE2>();
                        DataCopy(scores, this->scoreGm[sOff], scoreCount);
                    }
                    CrossCoreSetFlag<2, PIPE_MTE2>(6 + slot);
                    auto scoreTile = scores;
                    if (active) {
                        if constexpr (HasMask) if (!preMask) {
                            if (stripMask && pending) Sync<HardEvent::MTE3_MTE2>();
                            const auto rawMask = stripMask ? probs : maskBuf.Get<T>();
                            const int64_t offset = (int64_t(bh / t.heads) * t.seq + first) * t.seq + ks;
                            DataCopyPad(rawMask, mask[offset],
                                {uint16_t(live), uint32_t(valid * sizeof(T)), uint32_t((t.seq - valid) * sizeof(T)),
                                    (width - Align(valid, c0)) / c0, 0},
                                {true, 0, static_cast<uint8_t>(Align(valid, c0) - valid), T(0)});
                        }
                        Sync<HardEvent::MTE2_V>();
                        const uint8_t stride = width / 8;
                        if (directFullMask) {
                            scoreTile = maskBuf.Get<float>();
                            Axpy(scoreTile,scores,t.scale,scoreCount);
                        } else {
                        if (subWidth == width) Muls(scores, scores, t.scale, scoreCount);
                        else for (uint32_t col = 0; col < subWidth; col += 64)
                            Muls(scores[col], scores[col], t.scale, 64, subRows, {1, 1, stride, stride});
                        if constexpr (Causal) {
                            if (ks + subWidth > first + 1) {
                                PipeBarrier<PIPE_V>();
                                CausalMask(scores, first, ks, width, subWidth,
                                    sizeof(T)==2 && DirectOnly && !HasMask && t.br == 128 ? first % 64 : 0);
                            }
                        }
                        if constexpr (HasMask) {
                            PipeBarrier<PIPE_V>();
                            if constexpr (sizeof(T) == 2) {
                                if (stripMask) {
                                    const uint32_t stripSize = 32 * width;
                                    for (uint32_t i = 0; i < live * width; i += stripSize) {
                                        const uint32_t count = Min(stripSize, live * width - i);
                                        Cast(delta, probs[i], RoundMode::CAST_NONE, count);
                                        PipeBarrier<PIPE_V>();
                                        Add(scores[i], scores[i], delta, count);
                                        PipeBarrier<PIPE_V>();
                                    }
                                } else {
                                    Cast(delta, maskBuf.Get<T>(), RoundMode::CAST_NONE, live * width);
                                    PipeBarrier<PIPE_V>();
                                    Add(scores, scores, delta, live * width);
                                }
                            } else {
                                Add(scores, scores, maskBuf.Get<float>(), live * width);
                            }
                        }
                        }
                        if (valid < subWidth) {
                            PipeBarrier<PIPE_V>();
                            uint64_t bits[2] = {~uint64_t(0) << (valid % 64), 0};
                            Duplicate(scoreTile[valid / 64 * 64], HasMask ? -__builtin_inff() : -1.0e30f, bits, subRows, 1, stride);
                        }
                        PipeBarrier<PIPE_V>();
                        if (DirectOnly || j == 0) {
                            ReduceRows<true>(rowMax, scoreTile, fold, width, subWidth);
                            if constexpr (HasMask) {
                                Maxs(rowMax, rowMax, -1.0e30f, subRows);
                                PipeBarrier<PIPE_V>();
                            }
                            Brcb(broadcast, rowMax, subRows / 8, {1, 8});
                        } else {
                            ReduceRows<true>(next, scoreTile, fold, width, subWidth);
                            Max(next, rowMax, next, subRows);
                            PipeBarrier<PIPE_V>();
                            Sub(alpha, rowMax, next, subRows);
                            Brcb(broadcast, next, subRows / 8, {1, 8});
                            const auto oldMax = rowMax;
                            rowMax = next;
                            next = oldMax;
                        }
                        PipeBarrier<PIPE_V>();
                        if (!DirectOnly && j != 0) Exp(alpha, alpha, subRows);
                        RowOp<true>(scoreTile, scoreTile, broadcast, width, subWidth);
                        PipeBarrier<PIPE_V>();
                        if (subWidth == width) Exp(scoreTile, scoreTile, scoreCount);
                        else for (uint32_t col = 0; col < subWidth; col += 64)
                            Exp(scoreTile[col], scoreTile[col], 64, subRows, {1, 1, stride, stride});
                        PipeBarrier<PIPE_V>();
                        ReduceRows<false>(DirectOnly || j == 0 ? rowSum : sum, scoreTile, fold, width, subWidth);
                        if (taskDirect) {
                            if constexpr (HasMask) {
                                Maxs(rowSum, rowSum, 1.0e-30f, subRows);
                                PipeBarrier<PIPE_V>();
                            }
                            if constexpr (DirectOnly) {
                                if (directFullMask) Div(next,ones,rowSum,subRows);
                                else RefinedReciprocal(next,rowSum,scratch,subRows);
                            }
                            else Div(next, ones, rowSum, subRows);
                            PipeBarrier<PIPE_V>();
                            Brcb(broadcast, next, subRows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            RowOp<false>(scoreTile, scoreTile, broadcast, width, subWidth);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    if constexpr (sizeof(T) == 2) {
                        if (pending) Sync<HardEvent::MTE3_V>();
                        if (active) {
                            if (subWidth == width) Cast(probs, scoreTile, RoundMode::CAST_RINT, scoreCount);
                            else for (uint32_t col = 0; col < subWidth; col += 64)
                                Cast(probs[col], scoreTile[col], RoundMode::CAST_RINT, 64, subRows,
                                    {1, 1, uint8_t(width / c0), uint8_t(width / 8)});
                        }
                    } else {
                        probs = scoreTile;
                        if (!active && pending) Sync<HardEvent::MTE3_V>();
                    }
                    for (uint32_t col = subWidth; col < width; col += 64)
                        Duplicate(probs[col], T(0), 64, subRows, 1, width / c0);
                    const uint32_t probRows = active ? live : 0;
                    if (probRows < subRows) {
                        PipeBarrier<PIPE_V>();
                        Duplicate(probs[probRows * width], T(0), (subRows - probRows) * width);
                    }
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(this->probGm[sOff], probs, scoreCount);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
                if constexpr (!DirectOnly) {
                    if (pending) {
                        if (aliasDelta && prevActive && !prevIsFirst) Sync<HardEvent::MTE3_MTE2>();
                        ConsumeOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
                        if (j == 0 && prevLive)
                            Finalize(accum, prevRowSum, next, broadcast, ones, prevBh, prevFirstRow, prevLive);
                    }
                    if (active && j != 0) {
                        Mul(rowSum, rowSum, alpha, subRows);
                        Brcb(broadcast, alpha, subRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        Add(rowSum, rowSum, sum, subRows);
                        RowOp<false>(accum, accum, broadcast, outStride, outStride);
                    }
                    prevActive = active && !taskDirect;
                    prevIsFirst = j == 0;
                }
                pending = true;
            }
            if constexpr (!DirectOnly) {
                prevBh = bh;
                prevFirstRow = first;
                prevLive = taskDirect ? 0 : live;
            }
        }
        if constexpr (!DirectOnly) {
            if (pending) {
                if (aliasDelta && prevActive && !prevIsFirst) Sync<HardEvent::MTE3_MTE2>();
                ConsumeOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
                if (prevLive)
                    Finalize(accum, rowSum, next, broadcast, ones, prevBh, prevFirstRow, prevLive);
            }
        }
    }

private:
    static constexpr uint32_t stripRows = 32, wideWidth = 512, stripSize = stripRows * wideWidth;

    template <bool Maximum>
    __aicore__ inline void ReduceWide(const LocalTensor<float>& result, const LocalTensor<float>& src,
        const LocalTensor<float>& work, uint32_t stride, uint32_t width) {
        uint32_t groups = width / 64;
        auto folded = src;
        if (groups > 1) {
            const uint32_t pairs = groups / 2;
            const uint32_t outStride = pairs * 8;
            for (uint32_t i = 0; i < pairs; ++i) {
                const BinaryRepeatParams params{1, 1, 1, uint8_t(outStride), uint8_t(stride), uint8_t(stride)};
                if constexpr (Maximum) Max(work[i * 64], folded[i * 64], folded[(i + pairs) * 64], 64, stripRows, params);
                else Add(work[i * 64], folded[i * 64], folded[(i + pairs) * 64], 64, stripRows, params);
            }
            PipeBarrier<PIPE_V>();
            if (groups % 2 != 0) {
                const BinaryRepeatParams params{1, 1, 1, uint8_t(outStride), uint8_t(outStride), uint8_t(stride)};
                if constexpr (Maximum) Max(work, work, folded[(groups - 1) * 64], 64, stripRows, params);
                else Add(work, work, folded[(groups - 1) * 64], 64, stripRows, params);
                PipeBarrier<PIPE_V>();
            }
            // Keep the layout stable once the result is in the folding buffer.
            folded = work;
            stride = outStride;
            groups = pairs;
            while (groups > 1) {
                const uint32_t next = groups / 2;
                const auto step = uint8_t(stride);
                const BinaryRepeatParams params{1, 1, 1, step, step, step};
                for (uint32_t i = 0; i < next; ++i) {
                    if constexpr (Maximum) Max(work[i * 64], work[i * 64], work[(i + next) * 64], 64, stripRows, params);
                    else Add(work[i * 64], work[i * 64], work[(i + next) * 64], 64, stripRows, params);
                }
                PipeBarrier<PIPE_V>();
                if (groups % 2 != 0) {
                    if constexpr (Maximum) Max(work, work, work[(groups - 1) * 64], 64, stripRows, params);
                    else Add(work, work, work[(groups - 1) * 64], 64, stripRows, params);
                    PipeBarrier<PIPE_V>();
                }
                groups = next;
            }
        }
        if constexpr (Maximum)
            WholeReduceMax(result, folded, 64, stripRows, 1, 1, stride, ReduceOrder::ORDER_ONLY_VALUE);
        else WholeReduceSum(result, folded, 64, stripRows, 1, 1, stride);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SumWideExp(const LocalTensor<float>& result, const LocalTensor<T>& probs,
        const LocalTensor<float>& scores, uint32_t width, uint32_t subWidth) {
        const auto stride = uint8_t(width / 16);
        const uint32_t groups = subWidth / 64;
        const uint32_t pairs = groups / 2;
        const uint32_t columns = (groups - pairs) * 64;
        const auto foldedStride = uint8_t(columns / 16);
        auto halfFold = foldBuf.Get<T>();
        const BinaryRepeatParams params{1, 1, 1, foldedStride, stride, stride};
        if (subWidth == 256 || subWidth == 512) {
            for (uint32_t col = 0; col < columns; col += 128)
                Add(halfFold[col], probs[col], probs[col + columns], 128, stripRows, params);
        } else {
            for (uint32_t group = 0; group < pairs; ++group)
                Add(halfFold[group * 64], probs[group * 64], probs[(group + pairs) * 64], 64, stripRows, params);
            if (groups % 2 != 0)
                Adds(halfFold[pairs * 64], probs[2 * pairs * 64], T(0), 64, stripRows,
                    {1, 1, foldedStride, stride});
        }
        PipeBarrier<PIPE_V>();
        Cast(scores, halfFold, RoundMode::CAST_NONE, stripRows * columns);
        PipeBarrier<PIPE_V>();
        ReduceWide<false>(result, scores, foldBuf.Get<float>(), columns / 8, columns);
    }

    __aicore__ inline void InitWideHalfMask(uint32_t sub) {
        const auto state = stateBuf.Get<float>();
        const auto rows = state[8 * subRows];
        const auto tile = foldBuf.Get<float>();
        CreateVecIndex(state, static_cast<float>(static_cast<int32_t>((sub * subRows) % 64)), subRows);
        CreateVecIndex(state[2 * subRows], 0.0f, 64);
        PipeBarrier<PIPE_V>();
        Brcb(rows, state, subRows / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(tile, state[2 * subRows], rows, 64, subRows, {1, 1, 0, 8, 0, 1});
        PipeBarrier<PIPE_V>();
        Maxs(tile, tile, 0.0f, subRows * 64);
        PipeBarrier<PIPE_V>();
        Mins(tile, tile, 1.0f, subRows * 64);
        PipeBarrier<PIPE_V>();
        Muls(tile, tile, -10000.0f, subRows * 64);
        PipeBarrier<PIPE_V>();
        Cast(causalBuf.Get<T>(), tile, RoundMode::CAST_RINT, subRows * 64);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WideHalfMax(const LocalTensor<T>& stats, const LocalTensor<T>& data,
        uint32_t width, uint32_t subWidth, const LocalTensor<T>& fold) {
        const auto stride = uint8_t(width / 16);
        if (subWidth <= 128) {
            WholeReduceMax(stats, data, subWidth, stripRows, 1, 1, stride, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            if (subWidth == 192) {
                Max(fold, data, data[128], 64, stripRows, {1, 1, 1, 8, stride, stride});
                Adds(fold[64], data[64], T(0), 64, stripRows, {1, 1, 8, stride});
            } else {
                Max(fold, data, data[128], 128, stripRows, {1, 1, 1, 8, stride, stride});
                for (uint32_t col = 256; col < subWidth; col += 128) {
                    PipeBarrier<PIPE_V>();
                    Max(fold, fold, data[col], Min(128, subWidth - col), stripRows, {1, 1, 1, 8, 8, stride});
                }
            }
            PipeBarrier<PIPE_V>();
            WholeReduceMax(stats, fold, 128, stripRows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WideHalfSum(const LocalTensor<float>& result, const LocalTensor<T>& data,
        uint32_t width, uint32_t subWidth, const LocalTensor<T>& halfFold) {
        const auto wide = foldBuf.Get<float>();
        const auto stride = uint8_t(width / 16);
        const uint32_t columns = subWidth > 256 ? 256 : subWidth > 128 ? 128 : 64;
        const uint32_t paired = subWidth - columns;
        const auto foldedStride = uint8_t(columns / 16);
        for (uint32_t col = 0; col < columns; col += 64) {
            if (col < paired) {
                const uint32_t span = Min(128, paired - col);
                Add(halfFold[col], data[col], data[col + columns], span, stripRows,
                    {1, 1, 1, foldedStride, stride, stride});
                col += span - 64;
            } else {
                const uint32_t span = Min(128, columns - col);
                Adds(halfFold[col], data[col], T(0), span, stripRows, {1, 1, foldedStride, stride});
                col += span - 64;
            }
        }
        PipeBarrier<PIPE_V>();
        Cast(wide, halfFold, RoundMode::CAST_NONE, stripRows * columns);
        PipeBarrier<PIPE_V>();
        ReduceWide<false>(result, wide, halfFold.template ReinterpretCast<float>(), columns / 8, columns);
    }

    __aicore__ inline void WideEarlySoftmax(const LocalTensor<T>& data, const LocalTensor<float>& scores,
        const LocalTensor<float>& stats, const LocalTensor<float>& ones, const LocalTensor<float>& broadcast,
        uint32_t firstRow, uint32_t row, uint32_t width, uint32_t subWidth) {
        const auto work = foldBuf.Get<float>();
        const auto stride = uint8_t(width / 8);
        const uint32_t count = stripRows * width;
        // Preserve the original QK precision for the first causal query block.
        Muls(scores, scores, t.scale, count);
        Cast(work, causalBuf.Get<T>()[row * 64], RoundMode::CAST_NONE, stripRows * 64);
        PipeBarrier<PIPE_V>();
        const uint32_t diagonal = firstRow / 64 * 64;
        Add(scores[diagonal], scores[diagonal], work, 64, stripRows, {1, 1, 1, stride, stride, 8});
        for (uint32_t col = subWidth; col < width; col += 64)
            Duplicate(scores[col], -10000.0f, 64, stripRows, 1, stride);
        PipeBarrier<PIPE_V>();
        ReduceWide<true>(stats, scores, work, stride, width);
        Brcb(broadcast, stats, stripRows / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < width; col += 64)
            Sub(scores[col], scores[col], broadcast, 64, stripRows, {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        Exp(scores, scores, count);
        PipeBarrier<PIPE_V>();
        ReduceWide<false>(stats, scores, work, stride, width);
        Div(stats, ones, stats, stripRows);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, stats, stripRows / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < width; col += 64)
            Mul(scores[col], scores[col], broadcast, 64, stripRows, {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        Cast(data, scores, RoundMode::CAST_RINT, count);
    }

    __aicore__ inline void RunWideFP16(uint32_t core, uint32_t sub) {
        subRows = t.br / 2;
        const uint32_t strips = subRows / stripRows;
        const uint32_t tileSize = t.br * wideWidth;
        const uint32_t outSize = subRows * outStride;
        const uint32_t bankSize = strips * stripSize;
        pipe.InitBuffer(scoresBuf, (DirectOnly ? 2 : 1) * bankSize * sizeof(T));
        pipe.InitBuffer(maskBuf, stripRows * 256 * sizeof(T));
        pipe.InitBuffer(foldBuf, stripRows * 256 * sizeof(float));
        pipe.InitBuffer(stateBuf, 16 * subRows * sizeof(float));
        pipe.InitBuffer(deltaBuf, stripRows * 17 * sizeof(T));
        if constexpr (Causal) pipe.InitBuffer(causalBuf, subRows * 64 * sizeof(T));
        if constexpr (!DirectOnly) {
            pipe.InitBuffer(accumBuf, outSize * sizeof(float));
            pipe.InitBuffer(probBuf, outSize * sizeof(T));
        }
        const auto tiles = scoresBuf.Get<T>();
        const auto state = stateBuf.Get<float>();
        const auto rowMax = state;
        auto rowSum = state[subRows];
        auto prevRowSum = state[2 * subRows];
        const auto sum = state[3 * subRows];
        const auto next = state[4 * subRows];
        const auto alpha = state[5 * subRows];
        const auto ones = state[6 * subRows];
        const auto broadcast = state[8 * subRows];
        const auto halfStats = deltaBuf.Get<T>();
        const auto halfBroadcast = halfStats[stripRows];
        LocalTensor<float> accum, delta;
        if constexpr (!DirectOnly) {
            accum = accumBuf.Get<float>();
            delta = foldBuf.Get<float>();
        }
        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        if constexpr (Causal) InitWideHalfMask(sub);
        Duplicate(ones, 1.0f, subRows);
        PipeBarrier<PIPE_V>();

        uint32_t slot = 0, steps = 0;
        bool reverse = false, pending = false;
        bool prevOnline = false, prevActive = false, prevIsFirst = false;
        uint32_t prevBh = 0, prevFirst = 0, prevLive = 0;
        const bool pair = Causal && !DirectOnly && UseWideHalfPair(t);
        const uint32_t firstTask = pair ? HalfPairBoundary(core, heads, t) : 0;
        const uint32_t endTask = pair ? HalfPairBoundary(core + 1, heads, t) : tasks - core;
        const uint32_t strideTask = pair ? 1 : t.cores;
        for (uint32_t wave = firstTask; wave < endTask; wave += strideTask, reverse = !reverse) {
            if constexpr (!DirectOnly) {
                const auto oldSum = rowSum;
                rowSum = prevRowSum;
                prevRowSum = oldSum;
            }
            const uint32_t task = pair ? HalfPairTask(wave, heads, t) : this->TaskIndex(wave, core, reverse, tasks, t.cores);
            const uint32_t bh = task % heads;
            const uint32_t qStart = this->QStart(task, heads, t);
            const uint32_t first = qStart + sub * subRows;
            const uint32_t live = first < t.seq ? Min(subRows, t.seq - first) : 0;
            const uint32_t kvEnd = this->KvEnd(qStart, t);
            const bool taskDirect = this->DirectTaskOutput(kvEnd, t);
            const bool precise = Causal && qStart < EarlyScoreWidth(t);
            for (uint32_t ks = 0; ks < kvEnd; ks += wideWidth, slot ^= 1) {
                const uint32_t valid = Min(wideWidth, kvEnd - ks);
                const uint32_t width = this->KvWidth(ks, kvEnd, wideWidth);
                const uint32_t count = stripRows * width;
                const auto stride = uint8_t(width / 16);
                CrossCoreWaitFlag<2>(slot);
                const auto bank = tiles[DirectOnly ? slot * bankSize : 0];
                const auto bankEvent = slot == 0 ? EVENT_ID3 : EVENT_ID4;
                if constexpr (DirectOnly) {
                    if (steps >= 2) WaitFlag<HardEvent::MTE3_MTE2>(bankEvent);
                }
                for (uint32_t strip = 0; strip < strips; ++strip) {
                    const auto event = strip == 0 ? EVENT_ID1 : EVENT_ID2;
                    if constexpr (!DirectOnly) {
                        if (pending) {
                            WaitFlag<HardEvent::MTE3_MTE2>(event);
                            WaitFlag<HardEvent::V_MTE2>(event);
                        }
                    }
                    const uint32_t row = strip * stripRows;
                    if (row < live) {
                        const uint32_t offset = slot * tileSize + (sub * subRows + row) * width;
                        const auto tile = bank[strip * stripSize];
                        if (precise) {
                            const uint32_t earlyOffset = slot * t.br * EarlyScoreWidth(t) + (sub * subRows + row) * width;
                            DataCopy(tile.template ReinterpretCast<float>(), this->earlyScoreGm[earlyOffset], count);
                        } else {
                            DataCopy(tile, this->scoreGm[offset], count);
                        }
                    }
                    if (!DirectOnly || row < live) SetFlag<HardEvent::MTE2_V>(event);
                }
                CrossCoreSetFlag<2, PIPE_MTE2>(6 + slot);
                for (uint32_t strip = 0; strip < strips; ++strip) {
                    const uint32_t row = strip * stripRows;
                    const uint32_t firstRow = first + row;
                    const uint32_t rows = row < live ? Min(stripRows, live - row) : 0;
                    const uint32_t offset = slot * tileSize + (sub * subRows + row) * width;
                    const auto data = bank[strip * stripSize];
                    const auto event = strip == 0 ? EVENT_ID1 : EVENT_ID2;
                    if (!DirectOnly || rows) WaitFlag<HardEvent::MTE2_V>(event);
                    if (rows) {
                        const uint32_t subWidth = Causal ? Min(width, Align(firstRow + rows - ks, 64)) : width;
                        if (precise) {
                            const auto normalized = data[stripSize / 2];
                            WideEarlySoftmax(normalized, data.template ReinterpretCast<float>(), next[row],
                                ones[row], broadcast, firstRow, row, width, subWidth);
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(this->probGm[offset], normalized, count);
                            if constexpr (!DirectOnly) {
                                SetFlag<HardEvent::V_MTE2>(event);
                                SetFlag<HardEvent::MTE3_MTE2>(event);
                            }
                            continue;
                        }
                        Muls(data, data, T(t.scale), count);
                        if constexpr (Causal) {
                            PipeBarrier<PIPE_V>();
                            if (ks + subWidth > firstRow + 1 && firstRow / 64 * 64 >= ks) {
                                const uint32_t diagonal = firstRow / 64 * 64 - ks;
                                Add(data[diagonal], data[diagonal], causalBuf.Get<T>()[row * 64],
                                    64, stripRows, {1, 1, 1, stride, stride, 4});
                            }
                        }
                        if (valid < subWidth) {
                            uint64_t bits[2] = {~uint64_t(0) << (valid % 64), 0};
                            Duplicate(data[valid / 64 * 64], T(-10000.0f), bits, stripRows, 1, stride);
                        }
                        PipeBarrier<PIPE_V>();
                        const auto max = ks == 0 ? rowMax[row] : next[row];
                        const auto denom = ks == 0 ? rowSum[row] : sum[row];
                        WideHalfMax(halfStats, data, width, subWidth, maskBuf.Get<T>());
                        const auto clipped = halfBroadcast;
                        Mins(clipped, halfStats, T(4.0f), stripRows);
                        PipeBarrier<PIPE_V>();
                        Maxs(clipped, clipped, T(-4.0f), stripRows);
                        PipeBarrier<PIPE_V>();
                        Sub(halfStats, halfStats, clipped, stripRows);
                        PipeBarrier<PIPE_V>();
                        if constexpr (!DirectOnly) {
                            Cast(max, halfStats, RoundMode::CAST_NONE, stripRows);
                            if (ks != 0) {
                                PipeBarrier<PIPE_V>();
                                Max(max, rowMax[row], max, stripRows);
                                PipeBarrier<PIPE_V>();
                                Sub(alpha[row], rowMax[row], max, stripRows);
                                Adds(rowMax[row], max, 0.0f, stripRows);
                                PipeBarrier<PIPE_V>();
                                Exp(alpha[row], alpha[row], stripRows);
                                Cast(halfStats, max, RoundMode::CAST_RINT, stripRows);
                                PipeBarrier<PIPE_V>();
                            }
                        }
                        Brcb(halfBroadcast, halfStats, stripRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < subWidth; col += 128)
                            Sub(data[col], data[col], halfBroadcast, Min(128, subWidth - col), stripRows,
                                {1, 1, 0, stride, stride, 1});
                        PipeBarrier<PIPE_V>();
                        if (subWidth == width) Exp(data, data, count);
                        else {
                            for (uint32_t col = 0; col < subWidth; col += 128)
                                Exp(data[col], data[col], Min(128, subWidth - col), stripRows, {1, 1, stride, stride});
                            for (uint32_t col = subWidth; col < width; col += 128)
                                Duplicate(data[col], T(0), Min(128, width - col), stripRows, 1, stride);
                        }
                        PipeBarrier<PIPE_V>();
                        if (rows != stripRows)
                            Duplicate(data[rows * width], T(0), (stripRows - rows) * width);
                        if (!taskDirect) {
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(this->probGm[offset], data, count);
                        }
                        PipeBarrier<PIPE_V>();
                        WideHalfSum(denom, data, width, subWidth, maskBuf.Get<T>());
                        if (taskDirect) {
                            Div(next[row], ones[row], denom, stripRows);
                            PipeBarrier<PIPE_V>();
                            Cast(halfStats, next[row], RoundMode::CAST_RINT, stripRows);
                            PipeBarrier<PIPE_V>();
                            Brcb(halfBroadcast, halfStats, stripRows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < subWidth; col += 128)
                                Mul(data[col], data[col], halfBroadcast, Min(128, subWidth - col), stripRows,
                                    {1, 1, 0, stride, stride, 1});
                            if (rows != stripRows) {
                                PipeBarrier<PIPE_V>();
                                Duplicate(data[rows * width], T(0), (stripRows - rows) * width);
                            }
                        }
                    } else {
                        Duplicate(data, T(0), count);
                    }
                    if (!rows || taskDirect) {
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(this->probGm[offset], data, count);
                    }
                    if constexpr (!DirectOnly) {
                        SetFlag<HardEvent::V_MTE2>(event);
                        SetFlag<HardEvent::MTE3_MTE2>(event);
                    }
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
                if constexpr (DirectOnly) {
                    SetFlag<HardEvent::MTE3_MTE2>(bankEvent);
                    ++steps;
                }
                if constexpr (!DirectOnly) {
                    if (prevOnline) ConsumeOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
                    if (ks == 0 && prevLive)
                        Finalize(accum, prevRowSum, next, broadcast, ones, prevBh, prevFirst, prevLive);
                    if (!taskDirect && live && ks != 0) {
                        PipeBarrier<PIPE_V>();
                        Mul(rowSum, rowSum, alpha, subRows);
                        Brcb(broadcast, alpha, subRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        Add(rowSum, rowSum, sum, subRows);
                        RowOp<false>(accum, accum, broadcast, outStride, outStride);
                    }
                    prevOnline = !taskDirect;
                    prevActive = live != 0;
                    prevIsFirst = ks == 0;
                }
                pending = true;
            }
            if constexpr (!DirectOnly) {
                prevBh = bh;
                prevFirst = first;
                prevLive = taskDirect ? 0 : live;
            }
        }
        if constexpr (!DirectOnly) {
            if (prevOnline) ConsumeOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
            if (prevLive)
                Finalize(accum, rowSum, next, broadcast, ones, prevBh, prevFirst, prevLive);
        }
        if constexpr (DirectOnly) {
            if (steps) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            if (steps >= 2) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        } else {
            if (pending) {
                for (uint32_t strip = 0; strip < strips; ++strip) {
                    const auto event = strip == 0 ? EVENT_ID1 : EVENT_ID2;
                    WaitFlag<HardEvent::V_MTE2>(event);
                    WaitFlag<HardEvent::MTE3_MTE2>(event);
                }
            }
            Sync<HardEvent::MTE3_V>();
        }
    }

    __aicore__ inline void RunWide(uint32_t core, uint32_t sub) {
        subRows = t.br / 2;
        const uint32_t strips = subRows / stripRows;
        const uint32_t tileSize = t.br * wideWidth;
        pipe.InitBuffer(scoresBuf, stripSize * sizeof(float));
        pipe.InitBuffer(probBuf, (DirectOnly ? strips : 1) * stripSize * sizeof(T));
        pipe.InitBuffer(foldBuf, stripRows * 256 * sizeof(float));
        pipe.InitBuffer(stateBuf, 26 * subRows * sizeof(float));
        if constexpr (Causal) InitCausalMask(sub);
        if constexpr (!DirectOnly) {
            pipe.InitBuffer(accumBuf, subRows * outStride * sizeof(float));
        }
        const auto scores = scoresBuf.Get<float>();
        const auto state = stateBuf.Get<float>();
        const auto rowMax = state;
        auto rowSum = state[subRows];
        auto prevRowSum = state[2 * subRows];
        const auto sum = state[3 * subRows];
        const auto next = state[4 * subRows];
        const auto alpha = state[5 * subRows];
        const auto ones = state[6 * subRows];
        const auto broadcast = state[8 * subRows];
        LocalTensor<float> accum, delta;
        if constexpr (!DirectOnly) {
            accum = accumBuf.Get<float>();
            delta = foldBuf.Get<float>();
        }
        Duplicate(ones, 1.0f, subRows);
        PipeBarrier<PIPE_V>();
        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        uint32_t slot = 0;
        bool reverse = false, pending = false;
        bool prevOnline = false, prevActive = false, prevIsFirst = false;
        uint32_t prevBh = 0, prevFirst = 0, prevLive = 0;
        for (uint32_t wave = 0; wave + core < tasks; wave += t.cores, reverse = !reverse) {
            if constexpr (!DirectOnly) {
                const auto oldSum = rowSum;
                rowSum = prevRowSum;
                prevRowSum = oldSum;
            }
            const uint32_t task = this->TaskIndex(wave, core, reverse, tasks, t.cores);
            const uint32_t bh = task % heads;
            const uint32_t qStart = this->QStart(task, heads, t);
            const uint32_t first = qStart + sub * subRows;
            const uint32_t live = first < t.seq ? Min(subRows, t.seq - first) : 0;
            const uint32_t kvEnd = this->KvEnd(qStart, t);
            const bool taskDirect = this->DirectTaskOutput(kvEnd, t);
            for (uint32_t ks = 0; ks < kvEnd; ks += wideWidth, slot ^= 1) {
                const uint32_t valid = Min(wideWidth, kvEnd - ks);
                const uint32_t width = this->KvWidth(ks, kvEnd, wideWidth);
                const uint32_t count = stripRows * width;
                const auto stride = uint8_t(width / 8);
                CrossCoreWaitFlag<2>(slot);
                if (pending) Sync<HardEvent::MTE3_V>();
                for (uint32_t strip = 0; strip < strips; ++strip) {
                    const uint32_t row = strip * stripRows;
                    const uint32_t firstRow = first + row;
                    const uint32_t rows = row < live ? Min(stripRows, live - row) : 0;
                    const uint32_t offset = slot * tileSize + (sub * subRows + row) * width;
                    const auto probs = probBuf.Get<T>()[DirectOnly ? strip * stripSize : 0];
                    if constexpr (!DirectOnly) {
                        if (strip != 0) Sync<HardEvent::MTE3_V>();
                    }
                    const bool active = rows && (!Causal || ks < firstRow + rows);
                    const uint32_t subWidth = active && Causal
                        ? Min(width, Align(firstRow + rows - ks, 64)) : width;
                    if (active) {
                        Sync<HardEvent::V_MTE2>();
                        DataCopy(scores, this->scoreGm[offset], count);
                    }
                    if (strip + 1 == strips) CrossCoreSetFlag<2, PIPE_MTE2>(6 + slot);
                    if (active) {
                        Sync<HardEvent::MTE2_V>();
                        if (subWidth == width) Muls(scores, scores, t.scale, count);
                        else for (uint32_t col = 0; col < subWidth; col += 64)
                            Muls(scores[col], scores[col], t.scale, 64, stripRows, {1, 1, stride, stride});
                        PipeBarrier<PIPE_V>();
                        if constexpr (Causal) {
                            if (ks + subWidth > firstRow + 1) {
                                const uint32_t diagonal = firstRow / 64 * 64 - ks;
                                Add(scores[diagonal], scores[diagonal], causalBuf.Get<float>()[row * 64],
                                    64, stripRows, {1, 1, 1, stride, stride, 8});
                            }
                        }
                        if (valid < subWidth) {
                            uint64_t bits[2] = {~uint64_t(0) << (valid % 64), 0};
                            Duplicate(scores[valid / 64 * 64], -10000.0f, bits, stripRows, 1, stride);
                        }
                        PipeBarrier<PIPE_V>();
                        const auto max = ks == 0 ? rowMax[row] : next[row];
                        const auto denom = ks == 0 ? rowSum[row] : sum[row];
                        ReduceWide<true>(max, scores, foldBuf.Get<float>(), stride, subWidth);
                        if (ks != 0) {
                            Max(max, rowMax[row], max, stripRows);
                            PipeBarrier<PIPE_V>();
                            Sub(alpha[row], rowMax[row], max, stripRows);
                            Adds(rowMax[row], max, 0.0f, stripRows);
                            PipeBarrier<PIPE_V>();
                            Exp(alpha[row], alpha[row], stripRows);
                        }
                        Brcb(broadcast, max, stripRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < subWidth; col += 64)
                            Sub(scores[col], scores[col], broadcast, 64, stripRows, {1, 1, 0, stride, stride, 1});
                        for (uint32_t col = subWidth; col < width; col += 64)
                            Duplicate(scores[col], -10000.0f, 64, stripRows, 1, stride);
                        PipeBarrier<PIPE_V>();
                        // The first causal rows are sensitive to half rounding of centered logits.
                        if (Causal && taskDirect && firstRow == 0) {
                            Exp(scores, scores, count);
                            PipeBarrier<PIPE_V>();
                            ReduceWide<false>(denom, scores, foldBuf.Get<float>(), stride, subWidth);
                        } else {
                            Cast(probs, scores, RoundMode::CAST_RINT, count);
                            PipeBarrier<PIPE_V>();
                            Exp(probs, probs, count);
                            PipeBarrier<PIPE_V>();
                            if (rows != stripRows)
                                Duplicate(probs[rows * width], T(0), (stripRows - rows) * width);
                            if (!taskDirect) {
                                Sync<HardEvent::V_MTE3>();
                                DataCopy(this->probGm[offset], probs, count);
                            }
                            PipeBarrier<PIPE_V>();
                            SumWideExp(denom, probs, scores, width, subWidth);
                            if (taskDirect) {
                                Cast(scores, probs, RoundMode::CAST_NONE, count);
                                PipeBarrier<PIPE_V>();
                            }
                        }
                        if (taskDirect) {
                            Div(next[row], ones[row], denom, stripRows);
                            PipeBarrier<PIPE_V>();
                            Brcb(broadcast, next[row], stripRows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < subWidth; col += 64)
                                Mul(scores[col], scores[col], broadcast, 64, stripRows,
                                    {1, 1, 0, stride, stride, 1});
                            PipeBarrier<PIPE_V>();
                            Cast(probs, scores, RoundMode::CAST_RINT, count);
                            PipeBarrier<PIPE_V>();
                            if (rows != stripRows)
                                Duplicate(probs[rows * width], T(0), (stripRows - rows) * width);
                        }
                    } else {
                        Duplicate(probs, T(0), count);
                    }
                    if (!active || taskDirect) {
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(this->probGm[offset], probs, count);
                    }
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
                if constexpr (!DirectOnly) {
                    if (prevOnline) ConsumeOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
                    if (ks == 0 && prevLive)
                        Finalize(accum, prevRowSum, next, broadcast, ones, prevBh, prevFirst, prevLive);
                    if (!taskDirect && live && ks != 0) {
                        Mul(rowSum, rowSum, alpha, subRows);
                        Brcb(broadcast, alpha, subRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        Add(rowSum, rowSum, sum, subRows);
                        RowOp<false>(accum, accum, broadcast, outStride, outStride);
                    }
                    prevOnline = !taskDirect;
                    prevActive = live != 0;
                    prevIsFirst = ks == 0;
                }
                pending = true;
            }
            if constexpr (!DirectOnly) {
                prevBh = bh;
                prevFirst = first;
                prevLive = taskDirect ? 0 : live;
            }
        }
        if constexpr (!DirectOnly) {
            if (prevOnline) ConsumeOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
            if (prevLive)
                Finalize(accum, rowSum, next, broadcast, ones, prevBh, prevFirst, prevLive);
        }
        Sync<HardEvent::MTE3_V>();
    }
    __aicore__ inline void ConsumeDeepHalfOutput(uint32_t slot, bool active, bool first, uint32_t sub,
        const LocalTensor<float>& accum, const LocalTensor<float>& delta) {
        CrossCoreWaitFlag<2>(4 + slot);
        const uint32_t size = subRows * outStride;
        const auto raw = foldBuf.Get<T>();
        if (active) {
            Sync<HardEvent::V_MTE2>();
            DataCopy(raw, this->outputGm[(2 * slot + sub) * size], size);
        }
        CrossCoreSetFlag<2, PIPE_MTE2>(8 + slot);
        if (active) {
            Sync<HardEvent::MTE2_V>();
            if (first) Cast(accum, raw, RoundMode::CAST_NONE, size);
            else Axpy(accum, raw, T(1), size);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void DeepHalfMaskedSoftmax(const LocalTensor<T>& data,
        const LocalTensor<T>& maskTile, const LocalTensor<float>& runningMax,
        const LocalTensor<float>& max, const LocalTensor<float>& denom,
        const LocalTensor<float>& alpha, const LocalTensor<float>& ones,
        const LocalTensor<float>& broadcast, uint32_t row, uint32_t firstRow,
        uint32_t ks, uint32_t valid, uint32_t width, uint32_t subWidth,
        uint32_t rows, uint32_t offset, bool direct) {
        const auto scores = foldBuf.Get<float>();
        const auto work = deltaBuf.Get<float>();
        const uint32_t count = stripRows * width;
        const auto stride = uint8_t(width / 8);
        const T halfScale = T(t.scale);
        if (!Causal && float(halfScale) == t.scale) {
            // Only use mixed Axpy if converting the scale is lossless.
            Cast(scores, maskTile, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Axpy(scores, data, halfScale, count);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t start = 0; start < count; start += count / 2) {
                Cast(scores[start], maskTile[start], RoundMode::CAST_NONE, count / 2);
                Cast(work, data[start], RoundMode::CAST_NONE, count / 2);
                PipeBarrier<PIPE_V>();
                Axpy(scores[start], work, t.scale, count / 2);
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (Causal) {
            if (ks + subWidth > firstRow + 1) {
                const uint32_t diagonal = firstRow / 64 * 64 - ks;
                Cast(work, causalBuf.Get<T>()[row * 64], RoundMode::CAST_NONE, stripRows * 64);
                PipeBarrier<PIPE_V>();
                Add(scores[diagonal], scores[diagonal], work, 64, stripRows,
                    {1, 1, 1, stride, stride, 8});
            }
        }
        if (valid < subWidth) {
            uint64_t bits[2] = {~uint64_t(0) << (valid % 64), 0};
            Duplicate(scores[valid / 64 * 64], -1.0e30f, bits, stripRows, 1, stride);
        }
        PipeBarrier<PIPE_V>();
        ReduceWide<true>(max, scores, work, stride, subWidth);
        Maxs(max, max, -1.0e30f, stripRows);
        PipeBarrier<PIPE_V>();
        if (!direct && ks != 0) {
            Max(max, runningMax, max, stripRows);
            PipeBarrier<PIPE_V>();
            Sub(alpha, runningMax, max, stripRows);
            Adds(runningMax, max, 0.0f, stripRows);
            PipeBarrier<PIPE_V>();
            Exp(alpha, alpha, stripRows);
        }
        Brcb(broadcast, max, stripRows / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < subWidth; col += 64)
            Sub(scores[col], scores[col], broadcast, 64, stripRows,
                {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        Cast(data, scores, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        const auto halfStride = uint8_t(width / 16);
        if (subWidth == width) {
            Exp(data, data, count);
        } else {
            for (uint32_t col = 0; col < subWidth; col += 128)
                Exp(data[col], data[col], Min(128, subWidth - col), stripRows, {1, 1, halfStride, halfStride});
            for (uint32_t col = subWidth; col < width; col += 128)
                Duplicate(data[col], T(0), Min(128, width - col), stripRows, 1, halfStride);
        }
        PipeBarrier<PIPE_V>();
        if (!direct) {
            if (rows < stripRows) Duplicate(data[rows * width], T(0), (stripRows - rows) * width);
            Sync<HardEvent::V_MTE3>();
            DataCopy(this->probGm[offset], data, count);
        }
        WideHalfSum(denom, data, width, subWidth, maskTile);
        if (direct) {
            Maxs(denom, denom, 1.0e-30f, stripRows);
            PipeBarrier<PIPE_V>();
            Div(max, ones, denom, stripRows);
            PipeBarrier<PIPE_V>();
            Brcb(broadcast, max, stripRows / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            Cast(scores, data, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0; col < subWidth; col += 64)
                Mul(scores[col], scores[col], broadcast, 64, stripRows,
                    {1, 1, 0, stride, stride, 1});
            PipeBarrier<PIPE_V>();
            Cast(data, scores, RoundMode::CAST_RINT, count);
            if (rows < stripRows) {
                PipeBarrier<PIPE_V>();
                Duplicate(data[rows * width], T(0), (stripRows - rows) * width);
            }
            Sync<HardEvent::V_MTE3>();
            DataCopy(this->probGm[offset], data, count);
        }
    }
    __aicore__ inline void RunDeepHalfVec(uint32_t core, uint32_t sub) {
        subRows = t.br / 2;
        const uint32_t strips = subRows / stripRows;
        const uint32_t tileSize = t.br * t.bc;
        const uint32_t stripSize = stripRows * t.bc;
        pipe.InitBuffer(scoresBuf, strips * stripSize * sizeof(T));
        pipe.InitBuffer(maskBuf, strips * stripSize * sizeof(T));
        pipe.InitBuffer(foldBuf, stripSize * sizeof(float));
        if (t.hasMask) pipe.InitBuffer(deltaBuf, stripSize / 2 * sizeof(float));
        pipe.InitBuffer(stateBuf, 20 * subRows * sizeof(float));
        if constexpr (Causal) {
            pipe.InitBuffer(causalBuf, subRows * 64 * sizeof(T));
            InitWideHalfMask(sub);
        }
        if constexpr (!DirectOnly)
            pipe.InitBuffer(accumBuf, subRows * outStride * sizeof(float));
        const auto tiles = scoresBuf.Get<T>();
        const auto masks = maskBuf.Get<T>();
        const auto state = stateBuf.Get<float>();
        const auto rowMax = state;
        auto rowSum = state[subRows];
        auto prevRowSum = state[2 * subRows];
        const auto sum = state[3 * subRows];
        const auto next = state[4 * subRows];
        const auto alpha = state[5 * subRows];
        const auto ones = state[6 * subRows];
        const auto broadcast = state[8 * subRows];
        const auto halfBroadcast = state[16 * subRows].template ReinterpretCast<T>();
        const auto halfStats = state[18 * subRows].template ReinterpretCast<T>();
        LocalTensor<float> accum, delta;
        if constexpr (!DirectOnly) {
            accum = accumBuf.Get<float>();
            delta = foldBuf.Get<float>();
        }
        Duplicate(ones, 1.0f, subRows);
        PipeBarrier<PIPE_V>();
        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        uint32_t slot = 0;
        bool reverse = false, pending = false;
        bool prevOnline = false, prevActive = false, prevIsFirst = false;
        uint32_t prevBh = 0, prevFirst = 0, prevLive = 0;
        for (uint32_t wave = 0; wave + core < tasks; wave += t.cores, reverse = !reverse) {
            if constexpr (!DirectOnly) {
                const auto oldSum = rowSum;
                rowSum = prevRowSum;
                prevRowSum = oldSum;
            }
            const uint32_t task = this->TaskIndex(wave, core, reverse, tasks, t.cores);
            const uint32_t bh = task % heads;
            const uint32_t qStart = this->QStart(task, heads, t);
            const uint32_t first = qStart + sub * subRows;
            const uint32_t live = first < t.seq ? Min(subRows, t.seq - first) : 0;
            const uint32_t kvEnd = this->KvEnd(qStart, t);
            const bool taskDirect = this->DirectTaskOutput(kvEnd, t);
            const bool precise = Causal && qStart < EarlyScoreWidth(t);
            for (uint32_t ks = 0; ks < kvEnd; ks += t.bc, slot ^= 1) {
                const uint32_t valid = Min(t.bc, kvEnd - ks);
                const uint32_t width = this->KvWidth(ks, kvEnd, t.bc);
                const uint32_t count = stripRows * width;
                const auto stride = uint8_t(width / 16);
                CrossCoreWaitFlag<2>(slot);
                for (uint32_t strip = 0; strip < strips; ++strip) {
                    const auto event = strip == 0 ? EVENT_ID1 : EVENT_ID2;
                    if (pending) {
                        WaitFlag<HardEvent::MTE3_MTE2>(event);
                        WaitFlag<HardEvent::V_MTE2>(event);
                    }
                    const uint32_t row = strip * stripRows;
                    const uint32_t firstRow = first + row;
                    const uint32_t rows = row < live ? Min(stripRows, live - row) : 0;
                    if (!rows || (Causal && ks >= firstRow + rows)) {
                        SetFlag<HardEvent::MTE2_V>(event);
                        continue;
                    }
                    const uint32_t tileRow = sub * subRows + row;
                    const auto data = tiles[strip * stripSize];
                    if (precise) {
                        const uint32_t earlyOffset = slot * t.br * EarlyScoreWidth(t) + tileRow * width;
                        DataCopy(data.template ReinterpretCast<float>(), this->earlyScoreGm[earlyOffset], count);
                    } else {
                        DataCopy(data, this->scoreGm[slot * tileSize + tileRow * width], count);
                    }
                    if (t.hasMask) {
                        DataCopyPad(masks[strip * stripSize],
                            mask[(int64_t(bh / t.heads) * t.seq + firstRow) * t.seq + ks],
                            {uint16_t(rows), uint32_t(valid * sizeof(T)), uint32_t((t.seq - valid) * sizeof(T)), 0, 0},
                            {true, 0, uint8_t(width - valid), T(0)});
                    }
                    SetFlag<HardEvent::MTE2_V>(event);
                }
                CrossCoreSetFlag<2, PIPE_MTE2>(6 + slot);
                for (uint32_t strip = 0; strip < strips; ++strip) {
                    const uint32_t row = strip * stripRows;
                    const uint32_t firstRow = first + row;
                    const uint32_t rows = row < live ? Min(stripRows, live - row) : 0;
                    const uint32_t offset = slot * tileSize + (sub * subRows + row) * width;
                    const auto data = tiles[strip * stripSize];
                    const auto scratch = masks[strip * stripSize];
                    const auto event = strip == 0 ? EVENT_ID1 : EVENT_ID2;
                    WaitFlag<HardEvent::MTE2_V>(event);
                    if (!rows || (Causal && ks >= firstRow + rows)) {
                        Duplicate(data, T(0), count);
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(this->probGm[offset], data, count);
                        SetFlag<HardEvent::V_MTE2>(event);
                        SetFlag<HardEvent::MTE3_MTE2>(event);
                        continue;
                    }
                    const uint32_t subWidth = Causal ? Min(width, Align(firstRow + rows - ks, 64)) : width;
                    const auto max = ks == 0 ? rowMax[row] : next[row];
                    const auto denom = ks == 0 ? rowSum[row] : sum[row];
                    if constexpr (Causal) {
                        if (precise && !t.hasMask) {
                            WideEarlySoftmax(scratch, data.template ReinterpretCast<float>(), next[row],
                                ones[row], broadcast, firstRow, row, width, subWidth);
                            if (rows < stripRows) {
                                PipeBarrier<PIPE_V>();
                                Duplicate(scratch[rows * width], T(0), (stripRows - rows) * width);
                            }
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(this->probGm[offset], scratch, count);
                            SetFlag<HardEvent::V_MTE2>(event);
                            SetFlag<HardEvent::MTE3_MTE2>(event);
                            continue;
                        }
                        if (precise) {
                            const auto raw = data.template ReinterpretCast<float>();
                            const auto work = foldBuf.Get<float>();
                            Muls(raw, raw, t.scale, count);
                            Cast(work, scratch, RoundMode::CAST_NONE, count);
                            PipeBarrier<PIPE_V>();
                            Add(raw, raw, work, count);
                            Cast(work, causalBuf.Get<T>()[row * 64], RoundMode::CAST_NONE, stripRows * 64);
                            PipeBarrier<PIPE_V>();
                            const uint32_t diagonal = firstRow / 64 * 64;
                            const auto floatStride = uint8_t(width / 8);
                            Add(raw[diagonal], raw[diagonal], work, 64, stripRows,
                                {1, 1, 1, floatStride, floatStride, 8});
                            for (uint32_t col = subWidth; col < width; col += 64)
                                Duplicate(raw[col], -10000.0f, 64, stripRows, 1, floatStride);
                            PipeBarrier<PIPE_V>();
                            ReduceWide<true>(next[row], raw, work, floatStride, subWidth);
                            Maxs(next[row], next[row], -1.0e30f, stripRows);
                            PipeBarrier<PIPE_V>();
                            Brcb(broadcast, next[row], stripRows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < width; col += 64)
                                Sub(raw[col], raw[col], broadcast, 64, stripRows,
                                    {1, 1, 0, floatStride, floatStride, 1});
                            PipeBarrier<PIPE_V>();
                            Exp(raw, raw, count);
                            PipeBarrier<PIPE_V>();
                            ReduceWide<false>(denom, raw, work, floatStride, subWidth);
                            Maxs(denom, denom, 1.0e-30f, stripRows);
                            PipeBarrier<PIPE_V>();
                            Div(next[row], ones[row], denom, stripRows);
                            PipeBarrier<PIPE_V>();
                            Brcb(broadcast, next[row], stripRows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < width; col += 64)
                                Mul(raw[col], raw[col], broadcast, 64, stripRows,
                                    {1, 1, 0, floatStride, floatStride, 1});
                            PipeBarrier<PIPE_V>();
                            Cast(scratch, raw, RoundMode::CAST_RINT, count);
                            if (rows < stripRows) {
                                PipeBarrier<PIPE_V>();
                                Duplicate(scratch[rows * width], T(0), (stripRows - rows) * width);
                            }
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(this->probGm[offset], scratch, count);
                            SetFlag<HardEvent::V_MTE2>(event);
                            SetFlag<HardEvent::MTE3_MTE2>(event);
                            continue;
                        }
                    }
                    if (t.hasMask) {
                        DeepHalfMaskedSoftmax(data, scratch, rowMax[row], max, denom, alpha[row],
                            ones[row], broadcast, row, firstRow, ks, valid, width, subWidth, rows, offset, taskDirect);
                        SetFlag<HardEvent::V_MTE2>(event);
                        SetFlag<HardEvent::MTE3_MTE2>(event);
                        continue;
                    }
                    Muls(data, data, T(t.scale), count);
                    PipeBarrier<PIPE_V>();
                    if constexpr (Causal) {
                        if (ks + subWidth > firstRow + 1) {
                            const uint32_t diagonal = firstRow / 64 * 64 - ks;
                            Add(data[diagonal], data[diagonal], causalBuf.Get<T>()[row * 64],
                                64, stripRows, {1, 1, 1, stride, stride, 4});
                        }
                    }
                    if (valid < subWidth) {
                        uint64_t bits[2] = {~uint64_t(0) << (valid % 64), 0};
                        Duplicate(data[valid / 64 * 64], T(-10000.0f), bits, stripRows, 1, stride);
                    }
                    PipeBarrier<PIPE_V>();
                    WideHalfMax(halfStats, data, width, subWidth, scratch);
                    if (!taskDirect) {
                        Cast(max, halfStats, RoundMode::CAST_NONE, stripRows);
                        if (ks != 0) {
                            PipeBarrier<PIPE_V>();
                            Max(max, rowMax[row], max, stripRows);
                            PipeBarrier<PIPE_V>();
                            Sub(alpha[row], rowMax[row], max, stripRows);
                            Adds(rowMax[row], max, 0.0f, stripRows);
                            PipeBarrier<PIPE_V>();
                            Exp(alpha[row], alpha[row], stripRows);
                            Cast(halfStats, max, RoundMode::CAST_RINT, stripRows);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    Brcb(halfBroadcast, halfStats, stripRows / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < subWidth; col += 128)
                        Sub(data[col], data[col], halfBroadcast, Min(128, subWidth - col), stripRows,
                            {1, 1, 0, stride, stride, 1});
                    PipeBarrier<PIPE_V>();
                    if (subWidth == width) {
                        Exp(data, data, count);
                    } else {
                        for (uint32_t col = 0; col < subWidth; col += 128)
                            Exp(data[col], data[col], Min(128, subWidth - col), stripRows, {1, 1, stride, stride});
                        for (uint32_t col = subWidth; col < width; col += 128)
                            Duplicate(data[col], T(0), Min(128, width - col), stripRows, 1, stride);
                    }
                    PipeBarrier<PIPE_V>();
                    if (!taskDirect) {
                        if (rows < stripRows) Duplicate(data[rows * width], T(0), (stripRows - rows) * width);
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(this->probGm[offset], data, count);
                    }
                    PipeBarrier<PIPE_V>();
                    WideHalfSum(denom, data, width, subWidth, scratch);
                    if (taskDirect) {
                        Div(next[row], ones[row], denom, stripRows);
                        PipeBarrier<PIPE_V>();
                        Cast(halfStats, next[row], RoundMode::CAST_RINT, stripRows);
                        PipeBarrier<PIPE_V>();
                        Brcb(halfBroadcast, halfStats, stripRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < subWidth; col += 128)
                            Mul(data[col], data[col], halfBroadcast, Min(128, subWidth - col), stripRows,
                                {1, 1, 0, stride, stride, 1});
                        if (rows < stripRows) {
                            PipeBarrier<PIPE_V>();
                            Duplicate(data[rows * width], T(0), (stripRows - rows) * width);
                        }
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(this->probGm[offset], data, count);
                    }
                    SetFlag<HardEvent::V_MTE2>(event);
                    SetFlag<HardEvent::MTE3_MTE2>(event);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
                if constexpr (!DirectOnly) {
                    if (prevOnline) ConsumeDeepHalfOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
                    if (ks == 0 && prevLive)
                        Finalize(accum, prevRowSum, next, broadcast, ones, prevBh, prevFirst, prevLive);
                    if (!taskDirect && live && ks != 0) {
                        Mul(rowSum, rowSum, alpha, subRows);
                        Brcb(broadcast, alpha, subRows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        Add(rowSum, rowSum, sum, subRows);
                        RowOp<false>(accum, accum, broadcast, outStride, outStride);
                    }
                    prevOnline = !taskDirect;
                    prevActive = live != 0;
                    prevIsFirst = ks == 0;
                }
                pending = true;
            }
            if constexpr (!DirectOnly) {
                prevBh = bh;
                prevFirst = first;
                prevLive = taskDirect ? 0 : live;
            }
        }
        if constexpr (!DirectOnly) {
            if (prevOnline) ConsumeDeepHalfOutput(slot ^ 1, prevActive, prevIsFirst, sub, accum, delta);
            if (prevLive)
                Finalize(accum, rowSum, next, broadcast, ones, prevBh, prevFirst, prevLive);
        }
        if (pending) {
            for (uint32_t strip = 0; strip < strips; ++strip) {
                const auto event = strip == 0 ? EVENT_ID1 : EVENT_ID2;
                WaitFlag<HardEvent::V_MTE2>(event);
                WaitFlag<HardEvent::MTE3_MTE2>(event);
            }
        }
        Sync<HardEvent::MTE3_V>();
    }
};
#endif

#if defined(__DAV_C220_CUBE__)
template <typename T, bool Causal, bool HasMask, bool DirectOnly, bool HalfScore = false, bool Wide = false, bool ScaledWide = false, bool DeepHalf = false>
class AttentionCube : private TileWorkspace<T, Causal, HasMask, DirectOnly, HalfScore, ScaledWide, DeepHalf> {
    static constexpr uint32_t c0 = 32 / sizeof(T);
    static constexpr uint32_t fractal = 16 * c0;
    static constexpr bool LateWait = sizeof(T) == 4 && HasMask && !DirectOnly;
    GlobalTensor<T> q, k, v, out;
    LocalTensor<T> q1[2], p1, k1[2], v1[2], a2, p2, b2K, b2V;
    LocalTensor<float> sAcc, oAcc;
    uint16_t m, n, d, kTile, vTile, pvKTile;
    uint32_t scoreSize, outputSize, qSlot = 1;
    bool pingPongL1, splitV, prefetchV;
    bool kL1Ready[2] = {}, vL1Ready[2] = {};
    bool wideOutputPending[2] = {};
    bool wideProbPending = false;
    int64_t pairKHead = -1, pairVHead = -1;
    uint16_t pairKWidth = 0, pairVWidth = 0;
    int64_t wideKTag[2] = {-1,-1}, wideVTag[2] = {-1,-1};
    uint16_t wideKRows[2] = {}, wideVRows[2] = {};
    bool l0KPending = false, l0VPending = false;
    bool scoreFixPending = false, outputFixPending = false, residentQ, sharedAcc, prefetchK, doubleL0B;
    using TileWorkspace<T, Causal, HasMask, DirectOnly, HalfScore, ScaledWide, DeepHalf>::outStride;

    __aicore__ inline void Pack(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
        uint16_t rows, uint16_t cols, uint16_t rowPad, uint16_t ld) {
        if (rows != rowPad) {
            InitConstValue(dst, {1, uint16_t(rowPad * Align(cols, c0) / c0), 0, T(0)});
            PipeBarrier<PIPE_MTE2>();
        }
        if constexpr (sizeof(T) == 2) {
            if (ld % c0 == c0 / 2 && cols == ld && rows >= 64) {
                // Interleave even and odd NZ rows using an aligned GM row stride.
                const Nd2NzParams even{1, uint16_t((rows + 1) / 2), cols, 0,
                    uint16_t(2 * ld), rowPad, 2, 0};
                const Nd2NzParams odd{1, uint16_t(rows / 2), cols, 0,
                    uint16_t(2 * ld), rowPad, 2, 0};
                DataCopy(dst, src, even);
                DataCopy(dst[c0], src[ld], odd);
                return;
            }
        }
        DataCopy(dst, src, Nd2NzParams{1, rows, cols, 0, ld, rowPad, 1, 0});
    }

    __aicore__ inline void LoadA(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        uint16_t m, uint16_t k, uint16_t srcRows = 0) {
        const LoadData2DParams p{0, uint8_t(k / c0), uint16_t((srcRows ? srcRows : m) / 16), 0, 0, false, 0};
        for (uint32_t i = 0; i < m / 16; ++i) LoadData(dst[i * 16 * k], src[i * fractal], p);
    }

    __aicore__ inline void LoadB(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t size) {
        for (uint32_t i = 0; i < size; i += 128 * fractal) {
            const auto repeat = uint8_t(Min(size - i, 128 * fractal) / fractal);
            LoadData(dst[i], src[i], {0, repeat, 1, 0, 0, false, 0});
        }
    }

    __aicore__ inline void CubeMmad(const LocalTensor<float>& accum, const LocalTensor<T>& a,
        const LocalTensor<T>& b, uint16_t m, uint16_t n, uint16_t k, bool init) {
        MmadParams mm{};
        mm.m = m;
        mm.n = n;
        mm.k = k;
        mm.cmatrixInitVal = init;
        Mmad(accum, a, b, mm);
    }

    template <bool Output>
    __aicore__ inline void Multiply(const LocalTensor<float>& accum, const LocalTensor<T>& a,
        const LocalTensor<T>& b, uint16_t m, uint16_t n, uint16_t k, bool init) {
        Sync<HardEvent::MTE1_M>();
        CubeMmad(accum, a, b, m, n, k, init);
        if (Output && doubleL0B) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            l0VPending = true;
        } else {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            l0KPending = true;
        }
    }

    template <typename U>
    __aicore__ inline void Store(const GlobalTensor<U>& gm, const LocalTensor<float>& accum,
        uint16_t rows, uint16_t n, uint16_t stride, uint16_t srcRows = 0, event_t event = EVENT_ID0) {
        SetFlag<HardEvent::M_FIX>(event);
        WaitFlag<HardEvent::M_FIX>(event);
        constexpr auto conversion = sizeof(U) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        const FixpipeParamsV220 fix{n, rows, srcRows ? srcRows : m, stride, false, conversion, 0, 1, 0, 0, 0};
        Fixpipe<U, float, CFG_ROW_MAJOR>(gm, accum, fix);
    }

    template <bool Output>
    __aicore__ inline void WaitL0() {
        if (Output && doubleL0B) {
            if (l0VPending) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        } else if (l0KPending) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }

    __aicore__ inline bool DirectFloatPreload(const FlashAttentionTilingData& t) {
        return sizeof(T) == 4 && DirectOnly && HasMask && !Causal && (m == 64 || (m == 128 && n == 128))
            && t.seq > 64 && t.seq <= n && n <= 128 && d == t.dim
            && d <= 64 && d % 32 == 0;
    }

    __aicore__ inline bool NarrowPair(const FlashAttentionTilingData& t) {
        return sizeof(T) == 2 && Causal && DirectOnly && !HasMask && !Wide && UseHalfPair(t) && (t.batches * t.heads * (t.qBlocks / 2)) % t.cores == 0 && d == kTile && d == vTile;
    }
    __aicore__ inline void ProduceScore(uint32_t slot, bool reused, bool newTask,
        int64_t offset, uint32_t qs, uint32_t ks, uint32_t kvEnd, const FlashAttentionTilingData& t) {
        if constexpr (Wide || HalfScore) {
            ProduceWideScore(slot, reused, newTask, offset, qs, ks, kvEnd, t);
            return;
        }
        if (reused && !LateWait && !pingPongL1) CrossCoreWaitFlag<2>(6 + slot);
        const uint32_t kSlot = pingPongL1 && d == kTile ? slot : 0;
        const auto kEvent = kSlot ? EVENT_ID2 : EVENT_ID0;
        if (kL1Ready[kSlot]) WaitFlag<HardEvent::MTE1_MTE2>(kEvent);
        if (newTask) {
            qSlot ^= 1;
            for (uint32_t k0 = 0; k0 < d; k0 += kTile) {
                const uint16_t cols = Min(kTile, t.dim - k0);
                if (DirectFloatPreload(t))
                    PackWideFractals(q1[qSlot][m * k0], q[offset + qs * t.dim + k0],
                        Min(m, t.seq - qs), m, cols, t.dim);
                else Pack(q1[qSlot][m * k0], q[offset + qs * t.dim + k0], Min(m, t.seq - qs), cols, m, t.dim);
            }
        }
        const uint16_t valid = Min(n, kvEnd - ks);
        const uint16_t colsN = this->KvWidth(ks, kvEnd, n);
        for (uint32_t k0 = 0; k0 < d; k0 += kTile) {
            if (!prefetchK && k0 != 0) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            const uint16_t cols = Min(kTile, t.dim - k0);
            const uint16_t inner = Min(kTile, d - k0);
            const bool pair = NarrowPair(t);
            if (!pair || pairKHead != offset || pairKWidth < colsN) {
                if (!prefetchK || k0 == 0)
                    Pack(k1[kSlot], k[offset + ks * t.dim + k0], valid, cols, colsN, t.dim);
                if (pair) { pairKHead = offset; pairKWidth = colsN; }
            }
            Sync<HardEvent::MTE2_MTE1>();
            if (prefetchK && k0 == 0)
                Pack(k1[1], k[offset + ks * t.dim + kTile], valid, Min(kTile, t.dim - kTile), colsN, t.dim);
            WaitL0<false>();
            if (!residentQ || newTask) {
                if (DirectFloatPreload(t)) LoadB(a2, q1[qSlot][m * k0], m * inner);
                else LoadA(a2, q1[qSlot][m * k0], m, inner);
            }
            if (pair && pairKWidth != colsN) {
                for (uint32_t dc = 0; dc < inner / c0; ++dc)
                    LoadB(b2K[dc * colsN * c0], k1[kSlot][dc * pairKWidth * c0], colsN * c0);
            } else LoadB(b2K, k1[prefetchK && k0 != 0 ? 1 : kSlot], colsN * inner);
            if (!prefetchK || k0 != 0) SetFlag<HardEvent::MTE1_MTE2>(kEvent);
            if (k0 == 0) {
                if (scoreFixPending) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                if (sharedAcc && outputFixPending) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                    outputFixPending = false;
                }
            }
            Multiply<false>(sAcc, a2, b2K, m, colsN, inner, k0 == 0);
        }
        kL1Ready[kSlot] = true;
        if (reused && (LateWait || pingPongL1)) CrossCoreWaitFlag<2>(6 + slot);
        Store(this->scoreGm[slot * scoreSize], sAcc, m, colsN, colsN);
        CrossCoreSetFlag<2, PIPE_FIX>(slot);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        scoreFixPending = true;
    }

    __aicore__ inline void ProduceWideScore(uint32_t slot, bool reused, bool newTask,
        int64_t offset, uint32_t qs, uint32_t ks, uint32_t kvEnd, const FlashAttentionTilingData& t) {
        if (reused) CrossCoreWaitFlag<2>(6 + slot);
        if (newTask) {
            qSlot ^= 1;
            if constexpr (ScaledWide) {
                const auto source = q[offset + qs * t.dim];
                for (uint32_t depth = 0; depth < d; depth += kTile)
                    PackWideFractals(q1[qSlot][m * depth], source[depth],
                        Min(m, t.seq - qs), m, Min(kTile, d - depth), d);
            } else if constexpr (HalfScore) {
                Pack(q1[qSlot], q[offset + qs * t.dim], Min(m, t.seq - qs), d, m, t.dim);
            } else {
                for (uint32_t depth = 0; depth < d; depth += kTile)
                    PackWideFractals(q1[qSlot][m * depth], q[offset + qs * t.dim + depth],
                        Min(m, t.seq - qs), m, Min(kTile, d - depth), t.dim);
            }
        }
        const uint32_t width = this->KvWidth(ks, kvEnd, n);
        const uint32_t valid = Min(n, kvEnd - ks);
        if constexpr (ScaledWide) {
            for (uint32_t col = 0; col < width; col += 256) {
                const uint32_t buffer = col / 256;
                const auto event = buffer ? EVENT_ID2 : EVENT_ID0;
                const uint16_t cols = Min(256, width - col);
                if (kL1Ready[buffer]) WaitFlag<HardEvent::MTE1_MTE2>(event);
                Pack(k1[buffer], k[offset + (ks + col) * t.dim], Min(cols, valid - col), d, cols, t.dim);
                SetFlag<HardEvent::MTE2_MTE1>(event);
            }
        }
        for (uint32_t col = 0; col < width; col += 256) {
            const uint32_t buffer = ScaledWide ? col / 256 : 0;
            const auto event = buffer ? EVENT_ID2 : EVENT_ID0;
            const uint16_t cols = Min(256, width - col);
            if constexpr (ScaledWide) {
                WaitFlag<HardEvent::MTE2_MTE1>(event);
            } else {
                if (kL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                Pack(k1[0], k[offset + (ks + col) * t.dim], Min(cols, valid - col), d, cols, t.dim);
                Sync<HardEvent::MTE2_MTE1>();
            }
            for (uint32_t depth = 0; depth < d; depth += kTile) {
                const uint16_t inner = Min(kTile, d - depth);
                WaitL0<false>();
                if (d != kTile || col == 0) {
                    if constexpr (HalfScore && !ScaledWide) LoadA(a2, q1[qSlot][m * depth], m, inner);
                    else LoadB(a2, q1[qSlot][m * depth], m * inner);
                }
                LoadB(b2K, k1[buffer][cols * depth], cols * inner);
                if (depth + inner == d) SetFlag<HardEvent::MTE1_MTE2>(event);
                if (depth == 0) {
                    if (scoreFixPending) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    if (sharedAcc && outputFixPending) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                        outputFixPending = false;
                    }
                }
                Multiply<false>(sAcc, a2, b2K, m, cols, inner, depth == 0);
            }
            kL1Ready[buffer] = true;
            if constexpr (ScaledWide && Causal) {
                if (qs < EarlyScoreWidth(t))
                    Store(this->earlyScoreGm[slot * m * EarlyScoreWidth(t) + col], sAcc, m, cols, width);
                else Store(this->scoreGm[slot * scoreSize + col], sAcc, m, cols, width);
            } else {
                Store(this->scoreGm[slot * scoreSize + col], sAcc, m, cols, width);
            }
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            scoreFixPending = true;
        }
        CrossCoreSetFlag<2, PIPE_FIX>(slot);
    }

    __aicore__ inline void PrefetchV(uint32_t slot, int64_t offset, uint32_t ks, uint32_t kvEnd,
        const FlashAttentionTilingData& t) {
        const uint32_t buffer = splitV ? 0 : slot;
        const auto event = buffer ? EVENT_ID3 : EVENT_ID1;
        if (vL1Ready[buffer]) WaitFlag<HardEvent::MTE1_MTE2>(event);
        const uint16_t valid = Min(n, kvEnd - ks);
        const uint16_t rowsK = this->KvWidth(ks, kvEnd, n);
        Pack(v1[buffer], v[offset + ks * t.dim], valid, Min(vTile, t.dim), rowsK, t.dim);
    }

    __aicore__ inline void PackFloatV(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
        uint16_t rows, uint16_t cols, uint16_t inner, uint16_t width, uint16_t ld) {
        if (rows != inner || cols != width) {
            InitConstValue(dst, {1, uint16_t(inner * width / c0), 0, T(0)});
            PipeBarrier<PIPE_MTE2>();
        }
        const uint16_t full = rows / 16;
        if (full) {
            const Nd2NzParams p{full, 16, cols, uint16_t(16 * ld), ld, 16, 1, uint16_t(16 * width)};
            DataCopy(dst, src, p);
        }
        if (rows % 16) {
            const Nd2NzParams p{1, uint16_t(rows % 16), cols, 0, ld, 16, 1, 0};
            DataCopy(dst[full * 16 * width], src[full * 16 * ld], p);
        }
    }

    // Stage one complete K block and one complete V block in separate L1
    // regions. The V copy can run while MTE1 and Cube consume the next K block.
    template <bool AlternateKv = false>
    __aicore__ inline void StageSplitFloatScore(int64_t offset, uint32_t qs, uint32_t ks,
        uint32_t end, bool newTask, const FlashAttentionTilingData& t, bool reload = true) {
        if (kL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (newTask) {
            for (uint32_t k0 = 0; k0 < d; k0 += 32)
                PackFloatV(q1[0][m * k0], q[offset + qs * t.dim + k0], Min(m, t.seq - qs),
                    Min(32, t.dim - k0), m, 32, t.dim);
        }
        const uint16_t width = this->KvWidth(ks, end, n);
        if constexpr (AlternateKv) {
            if (reload) {
                const uint16_t valid = Causal && ks == 0 ? n : Min(n, end - ks);
                const uint16_t padded = Causal && ks == 0 ? n : width;
                Pack(k1[0], k[offset + ks * d], valid, d, padded, d);
            }
        } else {
            if (t.dim != d) {
                InitConstValue(k1[0][width * t.dim], {1, uint16_t(width * (d - t.dim) / c0), 0, T(0)});
                PipeBarrier<PIPE_MTE2>();
            }
            Pack(k1[0], k[offset + ks * t.dim], Min(n, end - ks), t.dim, width, t.dim);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

    template <bool Large, bool AlternateKv = false>
    __aicore__ inline void StageSplitFloatValue(int64_t offset, uint32_t ks, uint32_t end,
        const FlashAttentionTilingData& t, bool reload = true) {
        if (vL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        const uint16_t width = this->KvWidth(ks, end, n);
        const auto input = v[offset + ks * t.dim];
        if constexpr (AlternateKv) {
            if (reload) {
                const uint16_t valid = Causal && ks == 0 ? n : Min(n, end - ks);
                const uint16_t padded = Causal && ks == 0 ? n : width;
                PackFloatV(v1[0], input, valid, d, padded, d, d);
            }
        } else if constexpr (Large) {
            PackFloatV(v1[0], input, Min(n, end - ks), 128, width, 128, t.dim);
            PackFloatV(v1[0][width * 128], input[128], Min(n, end - ks),
                t.dim - 128, width, d - 128, t.dim);
        } else {
            PackFloatV(v1[0], input, Min(n, end - ks), t.dim, width, d, t.dim);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    }

    template <uint16_t Inner>
    __aicore__ inline void LoadSplitFloatV(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        uint32_t k0, uint16_t cols) {
        const LoadData2dTransposeParams p{0, uint8_t(cols / 16), 1, 0, uint16_t(cols / 16 - 1)};
        for (uint32_t r = 0; r < Inner; r += 16)
            LoadDataWithTranspose(dst[r * cols], src[(k0 + r) * cols], p);
    }

    template <bool Output, bool Large, bool AlternateKv = false>
    __aicore__ inline void SplitFloatMultiply(uint32_t slot, bool reused,
        int64_t offset, uint32_t qs, uint32_t width, uint32_t end, const FlashAttentionTilingData& t,
        uint32_t ks = 0) {
        constexpr uint16_t rows = 64, inner = Output && !Large ? 64 : 32;
        constexpr uint32_t parts = Output && Large ? 2 : 1;
        const uint16_t depth = Output ? width : d;
        uint32_t firstWidth = width;
        if constexpr (AlternateKv && Causal && HasMask) firstWidth = FloatCausalSubWidth(t, qs, ks, width);
        if constexpr (Output) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadSplitFloatV<inner>(b2K, v1[0], 0, Large ? 128 : d);
            CrossCoreWaitFlag<2>(2 + slot);
            const auto prob = this->probGm[slot * scoreSize];
            for (uint32_t k0 = 0; k0 < depth; k0 += inner) {
                if constexpr (AlternateKv && Causal && HasMask) {
                    if (firstWidth < width) {
                        if (k0 < firstWidth) PackRowFractals(p1[m * k0], prob[k0], rows, inner, firstWidth);
                        PackRowFractals(p1[m * k0 + rows * inner], prob[rows * width + k0], rows, inner, width);
                    } else PackRowFractals(p1[m * k0], prob[k0], m, inner, width);
                } else PackRowFractals(p1[m * k0], prob[k0], m, inner, width);
                SetFlag<HardEvent::MTE2_MTE1>(WideProbEvent(k0 / inner));
            }
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }
        for (uint32_t part = 0; part < parts; ++part) {
            const uint32_t col = part * 128;
            const uint16_t cols = Output ? (Large ? Min(128, d - col) : d) : width;
            for (uint32_t k0 = 0; k0 < depth; k0 += inner) {
                const auto bank = (k0 / inner) & 1;
                const auto event = bank ? EVENT_ID1 : EVENT_ID0;
                const auto b = b2K[bank * 8192];
                const auto a = a2[bank * 8192];
                if constexpr (Output) {
                    if (k0 != 0 || part != 0) {
                        WaitFlag<HardEvent::M_MTE1>(event);
                        LoadSplitFloatV<inner>(b, v1[0][width * col], k0, cols);
                    }
                    if (part == 0) WaitFlag<HardEvent::MTE2_MTE1>(WideProbEvent(k0 / inner));
                    LoadB(a, p1[m * k0], m * inner);
                } else {
                    WaitFlag<HardEvent::M_MTE1>(event);
                    if constexpr (AlternateKv && Causal) {
                        if (ks == 0 && cols < n) {
                            for (uint32_t c = 0; c < inner; c += c0)
                                LoadB(b[c * cols], k1[0][(k0 + c) * n], cols * c0);
                        } else LoadB(b, k1[0][k0 * cols], cols * inner);
                    } else LoadB(b, k1[0][k0 * cols], cols * inner);
                    LoadB(a, q1[0][m * k0], m * inner);
                }
                const bool last = k0 + inner == depth;
                if (last && part + 1 == parts) {
                    if constexpr (Output) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    else SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
                Sync<HardEvent::MTE1_M>();
                for (uint32_t h = 0; h < 2; ++h) {
                    const auto acc = sAcc[Large ? (2 * part + h) * 8192 : h * 16384];
                    const auto fixEvent = part == 0 ? (h ? EVENT_ID1 : EVENT_ID0) : (h ? EVENT_ID3 : EVENT_ID2);
                    uint32_t liveDepth = depth;
                    if constexpr (Output && AlternateKv && Causal && HasMask) {
                        if (h == 0) liveDepth = firstWidth;
                        if (k0 >= liveDepth) continue;
                    }
                    if (k0 == 0) WaitFlag<HardEvent::FIX_M>(fixEvent);
                    CubeMmad(acc, a[h * rows * inner], b, rows, cols, inner, k0 == 0);
                    if (k0 + inner != liveDepth) continue;
                    if (h == 1) SetFlag<HardEvent::M_MTE1>(event);
                    if (h == 0 && part == 0 && reused) CrossCoreWaitFlag<2>((Output ? 8 : 6) + slot);
                    if constexpr (Output) {
                        if (this->DirectTaskOutput(end, t)) {
                            const uint32_t first = qs + h * rows;
                            if (first < t.seq) Store(out[offset + first * d + col], acc,
                                Min(rows, t.seq - first), cols, d, rows, fixEvent);
                        } else {
                            Store(this->outputGm[slot * outputSize + h * rows * d + col],
                                acc, rows, cols, d, rows, fixEvent);
                        }
                    } else {
                        const uint16_t storedCols = h == 0 ? firstWidth : cols;
                        Store(this->scoreGm[slot * scoreSize + h * rows * cols], acc, rows, storedCols, storedCols, rows, fixEvent);
                    }
                    SetFlag<HardEvent::FIX_M>(fixEvent);
                }
                if (!last) SetFlag<HardEvent::M_MTE1>(event);
            }
        }
        if constexpr (Output) vL1Ready[0] = true;
        else kL1Ready[0] = true;
        CrossCoreSetFlag<2, PIPE_FIX>((Output ? 4 : 0) + slot);
    }

    template <bool Large = false, bool AlternateKv = false>
    __aicore__ inline void RunSplitFloat(const FlashAttentionTilingData& t, uint32_t core) {
        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        const uint32_t begin = AlternateKv ? FloatKvTaskBoundary<Causal>(core, heads, t) : 0;
        const uint32_t endTask = AlternateKv ? FloatKvTaskBoundary<Causal>(core + 1, heads, t) : tasks - core;
        if (begin == endTask) return;
        const uint32_t qSize = m * d, kvSize = n * d;
        q1[0] = LocalTensor<T>(TPosition::A1, 0, qSize);
        p1 = LocalTensor<T>(TPosition::A1, qSize * sizeof(T), scoreSize);
        const uint32_t base = qSize + scoreSize;
        k1[0] = LocalTensor<T>(TPosition::B1, base * sizeof(T), kvSize);
        v1[0] = LocalTensor<T>(TPosition::B1, (base + kvSize) * sizeof(T), kvSize);
        a2 = LocalTensor<T>(TPosition::A2, 0, 16384);
        b2K = LocalTensor<T>(TPosition::B2, 0, 16384);
        sAcc = LocalTensor<float>(TPosition::CO1, 0, 32768);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        if constexpr (Large) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID2);
            SetFlag<HardEvent::FIX_M>(EVENT_ID3);
        }

        const int64_t headSize = int64_t(t.seq) * t.dim;
        const uint32_t stride = AlternateKv ? 1 : t.cores;
        const uint32_t initialTask = AlternateKv ? FloatKvTask(begin, heads, t) : core;
        uint32_t step = 0;
        uint32_t qs = this->QStart(initialTask, heads, t), end = this->KvEnd(qs, t);
        int64_t offset = (initialTask % heads) * headSize;
        int64_t prevVOffset = -1;
        uint32_t prevVKs = 0;
        const uint32_t firstKs = AlternateKv && ReverseFloatKv<Causal>(qs, end, t) ? n : 0;
        StageSplitFloatScore<AlternateKv>(offset, qs, firstKs, end, true, t);
        SplitFloatMultiply<false, Large, AlternateKv>(0, false, offset, qs,
            this->KvWidth(firstKs, end, n), end, t, firstKs);
        bool reverse = false;
        for (uint32_t wave = begin; wave < endTask; wave += stride, reverse = !reverse) {
            uint32_t nextQs = qs, nextEnd = end;
            int64_t nextOffset = offset;
            const bool reverseKv = AlternateKv && ReverseFloatKv<Causal>(qs, end, t);
            for (uint32_t pos = 0; pos < end; pos += n, ++step) {
                const uint32_t ks = reverseKv ? n - pos : pos;
                const bool newTask = pos + n >= end;
                const bool next = !newTask || wave + stride < endTask;
                uint32_t nextKs = newTask ? 0 : (reverseKv ? 0 : ks + n);
                if (next) {
                    if (newTask) {
                        const auto task = AlternateKv ? FloatKvTask(wave + stride, heads, t)
                            : this->TaskIndex(wave + stride, core, !reverse, tasks, t.cores);
                        nextQs = this->QStart(task, heads, t);
                        nextEnd = this->KvEnd(nextQs, t);
                        nextOffset = (task % heads) * headSize;
                        if constexpr (AlternateKv) nextKs = ReverseFloatKv<Causal>(nextQs, nextEnd, t) ? n : 0;
                    }
                    StageSplitFloatScore<AlternateKv>(nextOffset, nextQs, nextKs, nextEnd, newTask, t,
                        nextOffset != offset || nextKs != ks);
                }
                StageSplitFloatValue<Large, AlternateKv>(offset, ks, end, t,
                    offset != prevVOffset || ks != prevVKs);
                if constexpr (AlternateKv) {
                    prevVOffset = offset;
                    prevVKs = ks;
                }
                const uint32_t slot = step & 1;
                if (next) {
                    SplitFloatMultiply<false, Large, AlternateKv>(slot ^ 1, step != 0,
                        nextOffset, nextQs, this->KvWidth(nextKs, nextEnd, n), nextEnd, t, nextKs);
                }
                SplitFloatMultiply<true, Large, AlternateKv>(slot, step >= 2,
                    offset, qs, this->KvWidth(ks, end, n), end, t, ks);
            }
            qs = nextQs;
            end = nextEnd;
            offset = nextOffset;
        }
        for (uint32_t tail = step - Min(2, step); tail < step; ++tail) {
            CrossCoreWaitFlag<2>(6 + (tail & 1));
            CrossCoreWaitFlag<2>(8 + (tail & 1));
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        if constexpr (Large) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
        }
    }

    struct StepDesc {
        int64_t offset;
        uint32_t qs, ks, end;
        bool newTask, valid;
        bool reuseKv = false, rightFirst = false;
    };

    template <bool ReuseKv>
    __aicore__ inline void StageStreamFloatScore(const StepDesc& step, const FlashAttentionTilingData& t) {
        if (kL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (step.newTask) {
            for (uint32_t k0 = 0; k0 < d; k0 += 32)
                PackFloatV(q1[0][m * k0], q[step.offset + step.qs * t.dim + k0],
                    Min(m, t.seq - step.qs), Min(32, t.dim - k0), m, 32, t.dim);
        }
        if (!ReuseKv || !step.reuseKv) {
            const uint32_t end = ReuseKv ? t.seq : step.end;
            const uint16_t width = this->KvWidth(step.ks, end, n);
            Pack(k1[0], k[step.offset + step.ks * t.dim], Min(n, end - step.ks), 128, width, t.dim);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

    template <bool ReuseKv>
    __aicore__ inline void StageStreamFloatValue(const StepDesc& step, const FlashAttentionTilingData& t) {
        if (vL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (!ReuseKv || !step.reuseKv) {
            const uint32_t end = ReuseKv ? t.seq : step.end;
            const uint16_t width = this->KvWidth(step.ks, end, n);
            PackFloatV(v1[0], v[step.offset + step.ks * t.dim], Min(n, end - step.ks), 128, width, 128, t.dim);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    }

    template <bool ReuseKv>
    __aicore__ inline StepDesc NextStreamFloatStep(const StepDesc& cur, uint32_t& wave,
        bool& reverse, uint32_t core, uint32_t heads, uint32_t tasks, uint32_t endTask,
        const FlashAttentionTilingData& t) {
        if (!cur.valid) return cur;
        if constexpr (ReuseKv) {
            if (cur.end > n && ReverseFloatKv<true>(cur.qs, cur.end, t)) {
                if (cur.ks != 0) return {cur.offset, cur.qs, 0, cur.end, false, true};
            } else if (cur.ks + n < cur.end) {
                return {cur.offset, cur.qs, cur.ks + n, cur.end, false, true};
            }
            if (++wave >= endTask) return {0, 0, 0, 0, false, false};
            const uint32_t task = FloatKvTask(wave, heads, t);
            const uint32_t qs = this->QStart(task, heads, t), end = this->KvEnd(qs, t);
            const uint32_t ks = ReverseFloatKv<true>(qs, end, t) ? n : 0;
            const int64_t offset = (task % heads) * int64_t(t.seq) * t.dim;
            const bool reuse = offset == cur.offset && ks == cur.ks;
            return {offset, qs, ks, end, true, true, reuse, reuse && !cur.rightFirst};
        } else {
            if (cur.ks + n < cur.end)
                return {cur.offset, cur.qs, cur.ks + n, cur.end, false, true};
            wave += t.cores;
            reverse = !reverse;
            if (wave + core >= tasks) return {0, 0, 0, 0, false, false};
            const auto task = this->TaskIndex(wave, core, reverse, tasks, t.cores);
            const auto qs = this->QStart(task, heads, t);
            return {(task % heads) * int64_t(t.seq) * t.dim, qs, 0, this->KvEnd(qs, t), true, true};
        }
    }

    template <bool Output, bool ReuseKv>
    __aicore__ inline void StreamFloatMultiply(uint32_t slot, bool reused,
        const StepDesc& desc, const FlashAttentionTilingData& t, const StepDesc& prefetch) {
        const auto offset = desc.offset;
        const auto qs = desc.qs, end = desc.end, ks = desc.ks;
        const auto width = this->KvWidth(ks, end, n);
        constexpr uint16_t rows = 64, inner = Output ? 64 : 32;
        constexpr uint32_t parts = Output ? 2 : 1;
        const uint16_t depth = Output ? width : d;
        const bool rightFirst = ReuseKv && desc.rightFirst;
        const uint16_t firstDepth = rightFirst ? d - 128 : 128;
        const uint32_t copyEnd = ReuseKv ? t.seq : end;
        const uint16_t packedWidth = this->KvWidth(ks, copyEnd, n);
        if constexpr (Output) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadSplitFloatV<inner>(b2K, v1[0], 0, firstDepth);
            CrossCoreWaitFlag<2>(2 + slot);
            const auto prob = this->probGm[slot * scoreSize];
            for (uint32_t k0 = 0; k0 < depth; k0 += inner) {
                PackRowFractals(p1[m * k0], prob[k0], m, inner, width);
                SetFlag<HardEvent::MTE2_MTE1>(WideProbEvent(k0 / inner));
            }
            if (prefetch.valid) StageStreamFloatScore<ReuseKv>(prefetch, t);
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }
        for (uint32_t part = 0; part < parts; ++part) {
            const uint32_t col = (rightFirst ? 1 - part : part) * 128;
            if constexpr (Output) {
                if (part == 1) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            }
            const uint16_t cols = Output ? Min(128, d - col) : width;
            for (uint32_t k0 = 0; k0 < depth; k0 += inner) {
                const auto bank = (k0 / inner) & 1;
                const auto event = bank ? EVENT_ID1 : EVENT_ID0;
                const auto b = b2K[bank * 8192];
                const auto a = a2[bank * 8192];
                if constexpr (Output) {
                    if (k0 != 0 || part != 0) {
                        WaitFlag<HardEvent::M_MTE1>(event);
                        LoadSplitFloatV<inner>(b, v1[0], k0, cols);
                    }
                    if (part == 0) WaitFlag<HardEvent::MTE2_MTE1>(WideProbEvent(k0 / inner));
                    LoadB(a, p1[m * k0], m * inner);
                } else {
                    WaitFlag<HardEvent::M_MTE1>(event);
                    if (k0 == firstDepth) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    const uint32_t packedK = k0 < firstDepth ? k0 : k0 - firstDepth;
                    const uint32_t qCol = rightFirst ? (k0 < firstDepth ? k0 + 128 : packedK) : k0;
                    if constexpr (ReuseKv) {
                        if (packedWidth != cols) {
                            for (uint32_t c = 0; c < inner; c += c0)
                                LoadB(b[c * cols], k1[0][(packedK + c) * packedWidth], cols * c0);
                        } else LoadB(b, k1[0][packedK * cols], cols * inner);
                    } else LoadB(b, k1[0][packedK * cols], cols * inner);
                    LoadB(a, q1[0][m * qCol], m * inner);
                }
                const bool last = k0 + inner == depth;
                if constexpr (!Output) {
                    if (k0 + inner == firstDepth) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                        const uint32_t secondCol = rightFirst ? 0 : 128;
                        Pack(k1[0], k[offset + ks * t.dim + secondCol], Min(n, copyEnd - ks),
                            d - firstDepth, packedWidth, t.dim);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    }
                }
                if constexpr (Output) {
                    if (last && part == 0) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        const uint32_t secondCol = rightFirst ? 0 : 128;
                        PackFloatV(v1[0], v[offset + ks * t.dim + secondCol], Min(n, copyEnd - ks),
                            d - firstDepth, packedWidth, d - firstDepth, t.dim);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    }
                }
                if (last && part + 1 == parts) {
                    if constexpr (Output) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    else SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
                Sync<HardEvent::MTE1_M>();
                for (uint32_t h = 0; h < 2; ++h) {
                    const auto acc = sAcc[Output ? (2 * part + h) * 8192 : h * 16384];
                    const auto fixEvent = part == 0 ? (h ? EVENT_ID1 : EVENT_ID0) : (h ? EVENT_ID3 : EVENT_ID2);
                    if (k0 == 0) {
                        if constexpr (!Output) {
                            if (h == 0) {
                                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                            } else {
                                WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
                                WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
                            }
                        } else WaitFlag<HardEvent::FIX_M>(fixEvent);
                    }
                    CubeMmad(acc, a[h * rows * inner], b, rows, cols, inner, k0 == 0);
                    if (!last) continue;
                    if (h == 1) SetFlag<HardEvent::M_MTE1>(event);
                    if (h == 0 && part == 0 && reused) CrossCoreWaitFlag<2>((Output ? 8 : 6) + slot);
                    if constexpr (Output) {
                        if (this->DirectTaskOutput(end, t)) {
                            const uint32_t first = qs + h * rows;
                            if (first < t.seq) Store(out[offset + first * d + col], acc,
                                Min(rows, t.seq - first), cols, d, rows, fixEvent);
                        } else {
                            Store(this->outputGm[slot * outputSize + h * rows * d + col],
                                acc, rows, cols, d, rows, fixEvent);
                        }
                    } else {
                        Store(this->scoreGm[slot * scoreSize + h * rows * cols], acc, rows, cols, cols, rows, fixEvent);
                    }
                    if constexpr (!Output) {
                        if (h == 0) {
                            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                        } else {
                            SetFlag<HardEvent::FIX_M>(EVENT_ID2);
                            SetFlag<HardEvent::FIX_M>(EVENT_ID3);
                        }
                    } else SetFlag<HardEvent::FIX_M>(fixEvent);
                }
                if (!last) SetFlag<HardEvent::M_MTE1>(event);
            }
        }
        if constexpr (Output) vL1Ready[0] = true;
        else kL1Ready[0] = true;
        CrossCoreSetFlag<2, PIPE_FIX>((Output ? 4 : 0) + slot);
    }

    template <bool ReuseKv = false>
    __aicore__ inline void RunStreamFloat(const FlashAttentionTilingData& t, uint32_t core) {
        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        const uint32_t begin = ReuseKv ? FloatKvTaskBoundary<true>(core, heads, t) : 0;
        const uint32_t endTask = ReuseKv ? FloatKvTaskBoundary<true>(core + 1, heads, t) : tasks - core;
        if (begin == endTask) return;
        const uint32_t qSize = m * d, kvSize = n * 128;
        q1[0] = LocalTensor<T>(TPosition::A1, 0, qSize);
        p1 = LocalTensor<T>(TPosition::A1, qSize * sizeof(T), scoreSize);
        const uint32_t base = qSize + scoreSize;
        k1[0] = LocalTensor<T>(TPosition::B1, base * sizeof(T), kvSize);
        v1[0] = LocalTensor<T>(TPosition::B1, (base + kvSize) * sizeof(T), kvSize);
        a2 = LocalTensor<T>(TPosition::A2, 0, 16384);
        b2K = LocalTensor<T>(TPosition::B2, 0, 16384);
        sAcc = LocalTensor<float>(TPosition::CO1, 0, 32768);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID2);
        SetFlag<HardEvent::FIX_M>(EVENT_ID3);

        const uint32_t task = ReuseKv ? FloatKvTask(begin, heads, t) : core;
        const auto qs = this->QStart(task, heads, t), end = this->KvEnd(qs, t);
        const uint32_t firstKs = ReuseKv && ReverseFloatKv<true>(qs, end, t) ? n : 0;
        const StepDesc empty{0, 0, 0, 0, false, false};
        StepDesc cur{(task % heads) * int64_t(t.seq) * t.dim, qs, firstKs, end, true, true};
        uint32_t wave = begin, step = 0;
        bool reverse = false;
        StepDesc nxt = NextStreamFloatStep<ReuseKv>(cur, wave, reverse, core, heads, tasks, endTask, t);
        StageStreamFloatScore<ReuseKv>(cur, t);
        StreamFloatMultiply<false, ReuseKv>(0, false, cur, t, empty);
        if (nxt.valid) StageStreamFloatScore<ReuseKv>(nxt, t);
        for (; cur.valid; ++step) {
            const auto nxt2 = NextStreamFloatStep<ReuseKv>(nxt, wave, reverse, core, heads, tasks, endTask, t);
            StageStreamFloatValue<ReuseKv>(cur, t);
            const uint32_t slot = step & 1;
            if (nxt.valid) {
                StreamFloatMultiply<false, ReuseKv>(slot ^ 1, step != 0, nxt, t, empty);
            }
            StreamFloatMultiply<true, ReuseKv>(slot, step >= 2, cur, t, nxt2);
            cur = nxt;
            nxt = nxt2;
        }
        for (uint32_t tail = step - Min(2, step); tail < step; ++tail) {
            CrossCoreWaitFlag<2>(6 + (tail & 1));
            CrossCoreWaitFlag<2>(8 + (tail & 1));
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
    }

    __aicore__ inline StepDesc NextHalfStep(const StepDesc& cur, uint32_t& wave, bool& reverse,
        uint32_t core, uint32_t heads, uint32_t tasks, uint32_t endTask, bool pair,
        const FlashAttentionTilingData& t) {
        if (!cur.valid) return cur;
        if (cur.ks + n < cur.end) return {cur.offset, cur.qs, cur.ks + n, cur.end, false, true};
        wave += pair ? 1 : t.cores;
        reverse = !reverse;
        if (wave >= endTask) return {0, 0, 0, 0, false, false};
        const uint32_t task = pair ? HalfPairTask(wave, heads, t) : this->TaskIndex(wave, core, reverse, tasks, t.cores);
        const uint32_t qs = this->QStart(task, heads, t);
        return {(task % heads) * int64_t(t.seq) * t.dim, qs, 0, this->KvEnd(qs, t), true, true};
    }

    __aicore__ inline void StageDeepHalfScore(int64_t offset, uint32_t qs, uint32_t ks,
        uint32_t end, bool newTask, const FlashAttentionTilingData& t) {
        if (newTask) {
            qSlot ^= 1;
            const auto src = q[offset + qs * d];
            for (uint32_t k0 = 0; k0 < d; k0 += 64)
                PackWideFractals(q1[qSlot][m * k0], src[k0], Min(m, t.seq - qs), m, Min(64, d - k0), d);
        }
        if (kL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        const uint16_t width = this->KvWidth(ks, end, n);
        Pack(k1[0], k[offset + ks * d], Min(n, end - ks), d, width, d);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

    template <bool Large>
    __aicore__ inline void StageDeepHalfValue(int64_t offset, uint32_t ks, uint32_t end,
        const FlashAttentionTilingData& t) {
        if (vL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        const uint16_t width = this->KvWidth(ks, end, n);
        for (uint32_t col = 0; col < d; col += 128)
            PackWideFractals(v1[0][width * col], v[offset + ks * d + col], Min(n, end - ks), width, Min(128, d - col), d);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    }

    template <uint16_t Inner>
    __aicore__ inline void LoadDeepHalfV(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        uint32_t k0, uint16_t cols, uint16_t inner) {
        LoadData(dst, src[k0 * cols], {0, uint8_t(inner * cols / fractal), 1, 0, 0, true, 0});
    }

    template <bool Output, bool Large>
    __aicore__ inline void DeepHalfMultiply(uint32_t slot, bool reused,
        int64_t offset, uint32_t qs, uint32_t width, uint32_t end, const FlashAttentionTilingData& t, const StepDesc& prefetch) {
        constexpr uint16_t rows = 64, tile = Output ? 128 : 64;
        constexpr uint32_t parts = Output && Large ? 2 : 1;
        const uint16_t depth = Output ? width : d;
        if constexpr (Output) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadDeepHalfV<tile>(b2K, v1[0], 0, 128, Min(tile, width));
            CrossCoreWaitFlag<2>(2 + slot);
            const auto prob = this->probGm[slot * scoreSize];
            for (uint32_t k0 = 0; k0 < depth; k0 += tile) {
                PackRowFractals(p1[m * k0], prob[k0], m, Min(tile, depth - k0), width);
                SetFlag<HardEvent::MTE2_MTE1>(WideProbEvent(k0 / tile));
            }
            if (prefetch.valid) StageDeepHalfScore(prefetch.offset, prefetch.qs, prefetch.ks, prefetch.end, prefetch.newTask, t);
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }
        for (uint32_t part = 0; part < parts; ++part) {
            const uint32_t col = part * 128;
            const uint16_t cols = Output ? (Large ? Min(128, d - col) : d) : width;
            for (uint32_t k0 = 0; k0 < depth; k0 += tile) {
                const uint16_t inner = Min(tile, depth - k0);
                const auto bank = (k0 / tile) & 1;
                const auto event = bank ? EVENT_ID1 : EVENT_ID0;
                const auto b = b2K[bank * 16384];
                const auto a = a2[bank * 16384];
                if constexpr (Output) {
                    if (k0 != 0 || part != 0) {
                        WaitFlag<HardEvent::M_MTE1>(event);
                        LoadDeepHalfV<tile>(b, v1[0][width * col], k0, cols, inner);
                    }
                    if (part == 0) WaitFlag<HardEvent::MTE2_MTE1>(WideProbEvent(k0 / tile));
                    LoadB(a, p1[m * k0], m * inner);
                } else {
                    WaitFlag<HardEvent::M_MTE1>(event);
                    LoadB(b, k1[0][k0 * cols], cols * inner);
                    LoadB(a, q1[qSlot][m * k0], m * inner);
                }
                const bool last = k0 + inner == depth;
                if (last && part + 1 == parts) {
                    if constexpr (Output) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    else SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
                Sync<HardEvent::MTE1_M>();
                for (uint32_t h = 0; h < 2; ++h) {
                    const auto acc = sAcc[Output ? (2 * part + h) * 8192 : h * 16384];
                    const auto fixEvent = Output
                        ? (part == 0 ? (h ? EVENT_ID1 : EVENT_ID0) : (h ? EVENT_ID3 : EVENT_ID2))
                        : (h ? EVENT_ID2 : EVENT_ID0);
                    const auto pairedEvent = h ? EVENT_ID3 : EVENT_ID1;
                    if (k0 == 0) {
                        WaitFlag<HardEvent::FIX_M>(fixEvent);
                        // Each QK half spans both L0C regions used by the corresponding PV part.
                        if constexpr (!Output && Large) WaitFlag<HardEvent::FIX_M>(pairedEvent);
                    }
                    CubeMmad(acc, a[h * rows * inner], b, rows, cols, inner, k0 == 0);
                    if (!last) continue;
                    if (h == 1) SetFlag<HardEvent::M_MTE1>(event);
                    if (h == 0 && part == 0) {
                        if constexpr (Output) {
                            if (wideOutputPending[slot]) CrossCoreWaitFlag<2>(8 + slot);
                            wideOutputPending[slot] = !this->DirectTaskOutput(end, t);
                        } else if (reused) CrossCoreWaitFlag<2>(6 + slot);
                    }
                    if constexpr (Output) {
                        if (this->DirectTaskOutput(end, t)) {
                            const uint32_t first = qs + h * rows;
                            if (first < t.seq) Store(out[offset + first * d + col], acc,
                                Min(rows, t.seq - first), cols, d, rows, fixEvent);
                        } else {
                            Store(this->outputGm[slot * outputSize + h * rows * d + col],
                                acc, rows, cols, d, rows, fixEvent);
                        }
                    } else {
                        if constexpr (Causal) {
                            if (qs < EarlyScoreWidth(t)) Store(this->earlyScoreGm[slot * m * EarlyScoreWidth(t) + h * rows * cols], acc, rows, cols, cols, rows, fixEvent);
                            else Store(this->scoreGm[slot * scoreSize + h * rows * cols], acc, rows, cols, cols, rows, fixEvent);
                        } else Store(this->scoreGm[slot * scoreSize + h * rows * cols], acc, rows, cols, cols, rows, fixEvent);
                    }
                    SetFlag<HardEvent::FIX_M>(fixEvent);
                    if constexpr (!Output && Large) SetFlag<HardEvent::FIX_M>(pairedEvent);
                }
                if (!last) SetFlag<HardEvent::M_MTE1>(event);
            }
        }
        if constexpr (Output) vL1Ready[0] = true;
        else kL1Ready[0] = true;
        if (!Output || !this->DirectTaskOutput(end, t)) CrossCoreSetFlag<2, PIPE_FIX>((Output ? 4 : 0) + slot);
    }

    template <bool Large = false>
    __aicore__ inline void RunDeepHalfSplit(const FlashAttentionTilingData& t, uint32_t core) {
        const uint32_t qSize = m * d, kvSize = n * d;
        q1[0] = LocalTensor<T>(TPosition::A1, 0, qSize);
        q1[1] = LocalTensor<T>(TPosition::A1, qSize * sizeof(T), qSize);
        p1 = LocalTensor<T>(TPosition::A1, 2 * qSize * sizeof(T), scoreSize);
        const uint32_t base = 2 * qSize + scoreSize;
        k1[0] = LocalTensor<T>(TPosition::B1, base * sizeof(T), kvSize);
        v1[0] = LocalTensor<T>(TPosition::B1, (base + kvSize) * sizeof(T), kvSize);
        a2 = LocalTensor<T>(TPosition::A2, 0, 32768);
        b2K = LocalTensor<T>(TPosition::B2, 0, 32768);
        sAcc = LocalTensor<float>(TPosition::CO1, 0, 32768);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        if constexpr (Large) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID2);
            SetFlag<HardEvent::FIX_M>(EVENT_ID3);
        }

        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        uint32_t wave = 0, step = 0;
        bool reverse = false;
        const StepDesc empty{0, 0, 0, 0, false, false};
        const uint32_t qs = this->QStart(core, heads, t);
        StepDesc cur{(core % heads) * int64_t(t.seq) * t.dim, qs, 0, this->KvEnd(qs, t), true, true};
        StepDesc nxt = NextHalfStep(cur, wave, reverse, core, heads, tasks, tasks - core, false, t);
        StageDeepHalfScore(cur.offset, cur.qs, cur.ks, cur.end, true, t);
        DeepHalfMultiply<false, Large>(0, false, cur.offset, cur.qs, this->KvWidth(cur.ks, cur.end, n), cur.end, t, empty);
        if (nxt.valid) StageDeepHalfScore(nxt.offset, nxt.qs, nxt.ks, nxt.end, nxt.newTask, t);
        for (; cur.valid; ++step) {
            const auto nxt2 = NextHalfStep(nxt, wave, reverse, core, heads, tasks, tasks - core, false, t);
            StageDeepHalfValue<Large>(cur.offset, cur.ks, cur.end, t);
            const uint32_t slot = step & 1;
            if (nxt.valid) DeepHalfMultiply<false, Large>(slot ^ 1, step != 0, nxt.offset, nxt.qs,
                this->KvWidth(nxt.ks, nxt.end, n), nxt.end, t, empty);
            DeepHalfMultiply<true, Large>(slot, step >= 2, cur.offset, cur.qs,
                this->KvWidth(cur.ks, cur.end, n), cur.end, t, nxt2);
            cur = nxt;
            nxt = nxt2;
        }
        for (uint32_t tail = step - Min(2, step); tail < step; ++tail) {
            CrossCoreWaitFlag<2>(6 + (tail & 1));
            if (wideOutputPending[tail & 1]) CrossCoreWaitFlag<2>(8 + (tail & 1));
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        if constexpr (Large) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
        }
    }

    __aicore__ inline void ProduceDirectFloatOutput(uint32_t slot, int64_t offset,
        uint32_t qs, const FlashAttentionTilingData& t) {
        if (vL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        PackFloatV(v1[0], v[offset], t.seq, d, n, d, d);
        Sync<HardEvent::MTE2_MTE1>();
        WaitL0<true>();
        LoadSplitFloatV<128>(b2V, v1[0], 0, d);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        vL1Ready[0] = true;

        CrossCoreWaitFlag<2>(2 + slot);
        PackRowFractals(p1, this->probGm[slot * scoreSize], m, n, n);
        Sync<HardEvent::MTE2_MTE1>();
        LoadB(p2, p1, m * n);
        if (outputFixPending) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        Multiply<true>(oAcc, p2, b2V, m, d, n, true);
        Store(out[offset + qs * d], oAcc, Min(m, t.seq - qs), d, d);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        outputFixPending = true;
    }

    __aicore__ inline void ProduceOutput(uint32_t slot, bool reused,
        int64_t offset, uint32_t qs, uint32_t ks, uint32_t kvEnd, const FlashAttentionTilingData& t) {
        if constexpr (Wide) {
            ProduceWideOutput(slot, offset, qs, ks, kvEnd, t);
            return;
        }
        if (DirectFloatPreload(t)) {
            ProduceDirectFloatOutput(slot, offset, qs, t);
            return;
        }
        const uint16_t valid = Min(n, kvEnd - ks);
        const uint16_t rowsK = this->KvWidth(ks, kvEnd, n);
        const uint32_t vSlot = pingPongL1 && !splitV ? slot : 0;
        const auto vEvent = vSlot ? EVENT_ID3 : EVENT_ID1;
        const bool prefetch = prefetchV && rowsK > pvKTile;
        if (!pingPongL1 && vL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        for (uint32_t d0 = 0; d0 < outStride; d0 += vTile) {
            const uint16_t cols = Min(vTile, t.dim - d0);
            const uint16_t width = Min(vTile, outStride - d0);
            for (uint32_t k0 = 0; k0 < rowsK; k0 += pvKTile) {
                if (!pingPongL1 && !prefetch && (d0 != 0 || k0 != 0))
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                const auto input = v[offset + (ks + k0) * t.dim + d0];
                const uint16_t inner = Min(pvKTile, rowsK - k0);
                const uint16_t rowsV = Min(inner, valid - k0);
                const auto vTileL1 = v1[(prefetch && k0 != 0) || (pingPongL1 && splitV && d0 != 0) ? 1 : vSlot];
                if constexpr (sizeof(T) == 2) {
                    if (!pingPongL1) {
                        if (!NarrowPair(t) || pairVHead != offset || pairVWidth < inner) {
                            Pack(vTileL1, input, rowsV, cols, inner, t.dim);
                            if (NarrowPair(t)) { pairVHead = offset; pairVWidth = inner; }
                        }
                    }
                } else {
                    if (!prefetch || k0 == 0) PackFloatV(vTileL1, input, rowsV, cols, inner, width, t.dim);
                }
                if (d0 == 0 && k0 == 0) {
                    CrossCoreWaitFlag<2>(2 + slot);
                    if constexpr (!DirectOnly && !LateWait) {
                        if (reused) CrossCoreWaitFlag<2>(8 + slot);
                    }
                    Pack(p1, this->probGm[slot * scoreSize], m, rowsK, m, rowsK);
                }
                Sync<HardEvent::MTE2_MTE1>();
                if constexpr (sizeof(T) == 4) {
                    if (prefetch && k0 == 0)
                        PackFloatV(v1[1], input[pvKTile * t.dim], valid - pvKTile,
                            cols, rowsK - pvKTile, width, t.dim);
                }
                if (pingPongL1 && splitV && d0 == 0)
                    Pack(v1[1], v[offset + ks * t.dim + vTile], valid, t.dim - vTile, rowsK, t.dim);
                WaitL0<true>();
                LoadA(p2, p1[m * k0], m, inner);
                if constexpr (sizeof(T) == 2) {
                    const LoadData2DParams p{0, uint8_t(width / 16), uint16_t((NarrowPair(t) ? pairVWidth : inner) / 16), 0, 0, true, 0};
                    for (uint32_t i = 0; i < inner / 16; ++i) {
                        LoadData(b2V[i * 16 * width], vTileL1[i * fractal], p);
                    }
                } else {
                    const LoadData2dTransposeParams p{0, uint8_t(width / 16), 1, 0, uint16_t(width / 16 - 1)};
                    for (uint32_t i = 0; i < inner / 16; ++i) {
                        LoadDataWithTranspose(b2V[i * 16 * width], vTileL1[i * 16 * width], p);
                    }
                }
                if ((!pingPongL1 || d0 + vTile >= outStride) && (!prefetch || k0 != 0))
                    SetFlag<HardEvent::MTE1_MTE2>(vEvent);
                if (k0 == 0 && sharedAcc && scoreFixPending) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    scoreFixPending = false;
                }
                if (k0 == 0 && outputFixPending) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                Multiply<true>(oAcc, p2, b2V, m, width, inner, k0 == 0);
            }
            if constexpr (LateWait) {
                if (reused && d0 == 0) CrossCoreWaitFlag<2>(8 + slot);
            }
            if constexpr (DirectOnly) {
                if constexpr (sizeof(T) == 2 && !HasMask)
                    Store(out[offset + qs * t.dim + d0], oAcc, Min(m, t.seq - qs), Min(width, t.dim - d0), t.dim);
                else
                    Store(out[offset + qs * t.dim + d0], oAcc, Min(m, t.seq - qs), width, outStride);
            } else {
                if (this->DirectTaskOutput(kvEnd, t))
                    Store(out[offset + qs * t.dim + d0], oAcc, Min(m, t.seq - qs), width, outStride);
                else Store(this->outputGm[slot * outputSize + d0], oAcc, m, width, outStride);
            }
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            outputFixPending = true;
        }
        vL1Ready[vSlot] = true;
        if constexpr (!DirectOnly) CrossCoreSetFlag<2, PIPE_FIX>(4 + slot);
    }

    __aicore__ inline void PrefetchWideV(uint32_t slot, int64_t offset, uint32_t ks, uint32_t kvEnd,
        const FlashAttentionTilingData& t) {
        const uint32_t buffer = d <= 64 ? slot : 0;
        const auto event = buffer ? EVENT_ID3 : EVENT_ID1;
        if (vL1Ready[buffer]) WaitFlag<HardEvent::MTE1_MTE2>(event);
        PackWideFractals(v1[buffer], v[offset + ks * t.dim], Min(n, kvEnd - ks),
            this->KvWidth(ks, kvEnd, n), vTile, t.dim);
    }

    __aicore__ inline void ProduceWideOutput(uint32_t slot, int64_t offset, uint32_t qs,
        uint32_t ks, uint32_t kvEnd, const FlashAttentionTilingData& t) {
        const uint16_t valid = Min(n, kvEnd - ks);
        const uint16_t rowsK = this->KvWidth(ks, kvEnd, n);
        const bool direct = this->DirectTaskOutput(kvEnd, t);
        const uint32_t buffer = ScaledWide && d <= 64 ? slot : 0;
        const auto event = buffer ? EVENT_ID3 : EVENT_ID1;
        if constexpr (!ScaledWide) {
            if (vL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            for (uint32_t d0 = 0; d0 < outStride; d0 += vTile)
                PackWideFractals(v1[0][d0 * rowsK], v[offset + ks * t.dim + d0],
                    valid, rowsK, Min(vTile, outStride - d0), t.dim);
        }
        CrossCoreWaitFlag<2>(2 + slot);
        if constexpr (!DirectOnly) {
            if (wideOutputPending[slot]) CrossCoreWaitFlag<2>(8 + slot);
            wideOutputPending[slot] = !direct;
        }
        if constexpr (ScaledWide) {
            if ((d <= 64 || splitV) && wideProbPending) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        }
        for (uint32_t k0 = 0; k0 < rowsK; k0 += pvKTile)
            PackRowFractals(p1[m * k0], this->probGm[slot * scoreSize + k0],
                m, Min(pvKTile, rowsK - k0), rowsK);
        if constexpr (ScaledWide) {
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            if (splitV) {
                // K's first slot is available after the current or next QK L1 load.
                if (kL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                PackWideFractals(k1[0], v[offset + ks * t.dim + vTile],
                    valid, rowsK, outStride - vTile, t.dim);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        } else {
            Sync<HardEvent::MTE2_MTE1>();
        }
        for (uint32_t d0 = 0; d0 < outStride; d0 += vTile) {
            const uint16_t cols = Min(vTile, outStride - d0);
            if constexpr (ScaledWide) {
                if (d0 != 0) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            }
            const auto value = ScaledWide ? (d0 ? k1[0] : v1[buffer]) : v1[0][d0 * rowsK];
            for (uint32_t k0 = 0; k0 < rowsK; k0 += pvKTile) {
                const uint16_t inner = Min(pvKTile, rowsK - k0);
                WaitL0<true>();
                LoadB(p2, p1[m * k0], m * inner);
                LoadData(b2V, value[k0 * cols],
                    {0, uint8_t(inner * cols / fractal), 1, 0, 0, true, 0});
                if (k0 + inner == rowsK) {
                    if constexpr (ScaledWide) {
                        SetFlag<HardEvent::MTE1_MTE2>(d0 ? EVENT_ID0 : event);
                        if (d0) kL1Ready[0] = true;
                        if ((d <= 64 || splitV) && d0 + cols == outStride) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                            wideProbPending = true;
                        }
                    } else if (d0 + cols == outStride) {
                        SetFlag<HardEvent::MTE1_MTE2>(event);
                    }
                }
                if (k0 == 0 && sharedAcc && scoreFixPending) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    scoreFixPending = false;
                }
                if (k0 == 0 && outputFixPending) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                Multiply<true>(oAcc, p2, b2V, m, cols, inner, k0 == 0);
            }
            if (direct) Store(out[offset + qs * t.dim + d0], oAcc, Min(m, t.seq - qs), cols, outStride);
            if constexpr (!DirectOnly) {
                if (!direct) Store(this->outputGm[slot * outputSize + d0], oAcc, m, cols, outStride);
            }
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            outputFixPending = true;
        }
        vL1Ready[buffer] = true;
        if constexpr (!DirectOnly) {
            if (!direct) CrossCoreSetFlag<2, PIPE_FIX>(4 + slot);
        }
    }

    __aicore__ inline void StoreWideSplitScore(const LocalTensor<float>& acc, uint32_t slot,
        uint32_t qs, uint16_t row, uint16_t col, uint16_t cols, uint16_t width,
        event_t event, const FlashAttentionTilingData& t) {
        if constexpr (ScaledWide && Causal) {
            if (qs < EarlyScoreWidth(t))
                Store(this->earlyScoreGm[slot * m * EarlyScoreWidth(t) + row * width + col],
                    acc, 64, cols, width, 64, event);
            else Store(this->scoreGm[slot * scoreSize + row * width + col], acc, 64, cols, width, 64, event);
        } else {
            Store(this->scoreGm[slot * scoreSize + row * width + col], acc, 64, cols, width, 64, event);
        }
        SetFlag<HardEvent::FIX_M>(event);
    }

    template <uint16_t D>
    __aicore__ inline void StageWideSplitScore(bool newTask,
        int64_t offset, uint32_t qs, uint32_t ks, uint32_t end, const FlashAttentionTilingData& t) {
        const uint16_t width = Min(n, end - ks);
        if (newTask) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            Pack(q1[0], q[offset + qs * D], m, D, m, D);
        }
        const bool pair = Causal && !DirectOnly && UseWideHalfPair(t);
        for (uint32_t col = 0; col < width; col += 256) {
            const uint32_t bank = pair && ks ? 1 : col / 256;
            const auto event = bank ? EVENT_ID2 : EVENT_ID0;
            const uint16_t cols = Min(256, width - col);
            WaitFlag<HardEvent::MTE1_MTE2>(event);
            const int64_t tag = offset + (ks + col) * D;
            if (!pair || wideKTag[bank] != tag || wideKRows[bank] < cols) {
                Pack(k1[bank], k[tag], cols, D, cols, D);
                wideKTag[bank] = tag;
                wideKRows[bank] = cols;
            }
            SetFlag<HardEvent::MTE2_MTE1>(event);
        }
    }

    template <uint16_t D>
    __aicore__ inline void ProduceWideSplitScore(uint32_t slot, bool reused, bool newTask,
        int64_t offset, uint32_t qs, uint32_t ks, uint32_t end, const FlashAttentionTilingData& t) {
        constexpr uint16_t rows = 64, depth = 64, qHalf = rows * D;
        const uint16_t width = Min(n, end - ks);
        const bool pair = Causal && !DirectOnly && UseWideHalfPair(t);
        for (uint32_t col = 0; col < width; col += 256) {
            const uint32_t bank = pair && ks ? 1 : col / 256;
            const auto event = bank ? EVENT_ID2 : EVENT_ID0;
            const uint16_t cols = Min(256, width - col);
            const auto bEvent = D == 64 && bank ? EVENT_ID1 : EVENT_ID0;
            const auto b = D == 64 && bank ? b2V : b2K;
            WaitFlag<HardEvent::MTE2_MTE1>(event);
            if (newTask && col == 0) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                for (uint32_t part = 0; part < 2; ++part) {
                    for (uint32_t inner = 0; inner < D; inner += depth)
                        LoadA(a2[part * qHalf + inner * rows],
                            q1[0][m * inner + part * rows * c0], rows, depth, m);
                }
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            }
            WaitFlag<HardEvent::M_MTE1>(bEvent);
            const uint16_t pitch = wideKRows[bank];
            if (pitch == cols) LoadB(b, k1[bank], cols * depth);
            else for (uint32_t dc = 0; dc < depth / c0; ++dc)
                LoadB(b[dc * cols * c0], k1[bank][dc * pitch * c0], cols * c0);
            SetFlag<HardEvent::MTE1_M>(bEvent);
            if constexpr (D == 128) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                if (pitch == cols) LoadB(b2V, k1[bank][cols * depth], cols * depth);
                else for (uint32_t dc = 0; dc < depth / c0; ++dc)
                    LoadB(b2V[dc * cols * c0], k1[bank][pitch * depth + dc * pitch * c0], cols * c0);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            }
            SetFlag<HardEvent::MTE1_MTE2>(event);
            WaitFlag<HardEvent::MTE1_M>(bEvent);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            CubeMmad(sAcc, a2, b, rows, cols, depth, true);
            if constexpr (D == 64) {
                if (reused && col == 0) CrossCoreWaitFlag<2>(6 + slot);
                StoreWideSplitScore(sAcc, slot, qs, 0, col, cols, width, EVENT_ID0, t);
                if constexpr (!ScaledWide) {
                    if (col + cols == width) CrossCoreSetFlag<2, PIPE_FIX>(14 + slot);
                }
            }
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            CubeMmad(oAcc, a2[qHalf], b, rows, cols, depth, true);
            SetFlag<HardEvent::M_MTE1>(bEvent);
            if constexpr (D == 128) {
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                CubeMmad(sAcc, a2[rows * depth], b2V, rows, cols, depth, false);
                if (reused && col == 0) CrossCoreWaitFlag<2>(6 + slot);
                StoreWideSplitScore(sAcc, slot, qs, 0, col, cols, width, EVENT_ID0, t);
                CubeMmad(oAcc, a2[qHalf + rows * depth], b2V, rows, cols, depth, false);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }
            if (ks + n >= end && col + cols == width) SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            StoreWideSplitScore(oAcc, slot, qs, rows, col, cols, width, EVENT_ID1, t);
        }
        CrossCoreSetFlag<2, PIPE_FIX>(slot);
    }

    __aicore__ inline void PackWideSplitV(uint32_t bank, int64_t offset, uint32_t ks, uint16_t rows, bool pair = false) {
        const auto event = bank ? EVENT_ID3 : EVENT_ID1;
        WaitFlag<HardEvent::MTE1_MTE2>(event);
        const int64_t tag = offset + ks * d;
        if (!pair || wideVTag[bank] != tag || wideVRows[bank] < rows) {
            PackRowFractals(v1[bank], v[tag], rows, d, d);
            wideVTag[bank] = tag;
            wideVRows[bank] = rows;
        }
        SetFlag<HardEvent::MTE2_MTE1>(event);
    }

    __aicore__ inline void LoadWideSplitV(uint32_t step, uint16_t width, uint32_t firstBank = 0) {
        const uint32_t bank = firstBank + step / 2;
        const auto event = bank ? EVENT_ID3 : EVENT_ID1;
        const auto bEvent = step & 1 ? EVENT_ID1 : EVENT_ID0;
        const auto dst = step & 1 ? b2V : b2K;
        const uint16_t inner = Min(128, width - step * 128);
        if (!(step & 1)) WaitFlag<HardEvent::MTE2_MTE1>(event);
        WaitFlag<HardEvent::M_MTE1>(bEvent);
        LoadData(dst, v1[bank][(step & 1) * 128 * d],
            {0, uint8_t(inner * d / fractal), 1, 0, 0, true, 0});
        if ((step & 1) || (step + 1) * 128 >= width) SetFlag<HardEvent::MTE1_MTE2>(event);
    }

    __aicore__ inline event_t WideProbEvent(uint32_t step) {
        constexpr event_t events[] = {EVENT_ID4, EVENT_ID6, EVENT_ID7, EVENT_ID5};
        return events[step];
    }

    template <uint16_t D>
    __aicore__ inline void ProduceWideSplitOutput(uint32_t slot, int64_t offset, uint32_t qs,
        uint32_t ks, uint32_t end, const FlashAttentionTilingData& t, const StepDesc& prefetch) {
        constexpr uint16_t rows = 64, tile = 128;
        const uint16_t width = Min(n, end - ks);
        const bool direct = this->DirectTaskOutput(end, t);
        const bool pair = Causal && !DirectOnly && UseWideHalfPair(t);
        const uint32_t firstBank = pair && ks ? 1 : 0;
        if (width > 256) PackWideSplitV(1, offset, ks + 256, width - 256, pair);
        LoadWideSplitV(0, width, firstBank);
        if (width > tile) LoadWideSplitV(1, width, firstBank);

        CrossCoreWaitFlag<2>(2 + slot);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        const auto prob = this->probGm[slot * scoreSize];
        for (uint32_t k0 = 0; k0 < width; k0 += tile) {
            PackRowFractals(p1[m * k0], prob[k0], m, Min(tile, width - k0), width);
            SetFlag<HardEvent::MTE2_MTE1>(WideProbEvent(k0 / tile));
        }
        if (prefetch.valid) StageWideSplitScore<D>(prefetch.newTask, prefetch.offset, prefetch.qs, prefetch.ks, prefetch.end, t);
        const auto bottom = p2[rows * tile];
        for (uint32_t k0 = 0; k0 < width; k0 += tile) {
            const uint32_t step = k0 / tile;
            const auto bEvent = step & 1 ? EVENT_ID1 : EVENT_ID0;
            const auto b = step & 1 ? b2V : b2K;
            const uint16_t inner = Min(tile, width - k0);
            const bool last = k0 + inner == width;
            if (step >= 2) LoadWideSplitV(step, width, firstBank);
            WaitFlag<HardEvent::MTE2_MTE1>(WideProbEvent(step));
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            LoadB(p2, p1[m * k0], rows * inner);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            LoadB(bottom, p1[m * k0 + rows * inner], rows * inner);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            if (last) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (k0 == 0) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            CubeMmad(sAcc, p2, b, rows, d, inner, k0 == 0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            if (last) {
                if constexpr (!DirectOnly) {
                    if (wideOutputPending[slot]) CrossCoreWaitFlag<2>(8 + slot);
                    wideOutputPending[slot] = !direct;
                }
                StoreSplitOutput(sAcc, slot, offset, qs, 0, direct, EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            if (k0 == 0) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            CubeMmad(oAcc, bottom, b, rows, d, inner, k0 == 0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(bEvent);
        }
        StoreSplitOutput(oAcc, slot, offset, qs, rows, direct, EVENT_ID1);
        if (!direct) CrossCoreSetFlag<2, PIPE_FIX>(4 + slot);
    }

    // MTE2 and MTE1 hand off K/V independently for each GM slot. The two L0B
    // slots are shared by QK and PV, and each is released after both row halves.
    __aicore__ inline void PackWideFractals(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
        uint16_t rows, uint16_t padded, uint16_t cols, uint16_t ld) {
        const uint16_t pitch = Align(cols, c0);
        if (rows != padded) {
            InitConstValue(dst, {1, uint16_t(padded * pitch / c0), 0, T(0)});
            PipeBarrier<PIPE_MTE2>();
        }
        const uint16_t full = rows / 16 * 16;
        if (full) PackRowFractals(dst, src, full, cols, ld);
        if (rows != full) {
            Pack(dst[full * pitch], src[full * ld], rows - full, cols, 16, ld);
        }
    }

    __aicore__ inline void PackRowFractals(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
        uint16_t rows, uint16_t cols, uint16_t ld) {
        const uint16_t pitch = Align(cols, c0);
        if constexpr (sizeof(T) == 2) {
            if (ld % c0 == c0 / 2 && cols == ld) {
                const Nd2NzParams p{uint16_t(rows / 16), 8, cols, uint16_t(16 * ld),
                    uint16_t(2 * ld), 16, 2, uint16_t(16 * pitch)};
                DataCopy(dst, src, p);
                DataCopy(dst[c0], src[ld], p);
                return;
            }
        }
        const Nd2NzParams p{uint16_t(rows / 16), 16, cols, uint16_t(16 * ld), ld, 16, 1, uint16_t(16 * pitch)};
        DataCopy(dst, src, p);
    }

    __aicore__ inline void StoreSplitOutput(const LocalTensor<float>& acc, uint32_t slot, int64_t offset,
        uint32_t qs, uint32_t row, bool direct, event_t event) {
        if (direct) Store(out[offset + (qs + row) * d], acc, 64, d, d, 64, event);
        else Store(this->outputGm[slot * outputSize + row * d], acc, 64, d, d, 64, event);
        SetFlag<HardEvent::FIX_M>(event);
    }

    template <uint16_t D>
    __aicore__ inline void RunWideSplit(const FlashAttentionTilingData& t, uint32_t core) {
        constexpr uint32_t qBytes = 32 * 1024, probBytes = 128 * 1024, kvBytes = 64 * 1024;
        q1[0] = LocalTensor<T>(TPosition::A1, 0, 128 * D);
        p1 = LocalTensor<T>(TPosition::A1, qBytes, scoreSize);
        k1[0] = LocalTensor<T>(TPosition::B1, qBytes + probBytes, 256 * D);
        k1[1] = LocalTensor<T>(TPosition::B1, qBytes + probBytes + kvBytes, 256 * D);
        v1[0] = LocalTensor<T>(TPosition::B1, qBytes + probBytes + 2 * kvBytes, 256 * D);
        v1[1] = LocalTensor<T>(TPosition::B1, qBytes + probBytes + 3 * kvBytes, 256 * D);
        a2 = LocalTensor<T>(TPosition::A2, 0, 128 * D);
        p2 = LocalTensor<T>(TPosition::A2, 32 * 1024, 16384);
        b2K = LocalTensor<T>(TPosition::B2, 0, 16384);
        b2V = LocalTensor<T>(TPosition::B2, 32 * 1024, 16384);
        sAcc = LocalTensor<float>(TPosition::CO1, 0, 16384);
        oAcc = LocalTensor<float>(TPosition::CO1, 64 * 1024, 16384);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);

        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        const int64_t headSize = int64_t(t.seq) * D;
        const bool pair = Causal && !DirectOnly && UseWideHalfPair(t);
        const uint32_t firstTask = pair ? HalfPairBoundary(core, heads, t) : 0;
        const uint32_t endTask = pair ? HalfPairBoundary(core + 1, heads, t) : tasks - core;
        uint32_t wave = firstTask, step = 0;
        bool reverse = false;
        const uint32_t first = pair ? HalfPairTask(firstTask, heads, t) : core;
        const uint32_t qs = this->QStart(first, heads, t);
        StepDesc cur{(first % heads) * headSize, qs, 0, this->KvEnd(qs, t), true, true};
        StepDesc nxt = NextHalfStep(cur, wave, reverse, core, heads, tasks, endTask, pair, t);
        StageWideSplitScore<D>(true, cur.offset, cur.qs, cur.ks, cur.end, t);
        ProduceWideSplitScore<D>(0, false, true, cur.offset, cur.qs, cur.ks, cur.end, t);
        if (nxt.valid) StageWideSplitScore<D>(nxt.newTask, nxt.offset, nxt.qs, nxt.ks, nxt.end, t);
        for (; cur.valid; ++step) {
            const auto nxt2 = NextHalfStep(nxt, wave, reverse, core, heads, tasks, endTask, pair, t);
            const uint32_t slot = step & 1;
            PackWideSplitV(pair && cur.ks ? 1 : 0, cur.offset, cur.ks, Min(256, cur.end - cur.ks), pair);
            if (nxt.valid) ProduceWideSplitScore<D>(slot ^ 1, step != 0, nxt.newTask, nxt.offset, nxt.qs, nxt.ks, nxt.end, t);
            ProduceWideSplitOutput<D>(slot, cur.offset, cur.qs, cur.ks, cur.end, t, nxt2);
            cur = nxt;
            nxt = nxt2;
        }
        for (uint32_t tail = step - Min(2, step); tail < step; ++tail) {
            const uint32_t slot = tail & 1;
            CrossCoreWaitFlag<2>(6 + slot);
            if constexpr (!DirectOnly) {
                if (wideOutputPending[slot]) CrossCoreWaitFlag<2>(8 + slot);
            }
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
    }

public:

    __aicore__ inline void FusedHeadPack(uint32_t bank, const FusedHeadTask& group, const FlashAttentionTilingData& t) {
        const int64_t offset = int64_t(group.head) * t.seq * t.dim;
        if (t.dim == d) PackRowFractals(q1[bank], q[offset + group.begin * t.dim], group.end - group.begin, t.dim, t.dim);
        else Pack(q1[bank], q[offset + group.begin * t.dim], group.end - group.begin, t.dim, group.end - group.begin, t.dim);
        Pack(k1[bank], k[offset], group.end, t.dim, group.end, t.dim);
        SetFlag<HardEvent::MTE2_MTE1>(bank ? EVENT_ID1 : EVENT_ID0);
        if (t.dim == d) PackRowFractals(v1[bank], v[offset], group.end, t.dim, t.dim);
        else Pack(v1[bank], v[offset], group.end, t.dim, group.end, t.dim);
        SetFlag<HardEvent::MTE2_MTE1>(bank ? EVENT_ID3 : EVENT_ID2);
    }

    __aicore__ inline void FusedHeadScore(uint32_t slot, const FusedHeadTask& group, const FlashAttentionTilingData& t) {
        WaitFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID1 : EVENT_ID0);
        for (uint32_t qs = group.begin; qs < group.end; qs += 128) {
            const uint16_t rows = Min(128, group.end - qs), width = qs + rows;
            Sync<HardEvent::M_MTE1>();
            if (t.dim == d) LoadB(a2, q1[slot][(qs - group.begin) * d], rows * d);
            else LoadA(a2, q1[slot][(qs - group.begin) * c0], rows, d, group.end - group.begin);
            if (width == group.end) LoadB(b2K, k1[slot], width * d);
            else for (uint32_t col = 0; col < d / c0; ++col)
                LoadB(b2K[col * width * c0], k1[slot][col * group.end * c0], width * c0);
            Sync<HardEvent::MTE1_M>();
            Sync<HardEvent::FIX_M>();
            CubeMmad(sAcc, a2, b2K, rows, width, d, true);
            Store(this->scoreGm[slot * scoreSize + qs * n], sAcc, rows, width, width, rows);
        }
        CrossCoreSetFlag<2, PIPE_FIX>(slot);
    }

    __aicore__ inline void FusedHeadOutput(uint32_t slot, const FusedHeadTask& group, const FlashAttentionTilingData& t,
        uint32_t step, uint32_t steps) {
        const int64_t offset = int64_t(group.head) * t.seq * t.dim;
        Sync<HardEvent::M_MTE1>();
        WaitFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID3 : EVENT_ID2);
        if (t.dim == d) LoadData(b2K, v1[slot], {0, uint8_t(group.end * d / fractal), 1, 0, 0, true, 0});
        else {
            const LoadData2DParams trans{0, uint8_t(d / c0), uint16_t(group.end / 16), 0, 0, true, 0};
            for (uint32_t row = 0; row < group.end / 16; ++row)
                LoadData(b2K[row * 16 * d], v1[slot][row * fractal], trans);
        }
        // The V L1 bank can be recycled once MTE1 has consumed it, not merely
        // once the scalar has queued the MTE1->M dependency.
        if (step + 2 < steps) SetFlag<HardEvent::MTE1_MTE2>(slot ? EVENT_ID1 : EVENT_ID0);
        CrossCoreWaitFlag<2>(2 + slot);
        if (step) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        for (uint32_t qs = group.begin; qs < group.end; qs += 128) {
            const uint32_t rows = Min(128, group.end - qs), width = qs + rows;
            const uint32_t pOff = qs ? 128 * 128 : 0;
            PackRowFractals(p1[pOff], this->probGm[slot * scoreSize + qs * n], rows, width, width);
            SetFlag<HardEvent::MTE2_MTE1>(qs ? EVENT_ID5 : EVENT_ID4);
        }
        for (uint32_t qs = group.begin; qs < group.end; qs += 128) {
            const uint16_t rows = Min(128, group.end - qs), width = qs + rows;
            const uint32_t pOff = qs ? 128 * 128 : 0;
            WaitFlag<HardEvent::MTE2_MTE1>(qs ? EVENT_ID5 : EVENT_ID4);
            if (qs != group.begin) Sync<HardEvent::M_MTE1>();
            LoadB(a2, p1[pOff], rows * width);
            if (qs + rows == group.end && step + 1 < steps) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            Sync<HardEvent::MTE1_M>();
            Sync<HardEvent::FIX_M>();
            CubeMmad(sAcc, a2, b2K, rows, d, width, true);
            Store(out[offset + qs * t.dim], sAcc, rows, t.dim, t.dim, rows);
        }
    }

    __aicore__ inline void RunFusedHeadCube(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR ws,
        const FlashAttentionTilingData& t) {
        q.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qq));
        k.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kk));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vv));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oo));
        const uint32_t core = GetBlockIdx();
        this->BindWorkspace(ws, core, t);
        m = 128; n = t.bc; d = t.dPad;
        scoreSize = t.br * n;
        const uint32_t headElements = n * d, bytes = headElements * sizeof(T);
        for (uint32_t bank = 0; bank < 2; ++bank) {
            q1[bank] = LocalTensor<T>(TPosition::A1, 3 * bank * bytes, headElements);
            k1[bank] = LocalTensor<T>(TPosition::B1, (3 * bank + 1) * bytes, headElements);
            v1[bank] = LocalTensor<T>(TPosition::B1, (3 * bank + 2) * bytes, headElements);
        }
        p1 = LocalTensor<T>(TPosition::A1, 6 * bytes, 128 * 128 + (n - 128) * n);
        a2 = LocalTensor<T>(TPosition::A2, 0, 32768);
        b2K = LocalTensor<T>(TPosition::B2, 0, 32768);
        sAcc = LocalTensor<float>(TPosition::CO1, 0, 32768);
        const uint32_t steps = FusedHeadCount(core, t);
        auto group = FusedHeadAt(core, 0, t);
        FusedHeadPack(0, group, t);
        FusedHeadScore(0, group, t);
        for (uint32_t step = 0; step < steps; ++step) {
            const uint32_t slot = step & 1;
            FusedHeadTask next = group;
            if (step + 1 < steps) {
                next = FusedHeadAt(core, step + 1, t);
                if (step) WaitFlag<HardEvent::MTE1_MTE2>(slot ? EVENT_ID0 : EVENT_ID1);
                FusedHeadPack(slot ^ 1, next, t);
                FusedHeadScore(slot ^ 1, next, t);
            }
            FusedHeadOutput(slot, group, t, step, steps);
            group = next;
        }
        Sync<HardEvent::FIX_M>();
    }

    __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR ws,
        const FlashAttentionTilingData& t) {
        q.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qq));
        k.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kk));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vv));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(oo));
        const uint32_t core = GetBlockIdx();
        this->BindWorkspace(ws, core, t);
        m = t.br;
        n = t.bc;
        d = t.dPad;
        kTile = sizeof(T) == 4 ? Min(d, Min(128, 16384 / n)) : Min(d, 32768 / n);
        vTile = sizeof(T) == 4 ? Min(outStride, 128) : Min(outStride, 32768 / n);
        if constexpr (Wide) {
            kTile = Min(d, 128);
            vTile = Min(outStride, 128);
        }
        pvKTile = sizeof(T) == 4 ? Min(n, 128) : Min(n, 256);
        scoreSize = m * n;
        if constexpr (!DirectOnly) outputSize = m * outStride;
        if constexpr (sizeof(T) == 4) SetHF32Mode(HF32Mode::DISABLE);
        if constexpr (sizeof(T) == 4 && !DirectOnly) {
            if constexpr (HasMask) {
                if (UseAlternatingFloatKv<Causal>(t)) {
                    RunSplitFloat<false, true>(t, core);
                    return;
                }
            }
            if constexpr (!HasMask) {
                if (t.seq > 256 && m == 128 && n == 256 && d > 128 && d <= 256 && d == t.dim && d % 32 == 0) {
                    if constexpr (Causal) {
                        if (UseStreamFloatKvReuse(t)) {
                            RunStreamFloat<true>(t, core);
                            return;
                        }
                    }
                    RunStreamFloat(t, core);
                    return;
                }
            }
            if (m == 128 && n == 128 && d > 128 && d <= 256 && d % 32 == 0) {
                RunSplitFloat<true>(t, core);
                return;
            }
            if (t.seq > m && m == 128 && n == 256 && d <= 128 && d % 32 == 0) {
                RunSplitFloat(t, core);
                return;
            }
        }
        if constexpr (DeepHalf) {
            RunDeepHalfSplit<true>(t, core);
            return;
        }
        if constexpr (!DeepHalf && sizeof(T) == 2 && !HasMask && HalfScore) {
            if (UseWideSplitCube(t)) {
                if (t.dPad <= 64) {
                    RunWideSplit<64>(t, core);
                    return;
                }
                if constexpr (ScaledWide) {
                    RunWideSplit<128>(t, core);
                    return;
                }
            }
        }
        const uint32_t qSize = m * d, aSize = m * (pvKTile > kTile ? pvKTile : kTile);
        const uint32_t scoreK = (Wide ? 256 : n) * kTile;
        const uint32_t bSize = scoreK > pvKTile * vTile ? scoreK : pvKTile * vTile;
        q1[0] = LocalTensor<T>(TPosition::A1, 0, qSize);
        q1[1] = LocalTensor<T>(TPosition::A1, qSize * sizeof(T), qSize);
        p1 = LocalTensor<T>(TPosition::A1, 2 * qSize * sizeof(T), scoreSize);
        const uint32_t baseL1 = 2 * qSize + scoreSize;
        pingPongL1 = HalfScore && !Wide && !HasMask && !DirectOnly && t.dim % 16 == 0
            && d <= 2 * kTile && outStride <= 2 * vTile
            && (baseL1 + 4 * bSize) * sizeof(T) <= 512 * 1024;
        splitV = outStride > vTile;
        prefetchK = d == 2 * kTile
            && (pingPongL1 || (sizeof(T) == 4 && HasMask && !Causal && !DirectOnly && n == 256));
        prefetchV = LateWait && !Causal && n == 256 && !splitV
            && (baseL1 + 4 * bSize) * sizeof(T) <= 512 * 1024;
        k1[0] = LocalTensor<T>(TPosition::B1, baseL1 * sizeof(T), bSize);
        v1[0] = LocalTensor<T>(TPosition::B1, (baseL1 + bSize) * sizeof(T), bSize);
        if constexpr (Wide) {
            const uint32_t kSize = 256 * d, vSize = n * (ScaledWide ? vTile : d);
            k1[0] = LocalTensor<T>(TPosition::B1, baseL1 * sizeof(T), kSize);
            if constexpr (ScaledWide)
                k1[1] = LocalTensor<T>(TPosition::B1, (baseL1 + kSize) * sizeof(T), kSize);
            const uint32_t valueBase = baseL1 + (ScaledWide ? 2 : 1) * kSize;
            v1[0] = LocalTensor<T>(TPosition::B1, valueBase * sizeof(T), vSize);
            if constexpr (ScaledWide) {
                if (d <= 64) v1[1] = LocalTensor<T>(TPosition::B1, (valueBase + vSize) * sizeof(T), vSize);
            }
        }
        if (pingPongL1 || prefetchK)
            k1[1] = LocalTensor<T>(TPosition::B1, (baseL1 + 2 * bSize) * sizeof(T), bSize);
        if (pingPongL1 || prefetchV)
            v1[1] = LocalTensor<T>(TPosition::B1, (baseL1 + 3 * bSize) * sizeof(T), bSize);
        a2 = LocalTensor<T>(TPosition::A2, 0, aSize);
        residentQ = kTile == d && m * (uint32_t(d) + pvKTile) * sizeof(T) <= 64 * 1024;
        p2 = LocalTensor<T>(TPosition::A2, residentQ ? qSize * sizeof(T) : 0, m * pvKTile);
        doubleL0B = residentQ && (!DirectOnly || DirectFloatPreload(t)) && 2 * bSize * sizeof(T) <= 64 * 1024;
        b2K = LocalTensor<T>(TPosition::B2, 0, bSize);
        b2V = LocalTensor<T>(TPosition::B2, doubleL0B ? bSize * sizeof(T) : 0, bSize);
        const uint32_t scoreAccSize = m * Min(n, 256);
        sAcc = LocalTensor<float>(TPosition::CO1, 0, scoreAccSize);
        sharedAcc = (scoreAccSize + m * vTile) * sizeof(float) > 128 * 1024;
        oAcc = LocalTensor<float>(TPosition::CO1, sharedAcc ? 0 : scoreAccSize * sizeof(float), m * vTile);
        const uint32_t heads = t.batches * t.heads, tasks = heads * t.qBlocks;
        const bool pair = NarrowPair(t);
        const uint32_t firstTask = pair ? HalfPairBoundary(core, heads, t) : 0;
        const uint32_t endTask = pair ? HalfPairBoundary(core + 1, heads, t) : tasks - core;
        const uint32_t stride = pair ? 1 : t.cores;
        const uint32_t first = pair ? HalfPairTask(firstTask, heads, t) : core;
        uint32_t globalStep = 0;
        uint32_t qs = this->QStart(first, heads, t), kvEnd = this->KvEnd(qs, t);
        const int64_t headSize = int64_t(t.seq) * t.dim;
        int64_t offset = (first % heads) * headSize;
        if constexpr (sizeof(T)==2 && Causal && DirectOnly && !HasMask && !Wide) m = HalfDirectRows(qs, t);
        ProduceScore(0, false, true, offset, qs, 0, kvEnd, t);
        bool reverse = false;
        for (uint32_t wave = firstTask; wave < endTask; wave += stride, reverse = !reverse) {
            uint32_t nextQs = qs, nextKvEnd = kvEnd;
            int64_t nextOffset = offset;
            for (uint32_t ks = 0; ks < (DirectOnly ? 1 : kvEnd); ks += n, ++globalStep) {
                const uint32_t slot = globalStep & 1;
                if constexpr (ScaledWide) PrefetchWideV(slot, offset, ks, kvEnd, t);
                else if (pingPongL1) PrefetchV(slot, offset, ks, kvEnd, t);
                // Publish the next score before waiting for the current probabilities.
                if (!DirectOnly && ks + n < kvEnd) {
                    ProduceScore(slot ^ 1, globalStep != 0, false, offset, qs, ks + n, kvEnd, t);
                } else if (wave + stride < endTask) {
                    const uint32_t nextTask = pair ? HalfPairTask(wave + stride, heads, t) : this->TaskIndex(wave + stride, core, !reverse, tasks, t.cores);
                    nextQs = this->QStart(nextTask, heads, t);
                    nextKvEnd = this->KvEnd(nextQs, t);
                    nextOffset = (nextTask % heads) * headSize;
                    if constexpr (sizeof(T)==2 && Causal && DirectOnly && !HasMask && !Wide) m = HalfDirectRows(nextQs, t);
                    ProduceScore(slot ^ 1, globalStep != 0, true, nextOffset, nextQs, 0, nextKvEnd, t);
                }
                if constexpr (sizeof(T)==2 && Causal && DirectOnly && !HasMask && !Wide) m = HalfDirectRows(qs, t);
                ProduceOutput(slot, globalStep >= 2, offset, qs, ks, kvEnd, t);
            }
            qs = nextQs;
            kvEnd = nextKvEnd;
            offset = nextOffset;
        }
        for (uint32_t step = globalStep - Min(2, globalStep); step < globalStep; ++step) {
            CrossCoreWaitFlag<2>(6 + (step & 1));
            if constexpr (!DirectOnly) {
                const uint32_t slot = step & 1;
                if (!Wide || wideOutputPending[slot]) CrossCoreWaitFlag<2>(8 + slot);
            }
        }
        WaitL0<false>();
        if (doubleL0B) WaitL0<true>();
        if (kL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (vL1Ready[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (kL1Ready[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (vL1Ready[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        if constexpr (ScaledWide) {
            if (wideProbPending) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        }
        if (scoreFixPending) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (outputFixPending) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    }
};
#endif
}
#endif
