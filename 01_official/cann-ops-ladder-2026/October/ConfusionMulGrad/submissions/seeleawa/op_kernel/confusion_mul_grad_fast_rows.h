#ifndef CMG_FAST_ROWS_H
#define CMG_FAST_ROWS_H

namespace cmg {

template <typename T>
__aicore__ inline void LoadPartnerThenLeft(__ubuf__ T *a, __ubuf__ T *b, __ubuf__ T *c,
                                            __gm__ T *sourceA, __gm__ T *sourceB, __gm__ T *sourceC,
                                            uint32_t count, uint32_t prefix = 0)
{
    asc_copy_gm2ub_align(b + prefix, sourceB + prefix, (count - prefix) * sizeof(T));
    asc_copy_gm2ub_align(c, sourceC, count * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_copy_gm2ub_align(a, sourceA, count * sizeof(T));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
}

template <typename T>
__aicore__ inline void StoreLeftProduct(__ubuf__ T *a, __ubuf__ T *b, __gm__ T *output,
                                         uint32_t count)
{
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    asc_mul(a, a, b, count);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    asc_copy_ub2gm_align(output, a, count * sizeof(T));
}

// Row parameters shared by the packed double-buffered producer.
struct PackedRowPlan {
    uint32_t rows, cols, usedCores, ubFactor, rowBatch;
};

__aicore__ inline uint32_t Max(uint32_t a, uint32_t b) { return a > b ? a : b; }

__aicore__ inline constexpr uint32_t LargestPow2Less(uint32_t n)
{
    uint32_t p = 1U;
    while ((p << 1U) < n) {
        p <<= 1U;
    }
    return p;
}

template <typename T>
__aicore__ inline bool AllGmAligned32(__gm__ T *a, __gm__ T *b, __gm__ T *c, __gm__ T *y)
{
    return ((reinterpret_cast<uint64_t>(a) | reinterpret_cast<uint64_t>(b) |
             reinterpret_cast<uint64_t>(c) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL;
}

template <typename T>
__aicore__ inline void CopyGm2UbFast(__ubuf__ T *dst, __gm__ T *src, uint32_t bytes, bool aligned32)
{
    if (aligned32 && ((bytes & 31U) == 0U)) {
        asc_copy_gm2ub(dst, src, bytes);
    } else {
        asc_copy_gm2ub_align(dst, src, bytes);
    }
}

template <typename T>
__aicore__ inline void CopyUb2GmFast(__gm__ T *dst, __ubuf__ T *src, uint32_t bytes, bool aligned32)
{
    if (aligned32 && ((bytes & 31U) == 0U)) {
        asc_copy_ub2gm(dst, src, bytes);
    } else {
        asc_copy_ub2gm_align(dst, src, bytes);
    }
}

__aicore__ inline void VecMulFp32(__ubuf__ float *dst, __ubuf__ float *s0, __ubuf__ float *s1, uint32_t n)
{
    if (((n & 63U) == 0U) && ((n >> 6U) <= 255U)) {
        asc_mul(dst, s0, s1, static_cast<uint8_t>(n >> 6U), 1, 1, 1, 8, 8, 8);
    } else {
        asc_mul(dst, s0, s1, n);
        asc_set_mask_norm();
        asc_set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void VecFmaFp32(__ubuf__ float *dst, __ubuf__ float *s0, __ubuf__ float *s1, uint32_t n)
{
    if (((n & 63U) == 0U) && ((n >> 6U) <= 255U)) {
        asc_fma(dst, s0, s1, static_cast<uint8_t>(n >> 6U), 1, 1, 1, 8, 8, 8);
    } else {
        asc_fma(dst, s0, s1, n);
        asc_set_mask_norm();
        asc_set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void VecAddFp32(__ubuf__ float *dst, __ubuf__ float *s0, __ubuf__ float *s1, uint32_t n)
{
    if (((n & 63U) == 0U) && ((n >> 6U) <= 255U)) {
        asc_add(dst, s0, s1, static_cast<uint8_t>(n >> 6U), 1, 1, 1, 8, 8, 8);
    } else {
        asc_add(dst, s0, s1, n);
        asc_set_mask_norm();
        asc_set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void VecMulFp16(__ubuf__ half *dst, __ubuf__ half *s0, __ubuf__ half *s1, uint32_t n)
{
    if (((n & 127U) == 0U) && ((n >> 7U) <= 255U)) {
        asc_mul(dst, s0, s1, static_cast<uint8_t>(n >> 7U), 1, 1, 1, 8, 8, 8);
    } else {
        asc_mul(dst, s0, s1, n);
        asc_set_mask_norm();
        asc_set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void FoldContigRowsFp16(__ubuf__ float *acc, __ubuf__ half *rawB, __ubuf__ half *rawC,
                                          uint32_t nr, uint32_t cols)
{
    asc_set_mask_norm();
    if (cols >= 64U) {
        uint32_t s = 0U;
        for (uint32_t r = 0U; r < nr; ++r, s += cols) {
            asc_set_vector_mask(0ULL, ~0ULL << (s & 15U));
            asc_fma(acc + r * 64U, rawB + (s & ~15U), rawC + (s & ~15U), 1U, 1U, 1U, 1U, 8U, 4U, 4U);
        }
        asc_sync_pipe(PIPE_V);

        const uint32_t minChunks = cols >> 6U;
        if (minChunks > 1U) {
            asc_set_vector_mask(0ULL, ~0ULL);
            for (uint32_t k = 1U; k < minChunks; ++k) {
                s = 0U;
                for (uint32_t r = 0U; r < nr; ++r, s += cols) {
                    const uint32_t base = (s & ~15U) + k * 64U;
                    asc_fma(acc + r * 64U, rawB + base, rawC + base, 1U, 1U, 1U, 1U, 8U, 4U, 4U);
                }
                asc_sync_pipe(PIPE_V);
            }
        }

        const uint32_t remCols = cols & 63U;
        if (remCols != 0U) {
            const uint32_t tailBaseOff = minChunks * 64U;
            if (remCols < 50U) {
                s = 0U;
                for (uint32_t r = 0U; r < nr; ++r, s += cols) {
                    const uint32_t rem = remCols + (s & 15U);
                    const uint32_t base = (s & ~15U) + tailBaseOff;
                    asc_set_vector_mask(0ULL, ~0ULL >> (64U - rem));
                    asc_fma(acc + r * 64U, rawB + base, rawC + base, 1U, 1U, 1U, 1U, 8U, 4U, 4U);
                }
                asc_sync_pipe(PIPE_V);
            } else {
                s = 0U;
                for (uint32_t r = 0U; r < nr; ++r, s += cols) {
                    const uint32_t rem = remCols + (s & 15U);
                    const uint32_t base = (s & ~15U) + tailBaseOff;
                    const uint64_t mask1 = (rem >= 64U) ? ~0ULL : (~0ULL >> (64U - rem));
                    asc_set_vector_mask(0ULL, mask1);
                    asc_fma(acc + r * 64U, rawB + base, rawC + base, 1U, 1U, 1U, 1U, 8U, 4U, 4U);
                }
                asc_sync_pipe(PIPE_V);
                const uint32_t tail2Off = (minChunks + 1U) * 64U;
                s = 0U;
                for (uint32_t r = 0U; r < nr; ++r, s += cols) {
                    const uint32_t rem = remCols + (s & 15U);
                    if (rem > 64U) {
                        const uint32_t rem2 = rem - 64U;
                        const uint32_t base2 = (s & ~15U) + tail2Off;
                        asc_set_vector_mask(0ULL, ~0ULL >> (64U - rem2));
                        asc_fma(acc + r * 64U, rawB + base2, rawC + base2, 1U, 1U, 1U, 1U, 8U, 4U, 4U);
                    }
                }
                asc_sync_pipe(PIPE_V);
            }
        }
    } else {
        uint32_t s = 0U;
        for (uint32_t r = 0U; r < nr; ++r, s += cols) {
            const uint32_t lead = s & 15U;
            const uint32_t span = cols + lead;
            const uint64_t hiMask = (span >= 64U) ? ~0ULL : (~0ULL >> (64U - span));
            asc_set_vector_mask(0ULL, hiMask & (~0ULL << lead));
            asc_fma(acc + r * 64U, rawB + (s & ~15U), rawC + (s & ~15U), 1U, 1U, 1U, 1U, 8U, 4U, 4U);
        }
        asc_sync_pipe(PIPE_V);
        if (cols >= 50U) {
            s = 0U;
            for (uint32_t r = 0U; r < nr; ++r, s += cols) {
                const uint32_t span = cols + (s & 15U);
                if (span > 64U) {
                    const uint32_t rem = span - 64U;
                    const uint32_t base = (s & ~15U) + 64U;
                    asc_set_vector_mask(0ULL, ~0ULL >> (64U - rem));
                    asc_fma(acc + r * 64U, rawB + base, rawC + base, 1U, 1U, 1U, 1U, 8U, 4U, 4U);
                }
            }
            asc_sync_pipe(PIPE_V);
        }
    }
    asc_set_vector_mask(~0ULL, ~0ULL);
    asc_set_mask_norm();
}

// Byte offsets for two ordered four-term folds in a 64-lane VCADD tree.
alignas(32) static const __gm__ uint32_t ShortRowTreeOffsets[64] = {
    0, 16, 32, 64, 48, 64, 64, 64,
    4, 20, 36, 64, 52, 64, 64, 64,
    8, 24, 40, 64, 56, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64,
    12, 28, 44, 64, 60, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64,
};

template <uint32_t Rows, uint32_t Cols>
__aicore__ inline void RunFastSmallRowsFp32Const(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z)
{
    constexpr uint32_t count = Rows * Cols;
    constexpr uint32_t strideElems = ((count + 127U) & ~127U) + 32U;
    constexpr uint32_t totalBytes = count * sizeof(float);
    auto *gmA = reinterpret_cast<__gm__ float *>(a);
    auto *gmB = reinterpret_cast<__gm__ float *>(b);
    auto *gmC = reinterpret_cast<__gm__ float *>(c);
    auto *gmY = reinterpret_cast<__gm__ float *>(y);
    auto *gmZ = reinterpret_cast<__gm__ float *>(z);
    const bool fastAl = AllGmAligned32(gmA, gmB, gmC, gmY);

    auto *ubB = reinterpret_cast<__ubuf__ float *>(0ULL);
    auto *ubC = ubB + strideElems;
    auto *ubA = ubC + strideElems;
    auto *sums = ubA + strideElems;

    auto *state = sums + 8U;
    auto *planes = state + 32U * Rows;

    if (fastAl) {
        asc_copy_gm2ub(ubA, gmA, totalBytes);
        asc_copy_gm2ub(ubB, gmB, totalBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        asc_copy_gm2ub(ubC, gmC, totalBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    } else {
        asc_copy_gm2ub_align(ubA, gmA, totalBytes);
        asc_copy_gm2ub_align(ubB, gmB, totalBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        asc_copy_gm2ub_align(ubC, gmC, totalBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    }
    asc_copy_gm2ub(reinterpret_cast<__ubuf__ uint32_t *>(planes + Rows * VectorFloats),
                   const_cast<__gm__ uint32_t *>(ShortRowTreeOffsets), 64U * sizeof(uint32_t));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
    asc_duplicate(state, 0.0f, 32U * Rows);
    asc_sync_pipe(PIPE_V);
    asc_set_mask_norm();
    asc_set_vector_mask(~0ULL, ~0ULL);
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    if constexpr (Cols == 64U) {
        asc_mul(ubA, ubA, ubB, static_cast<uint8_t>(Rows), 1, 1, 1, 8, 8, 8);
    } else {
        asc_mul(ubA, ubA, ubB, count);
    }
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    CopyUb2GmFast(gmY, ubA, totalBytes, fastAl);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    constexpr uint8_t sourceStride = Cols / 8U;
    asc_set_mask_norm();
    asc_set_vector_mask(0ULL, 0xffffULL);
    #pragma unroll
    for (uint32_t group = 0; group < Cols / SumLanes; ++group) {
        asc_fma(state, ubB + group * SumLanes, ubC + group * SumLanes,
                static_cast<uint8_t>(Rows), 1, 1, 1, 4, sourceStride, sourceStride);
        asc_sync_pipe(PIPE_V);
    }
    asc_set_vector_mask(~0ULL, ~0ULL);
    auto *tree = planes;
    auto *indices = reinterpret_cast<__ubuf__ uint32_t *>(tree + Rows * VectorFloats);
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
    #pragma unroll
    for (uint32_t row = 0; row < Rows; ++row) {
        asc_gather(tree + row * VectorFloats, state + row * 32U, indices, VectorFloats);
    }
    asc_sync_pipe(PIPE_V);
    asc_repeat_reduce_sum(sums, tree, Rows * VectorFloats);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(1)>();
    asc_copy_ub2gm_align(gmZ, sums, Rows * sizeof(float));
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void RunFastSmallRowsFp32(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                            uint32_t rows, uint32_t cols, __gm__ const uint64_t *packPtr)
{
    uint32_t nr = rows;
    uint32_t rowStart = 0U;
    if (asc_get_block_num() != 1U) {
        const uint64_t pack = *packPtr;
        const uint32_t per = static_cast<uint32_t>(pack & 0xFFFFFU);
        const uint32_t rem = static_cast<uint32_t>((pack >> 20) & 0xFFU);
        const uint32_t workers = static_cast<uint32_t>((pack >> 28) & 0xFFU);
        const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
        if (bid >= workers) return;
        nr = per + (bid < rem ? 1U : 0U);
        if (nr == 0U) return;
        rowStart = bid * per + (bid < rem ? bid : rem);
    }

    const uint64_t inOff = static_cast<uint64_t>(rowStart) * cols;
    auto *gmA = reinterpret_cast<__gm__ float *>(a) + inOff;
    auto *gmB = reinterpret_cast<__gm__ float *>(b) + inOff;
    auto *gmC = reinterpret_cast<__gm__ float *>(c) + inOff;
    auto *gmY = reinterpret_cast<__gm__ float *>(y) + inOff;
    auto *gmZ = reinterpret_cast<__gm__ float *>(z) + rowStart;

    const uint32_t count = nr * cols;
    const uint32_t totalBytes = count * sizeof(float);
    auto *ubA = reinterpret_cast<__ubuf__ float *>(0ULL);
    auto *ubB = ubA + count;
    auto *ubC = ubB + count;
    auto *sums = ubC + count;

    asc_copy_gm2ub_align(ubB, gmB, totalBytes);
    asc_copy_gm2ub_align(ubC, gmC, totalBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_copy_gm2ub_align(ubA, gmA, totalBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    if (cols == 64U) {
        asc_mul(ubC, ubB, ubC, static_cast<uint8_t>(nr), 1, 1, 1, 8, 8, 8);
        asc_sync_pipe(PIPE_V);
        asc_repeat_reduce_sum(sums, ubC, static_cast<uint8_t>(nr), 1, 1, 8);
    } else {
        asc_mul(ubC, ubB, ubC, count);
        asc_sync_pipe(PIPE_V);
        asc_set_mask_norm();
        asc_set_vector_mask(0ULL, (1ULL << cols) - 1ULL);
        asc_repeat_reduce_sum(sums, ubC, static_cast<uint8_t>(nr), 1, 1, static_cast<uint16_t>(cols >> 3U));
        asc_set_vector_mask(~0ULL, ~0ULL);
        asc_set_mask_norm();
    }

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    if (cols == 64U) {
        asc_mul(ubA, ubA, ubB, static_cast<uint8_t>(nr), 1, 1, 1, 8, 8, 8);
    } else {
        asc_mul(ubA, ubA, ubB, count);
    }
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    asc_copy_ub2gm_align(gmY, ubA, totalBytes);
    asc_copy_ub2gm_align(gmZ, sums, nr * sizeof(float));
    asc_sync_pipe(PIPE_MTE3);
}

template <uint32_t Leaves, uint32_t Rows>
__aicore__ inline void RunAlignedFp16Leaf(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z)
{
    constexpr uint32_t cols = Leaves * 256U;
    constexpr uint32_t count = Rows * cols;
    constexpr uint32_t totalBytes = count * sizeof(half);
    auto *gmA = reinterpret_cast<__gm__ half *>(a);
    auto *gmB = reinterpret_cast<__gm__ half *>(b);
    auto *gmC = reinterpret_cast<__gm__ half *>(c);
    auto *gmY = reinterpret_cast<__gm__ half *>(y);
    auto *gmZ = reinterpret_cast<__gm__ half *>(z);
    const bool fastAligned = AllGmAligned32(gmA, gmB, gmC, gmY);

    constexpr uint32_t bufStride = ((count + 255U) & ~255U);
    auto *rawA = reinterpret_cast<__ubuf__ half *>(0ULL);
    auto *rawB = rawA + bufStride + 64U;
    auto *rawC = rawB + bufStride + 64U;
    auto *acc0 = reinterpret_cast<__ubuf__ float *>(rawC + bufStride + 64U);
    auto *acc1 = acc0 + Rows * 64U + 32U;
    auto *sums = acc1 + Rows * 64U;
    auto *outHalf = reinterpret_cast<__ubuf__ half *>(sums + 8U);

    CopyGm2UbFast(rawB, gmB, totalBytes, fastAligned);
    CopyGm2UbFast(rawC, gmC, totalBytes, fastAligned);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    CopyGm2UbFast(rawA, gmA, totalBytes, fastAligned);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

    asc_duplicate(acc0, 0.0f, static_cast<uint8_t>(Rows), 1, 8);
    asc_duplicate(acc1, 0.0f, static_cast<uint8_t>(Rows), 1, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_sync_pipe(PIPE_V);

    constexpr uint8_t stride = static_cast<uint8_t>(cols >> 4U);
    constexpr uint32_t fullVecs = Leaves * 4U;
    constexpr uint32_t split = fullVecs / 2U;
    #pragma unroll
    for (uint32_t v = 0U; v < split; v += 2U) {
        asc_fma(acc0, rawB + v * 64U, rawC + v * 64U, static_cast<uint8_t>(Rows), 1, 1, 1, 8, stride, stride);
        asc_fma(acc1, rawB + (v + 1U) * 64U, rawC + (v + 1U) * 64U, static_cast<uint8_t>(Rows),
                1, 1, 1, 8, stride, stride);
        asc_sync_pipe(PIPE_V);
    }

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    VecMulFp16(rawA, rawA, rawB, count);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    CopyUb2GmFast(gmY, rawA, totalBytes, fastAligned);

    #pragma unroll
    for (uint32_t v = split; v < fullVecs; v += 2U) {
        asc_fma(acc0, rawB + v * 64U, rawC + v * 64U, static_cast<uint8_t>(Rows), 1, 1, 1, 8, stride, stride);
        asc_fma(acc1, rawB + (v + 1U) * 64U, rawC + (v + 1U) * 64U, static_cast<uint8_t>(Rows),
                1, 1, 1, 8, stride, stride);
        asc_sync_pipe(PIPE_V);
    }

    VecAddFp32(acc0, acc0, acc1, Rows * 64U);
    asc_sync_pipe(PIPE_V);
    asc_repeat_reduce_sum(sums, acc0, static_cast<uint8_t>(Rows), 1, 1, 8);
    asc_sync_pipe(PIPE_V);
    asc_float2half_rn(outHalf, sums, Rows);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(1)>();
    asc_copy_ub2gm_align(gmZ, outHalf, Rows * sizeof(half));
    asc_sync_pipe(PIPE_MTE3);
}

// Asymmetric 2-active-core (Core 0 -> Z, Core 1 -> Y) pure-AIV ragged FP16 kernel with pre-issued prefix.
__aicore__ inline void RunFastRagged2RowFp16(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                             uint32_t rows, uint32_t cols, uint32_t bid)
{
    constexpr uint32_t FixedBufHalfs = 4176U;
    constexpr uint32_t PreElems = 1024U;
    constexpr uint32_t PreBytes = PreElems * sizeof(half);
    const uint32_t count = rows * cols;
    const uint32_t totalBytes = count * sizeof(half);
    const uint32_t remBytes = (totalBytes > PreBytes) ? (totalBytes - PreBytes) : 0U;

    if (bid == 0U) {
        auto *gmB = reinterpret_cast<__gm__ half *>(b);
        auto *gmC = reinterpret_cast<__gm__ half *>(c);
        auto *gmZ = reinterpret_cast<__gm__ half *>(z);
        auto *rawB = reinterpret_cast<__ubuf__ half *>(0ULL);
        auto *rawC = rawB + FixedBufHalfs;
        auto *acc = reinterpret_cast<__ubuf__ float *>(rawC + FixedBufHalfs);
        auto *sums = acc + rows * 64U;
        auto *outHalf = reinterpret_cast<__ubuf__ half *>(sums + 64U);

        if (remBytes != 0U) {
            asc_copy_gm2ub_align(rawB + PreElems, gmB + PreElems, remBytes);
            asc_copy_gm2ub_align(rawC + PreElems, gmC + PreElems, remBytes);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        }

        asc_duplicate(acc, 0.0f, static_cast<uint8_t>(rows), 1, 8);
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        asc_sync_pipe(PIPE_V);

        uint32_t splitRow = 0U;
        uint32_t splitOff = 0U;
        while (splitRow < rows && splitOff + cols <= PreElems) {
            ++splitRow;
            splitOff += cols;
        }
        const uint32_t remCols = cols & 63U;
        asc_set_mask_norm();
        if (splitRow > 0U) {
            for (uint32_t r = 0U, off = 0U; r < splitRow; ++r, off += cols) {
                const uint32_t base = off & ~15U;
                const uint32_t lead = off & 15U;
                asc_set_vector_mask(0ULL, ~0ULL << lead);
                asc_fma(acc + (r << 6U), rawB + base, rawC + base, 1U, 1, 1, 1, 8, 4, 4);
            }
            asc_sync_pipe(PIPE_V);
            for (uint32_t r = 0U, off = 0U; r < splitRow; ++r, off += cols) {
                const uint32_t base = (off & ~15U) + 64U;
                const uint32_t tail = remCols + (off & 15U);
                asc_set_vector_mask(0ULL, ~0ULL >> (64U - tail));
                asc_fma(acc + (r << 6U), rawB + base, rawC + base, 1U, 1, 1, 1, 8, 4, 4);
            }
        }
        if (remBytes != 0U) {
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        }
        if (splitRow < rows) {
            for (uint32_t r = splitRow, off = splitOff; r < rows; ++r, off += cols) {
                const uint32_t base = off & ~15U;
                const uint32_t lead = off & 15U;
                asc_set_vector_mask(0ULL, ~0ULL << lead);
                asc_fma(acc + (r << 6U), rawB + base, rawC + base, 1U, 1, 1, 1, 8, 4, 4);
            }
            asc_sync_pipe(PIPE_V);
            for (uint32_t r = splitRow, off = splitOff; r < rows; ++r, off += cols) {
                const uint32_t base = (off & ~15U) + 64U;
                const uint32_t tail = remCols + (off & 15U);
                asc_set_vector_mask(0ULL, ~0ULL >> (64U - tail));
                asc_fma(acc + (r << 6U), rawB + base, rawC + base, 1U, 1, 1, 1, 8, 4, 4);
            }
        }
        asc_sync_pipe(PIPE_V);
        asc_set_vector_mask(~0ULL, ~0ULL);

        asc_repeat_reduce_sum(sums, acc, static_cast<uint8_t>(rows), 1, 1, 8);
        asc_sync_pipe(PIPE_V);
        asc_float2half_rn(outHalf, sums, 1U, 1, 1, 4, 8);
        Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
        asc_copy_ub2gm_align(gmZ, outHalf, rows * sizeof(half));
        asc_sync_pipe(PIPE_MTE3);
        return;
    }

    auto *gmA = reinterpret_cast<__gm__ half *>(a);
    auto *gmB = reinterpret_cast<__gm__ half *>(b);
    auto *gmY = reinterpret_cast<__gm__ half *>(y);
    auto *rawA = reinterpret_cast<__ubuf__ half *>(0ULL);
    auto *rawB = rawA + FixedBufHalfs;
    const bool yAl = (reinterpret_cast<uint64_t>(gmY) & 31ULL) == 0ULL;

    if (remBytes != 0U) {
        asc_copy_gm2ub_align(rawA + PreElems, gmA + PreElems, remBytes);
        asc_copy_gm2ub_align(rawB + PreElems, gmB + PreElems, remBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    }

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_mul(rawA, rawA, rawB, static_cast<uint8_t>(PreElems >> 7U), 1, 1, 1, 8, 8, 8);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    CopyUb2GmFast(gmY, rawA, PreBytes, yAl);

    if (remBytes != 0U) {
        const uint32_t remPad = AlignUp(count - PreElems, 128U);
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        asc_mul(rawA + PreElems, rawA + PreElems, rawB + PreElems, static_cast<uint8_t>(remPad >> 7U), 1, 1, 1, 8, 8, 8);
        Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(1)>();
        asc_copy_ub2gm_align(gmY + PreElems, rawA + PreElems, remBytes);
    }
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void RunFastRowsFp16(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                       uint32_t rows, uint32_t cols, __gm__ const uint64_t *packPtr)
{
    uint32_t nr = rows;
    uint32_t rowStart = 0U;
    if (asc_get_block_num() != 1U) {
        const uint64_t pack = *packPtr;
        const uint32_t per = static_cast<uint32_t>(pack & 0xFFFFFU);
        const uint32_t rem = static_cast<uint32_t>((pack >> 20) & 0xFFU);
        const uint32_t workers = static_cast<uint32_t>((pack >> 28) & 0xFFU);
        const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
        if (bid >= workers) return;
        nr = per + (bid < rem ? 1U : 0U);
        if (nr == 0U) return;
        rowStart = bid * per + (bid < rem ? bid : rem);
    }

    const uint64_t inOff = static_cast<uint64_t>(rowStart) * cols;
    auto *gmA = reinterpret_cast<__gm__ half *>(a) + inOff;
    auto *gmB = reinterpret_cast<__gm__ half *>(b) + inOff;
    auto *gmC = reinterpret_cast<__gm__ half *>(c) + inOff;
    auto *gmY = reinterpret_cast<__gm__ half *>(y) + inOff;
    auto *gmZ = reinterpret_cast<__gm__ half *>(z) + rowStart;

    const uint32_t count = nr * cols;
    const uint32_t totalBytes = count * sizeof(half);

    if ((cols & 63U) == 0U) {
        auto *rawA = reinterpret_cast<__ubuf__ half *>(0ULL);
        auto *rawB = rawA + count;
        auto *rawC = rawB + count;
        auto *acc0 = reinterpret_cast<__ubuf__ float *>(rawC + count);
        auto *sums = acc0 + nr * 64U;
        auto *outHalf = reinterpret_cast<__ubuf__ half *>(sums + AlignUp(nr, 8U));

        asc_copy_gm2ub_align(rawA, gmA, totalBytes);
        asc_copy_gm2ub_align(rawB, gmB, totalBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        asc_copy_gm2ub_align(rawC, gmC, totalBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

        asc_duplicate(acc0, 0.0f, static_cast<uint8_t>(nr), 1, 8);
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        asc_mul(rawA, rawA, rawB, count);
        Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
        asc_copy_ub2gm_align(gmY, rawA, totalBytes);
        asc_set_mask_norm();
        asc_set_vector_mask(~0ULL, ~0ULL);

        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        asc_sync_pipe(PIPE_V);
        const uint8_t stride = static_cast<uint8_t>(cols >> 4U);
        const uint32_t fullVecs = cols >> 6U;
        for (uint32_t v = 0U; v < fullVecs; ++v) {
            asc_fma(acc0, rawB + v * 64U, rawC + v * 64U, static_cast<uint8_t>(nr),
                    1, 1, 1, 8, stride, stride);
            asc_sync_pipe(PIPE_V);
        }
        asc_repeat_reduce_sum(sums, acc0, static_cast<uint8_t>(nr), 1, 1, 8);
        asc_sync_pipe(PIPE_V);
        asc_float2half_rn(outHalf, sums, nr);
        Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(1)>();
        asc_copy_ub2gm_align(gmZ, outHalf, nr * sizeof(half));
        asc_sync_pipe(PIPE_MTE3);
        return;
    }

    const uint32_t countPad = AlignUp(count, 16U);
    const uint32_t bufPad = countPad + 64U;
    auto *rawA = reinterpret_cast<__ubuf__ half *>(0ULL);
    auto *rawB = rawA + countPad + 16U;
    auto *rawC = rawB + bufPad + 16U;
    auto *acc = reinterpret_cast<__ubuf__ float *>(rawC + bufPad + 16U);
    auto *sums = acc + nr * 64U;
    auto *outHalf = reinterpret_cast<__ubuf__ half *>(sums + AlignUp(nr, 8U));

    asc_copy_gm2ub_align(rawB, gmB, totalBytes);
    asc_copy_gm2ub_align(rawC, gmC, totalBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_copy_gm2ub_align(rawA, gmA, totalBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

    asc_duplicate(acc, 0.0f, static_cast<uint8_t>(nr), 1, 8);
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_sync_pipe(PIPE_V);
    FoldContigRowsFp16(acc, rawB, rawC, nr, cols);

    asc_repeat_reduce_sum(sums, acc, static_cast<uint8_t>(nr), 1, 1, 8);
    asc_sync_pipe(PIPE_V);
    asc_float2half_rn(outHalf, sums, nr);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    asc_mul(rawA, rawA, rawB, count);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    asc_copy_ub2gm_align(gmY, rawA, totalBytes);
    asc_copy_ub2gm_align(gmZ, outHalf, nr * sizeof(half));
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline uint64_t PackPhaseOffsets(uint32_t low, uint32_t high)
{
    return (static_cast<uint64_t>(high * sizeof(float)) << 32U) | (low * sizeof(float));
}

__aicore__ inline void BuildPhaseMasks56(__ubuf__ uint32_t *maskChunk, __ubuf__ uint32_t *maskRem,
                                         __ubuf__ float *haloB, __ubuf__ float *haloC,
                                         uint32_t maxNr, uint32_t rem)
{
    constexpr uint32_t Block = 8U;
    constexpr uint64_t ChunkBits = (1ULL << 56U) - 1ULL;
    const uint64_t remBits = (rem != 0U) ? ((1ULL << rem) - 1ULL) : 0ULL;
    asc_set_mask_norm();
    asc_set_vector_mask(0ULL, 0xffULL);
    asc_duplicate(haloB, 0.0f, 1U, 1, 8);
    asc_duplicate(haloC, 0.0f, 1U, 1, 8);
    asc_set_vector_mask(~0ULL, ~0ULL);
    asc_duplicate(maskChunk, 0U, static_cast<uint8_t>(maxNr), 1, 8);
    if (rem != 0U) {
        asc_duplicate(maskRem, 0U, static_cast<uint8_t>(maxNr), 1, 8);
    }
    asc_sync_pipe(PIPE_V);
    for (uint32_t r = 0U; r < maxNr; ++r) {
        asc_set_vector_mask(0ULL, ChunkBits << (Block - r));
        asc_duplicate(maskChunk + r * VectorFloats, 0xffffffffU, 1U, 1, 8);
        if (rem != 0U) {
            asc_set_vector_mask(0ULL, remBits << (Block - r));
            asc_duplicate(maskRem + r * VectorFloats, 0xffffffffU, 1U, 1, 8);
        }
    }
    asc_sync_pipe(PIPE_V);
    asc_set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void FmaFold56Pair(__ubuf__ float *baseB0, __ubuf__ float *baseC0, uint32_t nr0,
                                     __ubuf__ float *baseB1, __ubuf__ float *baseC1, uint32_t nr1,
                                     __ubuf__ float *s0a, __ubuf__ float *s1a,
                                     __ubuf__ float *s0b, __ubuf__ float *s1b,
                                     __ubuf__ uint32_t *maskChunk, __ubuf__ uint32_t *maskRem,
                                     __ubuf__ float *sumsOut,
                                     uint8_t sourceStride, uint32_t fullGroups, uint32_t rem)
{
    constexpr uint32_t Chunk = 56U;
    constexpr uint8_t StateStride = 8U;
    const uint8_t rep0 = static_cast<uint8_t>(nr0);
    const uint8_t rep1 = static_cast<uint8_t>(nr1);

    asc_mul(s0a, baseB0, baseC0, rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
    asc_mul(s1a, baseB0 + 2U * Chunk, baseC0 + 2U * Chunk, rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
    if (nr1 != 0U) {
        asc_mul(s0b, baseB1, baseC1, rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
        asc_mul(s1b, baseB1 + 2U * Chunk, baseC1 + 2U * Chunk, rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
    }
    asc_sync_pipe(PIPE_V);

    asc_fma(s0a, baseB0 + Chunk, baseC0 + Chunk, rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
    asc_fma(s1a, baseB0 + 3U * Chunk, baseC0 + 3U * Chunk, rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
    if (nr1 != 0U) {
        asc_fma(s0b, baseB1 + Chunk, baseC1 + Chunk, rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
        asc_fma(s1b, baseB1 + 3U * Chunk, baseC1 + 3U * Chunk, rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
    }
    asc_sync_pipe(PIPE_V);

    uint32_t g = 4U;
    for (; g + 1U < fullGroups; g += 2U) {
        asc_fma(s0a, baseB0 + g * Chunk, baseC0 + g * Chunk, rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
        asc_fma(s1a, baseB0 + (g + 1U) * Chunk, baseC0 + (g + 1U) * Chunk, rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
        if (nr1 != 0U) {
            asc_fma(s0b, baseB1 + g * Chunk, baseC1 + g * Chunk, rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
            asc_fma(s1b, baseB1 + (g + 1U) * Chunk, baseC1 + (g + 1U) * Chunk, rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
        }
        asc_sync_pipe(PIPE_V);
    }
    if (g < fullGroups) {
        asc_fma(s0a, baseB0 + g * Chunk, baseC0 + g * Chunk, rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
        if (nr1 != 0U) {
            asc_fma(s0b, baseB1 + g * Chunk, baseC1 + g * Chunk, rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
        }
        asc_sync_pipe(PIPE_V);
    }

    asc_add(s0a, s0a, s1a, rep0, 1, 1, 1, StateStride, StateStride, StateStride);
    if (nr1 != 0U) {
        asc_add(s0b, s0b, s1b, rep1, 1, 1, 1, StateStride, StateStride, StateStride);
    }
    asc_sync_pipe(PIPE_V);

    asc_and(reinterpret_cast<__ubuf__ uint16_t *>(s0a),
            reinterpret_cast<__ubuf__ uint16_t *>(s0a),
            reinterpret_cast<__ubuf__ uint16_t *>(maskChunk),
            rep0, 1, 1, 1, 8, 8, 8);
    if (nr1 != 0U) {
        asc_and(reinterpret_cast<__ubuf__ uint16_t *>(s0b),
                reinterpret_cast<__ubuf__ uint16_t *>(s0b),
                reinterpret_cast<__ubuf__ uint16_t *>(maskChunk),
                rep1, 1, 1, 1, 8, 8, 8);
    }
    if (rem != 0U) {
        asc_mul(s1a, baseB0 + fullGroups * Chunk, baseC0 + fullGroups * Chunk,
                rep0, 1, 1, 1, StateStride, sourceStride, sourceStride);
        if (nr1 != 0U) {
            asc_mul(s1b, baseB1 + fullGroups * Chunk, baseC1 + fullGroups * Chunk,
                    rep1, 1, 1, 1, StateStride, sourceStride, sourceStride);
        }
        asc_sync_pipe(PIPE_V);
        asc_and(reinterpret_cast<__ubuf__ uint16_t *>(s1a),
                reinterpret_cast<__ubuf__ uint16_t *>(s1a),
                reinterpret_cast<__ubuf__ uint16_t *>(maskRem),
                rep0, 1, 1, 1, 8, 8, 8);
        if (nr1 != 0U) {
            asc_and(reinterpret_cast<__ubuf__ uint16_t *>(s1b),
                    reinterpret_cast<__ubuf__ uint16_t *>(s1b),
                    reinterpret_cast<__ubuf__ uint16_t *>(maskRem),
                    rep1, 1, 1, 1, 8, 8, 8);
        }
        asc_sync_pipe(PIPE_V);
        asc_add(s0a, s0a, s1a, rep0, 1, 1, 1, 8, 8, 8);
        if (nr1 != 0U) {
            asc_add(s0b, s0b, s1b, rep1, 1, 1, 1, 8, 8, 8);
        }
    }
    asc_sync_pipe(PIPE_V);
    asc_repeat_reduce_sum(sumsOut, s0a, rep0, 1, 1, 8);
    if (nr1 != 0U) {
        asc_repeat_reduce_sum(sumsOut + 8U, s0b, rep1, 1, 1, 8);
    }
}

__aicore__ inline void RunPhaseFoldFp32(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                        uint32_t rows, uint32_t cols)
{
    constexpr uint32_t Block = 8U;
    constexpr uint32_t RowSlots = 16U;
    constexpr uint32_t HalfSlots = 8U;
    constexpr uint32_t Chunk = 56U;

    const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
    const uint32_t rowStart = bid * RowSlots;
    if (rowStart >= rows) return;
    const uint32_t nr = Min(RowSlots, rows - rowStart);
    const uint32_t nr0 = Min(HalfSlots, nr);
    const uint32_t nr1 = nr - nr0;

    const uint64_t inOff = static_cast<uint64_t>(rowStart) * cols;
    const uint32_t count = nr * cols;
    const uint32_t countPad = AlignUp(count, VectorFloats);
    const uint32_t countBg = AlignUp(countPad, 128U);
    const uint32_t mulRepsU = countPad >> 6U;
    const uint32_t bytes = count * sizeof(float);

    auto *gmA = reinterpret_cast<__gm__ float *>(a) + inOff;
    auto *gmB = reinterpret_cast<__gm__ float *>(b) + inOff;
    auto *gmC = reinterpret_cast<__gm__ float *>(c) + inOff;
    auto *gmY = reinterpret_cast<__gm__ float *>(y) + inOff;
    auto *gmZ = reinterpret_cast<__gm__ float *>(z) + rowStart;
    const bool ioAligned = ((bytes & 31U) == 0U) && AllGmAligned32(gmA, gmB, gmC, gmY);

    const uint8_t sourceStride = static_cast<uint8_t>((cols + 1U) / Block);
    const uint32_t fullGroups = cols / Chunk;
    const uint32_t rem = cols - fullGroups * Chunk;

    // Place ubA at +0 mod 512, ubB at +256 mod 512, ubC at +384 mod 512 (with 8-float halos directly before B/C).
    auto *ubA = reinterpret_cast<__ubuf__ float *>(0ULL);
    auto *haloB = ubA + countBg + 56U;
    auto *ubB = haloB + Block;
    auto *haloC = ubB + countBg + 24U;
    auto *ubC = haloC + Block;
    auto *s0a = reinterpret_cast<__ubuf__ float *>(
        ((reinterpret_cast<uint64_t>(ubC + countBg + VectorFloats) + 511ULL) & ~511ULL));
    auto *s1a = s0a + HalfSlots * VectorFloats + 32U;
    auto *s0b = s1a + HalfSlots * VectorFloats + 96U;
    auto *s1b = s0b + HalfSlots * VectorFloats + 32U;
    auto *maskChunk = reinterpret_cast<__ubuf__ uint32_t *>(s1b + HalfSlots * VectorFloats);
    auto *maskRem = maskChunk + HalfSlots * VectorFloats;
    auto *sums = reinterpret_cast<__ubuf__ float *>(maskRem + HalfSlots * VectorFloats);

    CopyGm2UbFast(ubA, gmA, bytes, ioAligned);
    CopyGm2UbFast(ubB, gmB, bytes, ioAligned);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    CopyGm2UbFast(ubC, gmC, bytes, ioAligned);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

    BuildPhaseMasks56(maskChunk, maskRem, haloB, haloC, nr0, rem);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    if (mulRepsU <= 255U) {
        asc_mul(ubA, ubA, ubB, static_cast<uint8_t>(mulRepsU), 1, 1, 1, 8, 8, 8);
    } else {
        VecMulFp32(ubA, ubA, ubB, count);
    }
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    CopyUb2GmFast(gmY, ubA, bytes, ioAligned);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    FmaFold56Pair(ubB - Block, ubC - Block, nr0,
                  ubB + HalfSlots * cols - Block, ubC + HalfSlots * cols - Block, nr1,
                  s0a, s1a, s0b, s1b, maskChunk, maskRem, sums,
                  sourceStride, fullGroups, rem);

    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(1)>();
    if (nr == RowSlots && ((reinterpret_cast<uint64_t>(gmZ) & 31ULL) == 0ULL)) {
        asc_copy_ub2gm(gmZ, sums, RowSlots * sizeof(float));
    } else {
        asc_copy_ub2gm_align(gmZ, sums, nr * sizeof(float));
    }
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void ReduceRowsTree(__ubuf__ float *buf, uint32_t nr, uint32_t cols)
{
    uint32_t active = nr;
    while (active > 1U) {
        const uint32_t half = active >> 1U;
        const uint32_t odd = active & 1U;
        VecAddFp32(buf, buf, buf + (half + odd) * cols, half * cols);
        active = half + odd;
        if (active > 1U) {
            asc_sync_pipe(PIPE_V);
        }
    }
}

template <uint32_t StrideFloats, uint32_t S>
__aicore__ inline void FoldPow2Rows(__ubuf__ float *buf)
{
    if constexpr (S >= 1U) {
        asc_add(buf, buf, buf + S * StrideFloats, static_cast<uint8_t>(S), 1, 1, 1, 8, 8, 8);
        if constexpr (S > 1U) {
            asc_sync_pipe(PIPE_V);
            FoldPow2Rows<StrideFloats, (S >> 1U)>(buf);
        }
    }
}

template <uint32_t Rows, uint32_t Cols>
__aicore__ inline void RunColsSingleFp32Const(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z)
{
    static_assert(Cols == 64U && Rows >= 32U && Rows < 64U);
    constexpr uint32_t YWorkers = 8U;
    const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());

    if (bid == 0U) {
        constexpr uint32_t P = 32U;
        constexpr uint32_t Tail = Rows - P;
        constexpr uint32_t totalElems = Rows * Cols;
        constexpr uint32_t strideElems = totalElems + 8U;
        constexpr uint32_t totalBytes = totalElems * sizeof(float);

        auto *gmB = reinterpret_cast<__gm__ float *>(b);
        auto *gmC = reinterpret_cast<__gm__ float *>(c);
        auto *gmZ = reinterpret_cast<__gm__ float *>(z);
        const bool fastBc = AllGmAligned32(gmB, gmC, gmZ, gmZ);
        auto *ubB = reinterpret_cast<__ubuf__ float *>(0ULL);
        auto *ubC = ubB + strideElems;

        CopyGm2UbFast(ubB, gmB, totalBytes, fastBc);
        CopyGm2UbFast(ubC, gmC, totalBytes, fastBc);
        Handoff<PIPE_MTE2, PIPE_V, static_cast<event_t>(0)>();

        asc_mul(ubC, ubB, ubC, static_cast<uint8_t>(P), 1, 1, 1, 8, 8, 8);
        if constexpr (Tail > 0U) {
            asc_sync_pipe(PIPE_V);
            asc_fma(ubC, ubB + P * Cols, ubC + P * Cols, static_cast<uint8_t>(Tail), 1, 1, 1, 8, 8, 8);
        }
        asc_sync_pipe(PIPE_V);
        FoldPow2Rows<Cols, (P >> 1U)>(ubC);
        Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
        CopyUb2GmFast(gmZ, ubC, Cols * sizeof(float), fastBc);
        asc_sync_pipe(PIPE_MTE3);
        return;
    }

    if (bid > YWorkers) return;
    const uint32_t w = bid - 1U;
    constexpr uint32_t per = Rows / YWorkers;
    constexpr uint32_t rem = Rows % YWorkers;
    const uint32_t nr = per + (w < rem ? 1U : 0U);
    const uint32_t rowStart = w * per + (w < rem ? w : rem);
    const uint64_t off = static_cast<uint64_t>(rowStart) * Cols;
    const uint32_t bytes = nr * Cols * sizeof(float);

    auto *gmA = reinterpret_cast<__gm__ float *>(a) + off;
    auto *gmB = reinterpret_cast<__gm__ float *>(b) + off;
    auto *gmY = reinterpret_cast<__gm__ float *>(y) + off;
    const bool fastAl = AllGmAligned32(gmA, gmB, gmY, gmY);
    auto *ubA = reinterpret_cast<__ubuf__ float *>(0ULL);
    auto *ubB = ubA + nr * Cols;

    CopyGm2UbFast(ubA, gmA, bytes, fastAl);
    CopyGm2UbFast(ubB, gmB, bytes, fastAl);
    Handoff<PIPE_MTE2, PIPE_V, static_cast<event_t>(0)>();
    asc_mul(ubA, ubA, ubB, static_cast<uint8_t>(nr), 1, 1, 1, 8, 8, 8);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    CopyUb2GmFast(gmY, ubA, bytes, fastAl);
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void RunColsPipelinedFp32(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                            uint32_t rows, uint32_t cols)
{
    auto *gmA = reinterpret_cast<__gm__ float *>(a);
    auto *gmB = reinterpret_cast<__gm__ float *>(b);
    auto *gmC = reinterpret_cast<__gm__ float *>(c);
    auto *gmY = reinterpret_cast<__gm__ float *>(y);
    auto *gmZ = reinterpret_cast<__gm__ float *>(z);

    const uint32_t p = LargestPow2Less(rows);
    const uint32_t tail = rows - p;
    const uint32_t n0 = p * cols;
    const uint32_t n1 = tail * cols;
    const uint32_t p0 = n0 + 8U;
    const uint32_t p1 = n1 + 8U;
    const uint32_t bytes0 = n0 * sizeof(float);
    const uint32_t bytes1 = n1 * sizeof(float);

    auto *ubA0 = reinterpret_cast<__ubuf__ float *>(0ULL);
    auto *ubB0 = ubA0 + p0;
    auto *ubC0 = ubB0 + p0;
    auto *ubA1 = ubC0 + p0;
    auto *ubB1 = ubA1 + p1;
    auto *ubC1 = ubB1 + p1;

    asc_copy_gm2ub_align(ubA0, gmA, bytes0);
    asc_copy_gm2ub_align(ubB0, gmB, bytes0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_copy_gm2ub_align(ubC0, gmC, bytes0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

    asc_copy_gm2ub_align(ubA1, gmA + n0, bytes1);
    asc_copy_gm2ub_align(ubB1, gmB + n0, bytes1);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
    asc_copy_gm2ub_align(ubC1, gmC + n0, bytes1);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    VecMulFp32(ubA0, ubA0, ubB0, n0);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    asc_copy_ub2gm_align(gmY, ubA0, bytes0);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    VecMulFp32(ubC0, ubB0, ubC0, n0);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
    VecMulFp32(ubA1, ubA1, ubB1, n1);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(1)>();
    asc_copy_ub2gm_align(gmY + n0, ubA1, bytes1);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
    asc_sync_pipe(PIPE_V);
    VecFmaFp32(ubC0, ubB1, ubC1, n1);
    asc_sync_pipe(PIPE_V);
    ReduceRowsTree(ubC0, p, cols);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(2)>();
    asc_copy_ub2gm_align(gmZ, ubC0, cols * sizeof(float));
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void AccumHalfFma(__ubuf__ float *acc, __ubuf__ half *b, __ubuf__ half *c,
                                    uint32_t n, uint32_t accVecs)
{
    const uint32_t accElems = accVecs * 64U;
    uint32_t off = 0U;
    for (; off + accElems <= n; off += accElems) {
        asc_fma(acc, b + off, c + off, static_cast<uint8_t>(accVecs), 1, 1, 1, 8, 4, 4);
        asc_sync_pipe(PIPE_V);
    }
    const uint32_t remVecs = (n - off) >> 6U;
    if (remVecs != 0U) {
        asc_fma(acc, b + off, c + off, static_cast<uint8_t>(remVecs), 1, 1, 1, 8, 4, 4);
        asc_sync_pipe(PIPE_V);
        off += remVecs << 6U;
    }
    const uint32_t tail = n - off;
    if (tail != 0U) {
        asc_set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        asc_fma(acc, b + off, c + off, static_cast<uint8_t>(1U), 1, 1, 1, 8, 4, 4);
        asc_set_vector_mask(~0ULL, ~0ULL);
        asc_sync_pipe(PIPE_V);
    }
}

__aicore__ inline void RunFastAllFp16(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z, uint32_t total)
{
    auto *gmA = reinterpret_cast<__gm__ half *>(a);
    auto *gmB = reinterpret_cast<__gm__ half *>(b);
    auto *gmC = reinterpret_cast<__gm__ half *>(c);
    auto *gmY = reinterpret_cast<__gm__ half *>(y);
    auto *gmZ = reinterpret_cast<__gm__ half *>(z);

    const uint32_t bnum = static_cast<uint32_t>(asc_get_block_num());
    const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());

    if (bid == 0U && bnum > 1U) {
        constexpr uint32_t n0 = 6144U;
        constexpr uint32_t p0 = n0 + 64U;
        const uint32_t n1 = total - n0;
        const uint32_t p1 = (n1 != 0U) ? (AlignUp(n1, 256U) + 64U) : 0U;

        auto *rawB0 = reinterpret_cast<__ubuf__ half *>(0ULL);
        auto *rawC0 = rawB0 + p0;
        auto *rawB1 = rawC0 + p0;
        auto *rawC1 = rawB1 + p1;
        auto *acc = reinterpret_cast<__ubuf__ float *>(((reinterpret_cast<uint64_t>(rawC1 + p1) + 511ULL) & ~511ULL) + 384ULL);
        auto *sum = acc + 2048U;
        auto *outHalf = reinterpret_cast<__ubuf__ half *>(sum + 8U);

        if (n1 != 0U) {
            asc_copy_gm2ub_align(rawB1, gmB + n0, n1 * sizeof(half));
            asc_copy_gm2ub_align(rawC1, gmC + n0, n1 * sizeof(half));
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        }

        asc_duplicate(acc, 0.0f, static_cast<uint8_t>(32U), 1, 8);
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        asc_sync_pipe(PIPE_V);
        asc_fma(acc, rawB0, rawC0, static_cast<uint8_t>(32U), 1, 1, 1, 8, 4, 4);
        asc_sync_pipe(PIPE_V);
        asc_fma(acc, rawB0 + 2048U, rawC0 + 2048U, static_cast<uint8_t>(32U), 1, 1, 1, 8, 4, 4);
        asc_sync_pipe(PIPE_V);
        asc_fma(acc, rawB0 + 4096U, rawC0 + 4096U, static_cast<uint8_t>(32U), 1, 1, 1, 8, 4, 4);

        if (n1 != 0U) {
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
            asc_sync_pipe(PIPE_V);
            AccumHalfFma(acc, rawB1, rawC1, n1, 32U);
        } else {
            asc_sync_pipe(PIPE_V);
        }

        for (uint32_t v = 16U; v >= 1U; v >>= 1U) {
            asc_add(acc, acc, acc + (v << 6U), static_cast<uint8_t>(v), 1, 1, 1, 8, 8, 8);
            asc_sync_pipe(PIPE_V);
        }
        asc_repeat_reduce_sum(sum, acc, 1U, 1, 1, 8);
        asc_sync_pipe(PIPE_V);
        asc_float2half_rn(outHalf, sum, 1U);
        Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
        asc_copy_ub2gm_align(gmZ, outHalf, sizeof(half));
        asc_sync_pipe(PIPE_MTE3);
        return;
    }

    if (bnum > 1U) {
        const uint32_t yWorkers = bnum - 1U;
        const uint32_t w = bid - 1U;
        const uint32_t chunk = AlignUp(DivUp(total, yWorkers), 16U);
        const uint32_t start = w * chunk;
        if (start >= total) return;
        const uint32_t cnt = Min(chunk, total - start);
        const uint32_t bytes = cnt * sizeof(half);
        const uint32_t padCnt = AlignUp(cnt, 128U);
        auto *ubA = reinterpret_cast<__ubuf__ half *>(0ULL);
        auto *ubB = ubA + AlignUp(cnt, 256U) + 64U;
        auto *sA = gmA + start;
        auto *sB = gmB + start;
        auto *dY = gmY + start;
        const bool fastAl = ((bytes & 31U) == 0U) &&
                            (((reinterpret_cast<uint64_t>(sA) | reinterpret_cast<uint64_t>(sB) |
                               reinterpret_cast<uint64_t>(dY)) & 31ULL) == 0ULL);

        CopyGm2UbFast(ubA, sA, bytes, fastAl);
        CopyGm2UbFast(ubB, sB, bytes, fastAl);
        Handoff<PIPE_MTE2, PIPE_V, static_cast<event_t>(0)>();
        VecMulFp16(ubA, ubA, ubB, padCnt);
        Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
        CopyUb2GmFast(dY, ubA, bytes, fastAl);
        asc_sync_pipe(PIPE_MTE3);
        return;
    }

    constexpr uint32_t n0 = 4096U;
    constexpr uint32_t p0 = n0 + 16U;
    const uint32_t n1 = total - n0;
    const uint32_t p1 = AlignUp(n1, 64U) + 16U;

    auto *rawA0 = reinterpret_cast<__ubuf__ half *>(0ULL);
    auto *rawB0 = rawA0 + p0;
    auto *rawC0 = rawB0 + p0;
    auto *rawA1 = rawC0 + p0;
    auto *rawB1 = rawA1 + p1;
    auto *rawC1 = rawB1 + p1;
    auto *acc = reinterpret_cast<__ubuf__ float *>(rawC1 + p1);
    auto *sum = acc + 4096U;
    auto *outHalf = reinterpret_cast<__ubuf__ half *>(sum + 8U);

    asc_copy_gm2ub_align(rawB0, gmB, n0 * sizeof(half));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_copy_gm2ub_align(rawC0, gmC, n0 * sizeof(half));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

    asc_copy_gm2ub_align(rawA1, gmA + n0, n1 * sizeof(half));
    asc_copy_gm2ub_align(rawB1, gmB + n0, n1 * sizeof(half));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
    asc_copy_gm2ub_align(rawC1, gmC + n0, n1 * sizeof(half));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));

    asc_duplicate(acc, 0.0f, static_cast<uint8_t>(64U), 1, 8);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_mul(rawA0, rawA0, rawB0, static_cast<uint8_t>(32U), 1, 1, 1, 8, 8, 8);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(0)>();
    asc_copy_ub2gm_align(gmY, rawA0, n0 * sizeof(half));

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    asc_sync_pipe(PIPE_V);
    asc_fma(acc, rawB0, rawC0, static_cast<uint8_t>(64U), 1, 1, 1, 8, 4, 4);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
    asc_mul(rawA1, rawA1, rawB1, n1);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(1)>();
    asc_copy_ub2gm_align(gmY + n0, rawA1, n1 * sizeof(half));
    asc_set_mask_norm();
    asc_set_vector_mask(~0ULL, ~0ULL);

    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
    asc_sync_pipe(PIPE_V);
    AccumHalfFma(acc, rawB1, rawC1, n1, 64U);

    for (uint32_t v = 32U; v >= 1U; v >>= 1U) {
        asc_add(acc, acc, acc + (v << 6U), static_cast<uint8_t>(v), 1, 1, 1, 8, 8, 8);
        asc_sync_pipe(PIPE_V);
    }
    asc_repeat_reduce_sum(sum, acc, 1U, 1, 1, 8);
    asc_sync_pipe(PIPE_V);
    asc_float2half_rn(outHalf, sum, 1U);
    Handoff<PIPE_V, PIPE_MTE3, static_cast<event_t>(2)>();
    asc_copy_ub2gm_align(gmZ, outHalf, sizeof(half));
    asc_sync_pipe(PIPE_MTE3);
}

template<typename T> class PackedHalfStream {
public:
    __aicore__ inline void Init(GM_ADDR a,GM_ADDR b,GM_ADDR c,GM_ADDR y,GM_ADDR z,
                               const PackedRowPlan* td)
    {
        static_assert(sizeof(T)==2,"FP16 row pipeline");
        t=td;cap=t->ubFactor;prepared=Min(t->rows,Min(t->rowBatch,cap/t->cols));
        rowPitch=(prepared+7U)/8U*8U;
        x0=(__gm__ T*)a;x1=(__gm__ T*)b;x2=(__gm__ T*)c;
        out0=(__gm__ T*)y;out1=(__gm__ T*)z;
        uint64_t p=(uint64_t)cap*10U;
        f0=(__ubuf__ float*)p;p+=cap*4U;
        f2=(__ubuf__ float*)p;p+=cap*4U;f1=nullptr;
        state=(__ubuf__ float*)p;p+=16U*rowPitch*4U;
        indices=(__ubuf__ uint32_t*)p;p+=16U*rowPitch*4U;
        sums=(__ubuf__ float*)p;
        for(uint32_t row=0;row<8U;++row)indices[row]=row<prepared?row*t->cols*4U:0U;
        asc_sync();
        for(uint32_t filled=8U;filled<rowPitch;){
            const uint32_t n=Min(filled,rowPitch-filled);
            asc_add_scalar((__ubuf__ int32_t*)(indices+filled),(__ubuf__ int32_t*)indices,
                           (int32_t)(filled*t->cols*4U),n);asc_sync_pipe(PIPE_V);filled+=n;
        }
        for(uint32_t columns=1U;columns<16U;columns*=2U){
            asc_add_scalar((__ubuf__ int32_t*)(indices+columns*rowPitch),
                           (__ubuf__ int32_t*)indices,(int32_t)(columns*4U),columns*rowPitch);
            asc_sync_pipe(PIPE_V);
        }
    }
    __aicore__ inline void Process()
    {
        const bool serial=(((uint64_t)out0|(uint64_t)out1)&511U)!=0U;
        const uint32_t bid=asc_get_block_idx(),owned=128U/sizeof(T);
        const uint32_t groups=(t->rows+owned-1U)/owned;
        uint32_t row=serial?(bid?t->rows:0U):groups*bid/t->usedCores*owned;
        const uint32_t end=serial?t->rows:Min(t->rows,groups*(bid+1U)/t->usedCores*owned);
        if(row>=end)return;
        asc_sync();CopyInputs(0U,row,Min(prepared,end-row));Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t iteration=0U;
        for(;row<end;row+=prepared,++iteration){
            const uint32_t slot=iteration&1U,nr=Min(prepared,end-row),count=nr*t->cols;
            Event<PIPE_MTE2,PIPE_V,true>(slot);
            const uint32_t next=row+nr;
            if(next<end){
                const uint32_t other=slot^1U;
                if(iteration)Event<PIPE_MTE3,PIPE_MTE2,true>(other);
                CopyPartners(other,next,Min(prepared,end-next));
            }
            const uint64_t base=(uint64_t)cap*(slot?6U:2U),off=(uint64_t)row*t->cols;
            __ubuf__ T* raw0=(__ubuf__ T*)0U;
            __ubuf__ T* raw1=(__ubuf__ T*)base;
            __ubuf__ T* raw2=(__ubuf__ T*)(base+(uint64_t)cap*2U);
            asc_half2float(f0,raw0,count);asc_half2float(f2,raw1,count);
            asc_sync_pipe(PIPE_V);asc_mul(f0,f0,f2,count);asc_sync_pipe(PIPE_V);
            asc_float2half_rn(raw0,f0,count);asc_sync_pipe(PIPE_V);
            Event<PIPE_V,PIPE_MTE3,false>(slot);Event<PIPE_V,PIPE_MTE3,true>(slot);
            asc_copy_ub2gm_align(out0+off,raw0,count*2U);
            if(next<end){
                asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));
                CopyA(next,Min(prepared,end-next));Event<PIPE_MTE2,PIPE_V,false>(slot^1U);
            }
            asc_half2float(f0,raw2,count);asc_sync_pipe(PIPE_V);
            asc_mul(f2,f2,f0,count);asc_sync_pipe(PIPE_V);
            f1=(__ubuf__ float*)raw1;
            if(nr<prepared){
                const uint32_t begin=count/8U*8U,next=(count+7U)/8U*8U;
                if(count%8U){
                    const uint64_t mask=0xffULL&~((1ULL<<(count%8U))-1ULL);
                    asc_set_mask_norm();asc_set_vector_mask(0,mask);
                    asc_duplicate(f2+begin,0.0f,(uint8_t)1,1,8);asc_sync_pipe(PIPE_V);
                    asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();
                }
                if(next<prepared*t->cols){asc_duplicate(f2+next,0.0f,prepared*t->cols-next);asc_sync_pipe(PIPE_V);}
            }
            asc_duplicate(state,0.0f,16U*rowPitch);asc_sync_pipe(PIPE_V);
            const uint32_t bulk=t->cols/16U*16U;
            const uint32_t groupSize=16U*rowPitch;
            const uint32_t groupsPerGather=cap/groupSize;
            for(uint32_t col=0;col<bulk;){
                const uint32_t groups=Min(groupsPerGather,(bulk-col)/16U);
                GatherGroups(col,groups);
                for(uint32_t g=0;g<groups;++g){
                    asc_add(state,state,f1+g*groupSize,groupSize);asc_sync_pipe(PIPE_V);
                }
                col+=groups*16U;
            }
            const uint32_t quadGroups=(t->cols-bulk)/4U;
            if(quadGroups){
                Gather(bulk,quadGroups*4U*rowPitch);
                for(uint32_t g=0;g<quadGroups;++g){
                    asc_add(state,state,f1+g*4U*rowPitch,4U*rowPitch);asc_sync_pipe(PIPE_V);
                }
            }
            for(uint32_t stream=1;stream<4U;++stream){
                asc_add(state,state,state+stream*4U*rowPitch,4U*rowPitch);asc_sync_pipe(PIPE_V);
            }
            asc_duplicate(sums,0.0f,rowPitch);asc_sync_pipe(PIPE_V);
            const uint32_t scalarTail=t->cols%4U;
            if(scalarTail){
                Gather(t->cols/4U*4U,scalarTail*rowPitch);
                for(uint32_t i=0;i<scalarTail;++i){
                    asc_add(sums,sums,f1+i*rowPitch,nr);asc_sync_pipe(PIPE_V);
                }
            }
            for(uint32_t lane=0;lane<4U;++lane){
                asc_add(sums,sums,state+lane*rowPitch,nr);asc_sync_pipe(PIPE_V);
            }
            asc_float2half_rn(raw1,sums,nr);asc_sync_pipe(PIPE_V);
            Event<PIPE_V,PIPE_MTE3,false>(slot);Event<PIPE_V,PIPE_MTE3,true>(slot);
            asc_copy_ub2gm_align(out1+row,raw1,nr*2U);
            if(row+2U*prepared<end)Event<PIPE_MTE3,PIPE_MTE2,false>(slot);
        }
        asc_sync();
    }
private:
    template<pipe_t Source,pipe_t Destination,bool Wait>
    __aicore__ inline void Event(uint32_t slot)
    {
        if(slot){
            if constexpr(Wait)asc_sync_wait(Source,Destination,static_cast<event_t>(1));
            else asc_sync_notify(Source,Destination,static_cast<event_t>(1));
        }else{
            if constexpr(Wait)asc_sync_wait(Source,Destination,static_cast<event_t>(0));
            else asc_sync_notify(Source,Destination,static_cast<event_t>(0));
        }
    }
    __aicore__ inline void CopyA(uint32_t row,uint32_t nr){asc_copy_gm2ub_align((__ubuf__ T*)0U,x0+(uint64_t)row*t->cols,nr*t->cols*2U);}
    __aicore__ inline void CopyPartners(uint32_t slot,uint32_t row,uint32_t nr){
        const uint64_t base=(uint64_t)cap*(slot?6U:2U),off=(uint64_t)row*t->cols;const uint32_t bytes=nr*t->cols*2U;
        asc_copy_gm2ub_align((__ubuf__ T*)base,x1+off,bytes);asc_copy_gm2ub_align((__ubuf__ T*)(base+(uint64_t)cap*2U),x2+off,bytes);
    }
    __aicore__ inline void CopyInputs(uint32_t slot,uint32_t row,uint32_t nr){CopyA(row,nr);CopyPartners(slot,row,nr);}
    __aicore__ inline uint32_t Min(uint32_t a,uint32_t b){return a<b?a:b;}
    __aicore__ inline void Gather(uint32_t col,uint32_t count)
    {
        asc_add_scalar((__ubuf__ int32_t*)f0,(__ubuf__ int32_t*)indices,(int32_t)(col*4U),count);
        asc_sync_pipe(PIPE_V);asc_gather(f1,f2,(__ubuf__ uint32_t*)f0,count);asc_sync_pipe(PIPE_V);
    }
    __aicore__ inline void GatherGroups(uint32_t col,uint32_t groups)
    {
        const uint32_t size=16U*rowPitch;
        for(uint32_t g=0;g<groups;++g){
            asc_add_scalar((__ubuf__ int32_t*)(f0+g*size),(__ubuf__ int32_t*)indices,
                           (int32_t)((col+g*16U)*4U),size);
        }
        asc_sync_pipe(PIPE_V);
        asc_gather(f1,f2,(__ubuf__ uint32_t*)f0,groups*size);asc_sync_pipe(PIPE_V);
    }

    const PackedRowPlan* t;
    uint32_t cap,prepared,rowPitch;
    __gm__ T *x0,*x1,*x2,*out0,*out1;
    __ubuf__ float *f0,*f1,*f2,*state,*sums;
    __ubuf__ uint32_t* indices;
};

} // namespace cmg

#endif
