#ifndef CMG_STREAM_ROWS_H
#define CMG_STREAM_ROWS_H

namespace cmg {

struct StreamRowPlan {
    uint32_t rows, cols, usedCores, ubFactor, rowBatch, totalNum, outputCacheRows;
};

template<bool BypassInput>
class DoubleFmaHalfRows {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                const StreamRowPlan *td)
    {
        t = td;
        cap = t->ubFactor;
        prepared = t->rowBatch;
        x0 = reinterpret_cast<__gm__ half *>(a);
        x1 = reinterpret_cast<__gm__ half *>(b);
        x2 = reinterpret_cast<__gm__ half *>(c);
        out0 = reinterpret_cast<__gm__ half *>(y);
        normalOut0 = out0;
        out1 = reinterpret_cast<__gm__ half *>(z);
        aligned32 = ((reinterpret_cast<uint64_t>(a) | reinterpret_cast<uint64_t>(b) |
                      reinterpret_cast<uint64_t>(c) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL;
        out1Aligned32 = (reinterpret_cast<uint64_t>(z) & 31ULL) == 0ULL;
        mixedCache = false;
        if constexpr (!BypassInput) {
            if (static_cast<uint64_t>(t->totalNum) * sizeof(half) >= 2ULL * 1024ULL * 1024ULL) {
                AscendC::GlobalTensor<half> aGm, bGm, cGm;
                aGm.SetGlobalBuffer(x0, t->totalNum);
                bGm.SetGlobalBuffer(x1, t->totalNum);
                cGm.SetGlobalBuffer(x2, t->totalNum);
                aGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                bGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                cGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                x0 = const_cast<__gm__ half *>(aGm.GetPhyAddr());
                x1 = const_cast<__gm__ half *>(bGm.GetPhyAddr());
                x2 = const_cast<__gm__ half *>(cGm.GetPhyAddr());
            }
        }
        if constexpr (BypassInput) {
            AscendC::GlobalTensor<half> aGm, bGm, cGm, yGm;
            aGm.SetGlobalBuffer(x0, t->totalNum);
            bGm.SetGlobalBuffer(x1, t->totalNum);
            cGm.SetGlobalBuffer(x2, t->totalNum);
            yGm.SetGlobalBuffer(out0, t->totalNum);
            aGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            bGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            cGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            yGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            x0 = const_cast<__gm__ half *>(aGm.GetPhyAddr());
            x1 = const_cast<__gm__ half *>(bGm.GetPhyAddr());
            x2 = const_cast<__gm__ half *>(cGm.GetPhyAddr());
            out0 = const_cast<__gm__ half *>(yGm.GetPhyAddr());
            mixedCache = ((reinterpret_cast<uint64_t>(y) & 511ULL) == 0ULL);
        }

        rawA = reinterpret_cast<__ubuf__ half *>(0ULL);
        if constexpr (BypassInput) {
            bufBytes = (static_cast<uint64_t>(cap) * 2ULL + 511ULL) & ~511ULL;
            uint64_t p = 5ULL * bufBytes + 1408ULL;
            acc = reinterpret_cast<__ubuf__ float *>(p);
            p += static_cast<uint64_t>(prepared) * 4U * 256U;
            slotStride = (prepared <= 8U) ? 8U : 16U;
            zMaxSlots = 256U / slotStride;
            contigZ = (prepared == slotStride);
            zSlotsBuf = reinterpret_cast<__ubuf__ float *>(p);
            p += 256U * 4U;
            zCompactBuf[0] = reinterpret_cast<__ubuf__ float *>(p);
            p += 256U * 4U;
            zCompactBuf[1] = reinterpret_cast<__ubuf__ float *>(p);
            p += 256U * 4U;
            zIdx = reinterpret_cast<__ubuf__ uint32_t *>(p);
            p += 256U * 4U;
            zHalfBuf[0] = reinterpret_cast<__ubuf__ half *>(p);
            zHalfBuf[1] = reinterpret_cast<__ubuf__ half *>(p + 512U);
            if (!contigZ) {
                for (uint32_t s = 0U; s < zMaxSlots; ++s) {
                    for (uint32_t j = 0U; j < prepared; ++j) {
                        zIdx[s * prepared + j] = (s * slotStride + j) * 4U;
                    }
                }
                asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
                asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));
            }
        } else {
            slotBytes = ((static_cast<uint32_t>(cap) * 6U + 512U + 511U) / 512U) * 512U;
            uint64_t p = 2ULL * slotBytes + 128ULL;
            acc = reinterpret_cast<__ubuf__ float *>(p);
            p += static_cast<uint64_t>(prepared) * 8U * 256U;
            slotStride = (prepared <= 8U) ? 8U : 16U;
            zMaxSlots = 128U / slotStride;
            contigZ = false;
            zSlotsBuf = reinterpret_cast<__ubuf__ float *>(p);
            p += 128U * 4U;
            zCompactBuf[0] = reinterpret_cast<__ubuf__ float *>(p);
            p += 128U * 4U;
            zCompactBuf[1] = zCompactBuf[0];
            zIdx = reinterpret_cast<__ubuf__ uint32_t *>(p);
            p += 128U * 4U;
            zHalfBuf[0] = reinterpret_cast<__ubuf__ half *>(p);
            zHalfBuf[1] = reinterpret_cast<__ubuf__ half *>(p + 256U);
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (!BypassInput) {
            Process6();
            return;
        }
        const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
        const bool serial = ((reinterpret_cast<uint64_t>(out0) | reinterpret_cast<uint64_t>(out1)) & 31U) != 0U;
        if (serial && bid != 0U) return;
        const uint32_t base = t->rows / t->usedCores;
        const uint32_t extra = t->rows % t->usedCores;
        uint32_t row = serial ? 0U : (bid * base + (bid < extra ? bid : extra));
        const uint32_t end = serial ? t->rows : (row + base + (bid < extra ? 1U : 0U));
        if (row >= end) return;

        const uint32_t workers = serial ? 1U : t->usedCores;
        const uint32_t quota = t->outputCacheRows / workers;
        const uint32_t remain = t->outputCacheRows % workers;
        cachedEnd = row + (mixedCache ? Min(end - row, quota + (bid < remain ? 1U : 0U)) : 0U);
        asc_sync();

        const uint8_t stride = static_cast<uint8_t>(t->cols >> 4U);
        const uint32_t vecTotal = t->cols >> 6U;
        const uint32_t mulBlocksPerRow = t->cols >> 7U;
        const uint32_t initNr = Min(prepared, end - row);
        CopyInput0(row, initNr);
        CopyPartners(0U, row, initNr);
        Event<PIPE_MTE2, PIPE_V, false>(0U);

        uint32_t iteration = 0U;
        uint32_t zSlots = 0U;
        uint32_t zRows = 0U;
        uint32_t zStartRow = row;
        uint32_t zBufIdx = 0U;
        bool zHalfBusy[2] = {false, false};
        for (; row < end; row += prepared, ++iteration) {
            const uint32_t slot = iteration & 1U;
            const uint32_t nr = Min(prepared, end - row);
            const uint32_t count = nr * t->cols;
            const uint32_t accSpan = nr * 64U;
            const uint32_t next = row + nr;

            Event<PIPE_MTE2, PIPE_V, true>(slot);
            if (next < end) {
                const uint32_t other = slot ^ 1U;
                if (iteration != 0U) {
                    Event<PIPE_V, PIPE_MTE2, true>(other);
                }
                CopyPartners(other, next, Min(prepared, end - next));
            }

            const uint64_t stageOff = bufBytes + 128ULL + static_cast<uint64_t>(slot) * (2ULL * bufBytes + 512ULL);
            auto *rawB = reinterpret_cast<__ubuf__ half *>(stageOff);
            auto *rawC = reinterpret_cast<__ubuf__ half *>(stageOff + bufBytes + 128ULL);

            asc_set_mask_norm();
            asc_set_vector_mask(~0ULL, ~0ULL);
            const uint32_t mulReps = nr * mulBlocksPerRow;
            if ((mulBlocksPerRow << 7U) == t->cols && mulReps <= 255U) {
                asc_mul(rawA, rawA, rawB, static_cast<uint8_t>(mulReps), 1, 1, 1, 8, 8, 8);
            } else {
                asc_mul(rawA, rawA, rawB, count);
                asc_set_mask_norm();
                asc_set_vector_mask(~0ULL, ~0ULL);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
            CopyOutput(row, nr, rawA);
            if (next < end) {
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
                CopyInput0(next, Min(prepared, end - next));
                Event<PIPE_MTE2, PIPE_V, false>(slot ^ 1U);
            }

            const uint8_t nrRep = static_cast<uint8_t>(nr);
            const bool fastContig = ((t->cols & 255U) == 0U);
            if (fastContig) {
                const uint32_t chunks = t->cols >> 8U;
                asc_duplicate(acc, 0.0f, static_cast<uint8_t>(nr * 4U), 1, 8);
                asc_sync_pipe(PIPE_V);
                for (uint32_t k = 0U; k < chunks; ++k) {
                    const uint32_t kOff = k * 256U;
                    asc_fma(acc,        rawB + kOff,        rawC + kOff,        nrRep, 1, 1, 1, 32, stride, stride);
                    asc_fma(acc + 64U,  rawB + kOff + 64U,  rawC + kOff + 64U,  nrRep, 1, 1, 1, 32, stride, stride);
                    asc_fma(acc + 128U, rawB + kOff + 128U, rawC + kOff + 128U, nrRep, 1, 1, 1, 32, stride, stride);
                    asc_fma(acc + 192U, rawB + kOff + 192U, rawC + kOff + 192U, nrRep, 1, 1, 1, 32, stride, stride);
                    asc_sync_pipe(PIPE_V);
                }
            } else {
                asc_duplicate(acc, 0.0f, static_cast<uint8_t>(4U * nr), 1, 8);
                asc_sync_pipe(PIPE_V);
                for (uint32_t v = 0U; v < vecTotal; v += 4U) {
                    asc_fma(acc,                rawB + v * 64U,         rawC + v * 64U,         nrRep, 1, 1, 1, 8, stride, stride);
                    asc_fma(acc + accSpan,      rawB + (v + 1U) * 64U,  rawC + (v + 1U) * 64U,  nrRep, 1, 1, 1, 8, stride, stride);
                    asc_fma(acc + 2U * accSpan, rawB + (v + 2U) * 64U,  rawC + (v + 2U) * 64U,  nrRep, 1, 1, 1, 8, stride, stride);
                    asc_fma(acc + 3U * accSpan, rawB + (v + 3U) * 64U,  rawC + (v + 3U) * 64U,  nrRep, 1, 1, 1, 8, stride, stride);
                    asc_sync_pipe(PIPE_V);
                }
            }
            if (row + 2U * prepared < end) {
                Event<PIPE_V, PIPE_MTE2, false>(slot);
            }

            auto *zDst = contigZ ? (zSlotsBuf + zRows) : (zSlotsBuf + zSlots * slotStride);
            if (fastContig) {
                asc_add(acc,       acc,       acc + 128U, nrRep, 1, 1, 1, 32, 32, 32);
                asc_add(acc + 64U, acc + 64U, acc + 192U, nrRep, 1, 1, 1, 32, 32, 32);
                asc_sync_pipe(PIPE_V);
                asc_add(acc, acc, acc + 64U, nrRep, 1, 1, 1, 32, 32, 32);
                asc_sync_pipe(PIPE_V);
                asc_repeat_reduce_sum(zDst, acc, nrRep, 1, 1, 32);
            } else {
                asc_add(acc, acc, acc + 2U * accSpan, static_cast<uint8_t>(2U * nr), 1, 1, 1, 8, 8, 8);
                asc_sync_pipe(PIPE_V);
                asc_add(acc, acc, acc + accSpan, nrRep, 1, 1, 1, 8, 8, 8);
                asc_sync_pipe(PIPE_V);
                asc_repeat_reduce_sum(zDst, acc, nrRep, 1, 1, 8);
            }
            ++zSlots;
            zRows += nr;

            if (zSlots == zMaxSlots || next >= end) {
                if (zHalfBusy[zBufIdx]) {
                    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + zBufIdx));
                    zHalfBusy[zBufIdx] = false;
                }
                asc_sync_pipe(PIPE_V);
                if (contigZ) {
                    asc_float2half_rn(zHalfBuf[zBufIdx], zSlotsBuf, zRows);
                } else {
                    asc_gather(zCompactBuf[zBufIdx], zSlotsBuf, zIdx, zRows);
                    asc_sync_pipe(PIPE_V);
                    asc_float2half_rn(zHalfBuf[zBufIdx], zCompactBuf[zBufIdx], zRows);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + zBufIdx));
                asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + zBufIdx));
                const uint32_t zBytes = zRows * sizeof(half);
                if (out1Aligned32 && (((zStartRow * sizeof(half)) & 31ULL) == 0ULL) && ((zBytes & 31U) == 0U)) {
                    asc_copy_ub2gm(out1 + zStartRow, zHalfBuf[zBufIdx], zBytes);
                } else {
                    asc_copy_ub2gm_align(out1 + zStartRow, zHalfBuf[zBufIdx], zBytes);
                }
                if (next < end) {
                    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + zBufIdx));
                    zHalfBusy[zBufIdx] = true;
                    zBufIdx ^= 1U;
                }
                zSlots = 0U;
                zRows = 0U;
                zStartRow = next;
            }
        }
        if (zHalfBusy[0]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
        if (zHalfBusy[1]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
        asc_sync();
    }

private:
    __aicore__ inline void Process6()
    {
        const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
        const bool serial = ((reinterpret_cast<uint64_t>(out0) | reinterpret_cast<uint64_t>(out1)) & 31U) != 0U;
        if (serial && bid != 0U) return;
        const uint32_t cols = t->cols, rows = t->rows, usedCores = t->usedCores;
        const uint32_t base = rows / usedCores;
        const uint32_t extra = rows % usedCores;
        uint32_t row = serial ? 0U : (bid * base + (bid < extra ? bid : extra));
        const uint32_t end = serial ? rows : (row + base + (bid < extra ? 1U : 0U));
        if (row >= end) return;

        const uint8_t stride = static_cast<uint8_t>(cols >> 4U);
        const uint32_t vecTotal = cols >> 6U;
        const uint32_t mulBlocksPerRow = cols >> 7U;
        const uint32_t firstNr = (prepared > 1U && end - row > prepared) ? 1U : Min(prepared, end - row);

        CopyAB6(0U, row, firstNr);
        Event<PIPE_MTE2, PIPE_V, false>(0U);
        CopyC6(0U, row, firstNr);
        EventC<PIPE_MTE2, PIPE_V, false>(0U);
        const uint32_t secondRow = row + firstNr;
        if (secondRow < end) {
            const uint32_t secNr = Min(prepared, end - secondRow);
            CopyAB6(1U, secondRow, secNr);
            Event<PIPE_MTE2, PIPE_V, false>(1U);
            CopyC6(1U, secondRow, secNr);
            EventC<PIPE_MTE2, PIPE_V, false>(1U);
        }

        uint32_t zi = 0U, simRow = row, simSlot = 0U;
        while (simRow < end && simSlot < zMaxSlots) {
            const uint32_t snr = Min((simRow == row) ? firstNr : prepared, end - simRow);
            for (uint32_t j = 0U; j < snr; ++j) {
                zIdx[zi++] = (simSlot * slotStride + j) * 4U;
            }
            simRow += snr;
            ++simSlot;
        }
        asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(2));
        asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(2));

        uint32_t iteration = 0U;
        uint32_t zSlots = 0U;
        uint32_t zRows = 0U;
        uint32_t zStartRow = row;
        uint32_t zBufIdx = 0U;
        bool zHalfBusy[2] = {false, false};
        for (; row < end; ++iteration) {
            const uint32_t slot = iteration & 1U;
            const uint32_t stepNr = (iteration == 0U ? firstNr : prepared);
            const uint32_t nr = Min(stepNr, end - row);
            const uint32_t count = nr * cols;
            const uint32_t accSpan = nr * 64U;
            const uint32_t next = row + nr;
            const uint32_t next2 = next + prepared;

            Event<PIPE_MTE2, PIPE_V, true>(slot);
            if (iteration != 0U && next < end) {
                const uint32_t other = slot ^ 1U;
                const uint32_t nextNr = Min(prepared, end - next);
                Event<PIPE_MTE3, PIPE_MTE2, true>(other);
                Event<PIPE_V, PIPE_MTE2, true>(other);
                CopyAB6(other, next, nextNr);
                Event<PIPE_MTE2, PIPE_V, false>(other);
                CopyC6(other, next, nextNr);
                EventC<PIPE_MTE2, PIPE_V, false>(other);
            }

            const uint64_t stageOff = static_cast<uint64_t>(slot) * slotBytes;
            auto *bufA = reinterpret_cast<__ubuf__ half *>(stageOff);
            auto *rawB = reinterpret_cast<__ubuf__ half *>(stageOff + static_cast<uint64_t>(cap) * 2U + 256U);
            auto *rawC = reinterpret_cast<__ubuf__ half *>(stageOff + static_cast<uint64_t>(cap) * 4U + 384U);

            asc_set_mask_norm();
            asc_set_vector_mask(~0ULL, ~0ULL);
            const uint32_t mulReps = nr * mulBlocksPerRow;
            if ((mulBlocksPerRow << 7U) == cols && mulReps <= 255U) {
                asc_mul(bufA, bufA, rawB, static_cast<uint8_t>(mulReps), 1, 1, 1, 8, 8, 8);
            } else {
                asc_mul(bufA, bufA, rawB, count);
                asc_set_mask_norm();
                asc_set_vector_mask(~0ULL, ~0ULL);
            }
            Event<PIPE_V, PIPE_MTE3, false>(slot);
            Event<PIPE_V, PIPE_MTE3, true>(slot);
            CopyOutput6(row, nr, bufA);
            if (next2 < end) { Event<PIPE_MTE3, PIPE_MTE2, false>(slot); }

            EventC<PIPE_MTE2, PIPE_V, true>(slot);
            const uint8_t nrRep = static_cast<uint8_t>(nr);
            const bool fastContig = ((cols & 511U) == 0U);
            if (fastContig) {
                const uint32_t chunks = cols >> 9U;
                asc_duplicate(acc, 0.0f, static_cast<uint8_t>(nr * 8U), 1, 8);
                asc_sync_pipe(PIPE_V);
                for (uint32_t k = 0U; k < chunks; ++k) {
                    const uint32_t kOff = k * 512U;
                    for (uint32_t r = 0U; r < nr; ++r) {
                        const uint32_t rowOff = r * cols + kOff;
                        asc_fma(acc + r * 512U, rawB + rowOff, rawC + rowOff, 8U, 1, 1, 1, 8, 4, 4);
                    }
                    asc_sync_pipe(PIPE_V);
                }
            } else {
                asc_duplicate(acc, 0.0f, static_cast<uint8_t>(4U * nr), 1, 8);
                asc_sync_pipe(PIPE_V);
                for (uint32_t v = 0U; v < vecTotal; v += 4U) {
                    asc_fma(acc,                rawB + v * 64U,         rawC + v * 64U,         nrRep, 1, 1, 1, 8, stride, stride);
                    asc_fma(acc + accSpan,      rawB + (v + 1U) * 64U,  rawC + (v + 1U) * 64U,  nrRep, 1, 1, 1, 8, stride, stride);
                    asc_fma(acc + 2U * accSpan, rawB + (v + 2U) * 64U,  rawC + (v + 2U) * 64U,  nrRep, 1, 1, 1, 8, stride, stride);
                    asc_fma(acc + 3U * accSpan, rawB + (v + 3U) * 64U,  rawC + (v + 3U) * 64U,  nrRep, 1, 1, 1, 8, stride, stride);
                    asc_sync_pipe(PIPE_V);
                }
            }
            if (next2 < end) { Event<PIPE_V, PIPE_MTE2, false>(slot); }
            auto *zDst = zSlotsBuf + zSlots * slotStride;
            if (fastContig) {
                for (uint32_t r = 0U; r < nr; ++r) {
                    asc_add(acc + r * 512U, acc + r * 512U, acc + r * 512U + 256U, 4U, 1, 1, 1, 8, 8, 8);
                }
                asc_sync_pipe(PIPE_V);
                for (uint32_t r = 0U; r < nr; ++r) {
                    asc_add(acc + r * 512U, acc + r * 512U, acc + r * 512U + 128U, 2U, 1, 1, 1, 8, 8, 8);
                }
                asc_sync_pipe(PIPE_V);
                asc_add(acc, acc, acc + 64U, nrRep, 1, 1, 1, 64, 64, 64);
                asc_sync_pipe(PIPE_V);
                asc_repeat_reduce_sum(zDst, acc, nrRep, 1, 1, 64);
            } else {
                asc_add(acc, acc, acc + 2U * accSpan, static_cast<uint8_t>(2U * nr), 1, 1, 1, 8, 8, 8);
                asc_sync_pipe(PIPE_V);
                asc_add(acc, acc, acc + accSpan, nrRep, 1, 1, 1, 8, 8, 8);
                asc_sync_pipe(PIPE_V);
                asc_repeat_reduce_sum(zDst, acc, nrRep, 1, 1, 8);
            }
            ++zSlots;
            zRows += nr;

            if (zSlots == zMaxSlots || next >= end) {
                if (zHalfBusy[zBufIdx]) {
                    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + zBufIdx));
                    zHalfBusy[zBufIdx] = false;
                }
                asc_sync_pipe(PIPE_V);
                asc_gather(zCompactBuf[0], zSlotsBuf, zIdx, zRows);
                asc_sync_pipe(PIPE_V);
                asc_float2half_rn(zHalfBuf[zBufIdx], zCompactBuf[0], zRows);
                asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + zBufIdx));
                asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + zBufIdx));
                const uint32_t zBytes = zRows * sizeof(half);
                if (out1Aligned32 && (((zStartRow * sizeof(half)) & 31ULL) == 0ULL) && ((zBytes & 31U) == 0U)) {
                    asc_copy_ub2gm(out1 + zStartRow, zHalfBuf[zBufIdx], zBytes);
                } else {
                    asc_copy_ub2gm_align(out1 + zStartRow, zHalfBuf[zBufIdx], zBytes);
                }
                if (next < end) {
                    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + zBufIdx));
                    zHalfBusy[zBufIdx] = true;
                    zBufIdx ^= 1U;
                }
                zSlots = 0U;
                zRows = 0U;
                zStartRow = next;
                if (next < end) {
                    asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(5));
                    asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(5));
                    uint32_t zi2 = 0U, sr2 = next, ss2 = 0U;
                    while (sr2 < end && ss2 < zMaxSlots) {
                        const uint32_t snr2 = Min(prepared, end - sr2);
                        for (uint32_t j = 0U; j < snr2; ++j) zIdx[zi2++] = (ss2 * slotStride + j) * 4U;
                        sr2 += snr2;
                        ++ss2;
                    }
                    asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(2));
                    asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(2));
                }
            }
            row = next;
        }
        if (zHalfBusy[0]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
        if (zHalfBusy[1]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
        asc_sync();
    }

    __aicore__ inline void CopyOutput(uint32_t row, uint32_t nr, __ubuf__ half *aBuf)
    {
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t cached = row < cachedEnd ? Min(nr, cachedEnd - row) : 0U;
        if (cached != 0U) {
            const uint32_t bytes = cached * t->cols * sizeof(half);
            if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_ub2gm(normalOut0 + off, aBuf, bytes);
            else asc_copy_ub2gm_align(normalOut0 + off, aBuf, bytes);
        }
        if (cached < nr) {
            const uint32_t skip = cached * t->cols;
            const uint32_t bytes = (nr - cached) * t->cols * sizeof(half);
            if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_ub2gm(out0 + off + skip, aBuf + skip, bytes);
            else asc_copy_ub2gm_align(out0 + off + skip, aBuf + skip, bytes);
        }
    }

    __aicore__ inline void CopyOutput6(uint32_t row, uint32_t nr, __ubuf__ half *bufA)
    {
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_ub2gm(normalOut0 + off, bufA, bytes);
        else asc_copy_ub2gm_align(normalOut0 + off, bufA, bytes);
    }

    template<pipe_t Source, pipe_t Destination, bool Wait>
    __aicore__ inline void Event(uint32_t slot)
    {
        if (slot != 0U) {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(1));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(1));
        } else {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(0));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(0));
        }
    }

    template<pipe_t Source, pipe_t Destination, bool Wait>
    __aicore__ inline void EventC(uint32_t slot)
    {
        if (slot != 0U) {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(7));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(7));
        } else {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(6));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(6));
        }
    }

    __aicore__ inline void CopyInput0(uint32_t row, uint32_t nr)
    {
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_gm2ub(rawA, x0 + off, bytes);
        else asc_copy_gm2ub_align(rawA, x0 + off, bytes);
    }

    __aicore__ inline void CopyAB6(uint32_t slot, uint32_t row, uint32_t nr)
    {
        const uint64_t p = static_cast<uint64_t>(slot) * slotBytes;
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        auto *d0 = reinterpret_cast<__ubuf__ half *>(p);
        auto *d1 = reinterpret_cast<__ubuf__ half *>(p + static_cast<uint64_t>(cap) * 2U + 256U);
        if (aligned32 && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(d0, x0 + off, bytes);
            asc_copy_gm2ub(d1, x1 + off, bytes);
        } else {
            asc_copy_gm2ub_align(d0, x0 + off, bytes);
            asc_copy_gm2ub_align(d1, x1 + off, bytes);
        }
    }

    __aicore__ inline void CopyC6(uint32_t slot, uint32_t row, uint32_t nr)
    {
        const uint64_t p = static_cast<uint64_t>(slot) * slotBytes + static_cast<uint64_t>(cap) * 4U + 384U;
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        auto *d2 = reinterpret_cast<__ubuf__ half *>(p);
        if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_gm2ub(d2, x2 + off, bytes);
        else asc_copy_gm2ub_align(d2, x2 + off, bytes);
    }

    __aicore__ inline void CopyInputs6(uint32_t slot, uint32_t row, uint32_t nr)
    {
        const uint64_t p = static_cast<uint64_t>(slot) * slotBytes;
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        auto *d0 = reinterpret_cast<__ubuf__ half *>(p);
        auto *d1 = reinterpret_cast<__ubuf__ half *>(p + static_cast<uint64_t>(cap) * 2U + 256U);
        auto *d2 = reinterpret_cast<__ubuf__ half *>(p + static_cast<uint64_t>(cap) * 4U + 384U);
        if (aligned32 && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(d0, x0 + off, bytes);
            asc_copy_gm2ub(d1, x1 + off, bytes);
            asc_copy_gm2ub(d2, x2 + off, bytes);
        } else {
            asc_copy_gm2ub_align(d0, x0 + off, bytes);
            asc_copy_gm2ub_align(d1, x1 + off, bytes);
            asc_copy_gm2ub_align(d2, x2 + off, bytes);
        }
    }

    __aicore__ inline void CopyPartners(uint32_t slot, uint32_t row, uint32_t nr)
    {
        const uint64_t p = BypassInput
            ? (bufBytes + 128ULL + static_cast<uint64_t>(slot) * (2ULL * bufBytes + 512ULL))
            : (static_cast<uint64_t>(cap) * 2U + static_cast<uint64_t>(slot) * cap * 4U);
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        auto *d1 = reinterpret_cast<__ubuf__ half *>(p);
        auto *d2 = reinterpret_cast<__ubuf__ half *>(p + (BypassInput ? (bufBytes + 128ULL) : (static_cast<uint64_t>(cap) * 2U)));
        if (aligned32 && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(d1, x1 + off, bytes);
            asc_copy_gm2ub(d2, x2 + off, bytes);
        } else {
            asc_copy_gm2ub_align(d1, x1 + off, bytes);
            asc_copy_gm2ub_align(d2, x2 + off, bytes);
        }
    }

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    const StreamRowPlan *t;
    uint32_t cap, prepared, cachedEnd, slotStride, zMaxSlots, slotBytes;
    uint64_t bufBytes = 0ULL;
    bool mixedCache, aligned32, out1Aligned32, contigZ;
    __gm__ half *normalOut0;
    __gm__ half *x0, *x1, *x2, *out0, *out1;
    __ubuf__ half *rawA, *zHalfBuf[2];
    __ubuf__ float *acc, *zSlotsBuf, *zCompactBuf[2];
    __ubuf__ uint32_t *zIdx;
};

template<typename T> class DoubleInputHalfRows {
public:
    __aicore__ inline void Init(GM_ADDR a,GM_ADDR b,GM_ADDR c,GM_ADDR y,GM_ADDR z,
                               const StreamRowPlan* td)
    {
        static_assert(sizeof(T)==2U,"Half-only double-buffered three-input raw storage");
        t=td;cap=t->ubFactor;prepared=t->rowBatch;
        x0=(__gm__ T*)a;x1=(__gm__ T*)b;x2=(__gm__ T*)c;out0=(__gm__ T*)y;out1=(__gm__ T*)z;
        uint64_t p=(uint64_t)cap*12U;
        f0=(__ubuf__ float*)p;p+=cap*4U;f1=(__ubuf__ float*)p;p+=cap*4U;
        indices=(__ubuf__ uint32_t*)p;p+=512U;sumHalf=(__ubuf__ T*)p;
        for(uint32_t r=0U;r<8U;++r)indices[r]=r*16U*4U;
        asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(0));asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(0));
        for(uint32_t filled=8U;filled<128U;filled*=2U){
            asc_add_scalar((__ubuf__ int32_t*)(indices+filled),(__ubuf__ int32_t*)indices,(int32_t)(filled/8U*4U),filled);asc_sync_pipe(PIPE_V);
        }
    }
    __aicore__ inline void Process()
    {
        const uint32_t bid=asc_get_block_idx(),base=t->rows/t->usedCores,extra=t->rows%t->usedCores;
        const bool serial=(((uint64_t)out0|(uint64_t)out1)&31U)!=0U;
        if(serial && bid)return;
        uint32_t row=serial?0U:bid*base+(bid<extra?bid:extra);
        const uint32_t end=serial?t->rows:row+base+(bid<extra?1U:0U),rowGroups=t->cols/256U;
        if(row>=end)return;
        asc_sync();CopyInputs(0U,row,Min(prepared,end-row));Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t iteration=0U;
        for(;row<end;row+=prepared,++iteration){
            const uint32_t slot=iteration&1U,nr=Min(prepared,end-row),count=nr*t->cols,groups=nr*rowGroups,next=row+nr;
            const uint64_t off=(uint64_t)row*t->cols;
            Event<PIPE_MTE2,PIPE_V,true>(slot);
            if(next<end){
                const uint32_t other=slot^1U;
                if(iteration)Event<PIPE_MTE3,PIPE_MTE2,true>(other);
                CopyInputs(other,next,Min(prepared,end-next));Event<PIPE_MTE2,PIPE_V,false>(other);
            }
            SetStage(slot);
            asc_half2float(f0,raw0,count);asc_half2float(f1,raw1,count);asc_sync_pipe(PIPE_V);
            asc_mul(f0,f0,f1,count);asc_sync_pipe(PIPE_V);asc_float2half_rn(raw0,f0,count);asc_sync_pipe(PIPE_V);
            asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));
            asc_copy_ub2gm_align(out0+off,raw0,count*2U);
            // f0's output0 product has retired into raw0. Reuse it for
            // input2, then for native nodes; f1 retains B until product1.
            asc_half2float(f0,raw2,count);asc_sync_pipe(PIPE_V);asc_mul(f1,f1,f0,count);asc_sync_pipe(PIPE_V);
            asc_duplicate(f0,0.0f,groups*16U);asc_sync_pipe(PIPE_V);
            asc_set_mask_norm();asc_set_vector_mask(0,0xffffULL);
            for(uint32_t j=0U;j<16U;++j){asc_add(f0,f0,f1+j*16U,(uint8_t)groups,1,1,1,2,2,32);asc_sync_pipe(PIPE_V);}
            asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();asc_duplicate(f1,0.0f,128U);asc_sync_pipe(PIPE_V);
            asc_set_mask_norm();asc_set_vector_mask(0,0xffffULL);
            for(uint32_t g=0U;g<rowGroups;++g){asc_add(f1,f1,f0+g*16U,(uint8_t)nr,1,1,1,2,2,(uint8_t)(rowGroups*2U));asc_sync_pipe(PIPE_V);}
            asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();asc_gather(f0,f1,indices,128U);asc_sync_pipe(PIPE_V);
            for(uint32_t stream=1U;stream<4U;++stream){asc_add(f0,f0,f0+stream*32U,32U);asc_sync_pipe(PIPE_V);}
            asc_duplicate(f1,0.0f,8U);asc_sync_pipe(PIPE_V);
            for(uint32_t lane=0U;lane<4U;++lane){asc_add(f1,f1,f0+lane*8U,nr);asc_sync_pipe(PIPE_V);}
            // output1 has its own32B Half scratch; it cannot clobber the
            // already-prefetched next input0. Protect this scratch's reader.
            if(iteration)asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
            asc_float2half_rn(sumHalf,f1,nr);asc_sync_pipe(PIPE_V);
            Event<PIPE_V,PIPE_MTE3,false>(slot);Event<PIPE_V,PIPE_MTE3,true>(slot);
            asc_copy_ub2gm_align(out1+row,sumHalf,nr*2U);
            asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
            // Real output1's V->MTE3 edge covers all current raw1/2 V
            // readers before the future MTE2 partner-stage reuse flag.
            if(row+2U*prepared<end)Event<PIPE_MTE3,PIPE_MTE2,false>(slot);
        }
        asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));asc_sync();
    }
private:
    template<pipe_t Source,pipe_t Destination,bool Wait>
    __aicore__ inline void Event(uint32_t slot)
    {
        if(slot){if constexpr(Wait)asc_sync_wait(Source,Destination,static_cast<event_t>(1));else asc_sync_notify(Source,Destination,static_cast<event_t>(1));}
        else{if constexpr(Wait)asc_sync_wait(Source,Destination,static_cast<event_t>(0));else asc_sync_notify(Source,Destination,static_cast<event_t>(0));}
    }
    __aicore__ inline void SetStage(uint32_t slot)
    {
        const uint64_t p=(uint64_t)slot*cap*6U;
        raw0=(__ubuf__ T*)p;raw1=(__ubuf__ T*)(p+(uint64_t)cap*2U);raw2=(__ubuf__ T*)(p+(uint64_t)cap*4U);
    }
    __aicore__ inline void CopyInputs(uint32_t slot,uint32_t row,uint32_t nr)
    {
        const uint64_t p=(uint64_t)slot*cap*6U,off=(uint64_t)row*t->cols;
        const uint32_t bytes=nr*t->cols*2U;
        asc_copy_gm2ub_align((__ubuf__ T*)p,x0+off,bytes);
        asc_copy_gm2ub_align((__ubuf__ T*)(p+(uint64_t)cap*2U),x1+off,bytes);
        asc_copy_gm2ub_align((__ubuf__ T*)(p+(uint64_t)cap*4U),x2+off,bytes);
    }
    __aicore__ inline uint32_t Min(uint32_t a,uint32_t b){return a<b?a:b;}
    const StreamRowPlan* t;
    uint32_t cap,prepared;
    __gm__ T *x0,*x1,*x2,*out0,*out1;
    __ubuf__ T *raw0,*raw1,*raw2,*sumHalf;
    __ubuf__ float *f0,*f1;
    __ubuf__ uint32_t* indices;
};

template<typename T> class DoublePartnerHalfRows {
public:
    __aicore__ inline void Init(GM_ADDR a,GM_ADDR b,GM_ADDR c,GM_ADDR y,GM_ADDR z,
                               const StreamRowPlan* td)
    {
        static_assert(sizeof(T)==2U,"Half-only five-stage raw storage");
        t=td;cap=t->ubFactor;prepared=t->rowBatch;
        x0=(__gm__ T*)a;x1=(__gm__ T*)b;x2=(__gm__ T*)c;out0=(__gm__ T*)y;out1=(__gm__ T*)z;
        raw0=(__ubuf__ T*)0U;
        uint64_t p=(uint64_t)cap*10U;
        f0=(__ubuf__ float*)p;p+=cap*4U;f1=(__ubuf__ float*)p;p+=cap*4U;f2=(__ubuf__ float*)p;p+=cap*4U;
        indices=(__ubuf__ uint32_t*)p;p+=512U;sumHalf=(__ubuf__ T*)p;
        for(uint32_t r=0U;r<8U;++r)indices[r]=r*16U*4U;
        asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(0));asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(0));
        for(uint32_t filled=8U;filled<128U;filled*=2U){
            asc_add_scalar((__ubuf__ int32_t*)(indices+filled),(__ubuf__ int32_t*)indices,(int32_t)(filled/8U*4U),filled);asc_sync_pipe(PIPE_V);
        }
    }
    __aicore__ inline void Process()
    {
        const uint32_t bid=asc_get_block_idx(),base=t->rows/t->usedCores,extra=t->rows%t->usedCores;
        const bool serial=(((uint64_t)out0|(uint64_t)out1)&31U)!=0U;
        if(serial && bid)return;
        uint32_t row=serial?0U:bid*base+(bid<extra?bid:extra);
        const uint32_t end=serial?t->rows:row+base+(bid<extra?1U:0U),rowGroups=t->cols/256U;
        if(row>=end)return;
        asc_sync();CopyInput0(row,Min(prepared,end-row));CopyPartners(0U,row,Min(prepared,end-row));Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t iteration=0U;
        for(;row<end;row+=prepared,++iteration){
            const uint32_t slot=iteration&1U,nr=Min(prepared,end-row),count=nr*t->cols,groups=nr*rowGroups,next=row+nr;
            const uint64_t off=(uint64_t)row*t->cols;
            Event<PIPE_MTE2,PIPE_V,true>(slot);
            if(next<end){
                const uint32_t other=slot^1U;
                if(iteration)Event<PIPE_MTE3,PIPE_MTE2,true>(other);
                CopyPartners(other,next,Min(prepared,end-next));
            }
            SetStage(slot);
            asc_half2float(f0,raw0,count);asc_half2float(f1,raw1,count);asc_sync_pipe(PIPE_V);
            asc_mul(f0,f0,f1,count);asc_sync_pipe(PIPE_V);asc_float2half_rn(raw0,f0,count);asc_sync_pipe(PIPE_V);
            asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));
            asc_copy_ub2gm_align(out0+off,raw0,count*2U);
            if(next<end){
                // The next input0 may overwrite the shared Half stage only
                // after the current output0 DMA reader has retired.
                asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));
                asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));
                CopyInput0(next,Min(prepared,end-next));Event<PIPE_MTE2,PIPE_V,false>(slot^1U);
            }
            asc_half2float(f2,raw2,count);asc_sync_pipe(PIPE_V);asc_mul(f2,f1,f2,count);asc_sync_pipe(PIPE_V);
            asc_duplicate(f1,0.0f,groups*16U);asc_sync_pipe(PIPE_V);
            asc_set_mask_norm();asc_set_vector_mask(0,0xffffULL);
            for(uint32_t j=0U;j<16U;++j){asc_add(f1,f1,f2+j*16U,(uint8_t)groups,1,1,1,2,2,32);asc_sync_pipe(PIPE_V);}
            asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();asc_duplicate(f2,0.0f,128U);asc_sync_pipe(PIPE_V);
            asc_set_mask_norm();asc_set_vector_mask(0,0xffffULL);
            for(uint32_t g=0U;g<rowGroups;++g){asc_add(f2,f2,f1+g*16U,(uint8_t)nr,1,1,1,2,2,(uint8_t)(rowGroups*2U));asc_sync_pipe(PIPE_V);}
            asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();asc_gather(f0,f2,indices,128U);asc_sync_pipe(PIPE_V);
            for(uint32_t stream=1U;stream<4U;++stream){asc_add(f0,f0,f0+stream*32U,32U);asc_sync_pipe(PIPE_V);}
            asc_duplicate(f1,0.0f,8U);asc_sync_pipe(PIPE_V);
            for(uint32_t lane=0U;lane<4U;++lane){asc_add(f1,f1,f0+lane*8U,nr);asc_sync_pipe(PIPE_V);}
            // output1 has its own32B Half scratch; it cannot clobber the
            // already-prefetched next input0. Protect this scratch's reader.
            if(iteration)asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
            asc_float2half_rn(sumHalf,f1,nr);asc_sync_pipe(PIPE_V);
            Event<PIPE_V,PIPE_MTE3,false>(slot);Event<PIPE_V,PIPE_MTE3,true>(slot);
            asc_copy_ub2gm_align(out1+row,sumHalf,nr*2U);
            asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
            // Real output1's V->MTE3 edge covers all current raw1/2 V
            // readers before the future MTE2 partner-stage reuse flag.
            if(row+2U*prepared<end)Event<PIPE_MTE3,PIPE_MTE2,false>(slot);
        }
        asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));asc_sync();
    }
private:
    template<pipe_t Source,pipe_t Destination,bool Wait>
    __aicore__ inline void Event(uint32_t slot)
    {
        if(slot){if constexpr(Wait)asc_sync_wait(Source,Destination,static_cast<event_t>(1));else asc_sync_notify(Source,Destination,static_cast<event_t>(1));}
        else{if constexpr(Wait)asc_sync_wait(Source,Destination,static_cast<event_t>(0));else asc_sync_notify(Source,Destination,static_cast<event_t>(0));}
    }
    __aicore__ inline void SetStage(uint32_t slot)
    {
        const uint64_t p=(uint64_t)cap*2U+(uint64_t)slot*cap*4U;
        raw1=(__ubuf__ T*)p;raw2=(__ubuf__ T*)(p+(uint64_t)cap*2U);
    }
    __aicore__ inline void CopyInput0(uint32_t row,uint32_t nr)
    {asc_copy_gm2ub_align(raw0,x0+(uint64_t)row*t->cols,nr*t->cols*2U);}
    __aicore__ inline void CopyPartners(uint32_t slot,uint32_t row,uint32_t nr)
    {
        const uint64_t p=(uint64_t)cap*2U+(uint64_t)slot*cap*4U,off=(uint64_t)row*t->cols;
        const uint32_t bytes=nr*t->cols*2U;
        asc_copy_gm2ub_align((__ubuf__ T*)p,x1+off,bytes);asc_copy_gm2ub_align((__ubuf__ T*)(p+(uint64_t)cap*2U),x2+off,bytes);
    }
    __aicore__ inline uint32_t Min(uint32_t a,uint32_t b){return a<b?a:b;}
    const StreamRowPlan* t;
    uint32_t cap,prepared;
    __gm__ T *x0,*x1,*x2,*out0,*out1;
    __ubuf__ T *raw0,*raw1,*raw2,*sumHalf;
    __ubuf__ float *f0,*f1,*f2;
    __ubuf__ uint32_t* indices;
};

template<typename T> class RaggedFloatStream {
public:
    __aicore__ inline void Init(GM_ADDR a,GM_ADDR b,GM_ADDR c,GM_ADDR y,GM_ADDR z,const StreamRowPlan* td)
    {
        static_assert(sizeof(T)==4U,"Float-only native nodes");t=td;cap=t->ubFactor;
        x0=(__gm__ T*)a;x1=(__gm__ T*)b;x2=(__gm__ T*)c;out0=(__gm__ T*)y;out1=(__gm__ T*)z;
        pairMode=(t->rowBatch==2U);
        aligned32=(((uint64_t)a|(uint64_t)b|(uint64_t)c|(uint64_t)y)&31ULL)==0ULL;
        out1Aligned32=((uint64_t)z&31ULL)==0ULL;
        uint64_t p=pairMode?(5ULL*cap*4U+1408ULL):(6ULL*cap*4U);
        if(pairMode){acc=(__ubuf__ float*)p;p+=1024U*4U;}
        state=(__ubuf__ float*)p;p+=64U*4U;
        zSlotsBuf=(__ubuf__ float*)p;p+=64U*8U*4U;
        zCompact=(__ubuf__ float*)p;p+=64U*4U;
        zIdx=(__ubuf__ uint32_t*)p;
        for(uint32_t r=0U;r<64U;++r)zIdx[r]=r*32U;
        asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(0));asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(0));
    }
    __aicore__ inline void CopyPair0(uint32_t row,uint32_t nr)
    {
        const uint64_t off=(uint64_t)row*t->cols;
        const uint32_t cnt=nr*t->cols;
        if(aligned32 && ((off&7ULL)==0ULL) && (row+nr<t->rows || (cnt&7U)==0U)){
            asc_copy_gm2ub((__ubuf__ T*)0ULL,x0+off,((cnt+7U)&~7U)*4U);
        }else{
            asc_copy_gm2ub_align((__ubuf__ T*)0ULL,x0+off,cnt*4U);
        }
    }
    __aicore__ inline void CopyPairPartners(uint32_t slot,uint32_t row,uint32_t nr)
    {
        const uint64_t bOff=(uint64_t)cap*4U+128ULL+(uint64_t)slot*(2ULL*cap*4U+512ULL);
        const uint64_t cOff=bOff+(uint64_t)cap*4U+128ULL;
        const uint64_t off=(uint64_t)row*t->cols;
        const uint32_t cnt=nr*t->cols;
        if(aligned32 && ((off&7ULL)==0ULL) && (row+nr<t->rows || (cnt&7U)==0U)){
            const uint32_t alignedBytes=((cnt+7U)&~7U)*4U;
            asc_copy_gm2ub((__ubuf__ T*)bOff,x1+off,alignedBytes);
            asc_copy_gm2ub((__ubuf__ T*)cOff,x2+off,alignedBytes);
        }else{
            const uint32_t bytes=cnt*4U;
            asc_copy_gm2ub_align((__ubuf__ T*)bOff,x1+off,bytes);
            asc_copy_gm2ub_align((__ubuf__ T*)cOff,x2+off,bytes);
        }
    }
    __aicore__ inline void AccumRowFma(__ubuf__ float *accRow,__ubuf__ float *bRow,__ubuf__ float *cRow,
                                       uint32_t cols,uint32_t lead)
    {
        const uint32_t totalLen=cols+lead;
        uint32_t k=0U;
        if(lead!=0U){
            asc_set_vector_mask(0ULL,~0ULL<<lead);
            asc_fma(accRow,bRow,cRow,1U,1,1,1,8,8,8);
            asc_set_vector_mask(~0ULL,~0ULL);
            if(totalLen>=512U){
                asc_fma(accRow+64U,bRow+64U,cRow+64U,7U,1,1,1,8,8,8);
                k=512U;
            }else{
                const uint32_t rv=(totalLen>>6U)-1U;
                if(rv!=0U)asc_fma(accRow+64U,bRow+64U,cRow+64U,static_cast<uint8_t>(rv),1,1,1,8,8,8);
                k=totalLen&~63U;
            }
            asc_sync_pipe(PIPE_V);
        }
        for(;k+512U<=totalLen;k+=512U){
            asc_fma(accRow,bRow+k,cRow+k,8U,1,1,1,8,8,8);
            asc_sync_pipe(PIPE_V);
        }
        const uint32_t remVecs=(totalLen-k)>>6U;
        if(remVecs!=0U){
            asc_fma(accRow,bRow+k,cRow+k,static_cast<uint8_t>(remVecs),1,1,1,8,8,8);
            asc_sync_pipe(PIPE_V);
            k+=(remVecs<<6U);
        }
        const uint32_t tail=totalLen-k;
        if(tail!=0U){
            asc_set_vector_mask(0ULL,(1ULL<<tail)-1ULL);
            asc_fma(accRow,bRow+k,cRow+k,1U,1,1,1,8,8,8);
            asc_set_vector_mask(~0ULL,~0ULL);
            asc_sync_pipe(PIPE_V);
        }
        asc_add(accRow,accRow,accRow+256U,4U,1,1,1,8,8,8);
        asc_sync_pipe(PIPE_V);
        asc_add(accRow,accRow,accRow+128U,2U,1,1,1,8,8,8);
        asc_sync_pipe(PIPE_V);
        asc_add(accRow,accRow,accRow+64U,1U,1,1,1,8,8,8);
        asc_sync_pipe(PIPE_V);
    }
    __aicore__ inline void ProcessPair(uint32_t end)
    {
        if(first>=end)return;
        const uint32_t cols=t->cols;
        const uint32_t base1=cols&~7U,lead1=cols&7U;
        asc_sync();
        const uint32_t initNr=((first&1U)!=0U && end-first>1U)?1U:Min(2U,end-first);
        CopyPair0(first,initNr);
        CopyPairPartners(0U,first,initNr);
        Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t zCount=0U,zStartRow=first,iteration=0U;
        bool zFlushBusy=false;
        for(uint32_t row=first;row<end;++iteration){
            const uint32_t slot=iteration&1U;
            const uint32_t nr=(row==first)?initNr:Min(2U,end-row);
            const uint32_t next=row+nr;
            const uint32_t nextNr=(next<end)?Min(2U,end-next):0U;
            const uint32_t next2=next+nextNr;
            const uint32_t count=nr*cols;
            const uint32_t countPad=(count+63U)&~63U;
            Event<PIPE_MTE2,PIPE_V,true>(slot);
            if(next<end){
                const uint32_t other=slot^1U;
                if(iteration!=0U)Event<PIPE_V,PIPE_MTE2,true>(other);
                CopyPairPartners(other,next,nextNr);
            }
            auto *r0=(__ubuf__ float*)0ULL;
            const uint64_t bOff=(uint64_t)cap*4U+128ULL+(uint64_t)slot*(2ULL*cap*4U+512ULL);
            auto *r1=(__ubuf__ float*)bOff;
            auto *r2=(__ubuf__ float*)(bOff+(uint64_t)cap*4U+128ULL);
            asc_set_mask_norm();asc_set_vector_mask(~0ULL,~0ULL);
            asc_mul(r0,r0,r1,static_cast<uint8_t>(countPad>>6U),1,1,1,8,8,8);
            asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));
            asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));
            const uint64_t outOff=(uint64_t)row*cols;
            const uint32_t outBytes=count*4U;
            if(aligned32 && (((outOff*4ULL)&31ULL)==0ULL) && ((outBytes&31U)==0U)){
                asc_copy_ub2gm(out0+outOff,r0,outBytes);
            }else{
                asc_copy_ub2gm_align(out0+outOff,r0,outBytes);
            }
            if(next<end){
                asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));
                asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));
                CopyPair0(next,Min(2U,end-next));
                Event<PIPE_MTE2,PIPE_V,false>(slot^1U);
            }
            asc_duplicate(acc,0.0f,16U,1,8);
            asc_sync_pipe(PIPE_V);
            AccumRowFma(acc,r1,r2,cols,0U);
            if(nr==2U)AccumRowFma(acc+512U,r1+base1,r2+base1,cols,lead1);
            if(next2<end)Event<PIPE_V,PIPE_MTE2,false>(slot);
            asc_repeat_reduce_sum(zSlotsBuf+zCount*8U,acc,1U,1,1,8);
            if(nr==2U)asc_repeat_reduce_sum(zSlotsBuf+(zCount+1U)*8U,acc+512U,1U,1,1,8);
            zCount+=nr;
            if(zCount>=62U || next>=end){
                if(zFlushBusy){asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));zFlushBusy=false;}
                asc_sync_pipe(PIPE_V);
                asc_gather(zCompact,zSlotsBuf,zIdx,zCount);
                asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                const uint32_t zBytes=zCount*4U;
                if(out1Aligned32 && (((zStartRow*4ULL)&31ULL)==0ULL) && ((zBytes&31U)==0U)){
                    asc_copy_ub2gm(out1+zStartRow,zCompact,zBytes);
                }else{
                    asc_copy_ub2gm_align(out1+zStartRow,zCompact,zBytes);
                }
                if(next<end){asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));zFlushBusy=true;}
                zStartRow+=zCount;zCount=0U;
            }
            row=next;
        }
        if(zFlushBusy)asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
        asc_sync();
    }
    __aicore__ inline void Process()
    {
        const uint32_t bid=asc_get_block_idx(),base=t->rows/t->usedCores,extra=t->rows%t->usedCores;
        const bool serial=(((uint64_t)out0|(uint64_t)out1)&31U)!=0U;if(serial && bid)return;
        first=serial?0U:bid*base+(bid<extra?bid:extra);
        const uint32_t end=serial?t->rows:first+base+(bid<extra?1U:0U);
        if(pairMode){ProcessPair(end);return;}tileStep=t->cols<=cap?t->cols:4096U;chunks=(t->cols+tileStep-1U)/tileStep;
        const uint32_t tiles=(end-first)*chunks;if(!tiles)return;
        asc_sync();CopyTile(0U,0U);Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t zCount=0U,zStartRow=first;bool zFlushBusy=false;
        for(uint32_t tile=0U;tile<tiles;++tile){
            const uint32_t slot=tile&1U,part=tile%chunks,row=first+tile/chunks;
            const uint32_t count=Min(tileStep,t->cols-part*tileStep);
            const uint32_t padded64=(count+63U)&~63U;
            const uint8_t mulReps=static_cast<uint8_t>(padded64>>6U);
            Event<PIPE_MTE2, PIPE_V, true>(slot);
            if(tile+1U<tiles){
                const uint32_t other=slot^1U;
                if(tile>=2U || (tile && chunks==1U)){
                    if(tile)Event<PIPE_MTE3, PIPE_MTE2, true>(other);
                    if(tile)Event<PIPE_V, PIPE_MTE2, true>(other);
                }
                CopyTile(other,tile+1U);Event<PIPE_MTE2, PIPE_V, false>(other);
            }
            SetStage(slot);
            asc_set_mask_norm();asc_set_vector_mask(~0ULL,~0ULL);
            asc_mul(f0,f0,f1,mulReps,1,1,1,8,8,8);asc_sync_pipe(PIPE_V);
            Event<PIPE_V, PIPE_MTE3, false>(slot);Event<PIPE_V, PIPE_MTE3, true>(slot);
            asc_copy_ub2gm_align(out0+(uint64_t)row*t->cols+part*tileStep,f0,count*4U);
            if(tile+2U<tiles)Event<PIPE_MTE3, PIPE_MTE2, false>(slot);
            asc_mul(f2,f1,f2,mulReps,1,1,1,8,8,8);asc_sync_pipe(PIPE_V);
            const uint32_t tailValid=count&63U;
            if(tailValid!=0U){
                asc_set_vector_mask(0ULL,~((1ULL<<tailValid)-1ULL));
                asc_duplicate(f2+(count&~63U),0.0f,1U,1,8);
                asc_sync_pipe(PIPE_V);
                asc_set_vector_mask(~0ULL,~0ULL);
            }
            uint32_t active=padded64;
            while(active>64U){
                const uint32_t half=(active>>7U)<<6U;
                const uint32_t rem=active-half;
                asc_add(f2,f2,f2+rem,static_cast<uint8_t>(half>>6U),1,1,1,8,8,8);
                asc_sync_pipe(PIPE_V);
                active=rem;
            }
            if(chunks==1U){
                asc_repeat_reduce_sum(zSlotsBuf+zCount*8U,f2,1U,1,1,8);
            }else{
                if(part==0U){asc_add_scalar(state,f2,0.0f,1U,1,1,8,8);asc_sync_pipe(PIPE_V);}
                else{asc_add(state,state,f2,1U,1,1,1,8,8,8);asc_sync_pipe(PIPE_V);}
                if(part+1U==chunks){asc_repeat_reduce_sum(zSlotsBuf+zCount*8U,state,1U,1,1,8);}
            }
            if(tile+2U<tiles)Event<PIPE_V, PIPE_MTE2, false>(slot);
            if(part+1U==chunks){
                ++zCount;
                if(zCount==64U || tile+1U==tiles){
                    if(zFlushBusy){asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));zFlushBusy=false;}
                    asc_sync_pipe(PIPE_V);
                    asc_gather(zCompact,zSlotsBuf,zIdx,zCount);
                    asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                    asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                    asc_copy_ub2gm_align(out1+zStartRow,zCompact,zCount*4U);
                    if(tile+1U<tiles){asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));zFlushBusy=true;}
                    zStartRow+=zCount;zCount=0U;
                }
            }
        }
        if(zFlushBusy)asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
        asc_sync();
    }
private:
    __aicore__ inline uint32_t Min(uint32_t a,uint32_t b){return a<b?a:b;}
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
    __aicore__ inline void SetStage(uint32_t slot)
    {
        const uint64_t p=(uint64_t)slot*cap*3U*sizeof(T);
        raw0=(__ubuf__ T*)p;raw1=(__ubuf__ T*)(p+(uint64_t)cap*sizeof(T));raw2=(__ubuf__ T*)(p+(uint64_t)cap*2U*sizeof(T));
        if constexpr(sizeof(T)==4U){f0=(__ubuf__ float*)raw0;f1=(__ubuf__ float*)raw1;f2=(__ubuf__ float*)raw2;}
    }

    __aicore__ inline void CopyTile(uint32_t slot,uint32_t tile)
    {
        const uint64_t p=(uint64_t)slot*cap*3U*4U,off=(uint64_t)(first+tile/chunks)*t->cols+(tile%chunks)*tileStep;
        const uint32_t count=Min(tileStep,t->cols-(tile%chunks)*tileStep);
        asc_copy_gm2ub_align((__ubuf__ T*)p,x0+off,count*4U);
        asc_copy_gm2ub_align((__ubuf__ T*)(p+(uint64_t)cap*4U),x1+off,count*4U);
        asc_copy_gm2ub_align((__ubuf__ T*)(p+(uint64_t)cap*8U),x2+off,count*4U);
    }
    const StreamRowPlan* t;
    uint32_t first,chunks,cap,tileStep;
    bool pairMode=false,aligned32=false,out1Aligned32=false;
    __gm__ T *x0,*x1,*x2,*out0,*out1;
    __ubuf__ T *raw0,*raw1,*raw2;
    __ubuf__ float *f0,*f1,*f2,*acc=nullptr,*state,*zSlotsBuf,*zCompact;
    __ubuf__ uint32_t *zIdx;
};

template<typename T> class AlignedFloatStream {
public:
    __aicore__ inline void Init(GM_ADDR a,GM_ADDR b,GM_ADDR c,GM_ADDR y,GM_ADDR z,
                               const StreamRowPlan* td)
    {
        t=td;cap=t->ubFactor;prepared=t->rowBatch;
        x0=(__gm__ T*)a;x1=(__gm__ T*)b;x2=(__gm__ T*)c;
        out0=(__gm__ T*)y;normalOut0=out0;out1=(__gm__ T*)z;
        aligned32=(((uint64_t)a|(uint64_t)b|(uint64_t)c|(uint64_t)y)&31ULL)==0ULL;
        out1Aligned32=((uint64_t)z&31ULL)==0ULL;
        mixedCache=(((uint64_t)y&511U)==0U);
        AscendC::GlobalTensor<T> aGm,bGm,cGm,yGm;
        aGm.SetGlobalBuffer(x0,t->totalNum);bGm.SetGlobalBuffer(x1,t->totalNum);
        cGm.SetGlobalBuffer(x2,t->totalNum);yGm.SetGlobalBuffer(out0,t->totalNum);
        aGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        bGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        cGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        yGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        x0=const_cast<__gm__ T*>(aGm.GetPhyAddr());x1=const_cast<__gm__ T*>(bGm.GetPhyAddr());
        x2=const_cast<__gm__ T*>(cGm.GetPhyAddr());out0=const_cast<__gm__ T*>(yGm.GetPhyAddr());

        uint64_t p=(uint64_t)cap*6U*sizeof(T);
        if constexpr(sizeof(T)==2U){
            f0=(__ubuf__ float*)p;p+=cap*4U;
            f1=(__ubuf__ float*)p;p+=cap*4U;
            f2=(__ubuf__ float*)p;p+=cap*4U;
        }
        indices=(__ubuf__ uint32_t*)p;p+=128U*4U;
        slotStride=(prepared<=8U)?8U:16U;
        zMaxSlots=256U/slotStride;
        zSlotsBuf=(__ubuf__ float*)p;p+=256U*4U;
        zCompact=(__ubuf__ float*)p;p+=256U*4U;
        zIdx=(__ubuf__ uint32_t*)p;
        for(uint32_t s=0U;s<zMaxSlots;++s){
            for(uint32_t j=0U;j<prepared;++j)zIdx[s*prepared+j]=(s*slotStride+j)*4U;
        }
        // Transpose only the 16 reduced lanes, with 8-row aligned columns.
        for(uint32_t r=0U;r<8U;++r)indices[r]=r*16U*4U;
        asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(0));
        asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(0));
        for(uint32_t filled=8U;filled<128U;filled*=2U){
            asc_add_scalar((__ubuf__ int32_t*)(indices+filled),(__ubuf__ int32_t*)indices,
                (int32_t)(filled/8U*4U),filled);asc_sync_pipe(PIPE_V);
        }
    }
    __aicore__ inline void Process()
    {
        const uint32_t bid=asc_get_block_idx(),base=t->rows/t->usedCores,extra=t->rows%t->usedCores;
        const bool serial=(((uint64_t)out0|(uint64_t)out1)&31U)!=0U;
        if(serial && bid)return;
        uint32_t row=serial?0U:bid*base+(bid<extra?bid:extra);
        const uint32_t end=serial?t->rows:row+base+(bid<extra?1U:0U),rowGroups=t->cols/256U;
        if(row>=end)return;
        const uint32_t workers=serial?1U:t->usedCores;
        const uint32_t quota=t->outputCacheRows/workers,remain=t->outputCacheRows%workers;
        cachedEnd=row+(mixedCache?Min(end-row,quota+(bid<remain?1U:0U)):0U);
        asc_sync();CopyInputs(0U,row,Min(prepared,end-row));Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t iteration=0U,zSlots=0U,zRows=0U,zStartRow=row;
        for(;row<end;row+=prepared,++iteration){
            const uint32_t slot=iteration&1U,nr=Min(prepared,end-row),count=nr*t->cols,groups=nr*rowGroups;
            Event<PIPE_MTE2,PIPE_V,true>(slot);
            const uint32_t next=row+nr;
            if(next<end){
                const uint32_t other=slot^1U;
                if(iteration){
                    Event<PIPE_MTE3,PIPE_MTE2,true>(other);
                    Event<PIPE_V,PIPE_MTE2,true>(other);
                }
                CopyInputs(other,next,Min(prepared,end-next));Event<PIPE_MTE2,PIPE_V,false>(other);
            }
            SetStage(slot);
            if constexpr(sizeof(T)==2U){asc_half2float(f0,raw0,count);asc_half2float(f1,raw1,count);asc_sync_pipe(PIPE_V);}
            asc_mul(f0,f0,f1,count);asc_sync_pipe(PIPE_V);
            if constexpr(sizeof(T)==2U){asc_float2half_rn(raw0,f0,count);asc_sync_pipe(PIPE_V);}
            Event<PIPE_V,PIPE_MTE3,false>(slot);
            Event<PIPE_V,PIPE_MTE3,true>(slot);
            CopyOutput(row,nr);
            if(row+2U*prepared<end)Event<PIPE_MTE3,PIPE_MTE2,false>(slot);
            if constexpr(sizeof(T)==2U){asc_half2float(f2,raw2,count);asc_sync_pipe(PIPE_V);}
            asc_mul(f2,f1,f2,count);asc_sync_pipe(PIPE_V);
            asc_duplicate(f1,0.0f,groups*16U);asc_sync_pipe(PIPE_V);
            asc_set_mask_norm();asc_set_vector_mask(0,0xffffULL);
            for(uint32_t j=0U;j<16U;++j){
                asc_add(f1,f1,f2+j*16U,(uint8_t)groups,1,1,1,2,2,32);
                asc_sync_pipe(PIPE_V);
            }
            asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();
            asc_duplicate(f2,0.0f,128U);asc_sync_pipe(PIPE_V);
            asc_set_mask_norm();asc_set_vector_mask(0,0xffffULL);
            for(uint32_t g=0U;g<rowGroups;++g){
                asc_add(f2,f2,f1+g*16U,(uint8_t)nr,1,1,1,2,2,(uint8_t)(rowGroups*2U));
                asc_sync_pipe(PIPE_V);
            }
            asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();
            auto *gTmp=f1+groups*16U;
            asc_gather(gTmp,f2,indices,128U);asc_sync_pipe(PIPE_V);
            for(uint32_t stream=1U;stream<4U;++stream){
                asc_add(gTmp,gTmp,gTmp+stream*32U,32U);asc_sync_pipe(PIPE_V);
            }
            auto *zSlotPtr=zSlotsBuf+zSlots*slotStride;
            asc_duplicate(zSlotPtr,0.0f,slotStride);asc_sync_pipe(PIPE_V);
            for(uint32_t lane=0U;lane<4U;++lane){
                asc_add(zSlotPtr,zSlotPtr,gTmp+lane*8U,nr);asc_sync_pipe(PIPE_V);
            }
            if(row+2U*prepared<end)Event<PIPE_V,PIPE_MTE2,false>(slot);
            ++zSlots;
            zRows+=nr;
            if(zSlots==zMaxSlots || next>=end){
                asc_gather(zCompact,zSlotsBuf,zIdx,zRows);asc_sync_pipe(PIPE_V);
                if constexpr(sizeof(T)==2U){asc_float2half_rn(raw1,zCompact,zRows);asc_sync_pipe(PIPE_V);}
                asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                const uint32_t zBytes=zRows*sizeof(T);
                if constexpr(sizeof(T)==2U){
                    asc_copy_ub2gm_align(out1+zStartRow,raw1,zBytes);
                }else if(out1Aligned32 && (((zStartRow*sizeof(T))&31ULL)==0ULL) && ((zBytes&31U)==0U)){
                    asc_copy_ub2gm(out1+zStartRow,zCompact,zBytes);
                }else{
                    asc_copy_ub2gm_align(out1+zStartRow,zCompact,zBytes);
                }
                if(next<end){
                    asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
                    asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
                }
                zSlots=0U;zRows=0U;zStartRow=next;
            }
        }
        asc_sync();
    }
private:
    __aicore__ inline void CopyOutput(uint32_t row,uint32_t nr)
    {
        const uint32_t cached=row<cachedEnd?Min(nr,cachedEnd-row):0U;
        const uint64_t off=(uint64_t)row*t->cols;
        if(cached){
            const uint32_t bytes=cached*t->cols*sizeof(T);
            if(aligned32 && ((bytes&31U)==0U))asc_copy_ub2gm(normalOut0+off,raw0,bytes);
            else asc_copy_ub2gm_align(normalOut0+off,raw0,bytes);
        }
        if(cached<nr){
            const uint32_t skip=cached*t->cols,bytes=(nr-cached)*t->cols*sizeof(T);
            if(aligned32 && ((bytes&31U)==0U))asc_copy_ub2gm(out0+off+skip,raw0+skip,bytes);
            else asc_copy_ub2gm_align(out0+off+skip,raw0+skip,bytes);
        }
    }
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
    __aicore__ inline void SetStage(uint32_t slot)
    {
        const uint64_t p=(uint64_t)slot*cap*3U*sizeof(T);
        raw0=(__ubuf__ T*)p;raw1=(__ubuf__ T*)(p+(uint64_t)cap*sizeof(T));
        raw2=(__ubuf__ T*)(p+(uint64_t)cap*2U*sizeof(T));
        if constexpr(sizeof(T)==4U){f0=(__ubuf__ float*)raw0;f1=(__ubuf__ float*)raw1;f2=(__ubuf__ float*)raw2;}
    }
    __aicore__ inline void CopyInputs(uint32_t slot,uint32_t row,uint32_t nr)
    {
        const uint64_t p=(uint64_t)slot*cap*3U*sizeof(T),off=(uint64_t)row*t->cols;
        const uint32_t bytes=nr*t->cols*sizeof(T);
        auto *d0=(__ubuf__ T*)p,*d1=(__ubuf__ T*)(p+(uint64_t)cap*sizeof(T)),*d2=(__ubuf__ T*)(p+(uint64_t)cap*2U*sizeof(T));
        if(aligned32 && ((bytes&31U)==0U)){
            asc_copy_gm2ub(d0,x0+off,bytes);
            asc_copy_gm2ub(d1,x1+off,bytes);
            asc_copy_gm2ub(d2,x2+off,bytes);
        }else{
            asc_copy_gm2ub_align(d0,x0+off,bytes);
            asc_copy_gm2ub_align(d1,x1+off,bytes);
            asc_copy_gm2ub_align(d2,x2+off,bytes);
        }
    }
    __aicore__ inline uint32_t Min(uint32_t a,uint32_t b){return a<b?a:b;}
    const StreamRowPlan* t;
    uint32_t cap,prepared,cachedEnd,slotStride,zMaxSlots;
    bool mixedCache,aligned32,out1Aligned32;
    __gm__ T* normalOut0;
    __gm__ T *x0,*x1,*x2,*out0,*out1;
    __ubuf__ T *raw0,*raw1,*raw2;
    __ubuf__ float *f0,*f1,*f2,*zSlotsBuf,*zCompact;
    __ubuf__ uint32_t *indices,*zIdx;
};

class DoublePartnerFloatStream {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                const StreamRowPlan *td)
    {
        t = td;
        cap = t->ubFactor;
        prepared = t->rowBatch;
        x0 = reinterpret_cast<__gm__ float *>(a);
        x1 = reinterpret_cast<__gm__ float *>(b);
        x2 = reinterpret_cast<__gm__ float *>(c);
        out0 = reinterpret_cast<__gm__ float *>(y);
        normalOut0 = out0;
        out1 = reinterpret_cast<__gm__ float *>(z);
        aligned32 = ((reinterpret_cast<uint64_t>(a) | reinterpret_cast<uint64_t>(b) |
                      reinterpret_cast<uint64_t>(c) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL;
        out1Aligned32 = (reinterpret_cast<uint64_t>(z) & 31ULL) == 0ULL;
        mixedCache = ((reinterpret_cast<uint64_t>(y) & 511ULL) == 0ULL);
        AscendC::GlobalTensor<float> aGm, bGm, cGm, yGm;
        aGm.SetGlobalBuffer(x0, t->totalNum);
        bGm.SetGlobalBuffer(x1, t->totalNum);
        cGm.SetGlobalBuffer(x2, t->totalNum);
        yGm.SetGlobalBuffer(out0, t->totalNum);
        aGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        bGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        cGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        yGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        x0 = const_cast<__gm__ float *>(aGm.GetPhyAddr());
        x1 = const_cast<__gm__ float *>(bGm.GetPhyAddr());
        x2 = const_cast<__gm__ float *>(cGm.GetPhyAddr());
        out0 = const_cast<__gm__ float *>(yGm.GetPhyAddr());

        raw0 = reinterpret_cast<__ubuf__ float *>(0ULL);
        bufBytes = (static_cast<uint64_t>(cap) * sizeof(float) + 511ULL) & ~511ULL;
        uint64_t p = 5ULL * bufBytes + 1408ULL;
        indices = reinterpret_cast<__ubuf__ uint32_t *>(p);
        p += 128U * 4U;
        slotStride = (prepared <= 8U) ? 8U : 16U;
        zMaxSlots = 256U / slotStride;
        zSlotsBuf = reinterpret_cast<__ubuf__ float *>(p);
        p += 256U * 4U;
        zCompactBuf[0] = reinterpret_cast<__ubuf__ float *>(p);
        p += 256U * 4U;
        zCompactBuf[1] = reinterpret_cast<__ubuf__ float *>(p);
        p += 256U * 4U;
        zCompact = zCompactBuf[0];
        zIdx = reinterpret_cast<__ubuf__ uint32_t *>(p);
    }

    __aicore__ inline void Process()
    {
        const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
        const uint32_t base = t->rows / t->usedCores;
        const uint32_t extra = t->rows % t->usedCores;
        const bool serial = ((reinterpret_cast<uint64_t>(out0) | reinterpret_cast<uint64_t>(out1)) & 31U) != 0U;
        if (serial && bid != 0U) return;
        uint32_t row = serial ? 0U : (bid * base + (bid < extra ? bid : extra));
        const uint32_t end = serial ? t->rows : (row + base + (bid < extra ? 1U : 0U));
        const uint32_t rowGroups = t->cols / 256U;
        if (row >= end) return;
        const uint32_t workers = serial ? 1U : t->usedCores;
        const uint32_t quota = t->outputCacheRows / workers;
        const uint32_t remain = t->outputCacheRows % workers;
        cachedEnd = row + (mixedCache ? Min(end - row, quota + (bid < remain ? 1U : 0U)) : 0U);

        asc_sync();
        CopyInput0(row, Min(prepared, end - row));
        CopyPartners(0U, row, Min(prepared, end - row));
        Event<PIPE_MTE2, PIPE_V, false>(0U);

        for (uint32_t s = 0U; s < zMaxSlots; ++s) {
            for (uint32_t j = 0U; j < prepared; ++j) zIdx[s * prepared + j] = (s * slotStride + j) * 4U;
        }
        for (uint32_t r = 0U; r < 8U; ++r) indices[r] = r * 16U * 4U;
        asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(2));
        asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(2));
        for (uint32_t filled = 8U; filled < 128U; filled *= 2U) {
            asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(indices + filled),
                           reinterpret_cast<__ubuf__ int32_t *>(indices),
                           static_cast<int32_t>(filled / 8U * 4U), filled);
            asc_sync_pipe(PIPE_V);
        }

        uint32_t iteration = 0U, zSlots = 0U, zRows = 0U, zStartRow = row, zBufIdx = 0U;
        bool zBufBusy[2] = {false, false};
        for (; row < end; row += prepared, ++iteration) {
            const uint32_t slot = iteration & 1U;
            const uint32_t nr = Min(prepared, end - row);
            const uint32_t count = nr * t->cols;
            const uint32_t groups = nr * rowGroups;
            const uint32_t next = row + nr;
            const bool directMul = ((count & 63U) == 0U) && ((count >> 6U) <= 255U);
            if (next < end) {
                const uint32_t other = slot ^ 1U;
                if (iteration != 0U) Event<PIPE_V, PIPE_MTE2, true>(other);
                CopyPartners(other, next, Min(prepared, end - next));
            }
            Event<PIPE_MTE2, PIPE_V, true>(slot);
            SetStage(slot);
            if (directMul) {
                asc_set_mask_norm();
                asc_set_vector_mask(~0ULL, ~0ULL);
                asc_mul(raw0, raw0, f1, static_cast<uint8_t>(count >> 6U), 1, 1, 1, 8, 8, 8);
            } else {
                asc_mul(raw0, raw0, f1, count);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
            CopyOutput(row, nr);
            if (next < end) {
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
                CopyInput0(next, Min(prepared, end - next));
                Event<PIPE_MTE2, PIPE_V, false>(slot ^ 1U);
            }
            if (directMul) {
                asc_mul(f2, f1, f2, static_cast<uint8_t>(count >> 6U), 1, 1, 1, 8, 8, 8);
            } else {
                asc_mul(f2, f1, f2, count);
                asc_set_mask_norm();
            }
            asc_sync_pipe(PIPE_V);
            asc_set_vector_mask(0, 0xffffULL);
            asc_add(f1, f2, f2 + 16U, static_cast<uint8_t>(groups), 1, 1, 1, 2, 32, 32);
            asc_sync_pipe(PIPE_V);
            for (uint32_t j = 2U; j < 16U; ++j) {
                asc_add(f1, f1, f2 + j * 16U, static_cast<uint8_t>(groups), 1, 1, 1, 2, 2, 32);
                asc_sync_pipe(PIPE_V);
            }
            if (rowGroups >= 2U) {
                const uint8_t rgStride = static_cast<uint8_t>(rowGroups * 2U);
                asc_add(f2, f1, f1 + 16U, static_cast<uint8_t>(nr), 1, 1, 1, 2, rgStride, rgStride);
                asc_sync_pipe(PIPE_V);
                for (uint32_t g = 2U; g < rowGroups; ++g) {
                    asc_add(f2, f2, f1 + g * 16U, static_cast<uint8_t>(nr), 1, 1, 1, 2, 2, rgStride);
                    asc_sync_pipe(PIPE_V);
                }
                asc_set_vector_mask(~0ULL, ~0ULL);
            } else {
                asc_set_vector_mask(~0ULL, ~0ULL);
                asc_duplicate(f2, 0.0f, 128U);
                asc_sync_pipe(PIPE_V);
                asc_set_vector_mask(0, 0xffffULL);
                asc_add(f2, f2, f1, static_cast<uint8_t>(nr), 1, 1, 1, 2, 2, 2);
                asc_sync_pipe(PIPE_V);
                asc_set_vector_mask(~0ULL, ~0ULL);
            }
            auto *gTmp = f1 + groups * 16U;
            asc_gather(gTmp, f2, indices, 128U);
            asc_sync_pipe(PIPE_V);
            for (uint32_t stream = 1U; stream < 4U; ++stream) {
                asc_add(gTmp, gTmp, gTmp + stream * 32U, 32U);
                asc_sync_pipe(PIPE_V);
            }
            auto *zSlotPtr = zSlotsBuf + zSlots * slotStride;
            asc_add(zSlotPtr, gTmp, gTmp + 8U, nr);
            asc_sync_pipe(PIPE_V);
            asc_add(zSlotPtr, zSlotPtr, gTmp + 16U, nr);
            asc_sync_pipe(PIPE_V);
            asc_add(zSlotPtr, zSlotPtr, gTmp + 24U, nr);
            asc_sync_pipe(PIPE_V);
            if (row + 2U * prepared < end) Event<PIPE_V, PIPE_MTE2, false>(slot);
            ++zSlots;
            zRows += nr;
            if (zSlots == zMaxSlots || next >= end) {
                auto *zc = zCompactBuf[zBufIdx];
                if (zBufBusy[zBufIdx]) {
                    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + zBufIdx));
                    zBufBusy[zBufIdx] = false;
                }
                asc_gather(zc, zSlotsBuf, zIdx, zRows);
                asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + zBufIdx));
                asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + zBufIdx));
                const uint32_t zBytes = zRows * sizeof(float);
                if (out1Aligned32 && (((zStartRow * sizeof(float)) & 31ULL) == 0ULL) && ((zBytes & 31U) == 0U)) {
                    asc_copy_ub2gm(out1 + zStartRow, zc, zBytes);
                } else {
                    asc_copy_ub2gm_align(out1 + zStartRow, zc, zBytes);
                }
                if (next < end) {
                    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + zBufIdx));
                    zBufBusy[zBufIdx] = true;
                    zBufIdx ^= 1U;
                }
                zSlots = 0U;
                zRows = 0U;
                zStartRow = next;
            }
        }
        if (zBufBusy[0]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
        if (zBufBusy[1]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
        asc_sync();
    }

private:
    __aicore__ inline void CopyOutput(uint32_t row, uint32_t nr)
    {
        const uint32_t cached = row < cachedEnd ? Min(nr, cachedEnd - row) : 0U;
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        if (cached != 0U) {
            const uint32_t bytes = cached * t->cols * sizeof(float);
            if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_ub2gm(normalOut0 + off, raw0, bytes);
            else asc_copy_ub2gm_align(normalOut0 + off, raw0, bytes);
        }
        if (cached < nr) {
            const uint32_t skip = cached * t->cols;
            const uint32_t bytes = (nr - cached) * t->cols * sizeof(float);
            if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_ub2gm(out0 + off + skip, raw0 + skip, bytes);
            else asc_copy_ub2gm_align(out0 + off + skip, raw0 + skip, bytes);
        }
    }

    template<pipe_t Source, pipe_t Destination, bool Wait>
    __aicore__ inline void Event(uint32_t slot)
    {
        if (slot != 0U) {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(1));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(1));
        } else {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(0));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(0));
        }
    }

    __aicore__ inline void SetStage(uint32_t slot)
    {
        const uint64_t p = bufBytes + 128ULL + static_cast<uint64_t>(slot) * (2ULL * bufBytes + 512ULL);
        f1 = reinterpret_cast<__ubuf__ float *>(p);
        f2 = reinterpret_cast<__ubuf__ float *>(p + bufBytes + 128ULL);
    }

    __aicore__ inline void CopyInput0(uint32_t row, uint32_t nr)
    {
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(float);
        if (aligned32 && ((bytes & 31U) == 0U)) asc_copy_gm2ub(raw0, x0 + off, bytes);
        else asc_copy_gm2ub_align(raw0, x0 + off, bytes);
    }

    __aicore__ inline void CopyPartners(uint32_t slot, uint32_t row, uint32_t nr)
    {
        const uint64_t p = bufBytes + 128ULL + static_cast<uint64_t>(slot) * (2ULL * bufBytes + 512ULL);
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(float);
        auto *d1 = reinterpret_cast<__ubuf__ float *>(p);
        auto *d2 = reinterpret_cast<__ubuf__ float *>(p + bufBytes + 128ULL);
        if (aligned32 && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(d1, x1 + off, bytes);
            asc_copy_gm2ub(d2, x2 + off, bytes);
        } else {
            asc_copy_gm2ub_align(d1, x1 + off, bytes);
            asc_copy_gm2ub_align(d2, x2 + off, bytes);
        }
    }

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    const StreamRowPlan *t;
    uint32_t cap, prepared, cachedEnd, slotStride, zMaxSlots;
    bool mixedCache, aligned32, out1Aligned32;
    uint64_t bufBytes = 0ULL;
    __gm__ float *normalOut0;
    __gm__ float *x0, *x1, *x2, *out0, *out1;
    __ubuf__ float *raw0, *f1, *f2, *zSlotsBuf, *zCompact, *zCompactBuf[2];
    __ubuf__ uint32_t *indices, *zIdx;
};

template<typename T> class LongFloatStream {
public:
    __aicore__ inline void Init(GM_ADDR a,GM_ADDR b,GM_ADDR c,GM_ADDR y,GM_ADDR z,
                               const StreamRowPlan* td)
    {
        t=td;x0=(__gm__ T*)a;x1=(__gm__ T*)b;x2=(__gm__ T*)c;
        out0=(__gm__ T*)y;out1=(__gm__ T*)z;normalOut0=out0;mixedCache=false;
        aligned32=(((uint64_t)a|(uint64_t)b|(uint64_t)c|(uint64_t)y)&31ULL)==0ULL;
        out1Aligned32=((uint64_t)z&31ULL)==0ULL;
        if constexpr(sizeof(T)==4U){
            if(t->totalNum>=(1LL<<24)){
                AscendC::GlobalTensor<T> aGm,bGm,cGm;
                aGm.SetGlobalBuffer(x0,t->totalNum);bGm.SetGlobalBuffer(x1,t->totalNum);cGm.SetGlobalBuffer(x2,t->totalNum);
                aGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                bGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                cGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                x0=aGm.GetPhyAddr(0U);x1=bGm.GetPhyAddr(0U);x2=cGm.GetPhyAddr(0U);
                AscendC::GlobalTensor<T> yGm;
                yGm.SetGlobalBuffer(out0,t->totalNum);yGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                out0=yGm.GetPhyAddr(0U);mixedCache=(((uint64_t)y&511U)==0U);
            }
        }
        if constexpr(sizeof(T)==2U){
            if(t->outputCacheRows!=0 && (((uint64_t)y&511U)==0U)){
                AscendC::GlobalTensor<T> yGm;yGm.SetGlobalBuffer(out0,t->totalNum);
                yGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                out0=yGm.GetPhyAddr(0U);mixedCache=true;
            }
        }
        uint64_t p=6ULL*t->ubFactor*sizeof(T);
        if constexpr(sizeof(T)==4U){
            if(t->ubFactor==8192U){p=5ULL*8192U*4U+1408ULL;}
        }
        if constexpr(sizeof(T)==2U){
            f0=(__ubuf__ float*)p;p+=4096U*4U;
            f1=(__ubuf__ float*)p;p+=4096U*4U;
            f2=(__ubuf__ float*)p;p+=4096U*4U;
        }
        state=(__ubuf__ float*)p;p+=128U*4U;
        indices=(__ubuf__ uint32_t*)p;p+=128U*4U;
        zSlotsBuf=(__ubuf__ float*)p;p+=64U*8U*4U;
        zCompactBuf[0]=(__ubuf__ float*)p;p+=64U*4U;
        zCompactBuf[1]=(__ubuf__ float*)p;p+=64U*4U;
        zCompact=zCompactBuf[0];
        zIdx=(__ubuf__ uint32_t*)p;
        for(uint32_t r=0U;r<64U;++r)zIdx[r]=r*32U;
        for(uint32_t r=0U;r<8U;++r)indices[r]=r*16U*4U;
        asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(0));
        asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(0));
        for(uint32_t filled=8U;filled<128U;filled*=2U){
            asc_add_scalar((__ubuf__ int32_t*)(indices+filled),(__ubuf__ int32_t*)indices,
                (int32_t)(filled/8U*4U),filled);asc_sync_pipe(PIPE_V);
        }
    }
    __aicore__ inline void Process()
    {
        const uint32_t bid=asc_get_block_idx(),base=t->rows/t->usedCores,extra=t->rows%t->usedCores;
        const bool serial=(((uint64_t)out0|(uint64_t)out1)&31U)!=0U;
        if(serial && bid)return;
        first=serial?0U:bid*base+(bid<extra?bid:extra);
        const uint32_t end=serial?t->rows:first+base+(bid<extra?1U:0U);
        cachedEnd=first;
        {
            const uint32_t workers=serial?1U:t->usedCores,quota=t->outputCacheRows/workers,remain=t->outputCacheRows%workers;
            const uint32_t owned=end-first,wanted=quota+(bid<remain?1U:0U);
            cachedEnd=first+(mixedCache?(owned<wanted?owned:wanted):0U);
        }
        if constexpr(sizeof(T)==4U){
            if(t->ubFactor==8192U){Process5Buf8k(end);return;}
        }
        chunks=t->cols/4096U;
        const uint32_t tiles=(end-first)*chunks;
        if(!tiles)return;
        asc_sync();CopyTile(0U,0U);Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t zCount=0U,zStartRow=first;
        for(uint32_t tile=0U;tile<tiles;++tile){
            const uint32_t slot=tile&1U,part=tile%chunks,row=first+tile/chunks;
            Event<PIPE_MTE2,PIPE_V,true>(slot);
            if(tile+1U<tiles){
                const uint32_t other=slot^1U;
                if(tile){
                    Event<PIPE_MTE3,PIPE_MTE2,true>(other);
                    Event<PIPE_V,PIPE_MTE2,true>(other);
                }
                CopyTile(other,tile+1U);Event<PIPE_MTE2,PIPE_V,false>(other);
            }
            SetStage(slot);
            if(!part){asc_duplicate(state,0.0f,128U);asc_sync_pipe(PIPE_V);}
            if constexpr(sizeof(T)==2U){asc_half2float(f0,raw0,4096U);asc_half2float(f1,raw1,4096U);asc_sync_pipe(PIPE_V);}
            asc_mul(f0,f0,f1,4096U);asc_sync_pipe(PIPE_V);
            if constexpr(sizeof(T)==2U){asc_float2half_rn(raw0,f0,4096U);asc_sync_pipe(PIPE_V);}
            Event<PIPE_V,PIPE_MTE3,false>(slot);Event<PIPE_V,PIPE_MTE3,true>(slot);
            __gm__ T* rowOutput=out0;
            if(row<cachedEnd)rowOutput=normalOut0;
            const uint64_t outOff=(uint64_t)row*t->cols+part*4096U;
            if(aligned32 && (((outOff*sizeof(T))&31ULL)==0ULL))asc_copy_ub2gm(rowOutput+outOff,raw0,4096U*sizeof(T));
            else asc_copy_ub2gm_align(rowOutput+outOff,raw0,4096U*sizeof(T));
            if(tile+2U<tiles)Event<PIPE_MTE3,PIPE_MTE2,false>(slot);
            if constexpr(sizeof(T)==2U){asc_half2float(f2,raw2,4096U);asc_sync_pipe(PIPE_V);}
            asc_mul(f2,f1,f2,4096U);asc_sync_pipe(PIPE_V);
            asc_duplicate(f1,0.0f,256U);asc_sync_pipe(PIPE_V);
            asc_set_mask_norm();asc_set_vector_mask(0,0xffffULL);
            for(uint32_t j=0U;j<16U;++j){
                asc_add(f1,f1,f2+j*16U,(uint8_t)16U,1,1,1,2,2,32);asc_sync_pipe(PIPE_V);
            }
            asc_set_vector_mask(~0ULL,~0ULL);asc_set_mask_norm();
            asc_duplicate(f2,0.0f,128U);asc_sync_pipe(PIPE_V);
            for(uint32_t g=0U;g<16U;++g){asc_add(f2,f2,f1+g*16U,16U);asc_sync_pipe(PIPE_V);}
            asc_add(state,state,f2,16U);asc_sync_pipe(PIPE_V);
            if(part+1U==chunks){
                asc_add_scalar(state,state,0.0f,16U);asc_sync_pipe(PIPE_V);
                asc_gather(f1,state,indices,128U);asc_sync_pipe(PIPE_V);
                for(uint32_t stream=1U;stream<4U;++stream){asc_add(f1,f1,f1+stream*32U,32U);asc_sync_pipe(PIPE_V);}
                auto *zPtr=zSlotsBuf+zCount*8U;
                asc_duplicate(zPtr,0.0f,8U);asc_sync_pipe(PIPE_V);
                for(uint32_t lane=0U;lane<4U;++lane){asc_add(zPtr,zPtr,f1+lane*8U,1U);asc_sync_pipe(PIPE_V);}
                if(tile+2U<tiles)Event<PIPE_V,PIPE_MTE2,false>(slot);
                ++zCount;
                if(zCount==64U || tile+1U==tiles){
                    asc_gather(zCompact,zSlotsBuf,zIdx,zCount);asc_sync_pipe(PIPE_V);
                    if constexpr(sizeof(T)==2U){asc_float2half_rn(raw1,zCompact,zCount);asc_sync_pipe(PIPE_V);}
                    asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                    asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(3));
                    const uint32_t zBytes=zCount*sizeof(T);
                    if constexpr(sizeof(T)==2U){
                        asc_copy_ub2gm_align(out1+zStartRow,raw1,zBytes);
                    }else if(out1Aligned32 && (((zStartRow*sizeof(T))&31ULL)==0ULL) && ((zBytes&31U)==0U)){
                        asc_copy_ub2gm(out1+zStartRow,zCompact,zBytes);
                    }else{
                        asc_copy_ub2gm_align(out1+zStartRow,zCompact,zBytes);
                    }
                    if(tile+1U<tiles){
                        asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
                        asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
                    }
                    zStartRow+=zCount;zCount=0U;
                }
            }else if(tile+2U<tiles){
                Event<PIPE_V,PIPE_MTE2,false>(slot);
            }
        }
        asc_sync();
    }
private:
    __aicore__ inline void CopyInput0_8k(uint32_t tile)
    {
        const uint64_t off=(uint64_t)(first+tile/chunks)*t->cols+(tile%chunks)*8192U;
        auto *d0=(__ubuf__ float*)0ULL;
        if(aligned32 && (((off*4ULL)&31ULL)==0ULL))asc_copy_gm2ub(d0,(__gm__ float*)x0+off,8192U*4U);
        else asc_copy_gm2ub_align(d0,(__gm__ float*)x0+off,8192U*4U);
    }
    __aicore__ inline void CopyPartners_8k(uint32_t slot,uint32_t tile)
    {
        const uint64_t p=8192ULL*4U+128ULL+(uint64_t)slot*(8192ULL*8ULL+512ULL);
        const uint64_t off=(uint64_t)(first+tile/chunks)*t->cols+(tile%chunks)*8192U;
        auto *d1=(__ubuf__ float*)p,*d2=(__ubuf__ float*)(p+8192ULL*4U+128ULL);
        if(aligned32 && (((off*4ULL)&31ULL)==0ULL)){
            asc_copy_gm2ub(d1,(__gm__ float*)x1+off,8192U*4U);
            asc_copy_gm2ub(d2,(__gm__ float*)x2+off,8192U*4U);
        }else{
            asc_copy_gm2ub_align(d1,(__gm__ float*)x1+off,8192U*4U);
            asc_copy_gm2ub_align(d2,(__gm__ float*)x2+off,8192U*4U);
        }
    }
    __aicore__ inline void Process5Buf8k(uint32_t end)
    {
        chunks=t->cols/8192U;
        const uint32_t tiles=(end-first)*chunks;
        if(!tiles)return;
        auto *r0=(__ubuf__ float*)0ULL;
        asc_sync();
        CopyInput0_8k(0U);
        CopyPartners_8k(0U,0U);
        Event<PIPE_MTE2,PIPE_V,false>(0U);
        uint32_t zCount=0U,zStartRow=first,zBufIdx=0U;
        bool zBufBusy[2]={false,false};
        for(uint32_t tile=0U;tile<tiles;++tile){
            const uint32_t slot=tile&1U,part=tile%chunks,row=first+tile/chunks;
            if(tile+1U<tiles){
                const uint32_t other=slot^1U;
                if(tile!=0U)Event<PIPE_V,PIPE_MTE2,true>(other);
                CopyPartners_8k(other,tile+1U);
            }
            Event<PIPE_MTE2,PIPE_V,true>(slot);
            const uint64_t p=8192ULL*4U+128ULL+(uint64_t)slot*(8192ULL*8ULL+512ULL);
            auto *p1=(__ubuf__ float*)p,*p2=(__ubuf__ float*)(p+8192ULL*4U+128ULL);
            asc_set_mask_norm();
            asc_set_vector_mask(~0ULL, ~0ULL);
            if(!part){asc_duplicate(state,0.0f,2U,1,8);asc_sync_pipe(PIPE_V);}
            asc_mul(r0,r0,p1,128U,1,1,1,8,8,8);
            asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));
            asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(5));
            __gm__ float* rowOutput=(row<cachedEnd)?(__gm__ float*)normalOut0:(__gm__ float*)out0;
            const uint64_t outOff=(uint64_t)row*t->cols+part*8192U;
            if(aligned32 && (((outOff*4ULL)&31ULL)==0ULL))asc_copy_ub2gm(rowOutput+outOff,r0,8192U*4U);
            else asc_copy_ub2gm_align(rowOutput+outOff,r0,8192U*4U);
            if(tile+1U<tiles){
                asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));
                asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(2));
                CopyInput0_8k(tile+1U);
                Event<PIPE_MTE2,PIPE_V,false>(slot^1U);
            }
            asc_mul(p2,p1,p2,128U,1,1,1,8,8,8);asc_sync_pipe(PIPE_V);
            asc_set_vector_mask(0,0xffffULL);
            for(uint32_t nodeOff=0U;nodeOff<8192U;nodeOff+=4096U){
                auto *node=p2+nodeOff;
                asc_add(p1,node,node+16U,(uint8_t)16U,1,1,1,2,32,32);asc_sync_pipe(PIPE_V);
                for(uint32_t j=2U;j<16U;++j){
                    asc_add(p1,p1,node+j*16U,(uint8_t)16U,1,1,1,2,2,32);asc_sync_pipe(PIPE_V);
                }
                asc_add(p1+288U,p1,p1+16U,1U,1,1,1,2,2,2);asc_sync_pipe(PIPE_V);
                for(uint32_t g=2U;g<16U;++g){asc_add(p1+288U,p1+288U,p1+g*16U,1U,1,1,1,2,2,2);asc_sync_pipe(PIPE_V);}
                asc_add(state,state,p1+288U,1U,1,1,1,2,2,2);asc_sync_pipe(PIPE_V);
            }
            asc_set_vector_mask(~0ULL,~0ULL);
            if(part+1U==chunks){
                asc_add_scalar(state,state,0.0f,16U);asc_sync_pipe(PIPE_V);
                asc_gather(p1,state,indices,128U);asc_sync_pipe(PIPE_V);
                for(uint32_t stream=1U;stream<4U;++stream){asc_add(p1,p1,p1+stream*32U,32U);asc_sync_pipe(PIPE_V);}
                auto *zPtr=zSlotsBuf+zCount*8U;
                asc_add(zPtr,p1,p1+8U,1U);asc_sync_pipe(PIPE_V);
                asc_add(zPtr,zPtr,p1+16U,1U);asc_sync_pipe(PIPE_V);
                asc_add(zPtr,zPtr,p1+24U,1U);asc_sync_pipe(PIPE_V);
                if(tile+2U<tiles)Event<PIPE_V,PIPE_MTE2,false>(slot);
                ++zCount;
                if(zCount==64U || tile+1U==tiles){
                    auto *zc=zCompactBuf[zBufIdx];
                    if(zBufBusy[zBufIdx]){
                        asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3U+zBufIdx));
                        zBufBusy[zBufIdx]=false;
                    }
                    asc_gather(zc,zSlotsBuf,zIdx,zCount);
                    asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(3U+zBufIdx));
                    asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(3U+zBufIdx));
                    const uint32_t zBytes=zCount*4U;
                    if(out1Aligned32 && (((zStartRow*4ULL)&31ULL)==0ULL) && ((zBytes&31U)==0U)){
                        asc_copy_ub2gm((__gm__ float*)out1+zStartRow,zc,zBytes);
                    }else{
                        asc_copy_ub2gm_align((__gm__ float*)out1+zStartRow,zc,zBytes);
                    }
                    if(tile+1U<tiles){
                        asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3U+zBufIdx));
                        zBufBusy[zBufIdx]=true;
                        zBufIdx^=1U;
                    }
                    zStartRow+=zCount;zCount=0U;
                }
            }else if(tile+2U<tiles){
                Event<PIPE_V,PIPE_MTE2,false>(slot);
            }
        }
        if(zBufBusy[0])asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));
        if(zBufBusy[1])asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(4));
        asc_sync();
    }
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
    __aicore__ inline void SetStage(uint32_t slot)
    {
        const uint64_t p=(uint64_t)slot*4096U*3U*sizeof(T);
        raw0=(__ubuf__ T*)p;raw1=(__ubuf__ T*)(p+4096ULL*sizeof(T));raw2=(__ubuf__ T*)(p+8192ULL*sizeof(T));
        if constexpr(sizeof(T)==4U){f0=(__ubuf__ float*)raw0;f1=(__ubuf__ float*)raw1;f2=(__ubuf__ float*)raw2;}
    }
    __aicore__ inline void CopyTile(uint32_t slot,uint32_t tile)
    {
        const uint64_t p=(uint64_t)slot*4096U*3U*sizeof(T);
        const uint64_t off=(uint64_t)(first+tile/chunks)*t->cols+(tile%chunks)*4096U;
        auto *d0=(__ubuf__ T*)p,*d1=(__ubuf__ T*)(p+4096ULL*sizeof(T)),*d2=(__ubuf__ T*)(p+8192ULL*sizeof(T));
        if(aligned32 && (((off*sizeof(T))&31ULL)==0ULL)){
            asc_copy_gm2ub(d0,x0+off,4096U*sizeof(T));
            asc_copy_gm2ub(d1,x1+off,4096U*sizeof(T));
            asc_copy_gm2ub(d2,x2+off,4096U*sizeof(T));
        }else{
            asc_copy_gm2ub_align(d0,x0+off,4096U*sizeof(T));
            asc_copy_gm2ub_align(d1,x1+off,4096U*sizeof(T));
            asc_copy_gm2ub_align(d2,x2+off,4096U*sizeof(T));
        }
    }
    const StreamRowPlan* t;
    uint32_t first,chunks,cachedEnd;
    bool mixedCache,aligned32,out1Aligned32;
    __gm__ T* normalOut0;
    __gm__ T *x0,*x1,*x2,*out0,*out1;
    __ubuf__ T *raw0,*raw1,*raw2;
    __ubuf__ float *f0,*f1,*f2,*state,*zSlotsBuf,*zCompact,*zCompactBuf[2];
    __ubuf__ uint32_t *indices,*zIdx;
};

class ContigFmaHalfStream {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                const PackedRowPlan *td)
    {
        t = td;
        cap = t->ubFactor;
        prepared = Min(t->rows, t->rowBatch);
        x0 = reinterpret_cast<__gm__ half *>(a);
        x1 = reinterpret_cast<__gm__ half *>(b);
        x2 = reinterpret_cast<__gm__ half *>(c);
        out0 = reinterpret_cast<__gm__ half *>(y);
        out1 = reinterpret_cast<__gm__ half *>(z);
        aligned32 = ((reinterpret_cast<uint64_t>(a) | reinterpret_cast<uint64_t>(b) |
                      reinterpret_cast<uint64_t>(c) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL;
        out1Aligned32 = (reinterpret_cast<uint64_t>(z) & 31ULL) == 0ULL;

        const uint64_t totalNum = static_cast<uint64_t>(t->rows) * t->cols;
        if (totalNum * sizeof(half) >= 2ULL * 1024ULL * 1024ULL) {
            AscendC::GlobalTensor<half> aGm, bGm, cGm;
            aGm.SetGlobalBuffer(x0, totalNum);
            bGm.SetGlobalBuffer(x1, totalNum);
            cGm.SetGlobalBuffer(x2, totalNum);
            aGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            bGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            cGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            x0 = const_cast<__gm__ half *>(aGm.GetPhyAddr());
            x1 = const_cast<__gm__ half *>(bGm.GetPhyAddr());
            x2 = const_cast<__gm__ half *>(cGm.GetPhyAddr());
        }

        uint64_t p = ((static_cast<uint64_t>(cap) * 10U + 511ULL) & ~511ULL) + 128ULL;
        acc = reinterpret_cast<__ubuf__ float *>(p);
        p += static_cast<uint64_t>(prepared) * 256U;
        sums = reinterpret_cast<__ubuf__ float *>(p);
        p += 256U * 4U;
        sumHalf[0] = reinterpret_cast<__ubuf__ half *>(p);
        sumHalf[1] = reinterpret_cast<__ubuf__ half *>(p + 512U);
    }

    __aicore__ inline void Process()
    {
        const bool serial = ((reinterpret_cast<uint64_t>(out0) | reinterpret_cast<uint64_t>(out1)) & 511U) != 0U;
        const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
        const uint32_t owned = 128U / sizeof(half);
        const uint32_t groups = (t->rows + owned - 1U) / owned;
        uint32_t row = serial ? (bid != 0U ? t->rows : 0U) : (groups * bid / t->usedCores * owned);
        const uint32_t end = serial ? t->rows : Min(t->rows, groups * (bid + 1U) / t->usedCores * owned);
        if (row >= end) return;

        const uint32_t cols = t->cols;
        const uint32_t remCols = cols & 63U;
        const uint32_t minChunks = cols >> 6U;
        const uint32_t tailBase = minChunks << 6U;
        const uint8_t srcStride = static_cast<uint8_t>(cols);

        asc_sync();
        {
            const uint32_t firstNr = Min(prepared, end - row);
            CopyInputA(row, firstNr);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
            CopyInputsBC(0U, row, firstNr);
            Event<PIPE_MTE2, PIPE_V, false>(0U);
        }

        uint32_t iteration = 0U;
        bool zBusy[2] = {false, false};
        for (; row < end; row += prepared, ++iteration) {
            const uint32_t slot = iteration & 1U;
            const uint32_t nr = Min(prepared, end - row);
            const uint32_t count = nr * cols;
            const uint32_t countPad = (count + 127U) & ~127U;
            const uint64_t off = static_cast<uint64_t>(row) * cols;
            const uint32_t next = row + nr;

            Event<PIPE_MTE2, PIPE_V, true>(slot);
            if (next < end) {
                const uint32_t other = slot ^ 1U;
                if (iteration != 0U) {
                    Event<PIPE_V, PIPE_MTE2, true>(other);
                }
                CopyInputsBC(other, next, Min(prepared, end - next));
                Event<PIPE_MTE2, PIPE_V, false>(other);
            }

            auto *rawA = reinterpret_cast<__ubuf__ half *>(0ULL);
            const uint64_t bcOff = static_cast<uint64_t>(cap) * 2U + static_cast<uint64_t>(slot) * cap * 4U;
            auto *rawB = reinterpret_cast<__ubuf__ half *>(bcOff);
            auto *rawC = reinterpret_cast<__ubuf__ half *>(bcOff + static_cast<uint64_t>(cap) * 2U);

            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
            asc_set_mask_norm();
            asc_set_vector_mask(~0ULL, ~0ULL);
            asc_mul(rawA, rawA, rawB, static_cast<uint8_t>(countPad >> 7U), 1, 1, 1, 8, 8, 8);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
            const uint32_t outBytes = count * sizeof(half);
            if (aligned32 && (((off * sizeof(half)) & 31ULL) == 0ULL) && ((outBytes & 31U) == 0U)) {
                asc_copy_ub2gm(out0 + off, rawA, outBytes);
            } else {
                asc_copy_ub2gm_align(out0 + off, rawA, outBytes);
            }
            if (next < end) {
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
                CopyInputA(next, Min(prepared, end - next));
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
            }

            asc_duplicate(acc, 0.0f, static_cast<uint8_t>(nr), 1, 8);
            asc_sync_pipe(PIPE_V);

            const uint32_t phases = Min(16U, nr);
            for (uint32_t p = 0U; p < phases; ++p) {
                const uint32_t numP = ((nr - 1U - p) >> 4U) + 1U;
                const uint32_t firstOff = p * cols;
                const uint32_t base0 = firstOff & ~15U;
                const uint32_t lead = firstOff & 15U;
                asc_set_vector_mask(0ULL, ~0ULL << lead);
                asc_fma(acc + (p << 6U), rawB + base0, rawC + base0,
                        static_cast<uint8_t>(numP), 1, 1, 1, 128, srcStride, srcStride);
            }
            asc_sync_pipe(PIPE_V);

            if (minChunks > 1U) {
                asc_set_vector_mask(0ULL, ~0ULL);
                for (uint32_t k = 1U; k < minChunks; ++k) {
                    for (uint32_t p = 0U; p < phases; ++p) {
                        const uint32_t numP = ((nr - 1U - p) >> 4U) + 1U;
                        const uint32_t base = ((p * cols) & ~15U) + (k << 6U);
                        asc_fma(acc + (p << 6U), rawB + base, rawC + base,
                                static_cast<uint8_t>(numP), 1, 1, 1, 128, srcStride, srcStride);
                    }
                    asc_sync_pipe(PIPE_V);
                }
            }

            if (remCols != 0U) {
                for (uint32_t p = 0U; p < phases; ++p) {
                    const uint32_t numP = ((nr - 1U - p) >> 4U) + 1U;
                    const uint32_t firstOff = p * cols;
                    const uint32_t base = (firstOff & ~15U) + tailBase;
                    const uint32_t tail = remCols + (firstOff & 15U);
                    const uint64_t mA = (tail >= 64U) ? ~0ULL : (~0ULL >> (64U - tail));
                    asc_set_vector_mask(0ULL, mA);
                    asc_fma(acc + (p << 6U), rawB + base, rawC + base,
                            static_cast<uint8_t>(numP), 1, 1, 1, 128, srcStride, srcStride);
                }
                asc_sync_pipe(PIPE_V);
                if (remCols >= 50U) {
                    for (uint32_t p = 0U; p < phases; ++p) {
                        const uint32_t firstOff = p * cols;
                        const uint32_t tail = remCols + (firstOff & 15U);
                        if (tail > 64U) {
                            const uint32_t numP = ((nr - 1U - p) >> 4U) + 1U;
                            const uint32_t base = (firstOff & ~15U) + tailBase + 64U;
                            asc_set_vector_mask(0ULL, ~0ULL >> (64U - (tail - 64U)));
                            asc_fma(acc + (p << 6U), rawB + base, rawC + base,
                                    static_cast<uint8_t>(numP), 1, 1, 1, 128, srcStride, srcStride);
                        }
                    }
                    asc_sync_pipe(PIPE_V);
                }
            }

            if (row + 2U * prepared < end) {
                Event<PIPE_V, PIPE_MTE2, false>(slot);
            }

            asc_set_vector_mask(~0ULL, ~0ULL);
            asc_repeat_reduce_sum(sums, acc, static_cast<uint8_t>(nr), 1, 1, 8);
            if (zBusy[slot]) {
                asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + slot));
                zBusy[slot] = false;
            }
            asc_sync_pipe(PIPE_V);
            asc_float2half_rn(sumHalf[slot], sums, nr);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + slot));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3U + slot));
            const uint32_t zBytes = nr * sizeof(half);
            if (out1Aligned32 && (((row * sizeof(half)) & 31ULL) == 0ULL) && ((zBytes & 31U) == 0U)) {
                asc_copy_ub2gm(out1 + row, sumHalf[slot], zBytes);
            } else {
                asc_copy_ub2gm_align(out1 + row, sumHalf[slot], zBytes);
            }
            if (next < end) {
                asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3U + slot));
                zBusy[slot] = true;
            }
        }
        if (zBusy[0]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
        if (zBusy[1]) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
        asc_sync();
    }

private:
    template<pipe_t Source, pipe_t Destination, bool Wait>
    __aicore__ inline void Event(uint32_t slot)
    {
        if (slot != 0U) {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(1));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(1));
        } else {
            if constexpr (Wait) asc_sync_wait(Source, Destination, static_cast<event_t>(0));
            else asc_sync_notify(Source, Destination, static_cast<event_t>(0));
        }
    }

    __aicore__ inline void CopyInputA(uint32_t row, uint32_t nr)
    {
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        auto *d0 = reinterpret_cast<__ubuf__ half *>(0ULL);
        if (aligned32 && (((off * sizeof(half)) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(d0, x0 + off, bytes);
        } else {
            asc_copy_gm2ub_align(d0, x0 + off, bytes);
        }
    }

    __aicore__ inline void CopyInputsBC(uint32_t slot, uint32_t row, uint32_t nr)
    {
        const uint64_t p = static_cast<uint64_t>(cap) * 2U + static_cast<uint64_t>(slot) * cap * 4U;
        const uint64_t off = static_cast<uint64_t>(row) * t->cols;
        const uint32_t bytes = nr * t->cols * sizeof(half);
        auto *d1 = reinterpret_cast<__ubuf__ half *>(p);
        auto *d2 = reinterpret_cast<__ubuf__ half *>(p + static_cast<uint64_t>(cap) * 2U);
        if (aligned32 && (((off * sizeof(half)) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(d1, x1 + off, bytes);
            asc_copy_gm2ub(d2, x2 + off, bytes);
        } else {
            asc_copy_gm2ub_align(d1, x1 + off, bytes);
            asc_copy_gm2ub_align(d2, x2 + off, bytes);
        }
    }

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    const PackedRowPlan *t;
    uint32_t cap, prepared;
    bool aligned32, out1Aligned32;
    __gm__ half *x0, *x1, *x2, *out0, *out1;
    __ubuf__ float *acc, *sums;
    __ubuf__ half *sumHalf[2];
};

} // namespace cmg

#endif
