#ifndef CMG_KERNEL_H
#define CMG_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
// CANN 9.0's group-arrive wrapper requires a constant producer pipe.
// All cross-core publication in this project is through MTE3.
#define ffts_cross_core_sync(pipe, config) ffts_cross_core_sync(PIPE_MTE3, config)
#include "c_api/asc_simd.h"
#undef ffts_cross_core_sync
#include "confusion_mul_grad_tiling_data.h"
#include "confusion_mul_grad_tiling_key.h"

namespace cmg {

constexpr uint32_t RowBatch = 16;
constexpr uint32_t ColumnTile = 128;
constexpr uint32_t VectorFloats = 64;
constexpr uint32_t SumLanes = 16;
constexpr uint32_t SumLeaf = 256;
constexpr uint32_t SumNode = 4096;

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t DivUp(uint32_t n, uint32_t d) { return (n + d - 1U) / d; }
__aicore__ inline uint32_t AlignUp(uint32_t n, uint32_t a) { return DivUp(n, a) * a; }

template <pipe_t Producer, pipe_t Consumer, event_t Event>
__aicore__ inline void Handoff()
{
    asc_sync_notify(Producer, Consumer, static_cast<event_t>(Event));
    asc_sync_wait(Producer, Consumer, static_cast<event_t>(Event));
}

__aicore__ inline void RunTinyFloatRows(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z,
                                     uint32_t rows, uint32_t cols)
{
    constexpr uint32_t SlotBytes = 8 * VectorFloats * sizeof(float);
    constexpr auto ready = static_cast<event_t>(0);
    auto *lhs = reinterpret_cast<__ubuf__ float *>(0);
    auto *shared = reinterpret_cast<__ubuf__ float *>(SlotBytes);
    auto *rhs = reinterpret_cast<__ubuf__ float *>(2 * SlotBytes);
    auto *sums = reinterpret_cast<__ubuf__ float *>(3 * SlotBytes);
    const uint32_t count = rows * cols;
    const uint32_t bytes = count * sizeof(float);
    asc_copy_gm2ub_align(lhs, reinterpret_cast<__gm__ float *>(a), bytes);
    asc_copy_gm2ub_align(shared, reinterpret_cast<__gm__ float *>(b), bytes);
    asc_copy_gm2ub_align(rhs, reinterpret_cast<__gm__ float *>(c), bytes);
    Handoff<PIPE_MTE2, PIPE_V, ready>();
    asc_mul(lhs, lhs, shared, count);
    asc_mul(rhs, rhs, shared, count);
    asc_sync_pipe(PIPE_V);
    asc_set_mask_norm();
    asc_set_vector_mask(0, cols == VectorFloats ? ~0ULL : (1ULL << cols) - 1);
    asc_repeat_reduce_sum(sums, rhs, static_cast<uint8_t>(rows), 1, 1, static_cast<uint16_t>(cols / 8));
    Handoff<PIPE_V, PIPE_MTE3, ready>();
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ float *>(y), lhs, bytes);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ float *>(z), sums, rows * sizeof(float));
    asc_sync();
}

template <typename T, bool Cooperative, bool FlatPipeline = false>
class Kernel {
    static constexpr uint32_t BlockElements = 32U / sizeof(T);
    static constexpr event_t Ready = static_cast<event_t>(0);
    static constexpr event_t Published = static_cast<event_t>(1);

public:
    __aicore__ inline Kernel(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                            const ConfusionMulGradTilingData &tiling)
        : lhs(reinterpret_cast<__gm__ T *>(a)), shared(reinterpret_cast<__gm__ T *>(b)),
          rhs(reinterpret_cast<__gm__ T *>(c)), productOut(reinterpret_cast<__gm__ T *>(y)),
          sumOut(reinterpret_cast<__gm__ T *>(z)),
          rows(tiling.rows), cols(tiling.cols), capacity(tiling.tileElements),
          partialPitch(tiling.partialPitch), columnWidth(tiling.columnWidth),
          streamBatch(tiling.rowsPerTile), cachedOutputElements(tiling.cachedOutputRows),
          plan(tiling.reduction)
    {
        const bool aligned = ((reinterpret_cast<uint64_t>(y) | reinterpret_cast<uint64_t>(z)) & 31U) == 0;
        gmAligned32 = ((reinterpret_cast<uint64_t>(a) | reinterpret_cast<uint64_t>(b) |
                        reinterpret_cast<uint64_t>(c) | reinterpret_cast<uint64_t>(y)) & 31ULL) == 0ULL;
        productOutBypass = productOut;
        if constexpr (FlatPipeline) {
            if (tiling.bypassInputCache != 0U && ((reinterpret_cast<uint64_t>(y) & 511ULL) == 0ULL)) {
                AscendC::GlobalTensor<T> yGm;
                yGm.SetGlobalBuffer(productOut, static_cast<uint64_t>(rows) * cols);
                yGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                productOutBypass = const_cast<__gm__ T *>(yGm.GetPhyAddr());
            }
        }
        workers = aligned ? tiling.workers : 1;
        worker = asc_get_block_idx();
        if constexpr (Cooperative) {
            if (workers > 1) {
                // The custom-op launch wrapper already passes the user workspace.
                const auto address = reinterpret_cast<uint64_t>(workspace);
                partial = reinterpret_cast<__gm__ float *>((address + 511U) & ~511ULL);
            }
        }
        uint64_t offset = 0;
        aTile = Allocate<T>(offset, capacity);
        bTile = Allocate<T>(offset, capacity);
        cTile = Allocate<T>(offset, capacity);
        if (plan == CmgReduction::Columns && streamBatch != 0U) {
            const uint64_t slotStepBytes = ((static_cast<uint64_t>(capacity) * sizeof(T) + 511ULL) & ~511ULL);
            const uint64_t slotGroupBytes = 3ULL * slotStepBytes + 512ULL;
            aTile = reinterpret_cast<__ubuf__ T *>(0ULL);
            bTile = reinterpret_cast<__ubuf__ T *>(slotStepBytes + 128ULL);
            cTile = reinterpret_cast<__ubuf__ T *>(2ULL * slotStepBytes + 256ULL);
            aNext = reinterpret_cast<__ubuf__ T *>(slotGroupBytes);
            bNext = reinterpret_cast<__ubuf__ T *>(slotGroupBytes + slotStepBytes + 128ULL);
            cNext = reinterpret_cast<__ubuf__ T *>(slotGroupBytes + 2ULL * slotStepBytes + 256ULL);
            offset = 2ULL * slotGroupBytes + 384ULL;
            const uint32_t pitch = AlignUp(cols, BlockElements);
            phaseStride = AlignUp(cols + BlockElements, 128U);
            if constexpr (sizeof(T) == sizeof(half)) {
                if (workers > 1U && cols != pitch && streamBatch <= 5U) {
                    accum = Allocate<float>(offset, phaseStride);
                    phaseAcc[0] = accum;
                    for (uint32_t k = 1U; k < streamBatch; ++k) {
                        phaseAcc[k] = Allocate<float>(offset, phaseStride);
                    }
                } else {
                    accum = Allocate<float>(offset, pitch);
                }
            } else {
                accum = Allocate<float>(offset, pitch);
            }
            work = reinterpret_cast<__ubuf__ float *>(0ULL);
            bFloat = nullptr;
            firstSum = nullptr;
            secondSum = nullptr;
            rowValues = nullptr;
            indices = nullptr;
            correction = nullptr;
            delta = nullptr;
            next = nullptr;
            return;
        }
        if constexpr (sizeof(T) == sizeof(half)) {
            bFloat = Allocate<float>(offset, capacity);
            work = Allocate<float>(offset, capacity);
        } else {
            bFloat = reinterpret_cast<__ubuf__ float *>(bTile);
            work = reinterpret_cast<__ubuf__ float *>(cTile);
        }
        firstSum = Allocate<float>(offset, AlignUp(DivUp(capacity, VectorFloats), 8));
        secondSum = Allocate<float>(offset, 8);
        rowValues = Allocate<float>(offset, RowBatch * 8);
        indices = Allocate<uint32_t>(offset, RowBatch);
        const uint32_t flatAccumWidth = FlatPipeline ? 8U : columnWidth;
        accum = Allocate<float>(offset, flatAccumWidth);
        correction = Allocate<float>(offset, flatAccumWidth);
        delta = Allocate<float>(offset, flatAccumWidth);
        next = Allocate<float>(offset, flatAccumWidth);
        if constexpr (sizeof(T) == sizeof(float)) {
            if (plan == CmgReduction::Rows) {
                orderedLeaves = Allocate<float>(offset, capacity / SumLanes);
                orderedSums = Allocate<float>(offset, 4 * SumLanes);
            }
        }
        if constexpr (FlatPipeline) {
            uint64_t foff = 0ULL;
            orderedLeaves = Allocate<float>(foff, 1024U);
            firstSum = Allocate<float>(foff, 64U);
            secondSum = Allocate<float>(foff, 8U);
            rowValues = Allocate<float>(foff, 16U);
            accum = Allocate<float>(foff, 8U);
            correction = Allocate<float>(foff, 8U);
            delta = Allocate<float>(foff, 8U);
            next = Allocate<float>(foff, 8U);
            foff = (foff + 511ULL) & ~511ULL;
            aTile = Allocate<T>(foff, capacity + 64U);
            bTile = Allocate<T>(foff, capacity + 32U);
            cTile = Allocate<T>(foff, capacity + 32U);
            foff = (foff + 511ULL) & ~511ULL;
            aNext = Allocate<T>(foff, capacity + 64U);
            bNext = Allocate<T>(foff, capacity + 32U);
            cNext = Allocate<T>(foff, capacity + 32U);
        }
    }

    __aicore__ inline void Run()
    {
        if (worker >= workers) return;
        if (plan == CmgReduction::Rows) {
            if constexpr (sizeof(T) == sizeof(float)) {
                if (cols > VectorFloats) {
                    RunOrderedRows();
                    return;
                }
            }
            RunRows();
        }
        else if (plan == CmgReduction::Columns) RunColumns();
        else RunFlat();
    }

private:
    template <typename U>
    __aicore__ inline static __ubuf__ U *Allocate(uint64_t &offset, uint32_t elements)
    {
        auto *ptr = reinterpret_cast<__ubuf__ U *>(offset);
        offset += static_cast<uint64_t>(elements) * sizeof(U);
        return ptr;
    }

    __aicore__ inline uint32_t Boundary(uint32_t length, uint32_t unit, uint32_t rank) const
    {
        const auto groups = static_cast<uint64_t>(DivUp(length, unit));
        return Min(length, static_cast<uint32_t>((groups * rank / workers) * unit));
    }

    template <typename U>
    __aicore__ inline static void ReadRect(__ubuf__ U *dst, __gm__ U *src, uint32_t height,
                                          uint32_t width, uint32_t gmPitch, uint32_t ubPitch)
    {
        const uint32_t bytes = width * sizeof(U);
        if (height == 1 || (width == gmPitch && width == ubPitch)) {
            asc_copy_gm2ub_align(dst, src, height * bytes);
        } else {
            const uint32_t rounded = AlignUp(bytes, 32);
            asc_copy_gm2ub_align(dst, src, height, bytes, 0, 0,
                (gmPitch - width) * sizeof(U), (ubPitch * sizeof(U) - rounded) / 32U);
        }
    }

    __aicore__ inline void WriteY(uint64_t offset, uint32_t height, uint32_t width,
                                  uint32_t gmPitch, uint32_t ubPitch)
    {
        const uint32_t bytes = width * sizeof(T);
        if (height == 1 || (width == gmPitch && width == ubPitch)) {
            asc_copy_ub2gm_align(productOut + offset, aTile, height * bytes);
        } else {
            const uint32_t rounded = AlignUp(bytes, 32);
            asc_copy_ub2gm_align(productOut + offset, aTile, height, bytes, 0, 0,
                (ubPitch * sizeof(T) - rounded) / 32U, (gmPitch - width) * sizeof(T));
        }
    }

    __aicore__ inline void ComputeTile(uint64_t offset, uint32_t height, uint32_t width,
                                      uint32_t gmPitch, uint32_t ubPitch)
    {
        // DMA supplies the padded block. Reductions and stores ignore padding lanes.
        const uint32_t count = height == 1 ? width : height * ubPitch;
        ReadRect(aTile, lhs + offset, height, width, gmPitch, ubPitch);
        ReadRect(bTile, shared + offset, height, width, gmPitch, ubPitch);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(Ready));
        ReadRect(cTile, rhs + offset, height, width, gmPitch, ubPitch);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(Published));
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(Ready));
        if constexpr (sizeof(T) == sizeof(half)) {
            asc_half2float(bFloat, bTile, count);
            asc_half2float(work, aTile, count);
            asc_sync_pipe(PIPE_V);
            asc_mul(work, work, bFloat, count);
            asc_sync_pipe(PIPE_V);
            asc_float2half_rn(aTile, work, count);
            asc_sync_pipe(PIPE_V);
        } else {
            asc_mul(aTile, aTile, bFloat, count);
        }
        Handoff<PIPE_V, PIPE_MTE3, Ready>();
        WriteY(offset, height, width, gmPitch, ubPitch);

        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(Published));
        if constexpr (sizeof(T) == sizeof(half)) {
            asc_half2float(work, cTile, count);
            asc_sync_pipe(PIPE_V);
        }
        asc_mul(work, bFloat, work, count);
        asc_sync_pipe(PIPE_V);
    }

    __aicore__ inline void WriteZ(uint32_t offset, __ubuf__ float *values, uint32_t count)
    {
        if constexpr (sizeof(T) == sizeof(half)) {
            asc_sync_pipe(PIPE_V);
            asc_float2half_rn(cTile, values, count);
            Handoff<PIPE_V, PIPE_MTE3, Published>();
            asc_copy_ub2gm_align(sumOut + offset, cTile, count * sizeof(T));
        } else {
            Handoff<PIPE_V, PIPE_MTE3, Published>();
            asc_copy_ub2gm_align(sumOut + offset, values, count * sizeof(T));
        }
        // Raw and accumulator slots can be reused by different pipes in the next tile.
        asc_sync();
    }

    __aicore__ inline void Reduce(__ubuf__ float *result, __ubuf__ float *value, uint32_t count)
    {
        const uint32_t first = DivUp(count, VectorFloats);
        if (first == 1) {
            asc_repeat_reduce_sum(result, value, count);
        } else {
            asc_repeat_reduce_sum(firstSum, value, count);
            asc_sync_pipe(PIPE_V);
            if (first <= VectorFloats) {
                asc_repeat_reduce_sum(result, firstSum, first);
            } else {
                asc_repeat_reduce_sum(secondSum, firstSum, first);
                asc_sync_pipe(PIPE_V);
                asc_repeat_reduce_sum(result, secondSum, DivUp(first, VectorFloats));
            }
        }
        asc_sync_pipe(PIPE_V);
    }

    __aicore__ inline void ClearSum(uint32_t count)
    {
        asc_duplicate(accum, 0.0f, count);
        asc_duplicate(correction, 0.0f, count);
        asc_sync_pipe(PIPE_V);
    }

    __aicore__ inline void AddPartial(__ubuf__ float *values, uint32_t count)
    {
        // Compensate the sequence of tile sums in FP32.
        asc_sub(delta, values, correction, count);
        asc_sync_pipe(PIPE_V);
        asc_add(next, accum, delta, count);
        asc_sync_pipe(PIPE_V);
        asc_sub(correction, next, accum, count);
        asc_sync_pipe(PIPE_V);
        asc_sub(correction, correction, delta, count);
        asc_sync_pipe(PIPE_V);
        auto *previous = accum;
        accum = next;
        next = previous;
    }

    __aicore__ inline void FoldRows(uint32_t height, uint32_t pitch)
    {
        if (pitch == VectorFloats) {
            asc_set_mask_norm();
            asc_set_vector_mask(0, ~0ULL);
        }
        for (uint32_t step = 1; step < height; step *= 2) {
            const uint32_t repeatStride = 2 * step * (pitch / 8U);
            if (pitch == VectorFloats && repeatStride <= 255U) {
                const auto repeats = static_cast<uint8_t>(DivUp(height - step, 2 * step));
                const auto stride = static_cast<uint8_t>(repeatStride);
                asc_add(work, work, work + step * pitch, repeats, 1, 1, 1, stride, stride, stride);
            } else {
                for (uint32_t row = 0; row + step < height; row += 2 * step) {
                    auto *first = work + row * pitch;
                    asc_add(first, first, first + step * pitch, pitch);
                }
            }
            asc_sync_pipe(PIPE_V);
        }
    }

    __aicore__ inline void ReduceShortRows(uint32_t height, uint32_t pitch)
    {
        // Each column chunk produces a compact vector of row sums. The
        // second tree adds these chunk sums across rows in parallel.
        const uint32_t chunks = DivUp(cols, VectorFloats);
        asc_set_mask_norm();
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
            const uint32_t width = Min(VectorFloats, cols - chunk * VectorFloats);
            const uint64_t mask = width == VectorFloats ? ~0ULL : (1ULL << width) - 1;
            asc_set_vector_mask(0, mask);
            asc_repeat_reduce_sum(rowValues + chunk * RowBatch, work + chunk * VectorFloats,
                                  static_cast<uint8_t>(height), 1, 1, static_cast<uint16_t>(pitch / 8U));
        }
        asc_sync_pipe(PIPE_V);
        for (uint32_t step = 1; step < chunks; step *= 2) {
            for (uint32_t chunk = 0; chunk + step < chunks; chunk += 2 * step) {
                auto *first = rowValues + chunk * RowBatch;
                asc_add(first, first, first + step * RowBatch, height);
            }
            asc_sync_pipe(PIPE_V);
        }
    }

    __aicore__ inline void RunRows()
    {
        const bool shortRow = cols <= ShortRowWidth && (sizeof(T) == sizeof(half) || cols <= VectorFloats);
        // Padding DMA writes exactly the output bytes owned by this worker.
        const uint32_t rowGroup = sizeof(T) == sizeof(half) && shortRow ? ShortHalfRowGroup : BlockElements;
        const uint32_t begin = Boundary(rows, rowGroup, worker);
        const uint32_t end = Boundary(rows, rowGroup, worker + 1);
        const uint32_t pitch = AlignUp(cols, BlockElements);
        if (pitch > capacity) {
            for (uint32_t row = begin; row < end; ++row) {
                const auto base = static_cast<uint64_t>(row) * cols;
                FlatSum(base, base + cols);
                WriteZ(row, accum, 1);
            }
            return;
        }

        if (!shortRow) {
            for (uint32_t i = 0; i < RowBatch; ++i) indices[i] = i * 32U;
            Handoff<PIPE_S, PIPE_V, Ready>();
        }
        const uint32_t batch = Min(RowBatch, capacity / pitch);
        for (uint32_t row = begin; row < end; row += batch) {
            const uint32_t count = Min(batch, end - row);
            ComputeTile(static_cast<uint64_t>(row) * cols, count, cols, cols, pitch);
            if (shortRow) {
                ReduceShortRows(count, pitch);
                WriteZ(row, rowValues, count);
            } else {
                for (uint32_t i = 0; i < count; ++i) Reduce(rowValues + 8 * i, work + i * pitch, cols);
                asc_gather(accum, rowValues, indices, count);
                WriteZ(row, accum, count);
            }
        }
    }

    __aicore__ inline static void AddSumVector(__ubuf__ float *dst, __ubuf__ float *src)
    {
        asc_add(dst, dst, src, SumLanes);
        asc_sync_pipe(PIPE_V);
    }

    __aicore__ inline static void SumSixteenGroups(__ubuf__ float *dst, __ubuf__ float *src,
                                                     uint32_t groups)
    {
        asc_duplicate(dst, 0.0f, groups * SumLanes);
        asc_sync_pipe(PIPE_V);
        asc_set_mask_norm();
        asc_set_vector_mask(0, 0xffffU);
        // Each repeat owns a different leaf or node. Within each one the
        // sixteen consecutive lane vectors must be added in input order.
        for (uint32_t i = 0; i < SumLanes; ++i) {
            asc_add(dst, dst, src + i * SumLanes, static_cast<uint8_t>(groups), 1, 1, 1, 2, 2, 32);
            asc_sync_pipe(PIPE_V);
        }
    }

    __aicore__ inline void StartOrderedSum()
    {
        asc_duplicate(orderedSums, 0.0f, 4 * SumLanes);
        asc_sync_pipe(PIPE_V);
    }

    __aicore__ inline void ConsumeOrderedTile(__ubuf__ float *products, uint32_t count, uint32_t &nodesDone)
    {
        const uint32_t leaves = count / SumLeaf;
        const uint32_t nodes = leaves / SumLanes;
        if (leaves != 0) SumSixteenGroups(orderedLeaves, products, leaves);
        if (nodes != 0) SumSixteenGroups(firstSum, orderedLeaves, nodes);
        auto *middle = orderedSums + 2 * SumLanes;
        for (uint32_t i = 0; i < nodes; ++i) {
            AddSumVector(middle, firstSum + i * SumLanes);
            if (++nodesDone % SumLanes == 0) {
                AddSumVector(orderedSums + 3 * SumLanes, middle);
                asc_duplicate(middle, 0.0f, SumLanes);
                asc_sync_pipe(PIPE_V);
            }
        }
        for (uint32_t i = nodes * SumLanes; i < leaves; ++i) {
            AddSumVector(orderedSums + SumLanes, orderedLeaves + i * SumLanes);
        }
        for (uint32_t i = leaves * SumLeaf; i + SumLanes <= count; i += SumLanes) {
            AddSumVector(orderedSums, products + i);
        }
    }

    __aicore__ inline void FinishOrderedSum(__ubuf__ float *products, uint32_t count, uint32_t row)
    {
        for (uint32_t level = 1; level < 4; ++level) {
            AddSumVector(orderedSums, orderedSums + level * SumLanes);
        }
        Handoff<PIPE_V, PIPE_S, Ready>();
        // The reference finishes complete four-float groups first, then
        // combines the four lanes after adding the final scalar elements.
        const uint32_t remainder = count % SumLanes;
        auto *tail = products + count - remainder;
        float lanes[4];
        for (uint32_t lane = 0; lane < 4; ++lane) {
            lanes[lane] = orderedSums[lane];
            for (uint32_t i = lane; i < remainder / 4 * 4; i += 4) {
                lanes[lane] += tail[i];
            }
            for (uint32_t i = lane + 4; i < SumLanes; i += 4) {
                lanes[lane] += orderedSums[i];
            }
        }
        float result = 0.0f;
        for (uint32_t i = remainder / 4 * 4; i < remainder; ++i) result += tail[i];
        for (float lane : lanes) result += lane;
        rowValues[row] = result;
        Handoff<PIPE_S, PIPE_V, Ready>();
    }

    __aicore__ inline void WriteOrderedRows(uint32_t row, uint32_t count)
    {
        Handoff<PIPE_S, PIPE_MTE3, Published>();
        asc_copy_ub2gm_align(sumOut + row, rowValues, count * sizeof(float));
        asc_sync();
    }

    __aicore__ inline void RunOrderedRows()
    {
        const uint32_t begin = Boundary(rows, BlockElements, worker);
        const uint32_t end = Boundary(rows, BlockElements, worker + 1);
        const uint32_t pitch = AlignUp(cols, BlockElements);
        if (pitch <= capacity) {
            const uint32_t batch = Min(RowBatch, capacity / pitch);
            for (uint32_t row = begin; row < end; row += batch) {
                const uint32_t height = Min(batch, end - row);
                ComputeTile(static_cast<uint64_t>(row) * cols, height, cols, cols, pitch);
                for (uint32_t i = 0; i < height; ++i) {
                    uint32_t nodesDone = 0;
                    StartOrderedSum();
                    ConsumeOrderedTile(work + i * pitch, cols, nodesDone);
                    FinishOrderedSum(work + i * pitch, cols, i);
                }
                WriteOrderedRows(row, height);
            }
            return;
        }
        const uint32_t chunk = capacity / SumNode * SumNode;
        for (uint32_t row = begin; row < end; ++row) {
            uint32_t nodesDone = 0;
            StartOrderedSum();
            for (uint32_t col = 0; col < cols; col += chunk) {
                const uint32_t count = Min(chunk, cols - col);
                ComputeTile(static_cast<uint64_t>(row) * cols + col, 1, count, count, count);
                ConsumeOrderedTile(work, count, nodesDone);
                if (col + count == cols) {
                    FinishOrderedSum(work, count, 0);
                    WriteOrderedRows(row, 1);
                } else {
                    asc_sync();
                }
            }
        }
    }

    __aicore__ inline void FlatSum(uint64_t begin, uint64_t end)
    {
        if (end - begin <= capacity) {
            const uint32_t count = static_cast<uint32_t>(end - begin);
            ComputeTile(begin, 1, count, count, count);
            Reduce(accum, work, count);
            return;
        }
        ClearSum(1);
        for (uint64_t offset = begin; offset < end; offset += capacity) {
            const uint32_t count = Min(capacity, static_cast<uint32_t>(end - offset));
            ComputeTile(offset, 1, count, count, count);
            Reduce(rowValues, work, count);
            AddPartial(rowValues, 1);
            asc_sync();
        }
    }

    __aicore__ inline void LoadFlatTile(uint32_t slot, uint64_t offset, uint32_t count)
    {
        const uint32_t bytes = count * sizeof(T);
        auto *aDst = slot == 0U ? aTile : aNext;
        auto *bDst = slot == 0U ? bTile : bNext;
        auto *cDst = slot == 0U ? cTile : cNext;
        if (gmAligned32 && (((offset * sizeof(T)) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(aDst, lhs + offset, bytes);
            asc_copy_gm2ub(bDst, shared + offset, bytes);
            asc_copy_gm2ub(cDst, rhs + offset, bytes);
        } else {
            asc_copy_gm2ub_align(aDst, lhs + offset, bytes);
            asc_copy_gm2ub_align(bDst, shared + offset, bytes);
            asc_copy_gm2ub_align(cDst, rhs + offset, bytes);
        }
    }

    __aicore__ inline void StoreFlatY(__gm__ T *dst, __ubuf__ T *src, uint32_t elems, uint64_t gmElemOffset)
    {
        const uint32_t bytes = elems * sizeof(T);
        if (gmAligned32 && (((gmElemOffset * sizeof(T)) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
            asc_copy_ub2gm(dst + gmElemOffset, src, bytes);
        } else {
            asc_copy_ub2gm_align(dst + gmElemOffset, src, bytes);
        }
    }

    __aicore__ inline void StreamFlatSum(uint64_t begin, uint64_t end)
    {
        ClearSum(1);
        constexpr uint32_t VecAccElems = 1024U;
        asc_duplicate(orderedLeaves, 0.0f, VecAccElems);
        asc_sync_pipe(PIPE_V);

        const uint64_t owned = end - begin;
        const uint64_t quota = static_cast<uint64_t>(cachedOutputElements) / workers +
                               (worker < (cachedOutputElements % workers) ? 1ULL : 0ULL);
        const uint64_t rawCachedEnd = begin + (quota < owned ? quota : owned);
        uint64_t cachedEnd = (rawCachedEnd == end) ? end : (rawCachedEnd & ~7ULL);
        if (cachedEnd < begin) cachedEnd = begin;

        const uint32_t initCount = Min(capacity, static_cast<uint32_t>(end - begin));
        LoadFlatTile(0U, begin, initCount);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        uint32_t slot = 0U;
        const uint32_t fmaChunks = capacity / VecAccElems;
        uint32_t accTiles = 0U;
        for (uint64_t offset = begin; offset < end; offset += capacity, slot ^= 1U) {
            const uint32_t count = Min(capacity, static_cast<uint32_t>(end - offset));
            const uint64_t incoming = offset + count;
            const bool reuse = incoming + capacity < end;
            const uint32_t other = slot ^ 1U;
            auto *a = slot == 0U ? aTile : aNext;
            auto *b = slot == 0U ? bTile : bNext;
            auto *c = slot == 0U ? cTile : cNext;
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
            if (incoming < end) {
                if (offset != begin) {
                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(other));
                    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(other));
                }
                LoadFlatTile(other, incoming, Min(capacity, static_cast<uint32_t>(end - incoming)));
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(other));
            }
            const bool directMul = (sizeof(T) == sizeof(float)) && ((count & 63U) == 0U) && ((count >> 6U) <= 255U);
            if (directMul) {
                asc_set_mask_norm();
                asc_set_vector_mask(~0ULL, ~0ULL);
                asc_mul(a, a, b, static_cast<uint8_t>(count >> 6U), 1, 1, 1, 8, 8, 8);
            } else {
                asc_mul(a, a, b, count);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
            if (offset + count <= cachedEnd) {
                StoreFlatY(productOut, a, count, offset);
            } else if (offset >= cachedEnd) {
                StoreFlatY(productOutBypass, a, count, offset);
            } else {
                const uint32_t cachedPart = static_cast<uint32_t>(cachedEnd - offset);
                StoreFlatY(productOut, a, cachedPart, offset);
                StoreFlatY(productOutBypass, a + cachedPart, count - cachedPart, cachedEnd);
            }
            if (reuse) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));
            if (count == capacity) {
                asc_set_mask_norm();
                asc_set_vector_mask(~0ULL, ~0ULL);
                for (uint32_t k = 0U; k < fmaChunks; ++k) {
                    asc_fma(orderedLeaves,
                            reinterpret_cast<__ubuf__ float *>(b) + k * VecAccElems,
                            reinterpret_cast<__ubuf__ float *>(c) + k * VecAccElems,
                            static_cast<uint8_t>(VecAccElems >> 6U), 1, 1, 1, 8, 8, 8);
                    asc_sync_pipe(PIPE_V);
                }
                if (reuse) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
                ++accTiles;
                if (accTiles == 32U) {
                    Reduce(rowValues, orderedLeaves, VecAccElems);
                    AddPartial(rowValues, 1);
                    asc_duplicate(orderedLeaves, 0.0f, VecAccElems);
                    asc_sync_pipe(PIPE_V);
                    accTiles = 0U;
                }
            } else {
                if (directMul) {
                    asc_mul(c, b, c, static_cast<uint8_t>(count >> 6U), 1, 1, 1, 8, 8, 8);
                } else {
                    asc_mul(c, b, c, count);
                }
                asc_sync_pipe(PIPE_V);
                Reduce(rowValues, c, count);
                if (reuse) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
                AddPartial(rowValues, 1);
            }
        }
        if (accTiles != 0U) {
            Reduce(rowValues, orderedLeaves, VecAccElems);
            AddPartial(rowValues, 1);
        }
    }

    __aicore__ inline void RunFlat()
    {
        const uint32_t total = rows * cols;
        const uint32_t begin = Boundary(total, BlockElements, worker);
        const uint32_t end = Boundary(total, BlockElements, worker + 1);
        if (plan == CmgReduction::Identity) {
            for (uint32_t offset = begin; offset < end; offset += capacity) {
                const uint32_t count = Min(capacity, end - offset);
                ComputeTile(offset, 1, count, count, count);
                WriteZ(offset, work, count);
            }
            return;
        }

        if constexpr (FlatPipeline) StreamFlatSum(begin, end);
        else FlatSum(begin, end);
        if constexpr (Cooperative) {
            if (workers > 1) {
                PublishPartial(0, 1);
                WaitForPartials();
                if (worker == 0) MergeStripe(0, 1);
                return;
            }
        }
        WriteZ(0, accum, 1);
    }

    __aicore__ inline void LoadColSlot(uint32_t slot, uint64_t offset, uint32_t height, uint32_t pitch)
    {
        auto *aDst = slot == 0U ? aTile : aNext;
        auto *bDst = slot == 0U ? bTile : bNext;
        auto *cDst = slot == 0U ? cTile : cNext;
        const uint32_t bytes = height * cols * sizeof(T);
        if (cols == pitch && gmAligned32 && (((offset * sizeof(T)) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
            asc_copy_gm2ub(aDst, lhs + offset, bytes);
            asc_copy_gm2ub(bDst, shared + offset, bytes);
            asc_copy_gm2ub(cDst, rhs + offset, bytes);
            return;
        }
        if (phaseAcc[0] != nullptr) {
            if (gmAligned32 && (((offset * sizeof(T)) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
                asc_copy_gm2ub(aDst, lhs + offset, bytes);
                asc_copy_gm2ub(bDst, shared + offset, bytes);
                asc_copy_gm2ub(cDst, rhs + offset, bytes);
            } else {
                asc_copy_gm2ub_align(aDst, lhs + offset, bytes);
                asc_copy_gm2ub_align(bDst, shared + offset, bytes);
                asc_copy_gm2ub_align(cDst, rhs + offset, bytes);
            }
            return;
        }
        ReadRect(aDst, lhs + offset, height, cols, cols, pitch);
        ReadRect(bDst, shared + offset, height, cols, cols, pitch);
        ReadRect(cDst, rhs + offset, height, cols, cols, pitch);
    }

    __aicore__ inline void StreamColumns()
    {
        const uint32_t pitch = AlignUp(cols, BlockElements);
        const uint32_t begin = Boundary(rows, BlockElements, worker);
        const uint32_t end = Boundary(rows, BlockElements, worker + 1U);
        if (begin >= end) {
            if constexpr (Cooperative) {
                if (workers > 1U) {
                    asc_duplicate(accum, 0.0f, cols);
                    PublishPartial(0U, cols);
                    WaitForPartials();
                    const uint32_t mergeTile = (sizeof(T) == sizeof(float)) ? ColumnTile : VectorFloats;
                    for (uint32_t col = worker * mergeTile; col < cols; col += workers * mergeTile) {
                        MergeStripe(col, Min(mergeTile, cols - col));
                    }
                }
            }
            return;
        }

        if constexpr (sizeof(T) == sizeof(half)) {
            if (workers == 1U) {
                asc_duplicate(phaseAcc[0] != nullptr ? phaseAcc[0] : accum,
                              0.0f,
                              phaseAcc[0] != nullptr ? (streamBatch * phaseStride) : pitch);
                asc_sync_pipe(PIPE_V);
                auto *comp = reinterpret_cast<__ubuf__ float *>(aNext);
                auto *dlt = reinterpret_cast<__ubuf__ float *>(bNext);
                auto *nxt = reinterpret_cast<__ubuf__ float *>(cNext);
                auto *blk = comp + pitch;
                asc_duplicate(comp, 0.0f, pitch);
                asc_sync_pipe(PIPE_V);
                const uint32_t singleBatch = capacity / pitch;
                for (uint32_t row = begin; row < end; row += singleBatch) {
                    const uint32_t height = Min(singleBatch, end - row);
                    const uint64_t offset = static_cast<uint64_t>(row) * cols;
                    LoadColSlot(0U, offset, height, pitch);
                    Handoff<PIPE_MTE2, PIPE_V, Ready>();
                    asc_set_mask_norm();
                    asc_set_vector_mask(~0ULL, ~0ULL);
                    asc_mul(aTile, aTile, bTile, height * pitch);
                    Handoff<PIPE_V, PIPE_MTE3, Ready>();
                    if (height == 1U || cols == pitch) {
                        asc_copy_ub2gm_align(productOut + offset, aTile, height * cols * sizeof(T));
                    } else {
                        const uint32_t bytes = cols * sizeof(T);
                        const uint32_t rounded = AlignUp(bytes, 32U);
                        asc_copy_ub2gm_align(productOut + offset, aTile, height, bytes, 0, 0,
                                             (pitch * sizeof(T) - rounded) / 32U, 0U);
                    }
                    asc_duplicate(blk, 0.0f, pitch);
                    asc_sync_pipe(PIPE_V);
                    for (uint32_t r = 0U; r < height; ++r) {
                        asc_fma(blk, bTile + r * pitch, cTile + r * pitch, cols);
                        asc_sync_pipe(PIPE_V);
                    }
                    asc_sub(dlt, blk, comp, cols);
                    asc_sync_pipe(PIPE_V);
                    asc_add(nxt, accum, dlt, cols);
                    asc_sync_pipe(PIPE_V);
                    asc_sub(comp, nxt, accum, cols);
                    asc_sync_pipe(PIPE_V);
                    asc_sub(comp, comp, dlt, cols);
                    asc_sync_pipe(PIPE_V);
                    asc_add_scalar(accum, nxt, 0.0f, cols);
                    asc_sync();
                }
                cTile = reinterpret_cast<__ubuf__ T *>(0ULL);
                WriteZ(0U, accum, cols);
                return;
            }
        }
        LoadColSlot(0U, static_cast<uint64_t>(begin) * cols, Min(streamBatch, end - begin), pitch);
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        if (phaseAcc[0] != nullptr) {
            asc_duplicate(phaseAcc[0], 0.0f, streamBatch * phaseStride);
        } else {
            asc_duplicate(accum, 0.0f, pitch);
        }
        asc_sync_pipe(PIPE_V);

        uint32_t slot = 0U;
        for (uint32_t row = begin; row < end; row += streamBatch, slot ^= 1U) {
            const uint32_t height = Min(streamBatch, end - row);
            const uint64_t offset = static_cast<uint64_t>(row) * cols;
            const uint32_t nextRow = row + streamBatch;
            if (nextRow < end) {
                const uint32_t other = slot ^ 1U;
                if (row != begin) {
                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(other));
                    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(other));
                }
                LoadColSlot(other, static_cast<uint64_t>(nextRow) * cols,
                            Min(streamBatch, end - nextRow), pitch);
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(other));
            }
            auto *a = slot == 0U ? aTile : aNext;
            auto *b = slot == 0U ? bTile : bNext;
            auto *c = slot == 0U ? cTile : cNext;
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));

            asc_set_mask_norm();
            asc_set_vector_mask(~0ULL, ~0ULL);
            const bool contigHalf = (phaseAcc[0] != nullptr);
            asc_mul(a, a, b, contigHalf ? (height * cols) : (height * pitch));
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
            if (contigHalf || height == 1U || cols == pitch) {
                const uint32_t bytes = height * cols * sizeof(T);
                if (gmAligned32 && (((offset * sizeof(T)) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
                    asc_copy_ub2gm(productOut + offset, a, bytes);
                } else {
                    asc_copy_ub2gm_align(productOut + offset, a, bytes);
                }
            } else {
                const uint32_t bytes = cols * sizeof(T);
                const uint32_t rounded = AlignUp(bytes, 32U);
                asc_copy_ub2gm_align(productOut + offset, a, height, bytes, 0, 0,
                                     (pitch * sizeof(T) - rounded) / 32U, 0U);
            }
            const bool reuse = nextRow + streamBatch < end;
            if (reuse) {
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));
            }
            if (contigHalf) {
                if constexpr (sizeof(T) == sizeof(half)) {
                    auto *bh = reinterpret_cast<__ubuf__ half *>(b);
                    auto *ch = reinterpret_cast<__ubuf__ half *>(c);
                    for (uint32_t r = 0U; r < height; ++r) {
                        const uint32_t firstOff = r * cols;
                        const uint32_t base0 = firstOff & ~15U;
                        const uint32_t lead = firstOff & 15U;
                        asc_fma(phaseAcc[r], bh + base0, ch + base0, cols + lead);
                    }
                    asc_sync_pipe(PIPE_V);
                }
            } else {
                if constexpr (sizeof(T) == sizeof(float)) {
                    const uint32_t elems = height * pitch;
                    if ((elems & 63U) == 0U && (elems >> 6U) <= 255U) {
                        asc_mul(c, b, c, static_cast<uint8_t>(elems >> 6U), 1, 1, 1, 8, 8, 8);
                    } else {
                        asc_mul(c, b, c, elems);
                    }
                    asc_sync_pipe(PIPE_V);
                    uint32_t active = height;
                    while (active > 1U) {
                        const uint32_t halfRows = active >> 1U;
                        const uint32_t odd = active & 1U;
                        const uint32_t foldElems = halfRows * pitch;
                        if ((foldElems & 63U) == 0U && (foldElems >> 6U) <= 255U) {
                            asc_add(c, c, c + (halfRows + odd) * pitch, static_cast<uint8_t>(foldElems >> 6U), 1, 1, 1, 8, 8, 8);
                        } else {
                            asc_add(c, c, c + (halfRows + odd) * pitch, foldElems);
                        }
                        asc_sync_pipe(PIPE_V);
                        active = halfRows + odd;
                    }
                    asc_add(accum, accum, c, cols);
                    asc_sync_pipe(PIPE_V);
                } else {
                    for (uint32_t r = 0U; r < height; ++r) {
                        asc_fma(accum, b + r * pitch, c + r * pitch, cols);
                        asc_sync_pipe(PIPE_V);
                    }
                }
            }
            if (reuse) {
                asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
            }
        }
        const uint64_t freeBytes = 6ULL * capacity * sizeof(T);
        if (phaseAcc[0] != nullptr) {
            asc_sync();
            if (streamBatch >= 2U &&
                (2U * streamBatch - 1U) * static_cast<uint64_t>(phaseStride) * sizeof(float) <= freeBytes) {
                auto *curIdxBase = reinterpret_cast<__ubuf__ uint32_t *>(0ULL);
                auto *shiftTmpBase = reinterpret_cast<__ubuf__ float *>(curIdxBase + (streamBatch - 1U) * phaseStride);
                auto *baseIdx = reinterpret_cast<__ubuf__ uint32_t *>(shiftTmpBase + (streamBatch - 1U) * phaseStride);
                for (uint32_t j = 0U; j < 8U; ++j) baseIdx[j] = j * 4U;
                Handoff<PIPE_S, PIPE_V, Ready>();
                asc_set_mask_norm();
                asc_set_vector_mask(~0ULL, ~0ULL);
                for (uint32_t filled = 8U; filled < phaseStride; filled *= 2U) {
                    const uint32_t chunk = Min(filled, phaseStride - filled);
                    asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(baseIdx + filled),
                                   reinterpret_cast<__ubuf__ int32_t *>(baseIdx),
                                   static_cast<int32_t>(filled * 4U), chunk);
                    asc_sync_pipe(PIPE_V);
                }

                __ubuf__ float *srcPtr[4] = {nullptr, nullptr, nullptr, nullptr};
                bool anyShift = false;
                for (uint32_t r = 1U; r < streamBatch; ++r) {
                    const uint32_t k = r - 1U;
                    const uint32_t lead = (r * cols) & 15U;
                    if ((lead & 7U) != 0U) {
                        anyShift = true;
                        asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(curIdxBase + k * phaseStride),
                                       reinterpret_cast<__ubuf__ int32_t *>(baseIdx),
                                       static_cast<int32_t>((lead & 7U) * 4U), cols);
                    }
                }
                if (anyShift) asc_sync_pipe(PIPE_V);
                for (uint32_t r = 1U; r < streamBatch; ++r) {
                    const uint32_t k = r - 1U;
                    const uint32_t lead = (r * cols) & 15U;
                    if ((lead & 7U) == 0U) {
                        srcPtr[k] = phaseAcc[r] + lead;
                    } else {
                        srcPtr[k] = shiftTmpBase + k * phaseStride;
                        asc_gather(srcPtr[k], phaseAcc[r] + (lead & ~7U), curIdxBase + k * phaseStride, cols);
                    }
                }
                if (anyShift) asc_sync_pipe(PIPE_V);

                const uint32_t numPhases = streamBatch - 1U;
                if (numPhases == 4U) {
                    asc_add(accum, accum, srcPtr[0], cols);
                    asc_add(srcPtr[2], srcPtr[2], srcPtr[3], cols);
                    asc_sync_pipe(PIPE_V);
                    asc_add(accum, accum, srcPtr[1], cols);
                    asc_sync_pipe(PIPE_V);
                    asc_add(accum, accum, srcPtr[2], cols);
                    asc_sync_pipe(PIPE_V);
                } else {
                    for (uint32_t k = 0U; k < numPhases; ++k) {
                        asc_add(accum, accum, srcPtr[k], cols);
                        asc_sync_pipe(PIPE_V);
                    }
                }
            } else {
                auto *shiftTmp = reinterpret_cast<__ubuf__ float *>(0ULL);
                auto *baseIdx = reinterpret_cast<__ubuf__ uint32_t *>(shiftTmp + phaseStride);
                auto *curIdx = baseIdx + phaseStride;
                for (uint32_t j = 0U; j < 8U; ++j) baseIdx[j] = j * 4U;
                Handoff<PIPE_S, PIPE_V, Ready>();
                asc_set_mask_norm();
                asc_set_vector_mask(~0ULL, ~0ULL);
                for (uint32_t filled = 8U; filled < phaseStride; filled *= 2U) {
                    const uint32_t chunk = Min(filled, phaseStride - filled);
                    asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(baseIdx + filled),
                                   reinterpret_cast<__ubuf__ int32_t *>(baseIdx),
                                   static_cast<int32_t>(filled * 4U), chunk);
                    asc_sync_pipe(PIPE_V);
                }
                for (uint32_t r = 1U; r < streamBatch; ++r) {
                    const uint32_t lead = (r * cols) & 15U;
                    if ((lead & 7U) == 0U) {
                        asc_add(accum, accum, phaseAcc[r] + lead, cols);
                        asc_sync_pipe(PIPE_V);
                    } else {
                        asc_add_scalar(reinterpret_cast<__ubuf__ int32_t *>(curIdx),
                                       reinterpret_cast<__ubuf__ int32_t *>(baseIdx),
                                       static_cast<int32_t>((lead & 7U) * 4U), cols);
                        asc_sync_pipe(PIPE_V);
                        asc_gather(shiftTmp, phaseAcc[r] + (lead & ~7U), curIdx, cols);
                        asc_sync_pipe(PIPE_V);
                        asc_add(accum, accum, shiftTmp, cols);
                        asc_sync_pipe(PIPE_V);
                    }
                }
            }
        } else {
            asc_sync();
        }

        if constexpr (Cooperative) {
            if (workers > 1U) {
                PublishPartial(0U, cols);
                WaitForPartials();
                const uint32_t mergeTile = VectorFloats;
                for (uint32_t col = worker * mergeTile; col < cols; col += workers * mergeTile) {
                    MergeStripe(col, Min(mergeTile, cols - col));
                }
                return;
            }
        }
        if constexpr (sizeof(T) == sizeof(half)) {
            asc_sync();
            cTile = reinterpret_cast<__ubuf__ T *>(0ULL);
        }
        WriteZ(0U, accum, cols);
    }

    __aicore__ inline void RunColumns()
    {
        if (streamBatch != 0U) {
            StreamColumns();
            return;
        }
        const uint32_t fullPitch = AlignUp(cols, BlockElements);
        if (workers == 1 && cols <= ColumnTile && rows <= 128U && rows * fullPitch <= capacity) {
            ComputeTile(0, rows, cols, cols, fullPitch);
            FoldRows(rows, fullPitch);
            WriteZ(0, work, cols);
            return;
        }
        const uint32_t begin = Boundary(rows, BlockElements, worker);
        const uint32_t end = Boundary(rows, BlockElements, worker + 1);
        for (uint32_t col = 0; col < cols; col += columnWidth) {
            const uint32_t width = Min(columnWidth, cols - col);
            const uint32_t pitch = AlignUp(width, BlockElements);
            const uint32_t batch = Min(32U, capacity / pitch);
            ClearSum(pitch);
            for (uint32_t row = begin; row < end; row += batch) {
                const uint32_t height = Min(batch, end - row);
                ComputeTile(static_cast<uint64_t>(row) * cols + col, height, width, cols, pitch);
                FoldRows(height, pitch);
                AddPartial(work, width);
                asc_sync();
            }
            if constexpr (Cooperative) {
                if (workers > 1) {
                    PublishPartial(col, width);
                    continue;
                }
            }
            WriteZ(col, accum, width);
        }

        if constexpr (Cooperative) {
            if (workers > 1) {
                WaitForPartials();
                const uint32_t mergeTile = VectorFloats;
                for (uint32_t col = worker * mergeTile; col < cols; col += workers * mergeTile) {
                    MergeStripe(col, Min(mergeTile, cols - col));
                }
            }
        }
    }

    __aicore__ inline void PublishPartial(uint32_t col, uint32_t width)
    {
        Handoff<PIPE_V, PIPE_MTE3, Published>();
        auto *dst = partial + static_cast<uint64_t>(worker) * partialPitch + col;
        const uint32_t alignedWidth = AlignUp(width, 8U);
        const uint32_t bytes = (col == 0U && alignedWidth <= partialPitch)
            ? (alignedWidth * sizeof(float))
            : (width * sizeof(float));
        if (((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL) && ((bytes & 31U) == 0U)) {
            asc_copy_ub2gm(dst, accum, bytes);
        } else {
            asc_copy_ub2gm_align(dst, accum, bytes);
        }
        asc_sync();
    }

    __aicore__ inline void WaitForPartials()
    {
        // SDK 9.0's three-argument form uses mode 0 for the AIV group.
        asc_sync_block_arrive(PIPE_MTE3, 0, 8);
        asc_sync_block_wait(8);
    }

    __aicore__ inline void MergeStripe(uint32_t col, uint32_t width)
    {
        const uint32_t pitch = AlignUp(width, 8);
        if (pitch != width) {
            asc_duplicate(work, 0.0f, pitch * workers);
            Handoff<PIPE_V, PIPE_MTE2, Ready>();
        }
        ReadRect(work, partial + col, workers, width, partialPitch, pitch);
        Handoff<PIPE_MTE2, PIPE_V, Ready>();
        FoldRows(workers, pitch);
        WriteZ(col, work, width);
    }

    __gm__ T *lhs, *shared, *rhs, *productOut, *sumOut;
    __gm__ T *productOutBypass = nullptr;
    const uint32_t rows, cols, capacity, partialPitch, columnWidth, streamBatch, cachedOutputElements;
    const CmgReduction plan;
    bool gmAligned32 = false;
    uint32_t worker, workers;
    __gm__ float *partial = nullptr;
    __ubuf__ T *aTile, *bTile, *cTile;
    __ubuf__ float *bFloat, *work, *firstSum, *secondSum, *rowValues;
    __ubuf__ uint32_t *indices;
    __ubuf__ float *accum, *correction, *delta, *next;
    __ubuf__ float *orderedLeaves = nullptr, *orderedSums = nullptr;
    __ubuf__ T *aNext = nullptr, *bNext = nullptr, *cNext = nullptr;
    __ubuf__ float *phaseAcc[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    uint32_t phaseStride = 0U;
};

} // namespace cmg

#endif
