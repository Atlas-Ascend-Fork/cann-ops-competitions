#ifndef L2_CACHE_HINT
#define L2_CACHE_HINT 1
#endif
#include "confusion_mul_grad.h"
#include "confusion_mul_grad_fast_rows.h"
#include "confusion_mul_grad_stream_rows.h"

namespace cmg {

template <typename T>
__aicore__ inline GM_ADDR StreamingAddress(GM_ADDR input, uint32_t count)
{
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input), count);
    tensor.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    return reinterpret_cast<GM_ADDR>(tensor.GetPhyAddr(0));
}

} // namespace cmg

template <uint32_t schMode>
__global__ __aicore__ void confusion_mul_grad(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2,
                                            GM_ADDR output0, GM_ADDR output1, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionMulGradTilingData);
    if constexpr (schMode >= CMG_SHORT_FLOAT_KEY_BEGIN && schMode <= CMG_SHORT_FLOAT_KEY_END) {
        if (static_cast<uint32_t>(asc_get_block_idx()) != 0U) return;
        static_assert(CmgShortFloatGroupsPerVector == cmg::VectorFloats / cmg::SumLanes);
        constexpr uint32_t geometry = schMode - CMG_SHORT_FLOAT_KEY_BEGIN;
        constexpr uint32_t rows = geometry / CmgShortFloatGroupsPerVector + 1U;
        constexpr uint32_t cols = (geometry % CmgShortFloatGroupsPerVector + 1U) * cmg::SumLanes;
        cmg::RunFastSmallRowsFp32Const<rows, cols>(input0, input1, input2, output0, output1);
        return;
    }
    if constexpr (schMode >= CMG_COLUMN_KEY_BEGIN && schMode <= CMG_COLUMN_KEY_END) {
        if (static_cast<uint32_t>(asc_get_block_idx()) > 8U) return;
        asc_init();
        constexpr uint32_t rows = 2U * cmg::SumLanes + (schMode - CMG_COLUMN_KEY_BEGIN);
        cmg::RunColsSingleFp32Const<rows, cmg::VectorFloats>(input0, input1, input2, output0, output1);
        return;
    }
    if constexpr (schMode == CMG_FAST_RAGGED_ROWS_FP16) {
        const uint32_t bid = static_cast<uint32_t>(asc_get_block_idx());
        if (bid >= 2U) return;
        asc_init();
        constexpr uint32_t FixedBufHalfs = 4176U;
        constexpr uint32_t PreElems = 1024U;
        constexpr uint32_t PreBytes = PreElems * sizeof(half);
        if (bid == 0U) {
            auto *gmB = reinterpret_cast<__gm__ half *>(input1);
            auto *gmC = reinterpret_cast<__gm__ half *>(input2);
            const bool bcAl = ((reinterpret_cast<uint64_t>(gmB) | reinterpret_cast<uint64_t>(gmC)) & 31ULL) == 0ULL;
            auto *rawB = reinterpret_cast<__ubuf__ half *>(0ULL);
            auto *rawC = rawB + FixedBufHalfs;
            cmg::CopyGm2UbFast(rawB, gmB, PreBytes, bcAl);
            cmg::CopyGm2UbFast(rawC, gmC, PreBytes, bcAl);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        } else {
            auto *gmA = reinterpret_cast<__gm__ half *>(input0);
            auto *gmB = reinterpret_cast<__gm__ half *>(input1);
            const bool abAl = ((reinterpret_cast<uint64_t>(gmA) | reinterpret_cast<uint64_t>(gmB)) & 31ULL) == 0ULL;
            auto *rawA = reinterpret_cast<__ubuf__ half *>(0ULL);
            auto *rawB = rawA + FixedBufHalfs;
            cmg::CopyGm2UbFast(rawA, gmA, PreBytes, abAl);
            cmg::CopyGm2UbFast(rawB, gmB, PreBytes, abAl);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        }
        const auto shape = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
        const uint32_t rows = static_cast<uint32_t>(shape);
        const uint32_t cols = static_cast<uint32_t>(shape >> 32);
        cmg::RunFastRagged2RowFp16(input0, input1, input2, output0, output1, rows, cols, bid);
        return;
    }
    if constexpr (schMode == CMG_FAST_ROWS_FP32) {
        asc_init();
        const auto shape = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
        const uint32_t rows = static_cast<uint32_t>(shape);
        const uint32_t cols = static_cast<uint32_t>(shape >> 32);
        cmg::RunPhaseFoldFp32(input0, input1, input2, output0, output1, rows, cols);
        return;
    }
    asc_init();
    if constexpr (schMode >= CMG_LEAF_KEY_BEGIN && schMode <= CMG_LEAF_KEY_END) {
        constexpr uint32_t Tile = CmgLeafRowTile;
        constexpr uint32_t geometry = schMode - CMG_LEAF_KEY_BEGIN;
        constexpr uint32_t leaves = geometry / Tile + 1U;
        constexpr uint32_t tail = geometry % Tile + 1U;
        constexpr uint32_t cols = leaves * cmg::SumLanes * cmg::SumLanes;
        const uint32_t block = static_cast<uint32_t>(asc_get_block_idx());
        const uint64_t offset = static_cast<uint64_t>(block) * Tile * cols * sizeof(half);
        auto a = input0 + offset, b = input1 + offset, c = input2 + offset;
        auto y = output0 + offset, z = output1 + static_cast<uint64_t>(block) * Tile * sizeof(half);
        if constexpr (tail != Tile) {
            if (block + 1U == static_cast<uint32_t>(asc_get_block_num())) {
                cmg::RunAlignedFp16Leaf<leaves, tail>(a, b, c, y, z);
                return;
            }
        }
        cmg::RunAlignedFp16Leaf<leaves, Tile>(a, b, c, y, z);
        return;
    }
    if constexpr (schMode == CMG_FAST_SMALL_ROWS_FP32) {
        const auto shape = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
        const uint32_t rows = static_cast<uint32_t>(shape);
        const uint32_t cols = static_cast<uint32_t>(shape >> 32);
        cmg::RunFastSmallRowsFp32(input0, input1, input2, output0, output1, rows, cols,
                                  reinterpret_cast<__gm__ const uint64_t *>(tiling + 8));
    } else if constexpr (schMode == CMG_FAST_ROWS_FP16) {
        const auto shape = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
        const uint32_t rows = static_cast<uint32_t>(shape);
        const uint32_t cols = static_cast<uint32_t>(shape >> 32);
        cmg::RunFastRowsFp16(input0, input1, input2, output0, output1, rows, cols,
                             reinterpret_cast<__gm__ const uint64_t *>(tiling + 8));
    } else if constexpr (schMode == CMG_FAST_COLS_FP32) {
        const auto shape = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
        const uint32_t rows = static_cast<uint32_t>(shape);
        const uint32_t cols = static_cast<uint32_t>(shape >> 32);
        cmg::RunColsPipelinedFp32(input0, input1, input2, output0, output1, rows, cols);
    } else if constexpr (schMode == CMG_FAST_ALL_FP16) {
        if (asc_get_block_idx() == 0U && asc_get_block_num() > 1U) {
            constexpr uint32_t n0 = 6144U;
            constexpr uint32_t p0 = n0 + 64U;
            auto *gmB = reinterpret_cast<__gm__ half *>(input1);
            auto *gmC = reinterpret_cast<__gm__ half *>(input2);
            const bool bcAl = ((reinterpret_cast<uint64_t>(gmB) | reinterpret_cast<uint64_t>(gmC)) & 31ULL) == 0ULL;
            cmg::CopyGm2UbFast(reinterpret_cast<__ubuf__ half *>(0ULL), gmB, n0 * sizeof(half), bcAl);
            cmg::CopyGm2UbFast(reinterpret_cast<__ubuf__ half *>(0ULL) + p0, gmC, n0 * sizeof(half), bcAl);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        }
        const auto shape = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
        const uint32_t rows = static_cast<uint32_t>(shape);
        const uint32_t cols = static_cast<uint32_t>(shape >> 32);
        cmg::RunFastAllFp16(input0, input1, input2, output0, output1, rows * cols);
    } else {
        if constexpr (schMode == CMG_DOUBLE_INPUT_HALF) {
            const auto shape = *reinterpret_cast<__gm__ const uint64_t *>(tiling);
            const uint32_t tdRows = static_cast<uint32_t>(shape);
            const uint32_t tdCols = static_cast<uint32_t>(shape >> 32);
            auto *tdRaw = reinterpret_cast<__gm__ const ConfusionMulGradTilingData *>(tiling);
            const cmg::StreamRowPlan plan{
                tdRows, tdCols, static_cast<uint32_t>(asc_get_block_num()),
                tdRaw->tileElements, tdRaw->rowsPerTile, tdRows * tdCols, 0U};
            if (tdCols < cmg::SumNode) {
                cmg::DoubleFmaHalfRows<false> kernel;
                kernel.Init(input0, input1, input2, output0, output1, &plan);
                kernel.Process();
            } else {
                cmg::DoubleInputHalfRows<half> kernel;
                kernel.Init(input0, input1, input2, output0, output1, &plan);
                kernel.Process();
            }
            return;
        }
        GET_TILING_DATA_WITH_STRUCT(ConfusionMulGradTilingData, tilingData, tiling);
        constexpr bool merge = schMode == CMG_HALF_MERGE || schMode == CMG_FLOAT_MERGE;
        if constexpr (schMode == CMG_STREAM_FLOAT_SUM) {
            if (tilingData.bypassInputCache != 0) {
                const uint32_t count = tilingData.rows * tilingData.cols;
                input0 = cmg::StreamingAddress<float>(input0, count);
                input1 = cmg::StreamingAddress<float>(input1, count);
                input2 = cmg::StreamingAddress<float>(input2, count);
            }
            cmg::Kernel<float, true, true> kernel(input0, input1, input2, output0, output1, workspace, tilingData);
            kernel.Run();
        } else if constexpr (schMode >= CMG_DOUBLE_INPUT_HALF && schMode <= CMG_LONG_FLOAT_STREAM) {
            const cmg::StreamRowPlan plan{
                tilingData.rows, tilingData.cols, tilingData.workers, tilingData.tileElements,
                tilingData.rowsPerTile, tilingData.rows * tilingData.cols, tilingData.cachedOutputRows};
            if constexpr (schMode == CMG_DOUBLE_INPUT_HALF) {
                if (plan.cols < cmg::SumNode) {
                    cmg::DoubleFmaHalfRows<false> kernel;
                    kernel.Init(input0, input1, input2, output0, output1, &plan);
                    kernel.Process();
                } else {
                    cmg::DoubleInputHalfRows<half> kernel;
                    kernel.Init(input0, input1, input2, output0, output1, &plan);
                    kernel.Process();
                }
            } else if constexpr (schMode == CMG_DOUBLE_PARTNER_HALF) {
                if (plan.cols < cmg::SumNode) {
                    cmg::DoubleFmaHalfRows<true> kernel;
                    kernel.Init(input0, input1, input2, output0, output1, &plan);
                    kernel.Process();
                } else {
                    cmg::DoublePartnerHalfRows<half> kernel;
                    kernel.Init(cmg::StreamingAddress<half>(input0, plan.totalNum),
                                cmg::StreamingAddress<half>(input1, plan.totalNum),
                                cmg::StreamingAddress<half>(input2, plan.totalNum), output0, output1, &plan);
                    kernel.Process();
                }
            } else if constexpr (schMode == CMG_RAGGED_FLOAT_STREAM) {
                cmg::RaggedFloatStream<float> kernel;
                if (tilingData.bypassInputCache != 0U) {
                    input0 = cmg::StreamingAddress<float>(input0, plan.totalNum);
                    input1 = cmg::StreamingAddress<float>(input1, plan.totalNum);
                    input2 = cmg::StreamingAddress<float>(input2, plan.totalNum);
                }
                kernel.Init(input0, input1, input2, output0, output1, &plan);
                kernel.Process();
            } else if constexpr (schMode == CMG_ALIGNED_FLOAT_STREAM) {
                cmg::DoublePartnerFloatStream kernel;
                kernel.Init(input0, input1, input2, output0, output1, &plan);
                kernel.Process();
            } else {
                cmg::LongFloatStream<float> kernel;
                kernel.Init(input0, input1, input2, output0, output1, &plan);
                kernel.Process();
            }
        } else if constexpr (schMode == CMG_STREAM_HALF_ROWS) {
            const cmg::PackedRowPlan plan{
                tilingData.rows, tilingData.cols, tilingData.workers, tilingData.tileElements, tilingData.rowsPerTile};
            cmg::ContigFmaHalfStream kernel;
            kernel.Init(input0, input1, input2, output0, output1, &plan);
            kernel.Process();
        } else if constexpr (schMode == CMG_HALF_LOCAL || schMode == CMG_HALF_MERGE) {
            if constexpr (merge) {
                if (tilingData.bypassInputCache != 0U) {
                    const uint32_t count = tilingData.rows * tilingData.cols;
                    input0 = cmg::StreamingAddress<half>(input0, count);
                    input1 = cmg::StreamingAddress<half>(input1, count);
                    input2 = cmg::StreamingAddress<half>(input2, count);
                }
            }
            cmg::Kernel<half, merge> kernel(input0, input1, input2, output0, output1, workspace, tilingData);
            kernel.Run();
        } else {
            if constexpr (merge) {
                if (tilingData.bypassInputCache != 0U) {
                    const uint32_t count = tilingData.rows * tilingData.cols;
                    input0 = cmg::StreamingAddress<float>(input0, count);
                    input1 = cmg::StreamingAddress<float>(input1, count);
                    input2 = cmg::StreamingAddress<float>(input2, count);
                }
            }
            cmg::Kernel<float, merge> kernel(input0, input1, input2, output0, output1, workspace, tilingData);
            kernel.Run();
        }
    }
}
