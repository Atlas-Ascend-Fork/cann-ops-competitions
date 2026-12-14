/*!
 * \file quant_batch_mat_mul_v3.cpp
 * \brief QuantBatchMatMulV3 算子 kernel 入口
 */

#include "quant_batch_mat_mul_v3.h"
#include "quant_batch_mat_mul_v3_residue.h"
#include "quant_batch_mat_mul_v3_raw_planes.h"
#include "quant_batch_mat_mul_v3_small_m_stream.h"
#include "quant_batch_mat_mul_v3_resident_gemv_transposed.h"
#include "quant_batch_mat_mul_v3_head_tail_pack.h"

enum class QuantBatchMatMulV3TilingKey : uint32_t
{
    TILING_KEY_QUANTBATCHMATMULV3_MODE_0 = 0,
    TILING_KEY_QUANTBATCHMATMULV3_MODE_5 = 5,
    TILING_KEY_QUANTBATCHMATMULV3_MODE_8 = 8,
    TILING_KEY_QUANTBATCHMATMULV3_MODE_13 = 13,
};

template<bool MANUAL>
struct QbmPipeStorage {
    AscendC::TPipe pipe;
    __aicore__ inline AscendC::TPipe* Get() { return &pipe; }
    __aicore__ inline void Destroy() { pipe.Destroy(); }
};
template<>
struct QbmPipeStorage<true> {
    __aicore__ inline AscendC::TPipe* Get() { return nullptr; }
    __aicore__ inline void Destroy() {}
};

__aicore__ inline QbmFastHeader QbmLoadFastHeader(GM_ADDR tiling)
{
    const __gm__ uint64_t* src = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = src[0];
    const uint64_t w1 = src[1];
    const uint64_t w2 = src[2];
    const uint64_t w3 = src[3];
    const uint64_t w4 = src[4];
    const uint64_t w5 = src[5];
    const uint64_t w6 = src[6];
    QbmFastHeader h;
    h.m = static_cast<uint32_t>(w0);
    h.n = static_cast<uint32_t>(w0 >> 32);
    h.k = static_cast<uint32_t>(w1);
    h.scaleLen = static_cast<uint32_t>(w1 >> 32);
    h.usedCoreNum = static_cast<uint32_t>(w2);
    h.singleCoreM = static_cast<uint32_t>(w2 >> 32);
    h.singleCoreN = static_cast<uint32_t>(w3);
    h.singleCoreK = static_cast<uint32_t>(w3 >> 32);
    h.rawSplitKBase = static_cast<uint32_t>(w4);
    h.rawSplitKExtra = static_cast<uint32_t>(w4 >> 32);
    h.rawSplitKFullWorkers = static_cast<uint32_t>(w5);
    h.rawSplitKGrain = static_cast<uint32_t>(w5 >> 32);
    h.fastFlags = static_cast<uint32_t>(w6);
    h.fastAux = static_cast<uint32_t>(w6 >> 32);
    return h;
}

template <uint32_t schMode>
__global__ __aicore__ void quant_batch_mat_mul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_1, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_2, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_3, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_6, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_7, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_8, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_9, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_11, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_12, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_13, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_14, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_22, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_26, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_29, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_30, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_31, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_32, KERNEL_TYPE_MIX_AIC_1_1);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);

    if constexpr (schMode == 4U || schMode == 10U || schMode == 15U || schMode == 16U ||
        schMode == 17U || schMode == 18U || schMode == 19U || schMode == 20U ||
        schMode == 21U || schMode == 23U || schMode == 24U || schMode == 25U ||
        schMode == 27U || schMode == 28U || schMode == 33U || schMode == 34U) {
        return;
    }
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(QuantBatchMatMulV3TilingData);
    constexpr bool isFastCustomMode =
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_1) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_2) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_3) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_6) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_7) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_9) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_11) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_12) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_14) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_22) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_26) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_29) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_30) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_31) ||
        (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_32);
    if constexpr (isFastCustomMode) {
        AscendC::SetAtomicNone();
        if ASCEND_IS_AIC {
            AscendC::SetMaskNorm();
            AscendC::SetLoadDataBoundary(static_cast<uint64_t>(0));
            AscendC::SetLoadDataPaddingValue(static_cast<uint64_t>(0));
        } else {
            AscendC::SetVectorMask<uint64_t, AscendC::MaskMode::NORMAL>(
                static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            AscendC::SetMaskNorm();
        }
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_22) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmStreamRawSplitK op;
        op.RunResA<false>(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_11) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmStreamRawSplitK op;
        op.RunResA<true>(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_1) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmStreamRawSplitK op;
        op.RunMStrip<1U>(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_12) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmStreamRawSplitK op;
        op.RunMStrip<2U>(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_2) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmStreamRawSplitK op;
        op.RunFallback(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_31) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmSmallMStream op;
        op.RunGemv1(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_3) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmSmallMStream op;
        op.RunSmallM(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_32) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmResidentGemvTransposed op;
        op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_6) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmTransposedNarrow8 op;
        op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_29) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmStagedWideB op;
        op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_7) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmPackBResidentMStrip op;
        op.RunMode<false>(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_14) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmPackBResidentMStrip op;
        op.RunMode<true>(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_26) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmResidueGroupedGemm<4096U> op;
        op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_9) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        NsQuantBatchMatMulV3::QbmResidueGroupedGemm<2048U> op;
        op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        return;
    }
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_30) {
        const QbmFastHeader fh = QbmLoadFastHeader(tiling);
        if (fh.singleCoreM > 128U) {
            NsQuantBatchMatMulV3::QbmBResidentTwoPass op;
            op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        } else {
            NsQuantBatchMatMulV3::QbmSpatialSplitK op;
            op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, fh);
        }
        return;
    }

    QbmPipeStorage<false> tPipe;
    GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_0)) {
        NsQuantBatchMatMulV3::QuantBatchMatMulV3Matmul<false, false> op;
        REGIST_MATMUL_OBJ(tPipe.Get(), GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, tPipe.Get(), &tilingData);
        op.Process();
        tPipe.Destroy();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_5)) {
        NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, false, false, true, true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, tPipe.Get(), &tilingData);
        op.Process();
        tPipe.Destroy();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_8)) {
        if (tilingData.n % 32 == 0) {
            NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
                false, false, false, false, false, false,
                NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false> op;
            op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, tPipe.Get(), &tilingData);
            op.Process();
        } else {
            NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true> op;
            op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, tPipe.Get(), &tilingData);
            op.Process();
        }
        tPipe.Destroy();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_13)) {
        NsQuantBatchMatMulV3::QuantBatchMatMulV3Matmul<false, false, false, true> op;
        op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, tPipe.Get(), &tilingData);
        op.Process();
        tPipe.Destroy();
        return;
    }
}

// Skip KFC matmul::clearWorkspace on pure custom MMAD keys and unused stubs.
#if defined(TILING_KEY_VAR) && ( \
    (TILING_KEY_VAR == 1UL) || (TILING_KEY_VAR == 2UL) || (TILING_KEY_VAR == 3UL) || \
    (TILING_KEY_VAR == 4UL) || (TILING_KEY_VAR == 6UL) || (TILING_KEY_VAR == 7UL) || \
    (TILING_KEY_VAR == 9UL) || (TILING_KEY_VAR == 10UL) || (TILING_KEY_VAR == 11UL) || \
    (TILING_KEY_VAR == 12UL) || (TILING_KEY_VAR == 14UL) || (TILING_KEY_VAR == 15UL) || \
    (TILING_KEY_VAR == 16UL) || (TILING_KEY_VAR == 17UL) || (TILING_KEY_VAR == 18UL) || \
    (TILING_KEY_VAR == 19UL) || (TILING_KEY_VAR == 20UL) || (TILING_KEY_VAR == 21UL) || \
    (TILING_KEY_VAR == 22UL) || (TILING_KEY_VAR == 23UL) || (TILING_KEY_VAR == 24UL) || \
    (TILING_KEY_VAR == 25UL) || (TILING_KEY_VAR == 26UL) || (TILING_KEY_VAR == 27UL) || \
    (TILING_KEY_VAR == 28UL) || (TILING_KEY_VAR == 29UL) || (TILING_KEY_VAR == 30UL) || \
    (TILING_KEY_VAR == 31UL) || (TILING_KEY_VAR == 32UL) || (TILING_KEY_VAR == 33UL) || \
    (TILING_KEY_VAR == 34UL))
#ifdef __MIX_CORE_MACRO__
#undef __MIX_CORE_MACRO__
#endif
#ifdef REGIST_MATMUL_OBJ
#undef REGIST_MATMUL_OBJ
#endif
#endif
