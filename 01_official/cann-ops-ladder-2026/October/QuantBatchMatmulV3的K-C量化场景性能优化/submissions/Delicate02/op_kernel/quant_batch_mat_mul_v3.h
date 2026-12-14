/*!
 * \file quant_batch_mat_mul_v3.h
 * \brief QuantBatchMatMulV3 kernel implementation.
 */

#ifndef QUANTBATCHMATMULV3_H
#define QUANTBATCHMATMULV3_H

#include "quant_batch_mat_mul_v3_tiling_data.h"
#include "quant_batch_mat_mul_v3_tiling_key.h"
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_mmad.h"
#include "quant_batch_mat_mul_v3_split_k_mmad.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/quantization/ascend_dequant.h"

namespace NsQuantBatchMatMulV3 {

using namespace AscendC;

constexpr auto QBM_CFG_MDL_INTRINSICS = GetMDLConfig(true);
constexpr auto QBM_CFG_MDL_DIRECT_SPLIT = GetMDLConfig(false);
constexpr auto QBM_CFG_DEQUANT_MDL =
    GetMDLConfig(false, false, 0, false, false, false, true, true, true, false, false, true);

// One-pass packed-A streaming heuristic, not the physical L2 capacity.
constexpr uint64_t QBM_PACKED_A_L2_BYPASS_MIN_BYTES = 32ULL * 1024ULL * 1024ULL;

using QbmCompactFtAMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
using QbmCompactFtBMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
using QbmCompactFtCMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
using QbmCompactFtBiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

__aicore__ constexpr MatmulConfig GetQbmCompactFtStaticBaseConfig()
{
    MatmulConfig cfg = GetMDLConfig(true);
    cfg.basicM = 64;
    cfg.basicN = 256;
    cfg.basicK = 128;
    return cfg;
}

constexpr auto QBM_CFG_COMPACT_FT_STATIC_BASE = GetQbmCompactFtStaticBaseConfig();
constexpr auto QBM_TILING_COMPACT_FT_STATIC_BASE = GetMatmulApiTiling<
    QbmCompactFtAMatmulType, QbmCompactFtBMatmulType, QbmCompactFtCMatmulType,
    QbmCompactFtBiasMatmulType>(QBM_CFG_COMPACT_FT_STATIC_BASE);

template <bool TRANS_X1, bool TRANS_X2, bool VECTOR_LARGE_M = false, bool AIV_ONLY_SINGLE_COLUMN = false>
class QuantBatchMatMulV3Matmul {
public:
    using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X1>;
    using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X2>;
    using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
    using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

    matmul::Matmul<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, QBM_CFG_MDL_INTRINSICS> mm;

    __aicore__ inline QuantBatchMatMulV3Matmul() {}

    __aicore__ inline void Init(
        GM_ADDR x1,
        GM_ADDR x2,
        GM_ADDR scale,
        GM_ADDR pertokenScale,
        GM_ADDR out,
        GM_ADDR userWorkspace,
        TPipe* pipe,
        const QuantBatchMatMulV3TilingData* tilingData)
    {
        const uint32_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
        blockIdx_ = rawBlockIdx;
        pipe_ = pipe;
        tilingData_ = tilingData;
        if (!AIV_ONLY_SINGLE_COLUMN && GetSubBlockIdx() > 0) {
            return;
        }
        m_ = static_cast<uint32_t>(tilingData->m);
        n_ = static_cast<uint32_t>(tilingData->n);
        k_ = static_cast<uint32_t>(tilingData->k);
        scaleLen_ = static_cast<uint32_t>(tilingData->scaleLen);
        vectorLargeM_ = VECTOR_LARGE_M && TRANS_X1 && !TRANS_X2 && m_ > MATMUL_M_LIMIT &&
            k_ <= LARGE_M_VECTOR_K_LIMIT && n_ <= LARGE_M_VECTOR_N_LIMIT;
        singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
        singleCoreN_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreN);
        singleCoreK_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreK);
        baseM_ = static_cast<uint32_t>(tilingData->matmulTiling.baseM);
        baseN_ = static_cast<uint32_t>(tilingData->matmulTiling.baseN);
        usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
        isMOuter_ = tilingData->matmulTiling.iterateOrder == 0;
        workspacePerCore_ = tilingData->workspacePerCore;

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1),
            static_cast<uint64_t>(tilingData->x1Dim0) * static_cast<uint64_t>(tilingData->x1Dim1));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
            static_cast<uint64_t>(tilingData->x2Dim0) * static_cast<uint64_t>(tilingData->x2Dim1));
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen_);
        pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), static_cast<uint64_t>(m_) * n_);

        if (singleCoreK_ == 0) {
            singleCoreK_ = k_;
        }
        if (blockIdx_ < usedCoreNum_) {
            GM_ADDR coreWorkspace = userWorkspace + static_cast<uint64_t>(blockIdx_) * workspacePerCore_;
            const uint64_t normalWorkspace =
                AlignUp64(static_cast<uint64_t>(baseM_) * baseN_ * sizeof(int32_t), WORKSPACE_ALIGN);
            matmulWorkspacePerCore_ = normalWorkspace;
            cWorkspacePerCore_ = matmulWorkspacePerCore_;
            aCompactStride_ = AlignUp(baseM_, GM_BLOCK_BYTES);
            if constexpr (!VECTOR_LARGE_M) {
                mm.SetWorkspace(coreWorkspace, matmulWorkspacePerCore_);
            }
            mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(coreWorkspace + matmulWorkspacePerCore_),
                cWorkspacePerCore_ / sizeof(int32_t));
            aCompactGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(coreWorkspace + matmulWorkspacePerCore_ + cWorkspacePerCore_),
                static_cast<uint64_t>(A_COMPACT_K_STEP) * aCompactStride_);
        }

        ubNAligned_ = AlignUp(baseN_, BF16_BLOCK_ELEMS);
        if (pipe_ != nullptr && blockIdx_ < usedCoreNum_ && ubNAligned_ > 0) {
            const bool singleColumnVector = !TRANS_X1 && !TRANS_X2 && n_ == 1U && k_ > MATMUL_K_LIMIT;
            const bool largeKTransBVector = NeedLargeKTransBVector();
            const bool largeMVector = TRANS_X1 && m_ > MATMUL_M_LIMIT && k_ <= LARGE_M_VECTOR_K_LIMIT &&
                n_ <= LARGE_M_VECTOR_N_LIMIT;
            const bool directOriginalStride = NeedDirectOriginalStrideAic();
            const uint32_t vectorKTile = singleColumnVector ? SINGLE_COLUMN_VECTOR_K_TILE :
                (largeKTransBVector ? LARGE_K_TRANS_B_VECTOR_K_TILE : 0U);
            const uint32_t compactCopyRows = VECTOR_LARGE_M ? 1U : A_COMPACT_COPY_ROWS;
            const uint32_t directElems = directOriginalStride ? DIRECT_AIC_ROW_STEP * ubNAligned_ : 0U;
            const uint32_t srcElems = Max(Max(Max(ubNAligned_, AlignUp(baseM_, FP32_BLOCK_ELEMS)), vectorKTile),
                directElems);
            const uint32_t int8Elems = Max(Max(compactCopyRows * AlignUp(baseM_, GM_BLOCK_BYTES),
                AlignUp(baseN_, GM_BLOCK_BYTES)), AlignUp(vectorKTile, GM_BLOCK_BYTES));
            pipe_->InitBuffer(vecQueA_, BUFFER_NUM,
                int8Elems * sizeof(int8_t));
            const bool largeMTransBCache = TRANS_X2 && largeMVector &&
                n_ * k_ <= LARGE_M_TRANS_B_CACHE_ELEMS;
            const uint32_t srcBytes = Max(srcElems * static_cast<uint32_t>(sizeof(int32_t)),
                largeMTransBCache ? LARGE_M_TRANS_B_CACHE_ELEMS * static_cast<uint32_t>(sizeof(int8_t)) : 0U);
            if constexpr (AIV_ONLY_SINGLE_COLUMN) {
                pipe_->InitBuffer(vecQueSingleColumnA_, 2,
                    AlignUp(vectorKTile, GM_BLOCK_BYTES) * static_cast<uint32_t>(sizeof(int8_t)));
            } else {
                pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, srcBytes);
            }
            uint32_t scaleElems = ubNAligned_;
            if constexpr (AIV_ONLY_SINGLE_COLUMN) {
                scaleElems = Max(scaleElems, AlignUp(singleCoreM_, FP32_BLOCK_ELEMS));
            }
            pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, scaleElems * sizeof(float));
            uint32_t outElems = (VECTOR_LARGE_M || largeMVector) ?
                Max(ubNAligned_, AlignUp(baseM_, BF16_BLOCK_ELEMS)) : ubNAligned_;
            if (largeMVector && n_ >= 64U) {
                outElems = Max(outElems, LARGE_M_BLOCK16_OUT_ELEMS);
            }
            if (directOriginalStride) {
                outElems = Max(outElems, directElems);
            }
            if constexpr (AIV_ONLY_SINGLE_COLUMN) {
                outElems = Max(outElems, AlignUp(singleCoreM_, BF16_BLOCK_ELEMS));
            }
            pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, outElems * sizeof(bfloat16_t));
            pipe_->InitBuffer(vecFp32Tmp_, srcElems * sizeof(float));
            pipe_->InitBuffer(vecHalfTmp_, Max(Max(AlignUp(baseM_, BF16_BLOCK_ELEMS), ubNAligned_), vectorKTile) *
                sizeof(half));
            if (!TRANS_X2 && n_ > MATMUL_N_LIMIT && k_ <= LARGE_N_VECTOR_K_LIMIT) {
                pipe_->InitBuffer(vecLargeNB_, ubNAligned_ * sizeof(float));
            }
            if constexpr (TRANS_X1) {
                pipe_->InitBuffer(vecTokenScale_, AlignUp(baseM_, FP32_BLOCK_ELEMS) * sizeof(float));
            } else {
                if (directOriginalStride) {
                    pipe_->InitBuffer(vecTokenScale_, AlignUp(baseM_, FP32_BLOCK_ELEMS) * sizeof(float));
                }
            }
            const uint32_t accumRows = AIV_ONLY_SINGLE_COLUMN ?
                AlignUp(singleCoreM_, FP32_BLOCK_ELEMS) :
                AlignUp(baseM_, FP32_BLOCK_ELEMS);
            uint64_t accumElems = directOriginalStride ? FP32_BLOCK_ELEMS :
                static_cast<uint64_t>(accumRows) * ubNAligned_;
            if (vectorKTile > 0U) {
                const uint32_t vectorScratchTiles =
                    singleColumnVector && AIV_ONLY_SINGLE_COLUMN ? 2U : 3U;
                accumElems += static_cast<uint64_t>(vectorKTile) * vectorScratchTiles + FP32_BLOCK_ELEMS;
            }
            if (largeMVector) {
                const uint32_t largeMExtraVecs = n_ >= 64U ? 3U : 1U;
                accumElems += static_cast<uint64_t>(AlignUp(baseM_, FP32_BLOCK_ELEMS)) * largeMExtraVecs;
            }
            pipe_->InitBuffer(vecAccum_, accumElems * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= usedCoreNum_ || (!AIV_ONLY_SINGLE_COLUMN && GetSubBlockIdx() > 0) ||
            m_ == 0 || n_ == 0 || k_ == 0 ||
            singleCoreM_ == 0 || singleCoreN_ == 0 || baseM_ == 0 || baseN_ == 0 || scaleLen_ == 0) {
            return;
        }
        if constexpr (VECTOR_LARGE_M) {
            if (!vectorLargeM_) {
                return;
            }
        }

        const uint32_t mBlocks = CeilDiv(m_, singleCoreM_);
        const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
        const uint64_t totalBlocks = static_cast<uint64_t>(mBlocks) * nBlocks;
        if (mBlocks == 0 || nBlocks == 0 || static_cast<uint64_t>(blockIdx_) >= totalBlocks) {
            return;
        }

        for (uint64_t taskIdx = blockIdx_; taskIdx < totalBlocks; taskIdx += usedCoreNum_) {
            ProcessBlock(taskIdx, mBlocks);
        }
    }

private:
    __aicore__ inline void ProcessBlock(uint64_t taskIdx, uint32_t mBlocks)
    {
        const uint32_t mBlockIdx = static_cast<uint32_t>(taskIdx % mBlocks);
        const uint32_t nBlockIdx = static_cast<uint32_t>(taskIdx / mBlocks);
        const uint32_t mOffset = mBlockIdx * singleCoreM_;
        const uint32_t nOffset = nBlockIdx * singleCoreN_;
        const uint32_t singleM = Min(singleCoreM_, m_ - mOffset);
        const uint32_t singleN = Min(singleCoreN_, n_ - nOffset);

        const bool compactK = NeedCompactK();
        const uint32_t tileM = NeedSplitKOriginalAStride() ? singleCoreM_ :
            (compactK && !TRANS_X1 ? 1U : baseM_);
        const uint32_t tileN = NeedSplitKOriginalBStride() ? singleCoreN_ :
            (compactK && TRANS_X2 ? 1U : baseN_);
        const uint32_t mTileNum = CeilDiv(singleM, tileM);
        const uint32_t nTileNum = CeilDiv(singleN, tileN);
        if (isMOuter_) {
            for (uint32_t mTile = 0; mTile < mTileNum; ++mTile) {
                const uint32_t curM = Min(tileM, singleM - mTile * tileM);
                for (uint32_t nTile = 0; nTile < nTileNum; ++nTile) {
                    const uint32_t curN = Min(tileN, singleN - nTile * tileN);
                    ProcessBaseTile(mOffset + mTile * tileM, nOffset + nTile * tileN, curM, curN);
                }
            }
        } else {
            for (uint32_t nTile = 0; nTile < nTileNum; ++nTile) {
                const uint32_t curN = Min(tileN, singleN - nTile * tileN);
                for (uint32_t mTile = 0; mTile < mTileNum; ++mTile) {
                    const uint32_t curM = Min(tileM, singleM - mTile * tileM);
                    ProcessBaseTile(mOffset + mTile * tileM, nOffset + nTile * tileN, curM, curN);
                }
            }
        }
    }

    __aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
    {
        return (value + factor - 1U) / factor;
    }

    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t Max(uint32_t lhs, uint32_t rhs) const
    {
        return lhs > rhs ? lhs : rhs;
    }

    __aicore__ inline uint64_t Max64(uint64_t lhs, uint64_t rhs) const
    {
        return lhs > rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) const
    {
        return (value + align - 1U) / align * align;
    }

    __aicore__ inline uint64_t AlignUp64(uint64_t value, uint64_t align) const
    {
        return (value + align - 1U) / align * align;
    }

    __aicore__ inline bool NeedCompactK() const
    {
        return k_ > MATMUL_K_LIMIT;
    }

    __aicore__ inline bool NeedCompactN() const
    {
        return n_ > MATMUL_N_LIMIT;
    }

    __aicore__ inline bool NeedCompactNUnitK() const
    {
        return !TRANS_X2 && n_ > MATMUL_N_LIMIT;
    }

    __aicore__ inline bool NeedCompactM() const
    {
        return TRANS_X1 && m_ > MATMUL_M_LIMIT;
    }

    __aicore__ inline bool NeedSplitKOriginalAStride() const
    {
        return !TRANS_X1 && NeedCompactK() && singleCoreM_ > 1U;
    }

    __aicore__ inline bool NeedSplitKOriginalBStride() const
    {
        return TRANS_X2 && NeedCompactK() && singleCoreN_ > 1U;
    }

    __aicore__ inline bool NeedDirectOriginalStrideAic() const
    {
        const bool storageStrideExceedsApiLimit = NeedCompactM() || NeedCompactN();
        return storageStrideExceedsApiLimit && !NeedCompactK() && k_ <= DIRECT_AIC_K_LIMIT;
    }

    __aicore__ inline uint32_t SelectKStep(bool compactNUnitK, bool compactA, bool compactK) const
    {
        if (compactNUnitK) {
            return 1U;
        }
        if (compactA) {
            return A_COMPACT_K_STEP;
        }
        if (compactK) {
            return K_CHUNK_LIMIT;
        }
        return k_;
    }

    __aicore__ inline uint64_t GetAOffset(uint32_t mOffset, uint32_t kOffset) const
    {
        return TRANS_X1 ? static_cast<uint64_t>(kOffset) * m_ + mOffset : static_cast<uint64_t>(mOffset) * k_ + kOffset;
    }

    __aicore__ inline uint64_t GetBOffset(uint32_t nOffset, uint32_t kOffset) const
    {
        return TRANS_X2 ? static_cast<uint64_t>(nOffset) * k_ + kOffset : static_cast<uint64_t>(kOffset) * n_ + nOffset;
    }

    __aicore__ inline void ProcessBaseTile(
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        if constexpr (AIV_ONLY_SINGLE_COLUMN) {
            if (!NeedSingleColumnVector()) {
                return;
            }
        }
        const bool compactK = NeedCompactK();
        const bool compactN = NeedCompactN();
        if (NeedDirectOriginalStrideAic()) {
            ProcessDirectOriginalStrideAicTile(globalMOffset, globalNOffset, curM, curN);
            return;
        }
        LocalTensor<float> accumLocal = vecAccum_.Get<float>();
        Duplicate(accumLocal, 0.0f, curM * ubNAligned_);
        PipeBarrier<PIPE_V>();

        const bool compactNUnitK = NeedCompactNUnitK();
        const bool compactM = NeedCompactM();
        const bool compactA = compactM && !compactNUnitK;
        if (NeedLargeMIntVector()) {
            ProcessLargeMIntVectorTile(globalMOffset, globalNOffset, curM, curN);
            return;
        }
        if (NeedLargeMVector()) {
            ProcessLargeMVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
            return;
        }
        if (NeedLargeNVector()) {
            ProcessLargeNVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
            return;
        }
        if (NeedSingleColumnVector()) {
            ProcessSingleColumnVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
            return;
        }
        if (NeedLargeKTransBVector()) {
            ProcessLargeKTransBVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
            return;
        }
        const uint32_t kStep = SelectKStep(compactNUnitK, compactA, compactK);
        for (uint32_t kOffset = 0; kOffset < k_; kOffset += kStep) {
            const uint32_t curK = Min(kStep, k_ - kOffset);
            if (compactA) {
                CopyCompactA(globalMOffset, kOffset, curM, curK);
            }
            const uint32_t orgM = (compactA || compactM) ? (compactA ? aCompactStride_ : curM) : m_;
            const uint32_t orgN = compactN ? curN : n_;
            const uint32_t orgKa = NeedSplitKOriginalAStride() ? k_ : (compactK || compactM ? curK : k_);
            const uint32_t orgKb = NeedSplitKOriginalBStride() ? k_ :
                (compactK || compactNUnitK || (compactM && !TRANS_X2) ? curK : k_);
            const uint32_t orgKc = compactN ? curN : n_;
            mm.SetOrgShape(orgM, orgN, orgKa, orgKb, orgKc);
            mm.SetTail(curM, curN, curK);
            if (compactA) {
                mm.SetTensorA(aCompactGm_, TRANS_X1);
            } else {
                mm.SetTensorA(x1Gm_[GetAOffset(globalMOffset, kOffset)], TRANS_X1);
            }
            mm.SetTensorB(x2Gm_[GetBOffset(globalNOffset, kOffset)], TRANS_X2);
            if (compactA) {
                mm.SetSingleShape(curM, curN, curK);
                mm.Iterate();
                mm.GetTensorC(mmOutGm_[0], 0, true);
                mm.End();
                AccumulatePartial(mmOutGm_, accumLocal, curM, curN);
            } else {
                mm.template Iterate<false>();
                auto mmOutGm = mm.GetTensorC();
                AccumulatePartial(mmOutGm, accumLocal, curM, curN);
                mm.End();
            }
        }

        ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
    }

    __aicore__ inline void ProcessDirectOriginalStrideAicTile(
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        mm.SetOrgShape(m_, n_, k_, k_, n_);
        mm.SetTail(curM, curN, k_);
        mm.SetTensorA(x1Gm_[GetAOffset(globalMOffset, 0U)], TRANS_X1);
        mm.SetTensorB(x2Gm_[GetBOffset(globalNOffset, 0U)], TRANS_X2);
        mm.template Iterate<false>();
        auto mmOutGm = mm.GetTensorC();
        ScaleMatmulOutAndStore(mmOutGm, globalMOffset, globalNOffset, curM, curN);
        mm.End();
    }

    __aicore__ inline void CopyCompactA(uint32_t globalMOffset, uint32_t kOffset, uint32_t curM, uint32_t curK)
    {
        for (uint32_t row = 0; row < curK; row += A_COMPACT_COPY_ROWS) {
            const uint32_t copyRows = Min(A_COMPACT_COPY_ROWS, curK - row);
            LocalTensor<int8_t> aLocal = vecQueA_.AllocTensor<int8_t>();
            DataCopyExtParams copyInParams{
                static_cast<uint16_t>(copyRows),
                static_cast<uint32_t>(curM * sizeof(int8_t)),
                static_cast<uint32_t>((m_ - curM) * sizeof(int8_t)),
                static_cast<uint32_t>((aCompactStride_ - curM) * sizeof(int8_t)),
                0};
            DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
            DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(kOffset + row) * m_ + globalMOffset], copyInParams,
                padParams);
            vecQueA_.EnQue<int8_t>(aLocal);

            aLocal = vecQueA_.DeQue<int8_t>();
            DataCopyExtParams copyOutParams{
                static_cast<uint16_t>(copyRows),
                static_cast<uint32_t>(curM * sizeof(int8_t)),
                static_cast<uint32_t>((aCompactStride_ - curM) * sizeof(int8_t)),
                static_cast<uint32_t>((aCompactStride_ - curM) * sizeof(int8_t)),
                0};
            DataCopyPad(aCompactGm_[static_cast<uint64_t>(row) * aCompactStride_], aLocal, copyOutParams);
            SetFlag<HardEvent::MTE3_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE3_MTE1>(static_cast<event_t>(0));
            vecQueA_.FreeTensor<int8_t>(aLocal);
        }
    }

    __aicore__ inline void AccumulatePartial(
        GlobalTensor<int32_t>& mmOutGm,
        LocalTensor<float>& accumLocal,
        uint32_t curM,
        uint32_t curN)
    {
        for (uint32_t row = 0; row < curM; ++row) {
            LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
            DataCopyExtParams copyInParams{1, static_cast<uint32_t>(curN * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
            DataCopyPad(srcLocal, mmOutGm[static_cast<uint64_t>(row) * curN], copyInParams, padParams);
            vecQueSrc_.EnQue<int32_t>(srcLocal);

            srcLocal = vecQueSrc_.DeQue<int32_t>();
            LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
            Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, curN);
            PipeBarrier<PIPE_V>();
            Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], fp32Local, curN);
            PipeBarrier<PIPE_V>();
            vecQueSrc_.FreeTensor<int32_t>(srcLocal);
        }
    }

    __aicore__ inline void ScaleMatmulOutAndStore(
        GlobalTensor<int32_t>& mmOutGm,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        LocalTensor<float> tokenScaleLocal = vecTokenScale_.Get<float>();
        DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
        DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);
        SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));

        LocalTensor<float> scaleLocal;
        if (scaleLen_ != 1U) {
            scaleLocal = vecQueScale_.AllocTensor<float>();
            DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
            DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
            vecQueScale_.EnQue<float>(scaleLocal);
            scaleLocal = vecQueScale_.DeQue<float>();
        }

        const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
        LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
        const uint32_t inputRowStride = AlignUp(curN, FP32_BLOCK_ELEMS);
        const uint32_t outputRowStride = AlignUp(curN, BF16_BLOCK_ELEMS);
        for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += DIRECT_AIC_ROW_STEP) {
            const uint32_t rowsThis = Min(DIRECT_AIC_ROW_STEP, curM - rowBlock);
            LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
            DataCopyExtParams copyInParams{
                static_cast<uint16_t>(rowsThis),
                static_cast<uint32_t>(curN * sizeof(int32_t)),
                0,
                0,
                0};
            DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
            DataCopyPad(srcLocal, mmOutGm[static_cast<uint64_t>(rowBlock) * curN], copyInParams, padParams);
            vecQueSrc_.EnQue<int32_t>(srcLocal);

            srcLocal = vecQueSrc_.DeQue<int32_t>();
            Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, rowsThis * inputRowStride);
            PipeBarrier<PIPE_V>();

            for (uint32_t rowInner = 0; rowInner < rowsThis; ++rowInner) {
                float tokenScale = 1.0f;
                const uint32_t row = rowBlock + rowInner;
                tokenScale = tokenScaleLocal.GetValue(row);
                if (scaleLen_ == 1U) {
                    Muls(fp32Local[rowInner * inputRowStride], fp32Local[rowInner * inputRowStride],
                        scaleScalar, curN);
                    PipeBarrier<PIPE_V>();
                    Muls(fp32Local[rowInner * inputRowStride], fp32Local[rowInner * inputRowStride],
                        tokenScale, curN);
                } else {
                    Mul(fp32Local[rowInner * inputRowStride], fp32Local[rowInner * inputRowStride], scaleLocal, curN);
                    PipeBarrier<PIPE_V>();
                    Muls(fp32Local[rowInner * inputRowStride], fp32Local[rowInner * inputRowStride], tokenScale, curN);
                }
                PipeBarrier<PIPE_V>();
            }

            LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
            if (curN == outputRowStride) {
                Cast(outLocal, fp32Local, RoundMode::CAST_RINT, rowsThis * curN);
            } else {
                // Multi-row DMA advances through 32-byte-aligned UB rows.
                for (uint32_t rowInner = 0U; rowInner < rowsThis; ++rowInner) {
                    Cast(outLocal[rowInner * outputRowStride], fp32Local[rowInner * inputRowStride],
                        RoundMode::CAST_RINT, curN);
                }
            }
            PipeBarrier<PIPE_V>();
            vecQueOut_.EnQue<bfloat16_t>(outLocal);

            outLocal = vecQueOut_.DeQue<bfloat16_t>();
            DataCopyExtParams copyOutParams{
                static_cast<uint16_t>(rowsThis),
                static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
                0,
                static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
                0};
            DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset],
                outLocal, copyOutParams);
            vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            vecQueSrc_.FreeTensor<int32_t>(srcLocal);
        }

        if (scaleLen_ != 1U) {
            vecQueScale_.FreeTensor<float>(scaleLocal);
        }
    }

    __aicore__ inline void ProcessLargeMIntVectorTile(
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        LocalTensor<int32_t> accumLocal = vecAccum_.Get<int32_t>();
        LocalTensor<float> tokenScaleLocal = vecTokenScale_.Get<float>();
        DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
        DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);

        const uint32_t colStride = curM;
        for (uint32_t col = 0; col < curN; ++col) {
            Duplicate(accumLocal[col * colStride], static_cast<int32_t>(0), curM);
        }
        PipeBarrier<PIPE_V>();

        LocalTensor<int32_t> aInt32Local = vecFp32Tmp_.Get<int32_t>();
        LocalTensor<half> aHalfLocal = vecHalfTmp_.Get<half>();
        const uint32_t tmpStride = AlignUp(baseM_, FP32_BLOCK_ELEMS);
        LocalTensor<int32_t> tmpLocal = accumLocal[curN * colStride];
        LocalTensor<int32_t> tmp2Local = tmpLocal;
        LocalTensor<int32_t> tmp3Local = tmpLocal[tmpStride];
        LocalTensor<int32_t> genericTmpLocal = tmpLocal[2U * tmpStride];

        for (uint32_t kk = 0; kk < k_; ++kk) {
            LocalTensor<int8_t> aLocal = vecQueA_.AllocTensor<int8_t>();
            DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curM * sizeof(int8_t)), 0, 0, 0};
            DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
            DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(kk) * m_ + globalMOffset], aCopyParams, aPadParams);
            vecQueA_.EnQue<int8_t>(aLocal);

            aLocal = vecQueA_.DeQue<int8_t>();
            Cast(aHalfLocal, aLocal, RoundMode::CAST_NONE, curM);
            PipeBarrier<PIPE_V>();
            Cast(aInt32Local, aHalfLocal, RoundMode::CAST_RINT, curM);
            PipeBarrier<PIPE_V>();
            Add(tmp2Local, aInt32Local, aInt32Local, curM);
            PipeBarrier<PIPE_V>();
            Add(tmp3Local, tmp2Local, aInt32Local, curM);
            PipeBarrier<PIPE_V>();

            LocalTensor<int8_t> bLocal = vecQueSrc_.AllocTensor<int8_t>();
            DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * sizeof(int8_t)), 0, 0, 0};
            DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
            DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(kk) * n_ + globalNOffset], bCopyParams, bPadParams);
            vecQueSrc_.EnQue<int8_t>(bLocal);
            bLocal = vecQueSrc_.DeQue<int8_t>();

            for (uint32_t col = 0; col < curN; ++col) {
                const int8_t bValue = bLocal.GetValue(col);
                if (bValue == 0) {
                    continue;
                }
                if (bValue == 1) {
                    Add(accumLocal[col * colStride], accumLocal[col * colStride], aInt32Local, curM);
                    continue;
                }
                if (bValue == -1) {
                    Sub(accumLocal[col * colStride], accumLocal[col * colStride], aInt32Local, curM);
                    continue;
                }
                if (bValue == 2) {
                    Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
                    continue;
                }
                if (bValue == -2) {
                    Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
                    continue;
                }
                if (bValue == 3) {
                    Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
                    continue;
                }
                if (bValue == -3) {
                    Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
                    continue;
                }
                Muls(genericTmpLocal, aInt32Local, static_cast<int32_t>(bValue), curM);
                PipeBarrier<PIPE_V>();
                Add(accumLocal[col * colStride], accumLocal[col * colStride], genericTmpLocal, curM);
            }
            PipeBarrier<PIPE_V>();
            vecQueSrc_.FreeTensor<int8_t>(bLocal);
            vecQueA_.FreeTensor<int8_t>(aLocal);
        }

        StoreLargeMIntAccumBlock16(tokenScaleLocal, accumLocal, globalMOffset, globalNOffset, curM, curN, colStride);
    }

    __aicore__ inline void ProcessLargeMVectorTile(
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        LocalTensor<float> tokenScaleLocal = vecTokenScale_.Get<float>();
        DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
        DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);

        const uint32_t colStride = curM;
        for (uint32_t col = 0; col < curN; ++col) {
            Duplicate(accumLocal[col * colStride], 0.0f, curM);
        }
        PipeBarrier<PIPE_V>();

        LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();
        LocalTensor<half> aHalfLocal = vecHalfTmp_.Get<half>();
        const uint32_t tmpStride = AlignUp(baseM_, FP32_BLOCK_ELEMS);
        LocalTensor<float> tmpLocal = accumLocal[curN * colStride];
        LocalTensor<float> tmp2Local = tmpLocal;
        LocalTensor<float> tmp3Local = tmpLocal[tmpStride];
        LocalTensor<float> genericTmpLocal = tmpLocal[2U * tmpStride];
        LocalTensor<int8_t> transBLocal;
        bool cacheTransB = false;
        if constexpr (TRANS_X2) {
            cacheTransB = curN * k_ <= LARGE_M_TRANS_B_CACHE_ELEMS;
            if (cacheTransB) {
                transBLocal = vecQueSrc_.AllocTensor<int8_t>();
                DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * k_ * sizeof(int8_t)), 0, 0, 0};
                DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
                DataCopyPad(transBLocal, x2Gm_[static_cast<uint64_t>(globalNOffset) * k_], bCopyParams, bPadParams);
                vecQueSrc_.EnQue<int8_t>(transBLocal);
                transBLocal = vecQueSrc_.DeQue<int8_t>();
            }
        }
        for (uint32_t kk = 0; kk < k_; ++kk) {
            LocalTensor<int8_t> aLocal = vecQueA_.AllocTensor<int8_t>();
            DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curM * sizeof(int8_t)), 0, 0, 0};
            DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
            DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(kk) * m_ + globalMOffset], aCopyParams, aPadParams);
            vecQueA_.EnQue<int8_t>(aLocal);

            aLocal = vecQueA_.DeQue<int8_t>();
            Cast(aHalfLocal, aLocal, RoundMode::CAST_NONE, curM);
            PipeBarrier<PIPE_V>();
            Cast(aFp32Local, aHalfLocal, RoundMode::CAST_NONE, curM);
            PipeBarrier<PIPE_V>();
            const bool reuseSmallB = curN >= 64U;
            if (reuseSmallB) {
                Add(tmp2Local, aFp32Local, aFp32Local, curM);
                PipeBarrier<PIPE_V>();
                Add(tmp3Local, tmp2Local, aFp32Local, curM);
                PipeBarrier<PIPE_V>();
            }
            LocalTensor<int8_t> bLocal;
            bool cacheBRow = false;
            if constexpr (!TRANS_X2) {
                cacheBRow = curN > 64U;
                if (cacheBRow) {
                    bLocal = vecQueSrc_.AllocTensor<int8_t>();
                    DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * sizeof(int8_t)), 0, 0, 0};
                    DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
                    DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(kk) * n_ + globalNOffset], bCopyParams,
                        bPadParams);
                    vecQueSrc_.EnQue<int8_t>(bLocal);
                    bLocal = vecQueSrc_.DeQue<int8_t>();
                }
            }
            for (uint32_t col = 0; col < curN; ++col) {
                int8_t bValue = 0;
                if constexpr (TRANS_X2) {
                    bValue = cacheTransB ?
                        transBLocal.GetValue(col * k_ + kk) :
                        x2Gm_.GetValue(static_cast<uint64_t>(globalNOffset + col) * k_ + kk);
                } else {
                    bValue = cacheBRow ?
                        bLocal.GetValue(col) :
                        x2Gm_.GetValue(static_cast<uint64_t>(kk) * n_ + globalNOffset + col);
                }
                if (reuseSmallB) {
                    if (bValue == 0) {
                        continue;
                    }
                    if (bValue == 1) {
                        Add(accumLocal[col * colStride], accumLocal[col * colStride], aFp32Local, curM);
                        continue;
                    }
                    if (bValue == -1) {
                        Sub(accumLocal[col * colStride], accumLocal[col * colStride], aFp32Local, curM);
                        continue;
                    }
                    if (bValue == 2) {
                        Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
                        continue;
                    }
                    if (bValue == -2) {
                        Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
                        continue;
                    }
                    if (bValue == 3) {
                        Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
                        continue;
                    }
                    if (bValue == -3) {
                        Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
                        continue;
                    }
                }
                LocalTensor<float> mulTmpLocal = reuseSmallB ? genericTmpLocal : tmpLocal;
                Muls(mulTmpLocal, aFp32Local, static_cast<float>(bValue), curM);
                PipeBarrier<PIPE_V>();
                Add(accumLocal[col * colStride], accumLocal[col * colStride], mulTmpLocal, curM);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (!TRANS_X2) {
                if (cacheBRow) {
                    vecQueSrc_.FreeTensor<int8_t>(bLocal);
                }
            }
            vecQueA_.FreeTensor<int8_t>(aLocal);
        }
        if constexpr (TRANS_X2) {
            if (cacheTransB) {
                vecQueSrc_.FreeTensor<int8_t>(transBLocal);
            }
        }

        if (curN >= 16U && curN <= 64U && (curN % 16U) == 0U && (curM % 16U) == 0U) {
            StoreLargeMAccumBlock16Small(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
                colStride);
        } else if (curN <= 64U) {
            StoreLargeMAccumRowMajor(tokenScaleLocal, accumLocal, globalMOffset, globalNOffset, curM, curN, colStride);
        } else if constexpr (!TRANS_X2) {
            StoreLargeMAccumBlock16(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
                colStride);
        } else {
            StoreLargeMAccumColumnMajor(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
                colStride);
        }
    }

    __aicore__ inline void StoreLargeMAccumRowMajor(
        LocalTensor<float>& tokenScaleLocal,
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN,
        uint32_t colStride)
    {
        LocalTensor<float> scaleLocal;
        if (scaleLen_ != 1U) {
            scaleLocal = vecQueScale_.AllocTensor<float>();
            DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
            DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
            vecQueScale_.EnQue<float>(scaleLocal);
            scaleLocal = vecQueScale_.DeQue<float>();
        }

        const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
        LocalTensor<float> rowFp32Local = vecFp32Tmp_.Get<float>();
        for (uint32_t row = 0; row < curM; ++row) {
            const float tokenScale = tokenScaleLocal.GetValue(row);
            for (uint32_t col = 0; col < curN; ++col) {
                const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(col);
                rowFp32Local.SetValue(col,
                    accumLocal.GetValue(static_cast<uint64_t>(col) * colStride + row) * tokenScale * scaleValue);
            }
            SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
            WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));

            LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
            Cast(outLocal, rowFp32Local, RoundMode::CAST_RINT, curN);
            PipeBarrier<PIPE_V>();
            vecQueOut_.EnQue<bfloat16_t>(outLocal);

            outLocal = vecQueOut_.DeQue<bfloat16_t>();
            DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curN * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + row) * n_ + globalNOffset],
                outLocal, copyOutParams);
            vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
        }

        if (scaleLen_ != 1U) {
            vecQueScale_.FreeTensor<float>(scaleLocal);
        }
    }

    __aicore__ inline void StoreLargeMAccumColumnMajor(
        LocalTensor<float>& tokenScaleLocal,
        LocalTensor<float>& accumLocal,
        LocalTensor<float>& tmpLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN,
        uint32_t colStride)
    {
        for (uint32_t col = 0; col < curN; ++col) {
            const float scaleValue = scaleLen_ == 1U ? scaleGm_.GetValue(0) :
                scaleGm_.GetValue(globalNOffset + col);
            LocalTensor<float> outFp32Local = tmpLocal;
            Mul(outFp32Local, accumLocal[col * colStride], tokenScaleLocal, curM);
            PipeBarrier<PIPE_V>();
            Muls(outFp32Local, outFp32Local, scaleValue, curM);
            PipeBarrier<PIPE_V>();

            LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
            Cast(outLocal, outFp32Local, RoundMode::CAST_RINT, curM);
            PipeBarrier<PIPE_V>();
            vecQueOut_.EnQue<bfloat16_t>(outLocal);

            outLocal = vecQueOut_.DeQue<bfloat16_t>();
            for (uint32_t row = 0; row < curM; ++row) {
                outGm_.SetValue(static_cast<uint64_t>(globalMOffset + row) * n_ + globalNOffset + col,
                    outLocal.GetValue(row));
            }
            vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
        }
    }

    __aicore__ inline void StoreLargeMIntAccumBlock16(
        LocalTensor<float>& tokenScaleLocal,
        LocalTensor<int32_t>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN,
        uint32_t colStride)
    {
        constexpr uint32_t block = 16U;
        constexpr uint32_t rowStep = 32U;
        if (curN != LARGE_M_VECTOR_N_LIMIT || (curM % block) != 0U) {
            return;
        }

        LocalTensor<float> scaleLocal;
        if (scaleLen_ != 1U) {
            scaleLocal = vecQueScale_.AllocTensor<float>();
            DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
            DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
            vecQueScale_.EnQue<float>(scaleLocal);
            scaleLocal = vecQueScale_.DeQue<float>();
        }

        const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
        LocalTensor<float> outFp32Local = vecFp32Tmp_.Get<float>();
        LocalTensor<bfloat16_t> bf16SrcLocal = vecHalfTmp_.Get<half>().template ReinterpretCast<bfloat16_t>();
        for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += rowStep) {
            const uint32_t rowsThis = Min(rowStep, curM - rowBlock);
            for (uint32_t colBlock = 0; colBlock < curN; colBlock += block) {
                LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
                LocalTensor<uint16_t> transSrc = bf16SrcLocal.template ReinterpretCast<uint16_t>();
                for (uint32_t rowInner = 0; rowInner < rowsThis; rowInner += block) {
                    const uint32_t rowBase = rowBlock + rowInner;
                    for (uint32_t col = 0; col < block; ++col) {
                        const uint32_t globalCol = colBlock + col;
                        const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(globalCol);
                        Cast(outFp32Local[col * block], accumLocal[globalCol * colStride + rowBase],
                            RoundMode::CAST_NONE, block);
                        PipeBarrier<PIPE_V>();
                        Mul(outFp32Local[col * block], outFp32Local[col * block], tokenScaleLocal[rowBase], block);
                        PipeBarrier<PIPE_V>();
                        Muls(outFp32Local[col * block], outFp32Local[col * block], scaleValue, block);
                        PipeBarrier<PIPE_V>();
                        Cast(bf16SrcLocal[col * block], outFp32Local[col * block], RoundMode::CAST_RINT, block);
                        PipeBarrier<PIPE_V>();
                    }
                    LocalTensor<uint16_t> transDst = outLocal[rowInner * block].template ReinterpretCast<uint16_t>();
                    Transpose(transDst, transSrc);
                    PipeBarrier<PIPE_V>();
                }
                vecQueOut_.EnQue<bfloat16_t>(outLocal);

                outLocal = vecQueOut_.DeQue<bfloat16_t>();
                DataCopyExtParams copyOutParams{
                    static_cast<uint16_t>(rowsThis),
                    static_cast<uint32_t>(block * sizeof(bfloat16_t)),
                    0,
                    static_cast<uint32_t>((n_ - block) * sizeof(bfloat16_t)),
                    0};
                DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset + colBlock],
                    outLocal, copyOutParams);
                vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            }
        }

        if (scaleLen_ != 1U) {
            vecQueScale_.FreeTensor<float>(scaleLocal);
        }
    }

    __aicore__ inline void StoreLargeMAccumBlock16(
        LocalTensor<float>& tokenScaleLocal,
        LocalTensor<float>& accumLocal,
        LocalTensor<float>& tmpLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN,
        uint32_t colStride)
    {
        constexpr uint32_t block = 16U;
        constexpr uint32_t rowStep = 32U;
        if (curN != LARGE_M_VECTOR_N_LIMIT || (curM % block) != 0U) {
            StoreLargeMAccumColumnMajor(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
                colStride);
            return;
        }

        LocalTensor<float> scaleLocal;
        if (scaleLen_ != 1U) {
            scaleLocal = vecQueScale_.AllocTensor<float>();
            DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
            DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
            vecQueScale_.EnQue<float>(scaleLocal);
            scaleLocal = vecQueScale_.DeQue<float>();
        }

        const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
        LocalTensor<float> outFp32Local = vecFp32Tmp_.Get<float>();
        LocalTensor<bfloat16_t> bf16SrcLocal = vecHalfTmp_.Get<half>().template ReinterpretCast<bfloat16_t>();
        for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += rowStep) {
            const uint32_t rowsThis = Min(rowStep, curM - rowBlock);
            for (uint32_t colBlock = 0; colBlock < curN; colBlock += block) {
                LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
                LocalTensor<uint16_t> transSrc = bf16SrcLocal.template ReinterpretCast<uint16_t>();
                for (uint32_t rowInner = 0; rowInner < rowsThis; rowInner += block) {
                    const uint32_t rowBase = rowBlock + rowInner;
                    for (uint32_t col = 0; col < block; ++col) {
                        const uint32_t globalCol = colBlock + col;
                        const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(globalCol);
                        Mul(outFp32Local[col * block], accumLocal[globalCol * colStride + rowBase],
                            tokenScaleLocal[rowBase], block);
                        PipeBarrier<PIPE_V>();
                        Muls(outFp32Local[col * block], outFp32Local[col * block], scaleValue, block);
                        PipeBarrier<PIPE_V>();
                        Cast(bf16SrcLocal[col * block], outFp32Local[col * block], RoundMode::CAST_RINT, block);
                        PipeBarrier<PIPE_V>();
                    }
                    LocalTensor<uint16_t> transDst = outLocal[rowInner * block].template ReinterpretCast<uint16_t>();
                    Transpose(transDst, transSrc);
                    PipeBarrier<PIPE_V>();
                }
                vecQueOut_.EnQue<bfloat16_t>(outLocal);

                outLocal = vecQueOut_.DeQue<bfloat16_t>();
                DataCopyExtParams copyOutParams{
                    static_cast<uint16_t>(rowsThis),
                    static_cast<uint32_t>(block * sizeof(bfloat16_t)),
                    0,
                    static_cast<uint32_t>((n_ - block) * sizeof(bfloat16_t)),
                    0};
                DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset + colBlock],
                    outLocal, copyOutParams);
                vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            }
        }

        if (scaleLen_ != 1U) {
            vecQueScale_.FreeTensor<float>(scaleLocal);
        }
    }

    __aicore__ inline void StoreLargeMAccumBlock16Small(
        LocalTensor<float>& tokenScaleLocal,
        LocalTensor<float>& accumLocal,
        LocalTensor<float>& tmpLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN,
        uint32_t colStride)
    {
        constexpr uint32_t block = 16U;
        constexpr uint32_t rowStep = 32U;
        if ((curN % block) != 0U || (curM % block) != 0U) {
            StoreLargeMAccumColumnMajor(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
                colStride);
            return;
        }

        LocalTensor<float> scaleLocal;
        if (scaleLen_ != 1U) {
            scaleLocal = vecQueScale_.AllocTensor<float>();
            DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
            DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
            vecQueScale_.EnQue<float>(scaleLocal);
            scaleLocal = vecQueScale_.DeQue<float>();
        }

        const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
        LocalTensor<float> outFp32Local = vecFp32Tmp_.Get<float>();
        LocalTensor<bfloat16_t> bf16SrcLocal = vecHalfTmp_.Get<half>().template ReinterpretCast<bfloat16_t>();
        for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += rowStep) {
            const uint32_t rowsThis = Min(rowStep, curM - rowBlock);
            for (uint32_t colBlock = 0; colBlock < curN; colBlock += block) {
                LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
                LocalTensor<uint16_t> transSrc = bf16SrcLocal.template ReinterpretCast<uint16_t>();
                for (uint32_t rowInner = 0; rowInner < rowsThis; rowInner += block) {
                    const uint32_t rowBase = rowBlock + rowInner;
                    for (uint32_t col = 0; col < block; ++col) {
                        const uint32_t globalCol = colBlock + col;
                        const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(globalCol);
                        Mul(outFp32Local[col * block], accumLocal[globalCol * colStride + rowBase],
                            tokenScaleLocal[rowBase], block);
                        PipeBarrier<PIPE_V>();
                        Muls(outFp32Local[col * block], outFp32Local[col * block], scaleValue, block);
                        PipeBarrier<PIPE_V>();
                        Cast(bf16SrcLocal[col * block], outFp32Local[col * block], RoundMode::CAST_RINT, block);
                        PipeBarrier<PIPE_V>();
                    }
                    LocalTensor<uint16_t> transDst = outLocal[rowInner * block].template ReinterpretCast<uint16_t>();
                    Transpose(transDst, transSrc);
                    PipeBarrier<PIPE_V>();
                }
                vecQueOut_.EnQue<bfloat16_t>(outLocal);

                outLocal = vecQueOut_.DeQue<bfloat16_t>();
                DataCopyExtParams copyOutParams{
                    static_cast<uint16_t>(rowsThis),
                    static_cast<uint32_t>(block * sizeof(bfloat16_t)),
                    0,
                    static_cast<uint32_t>((n_ - block) * sizeof(bfloat16_t)),
                    0};
                DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset + colBlock],
                    outLocal, copyOutParams);
                vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            }
        }

        if (scaleLen_ != 1U) {
            vecQueScale_.FreeTensor<float>(scaleLocal);
        }
    }

    __aicore__ inline bool NeedLargeNVector() const
    {
        if constexpr (!TRANS_X1 && !TRANS_X2) {
            return n_ > MATMUL_N_LIMIT && k_ <= LARGE_N_VECTOR_K_LIMIT && !NeedDirectOriginalStrideAic();
        }
        return false;
    }

    __aicore__ inline bool NeedLargeMVector() const
    {
        return TRANS_X1 && m_ > MATMUL_M_LIMIT && k_ <= LARGE_M_VECTOR_K_LIMIT && n_ <= LARGE_M_VECTOR_N_LIMIT;
    }

    __aicore__ inline bool NeedLargeMIntVector() const
    {
        if constexpr (TRANS_X1 && !TRANS_X2) {
            return m_ > MATMUL_M_LIMIT && k_ <= LARGE_M_VECTOR_K_LIMIT &&
                n_ == LARGE_M_VECTOR_N_LIMIT && (m_ % CUBE_MIN_M) == 0U;
        }
        return false;
    }

    __aicore__ inline bool NeedSingleColumnVector() const
    {
        return !TRANS_X1 && !TRANS_X2 && n_ == 1U && k_ > MATMUL_K_LIMIT;
    }

    __aicore__ inline bool NeedLargeKTransBVector() const
    {
        return !TRANS_X1 && TRANS_X2 && k_ > MATMUL_K_LIMIT &&
            m_ <= LARGE_K_TRANS_B_VECTOR_M_LIMIT && n_ <= LARGE_K_TRANS_B_VECTOR_N_LIMIT &&
            (m_ < CUBE_MIN_M || n_ < CUBE_MIN_M);
    }

    __aicore__ inline void CopySingleColumnInt8(
        LocalTensor<int8_t>& dst,
        GlobalTensor<int8_t>& src,
        uint64_t srcOffset,
        uint32_t length)
    {
        if ((srcOffset % GM_BLOCK_BYTES) == 0U && (length % GM_BLOCK_BYTES) == 0U) {
            DataCopyParams copyParams{
                1U, static_cast<uint16_t>(length / GM_BLOCK_BYTES), 0U, 0U};
            DataCopy(dst, src[srcOffset], copyParams);
            return;
        }

        const uint32_t tailBytes = length % GM_BLOCK_BYTES;
        const uint8_t rightPadding = tailBytes == 0U ? 0U :
            static_cast<uint8_t>(GM_BLOCK_BYTES - tailBytes);
        DataCopyExtParams copyParams{1, length * static_cast<uint32_t>(sizeof(int8_t)), 0, 0, 0};
        DataCopyPadExtParams<int8_t> padParams{rightPadding != 0U, 0, rightPadding, 0};
        DataCopyPad(dst, src[srcOffset], copyParams, padParams);
    }

    __aicore__ inline void ReduceSingleColumnProduct(
        LocalTensor<float>& dst,
        LocalTensor<float>& src,
        LocalTensor<float>& tmp,
        uint32_t length)
    {
        if (length <= FP32_REDUCE_REPEAT_ELEMS) {
            ReduceSum(dst, src, tmp, static_cast<int32_t>(length));
            return;
        }

        const uint32_t alignedLength = length / BF16_BLOCK_ELEMS * BF16_BLOCK_ELEMS;
        const uint32_t tailLength = length - alignedLength;
        LocalTensor<float> tail = src[alignedLength];
        uint32_t activeLength = alignedLength;
        BinaryRepeatParams addParams;
        SetMaskCount();
        while (activeLength > FP32_REDUCE_REPEAT_ELEMS) {
            const uint32_t halfLength = CeilDiv(activeLength, BF16_BLOCK_ELEMS) * FP32_BLOCK_ELEMS;
            SetVectorMask<uint8_t, MaskMode::COUNTER>(0, activeLength - halfLength);
            Add<float, false>(src, src, src[halfLength], MASK_PLACEHOLDER, 1, addParams);
            activeLength = halfLength;
        }
        if (tailLength != 0U) {
            SetVectorMask<uint8_t, MaskMode::COUNTER>(0, tailLength);
            Add<float, false>(src, src, tail, MASK_PLACEHOLDER, 1, addParams);
        }
        SetVectorMask<uint8_t, MaskMode::COUNTER>(0, activeLength);
        WholeReduceSum<float, false>(dst, src, MASK_PLACEHOLDER, 1, 1, 1, 8);
        ResetMask();
        SetMaskNorm();
    }

    __aicore__ inline void ProcessSingleColumnVectorTile(
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        if (globalNOffset != 0U || curN != 1U) {
            return;
        }

        const uint32_t accumRows = AIV_ONLY_SINGLE_COLUMN ?
            AlignUp(singleCoreM_, FP32_BLOCK_ELEMS) :
            AlignUp(baseM_, FP32_BLOCK_ELEMS);
        const uint32_t accumElems = accumRows * ubNAligned_;
        LocalTensor<float> bFp32Local = accumLocal[accumElems];
        LocalTensor<float> reduceTmpLocal = accumLocal[
            accumElems + SINGLE_COLUMN_VECTOR_K_TILE * (AIV_ONLY_SINGLE_COLUMN ? 1U : 2U)];
        LocalTensor<float> reduceOutLocal = accumLocal[
            accumElems + SINGLE_COLUMN_VECTOR_K_TILE * (AIV_ONLY_SINGLE_COLUMN ? 2U : 3U)];
        LocalTensor<half> halfLocal = vecHalfTmp_.Get<half>();
        LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();
        const uint32_t baseKTileCount = CeilDiv(k_, SINGLE_COLUMN_VECTOR_BASE_K_TILE);
        const uint32_t largeKTileCount = CeilDiv(k_, SINGLE_COLUMN_VECTOR_K_TILE);
        const uint32_t activeKTile = AIV_ONLY_SINGLE_COLUMN &&
            baseKTileCount >= largeKTileCount + MIN_SINGLE_COLUMN_SAVED_K_TILES ?
            SINGLE_COLUMN_VECTOR_K_TILE : SINGLE_COLUMN_VECTOR_BASE_K_TILE;

        for (uint32_t kOffset = 0; kOffset < k_; kOffset += activeKTile) {
            const uint32_t curK = Min(activeKTile, k_ - kOffset);

            LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
            CopySingleColumnInt8(bLocal, x2Gm_, kOffset, curK);
            vecQueA_.EnQue<int8_t>(bLocal);

            bLocal = vecQueA_.DeQue<int8_t>();
            Cast(halfLocal, bLocal, RoundMode::CAST_NONE, curK);
            PipeBarrier<PIPE_V>();
            Cast(bFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
            PipeBarrier<PIPE_V>();
            vecQueA_.FreeTensor<int8_t>(bLocal);

            if constexpr (AIV_ONLY_SINGLE_COLUMN) {
                LocalTensor<int8_t> firstALocal = vecQueSingleColumnA_.AllocTensor<int8_t>();
                CopySingleColumnInt8(firstALocal, x1Gm_,
                    static_cast<uint64_t>(globalMOffset) * k_ + kOffset, curK);
                vecQueSingleColumnA_.EnQue<int8_t>(firstALocal);

                for (uint32_t row = 0; row < curM; ++row) {
                    LocalTensor<int8_t> aLocal = vecQueSingleColumnA_.DeQue<int8_t>();
                    if (row + 1U < curM) {
                        LocalTensor<int8_t> nextALocal = vecQueSingleColumnA_.AllocTensor<int8_t>();
                        CopySingleColumnInt8(nextALocal, x1Gm_,
                            static_cast<uint64_t>(globalMOffset + row + 1U) * k_ + kOffset, curK);
                        vecQueSingleColumnA_.EnQue<int8_t>(nextALocal);
                    }

                    Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
                    PipeBarrier<PIPE_V>();
                    Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
                    PipeBarrier<PIPE_V>();
                    vecQueSingleColumnA_.FreeTensor<int8_t>(aLocal);

                    Mul(aFp32Local, aFp32Local, bFp32Local, curK);
                    PipeBarrier<PIPE_V>();
                    ReduceSingleColumnProduct(reduceOutLocal, aFp32Local, reduceTmpLocal, curK);
                    const uint32_t accumOffset = row * ubNAligned_;
                    Add(accumLocal[accumOffset], accumLocal[accumOffset], reduceOutLocal, 1U);
                }
            } else {
                for (uint32_t row = 0; row < curM; ++row) {
                    LocalTensor<int8_t> aLocal = vecQueSrc_.AllocTensor<int8_t>();
                    CopySingleColumnInt8(aLocal, x1Gm_,
                        static_cast<uint64_t>(globalMOffset + row) * k_ + kOffset, curK);
                    vecQueSrc_.EnQue<int8_t>(aLocal);

                    aLocal = vecQueSrc_.DeQue<int8_t>();
                    Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
                    PipeBarrier<PIPE_V>();
                    Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
                    PipeBarrier<PIPE_V>();
                    vecQueSrc_.FreeTensor<int8_t>(aLocal);

                    LocalTensor<float> mulLocal = accumLocal[accumElems + SINGLE_COLUMN_VECTOR_K_TILE];
                    Mul(mulLocal, aFp32Local, bFp32Local, curK);
                    PipeBarrier<PIPE_V>();
                    ReduceSingleColumnProduct(reduceOutLocal, mulLocal, reduceTmpLocal, curK);
                    const uint32_t accumOffset = row * ubNAligned_;
                    Add(accumLocal[accumOffset], accumLocal[accumOffset], reduceOutLocal, 1U);
                }
            }
        }
        if constexpr (AIV_ONLY_SINGLE_COLUMN) {
            ScaleSingleColumnAccumAndStore(accumLocal, globalMOffset, curM);
        } else {
            ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
        }
    }

    __aicore__ inline void ProcessLargeKTransBVectorTile(
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        const uint32_t accumElems = AlignUp(baseM_, FP32_BLOCK_ELEMS) * ubNAligned_;
        LocalTensor<float> bFp32Local = accumLocal[accumElems];
        LocalTensor<float> mulLocal = accumLocal[accumElems + LARGE_K_TRANS_B_VECTOR_K_TILE];
        LocalTensor<float> reduceTmpLocal = accumLocal[accumElems + LARGE_K_TRANS_B_VECTOR_K_TILE * 2U];
        LocalTensor<float> reduceOutLocal = accumLocal[accumElems + LARGE_K_TRANS_B_VECTOR_K_TILE * 3U];
        LocalTensor<half> halfLocal = vecHalfTmp_.Get<half>();
        LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();

        for (uint32_t col = 0; col < curN; ++col) {
            const uint32_t globalCol = globalNOffset + col;
            for (uint32_t kOffset = 0; kOffset < k_; kOffset += LARGE_K_TRANS_B_VECTOR_K_TILE) {
                const uint32_t curK = Min(LARGE_K_TRANS_B_VECTOR_K_TILE, k_ - kOffset);

                LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
                DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
                DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
                DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(globalCol) * k_ + kOffset], bCopyParams, bPadParams);
                vecQueA_.EnQue<int8_t>(bLocal);

                bLocal = vecQueA_.DeQue<int8_t>();
                Cast(halfLocal, bLocal, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                Cast(bFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                vecQueA_.FreeTensor<int8_t>(bLocal);

                for (uint32_t row = 0; row < curM; ++row) {
                    LocalTensor<int8_t> aLocal = vecQueSrc_.AllocTensor<int8_t>();
                    DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
                    DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
                    DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(globalMOffset + row) * k_ + kOffset],
                        aCopyParams, aPadParams);
                    vecQueSrc_.EnQue<int8_t>(aLocal);

                    aLocal = vecQueSrc_.DeQue<int8_t>();
                    Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
                    PipeBarrier<PIPE_V>();
                    Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
                    PipeBarrier<PIPE_V>();
                    vecQueSrc_.FreeTensor<int8_t>(aLocal);

                    Mul(mulLocal, aFp32Local, bFp32Local, curK);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(reduceOutLocal, mulLocal, reduceTmpLocal, static_cast<int32_t>(curK));
                    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    const uint32_t accumOffset = row * ubNAligned_ + col;
                    accumLocal.SetValue(accumOffset, accumLocal.GetValue(accumOffset) + reduceOutLocal.GetValue(0));
                }
            }
        }
        SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
        WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
        ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
    }

    __aicore__ inline void ProcessLargeKTransBTiledVectorTile(
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        constexpr uint32_t kTile = 3584U;
        const uint32_t accumElems = AlignUp(baseM_, FP32_BLOCK_ELEMS) * ubNAligned_;
        LocalTensor<float> bFp32Base = accumLocal[accumElems];
        LocalTensor<float> mulLocal = accumLocal[accumElems + curN * kTile];
        LocalTensor<float> reduceTmpLocal = accumLocal[accumElems + curN * kTile + kTile];
        LocalTensor<float> reduceOutLocal = accumLocal[accumElems + curN * kTile + kTile * 2U];
        LocalTensor<half> halfLocal = vecHalfTmp_.Get<half>();
        LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();

        for (uint32_t kOffset = 0; kOffset < k_; kOffset += kTile) {
            const uint32_t curK = Min(kTile, k_ - kOffset);
            for (uint32_t col = 0; col < curN; ++col) {
                const uint32_t globalCol = globalNOffset + col;
                LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
                DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
                DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
                DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(globalCol) * k_ + kOffset], bCopyParams, bPadParams);
                vecQueA_.EnQue<int8_t>(bLocal);

                bLocal = vecQueA_.DeQue<int8_t>();
                Cast(halfLocal, bLocal, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                Cast(bFp32Base[col * kTile], halfLocal, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                vecQueA_.FreeTensor<int8_t>(bLocal);
            }

            for (uint32_t row = 0; row < curM; ++row) {
                LocalTensor<int8_t> aLocal = vecQueSrc_.AllocTensor<int8_t>();
                DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
                DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
                DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(globalMOffset + row) * k_ + kOffset],
                    aCopyParams, aPadParams);
                vecQueSrc_.EnQue<int8_t>(aLocal);

                aLocal = vecQueSrc_.DeQue<int8_t>();
                Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                vecQueSrc_.FreeTensor<int8_t>(aLocal);

                for (uint32_t col = 0; col < curN; ++col) {
                    Mul(mulLocal, aFp32Local, bFp32Base[col * kTile], curK);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(reduceOutLocal, mulLocal, reduceTmpLocal, static_cast<int32_t>(curK));
                    SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
                    const uint32_t accumOffset = row * ubNAligned_ + col;
                    accumLocal.SetValue(accumOffset, accumLocal.GetValue(accumOffset) + reduceOutLocal.GetValue(0));
                }
            }
        }
        SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
        WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
        ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
    }

    __aicore__ inline void ProcessLargeNVectorTile(
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        LocalTensor<half> bHalfLocal = vecHalfTmp_.Get<half>();
        LocalTensor<float> bFp32Local = vecLargeNB_.Get<float>();
        LocalTensor<float> tmpLocal = vecFp32Tmp_.Get<float>();
        for (uint32_t kk = 0; kk < k_; ++kk) {
            LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
            DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * sizeof(int8_t)), 0, 0, 0};
            DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
            DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(kk) * n_ + globalNOffset], bCopyParams, bPadParams);
            vecQueA_.EnQue<int8_t>(bLocal);

            bLocal = vecQueA_.DeQue<int8_t>();
            Cast(bHalfLocal, bLocal, RoundMode::CAST_NONE, curN);
            PipeBarrier<PIPE_V>();
            Cast(bFp32Local, bHalfLocal, RoundMode::CAST_NONE, curN);
            PipeBarrier<PIPE_V>();
            vecQueA_.FreeTensor<int8_t>(bLocal);

            bool hasMul2 = false;
            bool tmpBusy = false;
            const bool enableSmallA = k_ > 256U;
            for (uint32_t row = 0; row < curM; ++row) {
                const float aValue = static_cast<float>(TRANS_X1 ?
                    x1Gm_.GetValue(static_cast<uint64_t>(kk) * m_ + globalMOffset + row) :
                    x1Gm_.GetValue(static_cast<uint64_t>(globalMOffset + row) * k_ + kk));
                if (aValue == 0.0f) {
                    continue;
                }
                if (enableSmallA) {
                    if (aValue == 1.0f) {
                        Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], bFp32Local, curN);
                        continue;
                    }
                    if (aValue == -1.0f) {
                        Sub(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], bFp32Local, curN);
                        continue;
                    }
                    if (aValue == 2.0f || aValue == -2.0f) {
                        if (!hasMul2) {
                            if (tmpBusy) {
                                PipeBarrier<PIPE_V>();
                                tmpBusy = false;
                            }
                            Muls(tmpLocal, bFp32Local, 2.0f, curN);
                            PipeBarrier<PIPE_V>();
                            hasMul2 = true;
                        }
                        if (aValue == 2.0f) {
                            Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], tmpLocal, curN);
                        } else {
                            Sub(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], tmpLocal, curN);
                        }
                        tmpBusy = true;
                        continue;
                    }
                }
                if (tmpBusy) {
                    PipeBarrier<PIPE_V>();
                    tmpBusy = false;
                }
                hasMul2 = false;
                Muls(tmpLocal, bFp32Local, aValue, curN);
                PipeBarrier<PIPE_V>();
                Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], tmpLocal, curN);
                tmpBusy = true;
            }
            PipeBarrier<PIPE_V>();
        }
        ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
    }

    __aicore__ inline void ScaleAccumAndStore(
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        LocalTensor<float> tokenScaleLocal;
        if constexpr (TRANS_X1 && !TRANS_X2) {
            tokenScaleLocal = vecTokenScale_.Get<float>();
            DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
            DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);
            SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
        }

        const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
        for (uint32_t colOffset = 0; colOffset < curN; colOffset += baseN_) {
            const uint32_t tileN = Min(baseN_, curN - colOffset);
            LocalTensor<float> scaleLocal;
            if (scaleLen_ != 1U) {
                scaleLocal = vecQueScale_.AllocTensor<float>();
                DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(tileN * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
                DataCopyPad(scaleLocal, scaleGm_[globalNOffset + colOffset], scaleCopyParams, scalePadParams);
                vecQueScale_.EnQue<float>(scaleLocal);
                scaleLocal = vecQueScale_.DeQue<float>();
            }

            for (uint32_t row = 0; row < curM; ++row) {
                const uint32_t globalRow = globalMOffset + row;
                float tokenScale = 1.0f;
                if constexpr (TRANS_X1 && !TRANS_X2) {
                    tokenScale = tokenScaleLocal.GetValue(row);
                } else {
                    tokenScale = pertokenScaleGm_.GetValue(globalRow);
                }
                LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
                if (scaleLen_ == 1U) {
                    Muls(fp32Local, accumLocal[row * ubNAligned_ + colOffset], scaleScalar, tileN);
                    PipeBarrier<PIPE_V>();
                    Muls(fp32Local, fp32Local, tokenScale, tileN);
                } else {
                    Mul(fp32Local, accumLocal[row * ubNAligned_ + colOffset], scaleLocal, tileN);
                    PipeBarrier<PIPE_V>();
                    Muls(fp32Local, fp32Local, tokenScale, tileN);
                }
                PipeBarrier<PIPE_V>();

                LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
                Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileN);
                PipeBarrier<PIPE_V>();
                vecQueOut_.EnQue<bfloat16_t>(outLocal);

                outLocal = vecQueOut_.DeQue<bfloat16_t>();
                DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(tileN * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(outGm_[static_cast<uint64_t>(globalRow) * n_ + globalNOffset + colOffset],
                    outLocal, copyOutParams);
                vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            }

            if (scaleLen_ != 1U) {
                vecQueScale_.FreeTensor<float>(scaleLocal);
            }
        }
    }

    __aicore__ inline void ScaleSingleColumnAccumAndStore(
        LocalTensor<float>& accumLocal,
        uint32_t globalMOffset,
        uint32_t curM)
    {
        LocalTensor<float> tokenScaleLocal = vecQueScale_.AllocTensor<float>();
        DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
        DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);
        vecQueScale_.EnQue<float>(tokenScaleLocal);
        tokenScaleLocal = vecQueScale_.DeQue<float>();

        LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
        SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
        for (uint32_t row = 0; row < curM; ++row) {
            fp32Local.SetValue(row, accumLocal.GetValue(row * ubNAligned_));
        }
        SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
        WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));

        const float scaleScalar = scaleGm_.GetValue(0);
        Muls(fp32Local, fp32Local, scaleScalar, curM);
        PipeBarrier<PIPE_V>();
        Mul(fp32Local, fp32Local, tokenScaleLocal, curM);
        PipeBarrier<PIPE_V>();

        LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
        Cast(outLocal, fp32Local, RoundMode::CAST_RINT, curM);
        PipeBarrier<PIPE_V>();
        vecQueOut_.EnQue<bfloat16_t>(outLocal);

        outLocal = vecQueOut_.DeQue<bfloat16_t>();
        DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curM * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPad(outGm_[globalMOffset], outLocal, copyOutParams);
        vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
        vecQueScale_.FreeTensor<float>(tokenScaleLocal);
    }

private:
    static constexpr uint32_t BUFFER_NUM = 1;
    static constexpr uint32_t GM_BLOCK_BYTES = 32;
    static constexpr uint64_t WORKSPACE_ALIGN = 32;
    static constexpr uint32_t FP32_BLOCK_ELEMS = 8;
    static constexpr uint32_t BF16_BLOCK_ELEMS = 16;
    static constexpr uint32_t FP32_REDUCE_REPEAT_ELEMS = 64;
    static constexpr uint32_t CUBE_MIN_M = 16;
    static constexpr uint32_t MATMUL_M_LIMIT = 65535;
    static constexpr uint32_t MATMUL_K_LIMIT = 65535;
    static constexpr uint32_t MATMUL_N_LIMIT = 65535;
    static constexpr uint32_t K_CHUNK_LIMIT = 64512;
    static constexpr uint32_t DIRECT_AIC_K_LIMIT = 1024;
    static constexpr uint32_t LARGE_N_VECTOR_K_LIMIT = 1024;
    static constexpr uint32_t LARGE_M_VECTOR_K_LIMIT = 1024;
    static constexpr uint32_t LARGE_M_VECTOR_N_LIMIT = 128;
    static constexpr uint32_t LARGE_M_TRANS_B_CACHE_ELEMS = 32768;
    static constexpr uint32_t LARGE_M_BLOCK16_OUT_ELEMS = 512;
    static constexpr uint32_t DIRECT_AIC_ROW_STEP = 32;
    static constexpr uint32_t DUAL_AIV_RATIO = 2;
    static constexpr uint32_t SINGLE_COLUMN_VECTOR_BASE_K_TILE = 8192;
    static constexpr uint32_t SINGLE_COLUMN_VECTOR_K_TILE =
        AIV_ONLY_SINGLE_COLUMN ? 10240U : 8192U;
    static constexpr uint32_t MIN_SINGLE_COLUMN_SAVED_K_TILES = 2;
    static constexpr uint32_t LARGE_K_TRANS_B_VECTOR_K_TILE = 7168;
    static constexpr uint32_t LARGE_K_TRANS_B_VECTOR_M_LIMIT = 128;
    static constexpr uint32_t LARGE_K_TRANS_B_VECTOR_N_LIMIT = 128;
    static constexpr uint32_t A_COMPACT_K_STEP = 1024;
    static constexpr uint32_t A_COMPACT_COPY_ROWS = 64;

    const QuantBatchMatMulV3TilingData* tilingData_ = nullptr;
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> vecQueA_;
    TQue<QuePosition::VECIN, 1> vecQueSrc_;
    TQue<QuePosition::VECIN, 1> vecQueSingleColumnA_;
    TQue<QuePosition::VECIN, 1> vecQueScale_;
    TQue<QuePosition::VECOUT, 1> vecQueOut_;
    TBuf<TPosition::VECCALC> vecFp32Tmp_;
    TBuf<TPosition::VECCALC> vecLargeNB_;
    TBuf<TPosition::VECCALC> vecHalfTmp_;
    TBuf<TPosition::VECCALC> vecTokenScale_;
    TBuf<TPosition::VECCALC> vecAccum_;

    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int8_t> x2Gm_;
    GlobalTensor<int8_t> aCompactGm_;
    GlobalTensor<int32_t> mmOutGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<bfloat16_t> outGm_;

    uint32_t blockIdx_ = 0;
    uint32_t subBlockIdx_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t m_ = 0;
    uint32_t n_ = 0;
    uint32_t k_ = 0;
    uint32_t scaleLen_ = 0;
    uint32_t singleCoreM_ = 0;
    uint32_t singleCoreN_ = 0;
    uint32_t singleCoreK_ = 0;
    uint32_t baseM_ = 0;
    uint32_t baseN_ = 0;
    uint32_t ubNAligned_ = 0;
    uint32_t aCompactStride_ = 0;
    uint64_t matmulWorkspacePerCore_ = 0;
    uint64_t cWorkspacePerCore_ = 0;
    uint64_t workspacePerCore_ = 0;
    bool isMOuter_ = true;
    bool vectorLargeM_ = false;
};

template <bool TRANS_X1, bool TRANS_X2, bool USE_PACKED_A = false, bool USE_PACKED_B = false,
    bool DUAL_AIV_POST = false, bool FIRST_PARTIAL_INIT = false,
    bool PAD_NARROW_TRANS_A_INPUTS = false, bool PIPELINE_LOCAL_PACKED_A = false,
    bool TAIL_FIRST_PARTIAL = false, bool BYPASS_DIRECT_INPUT_L2 = false,
    const MatmulConfig& MM_CFG = QBM_CFG_MDL_INTRINSICS, bool ENABLE_EXTRA_B_PACK = true,
    bool HAND_PACKED_SPLIT_K = false, uint32_t HAND_M_CAP = 128, uint32_t HAND_N_CAP = 128,
    bool STAGED_PACK = HAND_PACKED_SPLIT_K && USE_PACKED_A && ENABLE_EXTRA_B_PACK &&
        !TRANS_X1 && !TRANS_X2, bool HAND_SINGLE_COLUMN = false, bool ONLY_B_PACK = false, bool DIRECT_PARTIALS = false, bool PACKED_PARTIALS = false>
class QuantBatchMatMulV3DirectLargeK {
    static constexpr bool MANUAL_PARTIALS = ONLY_B_PACK || DIRECT_PARTIALS || PACKED_PARTIALS;
public:
    static_assert(!HAND_PACKED_SPLIT_K || (!PAD_NARROW_TRANS_A_INPUTS &&
        ((USE_PACKED_A && !TRANS_X1) || (!USE_PACKED_A && !USE_PACKED_B && !TRANS_X2) ||
            (USE_PACKED_B && TRANS_X1 && TRANS_X2))),
        "Hand split K requires a supported direct or packed operand layout");
    static_assert(!PACKED_PARTIALS || (HAND_PACKED_SPLIT_K && USE_PACKED_A && !USE_PACKED_B &&
        !TRANS_X1 && !TRANS_X2 && !FIRST_PARTIAL_INIT),
        "Packed planes require a complete F/F output tile");
    static_assert(!DIRECT_PARTIALS || (HAND_PACKED_SPLIT_K && !USE_PACKED_A && !USE_PACKED_B &&
        !TRANS_X1 && !TRANS_X2 && FIRST_PARTIAL_INIT), "Direct partials require the bounded raw family");
    static_assert(!ONLY_B_PACK || (HAND_PACKED_SPLIT_K && !USE_PACKED_A && !USE_PACKED_B &&
        !TRANS_X1 && !TRANS_X2 && FIRST_PARTIAL_INIT && !STAGED_PACK), "B-only requires direct A and full B-ready");
    static_assert(!USE_PACKED_A || !TRANS_X1, "packed A workspace only supports row-major A");
    static_assert(!USE_PACKED_B || TRANS_X2, "packed B workspace requires transposed B");
    static_assert(!FIRST_PARTIAL_INIT || (!USE_PACKED_A && !USE_PACKED_B),
        "first-partial initialization only supports direct GM inputs");
    static_assert(!TAIL_FIRST_PARTIAL || FIRST_PARTIAL_INIT,
        "tail-first partial ownership requires first-partial initialization");
    static_assert(!PAD_NARROW_TRANS_A_INPUTS ||
        (TRANS_X1 && !TRANS_X2 && !USE_PACKED_A && !USE_PACKED_B),
        "narrow input padding only supports direct T/F split-K inputs");
    static_assert(!BYPASS_DIRECT_INPUT_L2 || (!USE_PACKED_A && !USE_PACKED_B),
        "direct input L2 bypass does not support packed inputs");
    using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X1>;
    using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X2>;
    using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
    using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

    __aicore__ inline QuantBatchMatMulV3DirectLargeK() {}

    __aicore__ inline void Init(
        GM_ADDR x1,
        GM_ADDR x2,
        GM_ADDR scale,
        GM_ADDR pertokenScale,
        GM_ADDR out,
        GM_ADDR userWorkspace,
        TPipe* pipe,
        const QuantBatchMatMulV3TilingData* tilingData)
    {
        if ASCEND_IS_AIV {
            blockIdx_ = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
            subBlockIdx_ = static_cast<uint32_t>(GetSubBlockIdx());
        } else {
            blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        }
        pipe_ = pipe;
        m_ = static_cast<uint32_t>(tilingData->m);
        n_ = static_cast<uint32_t>(tilingData->n);
        k_ = static_cast<uint32_t>(tilingData->k);
        scaleLen_ = static_cast<uint32_t>(tilingData->scaleLen);
        singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
        singleCoreN_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreN);
        singleCoreK_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreK);
        baseM_ = static_cast<uint32_t>(tilingData->matmulTiling.baseM);
        baseN_ = static_cast<uint32_t>(tilingData->matmulTiling.baseN);
        usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
        if constexpr (STAGED_PACK) {
            stagedPack_ = singleCoreK_ > QBM_SPLIT_PACK_STAGE_K && singleCoreK_ <= 8U * 1024U &&
                !(HAND_M_CAP == 128U && HAND_N_CAP == 128U) &&
                singleCoreM_ == m_ && singleCoreN_ == n_ &&
                CeilDiv(k_, singleCoreK_) == usedCoreNum_;
            if constexpr (PACKED_PARTIALS) { stagedPack_ = stagedPack_ && n_ % 32U != 0U; }
        }
        if constexpr (USE_PACKED_A) {
            const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
            aPackedWorkspaceBytes_ = AlignUp64(
                PackedAPlaneBytes() * kBlocks, PACKED_WORKSPACE_ALIGN);
            uint32_t alignedBStride = n_ <= 64U ? 64U : (n_ <= 128U ? 128U : 256U);
            if constexpr (HAND_PACKED_SPLIT_K && !USE_PACKED_B && !TRANS_X1 && !TRANS_X2 &&
                !DUAL_AIV_POST && (!MANUAL_PARTIALS || (PACKED_PARTIALS && STAGED_PACK && HAND_N_CAP>128U)) && STAGED_PACK) {
                if(UseStagedPack() && n_>128U && n_%8U==0U){alignedBStride=AlignUp(n_,32U);}
            }
            if constexpr (ENABLE_EXTRA_B_PACK && !TRANS_X2) {
                if (n_ % DATA_COPY_BLOCK_BYTES != 0U && n_ <= 256U &&
                    n_ == singleCoreN_ &&
                    static_cast<uint64_t>(k_) * alignedBStride <= 32UL * 1024UL * 1024UL) {
                    paddedRowMajorBStride_ = alignedBStride;
                }
            }
            if constexpr (ENABLE_EXTRA_B_PACK && TRANS_X2 && !USE_PACKED_B) {
                const uint64_t workspaceBytes = AlignUp64(
                    static_cast<uint64_t>(n_) * kBlocks * singleCoreK_, PACKED_WORKSPACE_ALIGN);
                if (k_ % DATA_COPY_BLOCK_BYTES != 0U && n_ <= 256U &&
                    workspaceBytes <= 32UL * 1024UL * 1024UL) {
                    transposedBKSplitWorkspaceBytes_ = workspaceBytes;
                }
            }
        }
        if constexpr (ONLY_B_PACK) { paddedRowMajorBStride_ = n_ <= 64U ? 64U : 128U; }
        if constexpr (USE_PACKED_B) {
            const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
            const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
            const uint32_t alignedN = AlignUp(n_, DATA_COPY_BLOCK_BYTES);
            if (n_ == singleCoreN_ && n_ % 16U == 0U && n_ % DATA_COPY_BLOCK_BYTES != 0U &&
                n_ <= 256U && static_cast<uint64_t>(kBlocks) * alignedN * singleCoreK_ <=
                    32UL * 1024UL * 1024UL) {
                paddedTransposedBN_ = alignedN;
            }
            packedBWorkspaceBytes_ = AlignUp64(
                static_cast<uint64_t>(nBlocks) * kBlocks * PackedBPanelN() * singleCoreK_,
                PACKED_WORKSPACE_ALIGN);
        }
        if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
            const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
            if (m_ == DATA_COPY_BLOCK_BYTES) {
                narrowPackedAWorkspaceBytes_ = AlignUp64(
                    static_cast<uint64_t>(kBlocks) * singleCoreK_ * NARROW_PAD_ROW_BYTES,
                    PACKED_WORKSPACE_ALIGN);
            }
            if (n_ == DATA_COPY_BLOCK_BYTES) {
                narrowPackedBWorkspaceBytes_ = AlignUp64(
                    static_cast<uint64_t>(kBlocks) * singleCoreK_ * NARROW_PAD_ROW_BYTES,
                    PACKED_WORKSPACE_ALIGN);
            }
        }
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1),
            static_cast<uint64_t>(tilingData->x1Dim0) * static_cast<uint64_t>(tilingData->x1Dim1));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
            static_cast<uint64_t>(tilingData->x2Dim0) * static_cast<uint64_t>(tilingData->x2Dim1));
        if constexpr (BYPASS_DIRECT_INPUT_L2) {
            x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (USE_PACKED_B) {
            x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (ONLY_B_PACK) {
            x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        // Law #4: bypass L2 on contiguous whole-row A (!UseStagedPack) or 512B-aligned K,
        // and on contiguous multi-row B; keep strided non-512B-aligned A cacheable for L2 coalescing.
        if constexpr (USE_PACKED_A) {
            if ((singleCoreM_ == m_ && singleCoreN_ == n_ && (!UseStagedPack() || k_ % 512U == 0U)) ||
                static_cast<uint64_t>(m_) * k_ * sizeof(int8_t) >=
                QBM_PACKED_A_L2_BYPASS_MIN_BYTES) {
                x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if constexpr (!USE_PACKED_B) {
                if (singleCoreM_ == m_ && singleCoreN_ == n_) {
                    x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                }
            }
        }
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen_);
        pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), static_cast<uint64_t>(m_) * n_);

        if constexpr (USE_PACKED_A) {
            aPackedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(userWorkspace),
                aPackedWorkspaceBytes_);
        }
        uint64_t narrowWorkspaceOffset = aPackedWorkspaceBytes_;
        if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
            if (narrowPackedAWorkspaceBytes_ > 0U) {
                narrowPackedAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                    userWorkspace + narrowWorkspaceOffset), narrowPackedAWorkspaceBytes_);
                narrowWorkspaceOffset += narrowPackedAWorkspaceBytes_;
            }
            if (narrowPackedBWorkspaceBytes_ > 0U) {
                narrowPackedBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                    userWorkspace + narrowWorkspaceOffset), narrowPackedBWorkspaceBytes_);
                narrowWorkspaceOffset += narrowPackedBWorkspaceBytes_;
            }
        }
        mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWorkspace + narrowWorkspaceOffset),
            static_cast<uint64_t>(m_) * OutputStride() * (UseSeparatePartials() ? CeilDiv(k_, singleCoreK_) : 1U) + FP32_BLOCK_ELEMS);
        if (PaddedRowMajorBStride() != 0U) {
            const uint64_t outputWorkspaceBytes = AlignUp64(
                static_cast<uint64_t>(m_) * OutputStride() *
                    (UseSeparatePartials() ? CeilDiv(k_, singleCoreK_) : 1U) * sizeof(int32_t) + FP32_BLOCK_ELEMS * sizeof(int32_t),
                PACKED_WORKSPACE_ALIGN);
            paddedRowMajorBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                userWorkspace + narrowWorkspaceOffset + outputWorkspaceBytes),
                static_cast<uint64_t>(CeilDiv(k_,singleCoreK_))*singleCoreK_*PaddedRowMajorBStride());
        }
        if (TransposedBKSplitBytes() != 0U) {
            const uint64_t outputWorkspaceBytes = AlignUp64(
                static_cast<uint64_t>(m_) * n_ * sizeof(int32_t) + FP32_BLOCK_ELEMS * sizeof(int32_t),
                PACKED_WORKSPACE_ALIGN);
            transposedBKSplitGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                userWorkspace + narrowWorkspaceOffset + outputWorkspaceBytes),
                TransposedBKSplitBytes());
        }
        if constexpr (USE_PACKED_B) {
            const uint64_t outputWorkspaceBytes = AlignUp64(
                static_cast<uint64_t>(m_) * OutputStride() * sizeof(int32_t) + FP32_BLOCK_ELEMS * sizeof(int32_t),
                PACKED_WORKSPACE_ALIGN);
            packedBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                userWorkspace + aPackedWorkspaceBytes_ + outputWorkspaceBytes), packedBWorkspaceBytes_);
        }

        if constexpr (!HAND_PACKED_SPLIT_K) { mm_.SetSubBlockIdx(0); }
        if ASCEND_IS_AIC {
            if constexpr (!FIRST_PARTIAL_INIT && !PACKED_PARTIALS) {
                pipe_->InitBuffer(clearBuf_, CLEAR_BUFFER_BYTES);
            }
        }
        if constexpr (!HAND_PACKED_SPLIT_K) {
        if (PaddedRowMajorBStride() != 0U || PaddedTransposedBN() != 0U) {
            paddedMatmulTiling_ = tilingData->matmulTiling;
            paddedMatmulTiling_.N = OutputStride();
            paddedMatmulTiling_.singleCoreN = OutputStride();
            mm_.Init(&paddedMatmulTiling_, pipe_);
        } else {
            mm_.Init(&(tilingData->matmulTiling), pipe_);
        }
        }

        if ASCEND_IS_AIV {
            if constexpr (MANUAL_PARTIALS) {
                ubNAligned_ = AlignUp(Max(baseN_,singleCoreN_),FP32_BLOCK_ELEMS);
            } else {
            if constexpr (USE_PACKED_A || ONLY_B_PACK) {
                const uint32_t packArenaBytes = UseFusedNzB() ? 184U * 1024U : UseDoubleBufferedWideB() ? 160U * 1024U :
                    (ONLY_B_PACK ? 184U * 1024U : PACK_A_PIPELINE_BUFFER_BYTES);
                pipe_->InitBuffer(packABuf_, packArenaBytes);
            }
            if constexpr (USE_PACKED_B) {
                pipe_->InitBuffer(packBBuf_, PACK_B_BUFFER_BYTES);
            }
            if constexpr (!USE_PACKED_A && !USE_PACKED_B && !PAD_NARROW_TRANS_A_INPUTS) {
                const uint64_t outputBlocks = static_cast<uint64_t>(CeilDiv(m_, singleCoreM_)) *
                    CeilDiv(n_, singleCoreN_);
                if (!UseSeparatePartials() && static_cast<uint64_t>(blockIdx_) >= outputBlocks) {
                    return;
                }
            }
            ubNAligned_ = AlignUp(Max(baseN_, singleCoreN_), FP32_BLOCK_ELEMS);
            if (UseSeparatePartials() && !ONLY_B_PACK && !PACKED_PARTIALS) { pipe_->InitBuffer(partialReduceBuf_, 48U * 1024U); }
            const uint32_t vectorTileElems = UseSeparatePartials() ? 512U : HAND_SINGLE_COLUMN ? 512U :
                (DUAL_AIV_POST ? DUAL_AIV_POST_TILE_ELEMS : ubNAligned_);
            const uint32_t scaleBufferElems = DUAL_AIV_POST ?
                Max(DUAL_AIV_SCALE_BUFFER_ELEMS, ubNAligned_) : ubNAligned_;
            const uint32_t wideRowScaleElems = Max(scaleBufferElems,
                AlignUp(Max(singleCoreM_, baseM_), FP32_BLOCK_ELEMS) +
                    AlignUp(Max(singleCoreN_, baseN_), FP32_BLOCK_ELEMS));
            pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, vectorTileElems * sizeof(int32_t));
            pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, wideRowScaleElems * sizeof(float));
            pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, vectorTileElems * sizeof(bfloat16_t));
            pipe_->InitBuffer(vecFp32Tmp_, vectorTileElems * sizeof(float));
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= usedCoreNum_ || m_ == 0U || n_ == 0U || k_ == 0U ||
            singleCoreM_ == 0U || singleCoreN_ == 0U || singleCoreK_ == 0U ||
            baseM_ == 0U || baseN_ == 0U) {
            return;
        }

        const uint32_t mBlocks = CeilDiv(m_, singleCoreM_);
        const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
        const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
        const uint64_t outputBlocks = static_cast<uint64_t>(mBlocks) * nBlocks;
        const uint64_t totalBlocks = outputBlocks * kBlocks;
        const bool useLocalPackedAProducer = USE_PACKED_A && !USE_PACKED_B &&
            outputBlocks == 1U && kBlocks == usedCoreNum_ && GetTaskRation() == 2;
        const bool useLocalPackedBProducer = !USE_PACKED_A && USE_PACKED_B &&
            outputBlocks == 1U && kBlocks == usedCoreNum_ && GetTaskRation() == 2;
        const bool useLocalPackedProducer = useLocalPackedAProducer || useLocalPackedBProducer;
        constexpr uint32_t WHOLE_ROW_SLOT_BYTES = PACKED_PARTIALS ? 68U * 1024U : PACK_A_BUFFER_BYTES;
        const bool useWholeRowAProducer = HAND_PACKED_SPLIT_K && USE_PACKED_A &&
            !TRANS_X1 && !TRANS_X2 && !UseStagedPack() && PaddedRowMajorBStride() == 0U && outputBlocks == 1U &&
            kBlocks == usedCoreNum_ && GetTaskRation() == 2 && m_ >= 128U &&
            m_ >= 4U * usedCoreNum_ * static_cast<uint32_t>(GetTaskRation()) &&
            static_cast<uint64_t>(kBlocks) * singleCoreK_ <= WHOLE_ROW_SLOT_BYTES &&
            (singleCoreK_ % DATA_COPY_BLOCK_BYTES) == 0U &&
            (PackedAPlaneBytes()-singleCoreK_)/DATA_COPY_BLOCK_BYTES <= 65535U;
        const bool prefetchOriginalB = HAND_PACKED_SPLIT_K && HAND_M_CAP > 128U && USE_PACKED_A &&
            !TRANS_X1 && !TRANS_X2 && !USE_PACKED_B && !ONLY_B_PACK && !UseStagedPack() &&
            PaddedRowMajorBStride() == 0U;
        const bool useLocalNarrowPadProducer = PAD_NARROW_TRANS_A_INPUTS &&
            outputBlocks == 1U && kBlocks == usedCoreNum_ && GetTaskRation() == 2;
        if (static_cast<uint64_t>(blockIdx_) >= totalBlocks) {
            return;
        }

        if ASCEND_IS_AIV {
            if constexpr (ONLY_B_PACK) {
                PackPaddedRowMajorB(true);
                NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
            }
            if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
                if (useLocalNarrowPadProducer) {
                    PackNarrowInputsLocalKSplit();
                    NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
                }
            }
            if constexpr (USE_PACKED_A || USE_PACKED_B) {
                if constexpr (USE_PACKED_A) {
                    if (UseStagedPack()) {
                        PackStagedInputs();
                    } else {
                    if (useWholeRowAProducer) {
                        PackAWholeRows();
                        SyncAll();
                    } else if (useLocalPackedAProducer) {
                        PackALocalKSplit();
                    } else {
                        PackAByKSplit();
                    }
                    if (PaddedRowMajorBStride() != 0U) {
                        PackPaddedRowMajorB(useLocalPackedAProducer);
                    }
                    if (TransposedBKSplitBytes() != 0U) {
                        PackTransposedBKSplit(useLocalPackedAProducer);
                    }
                    }
                }
                if constexpr (USE_PACKED_B) {
                    if (useLocalPackedBProducer) {
                        PackBLocalKSplit();
                    } else {
                        PackBByKSplit();
                    }
                }
                if (UseStagedPack()) {
                    // Every K stage publishes its own ready event.
                } else if (useLocalPackedProducer) {
                    if constexpr (USE_PACKED_A && PIPELINE_LOCAL_PACKED_A) {
                        if (singleCoreK_ > PACK_A_LOCAL_SLOT_K || TransposedBKSplitBytes() != 0U) {
                            NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
                        }
                    } else {
                        NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
                    }
                } else {
                    SyncAll();
                    NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }

        if ASCEND_IS_AIC {
            if constexpr (!FIRST_PARTIAL_INIT && !PACKED_PARTIALS) {
                ClearOutput();
                CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_AIC_FLAG);
                CrossCoreWaitFlag(SYNC_AIC_FLAG);
            }
            if constexpr (USE_PACKED_A || USE_PACKED_B || PAD_NARROW_TRANS_A_INPUTS || ONLY_B_PACK) {
                if (!UseStagedPack() && !ONLY_B_PACK && !prefetchOriginalB) { WaitEvent(EVENT_ID_PACK_A_TO_CUBE); }
            }
            const uint64_t taskIdx = blockIdx_;
            const uint64_t outputBlockIdx = taskIdx % outputBlocks;
            const uint32_t kBlockIdx = static_cast<uint32_t>(taskIdx / outputBlocks);
            const bool reversePackedPartials = (useWholeRowAProducer ||
                (!USE_PACKED_A && !USE_PACKED_B && !PAD_NARROW_TRANS_A_INPUTS && !ONLY_B_PACK)) &&
                UseSeparatePartials() && kBlocks > 1U;
            const uint32_t inputKBlockIdx = reversePackedPartials ? (kBlocks - 1U - kBlockIdx) :
                (TAIL_FIRST_PARTIAL && kBlocks > 1U ? (kBlockIdx + kBlocks - 1U) % kBlocks : kBlockIdx);
            const uint32_t mBlockIdx = static_cast<uint32_t>(outputBlockIdx % mBlocks);
            const uint32_t nBlockIdx = static_cast<uint32_t>(outputBlockIdx / mBlocks);
            const uint32_t mOffset = mBlockIdx * singleCoreM_;
            const uint32_t nOffset = nBlockIdx * singleCoreN_;
            const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
            const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
            StartPartial(mOffset, nOffset, inputKBlockIdx, curM, curN, prefetchOriginalB);
            if constexpr (FIRST_PARTIAL_INIT) {
                if (!UseSeparatePartials()) {
                if (kBlockIdx == 0U) {
                    StorePartial(mOffset, nOffset, 0U);
                }
                CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
                CrossCoreWaitFlag(SYNC_AIC_FLAG);
                if (kBlockIdx != 0U) {
                    StorePartial(mOffset, nOffset, 1U);
                }
                }
            } else {
                StorePartial(mOffset, nOffset, 1U);
            }
            CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
            CrossCoreWaitFlag(SYNC_AIC_FLAG);
            if constexpr (USE_PACKED_A || USE_PACKED_B) {
                NotifyEvent<PIPE_FIX>(EVENT_ID_CUBE_TO_VEC);
            } else if (UseSeparatePartials() || static_cast<uint64_t>(blockIdx_) < outputBlocks) {
                NotifyEvent<PIPE_FIX>(EVENT_ID_CUBE_TO_VEC);
            }
            if constexpr (!HAND_PACKED_SPLIT_K) { mm_.End(); }
        }

        if ASCEND_IS_AIV {
            if (UseSeparatePartials()) {
                if constexpr (!MANUAL_PARTIALS) {
                    WaitEvent(EVENT_ID_CUBE_TO_VEC);
                }
                ReduceAndStoreSeparate();
                return;
            }
            if constexpr (USE_PACKED_A || USE_PACKED_B) {
                WaitEvent(EVENT_ID_CUBE_TO_VEC);
                ScaleAndStorePackedParallel();
                return;
            }
            if (static_cast<uint64_t>(blockIdx_) >= outputBlocks) {
                return;
            }
            WaitEvent(EVENT_ID_CUBE_TO_VEC);
            const uint32_t mBlockIdx = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_) % mBlocks);
            const uint32_t nBlockIdx = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_) / mBlocks);
            const uint32_t mOffset = mBlockIdx * singleCoreM_;
            const uint32_t nOffset = nBlockIdx * singleCoreN_;
            const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
            const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
            if constexpr (DUAL_AIV_POST) {
                const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
                const uint32_t rowsPerSubBlock = CeilDiv(curM, taskRatio);
                const uint32_t localMOffset = static_cast<uint32_t>(GetSubBlockIdx()) * rowsPerSubBlock;
                if (localMOffset < curM) {
                    ScaleAndStoreBatched(mOffset + localMOffset, nOffset,
                        Min(rowsPerSubBlock, curM - localMOffset), curN);
                }
            } else {
                ScaleAndStore(mOffset, nOffset, curM, curN);
            }
        }
    }

private:
    __aicore__ inline uint64_t PackedAPlaneBytes() const
    {
        const uint32_t planeK = UseStagedPack() ? 2U * QBM_SPLIT_PACK_STAGE_K : singleCoreK_;
        const uint64_t bytes = static_cast<uint64_t>(m_) * planeK;
        if constexpr(PACKED_PARTIALS && !STAGED_PACK){return bytes+512U;}
        return bytes;
    }

    template<typename T>
    __aicore__ inline LocalTensor<T> PackAStorage()
    {
        if constexpr (MANUAL_PARTIALS) {
            constexpr uint32_t BYTES = ONLY_B_PACK || PACKED_PARTIALS ? 184U*1024U : 128U*1024U;
            return LocalTensor<T>(TPosition::VECCALC,0U,BYTES/sizeof(T));
        } else { return packABuf_.Get<T>(); }
    }

    __aicore__ inline bool UseDoubleBufferedWideB() const
    {
        if constexpr (HAND_PACKED_SPLIT_K && USE_PACKED_A && !USE_PACKED_B &&
            !TRANS_X1 && !TRANS_X2 && !DUAL_AIV_POST &&
            (!MANUAL_PARTIALS || (PACKED_PARTIALS && STAGED_PACK && HAND_N_CAP>128U))) {
            return PaddedRowMajorBStride() > 128U && PaddedRowMajorBStride() <= 256U;
        }
        return false;
    }

    __aicore__ inline bool UseFusedNzB() const
    {
        return UseDoubleBufferedWideB() && UseStagedPack() && n_%8U==0U;
    }

    __aicore__ inline bool UseSeparatePartials() const
    {
        // Host chooses these keys only for one complete output tile and at
        // most twenty K planes, bounded by the selected reduction scratch.
        return ONLY_B_PACK || DIRECT_PARTIALS || PACKED_PARTIALS;
    }

    __aicore__ inline void ZeroPackedFourPlanes()
    {
        const uint32_t workers = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
        const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t totalElems = 4U * m_ * OutputStride();
        const uint32_t totalBlocks = (totalElems + 7U) / 8U;
        const uint32_t blocksPerWorker = (totalBlocks + workers - 1U) / workers;
        const uint32_t startBlock = worker * blocksPerWorker;
        if (startBlock < totalBlocks) {
            const uint32_t remBlocks = totalBlocks - startBlock;
            const uint32_t myBlocks = blocksPerWorker < remBlocks ? blocksPerWorker : remBlocks;
            constexpr uint32_t ZBUF_ELEMS = 4096U;
            LocalTensor<int32_t> zbuf = PackAStorage<int32_t>();
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Duplicate<int32_t>(zbuf, 0, ZBUF_ELEMS);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            uint32_t doneBlocks = 0U;
            while (doneBlocks < myBlocks) {
                const uint32_t curBlocks = (myBlocks - doneBlocks) < (ZBUF_ELEMS / 8U) ?
                    (myBlocks - doneBlocks) : (ZBUF_ELEMS / 8U);
                DataCopy(mmOutGm_[(startBlock + doneBlocks) * 8U], zbuf, curBlocks * 8U);
                doneBlocks += curBlocks;
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
        SyncAll();
        NotifyEvent<PIPE_MTE3>(5U);
    }

    __aicore__ inline void ReduceAndStoreSeparate()
    {
        constexpr uint32_t TILE = 1024U;
        const uint32_t workers = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
        const uint32_t stride = OutputStride();
        const uint32_t rowUnit = n_ % BF16_BLOCK_ELEMS == 0U ? 1U : 2U;
        const uint32_t targetRows = AlignUp(Max(rowUnit, CeilDiv(m_, workers)), rowUnit);
        const uint32_t splits = CeilDiv(k_, singleCoreK_);
        const uint32_t redSplits = splits;
        constexpr uint32_t SCRATCH_BYTES = ONLY_B_PACK || PACKED_PARTIALS ? 128U * 1024U : 48U * 1024U;
        const uint32_t capacityRows = Min(TILE / stride, SCRATCH_BYTES / sizeof(int32_t) / redSplits / stride);
        const uint32_t safeRows = capacityRows / rowUnit * rowUnit;
        const uint32_t rowsPerTile = Min(8U, Min(safeRows, targetRows));
        const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
        const uint64_t planeElems = static_cast<uint64_t>(m_) * stride;
        LocalTensor<int32_t> storage;
        if constexpr (ONLY_B_PACK || PACKED_PARTIALS) { storage = PackAStorage<int32_t>(); }
        else if constexpr (DIRECT_PARTIALS) {
            storage = LocalTensor<int32_t>(TPosition::VECCALC,0U,48U*1024U/sizeof(int32_t));
        } else { storage = partialReduceBuf_.Get<int32_t>(); }

        if constexpr (MANUAL_PARTIALS) {
            const uint32_t firstRow = worker * rowsPerTile;
            if (firstRow >= m_) {
                WaitEvent(EVENT_ID_CUBE_TO_VEC);
                return;
            }
            const uint32_t tokOff = AlignUp(n_, FP32_BLOCK_ELEMS);
            LocalTensor<float> scales(TPosition::VECCALC, SCRATCH_BYTES, tokOff + 32U);
            LocalTensor<float> preBroad(TPosition::VECCALC, SCRATCH_BYTES + 2048U, 128U);
            DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0f};
            if (scaleLen_ == 1U) {
                DataCopyExtParams sp{1U, sizeof(float), 0U, 0U, 0U};
                DataCopyPad(scales, scaleGm_, sp, padding);
            } else if (n_ % FP32_BLOCK_ELEMS == 0U) {
                DataCopy(scales, scaleGm_, n_);
            } else {
                DataCopyExtParams sp{1U, static_cast<uint32_t>(n_ * sizeof(float)), 0U, 0U, 0U};
                DataCopyPad(scales, scaleGm_, sp, padding);
            }
            const uint32_t firstRows = Min(rowsPerTile, m_ - firstRow);
            DataCopyExtParams token0{1U, static_cast<uint32_t>(firstRows * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(scales[tokOff], pertokenScaleGm_[firstRow], token0, padding);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const float chScalar = (scaleLen_ == 1U) ? scales.GetValue(0U) : 0.0f;
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            Brcb(preBroad, scales[tokOff], static_cast<uint8_t>(CeilDiv(firstRows, 8U)), {1, 8});
            PipeBarrier<PIPE_V>();

            WaitEvent(EVENT_ID_CUBE_TO_VEC);
            for (uint32_t row = firstRow; row < m_; row += workers * rowsPerTile) {
                const uint32_t rows = Min(rowsPerTile, m_ - row);
                const uint32_t elems = rows * stride;
                DataCopyParams input{static_cast<uint16_t>(redSplits), static_cast<uint16_t>(elems / FP32_BLOCK_ELEMS),
                    static_cast<uint16_t>((planeElems - elems) / FP32_BLOCK_ELEMS), 0U};
                DataCopy(storage, mmOutGm_[static_cast<uint64_t>(row) * stride], input);
                if (row != firstRow) {
                    DataCopyExtParams token{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
                    DataCopyPad(scales[tokOff], pertokenScaleGm_[row], token, padding);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (uint32_t planes = redSplits; planes > 1U;) {
                    const uint32_t upper = (planes + 1U) / 2U;
                    Add(storage, storage, storage[upper * elems], (planes - upper) * elems);
                    PipeBarrier<PIPE_V>();
                    planes = upper;
                }
                auto fp32 = storage[2U * TILE].template ReinterpretCast<float>();
                Cast(fp32, storage, RoundMode::CAST_RINT, elems);
                PipeBarrier<PIPE_V>();
                const uint8_t rowBlocks = static_cast<uint8_t>(stride / FP32_BLOCK_ELEMS);
                if (scaleLen_ == 1U) { Muls(fp32, fp32, chScalar, elems); }
                else {
                    BinaryRepeatParams cp{1, 1, 1, rowBlocks, rowBlocks, 0};
                    for (uint32_t col = 0U; col < n_; col += VECTOR_FP32_ELEMS) {
                        Mul(fp32[col], fp32[col], scales[col], Min(VECTOR_FP32_ELEMS, n_ - col),
                            static_cast<uint8_t>(rows), cp);
                    }
                }
                PipeBarrier<PIPE_V>();
                if (row != firstRow) {
                    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    Brcb(preBroad, scales[tokOff], static_cast<uint8_t>(CeilDiv(rows, 8U)), {1, 8});
                    PipeBarrier<PIPE_V>();
                }
                BinaryRepeatParams tp{1, 1, 0, rowBlocks, rowBlocks, 1};
                for (uint32_t col = 0U; col < n_; col += VECTOR_FP32_ELEMS) {
                    Mul(fp32[col], fp32[col], preBroad, Min(VECTOR_FP32_ELEMS, n_ - col),
                        static_cast<uint8_t>(rows), tp);
                }
                PipeBarrier<PIPE_V>();
                auto result = storage.template ReinterpretCast<bfloat16_t>();
                Cast(result, fp32, RoundMode::CAST_RINT, elems);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                if (stride == n_) { DataCopy(outGm_[static_cast<uint64_t>(row) * n_], result, elems); }
                else {
                    DataCopyExtParams output{static_cast<uint16_t>(rows), static_cast<uint32_t>(n_ * sizeof(bfloat16_t)),
                        (stride - AlignUp(n_, BF16_BLOCK_ELEMS)) / BF16_BLOCK_ELEMS, 0U, 0U};
                    DataCopyPad(outGm_[static_cast<uint64_t>(row) * n_], result, output);
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            return;
        }

        for (uint32_t row = worker * rowsPerTile; row < m_; row += workers * rowsPerTile) {
            const uint32_t rows = Min(rowsPerTile, m_ - row);
            const uint32_t elems = rows * stride;
            LocalTensor<float> scales = vecQueScale_.AllocTensor<float>();
            DataCopyParams input{static_cast<uint16_t>(splits), static_cast<uint16_t>(elems / FP32_BLOCK_ELEMS),
                static_cast<uint16_t>((planeElems - elems) / FP32_BLOCK_ELEMS), 0U};
            DataCopy(storage, mmOutGm_[static_cast<uint64_t>(row) * stride], input);
            if (scaleLen_ != 1U) { DataCopy(scales, scaleGm_, n_); }
            DataCopyExtParams token{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
            DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0f};
            DataCopyPad(scales[n_], pertokenScaleGm_[row], token, padding);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t planes = splits; planes > 1U;) {
                const uint32_t upper = (planes + 1U) / 2U;
                Add(storage, storage, storage[upper * elems], (planes - upper) * elems);
                PipeBarrier<PIPE_V>();
                planes = upper;
            }
            auto fp32 = storage[2U * TILE].template ReinterpretCast<float>();
            Cast(fp32, storage, RoundMode::CAST_RINT, elems);
            PipeBarrier<PIPE_V>();
            const uint8_t rowBlocks = static_cast<uint8_t>(stride / FP32_BLOCK_ELEMS);
            if (scaleLen_ == 1U) { Muls(fp32, fp32, scaleGm_.GetValue(0U), elems); }
            else {
                BinaryRepeatParams cp{1, 1, 1, rowBlocks, rowBlocks, 0};
                for (uint32_t col = 0U; col < n_; col += VECTOR_FP32_ELEMS) {
                    Mul(fp32[col], fp32[col], scales[col], Min(VECTOR_FP32_ELEMS, n_ - col),
                        static_cast<uint8_t>(rows), cp);
                }
            }
            PipeBarrier<PIPE_V>();
            auto broadcast = storage.template ReinterpretCast<float>();
            Brcb(broadcast, scales[n_], static_cast<uint8_t>(CeilDiv(rows, 8U)), {1, 8});
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams tp{1, 1, 0, rowBlocks, rowBlocks, 1};
            for (uint32_t col = 0U; col < n_; col += VECTOR_FP32_ELEMS) {
                Mul(fp32[col], fp32[col], broadcast, Min(VECTOR_FP32_ELEMS, n_ - col),
                    static_cast<uint8_t>(rows), tp);
            }
            PipeBarrier<PIPE_V>();
            auto result = storage.template ReinterpretCast<bfloat16_t>();
            Cast(result, fp32, RoundMode::CAST_RINT, elems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (stride == n_) { DataCopy(outGm_[static_cast<uint64_t>(row) * n_], result, elems); }
            else {
                DataCopyExtParams output{static_cast<uint16_t>(rows), static_cast<uint32_t>(n_ * sizeof(bfloat16_t)),
                    (stride - AlignUp(n_, BF16_BLOCK_ELEMS)) / BF16_BLOCK_ELEMS, 0U, 0U};
                DataCopyPad(outGm_[static_cast<uint64_t>(row) * n_], result, output);
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            vecQueScale_.FreeTensor<float>(scales);
        }
    }

    __aicore__ inline void ClearOutput()
    {
        const uint64_t totalElems = AlignUp64(static_cast<uint64_t>(m_) * OutputStride(), FP32_BLOCK_ELEMS);
        const uint64_t clearElemsPerCore = AlignUp64(
            CeilDiv64(totalElems, usedCoreNum_), FP32_BLOCK_ELEMS);
        uint64_t clearOffset = static_cast<uint64_t>(blockIdx_) * clearElemsPerCore;
        if (clearOffset >= totalElems) {
            return;
        }

        LocalTensor<int32_t> clearLocal = clearBuf_.Get<int32_t>();
        InitConstValue(clearLocal, {1, CLEAR_BUFFER_BLOCKS, 0, 0U});
        uint64_t remainingElems = Min64(clearElemsPerCore, totalElems - clearOffset);
        while (remainingElems > 0U) {
            const uint16_t copyBlocks = static_cast<uint16_t>(Min64(
                CLEAR_BUFFER_BLOCKS, remainingElems / FP32_BLOCK_ELEMS));
            DataCopyParams copyParams{1, copyBlocks, 0, 0};
            DataCopy(mmOutGm_[clearOffset], clearLocal, copyParams);
            const uint64_t copiedElems = static_cast<uint64_t>(copyBlocks) * FP32_BLOCK_ELEMS;
            clearOffset += copiedElems;
            remainingElems -= copiedElems;
        }
    }

    __aicore__ inline void StartPartial(
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t kBlockIdx,
        uint32_t curM,
        uint32_t curN,
        bool prefetchOriginalB)
    {
        const uint32_t kOffset = kBlockIdx * singleCoreK_;
        const uint32_t curK = Min(singleCoreK_, k_ - kOffset);
        if constexpr (HAND_PACKED_SPLIT_K) {
            QuantBatchMatMulV3SplitKMmad<TRANS_X1, TRANS_X2, HAND_M_CAP, HAND_N_CAP,
                HAND_SINGLE_COLUMN> backend;
            auto a = x1Gm_[GetAOffset(globalMOffset, kOffset)];
            auto b = x2Gm_[GetBOffset(globalNOffset, kOffset)];
            uint32_t aStride = TRANS_X1 ? m_ : k_;
            uint32_t bStride = TRANS_X2 ? k_ : n_;
            if constexpr (USE_PACKED_A) {
                a = aPackedGm_[static_cast<uint64_t>(kBlockIdx) * PackedAPlaneBytes() +
                    static_cast<uint64_t>(globalMOffset) * singleCoreK_];
                aStride = singleCoreK_;
                if (UseStagedPack()) { aStride = QBM_SPLIT_PACK_STAGE_K; }
            }
            if constexpr (USE_PACKED_B) {
                const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
                b = packedBGm_[(static_cast<uint64_t>(kBlockIdx) * nBlocks +
                    globalNOffset / singleCoreN_) * PackedBPanelN() * singleCoreK_];
                bStride = singleCoreK_;
            } else if constexpr (TRANS_X2 && !HAND_SINGLE_COLUMN) {
                b = transposedBKSplitGm_[static_cast<uint64_t>(kBlockIdx) * n_ * singleCoreK_ +
                    static_cast<uint64_t>(globalNOffset) * singleCoreK_];
                bStride = singleCoreK_;
            } else if (PaddedRowMajorBStride() != 0U) {
                b = paddedRowMajorBGm_[static_cast<uint64_t>(kOffset) * PaddedRowMajorBStride() + globalNOffset];
                bStride = PaddedRowMajorBStride();
            }
            const bool compactN = UseCompactNStride();
            const uint32_t loadN = PaddedRowMajorBStride() != 0U ? PaddedRowMajorBStride() : curN;
            const uint32_t computeN = compactN ? (n_ <= 16U ? 16U : AlignUp(n_, 32U)) :
                (HAND_SINGLE_COLUMN ? 16U :
                    (PaddedRowMajorBStride() != 0U || PaddedTransposedBN() != 0U ? OutputStride() : curN));
            const bool atomicPacked4 = false;
            const uint32_t outPlaneIdx = kBlockIdx;
            backend.Compute(a, b,
                mmOutGm_[(UseSeparatePartials() ? static_cast<uint64_t>(outPlaneIdx) * m_ * OutputStride() : 0U) +
                    static_cast<uint64_t>(globalMOffset) * OutputStride() + globalNOffset],
                curM, computeN,
                curK, aStride, bStride, OutputStride(), FIRST_PARTIAL_INIT && !UseSeparatePartials(), UseStagedPack(),
                USE_PACKED_B || PaddedRowMajorBStride() != 0U, atomicPacked4 || !UseSeparatePartials(), ONLY_B_PACK,
                compactN ? loadN : 0U, compactN ? OutputStride() : 0U, UseFusedNzB(), prefetchOriginalB,
                atomicPacked4);
        } else {
        const uint32_t orgKa = TRANS_X1 ? curK : k_;
        const uint32_t orgKb = USE_PACKED_B || TransposedBKSplitBytes() != 0U ?
            singleCoreK_ : (TRANS_X2 ? k_ : curK);
        const uint32_t orgM = PAD_NARROW_TRANS_A_INPUTS && m_ == DATA_COPY_BLOCK_BYTES ?
            NARROW_PAD_ROW_BYTES : m_;
        const uint32_t orgN = PAD_NARROW_TRANS_A_INPUTS && n_ == DATA_COPY_BLOCK_BYTES ?
            NARROW_PAD_ROW_BYTES : n_;
        if constexpr (USE_PACKED_A) {
            mm_.SetOrgShape(m_, PaddedRowMajorBStride() != 0U ? PaddedRowMajorBStride() : n_,
                singleCoreK_, orgKb, OutputStride());
        } else {
            mm_.SetOrgShape(orgM, PaddedTransposedBN() != 0U ? PaddedTransposedBN() : orgN,
                orgKa, orgKb, OutputStride());
        }
        mm_.SetSingleShape(curM, PaddedRowMajorBStride() != 0U || PaddedTransposedBN() != 0U ?
            OutputStride() : curN, curK);
        if constexpr (USE_PACKED_A) {
            const uint64_t aOffset = static_cast<uint64_t>(kBlockIdx) * PackedAPlaneBytes() +
                static_cast<uint64_t>(globalMOffset) * singleCoreK_;
            mm_.SetTensorA(aPackedGm_[aOffset], false);
        } else if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
            if (m_ == DATA_COPY_BLOCK_BYTES) {
                const uint64_t aOffset = static_cast<uint64_t>(kBlockIdx) * singleCoreK_ *
                    NARROW_PAD_ROW_BYTES + globalMOffset;
                mm_.SetTensorA(narrowPackedAGm_[aOffset], TRANS_X1);
            } else {
                mm_.SetTensorA(x1Gm_[GetAOffset(globalMOffset, kOffset)], TRANS_X1);
            }
        } else {
            mm_.SetTensorA(x1Gm_[GetAOffset(globalMOffset, kOffset)], TRANS_X1);
        }
        if (TransposedBKSplitBytes() != 0U) {
            const uint64_t bOffset = static_cast<uint64_t>(kBlockIdx) * n_ * singleCoreK_ +
                static_cast<uint64_t>(globalNOffset) * singleCoreK_;
            mm_.SetTensorB(transposedBKSplitGm_[bOffset], true);
        } else if (PaddedRowMajorBStride() != 0U) {
            mm_.SetTensorB(paddedRowMajorBGm_[static_cast<uint64_t>(kOffset) *
                PaddedRowMajorBStride() + globalNOffset], false);
        } else if constexpr (USE_PACKED_B) {
            const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
            const uint32_t nBlockIdx = globalNOffset / singleCoreN_;
            const uint64_t packedBOffset =
                (static_cast<uint64_t>(kBlockIdx) * nBlocks + nBlockIdx) * PackedBPanelN() * singleCoreK_;
            mm_.SetTensorB(packedBGm_[packedBOffset], TRANS_X2);
        } else if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
            if (n_ == DATA_COPY_BLOCK_BYTES) {
                const uint64_t bOffset = static_cast<uint64_t>(kBlockIdx) * singleCoreK_ *
                    NARROW_PAD_ROW_BYTES + globalNOffset;
                mm_.SetTensorB(narrowPackedBGm_[bOffset], TRANS_X2);
            } else {
                mm_.SetTensorB(x2Gm_[GetBOffset(globalNOffset, kOffset)], TRANS_X2);
            }
        } else {
            mm_.SetTensorB(x2Gm_[GetBOffset(globalNOffset, kOffset)], TRANS_X2);
        }
        SetAtomicNone();
        mm_.Iterate();
        }
    }

    __aicore__ inline void StorePartial(
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint8_t enAtomic)
    {
        if constexpr (HAND_PACKED_SPLIT_K && FIRST_PARTIAL_INIT) {
            QuantBatchMatMulV3SplitKMmad<TRANS_X1, TRANS_X2, HAND_M_CAP, HAND_N_CAP> backend;
            backend.Store(mmOutGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
                Min(singleCoreM_, m_ - globalMOffset), Min(singleCoreN_, n_ - globalNOffset),
                n_, enAtomic != 0U);
        } else if constexpr (!HAND_PACKED_SPLIT_K) {
        const uint64_t outputOffset = static_cast<uint64_t>(globalMOffset) * OutputStride() + globalNOffset;
        mm_.GetTensorC(mmOutGm_[outputOffset], enAtomic);
        SetAtomicNone();
        }
    }

    __aicore__ inline void PackNarrowInputsLocalKSplit()
    {
        if (m_ == DATA_COPY_BLOCK_BYTES) {
            PackNarrowInputLocalKSplit(true);
        }
        if (n_ == DATA_COPY_BLOCK_BYTES) {
            PackNarrowInputLocalKSplit(false);
        }
    }

    __aicore__ inline void PackNarrowInputLocalKSplit(bool packA)
    {
        const uint32_t sourceRowBytes = packA ? m_ : n_;
        const uint32_t kBlockIdx = blockIdx_;
        const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
        const uint32_t curK = Min(singleCoreK_, k_ - kBlockOffset);
        const uint32_t tileCount = CeilDiv(curK, NARROW_PACK_ROWS_PER_TILE);
        const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
        LocalTensor<int8_t> packLocals[2] = {
            vecQueSrc_.AllocTensor<int8_t>(), vecFp32Tmp_.Get<int8_t>()};
        bool slotUsed[2] = {false, false};
        uint32_t localLoop = 0U;
        for (uint32_t tileIdx = subBlockIdx_; tileIdx < tileCount;
            tileIdx += taskRatio, ++localLoop) {
            const uint32_t slot = localLoop & 1U;
            const event_t slotEvent = static_cast<event_t>(slot);
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
            }
            const uint32_t localRowOffset = tileIdx * NARROW_PACK_ROWS_PER_TILE;
            const uint32_t curRows = Min(NARROW_PACK_ROWS_PER_TILE, curK - localRowOffset);
            const uint64_t globalRowOffset = static_cast<uint64_t>(kBlockOffset) + localRowOffset;
            auto packLocalUint16 = packLocals[slot].template ReinterpretCast<uint16_t>();
            InitConstValueParams<uint16_t> zeroParams{
                1U, static_cast<uint16_t>(curRows * NARROW_PAD_ROW_BYTES / DATA_COPY_BLOCK_BYTES),
                0U, 0U};
            InitConstValue(packLocalUint16, zeroParams);
            DataCopyParams copyInParams{
                static_cast<uint16_t>(curRows), 1U, 0U, 1U};
            if (packA) {
                DataCopy(packLocals[slot], x1Gm_[globalRowOffset * sourceRowBytes], copyInParams);
            } else {
                DataCopy(packLocals[slot], x2Gm_[globalRowOffset * sourceRowBytes], copyInParams);
            }
            SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
            WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
            const uint64_t panelOffset = static_cast<uint64_t>(kBlockIdx) * singleCoreK_ *
                NARROW_PAD_ROW_BYTES;
            const uint64_t dstOffset = panelOffset +
                static_cast<uint64_t>(localRowOffset) * NARROW_PAD_ROW_BYTES;
            DataCopyExtParams copyOutParams{
                static_cast<uint16_t>(curRows), NARROW_PAD_ROW_BYTES, 0U, 0U, 0U};
            if (packA) {
                DataCopyPad(narrowPackedAGm_[dstOffset], packLocals[slot], copyOutParams);
            } else {
                DataCopyPad(narrowPackedBGm_[dstOffset], packLocals[slot], copyOutParams);
            }
            SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
            slotUsed[slot] = true;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
            }
        }
        vecQueSrc_.FreeTensor<int8_t>(packLocals[0]);
    }

    __aicore__ inline void BuildPaddedBOffsets()
    {
        if(UseFusedNzB()){return;}
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        constexpr uint32_t SLOT_BYTES = 32U * 1024U;
        auto offsets = PackAStorage<int32_t>();
        const uint32_t words = SLOT_BYTES / sizeof(uint32_t);
        const uint32_t wordsPerRow = paddedRowMajorBStride_ / sizeof(uint32_t);
        const uint32_t validWords = n_ / sizeof(uint32_t);
        for (uint32_t i = 0U; i < wordsPerRow; ++i) {
            offsets.SetValue(i, static_cast<int32_t>(Min(i, validWords - 1U) * sizeof(uint32_t)));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        // Each doubling appends complete row groups. This uses logarithmically
        // many vector commands while preserving every original gather index.
        for (uint32_t populated = wordsPerRow; populated < words; populated *= 2U) {
            Adds(offsets[populated], offsets,
                static_cast<int32_t>((populated / wordsPerRow) * n_), populated);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackWideBNz(bool localKSplit,uint32_t innerOffset,uint32_t innerRows)
    {
        const uint32_t ROWS=paddedRowMajorBStride_<256U?256U:128U;
        const uint32_t GROUP_ROWS=ROWS/16U;
        const uint32_t firstRow=(localKSplit?blockIdx_*singleCoreK_:0U)+innerOffset;
        const uint32_t firstPackedRow=blockIdx_*singleCoreK_+
            ((innerOffset/QBM_SPLIT_PACK_STAGE_K)&1U)*QBM_SPLIT_PACK_STAGE_K;
        const uint32_t rowCount=innerRows!=0U?innerRows:Min(singleCoreK_,k_-firstRow);
        const uint32_t worker=localKSplit?subBlockIdx_:static_cast<uint32_t>(GetBlockIdx());
        const uint32_t workers=localKSplit?static_cast<uint32_t>(GetTaskRation()):
            usedCoreNum_*static_cast<uint32_t>(GetTaskRation());
        const uint32_t tiles=CeilDiv(rowCount,ROWS);
        const uint32_t localTiles=worker<tiles?CeilDiv(tiles-worker,workers):0U;
        const uint32_t width=n_/2U,transCols=width*GROUP_ROWS;
        auto storage=PackAStorage<int8_t>();
        auto transposed=storage[128U*1024U];
        uint64_t srcList[16],dstList[16];
        if(localTiles!=0U){
            DataCopyExtParams cp{1U,Min(ROWS,rowCount-worker*ROWS)*n_,0U,0U,0U};
            DataCopyPadExtParams<int8_t> pad{false,0U,0U,0};
            DataCopyPad(storage,x2Gm_[static_cast<uint64_t>(firstRow+worker*ROWS)*n_],cp,pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        for(uint32_t iteration=0U;iteration<localTiles;++iteration){
            const uint32_t slot=iteration&1U,row=(worker+iteration*workers)*ROWS;
            const event_t ev=static_cast<event_t>(slot);
            auto bank=storage[slot*64U*1024U];
            if(iteration+1U<localTiles){
                const uint32_t next=slot^1U,nextRow=(worker+(iteration+1U)*workers)*ROWS;
                const event_t nextEv=static_cast<event_t>(next);
                if(iteration!=0U){WaitFlag<HardEvent::MTE3_MTE2>(nextEv);}
                DataCopyExtParams cp{1U,Min(ROWS,rowCount-nextRow)*n_,0U,0U,0U};
                DataCopyPadExtParams<int8_t> pad{false,0U,0U,0};
                DataCopyPad(storage[next*64U*1024U],x2Gm_[static_cast<uint64_t>(firstRow+nextRow)*n_],cp,pad);
                SetFlag<HardEvent::MTE2_V>(nextEv);
            }
            WaitFlag<HardEvent::MTE2_V>(ev);
            for(uint32_t j=0U;j<16U;++j){
                srcList[j]=(uint64_t)bank.GetPhyAddr()+j*transCols*2U;
                dstList[j]=(uint64_t)transposed.GetPhyAddr()+j*32U;
            }
            TransDataTo5HDParams first{false,false,static_cast<uint8_t>(transCols/16U),16U,1U};
            TransDataTo5HD<uint16_t>(dstList,srcList,first);
            PipeBarrier<PIPE_V>();
            // Raw input is dead. Reuse its bank for NZ output, with a 32B
            // gap between groups; one MTE3 transfer removes the gaps.
            for(uint32_t col=0U;col<CeilDiv(width,16U);++col){
                for(uint32_t j=0U;j<16U;++j){
                    srcList[j]=(uint64_t)transposed.GetPhyAddr()+(col*256U+j*16U)*2U;
                    dstList[j]=(uint64_t)bank.GetPhyAddr()+col*(ROWS+16U)*32U+j*(GROUP_ROWS+1U)*32U;
                }
                TransDataTo5HDParams second{false,false,static_cast<uint8_t>(GROUP_ROWS),1U,
                    static_cast<uint16_t>(width)};
                TransDataTo5HD<uint16_t>(dstList,srcList,second);
            }
            SetFlag<HardEvent::V_MTE3>(ev);WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopyParams cp{static_cast<uint16_t>(paddedRowMajorBStride_/32U*16U),
                static_cast<uint16_t>(GROUP_ROWS),1U,0U};
            DataCopy(paddedRowMajorBGm_[static_cast<uint64_t>(firstPackedRow+row)*paddedRowMajorBStride_],bank,cp);
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
        for(uint32_t slot=0U;slot<Min(2U,localTiles);++slot){
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        }
    }

    __aicore__ inline void PackWideBDoubleBuffered(bool localKSplit,
        uint32_t innerOffset, uint32_t innerRows, bool singleProducer = false)
    {
        constexpr uint32_t SLOT_BYTES=32U*1024U;
        const uint32_t firstRow=(localKSplit?blockIdx_*singleCoreK_:0U)+innerOffset;
        const uint32_t firstPackedRow=UseStagedPack()?blockIdx_*singleCoreK_+
            ((innerOffset/QBM_SPLIT_PACK_STAGE_K)&1U)*QBM_SPLIT_PACK_STAGE_K:firstRow;
        const uint32_t rowCount=innerRows!=0U?innerRows:
            (localKSplit?Min(singleCoreK_,k_-firstRow):k_);
        const uint32_t worker=singleProducer?0U:(localKSplit?subBlockIdx_:static_cast<uint32_t>(GetBlockIdx()));
        const uint32_t workers=singleProducer?1U:(localKSplit?static_cast<uint32_t>(GetTaskRation()):
            usedCoreNum_*static_cast<uint32_t>(GetTaskRation()));
        const uint32_t rowsPerTile=SLOT_BYTES/paddedRowMajorBStride_;
        const uint32_t tiles=CeilDiv(rowCount,rowsPerTile);
        const uint32_t localTiles=worker<tiles?CeilDiv(tiles-worker,workers):0U;
        auto storage=PackAStorage<int8_t>();
        auto offsets=storage.template ReinterpretCast<uint32_t>();
        for(uint32_t slot=0U;slot<Min(2U,localTiles);++slot){
            const uint32_t row=(worker+slot*workers)*rowsPerTile;
            const uint32_t rows=Min(rowsPerTile,rowCount-row);
            auto source=storage[SLOT_BYTES+slot*2U*SLOT_BYTES];
            DataCopyExtParams input{1U,rows*n_,0U,0U,0U};
            DataCopyPadExtParams<int8_t> padding{false,0U,0U,0};
            DataCopyPad(source,x2Gm_[static_cast<uint64_t>(firstRow+row)*n_],input,padding);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
        }
        for(uint32_t iteration=0U;iteration<localTiles;++iteration){
            const uint32_t slot=iteration&1U;
            const event_t event=static_cast<event_t>(slot);
            const uint32_t row=(worker+iteration*workers)*rowsPerTile;
            const uint32_t rows=Min(rowsPerTile,rowCount-row);
            auto source=storage[SLOT_BYTES+slot*2U*SLOT_BYTES];
            auto buffer=storage[2U*SLOT_BYTES+slot*2U*SLOT_BYTES];
            WaitFlag<HardEvent::MTE2_V>(event);
            if(iteration>=2U){WaitFlag<HardEvent::MTE3_V>(event);}
            const uint32_t activeWords=rows*paddedRowMajorBStride_/sizeof(uint32_t);
            Gather(buffer.template ReinterpretCast<uint32_t>(),source.template ReinterpretCast<uint32_t>(),
                offsets,0U,activeWords);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(event);WaitFlag<HardEvent::V_MTE3>(event);
            DataCopyParams output{1U,static_cast<uint16_t>(rows*paddedRowMajorBStride_/32U),0U,0U};
            DataCopy(paddedRowMajorBGm_[static_cast<uint64_t>(firstPackedRow+row)*paddedRowMajorBStride_],
                buffer,output);
            SetFlag<HardEvent::MTE3_V>(event);
            if(iteration+2U<localTiles){
                SetFlag<HardEvent::V_MTE2>(event);WaitFlag<HardEvent::V_MTE2>(event);
                const uint32_t nextRow=(worker+(iteration+2U)*workers)*rowsPerTile;
                const uint32_t nextRows=Min(rowsPerTile,rowCount-nextRow);
                DataCopyExtParams input{1U,nextRows*n_,0U,0U,0U};
                DataCopyPadExtParams<int8_t> padding{false,0U,0U,0};
                DataCopyPad(source,x2Gm_[static_cast<uint64_t>(firstRow+nextRow)*n_],input,padding);
                SetFlag<HardEvent::MTE2_V>(event);
            }
        }
        for(uint32_t slot=0U;slot<Min(2U,localTiles);++slot){
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
        }
        // The following A stage writes this arena on MTE2.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID6);WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
    }

    __aicore__ inline void PackPaddedRowMajorB(bool localKSplit,
        uint32_t innerOffset = 0U, uint32_t innerRows = 0U, bool reuseIndices = false,
        bool singleProducer = false)
    {
        if (!reuseIndices) { BuildPaddedBOffsets(); }
        if(UseFusedNzB()){PackWideBNz(localKSplit,innerOffset,innerRows);return;}
        if(ONLY_B_PACK || UseDoubleBufferedWideB()){
            PackWideBDoubleBuffered(localKSplit,innerOffset,innerRows,singleProducer);return;
        }
        const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
        const uint32_t firstRow = (localKSplit ? blockIdx_ * singleCoreK_ : 0U) + innerOffset;
        const uint32_t firstPackedRow = UseStagedPack() ? blockIdx_ * singleCoreK_ +
            ((innerOffset / QBM_SPLIT_PACK_STAGE_K) & 1U) * QBM_SPLIT_PACK_STAGE_K : firstRow;
        const uint32_t rowCount = innerRows != 0U ? innerRows :
            (localKSplit ? Min(singleCoreK_, k_ - firstRow) : k_);
        const uint32_t worker = singleProducer ? 0U :
            (localKSplit ? subBlockIdx_ : static_cast<uint32_t>(GetBlockIdx()));
        const uint32_t workers = singleProducer ? 1U : (localKSplit ? ratio : usedCoreNum_ * ratio);
        const uint32_t SLOT_BYTES = ONLY_B_PACK ?
            (paddedRowMajorBStride_ <= 64U ? 64U * 1024U : 56U * 1024U) : 32U * 1024U;
        const uint32_t rowsPerTile = ONLY_B_PACK ?
            Min(SLOT_BYTES / paddedRowMajorBStride_, AlignUp(CeilDiv(rowCount, workers), 32U)) :
            SLOT_BYTES / paddedRowMajorBStride_;
        LocalTensor<int8_t> storage = PackAStorage<int8_t>();
        auto offsets = storage.template ReinterpretCast<int32_t>();
        uint32_t iteration = 0U;
        for (uint32_t tile = worker; tile < CeilDiv(rowCount, rowsPerTile);
            tile += workers, ++iteration) {
            const uint32_t slot = iteration & 1U;
            const event_t event = static_cast<event_t>(slot);
            const uint32_t row = tile * rowsPerTile;
            const uint32_t rows = Min(rowsPerTile, rowCount - row);
            auto source = storage[ONLY_B_PACK ? 64U * 1024U : SLOT_BYTES];
            auto buffer = storage[ONLY_B_PACK ? 120U * 1024U : 2U * SLOT_BYTES];
            DataCopyExtParams input{1U, rows * n_, 0U, 0U, 0U};
            DataCopyPadExtParams<int8_t> padding{false, 0U, 0U, 0};
            DataCopyPad(source, x2Gm_[static_cast<uint64_t>(firstRow + row) * n_], input, padding);
            SetFlag<HardEvent::MTE2_V>(event);
            WaitFlag<HardEvent::MTE2_V>(event);
            const uint32_t activeWords = rows * paddedRowMajorBStride_ / sizeof(uint32_t);
            // Padding lanes duplicate the last valid word of their own row;
            // the original logical-N tail discards them after MMAD.
            for (uint32_t word = 0U; word < activeWords; word += 8192U) {
                Gather(buffer.template ReinterpretCast<uint32_t>()[word], source.template ReinterpretCast<uint32_t>(),
                    offsets.template ReinterpretCast<uint32_t>()[word], 0U, Min(8192U, activeWords - word));
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(event);
            WaitFlag<HardEvent::V_MTE3>(event);
            DataCopyParams output{1U,
                static_cast<uint16_t>(rows * paddedRowMajorBStride_ / DATA_COPY_BLOCK_BYTES), 0U, 0U};
            DataCopy(paddedRowMajorBGm_[static_cast<uint64_t>(firstPackedRow + row) * paddedRowMajorBStride_],
                buffer, output);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            WaitFlag<HardEvent::MTE3_MTE2>(event);
        }
    }

    __aicore__ inline void PackStagedInputs()
    {
        if constexpr(PACKED_PARTIALS && STAGED_PACK && HAND_N_CAP<=128U){
            PackStagedSeparateRoles();
            return;
        }
        constexpr uint32_t STAGE_K = QBM_SPLIT_PACK_STAGE_K;
        constexpr uint32_t SLOT_BYTES = 64U * 1024U;
        const uint32_t firstK = blockIdx_ * singleCoreK_;
        const uint32_t blockK = Min(singleCoreK_, k_ - firstK);
        const uint32_t stages = CeilDiv(blockK, STAGE_K);
        const bool padB = PaddedRowMajorBStride() != 0U;
        if (padB) { BuildPaddedBOffsets(); }
        LocalTensor<int8_t> storage = PackAStorage<int8_t>();
        // B's index table owns [0,32KiB) for the whole producer stream.
        // A and B data reuse the remaining UB only after the previous DMA drains.
        auto aLocal = storage[padB ? 32U * 1024U : 0U];
        for (uint32_t stage = 0U; stage < stages; ++stage) {
            if (stage >= 2U) { WaitEvent(static_cast<uint16_t>(6U + (stage & 1U))); }
            const uint32_t innerK = stage * STAGE_K;
            const uint32_t stageK = Min(STAGE_K, blockK - innerK);
            const uint32_t rowsPerCopy = Max(16U,
                (SLOT_BYTES / AlignUp(stageK, DATA_COPY_BLOCK_BYTES) / 16U) * 16U);
            const uint32_t rowsPerAiv = CeilDiv(m_, 2U);
            const uint32_t firstM = subBlockIdx_ * rowsPerAiv;
            const uint32_t localM = firstM < m_ ? Min(rowsPerAiv, m_ - firstM) : 0U;
            for (uint32_t row = 0U; row < localM; row += rowsPerCopy) {
                CopyAStageToRing(aLocal, firstM + row, innerK,
                    Min(rowsPerCopy, localM - row), stageK);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            if (padB) { PackPaddedRowMajorB(true, innerK, stageK, true); }
            NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(8U + (stage & 1U)));
        }
        const uint32_t firstDrain = stages > 2U ? stages - 2U : 0U;
        for (uint32_t stage = firstDrain; stage < stages; ++stage) {
            WaitEvent(static_cast<uint16_t>(6U + (stage & 1U)));
        }
    }

    __aicore__ inline void PackStagedSeparateRoles()
    {
        static_assert(PACKED_PARTIALS && STAGED_PACK && HAND_N_CAP<=128U,
            "separate roles only for paired narrow packed planes");
        constexpr uint32_t STAGE_K=QBM_SPLIT_PACK_STAGE_K;
        const uint32_t firstK=blockIdx_*singleCoreK_;
        const uint32_t blockK=Min(singleCoreK_,k_-firstK),stages=CeilDiv(blockK,STAGE_K);
        const bool padB=PaddedRowMajorBStride()!=0U;
        const uint32_t rowsPerAiv=CeilDiv(m_,2U);
        const uint32_t rowBegin=subBlockIdx_*rowsPerAiv;
        const uint32_t rowEnd=rowBegin<m_?Min(m_,rowBegin+rowsPerAiv):m_;
        const uint32_t aBase=padB?32U*1024U:0U;
        const uint32_t aSlotBytes=padB?72U*1024U:92U*1024U;
        if(padB){BuildPaddedBOffsets();}
        for(uint32_t stage=0U;stage<stages;++stage){
            if(stage>=2U){WaitEvent(static_cast<uint16_t>(6U+(stage&1U)));}
            const uint32_t innerK=stage*STAGE_K,stageK=Min(STAGE_K,blockK-innerK);
            if(rowBegin<rowEnd){
                const uint32_t rowsPerCopy=Max(1U,aSlotBytes/AlignUp(stageK,DATA_COPY_BLOCK_BYTES));
                bool used[2]={false,false};
                uint32_t it=0U;
                for(uint32_t row=rowBegin;row<rowEnd;row+=rowsPerCopy,++it){
                    const uint32_t slot=it&1U;
                    const event_t ev=static_cast<event_t>(slot);
                    if(used[slot]){WaitFlag<HardEvent::MTE3_MTE2>(ev);}
                    LocalTensor<int8_t> aBuf(TPosition::VECCALC,aBase+slot*aSlotBytes,aSlotBytes);
                    CopyAStageToRing(aBuf,row,innerK,Min(rowsPerCopy,rowEnd-row),stageK,ev);
                    used[slot]=true;
                }
                for(uint32_t slot=0U;slot<2U;++slot){
                    if(used[slot]){WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));}
                }
            }
            if(padB){
                PackWideBDoubleBuffered(true,innerK,stageK,false);
            }
            // MIX1:2 mode2 ready waits for both producers.
            NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(8U+(stage&1U)));
        }
        const uint32_t firstDrain=stages>2U?stages-2U:0U;
        for(uint32_t stage=firstDrain;stage<stages;++stage){
            WaitEvent(static_cast<uint16_t>(6U+(stage&1U)));
        }
    }

    __aicore__ inline void CopyAStageToRing(LocalTensor<int8_t>& local,
        uint32_t row, uint32_t innerK, uint32_t rows, uint32_t stageK,
        event_t ev = EVENT_ID0)
    {
        const uint32_t globalK = blockIdx_ * singleCoreK_ + innerK;
        const uint32_t upStageK = AlignUp(stageK, DATA_COPY_BLOCK_BYTES);
        const uint32_t rightPad = upStageK - stageK;
        DataCopyExtParams input{static_cast<uint16_t>(rows), stageK, k_ - stageK, 0U, 0U};
        DataCopyPadExtParams<int8_t> padding{rightPad != 0U, 0U, static_cast<uint8_t>(rightPad), 0};
        DataCopyPad(local, x1Gm_[static_cast<uint64_t>(row) * k_ + globalK], input, padding);
        SetFlag<HardEvent::MTE2_MTE3>(ev);
        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        const uint64_t destination = static_cast<uint64_t>(blockIdx_) * PackedAPlaneBytes() +
            static_cast<uint64_t>((innerK / QBM_SPLIT_PACK_STAGE_K) & 1U) * m_ * QBM_SPLIT_PACK_STAGE_K +
            static_cast<uint64_t>(row) * QBM_SPLIT_PACK_STAGE_K;
        if (upStageK == QBM_SPLIT_PACK_STAGE_K) {
            DataCopyParams output{1U, static_cast<uint16_t>(rows * QBM_SPLIT_PACK_STAGE_K / DATA_COPY_BLOCK_BYTES),
                0U, 0U};
            DataCopy(aPackedGm_[destination], local, output);
        } else {
            DataCopyParams output{static_cast<uint16_t>(rows),
                static_cast<uint16_t>(upStageK / DATA_COPY_BLOCK_BYTES), 0U,
                static_cast<uint16_t>((QBM_SPLIT_PACK_STAGE_K - upStageK) / DATA_COPY_BLOCK_BYTES)};
            DataCopy(aPackedGm_[destination], local, output);
        }
        SetFlag<HardEvent::MTE3_MTE2>(ev);
    }

    __aicore__ inline void PackTransposedBKSplit(bool localKSplit)
    {
        const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
        const uint32_t worker = localKSplit ? subBlockIdx_ : static_cast<uint32_t>(GetBlockIdx());
        const uint32_t workers = localKSplit ? taskRatio : usedCoreNum_ * taskRatio;
        if (workers == 0U) {
            return;
        }
        const uint32_t nTiles = CeilDiv(n_, PACK_A_BASE_M);
        const uint32_t kTiles = CeilDiv(singleCoreK_, PACK_A_BASE_K);
        const uint64_t tilesPerSplit = static_cast<uint64_t>(nTiles) * kTiles;
        const uint64_t totalTiles = tilesPerSplit * (localKSplit ? 1U : CeilDiv(k_, singleCoreK_));
        LocalTensor<int8_t> storage = PackAStorage<int8_t>();
        LocalTensor<int8_t> slots[2] = {storage, storage[PACK_A_BUFFER_BYTES]};
        bool slotUsed[2] = {false, false};
        uint32_t iteration = 0U;
        for (uint64_t tile = worker; tile < totalTiles; tile += workers, ++iteration) {
            const uint32_t kBlockIdx = localKSplit ? blockIdx_ : static_cast<uint32_t>(tile / tilesPerSplit);
            const uint64_t innerTile = tile % tilesPerSplit;
            const uint32_t nOffset = static_cast<uint32_t>(innerTile / kTiles) * PACK_A_BASE_M;
            const uint32_t kInnerOffset = static_cast<uint32_t>(innerTile % kTiles) * PACK_A_BASE_K;
            const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
            if (kBlockOffset + kInnerOffset >= k_) {
                continue;
            }
            const uint32_t realN = Min(PACK_A_BASE_M, n_ - nOffset);
            const uint32_t realK = Min(PACK_A_BASE_K, Min(singleCoreK_, k_ - kBlockOffset) - kInnerOffset);
            const uint32_t slot = iteration & 1U;
            const event_t event = static_cast<event_t>(slot);
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(event);
            }
            DataCopyExtParams input{static_cast<uint16_t>(realN), realK, k_ - realK, 0U, 0U};
            DataCopyPadExtParams<int8_t> padding{false, 0U, 0U, 0};
            DataCopyPad(slots[slot], x2Gm_[static_cast<uint64_t>(nOffset) * k_ +
                kBlockOffset + kInnerOffset], input, padding);
            SetFlag<HardEvent::MTE2_MTE3>(event);
            WaitFlag<HardEvent::MTE2_MTE3>(event);
            const uint64_t destination = static_cast<uint64_t>(kBlockIdx) * n_ * singleCoreK_ +
                static_cast<uint64_t>(nOffset) * singleCoreK_ + kInnerOffset;
            DataCopyExtParams output{static_cast<uint16_t>(realN), realK, 0U, singleCoreK_ - realK, 0U};
            DataCopyPad(transposedBKSplitGm_[destination], slots[slot], output);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            slotUsed[slot] = true;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
            }
        }
    }

    __aicore__ inline void PackAByKSplit()
    {
        const uint32_t vectorCoreNum = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
        if (vectorCoreNum == 0U) {
            return;
        }
        const uint64_t mTileNum = CeilDiv(m_, PACK_A_BASE_M);
        const uint64_t kBlockNum = CeilDiv(k_, singleCoreK_);
        const uint64_t kTileNumPerBlock = CeilDiv(singleCoreK_, PACK_A_BASE_K);
        const uint64_t tilesPerM = kBlockNum * kTileNumPerBlock;
        const uint64_t totalTiles = mTileNum * tilesPerM;
        const uint64_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
        LocalTensor<int8_t> packedBuffer = PackAStorage<int8_t>();
        LocalTensor<int8_t> packedLocals[2] = {
            packedBuffer, packedBuffer[PACK_A_BUFFER_BYTES]};
        bool slotUsed[2] = {false, false};
        uint32_t localTileIdx = 0U;
        for (uint64_t tileIndex = rawBlockIdx; tileIndex < totalTiles; tileIndex += vectorCoreNum) {
            const uint32_t slot = localTileIdx & 1U;
            const event_t slotEvent = static_cast<event_t>(slot);
            const uint32_t mTileIdx = static_cast<uint32_t>(tileIndex / tilesPerM);
            const uint64_t kTileLinearIdx = tileIndex % tilesPerM;
            const uint32_t kBlockIdx = static_cast<uint32_t>(kTileLinearIdx / kTileNumPerBlock);
            const uint32_t kTileIdx = static_cast<uint32_t>(kTileLinearIdx % kTileNumPerBlock);
            const uint32_t mOffset = mTileIdx * PACK_A_BASE_M;
            const uint32_t kInnerOffset = kTileIdx * PACK_A_BASE_K;
            const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
            if (mOffset >= m_ || kBlockOffset + kInnerOffset >= k_) {
                continue;
            }
            const uint32_t realM = Min(PACK_A_BASE_M, m_ - mOffset);
            const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
            if (kInnerOffset >= curBlockK) {
                continue;
            }
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
            }
            const uint32_t realK = Min(PACK_A_BASE_K, curBlockK - kInnerOffset);
            CopyATileToPacked(packedLocals[slot], slotEvent, mOffset, kBlockIdx, kInnerOffset, realM, realK);
            slotUsed[slot] = true;
            ++localTileIdx;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
            }
        }
    }

    __aicore__ inline void PackAWholeRows()
    {
        constexpr uint32_t WHOLE_ROW_SLOT_BYTES = PACKED_PARTIALS ? 68U * 1024U : PACK_A_BUFFER_BYTES;
        const uint32_t worker=static_cast<uint32_t>(GetBlockIdx());
        const uint32_t workers=usedCoreNum_*static_cast<uint32_t>(GetTaskRation());
        const uint32_t planes=CeilDiv(k_,singleCoreK_);
        auto storage=PackAStorage<int8_t>();
        bool used[2]={false,false};uint32_t loop=0U;
        for(uint32_t row=worker;row<m_;row+=workers,++loop){
            const uint32_t slot=loop&1U;const event_t ev=static_cast<event_t>(slot);
            if(used[slot]){WaitFlag<HardEvent::MTE3_MTE2>(ev);}
            auto data=storage[slot*WHOLE_ROW_SLOT_BYTES];
            DataCopyExtParams input{1U,k_,0U,0U,0U};
            DataCopyPadExtParams<int8_t> pad{false,0U,0U,0};
            DataCopyPad(data,x1Gm_[static_cast<uint64_t>(row)*k_],input,pad);
            SetFlag<HardEvent::MTE2_MTE3>(ev);WaitFlag<HardEvent::MTE2_MTE3>(ev);
            // A complete input row is distributed into disjoint K planes.
            // The rounded row fits in this slot; the final plane's extra
            // bytes are outside the logical K and are never accumulated.
            DataCopyParams output{static_cast<uint16_t>(planes),
                static_cast<uint16_t>(singleCoreK_/DATA_COPY_BLOCK_BYTES),0U,
                static_cast<uint16_t>((PackedAPlaneBytes()-singleCoreK_)/DATA_COPY_BLOCK_BYTES)};
            DataCopy(aPackedGm_[static_cast<uint64_t>(row)*singleCoreK_],data,output);
            SetFlag<HardEvent::MTE3_MTE2>(ev);used[slot]=true;
        }
        for(uint32_t slot=0U;slot<2U;++slot){if(used[slot]){WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));}}
    }

    __aicore__ inline void PackALocalKSplit()
    {
        if constexpr (PIPELINE_LOCAL_PACKED_A) {
            if (singleCoreK_ <= PACK_A_LOCAL_SLOT_K) {
                PackALocalKSplitPipelined();
                return;
            }
        }
        const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
        const uint32_t kBlockIdx = blockIdx_;
        uint32_t localPackM = PACK_A_BASE_M;
        if constexpr (!TRANS_X2) {
            const uint32_t coalescedPackM = PACK_A_BASE_M * 2U;
            const bool coalescedFitsUb = singleCoreK_ != 0U &&
                static_cast<uint64_t>(coalescedPackM) * singleCoreK_ <= PACK_A_BUFFER_BYTES;
            const bool balancedAcrossAiv = taskRatio != 0U &&
                m_ % (coalescedPackM * taskRatio) == 0U;
            if (coalescedFitsUb && balancedAcrossAiv) {
                localPackM = coalescedPackM;
            }
        }
        const uint64_t mTileNum = CeilDiv(m_, localPackM);
        const uint64_t kTileNum = CeilDiv(singleCoreK_, PACK_A_BASE_K);
        const uint64_t localTileNum = mTileNum * kTileNum;
        LocalTensor<int8_t> packedBuffer = PackAStorage<int8_t>();
        LocalTensor<int8_t> packedLocals[2] = {
            packedBuffer, packedBuffer[PACK_A_BUFFER_BYTES]};
        bool slotUsed[2] = {false, false};
        uint32_t localLoop = 0U;
        for (uint64_t tileIndex = subBlockIdx_; tileIndex < localTileNum; tileIndex += taskRatio, ++localLoop) {
            const uint32_t slot = localLoop & 1U;
            const event_t slotEvent = static_cast<event_t>(slot);
            const uint32_t mTileIdx = static_cast<uint32_t>(tileIndex / kTileNum);
            const uint32_t kTileIdx = static_cast<uint32_t>(tileIndex % kTileNum);
            const uint32_t mOffset = mTileIdx * localPackM;
            const uint32_t kInnerOffset = kTileIdx * PACK_A_BASE_K;
            const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
            if (mOffset >= m_ || kBlockOffset + kInnerOffset >= k_) {
                continue;
            }
            const uint32_t realM = Min(localPackM, m_ - mOffset);
            const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
            if (kInnerOffset >= curBlockK) {
                continue;
            }
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
            }
            const uint32_t realK = Min(PACK_A_BASE_K, curBlockK - kInnerOffset);
            CopyATileToPacked(packedLocals[slot], slotEvent, mOffset, kBlockIdx, kInnerOffset, realM, realK);
            slotUsed[slot] = true;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
            }
        }
    }

    __aicore__ inline void PackALocalKSplitPipelined()
    {
        const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
        const uint32_t kBlockIdx = blockIdx_;
        const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
        if (taskRatio == 0U || kBlockOffset >= k_) {
            return;
        }
        const uint32_t realK = Min(singleCoreK_, k_ - kBlockOffset);
        const uint64_t mTileNum = CeilDiv(m_, PACK_A_BASE_M);
        LocalTensor<int8_t> packedBuffer = PackAStorage<int8_t>();
        LocalTensor<int8_t> packedLocals[2] = {
            packedBuffer, packedBuffer[PACK_A_LOCAL_SLOT_BYTES]};
        bool slotUsed[2] = {false, false};
        uint32_t localLoop = 0U;
        for (uint64_t mTileIdx = subBlockIdx_; mTileIdx < mTileNum;
            mTileIdx += taskRatio, ++localLoop) {
            const uint32_t slot = localLoop & 1U;
            const event_t slotEvent = static_cast<event_t>(slot);
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
            }
            const uint32_t mOffset = static_cast<uint32_t>(mTileIdx) * PACK_A_BASE_M;
            const uint32_t realM = Min(PACK_A_BASE_M, m_ - mOffset);
            CopyATileToPackedPipelined(
                packedLocals[slot], slotEvent, mOffset, kBlockIdx, realM, realK);
            slotUsed[slot] = true;
        }
        if (TransposedBKSplitBytes() == 0U) {
            NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
            }
        }
    }

    __aicore__ inline void CopyATileToPackedPipelined(
        LocalTensor<int8_t>& packedLocal,
        event_t slotEvent,
        uint32_t mOffset,
        uint32_t kBlockIdx,
        uint32_t realM,
        uint32_t realK)
    {
        const uint32_t globalKOffset = kBlockIdx * singleCoreK_;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(realM),
            static_cast<uint32_t>(realK * sizeof(int8_t)),
            static_cast<uint32_t>((k_ - realK) * sizeof(int8_t)),
            0,
            0};
        DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
        DataCopyPad(packedLocal, x1Gm_[static_cast<uint64_t>(mOffset) * k_ + globalKOffset],
            copyParams, padParams);
        SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
        WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
        const uint64_t dstOffset = static_cast<uint64_t>(kBlockIdx) * PackedAPlaneBytes() +
            static_cast<uint64_t>(mOffset) * singleCoreK_;
        DataCopyExtParams copyOutParams{
            static_cast<uint16_t>(realM),
            static_cast<uint32_t>(realK * sizeof(int8_t)),
            0,
            static_cast<uint32_t>((singleCoreK_ - realK) * sizeof(int8_t)),
            0};
        DataCopyPad(aPackedGm_[dstOffset], packedLocal, copyOutParams);
        SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
    }

    __aicore__ inline void CopyATileToPacked(
        LocalTensor<int8_t>& packedLocal,
        event_t slotEvent,
        uint32_t mOffset,
        uint32_t kBlockIdx,
        uint32_t kInnerOffset,
        uint32_t realM,
        uint32_t realK)
    {
        const uint32_t globalKOffset = kBlockIdx * singleCoreK_ + kInnerOffset;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(realM),
            static_cast<uint32_t>(realK * sizeof(int8_t)),
            static_cast<uint32_t>((k_ - realK) * sizeof(int8_t)),
            0,
            0};
        DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
        DataCopyPad(packedLocal, x1Gm_[static_cast<uint64_t>(mOffset) * k_ + globalKOffset],
            copyParams, padParams);
        SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
        WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
        const uint64_t dstOffset = static_cast<uint64_t>(kBlockIdx) * PackedAPlaneBytes() +
            static_cast<uint64_t>(mOffset) * singleCoreK_ + kInnerOffset;
        DataCopyExtParams copyOutParams{
            static_cast<uint16_t>(realM),
            static_cast<uint32_t>(realK * sizeof(int8_t)),
            0,
            static_cast<uint32_t>((singleCoreK_ - realK) * sizeof(int8_t)),
            0};
        DataCopyPad(aPackedGm_[dstOffset], packedLocal, copyOutParams);
        SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
    }

    __aicore__ inline void PackBByKSplit()
    {
        const uint32_t vectorCoreNum = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
        if (vectorCoreNum == 0U) {
            return;
        }
        const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
        const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
        const uint32_t nTilesPerBlock = CeilDiv(PackedBPanelN(), PACK_B_BASE_N);
        const uint32_t kTilesPerBlock = CeilDiv(singleCoreK_, PACK_B_BASE_K);
        const uint64_t tilesPerPanel = static_cast<uint64_t>(nTilesPerBlock) * kTilesPerBlock;
        const uint64_t totalTiles = static_cast<uint64_t>(nBlocks) * kBlocks * tilesPerPanel;
        const uint64_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
        LocalTensor<int8_t> packedBuffer = packBBuf_.Get<int8_t>();
        LocalTensor<int8_t> packedLocals[2] = {
            packedBuffer, packedBuffer[PACK_B_SLOT_BYTES]};
        bool slotUsed[2] = {false, false};
        uint32_t localTileIdx = 0U;
        for (uint64_t tileIdx = rawBlockIdx; tileIdx < totalTiles; tileIdx += vectorCoreNum) {
            const uint32_t slot = localTileIdx & 1U;
            const event_t slotEvent = static_cast<event_t>(slot);
            const uint32_t kBlockIdx = static_cast<uint32_t>(tileIdx / (nBlocks * tilesPerPanel));
            const uint64_t panelTileIdx = tileIdx % (nBlocks * tilesPerPanel);
            const uint32_t nBlockIdx = static_cast<uint32_t>(panelTileIdx / tilesPerPanel);
            const uint64_t innerTileIdx = panelTileIdx % tilesPerPanel;
            const uint32_t nTileIdx = static_cast<uint32_t>(innerTileIdx / kTilesPerBlock);
            const uint32_t kTileIdx = static_cast<uint32_t>(innerTileIdx % kTilesPerBlock);
            const uint32_t nOffset = nBlockIdx * singleCoreN_ + nTileIdx * PACK_B_BASE_N;
            const uint32_t kInnerOffset = kTileIdx * PACK_B_BASE_K;
            const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
            if (nOffset >= (paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) ||
                kBlockOffset + kInnerOffset >= k_) {
                continue;
            }
            const uint32_t realN = Min(PACK_B_BASE_N,
                (paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) - nOffset);
            const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
            if (kInnerOffset >= curBlockK) {
                continue;
            }
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
            }
            const uint32_t realK = Min(PACK_B_BASE_K, curBlockK - kInnerOffset);
            CopyBTileToPacked(packedLocals[slot], slotEvent, nOffset, nBlockIdx, kBlockIdx,
                kInnerOffset, realN, realK);
            slotUsed[slot] = true;
            ++localTileIdx;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
            }
        }
    }

    __aicore__ inline void PackBLocalKSplit()
    {
        const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
        const uint32_t kBlockIdx = blockIdx_;
        const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
        const uint32_t nTilesPerBlock = CeilDiv(PackedBPanelN(), PACK_B_BASE_N);
        const uint32_t kTilesPerBlock = CeilDiv(singleCoreK_, PACK_B_BASE_K);
        const uint64_t tilesPerPanel = static_cast<uint64_t>(nTilesPerBlock) * kTilesPerBlock;
        const uint64_t localTileNum = static_cast<uint64_t>(nBlocks) * tilesPerPanel;
        LocalTensor<int8_t> packedBuffer = packBBuf_.Get<int8_t>();
        LocalTensor<int8_t> packedLocals[2] = {
            packedBuffer, packedBuffer[PACK_B_SLOT_BYTES]};
        bool slotUsed[2] = {false, false};
        uint32_t localLoop = 0U;
        for (uint64_t tileIdx = subBlockIdx_; tileIdx < localTileNum; tileIdx += taskRatio, ++localLoop) {
            const uint32_t slot = localLoop & 1U;
            const event_t slotEvent = static_cast<event_t>(slot);
            const uint32_t nBlockIdx = static_cast<uint32_t>(tileIdx / tilesPerPanel);
            const uint64_t innerTileIdx = tileIdx % tilesPerPanel;
            const uint32_t nTileIdx = static_cast<uint32_t>(innerTileIdx / kTilesPerBlock);
            const uint32_t kTileIdx = static_cast<uint32_t>(innerTileIdx % kTilesPerBlock);
            const uint32_t nOffset = nBlockIdx * singleCoreN_ + nTileIdx * PACK_B_BASE_N;
            const uint32_t kInnerOffset = kTileIdx * PACK_B_BASE_K;
            const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
            if (nOffset >= (paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) ||
                kBlockOffset + kInnerOffset >= k_) {
                continue;
            }
            const uint32_t realN = Min(PACK_B_BASE_N,
                (paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) - nOffset);
            const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
            if (kInnerOffset >= curBlockK) {
                continue;
            }
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
            }
            const uint32_t realK = Min(PACK_B_BASE_K, curBlockK - kInnerOffset);
            CopyBTileToPacked(packedLocals[slot], slotEvent, nOffset, nBlockIdx, kBlockIdx,
                kInnerOffset, realN, realK);
            slotUsed[slot] = true;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
            }
        }
    }

    __aicore__ inline void CopyBTileToPacked(
        LocalTensor<int8_t>& packedLocal,
        event_t slotEvent,
        uint32_t nOffset,
        uint32_t nBlockIdx,
        uint32_t kBlockIdx,
        uint32_t kInnerOffset,
        uint32_t realN,
        uint32_t realK)
    {
        const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
        const uint32_t globalKOffset = kBlockIdx * singleCoreK_ + kInnerOffset;
        if (nOffset >= n_) {
            SetFlag<HardEvent::MTE3_V>(slotEvent);
            WaitFlag<HardEvent::MTE3_V>(slotEvent);
            Duplicate(packedLocal.ReinterpretCast<int32_t>(), 0,
                realN * AlignUp(realK, DATA_COPY_BLOCK_BYTES) / sizeof(int32_t));
            SetFlag<HardEvent::V_MTE3>(slotEvent);
            WaitFlag<HardEvent::V_MTE3>(slotEvent);
        } else {
            DataCopyExtParams copyParams{static_cast<uint16_t>(realN), realK,
                k_ - realK, 0U, 0U};
            DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
            DataCopyPad(packedLocal, x2Gm_[static_cast<uint64_t>(nOffset) * k_ + globalKOffset],
                copyParams, padParams);
            SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
            WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
        }
        const uint64_t panelOffset =
            (static_cast<uint64_t>(kBlockIdx) * nBlocks + nBlockIdx) * PackedBPanelN() * singleCoreK_;
        const uint64_t dstOffset = panelOffset +
            static_cast<uint64_t>(nOffset - nBlockIdx * singleCoreN_) * singleCoreK_ + kInnerOffset;
        DataCopyExtParams copyOutParams{
            static_cast<uint16_t>(realN),
            static_cast<uint32_t>(realK * sizeof(int8_t)),
            0,
            static_cast<uint32_t>((singleCoreK_ - realK) * sizeof(int8_t)),
            0};
        DataCopyPad(packedBGm_[dstOffset], packedLocal, copyOutParams);
        SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
    }

    __aicore__ inline void ScaleAndStorePackedParallel()
    {
        if constexpr (HAND_SINGLE_COLUMN) {
            ScaleAndStorePackedSingleColumn();
            return;
        }
        const uint32_t vectorCoreNum = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
        if (vectorCoreNum == 0U) {
            return;
        }
        const uint32_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t mTileNum = CeilDiv(m_, PACKED_POSTPROCESS_M_TILE);
        const uint32_t nTileNum = CeilDiv(n_, singleCoreN_);
        const uint64_t totalTiles = static_cast<uint64_t>(mTileNum) * nTileNum;
        for (uint64_t tileIdx = rawBlockIdx; tileIdx < totalTiles; tileIdx += vectorCoreNum) {
            const uint32_t mTileIdx = static_cast<uint32_t>(tileIdx / nTileNum);
            const uint32_t nTileIdx = static_cast<uint32_t>(tileIdx % nTileNum);
            const uint32_t mOffset = mTileIdx * PACKED_POSTPROCESS_M_TILE;
            const uint32_t nOffset = nTileIdx * singleCoreN_;
            const uint32_t curM = Min(PACKED_POSTPROCESS_M_TILE, m_ - mOffset);
            const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
            ScaleAndStore(mOffset, nOffset, curM, curN);
        }
    }

    __aicore__ inline void ScaleAndStorePackedSingleColumn()
    {
        constexpr uint32_t ROWS = 16U;
        constexpr uint32_t PHYSICAL_N = 16U;
        const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t workers = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
        for (uint32_t row = worker * ROWS; row < m_; row += workers * ROWS) {
            LocalTensor<int32_t> source = vecQueSrc_.AllocTensor<int32_t>();
            LocalTensor<float> scales = vecQueScale_.AllocTensor<float>();
            DataCopy(source, mmOutGm_[static_cast<uint64_t>(row) * PHYSICAL_N], ROWS * PHYSICAL_N);
            DataCopy(scales[ROWS], pertokenScaleGm_[row], ROWS);
            vecQueSrc_.EnQue<int32_t>(source);
            vecQueScale_.EnQue<float>(scales);
            source = vecQueSrc_.DeQue<int32_t>();
            scales = vecQueScale_.DeQue<float>();
            auto indices = scales.template ReinterpretCast<uint32_t>();
            for (uint32_t i = 0U; i < ROWS; ++i) { indices.SetValue(i, i * PHYSICAL_N * sizeof(int32_t)); }
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);
            auto compact = source[ROWS * PHYSICAL_N];
            Gather(compact, source, indices, 0U, ROWS);
            PipeBarrier<PIPE_V>();
            auto fp32 = vecFp32Tmp_.Get<float>();
            Cast(fp32, compact, RoundMode::CAST_RINT, ROWS);
            PipeBarrier<PIPE_V>();
            Muls(fp32, fp32, scaleGm_.GetValue(0U), ROWS);
            PipeBarrier<PIPE_V>();
            Mul(fp32, fp32, scales[ROWS], ROWS);
            PipeBarrier<PIPE_V>();
            auto result = vecQueOut_.AllocTensor<bfloat16_t>();
            Cast(result, fp32, RoundMode::CAST_RINT, ROWS);
            vecQueOut_.EnQue<bfloat16_t>(result);
            result = vecQueOut_.DeQue<bfloat16_t>();
            DataCopy(outGm_[row], result, ROWS);
            vecQueOut_.FreeTensor<bfloat16_t>(result);
            vecQueSrc_.FreeTensor<int32_t>(source);
            vecQueScale_.FreeTensor<float>(scales);
        }
    }

    __aicore__ inline void ScaleAndStoreBatched(
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        if (curN % BF16_BLOCK_ELEMS != 0U) {
            ScaleAndStore(globalMOffset, globalNOffset, curM, curN);
            return;
        }
        const uint32_t rowCapacity = Min(DUAL_AIV_POST_MAX_M, DUAL_AIV_POST_TILE_ELEMS / curN);
        const uint32_t alignedRowCapacity = curN % FP32_BLOCK_ELEMS == 0U ?
            Max(FP32_BLOCK_ELEMS, rowCapacity / FP32_BLOCK_ELEMS * FP32_BLOCK_ELEMS) : rowCapacity;
        for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += alignedRowCapacity) {
            const uint32_t rowsThis = Min(alignedRowCapacity, curM - rowOffset);
            const uint32_t tileElems = rowsThis * curN;
            const bool useNarrowPostprocess = rowsThis % FP32_BLOCK_ELEMS == 0U &&
                curN % FP32_BLOCK_ELEMS == 0U && curN <= DUAL_AIV_NARROW_N_LIMIT;
            const uint32_t tokenScaleOffset = curN;

            LocalTensor<float> scaleLocal;
            if (scaleLen_ != 1U || useNarrowPostprocess) {
                scaleLocal = vecQueScale_.AllocTensor<float>();
                if (scaleLen_ != 1U) {
                    DataCopyExtParams scaleCopyParams{
                        1U, static_cast<uint32_t>(curN * sizeof(float)), 0U, 0U, 0U};
                    DataCopyPadExtParams<float> scalePadParams{false, 0U, 0U, 0.0f};
                    DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
                }
                if (useNarrowPostprocess) {
                    DataCopyExtParams tokenCopyParams{
                        1U, static_cast<uint32_t>(rowsThis * sizeof(float)), 0U, 0U, 0U};
                    DataCopyPadExtParams<float> tokenPadParams{false, 0U, 0U, 0.0f};
                    DataCopyPad(scaleLocal[tokenScaleOffset],
                        pertokenScaleGm_[globalMOffset + rowOffset], tokenCopyParams, tokenPadParams);
                }
                vecQueScale_.EnQue<float>(scaleLocal);
                scaleLocal = vecQueScale_.DeQue<float>();
            }
            const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0U) : 1.0f;

            LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
            DataCopyExtParams copyInParams{
                static_cast<uint16_t>(rowsThis),
                static_cast<uint32_t>(curN * sizeof(int32_t)),
                static_cast<uint32_t>((n_ - curN) * sizeof(int32_t)),
                0U,
                0U};
            DataCopyPadExtParams<int32_t> copyInPadParams{false, 0U, 0U, 0};
            const uint64_t inputOffset =
                static_cast<uint64_t>(globalMOffset + rowOffset) * n_ + globalNOffset;
            DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
            vecQueSrc_.EnQue<int32_t>(srcLocal);
            srcLocal = vecQueSrc_.DeQue<int32_t>();

            LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
            LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
            Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
            PipeBarrier<PIPE_V>();
            if (useNarrowPostprocess) {
                if (scaleLen_ == 1U) {
                    Muls(fp32Local, fp32Local, scaleScalar, tileElems);
                } else {
                    BinaryRepeatParams rowBroadcastParams;
                    const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
                    rowBroadcastParams.dstBlkStride = 1;
                    rowBroadcastParams.src0BlkStride = 1;
                    rowBroadcastParams.src1BlkStride = 1;
                    rowBroadcastParams.dstRepStride = rowBlocks;
                    rowBroadcastParams.src0RepStride = rowBlocks;
                    rowBroadcastParams.src1RepStride = 0;
                    for (uint32_t columnOffset = 0U; columnOffset < curN;
                        columnOffset += VECTOR_FP32_ELEMS) {
                        const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
                        Mul(fp32Local[columnOffset], fp32Local[columnOffset], scaleLocal[columnOffset],
                            mask, static_cast<uint8_t>(rowsThis), rowBroadcastParams);
                    }
                }
                PipeBarrier<PIPE_V>();
                LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
                LocalTensor<float> tokenScaleLocal = scaleLocal[tokenScaleOffset];
                Brcb(tokenBroadcast, tokenScaleLocal,
                    static_cast<uint8_t>(rowsThis / FP32_BLOCK_ELEMS), {1, FP32_BLOCK_ELEMS});
                PipeBarrier<PIPE_V>();
                BinaryRepeatParams columnBroadcastParams;
                const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
                columnBroadcastParams.dstBlkStride = rowBlocks;
                columnBroadcastParams.src0BlkStride = rowBlocks;
                columnBroadcastParams.src1BlkStride = 1;
                columnBroadcastParams.dstRepStride = 1;
                columnBroadcastParams.src0RepStride = 1;
                columnBroadcastParams.src1RepStride = 0;
                for (uint32_t localRowOffset = 0U; localRowOffset < rowsThis;
                    localRowOffset += FP32_BLOCK_ELEMS) {
                    const uint64_t mask =
                        Min(FP32_BLOCK_ELEMS, rowsThis - localRowOffset) * FP32_BLOCK_ELEMS;
                    Mul(fp32Local[localRowOffset * curN], fp32Local[localRowOffset * curN],
                        tokenBroadcast[localRowOffset * FP32_BLOCK_ELEMS], mask,
                        static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
                }
            } else {
                if (scaleLen_ != 1U) {
                    for (uint32_t row = 0U; row < rowsThis; ++row) {
                        const uint32_t localOffset = row * curN;
                        Mul(fp32Local[localOffset], fp32Local[localOffset], scaleLocal, curN);
                    }
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t row = 0U; row < rowsThis; ++row) {
                    const uint32_t localOffset = row * curN;
                    const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + rowOffset + row);
                    if (scaleLen_ == 1U) {
                        Muls(fp32Local[localOffset], fp32Local[localOffset], scaleScalar, curN);
                        PipeBarrier<PIPE_V>();
                    }
                    Muls(fp32Local[localOffset], fp32Local[localOffset], tokenScale, curN);
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
            PipeBarrier<PIPE_V>();
            vecQueOut_.EnQue<bfloat16_t>(outLocal);
            outLocal = vecQueOut_.DeQue<bfloat16_t>();
            DataCopyExtParams copyOutParams{
                static_cast<uint16_t>(rowsThis),
                static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
                0U,
                static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
                0U};
            DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowOffset) * n_ + globalNOffset],
                outLocal, copyOutParams);
            vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            vecQueSrc_.FreeTensor<int32_t>(srcLocal);
            if (scaleLen_ != 1U || useNarrowPostprocess) {
                vecQueScale_.FreeTensor<float>(scaleLocal);
            }
        }
    }

    __aicore__ inline void ScaleAndStore(
        uint32_t globalMOffset,
        uint32_t globalNOffset,
        uint32_t curM,
        uint32_t curN)
    {
        const bool wideRow = curN % FP32_BLOCK_ELEMS == 0U && curM % FP32_BLOCK_ELEMS == 0U;
        // Multi-row UB->GM BF16 DMA advances by a 32-byte-padded UB row.
        // A tightly packed Cast is legal here only for 16-column-aligned rows.
        const bool useWideRowPath = wideRow && curN % BF16_BLOCK_ELEMS == 0U &&
            curN >= 64U && TRANS_X1 == false && scaleLen_ != 1U;
        const uint32_t tokenScaleOffset = curN;
        LocalTensor<float> scaleLocal;
        if (useWideRowPath || scaleLen_ != 1U) {
            scaleLocal = vecQueScale_.AllocTensor<float>();
            if (scaleLen_ != 1U) {
                DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
                DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
            }
            if (useWideRowPath) {
                DataCopyExtParams tokenCopyParams{
                    1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
                DataCopyPad(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset],
                    tokenCopyParams, tokenPadParams);
            }
            vecQueScale_.EnQue<float>(scaleLocal);
            scaleLocal = vecQueScale_.DeQue<float>();
        }
        const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
        LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();

        if (useWideRowPath) {
            const uint32_t tileElems = curM * curN;
            LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
            DataCopyExtParams copyInParams{
                static_cast<uint16_t>(curM),
                static_cast<uint32_t>(curN * sizeof(int32_t)),
                0, 0, 0};
            DataCopyPadExtParams<int32_t> copyInPadParams{false, 0, 0, 0};
            const uint64_t inputOffset =
                static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset;
            DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
            vecQueSrc_.EnQue<int32_t>(srcLocal);
            srcLocal = vecQueSrc_.DeQue<int32_t>();
            Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
            PipeBarrier<PIPE_V>();
            if (scaleLen_ == 1U) {
                Muls(fp32Local, fp32Local, scaleScalar, tileElems);
            } else {
                BinaryRepeatParams rowBroadcastParams;
                const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
                rowBroadcastParams.dstBlkStride = 1;
                rowBroadcastParams.src0BlkStride = 1;
                rowBroadcastParams.src1BlkStride = 1;
                rowBroadcastParams.dstRepStride = rowBlocks;
                rowBroadcastParams.src0RepStride = rowBlocks;
                rowBroadcastParams.src1RepStride = 0;
                for (uint32_t columnOffset = 0U; columnOffset < curN;
                    columnOffset += VECTOR_FP32_ELEMS) {
                    const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
                    Mul(fp32Local[columnOffset], fp32Local[columnOffset], scaleLocal[columnOffset],
                        mask, static_cast<uint8_t>(curM), rowBroadcastParams);
                }
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
            LocalTensor<float> tokenScaleLocal = scaleLocal[tokenScaleOffset];
            Brcb(tokenBroadcast, tokenScaleLocal,
                static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS), {1, FP32_BLOCK_ELEMS});
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams columnBroadcastParams;
            const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
            columnBroadcastParams.dstBlkStride = rowBlocks;
            columnBroadcastParams.src0BlkStride = rowBlocks;
            columnBroadcastParams.src1BlkStride = 1;
            columnBroadcastParams.dstRepStride = 1;
            columnBroadcastParams.src0RepStride = 1;
            columnBroadcastParams.src1RepStride = 0;
            for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += FP32_BLOCK_ELEMS) {
                const uint64_t mask = Min(FP32_BLOCK_ELEMS, curM - rowOffset) * FP32_BLOCK_ELEMS;
                Mul(fp32Local[rowOffset * curN], fp32Local[rowOffset * curN],
                    tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], mask,
                    static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
            PipeBarrier<PIPE_V>();
            vecQueOut_.EnQue<bfloat16_t>(outLocal);
            outLocal = vecQueOut_.DeQue<bfloat16_t>();
            DataCopyExtParams copyOutParams{
                static_cast<uint16_t>(curM),
                static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
                0,
                static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
                0};
            DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
                outLocal, copyOutParams);
            vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            vecQueSrc_.FreeTensor<int32_t>(srcLocal);
            vecQueScale_.FreeTensor<float>(scaleLocal);
            return;
        }

        for (uint32_t row = 0U; row < curM; ++row) {
            LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
            DataCopyExtParams copyInParams{1, static_cast<uint32_t>(curN * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> copyInPadParams{false, 0, 0, 0};
            const uint64_t inputOffset = static_cast<uint64_t>(globalMOffset + row) * OutputStride() + globalNOffset;
            DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
            vecQueSrc_.EnQue<int32_t>(srcLocal);
            srcLocal = vecQueSrc_.DeQue<int32_t>();

            Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, curN);
            PipeBarrier<PIPE_V>();
            if (scaleLen_ == 1U) {
                const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + row);
                Muls(fp32Local, fp32Local, scaleScalar, curN);
                PipeBarrier<PIPE_V>();
                Muls(fp32Local, fp32Local, tokenScale, curN);
            } else {
                Mul(fp32Local, fp32Local, scaleLocal, curN);
                PipeBarrier<PIPE_V>();
                const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + row);
                Muls(fp32Local, fp32Local, tokenScale, curN);
            }
            PipeBarrier<PIPE_V>();

            LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, curN);
            PipeBarrier<PIPE_V>();
            vecQueOut_.EnQue<bfloat16_t>(outLocal);
            outLocal = vecQueOut_.DeQue<bfloat16_t>();
            DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curN * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + row) * n_ + globalNOffset],
                outLocal, copyOutParams);
            vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
            vecQueSrc_.FreeTensor<int32_t>(srcLocal);
        }

        if (scaleLen_ != 1U) {
            vecQueScale_.FreeTensor<float>(scaleLocal);
        }
    }

    __aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
    {
        return (value + factor - 1U) / factor;
    }

    __aicore__ inline uint64_t CeilDiv64(uint64_t value, uint64_t factor) const
    {
        return (value + factor - 1U) / factor;
    }

    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t Max(uint32_t lhs, uint32_t rhs) const
    {
        return lhs > rhs ? lhs : rhs;
    }

    __aicore__ inline uint64_t Min64(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) const
    {
        return (value + align - 1U) / align * align;
    }

    __aicore__ inline uint64_t AlignUp64(uint64_t value, uint64_t align) const
    {
        return (value + align - 1U) / align * align;
    }

    __aicore__ inline bool UseCompactNStride() const
    {
        if constexpr (HAND_PACKED_SPLIT_K && !TRANS_X1 && !TRANS_X2 &&
            (ONLY_B_PACK || PACKED_PARTIALS)) {
            return PaddedRowMajorBStride() != 0U && n_ >= 8U && n_ % 8U == 0U;
        }
        return false;
    }

    __aicore__ inline uint32_t OutputStride() const
    {
        if constexpr (HAND_SINGLE_COLUMN) { return 16U; }
        if (UseCompactNStride()) { return n_ <= 16U ? 16U : AlignUp(n_, 32U); }
        return PaddedRowMajorBStride() != 0U ? PaddedRowMajorBStride() :
            (PaddedTransposedBN() != 0U ? PaddedTransposedBN() : n_);
    }

    __aicore__ inline uint32_t PaddedTransposedBN() const
    {
        if constexpr (USE_PACKED_B) { return paddedTransposedBN_; }
        return 0U;
    }

    __aicore__ inline uint32_t PackedBPanelN() const
    {
        return PaddedTransposedBN() != 0U ? PaddedTransposedBN() : singleCoreN_;
    }

    __aicore__ inline bool UseStagedPack() const
    {
        if constexpr (STAGED_PACK) { return stagedPack_; }
        return false;
    }

    __aicore__ inline uint32_t PaddedRowMajorBStride() const
    {
        if constexpr (ENABLE_EXTRA_B_PACK && (USE_PACKED_A || ONLY_B_PACK) && !TRANS_X2) {
            return paddedRowMajorBStride_;
        }
        return 0U;
    }

    __aicore__ inline uint64_t TransposedBKSplitBytes() const
    {
        if constexpr (ENABLE_EXTRA_B_PACK && USE_PACKED_A && TRANS_X2 && !USE_PACKED_B) {
            return transposedBKSplitWorkspaceBytes_;
        }
        return 0UL;
    }

    __aicore__ inline uint64_t GetAOffset(uint32_t mOffset, uint32_t kOffset) const
    {
        return TRANS_X1 ? static_cast<uint64_t>(kOffset) * m_ + mOffset :
            static_cast<uint64_t>(mOffset) * k_ + kOffset;
    }

    __aicore__ inline uint64_t GetBOffset(uint32_t nOffset, uint32_t kOffset) const
    {
        return TRANS_X2 ? static_cast<uint64_t>(nOffset) * k_ + kOffset :
            static_cast<uint64_t>(kOffset) * n_ + nOffset;
    }

    static constexpr uint32_t BUFFER_NUM = 1;
    static constexpr uint32_t DATA_COPY_BLOCK_BYTES = 32;
    static constexpr uint32_t FP32_BLOCK_ELEMS = 8;
    static constexpr uint32_t BF16_BLOCK_ELEMS = 16;
    static constexpr uint32_t VECTOR_FP32_ELEMS = 64;
    static constexpr uint32_t DUAL_AIV_POST_TILE_ELEMS = 16384;
    static constexpr uint32_t DUAL_AIV_POST_MAX_M = 128;
    static constexpr uint32_t DUAL_AIV_NARROW_N_LIMIT = 256;
    static constexpr uint32_t DUAL_AIV_SCALE_BUFFER_ELEMS =
        DUAL_AIV_NARROW_N_LIMIT + DUAL_AIV_POST_MAX_M;
    static constexpr uint32_t CLEAR_BUFFER_BYTES = 8192;
    static constexpr uint16_t CLEAR_BUFFER_BLOCKS = CLEAR_BUFFER_BYTES / 32;
    static constexpr uint32_t PACK_A_BASE_M = 16;
    // Two pack slots must leave room for postprocessing in the 192KiB UB.
    static constexpr uint32_t PACK_A_BASE_K = 4096;
    static constexpr uint32_t PACK_A_BUFFER_BYTES = PACK_A_BASE_M * PACK_A_BASE_K;
    static constexpr uint32_t PACK_A_PIPELINE_SLOTS = 2;
    static constexpr uint32_t PACK_A_PIPELINE_BUFFER_BYTES = PACK_A_PIPELINE_SLOTS * PACK_A_BUFFER_BYTES;
    static constexpr uint32_t PACK_A_LOCAL_SLOT_K = 4096;
    static constexpr uint32_t PACK_A_LOCAL_SLOT_BYTES = PACK_A_BASE_M * PACK_A_LOCAL_SLOT_K;
    static constexpr uint32_t PACK_B_BASE_N = 16;
    static constexpr uint32_t PACK_B_BASE_K = 4096;
    static constexpr uint32_t PACK_B_SLOT_BYTES = PACK_B_BASE_N * PACK_B_BASE_K;
    static constexpr uint32_t PACK_B_BUFFER_BYTES = 2U * PACK_B_SLOT_BYTES;
    static constexpr uint32_t NARROW_PAD_ROW_BYTES = 64;
    static constexpr uint32_t NARROW_PACK_ROWS_PER_TILE = 512;
    static constexpr uint32_t PACKED_POSTPROCESS_M_TILE = HAND_SINGLE_COLUMN ? 16U : 4U;
    static constexpr uint64_t PACKED_WORKSPACE_ALIGN = 512;
    static constexpr uint32_t EVENT_ID_PACK_A_TO_CUBE = 8;
    static constexpr uint32_t EVENT_ID_CUBE_TO_VEC = 4;

    struct RawMmadState {};
    AscendC::Std::conditional_t<HAND_PACKED_SPLIT_K, RawMmadState,
        matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_CFG>> mm_;
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> vecQueSrc_;
    TQue<QuePosition::VECIN, 1> vecQueScale_;
    TQue<QuePosition::VECOUT, 1> vecQueOut_;
    TBuf<TPosition::VECCALC> vecFp32Tmp_;
    TBuf<TPosition::VECCALC> packABuf_;
    TBuf<TPosition::VECCALC> packBBuf_;
    TBuf<TPosition::TSCM> clearBuf_;
    TBuf<TPosition::VECCALC> partialReduceBuf_;
    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int8_t> x2Gm_;
    GlobalTensor<int8_t> aPackedGm_;
    GlobalTensor<int8_t> packedBGm_;
    GlobalTensor<int8_t> paddedRowMajorBGm_;
    GlobalTensor<int8_t> transposedBKSplitGm_;
    GlobalTensor<int8_t> narrowPackedAGm_;
    GlobalTensor<int8_t> narrowPackedBGm_;
    GlobalTensor<int32_t> mmOutGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<bfloat16_t> outGm_;
    uint32_t blockIdx_ = 0;
    uint32_t subBlockIdx_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t m_ = 0;
    uint32_t n_ = 0;
    uint32_t k_ = 0;
    uint32_t scaleLen_ = 0;
    uint32_t singleCoreM_ = 0;
    uint32_t singleCoreN_ = 0;
    uint32_t singleCoreK_ = 0;
    uint32_t baseM_ = 0;
    uint32_t baseN_ = 0;
    uint32_t ubNAligned_ = 0;
    uint64_t aPackedWorkspaceBytes_ = 0;
    uint64_t packedBWorkspaceBytes_ = 0;
    uint32_t paddedRowMajorBStride_ = 0;
    uint32_t paddedTransposedBN_ = 0;
    uint64_t transposedBKSplitWorkspaceBytes_ = 0;
    bool stagedPack_ = false;
    TCubeTiling paddedMatmulTiling_;
    uint64_t narrowPackedAWorkspaceBytes_ = 0;
    uint64_t narrowPackedBWorkspaceBytes_ = 0;
};


} // namespace NsQuantBatchMatMulV3
#endif // QUANTBATCHMATMULV3_H
