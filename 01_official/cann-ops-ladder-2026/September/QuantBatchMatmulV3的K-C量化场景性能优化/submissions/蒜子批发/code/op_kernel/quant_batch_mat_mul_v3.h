/*!
 * \file quant_batch_mat_mul_v3.h
 * \brief QuantBatchMatMulV3 generic kernel implementation
 */

#ifndef QUANTBATCHMATMULV3_H
#define QUANTBATCHMATMULV3_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
#ifndef QBMMV3_DIRECT_INVOKE
#include "quant_batch_mat_mul_v3_tiling_key.h"
#endif

namespace NsQuantBatchMatMulV3 {

using namespace AscendC;

constexpr MatmulConfig QBMM_CFG_C220_MDL =
    GetMDLConfig(false, false, 0, false, false, false, true, true, true, false, false, true);
constexpr uint16_t QBMM_TRANSPOSE_AIV_READY_FLAG = 14U;
constexpr uint16_t QBMM_TRANSPOSE_AIV_TO_AIC_FLAG = 15U;
constexpr uint16_t QBMM_MATMUL_AIC_TO_AIV_FLAG = 13U;
constexpr uint16_t QBMM_TRANSPOSE_AIV_FINISH_FLAG = 11U;
constexpr uint16_t QBMM_PACK_B_AIV_TO_AIC_FLAG = 10U;
constexpr uint16_t QBMM_TALL_AIC_ALL_DONE_FLAG = 8U;
constexpr uint16_t QBMM_PARTIAL_INIT_AIV_TO_AIC_FLAG = 9U;
constexpr IsResetLoad3dConfig QBMM_LOAD3D_CONFIG = {true, true};

template <const auto& MM_CFG = CFG_NORM>
class QuantBatchMatMulV3 {
public:
    __aicore__ inline QuantBatchMatMulV3() = default;

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out,
                                GM_ADDR workspace, const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessDirectStreamK();

    using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using CMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_CFG> mm;
    matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType,
                       QBMM_CFG_C220_MDL> directMmImpl_;

private:
    __aicore__ inline void ComputeTile(uint32_t tileIndex);
    __aicore__ inline void ApplyScale(GlobalTensor<int32_t>& mmOut, uint32_t mStart, uint32_t nStart,
                                      uint32_t curM, uint32_t curN);
    __aicore__ inline void ProcessFullStreamK();
    __aicore__ inline void ProcessDirectOutputParallel();
    __aicore__ inline void ComputeDirectPartial(GlobalTensor<int32_t>& partialGm,
                                                uint32_t mStart, uint32_t nStart,
                                                uint32_t curM, uint32_t curN,
                                                uint32_t kStart, uint32_t curK);
    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }
    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment) const
    {
        return (value + alignment - 1U) / alignment * alignment;
    }

    TQue<QuePosition::VECIN, 1> mmOutQueue_;
    TQue<QuePosition::VECIN, 1> bulkGatherQueue_;
    TQue<QuePosition::VECIN, 1> scaleQueue_;
    TQue<QuePosition::VECIN, 1> scalePrefetchQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> fp32Buffer_;

    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int8_t> x2Gm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<bfloat16_t> outGm_;
    GM_ADDR workspace_ = nullptr;

    uint32_t blockIdx_ = 0U;
    uint32_t blockNum_ = 0U;
    uint32_t m_ = 0U;
    uint32_t n_ = 0U;
    uint32_t k_ = 0U;
    uint32_t tileM_ = 0U;
    uint32_t tileN_ = 0U;
    uint32_t tileCountN_ = 0U;
    uint32_t tileCount_ = 0U;
    uint32_t vectorM_ = 0U;
    uint32_t directBaseM_ = 0U;
    uint32_t directBaseN_ = 0U;
    uint32_t streamKMode_ = 0U;
    uint32_t kSplitAlign_ = 256U;
    bool scaleIsScalar_ = false;
    bool useDirectStreamK_ = false;
    bool useBulkGather_ = false;
    uint64_t workspacePerCore_ = 0U;
};

template <const auto& MM_CFG = CFG_NORM>
class QuantBatchMatMulV3ScalarColumnTranspose {
public:
    using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
    using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
    using DirectCMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_CFG> mm;
    matmul::MatmulImpl<AMatmulType, BMatmulType, DirectCMatmulType, BiasMatmulType,
                       QBMM_CFG_C220_MDL> directMm_;

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out,
                                GM_ADDR workspace, const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe)
    {
        blockIdx_ = GetBlockIdx();
        blockNum_ = tilingData->usedCoreNum;
        outputElements_ = tilingData->m;
        k_ = tilingData->k;
        elementsPerWorker_ =
            ((outputElements_ + blockNum_ - 1U) / blockNum_ + 15U) / 16U * 16U;
        outputStart_ = blockIdx_ * elementsPerWorker_;
        activeElements_ = outputStart_ < outputElements_ ?
            Min(elementsPerWorker_, outputElements_ - outputStart_) : 0U;
        kSplitAlign_ = tilingData->kSplitAlign;
        workspacePerCore_ = tilingData->workspacePerCore;
        x1Gm_.SetGlobalBuffer((__gm__ int8_t*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ int8_t*)x2);
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale);
        pertokenScaleGm_.SetGlobalBuffer((__gm__ float*)pertokenScale);
        outGm_.SetGlobalBuffer((__gm__ bfloat16_t*)out);
        workspace_ = workspace;

        pipe->InitBuffer(mmOutQueue_, 1, elementsPerWorker_ * sizeof(int32_t));
        pipe->InitBuffer(partialQueue_, 1,
                         blockNum_ * elementsPerWorker_ * sizeof(int32_t));
        pipe->InitBuffer(pertokenQueue_, 1, elementsPerWorker_ * sizeof(float));
        pipe->InitBuffer(outputQueue_, 1, elementsPerWorker_ * sizeof(bfloat16_t));
        pipe->InitBuffer(fp32Buffer_, elementsPerWorker_ * sizeof(float));

        if ASCEND_IS_AIC {
            directMm_.SetSubBlockIdx(0U);
            directMm_.Init(&tilingData->matmulTiling, pipe);
            directMm_.SetOrgShape(1U, outputElements_, k_, k_, k_);
        }
    }

    __aicore__ inline void Process()
    {
        const uint64_t workspaceStride = workspacePerCore_ / sizeof(int32_t);
        GlobalTensor<int32_t> partialGm;
        partialGm.SetGlobalBuffer((__gm__ int32_t*)workspace_,
                                  static_cast<uint64_t>(blockNum_) * workspaceStride);

        const uint32_t kStart = static_cast<uint32_t>(
            (static_cast<uint64_t>(k_) * blockIdx_ / blockNum_) /
            kSplitAlign_ * kSplitAlign_);
        const uint32_t kEnd = blockIdx_ + 1U == blockNum_ ? k_ :
            static_cast<uint32_t>((static_cast<uint64_t>(k_) * (blockIdx_ + 1U) / blockNum_) /
                                  kSplitAlign_ * kSplitAlign_);
        const uint32_t splitK = kEnd - kStart;
        if ASCEND_IS_AIC {
            directMm_.SetSingleShape(1U, outputElements_, splitK);
            directMm_.SetTensorA(x2Gm_[kStart], false);
            directMm_.SetTensorB(x1Gm_[kStart], true);
            directMm_.IterateAll(
                partialGm[static_cast<uint64_t>(blockIdx_) * workspaceStride], false);
            CrossCoreSetFlag<2, PIPE_FIX>(QBMM_MATMUL_AIC_TO_AIV_FLAG);
            directMm_.End();
        } else {
            LocalTensor<float> pertokenLocal;
            float scalarScale = 0.0f;
            if (activeElements_ != 0U) {
                pertokenLocal = pertokenQueue_.AllocTensor<float>();
                DataCopy(pertokenLocal, pertokenScaleGm_[outputStart_], activeElements_);
                pertokenQueue_.EnQue(pertokenLocal);
                scalarScale = scaleGm_.GetValue(0);
            }
            CrossCoreWaitFlag(QBMM_MATMUL_AIC_TO_AIV_FLAG);
            CrossCoreSetFlag<0, PIPE_MTE2>(QBMM_TRANSPOSE_AIV_FINISH_FLAG);
            CrossCoreWaitFlag(QBMM_TRANSPOSE_AIV_FINISH_FLAG);
            if (activeElements_ == 0U) {
                return;
            }

            LocalTensor<int32_t> gathered = partialQueue_.AllocTensor<int32_t>();
            DataCopyParams copy{};
            copy.blockCount = static_cast<uint16_t>(blockNum_);
            copy.blockLen = static_cast<uint16_t>(activeElements_ * sizeof(int32_t) / 32U);
            copy.srcStride = static_cast<uint16_t>(
                (workspaceStride - activeElements_) * sizeof(int32_t) / 32U);
            copy.dstStride = 0U;
            DataCopy(gathered, partialGm[outputStart_], copy);
            partialQueue_.EnQue(gathered);
            gathered = partialQueue_.DeQue<int32_t>();
            LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
            Add(accLocal, gathered, gathered[activeElements_], activeElements_);
            for (uint32_t splitIndex = 2U; splitIndex < blockNum_; ++splitIndex) {
                Add(accLocal, accLocal, gathered[splitIndex * activeElements_], activeElements_);
            }
            PipeBarrier<PIPE_V>();
            pertokenLocal = pertokenQueue_.DeQue<float>();

            LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();
            LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
            Cast(fp32Local, accLocal, RoundMode::CAST_NONE, activeElements_);
            PipeBarrier<PIPE_V>();
            Muls(fp32Local, fp32Local, scalarScale, activeElements_);
            PipeBarrier<PIPE_V>();
            Mul(fp32Local, fp32Local, pertokenLocal, activeElements_);
            PipeBarrier<PIPE_V>();
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, activeElements_);

            outputQueue_.EnQue(outLocal);
            outLocal = outputQueue_.DeQue<bfloat16_t>();
            DataCopy(outGm_[outputStart_], outLocal, activeElements_);

            mmOutQueue_.FreeTensor(accLocal);
            partialQueue_.FreeTensor(gathered);
            pertokenQueue_.FreeTensor(pertokenLocal);
            outputQueue_.FreeTensor(outLocal);
        }
    }

private:
    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }
    TQue<QuePosition::VECIN, 1> mmOutQueue_;
    TQue<QuePosition::VECIN, 1> partialQueue_;
    TQue<QuePosition::VECIN, 1> pertokenQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> fp32Buffer_;
    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int8_t> x2Gm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<bfloat16_t> outGm_;
    GM_ADDR workspace_ = nullptr;
    uint32_t blockIdx_ = 0U;
    uint32_t blockNum_ = 0U;
    uint32_t outputElements_ = 0U;
    uint32_t elementsPerWorker_ = 0U;
    uint32_t outputStart_ = 0U;
    uint32_t activeElements_ = 0U;
    uint32_t k_ = 0U;
    uint32_t kSplitAlign_ = 256U;
    uint64_t workspacePerCore_ = 0U;
};


template <const auto& MM_CFG = CFG_NORM>
class QuantBatchMatMulV3NarrowTranspose {
public:
    using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
    using CMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType,
                       QBMM_CFG_C220_MDL> directMm_;

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out,
                                GM_ADDR workspace, const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe)
    {
        blockIdx_ = GetBlockIdx();
        blockNum_ = tilingData->usedCoreNum;
        originalN_ = tilingData->n;
        transposeM_ = tilingData->n;
        transposeN_ = tilingData->m;
        k_ = tilingData->k;
        outputElements_ = transposeM_ * transposeN_;
        rowStart_ = blockIdx_ * kPostRows;
        postRows_ = rowStart_ < transposeN_ ? Min(kPostRows, transposeN_ - rowStart_) : 0U;
        postElements_ = postRows_ * originalN_;
        usePartialReduction_ = transposeN_ > kPostRows;
        kSplitAlign_ = tilingData->kSplitAlign;
        workspacePerCore_ = tilingData->workspacePerCore;

        x1Gm_.SetGlobalBuffer((__gm__ int8_t*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ int8_t*)x2);
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale);
        pertokenScaleGm_.SetGlobalBuffer((__gm__ float*)pertokenScale);
        outGm_.SetGlobalBuffer((__gm__ bfloat16_t*)out);

        const uint64_t matmulWorkspaceBytes = static_cast<uint64_t>(blockNum_) * workspacePerCore_;
        partialGm_.SetGlobalBuffer((__gm__ int32_t*)workspace,
                                   static_cast<uint64_t>(blockNum_) * outputElements_);
        atomicGm_.SetGlobalBuffer((__gm__ int32_t*)(workspace + matmulWorkspaceBytes),
                                  outputElements_);
        transposeGm_.SetGlobalBuffer((__gm__ int8_t*)(
                                         workspace + matmulWorkspaceBytes +
                                         static_cast<uint64_t>(outputElements_) * sizeof(int32_t)),
                                     static_cast<uint64_t>(k_) * originalN_);

        pipe->InitBuffer(transposeInputBuffer_, kTransposeTileK * 32U * sizeof(int8_t));
        pipe->InitBuffer(transposeOutputBuffer_, kTransposeTileK * kMaxN * sizeof(int8_t));
        pipe->InitBuffer(offsetBuffer_, kPostRows * kMaxN * sizeof(uint32_t));
        pipe->InitBuffer(mmOutQueue_, 1, kPostRows * kMaxN * sizeof(int32_t));
        pipe->InitBuffer(pertokenQueue_, 1, kPostRows * sizeof(float));
        pipe->InitBuffer(scaleQueue_, 1, kMaxN * sizeof(float));
        if (usePartialReduction_) {
            pipe->InitBuffer(scaleBroadcastBuffer_, kPostRows * kMaxN * sizeof(float));
            pipe->InitBuffer(pertokenBroadcastBuffer_, kPostRows * kMaxN * sizeof(float));
            pipe->InitBuffer(partialQueue_, 1,
                             blockNum_ * kPostRows * kMaxN * sizeof(int32_t));
        }
        pipe->InitBuffer(outputQueue_, 1, kPostRows * kMaxN * sizeof(bfloat16_t));
        pipe->InitBuffer(fp32Buffer_, kPostRows * kMaxN * sizeof(float));

        if ASCEND_IS_AIC {
            directMm_.SetSubBlockIdx(0U);
            directMm_.Init(&tilingData->matmulTiling, pipe);
            directMm_.SetOrgShape(transposeM_, transposeN_, k_, k_, transposeN_);
        }
    }

    __aicore__ inline void Process()
    {
        const uint32_t kStart = static_cast<uint32_t>(
            (static_cast<uint64_t>(k_) * blockIdx_ / blockNum_) /
            kSplitAlign_ * kSplitAlign_);
        const uint32_t kEnd = blockIdx_ + 1U == blockNum_ ? k_ :
            static_cast<uint32_t>(
                (static_cast<uint64_t>(k_) * (blockIdx_ + 1U) / blockNum_) /
                kSplitAlign_ * kSplitAlign_);
        const uint32_t curK = kEnd - kStart;

        if ASCEND_IS_AIV {
            constexpr uint32_t kAtomicInitAlign = 8U;
            const uint32_t initStart = static_cast<uint32_t>(
                (static_cast<uint64_t>(outputElements_) * blockIdx_ / blockNum_) /
                kAtomicInitAlign * kAtomicInitAlign);
            const uint32_t initEnd = blockIdx_ + 1U == blockNum_ ? outputElements_ :
                static_cast<uint32_t>(
                    (static_cast<uint64_t>(outputElements_) * (blockIdx_ + 1U) / blockNum_) /
                    kAtomicInitAlign * kAtomicInitAlign);
            if (!usePartialReduction_) {
                InitOutput(atomicGm_[initStart], initEnd - initStart, static_cast<int32_t>(0));
            }
            TransposeInput(kStart, curK);
            if (!usePartialReduction_) {
                CrossCoreSetFlag<0, PIPE_MTE3>(QBMM_TRANSPOSE_AIV_READY_FLAG);
                CrossCoreWaitFlag(QBMM_TRANSPOSE_AIV_READY_FLAG);
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(QBMM_TRANSPOSE_AIV_TO_AIC_FLAG);
            if (postRows_ != 0U) {
                PreparePostProcess();
            }
        } else {
            CrossCoreWaitFlag(QBMM_TRANSPOSE_AIV_TO_AIC_FLAG);
        }

        if ASCEND_IS_AIC {
            directMm_.SetSingleShape(transposeM_, transposeN_, curK);
            directMm_.SetTensorA(transposeGm_[kStart], false);
            directMm_.SetTensorB(x1Gm_[kStart], true);
            if (usePartialReduction_) {
                directMm_.IterateAll(
                    partialGm_[static_cast<uint64_t>(blockIdx_) * outputElements_], false);
            } else {
                directMm_.IterateAll(atomicGm_, 1U);
            }
            CrossCoreSetFlag<2, PIPE_FIX>(QBMM_MATMUL_AIC_TO_AIV_FLAG);
            directMm_.End();
        } else {
            CrossCoreWaitFlag(QBMM_MATMUL_AIC_TO_AIV_FLAG);
            CrossCoreSetFlag<0, PIPE_MTE2>(QBMM_TRANSPOSE_AIV_FINISH_FLAG);
            CrossCoreWaitFlag(QBMM_TRANSPOSE_AIV_FINISH_FLAG);
            if (postRows_ != 0U) {
                PostProcess();
            }
        }
    }

private:
    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline void TransposeInput(uint32_t kStart, uint32_t curK)
    {
        LocalTensor<int8_t> inputLocal = transposeInputBuffer_.Get<int8_t>();
        LocalTensor<int8_t> columnLocal = transposeOutputBuffer_.Get<int8_t>();
        for (uint32_t tileOffset = 0U; tileOffset < curK; tileOffset += kTransposeTileK) {
            const uint32_t curTileK = Min(kTransposeTileK, curK - tileOffset);
            DataCopyExtParams paddedRows;
            paddedRows.blockCount = static_cast<uint16_t>(curTileK);
            paddedRows.blockLen = originalN_ * sizeof(int8_t);
            paddedRows.srcStride = 0U;
            paddedRows.dstStride = 0U;
            DataCopyPadExtParams<int8_t> noPad{false, 0U, 0U, 0};
            DataCopyPad(inputLocal,
                        x2Gm_[static_cast<uint64_t>(kStart + tileOffset) * originalN_],
                        paddedRows, noPad);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            uint64_t dstList[16];
            uint64_t srcLowList[16];
            uint64_t srcHighList[16];
            for (uint32_t lane = 0U; lane < 16U; ++lane) {
                dstList[lane] =
                    reinterpret_cast<uint64_t>(columnLocal[lane * kTransposeTileK].GetPhyAddr());
                srcLowList[lane] =
                    reinterpret_cast<uint64_t>(inputLocal[lane * 32U].GetPhyAddr());
                srcHighList[lane] =
                    reinterpret_cast<uint64_t>(inputLocal[(lane + 16U) * 32U].GetPhyAddr());
            }
            const uint8_t repeatTimes = static_cast<uint8_t>(curTileK / 32U);
            TransDataTo5HD<int8_t>(dstList, srcLowList,
                                   {false, false, repeatTimes, 1U, 32U});
            PipeBarrier<PIPE_V>();
            TransDataTo5HD<int8_t>(dstList, srcHighList,
                                   {true, false, repeatTimes, 1U, 32U});
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);

            DataCopyExtParams copyColumns;
            copyColumns.blockCount = static_cast<uint16_t>(originalN_);
            copyColumns.blockLen = curTileK * sizeof(int8_t);
            copyColumns.srcStride =
                (kTransposeTileK - curTileK) * sizeof(int8_t) / 32U;
            copyColumns.dstStride = (k_ - curTileK) * sizeof(int8_t);
            DataCopyPad(transposeGm_[kStart + tileOffset], columnLocal, copyColumns);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }

    __aicore__ inline void PreparePostProcess()
    {
        LocalTensor<float> pertokenLocal = pertokenQueue_.AllocTensor<float>();
        DataCopy(pertokenLocal, pertokenScaleGm_[rowStart_], postRows_);
        pertokenQueue_.EnQue(pertokenLocal);
        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        DataCopyExtParams copy{};
        copy.blockCount = 1U;
        copy.blockLen = originalN_ * sizeof(float);
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        DataCopyPad(scaleLocal, scaleGm_, copy, pad);
        scaleQueue_.EnQue(scaleLocal);
        if (usePartialReduction_) {
            scaleLocal = scaleQueue_.DeQue<float>();
            pertokenLocal = pertokenQueue_.DeQue<float>();
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            LocalTensor<float> scaleBroadcast = scaleBroadcastBuffer_.Get<float>();
            LocalTensor<float> tokenBroadcast = pertokenBroadcastBuffer_.Get<float>();
            for (uint32_t column = 0U; column < originalN_; ++column) {
                Duplicate(scaleBroadcast[column * postRows_], scaleLocal.GetValue(column), postRows_);
                Muls(tokenBroadcast[column * postRows_], pertokenLocal, 1.0f, postRows_);
            }
            PipeBarrier<PIPE_V>();
            pertokenQueue_.FreeTensor(pertokenLocal);
            scaleQueue_.FreeTensor(scaleLocal);
        }

        LocalTensor<uint32_t> outputOffsets = offsetBuffer_.Get<uint32_t>();
        const bool isPowerOfTwoN = (originalN_ & (originalN_ - 1U)) == 0U;
        if (isPowerOfTwoN) {
            uint32_t nShift = 0U;
            for (uint32_t value = originalN_; value > 1U; value >>= 1U) {
                ++nShift;
            }
            LocalTensor<int32_t> rowIndices = fp32Buffer_.Get<int32_t>();
            LocalTensor<int32_t> offsetIndices = outputOffsets.template ReinterpretCast<int32_t>();
            CreateVecIndex(offsetIndices, static_cast<int32_t>(0), postElements_);
            PipeBarrier<PIPE_V>();
            ShiftRight(rowIndices, offsetIndices, static_cast<int32_t>(nShift), postElements_);
            PipeBarrier<PIPE_V>();
            Muls(offsetIndices, offsetIndices,
                 static_cast<int32_t>(postRows_ * sizeof(float)), postElements_);
            Muls(rowIndices, rowIndices,
                 static_cast<int32_t>((1 - static_cast<int32_t>(postElements_)) * sizeof(float)),
                 postElements_);
            PipeBarrier<PIPE_V>();
            Add(offsetIndices, offsetIndices, rowIndices, postElements_);
        } else {
            for (uint32_t row = 0U; row < postRows_; ++row) {
                for (uint32_t column = 0U; column < originalN_; ++column) {
                    outputOffsets.SetValue(row * originalN_ + column,
                        (column * postRows_ + row) * sizeof(float));
                }
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PostProcess()
    {
        LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
        DataCopyParams copy{};
        copy.blockCount = static_cast<uint16_t>(originalN_);
        copy.blockLen = static_cast<uint16_t>(postRows_ * sizeof(int32_t) / 32U);
        copy.srcStride = static_cast<uint16_t>(
            (transposeN_ - postRows_) * sizeof(int32_t) / 32U);
        copy.dstStride = 0U;
        if (usePartialReduction_) {
            copy.blockCount = static_cast<uint16_t>(blockNum_ * originalN_);
            LocalTensor<int32_t> gathered = partialQueue_.AllocTensor<int32_t>();
            DataCopy(gathered, partialGm_[rowStart_], copy);
            partialQueue_.EnQue(gathered);
            gathered = partialQueue_.DeQue<int32_t>();
            Add(accLocal, gathered, gathered[postElements_], postElements_);
            for (uint32_t split = 2U; split < blockNum_; ++split) {
                Add(accLocal, accLocal, gathered[split * postElements_], postElements_);
            }
            PipeBarrier<PIPE_V>();
            partialQueue_.FreeTensor(gathered);
        } else {
            DataCopy(accLocal, atomicGm_[rowStart_], copy);
            mmOutQueue_.EnQue(accLocal);
            accLocal = mmOutQueue_.DeQue<int32_t>();
        }
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();
        Cast(fp32Local, accLocal, RoundMode::CAST_NONE, postElements_);
        PipeBarrier<PIPE_V>();
        if (usePartialReduction_) {
            Mul(fp32Local, fp32Local, scaleBroadcastBuffer_.Get<float>(), postElements_);
            PipeBarrier<PIPE_V>();
            Mul(fp32Local, fp32Local, pertokenBroadcastBuffer_.Get<float>(), postElements_);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<float> pertokenLocal = pertokenQueue_.DeQue<float>();
            LocalTensor<float> scaleLocal = scaleQueue_.DeQue<float>();
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            for (uint32_t column = 0U; column < originalN_; ++column) {
                Muls(fp32Local[column * postRows_], fp32Local[column * postRows_],
                     scaleLocal.GetValue(column), postRows_);
                PipeBarrier<PIPE_V>();
                Mul(fp32Local[column * postRows_], fp32Local[column * postRows_],
                    pertokenLocal, postRows_);
            }
            PipeBarrier<PIPE_V>();
            pertokenQueue_.FreeTensor(pertokenLocal);
            scaleQueue_.FreeTensor(scaleLocal);
        }
        Gather(accLocal.template ReinterpretCast<float>(), fp32Local,
               offsetBuffer_.Get<uint32_t>(), 0U, postElements_);
        PipeBarrier<PIPE_V>();

        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        Cast(outLocal, accLocal.template ReinterpretCast<float>(), RoundMode::CAST_RINT,
             postElements_);
        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopy(outGm_[static_cast<uint64_t>(rowStart_) * originalN_],
                 outLocal, postElements_);
        outputQueue_.FreeTensor(outLocal);
        mmOutQueue_.FreeTensor(accLocal);
    }

    // A 16-row slice is DMA-aligned for every supported BF16 column count.
    static constexpr uint32_t kPostRows = 16U;
    static constexpr uint32_t kMaxN = 16U;
    static constexpr uint32_t kTransposeTileK = 2048U;
    TBuf<TPosition::VECCALC> transposeInputBuffer_;
    TBuf<TPosition::VECCALC> transposeOutputBuffer_;
    TBuf<TPosition::VECCALC> offsetBuffer_;
    TQue<QuePosition::VECIN, 1> mmOutQueue_;
    TQue<QuePosition::VECIN, 1> pertokenQueue_;
    TQue<QuePosition::VECIN, 1> scaleQueue_;
    TQue<QuePosition::VECIN, 1> partialQueue_;
    TBuf<TPosition::VECCALC> scaleBroadcastBuffer_;
    TBuf<TPosition::VECCALC> pertokenBroadcastBuffer_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> fp32Buffer_;
    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int8_t> x2Gm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<bfloat16_t> outGm_;
    GlobalTensor<int32_t> atomicGm_;
    GlobalTensor<int32_t> partialGm_;
    GlobalTensor<int8_t> transposeGm_;
    uint32_t blockIdx_ = 0U;
    uint32_t blockNum_ = 0U;
    uint32_t originalN_ = 0U;
    uint32_t transposeM_ = 0U;
    uint32_t transposeN_ = 0U;
    uint32_t rowStart_ = 0U;
    uint32_t postRows_ = 0U;
    bool usePartialReduction_ = false;
    uint32_t postElements_ = 0U;
    uint32_t k_ = 0U;
    uint32_t outputElements_ = 0U;
    uint32_t kSplitAlign_ = 128U;
    uint64_t workspacePerCore_ = 0U;
};

// Stream-K implementation for asymmetric outputs.  The smaller operand of
// each K slice remains in L1 while the larger operand is streamed in panels.
// All dimensions used below come from tiling data; the compile-time bounds
// only describe the on-chip storage capacity of this schedule.
template <bool TALL_OUTPUT, bool TWO_AIV = false, bool MEDIUM_TALL = false,
          bool MEDIUM_WIDE = false, bool LARGE_TALL = false>
class QuantBatchMatMulV3AsymmetricStreamK {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                GM_ADDR pertokenScale, GM_ADDR out,
                                GM_ADDR workspace,
                                const QuantBatchMatMulV3TilingData* tilingData,
                                TPipe* pipe)
    {
        const uint32_t physicalBlockIdx = GetBlockIdx();
        blockIdx_ = physicalBlockIdx;
        vectorBlockIdx_ = physicalBlockIdx;
        if ASCEND_IS_AIV {
            if constexpr (TWO_AIV) {
                blockIdx_ = physicalBlockIdx / 2U;
            }
        }
        blockNum_ = tilingData->usedCoreNum;
        m_ = tilingData->m;
        n_ = tilingData->n;
        k_ = tilingData->k;
        scaleIsScalar_ = tilingData->scaleIsScalar != 0U;
        paddedM_ = AlignUp(m_, kCubeBlock);
        paddedN_ = AlignUp(n_, kCubeBlock);
        paddedBCols_ = AlignUp(n_, kInt8C0);
        const uint32_t vectorWorkers = TWO_AIV ?
            2U * blockNum_ : kVectorWorkers;
        rowsPerWorker_ =
            (m_ + vectorWorkers - 1U) / vectorWorkers;
        partialStride_ = LARGE_TALL ? 256U * paddedN_ :
            (TALL_OUTPUT ? kTallMaxM * paddedN_ : paddedM_ * paddedN_);
        const uint32_t kSplitAlign = tilingData->kSplitAlign;
        kStart_ = static_cast<uint32_t>(
            (static_cast<uint64_t>(k_) * blockIdx_ / blockNum_) /
            kSplitAlign * kSplitAlign);
        kEnd_ = blockIdx_ + 1U == blockNum_ ? k_ :
            static_cast<uint32_t>(
                (static_cast<uint64_t>(k_) * (blockIdx_ + 1U) / blockNum_) /
                kSplitAlign * kSplitAlign);
        curK_ = kEnd_ - kStart_;
        splitKCapacity_ = AlignUp(curK_, kInt8C0);
        panelK_ = static_cast<uint32_t>(tilingData->ubFactor);
        usePackedTallB_ = TALL_OUTPUT &&
            tilingData->useDirectStreamK == 4U;
        usePackedWideB_ = !TALL_OUTPUT &&
            tilingData->useDirectStreamK == 5U;
        packedBBufferBytes_ = TWO_AIV ? 65536U : 57344U;
        if (usePackedWideB_ && blockNum_ <= 20U &&
            paddedBCols_ <= 224U) {
            packedBBufferBytes_ = 67584U;
        } else if (usePackedWideB_) {
            packedBBufferBytes_ = 61440U;
        }
        useRawTallA_ = TALL_OUTPUT &&
            tilingData->useDirectStreamK == 3U;
        x1Gm_.SetGlobalBuffer((__gm__ int8_t*)x1);
        x1BaseAddr_ = x1;
        workspaceBaseAddr_ = workspace;
        x2Gm_.SetGlobalBuffer((__gm__ int8_t*)x2);
        if constexpr (!TALL_OUTPUT) {
            x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_LAST);
        }
        if (!useRawTallA_) {
            x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_LAST);
        }
        scaleGm_.SetGlobalBuffer((__gm__ float*)scale);
        pertokenScaleGm_.SetGlobalBuffer((__gm__ float*)pertokenScale);
        outGm_.SetGlobalBuffer((__gm__ bfloat16_t*)out);
        partialGm_.SetGlobalBuffer((__gm__ int32_t*)workspace,
                                   static_cast<uint64_t>(blockNum_) *
                                       partialStride_);
        if (usePackedTallB_ || usePackedWideB_) {
            const uint32_t align = tilingData->kSplitAlign;
            const uint32_t maximumK = AlignUp(
                (k_ + blockNum_ - 1U) / blockNum_, align);
            packedBStride_ = maximumK * paddedBCols_;
            const uint64_t partialBytes =
                static_cast<uint64_t>(blockNum_) *
                tilingData->workspacePerCore;
            packedBGm_.SetGlobalBuffer(
                (__gm__ int8_t*)(workspace + partialBytes),
                static_cast<uint64_t>(blockNum_) * packedBStride_);
        }

        if ASCEND_IS_AIC {
            if constexpr (TALL_OUTPUT) {
                const uint32_t aL1Elements = useRawTallA_ ?
                    paddedM_ * splitKCapacity_ :
                    2U * ((LARGE_TALL ? 64U :
                           (MEDIUM_TALL ? 80U : paddedM_))) * panelK_;
                pipe->InitBuffer(inputABuffer_,
                                 aL1Elements * sizeof(int8_t));
                pipe->InitBuffer(inputBBuffer_,
                                 splitKCapacity_ * paddedBCols_ * sizeof(int8_t));
                pipe->InitBuffer(inputAL0Buffer_,
                                 (LARGE_TALL ? 2U * 64U : kTallMaxM) *
                                     kCubeKTile * sizeof(int8_t));
                pipe->InitBuffer(inputBL0Buffer_,
                                 2U * kCubeKTile * kTallMaxBCols * sizeof(int8_t));
                pipe->InitBuffer(outputL0Buffer_,
                                 kTallMaxM * kTallMaxN * sizeof(int32_t));
            } else {
                pipe->InitBuffer(inputABuffer_,
                                 paddedM_ * splitKCapacity_ * sizeof(int8_t));
                pipe->InitBuffer(inputBBuffer_,
                                 2U * panelK_ * paddedBCols_ * sizeof(int8_t));
                pipe->InitBuffer(inputAL0Buffer_,
                                 2U * kWideMaxM * kCubeKTile * sizeof(int8_t));
                pipe->InitBuffer(inputBL0Buffer_,
                                 2U * kCubeKTile * kWideMainN * sizeof(int8_t));
                pipe->InitBuffer(outputL0Buffer_,
                                 kWideMaxM * kWideMaxN * sizeof(int32_t));
            }
        } else {
            const uint32_t workerElements =
                rowsPerWorker_ * paddedN_;
            pipe->InitBuffer(accQueue_, 1,
                             workerElements * sizeof(int32_t));
            pipe->InitBuffer(partialQueue_, 1,
                             (kGroupedPartials ? kAtomicGroups : blockNum_) *
                                 workerElements * sizeof(int32_t));
            pipe->InitBuffer(scaleQueue_, 1,
                             kWideMaxN * sizeof(float));
            pipe->InitBuffer(outputQueue_, 1,
                             workerElements * sizeof(bfloat16_t));
            pipe->InitBuffer(fp32Buffer_,
                             workerElements * sizeof(float));
            pipe->InitBuffer(combinedScaleBuffer_,
                             workerElements * sizeof(float));
            pipe->InitBuffer(pertokenBroadcastBuffer_,
                             (LARGE_TALL ? rowsPerWorker_ : workerElements) * sizeof(float));
            if (usePackedTallB_ || usePackedWideB_) {
                pipe->InitBuffer(rawBBuffer_,
                                 packedBBufferBytes_);
                pipe->InitBuffer(packedBBuffer_,
                                 packedBBufferBytes_);
                pipe->InitBuffer(gatherOffsetBuffer_,
                                 (paddedBCols_ / kInt8C0) *
                                     kGatherRows * kInt8C0 *
                                     sizeof(uint32_t) /
                                     sizeof(uint32_t));
            }
        }
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> combinedScale;
        if ASCEND_IS_AIC {
            if (usePackedTallB_) {
                CrossCoreWaitFlag(QBMM_PACK_B_AIV_TO_AIC_FLAG);
            }
            if constexpr (TALL_OUTPUT) {
                if constexpr (LARGE_TALL) {
                    ComputeResidentTallOutput();
                } else if constexpr (MEDIUM_TALL) {
                    ComputeResidentTallOutput();
                } else {
                    ComputeTallOutput();
                }
            } else {
                ComputeWideOutput();
            }
            if constexpr (TALL_OUTPUT && !TWO_AIV) {
                SyncAll<false>();
            } else {
                CrossCoreSetFlag<2, PIPE_FIX>(
                    QBMM_MATMUL_AIC_TO_AIV_FLAG);
            }
        } else {
            if (usePackedTallB_ || usePackedWideB_) {
                PackB();
                if (usePackedTallB_) {
                    CrossCoreSetFlag<2, PIPE_MTE3>(
                        QBMM_PACK_B_AIV_TO_AIC_FLAG);
                }
            }
            if constexpr (kGroupedPartials) {
                const uint32_t rowStart = vectorBlockIdx_ * rowsPerWorker_;
                if (rowStart < m_) {
                    const uint32_t elemCount = Min(rowsPerWorker_, m_ - rowStart) * paddedN_;
                    LocalTensor<int32_t> zeros =
                        fp32Buffer_.Get<float>().template ReinterpretCast<int32_t>();
                    Duplicate(zeros, 0, elemCount);
                    const TEventID vToMte3 =
                        GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
                    SetFlag<HardEvent::V_MTE3>(vToMte3);
                    WaitFlag<HardEvent::V_MTE3>(vToMte3);
                    for (uint32_t group = 0U; group < kAtomicGroups; ++group) {
                        DataCopy(partialGm_[static_cast<uint64_t>(group) * partialStride_ +
                                             static_cast<uint64_t>(rowStart) * paddedN_],
                                 zeros, elemCount);
                    }
                    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(vToMte3);
                }
                SyncAll();
                CrossCoreSetFlag<2, PIPE_MTE3>(QBMM_PARTIAL_INIT_AIV_TO_AIC_FLAG);
            }
            combinedScale = PrepareWideScale();
            if constexpr (TALL_OUTPUT && !TWO_AIV) {
                SyncAll<false>();
            } else {
                CrossCoreWaitFlag(QBMM_MATMUL_AIC_TO_AIV_FLAG);
                SyncAll();
            }
            const uint32_t rowStart = vectorBlockIdx_ * rowsPerWorker_;
            if (rowStart < m_) {
                if constexpr (TALL_OUTPUT) {
                    PostProcessTall(combinedScale);
                } else {
                    PostProcessWide(combinedScale);
                }
            }
        }
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t value,
                                       uint32_t alignment) const
    {
        return (value + alignment - 1U) / alignment * alignment;
    }

    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t PanelOffset(uint32_t panelIndex,
                                           uint32_t panelCount,
                                           uint32_t panelCapacity) const
    {
        const uint32_t remainder = curK_ % panelCapacity;
        if (panelIndex + 1U == panelCount && remainder != 0U &&
            remainder < kMinNd2NzK) {
            return (curK_ - kMinNd2NzK) / kInt8C0 * kInt8C0;
        }
        return panelIndex * panelCapacity;
    }

    __aicore__ inline uint32_t PanelSize(uint32_t panelIndex,
                                         uint32_t panelCount,
                                         uint32_t panelCapacity) const
    {
        const uint32_t begin = PanelOffset(panelIndex, panelCount, panelCapacity);
        const uint32_t end = panelIndex + 1U < panelCount ?
            PanelOffset(panelIndex + 1U, panelCount, panelCapacity) : curK_;
        return end - begin;
    }

    __aicore__ inline void PackB()
    {
        LocalTensor<int8_t> raw = rawBBuffer_.Get<int8_t>();
        LocalTensor<int8_t> packed = packedBBuffer_.Get<int8_t>();
        LocalTensor<uint32_t> rawWords =
            raw.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> packedWords =
            packed.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offsets =
            gatherOffsetBuffer_.Get<uint32_t>();
        LocalTensor<int32_t> signedOffsets =
            offsets.ReinterpretCast<int32_t>();
        const uint32_t wordsPerRow = n_ / sizeof(uint32_t);
        const uint32_t nBlockCount = paddedBCols_ / kInt8C0;
        const uint32_t chunkRows =
            packedBBufferBytes_ / paddedBCols_ /
                kInt8C0 * kInt8C0;
        constexpr uint32_t wordsPerBlock =
            kInt8C0 / sizeof(uint32_t);
        constexpr uint32_t offsetsPerBlock =
            kGatherRows * wordsPerBlock;
        LocalTensor<int32_t> rowOffsets = packed.template ReinterpretCast<int32_t>();
        CreateVecIndex(signedOffsets, static_cast<int32_t>(0), offsetsPerBlock);
        PipeBarrier<PIPE_V>();
        ShiftRight(rowOffsets, signedOffsets, static_cast<int32_t>(3), offsetsPerBlock);
        Muls(signedOffsets, signedOffsets, static_cast<int32_t>(sizeof(uint32_t)), offsetsPerBlock);
        PipeBarrier<PIPE_V>();
        Muls(rowOffsets, rowOffsets, static_cast<int32_t>(n_ - kInt8C0), offsetsPerBlock);
        PipeBarrier<PIPE_V>();
        Add(signedOffsets, signedOffsets, rowOffsets, offsetsPerBlock);
        PipeBarrier<PIPE_V>();
        for (uint32_t nBlock = 1U; nBlock < nBlockCount;
             ++nBlock) {
            Adds(signedOffsets[nBlock * offsetsPerBlock],
                 signedOffsets, static_cast<int32_t>(nBlock * kInt8C0),
                 offsetsPerBlock);
        }
        // The raw UB allocation is sized for padded columns.  Extra columns
        // may read that slack, but only the logical N columns are written out.
        PipeBarrier<PIPE_ALL>();
        const TEventID mte2ToV =
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
        const TEventID vToMte3 =
            GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
        const TEventID mte3ToMte2 =
            GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
        const uint32_t midpoint = TWO_AIV ?
            AlignUp((curK_ + 1U) / 2U, kInt8C0) : curK_;
        const uint32_t lane = TWO_AIV ? vectorBlockIdx_ % 2U : 0U;
        const uint32_t firstRow = lane == 0U ? 0U : midpoint;
        const uint32_t endRow = lane == 0U ? midpoint : curK_;
        const uint32_t workPanelCount = usePackedWideB_ ?
            (curK_ + panelK_ - 1U) / panelK_ : 1U;
        for (uint32_t panel = 0U; panel < workPanelCount;
             ++panel) {
            const uint32_t panelBegin = usePackedWideB_ ?
                panel * panelK_ : 0U;
            const uint32_t panelEnd = usePackedWideB_ ?
                Min(curK_, panelBegin + panelK_) : curK_;
            const uint32_t workBegin = firstRow > panelBegin ?
                firstRow : panelBegin;
            const uint32_t workEnd = endRow < panelEnd ?
                endRow : panelEnd;
            bool hasPreviousWrite = false;
            for (uint32_t row = workBegin; row < workEnd;
                 row += chunkRows) {
            const uint32_t rows = Min(chunkRows, workEnd - row);
            const uint32_t packedRows = AlignUp(rows, kInt8C0);
            if (hasPreviousWrite) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            }
            const uint32_t rawBytes = rows * n_;
            if (packedRows != rows) {
                const uint32_t alignedBytes =
                    rawBytes / kDmaBlockBytes * kDmaBlockBytes;
                Duplicate(rawWords[alignedBytes / sizeof(uint32_t)],
                          static_cast<uint32_t>(0),
                          (packedRows * n_ - alignedBytes) /
                              sizeof(uint32_t));
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams tailCopy{};
                tailCopy.blockCount = 1U;
                tailCopy.blockLen = rawBytes;
                DataCopyPadExtParams<int8_t> tailPad{
                    true, 0U,
                    static_cast<uint8_t>(
                        AlignUp(rawBytes, kDmaBlockBytes) - rawBytes),
                    0};
                DataCopyPad(
                    raw,
                    x2Gm_[static_cast<uint64_t>(kStart_ + row) * n_],
                    tailCopy, tailPad);
            } else {
                DataCopy(
                    raw,
                    x2Gm_[static_cast<uint64_t>(kStart_ + row) * n_],
                    rawBytes);
            }
            SetFlag<HardEvent::MTE2_V>(mte2ToV);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV);

            for (uint32_t nBlock = 0U;
                 nBlock < nBlockCount; ++nBlock) {
                const uint32_t blockWords =
                    nBlock * packedRows * kInt8C0 /
                        sizeof(uint32_t);
                const uint32_t offsetBase =
                    nBlock * kGatherRows * kInt8C0 /
                        sizeof(uint32_t);
                for (uint32_t group = 0U; group < packedRows;
                     group += kGatherRows) {
                    Gather(
                        packedWords[blockWords +
                                    group * kInt8C0 /
                                        sizeof(uint32_t)],
                        rawWords[group * wordsPerRow],
                        offsets[offsetBase], 0U,
                        Min(kGatherRows, packedRows - group) * kInt8C0 /
                            sizeof(uint32_t));
                }
            }
            SetFlag<HardEvent::V_MTE3>(vToMte3);
            WaitFlag<HardEvent::V_MTE3>(vToMte3);
            for (uint32_t nBlock = 0U;
                 nBlock < nBlockCount; ++nBlock) {
                DataCopy(
                    packedBGm_[static_cast<uint64_t>(blockIdx_) *
                                   packedBStride_ +
                               static_cast<uint64_t>(nBlock) *
                                   splitKCapacity_ * kInt8C0 +
                               static_cast<uint64_t>(row) * kInt8C0],
                    packed[static_cast<uint64_t>(nBlock) *
                           packedRows * kInt8C0],
                    packedRows * kInt8C0);
            }
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            hasPreviousWrite = true;
            }
            if (hasPreviousWrite) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            }
            if (usePackedWideB_) {
                CrossCoreSetFlag<2, PIPE_MTE3>(
                    QBMM_PACK_B_AIV_TO_AIC_FLAG);
            }
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(mte2ToV);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(vToMte3);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2);
    }

    __aicore__ inline void CopyTallB(const LocalTensor<int8_t>& bL1)
    {
        if (usePackedTallB_) {
            DataCopyParams copy{};
            copy.blockCount = 1U;
            copy.blockLen = static_cast<uint16_t>(
                curK_ * kInt8C0 / kDmaBlockBytes);
            for (uint32_t nBlock = 0U;
                 nBlock < paddedBCols_ / kInt8C0; ++nBlock) {
                DataCopy(
                    bL1[static_cast<uint64_t>(nBlock) *
                         splitKCapacity_ * kInt8C0],
                    packedBGm_[static_cast<uint64_t>(blockIdx_) *
                                   packedBStride_ +
                               static_cast<uint64_t>(nBlock) *
                                   splitKCapacity_ * kInt8C0],
                    copy);
            }
            return;
        }
        Nd2NzParams copy{};
        copy.ndNum = 1U;
        copy.nValue = curK_;
        copy.dValue = n_;
        copy.srcNdMatrixStride = 0U;
        copy.srcDValue = n_;
        copy.dstNzC0Stride = splitKCapacity_;
        copy.dstNzNStride = 1U;
        copy.dstNzMatrixStride = 0U;
        if constexpr (LARGE_TALL || MEDIUM_TALL) {
            for (uint32_t kOffset = 0U; kOffset < curK_;
                 kOffset += kTallBChunkRows) {
                copy.nValue = Min(kTallBChunkRows, curK_ - kOffset);
                DataCopy(
                    bL1[static_cast<uint64_t>(kOffset) * kInt8C0],
                    x2Gm_[static_cast<uint64_t>(kStart_ + kOffset) * n_],
                    copy);
            }
        } else {
            DataCopy(bL1, x2Gm_[static_cast<uint64_t>(kStart_) * n_],
                     copy);
        }
    }

    __aicore__ inline void CopyTallAPanel(
        const LocalTensor<int8_t>& aL1, uint32_t kOffset, uint32_t panelK)
    {
        Nd2NzParams copy{};
        copy.ndNum = 1U;
        copy.nValue = m_;
        copy.dValue = panelK;
        copy.srcNdMatrixStride = 0U;
        copy.srcDValue = k_;
        copy.dstNzC0Stride = paddedM_;
        copy.dstNzNStride = 1U;
        copy.dstNzMatrixStride = 0U;
        DataCopy(aL1, x1Gm_[kStart_ + kOffset], copy);
    }

    __aicore__ inline void CopyTallARaw(
        const LocalTensor<int8_t>& aL1)
    {
        DataCopyParams copy{};
        copy.blockCount = static_cast<uint16_t>(m_);
        copy.blockLen = static_cast<uint16_t>(curK_ / kDmaBlockBytes);
        copy.srcStride = static_cast<uint16_t>(
            (k_ - curK_) / kDmaBlockBytes);
        copy.dstStride = static_cast<uint16_t>(
            (splitKCapacity_ - curK_) / kDmaBlockBytes);
        DataCopy(aL1, x1Gm_[kStart_], copy);
    }

    __aicore__ inline void LoadTallA(
        const LocalTensor<int8_t>& aL0, const LocalTensor<int8_t>& aL1,
        uint32_t kOffset, uint32_t tileK, uint32_t mStart,
        uint32_t actualM)
    {
        LoadData2DParams load{};
        load.repeatTimes = tileK / kInt8C0;
        load.srcStride = paddedM_ / kCubeBlock;
        load.dstGap = 0U;
        load.ifTranspose = false;
        const uint32_t mBlocks = AlignUp(actualM, kCubeBlock) / kCubeBlock;
        const uint32_t firstMBlock = mStart / kCubeBlock;
        for (uint32_t mBlock = 0U; mBlock < mBlocks; ++mBlock) {
            LoadData(
                aL0[static_cast<uint64_t>(mBlock) * kCubeBlock * tileK],
                aL1[static_cast<uint64_t>(kOffset) * paddedM_ +
                    static_cast<uint64_t>(firstMBlock + mBlock) *
                        kCubeBlock * kInt8C0],
                load);
        }
    }

    __aicore__ inline void LoadTallARaw(
        const LocalTensor<int8_t>& aL0, const LocalTensor<int8_t>& aL1,
        uint32_t kOffset, uint32_t tileK, uint32_t mStart,
        uint32_t actualM)
    {
        LoadData3DParamsV2<int8_t> load{};
        load.l1H = static_cast<uint16_t>(
            AlignUp(actualM, kCubeBlock) / kCubeBlock);
        load.l1W = static_cast<uint16_t>(kCubeBlock);
        load.padList[0] = 0U;
        load.padList[1] = 0U;
        load.padList[2] = 0U;
        load.padList[3] = 255U;
        load.mExtension = static_cast<uint16_t>(actualM);
        load.kExtension = static_cast<uint16_t>(tileK);
        load.mStartPt = 0U;
        load.kStartPt = 0U;
        load.strideW = 1U;
        load.strideH = 1U;
        load.filterW = 1U;
        load.filterSizeW = false;
        load.filterH = 1U;
        load.filterSizeH = false;
        load.dilationFilterW = 1U;
        load.dilationFilterH = 1U;
        load.enTranspose = 0U;
        load.fMatrixCtrl = 0U;
        load.channelSize = static_cast<uint16_t>(splitKCapacity_);
        LoadData<int8_t, QBMM_LOAD3D_CONFIG>(
            aL0,
            aL1[static_cast<uint64_t>(mStart) * splitKCapacity_ +
                kOffset],
            load);
    }

    __aicore__ inline void LoadTallB(
        const LocalTensor<int8_t>& bL0, const LocalTensor<int8_t>& bL1,
        uint32_t kOffset, uint32_t tileK)
    {
        LoadData2dTransposeParams load{};
        if (MEDIUM_TALL && paddedN_ % kInt8C0 == 0U) {
            // Complete column blocks allow K repeats in one transpose load.
            // The K-major path below preserves overlap ordering for N tails.
            load.repeatTimes = tileK / kInt8C0;
            load.srcStride = 1U;
            load.dstGap = paddedN_ / kCubeBlock - 1U;
            load.dstFracGap = 0U;
            for (uint32_t nBlock = 0U; nBlock < paddedBCols_ / kInt8C0; ++nBlock) {
                LoadDataWithTranspose(
                    bL0[static_cast<uint64_t>(nBlock) * kInt8C0 * kInt8C0],
                    bL1[(static_cast<uint64_t>(nBlock) * splitKCapacity_ + kOffset) *
                          kInt8C0], load);
            }
        } else {
            load.repeatTimes = paddedBCols_ / kInt8C0;
            load.srcStride = splitKCapacity_ / kInt8C0;
            load.dstGap = 1U;
            load.dstFracGap = 0U;
            for (uint32_t kBlock = 0U; kBlock < tileK / kInt8C0; ++kBlock) {
                LoadDataWithTranspose(
                    bL0[static_cast<uint64_t>(kBlock) * paddedN_ * kInt8C0],
                    bL1[static_cast<uint64_t>(kOffset + kBlock * kInt8C0) *
                          kInt8C0],
                    load);
            }
        }
    }

    __aicore__ inline void ComputeTallOutput(bool loadB = true)
    {
        LocalTensor<int8_t> aL1Base = inputABuffer_.Get<int8_t>();
        LocalTensor<int8_t> bL1 = inputBBuffer_.Get<int8_t>();
        LocalTensor<int8_t> aL0Base = inputAL0Buffer_.Get<int8_t>();
        LocalTensor<int8_t> bL0Base = inputBL0Buffer_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = outputL0Buffer_.Get<int32_t>();
        const uint32_t secondM = m_ - kTallFirstM;

        const TEventID mte2ToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>()};
        const TEventID mte1ToMte2[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>()};
        const TEventID mte1ToM[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>()};
        const TEventID mToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>()};
        const TEventID mToFix = GetTPipePtr()->AllocEventID<HardEvent::M_FIX>();
        if (loadB) {
            CopyTallB(bL1);
        }

        uint32_t globalKTile = 0U;
        const uint32_t panelCount =
            (curK_ + panelK_ - 1U) / panelK_;
        const uint32_t firstOffset = PanelOffset(0U, panelCount, panelK_);
        if (useRawTallA_) {
            CopyTallARaw(aL1Base);
        } else {
            CopyTallAPanel(aL1Base, firstOffset,
                           PanelSize(0U, panelCount, panelK_));
        }
        SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[0]);

        for (uint32_t panel = 0U; panel < panelCount; ++panel) {
            const uint32_t ping = panel & 1U;
            const uint32_t panelOffset =
                PanelOffset(panel, panelCount, panelK_);
            const uint32_t panelK =
                PanelSize(panel, panelCount, panelK_);
            if (!useRawTallA_ || panel == 0U) {
                WaitFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[ping]);
            }
            if (!useRawTallA_ && panel + 1U < panelCount) {
                const uint32_t pong = ping ^ 1U;
                const uint32_t nextOffset =
                    PanelOffset(panel + 1U, panelCount, panelK_);
                if (panel + 1U >= 2U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[pong]);
                }
                CopyTallAPanel(
                    aL1Base[static_cast<uint64_t>(pong) *
                              paddedM_ * panelK_],
                    nextOffset,
                    PanelSize(panel + 1U, panelCount, panelK_));
                SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[pong]);
            }

            LocalTensor<int8_t> aL1 =
                useRawTallA_ ? aL1Base :
                aL1Base[static_cast<uint64_t>(ping) *
                          paddedM_ * panelK_];
            const uint32_t aPanelOffset =
                useRawTallA_ ? panelOffset : 0U;
            const uint32_t firstTileK =
                AlignUp(Min(kCubeKTile, panelK), kInt8C0);
            const uint32_t firstB = globalKTile & 1U;
            if (useRawTallA_) {
                LoadTallARaw(aL0Base, aL1, aPanelOffset, firstTileK,
                             0U, kTallFirstM);
            } else {
                LoadTallA(aL0Base, aL1, 0U, firstTileK,
                          0U, kTallFirstM);
            }
            LoadTallB(
                bL0Base[static_cast<uint64_t>(firstB) *
                          kCubeKTile * kTallMaxBCols],
                bL1, panelOffset, firstTileK);
            SetFlag<HardEvent::MTE1_M>(mte1ToM[0]);
            if (useRawTallA_) {
                LoadTallARaw(
                    aL0Base[static_cast<uint64_t>(kTallFirstM) *
                              kCubeKTile],
                    aL1, aPanelOffset, firstTileK,
                    kTallFirstM, secondM);
            } else {
                LoadTallA(
                    aL0Base[static_cast<uint64_t>(kTallFirstM) *
                              kCubeKTile],
                    aL1, 0U, firstTileK, kTallFirstM, secondM);
            }
            SetFlag<HardEvent::MTE1_M>(mte1ToM[1]);

            for (uint32_t subK = 0U; subK < panelK;
                 subK += kCubeKTile, ++globalKTile) {
                const uint32_t bPing = globalKTile & 1U;
                LocalTensor<int8_t> bL0 =
                    bL0Base[static_cast<uint64_t>(bPing) *
                              kCubeKTile * kTallMaxBCols];
                LocalTensor<int8_t> a0L0 = aL0Base;
                LocalTensor<int8_t> a1L0 =
                    aL0Base[static_cast<uint64_t>(kTallFirstM) * kCubeKTile];
                const uint32_t tileK = AlignUp(
                    Min(kCubeKTile, panelK - subK), kInt8C0);
                WaitFlag<HardEvent::MTE1_M>(mte1ToM[0]);
                WaitFlag<HardEvent::MTE1_M>(mte1ToM[1]);

                MmadParams mad0{};
                mad0.m = kTallFirstM;
                mad0.n = n_;
                mad0.k = tileK;
                mad0.cmatrixInitVal = (globalKTile == 0U);
                mad0.cmatrixSource = false;
                Mmad<int32_t, int8_t, int8_t>(cL0, a0L0, bL0, mad0);
                SetFlag<HardEvent::M_MTE1>(mToMte1[0]);
                WaitFlag<HardEvent::M_MTE1>(mToMte1[0]);

                const uint32_t nextSubK = subK + kCubeKTile;
                if (nextSubK < panelK) {
                    const uint32_t nextB = bPing ^ 1U;
                    const uint32_t nextTileK = AlignUp(
                        Min(kCubeKTile, panelK - nextSubK), kInt8C0);
                    if (useRawTallA_) {
                        LoadTallARaw(a0L0, aL1,
                                     aPanelOffset + nextSubK, nextTileK,
                                     0U, kTallFirstM);
                    } else {
                        LoadTallA(a0L0, aL1, nextSubK, nextTileK,
                                  0U, kTallFirstM);
                    }
                    LoadTallB(
                        bL0Base[static_cast<uint64_t>(nextB) *
                                  kCubeKTile * kTallMaxBCols],
                        bL1, panelOffset + nextSubK, nextTileK);
                    SetFlag<HardEvent::MTE1_M>(mte1ToM[0]);
                }

                MmadParams mad1{};
                mad1.m = secondM;
                mad1.n = n_;
                mad1.k = tileK;
                mad1.cmatrixInitVal = (globalKTile == 0U);
                mad1.cmatrixSource = false;
                Mmad<int32_t, int8_t, int8_t>(
                    cL0[static_cast<uint64_t>(kTallFirstM) * paddedN_],
                    a1L0, bL0, mad1);
                SetFlag<HardEvent::M_MTE1>(mToMte1[1]);
                WaitFlag<HardEvent::M_MTE1>(mToMte1[1]);
                if (nextSubK < panelK) {
                    const uint32_t nextTileK = AlignUp(
                        Min(kCubeKTile, panelK - nextSubK), kInt8C0);
                    if (useRawTallA_) {
                        LoadTallARaw(a1L0, aL1,
                                     aPanelOffset + nextSubK, nextTileK,
                                     kTallFirstM, secondM);
                    } else {
                        LoadTallA(a1L0, aL1, nextSubK, nextTileK,
                                  kTallFirstM, secondM);
                    }
                    SetFlag<HardEvent::MTE1_M>(mte1ToM[1]);
                }
            }
            if (!useRawTallA_) {
                SetFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[ping]);
            }
        }
        if (!useRawTallA_) {
            WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
        }
        SetFlag<HardEvent::M_FIX>(mToFix);
        WaitFlag<HardEvent::M_FIX>(mToFix);
        FixpipeParamsV220 fix0{};
        fix0.nSize = n_;
        fix0.mSize = kTallFirstM;
        fix0.srcStride = kTallFirstM;
        fix0.dstStride = paddedN_;
        fix0.ndNum = 1U;
        fix0.quantPre = QuantMode_t::NoQuant;
        const uint64_t partialBase =
            static_cast<uint64_t>(blockIdx_) * partialStride_;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
            partialGm_[partialBase], cL0, fix0);
        FixpipeParamsV220 fix1 = fix0;
        fix1.mSize = secondM;
        fix1.srcStride = AlignUp(secondM, kCubeBlock);
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
            partialGm_[partialBase +
                       static_cast<uint64_t>(kTallFirstM) * paddedN_],
            cL0[static_cast<uint64_t>(kTallFirstM) * paddedN_], fix1);

        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_FIX>(mToFix);
    }

    __aicore__ inline void ComputeResidentTallGroup(
        bool loadB, uint32_t firstPing, uint32_t nextRows)
    {
        const uint64_t aPanelStride = static_cast<uint64_t>(
            MEDIUM_TALL ? kResidentGroupM : paddedM_) * panelK_;
        LocalTensor<int8_t> aL1Base = inputABuffer_.Get<int8_t>();
        LocalTensor<int8_t> bL1 = inputBBuffer_.Get<int8_t>();
        LocalTensor<int8_t> aL0Base = inputAL0Buffer_.Get<int8_t>();
        LocalTensor<int8_t> bL0Base = inputBL0Buffer_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = outputL0Buffer_.Get<int32_t>();
        const TEventID mte2ToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>()};
        const TEventID mte1ToMte2[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>()};
        const TEventID mte1ToM[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>()};
        const TEventID mToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>()};
        const TEventID mToFix =
            GetTPipePtr()->AllocEventID<HardEvent::M_FIX>();
        if (loadB) {
            CopyTallB(bL1);
        }
        const uint32_t panelCount =
            (curK_ + panelK_ - 1U) / panelK_;
        if (!MEDIUM_TALL || loadB) {
            CopyTallAPanel(aL1Base, PanelOffset(0U, panelCount, panelK_),
                           PanelSize(0U, panelCount, panelK_));
        }
        SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[firstPing]);
        uint32_t globalKTile = 0U;
        for (uint32_t panel = 0U; panel < panelCount; ++panel) {
            const uint32_t ping = (panel + firstPing) & 1U;
            const uint32_t panelOffset =
                PanelOffset(panel, panelCount, panelK_);
            const uint32_t panelSize =
                PanelSize(panel, panelCount, panelK_);
            WaitFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[ping]);
            if (panel + 1U < panelCount) {
                const uint32_t pong = ping ^ 1U;
                if (panel + 1U >= 2U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[pong]);
                }
                CopyTallAPanel(
                    aL1Base[pong * aPanelStride],
                    PanelOffset(panel + 1U, panelCount, panelK_),
                    PanelSize(panel + 1U, panelCount, panelK_));
                SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[pong]);
            }
            if constexpr (MEDIUM_TALL) {
                if (panel + 1U == panelCount && nextRows != 0U) {
                    // Reuse the released L1 slot for the next M group's
                    // first panel while the current group finishes computing.
                    const uint32_t pong = ping ^ 1U;
                    if (panelCount > 1U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[pong]);
                    }
                    Nd2NzParams copy{};
                    copy.ndNum = 1U;
                    copy.nValue = nextRows;
                    copy.dValue = PanelSize(0U, panelCount, panelK_);
                    copy.srcDValue = k_;
                    copy.dstNzC0Stride = AlignUp(nextRows, kCubeBlock);
                    copy.dstNzNStride = 1U;
                    DataCopy(
                        aL1Base[static_cast<uint64_t>(pong) *
                                  kResidentGroupM * panelK_],
                        x1Gm_[static_cast<uint64_t>(m_) * k_ + kStart_], copy);
                }
            }
            LocalTensor<int8_t> aL1 =
                aL1Base[ping * aPanelStride];
            const uint32_t firstBuf = globalKTile & 1U;
            const uint32_t firstTileK =
                AlignUp(Min(kCubeKTile, panelSize), kInt8C0);
            LoadTallA(
                aL0Base[static_cast<uint64_t>(firstBuf) *
                          kResidentGroupM * kCubeKTile],
                aL1, 0U, firstTileK, 0U, m_);
            LoadTallB(
                bL0Base[static_cast<uint64_t>(firstBuf) *
                          kCubeKTile * kTallMaxBCols],
                bL1, panelOffset, firstTileK);
            SetFlag<HardEvent::MTE1_M>(mte1ToM[firstBuf]);
            const uint32_t panelTileCount =
                (panelSize + kCubeKTile - 1U) / kCubeKTile;
            for (uint32_t subK = 0U; subK < panelSize;
                 subK += kCubeKTile, ++globalKTile) {
                const uint32_t buf = globalKTile & 1U;
                const uint32_t tileK = AlignUp(
                    Min(kCubeKTile, panelSize - subK), kInt8C0);
                WaitFlag<HardEvent::MTE1_M>(mte1ToM[buf]);
                const uint32_t nextSubK = subK + kCubeKTile;
                if (nextSubK < panelSize) {
                    const uint32_t nextBuf = buf ^ 1U;
                    if (subK > 0U) {
                        WaitFlag<HardEvent::M_MTE1>(
                            mToMte1[nextBuf]);
                    }
                    const uint32_t nextTileK = AlignUp(
                        Min(kCubeKTile, panelSize - nextSubK), kInt8C0);
                    LoadTallA(
                        aL0Base[static_cast<uint64_t>(nextBuf) *
                                  kResidentGroupM * kCubeKTile],
                        aL1, nextSubK, nextTileK, 0U, m_);
                    LoadTallB(
                        bL0Base[static_cast<uint64_t>(nextBuf) *
                                  kCubeKTile * kTallMaxBCols],
                        bL1, panelOffset + nextSubK, nextTileK);
                    SetFlag<HardEvent::MTE1_M>(mte1ToM[nextBuf]);
                }
                MmadParams mad{};
                mad.m = m_;
                mad.n = n_;
                mad.k = tileK;
                mad.cmatrixInitVal = (globalKTile == 0U);
                mad.cmatrixSource = false;
                Mmad<int32_t, int8_t, int8_t>(
                    cL0,
                    aL0Base[static_cast<uint64_t>(buf) *
                              kResidentGroupM * kCubeKTile],
                    bL0Base[static_cast<uint64_t>(buf) *
                              kCubeKTile * kTallMaxBCols],
                    mad);
                SetFlag<HardEvent::M_MTE1>(mToMte1[buf]);
            }
            const uint32_t lastBuf = (globalKTile - 1U) & 1U;
            WaitFlag<HardEvent::M_MTE1>(mToMte1[lastBuf]);
            if (panelTileCount > 1U) {
                WaitFlag<HardEvent::M_MTE1>(
                    mToMte1[lastBuf ^ 1U]);
            }
            SetFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[ping]);
        }
        if constexpr (MEDIUM_TALL) {
            const uint32_t lastPing = (firstPing + panelCount - 1U) & 1U;
            WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[lastPing]);
            if (panelCount > 1U && nextRows == 0U) {
                WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[lastPing ^ 1U]);
            }
        } else {
            WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
            if (panelCount > 1U) {
                WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
            }
        }
        SetFlag<HardEvent::M_FIX>(mToFix);
        WaitFlag<HardEvent::M_FIX>(mToFix);
        FixpipeParamsV220 fix{};
        fix.nSize = n_;
        fix.mSize = m_;
        fix.srcStride = paddedM_;
        fix.dstStride = paddedN_;
        fix.ndNum = 1U;
        fix.quantPre = QuantMode_t::NoQuant;
        if constexpr (MEDIUM_TALL) {
            if (loadB) {
                CrossCoreWaitFlag(QBMM_PARTIAL_INIT_AIV_TO_AIC_FLAG);
            }
            SetAtomicAdd<int32_t>();
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                partialGm_[static_cast<uint64_t>(blockIdx_ % kAtomicGroups) * partialStride_],
                cL0, fix);
            SetAtomicNone();
        } else {
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                partialGm_[static_cast<uint64_t>(blockIdx_) * partialStride_],
                cL0, fix);
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_FIX>(mToFix);
    }

    __aicore__ inline void ComputeResidentTallOutput()
    {
        const uint32_t totalM = m_;
        uint32_t firstPing = 0U;
        const uint32_t panelCount = MEDIUM_TALL ?
            (curK_ + panelK_ - 1U) / panelK_ : 0U;
        for (uint32_t mStart = 0U; mStart < totalM;
             mStart += kResidentGroupM) {
            m_ = Min(kResidentGroupM, totalM - mStart);
            paddedM_ = AlignUp(m_, kCubeBlock);
            x1Gm_.SetGlobalBuffer(
                (__gm__ int8_t*)x1BaseAddr_ +
                static_cast<uint64_t>(mStart) * k_);
            partialGm_.SetGlobalBuffer(
                (__gm__ int32_t*)workspaceBaseAddr_ +
                static_cast<uint64_t>(mStart) * paddedN_,
                static_cast<uint64_t>(blockNum_) * partialStride_ -
                    static_cast<uint64_t>(mStart) * paddedN_);
            const uint32_t nextRows = MEDIUM_TALL &&
                mStart + kResidentGroupM < totalM ?
                    Min(kResidentGroupM, totalM - mStart - kResidentGroupM) : 0U;
            ComputeResidentTallGroup(mStart == 0U, firstPing, nextRows);
            if constexpr (MEDIUM_TALL) {
                firstPing = (firstPing + panelCount) & 1U;
            }
            if (mStart + kResidentGroupM < totalM) {
                const TEventID fixToM =
                    GetTPipePtr()->AllocEventID<HardEvent::FIX_M>();
                SetFlag<HardEvent::FIX_M>(fixToM);
                WaitFlag<HardEvent::FIX_M>(fixToM);
                GetTPipePtr()->ReleaseEventID<HardEvent::FIX_M>(fixToM);
            }
        }
    }

    __aicore__ inline void CopyWideA(const LocalTensor<int8_t>& aL1)
    {
        Nd2NzParams copy{};
        copy.ndNum = 1U;
        copy.nValue = m_;
        copy.dValue = curK_;
        copy.srcNdMatrixStride = 0U;
        copy.srcDValue = k_;
        copy.dstNzC0Stride = paddedM_;
        copy.dstNzNStride = 1U;
        copy.dstNzMatrixStride = 0U;
        DataCopy(aL1, x1Gm_[kStart_], copy);
    }

    __aicore__ inline void CopyWideBPanel(
        const LocalTensor<int8_t>& bL1, uint32_t kOffset, uint32_t panelK)
    {
        if (usePackedWideB_) {
            DataCopyParams copy{};
            copy.blockCount = 1U;
            copy.blockLen = static_cast<uint16_t>(
                AlignUp(panelK, kInt8C0));
            for (uint32_t nBlock = 0U;
                 nBlock < paddedBCols_ / kInt8C0; ++nBlock) {
                DataCopy(
                    bL1[static_cast<uint64_t>(nBlock) *
                         panelK_ * kInt8C0],
                    packedBGm_[static_cast<uint64_t>(blockIdx_) *
                                   packedBStride_ +
                               static_cast<uint64_t>(nBlock) *
                                   splitKCapacity_ * kInt8C0 +
                               static_cast<uint64_t>(kOffset) *
                                   kInt8C0],
                    copy);
            }
            return;
        }
        Nd2NzParams copy{};
        copy.ndNum = 1U;
        copy.dValue = n_;
        copy.srcNdMatrixStride = 0U;
        copy.srcDValue = n_;
        copy.dstNzC0Stride = panelK_;
        copy.dstNzNStride = 1U;
        copy.dstNzMatrixStride = 0U;
        for (uint32_t panelOffset = 0U; panelOffset < panelK;
             panelOffset += kNd2NzChunkK) {
            copy.nValue = Min(kNd2NzChunkK, panelK - panelOffset);
            DataCopy(
                bL1[static_cast<uint64_t>(panelOffset) * kInt8C0],
                x2Gm_[static_cast<uint64_t>(kStart_ + kOffset +
                                             panelOffset) * n_],
                copy);
        }
    }

    __aicore__ inline void LoadWideA(
        const LocalTensor<int8_t>& aL0, const LocalTensor<int8_t>& aL1,
        uint32_t kOffset, uint32_t tileK)
    {
        LoadData2DParams load{};
        load.repeatTimes = tileK / kInt8C0;
        load.srcStride = paddedM_ / kCubeBlock;
        load.dstGap = 0U;
        load.ifTranspose = false;
        for (uint32_t mBlock = 0U; mBlock < paddedM_ / kCubeBlock;
             ++mBlock) {
            LoadData(
                aL0[static_cast<uint64_t>(mBlock) * kCubeBlock * tileK],
                aL1[static_cast<uint64_t>(kOffset) * paddedM_ +
                     static_cast<uint64_t>(mBlock) * kCubeBlock * kInt8C0],
                load);
        }
    }

    __aicore__ inline void LoadWideB(
        const LocalTensor<int8_t>& bL0, const LocalTensor<int8_t>& bL1,
        uint32_t kOffset, uint32_t tileK, uint32_t nStart,
        uint32_t actualN)
    {
        const uint32_t alignedN = AlignUp(actualN, kInt8C0);
        const uint32_t l0NStride = AlignUp(actualN, kCubeBlock);
        LoadData2dTransposeParams load{};
        load.repeatTimes = alignedN / kInt8C0;
        load.srcStride = panelK_ / kInt8C0;
        load.dstGap = 1U;
        load.dstFracGap = 0U;
        const uint64_t nBlockOffset =
            static_cast<uint64_t>(nStart / kInt8C0) *
            panelK_ * kInt8C0;
        for (uint32_t kBlock = 0U; kBlock < tileK / kInt8C0;
             ++kBlock) {
            const uint64_t srcOffset = nBlockOffset +
                static_cast<uint64_t>(kOffset) * kInt8C0 +
                static_cast<uint64_t>(kBlock) * kInt8C0 * kInt8C0;
            const uint64_t dstOffset =
                static_cast<uint64_t>(kBlock) * l0NStride * kInt8C0;
            LoadDataWithTranspose(bL0[dstOffset], bL1[srcOffset], load);
        }
    }

    __aicore__ inline void ComputeOneBlockWideOutput()
    {
        LocalTensor<int8_t> aL1 = inputABuffer_.Get<int8_t>();
        LocalTensor<int8_t> bL1Base = inputBBuffer_.Get<int8_t>();
        LocalTensor<int8_t> aL0Base = inputAL0Buffer_.Get<int8_t>();
        LocalTensor<int8_t> bL0Base = inputBL0Buffer_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = outputL0Buffer_.Get<int32_t>();
        const uint32_t panelCount = (curK_ + panelK_ - 1U) / panelK_;
        const uint32_t bPanelStride = panelK_ * paddedBCols_;

        const TEventID mte2ToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>()};
        const TEventID mte1ToMte2[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>()};
        const TEventID mte1ToM[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>()};
        const TEventID mToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>()};
        const TEventID mToFix = GetTPipePtr()->AllocEventID<HardEvent::M_FIX>();

        const uint32_t firstOffset = PanelOffset(0U, panelCount, panelK_);
        CopyWideA(aL1);
        if (usePackedWideB_) {
            CrossCoreWaitFlag(QBMM_PACK_B_AIV_TO_AIC_FLAG);
        }
        CopyWideBPanel(bL1Base, firstOffset,
                       PanelSize(0U, panelCount, panelK_));
        SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[0]);

        uint32_t globalKTile = 0U;
        for (uint32_t panel = 0U; panel < panelCount; ++panel) {
            const uint32_t ping = panel & 1U;
            const uint32_t panelOffset =
                PanelOffset(panel, panelCount, panelK_);
            const uint32_t panelSize =
                PanelSize(panel, panelCount, panelK_);
            LocalTensor<int8_t> bL1 =
                bL1Base[static_cast<uint64_t>(ping) * bPanelStride];
            WaitFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[ping]);
            if (panel + 1U < panelCount && !usePackedWideB_) {
                const uint32_t pong = ping ^ 1U;
                if (panel + 1U >= 2U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[pong]);
                }
                const uint32_t nextOffset =
                    PanelOffset(panel + 1U, panelCount, panelK_);
                CopyWideBPanel(
                    bL1Base[static_cast<uint64_t>(pong) * bPanelStride],
                    nextOffset,
                    PanelSize(panel + 1U, panelCount, panelK_));
                SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[pong]);
            }

            const uint32_t firstTileK = AlignUp(
                Min(kCubeKTile, panelSize), kInt8C0);
            LoadWideA(aL0Base, aL1, panelOffset, firstTileK);
            LoadWideB(bL0Base, bL1, 0U, firstTileK, 0U, n_);
            SetFlag<HardEvent::MTE1_M>(mte1ToM[0]);
            uint32_t localTile = 0U;
            for (uint32_t subK = 0U; subK < panelSize;
                 subK += kCubeKTile, ++globalKTile, ++localTile) {
                const uint32_t buf = localTile & 1U;
                const uint32_t tileK = AlignUp(
                    Min(kCubeKTile, panelSize - subK), kInt8C0);
                WaitFlag<HardEvent::MTE1_M>(mte1ToM[buf]);
                const uint32_t nextSubK = subK + kCubeKTile;
                if (nextSubK < panelSize) {
                    const uint32_t nextBuf = buf ^ 1U;
                    if (localTile > 0U) {
                        WaitFlag<HardEvent::M_MTE1>(mToMte1[nextBuf]);
                    }
                    const uint32_t nextTileK = AlignUp(
                        Min(kCubeKTile, panelSize - nextSubK), kInt8C0);
                    LoadWideA(
                        aL0Base[static_cast<uint64_t>(nextBuf) *
                                kWideMaxM * kCubeKTile],
                        aL1, panelOffset + nextSubK, nextTileK);
                    LoadWideB(
                        bL0Base[static_cast<uint64_t>(nextBuf) *
                                kWideMainN * kCubeKTile],
                        bL1, nextSubK, nextTileK, 0U, n_);
                    SetFlag<HardEvent::MTE1_M>(mte1ToM[nextBuf]);
                }
                MmadParams mad{};
                mad.m = paddedM_;
                mad.n = n_;
                mad.k = tileK;
                mad.cmatrixInitVal = (globalKTile == 0U);
                mad.cmatrixSource = false;
                Mmad<int32_t, int8_t, int8_t>(
                    cL0,
                    aL0Base[static_cast<uint64_t>(buf) *
                            kWideMaxM * kCubeKTile],
                    bL0Base[static_cast<uint64_t>(buf) *
                            kWideMainN * kCubeKTile],
                    mad);
                SetFlag<HardEvent::M_MTE1>(mToMte1[buf]);
            }
            WaitFlag<HardEvent::M_MTE1>(mToMte1[(localTile - 1U) & 1U]);
            if (localTile > 1U) {
                WaitFlag<HardEvent::M_MTE1>(mToMte1[localTile & 1U]);
            }
            SetFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[ping]);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
        if (panelCount > 1U) {
            WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
        }
        SetFlag<HardEvent::M_FIX>(mToFix);
        WaitFlag<HardEvent::M_FIX>(mToFix);
        FixpipeParamsV220 fix{};
        fix.nSize = n_;
        fix.mSize = m_;
        fix.srcStride = paddedM_;
        fix.dstStride = paddedN_;
        fix.ndNum = 1U;
        fix.srcNdStride = 0U;
        fix.dstNdStride = 0U;
        fix.quantPre = QuantMode_t::NoQuant;
        if constexpr (MEDIUM_WIDE) {
            CrossCoreWaitFlag(QBMM_PARTIAL_INIT_AIV_TO_AIC_FLAG);
            SetAtomicAdd<int32_t>();
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                partialGm_[static_cast<uint64_t>(blockIdx_ % kAtomicGroups) * partialStride_],
                cL0, fix);
            SetAtomicNone();
        } else {
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                partialGm_[static_cast<uint64_t>(blockIdx_) * partialStride_],
                cL0, fix);
        }

        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_FIX>(mToFix);
    }

    __aicore__ inline void ComputeWideOutput()
    {
        if (n_ <= kWideMainN) {
            ComputeOneBlockWideOutput();
            return;
        }
        LocalTensor<int8_t> aL1 = inputABuffer_.Get<int8_t>();
        LocalTensor<int8_t> bL1Base = inputBBuffer_.Get<int8_t>();
        LocalTensor<int8_t> aL0Base = inputAL0Buffer_.Get<int8_t>();
        LocalTensor<int8_t> bL0Base = inputBL0Buffer_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = outputL0Buffer_.Get<int32_t>();
        const uint32_t panelCount =
            (curK_ + panelK_ - 1U) / panelK_;
        const uint32_t bPanelStride = panelK_ * paddedBCols_;
        const uint32_t tailN = n_ - kWideMainN;

        const TEventID mte2ToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>()};
        const TEventID mte1ToMte2[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>()};
        const TEventID mte1ToM[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>(),
            GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>()};
        const TEventID mToMte1[2] = {
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>(),
            GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>()};
        const TEventID mToFix = GetTPipePtr()->AllocEventID<HardEvent::M_FIX>();

        const uint32_t firstOffset = PanelOffset(0U, panelCount, panelK_);
        CopyWideA(aL1);
        if (usePackedWideB_) {
            CrossCoreWaitFlag(QBMM_PACK_B_AIV_TO_AIC_FLAG);
        }
        CopyWideBPanel(bL1Base, firstOffset,
                       PanelSize(0U, panelCount, panelK_));
        SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[0]);

        for (uint32_t panel = 0U; panel < panelCount; ++panel) {
            const uint32_t ping = panel & 1U;
            const uint32_t panelOffset =
                PanelOffset(panel, panelCount, panelK_);
            const uint32_t panelK =
                PanelSize(panel, panelCount, panelK_);
            LocalTensor<int8_t> bL1 =
                bL1Base[static_cast<uint64_t>(ping) * bPanelStride];
            WaitFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[ping]);
            if (panel + 1U < panelCount && !usePackedWideB_) {
                const uint32_t pong = ping ^ 1U;
                if (panel + 1U >= 2U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[pong]);
                }
                const uint32_t nextOffset =
                    PanelOffset(panel + 1U, panelCount, panelK_);
                CopyWideBPanel(
                    bL1Base[static_cast<uint64_t>(pong) * bPanelStride],
                    nextOffset,
                    PanelSize(panel + 1U, panelCount, panelK_));
                SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[pong]);
            }

            uint32_t localTile = 0U;
            for (uint32_t subK = 0U; subK < panelK;
                 subK += kCubeKTile, ++localTile) {
                const uint32_t tileK = AlignUp(
                    Min(kCubeKTile, panelK - subK), kInt8C0);
                const uint32_t aPing = localTile & 1U;
                LocalTensor<int8_t> aL0 =
                    aL0Base[static_cast<uint64_t>(aPing) *
                              kWideMaxM * kCubeKTile];
                if (localTile == 0U) {
                    LoadWideA(aL0, aL1, panelOffset + subK, tileK);
                    LoadWideB(bL0Base, bL1, subK, tileK,
                              0U, kWideMainN);
                    SetFlag<HardEvent::MTE1_M>(mte1ToM[0]);
                }
                WaitFlag<HardEvent::MTE1_M>(mte1ToM[0]);
                if (localTile > 0U) {
                    WaitFlag<HardEvent::M_MTE1>(mToMte1[1]);
                }
                LocalTensor<int8_t> bL0Tail =
                    bL0Base[static_cast<uint64_t>(kCubeKTile) *
                              kWideMainN];
                LoadWideB(bL0Tail, bL1, subK, tileK,
                          kWideMainN, tailN);
                SetFlag<HardEvent::MTE1_M>(mte1ToM[1]);

                MmadParams mainMad{};
                mainMad.m = paddedM_;
                mainMad.n = kWideMainN;
                mainMad.k = tileK;
                mainMad.cmatrixInitVal = (panel == 0U && subK == 0U);
                mainMad.cmatrixSource = false;
                Mmad<int32_t, int8_t, int8_t>(
                    cL0, aL0, bL0Base, mainMad);
                SetFlag<HardEvent::M_MTE1>(mToMte1[0]);

                WaitFlag<HardEvent::MTE1_M>(mte1ToM[1]);
                const uint32_t nextSubK = subK + kCubeKTile;
                if (nextSubK < panelK) {
                    WaitFlag<HardEvent::M_MTE1>(mToMte1[0]);
                    const uint32_t nextTileK = AlignUp(
                        Min(kCubeKTile, panelK - nextSubK), kInt8C0);
                    LocalTensor<int8_t> nextAL0 =
                        aL0Base[static_cast<uint64_t>(aPing ^ 1U) *
                                  kWideMaxM * kCubeKTile];
                    LoadWideA(nextAL0, aL1,
                              panelOffset + nextSubK, nextTileK);
                    LoadWideB(bL0Base, bL1, nextSubK, nextTileK,
                              0U, kWideMainN);
                    SetFlag<HardEvent::MTE1_M>(mte1ToM[0]);
                }

                MmadParams tailMad{};
                tailMad.m = paddedM_;
                tailMad.n = tailN;
                tailMad.k = tileK;
                tailMad.cmatrixInitVal = (panel == 0U && subK == 0U);
                tailMad.cmatrixSource = false;
                Mmad<int32_t, int8_t, int8_t>(
                    cL0[static_cast<uint64_t>(kWideMainN) * paddedM_],
                    aL0, bL0Tail, tailMad);
                SetFlag<HardEvent::M_MTE1>(mToMte1[1]);
            }
            WaitFlag<HardEvent::M_MTE1>(mToMte1[0]);
            WaitFlag<HardEvent::M_MTE1>(mToMte1[1]);
            SetFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[ping]);
            if (usePackedWideB_ && panel + 1U < panelCount) {
                CrossCoreWaitFlag(QBMM_PACK_B_AIV_TO_AIC_FLAG);
                const uint32_t pong = ping ^ 1U;
                if (panel + 1U >= 2U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[pong]);
                }
                const uint32_t nextOffset =
                    PanelOffset(panel + 1U, panelCount, panelK_);
                CopyWideBPanel(
                    bL1Base[static_cast<uint64_t>(pong) * bPanelStride],
                    nextOffset,
                    PanelSize(panel + 1U, panelCount, panelK_));
                SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1[pong]);
            }
        }

        WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
        if (panelCount > 1U) {
            WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
        }
        SetFlag<HardEvent::M_FIX>(mToFix);
        WaitFlag<HardEvent::M_FIX>(mToFix);
        FixpipeParamsV220 fix{};
        fix.nSize = n_;
        fix.mSize = m_;
        fix.srcStride = paddedM_;
        fix.dstStride = paddedN_;
        fix.ndNum = 1U;
        fix.srcNdStride = 0U;
        fix.dstNdStride = 0U;
        fix.quantPre = QuantMode_t::NoQuant;
        if constexpr (MEDIUM_WIDE) {
            CrossCoreWaitFlag(QBMM_PARTIAL_INIT_AIV_TO_AIC_FLAG);
            SetAtomicAdd<int32_t>();
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                partialGm_[static_cast<uint64_t>(blockIdx_ % kAtomicGroups) * partialStride_],
                cL0, fix);
            SetAtomicNone();
        } else {
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                partialGm_[static_cast<uint64_t>(blockIdx_) * partialStride_],
                cL0, fix);
        }

        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mToMte1[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::M_FIX>(mToFix);
    }

    __aicore__ inline LocalTensor<float> PrepareWideScale()
    {
        const uint32_t rowStart = vectorBlockIdx_ * rowsPerWorker_;
        LocalTensor<float> combined = combinedScaleBuffer_.Get<float>();
        if (rowStart >= m_) {
            return combined;
        }
        const uint32_t curRows = Min(rowsPerWorker_, m_ - rowStart);
        if (n_ != paddedN_) {
            Duplicate(combined, 0.0f, curRows * paddedN_);
            PipeBarrier<PIPE_V>();
        }
        if (scaleIsScalar_) {
            const float scale = scaleGm_.GetValue(0U);
            for (uint32_t row = 0U; row < curRows; ++row) {
                Duplicate(combined[row * paddedN_], scale, n_);
            }
        } else {
            LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
            DataCopy(scaleLocal, scaleGm_, n_);
            scaleQueue_.EnQue(scaleLocal);
            scaleLocal = scaleQueue_.DeQue<float>();
            for (uint32_t row = 0U; row < curRows; ++row) {
                Muls(combined[row * paddedN_], scaleLocal, 1.0f, n_);
            }
            PipeBarrier<PIPE_V>();
            scaleQueue_.FreeTensor(scaleLocal);
        }
        LocalTensor<float> token = pertokenBroadcastBuffer_.Get<float>();
        for (uint32_t row = 0U; row < curRows; ++row) {
            if constexpr (LARGE_TALL) {
                token.SetValue(row, pertokenScaleGm_.GetValue(rowStart + row));
            } else {
                Duplicate(token[row * paddedN_],
                          pertokenScaleGm_.GetValue(rowStart + row), paddedN_);
            }
        }
        return combined;
    }

    __aicore__ inline LocalTensor<int32_t> GatherPartials(
        uint32_t rowStart, uint32_t rowCount)
    {
        const uint32_t elemCount = rowCount * paddedN_;
        const uint64_t rowOffset =
            static_cast<uint64_t>(rowStart) * paddedN_;
        LocalTensor<int32_t> gathered = partialQueue_.AllocTensor<int32_t>();
        DataCopyParams copy{};
        copy.blockCount = static_cast<uint16_t>(
            kGroupedPartials ? kAtomicGroups : blockNum_);
        copy.blockLen = static_cast<uint16_t>(
            elemCount * sizeof(int32_t) / 32U);
        copy.srcStride = static_cast<uint16_t>(
            (partialStride_ - elemCount) * sizeof(int32_t) / 32U);
        copy.dstStride = 0U;
        DataCopy(gathered, partialGm_[rowOffset], copy);
        partialQueue_.EnQue(gathered);
        return partialQueue_.DeQue<int32_t>();
    }

    __aicore__ inline LocalTensor<int32_t> ReducePartials(
        const LocalTensor<int32_t>& gathered, uint32_t elemCount)
    {
        LocalTensor<int32_t> acc = accQueue_.AllocTensor<int32_t>();
        Add(acc, gathered, gathered[elemCount], elemCount);
        const uint32_t partialCount = kGroupedPartials ? kAtomicGroups : blockNum_;
        for (uint32_t split = 2U; split < partialCount; ++split) {
            Add(acc, acc, gathered[split * elemCount], elemCount);
        }
        PipeBarrier<PIPE_V>();
        return acc;
    }

    __aicore__ inline void PostProcessWide(
        const LocalTensor<float>& combinedScale)
    {
        const uint32_t rowStart = vectorBlockIdx_ * rowsPerWorker_;
        const uint32_t curRows = Min(rowsPerWorker_, m_ - rowStart);
        const uint32_t elemCount = curRows * paddedN_;
        LocalTensor<int32_t> gathered = GatherPartials(rowStart, curRows);
        LocalTensor<int32_t> acc = ReducePartials(gathered, elemCount);
        LocalTensor<float> fp32 = fp32Buffer_.Get<float>();
        LocalTensor<bfloat16_t> result =
            outputQueue_.AllocTensor<bfloat16_t>();
        Cast(fp32, acc, RoundMode::CAST_NONE, elemCount);
        PipeBarrier<PIPE_V>();
        Mul(fp32, fp32, combinedScale, elemCount);
        PipeBarrier<PIPE_V>();
        Mul(fp32, fp32, pertokenBroadcastBuffer_.Get<float>(), elemCount);
        PipeBarrier<PIPE_V>();
        Cast(result, fp32, RoundMode::CAST_RINT, elemCount);
        outputQueue_.EnQue(result);
        result = outputQueue_.DeQue<bfloat16_t>();

        if constexpr (MEDIUM_WIDE) {
            DataCopy(outGm_[static_cast<uint64_t>(rowStart) * n_],
                     result, elemCount);
        } else {
            DataCopyExtParams copy{};
            copy.blockCount = 1U;
            copy.blockLen = n_ * sizeof(bfloat16_t);
            copy.srcStride = 0U;
            copy.dstStride = 0U;
            for (uint32_t row = 0U; row < curRows; ++row) {
                DataCopyPad(
                    outGm_[static_cast<uint64_t>(rowStart + row) * n_],
                    result[row * paddedN_], copy);
            }
        }

        partialQueue_.FreeTensor(gathered);
        accQueue_.FreeTensor(acc);
        outputQueue_.FreeTensor(result);
    }

    __aicore__ inline void PostProcessTall(
        const LocalTensor<float>& combinedScale)
    {
        const uint32_t rowStart = vectorBlockIdx_ * rowsPerWorker_;
        const uint32_t curRows = Min(rowsPerWorker_, m_ - rowStart);
        const uint32_t elemCount = curRows * paddedN_;
        LocalTensor<int32_t> gathered = GatherPartials(rowStart, curRows);
        LocalTensor<int32_t> acc = ReducePartials(gathered, elemCount);
        LocalTensor<float> fp32 = fp32Buffer_.Get<float>();
        LocalTensor<bfloat16_t> result =
            outputQueue_.AllocTensor<bfloat16_t>();
        Cast(fp32, acc, RoundMode::CAST_NONE, elemCount);
        PipeBarrier<PIPE_V>();
        Mul(fp32, fp32, combinedScale, elemCount);
        PipeBarrier<PIPE_V>();
        LocalTensor<float> token = pertokenBroadcastBuffer_.Get<float>();
        if constexpr (LARGE_TALL) {
            for (uint32_t row = 0U; row < curRows; ++row) {
                Muls(fp32[row * paddedN_], fp32[row * paddedN_],
                     token.GetValue(row), n_);
            }
        } else {
            Mul(fp32, fp32, token, elemCount);
        }
        PipeBarrier<PIPE_V>();
        Cast(result, fp32, RoundMode::CAST_RINT, elemCount);
        outputQueue_.EnQue(result);
        result = outputQueue_.DeQue<bfloat16_t>();
        DataCopy(outGm_[static_cast<uint64_t>(rowStart) * n_],
                 result, elemCount);

        partialQueue_.FreeTensor(gathered);
        accQueue_.FreeTensor(acc);
        outputQueue_.FreeTensor(result);
    }

    static constexpr uint32_t kCoreCount = 24U;
    static constexpr bool kGroupedPartials = MEDIUM_WIDE || MEDIUM_TALL;
    static constexpr uint32_t kAtomicGroups = 4U;
    static constexpr uint32_t kVectorWorkers = 16U;
    static constexpr uint32_t kGatherRows =
        TWO_AIV ? 64U : 16U;
    static constexpr uint32_t kCubeBlock = 16U;
    static constexpr uint32_t kInt8C0 = 32U;
    static constexpr uint32_t kDmaBlockBytes = 32U;
    static constexpr uint32_t kCubeKTile = MEDIUM_TALL ? 320U : 256U;
    static constexpr uint32_t kTallBChunkRows = 2048U;
    static constexpr uint32_t kNd2NzChunkK = 256U;
    static constexpr uint32_t kMinNd2NzK = 128U;
    static constexpr uint32_t kWideMaxM = MEDIUM_WIDE ? 128U : 48U;
    static constexpr uint32_t kWideMainN = 128U;
    static constexpr uint32_t kWideMaxN = MEDIUM_WIDE ? 192U : 256U;
    static constexpr uint32_t kWideMaxBCols = 256U;
    static constexpr uint32_t kTallFirstM = LARGE_TALL ? 64U : 96U;
    static constexpr uint32_t kTallMaxM = LARGE_TALL ? 128U :
        (MEDIUM_TALL ? 160U : 208U);
    static constexpr uint32_t kTallMaxN = LARGE_TALL ? 128U :
        (MEDIUM_TALL ? 96U : 64U);
    static constexpr uint32_t kTallMaxBCols = LARGE_TALL ? 128U :
        (MEDIUM_TALL ? 96U : 64U);
    static constexpr uint32_t kResidentGroupM = LARGE_TALL ? 64U : 80U;
    static constexpr uint32_t kMaxPostElements = 13U * kTallMaxN;

    TBuf<TPosition::A1> inputABuffer_;
    TBuf<TPosition::B1> inputBBuffer_;
    TBuf<TPosition::A2> inputAL0Buffer_;
    TBuf<TPosition::B2> inputBL0Buffer_;
    TBuf<TPosition::CO1> outputL0Buffer_;
    TQue<QuePosition::VECIN, 1> accQueue_;
    TQue<QuePosition::VECIN, 1> partialQueue_;
    TQue<QuePosition::VECIN, 1> scaleQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> fp32Buffer_;
    TBuf<TPosition::VECCALC> combinedScaleBuffer_;
    TBuf<TPosition::VECCALC> pertokenBroadcastBuffer_;
    TBuf<TPosition::VECCALC> rawBBuffer_;
    TBuf<TPosition::VECCALC> packedBBuffer_;
    TBuf<TPosition::VECCALC> gatherOffsetBuffer_;
    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int8_t> x2Gm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<bfloat16_t> outGm_;
    GlobalTensor<int32_t> partialGm_;
    GM_ADDR x1BaseAddr_ = nullptr;
    GM_ADDR workspaceBaseAddr_ = nullptr;
    GlobalTensor<int8_t> packedBGm_;
    uint32_t blockIdx_ = 0U;
    uint32_t vectorBlockIdx_ = 0U;
    uint32_t blockNum_ = 0U;
    uint32_t m_ = 0U;
    uint32_t n_ = 0U;
    uint32_t k_ = 0U;
    uint32_t paddedM_ = 0U;
    uint32_t paddedN_ = 0U;
    uint32_t paddedBCols_ = 0U;
    uint32_t rowsPerWorker_ = 0U;
    uint32_t partialStride_ = 0U;
    uint32_t kStart_ = 0U;
    uint32_t kEnd_ = 0U;
    uint32_t curK_ = 0U;
    uint32_t splitKCapacity_ = 0U;
    uint32_t panelK_ = 0U;
    bool scaleIsScalar_ = false;
    bool useRawTallA_ = false;
    bool usePackedTallB_ = false;
    bool usePackedWideB_ = false;
    uint32_t packedBStride_ = 0U;
    uint32_t packedBBufferBytes_ = 0U;
};

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                                        GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace,
    const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe)
{
    blockIdx_ = GetBlockIdx();
    blockNum_ = tilingData->usedCoreNum;
    m_ = tilingData->m;
    n_ = tilingData->n;
    k_ = tilingData->k;
    tileM_ = tilingData->tileM;
    tileN_ = tilingData->tileN;
    tileCountN_ = tilingData->tileCountN;
    tileCount_ = tilingData->tileCount;
    vectorM_ = tilingData->vectorM;
    directBaseM_ = tilingData->matmulTiling.baseM;
    directBaseN_ = tilingData->matmulTiling.baseN;
    streamKMode_ = tilingData->streamKMode;
    kSplitAlign_ = tilingData->kSplitAlign;
    scaleIsScalar_ = tilingData->scaleIsScalar != 0U;
    useDirectStreamK_ = tilingData->useDirectStreamK != 0U;
    const uint32_t splitNum = tileCount_ == 0U ? 1U : blockNum_ / tileCount_;
    useBulkGather_ = useDirectStreamK_ && streamKMode_ == 2U &&
        tileN_ == n_ && n_ >= 64U && n_ <= 128U &&
        n_ % 32U == 0U && tileM_ <= 128U && splitNum >= 4U;
    workspacePerCore_ = tilingData->workspacePerCore;

    x1Gm_.SetGlobalBuffer((__gm__ int8_t*)x1);
    x2Gm_.SetGlobalBuffer((__gm__ int8_t*)x2);
    if (m_ >= 16U && n_ >= 16U) {
        x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_LAST);
        x2Gm_.SetL2CacheHint(tileCount_ > 1U && tileM_ < m_ ?
                             CacheMode::CACHE_MODE_PERSISTENT :
                             CacheMode::CACHE_MODE_LAST);
    }
    scaleGm_.SetGlobalBuffer((__gm__ float*)scale);
    pertokenScaleGm_.SetGlobalBuffer((__gm__ float*)pertokenScale);
    outGm_.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    workspace_ = workspace;

    const uint32_t alignedTileN = AlignUp(tileN_, 8U);
    pipe->InitBuffer(mmOutQueue_, 1, vectorM_ * alignedTileN * sizeof(int32_t));
    if (useBulkGather_) {
        pipe->InitBuffer(bulkGatherQueue_, 1,
                         static_cast<uint64_t>(splitNum) * vectorM_ *
                             alignedTileN * sizeof(int32_t));
    }
    pipe->InitBuffer(scaleQueue_, 2, static_cast<uint64_t>(vectorM_) * alignedTileN * sizeof(int32_t));
    if (useDirectStreamK_ && tileCount_ > 1U &&
        tileN_ == n_ && n_ >= 192U && n_ % 8U == 0U) {
        pipe->InitBuffer(scalePrefetchQueue_, 1,
                         alignedTileN * sizeof(float));
    }
    pipe->InitBuffer(outputQueue_, 1, vectorM_ * AlignUp(tileN_, 16U) * sizeof(bfloat16_t));
    pipe->InitBuffer(fp32Buffer_, vectorM_ * alignedTileN * sizeof(float));

    if (useDirectStreamK_) {
        if ASCEND_IS_AIC {
            directMmImpl_.SetSubBlockIdx(0U);
            directMmImpl_.Init(&tilingData->matmulTiling, pipe);
            directMmImpl_.SetOrgShape(m_, n_, k_, k_, n_);
        }
    }

    if (!useDirectStreamK_) {
        GM_ADDR coreWorkspace = workspace + static_cast<uint64_t>(blockIdx_) * workspacePerCore_;
        mm.SetWorkspace(coreWorkspace, workspacePerCore_);
    }
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ApplyScale(GlobalTensor<int32_t>& mmOut, uint32_t mStart,
                                                              uint32_t nStart, uint32_t curM, uint32_t curN)
{
    const uint32_t alignedNFloat = AlignUp(curN, 8U);
    const uint32_t alignedNOut = AlignUp(curN, 16U);
    LocalTensor<int32_t> mmLocal = mmOutQueue_.AllocTensor<int32_t>();
    LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
    LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
    LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

    DataCopyParams mmCopyParams{};
    mmCopyParams.blockCount = static_cast<uint16_t>(curM);
    mmCopyParams.blockLen = static_cast<uint16_t>(curN * sizeof(int32_t));
    mmCopyParams.srcStride = 0U;
    mmCopyParams.dstStride = 0U;
    DataCopyPadParams padParams;
    DataCopyPad(mmLocal, mmOut, mmCopyParams, padParams);

    if (!scaleIsScalar_) {
        DataCopyParams scaleCopyParams{};
        scaleCopyParams.blockCount = 1U;
        scaleCopyParams.blockLen = static_cast<uint16_t>(curN * sizeof(float));
        scaleCopyParams.srcStride = 0U;
        scaleCopyParams.dstStride = 0U;
        DataCopyPad(scaleLocal, scaleGm_[nStart], scaleCopyParams, padParams);
        scaleQueue_.EnQue(scaleLocal);
    }
    mmOutQueue_.EnQue(mmLocal);
    mmLocal = mmOutQueue_.DeQue<int32_t>();
    if (!scaleIsScalar_) {
        scaleLocal = scaleQueue_.DeQue<float>();
    }
    const float scalarScale = scaleIsScalar_ ? scaleGm_.GetValue(0) : 0.0f;
    for (uint32_t row = 0U; row < curM; ++row) {
        const uint32_t floatOffset = row * alignedNFloat;
        const uint32_t outOffset = row * alignedNOut;
        Cast(fp32Local[floatOffset], mmLocal[floatOffset], RoundMode::CAST_NONE, curN);
        PipeBarrier<PIPE_V>();
        if (scaleIsScalar_) {
            Muls(fp32Local[floatOffset], fp32Local[floatOffset], scalarScale, curN);
        } else {
            Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, curN);
        }
        PipeBarrier<PIPE_V>();
        Muls(fp32Local[floatOffset], fp32Local[floatOffset], pertokenScaleGm_.GetValue(mStart + row), curN);
        PipeBarrier<PIPE_V>();
        Cast(outLocal[outOffset], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
    }

    outputQueue_.EnQue(outLocal);
    outLocal = outputQueue_.DeQue<bfloat16_t>();
    DataCopyExtParams outCopyParams{};
    outCopyParams.blockCount = static_cast<uint16_t>(curM);
    outCopyParams.blockLen = static_cast<uint32_t>(curN * sizeof(bfloat16_t));
    outCopyParams.srcStride = 0U;
    outCopyParams.dstStride = static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t));
    DataCopyPad(outGm_[static_cast<uint64_t>(mStart) * n_ + nStart], outLocal, outCopyParams);

    mmOutQueue_.FreeTensor(mmLocal);
    scaleQueue_.FreeTensor(scaleLocal);
    outputQueue_.FreeTensor(outLocal);
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ComputeTile(uint32_t tileIndex)
{
    const uint32_t tileMIndex = tileIndex / tileCountN_;
    const uint32_t tileNIndex = tileIndex % tileCountN_;
    const uint32_t mStart = tileMIndex * tileM_;
    const uint32_t nStart = tileNIndex * tileN_;
    const uint32_t curM = Min(tileM_, m_ - mStart);
    const uint32_t curN = Min(tileN_, n_ - nStart);

    mm.SetTail(curM, curN, k_);
    mm.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * k_], false);
    mm.SetTensorB(x2Gm_[nStart], false);
    mm.template Iterate<false>();
    GlobalTensor<int32_t> mmOut = mm.GetTensorC();
    ApplyScale(mmOut, mStart, nStart, curM, curN);
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ComputeDirectPartial(
    GlobalTensor<int32_t>& partialGm,
    uint32_t mStart, uint32_t nStart,
    uint32_t curM, uint32_t curN, uint32_t kStart, uint32_t curK)
{
    const uint64_t workspaceStride = workspacePerCore_ / sizeof(int32_t);
    directMmImpl_.SetSingleShape(curM, curN, curK);
    directMmImpl_.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * k_ + kStart], false);
    directMmImpl_.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * n_ + nStart], false);
    if (directBaseM_ < curM || directBaseN_ < curN) {
        directMmImpl_.IterateAll(
            partialGm[static_cast<uint64_t>(blockIdx_) * workspaceStride],
            false);
    } else {
        directMmImpl_.Iterate();
        directMmImpl_.GetTensorC(
            partialGm[static_cast<uint64_t>(blockIdx_) * workspaceStride]);
    }
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessFullStreamK()
{
    const uint64_t workspaceStride = workspacePerCore_ / sizeof(int32_t);
    const uint32_t splitNum = blockNum_ / tileCount_;
    const uint32_t totalWork = tileCount_ * splitNum;
    GlobalTensor<int32_t> partialGm;
    partialGm.SetGlobalBuffer((__gm__ int32_t*)workspace_, static_cast<uint64_t>(blockNum_) * workspaceStride);
    const bool prefetchScale = useDirectStreamK_ && tileCount_ > 1U &&
        tileN_ == n_ && n_ >= 192U && n_ % 8U == 0U &&
        !scaleIsScalar_;

    if (blockIdx_ < totalWork) {
        const uint32_t tileIndex = blockIdx_ / splitNum;
        const uint32_t splitIndex = blockIdx_ - tileIndex * splitNum;
        const uint32_t tileMIndex = tileIndex / tileCountN_;
        const uint32_t tileNIndex = tileIndex - tileMIndex * tileCountN_;
        const uint32_t mStart = tileMIndex * tileM_;
        const uint32_t nStart = tileNIndex * tileN_;
        const uint32_t curM = Min(tileM_, m_ - mStart);
        const uint32_t curN = Min(tileN_, n_ - nStart);
        const uint32_t kStart = static_cast<uint32_t>(
            (static_cast<uint64_t>(k_) * splitIndex / splitNum) / kSplitAlign_ * kSplitAlign_);
        if (kStart < k_) {
            const uint32_t kEnd = splitIndex + 1U == splitNum ? k_ : static_cast<uint32_t>(
                (static_cast<uint64_t>(k_) * (splitIndex + 1U) / splitNum) /
                kSplitAlign_ * kSplitAlign_);
            const uint32_t curK = kEnd - kStart;
            if (useDirectStreamK_) {
                if ASCEND_IS_AIC {
                    ComputeDirectPartial(partialGm, mStart, nStart, curM, curN, kStart, curK);
                }
            } else {
                mm.SetOrgShape(m_, n_, k_, k_, n_);
                mm.SetSingleShape(curM, curN, curK);
                mm.SetTail(curM, curN, curK);
                mm.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * k_ + kStart], false);
                mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * n_ + nStart], false);
                mm.template Iterate<false>();
                (void)mm.GetTensorC();
            }
        }
    }

    if ASCEND_IS_AIV {
        if (prefetchScale) {
            LocalTensor<float> scale =
                scalePrefetchQueue_.AllocTensor<float>();
            DataCopy(scale, scaleGm_, n_);
            scalePrefetchQueue_.EnQue(scale);
        }
    }

    if (useDirectStreamK_) {
        SyncAll<false>();
    } else if ASCEND_IS_AIV {
        SyncAll();
    }

    if ASCEND_IS_AIV {
        const uint32_t rowPartsPerTile = blockNum_ / tileCount_;
        const uint32_t tileIndex = blockIdx_ / rowPartsPerTile;
        if (tileIndex >= tileCount_) {
            return;
        }
        const uint32_t rowPart = blockIdx_ - tileIndex * rowPartsPerTile;
        const uint32_t tileMIndex = tileIndex / tileCountN_;
        const uint32_t tileNIndex = tileIndex - tileMIndex * tileCountN_;
        const uint32_t mStart = tileMIndex * tileM_;
        const uint32_t nStart = tileNIndex * tileN_;
        const uint32_t curM = Min(tileM_, m_ - mStart);
        const uint32_t curN = Min(tileN_, n_ - nStart);
        const uint32_t rowsPerPart = (curM + rowPartsPerTile - 1U) / rowPartsPerTile;
        const uint32_t localMStart = rowPart * rowsPerPart;
        if (localMStart >= curM) {
            if (prefetchScale) {
                LocalTensor<float> unused =
                    scalePrefetchQueue_.DeQue<float>();
                scalePrefetchQueue_.FreeTensor(unused);
            }
            return;
        }
        const uint32_t curRows = Min(rowsPerPart, curM - localMStart);
        const uint32_t alignedNFloat = AlignUp(curN, 8U);
        const uint32_t alignedNOut = AlignUp(curN, 16U);
        const bool useContiguousRows = curN == n_ && curN % 8U == 0U;
        const uint32_t elemCount = curRows * (useContiguousRows ? curN : alignedNFloat);

        DataCopyParams copyParams{};
        copyParams.blockCount = useContiguousRows ? 1U : static_cast<uint16_t>(curRows);
        copyParams.blockLen = useContiguousRows ? static_cast<uint16_t>(elemCount * sizeof(int32_t)) :
                                                  static_cast<uint16_t>(curN * sizeof(int32_t));
        copyParams.srcStride = 0U;
        copyParams.dstStride = 0U;
        DataCopyPadParams padParams;

        const uint64_t rowOffset = static_cast<uint64_t>(localMStart) * curN;
        const uint64_t firstPartialOffset =
            static_cast<uint64_t>(tileIndex) * splitNum * workspaceStride + rowOffset;
        LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
        if (useBulkGather_) {
            LocalTensor<int32_t> gathered =
                bulkGatherQueue_.AllocTensor<int32_t>();
            DataCopyParams gatherCopy{};
            gatherCopy.blockCount = static_cast<uint16_t>(splitNum);
            gatherCopy.blockLen = static_cast<uint16_t>(
                elemCount * sizeof(int32_t) / 32U);
            gatherCopy.srcStride = static_cast<uint16_t>(
                (workspaceStride - elemCount) * sizeof(int32_t) / 32U);
            gatherCopy.dstStride = 0U;
            DataCopy(gathered, partialGm[firstPartialOffset], gatherCopy);
            bulkGatherQueue_.EnQue(gathered);
            gathered = bulkGatherQueue_.DeQue<int32_t>();
            Add(accLocal, gathered, gathered[elemCount], elemCount);
            for (uint32_t splitIndex = 2U; splitIndex < splitNum;
                 ++splitIndex) {
                Add(accLocal, accLocal,
                    gathered[splitIndex * elemCount], elemCount);
            }
            PipeBarrier<PIPE_V>();
            bulkGatherQueue_.FreeTensor(gathered);
        } else {
            DataCopyPad(accLocal, partialGm[firstPartialOffset],
                        copyParams, padParams);
            mmOutQueue_.EnQue(accLocal);
            accLocal = mmOutQueue_.DeQue<int32_t>();

            if (splitNum > 1U) {
                LocalTensor<int32_t> nextLocal =
                    scaleQueue_.AllocTensor<int32_t>();
                uint64_t partialOffset =
                    (static_cast<uint64_t>(tileIndex) * splitNum + 1U) *
                        workspaceStride + rowOffset;
                DataCopyPad(nextLocal, partialGm[partialOffset],
                            copyParams, padParams);
                scaleQueue_.EnQue(nextLocal);
                for (uint32_t splitIndex = 1U; splitIndex < splitNum;
                     ++splitIndex) {
                    LocalTensor<int32_t> tmpLocal =
                        scaleQueue_.DeQue<int32_t>();
                    if (splitIndex + 1U < splitNum) {
                        nextLocal = scaleQueue_.AllocTensor<int32_t>();
                        partialOffset =
                            (static_cast<uint64_t>(tileIndex) * splitNum +
                             splitIndex + 1U) * workspaceStride + rowOffset;
                        DataCopyPad(nextLocal, partialGm[partialOffset],
                                    copyParams, padParams);
                        scaleQueue_.EnQue(nextLocal);
                    }
                    Add(accLocal, accLocal, tmpLocal, elemCount);
                    scaleQueue_.FreeTensor(tmpLocal);
                }
            }
        }

        LocalTensor<float> scaleLocal;
        if (!scaleIsScalar_) {
            if (prefetchScale) {
                scaleLocal = scalePrefetchQueue_.DeQue<float>();
            } else {
                scaleLocal = scaleQueue_.AllocTensor<float>();
                DataCopyParams scaleCopyParams{};
                scaleCopyParams.blockCount = 1U;
                scaleCopyParams.blockLen = static_cast<uint16_t>(curN * sizeof(float));
                scaleCopyParams.srcStride = 0U;
                scaleCopyParams.dstStride = 0U;
                DataCopyPad(scaleLocal, scaleGm_[nStart], scaleCopyParams, padParams);
                scaleQueue_.EnQue(scaleLocal);
                scaleLocal = scaleQueue_.DeQue<float>();
            }
        }
        const float scalarScale = scaleIsScalar_ ? scaleGm_.GetValue(0) : 0.0f;
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        if (useContiguousRows) {
            Cast(fp32Local, accLocal, RoundMode::CAST_NONE, elemCount);
            PipeBarrier<PIPE_V>();
            if (scaleIsScalar_) {
                for (uint32_t row = 0U; row < curRows; ++row) {
                    const uint32_t offset = row * curN;
                    Muls(fp32Local[offset], fp32Local[offset], scalarScale, curN);
                }
            } else {
                for (uint32_t row = 0U; row < curRows; ++row) {
                    const uint32_t offset = row * curN;
                    Mul(fp32Local[offset], fp32Local[offset], scaleLocal, curN);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t row = 0U; row < curRows; ++row) {
                const uint32_t offset = row * curN;
                Muls(fp32Local[offset], fp32Local[offset],
                     pertokenScaleGm_.GetValue(mStart + localMStart + row), curN);
            }
            PipeBarrier<PIPE_V>();
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, elemCount);
        } else {
            for (uint32_t row = 0U; row < curRows; ++row) {
                const uint32_t floatOffset = row * alignedNFloat;
                Cast(fp32Local[floatOffset], accLocal[floatOffset], RoundMode::CAST_NONE, curN);
                PipeBarrier<PIPE_V>();
                if (scaleIsScalar_) {
                    Muls(fp32Local[floatOffset], fp32Local[floatOffset], scalarScale, curN);
                } else {
                    Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, curN);
                }
                PipeBarrier<PIPE_V>();
                Muls(fp32Local[floatOffset], fp32Local[floatOffset],
                     pertokenScaleGm_.GetValue(mStart + localMStart + row), curN);
                PipeBarrier<PIPE_V>();
                const uint32_t outOffset = row * alignedNOut;
                Cast(outLocal[outOffset], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
            }
        }

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopyExtParams outCopyParams{};
        outCopyParams.blockCount = useContiguousRows ? 1U : static_cast<uint16_t>(curRows);
        outCopyParams.blockLen = useContiguousRows ? static_cast<uint32_t>(curRows * curN * sizeof(bfloat16_t)) :
                                                    static_cast<uint32_t>(curN * sizeof(bfloat16_t));
        outCopyParams.srcStride = 0U;
        outCopyParams.dstStride = static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t));
        DataCopyPad(outGm_[static_cast<uint64_t>(mStart + localMStart) * n_ + nStart], outLocal, outCopyParams);

        mmOutQueue_.FreeTensor(accLocal);
        if (!scaleIsScalar_) {
            if (prefetchScale) {
                scalePrefetchQueue_.FreeTensor(scaleLocal);
            } else {
                scaleQueue_.FreeTensor(scaleLocal);
            }
        }
        outputQueue_.FreeTensor(outLocal);
    }
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessDirectStreamK()
{
    if (streamKMode_ == 0U) {
        ProcessDirectOutputParallel();
        if ASCEND_IS_AIC {
            directMmImpl_.End();
        }
        return;
    }
    ProcessFullStreamK();
    if ASCEND_IS_AIC {
        // A full-width narrow-N traversal completes during GetTensorC.  A
        // narrow *tile* of a wider output still has pending traversal state
        // and must be closed explicitly.
        const bool fullWidthNarrow = tileN_ == n_ && n_ < 4U * 16U;
        if (!fullWidthNarrow) {
            directMmImpl_.End();
        }
    }
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessDirectOutputParallel()
{
    if (blockIdx_ >= tileCount_) {
        return;
    }
    const uint32_t tileMIndex = blockIdx_ / tileCountN_;
    const uint32_t tileNIndex = blockIdx_ - tileMIndex * tileCountN_;
    const uint32_t mStart = tileMIndex * tileM_;
    const uint32_t nStart = tileNIndex * tileN_;
    const uint32_t curM = Min(tileM_, m_ - mStart);
    const uint32_t curN = Min(tileN_, n_ - nStart);
    const uint64_t workspaceStride = workspacePerCore_ / sizeof(int32_t);
    GlobalTensor<int32_t> tileGm;
    tileGm.SetGlobalBuffer((__gm__ int32_t*)workspace_,
                           static_cast<uint64_t>(blockNum_) * workspaceStride);

    if ASCEND_IS_AIC {
        ComputeDirectPartial(tileGm, mStart, nStart, curM, curN, 0U, k_);
        CrossCoreSetFlag<2, PIPE_FIX>(QBMM_MATMUL_AIC_TO_AIV_FLAG);
    } else {
        CrossCoreWaitFlag(QBMM_MATMUL_AIC_TO_AIV_FLAG);
        GlobalTensor<int32_t> resultGm = tileGm[static_cast<uint64_t>(blockIdx_) * workspaceStride];
        ApplyScale(resultGm, mStart, nStart, curM, curN);
    }
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::Process()
{
    if (streamKMode_ == 2U) {
        ProcessFullStreamK();
    } else if (blockIdx_ < blockNum_) {
        mm.SetOrgShape(m_, n_, k_);
        for (uint32_t tileIndex = blockIdx_; tileIndex < tileCount_; tileIndex += blockNum_) {
            ComputeTile(tileIndex);
        }
    }
    mm.End();
}

} // namespace NsQuantBatchMatMulV3
#endif // QUANTBATCHMATMULV3_H
