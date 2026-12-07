/*!
 * \file quant_batch_mat_mul_v3.h
 * \brief QuantBatchMatMulV3 算子 kernel 类定义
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

constexpr MatmulConfig QBMM_MM_CFG_CASE6_7_MDL =
    GetMDLConfig(false, false, 0, false, false, false, true);
constexpr MatmulConfig QBMM_MM_CFG_CASE1_MDL =
    GetNormalConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1, true, IterateOrder::UNDEF,
                    ScheduleType::INNER_PRODUCT, true, false);
constexpr uint16_t QBMM_AIC_SYNC_AIV_FLAG = 8U;
constexpr uint16_t QBMM_FLAG_ID_MAX = 16U;
constexpr uint8_t QBMM_AIC_SYNC_AIV_MODE = 4U;

template <uint32_t CASE_ID>
struct CaseParam;

#define QBMM_CASE_PARAM(ID, M_VALUE, N_VALUE, K_VALUE, TILE_M_VALUE, TILE_N_VALUE, SCALE_SCALAR_VALUE)              \
    template <>                                                                                                    \
    struct CaseParam<ID> {                                                                                        \
        static constexpr uint32_t M = M_VALUE;                                                                    \
        static constexpr uint32_t N = N_VALUE;                                                                    \
        static constexpr uint32_t K = K_VALUE;                                                                    \
        static constexpr uint32_t TILE_M = TILE_M_VALUE;                                                          \
        static constexpr uint32_t TILE_N = TILE_N_VALUE;                                                          \
        static constexpr uint32_t TILE_COUNT_M = (M + TILE_M - 1U) / TILE_M;                                       \
        static constexpr uint32_t TILE_COUNT_N = (N + TILE_N - 1U) / TILE_N;                                       \
        static constexpr uint32_t TILE_COUNT = TILE_COUNT_M * TILE_COUNT_N;                                        \
        static constexpr uint32_t ALIGNED_TILE_N_FLOAT = (TILE_N + 7U) / 8U * 8U;                                  \
        static constexpr uint32_t ALIGNED_TILE_N_OUT = (TILE_N + 15U) / 16U * 16U;                                 \
        static constexpr uint32_t WORKSPACE_M = TILE_M < 16U ? 16U : TILE_M;                                      \
        static constexpr uint64_t WORKSPACE_PER_CORE = static_cast<uint64_t>(WORKSPACE_M) * TILE_N * sizeof(int32_t); \
        static constexpr bool SCALE_SCALAR = SCALE_SCALAR_VALUE;                                                  \
    };

QBMM_CASE_PARAM(1U, 1U, 256U, 32768U, 1U, 256U, false)
QBMM_CASE_PARAM(2U, 256U, 1U, 32768U, 256U, 16U, true)
QBMM_CASE_PARAM(3U, 16U, 16U, 32768U, 16U, 16U, false)
QBMM_CASE_PARAM(4U, 256U, 256U, 32768U, 64U, 256U, false)
QBMM_CASE_PARAM(5U, 8U, 256U, 40320U, 16U, 256U, false)
QBMM_CASE_PARAM(6U, 256U, 8U, 40320U, 256U, 16U, false)
QBMM_CASE_PARAM(7U, 64U, 192U, 49152U, 64U, 192U, false)
QBMM_CASE_PARAM(8U, 192U, 64U, 49152U, 24U, 64U, false)
QBMM_CASE_PARAM(9U, 128U, 128U, 57344U, 16U, 128U, false)
QBMM_CASE_PARAM(10U, 48U, 200U, 65535U, 48U, 64U, false)
QBMM_CASE_PARAM(11U, 200U, 48U, 63456U, 64U, 48U, false)
QBMM_CASE_PARAM(12U, 96U, 160U, 56064U, 16U, 160U, false)
QBMM_CASE_PARAM(13U, 160U, 96U, 60000U, 16U, 96U, false)
QBMM_CASE_PARAM(14U, 256U, 128U, 65535U, 16U, 128U, false)
QBMM_CASE_PARAM(15U, 128U, 256U, 62720U, 64U, 256U, false)

#undef QBMM_CASE_PARAM

template <const auto& MM_CFG = CFG_NORM>
class QuantBatchMatMulV3 {
public:
    __aicore__ inline QuantBatchMatMulV3(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out,
                                GM_ADDR workspace, const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();
    template <uint32_t CASE_ID>
    __aicore__ inline void InitCase(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out,
                                    GM_ADDR workspace, const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe);
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCase();
    __aicore__ inline void ProcessFullStreamKDynamic();

public:
    using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
    using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_CFG> mm;

private:
    __aicore__ inline void ComputeTile(uint32_t tileIndex);
    __aicore__ inline void ApplyScale(GlobalTensor<int32_t>& mmOut, uint32_t mStart, uint32_t nStart,
                                      uint32_t curM, uint32_t curN);
    template <uint32_t CASE_ID>
    __aicore__ inline void ComputeTileCase(uint32_t tileIndex);
    template <uint32_t CASE_ID>
    __aicore__ inline void ApplyScaleCase(GlobalTensor<int32_t>& mmOut, uint32_t mStart, uint32_t nStart,
                                          uint32_t curM, uint32_t curN);
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCase1StreamK();
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCase3StreamK();
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCase6StreamK();
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCase10StreamK();
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCase4AtomicStreamK();
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCaseFullStreamK();
    template <uint32_t CASE_ID>
    __aicore__ inline void ReduceCase1StreamK();
    template <uint32_t CASE_ID>
    __aicore__ inline void ProcessCase2VectorDot();
    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }
    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment) const
    {
        return (value + alignment - 1U) / alignment * alignment;
    }
    __aicore__ inline bfloat16_t FloatToBfloat16Rne(float value) const
    {
        uint32_t bits = AscendC::GetScalarBitcodeValue<float, uint32_t>(value);
        bits += 0x7fffU + ((bits >> 16U) & 1U);
        const uint16_t result = static_cast<uint16_t>(bits >> 16U);
        return AscendC::GetScalarBitcodeValue<uint16_t, bfloat16_t>(result);
    }

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> mmOutQueue_;
    TQue<QuePosition::VECIN, 1> scaleQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> fp32Buffer_;
    TBuf<TPosition::VECCALC> addBuffer_;
    TBuf<TPosition::VECCALC> halfBuffer_;
    TBuf<TPosition::VECCALC> dotBuffer_;
    TBuf<TPosition::VECCALC> reduceBuffer_;

    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int8_t> x2Gm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<bfloat16_t> outGm_;
    GlobalTensor<int32_t> mmWorkspaceGm_;
    GM_ADDR workspace_ = nullptr;

    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 0;
    uint32_t m_ = 0;
    uint32_t n_ = 0;
    uint32_t k_ = 0;
    uint32_t tileM_ = 0;
    uint32_t tileN_ = 0;
    uint32_t tileCountN_ = 0;
    uint32_t tileCount_ = 0;
    bool scaleIsScalar_ = false;
    uint32_t fullStreamKMode_ = 0;
    uint64_t workspacePerCore_ = 0;
    TCubeTiling matmulTiling_{};
};

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                                        GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace,
    const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe)
{
    pipe_ = pipe;
    blockIdx_ = GetBlockIdx();
    blockNum_ = tilingData->usedCoreNum;
    m_ = tilingData->m;
    n_ = tilingData->n;
    k_ = tilingData->k;
    tileM_ = tilingData->tileM;
    tileN_ = tilingData->tileN;
    tileCountN_ = tilingData->tileCountN;
    tileCount_ = tilingData->tileCount;
    scaleIsScalar_ = tilingData->scaleIsScalar != 0U;
    fullStreamKMode_ = tilingData->reserved;
    workspacePerCore_ = tilingData->workspacePerCore;
    matmulTiling_ = tilingData->matmulTiling;

    x1Gm_.SetGlobalBuffer((__gm__ int8_t*)x1);
    x2Gm_.SetGlobalBuffer((__gm__ int8_t*)x2);
    scaleGm_.SetGlobalBuffer((__gm__ float*)scale);
    pertokenScaleGm_.SetGlobalBuffer((__gm__ float*)pertokenScale);
    outGm_.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    workspace_ = workspace;

    const uint32_t alignedTileN = AlignUp(tileN_, 8U);
    pipe_->InitBuffer(mmOutQueue_, 1, tileM_ * alignedTileN * sizeof(int32_t));
    const uint64_t scaleQueueBytes = fullStreamKMode_ == 1U
                                         ? static_cast<uint64_t>(tileM_) * alignedTileN * sizeof(int32_t)
                                         : static_cast<uint64_t>(alignedTileN) * sizeof(float);
    pipe_->InitBuffer(scaleQueue_, 1, scaleQueueBytes);
    pipe_->InitBuffer(outputQueue_, 1, tileM_ * AlignUp(tileN_, 16U) * sizeof(bfloat16_t));
    pipe_->InitBuffer(fp32Buffer_, tileM_ * alignedTileN * sizeof(float));

    GM_ADDR coreWorkspace = workspace + static_cast<uint64_t>(blockIdx_) * workspacePerCore_;
    mmWorkspaceGm_.SetGlobalBuffer((__gm__ int32_t*)coreWorkspace);
    mm.SetWorkspace(coreWorkspace, workspacePerCore_);
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::InitCase(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace,
    const QuantBatchMatMulV3TilingData* tilingData, TPipe* pipe)
{
    using CP = CaseParam<CASE_ID>;
    pipe_ = pipe;
    blockIdx_ = GetBlockIdx();
    blockNum_ = tilingData->usedCoreNum;
    m_ = CP::M;
    n_ = CP::N;
    k_ = CP::K;
    tileM_ = CP::TILE_M;
    tileN_ = CP::TILE_N;
    tileCountN_ = CP::TILE_COUNT_N;
    tileCount_ = CP::TILE_COUNT;
    scaleIsScalar_ = CP::SCALE_SCALAR;
    fullStreamKMode_ = tilingData->reserved;
    workspacePerCore_ = CP::WORKSPACE_PER_CORE;
    matmulTiling_ = tilingData->matmulTiling;

    x1Gm_.SetGlobalBuffer((__gm__ int8_t*)x1);
    x2Gm_.SetGlobalBuffer((__gm__ int8_t*)x2);
    if constexpr (CASE_ID == 1U) {
        x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    scaleGm_.SetGlobalBuffer((__gm__ float*)scale);
    pertokenScaleGm_.SetGlobalBuffer((__gm__ float*)pertokenScale);
    outGm_.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    workspace_ = workspace;
    constexpr uint32_t vecBufferRows = CASE_ID == 4U ? 16U : (CASE_ID == 15U ? 8U : CP::TILE_M);
    pipe_->InitBuffer(mmOutQueue_, 1, vecBufferRows * CP::ALIGNED_TILE_N_FLOAT * sizeof(int32_t));
    if constexpr (CASE_ID >= 3U && CASE_ID <= 15U) {
        constexpr uint32_t scaleQueueFactor = CASE_ID == 15U ? 11U : 1U;
        pipe_->InitBuffer(scaleQueue_, 1,
                          scaleQueueFactor * vecBufferRows * CP::ALIGNED_TILE_N_FLOAT * sizeof(int32_t));
    } else if constexpr (!CP::SCALE_SCALAR) {
        pipe_->InitBuffer(scaleQueue_, 1, CP::ALIGNED_TILE_N_FLOAT * sizeof(float));
    }
    pipe_->InitBuffer(outputQueue_, 1, vecBufferRows * CP::ALIGNED_TILE_N_OUT * sizeof(bfloat16_t));
    pipe_->InitBuffer(fp32Buffer_, vecBufferRows * CP::ALIGNED_TILE_N_FLOAT * sizeof(float));
    if constexpr (CASE_ID == 4U) {
        pipe_->InitBuffer(addBuffer_, vecBufferRows * CP::ALIGNED_TILE_N_FLOAT * sizeof(int32_t));
    }
    if constexpr (CASE_ID == 2U) {
        constexpr uint32_t dotChunk = 8192U;
        pipe_->InitBuffer(halfBuffer_, 2U * dotChunk * sizeof(half));
        pipe_->InitBuffer(dotBuffer_, 3U * dotChunk * sizeof(float));
        pipe_->InitBuffer(reduceBuffer_, dotChunk * sizeof(float));
    }

    GM_ADDR coreWorkspace = workspace + static_cast<uint64_t>(blockIdx_) * workspacePerCore_;
    mmWorkspaceGm_.SetGlobalBuffer((__gm__ int32_t*)coreWorkspace);
    mm.SetWorkspace(coreWorkspace, workspacePerCore_);
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ApplyScaleCase(GlobalTensor<int32_t>& mmOut, uint32_t mStart,
                                                                  uint32_t nStart, uint32_t curM, uint32_t curN)
{
    using CP = CaseParam<CASE_ID>;
    if constexpr (CASE_ID == 1U) {
        LocalTensor<int32_t> mmLocal = mmOutQueue_.AllocTensor<int32_t>();
        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

        DataCopy(mmLocal, mmOut, CP::TILE_N);
        DataCopy(scaleLocal, scaleGm_[nStart], CP::TILE_N);

        mmOutQueue_.EnQue(mmLocal);
        scaleQueue_.EnQue(scaleLocal);
        mmLocal = mmOutQueue_.DeQue<int32_t>();
        scaleLocal = scaleQueue_.DeQue<float>();

        Cast(fp32Local, mmLocal, RoundMode::CAST_NONE, CP::TILE_N);
        PipeBarrier<PIPE_V>();
        Mul(fp32Local, fp32Local, scaleLocal, CP::TILE_N);
        PipeBarrier<PIPE_V>();
        Muls(fp32Local, fp32Local, pertokenScaleGm_.GetValue(0), CP::TILE_N);
        PipeBarrier<PIPE_V>();
        Cast(outLocal, fp32Local, RoundMode::CAST_RINT, CP::TILE_N);

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopy(outGm_[nStart], outLocal, CP::TILE_N);

        mmOutQueue_.FreeTensor(mmLocal);
        scaleQueue_.FreeTensor(scaleLocal);
        outputQueue_.FreeTensor(outLocal);
        return;
    }
    if constexpr (CASE_ID == 2U) {
        const uint32_t alignedNFloat = AlignUp(curN, 8U);
        LocalTensor<int32_t> mmLocal = mmOutQueue_.AllocTensor<int32_t>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();

        DataCopyParams mmCopyParams{};
        mmCopyParams.blockCount = static_cast<uint16_t>(curM);
        mmCopyParams.blockLen = static_cast<uint16_t>(sizeof(int32_t));
        mmCopyParams.srcStride = 0;
        mmCopyParams.dstStride = 0;
        DataCopyPadParams padParams;
        DataCopyPad(mmLocal, mmOut, mmCopyParams, padParams);
        mmOutQueue_.EnQue(mmLocal);
        mmLocal = mmOutQueue_.DeQue<int32_t>();

        if ASCEND_IS_AIV {
            const float scalarScale = scaleGm_.GetValue(0);
            for (uint32_t row = 0; row < curM; ++row) {
                const uint32_t rowId = mStart + row;
                const int32_t acc = mmLocal.GetValue(row * alignedNFloat);
                const float value = static_cast<float>(acc) * scalarScale * pertokenScaleGm_.GetValue(rowId);
                outLocal.SetValue(row * CP::ALIGNED_TILE_N_OUT, FloatToBfloat16Rne(value));
            }
        }

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopyExtParams outCopyParams{};
        outCopyParams.blockCount = static_cast<uint16_t>(curM);
        outCopyParams.blockLen = static_cast<uint32_t>(sizeof(bfloat16_t));
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride = 0;
        DataCopyPad(outGm_[mStart], outLocal, outCopyParams);

        mmOutQueue_.FreeTensor(mmLocal);
        outputQueue_.FreeTensor(outLocal);
        return;
    }
    const uint32_t alignedNFloat = AlignUp(curN, 8U);
    const uint32_t alignedNOut = AlignUp(curN, 16U);
    LocalTensor<int32_t> mmLocal = mmOutQueue_.AllocTensor<int32_t>();
    LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
    LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();
    constexpr bool USE_ALIGNED_COPY_IN =
        CASE_ID == 3U || CASE_ID == 6U || CASE_ID == 8U || CASE_ID == 10U || CASE_ID == 11U;

    DataCopyParams mmCopyParams{};
    mmCopyParams.blockCount = static_cast<uint16_t>(curM);
    mmCopyParams.srcStride = 0;
    mmCopyParams.dstStride = 0;
    if constexpr (USE_ALIGNED_COPY_IN) {
        mmCopyParams.blockLen = static_cast<uint16_t>((curN * sizeof(int32_t)) / 32U);
        DataCopy(mmLocal, mmOut, mmCopyParams);
    } else {
        mmCopyParams.blockLen = static_cast<uint16_t>(curN * sizeof(int32_t));
        DataCopyPadParams padParams;
        DataCopyPad(mmLocal, mmOut, mmCopyParams, padParams);
    }

    if constexpr (CP::SCALE_SCALAR) {
        mmOutQueue_.EnQue(mmLocal);
        mmLocal = mmOutQueue_.DeQue<int32_t>();

        const float scalarScale = scaleGm_.GetValue(0);
        for (uint32_t row = 0; row < curM; ++row) {
            const uint32_t floatOffset = row * alignedNFloat;
            const uint32_t outOffset = row * alignedNOut;
            Cast(fp32Local[floatOffset], mmLocal[floatOffset], RoundMode::CAST_NONE, curN);
            PipeBarrier<PIPE_V>();
            const float tokenScale = pertokenScaleGm_.GetValue(mStart + row);
            Muls(fp32Local[floatOffset], fp32Local[floatOffset], scalarScale * tokenScale, curN);
            PipeBarrier<PIPE_V>();
            Cast(outLocal[outOffset], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
        }
    } else {
        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        DataCopyParams scaleCopyParams{};
        scaleCopyParams.blockCount = 1;
        scaleCopyParams.srcStride = 0;
        scaleCopyParams.dstStride = 0;
        if constexpr (USE_ALIGNED_COPY_IN) {
            scaleCopyParams.blockLen = static_cast<uint16_t>((curN * sizeof(float)) / 32U);
            DataCopy(scaleLocal, scaleGm_[nStart], scaleCopyParams);
        } else {
            scaleCopyParams.blockLen = static_cast<uint16_t>(curN * sizeof(float));
            DataCopyPadParams padParams;
            DataCopyPad(scaleLocal, scaleGm_[nStart], scaleCopyParams, padParams);
        }
        scaleQueue_.EnQue(scaleLocal);
        mmOutQueue_.EnQue(mmLocal);
        mmLocal = mmOutQueue_.DeQue<int32_t>();
        scaleLocal = scaleQueue_.DeQue<float>();

        for (uint32_t row = 0; row < curM; ++row) {
            const uint32_t floatOffset = row * alignedNFloat;
            const uint32_t outOffset = row * alignedNOut;
            Cast(fp32Local[floatOffset], mmLocal[floatOffset], RoundMode::CAST_NONE, curN);
            PipeBarrier<PIPE_V>();
            const float tokenScale = pertokenScaleGm_.GetValue(mStart + row);
            Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, curN);
            PipeBarrier<PIPE_V>();
            Muls(fp32Local[floatOffset], fp32Local[floatOffset], tokenScale, curN);
            PipeBarrier<PIPE_V>();
            Cast(outLocal[outOffset], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
        }
        scaleQueue_.FreeTensor(scaleLocal);
    }

    outputQueue_.EnQue(outLocal);
    outLocal = outputQueue_.DeQue<bfloat16_t>();
    DataCopyExtParams outCopyParams{};
    outCopyParams.blockCount = static_cast<uint16_t>(curM);
    outCopyParams.blockLen = static_cast<uint32_t>(curN * sizeof(bfloat16_t));
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = static_cast<uint32_t>((CP::N - curN) * sizeof(bfloat16_t));
    DataCopyPad(outGm_[static_cast<uint64_t>(mStart) * CP::N + nStart], outLocal, outCopyParams);

    mmOutQueue_.FreeTensor(mmLocal);
    outputQueue_.FreeTensor(outLocal);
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
    mmCopyParams.srcStride = 0;
    mmCopyParams.dstStride = 0;
    DataCopyPadParams padParams;
    DataCopyPad(mmLocal, mmOut, mmCopyParams, padParams);

    if (!scaleIsScalar_) {
        DataCopyParams scaleCopyParams{};
        scaleCopyParams.blockCount = 1;
        scaleCopyParams.blockLen = static_cast<uint16_t>(curN * sizeof(float));
        scaleCopyParams.srcStride = 0;
        scaleCopyParams.dstStride = 0;
        DataCopyPad(scaleLocal, scaleGm_[nStart], scaleCopyParams, padParams);
        scaleQueue_.EnQue(scaleLocal);
    }
    mmOutQueue_.EnQue(mmLocal);
    mmLocal = mmOutQueue_.DeQue<int32_t>();
    if (!scaleIsScalar_) {
        scaleLocal = scaleQueue_.DeQue<float>();
    }

    const float scalarScale = scaleIsScalar_ ? scaleGm_.GetValue(0) : 0.0f;
    for (uint32_t row = 0; row < curM; ++row) {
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
        const float tokenScale = pertokenScaleGm_.GetValue(mStart + row);
        Muls(fp32Local[floatOffset], fp32Local[floatOffset], tokenScale, curN);
        PipeBarrier<PIPE_V>();
        Cast(outLocal[outOffset], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
    }

    outputQueue_.EnQue(outLocal);
    outLocal = outputQueue_.DeQue<bfloat16_t>();
    DataCopyExtParams outCopyParams{};
    outCopyParams.blockCount = static_cast<uint16_t>(curM);
    outCopyParams.blockLen = static_cast<uint32_t>(curN * sizeof(bfloat16_t));
    outCopyParams.srcStride = 0;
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
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ComputeTileCase(uint32_t tileIndex)
{
    using CP = CaseParam<CASE_ID>;
    if constexpr (CASE_ID == 1U) {
        const uint32_t nStart = tileIndex * CP::TILE_N;
        mm.SetTail(1U, CP::TILE_N, CP::K);
        mm.SetTensorA(x1Gm_[0], false);
        mm.SetTensorB(x2Gm_[nStart], false);
        mm.template Iterate<false>();
        GlobalTensor<int32_t> mmOut = mm.GetTensorC();
        this->template ApplyScaleCase<CASE_ID>(mmOut, 0U, nStart, 1U, CP::TILE_N);
        return;
    }
    const uint32_t tileMIndex = tileIndex / CP::TILE_COUNT_N;
    const uint32_t tileNIndex = tileIndex % CP::TILE_COUNT_N;
    const uint32_t mStart = tileMIndex * CP::TILE_M;
    const uint32_t nStart = tileNIndex * CP::TILE_N;
    const uint32_t curM = Min(CP::TILE_M, CP::M - mStart);
    const uint32_t curN = Min(CP::TILE_N, CP::N - nStart);

    mm.SetTail(curM, curN, CP::K);
    mm.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * CP::K], false);
    mm.SetTensorB(x2Gm_[nStart], false);
    mm.template Iterate<false>();
    GlobalTensor<int32_t> mmOut = mm.GetTensorC();
    this->template ApplyScaleCase<CASE_ID>(mmOut, mStart, nStart, curM, curN);
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ReduceCase1StreamK()
{
    using CP = CaseParam<CASE_ID>;
    const uint32_t splitNum = (blockNum_ + 1U) / 2U;
    constexpr uint64_t workspaceStride = CP::WORKSPACE_PER_CORE / sizeof(int32_t);
    GlobalTensor<int32_t> workspaceGm;
    workspaceGm.SetGlobalBuffer((__gm__ int32_t*)workspace_,
                                static_cast<uint64_t>(blockNum_) * workspaceStride);
    LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
    LocalTensor<int32_t> tmpLocal = scaleQueue_.AllocTensor<int32_t>();
    LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
    LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

    if ASCEND_IS_AIV {
        const uint32_t colsPerBlock = (CP::TILE_N + blockNum_ - 1U) / blockNum_;
        const uint32_t colStart = blockIdx_ * colsPerBlock;
        if (colStart >= CP::TILE_N) {
            mmOutQueue_.FreeTensor(accLocal);
            scaleQueue_.FreeTensor(tmpLocal);
            outputQueue_.FreeTensor(outLocal);
            return;
        }
        const uint32_t curCols = Min(colsPerBlock, CP::TILE_N - colStart);

        DataCopy(accLocal, workspaceGm[colStart], curCols);
        mmOutQueue_.EnQue(accLocal);
        accLocal = mmOutQueue_.DeQue<int32_t>();

        for (uint32_t splitIdx = 1U; splitIdx < splitNum; ++splitIdx) {
            const uint64_t workspaceOffset = static_cast<uint64_t>(splitIdx) * 2U * workspaceStride + colStart;
            DataCopy(tmpLocal, workspaceGm[workspaceOffset], curCols);
            scaleQueue_.EnQue(tmpLocal);
            tmpLocal = scaleQueue_.DeQue<int32_t>();
            for (uint32_t col = 0U; col < curCols; ++col) {
                accLocal.SetValue(col, accLocal.GetValue(col) + tmpLocal.GetValue(col));
            }
        }
        scaleQueue_.FreeTensor(tmpLocal);

        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        DataCopy(scaleLocal, scaleGm_[colStart], curCols);
        scaleQueue_.EnQue(scaleLocal);
        scaleLocal = scaleQueue_.DeQue<float>();
        const float tokenScale = pertokenScaleGm_.GetValue(0);
        Muls(scaleLocal, scaleLocal, tokenScale, curCols);
        PipeBarrier<PIPE_V>();
        Cast(fp32Local, accLocal, RoundMode::CAST_NONE, curCols);
        PipeBarrier<PIPE_V>();
        Mul(fp32Local, fp32Local, scaleLocal, curCols);
        PipeBarrier<PIPE_V>();
        Cast(outLocal, fp32Local, RoundMode::CAST_RINT, curCols);
        scaleQueue_.FreeTensor(scaleLocal);

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopy(outGm_[colStart], outLocal, curCols);
    }

    mmOutQueue_.FreeTensor(accLocal);
    outputQueue_.FreeTensor(outLocal);
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCase1StreamK()
{
    using CP = CaseParam<CASE_ID>;
    const uint32_t splitNum = (blockNum_ + 1U) / 2U;
    const uint32_t logicBlockIdx = blockIdx_ / 2U;
    const uint32_t splitK = (CP::K + splitNum - 1U) / splitNum;
    const uint32_t kStart = logicBlockIdx * splitK;

    if ASCEND_IS_AIV {
        if (blockIdx_ >= blockNum_) {
            SyncAll();
            return;
        }
        if ((blockIdx_ & 1U) != 0U) {
            SyncAll();
            this->template ReduceCase1StreamK<CASE_ID>();
            return;
        }
    }
    if (blockIdx_ >= blockNum_ || (blockIdx_ & 1U) != 0U) {
        return;
    }

    if (kStart < CP::K) {
        const uint32_t curK = Min(splitK, CP::K - kStart);
        mm.SetOrgShape(CP::M, CP::N, curK, curK, CP::N);
        mm.SetTail(1U, CP::TILE_N, curK);
        mm.SetTensorA(x1Gm_[kStart], false);
        mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * CP::N], false);
        mm.template Iterate<false>();
        (void)mm.GetTensorC();
    }

    if ASCEND_IS_AIV {
        SyncAll();
        this->template ReduceCase1StreamK<CASE_ID>();
    }
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessFullStreamKDynamic()
{
    const uint64_t workspaceStride = workspacePerCore_ / sizeof(int32_t);
    const uint32_t rawSplitNum = tileCount_ == 0U ? 1U : blockNum_ / tileCount_;
    const uint32_t splitNum = rawSplitNum == 0U ? 1U : rawSplitNum;
    const uint32_t totalWork = tileCount_ * splitNum;
    const uint32_t splitK = (k_ + splitNum - 1U) / splitNum;
    GlobalTensor<int32_t> partialGm;
    partialGm.SetGlobalBuffer((__gm__ int32_t*)workspace_, static_cast<uint64_t>(blockNum_) * workspaceStride);

    for (uint32_t workIndex = blockIdx_; workIndex < totalWork; workIndex += blockNum_) {
        const uint32_t tileIndex = workIndex / splitNum;
        const uint32_t splitIndex = workIndex - tileIndex * splitNum;
        const uint32_t tileMIndex = tileIndex / tileCountN_;
        const uint32_t tileNIndex = tileIndex - tileMIndex * tileCountN_;
        const uint32_t mStart = tileMIndex * tileM_;
        const uint32_t nStart = tileNIndex * tileN_;
        const uint32_t curM = Min(tileM_, m_ - mStart);
        const uint32_t curN = Min(tileN_, n_ - nStart);
        const uint32_t kStart = splitIndex * splitK;
        if (kStart < k_) {
            const uint32_t curK = Min(splitK, k_ - kStart);
            mm.SetOrgShape(m_, n_, k_, k_, n_);
            mm.SetSingleShape(curM, curN, curK);
            mm.SetTail(curM, curN, curK);
            mm.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * k_ + kStart], false);
            mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * n_ + nStart], false);
            mm.template Iterate<false>();
            (void)mm.GetTensorC();
        }
    }

    if ASCEND_IS_AIV {
        SyncAll();
        for (uint32_t tileIndex = blockIdx_; tileIndex < tileCount_; tileIndex += blockNum_) {
            const uint32_t tileMIndex = tileIndex / tileCountN_;
            const uint32_t tileNIndex = tileIndex - tileMIndex * tileCountN_;
            const uint32_t mStart = tileMIndex * tileM_;
            const uint32_t nStart = tileNIndex * tileN_;
            const uint32_t curM = Min(tileM_, m_ - mStart);
            const uint32_t curN = Min(tileN_, n_ - nStart);
            const uint32_t alignedNFloat = AlignUp(curN, 8U);
            const uint32_t alignedNOut = AlignUp(curN, 16U);
            const uint32_t elemCount = curM * alignedNFloat;

            LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
            LocalTensor<int32_t> tmpLocal = scaleQueue_.AllocTensor<int32_t>();
            LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
            LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

            DataCopyParams copyParams{};
            copyParams.blockCount = static_cast<uint16_t>(curM);
            copyParams.blockLen = static_cast<uint16_t>(curN * sizeof(int32_t));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPadParams padParams;
            DataCopyPad(accLocal, partialGm[static_cast<uint64_t>(tileIndex) * splitNum * workspaceStride],
                        copyParams, padParams);
            mmOutQueue_.EnQue(accLocal);
            accLocal = mmOutQueue_.DeQue<int32_t>();

            for (uint32_t splitIdx = 1U; splitIdx < splitNum; ++splitIdx) {
                const uint64_t workspaceOffset =
                    (static_cast<uint64_t>(tileIndex) * splitNum + splitIdx) * workspaceStride;
                DataCopyPad(tmpLocal, partialGm[workspaceOffset], copyParams, padParams);
                scaleQueue_.EnQue(tmpLocal);
                tmpLocal = scaleQueue_.DeQue<int32_t>();
                for (uint32_t elem = 0U; elem < elemCount; ++elem) {
                    accLocal.SetValue(elem, accLocal.GetValue(elem) + tmpLocal.GetValue(elem));
                }
            }
            scaleQueue_.FreeTensor(tmpLocal);

            LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
            if (!scaleIsScalar_) {
                DataCopy(scaleLocal, scaleGm_[nStart], curN);
                scaleQueue_.EnQue(scaleLocal);
                scaleLocal = scaleQueue_.DeQue<float>();
            }

            for (uint32_t row = 0U; row < curM; ++row) {
                const uint32_t floatOffset = row * alignedNFloat;
                const uint32_t outOffset = row * alignedNOut;
                Cast(fp32Local[floatOffset], accLocal[floatOffset], RoundMode::CAST_NONE, curN);
                PipeBarrier<PIPE_V>();
                if (scaleIsScalar_) {
                    const float scalarScale = scaleGm_.GetValue(0) * pertokenScaleGm_.GetValue(mStart + row);
                    Muls(fp32Local[floatOffset], fp32Local[floatOffset], scalarScale, curN);
                } else {
                    Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, curN);
                    PipeBarrier<PIPE_V>();
                    Muls(fp32Local[floatOffset], fp32Local[floatOffset], pertokenScaleGm_.GetValue(mStart + row),
                         curN);
                }
                PipeBarrier<PIPE_V>();
                Cast(outLocal[outOffset], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
            }

            outputQueue_.EnQue(outLocal);
            outLocal = outputQueue_.DeQue<bfloat16_t>();
            DataCopyExtParams outCopyParams{};
            outCopyParams.blockCount = static_cast<uint16_t>(curM);
            outCopyParams.blockLen = static_cast<uint32_t>(curN * sizeof(bfloat16_t));
            outCopyParams.srcStride = 0;
            outCopyParams.dstStride = static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t));
            DataCopyPad(outGm_[static_cast<uint64_t>(mStart) * n_ + nStart], outLocal, outCopyParams);

            mmOutQueue_.FreeTensor(accLocal);
            scaleQueue_.FreeTensor(scaleLocal);
            outputQueue_.FreeTensor(outLocal);
        }
    }
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCase6StreamK()
{
    using CP = CaseParam<CASE_ID>;
    constexpr uint64_t workspaceStride = CP::WORKSPACE_PER_CORE / sizeof(int32_t);
    const uint32_t splitNum = blockNum_;
    const uint32_t splitK = (CP::K + splitNum - 1U) / splitNum;
    GlobalTensor<int32_t> partialGm;
    partialGm.SetGlobalBuffer((__gm__ int32_t*)workspace_, static_cast<uint64_t>(blockNum_) * workspaceStride);

    if (blockIdx_ < splitNum) {
        const uint32_t kStart = blockIdx_ * splitK;
        if (kStart < CP::K) {
            const uint32_t curK = Min(splitK, CP::K - kStart);
            mm.SetOrgShape(CP::M, CP::N, CP::K, CP::K, CP::N);
            mm.SetSingleShape(CP::M, CP::N, curK);
            mm.SetTail(CP::M, CP::N, curK);
            mm.SetTensorA(x1Gm_[kStart], false);
            mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * CP::N], false);
            mm.template Iterate<false>();
            (void)mm.GetTensorC();
        }
    }

    if ASCEND_IS_AIV {
        SyncAll();
        const uint32_t rowsPerBlock = (CP::M + blockNum_ - 1U) / blockNum_;
        const uint32_t rowStart = blockIdx_ * rowsPerBlock;
        if (rowStart >= CP::M) {
            return;
        }
        const uint32_t curRows = Min(rowsPerBlock, CP::M - rowStart);
        constexpr uint32_t alignedNFloat = (CP::N + 7U) / 8U * 8U;
        constexpr uint32_t alignedNOut = (CP::N + 15U) / 16U * 16U;
        const uint32_t elemCount = curRows * alignedNFloat;

        LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
        LocalTensor<int32_t> tmpLocal = scaleQueue_.AllocTensor<int32_t>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

        DataCopyParams copyParams{};
        copyParams.blockCount = static_cast<uint16_t>(curRows);
        copyParams.blockLen = static_cast<uint16_t>(CP::N * sizeof(int32_t));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadParams padParams;
        DataCopyPad(accLocal, partialGm[static_cast<uint64_t>(rowStart) * CP::N], copyParams, padParams);
        mmOutQueue_.EnQue(accLocal);
        accLocal = mmOutQueue_.DeQue<int32_t>();

        for (uint32_t splitIdx = 1U; splitIdx < splitNum; ++splitIdx) {
            const uint64_t workspaceOffset = static_cast<uint64_t>(splitIdx) * workspaceStride +
                                             static_cast<uint64_t>(rowStart) * CP::N;
            DataCopyPad(tmpLocal, partialGm[workspaceOffset], copyParams, padParams);
            scaleQueue_.EnQue(tmpLocal);
            tmpLocal = scaleQueue_.DeQue<int32_t>();
            if constexpr (CASE_ID == 7U) {
                Add(accLocal, accLocal, tmpLocal, elemCount);
                PipeBarrier<PIPE_ALL>();
            } else if constexpr (CASE_ID == 9U || CASE_ID == 12U) {
                Add(accLocal, accLocal, tmpLocal, elemCount);
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t elem = 0U; elem < elemCount; ++elem) {
                    accLocal.SetValue(elem, accLocal.GetValue(elem) + tmpLocal.GetValue(elem));
                }
            }
        }
        scaleQueue_.FreeTensor(tmpLocal);

        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        DataCopy(scaleLocal, scaleGm_[0], CP::N);
        scaleQueue_.EnQue(scaleLocal);
        scaleLocal = scaleQueue_.DeQue<float>();

        for (uint32_t row = 0U; row < curRows; ++row) {
            const uint32_t floatOffset = row * alignedNFloat;
            const uint32_t outOffset = row * alignedNOut;
            Cast(fp32Local[floatOffset], accLocal[floatOffset], RoundMode::CAST_NONE, CP::N);
            PipeBarrier<PIPE_V>();
            Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, CP::N);
            PipeBarrier<PIPE_V>();
            Muls(fp32Local[floatOffset], fp32Local[floatOffset], pertokenScaleGm_.GetValue(rowStart + row), CP::N);
            PipeBarrier<PIPE_V>();
            Cast(outLocal[outOffset], fp32Local[floatOffset], RoundMode::CAST_RINT, CP::N);
        }

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopyExtParams outCopyParams{};
        outCopyParams.blockCount = static_cast<uint16_t>(curRows);
        outCopyParams.blockLen = static_cast<uint32_t>(CP::N * sizeof(bfloat16_t));
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride = 0;
        DataCopyPad(outGm_[static_cast<uint64_t>(rowStart) * CP::N], outLocal, outCopyParams);

        mmOutQueue_.FreeTensor(accLocal);
        scaleQueue_.FreeTensor(scaleLocal);
        outputQueue_.FreeTensor(outLocal);
    }
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCase10StreamK()
{
    using CP = CaseParam<CASE_ID>;
    constexpr uint64_t workspaceStride = CP::WORKSPACE_PER_CORE / sizeof(int32_t);
    constexpr uint32_t splitNum = 4U;
    const uint32_t rowPartsPerTile = blockNum_ >= 24U ? 6U : 4U;
    const uint32_t rowsPerPart = (CP::M + rowPartsPerTile - 1U) / rowPartsPerTile;
    const uint32_t totalWork = CP::TILE_COUNT * splitNum;
    const uint32_t splitK = (CP::K + splitNum - 1U) / splitNum;
    GlobalTensor<int32_t> partialGm;
    partialGm.SetGlobalBuffer((__gm__ int32_t*)workspace_, static_cast<uint64_t>(blockNum_) * workspaceStride);

    for (uint32_t workIndex = blockIdx_; workIndex < totalWork; workIndex += blockNum_) {
        const uint32_t tileIndex = workIndex / splitNum;
        const uint32_t splitIndex = workIndex - tileIndex * splitNum;
        const uint32_t nStart = tileIndex * CP::TILE_N;
        const uint32_t curN = Min(CP::TILE_N, CP::N - nStart);
        const uint32_t kStart = splitIndex * splitK;
        if (kStart < CP::K) {
            const uint32_t curK = Min(splitK, CP::K - kStart);
            mm.SetOrgShape(CP::M, CP::N, CP::K, CP::K, CP::N);
            mm.SetSingleShape(CP::M, curN, curK);
            mm.SetTail(CP::M, curN, curK);
            mm.SetTensorA(x1Gm_[kStart], false);
            mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * CP::N + nStart], false);
            mm.template Iterate<false>();
            (void)mm.GetTensorC();
        }
    }

    if ASCEND_IS_AIV {
        SyncAll();
        const uint32_t tileIndex = blockIdx_ / rowPartsPerTile;
        if (tileIndex >= CP::TILE_COUNT_N) {
            return;
        }
        const uint32_t rowPart = blockIdx_ - tileIndex * rowPartsPerTile;
        const uint32_t rowStart = rowPart * rowsPerPart;
        if (rowStart >= CP::M) {
            return;
        }
        const uint32_t nStart = tileIndex * CP::TILE_N;
        const uint32_t curN = Min(CP::TILE_N, CP::N - nStart);
        const uint32_t curRows = Min(rowsPerPart, CP::M - rowStart);
        const uint32_t alignedNFloat = AlignUp(curN, 8U);
        const uint32_t alignedNOut = AlignUp(curN, 16U);
        const uint32_t elemCount = curRows * alignedNFloat;

        LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
        LocalTensor<int32_t> tmpLocal = scaleQueue_.AllocTensor<int32_t>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

        const uint64_t rowOffset = static_cast<uint64_t>(rowStart) * curN;
        DataCopy(accLocal, partialGm[static_cast<uint64_t>(tileIndex) * splitNum * workspaceStride + rowOffset],
                 elemCount);
        mmOutQueue_.EnQue(accLocal);
        accLocal = mmOutQueue_.DeQue<int32_t>();

        for (uint32_t splitIdx = 1U; splitIdx < splitNum; ++splitIdx) {
            const uint64_t workspaceOffset =
                (static_cast<uint64_t>(tileIndex) * splitNum + splitIdx) * workspaceStride + rowOffset;
            DataCopy(tmpLocal, partialGm[workspaceOffset], elemCount);
            scaleQueue_.EnQue(tmpLocal);
            tmpLocal = scaleQueue_.DeQue<int32_t>();
            Add(accLocal, accLocal, tmpLocal, elemCount);
            PipeBarrier<PIPE_ALL>();
        }
        scaleQueue_.FreeTensor(tmpLocal);

        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        DataCopy(scaleLocal, scaleGm_[nStart], curN);
        scaleQueue_.EnQue(scaleLocal);
        scaleLocal = scaleQueue_.DeQue<float>();

        Cast(fp32Local, accLocal, RoundMode::CAST_NONE, elemCount);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0U; row < curRows; ++row) {
            const uint32_t floatOffset = row * alignedNFloat;
            Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, curN);
            PipeBarrier<PIPE_V>();
            Muls(fp32Local[floatOffset], fp32Local[floatOffset], pertokenScaleGm_.GetValue(rowStart + row), curN);
            PipeBarrier<PIPE_V>();
            if (alignedNOut != alignedNFloat) {
                Cast(outLocal[row * alignedNOut], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
            }
        }
        if (alignedNOut == alignedNFloat) {
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, elemCount);
        }

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopyExtParams outCopyParams{};
        outCopyParams.blockCount = static_cast<uint16_t>(curRows);
        outCopyParams.blockLen = static_cast<uint32_t>(curN * sizeof(bfloat16_t));
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride = static_cast<uint32_t>((CP::N - curN) * sizeof(bfloat16_t));
        DataCopyPad(outGm_[static_cast<uint64_t>(rowStart) * CP::N + nStart], outLocal, outCopyParams);

        mmOutQueue_.FreeTensor(accLocal);
        scaleQueue_.FreeTensor(scaleLocal);
        outputQueue_.FreeTensor(outLocal);
    }
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCase4AtomicStreamK()
{
    using CP = CaseParam<CASE_ID>;
    constexpr uint64_t workspaceStride = CP::WORKSPACE_PER_CORE / sizeof(int32_t);
    const uint32_t splitNum = blockNum_ / CP::TILE_COUNT;
    const uint32_t totalWork = CP::TILE_COUNT * splitNum;
    const uint32_t splitK = (CP::K + splitNum - 1U) / splitNum;

    GlobalTensor<int32_t> accumGm;
    accumGm.SetGlobalBuffer((__gm__ int32_t*)(workspace_ + static_cast<uint64_t>(blockNum_) * workspacePerCore_),
                            static_cast<uint64_t>(CP::M) * CP::N);

    if ASCEND_IS_AIV {
        const uint32_t totalElems = CP::M * CP::N;
        const uint32_t elemsPerBlock = (totalElems + blockNum_ - 1U) / blockNum_;
        const uint32_t elemStart = blockIdx_ * elemsPerBlock;
        if (elemStart < totalElems) {
            InitOutput(accumGm[elemStart], Min(elemsPerBlock, totalElems - elemStart), static_cast<int32_t>(0));
        }
        SyncAll();
    }

    for (uint32_t workIndex = blockIdx_; workIndex < totalWork; workIndex += blockNum_) {
        const uint32_t tileIndex = workIndex / splitNum;
        const uint32_t splitIndex = workIndex - tileIndex * splitNum;
        const uint32_t tileMIndex = tileIndex / CP::TILE_COUNT_N;
        const uint32_t tileNIndex = tileIndex - tileMIndex * CP::TILE_COUNT_N;
        const uint32_t mStart = tileMIndex * CP::TILE_M;
        const uint32_t nStart = tileNIndex * CP::TILE_N;
        const uint32_t curM = Min(CP::TILE_M, CP::M - mStart);
        const uint32_t curN = Min(CP::TILE_N, CP::N - nStart);
        const uint32_t kStart = splitIndex * splitK;
        if (kStart < CP::K) {
            const uint32_t curK = Min(splitK, CP::K - kStart);
            mm.SetOrgShape(CP::M, CP::N, CP::K, CP::K, CP::N);
            mm.SetSingleShape(curM, curN, curK);
            mm.SetTail(curM, curN, curK);
            mm.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * CP::K + kStart], false);
            mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * CP::N + nStart], false);
            mm.template Iterate<false>();
            mm.GetTensorC(accumGm[static_cast<uint64_t>(mStart) * CP::N + nStart], 2U);
        }
    }

    if ASCEND_IS_AIV {
        SyncAll();
        const uint32_t rowPartsPerTile = blockNum_ / CP::TILE_COUNT;
        const uint32_t tileIndex = blockIdx_ / rowPartsPerTile;
        if (tileIndex >= CP::TILE_COUNT) {
            return;
        }
        const uint32_t rowPart = blockIdx_ - tileIndex * rowPartsPerTile;
        const uint32_t tileMIndex = tileIndex / CP::TILE_COUNT_N;
        const uint32_t tileNIndex = tileIndex - tileMIndex * CP::TILE_COUNT_N;
        const uint32_t mStart = tileMIndex * CP::TILE_M;
        const uint32_t nStart = tileNIndex * CP::TILE_N;
        const uint32_t curM = Min(CP::TILE_M, CP::M - mStart);
        const uint32_t curN = Min(CP::TILE_N, CP::N - nStart);
        const uint32_t rowsPerPart = (curM + rowPartsPerTile - 1U) / rowPartsPerTile;
        const uint32_t localMStart = rowPart * rowsPerPart;
        if (localMStart >= curM) {
            return;
        }
        const uint32_t curRows = Min(rowsPerPart, curM - localMStart);
        const uint32_t alignedNFloat = AlignUp(curN, 8U);
        const uint32_t alignedNOut = AlignUp(curN, 16U);
        const uint32_t elemCount = curRows * alignedNFloat;

        LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

        DataCopy(accLocal, accumGm[static_cast<uint64_t>(mStart + localMStart) * CP::N + nStart], elemCount);
        DataCopy(scaleLocal, scaleGm_[nStart], curN);
        mmOutQueue_.EnQue(accLocal);
        scaleQueue_.EnQue(scaleLocal);
        accLocal = mmOutQueue_.DeQue<int32_t>();
        scaleLocal = scaleQueue_.DeQue<float>();

        Cast(fp32Local, accLocal, RoundMode::CAST_NONE, elemCount);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0U; row < curRows; ++row) {
            const uint32_t floatOffset = row * alignedNFloat;
            Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, curN);
            PipeBarrier<PIPE_V>();
            Muls(fp32Local[floatOffset], fp32Local[floatOffset],
                 pertokenScaleGm_.GetValue(mStart + localMStart + row), curN);
            PipeBarrier<PIPE_V>();
            if (alignedNOut != alignedNFloat) {
                Cast(outLocal[row * alignedNOut], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
            }
        }
        if (alignedNOut == alignedNFloat) {
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, elemCount);
        }

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopy(outGm_[static_cast<uint64_t>(mStart + localMStart) * CP::N + nStart], outLocal, curRows * curN);

        mmOutQueue_.FreeTensor(accLocal);
        scaleQueue_.FreeTensor(scaleLocal);
        outputQueue_.FreeTensor(outLocal);
    }
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCaseFullStreamK()
{
    using CP = CaseParam<CASE_ID>;
    constexpr uint64_t workspaceStride = CP::WORKSPACE_PER_CORE / sizeof(int32_t);
    constexpr bool alignedFullNCopy =
        CASE_ID == 4U || CASE_ID == 5U || CASE_ID == 7U || CASE_ID == 8U || CASE_ID == 9U ||
        CASE_ID == 11U || CASE_ID == 12U || CASE_ID == 13U || CASE_ID == 14U || CASE_ID == 15U;
    const uint32_t rawSplitNum = blockNum_ / CP::TILE_COUNT;
    const uint32_t splitNum = rawSplitNum == 0U ? 1U : rawSplitNum;
    const uint32_t totalWork = CP::TILE_COUNT * splitNum;
    const uint32_t splitK = (CP::K + splitNum - 1U) / splitNum;
    GlobalTensor<int32_t> partialGm;
    partialGm.SetGlobalBuffer((__gm__ int32_t*)workspace_, static_cast<uint64_t>(blockNum_) * workspaceStride);

    for (uint32_t workIndex = blockIdx_; workIndex < totalWork; workIndex += blockNum_) {
        const uint32_t tileIndex = workIndex / splitNum;
        const uint32_t splitIndex = workIndex - tileIndex * splitNum;
        const uint32_t tileMIndex = tileIndex / CP::TILE_COUNT_N;
        const uint32_t tileNIndex = tileIndex - tileMIndex * CP::TILE_COUNT_N;
        const uint32_t mStart = tileMIndex * CP::TILE_M;
        const uint32_t nStart = tileNIndex * CP::TILE_N;
        const uint32_t curM = Min(CP::TILE_M, CP::M - mStart);
        const uint32_t curN = Min(CP::TILE_N, CP::N - nStart);
        const uint32_t kStart = splitIndex * splitK;
        if (kStart < CP::K) {
            const uint32_t curK = Min(splitK, CP::K - kStart);
            mm.SetOrgShape(CP::M, CP::N, CP::K, CP::K, CP::N);
            mm.SetSingleShape(curM, curN, curK);
            mm.SetTail(curM, curN, curK);
            mm.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * CP::K + kStart], false);
            mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * CP::N + nStart], false);
            if constexpr (CASE_ID == 4U) {
                const uint64_t workspaceOffset =
                    (static_cast<uint64_t>(tileIndex) * splitNum + splitIndex) * workspaceStride;
                mm.template IterateAll<true>(partialGm[workspaceOffset]);
            } else {
                mm.template Iterate<false>();
                (void)mm.GetTensorC();
            }
        }
    }
    if ASCEND_IS_AIV {
        SyncAll();
        const uint32_t rawRowParts = blockNum_ / CP::TILE_COUNT;
        const uint32_t rowPartsPerTile = rawRowParts == 0U ? 1U : rawRowParts;
        const uint32_t tileIndex = blockIdx_ / rowPartsPerTile;
        if (tileIndex >= CP::TILE_COUNT) {
            return;
        }
        const uint32_t rowPart = blockIdx_ - tileIndex * rowPartsPerTile;
        const uint32_t tileMIndex = tileIndex / CP::TILE_COUNT_N;
        const uint32_t tileNIndex = tileIndex - tileMIndex * CP::TILE_COUNT_N;
        const uint32_t mStart = tileMIndex * CP::TILE_M;
        const uint32_t nStart = tileNIndex * CP::TILE_N;
        const uint32_t curM = Min(CP::TILE_M, CP::M - mStart);
        const uint32_t curN = Min(CP::TILE_N, CP::N - nStart);
        const uint32_t rowsPerPart = (curM + rowPartsPerTile - 1U) / rowPartsPerTile;
        const uint32_t localMStart = rowPart * rowsPerPart;
        if (localMStart >= curM) {
            return;
        }
        const uint32_t curRows = Min(rowsPerPart, curM - localMStart);
        const uint32_t alignedNFloat = AlignUp(curN, 8U);
        const uint32_t alignedNOut = AlignUp(curN, 16U);
        const uint32_t elemCount = curRows * alignedNFloat;

        LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

        const uint64_t rowOffset = static_cast<uint64_t>(localMStart) * curN;
        const uint64_t firstPartialOffset =
            static_cast<uint64_t>(tileIndex) * splitNum * workspaceStride + rowOffset;
        if constexpr (alignedFullNCopy) {
            DataCopy(accLocal, partialGm[firstPartialOffset], elemCount);
        } else {
            DataCopyParams copyParams{};
            copyParams.blockCount = static_cast<uint16_t>(curRows);
            copyParams.blockLen = static_cast<uint16_t>(curN * sizeof(int32_t));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPadParams padParams;
            DataCopyPad(accLocal, partialGm[firstPartialOffset], copyParams, padParams);
        }
        mmOutQueue_.EnQue(accLocal);
        accLocal = mmOutQueue_.DeQue<int32_t>();

        if (splitNum > 1U) {
            LocalTensor<int32_t> tmpLocal = scaleQueue_.AllocTensor<int32_t>();
            LocalTensor<int32_t> addLocal;
            if constexpr (CASE_ID == 4U) {
                addLocal = addBuffer_.Get<int32_t>();
            }
            if constexpr (CASE_ID == 15U) {
                constexpr uint32_t maxBatchedExtraSplits = 11U;
                const uint32_t batchedExtraSplits = Min(splitNum - 1U, maxBatchedExtraSplits);
                for (uint32_t extraIdx = 0U; extraIdx < batchedExtraSplits; ++extraIdx) {
                    const uint32_t splitIdx = extraIdx + 1U;
                    const uint64_t workspaceOffset =
                        (static_cast<uint64_t>(tileIndex) * splitNum + splitIdx) * workspaceStride + rowOffset;
                    DataCopy(tmpLocal[extraIdx * elemCount], partialGm[workspaceOffset], elemCount);
                }
                scaleQueue_.EnQue(tmpLocal);
                tmpLocal = scaleQueue_.DeQue<int32_t>();
                PipeBarrier<PIPE_ALL>();
                for (uint32_t extraIdx = 0U; extraIdx < batchedExtraSplits; ++extraIdx) {
                    Add(accLocal, accLocal, tmpLocal[extraIdx * elemCount], elemCount);
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t splitIdx = batchedExtraSplits + 1U; splitIdx < splitNum; ++splitIdx) {
                    const uint64_t workspaceOffset =
                        (static_cast<uint64_t>(tileIndex) * splitNum + splitIdx) * workspaceStride + rowOffset;
                    DataCopy(tmpLocal, partialGm[workspaceOffset], elemCount);
                    scaleQueue_.EnQue(tmpLocal);
                    tmpLocal = scaleQueue_.DeQue<int32_t>();
                    Add(accLocal, accLocal, tmpLocal, elemCount);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                for (uint32_t splitIdx = 1U; splitIdx < splitNum; ++splitIdx) {
                    const uint64_t workspaceOffset =
                        (static_cast<uint64_t>(tileIndex) * splitNum + splitIdx) * workspaceStride + rowOffset;
                    if constexpr (alignedFullNCopy) {
                        DataCopy(tmpLocal, partialGm[workspaceOffset], elemCount);
                    } else {
                        DataCopyParams copyParams{};
                        copyParams.blockCount = static_cast<uint16_t>(curRows);
                        copyParams.blockLen = static_cast<uint16_t>(curN * sizeof(int32_t));
                        copyParams.srcStride = 0;
                        copyParams.dstStride = 0;
                        DataCopyPadParams padParams;
                        DataCopyPad(tmpLocal, partialGm[workspaceOffset], copyParams, padParams);
                    }
                    scaleQueue_.EnQue(tmpLocal);
                    tmpLocal = scaleQueue_.DeQue<int32_t>();
                    if constexpr (CASE_ID == 4U) {
                        if ((splitIdx & 1U) != 0U) {
                            Add(addLocal, accLocal, tmpLocal, elemCount);
                        } else {
                            Add(accLocal, addLocal, tmpLocal, elemCount);
                        }
                        PipeBarrier<PIPE_ALL>();
                    } else if constexpr (CASE_ID == 5U || CASE_ID == 9U || CASE_ID == 11U || CASE_ID == 12U) {
                        Add(accLocal, accLocal, tmpLocal, elemCount);
                        PipeBarrier<PIPE_ALL>();
                    } else {
                        Add(accLocal, accLocal, tmpLocal, elemCount);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            scaleQueue_.FreeTensor(tmpLocal);
        }

        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        DataCopy(scaleLocal, scaleGm_[nStart], curN);
        scaleQueue_.EnQue(scaleLocal);
        scaleLocal = scaleQueue_.DeQue<float>();

        if constexpr (CASE_ID == 4U) {
            if (((splitNum - 1U) & 1U) != 0U) {
                Cast(fp32Local, addBuffer_.Get<int32_t>(), RoundMode::CAST_NONE, elemCount);
            } else {
                Cast(fp32Local, accLocal, RoundMode::CAST_NONE, elemCount);
            }
        } else {
            Cast(fp32Local, accLocal, RoundMode::CAST_NONE, elemCount);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0U; row < curRows; ++row) {
            const uint32_t floatOffset = row * alignedNFloat;
            Mul(fp32Local[floatOffset], fp32Local[floatOffset], scaleLocal, curN);
            PipeBarrier<PIPE_V>();
            Muls(fp32Local[floatOffset], fp32Local[floatOffset],
                 pertokenScaleGm_.GetValue(mStart + localMStart + row), curN);
            PipeBarrier<PIPE_V>();
            if (alignedNOut != alignedNFloat) {
                Cast(outLocal[row * alignedNOut], fp32Local[floatOffset], RoundMode::CAST_RINT, curN);
            }
        }
        if (alignedNOut == alignedNFloat) {
            Cast(outLocal, fp32Local, RoundMode::CAST_RINT, elemCount);
        }

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        if constexpr (alignedFullNCopy) {
            DataCopy(outGm_[static_cast<uint64_t>(mStart + localMStart) * CP::N + nStart],
                     outLocal, curRows * curN);
        } else {
            DataCopyExtParams outCopyParams{};
            outCopyParams.blockCount = static_cast<uint16_t>(curRows);
            outCopyParams.blockLen = static_cast<uint32_t>(curN * sizeof(bfloat16_t));
            outCopyParams.srcStride = 0;
            outCopyParams.dstStride = static_cast<uint32_t>((CP::N - curN) * sizeof(bfloat16_t));
            DataCopyPad(outGm_[static_cast<uint64_t>(mStart + localMStart) * CP::N + nStart],
                        outLocal, outCopyParams);
        }

        mmOutQueue_.FreeTensor(accLocal);
        scaleQueue_.FreeTensor(scaleLocal);
        outputQueue_.FreeTensor(outLocal);
    }
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCase3StreamK()
{
    using CP = CaseParam<CASE_ID>;
    constexpr uint64_t workspaceStride = CP::WORKSPACE_PER_CORE / sizeof(int32_t);
    const uint32_t splitNum = blockNum_ / CP::TILE_COUNT_M;
    const uint32_t totalWork = CP::TILE_COUNT_M * splitNum;
    const uint32_t splitK = (CP::K + splitNum - 1U) / splitNum;

    if (blockIdx_ < totalWork) {
        const uint32_t tileMIndex = blockIdx_ / splitNum;
        const uint32_t splitIndex = blockIdx_ - tileMIndex * splitNum;
        const uint32_t mStart = tileMIndex * CP::TILE_M;
        const uint32_t curM = Min(CP::TILE_M, CP::M - mStart);
        const uint32_t kStart = splitIndex * splitK;
        if (kStart < CP::K) {
            const uint32_t curK = Min(splitK, CP::K - kStart);
            mm.SetOrgShape(CP::M, CP::N, CP::K, CP::K, CP::N);
            mm.SetSingleShape(curM, CP::N, curK);
            mm.SetTail(curM, CP::N, curK);
            mm.SetTensorA(x1Gm_[static_cast<uint64_t>(mStart) * CP::K + kStart], false);
            mm.SetTensorB(x2Gm_[static_cast<uint64_t>(kStart) * CP::N], false);
            mm.template Iterate<false>();
            (void)mm.GetTensorC();
        }
    }

    if ASCEND_IS_AIV {
        SyncAll();
        const uint32_t row = blockIdx_;
        if (row >= CP::M) {
            return;
        }

        GlobalTensor<int32_t> partialGm;
        partialGm.SetGlobalBuffer((__gm__ int32_t*)workspace_, static_cast<uint64_t>(blockNum_) * workspaceStride);

        LocalTensor<int32_t> accLocal = mmOutQueue_.AllocTensor<int32_t>();
        LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> fp32Local = fp32Buffer_.Get<float>();

        const uint32_t tileMIndex = row / CP::TILE_M;
        const uint32_t localRow = row - tileMIndex * CP::TILE_M;
        const uint32_t partialRowOffset = localRow * CP::N;
        int32_t colAcc0 = 0;
        int32_t colAcc1 = 0;
        int32_t colAcc2 = 0;
        int32_t colAcc3 = 0;
        int32_t colAcc4 = 0;
        int32_t colAcc5 = 0;
        int32_t colAcc6 = 0;
        int32_t colAcc7 = 0;
        int32_t colAcc8 = 0;
        int32_t colAcc9 = 0;
        int32_t colAcc10 = 0;
        int32_t colAcc11 = 0;
        int32_t colAcc12 = 0;
        int32_t colAcc13 = 0;
        int32_t colAcc14 = 0;
        int32_t colAcc15 = 0;
        for (uint32_t splitIdx = 0U; splitIdx < splitNum; ++splitIdx) {
            const uint64_t workspaceOffset =
                (static_cast<uint64_t>(tileMIndex) * splitNum + splitIdx) * workspaceStride + partialRowOffset;
            colAcc0 += partialGm.GetValue(workspaceOffset);
            colAcc1 += partialGm.GetValue(workspaceOffset + 1U);
            colAcc2 += partialGm.GetValue(workspaceOffset + 2U);
            colAcc3 += partialGm.GetValue(workspaceOffset + 3U);
            colAcc4 += partialGm.GetValue(workspaceOffset + 4U);
            colAcc5 += partialGm.GetValue(workspaceOffset + 5U);
            colAcc6 += partialGm.GetValue(workspaceOffset + 6U);
            colAcc7 += partialGm.GetValue(workspaceOffset + 7U);
            colAcc8 += partialGm.GetValue(workspaceOffset + 8U);
            colAcc9 += partialGm.GetValue(workspaceOffset + 9U);
            colAcc10 += partialGm.GetValue(workspaceOffset + 10U);
            colAcc11 += partialGm.GetValue(workspaceOffset + 11U);
            colAcc12 += partialGm.GetValue(workspaceOffset + 12U);
            colAcc13 += partialGm.GetValue(workspaceOffset + 13U);
            colAcc14 += partialGm.GetValue(workspaceOffset + 14U);
            colAcc15 += partialGm.GetValue(workspaceOffset + 15U);
        }
        accLocal.SetValue(0U, colAcc0);
        accLocal.SetValue(1U, colAcc1);
        accLocal.SetValue(2U, colAcc2);
        accLocal.SetValue(3U, colAcc3);
        accLocal.SetValue(4U, colAcc4);
        accLocal.SetValue(5U, colAcc5);
        accLocal.SetValue(6U, colAcc6);
        accLocal.SetValue(7U, colAcc7);
        accLocal.SetValue(8U, colAcc8);
        accLocal.SetValue(9U, colAcc9);
        accLocal.SetValue(10U, colAcc10);
        accLocal.SetValue(11U, colAcc11);
        accLocal.SetValue(12U, colAcc12);
        accLocal.SetValue(13U, colAcc13);
        accLocal.SetValue(14U, colAcc14);
        accLocal.SetValue(15U, colAcc15);

        LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
        DataCopy(scaleLocal, scaleGm_[0], CP::N);
        scaleQueue_.EnQue(scaleLocal);
        scaleLocal = scaleQueue_.DeQue<float>();
        Cast(fp32Local, accLocal, RoundMode::CAST_NONE, CP::N);
        PipeBarrier<PIPE_V>();
        Mul(fp32Local, fp32Local, scaleLocal, CP::N);
        PipeBarrier<PIPE_V>();
        Muls(fp32Local, fp32Local, pertokenScaleGm_.GetValue(row), CP::N);
        PipeBarrier<PIPE_V>();
        Cast(outLocal, fp32Local, RoundMode::CAST_RINT, CP::N);

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopy(outGm_[row * CP::N], outLocal, CP::N);
        scaleQueue_.FreeTensor(scaleLocal);

        mmOutQueue_.FreeTensor(accLocal);
        outputQueue_.FreeTensor(outLocal);
    }
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCase2VectorDot()
{
    using CP = CaseParam<CASE_ID>;
    constexpr uint32_t dotChunk = 8192U;
    const uint32_t rowsPerCore = (CP::M + blockNum_ - 1U) / blockNum_;
    const uint32_t rowStart = blockIdx_ * rowsPerCore;
    if (rowStart >= CP::M) {
        return;
    }
    const uint32_t curRows = Min(rowsPerCore, CP::M - rowStart);

    LocalTensor<int8_t> inputLocal = mmOutQueue_.AllocTensor<int8_t>();
    LocalTensor<half> halfLocal = halfBuffer_.Get<half>();
    LocalTensor<float> dotLocal = dotBuffer_.Get<float>();
    LocalTensor<float> reduceLocal = reduceBuffer_.Get<float>();
    LocalTensor<bfloat16_t> outLocal = outputQueue_.AllocTensor<bfloat16_t>();

    if (curRows > 16U) {
        const float scalarScale = scaleGm_.GetValue(0);
        for (uint32_t localRow = 0; localRow < curRows; ++localRow) {
            const uint32_t row = rowStart + localRow;
            float rowAcc = 0.0f;
            for (uint32_t kOffset = 0; kOffset < CP::K; kOffset += dotChunk) {
                DataCopy(inputLocal, x1Gm_[static_cast<uint64_t>(row) * CP::K + kOffset], dotChunk);
                DataCopy(inputLocal[dotChunk], x2Gm_[kOffset], dotChunk);
                mmOutQueue_.EnQue(inputLocal);
                inputLocal = mmOutQueue_.DeQue<int8_t>();

                Cast(halfLocal, inputLocal, RoundMode::CAST_NONE, dotChunk);
                Cast(halfLocal[dotChunk], inputLocal[dotChunk], RoundMode::CAST_NONE, dotChunk);
                PipeBarrier<PIPE_V>();
                Cast(dotLocal, halfLocal, RoundMode::CAST_NONE, dotChunk);
                Cast(dotLocal[dotChunk], halfLocal[dotChunk], RoundMode::CAST_NONE, dotChunk);
                PipeBarrier<PIPE_V>();
                Mul(dotLocal[2U * dotChunk], dotLocal, dotLocal[dotChunk], dotChunk);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(reduceLocal, dotLocal[2U * dotChunk], reduceLocal, dotChunk);
                PipeBarrier<PIPE_V>();
                rowAcc += reduceLocal.GetValue(0);
            }

            const float value = rowAcc * scalarScale * pertokenScaleGm_.GetValue(row);
            outLocal.SetValue(localRow, FloatToBfloat16Rne(value));
        }

        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.DeQue<bfloat16_t>();
        DataCopyExtParams outCopyParams{};
        outCopyParams.blockCount = 1;
        outCopyParams.blockLen = static_cast<uint32_t>(curRows * sizeof(bfloat16_t));
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride = 0;
        DataCopyPad(outGm_[rowStart], outLocal, outCopyParams);

        mmOutQueue_.FreeTensor(inputLocal);
        outputQueue_.FreeTensor(outLocal);
        return;
    }

    float acc[16];

    for (uint32_t localRow = 0; localRow < curRows; ++localRow) {
        acc[localRow] = 0.0f;
    }

    for (uint32_t kOffset = 0; kOffset < CP::K; kOffset += dotChunk) {
        DataCopy(inputLocal, x2Gm_[kOffset], dotChunk);
        mmOutQueue_.EnQue(inputLocal);
        inputLocal = mmOutQueue_.DeQue<int8_t>();

        Cast(halfLocal[dotChunk], inputLocal, RoundMode::CAST_NONE, dotChunk);
        PipeBarrier<PIPE_V>();
        Cast(dotLocal[dotChunk], halfLocal[dotChunk], RoundMode::CAST_NONE, dotChunk);

        for (uint32_t localRow = 0; localRow < curRows; ++localRow) {
            const uint32_t row = rowStart + localRow;
            DataCopy(inputLocal[dotChunk], x1Gm_[static_cast<uint64_t>(row) * CP::K + kOffset], dotChunk);
            mmOutQueue_.EnQue(inputLocal);
            inputLocal = mmOutQueue_.DeQue<int8_t>();

            Cast(halfLocal, inputLocal[dotChunk], RoundMode::CAST_NONE, dotChunk);
            PipeBarrier<PIPE_V>();
            Cast(dotLocal, halfLocal, RoundMode::CAST_NONE, dotChunk);
            PipeBarrier<PIPE_V>();
            Mul(dotLocal[2U * dotChunk], dotLocal, dotLocal[dotChunk], dotChunk);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(reduceLocal, dotLocal[2U * dotChunk], reduceLocal, dotChunk);
            PipeBarrier<PIPE_V>();
            acc[localRow] += reduceLocal.GetValue(0);
        }
    }

    const float scalarScale = scaleGm_.GetValue(0);
    for (uint32_t localRow = 0; localRow < curRows; ++localRow) {
        const uint32_t row = rowStart + localRow;
        const float value = acc[localRow] * scalarScale * pertokenScaleGm_.GetValue(row);
        outLocal.SetValue(localRow, FloatToBfloat16Rne(value));
    }

    outputQueue_.EnQue(outLocal);
    outLocal = outputQueue_.DeQue<bfloat16_t>();
    DataCopyExtParams outCopyParams{};
    outCopyParams.blockCount = 1;
    outCopyParams.blockLen = static_cast<uint32_t>(curRows * sizeof(bfloat16_t));
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = 0;
    DataCopyPad(outGm_[rowStart], outLocal, outCopyParams);

    mmOutQueue_.FreeTensor(inputLocal);
    outputQueue_.FreeTensor(outLocal);
}

template <const auto& MM_CFG>
template <uint32_t CASE_ID>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::ProcessCase()
{
    using CP = CaseParam<CASE_ID>;
    if constexpr (CASE_ID == 3U) {
        mm.SetOrgShape(CP::M, CP::N, CP::K);
        this->template ProcessCase3StreamK<CASE_ID>();
        mm.End();
        return;
    } else if constexpr (CASE_ID == 6U || CASE_ID == 7U) {
        mm.SetOrgShape(CP::M, CP::N, CP::K);
        this->template ProcessCase6StreamK<CASE_ID>();
        mm.End();
        return;
    } else if constexpr (CASE_ID == 10U) {
        mm.SetOrgShape(CP::M, CP::N, CP::K);
        this->template ProcessCase10StreamK<CASE_ID>();
        mm.End();
        return;
    } else if constexpr (CASE_ID == 4U) {
        mm.SetOrgShape(CP::M, CP::N, CP::K);
        this->template ProcessCaseFullStreamK<CASE_ID>();
        mm.End();
        return;
    } else if constexpr (CASE_ID == 14U) {
        mm.SetOrgShape(CP::M, CP::N, CP::K);
        for (uint32_t tileIndex = blockIdx_; tileIndex < CP::TILE_COUNT; tileIndex += blockNum_) {
            this->template ComputeTileCase<CASE_ID>(tileIndex);
        }
        mm.End();
        return;
    } else if constexpr (CASE_ID >= 3U && CASE_ID <= 15U) {
        mm.SetOrgShape(CP::M, CP::N, CP::K);
        this->template ProcessCaseFullStreamK<CASE_ID>();
        mm.End();
        return;
    }
    if constexpr (CASE_ID != 1U) {
        if (blockIdx_ >= blockNum_) {
            return;
        }
    }
    mm.SetOrgShape(CP::M, CP::N, CP::K);
    if constexpr (CASE_ID == 1U) {
        this->template ProcessCase1StreamK<CASE_ID>();
        mm.End();
        return;
    }
    if constexpr (CASE_ID == 2U) {
        this->template ProcessCase2VectorDot<CASE_ID>();
        mm.End();
        return;
    }
    for (uint32_t tileIndex = blockIdx_; tileIndex < CP::TILE_COUNT; tileIndex += blockNum_) {
        this->template ComputeTileCase<CASE_ID>(tileIndex);
    }
    mm.End();
}

template <const auto& MM_CFG>
__aicore__ inline void QuantBatchMatMulV3<MM_CFG>::Process()
{
    if (blockIdx_ >= blockNum_) {
        return;
    }
    mm.SetOrgShape(m_, n_, k_);
    for (uint32_t tileIndex = blockIdx_; tileIndex < tileCount_; tileIndex += blockNum_) {
        ComputeTile(tileIndex);
    }
    mm.End();
}

} // namespace NsQuantBatchMatMulV3
#endif // QUANTBATCHMATMULV3_H
