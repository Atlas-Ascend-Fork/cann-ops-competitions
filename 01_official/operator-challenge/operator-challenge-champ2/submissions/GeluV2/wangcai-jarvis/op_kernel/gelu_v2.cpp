#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

#include "gelu_v2_tiling.h"

constexpr static uint32_t PIPELINE_DEPTH = 2;
constexpr static uint32_t GELU_V2_DT_FLOAT = 0;
constexpr static uint32_t GELU_V2_DT_FLOAT16 = 1;
constexpr static uint32_t GELU_V2_DT_BF16 = 27;
constexpr static uint32_t MAX_CHUNK_ELEMS = 0xFFFFE000U;
constexpr static float ONE = 1.0f;
constexpr static float GELU_TANH_CUBE_COEFF = 0.044715f;
constexpr static float NEG_SQRT_EIGHT_OVER_PI = -1.5957691216057308f;

template <typename T, uint32_t PipelineDepth = PIPELINE_DEPTH>
class KernelGeluV2 {
public:
    __aicore__ inline KernelGeluV2() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluV2TilingData *tiling)
    {
        uint64_t blockIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
        uint64_t blockOffset = blockIdx * tiling->blockLength;
        uint64_t remain = (blockOffset < tiling->length) ? (tiling->length - blockOffset) : 0;
        blockLength_ = (remain < tiling->blockLength) ? remain : tiling->blockLength;
        tileSize_ = tiling->tileSize;

        xGm_.SetGlobalBuffer((__gm__ T *)x + blockOffset, blockLength_);
        yGm_.SetGlobalBuffer((__gm__ T *)y + blockOffset, blockLength_);

        pipe_.InitBuffer(inQueueX_, PipelineDepth, tileSize_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, PipelineDepth, tileSize_ * sizeof(T));
        if constexpr (!std::is_same<T, float>::value) {
            pipe_.InitBuffer(xFloatBuf_, tileSize_ * sizeof(float));
            pipe_.InitBuffer(work1Buf_, tileSize_ * sizeof(float));
            pipe_.InitBuffer(work2Buf_, tileSize_ * sizeof(float));
        } else {
            pipe_.InitBuffer(work1Buf_, tileSize_ * sizeof(T));
        }
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= UINT32_MAX) {
            ProcessChunk32(0, static_cast<uint32_t>(blockLength_));
            return;
        }

        uint64_t remaining = blockLength_;
        uint64_t chunkBase = 0;
        while (remaining != 0) {
            uint32_t chunkLength = remaining > MAX_CHUNK_ELEMS
                ? MAX_CHUNK_ELEMS
                : static_cast<uint32_t>(remaining);
            ProcessChunk64(chunkBase, chunkLength);
            chunkBase += chunkLength;
            remaining -= chunkLength;
        }
    }

private:
    __aicore__ inline void ProcessChunk32(uint32_t chunkBase, uint32_t chunkLength)
    {
        if constexpr (std::is_same<T, float>::value && PipelineDepth == 1) {
            ProcessFp32FourMSingleBuffer(chunkBase, chunkLength);
            return;
        }
        uint32_t loopCount = chunkLength / tileSize_ + static_cast<uint32_t>(chunkLength % tileSize_ != 0);
        for (uint32_t i = 0; i < loopCount; ++i) {
            uint32_t localOffset = i * tileSize_;
            uint32_t remain = chunkLength - localOffset;
            uint32_t count = remain < tileSize_ ? remain : tileSize_;
            uint32_t offset = chunkBase + localOffset;
            CopyIn32(offset, count);
            Compute(count);
            CopyOut32(offset, count);
        }
    }

    __aicore__ inline void ProcessFp32FourMSingleBuffer(uint32_t chunkBase, uint32_t chunkLength)
    {
        uint32_t offset = chunkBase;
        const uint32_t fullTileCount = chunkLength / tileSize_;
        for (uint32_t i = 0; i < fullTileCount; ++i) {
            CopyIn32(offset, tileSize_);
            Compute(tileSize_);
            CopyOut32(offset, tileSize_);
            offset += tileSize_;
        }
        const uint32_t tailCount = chunkLength - fullTileCount * tileSize_;
        if (tailCount != 0) {
            CopyIn32(offset, tailCount);
            Compute(tailCount);
            CopyOut32(offset, tailCount);
        }
    }

    __aicore__ inline void ProcessChunk64(uint64_t chunkBase, uint32_t chunkLength)
    {
        uint32_t loopCount = chunkLength / tileSize_ + static_cast<uint32_t>(chunkLength % tileSize_ != 0);
        for (uint32_t i = 0; i < loopCount; ++i) {
            uint32_t localOffset = i * tileSize_;
            uint32_t remain = chunkLength - localOffset;
            uint32_t count = remain < tileSize_ ? remain : tileSize_;
            uint64_t offset = chunkBase + static_cast<uint64_t>(localOffset);
            CopyIn64(offset, count);
            Compute(count);
            CopyOut64(offset, count);
        }
    }

    __aicore__ inline void CopyIn32(uint32_t offset, uint32_t count)
    {
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        auto xLocal = inQueueX_.template AllocTensor<T>();
        AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyIn64(uint64_t offset, uint32_t count)
    {
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        auto xLocal = inQueueX_.template AllocTensor<T>();
        AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeTanhFloat(const AscendC::LocalTensor<float> &yLocal,
                                            const AscendC::LocalTensor<float> &xLocal,
                                            uint32_t count)
    {
        auto work = work1Buf_.Get<float>();
        AscendC::Mul(yLocal, xLocal, xLocal, count);
        AscendC::Mul(work, yLocal, xLocal, count);
        AscendC::Muls(work, work, GELU_TANH_CUBE_COEFF, count);
        AscendC::Add(work, work, xLocal, count);
        AscendC::Muls(work, work, NEG_SQRT_EIGHT_OVER_PI, count);
        AscendC::Exp(work, work, count);
        AscendC::Adds(work, work, ONE, count);
        if constexpr (std::is_same<T, float>::value || std::is_same<T, half>::value) {
            AscendC::Div(yLocal, xLocal, work, count);
        } else {
            AscendC::Reciprocal(work, work, count);
            AscendC::Mul(yLocal, xLocal, work, count);
        }
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto xLocal = inQueueX_.template DeQue<T>();
        auto yLocal = outQueueY_.template AllocTensor<T>();

        if constexpr (std::is_same<T, float>::value) {
            ComputeTanhFloat(yLocal, xLocal, count);
        } else {
            auto xF = xFloatBuf_.Get<float>();
            auto yF = work2Buf_.Get<float>();
            AscendC::Cast(xF, xLocal, AscendC::RoundMode::CAST_NONE, count);
            ComputeTanhFloat(yF, xF, count);
            AscendC::Cast(yLocal, yF, AscendC::RoundMode::CAST_RINT, count);
        }

        outQueueY_.template EnQue<T>(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut32(uint32_t offset, uint32_t count)
    {
        auto yLocal = outQueueY_.template DeQue<T>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(yGm_[offset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut64(uint64_t offset, uint32_t count)
    {
        auto yLocal = outQueueY_.template DeQue<T>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(yGm_[offset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

    AscendC::TPipe pipe_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::TQue<AscendC::TPosition::VECIN, PipelineDepth> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECOUT, PipelineDepth> outQueueY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xFloatBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> work1Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> work2Buf_;
    uint64_t blockLength_ = 0;
    uint32_t tileSize_ = GELU_V2_DEFAULT_TILE;
};

__aicore__ inline void RunGeluV2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(GeluV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(GeluV2TilingData, tilingData, tiling);
    if (tilingData.length == 0) {
        return;
    }
    if (tilingData.dtype == GELU_V2_DT_FLOAT) {
        if (tilingData.length == GELU_V2_FP32_4M_LENGTH && tilingData.pipelineDepth == 1) {
            KernelGeluV2<float, 1> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else {
            KernelGeluV2<float> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    } else if (tilingData.dtype == GELU_V2_DT_FLOAT16) {
        KernelGeluV2<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if (tilingData.dtype == GELU_V2_DT_BF16) {
        KernelGeluV2<bfloat16_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void gelu_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    RunGeluV2(x, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void wangcai_gelu_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    RunGeluV2(x, y, workspace, tiling);
}
