/*!
 * \file chunk_gated_delta_rule_fwd_h.h
 * \brief ChunkGatedDeltaRuleFwdH Cube + Vector implementation for Ascend 910B
 */

#ifndef CHUNKGATEDDELTARULEFWDH_H
#define CHUNKGATEDDELTARULEFWDH_H

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "chunk_gated_delta_rule_fwd_h_tiling_data.h"
#include "chunk_gated_delta_rule_fwd_h_tiling_key.h"

namespace NsChunkGatedDeltaRuleFwdH {

using namespace AscendC;
using namespace matmul;

constexpr int64_t CHUNK_SIZE = 64;
constexpr int64_t AIV_MAX_COLUMNS = 128;
constexpr int64_t AIV_ALIGN_ELEMENTS = 16;
constexpr int64_t AIV_TILE_ELEMENTS = CHUNK_SIZE * AIV_MAX_COLUMNS;
// Compare/CompareScalar with FP32 inputs requires count * sizeof(float) to be
// 256-byte aligned, which is 64 FP32 elements.
constexpr int64_t FP32_COMPARE_ALIGN_ELEMENTS = 64;
// valueStride is always a multiple of 16, so four rows make the flattened
// FP32 element count a multiple of 64.
constexpr int64_t FP32_COMPARE_ROW_ALIGN = FP32_COMPARE_ALIGN_ELEMENTS / AIV_ALIGN_ELEMENTS;
constexpr int64_t CUBE_BLOCK_ELEMENTS = 16;
// The direct Cube implementation keeps one complete square state tile in
// L0C and the corresponding operands in L1/L0A/L0B.  The current 910B memory
// budget admits every 16-element-aligned square tile up to this width.
constexpr int64_t DIRECT_CUBE_MAX_DIM = AIV_MAX_COLUMNS;
// Direct L1/L0 orchestration has a fixed setup cost.  Use it only after the
// two per-chunk Matmuls provide enough aggregate work to amortize that cost.
constexpr int64_t DIRECT_CUBE_MIN_MAC_COUNT = 64LL * 1024 * 1024;
// Two Matmul objects reserve cross-core flag IDs [0, 3].  Keep the manual
// AIC/AIV protocol in a disjoint range.
constexpr uint16_t CV_FLAG_STATE_READY = 4;
constexpr uint16_t CV_FLAG_WS_READY = 5;
constexpr uint16_t CV_FLAG_VK_READY = 6;
constexpr uint16_t CV_FLAG_UPDATE_READY = 7;
constexpr uint16_t CV_FLAG_STATE_WRITTEN = 8;

template <typename T>
using WsAType = MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
template <typename T>
using WsBType = MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
template <typename T>
using WsCType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
template <typename T>
using WsMatmul = matmul::MatmulImpl<WsAType<T>, WsBType<T>, WsCType<T>>;

template <typename T>
using UpdateAType = MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
template <typename T>
using UpdateBType = MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
template <typename T>
using UpdateCType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
template <typename T>
using UpdateMatmul = matmul::MatmulImpl<UpdateAType<T>, UpdateBType<T>, UpdateCType<T>>;

template <typename T>
class ChunkGatedDeltaRuleFwdHCube {
public:
    __aicore__ inline ChunkGatedDeltaRuleFwdHCube() {}

    __aicore__ inline void Init(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR initialState,
        GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR h, GM_ADDR v, GM_ADDR finalState,
        GM_ADDR userWorkspace, const ChunkGatedDeltaRuleFwdHTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t CeilDiv(int64_t x, int64_t y) const;
    __aicore__ inline int64_t GetSeqStart(int64_t seq) const;
    __aicore__ inline int64_t GetSeqEnd(int64_t seq) const;
    __aicore__ inline int64_t GetChunkBase(int64_t seq) const;
    __aicore__ inline void BuildSequenceCoreStarts(int64_t blockNum,
        int64_t* sequenceCoreStarts) const;
    __aicore__ inline int64_t LogicalCoreId() const;
    __aicore__ inline void BindCoreWorkspace(int64_t coreId);
    __aicore__ inline void InitializeOutputs(LocalTensor<T>& low, int64_t coreId,
        int64_t coreNum);
    __aicore__ inline void InitializeUnusedStateSlots(LocalTensor<T>& low, int64_t coreId,
        int64_t coreNum, int64_t usedChunks);
    __aicore__ inline void RoundToFp16(LocalTensor<float> tensor, LocalTensor<half>& halfScratch,
        int64_t count);
    __aicore__ inline void RoundToFp16ForStore(LocalTensor<float> tensor,
        LocalTensor<half>& halfScratch, int64_t count);
    __aicore__ inline void CastFp16AndNanToZero(LocalTensor<float> tensor,
        LocalTensor<half>& halfScratch, int64_t count);
    __aicore__ inline void RoundToInput(LocalTensor<float> tensor, LocalTensor<T>& low,
        int64_t count);
    __aicore__ inline void InitFirstState(LocalTensor<T>& low, int64_t seq, int64_t head,
        int64_t globalChunk, int64_t valueBegin, int64_t valueLen);
    __aicore__ inline float PrepareVAndK(LocalTensor<T>& low, LocalTensor<float>& lhs,
        LocalTensor<float>& rhs, LocalTensor<float>& gate, LocalTensor<half>& halfScratch,
        int64_t head, int64_t kvHead, int64_t chunkBegin, int64_t chunkLen,
        int64_t valueBegin, int64_t valueLen, int64_t keyBegin, int64_t keyLen);
    __aicore__ inline void WriteNextState(LocalTensor<T>& low, LocalTensor<float>& lhs,
        LocalTensor<float>& rhs, LocalTensor<half>& halfScratch, int64_t seq, int64_t head,
        int64_t globalChunk, int64_t chunk, int64_t chunkNum, float stateScale,
        int64_t valueBegin, int64_t valueLen);
    __aicore__ inline void MatmulWs(int64_t head, int64_t globalChunk, int64_t chunkBegin,
        int64_t chunkLen);
    __aicore__ inline void MatmulUpdate(int64_t chunkLen);
    __aicore__ inline void MatmulWsDirectCube(int64_t head, int64_t globalChunk,
        int64_t chunkBegin, int64_t chunkLen);
    __aicore__ inline void MatmulUpdateDirectCube(int64_t chunkLen);
    __aicore__ inline void ProcessHeadTaskSequential(LocalTensor<T>& low,
        LocalTensor<float>& lhs, LocalTensor<float>& rhs, LocalTensor<float>& gate,
        LocalTensor<half>& halfScratch, int64_t seq, int64_t head, int64_t seqStart,
        int64_t seqEnd, int64_t chunkBase);
    __aicore__ inline void ProcessCoreTasks(LocalTensor<T>& low, LocalTensor<float>& lhs,
        LocalTensor<float>& rhs, LocalTensor<float>& gate, LocalTensor<half>& halfScratch,
        int64_t coreId, int64_t blockNum, const int64_t* sequenceCoreStarts);

private:
    TPipe pipe_;
    WsMatmul<T> wsMatmul_;
    UpdateMatmul<T> updateMatmul_;
    TBuf<TPosition::VECCALC> lowBuf_;
    TBuf<TPosition::VECCALC> lhsBuf_;
    TBuf<TPosition::VECCALC> rhsBuf_;
    TBuf<TPosition::VECCALC> gateBuf_;
    TBuf<TPosition::VECCALC> halfBuf_;
    TBuf<TPosition::VECCALC> originalBuf_;
    TBuf<TPosition::VECCALC> specialBuf_;
    TBuf<TPosition::VECCALC> finiteMaskBuf_;

    GlobalTensor<T> kGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<T> uGm_;
    GlobalTensor<T> initialGm_;
    GlobalTensor<T> hGm_;
    GlobalTensor<T> vGm_;
    GlobalTensor<T> finalGm_;
    GlobalTensor<float> gGm_;
    GlobalTensor<int64_t> cuGm_;
    GlobalTensor<float> wsGm_;
    GlobalTensor<half> vDecayGm_;
    GlobalTensor<half> kGatherGm_;
    GlobalTensor<float> updateGm_;

    GM_ADDR userWorkspace_ = nullptr;
    const ChunkGatedDeltaRuleFwdHTilingData* tiling_ = nullptr;
    int64_t taskNum_ = 0;
    int64_t t_ = 0;
    int64_t heads_ = 0;
    int64_t kvHeads_ = 0;
    int64_t keyDim_ = 0;
    int64_t valueDim_ = 0;
    int64_t nt_ = 0;
    int64_t tokenBatch_ = 1;
    bool hasInitialState_ = false;
    bool hasCuSeqlens_ = false;
    bool storeFinalState_ = false;
    bool useDirectCube_ = false;
};

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::Init(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g,
    GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR h, GM_ADDR v,
    GM_ADDR finalState, GM_ADDR userWorkspace, const ChunkGatedDeltaRuleFwdHTilingData* tilingData)
{
    tiling_ = tilingData;
    userWorkspace_ = userWorkspace;
    taskNum_ = tiling_->taskNum;
    t_ = tiling_->t;
    heads_ = tiling_->h;
    kvHeads_ = tiling_->hg;
    keyDim_ = tiling_->k;
    valueDim_ = tiling_->v;
    nt_ = tiling_->nt;
    tokenBatch_ = tiling_->tokenBatch;
    // Optional tensor presence is defined by the runtime pointer.  Some direct
    // kernel-test paths only initialize the legacy prefix of tiling data, so
    // relying on the appended presence flags would incorrectly discard valid
    // optional inputs.
    hasInitialState_ = initialState != nullptr;
    hasCuSeqlens_ = cuSeqlens != nullptr;
    storeFinalState_ = finalState != nullptr;
    // Select the direct Cube path from hardware capacity and aggregate work,
    // rather than a particular benchmark shape.  Unaligned/large matrices
    // and short workloads remain on MatmulImpl, which owns their padding and
    // has lower setup overhead.
    const bool directCubeFits =
        keyDim_ == valueDim_ &&
        keyDim_ <= DIRECT_CUBE_MAX_DIM &&
        keyDim_ % CUBE_BLOCK_ELEMENTS == 0;
    const int64_t directCubeMacCount =
        2LL * CHUNK_SIZE * nt_ * keyDim_ * valueDim_;
    useDirectCube_ =
        directCubeFits && directCubeMacCount >= DIRECT_CUBE_MIN_MAC_COUNT;
    (void)chunkIndices;

    kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(k));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w));
    uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(u));
    gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h));
    vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(v));
    if (hasInitialState_) {
        initialGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(initialState));
    }
    if (hasCuSeqlens_) {
        cuGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuSeqlens));
    }
    if (storeFinalState_) {
        finalGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(finalState));
    }

    if ASCEND_IS_AIC {
        // Even a long recurrence may end in a partial chunk.  Full chunks use
        // the low-level path, while tails retain MatmulImpl's padding logic.
        wsMatmul_.Init(&tiling_->cubeTiling, &pipe_);
        updateMatmul_.Init(&tiling_->cubeTiling, &pipe_);
    }
    if ASCEND_IS_AIV {
        // Each AIV sub-block owns an independent UB/TPipe context and handles
        // one disjoint half of the value/key dimensions.
        pipe_.InitBuffer(lowBuf_, AIV_TILE_ELEMENTS * sizeof(T));
        pipe_.InitBuffer(lhsBuf_, AIV_TILE_ELEMENTS * sizeof(float));
        pipe_.InitBuffer(rhsBuf_, AIV_TILE_ELEMENTS * sizeof(float));
        pipe_.InitBuffer(gateBuf_, CHUNK_SIZE * sizeof(float));
        pipe_.InitBuffer(halfBuf_, AIV_TILE_ELEMENTS * sizeof(half));
        pipe_.InitBuffer(originalBuf_, AIV_TILE_ELEMENTS * sizeof(float));
        pipe_.InitBuffer(specialBuf_, AIV_TILE_ELEMENTS * sizeof(float));
        pipe_.InitBuffer(finiteMaskBuf_, AIV_TILE_ELEMENTS * sizeof(uint8_t));
    }
}

template <typename T>
__aicore__ inline int64_t ChunkGatedDeltaRuleFwdHCube<T>::CeilDiv(int64_t x, int64_t y) const
{
    return (x + y - 1) / y;
}

template <typename T>
__aicore__ inline int64_t ChunkGatedDeltaRuleFwdHCube<T>::GetSeqStart(int64_t seq) const
{
    return hasCuSeqlens_ ? cuGm_.GetValue(seq) : 0;
}

template <typename T>
__aicore__ inline int64_t ChunkGatedDeltaRuleFwdHCube<T>::GetSeqEnd(int64_t seq) const
{
    return hasCuSeqlens_ ? cuGm_.GetValue(seq + 1) : t_;
}

template <typename T>
__aicore__ inline int64_t ChunkGatedDeltaRuleFwdHCube<T>::GetChunkBase(int64_t seq) const
{
    if (!hasCuSeqlens_) {
        return 0;
    }
    int64_t base = 0;
    for (int64_t i = 0; i < seq; ++i) {
        const int64_t length = cuGm_.GetValue(i + 1) - cuGm_.GetValue(i);
        base += length > 0 ? CeilDiv(length, CHUNK_SIZE) : 0;
    }
    return base;
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::BuildSequenceCoreStarts(
    int64_t blockNum, int64_t* sequenceCoreStarts) const
{
    constexpr int64_t MAX_LOGICAL_CORES = 32;
    int64_t chunkWeights[CGDRF_MAX_TOKEN_BATCH] = {0, 0, 0, 0};
    int64_t sequenceOrder[CGDRF_MAX_TOKEN_BATCH] = {0, 1, 2, 3};
    int64_t coreChunkLoad[MAX_LOGICAL_CORES] = {0};
    for (int64_t seq = 0; seq < CGDRF_MAX_TOKEN_BATCH; ++seq) {
        sequenceCoreStarts[seq] = 0;
    }
    if (tokenBatch_ <= 1) {
        return;
    }
    // With at most one task per logical core, sequence length imbalance is
    // inherent because a recurrence chain cannot be split.  Preserve the
    // original mapping and avoid any device-side scheduling overhead.
    if (taskNum_ <= blockNum) {
        for (int64_t seq = 0; seq < tokenBatch_; ++seq) {
            sequenceCoreStarts[seq] = (seq * heads_) % blockNum;
        }
        return;
    }
    if (heads_ % blockNum == 0) {
        return;
    }
    for (int64_t seq = 0; seq < tokenBatch_; ++seq) {
        const int64_t length = GetSeqEnd(seq) - GetSeqStart(seq);
        chunkWeights[seq] = length > 0 ? CeilDiv(length, CHUNK_SIZE) : 0;
    }
    // token_batch is at most four, so an in-register insertion sort is
    // cheaper and more predictable than a general device-side sorter.
    for (int64_t i = 1; i < tokenBatch_; ++i) {
        const int64_t value = sequenceOrder[i];
        int64_t position = i;
        while (position > 0 &&
            (chunkWeights[sequenceOrder[position - 1]] < chunkWeights[value] ||
             (chunkWeights[sequenceOrder[position - 1]] == chunkWeights[value] &&
              sequenceOrder[position - 1] > value))) {
            sequenceOrder[position] = sequenceOrder[position - 1];
            --position;
        }
        sequenceOrder[position] = value;
    }
    const int64_t headsPerCore = heads_ / blockNum;
    const int64_t extraHeads = heads_ % blockNum;
    for (int64_t orderIndex = 0; orderIndex < tokenBatch_; ++orderIndex) {
        const int64_t seq = sequenceOrder[orderIndex];
        const int64_t chunkWeight = chunkWeights[seq];
        for (int64_t core = 0; core < blockNum; ++core) {
            coreChunkLoad[core] += headsPerCore * chunkWeight;
        }
        int64_t bestStart = 0;
        int64_t bestPeak = 0x7fffffffffffffffLL;
        int64_t bestSquareSum = 0x7fffffffffffffffLL;
        for (int64_t candidate = 0; candidate < blockNum; ++candidate) {
            int64_t peak = 0;
            int64_t squareSum = 0;
            for (int64_t core = 0; core < blockNum; ++core) {
                const int64_t relative = (core - candidate + blockNum) % blockNum;
                const int64_t candidateLoad =
                    coreChunkLoad[core] + (relative < extraHeads ? chunkWeight : 0);
                peak = peak > candidateLoad ? peak : candidateLoad;
                squareSum += candidateLoad * candidateLoad;
            }
            if (peak < bestPeak || (peak == bestPeak && squareSum < bestSquareSum)) {
                bestStart = candidate;
                bestPeak = peak;
                bestSquareSum = squareSum;
            }
        }
        sequenceCoreStarts[seq] = bestStart;
        for (int64_t extra = 0; extra < extraHeads; ++extra) {
            coreChunkLoad[(bestStart + extra) % blockNum] += chunkWeight;
        }
    }
}

template <typename T>
__aicore__ inline int64_t ChunkGatedDeltaRuleFwdHCube<T>::LogicalCoreId() const
{
    if ASCEND_IS_AIV {
        return static_cast<int64_t>(GetBlockIdx()) / 2;
    }
    return static_cast<int64_t>(GetBlockIdx());
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::BindCoreWorkspace(int64_t coreId)
{
    __gm__ uint8_t* base = reinterpret_cast<__gm__ uint8_t*>(userWorkspace_) +
        coreId * tiling_->workspacePerCore;
    wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + tiling_->wsOffset));
    vDecayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base + tiling_->vDecayOffset));
    kGatherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base + tiling_->kGatherOffset));
    updateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + tiling_->updateOffset));
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::InitializeOutputs(
    LocalTensor<T>& low, int64_t coreId, int64_t coreNum)
{
    const int64_t alignedValueDim = CeilDiv(valueDim_, AIV_ALIGN_ELEMENTS) *
        AIV_ALIGN_ELEMENTS;
    Duplicate(low, static_cast<T>(0), static_cast<int32_t>(alignedValueDim));
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams zeroRowCopy{1, static_cast<uint32_t>(valueDim_ * sizeof(T)),
        0, 0, 0};
    const int64_t hRows = heads_ * nt_ * keyDim_;
    for (int64_t row = coreId; row < hRows; row += coreNum) {
        DataCopyPad(hGm_[row * valueDim_], low, zeroRowCopy);
    }
    const int64_t vRows = heads_ * t_;
    for (int64_t row = coreId; row < vRows; row += coreNum) {
        DataCopyPad(vGm_[row * valueDim_], low, zeroRowCopy);
    }
    if (storeFinalState_) {
        const int64_t finalRows = tokenBatch_ * heads_ * keyDim_;
        for (int64_t row = coreId; row < finalRows; row += coreNum) {
            DataCopyPad(finalGm_[row * valueDim_], low, zeroRowCopy);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::InitializeUnusedStateSlots(
    LocalTensor<T>& low, int64_t coreId, int64_t coreNum, int64_t usedChunks)
{
    if (usedChunks >= nt_) {
        return;
    }
    if (usedChunks < 0) {
        usedChunks = 0;
    }
    const int64_t alignedValueDim = CeilDiv(valueDim_, AIV_ALIGN_ELEMENTS) *
        AIV_ALIGN_ELEMENTS;
    Duplicate(low, static_cast<T>(0), static_cast<int32_t>(alignedValueDim));
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams zeroRowCopy{1, static_cast<uint32_t>(valueDim_ * sizeof(T)),
        0, 0, 0};
    // S is created with torch.zeros/np.zeros.  chunk_indices may reserve more
    // slots than cu_seqlens actually visits, so the untouched tail must be
    // explicitly initialized instead of inheriting allocator contents.
    for (int64_t head = coreId; head < heads_; head += coreNum) {
        for (int64_t chunk = usedChunks; chunk < nt_; ++chunk) {
            const int64_t base = (head * nt_ + chunk) * keyDim_ * valueDim_;
            for (int64_t key = 0; key < keyDim_; ++key) {
                DataCopyPad(hGm_[base + key * valueDim_], low, zeroRowCopy);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::RoundToFp16(
    LocalTensor<float> tensor, LocalTensor<half>& halfScratch, int64_t count)
{
    LocalTensor<float> original = originalBuf_.Get<float>();
    LocalTensor<uint8_t> finiteMask = finiteMaskBuf_.Get<uint8_t>();
    LocalTensor<float> special = specialBuf_.Get<float>();
    const int64_t compareCount = CeilDiv(count, FP32_COMPARE_ALIGN_ELEMENTS) *
        FP32_COMPARE_ALIGN_ELEMENTS;

    // torch reference semantics:
    //   x_f16 = x.to(float16)
    //   where(isinf(x) | isnan(x), x_f16, clamp(x_f16, -65504, 65504))
    // Preserve the direct half conversion for Inf/NaN, while finite values
    // (including finite overflow) use the clamped path.
    // Compare/Select consumes 256-byte FP32 units (64 elements).  For a
    // partial unit, work in the full-size scratch buffers and copy only the
    // logical range back.  Passing the unaligned count directly leaves the
    // last mask word undefined on hardware and can replace finite values with
    // zero.
    if (compareCount != count) {
        Duplicate(original, 0.0f, static_cast<int32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Adds(original, tensor, 0.0f, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Cast(halfScratch, original, RoundMode::CAST_RINT,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_ALL>();
        Cast(special, halfScratch, RoundMode::CAST_NONE,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Abs(original, original, static_cast<int32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        CompareScalar(finiteMask, original, 3.402823466e38f, CMPMODE::LE,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Duplicate(original, 0.0f, static_cast<int32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Adds(original, tensor, 0.0f, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Maxs(original, original, -65504.0f, static_cast<int32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Mins(original, original, 65504.0f, static_cast<int32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Cast(halfScratch, original, RoundMode::CAST_RINT,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_ALL>();
        Cast(original, halfScratch, RoundMode::CAST_NONE,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Select(original, finiteMask, original, special,
            SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Adds(tensor, original, 0.0f, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        return;
    }

    Adds(original, tensor, 0.0f, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Cast(halfScratch, original, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
    Cast(special, halfScratch, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
    Abs(tensor, original, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    CompareScalar(finiteMask, tensor, 3.402823466e38f, CMPMODE::LE,
        static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
    Adds(tensor, original, 0.0f, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Maxs(tensor, tensor, -65504.0f, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Mins(tensor, tensor, 65504.0f, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Cast(halfScratch, tensor, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
    Cast(tensor, halfScratch, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
    Select(tensor, finiteMask, tensor, special,
        SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::RoundToFp16ForStore(
    LocalTensor<float> tensor, LocalTensor<half>& halfScratch, int64_t count)
{
    RoundToFp16(tensor, halfScratch, count);
    Cast(halfScratch, tensor, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::RoundToInput(
    LocalTensor<float> tensor, LocalTensor<T>& low, int64_t count)
{
    Cast(low, tensor, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
    Cast(tensor, low, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::CastFp16AndNanToZero(
    LocalTensor<float> tensor, LocalTensor<half>& halfScratch, int64_t count)
{
    LocalTensor<uint8_t> notNanMask = finiteMaskBuf_.Get<uint8_t>();
    LocalTensor<float> original = originalBuf_.Get<float>();
    const int64_t compareCount = CeilDiv(count, FP32_COMPARE_ALIGN_ELEMENTS) *
        FP32_COMPARE_ALIGN_ELEMENTS;

    // ws_fp16 and k_vnew_fp16 use a plain FP16 conversion in the reference.
    // Unlike cast_to_float16, finite overflow must remain +/-Inf.  The
    // following nan_to_num call only replaces NaN and explicitly preserves
    // both infinities.
    if (compareCount != count) {
        Duplicate(original, 0.0f, static_cast<int32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Adds(original, tensor, 0.0f, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Cast(halfScratch, original, RoundMode::CAST_RINT,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_ALL>();
        Cast(original, halfScratch, RoundMode::CAST_NONE,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Compare(notNanMask, original, original, CMPMODE::EQ,
            static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Select(original, notNanMask, original, 0.0f,
            SELMODE::VSEL_TENSOR_SCALAR_MODE, static_cast<uint32_t>(compareCount));
        PipeBarrier<PIPE_V>();
        Adds(tensor, original, 0.0f, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        return;
    }

    Cast(halfScratch, tensor, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_ALL>();
    Cast(tensor, halfScratch, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
    Compare(notNanMask, tensor, tensor, CMPMODE::EQ,
        static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
    Select(tensor, notNanMask, tensor, 0.0f,
        SELMODE::VSEL_TENSOR_SCALAR_MODE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::InitFirstState(
    LocalTensor<T>& low, int64_t seq, int64_t head, int64_t globalChunk,
    int64_t valueBegin, int64_t valueLen)
{
    const int64_t hBase = (head * nt_ + globalChunk) * keyDim_ * valueDim_;
    const int64_t initialBase = (seq * heads_ + head) * keyDim_ * valueDim_;
    const int64_t valueStride = CeilDiv(valueLen, AIV_ALIGN_ELEMENTS) * AIV_ALIGN_ELEMENTS;
    const uint32_t blockLen = static_cast<uint32_t>(valueLen * sizeof(T));
    const uint32_t rowGap = static_cast<uint32_t>((valueDim_ - valueLen) * sizeof(T));
    const uint32_t alignedBlockLen = ((blockLen + 31U) / 32U) * 32U;
    const uint32_t localRowBytes = static_cast<uint32_t>(valueStride * sizeof(T));
    const uint32_t localRowGapBlocks = (localRowBytes - alignedBlockLen) / 32U;
    const int64_t maxKeyTileRows = AIV_TILE_ELEMENTS / valueStride;
    // Every full tile contains a whole number of 256-byte FP32
    // Compare/Select units; only the final key-row remainder needs padding.
    const int64_t keyTileRows =
        (maxKeyTileRows / FP32_COMPARE_ROW_ALIGN) * FP32_COMPARE_ROW_ALIGN;
    DataCopyPadExtParams<T> padInput{true, 0,
        static_cast<uint8_t>(valueStride - valueLen), static_cast<T>(0)};
    for (int64_t keyBegin = 0; keyBegin < keyDim_; keyBegin += keyTileRows) {
        const int64_t keyRemain = keyDim_ - keyBegin;
        const int64_t keyCount = keyRemain > keyTileRows ? keyTileRows : keyRemain;
        const int64_t elementCount = keyCount * valueStride;
        if (hasInitialState_) {
            DataCopyExtParams copyIn{static_cast<uint16_t>(keyCount), blockLen,
                rowGap, 0, 0};
            DataCopyPad(low,
                initialGm_[initialBase + keyBegin * valueDim_ + valueBegin],
                copyIn, padInput);
            PipeBarrier<PIPE_ALL>();
        } else {
            Duplicate(low, static_cast<T>(0), static_cast<int32_t>(elementCount));
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyExtParams copyOut{static_cast<uint16_t>(keyCount), blockLen,
            localRowGapBlocks, rowGap, 0};
        DataCopyPad(hGm_[hBase + keyBegin * valueDim_ + valueBegin], low, copyOut);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline float ChunkGatedDeltaRuleFwdHCube<T>::PrepareVAndK(LocalTensor<T>& low,
    LocalTensor<float>& lhs, LocalTensor<float>& rhs, LocalTensor<float>& gate,
    LocalTensor<half>& halfScratch, int64_t head, int64_t kvHead, int64_t chunkBegin,
    int64_t chunkLen, int64_t valueBegin, int64_t valueLen, int64_t keyBegin,
    int64_t keyLen)
{
    DataCopyExtParams gCopy{1, static_cast<uint32_t>(chunkLen * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> noPad{false, 0, 0, 0};
    DataCopyPad(gate, gGm_[head * t_ + chunkBegin], gCopy, noPad);
    PipeBarrier<PIPE_ALL>();
    const float gLast = gate.GetValue(chunkLen - 1);
    Muls(gate, gate, -1.0f, static_cast<int32_t>(chunkLen));
    PipeBarrier<PIPE_V>();
    Adds(gate, gate, gLast, static_cast<int32_t>(chunkLen));
    PipeBarrier<PIPE_V>();
    Exp(gate, gate, static_cast<int32_t>(chunkLen));
    PipeBarrier<PIPE_V>();
    RoundToFp16(gate, halfScratch, chunkLen);

    Duplicate(lhs, gLast, 8);
    PipeBarrier<PIPE_V>();
    RoundToFp16(lhs, halfScratch, 8);
    Exp(lhs, lhs, 8);
    PipeBarrier<PIPE_V>();
    RoundToFp16(lhs, halfScratch, 8);
    const float stateScale = lhs.GetValue(0);

    // Batch all token rows in the chunk. Each AIV owns at most 128 columns;
    // rows are padded to 16 b16 elements so arbitrary K/V remain 32B aligned.
    const int64_t valueStride = CeilDiv(valueLen, AIV_ALIGN_ELEMENTS) * AIV_ALIGN_ELEMENTS;
    const int64_t valueFloatNaturalStride = CeilDiv(valueLen, 8) * 8;
    const int64_t valueCount = chunkLen * valueStride;
    const uint32_t valueFloatBytes = static_cast<uint32_t>(valueLen * sizeof(float));
    const uint32_t valueInputBytes = static_cast<uint32_t>(valueLen * sizeof(T));
    const uint32_t valueFloatGap = static_cast<uint32_t>((valueDim_ - valueLen) * sizeof(float));
    const uint32_t valueInputGap = static_cast<uint32_t>((valueDim_ - valueLen) * sizeof(T));
    const uint32_t valueFloatAligned = ((valueFloatBytes + 31U) / 32U) * 32U;
    const uint32_t valueInputAligned = ((valueInputBytes + 31U) / 32U) * 32U;
    const uint32_t valueFloatLocalGap =
        (static_cast<uint32_t>(valueStride * sizeof(float)) - valueFloatAligned) / 32U;
    const uint32_t valueInputLocalGap =
        (static_cast<uint32_t>(valueStride * sizeof(T)) - valueInputAligned) / 32U;
    // DataCopyPad can pad a non-aligned FP32 row to its next 32B boundary.
    // When the common row stride is 16 FP32 elements, put the remaining full
    // 32B blocks in dstStride instead of asking rightPadding to cross another
    // data block (which is an illegal MTE configuration for a one-column tail).
    DataCopyPadExtParams<float> padFloat{true, 0,
        static_cast<uint8_t>(valueFloatNaturalStride - valueLen), 0.0f};
    DataCopyPadExtParams<T> padInput{true, 0,
        static_cast<uint8_t>(valueStride - valueLen), static_cast<T>(0)};

    DataCopyExtParams wsCopy{static_cast<uint16_t>(chunkLen), valueFloatBytes,
        valueFloatGap, static_cast<uint32_t>((valueStride - valueFloatNaturalStride) *
                                             sizeof(float) / 32), 0};
    DataCopyPad(lhs, wsGm_[valueBegin], wsCopy, padFloat);
    PipeBarrier<PIPE_ALL>();
    // The first BF16 matmul materializes its FP32 accumulator before the
    // explicit FP16 conversion used by the reference recurrence.
    CastFp16AndNanToZero(lhs, halfScratch, valueCount);

    const int64_t uvBase = (head * t_ + chunkBegin) * valueDim_ + valueBegin;
    DataCopyExtParams valueCopyIn{static_cast<uint16_t>(chunkLen), valueInputBytes,
        valueInputGap, 0, 0};
    DataCopyPad(low, uGm_[uvBase], valueCopyIn, padInput);
    PipeBarrier<PIPE_ALL>();
    Cast(rhs, low, RoundMode::CAST_NONE, static_cast<uint32_t>(valueCount));
    PipeBarrier<PIPE_V>();
    RoundToFp16(rhs, halfScratch, valueCount);
    Sub(rhs, rhs, lhs, static_cast<int32_t>(valueCount));
    PipeBarrier<PIPE_V>();
    RoundToFp16(rhs, halfScratch, valueCount);

    Cast(low, rhs, RoundMode::CAST_RINT, static_cast<uint32_t>(valueCount));
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams valueCopyOut{static_cast<uint16_t>(chunkLen), valueInputBytes,
        valueInputLocalGap, valueInputGap, 0};
    DataCopyPad(vGm_[uvBase], low, valueCopyOut);
    PipeBarrier<PIPE_ALL>();

    // Gate is row-dependent. Queue all row Muls operations first and issue one
    // vector barrier before the batched FP16 rounding.
    for (int64_t tokenOffset = 0; tokenOffset < chunkLen; ++tokenOffset) {
        const int64_t localOffset = tokenOffset * valueStride;
        Muls(rhs[localOffset], rhs[localOffset], gate.GetValue(tokenOffset),
            static_cast<int32_t>(valueLen));
    }
    PipeBarrier<PIPE_V>();
    RoundToFp16ForStore(rhs, halfScratch, valueCount);
    DataCopyExtParams decayCopyOut{static_cast<uint16_t>(chunkLen), valueInputBytes,
        valueInputLocalGap, valueInputGap, 0};
    DataCopyPad(vDecayGm_[valueBegin], halfScratch, decayCopyOut);
    PipeBarrier<PIPE_ALL>();

    const int64_t keyStride = CeilDiv(keyLen, AIV_ALIGN_ELEMENTS) * AIV_ALIGN_ELEMENTS;
    const int64_t keyCount = chunkLen * keyStride;
    const uint32_t keyInputBytes = static_cast<uint32_t>(keyLen * sizeof(T));
    const uint32_t keyInputGap = static_cast<uint32_t>(
        (kvHeads_ * keyDim_ - keyLen) * sizeof(T));
    const uint32_t keyHalfBytes = static_cast<uint32_t>(keyLen * sizeof(half));
    const uint32_t keyHalfGap = static_cast<uint32_t>((keyDim_ - keyLen) * sizeof(half));
    const uint32_t keyHalfAligned = ((keyHalfBytes + 31U) / 32U) * 32U;
    const uint32_t keyHalfLocalGap =
        (static_cast<uint32_t>(keyStride * sizeof(half)) - keyHalfAligned) / 32U;
    DataCopyPadExtParams<T> padKeyInput{true, 0,
        static_cast<uint8_t>(keyStride - keyLen), static_cast<T>(0)};
    const int64_t keyOffset = (chunkBegin * kvHeads_ + kvHead) * keyDim_ + keyBegin;
    DataCopyExtParams keyCopyIn{static_cast<uint16_t>(chunkLen), keyInputBytes,
        keyInputGap, 0, 0};
    DataCopyPad(low, kGm_[keyOffset], keyCopyIn, padKeyInput);
    PipeBarrier<PIPE_ALL>();
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        Cast(rhs, low, RoundMode::CAST_NONE, static_cast<uint32_t>(keyCount));
        PipeBarrier<PIPE_V>();
        Cast(halfScratch, rhs, RoundMode::CAST_RINT, static_cast<uint32_t>(keyCount));
        PipeBarrier<PIPE_ALL>();
    } else {
        DataCopy(halfScratch, low, static_cast<uint32_t>(keyCount));
        PipeBarrier<PIPE_ALL>();
    }
    DataCopyExtParams keyCopyOut{static_cast<uint16_t>(chunkLen), keyHalfBytes,
        keyHalfLocalGap, keyHalfGap, 0};
    DataCopyPad(kGatherGm_[keyBegin], halfScratch, keyCopyOut);
    PipeBarrier<PIPE_ALL>();
    return stateScale;
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::WriteNextState(LocalTensor<T>& low,
    LocalTensor<float>& lhs, LocalTensor<float>& rhs, LocalTensor<half>& halfScratch,
    int64_t seq, int64_t head, int64_t globalChunk, int64_t chunk, int64_t chunkNum,
    float stateScale, int64_t valueBegin, int64_t valueLen)
{
    const int64_t currentBase = (head * nt_ + globalChunk) * keyDim_ * valueDim_;
    const bool writeFinal = chunk + 1 == chunkNum;
    const int64_t nextBase = writeFinal
        ? (seq * heads_ + head) * keyDim_ * valueDim_
        : (head * nt_ + globalChunk + 1) * keyDim_ * valueDim_;
    const int64_t valueStride = CeilDiv(valueLen, AIV_ALIGN_ELEMENTS) * AIV_ALIGN_ELEMENTS;
    const int64_t valueFloatNaturalStride = CeilDiv(valueLen, 8) * 8;
    const uint32_t inputBlockLen = static_cast<uint32_t>(valueLen * sizeof(T));
    const uint32_t inputRowGap = static_cast<uint32_t>((valueDim_ - valueLen) * sizeof(T));
    const uint32_t floatBlockLen = static_cast<uint32_t>(valueLen * sizeof(float));
    const uint32_t floatRowGap = static_cast<uint32_t>((valueDim_ - valueLen) * sizeof(float));
    const uint32_t inputAligned = ((inputBlockLen + 31U) / 32U) * 32U;
    const uint32_t inputLocalGap =
        (static_cast<uint32_t>(valueStride * sizeof(T)) - inputAligned) / 32U;
    DataCopyPadExtParams<T> padInput{true, 0,
        static_cast<uint8_t>(valueStride - valueLen), static_cast<T>(0)};
    DataCopyPadExtParams<float> padFloat{true, 0,
        static_cast<uint8_t>(valueFloatNaturalStride - valueLen), 0.0f};
    const int64_t maxKeyTileRows = AIV_TILE_ELEMENTS / valueStride;
    // Keep full vector tiles 256-byte FP32 aligned; only the final remainder
    // needs the padded-mask path in RoundToFp16/CastFp16AndNanToZero.
    const int64_t keyTileRows =
        (maxKeyTileRows / FP32_COMPARE_ROW_ALIGN) * FP32_COMPARE_ROW_ALIGN;
    for (int64_t keyBegin = 0; keyBegin < keyDim_; keyBegin += keyTileRows) {
        const int64_t keyRemain = keyDim_ - keyBegin;
        const int64_t keyCount = keyRemain > keyTileRows ? keyTileRows : keyRemain;
        const int64_t elementCount = keyCount * valueStride;
        DataCopyExtParams stateCopyIn{static_cast<uint16_t>(keyCount), inputBlockLen,
            inputRowGap, 0, 0};
        DataCopyPad(low,
            hGm_[currentBase + keyBegin * valueDim_ + valueBegin],
            stateCopyIn, padInput);
        PipeBarrier<PIPE_ALL>();
        Cast(lhs, low, RoundMode::CAST_NONE, static_cast<uint32_t>(elementCount));
        PipeBarrier<PIPE_V>();
        RoundToFp16(lhs, halfScratch, elementCount);
        Muls(lhs, lhs, stateScale, static_cast<int32_t>(elementCount));
        PipeBarrier<PIPE_V>();
        RoundToFp16(lhs, halfScratch, elementCount);
        RoundToInput(lhs, low, elementCount);

        DataCopyExtParams updateCopyIn{static_cast<uint16_t>(keyCount), floatBlockLen,
            floatRowGap, static_cast<uint32_t>((valueStride - valueFloatNaturalStride) *
                                               sizeof(float) / 32), 0};
        DataCopyPad(rhs, updateGm_[keyBegin * valueDim_ + valueBegin],
            updateCopyIn, padFloat);
        PipeBarrier<PIPE_ALL>();
        CastFp16AndNanToZero(rhs, halfScratch, elementCount);
        RoundToInput(rhs, low, elementCount);
        Add(lhs, lhs, rhs, static_cast<int32_t>(elementCount));
        PipeBarrier<PIPE_V>();
        Cast(low, lhs, RoundMode::CAST_RINT, static_cast<uint32_t>(elementCount));
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams stateCopyOut{static_cast<uint16_t>(keyCount), inputBlockLen,
            inputLocalGap, inputRowGap, 0};
        if (writeFinal) {
            if (storeFinalState_) {
                DataCopyPad(finalGm_[nextBase + keyBegin * valueDim_ + valueBegin],
                    low, stateCopyOut);
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            DataCopyPad(hGm_[nextBase + keyBegin * valueDim_ + valueBegin],
                low, stateCopyOut);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::MatmulWs(
    int64_t head, int64_t globalChunk, int64_t chunkBegin, int64_t chunkLen)
{
    if (useDirectCube_ && chunkLen == CHUNK_SIZE) {
        MatmulWsDirectCube(head, globalChunk, chunkBegin, chunkLen);
        return;
    }
    wsMatmul_.SetOrgShape(chunkLen, valueDim_, keyDim_, keyDim_, valueDim_);
    wsMatmul_.SetSingleShape(chunkLen, valueDim_, keyDim_);
    wsMatmul_.SetTensorA(wGm_[(head * t_ + chunkBegin) * keyDim_], false);
    wsMatmul_.SetTensorB(hGm_[(head * nt_ + globalChunk) * keyDim_ * valueDim_], false);
    wsMatmul_.IterateAll(wsGm_, false);
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::MatmulUpdate(int64_t chunkLen)
{
    if (useDirectCube_ && chunkLen == CHUNK_SIZE) {
        MatmulUpdateDirectCube(chunkLen);
        return;
    }
    updateMatmul_.SetOrgShape(keyDim_, valueDim_, chunkLen, keyDim_, valueDim_);
    updateMatmul_.SetSingleShape(keyDim_, valueDim_, chunkLen);
    updateMatmul_.SetTensorA(kGatherGm_, true);
    updateMatmul_.SetTensorB(vDecayGm_, false);
    updateMatmul_.IterateAll(updateGm_, false);
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::MatmulWsDirectCube(
    int64_t head, int64_t globalChunk, int64_t chunkBegin, int64_t chunkLen)
{
    const int64_t cubeDim = keyDim_;
    const int64_t chunkMatrixElements = CHUNK_SIZE * cubeDim;
    const int64_t squareMatrixElements = cubeDim * cubeDim;
    const uint32_t alignedM = static_cast<uint32_t>(
        CeilDiv(chunkLen, CUBE_BLOCK_ELEMENTS) * CUBE_BLOCK_ELEMENTS);
    LocalMemAllocator<AscendC::Hardware::L1> l1Allocator;
    LocalMemAllocator<AscendC::Hardware::L0A> l0AAllocator;
    LocalMemAllocator<AscendC::Hardware::L0B> l0BAllocator;
    LocalMemAllocator<AscendC::Hardware::L0C> l0CAllocator;
    LocalTensor<T> aL1 =
        l1Allocator.Alloc<TPosition::A1, T>(chunkMatrixElements);
    LocalTensor<T> bL1 =
        l1Allocator.Alloc<TPosition::B1, T>(squareMatrixElements);
    LocalTensor<T> aL0 =
        l0AAllocator.Alloc<TPosition::A2, T>(chunkMatrixElements);
    LocalTensor<T> bL0 =
        l0BAllocator.Alloc<TPosition::B2, T>(squareMatrixElements);
    LocalTensor<float> cL0 =
        l0CAllocator.Alloc<TPosition::CO1, float>(chunkMatrixElements);

    Nd2NzParams aCopy;
    aCopy.ndNum = 1;
    aCopy.nValue = static_cast<uint16_t>(chunkLen);
    aCopy.dValue = static_cast<uint16_t>(cubeDim);
    aCopy.srcNdMatrixStride = 0;
    aCopy.srcDValue = static_cast<uint16_t>(cubeDim);
    aCopy.dstNzC0Stride = static_cast<uint16_t>(alignedM);
    aCopy.dstNzNStride = 1;
    aCopy.dstNzMatrixStride = 0;
    DataCopy(aL1, wGm_[(head * t_ + chunkBegin) * keyDim_], aCopy);

    Nd2NzParams bCopy;
    bCopy.ndNum = 1;
    bCopy.nValue = static_cast<uint16_t>(cubeDim);
    bCopy.dValue = static_cast<uint16_t>(cubeDim);
    bCopy.srcNdMatrixStride = 0;
    bCopy.srcDValue = static_cast<uint16_t>(cubeDim);
    bCopy.dstNzC0Stride = static_cast<uint16_t>(cubeDim);
    bCopy.dstNzNStride = 1;
    bCopy.dstNzMatrixStride = 0;
    DataCopy(bL1,
        hGm_[(head * nt_ + globalChunk) * squareMatrixElements], bCopy);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    LoadData3DParamsV2<T> aLoad;
    aLoad.l1H = 1;
    aLoad.l1W = static_cast<uint16_t>(alignedM);
    aLoad.channelSize = static_cast<uint16_t>(cubeDim);
    aLoad.kExtension = static_cast<uint16_t>(cubeDim);
    aLoad.mExtension = static_cast<uint16_t>(alignedM);
    aLoad.strideH = 1;
    aLoad.strideW = 1;
    aLoad.filterH = 1;
    aLoad.filterW = 1;
    aLoad.dilationFilterH = 1;
    aLoad.dilationFilterW = 1;
    LoadData(aL0, aL1, aLoad);
    LoadData3DParamsV2<T> bLoad;
    bLoad.l1H = 1;
    bLoad.l1W = static_cast<uint16_t>(cubeDim);
    bLoad.channelSize = static_cast<uint16_t>(cubeDim);
    bLoad.kExtension = static_cast<uint16_t>(cubeDim);
    bLoad.mExtension = static_cast<uint16_t>(cubeDim);
    bLoad.strideH = 1;
    bLoad.strideW = 1;
    bLoad.filterH = 1;
    bLoad.filterW = 1;
    bLoad.dilationFilterH = 1;
    bLoad.dilationFilterW = 1;
    LoadData(bL0, bL1, bLoad);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    PipeBarrier<PIPE_M>();

    MmadParams mm;
    mm.m = static_cast<uint16_t>(chunkLen);
    mm.n = static_cast<uint16_t>(cubeDim);
    mm.k = static_cast<uint16_t>(cubeDim);
    mm.cmatrixInitVal = true;
    mm.cmatrixSource = false;
    Mmad(cL0, aL0, bL0, mm);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);

    FixpipeParamsV220 fix;
    fix.nSize = static_cast<uint16_t>(cubeDim);
    fix.mSize = static_cast<uint16_t>(chunkLen);
    fix.srcStride = static_cast<uint16_t>(alignedM);
    fix.dstStride = static_cast<uint16_t>(cubeDim);
    fix.ndNum = 1;
    fix.srcNdStride = 0;
    fix.dstNdStride = 0;
    Fixpipe(wsGm_, cL0, fix);
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::MatmulUpdateDirectCube(
    int64_t chunkLen)
{
    const int64_t cubeDim = keyDim_;
    const int64_t chunkMatrixElements = CHUNK_SIZE * cubeDim;
    const int64_t squareMatrixElements = cubeDim * cubeDim;
    const uint32_t alignedK = static_cast<uint32_t>(
        CeilDiv(chunkLen, CUBE_BLOCK_ELEMENTS) * CUBE_BLOCK_ELEMENTS);
    LocalMemAllocator<AscendC::Hardware::L1> l1Allocator;
    LocalMemAllocator<AscendC::Hardware::L0A> l0AAllocator;
    LocalMemAllocator<AscendC::Hardware::L0B> l0BAllocator;
    LocalMemAllocator<AscendC::Hardware::L0C> l0CAllocator;
    LocalTensor<half> aL1 =
        l1Allocator.Alloc<TPosition::A1, half>(chunkMatrixElements);
    LocalTensor<half> bL1 =
        l1Allocator.Alloc<TPosition::B1, half>(chunkMatrixElements);
    LocalTensor<half> aL0 =
        l0AAllocator.Alloc<TPosition::A2, half>(chunkMatrixElements);
    LocalTensor<half> bL0 =
        l0BAllocator.Alloc<TPosition::B2, half>(chunkMatrixElements);
    LocalTensor<float> cL0 =
        l0CAllocator.Alloc<TPosition::CO1, float>(squareMatrixElements);

    Nd2NzParams inputCopy;
    inputCopy.ndNum = 1;
    inputCopy.nValue = static_cast<uint16_t>(chunkLen);
    inputCopy.dValue = static_cast<uint16_t>(cubeDim);
    inputCopy.srcNdMatrixStride = 0;
    inputCopy.srcDValue = static_cast<uint16_t>(cubeDim);
    inputCopy.dstNzC0Stride = static_cast<uint16_t>(alignedK);
    inputCopy.dstNzNStride = 1;
    inputCopy.dstNzMatrixStride = 0;
    DataCopy(aL1, kGatherGm_, inputCopy);
    DataCopy(bL1, vDecayGm_, inputCopy);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    // kGather is physically [chunk, K] in ND.  ND2NZ keeps that physical
    // order in L1; ifTranspose converts it to logical [K, chunk] while moving
    // into L0A.  vDecay remains the non-transposed [chunk, V] operand in L0B.
    LoadData2DParams aLoad;
    aLoad.startIndex = 0;
    aLoad.repeatTimes =
        static_cast<uint16_t>(
            cubeDim * alignedK / (CUBE_BLOCK_ELEMENTS * CUBE_BLOCK_ELEMENTS));
    aLoad.srcStride = 1;
    aLoad.dstGap = 0;
    aLoad.ifTranspose = true;
    LoadData(aL0, aL1, aLoad);

    LoadData3DParamsV2<half> bLoad;
    bLoad.l1H = 1;
    bLoad.l1W = static_cast<uint16_t>(alignedK);
    bLoad.channelSize = static_cast<uint16_t>(cubeDim);
    bLoad.kExtension = static_cast<uint16_t>(cubeDim);
    bLoad.mExtension = static_cast<uint16_t>(alignedK);
    bLoad.strideH = 1;
    bLoad.strideW = 1;
    bLoad.filterH = 1;
    bLoad.filterW = 1;
    bLoad.dilationFilterH = 1;
    bLoad.dilationFilterW = 1;
    LoadData(bL0, bL1, bLoad);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    PipeBarrier<PIPE_M>();

    MmadParams mm;
    mm.m = static_cast<uint16_t>(cubeDim);
    mm.n = static_cast<uint16_t>(cubeDim);
    mm.k = static_cast<uint16_t>(chunkLen);
    mm.cmatrixInitVal = true;
    mm.cmatrixSource = false;
    Mmad(cL0, aL0, bL0, mm);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);

    FixpipeParamsV220 fix;
    fix.nSize = static_cast<uint16_t>(cubeDim);
    fix.mSize = static_cast<uint16_t>(cubeDim);
    fix.srcStride = static_cast<uint16_t>(cubeDim);
    fix.dstStride = static_cast<uint16_t>(cubeDim);
    fix.ndNum = 1;
    fix.srcNdStride = 0;
    fix.dstNdStride = 0;
    Fixpipe(updateGm_, cL0, fix);
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::ProcessHeadTaskSequential(
    LocalTensor<T>& low, LocalTensor<float>& lhs, LocalTensor<float>& rhs,
    LocalTensor<float>& gate, LocalTensor<half>& halfScratch, int64_t seq,
    int64_t head, int64_t seqStart, int64_t seqEnd, int64_t chunkBase)
{
    const int64_t groupSize = heads_ / kvHeads_;
    const int64_t kvHead = head / groupSize;
    const int64_t seqLen = seqEnd - seqStart;
    const int64_t chunkNum = seqLen > 0 ? CeilDiv(seqLen, CHUNK_SIZE) : 0;
    int64_t valueBegin = 0;
    int64_t valueLen = 0;
    int64_t keyBegin = 0;
    int64_t keyLen = 0;
    if ASCEND_IS_AIV {
        const int64_t subBlock = static_cast<int64_t>(GetSubBlockIdx());
        valueBegin = subBlock * tiling_->valueBlockSize;
        const int64_t valueRemain = valueDim_ - valueBegin;
        valueLen = subBlock == 0
            ? (valueRemain > tiling_->valueBlockSize
                ? tiling_->valueBlockSize : valueRemain)
            : valueRemain;
        keyBegin = subBlock * tiling_->valueBlockSize;
        const int64_t keyRemain = keyDim_ - keyBegin;
        keyLen = subBlock == 0
            ? (keyRemain > tiling_->valueBlockSize
                ? tiling_->valueBlockSize : keyRemain)
            : keyRemain;
    }
    for (int64_t chunk = 0; chunk < chunkNum; ++chunk) {
        const int64_t globalChunk = chunkBase + chunk;
        const int64_t chunkBegin = seqStart + chunk * CHUNK_SIZE;
        const int64_t chunkLen = seqEnd - chunkBegin < CHUNK_SIZE
            ? seqEnd - chunkBegin : CHUNK_SIZE;
        if ASCEND_IS_AIV {
            if (chunk == 0 && valueLen > 0) {
                InitFirstState(low, seq, head, globalChunk, valueBegin, valueLen);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(CV_FLAG_STATE_READY);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(CV_FLAG_WS_READY);
            float stateScale = 0.0f;
            if (valueLen > 0 && keyLen > 0) {
                stateScale = PrepareVAndK(low, lhs, rhs, gate, halfScratch,
                    head, kvHead, chunkBegin, chunkLen, valueBegin, valueLen,
                    keyBegin, keyLen);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(CV_FLAG_VK_READY);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(CV_FLAG_UPDATE_READY);
            if (valueLen > 0) {
                WriteNextState(low, lhs, rhs, halfScratch, seq, head, globalChunk,
                    chunk, chunkNum, stateScale, valueBegin, valueLen);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(CV_FLAG_STATE_WRITTEN);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<0x2, PIPE_FIX>(CV_FLAG_STATE_READY);
            MatmulWs(head, globalChunk, chunkBegin, chunkLen);
            CrossCoreSetFlag<0x2, PIPE_FIX>(CV_FLAG_WS_READY);
            CrossCoreWaitFlag<0x2, PIPE_FIX>(CV_FLAG_VK_READY);
            MatmulUpdate(chunkLen);
            CrossCoreSetFlag<0x2, PIPE_FIX>(CV_FLAG_UPDATE_READY);
            CrossCoreWaitFlag<0x2, PIPE_FIX>(CV_FLAG_STATE_WRITTEN);
        }
    }
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::ProcessCoreTasks(
    LocalTensor<T>& low, LocalTensor<float>& lhs, LocalTensor<float>& rhs,
    LocalTensor<float>& gate, LocalTensor<half>& halfScratch, int64_t coreId,
    int64_t blockNum, const int64_t* sequenceCoreStarts)
{
    const int64_t groupSize = heads_ / kvHeads_;
    int64_t seqStarts[CGDRF_MAX_TOKEN_BATCH] = {0, 0, 0, 0};
    int64_t seqEnds[CGDRF_MAX_TOKEN_BATCH] = {0, 0, 0, 0};
    int64_t seqChunkNums[CGDRF_MAX_TOKEN_BATCH] = {0, 0, 0, 0};
    int64_t seqChunkBases[CGDRF_MAX_TOKEN_BATCH] = {0, 0, 0, 0};
    int64_t maxChunkRounds = 0;
    int64_t nextChunkBase = 0;
    for (int64_t seq = 0; seq < tokenBatch_; ++seq) {
        seqStarts[seq] = GetSeqStart(seq);
        seqEnds[seq] = GetSeqEnd(seq);
        const int64_t seqLen = seqEnds[seq] - seqStarts[seq];
        const int64_t chunkNum = seqLen > 0 ? CeilDiv(seqLen, CHUNK_SIZE) : 0;
        seqChunkNums[seq] = chunkNum;
        seqChunkBases[seq] = nextChunkBase;
        nextChunkBase += chunkNum;
        maxChunkRounds = maxChunkRounds > chunkNum ? maxChunkRounds : chunkNum;
    }
    int64_t valueBegin = 0;
    int64_t valueLen = 0;
    int64_t keyBegin = 0;
    int64_t keyLen = 0;
    if ASCEND_IS_AIV {
        const int64_t subBlock = static_cast<int64_t>(GetSubBlockIdx());
        valueBegin = subBlock * tiling_->valueBlockSize;
        const int64_t valueRemain = valueDim_ - valueBegin;
        valueLen = subBlock == 0
            ? (valueRemain > tiling_->valueBlockSize
                ? tiling_->valueBlockSize : valueRemain)
            : valueRemain;
        keyBegin = subBlock * tiling_->valueBlockSize;
        const int64_t keyRemain = keyDim_ - keyBegin;
        keyLen = subBlock == 0
            ? (keyRemain > tiling_->valueBlockSize
                ? tiling_->valueBlockSize : keyRemain)
            : keyRemain;
    }

    bool hasPrevious = false;
    int64_t previousSeq = 0;
    int64_t previousHead = 0;
    int64_t previousGlobalChunk = 0;
    int64_t previousChunk = 0;
    int64_t previousChunkNum = 0;
    int64_t previousValueBegin = 0;
    int64_t previousValueLen = 0;
    float previousStateScale = 0.0f;

    // Visit independent H*batch recurrence chains in chunk-round-robin order.
    // Once Cube finishes update(i), signal the next independent chain before
    // Vector writes state(i).  Cube can then execute ws(i+1) concurrently with
    // that writeback because wsGm_ and updateGm_ occupy disjoint workspaces.
    for (int64_t chunk = 0; chunk < maxChunkRounds; ++chunk) {
        for (int64_t seq = 0; seq < tokenBatch_; ++seq) {
            const int64_t seqStart = seqStarts[seq];
            const int64_t seqEnd = seqEnds[seq];
            const int64_t chunkNum = seqChunkNums[seq];
            if (chunk >= chunkNum) {
                continue;
            }
            const int64_t chunkBase = seqChunkBases[seq];
            const int64_t coreStart = sequenceCoreStarts[seq];
            int64_t head = (coreId - coreStart + blockNum) % blockNum;
            for (; head < heads_; head += blockNum) {
                const int64_t kvHead = head / groupSize;
                const int64_t globalChunk = chunkBase + chunk;
                const int64_t chunkBegin = seqStart + chunk * CHUNK_SIZE;
                const int64_t chunkLen = seqEnd - chunkBegin < CHUNK_SIZE
                    ? seqEnd - chunkBegin : CHUNK_SIZE;
                if ASCEND_IS_AIV {
                    if (chunk == 0 && valueLen > 0) {
                        InitFirstState(low, seq, head, globalChunk, valueBegin, valueLen);
                    }

                    const bool dependsOnPrevious =
                        hasPrevious && previousSeq == seq && previousHead == head;
                    if (dependsOnPrevious) {
                        WriteNextState(low, lhs, rhs, halfScratch, previousSeq,
                            previousHead, previousGlobalChunk, previousChunk,
                            previousChunkNum, previousStateScale, previousValueBegin,
                            previousValueLen);
                        hasPrevious = false;
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(CV_FLAG_STATE_READY);
                    if (hasPrevious) {
                        WriteNextState(low, lhs, rhs, halfScratch, previousSeq,
                            previousHead, previousGlobalChunk, previousChunk,
                            previousChunkNum, previousStateScale, previousValueBegin,
                            previousValueLen);
                    }
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(CV_FLAG_WS_READY);
                    float stateScale = 0.0f;
                    if (valueLen > 0 && keyLen > 0) {
                        stateScale = PrepareVAndK(low, lhs, rhs, gate, halfScratch,
                            head, kvHead, chunkBegin, chunkLen, valueBegin, valueLen,
                            keyBegin, keyLen);
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(CV_FLAG_VK_READY);
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(CV_FLAG_UPDATE_READY);

                    previousSeq = seq;
                    previousHead = head;
                    previousGlobalChunk = globalChunk;
                    previousChunk = chunk;
                    previousChunkNum = chunkNum;
                    previousStateScale = stateScale;
                    previousValueBegin = valueBegin;
                    previousValueLen = valueLen;
                    hasPrevious = valueLen > 0;
                }
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag<0x2, PIPE_FIX>(CV_FLAG_STATE_READY);
                    MatmulWs(head, globalChunk, chunkBegin, chunkLen);
                    CrossCoreSetFlag<0x2, PIPE_FIX>(CV_FLAG_WS_READY);
                    CrossCoreWaitFlag<0x2, PIPE_FIX>(CV_FLAG_VK_READY);
                    MatmulUpdate(chunkLen);
                    CrossCoreSetFlag<0x2, PIPE_FIX>(CV_FLAG_UPDATE_READY);
                }
            }
        }
    }
    if ASCEND_IS_AIV {
        if (hasPrevious) {
            WriteNextState(low, lhs, rhs, halfScratch, previousSeq, previousHead,
                previousGlobalChunk, previousChunk, previousChunkNum,
                previousStateScale, previousValueBegin, previousValueLen);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(CV_FLAG_STATE_WRITTEN);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(CV_FLAG_STATE_WRITTEN);
    }
}

template <typename T>
__aicore__ inline void ChunkGatedDeltaRuleFwdHCube<T>::Process()
{
    const int64_t coreId = LogicalCoreId();
    if (coreId >= tiling_->aicCoreNum) {
        return;
    }
    BindCoreWorkspace(coreId);

    LocalTensor<T> low;
    LocalTensor<float> lhs;
    LocalTensor<float> rhs;
    LocalTensor<float> gate;
    LocalTensor<half> halfScratch;
    if ASCEND_IS_AIV {
        low = lowBuf_.Get<T>();
        lhs = lhsBuf_.Get<float>();
        rhs = rhsBuf_.Get<float>();
        gate = gateBuf_.Get<float>();
        halfScratch = halfBuf_.Get<half>();
    }

    const int64_t blockNum = tiling_->aicCoreNum;
    const int64_t usedChunks = hasCuSeqlens_ ? GetChunkBase(tokenBatch_) : nt_;
    if (hasCuSeqlens_ && usedChunks < nt_) {
        if ASCEND_IS_AIV {
            if (GetSubBlockIdx() == 0) {
                InitializeUnusedStateSlots(low, coreId, blockNum, usedChunks);
            }
        }
    }
    if (hasCuSeqlens_ && GetSeqEnd(tokenBatch_ - 1) <= GetSeqStart(0)) {
        if ASCEND_IS_AIV {
            if (GetSubBlockIdx() == 0) {
                InitializeOutputs(low, coreId, blockNum);
            }
        }
        return;
    }
    int64_t sequenceCoreStarts[CGDRF_MAX_TOKEN_BATCH] = {0, 0, 0, 0};
    BuildSequenceCoreStarts(blockNum, sequenceCoreStarts);
    if (taskNum_ <= blockNum) {
        for (int64_t seq = 0; seq < tokenBatch_; ++seq) {
            const int64_t coreStart = sequenceCoreStarts[seq];
            int64_t head = (coreId - coreStart + blockNum) % blockNum;
            for (; head < heads_; head += blockNum) {
                ProcessHeadTaskSequential(low, lhs, rhs, gate, halfScratch, seq,
                    head, GetSeqStart(seq), GetSeqEnd(seq), GetChunkBase(seq));
            }
        }
    } else {
        ProcessCoreTasks(low, lhs, rhs, gate, halfScratch, coreId, blockNum,
            sequenceCoreStarts);
    }
    if ASCEND_IS_AIC {
        wsMatmul_.End();
        updateMatmul_.End();
    }
}

} // namespace NsChunkGatedDeltaRuleFwdH
#endif // CHUNKGATEDDELTARULEFWDH_H
