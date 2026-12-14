/*!
 * \file depthwise_conv2_d_k1.h
 * \brief Zero-spill, dedicated-schMode, UB-tiling 1x1 (kH==1, kW==1, stride==1, pad==0) AIV engine.
 *        v3:
 *          - algoMode 7 (RunK1Single): ultra-compact 1-shot myTasks==1 kernel (ZERO loops, ZERO stack arrays,
 *            compiler barrier guarantees w/b scalar GM loads issue AFTER x MTE2 -> 100% hidden!)
 *          - algoMode 2 (RunK1ZeroSpill): general double-buffered multi-task/multi-chunk kernel with scalar
 *            register slot state (no stack arrays) + compiler barrier preventing LICM w/b hoist!
 */

#ifndef DEPTHWISECONV2D_K1_H
#define DEPTHWISECONV2D_K1_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

#if defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)

constexpr uint32_t K1_UB_DATA_BASE = 256U;

// ============================================================================
// algoMode 7: Ultra-compact single-plane single-chunk 1x1 (myTasks==1, hBlocks==1, planeElems<=chunkMax)
// ============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ static inline void RunK1Single(
    const __gm__ T* __restrict__ xPtr,
    const __gm__ T* __restrict__ wPtr,
    const __gm__ float* __restrict__ bPtr,
    __gm__ T* __restrict__ yPtr,
    GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    __ubuf__ DepthwiseConv2DTilingData* const td =
        reinterpret_cast<__ubuf__ DepthwiseConv2DTilingData*>(static_cast<uintptr_t>(0U));
    copy_gm_to_ubuf(td, reinterpret_cast<__gm__ DepthwiseConv2DTilingData*>(tilingAddr), 0, 1, 2, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= td->usedCores) return;

    const int32_t C = td->C;
    const int32_t planeElems = td->planeElems;
    const int32_t hBlocks = (td->hSplits > 1U) ? static_cast<int32_t>(td->hSplits) : 1;
    const int64_t nc = (hBlocks == 1) ? blockIdx : (blockIdx / hBlocks);
    int32_t eStart = 0;
    int32_t curE = planeElems;
    if (hBlocks > 1) {
        const int32_t hb = static_cast<int32_t>(blockIdx % hBlocks);
        const int32_t baseE = planeElems / hBlocks;
        const int32_t remE = planeElems % hBlocks;
        eStart = (hb < remE) ? (hb * (baseE + 1)) : (remE * (baseE + 1) + (hb - remE) * baseE);
        curE = (hb < remE) ? (baseE + 1) : baseE;
    }
    const int32_t curAlign = ((curE + blkElems - 1) / blkElems) * blkElems;
    const uint32_t slotBytes = static_cast<uint32_t>(curAlign * elemBytes);

    __ubuf__ T* const xBuf = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(K1_UB_DATA_BASE));
    __ubuf__ T* const yBuf = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(K1_UB_DATA_BASE + slotBytes));
    __ubuf__ float* const accBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(K1_UB_DATA_BASE + 2U * slotBytes));

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    const int64_t gmOff = nc * static_cast<int64_t>(planeElems) + eStart;
    const __gm__ T* const xSrc = xPtr + gmOff;
    const uint32_t byteLen = static_cast<uint32_t>(curE * elemBytes);
    if (((byteLen & 31U) == 0U) && ((reinterpret_cast<uintptr_t>(xSrc) & 31U) == 0U)) {
        copy_gm_to_ubuf(xBuf, const_cast<__gm__ T*>(xSrc), 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf_align_b16(xBuf, const_cast<__gm__ T*>(xSrc), 0, 1, byteLen, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(xBuf, const_cast<__gm__ T*>(xSrc), 0, 1, byteLen, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // Barrier guarantees compiler issues wPtr/bPtr scalar GM loads AFTER x MTE2 -> 100% hidden!
    pipe_barrier(PIPE_V);
    const int32_t c = (nc < C) ? static_cast<int32_t>(nc) : static_cast<int32_t>(nc % C);
    T wVal = wPtr[c];
    float bVal = 0.0f;
    if constexpr (HAS_BIAS) {
        bVal = bPtr[c];
    }

    // Overlap FP16 accBuf init (with bias folded!) behind xBuf MTE2!
    set_mask_count();
    if constexpr (IsSameType<T, half>::value) {
        if (curAlign <= 16320) {
            set_vector_mask(0ULL, static_cast<uint64_t>(curAlign));
            vector_dup(accBuf, bVal, 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (curAlign <= 16320) {
        set_vector_mask(0ULL, static_cast<uint64_t>(curAlign));
        if constexpr (IsSameType<T, half>::value) {
            vaxpy(accBuf, xBuf, wVal, 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
        } else {
            vmuls(yBuf, xBuf, wVal, 1, 1, 1, 8, 8);
            if constexpr (HAS_BIAS) {
                pipe_barrier(PIPE_V);
                vadds(yBuf, yBuf, bVal, 1, 1, 1, 8, 8);
            }
        }
    } else {
        int32_t pos = 0;
        while (pos < curAlign) {
            const int32_t left = curAlign - pos;
            const int32_t cnt = (left > 16320) ? 16320 : left;
            set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
            if constexpr (IsSameType<T, half>::value) {
                vector_dup(accBuf + pos, bVal, 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                vaxpy(accBuf + pos, xBuf + pos, wVal, 1, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vconv_f322f16r(yBuf + pos, accBuf + pos, 1, 1, 1, 4, 8);
            } else {
                vmuls(yBuf + pos, xBuf + pos, wVal, 1, 1, 1, 8, 8);
                if constexpr (HAS_BIAS) {
                    pipe_barrier(PIPE_V);
                    vadds(yBuf + pos, yBuf + pos, bVal, 1, 1, 1, 8, 8);
                }
            }
            pos += cnt;
        }
    }
    set_mask_norm();

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    __gm__ T* const yDst = yPtr + gmOff;
    if (((byteLen & 31U) == 0U) && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
        copy_ubuf_to_gm(yDst, yBuf, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 2) {
        copy_ubuf_to_gm_align_b16(yDst, yBuf, 0, 1, byteLen, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(yDst, yBuf, 0, 1, byteLen, 0, 0, 0, 0);
    }
}

// ============================================================================
// algoMode 2: General multi-task / multi-chunk double-buffered 1x1 engine
// ============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ static inline void RunK1ZeroSpill(
    const __gm__ T* __restrict__ xPtr,
    const __gm__ T* __restrict__ wPtr,
    const __gm__ float* __restrict__ bPtr,
    __gm__ T* __restrict__ yPtr,
    GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    __ubuf__ DepthwiseConv2DTilingData* const td =
        reinterpret_cast<__ubuf__ DepthwiseConv2DTilingData*>(static_cast<uintptr_t>(0U));
    copy_gm_to_ubuf(td, reinterpret_cast<__gm__ DepthwiseConv2DTilingData*>(tilingAddr), 0, 1, 2, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= td->usedCores) return;
    const int64_t baseTasks = td->blockFactor;
    const int64_t formerNum = td->formerCores;
    const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (blockIdx < formerNum)
        ? (blockIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

    const int32_t C = td->C;
    const int32_t hBlocksPerPlane = td->hSplits;
    const int32_t chunkMax = td->hOutTile;
    const int32_t planeElems = td->planeElems;
    if (chunkMax <= 0 || planeElems <= 0) return;

    const uint32_t chunkAlignMax = static_cast<uint32_t>(((chunkMax + blkElems - 1) / blkElems) * blkElems);
    const uint32_t slotBytes = chunkAlignMax * static_cast<uint32_t>(elemBytes);
    const uint32_t accOff = K1_UB_DATA_BASE + 4U * slotBytes;
    __ubuf__ float* const accBuf = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accOff));

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    const int32_t baseE = planeElems / hBlocksPerPlane;
    const int32_t remE = planeElems % hBlocksPerPlane;

    bool xBusy0 = false, xBusy1 = false;
    bool yBusy0 = false, yBusy1 = false;
    int32_t slot = 0;

    for (int64_t t = 0; t < myTasks; ++t) {
        const int64_t taskIdx = taskStart + t;
        const int64_t nc = (hBlocksPerPlane == 1) ? taskIdx : (taskIdx / hBlocksPerPlane);
        const int32_t hb = (hBlocksPerPlane == 1) ? 0 : static_cast<int32_t>(taskIdx % hBlocksPerPlane);
        const int32_t c = static_cast<int32_t>(nc % C);

        const int32_t eStart = (hb < remE)
            ? (hb * (baseE + 1))
            : (remE * (baseE + 1) + (hb - remE) * baseE);
        const int32_t eEnd = eStart + ((hb < remE) ? (baseE + 1) : baseE);
        const int64_t planeBase = nc * static_cast<int64_t>(planeElems);

        for (int32_t e0 = eStart; e0 < eEnd; e0 += chunkMax) {
            const int32_t curE = (e0 + chunkMax <= eEnd) ? chunkMax : (eEnd - e0);
            const int32_t curAlign = ((curE + blkElems - 1) / blkElems) * blkElems;
            const int64_t gmOff = planeBase + e0;
            const event_t ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
            __ubuf__ T* const xCur = reinterpret_cast<__ubuf__ T*>(
                static_cast<uintptr_t>(K1_UB_DATA_BASE + static_cast<uint32_t>(slot) * slotBytes));
            __ubuf__ T* const yCur = reinterpret_cast<__ubuf__ T*>(
                static_cast<uintptr_t>(K1_UB_DATA_BASE + (2U + static_cast<uint32_t>(slot)) * slotBytes));

            if (slot == 0) {
                if (xBusy0) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); xBusy0 = false; }
            } else {
                if (xBusy1) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); xBusy1 = false; }
            }

            const __gm__ T* const xSrc = xPtr + gmOff;
            const uint32_t byteLen = static_cast<uint32_t>(curE * elemBytes);
            if (((byteLen & 31U) == 0U) && ((reinterpret_cast<uintptr_t>(xSrc) & 31U) == 0U)) {
                copy_gm_to_ubuf(xCur, const_cast<__gm__ T*>(xSrc), 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
            } else if constexpr (sizeof(T) == 2) {
                copy_gm_to_ubuf_align_b16(xCur, const_cast<__gm__ T*>(xSrc), 0, 1, byteLen, 0, 0, 0, 0);
            } else {
                copy_gm_to_ubuf_align_b32(xCur, const_cast<__gm__ T*>(xSrc), 0, 1, byteLen, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, ev);

            // Prevent LICM from hoisting wPtr/bPtr ahead of x MTE2!
            pipe_barrier(PIPE_V);
            T wVal = wPtr[c];
            float bVal = 0.0f;
            if constexpr (HAS_BIAS) {
                bVal = bPtr[c];
            }

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (slot == 0) {
                if (yBusy0) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); yBusy0 = false; }
            } else {
                if (yBusy1) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); yBusy1 = false; }
            }

            int32_t pos = 0;
            set_mask_count();
            while (pos < curAlign) {
                const int32_t left = curAlign - pos;
                const int32_t cnt = (left > 16320) ? 16320 : left;
                set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
                if constexpr (IsSameType<T, half>::value) {
                    vector_dup(accBuf + pos, bVal, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    vaxpy(accBuf + pos, xCur + pos, wVal, 1, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vconv_f322f16r(yCur + pos, accBuf + pos, 1, 1, 1, 4, 8);
                } else {
                    vmuls(yCur + pos, xCur + pos, wVal, 1, 1, 1, 8, 8);
                    if constexpr (HAS_BIAS) {
                        pipe_barrier(PIPE_V);
                        vadds(yCur + pos, yCur + pos, bVal, 1, 1, 1, 8, 8);
                    }
                }
                pos += cnt;
            }
            set_mask_norm();

            set_flag(PIPE_V, PIPE_MTE2, ev);
            if (slot == 0) xBusy0 = true; else xBusy1 = true;
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);

            __gm__ T* const yDst = yPtr + gmOff;
            if (((byteLen & 31U) == 0U) && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
                copy_ubuf_to_gm(yDst, yCur, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
            } else if constexpr (sizeof(T) == 2) {
                copy_ubuf_to_gm_align_b16(yDst, yCur, 0, 1, byteLen, 0, 0, 0, 0);
            } else {
                copy_ubuf_to_gm_align_b32(yDst, yCur, 0, 1, byteLen, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE3, PIPE_V, ev);
            if (slot == 0) yBusy0 = true; else yBusy1 = true;
            slot ^= 1;
        }
    }

    if (xBusy0) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    if (xBusy1) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    if (yBusy0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (yBusy1) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

#else

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK1EntryCpu(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    const DepthwiseConv2DTilingData* td)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= td->usedCores) return;
    const int64_t baseTasks = td->blockFactor;
    const int64_t formerNum = td->formerCores;
    const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (blockIdx < formerNum)
        ? (blockIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

    const __gm__ T* xPtr = reinterpret_cast<const __gm__ T*>(xAddr);
    const __gm__ T* wPtr = reinterpret_cast<const __gm__ T*>(wAddr);
    const __gm__ float* bPtr = reinterpret_cast<const __gm__ float*>(bAddr);
    __gm__ T* yPtr = reinterpret_cast<__gm__ T*>(yAddr);
    const int32_t C = td->C, planeElems = td->planeElems, hBlocks = td->hSplits;
    const int32_t baseE = planeElems / hBlocks, remE = planeElems % hBlocks;

    for (int64_t t = 0; t < myTasks; ++t) {
        const int64_t taskIdx = taskStart + t;
        const int64_t nc = taskIdx / hBlocks;
        const int32_t hb = static_cast<int32_t>(taskIdx % hBlocks);
        const int32_t c = static_cast<int32_t>(nc % C);
        const int32_t eStart = (hb < remE) ? (hb * (baseE + 1)) : (remE * (baseE + 1) + (hb - remE) * baseE);
        const int32_t eEnd = eStart + ((hb < remE) ? (baseE + 1) : baseE);
        const float wVal = static_cast<float>(wPtr[c]);
        const float bVal = HAS_BIAS ? bPtr[c] : 0.0f;
        for (int32_t e = eStart; e < eEnd; ++e) {
            yPtr[nc * planeElems + e] = static_cast<T>(static_cast<float>(xPtr[nc * planeElems + e]) * wVal + bVal);
        }
    }
}

#endif

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_K1_H
