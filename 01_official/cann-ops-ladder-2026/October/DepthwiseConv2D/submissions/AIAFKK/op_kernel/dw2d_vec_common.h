/*!
 * \file dw2d_vec_common.h
 * \brief 向量掩码和流水事件工具。完整重复与不足一次重复的尾段分开处理。
 */

#ifndef DW2D_VEC_COMMON_H
#define DW2D_VEC_COMMON_H
#include "kernel_operator.h"
#ifndef DW_COORD_DEVICE
#define DW_COORD_DEVICE __aicore__
#endif
#include "depthwise_conv2_d_coordinates.h"
#include "kernel_tiling/kernel_tiling.h"
#include "depthwise_conv2_d_tiling_data.h"
#include "depthwise_conv2_d_tiling_key.h"

namespace NsDepthwiseConv2D
{
using namespace AscendC;

// 1. Level-0 NORMAL 模式安全算术原语（显式 mask + ResetMask，防尾块越界）
// Level-0 NORMAL 模式 int32_t 标量加（显式 repeat + ResetMask），规避 CANN 9.0.0 COUNT 模式 Adds 在非 64 对齐尾块上的 memcheck 越界写
__aicore__ static inline void AddsI32Normal(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src,
                                            int32_t delta, uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        Adds(dst[off], src[off], delta, uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
             UnaryRepeatParams{1, 1, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        Adds(dst[off], src[off], delta, static_cast<uint64_t>(elems - off), uint8_t(1), UnaryRepeatParams{1, 1, 8, 8});
    }
    if (elems > 0U) {
        ResetMask();
    }
}

// Level-0 NORMAL 模式 FP32 向量标量乘/加与双源加（显式 mask=64 + repeat + ResetMask），
// 规避 CANN 9.0.0 mssanitizer MSTX_STUB 在 COUNT 模式 length > tileWidth/2 时的 32 元素误展开越界报错。
__aicore__ static inline void MulsF32Normal(const LocalTensor<float>& dst, const LocalTensor<float>& src, float scalar,
                                            uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        Muls(dst[off], src[off], scalar, uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
             UnaryRepeatParams{1, 1, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        Muls(dst[off], src[off], scalar, static_cast<uint64_t>(elems - off), uint8_t(1), UnaryRepeatParams{1, 1, 8, 8});
    }
    if (elems > 0U) {
        ResetMask();
    }
}

__aicore__ static inline void AddsF32Normal(const LocalTensor<float>& dst, const LocalTensor<float>& src, float scalar,
                                            uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        Adds(dst[off], src[off], scalar, uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
             UnaryRepeatParams{1, 1, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        Adds(dst[off], src[off], scalar, static_cast<uint64_t>(elems - off), uint8_t(1), UnaryRepeatParams{1, 1, 8, 8});
    }
    if (elems > 0U) {
        ResetMask();
    }
}

__aicore__ static inline void AddF32Normal(const LocalTensor<float>& dst, const LocalTensor<float>& src0,
                                           const LocalTensor<float>& src1, uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        Add(dst[off], src0[off], src1[off], uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        Add(dst[off], src0[off], src1[off], static_cast<uint64_t>(elems - off), uint8_t(1),
            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    }
    if (elems > 0U) {
        ResetMask();
    }
}

__aicore__ static inline void MulF32Normal(const LocalTensor<float>& dst, const LocalTensor<float>& src0,
                                           const LocalTensor<float>& src1, uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        Mul(dst[off], src0[off], src1[off], uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        Mul(dst[off], src0[off], src1[off], static_cast<uint64_t>(elems - off), uint8_t(1),
            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    }
    if (elems > 0U) {
        ResetMask();
    }
}

// Level-0 NORMAL 模式 int32_t 标量乘/右移/向量加与非有限位提取（零依赖 TPipe，全带 ResetMask 防尾块越界）
__aicore__ static inline void MulsI32Normal(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src,
                                            int32_t scalar, uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        Muls(dst[off], src[off], scalar, uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
             UnaryRepeatParams{1, 1, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        Muls(dst[off], src[off], scalar, static_cast<uint64_t>(elems - off), uint8_t(1), UnaryRepeatParams{1, 1, 8, 8});
    }
    if (elems > 0U)
        ResetMask();
}

__aicore__ static inline void ShiftRightI32Normal(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src,
                                                  int32_t shift, uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        ShiftRight(dst[off], src[off], shift, uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
                   UnaryRepeatParams{1, 1, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        ShiftRight(dst[off], src[off], shift, static_cast<uint64_t>(elems - off), uint8_t(1),
                   UnaryRepeatParams{1, 1, 8, 8});
    }
    if (elems > 0U)
        ResetMask();
}

__aicore__ static inline void AddI32Normal(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src0,
                                           const LocalTensor<int32_t>& src1, uint32_t elems)
{
    uint32_t off = 0U;
    while (off + DwVector::kWordLanes <= elems) {
        const uint32_t reps =
            ((elems - off) >> 6) > DwVector::kMaxRepeats ? DwVector::kMaxRepeats : ((elems - off) >> 6);
        Add(dst[off], src0[off], src1[off], uint64_t(DwVector::kWordMaskWidth), static_cast<uint8_t>(reps),
            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        off += reps << 6;
    }
    if (off < elems) {
        Add(dst[off], src0[off], src1[off], static_cast<uint64_t>(elems - off), uint8_t(1),
            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    }
    if (elems > 0U)
        ResetMask();
}

// 2. 精确浮点/非有限位检测与类型转换辅助
template <typename T> __aicore__ inline float FastToFloatExact(T v)
{
    if constexpr (sizeof(T) == 2) {
        return static_cast<float>(v);
    } else {
        return v;
    }
}

// 3. 高速 GatherMask 移位、NaN-safe 水平清边与模板清零原语
template <typename T, typename U>
__aicore__ static inline void FastGatherMaskPat(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                                                const LocalTensor<U>& src1Pat, uint32_t totalSrcElems)
{
    if ASCEND_IS_AIV {
        SetMaskCount();
        set_vector_mask(0, totalSrcElems);
        if constexpr (sizeof(T) == 2) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(dst.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(src0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(src1Pat.GetPhyAddr()), 1, 1, 0, 8, 0);
        } else {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(src0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(src1Pat.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
    }
}

template <typename T>
__aicore__ static inline void FastGatherMaskEO(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                                               uint8_t patternMode, uint16_t reps)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t VEC_E = (sizeof(T) == 2) ? DwVector::kHalfLanes : DwVector::kWordLanes;
        SetMaskNorm();
        set_vector_mask(0, VEC_E);
        if constexpr (sizeof(T) == 2) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(dst.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(src0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(src0.GetPhyAddr()), reps, 1, patternMode, 8, 0);
        } else {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(src0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(src0.GetPhyAddr()), reps, 1, patternMode, 8, 0);
        }
        ResetMask();
    }
}

template <typename T>
__aicore__ static inline void ClearShiftedHorizontalEdges(const LocalTensor<T>& shL, const LocalTensor<T>& shR,
                                                          uint32_t rows, uint32_t W, uint32_t s)
{
    constexpr uint32_t BLOCK = 32U / static_cast<uint32_t>(sizeof(T));
    const uint32_t rowBlocks = W / BLOCK;
    const uint64_t singleLeft = (1ULL << s) - 1ULL;
    const uint64_t singleRight = singleLeft << (BLOCK - s);
    if (8U * rowBlocks <= DwVector::kMaxRepeats) {
        const uint8_t rowStride = static_cast<uint8_t>(rowBlocks);
        const uint8_t groupStride = static_cast<uint8_t>(8U * rowBlocks);
        for (uint32_t r0 = 0U; r0 < rows; r0 += 2040U) {
            const uint32_t curR = (rows - r0 < 2040U) ? (rows - r0) : 2040U;
            const uint8_t complete = static_cast<uint8_t>(curR >> 3);
            const uint8_t tail = static_cast<uint8_t>(curR & 7U);
            const uint32_t baseOff = r0 * W;
            const uint32_t tailOff = baseOff + static_cast<uint32_t>(complete) * 8U * W;
            if (complete > 0U) {
                if constexpr (sizeof(T) == 2) {
                    const uint64_t lNib = singleLeft * DwBits::kRepeatEvery16Bits;
                    const uint64_t rNib = singleRight * DwBits::kRepeatEvery16Bits;
                    uint64_t lm[2] = {lNib, lNib};
                    uint64_t rm[2] = {rNib, rNib};
                    Duplicate(shL[baseOff], static_cast<T>(0), lm, complete, rowStride, groupStride);
                    Duplicate(shR[baseOff + W - BLOCK], static_cast<T>(0), rm, complete, rowStride, groupStride);
                } else {
                    const uint64_t lByte = singleLeft * DwBits::kRepeatEveryByte;
                    const uint64_t rByte = singleRight * DwBits::kRepeatEveryByte;
                    uint64_t lm[2] = {lByte, 0ULL};
                    uint64_t rm[2] = {rByte, 0ULL};
                    Duplicate(shL[baseOff], static_cast<T>(0), lm, complete, rowStride, groupStride);
                    Duplicate(shR[baseOff + W - BLOCK], static_cast<T>(0), rm, complete, rowStride, groupStride);
                }
            }
            if (tail > 0U) {
                uint64_t lm[2] = {singleLeft, 0ULL};
                uint64_t rm[2] = {singleRight, 0ULL};
                Duplicate(shL[tailOff], static_cast<T>(0), lm, tail, 1, rowStride);
                Duplicate(shR[tailOff + W - BLOCK], static_cast<T>(0), rm, tail, 1, rowStride);
            }
        }
    } else {
        const uint8_t rowStride = static_cast<uint8_t>(rowBlocks);
        uint64_t lm[2] = {singleLeft, 0ULL};
        uint64_t rm[2] = {singleRight, 0ULL};
        for (uint32_t r0 = 0U; r0 < rows; r0 += DwVector::kMaxRepeats) {
            const uint8_t cnt =
                static_cast<uint8_t>((rows - r0 < DwVector::kMaxRepeats) ? (rows - r0) : DwVector::kMaxRepeats);
            const uint32_t baseOff = r0 * W;
            Duplicate(shL[baseOff], static_cast<T>(0), lm, cnt, 1, rowStride);
            Duplicate(shR[baseOff + W - BLOCK], static_cast<T>(0), rm, cnt, 1, rowStride);
        }
    }
    ResetMask();
}

__aicore__ static inline void ZeroF32ByTemplate(const LocalTensor<float>& dst, const LocalTensor<float>& zero64,
                                                uint32_t count)
{
    uint32_t off = 0U;
    while (off < count) {
        const uint32_t rem = count - off;
        if (rem >= DwVector::kWordLanes) {
            const uint32_t reps = (rem / DwVector::kWordLanes > DwVector::kMaxRepeats) ? DwVector::kMaxRepeats
                                                                                       : (rem / DwVector::kWordLanes);
            Copy(dst[off], zero64, 64ULL, static_cast<uint8_t>(reps), CopyRepeatParams{1, 1, 8, 0});
            off += reps * DwVector::kWordLanes;
        } else {
            Copy(dst[off], zero64, static_cast<uint64_t>(rem), 1U, CopyRepeatParams{1, 1, 8, 0});
            off += rem;
        }
    }
    ResetMask();
}

__aicore__ static inline uint64_t DecodeUbBytes(int64_t tw)
{
    return static_cast<uint64_t>(tw) & DwBits::kLowWordMask;
}

// L1 留出 32 KiB；旧版 tiling 仅传 UB 时，L1/L0B 采用保守预算。
__aicore__ static inline uint64_t DecodeL1LimitBytes(int64_t tw)
{
    const uint64_t k = (static_cast<uint64_t>(tw) >> DwTile::kL1Shift) & DwBits::kLowHalfWordMask;
    return (k > DwTile::kL1ReserveKiB) ? ((k - DwTile::kL1ReserveKiB) * DwTile::kBytesPerKiB)
                                       : DwLimit::kFallbackL1Bytes;
}

__aicore__ static inline uint64_t DecodeL0bBytes(int64_t tw)
{
    const uint64_t k = (static_cast<uint64_t>(tw) >> DwTile::kL0bShift) & DwBits::kLowHalfWordMask;
    return (k > 0ULL) ? (k * DwTile::kBytesPerKiB) : DwTile::kFallbackL0bBytes;
}

#define DW_WAIT_EV2(EV, COND, ID0, ID1)                                                                                \
    do {                                                                                                               \
        if (COND) {                                                                                                    \
            WaitFlag<EV>(ID1);                                                                                         \
        } else {                                                                                                       \
            WaitFlag<EV>(ID0);                                                                                         \
        }                                                                                                              \
    } while (0)
#define DW_SET_EV2(EV, COND, ID0, ID1)                                                                                 \
    do {                                                                                                               \
        if (COND) {                                                                                                    \
            SetFlag<EV>(ID1);                                                                                          \
        } else {                                                                                                       \
            SetFlag<EV>(ID0);                                                                                          \
        }                                                                                                              \
    } while (0)
#define DW_WAIT_EV3(EV, S)                                                                                             \
    do {                                                                                                               \
        if ((S) == 0U) {                                                                                               \
            WaitFlag<EV>(EVENT_ID0);                                                                                   \
        } else if ((S) == 1U) {                                                                                        \
            WaitFlag<EV>(EVENT_ID1);                                                                                   \
        } else {                                                                                                       \
            WaitFlag<EV>(EVENT_ID2);                                                                                   \
        }                                                                                                              \
    } while (0)
#define DW_SET_EV3(EV, S)                                                                                              \
    do {                                                                                                               \
        if ((S) == 0U) {                                                                                               \
            SetFlag<EV>(EVENT_ID0);                                                                                    \
        } else if ((S) == 1U) {                                                                                        \
            SetFlag<EV>(EVENT_ID1);                                                                                    \
        } else {                                                                                                       \
            SetFlag<EV>(EVENT_ID2);                                                                                    \
        }                                                                                                              \
    } while (0)

template <event_t E0, event_t E1> struct StaticEvPair {
    __aicore__ inline event_t operator[](uint32_t i) const
    {
        return i ? E1 : E0;
    }
};
} // namespace NsDepthwiseConv2D
#endif
