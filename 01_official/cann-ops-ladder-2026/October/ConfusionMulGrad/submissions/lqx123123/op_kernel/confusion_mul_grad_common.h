/*!
 * \file confusion_mul_grad_common.h
 * \brief ConfusionMulGrad shared kernel primitives: 48-bit compensated summation, 48-bank conflict-free UB layout, and decoupled DMA helpers
 */

#ifndef CONFUSIONMULGRAD_COMMON_H
#define CONFUSIONMULGRAD_COMMON_H

#define K_MAX_SHAPE_DIM 0
#define L2_CACHE_HINT
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_mul_grad_tiling_data.h"
#include "confusion_mul_grad_tiling_key.h"

namespace NsConfusionMulGrad {

using namespace AscendC;

// =============================================================================
// 48-Bank / 16-BG conflict-free static UB slot constants (strictly within 192 KiB UB)
// =============================================================================
constexpr uint32_t UB_SLOT_F32_BYTES       = 18176U; // 35*512 + 256 (4544 floats)
constexpr uint32_t UB_SLOT_F16_BYTES       = 8704U;  // 17*512       (4352 half)
constexpr uint32_t UB_BIG28_F32_BYTES      = 28928U; // 56*512 + 256 (7232 floats, 28KiB 4KiB页对齐!)
constexpr uint32_t UB_BIG24_F32_BYTES      = 24832U; // 48*512 + 256 (6208 floats, 24KiB 4KiB页对齐!)
constexpr uint32_t UB_BIG_SLOT_F16_BYTES   = 10752U; // 21*512       (5376 half, 10KiB 单遍无重Cast!)
constexpr uint32_t UB_BIG_F32_FOR_F16      = 21248U; // 41*512 + 256 (5312 floats)
constexpr uint32_t UB_OUT1_BATCH_ELEMS     = 512U;   // FP16 批紧缩 (32*16h = 32B 对齐)
constexpr uint32_t UB_OUT1_F32_BATCH       = 128U;   // FP32 批紧缩 (16*8f = 512B 突发且 16 行对齐 GatherMask)
constexpr uint32_t UB_TILE4K_F32_BYTES     = 16640U; // 32*512 + 256 (4160 floats, 16KiB 4KiB页对齐 + BG错开)

__aicore__ inline uint32_t UnpackUsedCores(uint32_t meta) { return meta & 0xFFU; }
__aicore__ inline uint32_t UnpackFlags(uint32_t meta) { return (meta >> 8U) & 0xFFU; }
__aicore__ inline uint32_t UnpackParam3(uint32_t meta) { return (meta >> 16U) & 0xFFFFU; }

template <typename T>
__aicore__ inline constexpr uint32_t AlignElems32B()
{
    return (sizeof(T) == 2U) ? 16U : 8U;
}

__aicore__ inline uint32_t CeilAlignU32(uint32_t a, uint32_t b)
{
    return ((a + b - 1U) / b) * b;
}

__aicore__ inline uint64_t CeilAlignU64(uint64_t a, uint64_t b)
{
    return ((a + b - 1ULL) / b) * b;
}

__aicore__ inline void UltraFastInitVecState()
{
    constexpr uint64_t kResetCtrlBits = (3ULL << 6U) | (1ULL << 56U);
    set_ctrl(get_ctrl() & ~kResetCtrlBits);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void FastInitVecState()
{
    InitSocState();
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
}

// =============================================================================
// Streaming L2 Write-Allocate (RFO) Bypass for Large Contiguous 1D Stores:
//   - Keep read inputs and unaligned 2D stores in normal L2 mode for hardware prefetch & write-combining.
//   - Bypass L2 write-allocate on contiguous 32B-aligned 1D output0 stores when single-tile burst is
//     >= 28 KiB and total 4-tensor working set reaches >= 4x the 96 MiB shared L2 capacity (>= 384 MiB).
// =============================================================================
constexpr uint64_t CMG_L2_CAPACITY_BYTES       = 96ULL * 1024ULL * 1024ULL;
constexpr uint64_t CMG_L2_PIN_BUDGET_BYTES     = 92ULL * 1024ULL * 1024ULL;
constexpr uint64_t CMG_OUT0_NOALLOC_MIN_BYTES  = 4ULL * CMG_L2_CAPACITY_BYTES;
constexpr uint64_t CMG_OUT0_MID_MAX_BYTES      = 256ULL * 1024ULL * 1024ULL;
constexpr uint64_t CMG_OUT0_NOALLOC_TILE_BYTES = 28ULL * 1024ULL;

template <typename T>
__aicore__ inline uint32_t ConfigureCmgL2Cache(GlobalTensor<T>& gm0, GlobalTensor<T>& gm1,
                                               GlobalTensor<T>& gm1Nc, GlobalTensor<T>& gm2,
                                               GlobalTensor<T>& gm2Nc,
                                               GlobalTensor<T>& gmOut0, GlobalTensor<T>& gmOut0Nc,
                                               uint64_t inBytes, uint32_t usedCores,
                                               uint64_t tileBytes, uint32_t numTiles,
                                               uint32_t& pinTilesOut0, bool& bypassGm2,
                                               bool isContig1DOut0 = false,
                                               bool isContig1DRead = true,
                                               bool allowMidReadBypass = true)
{
    pinTilesOut0 = numTiles;
    bypassGm2 = false;
    const uint64_t ws4 = 4ULL * inBytes;
    const uint64_t safeCores = static_cast<uint64_t>((usedCores > 0U) ? usedCores : 1U);
    if (isContig1DOut0 && (tileBytes >= CMG_OUT0_NOALLOC_TILE_BYTES) &&
        (ws4 >= CMG_OUT0_NOALLOC_MIN_BYTES)) {
        if (isContig1DRead) {
            gm0.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            gm1.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            gm1Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            gm2.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            gm2Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        }
        gmOut0Nc.template SetL2CacheHint<CacheRwMode::WRITE>(CacheMode::CACHE_MODE_DISABLE);
        const uint64_t perCoreBudget = CMG_L2_PIN_BUDGET_BYTES / safeCores;
        const uint32_t budgetTiles = static_cast<uint32_t>(perCoreBudget / tileBytes);
        pinTilesOut0 = (budgetTiles < numTiles) ? budgetTiles : numTiles;
        return 0U;
    }
    if (allowMidReadBypass && (ws4 > CMG_L2_CAPACITY_BYTES) &&
        (ws4 <= CMG_OUT0_MID_MAX_BYTES) && (tileBytes > 0ULL)) {
        gm1Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gm2Nc.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        bypassGm2 = true;
        const uint64_t fixedBytes = 2ULL * inBytes + 3ULL * safeCores * tileBytes;
        const uint64_t remBudget =
            (CMG_L2_PIN_BUDGET_BYTES > fixedBytes) ? (CMG_L2_PIN_BUDGET_BYTES - fixedBytes) : 0ULL;
        const uint32_t budgetTiles1 = static_cast<uint32_t>((remBudget / safeCores) / tileBytes);
        return (budgetTiles1 < numTiles) ? budgetTiles1 : numTiles;
    }
    return numTiles;
}

template <typename T>
__aicore__ inline uint32_t ConfigureCmgL2Cache(GlobalTensor<T>& gm0, GlobalTensor<T>& gm1,
                                               GlobalTensor<T>& gm1Nc, GlobalTensor<T>& gm2,
                                               GlobalTensor<T>& gmOut0, GlobalTensor<T>& gmOut0Nc,
                                               uint64_t inBytes, uint32_t usedCores,
                                               uint64_t tileBytes, uint32_t numTiles,
                                               uint32_t& pinTilesOut0,
                                               bool isContig1DOut0 = false,
                                               bool isContig1DRead = true)
{
    bool dummyBypassGm2 = false;
    return ConfigureCmgL2Cache<T>(gm0, gm1, gm1Nc, gm2, gm2, gmOut0, gmOut0Nc,
                                  inBytes, usedCores, tileBytes, numTiles, pinTilesOut0, dummyBypassGm2,
                                  isContig1DOut0, isContig1DRead, false);
}

template <typename T>
__aicore__ inline uint32_t ConfigureCmgL2Cache(GlobalTensor<T>& gm0, GlobalTensor<T>& gm1,
                                               GlobalTensor<T>& gm1Nc, GlobalTensor<T>& gm2,
                                               GlobalTensor<T>& gmOut0,
                                               uint64_t inBytes, uint32_t usedCores,
                                               uint64_t tileBytes, uint32_t numTiles,
                                               bool isContig1DOut0 = false,
                                               bool isContig1DRead = true)
{
    uint32_t dummyOut0 = numTiles;
    bool dummyBypassGm2 = false;
    return ConfigureCmgL2Cache<T>(gm0, gm1, gm1Nc, gm2, gm2, gmOut0, gmOut0,
                                  inBytes, usedCores, tileBytes, numTiles, dummyOut0, dummyBypassGm2,
                                  isContig1DOut0, isContig1DRead, false);
}

// =============================================================================
// 统一安全 1D / 2D 搬运原语
// =============================================================================
template <typename T>
__aicore__ inline void Load1D(LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count, bool isAligned32B,
                              bool padZeroTail = false)
{
    if (isAligned32B && ((count & (AlignElems32B<T>() - 1U)) == 0U)) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams cp{};
        cp.blockCount = 1U;
        cp.blockLen = count * static_cast<uint32_t>(sizeof(T));
        cp.srcStride = 0U;
        cp.dstStride = 0U;
        cp.rsv = 0U;
        DataCopyPadExtParams<T> pp{};
        if (padZeroTail) {
            const uint32_t aligned = CeilAlignU32(count, AlignElems32B<T>());
            pp.isPad = true;
            pp.leftPadding = 0U;
            pp.rightPadding = static_cast<uint8_t>(aligned - count);
            pp.paddingValue = static_cast<T>(0);
        } else {
            pp.isPad = false;
            pp.leftPadding = 0U;
            pp.rightPadding = 0U;
            pp.paddingValue = static_cast<T>(0);
        }
        DataCopyPad(dst, src, cp, pp);
    }
}

template <typename T>
__aicore__ inline void Store1D(const GlobalTensor<T>& dst, LocalTensor<T>& src, uint32_t count, bool isAligned32B)
{
    if (isAligned32B && ((count & (AlignElems32B<T>() - 1U)) == 0U)) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams cp{};
        cp.blockCount = 1U;
        cp.blockLen = count * static_cast<uint32_t>(sizeof(T));
        cp.srcStride = 0U;
        cp.dstStride = 0U;
        cp.rsv = 0U;
        DataCopyPad(dst, src, cp);
    }
}

template <typename T>
__aicore__ inline void Load2D(LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t rows, uint32_t cols,
                              uint32_t srcGapBytes, uint32_t dstGapBlocks, uint8_t rightPadElems, bool padZero)
{
    DataCopyExtParams cp{};
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = cols * static_cast<uint32_t>(sizeof(T));
    cp.srcStride = srcGapBytes;
    cp.dstStride = dstGapBlocks;
    cp.rsv = 0U;
    DataCopyPadExtParams<T> pp{};
    pp.isPad = padZero;
    pp.leftPadding = 0U;
    pp.rightPadding = rightPadElems;
    pp.paddingValue = static_cast<T>(0);
    DataCopyPad(dst, src, cp, pp);
}

template <typename T>
__aicore__ inline void Store2D(const GlobalTensor<T>& dst, LocalTensor<T>& src, uint32_t rows, uint32_t cols,
                               uint32_t srcGapBlocks, uint32_t dstGapBytes)
{
    DataCopyExtParams cp{};
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = cols * static_cast<uint32_t>(sizeof(T));
    cp.srcStride = srcGapBlocks;
    cp.dstStride = dstGapBytes;
    cp.rsv = 0U;
    DataCopyPad(dst, src, cp);
}

// =============================================================================
// 48-bit Knuth TwoSum compensated summation primitives
// =============================================================================
__aicore__ inline void ScalarTwoSumAdd(float& hi, float& lo, float x)
{
    const float t = hi + x;
    const float v = t - hi;
    const float err = (hi - (t - v)) + (x - v);
    hi = t;
    lo += err;
}

__aicore__ inline void ScalarTwoSumMerge(float& hi, float& lo, float xHi, float xLo)
{
    ScalarTwoSumAdd(hi, lo, xHi);
    lo += xLo;
}

// 向量版 Knuth TwoSum: (accHi, accLo) += x，会覆写 x 作为临时缓冲；所有操作数须 32B 对齐
__aicore__ inline void VecTwoSumAddInPlace(LocalTensor<float>& accHi, LocalTensor<float>& accLo,
                                           LocalTensor<float>& x, LocalTensor<float>& scrT,
                                           LocalTensor<float>& scrV, uint32_t count)
{
    Add(scrT, accHi, x, count);
    PipeBarrier<PIPE_V>();
    Sub(scrV, scrT, accHi, count);
    PipeBarrier<PIPE_V>();
    Sub(x, x, scrV, count);
    PipeBarrier<PIPE_V>();
    Sub(scrV, scrT, scrV, count);
    PipeBarrier<PIPE_V>();
    Sub(accHi, accHi, scrV, count);
    PipeBarrier<PIPE_V>();
    Add(accHi, accHi, x, count);
    PipeBarrier<PIPE_V>();
    Add(accLo, accLo, accHi, count);
    PipeBarrier<PIPE_V>();
    Adds(accHi, scrT, 0.0f, count);
    PipeBarrier<PIPE_V>();
}

// 分块向量 TwoSum（支持任意长度 count <= 4160，复用 2048 临时槽，零额外 UB 开销）
__aicore__ inline void VecTwoSumAddChunked(LocalTensor<float>& accHi, LocalTensor<float>& accLo,
                                           LocalTensor<float>& x, LocalTensor<float>& scrT,
                                           LocalTensor<float>& scrV, uint32_t count, uint32_t chunkCap)
{
    for (uint32_t off = 0U; off < count; off += chunkCap) {
        const uint32_t step = (off + chunkCap <= count) ? chunkCap : (count - off);
        LocalTensor<float> aHi = accHi[off];
        LocalTensor<float> aLo = accLo[off];
        LocalTensor<float> xSub = x[off];
        VecTwoSumAddInPlace(aHi, aLo, xSub, scrT, scrV, step);
    }
}

// 将 curRows 行 [curRows, rowPitch] 逐行以 48-bit TwoSum 精确累入 (ubAccHi, ubAccLo)
__aicore__ inline void TwoSumRowsAccum(LocalTensor<float>& accHi, LocalTensor<float>& accLo,
                                       LocalTensor<float>& ubRows, uint32_t curRows, uint32_t rowPitch,
                                       uint32_t cols, LocalTensor<float>& scrT, LocalTensor<float>& scrV,
                                       uint32_t chunkCap)
{
    for (uint32_t r = 0U; r < curRows; ++r) {
        LocalTensor<float> rowSrc = ubRows[r * rowPitch];
        VecTwoSumAddChunked(accHi, accLo, rowSrc, scrT, scrV, cols, chunkCap);
    }
}

// 将任意切片 srcF[pos .. pos+take-1] 以 48-bit TwoSum 累入 512 宽向量累加器 + 标量尾 (覆写 srcF)
__aicore__ inline void TwoSumAccumSlice512(LocalTensor<float>& accHi512, LocalTensor<float>& accLo512,
                                           LocalTensor<float>& srcF, uint32_t pos, uint32_t take,
                                           LocalTensor<float>& scrT512, LocalTensor<float>& scrV512,
                                           float& tailHi, float& tailLo)
{
    uint32_t curPos = pos;
    uint32_t rem = take;

    const uint32_t lead = curPos & 7U;
    if (lead != 0U) {
        const uint32_t hLen = ((8U - lead) < rem) ? (8U - lead) : rem;
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t i = 0U; i < hLen; ++i) {
            ScalarTwoSumAdd(tailHi, tailLo, srcF.GetValue(curPos + i));
        }
        curPos += hLen;
        rem -= hLen;
    }

    while (rem >= 512U) {
        LocalTensor<float> sub = srcF[curPos];
        VecTwoSumAddInPlace(accHi512, accLo512, sub, scrT512, scrV512, 512U);
        curPos += 512U;
        rem -= 512U;
    }

    const uint32_t vecRem = rem & ~7U;
    if (vecRem > 0U) {
        LocalTensor<float> sub = srcF[curPos];
        VecTwoSumAddInPlace(accHi512, accLo512, sub, scrT512, scrV512, vecRem);
        curPos += vecRem;
        rem -= vecRem;
    }

    if (rem > 0U) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t i = 0U; i < rem; ++i) {
            ScalarTwoSumAdd(tailHi, tailLo, srcF.GetValue(curPos + i));
        }
    }
}

// 将 width (8/16/32/64/128/256/512) 宽 (accHi, accLo) 48-bit 折半归约为标量 (outHi, outLo)
__aicore__ inline void FinalizeTwoSumVec(LocalTensor<float>& accHi, LocalTensor<float>& accLo,
                                         LocalTensor<float>& scrT, LocalTensor<float>& scrV,
                                         uint32_t width, float tailHi, float tailLo,
                                         float& outHi, float& outLo)
{
    uint32_t w = width;
    while (w > 8U) {
        const uint32_t half = w >> 1U;
        LocalTensor<float> hiR = accHi[half];
        LocalTensor<float> loR = accLo[half];
        VecTwoSumAddInPlace(accHi, accLo, hiR, scrT, scrV, half);
        Add(accLo, accLo, loR, half);
        PipeBarrier<PIPE_V>();
        w = half;
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float sHi = tailHi;
    float sLo = tailLo;
    for (uint32_t i = 0U; i < 8U; ++i) {
        ScalarTwoSumMerge(sHi, sLo, accHi.GetValue(i), accLo.GetValue(i));
    }
    outHi = sHi;
    outLo = sLo;
}

// 单行精确 48-bit FP32 归约 (支持任意 count >= 1，自适应折半宽度，零 vcadd 截断误差!)
__aicore__ inline float ExactReduceRowF32(LocalTensor<float>& srcF, uint32_t count,
                                          LocalTensor<float>& accHi, LocalTensor<float>& accLo,
                                          LocalTensor<float>& scrT, LocalTensor<float>& scrV)
{
    if (count < 16U) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float hi = 0.0f, lo = 0.0f;
        for (uint32_t i = 0U; i < count; ++i) {
            ScalarTwoSumAdd(hi, lo, srcF.GetValue(i));
        }
        return hi + lo;
    }
    const uint32_t width = (count >= 512U) ? 512U : ((count >= 128U) ? 128U : ((count >= 32U) ? 32U : 8U));
    Duplicate<float>(accHi, 0.0f, width);
    Duplicate<float>(accLo, 0.0f, width);
    PipeBarrier<PIPE_V>();

    uint32_t pos = 0U;
    uint32_t rem = count;
    while (rem >= width) {
        LocalTensor<float> sub = srcF[pos];
        VecTwoSumAddInPlace(accHi, accLo, sub, scrT, scrV, width);
        pos += width;
        rem -= width;
    }
    const uint32_t vecRem = rem & ~7U;
    if (vecRem > 0U) {
        LocalTensor<float> sub = srcF[pos];
        VecTwoSumAddInPlace(accHi, accLo, sub, scrT, scrV, vecRem);
        pos += vecRem;
        rem -= vecRem;
    }
    float tailHi = 0.0f, tailLo = 0.0f;
    if (rem > 0U) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t i = 0U; i < rem; ++i) {
            ScalarTwoSumAdd(tailHi, tailLo, srcF.GetValue(pos + i));
        }
    }
    float outHi = 0.0f, outLo = 0.0f;
    FinalizeTwoSumVec(accHi, accLo, scrT, scrV, width, tailHi, tailLo, outHi, outLo);
    return outHi + outLo;
}

// =============================================================================
// 16-lane Radix-16 cascade row summation primitives (pure PIPE_V, zero stack frame)
// =============================================================================
__aicore__ inline void AtenRadix16FullTile4096(LocalTensor<float>& ubLvl1, LocalTensor<float>& src4096,
                                               LocalTensor<float>& ubCur256, LocalTensor<float>& ubLvl0,
                                               bool firstTileOfRow)
{
    BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, 32U, 32U};
    Add(ubCur256, src4096, src4096[16], 16ULL, 16U, rpInit);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, 32U};
    for (uint32_t q = 2U; q < 16U; ++q) {
        Add(ubCur256, ubCur256, src4096[q * 16U], 16ULL, 16U, rpAcc);
        PipeBarrier<PIPE_V>();
    }
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);

    Adds(ubLvl0, ubCur256, 0.0f, 16);
    PipeBarrier<PIPE_V>();
    for (uint32_t b = 1U; b < 16U; ++b) {
        Add(ubLvl0, ubLvl0, ubCur256[b * 16U], 16);
        PipeBarrier<PIPE_V>();
    }
    if (firstTileOfRow) {
        Adds(ubLvl1, ubLvl0, 0.0f, 16);
    } else {
        Add(ubLvl1, ubLvl1, ubLvl0, 16);
    }
    PipeBarrier<PIPE_V>();
}

// 将单行/尾块 srcRow[0..count-1] (其中 [count..CeilAlign(count,16)-1] 已置 0.0f, count <= 4352)
// 归约为 16-lane 累加向量 dstTot16[0..15]
__aicore__ inline void AtenRadix16ShortRowTo16Lanes(LocalTensor<float>& dstTot16, LocalTensor<float>& srcRow,
                                                    uint32_t count, LocalTensor<float>& ubCur256,
                                                    LocalTensor<float>& ubLvl0, LocalTensor<float>& ubRem16)
{
    if (count > 4096U) {
        AtenRadix16FullTile4096(dstTot16, srcRow, ubCur256, ubLvl0, true);
        const uint32_t remCnt = count - 4096U;
        const uint32_t num16 = CeilAlignU32(remCnt, 16U) >> 4U;
        Adds(ubRem16, srcRow[4096], 0.0f, 16);
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 1U; q < num16; ++q) {
            Add(ubRem16, ubRem16, srcRow[4096U + q * 16U], 16);
            PipeBarrier<PIPE_V>();
        }
        Add(dstTot16, ubRem16, dstTot16, 16);
        PipeBarrier<PIPE_V>();
        return;
    }

    const uint32_t fullBlk = count >> 8U;
    const uint32_t remCnt = count & 255U;
    if (fullBlk > 0U) {
        BinaryRepeatParams rpInit{1U, 1U, 1U, 2U, 32U, 32U};
        Add(ubCur256, srcRow, srcRow[16], 16ULL, static_cast<uint8_t>(fullBlk), rpInit);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams rpAcc{1U, 1U, 1U, 2U, 2U, 32U};
        for (uint32_t q = 2U; q < 16U; ++q) {
            Add(ubCur256, ubCur256, srcRow[q * 16U], 16ULL, static_cast<uint8_t>(fullBlk), rpAcc);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);

        Adds(ubLvl0, ubCur256, 0.0f, 16);
        PipeBarrier<PIPE_V>();
        for (uint32_t b = 1U; b < fullBlk; ++b) {
            Add(ubLvl0, ubLvl0, ubCur256[b * 16U], 16);
            PipeBarrier<PIPE_V>();
        }
    }

    if (remCnt > 0U) {
        const uint32_t baseOff = fullBlk << 8U;
        const uint32_t num16 = CeilAlignU32(remCnt, 16U) >> 4U;
        Adds(ubRem16, srcRow[baseOff], 0.0f, 16);
        PipeBarrier<PIPE_V>();
        for (uint32_t q = 1U; q < num16; ++q) {
            Add(ubRem16, ubRem16, srcRow[baseOff + q * 16U], 16);
            PipeBarrier<PIPE_V>();
        }
        if (fullBlk > 0U) {
            Add(dstTot16, ubRem16, ubLvl0, 16);
        } else {
            Adds(dstTot16, ubRem16, 0.0f, 16);
        }
        PipeBarrier<PIPE_V>();
    } else {
        Adds(dstTot16, ubLvl0, 0.0f, 16);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void ExtractAtenQuarterLaneBatch(LocalTensor<float>& vDst, LocalTensor<float>& ubTot16,
                                                   uint8_t pat1, LocalTensor<float>& uTmp,
                                                   LocalTensor<float>& c0, LocalTensor<float>& c1,
                                                   LocalTensor<float>& c2, LocalTensor<float>& c3,
                                                   uint32_t kAln16)
{
    uint64_t rsvdCnt = 0ULL;
    GatherMaskParams gm1;
    gm1.src0BlockStride = 1U;
    gm1.repeatTimes = static_cast<uint16_t>(kAln16 >> 2U);
    gm1.src0RepeatStride = 8U;
    gm1.src1RepeatStride = 0U;
    GatherMask(uTmp, ubTot16, pat1, false, 0U, gm1, rsvdCnt);
    PipeBarrier<PIPE_V>();

    GatherMaskParams gm2;
    gm2.src0BlockStride = 1U;
    gm2.repeatTimes = static_cast<uint16_t>(kAln16 >> 4U);
    gm2.src0RepeatStride = 8U;
    gm2.src1RepeatStride = 0U;
    GatherMask(c0, uTmp, static_cast<uint8_t>(3U), false, 0U, gm2, rsvdCnt);
    GatherMask(c1, uTmp, static_cast<uint8_t>(4U), false, 0U, gm2, rsvdCnt);
    GatherMask(c2, uTmp, static_cast<uint8_t>(5U), false, 0U, gm2, rsvdCnt);
    GatherMask(c3, uTmp, static_cast<uint8_t>(6U), false, 0U, gm2, rsvdCnt);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    Add(c0, c0, c1, kAln16);
    PipeBarrier<PIPE_V>();
    Add(c0, c0, c2, kAln16);
    PipeBarrier<PIPE_V>();
    Add(vDst, c0, c3, kAln16);
    PipeBarrier<PIPE_V>();
}

// 批量将 count (1..128) 行的 16-lane 向量精确按 ((t0..3+t4..7)+t8..11)+t12..15 -> ((v0+v1)+v2)+v3 折叠为标量
// ubWork 至少需 1408 floats (5632 B)
__aicore__ inline void BatchFoldTot16ToScalarF32(LocalTensor<float>& dstOut1F, LocalTensor<float>& ubTot16,
                                                 LocalTensor<float>& ubWork, uint32_t count)
{
    const uint32_t kAln16 = CeilAlignU32(count, 16U);
    if (kAln16 > count) {
        Duplicate<float>(ubTot16[count * 16U], 0.0f, (kAln16 - count) * 16U);
        PipeBarrier<PIPE_V>();
    }
    LocalTensor<float> uTmp = ubWork[0];
    LocalTensor<float> c0 = ubWork[512];
    LocalTensor<float> c1 = ubWork[640];
    LocalTensor<float> c2 = ubWork[768];
    LocalTensor<float> c3 = ubWork[896];
    LocalTensor<float> v1 = ubWork[1024];
    LocalTensor<float> v2 = ubWork[1152];
    LocalTensor<float> v3 = ubWork[1280];

    ExtractAtenQuarterLaneBatch(dstOut1F, ubTot16, 3U, uTmp, c0, c1, c2, c3, kAln16);
    ExtractAtenQuarterLaneBatch(v1, ubTot16, 4U, uTmp, c0, c1, c2, c3, kAln16);
    ExtractAtenQuarterLaneBatch(v2, ubTot16, 5U, uTmp, c0, c1, c2, c3, kAln16);
    ExtractAtenQuarterLaneBatch(v3, ubTot16, 6U, uTmp, c0, c1, c2, c3, kAln16);

    Add(dstOut1F, dstOut1F, v1, kAln16);
    PipeBarrier<PIPE_V>();
    Add(dstOut1F, dstOut1F, v2, kAln16);
    PipeBarrier<PIPE_V>();
    Add(dstOut1F, dstOut1F, v3, kAln16);
    PipeBarrier<PIPE_V>();
}

// Power-of-two vector halving reduction for compact single-core ALL_SMALL<float>
__aicore__ inline uint32_t Pow2FoldWidth(uint32_t count)
{
    if (count >= 8192U) return 4096U;
    if (count >= 4096U) return 2048U;
    if (count >= 2048U) return 1024U;
    if (count >= 1024U) return 512U;
    if (count >= 512U) return 256U;
    if (count >= 256U) return 128U;
    return 64U;
}

__aicore__ inline void Pow2FoldReduceF32InPlace(LocalTensor<float>& dstSlot32B, LocalTensor<float>& srcF,
                                                uint32_t count)
{
    if (count <= 64U) {
        WholeReduceSum<float>(dstSlot32B, srcF, static_cast<int32_t>(count), 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    const uint32_t W = Pow2FoldWidth(count);
    uint32_t pos = W;
    while (pos + W <= count) {
        Add(srcF, srcF, srcF[pos], W);
        PipeBarrier<PIPE_V>();
        pos += W;
    }
    if (pos < count) {
        Add(srcF, srcF, srcF[pos], count - pos);
        PipeBarrier<PIPE_V>();
    }
    uint32_t w = W;
    while (w > 64U) {
        const uint32_t h = w >> 1U;
        Add(srcF, srcF, srcF[h], h);
        PipeBarrier<PIPE_V>();
        w = h;
    }
    WholeReduceSum<float>(dstSlot32B, srcF, 64, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
}

// 仅在 ubRows 内将 curRows 行原位树形折半归约至第 0 行 ubRows[0..cols-1]
__aicore__ inline void FoldRowsInPlace(LocalTensor<float>& ubRows, uint32_t curRows,
                                       uint32_t rowPitch, uint32_t cols)
{
    uint32_t remR = curRows;
    while (remR > 1U) {
        const uint32_t halfR = remR >> 1U;
        for (uint32_t r = 0U; r < halfR; ++r) {
            Add(ubRows[r * rowPitch], ubRows[r * rowPitch], ubRows[(r + halfR) * rowPitch], cols);
        }
        if ((remR & 1U) != 0U) {
            PipeBarrier<PIPE_V>();
            Add(ubRows, ubRows, ubRows[(remR - 1U) * rowPitch], cols);
        }
        PipeBarrier<PIPE_V>();
        remR = halfR;
    }
}

// 树形折半行累加 (COL 路径高速累加)
__aicore__ inline void TreeFoldRowsAdd(LocalTensor<float>& ubAcc, LocalTensor<float>& ubRows,
                                       uint32_t curRows, uint32_t rowPitch, uint32_t cols, bool initAcc)
{
    FoldRowsInPlace(ubRows, curRows, rowPitch, cols);
    if (initAcc) {
        Adds(ubAcc, ubRows, 0.0f, cols);
    } else {
        Add(ubAcc, ubAcc, ubRows, cols);
    }
    PipeBarrier<PIPE_V>();
}

// =============================================================================
// FP32 hierarchical block-tree reduction primitives for FP16 inputs
// =============================================================================
__aicore__ inline void ReduceSumF32ToSlot(LocalTensor<float>& dstSlot, LocalTensor<float>& srcF,
                                          LocalTensor<float>& tmpF, uint32_t count)
{
    if (count <= 64U) {
        WholeReduceSum<float>(dstSlot, srcF, static_cast<int32_t>(count), 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    LocalTensor<float> tmpA = tmpF;
    LocalTensor<float> tmpB = tmpF[1024];
    const uint32_t fullReps = count >> 6U;
    const uint32_t rem = count & 63U;
    uint32_t srcOff = 0U;
    uint32_t dstOff = 0U;
    uint32_t leftReps = fullReps;
    while (leftReps > 0U) {
        const uint32_t step = (leftReps > 255U) ? 255U : leftReps;
        BlockReduceSum<float>(tmpA[dstOff], srcF[srcOff], static_cast<int32_t>(step), 64, 1, 1, 8);
        srcOff += step * 64U;
        dstOff += step * 8U;
        leftReps -= step;
    }
    uint32_t curCnt = dstOff;
    if (rem > 0U) {
        WholeReduceSum<float>(tmpA[curCnt], srcF[srcOff], static_cast<int32_t>(rem), 1, 1, 1, 8);
        curCnt += 1U;
    }
    PipeBarrier<PIPE_V>();

    bool srcIsA = true;
    while (curCnt > 64U) {
        LocalTensor<float> curSrc = srcIsA ? tmpA : tmpB;
        LocalTensor<float> curDst = srcIsA ? tmpB : tmpA;
        const uint32_t fReps = curCnt >> 6U;
        const uint32_t rTail = curCnt & 63U;
        BlockReduceSum<float>(curDst, curSrc, static_cast<int32_t>(fReps), 64, 1, 1, 8);
        uint32_t nextCnt = fReps * 8U;
        if (rTail > 0U) {
            WholeReduceSum<float>(curDst[nextCnt], curSrc[fReps * 64U], static_cast<int32_t>(rTail), 1, 1, 1, 8);
            nextCnt += 1U;
        }
        PipeBarrier<PIPE_V>();
        curCnt = nextCnt;
        srcIsA = !srcIsA;
    }
    LocalTensor<float> finalSrc = srcIsA ? tmpA : tmpB;
    WholeReduceSum<float>(dstSlot, finalSrc, static_cast<int32_t>(curCnt), 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
}

// 支持任意非 32B 对齐起止区间 [pos, pos + take) 的高速 FP32 归约 (用于 FP16 滑窗, dst/scratch 须 32B 对齐)
__aicore__ inline void ReduceSubSliceF32(LocalTensor<float>& dstSlot, LocalTensor<float>& srcF,
                                         uint32_t pos, uint32_t take,
                                         LocalTensor<float>& tmpF, LocalTensor<float>& scratchSlot)
{
    const uint32_t lead = pos & 7U;
    uint32_t bodyPos = pos;
    uint32_t bodyLen = take;
    bool hasHead = false;
    if (lead != 0U) {
        const uint32_t posAl = pos & ~7U;
        const uint32_t hLen = ((8U - lead) < take) ? (8U - lead) : take;
        uint64_t maskArr[2] = {(((1ULL << hLen) - 1ULL) << lead), 0ULL};
        LocalTensor<float> headSrc = srcF[posAl];
        WholeReduceSum<float>(dstSlot, headSrc, maskArr, 1, 1, 1, 8);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
        bodyPos = posAl + 8U;
        bodyLen = take - hLen;
        hasHead = true;
    }
    if (bodyLen > 0U) {
        LocalTensor<float> bodySrc = srcF[bodyPos];
        LocalTensor<float>& outSlot = hasHead ? scratchSlot : dstSlot;
        ReduceSumF32ToSlot(outSlot, bodySrc, tmpF, bodyLen);
        if (hasHead) {
            Add(dstSlot, dstSlot, scratchSlot, 1);
            PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void BatchReduceRows64(LocalTensor<float>& dstRowSums, LocalTensor<float>& srcF,
                                         LocalTensor<float>& tmpF, uint32_t rows, uint32_t rowPitch64)
{
    if (rowPitch64 == 64U) {
        WholeReduceSum<float>(dstRowSums, srcF, 64, static_cast<int32_t>(rows), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    const uint32_t repsPerRow = rowPitch64 >> 6U;
    const uint32_t totalReps = rows * repsPerRow;
    BlockReduceSum<float>(tmpF, srcF, static_cast<int32_t>(totalReps), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    const uint32_t colReduced = rowPitch64 >> 3U;
    const uint32_t srcRepStride = colReduced >> 3U;
    WholeReduceSum<float>(dstRowSums, tmpF, static_cast<int32_t>(colReduced), static_cast<int32_t>(rows),
                          1, 1, static_cast<int32_t>(srcRepStride));
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void CompactEvenSlotsF32(LocalTensor<float>& dst, LocalTensor<float>& srcPair, uint32_t cnt)
{
    const uint32_t totalPairsElems = cnt * 2U;
    const uint16_t reps = static_cast<uint16_t>((totalPairsElems + 63U) >> 6U);
    uint64_t rsvdCnt = 0ULL;
    GatherMaskParams gmParams;
    gmParams.src0BlockStride = 1U;
    gmParams.repeatTimes = reps;
    gmParams.src0RepeatStride = 8U;
    gmParams.src1RepeatStride = 0U;
    GatherMask(dst, srcPair, static_cast<uint8_t>(1U), false, 0U, gmParams, rsvdCnt);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildMiniGatherTable(LocalTensor<uint32_t>& ubGatherIdx,
                                            uint32_t maxRows, uint32_t N, uint32_t miniPitch,
                                            uint32_t blkSumStart, uint32_t sentinelByteOff)
{
    const uint32_t totalIdx = maxRows * miniPitch;
    Duplicate<uint32_t>(ubGatherIdx, sentinelByteOff, totalIdx);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    for (uint32_t r = 0U; r < maxRows; ++r) {
        const uint32_t L = r * N;
        const uint32_t R = L + N;
        uint32_t dstPos = r * miniPitch;
        if (N < 16U) {
            for (uint32_t i = L; i < R; ++i) {
                ubGatherIdx.SetValue(dstPos++, i * 4U);
            }
        } else {
            const uint32_t firstFullBlk = (L + 7U) >> 3U;
            const uint32_t headEnd = firstFullBlk << 3U;
            const uint32_t endFullBlk = R >> 3U;
            const uint32_t tailStart = endFullBlk << 3U;
            for (uint32_t i = L; i < headEnd; ++i) {
                ubGatherIdx.SetValue(dstPos++, i * 4U);
            }
            for (uint32_t b = firstFullBlk; b < endFullBlk; ++b) {
                ubGatherIdx.SetValue(dstPos++, (blkSumStart + b) * 4U);
            }
            for (uint32_t i = tailStart; i < R; ++i) {
                ubGatherIdx.SetValue(dstPos++, i * 4U);
            }
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void BatchReduceMiniRows(LocalTensor<float>& dstRowSums, LocalTensor<float>& srcF,
                                           LocalTensor<float>& tmpF, uint32_t rows, uint32_t miniPitch)
{
    if (miniPitch <= 64U) {
        WholeReduceSum<float>(dstRowSums, srcF, static_cast<int32_t>(miniPitch), static_cast<int32_t>(rows),
                              1, 1, static_cast<int32_t>(miniPitch >> 3U));
        PipeBarrier<PIPE_V>();
        return;
    }
    BlockReduceSum<float>(tmpF, srcF, static_cast<int32_t>(rows * 2U), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum<float>(dstRowSums, tmpF, 16, static_cast<int32_t>(rows), 1, 1, 2);
    PipeBarrier<PIPE_V>();
}

// =============================================================================
// 常用 3 路 MTE2 加载辅助函数 (含解耦 MTE3_MTE2 的 1D 大突发加载!)
// =============================================================================
template <typename T>
__aicore__ inline void IssueRowLoad(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                    const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1, const GlobalTensor<T>& gm2,
                                    uint64_t elemOff, uint32_t curRows, uint32_t N,
                                    bool direct1D, bool padZeroTailBC, uint32_t dstGapBlocks, uint8_t rightPadElems,
                                    uint32_t slot)
{
    if (direct1D) {
        const uint32_t cnt = curRows * N;
        DataCopy(ubA, gm0[elemOff], cnt);
        DataCopy(ubB, gm1[elemOff], cnt);
        DataCopy(ubC, gm2[elemOff], cnt);
    } else if (curRows == 1U && dstGapBlocks == 0U) {
        Load1D<T>(ubA, gm0[elemOff], N, false, false);
        Load1D<T>(ubB, gm1[elemOff], N, false, padZeroTailBC);
        Load1D<T>(ubC, gm2[elemOff], N, false, padZeroTailBC);
    } else {
        Load2D<T>(ubA, gm0[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, false);
        Load2D<T>(ubB, gm1[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, padZeroTailBC);
        Load2D<T>(ubC, gm2[elemOff], curRows, N, 0U, dstGapBlocks, rightPadElems, padZeroTailBC);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

template <typename T>
__aicore__ inline void Issue1DLoad3(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                    const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1, const GlobalTensor<T>& gm2,
                                    uint64_t elemOff, uint32_t cnt, bool aligned32B, uint32_t slot,
                                    bool padZeroTailBC = false)
{
    Load1D<T>(ubA, gm0[elemOff], cnt, aligned32B, false);
    Load1D<T>(ubB, gm1[elemOff], cnt, aligned32B, padZeroTailBC);
    Load1D<T>(ubC, gm2[elemOff], cnt, aligned32B, padZeroTailBC);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

// 解耦加载：先加载无需等 MTE3 的 ubB/ubC，再等 MTE3_MTE2 后加载 ubA，最大化 MTE2/MTE3 并行度!
template <typename T>
__aicore__ inline void Issue1DLoad3Decoupled(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                             const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1,
                                             const GlobalTensor<T>& gm2,
                                             uint64_t elemOff, uint32_t cnt, bool aligned32B,
                                             bool waitMte3ForA, uint32_t slot,
                                             bool padZeroTailBC = false)
{
    Load1D<T>(ubB, gm1[elemOff], cnt, aligned32B, padZeroTailBC);
    Load1D<T>(ubC, gm2[elemOff], cnt, aligned32B, padZeroTailBC);
    if (waitMte3ForA) {
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
    }
    Load1D<T>(ubA, gm0[elemOff], cnt, aligned32B, false);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

template <typename T>
__aicore__ inline void IssueColMainLoad3(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                         const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1,
                                         const GlobalTensor<T>& gm2,
                                         uint64_t elemOff, uint32_t curRows, uint32_t N,
                                         bool row32Aligned, uint32_t slot)
{
    if (row32Aligned) {
        const uint32_t cnt = curRows * N;
        DataCopy(ubA, gm0[elemOff], cnt);
        DataCopy(ubB, gm1[elemOff], cnt);
        DataCopy(ubC, gm2[elemOff], cnt);
    } else {
        Load2D<T>(ubA, gm0[elemOff], curRows, N, 0U, 0U, 0U, false);
        Load2D<T>(ubB, gm1[elemOff], curRows, N, 0U, 0U, 0U, false);
        Load2D<T>(ubC, gm2[elemOff], curRows, N, 0U, 0U, 0U, false);
    }
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

template <typename T>
__aicore__ inline void IssueCol2DLoad3(LocalTensor<T>& ubA, LocalTensor<T>& ubB, LocalTensor<T>& ubC,
                                       const GlobalTensor<T>& gm0, const GlobalTensor<T>& gm1,
                                       const GlobalTensor<T>& gm2,
                                       uint64_t elemOff, uint32_t curRows, uint32_t curCols,
                                       uint32_t gapBytes, uint32_t slot)
{
    Load2D<T>(ubA, gm0[elemOff], curRows, curCols, gapBytes, 0U, 0U, false);
    Load2D<T>(ubB, gm1[elemOff], curRows, curCols, gapBytes, 0U, 0U, false);
    Load2D<T>(ubC, gm2[elemOff], curRows, curCols, gapBytes, 0U, 0U, false);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

__aicore__ inline uint64_t ColRowSplitSlotAddr(uint32_t k, uint32_t baseRows, uint32_t extraRows,
                                               uint32_t holdRows, uint32_t N, uint32_t elemBytes)
{
    const uint32_t kRowStart = k * baseRows + ((k < extraRows) ? k : extraRows);
    const uint32_t kRows = baseRows + ((k < extraRows) ? 1U : 0U);
    const uint32_t kHoldStart = kRowStart + kRows - holdRows;
    return CeilAlignU64(static_cast<uint64_t>(kHoldStart) * static_cast<uint64_t>(N) *
                        static_cast<uint64_t>(elemBytes), 32ULL);
}

} // namespace NsConfusionMulGrad

#endif
