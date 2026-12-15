#ifndef CT2D_POLYPHASE_MIX_H
#define CT2D_POLYPHASE_MIX_H

#include "kernel_operator.h"
#include "conv_transpose2_d_tiling_data.h"
#include "ct2d_aiv_fast.h"

namespace NsConvTranspose2D {

using namespace AscendC;

static constexpr IsResetLoad3dConfig LOAD3D_NO_RESET = {false, false};

__aicore__ inline bool UsesShortAccumulator(uint32_t rows, uint32_t channels)
{
    return rows * channels <= 10U * 16U * 16U;
}

__aicore__ inline void GetBalancedSlice(
    uint32_t total, uint32_t parts, uint32_t idx, uint32_t& start, uint32_t& count)
{
    const uint32_t base = total / parts;
    const uint32_t rem = total % parts;
    start = idx * base + (idx < rem ? idx : rem);
    count = base + (idx < rem ? 1U : 0U);
}

struct AivOutPipeState {
    uint32_t outCounter = 0U;
    uint32_t pLoadCounter = 0U;
    uint32_t tileCounter = 0U;
};

__aicore__ inline void SplitCgAndWorker(
    uint32_t aicIdx, uint32_t numCoGroups, uint32_t& cgIdx, uint32_t& workerInCg)
{
    if (numCoGroups == 1U) {
        cgIdx = 0U;
        workerInCg = aicIdx;
    } else if (numCoGroups == 2U) {
        cgIdx = aicIdx & 1U;
        workerInCg = aicIdx >> 1U;
    } else {
        workerInCg = aicIdx / numCoGroups;
        cgIdx = aicIdx - workerInCg * numCoGroups;
    }
}

struct HwPhaseDesc {
    uint8_t fH;
    uint8_t fW;
    uint8_t fHW;
    uint8_t dilH;
    uint8_t dilW;
    uint8_t padL;
    uint8_t padR;
    int16_t padTGlobal;
    uint16_t kTotal;
    uint32_t wPhaseElems;
    uint32_t wPhaseOff;
    uint8_t tapKIdx[25];
};

struct HwSplitGeom {
    uint32_t uStride;
    uint32_t numPhases;
    uint32_t qH;
    uint32_t qW;
    uint32_t bN;
    uint32_t totalWElemsPerCg;
    uint32_t totalWElemsAligned;
    uint8_t phaseOrder[4];
    HwPhaseDesc phases[4];
};

__aicore__ inline uint32_t ComputeMode3Wave1C1(
    uint32_t C1_in, uint32_t w0C1, uint32_t c1Win, uint32_t c1Align)
{
    const uint32_t rem = C1_in - w0C1;
    const uint32_t halfAligned = (rem >> 1U) & ~(c1Align - 1U);
    return (halfAligned >= c1Align && (rem - halfAligned) <= c1Win) ? halfAligned : c1Win;
}

template <uint32_t U_STRIDE>
__aicore__ inline void BuildHwSplitGeom(const ConvTranspose2DTilingData& td, HwSplitGeom& g)
{
    g.uStride = U_STRIDE;
    g.bN = td.maxCoSub;
    if constexpr (U_STRIDE == 1U) {
        g.numPhases = 1U;
        g.qH = td.H_out;
        g.qW = td.W_out;
        g.phaseOrder[0U] = 0U;
        HwPhaseDesc& pd = g.phases[0U];
        const uint32_t K2 = td.kH * td.kW;
        const int32_t dil = static_cast<int32_t>(td.dilation);
        const int32_t pad = static_cast<int32_t>(td.padding);
        pd.fH = static_cast<uint8_t>(td.kH);
        pd.fW = static_cast<uint8_t>(td.kW);
        pd.fHW = static_cast<uint8_t>(K2);
        pd.dilH = static_cast<uint8_t>(td.dilation);
        pd.dilW = static_cast<uint8_t>(td.dilation);
        const int32_t pL = (static_cast<int32_t>(td.kW) - 1) * dil - pad;
        const int32_t pR = static_cast<int32_t>(td.W_out) + (static_cast<int32_t>(td.kW) - 1) * dil -
                           static_cast<int32_t>(td.W_in) - pL;
        pd.padL = static_cast<uint8_t>(pL);
        pd.padR = static_cast<uint8_t>(pR);
        pd.padTGlobal = static_cast<int16_t>((static_cast<int32_t>(td.kH) - 1) * dil - pad);
        pd.kTotal = static_cast<uint16_t>(td.C_in * K2);
        pd.wPhaseElems = static_cast<uint32_t>(pd.kTotal) * g.bN;
        pd.wPhaseOff = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < K2; ++t) {
            pd.tapKIdx[t] = static_cast<uint8_t>(K2 - 1U - t);
        }
        g.totalWElemsPerCg = pd.wPhaseElems;
        g.totalWElemsAligned = (pd.wPhaseElems + 255U) & ~255U;
        return;
    } else {
        if (td.kH == 3U && td.kW == 3U && td.padding == 1U && td.dilation == 1U) {
            g.numPhases = 4U;
            g.qH = (td.H_out + 1U) >> 1U;
            g.qW = (td.W_out + 1U) >> 1U;
            const uint8_t pR0 = static_cast<uint8_t>(static_cast<int32_t>(g.qW) - static_cast<int32_t>(td.W_in));
            const uint8_t pR1 = static_cast<uint8_t>(static_cast<int32_t>(g.qW) + 1 - static_cast<int32_t>(td.W_in));
            const uint32_t cBN = td.C_in * g.bN;
            constexpr uint32_t kSpec[4] = {0x00010101U, 0x01020201U, 0x03020102U, 0x05040202U};
            constexpr uint32_t kTaps[4] = {0x00000004U, 0x00000305U, 0x00000107U, 0x00020608U};
#pragma clang loop unroll(disable)
            for (uint32_t p = 0U; p < 4U; ++p) {
                const uint32_t sp = kSpec[p];
                const uint32_t tp = kTaps[p];
                const uint32_t fHW = (sp >> 16U) & 0xFFU;
                HwPhaseDesc& pd = g.phases[p];
                pd.fH = static_cast<uint8_t>(sp & 0xFFU);
                pd.fW = static_cast<uint8_t>((sp >> 8U) & 0xFFU);
                pd.fHW = static_cast<uint8_t>(fHW);
                pd.dilH = 1U;
                pd.dilW = 1U;
                pd.padL = 0U;
                pd.padR = ((p & 1U) != 0U) ? pR1 : pR0;
                pd.padTGlobal = 0;
                pd.kTotal = static_cast<uint16_t>(td.C_in * fHW);
                pd.wPhaseElems = cBN * fHW;
                pd.wPhaseOff = cBN * (sp >> 24U);
                pd.tapKIdx[0U] = static_cast<uint8_t>(tp & 0xFFU);
                pd.tapKIdx[1U] = static_cast<uint8_t>((tp >> 8U) & 0xFFU);
                pd.tapKIdx[2U] = static_cast<uint8_t>((tp >> 16U) & 0xFFU);
                pd.tapKIdx[3U] = static_cast<uint8_t>((tp >> 24U) & 0xFFU);
            }
            g.phaseOrder[0U] = 3U; g.phaseOrder[1U] = 1U; g.phaseOrder[2U] = 2U; g.phaseOrder[3U] = 0U;
            g.totalWElemsPerCg = cBN * 9U;
            g.totalWElemsAligned = (cBN * 9U + 255U) & ~255U;
            return;
        }

        g.numPhases = 4U;
        g.qH = (td.H_out + 1U) >> 1U;
        g.qW = (td.W_out + 1U) >> 1U;

        const int32_t pad = static_cast<int32_t>(td.padding);
        const int32_t dil = static_cast<int32_t>(td.dilation);

        uint8_t splitK[2][2] = {{0, 0}, {0, 0}};
        uint8_t kMap[2][2][8];
        int16_t pFirst[2][2] = {{0, 0}, {0, 0}};

#pragma clang loop unroll(disable)
        for (uint32_t dim = 0U; dim < 2U; ++dim) {
            const int32_t kLim = static_cast<int32_t>((dim == 0U) ? td.kH : td.kW) - 1;
#pragma clang loop unroll(disable)
            for (uint32_t p = 0U; p < 2U; ++p) {
                uint8_t cnt = 0U;
#pragma clang loop unroll(disable)
                for (int32_t k = kLim; k >= 0; --k) {
                    const int32_t num = k * dil - pad - static_cast<int32_t>(p);
                    if ((num & 1) == 0) {
                        kMap[dim][p][cnt++] = static_cast<uint8_t>(k);
                    }
                }
                splitK[dim][p] = cnt;
                const uint32_t p0 = static_cast<uint32_t>(
                    static_cast<int32_t>(kMap[dim][p][0]) * dil - pad - static_cast<int32_t>(p)) >> 1U;
                pFirst[dim][p] = static_cast<int16_t>(p0);
            }
        }

        uint32_t wOff = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t pIdx = 0U; pIdx < 4U; ++pIdx) {
            const uint32_t ph = pIdx >> 1U;
            const uint32_t pw = pIdx & 1U;
            g.phaseOrder[pIdx] = static_cast<uint8_t>(pIdx);
            HwPhaseDesc& pd = g.phases[pIdx];
            pd.fH = splitK[0][ph];
            pd.fW = splitK[1][pw];
            pd.fHW = static_cast<uint8_t>(static_cast<uint32_t>(pd.fH) * static_cast<uint32_t>(pd.fW));
            pd.dilH = 1U;
            pd.dilW = 1U;
            const int32_t pL = static_cast<int32_t>(pFirst[1][pw]);
            pd.padL = static_cast<uint8_t>(pL);
            pd.padR = static_cast<uint8_t>(
                static_cast<int32_t>(g.qW) + static_cast<int32_t>(pd.fW) - 1 - static_cast<int32_t>(td.W_in) - pL);
            pd.padTGlobal = pFirst[0][ph];
            pd.kTotal = static_cast<uint16_t>(td.C_in * static_cast<uint32_t>(pd.fHW));
            pd.wPhaseElems = static_cast<uint32_t>(pd.kTotal) * g.bN;
            pd.wPhaseOff = wOff;
            wOff += pd.wPhaseElems;
            uint32_t t = 0U;
#pragma clang loop unroll(disable)
            for (uint8_t fh = 0U; fh < pd.fH; ++fh) {
                const uint32_t khBase = static_cast<uint32_t>(kMap[0][ph][fh]) * td.kW;
#pragma clang loop unroll(disable)
                for (uint8_t fw = 0U; fw < pd.fW; ++fw) {
                    pd.tapKIdx[t++] = static_cast<uint8_t>(khBase + kMap[1][pw][fw]);
                }
            }
        }
        g.totalWElemsPerCg = wOff;
        g.totalWElemsAligned = (wOff + 255U) & ~255U;

#pragma clang loop unroll(disable)
        for (uint32_t i = 1U; i < 4U; ++i) {
            const uint8_t key = g.phaseOrder[i];
            const uint8_t keyFHW = g.phases[key].fHW;
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && g.phases[g.phaseOrder[j]].fHW < keyFHW) {
                g.phaseOrder[j + 1] = g.phaseOrder[j];
                --j;
            }
            g.phaseOrder[j + 1] = key;
        }
    }
}

__aicore__ inline uint32_t ComputeMaxTileL1H(
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g)
{
    int32_t maxPadT = 0;
    int32_t maxReach = 0;
    for (uint32_t pIdx = 0U; pIdx < g.numPhases; ++pIdx) {
        const HwPhaseDesc& pd = g.phases[pIdx];
        const int32_t pT = static_cast<int32_t>(pd.padTGlobal);
        const int32_t reach = (static_cast<int32_t>(pd.fH) - 1) * static_cast<int32_t>(pd.dilH) - pT;
        if (pIdx == 0U || pT > maxPadT) maxPadT = pT;
        if (pIdx == 0U || reach > maxReach) maxReach = reach;
    }
    const uint32_t rawStep = (td.ihStep & 0x8000U) ? (((td.ihStep & 0x7FFFU) >> 1U) + 1U) : td.ihStep;
    int32_t span = static_cast<int32_t>(rawStep) + maxPadT + maxReach;
    if (span < 1) span = 1;
    if (span > static_cast<int32_t>(td.H_in)) span = static_cast<int32_t>(td.H_in);
    return static_cast<uint32_t>(span);
}

__aicore__ inline void ComputeTileIhWindow(
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t qh0, uint32_t curQh,
    uint32_t& l1Ih0, uint32_t& l1H)
{
    int32_t minIh = 0x7FFFFFFF;
    int32_t maxIh = -0x7FFFFFFF;
    for (uint32_t pIdx = 0U; pIdx < g.numPhases; ++pIdx) {
        const HwPhaseDesc& pd = g.phases[pIdx];
        const int32_t lo = static_cast<int32_t>(qh0) - static_cast<int32_t>(pd.padTGlobal);
        const int32_t hi = static_cast<int32_t>(qh0 + curQh - 1U) - static_cast<int32_t>(pd.padTGlobal) +
                           (static_cast<int32_t>(pd.fH) - 1) * static_cast<int32_t>(pd.dilH);
        if (lo < minIh) minIh = lo;
        if (hi > maxIh) maxIh = hi;
    }
    const int32_t hLim = static_cast<int32_t>(td.H_in) - 1;
    int32_t c0 = (minIh < 0) ? 0 : (minIh > hLim ? hLim : minIh);
    int32_t c1 = (maxIh < c0) ? c0 : (maxIh > hLim ? hLim : maxIh);
    l1Ih0 = static_cast<uint32_t>(c0);
    l1H = static_cast<uint32_t>(c1 - c0 + 1);
}

template <typename T>
__aicore__ inline void TransC0xPToPxC0(__ubuf__ T* dst, __ubuf__ T* src, uint32_t P, uint32_t srcRowStride = 0U)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    const uint8_t rep = static_cast<uint8_t>(P >> 4U);
    const uint32_t rowStride = (srcRowStride >= P) ? srcRowStride : P;
    if constexpr (sizeof(T) == 2U) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = reinterpret_cast<uint64_t>(src + i * rowStride);
            dstList[i] = reinterpret_cast<uint64_t>(dst + i * 16U);
        }
        const uint16_t dstRS = (rep == 1U) ? 0U : 16U;
        const uint16_t srcRS = (rep == 1U) ? 0U : 1U;
        TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
    } else {
        for (uint32_t k = 0U; k < 8U; ++k) {
            srcList[k]           = reinterpret_cast<uint64_t>(src + k * rowStride);
            srcList[8U + k]      = reinterpret_cast<uint64_t>(src + k * rowStride + 8U);
            dstList[2U * k]      = reinterpret_cast<uint64_t>(dst + k * 8U);
            dstList[2U * k + 1U] = reinterpret_cast<uint64_t>(dst + (8U + k) * 8U);
        }
        const uint16_t dstRS = (rep == 1U) ? 0U : 16U;
        const uint16_t srcRS = (rep == 1U) ? 0U : 2U;
        TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
    }
}

__aicore__ inline void TransPx8To8xPF32(__ubuf__ float* dst, __ubuf__ float* src, uint32_t P)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    for (uint32_t n = 0U; n < 16U; ++n) {
        srcList[n] = reinterpret_cast<uint64_t>(src + n * 8U);
    }
    for (uint32_t c = 0U; c < 8U; ++c) {
        dstList[2U * c]      = reinterpret_cast<uint64_t>(dst + c * P);
        dstList[2U * c + 1U] = reinterpret_cast<uint64_t>(dst + c * P + 8U);
    }
    const uint8_t rep = static_cast<uint8_t>(P >> 4U);
    const uint16_t dstRS = (rep == 1U) ? 0U : 2U;
    const uint16_t srcRS = (rep == 1U) ? 0U : 16U;
    TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
}

__aicore__ inline void TransInterleave2Px8To8x2PF32(
    __ubuf__ float* dst, __ubuf__ float* srcE, __ubuf__ float* srcO, uint32_t P)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    const uint32_t outRowCols = 2U * P;
    for (uint32_t k = 0U; k < 8U; ++k) {
        srcList[2U * k]      = reinterpret_cast<uint64_t>(srcE + k * 8U);
        srcList[2U * k + 1U] = reinterpret_cast<uint64_t>(srcO + k * 8U);
        dstList[2U * k]      = reinterpret_cast<uint64_t>(dst + k * outRowCols);
        dstList[2U * k + 1U] = reinterpret_cast<uint64_t>(dst + k * outRowCols + 8U);
    }
    const uint8_t rep = static_cast<uint8_t>(P >> 3U);
    const uint16_t dstRS = (rep == 1U) ? 0U : 2U;
    const uint16_t srcRS = (rep == 1U) ? 0U : 8U;
    TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
}

__aicore__ inline void TransInterleave2Px16HalfTo8x2PF32(
    __ubuf__ float* dst, __ubuf__ float* srcE, __ubuf__ float* srcO, uint32_t P, uint32_t dstRowStride = 0U)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    const uint32_t outRowCols = (dstRowStride >= 2U * P) ? dstRowStride : (2U * P);
    for (uint32_t k = 0U; k < 8U; ++k) {
        srcList[2U * k]      = reinterpret_cast<uint64_t>(srcE + k * 16U);
        srcList[2U * k + 1U] = reinterpret_cast<uint64_t>(srcO + k * 16U);
        dstList[2U * k]      = reinterpret_cast<uint64_t>(dst + k * outRowCols);
        dstList[2U * k + 1U] = reinterpret_cast<uint64_t>(dst + k * outRowCols + 8U);
    }
    const uint8_t rep = static_cast<uint8_t>(P >> 3U);
    const uint16_t dstRS = (rep == 1U) ? 0U : 2U;
    const uint16_t srcRS = (rep == 1U) ? 0U : 16U;
    TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
}

__aicore__ inline void TransPx16To16xPF16(__ubuf__ half* dst, __ubuf__ half* src, uint32_t P)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        srcList[i] = reinterpret_cast<uint64_t>(src + i * 16U);
        dstList[i] = reinterpret_cast<uint64_t>(dst + i * P);
    }
    const uint8_t rep = static_cast<uint8_t>(P >> 4U);
    const uint16_t dstRS = (rep == 1U) ? 0U : 1U;
    const uint16_t srcRS = (rep == 1U) ? 0U : 16U;
    TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
}

__aicore__ inline void TransInterleave2Px16To16x2PF16(
    __ubuf__ half* dst, __ubuf__ half* srcE, __ubuf__ half* srcO, uint32_t P, uint32_t dstRowStride = 0U)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    const uint32_t outRowCols = (dstRowStride >= 2U * P) ? dstRowStride : (2U * P);
    for (uint32_t k = 0U; k < 8U; ++k) {
        srcList[2U * k]      = reinterpret_cast<uint64_t>(srcE + k * 16U);
        srcList[2U * k + 1U] = reinterpret_cast<uint64_t>(srcO + k * 16U);
    }
    for (uint32_t c = 0U; c < 16U; ++c) {
        dstList[c] = reinterpret_cast<uint64_t>(dst + c * outRowCols);
    }
    const uint8_t rep = static_cast<uint8_t>(P >> 3U);
    const uint16_t dstRS = (rep == 1U) ? 0U : 1U;
    const uint16_t srcRS = (rep == 1U) ? 0U : 8U;
    TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
}

__aicore__ inline void JoinHalfParityRows(
    __ubuf__ uint16_t* dst, __ubuf__ half* even, __ubuf__ half* odd,
    uint32_t channels, uint32_t rowPitch, uint32_t channelPitch,
    uint16_t evenRows, uint16_t oddRows)
{
    const uint16_t blocks = static_cast<uint16_t>(rowPitch / 16U);
    auto* srcEven = reinterpret_cast<__ubuf__ uint16_t*>(even);
    auto* srcOdd = reinterpret_cast<__ubuf__ uint16_t*>(odd);
    if (evenRows == oddRows && evenRows * rowPitch == channelPitch) {
        const uint32_t bursts = channels * evenRows;
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
        if (bursts <= 255U && blocks == 8U) {
            vcopy(dst, srcEven, static_cast<uint8_t>(bursts), 1U, 1U, 16U, 8U);
            vcopy(dst + rowPitch, srcOdd, static_cast<uint8_t>(bursts), 1U, 1U, 16U, 8U);
            return;
        }
        if (bursts <= 255U && blocks == 4U) {
            set_vector_mask(0ULL, ~0ULL);
            vcopy(dst, srcEven, static_cast<uint8_t>(bursts), 1U, 1U, 8U, 4U);
            vcopy(dst + rowPitch, srcOdd, static_cast<uint8_t>(bursts), 1U, 1U, 8U, 4U);
            set_vector_mask(~0ULL, ~0ULL);
            return;
        }
#endif
        copy_ubuf_to_ubuf(dst, srcEven, 0, static_cast<uint16_t>(bursts), blocks, 0U, blocks);
        copy_ubuf_to_ubuf(dst + rowPitch, srcOdd, 0, static_cast<uint16_t>(bursts), blocks, 0U, blocks);
        return;
    }
    const uint32_t outputPitch = (evenRows + oddRows) * rowPitch;
#pragma clang loop unroll(disable)
    for (uint32_t c = 0U; c < channels; ++c) {
        copy_ubuf_to_ubuf(dst + c * outputPitch, srcEven + c * channelPitch,
                          0, evenRows, blocks, 0U, oddRows ? blocks : 0U);
        if (oddRows) {
            copy_ubuf_to_ubuf(dst + c * outputPitch + rowPitch, srcOdd + c * channelPitch,
                              0, oddRows, blocks, 0U, blocks);
        }
    }
}

__aicore__ inline void JoinFloatParityRows(
    __ubuf__ uint32_t* dst, __ubuf__ float* even, __ubuf__ float* odd,
    uint32_t channels, uint32_t rowPitch, uint32_t channelPitch,
    uint32_t srcColOff, uint16_t evenRows, uint16_t oddRows)
{
    const uint16_t blocks = static_cast<uint16_t>(rowPitch >> 3U);
    if (evenRows == oddRows && srcColOff == 0U && evenRows * rowPitch == channelPitch) {
        const uint16_t bursts = static_cast<uint16_t>(channels * evenRows);
        copy_ubuf_to_ubuf(dst, reinterpret_cast<__ubuf__ uint32_t*>(even), 0, bursts, blocks, 0U, blocks);
        copy_ubuf_to_ubuf(dst + rowPitch, reinterpret_cast<__ubuf__ uint32_t*>(odd), 0, bursts, blocks, 0U, blocks);
        return;
    }
    const uint32_t outP = (evenRows + oddRows) * rowPitch;
#pragma clang loop unroll(disable)
    for (uint32_t c = 0U; c < channels; ++c) {
        __ubuf__ uint32_t* dstPtr = dst + c * outP;
        copy_ubuf_to_ubuf(
            dstPtr,
            reinterpret_cast<__ubuf__ uint32_t*>(even + c * channelPitch + srcColOff),
            0, evenRows, blocks, 0U, (oddRows > 0U) ? blocks : 0U);
        if (oddRows > 0U) {
            copy_ubuf_to_ubuf(
                dstPtr + rowPitch,
                reinterpret_cast<__ubuf__ uint32_t*>(odd + c * channelPitch + srcColOff),
                0, oddRows, blocks, 0U, blocks);
        }
    }
}

template <typename T>
__aicore__ inline void LoadWPackCgC1SubDirect(
    const GlobalTensor<T>& gmW, LocalTensor<T>& ubWIn,
    uint32_t C_out, uint32_t bN, uint32_t subBN, uint32_t K2,
    uint32_t cg, uint32_t c1, uint32_t ns, event_t evIn)
{
    constexpr uint32_t C0 = 32U / sizeof(T);
    constexpr uint32_t C0_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;
    const uint32_t coSub0 = cg * bN + ns * subBN;
    const uint32_t fullWRowElems = C_out * K2;
    const uint64_t gmWOff = static_cast<uint64_t>(c1 << C0_SHIFT) * fullWRowElems + static_cast<uint64_t>(coSub0) * K2;
    const uint16_t grpBlks = static_cast<uint16_t>((subBN * K2) >> C0_SHIFT);
    const uint16_t srcGapBlks = static_cast<uint16_t>(((C_out - subBN) * K2) >> C0_SHIFT);
    const uint16_t nBrst = (srcGapBlks == 0U) ? 1U : static_cast<uint16_t>(C0);
    const uint16_t lBrst = (srcGapBlks == 0U) ? static_cast<uint16_t>(C0 * grpBlks) : grpBlks;
    DataCopy(ubWIn, gmW[gmWOff], DataCopyParams{nBrst, lBrst, srcGapBlks, 0U});
    SetFlag<HardEvent::MTE2_V>(evIn);
}

template <typename T>
__aicore__ inline void LoadXSpanChunkDirect(
    const GlobalTensor<T>& gmX, LocalTensor<T>& ubXIn,
    uint32_t HW, uint32_t pix0, uint32_t curPix, bool hwAligned,
    uint32_t plane, event_t evIn)
{
    constexpr uint32_t ELEM_BYTES = sizeof(T);
    constexpr uint32_t C0 = 32U / ELEM_BYTES;
    constexpr uint32_t C0_SHIFT = (ELEM_BYTES == 2U) ? 4U : 3U;

    const uint32_t curPixAligned16 = (curPix + 15U) & ~15U;
    const uint64_t srcOff = static_cast<uint64_t>(plane << C0_SHIFT) * HW + pix0;
    const uint32_t srcGapC0 = (HW - curPix) >> C0_SHIFT;

    if (hwAligned && ((curPix * ELEM_BYTES) & 31U) == 0U && ((pix0 * ELEM_BYTES) & 31U) == 0U && srcGapC0 <= 65535U) {
        DataCopy(
            ubXIn, gmX[srcOff],
            DataCopyParams{
                static_cast<uint16_t>(C0),
                static_cast<uint16_t>(curPix >> C0_SHIFT),
                static_cast<uint16_t>(srcGapC0),
                static_cast<uint16_t>((curPixAligned16 - curPix) >> C0_SHIFT)});
    } else {
        const uint32_t inRowAlignedC0 = (curPix + C0 - 1U) & ~(C0 - 1U);
        const uint32_t rightPad = inRowAlignedC0 - curPix;
        const uint32_t dstGapBlks = (curPixAligned16 - inRowAlignedC0) >> C0_SHIFT;
        DataCopyPad(
            ubXIn, gmX[srcOff],
            DataCopyExtParams{
                static_cast<uint16_t>(C0),
                curPix * ELEM_BYTES,
                (HW - curPix) * ELEM_BYTES,
                dstGapBlks,
                0U},
            DataCopyPadExtParams<T>{rightPad > 0U, 0U, static_cast<uint8_t>(rightPad), static_cast<T>(0)});
    }
    SetFlag<HardEvent::MTE2_V>(evIn);
}

template <typename T, bool USE_PHASE_MASK = false>
__aicore__ inline void HwStage1PackWWave(
    const GlobalTensor<T>& gmW, GlobalTensor<T>& gmWsW,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t c1Begin, uint32_t c1Count, uint32_t nSplitsW, uint32_t nsShift,
    uint32_t wWorkerIdx, uint32_t wWorkerCount,
    bool localW = false, uint32_t fixedCgIdx = 0U, uint32_t localWsSlot = 0U,
    uint32_t phaseMask = 0xFU)
{
    constexpr uint32_t ELEM_BYTES = sizeof(T);
    constexpr uint32_t C0 = 32U / ELEM_BYTES;

    const uint32_t K2 = td.kH * td.kW;
    const uint32_t bN = g.bN;
    const uint32_t subBN = bN >> nsShift;
    const uint32_t c1SubUnits = c1Count << nsShift;
    const uint32_t totalUnits = localW ? c1SubUnits : (td.numCoGroups * c1SubUnits);

    uint32_t u0 = 0U, uCnt = 0U;
    GetBalancedSlice(totalUnits, wWorkerCount, wWorkerIdx, u0, uCnt);
    if (uCnt == 0U) {
        return;
    }

    LocalTensor<T> ubWIn[2] = {
        LocalTensor<T>(TPosition::VECCALC, 0U, 40960U / ELEM_BYTES),
        LocalTensor<T>(TPosition::VECCALC, 40960U, 40960U / ELEM_BYTES)
    };
    LocalTensor<T> ubWTrans(TPosition::VECCALC, 81920U, 40960U / ELEM_BYTES);
    LocalTensor<T> ubWOut[2] = {
        LocalTensor<T>(TPosition::VECCALC, 122880U, 36864U / ELEM_BYTES),
        LocalTensor<T>(TPosition::VECCALC, 159744U, 36864U / ELEM_BYTES)
    };

    const event_t evWIn[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evWOut[2] = {EVENT_ID2, EVENT_ID3};

    const uint32_t tapSubElems = C0 * subBN;
    const uint16_t srcTapGapBlks = static_cast<uint16_t>(K2 - 1U);

    uint32_t curCg = localW ? fixedCgIdx : (u0 / c1SubUnits);
    uint32_t rem0 = localW ? u0 : (u0 - curCg * c1SubUnits);
    uint32_t curC1Loc = rem0 >> nsShift;
    uint32_t curNs = rem0 & (nSplitsW - 1U);

    uint32_t prefCg = curCg;
    uint32_t prefC1Loc = curC1Loc;
    uint32_t prefNs = curNs;

    __ubuf__ T* wTransPtr = reinterpret_cast<__ubuf__ T*>(ubWTrans.GetPhyAddr());
    uint32_t wOutCounter = 0U;

    for (uint32_t idx = 0U; idx < uCnt; ++idx) {
        const uint32_t inSlot = idx & 1U;
        const uint32_t prefLim = (idx == 0U) ? ((uCnt > 1U) ? 2U : 1U) : ((idx + 1U < uCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < prefLim; ++p) {
            const uint32_t ldIdx = (idx == 0U) ? p : (idx + 1U);
            const uint32_t ldSlot = ldIdx & 1U;
            if (ldIdx >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(evWIn[ldSlot]);
            }
            LoadWPackCgC1SubDirect<T>(
                gmW, ubWIn[ldSlot], td.C_out, bN, subBN, K2,
                prefCg, c1Begin + prefC1Loc, prefNs, evWIn[ldSlot]);
            if (++prefNs == nSplitsW) {
                prefNs = 0U;
                if (++prefC1Loc == c1Count) {
                    prefC1Loc = 0U;
                    ++prefCg;
                }
            }
        }

        const uint32_t cg = curCg;
        const uint32_t c1 = c1Begin + curC1Loc;
        const uint32_t ns = curNs;
        if (++curNs == nSplitsW) {
            curNs = 0U;
            if (++curC1Loc == c1Count) {
                curC1Loc = 0U;
                ++curCg;
            }
        }
        const uint64_t cgWsBase = static_cast<uint64_t>(localW ? localWsSlot : cg) * g.totalWElemsAligned;

        WaitFlag<HardEvent::MTE2_V>(evWIn[inSlot]);
        __ubuf__ T* wInPtr = reinterpret_cast<__ubuf__ T*>(ubWIn[inSlot].GetPhyAddr());
        TransC0xPToPxC0<T>(wTransPtr, wInPtr, subBN * K2);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evWIn[inSlot]);

        const bool fusePhasesW = (K2 * tapSubElems * ELEM_BYTES <= 36864U);
        if (fusePhasesW) {
            const uint32_t outSlot = wOutCounter & 1U;
            if (wOutCounter >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
            }
            __ubuf__ T* wOutPtr = reinterpret_cast<__ubuf__ T*>(ubWOut[outSlot].GetPhyAddr());
            if ASCEND_IS_AIV {
                uint32_t locOff = 0U;
#pragma clang loop unroll(disable)
                for (uint32_t pIdx = 0U; pIdx < g.numPhases; ++pIdx) {
                    if constexpr (USE_PHASE_MASK) { if (((phaseMask >> pIdx) & 1U) == 0U) continue; }
                    const HwPhaseDesc& pd = g.phases[pIdx];
                    const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
#pragma clang loop unroll(disable)
                    for (uint32_t t = 0U; t < fHW; ++t) {
                        const uint32_t kIdx = static_cast<uint32_t>(pd.tapKIdx[t]);
                        copy_ubuf_to_ubuf(
                            reinterpret_cast<__ubuf__ uint16_t*>(wOutPtr + locOff),
                            reinterpret_cast<__ubuf__ uint16_t*>(wTransPtr + kIdx * C0),
                            0,
                            static_cast<uint16_t>(subBN),
                            1U,
                            srcTapGapBlks,
                            0U);
                        locOff += tapSubElems;
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
            WaitFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
        }
        uint32_t locOff = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t pIdx = 0U; pIdx < g.numPhases; ++pIdx) {
            if constexpr (USE_PHASE_MASK) { if (((phaseMask >> pIdx) & 1U) == 0U) continue; }
            const HwPhaseDesc& pd = g.phases[pIdx];
            const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
            const uint32_t phElems = fHW * tapSubElems;
            const uint32_t outSlot = wOutCounter & 1U;
            const uint32_t ubOff = fusePhasesW ? locOff : 0U;
            if (!fusePhasesW) {
                if (wOutCounter >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
                }
                __ubuf__ T* wOutPtr = reinterpret_cast<__ubuf__ T*>(ubWOut[outSlot].GetPhyAddr());
                if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
                    for (uint32_t t = 0U; t < fHW; ++t) {
                        const uint32_t kIdx = static_cast<uint32_t>(pd.tapKIdx[t]);
                        copy_ubuf_to_ubuf(
                            reinterpret_cast<__ubuf__ uint16_t*>(wOutPtr + t * tapSubElems),
                            reinterpret_cast<__ubuf__ uint16_t*>(wTransPtr + kIdx * C0),
                            0,
                            static_cast<uint16_t>(subBN),
                            1U,
                            srcTapGapBlks,
                            0U);
                    }
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
                WaitFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
            }
            const uint64_t dstOff =
                cgWsBase + pd.wPhaseOff + static_cast<uint64_t>(c1 * fHW * bN + ns * subBN) * C0;
            if (nSplitsW == 1U) {
                DataCopy(gmWsW[dstOff], ubWOut[outSlot][ubOff], phElems);
            } else {
                DataCopy(
                    gmWsW[dstOff], ubWOut[outSlot][ubOff],
                    DataCopyParams{
                        static_cast<uint16_t>(fHW),
                        static_cast<uint16_t>(subBN),
                        0U,
                        static_cast<uint16_t>(bN - subBN)});
            }
            if (!fusePhasesW) {
                SetFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
                ++wOutCounter;
            }
            locOff += phElems;
        }
        if (fusePhasesW) {
            SetFlag<HardEvent::MTE3_V>(evWOut[wOutCounter & 1U]);
            ++wOutCounter;
        }
    }

#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((uCnt < 2U) ? uCnt : 2U); ++s) {
        WaitFlag<HardEvent::V_MTE2>(evWIn[(uCnt - 1U - s) & 1U]);
    }
#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((wOutCounter < 2U) ? wOutCounter : 2U); ++s) {
        WaitFlag<HardEvent::MTE3_V>(evWOut[(wOutCounter - 1U - s) & 1U]);
    }
}

template <typename T>
__aicore__ inline void HwStage1PackXWave(
    const GlobalTensor<T>& gmX, GlobalTensor<T>& gmWsX,
    const ConvTranspose2DTilingData& td,
    uint32_t nBegin, uint32_t nCount,
    uint32_t C1_in, uint32_t c1Begin, uint32_t c1Count,
    uint32_t pixBase, uint32_t pixSpan, uint32_t pixStep, uint32_t pixChunksPerPlane,
    uint32_t xWorkerIdx, uint32_t xWorkerCount)
{
    constexpr uint32_t ELEM_BYTES = sizeof(T);
    constexpr uint32_t C0 = 32U / ELEM_BYTES;
    constexpr uint32_t C0_SHIFT = (ELEM_BYTES == 2U) ? 4U : 3U;

    const uint32_t HW = td.H_in * td.W_in;
    const uint32_t c1ChunkUnits = c1Count * pixChunksPerPlane;
    const uint32_t totalXUnits = nCount * c1ChunkUnits;

    uint32_t xu0 = 0U, xuCnt = 0U;
    GetBalancedSlice(totalXUnits, xWorkerCount, xWorkerIdx, xu0, xuCnt);
    if (xuCnt == 0U) {
        return;
    }

    LocalTensor<T> ubXIn[2] = {
        LocalTensor<T>(TPosition::VECCALC, 0U, C0 * 1024U),
        LocalTensor<T>(TPosition::VECCALC, 32768U, C0 * 1024U)
    };
    LocalTensor<T> ubXOut[2] = {
        LocalTensor<T>(TPosition::VECCALC, 65536U, 1024U * C0),
        LocalTensor<T>(TPosition::VECCALC, 98304U, 1024U * C0)
    };
    const event_t evIn[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evOut[2] = {EVENT_ID2, EVENT_ID3};
    const bool hwAligned = ((HW * ELEM_BYTES) & 31U) == 0U;

    uint32_t curNLoc = xu0 / c1ChunkUnits;
    uint32_t rem0 = xu0 - curNLoc * c1ChunkUnits;
    uint32_t curC1Loc = rem0 / pixChunksPerPlane;
    uint32_t curPc = rem0 - curC1Loc * pixChunksPerPlane;

    uint32_t prefNLoc = curNLoc;
    uint32_t prefC1Loc = curC1Loc;
    uint32_t prefPc = curPc;

    for (uint32_t i = 0U; i < xuCnt; ++i) {
        const uint32_t slot = i & 1U;
        const uint32_t prefLim = (i == 0U) ? ((xuCnt > 1U) ? 2U : 1U) : ((i + 1U < xuCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < prefLim; ++p) {
            const uint32_t ldIdx = (i == 0U) ? p : (i + 1U);
            const uint32_t ldSlot = ldIdx & 1U;
            if (ldIdx >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(evIn[ldSlot]);
            }
            const uint32_t pLocOff = prefPc * pixStep;
            const uint32_t pCurPix = (pixSpan - pLocOff < pixStep) ? (pixSpan - pLocOff) : pixStep;
            LoadXSpanChunkDirect<T>(
                gmX, ubXIn[ldSlot], HW, pixBase + pLocOff, pCurPix, hwAligned,
                (nBegin + prefNLoc) * C1_in + c1Begin + prefC1Loc, evIn[ldSlot]);
            if (++prefPc == pixChunksPerPlane) {
                prefPc = 0U;
                if (++prefC1Loc == c1Count) {
                    prefC1Loc = 0U;
                    ++prefNLoc;
                }
            }
        }

        const uint32_t planeGlobal = (nBegin + curNLoc) * C1_in + c1Begin + curC1Loc;
        const uint32_t locOff = curPc * pixStep;
        const uint32_t pix0 = pixBase + locOff;
        const uint32_t curPix = (pixSpan - locOff < pixStep) ? (pixSpan - locOff) : pixStep;
        const uint32_t curPixAligned16 = (curPix + 15U) & ~15U;
        if (++curPc == pixChunksPerPlane) {
            curPc = 0U;
            if (++curC1Loc == c1Count) {
                curC1Loc = 0U;
                ++curNLoc;
            }
        }

        WaitFlag<HardEvent::MTE2_V>(evIn[slot]);
        if (i >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(evOut[slot]);
        }
        __ubuf__ T* xInPtr = reinterpret_cast<__ubuf__ T*>(ubXIn[slot].GetPhyAddr());
        __ubuf__ T* xOutPtr = reinterpret_cast<__ubuf__ T*>(ubXOut[slot].GetPhyAddr());
        TransC0xPToPxC0<T>(xOutPtr, xInPtr, curPixAligned16);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evIn[slot]);

        SetFlag<HardEvent::V_MTE3>(evOut[slot]);
        WaitFlag<HardEvent::V_MTE3>(evOut[slot]);
        DataCopy(gmWsX[(static_cast<uint64_t>(planeGlobal) * HW + pix0) << C0_SHIFT], ubXOut[slot], curPix << C0_SHIFT);
        SetFlag<HardEvent::MTE3_V>(evOut[slot]);
    }

#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((xuCnt < 2U) ? xuCnt : 2U); ++s) {
        WaitFlag<HardEvent::V_MTE2>(evIn[(xuCnt - 1U - s) & 1U]);
        WaitFlag<HardEvent::MTE3_V>(evOut[(xuCnt - 1U - s) & 1U]);
    }
}

template <typename T>
__aicore__ inline void HwStage1PackAiv(
    const GlobalTensor<T>& gmX, const GlobalTensor<T>& gmW,
    GlobalTensor<T>& gmWsW, GlobalTensor<T>& gmWsX,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t aivIdx, uint32_t totalAiv)
{
    constexpr uint32_t C0_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;
    const uint32_t C1_in = td.C_in >> C0_SHIFT;
    const uint32_t baseSplitsW = (td.coChunk > 0U) ? td.coChunk : 1U;
    const uint32_t HW = td.H_in * td.W_in;
    const uint32_t twoPassMode = (td.numHStrips >> 8U) & 0xFU;
    const bool threeWave = (twoPassMode == 0U) && ((td.evenCoreOnly & 0x8000U) != 0U);
    const uint32_t c1Split = (twoPassMode == 0U) ? (td.evenCoreOnly & 0x7FFFU) : 0U;
    const uint32_t c1Win = td.numCoBlocks;
    const uint32_t numWaves = (twoPassMode == 1U)
        ? 2U
        : (threeWave ? 3U : ((c1Split > 0U && c1Split < C1_in) ? 2U : 1U));
    const bool allowDisjointW0 = ((td.aux0 & 0x80000000U) != 0U) && (twoPassMode == 1U || numWaves == 1U);

    const uint32_t pixStep0 = ((td.aux2 & 0xFFFFU) > 0U) ? (td.aux2 & 0xFFFFU) : 1024U;
    const uint32_t pixChunks0 = ((td.aux3 & 0xFFFFU) > 0U) ? (td.aux3 & 0xFFFFU) : 1U;
    const uint32_t pixStep1 = ((td.aux2 >> 16U) > 0U) ? (td.aux2 >> 16U) : pixStep0;
    const uint32_t pixChunks1 = ((td.aux3 >> 16U) > 0U) ? (td.aux3 >> 16U) : pixChunks0;

#pragma clang loop unroll(disable)
    for (uint32_t wave = 0U; wave < numWaves; ++wave) {
        uint32_t c1Begin = 0U;
        uint32_t c1Count = C1_in;
        uint32_t nBegin = 0U;
        uint32_t nCount = td.N;
        uint32_t pixStep = pixStep0;
        uint32_t pixChunks = pixChunks0;
        bool doPackW = true;

        if (twoPassMode == 1U) {
            const uint32_t halfN = td.N >> 1U;
            nBegin = (wave == 0U) ? 0U : halfN;
            nCount = halfN;
            doPackW = (wave == 0U);
            if (wave > 0U) {
                pixStep = pixStep1;
                pixChunks = pixChunks1;
            }
        } else if (numWaves == 2U) {
            c1Begin = (wave == 0U) ? 0U : c1Split;
            c1Count = (wave == 0U) ? c1Split : (C1_in - c1Split);
        } else if (numWaves == 3U) {
            const uint32_t c1AlignK = (td.bK >> C0_SHIFT) > 0U ? (td.bK >> C0_SHIFT) : 1U;
            const uint32_t w1C1 = ComputeMode3Wave1C1(C1_in, c1Split, c1Win, c1AlignK);
            if (wave == 0U) {
                c1Begin = 0U;
                c1Count = c1Split;
            } else if (wave == 1U) {
                c1Begin = c1Split;
                c1Count = w1C1;
            } else {
                c1Begin = c1Split + w1C1;
                c1Count = C1_in - c1Begin;
            }
        }

        const uint32_t wGroups = td.numCoGroups;
        const uint32_t waveNSplitsW =
            (wave > 0U && wGroups * c1Count >= totalAiv) ? 1U : baseSplitsW;
        const uint32_t nsShift = (waveNSplitsW == 4U) ? 2U : ((waveNSplitsW == 2U) ? 1U : 0U);
        const bool disj = allowDisjointW0 && (wave == 0U);
        const uint32_t wDedicated = disj ? (wGroups * (c1Count << nsShift)) : 0U;

        const bool splitPhW0 = threeWave && (g.numPhases == 4U) &&
                               (g.totalWElemsAligned * static_cast<uint32_t>(sizeof(T)) > 327680U);
        const uint32_t wMask0 = 1U << g.phaseOrder[0U];
        if (doPackW && (!disj || aivIdx < wDedicated)) {
            const uint32_t wPasses = (splitPhW0 && wave == 2U) ? 2U : 1U;
            const uint32_t w0Shift = (baseSplitsW == 4U) ? 2U : ((baseSplitsW == 2U) ? 1U : 0U);
#pragma clang loop unroll(disable)
            for (uint32_t wp = 0U; wp < wPasses; ++wp) {
                HwStage1PackWWave<T, true>(
                    gmW, gmWsW, td, g,
                    (wp == 0U) ? c1Begin : 0U,
                    (wp == 0U) ? c1Count : c1Split,
                    (wp == 0U) ? waveNSplitsW : baseSplitsW,
                    (wp == 0U) ? nsShift : w0Shift,
                    aivIdx, (wp == 0U && disj) ? wDedicated : totalAiv,
                    false, 0U, 0U,
                    (wp > 0U) ? ((~wMask0) & 0xFU) : ((splitPhW0 && wave == 0U) ? wMask0 : 0xFU));
            }
        }
        if (!disj || aivIdx >= wDedicated) {
            HwStage1PackXWave<T>(
                gmX, gmWsX, td, nBegin, nCount, C1_in, c1Begin, c1Count,
                0U, HW, pixStep, pixChunks,
                disj ? (aivIdx - wDedicated) : ((doPackW ? (totalAiv - 1U - aivIdx) : aivIdx)),
                disj ? (totalAiv - wDedicated) : totalAiv);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(15);
        CrossCoreWaitFlag<0x0>(15);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
    }
}

struct HalfRowTileIter {
    uint32_t batchIdx = 0U;
    uint32_t baseHr0 = 0U;
    uint32_t totalHr = 0U;
    uint32_t numTiles = 0U;
    uint32_t curTile = 0U;

    __aicore__ inline void Init(uint32_t N, uint32_t qH, uint32_t workersPerCg, uint32_t workerInCg, uint32_t hrStep)
    {
        const uint32_t wPerB = workersPerCg / N;
        batchIdx = workerInCg / wPerB;
        const uint32_t wInB = workerInCg - batchIdx * wPerB;
        GetBalancedSlice(qH * 2U, wPerB, wInB, baseHr0, totalHr);
        numTiles = (totalHr > 0U) ? ((totalHr + hrStep - 1U) / hrStep) : 0U;
        curTile = 0U;
    }

    __aicore__ inline bool Next(uint32_t halfQW, uint32_t& nIdx, uint32_t& hr0, uint32_t& hrCnt,
                                uint32_t& qh0, uint32_t& qw0, uint32_t& curQh)
    {
        if (curTile >= numTiles) {
            return false;
        }
        uint32_t locOff = 0U;
        GetBalancedSlice(totalHr, numTiles, curTile, locOff, hrCnt);
        ++curTile;
        nIdx = batchIdx;
        hr0 = baseHr0 + locOff;
        qh0 = hr0 >> 1U;
        qw0 = (hr0 & 1U) * halfQW;
        curQh = ((hr0 + hrCnt - 1U) >> 1U) - qh0 + 1U;
        return true;
    }
};

struct WorkerTileIter {
    uint32_t curRow = 0U;
    uint32_t endRow = 0U;
    uint32_t stripN = 0U;
    uint32_t stripQh0 = 0U;
    uint32_t stripQhCnt = 0U;
    uint32_t stripTiles = 0U;
    uint32_t tInStrip = 0U;

    __aicore__ inline void Init(uint32_t row0, uint32_t rowCnt)
    {
        curRow = row0;
        endRow = row0 + rowCnt;
        stripTiles = 0U;
        tInStrip = 0U;
    }

    __aicore__ inline bool Next(uint32_t qH, uint32_t ihStep, uint32_t& nIdx, uint32_t& qh0, uint32_t& curQh)
    {
        while (tInStrip >= stripTiles) {
            if (curRow >= endRow) {
                return false;
            }
            stripN = curRow / qH;
            stripQh0 = curRow - stripN * qH;
            const uint32_t remBatch = qH - stripQh0;
            const uint32_t remAll = endRow - curRow;
            stripQhCnt = (remAll < remBatch) ? remAll : remBatch;
            curRow += stripQhCnt;
            stripTiles = (stripQhCnt + ihStep - 1U) / ihStep;
            tInStrip = 0U;
        }
        uint32_t localOff = 0U;
        GetBalancedSlice(stripQhCnt, stripTiles, tInStrip, localOff, curQh);
        nIdx = stripN;
        qh0 = stripQh0 + localOff;
        ++tInStrip;
        return true;
    }
};

__aicore__ inline uint32_t DevGcdU32(uint32_t a, uint32_t b)
{
#pragma clang loop unroll(disable)
    while (b != 0U) {
        if (a >= b) {
            a -= b;
        } else {
            const uint32_t t = a;
            a = b - t;
            b = t;
        }
    }
    return (a == 0U) ? 1U : a;
}

__aicore__ inline void ComputeWorkerRowSlice(
    uint32_t N, uint32_t qH, uint32_t workersPerCg, uint32_t workerInCg,
    uint32_t& workerRow0, uint32_t& workerRowCnt)
{
    const uint32_t g = ((workersPerCg % N) == 0U) ? N : DevGcdU32(N, workersPerCg);
    if (g == 1U) {
        GetBalancedSlice(N * qH, workersPerCg, workerInCg, workerRow0, workerRowCnt);
    } else {
        const uint32_t wPerG = workersPerCg / g;
        uint32_t rowsPerG = qH;
        if (g != N) {
            uint32_t nLeft = N;
            rowsPerG = 0U;
#pragma clang loop unroll(disable)
            while (nLeft >= g) {
                nLeft -= g;
                rowsPerG += qH;
            }
        }
        const uint32_t grpIdx = workerInCg / wPerG;
        const uint32_t wInG = workerInCg - grpIdx * wPerG;
        uint32_t localRow0 = 0U;
        GetBalancedSlice(rowsPerG, wPerG, wInG, localRow0, workerRowCnt);
        workerRow0 = grpIdx * rowsPerG + localRow0;
    }
}

static __aicore__ __attribute__((noinline)) void InitPassWorkerSlice(
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t twoPassMode, uint32_t pass,
    uint32_t workersPerCg, uint32_t workerInCg,
    WorkerTileIter& it)
{
    const uint32_t effWorker = (pass == 1U && twoPassMode == 1U && td.N == 2U)
        ? (workersPerCg - 1U - workerInCg)
        : workerInCg;
    uint32_t row0 = 0U, rowCnt = 0U;
    const uint32_t passN = (twoPassMode == 1U) ? (td.N >> 1U) : td.N;
    ComputeWorkerRowSlice(passN, g.qH, workersPerCg, effWorker, row0, rowCnt);
    if (twoPassMode == 1U && pass == 1U) {
        row0 += passN * g.qH;
    }
    it.Init(row0, rowCnt);
}

struct PolyTileCursor {
    WorkerTileIter it;
    uint32_t twoPassMode = 0U;
    uint32_t numPasses = 1U;
    uint32_t curPass = ~0U;

    __aicore__ inline void Init(uint32_t mode)
    {
        twoPassMode = mode;
        numPasses = (mode == 1U) ? 2U : 1U;
        curPass = ~0U;
        it.Init(0U, 0U);
    }

    __aicore__ inline bool Next(
        const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
        uint32_t workersPerCg, uint32_t workerInCg, uint32_t ihStepClean,
        uint32_t& nIdx, uint32_t& qh0, uint32_t& curQh, uint32_t& outPass)
    {
#pragma clang loop unroll(disable)
        while (true) {
            if (it.Next(g.qH, ihStepClean, nIdx, qh0, curQh)) {
                outPass = curPass;
                return true;
            }
            ++curPass;
            if (curPass >= numPasses) {
                return false;
            }
            InitPassWorkerSlice(td, g, twoPassMode, curPass, workersPerCg, workerInCg, it);
        }
    }
};

struct HwAicState {
    uint32_t cStep = 0U;
    uint32_t wStep = 0U;
    uint32_t prefetchedNextW = 0U;
    uint32_t l0cCounter = 0U;
    uint32_t tileCounter = 0U;
    bool useDoubleL0C = false;
    bool ev6Pending = false;
    bool ev7Pending = false;
};

struct HwWinAsyncCtrl {
    bool waitWave1 = false;
    bool lateWave1 = false;
    uint32_t mIssue0 = 0U;
    bool copyPinnedWRest = false;
    uint32_t wFirstPhaseOff = 0U;
    uint32_t wRestOff = 0U;
    bool loadL1A = false;
    bool waitEv6BeforeL1A = false;
    bool waitEv7BeforeL1A = false;
    event_t setEvAfterL1A = EVENT_ID6;
    uint32_t dstL1ABase = 0U;
    uint32_t dstL1ACapElems = 0U;
    uint32_t loadN = 0U;
    uint32_t loadC1Base = 0U;
    uint32_t loadC1Cnt = 0U;
    uint32_t loadIh0 = 0U;
    uint32_t loadL1H = 1U;
};

template <typename T>
__aicore__ inline void CopyL1ASubWindow(
    LocalTensor<T>& dstL1A, const GlobalTensor<T>& gmWsX,
    uint32_t C1_in, uint32_t H_in, uint32_t W_in,
    uint32_t nIdx, uint32_t c1Base, uint32_t c1Cnt, uint32_t ih0, uint32_t l1H,
    uint32_t dstElemOff = 0U)
{
    constexpr uint32_t C0 = 32U / sizeof(T);
    const uint64_t srcOff = (static_cast<uint64_t>(nIdx * C1_in + c1Base) * H_in + ih0) * W_in * C0;
    DataCopy(
        dstL1A[dstElemOff], gmWsX[srcOff],
        DataCopyParams{
            static_cast<uint16_t>(c1Cnt),
            static_cast<uint16_t>(l1H * W_in),
            static_cast<uint16_t>((H_in - l1H) * W_in),
            0U});
}

template <typename T>
__aicore__ inline void RunHwWinGemm(
    const LocalTensor<T>& l1A, const GlobalTensor<T>& gmWsW, const GlobalTensor<T>& gmWsX,
    const GlobalTensor<T>& gmWsOut, const LocalTensor<float>& c2Bias, bool useBiasBt,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t pIdx, uint32_t c1Base, uint32_t curC1,
    bool initL0C, bool flushFixpipe,
    uint32_t nextPIdx, uint32_t nextC1Base, uint32_t nextCurC1,
    uint32_t cgIdx, uint32_t qh0, uint32_t bM, uint32_t l1Ih0, uint32_t l1H,
    bool pinW, uint64_t wsOutPhaseOff, HwWinAsyncCtrl ac, HwAicState& st)
{
    constexpr uint32_t C0 = 32U / sizeof(T);
    constexpr uint32_t C0_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;
    constexpr uint32_t L0_ELEMS = 32768U / sizeof(T);
    constexpr uint32_t L1W_STREAM_BASE = 458752U;
    constexpr uint32_t L1W_STREAM_SLOT_BYTES = 16384U;

    const uint32_t C1_in = td.C_in >> C0_SHIFT;
    const HwPhaseDesc& pd = g.phases[pIdx];
    const uint32_t bN = g.bN;
    const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
    const uint32_t kGlobalBase = c1Base * fHW * C0;
    const uint32_t kTotal = curC1 * fHW * C0;
    uint32_t bK = td.bK;
    if constexpr (sizeof(T) == 2U) {
        if (pinW && bK == 64U && bM * 128U <= L0_ELEMS && 128U * bN <= L0_ELEMS && ((kTotal & 127U) == 0U)) {
            bK = 128U;
        }
    }
    const uint32_t bKShift = (bK == 128U) ? 7U : ((bK == 64U) ? 6U : ((bK == 32U) ? 5U : 4U));
    const uint32_t kSteps = (kTotal + bK - 1U) >> bKShift;
    const uint32_t nFraC0 = bN >> 4U;

    if (ac.waitWave1) {
        if (pinW) {
            const uint32_t tail = ac.lateWave1 ? 2U : 3U;
            ac.mIssue0 = (kSteps > tail) ? (kSteps - tail) : ((kSteps >= 2U) ? 1U : 0U);
        } else {
            const uint32_t needSteps = (ac.loadC1Cnt + 2U) / 3U;
            const uint32_t maxTail = (kSteps * 3U) >> 3U;
            const uint32_t clampNeed = (needSteps > maxTail) ? maxTail : needSteps;
            const uint32_t tailSteps = (clampNeed < 4U) ? 4U : clampNeed;
            ac.mIssue0 = (kSteps > tailSteps) ? (kSteps - tailSteps) : 0U;
        }
    } else {
        ac.mIssue0 = 0U;
    }

    const int32_t rawOff = static_cast<int32_t>(qh0) - static_cast<int32_t>(pd.padTGlobal) - static_cast<int32_t>(l1Ih0);
    const uint8_t padTop = (rawOff <= 0) ? static_cast<uint8_t>(-rawOff) : 0U;
    const uint16_t mStartPt = static_cast<uint16_t>((rawOff > 0) ? (static_cast<uint32_t>(rawOff) * g.qW) : 0U);

    LocalTensor<T> l0A[2] = {
        LocalTensor<T>(TPosition::A2, 0U, L0_ELEMS),
        LocalTensor<T>(TPosition::A2, 32768U, L0_ELEMS)
    };
    LocalTensor<T> l0B[2] = {
        LocalTensor<T>(TPosition::B2, 0U, L0_ELEMS),
        LocalTensor<T>(TPosition::B2, 32768U, L0_ELEMS)
    };
    const uint32_t cSlot = st.useDoubleL0C ? (st.l0cCounter & 1U) : 0U;
    LocalTensor<float> l0C(TPosition::CO1, cSlot * 65536U, st.useDoubleL0C ? 16384U : 32768U);

    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evW4[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t evFixM = (cSlot == 0U) ? EVENT_ID4 : EVENT_ID5;

    LoadData3DParamsV2<T> ldA;
    ldA.padList[0] = pd.padL;
    ldA.padList[1] = pd.padR;
    ldA.padList[2] = padTop;
    ldA.padList[3] = 255U;
    ldA.l1H = static_cast<uint16_t>(l1H);
    ldA.l1W = static_cast<uint16_t>(td.W_in);
    ldA.channelSize = static_cast<uint16_t>(curC1 * C0);
    ldA.mExtension = static_cast<uint16_t>(bM);
    ldA.mStartPt = mStartPt;
    ldA.strideW = 1U;
    ldA.strideH = 1U;
    ldA.filterW = pd.fW;
    ldA.filterH = pd.fH;
    ldA.dilationFilterW = pd.dilW;
    ldA.dilationFilterH = pd.dilH;
    ldA.enTranspose = false;
    ldA.enSmallK = false;
    ldA.padValue = static_cast<T>(0);

    if (pinW) {
        LocalTensor<T> l1BPinned(TPosition::B1, 0U, 327680U / sizeof(T));
        for (uint32_t m = 0U; m < kSteps; ++m) {
            if ((ac.loadL1A || ac.waitWave1) && m == ac.mIssue0) {
                if (ac.waitWave1) {
                    CrossCoreWaitFlag<0x2>(10);
                    if (ac.copyPinnedWRest) {
                        const uint64_t cgWBase = static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned;
                        if (ac.wFirstPhaseOff > 0U) {
                            DataCopy(l1BPinned, gmWsW[cgWBase], ac.wFirstPhaseOff);
                        }
                        if (ac.wRestOff < g.totalWElemsAligned) {
                            DataCopy(
                                l1BPinned[ac.wRestOff],
                                gmWsW[cgWBase + ac.wRestOff],
                                g.totalWElemsAligned - ac.wRestOff);
                        }
                    }
                }
                if (ac.waitEv6BeforeL1A && st.ev6Pending) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                    st.ev6Pending = false;
                }
                if (ac.waitEv7BeforeL1A && st.ev7Pending) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                    st.ev7Pending = false;
                }
                if (ac.loadL1A) {
                    LocalTensor<T> nl1A(TPosition::A1, ac.dstL1ABase, ac.dstL1ACapElems);
                    CopyL1ASubWindow<T>(
                        nl1A, gmWsX, C1_in, td.H_in, td.W_in,
                        ac.loadN, ac.loadC1Base, ac.loadC1Cnt, ac.loadIh0, ac.loadL1H, 0U);
                    SetFlag<HardEvent::MTE2_MTE1>(ac.setEvAfterL1A);
                }
            }

            const uint32_t l0Slot = st.cStep & 1U;
            const uint32_t kOff = m << bKShift;
            const uint32_t curK = (kTotal - kOff < bK) ? (kTotal - kOff) : bK;

            if (st.cStep >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
            }

            ldA.kStartPt = static_cast<uint16_t>(kOff);
            ldA.kExtension = static_cast<uint16_t>(curK);
            if (m == 0U) {
                LoadData(l0A[l0Slot], l1A, ldA);
            } else {
                LoadData<T, LOAD3D_NO_RESET>(l0A[l0Slot], l1A, ldA);
            }

            const uint8_t rep2d = static_cast<uint8_t>((curK >> C0_SHIFT) * nFraC0);
            LoadData(
                l0B[l0Slot],
                l1BPinned[pd.wPhaseOff + (kGlobalBase + kOff) * bN],
                LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});

            SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
            WaitFlag<HardEvent::MTE1_M>(evL0[l0Slot]);

            if (initL0C && m == 0U) {
                const uint32_t waitThresh = st.useDoubleL0C ? 2U : 1U;
                if (st.l0cCounter >= waitThresh) {
                    WaitFlag<HardEvent::FIX_M>(evFixM);
                }
            } else if (UsesShortAccumulator(bM, bN)) {
                PipeBarrier<PIPE_M>();
            }

            const bool firstSubM = initL0C && (m == 0U);
            const bool streamFixM = flushFixpipe && (!st.useDoubleL0C);
            const uint8_t uFlagM = streamFixM ? ((m + 1U == kSteps) ? 3U : 2U) : 0U;
            if (firstSubM && useBiasBt) {
                MmadParams mm{
                    static_cast<uint16_t>(bM),
                    static_cast<uint16_t>(bN),
                    static_cast<uint16_t>(curK),
                    uFlagM, false, false
                };
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
            } else {
                MmadParams mm{
                    static_cast<uint16_t>(bM),
                    static_cast<uint16_t>(bN),
                    static_cast<uint16_t>(curK),
                    uFlagM, false, firstSubM
                };
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
            }
            SetFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
            ++st.cStep;
        }
    } else {
        const uint32_t stepShift = (td.aux1 > 0U && td.aux1 <= 393216U) ? 1U : 0U;
        const uint32_t grpK = bK << stepShift;
        const uint32_t grpKShift = bKShift + stepShift;
        const uint32_t l1WBase = stepShift ? 393216U : L1W_STREAM_BASE;
        const uint32_t l1WSlotBytes = L1W_STREAM_SLOT_BYTES << stepShift;
        const uint32_t l1WSlotElems = l1WSlotBytes / sizeof(T);
        const uint32_t gSteps = (kSteps + stepShift) >> stepShift;
        const uint64_t cgWsBase =
            static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned + pd.wPhaseOff + static_cast<uint64_t>(kGlobalBase) * bN;
        const uint32_t preG = (gSteps < 4U) ? gSteps : 4U;
        for (uint32_t gIdx = st.prefetchedNextW; gIdx < preG; ++gIdx) {
            const uint32_t wSlot = st.wStep & 3U;
            if (st.wStep >= 4U) {
                WaitFlag<HardEvent::MTE1_MTE2>(evW4[wSlot]);
            }
            const uint32_t kOff = gIdx << grpKShift;
            const uint32_t curKG = (kTotal - kOff < grpK) ? (kTotal - kOff) : grpK;
            LocalTensor<T> l1B(TPosition::B1, l1WBase + wSlot * l1WSlotBytes, l1WSlotElems);
            DataCopy(l1B, gmWsW[cgWsBase + static_cast<uint64_t>(kOff) * bN], curKG * bN);
            SetFlag<HardEvent::MTE2_MTE1>(evW4[wSlot]);
            ++st.wStep;
        }
        const uint32_t startConsG = st.wStep - preG;
        st.prefetchedNextW = 0U;

        const bool hasNextWin = (nextPIdx < g.numPhases) && (nextCurC1 > 0U);
        const uint32_t nextFHW = hasNextWin ? static_cast<uint32_t>(g.phases[nextPIdx].fHW) : 0U;
        const uint32_t nextKTotal = hasNextWin ? (nextCurC1 * nextFHW * C0) : 0U;
        const uint32_t nextKSteps = hasNextWin ? ((nextKTotal + bK - 1U) >> bKShift) : 0U;
        const uint32_t nextGSteps = (nextKSteps + stepShift) >> stepShift;
        const uint32_t nextPreLim = (nextGSteps < 4U) ? nextGSteps : 4U;
        const uint64_t nextCgWsBase = hasNextWin
            ? (static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned +
               g.phases[nextPIdx].wPhaseOff +
               static_cast<uint64_t>(nextC1Base * nextFHW * C0) * bN)
            : 0ULL;

        uint32_t dripLoaded = 0U;
        uint32_t dripChunk = ac.loadC1Cnt;
        if (ac.loadL1A && (kSteps > ac.mIssue0)) {
            const uint32_t availM = kSteps - ac.mIssue0;
            constexpr uint32_t MIN_DRIP_C1 = (sizeof(T) == 4U) ? 4U : 8U;
            dripChunk = MIN_DRIP_C1;
#pragma clang loop unroll(disable)
            while (dripChunk * availM < ac.loadC1Cnt) {
                ++dripChunk;
            }
        }

#pragma clang loop unroll(disable)
        for (uint32_t m = 0U; m < kSteps; ++m) {
            if ((ac.waitWave1 || ac.loadL1A) && m == ac.mIssue0) {
                if (ac.waitWave1) {
                    CrossCoreWaitFlag<0x2>(10);
                }
                if (ac.waitEv6BeforeL1A && st.ev6Pending) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                    st.ev6Pending = false;
                }
                if (ac.waitEv7BeforeL1A && st.ev7Pending) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                    st.ev7Pending = false;
                }
            }
            if (ac.loadL1A && m >= ac.mIssue0 && dripLoaded < ac.loadC1Cnt) {
                LocalTensor<T> nl1A(TPosition::A1, ac.dstL1ABase, ac.dstL1ACapElems);
                const uint32_t remC1 = ac.loadC1Cnt - dripLoaded;
                const uint32_t curDrip = (remC1 < dripChunk) ? remC1 : dripChunk;
                const uint32_t elemOff = dripLoaded * ac.loadL1H * td.W_in * C0;
                CopyL1ASubWindow<T>(
                    nl1A, gmWsX, C1_in, td.H_in, td.W_in,
                    ac.loadN, ac.loadC1Base + dripLoaded, curDrip, ac.loadIh0, ac.loadL1H, elemOff);
                dripLoaded += curDrip;
                if (dripLoaded >= ac.loadC1Cnt) {
                    SetFlag<HardEvent::MTE2_MTE1>(ac.setEvAfterL1A);
                }
            }

            const uint32_t gIdx = m >> stepShift;
            const uint32_t subM = m & stepShift;
            const bool isLastInG = (subM == stepShift) || (m + 1U == kSteps);
            const uint32_t wSlot = (startConsG + gIdx) & 3U;
            const uint32_t l0Slot = st.cStep & 1U;
            const uint32_t kOff = m << bKShift;
            const uint32_t curK = (kTotal - kOff < bK) ? (kTotal - kOff) : bK;

            if (subM == 0U) {
                WaitFlag<HardEvent::MTE2_MTE1>(evW4[wSlot]);
            }
            if (st.cStep >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
            }

            ldA.kStartPt = static_cast<uint16_t>(kOff);
            ldA.kExtension = static_cast<uint16_t>(curK);
            if (m == 0U) {
                LoadData(l0A[l0Slot], l1A, ldA);
            } else {
                LoadData<T, LOAD3D_NO_RESET>(l0A[l0Slot], l1A, ldA);
            }

            LocalTensor<T> l1B(TPosition::B1, l1WBase + wSlot * l1WSlotBytes, l1WSlotElems);
            const uint8_t rep2d = static_cast<uint8_t>((curK >> C0_SHIFT) * nFraC0);
            LoadData(l0B[l0Slot], l1B[subM * bK * bN], LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});

            SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
            if (isLastInG) {
                SetFlag<HardEvent::MTE1_MTE2>(evW4[wSlot]);
            }

            WaitFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
            if (initL0C && m == 0U) {
                const uint32_t waitThresh = st.useDoubleL0C ? 2U : 1U;
                if (st.l0cCounter >= waitThresh) {
                    WaitFlag<HardEvent::FIX_M>(evFixM);
                }
            } else if (UsesShortAccumulator(bM, bN)) {
                PipeBarrier<PIPE_M>();
            }

            const bool firstSubM = initL0C && (m == 0U);
            const bool streamFixM = flushFixpipe && (!st.useDoubleL0C);
            const uint8_t uFlagM = streamFixM ? ((m + 1U == kSteps) ? 3U : 2U) : 0U;
            if (firstSubM && useBiasBt) {
                MmadParams mm{
                    static_cast<uint16_t>(bM),
                    static_cast<uint16_t>(bN),
                    static_cast<uint16_t>(curK),
                    uFlagM, false, false
                };
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
            } else {
                MmadParams mm{
                    static_cast<uint16_t>(bM),
                    static_cast<uint16_t>(bN),
                    static_cast<uint16_t>(curK),
                    uFlagM, false, firstSubM
                };
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
            }
            SetFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
            ++st.cStep;

            if (isLastInG) {
                if (gIdx + 4U < gSteps) {
                    const uint32_t nextWSlot = st.wStep & 3U;
                    WaitFlag<HardEvent::MTE1_MTE2>(evW4[nextWSlot]);
                    const uint32_t nkOff = (gIdx + 4U) << grpKShift;
                    const uint32_t ncurKG = (kTotal - nkOff < grpK) ? (kTotal - nkOff) : grpK;
                    LocalTensor<T> nl1B(TPosition::B1, l1WBase + nextWSlot * l1WSlotBytes, l1WSlotElems);
                    DataCopy(nl1B, gmWsW[cgWsBase + static_cast<uint64_t>(nkOff) * bN], ncurKG * bN);
                    SetFlag<HardEvent::MTE2_MTE1>(evW4[nextWSlot]);
                    ++st.wStep;
                } else if ((!ac.waitWave1 || m >= ac.mIssue0) && st.prefetchedNextW < nextPreLim) {
                    const uint32_t nextWSlot = st.wStep & 3U;
                    if (st.wStep >= 4U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(evW4[nextWSlot]);
                    }
                    const uint32_t nkOff = st.prefetchedNextW << grpKShift;
                    const uint32_t ncurKG = (nextKTotal - nkOff < grpK) ? (nextKTotal - nkOff) : grpK;
                    LocalTensor<T> nl1B(TPosition::B1, l1WBase + nextWSlot * l1WSlotBytes, l1WSlotElems);
                    DataCopy(nl1B, gmWsW[nextCgWsBase + static_cast<uint64_t>(nkOff) * bN], ncurKG * bN);
                    SetFlag<HardEvent::MTE2_MTE1>(evW4[nextWSlot]);
                    ++st.wStep;
                    ++st.prefetchedNextW;
                }
            }
        }
    }

    if (flushFixpipe) {
        const bool streamFix = !st.useDoubleL0C;
        if (!streamFix) {
            SetFlag<HardEvent::M_FIX>(evFixM);
            WaitFlag<HardEvent::M_FIX>(evFixM);
        }

        DataCopyCO12DstParams co2gm(
            static_cast<uint16_t>(bN),
            static_cast<uint16_t>(bM),
            bM,
            bM,
            (sizeof(T) == 2U) ? QuantMode_t::F322F16 : QuantMode_t::NoQuant,
            0U,
            (sizeof(T) == 4U),
            false);
        if (streamFix) {
            co2gm.unitFlag = 3U;
        }
        DataCopy(gmWsOut[wsOutPhaseOff], l0C, co2gm);
        SetFlag<HardEvent::FIX_M>(evFixM);
        ++st.l0cCounter;
    }
}

template <typename T, uint32_t U_STRIDE = 2U, bool EARLY_S3 = false>
__aicore__ inline void RunPolyAicLoop(
    GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }

    HwSplitGeom g;
    BuildHwSplitGeom<U_STRIDE>(td, g);

    GlobalTensor<T> gmWsW, gmWsX, gmWsOut;
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace));
    gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes + td.wsXBytes));

    constexpr uint32_t C0 = 32U / sizeof(T);
    constexpr uint32_t C0_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;
    const uint32_t C1_in = td.C_in >> C0_SHIFT;

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = g.bN;

    const bool pinW = (g.totalWElemsAligned * static_cast<uint32_t>(sizeof(T)) <= 327680U);
    const uint32_t rawEarlyOrd = (td.aux0 >> 29U) & 3U;
    const uint32_t earlyOrd = (rawEarlyOrd > 0U) ? rawEarlyOrd : 1U;
    const uint32_t twoPassMode = (td.numHStrips >> 8U) & 0xFU;
    const uint32_t maxTileL1H = ComputeMaxTileL1H(td, g);
    const uint32_t l1ABase0 = (td.aux1 > 0U) ? (td.aux0 & 0x1FFFFFFFU) : (pinW ? 327680U : 0U);
    const uint32_t l1ATotalBytes = (td.aux1 > 0U) ? td.aux1 : (pinW ? 196608U : 458752U);
    const uint32_t l1ADoubleSlotBytes = l1ATotalBytes >> 1U;
    const uint32_t l1ADoubleSlotElems = l1ADoubleSlotBytes / sizeof(T);

    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;
    const bool threeWaveStage1 = (twoPassMode == 0U) && ((td.evenCoreOnly & 0x8000U) != 0U);
    const uint32_t c1SplitStage1 = (twoPassMode == 0U) ? (td.evenCoreOnly & 0x7FFFU) : 0U;
    const uint32_t numStage1Waves = (twoPassMode > 0U)
        ? 1U
        : (threeWaveStage1 ? 3U : ((c1SplitStage1 > 0U && c1SplitStage1 < C1_in) ? 2U : 1U));
    const uint32_t c1Win = (td.numCoBlocks > 0U && td.numCoBlocks <= C1_in) ? td.numCoBlocks : C1_in;
    const uint32_t remAfterWin0Bytes =
        (C1_in > c1Win) ? ((C1_in - c1Win) * maxTileL1H * td.W_in * C0 * static_cast<uint32_t>(sizeof(T))) : 0U;
    const uint32_t numWins = (c1Win >= C1_in) ? 1U : ((remAfterWin0Bytes <= l1ADoubleSlotBytes) ? 2U : 3U);
    if constexpr (EARLY_S3) {
        if (g.numPhases == 4U) {
            if (earlyOrd == 1U) {
                g.phaseOrder[0U] = (g.phases[1U].fHW > g.phases[0U].fHW) ? 1U : 0U;
                g.phaseOrder[1U] = 1U - g.phaseOrder[0U];
                g.phaseOrder[2U] = (g.phases[3U].fHW > g.phases[2U].fHW) ? 3U : 2U;
                g.phaseOrder[3U] = 5U - g.phaseOrder[2U];
            } else {
                if (g.phaseOrder[3U] <= 1U) {
                    if (g.phaseOrder[2U] >= 2U) {
                        const uint8_t tmpP = g.phaseOrder[2U];
                        g.phaseOrder[2U] = g.phaseOrder[3U];
                        g.phaseOrder[3U] = tmpP;
                    } else {
                        const uint8_t hiP = g.phaseOrder[1U];
                        g.phaseOrder[1U] = g.phaseOrder[2U];
                        g.phaseOrder[2U] = g.phaseOrder[3U];
                        g.phaseOrder[3U] = hiP;
                    }
                }
                if (!pinW && earlyOrd == 2U && (workerInCg & 1U) != 0U) {
                    const uint8_t tmpP = g.phaseOrder[1U];
                    g.phaseOrder[1U] = g.phaseOrder[2U];
                    g.phaseOrder[2U] = tmpP;
                }
            }
        }
    } else {
        if (numWins == 3U && g.numPhases == 4U) {
            const uint8_t tmpP = g.phaseOrder[2U];
            g.phaseOrder[2U] = g.phaseOrder[3U];
            g.phaseOrder[3U] = tmpP;
        }
    }
    const uint32_t maxWinC1 = (numWins == 2U && (C1_in - c1Win) > c1Win) ? (C1_in - c1Win) : c1Win;
    const uint32_t winL1ABytes = maxWinC1 * maxTileL1H * td.W_in * C0 * static_cast<uint32_t>(sizeof(T));
    const bool doubleL1A = (winL1ABytes <= l1ADoubleSlotBytes);

    const uint32_t firstPIdx = g.phaseOrder[0U];
    const HwPhaseDesc& pdFirst = g.phases[firstPIdx];
    const uint32_t firstWSplitElems = (numStage1Waves > 1U)
        ? (c1SplitStage1 * static_cast<uint32_t>(pdFirst.fHW) * bN * C0)
        : 0U;

    const uint32_t maxBM = ((ihStepClean * g.qW) + 15U) & ~15U;
    HwAicState st;
    st.useDoubleL0C = (maxBM * bN <= 16384U);

    PolyTileCursor cur;
    cur.Init(twoPassMode);
    uint32_t curN = 0U, curQh0 = 0U, curQh = 0U, curPass = 0U;
    bool hasCur = cur.Next(td, g, workersPerCg, workerInCg, ihStepClean, curN, curQh0, curQh, curPass);

    uint32_t curIh0 = 0U, curL1H = 1U;
    if (hasCur) {
        ComputeTileIhWindow(td, g, curQh0, curQh, curIh0, curL1H);
    }

    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t validBiasCols =
        (coGrp0 + bN <= td.C_out) ? bN : ((coGrp0 < td.C_out) ? (td.C_out - coGrp0) : 0U);
    const bool useBiasBt = (td.hasBias != 0U) && (validBiasCols > 0U);
    LocalTensor<float> c2Bias(TPosition::C2, 0U, 256U);
    if (hasCur && useBiasBt) {
        GlobalTensor<float> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        LocalTensor<float> l1BiasTmp(TPosition::C1, 0U, 256U);
        DataCopy(l1BiasTmp, gmB[coGrp0], validBiasCols);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        DataCopy(c2Bias, l1BiasTmp, validBiasCols);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }

    CrossCoreWaitFlag<0x2>(10);
    bool wavesAllReady = (numStage1Waves <= 1U);
    bool wave1PassWaited = (twoPassMode == 0U);
    if (hasCur && !wave1PassWaited && curPass > 0U) {
        CrossCoreWaitFlag<0x2>(10);
        wave1PassWaited = true;
    }
    if (!hasCur) {
        if (!wave1PassWaited) {
            CrossCoreWaitFlag<0x2>(10);
        }
        for (uint32_t w = 1U; w < numStage1Waves; ++w) {
            CrossCoreWaitFlag<0x2>(10);
        }
        return;
    }
    if (!wavesAllReady && (!doubleL1A || (pinW && numStage1Waves > 2U))) {
        for (uint32_t w = 1U; w < numStage1Waves; ++w) {
            CrossCoreWaitFlag<0x2>(10);
        }
        wavesAllReady = true;
    }

    if (pinW) {
        LocalTensor<T> l1BPinned(TPosition::B1, 0U, 327680U / sizeof(T));
        const uint64_t cgWBase = static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned;
        if (!wavesAllReady) {
            DataCopy(l1BPinned[pdFirst.wPhaseOff], gmWsW[cgWBase + pdFirst.wPhaseOff], firstWSplitElems);
        } else if ((workerInCg & 1U) != 0U && g.totalWElemsAligned >= 512U) {
            const uint32_t halfW = (g.totalWElemsAligned >> 1U) & ~255U;
            DataCopy(l1BPinned[halfW], gmWsW[cgWBase + halfW], g.totalWElemsAligned - halfW);
            DataCopy(l1BPinned, gmWsW[cgWBase], halfW);
        } else {
            DataCopy(l1BPinned, gmWsW[cgWBase], g.totalWElemsAligned);
        }
    }

    LocalTensor<T> l1ASlot0(TPosition::A1, l1ABase0, l1ADoubleSlotElems);
    LocalTensor<T> l1ASlot1(TPosition::A1, l1ABase0 + l1ADoubleSlotBytes, l1ADoubleSlotElems);
    LocalTensor<T> l1AFull(TPosition::A1, l1ABase0, l1ATotalBytes / sizeof(T));

    uint32_t xLoadCounter = 0U;
    if (doubleL1A) {
        const uint32_t initC1 = !wavesAllReady ? c1SplitStage1 : c1Win;
        CopyL1ASubWindow<T>(
            l1ASlot0, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, initC1, curIh0, curL1H, 0U);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        xLoadCounter = 1U;
    }

    while (hasCur) {
        const uint32_t tileIdx = st.tileCounter;
        uint32_t nextN = 0U, nextQh0 = 0U, nextCurQh = 0U, nextPass = curPass;
        const bool hasNext = cur.Next(td, g, workersPerCg, workerInCg, ihStepClean, nextN, nextQh0, nextCurQh, nextPass);
        uint32_t nextIh0 = 0U, nextL1H = 1U;
        if (hasNext) {
            ComputeTileIhWindow(td, g, nextQh0, nextCurQh, nextIh0, nextL1H);
        }
        const bool nextNeedsWave1 = (!wave1PassWaited) && hasNext && (nextPass > curPass);

        const uint32_t bM = ((curQh * g.qW) + 15U) & ~15U;
        const uint32_t l1Ih0 = curIh0;
        const uint32_t l1H = curL1H;

        const uint32_t wsSlot = tileIdx & 1U;
        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(9);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;

        const bool tile0SplitWave = (tileIdx == 0U) && !wavesAllReady;
        uint32_t schedMode = 0U;
        if (doubleL1A) {
            if (numWins == 1U && !tile0SplitWave) {
                schedMode = 1U;
            } else if (numWins <= 2U && !(tile0SplitWave && threeWaveStage1)) {
                schedMode = 2U;
            } else {
                schedMode = 3U;
            }
        }

        uint32_t curXSlot = 0U;
        if (schedMode == 0U) {
            if (st.ev7Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                st.ev7Pending = false;
            }
            CopyL1ASubWindow<T>(l1AFull, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, C1_in, l1Ih0, l1H, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        } else if (schedMode == 1U) {
            curXSlot = (xLoadCounter - 1U) & 1U;
            if (hasNext && !nextNeedsWave1) {
                const uint32_t nextXSlot = xLoadCounter & 1U;
                if (nextXSlot == 0U && st.ev6Pending) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                    st.ev6Pending = false;
                } else if (nextXSlot == 1U && st.ev7Pending) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                    st.ev7Pending = false;
                }
                LocalTensor<T>& nl1A = (nextXSlot == 0U) ? l1ASlot0 : l1ASlot1;
                CopyL1ASubWindow<T>(nl1A, gmWsX, C1_in, td.H_in, td.W_in, nextN, 0U, C1_in, nextIh0, nextL1H, 0U);
                SetFlag<HardEvent::MTE2_MTE1>((nextXSlot == 0U) ? EVENT_ID6 : EVENT_ID7);
                ++xLoadCounter;
            }
            WaitFlag<HardEvent::MTE2_MTE1>((curXSlot == 0U) ? EVENT_ID6 : EVENT_ID7);
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        }

        const uint32_t nSub = (schedMode <= 1U) ? 1U : schedMode;
        const uint32_t w0C1Mode3 = threeWaveStage1 ? c1SplitStage1 : c1Win;

#pragma clang loop unroll(disable)
        for (uint32_t ord = 0U; ord < g.numPhases; ++ord) {
            const uint32_t pIdx = g.phaseOrder[ord];
            const uint64_t phaseOff = slotBase + static_cast<uint64_t>(pIdx) * bN * bM;
            const bool isLastOrd = (ord + 1U == g.numPhases);

#pragma clang loop unroll(disable)
            for (uint32_t sub = 0U; sub < nSub; ++sub) {
                uint32_t l1Choice = 0U;
                uint32_t subBase = 0U;
                uint32_t subCnt = C1_in;
                bool initL0C = true;
                bool flushFix = true;
                uint32_t nextP = ~0U;
                uint32_t nextBase = 0U;
                uint32_t nextCnt = 0U;
                HwWinAsyncCtrl ac;

                if (schedMode <= 1U) {
                    l1Choice = (schedMode == 0U) ? 2U : curXSlot;
                    nextP = !isLastOrd ? g.phaseOrder[ord + 1U] : (hasNext ? firstPIdx : ~0U);
                    nextCnt = C1_in;
                    if (schedMode == 1U && isLastOrd && nextNeedsWave1) {
                        const uint32_t nextXSlot = xLoadCounter & 1U;
                        ac.waitWave1 = true;
                        ac.lateWave1 = (g.numPhases == 1U && tileIdx == 0U);
                        wave1PassWaited = true;
                        ac.loadL1A = true;
                        ac.waitEv6BeforeL1A = (nextXSlot == 0U);
                        ac.waitEv7BeforeL1A = (nextXSlot == 1U);
                        ac.setEvAfterL1A = (nextXSlot == 0U) ? EVENT_ID6 : EVENT_ID7;
                        ac.dstL1ABase = (nextXSlot == 0U) ? l1ABase0 : (l1ABase0 + l1ADoubleSlotBytes);
                        ac.dstL1ACapElems = l1ADoubleSlotElems;
                        ac.loadN = nextN;
                        ac.loadC1Base = 0U;
                        ac.loadC1Cnt = C1_in;
                        ac.loadIh0 = nextIh0;
                        ac.loadL1H = nextL1H;
                        ++xLoadCounter;
                    }
                } else if (schedMode == 2U) {
                    const uint32_t splitC1 = (numWins == 2U) ? c1Win : c1SplitStage1;
                    const uint32_t hiC1 = C1_in - splitC1;
                    const uint32_t nextTileInitC1 = (numWins == 2U) ? c1Win : C1_in;
                    if (sub == 0U) {
                        l1Choice = 0U;
                        subBase = 0U;
                        subCnt = splitC1;
                        initL0C = true;
                        flushFix = false;
                        nextP = pIdx;
                        nextBase = splitC1;
                        nextCnt = hiC1;
                        if (ord == 0U) {
                            ac.waitWave1 = tile0SplitWave;
                            ac.copyPinnedWRest = tile0SplitWave && pinW;
                            ac.wFirstPhaseOff = pdFirst.wPhaseOff;
                            ac.wRestOff = pdFirst.wPhaseOff + firstWSplitElems;
                            ac.loadL1A = true;
                            ac.waitEv7BeforeL1A = (tileIdx > 0U);
                            ac.setEvAfterL1A = EVENT_ID7;
                            ac.dstL1ABase = l1ABase0 + l1ADoubleSlotBytes;
                            ac.dstL1ACapElems = l1ADoubleSlotElems;
                            ac.loadN = curN;
                            ac.loadC1Base = splitC1;
                            ac.loadC1Cnt = hiC1;
                            ac.loadIh0 = l1Ih0;
                            ac.loadL1H = l1H;
                        }
                    } else {
                        if (ord == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                        }
                        l1Choice = 1U;
                        subBase = splitC1;
                        subCnt = hiC1;
                        initL0C = false;
                        flushFix = true;
                        nextP = !isLastOrd ? g.phaseOrder[ord + 1U] : (hasNext ? firstPIdx : ~0U);
                        nextBase = 0U;
                        nextCnt = !isLastOrd ? splitC1 : nextTileInitC1;
                        if (isLastOrd && hasNext) {
                            if (nextNeedsWave1) {
                                ac.waitWave1 = true;
                                wave1PassWaited = true;
                            }
                            ac.loadL1A = true;
                            ac.waitEv6BeforeL1A = true;
                            ac.setEvAfterL1A = EVENT_ID6;
                            ac.dstL1ABase = l1ABase0;
                            ac.dstL1ACapElems = l1ADoubleSlotElems;
                            ac.loadN = nextN;
                            ac.loadC1Base = 0U;
                            ac.loadC1Cnt = nextTileInitC1;
                            ac.loadIh0 = nextIh0;
                            ac.loadL1H = nextL1H;
                        }
                    }
                } else {
                    const uint32_t c1AlignK = (td.bK >> C0_SHIFT) > 0U ? (td.bK >> C0_SHIFT) : 1U;
                    const uint32_t w1Base = w0C1Mode3;
                    const uint32_t w1C1 = ComputeMode3Wave1C1(C1_in, w0C1Mode3, c1Win, c1AlignK);
                    const uint32_t w2Base = w1Base + w1C1;
                    const uint32_t w2C1 = C1_in - w2Base;
                    const bool revOrder = ((ord & 1U) != 0U);
                    const uint32_t firstBase = revOrder ? w2Base : 0U;
                    const uint32_t firstCnt  = revOrder ? w2C1 : w0C1Mode3;
                    const uint32_t lastBase  = revOrder ? 0U : w2Base;
                    const uint32_t lastCnt   = revOrder ? w0C1Mode3 : w2C1;

                    if (sub == 0U) {
                        l1Choice = 0U;
                        subBase = firstBase;
                        subCnt = firstCnt;
                        initL0C = true;
                        flushFix = false;
                        nextP = pIdx;
                        nextBase = w1Base;
                        nextCnt = w1C1;
                        if (ord == 0U && tileIdx == 0U) {
                            ac.waitWave1 = tile0SplitWave;
                            ac.copyPinnedWRest = tile0SplitWave && pinW;
                            ac.wFirstPhaseOff = pdFirst.wPhaseOff;
                            ac.wRestOff = pdFirst.wPhaseOff + firstWSplitElems;
                            ac.loadL1A = true;
                            ac.setEvAfterL1A = EVENT_ID7;
                            ac.dstL1ABase = l1ABase0 + l1ADoubleSlotBytes;
                            ac.dstL1ACapElems = l1ADoubleSlotElems;
                            ac.loadN = curN;
                            ac.loadC1Base = w1Base;
                            ac.loadC1Cnt = w1C1;
                            ac.loadIh0 = l1Ih0;
                            ac.loadL1H = l1H;
                        }
                    } else if (sub == 1U) {
                        if (ord == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                        }
                        l1Choice = 1U;
                        subBase = w1Base;
                        subCnt = w1C1;
                        initL0C = false;
                        flushFix = false;
                        nextP = pIdx;
                        nextBase = lastBase;
                        nextCnt = lastCnt;
                        ac.waitWave1 = (ord == 0U) && tile0SplitWave && threeWaveStage1;
                        ac.loadL1A = true;
                        ac.waitEv6BeforeL1A = true;
                        ac.setEvAfterL1A = EVENT_ID6;
                        ac.dstL1ABase = l1ABase0;
                        ac.dstL1ACapElems = l1ADoubleSlotElems;
                        ac.loadN = curN;
                        ac.loadC1Base = lastBase;
                        ac.loadC1Cnt = lastCnt;
                        ac.loadIh0 = l1Ih0;
                        ac.loadL1H = l1H;
                    } else {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                        l1Choice = 0U;
                        subBase = lastBase;
                        subCnt = lastCnt;
                        initL0C = false;
                        flushFix = true;
                        const uint32_t nextSlot0C1 = (numWins <= 2U) ? c1Win : w0C1Mode3;
                        nextP = !isLastOrd ? g.phaseOrder[ord + 1U] : (hasNext ? firstPIdx : ~0U);
                        nextBase = !isLastOrd ? lastBase : 0U;
                        nextCnt  = !isLastOrd ? lastCnt : nextSlot0C1;
                        if (isLastOrd && hasNext && numWins > 2U) {
                            ac.loadL1A = true;
                            ac.waitEv7BeforeL1A = true;
                            ac.setEvAfterL1A = EVENT_ID7;
                            ac.dstL1ABase = l1ABase0 + l1ADoubleSlotBytes;
                            ac.dstL1ACapElems = l1ADoubleSlotElems;
                            ac.loadN = nextN;
                            ac.loadC1Base = w1Base;
                            ac.loadC1Cnt = w1C1;
                            ac.loadIh0 = nextIh0;
                            ac.loadL1H = nextL1H;
                        }
                    }
                }

                const LocalTensor<T>& useL1A = (l1Choice == 1U) ? l1ASlot1 : ((l1Choice == 2U) ? l1AFull : l1ASlot0);
                RunHwWinGemm<T>(
                    useL1A, gmWsW, gmWsX, gmWsOut, c2Bias, useBiasBt, td, g,
                    pIdx, subBase, subCnt, initL0C, flushFix, nextP, nextBase, nextCnt,
                    cgIdx, curQh0, bM, l1Ih0, l1H, pinW, phaseOff, ac, st);

                if (schedMode == 2U) {
                    if (sub == 0U && isLastOrd) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                        st.ev6Pending = true;
                    } else if (sub == 1U && isLastOrd) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                        st.ev7Pending = true;
                        if (numWins == 1U) {
                            xLoadCounter = hasNext ? 1U : 0U;
                        }
                    }
                } else if (schedMode == 3U) {
                    if (sub == 0U) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                        st.ev6Pending = true;
                    } else if (sub == 1U && isLastOrd) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                        st.ev7Pending = true;
                    } else if (sub == 2U) {
                        if (isLastOrd && hasNext) {
                            const uint32_t nextSlot0C1 = (numWins <= 2U) ? c1Win : w0C1Mode3;
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                            st.ev6Pending = false;
                            CopyL1ASubWindow<T>(
                                l1ASlot0, gmWsX, C1_in, td.H_in, td.W_in, nextN, 0U, nextSlot0C1, nextIh0, nextL1H, 0U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                        } else if (isLastOrd) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                            st.ev6Pending = true;
                        }
                    }
                }
            }
            if constexpr (EARLY_S3) {
                if (ord == earlyOrd) {
                    CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                }
            }
        }

        if (schedMode == 0U) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            st.ev7Pending = true;
            if (nextNeedsWave1 && !wave1PassWaited) {
                CrossCoreWaitFlag<0x2>(10);
                wave1PassWaited = true;
            }
        } else if (schedMode == 1U) {
            if (curXSlot == 0U) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                st.ev6Pending = true;
            } else {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                st.ev7Pending = true;
            }
        }

        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        ++st.tileCounter;

        hasCur = hasNext;
        curN = nextN;
        curQh0 = nextQh0;
        curQh = nextCurQh;
        curPass = nextPass;
        curIh0 = nextIh0;
        curL1H = nextL1H;
    }

    if (!wave1PassWaited) {
        CrossCoreWaitFlag<0x2>(10);
        wave1PassWaited = true;
    }

    if (st.ev6Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        st.ev6Pending = false;
    }
    if (st.ev7Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        st.ev7Pending = false;
    }

    if (!pinW) {
        const event_t evW4[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
        const uint32_t remW = (st.wStep < 4U) ? st.wStep : 4U;
        for (uint32_t i = 0U; i < remW; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(evW4[(st.wStep - 1U - i) & 3U]);
        }
    }

    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const uint32_t remL0 = (st.cStep < 2U) ? st.cStep : 2U;
    for (uint32_t i = 0U; i < remL0; ++i) {
        WaitFlag<HardEvent::M_MTE1>(evL0[(st.cStep - 1U - i) & 1U]);
    }
    if (st.useDoubleL0C) {
        if (st.l0cCounter >= 1U) {
            WaitFlag<HardEvent::FIX_M>(((st.l0cCounter - 1U) & 1U) ? EVENT_ID5 : EVENT_ID4);
        }
        if (st.l0cCounter >= 2U) {
            WaitFlag<HardEvent::FIX_M>(((st.l0cCounter - 2U) & 1U) ? EVENT_ID5 : EVENT_ID4);
        }
    } else if (st.l0cCounter >= 1U) {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
    }
    const uint32_t remWs = (st.tileCounter < 2U) ? st.tileCounter : 2U;
    for (uint32_t i = 0U; i < remWs; ++i) {
        CrossCoreWaitFlag<0x2>(9);
    }
}

template <typename T, uint32_t U_STRIDE>
__aicore__ inline void RunPolyAivLoop(
    GM_ADDR x, GM_ADDR w, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t totalAiv = td.usedAic * 2U;
    if (aicIdx >= td.usedAic) {
        return;
    }

    HwSplitGeom g;
    BuildHwSplitGeom<U_STRIDE>(td, g);

    GlobalTensor<T> gmX, gmW, gmWsW, gmWsX, gmWsOut, gmY;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace));
    gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes + td.wsXBytes));

    HwStage1PackAiv<T>(gmX, gmW, gmWsW, gmWsX, td, g, aivIdx, totalAiv);

    constexpr uint32_t P_ELEMS = 32768U / sizeof(T);
    constexpr uint32_t ROW_ELEMS = 16384U / sizeof(T);
    constexpr uint32_t OUT_ELEMS = 32768U / sizeof(T);
    constexpr uint32_t CH_GRP = (sizeof(T) == 2U) ? 16U : 8U;
    constexpr uint32_t CH_GRP_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;

    LocalTensor<T> ubP[2] = {
        LocalTensor<T>(TPosition::VECCALC, 0U, P_ELEMS),
        LocalTensor<T>(TPosition::VECCALC, 32768U, P_ELEMS)
    };
    LocalTensor<T> ubRowEven(TPosition::VECCALC, 65536U, ROW_ELEMS);
    LocalTensor<T> ubRowOdd(TPosition::VECCALC, 81920U, ROW_ELEMS);
    LocalTensor<T> ubOutA(TPosition::VECCALC, 114688U, OUT_ELEMS);
    LocalTensor<T> ubOutB(TPosition::VECCALC, 147456U, OUT_ELEMS);

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = g.bN;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t numGrp = bN >> CH_GRP_SHIFT;
    uint32_t myGrpStart = 0U, myGrpCnt = 0U;
    GetBalancedSlice(numGrp, 2U, subIdx, myGrpStart, myGrpCnt);
    const uint32_t planeElems = td.H_out * td.W_out;
    const uint32_t twoPassMode = (td.numHStrips >> 8U) & 0xFU;
    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;

    __ubuf__ T* rowEvenPtr = reinterpret_cast<__ubuf__ T*>(ubRowEven.GetPhyAddr());
    __ubuf__ T* rowOddPtr  = reinterpret_cast<__ubuf__ T*>(ubRowOdd.GetPhyAddr());

    AivOutPipeState ost;
    uint32_t pChunkCounter = 0U;
    const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

    PolyTileCursor cur;
    cur.Init(twoPassMode);
    uint32_t curTileN = 0U, curTileQh0 = 0U, curTileQh = 0U, dummyPass = 0U;
    bool hasCurTile = cur.Next(td, g, workersPerCg, workerInCg, ihStepClean, curTileN, curTileQh0, curTileQh, dummyPass);

    while (hasCurTile) {
        const uint32_t nIdx = curTileN;
        const uint32_t qh0 = curTileQh0;
        const uint32_t curQh = curTileQh;
        hasCurTile = cur.Next(td, g, workersPerCg, workerInCg, ihStepClean, curTileN, curTileQh0, curTileQh, dummyPass);

        const uint32_t bM = ((curQh * g.qW) + 15U) & ~15U;
        const uint32_t ohStart = qh0 * U_STRIDE;
        const uint32_t ohLim = ((qh0 + curQh) * U_STRIDE < td.H_out) ? ((qh0 + curQh) * U_STRIDE) : td.H_out;
        const uint32_t flushRows = ohLim - ohStart;

        const uint32_t wsSlot = ost.tileCounter & 1U;
        if (numGrp > 1U && ((numGrp & 1U) != 0U)) {
            GetBalancedSlice(numGrp, 2U, subIdx ^ wsSlot, myGrpStart, myGrpCnt);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        ++ost.tileCounter;

        CrossCoreWaitFlag<0x2>(8);
        if (myGrpCnt == 0U || flushRows == 0U) {
            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
        } else {
            const uint32_t planeElemsP = bM << CH_GRP_SHIFT;
            constexpr uint32_t NUM_PH = (U_STRIDE == 1U) ? 1U : 4U;

            for (uint32_t li = 0U; li < myGrpCnt; ++li) {
                const uint32_t prefLim = (li == 0U) ? ((myGrpCnt > 1U) ? 2U : 1U) : ((li + 1U < myGrpCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
                for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                    const uint32_t ldLi = (li == 0U) ? pf : (li + 1U);
                    const uint32_t ldSlot = pChunkCounter & 1U;
                    if (pChunkCounter >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(evP[ldSlot]);
                    }
                    const uint32_t grp = myGrpStart + ldLi;
#pragma clang loop unroll(disable)
                    for (uint32_t p = 0U; p < NUM_PH; ++p) {
                        const uint64_t srcOff = slotBase + static_cast<uint64_t>(p * numGrp + grp) * planeElemsP;
                        DataCopy(ubP[ldSlot][p * planeElemsP], gmWsOut[srcOff], planeElemsP);
                    }
                    if (ldLi + 1U == myGrpCnt) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }
                    SetFlag<HardEvent::MTE2_V>(evP[ldSlot]);
                    ++pChunkCounter;
                }

                const uint32_t curSlot = (pChunkCounter - ((li + 1U < myGrpCnt) ? 2U : 1U)) & 1U;
                WaitFlag<HardEvent::MTE2_V>(evP[curSlot]);
                __ubuf__ T* pSlotPtr = reinterpret_cast<__ubuf__ T*>(ubP[curSlot].GetPhyAddr());

                const uint32_t coBase = coGrp0 + ((myGrpStart + li) << CH_GRP_SHIFT);
                const uint32_t validCh = (coBase + CH_GRP <= td.C_out) ? CH_GRP : (coBase < td.C_out ? (td.C_out - coBase) : 0U);
                if (validCh == 0U) {
                    SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                    continue;
                }

                const uint32_t outSlot = ost.outCounter & 1U;
                const event_t evO = (outSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                const uint64_t yOff0 =
                    (static_cast<uint64_t>(nIdx) * td.C_out + coBase) * planeElems + static_cast<uint64_t>(ohStart) * td.W_out;

                if constexpr (U_STRIDE == 1U) {
                    const uint32_t outElems = flushRows * td.W_out;
                    const uint32_t outBytes = outElems * static_cast<uint32_t>(sizeof(T));
                    if (ost.outCounter >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evO);
                    }
                    LocalTensor<T>& dstT = (outSlot == 0U) ? ubOutA : ubOutB;
                    if constexpr (sizeof(T) == 2U) {
                        TransPx16To16xPF16(reinterpret_cast<__ubuf__ half*>(dstT.GetPhyAddr()), pSlotPtr, bM);
                    } else {
                        TransPx8To8xPF32(reinterpret_cast<__ubuf__ float*>(dstT.GetPhyAddr()), pSlotPtr, bM);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(evP[curSlot]);

                    SetFlag<HardEvent::V_MTE3>(evO);
                    WaitFlag<HardEvent::V_MTE3>(evO);
                    const uint32_t srcGapBlks = ((bM * static_cast<uint32_t>(sizeof(T))) - ((outBytes + 31U) & ~31U)) >> 5U;
                    const uint32_t dstGapBytes = (planeElems - outElems) * static_cast<uint32_t>(sizeof(T));
                    if (((outBytes & 31U) == 0U) && ((dstGapBytes & 31U) == 0U) &&
                        (((yOff0 * static_cast<uint64_t>(sizeof(T))) & 31ULL) == 0ULL) &&
                        ((dstGapBytes >> 5U) <= 65535U)) {
                        DataCopy(
                            gmY[yOff0], dstT,
                            DataCopyParams{
                                static_cast<uint16_t>(validCh),
                                static_cast<uint16_t>(outBytes >> 5U),
                                static_cast<uint16_t>(srcGapBlks),
                                static_cast<uint16_t>(dstGapBytes >> 5U)});
                    } else {
                        DataCopyPad(
                            gmY[yOff0], dstT,
                            DataCopyExtParams{static_cast<uint16_t>(validCh), outBytes, srcGapBlks, dstGapBytes, 0U});
                    }
                    SetFlag<HardEvent::MTE3_V>(evO);
                    ++ost.outCounter;
                } else {
                    const uint32_t rowPitch = 2U * g.qW;
                    const uint32_t chStride = 2U * bM;
                    const uint32_t chOutElems = flushRows * rowPitch;
                    const uint16_t evenRows = static_cast<uint16_t>((flushRows + 1U) >> 1U);
                    const uint16_t oddRows = static_cast<uint16_t>(flushRows >> 1U);
                    const uint32_t outElems = flushRows * td.W_out;
                    const uint32_t validRowBytes = td.W_out * static_cast<uint32_t>(sizeof(T));

                    if constexpr (sizeof(T) == 2U) {
                        TransInterleave2Px16To16x2PF16(rowEvenPtr, pSlotPtr + 0U * planeElemsP, pSlotPtr + 1U * planeElemsP, bM);
                        if (oddRows > 0U) {
                            TransInterleave2Px16To16x2PF16(rowOddPtr, pSlotPtr + 2U * planeElemsP, pSlotPtr + 3U * planeElemsP, bM);
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);

                        if (ost.outCounter >= 2U) {
                            WaitFlag<HardEvent::MTE3_V>(evO);
                        }
                        LocalTensor<half>& dstH = (outSlot == 0U) ? ubOutA : ubOutB;
                        __ubuf__ uint16_t* dstBasePtr = reinterpret_cast<__ubuf__ uint16_t*>(dstH.GetPhyAddr());
                        const uint16_t rowBlks = static_cast<uint16_t>(rowPitch >> 4U);
                        if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
                            for (uint32_t c = 0U; c < validCh; ++c) {
                                __ubuf__ uint16_t* dstPtr = dstBasePtr + c * chOutElems;
                                copy_ubuf_to_ubuf(
                                    dstPtr,
                                    reinterpret_cast<__ubuf__ uint16_t*>(rowEvenPtr + c * chStride),
                                    0, evenRows, rowBlks, 0U, (oddRows > 0U) ? rowBlks : 0U);
                                if (oddRows > 0U) {
                                    copy_ubuf_to_ubuf(
                                        dstPtr + rowPitch,
                                        reinterpret_cast<__ubuf__ uint16_t*>(rowOddPtr + c * chStride),
                                        0, oddRows, rowBlks, 0U, rowBlks);
                                }
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE3>(evO);
                        WaitFlag<HardEvent::V_MTE3>(evO);

                        if (td.W_out == rowPitch && (((planeElems * 2U) & 31U) == 0U) && (((yOff0 * 2ULL) & 31ULL) == 0ULL)) {
                            const uint32_t outBlks = (outElems * 2U) >> 5U;
                            const uint32_t dstGapBlks = ((planeElems - outElems) * 2U) >> 5U;
                            if (dstGapBlks <= 65535U) {
                                DataCopy(
                                    gmY[yOff0], dstH,
                                    DataCopyParams{
                                        static_cast<uint16_t>(validCh),
                                        static_cast<uint16_t>(outBlks),
                                        0U,
                                        static_cast<uint16_t>(dstGapBlks)});
                            } else {
#pragma clang loop unroll(disable)
                                for (uint32_t c = 0U; c < validCh; ++c) {
                                    DataCopy(gmY[yOff0 + static_cast<uint64_t>(c) * planeElems], dstH[c * chOutElems], outElems);
                                }
                            }
                        } else {
                            const uint32_t srcGapBlks = rowBlks - ((validRowBytes + 31U) >> 5U);
#pragma clang loop unroll(disable)
                            for (uint32_t c = 0U; c < validCh; ++c) {
                                DataCopyPad(
                                    gmY[yOff0 + static_cast<uint64_t>(c) * planeElems],
                                    dstH[c * chOutElems],
                                    {static_cast<uint16_t>(flushRows), validRowBytes, srcGapBlks, 0U, 0U});
                            }
                        }
                        SetFlag<HardEvent::MTE3_V>(evO);
                        ++ost.outCounter;
                    } else {
                        TransInterleave2Px8To8x2PF32(rowEvenPtr, pSlotPtr + 0U * planeElemsP, pSlotPtr + 1U * planeElemsP, bM);
                        if (oddRows > 0U) {
                            TransInterleave2Px8To8x2PF32(rowOddPtr, pSlotPtr + 2U * planeElemsP, pSlotPtr + 3U * planeElemsP, bM);
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);

                        if (ost.outCounter >= 2U) {
                            WaitFlag<HardEvent::MTE3_V>(evO);
                        }
                        LocalTensor<float>& dstF = (outSlot == 0U) ? ubOutA : ubOutB;
                        __ubuf__ uint32_t* dstBasePtr = reinterpret_cast<__ubuf__ uint32_t*>(dstF.GetPhyAddr());
                        const uint16_t rowBlks = static_cast<uint16_t>(rowPitch >> 3U);
                        if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
                            for (uint32_t c = 0U; c < validCh; ++c) {
                                __ubuf__ uint32_t* dstPtr = dstBasePtr + c * chOutElems;
                                copy_ubuf_to_ubuf(
                                    dstPtr,
                                    reinterpret_cast<__ubuf__ uint32_t*>(rowEvenPtr + c * chStride),
                                    0, evenRows, rowBlks, 0U, (oddRows > 0U) ? rowBlks : 0U);
                                if (oddRows > 0U) {
                                    copy_ubuf_to_ubuf(
                                        dstPtr + rowPitch,
                                        reinterpret_cast<__ubuf__ uint32_t*>(rowOddPtr + c * chStride),
                                        0, oddRows, rowBlks, 0U, rowBlks);
                                }
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE3>(evO);
                        WaitFlag<HardEvent::V_MTE3>(evO);

                        if (td.W_out == rowPitch && (((planeElems * 4U) & 31U) == 0U) && (((yOff0 * 4ULL) & 31ULL) == 0ULL)) {
                            const uint32_t outBlks = (outElems * 4U) >> 5U;
                            const uint32_t dstGapBlks = ((planeElems - outElems) * 4U) >> 5U;
                            if (dstGapBlks <= 65535U) {
                                DataCopy(
                                    gmY[yOff0], dstF,
                                    DataCopyParams{
                                        static_cast<uint16_t>(validCh),
                                        static_cast<uint16_t>(outBlks),
                                        0U,
                                        static_cast<uint16_t>(dstGapBlks)});
                            } else {
#pragma clang loop unroll(disable)
                                for (uint32_t c = 0U; c < validCh; ++c) {
                                    DataCopy(gmY[yOff0 + static_cast<uint64_t>(c) * planeElems], dstF[c * chOutElems], outElems);
                                }
                            }
                        } else {
                            const uint32_t srcGapBlks = rowBlks - ((validRowBytes + 31U) >> 5U);
#pragma clang loop unroll(disable)
                            for (uint32_t c = 0U; c < validCh; ++c) {
                                DataCopyPad(
                                    gmY[yOff0 + static_cast<uint64_t>(c) * planeElems],
                                    dstF[c * chOutElems],
                                    {static_cast<uint16_t>(flushRows), validRowBytes, srcGapBlks, 0U, 0U});
                            }
                        }
                        SetFlag<HardEvent::MTE3_V>(evO);
                        ++ost.outCounter;
                    }
                }
            }
        }
    }

    if (pChunkCounter >= 1U) {
        WaitFlag<HardEvent::V_MTE2>(evP[(pChunkCounter - 1U) & 1U]);
    }
    if (pChunkCounter >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(evP[(pChunkCounter - 2U) & 1U]);
    }
    if (ost.outCounter >= 1U) {
        WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 1U) & 1U) ? EVENT_ID3 : EVENT_ID2);
    }
    if (ost.outCounter >= 2U) {
        WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 2U) & 1U) ? EVENT_ID3 : EVENT_ID2);
    }
}

template <typename T>
__aicore__ inline void RunPolyAivLoopEarlyS3(
    GM_ADDR x, GM_ADDR w, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t totalAiv = td.usedAic * 2U;
    if (aicIdx >= td.usedAic) {
        return;
    }

    HwSplitGeom g;
    BuildHwSplitGeom<2U>(td, g);

    GlobalTensor<T> gmX, gmW, gmWsW, gmWsX, gmWsOut, gmY;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace));
    gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes + td.wsXBytes));

    HwStage1PackAiv<T>(gmX, gmW, gmWsW, gmWsX, td, g, aivIdx, totalAiv);

    constexpr uint32_t P_ELEMS = 16384U / sizeof(T);
    constexpr uint32_t CH_GRP = (sizeof(T) == 2U) ? 16U : 8U;
    constexpr uint32_t CH_GRP_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;

    LocalTensor<T> ubP[2] = {
        LocalTensor<T>(TPosition::VECCALC, 0U, P_ELEMS),
        LocalTensor<T>(TPosition::VECCALC, 16384U, P_ELEMS)
    };
    LocalTensor<float> ubAllEvenF32(TPosition::VECCALC, 32768U, 27648U);
    LocalTensor<half>  ubAllEven16(TPosition::VECCALC, 32768U, 40960U);
    LocalTensor<half>  ubRowOdd16(TPosition::VECCALC, 114688U, 8192U);
    LocalTensor<float> ubOutA(TPosition::VECCALC, 122880U, 8192U);
    LocalTensor<half>  ubOut16A(TPosition::VECCALC, 131072U, 16384U);
    LocalTensor<float> ubOutB(TPosition::VECCALC, 155648U, 8192U);
    LocalTensor<half>  ubOut16B(TPosition::VECCALC, 163840U, 16384U);
    LocalTensor<float> ubOutWideF32(TPosition::VECCALC, 159744U, 8192U);
    LocalTensor<float> ubOutWideBF32(TPosition::VECCALC, 32768U, 8192U);

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = g.bN;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t numGrp = bN >> CH_GRP_SHIFT;
    uint32_t myGrpStart = 0U, myGrpCnt = 0U;
    GetBalancedSlice(numGrp, 2U, subIdx, myGrpStart, myGrpCnt);
    const bool wideEvenF32 = (sizeof(T) == 4U) && (myGrpCnt > 4U);
    LocalTensor<float> ubRowScratchF32(TPosition::VECCALC, wideEvenF32 ? 143360U : 98304U, 4096U);
    const uint32_t planeElems = td.H_out * td.W_out;
    const uint32_t twoPassMode = (td.numHStrips >> 8U) & 0xFU;
    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;

    __ubuf__ float* allEvenF32Ptr = reinterpret_cast<__ubuf__ float*>(ubAllEvenF32.GetPhyAddr());
    __ubuf__ half*  allEven16Ptr  = reinterpret_cast<__ubuf__ half*>(ubAllEven16.GetPhyAddr());
    __ubuf__ float* rowScratchPtr = reinterpret_cast<__ubuf__ float*>(ubRowScratchF32.GetPhyAddr());
    __ubuf__ half*  rowOdd16Ptr   = reinterpret_cast<__ubuf__ half*>(ubRowOdd16.GetPhyAddr());

    AivOutPipeState ost;
    uint32_t pChunkCounter = 0U;
    const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

    PolyTileCursor cur;
    cur.Init(twoPassMode);
    uint32_t dummyPass = 0U;

    while (true) {
        uint32_t nIdx = 0U, qh0 = 0U, curQh = 0U;
        if (!cur.Next(td, g, workersPerCg, workerInCg, ihStepClean, nIdx, qh0, curQh, dummyPass)) break;

        const uint32_t bM = ((curQh * g.qW) + 15U) & ~15U;
        const uint32_t ohStart = qh0 * 2U;
        const uint32_t ohLim = ((qh0 + curQh) * 2U < td.H_out) ? ((qh0 + curQh) * 2U) : td.H_out;
        const uint32_t flushRows = ohLim - ohStart;

        const uint32_t wsSlot = ost.tileCounter & 1U;
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        ++ost.tileCounter;

        if (myGrpCnt == 0U || flushRows == 0U) {
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
        } else {
            const uint32_t planeElemsP = bM << CH_GRP_SHIFT;
            const uint32_t evenBlockStride = (2U * bM) << CH_GRP_SHIFT;

            bool wideEv2Pend = false;
            bool wideEv3Pend = false;
#pragma clang loop unroll(disable)
            for (uint32_t par = 0U; par < 2U; ++par) {
                CrossCoreWaitFlag<0x2>(8);
                const uint32_t pBase = par << 1U;
#pragma clang loop unroll(disable)
                for (uint32_t li = 0U; li < myGrpCnt; ++li) {
                    const uint32_t prefLim = (li == 0U) ? ((myGrpCnt > 1U) ? 2U : 1U) : ((li + 1U < myGrpCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
                    for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                        const uint32_t ldLi = (li == 0U) ? pf : (li + 1U);
                        const uint32_t ldSlot = pChunkCounter & 1U;
                        if (pChunkCounter >= 2U) {
                            WaitFlag<HardEvent::V_MTE2>(evP[ldSlot]);
                        }
                        const uint32_t grp = myGrpStart + ldLi;
                        DataCopy(ubP[ldSlot][0U],          gmWsOut[slotBase + static_cast<uint64_t>(pBase * numGrp + grp) * planeElemsP], planeElemsP);
                        DataCopy(ubP[ldSlot][planeElemsP], gmWsOut[slotBase + static_cast<uint64_t>((pBase + 1U) * numGrp + grp) * planeElemsP], planeElemsP);
                        if (par == 1U && ldLi + 1U == myGrpCnt) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                        SetFlag<HardEvent::MTE2_V>(evP[ldSlot]);
                        ++pChunkCounter;
                    }

                    const uint32_t curSlot = (pChunkCounter - ((li + 1U < myGrpCnt) ? 2U : 1U)) & 1U;
                    WaitFlag<HardEvent::MTE2_V>(evP[curSlot]);
                    __ubuf__ T* pSlotPtr = reinterpret_cast<__ubuf__ T*>(ubP[curSlot].GetPhyAddr());

                    const uint32_t coBase = coGrp0 + ((myGrpStart + li) << CH_GRP_SHIFT);
                    const uint32_t validCh = (coBase + CH_GRP <= td.C_out) ? CH_GRP : (coBase < td.C_out ? (td.C_out - coBase) : 0U);
                    if (par == 1U && validCh == 0U) {
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                        continue;
                    }

                    const uint32_t rowPitch = 2U * g.qW;
                    const uint32_t chStride = 2U * bM;
                    const uint32_t chOutElems = flushRows * rowPitch;
                    const uint16_t evenRows = static_cast<uint16_t>((flushRows + 1U) >> 1U);
                    const uint16_t oddRows = static_cast<uint16_t>(flushRows >> 1U);
                    const uint32_t outElems = flushRows * td.W_out;

                    if constexpr (sizeof(T) == 2U) {
                        if (par == 0U) {
                            TransInterleave2Px16To16x2PF16(allEven16Ptr + li * evenBlockStride, pSlotPtr, pSlotPtr + planeElemsP, bM);
                            PipeBarrier<PIPE_V>();
                            SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                            continue;
                        }
                        if (oddRows > 0U) {
                            TransInterleave2Px16To16x2PF16(rowOdd16Ptr, pSlotPtr, pSlotPtr + planeElemsP, bM);
                            PipeBarrier<PIPE_V>();
                        }
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);

                        const uint32_t outSlot = ost.outCounter & 1U;
                        const event_t evO = (outSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                        if (ost.outCounter >= 2U) {
                            WaitFlag<HardEvent::MTE3_V>(evO);
                        }
                        LocalTensor<half>& dstH = (outSlot == 0U) ? ubOut16A : ubOut16B;
                        __ubuf__ uint16_t* dstBasePtr = reinterpret_cast<__ubuf__ uint16_t*>(dstH.GetPhyAddr());
                        __ubuf__ half* myEven16 = allEven16Ptr + li * evenBlockStride;
                        const uint16_t rowBlks = static_cast<uint16_t>(rowPitch >> 4U);
                        if ASCEND_IS_AIV {
                            JoinHalfParityRows(dstBasePtr, myEven16, rowOdd16Ptr, validCh,
                                               rowPitch, chStride, evenRows, oddRows);
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE3>(evO);
                        WaitFlag<HardEvent::V_MTE3>(evO);

                        const uint64_t yOff0 =
                            (static_cast<uint64_t>(nIdx) * td.C_out + coBase) * planeElems + static_cast<uint64_t>(ohStart) * td.W_out;
                        if (td.W_out == rowPitch && (((planeElems * 2U) & 31U) == 0U)) {
                            const uint32_t outBlks = (outElems * 2U) >> 5U;
                            const uint32_t dstGapBlks = ((planeElems - outElems) * 2U) >> 5U;
                            DataCopy(
                                gmY[yOff0], dstH,
                                DataCopyParams{
                                    static_cast<uint16_t>(validCh),
                                    static_cast<uint16_t>(outBlks),
                                    0U,
                                    static_cast<uint16_t>(dstGapBlks)});
                        } else {
                            const uint32_t validRowBytes = td.W_out * 2U;
                            const uint32_t srcGapBlks = rowBlks - ((validRowBytes + 31U) >> 5U);
#pragma clang loop unroll(disable)
                            for (uint32_t c = 0U; c < validCh; ++c) {
                                DataCopyPad(
                                    gmY[yOff0 + static_cast<uint64_t>(c) * planeElems],
                                    dstH[c * chOutElems],
                                    {static_cast<uint16_t>(flushRows), validRowBytes, srcGapBlks, 0U, 0U});
                            }
                        }
                        SetFlag<HardEvent::MTE3_V>(evO);
                        ++ost.outCounter;
                    } else {
                        __ubuf__ float* interDstPtr =
                            (par == 0U) ? (allEvenF32Ptr + li * evenBlockStride) : rowScratchPtr;
                        TransInterleave2Px8To8x2PF32(interDstPtr, pSlotPtr, pSlotPtr + planeElemsP, bM);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                        if (par == 0U) {
                            continue;
                        }

                        const uint32_t outSlot = ost.outCounter & 1U;
                        const event_t evO = (outSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                        const bool useWideB = wideEvenF32 && ((li & 1U) != 0U) && (li * evenBlockStride >= 8192U);
                        const event_t evF = wideEvenF32 ? (useWideB ? EVENT_ID3 : EVENT_ID2) : evO;
                        if (wideEvenF32 ? (useWideB ? wideEv3Pend : wideEv2Pend) : (ost.outCounter >= 2U)) {
                            WaitFlag<HardEvent::MTE3_V>(evF);
                        }
                        LocalTensor<float>& dstF = wideEvenF32
                            ? (useWideB ? ubOutWideBF32 : ubOutWideF32)
                            : ((outSlot == 0U) ? ubOutA : ubOutB);
                        __ubuf__ uint32_t* dstBasePtr = reinterpret_cast<__ubuf__ uint32_t*>(dstF.GetPhyAddr());
                        __ubuf__ float* myEvenF32 = allEvenF32Ptr + li * evenBlockStride;
                        const uint16_t rowBlks = static_cast<uint16_t>(rowPitch >> 3U);

                        if ASCEND_IS_AIV {
                            JoinFloatParityRows(
                                dstBasePtr, myEvenF32, rowScratchPtr,
                                validCh, rowPitch, chStride, 0U, evenRows, oddRows);
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE3>(evF);
                        WaitFlag<HardEvent::V_MTE3>(evF);

                        const uint64_t yPlane0 = (static_cast<uint64_t>(nIdx) * td.C_out + coBase) * planeElems;
                        const uint64_t yMidOff0 = yPlane0 + static_cast<uint64_t>(ohStart) * td.W_out;
                        if (td.W_out == rowPitch && (((planeElems * 4U) & 31U) == 0U)) {
                            const uint32_t outBlks = (outElems * 4U) >> 5U;
                            const uint32_t dstGapBlks = ((planeElems - outElems) * 4U) >> 5U;
                            DataCopy(
                                gmY[yMidOff0], dstF,
                                DataCopyParams{
                                    static_cast<uint16_t>(validCh),
                                    static_cast<uint16_t>(outBlks),
                                    0U,
                                    static_cast<uint16_t>(dstGapBlks)});
                        } else {
                            const uint32_t validRowBytes = td.W_out * 4U;
                            const uint32_t srcGapBlks = rowBlks - ((validRowBytes + 31U) >> 5U);
#pragma clang loop unroll(disable)
                            for (uint32_t c = 0U; c < validCh; ++c) {
                                DataCopyPad(
                                    gmY[yPlane0 + static_cast<uint64_t>(c) * planeElems + static_cast<uint64_t>(ohStart) * td.W_out],
                                    dstF[c * chOutElems],
                                    {static_cast<uint16_t>(flushRows), validRowBytes, srcGapBlks, 0U, 0U});
                            }
                        }
                        SetFlag<HardEvent::MTE3_V>(evF);
                        if (wideEvenF32) {
                            if (useWideB) wideEv3Pend = true;
                            else wideEv2Pend = true;
                        }
                        ++ost.outCounter;
                    }
                }
                if (par == 1U && wideEvenF32) {
                    if (wideEv2Pend) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    if (wideEv3Pend) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                }
            }
        }
    }

#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((pChunkCounter < 2U) ? pChunkCounter : 2U); ++s) {
        WaitFlag<HardEvent::V_MTE2>(evP[(pChunkCounter - 1U - s) & 1U]);
    }
    if (!wideEvenF32) {
#pragma clang loop unroll(disable)
        for (uint32_t s = 0U; s < ((ost.outCounter < 2U) ? ost.outCounter : 2U); ++s) {
            WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 1U - s) & 1U) ? EVENT_ID3 : EVENT_ID2);
        }
    }
}

template <typename T, uint32_t U_STRIDE = 2U, bool EARLY_S3 = false>
__aicore__ inline void RunPolyphaseMixConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunPolyAicLoop<T, U_STRIDE, EARLY_S3>(b, workspace, td);
    }
    if ASCEND_IS_AIV {
        if constexpr (EARLY_S3) {
            RunPolyAivLoopEarlyS3<T>(x, w, y, workspace, td);
        } else {
            RunPolyAivLoop<T, U_STRIDE>(x, w, y, workspace, td);
        }
    }
}

static __aicore__ __attribute__((noinline)) void WriteIdentity16HalfAiv(
    GlobalTensor<half>& gmWsW, uint64_t elemOff)
{
    LocalTensor<half> ubI(TPosition::VECCALC, 192000U, 256U);
    __ubuf__ half* p = reinterpret_cast<__ubuf__ half*>(ubI.GetPhyAddr());
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    Duplicate<half>(ubI, static_cast<half>(0.0f), 256U);
#else
    if ASCEND_IS_AIV {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(p), 0, 2U, 1U, 1U, 8U, 0U);
    }
#endif
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const half oneH = static_cast<half>(1.0f);
#pragma clang loop unroll(full)
    for (uint32_t i = 0U; i < 16U; ++i) {
        p[i * 17U] = oneH;
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(gmWsW[elemOff], ubI, 256U);
}

static __aicore__ inline void LoadRawChunkF16(
    LocalTensor<half>& l1Raw, const GlobalTensor<half>& gmX,
    uint32_t C_in, uint32_t H_in, uint32_t W_in,
    uint32_t nI, uint32_t c1Beg, uint32_t c1Cnt, uint32_t ih0, uint32_t hCnt,
    event_t evDone = EVENT_ID6)
{
    const uint32_t HW = H_in * W_in;
    const uint32_t nCh = c1Cnt << 4U;
    Nd2NzParams p;
    p.ndNum = 1U;
    p.nValue = static_cast<uint16_t>(nCh);
    p.dValue = static_cast<uint16_t>(hCnt * W_in);
    p.srcNdMatrixStride = 0U;
    p.srcDValue = static_cast<uint16_t>(HW);
    p.dstNzC0Stride = static_cast<uint16_t>(nCh);
    p.dstNzNStride = 1U;
    p.dstNzMatrixStride = 0U;
    const uint64_t srcOff =
        (static_cast<uint64_t>(nI) * static_cast<uint64_t>(C_in) + static_cast<uint64_t>(c1Beg << 4U)) * HW +
        static_cast<uint64_t>(ih0) * W_in;
    DataCopy(l1Raw, gmX[srcOff], p);
    SetFlag<HardEvent::MTE2_MTE1>(evDone);
}

static __aicore__ __attribute__((noinline)) void CubeTransposeNd2NzTo5HD(
    LocalTensor<half>& l1A,
    const LocalTensor<half>& l1Raw,
    const LocalTensor<half>& l1I16,
    uint32_t C1_in, uint32_t P, uint32_t P_valid = 0U)
{
    const uint32_t pOut = (P_valid > 0U) ? P_valid : P;
    const uint8_t pFra = static_cast<uint8_t>(P >> 4U);
    const uint16_t srcStrideFra = static_cast<uint16_t>(C1_in);

    LocalTensor<half> l0A[2] = {
        LocalTensor<half>(TPosition::A2, 0U, 16384U),
        LocalTensor<half>(TPosition::A2, 32768U, 16384U)
    };
    LocalTensor<half> l0B0(TPosition::B2, 0U, 256U);
    const uint32_t l0cStrideBytes = (P <= 512U) ? 32768U : 65536U;
    const uint32_t l0cCapElems = l0cStrideBytes >> 2U;
    LocalTensor<float> l0C[2] = {
        LocalTensor<float>(TPosition::CO1, 0U, l0cCapElems),
        LocalTensor<float>(TPosition::CO1, l0cStrideBytes, l0cCapElems)
    };
    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evFix[2] = {EVENT_ID2, EVENT_ID3};

    LoadData(l0B0, l1I16, LoadData2DParams{0U, 1U, 1U, 0U, 0U, false, 0U});
    SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);

    DataCopyCO12DstParams co2l1(
        16U, static_cast<uint16_t>(pOut), pOut, P,
        QuantMode_t::F322F16, 0U, false, false);

#pragma clang loop unroll(disable)
    for (uint32_t c1 = 0U; c1 < C1_in; ++c1) {
        const uint32_t s = c1 & 1U;
        if (c1 >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(evL0[s]);
        }
        LoadData(l0A[s], l1Raw[c1 * 256U], LoadData2DParams{0U, pFra, srcStrideFra, 0U, 0U, true, 0U});
        SetFlag<HardEvent::MTE1_M>(evL0[s]);
        WaitFlag<HardEvent::MTE1_M>(evL0[s]);
        if (c1 >= 2U) {
            WaitFlag<HardEvent::FIX_M>(evFix[s]);
        }
        MmadParams mm{static_cast<uint16_t>(P), 16U, 16U, 0U, false, true};
        Mmad(l0C[s], l0A[s], l0B0, mm);
        SetFlag<HardEvent::M_MTE1>(evL0[s]);
        SetFlag<HardEvent::M_FIX>(evFix[s]);
        WaitFlag<HardEvent::M_FIX>(evFix[s]);
        DataCopy(l1A[c1 * pOut * 16U], l0C[s], co2l1);
        SetFlag<HardEvent::FIX_M>(evFix[s]);
    }

    const uint32_t rem = (C1_in < 2U) ? C1_in : 2U;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < rem; ++i) {
        const uint32_t s = (C1_in - 1U - i) & 1U;
        WaitFlag<HardEvent::M_MTE1>(evL0[s]);
        WaitFlag<HardEvent::FIX_M>(evFix[s]);
    }
    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID7);
}

}

#endif
