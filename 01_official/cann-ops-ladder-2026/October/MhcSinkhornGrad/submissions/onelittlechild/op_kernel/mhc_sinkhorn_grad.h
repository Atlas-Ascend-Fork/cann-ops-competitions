/*!
 * \file mhc_sinkhorn_grad.h
 * \brief MhcSinkhornGrad 算子 kernel 类定义
 */

#ifndef MHCSINKHORNGRAD_H
#define MHCSINKHORNGRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mhc_sinkhorn_grad_tiling_data.h"
#include "mhc_sinkhorn_grad_tiling_key.h"

namespace NsMhcSinkhornGrad {

using namespace AscendC;

// Mode 0: Fast N=4 SoA VA slots
constexpr int32_t VA4_S_NORM0_0 = 0;
constexpr int32_t VA4_S_NORM0_1 = 1;
constexpr int32_t VA4_S_NORM1_0 = 2;
constexpr int32_t VA4_S_NORM1_1 = 3;
constexpr int32_t VA4_D_N_0     = 4;
constexpr int32_t VA4_D_N_1     = 5;
constexpr int32_t VA4_D_G_0     = 6;
constexpr int32_t VA4_D_G_1     = 7;
constexpr int32_t VA4_S_SUM0    = 8;
constexpr int32_t VA4_S_SUM1    = 9;
constexpr int32_t VA4_D_S       = 10;
constexpr int32_t VA4_S_PACK_0  = 11;
constexpr int32_t VA4_S_PACK_1  = 12;
constexpr int32_t VA4_D_PACK_0  = 13;
constexpr int32_t VA4_D_PACK_1  = 14;

// Mode 2 & Mode 3: N=6 [36, mPad] SoA VA table (117 slots)
constexpr int32_t VA6_S_NORM0   = 0;   // 18 slots
constexpr int32_t VA6_S_NORM1   = 18;  // 18 slots
constexpr int32_t VA6_D_N       = 36;  // 18 slots
constexpr int32_t VA6_D_G       = 54;  // 18 slots
constexpr int32_t VA6_S_SUM0    = 72;  // 3 slots
constexpr int32_t VA6_S_SUM1    = 75;  // 3 slots
constexpr int32_t VA6_D_S       = 78;  // 3 slots
constexpr int32_t VA6_P_SRC     = 81;  // 18 slots
constexpr int32_t VA6_P_DST     = 99;  // 18 slots

// Mode 1: 2-slot VA TransposeRows8
constexpr int32_t VA_TR_SRC     = 0;
constexpr int32_t VA_TR_DST     = 1;

__aicore__ inline uint64_t PackVa4(uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3)
{
    return (b0 & 0x1FFFULL) | ((b1 & 0x1FFFULL) << 16) |
           ((b2 & 0x1FFFULL) << 32) | ((b3 & 0x1FFFULL) << 48);
}

template <typename T, uint32_t schMode = 1>
class MhcSinkhornGrad {
public:
    __aicore__ inline MhcSinkhornGrad() {}

    __aicore__ inline void Init(
        GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
        const MhcSinkhornGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void SetVaBlock(int32_t slot, uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3);
    __aicore__ inline void RunVnchw0(int32_t dstSlot, int32_t srcSlot, uint8_t rep, uint16_t dstStride, uint16_t srcStride);
    __aicore__ inline void RunVnchw1(int32_t dstSlot, int32_t srcSlot, uint8_t rep, uint16_t dstStride, uint16_t srcStride);
    __aicore__ inline void RunTrPreloaded(uint8_t rep, uint16_t dstStride, uint16_t srcStride);
    __aicore__ inline void BuildVaTrSrc();
    __aicore__ inline void UpdateVaTrDst(int32_t dstSlot, const LocalTensor<float>& dst, int32_t colStrideFloats, bool needSyncVS);

    // Mode 0: Large Fast N=4 SoA (maxTileT = 448, C11)
    __aicore__ inline void BuildVaN4(int32_t mPad, bool needSyncVS);
    __aicore__ inline void CopyInGradN4(int32_t bufIdx, int64_t t0, int32_t m);
    __aicore__ inline void CopyInStepN4(int32_t bufIdx, int32_t k, int64_t t0, int32_t m);
    __aicore__ inline void CopyOutGradN4(int64_t t0, int32_t m);
    __aicore__ inline void ExpandNorm4(int32_t dstSlot0, int32_t srcSlot0, int32_t mPad);
    __aicore__ inline void ExpandSum4(int32_t srcSlot, int32_t mPad);
    __aicore__ inline void PackGrad4(int32_t mPad);
    __aicore__ inline void ComputeColStepFastN4(int32_t curBuf, int32_t mPad, TEventID curEv);
    __aicore__ inline void ComputeRowStepFastN4(int32_t curBuf, int32_t mPad, TEventID curEv);
    __aicore__ inline void ComputeSoftmaxStepN4(int32_t mPad);
    __aicore__ inline void ProcessN4();

    // Mode 2 & Mode 3: Exact & Fast N=6 [36, mPad] SoA VA-table
    __aicore__ inline void BuildVaN6SoA(int32_t mPad, bool needSyncVS);
    __aicore__ inline void ExpandNorm6(int32_t dstSlot0, int32_t srcSlot0, int32_t mPad);
    __aicore__ inline void ExpandSum6(int32_t srcSlot0, int32_t mPad);
    __aicore__ inline void PackGrad6(int32_t mPad);
    __aicore__ inline void CopyInGradN6(int32_t bufIdx, int64_t t0, int32_t m);
    __aicore__ inline void CopyInStepN6(int32_t bufIdx, int32_t k, int64_t t0, int32_t m);
    __aicore__ inline void CopyOutGradN6(int64_t t0, int32_t m);
    __aicore__ inline void ComputeColStepFastN6Va(int32_t curBuf, int32_t mPad, TEventID curEv);
    __aicore__ inline void ComputeRowStepFastN6Va(int32_t curBuf, int32_t mPad, TEventID curEv);
    __aicore__ inline void ComputeColStepExactN6Va(int32_t curBuf, int32_t mPad, TEventID curEv);
    __aicore__ inline void ComputeRowStepExactN6Va(int32_t curBuf, int32_t mPad, TEventID curEv);
    __aicore__ inline void ComputeSoftmaxStepN6Va(int32_t mPad);
    __aicore__ inline void ProcessN6Va();

    // Mode 1 & Mode 4: N=8 AoS (Exact maxTileT=104 qLo=0 Dekker & Fast double-buf)
    __aicore__ inline void ComputeColStepFastN8(
        const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv);
    __aicore__ inline void ComputeRowStepFastN8(
        const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv);
    __aicore__ inline void ComputeColStepExactN8(
        const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv, bool clamped);
    __aicore__ inline void ComputeRowStepExactN8(
        const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv, bool clamped);
    __aicore__ inline void ComputeSoftmaxStepN8(const LocalTensor<float>& n0, int32_t m);
    __aicore__ inline void ProcessN8();

private:
    int64_t totalT_ = 0;
    int32_t n_ = 0;
    int32_t numIters_ = 0;
    int32_t maxTileT_ = 64;
    int64_t coreT0_ = 0;
    int64_t coreT_ = 0;
    int32_t curVaRows_ = 0;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> ubBuf_;

    GlobalTensor<float> gradOutputGM_;
    GlobalTensor<float> normOutGM_;
    GlobalTensor<float> sumOutGM_;
    GlobalTensor<float> gradInputGM_;

    LocalTensor<float> normTensor_[2];
    LocalTensor<float> sumTensor_[2];
    LocalTensor<float> outTensor_;
    LocalTensor<float> gTensor_;
    LocalTensor<float> nTensor_;
    LocalTensor<float> pTensor_;
    LocalTensor<float> tmpTensor_;
    LocalTensor<float> sTensor_;
    LocalTensor<float> sHiTensor_;
    LocalTensor<float> sLoTensor_;
    LocalTensor<float> dotTensor_;
    LocalTensor<float> onesTensor_;
    LocalTensor<float> invSTensor_;
    LocalTensor<float> scratchTensor_;
    LocalTensor<uint16_t> maskU16_;
    LocalTensor<uint64_t> vaBuf_;
};

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::SetVaBlock(
    int32_t slot, uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3)
{
    int32_t base = slot * 4;
    vaBuf_.SetValue(base + 0, w0);
    vaBuf_.SetValue(base + 1, w1);
    vaBuf_.SetValue(base + 2, w2);
    vaBuf_.SetValue(base + 3, w3);
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::RunVnchw0(
    int32_t dstSlot, int32_t srcSlot, uint8_t rep, uint16_t dstStride, uint16_t srcStride)
{
#if !defined(__DAV_C220_CUBE__)
    __ubuf__ uint64_t* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(vaBuf_.GetPhyAddr());
    __ubuf__ uint64_t* dstPtr = vaBase + dstSlot * 4;
    __ubuf__ uint64_t* srcPtr = vaBase + srcSlot * 4;
    vld_va_reg(VA0, dstPtr, L128);
    vld_va_reg(VA1, dstPtr, H128);
    vld_va_reg(VA2, srcPtr, L128);
    vld_va_reg(VA3, srcPtr, H128);
    scatter_vnchwconv_b32(VA0, VA2, rep, dstStride, srcStride);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::RunVnchw1(
    int32_t dstSlot, int32_t srcSlot, uint8_t rep, uint16_t dstStride, uint16_t srcStride)
{
#if !defined(__DAV_C220_CUBE__)
    __ubuf__ uint64_t* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(vaBuf_.GetPhyAddr());
    __ubuf__ uint64_t* dstPtr = vaBase + dstSlot * 4;
    __ubuf__ uint64_t* srcPtr = vaBase + srcSlot * 4;
    vld_va_reg(VA4, dstPtr, L128);
    vld_va_reg(VA5, dstPtr, H128);
    vld_va_reg(VA6, srcPtr, L128);
    vld_va_reg(VA7, srcPtr, H128);
    scatter_vnchwconv_b32(VA4, VA6, rep, dstStride, srcStride);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::RunTrPreloaded(
    uint8_t rep, uint16_t dstStride, uint16_t srcStride)
{
#if !defined(__DAV_C220_CUBE__)
    scatter_vnchwconv_b32(VA0, VA2, rep, dstStride, srcStride);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::BuildVaTrSrc()
{
    uint64_t pB = static_cast<uint64_t>(pTensor_.GetPhyAddr()) >> 5;
    SetVaBlock(VA_TR_SRC,
        PackVa4(pB + 0, pB + 1, pB + 2, pB + 3),
        PackVa4(pB + 4, pB + 5, pB + 6, pB + 7),
        PackVa4(pB + 8, pB + 9, pB + 10, pB + 11),
        PackVa4(pB + 12, pB + 13, pB + 14, pB + 15));
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::UpdateVaTrDst(
    int32_t dstSlot, const LocalTensor<float>& dst, int32_t colStrideFloats, bool needSyncVS)
{
    if (needSyncVS) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    uint64_t dB = static_cast<uint64_t>(dst.GetPhyAddr()) >> 5;
    uint64_t cb = static_cast<uint64_t>(colStrideFloats >> 3);
    SetVaBlock(dstSlot,
        PackVa4(dB + 0 * cb, dB + 0 * cb + 1, dB + 1 * cb, dB + 1 * cb + 1),
        PackVa4(dB + 2 * cb, dB + 2 * cb + 1, dB + 3 * cb, dB + 3 * cb + 1),
        PackVa4(dB + 4 * cb, dB + 4 * cb + 1, dB + 5 * cb, dB + 5 * cb + 1),
        PackVa4(dB + 6 * cb, dB + 6 * cb + 1, dB + 7 * cb, dB + 7 * cb + 1));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    if constexpr (schMode == 1) {
#if !defined(__DAV_C220_CUBE__)
        __ubuf__ uint64_t* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(vaBuf_.GetPhyAddr());
        __ubuf__ uint64_t* dstPtr = vaBase + dstSlot * 4;
        __ubuf__ uint64_t* srcPtr = vaBase + VA_TR_SRC * 4;
        vld_va_reg(VA0, dstPtr, L128);
        vld_va_reg(VA1, dstPtr, H128);
        vld_va_reg(VA2, srcPtr, L128);
        vld_va_reg(VA3, srcPtr, H128);
#endif
    }
    curVaRows_ = colStrideFloats;
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::Init(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    const MhcSinkhornGradTilingData* tilingData)
{
    totalT_ = tilingData->totalT;
    n_ = static_cast<int32_t>(tilingData->n);
    numIters_ = static_cast<int32_t>(tilingData->numIters);
    maxTileT_ = static_cast<int32_t>(tilingData->maxTileT);

    int64_t blockIdx = GetBlockIdx();
    if (blockIdx >= tilingData->usedCoreNum || totalT_ <= 0 || n_ <= 0 || numIters_ <= 0) {
        coreT_ = 0;
        return;
    }

    int64_t stepT = (n_ == 6 && ((totalT_ & 3) == 0) && totalT_ >= tilingData->usedCoreNum * 4) ? 4 : 1;
    if (totalT_ == 1) {
        coreT_ = 1;
        coreT0_ = 0;
    } else if (blockIdx < tilingData->extraCores) {
        coreT_ = tilingData->baseT + stepT;
        coreT0_ = blockIdx * (tilingData->baseT + stepT);
    } else {
        coreT_ = tilingData->baseT;
        coreT0_ = tilingData->extraCores * (tilingData->baseT + stepT) +
                  (blockIdx - tilingData->extraCores) * tilingData->baseT;
    }
    if (coreT_ <= 0) {
        return;
    }

    int64_t totalGradElems = totalT_ * n_ * n_;
    int64_t totalSteps = static_cast<int64_t>(2 * numIters_);
    gradOutputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradOutput), totalGradElems);
    normOutGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normOut), totalSteps * totalGradElems);
    sumOutGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumOut), totalSteps * totalT_ * n_);
    gradInputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradInput), totalGradElems);

    if constexpr (schMode == 0) {
        // Fast N=4 SoA (maxTileT = 448, strict A/B (%128) zero-conflict layout, 45760 floats)
        constexpr int32_t TOTAL_UB_ELEMS = 45760;
        pipe_.InitBuffer(ubBuf_, TOTAL_UB_ELEMS * sizeof(float));
        LocalTensor<float> baseF = ubBuf_.Get<float>();
        LocalTensor<uint64_t> baseU64 = ubBuf_.Get<uint64_t>();

        normTensor_[0] = baseF[0];           // A (7168)
        normTensor_[1] = baseF[7232];        // B (7168)
        nTensor_       = baseF[14464];       // A (7168)
        pTensor_       = baseF[21632];       // A (7168)
        gTensor_       = baseF[28864];       // B (7168)
        sumTensor_[0]  = baseF[36096];       // A (1792)
        sumTensor_[1]  = baseF[37952];       // B (1792)
        dotTensor_     = baseF[39808];       // A (1792)
        sTensor_       = baseF[41664];       // B (1792)
        invSTensor_    = baseF[43584];       // B (1792)
        vaBuf_         = baseU64[45440 / 2]; // A (128 floats)
        scratchTensor_ = baseF[45568];       // A (64 floats)
        onesTensor_    = baseF[45696];       // A (64 floats)
        outTensor_     = nTensor_;
    } else if constexpr (schMode == 1) {
        // Exact N=8 AoS (maxTileT = 104, strict A/B (%128) zero-conflict Dekker, 47552 floats)
        constexpr int32_t TOTAL_UB_ELEMS = 47552;
        pipe_.InitBuffer(ubBuf_, TOTAL_UB_ELEMS * sizeof(float));
        LocalTensor<float> baseF = ubBuf_.Get<float>();
        LocalTensor<uint16_t> baseU16 = ubBuf_.Get<uint16_t>();
        LocalTensor<uint64_t> baseU64 = ubBuf_.Get<uint64_t>();

        normTensor_[0] = baseF[64];          // B (6656)
        normTensor_[1] = baseF[6848];        // B (6656)
        nTensor_       = baseF[13568];       // A (6656)
        pTensor_       = baseF[20288];       // B (6656)
        gTensor_       = baseF[27008];       // A (6656)
        tmpTensor_     = baseF[33728];       // B (6656)
        outTensor_     = tmpTensor_;
        sumTensor_[0]  = baseF[40448];       // A (896)
        sumTensor_[1]  = baseF[41472];       // A (896)
        dotTensor_     = baseF[42432];       // B (896)
        sTensor_       = baseF[43392];       // A (896)
        sHiTensor_     = baseF[44352];       // B (896)
        sLoTensor_     = baseF[45312];       // A (896)
        invSTensor_    = baseF[46272];       // B (896)
        maskU16_       = baseU16[47296 * 2]; // B (64 floats)
        onesTensor_    = baseF[47424];       // B (64 floats)
        vaBuf_         = baseU64[47488 / 2]; // A (64 floats)
    } else if constexpr (schMode == 2) {
        // Exact N=6 [36, mPad] 256B-Aligned SoA (maxTileT = 128, strict A/B (%128) raw intrinsics, 35008 floats)
        constexpr int32_t TOTAL_UB_ELEMS = 35008;
        pipe_.InitBuffer(ubBuf_, TOTAL_UB_ELEMS * sizeof(float));
        LocalTensor<float> baseF = ubBuf_.Get<float>();
        LocalTensor<uint16_t> baseU16 = ubBuf_.Get<uint16_t>();
        LocalTensor<uint64_t> baseU64 = ubBuf_.Get<uint64_t>();

        normTensor_[0] = baseF[0];           // A (4608)
        normTensor_[1] = baseF[4672];        // B (4608)
        nTensor_       = baseF[9344];        // A (4608: 36 * 128)
        pTensor_       = baseF[13952];       // A (4608)
        gTensor_       = baseF[18624];       // B (4608)
        outTensor_     = baseF[23232];       // B (4608)
        sumTensor_[0]  = baseF[27904];       // A (768)
        sumTensor_[1]  = baseF[28736];       // B (768)
        sTensor_       = baseF[29568];       // A (768: 6 * 128)
        dotTensor_     = baseF[30336];       // A (768)
        sHiTensor_     = baseF[31168];       // B (768)
        sLoTensor_     = baseF[31936];       // B (768)
        invSTensor_    = baseF[32704];       // B (768)
        vaBuf_         = baseU64[33536 / 2]; // A (1024 floats = 128 VA slots)
        maskU16_       = baseU16[34560 * 2]; // A (64 floats)
        onesTensor_    = baseF[34624];       // B (64 floats)
    } else if constexpr (schMode == 3) {
        // Fast N=6 [36, mPad] 256B-Aligned SoA (maxTileT = 128, strict A/B (%128) raw intrinsics, 33536 floats)
        constexpr int32_t TOTAL_UB_ELEMS = 33536;
        pipe_.InitBuffer(ubBuf_, TOTAL_UB_ELEMS * sizeof(float));
        LocalTensor<float> baseF = ubBuf_.Get<float>();
        LocalTensor<uint64_t> baseU64 = ubBuf_.Get<uint64_t>();

        normTensor_[0] = baseF[0];           // A (4608)
        normTensor_[1] = baseF[4672];        // B (4608)
        nTensor_       = baseF[9344];        // A (4608)
        pTensor_       = baseF[13952];       // A (4608)
        gTensor_       = baseF[18624];       // B (4608)
        outTensor_     = baseF[23232];       // B (4608)
        sumTensor_[0]  = baseF[27904];       // A (768)
        sumTensor_[1]  = baseF[28736];       // B (768)
        sTensor_       = baseF[29568];       // A (768)
        dotTensor_     = baseF[30336];       // A (768)
        invSTensor_    = baseF[31168];       // B (768)
        vaBuf_         = baseU64[32000 / 2]; // A (1024 floats = 128 VA slots)
        onesTensor_    = baseF[33088];       // B (64 floats)
    } else if constexpr (schMode == 4) {
        // Fast N=8 AoS Double-Buf (totalT > 320, strict A/B layout, 27520 floats)
        constexpr int32_t TOTAL_UB_ELEMS = 27520;
        pipe_.InitBuffer(ubBuf_, TOTAL_UB_ELEMS * sizeof(float));
        LocalTensor<float> baseF = ubBuf_.Get<float>();

        normTensor_[0] = baseF[64];          // B (4096)
        normTensor_[1] = baseF[4160];        // B (4096)
        nTensor_       = baseF[8320];        // A (4096)
        pTensor_       = baseF[12480];       // B (4096)
        gTensor_       = baseF[16640];       // A (4096)
        tmpTensor_     = baseF[20800];       // B (4096)
        outTensor_     = tmpTensor_;
        sumTensor_[0]  = baseF[24960];       // A (512)
        sumTensor_[1]  = baseF[25472];       // A (512)
        dotTensor_     = baseF[26048];       // B (512)
        invSTensor_    = baseF[26560];       // B (512)
        onesTensor_    = baseF[27200];       // B (64)
    }
}

// ============================================================================
// MODE 0: Fast N = 4 SoA (maxTileT = 448, C11, VA0/VA4 Ping-Pong + Q0..Q3)
// ============================================================================

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::BuildVaN4(int32_t mPad, bool needSyncVS)
{
    if (needSyncVS) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    uint64_t pb = static_cast<uint64_t>(mPad >> 3);
    uint64_t n0B = static_cast<uint64_t>(normTensor_[0].GetPhyAddr()) >> 5;
    uint64_t n1B = static_cast<uint64_t>(normTensor_[1].GetPhyAddr()) >> 5;
    uint64_t nB  = static_cast<uint64_t>(nTensor_.GetPhyAddr()) >> 5;
    uint64_t gB  = static_cast<uint64_t>(gTensor_.GetPhyAddr()) >> 5;
    uint64_t s0B = static_cast<uint64_t>(sumTensor_[0].GetPhyAddr()) >> 5;
    uint64_t s1B = static_cast<uint64_t>(sumTensor_[1].GetPhyAddr()) >> 5;
    uint64_t sB  = static_cast<uint64_t>(sTensor_.GetPhyAddr()) >> 5;
    uint64_t scB = static_cast<uint64_t>(scratchTensor_.GetPhyAddr()) >> 5;
    uint64_t oB  = static_cast<uint64_t>(outTensor_.GetPhyAddr()) >> 5;

    uint64_t normBases[2] = {n0B, n1B};
    #pragma clang loop unroll(disable)
    for (int32_t s = 0; s < 2; ++s) {
        #pragma clang loop unroll(disable)
        for (int32_t p = 0; p < 2; ++p) {
            uint64_t b = normBases[s] + static_cast<uint64_t>(p);
            SetVaBlock(VA4_S_NORM0_0 + s * 2 + p,
                PackVa4(b + 0, b + 4, b + 8, b + 12),
                PackVa4(b + 16, b + 20, b + 24, b + 28),
                PackVa4(b + 2, b + 6, b + 10, b + 14),
                PackVa4(b + 18, b + 22, b + 26, b + 30));
        }
    }

    uint64_t dstBases[2] = {nB, gB};
    #pragma clang loop unroll(disable)
    for (int32_t d = 0; d < 2; ++d) {
        #pragma clang loop unroll(disable)
        for (int32_t h = 0; h < 2; ++h) {
            uint64_t b = dstBases[d] + static_cast<uint64_t>(h * 8) * pb;
            SetVaBlock(VA4_D_N_0 + d * 2 + h,
                PackVa4(b + 0 * pb, b + 0 * pb + 1, b + 1 * pb, b + 1 * pb + 1),
                PackVa4(b + 2 * pb, b + 2 * pb + 1, b + 3 * pb, b + 3 * pb + 1),
                PackVa4(b + 4 * pb, b + 4 * pb + 1, b + 5 * pb, b + 5 * pb + 1),
                PackVa4(b + 6 * pb, b + 6 * pb + 1, b + 7 * pb, b + 7 * pb + 1));
        }
    }

    if (mPad == 16) {
        uint64_t s0w0 = PackVa4(s0B + 0, s0B + 1, s0B + 2, s0B + 3);
        uint64_t s0w1 = PackVa4(s0B + 4, s0B + 5, s0B + 6, s0B + 7);
        SetVaBlock(VA4_S_SUM0, s0w0, s0w1, s0w0, s0w1);
        uint64_t s1w0 = PackVa4(s1B + 0, s1B + 1, s1B + 2, s1B + 3);
        uint64_t s1w1 = PackVa4(s1B + 4, s1B + 5, s1B + 6, s1B + 7);
        SetVaBlock(VA4_S_SUM1, s1w0, s1w1, s1w0, s1w1);
        SetVaBlock(VA4_D_S,
            PackVa4(sB + 0 * pb, scB + 0, sB + 1 * pb, scB + 1),
            PackVa4(sB + 2 * pb, scB + 2, sB + 3 * pb, scB + 3),
            PackVa4(sB + 0 * pb + 1, scB + 4, sB + 1 * pb + 1, scB + 5),
            PackVa4(sB + 2 * pb + 1, scB + 6, sB + 3 * pb + 1, scB + 7));
    } else {
        SetVaBlock(VA4_S_SUM0,
            PackVa4(s0B + 0, s0B + 1, s0B + 2, s0B + 3),
            PackVa4(s0B + 4, s0B + 5, s0B + 6, s0B + 7),
            PackVa4(s0B + 8, s0B + 9, s0B + 10, s0B + 11),
            PackVa4(s0B + 12, s0B + 13, s0B + 14, s0B + 15));
        SetVaBlock(VA4_S_SUM1,
            PackVa4(s1B + 0, s1B + 1, s1B + 2, s1B + 3),
            PackVa4(s1B + 4, s1B + 5, s1B + 6, s1B + 7),
            PackVa4(s1B + 8, s1B + 9, s1B + 10, s1B + 11),
            PackVa4(s1B + 12, s1B + 13, s1B + 14, s1B + 15));
        SetVaBlock(VA4_D_S,
            PackVa4(sB + 0 * pb, sB + 0 * pb + 2, sB + 1 * pb, sB + 1 * pb + 2),
            PackVa4(sB + 2 * pb, sB + 2 * pb + 2, sB + 3 * pb, sB + 3 * pb + 2),
            PackVa4(sB + 0 * pb + 1, sB + 0 * pb + 3, sB + 1 * pb + 1, sB + 1 * pb + 3),
            PackVa4(sB + 2 * pb + 1, sB + 2 * pb + 3, sB + 3 * pb + 1, sB + 3 * pb + 3));
    }

    #pragma clang loop unroll(disable)
    for (int32_t h = 0; h < 2; ++h) {
        uint64_t gb = gB + static_cast<uint64_t>(h * 8) * pb;
        SetVaBlock(VA4_S_PACK_0 + h,
            PackVa4(gb + 0 * pb, gb + 1 * pb, gb + 2 * pb, gb + 3 * pb),
            PackVa4(gb + 4 * pb, gb + 5 * pb, gb + 6 * pb, gb + 7 * pb),
            PackVa4(gb + 0 * pb + 1, gb + 1 * pb + 1, gb + 2 * pb + 1, gb + 3 * pb + 1),
            PackVa4(gb + 4 * pb + 1, gb + 5 * pb + 1, gb + 6 * pb + 1, gb + 7 * pb + 1));
        uint64_t ob = oB + static_cast<uint64_t>(h);
        SetVaBlock(VA4_D_PACK_0 + h,
            PackVa4(ob + 0, ob + 2, ob + 4, ob + 6),
            PackVa4(ob + 8, ob + 10, ob + 12, ob + 14),
            PackVa4(ob + 16, ob + 18, ob + 20, ob + 22),
            PackVa4(ob + 24, ob + 26, ob + 28, ob + 30));
    }

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    curVaRows_ = mPad;
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::CopyInGradN4(int32_t bufIdx, int64_t t0, int32_t m)
{
    DataCopy(normTensor_[bufIdx], gradOutputGM_[t0 * 16], m * 16);
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::CopyInStepN4(int32_t bufIdx, int32_t k, int64_t t0, int32_t m)
{
    int64_t stepOffset = static_cast<int64_t>(k) * totalT_ + t0;
    DataCopy(normTensor_[bufIdx], normOutGM_[stepOffset * 16], m * 16);
    if (k > 0) {
        int64_t sumOff = stepOffset * 4;
        int32_t sumCount = m * 4;
        if (((sumOff | sumCount) & 7) == 0) {
            DataCopy(sumTensor_[bufIdx], sumOutGM_[sumOff], sumCount);
        } else {
            DataCopyExtParams sumParams{1U, static_cast<uint32_t>(sumCount * sizeof(float)), 0U, 0U, 0U};
            DataCopyPadExtParams<float> padParams{false, 0, 0, 0.0f};
            DataCopyPad(sumTensor_[bufIdx], sumOutGM_[sumOff], sumParams, padParams);
        }
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::CopyOutGradN4(int64_t t0, int32_t m)
{
    DataCopy(gradInputGM_[t0 * 16], outTensor_, m * 16);
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ExpandNorm4(int32_t dstSlot0, int32_t srcSlot0, int32_t mPad)
{
    uint8_t rep16 = static_cast<uint8_t>(mPad >> 4);
    uint16_t dStride = (rep16 == 1) ? 0 : 2;
    uint16_t sStride = (rep16 == 1) ? 0 : 32;
    RunVnchw0(dstSlot0 + 0, srcSlot0 + 0, rep16, dStride, sStride);
    RunVnchw1(dstSlot0 + 1, srcSlot0 + 1, rep16, dStride, sStride);
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ExpandSum4(int32_t srcSlot, int32_t mPad)
{
    if (mPad == 16) {
        RunVnchw0(VA4_D_S, srcSlot, 1, 0, 0);
    } else {
        uint8_t rep32 = static_cast<uint8_t>(mPad >> 5);
        uint16_t dStride = (rep32 == 1) ? 0 : 4;
        uint16_t sStride = (rep32 == 1) ? 0 : 16;
        RunVnchw0(VA4_D_S, srcSlot, rep32, dStride, sStride);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::PackGrad4(int32_t mPad)
{
    uint8_t rep16 = static_cast<uint8_t>(mPad >> 4);
    uint16_t dStride = (rep16 == 1) ? 0 : 32;
    uint16_t sStride = (rep16 == 1) ? 0 : 2;
    RunVnchw0(VA4_D_PACK_0, VA4_S_PACK_0, rep16, dStride, sStride);
    RunVnchw1(VA4_D_PACK_1, VA4_S_PACK_1, rep16, dStride, sStride);
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeColStepFastN4(int32_t curBuf, int32_t mPad, TEventID curEv)
{
    int32_t rowStride = 4 * mPad;
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((16 * mPad) >> 6);
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};

    ExpandNorm4(VA4_D_N_0, (curBuf == 0) ? VA4_S_NORM0_0 : VA4_S_NORM1_0, mPad);
    ExpandSum4((curBuf == 0) ? VA4_S_SUM0 : VA4_S_SUM1, mPad);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(curEv);

    Mul(pTensor_, gTensor_, nTensor_, 64ULL, mn2Reps, flatParams);
    Div(invSTensor_, onesTensor_, sTensor_, 64ULL, mnReps, BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>();

    Add(dotTensor_, pTensor_[0], pTensor_[rowStride], 64ULL, mnReps, flatParams);
    Add(sTensor_, pTensor_[2 * rowStride], pTensor_[3 * rowStride], 64ULL, mnReps, flatParams);
    PipeBarrier<PIPE_V>();
    Add(dotTensor_, dotTensor_, sTensor_, 64ULL, mnReps, flatParams);
    PipeBarrier<PIPE_V>();

    if (mnReps == 1) {
        BinaryRepeatParams bcast1{1, 1, 1, 8, 8, 0};
        Sub(pTensor_, gTensor_, dotTensor_, 64ULL, 4, bcast1);
        PipeBarrier<PIPE_V>();
        Mul(gTensor_, pTensor_, invSTensor_, 64ULL, 4, bcast1);
        PipeBarrier<PIPE_V>();
    } else {
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            Sub(pTensor_[r * rowStride], gTensor_[r * rowStride], dotTensor_, 64ULL, mnReps, flatParams);
        }
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            Mul(gTensor_[r * rowStride], pTensor_[r * rowStride], invSTensor_, 64ULL, mnReps, flatParams);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeRowStepFastN4(int32_t curBuf, int32_t mPad, TEventID curEv)
{
    int32_t rowStride = 4 * mPad;
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((16 * mPad) >> 6);
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};

    ExpandNorm4(VA4_D_N_0, (curBuf == 0) ? VA4_S_NORM0_0 : VA4_S_NORM1_0, mPad);
    ExpandSum4((curBuf == 0) ? VA4_S_SUM0 : VA4_S_SUM1, mPad);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(curEv);

    Mul(pTensor_, gTensor_, nTensor_, 64ULL, mn2Reps, flatParams);
    Div(invSTensor_, onesTensor_, sTensor_, 64ULL, mnReps, BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>();

    if (mPad <= 64) {
        uint8_t b = static_cast<uint8_t>(mPad >> 3);
        uint8_t nb = static_cast<uint8_t>(4 * b);
        uint64_t mask = static_cast<uint64_t>(mPad);
        Add(dotTensor_, pTensor_[0], pTensor_[mPad], mask, 4, BinaryRepeatParams{1, 1, 1, b, nb, nb});
        Add(sTensor_, pTensor_[2 * mPad], pTensor_[3 * mPad], mask, 4, BinaryRepeatParams{1, 1, 1, b, nb, nb});
        PipeBarrier<PIPE_V>();
        Add(dotTensor_, dotTensor_, sTensor_, mask, 4, BinaryRepeatParams{1, 1, 1, b, b, b});
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams rowBcast{1, 1, 1, b, b, 0};
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            Sub(pTensor_[r * rowStride], gTensor_[r * rowStride], dotTensor_[r * mPad], mask, 4, rowBcast);
        }
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            Mul(gTensor_[r * rowStride], pTensor_[r * rowStride], invSTensor_[r * mPad], mask, 4, rowBcast);
        }
        PipeBarrier<PIPE_V>();
    } else {
        uint8_t mReps = static_cast<uint8_t>(mPad >> 6);
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            Add(dotTensor_[r * mPad], pTensor_[r * rowStride], pTensor_[r * rowStride + mPad], 64ULL, mReps, flatParams);
            Add(sTensor_[r * mPad], pTensor_[r * rowStride + 2 * mPad], pTensor_[r * rowStride + 3 * mPad], 64ULL, mReps, flatParams);
        }
        PipeBarrier<PIPE_V>();
        Add(dotTensor_, dotTensor_, sTensor_, 64ULL, mnReps, flatParams);
        PipeBarrier<PIPE_V>();

        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            int32_t rBase = r * rowStride;
            Sub(pTensor_[rBase + 0 * mPad], gTensor_[rBase + 0 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
            Sub(pTensor_[rBase + 1 * mPad], gTensor_[rBase + 1 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
            Sub(pTensor_[rBase + 2 * mPad], gTensor_[rBase + 2 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
            Sub(pTensor_[rBase + 3 * mPad], gTensor_[rBase + 3 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
        }
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            int32_t rBase = r * rowStride;
            Mul(gTensor_[rBase + 0 * mPad], pTensor_[rBase + 0 * mPad], invSTensor_[r * mPad], 64ULL, mReps, flatParams);
            Mul(gTensor_[rBase + 1 * mPad], pTensor_[rBase + 1 * mPad], invSTensor_[r * mPad], 64ULL, mReps, flatParams);
            Mul(gTensor_[rBase + 2 * mPad], pTensor_[rBase + 2 * mPad], invSTensor_[r * mPad], 64ULL, mReps, flatParams);
            Mul(gTensor_[rBase + 3 * mPad], pTensor_[rBase + 3 * mPad], invSTensor_[r * mPad], 64ULL, mReps, flatParams);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeSoftmaxStepN4(int32_t mPad)
{
    int32_t rowStride = 4 * mPad;
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((16 * mPad) >> 6);
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};

    ExpandNorm4(VA4_D_N_0, VA4_S_NORM0_0, mPad);
    PipeBarrier<PIPE_V>();

    Mul(pTensor_, gTensor_, nTensor_, 64ULL, mn2Reps, flatParams);
    PipeBarrier<PIPE_V>();

    if (mPad <= 64) {
        uint8_t b = static_cast<uint8_t>(mPad >> 3);
        uint8_t nb = static_cast<uint8_t>(4 * b);
        uint64_t mask = static_cast<uint64_t>(mPad);
        Add(dotTensor_, pTensor_[0], pTensor_[mPad], mask, 4, BinaryRepeatParams{1, 1, 1, b, nb, nb});
        Add(sTensor_, pTensor_[2 * mPad], pTensor_[3 * mPad], mask, 4, BinaryRepeatParams{1, 1, 1, b, nb, nb});
        PipeBarrier<PIPE_V>();
        Add(dotTensor_, dotTensor_, sTensor_, mask, 4, BinaryRepeatParams{1, 1, 1, b, b, b});
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams rowBcast{1, 1, 1, b, b, 0};
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            Sub(pTensor_[r * rowStride], gTensor_[r * rowStride], dotTensor_[r * mPad], mask, 4, rowBcast);
        }
    } else {
        uint8_t mReps = static_cast<uint8_t>(mPad >> 6);
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            Add(dotTensor_[r * mPad], pTensor_[r * rowStride], pTensor_[r * rowStride + mPad], 64ULL, mReps, flatParams);
            Add(sTensor_[r * mPad], pTensor_[r * rowStride + 2 * mPad], pTensor_[r * rowStride + 3 * mPad], 64ULL, mReps, flatParams);
        }
        PipeBarrier<PIPE_V>();
        Add(dotTensor_, dotTensor_, sTensor_, 64ULL, mnReps, flatParams);
        PipeBarrier<PIPE_V>();

        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 4; ++r) {
            int32_t rBase = r * rowStride;
            Sub(pTensor_[rBase + 0 * mPad], gTensor_[rBase + 0 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
            Sub(pTensor_[rBase + 1 * mPad], gTensor_[rBase + 1 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
            Sub(pTensor_[rBase + 2 * mPad], gTensor_[rBase + 2 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
            Sub(pTensor_[rBase + 3 * mPad], gTensor_[rBase + 3 * mPad], dotTensor_[r * mPad], 64ULL, mReps, flatParams);
        }
    }
    PipeBarrier<PIPE_V>();

    Mul(gTensor_, pTensor_, nTensor_, 64ULL, mn2Reps, flatParams);
    PipeBarrier<PIPE_V>();

    PackGrad4(mPad);
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ProcessN4()
{
    int32_t totalSteps = 2 * numIters_;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

    Duplicate(onesTensor_, 1.0f, 64ULL, 1, 1, 8);
    PipeBarrier<PIPE_V>();

    for (int64_t offset = 0; offset < coreT_; offset += maxTileT_) {
        int64_t t0 = coreT0_ + offset;
        int32_t m = static_cast<int32_t>((coreT_ - offset < maxTileT_) ? (coreT_ - offset) : maxTileT_);
        int32_t mPad = (m <= 16) ? 16 : ((m <= 32) ? 32 : ((m + 63) & ~63));

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        CopyInGradN4(0, t0, m);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        CopyInStepN4(1, totalSteps - 1, t0, m);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if (mPad != curVaRows_) {
            BuildVaN4(mPad, offset != 0);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ExpandNorm4(VA4_D_G_0, VA4_S_NORM0_0, mPad);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        int32_t curBuf = 1;
        for (int32_t k = totalSteps - 1; k >= 1; --k) {
            int32_t nextBuf = curBuf ^ 1;
            TEventID curEv = (curBuf == 0) ? EVENT_ID0 : EVENT_ID1;
            TEventID nextEv = (nextBuf == 0) ? EVENT_ID0 : EVENT_ID1;

            WaitFlag<HardEvent::V_MTE2>(nextEv);
            CopyInStepN4(nextBuf, k - 1, t0, m);
            SetFlag<HardEvent::MTE2_V>(nextEv);

            WaitFlag<HardEvent::MTE2_V>(curEv);
            if ((k & 1) == 1) {
                ComputeColStepFastN4(curBuf, mPad, curEv);
            } else {
                ComputeRowStepFastN4(curBuf, mPad, curEv);
            }
            curBuf = nextBuf;
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ComputeSoftmaxStepN4(mPad);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (GetBlockIdx() < totalT_) {
            CopyOutGradN4(t0, m);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

// ============================================================================
// MODE 2 & MODE 3: Exact & Fast N = 6 [36, mPad] SoA (Zero-Conflict, 0 Brcb)
// ============================================================================

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::BuildVaN6SoA(int32_t mPad, bool needSyncVS)
{
    if (needSyncVS) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    uint64_t pb  = static_cast<uint64_t>(mPad >> 3);
    uint64_t qb  = pb >> 2;
    uint64_t n0B = static_cast<uint64_t>(normTensor_[0].GetPhyAddr()) >> 5;
    uint64_t n1B = static_cast<uint64_t>(normTensor_[1].GetPhyAddr()) >> 5;
    uint64_t nB  = static_cast<uint64_t>(nTensor_.GetPhyAddr()) >> 5;
    uint64_t gB  = static_cast<uint64_t>(gTensor_.GetPhyAddr()) >> 5;
    uint64_t s0B = static_cast<uint64_t>(sumTensor_[0].GetPhyAddr()) >> 5;
    uint64_t s1B = static_cast<uint64_t>(sumTensor_[1].GetPhyAddr()) >> 5;
    uint64_t sB  = static_cast<uint64_t>(sTensor_.GetPhyAddr()) >> 5;
    uint64_t oB  = static_cast<uint64_t>(outTensor_.GetPhyAddr()) >> 5;

    #pragma clang loop unroll(disable)
    for (int32_t b = 0; b < 18; ++b) {
        uint64_t nb0 = n0B + static_cast<uint64_t>(b);
        SetVaBlock(VA6_S_NORM0 + b,
            PackVa4(nb0 + 0 * 18, nb0 + 1 * 18, nb0 + 2 * 18, nb0 + 3 * 18),
            PackVa4(nb0 + 4 * 18, nb0 + 5 * 18, nb0 + 6 * 18, nb0 + 7 * 18),
            PackVa4(nb0 + 8 * 18, nb0 + 9 * 18, nb0 + 10 * 18, nb0 + 11 * 18),
            PackVa4(nb0 + 12 * 18, nb0 + 13 * 18, nb0 + 14 * 18, nb0 + 15 * 18));

        uint64_t nb1 = n1B + static_cast<uint64_t>(b);
        SetVaBlock(VA6_S_NORM1 + b,
            PackVa4(nb1 + 0 * 18, nb1 + 1 * 18, nb1 + 2 * 18, nb1 + 3 * 18),
            PackVa4(nb1 + 4 * 18, nb1 + 5 * 18, nb1 + 6 * 18, nb1 + 7 * 18),
            PackVa4(nb1 + 8 * 18, nb1 + 9 * 18, nb1 + 10 * 18, nb1 + 11 * 18),
            PackVa4(nb1 + 12 * 18, nb1 + 13 * 18, nb1 + 14 * 18, nb1 + 15 * 18));

        uint64_t dn[8];
        uint64_t dg[8];
        #pragma clang loop unroll(full)
        for (int32_t c = 0; c < 8; ++c) {
            int32_t f = 8 * b + c;
            uint64_t off = static_cast<uint64_t>(f % 36) * pb + static_cast<uint64_t>(f / 36) * qb;
            dn[c] = nB + off;
            dg[c] = gB + off;
        }
        SetVaBlock(VA6_D_N + b,
            PackVa4(dn[0], dn[0] + 1, dn[1], dn[1] + 1),
            PackVa4(dn[2], dn[2] + 1, dn[3], dn[3] + 1),
            PackVa4(dn[4], dn[4] + 1, dn[5], dn[5] + 1),
            PackVa4(dn[6], dn[6] + 1, dn[7], dn[7] + 1));
        SetVaBlock(VA6_D_G + b,
            PackVa4(dg[0], dg[0] + 1, dg[1], dg[1] + 1),
            PackVa4(dg[2], dg[2] + 1, dg[3], dg[3] + 1),
            PackVa4(dg[4], dg[4] + 1, dg[5], dg[5] + 1),
            PackVa4(dg[6], dg[6] + 1, dg[7], dg[7] + 1));

        SetVaBlock(VA6_P_SRC + b,
            PackVa4(dg[0], dg[1], dg[2], dg[3]),
            PackVa4(dg[4], dg[5], dg[6], dg[7]),
            PackVa4(dg[0] + 1, dg[1] + 1, dg[2] + 1, dg[3] + 1),
            PackVa4(dg[4] + 1, dg[5] + 1, dg[6] + 1, dg[7] + 1));

        uint64_t ob = oB + static_cast<uint64_t>(b);
        SetVaBlock(VA6_P_DST + b,
            PackVa4(ob + 0 * 18, ob + 8 * 18, ob + 1 * 18, ob + 9 * 18),
            PackVa4(ob + 2 * 18, ob + 10 * 18, ob + 3 * 18, ob + 11 * 18),
            PackVa4(ob + 4 * 18, ob + 12 * 18, ob + 5 * 18, ob + 13 * 18),
            PackVa4(ob + 6 * 18, ob + 14 * 18, ob + 7 * 18, ob + 15 * 18));
    }

    #pragma clang loop unroll(disable)
    for (int32_t b = 0; b < 3; ++b) {
        uint64_t sb0 = s0B + static_cast<uint64_t>(b);
        SetVaBlock(VA6_S_SUM0 + b,
            PackVa4(sb0 + 0 * 3, sb0 + 1 * 3, sb0 + 2 * 3, sb0 + 3 * 3),
            PackVa4(sb0 + 4 * 3, sb0 + 5 * 3, sb0 + 6 * 3, sb0 + 7 * 3),
            PackVa4(sb0 + 8 * 3, sb0 + 9 * 3, sb0 + 10 * 3, sb0 + 11 * 3),
            PackVa4(sb0 + 12 * 3, sb0 + 13 * 3, sb0 + 14 * 3, sb0 + 15 * 3));

        uint64_t sb1 = s1B + static_cast<uint64_t>(b);
        SetVaBlock(VA6_S_SUM1 + b,
            PackVa4(sb1 + 0 * 3, sb1 + 1 * 3, sb1 + 2 * 3, sb1 + 3 * 3),
            PackVa4(sb1 + 4 * 3, sb1 + 5 * 3, sb1 + 6 * 3, sb1 + 7 * 3),
            PackVa4(sb1 + 8 * 3, sb1 + 9 * 3, sb1 + 10 * 3, sb1 + 11 * 3),
            PackVa4(sb1 + 12 * 3, sb1 + 13 * 3, sb1 + 14 * 3, sb1 + 15 * 3));

        uint64_t ds[8];
        #pragma clang loop unroll(full)
        for (int32_t c = 0; c < 8; ++c) {
            int32_t f = 8 * b + c;
            ds[c] = sB + static_cast<uint64_t>(f % 6) * pb + static_cast<uint64_t>(f / 6) * qb;
        }
        SetVaBlock(VA6_D_S + b,
            PackVa4(ds[0], ds[0] + 1, ds[1], ds[1] + 1),
            PackVa4(ds[2], ds[2] + 1, ds[3], ds[3] + 1),
            PackVa4(ds[4], ds[4] + 1, ds[5], ds[5] + 1),
            PackVa4(ds[6], ds[6] + 1, ds[7], ds[7] + 1));
    }

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    curVaRows_ = mPad;
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ExpandNorm6(
    int32_t dstSlot0, int32_t srcSlot0, int32_t mPad)
{
    uint8_t rep = (mPad == 64) ? 1 : 2;
    uint16_t dStride = (rep == 1) ? 0 : 2;
    uint16_t sStride = (rep == 1) ? 0 : 288;
    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < 9; ++p) {
        RunVnchw0(dstSlot0 + 2 * p + 0, srcSlot0 + 2 * p + 0, rep, dStride, sStride);
        RunVnchw1(dstSlot0 + 2 * p + 1, srcSlot0 + 2 * p + 1, rep, dStride, sStride);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ExpandSum6(
    int32_t srcSlot0, int32_t mPad)
{
    uint8_t rep = (mPad == 64) ? 1 : 2;
    uint16_t dStride = (rep == 1) ? 0 : 2;
    uint16_t sStride = (rep == 1) ? 0 : 48;
    RunVnchw0(VA6_D_S + 0, srcSlot0 + 0, rep, dStride, sStride);
    RunVnchw1(VA6_D_S + 1, srcSlot0 + 1, rep, dStride, sStride);
    RunVnchw0(VA6_D_S + 2, srcSlot0 + 2, rep, dStride, sStride);
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::PackGrad6(int32_t mPad)
{
    uint8_t rep = (mPad == 64) ? 1 : 2;
    uint16_t dStride = (rep == 1) ? 0 : 288;
    uint16_t sStride = (rep == 1) ? 0 : 2;
    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < 9; ++p) {
        RunVnchw0(VA6_P_DST + 2 * p + 0, VA6_P_SRC + 2 * p + 0, rep, dStride, sStride);
        RunVnchw1(VA6_P_DST + 2 * p + 1, VA6_P_SRC + 2 * p + 1, rep, dStride, sStride);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::CopyInGradN6(int32_t bufIdx, int64_t t0, int32_t m)
{
    int64_t gmOff = t0 * 36;
    int32_t count = m * 36;
    if (((gmOff | count) & 7) == 0) {
        DataCopy(normTensor_[bufIdx], gradOutputGM_[gmOff], count);
    } else {
        uint8_t rPad = static_cast<uint8_t>((8 - (count & 7)) & 7);
        DataCopyExtParams copyParams{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> padParams{rPad > 0, 0, rPad, 0.0f};
        DataCopyPad(normTensor_[bufIdx], gradOutputGM_[gmOff], copyParams, padParams);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::CopyInStepN6(int32_t bufIdx, int32_t k, int64_t t0, int32_t m)
{
    int64_t stepOffset = static_cast<int64_t>(k) * totalT_ + t0;
    int64_t normOff = stepOffset * 36;
    int32_t normCount = m * 36;
    if (((normOff | normCount) & 7) == 0) {
        DataCopy(normTensor_[bufIdx], normOutGM_[normOff], normCount);
    } else {
        uint8_t rPad = static_cast<uint8_t>((8 - (normCount & 7)) & 7);
        DataCopyExtParams normParams{1U, static_cast<uint32_t>(normCount * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> padParams{rPad > 0, 0, rPad, 0.0f};
        DataCopyPad(normTensor_[bufIdx], normOutGM_[normOff], normParams, padParams);
    }

    if (k > 0) {
        int64_t sumOff = stepOffset * 6;
        int32_t sumCount = m * 6;
        if (((sumOff | sumCount) & 7) == 0) {
            DataCopy(sumTensor_[bufIdx], sumOutGM_[sumOff], sumCount);
        } else {
            uint8_t rPad = static_cast<uint8_t>((8 - (sumCount & 7)) & 7);
            DataCopyExtParams sumParams{1U, static_cast<uint32_t>(sumCount * sizeof(float)), 0U, 0U, 0U};
            DataCopyPadExtParams<float> sumPad{rPad > 0, 0, rPad, 1.0f};
            DataCopyPad(sumTensor_[bufIdx], sumOutGM_[sumOff], sumParams, sumPad);
        }
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::CopyOutGradN6(int64_t t0, int32_t m)
{
    int64_t gmOff = t0 * 36;
    int32_t count = m * 36;
    if (((gmOff | count) & 7) == 0) {
        DataCopy(gradInputGM_[gmOff], outTensor_, count);
    } else {
        DataCopyExtParams copyParams{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(gradInputGM_[gmOff], outTensor_, copyParams);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeColStepFastN6Va(int32_t curBuf, int32_t mPad, TEventID curEv)
{
#if !defined(__DAV_C220_CUBE__)
    ExpandNorm6(VA6_D_N, (curBuf == 0) ? VA6_S_NORM0 : VA6_S_NORM1, mPad);
    ExpandSum6((curBuf == 0) ? VA6_S_SUM0 : VA6_S_SUM1, mPad);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(curEv);

    int32_t rowStride = 6 * mPad;
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((36 * mPad) >> 6);

    __ubuf__ float* g   = reinterpret_cast<__ubuf__ float*>(gTensor_.GetPhyAddr());
    __ubuf__ float* n   = reinterpret_cast<__ubuf__ float*>(nTensor_.GetPhyAddr());
    __ubuf__ float* p   = reinterpret_cast<__ubuf__ float*>(pTensor_.GetPhyAddr());
    __ubuf__ float* out = reinterpret_cast<__ubuf__ float*>(outTensor_.GetPhyAddr());
    __ubuf__ float* s   = reinterpret_cast<__ubuf__ float*>(sTensor_.GetPhyAddr());
    __ubuf__ float* dot = reinterpret_cast<__ubuf__ float*>(dotTensor_.GetPhyAddr());
    __ubuf__ float* inv = reinterpret_cast<__ubuf__ float*>(invSTensor_.GetPhyAddr());
    __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(onesTensor_.GetPhyAddr());

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, n, mn2Reps, 1, 1, 1, 8, 8, 8);
    vdiv(inv, one, s, mnReps, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);

    vadd(dot, p + 0 * rowStride, p + 1 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    vadd(out, p + 2 * rowStride, p + 3 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    vadd(n,   p + 4 * rowStride, p + 5 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, out, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, n,   mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    #pragma clang loop unroll(full)
    for (int32_t r = 0; r < 6; ++r) {
        vsub(n + r * rowStride, g + r * rowStride, dot, mnReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(full)
    for (int32_t r = 0; r < 6; ++r) {
        vmul(g + r * rowStride, n + r * rowStride, inv, mnReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeRowStepFastN6Va(int32_t curBuf, int32_t mPad, TEventID curEv)
{
#if !defined(__DAV_C220_CUBE__)
    ExpandNorm6(VA6_D_N, (curBuf == 0) ? VA6_S_NORM0 : VA6_S_NORM1, mPad);
    ExpandSum6((curBuf == 0) ? VA6_S_SUM0 : VA6_S_SUM1, mPad);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(curEv);

    int32_t rowStride = 6 * mPad;
    int32_t hSteps = mPad >> 6;
    uint8_t pb = static_cast<uint8_t>(mPad >> 3);
    uint8_t rowBlk = static_cast<uint8_t>(rowStride >> 3);
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((36 * mPad) >> 6);

    __ubuf__ float* g   = reinterpret_cast<__ubuf__ float*>(gTensor_.GetPhyAddr());
    __ubuf__ float* n   = reinterpret_cast<__ubuf__ float*>(nTensor_.GetPhyAddr());
    __ubuf__ float* p   = reinterpret_cast<__ubuf__ float*>(pTensor_.GetPhyAddr());
    __ubuf__ float* out = reinterpret_cast<__ubuf__ float*>(outTensor_.GetPhyAddr());
    __ubuf__ float* s   = reinterpret_cast<__ubuf__ float*>(sTensor_.GetPhyAddr());
    __ubuf__ float* dot = reinterpret_cast<__ubuf__ float*>(dotTensor_.GetPhyAddr());
    __ubuf__ float* inv = reinterpret_cast<__ubuf__ float*>(invSTensor_.GetPhyAddr());
    __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(onesTensor_.GetPhyAddr());

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, n, mn2Reps, 1, 1, 1, 8, 8, 8);
    vdiv(inv, one, s, mnReps, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);

    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        vadd(dot + ho, p + 0 * mPad + ho, p + 1 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
        vadd(s + ho,   p + 2 * mPad + ho, p + 3 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
        vadd(out + ho, p + 4 * mPad + ho, p + 5 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
    }
    pipe_barrier(PIPE_V);
    vadd(dot, dot, s,   mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, out, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 6; ++r) {
            vsub(n + r * rowStride + ho, g + r * rowStride + ho, dot + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
        }
    }
    pipe_barrier(PIPE_V);
    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 6; ++r) {
            vmul(g + r * rowStride + ho, n + r * rowStride + ho, inv + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
        }
    }
    pipe_barrier(PIPE_V);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeSoftmaxStepN6Va(int32_t mPad)
{
#if !defined(__DAV_C220_CUBE__)
    ExpandNorm6(VA6_D_N, VA6_S_NORM0, mPad);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

    int32_t rowStride = 6 * mPad;
    int32_t hSteps = mPad >> 6;
    uint8_t pb = static_cast<uint8_t>(mPad >> 3);
    uint8_t rowBlk = static_cast<uint8_t>(rowStride >> 3);
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((36 * mPad) >> 6);

    __ubuf__ float* g   = reinterpret_cast<__ubuf__ float*>(gTensor_.GetPhyAddr());
    __ubuf__ float* n   = reinterpret_cast<__ubuf__ float*>(nTensor_.GetPhyAddr());
    __ubuf__ float* p   = reinterpret_cast<__ubuf__ float*>(pTensor_.GetPhyAddr());
    __ubuf__ float* out = reinterpret_cast<__ubuf__ float*>(outTensor_.GetPhyAddr());
    __ubuf__ float* s   = reinterpret_cast<__ubuf__ float*>(sTensor_.GetPhyAddr());
    __ubuf__ float* dot = reinterpret_cast<__ubuf__ float*>(dotTensor_.GetPhyAddr());

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, n, mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    if constexpr (schMode == 2) {
        for (int32_t h = 0; h < hSteps; ++h) {
            int32_t ho = h * 64;
            vadd(dot + ho, p + 4 * mPad + ho, p + 5 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
        }
        pipe_barrier(PIPE_V);
        for (int32_t h = 0; h < hSteps; ++h) {
            int32_t ho = h * 64;
            vadd(dot + ho, p + 0 * mPad + ho, dot + ho,          6, 1, 1, 1, pb, rowBlk, pb);
        }
        pipe_barrier(PIPE_V);
        for (int32_t h = 0; h < hSteps; ++h) {
            int32_t ho = h * 64;
            vadd(dot + ho, dot + ho,          p + 1 * mPad + ho, 6, 1, 1, 1, pb, pb, rowBlk);
        }
        pipe_barrier(PIPE_V);
        for (int32_t h = 0; h < hSteps; ++h) {
            int32_t ho = h * 64;
            vadd(dot + ho, dot + ho,          p + 2 * mPad + ho, 6, 1, 1, 1, pb, pb, rowBlk);
        }
        pipe_barrier(PIPE_V);
        for (int32_t h = 0; h < hSteps; ++h) {
            int32_t ho = h * 64;
            vadd(dot + ho, dot + ho,          p + 3 * mPad + ho, 6, 1, 1, 1, pb, pb, rowBlk);
        }
        pipe_barrier(PIPE_V);
    } else {
        for (int32_t h = 0; h < hSteps; ++h) {
            int32_t ho = h * 64;
            vadd(dot + ho, p + 0 * mPad + ho, p + 1 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
            vadd(s + ho,   p + 2 * mPad + ho, p + 3 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
            vadd(out + ho, p + 4 * mPad + ho, p + 5 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
        }
        pipe_barrier(PIPE_V);
        vadd(dot, dot, s,   mnReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dot, dot, out, mnReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 6; ++r) {
            vsub(out + r * rowStride + ho, g + r * rowStride + ho, dot + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
        }
    }
    pipe_barrier(PIPE_V);
    vmul(g, out, n, mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    PackGrad6(mPad);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeColStepExactN6Va(int32_t curBuf, int32_t mPad, TEventID curEv)
{
#if !defined(__DAV_C220_CUBE__)
    ExpandNorm6(VA6_D_N, (curBuf == 0) ? VA6_S_NORM0 : VA6_S_NORM1, mPad);
    ExpandSum6((curBuf == 0) ? VA6_S_SUM0 : VA6_S_SUM1, mPad);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(curEv);

    int32_t rowStride = 6 * mPad;
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((36 * mPad) >> 6);

    __ubuf__ float* g      = reinterpret_cast<__ubuf__ float*>(gTensor_.GetPhyAddr());
    __ubuf__ float* n      = reinterpret_cast<__ubuf__ float*>(nTensor_.GetPhyAddr());
    __ubuf__ float* p      = reinterpret_cast<__ubuf__ float*>(pTensor_.GetPhyAddr());
    __ubuf__ float* out    = reinterpret_cast<__ubuf__ float*>(outTensor_.GetPhyAddr());
    __ubuf__ float* s      = reinterpret_cast<__ubuf__ float*>(sTensor_.GetPhyAddr());
    __ubuf__ float* dot    = reinterpret_cast<__ubuf__ float*>(dotTensor_.GetPhyAddr());
    __ubuf__ float* sHi    = reinterpret_cast<__ubuf__ float*>(sHiTensor_.GetPhyAddr());
    __ubuf__ float* sLo    = reinterpret_cast<__ubuf__ float*>(sLoTensor_.GetPhyAddr());
    __ubuf__ float* inv    = reinterpret_cast<__ubuf__ float*>(invSTensor_.GetPhyAddr());
    __ubuf__ float* one    = reinterpret_cast<__ubuf__ float*>(onesTensor_.GetPhyAddr());
    __ubuf__ uint16_t* msk = reinterpret_cast<__ubuf__ uint16_t*>(maskU16_.GetPhyAddr());

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, n, mn2Reps, 1, 1, 1, 8, 8, 8);
    vdiv(inv, one, s, mnReps, 1, 1, 1, 8, 0, 8);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(sHi), reinterpret_cast<__ubuf__ uint16_t*>(s), msk, mnReps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    // Exact PyTorch Col sum: (p0 + p4) + p5 + p1 + p2 + p3 (100% flat 256B-aligned!)
    vadd(dot, p + 0 * rowStride, p + 4 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    vsub(sLo, s, sHi, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, p + 5 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, p + 1 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, p + 2 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, p + 3 * rowStride, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    #pragma clang loop unroll(full)
    for (int32_t r = 0; r < 6; ++r) {
        vsub(n + r * rowStride, g + r * rowStride, dot, mnReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(full)
    for (int32_t r = 0; r < 6; ++r) {
        vmul(g + r * rowStride, n + r * rowStride, inv, mnReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vand(reinterpret_cast<__ubuf__ uint16_t*>(p), reinterpret_cast<__ubuf__ uint16_t*>(g), msk, mn2Reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    #pragma clang loop unroll(full)
    for (int32_t r = 0; r < 6; ++r) {
        vmul(out + r * rowStride, p + r * rowStride, sHi, mnReps, 1, 1, 1, 8, 8, 8);
        vmul(g + r * rowStride,   p + r * rowStride, sLo, mnReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vsub(n, n, out, mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(n, n, g,   mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    #pragma clang loop unroll(full)
    for (int32_t r = 0; r < 6; ++r) {
        vmul(out + r * rowStride, n + r * rowStride, inv, mnReps, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vadd(g, p, out, mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeRowStepExactN6Va(int32_t curBuf, int32_t mPad, TEventID curEv)
{
#if !defined(__DAV_C220_CUBE__)
    ExpandNorm6(VA6_D_N, (curBuf == 0) ? VA6_S_NORM0 : VA6_S_NORM1, mPad);
    ExpandSum6((curBuf == 0) ? VA6_S_SUM0 : VA6_S_SUM1, mPad);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(curEv);

    int32_t rowStride = 6 * mPad;
    int32_t hSteps = mPad >> 6;
    uint8_t pb = static_cast<uint8_t>(mPad >> 3);
    uint8_t rowBlk = static_cast<uint8_t>(rowStride >> 3);
    uint8_t mnReps = static_cast<uint8_t>(rowStride >> 6);
    uint8_t mn2Reps = static_cast<uint8_t>((36 * mPad) >> 6);

    __ubuf__ float* g      = reinterpret_cast<__ubuf__ float*>(gTensor_.GetPhyAddr());
    __ubuf__ float* n      = reinterpret_cast<__ubuf__ float*>(nTensor_.GetPhyAddr());
    __ubuf__ float* p      = reinterpret_cast<__ubuf__ float*>(pTensor_.GetPhyAddr());
    __ubuf__ float* out    = reinterpret_cast<__ubuf__ float*>(outTensor_.GetPhyAddr());
    __ubuf__ float* s      = reinterpret_cast<__ubuf__ float*>(sTensor_.GetPhyAddr());
    __ubuf__ float* dot    = reinterpret_cast<__ubuf__ float*>(dotTensor_.GetPhyAddr());
    __ubuf__ float* sHi    = reinterpret_cast<__ubuf__ float*>(sHiTensor_.GetPhyAddr());
    __ubuf__ float* sLo    = reinterpret_cast<__ubuf__ float*>(sLoTensor_.GetPhyAddr());
    __ubuf__ float* inv    = reinterpret_cast<__ubuf__ float*>(invSTensor_.GetPhyAddr());
    __ubuf__ float* one    = reinterpret_cast<__ubuf__ float*>(onesTensor_.GetPhyAddr());
    __ubuf__ uint16_t* msk = reinterpret_cast<__ubuf__ uint16_t*>(maskU16_.GetPhyAddr());

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, n, mn2Reps, 1, 1, 1, 8, 8, 8);
    vdiv(inv, one, s, mnReps, 1, 1, 1, 8, 0, 8);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(sHi), reinterpret_cast<__ubuf__ uint16_t*>(s), msk, mnReps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        vadd(dot + ho, p + 4 * mPad + ho, p + 5 * mPad + ho, 6, 1, 1, 1, pb, rowBlk, rowBlk);
    }
    vsub(sLo, s, sHi, mnReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        vadd(dot + ho, p + 0 * mPad + ho, dot + ho,          6, 1, 1, 1, pb, rowBlk, pb);
    }
    pipe_barrier(PIPE_V);
    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        vadd(dot + ho, dot + ho,          p + 1 * mPad + ho, 6, 1, 1, 1, pb, pb, rowBlk);
    }
    pipe_barrier(PIPE_V);
    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        vadd(dot + ho, dot + ho,          p + 2 * mPad + ho, 6, 1, 1, 1, pb, pb, rowBlk);
    }
    pipe_barrier(PIPE_V);
    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        vadd(dot + ho, dot + ho,          p + 3 * mPad + ho, 6, 1, 1, 1, pb, pb, rowBlk);
    }
    pipe_barrier(PIPE_V);

    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 6; ++r) {
            vsub(n + r * rowStride + ho, g + r * rowStride + ho, dot + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
        }
    }
    pipe_barrier(PIPE_V);
    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 6; ++r) {
            vmul(g + r * rowStride + ho, n + r * rowStride + ho, inv + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
        }
    }
    pipe_barrier(PIPE_V);

    vand(reinterpret_cast<__ubuf__ uint16_t*>(p), reinterpret_cast<__ubuf__ uint16_t*>(g), msk, mn2Reps, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);

    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 6; ++r) {
            vmul(out + r * rowStride + ho, p + r * rowStride + ho, sHi + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
            vmul(g + r * rowStride + ho,   p + r * rowStride + ho, sLo + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
        }
    }
    pipe_barrier(PIPE_V);

    vsub(n, n, out, mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(n, n, g,   mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    for (int32_t h = 0; h < hSteps; ++h) {
        int32_t ho = h * 64;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 6; ++r) {
            vmul(out + r * rowStride + ho, n + r * rowStride + ho, inv + r * mPad + ho, 6, 1, 1, 1, pb, pb, 0);
        }
    }
    pipe_barrier(PIPE_V);

    vadd(g, p, out, mn2Reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
#endif
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ProcessN6Va()
{
    int32_t totalSteps = 2 * numIters_;

    Duplicate(onesTensor_, 1.0f, 64ULL, 1, 1, 8);
    if constexpr (schMode == 2) {
        Duplicate(maskU16_.ReinterpretCast<int32_t>(), static_cast<int32_t>(0xFFFFF000U), 64ULL, 1, 1, 8);
    }
    Duplicate(sumTensor_[0], 1.0f, 64ULL, 12, 1, 8);
    Duplicate(sumTensor_[1], 1.0f, 64ULL, 12, 1, 8);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

    for (int64_t offset = 0; offset < coreT_; offset += maxTileT_) {
        int64_t t0 = coreT0_ + offset;
        int32_t m = static_cast<int32_t>((coreT_ - offset < maxTileT_) ? (coreT_ - offset) : maxTileT_);
        int32_t mPad = (m <= 64) ? 64 : 128;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        CopyInGradN6(0, t0, m);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        CopyInStepN6(1, totalSteps - 1, t0, m);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if (mPad != curVaRows_) {
            BuildVaN6SoA(mPad, offset != 0);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        ExpandNorm6(VA6_D_G, VA6_S_NORM0, mPad);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        int32_t curBuf = 1;
        for (int32_t k = totalSteps - 1; k >= 1; --k) {
            int32_t nextBuf = curBuf ^ 1;
            TEventID curEv = (curBuf == 0) ? EVENT_ID0 : EVENT_ID1;
            TEventID nextEv = (nextBuf == 0) ? EVENT_ID0 : EVENT_ID1;

            WaitFlag<HardEvent::V_MTE2>(nextEv);
            CopyInStepN6(nextBuf, k - 1, t0, m);
            SetFlag<HardEvent::MTE2_V>(nextEv);

            WaitFlag<HardEvent::MTE2_V>(curEv);
            if constexpr (schMode == 2) {
                if ((k & 1) == 1) {
                    ComputeColStepExactN6Va(curBuf, mPad, curEv);
                } else {
                    ComputeRowStepExactN6Va(curBuf, mPad, curEv);
                }
            } else {
                if ((k & 1) == 1) {
                    ComputeColStepFastN6Va(curBuf, mPad, curEv);
                } else {
                    ComputeRowStepFastN6Va(curBuf, mPad, curEv);
                }
            }
            curBuf = nextBuf;
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ComputeSoftmaxStepN6Va(mPad);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (GetBlockIdx() < totalT_) {
            CopyOutGradN6(t0, m);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

// ============================================================================
// MODE 1 & MODE 4: N = 8 AoS (Exact maxTileT=104 qLo=0 Dekker & Fast Double-Buf)
// ============================================================================

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeColStepFastN8(
    const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv)
{
    uint8_t repM = static_cast<uint8_t>(m);
    int32_t m8 = m * 8;
    int32_t fullM8 = m8 & ~63;
    int32_t remM8 = m8 & 63;
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};

    Mul(pTensor_, gTensor_, nCur, 64ULL, repM, flatParams);
    if (fullM8 > 0) {
        Div(invSTensor_, onesTensor_, sCur, 64ULL, static_cast<uint8_t>(fullM8 >> 6), BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    if (remM8 > 0) {
        Div(invSTensor_[fullM8], onesTensor_, sCur[fullM8], static_cast<uint64_t>(remM8), 1, BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(curEv);

    Add(pTensor_[0], pTensor_[0], pTensor_[32], 32ULL, repM, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    Add(pTensor_[0], pTensor_[0], pTensor_[16], 16ULL, repM, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    Add(dotTensor_, pTensor_[0], pTensor_[8], 8ULL, repM, BinaryRepeatParams{1, 1, 1, 1, 8, 8});
    PipeBarrier<PIPE_V>();

    BinaryRepeatParams colBcastParams{1, 1, 0, 8, 8, 1};
    Sub(nTensor_, gTensor_, dotTensor_, 64ULL, repM, colBcastParams);
    PipeBarrier<PIPE_V>();
    Mul(gTensor_, nTensor_, invSTensor_, 64ULL, repM, colBcastParams);
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeRowStepFastN8(
    const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv)
{
    uint8_t repM = static_cast<uint8_t>(m);
    int32_t m8 = m * 8;
    int32_t fullM8 = m8 & ~63;
    int32_t remM8 = m8 & 63;
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};

    Mul(pTensor_, gTensor_, nCur, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();

    BlockReduceSum(dotTensor_, pTensor_, m, 64, 1, 1, 8);
    if (fullM8 > 0) {
        Div(invSTensor_, onesTensor_, sCur, 64ULL, static_cast<uint8_t>(fullM8 >> 6), BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    if (remM8 > 0) {
        Div(invSTensor_[fullM8], onesTensor_, sCur[fullM8], static_cast<uint64_t>(remM8), 1, BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(curEv);

    Brcb(pTensor_, dotTensor_, repM, BrcbRepeatParams{1, 8});
    Brcb(nTensor_, invSTensor_, repM, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();

    Sub(tmpTensor_, gTensor_, pTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
    Mul(gTensor_, tmpTensor_, nTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeColStepExactN8(
    const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv, bool clamped)
{
    int32_t m8 = m * 8;
    int32_t fullM8 = m8 & ~63;
    int32_t remM8 = m8 & 63;
    uint8_t repM = static_cast<uint8_t>(m);
    uint8_t repM4 = static_cast<uint8_t>((m + 3) >> 2);
    uint8_t repM8 = static_cast<uint8_t>((m + 7) >> 3);
    bool copyS = (m >= 32) || (m <= 8);
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};
    UnaryRepeatParams unaryFlat{1, 1, 8, 8};

    Mul(pTensor_, gTensor_, nCur, 64ULL, repM, flatParams);
    if (fullM8 > 0) {
        Div(invSTensor_, onesTensor_, sCur, 64ULL, static_cast<uint8_t>(fullM8 >> 6), BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    if (remM8 > 0) {
        Div(invSTensor_[fullM8], onesTensor_, sCur[fullM8], static_cast<uint64_t>(remM8), 1, BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    And(sHiTensor_.ReinterpretCast<uint16_t>(), sCur.ReinterpretCast<uint16_t>(), maskU16_, 128ULL, repM8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    if (copyS) {
        Adds(sTensor_, sCur, 0.0f, 64ULL, repM8, unaryFlat);
    }
    PipeBarrier<PIPE_V>();
    if (copyS) {
        SetFlag<HardEvent::V_MTE2>(curEv);
    }

    LocalTensor<float> sUse = copyS ? sTensor_ : sCur;
    Add(pTensor_[0], pTensor_[0], pTensor_[32], 32ULL, repM, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    Sub(sLoTensor_, sUse, sHiTensor_, 64ULL, repM8, flatParams);
    PipeBarrier<PIPE_V>();

    Add(dotTensor_, pTensor_[0], pTensor_[8], 32ULL, repM4, BinaryRepeatParams{1, 8, 8, 4, 32, 32});
    PipeBarrier<PIPE_V>();
    Add(dotTensor_, dotTensor_, pTensor_[16], 32ULL, repM4, BinaryRepeatParams{1, 1, 8, 4, 4, 32});
    PipeBarrier<PIPE_V>();
    Add(dotTensor_, dotTensor_, pTensor_[24], 32ULL, repM4, BinaryRepeatParams{1, 1, 8, 4, 4, 32});
    PipeBarrier<PIPE_V>();

    BinaryRepeatParams colBcastParams{1, 1, 0, 8, 8, 1};
    Sub(nTensor_, gTensor_, dotTensor_, 64ULL, repM, colBcastParams);
    PipeBarrier<PIPE_V>();
    Mul(gTensor_, nTensor_, invSTensor_, 64ULL, repM, colBcastParams);
    PipeBarrier<PIPE_V>();

    And(pTensor_.ReinterpretCast<uint16_t>(), gTensor_.ReinterpretCast<uint16_t>(), maskU16_, 128ULL, repM, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    if (!copyS) {
        SetFlag<HardEvent::V_MTE2>(curEv);
    }

    if (clamped) {
        Mins(nTensor_, nTensor_, 3.402823466e38f, 64ULL, repM, unaryFlat);
        Mins(tmpTensor_[3328], pTensor_, 3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
        Maxs(nTensor_, nTensor_, -3.402823466e38f, 64ULL, repM, unaryFlat);
        Maxs(tmpTensor_[3328], tmpTensor_[3328], -3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<float> qHiSafe = clamped ? tmpTensor_[3328] : pTensor_;
    Mul(tmpTensor_, qHiSafe, sHiTensor_, 64ULL, repM, colBcastParams);
    Mul(gTensor_, qHiSafe, sLoTensor_, 64ULL, repM, colBcastParams);
    PipeBarrier<PIPE_V>();

    if (clamped) {
        Mins(tmpTensor_, tmpTensor_, 3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
        Maxs(tmpTensor_, tmpTensor_, -3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
    }

    Sub(tmpTensor_, nTensor_, tmpTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
    Sub(nTensor_, tmpTensor_, gTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
    Mul(nTensor_, nTensor_, invSTensor_, 64ULL, repM, colBcastParams);
    PipeBarrier<PIPE_V>();
    Add(gTensor_, pTensor_, nTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeRowStepExactN8(
    const LocalTensor<float>& nCur, const LocalTensor<float>& sCur, int32_t m, TEventID curEv, bool clamped)
{
    int32_t m8 = m * 8;
    int32_t m8Pad16 = (m8 + 15) & ~15;
    int32_t fullM8 = m8 & ~63;
    int32_t remM8 = m8 & 63;
    uint8_t repM = static_cast<uint8_t>(m);
    uint8_t repM8 = static_cast<uint8_t>((m + 7) >> 3);
    uint8_t repM8_16 = static_cast<uint8_t>((m8Pad16 + 63) >> 6);
    uint8_t repHalf = static_cast<uint8_t>(m8Pad16 >> 4);
    uint16_t trDstStride = (repHalf == 1) ? 0 : 2;
    uint16_t trSrcStride = (repHalf == 1) ? 0 : 16;
    bool copyS = (m >= 32) || (m <= 8);
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};
    UnaryRepeatParams unaryFlat{1, 1, 8, 8};

    Mul(pTensor_, gTensor_, nCur, 64ULL, repM, flatParams);
    if (fullM8 > 0) {
        Div(invSTensor_, onesTensor_, sCur, 64ULL, static_cast<uint8_t>(fullM8 >> 6), BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    if (remM8 > 0) {
        Div(invSTensor_[fullM8], onesTensor_, sCur[fullM8], static_cast<uint64_t>(remM8), 1, BinaryRepeatParams{1, 1, 1, 8, 0, 8});
    }
    And(sHiTensor_.ReinterpretCast<uint16_t>(), sCur.ReinterpretCast<uint16_t>(), maskU16_, 128ULL, repM8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    if (copyS) {
        Adds(sTensor_, sCur, 0.0f, 64ULL, repM8, unaryFlat);
    }
    PipeBarrier<PIPE_V>();
    if (copyS) {
        SetFlag<HardEvent::V_MTE2>(curEv);
    }

    LocalTensor<float> sUse = copyS ? sTensor_ : sCur;
    RunTrPreloaded(repHalf, trDstStride, trSrcStride);
    Sub(sLoTensor_, sUse, sHiTensor_, 64ULL, repM8, flatParams);
    PipeBarrier<PIPE_V>();
    if (!copyS) {
        SetFlag<HardEvent::V_MTE2>(curEv);
    }

    LocalTensor<float> invSBrcb = (m <= 52) ? pTensor_[3328] : pTensor_;
    Add(tmpTensor_[0], tmpTensor_[0], tmpTensor_[4 * m8Pad16], 64ULL, repHalf, flatParams);
    Brcb(invSBrcb, invSTensor_, repM, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();

    Add(dotTensor_, tmpTensor_[0], tmpTensor_[1 * m8Pad16], 64ULL, repM8_16, flatParams);
    PipeBarrier<PIPE_V>();
    Add(dotTensor_, dotTensor_, tmpTensor_[2 * m8Pad16], 64ULL, repM8_16, flatParams);
    PipeBarrier<PIPE_V>();
    Add(dotTensor_, dotTensor_, tmpTensor_[3 * m8Pad16], 64ULL, repM8_16, flatParams);
    PipeBarrier<PIPE_V>();

    Brcb(tmpTensor_, dotTensor_, repM, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();

    Sub(nTensor_, gTensor_, tmpTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
    Mul(gTensor_, nTensor_, invSBrcb, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();

    And(pTensor_.ReinterpretCast<uint16_t>(), gTensor_.ReinterpretCast<uint16_t>(), maskU16_, 128ULL, repM, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    Brcb(tmpTensor_, sHiTensor_, repM, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();

    if (clamped) {
        Mins(nTensor_, nTensor_, 3.402823466e38f, 64ULL, repM, unaryFlat);
        Mins(tmpTensor_[3328], pTensor_, 3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
        Maxs(nTensor_, nTensor_, -3.402823466e38f, 64ULL, repM, unaryFlat);
        Maxs(tmpTensor_[3328], tmpTensor_[3328], -3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<float> qHiSafe = clamped ? tmpTensor_[3328] : pTensor_;
    Mul(tmpTensor_, qHiSafe, tmpTensor_, 64ULL, repM, flatParams);
    Brcb(gTensor_, sLoTensor_, repM, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();

    if (clamped) {
        Mins(tmpTensor_, tmpTensor_, 3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
        Maxs(tmpTensor_, tmpTensor_, -3.402823466e38f, 64ULL, repM, unaryFlat);
        PipeBarrier<PIPE_V>();
    }

    Sub(tmpTensor_, nTensor_, tmpTensor_, 64ULL, repM, flatParams);
    Mul(gTensor_, qHiSafe, gTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();

    Sub(nTensor_, tmpTensor_, gTensor_, 64ULL, repM, flatParams);
    if (m > 52) {
        Brcb(tmpTensor_, invSTensor_, repM, BrcbRepeatParams{1, 8});
    }
    PipeBarrier<PIPE_V>();

    Mul(nTensor_, nTensor_, (m <= 52) ? invSBrcb : tmpTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
    Add(gTensor_, pTensor_, nTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ComputeSoftmaxStepN8(const LocalTensor<float>& n0, int32_t m)
{
    uint8_t repM = static_cast<uint8_t>(m);
    BinaryRepeatParams flatParams{1, 1, 1, 8, 8, 8};

    Mul(pTensor_, gTensor_, n0, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();

    if constexpr (schMode == 4) {
        BlockReduceSum(dotTensor_, pTensor_, m, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    } else {
        int32_t m8 = m * 8;
        int32_t m8Pad16 = (m8 + 15) & ~15;
        uint8_t repM8_16 = static_cast<uint8_t>((m8Pad16 + 63) >> 6);
        uint8_t repHalf = static_cast<uint8_t>(m8Pad16 >> 4);
        uint16_t trDstStride = (repHalf == 1) ? 0 : 2;
        uint16_t trSrcStride = (repHalf == 1) ? 0 : 16;

        RunTrPreloaded(repHalf, trDstStride, trSrcStride);
        PipeBarrier<PIPE_V>();

        Add(tmpTensor_[0], tmpTensor_[0], tmpTensor_[4 * m8Pad16], 64ULL, repHalf, flatParams);
        PipeBarrier<PIPE_V>();

        Add(dotTensor_, tmpTensor_[0], tmpTensor_[1 * m8Pad16], 64ULL, repM8_16, flatParams);
        PipeBarrier<PIPE_V>();
        Add(dotTensor_, dotTensor_, tmpTensor_[2 * m8Pad16], 64ULL, repM8_16, flatParams);
        PipeBarrier<PIPE_V>();
        Add(dotTensor_, dotTensor_, tmpTensor_[3 * m8Pad16], 64ULL, repM8_16, flatParams);
        PipeBarrier<PIPE_V>();
    }

    Brcb(pTensor_, dotTensor_, repM, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();

    Sub(nTensor_, gTensor_, pTensor_, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();

    Mul(outTensor_, nTensor_, n0, 64ULL, repM, flatParams);
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::ProcessN8()
{
    int32_t totalSteps = 2 * numIters_;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

    for (int64_t offset = 0; offset < coreT_; offset += maxTileT_) {
        int64_t t0 = coreT0_ + offset;
        int32_t m = static_cast<int32_t>((coreT_ - offset < maxTileT_) ? (coreT_ - offset) : maxTileT_);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(gTensor_, gradOutputGM_[t0 * 64], m * 64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        int64_t stepOffset0 = static_cast<int64_t>(totalSteps - 1) * totalT_ + t0;
        DataCopy(normTensor_[1], normOutGM_[stepOffset0 * 64], m * 64);
        DataCopy(sumTensor_[1], sumOutGM_[stepOffset0 * 8], m * 8);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if (offset == 0) {
            if constexpr (schMode == 1) {
                BuildVaTrSrc();
                Duplicate(onesTensor_, 1.0f, 64ULL, 1, 1, 8);
                Duplicate(maskU16_.ReinterpretCast<int32_t>(), static_cast<int32_t>(0xFFFFF000U), 64ULL, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            } else {
                Duplicate(onesTensor_, 1.0f, 64ULL, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
        }

        if constexpr (schMode == 1) {
            int32_t m8Pad16 = (m * 8 + 15) & ~15;
            if (m8Pad16 != curVaRows_) {
                UpdateVaTrDst(VA_TR_DST, tmpTensor_, m8Pad16, offset != 0);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        int32_t curBuf = 1;
        for (int32_t k = totalSteps - 1; k >= 1; --k) {
            int32_t nextBuf = curBuf ^ 1;
            TEventID curEv = (curBuf == 0) ? EVENT_ID0 : EVENT_ID1;
            TEventID nextEv = (nextBuf == 0) ? EVENT_ID0 : EVENT_ID1;

            WaitFlag<HardEvent::V_MTE2>(nextEv);
            int64_t stepOffset = static_cast<int64_t>(k - 1) * totalT_ + t0;
            DataCopy(normTensor_[nextBuf], normOutGM_[stepOffset * 64], m * 64);
            if (k > 1) {
                DataCopy(sumTensor_[nextBuf], sumOutGM_[stepOffset * 8], m * 8);
            }
            SetFlag<HardEvent::MTE2_V>(nextEv);

            WaitFlag<HardEvent::MTE2_V>(curEv);
            if constexpr (schMode == 4) {
                if ((k & 1) == 1) {
                    ComputeColStepFastN8(normTensor_[curBuf], sumTensor_[curBuf], m, curEv);
                } else {
                    ComputeRowStepFastN8(normTensor_[curBuf], sumTensor_[curBuf], m, curEv);
                }
            } else {
                bool needClamp = (m <= 52) && ((numIters_ > 50) ? (k < totalSteps - 100) : (numIters_ > 24 && k < totalSteps - 16));
                if ((k & 1) == 1) {
                    ComputeColStepExactN8(normTensor_[curBuf], sumTensor_[curBuf], m, curEv, needClamp);
                } else {
                    ComputeRowStepExactN8(normTensor_[curBuf], sumTensor_[curBuf], m, curEv, needClamp);
                }
            }
            curBuf = nextBuf;
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ComputeSoftmaxStepN8(normTensor_[0], m);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (GetBlockIdx() < totalT_) {
            DataCopy(gradInputGM_[t0 * 64], outTensor_, m * 64);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

template <typename T, uint32_t schMode>
__aicore__ inline void MhcSinkhornGrad<T, schMode>::Process()
{
    if (coreT_ <= 0) {
        return;
    }
    if constexpr (schMode == 0) {
        ProcessN4();
    } else if constexpr (schMode == 1 || schMode == 4) {
        ProcessN8();
    } else {
        ProcessN6Va();
    }
}

} // namespace NsMhcSinkhornGrad
#endif // MHCSINKHORNGRAD_H
