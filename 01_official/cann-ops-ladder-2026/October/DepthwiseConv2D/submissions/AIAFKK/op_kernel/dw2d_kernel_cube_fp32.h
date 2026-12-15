/*!
 * \file dw2d_kernel_cube_fp32.h
 * \brief FP32 Toeplitz 矩阵路径。依据宽度对齐和分块选择直接搬运或向量打包，按槽位同步生产与消费。
 */

#ifndef DW2D_KERNEL_CUBE_FP32_H
#define DW2D_KERNEL_CUBE_FP32_H
#include "depthwise_conv2_d_fast.h"
#include "dw2d_cube_vector_tail.h"

namespace NsDepthwiseConv2D
{
// 纯 AIC_ONLY FP32 硬件 Mmad 位精确 Toeplitz 权重合成常量基表（总计 43.5 KiB ELF .rodata，覆盖 S in {1,2}, K in {3,5,7}, P=K/2）
struct Dw2dF32ECol7 {
    float data[7 * 128];
};

constexpr Dw2dF32ECol7 MakeDw2dF32ECol7()
{
    Dw2dF32ECol7 t{};
    for (int32_t b = 0; b < 7; ++b) {
        t.data[b * 128 + b * 8 + 0] = 1.0f;
    }
    return t;
}

template <int32_t MaxSlots, int32_t Stride> struct Dw2dF32BasisL0bNZ {
    float data[MaxSlots * 8 * 128];
};

template <int32_t MaxSlots, int32_t Stride> constexpr Dw2dF32BasisL0bNZ<MaxSlots, Stride> MakeDw2dF32Basis()
{
    Dw2dF32BasisL0bNZ<MaxSlots, Stride> t{};
    for (int32_t col = 0; col < 7; ++col) {
        const int32_t d = col - 3;
        for (int32_t sl = 0; sl < MaxSlots; ++sl) {
            const int32_t relKb = sl - 1;
            const int32_t ds = d - relKb * 8;
            for (int32_t nc = 0; nc < 16; ++nc) {
                const int32_t kc = Stride * nc + ds;
                if (kc >= 0 && kc < 8) {
                    const int32_t outCol = sl * 128 + nc * 8 + kc;
                    t.data[(outCol >> 4) * 128 + (outCol & 15) * 8 + col] = 1.0f;
                }
            }
        }
    }
    return t;
}

alignas(512) __gm__ static constexpr Dw2dF32ECol7 DW2D_G_ECOL_F32 = MakeDw2dF32ECol7();
alignas(512) __gm__ static constexpr Dw2dF32BasisL0bNZ<4, 1> DW2D_G_BASIS_F32_S1 = MakeDw2dF32Basis<4, 1>();
alignas(512) __gm__ static constexpr Dw2dF32BasisL0bNZ<6, 2> DW2D_G_BASIS_F32_S2 = MakeDw2dF32Basis<6, 2>();

template <typename T> class DepthwiseConv2DToeplitzCubeV2
{
  public:
    static constexpr int64_t C0 = (sizeof(T) == 2) ? 16 : 8;
    static constexpr int64_t FRAC_B = 16 * C0;                           // 256 half / 128 float = 512B
    static constexpr uint32_t VEC_ELEMS = (sizeof(T) == 2) ? 128U : 64U; // 256B

    __aicore__ inline DepthwiseConv2DToeplitzCubeV2() {}

    __aicore__ inline static int64_t MinI64(int64_t a, int64_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ inline static int32_t MinI32(int32_t a, int32_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ inline static int32_t MaxI32(int32_t a, int32_t b)
    {
        return a > b ? a : b;
    }

    __aicore__ inline static int64_t FloorDivC0(int64_t x)
    {
        if constexpr (sizeof(T) == 2) {
            return x >= 0 ? (x >> 4) : -((-x + 15) >> 4);
        } else {
            return x >= 0 ? (x >> 3) : -((-x + 7) >> 3);
        }
    }

    __aicore__ inline void ComputeInputWindow(int64_t ohStart, int64_t curRows, int64_t& ihFirst, int64_t& validInRows,
                                              uint8_t& padTop, uint8_t& padBotReal) const
    {
        const int64_t winTop = ohStart * d.stride - d.pad;
        ihFirst = winTop > 0 ? winTop : 0;
        padTop = static_cast<uint8_t>(ihFirst - winTop);
        const int64_t winBot = (ohStart + curRows - 1) * d.stride + (d.kh - 1) * d.dilation - d.pad;
        const int64_t ihLast = MinI64(d.h - 1, winBot);
        validInRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
        padBotReal = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
    }

    __aicore__ static inline uint8_t GetFp32N32Mode(int32_t nbToKb, int32_t relMin, int32_t relMax, int32_t wC1,
                                                    int32_t owC1, int32_t kh, uint32_t wBufCount, uint64_t l0bBytes)
    {
        if (owC1 < 2 || kh <= 0)
            return 0U;
        const uint64_t khBytes = static_cast<uint64_t>(kh) * 512ULL;
        const uint64_t bufs = static_cast<uint64_t>(wBufCount);
        if (nbToKb == 2 && relMin == -1 && relMax == 2 && wC1 == 2 * owC1 && bufs * 8ULL * khBytes <= l0bBytes) {
            return 1U;
        }
        if (nbToKb == 4 && relMin == -1 && relMax == 3 && wC1 > 4 * (owC1 - 1) && wC1 <= 4 * owC1 &&
            bufs * 7ULL * khBytes <= l0bBytes) {
            return 2U;
        }
        if (nbToKb == 4 && relMin == -1 && relMax == 4 && owC1 >= 2 && wC1 >= 4 * owC1 - 2 && wC1 <= 4 * owC1 &&
            bufs * 10ULL * khBytes <= l0bBytes) {
            return 3U;
        }
        return 0U;
    }

    __aicore__ static inline uint64_t GetFp32L0bSlotElems(uint8_t mode, int32_t kh, uint64_t wMatElems)
    {
        const uint64_t khElems = static_cast<uint64_t>(kh) * 128ULL;
        if (mode == 1U)
            return 8ULL * khElems;
        if (mode == 2U)
            return 7ULL * khElems;
        if (mode == 3U)
            return 10ULL * khElems;
        return wMatElems;
    }

    // Pre-interleaved N=32 FP32 L0B loader (supports both AIV [slot][kh] and AIC_ONLY [kh][slot] khMajor):
    __aicore__ static inline void LoadFp32N32L0B(uint8_t mode, const LocalTensor<float>& l0bSlot,
                                                 const LocalTensor<float>& l1WSlot, const LoadData2DParams& l2p,
                                                 int32_t kh, bool khMajor = false, int32_t numSlots = 0)
    {
        const uint32_t khFrac = static_cast<uint32_t>(kh) * 128U;
        if (!khMajor) {
            LoadData(l0bSlot, l1WSlot, l2p);
        } else {
            LoadData2DParams lp{};
            lp.repeatTimes = static_cast<uint8_t>(kh);
            lp.srcStride = static_cast<uint16_t>(numSlots);
            lp.dstGap = 0;
            for (uint32_t sl = 0U; sl < static_cast<uint32_t>(numSlots); ++sl) {
                lp.startIndex = static_cast<uint16_t>(sl);
                LoadData(l0bSlot[sl * khFrac], l1WSlot, lp);
            }
        }
        if (mode == 0U)
            return;
        LoadData2DParams p32{};
        p32.repeatTimes = static_cast<uint8_t>(kh);
        p32.srcStride = khMajor ? static_cast<uint16_t>(numSlots) : 1U;
        p32.dstGap = 1;
        if (mode == 1U) {
            p32.startIndex = khMajor ? 3U : static_cast<uint16_t>(3 * kh);
            LoadData(l0bSlot[4U * khFrac], l1WSlot, p32);
            p32.startIndex = khMajor ? 1U : static_cast<uint16_t>(kh);
            LoadData(l0bSlot[4U * khFrac + 128U], l1WSlot, p32);
            p32.startIndex = khMajor ? 2U : static_cast<uint16_t>(2 * kh);
            LoadData(l0bSlot[6U * khFrac], l1WSlot, p32);
            p32.startIndex = 0U;
            LoadData(l0bSlot[6U * khFrac + 128U], l1WSlot, p32);
        } else if (mode == 2U) {
            p32.startIndex = khMajor ? 4U : static_cast<uint16_t>(4 * kh);
            LoadData(l0bSlot[5U * khFrac], l1WSlot, p32);
            p32.startIndex = 0U;
            LoadData(l0bSlot[5U * khFrac + 128U], l1WSlot, p32);
        } else {
            p32.startIndex = khMajor ? 5U : static_cast<uint16_t>(5 * kh);
            LoadData(l0bSlot[6U * khFrac], l1WSlot, p32);
            p32.startIndex = khMajor ? 1U : static_cast<uint16_t>(kh);
            LoadData(l0bSlot[6U * khFrac + 128U], l1WSlot, p32);
            p32.startIndex = khMajor ? 4U : static_cast<uint16_t>(4 * kh);
            LoadData(l0bSlot[8U * khFrac], l1WSlot, p32);
            p32.startIndex = 0U;
            LoadData(l0bSlot[8U * khFrac + 128U], l1WSlot, p32);
        }
    }

    __aicore__ static inline void LoadFp32Bias32(const LocalTensor<float>& btSlot, const LocalTensor<float>& l1BiasSlot)
    {
        DataCopy(btSlot, l1BiasSlot, DataCopyParams{1, 1, 0, 0});
        DataCopy(btSlot[16], l1BiasSlot, DataCopyParams{1, 1, 0, 0});
    }

    __aicore__ static inline void Load3dFp32Fast(__ca__ float* dst, __cbuf__ float* src, uint16_t kU16, uint16_t mU16,
                                                 uint8_t strideW, uint8_t filterW, uint8_t dilW)
    {
        img2colv2_cbuf_to_ca(dst, src, kU16, mU16, uint16_t(0), uint16_t(0), strideW, uint8_t(1), filterW, uint8_t(1),
                             dilW, uint8_t(1), false, false, false, false, uint16_t(8));
    }

    __aicore__ static inline void Load3dElemFast(__ca__ T* dst, __cbuf__ T* src, uint16_t kU16, uint16_t mU16,
                                                 uint8_t strideW, uint8_t filterW, uint8_t dilW)
    {
        img2colv2_cbuf_to_ca(dst, src, kU16, mU16, uint16_t(0), uint16_t(0), strideW, uint8_t(1), filterW, uint8_t(1),
                             dilW, uint8_t(1), false, false, false, false, static_cast<uint16_t>(C0));
    }

    // FP32 Phased N=32 纯净 2-slot (Bank 0/1 零冲突) 紧凑实现 + 直接 img2colv2_cbuf_to_ca 内联 + 硬件 UnitFlag
    // 与下游 Fixpipe(unitFlag=3) 严格 1:1 匹配，允许 M/FIX 分形级并行重叠。
    template <bool UseUF = false>
    __aicore__ __attribute__((noinline)) static void
    EmitFp32Sym4PhasedMmad(bool hasBias, const LocalTensor<float>& l1Cur, const LocalTensor<float>& l0a0,
                           const LocalTensor<float>& l0a1, __ca__ float* l0aPtr0, __ca__ float* l0aPtr1,
                           __cb__ float* l0bPtr, __cc__ float* l0cPtr, uint64_t btAddr, uint16_t mU16, uint16_t kU16,
                           uint32_t mTotal16, uint64_t l1KbStep, int32_t wC1, int32_t owC1, int32_t khFracB,
                           const LoadData3DParamsV2<float>& l3p, bool resetFmat, bool& needWaitB, event_t evBM1Wait,
                           uint8_t& l0aSlot, bool preloadedKb0 = false)
    {
        constexpr uint8_t UF_KEEP = UseUF ? 2U : 0U;
        constexpr uint8_t UF_FLIP = UseUF ? 3U : 0U;
        __cbuf__ float* const l1Base = reinterpret_cast<__cbuf__ float*>(l1Cur.GetPhyAddr());
        const uint8_t sw = l3p.strideW, fw = l3p.filterW, dw = l3p.dilationFilterW;
        const uint32_t s1 = static_cast<uint32_t>(khFracB);
        const uint32_t s2 = 2U * s1;
        const uint32_t s3 = 3U * s1;
        const uint32_t w31 = 4U * s1;
        const uint32_t w20 = 6U * s1;
        const bool oddOw = ((owC1 & 1) != 0);
        uint8_t curA = l0aSlot;
        if (!preloadedKb0) {
            DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (resetFmat)
                LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
            else
                Load3dFp32Fast(curA ? l0aPtr1 : l0aPtr0, l1Base, kU16, mU16, sw, fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
        }
        for (int32_t kb = 0; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 1;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (needWaitB) {
                DW_WAIT_EV2(HardEvent::MTE1_M, evBM1Wait == EVENT_ID4, EVENT_ID3, EVENT_ID4);
                needWaitB = false;
            }
            __ca__ float* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            const uint32_t nbEven = static_cast<uint32_t>(kb >> 1);
            __cc__ float* const cEven = l0cPtr + nbEven * mTotal16;
            if (nbEven > 0U) {
                if (hasBias)
                    mad(cEven - mTotal16, aPtr, l0bPtr + w31, btAddr, mU16, kU16, 32, UF_KEEP, false, true, false);
                else
                    mad(cEven - mTotal16, aPtr, l0bPtr + w31, mU16, kU16, 32, UF_KEEP, false, false, true);
            } else {
                if (hasBias)
                    mad(cEven, aPtr, l0bPtr + s1, btAddr, mU16, kU16, 16, UF_KEEP, false, true, false);
                else
                    mad(cEven, aPtr, l0bPtr + s1, mU16, kU16, 16, UF_KEEP, false, false, true);
            }
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 1; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 2;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            __ca__ float* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            const int32_t nbEven = kb >> 1;
            __cc__ float* const cEven = l0cPtr + static_cast<uint32_t>(nbEven) * mTotal16;
            if (nbEven + 2 < owC1 || (oddOw && nbEven + 1 < owC1)) {
                mad(cEven, aPtr, l0bPtr + w20, mU16, kU16, 32, UF_KEEP, false, false, false);
            } else {
                mad(cEven, aPtr, l0bPtr + s2, mU16, kU16, 16, UF_KEEP, false, false, false);
                if (nbEven + 1 < owC1) {
                    if (hasBias)
                        mad(cEven + mTotal16, aPtr, l0bPtr, btAddr, mU16, kU16, 16, UF_KEEP, false, true, false);
                    else
                        mad(cEven + mTotal16, aPtr, l0bPtr, mU16, kU16, 16, UF_KEEP, false, false, true);
                }
            }
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 2; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 3;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            __ca__ float* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            const uint32_t nbEven = static_cast<uint32_t>((kb - 2) >> 1);
            if constexpr (UseUF) {
                if (kb == 2) {
                    mad(l0cPtr, aPtr, l0bPtr + s3, mU16, kU16, 16, UF_FLIP, false, false, false);
                    mad(l0cPtr + mTotal16, aPtr, l0bPtr + s1, mU16, kU16, 16, UF_KEEP, false, false, false);
                } else {
                    mad(l0cPtr + nbEven * mTotal16, aPtr, l0bPtr + w31, mU16, kU16, 32, UF_KEEP, false, false, false);
                }
            } else {
                mad(l0cPtr + nbEven * mTotal16, aPtr, l0bPtr + w31, mU16, kU16, 32, 0, false, false, false);
            }
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 3; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            if (kb + 4 < wC1) {
                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(kb + 4) * l1KbStep, kU16, mU16,
                               sw, fw, dw);
                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            }
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            __ca__ float* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            const int32_t nbOdd = kb >> 1;
            __cc__ float* const cOdd = l0cPtr + static_cast<uint32_t>(nbOdd) * mTotal16;
            if (nbOdd + 1 < owC1)
                mad(cOdd, aPtr, l0bPtr + w20, mU16, kU16, 32, UF_FLIP, false, false, false);
            else
                mad(cOdd, aPtr, l0bPtr + s2, mU16, kU16, 16, UF_FLIP, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        l0aSlot = curA;
    }

    template <bool UseUF = false>
    __aicore__ __attribute__((noinline)) static void
    EmitFp32S2K3PhasedMmad(bool hasBias, const LocalTensor<float>& l1Cur, const LocalTensor<float>& l0a0,
                           const LocalTensor<float>& l0a1, __ca__ float* l0aPtr0, __ca__ float* l0aPtr1,
                           __cb__ float* l0bPtr, __cc__ float* l0cPtr, uint64_t btAddr, uint16_t mU16, uint16_t kU16,
                           uint32_t mTotal16, uint64_t l1KbStep, int32_t wC1, int32_t owC1, int32_t khFracB,
                           const LoadData3DParamsV2<float>& l3p, bool resetFmat, bool& needWaitB, event_t evBM1Wait,
                           uint8_t& l0aSlot, bool preloadedKb0 = false)
    {
        constexpr uint8_t UF_KEEP = UseUF ? 2U : 0U;
        constexpr uint8_t UF_FLIP = UseUF ? 3U : 0U;
        __cbuf__ float* const l1Base = reinterpret_cast<__cbuf__ float*>(l1Cur.GetPhyAddr());
        const uint8_t sw = l3p.strideW, fw = l3p.filterW, dw = l3p.dilationFilterW;
        const uint32_t s1 = static_cast<uint32_t>(khFracB);
        const uint32_t s2 = 2U * s1;
        const uint32_t s3 = 3U * s1;
        const uint32_t s4 = 4U * s1;
        const uint32_t w40 = 5U * s1;
        uint8_t curA = l0aSlot;
        if (!preloadedKb0) {
            DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (resetFmat)
                LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
            else
                Load3dFp32Fast(curA ? l0aPtr1 : l0aPtr0, l1Base, kU16, mU16, sw, fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
        }
        for (int32_t kb = 0; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 1;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (needWaitB) {
                DW_WAIT_EV2(HardEvent::MTE1_M, evBM1Wait == EVENT_ID4, EVENT_ID3, EVENT_ID4);
                needWaitB = false;
            }
            __ca__ float* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            __cc__ float* const cPtr = l0cPtr + static_cast<uint32_t>(kb >> 2) * mTotal16;
            if (hasBias)
                mad(cPtr, aPtr, l0bPtr + s1, btAddr, mU16, kU16, 16, UF_KEEP, false, true, false);
            else
                mad(cPtr, aPtr, l0bPtr + s1, mU16, kU16, 16, UF_KEEP, false, false, true);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 1; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 2;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            mad(l0cPtr + static_cast<uint32_t>(kb >> 2) * mTotal16, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s2, mU16, kU16,
                16, UF_KEEP, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 2; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 3;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            mad(l0cPtr + static_cast<uint32_t>(kb >> 2) * mTotal16, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s3, mU16, kU16,
                16, UF_KEEP, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 3; kb < wC1; kb += 8) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 8 < wC1) ? (kb + 8) : ((7 < wC1) ? 7 : -1);
            if (nxtKb >= 0) {
                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16,
                               sw, fw, dw);
                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            }
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            const int32_t nb = kb >> 2;
            __ca__ float* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            __cc__ float* const cPtr = l0cPtr + static_cast<uint32_t>(nb) * mTotal16;
            if constexpr (UseUF) {
                if (kb == 3) {
                    mad(cPtr, aPtr, l0bPtr + s4, mU16, kU16, 16, UF_FLIP, false, false, false);
                    if (1 < owC1)
                        mad(cPtr + mTotal16, aPtr, l0bPtr, mU16, kU16, 16, UF_KEEP, false, false, false);
                } else if (nb + 1 < owC1) {
                    mad(cPtr, aPtr, l0bPtr + w40, mU16, kU16, 32, UF_KEEP, false, false, false);
                } else {
                    mad(cPtr, aPtr, l0bPtr + s4, mU16, kU16, 16, UF_KEEP, false, false, false);
                }
            } else {
                if (nb + 1 < owC1)
                    mad(cPtr, aPtr, l0bPtr + w40, mU16, kU16, 32, 0, false, false, false);
                else
                    mad(cPtr, aPtr, l0bPtr + s4, mU16, kU16, 16, 0, false, false, false);
            }
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        if (7 < wC1) {
            PipeBarrier<PIPE_M>();
            for (int32_t kb = 7; kb < wC1; kb += 8) {
                const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                if (kb + 8 < wC1) {
                    DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                    Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(kb + 8) * l1KbStep, kU16,
                                   mU16, sw, fw, dw);
                    DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                }
                DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                const int32_t nb = kb >> 2;
                __cc__ float* const cPtr = l0cPtr + static_cast<uint32_t>(nb) * mTotal16;
                if (nb + 1 < owC1)
                    mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bPtr + w40, mU16, kU16, 32, UF_FLIP, false, false, false);
                else
                    mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s4, mU16, kU16, 16, UF_FLIP, false, false, false);
                DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                curA = nxtA;
            }
        }
        l0aSlot = curA;
    }

    __aicore__ __attribute__((noinline)) static void EmitFp32S2K5PhasedMmad(
        bool hasBias, const LocalTensor<float>& l1Cur, const LocalTensor<float>& l0a0, const LocalTensor<float>& l0a1,
        __ca__ float* l0aPtr0, __ca__ float* l0aPtr1, __cb__ float* l0bPtr, __cc__ float* l0cPtr, uint64_t btAddr,
        uint16_t mU16, uint16_t kU16, uint32_t mTotal16, uint64_t l1KbStep, int32_t wC1, int32_t owC1, int32_t khFracB,
        const LoadData3DParamsV2<float>& l3p, bool resetFmat, bool& needWaitB, event_t evBM1Wait, uint8_t& l0aSlot)
    {
        __cbuf__ float* const l1Base = reinterpret_cast<__cbuf__ float*>(l1Cur.GetPhyAddr());
        const uint8_t sw = l3p.strideW, fw = l3p.filterW, dw = l3p.dilationFilterW;
        const uint32_t s1 = static_cast<uint32_t>(khFracB);
        const uint32_t s2 = 2U * s1;
        const uint32_t s3 = 3U * s1;
        const uint32_t s4 = 4U * s1;
        __cb__ float* const l0bW51 = l0bPtr + 6U * s1;
        __cb__ float* const l0bW40 = l0bPtr + 8U * s1;
        uint8_t curA = l0aSlot;
        DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
        if (resetFmat)
            LoadData(curA ? l0a1 : l0a0, l1Cur[l1KbStep], l3p);
        else
            Load3dFp32Fast(curA ? l0aPtr1 : l0aPtr0, l1Base + l1KbStep, kU16, mU16, sw, fw, dw);
        DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
        for (int32_t kb = 1; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 2;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (needWaitB) {
                DW_WAIT_EV2(HardEvent::MTE1_M, evBM1Wait == EVENT_ID4, EVENT_ID3, EVENT_ID4);
                needWaitB = false;
            }
            __cc__ float* const cPtr = l0cPtr + static_cast<uint32_t>(kb >> 2) * mTotal16;
            if (hasBias)
                mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s2, btAddr, mU16, kU16, 16, 0, false, true, false);
            else
                mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s2, mU16, kU16, 16, 0, false, false, true);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 2; kb < wC1; kb += 4) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 0;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            mad(l0cPtr + static_cast<uint32_t>(kb >> 2) * mTotal16, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s3, mU16, kU16,
                16, 0, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 0; kb < wC1; kb += 8) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 8 < wC1) ? (kb + 8) : 4;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (kb == 0)
                mad(l0cPtr, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s1, mU16, kU16, 16, 0, false, false, false);
            else
                mad(l0cPtr + static_cast<uint32_t>((kb >> 2) - 1) * mTotal16, curA ? l0aPtr1 : l0aPtr0, l0bW51, mU16,
                    kU16, 32, 0, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 4; kb < wC1; kb += 8) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 8 < wC1) ? (kb + 8) : 3;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16, sw,
                           fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            mad(l0cPtr + static_cast<uint32_t>((kb >> 2) - 1) * mTotal16, curA ? l0aPtr1 : l0aPtr0, l0bW51, mU16, kU16,
                32, 0, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t kb = 3; kb < wC1; kb += 8) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (kb + 8 < wC1) ? (kb + 8) : ((7 < wC1) ? 7 : -1);
            if (nxtKb >= 0) {
                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kU16, mU16,
                               sw, fw, dw);
                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            }
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            const int32_t nb = kb >> 2;
            __cc__ float* const cPtr = l0cPtr + static_cast<uint32_t>(nb) * mTotal16;
            if (nb + 1 < owC1)
                mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bW40, mU16, kU16, 32, 0, false, false, false);
            else
                mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s4, mU16, kU16, 16, 0, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        if (7 < wC1) {
            PipeBarrier<PIPE_M>();
            for (int32_t kb = 7; kb < wC1; kb += 8) {
                const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                if (kb + 8 < wC1) {
                    DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                    Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(kb + 8) * l1KbStep, kU16,
                                   mU16, sw, fw, dw);
                    DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                }
                DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                const int32_t nb = kb >> 2;
                __cc__ float* const cPtr = l0cPtr + static_cast<uint32_t>(nb) * mTotal16;
                if (nb + 1 < owC1)
                    mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bW40, mU16, kU16, 32, 0, false, false, false);
                else
                    mad(cPtr, curA ? l0aPtr1 : l0aPtr0, l0bPtr + s4, mU16, kU16, 16, 0, false, false, false);
                DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                curA = nxtA;
            }
        }
        l0aSlot = curA;
    }

    __aicore__ __attribute__((noinline)) void
    RunKbOuterMmad(LocalTensor<T>& l1Cur, LocalTensor<T>& l0b, LocalTensor<float>& l0cCur, LocalTensor<T>& l0a0,
                   LocalTensor<T>& l0a1, LocalTensor<float>& bt, LoadData3DParamsV2<T>& l3p, const event_t evAM_M1[2],
                   const event_t evAM1_M[2], uint8_t& l0aSlot, int32_t wC1, int32_t owC1, int32_t relMin,
                   int32_t relMax, int32_t nbToKb, int32_t c0Stride, int32_t mTotal, int32_t curB, int32_t validInRows,
                   uint8_t padTop, uint8_t padRight, uint8_t fp32N32Mode = 0U, bool resetFmat = true,
                   bool useUF = false, bool* needWaitBPtr = nullptr, event_t evBM1Wait = EVENT_ID3,
                   bool preloadedKb0 = false)
    {
        static constexpr IsResetLoad3dConfig NO_RESET_LOAD3D = {false, false};
        bool localWaitB = false;
        bool& waitBRef = (needWaitBPtr != nullptr) ? *needWaitBPtr : localWaitB;
        const int32_t khI32 = static_cast<int32_t>(d.kh);
        const int32_t mChunkMax = MinI32(mTotal, (64 / khI32) * 16);
        const int32_t khFracB = khI32 * static_cast<int32_t>(FRAC_B);
        const int32_t nbStepB = nbToKb * khFracB;
        const uint32_t mTotal16 = static_cast<uint32_t>(mTotal) * 16U;
        l3p.l1H = static_cast<uint16_t>(curB);
        l3p.l1W = static_cast<uint16_t>(validInRows);
        l3p.channelSize = static_cast<uint16_t>(C0);
        l3p.kExtension = static_cast<uint16_t>(khI32 * C0);
        l3p.kStartPt = 0;
        l3p.padList[0] = padTop;
        l3p.padList[1] = padRight;
        MmadParams mpInit{}, mpAcc{};
        mpInit.n = 16;
        mpInit.k = static_cast<uint16_t>(khI32 * C0);
        mpInit.cmatrixInitVal = !d.hasBias;
        mpInit.cmatrixSource = d.hasBias;
        mpAcc.n = 16;
        mpAcc.k = static_cast<uint16_t>(khI32 * C0);
        mpAcc.cmatrixInitVal = false;
        mpAcc.cmatrixSource = false;
        const uint64_t l1KbStep = static_cast<uint64_t>(c0Stride) * static_cast<uint64_t>(C0);
        const event_t evAM0 = evAM_M1[0], evAM1 = evAM_M1[1];
        const event_t evA1M0 = evAM1_M[0], evA1M1 = evAM1_M[1];
        const int32_t kbLo = MaxI32(0, relMin);
        const int32_t kbHi = MinI32(wC1 - 1, (owC1 - 1) * nbToKb + relMax);
        const bool denseActive = ((relMax - relMin + 1) >= nbToKb);
        if (mTotal <= mChunkMax && denseActive && kbLo <= kbHi) {
            const uint16_t mU16 = static_cast<uint16_t>(mTotal);
            const uint16_t kU16 = static_cast<uint16_t>(khI32 * C0);
            __ca__ T* const l0aPtr0 = reinterpret_cast<__ca__ T*>(l0a0.GetPhyAddr());
            __ca__ T* const l0aPtr1 = reinterpret_cast<__ca__ T*>(l0a1.GetPhyAddr());
            __cb__ T* const l0bPtr = reinterpret_cast<__cb__ T*>(l0b.GetPhyAddr());
            __cc__ float* const l0cPtr = reinterpret_cast<__cc__ float*>(l0cCur.GetPhyAddr());
            const uint64_t btAddr = static_cast<uint64_t>(bt.GetPhyAddr());
            const bool hasBias = d.hasBias;
            l3p.mExtension = mU16;
            l3p.mStartPt = 0;
            if constexpr (sizeof(T) == 4) {
                if (fp32N32Mode != 0U) {
                    if (fp32N32Mode == 1U) {
                        if (useUF)
                            EmitFp32Sym4PhasedMmad<true>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr,
                                                         btAddr, mU16, kU16, mTotal16, l1KbStep, wC1, owC1, khFracB,
                                                         l3p, resetFmat, waitBRef, evBM1Wait, l0aSlot, preloadedKb0);
                        else
                            EmitFp32Sym4PhasedMmad<false>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr,
                                                          btAddr, mU16, kU16, mTotal16, l1KbStep, wC1, owC1, khFracB,
                                                          l3p, resetFmat, waitBRef, evBM1Wait, l0aSlot, preloadedKb0);
                    } else if (fp32N32Mode == 2U) {
                        if (useUF)
                            EmitFp32S2K3PhasedMmad<true>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr,
                                                         btAddr, mU16, kU16, mTotal16, l1KbStep, wC1, owC1, khFracB,
                                                         l3p, resetFmat, waitBRef, evBM1Wait, l0aSlot, preloadedKb0);
                        else
                            EmitFp32S2K3PhasedMmad<false>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr,
                                                          btAddr, mU16, kU16, mTotal16, l1KbStep, wC1, owC1, khFracB,
                                                          l3p, resetFmat, waitBRef, evBM1Wait, l0aSlot, preloadedKb0);
                    } else {
                        EmitFp32S2K5PhasedMmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr,
                                               mU16, kU16, mTotal16, l1KbStep, wC1, owC1, khFracB, l3p, resetFmat,
                                               waitBRef, evBM1Wait, l0aSlot);
                    }
                    return;
                }
            }
            __cbuf__ T* const l1BasePtr = reinterpret_cast<__cbuf__ T*>(l1Cur.GetPhyAddr());
            const uint8_t sw = l3p.strideW, fw = l3p.filterW, dw = l3p.dilationFilterW;
            uint8_t curA = l0aSlot;
            WaitFlag<HardEvent::M_MTE1>(curA ? evAM1 : evAM0);
            if (resetFmat)
                LoadData(curA ? l0a1 : l0a0, l1Cur[static_cast<uint64_t>(kbLo) * l1KbStep], l3p);
            else
                Load3dElemFast(curA ? l0aPtr1 : l0aPtr0, l1BasePtr + static_cast<uint64_t>(kbLo) * l1KbStep, kU16, mU16,
                               sw, fw, dw);
            SetFlag<HardEvent::MTE1_M>(curA ? evA1M1 : evA1M0);
            for (int32_t kb = kbLo; kb <= kbHi; ++kb) {
                if (kb > kbLo)
                    PipeBarrier<PIPE_M>();
                const uint8_t nxtA = curA ^ 1U;
                if (kb < kbHi) {
                    WaitFlag<HardEvent::M_MTE1>(nxtA ? evAM1 : evAM0);
                    Load3dElemFast(nxtA ? l0aPtr1 : l0aPtr0, l1BasePtr + static_cast<uint64_t>(kb + 1) * l1KbStep, kU16,
                                   mU16, sw, fw, dw);
                    SetFlag<HardEvent::MTE1_M>(nxtA ? evA1M1 : evA1M0);
                }
                const int32_t numLo = kb - relMax;
                const int32_t numHi = kb - relMin;
                int32_t nbLo = 0, nbHi = -1;
                if (nbToKb == 1) {
                    nbLo = numLo > 0 ? numLo : 0;
                    nbHi = numHi;
                } else if (nbToKb == 2) {
                    nbLo = numLo > 0 ? ((numLo + 1) >> 1) : 0;
                    nbHi = numHi >= 0 ? (numHi >> 1) : -1;
                } else if (nbToKb == 4) {
                    nbLo = numLo > 0 ? ((numLo + 3) >> 2) : 0;
                    nbHi = numHi >= 0 ? (numHi >> 2) : -1;
                } else {
                    nbLo = numLo > 0 ? ((numLo + nbToKb - 1) / nbToKb) : 0;
                    nbHi = numHi >= 0 ? (numHi / nbToKb) : -1;
                }
                const int32_t nbFirst = MaxI32(0, nbLo);
                const int32_t nbLast = MinI32(owC1 - 1, nbHi);
                __ca__ T* const aPtr = curA ? l0aPtr1 : l0aPtr0;
                WaitFlag<HardEvent::MTE1_M>(curA ? evA1M1 : evA1M0);
                if (waitBRef) {
                    WaitFlag<HardEvent::MTE1_M>(evBM1Wait);
                    waitBRef = false;
                }
                int32_t kbBase = nbFirst * nbToKb + relMin;
                int32_t l0bOff = (kb - kbBase) * khFracB;
                uint32_t l0cOff = static_cast<uint32_t>(nbFirst) * mTotal16;
                for (int32_t nb = nbFirst; nb <= nbLast; ++nb) {
                    const int32_t kbFirstForNb = kbBase > 0 ? kbBase : 0;
                    if (kb == kbFirstForNb) {
                        if (hasBias)
                            mad(l0cPtr + l0cOff, aPtr, l0bPtr + static_cast<uint32_t>(l0bOff), btAddr, mU16, kU16, 16,
                                0, false, true, false);
                        else
                            mad(l0cPtr + l0cOff, aPtr, l0bPtr + static_cast<uint32_t>(l0bOff), mU16, kU16, 16, 0, false,
                                false, true);
                    } else {
                        mad(l0cPtr + l0cOff, aPtr, l0bPtr + static_cast<uint32_t>(l0bOff), mU16, kU16, 16, 0, false,
                            false, false);
                    }
                    kbBase += nbToKb;
                    l0bOff -= nbStepB;
                    l0cOff += mTotal16;
                }
                SetFlag<HardEvent::M_MTE1>(curA ? evAM1 : evAM0);
                curA = nxtA;
            }
            l0aSlot = curA;
            return;
        }
        bool firstL3 = true;
        for (int32_t kb = 0; kb < wC1; ++kb) {
            const int32_t numLo = kb - relMax;
            const int32_t numHi = kb - relMin;
            int32_t nbLo = 0, nbHi = -1;
            if (nbToKb == 1) {
                nbLo = numLo > 0 ? numLo : 0;
                nbHi = numHi;
            } else if (nbToKb == 2) {
                nbLo = numLo > 0 ? ((numLo + 1) >> 1) : 0;
                nbHi = numHi >= 0 ? (numHi >> 1) : -1;
            } else if (nbToKb == 4) {
                nbLo = numLo > 0 ? ((numLo + 3) >> 2) : 0;
                nbHi = numHi >= 0 ? (numHi >> 2) : -1;
            } else if (nbToKb == 8) {
                nbLo = numLo > 0 ? ((numLo + 7) >> 3) : 0;
                nbHi = numHi >= 0 ? (numHi >> 3) : -1;
            } else {
                nbLo = numLo > 0 ? ((numLo + nbToKb - 1) / nbToKb) : 0;
                nbHi = numHi >= 0 ? (numHi / nbToKb) : -1;
            }
            const int32_t nbFirst = MaxI32(0, nbLo);
            const int32_t nbLast = MinI32(owC1 - 1, nbHi);
            if (nbLast < nbFirst)
                continue;
            if (kb > 0)
                PipeBarrier<PIPE_M>();
            auto l1Sub = l1Cur[static_cast<uint64_t>(kb) * l1KbStep];
            for (int32_t mStart = 0; mStart < mTotal; mStart += mChunkMax) {
                const int32_t curM = MinI32(mChunkMax, mTotal - mStart);
                const uint8_t p = l0aSlot;
                auto l0aCur = (p == 0U) ? l0a0 : l0a1;
                WaitFlag<HardEvent::M_MTE1>(evAM_M1[p]);
                l3p.mExtension = static_cast<uint16_t>(curM);
                l3p.mStartPt = static_cast<uint16_t>(mStart);
                if (firstL3) {
                    LoadData(l0aCur, l1Sub, l3p);
                    firstL3 = false;
                } else {
                    LoadData<T, NO_RESET_LOAD3D>(l0aCur, l1Sub, l3p);
                }
                SetFlag<HardEvent::MTE1_M>(evAM1_M[p]);
                WaitFlag<HardEvent::MTE1_M>(evAM1_M[p]);
                if (waitBRef) {
                    WaitFlag<HardEvent::MTE1_M>(evBM1Wait);
                    waitBRef = false;
                }
                mpInit.m = static_cast<uint16_t>(curM);
                mpAcc.m = static_cast<uint16_t>(curM);
                int32_t kbBase = nbFirst * nbToKb + relMin;
                int32_t l0bOff = (kb - kbBase) * khFracB;
                uint32_t l0cOff = static_cast<uint32_t>(nbFirst * mTotal + mStart) * 16U;
                for (int32_t nb = nbFirst; nb <= nbLast; ++nb) {
                    const int32_t kbFirstForNb = kbBase > 0 ? kbBase : 0;
                    auto l0bSub = l0b[static_cast<uint32_t>(l0bOff)];
                    auto l0cDst = l0cCur[l0cOff];
                    if (kb == kbFirstForNb) {
                        if (d.hasBias) {
                            Mmad(l0cDst, l0aCur, l0bSub, bt, mpInit);
                        } else {
                            Mmad(l0cDst, l0aCur, l0bSub, mpInit);
                        }
                    } else {
                        Mmad(l0cDst, l0aCur, l0bSub, mpAcc);
                    }
                    kbBase += nbToKb;
                    l0bOff -= nbStepB;
                    l0cOff += mTotal16;
                }
                SetFlag<HardEvent::M_MTE1>(evAM_M1[p]);
                l0aSlot ^= 1U;
            }
        }
    }

    __aicore__ inline void LoadWaveDirectL1(LocalTensor<T>& l1Cur, int64_t c, int64_t nb, int64_t curB, int64_t ihFirst,
                                            int64_t validInRows, int64_t inPlane, event_t evWait, event_t evSet)
    {
        const int64_t c0Stride = curB * validInRows;
        WaitFlag<HardEvent::MTE1_MTE2>(evWait);
        Nd2NzParams np{};
        np.ndNum = 1;
        np.nValue = static_cast<uint16_t>(validInRows);
        np.dValue = static_cast<uint16_t>(d.w);
        np.srcNdMatrixStride = 0;
        np.srcDValue = static_cast<uint16_t>(d.w);
        np.dstNzC0Stride = static_cast<uint16_t>(c0Stride);
        np.dstNzNStride = 1;
        np.dstNzMatrixStride = 0;
        const int64_t baseOff = (nb * d.c + c) * inPlane + ihFirst * d.w;
        const int64_t batchStep = d.c * inPlane;
        const uint64_t l1BatchStep = static_cast<uint64_t>(validInRows) * static_cast<uint64_t>(C0);
        for (int64_t b = 0; b < curB; ++b) {
            DataCopy(l1Cur[static_cast<uint64_t>(b) * l1BatchStep], xGm[baseOff + b * batchStep], np);
        }
        SetFlag<HardEvent::MTE2_MTE1>(evSet);
    }

    struct WaveDesc {
        int64_t ci, sub, subEnd, bg, rgg, rg, rgEnd, wb, nStart, nEnd, bWaves;
        bool valid;
    };

    __aicore__ inline void AdvanceWave(WaveDesc& wDesc, int64_t batchChunk, int64_t bWave, int64_t rowGroups,
                                       int64_t rgChunk, int64_t rgGroups, int64_t numChCore, int64_t subPerCh,
                                       int64_t lastSubEnd) const
    {
        ++wDesc.wb;
        if (wDesc.wb < wDesc.bWaves)
            return;
        wDesc.wb = 0;
        ++wDesc.rg;
        if (wDesc.rg < wDesc.rgEnd)
            return;
        ++wDesc.sub;
        if (wDesc.sub < wDesc.subEnd) {
            ++wDesc.rgg;
            if (wDesc.rgg == rgGroups) {
                wDesc.rgg = 0;
                ++wDesc.bg;
                wDesc.nStart = wDesc.bg * batchChunk;
                wDesc.nEnd = MinI64(d.n, wDesc.nStart + batchChunk);
                wDesc.bWaves = (wDesc.nEnd - wDesc.nStart + bWave - 1) / bWave;
            }
            wDesc.rg = wDesc.rgg * rgChunk;
            wDesc.rgEnd = MinI64(rowGroups, wDesc.rg + rgChunk);
            return;
        }
        ++wDesc.ci;
        if (wDesc.ci == numChCore) {
            wDesc.valid = false;
            return;
        }
        wDesc.sub = 0;
        wDesc.subEnd = (wDesc.ci == numChCore - 1) ? lastSubEnd : subPerCh;
        wDesc.bg = 0;
        wDesc.rgg = 0;
        wDesc.nStart = 0;
        wDesc.nEnd = MinI64(d.n, batchChunk);
        wDesc.bWaves = (wDesc.nEnd - wDesc.nStart + bWave - 1) / bWave;
        wDesc.rg = 0;
        wDesc.rgEnd = MinI64(rowGroups, rgChunk);
    }

    struct UniformAicCtx {
        bool dblW, stagedX, bulkL1W;
        uint8_t fp32N32Mode;
        uint16_t wBlockLen;
        int32_t wC1I32, owC1I32, relMinI32, relMaxI32, nbToKb;
        uint64_t totalWaves, wMatElemsArg;
        int64_t cFirst, numChCore, firstSubStart, lastSubEnd, batchGroups, batchChunk, bWave;
        LoadData2DParams l2p;
        LocalTensor<T> l1In0, l1In1, l1W0, l1W1, l0a0, l0a1, l0b0, l0b1;
        LocalTensor<float> l1Bias0, l1Bias1, l0c0, l0c1, bt0, bt1;
        GlobalTensor<T> wsW0, wsW1, wsX0, wsX1;
        GlobalTensor<float> wsBias0, wsBias1;
    };

    // Zero-scalar-overhead uniform fast path (noinline + 单指针 ctx 消除 48 参数 AIC 栈溢出风险 + 静态 EVENT_ID；移除大对齐防 32KB Set-0 I-Cache 冲突)
    // Supports both aligned-W direct Nd2Nz (stagedX=false), stagedX=true (1:2), and 3-wave bulk wsW/bulkL1W (Bulk3Wave=true, 1:1!)
    template <int32_t BiasMode, bool SingleM, bool Bulk3Wave = false>
    __aicore__ __attribute__((noinline)) void RunFastUniformAic(UniformAicCtx& u)
    {
        const bool hasBias = (BiasMode < 0) ? (d.hasBias != 0) : (BiasMode != 0);
        const bool dblW = u.dblW;
        const bool stagedX = u.stagedX;
        const bool bulkL1W = u.bulkL1W;
        const uint16_t wBlockLen = u.wBlockLen;
        const int32_t wC1I32 = u.wC1I32;
        const int32_t owC1I32 = u.owC1I32;
        const int32_t relMinI32 = u.relMinI32;
        const int32_t relMaxI32 = u.relMaxI32;
        const int32_t nbToKb = u.nbToKb;
        const uint64_t totalWaves = u.totalWaves;
        const uint64_t wMatElemsArg = u.wMatElemsArg;
        const int64_t cFirst = u.cFirst;
        const int64_t numChCore = u.numChCore;
        const int64_t firstSubStart = u.firstSubStart;
        const int64_t lastSubEnd = u.lastSubEnd;
        const int64_t batchGroups = u.batchGroups;
        const int64_t batchChunk = u.batchChunk;
        const int64_t bWave = u.bWave;
        const LoadData2DParams& l2p = u.l2p;
        LocalTensor<T>& l1In0 = u.l1In0;
        LocalTensor<T>& l1In1 = u.l1In1;
        LocalTensor<T>& l1W0 = u.l1W0;
        LocalTensor<T>& l1W1 = u.l1W1;
        LocalTensor<float>& l1Bias0 = u.l1Bias0;
        LocalTensor<float>& l1Bias1 = u.l1Bias1;
        LocalTensor<T>& l0a0 = u.l0a0;
        LocalTensor<T>& l0a1 = u.l0a1;
        LocalTensor<T>& l0b0 = u.l0b0;
        LocalTensor<T>& l0b1 = u.l0b1;
        LocalTensor<float>& l0c0 = u.l0c0;
        LocalTensor<float>& l0c1 = u.l0c1;
        LocalTensor<float>& bt0 = u.bt0;
        LocalTensor<float>& bt1 = u.bt1;
        GlobalTensor<T>& wsW0 = u.wsW0;
        GlobalTensor<T>& wsW1 = u.wsW1;
        GlobalTensor<float>& wsBias0 = u.wsBias0;
        GlobalTensor<float>& wsBias1 = u.wsBias1;
        GlobalTensor<T>& wsX0 = u.wsX0;
        GlobalTensor<T>& wsX1 = u.wsX1;
        static constexpr IsResetLoad3dConfig NO_RESET_LOAD3D = {false, false};
        const int64_t inPlane = d.h * d.w;
        const int64_t outPlane = d.oh * d.ow;
        const int64_t xBatchStep = d.c * inPlane;
        const int64_t yBatchStep = d.c * outPlane;
        const int64_t ohPad = ((d.oh + 15) / 16) * 16;
        int64_t ihFirst = 0, validInRows = 0;
        uint8_t padTop = 0, padBot = 0;
        ComputeInputWindow(0, d.oh, ihFirst, validInRows, padTop, padBot);
        const uint8_t padRight = static_cast<uint8_t>(padBot + (ohPad - d.oh) * d.stride);
        const int64_t ihRowOff = ihFirst * d.w;
        const int32_t khI32 = static_cast<int32_t>(d.kh);
        const int32_t curBI32 = static_cast<int32_t>(bWave);
        const int32_t c0Stride = curBI32 * static_cast<int32_t>(validInRows);
        const int32_t mTotal = curBI32 * static_cast<int32_t>(ohPad);
        const int32_t mChunkMax = MinI32(mTotal, (64 / khI32) * 16);
        const int32_t khFracB = khI32 * static_cast<int32_t>(FRAC_B);
        const int32_t nbStepB = nbToKb * khFracB;
        const uint32_t mTotal16 = static_cast<uint32_t>(mTotal) * 16U;
        const uint64_t l1KbStep = static_cast<uint64_t>(c0Stride) * static_cast<uint64_t>(C0);
        const uint64_t l1BatchStep = static_cast<uint64_t>(validInRows) * static_cast<uint64_t>(C0);
        const uint32_t l0cBatchStep = static_cast<uint32_t>(ohPad * 16);
        __ca__ T* const l0aPtr0 = reinterpret_cast<__ca__ T*>(l0a0.GetPhyAddr());
        __ca__ T* const l0aPtr1 = reinterpret_cast<__ca__ T*>(l0a1.GetPhyAddr());
        __cb__ T* const l0bPtr0 = reinterpret_cast<__cb__ T*>(l0b0.GetPhyAddr());
        __cb__ T* const l0bPtr1 = reinterpret_cast<__cb__ T*>(l0b1.GetPhyAddr());
        __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
        __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
        const uint64_t btAddr0 = static_cast<uint64_t>(bt0.GetPhyAddr());
        const uint64_t btAddr1 = static_cast<uint64_t>(bt1.GetPhyAddr());
        const uint16_t kValU16 = static_cast<uint16_t>(khI32 * C0);
        const uint16_t mTotalU16 = static_cast<uint16_t>(mTotal);
        const bool denseActive = ((relMaxI32 - relMinI32 + 1) >= nbToKb);
        const int32_t kbLoBound = MaxI32(0, relMinI32);
        const int32_t kbHiBound = MinI32(wC1I32 - 1, (owC1I32 - 1) * nbToKb + relMaxI32);
#define COMPUTE_KB_NB_RANGE(KB_, OUT_NF_, OUT_NL_)                                                                     \
    do {                                                                                                               \
        const int32_t nLo_ = (KB_) - relMaxI32;                                                                        \
        const int32_t nHi_ = (KB_) - relMinI32;                                                                        \
        int32_t lo_ = 0, hi_ = -1;                                                                                     \
        if (nbToKb == 1) {                                                                                             \
            lo_ = (nLo_ > 0) ? nLo_ : 0;                                                                               \
            hi_ = (nHi_ >= 0) ? nHi_ : -1;                                                                             \
        } else if (nbToKb == 2) {                                                                                      \
            lo_ = (nLo_ > 0) ? ((nLo_ + 1) >> 1) : 0;                                                                  \
            hi_ = (nHi_ >= 0) ? (nHi_ >> 1) : -1;                                                                      \
        } else if (nbToKb == 4) {                                                                                      \
            lo_ = (nLo_ > 0) ? ((nLo_ + 3) >> 2) : 0;                                                                  \
            hi_ = (nHi_ >= 0) ? (nHi_ >> 2) : -1;                                                                      \
        } else {                                                                                                       \
            lo_ = (nLo_ > 0) ? ((nLo_ + nbToKb - 1) / nbToKb) : 0;                                                     \
            hi_ = (nHi_ >= 0) ? (nHi_ / nbToKb) : -1;                                                                  \
        }                                                                                                              \
        (OUT_NF_) = (lo_ > 0) ? lo_ : 0;                                                                               \
        (OUT_NL_) = (hi_ < owC1I32 - 1) ? hi_ : (owC1I32 - 1);                                                         \
    } while (0)
#define FIND_NEXT_ACTIVE_KB(START_KB_, OUT_KB_, OUT_NF_, OUT_NL_)                                                      \
    do {                                                                                                               \
        (OUT_KB_) = -1;                                                                                                \
        (OUT_NF_) = 0;                                                                                                 \
        (OUT_NL_) = -1;                                                                                                \
        if (denseActive) {                                                                                             \
            const int32_t k_ = ((START_KB_) < kbLoBound) ? kbLoBound : (START_KB_);                                    \
            if (k_ <= kbHiBound) {                                                                                     \
                COMPUTE_KB_NB_RANGE(k_, (OUT_NF_), (OUT_NL_));                                                         \
                (OUT_KB_) = k_;                                                                                        \
            }                                                                                                          \
        } else {                                                                                                       \
            for (int32_t k_ = (START_KB_); k_ <= kbHiBound; ++k_) {                                                    \
                int32_t nf_ = 0, nl_ = -1;                                                                             \
                COMPUTE_KB_NB_RANGE(k_, nf_, nl_);                                                                     \
                if (nl_ >= nf_) {                                                                                      \
                    (OUT_KB_) = k_;                                                                                    \
                    (OUT_NF_) = nf_;                                                                                   \
                    (OUT_NL_) = nl_;                                                                                   \
                    break;                                                                                             \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)
        int32_t firstActiveKb = -1, firstNf = 0, firstNl = -1;
        FIND_NEXT_ACTIVE_KB(0, firstActiveKb, firstNf, firstNl);
        Nd2NzParams np{};
        np.ndNum = 1;
        np.nValue = static_cast<uint16_t>(validInRows);
        np.dValue = static_cast<uint16_t>(d.w);
        np.srcDValue = static_cast<uint16_t>(d.w);
        np.dstNzC0Stride = static_cast<uint16_t>(c0Stride);
        np.dstNzNStride = 1;
        LoadData3DParamsV2<T> l3p{};
        l3p.l1H = static_cast<uint16_t>(curBI32);
        l3p.l1W = static_cast<uint16_t>(validInRows);
        l3p.channelSize = static_cast<uint16_t>(C0);
        l3p.kExtension = static_cast<uint16_t>(khI32 * C0);
        l3p.kStartPt = 0;
        l3p.strideH = 1;
        l3p.strideW = static_cast<uint8_t>(d.stride);
        l3p.filterH = 1;
        l3p.filterW = static_cast<uint8_t>(d.kh);
        l3p.dilationFilterH = 1;
        l3p.dilationFilterW = static_cast<uint8_t>(d.dilation);
        l3p.padList[0] = padTop;
        l3p.padList[1] = padRight;
        l3p.padList[2] = 0;
        l3p.padList[3] = 0;
        l3p.enTranspose = false;
        l3p.enSmallK = false;
        l3p.padValue = static_cast<T>(0);
        if constexpr (SingleM) {
            l3p.mExtension = static_cast<uint16_t>(mTotal);
            l3p.mStartPt = 0;
        }
        MmadParams mpInit{}, mpAcc{};
        mpInit.n = 16;
        mpInit.k = kValU16;
        mpInit.cmatrixInitVal = !hasBias;
        mpInit.cmatrixSource = hasBias;
        mpAcc.n = 16;
        mpAcc.k = kValU16;
        mpAcc.cmatrixInitVal = false;
        mpAcc.cmatrixSource = false;
        if constexpr (SingleM) {
            mpInit.m = mTotalU16;
            mpAcc.m = mTotalU16;
        }
        const uint8_t fp32N32Mode = (sizeof(T) == 4) ? u.fp32N32Mode : 0U;
        const bool useUF =
            (sizeof(T) == 4) && SingleM && (fp32N32Mode == 1U) && ((d.oh & 15) == 0) && ((d.ow & 15) == 0);
        const bool fusedFixNd = (!useUF) && (bWave > 1 && yBatchStep <= DwLimit::kMaxField16);
        FixpipeParamsV220 fp{};
        fp.nSize = static_cast<uint16_t>(d.ow);
        fp.mSize = static_cast<uint16_t>(d.oh);
        fp.srcStride = static_cast<uint16_t>(mTotal);
        fp.dstStride = static_cast<uint32_t>(d.ow);
        if constexpr (sizeof(T) == 2) {
            fp.quantPre = QuantMode_t::F322F16;
        } else {
            fp.quantPre = QuantMode_t::NoQuant;
        }
        fp.ndNum = fusedFixNd ? static_cast<uint16_t>(bWave) : 1;
        fp.srcNdStride = fusedFixNd ? static_cast<uint16_t>(ohPad >> 4) : 0;
        fp.dstNdStride = fusedFixNd ? static_cast<uint16_t>(yBatchStep) : 0;
        fp.reluEn = false;
        fp.unitFlag = useUF ? 3U : 0U;
        fp.isChannelSplit = false;
        const int64_t bWavesPerBg = batchChunk / bWave;
        int64_t ci = 0;
        int64_t bg = firstSubStart;
        int64_t bgEnd = (numChCore == 1) ? lastSubEnd : batchGroups;
        int64_t wb = 0;
        const DataCopyParams xL1CopyP{1U, static_cast<uint16_t>(wC1I32 * c0Stride), 0U, 0U};
        // Prologue: when !stagedX, prefetch wave-0 xGm BEFORE CrossCoreWaitFlag(0) to overlap MTE2 with AIV
        if (!stagedX) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            const int64_t nb0 = bg * batchChunk;
            const int64_t xBase0 = (nb0 * d.c + cFirst) * inPlane + ihRowOff;
            for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                DataCopy(l1In0[static_cast<uint64_t>(bIdx) * l1BatchStep], xGm[xBase0 + bIdx * xBatchStep], np);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        DataCopy(l1W0, wsW0, DataCopyParams{1, wBlockLen, 0, 0});
        if (hasBias)
            DataCopy(l1Bias0, wsBias0, DataCopyParams{1, 2, 0, 0});
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        if constexpr (!Bulk3Wave) {
            if (2 < numChCore)
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(4);
        }
        // 在 MTE2 等待 AIV 首波权重期间，空闲 MTE1 提前完成首波 FMAT 初始化与 kb=0 装入 L0A0
        bool preloadedL0a0 = false;
        if constexpr (sizeof(T) == 4 && SingleM) {
            if (!stagedX && (fp32N32Mode == 1U || fp32N32Mode == 2U)) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                LoadData(l0a0, l1In0, l3p);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                preloadedL0a0 = true;
            }
        }
        if (stagedX) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
            DataCopy(l1In0, wsX0, xL1CopyP);
            if (2ULL < totalWaves)
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(6);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        if constexpr (sizeof(T) == 4) {
            if (fp32N32Mode != 0U) {
                LoadFp32N32L0B(fp32N32Mode, l0b0, l1W0, l2p, static_cast<int32_t>(d.kh));
                if (hasBias)
                    LoadFp32Bias32(bt0, l1Bias0);
            } else {
                LoadData(l0b0, l1W0, l2p);
                if (hasBias)
                    DataCopy(bt0, l1Bias0, DataCopyParams{1, 1, 0, 0});
            }
        } else {
            LoadData(l0b0, l1W0, l2p);
            if (hasBias)
                DataCopy(bt0, l1Bias0, DataCopyParams{1, 1, 0, 0});
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
        bool needWaitB = true;
        uint8_t l0aSlot = 0U;
        uint64_t gWave = 0ULL;
        while (ci < numChCore) {
            const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
            const uint8_t ws = dblW ? static_cast<uint8_t>(ci & 1) : 0U;
            int64_t nCi = ci, nBg = bg, nBgEnd = bgEnd, nWb = wb + 1;
            if (nWb == bWavesPerBg) {
                nWb = 0;
                ++nBg;
                if (nBg == nBgEnd) {
                    ++nCi;
                    nBg = 0;
                    nBgEnd = (nCi == numChCore - 1) ? lastSubEnd : batchGroups;
                }
            }
            const bool hasNext = (nCi < numChCore);
            const bool chChanging = (!hasNext || nCi != ci);
            if (hasNext) {
                const uint8_t nbs = bs ^ 1U;
                auto l1Nxt = (nbs == 0U) ? l1In0 : l1In1;
                if (stagedX && chChanging && dblW) {
                    const uint8_t nSlot = static_cast<uint8_t>(nCi & 1);
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nSlot));
                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, nSlot != 0U, EVENT_ID2, EVENT_ID3);
                    DataCopy(nSlot == 0U ? l1W0 : l1W1, nSlot == 0U ? wsW0 : wsW1, DataCopyParams{1, wBlockLen, 0, 0});
                    if (hasBias) {
                        DataCopy(nSlot == 0U ? l1Bias0 : l1Bias1, nSlot == 0U ? wsBias0 : wsBias1,
                                 DataCopyParams{1, 2, 0, 0});
                    }
                    DW_SET_EV2(HardEvent::MTE2_MTE1, nSlot != 0U, EVENT_ID2, EVENT_ID3);
                    if (nCi + 2 < numChCore) {
                        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(4U + nSlot));
                    }
                }
                DW_WAIT_EV2(HardEvent::MTE1_MTE2, nbs != 0U, EVENT_ID0, EVENT_ID1);
                if (stagedX) {
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(2U + nbs));
                    DataCopy(l1Nxt, nbs == 0U ? wsX0 : wsX1, xL1CopyP);
                    if (gWave + 3ULL < totalWaves) {
                        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(6U + nbs));
                    }
                } else {
                    const int64_t nNb = nBg * batchChunk + nWb * bWave;
                    const int64_t xBaseN = (nNb * d.c + (cFirst + nCi)) * inPlane + ihRowOff;
                    for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                        DataCopy(l1Nxt[static_cast<uint64_t>(bIdx) * l1BatchStep], xGm[xBaseN + bIdx * xBatchStep], np);
                    }
                }
                DW_SET_EV2(HardEvent::MTE2_MTE1, nbs != 0U, EVENT_ID0, EVENT_ID1);
                if (!stagedX && chChanging && dblW) {
                    const uint8_t nSlot = static_cast<uint8_t>(nCi & 1);
                    if constexpr (Bulk3Wave) {
                        const int64_t c2W = MinI64(numChCore, 4);
                        if (bulkL1W) {
                            if (nCi == 1) {
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                                const uint16_t cnt1 = static_cast<uint16_t>(c2W - 1);
                                DataCopy(l1W0[wMatElemsArg], wsW0[wMatElemsArg],
                                         DataCopyParams{1, static_cast<uint16_t>(cnt1 * wBlockLen), 0, 0});
                                if (hasBias) {
                                    DataCopy(l1Bias0[16], wsBias0[16],
                                             DataCopyParams{1, static_cast<uint16_t>(cnt1 * 2U), 0, 0});
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            } else if (nCi == 4) {
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                const uint16_t cnt2 = static_cast<uint16_t>(numChCore - 4);
                                DataCopy(l1W0[4ULL * wMatElemsArg], wsW0[4ULL * wMatElemsArg],
                                         DataCopyParams{1, static_cast<uint16_t>(cnt2 * wBlockLen), 0, 0});
                                if (hasBias) {
                                    DataCopy(l1Bias0[64], wsBias0[64],
                                             DataCopyParams{1, static_cast<uint16_t>(cnt2 * 2U), 0, 0});
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            }
                        } else {
                            if (nCi == 1)
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                            else if (nCi == 4)
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                            DW_WAIT_EV2(HardEvent::MTE1_MTE2, nSlot != 0U, EVENT_ID2, EVENT_ID3);
                            DataCopy(nSlot == 0U ? l1W0 : l1W1, wsW0[static_cast<uint64_t>(nCi) * wMatElemsArg],
                                     DataCopyParams{1, wBlockLen, 0, 0});
                            if (hasBias) {
                                DataCopy(nSlot == 0U ? l1Bias0 : l1Bias1, wsBias0[static_cast<uint64_t>(nCi) * 16ULL],
                                         DataCopyParams{1, 2, 0, 0});
                            }
                            DW_SET_EV2(HardEvent::MTE2_MTE1, nSlot != 0U, EVENT_ID2, EVENT_ID3);
                        }
                    } else {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nSlot));
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, nSlot != 0U, EVENT_ID2, EVENT_ID3);
                        DataCopy(nSlot == 0U ? l1W0 : l1W1, nSlot == 0U ? wsW0 : wsW1,
                                 DataCopyParams{1, wBlockLen, 0, 0});
                        if (hasBias) {
                            DataCopy(nSlot == 0U ? l1Bias0 : l1Bias1, nSlot == 0U ? wsBias0 : wsBias1,
                                     DataCopyParams{1, 2, 0, 0});
                        }
                        DW_SET_EV2(HardEvent::MTE2_MTE1, nSlot != 0U, EVENT_ID2, EVENT_ID3);
                        if (nCi + 2 < numChCore) {
                            CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(4U + nSlot));
                        }
                    }
                }
            }
            auto l1Cur = (bs == 0U) ? l1In0 : l1In1;
            auto l0cCur = (bs == 0U) ? l0c0 : l0c1;
            auto l0bCur = (ws == 0U) ? l0b0 : l0b1;
            auto btCur = (ws == 0U) ? bt0 : bt1;
            __cb__ T* const l0bPtrCur = (ws == 0U) ? l0bPtr0 : l0bPtr1;
            __cc__ float* const l0cPtrCur = (bs == 0U) ? l0cPtr0 : l0cPtr1;
            const uint64_t btAddrCur = (ws == 0U) ? btAddr0 : btAddr1;
            const event_t evBM1Cur = (ws == 0U) ? EVENT_ID3 : EVENT_ID4;
            const bool resetFmat = (gWave == 0ULL);
            if (!preloadedL0a0) {
                DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
            }
            if (!useUF) {
                DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
            }
            if constexpr (SingleM) {
                bool sym4Done = false;
                if constexpr (sizeof(T) == 4) {
                    if (fp32N32Mode == 1U) {
                        if (useUF) {
                            EmitFp32Sym4PhasedMmad<true>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtrCur,
                                                         l0cPtrCur, btAddrCur, mTotalU16, kValU16, mTotal16, l1KbStep,
                                                         wC1I32, owC1I32, khFracB, l3p, resetFmat, needWaitB, evBM1Cur,
                                                         l0aSlot, preloadedL0a0);
                        } else {
                            EmitFp32Sym4PhasedMmad<false>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtrCur,
                                                          l0cPtrCur, btAddrCur, mTotalU16, kValU16, mTotal16, l1KbStep,
                                                          wC1I32, owC1I32, khFracB, l3p, resetFmat, needWaitB, evBM1Cur,
                                                          l0aSlot, preloadedL0a0);
                        }
                        preloadedL0a0 = false;
                        sym4Done = true;
                    } else if (fp32N32Mode == 2U) {
                        if (useUF) {
                            EmitFp32S2K3PhasedMmad<true>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtrCur,
                                                         l0cPtrCur, btAddrCur, mTotalU16, kValU16, mTotal16, l1KbStep,
                                                         wC1I32, owC1I32, khFracB, l3p, resetFmat, needWaitB, evBM1Cur,
                                                         l0aSlot, preloadedL0a0);
                        } else {
                            EmitFp32S2K3PhasedMmad<false>(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtrCur,
                                                          l0cPtrCur, btAddrCur, mTotalU16, kValU16, mTotal16, l1KbStep,
                                                          wC1I32, owC1I32, khFracB, l3p, resetFmat, needWaitB, evBM1Cur,
                                                          l0aSlot, preloadedL0a0);
                        }
                        preloadedL0a0 = false;
                        sym4Done = true;
                    } else if (fp32N32Mode == 3U) {
                        EmitFp32S2K5PhasedMmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtrCur, l0cPtrCur,
                                               btAddrCur, mTotalU16, kValU16, mTotal16, l1KbStep, wC1I32, owC1I32,
                                               khFracB, l3p, resetFmat, needWaitB, evBM1Cur, l0aSlot);
                        sym4Done = true;
                    }
                }
                if (!sym4Done && firstActiveKb >= 0) {
                    __cbuf__ T* const l1BasePtr = reinterpret_cast<__cbuf__ T*>(l1Cur.GetPhyAddr());
                    const uint8_t sw = l3p.strideW, fw = l3p.filterW, dw = l3p.dilationFilterW;
                    uint8_t curA = l0aSlot;
                    int32_t curKb = firstActiveKb, curNf = firstNf, curNl = firstNl;
                    DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                    if (resetFmat)
                        LoadData(curA ? l0a1 : l0a0, l1Cur[static_cast<uint64_t>(curKb) * l1KbStep], l3p);
                    else
                        Load3dElemFast(curA ? l0aPtr1 : l0aPtr0, l1BasePtr + static_cast<uint64_t>(curKb) * l1KbStep,
                                       kValU16, mTotalU16, sw, fw, dw);
                    DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                    bool firstStep = true;
                    while (curKb >= 0) {
                        if (!firstStep)
                            PipeBarrier<PIPE_M>();
                        firstStep = false;
                        int32_t nxtKb = -1, nxtNf = 0, nxtNl = -1;
                        FIND_NEXT_ACTIVE_KB(curKb + 1, nxtKb, nxtNf, nxtNl);
                        const uint8_t nxtA = curA ^ 1U;
                        if (nxtKb >= 0) {
                            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                            Load3dElemFast(nxtA ? l0aPtr1 : l0aPtr0,
                                           l1BasePtr + static_cast<uint64_t>(nxtKb) * l1KbStep, kValU16, mTotalU16, sw,
                                           fw, dw);
                            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        }
                        DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                        if (needWaitB) {
                            DW_WAIT_EV2(HardEvent::MTE1_M, ws != 0U, EVENT_ID3, EVENT_ID4);
                            needWaitB = false;
                        }
                        int32_t kbBase = curNf * nbToKb + relMinI32;
                        int32_t l0bOff = (curKb - kbBase) * khFracB;
                        uint32_t l0cOff = static_cast<uint32_t>(curNf) * mTotal16;
                        __ca__ T* const aPtr = curA ? l0aPtr1 : l0aPtr0;
                        for (int32_t nb = curNf; nb <= curNl; ++nb) {
                            const int32_t kbFirstForNb = kbBase > 0 ? kbBase : 0;
                            if (curKb == kbFirstForNb) {
                                if (hasBias) {
                                    mad(l0cPtrCur + l0cOff, aPtr, l0bPtrCur + static_cast<uint32_t>(l0bOff), btAddrCur,
                                        mTotalU16, kValU16, 16, 0, false, true, false);
                                } else {
                                    mad(l0cPtrCur + l0cOff, aPtr, l0bPtrCur + static_cast<uint32_t>(l0bOff), mTotalU16,
                                        kValU16, 16, 0, false, false, true);
                                }
                            } else {
                                mad(l0cPtrCur + l0cOff, aPtr, l0bPtrCur + static_cast<uint32_t>(l0bOff), mTotalU16,
                                    kValU16, 16, 0, false, false, false);
                            }
                            kbBase += nbToKb;
                            l0bOff -= nbStepB;
                            l0cOff += mTotal16;
                        }
                        DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                        curA = nxtA;
                        curKb = nxtKb;
                        curNf = nxtNf;
                        curNl = nxtNl;
                    }
                    l0aSlot = curA;
                }
            } else if (firstActiveKb >= 0) {
                // SingleM=false 分块路径（K=7/9 等高 K 形态每槽接近 32KB 满载，按块严格串行避免硬件 L0A Bank 读写冲突）
                bool firstL3 = true;
                bool firstKbDone = false;
                int32_t kb = firstActiveKb, nbFirst = firstNf, nbLast = firstNl;
                while (kb >= 0) {
                    if (firstKbDone)
                        PipeBarrier<PIPE_M>();
                    firstKbDone = true;
                    auto l1Sub = l1Cur[static_cast<uint64_t>(kb) * l1KbStep];
                    for (int32_t mStart = 0; mStart < mTotal; mStart += mChunkMax) {
                        const int32_t curM = MinI32(mChunkMax, mTotal - mStart);
                        const uint8_t p = l0aSlot;
                        DW_WAIT_EV2(HardEvent::M_MTE1, p != 0U, EVENT_ID0, EVENT_ID1);
                        l3p.mExtension = static_cast<uint16_t>(curM);
                        l3p.mStartPt = static_cast<uint16_t>(mStart);
                        if (firstL3) {
                            LoadData(p ? l0a1 : l0a0, l1Sub, l3p);
                            firstL3 = false;
                        } else {
                            LoadData<T, NO_RESET_LOAD3D>(p ? l0a1 : l0a0, l1Sub, l3p);
                        }
                        DW_SET_EV2(HardEvent::MTE1_M, p != 0U, EVENT_ID0, EVENT_ID1);
                        DW_WAIT_EV2(HardEvent::MTE1_M, p != 0U, EVENT_ID0, EVENT_ID1);
                        if (needWaitB) {
                            DW_WAIT_EV2(HardEvent::MTE1_M, ws != 0U, EVENT_ID3, EVENT_ID4);
                            needWaitB = false;
                        }
                        const uint16_t curMU16 = static_cast<uint16_t>(curM);
                        __ca__ T* const aPtr = p ? l0aPtr1 : l0aPtr0;
                        int32_t kbBase = nbFirst * nbToKb + relMinI32;
                        int32_t l0bOff = (kb - kbBase) * khFracB;
                        uint32_t l0cOff = static_cast<uint32_t>(nbFirst * mTotal + mStart) * 16U;
                        for (int32_t nb = nbFirst; nb <= nbLast; ++nb) {
                            const int32_t kbFirstForNb = kbBase > 0 ? kbBase : 0;
                            if (kb == kbFirstForNb) {
                                if (hasBias) {
                                    mad(l0cPtrCur + l0cOff, aPtr, l0bPtrCur + static_cast<uint32_t>(l0bOff), btAddrCur,
                                        curMU16, kValU16, 16, 0, false, true, false);
                                } else {
                                    mad(l0cPtrCur + l0cOff, aPtr, l0bPtrCur + static_cast<uint32_t>(l0bOff), curMU16,
                                        kValU16, 16, 0, false, false, true);
                                }
                            } else {
                                mad(l0cPtrCur + l0cOff, aPtr, l0bPtrCur + static_cast<uint32_t>(l0bOff), curMU16,
                                    kValU16, 16, 0, false, false, false);
                            }
                            kbBase += nbToKb;
                            l0bOff -= nbStepB;
                            l0cOff += mTotal16;
                        }
                        DW_SET_EV2(HardEvent::M_MTE1, p != 0U, EVENT_ID0, EVENT_ID1);
                        l0aSlot ^= 1U;
                    }
                    int32_t nextKb = -1, nextNf = 0, nextNl = -1;
                    FIND_NEXT_ACTIVE_KB(kb + 1, nextKb, nextNf, nextNl);
                    kb = nextKb;
                    nbFirst = nextNf;
                    nbLast = nextNl;
                }
            }
            if (needWaitB) {
                DW_WAIT_EV2(HardEvent::MTE1_M, ws != 0U, EVENT_ID3, EVENT_ID4);
                needWaitB = false;
            }
#undef FIND_NEXT_ACTIVE_KB
#undef COMPUTE_KB_NB_RANGE
            DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
            if (chChanging) {
                DW_SET_EV2(HardEvent::M_MTE1, ws != 0U, EVENT_ID3, EVENT_ID4);
            }
            if (!useUF) {
                DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
            }
            const int64_t nbCur = bg * batchChunk + wb * bWave;
            const int64_t yBase = (nbCur * d.c + (cFirst + ci)) * outPlane;
            if (fusedFixNd) {
                Fixpipe<T, float, CFG_ROW_MAJOR>(yGm[yBase], l0cCur, fp);
            } else {
                for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                    Fixpipe<T, float, CFG_ROW_MAJOR>(yGm[yBase + bIdx * yBatchStep],
                                                     l0cCur[static_cast<uint32_t>(bIdx) * l0cBatchStep], fp);
                }
            }
            if (!useUF) {
                DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
            }
            if (hasNext && chChanging) {
                const uint8_t nSlot = static_cast<uint8_t>(nCi & 1);
                const uint8_t nws = dblW ? nSlot : 0U;
                if constexpr (Bulk3Wave) {
                    if (bulkL1W) {
                        if (nCi == 1)
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        else if (nCi == 4)
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        DW_WAIT_EV2(HardEvent::M_MTE1, nws != 0U, EVENT_ID3, EVENT_ID4);
                        auto l1WCur = l1W0[static_cast<uint64_t>(nCi) * wMatElemsArg];
                        auto l1BCur = l1Bias0[static_cast<uint64_t>(nCi) * 16ULL];
                        if constexpr (sizeof(T) == 4) {
                            if (fp32N32Mode != 0U) {
                                LoadFp32N32L0B(fp32N32Mode, nws == 0U ? l0b0 : l0b1, l1WCur, l2p,
                                               static_cast<int32_t>(d.kh));
                                if (hasBias)
                                    LoadFp32Bias32(nws == 0U ? bt0 : bt1, l1BCur);
                            } else {
                                LoadData(nws == 0U ? l0b0 : l0b1, l1WCur, l2p);
                                if (hasBias)
                                    DataCopy(nws == 0U ? bt0 : bt1, l1BCur, DataCopyParams{1, 1, 0, 0});
                            }
                        }
                        if (nCi == 1)
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                        else if (nCi == 4)
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        DW_SET_EV2(HardEvent::MTE1_M, nws != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = true;
                    } else {
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                        DW_WAIT_EV2(HardEvent::M_MTE1, nws != 0U, EVENT_ID3, EVENT_ID4);
                        if constexpr (sizeof(T) == 4) {
                            if (fp32N32Mode != 0U) {
                                LoadFp32N32L0B(fp32N32Mode, nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p,
                                               static_cast<int32_t>(d.kh));
                                if (hasBias)
                                    LoadFp32Bias32(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1);
                            } else {
                                LoadData(nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p);
                                if (hasBias)
                                    DataCopy(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1,
                                             DataCopyParams{1, 1, 0, 0});
                            }
                        }
                        DW_SET_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                        DW_SET_EV2(HardEvent::MTE1_M, nws != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = true;
                    }
                } else {
                    if (!dblW) {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nSlot));
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        DataCopy(l1W0, nSlot == 0U ? wsW0 : wsW1, DataCopyParams{1, wBlockLen, 0, 0});
                        if (hasBias) {
                            DataCopy(l1Bias0, nSlot == 0U ? wsBias0 : wsBias1, DataCopyParams{1, 2, 0, 0});
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        if (nCi + 2 < numChCore) {
                            CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(4U + nSlot));
                        }
                    }
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                    DW_WAIT_EV2(HardEvent::M_MTE1, nws != 0U, EVENT_ID3, EVENT_ID4);
                    if constexpr (sizeof(T) == 4) {
                        if (fp32N32Mode != 0U) {
                            LoadFp32N32L0B(fp32N32Mode, nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p,
                                           static_cast<int32_t>(d.kh));
                            if (hasBias)
                                LoadFp32Bias32(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1);
                        } else {
                            LoadData(nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p);
                            if (hasBias)
                                DataCopy(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1,
                                         DataCopyParams{1, 1, 0, 0});
                        }
                    } else {
                        LoadData(nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p);
                        if (hasBias)
                            DataCopy(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1, DataCopyParams{1, 1, 0, 0});
                    }
                    DW_SET_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                    DW_SET_EV2(HardEvent::MTE1_M, nws != 0U, EVENT_ID3, EVENT_ID4);
                    needWaitB = true;
                }
            }
            ci = nCi;
            bg = nBg;
            bgEnd = nBgEnd;
            wb = nWb;
            ++gWave;
        }
    }

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                               const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        const bool stagedX = (d.layoutMode == DwLayout::kCubeStaged || d.layoutMode == DwLayout::kCubeStagedSplit);
        const bool dblW = (d.layoutMode == DwLayout::kCubeDirect || d.layoutMode == DwLayout::kCubeStaged);
        const int64_t batchChunk = d.layoutWidth;
        const int64_t bWave = d.layoutHeight;
        const int64_t rgChunk = d.tilesPerRow;
        const uint64_t deviceUbSize = DecodeUbBytes(d.tileWidth); // dynamic UB size from PlatformAscendC
        const int64_t rowGroups = (d.oh - 1) / d.tileRows + 1;
        const int64_t rgGroups = (rowGroups + rgChunk - 1) / rgChunk;
        const int64_t batchGroups = (d.n + batchChunk - 1) / batchChunk;
        const int64_t subPerCh = batchGroups * rgGroups;
        const uint64_t totalTasks = static_cast<uint64_t>(d.c) * static_cast<uint64_t>(subPerCh);
        const uint64_t blkNum = static_cast<uint64_t>(GetBlockNum());
        uint64_t aicBlk = 0ULL;
        if ASCEND_IS_AIV {
            aicBlk = static_cast<uint64_t>(GetBlockIdx() / 2);
        } else {
            aicBlk = static_cast<uint64_t>(GetBlockIdx());
        }
        if (aicBlk >= blkNum || totalTasks == 0ULL)
            return;
        const uint64_t base = totalTasks / blkNum, extra = totalTasks % blkNum;
        const uint64_t firstTask = aicBlk * base + (aicBlk < extra ? aicBlk : extra);
        const uint64_t lastTask = (aicBlk + 1ULL) * base + ((aicBlk + 1ULL) < extra ? (aicBlk + 1ULL) : extra);
        if (firstTask >= lastTask)
            return;
        const int64_t cFirst = static_cast<int64_t>(firstTask / static_cast<uint64_t>(subPerCh));
        const int64_t cLast = static_cast<int64_t>((lastTask - 1ULL) / static_cast<uint64_t>(subPerCh));
        const int64_t numChCore = cLast - cFirst + 1;
        const int64_t firstSubStart =
            static_cast<int64_t>(firstTask - static_cast<uint64_t>(cFirst) * static_cast<uint64_t>(subPerCh));
        const int64_t lastSubEnd =
            static_cast<int64_t>(lastTask - static_cast<uint64_t>(cLast) * static_cast<uint64_t>(subPerCh));
        const int64_t wC1 = (d.w + C0 - 1) / C0;
        const int64_t owC1 = (d.ow + 15) / 16;
        const int64_t relMin = FloorDivC0(-d.pad);
        const int64_t relMax = FloorDivC0(15 * d.stride + (d.kw - 1) * d.dilation - d.pad);
        const int64_t numSlots = relMax - relMin + 1;
        const int64_t wMatFrac = numSlots * d.kh;
        const uint64_t wMatElems = static_cast<uint64_t>(wMatFrac) * static_cast<uint64_t>(FRAC_B);
        const uint64_t wMatBytes = wMatElems * sizeof(T);
        const int64_t stValidRows =
            stagedX ? MinI64(d.h, (d.oh - 1) * d.stride + (d.kh - 1) * d.dilation + 1 - d.pad) : 0;
        const uint64_t xSlotElems = stagedX ? static_cast<uint64_t>(bWave * stValidRows * wC1 * C0) : 0ULL;
        const uint64_t xSlotBytes = stagedX ? (((xSlotElems * sizeof(T) + 511ULL) / 512ULL) * 512ULL) : 0ULL;
        const uint64_t perBlkBytes = 2ULL * wMatBytes + 512ULL + (stagedX ? 2ULL * xSlotBytes : 0ULL);
        GM_ADDR userWs = GetUserWorkspace(workspace);
        if (userWs == nullptr)
            return;
        __gm__ uint8_t* wsBlkRaw = reinterpret_cast<__gm__ uint8_t*>(userWs) + aicBlk * perBlkBytes;
        __gm__ T* wsWPtr = reinterpret_cast<__gm__ T*>(wsBlkRaw);
        __gm__ float* wsBiasPtr = reinterpret_cast<__gm__ float*>(wsBlkRaw + 2ULL * wMatBytes);
        GlobalTensor<T> wsW0, wsW1, wsX0, wsX1;
        GlobalTensor<float> wsBias0, wsBias1;
        wsW0.SetGlobalBuffer(wsWPtr);
        wsW1.SetGlobalBuffer(wsWPtr + wMatElems);
        wsBias0.SetGlobalBuffer(wsBiasPtr);
        wsBias1.SetGlobalBuffer(wsBiasPtr + 32);
        if (stagedX) {
            __gm__ T* wsXPtr = reinterpret_cast<__gm__ T*>(wsBlkRaw + 2ULL * wMatBytes + 512ULL);
            wsX0.SetGlobalBuffer(wsXPtr);
            wsX1.SetGlobalBuffer(wsXPtr + (xSlotBytes / sizeof(T)));
        }
        if ASCEND_IS_AIV {
            xGm.SetGlobalBuffer((__gm__ T*)x);
            wGm.SetGlobalBuffer((__gm__ T*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            yGm.SetGlobalBuffer((__gm__ T*)y);
            const uint32_t subIdx = static_cast<uint32_t>(GetSubBlockIdx());
            const uint32_t taps = static_cast<uint32_t>(d.kh * d.kw);
            const int64_t slMid = (numSlots + 1) / 2;
            const int64_t mySlBeg = (subIdx == 0U) ? 0 : slMid;
            const int64_t mySlEnd = (subIdx == 0U) ? slMid : numSlots;
            const int64_t mySlots = mySlEnd - mySlBeg;
            const uint32_t myMatReal = static_cast<uint32_t>(mySlots * d.kh * FRAC_B);
            const uint32_t myIdxElems = static_cast<uint32_t>(mySlots * FRAC_B);
            const bool doMat = (mySlots > 0);
            const bool doBias = (subIdx == 0U && d.hasBias);
            const bool doWork = (doMat || doBias);
            const uint32_t wRowStride = (sizeof(T) == 2) ? 16U : (d.kw <= 7 ? 8U : 16U);
            const bool floatKw8Gap = (sizeof(T) == 4 && d.kw == 8);
            const uint8_t rowRightPad =
                floatKw8Gap ? 0U : static_cast<uint8_t>(wRowStride - static_cast<uint32_t>(d.kw));
            const uint16_t rowDstStride = floatKw8Gap ? 1U : 0U;
            const uint32_t wChElems = static_cast<uint32_t>(d.kh) * wRowStride;
            const uint32_t fallbackOw = ((static_cast<uint32_t>(d.ow) + 63U) / 64U) * 64U;
            // Symmetric UB decision across both AIV sub-blocks against dynamic deviceUbSize (Audit P1-1)
            const uint64_t maxMySlots = static_cast<uint64_t>((numSlots + 1) / 2);
            const uint64_t maxIdxBytes = maxMySlots * static_cast<uint64_t>(FRAC_B) * sizeof(uint32_t);
            const uint64_t maxMat2Bytes = 2ULL * maxMySlots * static_cast<uint64_t>(d.kh * FRAC_B) * sizeof(T);
            const uint64_t idxBytes = static_cast<uint64_t>(myIdxElems) * sizeof(uint32_t);
            const uint64_t mat2Bytes = 2ULL * static_cast<uint64_t>(myMatReal) * sizeof(T);
            const uint64_t fbBytes = static_cast<uint64_t>(fallbackOw) * (sizeof(T) == 2 ? 6ULL : 4ULL) + 128ULL;
            const int64_t bSplit = (bWave + 1) / 2;
            const int64_t bSubBeg = (subIdx == 0U) ? 0 : bSplit;
            const int64_t bSubEnd = (subIdx == 0U) ? bSplit : bWave;
            const int64_t myBCount = stagedX ? (bSubEnd - bSubBeg) : 0;
            const bool useU32Gather = (sizeof(T) == 4) || ((d.w & 1) == 0);
            const int64_t gC0 = useU32Gather ? 8 : 16;
            const int64_t planeInElems = stagedX ? (stValidRows * d.w) : 0;
            const int64_t planeInAligned = stagedX ? (((planeInElems + C0 - 1) / C0) * C0) : 0;
            const int64_t rawSlotStep = stagedX ? (planeInAligned + C0) : 0;
            const int64_t planeStElems = stagedX ? (stValidRows * wC1 * C0) : 0;
            const int64_t planeStG = stagedX ? (stValidRows * wC1 * gC0) : 0;
            const uint64_t xStageUbBytes = stagedX ? (2ULL * static_cast<uint64_t>(bSplit * rawSlotStep) * sizeof(T) +
                                                      2ULL * static_cast<uint64_t>(bSplit * planeStElems) * sizeof(T) +
                                                      static_cast<uint64_t>(planeStG) * sizeof(uint32_t) + 256ULL)
                                                   : 0ULL;
            const uint64_t candFlatRawElems = static_cast<uint64_t>(numChCore) * static_cast<uint64_t>(taps);
            const uint64_t candFlatWElems =
                ((candFlatRawElems + static_cast<uint64_t>(C0) - 1ULL) / static_cast<uint64_t>(C0)) *
                static_cast<uint64_t>(C0);
            const uint64_t candFlatWBytes = candFlatWElems * sizeof(T);
            const uint64_t candBulkBElems = d.hasBias ? static_cast<uint64_t>(((numChCore + 7) / 8) * 8) : 8ULL;
            const uint64_t candBulkBBytes = candBulkBElems * sizeof(float);
            const uint64_t maxFlatIdxMaskBytes =
                maxMySlots * static_cast<uint64_t>(d.kh * FRAC_B) * (sizeof(uint32_t) + sizeof(T));
            const bool bulkPreloadW = (numChCore >= 1 && candFlatWBytes <= 16384ULL &&
                                       (maxFlatIdxMaskBytes + maxMat2Bytes + xStageUbBytes + 2ULL * candFlatWBytes +
                                            candBulkBBytes + fbBytes + DwLimit::kBulkReserveBytes <=
                                        deviceUbSize));
            const uint32_t bulkWElems = bulkPreloadW ? static_cast<uint32_t>(candFlatWElems) : wChElems;
            const uint32_t bulkBElems = static_cast<uint32_t>(candBulkBElems);
            const uint32_t totalAligned = ((bulkWElems + VEC_ELEMS - 1U) / VEC_ELEMS) * VEC_ELEMS;
            TPipe pipe;
            TBuf<TPosition::VECCALC> idxBuf, wMaskBuf, matBuf, wRawBuf, biasBuf, bBulkBuf;
            TBuf<TPosition::VECCALC> xRawBuf, xPadBuf, xIdxBuf;
            if (doMat) {
                pipe.InitBuffer(idxBuf, bulkPreloadW
                                            ? static_cast<uint32_t>(static_cast<uint64_t>(myMatReal) * sizeof(uint32_t))
                                            : static_cast<uint32_t>(idxBytes));
                if (bulkPreloadW) {
                    pipe.InitBuffer(wMaskBuf, static_cast<uint32_t>(static_cast<uint64_t>(myMatReal) * sizeof(T)));
                }
                pipe.InitBuffer(matBuf, static_cast<uint32_t>(mat2Bytes));
            }
            pipe.InitBuffer(wRawBuf, bulkWElems * sizeof(T));
            pipe.InitBuffer(biasBuf, 256U);
            if (bulkPreloadW && d.hasBias) {
                pipe.InitBuffer(bBulkBuf, bulkBElems * sizeof(float));
            }
            if (stagedX && myBCount > 0) {
                pipe.InitBuffer(xRawBuf,
                                static_cast<uint32_t>(2 * myBCount * rawSlotStep * static_cast<int64_t>(sizeof(T))));
                pipe.InitBuffer(xPadBuf,
                                static_cast<uint32_t>(2 * myBCount * planeStElems * static_cast<int64_t>(sizeof(T))));
                pipe.InitBuffer(xIdxBuf, static_cast<uint32_t>(planeStG * 4 + 64));
            }
            const event_t evVM3[2] = {static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>()),
                                      static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>())};
            const event_t evM3V[2] = {static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>()),
                                      static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>())};
            const event_t evM2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
            const event_t evM2S = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_S>());
            const event_t evVS = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_S>());
            const event_t evSV = static_cast<event_t>(pipe.AllocEventID<HardEvent::S_V>());
            const event_t evVM2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
            const event_t evSM2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::S_MTE2>());
            event_t evXVM2[2] = {EVENT_ID0, EVENT_ID0}, evXM2V[2] = {EVENT_ID0, EVENT_ID0};
            event_t evXVM3[2] = {EVENT_ID0, EVENT_ID0}, evXM3V[2] = {EVENT_ID0, EVENT_ID0};
            if (stagedX && myBCount > 0) {
                evXVM2[0] = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
                evXVM2[1] = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
                evXM2V[0] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
                evXM2V[1] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
                evXVM3[0] = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
                evXVM3[1] = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
                evXM3V[0] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
                evXM3V[1] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
            }
            auto wRaw = wRawBuf.Get<T>();
            auto biasBase = biasBuf.Get<float>();
            auto biasUb0 = biasBase, biasUb1 = biasBase[32];
            LocalTensor<uint32_t> idxUb;
            LocalTensor<T> wMaskUb, matUb0, matUb1;
            LocalTensor<float> bBulk;
            LocalTensor<T> xRaw0, xRaw1, xPad0, xPad1;
            LocalTensor<uint32_t> xIdxUb;
            const int64_t bWavesPerBg = stagedX ? (batchChunk / bWave) : 0;
            const uint64_t totalWaves =
                stagedX ? (static_cast<uint64_t>(lastTask - firstTask) * static_cast<uint64_t>(bWavesPerBg)) : 0ULL;
            const int64_t inPlane = d.h * d.w;
            const int64_t xBatchStep = d.c * inPlane;
            const int64_t planeInBytes = planeInElems * static_cast<int64_t>(sizeof(T));
            const bool xAligned32 = ((planeInBytes & 31) == 0) &&
                                    (((inPlane * static_cast<int64_t>(sizeof(T))) & 31) == 0) &&
                                    ((planeInBytes >> 5) <= DwLimit::kMaxField16);
            const int64_t xBatchBytes = xBatchStep * static_cast<int64_t>(sizeof(T));
            const int64_t xSrcGapBlks = (xBatchBytes - planeInBytes) >> 5;
            const int64_t xDstGapBlks = (rawSlotStep * static_cast<int64_t>(sizeof(T)) - planeInBytes) >> 5;
            const bool xBatch2DOk = xAligned32 && (myBCount >= 4) && (myBCount <= DwLimit::kMaxField12) &&
                                    (xBatchBytes <= DwLimit::kMaxBatchDmaBytes) && ((xBatchBytes & 31) == 0) &&
                                    (xSrcGapBlks >= 0 && xSrcGapBlks <= DwLimit::kMaxField16) &&
                                    (xDstGapBlks >= 0 && xDstGapBlks <= DwLimit::kMaxField16);
            const DataCopyParams xInCopyP{1U, static_cast<uint16_t>(planeInBytes >> 5), 0U, 0U};
            const DataCopyParams xInBatchP{static_cast<uint16_t>(myBCount), static_cast<uint16_t>(planeInBytes >> 5),
                                           static_cast<uint16_t>(xSrcGapBlks), static_cast<uint16_t>(xDstGapBlks)};
            const DataCopyExtParams xInExt{1U, static_cast<uint32_t>(planeInBytes), 0U, 0U, 0U};
            const DataCopyPadExtParams<T> xInPad{false, 0U, 0U, static_cast<T>(0)};
            const DataCopyParams xOutP{static_cast<uint16_t>(wC1), static_cast<uint16_t>(stValidRows), 0U,
                                       static_cast<uint16_t>((bWave - 1) * stValidRows)};
            const int64_t xOutKbSrcGap = (wC1 - 1) * stValidRows;
            const bool xOutByKb = (wC1 < myBCount) && (myBCount <= DwLimit::kMaxField12) &&
                                  (xOutKbSrcGap >= 0 && xOutKbSrcGap <= DwLimit::kMaxField16);
            const DataCopyParams xOutKbP{static_cast<uint16_t>(myBCount), static_cast<uint16_t>(stValidRows),
                                         static_cast<uint16_t>(xOutKbSrcGap), 0U};
            const uint32_t kbPadElems = static_cast<uint32_t>(stValidRows * C0);
            const uint64_t kbWsXStride = static_cast<uint64_t>(bWave * stValidRows * C0);
            const uint32_t rawSlotStepU32 = static_cast<uint32_t>(rawSlotStep / (sizeof(T) == 2 ? 2 : 1));
            const uint32_t planeStGU32 = static_cast<uint32_t>(planeStG);
            const uint32_t planeStU32 = static_cast<uint32_t>(planeStElems);
            const uint32_t rawSlotStepT = static_cast<uint32_t>(rawSlotStep);
            const uint64_t wsXBatchStride = static_cast<uint64_t>(stValidRows * C0);
            if (bulkPreloadW) {
                const uint8_t flatWPad = static_cast<uint8_t>(candFlatWElems - candFlatRawElems);
                DataCopyPad(wRaw, wGm[cFirst * static_cast<int64_t>(taps)],
                            DataCopyExtParams{1U, static_cast<uint32_t>(candFlatRawElems * sizeof(T)), 0U, 0U, 0U},
                            DataCopyPadExtParams<T>{flatWPad != 0U, 0U, flatWPad, static_cast<T>(0)});
                if (d.hasBias) {
                    bBulk = bBulkBuf.Get<float>();
                    const uint8_t bPad = static_cast<uint8_t>(bulkBElems - static_cast<uint32_t>(numChCore));
                    DataCopyPad(bBulk, bGm[cFirst],
                                DataCopyExtParams{1, static_cast<uint32_t>(numChCore * sizeof(float)), 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
                    SetFlag<HardEvent::MTE2_S>(evM2S); // RAW：bBulk 就绪后由 Scalar 读取偏置
                }
                SetFlag<HardEvent::MTE2_V>(evM2V); // RAW：wRaw 就绪后由 Gather 消费
            }
            if (stagedX && myBCount > 0) {
                auto xRawBase = xRawBuf.Get<T>();
                xRaw0 = xRawBase;
                xRaw1 = xRawBase[static_cast<uint32_t>(myBCount * rawSlotStep)];
                auto xPadBase = xPadBuf.Get<T>();
                xPad0 = xPadBase;
                xPad1 = xPadBase[static_cast<uint32_t>(myBCount * planeStElems)];
                xIdxUb = xIdxBuf.Get<uint32_t>();
                for (int64_t bi = 0; bi < myBCount; ++bi) {
                    Duplicate(xRaw0[static_cast<uint32_t>(bi * rawSlotStep + planeInAligned)], static_cast<T>(0),
                              static_cast<uint32_t>(C0));
                    Duplicate(xRaw1[static_cast<uint32_t>(bi * rawSlotStep + planeInAligned)], static_cast<T>(0),
                              static_cast<uint32_t>(C0));
                }
                SetFlag<HardEvent::V_MTE2>(evXVM2[0]);
                SetFlag<HardEvent::V_MTE2>(evXVM2[1]);
                SetFlag<HardEvent::MTE3_V>(evXM3V[0]);
                SetFlag<HardEvent::MTE3_V>(evXM3V[1]);
                WaitFlag<HardEvent::V_MTE2>(evXVM2[0]);
                const int64_t nb0 = firstSubStart * batchChunk + bSubBeg;
                const int64_t xBase0 = (nb0 * d.c + cFirst) * inPlane;
                if (xBatch2DOk) {
                    DataCopy(xRaw0, xGm[xBase0], xInBatchP);
                } else if (xAligned32) {
                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                        DataCopy(xRaw0[static_cast<uint32_t>(bi) * rawSlotStepT], xGm[xBase0 + bi * xBatchStep],
                                 xInCopyP);
                    }
                } else {
                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                        DataCopyPad(xRaw0[static_cast<uint32_t>(bi) * rawSlotStepT], xGm[xBase0 + bi * xBatchStep],
                                    xInExt, xInPad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(evXM2V[0]);
            }
            if (doMat) {
                idxUb = idxBuf.Get<uint32_t>();
                auto matBase = matBuf.Get<T>();
                matUb0 = matBase;
                matUb1 = matBase[myMatReal];
                if (bulkPreloadW) {
                    wMaskUb = wMaskBuf.Get<T>();
                    Duplicate(idxUb, 0U, myMatReal);
                    Duplicate(wMaskUb, static_cast<T>(0), myMatReal);
                    SetFlag<HardEvent::V_S>(evVS);
                    WaitFlag<HardEvent::V_S>(evVS);
                    for (int64_t nc = 0; nc < 16; ++nc) {
                        for (int64_t kw = 0; kw < d.kw; ++kw) {
                            const int64_t relIw = nc * d.stride + kw * d.dilation - d.pad;
                            const int64_t relKb = FloorDivC0(relIw);
                            const int64_t kc = relIw - relKb * C0;
                            const int64_t sl = relKb - relMin;
                            if (sl >= mySlBeg && sl < mySlEnd) {
                                const uint32_t p0 =
                                    static_cast<uint32_t>((sl - mySlBeg) * d.kh * FRAC_B + nc * C0 + kc);
                                idxUb.SetValue(p0, static_cast<uint32_t>(kw * sizeof(T)));
                                wMaskUb.SetValue(p0, static_cast<T>(1.0f));
                            }
                        }
                    }
                    SetFlag<HardEvent::S_V>(evSV);
                    WaitFlag<HardEvent::S_V>(evSV);
                    if (d.kh > 1) {
                        auto idxI32 = idxUb.template ReinterpretCast<int32_t>();
                        const int32_t kwBytesI = static_cast<int32_t>(d.kw) * static_cast<int32_t>(sizeof(T));
                        for (int64_t sl = 0; sl < mySlots; ++sl) {
                            const uint32_t srcOff = static_cast<uint32_t>(sl * d.kh * FRAC_B);
                            for (int64_t kh = 1; kh < d.kh; ++kh) {
                                const uint32_t dstOff = static_cast<uint32_t>((sl * d.kh + kh) * FRAC_B);
                                AddsI32Normal(idxI32[dstOff], idxI32[srcOff], static_cast<int32_t>(kh) * kwBytesI,
                                              static_cast<uint32_t>(FRAC_B));
                                Adds(wMaskUb[dstOff], wMaskUb[srcOff], static_cast<T>(0),
                                     static_cast<uint32_t>(FRAC_B));
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    const uint32_t zeroByteOff = (wRowStride - 1U) * static_cast<uint32_t>(sizeof(T));
                    Duplicate(idxUb, zeroByteOff, myIdxElems);
                    SetFlag<HardEvent::V_S>(evVS);
                    WaitFlag<HardEvent::V_S>(evVS);
                    for (int64_t nc = 0; nc < 16; ++nc) {
                        for (int64_t kw = 0; kw < d.kw; ++kw) {
                            const int64_t relIw = nc * d.stride + kw * d.dilation - d.pad;
                            const int64_t relKb = FloorDivC0(relIw);
                            const int64_t kc = relIw - relKb * C0;
                            const int64_t sl = relKb - relMin;
                            if (sl >= mySlBeg && sl < mySlEnd) {
                                idxUb.SetValue(static_cast<uint32_t>((sl - mySlBeg) * FRAC_B + nc * C0 + kc),
                                               static_cast<uint32_t>(kw * sizeof(T)));
                            }
                        }
                    }
                    SetFlag<HardEvent::S_V>(evSV);
                    WaitFlag<HardEvent::S_V>(evSV);
                }
            }
            if (stagedX && myBCount > 0) {
                const int32_t elemBytesI = static_cast<int32_t>(sizeof(T));
                const int32_t gElemBytesI = useU32Gather ? 4 : 2;
                const int32_t wGI = static_cast<int32_t>((sizeof(T) == 2 && useU32Gather) ? (d.w >> 1) : d.w);
                const int32_t rowBytesI = static_cast<int32_t>(d.w) * elemBytesI;
                const int32_t zeroByteOff = static_cast<int32_t>(planeInAligned) * elemBytesI;
                for (int64_t kb = 0; kb < wC1; ++kb) {
                    const uint32_t baseOff = static_cast<uint32_t>(kb * stValidRows * gC0);
                    for (int64_t c0 = 0; c0 < gC0; ++c0) {
                        const int32_t colG = static_cast<int32_t>(kb * gC0 + c0);
                        xIdxUb.SetValue(baseOff + static_cast<uint32_t>(c0),
                                        static_cast<uint32_t>(colG < wGI ? (colG * gElemBytesI) : zeroByteOff));
                    }
                }
                SetFlag<HardEvent::S_V>(evSV);
                WaitFlag<HardEvent::S_V>(evSV);
                auto xIdxI32 = xIdxUb.template ReinterpretCast<int32_t>();
                for (int64_t step = 1; step < stValidRows; step <<= 1) {
                    const int64_t cnt = MinI64(step, stValidRows - step);
                    for (int64_t kb = 0; kb < wC1; ++kb) {
                        const uint32_t baseOff = static_cast<uint32_t>(kb * stValidRows * gC0);
                        AddsI32Normal(xIdxI32[baseOff + static_cast<uint32_t>(step * gC0)], xIdxI32[baseOff],
                                      static_cast<int32_t>(step) * rowBytesI, static_cast<uint32_t>(cnt * gC0));
                    }
                    PipeBarrier<PIPE_V>();
                }
                // 用第 0 行已写好的 zeroByteOff 掩码 Copy 到 r=1..stValidRows-1，规避高址 Duplicate 16-bit 截断别名冲突
                for (int64_t kb = 0; kb < wC1; ++kb) {
                    const int64_t validG = static_cast<int64_t>(wGI) - kb * gC0;
                    if (validG < gC0 && stValidRows > 1) {
                        const uint32_t baseOff = static_cast<uint32_t>(kb * stValidRows * gC0);
                        const uint64_t rowMask =
                            (gC0 == 8) ? static_cast<uint64_t>(
                                             static_cast<uint8_t>(DwBits::kLowByte << static_cast<uint32_t>(validG)))
                                       : static_cast<uint64_t>(static_cast<uint16_t>(DwBits::kFullHalfWord
                                                                                     << static_cast<uint32_t>(validG)));
                        const uint8_t dstRep = (gC0 == 8) ? uint8_t(1) : uint8_t(2);
                        uint64_t maskArr[2] = {rowMask, 0ULL};
                        int64_t r = 1;
                        while (r < stValidRows) {
                            const uint8_t rCnt = static_cast<uint8_t>(MinI64(stValidRows - r, 255));
                            Copy(xIdxI32[baseOff + static_cast<uint32_t>(r * gC0)], xIdxI32[baseOff], maskArr, rCnt,
                                 CopyRepeatParams{1, 1, dstRep, 0});
                            r += rCnt;
                        }
                        ResetMask();
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            if (!bulkPreloadW && floatKw8Gap) {
                Duplicate(wRaw, static_cast<T>(0), bulkWElems);
                SetFlag<HardEvent::V_MTE2>(evVM2);
                WaitFlag<HardEvent::V_MTE2>(evVM2);
            }
            if (bulkPreloadW) {
                WaitFlag<HardEvent::MTE2_V>(evM2V);
                if (d.hasBias)
                    WaitFlag<HardEvent::MTE2_S>(evM2S);
            }
            const DataCopyExtParams wCopyExt{static_cast<uint16_t>(d.kh), static_cast<uint32_t>(d.kw * sizeof(T)), 0U,
                                             rowDstStride, 0U};
            const DataCopyPadExtParams<T> wPadExt{rowRightPad != 0U, 0U, rowRightPad, static_cast<T>(0)};
            const uint32_t rowByteStride = wRowStride * static_cast<uint32_t>(sizeof(T));
            const uint64_t myWsOff = static_cast<uint64_t>(mySlBeg * d.kh * FRAC_B);
            if (doWork) {
                SetFlag<HardEvent::MTE3_V>(evM3V[0]);
                SetFlag<HardEvent::MTE3_V>(evM3V[1]);
            }
            uint64_t wiSt = 0ULL;
            for (int64_t ci = 0; ci < numChCore; ++ci) {
                const int64_t c = cFirst + ci;
                const uint8_t slot = static_cast<uint8_t>(ci & 1);
                float bv = 0.0f;
                uint32_t chWOff = 0U;
                if (bulkPreloadW) {
                    chWOff = static_cast<uint32_t>(ci) * taps;
                    if (doBias)
                        bv = bBulk.GetValue(static_cast<uint32_t>(ci));
                } else {
                    if (doMat) {
                        DataCopyPad(wRaw, wGm[c * static_cast<int64_t>(taps)], wCopyExt, wPadExt);
                        SetFlag<HardEvent::MTE2_V>(evM2V); // RAW：wRaw 供后续 Gather 消费
                        WaitFlag<HardEvent::MTE2_V>(evM2V);
                    }
                    if (doBias)
                        bv = bGm.GetValue(c);
                }
                if (doWork) {
                    WaitFlag<HardEvent::MTE3_V>(evM3V[slot]);
                    if (doMat) {
                        auto matCur = (slot == 0U) ? matUb0 : matUb1;
                        if (bulkPreloadW) {
                            Gather(matCur, wRaw, idxUb, chWOff * static_cast<uint32_t>(sizeof(T)), myMatReal);
                            PipeBarrier<PIPE_V>();
                            Mul(matCur, matCur, wMaskUb, myMatReal);
                        } else {
                            for (int64_t sl = 0; sl < mySlots; ++sl) {
                                for (int64_t kh = 0; kh < d.kh; ++kh) {
                                    Gather(matCur[static_cast<uint32_t>((sl * d.kh + kh) * FRAC_B)], wRaw,
                                           idxUb[static_cast<uint32_t>(sl * FRAC_B)],
                                           static_cast<uint32_t>(kh) * rowByteStride, static_cast<uint32_t>(FRAC_B));
                                }
                            }
                        }
                    }
                    if (doBias) {
                        auto biasCur = (slot == 0U) ? biasUb0 : biasUb1;
                        Duplicate(biasCur, bv, 16U);
                    }
                    if (!bulkPreloadW && doMat) {
                        SetFlag<HardEvent::V_MTE2>(evVM2); // WAR：Gather 读完 wRaw 再允许下一通道覆写
                        WaitFlag<HardEvent::V_MTE2>(evVM2);
                    }
                    SetFlag<HardEvent::V_MTE3>(evVM3[slot]);
                    WaitFlag<HardEvent::V_MTE3>(evVM3[slot]);
                    if (ci >= 2) {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(4U + slot));
                    }
                    if (doMat) {
                        auto matCur = (slot == 0U) ? matUb0 : matUb1;
                        DataCopy((slot == 0U ? wsW0 : wsW1)[myWsOff], matCur, myMatReal);
                    }
                    if (doBias) {
                        auto biasCur = (slot == 0U) ? biasUb0 : biasUb1;
                        DataCopy(slot == 0U ? wsBias0 : wsBias1, biasCur, 16U);
                    }
                    SetFlag<HardEvent::MTE3_V>(evM3V[slot]);
                } else {
                    if (ci >= 2) {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(4U + slot));
                    }
                }
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(slot));
                if (stagedX) {
                    const int64_t bgBeg = (ci == 0) ? firstSubStart : 0;
                    const int64_t bgEnd = (ci == numChCore - 1) ? lastSubEnd : batchGroups;
                    for (int64_t bg = bgBeg; bg < bgEnd; ++bg) {
                        for (int64_t wb = 0; wb < bWavesPerBg; ++wb) {
                            const uint8_t xs = static_cast<uint8_t>(wiSt & 1ULL);
                            const uint8_t nxs = xs ^ 1U;
                            if (myBCount > 0 && wiSt + 1ULL < totalWaves) {
                                int64_t nCi = ci, nBg = bg, nWb = wb + 1;
                                if (nWb == bWavesPerBg) {
                                    nWb = 0;
                                    ++nBg;
                                    if (nBg == bgEnd) {
                                        ++nCi;
                                        nBg = 0;
                                    }
                                }
                                auto rawN = (nxs == 0U) ? xRaw0 : xRaw1;
                                const int64_t nNb = nBg * batchChunk + nWb * bWave + bSubBeg;
                                const int64_t xBaseN = (nNb * d.c + (cFirst + nCi)) * inPlane;
                                WaitFlag<HardEvent::V_MTE2>(evXVM2[nxs]);
                                if (xBatch2DOk) {
                                    DataCopy(rawN, xGm[xBaseN], xInBatchP);
                                } else if (xAligned32) {
                                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                                        DataCopy(rawN[static_cast<uint32_t>(bi) * rawSlotStepT],
                                                 xGm[xBaseN + bi * xBatchStep], xInCopyP);
                                    }
                                } else {
                                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                                        DataCopyPad(rawN[static_cast<uint32_t>(bi) * rawSlotStepT],
                                                    xGm[xBaseN + bi * xBatchStep], xInExt, xInPad);
                                    }
                                }
                                SetFlag<HardEvent::MTE2_V>(evXM2V[nxs]);
                            }
                            if (myBCount > 0) {
                                auto rawS = (xs == 0U) ? xRaw0 : xRaw1;
                                auto padS = (xs == 0U) ? xPad0 : xPad1;
                                WaitFlag<HardEvent::MTE2_V>(evXM2V[xs]);
                                WaitFlag<HardEvent::MTE3_V>(evXM3V[xs]);
                                if (useU32Gather) {
                                    auto rawU32 = rawS.template ReinterpretCast<uint32_t>();
                                    auto padU32 = padS.template ReinterpretCast<uint32_t>();
                                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                                        Gather(padU32[static_cast<uint32_t>(bi) * planeStGU32],
                                               rawU32[static_cast<uint32_t>(bi) * rawSlotStepU32], xIdxUb, 0U,
                                               planeStGU32);
                                    }
                                } else {
                                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                                        Gather(padS[static_cast<uint32_t>(bi) * planeStU32],
                                               rawS[static_cast<uint32_t>(bi) * rawSlotStepT], xIdxUb, 0U, planeStU32);
                                    }
                                }
                                SetFlag<HardEvent::V_MTE2>(evXVM2[xs]);
                                SetFlag<HardEvent::V_MTE3>(evXVM3[xs]);
                            }
                            if (wiSt >= 2ULL) {
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(6U + xs));
                            }
                            if (myBCount > 0) {
                                auto padS = (xs == 0U) ? xPad0 : xPad1;
                                auto wsXS = (xs == 0U) ? wsX0 : wsX1;
                                WaitFlag<HardEvent::V_MTE3>(evXVM3[xs]);
                                if (xOutByKb) {
                                    const uint64_t bOff = static_cast<uint64_t>(bSubBeg) * wsXBatchStride;
                                    for (int64_t kb = 0; kb < wC1; ++kb) {
                                        DataCopy(wsXS[static_cast<uint64_t>(kb) * kbWsXStride + bOff],
                                                 padS[static_cast<uint32_t>(kb) * kbPadElems], xOutKbP);
                                    }
                                } else {
                                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                                        const uint64_t bIdx = static_cast<uint64_t>(bSubBeg + bi);
                                        DataCopy(wsXS[bIdx * wsXBatchStride],
                                                 padS[static_cast<uint32_t>(bi) * planeStU32], xOutP);
                                    }
                                }
                                SetFlag<HardEvent::MTE3_V>(evXM3V[xs]);
                            }
                            CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(2U + xs));
                            ++wiSt;
                        }
                    }
                }
            }
            if (doWork) {
                WaitFlag<HardEvent::MTE3_V>(evM3V[0]);
                WaitFlag<HardEvent::MTE3_V>(evM3V[1]);
            }
            if (stagedX && myBCount > 0) {
                WaitFlag<HardEvent::V_MTE2>(evXVM2[0]);
                WaitFlag<HardEvent::V_MTE2>(evXVM2[1]);
                WaitFlag<HardEvent::MTE3_V>(evXM3V[0]);
                WaitFlag<HardEvent::MTE3_V>(evXM3V[1]);
            }
            pipe.ReleaseEventID<HardEvent::V_MTE3>(evVM3[0]);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(evVM3[1]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(evM3V[0]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(evM3V[1]);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(evM2V);
            pipe.ReleaseEventID<HardEvent::MTE2_S>(evM2S);
            pipe.ReleaseEventID<HardEvent::V_S>(evVS);
            pipe.ReleaseEventID<HardEvent::S_V>(evSV);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(evVM2);
            pipe.ReleaseEventID<HardEvent::S_MTE2>(evSM2);
            if (stagedX && myBCount > 0) {
                pipe.ReleaseEventID<HardEvent::V_MTE2>(evXVM2[0]);
                pipe.ReleaseEventID<HardEvent::V_MTE2>(evXVM2[1]);
                pipe.ReleaseEventID<HardEvent::MTE2_V>(evXM2V[0]);
                pipe.ReleaseEventID<HardEvent::MTE2_V>(evXM2V[1]);
                pipe.ReleaseEventID<HardEvent::V_MTE3>(evXVM3[0]);
                pipe.ReleaseEventID<HardEvent::V_MTE3>(evXVM3[1]);
                pipe.ReleaseEventID<HardEvent::MTE3_V>(evXM3V[0]);
                pipe.ReleaseEventID<HardEvent::MTE3_V>(evXM3V[1]);
            }
            return;
        }
        if ASCEND_IS_AIC {
            InitSocState();
            if constexpr (sizeof(T) == 4) {
                SetHF32Mode(false);
            }
            const int64_t maxInRows = (d.tileRows - 1) * d.stride + (d.kh - 1) * d.dilation + 1;
            const int64_t maxOhPad = ((d.tileRows + 15) / 16) * 16;
            const uint64_t l1SlotBytes =
                ((static_cast<uint64_t>(bWave * wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes / sizeof(T);
            const uint32_t l0cSlotElems = static_cast<uint32_t>(bWave * owC1 * maxOhPad * 16);
            const uint32_t wBufCount = dblW ? 2U : 1U;
            const int32_t nbToKb = static_cast<int32_t>((16 / C0) * d.stride);
            const int32_t wC1I32 = static_cast<int32_t>(wC1);
            const int32_t owC1I32 = static_cast<int32_t>(owC1);
            const int32_t relMinI32 = static_cast<int32_t>(relMin);
            const int32_t relMaxI32 = static_cast<int32_t>(relMax);
            const uint8_t fp32N32Mode =
                (sizeof(T) == 4) ? GetFp32N32Mode(nbToKb, relMinI32, relMaxI32, wC1I32, owC1I32,
                                                  static_cast<int32_t>(d.kh), wBufCount, DecodeL0bBytes(d.tileWidth))
                                 : 0U;
            // Zero-TPipe AIC 静态本地内存分配器（消除 TPipe 栈开销与运行时事件表开销）
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, T>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase =
                l1Alloc.Alloc<TPosition::B1, T>(static_cast<uint32_t>(static_cast<uint64_t>(wBufCount) * wMatElems));
            auto l1BiasBase = l1Alloc.Alloc<TPosition::C1, float>(wBufCount * 32U);
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, T>(65536U / static_cast<uint32_t>(sizeof(T)));
            const uint64_t l0bSlotStep =
                (sizeof(T) == 4) ? GetFp32L0bSlotElems(fp32N32Mode, static_cast<int32_t>(d.kh), wMatElems) : wMatElems;
            auto l0bBase =
                l0bAlloc.Alloc<TPosition::B2, T>(static_cast<uint32_t>(static_cast<uint64_t>(wBufCount) * l0bSlotStep));
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto btBase = btAlloc.Alloc<TPosition::C2, float>(wBufCount * 32U);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = dblW ? l1WBase[wMatElems] : l1WBase;
            auto l1Bias0 = l1BiasBase, l1Bias1 = dblW ? l1BiasBase[32] : l1BiasBase;
            auto l0a0 = l0aBase, l0a1 = l0aBase[32768U / sizeof(T)];
            auto l0b0 = l0bBase, l0b1 = dblW ? l0bBase[l0bSlotStep] : l0bBase;
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
            auto bt0 = btBase, bt1 = dblW ? btBase[32] : btBase;
            const event_t evInM1M2[2] = {EVENT_ID0, EVENT_ID1};
            const event_t evInM2M1[2] = {EVENT_ID0, EVENT_ID1};
            const event_t evWM1M2[2] = {EVENT_ID2, EVENT_ID3};
            const event_t evWM2M1[2] = {EVENT_ID2, EVENT_ID3};
            const event_t evAM_M1[2] = {EVENT_ID0, EVENT_ID1};
            const event_t evAM1_M[2] = {EVENT_ID0, EVENT_ID1};
            const event_t evBM_M1[2] = {EVENT_ID3, EVENT_ID4};
            const event_t evBM1_M[2] = {EVENT_ID3, EVENT_ID4};
            const event_t evMFix[2] = {EVENT_ID0, EVENT_ID1};
            const event_t evFixM[2] = {EVENT_ID0, EVENT_ID1};
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (dblW)
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblW)
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            xGm.SetGlobalBuffer((__gm__ T*)x);
            yGm.SetGlobalBuffer((__gm__ T*)y);
            if (d.streamCubeInput != 0U) {
                xGm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            LoadData2DParams l2p{};
            l2p.startIndex = 0;
            l2p.repeatTimes = static_cast<uint8_t>(wMatFrac);
            l2p.srcStride = 1;
            l2p.dstGap = 0;
            l2p.ifTranspose = false;
            const uint16_t wBlockLen = static_cast<uint16_t>(wMatFrac * 16);
            const bool uniformFast = (rowGroups == 1 && rgGroups == 1 && (d.n % batchChunk == 0) &&
                                      (batchChunk % bWave == 0) && wC1I32 <= 128);
            if (uniformFast) {
                const uint64_t totalWaves =
                    static_cast<uint64_t>(lastTask - firstTask) * static_cast<uint64_t>(batchChunk / bWave);
                const int64_t ohPad = ((d.oh + 15) / 16) * 16;
                const bool singleM = (bWave * ohPad <= (64 / d.kh) * 16);
                UniformAicCtx uCtx{dblW,          stagedX,    false,       fp32N32Mode, wBlockLen, wC1I32, owC1I32,
                                   relMinI32,     relMaxI32,  nbToKb,      totalWaves,  0ULL,      cFirst, numChCore,
                                   firstSubStart, lastSubEnd, batchGroups, batchChunk,  bWave,     l2p,    l1In0,
                                   l1In1,         l1W0,       l1W1,        l0a0,        l0a1,      l0b0,   l0b1,
                                   l1Bias0,       l1Bias1,    l0c0,        l0c1,        bt0,       bt1,    wsW0,
                                   wsW1,          wsX0,       wsX1,        wsBias0,     wsBias1};
                if (singleM)
                    RunFastUniformAic<-1, true>(uCtx);
                else
                    RunFastUniformAic<-1, false>(uCtx);
            } else {
                RunMultiRgAic<false>(dblW, fp32N32Mode, wBlockLen, wC1I32, owC1I32, relMinI32, relMaxI32, nbToKb, 0ULL,
                                     cFirst, numChCore, firstSubStart, lastSubEnd, subPerCh, batchChunk, bWave,
                                     rowGroups, rgChunk, rgGroups, l2p, l1In0, l1In1, l1W0, l1W1, l0a0, l0a1, l0b0,
                                     l0b1, l1Bias0, l1Bias1, l0c0, l0c1, bt0, bt1, wsW0, wsW1, wsBias0, wsBias1);
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (dblW)
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblW)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    template <bool Bulk3Wave>
    __aicore__ __attribute__((noinline)) void
    RunMultiRgAic(bool dblW, uint8_t fp32N32Mode, uint16_t wBlockLen, int32_t wC1I32, int32_t owC1I32,
                  int32_t relMinI32, int32_t relMaxI32, int32_t nbToKb, uint64_t wMatElemsArg, int64_t cFirst,
                  int64_t numChCore, int64_t firstSubStart, int64_t lastSubEnd, int64_t subPerCh, int64_t batchChunk,
                  int64_t bWave, int64_t rowGroups, int64_t rgChunk, int64_t rgGroups, const LoadData2DParams& l2p,
                  LocalTensor<T>& l1In0, LocalTensor<T>& l1In1, LocalTensor<T>& l1W0, LocalTensor<T>& l1W1,
                  LocalTensor<T>& l0a0, LocalTensor<T>& l0a1, LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
                  LocalTensor<float>& l1Bias0, LocalTensor<float>& l1Bias1, LocalTensor<float>& l0c0,
                  LocalTensor<float>& l0c1, LocalTensor<float>& bt0, LocalTensor<float>& bt1, GlobalTensor<T>& wsW0,
                  GlobalTensor<T>& wsW1, GlobalTensor<float>& wsBias0, GlobalTensor<float>& wsBias1)
    {
        const event_t evInM1M2[2] = {EVENT_ID0, EVENT_ID1};
        const event_t evInM2M1[2] = {EVENT_ID0, EVENT_ID1};
        const event_t evWM1M2[2] = {EVENT_ID2, EVENT_ID3};
        const event_t evWM2M1[2] = {EVENT_ID2, EVENT_ID3};
        const event_t evAM_M1[2] = {EVENT_ID0, EVENT_ID1};
        const event_t evAM1_M[2] = {EVENT_ID0, EVENT_ID1};
        const event_t evBM_M1[2] = {EVENT_ID3, EVENT_ID4};
        const event_t evBM1_M[2] = {EVENT_ID3, EVENT_ID4};
        const event_t evMFix[2] = {EVENT_ID0, EVENT_ID1};
        const event_t evFixM[2] = {EVENT_ID0, EVENT_ID1};
        LoadData3DParamsV2<T> l3p{};
        l3p.strideH = 1;
        l3p.strideW = static_cast<uint8_t>(d.stride);
        l3p.filterH = 1;
        l3p.filterW = static_cast<uint8_t>(d.kh);
        l3p.dilationFilterH = 1;
        l3p.dilationFilterW = static_cast<uint8_t>(d.dilation);
        l3p.padList[2] = 0;
        l3p.padList[3] = 0;
        l3p.enTranspose = false;
        l3p.enSmallK = false;
        l3p.padValue = static_cast<T>(0);
        const int64_t inPlane = d.h * d.w;
        const int64_t outPlane = d.oh * d.ow;
        const int64_t yBatchStep = d.c * outPlane;
        WaveDesc curW;
        curW.ci = 0;
        curW.sub = firstSubStart;
        curW.subEnd = (numChCore == 1) ? lastSubEnd : subPerCh;
        curW.bg = firstSubStart / rgGroups;
        curW.rgg = firstSubStart - curW.bg * rgGroups;
        curW.nStart = curW.bg * batchChunk;
        curW.nEnd = MinI64(d.n, curW.nStart + batchChunk);
        curW.bWaves = (curW.nEnd - curW.nStart + bWave - 1) / bWave;
        curW.rg = curW.rgg * rgChunk;
        curW.rgEnd = MinI64(rowGroups, curW.rg + rgChunk);
        curW.wb = 0;
        curW.valid = true;
        CubeVectorTail::Band band{-1, 0, 0, false};
        if constexpr (Bulk3Wave && sizeof(T) == 4)
            band = CubeVectorTail::Select(d, firstSubStart, lastSubEnd, numChCore, rowGroups, rgChunk);
        int64_t cOhStart = curW.rg * d.tileRows;
        int64_t cCurRows = MinI64(d.tileRows, d.oh - cOhStart);
        if (band.Owns(curW.ci, numChCore, curW.rg))
            cCurRows -= CubeVectorTail::kRows;
        int64_t cOhPad = ((cCurRows + 15) / 16) * 16;
        int64_t cIhFirst = 0, cValidInRows = 0;
        uint8_t cPadTop = 0, cPadBot = 0;
        ComputeInputWindow(cOhStart, cCurRows, cIhFirst, cValidInRows, cPadTop, cPadBot);
        uint8_t cPadRight = static_cast<uint8_t>(cPadBot + (cOhPad - cCurRows) * d.stride);
        int64_t cNb = curW.nStart;
        int64_t cCurB = MinI64(bWave, curW.nEnd - cNb);
        LoadWaveDirectL1(l1In0, cFirst, cNb, cCurB, cIhFirst, cValidInRows, inPlane, evInM1M2[0], evInM2M1[0]);
        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
        DataCopy(l1W0, wsW0, DataCopyParams{1, wBlockLen, 0, 0});
        if (d.hasBias)
            DataCopy(l1Bias0, wsBias0, DataCopyParams{1, 2, 0, 0});
        SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
        if constexpr (!Bulk3Wave) {
            if (2 < numChCore)
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(4);
        }
        const int32_t singleMLimit = static_cast<int32_t>((64 / d.kh) * 16);
        bool preloadedL0a0 = false;
        int32_t prevL1H = -1, prevL1W = -1, prevMTotal = -1;
        uint8_t prevPadTop = DwBits::kLowByte, prevPadRight = DwBits::kLowByte;
        // 在 MTE2 等待 AIV 首波权重期间，空闲 MTE1 提前完成首波 FMAT 初始化与 kb=0 装入 L0A0
        if constexpr (sizeof(T) == 4) {
            const int32_t m0 = static_cast<int32_t>(cCurB * cOhPad);
            if ((fp32N32Mode == 1U || fp32N32Mode == 2U) && m0 <= singleMLimit) {
                l3p.l1H = static_cast<uint16_t>(cCurB);
                l3p.l1W = static_cast<uint16_t>(cValidInRows);
                l3p.channelSize = static_cast<uint16_t>(C0);
                l3p.kExtension = static_cast<uint16_t>(d.kh * C0);
                l3p.kStartPt = 0;
                l3p.mExtension = static_cast<uint16_t>(m0);
                l3p.mStartPt = 0;
                l3p.padList[0] = cPadTop;
                l3p.padList[1] = cPadRight;
                WaitFlag<HardEvent::MTE2_MTE1>(evInM2M1[0]);
                WaitFlag<HardEvent::M_MTE1>(evAM_M1[0]);
                LoadData(l0a0, l1In0, l3p);
                SetFlag<HardEvent::MTE1_M>(evAM1_M[0]);
                preloadedL0a0 = true;
                prevL1H = static_cast<int32_t>(cCurB);
                prevL1W = static_cast<int32_t>(cValidInRows);
                prevMTotal = m0;
                prevPadTop = cPadTop;
                prevPadRight = cPadRight;
            }
        }
        WaitFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
        WaitFlag<HardEvent::M_MTE1>(evBM_M1[0]);
        if constexpr (sizeof(T) == 4) {
            if (fp32N32Mode != 0U) {
                LoadFp32N32L0B(fp32N32Mode, l0b0, l1W0, l2p, static_cast<int32_t>(d.kh));
                if (d.hasBias)
                    LoadFp32Bias32(bt0, l1Bias0);
            } else {
                LoadData(l0b0, l1W0, l2p);
                if (d.hasBias)
                    DataCopy(bt0, l1Bias0, DataCopyParams{1, 1, 0, 0});
            }
        } else {
            LoadData(l0b0, l1W0, l2p);
            if (d.hasBias)
                DataCopy(bt0, l1Bias0, DataCopyParams{1, 1, 0, 0});
        }
        SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
        SetFlag<HardEvent::MTE1_M>(evBM1_M[0]);
        bool needWaitB = true;
        const int64_t maxOhPadMr = ((d.tileRows + 15) / 16) * 16;
        const bool useUF = (sizeof(T) == 4) && (fp32N32Mode == 1U) && ((d.oh & 15) == 0) && ((d.ow & 15) == 0) &&
                           ((d.tileRows & 15) == 0) && (bWave * maxOhPadMr <= static_cast<int64_t>(singleMLimit));
        FixpipeParamsV220 fp{};
        fp.nSize = static_cast<uint16_t>(d.ow);
        fp.dstStride = static_cast<uint32_t>(d.ow);
        fp.quantPre = (sizeof(T) == 2) ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        fp.ndNum = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        fp.reluEn = false;
        fp.unitFlag = useUF ? 3U : 0U;
        fp.isChannelSplit = false;
        uint8_t l0aSlot = 0U;
        uint64_t gWave = 0ULL;
        while (curW.valid) {
            const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
            const uint8_t ws = dblW ? static_cast<uint8_t>(curW.ci & 1) : 0U;
            WaveDesc nxtW = curW;
            AdvanceWave(nxtW, batchChunk, bWave, rowGroups, rgChunk, rgGroups, numChCore, subPerCh, lastSubEnd);
            // 末波由 AIV 全权写回。上一波按正常尾波排空，未发布输入槽/权重槽的新事件。
            if constexpr (Bulk3Wave && sizeof(T) == 4) {
                if (nxtW.valid && band.whole && band.Owns(nxtW.ci, numChCore, nxtW.rg)) {
                    // AIV 仍发布全部非空权重批。若唯一被跳过的通道正好开启新批，MTE2 必须消费其 RAW 旗标。
                    if (nxtW.ci != curW.ci) {
                        if (nxtW.ci == 1)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                        else if (nxtW.ci == 4)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                    }
                    nxtW.valid = false;
                }
            }
            const bool chChanging = (!nxtW.valid || nxtW.ci != curW.ci);
            int64_t nOhStart = cOhStart, nCurRows = cCurRows, nOhPad = cOhPad;
            int64_t nIhFirst = cIhFirst, nValidInRows = cValidInRows;
            uint8_t nPadTop = cPadTop, nPadRight = cPadRight;
            int64_t nNb = 0, nCurB = 0;
            if (nxtW.valid) {
                if (nxtW.rg != curW.rg ||
                    band.Owns(nxtW.ci, numChCore, nxtW.rg) != band.Owns(curW.ci, numChCore, curW.rg)) {
                    nOhStart = nxtW.rg * d.tileRows;
                    nCurRows = MinI64(d.tileRows, d.oh - nOhStart);
                    if (band.Owns(nxtW.ci, numChCore, nxtW.rg))
                        nCurRows -= CubeVectorTail::kRows;
                    nOhPad = ((nCurRows + 15) / 16) * 16;
                    uint8_t nPadBot = 0;
                    ComputeInputWindow(nOhStart, nCurRows, nIhFirst, nValidInRows, nPadTop, nPadBot);
                    nPadRight = static_cast<uint8_t>(nPadBot + (nOhPad - nCurRows) * d.stride);
                }
                nNb = nxtW.nStart + nxtW.wb * bWave;
                nCurB = MinI64(bWave, nxtW.nEnd - nNb);
                const uint8_t nbs = bs ^ 1U;
                auto l1Nxt = (nbs == 0U) ? l1In0 : l1In1;
                LoadWaveDirectL1(l1Nxt, cFirst + nxtW.ci, nNb, nCurB, nIhFirst, nValidInRows, inPlane, evInM1M2[nbs],
                                 evInM2M1[nbs]);
                if (chChanging && dblW) {
                    const uint8_t nSlot = static_cast<uint8_t>(nxtW.ci & 1);
                    if constexpr (Bulk3Wave) {
                        if (nxtW.ci == 1)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                        else if (nxtW.ci == 4)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                        WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[nSlot]);
                        DataCopy(nSlot == 0U ? l1W0 : l1W1, wsW0[static_cast<uint64_t>(nxtW.ci) * wMatElemsArg],
                                 DataCopyParams{1, wBlockLen, 0, 0});
                        if (d.hasBias) {
                            DataCopy(nSlot == 0U ? l1Bias0 : l1Bias1, wsBias0[static_cast<uint64_t>(nxtW.ci) * 16ULL],
                                     DataCopyParams{1, 2, 0, 0});
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[nSlot]);
                    } else {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nSlot));
                        WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[nSlot]);
                        DataCopy(nSlot == 0U ? l1W0 : l1W1, nSlot == 0U ? wsW0 : wsW1,
                                 DataCopyParams{1, wBlockLen, 0, 0});
                        if (d.hasBias) {
                            DataCopy(nSlot == 0U ? l1Bias0 : l1Bias1, nSlot == 0U ? wsBias0 : wsBias1,
                                     DataCopyParams{1, 2, 0, 0});
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[nSlot]);
                        if (nxtW.ci + 2 < numChCore) {
                            CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(4U + nSlot));
                        }
                    }
                }
            }
            const int64_t c = cFirst + curW.ci;
            const int32_t c0Stride = static_cast<int32_t>(cCurB * cValidInRows);
            const int32_t mTotal = static_cast<int32_t>(cCurB * cOhPad);
            auto l1Cur = (bs == 0U) ? l1In0 : l1In1;
            auto l0cCur = (bs == 0U) ? l0c0 : l0c1;
            auto l0bCur = (ws == 0U) ? l0b0 : l0b1;
            auto btCur = (ws == 0U) ? bt0 : bt1;
            if (!preloadedL0a0) {
                WaitFlag<HardEvent::MTE2_MTE1>(evInM2M1[bs]);
            }
            if (!useUF) {
                WaitFlag<HardEvent::FIX_M>(evFixM[bs]);
            }
            const int32_t curBI32 = static_cast<int32_t>(cCurB);
            const int32_t validInI32 = static_cast<int32_t>(cValidInRows);
            bool needResetFmat = (curBI32 != prevL1H || validInI32 != prevL1W || mTotal != prevMTotal ||
                                  cPadTop != prevPadTop || cPadRight != prevPadRight);
            if (mTotal > singleMLimit) {
                needResetFmat = true;
                prevMTotal = -1;
            } else if (needResetFmat) {
                prevL1H = curBI32;
                prevL1W = validInI32;
                prevMTotal = mTotal;
                prevPadTop = cPadTop;
                prevPadRight = cPadRight;
            }
            RunKbOuterMmad(l1Cur, l0bCur, l0cCur, l0a0, l0a1, btCur, l3p, evAM_M1, evAM1_M, l0aSlot, wC1I32, owC1I32,
                           relMinI32, relMaxI32, nbToKb, c0Stride, mTotal, curBI32, validInI32, cPadTop, cPadRight,
                           fp32N32Mode, needResetFmat, useUF, &needWaitB, evBM1_M[ws], preloadedL0a0);
            preloadedL0a0 = false;
            if (needWaitB) {
                WaitFlag<HardEvent::MTE1_M>(evBM1_M[ws]);
                needWaitB = false;
            }
            SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[bs]);
            if (chChanging) {
                SetFlag<HardEvent::M_MTE1>(evBM_M1[ws]);
            }
            if (!useUF) {
                SetFlag<HardEvent::M_FIX>(evMFix[bs]);
                WaitFlag<HardEvent::M_FIX>(evMFix[bs]);
            }
            fp.mSize = static_cast<uint16_t>(cCurRows);
            fp.srcStride = static_cast<uint16_t>(mTotal);
            const int64_t yBase = (cNb * d.c + c) * outPlane + cOhStart * d.ow;
            const uint32_t l0cBatchStep = static_cast<uint32_t>(cOhPad * 16);
            for (int64_t bIdx = 0; bIdx < cCurB; ++bIdx) {
                Fixpipe<T, float, CFG_ROW_MAJOR>(yGm[yBase + bIdx * yBatchStep],
                                                 l0cCur[static_cast<uint32_t>(bIdx) * l0cBatchStep], fp);
            }
            if (!useUF) {
                SetFlag<HardEvent::FIX_M>(evFixM[bs]);
            }
            if (nxtW.valid && chChanging) {
                const uint8_t nSlot = static_cast<uint8_t>(nxtW.ci & 1);
                const uint8_t nws = dblW ? nSlot : 0U;
                if constexpr (!Bulk3Wave) {
                    if (!dblW) {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nSlot));
                        WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
                        DataCopy(l1W0, nSlot == 0U ? wsW0 : wsW1, DataCopyParams{1, wBlockLen, 0, 0});
                        if (d.hasBias) {
                            DataCopy(l1Bias0, nSlot == 0U ? wsBias0 : wsBias1, DataCopyParams{1, 2, 0, 0});
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
                        if (nxtW.ci + 2 < numChCore) {
                            CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(4U + nSlot));
                        }
                    }
                }
                WaitFlag<HardEvent::MTE2_MTE1>(evWM2M1[nws]);
                WaitFlag<HardEvent::M_MTE1>(evBM_M1[nws]);
                if constexpr (sizeof(T) == 4) {
                    if (fp32N32Mode != 0U) {
                        LoadFp32N32L0B(fp32N32Mode, nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p,
                                       static_cast<int32_t>(d.kh));
                        if (d.hasBias)
                            LoadFp32Bias32(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1);
                    } else {
                        LoadData(nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p);
                        if (d.hasBias)
                            DataCopy(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1, DataCopyParams{1, 1, 0, 0});
                    }
                } else {
                    LoadData(nws == 0U ? l0b0 : l0b1, nws == 0U ? l1W0 : l1W1, l2p);
                    if (d.hasBias)
                        DataCopy(nws == 0U ? bt0 : bt1, nws == 0U ? l1Bias0 : l1Bias1, DataCopyParams{1, 1, 0, 0});
                }
                SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[nws]);
                SetFlag<HardEvent::MTE1_M>(evBM1_M[nws]);
                needWaitB = true;
            }
            curW = nxtW;
            cOhStart = nOhStart;
            cCurRows = nCurRows;
            cOhPad = nOhPad;
            cIhFirst = nIhFirst;
            cValidInRows = nValidInRows;
            cPadTop = nPadTop;
            cPadRight = nPadRight;
            cNb = nNb;
            cCurB = nCurB;
            ++gWave;
        }
    }

    // 单个 64-lane 半分形中，列 nc 与块内输入 kc 决定唯一的权重列。
    template <int K, int Col, int Seg> __aicore__ static constexpr uint64_t SymWeightMask()
    {
        uint64_t bits = 0;
        for (int lane = 0; lane < 64; ++lane) {
            const int nc = (Seg % 2) * 8 + lane / 8, kc = lane % 8;
            if ((Seg / 2 - 1) * 8 + kc == nc + Col - K / 2)
                bits |= uint64_t(1) << lane;
        }
        return bits;
    }

    template <int K, int Col = 0, int Seg = 0>
    __aicore__ static inline void SeedSymWeightMap(LocalTensor<uint32_t> idx, LocalTensor<float> valid)
    {
        constexpr uint64_t bits = SymWeightMask<K, Col, Seg>();
        if constexpr (bits != 0) {
            uint64_t lanes[2] = {bits, 0};
            constexpr uint32_t off = (Seg / 2) * K * 128 + (Seg % 2) * 64;
            if constexpr (Col != 0)
                Duplicate(idx[off], uint32_t(4 * Col), lanes, 1, 1, 8);
            Duplicate(valid[off], 1.0f, lanes, 1, 1, 8);
        }
        if constexpr (Seg < 7)
            SeedSymWeightMap<K, Col, Seg + 1>(idx, valid);
        else if constexpr (Col + 1 < K) {
            PipeBarrier<PIPE_V>(); // WAW：相邻权重列的掩码落在同一 UB 块。
            SeedSymWeightMap<K, Col + 1, 0>(idx, valid);
        }
    }

    // FP32 CubeV2 1:1 MIX_AIC_1_1 双侧 Zero-TPipe 引擎（支持 rowGroups>=1 & K in {3,5,7}，3-Wave 批量打包）
    // 通道归属由发布阶段的真实右边界决定，普通打包、尾带和异常回算共用此分区。
    __aicore__ static inline int32_t Fp32WeightWave(int64_t channel, int32_t firstEnd, int32_t secondEnd)
    {
        return channel < firstEnd ? 0 : (channel < secondEnd ? 1 : 2);
    }

    __aicore__ __attribute__((noinline)) void
    RunAiv1To1(int64_t cFirst, int64_t numChCore, int64_t firstSubStart, int64_t lastSubEnd, int64_t subPerCh,
               int64_t rgGroups, int64_t rgChunk, int64_t batchChunk, int32_t mergeWidth, int64_t relMin,
               int64_t numSlots, uint64_t wMatElems, uint16_t wBlockLen, GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
               GlobalTensor<float>& wsW, GlobalTensor<float>& wsBias, bool paired)
    {
        if constexpr (sizeof(T) == 4) {
            if ASCEND_IS_AIV {
                xGm.SetGlobalBuffer((__gm__ float*)x);
                wGm.SetGlobalBuffer((__gm__ float*)w);
                bGm.SetGlobalBuffer((__gm__ float*)b);
                yGm.SetGlobalBuffer((__gm__ float*)y);
                const bool hasBias = (d.hasBias != 0);
                const int32_t khI = static_cast<int32_t>(d.kh);
                const int32_t kwI = static_cast<int32_t>(d.kw);
                const int32_t strideI = static_cast<int32_t>(d.stride);
                const int32_t padI = static_cast<int32_t>(d.pad);
                const int32_t dilI = static_cast<int32_t>(d.dilation);
                const int32_t relMinI = static_cast<int32_t>(relMin);
                const int32_t numSlotsI = static_cast<int32_t>(numSlots);
                const int32_t tapsI = khI * kwI;
                const uint32_t wMatU32 = static_cast<uint32_t>(wMatElems);
                const uint64_t wMatBytes = wMatElems * 4ULL;
                const int32_t numChI = static_cast<int32_t>(numChCore);
                const int32_t chunkCh =
                    MinI32(numChI, MaxI32(1, static_cast<int32_t>(DwLimit::kMatrixChunkBytes / wMatBytes)));
                InitSocState();
                AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
                const int32_t c1 = MinI32(numChI, mergeWidth > 1 ? mergeWidth : 1);
                const int32_t c2 = MinI32(numChI, mergeWidth > 1 ? mergeWidth * 2 : 4);
                const int32_t wBegs[3] = {0, c1, c2}, wEnds[3] = {c1, c2, numChI};
                const bool second = paired && GetSubBlockIdx() != 0;
                int32_t localBegin[3], localEnd[3];
                for (int wave = 0; wave < 3; ++wave) {
                    const int middle = paired ? (wBegs[wave] + wEnds[wave] + 1) / 2 : wEnds[wave];
                    localBegin[wave] = second ? middle : wBegs[wave];
                    localEnd[wave] = second ? wEnds[wave] : middle;
                }

                const bool isF32K3S1 =
                    (khI == 3 && kwI == 3 && strideI == 1 && padI == 1 && dilI == 1 && relMinI == -1 && numSlotsI == 4);
                const bool isF32K3S2 =
                    (khI == 3 && kwI == 3 && strideI == 2 && padI == 1 && dilI == 1 && relMinI == -1 && numSlotsI == 5);
                if (isF32K3S1 || isF32K3S2) {
                    // 零表直填快路径：直读 L1 D-Cache 标量权重（免除 MTE2_S 等待气泡），biasBuf + matBuf <= 50 KiB << 64 KiB 免疫 16-bit 截断；
                    // 按 kw=0/1/2 外层分段仅 2 道 PipeBarrier 且零 WAW 冒险
                    LocalTensor<float> biasBuf;
                    if (hasBias)
                        biasBuf = ub.Alloc<float>(static_cast<uint32_t>(chunkCh) * 16U);
                    auto matBuf = ub.Alloc<float>(static_cast<uint32_t>(chunkCh) * wMatU32);
                    bool mte3InFlight = false;
                    for (int32_t wi = 0; wi < 3; ++wi) {
                        if (wBegs[wi] == wEnds[wi])
                            continue;
                        // 同一配对中的空子区间也发布该波旗标；Cube 等待两个生产者均完成 MTE3 写回。
                        const int32_t cb = localBegin[wi], ce = localEnd[wi];
                        for (int32_t subCb = cb; subCb < ce; subCb += chunkCh) {
                            const int32_t curCnt = MinI32(chunkCh, ce - subCb);
                            if (mte3InFlight) {
                                // WAR 保护：等上一批 wsW/wsBias MTE3 读完再覆写 matBuf/biasBuf
                                WaitFlag<HardEvent::MTE3_V>(0);
                                mte3InFlight = false;
                            }
                            Duplicate(matBuf, 0.0f, static_cast<uint32_t>(curCnt) * wMatU32);
                            PipeBarrier<PIPE_V>();
                            if (isF32K3S1) {
                                uint64_t mBit7[2] = {DwBits::kLaneSeven, 0ULL};
                                uint64_t mKw0[2] = {DwBits::kLeftDiagonal, 0ULL};
                                uint64_t mKw1[2] = {DwBits::kMainDiagonal, 0ULL};
                                uint64_t mKw2[2] = {DwBits::kRightDiagonal, 0ULL};
                                uint64_t mBit56[2] = {DwBits::kLaneFiftySix, 0ULL};
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const int64_t wBase = (cFirst + subCb + ciRel) * 9;
                                    const uint32_t chM = static_cast<uint32_t>(ciRel) * 1536U;
                                    for (uint32_t kh = 0U; kh < 3U; ++kh) {
                                        const float w0 = wGm.GetValue(wBase + static_cast<int64_t>(kh * 3U));
                                        const uint32_t kOff = chM + kh * 128U;
                                        Duplicate(matBuf[kOff], w0, mBit7, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 384U], w0, mKw0, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 384U + 64U], w0, mBit7, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U + 64U], w0, mKw0, 1, 1, 8);
                                    }
                                }
                                PipeBarrier<PIPE_V>();
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const int64_t wBase = (cFirst + subCb + ciRel) * 9;
                                    const uint32_t chM = static_cast<uint32_t>(ciRel) * 1536U;
                                    for (uint32_t kh = 0U; kh < 3U; ++kh) {
                                        const float w1 = wGm.GetValue(wBase + static_cast<int64_t>(kh * 3U + 1U));
                                        const uint32_t kOff = chM + kh * 128U;
                                        Duplicate(matBuf[kOff + 384U], w1, mKw1, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U + 64U], w1, mKw1, 1, 1, 8);
                                    }
                                }
                                PipeBarrier<PIPE_V>();
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const int64_t wBase = (cFirst + subCb + ciRel) * 9;
                                    const uint32_t chM = static_cast<uint32_t>(ciRel) * 1536U;
                                    for (uint32_t kh = 0U; kh < 3U; ++kh) {
                                        const float w2 = wGm.GetValue(wBase + static_cast<int64_t>(kh * 3U + 2U));
                                        const uint32_t kOff = chM + kh * 128U;
                                        Duplicate(matBuf[kOff + 384U], w2, mKw2, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U], w2, mBit56, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U + 64U], w2, mKw2, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 1152U + 64U], w2, mBit56, 1, 1, 8);
                                    }
                                }
                            } else {
                                uint64_t mBit7[2] = {DwBits::kLaneSeven, 0ULL};
                                uint64_t mK0A[2] = {DwBits::kStrideTwoLeftLow, 0ULL};
                                uint64_t mK0B[2] = {DwBits::kStrideTwoLeftHigh, 0ULL};
                                uint64_t mK1A[2] = {DwBits::kStrideTwoCenterLow, 0ULL};
                                uint64_t mK1B[2] = {DwBits::kStrideTwoCenterHigh, 0ULL};
                                uint64_t mK2A[2] = {DwBits::kStrideTwoRightLow, 0ULL};
                                uint64_t mK2B[2] = {DwBits::kStrideTwoRightHigh, 0ULL};
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const int64_t wBase = (cFirst + subCb + ciRel) * 9;
                                    const uint32_t chM = static_cast<uint32_t>(ciRel) * 1920U;
                                    for (uint32_t kh = 0U; kh < 3U; ++kh) {
                                        const float w0 = wGm.GetValue(wBase + static_cast<int64_t>(kh * 3U));
                                        const uint32_t kOff = chM + kh * 128U;
                                        Duplicate(matBuf[kOff], w0, mBit7, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 384U], w0, mK0A, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U], w0, mK0B, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U + 64U], w0, mBit7, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 1152U + 64U], w0, mK0A, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 1536U + 64U], w0, mK0B, 1, 1, 8);
                                    }
                                }
                                PipeBarrier<PIPE_V>();
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const int64_t wBase = (cFirst + subCb + ciRel) * 9;
                                    const uint32_t chM = static_cast<uint32_t>(ciRel) * 1920U;
                                    for (uint32_t kh = 0U; kh < 3U; ++kh) {
                                        const float w1 = wGm.GetValue(wBase + static_cast<int64_t>(kh * 3U + 1U));
                                        const uint32_t kOff = chM + kh * 128U;
                                        Duplicate(matBuf[kOff + 384U], w1, mK1A, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U], w1, mK1B, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 1152U + 64U], w1, mK1A, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 1536U + 64U], w1, mK1B, 1, 1, 8);
                                    }
                                }
                                PipeBarrier<PIPE_V>();
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const int64_t wBase = (cFirst + subCb + ciRel) * 9;
                                    const uint32_t chM = static_cast<uint32_t>(ciRel) * 1920U;
                                    for (uint32_t kh = 0U; kh < 3U; ++kh) {
                                        const float w2 = wGm.GetValue(wBase + static_cast<int64_t>(kh * 3U + 2U));
                                        const uint32_t kOff = chM + kh * 128U;
                                        Duplicate(matBuf[kOff + 384U], w2, mK2A, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 768U], w2, mK2B, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 1152U + 64U], w2, mK2A, 1, 1, 8);
                                        Duplicate(matBuf[kOff + 1536U + 64U], w2, mK2B, 1, 1, 8);
                                    }
                                }
                            }
                            ResetMask();
                            if (hasBias) {
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const float bv = bGm.GetValue(cFirst + subCb + ciRel);
                                    Duplicate(biasBuf[static_cast<uint32_t>(ciRel) * 16U], bv, 16U);
                                }
                            }
                            SetFlag<HardEvent::V_MTE3>(0);
                            WaitFlag<HardEvent::V_MTE3>(0);
                            DataCopy(wsW[static_cast<uint64_t>(subCb) * wMatElems], matBuf,
                                     DataCopyParams{1,
                                                    static_cast<uint16_t>(static_cast<uint32_t>(curCnt) *
                                                                          static_cast<uint32_t>(wBlockLen)),
                                                    0, 0});
                            if (hasBias) {
                                DataCopy(
                                    wsBias[static_cast<uint64_t>(subCb) * 16ULL], biasBuf,
                                    DataCopyParams{1, static_cast<uint16_t>(static_cast<uint32_t>(curCnt) * 2U), 0, 0});
                            }
                            if (subCb + curCnt < numChI) {
                                SetFlag<HardEvent::MTE3_V>(0);
                                mte3InFlight = true;
                            }
                        }
                        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                    }
                    if (mte3InFlight)
                        WaitFlag<HardEvent::MTE3_V>(0); // WAR：最后一个本地子区间也需归还权重 UB。

                } else {
                    // 全部 Duplicate 目标（idxUb + wMaskUb + biasBuf <= 50KB << 64KB）置顶免疫 16-bit 截断别名
                    auto idxUb = ub.Alloc<uint32_t>(wMatU32);
                    auto wMaskUb = ub.Alloc<float>(wMatU32);
                    LocalTensor<float> biasBuf;
                    if (hasBias)
                        biasBuf = ub.Alloc<float>(static_cast<uint32_t>(chunkCh) * 16U);
                    auto matBuf = ub.Alloc<float>(static_cast<uint32_t>(chunkCh) * wMatU32);
                    const uint32_t wRawAl = ((static_cast<uint32_t>(numChI * tapsI) + 7U) / 8U) * 8U;
                    auto wRawUb = ub.Alloc<float>(wRawAl);
                    LocalTensor<float> bRawUb;
                    if (hasBias)
                        bRawUb = ub.Alloc<float>(((static_cast<uint32_t>(numChI) + 7U) / 8U) * 8U);
                    DataCopyPad(wRawUb, wGm[cFirst * static_cast<int64_t>(tapsI)],
                                DataCopyExtParams{1U, static_cast<uint32_t>(numChI * tapsI) * 4U, 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
                    if (hasBias) {
                        DataCopyPad(bRawUb, bGm[cFirst],
                                    DataCopyExtParams{1U, static_cast<uint32_t>(numChI) * 4U, 0U, 0U, 0U},
                                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
                        SetFlag<HardEvent::MTE2_S>(0); // RAW：bRawUb 供后续 Scalar 读取偏置
                    }
                    SetFlag<HardEvent::MTE2_V>(0); // RAW：wRawUb 供后续 Gather 读取权重
                    Duplicate(idxUb, 0U, wMatU32);
                    Duplicate(wMaskUb, 0.0f, wMatU32);
                    if (strideI == 1 && dilI == 1 && kwI == khI && padI == kwI / 2 && relMinI == -1 && numSlotsI == 4 &&
                        (kwI == 5 || kwI == 7)) {
                        PipeBarrier<PIPE_V>(); // WAW：清零完成后按掩码填入有效权重位置。
                        if (kwI == 5)
                            SeedSymWeightMap<5>(idxUb, wMaskUb);
                        else
                            SeedSymWeightMap<7>(idxUb, wMaskUb);
                        PipeBarrier<PIPE_V>(); // RAW：纵向复制读取首行的索引和掩码。
                    } else {
                        SetFlag<HardEvent::V_S>(0);
                        WaitFlag<HardEvent::V_S>(0);
                        for (int32_t nc = 0; nc < 16; ++nc) {
                            for (int32_t kw = 0; kw < kwI; ++kw) {
                                const int32_t relIw = nc * strideI + kw * dilI - padI;
                                const int32_t relKb = (relIw >= 0) ? (relIw >> 3) : -(((-relIw) + 7) >> 3);
                                const int32_t sl = relKb - relMinI;
                                if (sl >= 0 && sl < numSlotsI) {
                                    const int32_t kc = relIw - (relKb << 3);
                                    const uint32_t p0 = static_cast<uint32_t>((sl * khI) * 128 + nc * 8 + kc);
                                    idxUb.SetValue(p0, static_cast<uint32_t>(kw * 4));
                                    wMaskUb.SetValue(p0, 1.0f);
                                }
                            }
                        }
                        SetFlag<HardEvent::S_V>(0);
                        WaitFlag<HardEvent::S_V>(0);
                    }
                    if (khI > 1) {
                        auto idxI32 = idxUb.template ReinterpretCast<int32_t>();
                        const uint8_t slRep = static_cast<uint8_t>(numSlotsI);
                        const uint8_t khBlk = static_cast<uint8_t>(khI * 16);
                        const uint16_t khGap = static_cast<uint16_t>((khI - 1) * 16);
                        for (int32_t kh = 1; kh < khI; ++kh) {
                            const uint32_t off = static_cast<uint32_t>(kh) * 128U;
                            Adds(idxI32[off], idxI32[0], kh * kwI * 4, 64ULL, slRep,
                                 UnaryRepeatParams{1, 1, khBlk, khBlk});
                            Adds(idxI32[off + 64U], idxI32[64], kh * kwI * 4, 64ULL, slRep,
                                 UnaryRepeatParams{1, 1, khBlk, khBlk});
                            DataCopy(wMaskUb[off], wMaskUb[0],
                                     DataCopyParams{static_cast<uint16_t>(numSlotsI), 16U, khGap, khGap});
                        }
                        ResetMask();
                        PipeBarrier<PIPE_V>();
                    }
                    WaitFlag<HardEvent::MTE2_V>(0);
                    if (hasBias) {
                        WaitFlag<HardEvent::MTE2_S>(0);
                    }
                    bool mte3InFlight = false;
                    for (int32_t wi = 0; wi < 3; ++wi) {
                        if (wBegs[wi] == wEnds[wi])
                            continue;
                        // 同一配对中的空子区间也发布该波旗标；Cube 等待两个生产者均完成 MTE3 写回。
                        const int32_t cb = localBegin[wi], ce = localEnd[wi];
                        for (int32_t subCb = cb; subCb < ce; subCb += chunkCh) {
                            const int32_t curCnt = MinI32(chunkCh, ce - subCb);
                            if (mte3InFlight) {
                                WaitFlag<HardEvent::MTE3_V>(0);
                                mte3InFlight = false;
                            }
                            for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                const uint32_t chWBytes = static_cast<uint32_t>((subCb + ciRel) * tapsI) * 4U;
                                Gather(matBuf[static_cast<uint32_t>(ciRel) * wMatU32], wRawUb, idxUb, chWBytes,
                                       wMatU32);
                            }
                            PipeBarrier<PIPE_V>();
                            for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                const uint32_t mOff = static_cast<uint32_t>(ciRel) * wMatU32;
                                Mul(matBuf[mOff], matBuf[mOff], wMaskUb, wMatU32);
                            }
                            if (hasBias) {
                                for (int32_t ciRel = 0; ciRel < curCnt; ++ciRel) {
                                    const float bv = bRawUb.GetValue(static_cast<uint32_t>(subCb + ciRel));
                                    Duplicate(biasBuf[static_cast<uint32_t>(ciRel) * 16U], bv, 16U);
                                }
                            }
                            SetFlag<HardEvent::V_MTE3>(0);
                            WaitFlag<HardEvent::V_MTE3>(0);
                            DataCopy(wsW[static_cast<uint64_t>(subCb) * wMatElems], matBuf,
                                     DataCopyParams{1,
                                                    static_cast<uint16_t>(static_cast<uint32_t>(curCnt) *
                                                                          static_cast<uint32_t>(wBlockLen)),
                                                    0, 0});
                            if (hasBias) {
                                DataCopy(
                                    wsBias[static_cast<uint64_t>(subCb) * 16ULL], biasBuf,
                                    DataCopyParams{1, static_cast<uint16_t>(static_cast<uint32_t>(curCnt) * 2U), 0, 0});
                            }
                            if (subCb + curCnt < numChI) {
                                SetFlag<HardEvent::MTE3_V>(0);
                                mte3InFlight = true;
                            }
                        }
                        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                    }
                    if (mte3InFlight)
                        WaitFlag<HardEvent::MTE3_V>(0); // WAR：最后一个本地子区间也需归还权重 UB。
                }
                const int64_t rowGroups = (d.oh + d.tileRows - 1) / d.tileRows;
                const auto band = CubeVectorTail::Select(d, firstSubStart, lastSubEnd, numChCore, rowGroups, rgChunk);
                const int lastWave = Fp32WeightWave(numChI - 1, c1, c2);
                const bool ownsTail = localBegin[lastWave] < localEnd[lastWave] && localEnd[lastWave] == numChI;
                if (band.group >= 0 && ownsTail) {
                    CubeVectorTail::Compute(d, cFirst + numChCore - 1, band.begin, band.rows, xGm, wGm, bGm, yGm);
                }
            }
        }
    }

    // - 适用条件：FP32, stride=1, dilation=1, pad=SymK/2, rowGroups=1, N>=2, H%16==0, 16<=H<=64, W%16==0, H*W<=65535
    // - 核心数据流：将跨 8MB batch-strided 的 4x16KiB 碎读写融合为 1 条 64KiB 连续 Nd2Nz + 1 次多通道 Load3D + 4-Phase N=32 mad + 1 条 Fixpipe(ndNum=G)
    struct Fp32ChWave {
        int64_t ciGrp, ciEnd, bg, nOff, aLo, aHi;
        bool valid;
    };

    __aicore__ static inline void SeekFp32ChWave(Fp32ChWave& cw, int64_t numChCore, int64_t batchGroups,
                                                 int64_t firstSubStart, int64_t lastSubEnd, int64_t maxGI64)
    {
        while (cw.ciGrp < numChCore) {
            cw.ciEnd = MinI64(numChCore, cw.ciGrp + maxGI64);
            while (cw.bg < batchGroups) {
                const int64_t lo = (cw.ciGrp == 0 && cw.bg < firstSubStart) ? 1 : cw.ciGrp;
                const int64_t hi = (cw.ciEnd == numChCore && cw.bg >= lastSubEnd) ? (numChCore - 1) : cw.ciEnd;
                if (lo < hi) {
                    cw.aLo = lo;
                    cw.aHi = hi;
                    cw.valid = true;
                    return;
                }
                ++cw.bg;
            }
            cw.ciGrp += maxGI64;
            cw.bg = 0;
            cw.nOff = 0;
        }
        cw.valid = false;
    }

    __aicore__ static inline void NextFp32ChWave(Fp32ChWave& cw, int64_t numChCore, int64_t batchGroups,
                                                 int64_t batchChunk, int64_t firstSubStart, int64_t lastSubEnd,
                                                 int64_t maxGI64)
    {
        if (!cw.valid)
            return;
        ++cw.nOff;
        if (cw.nOff < batchChunk)
            return;
        cw.nOff = 0;
        ++cw.bg;
        SeekFp32ChWave(cw, numChCore, batchGroups, firstSubStart, lastSubEnd, maxGI64);
    }

    __aicore__ static inline int32_t ComputeFp32ChMergeMaxG(int32_t kernel, const DepthwiseConv2DTilingData& dArg,
                                                            int64_t numChCore, int64_t batchGroups,
                                                            int64_t firstSubStart, int64_t lastSubEnd, int64_t wC1,
                                                            int64_t owC1)
    {
        const int64_t inPlane = dArg.h * dArg.w;
        if (numChCore < 2 || (kernel == 3 && dArg.n < 2) || dArg.h != dArg.oh || dArg.w != dArg.ow ||
            (dArg.h & 15) != 0 || dArg.h < 16 || dArg.h > 64 || inPlane > DwLimit::kMaxField16 || wC1 < 4 ||
            (wC1 & 1) != 0 || owC1 != (wC1 >> 1)) {
            return 0;
        }
        const uint64_t wMatBytes = static_cast<uint64_t>(4 * kernel) * 512ULL;
        const uint64_t chL0bBytes = static_cast<uint64_t>(8 * kernel) * 512ULL;
        const uint64_t l0bLim = DecodeL0bBytes(dArg.tileWidth);
        const uint64_t l1Lim = DecodeL1LimitBytes(dArg.tileWidth);
        const int32_t capG = (kernel == 3) ? 4 : 3;
        const int32_t maxCand = (numChCore < capG) ? static_cast<int32_t>(numChCore) : capG;
        const bool multiBg = (batchGroups > 1 || firstSubStart != 0 || lastSubEnd != 1);
        const int32_t minG = multiBg ? 3 : 2;
        for (int32_t candG = maxCand; candG >= minG; --candG) {
            const uint64_t mL0aSlot = static_cast<uint64_t>(candG * dArg.h) * static_cast<uint64_t>(kernel * 8) * 4ULL;
            const uint64_t mL0bTot = static_cast<uint64_t>(candG) * chL0bBytes;
            const uint64_t mL0cSlot = static_cast<uint64_t>(candG * owC1 * dArg.h) * 64ULL;
            const uint64_t mBtTot = static_cast<uint64_t>(candG) * 128ULL;
            const uint64_t mL1Slot = ((static_cast<uint64_t>(candG * wC1 * dArg.h) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t mL1Tot = 2ULL * mL1Slot + static_cast<uint64_t>(numChCore) * (wMatBytes + 64ULL) + 8192ULL;
            if (mL0aSlot <= 32768ULL && mL0bTot <= l0bLim && mL0cSlot <= 65536ULL && mBtTot <= 1024ULL &&
                mL1Tot <= l1Lim) {
                return candG;
            }
        }
        return 0;
    }

    // 各阶段占用不同 L1 区段。MTE3→MTE2 保护 GM 权重 RAW，MTE2→MTE1 保护 L1 RAW。
    template <int32_t SymK>
    __aicore__ static inline void EnqueueFp32GroupWeights(uint16_t flag, int64_t start, int64_t end,
                                                          GlobalTensor<float>& wsW, GlobalTensor<float>& wsBias,
                                                          LocalTensor<float>& l1WBase, LocalTensor<float>& l1BBase,
                                                          bool hasBias)
    {
        constexpr uint64_t WMAT_ELEMS = 4U * SymK * 128U;
        constexpr uint16_t W_BLK_LEN = 4U * SymK * 16U;
        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(flag);
        const uint16_t count = static_cast<uint16_t>(end - start);
        const uint64_t offset = static_cast<uint64_t>(start) * WMAT_ELEMS;
        DataCopy(l1WBase[offset], wsW[offset], DataCopyParams{1, static_cast<uint16_t>(count * W_BLK_LEN), 0, 0});
        if (hasBias) {
            const uint64_t biasOffset = static_cast<uint64_t>(start) * 16ULL;
            DataCopy(l1BBase[biasOffset], wsBias[biasOffset],
                     DataCopyParams{1, static_cast<uint16_t>(count * 2U), 0, 0});
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

    template <int32_t SymK>
    __aicore__ __attribute__((noinline)) void
    RunAicFp32ChMerge(int64_t cFirst, int64_t numChCore, int64_t firstSubStart, int64_t lastSubEnd, int64_t batchGroups,
                      int64_t batchChunk, int32_t wC1, int32_t owC1, int32_t maxG, GM_ADDR x, GM_ADDR y,
                      GlobalTensor<float>& wsW, GlobalTensor<float>& wsBias)
    {
        if constexpr (sizeof(T) == 4) {
            if ASCEND_IS_AIC {
                constexpr uint16_t K_VAL = static_cast<uint16_t>(SymK * 8);
                constexpr uint16_t WMAT_FRAC = static_cast<uint16_t>(4 * SymK);
                constexpr uint16_t W_BLK_LEN = static_cast<uint16_t>(WMAT_FRAC * 16);
                constexpr uint64_t WMAT_ELEMS = static_cast<uint64_t>(WMAT_FRAC) * 128ULL;
                constexpr uint32_t S1 = static_cast<uint32_t>(SymK) * 128U;
                constexpr uint32_t S2 = 2U * S1;
                constexpr uint32_t W31 = 4U * S1;
                constexpr uint32_t W20 = 6U * S1;
                constexpr uint32_t CH_L0B_ELEMS = 8U * S1;
                constexpr uint8_t PAD_VAL = static_cast<uint8_t>(SymK / 2);
                const bool hasBias = (d.hasBias != 0);
                const int64_t H = d.h;
                const int64_t W = d.w;
                const int64_t N = d.n;
                const int64_t plane = H * W;
                const int64_t batchStep = d.c * plane;
                const uint16_t hU16 = static_cast<uint16_t>(H);
                const uint32_t h16 = static_cast<uint32_t>(H * 16);
                const uint32_t hKVal = static_cast<uint32_t>(H) * static_cast<uint32_t>(K_VAL);
                const uint32_t chL0cElems = static_cast<uint32_t>(owC1) * h16;
                const bool oddOw = ((owC1 & 1) != 0);
                const uint64_t l1SlotBytes =
                    ((static_cast<uint64_t>(maxG * wC1 * H) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                const uint64_t l1SlotElems = l1SlotBytes >> 2;
                const uint32_t l0cSlotElems = static_cast<uint32_t>(maxG) * chL0cElems;
                AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
                auto l1InBase = l1Alloc.Alloc<TPosition::A1, float>(static_cast<uint32_t>(2ULL * l1SlotElems));
                auto l1WBase = l1Alloc.Alloc<TPosition::B1, float>(
                    static_cast<uint32_t>(static_cast<uint64_t>(numChCore) * WMAT_ELEMS));
                auto l0aBase = l0aAlloc.Alloc<TPosition::A2, float>(16384U);
                auto l0bBase = l0bAlloc.Alloc<TPosition::B2, float>(static_cast<uint32_t>(maxG) * CH_L0B_ELEMS);
                auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
                auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
                auto l0a0 = l0aBase, l0a1 = l0aBase[8192U];
                auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
                LocalTensor<float> l1BBase, btBase;
                uint64_t btBaseAddr = 0ULL;
                if (hasBias) {
                    l1BBase = l1Alloc.Alloc<TPosition::C1, float>(static_cast<uint32_t>(numChCore) * 16U + 16U);
                    AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                    btBase = btAlloc.Alloc<TPosition::C2, float>(static_cast<uint32_t>(maxG) * 32U);
                    btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
                }
                __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
                __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
                __ca__ float* const l0aPtr0 = reinterpret_cast<__ca__ float*>(l0a0.GetPhyAddr());
                __ca__ float* const l0aPtr1 = reinterpret_cast<__ca__ float*>(l0a1.GetPhyAddr());
                __cb__ float* const l0bPtr = reinterpret_cast<__cb__ float*>(l0bBase.GetPhyAddr());
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                xGm.SetGlobalBuffer((__gm__ float*)x);
                yGm.SetGlobalBuffer((__gm__ float*)y);
                if (d.streamCubeInput != 0U) {
                    xGm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
                }
                LoadData2DParams l2p{};
                l2p.startIndex = 0;
                // 普通 N16 MAD 仅读槽 0..2；槽 3 在 W31 的 N32 交织搬运中直接从 L1 读取。
                l2p.repeatTimes = static_cast<uint8_t>(3 * SymK);
                l2p.srcStride = 1;
                l2p.dstGap = 0;
                l2p.ifTranspose = false;
                LoadData3DParamsV2<float> l3p{};
                l3p.l1W = hU16;
                l3p.channelSize = 8;
                l3p.kExtension = K_VAL;
                l3p.strideH = 1;
                l3p.strideW = 1;
                l3p.filterH = 1;
                l3p.filterW = static_cast<uint8_t>(SymK);
                l3p.dilationFilterH = 1;
                l3p.dilationFilterW = 1;
                l3p.padList[0] = PAD_VAL;
                l3p.padList[1] = PAD_VAL;
                l3p.padList[2] = 0;
                l3p.padList[3] = 0;
                l3p.enTranspose = false;
                l3p.enSmallK = false;
                l3p.padValue = 0.0f;
                FixpipeParamsV220 fp{};
                fp.mSize = hU16;
                fp.nSize = static_cast<uint16_t>(W);
                fp.srcStride = hU16;
                fp.dstStride = static_cast<uint32_t>(W);
                fp.quantPre = QuantMode_t::NoQuant;
                fp.reluEn = false;
                fp.unitFlag = 0U;
                fp.isChannelSplit = false;
                const int64_t maxGI64 = static_cast<int64_t>(maxG);
                Fp32ChWave curW{0, 0, 0, 0, 0, 0, false};
                SeekFp32ChWave(curW, numChCore, batchGroups, firstSubStart, lastSubEnd, maxGI64);
                Fp32ChWave nxtW = curW;
                NextFp32ChWave(nxtW, numChCore, batchGroups, batchChunk, firstSubStart, lastSubEnd, maxGI64);
                Fp32ChWave pfW = nxtW;
                NextFp32ChWave(pfW, numChCore, batchGroups, batchChunk, firstSubStart, lastSubEnd, maxGI64);
                if (curW.valid) {
                    const int32_t g0 = static_cast<int32_t>(curW.aHi - curW.aLo);
                    const int64_t n0 = curW.bg * batchChunk + curW.nOff;
                    Nd2NzParams np0{};
                    np0.ndNum = 1;
                    np0.nValue = static_cast<uint16_t>(g0 * H);
                    np0.dValue = static_cast<uint16_t>(W);
                    np0.srcDValue = static_cast<uint16_t>(W);
                    np0.dstNzC0Stride = static_cast<uint16_t>(g0 * H);
                    np0.dstNzNStride = 1;
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    DataCopy(l1In0, xGm[n0 * batchStep + (cFirst + curW.aLo) * plane], np0);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }
                if (nxtW.valid) {
                    const int32_t g1 = static_cast<int32_t>(nxtW.aHi - nxtW.aLo);
                    const int64_t n1 = nxtW.bg * batchChunk + nxtW.nOff;
                    Nd2NzParams np1{};
                    np1.ndNum = 1;
                    np1.nValue = static_cast<uint16_t>(g1 * H);
                    np1.dValue = static_cast<uint16_t>(W);
                    np1.srcDValue = static_cast<uint16_t>(W);
                    np1.dstNzC0Stride = static_cast<uint16_t>(g1 * H);
                    np1.dstNzNStride = 1;
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    DataCopy(l1In1, xGm[n1 * batchStep + (cFirst + nxtW.aLo) * plane], np1);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
                int64_t readyEnd = MinI64(numChCore, maxGI64);
                EnqueueFp32GroupWeights<SymK>(0, 0, readyEnd, wsW, wsBias, l1WBase, l1BBase, hasBias);
                bool pendingWeights = true;
                int64_t loadedCiGrp = -1;
                bool needWaitB = false;
                int32_t fmatGCnt = 0;
                uint8_t l0aSlot = 0U;
                uint64_t gWave = 0ULL;
                while (curW.valid) {
                    if (curW.ciGrp != loadedCiGrp) {
                        if (pendingWeights) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            pendingWeights = false;
                        }
                        // WAR 保护：等上一通道组最后一条 mad 读完 L0B/BT 后再覆写
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                        const int32_t grpCnt = static_cast<int32_t>(curW.ciEnd - curW.ciGrp);
                        for (int32_t g = 0; g < grpCnt; ++g) {
                            LoadFp32N32L0B(1U, l0bBase[static_cast<uint32_t>(g) * CH_L0B_ELEMS],
                                           l1WBase[static_cast<uint64_t>(curW.ciGrp + g) * WMAT_ELEMS], l2p, SymK);
                            if (hasBias) {
                                LoadFp32Bias32(btBase[static_cast<uint32_t>(g) * 32U],
                                               l1BBase[static_cast<uint32_t>(curW.ciGrp + g) * 16U]);
                            }
                        }
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
                        needWaitB = true;
                        loadedCiGrp = curW.ciGrp;
                    }
                    const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                    const int32_t gCnt = static_cast<int32_t>(curW.aHi - curW.aLo);
                    const int32_t cOff = static_cast<int32_t>(curW.aLo - curW.ciGrp);
                    const int64_t curN = curW.bg * batchChunk + curW.nOff;
                    const bool grpChanging = (!nxtW.valid || nxtW.ciGrp != curW.ciGrp);
                    const uint16_t mTotalU16 = static_cast<uint16_t>(gCnt * H);
                    const uint64_t l1KbStep = static_cast<uint64_t>(mTotalU16) * 8ULL;
                    l3p.l1H = static_cast<uint16_t>(gCnt);
                    l3p.mExtension = mTotalU16;
                    fp.ndNum = static_cast<uint16_t>(gCnt);
                    fp.srcNdStride = (gCnt > 1) ? static_cast<uint16_t>(owC1 * (H >> 4)) : 0U;
                    fp.dstNdStride = (gCnt > 1) ? static_cast<uint16_t>(plane) : 0U;
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    auto l1Cur = bs ? l1In1 : l1In0;
                    auto l0cCur = bs ? l0c1 : l0c0;
                    __cbuf__ float* const l1BaseP = reinterpret_cast<__cbuf__ float*>(l1Cur.GetPhyAddr());
                    __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                    uint8_t curA = l0aSlot;
                    int32_t loadRem = wC1 - 1;
                    DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                    if (fmatGCnt != gCnt) {
                        LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
                        fmatGCnt = gCnt;
                    } else {
                        Load3dFp32Fast(curA ? l0aPtr1 : l0aPtr0, l1BaseP, K_VAL, mTotalU16, 1U,
                                       static_cast<uint8_t>(SymK), 1U);
                    }
                    DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                    for (int32_t kb = 0; kb < wC1; kb += 4) {
                        const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                        const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 1;
                        DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1BaseP + static_cast<uint64_t>(nxtKb) * l1KbStep,
                                       K_VAL, mTotalU16, 1U, static_cast<uint8_t>(SymK), 1U);
                        DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        --loadRem;
                        DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                        if (needWaitB) {
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
                            needWaitB = false;
                        }
                        __ca__ float* const aP = curA ? l0aPtr1 : l0aPtr0;
                        const uint32_t nbEven = static_cast<uint32_t>(kb >> 1);
                        for (int32_t g = 0; g < gCnt; ++g) {
                            const uint32_t lg = static_cast<uint32_t>(cOff + g);
                            __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems + nbEven * h16;
                            __ca__ float* const aG = aP + static_cast<uint32_t>(g) * hKVal;
                            __cb__ float* const bG = l0bPtr + lg * CH_L0B_ELEMS;
                            const uint64_t btG = btBaseAddr + static_cast<uint64_t>(lg) * 128ULL;
                            if (nbEven > 0U) {
                                if (hasBias)
                                    mad(cG - h16, aG, bG + W31, btG, hU16, K_VAL, 32, 0, false, true, false);
                                else
                                    mad(cG - h16, aG, bG + W31, hU16, K_VAL, 32, 0, false, false, true);
                            } else {
                                if (hasBias)
                                    mad(cG, aG, bG + S1, btG, hU16, K_VAL, 16, 0, false, true, false);
                                else
                                    mad(cG, aG, bG + S1, hU16, K_VAL, 16, 0, false, false, true);
                            }
                        }
                        DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                        curA = nxtA;
                    }
                    PipeBarrier<PIPE_M>();
                    for (int32_t kb = 1; kb < wC1; kb += 4) {
                        const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                        const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 2;
                        DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1BaseP + static_cast<uint64_t>(nxtKb) * l1KbStep,
                                       K_VAL, mTotalU16, 1U, static_cast<uint8_t>(SymK), 1U);
                        DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        --loadRem;
                        DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                        __ca__ float* const aP = curA ? l0aPtr1 : l0aPtr0;
                        const int32_t nbEven = kb >> 1;
                        const bool full32 = (nbEven + 2 < owC1) || (oddOw && nbEven + 1 < owC1);
                        for (int32_t g = 0; g < gCnt; ++g) {
                            const uint32_t lg = static_cast<uint32_t>(cOff + g);
                            __cc__ float* const cG =
                                l0cPtr + static_cast<uint32_t>(g) * chL0cElems + static_cast<uint32_t>(nbEven) * h16;
                            __ca__ float* const aG = aP + static_cast<uint32_t>(g) * hKVal;
                            __cb__ float* const bG = l0bPtr + lg * CH_L0B_ELEMS;
                            if (full32) {
                                mad(cG, aG, bG + W20, hU16, K_VAL, 32, 0, false, false, false);
                            } else {
                                mad(cG, aG, bG + S2, hU16, K_VAL, 16, 0, false, false, false);
                                if (nbEven + 1 < owC1) {
                                    const uint64_t btG = btBaseAddr + static_cast<uint64_t>(lg) * 128ULL;
                                    if (hasBias)
                                        mad(cG + h16, aG, bG, btG, hU16, K_VAL, 16, 0, false, true, false);
                                    else
                                        mad(cG + h16, aG, bG, hU16, K_VAL, 16, 0, false, false, true);
                                }
                            }
                        }
                        DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                        curA = nxtA;
                    }
                    PipeBarrier<PIPE_M>();
                    for (int32_t kb = 2; kb < wC1; kb += 4) {
                        const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                        const int32_t nxtKb = (kb + 4 < wC1) ? (kb + 4) : 3;
                        DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1BaseP + static_cast<uint64_t>(nxtKb) * l1KbStep,
                                       K_VAL, mTotalU16, 1U, static_cast<uint8_t>(SymK), 1U);
                        DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        if (--loadRem == 0) {
                            DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                            if (pfW.valid) {
                                const int32_t pfG = static_cast<int32_t>(pfW.aHi - pfW.aLo);
                                const int64_t pfN = pfW.bg * batchChunk + pfW.nOff;
                                Nd2NzParams npP{};
                                npP.ndNum = 1;
                                npP.nValue = static_cast<uint16_t>(pfG * H);
                                npP.dValue = static_cast<uint16_t>(W);
                                npP.srcDValue = static_cast<uint16_t>(W);
                                npP.dstNzC0Stride = static_cast<uint16_t>(pfG * H);
                                npP.dstNzNStride = 1;
                                DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                                DataCopy(l1Cur, xGm[pfN * batchStep + (cFirst + pfW.aLo) * plane], npP);
                                DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                                NextFp32ChWave(pfW, numChCore, batchGroups, batchChunk, firstSubStart, lastSubEnd,
                                               maxGI64);
                            }
                        }
                        DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                        __ca__ float* const aP = curA ? l0aPtr1 : l0aPtr0;
                        const uint32_t nbEven = static_cast<uint32_t>((kb - 2) >> 1);
                        for (int32_t g = 0; g < gCnt; ++g) {
                            const uint32_t lg = static_cast<uint32_t>(cOff + g);
                            __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems + nbEven * h16;
                            __ca__ float* const aG = aP + static_cast<uint32_t>(g) * hKVal;
                            __cb__ float* const bG = l0bPtr + lg * CH_L0B_ELEMS;
                            mad(cG, aG, bG + W31, hU16, K_VAL, 32, 0, false, false, false);
                        }
                        DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                        curA = nxtA;
                    }
                    PipeBarrier<PIPE_M>();
                    for (int32_t kb = 3; kb < wC1; kb += 4) {
                        const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                        if (kb + 4 < wC1) {
                            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                            Load3dFp32Fast(nxtA ? l0aPtr1 : l0aPtr0, l1BaseP + static_cast<uint64_t>(kb + 4) * l1KbStep,
                                           K_VAL, mTotalU16, 1U, static_cast<uint8_t>(SymK), 1U);
                            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                            if (--loadRem == 0) {
                                DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                                if (pfW.valid) {
                                    const int32_t pfG = static_cast<int32_t>(pfW.aHi - pfW.aLo);
                                    const int64_t pfN = pfW.bg * batchChunk + pfW.nOff;
                                    Nd2NzParams npP{};
                                    npP.ndNum = 1;
                                    npP.nValue = static_cast<uint16_t>(pfG * H);
                                    npP.dValue = static_cast<uint16_t>(W);
                                    npP.srcDValue = static_cast<uint16_t>(W);
                                    npP.dstNzC0Stride = static_cast<uint16_t>(pfG * H);
                                    npP.dstNzNStride = 1;
                                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                                    DataCopy(l1Cur, xGm[pfN * batchStep + (cFirst + pfW.aLo) * plane], npP);
                                    DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                                    NextFp32ChWave(pfW, numChCore, batchGroups, batchChunk, firstSubStart, lastSubEnd,
                                                   maxGI64);
                                }
                            }
                        }
                        DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                        __ca__ float* const aP = curA ? l0aPtr1 : l0aPtr0;
                        const int32_t nbOdd = kb >> 1;
                        const bool pair32 = (nbOdd + 1 < owC1);
                        for (int32_t g = 0; g < gCnt; ++g) {
                            const uint32_t lg = static_cast<uint32_t>(cOff + g);
                            __cc__ float* const cG =
                                l0cPtr + static_cast<uint32_t>(g) * chL0cElems + static_cast<uint32_t>(nbOdd) * h16;
                            __ca__ float* const aG = aP + static_cast<uint32_t>(g) * hKVal;
                            __cb__ float* const bG = l0bPtr + lg * CH_L0B_ELEMS;
                            if (pair32)
                                mad(cG, aG, bG + W20, hU16, K_VAL, 32, 0, false, false, false);
                            else
                                mad(cG, aG, bG + S2, hU16, K_VAL, 16, 0, false, false, false);
                        }
                        DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                        curA = nxtA;
                    }
                    l0aSlot = curA;
                    DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (grpChanging) {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                    }
                    DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                    Fixpipe<float, float, CFG_ROW_MAJOR>(yGm[curN * batchStep + (cFirst + curW.aLo) * plane], l0cCur,
                                                         fp);
                    DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    // 上一组的 MAD 与 Fixpipe 已入队，下一组的权重可同时进入 L1。
                    if (grpChanging && nxtW.valid && nxtW.ciEnd > readyEnd) {
                        const bool second = (readyEnd == maxGI64);
                        const int64_t end = second ? MinI64(numChCore, 2 * maxGI64) : numChCore;
                        EnqueueFp32GroupWeights<SymK>(second ? 1U : 2U, readyEnd, end, wsW, wsBias, l1WBase, l1BBase,
                                                      hasBias);
                        readyEnd = end;
                        pendingWeights = true;
                    }
                    curW = nxtW;
                    NextFp32ChWave(nxtW, numChCore, batchGroups, batchChunk, firstSubStart, lastSubEnd, maxGI64);
                    ++gWave;
                }
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            }
        }
    }

    __aicore__ inline void Run1To1(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                   const DepthwiseConv2DTilingData* data, bool paired)
    {
        if constexpr (sizeof(T) == 4) {
            d = *data;
            const uint32_t blkNumU32 = static_cast<uint32_t>(GetBlockNum());
            uint32_t aicBlkU32 = static_cast<uint32_t>(GetBlockIdx());
            if ASCEND_IS_AIV {
                if (paired)
                    aicBlkU32 >>= 1;
            }
            if (aicBlkU32 >= blkNumU32)
                return;
            const uint64_t aicBlk = static_cast<uint64_t>(aicBlkU32);
            const int64_t batchChunk = d.layoutWidth;
            const int64_t bWave = d.layoutHeight;
            int64_t batchGroups = 1, rowGroups = 1, rgChunk = 1, rgGroups = 1, subPerCh = 1;
            uint64_t firstTask = 0ULL, lastTask = 0ULL;
            int64_t cFirst = 0, numChCore = 0, firstSubStart = 0, lastSubEnd = 1, maxChCore = 0;
            if (d.layoutWidth == d.n && d.tileRows >= d.oh) {
                const uint32_t cU32 = static_cast<uint32_t>(d.c);
                if (cU32 == 0U)
                    return;
                const uint32_t base = cU32 / blkNumU32;
                const uint32_t extra = cU32 - base * blkNumU32;
                const uint32_t first = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
                const uint32_t last = (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
                if (first >= last)
                    return;
                firstTask = static_cast<uint64_t>(first);
                lastTask = static_cast<uint64_t>(last);
                cFirst = static_cast<int64_t>(first);
                numChCore = static_cast<int64_t>(last - first);
                maxChCore = static_cast<int64_t>(base + (extra > 0U ? 1U : 0U));
            } else {
                const uint32_t bgU32 = static_cast<uint32_t>(d.n) / static_cast<uint32_t>(batchChunk);
                const uint32_t rgU32 = (static_cast<uint32_t>(d.oh) + static_cast<uint32_t>(d.tileRows) - 1U) /
                                       static_cast<uint32_t>(d.tileRows);
                const uint32_t rgcU32 = static_cast<uint32_t>(d.tilesPerRow);
                const uint32_t rggU32 = (rgU32 + rgcU32 - 1U) / rgcU32;
                const uint32_t spcU32 = bgU32 * rggU32;
                batchGroups = static_cast<int64_t>(bgU32);
                rowGroups = static_cast<int64_t>(rgU32);
                rgChunk = static_cast<int64_t>(rgcU32);
                rgGroups = static_cast<int64_t>(rggU32);
                subPerCh = static_cast<int64_t>(spcU32);
                const uint64_t totalTasks = static_cast<uint64_t>(d.c) * static_cast<uint64_t>(spcU32);
                if (totalTasks == 0ULL)
                    return;
                if (totalTasks <= DwBits::kLowWordMask) {
                    const uint32_t ttU32 = static_cast<uint32_t>(totalTasks);
                    const uint32_t base = ttU32 / blkNumU32;
                    const uint32_t extra = ttU32 - base * blkNumU32;
                    const uint32_t fU32 = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
                    const uint32_t lU32 =
                        (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
                    if (fU32 >= lU32)
                        return;
                    firstTask = static_cast<uint64_t>(fU32);
                    lastTask = static_cast<uint64_t>(lU32);
                    const uint32_t cfU32 = fU32 / spcU32;
                    const uint32_t clU32 = (lU32 - 1U) / spcU32;
                    cFirst = static_cast<int64_t>(cfU32);
                    numChCore = static_cast<int64_t>(clU32 - cfU32 + 1U);
                    firstSubStart = static_cast<int64_t>(fU32 - cfU32 * spcU32);
                    lastSubEnd = static_cast<int64_t>(lU32 - clU32 * spcU32);
                    const uint32_t maxT = base + (extra > 0U ? 1U : 0U);
                    maxChCore = (spcU32 == 1U) ? static_cast<int64_t>(maxT)
                                               : static_cast<int64_t>(1U + (maxT - 1U + spcU32 - 1U) / spcU32);
                } else {
                    const uint64_t blkNum = static_cast<uint64_t>(blkNumU32);
                    const uint64_t base = totalTasks / blkNum, extra = totalTasks % blkNum;
                    firstTask = aicBlk * base + (aicBlk < extra ? aicBlk : extra);
                    lastTask = (aicBlk + 1ULL) * base + ((aicBlk + 1ULL) < extra ? (aicBlk + 1ULL) : extra);
                    if (firstTask >= lastTask)
                        return;
                    cFirst = static_cast<int64_t>(firstTask / static_cast<uint64_t>(subPerCh));
                    const int64_t cLast = static_cast<int64_t>((lastTask - 1ULL) / static_cast<uint64_t>(subPerCh));
                    numChCore = cLast - cFirst + 1;
                    firstSubStart = static_cast<int64_t>(firstTask - static_cast<uint64_t>(cFirst) *
                                                                         static_cast<uint64_t>(subPerCh));
                    lastSubEnd =
                        static_cast<int64_t>(lastTask - static_cast<uint64_t>(cLast) * static_cast<uint64_t>(subPerCh));
                    const int64_t maxTasks = static_cast<int64_t>((totalTasks + blkNum - 1ULL) / blkNum);
                    maxChCore = (subPerCh == 1) ? maxTasks : (1 + (maxTasks - 1 + subPerCh - 1) / subPerCh);
                }
            }
            const int64_t wC1 = (d.w + 7) >> 3;
            const int64_t owC1 = (d.ow + 15) >> 4;
            const int64_t relMin = FloorDivC0(-d.pad);
            const int64_t relMax = FloorDivC0(15 * d.stride + (d.kw - 1) * d.dilation - d.pad);
            const int64_t numSlots = relMax - relMin + 1;
            const int64_t wMatFrac = numSlots * d.kh;
            const uint64_t wMatElems = static_cast<uint64_t>(wMatFrac) * 128ULL;
            const uint64_t wMatBytes = wMatElems * 4ULL;
            const uint16_t wBlockLen = static_cast<uint16_t>(wMatFrac * 16);
            const uint64_t biasZoneBytes = (((static_cast<uint64_t>(maxChCore) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
            const uint64_t wZoneBytes = (((static_cast<uint64_t>(maxChCore) * wMatBytes) + 511ULL) / 512ULL) * 512ULL;
            const uint64_t perBlkBytes = biasZoneBytes + wZoneBytes;
            GM_ADDR userWs = GetUserWorkspace(workspace);
            if (userWs == nullptr)
                return;
            __gm__ uint8_t* wsBlkRaw = reinterpret_cast<__gm__ uint8_t*>(userWs) + aicBlk * perBlkBytes;
            GlobalTensor<float> wsBias, wsW, wsXDummy;
            wsBias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBlkRaw));
            wsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBlkRaw + biasZoneBytes));
            const bool uniform11 = (rowGroups == 1 && rgGroups == 1);
            const int32_t nbToKb = static_cast<int32_t>(2 * d.stride);
            const int32_t wC1I32 = static_cast<int32_t>(wC1);
            const int32_t owC1I32 = static_cast<int32_t>(owC1);
            const int32_t relMinI32 = static_cast<int32_t>(relMin);
            const int32_t relMaxI32 = static_cast<int32_t>(relMax);
            const uint8_t fp32N32Mode = GetFp32N32Mode(nbToKb, relMinI32, relMaxI32, wC1I32, owC1I32,
                                                       static_cast<int32_t>(d.kh), 2U, DecodeL0bBytes(d.tileWidth));
            const bool grouped = uniform11 && fp32N32Mode == 1U && d.stride == 1 && d.dilation == 1 && d.kh == d.kw &&
                                 d.pad == d.kh / 2 && (d.streamCubeInput == 0U) &&
                                 (d.kh == 3 || d.kh == 5 || d.kh == 7);
            const int32_t mergeWidth = grouped
                                           ? ComputeFp32ChMergeMaxG(static_cast<int32_t>(d.kh), d, numChCore,
                                                                    batchGroups, firstSubStart, lastSubEnd, wC1, owC1)
                                           : 0;
            if ASCEND_IS_AIV {
                RunAiv1To1(cFirst, numChCore, firstSubStart, lastSubEnd, subPerCh, rgGroups, rgChunk, batchChunk,
                           mergeWidth, relMin, numSlots, wMatElems, wBlockLen, x, w, b, y, wsW, wsBias, paired);
                return;
            }
            if ASCEND_IS_AIC {
                InitSocState();
                SetHF32Mode(false);
                if (mergeWidth > 1) {
                    if (d.kh == 3)
                        RunAicFp32ChMerge<3>(cFirst, numChCore, firstSubStart, lastSubEnd, batchGroups, batchChunk,
                                             wC1I32, owC1I32, mergeWidth, x, y, wsW, wsBias);
                    else if (d.kh == 5)
                        RunAicFp32ChMerge<5>(cFirst, numChCore, firstSubStart, lastSubEnd, batchGroups, batchChunk,
                                             wC1I32, owC1I32, mergeWidth, x, y, wsW, wsBias);
                    else if (d.kh == 7)
                        RunAicFp32ChMerge<7>(cFirst, numChCore, firstSubStart, lastSubEnd, batchGroups, batchChunk,
                                             wC1I32, owC1I32, mergeWidth, x, y, wsW, wsBias);
                    return;
                }
                const int64_t maxInRows = (d.tileRows - 1) * d.stride + (d.kh - 1) * d.dilation + 1;
                const int64_t maxOhPad = ((d.tileRows + 15) / 16) * 16;
                const uint64_t l1SlotBytes =
                    ((static_cast<uint64_t>(bWave * wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                const uint64_t l1SlotElems = l1SlotBytes >> 2;
                const uint32_t l0cSlotElems = static_cast<uint32_t>(bWave * owC1 * maxOhPad * 16);
                const bool bulkL1W =
                    uniform11 && (numChCore > 1) &&
                    (2ULL * l1SlotBytes + static_cast<uint64_t>(numChCore) * (wMatBytes + 64ULL) + 8192ULL <=
                     DecodeL1LimitBytes(d.tileWidth));
                AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
                auto l1InBase = l1Alloc.Alloc<TPosition::A1, float>(static_cast<uint32_t>(2ULL * l1SlotElems));
                auto l1WBase = l1Alloc.Alloc<TPosition::B1, float>(
                    static_cast<uint32_t>((bulkL1W ? static_cast<uint64_t>(numChCore) : 2ULL) * wMatElems));
                auto l1BiasBase =
                    l1Alloc.Alloc<TPosition::C1, float>(bulkL1W ? (static_cast<uint32_t>(numChCore) * 16U + 16U) : 64U);
                auto l0aBase = l0aAlloc.Alloc<TPosition::A2, float>(16384U);
                const uint64_t l0bSlotStep = GetFp32L0bSlotElems(fp32N32Mode, static_cast<int32_t>(d.kh), wMatElems);
                auto l0bBase = l0bAlloc.Alloc<TPosition::B2, float>(static_cast<uint32_t>(2ULL * l0bSlotStep));
                // 支持单缓冲 128 KiB L0C + 硬件 UnitFlag=3 分形流水（如 256x256 FP32 tileRows: 64->128 减少波数与 cSc。）
                // 旧 1:1 布局 31 未携带槽数，按旧布局的 64 KiB 分界恢复，并验证 UF 可用。
                const bool legacySingle = d.layoutMode == DwLayout::kCubeDirect && fp32N32Mode == 1U &&
                                          (d.oh % 16 == 0) && (d.tileRows % 16 == 0) &&
                                          bWave * maxOhPad <= (64 / d.kh) * 16 &&
                                          static_cast<uint64_t>(l0cSlotElems) * sizeof(float) > 65536ULL;
                const bool singleL0cUF = d.layoutMode == kCubeOneAccumulator || legacySingle;
                auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(singleL0cUF ? l0cSlotElems : (2U * l0cSlotElems));
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                auto btBase = btAlloc.Alloc<TPosition::C2, float>(64U);
                auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
                auto l1W0 = l1WBase, l1W1 = bulkL1W ? l1WBase : l1WBase[wMatElems];
                auto l1Bias0 = l1BiasBase, l1Bias1 = bulkL1W ? l1BiasBase : l1BiasBase[32];
                auto l0a0 = l0aBase, l0a1 = l0aBase[8192U];
                auto l0b0 = l0bBase, l0b1 = l0bBase[l0bSlotStep];
                auto l0c0 = l0cBase, l0c1 = singleL0cUF ? l0cBase : l0cBase[l0cSlotElems];
                auto bt0 = btBase, bt1 = btBase[32];
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                xGm.SetGlobalBuffer((__gm__ float*)x);
                yGm.SetGlobalBuffer((__gm__ float*)y);
                if (d.streamCubeInput != 0U) {
                    xGm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
                }
                LoadData2DParams l2p{};
                l2p.startIndex = 0;
                l2p.repeatTimes = static_cast<uint8_t>(wMatFrac);
                l2p.srcStride = 1;
                l2p.dstGap = 0;
                l2p.ifTranspose = false;
                if (uniform11) {
                    const bool singleM = (bWave * maxOhPad <= (64 / d.kh) * 16);
                    const uint64_t totalWaves =
                        static_cast<uint64_t>(lastTask - firstTask) * static_cast<uint64_t>(batchChunk / bWave);
                    UniformAicCtx uCtx{true,     false,     bulkL1W,       fp32N32Mode, wBlockLen,   wC1I32,
                                       owC1I32,  relMinI32, relMaxI32,     nbToKb,      totalWaves,  wMatElems,
                                       cFirst,   numChCore, firstSubStart, lastSubEnd,  batchGroups, batchChunk,
                                       bWave,    l2p,       l1In0,         l1In1,       l1W0,        l1W1,
                                       l0a0,     l0a1,      l0b0,          l0b1,        l1Bias0,     l1Bias1,
                                       l0c0,     l0c1,      bt0,           bt1,         wsW,         wsW,
                                       wsXDummy, wsXDummy,  wsBias,        wsBias};
                    if (singleM)
                        RunFastUniformAic<-1, true, true>(uCtx);
                    else
                        RunFastUniformAic<-1, false, true>(uCtx);
                } else {
                    RunMultiRgAic<true>(true, fp32N32Mode, wBlockLen, wC1I32, owC1I32, relMinI32, relMaxI32, nbToKb,
                                        wMatElems, cFirst, numChCore, firstSubStart, lastSubEnd, subPerCh, batchChunk,
                                        bWave, rowGroups, rgChunk, rgGroups, l2p, l1In0, l1In1, l1W0, l1W1, l0a0, l0a1,
                                        l0b0, l0b1, l1Bias0, l1Bias1, l0c0, l0c1, bt0, bt1, wsW, wsW, wsBias, wsBias);
                }
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            }
        }
    }

    // 纯 AIC 路径关闭 HF32，将权重合成与首批输入搬运重叠。
    // 完整行组可由同一矩阵核处理，宽度按八个 FP32 元素对齐。
    __aicore__ __attribute__((noinline)) void RunAicOnly(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                                         const DepthwiseConv2DTilingData* data)
    {
        if constexpr (sizeof(T) == 4) {
            if ASCEND_IS_AIC {
                d = *data;
                const uint32_t blkNumU32 = static_cast<uint32_t>(GetBlockNum());
                const uint32_t aicBlkU32 = static_cast<uint32_t>(GetBlockIdx());
                if (aicBlkU32 >= blkNumU32)
                    return;
                const int64_t batchChunk = d.layoutWidth;
                const int64_t bWaveI64 = d.layoutHeight;
                const uint32_t bWave = static_cast<uint32_t>(bWaveI64);
                int64_t batchGroups = 1, cFirst = 0, numChCore = 0, firstSubStart = 0, lastSubEnd = 1, maxChCore = 0;
                if (batchChunk == d.n) {
                    const uint32_t cU32 = static_cast<uint32_t>(d.c);
                    if (cU32 == 0U)
                        return;
                    const uint32_t base = cU32 / blkNumU32;
                    const uint32_t extra = cU32 - base * blkNumU32;
                    const uint32_t first = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
                    const uint32_t last =
                        (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
                    if (first >= last)
                        return;
                    cFirst = static_cast<int64_t>(first);
                    numChCore = static_cast<int64_t>(last - first);
                    maxChCore = static_cast<int64_t>(base + (extra > 0U ? 1U : 0U));
                } else {
                    const uint32_t bgU32 = static_cast<uint32_t>(d.n) / static_cast<uint32_t>(batchChunk);
                    batchGroups = static_cast<int64_t>(bgU32);
                    const uint32_t ttU32 = static_cast<uint32_t>(d.c) * bgU32;
                    if (ttU32 == 0U)
                        return;
                    const uint32_t base = ttU32 / blkNumU32;
                    const uint32_t extra = ttU32 - base * blkNumU32;
                    const uint32_t fU32 = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
                    const uint32_t lU32 =
                        (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
                    if (fU32 >= lU32)
                        return;
                    const uint32_t cfU32 = fU32 / bgU32;
                    const uint32_t clU32 = (lU32 - 1U) / bgU32;
                    cFirst = static_cast<int64_t>(cfU32);
                    numChCore = static_cast<int64_t>(clU32 - cfU32 + 1U);
                    firstSubStart = static_cast<int64_t>(fU32 - cfU32 * bgU32);
                    lastSubEnd = static_cast<int64_t>(lU32 - clU32 * bgU32);
                    const uint32_t maxT = base + (extra > 0U ? 1U : 0U);
                    maxChCore = (bgU32 == 1U) ? static_cast<int64_t>(maxT)
                                              : static_cast<int64_t>(1U + (maxT - 1U + bgU32 - 1U) / bgU32);
                }
                InitSocState();
                SetHF32Mode(false);
                const uint32_t K = static_cast<uint32_t>(d.kh);
                const uint32_t P = K >> 1;
                const uint32_t taps = K * K;
                const uint32_t kVal = K * 8U;
                const uint32_t sh = 3U - P;
                const int32_t wC1 = static_cast<int32_t>((d.w + 7) >> 3);
                const int32_t owC1 = static_cast<int32_t>((d.ow + 15) >> 4);
                const int32_t relMin = static_cast<int32_t>(FloorDivC0(-d.pad));
                const int32_t relMax = static_cast<int32_t>(FloorDivC0(15 * d.stride + (d.kw - 1) - d.pad));
                const uint32_t numSlots = static_cast<uint32_t>(relMax - relMin + 1);
                const uint32_t nOut = numSlots * 128U;
                const uint64_t wMatElems = static_cast<uint64_t>(K) * static_cast<uint64_t>(nOut);
                const uint64_t wMatBytes = wMatElems * 4ULL;
                const uint32_t numCh = static_cast<uint32_t>(numChCore);
                const uint32_t chBatch = 32U / K;
                const uint64_t wZoneBytes =
                    (((static_cast<uint64_t>(maxChCore) * wMatBytes) + 511ULL) / 512ULL) * 512ULL;
                GM_ADDR userWs = GetUserWorkspace(workspace);
                if (userWs == nullptr)
                    return;
                GlobalTensor<float> wsW, ecolGm, basisGm;
                wsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(userWs) +
                                                                    static_cast<uint64_t>(aicBlkU32) * wZoneBytes));
                xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
                wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
                bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
                if (d.streamCubeInput != 0U) {
                    xGm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
                }
                ecolGm.SetGlobalBuffer(const_cast<__gm__ float*>(DW2D_G_ECOL_F32.data));
                basisGm.SetGlobalBuffer(
                    const_cast<__gm__ float*>((d.stride == 1) ? DW2D_G_BASIS_F32_S1.data : DW2D_G_BASIS_F32_S2.data));
                const uint32_t ohPad = ((static_cast<uint32_t>(d.oh) + 15U) / 16U) * 16U;
                const int64_t winBot = (d.oh - 1) * d.stride + (d.kh - 1) - d.pad;
                const uint32_t validInRows = static_cast<uint32_t>(MinI64(d.h - 1, winBot) + 1);
                const uint8_t padBot = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
                const uint8_t padRight = static_cast<uint8_t>(padBot + (ohPad - static_cast<uint32_t>(d.oh)) *
                                                                           static_cast<uint32_t>(d.stride));
                const uint32_t mWave = bWave * ohPad;
                const uint32_t mTotal16 = mWave * 16U;
                const uint64_t inPlane = static_cast<uint64_t>(d.h) * static_cast<uint64_t>(d.w);
                const uint64_t outPlane = static_cast<uint64_t>(d.oh) * static_cast<uint64_t>(d.ow);
                const uint64_t xBatchStep = static_cast<uint64_t>(d.c) * inPlane;
                const uint64_t yBatchStep = static_cast<uint64_t>(d.c) * outPlane;
                const uint64_t l1BatchStep = static_cast<uint64_t>(validInRows) * 8ULL;
                const uint64_t l1KbStep = static_cast<uint64_t>(bWave * validInRows) * 8ULL;
                const uint64_t l1SlotBytes =
                    ((static_cast<uint64_t>(bWave * static_cast<uint32_t>(wC1) * validInRows) * 32ULL + 511ULL) /
                     512ULL) *
                    512ULL;
                const uint32_t l1SlotElems = static_cast<uint32_t>(l1SlotBytes >> 2);
                const uint32_t l0cSlotE = mWave * static_cast<uint32_t>(owC1) * 16U;
                const bool hasBias = (d.hasBias != 0);
                const uint64_t fixedL1B =
                    (numSlots * 8U + 3U * K) * 512ULL + 2048ULL + static_cast<uint64_t>(numCh + 1U) * 64ULL;
                const bool bulkL1W =
                    (fixedL1B + 2ULL * l1SlotBytes + static_cast<uint64_t>(numCh) * wMatBytes + 4096ULL <=
                     DecodeL1LimitBytes(d.tileWidth));
                const int32_t nbToKb = static_cast<int32_t>(2 * d.stride);
                uint8_t fp32N32Mode =
                    GetFp32N32Mode(nbToKb, relMin, relMax, wC1, owC1, static_cast<int32_t>(K), 2U, 65536ULL);
                if (fp32N32Mode != 1U && fp32N32Mode != 2U)
                    fp32N32Mode = 0U;
                AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0a;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0b;
                AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0c;
                auto l1Basis = l1.Alloc<TPosition::B1, float>(numSlots * 8U * 128U);
                auto l1Ecol = l1.Alloc<TPosition::B1, float>(K * 128U);
                auto l1Wcol = l1.Alloc<TPosition::A1, float>(2U * K * 128U);
                auto l1Wpacked = l1.Alloc<TPosition::A1, float>(32U * 16U);
                auto l1Bias = l1.Alloc<TPosition::B1, float>(numCh * 16U + 16U);
                auto l1WBase = l1.Alloc<TPosition::B1, float>(
                    static_cast<uint32_t>((bulkL1W ? static_cast<uint64_t>(numCh) : 2ULL) * wMatElems));
                auto l1In0 = l1.Alloc<TPosition::A1, float>(l1SlotElems);
                auto l1In1 = l1.Alloc<TPosition::A1, float>(l1SlotElems);
                auto l1W0 = l1WBase;
                auto l1W1 = bulkL1W ? l1WBase : l1WBase[wMatElems];
                auto l0a0 = l0a.Alloc<TPosition::A2, float>(8192U);
                auto l0a1 = l0a.Alloc<TPosition::A2, float>(8192U);
                auto l0b0 = l0b.Alloc<TPosition::B2, float>(8192U);
                auto l0b1 = l0b.Alloc<TPosition::B2, float>(8192U);
                auto l0cAll = l0c.Alloc<TPosition::CO1, float>(32768U);
                auto l0c0 = l0cAll;
                auto l0c1 = l0cAll[l0cSlotE];
                LocalTensor<float> bt0, bt1;
                uint64_t btAddr0 = 0ULL, btAddr1 = 0ULL;
                if (hasBias) {
                    AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                    auto btBase = btAlloc.Alloc<TPosition::C2, float>(64U);
                    bt0 = btBase;
                    bt1 = btBase[32U];
                    btAddr0 = static_cast<uint64_t>(bt0.GetPhyAddr());
                    btAddr1 = static_cast<uint64_t>(bt1.GetPhyAddr());
                }
                DataCopy(l1Ecol, ecolGm[sh * 128U], K * 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                DataCopy(l1Basis, basisGm, numSlots * 8U * 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                Nd2NzParams np{};
                np.ndNum = 1;
                np.nValue = static_cast<uint16_t>(validInRows);
                np.dValue = static_cast<uint16_t>(d.w);
                np.srcDValue = static_cast<uint16_t>(d.w);
                np.dstNzC0Stride = static_cast<uint16_t>(bWave * validInRows);
                np.dstNzNStride = 1;
                {
                    const uint64_t nb0 = static_cast<uint64_t>(firstSubStart * batchChunk);
                    const uint64_t xBase0 =
                        (nb0 * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cFirst)) * inPlane;
                    for (uint32_t bi = 0U; bi < bWave; ++bi) {
                        DataCopy(l1In0[static_cast<uint64_t>(bi) * l1BatchStep],
                                 xGm[xBase0 + static_cast<uint64_t>(bi) * xBatchStep], np);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                }
                __ca__ float* const a0 = reinterpret_cast<__ca__ float*>(l0a0.GetPhyAddr());
                __ca__ float* const a1 = reinterpret_cast<__ca__ float*>(l0a1.GetPhyAddr());
                __cb__ float* const b0 = reinterpret_cast<__cb__ float*>(l0b0.GetPhyAddr());
                __cb__ float* const b1 = reinterpret_cast<__cb__ float*>(l0b1.GetPhyAddr());
                __cc__ float* const cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
                __cc__ float* const cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                for (uint32_t cb = 0U; cb < numCh; cb += chBatch) {
                    const uint32_t curCh = (numCh - cb < chBatch) ? (numCh - cb) : chBatch;
                    const uint32_t mRaw = curCh * K;
                    const uint32_t mPad = ((mRaw + 15U) / 16U) * 16U;
                    const uint32_t mBlk = mPad >> 4;
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    for (uint32_t ci = 0U; ci < curCh; ++ci) {
                        const uint64_t ch = static_cast<uint64_t>(cFirst) + cb + ci;
                        if (hasBias)
                            InitConstValue(l1Bias[(cb + ci) * 16U],
                                           InitConstValueParams<float>{1U, 2U, 0U, bGm.GetValue(ch)});
                        const uint64_t wOff = ch * taps;
                        for (uint32_t kh = 0U; kh < K; ++kh) {
                            const uint32_t m = ci * K + kh;
                            for (uint32_t kw = 0U; kw < K; ++kw) {
                                InitConstValue(
                                    l1Wcol[(kw * mPad + m) * 8U],
                                    InitConstValueParams<float>{1U, 1U, 0U, wGm.GetValue(wOff + kh * K + kw)});
                            }
                        }
                    }
                    if (mRaw < mPad) {
                        const uint16_t tr = static_cast<uint16_t>(mPad - mRaw);
                        for (uint32_t kw = 0U; kw < K; ++kw) {
                            InitConstValue(l1Wcol[(kw * mPad + mRaw) * 8U],
                                           InitConstValueParams<float>{1U, tr, 0U, 0.0f});
                        }
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    if (cb == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        LoadData(l0b0, l1Ecol, LoadData2DParams{0U, static_cast<uint8_t>(K), 1U, 0U, 0U, false, 0U});
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        LoadData(l0b1, l1Basis,
                                 LoadData2DParams{0U, static_cast<uint8_t>(numSlots * 8U), 1U, 0U, 0U, false, 0U});
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    for (uint32_t mb = 0U; mb < mBlk; ++mb) {
                        LoadData(l0a0[mb * K * 128U], l1Wcol[mb * 128U],
                                 LoadData2DParams{0U, static_cast<uint8_t>(K), static_cast<uint16_t>(mBlk), 0U, 0U,
                                                  false, 0U});
                    }
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    mad(cPtr0, a0, b0, static_cast<uint16_t>(mPad), static_cast<uint16_t>(kVal), uint16_t(16), 0, false,
                        false, true);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                    auto wsBatch = wsW[static_cast<uint64_t>(cb) * wMatElems];
                    FixpipeParamsV220 fpPack{};
                    fpPack.mSize = static_cast<uint16_t>(mPad);
                    fpPack.nSize = 16;
                    fpPack.srcStride = static_cast<uint16_t>(mPad);
                    fpPack.dstStride = 16;
                    fpPack.ndNum = 1;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(wsBatch, l0cAll, fpPack);
                    SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                    WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
                    Nd2NzParams ndP{};
                    ndP.ndNum = 1;
                    ndP.nValue = static_cast<uint16_t>(mPad);
                    ndP.dValue = 8;
                    ndP.srcDValue = 16;
                    ndP.dstNzC0Stride = static_cast<uint16_t>(mPad);
                    ndP.dstNzNStride = 1;
                    DataCopy(l1Wpacked, wsBatch, ndP);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    LoadData(l0a1, l1Wpacked, LoadData2DParams{0U, static_cast<uint8_t>(mBlk), 1U, 0U, 0U, false, 0U});
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                    mad(cPtr0, a1, b1, static_cast<uint16_t>(mPad), uint16_t(8), static_cast<uint16_t>(nOut), 0, false,
                        false, true);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                    FixpipeParamsV220 fpW{};
                    fpW.mSize = static_cast<uint16_t>(mRaw);
                    fpW.nSize = static_cast<uint16_t>(nOut);
                    fpW.srcStride = static_cast<uint16_t>(mPad);
                    fpW.dstStride = nOut;
                    fpW.ndNum = 1;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(wsBatch, l0cAll, fpW);
                    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
                const uint16_t wBlkLen = static_cast<uint16_t>(numSlots * K * 16U);
                if (bulkL1W) {
                    DataCopy(l1WBase, wsW, DataCopyParams{1, static_cast<uint16_t>(numCh * wBlkLen), 0, 0});
                } else {
                    DataCopy(l1W0, wsW, DataCopyParams{1, wBlkLen, 0, 0});
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LoadData3DParamsV2<float> l3p{};
                l3p.l1H = static_cast<uint16_t>(bWave);
                l3p.l1W = static_cast<uint16_t>(validInRows);
                l3p.channelSize = 8;
                l3p.kExtension = static_cast<uint16_t>(kVal);
                l3p.mExtension = static_cast<uint16_t>(mWave);
                l3p.strideH = 1;
                l3p.strideW = static_cast<uint8_t>(d.stride);
                l3p.filterH = 1;
                l3p.filterW = static_cast<uint8_t>(K);
                l3p.dilationFilterH = 1;
                l3p.dilationFilterW = 1;
                l3p.padList[0] = static_cast<uint8_t>(P);
                l3p.padList[1] = padRight;
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                LoadData(l0a0, l1In0, l3p);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                bool preloadedA0 = true;
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                if (!bulkL1W) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LoadData2DParams l2pDummy{};
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                LoadFp32N32L0B(fp32N32Mode, l0b0, l1W0, l2pDummy, static_cast<int32_t>(K), true,
                               static_cast<int32_t>(numSlots));
                if (hasBias) {
                    if (fp32N32Mode != 0U)
                        LoadFp32Bias32(bt0, l1Bias[0U]);
                    else
                        DataCopy(bt0, l1Bias[0U], DataCopyParams{1, 1, 0, 0});
                }
                if (!bulkL1W) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
                const bool fusedFixNd = (bWave > 1U && yBatchStep <= DwLimit::kMaxWideField16);
                FixpipeParamsV220 fpY{};
                fpY.mSize = static_cast<uint16_t>(d.oh);
                fpY.nSize = static_cast<uint16_t>(d.ow);
                fpY.srcStride = static_cast<uint16_t>(mWave);
                fpY.dstStride = static_cast<uint32_t>(d.ow);
                fpY.ndNum = fusedFixNd ? static_cast<uint16_t>(bWave) : 1;
                fpY.srcNdStride = fusedFixNd ? static_cast<uint16_t>(ohPad >> 4) : 0;
                fpY.dstNdStride = fusedFixNd ? static_cast<uint16_t>(yBatchStep) : 0;
                const int64_t bWavesPerBg = static_cast<int64_t>(static_cast<uint32_t>(batchChunk) / bWave);
                int64_t ci = 0, bg = firstSubStart, bgEnd = (numChCore == 1) ? lastSubEnd : batchGroups, wb = 0;
                bool needWaitB = true;
                uint8_t l0aSlot = 0U;
                uint64_t gWave = 0ULL;
                const uint16_t mU16 = static_cast<uint16_t>(mWave);
                const uint16_t kU16 = static_cast<uint16_t>(kVal);
                const uint32_t l0cBStep = ohPad * 16U;
                const int32_t khFracB = static_cast<int32_t>(K * 128U);
                const int32_t kbMax = MinI32(wC1 - 1, (owC1 - 1) * nbToKb + relMax);
                while (ci < numChCore) {
                    const uint8_t ws = static_cast<uint8_t>(ci & 1);
                    const uint8_t s = static_cast<uint8_t>(gWave & 1ULL);
                    const uint8_t ns = s ^ 1U;
                    int64_t nCi = ci, nBg = bg, nBgEnd = bgEnd, nWb = wb + 1;
                    if (nWb == bWavesPerBg) {
                        nWb = 0;
                        ++nBg;
                        if (nBg == nBgEnd) {
                            ++nCi;
                            nBg = 0;
                            nBgEnd = (nCi == numChCore - 1) ? lastSubEnd : batchGroups;
                        }
                    }
                    const bool hasNext = (nCi < numChCore);
                    const bool chChanging = (!hasNext || nCi != ci);
                    if (hasNext) {
                        auto l1Nxt = ns ? l1In1 : l1In0;
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, ns != 0U, EVENT_ID0, EVENT_ID1);
                        const uint64_t nNb = static_cast<uint64_t>(nBg * batchChunk + nWb * bWaveI64);
                        const uint64_t xBaseN =
                            (nNb * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cFirst + nCi)) * inPlane;
                        for (uint32_t bi = 0U; bi < bWave; ++bi) {
                            DataCopy(l1Nxt[static_cast<uint64_t>(bi) * l1BatchStep],
                                     xGm[xBaseN + static_cast<uint64_t>(bi) * xBatchStep], np);
                        }
                        DW_SET_EV2(HardEvent::MTE2_MTE1, ns != 0U, EVENT_ID0, EVENT_ID1);
                        if (chChanging && !bulkL1W) {
                            const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                            DW_WAIT_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                            DataCopy(nws ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * wMatElems],
                                     DataCopyParams{1, wBlkLen, 0, 0});
                            DW_SET_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                        }
                    }
                    auto l1Cur = s ? l1In1 : l1In0;
                    auto l0cCur = s ? l0c1 : l0c0;
                    __cc__ float* const cPtr = s ? cPtr1 : cPtr0;
                    __cb__ float* const l0bPtr = ws ? b1 : b0;
                    const uint64_t btAddr = ws ? btAddr1 : btAddr0;
                    if (!preloadedA0) {
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                    }
                    DW_WAIT_EV2(HardEvent::FIX_M, s != 0U, EVENT_ID0, EVENT_ID1);
                    const event_t evBWait = ws ? EVENT_ID4 : EVENT_ID3;
                    if (fp32N32Mode == 1U) {
                        EmitFp32Sym4PhasedMmad<false>(hasBias, l1Cur, l0a0, l0a1, a0, a1, l0bPtr, cPtr, btAddr, mU16,
                                                      kU16, mTotal16, l1KbStep, wC1, owC1, khFracB, l3p, false,
                                                      needWaitB, evBWait, l0aSlot, preloadedA0);
                    } else if (fp32N32Mode == 2U) {
                        EmitFp32S2K3PhasedMmad<false>(hasBias, l1Cur, l0a0, l0a1, a0, a1, l0bPtr, cPtr, btAddr, mU16,
                                                      kU16, mTotal16, l1KbStep, wC1, owC1, khFracB, l3p, false,
                                                      needWaitB, evBWait, l0aSlot, preloadedA0);
                    } else {
                        __cbuf__ float* const l1Base = reinterpret_cast<__cbuf__ float*>(l1Cur.GetPhyAddr());
                        uint8_t curA = l0aSlot;
                        if (!preloadedA0) {
                            DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                            Load3dFp32Fast(curA ? a1 : a0, l1Base, kU16, mU16, static_cast<uint8_t>(d.stride),
                                           static_cast<uint8_t>(K), 1U);
                            DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                        }
                        for (int32_t kb = 0; kb <= kbMax; ++kb) {
                            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                            if (kb + 1 <= kbMax) {
                                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                                Load3dFp32Fast(nxtA ? a1 : a0, l1Base + static_cast<uint64_t>(kb + 1) * l1KbStep, kU16,
                                               mU16, static_cast<uint8_t>(d.stride), static_cast<uint8_t>(K), 1U);
                                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                            }
                            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                            if (needWaitB) {
                                DW_WAIT_EV2(HardEvent::MTE1_M, ws != 0U, EVENT_ID3, EVENT_ID4);
                                needWaitB = false;
                            }
                            if (kb > 0)
                                PipeBarrier<PIPE_M>();
                            __ca__ float* const aPtr = curA ? a1 : a0;
                            for (int32_t nb = 0; nb < owC1; ++nb) {
                                const int32_t relKb = kb - nb * nbToKb;
                                if (relKb < relMin || relKb > relMax)
                                    continue;
                                const int32_t firstKb = MaxI32(0, nb * nbToKb + relMin);
                                const uint32_t sl = static_cast<uint32_t>(relKb - relMin);
                                __cc__ float* const cNb = cPtr + static_cast<uint32_t>(nb) * mTotal16;
                                __cb__ float* const bSl = l0bPtr + sl * static_cast<uint32_t>(khFracB);
                                if (kb == firstKb) {
                                    if (hasBias)
                                        mad(cNb, aPtr, bSl, btAddr, mU16, kU16, 16, 0, false, true, false);
                                    else
                                        mad(cNb, aPtr, bSl, mU16, kU16, 16, 0, false, false, true);
                                } else {
                                    mad(cNb, aPtr, bSl, mU16, kU16, 16, 0, false, false, false);
                                }
                            }
                            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                            curA = nxtA;
                        }
                        l0aSlot = curA;
                    }
                    preloadedA0 = false;
                    DW_SET_EV2(HardEvent::MTE1_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
                    if (chChanging) {
                        DW_SET_EV2(HardEvent::M_MTE1, ws != 0U, EVENT_ID3, EVENT_ID4);
                        if (hasNext)
                            needWaitB = true;
                    }
                    DW_SET_EV2(HardEvent::M_FIX, s != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::M_FIX, s != 0U, EVENT_ID0, EVENT_ID1);
                    const uint64_t nbCur = static_cast<uint64_t>(bg * batchChunk + wb * bWaveI64);
                    const uint64_t yBase =
                        (nbCur * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cFirst + ci)) * outPlane;
                    if (fusedFixNd || bWave == 1U) {
                        Fixpipe<float, float, CFG_ROW_MAJOR>(yGm[yBase], l0cCur, fpY);
                    } else {
                        for (uint32_t bi = 0U; bi < bWave; ++bi) {
                            Fixpipe<float, float, CFG_ROW_MAJOR>(yGm[yBase + static_cast<uint64_t>(bi) * yBatchStep],
                                                                 l0cCur[bi * l0cBStep], fpY);
                        }
                    }
                    DW_SET_EV2(HardEvent::FIX_M, s != 0U, EVENT_ID0, EVENT_ID1);
                    if (chChanging && hasNext) {
                        const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                        if (!bulkL1W) {
                            DW_WAIT_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                        }
                        DW_WAIT_EV2(HardEvent::M_MTE1, nws != 0U, EVENT_ID3, EVENT_ID4);
                        auto l1WSrc = bulkL1W ? l1WBase[static_cast<uint64_t>(nCi) * wMatElems] : (nws ? l1W1 : l1W0);
                        LoadFp32N32L0B(fp32N32Mode, nws ? l0b1 : l0b0, l1WSrc, l2pDummy, static_cast<int32_t>(K), true,
                                       static_cast<int32_t>(numSlots));
                        if (hasBias) {
                            auto bSrc = l1Bias[static_cast<uint32_t>(nCi) * 16U];
                            if (fp32N32Mode != 0U)
                                LoadFp32Bias32(nws ? bt1 : bt0, bSrc);
                            else
                                DataCopy(nws ? bt1 : bt0, bSrc, DataCopyParams{1, 1, 0, 0});
                        }
                        if (!bulkL1W) {
                            DW_SET_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                        }
                        DW_SET_EV2(HardEvent::MTE1_M, nws != 0U, EVENT_ID3, EVENT_ID4);
                    }
                    ci = nCi;
                    bg = nBg;
                    bgEnd = nBgEnd;
                    wb = nWb;
                    ++gWave;
                }
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                if (!bulkL1W) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            }
        }
    }

  private:
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    DepthwiseConv2DTilingData d;
};
} // namespace NsDepthwiseConv2D
#endif
