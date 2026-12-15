/*!
 * \file depthwise_conv2_d_fast.h
 * \brief FP16 Toeplitz 路径。将卷积核沿输出列错位排列为带状矩阵，按行组复用权重分形。
 */

#ifndef DEPTHWISE_CONV2_D_FAST_H
#define DEPTHWISE_CONV2_D_FAST_H
#include "dw2d_vec_common.h"

namespace NsDepthwiseConv2D
{
// 纯 AIC_ONLY (.rodata + Mmad 硬件 Toeplitz 权重合成) 常量基表（总计 61 KiB ELF .rodata，覆盖全 FP16 S in {1,2}, K in [2,7], P in [0,3]）
struct Dw2dConstECol10 {
    uint16_t data[10 * 256];
};

constexpr Dw2dConstECol10 MakeDw2dECol10()
{
    Dw2dConstECol10 t{};
    for (int32_t b = 0; b < 10; ++b) {
        t.data[b * 256 + b * 16 + 0] = DwBits::kHalfOneBits; // (n0=b, k0=0) = 1.0h
    }
    return t;
}

template <int32_t MaxSlots, int32_t Stride> struct Dw2dConstBasisL0bNZ {
    uint16_t data[MaxSlots * 16 * 256];
};

template <int32_t MaxSlots, int32_t Stride> constexpr Dw2dConstBasisL0bNZ<MaxSlots, Stride> MakeDw2dBasisL0bNZ()
{
    Dw2dConstBasisL0bNZ<MaxSlots, Stride> t{};
    for (int32_t col = 0; col < 10; ++col) { // d = col - 3 in [-3, +6]
        const int32_t d = col - 3;
        for (int32_t sl = 0; sl < MaxSlots; ++sl) {
            const int32_t relKb = sl - 1;
            const int32_t ds = d - relKb * 16;
            for (int32_t nc = 0; nc < 16; ++nc) {
                const int32_t kc = Stride * nc + ds;
                if (kc >= 0 && kc < 16) {
                    const int32_t outCol = sl * 256 + nc * 16 + kc;
                    t.data[(outCol >> 4) * 256 + (outCol & 15) * 16 + col] = DwBits::kHalfOneBits;
                }
            }
        }
    }
    return t;
}

alignas(512) __gm__ static constexpr Dw2dConstECol10 DW2D_G_ECOL_10 = MakeDw2dECol10();
alignas(512) __gm__ static constexpr Dw2dConstBasisL0bNZ<3, 1> DW2D_G_BASIS_S1 = MakeDw2dBasisL0bNZ<3, 1>();
alignas(512) __gm__ static constexpr Dw2dConstBasisL0bNZ<4, 2> DW2D_G_BASIS_S2 = MakeDw2dBasisL0bNZ<4, 2>();

// RowFold112 (W=28 K=3/5, W=56 K=3 -> W_fold=112) 单一事实源编译期常量表：
// 生成紧凑唯一非零分形 uint8 字节偏移表（总 19 KiB .rodata，零指针重定位）与 AIC srcStride=1 散射装填表
struct Dw2dRf112Load {
    uint8_t dstFr;
    uint8_t srcFr;
    uint8_t rep;
    uint8_t pad;
};

struct Dw2dRf112Loads {
    Dw2dRf112Load g[3][40];
    uint8_t n[3];
};

template <int32_t MaxU> struct Dw2dRf112TapTable {
    uint8_t data[MaxU * 256];
};

template <int32_t Mode> struct Dw2dRf112Spec {
    static constexpr int32_t W = (Mode == 2) ? 56 : 28;
    static constexpr int32_t FOLD = (Mode == 2) ? 2 : 4;
    static constexpr int32_t K = (Mode == 1) ? 5 : 3;
    static constexpr int32_t NUNIQ = (Mode == 0) ? 22 : ((Mode == 1) ? 38 : 16);
    static constexpr int32_t WSFR = 7 + NUNIQ; // 前 7 个全零分形保证 load_cbuf_to_cb 恒为 srcStride=1
    static constexpr uint8_t ZERO_BYTE = (K == 5) ? 62U : 30U;
    Dw2dRf112TapTable<NUNIQ> taps{};
    Dw2dRf112Loads loads{};
};

template <int32_t Mode> constexpr Dw2dRf112Spec<Mode> MakeDw2dRf112Spec()
{
    Dw2dRf112Spec<Mode> sp{};
    constexpr int32_t W = Dw2dRf112Spec<Mode>::W;
    constexpr int32_t FOLD = Dw2dRf112Spec<Mode>::FOLD;
    constexpr int32_t K = Dw2dRf112Spec<Mode>::K;
    constexpr int32_t PAD = K / 2;
    constexpr uint8_t ZB = Dw2dRf112Spec<Mode>::ZERO_BYTE;
    constexpr int32_t gLo[3] = {0, (Mode == 0) ? 2 : 3, (Mode == 0) ? 5 : 4};
    constexpr int32_t gHi[3] = {(Mode == 0) ? 1 : 2, (Mode == 0) ? 4 : 3, 6};
    constexpr int32_t gFwCnt[3] = {2, (Mode == 0) ? 1 : 3, 2};
    constexpr int32_t gDf0[3] = {0, (Mode == 0) ? 0 : -1, -1};
    uint64_t hashes[64] = {};
    int32_t uCnt = 0;
    for (int32_t gi = 0; gi < 3; ++gi) {
        uint8_t gm[42] = {};
        int32_t gmLen = 0;
        for (int32_t c1 = gLo[gi]; c1 <= gHi[gi]; ++c1) {
            for (int32_t fwi = 0; fwi < gFwCnt[gi]; ++fwi) {
                const int32_t df = gDf0[gi] + fwi;
                for (int32_t n1 = 0; n1 < 7; ++n1) {
                    uint8_t sig[256] = {};
                    bool nz = false;
                    for (int32_t i = 0; i < 256; ++i)
                        sig[i] = ZB;
                    for (int32_t n0 = 0; n0 < 16; ++n0) {
                        const int32_t n = n1 * 16 + n0;
                        const int32_t sr = n / W;
                        const int32_t ow = n - sr * W;
                        for (int32_t kh = 0; kh < K; ++kh) {
                            const int32_t ir = sr + kh - PAD;
                            const int32_t dfN = (ir >= 0) ? (ir / FOLD) : -((-ir + FOLD - 1) / FOLD);
                            if (dfN != df)
                                continue;
                            const int32_t srIn = ir - dfN * FOLD;
                            for (int32_t kw = 0; kw < K; ++kw) {
                                const int32_t iw = ow + kw - PAD;
                                if (iw < 0 || iw >= W)
                                    continue;
                                const int32_t cf = srIn * W + iw;
                                if ((cf >> 4) != c1)
                                    continue;
                                sig[n0 * 16 + (cf & 15)] = static_cast<uint8_t>((kh * K + kw) * 2);
                                nz = true;
                            }
                        }
                    }
                    if (!nz) {
                        gm[gmLen++] = 0U; // 零分形映射至前 7 槽之一
                    } else {
                        uint64_t h = DwLimit::kSignatureSeed;
                        for (int32_t i = 0; i < 256; ++i) {
                            h ^= sig[i];
                            h *= DwLimit::kSignaturePrime;
                        }
                        int32_t found = -1;
                        for (int32_t ui = 0; ui < uCnt; ++ui) {
                            if (hashes[ui] != h)
                                continue;
                            bool eq = true;
                            for (int32_t i = 0; i < 256; ++i) {
                                if (sp.taps.data[ui * 256 + i] != sig[i]) {
                                    eq = false;
                                    break;
                                }
                            }
                            if (eq) {
                                found = ui;
                                break;
                            }
                        }
                        if (found < 0) {
                            found = uCnt++;
                            hashes[found] = h;
                            for (int32_t i = 0; i < 256; ++i)
                                sp.taps.data[found * 256 + i] = sig[i];
                        }
                        gm[gmLen++] = static_cast<uint8_t>(7 + found);
                    }
                }
            }
        }
        // 压缩为 srcStride=1 合法的 load_cbuf_to_cb 列表（连续 0 最多 7 合并为 srcFr=0,rep=k；连续递增 srcFr+1 合并为 rep=k）
        int32_t i = 0;
        uint8_t ln = 0U;
        while (i < gmLen) {
            if (gm[i] == 0U) {
                int32_t j = i + 1;
                while (j < gmLen && gm[j] == 0U && (j - i) < 7)
                    ++j;
                sp.loads.g[gi][ln++] = {static_cast<uint8_t>(i), 0U, static_cast<uint8_t>(j - i), 0U};
                i = j;
            } else {
                int32_t j = i + 1;
                while (j < gmLen && gm[j] == static_cast<uint8_t>(gm[j - 1] + 1U))
                    ++j;
                sp.loads.g[gi][ln++] = {static_cast<uint8_t>(i), gm[i], static_cast<uint8_t>(j - i), 0U};
                i = j;
            }
        }
        sp.loads.n[gi] = ln;
    }
    return sp;
}

template <int32_t Mode> struct Dw2dRf112Plan {
    static constexpr Dw2dRf112Spec<Mode> SPEC = MakeDw2dRf112Spec<Mode>();
};

template <int32_t Mode> constexpr Dw2dRf112TapTable<Dw2dRf112Spec<Mode>::NUNIQ> MakeDw2dRf112Taps()
{
    return Dw2dRf112Plan<Mode>::SPEC.taps;
}

alignas(512) __gm__ static constexpr Dw2dRf112TapTable<22> DW2D_G_RF112_TAPS_M0 = MakeDw2dRf112Taps<0>();
alignas(512) __gm__ static constexpr Dw2dRf112TapTable<38> DW2D_G_RF112_TAPS_M1 = MakeDw2dRf112Taps<1>();
alignas(512) __gm__ static constexpr Dw2dRf112TapTable<16> DW2D_G_RF112_TAPS_M2 = MakeDw2dRf112Taps<2>();

class DepthwiseConv2DToeplitzLeanHalf
{
  public:
    template <event_t E0, event_t E1> struct StaticEvPair {
        __aicore__ inline event_t operator[](uint32_t i) const
        {
            return i ? E1 : E0;
        }
    };

    struct DiagMask {
        uint64_t lo0, hi0, lo1, hi1;
        bool has0, has1;
    };

    __aicore__ inline DepthwiseConv2DToeplitzLeanHalf() {}

    __aicore__ static inline int64_t MinI64(int64_t a, int64_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ static inline int32_t MinI32(int32_t a, int32_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ static inline int64_t FloorDiv16(int64_t x)
    {
        return x >= 0 ? (x >> 4) : -((-x + 15) >> 4);
    }

    __aicore__ static constexpr DiagMask MakeDiagMask16(int32_t dShift)
    {
        DiagMask m{0ULL, 0ULL, 0ULL, 0ULL, false, false};
        if (dShift <= -16 || dShift >= 16)
            return m;
        for (int32_t nc = 0; nc < 8; ++nc) {
            const int32_t kc = nc + dShift;
            if (kc >= 0 && kc < 16) {
                const int32_t bit = nc * 16 + kc;
                if (bit < 64)
                    m.lo0 |= (1ULL << bit);
                else
                    m.hi0 |= (1ULL << (bit - 64));
                m.has0 = true;
            }
        }
        for (int32_t nc = 8; nc < 16; ++nc) {
            const int32_t kc = nc + dShift;
            if (kc >= 0 && kc < 16) {
                const int32_t bit = (nc - 8) * 16 + kc;
                if (bit < 64)
                    m.lo1 |= (1ULL << bit);
                else
                    m.hi1 |= (1ULL << (bit - 64));
                m.has1 = true;
            }
        }
        return m;
    }

    template <bool IsK5, int32_t KW>
    __aicore__ static inline void FillRf2CoreKw(const LocalTensor<half>& matCur, const LocalTensor<half>& wUb,
                                                uint32_t wOff)
    {
        constexpr int32_t DW = KW - 2;
        constexpr DiagMask DM_SR = MakeDiagMask16(DW - 16);
        constexpr DiagMask DM_SC = MakeDiagMask16(DW);
        constexpr DiagMask DM_SL = MakeDiagMask16(DW + 16);
        constexpr DiagMask DM_EOLO = MakeDiagMask16(DW - 8);
        constexpr DiagMask DM_EOHI = MakeDiagMask16(DW + 8);
        if constexpr (IsK5 ? (KW > 0) : (KW > 1))
            PipeBarrier<PIPE_V>();
        const uint32_t col = static_cast<uint32_t>(IsK5 ? KW : (KW - 1));
        constexpr uint32_t step = IsK5 ? 5U : 3U;
        const half v1 = wUb.GetValue(wOff + (IsK5 ? 1U : 0U) * step + col);
        const half v2 = wUb.GetValue(wOff + (IsK5 ? 2U : 1U) * step + col);
        const half v3 = wUb.GetValue(wOff + (IsK5 ? 3U : 2U) * step + col);
        half v0 = static_cast<half>(0), v4 = static_cast<half>(0);
        if constexpr (IsK5) {
            v0 = wUb.GetValue(wOff + col);
            v4 = wUb.GetValue(wOff + 4U * 5U + col);
        }
        if constexpr (DM_SR.has0) {
            uint64_t mk[2] = {DM_SR.lo0, DM_SR.hi0};
            Duplicate(matCur[1U * 256U], v2, mk, 1, 1, 8);
            if constexpr (IsK5) {
                Duplicate(matCur[0U], v0, mk, 1, 1, 8);
                Duplicate(matCur[2U * 256U], v4, mk, 1, 1, 8);
            }
        }
        if constexpr (DM_SR.has1) {
            uint64_t mk[2] = {DM_SR.lo1, DM_SR.hi1};
            Duplicate(matCur[1U * 256U + 128U], v2, mk, 1, 1, 8);
            if constexpr (IsK5) {
                Duplicate(matCur[128U], v0, mk, 1, 1, 8);
                Duplicate(matCur[2U * 256U + 128U], v4, mk, 1, 1, 8);
            }
        }
        if constexpr (DM_SC.has0) {
            uint64_t mk[2] = {DM_SC.lo0, DM_SC.hi0};
            Duplicate(matCur[4U * 256U], v2, mk, 1, 1, 8);
            if constexpr (IsK5) {
                Duplicate(matCur[3U * 256U], v0, mk, 1, 1, 8);
                Duplicate(matCur[5U * 256U], v4, mk, 1, 1, 8);
            }
        }
        if constexpr (DM_SC.has1) {
            uint64_t mk[2] = {DM_SC.lo1, DM_SC.hi1};
            Duplicate(matCur[4U * 256U + 128U], v2, mk, 1, 1, 8);
            if constexpr (IsK5) {
                Duplicate(matCur[3U * 256U + 128U], v0, mk, 1, 1, 8);
                Duplicate(matCur[5U * 256U + 128U], v4, mk, 1, 1, 8);
            }
        }
        if constexpr (DM_SL.has0) {
            uint64_t mk[2] = {DM_SL.lo0, DM_SL.hi0};
            Duplicate(matCur[7U * 256U], v2, mk, 1, 1, 8);
            if constexpr (IsK5) {
                Duplicate(matCur[6U * 256U], v0, mk, 1, 1, 8);
                Duplicate(matCur[8U * 256U], v4, mk, 1, 1, 8);
            }
        }
        if constexpr (DM_SL.has1) {
            uint64_t mk[2] = {DM_SL.lo1, DM_SL.hi1};
            Duplicate(matCur[7U * 256U + 128U], v2, mk, 1, 1, 8);
            if constexpr (IsK5) {
                Duplicate(matCur[6U * 256U + 128U], v0, mk, 1, 1, 8);
                Duplicate(matCur[8U * 256U + 128U], v4, mk, 1, 1, 8);
            }
        }
        if constexpr (DM_EOLO.has0) {
            uint64_t mk[2] = {DM_EOLO.lo0, DM_EOLO.hi0};
            Duplicate(matCur[13U * 256U], v1, mk, 1, 1, 8);
            Duplicate(matCur[14U * 256U], v3, mk, 1, 1, 8);
        }
        if constexpr (DM_EOLO.has1) {
            uint64_t mk[2] = {DM_EOLO.lo1, DM_EOLO.hi1};
            Duplicate(matCur[13U * 256U + 128U], v1, mk, 1, 1, 8);
            Duplicate(matCur[14U * 256U + 128U], v3, mk, 1, 1, 8);
        }
        if constexpr (DM_EOHI.has0) {
            uint64_t mk[2] = {DM_EOHI.lo0, DM_EOHI.hi0};
            Duplicate(matCur[23U * 256U], v1, mk, 1, 1, 8);
            Duplicate(matCur[24U * 256U], v3, mk, 1, 1, 8);
        }
        if constexpr (DM_EOHI.has1) {
            uint64_t mk[2] = {DM_EOHI.lo1, DM_EOHI.hi1};
            Duplicate(matCur[23U * 256U + 128U], v1, mk, 1, 1, 8);
            Duplicate(matCur[24U * 256U + 128U], v3, mk, 1, 1, 8);
        }
    }

    __aicore__ static constexpr DiagMask MakeDiagMask16S2(int32_t dShift)
    {
        DiagMask m{0ULL, 0ULL, 0ULL, 0ULL, false, false};
        for (int32_t nc = 0; nc < 8; ++nc) {
            const int32_t kc = 2 * nc + dShift;
            if (kc >= 0 && kc < 16) {
                const int32_t bit = nc * 16 + kc;
                if (bit < 64)
                    m.lo0 |= (1ULL << bit);
                else
                    m.hi0 |= (1ULL << (bit - 64));
                m.has0 = true;
            }
        }
        for (int32_t nc = 8; nc < 16; ++nc) {
            const int32_t kc = 2 * nc + dShift;
            if (kc >= 0 && kc < 16) {
                const int32_t bit = (nc - 8) * 16 + kc;
                if (bit < 64)
                    m.lo1 |= (1ULL << bit);
                else
                    m.hi1 |= (1ULL << (bit - 64));
                m.has1 = true;
            }
        }
        return m;
    }

    __aicore__ static constexpr uint64_t MakeDiagMask16U32(int32_t dShift, int32_t q)
    {
        uint64_t m = 0ULL;
        for (int32_t r = 0; r < 4; ++r) {
            const int32_t nc = q * 4 + r;
            const int32_t kc = nc + dShift;
            if (kc >= 0 && kc < 16) {
                m |= (1ULL << (r * 16 + kc));
            }
        }
        return m;
    }

    // so each channel's full Kx16x16 Toeplitz block is packed in ONE single Gather instruction
    template <int32_t K, int32_t Slot>
    __aicore__ static inline void BuildSymGatherIdx(const LocalTensor<uint32_t>& gIdx)
    {
        constexpr int32_t P = K / 2;
        constexpr int32_t SENTINEL = K * K * 2;
        auto gI32 = gIdx.template ReinterpretCast<int32_t>();
        Duplicate(gI32, SENTINEL, 256);
        PipeBarrier<PIPE_V>();
        if constexpr (Slot == 1) {
            for (int32_t kw = 0; kw < K; ++kw) {
                if (kw > 0)
                    PipeBarrier<PIPE_V>();
                const int32_t dShift = kw - P;
                const int32_t val = kw * 2;
                for (int32_t q = 0; q < 4; ++q) {
                    const uint64_t m = MakeDiagMask16U32(dShift, q);
                    if (m != 0ULL) {
                        uint64_t mk[2] = {m, 0ULL};
                        Duplicate(gI32[static_cast<uint32_t>(q) * 64U], val, mk, 1, 1, 8);
                    }
                }
            }
        } else if constexpr (Slot == 0) {
            for (int32_t kw = 0; kw < P; ++kw) {
                if (kw > 0)
                    PipeBarrier<PIPE_V>();
                uint64_t mk[2] = {MakeDiagMask16U32(kw - P + 16, 0), 0ULL};
                Duplicate(gI32, kw * 2, mk, 1, 1, 8);
            }
        } else {
            for (int32_t kw = P + 1; kw < K; ++kw) {
                if (kw > P + 1)
                    PipeBarrier<PIPE_V>();
                uint64_t mk[2] = {MakeDiagMask16U32(kw - P - 16, 3), 0ULL};
                Duplicate(gI32[192U], kw * 2, mk, 1, 1, 8);
            }
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        for (int32_t kh = 1; kh < K; ++kh) {
            AddsI32Normal(gI32[static_cast<uint32_t>(kh) * 256U], gI32, kh * K * 2, 256U);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void FillSlotRange(const LocalTensor<half>& dstBase, const LocalTensor<half>& wRaw,
                                                int32_t ciBeg, int32_t ciEnd, int32_t khVal, int32_t kwVal,
                                                uint32_t slotElems, const DiagMask* dm)
    {
        const int32_t taps = khVal * kwVal;
        bool anyPrev = false;
        for (int32_t kw = 0; kw < kwVal; ++kw) {
            const DiagMask& m = dm[kw];
            if (!m.has0 && !m.has1)
                continue;
            if (anyPrev)
                PipeBarrier<PIPE_V>();
            anyPrev = true;
            uint64_t mk0[2] = {m.lo0, m.hi0};
            uint64_t mk1[2] = {m.lo1, m.hi1};
            for (int32_t ci = ciBeg; ci < ciEnd; ++ci) {
                const uint32_t chOff = static_cast<uint32_t>(ci - ciBeg) * slotElems;
                const int32_t wBase = ci * taps + kw;
                for (int32_t kh = 0; kh < khVal; ++kh) {
                    const uint32_t khOff = chOff + static_cast<uint32_t>(kh * 256);
                    const half wv = wRaw.GetValue(wBase + kh * kwVal);
                    if (m.has0)
                        Duplicate(dstBase[khOff], wv, mk0, 1, 1, 8);
                    if (m.has1)
                        Duplicate(dstBase[khOff + 128U], wv, mk1, 1, 1, 8);
                }
            }
        }
    }

    template <int32_t K, int32_t KW>
    __aicore__ static inline void FillSymSlot1Kw(const LocalTensor<half>& matAll, const LocalTensor<half>& wRaw,
                                                 int32_t cb, int32_t ce)
    {
        constexpr int32_t P = K / 2;
        constexpr uint32_t SLOT_ELEMS = static_cast<uint32_t>(K * 256);
        constexpr DiagMask DM = MakeDiagMask16(KW - P);
        uint64_t mk0[2] = {DM.lo0, DM.hi0};
        uint64_t mk1[2] = {DM.lo1, DM.hi1};
        if constexpr (KW > 0)
            PipeBarrier<PIPE_V>();
        for (int32_t ci = cb; ci < ce; ++ci) {
            const uint32_t base0 = static_cast<uint32_t>(ci) * SLOT_ELEMS;
            const int32_t wBase = ci * (K * K) + KW;
            for (int32_t kh = 0; kh < K; ++kh) {
                const half wv = wRaw.GetValue(wBase + kh * K);
                const uint32_t off = base0 + static_cast<uint32_t>(kh) * 256U;
                Duplicate(matAll[off], wv, mk0, 1, 1, 8);
                Duplicate(matAll[off + 128U], wv, mk1, 1, 1, 8);
            }
        }
    }

    template <int32_t K, int32_t S>
    __aicore__ static inline void FillSymSlot02Pair(const LocalTensor<half>& matAll, const LocalTensor<half>& wRaw,
                                                    uint32_t sl2Base, int32_t cb, int32_t ce)
    {
        constexpr int32_t P = K / 2;
        constexpr uint32_t SLOT_ELEMS = static_cast<uint32_t>(K * 256);
        constexpr int32_t KW_L = S;
        constexpr int32_t KW_R = K - 1 - S;
        constexpr DiagMask DM_L = MakeDiagMask16(KW_L - P + 16);
        constexpr DiagMask DM_R = MakeDiagMask16(KW_R - P - 16);
        uint64_t mkL[2] = {DM_L.lo0, DM_L.hi0};
        uint64_t mkR[2] = {DM_R.lo1, DM_R.hi1};
        if constexpr (S > 0)
            PipeBarrier<PIPE_V>();
        for (int32_t ci = cb; ci < ce; ++ci) {
            const uint32_t base0 = static_cast<uint32_t>(ci) * SLOT_ELEMS;
            const uint32_t base2 = sl2Base + base0;
            const int32_t wBaseL = ci * (K * K) + KW_L;
            const int32_t wBaseR = ci * (K * K) + KW_R;
            for (int32_t kh = 0; kh < K; ++kh) {
                const uint32_t kOff = static_cast<uint32_t>(kh) * 256U;
                Duplicate(matAll[base0 + kOff], wRaw.GetValue(wBaseL + kh * K), mkL, 1, 1, 8);
                Duplicate(matAll[base2 + kOff + 128U], wRaw.GetValue(wBaseR + kh * K), mkR, 1, 1, 8);
            }
        }
    }

    template <int32_t K, int32_t KW, int32_t SHIFT_DELTA>
    __aicore__ static inline void FillSymSlotSingleLocal(const LocalTensor<half>& dstSlot, const half* wLoc, int32_t cb,
                                                         int32_t ce)
    {
        constexpr int32_t P = K / 2;
        constexpr uint32_t SLOT_ELEMS = static_cast<uint32_t>(K * 256);
        constexpr DiagMask DM = MakeDiagMask16(KW - P + SHIFT_DELTA);
        if constexpr (DM.has0 || DM.has1) {
            uint64_t mk0[2] = {DM.lo0, DM.hi0};
            uint64_t mk1[2] = {DM.lo1, DM.hi1};
            for (int32_t ci = cb; ci < ce; ++ci) {
                const uint32_t chBase = static_cast<uint32_t>(ci) * SLOT_ELEMS;
                const int32_t wBase = ci * (K * K) + KW;
                for (int32_t kh = 0; kh < K; ++kh) {
                    const half wv = wLoc[wBase + kh * K];
                    const uint32_t off = chBase + static_cast<uint32_t>(kh) * 256U;
                    if constexpr (DM.has0)
                        Duplicate(dstSlot[off], wv, mk0, 1, 1, 8);
                    if constexpr (DM.has1)
                        Duplicate(dstSlot[off + 128U], wv, mk1, 1, 1, 8);
                }
            }
        }
    }

    __aicore__ static inline uint32_t NonFinHalf(half v)
    {
        uint16_t bits = 0U;
        __builtin_memcpy(&bits, &v, sizeof(bits));
        return ((bits & DwBits::kHalfExponent) == DwBits::kHalfExponent) ? 1U : 0U;
    }

    __aicore__ static inline uint32_t NonFinFloat(float v)
    {
        uint32_t bits = 0U;
        __builtin_memcpy(&bits, &v, sizeof(bits));
        return ((bits & DwBits::kFloatExponent) == DwBits::kFloatExponent) ? 1U : 0U;
    }

    // 下采样的输入分形和核列决定掩码，与数据和平台无关（支持 GlobalTensor 与预取 LocalTensor）。
    template <int32_t K, int32_t Slot, int32_t Kw = 0, typename WeightT = GlobalTensor<half>>
    __aicore__ static inline void FillDownsampleSlot(const LocalTensor<half>& dst, WeightT& weights,
                                                     int64_t firstChannel, int32_t channels, uint32_t matrixElements)
    {
        constexpr int32_t shift = Kw - K / 2 - (Slot - 1) * 16;
        constexpr auto mask = MakeDiagMask16S2(shift);
        if constexpr (mask.has0 || mask.has1) {
            constexpr auto prev = MakeDiagMask16S2(shift - 1);
            // WAW：相邻有效核列的 Duplicate 共用同一个分形，先让 PIPE_V 完成前一列。
            if constexpr (Kw > 0 && (prev.has0 || prev.has1))
                PipeBarrier<PIPE_V>();
            uint64_t first[2] = {mask.lo0, mask.hi0}, second[2] = {mask.lo1, mask.hi1};
            for (int32_t ch = 0; ch < channels; ++ch) {
                const int64_t base = (firstChannel + ch) * (K * K) + Kw;
                for (int32_t row = 0; row < K; ++row) {
                    const half value = weights.GetValue(static_cast<uint32_t>(base + row * K));
                    const uint32_t offset = static_cast<uint32_t>(ch) * matrixElements + row * 256U;
                    if constexpr (mask.has0)
                        Duplicate(dst[offset], value, first, 1, 1, 8);
                    if constexpr (mask.has1)
                        Duplicate(dst[offset + 128U], value, second, 1, 1, 8);
                }
            }
        }
        if constexpr (Kw + 1 < K)
            FillDownsampleSlot<K, Slot, Kw + 1, WeightT>(dst, weights, firstChannel, channels, matrixElements);
    }

    template <int32_t K, int32_t Slot = 0, typename WeightT = GlobalTensor<half>>
    __aicore__ static inline void FillDownsampleMatrix(const LocalTensor<half>& dst, WeightT& weights,
                                                       int64_t firstChannel, int32_t channels, uint32_t matrixElements,
                                                       bool crosses64K)
    {
        // WAW：跨 64 KiB 的旧硬件地址段沿用通用打包器的分形间屏障。
        if constexpr (Slot > 0) {
            if (crosses64K)
                PipeBarrier<PIPE_V>();
        }
        FillDownsampleSlot<K, Slot, 0, WeightT>(dst[Slot * K * 256U], weights, firstChannel, channels, matrixElements);
        if constexpr (Slot + 1 < (K == 3 ? 3 : 4))
            FillDownsampleMatrix<K, Slot + 1, WeightT>(dst, weights, firstChannel, channels, matrixElements,
                                                       crosses64K);
    }

    template <typename WeightT>
    __aicore__ static inline void FillSlotRangeGm(const LocalTensor<half>& dstBase, WeightT& wSrc, int64_t cFirst,
                                                  int32_t ciBeg, int32_t ciEnd, int32_t khVal, int32_t kwVal,
                                                  uint32_t slotElems, const DiagMask dm[7])
    {
        const int64_t taps = static_cast<int64_t>(khVal * kwVal);
        bool anyPrev = false;
        for (int32_t kw = 0; kw < kwVal; ++kw) {
            const DiagMask& m = dm[kw];
            if (!m.has0 && !m.has1)
                continue;
            if (anyPrev)
                PipeBarrier<PIPE_V>();
            anyPrev = true;
            uint64_t mk0[2] = {m.lo0, m.hi0};
            uint64_t mk1[2] = {m.lo1, m.hi1};
            for (int32_t ci = ciBeg; ci < ciEnd; ++ci) {
                const uint32_t chOff = static_cast<uint32_t>(ci - ciBeg) * slotElems;
                const int64_t wBase = (cFirst + static_cast<int64_t>(ci)) * taps + static_cast<int64_t>(kw);
                for (int32_t kh = 0; kh < khVal; ++kh) {
                    const uint32_t khOff = chOff + static_cast<uint32_t>(kh * 256);
                    const half wv = wSrc.GetValue(wBase + static_cast<int64_t>(kh * kwVal));
                    if (m.has0)
                        Duplicate(dstBase[khOff], wv, mk0, 1, 1, 8);
                    if (m.has1)
                        Duplicate(dstBase[khOff + 128U], wv, mk1, 1, 1, 8);
                }
            }
        }
    }

    template <int32_t K, int32_t KW>
    __aicore__ static inline void FillSymContigUbKw(const LocalTensor<half>& matAll, const LocalTensor<half>& wRaw,
                                                    int32_t cb, int32_t ce, uint32_t& anyNf)
    {
        constexpr int32_t P = K / 2;
        constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
        constexpr uint32_t SLOT = static_cast<uint32_t>(K * 256);
        constexpr uint32_t WMAT = 3U * SLOT;
        constexpr DiagMask DM1 = MakeDiagMask16(KW - P);
        constexpr DiagMask DM0 = MakeDiagMask16(KW - P + 16);
        constexpr DiagMask DM2 = MakeDiagMask16(KW - P - 16);
        uint64_t mk10[2] = {DM1.lo0, DM1.hi0}, mk11[2] = {DM1.lo1, DM1.hi1};
        uint64_t mk0[2] = {DM0.lo0, DM0.hi0}, mk2[2] = {DM2.lo1, DM2.hi1};
        if constexpr (KW > 0)
            PipeBarrier<PIPE_V>();
        for (int32_t ci = cb; ci < ce; ++ci) {
            const uint32_t base = static_cast<uint32_t>(ci) * WMAT;
            const uint32_t wBase = static_cast<uint32_t>(ci) * TAPS + static_cast<uint32_t>(KW);
            for (int32_t kh = 0; kh < K; ++kh) {
                (void)anyNf;
                const half wv = wRaw.GetValue(wBase + static_cast<uint32_t>(kh * K));
                const uint32_t kOff = static_cast<uint32_t>(kh) * 256U;
                Duplicate(matAll[base + SLOT + kOff], wv, mk10, 1, 1, 8);
                Duplicate(matAll[base + SLOT + kOff + 128U], wv, mk11, 1, 1, 8);
                if constexpr (KW < P)
                    Duplicate(matAll[base + kOff], wv, mk0, 1, 1, 8);
                if constexpr (KW > P)
                    Duplicate(matAll[base + 2U * SLOT + kOff + 128U], wv, mk2, 1, 1, 8);
            }
        }
    }

    template <int32_t K, int32_t KW>
    __aicore__ static inline void FillSymContigGmKw(const LocalTensor<half>& matAll, GlobalTensor<half>& wGm,
                                                    int64_t cFirst, int32_t cb, int32_t ce, uint32_t& anyNf)
    {
        constexpr int32_t P = K / 2;
        constexpr uint32_t SLOT = static_cast<uint32_t>(K * 256);
        constexpr uint32_t WMAT = 3U * SLOT;
        constexpr DiagMask DM1 = MakeDiagMask16(KW - P);
        constexpr DiagMask DM0 = MakeDiagMask16(KW - P + 16);
        constexpr DiagMask DM2 = MakeDiagMask16(KW - P - 16);
        uint64_t mk10[2] = {DM1.lo0, DM1.hi0}, mk11[2] = {DM1.lo1, DM1.hi1};
        uint64_t mk0[2] = {DM0.lo0, DM0.hi0}, mk2[2] = {DM2.lo1, DM2.hi1};
        if constexpr (KW > 0)
            PipeBarrier<PIPE_V>();
        for (int32_t ci = cb; ci < ce; ++ci) {
            const uint32_t base = static_cast<uint32_t>(ci) * WMAT;
            const int64_t wBase = (cFirst + static_cast<int64_t>(ci)) * static_cast<int64_t>(K * K) + KW;
            for (int32_t kh = 0; kh < K; ++kh) {
                (void)anyNf;
                const half wv = wGm.GetValue(wBase + static_cast<int64_t>(kh * K));
                const uint32_t kOff = static_cast<uint32_t>(kh) * 256U;
                Duplicate(matAll[base + SLOT + kOff], wv, mk10, 1, 1, 8);
                Duplicate(matAll[base + SLOT + kOff + 128U], wv, mk11, 1, 1, 8);
                if constexpr (KW < P)
                    Duplicate(matAll[base + kOff], wv, mk0, 1, 1, 8);
                if constexpr (KW > P)
                    Duplicate(matAll[base + 2U * SLOT + kOff + 128U], wv, mk2, 1, 1, 8);
            }
        }
    }

    struct LeanCfg {
        int64_t cFirst, numChCore, firstSubStart, lastSubEnd;
        int64_t batchGroups, batchChunk, bWave;
        int64_t rowGroups, rgGroups, rgChunk, subPerCh;
        int64_t wC1, owC1, relMin, relMax, numSlots, wMatFrac;
        uint64_t wMatElems, wMatBytes;
        uint64_t totalWaves, xSlotElems;
        uint64_t yOffBufBytes;
        uint32_t yOffSlotElems;
        int64_t stValidRows;
        bool stagedX;
        bool offloadY;
        bool aicOnly;
        GM_ADDR bAddr;
    };

    // Idle-AIV aligned-L2 output offload (layoutMode=32): reads 32B-aligned contiguous Fixpipe bursts
    __aicore__ __attribute__((noinline)) void RunAivOffloadY(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                             GM_ADDR y, GlobalTensor<half>& wsY0,
                                                             GlobalTensor<half>& wsY1, TPipe& pipe,
                                                             const LocalTensor<half>& yOffBase, uint32_t subIdx)
    {
        if ASCEND_IS_AIV {
            GlobalTensor<half> yGm;
            yGm.SetGlobalBuffer((__gm__ half*)y);
            const int64_t outPlane = d.oh * d.ow;
            const int64_t yBatchStep = d.c * outPlane;
            const int64_t bWave = cfg.bWave;
            const int64_t owAl16 = cfg.owC1 * 16;
            const bool alignedOw = ((d.ow & 15) == 0);
            const bool splitBatch = (bWave >= 2);
            const int64_t bSplit = (bWave + 1) / 2;
            const int64_t myBBeg = splitBatch ? ((subIdx == 0U) ? 0 : bSplit) : 0;
            const int64_t myBEnd = splitBatch ? ((subIdx == 0U) ? bSplit : bWave) : 1;
            const int64_t myBCnt = myBEnd - myBBeg;
            const int64_t bWavesPerBg =
                static_cast<int64_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(bWave));
            auto yBuf0 = yOffBase;
            auto yBuf1 = yOffBase[cfg.yOffSlotElems];
            const event_t evM2M3[2] = {static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE3>()),
                                       static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE3>())};
            const event_t evM3M2[2] = {static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>()),
                                       static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>())};
            SetFlag<HardEvent::MTE3_MTE2>(evM3M2[0]);
            SetFlag<HardEvent::MTE3_MTE2>(evM3M2[1]);
            uint64_t gWave = 0ULL;
            if (cfg.rowGroups == 1) {
                const int64_t curOh = d.oh;
                const int64_t ohSplit = (curOh + 1) / 2;
                const int64_t myOhBeg = splitBatch ? 0 : ((subIdx == 0U) ? 0 : ohSplit);
                const int64_t myOhEnd = splitBatch ? curOh : ((subIdx == 0U) ? ohSplit : curOh);
                const int64_t myOhCnt = myOhEnd - myOhBeg;
                const int64_t batchStrideWs = curOh * owAl16;
                const uint64_t myWsOff =
                    static_cast<uint64_t>(splitBatch ? (myBBeg * batchStrideWs) : (myOhBeg * owAl16));
                const uint16_t myReadBlks =
                    static_cast<uint16_t>((splitBatch ? (myBCnt * batchStrideWs) : (myOhCnt * owAl16)) >> 4);
                const uint16_t oneBatchBlks = static_cast<uint16_t>(batchStrideWs >> 4);
                const DataCopyExtParams extRow{static_cast<uint16_t>(splitBatch ? curOh : myOhCnt),
                                               static_cast<uint32_t>(d.ow * 2), 0U, 0U, 0U};
                int64_t ci = 0;
                int64_t bg = cfg.firstSubStart;
                int64_t bgEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : cfg.batchGroups;
                int64_t wb = 0;
                while (ci < cfg.numChCore) {
                    const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(4U + bs));
                    if (myReadBlks > 0U) {
                        WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[bs]);
                        DataCopy(bs ? yBuf1 : yBuf0, (bs ? wsY1 : wsY0)[myWsOff], DataCopyParams{1, myReadBlks, 0, 0});
                    }
                    if (gWave + 2ULL < cfg.totalWaves) {
                        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(6U + bs));
                    }
                    if (myReadBlks > 0U) {
                        SetFlag<HardEvent::MTE2_MTE3>(evM2M3[bs]);
                        WaitFlag<HardEvent::MTE2_MTE3>(evM2M3[bs]);
                        auto ySrc = bs ? yBuf1 : yBuf0;
                        const int64_t nbCur = bg * cfg.batchChunk + wb * bWave;
                        const int64_t yBase = (nbCur * d.c + (cfg.cFirst + ci)) * outPlane;
                        if (splitBatch) {
                            if (alignedOw) {
                                for (int64_t bi = 0; bi < myBCnt; ++bi) {
                                    DataCopy(yGm[yBase + (myBBeg + bi) * yBatchStep],
                                             ySrc[static_cast<uint32_t>(bi * batchStrideWs)],
                                             DataCopyParams{1, oneBatchBlks, 0, 0});
                                }
                            } else {
                                for (int64_t bi = 0; bi < myBCnt; ++bi) {
                                    DataCopyPad(yGm[yBase + (myBBeg + bi) * yBatchStep],
                                                ySrc[static_cast<uint32_t>(bi * batchStrideWs)], extRow);
                                }
                            }
                        } else {
                            if (alignedOw) {
                                DataCopy(yGm[yBase + myOhBeg * d.ow], ySrc, DataCopyParams{1, myReadBlks, 0, 0});
                            } else {
                                DataCopyPad(yGm[yBase + myOhBeg * d.ow], ySrc, extRow);
                            }
                        }
                        SetFlag<HardEvent::MTE3_MTE2>(evM3M2[bs]);
                    }
                    ++wb;
                    if (wb == bWavesPerBg) {
                        wb = 0;
                        ++bg;
                        if (bg == bgEnd) {
                            ++ci;
                            bg = 0;
                            bgEnd = (ci == cfg.numChCore - 1) ? cfg.lastSubEnd : cfg.batchGroups;
                        }
                    }
                    ++gWave;
                }
            } else {
                const int64_t subPerCh = cfg.batchGroups * cfg.rgGroups;
                int64_t ci = 0;
                int64_t sub = cfg.firstSubStart;
                int64_t subEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : subPerCh;
                int64_t bg = cfg.firstSubStart / cfg.rgGroups;
                int64_t rgg = cfg.firstSubStart - bg * cfg.rgGroups;
                int64_t wb = 0;
                int64_t rg = rgg * cfg.rgChunk;
                int64_t rgEnd = MinI64(cfg.rowGroups, rg + cfg.rgChunk);
                while (ci < cfg.numChCore) {
                    const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                    const int64_t oh0 = rg * d.tileRows;
                    const int64_t curOh = MinI64(d.tileRows, d.oh - oh0);
                    const int64_t ohSplit = (curOh + 1) / 2;
                    const int64_t myOhBeg = splitBatch ? 0 : ((subIdx == 0U) ? 0 : ohSplit);
                    const int64_t myOhEnd = splitBatch ? curOh : ((subIdx == 0U) ? ohSplit : curOh);
                    const int64_t myOhCnt = myOhEnd - myOhBeg;
                    const int64_t batchStrideWs = curOh * owAl16;
                    const uint64_t myWsOff =
                        static_cast<uint64_t>(splitBatch ? (myBBeg * batchStrideWs) : (myOhBeg * owAl16));
                    const uint16_t myReadBlks =
                        static_cast<uint16_t>((splitBatch ? (myBCnt * batchStrideWs) : (myOhCnt * owAl16)) >> 4);
                    const uint16_t oneBatchBlks = static_cast<uint16_t>(batchStrideWs >> 4);
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(4U + bs));
                    if (myReadBlks > 0U) {
                        WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[bs]);
                        DataCopy(bs ? yBuf1 : yBuf0, (bs ? wsY1 : wsY0)[myWsOff], DataCopyParams{1, myReadBlks, 0, 0});
                    }
                    if (gWave + 2ULL < cfg.totalWaves) {
                        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(6U + bs));
                    }
                    if (myReadBlks > 0U) {
                        SetFlag<HardEvent::MTE2_MTE3>(evM2M3[bs]);
                        WaitFlag<HardEvent::MTE2_MTE3>(evM2M3[bs]);
                        auto ySrc = bs ? yBuf1 : yBuf0;
                        const int64_t nbCur = bg * cfg.batchChunk + wb * bWave;
                        const int64_t yBase = (nbCur * d.c + (cfg.cFirst + ci)) * outPlane + oh0 * d.ow;
                        if (splitBatch) {
                            if (alignedOw) {
                                for (int64_t bi = 0; bi < myBCnt; ++bi) {
                                    DataCopy(yGm[yBase + (myBBeg + bi) * yBatchStep],
                                             ySrc[static_cast<uint32_t>(bi * batchStrideWs)],
                                             DataCopyParams{1, oneBatchBlks, 0, 0});
                                }
                            } else {
                                const DataCopyExtParams extRow{static_cast<uint16_t>(curOh),
                                                               static_cast<uint32_t>(d.ow * 2), 0U, 0U, 0U};
                                for (int64_t bi = 0; bi < myBCnt; ++bi) {
                                    DataCopyPad(yGm[yBase + (myBBeg + bi) * yBatchStep],
                                                ySrc[static_cast<uint32_t>(bi * batchStrideWs)], extRow);
                                }
                            }
                        } else {
                            if (alignedOw) {
                                DataCopy(yGm[yBase + myOhBeg * d.ow], ySrc, DataCopyParams{1, myReadBlks, 0, 0});
                            } else {
                                DataCopyPad(yGm[yBase + myOhBeg * d.ow], ySrc,
                                            DataCopyExtParams{static_cast<uint16_t>(myOhCnt),
                                                              static_cast<uint32_t>(d.ow * 2), 0U, 0U, 0U});
                            }
                        }
                        SetFlag<HardEvent::MTE3_MTE2>(evM3M2[bs]);
                    }
                    ++rg;
                    if (rg == rgEnd) {
                        rg = rgg * cfg.rgChunk;
                        ++wb;
                        if (wb == bWavesPerBg) {
                            wb = 0;
                            ++sub;
                            if (sub < subEnd) {
                                ++rgg;
                                if (rgg == cfg.rgGroups) {
                                    rgg = 0;
                                    ++bg;
                                }
                                rg = rgg * cfg.rgChunk;
                                rgEnd = MinI64(cfg.rowGroups, rg + cfg.rgChunk);
                            } else {
                                ++ci;
                                sub = 0;
                                subEnd = (ci == cfg.numChCore - 1) ? cfg.lastSubEnd : subPerCh;
                                bg = 0;
                                rgg = 0;
                                rg = 0;
                                rgEnd = MinI64(cfg.rowGroups, cfg.rgChunk);
                            }
                        }
                    }
                    ++gWave;
                }
            }
            WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[0]);
            WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[1]);
            CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(3);
            pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(evM2M3[0]);
            pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(evM2M3[1]);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evM3M2[0]);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evM3M2[1]);
        }
    }

    template <int32_t K>
    __aicore__ __attribute__((noinline)) void
    RunAivSym(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg, GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
              GlobalTensor<half>& wsW, GlobalTensor<float>& wsBias, GlobalTensor<half>& wsY0, GlobalTensor<half>& wsY1)
    {
        if ASCEND_IS_AIV {
            constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
            constexpr uint32_t SLOT_ELEMS = static_cast<uint32_t>(K * 256);
            constexpr uint16_t S_BLK = static_cast<uint16_t>(K * 16);
            constexpr uint16_t DST_GAP = static_cast<uint16_t>(2 * S_BLK);
            constexpr uint64_t WMAT_ELEMS = 3ULL * static_cast<uint64_t>(SLOT_ELEMS);
            GlobalTensor<half> wGm;
            GlobalTensor<float> bGm;
            wGm.SetGlobalBuffer((__gm__ half*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            const bool hasBias = (d.hasBias != 0);
            const uint32_t subIdx = static_cast<uint32_t>(GetSubBlockIdx());
            const uint32_t bulkBElems = static_cast<uint32_t>(((cfg.numChCore + 7) / 8) * 8);
            const uint32_t sl2Base = static_cast<uint32_t>(cfg.numChCore) * SLOT_ELEMS;
            const uint32_t totalMatElems = (subIdx == 0U) ? sl2Base : (2U * sl2Base);
            const uint32_t fbOw = ((static_cast<uint32_t>(d.ow) + 63U) / 64U) * 64U;
            constexpr uint32_t WMAT_U32 = static_cast<uint32_t>(WMAT_ELEMS);
            const uint32_t nCh = static_cast<uint32_t>(cfg.numChCore);
            const uint32_t bulkWElems = (K == 7) ? (nCh * 96U) : (((nCh * TAPS + 15U) / 16U) * 16U);
            const uint32_t totalAligned = ((bulkWElems + 127U) / 128U) * 128U;
            const uint64_t gIdxB = (K == 7) ? (3ULL * SLOT_ELEMS * 4ULL) : 0ULL;
            const uint64_t singleUb = bulkWElems * 2ULL + nCh * WMAT_ELEMS * 2ULL + gIdxB +
                                      (hasBias ? (bulkBElems * 4ULL + nCh * 64ULL) : 0ULL) + DwLimit::kUbReserveBytes;
            const uint64_t singleDupBytes = bulkWElems * 2ULL + nCh * WMAT_ELEMS * 2ULL + gIdxB +
                                            (hasBias ? (bulkBElems * 4ULL + nCh * 64ULL) : 0ULL);
            const bool singleAiv =
                (!cfg.offloadY) && (static_cast<uint64_t>(d.h) * static_cast<uint64_t>(d.w) <= 16384ULL) &&
                (singleDupBytes <= DwLimit::kVectorAddressBytes) && (singleUb <= DecodeUbBytes(d.tileWidth));
            if (singleAiv && subIdx == 1U) {
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(0);
                if (cfg.numChCore > 1)
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(1);
                if (cfg.numChCore > 4)
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(2);
                return;
            }
            const uint32_t matElems = singleAiv ? (nCh * WMAT_U32) : totalMatElems;
            const bool doBias = hasBias && (singleAiv || subIdx == 1U);
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            const int32_t c1 = MinI32(numChI32, 1), c2 = MinI32(numChI32, 4);
            const int32_t wBegs[3] = {0, c1, c2}, wEnds[3] = {c1, c2, numChI32};
            if constexpr (K == 7) {
                constexpr uint32_t TAPS_STRIDE = 96U;
                const uint32_t totalIdxElems =
                    singleAiv ? (3U * SLOT_ELEMS) : ((subIdx == 0U) ? SLOT_ELEMS : (2U * SLOT_ELEMS));
                TPipe pipe;
                TBuf<TPosition::VECCALC> wRawBuf, matBuf, gIdxBuf, bBulkBuf, biasBulkBuf, yOffBuf;
                // 前置所有受 vector_dup/Duplicate 写入的小缓冲严格落在 <64KiB 低址区，仅由 32-bit Gather 写的 matBuf 后置
                pipe.InitBuffer(wRawBuf, bulkWElems * 2U);
                pipe.InitBuffer(gIdxBuf, totalIdxElems * 4U);
                if (doBias) {
                    pipe.InitBuffer(bBulkBuf, bulkBElems * 4U);
                    pipe.InitBuffer(biasBulkBuf, nCh * 64U);
                }
                pipe.InitBuffer(matBuf, matElems * 2U);
                if (cfg.offloadY)
                    pipe.InitBuffer(yOffBuf, static_cast<uint32_t>(cfg.yOffBufBytes));
                const event_t evM2S = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_S>());
                const event_t evM2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
                const event_t evVM2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
                const event_t evVM3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
                const event_t evVS = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_S>());
                auto wRaw = wRawBuf.Get<half>(), matAll = matBuf.Get<half>();
                auto gIdxBase = gIdxBuf.Get<uint32_t>();
                auto gIdx0 = gIdxBase, gIdx1 = (singleAiv || subIdx == 1U) ? gIdxBase[SLOT_ELEMS] : gIdxBase;
                auto gIdx2 = singleAiv ? gIdxBase[2U * SLOT_ELEMS] : gIdxBase;
                LocalTensor<float> bBulk, biasBulk;
                if (doBias) {
                    bBulk = bBulkBuf.Get<float>();
                    biasBulk = biasBulkBuf.Get<float>();
                }
                Duplicate(wRaw, static_cast<half>(0), bulkWElems);
                SetFlag<HardEvent::V_MTE2>(evVM2);
                WaitFlag<HardEvent::V_MTE2>(evVM2);
                DataCopyPad(wRaw, wGm[cfg.cFirst * 49], DataCopyExtParams{static_cast<uint16_t>(nCh), 98U, 0U, 2U, 0U},
                            DataCopyPadExtParams<half>{true, 0U, 15U, static_cast<half>(0)});
                SetFlag<HardEvent::MTE2_V>(evM2V);
                if (doBias) {
                    const uint8_t bPad = static_cast<uint8_t>(bulkBElems - nCh);
                    DataCopyPad(bBulk, bGm[cfg.cFirst], DataCopyExtParams{1U, nCh * 4U, 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
                    SetFlag<HardEvent::MTE2_S>(evM2S);
                }
                if (singleAiv) {
                    BuildSymGatherIdx<7, 0>(gIdx0);
                    BuildSymGatherIdx<7, 1>(gIdx1);
                    BuildSymGatherIdx<7, 2>(gIdx2);
                } else if (subIdx == 0U) {
                    BuildSymGatherIdx<7, 1>(gIdx0);
                } else {
                    BuildSymGatherIdx<7, 0>(gIdx0);
                    BuildSymGatherIdx<7, 2>(gIdx1);
                }
                WaitFlag<HardEvent::MTE2_V>(evM2V);
                if (doBias)
                    WaitFlag<HardEvent::MTE2_S>(evM2S);
                for (int32_t wi = 0; wi < 3; ++wi) {
                    const int32_t cb = wBegs[wi], ce = wEnds[wi];
                    if (cb >= ce)
                        continue;
                    const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                    if (singleAiv) {
                        for (int32_t ci = cb; ci < ce; ++ci) {
                            const uint32_t chW = static_cast<uint32_t>(ci) * TAPS_STRIDE,
                                           chM = static_cast<uint32_t>(ci) * WMAT_U32;
                            Gather(matAll[chM], wRaw[chW], gIdx0, 0U, SLOT_ELEMS);
                            Gather(matAll[chM + SLOT_ELEMS], wRaw[chW], gIdx1, 0U, SLOT_ELEMS);
                            Gather(matAll[chM + 2U * SLOT_ELEMS], wRaw[chW], gIdx2, 0U, SLOT_ELEMS);
                        }
                        if (hasBias)
                            for (int32_t ci = cb; ci < ce; ++ci)
                                Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U],
                                          bBulk.GetValue(static_cast<uint32_t>(ci)), 16U);
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                        DataCopy(wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                 matAll[static_cast<uint32_t>(cb) * WMAT_U32],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt * 3U * S_BLK), 0, 0});
                        if (hasBias)
                            DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                     biasBulk[static_cast<uint32_t>(cb) * 16U],
                                     DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    } else if (subIdx == 0U) {
                        for (int32_t ci = cb; ci < ce; ++ci)
                            Gather(matAll[static_cast<uint32_t>(ci) * SLOT_ELEMS],
                                   wRaw[static_cast<uint32_t>(ci) * TAPS_STRIDE], gIdx0, 0U, SLOT_ELEMS);
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                        DataCopy(wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS + SLOT_ELEMS],
                                 matAll[static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                    } else {
                        for (int32_t ci = cb; ci < ce; ++ci) {
                            const uint32_t chW = static_cast<uint32_t>(ci) * TAPS_STRIDE,
                                           chM = static_cast<uint32_t>(ci) * SLOT_ELEMS;
                            Gather(matAll[chM], wRaw[chW], gIdx0, 0U, SLOT_ELEMS);
                            Gather(matAll[sl2Base + chM], wRaw[chW], gIdx1, 0U, SLOT_ELEMS);
                        }
                        if (hasBias)
                            for (int32_t ci = cb; ci < ce; ++ci)
                                Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U],
                                          bBulk.GetValue(static_cast<uint32_t>(ci)), 16U);
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                        const uint64_t wsOff = static_cast<uint64_t>(cb) * WMAT_ELEMS;
                        DataCopy(wsW[wsOff], matAll[static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                        DataCopy(wsW[wsOff + 2ULL * SLOT_ELEMS],
                                 matAll[sl2Base + static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                        if (hasBias)
                            DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                     biasBulk[static_cast<uint32_t>(cb) * 16U],
                                     DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    }
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                }
                if (cfg.offloadY)
                    RunAivOffloadY(d, cfg, y, wsY0, wsY1, pipe, yOffBuf.Get<half>(), subIdx);
                pipe.ReleaseEventID<HardEvent::MTE2_S>(evM2S);
                pipe.ReleaseEventID<HardEvent::MTE2_V>(evM2V);
                pipe.ReleaseEventID<HardEvent::V_MTE2>(evVM2);
                pipe.ReleaseEventID<HardEvent::V_MTE3>(evVM3);
                pipe.ReleaseEventID<HardEvent::V_S>(evVS);
                return;
            }
            const uint32_t rawElems = nCh * TAPS;
            if (singleAiv) {
                InitSocState();
                AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
                // 先按 32B 对齐分配批量权重量与偏置缓冲，替代逐 tap 标量 GM GetValue() 延迟
                auto wRaw = ub.Alloc<half>(bulkWElems);
                LocalTensor<float> bBulk;
                if (hasBias)
                    bBulk = ub.Alloc<float>(bulkBElems);
                auto matAll = ub.Alloc<half>(matElems);
                LocalTensor<float> biasBulk;
                if (hasBias)
                    biasBulk = ub.Alloc<float>(nCh * 16U);
                const uint8_t flatWPad = static_cast<uint8_t>(bulkWElems - rawElems);
                DataCopyPad(wRaw, wGm[cfg.cFirst * static_cast<int64_t>(TAPS)],
                            DataCopyExtParams{1U, rawElems * 2U, 0U, 0U, 0U},
                            DataCopyPadExtParams<half>{flatWPad != 0U, 0U, flatWPad, static_cast<half>(0)});
                if (hasBias) {
                    const uint8_t bPad = static_cast<uint8_t>(bulkBElems - nCh);
                    DataCopyPad(bBulk, bGm[cfg.cFirst], DataCopyExtParams{1U, nCh * 4U, 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
                }
                // 保护 wRaw/bBulk 从 MTE2 到 Scalar 读出的 RAW 冒险（两缓冲后续不再覆写）
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                // 与 wRaw/bBulk MTE2 重叠一次性清零全部 nCh 通道 matAll（singleDupBytes <= 64KB 严格免 16-bit 截断），消除 wi=1/2 重复清零与屏障。
                Duplicate(matAll, static_cast<half>(0), matElems);
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                uint32_t anyNf = 0U;
                for (int32_t wi = 0; wi < 3; ++wi) {
                    const int32_t cb = wBegs[wi], ce = wEnds[wi];
                    if (cb >= ce)
                        continue;
                    const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                    FillSymContigUbKw<K, 0>(matAll, wRaw, cb, ce, anyNf);
                    FillSymContigUbKw<K, 1>(matAll, wRaw, cb, ce, anyNf);
                    FillSymContigUbKw<K, 2>(matAll, wRaw, cb, ce, anyNf);
                    if constexpr (K >= 5) {
                        FillSymContigUbKw<K, 3>(matAll, wRaw, cb, ce, anyNf);
                        FillSymContigUbKw<K, 4>(matAll, wRaw, cb, ce, anyNf);
                    }
                    ResetMask();
                    if (hasBias) {
                        // biasBulk 与 matAll 物理不交且均 <64KB，无需多余 PipeBarrier
                        for (int32_t ci = cb; ci < ce; ++ci) {
                            const float bv = bBulk.GetValue(static_cast<uint32_t>(ci));
                            Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bv, 16U);
                        }
                    }
                    // 保护 matAll/biasBulk 切片 PIPE_V->PIPE_MTE3 RAW 冒险（总体 <=64KB 且各 wave 切片互斥，无 16-bit 截断与 WAR）
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS], matAll[static_cast<uint32_t>(cb) * WMAT_U32],
                             DataCopyParams{1, static_cast<uint16_t>(cnt * 3U * S_BLK), 0, 0});
                    if (hasBias)
                        DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL], biasBulk[static_cast<uint32_t>(cb) * 16U],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                }
                return;
            }
            TPipe pipe;
            TBuf<TPosition::VECCALC> wRawBuf, matBuf, bBulkBuf, biasBulkBuf, yOffBuf;
            pipe.InitBuffer(wRawBuf, bulkWElems * 2U);
            pipe.InitBuffer(matBuf, totalMatElems * 2U);
            if (doBias) {
                pipe.InitBuffer(bBulkBuf, bulkBElems * 4U);
                pipe.InitBuffer(biasBulkBuf, nCh * 64U);
            }
            if (cfg.offloadY)
                pipe.InitBuffer(yOffBuf, static_cast<uint32_t>(cfg.yOffBufBytes));
            const event_t evM2S = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_S>());
            const event_t evM2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
            const event_t evVM3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
            const event_t evVS = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_S>());
            const event_t evM3V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
            const event_t evSV = static_cast<event_t>(pipe.AllocEventID<HardEvent::S_V>());
            auto wRaw = wRawBuf.Get<half>(), matAll = matBuf.Get<half>();
            LocalTensor<float> bBulk, biasBulk;
            if (doBias) {
                bBulk = bBulkBuf.Get<float>();
                biasBulk = biasBulkBuf.Get<float>();
            }
            const uint8_t flatWPad = static_cast<uint8_t>(bulkWElems - rawElems);
            DataCopyPad(wRaw, wGm[cfg.cFirst * static_cast<int64_t>(TAPS)],
                        DataCopyExtParams{1U, rawElems * 2U, 0U, 0U, 0U},
                        DataCopyPadExtParams<half>{flatWPad != 0U, 0U, flatWPad, static_cast<half>(0)});
            if (doBias) {
                const uint8_t bPad = static_cast<uint8_t>(bulkBElems - nCh);
                DataCopyPad(bBulk, bGm[cfg.cFirst], DataCopyExtParams{1U, nCh * 4U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
            }
            const bool matOver64k =
                (bulkWElems * 2U + totalMatElems * 2U + (doBias ? (bulkBElems * 4U + nCh * 64U) : 0U) > 65536U);
            SetFlag<HardEvent::MTE2_S>(evM2S);
            if (matOver64k)
                SetFlag<HardEvent::MTE2_V>(evM2V);
            if (!matOver64k) {
                Duplicate(matAll, static_cast<half>(0), SLOT_ELEMS);
                if (subIdx == 1U)
                    Duplicate(matAll[sl2Base], static_cast<half>(0), SLOT_ELEMS);
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE2_S>(evM2S);
                for (int32_t wi = 0; wi < 3; ++wi) {
                    const int32_t cb = wBegs[wi], ce = wEnds[wi];
                    if (cb >= ce)
                        continue;
                    const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                    if (wi > 0) {
                        const uint32_t zE = static_cast<uint32_t>(cnt) * SLOT_ELEMS;
                        Duplicate(matAll[static_cast<uint32_t>(cb) * SLOT_ELEMS], static_cast<half>(0), zE);
                        if (subIdx == 1U)
                            Duplicate(matAll[sl2Base + static_cast<uint32_t>(cb) * SLOT_ELEMS], static_cast<half>(0),
                                      zE);
                        PipeBarrier<PIPE_V>();
                    }
                    if (subIdx == 0U) {
                        FillSymSlot1Kw<K, 0>(matAll, wRaw, cb, ce);
                        FillSymSlot1Kw<K, 1>(matAll, wRaw, cb, ce);
                        FillSymSlot1Kw<K, 2>(matAll, wRaw, cb, ce);
                        if constexpr (K >= 5) {
                            FillSymSlot1Kw<K, 3>(matAll, wRaw, cb, ce);
                            FillSymSlot1Kw<K, 4>(matAll, wRaw, cb, ce);
                        }
                        ResetMask();
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                        DataCopy(wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS + SLOT_ELEMS],
                                 matAll[static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                    } else {
                        FillSymSlot02Pair<K, 0>(matAll, wRaw, sl2Base, cb, ce);
                        if constexpr (K >= 5)
                            FillSymSlot02Pair<K, 1>(matAll, wRaw, sl2Base, cb, ce);
                        ResetMask();
                        if (hasBias) {
                            PipeBarrier<PIPE_V>();
                            for (int32_t ci = cb; ci < ce; ++ci)
                                Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U],
                                          bBulk.GetValue(static_cast<uint32_t>(ci)), 16U);
                        }
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                        const uint64_t wsOff = static_cast<uint64_t>(cb) * WMAT_ELEMS;
                        DataCopy(wsW[wsOff], matAll[static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                        DataCopy(wsW[wsOff + 2ULL * SLOT_ELEMS],
                                 matAll[sl2Base + static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                        if (hasBias)
                            DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                     biasBulk[static_cast<uint32_t>(cb) * 16U],
                                     DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    }
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                }
            } else {
                // 跨 64KiB 防护：先将 wRaw/bBulk 拷入局部标量栈并以 S_V 隔离，减少 vector_dup 16-bit 截断回卷撞击 UB wRaw/bBulk 与 MTE3
                WaitFlag<HardEvent::MTE2_S>(evM2S);
                WaitFlag<HardEvent::MTE2_V>(evM2V);
                half wLoc[32 * TAPS];
                float bLoc[32];
                const uint32_t safeRawCnt = (rawElems <= 32U * TAPS) ? rawElems : (32U * TAPS);
                for (uint32_t idx = 0U; idx < safeRawCnt; ++idx)
                    wLoc[idx] = wRaw.GetValue(idx);
                if (doBias) {
                    const uint32_t safeChCnt = (nCh <= 32U) ? nCh : 32U;
                    for (uint32_t idx = 0U; idx < safeChCnt; ++idx)
                        bLoc[idx] = bBulk.GetValue(idx);
                }
                SetFlag<HardEvent::S_V>(evSV);
                WaitFlag<HardEvent::S_V>(evSV);
                constexpr int32_t MAX_SAFE_CH =
                    static_cast<int32_t>(DwLimit::kWeightPackBudgetBytes / (SLOT_ELEMS * 2U));
                for (int32_t wi = 0; wi < 3; ++wi) {
                    const int32_t cb = wBegs[wi], ce = wEnds[wi];
                    if (cb >= ce)
                        continue;
                    const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                    if (wi > 0) {
                        SetFlag<HardEvent::MTE3_V>(evM3V);
                        WaitFlag<HardEvent::MTE3_V>(evM3V);
                    }
                    for (int32_t scb = cb; scb < ce; scb += MAX_SAFE_CH) {
                        const int32_t sce = MinI32(ce, scb + MAX_SAFE_CH);
                        if (scb > cb)
                            PipeBarrier<PIPE_V>();
                        Duplicate(matAll[static_cast<uint32_t>(scb) * SLOT_ELEMS], static_cast<half>(0),
                                  static_cast<uint32_t>(sce - scb) * SLOT_ELEMS);
                    }
                    if (subIdx == 1U) {
                        PipeBarrier<PIPE_V>();
                        for (int32_t scb = cb; scb < ce; scb += MAX_SAFE_CH) {
                            const int32_t sce = MinI32(ce, scb + MAX_SAFE_CH);
                            if (scb > cb)
                                PipeBarrier<PIPE_V>();
                            Duplicate(matAll[sl2Base + static_cast<uint32_t>(scb) * SLOT_ELEMS], static_cast<half>(0),
                                      static_cast<uint32_t>(sce - scb) * SLOT_ELEMS);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    if (subIdx == 0U) {
                        for (int32_t scb = cb; scb < ce; scb += MAX_SAFE_CH) {
                            const int32_t sce = MinI32(ce, scb + MAX_SAFE_CH);
                            if (scb > cb)
                                PipeBarrier<PIPE_V>();
                            FillSymSlotSingleLocal<K, 0, 0>(matAll, wLoc, scb, sce);
                            PipeBarrier<PIPE_V>();
                            FillSymSlotSingleLocal<K, 1, 0>(matAll, wLoc, scb, sce);
                            PipeBarrier<PIPE_V>();
                            FillSymSlotSingleLocal<K, 2, 0>(matAll, wLoc, scb, sce);
                            if constexpr (K >= 5) {
                                PipeBarrier<PIPE_V>();
                                FillSymSlotSingleLocal<K, 3, 0>(matAll, wLoc, scb, sce);
                                PipeBarrier<PIPE_V>();
                                FillSymSlotSingleLocal<K, 4, 0>(matAll, wLoc, scb, sce);
                            }
                        }
                        ResetMask();
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                        DataCopy(wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS + SLOT_ELEMS],
                                 matAll[static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                    } else {
                        for (int32_t scb = cb; scb < ce; scb += MAX_SAFE_CH) {
                            const int32_t sce = MinI32(ce, scb + MAX_SAFE_CH);
                            if (scb > cb)
                                PipeBarrier<PIPE_V>();
                            FillSymSlotSingleLocal<K, 0, 16>(matAll, wLoc, scb, sce);
                            if constexpr (K >= 5) {
                                PipeBarrier<PIPE_V>();
                                FillSymSlotSingleLocal<K, 1, 16>(matAll, wLoc, scb, sce);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        auto matSlot2 = matAll[sl2Base];
                        for (int32_t scb = cb; scb < ce; scb += MAX_SAFE_CH) {
                            const int32_t sce = MinI32(ce, scb + MAX_SAFE_CH);
                            if (scb > cb)
                                PipeBarrier<PIPE_V>();
                            FillSymSlotSingleLocal<K, K - 1, -16>(matSlot2, wLoc, scb, sce);
                            if constexpr (K >= 5) {
                                PipeBarrier<PIPE_V>();
                                FillSymSlotSingleLocal<K, K - 2, -16>(matSlot2, wLoc, scb, sce);
                            }
                        }
                        ResetMask();
                        if (doBias) {
                            PipeBarrier<PIPE_V>();
                            for (int32_t ci = cb; ci < ce; ++ci)
                                Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bLoc[ci], 16U);
                        }
                        SetFlag<HardEvent::V_MTE3>(evVM3);
                        WaitFlag<HardEvent::V_MTE3>(evVM3);
                        const uint64_t wsOff = static_cast<uint64_t>(cb) * WMAT_ELEMS;
                        DataCopy(wsW[wsOff], matAll[static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                        DataCopy(wsW[wsOff + 2ULL * SLOT_ELEMS],
                                 matAll[sl2Base + static_cast<uint32_t>(cb) * SLOT_ELEMS],
                                 DataCopyParams{cnt, S_BLK, 0, DST_GAP});
                        if (doBias)
                            DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                     biasBulk[static_cast<uint32_t>(cb) * 16U],
                                     DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    }
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                }
                SetFlag<HardEvent::MTE3_V>(evM3V);
                WaitFlag<HardEvent::MTE3_V>(evM3V);
                PipeBarrier<PIPE_V>();
            }
            if (cfg.offloadY)
                RunAivOffloadY(d, cfg, y, wsY0, wsY1, pipe, yOffBuf.Get<half>(), subIdx);
            pipe.ReleaseEventID<HardEvent::MTE2_S>(evM2S);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(evM2V);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(evVM3);
            pipe.ReleaseEventID<HardEvent::V_S>(evVS);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(evM3V);
            pipe.ReleaseEventID<HardEvent::S_V>(evSV);
        }
    }

    __aicore__ __attribute__((noinline)) void RunAivGen(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                        GlobalTensor<half>& wsW, GlobalTensor<float>& wsBias,
                                                        GlobalTensor<half>& wsY0, GlobalTensor<half>& wsY1)
    {
        if ASCEND_IS_AIV {
            GlobalTensor<half> wGm;
            GlobalTensor<float> bGm;
            wGm.SetGlobalBuffer((__gm__ half*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            const bool hasBias = (d.hasBias != 0);
            const uint32_t subIdx = static_cast<uint32_t>(GetSubBlockIdx());
            const int32_t khI32 = static_cast<int32_t>(d.kh);
            const int32_t kwI32 = static_cast<int32_t>(d.kw);
            const uint32_t taps = static_cast<uint32_t>(khI32 * kwI32);
            const uint32_t slotElems = static_cast<uint32_t>(khI32 * 256);
            int32_t mySl[2] = {0, 0};
            int32_t mySlCnt = 0;
            if (cfg.numSlots == 1) {
                if (subIdx == 0U) {
                    mySl[0] = 0;
                    mySlCnt = 1;
                }
            } else if (cfg.numSlots == 2) {
                mySl[0] = static_cast<int32_t>(subIdx);
                mySlCnt = 1;
            } else if (cfg.numSlots == 3) {
                if (subIdx == 0U) {
                    mySl[0] = 1;
                    mySlCnt = 1;
                } else {
                    mySl[0] = 0;
                    mySl[1] = 2;
                    mySlCnt = 2;
                }
            } else {
                if (subIdx == 0U) {
                    mySl[0] = 0;
                    mySl[1] = 1;
                    mySlCnt = 2;
                } else {
                    mySl[0] = 2;
                    mySl[1] = 3;
                    mySlCnt = 2;
                }
            }
            const bool doBias = hasBias && (subIdx == 1U);
            const uint32_t rawElems = static_cast<uint32_t>(cfg.numChCore) * taps;
            const uint32_t bulkWElems = ((rawElems + 15U) / 16U) * 16U;
            const uint32_t totalAligned = ((bulkWElems + 127U) / 128U) * 128U;
            const uint32_t bulkBElems = static_cast<uint32_t>(((cfg.numChCore + 7) / 8) * 8);
            const uint32_t totalMatElems =
                static_cast<uint32_t>(cfg.numChCore) * static_cast<uint32_t>(mySlCnt) * slotElems;
            const uint32_t fbOw = ((static_cast<uint32_t>(d.ow) + 63U) / 64U) * 64U;
            TPipe pipe;
            TBuf<TPosition::VECCALC> zeroBuf, wRawBuf, matBuf, bBulkBuf, biasBulkBuf, yOffBuf;
            pipe.InitBuffer(zeroBuf, 32U);
            pipe.InitBuffer(wRawBuf, bulkWElems * 2U);
            if (mySlCnt > 0)
                pipe.InitBuffer(matBuf, totalMatElems * 2U);
            if (doBias) {
                pipe.InitBuffer(bBulkBuf, bulkBElems * 4U);
                pipe.InitBuffer(biasBulkBuf, static_cast<uint32_t>(cfg.numChCore) * 64U);
            }
            if (cfg.offloadY)
                pipe.InitBuffer(yOffBuf, static_cast<uint32_t>(cfg.yOffBufBytes));
            const event_t evM2S = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_S>());
            const event_t evM2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
            const event_t evVM3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
            const event_t evM3V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
            auto zero32Ub = zeroBuf.Get<half>();
            auto wRaw = wRawBuf.Get<half>();
            LocalTensor<half> matAll;
            if (mySlCnt > 0)
                matAll = matBuf.Get<half>();
            LocalTensor<float> bBulk, biasBulk;
            if (doBias) {
                bBulk = bBulkBuf.Get<float>();
                biasBulk = biasBulkBuf.Get<float>();
            }
            const uint8_t flatWPad = static_cast<uint8_t>(bulkWElems - rawElems);
            DataCopyPad(wRaw, wGm[cfg.cFirst * static_cast<int64_t>(taps)],
                        DataCopyExtParams{1U, rawElems * 2U, 0U, 0U, 0U},
                        DataCopyPadExtParams<half>{flatWPad != 0U, 0U, flatWPad, static_cast<half>(0)});
            if (doBias) {
                const uint8_t bPad = static_cast<uint8_t>(bulkBElems - static_cast<uint32_t>(cfg.numChCore));
                DataCopyPad(bBulk, bGm[cfg.cFirst],
                            DataCopyExtParams{1U, static_cast<uint32_t>(cfg.numChCore * 4), 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(evM2S);
            const uint32_t sl2Base = static_cast<uint32_t>(cfg.numChCore) * slotElems;
            const uint32_t slotBytes32 = slotElems * 2U;
            const int32_t maxSafeCh = (slotBytes32 > 0U && DwLimit::kWeightPackBudgetBytes >= slotBytes32)
                                          ? static_cast<int32_t>(DwLimit::kWeightPackBudgetBytes / slotBytes32)
                                          : 1;
            const bool matOver64k =
                (32U + bulkWElems * 2U + totalMatElems * 2U +
                     (doBias ? (bulkBElems * 4U + static_cast<uint32_t>(cfg.numChCore) * 64U) : 0U) >
                 65536U);
            // 置顶 32B 低址零模板，后续用 Copy 清零任意高址 matAll，避免 >64 KiB vector_dup 截断别名
            Duplicate(zero32Ub, static_cast<half>(0), 16U);
            PipeBarrier<PIPE_V>();
            if (mySlCnt > 0) {
                const uint8_t zReps0 = static_cast<uint8_t>(slotElems >> 7);
                Copy(matAll, zero32Ub, uint64_t(128), zReps0, CopyRepeatParams{1, 0, 8, 0});
                if (mySlCnt == 2) {
                    Copy(matAll[sl2Base], zero32Ub, uint64_t(128), zReps0, CopyRepeatParams{1, 0, 8, 0});
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
            }
            DiagMask dm[2][7];
            for (int32_t k = 0; k < mySlCnt; ++k) {
                const int32_t relKb = static_cast<int32_t>(cfg.relMin) + mySl[k];
                for (int32_t kw = 0; kw < kwI32; ++kw) {
                    const int32_t dShift = kw - static_cast<int32_t>(d.pad) - relKb * 16;
                    dm[k][kw] = (d.stride == 2) ? MakeDiagMask16S2(dShift) : MakeDiagMask16(dShift);
                }
            }
            WaitFlag<HardEvent::MTE2_S>(evM2S);
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            const int32_t c1 = MinI32(numChI32, 1);
            const int32_t c2 = MinI32(numChI32, 4);
            const int32_t wBegs[3] = {0, c1, c2};
            const int32_t wEnds[3] = {c1, c2, numChI32};
            const uint16_t sBlk = static_cast<uint16_t>(slotElems >> 4);
            const uint16_t dstGap =
                static_cast<uint16_t>(static_cast<uint32_t>(cfg.numSlots - 1) * static_cast<uint32_t>(sBlk));
            for (int32_t wi = 0; wi < 3; ++wi) {
                const int32_t cb = wBegs[wi], ce = wEnds[wi];
                if (cb >= ce)
                    continue;
                const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                if (wi > 0 && matOver64k) {
                    // WAR 保护：跨 64KB 时确保上波 wsW/wsBias MTE3 读完再发射本波 PIPE_V
                    SetFlag<HardEvent::MTE3_V>(evM3V);
                    WaitFlag<HardEvent::MTE3_V>(evM3V);
                }
                if (wi > 0 && mySlCnt > 0) {
                    // WAW 保护：使用低址 zero32Ub 模板经 Copy 清零任意高址 matAll[cb..ce]，免疫 >64 KiB Duplicate 截断
                    const uint32_t zElems = static_cast<uint32_t>(ce - cb) * slotElems;
                    const uint32_t base0 = static_cast<uint32_t>(cb) * slotElems;
                    uint32_t off = 0U;
                    while (off < zElems) {
                        const uint32_t remReps = (zElems - off) >> 7;
                        const uint8_t reps = static_cast<uint8_t>(remReps > 255U ? 255U : remReps);
                        Copy(matAll[base0 + off], zero32Ub, uint64_t(128), reps, CopyRepeatParams{1, 0, 8, 0});
                        if (mySlCnt == 2) {
                            Copy(matAll[sl2Base + base0 + off], zero32Ub, uint64_t(128), reps,
                                 CopyRepeatParams{1, 0, 8, 0});
                        }
                        off += static_cast<uint32_t>(reps) << 7;
                    }
                    ResetMask();
                    PipeBarrier<PIPE_V>();
                }
                if (mySlCnt > 0) {
                    for (int32_t k = 0; k < mySlCnt; ++k) {
                        if (k > 0 && matOver64k)
                            PipeBarrier<PIPE_V>();
                        const uint32_t slOff = (k == 0 ? 0U : sl2Base);
                        for (int32_t scb = cb; scb < ce; scb += maxSafeCh) {
                            const int32_t sce = MinI32(ce, scb + maxSafeCh);
                            if (scb > cb)
                                PipeBarrier<PIPE_V>();
                            FillSlotRange(matAll[slOff + static_cast<uint32_t>(scb) * slotElems], wRaw, scb, sce, khI32,
                                          kwI32, slotElems, dm[k]);
                        }
                    }
                    ResetMask();
                }
                if (doBias) {
                    if (mySlCnt > 0 && matOver64k)
                        PipeBarrier<PIPE_V>();
                    for (int32_t ci = cb; ci < ce; ++ci) {
                        Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bBulk.GetValue(static_cast<uint32_t>(ci)),
                                  16U);
                    }
                }
                if (mySlCnt > 0 || doBias) {
                    SetFlag<HardEvent::V_MTE3>(evVM3);
                    WaitFlag<HardEvent::V_MTE3>(evVM3);
                    const uint64_t wsOff = static_cast<uint64_t>(cb) * cfg.wMatElems;
                    for (int32_t k = 0; k < mySlCnt; ++k) {
                        const uint32_t ubBase = (k == 0 ? 0U : sl2Base) + static_cast<uint32_t>(cb) * slotElems;
                        const uint64_t slotWsOff = static_cast<uint64_t>(mySl[k]) * static_cast<uint64_t>(slotElems);
                        DataCopy(wsW[wsOff + slotWsOff], matAll[ubBase], DataCopyParams{cnt, sBlk, 0, dstGap});
                    }
                    if (doBias) {
                        DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL], biasBulk[static_cast<uint32_t>(cb) * 16U],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    }
                }
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
            }
            if (cfg.offloadY) {
                RunAivOffloadY(d, cfg, y, wsY0, wsY1, pipe, yOffBuf.Get<half>(), subIdx);
            }
            pipe.ReleaseEventID<HardEvent::MTE2_S>(evM2S);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(evM2V);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(evVM3);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(evM3V);
        }
    }

    template <int32_t SymK>
    __aicore__ static inline void
    PackStagedWeightRange(const LeanCfg& cfg, const LocalTensor<half>& zero32Ub, const LocalTensor<half>& matAll,
                          const LocalTensor<half>& wRaw, const LocalTensor<float>& bBulk,
                          const LocalTensor<float>& biasBulk, GlobalTensor<half>& wsW, GlobalTensor<float>& wsBias,
                          const DiagMask dm[2][7], const int32_t mySl[2], int32_t mySlCnt, uint32_t subIdx, bool doBias,
                          int32_t khI32, int32_t kwI32, uint32_t slotElems, uint32_t sl2Base, uint16_t sBlk,
                          uint16_t dstGap, event_t evVM3, int32_t cb, int32_t ce, uint16_t flagId)
    {
        constexpr bool IsSym = (SymK > 0);
        const uint16_t cnt = static_cast<uint16_t>(ce - cb);
        if (cb > 0 && mySlCnt > 0) {
            // 使用 Copy(zero32Ub, srcBlkStride=0) 清零 matAll[cb..ce]，避免高址 vector_dup 16-bit 截断别名，允许与 wsX0 MTE3 满重叠
            const uint32_t zElems = static_cast<uint32_t>(ce - cb) * slotElems;
            const uint32_t base0 = static_cast<uint32_t>(cb) * slotElems;
            uint32_t off = 0U;
            while (off < zElems) {
                const uint32_t remReps = (zElems - off) >> 7;
                const uint8_t reps = static_cast<uint8_t>(remReps > 255U ? 255U : remReps);
                Copy(matAll[base0 + off], zero32Ub, uint64_t(128), reps, CopyRepeatParams{1, 0, 8, 0});
                if (mySlCnt == 2) {
                    Copy(matAll[sl2Base + base0 + off], zero32Ub, uint64_t(128), reps, CopyRepeatParams{1, 0, 8, 0});
                }
                off += static_cast<uint32_t>(reps) << 7;
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
        }
        const uint32_t slotBytes32 = slotElems * 2U;
        const int32_t maxSafeCh = (slotBytes32 > 0U && DwLimit::kWeightPackBudgetBytes >= slotBytes32)
                                      ? static_cast<int32_t>(DwLimit::kWeightPackBudgetBytes / slotBytes32)
                                      : 1;
        if constexpr (IsSym) {
            if (subIdx == 0U) {
                for (int32_t scb = cb; scb < ce; scb += maxSafeCh) {
                    const int32_t sce = MinI32(ce, scb + maxSafeCh);
                    if (scb > cb)
                        PipeBarrier<PIPE_V>();
                    FillSymSlot1Kw<SymK, 0>(matAll, wRaw, scb, sce);
                    FillSymSlot1Kw<SymK, 1>(matAll, wRaw, scb, sce);
                    FillSymSlot1Kw<SymK, 2>(matAll, wRaw, scb, sce);
                    if constexpr (SymK >= 5) {
                        FillSymSlot1Kw<SymK, 3>(matAll, wRaw, scb, sce);
                        FillSymSlot1Kw<SymK, 4>(matAll, wRaw, scb, sce);
                    }
                    if constexpr (SymK >= 7) {
                        FillSymSlot1Kw<SymK, 5>(matAll, wRaw, scb, sce);
                        FillSymSlot1Kw<SymK, 6>(matAll, wRaw, scb, sce);
                    }
                }
                ResetMask();
                SetFlag<HardEvent::V_MTE3>(evVM3);
                WaitFlag<HardEvent::V_MTE3>(evVM3);
                DataCopy(wsW[static_cast<uint64_t>(cb) * cfg.wMatElems + static_cast<uint64_t>(slotElems)],
                         matAll[static_cast<uint32_t>(cb) * slotElems], DataCopyParams{cnt, sBlk, 0, dstGap});
            } else {
                for (int32_t scb = cb; scb < ce; scb += maxSafeCh) {
                    const int32_t sce = MinI32(ce, scb + maxSafeCh);
                    if (scb > cb)
                        PipeBarrier<PIPE_V>();
                    FillSymSlot02Pair<SymK, 0>(matAll, wRaw, sl2Base, scb, sce);
                    if constexpr (SymK >= 5)
                        FillSymSlot02Pair<SymK, 1>(matAll, wRaw, sl2Base, scb, sce);
                    if constexpr (SymK >= 7)
                        FillSymSlot02Pair<SymK, 2>(matAll, wRaw, sl2Base, scb, sce);
                }
                ResetMask();
                if (doBias) {
                    if (static_cast<uint32_t>(ce) * slotBytes32 * 2U > DwLimit::kWeightPackBudgetBytes)
                        PipeBarrier<PIPE_V>();
                    for (int32_t ci = cb; ci < ce; ++ci) {
                        Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bBulk.GetValue(static_cast<uint32_t>(ci)),
                                  16U);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(evVM3);
                WaitFlag<HardEvent::V_MTE3>(evVM3);
                const uint64_t wsOff = static_cast<uint64_t>(cb) * cfg.wMatElems;
                DataCopy(wsW[wsOff], matAll[static_cast<uint32_t>(cb) * slotElems],
                         DataCopyParams{cnt, sBlk, 0, dstGap});
                DataCopy(wsW[wsOff + 2ULL * static_cast<uint64_t>(slotElems)],
                         matAll[sl2Base + static_cast<uint32_t>(cb) * slotElems], DataCopyParams{cnt, sBlk, 0, dstGap});
                if (doBias) {
                    DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL], biasBulk[static_cast<uint32_t>(cb) * 16U],
                             DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                }
            }
        } else {
            if (mySlCnt > 0) {
                for (int32_t k = 0; k < mySlCnt; ++k) {
                    // WAW 保护：跨 slot 及单槽超 60KB 通道块间插入 PIPE_V 隔离，避免 16-bit 截断别名
                    if (k > 0)
                        PipeBarrier<PIPE_V>();
                    const uint32_t slOff = (k == 0 ? 0U : sl2Base);
                    for (int32_t scb = cb; scb < ce; scb += maxSafeCh) {
                        const int32_t sce = MinI32(ce, scb + maxSafeCh);
                        if (scb > cb)
                            PipeBarrier<PIPE_V>();
                        FillSlotRange(matAll[slOff + static_cast<uint32_t>(scb) * slotElems], wRaw, scb, sce, khI32,
                                      kwI32, slotElems, dm[k]);
                    }
                }
                ResetMask();
            }
            if (doBias) {
                if (mySlCnt > 0 && static_cast<uint32_t>(ce) * slotBytes32 * static_cast<uint32_t>(mySlCnt) >
                                       DwLimit::kWeightPackBudgetBytes)
                    PipeBarrier<PIPE_V>();
                for (int32_t ci = cb; ci < ce; ++ci) {
                    Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bBulk.GetValue(static_cast<uint32_t>(ci)),
                              16U);
                }
            }
            if (mySlCnt > 0 || doBias) {
                SetFlag<HardEvent::V_MTE3>(evVM3);
                WaitFlag<HardEvent::V_MTE3>(evVM3);
                const uint64_t wsOff = static_cast<uint64_t>(cb) * cfg.wMatElems;
                for (int32_t k = 0; k < mySlCnt; ++k) {
                    const uint32_t ubBase = (k == 0 ? 0U : sl2Base) + static_cast<uint32_t>(cb) * slotElems;
                    const uint64_t slotWsOff = static_cast<uint64_t>(mySl[k]) * static_cast<uint64_t>(slotElems);
                    DataCopy(wsW[wsOff + slotWsOff], matAll[ubBase], DataCopyParams{cnt, sBlk, 0, dstGap});
                }
                if (doBias) {
                    DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL], biasBulk[static_cast<uint32_t>(cb) * 16U],
                             DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                }
            }
        }
        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(flagId);
    }

    // 未对齐输入的向量打包路径。
    // - 适用条件：FP16 stride==1, !alignedW (W%16!=0), rowGroups==1, validInRows<=4095。
    // - 核心数据流：Wave-0 wsW[0] (flag 0) + Wave-0 Gather->NZ wsX0 (flag 5) 立即唤醒 AIC；
    template <int32_t SymK>
    __aicore__ __attribute__((noinline)) void RunAivStaged(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                           GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                           GlobalTensor<half>& wsW, GlobalTensor<float>& wsBias,
                                                           GlobalTensor<half>& wsX0, GlobalTensor<half>& wsX1)
    {
        if ASCEND_IS_AIV {
            constexpr bool IsSym = (SymK > 0);
            GlobalTensor<half> xGm, wGm;
            GlobalTensor<float> bGm;
            xGm.SetGlobalBuffer((__gm__ half*)x);
            wGm.SetGlobalBuffer((__gm__ half*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            const bool hasBias = (d.hasBias != 0);
            const uint32_t subIdx = static_cast<uint32_t>(GetSubBlockIdx());
            const int32_t khI32 = IsSym ? SymK : static_cast<int32_t>(d.kh);
            const int32_t kwI32 = IsSym ? SymK : static_cast<int32_t>(d.kw);
            const uint32_t taps = static_cast<uint32_t>(khI32 * kwI32);
            const uint32_t slotElems = static_cast<uint32_t>(khI32 * 256);
            int32_t mySl[2] = {0, 0};
            int32_t mySlCnt = 0;
            if constexpr (IsSym) {
                if (subIdx == 0U) {
                    mySl[0] = 1;
                    mySlCnt = 1;
                } else {
                    mySl[0] = 0;
                    mySl[1] = 2;
                    mySlCnt = 2;
                }
            } else {
                if (cfg.numSlots == 1) {
                    if (subIdx == 0U) {
                        mySl[0] = 0;
                        mySlCnt = 1;
                    }
                } else if (cfg.numSlots == 2) {
                    mySl[0] = static_cast<int32_t>(subIdx);
                    mySlCnt = 1;
                } else {
                    if (subIdx == 0U) {
                        mySl[0] = 1;
                        mySlCnt = 1;
                    } else {
                        mySl[0] = 0;
                        mySl[1] = 2;
                        mySlCnt = 2;
                    }
                }
            }
            const bool doBias = hasBias && (subIdx == 1U);
            const uint32_t rawElems = static_cast<uint32_t>(cfg.numChCore) * taps;
            const uint32_t bulkWElems = ((rawElems + 15U) / 16U) * 16U;
            const uint32_t totalAligned = ((bulkWElems + 127U) / 128U) * 128U;
            const uint32_t bulkBElems = static_cast<uint32_t>(((cfg.numChCore + 7) / 8) * 8);
            const uint32_t sl2Base = static_cast<uint32_t>(cfg.numChCore) * slotElems;
            const uint32_t totalMatElems =
                static_cast<uint32_t>(cfg.numChCore) * static_cast<uint32_t>(mySlCnt) * slotElems;
            const uint32_t fbOw = ((static_cast<uint32_t>(d.ow) + 63U) / 64U) * 64U;
            const int64_t bSplit = (cfg.bWave + 1) / 2;
            const int64_t bSubBeg = (subIdx == 0U) ? 0 : bSplit;
            const int64_t bSubEnd = (subIdx == 0U) ? bSplit : cfg.bWave;
            const int64_t myBCount = bSubEnd - bSubBeg;
            const bool useU32G = ((d.w & 1) == 0);
            const int64_t gC0 = useU32G ? 8 : 16;
            const int64_t stValidRows = cfg.stValidRows;
            const int64_t planeInElems = stValidRows * d.w;
            const int64_t planeInAl = ((planeInElems + 15) / 16) * 16;
            const int64_t rawSlotStep = planeInAl + 16;
            const int64_t planeStElems = stValidRows * cfg.wC1 * 16;
            const int64_t planeStG = stValidRows * cfg.wC1 * gC0;
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
            // 32B 常量零块置顶（标量初始化，供 Copy 满带宽清零 matAll/xRaw 尾哨兵，完全免除前端 Duplicate+V_MTE2 气泡与 16-bit 截断别名）
            auto zero32Ub = ub.Alloc<half>(16U);
            LocalTensor<float> bBulk, biasBulk;
            if (hasBias && doBias)
                biasBulk = ub.Alloc<float>(static_cast<uint32_t>(cfg.numChCore) * 16U);
            LocalTensor<half> matAll;
            if (mySlCnt > 0)
                matAll = ub.Alloc<half>(totalMatElems);
            auto wRaw = ub.Alloc<half>(bulkWElems);
            if (doBias)
                bBulk = ub.Alloc<float>(bulkBElems);
            LocalTensor<half> xRaw0, xRaw1, xPad0, xPad1;
            LocalTensor<uint32_t> xIdxUb;
            if (myBCount > 0) {
                auto xRawBase = ub.Alloc<half>(static_cast<uint32_t>(2 * myBCount * rawSlotStep));
                xRaw0 = xRawBase;
                xRaw1 = xRawBase[static_cast<uint32_t>(myBCount * rawSlotStep)];
                auto xPadBase = ub.Alloc<half>(static_cast<uint32_t>(2 * myBCount * planeStElems));
                xPad0 = xPadBase;
                xPad1 = xPadBase[static_cast<uint32_t>(myBCount * planeStElems)];
                xIdxUb = ub.Alloc<uint32_t>(static_cast<uint32_t>(((planeStG + 7) / 8) * 8 + 16));
            }
            constexpr event_t evM2S = EVENT_ID0;
            constexpr event_t evBM2S = EVENT_ID1;
            constexpr event_t evM2V = EVENT_ID2;
            constexpr event_t evVM3 = EVENT_ID2;
            constexpr event_t evWM3V = EVENT_ID2;
            constexpr event_t evVS = EVENT_ID0;
            constexpr event_t evSV = EVENT_ID0;
            constexpr event_t evXVM2_0 = EVENT_ID0, evXVM2_1 = EVENT_ID1;
            constexpr event_t evXM2V_0 = EVENT_ID0, evXM2V_1 = EVENT_ID1;
            constexpr event_t evXVM3_0 = EVENT_ID0, evXVM3_1 = EVENT_ID1;
            constexpr event_t evXM3V_0 = EVENT_ID0, evXM3V_1 = EVENT_ID1;
            const int64_t inPlane = d.h * d.w;
            const int64_t xBatchStep = d.c * inPlane;
            const int64_t planeInBytes = planeInElems * 2;
            const bool xAligned32 = ((planeInBytes & 31) == 0) && (((inPlane * 2) & 31) == 0) &&
                                    ((planeInBytes >> 5) <= DwLimit::kMaxField16);
            const DataCopyParams xInCopyP{1U, static_cast<uint16_t>(planeInBytes >> 5), 0U, 0U};
            const DataCopyExtParams xInExt{1U, static_cast<uint32_t>(planeInBytes), 0U, 0U, 0U};
            const DataCopyPadExtParams<half> xInPad{false, 0U, 0U, static_cast<half>(0)};
            const DataCopyParams xOutP{static_cast<uint16_t>(cfg.wC1), static_cast<uint16_t>(stValidRows), 0U,
                                       static_cast<uint16_t>((cfg.bWave - 1) * stValidRows)};
            const uint32_t rawSlotStepT = static_cast<uint32_t>(rawSlotStep);
            const uint32_t rawSlotStepU32 = static_cast<uint32_t>(rawSlotStep >> 1);
            const uint32_t planeStU32 = static_cast<uint32_t>(planeStElems);
            const uint32_t planeStGU32 = static_cast<uint32_t>(planeStG);
            const uint64_t wsXBatchStride = static_cast<uint64_t>(stValidRows * 16);
            const int64_t bWavesPerBg = cfg.batchChunk / cfg.bWave;
            {
                auto zU32 = zero32Ub.ReinterpretCast<uint32_t>();
                for (uint32_t zi = 0U; zi < 8U; ++zi)
                    zU32.SetValue(zi, 0U);
            }
            if (myBCount > 0) {
                SetFlag<HardEvent::MTE3_V>(evXM3V_0);
                SetFlag<HardEvent::MTE3_V>(evXM3V_1);
            }
            const uint8_t flatWPad = static_cast<uint8_t>(bulkWElems - rawElems);
            DataCopyPad(wRaw, wGm[cfg.cFirst * static_cast<int64_t>(taps)],
                        DataCopyExtParams{1U, rawElems * 2U, 0U, 0U, 0U},
                        DataCopyPadExtParams<half>{flatWPad != 0U, 0U, flatWPad, static_cast<half>(0)});
            if (doBias) {
                const uint8_t bPad = static_cast<uint8_t>(bulkBElems - static_cast<uint32_t>(cfg.numChCore));
                DataCopyPad(bBulk, bGm[cfg.cFirst],
                            DataCopyExtParams{1U, static_cast<uint32_t>(cfg.numChCore * 4), 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(evM2S);
            SetFlag<HardEvent::MTE2_V>(evM2V);
            if (myBCount > 0) {
                const int64_t nb0 = cfg.firstSubStart * cfg.batchChunk + bSubBeg;
                const int64_t xBase0 = (nb0 * d.c + cfg.cFirst) * inPlane;
                if (xAligned32) {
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
                SetFlag<HardEvent::MTE2_V>(evXM2V_0);
            }
            DiagMask dm[2][7];
            if constexpr (!IsSym) {
                for (int32_t k = 0; k < mySlCnt; ++k) {
                    const int32_t relKb = static_cast<int32_t>(cfg.relMin) + mySl[k];
                    for (int32_t kw = 0; kw < kwI32; ++kw) {
                        dm[k][kw] = MakeDiagMask16(kw - static_cast<int32_t>(d.pad) - relKb * 16);
                    }
                }
            }
            if (myBCount > 0) {
                const int32_t gElemBytesI = useU32G ? 4 : 2;
                const int32_t wGI = static_cast<int32_t>(useU32G ? (d.w >> 1) : d.w);
                const int32_t rowBytesI = static_cast<int32_t>(d.w * 2);
                const int32_t zeroByteOff = static_cast<int32_t>(planeInAl * 2);
                for (int64_t kb = 0; kb < cfg.wC1; ++kb) {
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
                    for (int64_t kb = 0; kb < cfg.wC1; ++kb) {
                        const uint32_t baseOff = static_cast<uint32_t>(kb * stValidRows * gC0);
                        AddsI32Normal(xIdxI32[baseOff + static_cast<uint32_t>(step * gC0)], xIdxI32[baseOff],
                                      static_cast<int32_t>(step) * rowBytesI, static_cast<uint32_t>(cnt * gC0));
                    }
                    PipeBarrier<PIPE_V>();
                }
                for (int64_t kb = 0; kb < cfg.wC1; ++kb) {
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
            if (myBCount == 0 && mySlCnt > 0) {
                // RAW 保护：无 xIdxUb 分支时显式同步标量 zero32Ub 写 -> PIPE_V Copy
                SetFlag<HardEvent::S_V>(evSV);
                WaitFlag<HardEvent::S_V>(evSV);
            }
            if (myBCount > 0) {
                for (int64_t bi = 0; bi < myBCount; ++bi) {
                    Copy(xRaw0[static_cast<uint32_t>(bi * rawSlotStep + planeInAl)], zero32Ub, uint64_t(16), uint8_t(1),
                         CopyRepeatParams{1, 1, 8, 0});
                    Copy(xRaw1[static_cast<uint32_t>(bi * rawSlotStep + planeInAl)], zero32Ub, uint64_t(16), uint8_t(1),
                         CopyRepeatParams{1, 1, 8, 0});
                }
                SetFlag<HardEvent::V_MTE2>(evXVM2_1);
            }
            if (mySlCnt > 0) {
                const uint8_t zReps = static_cast<uint8_t>(slotElems >> 7);
                Copy(matAll, zero32Ub, uint64_t(128), zReps, CopyRepeatParams{1, 0, 8, 0});
                if (mySlCnt == 2) {
                    Copy(matAll[sl2Base], zero32Ub, uint64_t(128), zReps, CopyRepeatParams{1, 0, 8, 0});
                }
            }
            if (myBCount > 0 || mySlCnt > 0) {
                ResetMask();
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::MTE2_S>(evM2S);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
            const uint16_t sBlk = static_cast<uint16_t>(slotElems >> 4);
            const uint16_t dstGap =
                static_cast<uint16_t>(static_cast<uint32_t>(cfg.numSlots - 1) * static_cast<uint32_t>(sBlk));
            bool sentRemW = (cfg.numChCore <= 1);
            int64_t ci = 0, bg = cfg.firstSubStart, wb = 0;
            int64_t bgEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : cfg.batchGroups;
            for (uint64_t wiSt = 0ULL; wiSt < cfg.totalWaves; ++wiSt) {
                // 单入口合并权重打包（wiSt==0 打通道 0；首次进入 ci>=1 打剩余通道 1..numChCore-1），
                // 减少双处内联导致的代码翻倍与 16KiB AIV I-Cache 颠簸，且零栈结构体跨函数传参风险
                if (wiSt == 0ULL || (!sentRemW && ci >= 1)) {
                    const bool isRemW = (wiSt > 0ULL);
                    if (isRemW) {
                        // WAR 保护：仅当 matAll/biasBulk 末端超过 64KB 可能与在途 wsW[0] MTE3 产生 16-bit 截断碰撞时排空 MTE3
                        const uint32_t matEndBytes =
                            32U + ((hasBias && doBias) ? (static_cast<uint32_t>(cfg.numChCore) * 64U) : 0U) +
                            (mySlCnt > 0 ? (totalMatElems * 2U) : 0U);
                        if (matEndBytes > 65536U) {
                            SetFlag<HardEvent::MTE3_V>(evWM3V);
                            WaitFlag<HardEvent::MTE3_V>(evWM3V);
                        }
                        sentRemW = true;
                    }
                    PackStagedWeightRange<SymK>(cfg, zero32Ub, matAll, wRaw, bBulk, biasBulk, wsW, wsBias, dm, mySl,
                                                mySlCnt, subIdx, doBias, khI32, kwI32, slotElems, sl2Base, sBlk, dstGap,
                                                evVM3, isRemW ? 1 : 0, isRemW ? static_cast<int32_t>(cfg.numChCore) : 1,
                                                isRemW ? 1U : 0U);
                }
                const uint8_t xs = static_cast<uint8_t>(wiSt & 1ULL);
                const uint8_t nxs = xs ^ 1U;
                int64_t nCi = ci, nBg = bg, nBgEnd = bgEnd, nWb = wb + 1;
                if (nWb == bWavesPerBg) {
                    nWb = 0;
                    ++nBg;
                    if (nBg == nBgEnd) {
                        ++nCi;
                        nBg = 0;
                        nBgEnd = (nCi == cfg.numChCore - 1) ? cfg.lastSubEnd : cfg.batchGroups;
                    }
                }
                if (myBCount > 0 && wiSt + 1ULL < cfg.totalWaves) {
                    auto rawN = nxs ? xRaw1 : xRaw0;
                    const int64_t nNb = nBg * cfg.batchChunk + nWb * cfg.bWave + bSubBeg;
                    const int64_t xBaseN = (nNb * d.c + (cfg.cFirst + nCi)) * inPlane;
                    WaitFlag<HardEvent::V_MTE2>(nxs ? evXVM2_1 : evXVM2_0);
                    if (xAligned32) {
                        for (int64_t bi = 0; bi < myBCount; ++bi) {
                            DataCopy(rawN[static_cast<uint32_t>(bi) * rawSlotStepT], xGm[xBaseN + bi * xBatchStep],
                                     xInCopyP);
                        }
                    } else {
                        for (int64_t bi = 0; bi < myBCount; ++bi) {
                            DataCopyPad(rawN[static_cast<uint32_t>(bi) * rawSlotStepT], xGm[xBaseN + bi * xBatchStep],
                                        xInExt, xInPad);
                        }
                    }
                    SetFlag<HardEvent::MTE2_V>(nxs ? evXM2V_1 : evXM2V_0);
                }
                if (myBCount > 0) {
                    auto rawS = xs ? xRaw1 : xRaw0;
                    auto padS = xs ? xPad1 : xPad0;
                    WaitFlag<HardEvent::MTE2_V>(xs ? evXM2V_1 : evXM2V_0);
                    WaitFlag<HardEvent::MTE3_V>(xs ? evXM3V_1 : evXM3V_0);
                    if (useU32G) {
                        auto rawU32 = rawS.template ReinterpretCast<uint32_t>();
                        auto padU32 = padS.template ReinterpretCast<uint32_t>();
                        for (int64_t bi = 0; bi < myBCount; ++bi) {
                            Gather(padU32[static_cast<uint32_t>(bi) * planeStGU32],
                                   rawU32[static_cast<uint32_t>(bi) * rawSlotStepU32], xIdxUb, 0U, planeStGU32);
                        }
                    } else {
                        for (int64_t bi = 0; bi < myBCount; ++bi) {
                            Gather(padS[static_cast<uint32_t>(bi) * planeStU32],
                                   rawS[static_cast<uint32_t>(bi) * rawSlotStepT], xIdxUb, 0U, planeStU32);
                        }
                    }
                    SetFlag<HardEvent::V_MTE2>(xs ? evXVM2_1 : evXVM2_0);
                    SetFlag<HardEvent::V_MTE3>(xs ? evXVM3_1 : evXVM3_0);
                }
                if (wiSt >= 2ULL) {
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(9U + xs));
                }
                if (myBCount > 0) {
                    auto padS = xs ? xPad1 : xPad0;
                    auto wsXS = xs ? wsX1 : wsX0;
                    WaitFlag<HardEvent::V_MTE3>(xs ? evXVM3_1 : evXVM3_0);
                    for (int64_t bi = 0; bi < myBCount; ++bi) {
                        const uint64_t bIdx = static_cast<uint64_t>(bSubBeg + bi);
                        DataCopy(wsXS[bIdx * wsXBatchStride], padS[static_cast<uint32_t>(bi) * planeStU32], xOutP);
                    }
                    SetFlag<HardEvent::MTE3_V>(xs ? evXM3V_1 : evXM3V_0);
                }
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(5U + xs));
                ci = nCi;
                bg = nBg;
                bgEnd = nBgEnd;
                wb = nWb;
            }
            if (myBCount > 0) {
                WaitFlag<HardEvent::V_MTE2>(evXVM2_0);
                WaitFlag<HardEvent::V_MTE2>(evXVM2_1);
                WaitFlag<HardEvent::MTE3_V>(evXM3V_0);
                WaitFlag<HardEvent::MTE3_V>(evXM3V_1);
            }
            SetFlag<HardEvent::MTE3_V>(evWM3V);
            WaitFlag<HardEvent::MTE3_V>(evWM3V);
        }
    }

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                               const DepthwiseConv2DTilingData* data)
    {
        const DepthwiseConv2DTilingData d = *data;
        const uint32_t blkNumU32 = static_cast<uint32_t>(GetBlockNum());
        uint32_t aicBlkU32 = 0U;
        if ASCEND_IS_AIV {
            aicBlkU32 = static_cast<uint32_t>(GetBlockIdx()) >> 1;
        } else {
            aicBlkU32 = static_cast<uint32_t>(GetBlockIdx());
        }
        if (aicBlkU32 >= blkNumU32)
            return;
        LeanCfg cfg{};
        cfg.stagedX = (d.layoutMode == DwLayout::kCubeStaged);
        cfg.offloadY = (d.layoutMode == DwLayout::kCubeOffload);
        cfg.batchChunk = d.layoutWidth;
        cfg.bWave = d.layoutHeight;
        cfg.rgChunk = d.tilesPerRow;
        cfg.wC1 = (d.w + 15) >> 4;
        cfg.owC1 = (d.ow + 15) >> 4;
        cfg.relMin = FloorDiv16(-d.pad);
        cfg.relMax = FloorDiv16(15 * d.stride + (d.kw - 1) - d.pad);
        cfg.numSlots = cfg.relMax - cfg.relMin + 1;
        cfg.wMatFrac = cfg.numSlots * d.kh;
        cfg.wMatElems = static_cast<uint64_t>(cfg.wMatFrac) * 256ULL;
        cfg.wMatBytes = cfg.wMatElems * 2ULL;
        int64_t maxChCore = 0;
        if (d.layoutWidth == d.n && d.tileRows >= d.oh) {
            const uint32_t cU32 = static_cast<uint32_t>(d.c);
            const uint32_t base = cU32 / blkNumU32;
            const uint32_t extra = cU32 - base * blkNumU32;
            const uint32_t first = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
            const uint32_t last = (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
            if (first >= last)
                return;
            cfg.cFirst = static_cast<int64_t>(first);
            cfg.numChCore = static_cast<int64_t>(last - first);
            cfg.firstSubStart = 0;
            cfg.lastSubEnd = 1;
            cfg.batchGroups = 1;
            cfg.rowGroups = 1;
            cfg.rgGroups = 1;
            cfg.subPerCh = 1;
            maxChCore = static_cast<int64_t>(base + (extra > 0U ? 1U : 0U));
            cfg.totalWaves =
                static_cast<uint64_t>(cfg.numChCore) *
                static_cast<uint64_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(cfg.bWave));
        } else {
            cfg.rowGroups = (d.oh + d.tileRows - 1) / d.tileRows;
            cfg.rgGroups = (cfg.rowGroups + cfg.rgChunk - 1) / cfg.rgChunk;
            cfg.batchGroups = d.n / cfg.batchChunk;
            cfg.subPerCh = cfg.batchGroups * cfg.rgGroups;
            const uint64_t totalTasks = static_cast<uint64_t>(d.c) * static_cast<uint64_t>(cfg.subPerCh);
            const uint64_t blkNum = static_cast<uint64_t>(blkNumU32);
            const uint64_t aicBlk = static_cast<uint64_t>(aicBlkU32);
            if (totalTasks == 0ULL)
                return;
            const uint64_t base = totalTasks / blkNum, extra = totalTasks % blkNum;
            const uint64_t firstTask = aicBlk * base + (aicBlk < extra ? aicBlk : extra);
            const uint64_t lastTask = (aicBlk + 1ULL) * base + ((aicBlk + 1ULL) < extra ? (aicBlk + 1ULL) : extra);
            if (firstTask >= lastTask)
                return;
            cfg.cFirst = static_cast<int64_t>(firstTask / static_cast<uint64_t>(cfg.subPerCh));
            const int64_t cLast = static_cast<int64_t>((lastTask - 1ULL) / static_cast<uint64_t>(cfg.subPerCh));
            cfg.numChCore = cLast - cfg.cFirst + 1;
            cfg.firstSubStart = static_cast<int64_t>(firstTask - static_cast<uint64_t>(cfg.cFirst) *
                                                                     static_cast<uint64_t>(cfg.subPerCh));
            cfg.lastSubEnd =
                static_cast<int64_t>(lastTask - static_cast<uint64_t>(cLast) * static_cast<uint64_t>(cfg.subPerCh));
            const int64_t maxTasks = static_cast<int64_t>((totalTasks + blkNum - 1ULL) / blkNum);
            maxChCore = (cfg.subPerCh == 1) ? maxTasks : (1 + (maxTasks - 1 + cfg.subPerCh - 1) / cfg.subPerCh);
            if (cfg.rowGroups == 1) {
                cfg.totalWaves = (lastTask - firstTask) * static_cast<uint64_t>(cfg.batchChunk / cfg.bWave);
            } else {
                uint64_t totalRgCount = 0ULL;
                const int64_t lastRggRg = cfg.rowGroups - (cfg.rgGroups - 1) * cfg.rgChunk;
                for (uint64_t tk = firstTask; tk < lastTask; ++tk) {
                    const int64_t subT = static_cast<int64_t>(tk % static_cast<uint64_t>(cfg.subPerCh));
                    const int64_t rggT = subT % cfg.rgGroups;
                    totalRgCount += static_cast<uint64_t>((rggT == cfg.rgGroups - 1) ? lastRggRg : cfg.rgChunk);
                }
                cfg.totalWaves = totalRgCount * static_cast<uint64_t>(cfg.batchChunk / cfg.bWave);
            }
        }
        const uint64_t biasZoneBytes = (((static_cast<uint64_t>(maxChCore) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
        const uint64_t wZoneBytes = (((static_cast<uint64_t>(maxChCore) * cfg.wMatBytes) + 511ULL) / 512ULL) * 512ULL;
        uint64_t xSlotBytes = 0ULL;
        if (cfg.stagedX) {
            cfg.stValidRows = MinI64(d.h, (d.oh - 1) + (d.kh - 1) + 1 - d.pad);
            xSlotBytes =
                (((static_cast<uint64_t>(cfg.bWave * cfg.stValidRows * cfg.wC1) * 32ULL) + 511ULL) / 512ULL) * 512ULL;
            cfg.xSlotElems = xSlotBytes >> 1;
        }
        uint64_t ySlotBytes = 0ULL;
        if (cfg.offloadY) {
            const int64_t maxWaveOh = (cfg.rowGroups == 1) ? d.oh : d.tileRows;
            const int64_t owAl16 = cfg.owC1 * 16;
            ySlotBytes = (((static_cast<uint64_t>(cfg.bWave * maxWaveOh * owAl16) * 2ULL) + 511ULL) / 512ULL) * 512ULL;
            const int64_t myMaxB = (cfg.bWave >= 2) ? ((cfg.bWave + 1) / 2) : 1;
            const int64_t myMaxOh = (cfg.bWave >= 2) ? maxWaveOh : ((maxWaveOh + 1) / 2);
            cfg.yOffSlotElems =
                static_cast<uint32_t>(((static_cast<uint64_t>(myMaxB * myMaxOh * owAl16) + 255ULL) / 256ULL) * 256ULL);
            cfg.yOffBufBytes = static_cast<uint64_t>(cfg.yOffSlotElems) * 4ULL;
        }
        const uint64_t perBlkBytes = biasZoneBytes + wZoneBytes + 2ULL * xSlotBytes + 2ULL * ySlotBytes;
        GM_ADDR userWs = GetUserWorkspace(workspace);
        if (userWs == nullptr)
            return;
        __gm__ uint8_t* wsBlkRaw =
            reinterpret_cast<__gm__ uint8_t*>(userWs) + static_cast<uint64_t>(aicBlkU32) * perBlkBytes;
        GlobalTensor<float> wsBias;
        GlobalTensor<half> wsW, wsX0, wsX1, wsY0, wsY1;
        wsBias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBlkRaw));
        wsW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsBlkRaw + biasZoneBytes));
        if (cfg.stagedX) {
            wsX0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsBlkRaw + biasZoneBytes + wZoneBytes));
            wsX1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsBlkRaw + biasZoneBytes + wZoneBytes + xSlotBytes));
        }
        if (cfg.offloadY) {
            wsY0.SetGlobalBuffer(
                reinterpret_cast<__gm__ half*>(wsBlkRaw + biasZoneBytes + wZoneBytes + 2ULL * xSlotBytes));
            wsY1.SetGlobalBuffer(
                reinterpret_cast<__gm__ half*>(wsBlkRaw + biasZoneBytes + wZoneBytes + 2ULL * xSlotBytes + ySlotBytes));
        }
        const bool sym3 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 3 && d.kw == 3 &&
                           d.pad == 1 && cfg.numSlots == 3);
        const bool sym5 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 5 && d.kw == 5 &&
                           d.pad == 2 && cfg.numSlots == 3);
        const bool sym7 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 7 && d.kw == 7 &&
                           d.pad == 3 && cfg.numSlots == 3);
        if ASCEND_IS_AIV {
            if (cfg.stagedX) {
                if (sym3)
                    RunAivStaged<3>(d, cfg, x, w, b, y, wsW, wsBias, wsX0, wsX1);
                else if (sym5)
                    RunAivStaged<5>(d, cfg, x, w, b, y, wsW, wsBias, wsX0, wsX1);
                else if (sym7)
                    RunAivStaged<7>(d, cfg, x, w, b, y, wsW, wsBias, wsX0, wsX1);
                else
                    RunAivStaged<0>(d, cfg, x, w, b, y, wsW, wsBias, wsX0, wsX1);
            } else if (sym3) {
                RunAivSym<3>(d, cfg, x, w, b, y, wsW, wsBias, wsY0, wsY1);
            } else if (sym5) {
                RunAivSym<5>(d, cfg, x, w, b, y, wsW, wsBias, wsY0, wsY1);
            } else if (sym7) {
                RunAivSym<7>(d, cfg, x, w, b, y, wsW, wsBias, wsY0, wsY1);
            } else {
                RunAivGen(d, cfg, x, w, b, y, wsW, wsBias, wsY0, wsY1);
            }
            return;
        }
        if ASCEND_IS_AIC {
            const bool isSymAny = sym3 || sym5 || sym7;
            if (cfg.stagedX) {
                if (isSymAny)
                    RunAicStaged<true>(d, cfg, y, wsW, wsBias, wsX0, wsX1);
                else
                    RunAicStaged<false>(d, cfg, y, wsW, wsBias, wsX0, wsX1);
            } else if (d.layoutMode == DwLayout::kCubeSplit) {
                RunAicMultiRgSplit(d, cfg, x, y, wsW, wsBias);
            } else if (cfg.rowGroups == 1 && (cfg.wC1 >= 2 || !isSymAny)) {
                if (isSymAny)
                    RunAicRg1<true>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
                else
                    RunAicRg1<false>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
            } else {
                if (isSymAny)
                    RunAicMultiRg<true>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
                else
                    RunAicMultiRg<false>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
            }
        }
        return;
    }

    // 确定性共享判据：同 Block 的 AIC 与 AIV 计算出完全一致的 ChMerge maxG（支持 H%16!=0 与非对齐宽 Direct Nd2Nz + 任意 batchGroups>=1）
    template <int32_t SymK>
    __aicore__ static inline int32_t ComputeChMergeMaxG(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg)
    {
        if constexpr (SymK <= 0)
            return 0;
        const int32_t wC1I32 = static_cast<int32_t>(cfg.wC1);
        const int64_t ohPad = ((d.oh + 15) / 16) * 16;
        const int64_t inPlane = d.h * d.w;
        if (cfg.offloadY || cfg.stagedX || cfg.rowGroups != 1 || cfg.rgGroups != 1 || cfg.numChCore < 2 || d.n < 2 ||
            d.h != d.oh || d.w != d.ow || d.h < 16 || ohPad > 64 || inPlane > DwLimit::kMaxField16 ||
            !(wC1I32 == 2 || (wC1I32 >= 4 && (wC1I32 % 3) != 0))) {
            return 0;
        }
        const uint64_t wMatBytesC = static_cast<uint64_t>(SymK * 1536);
        const uint64_t chL0bBytes = static_cast<uint64_t>((wC1I32 > 2 ? 7 : 4) * SymK) * 512ULL;
        const uint64_t btChBytes = (wC1I32 <= 4) ? 128ULL : 192ULL;
        const bool multiBg = (cfg.batchGroups > 1 || cfg.firstSubStart != 0 || cfg.lastSubEnd != 1);
        const bool alignedW = ((d.w & 15) == 0);
        if (multiBg && alignedW && SymK > 5)
            return 0;
        const int32_t minG = (multiBg && alignedW) ? 3 : 2;
        const int32_t maxCand = (cfg.numChCore < 4) ? static_cast<int32_t>(cfg.numChCore) : 4;
        const uint64_t l0bLim = DecodeL0bBytes(d.tileWidth);
        const uint64_t l1Lim = DecodeL1LimitBytes(d.tileWidth);
        int32_t bestG = 0;
        for (int32_t candG = maxCand; candG >= minG; --candG) {
            const uint64_t mL0aSlot = static_cast<uint64_t>(candG * ohPad) * static_cast<uint64_t>(SymK * 16) * 2ULL;
            const uint64_t mL0bTot = static_cast<uint64_t>(candG) * chL0bBytes;
            const uint64_t mL0cSlot = static_cast<uint64_t>(candG * wC1I32 * ohPad) * 64ULL;
            const uint64_t mBtTot = static_cast<uint64_t>(candG) * btChBytes;
            const uint64_t mL1Slot = ((static_cast<uint64_t>(candG * wC1I32 * d.h) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t mL1Tot =
                2ULL * mL1Slot + static_cast<uint64_t>(cfg.numChCore) * (wMatBytesC + 64ULL) + 8192ULL;
            if (mL0aSlot <= 32768ULL && mL0bTot <= l0bLim && mL0cSlot <= 65536ULL && mBtTot <= 1024ULL &&
                mL1Tot <= l1Lim) {
                bestG = candG;
                break;
            }
        }
        // 双缓冲选择：若 bestG 无法启用双缓冲 L0B 或 3-Slot L0A，而 bestG-1 同时满足双缓冲 L0B + 双缓冲 BT + 3-Slot L0A，
        // 优先选 bestG-1（如 SymK=3 wC1=4 选 3：63KiB 真双缓冲 L0B + 54KiB 3-Slot 无断流 L0A + 连续 24KiB Fixpipe。）
        if (bestG >= 3 && (bestG - 1) >= minG) {
            const uint64_t bestL0a = static_cast<uint64_t>(bestG * ohPad) * static_cast<uint64_t>(SymK * 16) * 2ULL;
            const bool bestDblB = (2ULL * static_cast<uint64_t>(bestG) * chL0bBytes <= l0bLim) &&
                                  (d.hasBias == 0 || 2ULL * static_cast<uint64_t>(bestG) * btChBytes <= 1024ULL);
            const bool best3A = (3ULL * bestL0a <= DwLimit::kL0aTripleBudgetBytes);
            if (!bestDblB || !best3A) {
                const int32_t altG = bestG - 1;
                const uint64_t altL0a = static_cast<uint64_t>(altG * ohPad) * static_cast<uint64_t>(SymK * 16) * 2ULL;
                const bool altDblB = (2ULL * static_cast<uint64_t>(altG) * chL0bBytes <= l0bLim) &&
                                     (d.hasBias == 0 || 2ULL * static_cast<uint64_t>(altG) * btChBytes <= 1024ULL);
                const bool alt3A = (3ULL * altL0a <= DwLimit::kL0aTripleBudgetBytes);
                if (altDblB && alt3A)
                    bestG = altG;
            }
        }
        return bestG;
    }

    // K=7 时分三次 Gather，避免逐个广播权重。
    // - K in {3,5}: 零 MTE2_S/MTE3_V 停顿，Scalar L1 D-Cache 直读 wGm/bGm 唤醒 AIC；
    //   oneWave=true 单波发完 <=4ch；splitWave2=true 将 Wave-2 拆为 [4,8) (flag 2) + [8,nCh) (flag 3) 消除 ChMerge 跨组气泡。
    template <int32_t K>
    __aicore__ __attribute__((noinline)) void
    RunAivSym1To1(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg, GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                  GlobalTensor<half>& wsW, GlobalTensor<float>& wsBias, bool oneWave = false, bool splitWave2 = false)
    {
        if ASCEND_IS_AIV {
            constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
            constexpr uint32_t SLOT_ELEMS = static_cast<uint32_t>(K * 256);
            constexpr uint16_t S_BLK = static_cast<uint16_t>(K * 16);
            constexpr uint64_t WMAT_ELEMS = 3ULL * static_cast<uint64_t>(SLOT_ELEMS);
            constexpr uint32_t WMAT_U32 = static_cast<uint32_t>(WMAT_ELEMS);
            GlobalTensor<half> wGm;
            GlobalTensor<float> bGm;
            wGm.SetGlobalBuffer((__gm__ half*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            const bool hasBias = (d.hasBias != 0);
            const uint32_t nCh = static_cast<uint32_t>(cfg.numChCore);
            const uint32_t fbOw = ((static_cast<uint32_t>(d.ow) + 63U) / 64U) * 64U;
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            const int32_t c1 = oneWave ? numChI32 : MinI32(numChI32, 1);
            const int32_t c2 = oneWave ? numChI32 : MinI32(numChI32, 4);
            const int32_t c3 = (oneWave || !splitWave2) ? numChI32 : MinI32(numChI32, 8);
            const int32_t c4 = (oneWave || !splitWave2) ? numChI32 : MinI32(numChI32, 12);
            const int32_t c5 = (oneWave || !splitWave2) ? numChI32 : MinI32(numChI32, 16);
            const int32_t c6 = (oneWave || !splitWave2) ? numChI32 : MinI32(numChI32, 20);
            const int32_t wBegs[7] = {0, c1, c2, c3, c4, c5, c6};
            const int32_t wEnds[7] = {c1, c2, c3, c4, c5, c6, numChI32};
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
            uint32_t anyNf = 0U;
            if constexpr (K == 7) {
                // 所有 Duplicate 目标 (gIdx/wRaw/biasBulk) 严格前置低址 <25KB 免疫 64KB 截断；matAll 仅由 Gather 写入（32-bit 寻址）
                constexpr uint32_t TAPS_STRIDE = 96U;
                const uint32_t bulkWElems = nCh * TAPS_STRIDE;
                auto gIdxBase = ub.Alloc<uint32_t>(3U * SLOT_ELEMS);
                auto wRaw = ub.Alloc<half>(bulkWElems);
                LocalTensor<float> biasBulk;
                if (hasBias)
                    biasBulk = ub.Alloc<float>(nCh * 16U);
                auto matAll = ub.Alloc<half>(nCh * WMAT_U32);
                auto gIdx0 = gIdxBase, gIdx1 = gIdxBase[SLOT_ELEMS], gIdx2 = gIdxBase[2U * SLOT_ELEMS];
                Duplicate(wRaw, static_cast<half>(0), bulkWElems);
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopyPad(wRaw, wGm[cfg.cFirst * static_cast<int64_t>(TAPS)],
                            DataCopyExtParams{static_cast<uint16_t>(nCh), TAPS * 2U, 0U, 2U, 0U},
                            DataCopyPadExtParams<half>{true, 0U, 15U, static_cast<half>(0)});
                SetFlag<HardEvent::MTE2_V>(0);
                BuildSymGatherIdx<7, 0>(gIdx0);
                BuildSymGatherIdx<7, 1>(gIdx1);
                BuildSymGatherIdx<7, 2>(gIdx2);
                WaitFlag<HardEvent::MTE2_V>(0);
                for (int32_t wi = 0; wi < 7; ++wi) {
                    const int32_t cb = wBegs[wi], ce = wEnds[wi];
                    if (cb >= ce)
                        continue;
                    const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                    for (int32_t ci = cb; ci < ce; ++ci) {
                        const uint32_t chW = static_cast<uint32_t>(ci) * TAPS_STRIDE;
                        const uint32_t chM = static_cast<uint32_t>(ci) * WMAT_U32;
                        Gather(matAll[chM], wRaw[chW], gIdx0, 0U, SLOT_ELEMS);
                        Gather(matAll[chM + SLOT_ELEMS], wRaw[chW], gIdx1, 0U, SLOT_ELEMS);
                        Gather(matAll[chM + 2U * SLOT_ELEMS], wRaw[chW], gIdx2, 0U, SLOT_ELEMS);
                    }
                    if (hasBias) {
                        for (int32_t ci = cb; ci < ce; ++ci) {
                            const float bv = bGm.GetValue(cfg.cFirst + ci);
                            Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bv, 16U);
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS], matAll[static_cast<uint32_t>(cb) * WMAT_U32],
                             DataCopyParams{1, static_cast<uint16_t>(cnt * 3U * S_BLK), 0, 0});
                    if (hasBias) {
                        DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL], biasBulk[static_cast<uint32_t>(cb) * 16U],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    }
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                }
            } else {
                // 小卷积核直接读取权重和偏置，将 UB 留给矩阵打包。
                LocalTensor<float> biasBulk;
                if (hasBias)
                    biasBulk = ub.Alloc<float>(nCh * 16U);
                auto matAll = ub.Alloc<half>(nCh * WMAT_U32);
                constexpr uint32_t WMAT_B = WMAT_U32 * 2U;
                constexpr int32_t MAX_SAFE_CH = (DwLimit::kWeightPackBudgetBytes >= WMAT_B)
                                                    ? static_cast<int32_t>(DwLimit::kWeightPackBudgetBytes / WMAT_B)
                                                    : 1;
                const bool mat11Over64k =
                    (static_cast<uint64_t>(nCh) * WMAT_B + (hasBias ? (static_cast<uint64_t>(nCh) * 64ULL) : 0ULL) >
                     65536ULL);
                for (int32_t wi = 0; wi < 7; ++wi) {
                    const int32_t cb = wBegs[wi], ce = wEnds[wi];
                    if (cb >= ce)
                        continue;
                    const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                    if (wi > 0 && mat11Over64k) {
                        SetFlag<HardEvent::MTE3_V>(0);
                        WaitFlag<HardEvent::MTE3_V>(0);
                    }
                    for (int32_t scb = cb; scb < ce; scb += MAX_SAFE_CH) {
                        const int32_t sce = MinI32(ce, scb + MAX_SAFE_CH);
                        if (scb > cb)
                            PipeBarrier<PIPE_V>();
                        Duplicate(matAll[static_cast<uint32_t>(scb) * WMAT_U32], static_cast<half>(0),
                                  static_cast<uint32_t>(sce - scb) * WMAT_U32);
                    }
                    PipeBarrier<PIPE_V>();
                    for (int32_t scb = cb; scb < ce; scb += MAX_SAFE_CH) {
                        const int32_t sce = MinI32(ce, scb + MAX_SAFE_CH);
                        if (scb > cb)
                            PipeBarrier<PIPE_V>();
                        FillSymContigGmKw<K, 0>(matAll, wGm, cfg.cFirst, scb, sce, anyNf);
                        FillSymContigGmKw<K, 1>(matAll, wGm, cfg.cFirst, scb, sce, anyNf);
                        FillSymContigGmKw<K, 2>(matAll, wGm, cfg.cFirst, scb, sce, anyNf);
                        if constexpr (K >= 5) {
                            FillSymContigGmKw<K, 3>(matAll, wGm, cfg.cFirst, scb, sce, anyNf);
                            FillSymContigGmKw<K, 4>(matAll, wGm, cfg.cFirst, scb, sce, anyNf);
                        }
                    }
                    ResetMask();
                    if (hasBias) {
                        PipeBarrier<PIPE_V>();
                        for (int32_t ci = cb; ci < ce; ++ci) {
                            const float bv = bGm.GetValue(cfg.cFirst + ci);
                            Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bv, 16U);
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS], matAll[static_cast<uint32_t>(cb) * WMAT_U32],
                             DataCopyParams{1, static_cast<uint16_t>(cnt * 3U * S_BLK), 0, 0});
                    if (hasBias)
                        DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL], biasBulk[static_cast<uint32_t>(cb) * 16U],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
                }
            }
        }
    }

    // Zero-TPipe 1:1 general AIV packer (zero MTE2_S stall: direct Scalar L1 D-Cache wGm.GetValue!)
    __aicore__ __attribute__((noinline)) void RunAivGen1To1(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                            GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                            GlobalTensor<half>& wsW, GlobalTensor<float>& wsBias)
    {
        if ASCEND_IS_AIV {
            GlobalTensor<half> wGm;
            GlobalTensor<float> bGm;
            wGm.SetGlobalBuffer((__gm__ half*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            const bool hasBias = (d.hasBias != 0);
            const int32_t khI32 = static_cast<int32_t>(d.kh);
            const int32_t kwI32 = static_cast<int32_t>(d.kw);
            const uint32_t taps = static_cast<uint32_t>(khI32 * kwI32);
            const uint32_t slotElems = static_cast<uint32_t>(khI32 * 256);
            const uint32_t wMatU32 = static_cast<uint32_t>(cfg.wMatElems);
            const uint16_t wMatBlk = static_cast<uint16_t>(wMatU32 >> 4);
            const uint32_t nCh = static_cast<uint32_t>(cfg.numChCore);
            const uint32_t fbOw = ((static_cast<uint32_t>(d.ow) + 63U) / 64U) * 64U;
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            const int32_t c1 = MinI32(numChI32, 1), c2 = MinI32(numChI32, 4);
            const int32_t wBegs[3] = {0, c1, c2}, wEnds[3] = {c1, c2, numChI32};
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
            // biasBulk 前置，保证 Duplicate 写偏置时始终落在 UB 低址。
            LocalTensor<float> biasBulk;
            if (hasBias)
                biasBulk = ub.Alloc<float>(nCh * 16U);
            auto matAll = ub.Alloc<half>(nCh * wMatU32);
            Duplicate(matAll, static_cast<half>(0), wMatU32);
            const bool centeredDownsample = d.stride == 2 && d.dilation == 1 && khI32 == kwI32 && cfg.relMin == -1;
            const bool downsampleK3 = centeredDownsample && khI32 == 3 && d.pad == 1 && cfg.numSlots == 3;
            const bool downsampleK5 = centeredDownsample && khI32 == 5 && d.pad == 2 && cfg.numSlots == 4;
            DiagMask dm[4][7];
            if (!downsampleK3 && !downsampleK5) {
                for (int32_t sl = 0; sl < static_cast<int32_t>(cfg.numSlots); ++sl) {
                    const int32_t relKb = static_cast<int32_t>(cfg.relMin) + sl;
                    for (int32_t kw = 0; kw < kwI32; ++kw) {
                        const int32_t dShift = kw - static_cast<int32_t>(d.pad) - relKb * 16;
                        dm[sl][kw] = (d.stride == 2) ? MakeDiagMask16S2(dShift) : MakeDiagMask16(dShift);
                    }
                }
            }
            uint32_t anyNf = 0U;
            const uint32_t wMatB32 = wMatU32 * 2U;
            const int32_t maxSafeCh = (wMatB32 > 0U && DwLimit::kWeightPackBudgetBytes >= wMatB32)
                                          ? static_cast<int32_t>(DwLimit::kWeightPackBudgetBytes / wMatB32)
                                          : 1;
            const bool mat11Over64k = (nCh * wMatB32 + (hasBias ? (nCh * 64U) : 0U) > 65536U);
            for (int32_t wi = 0; wi < 3; ++wi) {
                const int32_t cb = wBegs[wi], ce = wEnds[wi];
                if (cb >= ce)
                    continue;
                const uint16_t cnt = static_cast<uint16_t>(ce - cb);
                if (wi > 0 && mat11Over64k) {
                    // WAR 保护：跨 64KB 时确保上波 wsW/wsBias MTE3 读完再发射本波 PIPE_V
                    SetFlag<HardEvent::MTE3_V>(0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                }
                if (wi > 0) {
                    // WAW 保护：按 <=60KB 通道块分段清零，避免超 65280B Level-2 Duplicate 内部展开无屏障自撞
                    for (int32_t scb = cb; scb < ce; scb += maxSafeCh) {
                        const int32_t sce = MinI32(ce, scb + maxSafeCh);
                        if (scb > cb)
                            PipeBarrier<PIPE_V>();
                        Duplicate(matAll[static_cast<uint32_t>(scb) * wMatU32], static_cast<half>(0),
                                  static_cast<uint32_t>(sce - scb) * wMatU32);
                    }
                }
                PipeBarrier<PIPE_V>();
                const uint32_t cbBase = static_cast<uint32_t>(cb) * wMatU32;
                // WAW 保护：跨 64KB 时按 <=60KB 通道块与 slot 分段隔离，避免 16-bit 截断重叠
                for (int32_t scb = cb; scb < ce; scb += maxSafeCh) {
                    const int32_t sce = MinI32(ce, scb + maxSafeCh);
                    if (scb > cb)
                        PipeBarrier<PIPE_V>();
                    const uint32_t scbBase = static_cast<uint32_t>(scb) * wMatU32;
                    if (downsampleK3) {
                        FillDownsampleMatrix<3>(matAll[scbBase], wGm, cfg.cFirst + scb, sce - scb, wMatU32,
                                                mat11Over64k);
                    } else if (downsampleK5) {
                        FillDownsampleMatrix<5>(matAll[scbBase], wGm, cfg.cFirst + scb, sce - scb, wMatU32,
                                                mat11Over64k);
                    } else {
                        for (int32_t sl = 0; sl < static_cast<int32_t>(cfg.numSlots); ++sl) {
                            if (sl > 0 && mat11Over64k)
                                PipeBarrier<PIPE_V>();
                            FillSlotRangeGm(matAll[scbBase + static_cast<uint32_t>(sl) * slotElems], wGm, cfg.cFirst,
                                            scb, sce, khI32, kwI32, wMatU32, dm[sl]);
                        }
                    }
                }
                ResetMask();
                if (hasBias) {
                    if (mat11Over64k)
                        PipeBarrier<PIPE_V>();
                    for (int32_t ci = cb; ci < ce; ++ci) {
                        const float bv = bGm.GetValue(cfg.cFirst + ci);
                        Duplicate(biasBulk[static_cast<uint32_t>(ci) * 16U], bv, 16U);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(wsW[static_cast<uint64_t>(cb) * cfg.wMatElems], matAll[cbBase],
                         DataCopyParams{1, static_cast<uint16_t>(cnt * wMatBlk), 0, 0});
                if (hasBias)
                    DataCopy(wsBias[static_cast<uint64_t>(cb) * 16ULL], biasBulk[static_cast<uint32_t>(cb) * 16U],
                             DataCopyParams{1, static_cast<uint16_t>(cnt * 2U), 0, 0});
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(wi));
            }
        }
    }

    // RowFold2 (layoutMode=34) Zero-TPipe 1:1 AIV 权重打包核 v2（单次建表 + 每通道 1 条 Gather 直出 60 分形 L0B-ready 布局）：
    // - UB 布局：低址 basePat(11KiB) + bias0/1(128B) + wRaw(<=8KiB) 全 <20KiB 免疫 Duplicate 64KB 截断；高址 gIdx(60KiB, Adds写) + mat0/1(60KiB, Gather写)
    // - 非有限值策略：全部权重送出 L2 后直接扫 UB 内 wRaw（隐藏于 AIC 计算期），发现 anyNf 后调用 RunAivSingleFallbackCold 精确回写
    __aicore__ __attribute__((noinline)) void RunAivRowFold2(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                             GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                             GlobalTensor<half>& wsW, GlobalTensor<float>& wsBias)
    {
        if ASCEND_IS_AIV {
            constexpr uint32_t RF2_WMAT_ELEMS = 32U * 256U;
            constexpr uint16_t RF2_WMAT_BLKS = 512U;
            GlobalTensor<half> wGm;
            GlobalTensor<float> bGm;
            wGm.SetGlobalBuffer((__gm__ half*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            const bool hasBias = (d.hasBias != 0);
            const bool isK5 = (d.kh == 5);
            const uint32_t taps = isK5 ? 25U : 9U;
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            if (numChI32 <= 0) {
                return;
            }
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
            // 全部 Duplicate 目标 < 36 KiB，避免 64 KiB 截断；开核 1D 批量预读全部权重/偏置入 UB，消除每通道 GM 标量读冷启气泡
            auto matBase = ub.Alloc<half>(2U * RF2_WMAT_ELEMS);
            auto maskBase = ub.Alloc<half>(5U * 256U);
            auto biasBase = ub.Alloc<float>(32U);
            const uint32_t wUbElems = ((static_cast<uint32_t>(numChI32) * taps + 15U) / 16U) * 16U;
            auto wUb = ub.Alloc<half>(wUbElems);
            LocalTensor<float> bUb;
            if (hasBias) {
                const uint32_t bUbElems = ((static_cast<uint32_t>(numChI32) + 7U) / 8U) * 8U;
                bUb = ub.Alloc<float>(bUbElems);
            }
            // 异步 MTE2 批量预取本核全部通道权重/偏置，与后续 maskBase 的 PIPE_V Duplicate 完全重叠
            {
                DataCopyExtParams wExt{1U, static_cast<uint32_t>(numChI32) * taps * 2U, 0U, 0U, 0U};
                DataCopyPadExtParams<half> wPad{false, 0U, 0U, static_cast<half>(0)};
                DataCopyPad(wUb, wGm[cfg.cFirst * static_cast<int64_t>(taps)], wExt, wPad);
                if (hasBias) {
                    DataCopyExtParams bExt{1U, static_cast<uint32_t>(numChI32) * 4U, 0U, 0U, 0U};
                    DataCopyPadExtParams<float> bPad{false, 0U, 0U, 0.0f};
                    DataCopyPad(bUb, bGm[cfg.cFirst], bExt, bPad);
                }
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            auto mat0 = matBase, mat1 = matBase[RF2_WMAT_ELEMS];
            auto mSplit8 = maskBase;
            auto mNcGe8 = maskBase[256U];
            auto mKcLt8 = maskBase[512U];
            auto mKcGe8 = maskBase[768U];
            auto mNcLt8 = maskBase[1024U];
            auto bias0 = biasBase, bias1 = biasBase[16U];
            Duplicate(maskBase, static_cast<half>(0), 5U * 256U);
            PipeBarrier<PIPE_V>();
            {
                uint64_t mkLo[2] = {DwBits::kLowBytes, DwBits::kLowBytes};
                uint64_t mkHi[2] = {DwBits::kHighBytes, DwBits::kHighBytes};
                const half one = static_cast<half>(1.0f);
                Duplicate(mSplit8, one, mkLo, 1, 1, 8);
                Duplicate(mSplit8[128U], one, mkHi, 1, 1, 8);
                Duplicate(mKcLt8, one, mkLo, 1, 1, 8);
                Duplicate(mKcLt8[128U], one, mkLo, 1, 1, 8);
                Duplicate(mKcGe8, one, mkHi, 1, 1, 8);
                Duplicate(mKcGe8[128U], one, mkHi, 1, 1, 8);
                ResetMask();
                Duplicate(mNcGe8[128U], one, 128U);
                Duplicate(mNcLt8, one, 128U);
            }
            PipeBarrier<PIPE_V>();
            // RAW 保护：确保 MTE2 批量写入 wUb/bUb 完毕后再由 Scalar 零等待读取
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            for (int32_t ci = 0; ci < numChI32; ++ci) {
                const uint8_t sl = static_cast<uint8_t>(ci & 1);
                auto matCur = sl ? mat1 : mat0;
                auto biasCur = sl ? bias1 : bias0;
                const uint32_t wOff = static_cast<uint32_t>(ci) * taps;
                float bv = 0.0f;
                if (hasBias) {
                    bv = bUb.GetValue(static_cast<uint32_t>(ci));
                }
                // WAR 保护：确保上轮 MTE3 读完 matCur/biasCur 再覆写
                DW_WAIT_EV2(HardEvent::MTE3_V, sl != 0U, EVENT_ID0, EVENT_ID1);
                Duplicate(matCur, static_cast<half>(0), RF2_WMAT_ELEMS);
                PipeBarrier<PIPE_V>();
                if (isK5) {
                    FillRf2CoreKw<true, 0>(matCur, wUb, wOff);
                    FillRf2CoreKw<true, 1>(matCur, wUb, wOff);
                    FillRf2CoreKw<true, 2>(matCur, wUb, wOff);
                    FillRf2CoreKw<true, 3>(matCur, wUb, wOff);
                    FillRf2CoreKw<true, 4>(matCur, wUb, wOff);
                } else {
                    FillRf2CoreKw<false, 1>(matCur, wUb, wOff);
                    FillRf2CoreKw<false, 2>(matCur, wUb, wOff);
                    FillRf2CoreKw<false, 3>(matCur, wUb, wOff);
                }
                ResetMask();
                // RAW 保护：核心分形打包完毕后由 5 个常量掩码经 Mul 派生 5 个边界矩阵
                PipeBarrier<PIPE_V>();
                Mul(matCur[10U * 256U], matCur[4U * 256U], mSplit8, 256U);
                if (isK5) {
                    Mul(matCur[9U * 256U], matCur[3U * 256U], mSplit8, 256U);
                    Mul(matCur[11U * 256U], matCur[5U * 256U], mSplit8, 256U);
                }
                Mul(matCur[17U * 256U], matCur[13U * 256U], mNcGe8, 256U);
                Mul(matCur[18U * 256U], matCur[14U * 256U], mNcGe8, 256U);
                Mul(matCur[20U * 256U], matCur[13U * 256U], mKcLt8, 256U);
                Mul(matCur[21U * 256U], matCur[14U * 256U], mKcLt8, 256U);
                Mul(matCur[26U * 256U], matCur[23U * 256U], mKcGe8, 256U);
                Mul(matCur[27U * 256U], matCur[24U * 256U], mKcGe8, 256U);
                Mul(matCur[29U * 256U], matCur[23U * 256U], mNcLt8, 256U);
                Mul(matCur[30U * 256U], matCur[24U * 256U], mNcLt8, 256U);
                if (hasBias)
                    Duplicate(biasCur, bv, 16U);
                // RAW 保护：PIPE_V 打包完毕后交由 PIPE_MTE3 写出至 L2 wsW/wsBias
                DW_SET_EV2(HardEvent::V_MTE3, sl != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::V_MTE3, sl != 0U, EVENT_ID0, EVENT_ID1);
                DataCopy(wsW[static_cast<uint64_t>(ci) * static_cast<uint64_t>(RF2_WMAT_ELEMS)], matCur,
                         DataCopyParams{1, RF2_WMAT_BLKS, 0, 0});
                if (hasBias) {
                    DataCopy(wsBias[static_cast<uint64_t>(ci) * 16ULL], biasCur, DataCopyParams{1, 2U, 0, 0});
                }
                DW_SET_EV2(HardEvent::MTE3_V, sl != 0U, EVENT_ID0, EVENT_ID1);
                if (ci < 6) {
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(ci));
                } else if (ci == numChI32 - 1) {
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(6);
                }
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    // RowFold2-S2 编译期零循环稀疏掩码生成器（支持 W in {40,56,72}，零运行时建表，每通道仅 ~22 条直发 Duplicate）
    __aicore__ static constexpr DiagMask MakeRf2S2Mask(int32_t W, int32_t n1, int32_t hr, int32_t kw, int32_t c1)
    {
        DiagMask m{0ULL, 0ULL, 0ULL, 0ULL, false, false};
        const int32_t OW = W >> 1;
        const int32_t owBase = n1 * 16;
        const int32_t cMin = hr * W;
        for (int32_t n0 = 0; n0 < 16; ++n0) {
            const int32_t ow = owBase + n0;
            if (ow >= OW)
                break;
            const int32_t iw = 2 * ow + kw - 1;
            if (iw < 0 || iw >= W)
                continue;
            const int32_t cf = cMin + iw;
            if ((cf >> 4) != c1)
                continue;
            const int32_t k0 = cf & 15;
            if (n0 < 8) {
                const int32_t bit = n0 * 16 + k0;
                if (bit < 64)
                    m.lo0 |= (1ULL << bit);
                else
                    m.hi0 |= (1ULL << (bit - 64));
                m.has0 = true;
            } else {
                const int32_t bit = (n0 - 8) * 16 + k0;
                if (bit < 64)
                    m.lo1 |= (1ULL << bit);
                else
                    m.hi1 |= (1ULL << (bit - 64));
                m.has1 = true;
            }
        }
        return m;
    }

    template <int32_t W, int32_t KW, int32_t N1Idx, int32_t C1Idx>
    __aicore__ static inline void EmitRf2S2Cell(const LocalTensor<half>& matCur, half wTop, half wMid, half wBot)
    {
        constexpr int32_t N1 = ((W >> 1) + 15) >> 4;
        constexpr int32_t WC1 = (W << 1) >> 4;
        constexpr DiagMask M0 = MakeRf2S2Mask(W, N1Idx, 0, KW, C1Idx);
        constexpr DiagMask M1 = MakeRf2S2Mask(W, N1Idx, 1, KW, C1Idx);
        constexpr uint32_t fMid = static_cast<uint32_t>((2 * C1Idx + 1) * N1 + N1Idx) * 256U;
        constexpr uint32_t fTop = static_cast<uint32_t>((2 * C1Idx) * N1 + N1Idx) * 256U;
        if constexpr (M0.has0) {
            uint64_t mk[2] = {M0.lo0, M0.hi0};
            Duplicate(matCur[fMid], wMid, mk, 1, 1, 8);
        }
        if constexpr (M0.has1) {
            uint64_t mk[2] = {M0.lo1, M0.hi1};
            Duplicate(matCur[fMid + 128U], wMid, mk, 1, 1, 8);
        }
        if constexpr (M1.has0) {
            uint64_t mk[2] = {M1.lo0, M1.hi0};
            Duplicate(matCur[fMid], wBot, mk, 1, 1, 8);
            Duplicate(matCur[fTop], wTop, mk, 1, 1, 8);
        }
        if constexpr (M1.has1) {
            uint64_t mk[2] = {M1.lo1, M1.hi1};
            Duplicate(matCur[fMid + 128U], wBot, mk, 1, 1, 8);
            Duplicate(matCur[fTop + 128U], wTop, mk, 1, 1, 8);
        }
        if constexpr (C1Idx + 1 < WC1) {
            EmitRf2S2Cell<W, KW, N1Idx, C1Idx + 1>(matCur, wTop, wMid, wBot);
        } else if constexpr (N1Idx + 1 < N1) {
            EmitRf2S2Cell<W, KW, N1Idx + 1, 0>(matCur, wTop, wMid, wBot);
        }
    }

    template <int32_t W>
    __aicore__ static inline void FillRf2S2Const(const LocalTensor<half>& matCur, const LocalTensor<half>& wUb,
                                                 uint32_t wOff)
    {
        const half w0 = wUb.GetValue(wOff + 0U), w1 = wUb.GetValue(wOff + 1U), w2 = wUb.GetValue(wOff + 2U);
        const half w3 = wUb.GetValue(wOff + 3U), w4 = wUb.GetValue(wOff + 4U), w5 = wUb.GetValue(wOff + 5U);
        const half w6 = wUb.GetValue(wOff + 6U), w7 = wUb.GetValue(wOff + 7U), w8 = wUb.GetValue(wOff + 8U);
        PipeBarrier<PIPE_V>(); // WAW: 清零完毕后发射 kw=0 掩码写
        EmitRf2S2Cell<W, 0, 0, 0>(matCur, w0, w3, w6);
        PipeBarrier<PIPE_V>(); // WAW: kw=0 -> kw=1 同分形不同位掩码隔离
        EmitRf2S2Cell<W, 1, 0, 0>(matCur, w1, w4, w7);
        PipeBarrier<PIPE_V>(); // WAW: kw=1 -> kw=2 同分形不同位掩码隔离
        EmitRf2S2Cell<W, 2, 0, 0>(matCur, w2, w5, w8);
        ResetMask();
    }

    __aicore__ __attribute__((noinline)) void RunAivRowFold2S2(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                               GM_ADDR w, GM_ADDR b, GlobalTensor<half>& wsW,
                                                               GlobalTensor<float>& wsBias)
    {
        if ASCEND_IS_AIV {
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            if (numChI32 <= 0)
                return;
            InitSocState();
            const int32_t W = static_cast<int32_t>(d.w);
            const uint32_t wMatElems = static_cast<uint32_t>(cfg.wMatElems);
            const uint16_t wMatBlks = static_cast<uint16_t>(cfg.wMatFrac * 16);
            const bool hasBias = (d.hasBias != 0);
            GlobalTensor<half> wGm;
            GlobalTensor<float> bGm;
            wGm.SetGlobalBuffer((__gm__ half*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
            auto matBase = ub.Alloc<half>(2U * wMatElems);
            auto biasBase = ub.Alloc<float>(32U);
            const uint32_t wUbElems = ((static_cast<uint32_t>(numChI32) * 9U + 15U) / 16U) * 16U;
            auto wUb = ub.Alloc<half>(wUbElems);
            LocalTensor<float> bUb;
            if (hasBias) {
                const uint32_t bUbElems = ((static_cast<uint32_t>(numChI32) + 7U) / 8U) * 8U;
                bUb = ub.Alloc<float>(bUbElems);
            }
            {
                DataCopyExtParams wExt{1U, static_cast<uint32_t>(numChI32) * 18U, 0U, 0U, 0U};
                DataCopyPadExtParams<half> wPad{false, 0U, 0U, static_cast<half>(0)};
                DataCopyPad(wUb, wGm[cfg.cFirst * 9LL], wExt, wPad);
                if (hasBias) {
                    DataCopyExtParams bExt{1U, static_cast<uint32_t>(numChI32) * 4U, 0U, 0U, 0U};
                    DataCopyPadExtParams<float> bPad{false, 0U, 0U, 0.0f};
                    DataCopyPad(bUb, bGm[cfg.cFirst], bExt, bPad);
                }
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            auto mat0 = matBase, mat1 = matBase[wMatElems];
            auto bias0 = biasBase, bias1 = biasBase[16U];
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            for (int32_t ci = 0; ci < numChI32; ++ci) {
                const uint8_t sl = static_cast<uint8_t>(ci & 1);
                auto matCur = sl ? mat1 : mat0;
                auto biasCur = sl ? bias1 : bias0;
                const uint32_t wOff = static_cast<uint32_t>(ci) * 9U;
                const float bv = hasBias ? bUb.GetValue(static_cast<uint32_t>(ci)) : 0.0f;
                DW_WAIT_EV2(HardEvent::MTE3_V, sl != 0U, EVENT_ID0, EVENT_ID1);
                Duplicate(matCur, static_cast<half>(0), wMatElems);
                if (W == 56)
                    FillRf2S2Const<56>(matCur, wUb, wOff);
                else if (W == 40)
                    FillRf2S2Const<40>(matCur, wUb, wOff);
                else
                    FillRf2S2Const<72>(matCur, wUb, wOff);
                if (hasBias)
                    Duplicate(biasCur, bv, 16U);
                DW_SET_EV2(HardEvent::V_MTE3, sl != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::V_MTE3, sl != 0U, EVENT_ID0, EVENT_ID1);
                DataCopy(wsW[static_cast<uint64_t>(ci) * static_cast<uint64_t>(wMatElems)], matCur,
                         DataCopyParams{1, wMatBlks, 0, 0});
                if (hasBias)
                    DataCopy(wsBias[static_cast<uint64_t>(ci) * 16ULL], biasCur, DataCopyParams{1, 2U, 0, 0});
                DW_SET_EV2(HardEvent::MTE3_V, sl != 0U, EVENT_ID0, EVENT_ID1);
                if (ci < 6)
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(ci));
                else if (ci == numChI32 - 1)
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(6);
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    // RowFold112 AIV 单指令 Gather 权重生成器（Mode 0=W28K3, 1=W28K5, 2=W56K3）：
    // 一次性载入紧凑字节偏移表并 Cast->u32，每通道仅 1 条 Gather 打包 16/22/38 个唯一分形
    template <int32_t Mode>
    __aicore__ __attribute__((noinline)) void RunAivRowFold112(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                               GM_ADDR w, GM_ADDR b, GlobalTensor<half>& wsW,
                                                               GlobalTensor<float>& wsBias)
    {
        if ASCEND_IS_AIV {
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            if (numChI32 <= 0)
                return;
            InitSocState();
            constexpr int32_t K = Dw2dRf112Spec<Mode>::K;
            constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
            constexpr uint32_t W_STRIDE = (K == 5) ? 32U : 16U;
            constexpr uint32_t NUNIQ = static_cast<uint32_t>(Dw2dRf112Spec<Mode>::NUNIQ);
            constexpr uint32_t WSFR = static_cast<uint32_t>(Dw2dRf112Spec<Mode>::WSFR);
            constexpr uint32_t UNIQ_ELEMS = NUNIQ * 256U;
            constexpr uint32_t WS_ELEMS = WSFR * 256U;
            constexpr uint16_t WS_BLKS = static_cast<uint16_t>(WSFR * 16U);
            const bool hasBias = (d.hasBias != 0);
            GlobalTensor<half> wGm;
            GlobalTensor<float> bGm;
            GlobalTensor<uint8_t> tapGm;
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
            if constexpr (Mode == 0)
                tapGm.SetGlobalBuffer(const_cast<__gm__ uint8_t*>(DW2D_G_RF112_TAPS_M0.data));
            else if constexpr (Mode == 1)
                tapGm.SetGlobalBuffer(const_cast<__gm__ uint8_t*>(DW2D_G_RF112_TAPS_M1.data));
            else
                tapGm.SetGlobalBuffer(const_cast<__gm__ uint8_t*>(DW2D_G_RF112_TAPS_M2.data));

            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
            // matBase 位于 UB 起始地址且 2*WS_ELEMS*2B <= 45KiB < 64KiB，零分形 Duplicate 绝对安全
            auto matBase = ub.Alloc<half>(2U * WS_ELEMS);
            auto biasBase = ub.Alloc<float>(32U);
            auto idxI32 = ub.Alloc<int32_t>(UNIQ_ELEMS);
            auto f16Tmp = ub.Alloc<half>(UNIQ_ELEMS);
            auto u8Tmp = ub.Alloc<uint8_t>(UNIQ_ELEMS);
            auto wRaw = ub.Alloc<half>(static_cast<uint32_t>(numChI32) * W_STRIDE);
            LocalTensor<float> bUb;
            if (hasBias)
                bUb = ub.Alloc<float>(((static_cast<uint32_t>(numChI32) + 7U) / 8U) * 8U);

            // 并发 MTE2 预取唯一分形偏移表 + 全通道硬件零填充权重 + 偏置
            DataCopy(u8Tmp, tapGm, DataCopyParams{1U, static_cast<uint16_t>(UNIQ_ELEMS / 32U), 0U, 0U});
            {
                DataCopyExtParams wExt{static_cast<uint16_t>(numChI32), TAPS * 2U, 0U, 0U, 0U};
                DataCopyPadExtParams<half> wPad{true, 0U, static_cast<uint8_t>(W_STRIDE - TAPS), static_cast<half>(0)};
                DataCopyPad(wRaw, wGm[cfg.cFirst * static_cast<int64_t>(TAPS)], wExt, wPad);
                if (hasBias) {
                    DataCopyExtParams bExt{1U, static_cast<uint32_t>(numChI32) * 4U, 0U, 0U, 0U};
                    DataCopyPadExtParams<float> bPad{false, 0U, 0U, 0.0f};
                    DataCopyPad(bUb, bGm[cfg.cFirst], bExt, bPad);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (hasBias)
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

            auto mat0 = matBase, mat1 = matBase[WS_ELEMS];
            auto bias0 = biasBase, bias1 = biasBase[16U];
            // 前 7 个全零分形初始化：先只清 mat0 以尽早解锁 AIC ci=0，mat1 延后至 ci==0 写完后清零
            Duplicate(mat0, static_cast<half>(0), 7U * 256U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(f16Tmp, u8Tmp, RoundMode::CAST_NONE, UNIQ_ELEMS);
            PipeBarrier<PIPE_V>();
            Cast(idxI32, f16Tmp, RoundMode::CAST_RINT, UNIQ_ELEMS);
            auto idxU32 = idxI32.template ReinterpretCast<uint32_t>();
            PipeBarrier<PIPE_V>();
            if (hasBias)
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            for (int32_t ci = 0; ci < numChI32; ++ci) {
                const uint8_t sl = static_cast<uint8_t>(ci & 1);
                auto matCur = sl ? mat1 : mat0;
                auto biasCur = sl ? bias1 : bias0;
                const float bv = hasBias ? bUb.GetValue(static_cast<uint32_t>(ci)) : 0.0f;
                DW_WAIT_EV2(HardEvent::MTE3_V, sl != 0U, EVENT_ID0, EVENT_ID1);
                Gather(matCur[7U * 256U], wRaw[static_cast<uint32_t>(ci) * W_STRIDE], idxU32, 0U, UNIQ_ELEMS);
                if (hasBias)
                    Duplicate(biasCur, bv, 16U);
                DW_SET_EV2(HardEvent::V_MTE3, sl != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::V_MTE3, sl != 0U, EVENT_ID0, EVENT_ID1);
                DataCopy(wsW[static_cast<uint64_t>(ci) * static_cast<uint64_t>(WS_ELEMS)], matCur,
                         DataCopyParams{1U, WS_BLKS, 0U, 0U});
                if (hasBias)
                    DataCopy(wsBias[static_cast<uint64_t>(ci) * 16ULL], biasCur, DataCopyParams{1U, 2U, 0U, 0U});
                DW_SET_EV2(HardEvent::MTE3_V, sl != 0U, EVENT_ID0, EVENT_ID1);
                if (ci < 6)
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(static_cast<uint16_t>(ci));
                else if (ci == numChI32 - 1)
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE3>(6);
                if (ci == 0 && numChI32 > 1)
                    Duplicate(mat1, static_cast<half>(0), 7U * 256U);
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    __aicore__ inline void Run1To1(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                   const DepthwiseConv2DTilingData* data)
    {
        const DepthwiseConv2DTilingData d = *data;
        const uint32_t blkNumU32 = static_cast<uint32_t>(GetBlockNum());
        const uint32_t aicBlkU32 = static_cast<uint32_t>(GetBlockIdx());
        if (aicBlkU32 >= blkNumU32)
            return;
        LeanCfg cfg{};
        cfg.stagedX = false;
        cfg.offloadY = false;
        cfg.batchChunk = d.layoutWidth;
        cfg.bWave = d.layoutHeight;
        cfg.rgChunk = 1;
        cfg.wC1 = (d.w + 15) >> 4;
        cfg.owC1 = (d.ow + 15) >> 4;
        cfg.relMin = FloorDiv16(-d.pad);
        cfg.relMax = FloorDiv16(15 * d.stride + (d.kw - 1) - d.pad);
        cfg.numSlots = cfg.relMax - cfg.relMin + 1;
        cfg.wMatFrac =
            (d.layoutMode == DwLayout::kFoldTwo)
                ? 32
                : ((d.layoutMode == DwLayout::kFoldStrideTwo)
                       ? ((d.w >> 2) * cfg.owC1)
                       : ((d.layoutMode == DwLayout::kFoldTo112) ? ((d.w == 28) ? ((d.kh == 3) ? 29 : 45) : 23)
                                                                 : (cfg.numSlots * d.kh)));
        cfg.wMatElems = static_cast<uint64_t>(cfg.wMatFrac) * 256ULL;
        cfg.wMatBytes = cfg.wMatElems * 2ULL;
        int64_t maxChCore = 0;
        if (d.layoutWidth == d.n && d.tileRows >= d.oh) {
            const uint32_t cU32 = static_cast<uint32_t>(d.c);
            const uint32_t base = cU32 / blkNumU32;
            const uint32_t extra = cU32 - base * blkNumU32;
            const uint32_t first = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
            const uint32_t last = (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
            if (first >= last)
                return;
            cfg.cFirst = static_cast<int64_t>(first);
            cfg.numChCore = static_cast<int64_t>(last - first);
            cfg.firstSubStart = 0;
            cfg.lastSubEnd = 1;
            cfg.batchGroups = 1;
            cfg.rowGroups = 1;
            cfg.rgGroups = 1;
            cfg.subPerCh = 1;
            maxChCore = static_cast<int64_t>(base + (extra > 0U ? 1U : 0U));
            cfg.totalWaves =
                static_cast<uint64_t>(cfg.numChCore) *
                static_cast<uint64_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(cfg.bWave));
        } else {
            const uint32_t rgcU32 = static_cast<uint32_t>(d.tilesPerRow);
            const uint32_t rgU32 = (static_cast<uint32_t>(d.oh) + static_cast<uint32_t>(d.tileRows) - 1U) /
                                   static_cast<uint32_t>(d.tileRows);
            const uint32_t rggU32 = (rgU32 + rgcU32 - 1U) / rgcU32;
            const uint32_t bgU32 = static_cast<uint32_t>(d.n) / static_cast<uint32_t>(cfg.batchChunk);
            const uint32_t spcU32 = bgU32 * rggU32;
            cfg.rgChunk = static_cast<int64_t>(rgcU32);
            cfg.rowGroups = static_cast<int64_t>(rgU32);
            cfg.rgGroups = static_cast<int64_t>(rggU32);
            cfg.batchGroups = static_cast<int64_t>(bgU32);
            cfg.subPerCh = static_cast<int64_t>(spcU32);
            const uint64_t totalTasks = static_cast<uint64_t>(d.c) * static_cast<uint64_t>(spcU32);
            if (totalTasks == 0ULL)
                return;
            uint64_t firstTask = 0ULL, lastTask = 0ULL;
            if (totalTasks <= DwBits::kLowWordMask) {
                const uint32_t ttU32 = static_cast<uint32_t>(totalTasks);
                const uint32_t base = ttU32 / blkNumU32;
                const uint32_t extra = ttU32 - base * blkNumU32;
                const uint32_t fU32 = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
                const uint32_t lU32 = (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
                if (fU32 >= lU32)
                    return;
                firstTask = static_cast<uint64_t>(fU32);
                lastTask = static_cast<uint64_t>(lU32);
                const uint32_t cfU32 = fU32 / spcU32;
                const uint32_t clU32 = (lU32 - 1U) / spcU32;
                cfg.cFirst = static_cast<int64_t>(cfU32);
                cfg.numChCore = static_cast<int64_t>(clU32 - cfU32 + 1U);
                cfg.firstSubStart = static_cast<int64_t>(fU32 - cfU32 * spcU32);
                cfg.lastSubEnd = static_cast<int64_t>(lU32 - clU32 * spcU32);
                const uint32_t maxT = base + (extra > 0U ? 1U : 0U);
                maxChCore = (spcU32 == 1U) ? static_cast<int64_t>(maxT)
                                           : static_cast<int64_t>(1U + (maxT - 1U + spcU32 - 1U) / spcU32);
            } else {
                const uint64_t blkNum = static_cast<uint64_t>(blkNumU32);
                const uint64_t aicBlk = static_cast<uint64_t>(aicBlkU32);
                const uint64_t base = totalTasks / blkNum, extra = totalTasks % blkNum;
                firstTask = aicBlk * base + (aicBlk < extra ? aicBlk : extra);
                lastTask = (aicBlk + 1ULL) * base + ((aicBlk + 1ULL) < extra ? (aicBlk + 1ULL) : extra);
                if (firstTask >= lastTask)
                    return;
                cfg.cFirst = static_cast<int64_t>(firstTask / static_cast<uint64_t>(cfg.subPerCh));
                const int64_t cLast = static_cast<int64_t>((lastTask - 1ULL) / static_cast<uint64_t>(cfg.subPerCh));
                cfg.numChCore = cLast - cfg.cFirst + 1;
                cfg.firstSubStart = static_cast<int64_t>(firstTask - static_cast<uint64_t>(cfg.cFirst) *
                                                                         static_cast<uint64_t>(cfg.subPerCh));
                cfg.lastSubEnd =
                    static_cast<int64_t>(lastTask - static_cast<uint64_t>(cLast) * static_cast<uint64_t>(cfg.subPerCh));
                const int64_t maxTasks = static_cast<int64_t>((totalTasks + blkNum - 1ULL) / blkNum);
                maxChCore = (cfg.subPerCh == 1) ? maxTasks : (1 + (maxTasks - 1 + cfg.subPerCh - 1) / cfg.subPerCh);
            }
            const uint32_t bwPerBg = static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(cfg.bWave);
            if (cfg.rowGroups == 1) {
                cfg.totalWaves = (lastTask - firstTask) * static_cast<uint64_t>(bwPerBg);
            } else {
                uint64_t totalRgCount = 0ULL;
                const int64_t lastRggRg = cfg.rowGroups - (cfg.rgGroups - 1) * cfg.rgChunk;
                for (uint64_t tk = firstTask; tk < lastTask; ++tk) {
                    const uint32_t subT = (tk <= DwBits::kLowWordMask)
                                              ? (static_cast<uint32_t>(tk) % spcU32)
                                              : static_cast<uint32_t>(tk % static_cast<uint64_t>(cfg.subPerCh));
                    const uint32_t rggT = subT % rggU32;
                    totalRgCount += static_cast<uint64_t>(
                        (static_cast<int64_t>(rggT) == cfg.rgGroups - 1) ? lastRggRg : cfg.rgChunk);
                }
                cfg.totalWaves = totalRgCount * static_cast<uint64_t>(bwPerBg);
            }
        }
        const uint64_t biasZoneBytes = (((static_cast<uint64_t>(maxChCore) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
        const uint64_t wZoneBytes = (((static_cast<uint64_t>(maxChCore) * cfg.wMatBytes) + 511ULL) / 512ULL) * 512ULL;
        const uint64_t perBlkBytes = biasZoneBytes + wZoneBytes;
        GM_ADDR userWs = GetUserWorkspace(workspace);
        if (userWs == nullptr)
            return;
        __gm__ uint8_t* wsBlkRaw =
            reinterpret_cast<__gm__ uint8_t*>(userWs) + static_cast<uint64_t>(aicBlkU32) * perBlkBytes;
        GlobalTensor<float> wsBias;
        GlobalTensor<half> wsW, wsY0, wsY1;
        wsBias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBlkRaw));
        wsW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsBlkRaw + biasZoneBytes));
        if (d.layoutMode == DwLayout::kFoldTo112) {
            const int32_t rfBWave = static_cast<int32_t>(d.layoutHeight);
            if (d.w == 28 && d.kh == 3) {
                if ASCEND_IS_AIV
                    RunAivRowFold112<0>(d, cfg, w, b, wsW, wsBias);
                if ASCEND_IS_AIC
                    RunAicRowFold112<0>(d, cfg, x, y, wsW, wsBias, rfBWave);
            } else if (d.w == 28) {
                if ASCEND_IS_AIV
                    RunAivRowFold112<1>(d, cfg, w, b, wsW, wsBias);
                if ASCEND_IS_AIC
                    RunAicRowFold112<1>(d, cfg, x, y, wsW, wsBias, rfBWave);
            } else {
                if ASCEND_IS_AIV
                    RunAivRowFold112<2>(d, cfg, w, b, wsW, wsBias);
                if ASCEND_IS_AIC
                    RunAicRowFold112<2>(d, cfg, x, y, wsW, wsBias, rfBWave);
            }
            return;
        }
        if (d.layoutMode == DwLayout::kFoldStrideTwo) {
            const int32_t rfBWave = static_cast<int32_t>(d.layoutHeight);
            if ASCEND_IS_AIV
                RunAivRowFold2S2(d, cfg, w, b, wsW, wsBias);
            if ASCEND_IS_AIC
                RunAicRowFold2S2(d, cfg, x, y, wsW, wsBias, rfBWave);
            return;
        }
        if (d.layoutMode == DwLayout::kFoldTwo) {
            const int32_t rfBWave = static_cast<int32_t>(d.layoutHeight);
            if ASCEND_IS_AIV {
                RunAivRowFold2(d, cfg, x, w, b, y, wsW, wsBias);
            }
            if ASCEND_IS_AIC {
                const int64_t rfH2 = d.h >> 1;
                const int64_t rfOhPad2 = ((rfH2 + 15) / 16) * 16;
                const bool fastRf2W56 =
                    (d.w == 56 && rfBWave == 2 && ((cfg.batchChunk & 1) == 0) && cfg.batchChunk >= 2 &&
                     (10ULL * 2ULL * static_cast<uint64_t>(rfOhPad2) * 48ULL * 2ULL <= 65536ULL) &&
                     (2ULL * 60ULL * 256ULL * 2ULL <= DecodeL0bBytes(d.tileWidth)));
                if (fastRf2W56) {
                    if (d.hasBias != 0)
                        RunAicRowFold2W56<true>(d, cfg, x, y, wsW, wsBias);
                    else
                        RunAicRowFold2W56<false>(d, cfg, x, y, wsW, wsBias);
                } else {
                    RunAicRowFold2(d, cfg, x, y, wsW, wsBias, rfBWave);
                }
            }
            return;
        }
        const bool sym3 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 3 && d.kw == 3 &&
                           d.pad == 1 && cfg.numSlots == 3);
        const bool sym5 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 5 && d.kw == 5 &&
                           d.pad == 2 && cfg.numSlots == 3);
        const bool sym7 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 7 && d.kw == 7 &&
                           d.pad == 3 && cfg.numSlots == 3);
        const int32_t chMergeG =
            (d.layoutMode != DwLayout::kCubeSplit)
                ? (sym3 ? ComputeChMergeMaxG<3>(d, cfg)
                        : (sym5 ? ComputeChMergeMaxG<5>(d, cfg) : (sym7 ? ComputeChMergeMaxG<7>(d, cfg) : 0)))
                : 0;
        const bool chMergeOneWave = (chMergeG >= 2) && (cfg.numChCore <= 4);
        const bool chMergeSplitW2 = (chMergeG >= 2) && (!chMergeOneWave) && (cfg.numChCore > 8);
        const int32_t chMergePad0G =
            (!sym3 && !sym5 && !sym7 && d.layoutMode != DwLayout::kCubeSplit) ? ComputeChMergePad0MaxG(d, cfg) : 0;
        if ASCEND_IS_AIV {
            if (sym3)
                RunAivSym1To1<3>(d, cfg, x, w, b, y, wsW, wsBias, chMergeOneWave, chMergeSplitW2);
            else if (sym5)
                RunAivSym1To1<5>(d, cfg, x, w, b, y, wsW, wsBias, chMergeOneWave, chMergeSplitW2);
            else if (sym7)
                RunAivSym1To1<7>(d, cfg, x, w, b, y, wsW, wsBias, chMergeOneWave, chMergeSplitW2);
            else
                RunAivGen1To1(d, cfg, x, w, b, y, wsW, wsBias);
            return;
        }
        if ASCEND_IS_AIC {
            if (chMergeG >= 2) {
                const bool fastW4Bg1 =
                    (cfg.batchGroups == 1 && cfg.firstSubStart == 0 && cfg.lastSubEnd == 1 && cfg.wC1 == 4 &&
                     ((d.h & 15) == 0) && ((d.w & 15) == 0) && d.n >= 2 &&
                     static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.c) * static_cast<uint64_t>(d.h * d.w) * 4ULL <
                         96ULL * 1024ULL * 1024ULL);
                const bool fastW4K3 =
                    fastW4Bg1 && sym3 &&
                    (3ULL * static_cast<uint64_t>(chMergeG) * static_cast<uint64_t>(d.h) * 48ULL * 2ULL <=
                     DwLimit::kL0aTripleBudgetBytes);
                const bool fastW4K5 =
                    fastW4Bg1 && sym5 &&
                    (3ULL * static_cast<uint64_t>(chMergeG) * static_cast<uint64_t>(d.h) * 80ULL * 2ULL <=
                     DwLimit::kL0aTripleBudgetBytes);
                if (fastW4K3) {
                    RunAicChMergeW4Bg1<-1, 3>(d, cfg, x, y, wsW, wsBias, chMergeG, chMergeOneWave, chMergeSplitW2);
                } else if (fastW4K5) {
                    RunAicChMergeW4Bg1<-1, 5>(d, cfg, x, y, wsW, wsBias, chMergeG, chMergeOneWave, chMergeSplitW2);
                } else if (sym3) {
                    RunAicChMerge<-1, 3>(d, cfg, x, y, wsW, wsBias, chMergeG, chMergeOneWave, chMergeSplitW2);
                } else if (sym5) {
                    RunAicChMerge<-1, 5>(d, cfg, x, y, wsW, wsBias, chMergeG, chMergeOneWave, chMergeSplitW2);
                } else {
                    RunAicChMerge<-1, 7>(d, cfg, x, y, wsW, wsBias, chMergeG, chMergeOneWave, chMergeSplitW2);
                }
            } else if (chMergePad0G >= 2) {
                RunAicChMergePad0(d, cfg, x, y, wsW, wsBias, chMergePad0G);
            } else if (d.layoutMode == DwLayout::kCubeSplit) {
                RunAicMultiRgSplit(d, cfg, x, y, wsW, wsBias);
            } else if (cfg.rowGroups == 1 && (cfg.wC1 >= 2 || (!sym3 && !sym5 && !sym7))) {
                if (sym3 || sym5 || sym7)
                    RunAicRg1<true>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
                else
                    RunAicRg1<false>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
            } else {
                if (sym3 || sym5 || sym7)
                    RunAicMultiRg<true>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
                else
                    RunAicMultiRg<false>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
            }
        }
    }

    // 纯 AIC_ONLY L1 偏置直填辅助：InitConstValue 运行在 PIPE_MTE2，与相邻 DataCopy(wsW->l1W) 共用同一 MTE2_MTE1 事件同步
    __aicore__ static inline void FillL1BiasRange(const LocalTensor<float>& l1BDst, GM_ADDR bAddr, int64_t chStart,
                                                  int32_t count)
    {
        GlobalTensor<float> bGm;
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bAddr));
        for (int32_t i = 0; i < count; ++i) {
            InitConstValue(l1BDst[static_cast<uint32_t>(i) * 16U],
                           InitConstValueParams<float>{1U, 2U, 0U, bGm.GetValue(chStart + static_cast<int64_t>(i))});
        }
    }

    // 通用 L0B 权重装载器：兼容 AIV [slot][kh] (srcStride=1) 与 AIC_ONLY [kh][slot] (srcStride=numSlots)
    __aicore__ static inline void LoadGenL0B(const LocalTensor<half>& l0bSlot, const LocalTensor<half>& l1WSlot,
                                             const LoadData2DParams& l2p, int32_t kh, int32_t numSlots, bool khMajor)
    {
        if (!khMajor) {
            LoadData(l0bSlot, l1WSlot, l2p);
            return;
        }
        LoadData2DParams lp{};
        lp.repeatTimes = static_cast<uint8_t>(kh);
        lp.srcStride = static_cast<uint16_t>(numSlots);
        lp.dstGap = 0;
        for (uint32_t sl = 0U; sl < static_cast<uint32_t>(numSlots); ++sl) {
            lp.startIndex = static_cast<uint16_t>(sl);
            LoadData(l0bSlot[sl * static_cast<uint32_t>(kh) * 256U], l1WSlot, lp);
        }
    }

    // 纯 AIC_ONLY 硬件 Mmad Toeplitz 权重合成器：
    // - 零 AIV、零 CrossCoreSync、零 dcci、零非对齐 Nd2Nz：通过 .rodata G_ECOL_10 + G_BASIS_S1/S2 两级 Mmad 批量生成 [ci][kh][slot][256] 写至 wsW
    // - InitConstValue 写 L1 运行在 PIPE_MTE2，强制以 MTE2_MTE1 同步保护后续 PIPE_MTE1 LoadData RAW 冒险
    __aicore__ __attribute__((noinline)) void
    SynthWeightsAicOnly(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg, GM_ADDR w, GlobalTensor<half>& wsW)
    {
        if ASCEND_IS_AIC {
            InitSocState();
            const uint32_t K = static_cast<uint32_t>(d.kh);
            const uint32_t taps = K * K;
            const uint32_t kVal = K * 16U;
            const uint32_t numSlots = static_cast<uint32_t>(cfg.numSlots);
            const uint32_t nOut = numSlots * 256U;
            const uint32_t sh = static_cast<uint32_t>(3 - d.pad);
            const uint32_t basisStartSlot = static_cast<uint32_t>(cfg.relMin + 1);
            const uint32_t numCh = static_cast<uint32_t>(cfg.numChCore);
            const uint32_t chBatch = 32U / K;
            GlobalTensor<half> wGm, ecolGm, basisGm;
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
            ecolGm.SetGlobalBuffer(const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(DW2D_G_ECOL_10.data)));
            if (d.stride == 1) {
                basisGm.SetGlobalBuffer(
                    const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(DW2D_G_BASIS_S1.data)));
            } else {
                basisGm.SetGlobalBuffer(
                    const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(DW2D_G_BASIS_S2.data)));
            }
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0a;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0b;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0c;
            auto l1Basis = l1.Alloc<TPosition::B1, half>(numSlots * 16U * 256U);
            auto l1Ecol = l1.Alloc<TPosition::B1, half>(K * 256U);
            auto l1Wcol = l1.Alloc<TPosition::A1, half>(2U * K * 256U);
            auto l1Wpacked = l1.Alloc<TPosition::A1, half>(32U * 16U);
            auto l0a0 = l0a.Alloc<TPosition::A2, half>(2U * K * 256U);
            auto l0a1 = l0a.Alloc<TPosition::A2, half>(2U * 256U);
            auto l0b0 = l0b.Alloc<TPosition::B2, half>(K * 256U);
            auto l0b1 = l0b.Alloc<TPosition::B2, half>(numSlots * 16U * 256U);
            auto l0cAll = l0c.Alloc<TPosition::CO1, float>(32768U);
            __ca__ half* const l0a0Ptr = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0a1Ptr = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __cb__ half* const l0b0Ptr = reinterpret_cast<__cb__ half*>(l0b0.GetPhyAddr());
            __cb__ half* const l0b1Ptr = reinterpret_cast<__cb__ half*>(l0b1.GetPhyAddr());
            __cc__ float* const l0cPtr = reinterpret_cast<__cc__ float*>(l0cAll.GetPhyAddr());
            DataCopy(l1Ecol, ecolGm[sh * 256U], K * 256U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            DataCopy(l1Basis, basisGm[basisStartSlot * 4096U], numSlots * 4096U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            for (uint32_t cb = 0U; cb < numCh; cb += chBatch) {
                const uint32_t curCh = (numCh - cb < chBatch) ? (numCh - cb) : chBatch;
                const uint32_t mRaw = curCh * K;
                const uint32_t mPad = ((mRaw + 15U) / 16U) * 16U;
                const uint32_t mBlk = mPad >> 4;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); // WAR: 确保上批 LoadData 读完 l1Wcol
                for (uint32_t ci = 0U; ci < curCh; ++ci) {
                    const uint64_t wChOff = static_cast<uint64_t>(cfg.cFirst + static_cast<int64_t>(cb + ci)) * taps;
                    for (uint32_t kh = 0U; kh < K; ++kh) {
                        const uint32_t m = ci * K + kh;
                        for (uint32_t kw = 0U; kw < K; ++kw) {
                            const half wv = wGm.GetValue(wChOff + kh * K + kw);
                            InitConstValue(l1Wcol[(kw * mPad + m) * 16U], InitConstValueParams<half>{1U, 1U, 0U, wv});
                        }
                    }
                }
                if (mRaw < mPad) {
                    const uint16_t tailRows = static_cast<uint16_t>(mPad - mRaw);
                    for (uint32_t kw = 0U; kw < K; ++kw) {
                        InitConstValue(l1Wcol[(kw * mPad + mRaw) * 16U],
                                       InitConstValueParams<half>{1U, tailRows, 0U, static_cast<half>(0)});
                    }
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); // RAW: InitConstValue(PIPE_MTE2) -> LoadData(PIPE_MTE1)
                if (cb == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    LoadData(l0b0, l1Ecol, LoadData2DParams{0U, static_cast<uint8_t>(K), 1U, 0U, 0U, false, 0U});
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    LoadData(l0b1, l1Basis,
                             LoadData2DParams{0U, static_cast<uint8_t>(numSlots * 16U), 1U, 0U, 0U, false, 0U});
                }
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                for (uint32_t mb = 0U; mb < mBlk; ++mb) {
                    LoadData(
                        l0a0[mb * K * 256U], l1Wcol[mb * 256U],
                        LoadData2DParams{0U, static_cast<uint8_t>(K), static_cast<uint16_t>(mBlk), 0U, 0U, false, 0U});
                }
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0); // WAR: 确保上批 Fixpipe(wsW) 读完 l0cAll
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                mad(l0cPtr, l0a0Ptr, l0b0Ptr, static_cast<uint16_t>(mPad), static_cast<uint16_t>(kVal), uint16_t(16), 0,
                    false, false, true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                FixpipeParamsV220 fpPack{};
                fpPack.mSize = static_cast<uint16_t>(mPad);
                fpPack.nSize = 16;
                fpPack.srcStride = static_cast<uint16_t>(mPad);
                fpPack.dstStride = static_cast<uint16_t>(mPad);
                fpPack.ndNum = 1;
                fpPack.quantPre = QuantMode_t::F322F16;
                Fixpipe<half, float, CFG_NZ>(l1Wpacked, l0cAll, fpPack);
                SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1); // WAR: 确保 Fixpipe(L0C->L1) 读完 l0cAll 后再发射 Mmad2
                WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                LoadData(l0a1, l1Wpacked, LoadData2DParams{0U, static_cast<uint8_t>(mBlk), 1U, 0U, 0U, false, 0U});
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                mad(l0cPtr, l0a1Ptr, l0b1Ptr, static_cast<uint16_t>(mPad), uint16_t(16), static_cast<uint16_t>(nOut), 0,
                    false, false, true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                FixpipeParamsV220 fpW{};
                fpW.mSize = static_cast<uint16_t>(mRaw);
                fpW.nSize = static_cast<uint16_t>(nOut);
                fpW.srcStride = static_cast<uint16_t>(mPad);
                fpW.dstStride = nOut;
                fpW.ndNum = 1;
                fpW.quantPre = QuantMode_t::F322F16;
                Fixpipe<half, float, CFG_ROW_MAJOR>(wsW[static_cast<uint64_t>(cb) * cfg.wMatElems], l0cAll, fpW);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>(); // RAW/WAR: 确保 wsW 落 L2 且全部暂存缓冲静默后再进入主卷积核
        }
    }

    // 超紧凑融合 AIC_ONLY 对称快核（<4 KiB .text 常驻 16 KiB AIC I-Cache，Wave-0 Nd2Nz(X) 与硬件 Mmad 权重合成 重叠，零 PIPE_ALL）：
    __aicore__ __attribute__((noinline)) void RunAicOnlyCompactSym(const DepthwiseConv2DTilingData& d,
                                                                   const LeanCfg& cfg, GM_ADDR x, GM_ADDR w, GM_ADDR b,
                                                                   GM_ADDR y, GlobalTensor<half>& wsW)
    {
        if ASCEND_IS_AIC {
            InitSocState();
            const uint32_t K = static_cast<uint32_t>(d.kh);
            const uint32_t P = K >> 1;
            const uint32_t taps = K * K;
            const uint32_t kVal = K * 16U;
            const uint32_t sh = 3U - P;
            const uint32_t numCh = static_cast<uint32_t>(cfg.numChCore);
            const uint32_t mRaw = numCh * K;
            const uint32_t mPad = ((mRaw + 15U) / 16U) * 16U;
            const uint32_t mBlk = mPad >> 4;
            const uint32_t wC1 = static_cast<uint32_t>(cfg.wC1);
            const uint32_t H = static_cast<uint32_t>(d.h);
            const uint32_t W = static_cast<uint32_t>(d.w);
            const uint32_t hPad = ((H + 15U) / 16U) * 16U;
            const uint32_t bWave = static_cast<uint32_t>(cfg.bWave);
            const uint32_t mWave = bWave * hPad;
            const uint32_t mTotal16 = mWave * 16U;
            const uint64_t plane = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
            const uint64_t batchStep = static_cast<uint64_t>(d.c) * plane;
            const uint64_t l1BatchStep = static_cast<uint64_t>(H) * 16ULL;
            const uint64_t l1KbStep = static_cast<uint64_t>(bWave * H) * 16ULL;
            const uint32_t l1InSlotE = ((bWave * H * W + 255U) / 256U) * 256U;
            const uint32_t l0cSlotE = mWave * W;
            const bool hasBias = (d.hasBias != 0);
            GlobalTensor<half> xGm, wGm, yGm, ecolGm, basisGm;
            GlobalTensor<float> bGm;
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
            if (d.streamCubeInput != 0U) {
                xGm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            ecolGm.SetGlobalBuffer(const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(DW2D_G_ECOL_10.data)));
            basisGm.SetGlobalBuffer(
                const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(DW2D_G_BASIS_S1.data)));
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0a;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0b;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0c;
            auto l1Basis = l1.Alloc<TPosition::B1, half>(48U * 256U);
            auto l1Ecol = l1.Alloc<TPosition::B1, half>(K * 256U);
            auto l1Wcol = l1.Alloc<TPosition::A1, half>(2U * K * 256U);
            auto l1Wpacked = l1.Alloc<TPosition::A1, half>(32U * 16U);
            auto l1Bias = l1.Alloc<TPosition::B1, float>(numCh * 16U + 16U);
            auto l1W = l1.Alloc<TPosition::B1, half>(numCh * K * 768U);
            auto l1In0 = l1.Alloc<TPosition::A1, half>(l1InSlotE);
            auto l1In1 = l1.Alloc<TPosition::A1, half>(l1InSlotE);
            auto l0a0 = l0a.Alloc<TPosition::A2, half>(16384U);
            auto l0a1 = l0a.Alloc<TPosition::A2, half>(16384U);
            auto l0b0 = l0b.Alloc<TPosition::B2, half>(16384U);
            auto l0b1 = l0b.Alloc<TPosition::B2, half>(16384U);
            auto l0cAll = l0c.Alloc<TPosition::CO1, float>(32768U);
            auto l0c0 = l0cAll;
            auto l0c1 = l0cAll[l0cSlotE];
            LocalTensor<float> bt0, bt1;
            uint64_t btAddr0 = 0ULL, btAddr1 = 0ULL;
            if (hasBias) {
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                auto btBase = btAlloc.Alloc<TPosition::C2, float>(128U);
                bt0 = btBase;
                bt1 = btBase[64U];
                btAddr0 = static_cast<uint64_t>(bt0.GetPhyAddr());
                btAddr1 = static_cast<uint64_t>(bt1.GetPhyAddr());
            }
            // Cycle 0: 同步并发发射 .rodata 常量表 + Wave-0 输入 X，全段隐藏于后续权重合成期内
            DataCopy(l1Ecol, ecolGm[sh * 256U], K * 256U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            DataCopy(l1Basis, basisGm, 48U * 256U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            Nd2NzParams np{};
            np.ndNum = 1;
            np.nValue = static_cast<uint16_t>(H);
            np.dValue = static_cast<uint16_t>(W);
            np.srcDValue = static_cast<uint16_t>(W);
            np.dstNzC0Stride = static_cast<uint16_t>(bWave * H);
            np.dstNzNStride = 1;
            {
                const uint64_t nb0 = static_cast<uint64_t>(cfg.firstSubStart * cfg.batchChunk);
                const uint64_t xBase0 = (nb0 * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cfg.cFirst)) * plane;
                for (uint32_t bi = 0U; bi < bWave; ++bi) {
                    DataCopy(l1In0[static_cast<uint64_t>(bi) * l1BatchStep],
                             xGm[xBase0 + static_cast<uint64_t>(bi) * batchStep], np);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            }
            for (uint32_t ci = 0U; ci < numCh; ++ci) {
                const uint64_t ch = static_cast<uint64_t>(cfg.cFirst) + ci;
                if (hasBias)
                    InitConstValue(l1Bias[ci * 16U], InitConstValueParams<float>{1U, 2U, 0U, bGm.GetValue(ch)});
                const uint64_t wOff = ch * taps;
                for (uint32_t kh = 0U; kh < K; ++kh) {
                    const uint32_t m = ci * K + kh;
                    for (uint32_t kw = 0U; kw < K; ++kw) {
                        InitConstValue(l1Wcol[(kw * mPad + m) * 16U],
                                       InitConstValueParams<half>{1U, 1U, 0U, wGm.GetValue(wOff + kh * K + kw)});
                    }
                }
            }
            if (mRaw < mPad) {
                const uint16_t tr = static_cast<uint16_t>(mPad - mRaw);
                for (uint32_t kw = 0U; kw < K; ++kw) {
                    InitConstValue(l1Wcol[(kw * mPad + mRaw) * 16U],
                                   InitConstValueParams<half>{1U, tr, 0U, static_cast<half>(0)});
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); // RAW: InitConstValue(PIPE_MTE2) -> LoadData(PIPE_MTE1)
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadData(l0b0, l1Ecol, LoadData2DParams{0U, static_cast<uint8_t>(K), 1U, 0U, 0U, false, 0U});
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            LoadData(l0b1, l1Basis, LoadData2DParams{0U, 48U, 1U, 0U, 0U, false, 0U});
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            for (uint32_t mb = 0U; mb < mBlk; ++mb) {
                LoadData(l0a0[mb * K * 256U], l1Wcol[mb * 256U],
                         LoadData2DParams{0U, static_cast<uint8_t>(K), static_cast<uint16_t>(mBlk), 0U, 0U, false, 0U});
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            __ca__ half* const a0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const a1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __cc__ float* const cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            mad(cPtr0, a0, reinterpret_cast<__cb__ half*>(l0b0.GetPhyAddr()), static_cast<uint16_t>(mPad),
                static_cast<uint16_t>(kVal), uint16_t(16), 0, false, false, true);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            FixpipeParamsV220 fpPack{};
            fpPack.mSize = static_cast<uint16_t>(mPad);
            fpPack.nSize = 16;
            fpPack.srcStride = static_cast<uint16_t>(mPad);
            fpPack.dstStride = static_cast<uint16_t>(mPad);
            fpPack.ndNum = 1;
            fpPack.quantPre = QuantMode_t::F322F16;
            Fixpipe<half, float, CFG_NZ>(l1Wpacked, l0cAll, fpPack);
            SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
            LoadData(l0a1, l1Wpacked, LoadData2DParams{0U, static_cast<uint8_t>(mBlk), 1U, 0U, 0U, false, 0U});
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            mad(cPtr0, a1, reinterpret_cast<__cb__ half*>(l0b1.GetPhyAddr()), static_cast<uint16_t>(mPad), uint16_t(16),
                uint16_t(768), 0, false, false, true);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_FIX>(EVENT_ID1);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
            FixpipeParamsV220 fpW{};
            fpW.mSize = static_cast<uint16_t>(mRaw);
            fpW.nSize = 768;
            fpW.srcStride = static_cast<uint16_t>(mPad);
            fpW.dstStride = 768;
            fpW.ndNum = 1;
            fpW.quantPre = QuantMode_t::F322F16;
            Fixpipe<half, float, CFG_ROW_MAJOR>(wsW, l0cAll, fpW);
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            DataCopy(l1W, wsW, mRaw * 768U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = static_cast<uint16_t>(bWave);
            l3p.l1W = static_cast<uint16_t>(H);
            l3p.channelSize = 16;
            l3p.kExtension = static_cast<uint16_t>(kVal);
            l3p.mExtension = static_cast<uint16_t>(mWave);
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = static_cast<uint8_t>(K);
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = static_cast<uint8_t>(P);
            l3p.padList[1] = static_cast<uint8_t>(P + (hPad - H));
            bool firstL3 = true;
            bool preloadedA0 = false;
            if (wC1 == 4U) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                LoadData(l0a0, l1In0, l3p);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                firstL3 = false;
                preloadedA0 = true;
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            const bool fusedFixNd = (bWave > 1U && batchStep <= DwLimit::kMaxWideField16);
            FixpipeParamsV220 fpY{};
            fpY.mSize = static_cast<uint16_t>(H);
            fpY.nSize = static_cast<uint16_t>(W);
            fpY.srcStride = static_cast<uint16_t>(mWave);
            fpY.dstStride = W;
            fpY.ndNum = fusedFixNd ? static_cast<uint16_t>(bWave) : 1;
            fpY.srcNdStride = fusedFixNd ? static_cast<uint16_t>(hPad >> 4) : 0;
            fpY.dstNdStride = fusedFixNd ? static_cast<uint16_t>(batchStep) : 0;
            fpY.quantPre = QuantMode_t::F322F16;
            LoadData2DParams l2pDummy{};
            const int64_t bWavesPerBg = static_cast<int64_t>(static_cast<uint32_t>(cfg.batchChunk) / bWave);
            int64_t ci = 0, bg = cfg.firstSubStart, bgEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : cfg.batchGroups,
                    wb = 0;
            int64_t loadedCi = -1;
            uint8_t bSlot = 1U;
            uint64_t gWave = 0ULL;
            const uint16_t mU16 = static_cast<uint16_t>(mWave);
            const uint16_t kU16 = static_cast<uint16_t>(kVal);
            const uint32_t l0cBStep = hPad * 16U;
            while (ci < cfg.numChCore) {
                const uint8_t s = static_cast<uint8_t>(gWave & 1ULL);
                const uint8_t ns = s ^ 1U;
                int64_t nCi = ci, nBg = bg, nBgEnd = bgEnd, nWb = wb + 1;
                if (nWb == bWavesPerBg) {
                    nWb = 0;
                    ++nBg;
                    if (nBg == nBgEnd) {
                        ++nCi;
                        nBg = 0;
                        nBgEnd = (nCi == cfg.numChCore - 1) ? cfg.lastSubEnd : cfg.batchGroups;
                    }
                }
                const bool hasNext = (nCi < cfg.numChCore);
                const bool chChanging = (!hasNext || nCi != ci);
                if (hasNext) {
                    auto l1Nxt = ns ? l1In1 : l1In0;
                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, ns != 0U, EVENT_ID0, EVENT_ID1);
                    const uint64_t nNb =
                        static_cast<uint64_t>(nBg * cfg.batchChunk + nWb * static_cast<int64_t>(bWave));
                    const uint64_t xBaseN =
                        (nNb * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cfg.cFirst + nCi)) * plane;
                    for (uint32_t bi = 0U; bi < bWave; ++bi) {
                        DataCopy(l1Nxt[static_cast<uint64_t>(bi) * l1BatchStep],
                                 xGm[xBaseN + static_cast<uint64_t>(bi) * batchStep], np);
                    }
                    DW_SET_EV2(HardEvent::MTE2_MTE1, ns != 0U, EVENT_ID0, EVENT_ID1);
                }
                bool needWaitB = false;
                if (ci != loadedCi) {
                    bSlot ^= 1U;
                    DW_WAIT_EV2(HardEvent::M_MTE1, bSlot != 0U, EVENT_ID3, EVENT_ID4);
                    auto l0bCur = bSlot ? l0b1 : l0b0;
                    auto l1WCh = l1W[static_cast<uint64_t>(ci) * static_cast<uint64_t>(K * 768U)];
                    if (wC1 == 2U)
                        LoadSymW32L0B(static_cast<int32_t>(K), l0bCur, l1WCh, true);
                    else
                        LoadSymL0B(static_cast<int32_t>(K), l0bCur, l1WCh, l2pDummy, true);
                    if (hasBias)
                        LoadSymBias48(bSlot ? bt1 : bt0, l1Bias[static_cast<uint32_t>(ci) * 16U]);
                    DW_SET_EV2(HardEvent::MTE1_M, bSlot != 0U, EVENT_ID3, EVENT_ID4);
                    loadedCi = ci;
                    needWaitB = true;
                }
                auto l1Cur = s ? l1In1 : l1In0;
                auto l0cCur = s ? l0c1 : l0c0;
                __cbuf__ half* const l1Base = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
                __cc__ float* const cPtr = s ? cPtr1 : cPtr0;
                __cb__ half* const l0bPtr = reinterpret_cast<__cb__ half*>((bSlot ? l0b1 : l0b0).GetPhyAddr());
                const uint64_t btAddr = bSlot ? btAddr1 : btAddr0;
                if (!preloadedA0) {
                    if (gWave == 0ULL)
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                    else
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                }
                DW_WAIT_EV2(HardEvent::FIX_M, s != 0U, EVENT_ID0, EVENT_ID1);
                if (wC1 == 2U) {
                    EmitSymW32Mmad<false>(static_cast<int32_t>(K), hasBias, l1Cur, l0a0, l0a1, a0, a1, l0bPtr, cPtr,
                                          btAddr, mU16, l1KbStep, l3p, firstL3, needWaitB, bSlot);
                    firstL3 = false;
                    DW_SET_EV2(HardEvent::MTE1_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
                } else {
                    __cb__ half* const l0bS0 = l0bPtr;
                    __cb__ half* const l0bS1 = l0bPtr + K * 256U;
                    __cb__ half* const l0bS2 = l0bPtr + 2U * K * 256U;
                    __cb__ half* const l0b48 = l0bPtr + 3U * K * 256U;
                    if (!preloadedA0) {
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        Load3dHalfFast(a0, l1Base, kU16, mU16, 1U, static_cast<uint8_t>(K), 1U);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    }
                    preloadedA0 = false;
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    Load3dHalfFast(a1, l1Base + 3ULL * l1KbStep, kU16, mU16, 1U, static_cast<uint8_t>(K), 1U);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, bSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    if (hasBias) {
                        mad(cPtr + 0U * mTotal16, a0, l0bS1, btAddr, mU16, kU16, 16, 0, false, true, false);
                        mad(cPtr + 1U * mTotal16, a0, l0bS0, btAddr, mU16, kU16, 16, 0, false, true, false);
                    } else {
                        mad(cPtr + 0U * mTotal16, a0, l0bS1, mU16, kU16, 16, 0, false, false, true);
                        mad(cPtr + 1U * mTotal16, a0, l0bS0, mU16, kU16, 16, 0, false, false, true);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    Load3dHalfFast(a0, l1Base + 1ULL * l1KbStep, kU16, mU16, 1U, static_cast<uint8_t>(K), 1U);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    if (hasBias) {
                        mad(cPtr + 2U * mTotal16, a1, l0bS2, btAddr, mU16, kU16, 16, 0, false, true, false);
                        mad(cPtr + 3U * mTotal16, a1, l0bS1, btAddr, mU16, kU16, 16, 0, false, true, false);
                    } else {
                        mad(cPtr + 2U * mTotal16, a1, l0bS2, mU16, kU16, 16, 0, false, false, true);
                        mad(cPtr + 3U * mTotal16, a1, l0bS1, mU16, kU16, 16, 0, false, false, true);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    Load3dHalfFast(a1, l1Base + 2ULL * l1KbStep, kU16, mU16, 1U, static_cast<uint8_t>(K), 1U);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    DW_SET_EV2(HardEvent::MTE1_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
                    PipeBarrier<PIPE_M>();
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    mad(cPtr + 0U * mTotal16, a0, l0b48, mU16, kU16, 48, 0, false, false, false);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    PipeBarrier<PIPE_M>();
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    mad(cPtr + 1U * mTotal16, a1, l0b48, mU16, kU16, 48, 0, false, false, false);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                }
                if (chChanging) {
                    DW_SET_EV2(HardEvent::M_MTE1, bSlot != 0U, EVENT_ID3, EVENT_ID4);
                }
                DW_SET_EV2(HardEvent::M_FIX, s != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::M_FIX, s != 0U, EVENT_ID0, EVENT_ID1);
                const uint64_t nbCur = static_cast<uint64_t>(bg * cfg.batchChunk + wb * static_cast<int64_t>(bWave));
                const uint64_t yBase =
                    (nbCur * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cfg.cFirst + ci)) * plane;
                if (fusedFixNd || bWave == 1U) {
                    Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase], l0cCur, fpY);
                } else {
                    for (uint32_t bi = 0U; bi < bWave; ++bi) {
                        Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase + static_cast<uint64_t>(bi) * batchStep],
                                                            l0cCur[bi * l0cBStep], fpY);
                    }
                }
                DW_SET_EV2(HardEvent::FIX_M, s != 0U, EVENT_ID0, EVENT_ID1);
                ci = nCi;
                bg = nBg;
                bgEnd = nBgEnd;
                wb = nWb;
                ++gWave;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    // 折叠下采样的输入行，按通道准备矩阵块。
    __aicore__ __attribute__((noinline)) void RunAicOnlyCompactS2(const DepthwiseConv2DTilingData& d,
                                                                  const LeanCfg& cfg, GM_ADDR x, GM_ADDR w, GM_ADDR b,
                                                                  GM_ADDR y, GlobalTensor<half>& wsW)
    {
        if ASCEND_IS_AIC {
            InitSocState();
            const uint32_t K = static_cast<uint32_t>(d.kh);
            const uint32_t P = K >> 1;
            const uint32_t taps = K * K;
            const uint32_t kVal = K * 16U;
            const uint32_t sh = 3U - P;
            const uint32_t numSlots = static_cast<uint32_t>(cfg.numSlots);
            const uint32_t nOut = numSlots * 256U;
            const uint32_t numCh = static_cast<uint32_t>(cfg.numChCore);
            const uint32_t mRaw = numCh * K;
            const uint32_t mPad = ((mRaw + 15U) / 16U) * 16U;
            const uint32_t mBlk = mPad >> 4;
            const uint32_t ohPad = ((static_cast<uint32_t>(d.oh) + 15U) / 16U) * 16U;
            const int64_t winBot = (d.oh - 1) * 2 + static_cast<int64_t>(K - 1U) - static_cast<int64_t>(P);
            const uint32_t validInRows = static_cast<uint32_t>(MinI64(d.h - 1, winBot) + 1);
            const uint8_t padBot = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
            const uint8_t padRight = static_cast<uint8_t>(padBot + (ohPad - static_cast<uint32_t>(d.oh)) * 2U);
            const uint32_t bWave = static_cast<uint32_t>(cfg.bWave);
            const uint32_t mWave = bWave * ohPad;
            const uint32_t mTotal16 = mWave * 16U;
            const uint64_t inPlane = static_cast<uint64_t>(d.h) * static_cast<uint64_t>(d.w);
            const uint64_t outPlane = static_cast<uint64_t>(d.oh) * static_cast<uint64_t>(d.ow);
            const uint64_t xBatchStep = static_cast<uint64_t>(d.c) * inPlane;
            const uint64_t yBatchStep = static_cast<uint64_t>(d.c) * outPlane;
            const uint64_t l1BatchStep = static_cast<uint64_t>(validInRows) * 16ULL;
            const uint64_t l1KbStep = static_cast<uint64_t>(bWave * validInRows) * 16ULL;
            const uint32_t l1InSlotE =
                ((bWave * static_cast<uint32_t>(cfg.wC1) * validInRows * 16U + 255U) / 256U) * 256U;
            const uint32_t l0cSlotE = mWave * static_cast<uint32_t>(cfg.owC1) * 16U;
            const bool hasBias = (d.hasBias != 0);
            const bool isS2K3 = (K == 3U && numSlots == 3U && cfg.wC1 == 2 * cfg.owC1 && cfg.owC1 >= 2);
            GlobalTensor<half> xGm, wGm, yGm, ecolGm, basisGm;
            GlobalTensor<float> bGm;
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
            if (d.streamCubeInput != 0U) {
                xGm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            ecolGm.SetGlobalBuffer(const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(DW2D_G_ECOL_10.data)));
            basisGm.SetGlobalBuffer(
                const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(DW2D_G_BASIS_S2.data)));
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0a;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0b;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0c;
            auto l1Basis = l1.Alloc<TPosition::B1, half>(numSlots * 16U * 256U);
            auto l1Ecol = l1.Alloc<TPosition::B1, half>(K * 256U);
            auto l1Wcol = l1.Alloc<TPosition::A1, half>(2U * K * 256U);
            auto l1Wpacked = l1.Alloc<TPosition::A1, half>(32U * 16U);
            auto l1Bias = l1.Alloc<TPosition::B1, float>(numCh * 16U + 16U);
            auto l1W = l1.Alloc<TPosition::B1, half>(numCh * K * nOut);
            auto l1In0 = l1.Alloc<TPosition::A1, half>(l1InSlotE);
            auto l1In1 = l1.Alloc<TPosition::A1, half>(l1InSlotE);
            auto l0a0 = l0a.Alloc<TPosition::A2, half>(16384U);
            auto l0a1 = l0a.Alloc<TPosition::A2, half>(16384U);
            auto l0b0 = l0b.Alloc<TPosition::B2, half>(16384U);
            auto l0b1 = l0b.Alloc<TPosition::B2, half>(16384U);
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
            DataCopy(l1Ecol, ecolGm[sh * 256U], K * 256U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            DataCopy(l1Basis, basisGm, numSlots * 4096U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            Nd2NzParams np{};
            np.ndNum = 1;
            np.nValue = static_cast<uint16_t>(validInRows);
            np.dValue = static_cast<uint16_t>(d.w);
            np.srcDValue = static_cast<uint16_t>(d.w);
            np.dstNzC0Stride = static_cast<uint16_t>(bWave * validInRows);
            np.dstNzNStride = 1;
            {
                const uint64_t nb0 = static_cast<uint64_t>(cfg.firstSubStart * cfg.batchChunk);
                const uint64_t xBase0 =
                    (nb0 * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cfg.cFirst)) * inPlane;
                for (uint32_t bi = 0U; bi < bWave; ++bi) {
                    DataCopy(l1In0[static_cast<uint64_t>(bi) * l1BatchStep],
                             xGm[xBase0 + static_cast<uint64_t>(bi) * xBatchStep], np);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            }
            for (uint32_t ci = 0U; ci < numCh; ++ci) {
                const uint64_t ch = static_cast<uint64_t>(cfg.cFirst) + ci;
                if (hasBias)
                    InitConstValue(l1Bias[ci * 16U], InitConstValueParams<float>{1U, 2U, 0U, bGm.GetValue(ch)});
                const uint64_t wOff = ch * taps;
                for (uint32_t kh = 0U; kh < K; ++kh) {
                    const uint32_t m = ci * K + kh;
                    for (uint32_t kw = 0U; kw < K; ++kw) {
                        InitConstValue(l1Wcol[(kw * mPad + m) * 16U],
                                       InitConstValueParams<half>{1U, 1U, 0U, wGm.GetValue(wOff + kh * K + kw)});
                    }
                }
            }
            if (mRaw < mPad) {
                const uint16_t tr = static_cast<uint16_t>(mPad - mRaw);
                for (uint32_t kw = 0U; kw < K; ++kw) {
                    InitConstValue(l1Wcol[(kw * mPad + mRaw) * 16U],
                                   InitConstValueParams<half>{1U, tr, 0U, static_cast<half>(0)});
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadData(l0b0, l1Ecol, LoadData2DParams{0U, static_cast<uint8_t>(K), 1U, 0U, 0U, false, 0U});
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            LoadData(l0b1, l1Basis, LoadData2DParams{0U, static_cast<uint8_t>(numSlots * 16U), 1U, 0U, 0U, false, 0U});
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            for (uint32_t mb = 0U; mb < mBlk; ++mb) {
                LoadData(l0a0[mb * K * 256U], l1Wcol[mb * 256U],
                         LoadData2DParams{0U, static_cast<uint8_t>(K), static_cast<uint16_t>(mBlk), 0U, 0U, false, 0U});
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            __ca__ half* const a0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const a1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __cc__ float* const cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            mad(cPtr0, a0, reinterpret_cast<__cb__ half*>(l0b0.GetPhyAddr()), static_cast<uint16_t>(mPad),
                static_cast<uint16_t>(kVal), uint16_t(16), 0, false, false, true);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            FixpipeParamsV220 fpPack{};
            fpPack.mSize = static_cast<uint16_t>(mPad);
            fpPack.nSize = 16;
            fpPack.srcStride = static_cast<uint16_t>(mPad);
            fpPack.dstStride = static_cast<uint16_t>(mPad);
            fpPack.ndNum = 1;
            fpPack.quantPre = QuantMode_t::F322F16;
            Fixpipe<half, float, CFG_NZ>(l1Wpacked, l0cAll, fpPack);
            SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
            LoadData(l0a1, l1Wpacked, LoadData2DParams{0U, static_cast<uint8_t>(mBlk), 1U, 0U, 0U, false, 0U});
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            mad(cPtr0, a1, reinterpret_cast<__cb__ half*>(l0b1.GetPhyAddr()), static_cast<uint16_t>(mPad), uint16_t(16),
                static_cast<uint16_t>(nOut), 0, false, false, true);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_FIX>(EVENT_ID1);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
            FixpipeParamsV220 fpW{};
            fpW.mSize = static_cast<uint16_t>(mRaw);
            fpW.nSize = static_cast<uint16_t>(nOut);
            fpW.srcStride = static_cast<uint16_t>(mPad);
            fpW.dstStride = nOut;
            fpW.ndNum = 1;
            fpW.quantPre = QuantMode_t::F322F16;
            Fixpipe<half, float, CFG_ROW_MAJOR>(wsW, l0cAll, fpW);
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            DataCopy(l1W, wsW, mRaw * nOut);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = static_cast<uint16_t>(bWave);
            l3p.l1W = static_cast<uint16_t>(validInRows);
            l3p.channelSize = 16;
            l3p.kExtension = static_cast<uint16_t>(kVal);
            l3p.mExtension = static_cast<uint16_t>(mWave);
            l3p.strideH = 1;
            l3p.strideW = 2;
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
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            const bool fusedFixNd = (bWave > 1U && yBatchStep <= DwLimit::kMaxWideField16);
            FixpipeParamsV220 fpY{};
            fpY.mSize = static_cast<uint16_t>(d.oh);
            fpY.nSize = static_cast<uint16_t>(d.ow);
            fpY.srcStride = static_cast<uint16_t>(mWave);
            fpY.dstStride = static_cast<uint32_t>(d.ow);
            fpY.ndNum = fusedFixNd ? static_cast<uint16_t>(bWave) : 1;
            fpY.srcNdStride = fusedFixNd ? static_cast<uint16_t>(ohPad >> 4) : 0;
            fpY.dstNdStride = fusedFixNd ? static_cast<uint16_t>(yBatchStep) : 0;
            fpY.quantPre = QuantMode_t::F322F16;
            LoadData2DParams l2pDummy{};
            const int64_t bWavesPerBg = static_cast<int64_t>(static_cast<uint32_t>(cfg.batchChunk) / bWave);
            int64_t ci = 0, bg = cfg.firstSubStart, bgEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : cfg.batchGroups,
                    wb = 0;
            int64_t loadedCi = -1;
            uint8_t bSlot = 1U;
            uint8_t l0aSlot = 0U;
            uint64_t gWave = 0ULL;
            const uint16_t mU16 = static_cast<uint16_t>(mWave);
            const uint16_t kU16 = static_cast<uint16_t>(kVal);
            const uint32_t l0cBStep = ohPad * 16U;
            const int32_t owC1I32 = static_cast<int32_t>(cfg.owC1);
            const int32_t kbMax =
                MinI32(static_cast<int32_t>(cfg.wC1) - 1, (owC1I32 - 1) * 2 + static_cast<int32_t>(cfg.relMax));
            while (ci < cfg.numChCore) {
                const uint8_t s = static_cast<uint8_t>(gWave & 1ULL);
                const uint8_t ns = s ^ 1U;
                int64_t nCi = ci, nBg = bg, nBgEnd = bgEnd, nWb = wb + 1;
                if (nWb == bWavesPerBg) {
                    nWb = 0;
                    ++nBg;
                    if (nBg == nBgEnd) {
                        ++nCi;
                        nBg = 0;
                        nBgEnd = (nCi == cfg.numChCore - 1) ? cfg.lastSubEnd : cfg.batchGroups;
                    }
                }
                const bool hasNext = (nCi < cfg.numChCore);
                const bool chChanging = (!hasNext || nCi != ci);
                if (hasNext) {
                    auto l1Nxt = ns ? l1In1 : l1In0;
                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, ns != 0U, EVENT_ID0, EVENT_ID1);
                    const uint64_t nNb =
                        static_cast<uint64_t>(nBg * cfg.batchChunk + nWb * static_cast<int64_t>(bWave));
                    const uint64_t xBaseN =
                        (nNb * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cfg.cFirst + nCi)) * inPlane;
                    for (uint32_t bi = 0U; bi < bWave; ++bi) {
                        DataCopy(l1Nxt[static_cast<uint64_t>(bi) * l1BatchStep],
                                 xGm[xBaseN + static_cast<uint64_t>(bi) * xBatchStep], np);
                    }
                    DW_SET_EV2(HardEvent::MTE2_MTE1, ns != 0U, EVENT_ID0, EVENT_ID1);
                }
                bool needWaitB = false;
                if (ci != loadedCi) {
                    bSlot ^= 1U;
                    DW_WAIT_EV2(HardEvent::M_MTE1, bSlot != 0U, EVENT_ID3, EVENT_ID4);
                    auto l0bCur = bSlot ? l0b1 : l0b0;
                    auto l1WCh = l1W[static_cast<uint64_t>(ci) * static_cast<uint64_t>(K * nOut)];
                    if (isS2K3)
                        LoadS2K3L0B(l0bCur, l1WCh, true);
                    else
                        LoadGenL0B(l0bCur, l1WCh, l2pDummy, static_cast<int32_t>(K), static_cast<int32_t>(numSlots),
                                   true);
                    if (hasBias)
                        DataCopy(bSlot ? bt1 : bt0, l1Bias[static_cast<uint32_t>(ci) * 16U],
                                 DataCopyParams{1, 1, 0, 0});
                    DW_SET_EV2(HardEvent::MTE1_M, bSlot != 0U, EVENT_ID3, EVENT_ID4);
                    loadedCi = ci;
                    needWaitB = true;
                }
                auto l1Cur = s ? l1In1 : l1In0;
                auto l0cCur = s ? l0c1 : l0c0;
                __cc__ float* const cPtr = s ? cPtr1 : cPtr0;
                __cb__ half* const l0bPtr = reinterpret_cast<__cb__ half*>((bSlot ? l0b1 : l0b0).GetPhyAddr());
                const uint64_t btAddr = bSlot ? btAddr1 : btAddr0;
                if (!preloadedA0) {
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                }
                DW_WAIT_EV2(HardEvent::FIX_M, s != 0U, EVENT_ID0, EVENT_ID1);
                const event_t evBWait = bSlot ? EVENT_ID4 : EVENT_ID3;
                if (isS2K3) {
                    EmitS2K3Mmad(hasBias, l1Cur, l0a0, l0a1, a0, a1, l0bPtr, cPtr, btAddr, mU16, mTotal16, l1KbStep,
                                 owC1I32, l3p, false, needWaitB, evBWait, EVENT_ID0, EVENT_ID1, EVENT_ID0, EVENT_ID1,
                                 l0aSlot, preloadedA0);
                } else {
                    EmitGenMmad(hasBias, l1Cur, l0a0, l0a1, a0, a1, l0bPtr, cPtr, btAddr, mU16, kU16, mTotal16,
                                l1KbStep, kbMax, owC1I32, static_cast<int32_t>(cfg.relMin),
                                static_cast<int32_t>(cfg.relMax), static_cast<int32_t>(K * 256U), l3p, false, needWaitB,
                                evBWait, EVENT_ID0, EVENT_ID1, EVENT_ID0, EVENT_ID1, l0aSlot, 2, preloadedA0);
                }
                preloadedA0 = false;
                DW_SET_EV2(HardEvent::MTE1_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
                if (chChanging) {
                    DW_SET_EV2(HardEvent::M_MTE1, bSlot != 0U, EVENT_ID3, EVENT_ID4);
                }
                DW_SET_EV2(HardEvent::M_FIX, s != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::M_FIX, s != 0U, EVENT_ID0, EVENT_ID1);
                const uint64_t nbCur = static_cast<uint64_t>(bg * cfg.batchChunk + wb * static_cast<int64_t>(bWave));
                const uint64_t yBase =
                    (nbCur * static_cast<uint64_t>(d.c) + static_cast<uint64_t>(cfg.cFirst + ci)) * outPlane;
                if (fusedFixNd || bWave == 1U) {
                    Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase], l0cCur, fpY);
                } else {
                    for (uint32_t bi = 0U; bi < bWave; ++bi) {
                        Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase + static_cast<uint64_t>(bi) * yBatchStep],
                                                            l0cCur[bi * l0cBStep], fpY);
                    }
                }
                DW_SET_EV2(HardEvent::FIX_M, s != 0U, EVENT_ID0, EVENT_ID1);
                ci = nCi;
                bg = nBg;
                bgEnd = nBgEnd;
                wb = nWb;
                ++gWave;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    // 纯 AIC_ONLY 统一入口（noinline 将 _29 压至 ~200 B 消除 ELF 位移；中小图优先直入 <4 KiB 融合紧凑核，长尾复用全套高速 AIC 引擎）
    __aicore__ __attribute__((noinline)) void RunAicOnly(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                                         const DepthwiseConv2DTilingData* data)
    {
        if ASCEND_IS_AIC {
            const DepthwiseConv2DTilingData d = *data;
            const uint32_t blkNumU32 = static_cast<uint32_t>(GetBlockNum());
            const uint32_t aicBlkU32 = static_cast<uint32_t>(GetBlockIdx());
            if (aicBlkU32 >= blkNumU32)
                return;
            LeanCfg cfg{};
            cfg.stagedX = false;
            cfg.offloadY = false;
            cfg.aicOnly = true;
            cfg.bAddr = b;
            cfg.batchChunk = d.layoutWidth;
            cfg.bWave = d.layoutHeight;
            cfg.rgChunk = 1;
            cfg.wC1 = (d.w + 15) >> 4;
            cfg.owC1 = (d.ow + 15) >> 4;
            cfg.relMin = FloorDiv16(-d.pad);
            cfg.relMax = FloorDiv16(15 * d.stride + (d.kw - 1) - d.pad);
            cfg.numSlots = cfg.relMax - cfg.relMin + 1;
            cfg.wMatFrac = cfg.numSlots * d.kh;
            cfg.wMatElems = static_cast<uint64_t>(cfg.wMatFrac) * 256ULL;
            cfg.wMatBytes = cfg.wMatElems * 2ULL;
            int64_t maxChCore = 0;
            if (d.layoutWidth == d.n && d.tileRows >= d.oh) {
                const uint32_t cU32 = static_cast<uint32_t>(d.c);
                const uint32_t base = cU32 / blkNumU32;
                const uint32_t extra = cU32 - base * blkNumU32;
                const uint32_t first = aicBlkU32 * base + (aicBlkU32 < extra ? aicBlkU32 : extra);
                const uint32_t last = (aicBlkU32 + 1U) * base + ((aicBlkU32 + 1U) < extra ? (aicBlkU32 + 1U) : extra);
                if (first >= last)
                    return;
                cfg.cFirst = static_cast<int64_t>(first);
                cfg.numChCore = static_cast<int64_t>(last - first);
                cfg.firstSubStart = 0;
                cfg.lastSubEnd = 1;
                cfg.batchGroups = 1;
                cfg.rowGroups = 1;
                cfg.rgGroups = 1;
                cfg.subPerCh = 1;
                maxChCore = static_cast<int64_t>(base + (extra > 0U ? 1U : 0U));
                cfg.totalWaves =
                    static_cast<uint64_t>(cfg.numChCore) *
                    static_cast<uint64_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(cfg.bWave));
            } else {
                const uint32_t rgcU32 = static_cast<uint32_t>(d.tilesPerRow);
                const uint32_t rgU32 = (static_cast<uint32_t>(d.oh) + static_cast<uint32_t>(d.tileRows) - 1U) /
                                       static_cast<uint32_t>(d.tileRows);
                const uint32_t rggU32 = (rgU32 + rgcU32 - 1U) / rgcU32;
                const uint32_t bgU32 = static_cast<uint32_t>(d.n) / static_cast<uint32_t>(cfg.batchChunk);
                const uint32_t spcU32 = bgU32 * rggU32;
                cfg.rgChunk = static_cast<int64_t>(rgcU32);
                cfg.rowGroups = static_cast<int64_t>(rgU32);
                cfg.rgGroups = static_cast<int64_t>(rggU32);
                cfg.batchGroups = static_cast<int64_t>(bgU32);
                cfg.subPerCh = static_cast<int64_t>(spcU32);
                const uint64_t totalTasks = static_cast<uint64_t>(d.c) * static_cast<uint64_t>(spcU32);
                if (totalTasks == 0ULL)
                    return;
                uint64_t firstTask = 0ULL, lastTask = 0ULL;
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
                    cfg.cFirst = static_cast<int64_t>(cfU32);
                    cfg.numChCore = static_cast<int64_t>(clU32 - cfU32 + 1U);
                    cfg.firstSubStart = static_cast<int64_t>(fU32 - cfU32 * spcU32);
                    cfg.lastSubEnd = static_cast<int64_t>(lU32 - clU32 * spcU32);
                    const uint32_t maxT = base + (extra > 0U ? 1U : 0U);
                    maxChCore = (spcU32 == 1U) ? static_cast<int64_t>(maxT)
                                               : static_cast<int64_t>(1U + (maxT - 1U + spcU32 - 1U) / spcU32);
                } else {
                    const uint64_t blkNum = static_cast<uint64_t>(blkNumU32);
                    const uint64_t aicBlk = static_cast<uint64_t>(aicBlkU32);
                    const uint64_t base = totalTasks / blkNum, extra = totalTasks % blkNum;
                    firstTask = aicBlk * base + (aicBlk < extra ? aicBlk : extra);
                    lastTask = (aicBlk + 1ULL) * base + ((aicBlk + 1ULL) < extra ? (aicBlk + 1ULL) : extra);
                    if (firstTask >= lastTask)
                        return;
                    cfg.cFirst = static_cast<int64_t>(firstTask / static_cast<uint64_t>(cfg.subPerCh));
                    const int64_t cLast = static_cast<int64_t>((lastTask - 1ULL) / static_cast<uint64_t>(cfg.subPerCh));
                    cfg.numChCore = cLast - cfg.cFirst + 1;
                    cfg.firstSubStart = static_cast<int64_t>(firstTask - static_cast<uint64_t>(cfg.cFirst) *
                                                                             static_cast<uint64_t>(cfg.subPerCh));
                    cfg.lastSubEnd = static_cast<int64_t>(lastTask - static_cast<uint64_t>(cLast) *
                                                                         static_cast<uint64_t>(cfg.subPerCh));
                    const int64_t maxTasks = static_cast<int64_t>((totalTasks + blkNum - 1ULL) / blkNum);
                    maxChCore = (cfg.subPerCh == 1) ? maxTasks : (1 + (maxTasks - 1 + cfg.subPerCh - 1) / cfg.subPerCh);
                }
                const uint32_t bwPerBg = static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(cfg.bWave);
                if (cfg.rowGroups == 1) {
                    cfg.totalWaves = (lastTask - firstTask) * static_cast<uint64_t>(bwPerBg);
                } else {
                    uint64_t totalRgCount = 0ULL;
                    const int64_t lastRggRg = cfg.rowGroups - (cfg.rgGroups - 1) * cfg.rgChunk;
                    for (uint64_t tk = firstTask; tk < lastTask; ++tk) {
                        const uint32_t subT = (tk <= DwBits::kLowWordMask)
                                                  ? (static_cast<uint32_t>(tk) % spcU32)
                                                  : static_cast<uint32_t>(tk % static_cast<uint64_t>(cfg.subPerCh));
                        const uint32_t rggT = subT % rggU32;
                        totalRgCount += static_cast<uint64_t>(
                            (static_cast<int64_t>(rggT) == cfg.rgGroups - 1) ? lastRggRg : cfg.rgChunk);
                    }
                    cfg.totalWaves = totalRgCount * static_cast<uint64_t>(bwPerBg);
                }
            }
            const uint64_t wZoneBytes =
                (((static_cast<uint64_t>(maxChCore) * cfg.wMatBytes) + 511ULL) / 512ULL) * 512ULL;
            GM_ADDR userWs = GetUserWorkspace(workspace);
            if (userWs == nullptr)
                return;
            __gm__ uint8_t* wsBlkRaw =
                reinterpret_cast<__gm__ uint8_t*>(userWs) + static_cast<uint64_t>(aicBlkU32) * wZoneBytes;
            GlobalTensor<float> wsBias;
            GlobalTensor<half> wsW, wsY0, wsY1;
            wsW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsBlkRaw));
            const bool sym3 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 3 && d.kw == 3 &&
                               d.pad == 1 && cfg.numSlots == 3);
            const bool sym5 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 5 && d.kw == 5 &&
                               d.pad == 2 && cfg.numSlots == 3);
            const bool sym7 = (cfg.wC1 >= 2 && cfg.owC1 == cfg.wC1 && d.stride == 1 && d.kh == 7 && d.kw == 7 &&
                               d.pad == 3 && cfg.numSlots == 3);
            if (cfg.rowGroups == 1 && cfg.numChCore <= (32 / d.kh)) {
                const uint64_t l1Lim = DecodeL1LimitBytes(d.tileWidth);
                const uint64_t ohPadC = static_cast<uint64_t>(((d.oh + 15) / 16) * 16);
                const uint64_t mWaveC = static_cast<uint64_t>(cfg.bWave) * ohPadC;
                if ((sym3 || sym5 || sym7) && (cfg.wC1 == 2 || cfg.wC1 == 4) && d.h == d.oh && d.w == d.ow) {
                    const uint64_t l1InSlotB =
                        (((static_cast<uint64_t>(cfg.bWave * d.h * d.w) + 255ULL) / 256ULL) * 256ULL) * 2ULL;
                    const uint64_t l1NeedB = (48ULL + static_cast<uint64_t>(3 * d.kh)) * 512ULL + 2048ULL +
                                             static_cast<uint64_t>(cfg.numChCore) * cfg.wMatBytes + 2ULL * l1InSlotB +
                                             4096ULL;
                    if (l1NeedB <= l1Lim && mWaveC * static_cast<uint64_t>(d.kh * 16) * 2ULL <= 32768ULL &&
                        mWaveC * static_cast<uint64_t>(d.w) * 4ULL <= 65536ULL) {
                        RunAicOnlyCompactSym(d, cfg, x, w, b, y, wsW);
                        return;
                    }
                } else if (d.stride == 2 && (d.kh == 3 || d.kh == 5) && d.kw == d.kh && d.pad == (d.kh / 2) &&
                           cfg.relMin == -1 && cfg.wC1 == 2 * cfg.owC1 && cfg.owC1 >= 2) {
                    const int64_t winBotC = (d.oh - 1) * 2 + (d.kh - 1) - d.pad;
                    const uint64_t validRC = static_cast<uint64_t>(MinI64(d.h - 1, winBotC) + 1);
                    const uint64_t l1InSlotB =
                        (((static_cast<uint64_t>(cfg.bWave * cfg.wC1) * validRC * 16ULL + 255ULL) / 256ULL) * 256ULL) *
                        2ULL;
                    const uint64_t l1NeedB = (static_cast<uint64_t>(cfg.numSlots * 16 + 3 * d.kh)) * 512ULL + 2048ULL +
                                             static_cast<uint64_t>(cfg.numChCore) * cfg.wMatBytes + 2ULL * l1InSlotB +
                                             4096ULL;
                    if (l1NeedB <= l1Lim && mWaveC * static_cast<uint64_t>(d.kh * 16) * 2ULL <= 32768ULL &&
                        mWaveC * static_cast<uint64_t>(cfg.owC1 * 16) * 4ULL <= 65536ULL) {
                        RunAicOnlyCompactS2(d, cfg, x, w, b, y, wsW);
                        return;
                    }
                }
            }
            SynthWeightsAicOnly(d, cfg, w, wsW);
            const int32_t chMergeG =
                (d.layoutMode != DwLayout::kCubeSplit)
                    ? (sym3 ? ComputeChMergeMaxG<3>(d, cfg)
                            : (sym5 ? ComputeChMergeMaxG<5>(d, cfg) : (sym7 ? ComputeChMergeMaxG<7>(d, cfg) : 0)))
                    : 0;
            const int32_t chMergePad0G =
                (!sym3 && !sym5 && !sym7 && d.layoutMode != DwLayout::kCubeSplit) ? ComputeChMergePad0MaxG(d, cfg) : 0;
            if (chMergeG >= 2) {
                const bool fastW4Bg1 =
                    (cfg.batchGroups == 1 && cfg.firstSubStart == 0 && cfg.lastSubEnd == 1 && cfg.wC1 == 4 &&
                     ((d.h & 15) == 0) && ((d.w & 15) == 0) && d.n >= 2 &&
                     static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.c) * static_cast<uint64_t>(d.h * d.w) * 4ULL <
                         96ULL * 1024ULL * 1024ULL);
                const bool fastW4K3 =
                    fastW4Bg1 && sym3 &&
                    (3ULL * static_cast<uint64_t>(chMergeG) * static_cast<uint64_t>(d.h) * 48ULL * 2ULL <=
                     DwLimit::kL0aTripleBudgetBytes);
                const bool fastW4K5 =
                    fastW4Bg1 && sym5 &&
                    (3ULL * static_cast<uint64_t>(chMergeG) * static_cast<uint64_t>(d.h) * 80ULL * 2ULL <=
                     DwLimit::kL0aTripleBudgetBytes);
                if (fastW4K3) {
                    RunAicChMergeW4Bg1<-1, 3>(d, cfg, x, y, wsW, wsBias, chMergeG, true, false);
                } else if (fastW4K5) {
                    RunAicChMergeW4Bg1<-1, 5>(d, cfg, x, y, wsW, wsBias, chMergeG, true, false);
                } else if (sym3) {
                    RunAicChMerge<-1, 3>(d, cfg, x, y, wsW, wsBias, chMergeG, true, false);
                } else if (sym5) {
                    RunAicChMerge<-1, 5>(d, cfg, x, y, wsW, wsBias, chMergeG, true, false);
                } else {
                    RunAicChMerge<-1, 7>(d, cfg, x, y, wsW, wsBias, chMergeG, true, false);
                }
            } else if (chMergePad0G >= 2) {
                RunAicChMergePad0(d, cfg, x, y, wsW, wsBias, chMergePad0G);
            } else if (d.layoutMode == DwLayout::kCubeSplit) {
                RunAicMultiRgSplit(d, cfg, x, y, wsW, wsBias);
            } else if (cfg.rowGroups == 1 && (cfg.wC1 >= 2 || (!sym3 && !sym5 && !sym7))) {
                if (sym3 || sym5 || sym7)
                    RunAicRg1<true>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
                else
                    RunAicRg1<false>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
            } else {
                if (sym3 || sym5 || sym7)
                    RunAicMultiRg<true>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
                else
                    RunAicMultiRg<false>(d, cfg, x, y, wsW, wsBias, wsY0, wsY1);
            }
        }
    }

    __aicore__ static inline void LoadSymW32L0B(int32_t symK, const LocalTensor<half>& l0bSlot,
                                                const LocalTensor<half>& l1WSlot, bool khMajor = false)
    {
        const uint32_t mat1Off = static_cast<uint32_t>(2 * symK * 256);
        const uint16_t s1 = khMajor ? 1U : static_cast<uint16_t>(symK);
        const uint16_t s2 = khMajor ? 2U : static_cast<uint16_t>(2 * symK);
        LoadData2DParams l2p32{};
        l2p32.repeatTimes = static_cast<uint8_t>(symK);
        l2p32.srcStride = khMajor ? 3 : 1;
        l2p32.dstGap = 1;
        l2p32.startIndex = s1;
        LoadData(l0bSlot[0U], l1WSlot, l2p32);
        l2p32.startIndex = 0U;
        LoadData(l0bSlot[256U], l1WSlot, l2p32);
        l2p32.startIndex = s2;
        LoadData(l0bSlot[mat1Off + 0U], l1WSlot, l2p32);
        l2p32.startIndex = s1;
        LoadData(l0bSlot[mat1Off + 256U], l1WSlot, l2p32);
    }

    __aicore__ static inline void Load3dHalfFast(__ca__ half* dst, __cbuf__ half* src, uint16_t kU16, uint16_t mU16,
                                                 uint8_t strideW, uint8_t filterW, uint8_t dilW)
    {
        img2colv2_cbuf_to_ca(dst, src, kU16, mU16, uint16_t(0), uint16_t(0), strideW, uint8_t(1), filterW, uint8_t(1),
                             dilW, uint8_t(1), false, false, false, false, uint16_t(16));
    }

    // Ultra-lean N=32 2-step Cube pipeline for wC1==2, owC1==2 (img2colv2 内联 + 运行期 symK/hasBias + 硬件 UnitFlag)
    template <bool UseUF = false>
    __aicore__ static inline void
    EmitSymW32Mmad(int32_t symK, bool hasBias, const LocalTensor<half>& l1Cur, const LocalTensor<half>& l0a0,
                   const LocalTensor<half>& l0a1, __ca__ half* l0aPtr0, __ca__ half* l0aPtr1, __cb__ half* l0bPtr,
                   __cc__ float* l0cPtr, uint64_t btAddr, uint16_t mU16, uint64_t l1KbStep,
                   const LoadData3DParamsV2<half>& l3p, bool resetFmat, bool& needWaitB, uint8_t ws)
    {
        (void)l0a1;
        const uint16_t kVal = static_cast<uint16_t>(symK * 16);
        const uint32_t mat1Off = static_cast<uint32_t>(2 * symK * 256);
        constexpr uint8_t UF_KEEP = UseUF ? 2U : 0U;
        constexpr uint8_t UF_FLIP = UseUF ? 3U : 0U;
        __cbuf__ half* const l1Base = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if (resetFmat)
            LoadData(l0a0, l1Cur, l3p);
        else
            Load3dHalfFast(l0aPtr0, l1Base, kVal, mU16, uint8_t(1), static_cast<uint8_t>(symK), uint8_t(1));
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        Load3dHalfFast(l0aPtr1, l1Base + l1KbStep, kVal, mU16, uint8_t(1), static_cast<uint8_t>(symK), uint8_t(1));
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        if (needWaitB) {
            DW_WAIT_EV2(HardEvent::MTE1_M, ws != 0U, EVENT_ID3, EVENT_ID4);
            needWaitB = false;
        }
        if (hasBias)
            mad(l0cPtr, l0aPtr0, l0bPtr, btAddr, mU16, kVal, 32, UF_KEEP, false, true, false);
        else
            mad(l0cPtr, l0aPtr0, l0bPtr, mU16, kVal, 32, UF_KEEP, false, false, true);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        PipeBarrier<PIPE_M>();
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
        mad(l0cPtr, l0aPtr1, l0bPtr + mat1Off, mU16, kVal, 32, UF_FLIP, false, false, false);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    }

    // Load both boundary N=16 L0B (offset 0) and interleaved N=48 L0B (offset 3*symK*256) via hardware LoadData2D(dstGap=2).
    __aicore__ static inline void LoadSymL0B(int32_t symK, const LocalTensor<half>& l0bSlot,
                                             const LocalTensor<half>& l1WSlot, const LoadData2DParams& l2p,
                                             bool khMajor = false)
    {
        const uint32_t wElems = static_cast<uint32_t>(symK * 768);
        if (!khMajor) {
            LoadData(l0bSlot, l1WSlot, l2p);
        } else {
            LoadData2DParams l2p16{};
            l2p16.repeatTimes = static_cast<uint8_t>(symK);
            l2p16.srcStride = 3;
            l2p16.dstGap = 0;
            l2p16.startIndex = 0U;
            LoadData(l0bSlot[0U], l1WSlot, l2p16);
            l2p16.startIndex = 1U;
            LoadData(l0bSlot[static_cast<uint32_t>(symK * 256)], l1WSlot, l2p16);
            l2p16.startIndex = 2U;
            LoadData(l0bSlot[static_cast<uint32_t>(2 * symK * 256)], l1WSlot, l2p16);
        }
        LoadData2DParams l2p48{};
        l2p48.repeatTimes = static_cast<uint8_t>(symK);
        l2p48.srcStride = khMajor ? 3 : 1;
        l2p48.dstGap = 2;
        l2p48.startIndex = khMajor ? 2U : static_cast<uint16_t>(2 * symK);
        LoadData(l0bSlot[wElems + 0U], l1WSlot, l2p48);
        l2p48.startIndex = khMajor ? 1U : static_cast<uint16_t>(symK);
        LoadData(l0bSlot[wElems + 256U], l1WSlot, l2p48);
        l2p48.startIndex = 0U;
        LoadData(l0bSlot[wElems + 512U], l1WSlot, l2p48);
    }

    __aicore__ static inline void LoadSymBias48(const LocalTensor<float>& btSlot, const LocalTensor<float>& l1BiasSlot)
    {
        DataCopy(btSlot, l1BiasSlot, DataCopyParams{1, 1, 0, 0});
        DataCopy(btSlot[16], l1BiasSlot, DataCopyParams{1, 1, 0, 0});
        DataCopy(btSlot[32], l1BiasSlot, DataCopyParams{1, 1, 0, 0});
    }

    // Compact stride-2 K=3 pad=1 L0B loader (12 fractals = 3072 half):
    __aicore__ static inline void LoadS2K3L0B(const LocalTensor<half>& l0bSlot, const LocalTensor<half>& l1WSlot,
                                              bool khMajor = false)
    {
        const uint16_t s1 = khMajor ? 1U : 3U;
        const uint16_t s2 = khMajor ? 2U : 6U;
        const uint16_t str = khMajor ? 3U : 1U;
        LoadData2DParams l2p16{};
        l2p16.repeatTimes = 3;
        l2p16.srcStride = str;
        l2p16.dstGap = 0;
        l2p16.startIndex = s1;
        LoadData(l0bSlot[0U], l1WSlot, l2p16);
        l2p16.startIndex = s2;
        LoadData(l0bSlot[2304U], l1WSlot, l2p16);
        LoadData2DParams l2p32{};
        l2p32.repeatTimes = 3;
        l2p32.srcStride = str;
        l2p32.dstGap = 1;
        l2p32.startIndex = s2;
        LoadData(l0bSlot[768U], l1WSlot, l2p32);
        l2p32.startIndex = 0U;
        LoadData(l0bSlot[1024U], l1WSlot, l2p32);
    }

    __aicore__ static inline void EmitS2K3Mmad(bool hasBias, const LocalTensor<half>& l1Cur,
                                               const LocalTensor<half>& l0a0, const LocalTensor<half>& l0a1,
                                               __ca__ half* l0aPtr0, __ca__ half* l0aPtr1, __cb__ half* l0bPtr,
                                               __cc__ float* l0cPtr, uint64_t btAddr, uint16_t mU16, uint32_t mTotal16,
                                               uint64_t l1KbStep, int32_t owC1I32, const LoadData3DParamsV2<half>& l3p,
                                               bool resetFmat, bool& needWaitB, event_t evBM1Wait, event_t evAM0,
                                               event_t evAM1, event_t evA1M0, event_t evA1M1, uint8_t& l0aSlot,
                                               bool preloadedKb0 = false)
    {
        __cbuf__ half* const l1Base = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
        __cb__ half* const l0bS1 = l0bPtr;
        __cb__ half* const l0b32 = l0bPtr + 768U;
        __cb__ half* const l0bS2 = l0bPtr + 2304U;
        (void)evAM0;
        (void)evAM1;
        (void)evA1M0;
        (void)evA1M1;
        uint8_t curA = l0aSlot;
        if (!preloadedKb0) {
            DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (resetFmat)
                LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
            else
                Load3dHalfFast(curA ? l0aPtr1 : l0aPtr0, l1Base, uint16_t(48), mU16, uint8_t(2), uint8_t(3),
                               uint8_t(1));
            DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
        }
        for (int32_t k = 0; k < owC1I32; ++k) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (k + 1 < owC1I32) ? (2 * (k + 1)) : 1;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, uint16_t(48),
                           mU16, uint8_t(2), uint8_t(3), uint8_t(1));
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (needWaitB) {
                DW_WAIT_EV2(HardEvent::MTE1_M, evBM1Wait == EVENT_ID4, EVENT_ID3, EVENT_ID4);
                needWaitB = false;
            }
            __ca__ half* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            if (hasBias)
                mad(l0cPtr + static_cast<uint32_t>(k) * mTotal16, aPtr, l0bS1, btAddr, mU16, 48, 16, 0, false, true,
                    false);
            else
                mad(l0cPtr + static_cast<uint32_t>(k) * mTotal16, aPtr, l0bS1, mU16, 48, 16, 0, false, false, true);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t k = 0; k < owC1I32; k += 2) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            const int32_t nxtKb = (k + 2 < owC1I32) ? (2 * (k + 2) + 1) : 3;
            DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, uint16_t(48),
                           mU16, uint8_t(2), uint8_t(3), uint8_t(1));
            DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            __ca__ half* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            if (k + 1 < owC1I32)
                mad(l0cPtr + static_cast<uint32_t>(k) * mTotal16, aPtr, l0b32, mU16, 48, 32, 0, false, false, false);
            else
                mad(l0cPtr + static_cast<uint32_t>(k) * mTotal16, aPtr, l0bS2, mU16, 48, 16, 0, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        PipeBarrier<PIPE_M>();
        for (int32_t k = 1; k < owC1I32; k += 2) {
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            if (k + 2 < owC1I32) {
                const int32_t nxtKb = 2 * (k + 2) + 1;
                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, uint16_t(48),
                               mU16, uint8_t(2), uint8_t(3), uint8_t(1));
                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            }
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            __ca__ half* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            if (k + 1 < owC1I32)
                mad(l0cPtr + static_cast<uint32_t>(k) * mTotal16, aPtr, l0b32, mU16, 48, 32, 0, false, false, false);
            else
                mad(l0cPtr + static_cast<uint32_t>(k) * mTotal16, aPtr, l0bS2, mU16, 48, 16, 0, false, false, false);
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        l0aSlot = curA;
    }

    __aicore__ static inline void Load3dSymFast(int32_t symK, __ca__ half* dst, __cbuf__ half* src, uint16_t mU16)
    {
        Load3dHalfFast(dst, src, static_cast<uint16_t>(symK * 16), mU16, uint8_t(1), static_cast<uint8_t>(symK),
                       uint8_t(1));
    }

    template <int32_t K>
    __aicore__ static inline void Load3dSymFast(__ca__ half* dst, __cbuf__ half* src, uint16_t mU16)
    {
        Load3dSymFast(K, dst, src, mU16);
    }

    template <bool IsRev> __aicore__ static inline void AdvSym3Prefetch(int32_t& pPh, int32_t& pK, int32_t kLim)
    {
        if constexpr (!IsRev) {
            pK += 3;
            if (pK > kLim) {
                ++pPh;
                pK = pPh;
            }
        } else {
            pK -= 3;
            if (pK < 0) {
                ++pPh;
                pK = kLim - pPh;
            }
        }
    }

    __aicore__ static inline __ca__ half* WaitL0aSlot3(uint32_t s, __ca__ half* p0, __ca__ half* p1, __ca__ half* p2)
    {
        if (s == 0U) {
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            return p0;
        } else if (s == 1U) {
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            return p1;
        } else {
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
            return p2;
        }
    }

    template <bool IsRev>
    __aicore__ static inline void ReleaseAndRefillL0a3(int32_t symK, uint32_t& s, int32_t& pPh, int32_t& pK,
                                                       int32_t kLim, __ca__ half* p0, __ca__ half* p1, __ca__ half* p2,
                                                       __cbuf__ half* l1HalfBase, uint64_t l1KbStep, uint16_t mU16)
    {
        if (s == 0U) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (pPh < 3) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                Load3dSymFast(symK, p0, l1HalfBase + static_cast<uint64_t>(pK) * l1KbStep, mU16);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                AdvSym3Prefetch<IsRev>(pPh, pK, kLim);
            }
            s = 1U;
        } else if (s == 1U) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            if (pPh < 3) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                Load3dSymFast(symK, p1, l1HalfBase + static_cast<uint64_t>(pK) * l1KbStep, mU16);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                AdvSym3Prefetch<IsRev>(pPh, pK, kLim);
            }
            s = 2U;
        } else {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            if (pPh < 3) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                Load3dSymFast(symK, p2, l1HalfBase + static_cast<uint64_t>(pK) * l1KbStep, mU16);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
                AdvSym3Prefetch<IsRev>(pPh, pK, kLim);
            }
            s = 0U;
        }
    }

    // Stride-3 phased K in {3,5,7}, pad=K/2, wC1>=2 Cube mad pipeline with N=48 merged interior mad + hardware UnitFlag:
    // 与下游 Fixpipe(unitFlag=3) 严格 1:1 匹配，消除软件 M_FIX/FIX_M 屏障并允许 M/FIX 分形级重叠。
    template <bool Use3Slot, bool UseUF = false>
    __aicore__ static inline void
    EmitSym3Mmad(int32_t symK, bool hasBias, const LocalTensor<half>& l1Cur, const LocalTensor<half>& l0a0,
                 const LocalTensor<half>& l0a1, const LocalTensor<half>& l0a2, __ca__ half* l0aPtr0,
                 __ca__ half* l0aPtr1, __ca__ half* l0aPtr2, __cb__ half* l0bPtr, __cc__ float* l0cPtr, uint64_t btAddr,
                 uint16_t mU16, uint32_t mTotal16, uint64_t l1KbStep, int32_t kbMax,
                 const LoadData3DParamsV2<half>& l3p, bool resetFmat, bool& needWaitB, event_t evBM1Wait, event_t evAM0,
                 event_t evAM1, event_t evAM2, event_t evA1M0, event_t evA1M1, event_t evA1M2, uint8_t& l0aSlot,
                 bool preloadedKb0 = false)
    {
        const uint16_t K_VAL = static_cast<uint16_t>(symK * 16);
        const uint32_t SLOT_OFF = static_cast<uint32_t>(symK * 256);
        constexpr uint8_t UF_KEEP = UseUF ? 2U : 0U;
        constexpr uint8_t UF_FLIP = UseUF ? 3U : 0U;
        __cb__ half* const l0bPtr48 = l0bPtr + 3U * SLOT_OFF;
        __cbuf__ half* const l1BasePtr = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
        const int32_t wC1 = kbMax + 1;
        (void)l0a2;
        (void)evAM0;
        (void)evAM1;
        (void)evAM2;
        (void)evA1M0;
        (void)evA1M1;
        (void)evA1M2;
        if constexpr (!Use3Slot) {
            (void)l0aPtr2;
            uint8_t curA = l0aSlot;
            if (!preloadedKb0) {
                DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                if (resetFmat)
                    LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
                else
                    Load3dSymFast(symK, curA ? l0aPtr1 : l0aPtr0, l1BasePtr, mU16);
                DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            }
            for (int32_t ph = 0; ph < 3; ++ph) {
                if (ph >= wC1)
                    break;
                bool needBar = (ph > 0);
                for (int32_t kb = ph; kb < wC1; kb += 3) {
                    int32_t nextKb = kb + 3;
                    if (nextKb >= wC1) {
                        nextKb = (ph + 1 < 3 && ph + 1 < wC1) ? (ph + 1) : -1;
                    }
                    const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                    if (nextKb >= 0) {
                        DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        Load3dSymFast(symK, nxtA ? l0aPtr1 : l0aPtr0,
                                      l1BasePtr + static_cast<uint64_t>(nextKb) * l1KbStep, mU16);
                        DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                    }
                    if (needBar) {
                        PipeBarrier<PIPE_M>();
                        needBar = false;
                    }
                    DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, evBM1Wait == EVENT_ID4, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    __ca__ half* const aPtr = curA ? l0aPtr1 : l0aPtr0;
                    __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(kb) * mTotal16;
                    if (ph == 0) {
                        if (kb > 0 && kb + 1 < wC1) {
                            if (hasBias)
                                mad(cP - mTotal16, aPtr, l0bPtr48, btAddr, mU16, K_VAL, 48, UF_KEEP, false, true,
                                    false);
                            else
                                mad(cP - mTotal16, aPtr, l0bPtr48, mU16, K_VAL, 48, UF_KEEP, false, false, true);
                        } else {
                            if (kb > 0) {
                                if (hasBias)
                                    mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, btAddr, mU16, K_VAL, 16, UF_KEEP,
                                        false, true, false);
                                else
                                    mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false,
                                        false, true);
                            }
                            if (hasBias)
                                mad(cP, aPtr, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true, false);
                            else
                                mad(cP, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                            if (kb + 1 < wC1) {
                                if (hasBias)
                                    mad(cP + mTotal16, aPtr, l0bPtr, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true,
                                        false);
                                else
                                    mad(cP + mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                            }
                        }
                    } else if (ph == 1) {
                        const bool splitC0 = UseUF && (kb == 1);
                        if (!splitC0 && kb > 0 && kb + 1 < wC1 && kb + 2 != wC1) {
                            mad(cP - mTotal16, aPtr, l0bPtr48, mU16, K_VAL, 48, UF_KEEP, false, false, false);
                        } else {
                            if (kb > 0)
                                mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16,
                                    (kb == 1) ? UF_FLIP : UF_KEEP, false, false, false);
                            mad(cP, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, (kb + 1 == wC1) ? UF_FLIP : UF_KEEP,
                                false, false, false);
                            if (kb + 1 < wC1) {
                                if (kb + 2 == wC1) {
                                    if (hasBias)
                                        mad(cP + mTotal16, aPtr, l0bPtr, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true,
                                            false);
                                    else
                                        mad(cP + mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                                } else {
                                    mad(cP + mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, UF_KEEP, false, false, false);
                                }
                            }
                        }
                    } else {
                        if (kb > 0 && kb + 1 < wC1) {
                            mad(cP - mTotal16, aPtr, l0bPtr48, mU16, K_VAL, 48, UF_FLIP, false, false, false);
                        } else {
                            if (kb > 0)
                                mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false,
                                    false);
                            mad(cP, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                            if (kb + 1 < wC1)
                                mad(cP + mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                        }
                    }
                    DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                    curA = nxtA;
                }
            }
            l0aSlot = curA;
        } else {
            (void)l0a1;
            if (wC1 == 2) {
                if (!preloadedKb0) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    if (resetFmat)
                        LoadData(l0a0, l1Cur, l3p);
                    else
                        Load3dSymFast(symK, l0aPtr0, l1BasePtr, mU16);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                }
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                Load3dSymFast(symK, l0aPtr1, l1BasePtr + l1KbStep, mU16);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                if (needWaitB) {
                    WaitFlag<HardEvent::MTE1_M>(evBM1Wait);
                    needWaitB = false;
                }
                if (hasBias) {
                    mad(l0cPtr, l0aPtr0, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true, false);
                    mad(l0cPtr + mTotal16, l0aPtr0, l0bPtr, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true, false);
                } else {
                    mad(l0cPtr, l0aPtr0, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                    mad(l0cPtr + mTotal16, l0aPtr0, l0bPtr, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                PipeBarrier<PIPE_M>();
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                mad(l0cPtr, l0aPtr1, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                mad(l0cPtr + mTotal16, l0aPtr1, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                l0aSlot = 0U;
                return;
            }
            // wC1 >= 3：3 槽 L0A 全满预装 + 3-Phase 零冗余循环，退出时 M_MTE1(0/1/2) 严格守恒
            const int32_t kLim = wC1 - 1;
            int32_t pPh = 0, pKb = 0;
            if (!preloadedKb0) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                if (resetFmat)
                    LoadData(l0a0, l1Cur, l3p);
                else
                    Load3dSymFast(symK, l0aPtr0, l1BasePtr, mU16);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            }
            AdvSym3Prefetch<false>(pPh, pKb, kLim);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            Load3dSymFast(symK, l0aPtr1, l1BasePtr + static_cast<uint64_t>(pKb) * l1KbStep, mU16);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            AdvSym3Prefetch<false>(pPh, pKb, kLim);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            Load3dSymFast(symK, l0aPtr2, l1BasePtr + static_cast<uint64_t>(pKb) * l1KbStep, mU16);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
            AdvSym3Prefetch<false>(pPh, pKb, kLim);
            uint32_t s = 0U;
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (needWaitB) {
                WaitFlag<HardEvent::MTE1_M>(evBM1Wait);
                needWaitB = false;
            }
            if (hasBias) {
                mad(l0cPtr, l0aPtr0, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true, false);
                mad(l0cPtr + mTotal16, l0aPtr0, l0bPtr, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true, false);
            } else {
                mad(l0cPtr, l0aPtr0, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                mad(l0cPtr + mTotal16, l0aPtr0, l0bPtr, mU16, K_VAL, 16, UF_KEEP, false, false, true);
            }
            ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep, mU16);
            int32_t kb = 3;
            for (; kb <= wC1 - 2; kb += 3) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(kb - 1) * mTotal16;
                if (hasBias)
                    mad(cP, aPtr, l0bPtr48, btAddr, mU16, K_VAL, 48, UF_KEEP, false, true, false);
                else
                    mad(cP, aPtr, l0bPtr48, mU16, K_VAL, 48, UF_KEEP, false, false, true);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                            mU16);
            }
            if (kb == wC1 - 1) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(kb) * mTotal16;
                if (hasBias) {
                    mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true,
                        false);
                    mad(cP, aPtr, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true, false);
                } else {
                    mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                    mad(cP, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                }
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                            mU16);
            }
            // RAW/WAW 保护：Phase 0 -> Phase 1 切换隔离 l0c 累加写回
            PipeBarrier<PIPE_M>();
            kb = 1;
            if constexpr (UseUF) {
                if (wC1 >= 4) {
                    __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                    mad(l0cPtr, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                    mad(l0cPtr + mTotal16, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, false);
                    mad(l0cPtr + 2U * mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, UF_KEEP, false, false, false);
                    ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                                mU16);
                    kb = 4;
                }
            }
            for (; kb <= wC1 - 3; kb += 3) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                mad(l0cPtr + static_cast<uint32_t>(kb - 1) * mTotal16, aPtr, l0bPtr48, mU16, K_VAL, 48, UF_KEEP, false,
                    false, false);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                            mU16);
            }
            if (kb == wC1 - 2) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(kb) * mTotal16;
                mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, (kb == 1) ? UF_FLIP : UF_KEEP, false,
                    false, false);
                mad(cP, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, false);
                if (hasBias)
                    mad(cP + mTotal16, aPtr, l0bPtr, btAddr, mU16, K_VAL, 16, UF_KEEP, false, true, false);
                else
                    mad(cP + mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, UF_KEEP, false, false, true);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                            mU16);
            } else if (kb == wC1 - 1) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(kb) * mTotal16;
                mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, UF_KEEP, false, false, false);
                mad(cP, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                            mU16);
            }
            // RAW/WAW 保护：Phase 1 -> Phase 2 切换隔离 l0c 累加写回；Phase 2 全标 UF_FLIP 释放其余全部列。
            PipeBarrier<PIPE_M>();
            kb = 2;
            for (; kb <= wC1 - 2; kb += 3) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                mad(l0cPtr + static_cast<uint32_t>(kb - 1) * mTotal16, aPtr, l0bPtr48, mU16, K_VAL, 48, UF_FLIP, false,
                    false, false);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                            mU16);
            }
            if (kb == wC1 - 1) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(kb) * mTotal16;
                mad(cP - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                mad(cP, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, UF_FLIP, false, false, false);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pKb, kLim, l0aPtr0, l0aPtr1, l0aPtr2, l1BasePtr, l1KbStep,
                                            mU16);
            }
            l0aSlot = 0U;
        }
    }

    // 冷路径单例封装：oh % 16 != 0 时 !useUF 走 2-slot 无 UnitFlag 对称 MMAD，运行期 symK 减少重复实例化
    __aicore__ __attribute__((noinline)) static void
    EmitSym3MmadNoUF(int32_t symK, bool hasBias, const LocalTensor<half>& l1Cur, const LocalTensor<half>& l0a0,
                     const LocalTensor<half>& l0a1, __ca__ half* l0aPtr0, __ca__ half* l0aPtr1, __cb__ half* l0bPtr,
                     __cc__ float* l0cPtr, uint64_t btAddr, uint16_t mU16, uint32_t mTotal16, uint64_t l1KbStep,
                     int32_t kbMax, const LoadData3DParamsV2<half>& l3p, bool resetFmat, bool& needWaitB,
                     event_t evBM1Wait, uint8_t& l0aSlot, bool preloadedKb0 = false)
    {
        EmitSym3Mmad<false, false>(symK, hasBias, l1Cur, l0a0, l0a1, l0a0, l0aPtr0, l0aPtr1, l0aPtr0, l0bPtr, l0cPtr,
                                   btAddr, mU16, mTotal16, l1KbStep, kbMax, l3p, resetFmat, needWaitB, evBM1Wait,
                                   EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID0, EVENT_ID1, EVENT_ID2, l0aSlot,
                                   preloadedKb0);
    }

    // N-Split 半宽对称 3-Phase 3-Slot Cube 发射器（运行期 symK + hasBias 4 份合一，省 ~20KB ELF。）
    template <bool IsRight>
    __aicore__ static inline void
    EmitSym3MmadHalf(int32_t symK, bool hasBias, const LocalTensor<half>& l1Cur, const LocalTensor<half>& l0a0,
                     __ca__ half* l0aPtr0, __ca__ half* l0aPtr1, __ca__ half* l0aPtr2, __cb__ half* l0bPtr,
                     __cc__ float* l0cPtr, uint64_t btAddr, uint16_t mU16, uint32_t mTotal16, uint64_t l1KbStep,
                     int32_t halfOwC1, const LoadData3DParamsV2<half>& l3p, bool resetFmat, bool& needWaitB,
                     event_t evBM1Wait)
    {
        const uint16_t K_VAL = static_cast<uint16_t>(symK * 16);
        const uint32_t SLOT_OFF = static_cast<uint32_t>(symK * 256);
        __cb__ half* const l0bPtr48 = l0bPtr + 3U * SLOT_OFF;
        __cbuf__ half* const l1BasePtr = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
        __cbuf__ half* const l1HalfBase =
            IsRight ? (l1BasePtr + static_cast<uint64_t>(halfOwC1 - 1) * l1KbStep) : l1BasePtr;
        int32_t pPh = 0;
        int32_t pK = IsRight ? halfOwC1 : 0;
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if constexpr (!IsRight) {
            if (resetFmat)
                LoadData(l0a0, l1Cur, l3p);
            else
                Load3dSymFast(symK, l0aPtr0, l1HalfBase, mU16);
        } else {
            (void)l0a0;
            (void)l3p;
            (void)resetFmat;
            Load3dSymFast(symK, l0aPtr0, l1HalfBase + static_cast<uint64_t>(pK) * l1KbStep, mU16);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        AdvSym3Prefetch<IsRight>(pPh, pK, halfOwC1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        Load3dSymFast(symK, l0aPtr1, l1HalfBase + static_cast<uint64_t>(pK) * l1KbStep, mU16);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        AdvSym3Prefetch<IsRight>(pPh, pK, halfOwC1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        Load3dSymFast(symK, l0aPtr2, l1HalfBase + static_cast<uint64_t>(pK) * l1KbStep, mU16);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
        AdvSym3Prefetch<IsRight>(pPh, pK, halfOwC1);
        uint32_t s = 0U;
        __cc__ float* const cLast = l0cPtr + static_cast<uint32_t>(halfOwC1 - 1) * mTotal16;
        if constexpr (!IsRight) {
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (needWaitB) {
                WaitFlag<HardEvent::MTE1_M>(evBM1Wait);
                needWaitB = false;
            }
            if (hasBias) {
                mad(l0cPtr, l0aPtr0, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                mad(l0cPtr + mTotal16, l0aPtr0, l0bPtr, btAddr, mU16, K_VAL, 16, 0, false, true, false);
            } else {
                mad(l0cPtr, l0aPtr0, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, 0, false, false, true);
                mad(l0cPtr + mTotal16, l0aPtr0, l0bPtr, mU16, K_VAL, 16, 0, false, false, true);
            }
            ReleaseAndRefillL0a3<false>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                        mU16);
            int32_t k = 3;
            for (; k <= halfOwC1 - 2; k += 3) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(k - 1) * mTotal16;
                if (hasBias)
                    mad(cP, aPtr, l0bPtr48, btAddr, mU16, K_VAL, 48, 0, false, true, false);
                else
                    mad(cP, aPtr, l0bPtr48, mU16, K_VAL, 48, 0, false, false, true);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                            mU16);
            }
            if (k == halfOwC1 - 1) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                if (hasBias) {
                    mad(cLast - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                    mad(cLast, aPtr, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                } else {
                    mad(cLast - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, 0, false, false, true);
                    mad(cLast, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, 0, false, false, true);
                }
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                            mU16);
            } else if (k == halfOwC1) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                if (hasBias)
                    mad(cLast, aPtr, l0bPtr + 2U * SLOT_OFF, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                else
                    mad(cLast, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, 0, false, false, true);
                ReleaseAndRefillL0a3<false>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                            mU16);
            }
            for (int32_t ph = 1; ph <= 2; ++ph) {
                PipeBarrier<PIPE_M>();
                int32_t kk = ph;
                for (; kk <= halfOwC1 - 2; kk += 3) {
                    __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                    mad(l0cPtr + static_cast<uint32_t>(kk - 1) * mTotal16, aPtr, l0bPtr48, mU16, K_VAL, 48, 0, false,
                        false, false);
                    ReleaseAndRefillL0a3<false>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase,
                                                l1KbStep, mU16);
                }
                if (kk == halfOwC1 - 1) {
                    __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                    mad(cLast - mTotal16, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, 0, false, false, false);
                    mad(cLast, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, 0, false, false, false);
                    ReleaseAndRefillL0a3<false>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase,
                                                l1KbStep, mU16);
                } else if (kk == halfOwC1) {
                    __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                    mad(cLast, aPtr, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, 0, false, false, false);
                    ReleaseAndRefillL0a3<false>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase,
                                                l1KbStep, mU16);
                }
            }
        } else {
            (void)needWaitB;
            (void)evBM1Wait;
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (hasBias) {
                mad(cLast - mTotal16, l0aPtr0, l0bPtr + 2U * SLOT_OFF, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                mad(cLast, l0aPtr0, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, 0, false, true, false);
            } else {
                mad(cLast - mTotal16, l0aPtr0, l0bPtr + 2U * SLOT_OFF, mU16, K_VAL, 16, 0, false, false, true);
                mad(cLast, l0aPtr0, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, 0, false, false, true);
            }
            ReleaseAndRefillL0a3<true>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                       mU16);
            int32_t r = halfOwC1 - 3;
            for (; r >= 2; r -= 3) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                __cc__ float* const cP = l0cPtr + static_cast<uint32_t>(r - 2) * mTotal16;
                if (hasBias)
                    mad(cP, aPtr, l0bPtr48, btAddr, mU16, K_VAL, 48, 0, false, true, false);
                else
                    mad(cP, aPtr, l0bPtr48, mU16, K_VAL, 48, 0, false, false, true);
                ReleaseAndRefillL0a3<true>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                           mU16);
            }
            if (r == 1) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                if (hasBias) {
                    mad(l0cPtr, aPtr, l0bPtr + SLOT_OFF, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                    mad(l0cPtr + mTotal16, aPtr, l0bPtr, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                } else {
                    mad(l0cPtr, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, 0, false, false, true);
                    mad(l0cPtr + mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, 0, false, false, true);
                }
                ReleaseAndRefillL0a3<true>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                           mU16);
            } else if (r == 0) {
                __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                if (hasBias)
                    mad(l0cPtr, aPtr, l0bPtr, btAddr, mU16, K_VAL, 16, 0, false, true, false);
                else
                    mad(l0cPtr, aPtr, l0bPtr, mU16, K_VAL, 16, 0, false, false, true);
                ReleaseAndRefillL0a3<true>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase, l1KbStep,
                                           mU16);
            }
            for (int32_t ph = 1; ph <= 2; ++ph) {
                PipeBarrier<PIPE_M>();
                int32_t rr = halfOwC1 - ph;
                for (; rr >= 2; rr -= 3) {
                    __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                    mad(l0cPtr + static_cast<uint32_t>(rr - 2) * mTotal16, aPtr, l0bPtr48, mU16, K_VAL, 48, 0, false,
                        false, false);
                    ReleaseAndRefillL0a3<true>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase,
                                               l1KbStep, mU16);
                }
                if (rr == 1) {
                    __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                    mad(l0cPtr, aPtr, l0bPtr + SLOT_OFF, mU16, K_VAL, 16, 0, false, false, false);
                    mad(l0cPtr + mTotal16, aPtr, l0bPtr, mU16, K_VAL, 16, 0, false, false, false);
                    ReleaseAndRefillL0a3<true>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase,
                                               l1KbStep, mU16);
                } else if (rr == 0) {
                    __ca__ half* const aPtr = WaitL0aSlot3(s, l0aPtr0, l0aPtr1, l0aPtr2);
                    mad(l0cPtr, aPtr, l0bPtr, mU16, K_VAL, 16, 0, false, false, false);
                    ReleaseAndRefillL0a3<true>(symK, s, pPh, pK, halfOwC1, l0aPtr0, l0aPtr1, l0aPtr2, l1HalfBase,
                                               l1KbStep, mU16);
                }
            }
        }
    }

    __aicore__ static inline void
    EmitGenMmad(bool hasBias, const LocalTensor<half>& l1Cur, const LocalTensor<half>& l0a0,
                const LocalTensor<half>& l0a1, __ca__ half* l0aPtr0, __ca__ half* l0aPtr1, __cb__ half* l0bPtr,
                __cc__ float* l0cPtr, uint64_t btAddr, uint16_t mU16, uint16_t kVal, uint32_t mTotal16,
                uint64_t l1KbStep, int32_t kbMax, int32_t owC1I32, int32_t relMinI32, int32_t relMaxI32,
                int32_t khFracB, const LoadData3DParamsV2<half>& l3p, bool resetFmat, bool& needWaitB,
                event_t evBM1Wait, event_t evAM0, event_t evAM1, event_t evA1M0, event_t evA1M1, uint8_t& l0aSlot,
                int32_t nbToKb = 1, bool preloadedKb0 = false)
    {
        (void)evAM0;
        (void)evAM1;
        (void)evA1M0;
        (void)evA1M1;
        __cbuf__ half* const l1Base = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
        const uint8_t sw = l3p.strideW, fw = l3p.filterW, dw = l3p.dilationFilterW;
        uint8_t curA = l0aSlot;
        if (!preloadedKb0) {
            DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (resetFmat)
                LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
            else
                Load3dHalfFast(curA ? l0aPtr1 : l0aPtr0, l1Base, kVal, mU16, sw, fw, dw);
            DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
        }
        // 无填充连续卷积交替使用两个槽位。
        if (nbToKb == 1 && relMinI32 == 0 && relMaxI32 == 1 && kbMax >= 1) {
            __cb__ half* const l0bS1 = l0bPtr + static_cast<uint32_t>(khFracB);
            for (int32_t kb = 0; kb <= kbMax; kb += 2) {
                const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                const int32_t nxtKb = (kb + 2 <= kbMax) ? (kb + 2) : 1;
                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(nxtKb) * l1KbStep, kVal, mU16,
                               sw, fw, dw);
                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                if (needWaitB) {
                    DW_WAIT_EV2(HardEvent::MTE1_M, evBM1Wait == EVENT_ID4, EVENT_ID3, EVENT_ID4);
                    needWaitB = false;
                }
                __ca__ half* const aPtr = curA ? l0aPtr1 : l0aPtr0;
                if (kb >= 2 && kb - 1 < owC1I32) {
                    __cc__ float* const cPrev = l0cPtr + static_cast<uint32_t>(kb - 1) * mTotal16;
                    if (hasBias)
                        mad(cPrev, aPtr, l0bS1, btAddr, mU16, kVal, 16, 0, false, true, false);
                    else
                        mad(cPrev, aPtr, l0bS1, mU16, kVal, 16, 0, false, false, true);
                }
                if (kb < owC1I32) {
                    __cc__ float* const cCur = l0cPtr + static_cast<uint32_t>(kb) * mTotal16;
                    if (hasBias)
                        mad(cCur, aPtr, l0bPtr, btAddr, mU16, kVal, 16, 0, false, true, false);
                    else
                        mad(cCur, aPtr, l0bPtr, mU16, kVal, 16, 0, false, false, true);
                }
                DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                curA = nxtA;
            }
            PipeBarrier<PIPE_M>();
            for (int32_t kb = 1; kb <= kbMax; kb += 2) {
                const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                if (kb + 2 <= kbMax) {
                    DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                    Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(kb + 2) * l1KbStep, kVal,
                                   mU16, sw, fw, dw);
                    DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                }
                DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                __ca__ half* const aPtr = curA ? l0aPtr1 : l0aPtr0;
                if (kb - 1 < owC1I32) {
                    mad(l0cPtr + static_cast<uint32_t>(kb - 1) * mTotal16, aPtr, l0bS1, mU16, kVal, 16, 0, false, false,
                        false);
                }
                if (kb < owC1I32) {
                    __cc__ float* const cCur = l0cPtr + static_cast<uint32_t>(kb) * mTotal16;
                    if (kb + 1 <= kbMax) {
                        mad(cCur, aPtr, l0bPtr, mU16, kVal, 16, 0, false, false, false);
                    } else {
                        if (hasBias)
                            mad(cCur, aPtr, l0bPtr, btAddr, mU16, kVal, 16, 0, false, true, false);
                        else
                            mad(cCur, aPtr, l0bPtr, mU16, kVal, 16, 0, false, false, true);
                    }
                }
                DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                curA = nxtA;
            }
            l0aSlot = curA;
            return;
        }
        const int32_t nbStepB = nbToKb * khFracB;
        for (int32_t kb = 0; kb <= kbMax; ++kb) {
            if (kb > 0)
                PipeBarrier<PIPE_M>();
            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
            if (kb < kbMax) {
                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1Base + static_cast<uint64_t>(kb + 1) * l1KbStep, kVal, mU16,
                               sw, fw, dw);
                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
            }
            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
            if (needWaitB) {
                DW_WAIT_EV2(HardEvent::MTE1_M, evBM1Wait == EVENT_ID4, EVENT_ID3, EVENT_ID4);
                needWaitB = false;
            }
            __ca__ half* const aPtr = curA ? l0aPtr1 : l0aPtr0;
            const int32_t nLo = kb - relMaxI32;
            const int32_t nHi = kb - relMinI32;
            int32_t nbFirst = 0, nbLast = -1;
            if (nbToKb == 1) {
                nbFirst = (nLo > 0) ? nLo : 0;
                nbLast = (nHi < owC1I32) ? nHi : (owC1I32 - 1);
            } else {
                nbFirst = (nLo > 0) ? ((nLo + 1) >> 1) : 0;
                const int32_t hiRaw = (nHi >= 0) ? (nHi >> 1) : -1;
                nbLast = (hiRaw < owC1I32) ? hiRaw : (owC1I32 - 1);
            }
            if (nbFirst <= nbLast) {
                __cc__ float* cPtr = l0cPtr + static_cast<uint32_t>(nbFirst) * mTotal16;
                int32_t kbBase = nbFirst * nbToKb + relMinI32;
                int32_t l0bOff = (kb - kbBase) * khFracB;
                for (int32_t nb = nbFirst; nb <= nbLast; ++nb) {
                    const int32_t kbFirstForNb = (kbBase > 0) ? kbBase : 0;
                    if (kb == kbFirstForNb) {
                        if (hasBias)
                            mad(cPtr, aPtr, l0bPtr + l0bOff, btAddr, mU16, kVal, 16, 0, false, true, false);
                        else
                            mad(cPtr, aPtr, l0bPtr + l0bOff, mU16, kVal, 16, 0, false, false, true);
                    } else {
                        mad(cPtr, aPtr, l0bPtr + l0bOff, mU16, kVal, 16, 0, false, false, false);
                    }
                    kbBase += nbToKb;
                    l0bOff -= nbStepB;
                    cPtr += mTotal16;
                }
            }
            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
            curA = nxtA;
        }
        l0aSlot = curA;
    }

    // 适用条件: IsSym (SymK in {3,5,7}), !offloadY, batchGroups==1, numChCore>=4, N>=2, H==OH, W==OW, H%16==0, 16<=H<=64, H*W<=65535, (wC1==2 || wC1%3!=0)
    // 核心数据流: 同 n 连续 G 通道 -> 1 条 Nd2Nz(nValue=G*H) 读入双缓冲 L1 -> Merged Load3D(l1H=G, m=G*H) 一次搬 G 通道入双缓冲 L0A (4x 减负) ->
    //           L0B 单缓冲常驻 G 通道的 N=32/48 交错权重跨全 N batch 复用 -> 每通道仅 4 次 mad(wC1==4: 2×N32 + 2×N48) 写入通道连续双缓冲 L0C ->
    //           1 条 Fixpipe(mSize=H, nSize=W, ndNum=G, srcNdStride=wC1*(H>>4), dstNdStride=H*W) 满速写回连续 GM（实测 1,854 GB/s，Fixpipe 次数砍至 1/G。）
    template <int32_t K>
    __aicore__ static inline void LoadChMergeL0B(__cb__ half* dst, __cbuf__ half* src, bool need48,
                                                 bool khMajor = false)
    {
        constexpr uint32_t OFF_21 = static_cast<uint32_t>(2 * K * 256);
        constexpr uint32_t OFF_W1 = static_cast<uint32_t>(3 * K * 256);
        constexpr uint32_t OFF_48 = static_cast<uint32_t>(4 * K * 256);
        constexpr uint8_t REP = static_cast<uint8_t>(K);
        const uint16_t s1 = khMajor ? 1U : static_cast<uint16_t>(K);
        const uint16_t s2 = khMajor ? 2U : static_cast<uint16_t>(2 * K);
        const uint16_t str = khMajor ? 3U : 1U;
        load_cbuf_to_cb(dst + 0U, src, s1, REP, str, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 256U, src, uint16_t(0), REP, str, 1, 0, false, addr_cal_mode_t(0));
        if (!need48) {
            // wC1==2: 槽 2..3 维持 [W2, W1] (N=32) 交错布局供 kb=1 单条 mad 一次性翻转全部两列
            load_cbuf_to_cb(dst + OFF_21 + 0U, src, s2, REP, str, 1, 0, false, addr_cal_mode_t(0));
            load_cbuf_to_cb(dst + OFF_21 + 256U, src, s1, REP, str, 1, 0, false, addr_cal_mode_t(0));
        } else {
            // wC1>=4: 槽 2 存单列 W2 (OFF_21)，槽 3 存单列 W1 (OFF_W1)，槽 4..6 存 [W2,W1,W0] (OFF_48)；
            // 0 字节 L0B 增量保住 G=3 63KiB 真双缓冲 L0B，同时满足硬件 UnitFlag 拆列 1:1 精确翻转。
            load_cbuf_to_cb(dst + OFF_21, src, s2, REP, str, 0, 0, false, addr_cal_mode_t(0));
            load_cbuf_to_cb(dst + OFF_W1, src, s1, REP, str, 0, 0, false, addr_cal_mode_t(0));
            load_cbuf_to_cb(dst + OFF_48 + 0U, src, s2, REP, str, 2, 0, false, addr_cal_mode_t(0));
            load_cbuf_to_cb(dst + OFF_48 + 256U, src, s1, REP, str, 2, 0, false, addr_cal_mode_t(0));
            load_cbuf_to_cb(dst + OFF_48 + 512U, src, uint16_t(0), REP, str, 2, 0, false, addr_cal_mode_t(0));
        }
    }

    // 四个宽度分形且只有一个批次组时，展开槽位切换。
    // - 适用条件：SymK in {3,5}, wC1==4, H%16==0, W%16==0, batchGroups==1, firstSubStart==0, lastSubEnd==1, 3-Slot L0A, totalIo<96MiB
    // - 核心优化：无 ChMergeWave 结构体(释 21 寄存器零栈溢出) + gCnt==3 零乘法完全展开 + 1-cycle Nd2Nz/load_cbuf_to_cb/copy_matrix_cc_to_gm
    //           + 硬件 UnitFlag(2/3+3) + 稳态 ND_PARA 零 PipeBarrier<PIPE_FIX>() 发射。
    template <int32_t BiasMode, int32_t SymK>
    __aicore__ __attribute__((noinline)) void RunAicChMergeW4Bg1(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                                 GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                                                                 GlobalTensor<float>& wsBias, int32_t maxG,
                                                                 bool oneWave, bool splitWave2)
    {
        if ASCEND_IS_AIC {
            const bool hasBias = (BiasMode < 0) ? (d.hasBias != 0) : (BiasMode != 0);
            constexpr uint16_t K_VAL = static_cast<uint16_t>(SymK * 16);
            constexpr uint16_t W_BLK_LEN = static_cast<uint16_t>(SymK * 48);
            constexpr uint64_t WMAT_ELEMS = static_cast<uint64_t>(SymK * 768);
            constexpr uint8_t PAD_VAL = static_cast<uint8_t>(SymK / 2);
            constexpr uint32_t OFF_21 = static_cast<uint32_t>(2 * SymK * 256);
            constexpr uint32_t OFF_W1 = static_cast<uint32_t>(3 * SymK * 256);
            constexpr uint32_t OFF_48 = static_cast<uint32_t>(4 * SymK * 256);
            constexpr uint32_t CH_L0B_ELEMS = static_cast<uint32_t>(7 * SymK * 256);
            constexpr uint32_t L0A_STEP = 10752U;
            const int32_t H = static_cast<int32_t>(d.h);
            const int32_t W = static_cast<int32_t>(d.w);
            const int32_t N = static_cast<int32_t>(d.n);
            const int32_t numCh = static_cast<int32_t>(cfg.numChCore);
            const uint16_t hU16 = static_cast<uint16_t>(H);
            const uint16_t wU16 = static_cast<uint16_t>(W);
            const uint32_t wU32 = static_cast<uint32_t>(W);
            const uint32_t h16 = static_cast<uint32_t>(H) * 16U;
            const uint32_t hKVal = static_cast<uint32_t>(H) * static_cast<uint32_t>(K_VAL);
            const uint32_t chL0cElems = 4U * h16;
            const int64_t plane = static_cast<int64_t>(H) * static_cast<int64_t>(W);
            const int64_t batchStep = d.c * plane;
            const uint64_t l1SlotBytes = ((static_cast<uint64_t>(maxG * 4 * H) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cSlotElems = static_cast<uint32_t>(maxG) * chL0cElems;
            const uint32_t grpL0bElems = static_cast<uint32_t>(maxG) * CH_L0B_ELEMS;
            const uint32_t grpBtElems = static_cast<uint32_t>(maxG) * 32U;
            const bool dblL0b = (2ULL * static_cast<uint64_t>(grpL0bElems) * 2ULL <= DecodeL0bBytes(d.tileWidth)) &&
                                (!hasBias || 2U * grpBtElems <= 256U);
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase =
                l1Alloc.Alloc<TPosition::B1, half>(static_cast<uint32_t>(static_cast<uint64_t>(numCh) * WMAT_ELEMS));
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(3U * L0A_STEP);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(dblL0b ? (2U * grpL0bElems) : grpL0bElems);
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l0a0 = l0aBase, l0a1 = l0aBase[L0A_STEP], l0a2 = l0aBase[2U * L0A_STEP];
            LocalTensor<float> l1BBase, btBase;
            uint64_t btBaseAddr = 0ULL;
            if (hasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::B1, float>(static_cast<uint32_t>(numCh) * 16U + 16U);
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                btBase = btAlloc.Alloc<TPosition::C2, float>(dblL0b ? (2U * grpBtElems) : grpBtElems);
                btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
            }
            __gm__ half* const xPtr = reinterpret_cast<__gm__ half*>(x);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);
            __cbuf__ half* const l1InPtr0 = reinterpret_cast<__cbuf__ half*>(l1In0.GetPhyAddr());
            __cbuf__ half* const l1InPtr1 = reinterpret_cast<__cbuf__ half*>(l1In1.GetPhyAddr());
            __cbuf__ half* const l1WPtr = reinterpret_cast<__cbuf__ half*>(l1WBase.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0aPtr1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __ca__ half* const l0aPtr2 = reinterpret_cast<__ca__ half*>(l0a2.GetPhyAddr());
            __cb__ half* const l0bPtr = reinterpret_cast<__cb__ half*>(l0bBase.GetPhyAddr());
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0cBase.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0cBase[l0cSlotElems].GetPhyAddr());
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblL0b)
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            LoadData3DParamsV2<half> l3p{};
            l3p.l1W = hU16;
            l3p.channelSize = 16;
            l3p.kExtension = K_VAL;
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = static_cast<uint8_t>(SymK);
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = PAD_VAL;
            l3p.padList[1] = PAD_VAL;
            // 极简双标量预取游标 (pfCi, pfN)，首 2 波立即入双缓冲 L1
            int32_t pfCi = 0;
            int32_t pfN = 0;
            {
                const int32_t g0 = MinI32(maxG, numCh);
                const uint16_t n0 = static_cast<uint16_t>(g0 * H);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr0, xPtr + cfg.cFirst * plane, uint8_t(0), uint16_t(1), n0, wU16,
                                                uint16_t(0), wU16, n0, uint16_t(1), uint16_t(0));
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                pfN = 1;
                if (pfN == N) {
                    pfN = 0;
                    pfCi += maxG;
                }
            }
            if (pfCi < numCh) {
                const int32_t g1 = MinI32(maxG, numCh - pfCi);
                const uint16_t n1 = static_cast<uint16_t>(g1 * H);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    l1InPtr1,
                    xPtr + static_cast<int64_t>(pfN) * batchStep + (cfg.cFirst + static_cast<int64_t>(pfCi)) * plane,
                    uint8_t(0), uint16_t(1), n1, wU16, uint16_t(0), wU16, n1, uint16_t(1), uint16_t(0));
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                ++pfN;
                if (pfN == N) {
                    pfN = 0;
                    pfCi += maxG;
                }
            }
            if (!cfg.aicOnly)
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            if (oneWave) {
                const uint16_t cntAll = static_cast<uint16_t>(numCh);
                DataCopy(l1WBase, wsW, DataCopyParams{1, static_cast<uint16_t>(cntAll * W_BLK_LEN), 0, 0});
                if (hasBias) {
                    if (cfg.aicOnly)
                        FillL1BiasRange(l1BBase, cfg.bAddr, cfg.cFirst, numCh);
                    else
                        DataCopy(l1BBase, wsBias, DataCopyParams{1, static_cast<uint16_t>(cntAll * 2U), 0, 0});
                }
            } else {
                DataCopy(l1WBase, wsW, DataCopyParams{1, W_BLK_LEN, 0, 0});
                if (hasBias)
                    DataCopy(l1BBase, wsBias, DataCopyParams{1, 2, 0, 0});
                if (numCh > 1) {
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                    const uint16_t cnt1 = static_cast<uint16_t>(MinI32(4, numCh) - 1);
                    DataCopy(l1WBase[WMAT_ELEMS], wsW[WMAT_ELEMS],
                             DataCopyParams{1, static_cast<uint16_t>(cnt1 * W_BLK_LEN), 0, 0});
                    if (hasBias)
                        DataCopy(l1BBase[16U], wsBias[16ULL],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt1 * 2U), 0, 0});
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            // 在 MTE2 等待 AIV 首波权重期间，空闲 MTE1/FIX 提前完成首波 FMAT 初始化、kb=0/3/1 装入 L0A 与 ND_PARA 设置
            const int32_t g0Init = MinI32(maxG, numCh);
            const uint16_t m0U16 = static_cast<uint16_t>(g0Init * H);
            const uint64_t l1KbStep0 = static_cast<uint64_t>(g0Init * H) * 16ULL;
            l3p.l1H = static_cast<uint16_t>(g0Init);
            l3p.mExtension = m0U16;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(l0a0, l1In0, l3p);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            Load3dSymFast<SymK>(l0aPtr1, l1InPtr0 + 3ULL * l1KbStep0, m0U16);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            Load3dSymFast<SymK>(l0aPtr2, l1InPtr0 + l1KbStep0, m0U16);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
            const uint16_t srcNd0 = (g0Init > 1) ? static_cast<uint16_t>(4 * (H >> 4)) : uint16_t(0);
            const uint16_t dstNd0 = (g0Init > 1) ? static_cast<uint16_t>(plane) : uint16_t(0);
            set_nd_para(static_cast<uint64_t>(g0Init) | (static_cast<uint64_t>(srcNd0) << 16) |
                        (static_cast<uint64_t>(dstNd0) << 32));
            PipeBarrier<PIPE_FIX>(); // RAW: 确保首波 ND_PARA 生效后再发射 copy_matrix_cc_to_gm
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            int32_t loadedWCh = oneWave ? numCh : MinI32(numCh, 4);
            int32_t waitedWCh = loadedWCh;
            int32_t nextWFlag = 2;
            uint32_t grpIdx = 0U;
            int32_t fmatGCnt = g0Init;
            int32_t ndParaGCnt = g0Init;
            bool preloadedWave0 = true;
            uint8_t l0aSlot = 0U;
            uint8_t bs = 0U;
            for (int32_t ciGrp = 0; ciGrp < numCh; ciGrp += maxG) {
                const int32_t ciEnd = MinI32(numCh, ciGrp + maxG);
                const int32_t gCnt = ciEnd - ciGrp;
                while (waitedWCh < ciEnd) {
                    if (loadedWCh == waitedWCh) {
                        const int32_t cb = loadedWCh;
                        const int32_t ce = (!splitWave2 || nextWFlag == 6) ? numCh : MinI32(numCh, cb + 4);
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nextWFlag));
                        const uint16_t cntW = static_cast<uint16_t>(ce - cb);
                        DataCopy(l1WBase[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                 wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                 DataCopyParams{1, static_cast<uint16_t>(cntW * W_BLK_LEN), 0, 0});
                        if (hasBias)
                            DataCopy(l1BBase[static_cast<uint32_t>(cb) * 16U],
                                     wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                     DataCopyParams{1, static_cast<uint16_t>(cntW * 2U), 0, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        loadedWCh = ce;
                        ++nextWFlag;
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    waitedWCh = loadedWCh;
                }
                const uint8_t curBSlot = dblL0b ? static_cast<uint8_t>(grpIdx & 1U) : 0U;
                DW_WAIT_EV2(HardEvent::M_MTE1, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                __cb__ half* const l0bCurPtr = l0bPtr + static_cast<uint32_t>(curBSlot) * grpL0bElems;
                const uint32_t btSlotOff = static_cast<uint32_t>(curBSlot) * grpBtElems;
                const uint64_t btCurAddr = btBaseAddr + static_cast<uint64_t>(btSlotOff) * 4ULL;
                for (int32_t g = 0; g < gCnt; ++g) {
                    LoadChMergeL0B<SymK>(l0bCurPtr + static_cast<uint32_t>(g) * CH_L0B_ELEMS,
                                         l1WPtr + static_cast<uint64_t>(ciGrp + g) * WMAT_ELEMS, true, cfg.aicOnly);
                    if (hasBias) {
                        auto bSrc = l1BBase[static_cast<uint32_t>(ciGrp + g) * 16U];
                        const uint32_t bDst = btSlotOff + static_cast<uint32_t>(g) * 32U;
                        DataCopy(btBase[bDst], bSrc, DataCopyParams{1, 1, 0, 0});
                        DataCopy(btBase[bDst + 16U], bSrc, DataCopyParams{1, 1, 0, 0});
                    }
                }
                DW_SET_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                ++grpIdx;
                // 仅 gCnt 变化时更新 ND_PARA（稳态全 N 零 PipeBarrier<PIPE_FIX>()。）
                if (gCnt != ndParaGCnt) {
                    if (ndParaGCnt > 0)
                        PipeBarrier<PIPE_FIX>(); // WAR: 确保旧 ND_PARA 下在途 Fixpipe 读毕 SPR
                    const uint16_t srcNd = (gCnt > 1) ? static_cast<uint16_t>(4 * (H >> 4)) : uint16_t(0);
                    const uint16_t dstNd = (gCnt > 1) ? static_cast<uint16_t>(plane) : uint16_t(0);
                    set_nd_para(static_cast<uint64_t>(gCnt) | (static_cast<uint64_t>(srcNd) << 16) |
                                (static_cast<uint64_t>(dstNd) << 32));
                    PipeBarrier<PIPE_FIX>(); // RAW: 确保新 ND_PARA 生效后再发射 copy_matrix_cc_to_gm
                    ndParaGCnt = gCnt;
                }
                const uint16_t mTotalU16 = static_cast<uint16_t>(gCnt * H);
                const uint64_t l1KbStep = static_cast<uint64_t>(gCnt * H) * 16ULL;
                l3p.l1H = static_cast<uint16_t>(gCnt);
                l3p.mExtension = mTotalU16;
                __gm__ half* yCur = yPtr + (cfg.cFirst + static_cast<int64_t>(ciGrp)) * plane;
                bool needWaitB = true;
                for (int32_t n = 0; n < N; ++n) {
                    __cbuf__ half* const l1BaseP = bs ? l1InPtr1 : l1InPtr0;
                    __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                    const uint8_t s0 = l0aSlot;
                    const uint8_t s1 = (s0 == 2U) ? 0U : static_cast<uint8_t>(s0 + 1U);
                    const uint8_t s2 = (s1 == 2U) ? 0U : static_cast<uint8_t>(s1 + 1U);
                    __ca__ half* const p0 = (s0 == 0U) ? l0aPtr0 : ((s0 == 1U) ? l0aPtr1 : l0aPtr2);
                    __ca__ half* const p1 = (s1 == 0U) ? l0aPtr0 : ((s1 == 1U) ? l0aPtr1 : l0aPtr2);
                    __ca__ half* const p2 = (s2 == 0U) ? l0aPtr0 : ((s2 == 1U) ? l0aPtr1 : l0aPtr2);
                    if (!preloadedWave0) {
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                        DW_WAIT_EV3(HardEvent::M_MTE1, s0);
                        if (fmatGCnt != gCnt) {
                            LoadData((s0 == 0U) ? l0a0 : ((s0 == 1U) ? l0a1 : l0a2), bs ? l1In1 : l1In0, l3p);
                            fmatGCnt = gCnt;
                        } else {
                            Load3dSymFast<SymK>(p0, l1BaseP, mTotalU16);
                        }
                        DW_SET_EV3(HardEvent::MTE1_M, s0);
                        DW_WAIT_EV3(HardEvent::M_MTE1, s1);
                        Load3dSymFast<SymK>(p1, l1BaseP + 3ULL * l1KbStep, mTotalU16);
                        DW_SET_EV3(HardEvent::MTE1_M, s1);
                        DW_WAIT_EV3(HardEvent::M_MTE1, s2);
                        Load3dSymFast<SymK>(p2, l1BaseP + l1KbStep, mTotalU16);
                        DW_SET_EV3(HardEvent::MTE1_M, s2);
                    } else {
                        preloadedWave0 = false;
                    }
                    DW_WAIT_EV3(HardEvent::MTE1_M, s0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    if (gCnt == 3) {
                        __cc__ float* const c0 = l0cPtr;
                        __cc__ float* const c1 = c0 + chL0cElems;
                        __cc__ float* const c2 = c1 + chL0cElems;
                        __cb__ half* const b0 = l0bCurPtr;
                        __cb__ half* const b1 = b0 + CH_L0B_ELEMS;
                        __cb__ half* const b2 = b1 + CH_L0B_ELEMS;
                        if (hasBias) {
                            mad(c0, p0, b0, btCurAddr, hU16, K_VAL, 32, 2U, false, true, false);
                            mad(c1, p0 + hKVal, b1, btCurAddr + 128ULL, hU16, K_VAL, 32, 2U, false, true, false);
                            mad(c2, p0 + 2U * hKVal, b2, btCurAddr + 256ULL, hU16, K_VAL, 32, 2U, false, true, false);
                        } else {
                            mad(c0, p0, b0, hU16, K_VAL, 32, 2U, false, false, true);
                            mad(c1, p0 + hKVal, b1, hU16, K_VAL, 32, 2U, false, false, true);
                            mad(c2, p0 + 2U * hKVal, b2, hU16, K_VAL, 32, 2U, false, false, true);
                        }
                        DW_SET_EV3(HardEvent::M_MTE1, s0);
                        DW_WAIT_EV3(HardEvent::M_MTE1, s0);
                        Load3dSymFast<SymK>(p0, l1BaseP + 2ULL * l1KbStep, mTotalU16);
                        DW_SET_EV3(HardEvent::MTE1_M, s0);
                        DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                        if (pfCi < numCh) {
                            const int32_t pfG = MinI32(maxG, numCh - pfCi);
                            const uint16_t nP = static_cast<uint16_t>(pfG * H);
                            DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                            copy_gm_to_cbuf_multi_nd2nz_b16(l1BaseP,
                                                            xPtr + static_cast<int64_t>(pfN) * batchStep +
                                                                (cfg.cFirst + static_cast<int64_t>(pfCi)) * plane,
                                                            uint8_t(0), uint16_t(1), nP, wU16, uint16_t(0), wU16, nP,
                                                            uint16_t(1), uint16_t(0));
                            DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                            ++pfN;
                            if (pfN == N) {
                                pfN = 0;
                                pfCi += maxG;
                            }
                        }
                        DW_WAIT_EV3(HardEvent::MTE1_M, s1);
                        if (hasBias) {
                            mad(c0 + 2U * h16, p1, b0 + OFF_21, btCurAddr, hU16, K_VAL, 16, 2U, false, true, false);
                            mad(c0 + 3U * h16, p1, b0 + OFF_W1, btCurAddr, hU16, K_VAL, 16, 2U, false, true, false);
                            mad(c1 + 2U * h16, p1 + hKVal, b1 + OFF_21, btCurAddr + 128ULL, hU16, K_VAL, 16, 2U, false,
                                true, false);
                            mad(c1 + 3U * h16, p1 + hKVal, b1 + OFF_W1, btCurAddr + 128ULL, hU16, K_VAL, 16, 2U, false,
                                true, false);
                            mad(c2 + 2U * h16, p1 + 2U * hKVal, b2 + OFF_21, btCurAddr + 256ULL, hU16, K_VAL, 16, 2U,
                                false, true, false);
                            mad(c2 + 3U * h16, p1 + 2U * hKVal, b2 + OFF_W1, btCurAddr + 256ULL, hU16, K_VAL, 16, 2U,
                                false, true, false);
                        } else {
                            mad(c0 + 2U * h16, p1, b0 + OFF_21, hU16, K_VAL, 16, 2U, false, false, true);
                            mad(c0 + 3U * h16, p1, b0 + OFF_W1, hU16, K_VAL, 16, 2U, false, false, true);
                            mad(c1 + 2U * h16, p1 + hKVal, b1 + OFF_21, hU16, K_VAL, 16, 2U, false, false, true);
                            mad(c1 + 3U * h16, p1 + hKVal, b1 + OFF_W1, hU16, K_VAL, 16, 2U, false, false, true);
                            mad(c2 + 2U * h16, p1 + 2U * hKVal, b2 + OFF_21, hU16, K_VAL, 16, 2U, false, false, true);
                            mad(c2 + 3U * h16, p1 + 2U * hKVal, b2 + OFF_W1, hU16, K_VAL, 16, 2U, false, false, true);
                        }
                        DW_SET_EV3(HardEvent::M_MTE1, s1);
                        PipeBarrier<PIPE_M>();
                        DW_WAIT_EV3(HardEvent::MTE1_M, s2);
                        mad(c0, p2, b0 + OFF_21, hU16, K_VAL, 16, 3U, false, false, false);
                        mad(c0 + h16, p2, b0, hU16, K_VAL, 32, 2U, false, false, false);
                        mad(c1, p2 + hKVal, b1 + OFF_21, hU16, K_VAL, 16, 3U, false, false, false);
                        mad(c1 + h16, p2 + hKVal, b1, hU16, K_VAL, 32, 2U, false, false, false);
                        mad(c2, p2 + 2U * hKVal, b2 + OFF_21, hU16, K_VAL, 16, 3U, false, false, false);
                        mad(c2 + h16, p2 + 2U * hKVal, b2, hU16, K_VAL, 32, 2U, false, false, false);
                        DW_SET_EV3(HardEvent::M_MTE1, s2);
                        PipeBarrier<PIPE_M>();
                        DW_WAIT_EV3(HardEvent::MTE1_M, s0);
                        mad(c0 + h16, p0, b0 + OFF_48, hU16, K_VAL, 48, 3U, false, false, false);
                        mad(c1 + h16, p0 + hKVal, b1 + OFF_48, hU16, K_VAL, 48, 3U, false, false, false);
                        mad(c2 + h16, p0 + 2U * hKVal, b2 + OFF_48, hU16, K_VAL, 48, 3U, false, false, false);
                        DW_SET_EV3(HardEvent::M_MTE1, s0);
                    } else {
                        {
                            __cc__ float* cG = l0cPtr;
                            __ca__ half* aG = p0;
                            __cb__ half* bG = l0bCurPtr;
                            uint64_t btG = btCurAddr;
                            for (int32_t g = 0; g < gCnt; ++g) {
                                if (hasBias)
                                    mad(cG, aG, bG, btG, hU16, K_VAL, 32, 2U, false, true, false);
                                else
                                    mad(cG, aG, bG, hU16, K_VAL, 32, 2U, false, false, true);
                                cG += chL0cElems;
                                aG += hKVal;
                                bG += CH_L0B_ELEMS;
                                btG += 128ULL;
                            }
                        }
                        DW_SET_EV3(HardEvent::M_MTE1, s0);
                        DW_WAIT_EV3(HardEvent::M_MTE1, s0);
                        Load3dSymFast<SymK>(p0, l1BaseP + 2ULL * l1KbStep, mTotalU16);
                        DW_SET_EV3(HardEvent::MTE1_M, s0);
                        DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                        if (pfCi < numCh) {
                            const int32_t pfG = MinI32(maxG, numCh - pfCi);
                            const uint16_t nP = static_cast<uint16_t>(pfG * H);
                            DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                            copy_gm_to_cbuf_multi_nd2nz_b16(l1BaseP,
                                                            xPtr + static_cast<int64_t>(pfN) * batchStep +
                                                                (cfg.cFirst + static_cast<int64_t>(pfCi)) * plane,
                                                            uint8_t(0), uint16_t(1), nP, wU16, uint16_t(0), wU16, nP,
                                                            uint16_t(1), uint16_t(0));
                            DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                            ++pfN;
                            if (pfN == N) {
                                pfN = 0;
                                pfCi += maxG;
                            }
                        }
                        DW_WAIT_EV3(HardEvent::MTE1_M, s1);
                        {
                            __cc__ float* cG = l0cPtr + 2U * h16;
                            __ca__ half* aG = p1;
                            __cb__ half* bG = l0bCurPtr;
                            uint64_t btG = btCurAddr;
                            for (int32_t g = 0; g < gCnt; ++g) {
                                if (hasBias) {
                                    mad(cG, aG, bG + OFF_21, btG, hU16, K_VAL, 16, 2U, false, true, false);
                                    mad(cG + h16, aG, bG + OFF_W1, btG, hU16, K_VAL, 16, 2U, false, true, false);
                                } else {
                                    mad(cG, aG, bG + OFF_21, hU16, K_VAL, 16, 2U, false, false, true);
                                    mad(cG + h16, aG, bG + OFF_W1, hU16, K_VAL, 16, 2U, false, false, true);
                                }
                                cG += chL0cElems;
                                aG += hKVal;
                                bG += CH_L0B_ELEMS;
                                btG += 128ULL;
                            }
                        }
                        DW_SET_EV3(HardEvent::M_MTE1, s1);
                        PipeBarrier<PIPE_M>();
                        DW_WAIT_EV3(HardEvent::MTE1_M, s2);
                        {
                            __cc__ float* cG = l0cPtr;
                            __ca__ half* aG = p2;
                            __cb__ half* bG = l0bCurPtr;
                            for (int32_t g = 0; g < gCnt; ++g) {
                                mad(cG, aG, bG + OFF_21, hU16, K_VAL, 16, 3U, false, false, false);
                                mad(cG + h16, aG, bG, hU16, K_VAL, 32, 2U, false, false, false);
                                cG += chL0cElems;
                                aG += hKVal;
                                bG += CH_L0B_ELEMS;
                            }
                        }
                        DW_SET_EV3(HardEvent::M_MTE1, s2);
                        PipeBarrier<PIPE_M>();
                        DW_WAIT_EV3(HardEvent::MTE1_M, s0);
                        {
                            __cc__ float* cG = l0cPtr + h16;
                            __ca__ half* aG = p0;
                            __cb__ half* bG = l0bCurPtr + OFF_48;
                            for (int32_t g = 0; g < gCnt; ++g) {
                                mad(cG, aG, bG, hU16, K_VAL, 48, 3U, false, false, false);
                                cG += chL0cElems;
                                aG += hKVal;
                                bG += CH_L0B_ELEMS;
                            }
                        }
                        DW_SET_EV3(HardEvent::M_MTE1, s0);
                    }
                    l0aSlot = s1;
                    if (n + 1 == N) {
                        DW_SET_EV2(HardEvent::M_MTE1, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                    }
                    copy_matrix_cc_to_gm(yCur, l0cPtr, uint8_t(0), wU16, hU16, wU32, hU16, uint8_t(3),
                                         QuantMode_t::F322F16, uint8_t(0), false, true);
                    yCur += batchStep;
                    if (loadedWCh == waitedWCh && loadedWCh < numCh) {
                        const int32_t pfNeedW = (pfCi >= numCh) ? numCh : (pfCi + maxG);
                        if (pfNeedW > loadedWCh) {
                            const int32_t cb = loadedWCh;
                            const int32_t ce = (!splitWave2 || nextWFlag == 6) ? numCh : MinI32(numCh, cb + 4);
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nextWFlag));
                            const uint16_t cntW = static_cast<uint16_t>(ce - cb);
                            DataCopy(l1WBase[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                     wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                     DataCopyParams{1, static_cast<uint16_t>(cntW * W_BLK_LEN), 0, 0});
                            if (hasBias)
                                DataCopy(l1BBase[static_cast<uint32_t>(cb) * 16U],
                                         wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                         DataCopyParams{1, static_cast<uint16_t>(cntW * 2U), 0, 0});
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            loadedWCh = ce;
                            ++nextWFlag;
                        }
                    }
                    bs ^= 1U;
                }
            }
            if (waitedWCh < loadedWCh) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                waitedWCh = loadedWCh;
            }
            while (loadedWCh < numCh) {
                const int32_t cb = loadedWCh;
                const int32_t ce = (!splitWave2 || nextWFlag == 6) ? numCh : MinI32(numCh, cb + 4);
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nextWFlag));
                loadedWCh = ce;
                ++nextWFlag;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblL0b)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        }
    }

    struct ChMergeWave {
        int64_t ciGrp, ciEnd, bg, nOff, aLo, aHi;
        bool valid;
    };

    __aicore__ static inline void SeekChMergeWave(ChMergeWave& cw, const LeanCfg& cfg, int64_t maxGI64)
    {
        while (cw.ciGrp < cfg.numChCore) {
            cw.ciEnd = MinI64(cfg.numChCore, cw.ciGrp + maxGI64);
            while (cw.bg < cfg.batchGroups) {
                const int64_t lo = (cw.ciGrp == 0 && cw.bg < cfg.firstSubStart) ? 1 : cw.ciGrp;
                const int64_t hi =
                    (cw.ciEnd == cfg.numChCore && cw.bg >= cfg.lastSubEnd) ? (cfg.numChCore - 1) : cw.ciEnd;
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

    __aicore__ static inline void NextChMergeWave(ChMergeWave& cw, const LeanCfg& cfg, int64_t maxGI64)
    {
        if (!cw.valid)
            return;
        ++cw.nOff;
        if (cw.nOff < cfg.batchChunk)
            return;
        cw.nOff = 0;
        ++cw.bg;
        SeekChMergeWave(cw, cfg, maxGI64);
    }

    __aicore__ static inline void PrefetchChMergeWave(ChMergeWave& pfW, const LeanCfg& cfg, int64_t maxGI64, uint8_t bs,
                                                      const LocalTensor<half>& l1Cur, const GlobalTensor<half>& xGm,
                                                      int64_t H, int64_t W, int64_t plane, int64_t batchStep)
    {
        DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
        if (pfW.valid) {
            const int32_t pfG = static_cast<int32_t>(pfW.aHi - pfW.aLo);
            const int64_t pfN = pfW.bg * cfg.batchChunk + pfW.nOff;
            Nd2NzParams npP{};
            npP.ndNum = 1;
            npP.nValue = static_cast<uint16_t>(pfG * H);
            npP.dValue = static_cast<uint16_t>(W);
            npP.srcDValue = static_cast<uint16_t>(W);
            npP.dstNzC0Stride = static_cast<uint16_t>(pfG * H);
            npP.dstNzNStride = 1;
            DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
            DataCopy(l1Cur, xGm[pfN * batchStep + (cfg.cFirst + pfW.aLo) * plane], npP);
            DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
            NextChMergeWave(pfW, cfg, maxGI64);
        }
    }

    // RowFold2 (layoutMode=34) AIC Direct-Aligned 2-Row Folding Cube 专核 v2（1 条 LoadData 整组入 L0B + 5-Pass 无分支外层 g + 后置权重预取）：
    // - 适用条件：FP16, S=1, D=1, K in {3,5}, P=K/2, W%16==8, H%2==0, (wC1%3)!=0 (覆盖 W=40,56,88,104...)
    // - 核心数据流：[H,W] 原地视作 [H/2, 2*W] 32B对齐 Nd2Nz -> 全 wC1 块一次性 Load3D(K=48) 常驻 L0A -> 立刻释放 L1 预取下下波 X ->
    //   5-Pass 零冲突全满宽 MMAD (仅 4 次 PipeBarrier<PIPE_M>()，M==3 零分支展开) -> 1 条 32B对齐 Fixpipe(ndNum=G) 满速写回 GM
    __aicore__ static inline void LoadRf2L0BFast(__cb__ half* dst, __cbuf__ half* src)
    {
        load_cbuf_to_cb(dst + 0U, src, 3, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 256U, src, 6, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 6U * 256U, src, 0, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 7U * 256U, src, 3, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 12U * 256U, src, 0, 3, 1, 2, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 13U * 256U, src, 3, 3, 1, 2, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 14U * 256U, src, 6, 3, 1, 2, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 21U * 256U, src, 0, 3, 1, 2, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 22U * 256U, src, 9, 3, 1, 2, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 23U * 256U, src, 6, 3, 1, 2, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 30U * 256U, src, 16, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 31U * 256U, src, 22, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 36U * 256U, src, 12, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 37U * 256U, src, 22, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 42U * 256U, src, 13, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 43U * 256U, src, 23, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 48U * 256U, src, 13, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 49U * 256U, src, 29, 3, 1, 1, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 54U * 256U, src, 19, 3, 1, 0, 0, false, addr_cal_mode_t(0));
        load_cbuf_to_cb(dst + 57U * 256U, src, 26, 3, 1, 0, 0, false, addr_cal_mode_t(0));
    }

    struct Rf2Wave {
        int32_t ci;
        int32_t bg;
        int32_t bOff;
        bool valid;
    };

    __aicore__ static inline void NextRf2Wave(Rf2Wave& w, const LeanCfg& cfg, int32_t bWave)
    {
        if (!w.valid)
            return;
        w.bOff += bWave;
        if (w.bOff < static_cast<int32_t>(cfg.batchChunk))
            return;
        w.bOff = 0;
        ++w.bg;
        const int32_t bgLim = (w.ci == static_cast<int32_t>(cfg.numChCore) - 1) ? static_cast<int32_t>(cfg.lastSubEnd)
                                                                                : static_cast<int32_t>(cfg.batchGroups);
        if (w.bg < bgLim)
            return;
        ++w.ci;
        if (w.ci >= static_cast<int32_t>(cfg.numChCore)) {
            w.valid = false;
            return;
        }
        w.bg = 0;
    }

    __aicore__ static inline void LoadRf2InWave(const Rf2Wave& w, const LeanCfg& cfg, int32_t bWave, uint8_t bs,
                                                __cbuf__ half* l1DstP, __gm__ half* xPtr, int64_t H2, int64_t W2,
                                                int64_t plane, int64_t batchStep)
    {
        const int32_t bCnt = MinI32(bWave, static_cast<int32_t>(cfg.batchChunk) - w.bOff);
        const int64_t n0 = static_cast<int64_t>(w.bg) * cfg.batchChunk + static_cast<int64_t>(w.bOff);
        const int64_t cAbs = cfg.cFirst + static_cast<int64_t>(w.ci);
        const uint16_t nVal = static_cast<uint16_t>(H2);
        const uint16_t dVal = static_cast<uint16_t>(W2);
        const uint16_t dstC0 = static_cast<uint16_t>(bCnt * static_cast<int32_t>(H2));
        const uint64_t l1BStep = static_cast<uint64_t>(H2) * 16ULL;
        __gm__ half* xCur = xPtr + n0 * batchStep + cAbs * plane;
        DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
        for (int32_t b = 0; b < bCnt; ++b) {
            copy_gm_to_cbuf_multi_nd2nz_b16(l1DstP + static_cast<uint64_t>(b) * l1BStep, xCur, uint8_t(0), uint16_t(1),
                                            nVal, dVal, uint16_t(0), dVal, dstC0, uint16_t(1), uint16_t(0));
            xCur += batchStep;
        }
        DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
    }

    // 零 spill 极轻专核：W==56 (wC1==7), bWave==2, bg==1, N%2==0, 双套 5-Slot L0A + 双缓冲 L0B
    // RowFold2 W==56 bWave==2 零 spill 专核（10-Slot 零重载环形 L0A + 通道内提前 L0B 预装）
    // - 适用条件：d.w==56 && bWave==2 && (batchChunk&1)==0 && 10*aKb<=64KiB && 2*60KiB<=L0B
    // - 核心调度：
    //   1) 10 槽环形 L0A：每波 7 块分 Early-Retire E={kb0,kb2,kb5}（Pass 4 结束释放）与 Late-Retire L={kb3,kb6,kb1,kb4}（Pass 5 结束释放）；
    //      下一波前 3 块 E' 直接落入 w-2 释放空槽，中 3 块 {kb3,kb6,kb1} 在上波 Pass 4 完即装，仅末块 kb4 等上波 Pass 5 后与本波 Pass 1+3+4 重叠装入，零波内排空。
    //   2) 通道内异步预装下通道 L0B：wi==0 触发 MTE2 预取 wsW[ci+1]->l1W[nwSlot]，在 chWaves 末波前由 MTE1 异步 LoadRf2L0BFast 装入 l0b[nwSlot]，消除换通道阻塞。
    // RowFold2-S2 AIC 1-MAD 全宽引擎（W%16==8, S=2, K=3, P=1）：
    // 单条 LoadData3D(channelSize=2W, fw=2, K=4W) + 单条 mad(M, 4W, Npad) + 5级全双缓冲 Ping-Pong，零 PIPE_M 屏障。
    __aicore__ __attribute__((noinline)) void RunAicRowFold2S2(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                               GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                                                               GlobalTensor<float>& wsBias, int32_t bWave)
    {
        if ASCEND_IS_AIC {
            const int32_t numCh = static_cast<int32_t>(cfg.numChCore);
            if (numCh <= 0)
                return;
            const bool hasBias = (d.hasBias != 0);
            const int32_t nWavesPerBg =
                static_cast<int32_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(bWave));
            const int32_t totalWavesPerCh = static_cast<int32_t>(cfg.batchGroups) * nWavesPerBg;
            const int32_t firstWbBeg = static_cast<int32_t>(cfg.firstSubStart) * nWavesPerBg;
            const int32_t lastWbEnd = static_cast<int32_t>(cfg.lastSubEnd) * nWavesPerBg;
            const int64_t H2 = d.h >> 1;
            const int64_t W2 = d.w << 1;
            const int64_t ohPad2 = ((H2 + 15) / 16) * 16;
            const int64_t xPlane = d.h * d.w;
            const int64_t xBatchStep = d.c * xPlane;
            const int64_t xWaveStep = static_cast<int64_t>(bWave) * xBatchStep;
            const int64_t yPlane = H2 * d.ow;
            const int64_t yBatchStep = d.c * yPlane;
            const int64_t yWaveStep = static_cast<int64_t>(bWave) * yBatchStep;
            const uint16_t h2U16 = static_cast<uint16_t>(H2);
            const uint16_t w2U16 = static_cast<uint16_t>(W2);
            const uint16_t owU16 = static_cast<uint16_t>(d.ow);
            const uint32_t owU32 = static_cast<uint32_t>(d.ow);
            const uint16_t dstC0U16 = static_cast<uint16_t>(bWave * static_cast<int32_t>(H2));
            const uint16_t mTotalU16 = static_cast<uint16_t>(bWave * static_cast<int32_t>(ohPad2));
            const uint16_t kValU16 = static_cast<uint16_t>(W2 << 1);
            const uint16_t owC1U16 = static_cast<uint16_t>(cfg.owC1);
            const uint16_t nPadU16 = static_cast<uint16_t>(cfg.owC1 << 4);
            const uint16_t wMatFrac = static_cast<uint16_t>(cfg.wMatFrac);
            const uint32_t wMatElems = static_cast<uint32_t>(cfg.wMatElems);
            const uint16_t wMatBlks = static_cast<uint16_t>(cfg.wMatFrac * 16);
            const uint64_t l1BStep = static_cast<uint64_t>(H2) * 16ULL;
            const uint64_t l1SlotBytes =
                ((static_cast<uint64_t>(bWave * (W2 >> 4) * H2) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t aSlotElems = static_cast<uint32_t>(mTotalU16) * static_cast<uint32_t>(kValU16);
            const bool dblL0a = (2ULL * static_cast<uint64_t>(aSlotElems) * 2ULL <= 65536ULL);
            const uint32_t l0cSlotElems = static_cast<uint32_t>(mTotalU16) * static_cast<uint32_t>(nPadU16);
            const uint32_t h16 = static_cast<uint32_t>(ohPad2) * 16U;

            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(2U * wMatElems);
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(dblL0a ? (2U * aSlotElems) : aSlotElems);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(2U * wMatElems);
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[wMatElems];
            LocalTensor<float> l1BBase, l1B0, l1B1, btBase;
            uint64_t btBaseAddr = 0ULL;
            if (hasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::C1, float>(32U);
                l1B0 = l1BBase;
                l1B1 = l1BBase[16U];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                btBase = btAlloc.Alloc<TPosition::C2, float>(2U * static_cast<uint32_t>(nPadU16));
                btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
            }
            __cbuf__ half* const l1InPtr0 = reinterpret_cast<__cbuf__ half*>(l1In0.GetPhyAddr());
            __cbuf__ half* const l1InPtr1 = reinterpret_cast<__cbuf__ half*>(l1In1.GetPhyAddr());
            __cbuf__ half* const l1WPtr0 = reinterpret_cast<__cbuf__ half*>(l1W0.GetPhyAddr());
            __cbuf__ half* const l1WPtr1 = reinterpret_cast<__cbuf__ half*>(l1W1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0aBase.GetPhyAddr());
            __ca__ half* const l0aPtr1 = dblL0a ? (l0aPtr0 + aSlotElems) : l0aPtr0;
            __cb__ half* const l0bPtr0 = reinterpret_cast<__cb__ half*>(l0bBase.GetPhyAddr());
            __cb__ half* const l0bPtr1 = l0bPtr0 + wMatElems;
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0cBase.GetPhyAddr());
            __cc__ float* const l0cPtr1 = l0cPtr0 + l0cSlotElems;
            __gm__ half* const xPtr = reinterpret_cast<__gm__ half*>(x);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);

            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (dblL0a)
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);

            const bool fusedFixNd = (bWave == 1) || (yBatchStep <= DwLimit::kMaxField16);
            set_nd_para((bWave > 1 && fusedFixNd)
                            ? (static_cast<uint64_t>(bWave) | (static_cast<uint64_t>(ohPad2 >> 4) << 16) |
                               (static_cast<uint64_t>(yBatchStep) << 32))
                            : 1ULL);
            PipeBarrier<PIPE_FIX>(); // RAW: 确保 ND_PARA 生效

            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = static_cast<uint16_t>(bWave);
            l3p.l1W = h2U16;
            l3p.channelSize = w2U16;
            l3p.kExtension = kValU16;
            l3p.mExtension = mTotalU16;
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = 2;
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = 1;
            l3p.padList[1] = static_cast<uint8_t>(ohPad2 - H2);

            int32_t pfCi = 0;
            int32_t pfRem = ((numCh == 1) ? lastWbEnd : totalWavesPerCh) - firstWbBeg;
            __gm__ half* pfChX = xPtr + cfg.cFirst * xPlane;
            __gm__ half* pfX = pfChX + static_cast<int64_t>(firstWbBeg) * xWaveStep;

            // Prologue: 预取前 2 波 X 入 l1In0/1 + 通道 0 权重入 l0b0
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            for (int32_t b = 0; b < bWave; ++b) {
                copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr0 + static_cast<uint64_t>(b) * l1BStep,
                                                pfX + static_cast<int64_t>(b) * xBatchStep, uint8_t(0), uint16_t(1),
                                                h2U16, w2U16, uint16_t(0), w2U16, dstC0U16, uint16_t(1), uint16_t(0));
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            if (--pfRem == 0) {
                if (++pfCi < numCh) {
                    pfChX += xPlane;
                    pfX = pfChX;
                    pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                }
            } else {
                pfX += xWaveStep;
            }
            if (pfCi < numCh) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                for (int32_t b = 0; b < bWave; ++b) {
                    copy_gm_to_cbuf_multi_nd2nz_b16(
                        l1InPtr1 + static_cast<uint64_t>(b) * l1BStep, pfX + static_cast<int64_t>(b) * xBatchStep,
                        uint8_t(0), uint16_t(1), h2U16, w2U16, uint16_t(0), w2U16, dstC0U16, uint16_t(1), uint16_t(0));
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                if (--pfRem == 0) {
                    if (++pfCi < numCh) {
                        pfChX += xPlane;
                        pfX = pfChX;
                        pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                    }
                } else {
                    pfX += xWaveStep;
                }
            }
            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            DataCopy(l1W0, wsW, DataCopyParams{1, wMatBlks, 0, 0});
            if (hasBias)
                DataCopy(l1B0, wsBias, DataCopyParams{1, 2U, 0, 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            load_cbuf_to_cb(l0bPtr0, l1WPtr0, 0, wMatFrac, 1, 0, 0, false, addr_cal_mode_t(0));
            if (hasBias) {
                for (uint16_t ni = 0U; ni < owC1U16; ++ni)
                    DataCopy(btBase[static_cast<uint32_t>(ni) * 16U], l1B0, DataCopyParams{1, 1, 0, 0});
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);

            __gm__ half* yCh = yPtr + cfg.cFirst * yPlane;
            uint8_t bs = 0U;
            for (int32_t ci = 0; ci < numCh; ++ci) {
                const uint8_t wSlot = static_cast<uint8_t>(ci & 1);
                __cb__ half* const bG = wSlot ? l0bPtr1 : l0bPtr0;
                const uint64_t btG =
                    hasBias ? (btBaseAddr + (wSlot ? (static_cast<uint64_t>(nPadU16) * 4ULL) : 0ULL)) : 0ULL;
                const int32_t wbBeg = (ci == 0) ? firstWbBeg : 0;
                const int32_t wbEnd = (ci == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                const int32_t chWaves = wbEnd - wbBeg;
                const int32_t l0bPreloadWi = (chWaves >= 2) ? (chWaves - 2) : 0;
                __gm__ half* yCur = yCh + static_cast<int64_t>(wbBeg) * yWaveStep;
                yCh += yPlane;
                for (int32_t wi = 0; wi < chWaves; ++wi) {
                    const uint8_t aSlot = dblL0a ? bs : 0U;
                    __cbuf__ half* const l1BaseP = bs ? l1InPtr1 : l1InPtr0;
                    __ca__ half* const aPtr = aSlot ? l0aPtr1 : l0aPtr0;
                    __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;

                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::M_MTE1, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                    LoadData(aSlot ? l0aBase[aSlotElems] : l0aBase, bs ? l1In1 : l1In0, l3p);
                    DW_SET_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                    DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);

                    if (pfCi < numCh) {
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                        for (int32_t b = 0; b < bWave; ++b) {
                            copy_gm_to_cbuf_multi_nd2nz_b16(l1BaseP + static_cast<uint64_t>(b) * l1BStep,
                                                            pfX + static_cast<int64_t>(b) * xBatchStep, uint8_t(0),
                                                            uint16_t(1), h2U16, w2U16, uint16_t(0), w2U16, dstC0U16,
                                                            uint16_t(1), uint16_t(0));
                        }
                        DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                        if (--pfRem == 0) {
                            if (++pfCi < numCh) {
                                pfChX += xPlane;
                                pfX = pfChX;
                                pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                            }
                        } else {
                            pfX += xWaveStep;
                        }
                    }
                    if (wi == 0 && ci + 1 < numCh) {
                        const int32_t nCi = ci + 1;
                        const uint8_t nwSlot = static_cast<uint8_t>(nCi & 1);
                        if (nCi < 6)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nCi));
                        else if (nCi == 6)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(6);
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                        DataCopy(nwSlot ? l1W1 : l1W0,
                                 wsW[static_cast<uint64_t>(nCi) * static_cast<uint64_t>(wMatElems)],
                                 DataCopyParams{1, wMatBlks, 0, 0});
                        if (hasBias)
                            DataCopy(nwSlot ? l1B1 : l1B0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                     DataCopyParams{1, 2U, 0, 0});
                        DW_SET_EV2(HardEvent::MTE2_MTE1, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                    }
                    if (wi == l0bPreloadWi && ci + 1 < numCh) {
                        const uint8_t nwSlot = static_cast<uint8_t>((ci + 1) & 1);
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                        DW_WAIT_EV2(HardEvent::M_MTE1, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                        load_cbuf_to_cb(nwSlot ? l0bPtr1 : l0bPtr0, nwSlot ? l1WPtr1 : l1WPtr0, 0, wMatFrac, 1, 0, 0,
                                        false, addr_cal_mode_t(0));
                        if (hasBias) {
                            auto bCh = nwSlot ? l1B1 : l1B0;
                            const uint32_t bDst = nwSlot ? static_cast<uint32_t>(nPadU16) : 0U;
                            for (uint16_t ni = 0U; ni < owC1U16; ++ni)
                                DataCopy(btBase[bDst + static_cast<uint32_t>(ni) * 16U], bCh,
                                         DataCopyParams{1, 1, 0, 0});
                        }
                        DW_SET_EV2(HardEvent::MTE1_M, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                        DW_SET_EV2(HardEvent::MTE1_MTE2, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                    }

                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                    if (wi == 0)
                        DW_WAIT_EV2(HardEvent::MTE1_M, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                    if (hasBias) {
                        mad(l0cPtr, aPtr, bG, btG, mTotalU16, kValU16, nPadU16, 0, false, true, false);
                    } else {
                        mad(l0cPtr, aPtr, bG, mTotalU16, kValU16, nPadU16, 0, false, false, true);
                    }
                    DW_SET_EV2(HardEvent::M_MTE1, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                    if (wi == chWaves - 1)
                        DW_SET_EV2(HardEvent::M_MTE1, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                    DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);

                    DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (fusedFixNd) {
                        copy_matrix_cc_to_gm(yCur, l0cPtr, uint8_t(0), owU16, h2U16, owU32, mTotalU16, uint8_t(0),
                                             QuantMode_t::F322F16, uint8_t(0), false, true);
                    } else {
                        for (int32_t b = 0; b < bWave; ++b) {
                            copy_matrix_cc_to_gm(yCur + static_cast<int64_t>(b) * yBatchStep,
                                                 l0cPtr + static_cast<uint32_t>(b) * h16, uint8_t(0), owU16, h2U16,
                                                 owU32, mTotalU16, uint8_t(0), QuantMode_t::F322F16, uint8_t(0), false,
                                                 true);
                        }
                    }
                    DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    yCur += yWaveStep;
                    bs ^= 1U;
                }
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (dblL0a)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    // RowFold112 编译期展开 srcStride=1 L0B 散射装填器（零 GM 标量读，与 AIV 唯一分形表同源）
    template <int32_t Mode, int32_t G, int32_t Idx>
    __aicore__ static inline void EmitRf112LoadStep(__cb__ half* dst, __cbuf__ half* src)
    {
        if constexpr (Idx < Dw2dRf112Plan<Mode>::SPEC.loads.n[G]) {
            constexpr uint32_t dstFr = static_cast<uint32_t>(Dw2dRf112Plan<Mode>::SPEC.loads.g[G][Idx].dstFr);
            constexpr uint16_t srcFr = static_cast<uint16_t>(Dw2dRf112Plan<Mode>::SPEC.loads.g[G][Idx].srcFr);
            constexpr uint8_t rep = Dw2dRf112Plan<Mode>::SPEC.loads.g[G][Idx].rep;
            load_cbuf_to_cb(dst + dstFr * 256U, src, srcFr, rep, 1U, 0U, 0U, false, addr_cal_mode_t(0));
            EmitRf112LoadStep<Mode, G, Idx + 1>(dst, src);
        }
    }

    // RowFold112 AIC 统一 3-MAD 全宽引擎（Mode 0=W28K3 K=176, 1=W28K5 K=240, 2=W56K3 K=240）：
    // 2x24KiB K-group L0A Ping-Pong + 分组早释放 L0B (M_MTE1 ID2/3/4) + 双槽 112KiB L0C，零 PIPE_M 屏障。
    template <int32_t Mode>
    __aicore__ __attribute__((noinline)) void RunAicRowFold112(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                               GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                                                               GlobalTensor<float>& wsBias, int32_t bWave)
    {
        if ASCEND_IS_AIC {
            const int32_t numCh = static_cast<int32_t>(cfg.numChCore);
            if (numCh <= 0)
                return;
            const bool hasBias = (d.hasBias != 0);
            constexpr int32_t FOLD = Dw2dRf112Spec<Mode>::FOLD;
            constexpr uint32_t WSFR = static_cast<uint32_t>(Dw2dRf112Spec<Mode>::WSFR);
            constexpr uint32_t WS_ELEMS = WSFR * 256U;
            constexpr uint16_t WS_BLKS = static_cast<uint16_t>(WSFR * 16U);
            constexpr uint16_t G0K = (Mode == 0) ? 64U : 96U;
            constexpr uint16_t G1K = 48U;
            constexpr uint16_t G2K = (Mode == 0) ? 64U : 96U;
            constexpr uint16_t G0C1 = (Mode == 0) ? 2U : 3U;
            constexpr uint16_t G1C1 = (Mode == 0) ? 3U : 1U;
            constexpr uint16_t G2C1 = (Mode == 0) ? 2U : 3U;
            constexpr uint16_t G0FW = 2U;
            constexpr uint16_t G1FW = (Mode == 0) ? 1U : 3U;
            constexpr uint16_t G2FW = 2U;
            constexpr uint32_t G0_L0B_E = static_cast<uint32_t>(G0K) * 112U;
            constexpr uint32_t G1_L0B_E = static_cast<uint32_t>(G1K) * 112U;
            constexpr uint32_t G2_L0B_E = static_cast<uint32_t>(G2K) * 112U;
            constexpr uint32_t TOT_L0B_E = G0_L0B_E + G1_L0B_E + G2_L0B_E;

            const int32_t nWavesPerBg =
                static_cast<int32_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(bWave));
            const int32_t totalWavesPerCh = static_cast<int32_t>(cfg.batchGroups) * nWavesPerBg;
            const int32_t firstWbBeg = static_cast<int32_t>(cfg.firstSubStart) * nWavesPerBg;
            const int32_t lastWbEnd = static_cast<int32_t>(cfg.lastSubEnd) * nWavesPerBg;
            const int64_t Hf = d.h / FOLD;
            const int64_t ohPad = ((Hf + 15) / 16) * 16;
            const int64_t plane = d.h * d.w;
            const int64_t batchStep = d.c * plane;
            const int64_t waveStep = static_cast<int64_t>(bWave) * batchStep;
            const uint16_t hfU16 = static_cast<uint16_t>(Hf);
            const uint16_t dstC0U16 = static_cast<uint16_t>(bWave * static_cast<int32_t>(Hf));
            const uint16_t mTotalU16 = static_cast<uint16_t>(bWave * static_cast<int32_t>(ohPad));
            const uint32_t h16 = static_cast<uint32_t>(ohPad) * 16U;
            const uint64_t l1BStep = static_cast<uint64_t>(Hf) * 16ULL;
            const uint64_t l1KbStep = static_cast<uint64_t>(dstC0U16) * 16ULL;
            const uint64_t l1SlotBytes = ((static_cast<uint64_t>(bWave * 7 * Hf) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t aSlotElems = static_cast<uint32_t>(mTotalU16) * static_cast<uint32_t>(G0K);
            const uint32_t l0cSlotElems = static_cast<uint32_t>(mTotalU16) * 112U;
            const bool fusedNdX =
                (bWave > 1 && batchStep <= DwLimit::kMaxField16 && l1BStep <= DwLimit::kMaxWideField16);
            const uint16_t bwU16 = static_cast<uint16_t>(bWave);
            const uint16_t bsU16 = fusedNdX ? static_cast<uint16_t>(batchStep) : uint16_t(0);
            const uint16_t l1BsU16 = fusedNdX ? static_cast<uint16_t>(l1BStep) : uint16_t(0);

            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(2U * WS_ELEMS);
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(2U * aSlotElems);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(TOT_L0B_E);
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[WS_ELEMS];
            LocalTensor<float> l1BBase, l1B0, l1B1, btBase;
            uint64_t btBaseAddr = 0ULL;
            if (hasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::C1, float>(32U);
                l1B0 = l1BBase;
                l1B1 = l1BBase[16U];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                btBase = btAlloc.Alloc<TPosition::C2, float>(224U); // 2 * 112 floats (双槽按 wSlot 切分)
                btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
            }
            __cbuf__ half* const l1InPtr0 = reinterpret_cast<__cbuf__ half*>(l1In0.GetPhyAddr());
            __cbuf__ half* const l1InPtr1 = reinterpret_cast<__cbuf__ half*>(l1In1.GetPhyAddr());
            __cbuf__ half* const l1WPtr0 = reinterpret_cast<__cbuf__ half*>(l1W0.GetPhyAddr());
            __cbuf__ half* const l1WPtr1 = reinterpret_cast<__cbuf__ half*>(l1W1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0aBase.GetPhyAddr());
            __ca__ half* const l0aPtr1 = l0aPtr0 + aSlotElems;
            __cb__ half* const l0bPtr0 = reinterpret_cast<__cb__ half*>(l0bBase.GetPhyAddr());
            __cb__ half* const l0bPtr1 = l0bPtr0 + G0_L0B_E;
            __cb__ half* const l0bPtr2 = l0bPtr1 + G1_L0B_E;
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0cBase.GetPhyAddr());
            __cc__ float* const l0cPtr1 = l0cPtr0 + l0cSlotElems;
            __gm__ half* const xPtr = reinterpret_cast<__gm__ half*>(x);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);

            // 硬件事件（全在 0..4，零碰撞）：
            // MTE1_MTE2 / MTE2_MTE1: ID0/1=l1In[0/1], ID2/3=l1W[0/1]
            // M_MTE1 / MTE1_M: ID0/1=l0a[0/1], ID2=l0bG0(+bt), ID3=l0bG1, ID4=l0bG2
            // M_FIX / FIX_M: ID0/1=l0c[0/1]
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);

            const bool fusedFixNd = (bWave == 1) || (batchStep <= DwLimit::kMaxField16);
            set_nd_para((bWave > 1 && fusedFixNd)
                            ? (static_cast<uint64_t>(bWave) | (static_cast<uint64_t>(ohPad >> 4) << 16) |
                               (static_cast<uint64_t>(batchStep) << 32))
                            : 1ULL);
            PipeBarrier<PIPE_FIX>(); // RAW: 确保 ND_PARA 生效

            // 显式零初始化三组 LoadData3DParamsV2，不留脏字段
            LoadData3DParamsV2<half> p0{}, p1{}, p2{};
            p0.l1H = static_cast<uint16_t>(bWave);
            p0.l1W = hfU16;
            p0.channelSize = G0C1 * 16U;
            p0.kExtension = G0K;
            p0.mExtension = mTotalU16;
            p0.strideH = 1;
            p0.strideW = 1;
            p0.filterH = 1;
            p0.filterW = G0FW;
            p0.dilationFilterH = 1;
            p0.dilationFilterW = 1;
            p0.padList[0] = 0;
            p0.padList[1] = static_cast<uint8_t>(ohPad - Hf + 1);

            p1.l1H = static_cast<uint16_t>(bWave);
            p1.l1W = hfU16;
            p1.channelSize = G1C1 * 16U;
            p1.kExtension = G1K;
            p1.mExtension = mTotalU16;
            p1.strideH = 1;
            p1.strideW = 1;
            p1.filterH = 1;
            p1.filterW = G1FW;
            p1.dilationFilterH = 1;
            p1.dilationFilterW = 1;
            p1.padList[0] = (Mode == 0) ? 0 : 1;
            p1.padList[1] = static_cast<uint8_t>(ohPad - Hf + ((Mode == 0) ? 0 : 1));

            p2.l1H = static_cast<uint16_t>(bWave);
            p2.l1W = hfU16;
            p2.channelSize = G2C1 * 16U;
            p2.kExtension = G2K;
            p2.mExtension = mTotalU16;
            p2.strideH = 1;
            p2.strideW = 1;
            p2.filterH = 1;
            p2.filterW = G2FW;
            p2.dilationFilterH = 1;
            p2.dilationFilterW = 1;
            p2.padList[0] = 1;
            p2.padList[1] = static_cast<uint8_t>(ohPad - Hf);

            int32_t pfCi = 0;
            int32_t pfRem = ((numCh == 1) ? lastWbEnd : totalWavesPerCh) - firstWbBeg;
            __gm__ half* pfChX = xPtr + cfg.cFirst * plane;
            __gm__ half* pfX = pfChX + static_cast<int64_t>(firstWbBeg) * waveStep;

            // Prologue: 预取前 2 波 X 入 l1In0/1 + 通道 0 紧凑权重入 l1W0
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            if (fusedNdX) {
                copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr0, pfX, uint8_t(0), bwU16, hfU16, 112U, bsU16, 112U, dstC0U16,
                                                uint16_t(1), l1BsU16);
            } else {
                for (int32_t b = 0; b < bWave; ++b) {
                    copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr0 + static_cast<uint64_t>(b) * l1BStep,
                                                    pfX + static_cast<int64_t>(b) * batchStep, uint8_t(0), uint16_t(1),
                                                    hfU16, 112U, uint16_t(0), 112U, dstC0U16, uint16_t(1), uint16_t(0));
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            if (--pfRem == 0) {
                if (++pfCi < numCh) {
                    pfChX += plane;
                    pfX = pfChX;
                    pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                }
            } else {
                pfX += waveStep;
            }
            if (pfCi < numCh) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                if (fusedNdX) {
                    copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr1, pfX, uint8_t(0), bwU16, hfU16, 112U, bsU16, 112U,
                                                    dstC0U16, uint16_t(1), l1BsU16);
                } else {
                    for (int32_t b = 0; b < bWave; ++b) {
                        copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr1 + static_cast<uint64_t>(b) * l1BStep,
                                                        pfX + static_cast<int64_t>(b) * batchStep, uint8_t(0),
                                                        uint16_t(1), hfU16, 112U, uint16_t(0), 112U, dstC0U16,
                                                        uint16_t(1), uint16_t(0));
                    }
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                if (--pfRem == 0) {
                    if (++pfCi < numCh) {
                        pfChX += plane;
                        pfX = pfChX;
                        pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                    }
                } else {
                    pfX += waveStep;
                }
            }
            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            DataCopy(l1W0, wsW, DataCopyParams{1U, WS_BLKS, 0U, 0U});
            if (hasBias)
                DataCopy(l1B0, wsBias, DataCopyParams{1U, 2U, 0U, 0U});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            __gm__ half* yCh = yPtr + cfg.cFirst * plane;
            uint8_t bs = 0U;
            uint8_t ks = 0U;
            for (int32_t ci = 0; ci < numCh; ++ci) {
                const uint8_t wSlot = static_cast<uint8_t>(ci & 1);
                const uint8_t nwSlot = wSlot ^ 1U;
                if (ci + 1 < numCh) {
                    const int32_t nCi = ci + 1;
                    if (nCi < 6)
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nCi));
                    else if (nCi == 6)
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(6);
                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                    DataCopy(nwSlot ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * static_cast<uint64_t>(WS_ELEMS)],
                             DataCopyParams{1U, WS_BLKS, 0U, 0U});
                    if (hasBias)
                        DataCopy(nwSlot ? l1B1 : l1B0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                 DataCopyParams{1U, 2U, 0U, 0U});
                    DW_SET_EV2(HardEvent::MTE2_MTE1, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                }
                DW_WAIT_EV2(HardEvent::MTE2_MTE1, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                __cbuf__ half* const l1WCur = wSlot ? l1WPtr1 : l1WPtr0;
                const uint64_t btG = hasBias ? (btBaseAddr + (wSlot ? 448ULL : 0ULL)) : 0ULL;
                const int32_t wbBeg = (ci == 0) ? firstWbBeg : 0;
                const int32_t wbEnd = (ci == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                const int32_t chWaves = wbEnd - wbBeg;
                __gm__ half* yCur = yCh + static_cast<int64_t>(wbBeg) * waveStep;
                yCh += plane;
                for (int32_t wi = 0; wi < chWaves; ++wi) {
                    const bool firstW = (wi == 0);
                    const bool lastW = (wi == chWaves - 1);
                    auto l1Cur = bs ? l1In1 : l1In0;
                    __cbuf__ half* const l1BaseP = bs ? l1InPtr1 : l1InPtr0;
                    __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);

                    // Group 0
                    {
                        const uint8_t s = ks;
                        DW_WAIT_EV2(HardEvent::M_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (firstW) {
                            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                            EmitRf112LoadStep<Mode, 0, 0>(l0bPtr0, l1WCur);
                            if (hasBias) {
                                auto bCh = wSlot ? l1B1 : l1B0;
                                const uint32_t bDst = wSlot ? 112U : 0U;
                                for (uint32_t ni = 0U; ni < 7U; ++ni)
                                    DataCopy(btBase[bDst + ni * 16U], bCh, DataCopyParams{1U, 1U, 0U, 0U});
                            }
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
                        }
                        LoadData(s ? l0aBase[aSlotElems] : l0aBase, l1Cur, p0);
                        DW_SET_EV2(HardEvent::MTE1_M, s != 0U, EVENT_ID0, EVENT_ID1);
                        DW_WAIT_EV2(HardEvent::MTE1_M, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (firstW)
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
                        if (hasBias)
                            mad(l0cPtr, s ? l0aPtr1 : l0aPtr0, l0bPtr0, btG, mTotalU16, G0K, 112U, 0, false, true,
                                false);
                        else
                            mad(l0cPtr, s ? l0aPtr1 : l0aPtr0, l0bPtr0, mTotalU16, G0K, 112U, 0, false, false, true);
                        DW_SET_EV2(HardEvent::M_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (lastW)
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                        ks ^= 1U;
                    }
                    // Group 1
                    {
                        const uint8_t s = ks;
                        DW_WAIT_EV2(HardEvent::M_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (firstW) {
                            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                            EmitRf112LoadStep<Mode, 1, 0>(l0bPtr1, l1WCur);
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
                        }
                        LoadData(s ? l0aBase[aSlotElems] : l0aBase, l1Cur[static_cast<uint64_t>(G0C1) * l1KbStep], p1);
                        DW_SET_EV2(HardEvent::MTE1_M, s != 0U, EVENT_ID0, EVENT_ID1);
                        DW_WAIT_EV2(HardEvent::MTE1_M, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (firstW)
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
                        // 910B 硬件约束：同一 L0C 连续累加当分形数 (M/16)*(N/16)<10 时须插入 PIPE_M 屏障（N=112 => M==16 时 1*7=7<10）
                        if (mTotalU16 < 32U)
                            PipeBarrier<PIPE_M>();
                        mad(l0cPtr, s ? l0aPtr1 : l0aPtr0, l0bPtr1, mTotalU16, G1K, 112U, 0, false, false, false);
                        DW_SET_EV2(HardEvent::M_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (lastW)
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                        ks ^= 1U;
                    }
                    // Group 2
                    {
                        const uint8_t s = ks;
                        DW_WAIT_EV2(HardEvent::M_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (firstW) {
                            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                            EmitRf112LoadStep<Mode, 2, 0>(l0bPtr2, l1WCur);
                            DW_SET_EV2(HardEvent::MTE1_MTE2, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
                        }
                        LoadData(s ? l0aBase[aSlotElems] : l0aBase,
                                 l1Cur[static_cast<uint64_t>(G0C1 + G1C1) * l1KbStep], p2);
                        DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                        DW_SET_EV2(HardEvent::MTE1_M, s != 0U, EVENT_ID0, EVENT_ID1);
                        DW_WAIT_EV2(HardEvent::MTE1_M, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (firstW)
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                        if (mTotalU16 < 32U)
                            PipeBarrier<PIPE_M>();
                        mad(l0cPtr, s ? l0aPtr1 : l0aPtr0, l0bPtr2, mTotalU16, G2K, 112U, 0, false, false, false);
                        DW_SET_EV2(HardEvent::M_MTE1, s != 0U, EVENT_ID0, EVENT_ID1);
                        if (lastW)
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                        ks ^= 1U;
                    }
                    if (pfCi < numCh) {
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                        if (fusedNdX) {
                            copy_gm_to_cbuf_multi_nd2nz_b16(l1BaseP, pfX, uint8_t(0), bwU16, hfU16, 112U, bsU16, 112U,
                                                            dstC0U16, uint16_t(1), l1BsU16);
                        } else {
                            for (int32_t b = 0; b < bWave; ++b) {
                                copy_gm_to_cbuf_multi_nd2nz_b16(l1BaseP + static_cast<uint64_t>(b) * l1BStep,
                                                                pfX + static_cast<int64_t>(b) * batchStep, uint8_t(0),
                                                                uint16_t(1), hfU16, 112U, uint16_t(0), 112U, dstC0U16,
                                                                uint16_t(1), uint16_t(0));
                            }
                        }
                        DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                        if (--pfRem == 0) {
                            if (++pfCi < numCh) {
                                pfChX += plane;
                                pfX = pfChX;
                                pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                            }
                        } else {
                            pfX += waveStep;
                        }
                    }
                    DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (fusedFixNd) {
                        copy_matrix_cc_to_gm(yCur, l0cPtr, uint8_t(0), 112U, hfU16, 112U, mTotalU16, uint8_t(0),
                                             QuantMode_t::F322F16, uint8_t(0), false, true);
                    } else {
                        for (int32_t b = 0; b < bWave; ++b) {
                            copy_matrix_cc_to_gm(yCur + static_cast<int64_t>(b) * batchStep,
                                                 l0cPtr + static_cast<uint32_t>(b) * h16, uint8_t(0), 112U, hfU16, 112U,
                                                 mTotalU16, uint8_t(0), QuantMode_t::F322F16, uint8_t(0), false, true);
                        }
                    }
                    DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    yCur += waveStep;
                    bs ^= 1U;
                }
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    template <bool HasBias>
    __aicore__ __attribute__((noinline)) void RunAicRowFold2W56(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                                GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                                                                GlobalTensor<float>& wsBias)
    {
        if ASCEND_IS_AIC {
            constexpr uint32_t RF2_WMAT_ELEMS = 32U * 256U;
            constexpr uint16_t RF2_WMAT_BLKS = 512U;
            constexpr uint32_t RF2_CH_L0B = 60U * 256U;
            constexpr uint16_t RF2_K_VAL = 48U;
            constexpr uint16_t W2_U16 = 112U;
            constexpr uint32_t W2_U32 = 112U;
            constexpr uint32_t B_S32_0 = 0U;
            constexpr uint32_t B_S32_END = 6U * 256U;
            constexpr uint32_t B_S48 = 12U * 256U;
            constexpr uint32_t B_S48_MID = 21U * 256U;
            constexpr uint32_t B_EO32_0 = 30U * 256U;
            constexpr uint32_t B_EO32 = 36U * 256U;
            constexpr uint32_t B_OE32 = 42U * 256U;
            constexpr uint32_t B_OE32_END = 48U * 256U;
            constexpr uint32_t B_EO16_LST = 54U * 256U;
            constexpr uint32_t B_OE16_C0 = 57U * 256U;
            const int32_t numCh = static_cast<int32_t>(cfg.numChCore);
            if (numCh <= 0) {
                return;
            }
            const int32_t nWavesPerBg = static_cast<int32_t>(cfg.batchChunk >> 1);
            const int32_t totalWavesPerCh = static_cast<int32_t>(cfg.batchGroups) * nWavesPerBg;
            const int32_t firstWbBeg = static_cast<int32_t>(cfg.firstSubStart) * nWavesPerBg;
            const int32_t lastWbEnd = static_cast<int32_t>(cfg.lastSubEnd) * nWavesPerBg;
            const int64_t H2 = d.h >> 1;
            const int64_t ohPad2 = ((H2 + 15) / 16) * 16;
            const int64_t plane = d.h * 56;
            const int64_t batchStep = d.c * plane;
            const int64_t batchStep2 = batchStep << 1;
            const uint16_t h2U16 = static_cast<uint16_t>(H2);
            const uint16_t dstC0U16 = static_cast<uint16_t>(H2 << 1);
            const uint16_t mTotalU16 = static_cast<uint16_t>(ohPad2 << 1);
            const uint32_t h16 = static_cast<uint32_t>(ohPad2) * 16U;
            const uint32_t m16 = static_cast<uint32_t>(mTotalU16) * 16U;
            const uint32_t aKb = static_cast<uint32_t>(mTotalU16) * 48U;
            const uint32_t c1 = m16, c2 = 2U * m16, c3 = 3U * m16, c4 = 4U * m16, c5 = 5U * m16, c6 = 6U * m16;
            const uint64_t l1BStep = static_cast<uint64_t>(H2) * 16ULL;
            const uint64_t l1KbStep = l1BStep << 1;
            const uint64_t l1SlotBytes = ((static_cast<uint64_t>(14 * H2) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cSlotElems = 7U * m16;
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(2U * RF2_WMAT_ELEMS);
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(10U * aKb);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(2U * RF2_CH_L0B);
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[RF2_WMAT_ELEMS];
            LocalTensor<float> l1BBase, l1B0, l1B1, btBase;
            uint64_t btBaseAddr = 0ULL;
            if constexpr (HasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::C1, float>(48U);
                l1B0 = l1BBase;
                l1B1 = l1BBase[16U];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                btBase = btAlloc.Alloc<TPosition::C2, float>(96U);
                btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0cBase.GetPhyAddr());
            __cc__ float* const l0cPtr1 = l0cPtr0 + l0cSlotElems;
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0aBase.GetPhyAddr());
            __ca__ half* aTab[17];
            for (uint32_t k = 0U; k < 10U; ++k)
                aTab[k] = l0aPtr0 + k * aKb;
            for (uint32_t k = 0U; k < 7U; ++k)
                aTab[10U + k] = aTab[k];
            __cb__ half* const l0bPtr0 = reinterpret_cast<__cb__ half*>(l0bBase.GetPhyAddr());
            __cb__ half* const l0bPtr1 = l0bPtr0 + RF2_CH_L0B;
            __cbuf__ half* const l1InPtr0 = reinterpret_cast<__cbuf__ half*>(l1In0.GetPhyAddr());
            __cbuf__ half* const l1InPtr1 = reinterpret_cast<__cbuf__ half*>(l1In1.GetPhyAddr());
            __cbuf__ half* const l1WPtr0 = reinterpret_cast<__cbuf__ half*>(l1W0.GetPhyAddr());
            __cbuf__ half* const l1WPtr1 = reinterpret_cast<__cbuf__ half*>(l1W1.GetPhyAddr());
            __gm__ half* const xPtr = reinterpret_cast<__gm__ half*>(x);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);
            // 硬件事件分配（全在 0..5，零碰撞）：
            // - MTE1_MTE2: ID0/1=l1In0/1, ID2/3=l1W0/1
            // - MTE2_MTE1: ID0/1=l1In0/1, ID2/3=l1W0/1
            // - M_MTE1:    ID0/1=E(w) 释放(Pass4后), ID2/3=L(w) 释放(Pass5后), ID4/5=L0B[0/1] 释放
            // - MTE1_M:    ID0/1=前6块(A+B)就绪,     ID2/3=末块kb4(C)就绪,     ID4/5=L0B[0/1] 就绪
            // - M_FIX/FIX_M: ID0/1=l0c0/1
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1); // E(prev) 初始就绪供 w=0 Phase B 消费
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3); // L(prev) 初始就绪供 w=0 Phase C 消费
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            const bool fusedFixNd = (batchStep <= DwLimit::kMaxField16);
            // 循环外单次设定 ND_PARA，消除热循环内分支与 PipeBarrier<PIPE_FIX>()
            set_nd_para(fusedFixNd ? (2ULL | (static_cast<uint64_t>(ohPad2 >> 4) << 16) |
                                      (static_cast<uint64_t>(batchStep) << 32))
                                   : 1ULL);
            PipeBarrier<PIPE_FIX>(); // RAW: 确保 ND_PARA 生效
            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = 2;
            l3p.l1W = h2U16;
            l3p.channelSize = 16;
            l3p.kExtension = RF2_K_VAL;
            l3p.mExtension = mTotalU16;
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = 3;
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = 1;
            l3p.padList[1] = static_cast<uint8_t>(1U + static_cast<uint32_t>(ohPad2 - H2));
            int32_t pfCi = 0;
            int32_t pfRem = ((numCh == 1) ? lastWbEnd : totalWavesPerCh) - firstWbBeg;
            __gm__ half* pfChX = xPtr + cfg.cFirst * plane;
            __gm__ half* pfX = pfChX + static_cast<int64_t>(firstWbBeg) * batchStep2;
            // Prologue: 预取前 2 波 X 入 l1In0/l1In1 + 预取并直接装入通道 0 权重至 l0bPtr0
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr0, pfX, uint8_t(0), uint16_t(1), h2U16, W2_U16, uint16_t(0), W2_U16,
                                            dstC0U16, uint16_t(1), uint16_t(0));
            copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr0 + l1BStep, pfX + batchStep, uint8_t(0), uint16_t(1), h2U16, W2_U16,
                                            uint16_t(0), W2_U16, dstC0U16, uint16_t(1), uint16_t(0));
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            if (--pfRem == 0) {
                if (++pfCi < numCh) {
                    pfChX += plane;
                    pfX = pfChX;
                    pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                }
            } else {
                pfX += batchStep2;
            }
            if (pfCi < numCh) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr1, pfX, uint8_t(0), uint16_t(1), h2U16, W2_U16, uint16_t(0),
                                                W2_U16, dstC0U16, uint16_t(1), uint16_t(0));
                copy_gm_to_cbuf_multi_nd2nz_b16(l1InPtr1 + l1BStep, pfX + batchStep, uint8_t(0), uint16_t(1), h2U16,
                                                W2_U16, uint16_t(0), W2_U16, dstC0U16, uint16_t(1), uint16_t(0));
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                if (--pfRem == 0) {
                    if (++pfCi < numCh) {
                        pfChX += plane;
                        pfX = pfChX;
                        pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                    }
                } else {
                    pfX += batchStep2;
                }
            }
            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            DataCopy(l1W0, wsW, DataCopyParams{1, RF2_WMAT_BLKS, 0, 0});
            if constexpr (HasBias)
                DataCopy(l1B0, wsBias, DataCopyParams{1, 2U, 0, 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            LoadRf2L0BFast(l0bPtr0, l1WPtr0);
            if constexpr (HasBias) {
                DataCopy(btBase[0U], l1B0, DataCopyParams{1, 1, 0, 0});
                DataCopy(btBase[16U], l1B0, DataCopyParams{1, 1, 0, 0});
                DataCopy(btBase[32U], l1B0, DataCopyParams{1, 1, 0, 0});
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            __gm__ half* yCh = yPtr + cfg.cFirst * plane;
            uint8_t bs = 0U;
            uint32_t ringH = 0U;
            bool fmatDone = false;
            for (int32_t ci = 0; ci < numCh; ++ci) {
                const uint8_t wSlot = static_cast<uint8_t>(ci & 1);
                __cb__ half* const bG = wSlot ? l0bPtr1 : l0bPtr0;
                const uint64_t btG = HasBias ? (btBaseAddr + (wSlot ? 192ULL : 0ULL)) : 0ULL;
                const int32_t wbBeg = (ci == 0) ? firstWbBeg : 0;
                const int32_t wbEnd = (ci == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                const int32_t chWaves = wbEnd - wbBeg;
                const int32_t l0bPreloadWi = (chWaves >= 2) ? (chWaves - 2) : 0;
                __gm__ half* yCur = yCh + static_cast<int64_t>(wbBeg) * batchStep2;
                yCh += plane;
                for (int32_t wi = 0; wi < chWaves; ++wi) {
                    const uint8_t prevBs = bs ^ 1U;
                    __cbuf__ half* const l1BaseP = bs ? l1InPtr1 : l1InPtr0;
                    __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                    __ca__ half* const a0 = aTab[ringH + 0U]; // kb=0 (E: Pass1, Pass4)
                    __ca__ half* const a2 = aTab[ringH + 1U]; // kb=2 (E: Pass3, Pass4)
                    __ca__ half* const a5 = aTab[ringH + 2U]; // kb=5 (E: Pass3, Pass4)
                    __ca__ half* const a3 = aTab[ringH + 3U]; // kb=3 (L: Pass1, Pass4, Pass5)
                    __ca__ half* const a6 = aTab[ringH + 4U]; // kb=6 (L: Pass1, Pass5)
                    __ca__ half* const a1 = aTab[ringH + 5U]; // kb=1 (L: Pass2, Pass5)
                    __ca__ half* const a4 = aTab[ringH + 6U]; // kb=4 (L: Pass2, Pass5)
                    // Phase A: 装入本波前 3 块 E={kb0,kb2,kb5}；因 MTE1 FIFO 排在上波 Phase C (已等 L(w-2)) 之后，槽位已安全空闲
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (!fmatDone) {
                        LoadData(l0aBase, l1In0, l3p);
                        fmatDone = true;
                    } else {
                        Load3dSymFast<3>(a0, l1BaseP, mTotalU16);
                    }
                    Load3dSymFast<3>(a2, l1BaseP + 2ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(a5, l1BaseP + 5ULL * l1KbStep, mTotalU16);
                    // Phase B: 等上波 Pass 4 释放 E(w-1) 后装入 {kb3,kb6,kb1}，释放信号供本波 Pass 1+3+4 全速启动
                    DW_WAIT_EV2(HardEvent::M_MTE1, prevBs != 0U, EVENT_ID0, EVENT_ID1);
                    Load3dSymFast<3>(a3, l1BaseP + 3ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(a6, l1BaseP + 6ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(a1, l1BaseP + 1ULL * l1KbStep, mTotalU16);
                    DW_SET_EV2(HardEvent::MTE1_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    // Phase C: 等上波 Pass 5 释放 L(w-1) 后装入末块 kb4（与本波 Pass 1+3+4 的 9 条 mad 完全重叠），立即释放 l1In[bs]
                    DW_WAIT_EV2(HardEvent::M_MTE1, prevBs != 0U, EVENT_ID2, EVENT_ID3);
                    Load3dSymFast<3>(a4, l1BaseP + 4ULL * l1KbStep, mTotalU16);
                    DW_SET_EV2(HardEvent::MTE1_M, bs != 0U, EVENT_ID2, EVENT_ID3);
                    DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (pfCi < numCh) {
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                        copy_gm_to_cbuf_multi_nd2nz_b16(l1BaseP, pfX, uint8_t(0), uint16_t(1), h2U16, W2_U16,
                                                        uint16_t(0), W2_U16, dstC0U16, uint16_t(1), uint16_t(0));
                        copy_gm_to_cbuf_multi_nd2nz_b16(l1BaseP + l1BStep, pfX + batchStep, uint8_t(0), uint16_t(1),
                                                        h2U16, W2_U16, uint16_t(0), W2_U16, dstC0U16, uint16_t(1),
                                                        uint16_t(0));
                        DW_SET_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                        if (--pfRem == 0) {
                            if (++pfCi < numCh) {
                                pfChX += plane;
                                pfX = pfChX;
                                pfRem = (pfCi == numCh - 1) ? lastWbEnd : totalWavesPerCh;
                            }
                        } else {
                            pfX += batchStep2;
                        }
                    }
                    // 尽早预取下通道权重至 L1，并在末波前异步 LoadRf2L0BFast 装入备用 L0B[nwSlot] 隐藏换通道延迟
                    if (wi == 0 && ci + 1 < numCh) {
                        const int32_t nCi = ci + 1;
                        const uint8_t nwSlot = static_cast<uint8_t>(nCi & 1);
                        if (nCi < 6)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nCi));
                        else if (nCi == 6)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(6);
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                        DataCopy(nwSlot ? l1W1 : l1W0,
                                 wsW[static_cast<uint64_t>(nCi) * static_cast<uint64_t>(RF2_WMAT_ELEMS)],
                                 DataCopyParams{1, RF2_WMAT_BLKS, 0, 0});
                        if constexpr (HasBias)
                            DataCopy(nwSlot ? l1B1 : l1B0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                     DataCopyParams{1, 2U, 0, 0});
                        DW_SET_EV2(HardEvent::MTE2_MTE1, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                    }
                    if (wi == l0bPreloadWi && ci + 1 < numCh) {
                        const uint8_t nwSlot = static_cast<uint8_t>((ci + 1) & 1);
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                        DW_WAIT_EV2(HardEvent::M_MTE1, nwSlot != 0U, EVENT_ID4, EVENT_ID5);
                        LoadRf2L0BFast(nwSlot ? l0bPtr1 : l0bPtr0, nwSlot ? l1WPtr1 : l1WPtr0);
                        if constexpr (HasBias) {
                            auto bCh = nwSlot ? l1B1 : l1B0;
                            const uint32_t bDst = nwSlot ? 48U : 0U;
                            DataCopy(btBase[bDst], bCh, DataCopyParams{1, 1, 0, 0});
                            DataCopy(btBase[bDst + 16U], bCh, DataCopyParams{1, 1, 0, 0});
                            DataCopy(btBase[bDst + 32U], bCh, DataCopyParams{1, 1, 0, 0});
                        }
                        DW_SET_EV2(HardEvent::MTE1_M, nwSlot != 0U, EVENT_ID4, EVENT_ID5);
                        DW_SET_EV2(HardEvent::MTE1_MTE2, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                    }
                    // Cube 5 Pass：Pass 1 + Pass 3 + Pass 4 消费前 6 块并立即释放 E(w)={a0,a2,a5}；Pass 2 + Pass 5 消费 kb4 并释放 L(w)
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::MTE1_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (wi == 0) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, wSlot != 0U, EVENT_ID4, EVENT_ID5);
                    }
                    if constexpr (HasBias) {
                        mad(l0cPtr, a0, bG + B_S32_0, btG, mTotalU16, RF2_K_VAL, 32, 0, false, true, false);
                        mad(l0cPtr + c2, a3, bG + B_S48_MID, btG, mTotalU16, RF2_K_VAL, 48, 0, false, true, false);
                        mad(l0cPtr + c5, a6, bG + B_S32_END, btG, mTotalU16, RF2_K_VAL, 32, 0, false, true, false);
                    } else {
                        mad(l0cPtr, a0, bG + B_S32_0, mTotalU16, RF2_K_VAL, 32, 0, false, false, true);
                        mad(l0cPtr + c2, a3, bG + B_S48_MID, mTotalU16, RF2_K_VAL, 48, 0, false, false, true);
                        mad(l0cPtr + c5, a6, bG + B_S32_END, mTotalU16, RF2_K_VAL, 32, 0, false, false, true);
                    }
                    PipeBarrier<PIPE_M>(); // RAW/WAW: Pass 1 -> Pass 3
                    mad(l0cPtr + c1, a2, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    mad(l0cPtr + c4, a5, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    PipeBarrier<PIPE_M>(); // RAW/WAW: Pass 3 -> Pass 4
                    mad(l0cPtr + c3, a0, bG + B_EO32_0, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c5, a2, bG + B_EO32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c1, a5, bG + B_OE32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr, a3, bG + B_OE16_C0, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                    // WAR 提前释放 E(w)={a0,a2,a5} 供下一波 Phase B 立即装入 {kb3,kb6,kb1}
                    DW_SET_EV2(HardEvent::M_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                    PipeBarrier<PIPE_M>(); // RAW/WAW: Pass 4 -> Pass 2
                    DW_WAIT_EV2(HardEvent::MTE1_M, bs != 0U, EVENT_ID2, EVENT_ID3);
                    mad(l0cPtr, a1, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    mad(l0cPtr + c3, a4, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    PipeBarrier<PIPE_M>(); // RAW/WAW: Pass 2 -> Pass 5
                    mad(l0cPtr + c4, a1, bG + B_EO32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr, a4, bG + B_OE32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c2, a6, bG + B_OE32_END, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c6, a3, bG + B_EO16_LST, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                    // WAR 释放 L(w)={a3,a6,a1,a4} 供下一波 Phase C 及下下波 Phase A 复用
                    DW_SET_EV2(HardEvent::M_MTE1, bs != 0U, EVENT_ID2, EVENT_ID3);
                    DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (wi == chWaves - 1) {
                        DW_SET_EV2(HardEvent::M_MTE1, wSlot != 0U, EVENT_ID4, EVENT_ID5);
                    }
                    DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (fusedFixNd) {
                        copy_matrix_cc_to_gm(yCur, l0cPtr, uint8_t(0), W2_U16, h2U16, W2_U32, mTotalU16, uint8_t(0),
                                             QuantMode_t::F322F16, uint8_t(0), false, true);
                    } else {
                        copy_matrix_cc_to_gm(yCur, l0cPtr, uint8_t(0), W2_U16, h2U16, W2_U32, mTotalU16, uint8_t(0),
                                             QuantMode_t::F322F16, uint8_t(0), false, true);
                        copy_matrix_cc_to_gm(yCur + batchStep, l0cPtr + h16, uint8_t(0), W2_U16, h2U16, W2_U32,
                                             mTotalU16, uint8_t(0), QuantMode_t::F322F16, uint8_t(0), false, true);
                    }
                    DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    yCur += batchStep2;
                    bs ^= 1U;
                    ringH += 7U;
                    if (ringH >= 10U)
                        ringH -= 10U;
                }
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            DW_WAIT_EV2(HardEvent::M_MTE1, (bs ^ 1U) != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::M_MTE1, (bs ^ 1U) != 0U, EVENT_ID2, EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    // RowFold2 AIC (B-Stack M<=128): 沿 batch 堆叠 bWave<=4 至 M 维 + 双缓冲 L0B (60KiB) 零换组停顿 +
    // W==56 (wC1==7) 5-Slot L0A 零重载调度（仅 3 次 PipeBarrier<PIPE_M>() + 15 条 M=128 mad）
    __aicore__ __attribute__((noinline)) void RunAicRowFold2(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                             GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                                                             GlobalTensor<float>& wsBias, int32_t bWave)
    {
        if ASCEND_IS_AIC {
            constexpr uint32_t RF2_WMAT_ELEMS = 32U * 256U;
            constexpr uint16_t RF2_WMAT_BLKS = 512U;
            constexpr uint32_t RF2_CH_L0B = 60U * 256U;
            constexpr uint16_t RF2_K_VAL = 48U;
            constexpr uint32_t B_S32_0 = 0U;
            constexpr uint32_t B_S32_END = 6U * 256U;
            constexpr uint32_t B_S48 = 12U * 256U;
            constexpr uint32_t B_S48_MID = 21U * 256U;
            constexpr uint32_t B_EO32_0 = 30U * 256U;
            constexpr uint32_t B_EO32 = 36U * 256U;
            constexpr uint32_t B_OE32 = 42U * 256U;
            constexpr uint32_t B_OE32_END = 48U * 256U;
            constexpr uint32_t B_EO16_LST = 54U * 256U;
            constexpr uint32_t B_OE16_C0 = 57U * 256U;
            const bool hasBias = (d.hasBias != 0);
            const int64_t H2 = d.h >> 1;
            const int64_t W2 = d.w << 1;
            const int64_t ohPad2 = ((H2 + 15) / 16) * 16;
            const int64_t plane = d.h * d.w;
            const int64_t batchStep = d.c * plane;
            const int32_t M = static_cast<int32_t>((d.w - 8) >> 4);
            const int32_t wC1 = 2 * M + 1;
            const bool mOdd = ((M & 1) != 0);
            const int32_t oeStartP4 = mOdd ? (M + 2) : (M + 1);
            const int32_t oeStartP5 = mOdd ? (M + 1) : (M + 2);
            const uint32_t h16 = static_cast<uint32_t>(ohPad2 * 16);
            const uint32_t hKVal = static_cast<uint32_t>(ohPad2) * static_cast<uint32_t>(RF2_K_VAL);
            const uint32_t maxA = static_cast<uint32_t>(bWave) * hKVal;
            const bool useDbl5Slot = (wC1 == 7) && (10ULL * static_cast<uint64_t>(maxA) * 2ULL <= 65536ULL);
            const bool use5Slot = (!useDbl5Slot) && (wC1 == 7) && (static_cast<uint64_t>(7U * maxA) * 2ULL > 65536ULL);
            const uint32_t l0aSlots = useDbl5Slot ? 10U : (use5Slot ? 5U : static_cast<uint32_t>(wC1));
            const uint32_t l0cSlotElems = static_cast<uint32_t>(bWave * wC1) * h16;
            const bool dblL0b = (2ULL * static_cast<uint64_t>(RF2_CH_L0B) * 2ULL <= DecodeL0bBytes(d.tileWidth));
            const uint64_t l1SlotBytes = ((static_cast<uint64_t>(bWave * wC1 * H2) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(2U * RF2_WMAT_ELEMS);
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(l0aSlots * maxA);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(dblL0b ? (2U * RF2_CH_L0B) : RF2_CH_L0B);
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[RF2_WMAT_ELEMS];
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
            LocalTensor<float> l1BBase, l1B0, l1B1, btBase;
            uint64_t btBaseAddr = 0ULL;
            if (hasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::C1, float>(48U);
                l1B0 = l1BBase;
                l1B1 = l1BBase[16U];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                btBase = btAlloc.Alloc<TPosition::C2, float>(dblL0b ? 96U : 48U);
                btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            __ca__ half* const l0aPtr = reinterpret_cast<__ca__ half*>(l0aBase.GetPhyAddr());
            __cb__ half* const l0bPtr = reinterpret_cast<__cb__ half*>(l0bBase.GetPhyAddr());
            __cbuf__ half* const l1WPtr0 = reinterpret_cast<__cbuf__ half*>(l1W0.GetPhyAddr());
            __cbuf__ half* const l1WPtr1 = reinterpret_cast<__cbuf__ half*>(l1W1.GetPhyAddr());
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (useDbl5Slot)
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblL0b)
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            __gm__ half* const xPtr = reinterpret_cast<__gm__ half*>(x);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);
            __cbuf__ half* const l1InPtr0 = reinterpret_cast<__cbuf__ half*>(l1In0.GetPhyAddr());
            __cbuf__ half* const l1InPtr1 = reinterpret_cast<__cbuf__ half*>(l1In1.GetPhyAddr());
            const uint16_t h2U16 = static_cast<uint16_t>(H2);
            const uint16_t w2U16 = static_cast<uint16_t>(W2);
            const uint32_t w2U32 = static_cast<uint32_t>(W2);
            LoadData3DParamsV2<half> l3p{};
            l3p.l1W = h2U16;
            l3p.channelSize = 16;
            l3p.kExtension = RF2_K_VAL;
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = 3;
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = 1;
            l3p.padList[1] = static_cast<uint8_t>(1U + static_cast<uint32_t>(ohPad2 - H2));
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            Rf2Wave curW{0, static_cast<int32_t>(cfg.firstSubStart), 0, numChI32 > 0};
            Rf2Wave nxtW = curW;
            NextRf2Wave(nxtW, cfg, bWave);
            Rf2Wave pfW = nxtW;
            NextRf2Wave(pfW, cfg, bWave);
            if (curW.valid)
                LoadRf2InWave(curW, cfg, bWave, 0U, l1InPtr0, xPtr, H2, W2, plane, batchStep);
            if (nxtW.valid)
                LoadRf2InWave(nxtW, cfg, bWave, 1U, l1InPtr1, xPtr, H2, W2, plane, batchStep);
            if (numChI32 > 0) {
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                DataCopy(l1W0, wsW, DataCopyParams{1, RF2_WMAT_BLKS, 0, 0});
                if (hasBias)
                    DataCopy(l1B0, wsBias, DataCopyParams{1, 2U, 0, 0});
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            }
            int32_t prefetchedCi = 0;
            int32_t loadedCi = -1;
            bool needWaitB = false;
            uint8_t curBSlot = 0U;
            int32_t fmatBCnt = 0;
            uint64_t lastNdPara = 0ULL;
            uint64_t gWave = 0ULL;
            while (curW.valid) {
                if (curW.ci != loadedCi) {
                    const uint8_t wSlot = static_cast<uint8_t>(curW.ci & 1);
                    if (prefetchedCi < curW.ci) {
                        if (curW.ci < 6)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(curW.ci));
                        else if (curW.ci == 6)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(6);
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                        DataCopy(wSlot ? l1W1 : l1W0,
                                 wsW[static_cast<uint64_t>(curW.ci) * static_cast<uint64_t>(RF2_WMAT_ELEMS)],
                                 DataCopyParams{1, RF2_WMAT_BLKS, 0, 0});
                        if (hasBias)
                            DataCopy(wSlot ? l1B1 : l1B0, wsBias[static_cast<uint64_t>(curW.ci) * 16ULL],
                                     DataCopyParams{1, 2U, 0, 0});
                        DW_SET_EV2(HardEvent::MTE2_MTE1, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                        prefetchedCi = curW.ci;
                    }
                    curBSlot = dblL0b ? wSlot : 0U;
                    // RAW/WAR 保护：双缓冲 L0B 下 1-cycle load_cbuf_to_cb 装入当前通道权重，与上通道尾部 mad 重叠
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                    DW_WAIT_EV2(HardEvent::M_MTE1, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                    LoadRf2L0BFast(l0bPtr + static_cast<uint32_t>(curBSlot) * RF2_CH_L0B, wSlot ? l1WPtr1 : l1WPtr0);
                    if (hasBias) {
                        auto bCh = wSlot ? l1B1 : l1B0;
                        const uint32_t bDst = static_cast<uint32_t>(curBSlot) * 48U;
                        DataCopy(btBase[bDst], bCh, DataCopyParams{1, 1, 0, 0});
                        DataCopy(btBase[bDst + 16U], bCh, DataCopyParams{1, 1, 0, 0});
                        DataCopy(btBase[bDst + 32U], bCh, DataCopyParams{1, 1, 0, 0});
                    }
                    DW_SET_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                    DW_SET_EV2(HardEvent::MTE1_MTE2, wSlot != 0U, EVENT_ID2, EVENT_ID3);
                    needWaitB = true;
                    loadedCi = curW.ci;
                }
                const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                const int32_t bCnt = MinI32(bWave, static_cast<int32_t>(cfg.batchChunk) - curW.bOff);
                const int64_t curN0 = static_cast<int64_t>(curW.bg) * cfg.batchChunk + static_cast<int64_t>(curW.bOff);
                const int64_t cAbs = cfg.cFirst + static_cast<int64_t>(curW.ci);
                const bool ciChanging = (!nxtW.valid || nxtW.ci != curW.ci);
                __cb__ half* const bG = l0bPtr + static_cast<uint32_t>(curBSlot) * RF2_CH_L0B;
                const uint64_t btG = btBaseAddr + static_cast<uint64_t>(curBSlot) * 192ULL;
                const uint32_t mTotalU32 = static_cast<uint32_t>(bCnt) * static_cast<uint32_t>(ohPad2);
                const uint16_t mTotalU16 = static_cast<uint16_t>(mTotalU32);
                const uint32_t m16 = mTotalU32 * 16U;
                const uint64_t l1KbStep = static_cast<uint64_t>(bCnt * H2) * 16ULL;
                const uint32_t aKbElems = static_cast<uint32_t>(bCnt) * hKVal;
                l3p.l1H = static_cast<uint16_t>(bCnt);
                l3p.mExtension = mTotalU16;
                auto l1Cur = bs ? l1In1 : l1In0;
                __cbuf__ half* const l1BaseP = bs ? l1InPtr1 : l1InPtr0;
                __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                const uint8_t aSlot = useDbl5Slot ? bs : 0U;
                __ca__ half* const aBase = aSlot ? (l0aPtr + 5U * maxA) : l0aPtr;
                DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::M_MTE1, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                if (wC1 == 7 && (use5Slot || useDbl5Slot)) {
                    // 双套 5-Slot L0A (bWave=2, 10槽=60KiB, 零跨波 M_MTE1 锁步。) 或单套 5-Slot L0A (bWave=4, 60KiB)
                    const uint32_t a1 = aKbElems, a2 = 2U * aKbElems, a3 = 3U * aKbElems, a4 = 4U * aKbElems;
                    const uint32_t c1 = m16, c2 = 2U * m16, c3 = 3U * m16, c4 = 4U * m16, c5 = 5U * m16, c6 = 6U * m16;
                    if (fmatBCnt != bCnt) {
                        LoadData(aSlot ? l0aBase[5U * maxA] : l0aBase, l1Cur, l3p);
                        fmatBCnt = bCnt;
                    } else {
                        Load3dSymFast<3>(aBase, l1BaseP, mTotalU16);
                    }
                    Load3dSymFast<3>(aBase + a2, l1BaseP + 3ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(aBase + a4, l1BaseP + 6ULL * l1KbStep, mTotalU16);
                    DW_SET_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID0, EVENT_ID2);
                    Load3dSymFast<3>(aBase + a1, l1BaseP + 2ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(aBase + a3, l1BaseP + 5ULL * l1KbStep, mTotalU16);
                    DW_SET_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID1, EVENT_ID5);
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID0, EVENT_ID2);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    if (hasBias) {
                        mad(l0cPtr, aBase, bG + B_S32_0, btG, mTotalU16, RF2_K_VAL, 32, 0, false, true, false);
                        mad(l0cPtr + c2, aBase + a2, bG + B_S48_MID, btG, mTotalU16, RF2_K_VAL, 48, 0, false, true,
                            false);
                        mad(l0cPtr + c5, aBase + a4, bG + B_S32_END, btG, mTotalU16, RF2_K_VAL, 32, 0, false, true,
                            false);
                    } else {
                        mad(l0cPtr, aBase, bG + B_S32_0, mTotalU16, RF2_K_VAL, 32, 0, false, false, true);
                        mad(l0cPtr + c2, aBase + a2, bG + B_S48_MID, mTotalU16, RF2_K_VAL, 48, 0, false, false, true);
                        mad(l0cPtr + c5, aBase + a4, bG + B_S32_END, mTotalU16, RF2_K_VAL, 32, 0, false, false, true);
                    }
                    PipeBarrier<PIPE_M>();                                             // RAW/WAW 保护：Pass 1 -> Pass 3
                    DW_WAIT_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID1, EVENT_ID5); // RAW 保护：确认 kb=2,5 入 L0A
                    mad(l0cPtr + c1, aBase + a1, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    mad(l0cPtr + c4, aBase + a3, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    PipeBarrier<PIPE_M>(); // RAW/WAW 保护：Pass 3 -> Pass 4
                    mad(l0cPtr + c3, aBase, bG + B_EO32_0, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c5, aBase + a1, bG + B_EO32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    // WAR 提前释放：前 2 条 mad 读完 s0(kb0), s1(kb2) 后立即与后 2 条 mad 重叠装载 kb=1,4 并释放 l1Cur 预取 pfW
                    DW_SET_EV2(HardEvent::M_MTE1, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV2(HardEvent::M_MTE1, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                    Load3dSymFast<3>(aBase, l1BaseP + 1ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(aBase + a1, l1BaseP + 4ULL * l1KbStep, mTotalU16);
                    DW_SET_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID0, EVENT_ID2);
                    DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (pfW.valid) {
                        LoadRf2InWave(pfW, cfg, bWave, bs, l1BaseP, xPtr, H2, W2, plane, batchStep);
                        NextRf2Wave(pfW, cfg, bWave);
                    }
                    mad(l0cPtr + c1, aBase + a3, bG + B_OE32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr, aBase + a2, bG + B_OE16_C0, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                    // RAW/WAW 保护：确认 Pass 4 后 2 条 mad 写完 L0C 且 kb=1,4 入 L0A，直通 Pass 2
                    PipeBarrier<PIPE_M>();
                    DW_WAIT_EV2(HardEvent::MTE1_M, aSlot != 0U, EVENT_ID0, EVENT_ID2);
                    mad(l0cPtr, aBase, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    mad(l0cPtr + c3, aBase + a1, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    PipeBarrier<PIPE_M>(); // RAW/WAW 保护：Pass 2 -> Pass 5
                    mad(l0cPtr + c4, aBase, bG + B_EO32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr, aBase + a1, bG + B_OE32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c2, aBase + a4, bG + B_OE32_END, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c6, aBase + a2, bG + B_EO16_LST, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                } else if (wC1 == 7) {
                    // 7-Slot Split-Load3D 全 L0A 常驻调度 (bWave <= 3)
                    const uint32_t a1 = aKbElems, a2 = 2U * aKbElems, a3 = 3U * aKbElems;
                    const uint32_t a4 = 4U * aKbElems, a5 = 5U * aKbElems, a6 = 6U * aKbElems;
                    const uint32_t c1 = m16, c2 = 2U * m16, c3 = 3U * m16, c4 = 4U * m16, c5 = 5U * m16, c6 = 6U * m16;
                    if (fmatBCnt != bCnt) {
                        LoadData(l0aBase, l1Cur, l3p);
                        fmatBCnt = bCnt;
                    } else {
                        Load3dSymFast<3>(l0aPtr, l1BaseP, mTotalU16);
                    }
                    Load3dSymFast<3>(l0aPtr + a3, l1BaseP + 3ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(l0aPtr + a6, l1BaseP + 6ULL * l1KbStep, mTotalU16);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    Load3dSymFast<3>(l0aPtr + a1, l1BaseP + 1ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(l0aPtr + a4, l1BaseP + 4ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(l0aPtr + a2, l1BaseP + 2ULL * l1KbStep, mTotalU16);
                    Load3dSymFast<3>(l0aPtr + a5, l1BaseP + 5ULL * l1KbStep, mTotalU16);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (pfW.valid) {
                        LoadRf2InWave(pfW, cfg, bWave, bs, l1BaseP, xPtr, H2, W2, plane, batchStep);
                        NextRf2Wave(pfW, cfg, bWave);
                    }
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    if (hasBias) {
                        mad(l0cPtr, l0aPtr, bG + B_S32_0, btG, mTotalU16, RF2_K_VAL, 32, 0, false, true, false);
                        mad(l0cPtr + c2, l0aPtr + a3, bG + B_S48_MID, btG, mTotalU16, RF2_K_VAL, 48, 0, false, true,
                            false);
                        mad(l0cPtr + c5, l0aPtr + a6, bG + B_S32_END, btG, mTotalU16, RF2_K_VAL, 32, 0, false, true,
                            false);
                    } else {
                        mad(l0cPtr, l0aPtr, bG + B_S32_0, mTotalU16, RF2_K_VAL, 32, 0, false, false, true);
                        mad(l0cPtr + c2, l0aPtr + a3, bG + B_S48_MID, mTotalU16, RF2_K_VAL, 48, 0, false, false, true);
                        mad(l0cPtr + c5, l0aPtr + a6, bG + B_S32_END, mTotalU16, RF2_K_VAL, 32, 0, false, false, true);
                    }
                    PipeBarrier<PIPE_M>();
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    mad(l0cPtr, l0aPtr + a1, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    mad(l0cPtr + c3, l0aPtr + a4, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    PipeBarrier<PIPE_M>();
                    mad(l0cPtr + c1, l0aPtr + a2, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    mad(l0cPtr + c4, l0aPtr + a5, bG + B_S48, mTotalU16, RF2_K_VAL, 48, 0, false, false, false);
                    PipeBarrier<PIPE_M>();
                    mad(l0cPtr + c3, l0aPtr, bG + B_EO32_0, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c5, l0aPtr + a2, bG + B_EO32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c1, l0aPtr + a5, bG + B_OE32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr, l0aPtr + a3, bG + B_OE16_C0, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                    PipeBarrier<PIPE_M>();
                    mad(l0cPtr + c4, l0aPtr + a1, bG + B_EO32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr, l0aPtr + a4, bG + B_OE32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c2, l0aPtr + a6, bG + B_OE32_END, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    mad(l0cPtr + c6, l0aPtr + a3, bG + B_EO16_LST, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                } else {
                    if (fmatBCnt != bCnt) {
                        LoadData(l0aBase, l1Cur, l3p);
                        fmatBCnt = bCnt;
                    } else {
                        Load3dSymFast<3>(l0aPtr, l1BaseP, mTotalU16);
                    }
                    for (int32_t kb = 1; kb < wC1; ++kb) {
                        Load3dSymFast<3>(l0aPtr + static_cast<uint32_t>(kb) * aKbElems,
                                         l1BaseP + static_cast<uint64_t>(kb) * l1KbStep, mTotalU16);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                    if (pfW.valid) {
                        LoadRf2InWave(pfW, cfg, bWave, bs, l1BaseP, xPtr, H2, W2, plane, batchStep);
                        NextRf2Wave(pfW, cfg, bWave);
                    }
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    for (int32_t kb = 0; kb < wC1; kb += 3) {
                        const uint32_t colOff = (kb == 0) ? 0U : static_cast<uint32_t>(kb - 1) * m16;
                        const uint32_t bOff =
                            (kb == 0) ? B_S32_0 : ((kb == wC1 - 1) ? B_S32_END : ((kb == M) ? B_S48_MID : B_S48));
                        const uint16_t nDim = (kb == 0 || kb == wC1 - 1) ? 32U : 48U;
                        if (hasBias)
                            mad(l0cPtr + colOff, l0aPtr + static_cast<uint32_t>(kb) * aKbElems, bG + bOff, btG,
                                mTotalU16, RF2_K_VAL, nDim, 0, false, true, false);
                        else
                            mad(l0cPtr + colOff, l0aPtr + static_cast<uint32_t>(kb) * aKbElems, bG + bOff, mTotalU16,
                                RF2_K_VAL, nDim, 0, false, false, true);
                    }
                    PipeBarrier<PIPE_M>();
                    for (int32_t kb = 1; kb < wC1; kb += 3) {
                        const uint32_t bOff = (kb == wC1 - 1) ? B_S32_END : ((kb == M) ? B_S48_MID : B_S48);
                        const uint16_t nDim = (kb == wC1 - 1) ? 32U : 48U;
                        mad(l0cPtr + static_cast<uint32_t>(kb - 1) * m16, l0aPtr + static_cast<uint32_t>(kb) * aKbElems,
                            bG + bOff, mTotalU16, RF2_K_VAL, nDim, 0, false, false, false);
                    }
                    PipeBarrier<PIPE_M>();
                    for (int32_t kb = 2; kb < wC1; kb += 3) {
                        const uint32_t bOff = (kb == wC1 - 1) ? B_S32_END : ((kb == M) ? B_S48_MID : B_S48);
                        const uint16_t nDim = (kb == wC1 - 1) ? 32U : 48U;
                        mad(l0cPtr + static_cast<uint32_t>(kb - 1) * m16, l0aPtr + static_cast<uint32_t>(kb) * aKbElems,
                            bG + bOff, mTotalU16, RF2_K_VAL, nDim, 0, false, false, false);
                    }
                    PipeBarrier<PIPE_M>();
                    const uint32_t lastCol = static_cast<uint32_t>(wC1 - 1) * m16;
                    const uint32_t aMidOff = static_cast<uint32_t>(M) * aKbElems;
                    for (int32_t kb = 0; kb < M; kb += 2) {
                        mad(l0cPtr + static_cast<uint32_t>(kb + M) * m16, l0aPtr + static_cast<uint32_t>(kb) * aKbElems,
                            bG + ((kb == 0) ? B_EO32_0 : B_EO32), mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    }
                    for (int32_t kb = oeStartP4; kb < wC1; kb += 2) {
                        mad(l0cPtr + static_cast<uint32_t>(kb - M - 1) * m16,
                            l0aPtr + static_cast<uint32_t>(kb) * aKbElems, bG + B_OE32, mTotalU16, RF2_K_VAL, 32, 0,
                            false, false, false);
                    }
                    if (mOdd)
                        mad(l0cPtr, l0aPtr + aMidOff, bG + B_OE16_C0, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                    else
                        mad(l0cPtr + lastCol, l0aPtr + aMidOff, bG + B_EO16_LST, mTotalU16, RF2_K_VAL, 16, 0, false,
                            false, false);
                    PipeBarrier<PIPE_M>();
                    for (int32_t kb = 1; kb < M; kb += 2) {
                        mad(l0cPtr + static_cast<uint32_t>(kb + M) * m16, l0aPtr + static_cast<uint32_t>(kb) * aKbElems,
                            bG + B_EO32, mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    }
                    for (int32_t kb = oeStartP5; kb < wC1; kb += 2) {
                        mad(l0cPtr + static_cast<uint32_t>(kb - M - 1) * m16,
                            l0aPtr + static_cast<uint32_t>(kb) * aKbElems, bG + ((kb == wC1 - 1) ? B_OE32_END : B_OE32),
                            mTotalU16, RF2_K_VAL, 32, 0, false, false, false);
                    }
                    if (mOdd)
                        mad(l0cPtr + lastCol, l0aPtr + aMidOff, bG + B_EO16_LST, mTotalU16, RF2_K_VAL, 16, 0, false,
                            false, false);
                    else
                        mad(l0cPtr, l0aPtr + aMidOff, bG + B_OE16_C0, mTotalU16, RF2_K_VAL, 16, 0, false, false, false);
                }
                DW_SET_EV2(HardEvent::M_MTE1, aSlot != 0U, EVENT_ID0, EVENT_ID1);
                DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (ciChanging) {
                    DW_SET_EV2(HardEvent::M_MTE1, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                }
                DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                const bool fusedFixNd = (bCnt > 1 && batchStep <= DwLimit::kMaxField16);
                const uint64_t wantNdPara =
                    fusedFixNd ? (static_cast<uint64_t>(bCnt) | (static_cast<uint64_t>(ohPad2 >> 4) << 16) |
                                  (static_cast<uint64_t>(batchStep) << 32))
                               : 1ULL;
                if (wantNdPara != lastNdPara) {
                    if (lastNdPara != 0ULL)
                        PipeBarrier<PIPE_FIX>(); // WAR: 确保旧 ND_PARA 下在途 Fixpipe 读完 SPR
                    set_nd_para(wantNdPara);
                    PipeBarrier<PIPE_FIX>(); // RAW: 确保新 ND_PARA 生效
                    lastNdPara = wantNdPara;
                }
                const int64_t yBase = curN0 * batchStep + cAbs * plane;
                if (fusedFixNd) {
                    copy_matrix_cc_to_gm(yPtr + yBase, l0cPtr, uint8_t(0), w2U16, h2U16, w2U32, mTotalU16, uint8_t(0),
                                         QuantMode_t::F322F16, uint8_t(0), false, true);
                } else {
                    // 1-cycle copy_matrix_cc_to_gm 背靠背流水写出，消除高阶 Fixpipe 的多次 PipeBarrier<PIPE_FIX>() 串行化。
                    __gm__ half* yDst = yPtr + yBase;
                    __cc__ float* cSrc = l0cPtr;
                    for (int32_t b = 0; b < bCnt; ++b) {
                        copy_matrix_cc_to_gm(yDst, cSrc, uint8_t(0), w2U16, h2U16, w2U32, mTotalU16, uint8_t(0),
                                             QuantMode_t::F322F16, uint8_t(0), false, true);
                        yDst += batchStep;
                        cSrc += h16;
                    }
                }
                DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                const int32_t nextCi = curW.ci + 1;
                if (prefetchedCi < nextCi && nextCi < numChI32) {
                    const uint8_t nwSlot = static_cast<uint8_t>(nextCi & 1);
                    if (nextCi < 6)
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nextCi));
                    else if (nextCi == 6)
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(6);
                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                    DataCopy(nwSlot ? l1W1 : l1W0,
                             wsW[static_cast<uint64_t>(nextCi) * static_cast<uint64_t>(RF2_WMAT_ELEMS)],
                             DataCopyParams{1, RF2_WMAT_BLKS, 0, 0});
                    if (hasBias)
                        DataCopy(nwSlot ? l1B1 : l1B0, wsBias[static_cast<uint64_t>(nextCi) * 16ULL],
                                 DataCopyParams{1, 2U, 0, 0});
                    DW_SET_EV2(HardEvent::MTE2_MTE1, nwSlot != 0U, EVENT_ID2, EVENT_ID3);
                    prefetchedCi = nextCi;
                }
                curW = nxtW;
                NextRf2Wave(nxtW, cfg, bWave);
                ++gWave;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (useDbl5Slot)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblL0b)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    template <int32_t BiasMode, int32_t SymK>
    __aicore__ __attribute__((noinline)) void
    RunAicChMerge(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg, GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                  GlobalTensor<float>& wsBias, int32_t maxG, bool oneWave = false, bool splitWave2 = false)
    {
        if ASCEND_IS_AIC {
            const bool hasBias = (BiasMode < 0) ? (d.hasBias != 0) : (BiasMode != 0);
            constexpr uint16_t K_VAL = static_cast<uint16_t>(SymK * 16);
            constexpr uint16_t W_BLK_LEN = static_cast<uint16_t>(SymK * 48);
            constexpr uint64_t WMAT_ELEMS = static_cast<uint64_t>(SymK * 768);
            constexpr uint8_t PAD_VAL = static_cast<uint8_t>(SymK / 2);
            constexpr uint32_t OFF_21 = static_cast<uint32_t>(2 * SymK * 256);
            constexpr uint32_t OFF_W1 = static_cast<uint32_t>(3 * SymK * 256);
            constexpr uint32_t OFF_48 = static_cast<uint32_t>(4 * SymK * 256);
            const int64_t H = d.h;
            const int64_t W = d.w;
            const int64_t N = d.n;
            const int64_t ohPad = ((H + 15) / 16) * 16;
            const bool useUF = ((H & 15) == 0) && ((W & 15) == 0);
            const uint8_t ufKeep = useUF ? 2U : 0U;
            const uint8_t ufFlip = useUF ? 3U : 0U;
            const int64_t plane = H * W;
            const int64_t batchStep = d.c * plane;
            const int32_t wC1 = static_cast<int32_t>(cfg.wC1);
            const bool need48 = (wC1 > 2);
            const uint32_t chL0bElems = static_cast<uint32_t>((need48 ? 7 : 4) * SymK * 256);
            const uint16_t hU16 = static_cast<uint16_t>(ohPad);
            const uint32_t h16 = static_cast<uint32_t>(ohPad * 16);
            const uint32_t hKVal = static_cast<uint32_t>(ohPad) * static_cast<uint32_t>(K_VAL);
            const uint32_t chL0cElems = static_cast<uint32_t>(wC1) * h16;
            const uint32_t btStride = (wC1 <= 4) ? 32U : 48U;
            const uint64_t btStepB = static_cast<uint64_t>(btStride) * 4ULL;
            const uint64_t l1SlotBytes = ((static_cast<uint64_t>(maxG * wC1 * H) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cSlotElems = static_cast<uint32_t>(maxG) * chL0cElems;
            const uint32_t grpL0bElems = static_cast<uint32_t>(maxG) * chL0bElems;
            const uint32_t grpBtElems = static_cast<uint32_t>(maxG) * btStride;
            const bool dblL0b = (2ULL * static_cast<uint64_t>(grpL0bElems) * 2ULL <= DecodeL0bBytes(d.tileWidth)) &&
                                (!hasBias || 2U * grpBtElems <= 256U);
            const bool use3L0a =
                (wC1 == 4 || wC1 == 2) && (3ULL * static_cast<uint64_t>(maxG) * static_cast<uint64_t>(hKVal) * 2ULL <=
                                           DwLimit::kL0aTripleBudgetBytes);
            const uint32_t l0aStep = use3L0a ? 10752U : 16384U;
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(
                static_cast<uint32_t>(static_cast<uint64_t>(cfg.numChCore) * WMAT_ELEMS));
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(use3L0a ? (3U * l0aStep) : 32768U);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(dblL0b ? (2U * grpL0bElems) : grpL0bElems);
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l0a0 = l0aBase, l0a1 = l0aBase[l0aStep], l0a2 = l0aBase[use3L0a ? (2U * l0aStep) : 0U];
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
            LocalTensor<float> l1BBase, btBase;
            uint64_t btBaseAddr = 0ULL;
            if (hasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::B1, float>(static_cast<uint32_t>(cfg.numChCore) * 16U + 16U);
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                btBase = btAlloc.Alloc<TPosition::C2, float>(dblL0b ? (2U * grpBtElems) : grpBtElems);
                btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0aPtr1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __ca__ half* const l0aPtr2 = reinterpret_cast<__ca__ half*>(l0a2.GetPhyAddr());
            __cb__ half* const l0bPtr = reinterpret_cast<__cb__ half*>(l0bBase.GetPhyAddr());
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            if (use3L0a)
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblL0b)
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            if (!useUF) {
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            }
            GlobalTensor<half> xGm, yGm;
            xGm.SetGlobalBuffer((__gm__ half*)x);
            yGm.SetGlobalBuffer((__gm__ half*)y);
            if (d.streamCubeInput != 0U) {
                xGm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            LoadData3DParamsV2<half> l3p{};
            l3p.l1W = static_cast<uint16_t>(H);
            l3p.channelSize = 16;
            l3p.kExtension = K_VAL;
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = static_cast<uint8_t>(SymK);
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = PAD_VAL;
            l3p.padList[1] = static_cast<uint8_t>(PAD_VAL + static_cast<uint32_t>(ohPad - H));
            FixpipeParamsV220 fp{};
            fp.mSize = static_cast<uint16_t>(H);
            fp.nSize = static_cast<uint16_t>(W);
            fp.srcStride = hU16;
            fp.dstStride = static_cast<uint32_t>(W);
            fp.quantPre = QuantMode_t::F322F16;
            fp.unitFlag = ufFlip;
            // 通用 batchGroups>=1 的连续通道组波次迭代器：同 ciGrp 仅装载 1 次 L0B/BT 跨全有效 bg 复用
            const int64_t maxGI64 = static_cast<int64_t>(maxG);
            ChMergeWave curW{0, 0, 0, 0, 0, 0, false};
            SeekChMergeWave(curW, cfg, maxGI64);
            ChMergeWave nxtW = curW;
            NextChMergeWave(nxtW, cfg, maxGI64);
            ChMergeWave pfW = nxtW;
            NextChMergeWave(pfW, cfg, maxGI64);
            if (curW.valid) {
                const int32_t g0 = static_cast<int32_t>(curW.aHi - curW.aLo);
                const int64_t n0 = curW.bg * cfg.batchChunk + curW.nOff;
                Nd2NzParams np0{};
                np0.ndNum = 1;
                np0.nValue = static_cast<uint16_t>(g0 * H);
                np0.dValue = static_cast<uint16_t>(W);
                np0.srcDValue = static_cast<uint16_t>(W);
                np0.dstNzC0Stride = static_cast<uint16_t>(g0 * H);
                np0.dstNzNStride = 1;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                DataCopy(l1In0, xGm[n0 * batchStep + (cfg.cFirst + curW.aLo) * plane], np0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            if (nxtW.valid) {
                const int32_t g1 = static_cast<int32_t>(nxtW.aHi - nxtW.aLo);
                const int64_t n1 = nxtW.bg * cfg.batchChunk + nxtW.nOff;
                Nd2NzParams np1{};
                np1.ndNum = 1;
                np1.nValue = static_cast<uint16_t>(g1 * H);
                np1.dValue = static_cast<uint16_t>(W);
                np1.srcDValue = static_cast<uint16_t>(W);
                np1.dstNzC0Stride = static_cast<uint16_t>(g1 * H);
                np1.dstNzNStride = 1;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                DataCopy(l1In1, xGm[n1 * batchStep + (cfg.cFirst + nxtW.aLo) * plane], np1);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }
            if (!cfg.aicOnly)
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            if (oneWave) {
                const uint16_t cntAll = static_cast<uint16_t>(cfg.numChCore);
                DataCopy(l1WBase, wsW, DataCopyParams{1, static_cast<uint16_t>(cntAll * W_BLK_LEN), 0, 0});
                if (hasBias) {
                    if (cfg.aicOnly)
                        FillL1BiasRange(l1BBase, cfg.bAddr, cfg.cFirst, static_cast<int32_t>(cfg.numChCore));
                    else
                        DataCopy(l1BBase, wsBias, DataCopyParams{1, static_cast<uint16_t>(cntAll * 2U), 0, 0});
                }
            } else {
                DataCopy(l1WBase, wsW, DataCopyParams{1, W_BLK_LEN, 0, 0});
                if (hasBias)
                    DataCopy(l1BBase, wsBias, DataCopyParams{1, 2, 0, 0});
                if (cfg.numChCore > 1) {
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                    const uint16_t cnt1 = static_cast<uint16_t>(MinI64(4, cfg.numChCore) - 1);
                    DataCopy(l1WBase[WMAT_ELEMS], wsW[WMAT_ELEMS],
                             DataCopyParams{1, static_cast<uint16_t>(cnt1 * W_BLK_LEN), 0, 0});
                    if (hasBias)
                        DataCopy(l1BBase[16U], wsBias[16ULL],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt1 * 2U), 0, 0});
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            // 在 MTE2 等待 AIV 首波权重期间，空闲 MTE1 提前完成首波 FMAT 初始化与 kb=0/3/1 装入 L0A
            int32_t fmatGCnt = 0;
            bool preloadedL0a0 = false;
            if (curW.valid && wC1 == 4 && use3L0a) {
                const int32_t g0Pre = static_cast<int32_t>(curW.aHi - curW.aLo);
                const uint16_t m0Pre = static_cast<uint16_t>(g0Pre * ohPad);
                const uint64_t kb0Step = static_cast<uint64_t>(g0Pre * H) * 16ULL;
                __cbuf__ half* const l1P0 = reinterpret_cast<__cbuf__ half*>(l1In0.GetPhyAddr());
                l3p.l1H = static_cast<uint16_t>(g0Pre);
                l3p.mExtension = m0Pre;
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                LoadData(l0a0, l1In0, l3p);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                Load3dSymFast<SymK>(l0aPtr1, l1P0 + 3ULL * kb0Step, m0Pre);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                Load3dSymFast<SymK>(l0aPtr2, l1P0 + kb0Step, m0Pre);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
                fmatGCnt = g0Pre;
                preloadedL0a0 = true;
            }
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            const int32_t numChI32 = static_cast<int32_t>(cfg.numChCore);
            int32_t loadedWCh = oneWave ? numChI32 : MinI32(numChI32, 4);
            int32_t waitedWCh = loadedWCh;
            int32_t nextWFlag = 2;
            int64_t loadedCiGrp = -1;
            bool needWaitB = false;
            uint8_t curBSlot = 0U;
            uint32_t grpIdx = 0U;
            int32_t ndParaGCnt = -1;
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);
            const uint16_t hRawU16 = static_cast<uint16_t>(H);
            const uint16_t wRawU16 = static_cast<uint16_t>(W);
            const uint32_t wRawU32 = static_cast<uint32_t>(W);
            uint8_t l0aSlot = 0U;
            uint64_t gWave = 0ULL;
            while (curW.valid) {
                if (curW.ciGrp != loadedCiGrp) {
                    const int32_t needEnd = static_cast<int32_t>(curW.ciEnd);
                    while (waitedWCh < needEnd) {
                        if (loadedWCh == waitedWCh) {
                            const int32_t cb = loadedWCh;
                            const int32_t ce = (!splitWave2 || nextWFlag == 6) ? numChI32 : MinI32(numChI32, cb + 4);
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nextWFlag));
                            const uint16_t cntW = static_cast<uint16_t>(ce - cb);
                            DataCopy(l1WBase[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                     wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                     DataCopyParams{1, static_cast<uint16_t>(cntW * W_BLK_LEN), 0, 0});
                            if (hasBias)
                                DataCopy(l1BBase[static_cast<uint32_t>(cb) * 16U],
                                         wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                         DataCopyParams{1, static_cast<uint16_t>(cntW * 2U), 0, 0});
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            loadedWCh = ce;
                            ++nextWFlag;
                        }
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        waitedWCh = loadedWCh;
                    }
                    // WAR 保护：双缓冲 L0B/BT 下交替装入空闲槽与上组尾波 mad 并发重叠
                    curBSlot = dblL0b ? static_cast<uint8_t>(grpIdx & 1U) : 0U;
                    DW_WAIT_EV2(HardEvent::M_MTE1, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                    const uint32_t bSlotOff = static_cast<uint32_t>(curBSlot) * grpL0bElems;
                    const uint32_t btSlotOff = static_cast<uint32_t>(curBSlot) * grpBtElems;
                    const int32_t grpCnt = static_cast<int32_t>(curW.ciEnd - curW.ciGrp);
                    __cbuf__ half* const l1WPtr = reinterpret_cast<__cbuf__ half*>(l1WBase.GetPhyAddr());
                    for (int32_t g = 0; g < grpCnt; ++g) {
                        LoadChMergeL0B<SymK>(l0bPtr + bSlotOff + static_cast<uint32_t>(g) * chL0bElems,
                                             l1WPtr + static_cast<uint64_t>(curW.ciGrp + g) * WMAT_ELEMS, need48,
                                             cfg.aicOnly);
                        if (hasBias) {
                            auto bSrc = l1BBase[static_cast<uint32_t>(curW.ciGrp + g) * 16U];
                            const uint32_t bDst = btSlotOff + static_cast<uint32_t>(g) * btStride;
                            DataCopy(btBase[bDst], bSrc, DataCopyParams{1, 1, 0, 0});
                            DataCopy(btBase[bDst + 16U], bSrc, DataCopyParams{1, 1, 0, 0});
                            if (btStride == 48U)
                                DataCopy(btBase[bDst + 32U], bSrc, DataCopyParams{1, 1, 0, 0});
                        }
                    }
                    DW_SET_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                    needWaitB = true;
                    loadedCiGrp = curW.ciGrp;
                    ++grpIdx;
                }
                const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                const int32_t gCnt = static_cast<int32_t>(curW.aHi - curW.aLo);
                const int32_t cOff = static_cast<int32_t>(curW.aLo - curW.ciGrp);
                const int64_t curN = curW.bg * cfg.batchChunk + curW.nOff;
                const bool grpChanging = (!nxtW.valid || nxtW.ciGrp != curW.ciGrp);
                __cb__ half* const l0bCurPtr = l0bPtr + static_cast<uint32_t>(curBSlot) * grpL0bElems;
                const uint64_t btCurAddr =
                    btBaseAddr + static_cast<uint64_t>(curBSlot) * static_cast<uint64_t>(grpBtElems) * 4ULL;
                const uint16_t mTotalU16 = static_cast<uint16_t>(gCnt * ohPad);
                const uint64_t l1KbStep = static_cast<uint64_t>(gCnt * H) * 16ULL;
                l3p.l1H = static_cast<uint16_t>(gCnt);
                l3p.mExtension = mTotalU16;
                fp.ndNum = static_cast<uint16_t>(gCnt);
                fp.srcNdStride = (gCnt > 1) ? static_cast<uint16_t>(wC1 * (ohPad >> 4)) : 0U;
                fp.dstNdStride = (gCnt > 1) ? static_cast<uint16_t>(plane) : 0U;
                if (!preloadedL0a0) {
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                auto l1Cur = bs ? l1In1 : l1In0;
                auto l0cCur = bs ? l0c1 : l0c0;
                __cbuf__ half* const l1BaseP = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
                __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                if (wC1 == 4 && use3L0a) {
                    // 3-Slot 环状无断流 L0A：跨波连续滚转 s0->s1->s2，连发 kb0/kb3/kb1 不锁步，kb2 与 kb3/kb1 并行装入。
                    const uint8_t s0 = l0aSlot;
                    const uint8_t s1 = (s0 == 2U) ? 0U : static_cast<uint8_t>(s0 + 1U);
                    const uint8_t s2 = (s1 == 2U) ? 0U : static_cast<uint8_t>(s1 + 1U);
                    __ca__ half* const p0 = (s0 == 0U) ? l0aPtr0 : ((s0 == 1U) ? l0aPtr1 : l0aPtr2);
                    __ca__ half* const p1 = (s1 == 0U) ? l0aPtr0 : ((s1 == 1U) ? l0aPtr1 : l0aPtr2);
                    __ca__ half* const p2 = (s2 == 0U) ? l0aPtr0 : ((s2 == 1U) ? l0aPtr1 : l0aPtr2);
                    if (!preloadedL0a0) {
                        DW_WAIT_EV3(HardEvent::M_MTE1, s0);
                        if (fmatGCnt != gCnt) {
                            LoadData((s0 == 0U) ? l0a0 : ((s0 == 1U) ? l0a1 : l0a2), l1Cur, l3p);
                            fmatGCnt = gCnt;
                        } else {
                            Load3dSymFast<SymK>(p0, l1BaseP, mTotalU16);
                        }
                        DW_SET_EV3(HardEvent::MTE1_M, s0);
                        DW_WAIT_EV3(HardEvent::M_MTE1, s1);
                        Load3dSymFast<SymK>(p1, l1BaseP + 3ULL * l1KbStep, mTotalU16);
                        DW_SET_EV3(HardEvent::MTE1_M, s1);
                        DW_WAIT_EV3(HardEvent::M_MTE1, s2);
                        Load3dSymFast<SymK>(p2, l1BaseP + l1KbStep, mTotalU16);
                        DW_SET_EV3(HardEvent::MTE1_M, s2);
                    } else {
                        preloadedL0a0 = false;
                    }
                    if (!useUF)
                        DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV3(HardEvent::MTE1_M, s0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = p0 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        if (hasBias)
                            mad(cG, aG, bG, btCurAddr + static_cast<uint64_t>(lg) * 128ULL, hU16, K_VAL, 32, ufKeep,
                                false, true, false);
                        else
                            mad(cG, aG, bG, hU16, K_VAL, 32, ufKeep, false, false, true);
                    }
                    DW_SET_EV3(HardEvent::M_MTE1, s0);
                    DW_WAIT_EV3(HardEvent::M_MTE1, s0);
                    Load3dSymFast<SymK>(p0, l1BaseP + 2ULL * l1KbStep, mTotalU16);
                    DW_SET_EV3(HardEvent::MTE1_M, s0);
                    PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, plane, batchStep);
                    DW_WAIT_EV3(HardEvent::MTE1_M, s1);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems + 2U * h16;
                        __ca__ half* const aG = p1 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        if (hasBias) {
                            const uint64_t btG = btCurAddr + static_cast<uint64_t>(lg) * 128ULL;
                            mad(cG, aG, bG + OFF_21, btG, hU16, K_VAL, 16, ufKeep, false, true, false);
                            mad(cG + h16, aG, bG + OFF_W1, btG, hU16, K_VAL, 16, ufKeep, false, true, false);
                        } else {
                            mad(cG, aG, bG + OFF_21, hU16, K_VAL, 16, ufKeep, false, false, true);
                            mad(cG + h16, aG, bG + OFF_W1, hU16, K_VAL, 16, ufKeep, false, false, true);
                        }
                    }
                    DW_SET_EV3(HardEvent::M_MTE1, s1);
                    PipeBarrier<PIPE_M>();
                    DW_WAIT_EV3(HardEvent::MTE1_M, s2);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = p2 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        mad(cG, aG, bG + OFF_21, hU16, K_VAL, 16, ufFlip, false, false, false);
                        mad(cG + h16, aG, bG, hU16, K_VAL, 32, ufKeep, false, false, false);
                    }
                    DW_SET_EV3(HardEvent::M_MTE1, s2);
                    PipeBarrier<PIPE_M>();
                    DW_WAIT_EV3(HardEvent::MTE1_M, s0);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems + h16;
                        __ca__ half* const aG = p0 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems + OFF_48;
                        mad(cG, aG, bG, hU16, K_VAL, 48, ufFlip, false, false, false);
                    }
                    DW_SET_EV3(HardEvent::M_MTE1, s0);
                    l0aSlot = s1;
                } else if (wC1 == 4) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    if (fmatGCnt != gCnt) {
                        LoadData(l0a0, l1Cur, l3p);
                        fmatGCnt = gCnt;
                    } else {
                        Load3dSymFast<SymK>(l0aPtr0, l1BaseP, mTotalU16);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    Load3dSymFast<SymK>(l0aPtr1, l1BaseP + 3ULL * l1KbStep, mTotalU16);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    if (!useUF)
                        DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = l0aPtr0 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        if (hasBias)
                            mad(cG, aG, bG, btCurAddr + static_cast<uint64_t>(lg) * 128ULL, hU16, K_VAL, 32, ufKeep,
                                false, true, false);
                        else
                            mad(cG, aG, bG, hU16, K_VAL, 32, ufKeep, false, false, true);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    Load3dSymFast<SymK>(l0aPtr0, l1BaseP + l1KbStep, mTotalU16);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems + 2U * h16;
                        __ca__ half* const aG = l0aPtr1 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        if (hasBias) {
                            const uint64_t btG = btCurAddr + static_cast<uint64_t>(lg) * 128ULL;
                            mad(cG, aG, bG + OFF_21, btG, hU16, K_VAL, 16, ufKeep, false, true, false);
                            mad(cG + h16, aG, bG + OFF_W1, btG, hU16, K_VAL, 16, ufKeep, false, true, false);
                        } else {
                            mad(cG, aG, bG + OFF_21, hU16, K_VAL, 16, ufKeep, false, false, true);
                            mad(cG + h16, aG, bG + OFF_W1, hU16, K_VAL, 16, ufKeep, false, false, true);
                        }
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    Load3dSymFast<SymK>(l0aPtr1, l1BaseP + 2ULL * l1KbStep, mTotalU16);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, plane, batchStep);
                    PipeBarrier<PIPE_M>();
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = l0aPtr0 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        mad(cG, aG, bG + OFF_21, hU16, K_VAL, 16, ufFlip, false, false, false);
                        mad(cG + h16, aG, bG, hU16, K_VAL, 32, ufKeep, false, false, false);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    PipeBarrier<PIPE_M>();
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems + h16;
                        __ca__ half* const aG = l0aPtr1 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems + OFF_48;
                        mad(cG, aG, bG, hU16, K_VAL, 48, ufFlip, false, false, false);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                } else if (wC1 == 2 && use3L0a) {
                    const uint8_t s0 = l0aSlot;
                    const uint8_t s1 = (s0 == 2U) ? 0U : static_cast<uint8_t>(s0 + 1U);
                    const uint8_t s2 = (s1 == 2U) ? 0U : static_cast<uint8_t>(s1 + 1U);
                    __ca__ half* const p0 = (s0 == 0U) ? l0aPtr0 : ((s0 == 1U) ? l0aPtr1 : l0aPtr2);
                    __ca__ half* const p1 = (s1 == 0U) ? l0aPtr0 : ((s1 == 1U) ? l0aPtr1 : l0aPtr2);
                    DW_WAIT_EV3(HardEvent::M_MTE1, s0);
                    if (fmatGCnt != gCnt) {
                        LoadData((s0 == 0U) ? l0a0 : ((s0 == 1U) ? l0a1 : l0a2), l1Cur, l3p);
                        fmatGCnt = gCnt;
                    } else {
                        Load3dSymFast<SymK>(p0, l1BaseP, mTotalU16);
                    }
                    DW_SET_EV3(HardEvent::MTE1_M, s0);
                    DW_WAIT_EV3(HardEvent::M_MTE1, s1);
                    Load3dSymFast<SymK>(p1, l1BaseP + l1KbStep, mTotalU16);
                    DW_SET_EV3(HardEvent::MTE1_M, s1);
                    PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, plane, batchStep);
                    if (!useUF)
                        DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    DW_WAIT_EV3(HardEvent::MTE1_M, s0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = p0 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        if (hasBias)
                            mad(cG, aG, bG, btCurAddr + static_cast<uint64_t>(lg) * 128ULL, hU16, K_VAL, 32, ufKeep,
                                false, true, false);
                        else
                            mad(cG, aG, bG, hU16, K_VAL, 32, ufKeep, false, false, true);
                    }
                    DW_SET_EV3(HardEvent::M_MTE1, s0);
                    PipeBarrier<PIPE_M>();
                    DW_WAIT_EV3(HardEvent::MTE1_M, s1);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = p1 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems + OFF_21;
                        mad(cG, aG, bG, hU16, K_VAL, 32, ufFlip, false, false, false);
                    }
                    DW_SET_EV3(HardEvent::M_MTE1, s1);
                    l0aSlot = s2;
                } else if (wC1 == 2) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    if (fmatGCnt != gCnt) {
                        LoadData(l0a0, l1Cur, l3p);
                        fmatGCnt = gCnt;
                    } else {
                        Load3dSymFast<SymK>(l0aPtr0, l1BaseP, mTotalU16);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    Load3dSymFast<SymK>(l0aPtr1, l1BaseP + l1KbStep, mTotalU16);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, plane, batchStep);
                    if (!useUF)
                        DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    if (needWaitB) {
                        DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                        needWaitB = false;
                    }
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = l0aPtr0 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems;
                        if (hasBias)
                            mad(cG, aG, bG, btCurAddr + static_cast<uint64_t>(lg) * 128ULL, hU16, K_VAL, 32, ufKeep,
                                false, true, false);
                        else
                            mad(cG, aG, bG, hU16, K_VAL, 32, ufKeep, false, false, true);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    PipeBarrier<PIPE_M>();
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = l0aPtr1 + static_cast<uint32_t>(g) * hKVal;
                        __cb__ half* const bG = l0bCurPtr + lg * chL0bElems + OFF_21;
                        mad(cG, aG, bG, hU16, K_VAL, 32, ufFlip, false, false, false);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                } else {
                    uint8_t curA = l0aSlot;
                    bool didPf = false;
                    DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                    if (fmatGCnt != gCnt) {
                        LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
                        fmatGCnt = gCnt;
                    } else {
                        Load3dSymFast<SymK>(curA ? l0aPtr1 : l0aPtr0, l1BaseP, mTotalU16);
                    }
                    DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                    if (!useUF)
                        DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                    for (int32_t ph = 0; ph < 3; ++ph) {
                        bool needBar = (ph > 0);
                        for (int32_t kb = ph; kb < wC1; kb += 3) {
                            int32_t nxtKb = kb + 3;
                            if (nxtKb >= wC1)
                                nxtKb = (ph + 1 < 3) ? (ph + 1) : -1;
                            const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                            if (nxtKb >= 0) {
                                DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                                Load3dSymFast<SymK>(nxtA ? l0aPtr1 : l0aPtr0,
                                                    l1BaseP + static_cast<uint64_t>(nxtKb) * l1KbStep, mTotalU16);
                                DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                            } else if (!didPf) {
                                PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, plane, batchStep);
                                didPf = true;
                            }
                            if (needBar) {
                                PipeBarrier<PIPE_M>();
                                needBar = false;
                            }
                            DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                            if (needWaitB) {
                                DW_WAIT_EV2(HardEvent::MTE1_M, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                                needWaitB = false;
                            }
                            __ca__ half* const aP = curA ? l0aPtr1 : l0aPtr0;
                            const uint32_t colOff = (kb == 0) ? 0U : static_cast<uint32_t>(kb - 1) * h16;
                            for (int32_t g = 0; g < gCnt; ++g) {
                                const uint32_t lg = static_cast<uint32_t>(cOff + g);
                                __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems + colOff;
                                __ca__ half* const aG = aP + static_cast<uint32_t>(g) * hKVal;
                                __cb__ half* const bBase = l0bCurPtr + lg * chL0bElems;
                                if (ph == 0) {
                                    if (kb == wC1 - 1) {
                                        if (hasBias) {
                                            const uint64_t btG = btCurAddr + static_cast<uint64_t>(lg) * btStepB;
                                            mad(cG, aG, bBase + OFF_21, btG, hU16, K_VAL, 16, ufKeep, false, true,
                                                false);
                                            mad(cG + h16, aG, bBase + OFF_W1, btG, hU16, K_VAL, 16, ufKeep, false, true,
                                                false);
                                        } else {
                                            mad(cG, aG, bBase + OFF_21, hU16, K_VAL, 16, ufKeep, false, false, true);
                                            mad(cG + h16, aG, bBase + OFF_W1, hU16, K_VAL, 16, ufKeep, false, false,
                                                true);
                                        }
                                    } else {
                                        const uint32_t bOff = (kb == 0) ? 0U : OFF_48;
                                        const uint16_t nDim = (kb == 0) ? 32U : 48U;
                                        if (hasBias)
                                            mad(cG, aG, bBase + bOff, btCurAddr + static_cast<uint64_t>(lg) * btStepB,
                                                hU16, K_VAL, nDim, ufKeep, false, true, false);
                                        else
                                            mad(cG, aG, bBase + bOff, hU16, K_VAL, nDim, ufKeep, false, false, true);
                                    }
                                } else if (ph == 1) {
                                    if (kb == 1) {
                                        mad(cG, aG, bBase + OFF_21, hU16, K_VAL, 16, ufFlip, false, false, false);
                                        mad(cG + h16, aG, bBase, hU16, K_VAL, 32, ufKeep, false, false, false);
                                    } else if (kb == wC1 - 1) {
                                        mad(cG, aG, bBase + OFF_21, hU16, K_VAL, 16, ufKeep, false, false, false);
                                        mad(cG + h16, aG, bBase + OFF_W1, hU16, K_VAL, 16, ufFlip, false, false, false);
                                    } else {
                                        mad(cG, aG, bBase + OFF_48, hU16, K_VAL, 48, ufKeep, false, false, false);
                                    }
                                } else {
                                    if (kb == wC1 - 1) {
                                        mad(cG, aG, bBase + OFF_21, hU16, K_VAL, 16, ufFlip, false, false, false);
                                        mad(cG + h16, aG, bBase + OFF_W1, hU16, K_VAL, 16, ufFlip, false, false, false);
                                    } else {
                                        mad(cG, aG, bBase + OFF_48, hU16, K_VAL, 48, ufFlip, false, false, false);
                                    }
                                }
                            }
                            DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                            curA = nxtA;
                        }
                    }
                    if (!didPf)
                        PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, plane, batchStep);
                    l0aSlot = curA;
                }
                if (!useUF)
                    DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (grpChanging) {
                    DW_SET_EV2(HardEvent::M_MTE1, curBSlot != 0U, EVENT_ID3, EVENT_ID4);
                }
                if (!useUF)
                    DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (gCnt != ndParaGCnt) {
                    if (ndParaGCnt > 0)
                        PipeBarrier<PIPE_FIX>(); // WAR: 确保旧 ND_PARA 下在途 Fixpipe 读完 SPR
                    const uint16_t srcNd = (gCnt > 1) ? static_cast<uint16_t>(wC1 * (ohPad >> 4)) : uint16_t(0);
                    const uint16_t dstNd = (gCnt > 1) ? static_cast<uint16_t>(plane) : uint16_t(0);
                    set_nd_para(static_cast<uint64_t>(gCnt) | (static_cast<uint64_t>(srcNd) << 16) |
                                (static_cast<uint64_t>(dstNd) << 32));
                    PipeBarrier<PIPE_FIX>(); // RAW: 确保新 ND_PARA 生效
                    ndParaGCnt = gCnt;
                }
                copy_matrix_cc_to_gm(yPtr + curN * batchStep + (cfg.cFirst + curW.aLo) * plane, l0cPtr, uint8_t(0),
                                     wRawU16, hRawU16, wRawU32, hU16, ufFlip, QuantMode_t::F322F16, uint8_t(0), false,
                                     true);
                if (!useUF)
                    DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (loadedWCh == waitedWCh && loadedWCh < numChI32) {
                    const int32_t pfNeedW = (!pfW.valid) ? numChI32 : static_cast<int32_t>(pfW.ciEnd);
                    if (pfNeedW > loadedWCh) {
                        const int32_t cb = loadedWCh;
                        const int32_t ce = (!splitWave2 || nextWFlag == 6) ? numChI32 : MinI32(numChI32, cb + 4);
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nextWFlag));
                        const uint16_t cntW = static_cast<uint16_t>(ce - cb);
                        DataCopy(l1WBase[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                 wsW[static_cast<uint64_t>(cb) * WMAT_ELEMS],
                                 DataCopyParams{1, static_cast<uint16_t>(cntW * W_BLK_LEN), 0, 0});
                        if (hasBias)
                            DataCopy(l1BBase[static_cast<uint32_t>(cb) * 16U],
                                     wsBias[static_cast<uint64_t>(cb) * 16ULL],
                                     DataCopyParams{1, static_cast<uint16_t>(cntW * 2U), 0, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        loadedWCh = ce;
                        ++nextWFlag;
                    }
                }
                curW = nxtW;
                NextChMergeWave(nxtW, cfg, maxGI64);
                ++gWave;
            }
            if (waitedWCh < loadedWCh) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                waitedWCh = loadedWCh;
            }
            while (loadedWCh < numChI32) {
                const int32_t cb = loadedWCh;
                const int32_t ce = (!splitWave2 || nextWFlag == 6) ? numChI32 : MinI32(numChI32, cb + 4);
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(nextWFlag));
                loadedWCh = ce;
                ++nextWFlag;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            if (use3L0a)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if (dblL0b)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            if (!useUF) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            }
        }
    }

    // 沿 M 轴合并通道，用 Fixpipe 分通道写回。
    __aicore__ static inline int32_t ComputeChMergePad0MaxG(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg)
    {
        const int64_t ohPad = ((d.oh + 15) / 16) * 16;
        const int64_t inPlane = d.h * d.w;
        const int64_t outPlane = d.oh * d.ow;
        if (cfg.offloadY || cfg.stagedX || cfg.rowGroups != 1 || cfg.rgGroups != 1 || d.pad != 0 || d.stride != 1 ||
            d.dilation != 1 || cfg.relMin != 0 || cfg.relMax != 1 || cfg.numSlots != 2 || cfg.numChCore < 2 ||
            d.n < 2 || (d.oh + d.kh - 1 != d.h) || d.oh < 16 || ohPad > 64 || inPlane > DwLimit::kMaxField16 ||
            outPlane > DwLimit::kMaxField16 || cfg.wC1 < 2 || cfg.owC1 < 1) {
            return 0;
        }
        const bool multiBg = (cfg.batchGroups > 1 || cfg.firstSubStart != 0 || cfg.lastSubEnd != 1);
        const int32_t minG = multiBg ? 3 : 2;
        const int32_t maxCand = (cfg.numChCore < 4) ? static_cast<int32_t>(cfg.numChCore) : 4;
        const uint64_t l0bLim = DecodeL0bBytes(d.tileWidth);
        const uint64_t l1Lim = DecodeL1LimitBytes(d.tileWidth);
        for (int32_t candG = maxCand; candG >= minG; --candG) {
            const uint64_t mL0aSlot = static_cast<uint64_t>(candG * ohPad) * static_cast<uint64_t>(d.kh * 16) * 2ULL;
            const uint64_t mL0bTot = static_cast<uint64_t>(candG) * cfg.wMatBytes;
            const uint64_t mL0cSlot = static_cast<uint64_t>(candG * cfg.owC1 * ohPad) * 64ULL;
            const uint64_t mBtTot = static_cast<uint64_t>(candG) * 64ULL;
            const uint64_t mL1Slot =
                ((static_cast<uint64_t>(candG * cfg.wC1 * d.h) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t mL1Tot =
                2ULL * mL1Slot + static_cast<uint64_t>(cfg.numChCore) * (cfg.wMatBytes + 64ULL) + 8192ULL;
            if (mL0aSlot <= 32768ULL && mL0bTot <= l0bLim && mL0cSlot <= 65536ULL && mBtTot <= 1024ULL &&
                mL1Tot <= l1Lim) {
                return candG;
            }
        }
        return 0;
    }

    __aicore__ __attribute__((noinline)) void RunAicChMergePad0(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                                GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                                                                GlobalTensor<float>& wsBias, int32_t maxG)
    {
        if ASCEND_IS_AIC {
            const bool hasBias = (d.hasBias != 0);
            const int64_t H = d.h, W = d.w, OH = d.oh, OW = d.ow;
            const int64_t ohPad = ((OH + 15) / 16) * 16;
            const int64_t inPlane = H * W, outPlane = OH * OW;
            const int64_t xBatchStep = d.c * inPlane, yBatchStep = d.c * outPlane;
            const int32_t wC1 = static_cast<int32_t>(cfg.wC1);
            const int32_t owC1 = static_cast<int32_t>(cfg.owC1);
            const int32_t kbMax = MinI32(wC1 - 1, owC1);
            const uint8_t khU8 = static_cast<uint8_t>(d.kh);
            const uint16_t kVal = static_cast<uint16_t>(d.kh * 16);
            const uint16_t ohPadU16 = static_cast<uint16_t>(ohPad);
            const uint32_t m16 = static_cast<uint32_t>(ohPad * 16);
            const uint32_t mKVal = static_cast<uint32_t>(ohPad) * static_cast<uint32_t>(kVal);
            const uint32_t khFracB = static_cast<uint32_t>(d.kh * 256);
            const uint32_t chL0bElems = static_cast<uint32_t>(cfg.wMatElems);
            const uint32_t chL0cElems = static_cast<uint32_t>(owC1) * m16;
            const uint16_t wBlkLen = static_cast<uint16_t>(cfg.wMatFrac * 16);
            const uint64_t l1SlotBytes = ((static_cast<uint64_t>(maxG * wC1 * H) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cSlotElems = static_cast<uint32_t>(maxG) * chL0cElems;
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(
                static_cast<uint32_t>(static_cast<uint64_t>(cfg.numChCore) * cfg.wMatElems));
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(32768U);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(static_cast<uint32_t>(maxG) * chL0bElems);
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l0a0 = l0aBase, l0a1 = l0aBase[16384U];
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
            LocalTensor<float> l1BBase, btBase;
            uint64_t btBaseAddr = 0ULL;
            if (hasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::B1, float>(static_cast<uint32_t>(cfg.numChCore) * 16U + 16U);
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                btBase = btAlloc.Alloc<TPosition::C2, float>(static_cast<uint32_t>(maxG) * 16U);
                btBaseAddr = static_cast<uint64_t>(btBase.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0aPtr1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __cb__ half* const l0bPtr = reinterpret_cast<__cb__ half*>(l0bBase.GetPhyAddr());
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            GlobalTensor<half> xGm, yGm;
            xGm.SetGlobalBuffer((__gm__ half*)x);
            yGm.SetGlobalBuffer((__gm__ half*)y);
            if (d.streamCubeInput != 0U) {
                xGm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            LoadData2DParams l2p{};
            l2p.repeatTimes = static_cast<uint8_t>(cfg.wMatFrac);
            l2p.srcStride = 1;
            LoadData3DParamsV2<half> l3p{};
            l3p.l1W = static_cast<uint16_t>(H);
            l3p.channelSize = 16;
            l3p.kExtension = kVal;
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = khU8;
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = 0;
            l3p.padList[1] = static_cast<uint8_t>(ohPad - OH);
            FixpipeParamsV220 fp{};
            fp.mSize = static_cast<uint16_t>(OH);
            fp.nSize = static_cast<uint16_t>(OW);
            fp.srcStride = ohPadU16;
            fp.dstStride = static_cast<uint32_t>(OW);
            fp.quantPre = QuantMode_t::F322F16;
            fp.unitFlag = 0;
            const int64_t maxGI64 = static_cast<int64_t>(maxG);
            ChMergeWave curW{0, 0, 0, 0, 0, 0, false};
            SeekChMergeWave(curW, cfg, maxGI64);
            ChMergeWave nxtW = curW;
            NextChMergeWave(nxtW, cfg, maxGI64);
            ChMergeWave pfW = nxtW;
            NextChMergeWave(pfW, cfg, maxGI64);
            if (curW.valid) {
                const int32_t g0 = static_cast<int32_t>(curW.aHi - curW.aLo);
                const int64_t n0 = curW.bg * cfg.batchChunk + curW.nOff;
                Nd2NzParams np0{};
                np0.ndNum = 1;
                np0.nValue = static_cast<uint16_t>(g0 * H);
                np0.dValue = static_cast<uint16_t>(W);
                np0.srcDValue = static_cast<uint16_t>(W);
                np0.dstNzC0Stride = static_cast<uint16_t>(g0 * H);
                np0.dstNzNStride = 1;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                DataCopy(l1In0, xGm[n0 * xBatchStep + (cfg.cFirst + curW.aLo) * inPlane], np0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            if (nxtW.valid) {
                const int32_t g1 = static_cast<int32_t>(nxtW.aHi - nxtW.aLo);
                const int64_t n1 = nxtW.bg * cfg.batchChunk + nxtW.nOff;
                Nd2NzParams np1{};
                np1.ndNum = 1;
                np1.nValue = static_cast<uint16_t>(g1 * H);
                np1.dValue = static_cast<uint16_t>(W);
                np1.srcDValue = static_cast<uint16_t>(W);
                np1.dstNzC0Stride = static_cast<uint16_t>(g1 * H);
                np1.dstNzNStride = 1;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                DataCopy(l1In1, xGm[n1 * xBatchStep + (cfg.cFirst + nxtW.aLo) * inPlane], np1);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }
            if (cfg.aicOnly) {
                const uint16_t cntAll = static_cast<uint16_t>(cfg.numChCore);
                DataCopy(l1WBase, wsW, DataCopyParams{1, static_cast<uint16_t>(cntAll * wBlkLen), 0, 0});
                if (hasBias)
                    FillL1BiasRange(l1BBase, cfg.bAddr, cfg.cFirst, static_cast<int32_t>(cfg.numChCore));
            } else {
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
                DataCopy(l1WBase, wsW, DataCopyParams{1, wBlkLen, 0, 0});
                if (hasBias)
                    DataCopy(l1BBase, wsBias, DataCopyParams{1, 2, 0, 0});
                if (cfg.numChCore > 1) {
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                    const uint16_t cnt1 = static_cast<uint16_t>(MinI64(4, cfg.numChCore) - 1);
                    DataCopy(l1WBase[cfg.wMatElems], wsW[cfg.wMatElems],
                             DataCopyParams{1, static_cast<uint16_t>(cnt1 * wBlkLen), 0, 0});
                    if (hasBias)
                        DataCopy(l1BBase[16U], wsBias[16ULL],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt1 * 2U), 0, 0});
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            bool loadedWave2W = cfg.aicOnly || (cfg.numChCore <= 4);
            bool waitedWave2W = loadedWave2W;
            int64_t loadedCiGrp = -1;
            bool needWaitB = false;
            int32_t fmatGCnt = 0;
            uint8_t l0aSlot = 0U;
            uint64_t gWave = 0ULL;
            while (curW.valid) {
                if (curW.ciGrp != loadedCiGrp) {
                    if ((curW.ciEnd > 4) && !waitedWave2W) {
                        if (!loadedWave2W) {
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                            const uint16_t cnt2 = static_cast<uint16_t>(cfg.numChCore - 4);
                            DataCopy(l1WBase[4ULL * cfg.wMatElems], wsW[4ULL * cfg.wMatElems],
                                     DataCopyParams{1, static_cast<uint16_t>(cnt2 * wBlkLen), 0, 0});
                            if (hasBias)
                                DataCopy(l1BBase[64U], wsBias[64ULL],
                                         DataCopyParams{1, static_cast<uint16_t>(cnt2 * 2U), 0, 0});
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            loadedWave2W = true;
                        }
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        waitedWave2W = true;
                    }
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                    const int32_t grpCnt = static_cast<int32_t>(curW.ciEnd - curW.ciGrp);
                    for (int32_t g = 0; g < grpCnt; ++g) {
                        LoadGenL0B(l0bBase[static_cast<uint32_t>(g) * chL0bElems],
                                   l1WBase[static_cast<uint64_t>(curW.ciGrp + g) * cfg.wMatElems], l2p,
                                   static_cast<int32_t>(d.kh), static_cast<int32_t>(cfg.numSlots), cfg.aicOnly);
                        if (hasBias)
                            DataCopy(btBase[static_cast<uint32_t>(g) * 16U],
                                     l1BBase[static_cast<uint32_t>(curW.ciGrp + g) * 16U], DataCopyParams{1, 1, 0, 0});
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
                    needWaitB = true;
                    loadedCiGrp = curW.ciGrp;
                }
                const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                const int32_t gCnt = static_cast<int32_t>(curW.aHi - curW.aLo);
                const int32_t cOff = static_cast<int32_t>(curW.aLo - curW.ciGrp);
                const int64_t curN = curW.bg * cfg.batchChunk + curW.nOff;
                const bool grpChanging = (!nxtW.valid || nxtW.ciGrp != curW.ciGrp);
                const uint16_t mTotalU16 = static_cast<uint16_t>(gCnt * ohPad);
                const uint64_t l1KbStep = static_cast<uint64_t>(gCnt * H) * 16ULL;
                l3p.l1H = static_cast<uint16_t>(gCnt);
                l3p.mExtension = mTotalU16;
                fp.ndNum = static_cast<uint16_t>(gCnt);
                fp.srcNdStride = (gCnt > 1) ? static_cast<uint16_t>(owC1 * (ohPad >> 4)) : 0;
                fp.dstNdStride = (gCnt > 1) ? static_cast<uint16_t>(outPlane) : 0;
                DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                auto l1Cur = bs ? l1In1 : l1In0;
                auto l0cCur = bs ? l0c1 : l0c0;
                __cbuf__ half* const l1BaseP = reinterpret_cast<__cbuf__ half*>(l1Cur.GetPhyAddr());
                __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                uint8_t curA = l0aSlot;
                int32_t loadRem = kbMax;
                DW_WAIT_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                if (fmatGCnt != gCnt) {
                    LoadData(curA ? l0a1 : l0a0, l1Cur, l3p);
                    fmatGCnt = gCnt;
                } else {
                    Load3dHalfFast(curA ? l0aPtr1 : l0aPtr0, l1BaseP, kVal, mTotalU16, 1U, khU8, 1U);
                }
                DW_SET_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                for (int32_t kb = 0; kb <= kbMax; kb += 2) {
                    const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                    const int32_t nxtKb = (kb + 2 <= kbMax) ? (kb + 2) : 1;
                    DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                    Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1BaseP + static_cast<uint64_t>(nxtKb) * l1KbStep, kVal,
                                   mTotalU16, 1U, khU8, 1U);
                    DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                    if (--loadRem == 0)
                        PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, inPlane, xBatchStep);
                    DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                    if (needWaitB) {
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
                        needWaitB = false;
                    }
                    __ca__ half* const aP = curA ? l0aPtr1 : l0aPtr0;
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = aP + static_cast<uint32_t>(g) * mKVal;
                        __cb__ half* const bG = l0bPtr + lg * chL0bElems;
                        const uint64_t btG = btBaseAddr + static_cast<uint64_t>(lg) * 64ULL;
                        if (kb >= 2 && kb - 1 < owC1) {
                            __cc__ float* const cPrev = cG + static_cast<uint32_t>(kb - 1) * m16;
                            if (hasBias)
                                mad(cPrev, aG, bG + khFracB, btG, ohPadU16, kVal, 16, 0, false, true, false);
                            else
                                mad(cPrev, aG, bG + khFracB, ohPadU16, kVal, 16, 0, false, false, true);
                        }
                        if (kb < owC1) {
                            __cc__ float* const cCur = cG + static_cast<uint32_t>(kb) * m16;
                            if (hasBias)
                                mad(cCur, aG, bG, btG, ohPadU16, kVal, 16, 0, false, true, false);
                            else
                                mad(cCur, aG, bG, ohPadU16, kVal, 16, 0, false, false, true);
                        }
                    }
                    DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                    curA = nxtA;
                }
                PipeBarrier<PIPE_M>();
                for (int32_t kb = 1; kb <= kbMax; kb += 2) {
                    const uint8_t nxtA = static_cast<uint8_t>(curA ^ 1U);
                    if (kb + 2 <= kbMax) {
                        DW_WAIT_EV2(HardEvent::M_MTE1, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        Load3dHalfFast(nxtA ? l0aPtr1 : l0aPtr0, l1BaseP + static_cast<uint64_t>(kb + 2) * l1KbStep,
                                       kVal, mTotalU16, 1U, khU8, 1U);
                        DW_SET_EV2(HardEvent::MTE1_M, nxtA != 0U, EVENT_ID0, EVENT_ID1);
                        if (--loadRem == 0)
                            PrefetchChMergeWave(pfW, cfg, maxGI64, bs, l1Cur, xGm, H, W, inPlane, xBatchStep);
                    }
                    DW_WAIT_EV2(HardEvent::MTE1_M, curA != 0U, EVENT_ID0, EVENT_ID1);
                    __ca__ half* const aP = curA ? l0aPtr1 : l0aPtr0;
                    for (int32_t g = 0; g < gCnt; ++g) {
                        const uint32_t lg = static_cast<uint32_t>(cOff + g);
                        __cc__ float* const cG = l0cPtr + static_cast<uint32_t>(g) * chL0cElems;
                        __ca__ half* const aG = aP + static_cast<uint32_t>(g) * mKVal;
                        __cb__ half* const bG = l0bPtr + lg * chL0bElems;
                        if (kb - 1 < owC1) {
                            mad(cG + static_cast<uint32_t>(kb - 1) * m16, aG, bG + khFracB, ohPadU16, kVal, 16, 0,
                                false, false, false);
                        }
                        if (kb < owC1) {
                            __cc__ float* const cCur = cG + static_cast<uint32_t>(kb) * m16;
                            if (kb + 1 <= kbMax) {
                                mad(cCur, aG, bG, ohPadU16, kVal, 16, 0, false, false, false);
                            } else {
                                const uint64_t btG = btBaseAddr + static_cast<uint64_t>(lg) * 64ULL;
                                if (hasBias)
                                    mad(cCur, aG, bG, btG, ohPadU16, kVal, 16, 0, false, true, false);
                                else
                                    mad(cCur, aG, bG, ohPadU16, kVal, 16, 0, false, false, true);
                            }
                        }
                    }
                    DW_SET_EV2(HardEvent::M_MTE1, curA != 0U, EVENT_ID0, EVENT_ID1);
                    curA = nxtA;
                }
                l0aSlot = curA;
                DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (grpChanging)
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[curN * yBatchStep + (cfg.cFirst + curW.aLo) * outPlane], l0cCur,
                                                    fp);
                DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (!loadedWave2W && (!pfW.valid || pfW.ciEnd > 4)) {
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                    const uint16_t cnt2 = static_cast<uint16_t>(cfg.numChCore - 4);
                    DataCopy(l1WBase[4ULL * cfg.wMatElems], wsW[4ULL * cfg.wMatElems],
                             DataCopyParams{1, static_cast<uint16_t>(cnt2 * wBlkLen), 0, 0});
                    if (hasBias)
                        DataCopy(l1BBase[64U], wsBias[64ULL],
                                 DataCopyParams{1, static_cast<uint16_t>(cnt2 * 2U), 0, 0});
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    loadedWave2W = true;
                }
                curW = nxtW;
                NextChMergeWave(nxtW, cfg, maxGI64);
                ++gWave;
            }
            if (!loadedWave2W) {
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
            } else if (!waitedWave2W) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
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

    template <bool IsSym>
    __aicore__ __attribute__((noinline)) void
    RunAicRg1(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg, GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
              GlobalTensor<float>& wsBias, GlobalTensor<half>& wsY0, GlobalTensor<half>& wsY1)
    {
        if ASCEND_IS_AIC {
            const int32_t symK = IsSym ? static_cast<int32_t>(d.kh) : 0;
            const bool hasBias = (d.hasBias != 0);
            const int64_t inPlane = d.h * d.w;
            const int64_t outPlane = d.oh * d.ow;
            const int64_t xBatchStep = d.c * inPlane;
            const int64_t yBatchStep = d.c * outPlane;
            const int64_t khVal = IsSym ? static_cast<int64_t>(symK) : d.kh;
            const int64_t padVal = IsSym ? static_cast<int64_t>(symK / 2) : d.pad;
            const int64_t bWave = cfg.bWave;
            const int32_t curBI32 = static_cast<int32_t>(bWave);
            const int32_t khFracB = IsSym ? (symK * 256) : static_cast<int32_t>(d.kh * 256);
            const uint16_t kVal = IsSym ? static_cast<uint16_t>(symK * 16) : static_cast<uint16_t>(d.kh * 16);
            const uint16_t wBlockLen =
                IsSym ? static_cast<uint16_t>(symK * 48) : static_cast<uint16_t>(cfg.wMatFrac * 16);
            const uint64_t wMatElemsC = IsSym ? static_cast<uint64_t>(symK * 768) : cfg.wMatElems;
            const uint64_t wMatBytesC = IsSym ? static_cast<uint64_t>(symK * 1536) : cfg.wMatBytes;
            const int32_t wC1I32 = static_cast<int32_t>(cfg.wC1);
            const int32_t owC1I32 = IsSym ? wC1I32 : static_cast<int32_t>(cfg.owC1);
            const int32_t relMinI32 = IsSym ? -1 : static_cast<int32_t>(cfg.relMin);
            const int32_t relMaxI32 = IsSym ? 1 : static_cast<int32_t>(cfg.relMax);
            const int32_t nbToKb = IsSym ? 1 : static_cast<int32_t>(d.stride);
            const int32_t kbMax = IsSym ? (wC1I32 - 1) : MinI32(wC1I32 - 1, (owC1I32 - 1) * nbToKb + relMaxI32);
            const bool isS2K3 = (!IsSym && d.stride == 2 && d.kh == 3 && d.kw == 3 && d.pad == 1 && d.dilation == 1 &&
                                 cfg.numSlots == 3 && wC1I32 == 2 * owC1I32 && owC1I32 >= 2);
            const int64_t ohPad = ((d.oh + 15) / 16) * 16;
            const uint8_t padTop = static_cast<uint8_t>(padVal);
            const int64_t winBot = (d.oh - 1) * (IsSym ? 1 : d.stride) + (khVal - 1) - padVal;
            const int64_t ihLast = MinI64(d.h - 1, winBot);
            const int64_t validInRows = ihLast + 1;
            const uint8_t padBot = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
            const uint8_t padRight = static_cast<uint8_t>(padBot + (ohPad - d.oh) * (IsSym ? 1 : d.stride));
            const uint64_t l1SlotBytes =
                ((static_cast<uint64_t>(bWave * cfg.wC1 * validInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cSlotElems = static_cast<uint32_t>(bWave * cfg.owC1 * ohPad * 16);
            InitSocState();
            const bool bulkL1W =
                (cfg.numChCore > 1) &&
                (2ULL * l1SlotBytes + static_cast<uint64_t>(cfg.numChCore) * (wMatBytesC + 64ULL) + 8192ULL <=
                 DecodeL1LimitBytes(d.tileWidth));
            if constexpr (IsSym) {
                const int32_t maxG = (symK == 3)
                                         ? ComputeChMergeMaxG<3>(d, cfg)
                                         : (symK == 5 ? ComputeChMergeMaxG<5>(d, cfg) : ComputeChMergeMaxG<7>(d, cfg));
                if (maxG >= 2) {
                    if (symK == 3)
                        RunAicChMerge<-1, 3>(d, cfg, x, y, wsW, wsBias, maxG, cfg.aicOnly);
                    else if (symK == 5)
                        RunAicChMerge<-1, 5>(d, cfg, x, y, wsW, wsBias, maxG, cfg.aicOnly);
                    else
                        RunAicChMerge<-1, 7>(d, cfg, x, y, wsW, wsBias, maxG, cfg.aicOnly);
                    return;
                }
            }
            const int32_t mTotal = curBI32 * static_cast<int32_t>(ohPad);
            const uint32_t l0aTileBytes = static_cast<uint32_t>(mTotal) * static_cast<uint32_t>(kVal) * 2U;
            const bool useUF = IsSym && (wC1I32 >= 2) && ((d.oh & 15) == 0);
            const bool isSymW32 = useUF && IsSym && (wC1I32 == 2);
            const bool use3L0a = useUF && IsSym && (!isSymW32) && (l0aTileBytes <= DwLimit::kL0aTripleSlotBytes);
            const uint32_t l0aStep = use3L0a ? 10752U : 16384U;
            const uint64_t rg1L0bStep = IsSym ? (2ULL * wMatElemsC) : (isS2K3 ? 3072ULL : wMatElemsC);
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(
                static_cast<uint32_t>((bulkL1W ? static_cast<uint64_t>(cfg.numChCore) : 2ULL) * wMatElemsC));
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(32768U);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(static_cast<uint32_t>(2ULL * rg1L0bStep));
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[wMatElemsC];
            auto l0a0 = l0aBase, l0a1 = l0aBase[l0aStep], l0a2 = l0aBase[use3L0a ? (2U * l0aStep) : 0U];
            auto l0b0 = l0bBase, l0b1 = l0bBase[rg1L0bStep];
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
            LocalTensor<float> l1BBase, l1Bias0, l1Bias1, bt0, bt1;
            uint64_t btAddr0 = 0ULL, btAddr1 = 0ULL;
            if (hasBias) {
                l1BBase = l1Alloc.Alloc<TPosition::B1, float>(
                    bulkL1W ? (static_cast<uint32_t>(cfg.numChCore) * 16U + 16U) : 64U);
                l1Bias0 = l1BBase;
                l1Bias1 = l1BBase[bulkL1W ? 16U : 32U];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                auto btBase = btAlloc.Alloc<TPosition::C2, float>(IsSym ? 128U : 64U);
                bt0 = btBase;
                bt1 = btBase[IsSym ? 64U : 32U];
                btAddr0 = static_cast<uint64_t>(bt0.GetPhyAddr());
                btAddr1 = static_cast<uint64_t>(bt1.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0aPtr1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __ca__ half* const l0aPtr2 = reinterpret_cast<__ca__ half*>(l0a2.GetPhyAddr());
            __cb__ half* const l0bPtr0 = reinterpret_cast<__cb__ half*>(l0b0.GetPhyAddr());
            __cb__ half* const l0bPtr1 = reinterpret_cast<__cb__ half*>(l0b1.GetPhyAddr());
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM1M2{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM2M1{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM1M2{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM2M1{};
            constexpr event_t evAM0 = EVENT_ID0;
            constexpr event_t evAM1 = EVENT_ID1;
            constexpr event_t evAM2 = EVENT_ID2;
            constexpr event_t evA1M0 = EVENT_ID0;
            constexpr event_t evA1M1 = EVENT_ID1;
            constexpr event_t evA1M2 = EVENT_ID2;
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM_M1{};
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM1_M{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evMFix{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evFixM{};
            SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[1]);
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[1]);
            SetFlag<HardEvent::M_MTE1>(evAM0);
            SetFlag<HardEvent::M_MTE1>(evAM1);
            if (use3L0a)
                SetFlag<HardEvent::M_MTE1>(evAM2);
            SetFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            SetFlag<HardEvent::M_MTE1>(evBM_M1[1]);
            if (!useUF) {
                SetFlag<HardEvent::FIX_M>(evFixM[0]);
                SetFlag<HardEvent::FIX_M>(evFixM[1]);
            }
            GlobalTensor<half> xGm, yGm;
            xGm.SetGlobalBuffer((__gm__ half*)x);
            yGm.SetGlobalBuffer((__gm__ half*)y);
            if (d.streamCubeInput != 0U) {
                xGm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            const uint16_t mU16 = static_cast<uint16_t>(mTotal);
            const uint32_t mTotal16 = static_cast<uint32_t>(mTotal) * 16U;
            const uint64_t l1BatchStep = static_cast<uint64_t>(validInRows) * 16ULL;
            const uint64_t l1KbStep = static_cast<uint64_t>(curBI32 * static_cast<int32_t>(validInRows)) * 16ULL;
            const uint32_t l0cBatchStep = static_cast<uint32_t>(ohPad * 16);
            Nd2NzParams np{};
            np.ndNum = 1;
            np.nValue = static_cast<uint16_t>(validInRows);
            np.dValue = static_cast<uint16_t>(d.w);
            np.srcDValue = static_cast<uint16_t>(d.w);
            np.dstNzC0Stride = static_cast<uint16_t>(curBI32 * static_cast<int32_t>(validInRows));
            np.dstNzNStride = 1;
            LoadData2DParams l2p{};
            l2p.repeatTimes = IsSym ? static_cast<uint8_t>(symK * 3) : static_cast<uint8_t>(cfg.wMatFrac);
            l2p.srcStride = 1;
            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = static_cast<uint16_t>(curBI32);
            l3p.l1W = static_cast<uint16_t>(validInRows);
            l3p.channelSize = 16;
            l3p.kExtension = kVal;
            l3p.mExtension = mU16;
            l3p.strideH = 1;
            l3p.strideW = IsSym ? uint8_t(1) : static_cast<uint8_t>(d.stride);
            l3p.filterH = 1;
            l3p.filterW = IsSym ? static_cast<uint8_t>(symK) : static_cast<uint8_t>(d.kh);
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = padTop;
            l3p.padList[1] = padRight;
            const int64_t owAl16 = cfg.owC1 * 16;
            const bool offY = cfg.offloadY;
            const bool offYContig = offY && (d.oh == ohPad);
            const bool offYFused =
                offY && !offYContig && !useUF && (bWave > 1) && (d.oh * owAl16 <= DwLimit::kMaxField16);
            const bool fusedFixNd = (!offY) && (!useUF) && (bWave > 1 && yBatchStep <= DwLimit::kMaxField16);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);
            __gm__ half* const wsYPtr0 = offY ? const_cast<__gm__ half*>(wsY0.GetPhyAddr()) : nullptr;
            __gm__ half* const wsYPtr1 = offY ? const_cast<__gm__ half*>(wsY1.GetPhyAddr()) : nullptr;
            const uint16_t fixNSize = static_cast<uint16_t>(offY ? owAl16 : d.ow);
            const uint16_t fixMSize = offYContig ? mU16 : static_cast<uint16_t>(d.oh);
            const uint32_t fixDstStride = static_cast<uint32_t>(offY ? owAl16 : d.ow);
            const uint8_t ufU8 = useUF ? uint8_t(3) : uint8_t(0);
            const uint64_t fixNdPara =
                offY ? (offYFused ? (static_cast<uint64_t>(bWave) | (static_cast<uint64_t>(ohPad >> 4) << 16) |
                                     (static_cast<uint64_t>(d.oh * owAl16) << 32))
                                  : 1ULL)
                     : (fusedFixNd ? (static_cast<uint64_t>(bWave) | (static_cast<uint64_t>(ohPad >> 4) << 16) |
                                      (static_cast<uint64_t>(yBatchStep) << 32))
                                   : 1ULL);
            // 循环外单次配置 ND_PARA，消除热循环内每次高阶 Fixpipe 的隐藏 PipeBarrier<PIPE_FIX>()
            set_nd_para(fixNdPara);
            PipeBarrier<PIPE_FIX>(); // RAW: 确保 ND_PARA 生效后再发射 copy_matrix_cc_to_gm
            const int64_t bWavesPerBg =
                static_cast<int64_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(bWave));
            int64_t ci = 0;
            int64_t bg = cfg.firstSubStart;
            int64_t bgEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : cfg.batchGroups;
            int64_t wb = 0;
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            const int64_t xBase0 = ((bg * cfg.batchChunk) * d.c + cfg.cFirst) * inPlane;
            for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                DataCopy(l1In0[static_cast<uint64_t>(bIdx) * l1BatchStep], xGm[xBase0 + bIdx * xBatchStep], np);
            }
            SetFlag<HardEvent::MTE2_MTE1>(evInM2M1[0]);
            if (!cfg.aicOnly)
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            if (cfg.aicOnly && bulkL1W) {
                const uint16_t cntAll = static_cast<uint16_t>(cfg.numChCore);
                DataCopy(l1WBase, wsW, DataCopyParams{1, static_cast<uint16_t>(cntAll * wBlockLen), 0, 0});
                if (hasBias)
                    FillL1BiasRange(l1BBase, cfg.bAddr, cfg.cFirst, static_cast<int32_t>(cfg.numChCore));
            } else {
                DataCopy(l1W0, wsW, DataCopyParams{1, wBlockLen, 0, 0});
                if (hasBias) {
                    if (cfg.aicOnly)
                        FillL1BiasRange(l1Bias0, cfg.bAddr, cfg.cFirst, 1);
                    else
                        DataCopy(l1Bias0, wsBias, DataCopyParams{1, 2, 0, 0});
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
            // 在 MTE2 等待 AIV 首波权重期间，空闲 MTE1 提前完成首波 FMAT 初始化与 kb=0 装入 L0A0
            bool fmatReady = false;
            bool preloadedL0a0 = false;
            if (IsSym ? (!isSymW32) : true) {
                WaitFlag<HardEvent::MTE2_MTE1>(evInM2M1[0]);
                WaitFlag<HardEvent::M_MTE1>(evAM0);
                LoadData(l0a0, l1In0, l3p);
                SetFlag<HardEvent::MTE1_M>(evA1M0);
                fmatReady = true;
                preloadedL0a0 = true;
            }
            WaitFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            if constexpr (IsSym) {
                if (isSymW32)
                    LoadSymW32L0B(symK, l0b0, l1W0, cfg.aicOnly);
                else
                    LoadSymL0B(symK, l0b0, l1W0, l2p, cfg.aicOnly);
            } else if (isS2K3) {
                LoadS2K3L0B(l0b0, l1W0, cfg.aicOnly);
            } else {
                LoadGenL0B(l0b0, l1W0, l2p, static_cast<int32_t>(d.kh), static_cast<int32_t>(cfg.numSlots),
                           cfg.aicOnly);
            }
            if (hasBias) {
                if constexpr (IsSym) {
                    LoadSymBias48(bt0, l1Bias0);
                } else {
                    DataCopy(bt0, l1Bias0, DataCopyParams{1, 1, 0, 0});
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            SetFlag<HardEvent::MTE1_M>(evBM1_M[0]);
            bool needWaitB = true;
            uint8_t l0aSlot = 0U;
            uint64_t gWave = 0ULL;
            while (ci < cfg.numChCore) {
                const uint8_t ws = static_cast<uint8_t>(ci & 1);
                __cb__ half* const l0bPtr = ws ? l0bPtr1 : l0bPtr0;
                const uint64_t btAddr = ws ? btAddr1 : btAddr0;
                const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                int64_t nCi = ci, nBg = bg, nBgEnd = bgEnd, nWb = wb + 1;
                if (nWb == bWavesPerBg) {
                    nWb = 0;
                    ++nBg;
                    if (nBg == nBgEnd) {
                        ++nCi;
                        nBg = 0;
                        nBgEnd = (nCi == cfg.numChCore - 1) ? cfg.lastSubEnd : cfg.batchGroups;
                    }
                }
                const bool hasNext = (nCi < cfg.numChCore);
                const bool chChanging = (!hasNext || nCi != ci);
                if (hasNext) {
                    // 异步发射下一波 X 预取；非 bulkL1W 且 nCi!=1/4 的常规通道权重也并发预取与本波 MMAD 重叠，仅将 nCi==1/4 的跨核等待后置防锁步。
                    const uint8_t nbs = bs ^ 1U;
                    auto l1Nxt = nbs ? l1In1 : l1In0;
                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, nbs != 0U, EVENT_ID0, EVENT_ID1);
                    const int64_t nNb = nBg * cfg.batchChunk + nWb * bWave;
                    const int64_t xBaseN = (nNb * d.c + (cfg.cFirst + nCi)) * inPlane;
                    for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                        DataCopy(l1Nxt[static_cast<uint64_t>(bIdx) * l1BatchStep], xGm[xBaseN + bIdx * xBatchStep], np);
                    }
                    DW_SET_EV2(HardEvent::MTE2_MTE1, nbs != 0U, EVENT_ID0, EVENT_ID1);
                    if (chChanging && !bulkL1W && (cfg.aicOnly || (nCi != 1 && nCi != 4))) {
                        const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                        DataCopy(nws ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * wMatElemsC],
                                 DataCopyParams{1, wBlockLen, 0, 0});
                        if (hasBias) {
                            if (cfg.aicOnly)
                                FillL1BiasRange(nws ? l1Bias1 : l1Bias0, cfg.bAddr, cfg.cFirst + nCi, 1);
                            else
                                DataCopy(nws ? l1Bias1 : l1Bias0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                         DataCopyParams{1, 2, 0, 0});
                        }
                        DW_SET_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                    }
                }
                if (!preloadedL0a0) {
                    DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                if (!useUF) {
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                auto l1Cur = bs ? l1In1 : l1In0;
                auto l0cCur = bs ? l0c1 : l0c0;
                __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                if constexpr (IsSym) {
                    if (useUF) {
                        if (isSymW32) {
                            EmitSymW32Mmad<true>(symK, hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr,
                                                 btAddr, mU16, l1KbStep, l3p, !fmatReady, needWaitB, ws);
                        } else if (use3L0a) {
                            EmitSym3Mmad<true, true>(symK, hasBias, l1Cur, l0a0, l0a1, l0a2, l0aPtr0, l0aPtr1, l0aPtr2,
                                                     l0bPtr, l0cPtr, btAddr, mU16, mTotal16, l1KbStep, kbMax, l3p,
                                                     !fmatReady, needWaitB, evBM1_M[ws], evAM0, evAM1, evAM2, evA1M0,
                                                     evA1M1, evA1M2, l0aSlot, preloadedL0a0);
                        } else {
                            EmitSym3Mmad<false, true>(symK, hasBias, l1Cur, l0a0, l0a1, l0a2, l0aPtr0, l0aPtr1, l0aPtr2,
                                                      l0bPtr, l0cPtr, btAddr, mU16, mTotal16, l1KbStep, kbMax, l3p,
                                                      !fmatReady, needWaitB, evBM1_M[ws], evAM0, evAM1, evAM2, evA1M0,
                                                      evA1M1, evA1M2, l0aSlot, preloadedL0a0);
                        }
                    } else {
                        EmitSym3MmadNoUF(symK, hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr,
                                         mU16, mTotal16, l1KbStep, kbMax, l3p, !fmatReady, needWaitB, evBM1_M[ws],
                                         l0aSlot, preloadedL0a0);
                    }
                } else if (isS2K3) {
                    EmitS2K3Mmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr, mU16, mTotal16,
                                 l1KbStep, owC1I32, l3p, !fmatReady, needWaitB, evBM1_M[ws], evAM0, evAM1, evA1M0,
                                 evA1M1, l0aSlot, preloadedL0a0);
                } else {
                    EmitGenMmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr, mU16, kVal,
                                mTotal16, l1KbStep, kbMax, owC1I32, relMinI32, relMaxI32, khFracB, l3p, !fmatReady,
                                needWaitB, evBM1_M[ws], evAM0, evAM1, evA1M0, evA1M1, l0aSlot, nbToKb, preloadedL0a0);
                }
                preloadedL0a0 = false;
                fmatReady = true;
                DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (!useUF) {
                    DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                if (chChanging) {
                    DW_SET_EV2(HardEvent::M_MTE1, ws != 0U, EVENT_ID3, EVENT_ID4);
                    if (hasNext)
                        needWaitB = true;
                }
                if (!useUF) {
                    DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                if (offY) {
                    if (gWave >= 2ULL) {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_FIX>(static_cast<uint16_t>(6U + bs));
                    }
                    __gm__ half* const wsYPtr = bs ? wsYPtr1 : wsYPtr0;
                    if (offYContig || offYFused || bWave == 1) {
                        copy_matrix_cc_to_gm(wsYPtr, l0cPtr, uint8_t(0), fixNSize, fixMSize, fixDstStride, mU16, ufU8,
                                             QuantMode_t::F322F16, uint8_t(0), false, true);
                    } else {
                        const int64_t wsBStep = d.oh * owAl16;
                        __gm__ half* wsDst = wsYPtr;
                        __cc__ float* cSrc = l0cPtr;
                        for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                            copy_matrix_cc_to_gm(wsDst, cSrc, uint8_t(0), fixNSize, fixMSize, fixDstStride, mU16, ufU8,
                                                 QuantMode_t::F322F16, uint8_t(0), false, true);
                            wsDst += wsBStep;
                            cSrc += l0cBatchStep;
                        }
                    }
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_FIX>(static_cast<uint16_t>(4U + bs));
                } else {
                    const int64_t nbCur = bg * cfg.batchChunk + wb * bWave;
                    const int64_t yBase = (nbCur * d.c + (cfg.cFirst + ci)) * outPlane;
                    if (fusedFixNd) {
                        copy_matrix_cc_to_gm(yPtr + yBase, l0cPtr, uint8_t(0), fixNSize, fixMSize, fixDstStride, mU16,
                                             ufU8, QuantMode_t::F322F16, uint8_t(0), false, true);
                    } else {
                        __gm__ half* yDst = yPtr + yBase;
                        __cc__ float* cSrc = l0cPtr;
                        for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                            copy_matrix_cc_to_gm(yDst, cSrc, uint8_t(0), fixNSize, fixMSize, fixDstStride, mU16, ufU8,
                                                 QuantMode_t::F322F16, uint8_t(0), false, true);
                            yDst += yBatchStep;
                            cSrc += l0cBatchStep;
                        }
                    }
                }
                if (!useUF) {
                    DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                if (chChanging && hasNext) {
                    const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                    if (bulkL1W) {
                        if (!cfg.aicOnly) {
                            if (nCi == 1) {
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                                const uint16_t cnt1 = static_cast<uint16_t>(MinI64(4, cfg.numChCore) - 1);
                                DataCopy(l1WBase[wMatElemsC], wsW[wMatElemsC],
                                         DataCopyParams{1, static_cast<uint16_t>(cnt1 * wBlockLen), 0, 0});
                                if (hasBias) {
                                    DataCopy(l1BBase[16U], wsBias[16ULL],
                                             DataCopyParams{1, static_cast<uint16_t>(cnt1 * 2U), 0, 0});
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            } else if (nCi == 4) {
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                                const uint16_t cnt2 = static_cast<uint16_t>(cfg.numChCore - 4);
                                DataCopy(l1WBase[4ULL * wMatElemsC], wsW[4ULL * wMatElemsC],
                                         DataCopyParams{1, static_cast<uint16_t>(cnt2 * wBlockLen), 0, 0});
                                if (hasBias) {
                                    DataCopy(l1BBase[64U], wsBias[64ULL],
                                             DataCopyParams{1, static_cast<uint16_t>(cnt2 * 2U), 0, 0});
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            }
                        }
                    } else {
                        if (!cfg.aicOnly && (nCi == 1 || nCi == 4)) {
                            if (nCi == 1)
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                            else
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                            DW_WAIT_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                            DataCopy(nws ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * wMatElemsC],
                                     DataCopyParams{1, wBlockLen, 0, 0});
                            if (hasBias) {
                                DataCopy(nws ? l1Bias1 : l1Bias0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                         DataCopyParams{1, 2, 0, 0});
                            }
                            DW_SET_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                        }
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                    }
                    DW_WAIT_EV2(HardEvent::M_MTE1, nws != 0U, EVENT_ID3, EVENT_ID4);
                    auto l1WSrc = bulkL1W ? l1WBase[static_cast<uint64_t>(nCi) * wMatElemsC] : (nws ? l1W1 : l1W0);
                    if constexpr (IsSym) {
                        if (isSymW32)
                            LoadSymW32L0B(symK, nws ? l0b1 : l0b0, l1WSrc, cfg.aicOnly);
                        else
                            LoadSymL0B(symK, nws ? l0b1 : l0b0, l1WSrc, l2p, cfg.aicOnly);
                    } else if (isS2K3) {
                        LoadS2K3L0B(nws ? l0b1 : l0b0, l1WSrc, cfg.aicOnly);
                    } else {
                        LoadGenL0B(nws ? l0b1 : l0b0, l1WSrc, l2p, static_cast<int32_t>(d.kh),
                                   static_cast<int32_t>(cfg.numSlots), cfg.aicOnly);
                    }
                    if (hasBias) {
                        auto l1BSrc = bulkL1W ? l1BBase[static_cast<uint32_t>(nCi) * 16U] : (nws ? l1Bias1 : l1Bias0);
                        if constexpr (IsSym) {
                            LoadSymBias48(nws ? bt1 : bt0, l1BSrc);
                        } else {
                            DataCopy(nws ? bt1 : bt0, l1BSrc, DataCopyParams{1, 1, 0, 0});
                        }
                    }
                    if (!bulkL1W)
                        DW_SET_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                    DW_SET_EV2(HardEvent::MTE1_M, nws != 0U, EVENT_ID3, EVENT_ID4);
                }
                ci = nCi;
                bg = nBg;
                bgEnd = nBgEnd;
                wb = nWb;
                ++gWave;
            }
            if (offY)
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_FIX>(3);
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[1]);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[1]);
            WaitFlag<HardEvent::M_MTE1>(evAM0);
            WaitFlag<HardEvent::M_MTE1>(evAM1);
            if (use3L0a)
                WaitFlag<HardEvent::M_MTE1>(evAM2);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[1]);
            if (!useUF) {
                WaitFlag<HardEvent::FIX_M>(evFixM[0]);
                WaitFlag<HardEvent::FIX_M>(evFixM[1]);
            }
        }
    }

    template <bool IsSym>
    __aicore__ __attribute__((noinline)) void
    RunAicStaged(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg, GM_ADDR y, GlobalTensor<half>& wsW,
                 GlobalTensor<float>& wsBias, GlobalTensor<half>& wsX0, GlobalTensor<half>& wsX1)
    {
        if ASCEND_IS_AIC {
            const int32_t symK = IsSym ? static_cast<int32_t>(d.kh) : 0;
            const bool hasBias = (d.hasBias != 0);
            const int64_t outPlane = d.oh * d.ow;
            const int64_t yBatchStep = d.c * outPlane;
            const int64_t khVal = IsSym ? static_cast<int64_t>(symK) : d.kh;
            const int64_t padVal = IsSym ? static_cast<int64_t>(symK / 2) : d.pad;
            const int64_t bWave = cfg.bWave;
            const int32_t curBI32 = static_cast<int32_t>(bWave);
            const int32_t khFracB = IsSym ? (symK * 256) : static_cast<int32_t>(d.kh * 256);
            const uint16_t kVal = IsSym ? static_cast<uint16_t>(symK * 16) : static_cast<uint16_t>(d.kh * 16);
            const uint16_t wBlockLen =
                IsSym ? static_cast<uint16_t>(symK * 48) : static_cast<uint16_t>(cfg.wMatFrac * 16);
            const uint64_t wMatElemsC = IsSym ? static_cast<uint64_t>(symK * 768) : cfg.wMatElems;
            const uint64_t wMatBytesC = IsSym ? static_cast<uint64_t>(symK * 1536) : cfg.wMatBytes;
            const int32_t wC1I32 = static_cast<int32_t>(cfg.wC1);
            const int32_t owC1I32 = IsSym ? wC1I32 : static_cast<int32_t>(cfg.owC1);
            const int32_t relMinI32 = IsSym ? -1 : static_cast<int32_t>(cfg.relMin);
            const int32_t relMaxI32 = IsSym ? 1 : static_cast<int32_t>(cfg.relMax);
            const int32_t nbToKb = IsSym ? 1 : static_cast<int32_t>(d.stride);
            const int32_t kbMax = IsSym ? (wC1I32 - 1) : MinI32(wC1I32 - 1, (owC1I32 - 1) * nbToKb + relMaxI32);
            const int64_t ohPad = ((d.oh + 15) / 16) * 16;
            const uint8_t padTop = static_cast<uint8_t>(padVal);
            const int64_t winBot = (d.oh - 1) * (IsSym ? 1 : d.stride) + (khVal - 1) - padVal;
            const int64_t ihLast = MinI64(d.h - 1, winBot);
            const int64_t validInRows = ihLast + 1;
            const uint8_t padBot = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
            const uint8_t padRight = static_cast<uint8_t>(padBot + (ohPad - d.oh) * (IsSym ? 1 : d.stride));
            const uint64_t l1SlotBytes =
                ((static_cast<uint64_t>(bWave * cfg.wC1 * validInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cSlotElems = static_cast<uint32_t>(bWave * cfg.owC1 * ohPad * 16);
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(static_cast<uint32_t>(2ULL * wMatElemsC));
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(32768U);
            auto l0bBase =
                l0bAlloc.Alloc<TPosition::B2, half>(static_cast<uint32_t>((IsSym ? 4ULL : 2ULL) * wMatElemsC));
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            const int32_t mTotal = curBI32 * static_cast<int32_t>(ohPad);
            const uint32_t l0aTileBytes = static_cast<uint32_t>(mTotal) * static_cast<uint32_t>(kVal) * 2U;
            const bool isSymW32 = IsSym && (wC1I32 == 2);
            const bool use3L0a = (IsSym && wC1I32 >= 3) && (l0aTileBytes <= DwLimit::kL0aTripleSlotBytes);
            const uint32_t l0aStep = use3L0a ? 10752U : 16384U;
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[wMatElemsC];
            auto l0a0 = l0aBase, l0a1 = l0aBase[l0aStep], l0a2 = l0aBase[use3L0a ? (2U * l0aStep) : 0U];
            auto l0b0 = l0bBase, l0b1 = l0bBase[(IsSym ? 2ULL : 1ULL) * wMatElemsC];
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
            LocalTensor<float> l1Bias0, l1Bias1, bt0, bt1;
            uint64_t btAddr0 = 0ULL, btAddr1 = 0ULL;
            if (hasBias) {
                auto l1BBase = l1Alloc.Alloc<TPosition::C1, float>(64U);
                l1Bias0 = l1BBase;
                l1Bias1 = l1BBase[32];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                auto btBase = btAlloc.Alloc<TPosition::C2, float>(IsSym ? 128U : 64U);
                bt0 = btBase;
                bt1 = btBase[IsSym ? 64U : 32U];
                btAddr0 = static_cast<uint64_t>(bt0.GetPhyAddr());
                btAddr1 = static_cast<uint64_t>(bt1.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0aPtr1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __ca__ half* const l0aPtr2 = reinterpret_cast<__ca__ half*>(l0a2.GetPhyAddr());
            __cb__ half* const l0bPtr0 = reinterpret_cast<__cb__ half*>(l0b0.GetPhyAddr());
            __cb__ half* const l0bPtr1 = reinterpret_cast<__cb__ half*>(l0b1.GetPhyAddr());
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM1M2{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM2M1{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM1M2{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM2M1{};
            constexpr event_t evAM0 = EVENT_ID0;
            constexpr event_t evAM1 = EVENT_ID1;
            constexpr event_t evAM2 = EVENT_ID2;
            constexpr event_t evA1M0 = EVENT_ID0;
            constexpr event_t evA1M1 = EVENT_ID1;
            constexpr event_t evA1M2 = EVENT_ID2;
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM_M1{};
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM1_M{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evMFix{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evFixM{};
            // 硬件 UnitFlag 严格限定 OH/OW 双 16 对齐全量搬出场景，防非 16 对齐尾块 L0C unitFlag 未回收死锁
            const bool useUF = IsSym && (wC1I32 >= 2) && ((d.oh & 15) == 0) && ((d.ow & 15) == 0);
            SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[1]);
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[1]);
            SetFlag<HardEvent::M_MTE1>(evAM0);
            SetFlag<HardEvent::M_MTE1>(evAM1);
            if (use3L0a)
                SetFlag<HardEvent::M_MTE1>(evAM2);
            SetFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            SetFlag<HardEvent::M_MTE1>(evBM_M1[1]);
            if (!useUF) {
                SetFlag<HardEvent::FIX_M>(evFixM[0]);
                SetFlag<HardEvent::FIX_M>(evFixM[1]);
            }
            GlobalTensor<half> yGm;
            yGm.SetGlobalBuffer((__gm__ half*)y);
            const uint16_t mU16 = static_cast<uint16_t>(mTotal);
            const uint32_t mTotal16 = static_cast<uint32_t>(mTotal) * 16U;
            const uint64_t l1KbStep = static_cast<uint64_t>(curBI32 * static_cast<int32_t>(validInRows)) * 16ULL;
            const uint32_t l0cBatchStep = static_cast<uint32_t>(ohPad * 16);
            const DataCopyParams xL1CopyP{
                1U, static_cast<uint16_t>(wC1I32 * curBI32 * static_cast<int32_t>(validInRows)), 0U, 0U};
            LoadData2DParams l2p{};
            l2p.repeatTimes = IsSym ? static_cast<uint8_t>(symK * 3) : static_cast<uint8_t>(cfg.wMatFrac);
            l2p.srcStride = 1;
            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = static_cast<uint16_t>(curBI32);
            l3p.l1W = static_cast<uint16_t>(validInRows);
            l3p.channelSize = 16;
            l3p.kExtension = kVal;
            l3p.mExtension = mU16;
            l3p.strideH = 1;
            l3p.strideW = IsSym ? uint8_t(1) : static_cast<uint8_t>(d.stride);
            l3p.filterH = 1;
            l3p.filterW = IsSym ? static_cast<uint8_t>(symK) : static_cast<uint8_t>(d.kh);
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            l3p.padList[0] = padTop;
            l3p.padList[1] = padRight;
            const bool fusedFixNd = (!useUF) && (bWave > 1 && yBatchStep <= DwLimit::kMaxField16);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);
            const uint16_t owU16 = static_cast<uint16_t>(d.ow);
            const uint16_t ohU16 = static_cast<uint16_t>(d.oh);
            const uint32_t owU32 = static_cast<uint32_t>(d.ow);
            const uint8_t ufU8 = useUF ? uint8_t(3) : uint8_t(0);
            // 循环外设置 ND 参数，避免在每轮写回时重新配置。
            set_nd_para(fusedFixNd ? (static_cast<uint64_t>(bWave) | (static_cast<uint64_t>(ohPad >> 4) << 16) |
                                      (static_cast<uint64_t>(yBatchStep) << 32))
                                   : 1ULL);
            PipeBarrier<PIPE_FIX>(); // RAW: 确保 ND_PARA 生效后再发射 copy_matrix_cc_to_gm
            // Prologue: W0 (flag 0) -> l1W0, X0 (flag 5) -> l1In0, LoadData(l0b0)
            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            DataCopy(l1W0, wsW, DataCopyParams{1, wBlockLen, 0, 0});
            if (hasBias) {
                DataCopy(l1Bias0, wsBias, DataCopyParams{1, 2, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(5);
            DataCopy(l1In0, wsX0, xL1CopyP);
            if (2ULL < cfg.totalWaves) {
                CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(9);
            }
            SetFlag<HardEvent::MTE2_MTE1>(evInM2M1[0]);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            if constexpr (IsSym) {
                if (isSymW32)
                    LoadSymW32L0B(symK, l0b0, l1W0);
                else
                    LoadSymL0B(symK, l0b0, l1W0, l2p);
            } else {
                LoadData(l0b0, l1W0, l2p);
            }
            if (hasBias) {
                if constexpr (IsSym) {
                    LoadSymBias48(bt0, l1Bias0);
                } else {
                    DataCopy(bt0, l1Bias0, DataCopyParams{1, 1, 0, 0});
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
            const int64_t bWavesPerBg =
                static_cast<int64_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(bWave));
            int64_t ci = 0;
            int64_t bg = cfg.firstSubStart;
            int64_t bgEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : cfg.batchGroups;
            int64_t wb = 0;
            bool needWaitB = true;
            bool fmatReady = false;
            uint8_t l0aSlot = 0U;
            uint64_t gWave = 0ULL;
            while (ci < cfg.numChCore) {
                const uint8_t ws = static_cast<uint8_t>(ci & 1);
                __cb__ half* const l0bPtr = ws ? l0bPtr1 : l0bPtr0;
                const uint64_t btAddr = ws ? btAddr1 : btAddr0;
                const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                int64_t nCi = ci, nBg = bg, nBgEnd = bgEnd, nWb = wb + 1;
                if (nWb == bWavesPerBg) {
                    nWb = 0;
                    ++nBg;
                    if (nBg == nBgEnd) {
                        ++nCi;
                        nBg = 0;
                        nBgEnd = (nCi == cfg.numChCore - 1) ? cfg.lastSubEnd : cfg.batchGroups;
                    }
                }
                const bool hasNext = (nCi < cfg.numChCore);
                const bool chChanging = (!hasNext || nCi != ci);
                // 先异步发射当前波 MMAD + Fixpipe（避免 CrossCoreWaitFlag(5+nbs) 阻塞 PIPE_S 造成 AIC/AIV 锁步乒乓。）
                DW_WAIT_EV2(HardEvent::MTE2_MTE1, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (!useUF) {
                    DW_WAIT_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                auto l1Cur = bs ? l1In1 : l1In0;
                auto l0cCur = bs ? l0c1 : l0c0;
                __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                if constexpr (IsSym) {
                    if (isSymW32) {
                        if (useUF) {
                            EmitSymW32Mmad<true>(symK, hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr,
                                                 btAddr, mU16, l1KbStep, l3p, !fmatReady, needWaitB, ws);
                        } else {
                            EmitSymW32Mmad<false>(symK, hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr,
                                                  btAddr, mU16, l1KbStep, l3p, !fmatReady, needWaitB, ws);
                        }
                    } else if (wC1I32 >= 2) {
                        if (!useUF) {
                            EmitSym3MmadNoUF(symK, hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr,
                                             mU16, mTotal16, l1KbStep, kbMax, l3p, !fmatReady, needWaitB, evBM1_M[ws],
                                             l0aSlot);
                        } else if (use3L0a) {
                            EmitSym3Mmad<true, true>(symK, hasBias, l1Cur, l0a0, l0a1, l0a2, l0aPtr0, l0aPtr1, l0aPtr2,
                                                     l0bPtr, l0cPtr, btAddr, mU16, mTotal16, l1KbStep, kbMax, l3p,
                                                     !fmatReady, needWaitB, evBM1_M[ws], evAM0, evAM1, evAM2, evA1M0,
                                                     evA1M1, evA1M2, l0aSlot);
                        } else {
                            EmitSym3Mmad<false, true>(symK, hasBias, l1Cur, l0a0, l0a1, l0a2, l0aPtr0, l0aPtr1, l0aPtr2,
                                                      l0bPtr, l0cPtr, btAddr, mU16, mTotal16, l1KbStep, kbMax, l3p,
                                                      !fmatReady, needWaitB, evBM1_M[ws], evAM0, evAM1, evAM2, evA1M0,
                                                      evA1M1, evA1M2, l0aSlot);
                        }
                    } else {
                        EmitGenMmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr, mU16, kVal,
                                    mTotal16, l1KbStep, kbMax, owC1I32, relMinI32, relMaxI32, khFracB, l3p, !fmatReady,
                                    needWaitB, evBM1_M[ws], evAM0, evAM1, evA1M0, evA1M1, l0aSlot);
                    }
                } else {
                    EmitGenMmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr, mU16, kVal,
                                mTotal16, l1KbStep, kbMax, owC1I32, relMinI32, relMaxI32, khFracB, l3p, !fmatReady,
                                needWaitB, evBM1_M[ws], evAM0, evAM1, evA1M0, evA1M1, l0aSlot, nbToKb);
                }
                fmatReady = true;
                DW_SET_EV2(HardEvent::MTE1_MTE2, bs != 0U, EVENT_ID0, EVENT_ID1);
                if (!useUF) {
                    DW_SET_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                if (chChanging) {
                    DW_SET_EV2(HardEvent::M_MTE1, ws != 0U, EVENT_ID3, EVENT_ID4);
                    if (hasNext)
                        needWaitB = true;
                }
                if (!useUF) {
                    DW_WAIT_EV2(HardEvent::M_FIX, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                const int64_t nbCur = bg * cfg.batchChunk + wb * bWave;
                const int64_t yBase = (nbCur * d.c + (cfg.cFirst + ci)) * outPlane;
                if (fusedFixNd) {
                    copy_matrix_cc_to_gm(yPtr + yBase, l0cPtr, uint8_t(0), owU16, ohU16, owU32, mU16, ufU8,
                                         QuantMode_t::F322F16, uint8_t(0), false, true);
                } else {
                    __gm__ half* yDst = yPtr + yBase;
                    __cc__ float* cSrc = l0cPtr;
                    for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                        copy_matrix_cc_to_gm(yDst, cSrc, uint8_t(0), owU16, ohU16, owU32, mU16, ufU8,
                                             QuantMode_t::F322F16, uint8_t(0), false, true);
                        yDst += yBatchStep;
                        cSrc += l0cBatchStep;
                    }
                }
                if (!useUF) {
                    DW_SET_EV2(HardEvent::FIX_M, bs != 0U, EVENT_ID0, EVENT_ID1);
                }
                // 当前波 MMAD/Fixpipe 已在硬件异步飞行中，此时并发预取下一波 wsW / wsX 与 L0B，全流水零气泡重叠
                if (hasNext) {
                    const uint8_t nbs = bs ^ 1U;
                    auto l1Nxt = nbs ? l1In1 : l1In0;
                    if (chChanging) {
                        const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                        if (nCi == 1)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                        DW_WAIT_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                        DataCopy(nws ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * wMatElemsC],
                                 DataCopyParams{1, wBlockLen, 0, 0});
                        if (hasBias) {
                            DataCopy(nws ? l1Bias1 : l1Bias0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                     DataCopyParams{1, 2, 0, 0});
                        }
                        DW_SET_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                    }
                    DW_WAIT_EV2(HardEvent::MTE1_MTE2, nbs != 0U, EVENT_ID0, EVENT_ID1);
                    CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(5U + nbs));
                    DataCopy(l1Nxt, nbs ? wsX1 : wsX0, xL1CopyP);
                    if (gWave + 3ULL < cfg.totalWaves) {
                        CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(static_cast<uint16_t>(9U + nbs));
                    }
                    DW_SET_EV2(HardEvent::MTE2_MTE1, nbs != 0U, EVENT_ID0, EVENT_ID1);
                    if (chChanging) {
                        const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                        DW_WAIT_EV2(HardEvent::MTE2_MTE1, nws != 0U, EVENT_ID2, EVENT_ID3);
                        DW_WAIT_EV2(HardEvent::M_MTE1, nws != 0U, EVENT_ID3, EVENT_ID4);
                        if constexpr (IsSym) {
                            if (isSymW32)
                                LoadSymW32L0B(symK, nws ? l0b1 : l0b0, nws ? l1W1 : l1W0);
                            else
                                LoadSymL0B(symK, nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, l2p);
                        } else {
                            LoadData(nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, l2p);
                        }
                        if (hasBias) {
                            if constexpr (IsSym) {
                                LoadSymBias48(nws ? bt1 : bt0, nws ? l1Bias1 : l1Bias0);
                            } else {
                                DataCopy(nws ? bt1 : bt0, nws ? l1Bias1 : l1Bias0, DataCopyParams{1, 1, 0, 0});
                            }
                        }
                        DW_SET_EV2(HardEvent::MTE1_MTE2, nws != 0U, EVENT_ID2, EVENT_ID3);
                        DW_SET_EV2(HardEvent::MTE1_M, nws != 0U, EVENT_ID3, EVENT_ID4);
                    }
                }
                ci = nCi;
                bg = nBg;
                bgEnd = nBgEnd;
                wb = nWb;
                ++gWave;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[1]);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[1]);
            WaitFlag<HardEvent::M_MTE1>(evAM0);
            WaitFlag<HardEvent::M_MTE1>(evAM1);
            if (use3L0a)
                WaitFlag<HardEvent::M_MTE1>(evAM2);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[1]);
            if (!useUF) {
                WaitFlag<HardEvent::FIX_M>(evFixM[0]);
                WaitFlag<HardEvent::FIX_M>(evFixM[1]);
            }
        }
    }

    // Cold multi-rowGroup (or wC1==1) AIC engine: kept out of hot RunAicRg1 I-Cache
    template <bool IsSym>
    __aicore__ __attribute__((noinline)) void
    RunAicMultiRg(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg, GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                  GlobalTensor<float>& wsBias, GlobalTensor<half>& wsY0, GlobalTensor<half>& wsY1)
    {
        if ASCEND_IS_AIC {
            const int32_t symK = IsSym ? static_cast<int32_t>(d.kh) : 0;
            const bool hasBias = (d.hasBias != 0);
            const int64_t inPlane = d.h * d.w;
            const int64_t outPlane = d.oh * d.ow;
            const int64_t xBatchStep = d.c * inPlane;
            const int64_t yBatchStep = d.c * outPlane;
            const int64_t khVal = IsSym ? static_cast<int64_t>(symK) : d.kh;
            const int64_t padVal = IsSym ? static_cast<int64_t>(symK / 2) : d.pad;
            const int64_t stVal = IsSym ? 1 : d.stride;
            const int64_t bWave = cfg.bWave;
            const int64_t tileOhPad = ((d.tileRows + 15) / 16) * 16;
            const int64_t maxInRows = MinI64(d.h, (d.tileRows - 1) * stVal + khVal);
            const int32_t curBI32 = static_cast<int32_t>(bWave);
            const int32_t khFracB = IsSym ? (symK * 256) : static_cast<int32_t>(d.kh * 256);
            const uint16_t kVal = IsSym ? static_cast<uint16_t>(symK * 16) : static_cast<uint16_t>(d.kh * 16);
            const uint16_t wBlockLen =
                IsSym ? static_cast<uint16_t>(symK * 48) : static_cast<uint16_t>(cfg.wMatFrac * 16);
            const uint64_t wMatElemsC = IsSym ? static_cast<uint64_t>(symK * 768) : cfg.wMatElems;
            const uint64_t wMatBytesC = IsSym ? static_cast<uint64_t>(symK * 1536) : cfg.wMatBytes;
            const int32_t wC1I32 = static_cast<int32_t>(cfg.wC1);
            const int32_t owC1I32 = IsSym ? wC1I32 : static_cast<int32_t>(cfg.owC1);
            const int32_t relMinI32 = IsSym ? -1 : static_cast<int32_t>(cfg.relMin);
            const int32_t relMaxI32 = IsSym ? 1 : static_cast<int32_t>(cfg.relMax);
            const int32_t nbToKb = IsSym ? 1 : static_cast<int32_t>(d.stride);
            const int32_t kbMax = IsSym ? (wC1I32 - 1) : MinI32(wC1I32 - 1, (owC1I32 - 1) * nbToKb + relMaxI32);
            const bool isS2K3 = (!IsSym && d.stride == 2 && d.kh == 3 && d.kw == 3 && d.pad == 1 && d.dilation == 1 &&
                                 cfg.numSlots == 3 && wC1I32 == 2 * owC1I32 && owC1I32 >= 2);
            const uint64_t rgL0bStep = IsSym ? (2ULL * wMatElemsC) : (isS2K3 ? 3072ULL : wMatElemsC);
            const uint64_t l1SlotBytes =
                ((static_cast<uint64_t>(bWave * cfg.wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cSlotElems = static_cast<uint32_t>(bWave * cfg.owC1 * tileOhPad * 16);
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(static_cast<uint32_t>(2ULL * wMatElemsC));
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(32768U);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(static_cast<uint32_t>(2ULL * rgL0bStep));
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cSlotElems);
            const bool useUF = IsSym && (wC1I32 >= 2) && ((d.oh & 15) == 0) && ((d.tileRows & 15) == 0);
            const uint32_t maxMTotal = static_cast<uint32_t>(curBI32 * static_cast<int32_t>(tileOhPad));
            const uint32_t l0aTileBytes = maxMTotal * static_cast<uint32_t>(kVal) * 2U;
            const bool use3L0a = useUF && (l0aTileBytes <= DwLimit::kL0aTripleSlotBytes);
            const uint32_t l0aStep = use3L0a ? 10752U : 16384U;
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[wMatElemsC];
            auto l0a0 = l0aBase, l0a1 = l0aBase[l0aStep], l0a2 = l0aBase[use3L0a ? (2U * l0aStep) : 0U];
            auto l0b0 = l0bBase, l0b1 = l0bBase[rgL0bStep];
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cSlotElems];
            LocalTensor<float> l1Bias0, l1Bias1, bt0, bt1;
            uint64_t btAddr0 = 0ULL, btAddr1 = 0ULL;
            if (hasBias) {
                auto l1BBase = l1Alloc.Alloc<TPosition::B1, float>(64U);
                l1Bias0 = l1BBase;
                l1Bias1 = l1BBase[32];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                auto btBase = btAlloc.Alloc<TPosition::C2, float>(IsSym ? 128U : 64U);
                bt0 = btBase;
                bt1 = btBase[IsSym ? 64U : 32U];
                btAddr0 = static_cast<uint64_t>(bt0.GetPhyAddr());
                btAddr1 = static_cast<uint64_t>(bt1.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0aPtr1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __ca__ half* const l0aPtr2 = reinterpret_cast<__ca__ half*>(l0a2.GetPhyAddr());
            __cb__ half* const l0bPtr0 = reinterpret_cast<__cb__ half*>(l0b0.GetPhyAddr());
            __cb__ half* const l0bPtr1 = reinterpret_cast<__cb__ half*>(l0b1.GetPhyAddr());
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM1M2{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM2M1{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM1M2{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM2M1{};
            constexpr event_t evAM0 = EVENT_ID0;
            constexpr event_t evAM1 = EVENT_ID1;
            constexpr event_t evAM2 = EVENT_ID2;
            constexpr event_t evA1M0 = EVENT_ID0;
            constexpr event_t evA1M1 = EVENT_ID1;
            constexpr event_t evA1M2 = EVENT_ID2;
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM_M1{};
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM1_M{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evMFix{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evFixM{};
            SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[1]);
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[1]);
            SetFlag<HardEvent::M_MTE1>(evAM0);
            SetFlag<HardEvent::M_MTE1>(evAM1);
            if (use3L0a)
                SetFlag<HardEvent::M_MTE1>(evAM2);
            SetFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            SetFlag<HardEvent::M_MTE1>(evBM_M1[1]);
            if (!useUF) {
                SetFlag<HardEvent::FIX_M>(evFixM[0]);
                SetFlag<HardEvent::FIX_M>(evFixM[1]);
            }
            GlobalTensor<half> xGm, yGm;
            xGm.SetGlobalBuffer((__gm__ half*)x);
            yGm.SetGlobalBuffer((__gm__ half*)y);
            if (d.streamCubeInput != 0U) {
                xGm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            LoadData2DParams l2p{};
            l2p.repeatTimes = IsSym ? static_cast<uint8_t>(symK * 3) : static_cast<uint8_t>(cfg.wMatFrac);
            l2p.srcStride = 1;
            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = static_cast<uint16_t>(curBI32);
            l3p.channelSize = 16;
            l3p.kExtension = kVal;
            l3p.strideH = 1;
            l3p.strideW = static_cast<uint8_t>(stVal);
            l3p.filterH = 1;
            l3p.filterW = IsSym ? static_cast<uint8_t>(symK) : static_cast<uint8_t>(d.kh);
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            const int64_t owAl16 = cfg.owC1 * 16;
            const bool offY = cfg.offloadY;
            const bool fusedFixNd = (!offY) && (!useUF) && (bWave > 1 && yBatchStep <= DwLimit::kMaxField16);
            const bool fastDirectFix = (!offY) && (!fusedFixNd);
            __gm__ half* const yPtr = reinterpret_cast<__gm__ half*>(y);
            const uint16_t fixNSize = static_cast<uint16_t>(d.ow);
            const uint32_t fixDstStride = static_cast<uint32_t>(d.ow);
            const uint8_t ufU8 = useUF ? uint8_t(3) : uint8_t(0);
            if (fastDirectFix) {
                set_nd_para(1ULL);
                PipeBarrier<PIPE_FIX>(); // RAW: 确保 ND_PARA=1 生效后再发射 copy_matrix_cc_to_gm
            }
            FixpipeParamsV220 fp{};
            fp.nSize = static_cast<uint16_t>(offY ? owAl16 : d.ow);
            fp.dstStride = static_cast<uint32_t>(offY ? owAl16 : d.ow);
            fp.quantPre = QuantMode_t::F322F16;
            fp.ndNum = fusedFixNd ? static_cast<uint16_t>(bWave) : 1;
            fp.dstNdStride = fusedFixNd ? static_cast<uint16_t>(yBatchStep) : 0;
            fp.unitFlag = useUF ? 3U : 0U;
            const int64_t bWavesPerBg =
                static_cast<int64_t>(static_cast<uint32_t>(cfg.batchChunk) / static_cast<uint32_t>(bWave));
            const int64_t subPerCh = cfg.batchGroups * cfg.rgGroups;
            int64_t ci = 0;
            int64_t sub = cfg.firstSubStart;
            int64_t subEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : subPerCh;
            int64_t bg =
                static_cast<int64_t>(static_cast<uint32_t>(cfg.firstSubStart) / static_cast<uint32_t>(cfg.rgGroups));
            int64_t rgg = cfg.firstSubStart - bg * cfg.rgGroups;
            int64_t wb = 0;
            int64_t rg = rgg * cfg.rgChunk;
            int64_t rgEnd = MinI64(cfg.rowGroups, rg + cfg.rgChunk);
            int64_t p0ValidR = 0, p0CurOhPad = 0;
            uint8_t p0PadTop = 0, p0PadRight = 0;
            {
                const int64_t oh0 = rg * d.tileRows;
                const int64_t curOh = MinI64(d.tileRows, d.oh - oh0);
                p0CurOhPad = ((curOh + 15) / 16) * 16;
                const int64_t winTop = oh0 * stVal - padVal;
                const int64_t ihFirst = winTop > 0 ? winTop : 0;
                p0PadTop = static_cast<uint8_t>(ihFirst - winTop);
                const int64_t winBot = (oh0 + curOh - 1) * stVal + (khVal - 1) - padVal;
                const int64_t ihLast = MinI64(d.h - 1, winBot);
                p0ValidR = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
                const uint8_t padBot0 = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
                p0PadRight = static_cast<uint8_t>(padBot0 + (p0CurOhPad - curOh) * stVal);
                Nd2NzParams np{};
                np.ndNum = 1;
                np.nValue = static_cast<uint16_t>(p0ValidR);
                np.dValue = static_cast<uint16_t>(d.w);
                np.srcDValue = static_cast<uint16_t>(d.w);
                np.dstNzC0Stride = static_cast<uint16_t>(curBI32 * static_cast<int32_t>(p0ValidR));
                np.dstNzNStride = 1;
                const uint64_t l1BatchStep = static_cast<uint64_t>(p0ValidR) * 16ULL;
                const int64_t xBase0 = ((bg * cfg.batchChunk) * d.c + cfg.cFirst) * inPlane + ihFirst * d.w;
                WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
                for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                    DataCopy(l1In0[static_cast<uint64_t>(bIdx) * l1BatchStep], xGm[xBase0 + bIdx * xBatchStep], np);
                }
                SetFlag<HardEvent::MTE2_MTE1>(evInM2M1[0]);
            }
            if (!cfg.aicOnly)
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            DataCopy(l1W0, wsW, DataCopyParams{1, wBlockLen, 0, 0});
            if (hasBias) {
                if (cfg.aicOnly)
                    FillL1BiasRange(l1Bias0, cfg.bAddr, cfg.cFirst, 1);
                else
                    DataCopy(l1Bias0, wsBias, DataCopyParams{1, 2, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
            // 在 MTE2 等待 AIV 首波权重期间，空闲 MTE1 提前完成首波 FMAT 初始化与 kb=0 装入 L0A0
            bool preloadedL0a0 = false;
            int64_t prevValidR = -1;
            int32_t prevMTotal = -1;
            uint8_t prevPadTop = DwBits::kLowByte, prevPadRight = DwBits::kLowByte;
            {
                const int32_t m0 = curBI32 * static_cast<int32_t>(p0CurOhPad);
                l3p.l1W = static_cast<uint16_t>(p0ValidR);
                l3p.mExtension = static_cast<uint16_t>(m0);
                l3p.padList[0] = p0PadTop;
                l3p.padList[1] = p0PadRight;
                WaitFlag<HardEvent::MTE2_MTE1>(evInM2M1[0]);
                WaitFlag<HardEvent::M_MTE1>(evAM0);
                LoadData(l0a0, l1In0, l3p);
                SetFlag<HardEvent::MTE1_M>(evA1M0);
                preloadedL0a0 = true;
                prevValidR = p0ValidR;
                prevMTotal = m0;
                prevPadTop = p0PadTop;
                prevPadRight = p0PadRight;
            }
            WaitFlag<HardEvent::MTE2_MTE1>(evWM2M1[0]);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            if constexpr (IsSym) {
                LoadSymL0B(symK, l0b0, l1W0, l2p, cfg.aicOnly);
            } else if (isS2K3) {
                LoadS2K3L0B(l0b0, l1W0, cfg.aicOnly);
            } else {
                LoadGenL0B(l0b0, l1W0, l2p, static_cast<int32_t>(d.kh), static_cast<int32_t>(cfg.numSlots),
                           cfg.aicOnly);
            }
            if (hasBias) {
                if constexpr (IsSym) {
                    LoadSymBias48(bt0, l1Bias0);
                } else {
                    DataCopy(bt0, l1Bias0, DataCopyParams{1, 1, 0, 0});
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            SetFlag<HardEvent::MTE1_M>(evBM1_M[0]);
            bool needWaitB = true;
            uint8_t l0aSlot = 0U;
            uint64_t gWave = 0ULL;
            while (ci < cfg.numChCore) {
                const uint8_t ws = static_cast<uint8_t>(ci & 1);
                __cb__ half* const l0bPtr = ws ? l0bPtr1 : l0bPtr0;
                const uint64_t btAddr = ws ? btAddr1 : btAddr0;
                const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                int64_t nCi = ci, nSub = sub, nSubEnd = subEnd, nBg = bg, nRgg = rgg, nWb = wb, nRg = rg + 1,
                        nRgEnd = rgEnd;
                if (nRg == nRgEnd) {
                    nRg = nRgg * cfg.rgChunk;
                    ++nWb;
                    if (nWb == bWavesPerBg) {
                        nWb = 0;
                        ++nSub;
                        if (nSub < nSubEnd) {
                            ++nRgg;
                            if (nRgg == cfg.rgGroups) {
                                nRgg = 0;
                                ++nBg;
                            }
                            nRg = nRgg * cfg.rgChunk;
                            nRgEnd = MinI64(cfg.rowGroups, nRg + cfg.rgChunk);
                        } else {
                            ++nCi;
                            nSub = 0;
                            nSubEnd = (nCi == cfg.numChCore - 1) ? cfg.lastSubEnd : subPerCh;
                            nBg = 0;
                            nRgg = 0;
                            nRg = 0;
                            nRgEnd = MinI64(cfg.rowGroups, cfg.rgChunk);
                        }
                    }
                }
                const bool hasNext = (nCi < cfg.numChCore);
                const bool chChanging = (!hasNext || nCi != ci);
                if (hasNext) {
                    const uint8_t nbs = bs ^ 1U;
                    auto l1Nxt = nbs ? l1In1 : l1In0;
                    const int64_t noh0 = nRg * d.tileRows;
                    const int64_t nCurOh = MinI64(d.tileRows, d.oh - noh0);
                    const int64_t nWinTop = noh0 * stVal - padVal;
                    const int64_t nIhFirst = nWinTop > 0 ? nWinTop : 0;
                    const int64_t nWinBot = (noh0 + nCurOh - 1) * stVal + (khVal - 1) - padVal;
                    const int64_t nIhLast = MinI64(d.h - 1, nWinBot);
                    const int64_t nValidR = nIhLast >= nIhFirst ? (nIhLast - nIhFirst + 1) : 0;
                    Nd2NzParams npN{};
                    npN.ndNum = 1;
                    npN.nValue = static_cast<uint16_t>(nValidR);
                    npN.dValue = static_cast<uint16_t>(d.w);
                    npN.srcDValue = static_cast<uint16_t>(d.w);
                    npN.dstNzC0Stride = static_cast<uint16_t>(curBI32 * static_cast<int32_t>(nValidR));
                    npN.dstNzNStride = 1;
                    const uint64_t nL1BStep = static_cast<uint64_t>(nValidR) * 16ULL;
                    const int64_t nNb = nBg * cfg.batchChunk + nWb * bWave;
                    const int64_t xBaseN = (nNb * d.c + (cfg.cFirst + nCi)) * inPlane + nIhFirst * d.w;
                    WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[nbs]);
                    for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                        DataCopy(l1Nxt[static_cast<uint64_t>(bIdx) * nL1BStep], xGm[xBaseN + bIdx * xBatchStep], npN);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(evInM2M1[nbs]);
                    if (chChanging) {
                        const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                        if (!cfg.aicOnly) {
                            if (nCi == 1)
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                            else if (nCi == 4)
                                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                        }
                        WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[nws]);
                        DataCopy(nws ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * wMatElemsC],
                                 DataCopyParams{1, wBlockLen, 0, 0});
                        if (hasBias) {
                            if (cfg.aicOnly)
                                FillL1BiasRange(nws ? l1Bias1 : l1Bias0, cfg.bAddr, cfg.cFirst + nCi, 1);
                            else
                                DataCopy(nws ? l1Bias1 : l1Bias0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                         DataCopyParams{1, 2, 0, 0});
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[nws]);
                    }
                }
                const int64_t oh0 = rg * d.tileRows;
                const int64_t curOh = MinI64(d.tileRows, d.oh - oh0);
                const int64_t curOhPad = ((curOh + 15) / 16) * 16;
                const int64_t winTop = oh0 * stVal - padVal;
                const int64_t ihFirst = winTop > 0 ? winTop : 0;
                const uint8_t padTop = static_cast<uint8_t>(ihFirst - winTop);
                const int64_t winBot = (oh0 + curOh - 1) * stVal + (khVal - 1) - padVal;
                const int64_t ihLast = MinI64(d.h - 1, winBot);
                const int64_t validInRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
                const uint8_t padBot = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
                const uint8_t padRight = static_cast<uint8_t>(padBot + (curOhPad - curOh) * stVal);
                const int32_t mTotal = curBI32 * static_cast<int32_t>(curOhPad);
                const uint16_t mU16 = static_cast<uint16_t>(mTotal);
                const uint32_t mTotal16 = static_cast<uint32_t>(mTotal) * 16U;
                const uint64_t l1KbStep = static_cast<uint64_t>(curBI32 * static_cast<int32_t>(validInRows)) * 16ULL;
                const uint32_t l0cBatchStep = static_cast<uint32_t>(curOhPad * 16);
                const bool needResetFmat = (validInRows != prevValidR || mTotal != prevMTotal || padTop != prevPadTop ||
                                            padRight != prevPadRight);
                if (needResetFmat) {
                    prevValidR = validInRows;
                    prevMTotal = mTotal;
                    prevPadTop = padTop;
                    prevPadRight = padRight;
                }
                l3p.l1W = static_cast<uint16_t>(validInRows);
                l3p.mExtension = mU16;
                l3p.padList[0] = padTop;
                l3p.padList[1] = padRight;
                if (!preloadedL0a0) {
                    WaitFlag<HardEvent::MTE2_MTE1>(evInM2M1[bs]);
                }
                if (!useUF)
                    WaitFlag<HardEvent::FIX_M>(evFixM[bs]);
                auto l1Cur = bs ? l1In1 : l1In0;
                auto l0cCur = bs ? l0c1 : l0c0;
                __cc__ float* const l0cPtr = bs ? l0cPtr1 : l0cPtr0;
                if constexpr (IsSym) {
                    if (wC1I32 >= 2) {
                        if (useUF) {
                            if (use3L0a) {
                                EmitSym3Mmad<true, true>(symK, hasBias, l1Cur, l0a0, l0a1, l0a2, l0aPtr0, l0aPtr1,
                                                         l0aPtr2, l0bPtr, l0cPtr, btAddr, mU16, mTotal16, l1KbStep,
                                                         kbMax, l3p, needResetFmat, needWaitB, evBM1_M[ws], evAM0,
                                                         evAM1, evAM2, evA1M0, evA1M1, evA1M2, l0aSlot, preloadedL0a0);
                            } else {
                                EmitSym3Mmad<false, true>(symK, hasBias, l1Cur, l0a0, l0a1, l0a2, l0aPtr0, l0aPtr1,
                                                          l0aPtr2, l0bPtr, l0cPtr, btAddr, mU16, mTotal16, l1KbStep,
                                                          kbMax, l3p, needResetFmat, needWaitB, evBM1_M[ws], evAM0,
                                                          evAM1, evAM2, evA1M0, evA1M1, evA1M2, l0aSlot, preloadedL0a0);
                            }
                        } else {
                            EmitSym3MmadNoUF(symK, hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr,
                                             mU16, mTotal16, l1KbStep, kbMax, l3p, needResetFmat, needWaitB,
                                             evBM1_M[ws], l0aSlot, preloadedL0a0);
                        }
                    } else {
                        EmitGenMmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr, mU16, kVal,
                                    mTotal16, l1KbStep, kbMax, owC1I32, relMinI32, relMaxI32, khFracB, l3p,
                                    needResetFmat, needWaitB, evBM1_M[ws], evAM0, evAM1, evA1M0, evA1M1, l0aSlot,
                                    nbToKb, preloadedL0a0);
                    }
                } else if (isS2K3) {
                    EmitS2K3Mmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr, mU16, mTotal16,
                                 l1KbStep, owC1I32, l3p, needResetFmat, needWaitB, evBM1_M[ws], evAM0, evAM1, evA1M0,
                                 evA1M1, l0aSlot, preloadedL0a0);
                } else {
                    EmitGenMmad(hasBias, l1Cur, l0a0, l0a1, l0aPtr0, l0aPtr1, l0bPtr, l0cPtr, btAddr, mU16, kVal,
                                mTotal16, l1KbStep, kbMax, owC1I32, relMinI32, relMaxI32, khFracB, l3p, needResetFmat,
                                needWaitB, evBM1_M[ws], evAM0, evAM1, evA1M0, evA1M1, l0aSlot, nbToKb, preloadedL0a0);
                }
                preloadedL0a0 = false;
                SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[bs]);
                if (!useUF)
                    SetFlag<HardEvent::M_FIX>(evMFix[bs]);
                if (chChanging) {
                    SetFlag<HardEvent::M_MTE1>(evBM_M1[ws]);
                    if (hasNext)
                        needWaitB = true;
                }
                if (offY && chChanging && hasNext) {
                    const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                    WaitFlag<HardEvent::MTE2_MTE1>(evWM2M1[nws]);
                    WaitFlag<HardEvent::M_MTE1>(evBM_M1[nws]);
                    if constexpr (IsSym) {
                        LoadSymL0B(symK, nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, l2p);
                    } else if (isS2K3) {
                        LoadS2K3L0B(nws ? l0b1 : l0b0, nws ? l1W1 : l1W0);
                    } else {
                        LoadData(nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, l2p);
                    }
                    if (hasBias) {
                        if constexpr (IsSym) {
                            LoadSymBias48(nws ? bt1 : bt0, nws ? l1Bias1 : l1Bias0);
                        } else {
                            DataCopy(nws ? bt1 : bt0, nws ? l1Bias1 : l1Bias0, DataCopyParams{1, 1, 0, 0});
                        }
                    }
                    SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[nws]);
                    SetFlag<HardEvent::MTE1_M>(evBM1_M[nws]);
                }
                if (!useUF)
                    WaitFlag<HardEvent::M_FIX>(evMFix[bs]);
                if (offY) {
                    if (gWave >= 2ULL) {
                        CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_FIX>(static_cast<uint16_t>(6U + bs));
                    }
                    auto wsYCur = bs ? wsY1 : wsY0;
                    const bool offYContig = (curOh == curOhPad);
                    const bool offYFused =
                        (!offYContig) && (!useUF) && (bWave > 1) && (curOh * owAl16 <= DwLimit::kMaxField16);
                    fp.srcStride = mU16;
                    if (offYContig) {
                        fp.mSize = mU16;
                        fp.ndNum = 1;
                        fp.srcNdStride = 0;
                        fp.dstNdStride = 0;
                        Fixpipe<half, float, CFG_ROW_MAJOR>(wsYCur, l0cCur, fp);
                    } else if (offYFused) {
                        fp.mSize = static_cast<uint16_t>(curOh);
                        fp.ndNum = static_cast<uint16_t>(bWave);
                        fp.srcNdStride = static_cast<uint16_t>(curOhPad >> 4);
                        fp.dstNdStride = static_cast<uint16_t>(curOh * owAl16);
                        Fixpipe<half, float, CFG_ROW_MAJOR>(wsYCur, l0cCur, fp);
                    } else if (bWave == 1) {
                        fp.mSize = static_cast<uint16_t>(curOh);
                        fp.ndNum = 1;
                        fp.srcNdStride = 0;
                        fp.dstNdStride = 0;
                        Fixpipe<half, float, CFG_ROW_MAJOR>(wsYCur, l0cCur, fp);
                    } else {
                        fp.mSize = static_cast<uint16_t>(curOh);
                        fp.ndNum = 1;
                        fp.srcNdStride = 0;
                        fp.dstNdStride = 0;
                        const int64_t wsBStep = curOh * owAl16;
                        for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                            Fixpipe<half, float, CFG_ROW_MAJOR>(wsYCur[static_cast<uint64_t>(bIdx * wsBStep)],
                                                                l0cCur[static_cast<uint32_t>(bIdx) * l0cBatchStep], fp);
                        }
                    }
                    CrossCoreSetFlag<DwBits::kCrossCoreMode, PIPE_FIX>(static_cast<uint16_t>(4U + bs));
                } else {
                    const int64_t nbCur = bg * cfg.batchChunk + wb * bWave;
                    const int64_t yBase = (nbCur * d.c + (cfg.cFirst + ci)) * outPlane + oh0 * d.ow;
                    if (fusedFixNd) {
                        fp.mSize = static_cast<uint16_t>(curOh);
                        fp.srcStride = mU16;
                        fp.srcNdStride = static_cast<uint16_t>(curOhPad >> 4);
                        Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase], l0cCur, fp);
                    } else {
                        __gm__ half* yDst = yPtr + yBase;
                        __cc__ float* cSrc = l0cPtr;
                        const uint16_t curOhU16 = static_cast<uint16_t>(curOh);
                        for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                            copy_matrix_cc_to_gm(yDst, cSrc, uint8_t(0), fixNSize, curOhU16, fixDstStride, mU16, ufU8,
                                                 QuantMode_t::F322F16, uint8_t(0), false, true);
                            yDst += yBatchStep;
                            cSrc += l0cBatchStep;
                        }
                    }
                }
                if (!useUF)
                    SetFlag<HardEvent::FIX_M>(evFixM[bs]);
                if (!offY && chChanging && hasNext) {
                    const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                    WaitFlag<HardEvent::MTE2_MTE1>(evWM2M1[nws]);
                    WaitFlag<HardEvent::M_MTE1>(evBM_M1[nws]);
                    if constexpr (IsSym) {
                        LoadSymL0B(symK, nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, l2p, cfg.aicOnly);
                    } else if (isS2K3) {
                        LoadS2K3L0B(nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, cfg.aicOnly);
                    } else {
                        LoadGenL0B(nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, l2p, static_cast<int32_t>(d.kh),
                                   static_cast<int32_t>(cfg.numSlots), cfg.aicOnly);
                    }
                    if (hasBias) {
                        if constexpr (IsSym) {
                            LoadSymBias48(nws ? bt1 : bt0, nws ? l1Bias1 : l1Bias0);
                        } else {
                            DataCopy(nws ? bt1 : bt0, nws ? l1Bias1 : l1Bias0, DataCopyParams{1, 1, 0, 0});
                        }
                    }
                    SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[nws]);
                    SetFlag<HardEvent::MTE1_M>(evBM1_M[nws]);
                }
                ci = nCi;
                sub = nSub;
                subEnd = nSubEnd;
                bg = nBg;
                rgg = nRgg;
                wb = nWb;
                rg = nRg;
                rgEnd = nRgEnd;
                ++gWave;
            }
            if (offY)
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_FIX>(3);
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[1]);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[1]);
            WaitFlag<HardEvent::M_MTE1>(evAM0);
            WaitFlag<HardEvent::M_MTE1>(evAM1);
            if (use3L0a)
                WaitFlag<HardEvent::M_MTE1>(evAM2);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[0]);
            WaitFlag<HardEvent::M_MTE1>(evBM_M1[1]);
            if (!useUF) {
                WaitFlag<HardEvent::FIX_M>(evFixM[0]);
                WaitFlag<HardEvent::FIX_M>(evFixM[1]);
            }
        }
    }

    // N-Split 半宽 L0C 双缓冲 AIC 引擎（layoutMode=33，运行期 symK + hasBias 4 份合一）
    __aicore__ __attribute__((noinline)) void RunAicMultiRgSplit(const DepthwiseConv2DTilingData& d, const LeanCfg& cfg,
                                                                 GM_ADDR x, GM_ADDR y, GlobalTensor<half>& wsW,
                                                                 GlobalTensor<float>& wsBias)
    {
        if ASCEND_IS_AIC {
            const int32_t symK = static_cast<int32_t>(d.kh);
            const bool hasBias = (d.hasBias != 0);
            const int64_t KH_VAL = d.kh;
            const int64_t PAD_VAL = d.kh / 2;
            const uint16_t K_VAL = static_cast<uint16_t>(symK * 16);
            const uint16_t W_BLK_LEN = static_cast<uint16_t>(symK * 48);
            const uint64_t WMAT_ELEMS = static_cast<uint64_t>(symK * 768);
            const int64_t inPlane = d.h * d.w;
            const int64_t outPlane = d.oh * d.ow;
            const int64_t xBatchStep = d.c * inPlane;
            const int64_t yBatchStep = d.c * outPlane;
            const int64_t bWave = cfg.bWave;
            const int64_t tileOhPad = ((d.tileRows + 15) / 16) * 16;
            const int64_t maxInRows = MinI64(d.h, d.tileRows + KH_VAL - 1);
            const int32_t curBI32 = static_cast<int32_t>(bWave);
            const int32_t halfOwC1 = static_cast<int32_t>(cfg.owC1 >> 1);
            const int64_t leftOw = static_cast<int64_t>(halfOwC1) * 16;
            const int64_t rightOw = d.ow - leftOw;
            const uint64_t l1SlotBytes =
                ((static_cast<uint64_t>(bWave * cfg.wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
            const uint64_t l1SlotElems = l1SlotBytes >> 1;
            const uint32_t l0cHalfElems =
                static_cast<uint32_t>(bWave * static_cast<int64_t>(halfOwC1) * tileOhPad * 16);
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
            AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;
            auto l1InBase = l1Alloc.Alloc<TPosition::A1, half>(static_cast<uint32_t>(2ULL * l1SlotElems));
            auto l1WBase = l1Alloc.Alloc<TPosition::B1, half>(static_cast<uint32_t>(2ULL * WMAT_ELEMS));
            auto l0aBase = l0aAlloc.Alloc<TPosition::A2, half>(32768U);
            auto l0bBase = l0bAlloc.Alloc<TPosition::B2, half>(static_cast<uint32_t>(4ULL * WMAT_ELEMS));
            auto l0cBase = l0cAlloc.Alloc<TPosition::CO1, float>(2U * l0cHalfElems);
            constexpr uint32_t L0A_STEP = 10752U;
            auto l1In0 = l1InBase, l1In1 = l1InBase[l1SlotElems];
            auto l1W0 = l1WBase, l1W1 = l1WBase[WMAT_ELEMS];
            auto l0a0 = l0aBase, l0a1 = l0aBase[L0A_STEP], l0a2 = l0aBase[2U * L0A_STEP];
            auto l0b0 = l0bBase, l0b1 = l0bBase[2ULL * WMAT_ELEMS];
            auto l0c0 = l0cBase, l0c1 = l0cBase[l0cHalfElems];
            LocalTensor<float> l1Bias0, l1Bias1, bt0, bt1;
            uint64_t btAddr0 = 0ULL, btAddr1 = 0ULL;
            if (hasBias) {
                auto l1BBase = l1Alloc.Alloc<TPosition::B1, float>(64U);
                l1Bias0 = l1BBase;
                l1Bias1 = l1BBase[32];
                AscendC::LocalMemAllocator<AscendC::Hardware::BIAS> btAlloc;
                auto btBase = btAlloc.Alloc<TPosition::C2, float>(128U);
                bt0 = btBase;
                bt1 = btBase[64U];
                btAddr0 = static_cast<uint64_t>(bt0.GetPhyAddr());
                btAddr1 = static_cast<uint64_t>(bt1.GetPhyAddr());
            }
            __cc__ float* const l0cPtr0 = reinterpret_cast<__cc__ float*>(l0c0.GetPhyAddr());
            __cc__ float* const l0cPtr1 = reinterpret_cast<__cc__ float*>(l0c1.GetPhyAddr());
            __ca__ half* const l0aPtr0 = reinterpret_cast<__ca__ half*>(l0a0.GetPhyAddr());
            __ca__ half* const l0aPtr1 = reinterpret_cast<__ca__ half*>(l0a1.GetPhyAddr());
            __ca__ half* const l0aPtr2 = reinterpret_cast<__ca__ half*>(l0a2.GetPhyAddr());
            __cb__ half* const l0bPtr0 = reinterpret_cast<__cb__ half*>(l0b0.GetPhyAddr());
            __cb__ half* const l0bPtr1 = reinterpret_cast<__cb__ half*>(l0b1.GetPhyAddr());
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM1M2{};
            StaticEvPair<EVENT_ID0, EVENT_ID1> evInM2M1{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM1M2{};
            StaticEvPair<EVENT_ID2, EVENT_ID3> evWM2M1{};
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM_M1{};
            StaticEvPair<EVENT_ID3, EVENT_ID4> evBM1_M{};
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            GlobalTensor<half> xGm, yGm;
            xGm.SetGlobalBuffer((__gm__ half*)x);
            yGm.SetGlobalBuffer((__gm__ half*)y);
            if (d.streamCubeInput != 0U) {
                xGm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            }
            LoadData2DParams l2p{};
            l2p.repeatTimes = static_cast<uint8_t>(symK * 3);
            l2p.srcStride = 1;
            LoadData3DParamsV2<half> l3p{};
            l3p.l1H = static_cast<uint16_t>(curBI32);
            l3p.channelSize = 16;
            l3p.kExtension = K_VAL;
            l3p.strideH = 1;
            l3p.strideW = 1;
            l3p.filterH = 1;
            l3p.filterW = static_cast<uint8_t>(symK);
            l3p.dilationFilterH = 1;
            l3p.dilationFilterW = 1;
            const bool fusedFixNd = (bWave > 1 && yBatchStep <= DwLimit::kMaxField16);
            FixpipeParamsV220 fpL{}, fpR{};
            fpL.nSize = static_cast<uint16_t>(leftOw);
            fpL.dstStride = static_cast<uint32_t>(d.ow);
            fpL.quantPre = QuantMode_t::F322F16;
            fpL.ndNum = fusedFixNd ? static_cast<uint16_t>(bWave) : 1;
            fpL.dstNdStride = fusedFixNd ? static_cast<uint16_t>(yBatchStep) : 0;
            fpR = fpL;
            fpR.nSize = static_cast<uint16_t>(rightOw);
            const int64_t bWavesPerBg = cfg.batchChunk / bWave;
            const int64_t subPerCh = cfg.batchGroups * cfg.rgGroups;
            int64_t ci = 0;
            int64_t sub = cfg.firstSubStart;
            int64_t subEnd = (cfg.numChCore == 1) ? cfg.lastSubEnd : subPerCh;
            int64_t bg = cfg.firstSubStart / cfg.rgGroups;
            int64_t rgg = cfg.firstSubStart - bg * cfg.rgGroups;
            int64_t wb = 0;
            int64_t rg = rgg * cfg.rgChunk;
            int64_t rgEnd = MinI64(cfg.rowGroups, rg + cfg.rgChunk);
            {
                const int64_t oh0 = rg * d.tileRows;
                const int64_t curOh = MinI64(d.tileRows, d.oh - oh0);
                const int64_t winTop = oh0 - PAD_VAL;
                const int64_t ihFirst = winTop > 0 ? winTop : 0;
                const int64_t winBot = (oh0 + curOh - 1) + (KH_VAL - 1) - PAD_VAL;
                const int64_t ihLast = MinI64(d.h - 1, winBot);
                const int64_t validInRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
                Nd2NzParams np{};
                np.ndNum = 1;
                np.nValue = static_cast<uint16_t>(validInRows);
                np.dValue = static_cast<uint16_t>(d.w);
                np.srcDValue = static_cast<uint16_t>(d.w);
                np.dstNzC0Stride = static_cast<uint16_t>(curBI32 * static_cast<int32_t>(validInRows));
                np.dstNzNStride = 1;
                const uint64_t l1BatchStep = static_cast<uint64_t>(validInRows) * 16ULL;
                const int64_t xBase0 = ((bg * cfg.batchChunk) * d.c + cfg.cFirst) * inPlane + ihFirst * d.w;
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                    DataCopy(l1In0[static_cast<uint64_t>(bIdx) * l1BatchStep], xGm[xBase0 + bIdx * xBatchStep], np);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            if (!cfg.aicOnly)
                CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            DataCopy(l1W0, wsW, DataCopyParams{1, W_BLK_LEN, 0, 0});
            if (hasBias) {
                if (cfg.aicOnly)
                    FillL1BiasRange(l1Bias0, cfg.bAddr, cfg.cFirst, 1);
                else
                    DataCopy(l1Bias0, wsBias, DataCopyParams{1, 2, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            LoadSymL0B(symK, l0b0, l1W0, l2p, cfg.aicOnly);
            if (hasBias) {
                LoadSymBias48(bt0, l1Bias0);
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
            bool needWaitB = true;
            uint64_t gWave = 0ULL;
            while (ci < cfg.numChCore) {
                const uint8_t ws = static_cast<uint8_t>(ci & 1);
                __cb__ half* const l0bPtr = ws ? l0bPtr1 : l0bPtr0;
                const uint64_t btAddr = ws ? btAddr1 : btAddr0;
                const uint8_t bs = static_cast<uint8_t>(gWave & 1ULL);
                int64_t nCi = ci, nSub = sub, nSubEnd = subEnd, nBg = bg, nRgg = rgg, nWb = wb, nRg = rg + 1,
                        nRgEnd = rgEnd;
                if (nRg == nRgEnd) {
                    nRg = nRgg * cfg.rgChunk;
                    ++nWb;
                    if (nWb == bWavesPerBg) {
                        nWb = 0;
                        ++nSub;
                        if (nSub < nSubEnd) {
                            ++nRgg;
                            if (nRgg == cfg.rgGroups) {
                                nRgg = 0;
                                ++nBg;
                            }
                            nRg = nRgg * cfg.rgChunk;
                            nRgEnd = MinI64(cfg.rowGroups, nRg + cfg.rgChunk);
                        } else {
                            ++nCi;
                            nSub = 0;
                            nSubEnd = (nCi == cfg.numChCore - 1) ? cfg.lastSubEnd : subPerCh;
                            nBg = 0;
                            nRgg = 0;
                            nRg = 0;
                            nRgEnd = MinI64(cfg.rowGroups, cfg.rgChunk);
                        }
                    }
                }
                const bool hasNext = (nCi < cfg.numChCore);
                const bool chChanging = (!hasNext || nCi != ci);
                if (hasNext) {
                    const uint8_t nbs = bs ^ 1U;
                    auto l1Nxt = nbs ? l1In1 : l1In0;
                    const int64_t noh0 = nRg * d.tileRows;
                    const int64_t nCurOh = MinI64(d.tileRows, d.oh - noh0);
                    const int64_t nWinTop = noh0 - PAD_VAL;
                    const int64_t nIhFirst = nWinTop > 0 ? nWinTop : 0;
                    const int64_t nWinBot = (noh0 + nCurOh - 1) + (KH_VAL - 1) - PAD_VAL;
                    const int64_t nIhLast = MinI64(d.h - 1, nWinBot);
                    const int64_t nValidR = nIhLast >= nIhFirst ? (nIhLast - nIhFirst + 1) : 0;
                    Nd2NzParams npN{};
                    npN.ndNum = 1;
                    npN.nValue = static_cast<uint16_t>(nValidR);
                    npN.dValue = static_cast<uint16_t>(d.w);
                    npN.srcDValue = static_cast<uint16_t>(d.w);
                    npN.dstNzC0Stride = static_cast<uint16_t>(curBI32 * static_cast<int32_t>(nValidR));
                    npN.dstNzNStride = 1;
                    const uint64_t nL1BStep = static_cast<uint64_t>(nValidR) * 16ULL;
                    const int64_t nNb = nBg * cfg.batchChunk + nWb * bWave;
                    const int64_t xBaseN = (nNb * d.c + (cfg.cFirst + nCi)) * inPlane + nIhFirst * d.w;
                    WaitFlag<HardEvent::MTE1_MTE2>(evInM1M2[nbs]);
                    for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                        DataCopy(l1Nxt[static_cast<uint64_t>(bIdx) * nL1BStep], xGm[xBaseN + bIdx * xBatchStep], npN);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(evInM2M1[nbs]);
                    if (chChanging && (cfg.aicOnly || (nCi != 1 && nCi != 4))) {
                        const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                        WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[nws]);
                        DataCopy(nws ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * WMAT_ELEMS],
                                 DataCopyParams{1, W_BLK_LEN, 0, 0});
                        if (hasBias) {
                            if (cfg.aicOnly)
                                FillL1BiasRange(nws ? l1Bias1 : l1Bias0, cfg.bAddr, cfg.cFirst + nCi, 1);
                            else
                                DataCopy(nws ? l1Bias1 : l1Bias0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                         DataCopyParams{1, 2, 0, 0});
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[nws]);
                    }
                }
                const int64_t oh0 = rg * d.tileRows;
                const int64_t curOh = MinI64(d.tileRows, d.oh - oh0);
                const int64_t curOhPad = ((curOh + 15) / 16) * 16;
                const int64_t winTop = oh0 - PAD_VAL;
                const int64_t ihFirst = winTop > 0 ? winTop : 0;
                const uint8_t padTop = static_cast<uint8_t>(ihFirst - winTop);
                const int64_t winBot = (oh0 + curOh - 1) + (KH_VAL - 1) - PAD_VAL;
                const int64_t ihLast = MinI64(d.h - 1, winBot);
                const int64_t validInRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
                const uint8_t padBot = static_cast<uint8_t>(winBot > (d.h - 1) ? (winBot - (d.h - 1)) : 0);
                const uint8_t padRight = static_cast<uint8_t>(padBot + (curOhPad - curOh));
                const int32_t mTotal = curBI32 * static_cast<int32_t>(curOhPad);
                const uint16_t mU16 = static_cast<uint16_t>(mTotal);
                const uint32_t mTotal16 = static_cast<uint32_t>(mTotal) * 16U;
                const uint64_t l1KbStep = static_cast<uint64_t>(curBI32 * static_cast<int32_t>(validInRows)) * 16ULL;
                const uint32_t l0cBatchStep = static_cast<uint32_t>(curOhPad * 16);
                l3p.l1W = static_cast<uint16_t>(validInRows);
                l3p.mExtension = mU16;
                l3p.padList[0] = padTop;
                l3p.padList[1] = padRight;
                const int64_t nbCur = bg * cfg.batchChunk + wb * bWave;
                const int64_t yBase = (nbCur * d.c + (cfg.cFirst + ci)) * outPlane + oh0 * d.ow;
                fpL.mSize = static_cast<uint16_t>(curOh);
                fpL.srcStride = mU16;
                fpL.srcNdStride = fusedFixNd ? static_cast<uint16_t>(curOhPad >> 4) : 0;
                fpR.mSize = fpL.mSize;
                fpR.srcStride = mU16;
                fpR.srcNdStride = fpL.srcNdStride;
                auto l1Cur = bs ? l1In1 : l1In0;
                WaitFlag<HardEvent::MTE2_MTE1>(evInM2M1[bs]);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                EmitSym3MmadHalf<false>(symK, hasBias, l1Cur, l0a0, l0aPtr0, l0aPtr1, l0aPtr2, l0bPtr, l0cPtr0, btAddr,
                                        mU16, mTotal16, l1KbStep, halfOwC1, l3p, true, needWaitB, evBM1_M[ws]);
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                if (fusedFixNd) {
                    Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase], l0c0, fpL);
                } else {
                    for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                        Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase + bIdx * yBatchStep],
                                                            l0c0[static_cast<uint32_t>(bIdx) * l0cBatchStep], fpL);
                    }
                }
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                EmitSym3MmadHalf<true>(symK, hasBias, l1Cur, l0a0, l0aPtr0, l0aPtr1, l0aPtr2, l0bPtr, l0cPtr1, btAddr,
                                       mU16, mTotal16, l1KbStep, halfOwC1, l3p, false, needWaitB, evBM1_M[ws]);
                SetFlag<HardEvent::MTE1_MTE2>(evInM1M2[bs]);
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                if (chChanging) {
                    SetFlag<HardEvent::M_MTE1>(evBM_M1[ws]);
                    if (hasNext)
                        needWaitB = true;
                }
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                if (fusedFixNd) {
                    Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase + leftOw], l0c1, fpR);
                } else {
                    for (int64_t bIdx = 0; bIdx < bWave; ++bIdx) {
                        Fixpipe<half, float, CFG_ROW_MAJOR>(yGm[yBase + leftOw + bIdx * yBatchStep],
                                                            l0c1[static_cast<uint32_t>(bIdx) * l0cBatchStep], fpR);
                    }
                }
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                if (chChanging && hasNext) {
                    const uint8_t nws = static_cast<uint8_t>(nCi & 1);
                    if (!cfg.aicOnly && (nCi == 1 || nCi == 4)) {
                        if (nCi == 1)
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(1);
                        else
                            CrossCoreWaitFlag<DwBits::kCrossCoreMode, PIPE_MTE2>(2);
                        WaitFlag<HardEvent::MTE1_MTE2>(evWM1M2[nws]);
                        DataCopy(nws ? l1W1 : l1W0, wsW[static_cast<uint64_t>(nCi) * WMAT_ELEMS],
                                 DataCopyParams{1, W_BLK_LEN, 0, 0});
                        if (hasBias) {
                            DataCopy(nws ? l1Bias1 : l1Bias0, wsBias[static_cast<uint64_t>(nCi) * 16ULL],
                                     DataCopyParams{1, 2, 0, 0});
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(evWM2M1[nws]);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(evWM2M1[nws]);
                    WaitFlag<HardEvent::M_MTE1>(evBM_M1[nws]);
                    LoadSymL0B(symK, nws ? l0b1 : l0b0, nws ? l1W1 : l1W0, l2p, cfg.aicOnly);
                    if (hasBias) {
                        LoadSymBias48(nws ? bt1 : bt0, nws ? l1Bias1 : l1Bias0);
                    }
                    SetFlag<HardEvent::MTE1_MTE2>(evWM1M2[nws]);
                    SetFlag<HardEvent::MTE1_M>(evBM1_M[nws]);
                }
                ci = nCi;
                sub = nSub;
                subEnd = nSubEnd;
                bg = nBg;
                rgg = nRgg;
                wb = nWb;
                rg = nRg;
                rgEnd = nRgEnd;
                ++gWave;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }
};
} // namespace NsDepthwiseConv2D
#endif
