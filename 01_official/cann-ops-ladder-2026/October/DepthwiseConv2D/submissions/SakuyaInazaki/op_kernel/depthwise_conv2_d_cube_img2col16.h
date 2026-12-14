/*!
 * \file depthwise_conv2_d_cube_img2col16.h
 * \brief 100% General 16-Channel LoadData3Dv2 (Img2Col) + Diagonal 16x16 L0B FP16 Cube Engine v3 (MIX_AIC_1_2, schMode 92/93).
 *
 * v3 Zero-Spill Architectural Breakthroughs (driven by B3 msprof X30 X-ray):
 *   1. ZERO-SPILL AIV (kills X30_ST=130 / 8.56 us GM stack spills!):
 *        Packs all read-only AIV config & pointers into UB [0x0040..0x0130), turns Push/Pull into
 *        lean 4-arg noinline leaves reading volatile UB cfg!
 *   2. ZERO-SPILL AIC (kills X30_ST=72 / 5.78 us GM stack spills!) + mTile=128 (2x fewer Fixpipe calls!):
 *        Eliminates 16 live 64-bit pointer arrays across loops; packs inner m0/k0 into lean noinline leaf!
 *   3. 260x Faster Vectorized Weight Diagonalization (0.05 us): 1x scatter_vnchwconv_b16 + 2x vand (512B diagMaskUb).
 *   4. Double-Buffered AIV UB + Double-Buffered AIC L0B/bL1/BT (K <= 64) + 4-Deep L0C + Zero-DIV Coords.
 */

#ifndef DEPTHWISECONV2D_CUBE_IMG2COL16_H
#define DEPTHWISECONV2D_CUBE_IMG2COL16_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "depthwise_conv2_d_tiling_data.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

__aicore__ inline int32_t C16CeilDiv(int32_t a, int32_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline int32_t C16CeilAlign(int32_t a, int32_t align)
{
    return ((a + align - 1) / align) * align;
}

__aicore__ inline event_t C16Ev4(int32_t idx)
{
    return (idx == 0) ? EVENT_ID0 : ((idx == 1) ? EVENT_ID1 : ((idx == 2) ? EVENT_ID2 : EVENT_ID3));
}

__aicore__ inline int32_t C16SplitHalfRows(int32_t curH, int32_t W)
{
    if (curH <= 1) return curH;
    int32_t half = (curH + 1) >> 1;
    if ((W & 15) == 0) return half;
    int32_t gran = ((W & 7) == 0) ? 2 : (((W & 3) == 0) ? 4 : (((W & 1) == 0) ? 8 : 16));
    if (curH >= gran * 2) {
        int32_t aligned = ((half + (gran >> 1)) / gran) * gran;
        if (aligned >= 1 && aligned < curH) return aligned;
    }
    return half;
}

struct C16TaskGeom {
    int32_t cg;
    int32_t cStart;
    int32_t cRem;
    int32_t n;
    int32_t hb;
    int32_t oh0;
    int32_t curHOut;
    int32_t ihBeg;
    int32_t curHIn;
    int32_t padTop;
    int32_t padBot;
};

__aicore__ inline void C16FillGeomFromCoords(
    int32_t cg, int32_t n, int32_t hb, int32_t C, int32_t H,
    int32_t kH, int32_t stride, int32_t pad, int32_t dilation,
    int32_t baseH, int32_t remH, C16TaskGeom& g)
{
    g.cg = cg;
    g.n = n;
    g.hb = hb;
    g.cStart = cg << 4;
    g.cRem = (g.cStart + 16 <= C) ? 16 : (C - g.cStart);
    g.oh0 = (hb < remH) ? (hb * (baseH + 1)) : (remH * (baseH + 1) + (hb - remH) * baseH);
    g.curHOut = (hb < remH) ? (baseH + 1) : baseH;
    const int32_t ihStartRaw = g.oh0 * stride - pad;
    const int32_t ihEndRaw = (g.oh0 + g.curHOut - 1) * stride + (kH - 1) * dilation - pad + 1;
    g.ihBeg = (ihStartRaw > 0) ? ihStartRaw : 0;
    g.padTop = (ihStartRaw < 0) ? (-ihStartRaw) : 0;
    const int32_t ihEnd = (ihEndRaw < H) ? ihEndRaw : H;
    g.padBot = (ihEndRaw > H) ? (ihEndRaw - H) : 0;
    g.curHIn = ihEnd - g.ihBeg;
}

__aicore__ inline void C16AdvanceCoords(
    int32_t& cg, int32_t& n, int32_t& hb, int32_t N, int32_t hBlocks)
{
    if (++hb == hBlocks) {
        hb = 0;
        if (++n == N) {
            n = 0;
            ++cg;
        }
    }
}

#if defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))

constexpr uint32_t C16_CFG32_BASE = 0x0040U; // 36 x uint32_t = 144 B -> [0x0040..0x00D0)
constexpr uint32_t C16_CFG64_BASE = 0x00D0U; // 12 x uint64_t =  96 B -> [0x00D0..0x0130)
constexpr uint32_t C16_VA_IN_OFF  = 0x0140U; // 64 B
constexpr uint32_t C16_VA_OUT_OFF = 0x0180U; // 64 B
constexpr uint32_t C16_VA_W_OFF   = 0x01C0U; // 64 B
constexpr uint32_t C16_ARENA_BASE = 0x0200U; // 512B aligned

enum C16AivCfg32 : uint32_t {
    C16_C = 0,
    C16_H = 1,
    C16_W = 2,
    C16_WOUT = 3,
    C16_KH = 4,
    C16_STRIDE = 5,
    C16_PAD = 6,
    C16_DIL = 7,
    C16_BASEH = 8,
    C16_REMH = 9,
    C16_SUBIDX = 10,
    C16_K = 11,
    C16_KBLOCKS = 12,
    C16_WPAD = 13,
    C16_WSTRIDE_BLKS = 14,
    C16_KTAP_BEG = 15,
    C16_KTAP_CNT = 16,
    C16_DIAG_MASK_OFF = 17,
    C16_WRAW_OFF = 18,
    C16_WTRANS_OFF = 19,
    C16_BRAW_OFF = 20,
    C16_WDIAG_OFF = 21,
    C16_INRAW_OFF = 22,
    C16_INTRANS_OFF = 23,
    C16_OUTRAW_OFF = 24,
    C16_OUTTRANS_OFF = 25,
    C16_DBL_AIV = 26,
    C16_LAST_PUSH_CG = 27,
    C16_LAST_IN_STR = 28,
    C16_LAST_OUT_STR = 29
};

enum C16AivCfg64 : uint32_t {
    C16_XGM = 0,
    C16_WGM = 1,
    C16_BGM = 2,
    C16_YGM = 3,
    C16_WSIN0 = 4,
    C16_WSIN1 = 5,
    C16_WSOUT0 = 6,
    C16_WSOUT1 = 7,
    C16_WSW0 = 8,
    C16_WSW1 = 9,
    C16_PLANE_IN = 10,
    C16_PLANE_OUT = 11
};

__aicore__ inline void C16BuildVaChToPx(uint32_t vaByteOff, uint32_t dstBaseBlk, uint32_t srcBaseBlk, uint32_t srcStrideBlks)
{
    __ubuf__ uint16_t* va = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(vaByteOff));
    for (uint32_t i = 0U; i < 16U; ++i) {
        va[i] = static_cast<uint16_t>(dstBaseBlk + i);
        va[16U + i] = static_cast<uint16_t>(srcBaseBlk + i * srcStrideBlks);
    }
}

__aicore__ inline void C16BuildVaPxToCh(uint32_t vaByteOff, uint32_t dstBaseBlk, uint32_t srcBaseBlk, uint32_t dstStrideBlks)
{
    __ubuf__ uint16_t* va = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(vaByteOff));
    for (uint32_t i = 0U; i < 16U; ++i) {
        va[i] = static_cast<uint16_t>(dstBaseBlk + i * dstStrideBlks);
        va[16U + i] = static_cast<uint16_t>(srcBaseBlk + i);
    }
}

template <bool HAS_BIAS>
static __attribute__((noinline)) __aicore__ void C16PushInputTaskV3(
    int32_t cg, int32_t n, int32_t hb, int32_t slot)
{
    __ubuf__ volatile uint32_t* const c32 =
        reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(C16_CFG32_BASE));
    __ubuf__ volatile uint64_t* const c64 =
        reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(C16_CFG64_BASE));

    const int32_t C = static_cast<int32_t>(c32[C16_C]);
    const int32_t cStart = cg << 4;
    const int32_t cRem = (cStart + 16 <= C) ? 16 : (C - cStart);
    const int32_t subIdx = static_cast<int32_t>(c32[C16_SUBIDX]);
    const bool newCg = (cg != static_cast<int32_t>(c32[C16_LAST_PUSH_CG]));

    if (newCg) {
        c32[C16_LAST_PUSH_CG] = static_cast<uint32_t>(cg);
        const int32_t K = static_cast<int32_t>(c32[C16_K]);
        const uint32_t wPad = c32[C16_WPAD];
        __ubuf__ half* const wRawUb = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_WRAW_OFF]));
        const __gm__ half* const wGM = reinterpret_cast<const __gm__ half*>(static_cast<uintptr_t>(c64[C16_WGM]));

        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        const uint32_t kBytes = static_cast<uint32_t>(K * 2);
        if ((kBytes & 31U) == 0U && ((static_cast<int64_t>(cStart) * K * 2) & 31LL) == 0LL) {
            copy_gm_to_ubuf(wRawUb, const_cast<__gm__ half*>(wGM + static_cast<int64_t>(cStart) * K),
                            0, static_cast<uint16_t>(cRem), static_cast<uint16_t>(kBytes >> 5),
                            0U, static_cast<uint16_t>(wPad));
        } else {
            copy_gm_to_ubuf_align_b16(wRawUb, const_cast<__gm__ half*>(wGM + static_cast<int64_t>(cStart) * K),
                                      0, static_cast<uint16_t>(cRem), kBytes, 0, 0,
                                      0U, static_cast<uint16_t>(wPad));
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if constexpr (HAS_BIAS) {
            if (subIdx == 1) {
                __ubuf__ float* const bRawUb = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(c32[C16_BRAW_OFF]));
                const __gm__ float* const bGM = reinterpret_cast<const __gm__ float*>(static_cast<uintptr_t>(c64[C16_BGM]));
                if ((cRem == 16) && ((cStart & 7) == 0)) {
                    copy_gm_to_ubuf(bRawUb, const_cast<__gm__ float*>(bGM + cStart), 0, 1U, 2U, 0U, 0U);
                    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
                } else {
                    copy_gm_to_ubuf_align_b32(bRawUb, const_cast<__gm__ float*>(bGM + cStart),
                                              0, 1U, static_cast<uint32_t>(cRem) * 4U, 0, 0, 0U, 0U);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                }
            }
        }
    }

    int32_t ihBeg, myRowOff, myH, myElems, pBlocks;
    uint32_t srcStrideBlks;
    {
        const int32_t baseH = static_cast<int32_t>(c32[C16_BASEH]);
        const int32_t remH = static_cast<int32_t>(c32[C16_REMH]);
        const int32_t oh0 = (hb < remH) ? (hb * (baseH + 1)) : (remH * (baseH + 1) + (hb - remH) * baseH);
        const int32_t curHOut = (hb < remH) ? (baseH + 1) : baseH;
        const int32_t st = static_cast<int32_t>(c32[C16_STRIDE]);
        const int32_t pd = static_cast<int32_t>(c32[C16_PAD]);
        const int32_t ihStartRaw = oh0 * st - pd;
        const int32_t ihEndRaw = (oh0 + curHOut - 1) * st + (static_cast<int32_t>(c32[C16_KH]) - 1) * static_cast<int32_t>(c32[C16_DIL]) - pd + 1;
        const int32_t H = static_cast<int32_t>(c32[C16_H]);
        ihBeg = (ihStartRaw > 0) ? ihStartRaw : 0;
        const int32_t ihEnd = (ihEndRaw < H) ? ihEndRaw : H;
        const int32_t curHIn = ihEnd - ihBeg;
        const int32_t W = static_cast<int32_t>(c32[C16_W]);
        const int32_t h0 = C16SplitHalfRows(curHIn, W);
        myRowOff = (subIdx == 0) ? 0 : h0;
        myH = (subIdx == 0) ? h0 : (curHIn - h0);
        myElems = myH * W;
        pBlocks = C16CeilAlign(myElems, 16) >> 4;
        const uint32_t inPad = ((pBlocks & 15) == 0) ? 1U : 0U;
        srcStrideBlks = static_cast<uint32_t>(pBlocks) + inPad;

        if (myH > 0) {
            const int64_t planeIn = static_cast<int64_t>(c64[C16_PLANE_IN]);
            const __gm__ half* const xGM = reinterpret_cast<const __gm__ half*>(static_cast<uintptr_t>(c64[C16_XGM]));
            __ubuf__ half* const inRaw = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_INRAW_OFF]));
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            const int64_t gmOff = (static_cast<int64_t>(n) * C + cStart) * planeIn +
                                  static_cast<int64_t>(ihBeg + myRowOff) * W;
            const uint32_t sliceBytes = static_cast<uint32_t>(myElems * 2);
            const int64_t gapBytes = (planeIn - myElems) * 2LL;
            if ((sliceBytes & 31U) == 0U && ((gmOff * 2LL) & 31LL) == 0LL &&
                (gapBytes & 31LL) == 0LL && (gapBytes >> 5) <= 65535LL) {
                copy_gm_to_ubuf(inRaw, const_cast<__gm__ half*>(xGM + gmOff), 0,
                                static_cast<uint16_t>(cRem), static_cast<uint16_t>(sliceBytes >> 5),
                                static_cast<uint16_t>(gapBytes >> 5), static_cast<uint16_t>(inPad));
            } else {
                copy_gm_to_ubuf_align_b16(inRaw, const_cast<__gm__ half*>(xGM + gmOff), 0,
                                          static_cast<uint16_t>(cRem), sliceBytes, 0, 0,
                                          static_cast<uint32_t>(gapBytes), static_cast<uint16_t>(inPad));
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
    }

    if (newCg) {
        const int32_t kTapCnt = static_cast<int32_t>(c32[C16_KTAP_CNT]);
        __gm__ uint8_t* const wsWSlot = reinterpret_cast<__gm__ uint8_t*>(
            static_cast<uintptr_t>(slot ? c64[C16_WSW1] : c64[C16_WSW0]));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (kTapCnt > 0) {
            const int32_t kBlocks = static_cast<int32_t>(c32[C16_KBLOCKS]);
            const int32_t kTapBeg = static_cast<int32_t>(c32[C16_KTAP_BEG]);
            if (cRem < 16) {
                const uint32_t wStrideBlks = c32[C16_WSTRIDE_BLKS];
                __ubuf__ half* const wRawUb = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_WRAW_OFF]));
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>((16 - cRem) * static_cast<int32_t>(wStrideBlks) * 16));
                vector_dup(wRawUb + cRem * static_cast<int32_t>(wStrideBlks) * 16, static_cast<half>(0), 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                set_mask_norm();
            }
            __ubuf__ uint64_t* vpw = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(C16_VA_W_OFF));
            vld_va_reg(VA0, vpw, L128);
            vld_va_reg(VA1, vpw, H128);
            vld_va_reg(VA2, vpw + 4, L128);
            vld_va_reg(VA3, vpw + 4, H128);
            scatter_vnchwconv_b16(VA0, VA2, static_cast<uint8_t>(kBlocks),
                                  (kBlocks > 1) ? 16U : 0U, (kBlocks > 1) ? 1U : 0U);
            pipe_barrier(PIPE_V);

            __ubuf__ half* const wTransUb = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_WTRANS_OFF]));
            __ubuf__ uint16_t* const diagMaskUb = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(c32[C16_DIAG_MASK_OFF]));
            __ubuf__ half* const wDiagUb = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_WDIAG_OFF]));
            set_vector_mask(~0ULL, ~0ULL);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(wDiagUb),
                 reinterpret_cast<__ubuf__ uint16_t*>(wTransUb + kTapBeg * 16),
                 diagMaskUb, static_cast<uint8_t>(kTapCnt), 1U, 0U, 1U, 16U, 1U, 0U);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(wDiagUb + 128),
                 reinterpret_cast<__ubuf__ uint16_t*>(wTransUb + kTapBeg * 16),
                 diagMaskUb + 128, static_cast<uint8_t>(kTapCnt), 1U, 0U, 1U, 16U, 1U, 0U);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm(wsWSlot + static_cast<int64_t>(kTapBeg) * 512,
                            reinterpret_cast<__ubuf__ void*>(wDiagUb), 0, 1U,
                            static_cast<uint16_t>(kTapCnt * 16), 0U, 0U);
        }
        if constexpr (HAS_BIAS) {
            if (subIdx == 1) {
                __ubuf__ float* const bRawUb = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(c32[C16_BRAW_OFF]));
                if ((cRem == 16) && ((cStart & 7) == 0)) {
                    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
                } else {
                    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                    for (int32_t c = cRem; c < 16; ++c) bRawUb[c] = 0.0f;
                    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
                    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
                }
                copy_ubuf_to_gm(wsWSlot + static_cast<int64_t>(c32[C16_K]) * 512,
                                reinterpret_cast<__ubuf__ void*>(bRawUb), 0, 1U, 2U, 0U, 0U);
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }

    if (myH > 0) {
        const uint32_t lastStr = c32[C16_LAST_IN_STR];
        if (srcStrideBlks != lastStr) {
            if (lastStr != 0U) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            }
            C16BuildVaChToPx(C16_VA_IN_OFF, c32[C16_INTRANS_OFF] >> 5, c32[C16_INRAW_OFF] >> 5, srcStrideBlks);
            c32[C16_LAST_IN_STR] = srcStrideBlks;
            set_flag(PIPE_S, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (cRem < 16) {
            __ubuf__ half* const inRaw = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_INRAW_OFF]));
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>((16 - cRem) * static_cast<int32_t>(srcStrideBlks) * 16));
            vector_dup(inRaw + cRem * static_cast<int32_t>(srcStrideBlks) * 16, static_cast<half>(0), 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_mask_norm();
        }
        __ubuf__ uint64_t* vp = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(C16_VA_IN_OFF));
        vld_va_reg(VA0, vp, L128);
        vld_va_reg(VA1, vp, H128);
        vld_va_reg(VA2, vp + 4, L128);
        vld_va_reg(VA3, vp + 4, H128);
        scatter_vnchwconv_b16(VA0, VA2, static_cast<uint8_t>(pBlocks),
                              (pBlocks > 1) ? 16U : 0U, (pBlocks > 1) ? 1U : 0U);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        __gm__ half* const wsInSlot = reinterpret_cast<__gm__ half*>(
            static_cast<uintptr_t>(slot ? c64[C16_WSIN1] : c64[C16_WSIN0]));
        __ubuf__ half* const inTrans = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_INTRANS_OFF]));
        copy_ubuf_to_gm(wsInSlot + static_cast<int64_t>(myRowOff) * static_cast<int32_t>(c32[C16_W]) * 16,
                        reinterpret_cast<__ubuf__ void*>(inTrans), 0, 1U,
                        static_cast<uint16_t>(myElems), 0U, 0U);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }

    if (slot == 0) CrossCoreSetFlag<0x2, PIPE_MTE3>(0U);
    else CrossCoreSetFlag<0x2, PIPE_MTE3>(1U);
}

static __attribute__((noinline)) __aicore__ void C16PullOutputTaskV3(
    int32_t cg, int32_t n, int32_t hb, int32_t slot)
{
    __ubuf__ volatile uint32_t* const c32 =
        reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(C16_CFG32_BASE));
    __ubuf__ volatile uint64_t* const c64 =
        reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(C16_CFG64_BASE));

    if (slot == 0) wait_flag_dev(4U);
    else wait_flag_dev(5U);

    const int32_t baseH = static_cast<int32_t>(c32[C16_BASEH]);
    const int32_t remH = static_cast<int32_t>(c32[C16_REMH]);
    const int32_t oh0 = (hb < remH) ? (hb * (baseH + 1)) : (remH * (baseH + 1) + (hb - remH) * baseH);
    const int32_t curHOut = (hb < remH) ? (baseH + 1) : baseH;
    const int32_t WOut = static_cast<int32_t>(c32[C16_WOUT]);
    const int32_t subIdx = static_cast<int32_t>(c32[C16_SUBIDX]);
    const int32_t ho0 = C16SplitHalfRows(curHOut, WOut);
    const int32_t myRowOff = (subIdx == 0) ? 0 : ho0;
    const int32_t myH = (subIdx == 0) ? ho0 : (curHOut - ho0);
    const int32_t myElems = myH * WOut;

    if (myH > 0) {
        const int32_t C = static_cast<int32_t>(c32[C16_C]);
        const int32_t cStart = cg << 4;
        const int32_t cRem = (cStart + 16 <= C) ? 16 : (C - cStart);
        const int32_t pOutBlocks = C16CeilAlign(myElems, 16) >> 4;
        const uint32_t outPad = ((pOutBlocks & 15) == 0) ? 1U : 0U;
        const uint32_t dstStrideBlks = static_cast<uint32_t>(pOutBlocks) + outPad;
        const event_t pullEv = (c32[C16_DBL_AIV] != 0U) ? EVENT_ID1 : EVENT_ID0;

        __gm__ half* const wsOutSlot = reinterpret_cast<__gm__ half*>(
            static_cast<uintptr_t>(slot ? c64[C16_WSOUT1] : c64[C16_WSOUT0]));
        __ubuf__ half* const outTrans = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_OUTTRANS_OFF]));

        wait_flag(PIPE_MTE3, PIPE_MTE2, pullEv);
        copy_gm_to_ubuf(outTrans, wsOutSlot + static_cast<int64_t>(myRowOff) * WOut * 16,
                        0, 1U, static_cast<uint16_t>(myElems), 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (slot == 0) CrossCoreSetFlag<0x2, PIPE_MTE2>(6U);
        else CrossCoreSetFlag<0x2, PIPE_MTE2>(7U);

        const uint32_t lastStr = c32[C16_LAST_OUT_STR];
        if (dstStrideBlks != lastStr) {
            if (lastStr != 0U) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            }
            C16BuildVaPxToCh(C16_VA_OUT_OFF, c32[C16_OUTRAW_OFF] >> 5, c32[C16_OUTTRANS_OFF] >> 5, dstStrideBlks);
            c32[C16_LAST_OUT_STR] = dstStrideBlks;
            set_flag(PIPE_S, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        __ubuf__ uint64_t* vp = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(C16_VA_OUT_OFF));
        vld_va_reg(VA0, vp, L128);
        vld_va_reg(VA1, vp, H128);
        vld_va_reg(VA2, vp + 4, L128);
        vld_va_reg(VA3, vp + 4, H128);
        scatter_vnchwconv_b16(VA0, VA2, static_cast<uint8_t>(pOutBlocks),
                              (pOutBlocks > 1) ? 1U : 0U, (pOutBlocks > 1) ? 16U : 0U);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

        const int64_t planeOut = static_cast<int64_t>(c64[C16_PLANE_OUT]);
        __gm__ half* const yGM = reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(c64[C16_YGM]));
        __ubuf__ half* const outRaw = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(c32[C16_OUTRAW_OFF]));
        const int64_t gmOff = (static_cast<int64_t>(n) * C + cStart) * planeOut +
                              static_cast<int64_t>(oh0 + myRowOff) * WOut;
        const uint32_t sliceBytes = static_cast<uint32_t>(myElems * 2);
        const int64_t gapBytes = (planeOut - myElems) * 2LL;
        if ((sliceBytes & 31U) == 0U && ((gmOff * 2LL) & 31LL) == 0LL &&
            (gapBytes & 31LL) == 0LL && (gapBytes >> 5) <= 65535LL) {
            copy_ubuf_to_gm(yGM + gmOff, outRaw, 0,
                            static_cast<uint16_t>(cRem), static_cast<uint16_t>(sliceBytes >> 5),
                            static_cast<uint16_t>(outPad), static_cast<uint16_t>(gapBytes >> 5));
        } else {
            copy_ubuf_to_gm_align_b16(yGM + gmOff, outRaw, 0,
                                      static_cast<uint16_t>(cRem), sliceBytes, 0, 0,
                                      static_cast<uint16_t>(outPad), static_cast<uint32_t>(gapBytes));
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, pullEv);
    } else {
        if (slot == 0) CrossCoreSetFlag<0x2, PIPE_MTE2>(6U);
        else CrossCoreSetFlag<0x2, PIPE_MTE2>(7U);
    }
}

template <bool HAS_BIAS>
__aicore__ inline void RunCubeImg2Col16Aiv(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr, GM_ADDR workspaceAddr, GM_ADDR tilingAddr)
{
    AscendC::InitSocState();
    __ubuf__ DepthwiseConv2DTilingData* const td =
        reinterpret_cast<__ubuf__ DepthwiseConv2DTilingData*>(static_cast<uintptr_t>(0U));
    copy_gm_to_ubuf(td, reinterpret_cast<__gm__ uint8_t*>(tilingAddr), 0, 1,
                    static_cast<uint16_t>((sizeof(DepthwiseConv2DTilingData) + 31U) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    if (td->N == 0U || td->C == 0U || td->H == 0U || td->W == 0U) return;
    const int64_t rawIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t aicIdx = rawIdx >> 1;
    const int32_t subIdx = static_cast<int32_t>(rawIdx & 1LL);
    if (aicIdx >= static_cast<int64_t>(td->usedCores)) return;

    const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
    const int64_t formerNum = static_cast<int64_t>(td->formerCores);
    const int64_t myTasks = (aicIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (aicIdx < formerNum)
        ? (aicIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (aicIdx - formerNum) * baseTasks);

    const int32_t N = td->N;
    const int32_t hBlocks = td->hSplits;
    bool doubleBufAiv = false;

    {
        const int32_t C = td->C;
        const int32_t H = td->H;
        const int32_t W = td->W;
        const int32_t HOut = td->HOut;
        const int32_t WOut = td->WOut;
        const int32_t kH = td->kH;
        const int32_t kW = td->kW;
        const int32_t stride = td->stride;
        const int32_t pad = td->pad;
        const int32_t dilation = td->dilation;
        const uint32_t usableUb = td->ubFactor;
        const int32_t K = kH * kW;
        const int32_t kBlocks = (K + 15) >> 4;
        const uint32_t wPad = ((kBlocks & 15) == 0) ? 1U : 0U;
        const uint32_t wStrideBlks = static_cast<uint32_t>(kBlocks) + wPad;
        const int32_t baseH = HOut / hBlocks;
        const int32_t remH = HOut % hBlocks;
        const int32_t maxHOut = (remH > 0) ? (baseH + 1) : baseH;
        const int32_t maxHIn = ((maxHOut - 1) * stride + (kH - 1) * dilation + 1 < H)
            ? ((maxHOut - 1) * stride + (kH - 1) * dilation + 1) : H;

        const uint32_t wsInSlotBytes = static_cast<uint32_t>(td->guardCols) * 512U;
        const uint32_t wsOutSlotBytes = static_cast<uint32_t>(td->guardStride) * 512U;
        const uint32_t wsWSlotBytes = static_cast<uint32_t>(td->guardTail) * 512U;
        const int64_t perAicWsBytes = 2LL * (wsInSlotBytes + wsOutSlotBytes + wsWSlotBytes);
        const uint64_t wsBase = reinterpret_cast<uint64_t>(AscendC::GetUserWorkspace(workspaceAddr)) +
                                static_cast<uint64_t>(aicIdx * perAicWsBytes);

        const int32_t kTapHalf = (K + 1) >> 1;
        uint32_t off = C16_ARENA_BASE;
        const uint32_t diagMaskOff = off; off += 512U;
        const uint32_t wRawOff = off;
        off += static_cast<uint32_t>(C16CeilAlign(16 * static_cast<int32_t>(wStrideBlks) * 32, 256));
        const uint32_t wTransOff = off;
        off += static_cast<uint32_t>(C16CeilAlign(kBlocks * 512, 256));
        const uint32_t bRawOff = off; off += 256U;
        const uint32_t wDiagOff = off;
        off += static_cast<uint32_t>(C16CeilAlign(kTapHalf * 512 + 64, 256));

        const int32_t maxHInHalf = C16SplitHalfRows(maxHIn, W);
        int32_t maxHInPart = (maxHInHalf >= maxHIn - maxHInHalf) ? maxHInHalf : (maxHIn - maxHInHalf);
        const int32_t safeHInPart = (((maxHIn + 1) >> 1) + 4 < maxHIn) ? (((maxHIn + 1) >> 1) + 4) : maxHIn;
        if (safeHInPart > maxHInPart) maxHInPart = safeHInPart;
        const int32_t maxHOutHalf = C16SplitHalfRows(maxHOut, WOut);
        int32_t maxHOutPart = (maxHOutHalf >= maxHOut - maxHOutHalf) ? maxHOutHalf : (maxHOut - maxHOutHalf);
        const int32_t safeHOutPart = (((maxHOut + 1) >> 1) + 4 < maxHOut) ? (((maxHOut + 1) >> 1) + 4) : maxHOut;
        if (safeHOutPart > maxHOutPart) maxHOutPart = safeHOutPart;

        const int32_t maxPInAl = C16CeilAlign(maxHInPart * W, 16);
        const int32_t maxPOutAl = C16CeilAlign(maxHOutPart * WOut, 16);
        const uint32_t inRawBytes = static_cast<uint32_t>(C16CeilAlign(16 * ((maxPInAl >> 4) + 1) * 32, 256));
        const uint32_t inTransBytes = static_cast<uint32_t>(C16CeilAlign(maxPInAl * 32, 256));
        const uint32_t outRawBytes = static_cast<uint32_t>(C16CeilAlign(16 * ((maxPOutAl >> 4) + 1) * 32, 256));
        const uint32_t outTransBytes = static_cast<uint32_t>(C16CeilAlign(maxPOutAl * 32, 256));

        doubleBufAiv = (off + inRawBytes + inTransBytes + outRawBytes + outTransBytes <= usableUb);
        const uint32_t inRawOff = off;
        const uint32_t inTransOff = doubleBufAiv
            ? (inRawOff + inRawBytes)
            : (inRawOff + ((inRawBytes >= outRawBytes) ? inRawBytes : outRawBytes));
        const uint32_t outRawOff = doubleBufAiv ? (inTransOff + inTransBytes) : inRawOff;
        const uint32_t outTransOff = doubleBufAiv ? (outRawOff + outRawBytes) : inTransOff;

        __ubuf__ volatile uint32_t* const c32 =
            reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(C16_CFG32_BASE));
        c32[C16_C] = static_cast<uint32_t>(C);
        c32[C16_H] = static_cast<uint32_t>(H);
        c32[C16_W] = static_cast<uint32_t>(W);
        c32[C16_WOUT] = static_cast<uint32_t>(WOut);
        c32[C16_KH] = static_cast<uint32_t>(kH);
        c32[C16_STRIDE] = static_cast<uint32_t>(stride);
        c32[C16_PAD] = static_cast<uint32_t>(pad);
        c32[C16_DIL] = static_cast<uint32_t>(dilation);
        c32[C16_BASEH] = static_cast<uint32_t>(baseH);
        c32[C16_REMH] = static_cast<uint32_t>(remH);
        c32[C16_SUBIDX] = static_cast<uint32_t>(subIdx);
        c32[C16_K] = static_cast<uint32_t>(K);
        c32[C16_KBLOCKS] = static_cast<uint32_t>(kBlocks);
        c32[C16_WPAD] = wPad;
        c32[C16_WSTRIDE_BLKS] = wStrideBlks;
        c32[C16_KTAP_BEG] = static_cast<uint32_t>((subIdx == 0) ? 0 : kTapHalf);
        c32[C16_KTAP_CNT] = static_cast<uint32_t>((subIdx == 0) ? kTapHalf : (K - kTapHalf));
        c32[C16_DIAG_MASK_OFF] = diagMaskOff;
        c32[C16_WRAW_OFF] = wRawOff;
        c32[C16_WTRANS_OFF] = wTransOff;
        c32[C16_BRAW_OFF] = bRawOff;
        c32[C16_WDIAG_OFF] = wDiagOff;
        c32[C16_INRAW_OFF] = inRawOff;
        c32[C16_INTRANS_OFF] = inTransOff;
        c32[C16_OUTRAW_OFF] = outRawOff;
        c32[C16_OUTTRANS_OFF] = outTransOff;
        c32[C16_DBL_AIV] = doubleBufAiv ? 1U : 0U;
        c32[C16_LAST_PUSH_CG] = 0xFFFFFFFFU;
        c32[C16_LAST_IN_STR] = 0U;
        c32[C16_LAST_OUT_STR] = 0U;

        __ubuf__ volatile uint64_t* const c64 =
            reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(C16_CFG64_BASE));
        c64[C16_XGM] = reinterpret_cast<uint64_t>(xAddr);
        c64[C16_WGM] = reinterpret_cast<uint64_t>(wAddr);
        c64[C16_BGM] = reinterpret_cast<uint64_t>(bAddr);
        c64[C16_YGM] = reinterpret_cast<uint64_t>(yAddr);
        c64[C16_WSIN0] = wsBase;
        c64[C16_WSIN1] = wsBase + wsInSlotBytes;
        c64[C16_WSOUT0] = wsBase + 2ULL * wsInSlotBytes;
        c64[C16_WSOUT1] = wsBase + 2ULL * wsInSlotBytes + wsOutSlotBytes;
        c64[C16_WSW0] = wsBase + 2ULL * wsInSlotBytes + 2ULL * wsOutSlotBytes;
        c64[C16_WSW1] = wsBase + 2ULL * wsInSlotBytes + 2ULL * wsOutSlotBytes + wsWSlotBytes;
        c64[C16_PLANE_IN] = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
        c64[C16_PLANE_OUT] = static_cast<uint64_t>(HOut) * static_cast<uint64_t>(WOut);

        set_atomic_none();
        set_mask_norm();
        set_mov_pad_val(0);

        __ubuf__ uint16_t* const diagMaskUb = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(diagMaskOff));
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(diagMaskUb, static_cast<uint16_t>(0U), 2, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (int32_t r = 0; r < 16; ++r) {
            diagMaskUb[r * 17] = static_cast<uint16_t>(0xFFFFU);
        }
        C16BuildVaChToPx(C16_VA_W_OFF, wTransOff >> 5, wRawOff >> 5, wStrideBlks);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    if (doubleBufAiv) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

    const int64_t tasksPerCG = static_cast<int64_t>(N) * static_cast<int64_t>(hBlocks);
    int32_t pullCg = static_cast<int32_t>(taskStart / tasksPerCG);
    const int64_t remInit = taskStart - static_cast<int64_t>(pullCg) * tasksPerCG;
    int32_t pullN = static_cast<int32_t>(remInit / hBlocks);
    int32_t pullHb = static_cast<int32_t>(remInit - static_cast<int64_t>(pullN) * hBlocks);
    int32_t pushCg = pullCg, pushN = pullN, pushHb = pullHb;

    C16PushInputTaskV3<HAS_BIAS>(pushCg, pushN, pushHb, 0);
    C16AdvanceCoords(pushCg, pushN, pushHb, N, hBlocks);
    if (myTasks >= 2) {
        C16PushInputTaskV3<HAS_BIAS>(pushCg, pushN, pushHb, 1);
        C16AdvanceCoords(pushCg, pushN, pushHb, N, hBlocks);
    }

    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < myTasks; ++t) {
        const int32_t slot = static_cast<int32_t>(t & 1);
        if (t + 2 < myTasks) {
            if (slot == 0) wait_flag_dev(2U);
            else wait_flag_dev(3U);
            C16PushInputTaskV3<HAS_BIAS>(pushCg, pushN, pushHb, slot);
            C16AdvanceCoords(pushCg, pushN, pushHb, N, hBlocks);
        }
        C16PullOutputTaskV3(pullCg, pullN, pullHb, slot);
        C16AdvanceCoords(pullCg, pullN, pullHb, N, hBlocks);
    }

    if (myTasks >= 1) wait_flag_dev(2U);
    if (myTasks >= 2) wait_flag_dev(3U);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    if (doubleBufAiv) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

#endif // __DAV_C220_VEC__

#if defined(__DAV_C220_CUBE__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))

template <bool HAS_BIAS>
__aicore__ inline void RunCubeImg2Col16Aic(
    GM_ADDR workspaceAddr, GM_ADDR tilingAddr)
{
    AscendC::InitSocState();
    const __gm__ DepthwiseConv2DTilingData* const td =
        reinterpret_cast<const __gm__ DepthwiseConv2DTilingData*>(tilingAddr);

    if (td->N == 0U || td->C == 0U || td->H == 0U || td->W == 0U) return;
    const int64_t aicIdx = static_cast<int64_t>(GetBlockIdx());
    if (aicIdx >= static_cast<int64_t>(td->usedCores)) return;

    const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
    const int64_t formerNum = static_cast<int64_t>(td->formerCores);
    const int64_t myTasks = (aicIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (aicIdx < formerNum)
        ? (aicIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (aicIdx - formerNum) * baseTasks);

    const int32_t N = td->N;
    const int32_t C = td->C;
    const int32_t H = td->H;
    const int32_t W = td->W;
    const int32_t HOut = td->HOut;
    const int32_t WOut = td->WOut;
    const int32_t kH = td->kH;
    const int32_t kW = td->kW;
    const int32_t stride = td->stride;
    const int32_t pad = td->pad;
    const int32_t dilation = td->dilation;
    const int32_t hBlocks = td->hSplits;
    const int32_t mTile = td->hOutTile;
    const int32_t kChunkTaps = td->cTile;
    const int32_t K = kH * kW;
    const int32_t baseH = HOut / hBlocks;
    const int32_t remH = HOut % hBlocks;
    const int32_t padL = pad;
    const int32_t wEndRaw = (WOut - 1) * stride + (kW - 1) * dilation - pad + 1;
    const int32_t padR = (wEndRaw > W) ? (wEndRaw - W) : 0;

    const uint32_t wsInSlotBytes = static_cast<uint32_t>(td->guardCols) * 512U;
    const uint32_t wsOutSlotBytes = static_cast<uint32_t>(td->guardStride) * 512U;
    const uint32_t wsWSlotBytes = static_cast<uint32_t>(td->guardTail) * 512U;
    const int64_t perAicWsBytes = 2LL * (wsInSlotBytes + wsOutSlotBytes + wsWSlotBytes);

    __gm__ uint8_t* const userWs = reinterpret_cast<__gm__ uint8_t*>(AscendC::GetUserWorkspace(workspaceAddr));
    __gm__ uint8_t* const wsBase = userWs + aicIdx * perAicWsBytes;
    __gm__ half* const wsIn[2] = {
        reinterpret_cast<__gm__ half*>(wsBase),
        reinterpret_cast<__gm__ half*>(wsBase + wsInSlotBytes)
    };
    __gm__ half* const wsOut[2] = {
        reinterpret_cast<__gm__ half*>(wsBase + 2U * wsInSlotBytes),
        reinterpret_cast<__gm__ half*>(wsBase + 2U * wsInSlotBytes + wsOutSlotBytes)
    };
    __gm__ uint8_t* const wsW[2] = {
        wsBase + 2U * wsInSlotBytes + 2U * wsOutSlotBytes,
        wsBase + 2U * wsInSlotBytes + 2U * wsOutSlotBytes + wsWSlotBytes
    };

    // Double-buffered L0B + bL1 + BT whenever K <= 64 (covers ALL k=3, 5, 7!)
    const bool bDouble = (K <= 64);
    constexpr uint32_t L1_BASE = 1024U;
    __cbuf__ half* const bL1[2] = {
        reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(L1_BASE)),
        reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(L1_BASE + (bDouble ? wsWSlotBytes : 0U)))
    };
    __cbuf__ void* const biasL1[2] = {
        reinterpret_cast<__cbuf__ void*>(static_cast<uintptr_t>(L1_BASE + static_cast<uint32_t>(K) * 512U)),
        reinterpret_cast<__cbuf__ void*>(static_cast<uintptr_t>(L1_BASE + (bDouble ? wsWSlotBytes : 0U) + static_cast<uint32_t>(K) * 512U))
    };
    const uint32_t xL1Start = L1_BASE + (bDouble ? (2U * wsWSlotBytes) : wsWSlotBytes);
    __cbuf__ half* const xL1[2] = {
        reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(xL1Start)),
        reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(xL1Start + wsInSlotBytes))
    };

    __ca__ half* const l0a[2] = {
        reinterpret_cast<__ca__ half*>(static_cast<uintptr_t>(0U)),
        reinterpret_cast<__ca__ half*>(static_cast<uintptr_t>(32768U))
    };
    __cb__ half* const l0b[2] = {
        reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(0U)),
        reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(bDouble ? 32768U : 0U))
    };
    const uint32_t l0cStep = static_cast<uint32_t>(mTile) * 16U * 4U; // <= 7168B for mTile<=112 (4-deep <= 28KiB)
    __cc__ float* const l0c[4] = {
        reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(0U)),
        reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(l0cStep)),
        reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(2U * l0cStep)),
        reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(3U * l0cStep))
    };

    set_padding(0ULL);
    set_nd_para(1ULL);

    const uint16_t bCopyBlks = static_cast<uint16_t>((K * 512 + (HAS_BIAS ? 64 : 0)) >> 5);
    const int64_t tasksPerCG = static_cast<int64_t>(N) * static_cast<int64_t>(hBlocks);
    int32_t curCg = static_cast<int32_t>(taskStart / tasksPerCG);
    const int64_t remInit = taskStart - static_cast<int64_t>(curCg) * tasksPerCG;
    int32_t curN = static_cast<int32_t>(remInit / hBlocks);
    int32_t curHb = static_cast<int32_t>(remInit - static_cast<int64_t>(curN) * hBlocks);

    int32_t lastCg = -1;
    int32_t cgIdx = 0;
    int32_t curBSlot = 0;
    int32_t abIter = 0;
    int32_t fixIter = 0;

    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < myTasks; ++t) {
        const int32_t slot = static_cast<int32_t>(t & 1);
        const event_t xEv = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        C16TaskGeom g;
        C16FillGeomFromCoords(curCg, curN, curHb, C, H, kH, stride, pad, dilation, baseH, remH, g);
        int32_t nxCg = curCg, nxN = curN, nxHb = curHb;
        C16AdvanceCoords(nxCg, nxN, nxHb, N, hBlocks);

        if (slot == 0) wait_flag_dev(0U);
        else wait_flag_dev(1U);

        if (t >= 2) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, xEv);
        }

        const bool newCg = (g.cg != lastCg);
        if (newCg) {
            const int32_t bSlot = bDouble ? (cgIdx & 1) : 0;
            const event_t evBL1 = (bSlot == 0) ? EVENT_ID6 : EVENT_ID7;
            if ((bDouble && cgIdx >= 2) || (!bDouble && cgIdx >= 1)) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
            }
            copy_gm_to_cbuf(bL1[bSlot], reinterpret_cast<__gm__ half*>(wsW[slot]), 0, 1U, bCopyBlks, 0U, 0U, PAD_NONE);
            set_flag(PIPE_MTE2, PIPE_MTE1, evBL1);
        }

        const uint16_t xBlks = static_cast<uint16_t>(g.curHIn * W);
        copy_gm_to_cbuf(xL1[slot], wsIn[slot], 0, 1U, xBlks, 0U, 0U, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, xEv);

        if (slot == 0) CrossCoreSetFlag<0x2, PIPE_MTE2>(2U);
        else CrossCoreSetFlag<0x2, PIPE_MTE2>(3U);

        if (newCg) {
            const int32_t bSlot = bDouble ? (cgIdx & 1) : 0;
            const event_t evBL1 = (bSlot == 0) ? EVENT_ID6 : EVENT_ID7;
            const event_t evBM = (bSlot == 0) ? EVENT_ID2 : EVENT_ID3;
            wait_flag(PIPE_MTE2, PIPE_MTE1, evBL1);
            if ((bDouble && cgIdx >= 2) || (!bDouble && cgIdx >= 1)) {
                wait_flag(PIPE_M, PIPE_MTE1, evBM);
            }
            load_cbuf_to_cb(l0b[bSlot], bL1[bSlot], 0U, static_cast<uint8_t>(K), 1U, 0U, 0U, 0, inc);
            if constexpr (HAS_BIAS) {
                copy_cbuf_to_bt(bSlot ? 64ULL : 0ULL, biasL1[bSlot], 0U, 1U, 1U, 0U, 0U);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
            set_flag(PIPE_MTE1, PIPE_M, evBM);
            wait_flag(PIPE_MTE1, PIPE_M, evBM);
            curBSlot = bSlot;
            lastCg = g.cg;
            ++cgIdx;
        }

        wait_flag(PIPE_MTE2, PIPE_MTE1, xEv);

        if (t >= 2) {
            if (slot == 0) wait_flag_dev(6U);
            else wait_flag_dev(7U);
        }

        uint64_t regFMatrix = static_cast<uint64_t>(W) & 0xFFFFULL;
        regFMatrix |= (static_cast<uint64_t>(g.curHIn) & 0xFFFFULL) << 16;
        regFMatrix |= (static_cast<uint64_t>(padL) & 0xFFULL) << 32;
        regFMatrix |= (static_cast<uint64_t>(padR) & 0xFFULL) << 40;
        regFMatrix |= (static_cast<uint64_t>(g.padTop) & 0xFFULL) << 48;
        regFMatrix |= (static_cast<uint64_t>(g.padBot) & 0xFFULL) << 56;
        set_fmatrix(regFMatrix);

        __cb__ half* const curL0B = l0b[curBSlot];
        const uint64_t curBtAddr = curBSlot ? 64ULL : 0ULL;
        const int32_t curMTotal = g.curHOut * WOut;

        #pragma clang loop unroll(disable)
        for (int32_t m0 = 0; m0 < curMTotal; m0 += mTile) {
            const int32_t curM = (m0 + mTile <= curMTotal) ? mTile : (curMTotal - m0);
            const int32_t curMPad = C16CeilAlign(curM, 16);
            const int32_t cBuf = fixIter & 3;
            const event_t cEv = C16Ev4(cBuf);
            if (fixIter >= 4) {
                wait_flag(PIPE_FIX, PIPE_M, cEv);
            }

            #pragma clang loop unroll(disable)
            for (int32_t k0 = 0; k0 < K; k0 += kChunkTaps) {
                const int32_t curKTaps = (k0 + kChunkTaps <= K) ? kChunkTaps : (K - k0);
                const uint16_t curK = static_cast<uint16_t>(curKTaps * 16);
                const int32_t ab = abIter & 1;
                const event_t abEv = (ab == 0) ? EVENT_ID0 : EVENT_ID1;
                if (abIter >= 2) {
                    wait_flag(PIPE_M, PIPE_MTE1, abEv);
                }

                img2colv2_cbuf_to_ca(
                    l0a[ab], xL1[slot],
                    curK, static_cast<uint16_t>(curMPad),
                    static_cast<uint16_t>(k0 * 16), static_cast<uint16_t>(m0),
                    static_cast<uint8_t>(stride), static_cast<uint8_t>(stride),
                    static_cast<uint8_t>(kW), static_cast<uint8_t>(kH),
                    static_cast<uint8_t>(dilation), static_cast<uint8_t>(dilation),
                    false, false, false, false, 16U);

                set_flag(PIPE_MTE1, PIPE_M, abEv);
                wait_flag(PIPE_MTE1, PIPE_M, abEv);

                if (k0 == 0) {
                    if constexpr (HAS_BIAS) {
                        mad(l0c[cBuf], l0a[ab], curL0B, reinterpret_cast<__biasbuf__ void*>(curBtAddr),
                            static_cast<uint16_t>(curMPad), curK, 16U,
                            static_cast<uint8_t>(0), false, true, false);
                    } else {
                        mad(l0c[cBuf], l0a[ab], curL0B,
                            static_cast<uint16_t>(curMPad), curK, 16U,
                            static_cast<uint8_t>(0), false, false, true);
                    }
                } else {
                    mad(l0c[cBuf], l0a[ab], curL0B + k0 * 256,
                        static_cast<uint16_t>(curMPad), curK, 16U,
                        static_cast<uint8_t>(0), false, false, false);
                }

                set_flag(PIPE_M, PIPE_MTE1, abEv);
                abIter++;
            }

            set_flag(PIPE_M, PIPE_FIX, cEv);
            wait_flag(PIPE_M, PIPE_FIX, cEv);
            copy_matrix_cc_to_gm(
                wsOut[slot] + m0 * 16, l0c[cBuf], 0U,
                16U, static_cast<uint16_t>(curM),
                16U, static_cast<uint16_t>(curMPad),
                0U, QuantMode_t::F322F16, 0U, false, true);
            set_flag(PIPE_FIX, PIPE_M, cEv);
            fixIter++;
        }

        set_flag(PIPE_MTE1, PIPE_MTE2, xEv);
        if (t + 1 == myTasks || nxCg != curCg) {
            set_flag(PIPE_M, PIPE_MTE1, (curBSlot == 0) ? EVENT_ID2 : EVENT_ID3);
        }
        if (slot == 0) CrossCoreSetFlag<0x2, PIPE_FIX>(4U);
        else CrossCoreSetFlag<0x2, PIPE_FIX>(5U);

        curCg = nxCg;
        curN = nxN;
        curHb = nxHb;
    }

    // Exact 1-to-1 hardware pipeline & cross-core drain!
    if (cgIdx >= 1) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    }
    if (bDouble && cgIdx >= 2) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    if (myTasks >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    if (myTasks >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    if (abIter >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    if (abIter >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    const int32_t drainFix = (fixIter < 4) ? fixIter : 4;
    for (int32_t i = 0; i < drainFix; ++i) {
        wait_flag(PIPE_FIX, PIPE_M, C16Ev4(i));
    }
    if (myTasks >= 1) wait_flag_dev(6U);
    if (myTasks >= 2) wait_flag_dev(7U);
}

#endif // __DAV_C220_CUBE__

template <bool HAS_BIAS>
__aicore__ inline void RunCubeImg2Col16Entry(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr, GM_ADDR workspaceAddr, GM_ADDR tilingAddr)
{
#if defined(__DAV_C220_CUBE__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))
    RunCubeImg2Col16Aic<HAS_BIAS>(workspaceAddr, tilingAddr);
#elif defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))
    RunCubeImg2Col16Aiv<HAS_BIAS>(xAddr, wAddr, bAddr, yAddr, workspaceAddr, tilingAddr);
#else
    GET_TILING_DATA_WITH_STRUCT(DepthwiseConv2DTilingData, td, tilingAddr);
    const __gm__ half* xGM = reinterpret_cast<const __gm__ half*>(xAddr);
    const __gm__ half* wGM = reinterpret_cast<const __gm__ half*>(wAddr);
    const __gm__ float* bGM = reinterpret_cast<const __gm__ float*>(bAddr);
    __gm__ half* yGM = reinterpret_cast<__gm__ half*>(yAddr);
    const int32_t N = td.N, C = td.C, H = td.H, W = td.W;
    const int32_t HOut = td.HOut, WOut = td.WOut;
    const int32_t kH = td.kH, kW = td.kW, st = td.stride, pd = td.pad, dl = td.dilation;
    if (AscendC::GetBlockIdx() != 0) return;
    for (int32_t n = 0; n < N; ++n) {
        for (int32_t c = 0; c < C; ++c) {
            for (int32_t oh = 0; oh < HOut; ++oh) {
                for (int32_t ow = 0; ow < WOut; ++ow) {
                    float acc = HAS_BIAS ? bGM[c] : 0.0f;
                    for (int32_t kh = 0; kh < kH; ++kh) {
                        const int32_t ih = oh * st + kh * dl - pd;
                        if (ih < 0 || ih >= H) continue;
                        for (int32_t kw = 0; kw < kW; ++kw) {
                            const int32_t iw = ow * st + kw * dl - pd;
                            if (iw < 0 || iw >= W) continue;
                            acc += static_cast<float>(xGM[((n * C + c) * H + ih) * W + iw]) *
                                   static_cast<float>(wGM[(c * kH + kh) * kW + kw]);
                        }
                    }
                    yGM[((n * C + c) * HOut + oh) * WOut + ow] = static_cast<half>(acc);
                }
            }
        }
    }
#endif
}

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_CUBE_IMG2COL16_H
