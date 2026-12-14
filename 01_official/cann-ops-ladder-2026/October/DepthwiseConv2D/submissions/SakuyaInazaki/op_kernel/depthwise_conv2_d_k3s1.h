/*!
 * \file depthwise_conv2_d_k3s1.h
 * \brief DepthwiseConv2D specialized 3x3 (kH==3, kW==3, stride==1, dilation==1, pad==1, wTile==W_out) AIV engine.
 *        v3.3:
 *        - Dedicated schMode entry (algoMode=3 Contig / algoMode=6 Padded) -> ZERO callee-save spills!
 *        - Unified single compute loop + volatile UB_CFG_BASE reads -> ZERO GM stack spills!
 *        - Early x0 DMA overlapped with mask/zero init + 32B-aligned w/b DavGmToUb!
 *        - Packed multi-row dstRepStride >= 8 DavZeroLeftBorder/RightBorder (~12x faster, ZERO extra UB!)
 *        - FP16 bias folded into vector_dup(accBuf, curBias) -> eliminates end vadds + barrier!
 *        - FP16 tmpBuf / !HAS_BIAS first tap via vconv_f162f32 + vmuls -> skips dup(0) + 1 VAXPY!
 */

#ifndef DEPTHWISECONV2D_K3S1_H
#define DEPTHWISECONV2D_K3S1_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"
#include "depthwise_conv2_d_dav.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

struct K3TileMeta {
    int64_t nc;
    int32_t c;
    int32_t oh0;
    int32_t curH;
    int32_t ihBeg;
    int32_t curHIn;
};

#if DW_DAV220_NPU

enum K3CfgIdx : uint32_t {
    K3_C = 0,
    K3_H = 1,
    K3_W = 2,
    K3_HBLOCKS = 3,
    K3_HTILE = 4,
    K3_WB_MAX = 5,
    K3_BASE_H = 6,
    K3_REM_H = 7,
    K3_ROW_STRIDE_ELEMS = 8,
    K3_IN_ROW_BLKS = 9,
    K3_RIGHT_PAD = 10,
    K3_NEED_TMP = 11,
    K3_X0_OFF = 12,
    K3_X1_OFF = 13,
    K3_XSHIFT_OFF = 14,
    K3_Y0_OFF = 15,
    K3_Y1_OFF = 16,
    K3_ACC_OFF = 17,
    K3_TMP_OFF = 18,
    K3_MASKL_OFF = 19,
    K3_MASKR_OFF = 20,
    K3_W_OFF = 21,
    K3_B_OFF = 22,
    K3_ANDL_OFF = 23,
    K3_ANDR_OFF = 24,
    K3_PLANE_ELEMS = 25,
    K3_INNER_ELEMS = 26,
    K3_BATCH_B = 27,
    K3_BUF_NUM = 28,
    K3_W_CUR = 29,
    K3_B_CUR = 30
};

// Zero-spill helper: issues 1 tap across prevB planes without hoisting 9 UB base pointers
template <typename T>
__aicore__ inline void K3BatchAxpySingleTap(
    __ubuf__ float* accBase, __ubuf__ T* xBase, int32_t accOff, int32_t xOff,
    int32_t pElems, int32_t prevB, uint32_t wByteStart)
{
    constexpr uint32_t wStepBytes = 9U * static_cast<uint32_t>(sizeof(T));
    uint32_t wByte = wByteStart;
    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < prevB; ++p) {
        const T wVal = *reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(UB_ARENA_BASE + wByte));
        DavAxpyMasked<T>(accBase + p * pElems + accOff, xBase + p * pElems + xOff, wVal);
        wByte += wStepBytes;
    }
}

// Zero-spill helper: issues kh=0 (top) then kh=2 (bot) for a column (xC / xL / xR)
// Uses non-unrolled 2-iter loop so LLVM NEVER hoists 9 UB pointers onto GM stack X30!
template <typename T, bool BARRIER_END = true>
__aicore__ inline void K3BatchAxpyUpDown(
    __ubuf__ float* accBase, __ubuf__ T* xBase, int32_t vW,
    int32_t pElems, int32_t prevB, uint32_t wCurOff, uint32_t topK, uint32_t botK)
{
    constexpr uint32_t elemB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t wStepBytes = 9U * elemB;
    #pragma clang loop unroll(disable)
    for (int32_t ud = 0; ud < 2; ++ud) {
        const int32_t accOff = (ud == 0) ? vW : 0;
        const int32_t xOff = (ud == 0) ? 0 : vW;
        uint32_t wByte = wCurOff + ((ud == 0) ? topK : botK) * elemB;
        #pragma clang loop unroll(disable)
        for (int32_t p = 0; p < prevB; ++p) {
            const T wVal = *reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(UB_ARENA_BASE + wByte));
            DavAxpyMasked<T>(accBase + p * pElems + accOff, xBase + p * pElems + xOff, wVal);
            wByte += wStepBytes;
        }
        if (BARRIER_END || ud == 0) {
            pipe_barrier(PIPE_V);
        }
    }
}

template <typename T>
__aicore__ inline void IssueK3ContigIn(__gm__ T* xGM, const K3TileMeta& m, uint32_t slot, uint32_t xSlotOff, int32_t H, int32_t W)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    const int64_t gmOff = (m.nc * H + m.ihBeg) * W;
    const uint32_t nBytes = static_cast<uint32_t>(m.curHIn * W * elemBytes);
    __ubuf__ T* const dstX = UbPtr<T>(xSlotOff + 32U);
    if (((nBytes & 31U) == 0U) && (((gmOff * elemBytes) & 31) == 0)) {
        DavGmToUb<T>(dstX, xGM + gmOff, 1U, static_cast<uint16_t>(nBytes >> 5), 0U, 0U);
    } else {
        DavGmToUbPad<T>(dstX, xGM + gmOff, 1U, nBytes, 0, 0, 0U, 0U);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

template <typename T>
__aicore__ inline void IssueK3BatchIn(__gm__ T* xGM, int64_t nc, int32_t curB, int32_t planeElems, uint32_t slot, uint32_t xSlotOff)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    const int64_t gmOff = nc * static_cast<int64_t>(planeElems);
    const uint32_t nBytes = static_cast<uint32_t>(curB * planeElems * elemBytes);
    DavGmToUb<T>(UbPtr<T>(xSlotOff + 32U), xGM + gmOff, 1U, static_cast<uint16_t>(nBytes >> 5), 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

// =============================================================================
// Ultra-Fast Zero-Spill Batched Full-Plane K3S1 Contig Engine (VREDUCEV2 + Bank-Free VAND)
//   Dedicated schMode 72..75 (algoMode 18U):
//   - General 3-bank 64 KiB UB sub-bank separation (x0/x1 in 64K#0, y0/y1 in 64K#1, xShift in 64K#2)
//   - Zero-512B-conflict FP32 tmp accumulator (when (W*4)%512==256) or +256B y phase (when (W*4)%512!=256)
//   - True 2-half / 2-plane zero-RAW interleaved VAXPY (eliminates arithmetic PIPE_V BAR stalls!)
//   - Early x0 DMA overlapped with mask/cfg init + ZERO GM stack spills!
// =============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1BatchVredEntry(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr, GM_ADDR tilingAddr)
{
    using MaskT = typename AscendC::Std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    // Save GM pointers to UB [0x040..0x060) immediately -> ZERO GM stack spills!
    {
        __ubuf__ uint64_t* const gmSave = UbPtr64();
        gmSave[0] = reinterpret_cast<uint64_t>(xAddr);
        gmSave[1] = reinterpret_cast<uint64_t>(wAddr);
        gmSave[2] = reinterpret_cast<uint64_t>(bAddr);
        gmSave[3] = reinterpret_cast<uint64_t>(yAddr);
    }

    __ubuf__ DepthwiseConv2DTilingData* const td =
        reinterpret_cast<__ubuf__ DepthwiseConv2DTilingData*>(static_cast<uintptr_t>(0U));
    copy_gm_to_ubuf(td, reinterpret_cast<__gm__ uint8_t*>(tilingAddr), 0, 1,
                    static_cast<uint16_t>((sizeof(DepthwiseConv2DTilingData) + 31U) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    if (td->N == 0U || td->C == 0U || td->H == 0U || td->W == 0U) return;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(td->usedCores)) return;
    const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
    const int64_t formerNum = static_cast<int64_t>(td->formerCores);
    int64_t remTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (remTasks <= 0) return;
    int64_t nextNc = (blockIdx < formerNum)
        ? (blockIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    {
        __ubuf__ uint32_t* const cfgW = UbCfgPtr();
        const int32_t C = td->C;
        const int32_t H = td->H;
        const int32_t W = td->W;
        const int32_t wbBatchMax = td->guardTail;
        const int32_t batchB = td->cTile;
        const uint32_t bufNum = (td->bufNum == 1U) ? 1U : 2U;
        const uint32_t usableUb = td->ubFactor;
        const int32_t planeElems = H * W;
        const uint32_t totElems = static_cast<uint32_t>(batchB * planeElems);
        const uint32_t totBytes = totElems * static_cast<uint32_t>(elemBytes);
        const uint32_t xSlotBytes = 32U + totBytes + 32U;
        const uint32_t maskBytes = ((totElems + static_cast<uint32_t>(blkElems) + 255U) >> 8) << 5;
        const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * 9 * elemBytes + 31) >> 5) << 5);
        const uint32_t bBytes = HAS_BIAS ? static_cast<uint32_t>(((wbBatchMax * 4 + 31) >> 5) << 5) : 0U;

        cfgW[K3_C] = static_cast<uint32_t>(C);
        cfgW[K3_H] = static_cast<uint32_t>(H);
        cfgW[K3_W] = static_cast<uint32_t>(W);
        cfgW[K3_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
        cfgW[K3_PLANE_ELEMS] = static_cast<uint32_t>(planeElems);
        cfgW[K3_INNER_ELEMS] = static_cast<uint32_t>((H > 1) ? ((H - 1) * W) : 0);
        cfgW[K3_BATCH_B] = static_cast<uint32_t>(batchB);
        cfgW[K3_BUF_NUM] = bufNum;
        cfgW[K3_IN_ROW_BLKS] = maskBytes;
        cfgW[K3_NEED_TMP] = 0U;
        cfgW[K3_TMP_OFF] = 0U;

        bool used3Bank = false;
        if constexpr (sizeof(T) == 4) {
            // General 3-bank 64 KiB UB sub-bank separation (dav-c220 UB = 3 x 64 KiB sub-arrays):
            //   64K#0 [0x00000..0x10000): x0, x1 (@ %512==0x000)
            //   64K#1 [0x10000..0x20000): y0, y1 (@ %512==0x000 if (W*4)%512==256 else %512==0x100)
            //   64K#2 [0x20000..0x30000): xShift (@ %512==0x000) + masks + w/b
            // Works seamlessly even at B=2, bufNum=2, 64x64 FP32 (totBytes=32KiB -> 100% zero 64K conflict on slot0, 97% on slot1)!
            const uint32_t x0DataAbs = 512U;
            const uint32_t x0EndAbs = x0DataAbs + totBytes + 32U;
            const uint32_t x1DataAbs = (bufNum == 2U) ? ((x0EndAbs + 32U + 511U) & ~511U) : x0DataAbs;
            const uint32_t xEndAbs = (bufNum == 2U) ? (x1DataAbs + totBytes + 32U) : x0EndAbs;

            const uint32_t yPhase = (((W * 4) & 511) == 256) ? 0U : 256U;
            const uint32_t yMinAbs = ((xEndAbs + 511U) & ~511U);
            const uint32_t y0Abs = ((yMinAbs < 65536U) ? 65536U : yMinAbs) + yPhase;
            const uint32_t y1Abs = (bufNum == 2U) ? (y0Abs + ((totBytes + 511U) & ~511U)) : y0Abs;
            const uint32_t yEndAbs = (bufNum == 2U) ? (y1Abs + totBytes) : (y0Abs + totBytes);

            const uint32_t xShiftMinAbs = (yEndAbs + 511U) & ~511U;
            const uint32_t xShiftAbs = (xShiftMinAbs < 131072U) ? 131072U : xShiftMinAbs;
            const uint32_t tailEndAbs = xShiftAbs + totBytes + 32U + 2U * maskBytes + 64U + wBytes + bBytes;

            if (tailEndAbs >= UB_ARENA_BASE && (tailEndAbs - UB_ARENA_BASE) <= usableUb) {
                cfgW[K3_X0_OFF] = x0DataAbs - 32U - UB_ARENA_BASE;
                cfgW[K3_X1_OFF] = x1DataAbs - 32U - UB_ARENA_BASE;
                cfgW[K3_Y0_OFF] = y0Abs - UB_ARENA_BASE;
                cfgW[K3_Y1_OFF] = y1Abs - UB_ARENA_BASE;
                cfgW[K3_ACC_OFF] = cfgW[K3_Y0_OFF];
                cfgW[K3_XSHIFT_OFF] = xShiftAbs - UB_ARENA_BASE;
                uint32_t off = (xShiftAbs - UB_ARENA_BASE) + totBytes + 32U;
                cfgW[K3_MASKL_OFF] = off;
                off += maskBytes;
                cfgW[K3_MASKR_OFF] = off;
                off += maskBytes;
                cfgW[K3_ANDL_OFF] = off;
                off += 32U;
                cfgW[K3_ANDR_OFF] = off;
                off += 32U;
                cfgW[K3_W_OFF] = off;
                off += wBytes;
                cfgW[K3_B_OFF] = off;
                used3Bank = true;
            }
        }

        if (!used3Bank) {
            auto align256Stagger = [](uint32_t offIn, uint32_t mod2048) -> uint32_t {
                uint32_t absA = (UB_ARENA_BASE + offIn + 255U) & ~255U;
                while ((absA & 2047U) != mod2048) absA += 256U;
                return absA - UB_ARENA_BASE;
            };
            // Disjoint 256B-aligned UB bank offsets across all 3 vertical taps (+0/+256B) mod 2048:
            //   xData % 2048 == 0x000, xShift % 2048 == 0x200, yBuf0 % 2048 == 0x400, yBuf1 % 2048 == 0x600!
            uint32_t off = align256Stagger(32U, 0U) - 32U;
            cfgW[K3_X0_OFF] = off;
            off += xSlotBytes;
            if (bufNum == 2U) {
                off = align256Stagger(off + 32U, 0U) - 32U;
                cfgW[K3_X1_OFF] = off;
                off += xSlotBytes;
            } else {
                cfgW[K3_X1_OFF] = cfgW[K3_X0_OFF];
            }
            off = align256Stagger(off, 512U);
            cfgW[K3_XSHIFT_OFF] = off;
            off += totBytes + 32U;
            off = align256Stagger(off, 1024U);
            cfgW[K3_Y0_OFF] = off;
            off += totBytes;
            if (bufNum == 2U) {
                off = align256Stagger(off, 1536U);
                cfgW[K3_Y1_OFF] = off;
                off += totBytes;
            } else {
                cfgW[K3_Y1_OFF] = cfgW[K3_Y0_OFF];
            }
            cfgW[K3_ACC_OFF] = off;
            if constexpr (sizeof(T) == 2) off += totElems * 4U;
            cfgW[K3_MASKL_OFF] = off;
            off += maskBytes;
            cfgW[K3_MASKR_OFF] = off;
            off += maskBytes;
            cfgW[K3_ANDL_OFF] = off;
            off += 32U;
            cfgW[K3_ANDR_OFF] = off;
            off += 32U;
            cfgW[K3_W_OFF] = off;
            off += wBytes;
            cfgW[K3_B_OFF] = off;
        }
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();
    __ubuf__ volatile uint64_t* const gmU = UbPtr64V();

    // 1. Preload first w/b batch + first x0 mega-tile IMMEDIATELY so DMA overlaps mask init!
    int32_t curC = static_cast<int32_t>(nextNc % static_cast<int32_t>(cfg[K3_C]));
    int32_t cachedCStart = -1, cachedCEnd = -1;
    DavIssueWBAligned<T, HAS_BIAS>(
        UbPtr<T>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[1])),
        UbPtr<float>(cfg[K3_B_OFF]), reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(gmU[2])),
        curC, static_cast<int32_t>(cfg[K3_C]), static_cast<int32_t>(cfg[K3_WB_MAX]),
        static_cast<int32_t>(remTasks), 9, cachedCStart, cachedCEnd);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    bool wbWaitPending = true;

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (cfg[K3_BUF_NUM] == 2U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }

    int32_t prevB = static_cast<int32_t>(cfg[K3_BATCH_B]);
    if (remTasks < prevB) prevB = static_cast<int32_t>(remTasks);
    if (static_cast<int32_t>(cfg[K3_C]) - curC < prevB) prevB = static_cast<int32_t>(cfg[K3_C]) - curC;
    int64_t prevNc = nextNc;
    int32_t prevC = curC;
    IssueK3BatchIn<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[0])),
                      prevNc, prevB, static_cast<int32_t>(cfg[K3_PLANE_ELEMS]), 0U, cfg[K3_X0_OFF]);
    nextNc += prevB;
    remTasks -= prevB;
    curC += prevB;
    if (curC >= static_cast<int32_t>(cfg[K3_C])) curC -= static_cast<int32_t>(cfg[K3_C]);
    uint32_t prevSlot = 0U;

    // 2. Overlap leading-zero + maskL/maskR + 64B andMaskL/R init WITH w/b + x0 DMA!
    DavDupCount<T>(UbPtr<T>(cfg[K3_X0_OFF]), static_cast<T>(0), blkElems);
    if (cfg[K3_BUF_NUM] == 2U) {
        DavDupCount<T>(UbPtr<T>(cfg[K3_X1_OFF]), static_cast<T>(0), blkElems);
    }
    {
        const int32_t maskWords = static_cast<int32_t>(cfg[K3_IN_ROW_BLKS] / sizeof(MaskT));
        if constexpr (sizeof(T) == 2) {
            DavDupCount<uint16_t>(UbPtr<uint16_t>(cfg[K3_MASKL_OFF]), static_cast<uint16_t>(0xFFFFU), maskWords);
            DavDupCount<uint16_t>(UbPtr<uint16_t>(cfg[K3_MASKR_OFF]), static_cast<uint16_t>(0xFFFFU), maskWords);
        } else {
            DavDupCount<uint32_t>(UbPtr<uint32_t>(cfg[K3_MASKL_OFF]), 0xFFFFFFFFU, maskWords);
            DavDupCount<uint32_t>(UbPtr<uint32_t>(cfg[K3_MASKR_OFF]), 0xFFFFFFFFU, maskWords);
        }
        // Single 64B dup seeds BOTH 32B andMaskL and 32B andMaskR!
        DavDupCount<uint16_t>(UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), static_cast<uint16_t>(0xFFFFU), 32);
    }

    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if constexpr (sizeof(T) == 2) {
        UbPtr<uint16_t>(cfg[K3_MASKL_OFF])[0] = static_cast<uint16_t>(0x8000U);
        UbPtr<uint16_t>(cfg[K3_MASKR_OFF])[0] = static_cast<uint16_t>(0xFFFEU);
        UbPtr<uint16_t>(cfg[K3_ANDL_OFF])[0] = 0U;
        UbPtr<uint16_t>(cfg[K3_ANDR_OFF])[15] = 0U;
    } else {
        UbPtr<uint32_t>(cfg[K3_MASKL_OFF])[0] = 0xFFFFFF80U;
        UbPtr<uint32_t>(cfg[K3_MASKR_OFF])[0] = 0xFFFFFFFEU;
        UbPtr<uint32_t>(cfg[K3_ANDL_OFF])[0] = 0U;
        UbPtr<uint32_t>(cfg[K3_ANDR_OFF])[7] = 0U;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    // 3. Unified ultra-low-register pipelined mega-tile loop (ZERO GM stack spills!)
    while (true) {
        int32_t nextTileB = 0;
        if (cfg[K3_BUF_NUM] == 2U && remTasks > 0) {
            const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
            int32_t nb = static_cast<int32_t>(cfg[K3_BATCH_B]);
            if (remTasks < nb) nb = static_cast<int32_t>(remTasks);
            if (vC - curC < nb) nb = vC - curC;
            const uint32_t nSlot = prevSlot ^ 1U;
            IssueK3BatchIn<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[0])),
                              nextNc, nb, static_cast<int32_t>(cfg[K3_PLANE_ELEMS]),
                              nSlot, (nSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF]);
            gmU[4] = static_cast<uint64_t>(nextNc);
            gmU[5] = static_cast<uint64_t>(static_cast<uint32_t>(curC));
            nextNc += nb;
            remTasks -= nb;
            curC += nb;
            if (curC >= vC) curC -= vC;
            nextTileB = nb;
        }

        if (wbWaitPending) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wbWaitPending = false;
        }
        if (prevC < cachedCStart || prevC + prevB > cachedCEnd) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            DavIssueWBAligned<T, HAS_BIAS>(
                UbPtr<T>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[1])),
                UbPtr<float>(cfg[K3_B_OFF]), reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(gmU[2])),
                prevC, static_cast<int32_t>(cfg[K3_C]), static_cast<int32_t>(cfg[K3_WB_MAX]),
                static_cast<int32_t>(remTasks) + prevB, 9, cachedCStart, cachedCEnd);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }

        {
            const int32_t cRel = prevC - cachedCStart;
            const uint32_t wCurOff = cfg[K3_W_OFF] + static_cast<uint32_t>(cRel * 9 * elemBytes);
            cfg[K3_W_CUR] = wCurOff;
            if constexpr (HAS_BIAS) {
                cfg[K3_B_CUR] = cfg[K3_B_OFF] + static_cast<uint32_t>(cRel * 4);
            }

            const int32_t vH = static_cast<int32_t>(cfg[K3_H]);
            const int32_t vW = static_cast<int32_t>(cfg[K3_W]);
            const int32_t pElems = static_cast<int32_t>(cfg[K3_PLANE_ELEMS]);
            const int32_t iElems = static_cast<int32_t>(cfg[K3_INNER_ELEMS]);
            const uint32_t xSOff = (prevSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF];
            __ubuf__ T* const xData = UbPtr<T>(xSOff + 32U);
            __ubuf__ T* const xShift = UbPtr<T>(cfg[K3_XSHIFT_OFF]);
            __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[K3_Y0_OFF] : cfg[K3_Y1_OFF]);
            __ubuf__ float* const accBase = (sizeof(T) == 2)
                ? UbPtr<float>(cfg[K3_ACC_OFF])
                : reinterpret_cast<__ubuf__ float*>(yBuf);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const int32_t totE = prevB * pElems;

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            set_mask_count();
            if constexpr (sizeof(T) == 4) {
                __ubuf__ float* const xDataF = reinterpret_cast<__ubuf__ float*>(xData);
                __ubuf__ float* const xShiftF = reinterpret_cast<__ubuf__ float*>(xShift);
                // Zero-spill multi-plane zero-RAW interleaved VAXPY: when prevB>=2 and (prevB-1)*iElems>=1024
                // (>=16 full 64-float repeats between consecutive ops on the same plane), ALL arithmetic PIPE_V BARs vanish!
                const bool noBarMulti = (prevB >= 2) && ((prevB - 1) * iElems >= 1024);
                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                uint32_t wByte = cfg[K3_W_CUR] + 4U * 4U;
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < prevB; ++p) {
                    float wVal = *reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(UB_ARENA_BASE + wByte));
                    vmuls(accBase + p * pElems, xDataF + p * pElems, wVal, 1, 1, 1, 8, 8);
                    wByte += 36U;
                }
                if (!noBarMulti) pipe_barrier(PIPE_V);

                if (iElems > 0) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                    K3BatchAxpySingleTap<float>(accBase, xDataF, vW, 0, pElems, prevB, cfg[K3_W_CUR] + 1U * 4U);
                    if (!noBarMulti) pipe_barrier(PIPE_V);
                    K3BatchAxpySingleTap<float>(accBase, xDataF, 0, vW, pElems, prevB, cfg[K3_W_CUR] + 7U * 4U);
                }

                DavGatherMask<float>(xShiftF, UbPtr<float>(xSOff), UbPtr<void>(cfg[K3_MASKL_OFF]), static_cast<uint32_t>(totE + blkElems));
                pipe_barrier(PIPE_V);
                DavApplyVandBorder32B<float>(xShiftF, prevB * vH, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                K3BatchAxpySingleTap<float>(accBase, xShiftF, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 3U * 4U);
                if (!noBarMulti) pipe_barrier(PIPE_V);
                if (iElems > 0) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                    K3BatchAxpySingleTap<float>(accBase, xShiftF, vW, 0, pElems, prevB, cfg[K3_W_CUR] + 0U * 4U);
                    if (!noBarMulti) pipe_barrier(PIPE_V);
                    K3BatchAxpySingleTap<float>(accBase, xShiftF, 0, vW, pElems, prevB, cfg[K3_W_CUR] + 6U * 4U);
                }
                pipe_barrier(PIPE_V);

                DavGatherMask<float>(xShiftF, xDataF, UbPtr<void>(cfg[K3_MASKR_OFF]), static_cast<uint32_t>(totE + 1));
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE2, ev);
                DavApplyVandBorder32B<float>(xShiftF, prevB * vH, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                K3BatchAxpySingleTap<float>(accBase, xShiftF, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 5U * 4U);
                if (!noBarMulti) pipe_barrier(PIPE_V);
                if (iElems > 0) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                    K3BatchAxpySingleTap<float>(accBase, xShiftF, vW, 0, pElems, prevB, cfg[K3_W_CUR] + 2U * 4U);
                    if (!noBarMulti) pipe_barrier(PIPE_V);
                    K3BatchAxpySingleTap<float>(accBase, xShiftF, 0, vW, pElems, prevB, cfg[K3_W_CUR] + 8U * 4U);
                }
                if constexpr (HAS_BIAS) {
                    if (!noBarMulti) pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                    uint32_t bByte = cfg[K3_B_CUR];
                    #pragma clang loop unroll(disable)
                    for (int32_t p = 0; p < prevB; ++p) {
                        float curB = *reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(UB_ARENA_BASE + bByte));
                        vadds(accBase + p * pElems, accBase + p * pElems, curB, 1, 1, 1, 8, 8);
                        bByte += 4U;
                    }
                }
            } else {
                if constexpr (HAS_BIAS) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                    uint32_t bByte = cfg[K3_B_CUR];
                    #pragma clang loop unroll(disable)
                    for (int32_t p = 0; p < prevB; ++p) {
                        float curB = *reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(UB_ARENA_BASE + bByte));
                        vector_dup(accBase + p * pElems, curB, 1, 1, 1, 8, 0);
                        bByte += 4U;
                    }
                    pipe_barrier(PIPE_V);
                } else {
                    set_vector_mask(0ULL, static_cast<uint64_t>(totE));
                    vector_dup(accBase, 0.0f, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                }
                K3BatchAxpySingleTap<T>(accBase, xData, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 4U * static_cast<uint32_t>(elemBytes));
                pipe_barrier(PIPE_V);

                if (iElems > 0) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                    K3BatchAxpyUpDown<T, false>(accBase, xData, vW, pElems, prevB, cfg[K3_W_CUR], 1U, 7U);
                }

                DavGatherMask<T>(xShift, UbPtr<T>(xSOff), UbPtr<void>(cfg[K3_MASKL_OFF]), static_cast<uint32_t>(totE + blkElems));
                pipe_barrier(PIPE_V);
                DavApplyVandBorder32B<T>(xShift, prevB * vH, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                K3BatchAxpySingleTap<T>(accBase, xShift, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 3U * static_cast<uint32_t>(elemBytes));
                pipe_barrier(PIPE_V);
                if (iElems > 0) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                    K3BatchAxpyUpDown<T>(accBase, xShift, vW, pElems, prevB, cfg[K3_W_CUR], 0U, 6U);
                }

                DavGatherMask<T>(xShift, xData, UbPtr<void>(cfg[K3_MASKR_OFF]), static_cast<uint32_t>(totE + 1));
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE2, ev);
                DavApplyVandBorder32B<T>(xShift, prevB * vH, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                K3BatchAxpySingleTap<T>(accBase, xShift, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 5U * static_cast<uint32_t>(elemBytes));
                pipe_barrier(PIPE_V);
                if (iElems > 0) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                    K3BatchAxpyUpDown<T>(accBase, xShift, vW, pElems, prevB, cfg[K3_W_CUR], 2U, 8U);
                }

                set_vector_mask(0ULL, static_cast<uint64_t>(totE));
                vconv_f322f16r(yBuf, accBase, 1, 1, 1, 4, 8);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const int64_t gmOutOff = prevNc * static_cast<int64_t>(pElems);
            const uint32_t outBytes = static_cast<uint32_t>(totE * elemBytes);
            DavUbToGm<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[3])) + gmOutOff,
                         yBuf, 1U, static_cast<uint16_t>(outBytes >> 5), 0U, 0U);
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (cfg[K3_BUF_NUM] == 1U) {
            if (remTasks <= 0) break;
            const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
            int32_t nb = static_cast<int32_t>(cfg[K3_BATCH_B]);
            if (remTasks < nb) nb = static_cast<int32_t>(remTasks);
            if (vC - curC < nb) nb = vC - curC;
            prevNc = nextNc;
            prevC = curC;
            prevB = nb;
            IssueK3BatchIn<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[0])),
                              prevNc, prevB, static_cast<int32_t>(cfg[K3_PLANE_ELEMS]), 0U, cfg[K3_X0_OFF]);
            nextNc += nb;
            remTasks -= nb;
            curC += nb;
            if (curC >= vC) curC -= vC;
            continue;
        }

        if (nextTileB == 0) break;
        prevNc = static_cast<int64_t>(gmU[4]);
        prevC = static_cast<int32_t>(gmU[5]);
        prevB = nextTileB;
        prevSlot ^= 1U;
    }

    set_mask_norm();
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (cfg[K3_BUF_NUM] == 2U) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
}

// =============================================================================
// Ultra-Fast Zero-Spill 3-Way MTE2 Batched Full-Plane K3S1 Engine (ZERO VREDUCEV2 / VAND!)
//   Dedicated schMode 76..79 (algoMode 19U): ZERO GM stack spills!
// =============================================================================
template <typename T>
__aicore__ inline void IssueK3Batch3Mte(
    __gm__ T* xGM, int64_t nc, int32_t curB, int32_t H, int32_t W,
    int32_t planeElems, uint32_t slot, uint32_t xSlotOff, uint32_t slotPlaneBytes)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t evC = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t evLR = (slot == 0U) ? EVENT_ID4 : EVENT_ID5;
    const int64_t gmOff = nc * static_cast<int64_t>(planeElems);
    const uint32_t totBytes = static_cast<uint32_t>(curB * planeElems * elemBytes);

    wait_flag(PIPE_V, PIPE_MTE2, evC);
    DavGmToUb<T>(UbPtr<T>(xSlotOff), xGM + gmOff, 1U, static_cast<uint16_t>(totBytes >> 5), 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, evC);

    wait_flag(PIPE_V, PIPE_MTE2, evLR);
    const uint16_t rows = static_cast<uint16_t>(curB * H);
    const uint32_t rowCopyBytes = static_cast<uint32_t>((W - 1) * elemBytes);
    DavGmToUbPad<T>(UbPtr<T>(xSlotOff + slotPlaneBytes), xGM + gmOff,
                    rows, rowCopyBytes, 1, 0, static_cast<uint32_t>(elemBytes), 0U);
    DavGmToUbPad<T>(UbPtr<T>(xSlotOff + 2U * slotPlaneBytes), xGM + gmOff + 1,
                    rows, rowCopyBytes, 0, 1, static_cast<uint32_t>(elemBytes), 0U);
    set_flag(PIPE_MTE2, PIPE_V, evLR);
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1Batch3MteEntry(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr, GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));

    {
        __ubuf__ uint64_t* const gmSave = UbPtr64();
        gmSave[0] = reinterpret_cast<uint64_t>(xAddr);
        gmSave[1] = reinterpret_cast<uint64_t>(wAddr);
        gmSave[2] = reinterpret_cast<uint64_t>(bAddr);
        gmSave[3] = reinterpret_cast<uint64_t>(yAddr);
    }

    __ubuf__ DepthwiseConv2DTilingData* const td =
        reinterpret_cast<__ubuf__ DepthwiseConv2DTilingData*>(static_cast<uintptr_t>(0U));
    copy_gm_to_ubuf(td, reinterpret_cast<__gm__ uint8_t*>(tilingAddr), 0, 1,
                    static_cast<uint16_t>((sizeof(DepthwiseConv2DTilingData) + 31U) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    if (td->N == 0U || td->C == 0U || td->H == 0U || td->W == 0U) return;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(td->usedCores)) return;
    const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
    const int64_t formerNum = static_cast<int64_t>(td->formerCores);
    int64_t remTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (remTasks <= 0) return;
    int64_t nextNc = (blockIdx < formerNum)
        ? (blockIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    {
        __ubuf__ uint32_t* const cfgW = UbCfgPtr();
        const int32_t C = td->C;
        const int32_t H = td->H;
        const int32_t W = td->W;
        const int32_t wbBatchMax = td->guardTail;
        const int32_t batchB = td->cTile;
        const uint32_t bufNum = (td->bufNum == 1U) ? 1U : 2U;
        const int32_t planeElems = H * W;
        const uint32_t totElems = static_cast<uint32_t>(batchB * planeElems);
        const uint32_t totBytes = totElems * static_cast<uint32_t>(elemBytes);
        const uint32_t xSlotBytes = 3U * totBytes;

        cfgW[K3_C] = static_cast<uint32_t>(C);
        cfgW[K3_H] = static_cast<uint32_t>(H);
        cfgW[K3_W] = static_cast<uint32_t>(W);
        cfgW[K3_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
        cfgW[K3_PLANE_ELEMS] = static_cast<uint32_t>(planeElems);
        cfgW[K3_INNER_ELEMS] = static_cast<uint32_t>((H > 1) ? ((H - 1) * W) : 0);
        cfgW[K3_BATCH_B] = static_cast<uint32_t>(batchB);
        cfgW[K3_BUF_NUM] = bufNum;
        cfgW[K3_XSHIFT_OFF] = totBytes; // slotPlaneBytes

        uint32_t off = 0U;
        cfgW[K3_X0_OFF] = off;
        off += xSlotBytes;
        cfgW[K3_X1_OFF] = (bufNum == 2U) ? off : 0U;
        if (bufNum == 2U) off += xSlotBytes;
        cfgW[K3_Y0_OFF] = off;
        off += totBytes;
        cfgW[K3_Y1_OFF] = (bufNum == 2U) ? off : cfgW[K3_Y0_OFF];
        if (bufNum == 2U) off += totBytes;
        cfgW[K3_ACC_OFF] = off;
        if constexpr (sizeof(T) == 2) off += totElems * 4U;
        cfgW[K3_W_OFF] = off;
        off += static_cast<uint32_t>(((wbBatchMax * 9 * elemBytes + 31) >> 5) << 5);
        cfgW[K3_B_OFF] = off;
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();
    __ubuf__ volatile uint64_t* const gmU = UbPtr64V();

    int32_t curC = static_cast<int32_t>(nextNc % static_cast<int32_t>(cfg[K3_C]));
    int32_t cachedCStart = -1, cachedCEnd = -1;
    DavIssueWBAligned<T, HAS_BIAS>(
        UbPtr<T>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[1])),
        UbPtr<float>(cfg[K3_B_OFF]), reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(gmU[2])),
        curC, static_cast<int32_t>(cfg[K3_C]), static_cast<int32_t>(cfg[K3_WB_MAX]),
        static_cast<int32_t>(remTasks), 9, cachedCStart, cachedCEnd);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    bool wbWaitPending = true;

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (cfg[K3_BUF_NUM] == 2U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }

    int32_t prevB = static_cast<int32_t>(cfg[K3_BATCH_B]);
    if (remTasks < prevB) prevB = static_cast<int32_t>(remTasks);
    if (static_cast<int32_t>(cfg[K3_C]) - curC < prevB) prevB = static_cast<int32_t>(cfg[K3_C]) - curC;
    int64_t prevNc = nextNc;
    int32_t prevC = curC;
    IssueK3Batch3Mte<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[0])),
                        prevNc, prevB, static_cast<int32_t>(cfg[K3_H]), static_cast<int32_t>(cfg[K3_W]),
                        static_cast<int32_t>(cfg[K3_PLANE_ELEMS]), 0U, cfg[K3_X0_OFF], cfg[K3_XSHIFT_OFF]);
    nextNc += prevB;
    remTasks -= prevB;
    curC += prevB;
    if (curC >= static_cast<int32_t>(cfg[K3_C])) curC -= static_cast<int32_t>(cfg[K3_C]);
    uint32_t prevSlot = 0U;

    while (true) {
        int32_t nextTileB = 0;
        if (cfg[K3_BUF_NUM] == 2U && remTasks > 0) {
            const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
            int32_t nb = static_cast<int32_t>(cfg[K3_BATCH_B]);
            if (remTasks < nb) nb = static_cast<int32_t>(remTasks);
            if (vC - curC < nb) nb = vC - curC;
            const uint32_t nSlot = prevSlot ^ 1U;
            IssueK3Batch3Mte<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[0])),
                                nextNc, nb, static_cast<int32_t>(cfg[K3_H]), static_cast<int32_t>(cfg[K3_W]),
                                static_cast<int32_t>(cfg[K3_PLANE_ELEMS]), nSlot,
                                (nSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF], cfg[K3_XSHIFT_OFF]);
            gmU[4] = static_cast<uint64_t>(nextNc);
            gmU[5] = static_cast<uint64_t>(static_cast<uint32_t>(curC));
            nextNc += nb;
            remTasks -= nb;
            curC += nb;
            if (curC >= vC) curC -= vC;
            nextTileB = nb;
        }

        if (wbWaitPending) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wbWaitPending = false;
        }
        if (prevC < cachedCStart || prevC + prevB > cachedCEnd) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            DavIssueWBAligned<T, HAS_BIAS>(
                UbPtr<T>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[1])),
                UbPtr<float>(cfg[K3_B_OFF]), reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(gmU[2])),
                prevC, static_cast<int32_t>(cfg[K3_C]), static_cast<int32_t>(cfg[K3_WB_MAX]),
                static_cast<int32_t>(remTasks) + prevB, 9, cachedCStart, cachedCEnd);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }

        {
            const int32_t cRel = prevC - cachedCStart;
            cfg[K3_W_CUR] = cfg[K3_W_OFF] + static_cast<uint32_t>(cRel * 9 * elemBytes);
            if constexpr (HAS_BIAS) {
                cfg[K3_B_CUR] = cfg[K3_B_OFF] + static_cast<uint32_t>(cRel * 4);
            }

            const int32_t vW = static_cast<int32_t>(cfg[K3_W]);
            const int32_t pElems = static_cast<int32_t>(cfg[K3_PLANE_ELEMS]);
            const int32_t iElems = static_cast<int32_t>(cfg[K3_INNER_ELEMS]);
            const uint32_t xSOff = (prevSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF];
            const uint32_t sPBytes = cfg[K3_XSHIFT_OFF];
            __ubuf__ T* const xC = UbPtr<T>(xSOff);
            __ubuf__ T* const xL = UbPtr<T>(xSOff + sPBytes);
            __ubuf__ T* const xR = UbPtr<T>(xSOff + 2U * sPBytes);
            __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[K3_Y0_OFF] : cfg[K3_Y1_OFF]);
            __ubuf__ float* const accBase = (sizeof(T) == 2)
                ? UbPtr<float>(cfg[K3_ACC_OFF])
                : reinterpret_cast<__ubuf__ float*>(yBuf);
            const event_t evC = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t evLR = (prevSlot == 0U) ? EVENT_ID4 : EVENT_ID5;
            const int32_t totE = prevB * pElems;

            wait_flag(PIPE_MTE2, PIPE_V, evC);
            wait_flag(PIPE_MTE3, PIPE_V, evC);

            set_mask_count();
            if constexpr (sizeof(T) == 4) {
                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                uint32_t wByte = cfg[K3_W_CUR] + 4U * 4U;
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < prevB; ++p) {
                    float wVal = *reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(UB_ARENA_BASE + wByte));
                    vmuls(accBase + p * pElems, xC + p * pElems, wVal, 1, 1, 1, 8, 8);
                    wByte += 36U;
                }
                pipe_barrier(PIPE_V);
            } else {
                if constexpr (HAS_BIAS) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                    uint32_t bByte = cfg[K3_B_CUR];
                    #pragma clang loop unroll(disable)
                    for (int32_t p = 0; p < prevB; ++p) {
                        float curB = *reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(UB_ARENA_BASE + bByte));
                        vector_dup(accBase + p * pElems, curB, 1, 1, 1, 8, 0);
                        bByte += 4U;
                    }
                    pipe_barrier(PIPE_V);
                } else {
                    set_vector_mask(0ULL, static_cast<uint64_t>(totE));
                    vector_dup(accBase, 0.0f, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                }
                K3BatchAxpySingleTap<T>(accBase, xC, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 4U * static_cast<uint32_t>(elemBytes));
                pipe_barrier(PIPE_V);
            }

            if (iElems > 0) {
                set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                K3BatchAxpyUpDown<T>(accBase, xC, vW, pElems, prevB, cfg[K3_W_CUR], 1U, 7U);
            }
            set_flag(PIPE_V, PIPE_MTE2, evC);

            wait_flag(PIPE_MTE2, PIPE_V, evLR);

            if (iElems > 0) {
                K3BatchAxpyUpDown<T>(accBase, xL, vW, pElems, prevB, cfg[K3_W_CUR], 0U, 6U);
                K3BatchAxpyUpDown<T>(accBase, xR, vW, pElems, prevB, cfg[K3_W_CUR], 2U, 8U);
            }
            set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
            K3BatchAxpySingleTap<T>(accBase, xL, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 3U * static_cast<uint32_t>(elemBytes));
            pipe_barrier(PIPE_V);
            K3BatchAxpySingleTap<T>(accBase, xR, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 5U * static_cast<uint32_t>(elemBytes));
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, evLR);

            if constexpr (sizeof(T) == 2) {
                set_vector_mask(0ULL, static_cast<uint64_t>(totE));
                vconv_f322f16r(yBuf, accBase, 1, 1, 1, 4, 8);
            } else {
                if constexpr (HAS_BIAS) {
                    uint32_t bByte = cfg[K3_B_CUR];
                    #pragma clang loop unroll(disable)
                    for (int32_t p = 0; p < prevB; ++p) {
                        float curB = *reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(UB_ARENA_BASE + bByte));
                        vadds(accBase + p * pElems, accBase + p * pElems, curB, 1, 1, 1, 8, 8);
                        bByte += 4U;
                    }
                }
            }
            set_flag(PIPE_V, PIPE_MTE3, evC);

            wait_flag(PIPE_V, PIPE_MTE3, evC);
            const int64_t gmOutOff = prevNc * static_cast<int64_t>(pElems);
            const uint32_t outBytes = static_cast<uint32_t>(totE * elemBytes);
            DavUbToGm<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[3])) + gmOutOff,
                         yBuf, 1U, static_cast<uint16_t>(outBytes >> 5), 0U, 0U);
            set_flag(PIPE_MTE3, PIPE_V, evC);
        }

        if (cfg[K3_BUF_NUM] == 1U) {
            if (remTasks <= 0) break;
            const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
            int32_t nb = static_cast<int32_t>(cfg[K3_BATCH_B]);
            if (remTasks < nb) nb = static_cast<int32_t>(remTasks);
            if (vC - curC < nb) nb = vC - curC;
            prevNc = nextNc;
            prevC = curC;
            prevB = nb;
            IssueK3Batch3Mte<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[0])),
                                prevNc, prevB, static_cast<int32_t>(cfg[K3_H]), static_cast<int32_t>(cfg[K3_W]),
                                static_cast<int32_t>(cfg[K3_PLANE_ELEMS]), 0U, cfg[K3_X0_OFF], cfg[K3_XSHIFT_OFF]);
            nextNc += nb;
            remTasks -= nb;
            curC += nb;
            if (curC >= vC) curC -= vC;
            continue;
        }

        if (nextTileB == 0) break;
        prevNc = static_cast<int64_t>(gmU[4]);
        prevC = static_cast<int32_t>(gmU[5]);
        prevB = nextTileB;
        prevSlot ^= 1U;
    }

    set_mask_norm();
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (cfg[K3_BUF_NUM] == 2U) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1ContigPartial(
    __gm__ T* xGM, __gm__ T* wGM, __gm__ float* bGM, __gm__ T* yGM,
    int32_t C, int32_t H, int32_t W, int32_t hBlocksPerPlane, int32_t hTile,
    int32_t hInTileMax, int32_t wbBatchMax, int64_t taskStart, int64_t myTasks)
{
    using MaskT = typename AscendC::Std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    // Persist 64-bit GM pointers & task bounds in UB [0x040..0x0C0) -> ZERO GM stack X30 spills!
    {
        __ubuf__ uint64_t* const gmSave = UbPtr64();
        gmSave[0] = reinterpret_cast<uint64_t>(xGM);
        gmSave[1] = reinterpret_cast<uint64_t>(wGM);
        gmSave[2] = reinterpret_cast<uint64_t>(bGM);
        gmSave[3] = reinterpret_cast<uint64_t>(yGM);
        gmSave[4] = static_cast<uint64_t>(taskStart);
        gmSave[5] = static_cast<uint64_t>(myTasks);
    }

    const bool rowAligned32 = (((W * elemBytes) & 31) == 0);
    const bool needTmpForOddRow = (sizeof(T) == 2) && ((W & 15) != 0);

    const uint32_t xDataElems = static_cast<uint32_t>(hInTileMax * W);
    const uint32_t xDataBytes = ((xDataElems * static_cast<uint32_t>(elemBytes) + 31U) >> 5) << 5;
    const uint32_t xSlotBytes = 32U + xDataBytes + 32U;
    const uint32_t xShiftBytes = xDataBytes + 32U;
    const uint32_t ySlotElems = static_cast<uint32_t>(hTile * W);
    const uint32_t ySlotBytes = ((ySlotElems * static_cast<uint32_t>(elemBytes) + 31U) >> 5) << 5;
    const uint32_t accBytes = (sizeof(T) == 2) ? (ySlotElems * 4U) : 0U;
    const uint32_t tmpBytes = needTmpForOddRow ? (xDataElems * 4U) : 0U;
    const uint32_t maskBytes = ((xDataElems + static_cast<uint32_t>(blkElems) + 255U) >> 8) << 5;
    const uint32_t vandBytes = rowAligned32 ? 32U : DavVandMaskBytes(W, elemBytes);
    const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * 9 * elemBytes + 31) >> 5) << 5);

    uint32_t x0Off = 0U;
    uint32_t x1Off = xSlotBytes;
    uint32_t xShiftOff = 2U * xSlotBytes;
    uint32_t y0Off = xShiftOff + xShiftBytes;
    uint32_t y1Off = y0Off + ySlotBytes;
    uint32_t accOff = y1Off + ySlotBytes;
    uint32_t tmpOff = accOff + accBytes;
    uint32_t maskLOff = tmpOff + tmpBytes;
    uint32_t maskROff = maskLOff + maskBytes;
    uint32_t andLOff = maskROff + maskBytes;
    uint32_t andROff = andLOff + vandBytes;
    uint32_t wOff = andROff + vandBytes;
    uint32_t bOff = wOff + wBytes;

    // FP32 bank-phase staggering: place x0/x1, y0/y1, xShift cleanly across UB banks (kills 512B & 64K conflicts!)
    if constexpr (sizeof(T) == 4) {
        const uint32_t x0DataAbs = 512U;
        const uint32_t x0EndAbs = x0DataAbs + xDataBytes + 32U;
        const uint32_t x1DataAbs = (x0EndAbs + 32U + 511U) & ~511U;
        const uint32_t x1EndAbs = x1DataAbs + xDataBytes + 32U;
        const uint32_t yPhase = (((W * 4) & 511) == 256) ? 0U : 256U;
        const uint32_t y0Abs = ((x1EndAbs + 511U) & ~511U) + yPhase;
        const uint32_t y1Abs = y0Abs + ((ySlotBytes + 511U) & ~511U);
        const uint32_t y1EndAbs = y1Abs + ySlotBytes;
        const uint32_t xShiftAbs = (y1EndAbs + 511U) & ~511U;
        // Prefer 3-bank 64K separation when it fits within usableUb!
        const uint32_t y0Abs3 = (x1EndAbs <= 65536U) ? (65536U + yPhase) : y0Abs;
        const uint32_t y1Abs3 = y0Abs3 + ((ySlotBytes + 511U) & ~511U);
        const uint32_t y1End3 = y1Abs3 + ySlotBytes;
        const uint32_t xShiftAbs3 = (y1End3 <= 131072U) ? 131072U : ((y1End3 + 511U) & ~511U);
        const uint32_t tailBytes = xShiftBytes + 2U * maskBytes + 2U * vandBytes + wBytes +
                                   (HAS_BIAS ? static_cast<uint32_t>(((wbBatchMax * 4 + 31) >> 5) << 5) : 0U);
        // Check against standard 192 KiB usableUb (192512 B); tiling guarantees +2048B slack for staggered layout.
        const uint32_t ubLimAbs = 192512U + UB_ARENA_BASE;
        if (xShiftAbs3 + tailBytes <= ubLimAbs) {
            x0Off = x0DataAbs - 32U - UB_ARENA_BASE;
            x1Off = x1DataAbs - 32U - UB_ARENA_BASE;
            y0Off = y0Abs3 - UB_ARENA_BASE;
            y1Off = y1Abs3 - UB_ARENA_BASE;
            xShiftOff = xShiftAbs3 - UB_ARENA_BASE;
            accOff = y0Off;
            tmpOff = y0Off;
            maskLOff = xShiftOff + xShiftBytes;
            maskROff = maskLOff + maskBytes;
            andLOff = maskROff + maskBytes;
            andROff = andLOff + vandBytes;
            wOff = andROff + vandBytes;
            bOff = wOff + wBytes;
        } else if (xShiftAbs + tailBytes <= ubLimAbs) {
            x0Off = x0DataAbs - 32U - UB_ARENA_BASE;
            x1Off = x1DataAbs - 32U - UB_ARENA_BASE;
            y0Off = y0Abs - UB_ARENA_BASE;
            y1Off = y1Abs - UB_ARENA_BASE;
            xShiftOff = xShiftAbs - UB_ARENA_BASE;
            accOff = y0Off;
            tmpOff = y0Off;
            maskLOff = xShiftOff + xShiftBytes;
            maskROff = maskLOff + maskBytes;
            andLOff = maskROff + maskBytes;
            andROff = andLOff + vandBytes;
            wOff = andROff + vandBytes;
            bOff = wOff + wBytes;
        }
    }

    const int32_t baseH = H / hBlocksPerPlane;
    const int32_t remH = H % hBlocksPerPlane;

    {
        __ubuf__ uint32_t* const cfgW = UbCfgPtr();
        cfgW[K3_C] = static_cast<uint32_t>(C);
        cfgW[K3_H] = static_cast<uint32_t>(H);
        cfgW[K3_W] = static_cast<uint32_t>(W);
        cfgW[K3_HBLOCKS] = static_cast<uint32_t>(hBlocksPerPlane);
        cfgW[K3_HTILE] = static_cast<uint32_t>(hTile);
        cfgW[K3_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
        cfgW[K3_BASE_H] = static_cast<uint32_t>(baseH);
        cfgW[K3_REM_H] = static_cast<uint32_t>(remH);
        cfgW[K3_NEED_TMP] = needTmpForOddRow ? 1U : 0U;
        cfgW[K3_X0_OFF] = x0Off;
        cfgW[K3_X1_OFF] = x1Off;
        cfgW[K3_XSHIFT_OFF] = xShiftOff;
        cfgW[K3_Y0_OFF] = y0Off;
        cfgW[K3_Y1_OFF] = y1Off;
        cfgW[K3_ACC_OFF] = accOff;
        cfgW[K3_TMP_OFF] = tmpOff;
        cfgW[K3_MASKL_OFF] = maskLOff;
        cfgW[K3_MASKR_OFF] = maskROff;
        cfgW[K3_ANDL_OFF] = andLOff;
        cfgW[K3_ANDR_OFF] = andROff;
        cfgW[K3_W_OFF] = wOff;
        cfgW[K3_B_OFF] = bOff;
        cfgW[K3_BUF_NUM] = rowAligned32 ? 1U : 0U;
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();
    __ubuf__ volatile uint64_t* const gmU = UbPtr64V();

    int64_t curT = 0;
    int64_t curNc = taskStart / hBlocksPerPlane;
    int32_t curHb = static_cast<int32_t>(taskStart % hBlocksPerPlane);
    int32_t curC = static_cast<int32_t>(curNc % C);
    int32_t curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
    int32_t curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);

    int32_t cachedCStart = -1, cachedCEnd = -1;
    {
        const int32_t remPlanes = static_cast<int32_t>((myTasks + hBlocksPerPlane - 1) / hBlocksPerPlane) + 1;
        DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(wOff), wGM, UbPtr<float>(bOff), bGM,
            curC, C, wbBatchMax, remPlanes, 9, cachedCStart, cachedCEnd);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }
    bool wbWaitPending = true;

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    // Store prevTile in gmU[6..9] and nextTile in gmU[10..13] so loop body has ~12 live regs (ZERO X30 spills!)
    // Packing: [0]=nc, [1]=(uint64_t(c)<<32)|uint32_t(oh0), [2]=(uint64_t(curH)<<32)|uint32_t(ihBeg), [3]=curHIn
    {
        K3TileMeta t0;
        t0.nc = curNc;
        t0.c = curC;
        t0.oh0 = curOh;
        t0.curH = (curOh + hTile <= curOhEnd) ? hTile : (curOhEnd - curOh);
        t0.ihBeg = (t0.oh0 > 0) ? (t0.oh0 - 1) : 0;
        const int32_t ihEnd = (t0.oh0 + t0.curH + 1 < H) ? (t0.oh0 + t0.curH + 1) : H;
        t0.curHIn = ihEnd - t0.ihBeg;
        IssueK3ContigIn<T>(xGM, t0, 0U, x0Off, H, W);
        gmU[6] = static_cast<uint64_t>(t0.nc);
        gmU[7] = (static_cast<uint64_t>(static_cast<uint32_t>(t0.c)) << 32) | static_cast<uint32_t>(t0.oh0);
        gmU[8] = (static_cast<uint64_t>(static_cast<uint32_t>(t0.curH)) << 32) | static_cast<uint32_t>(t0.ihBeg);
        gmU[9] = static_cast<uint64_t>(static_cast<uint32_t>(t0.curHIn));
    }
    uint32_t prevSlot = 0U;

    curOh += hTile;
    bool hasNext = true;
    if (curOh >= curOhEnd) {
        ++curT;
        if (curT < myTasks) {
            const int64_t tidx = taskStart + curT;
            curNc = tidx / hBlocksPerPlane;
            curHb = static_cast<int32_t>(tidx % hBlocksPerPlane);
            curC = static_cast<int32_t>(curNc % C);
            curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
            curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);
        } else {
            hasNext = false;
        }
    }

    DavDupCount<T>(UbPtr<T>(x0Off), static_cast<T>(0), blkElems);
    DavDupCount<T>(UbPtr<T>(x1Off), static_cast<T>(0), blkElems);
    const int32_t maskWords = static_cast<int32_t>(maskBytes / sizeof(MaskT));
    if constexpr (sizeof(T) == 2) {
        DavDupCount<uint16_t>(UbPtr<uint16_t>(maskLOff), static_cast<uint16_t>(0xFFFFU), maskWords);
        DavDupCount<uint16_t>(UbPtr<uint16_t>(maskROff), static_cast<uint16_t>(0xFFFFU), maskWords);
    } else {
        DavDupCount<uint32_t>(UbPtr<uint32_t>(maskLOff), 0xFFFFFFFFU, maskWords);
        DavDupCount<uint32_t>(UbPtr<uint32_t>(maskROff), 0xFFFFFFFFU, maskWords);
    }
    if (rowAligned32) {
        // Single 64B dup seeds BOTH 32B andL and 32B andR!
        DavDupCount<uint16_t>(UbPtr<uint16_t>(andLOff), static_cast<uint16_t>(0xFFFFU), 32);
    } else {
        const int32_t vandU16 = static_cast<int32_t>(vandBytes >> 1);
        DavDupCount<uint16_t>(UbPtr<uint16_t>(andLOff), static_cast<uint16_t>(0xFFFFU), vandU16);
        DavDupCount<uint16_t>(UbPtr<uint16_t>(andROff), static_cast<uint16_t>(0xFFFFU), vandU16);
    }

    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if constexpr (sizeof(T) == 2) {
        UbPtr<uint16_t>(maskLOff)[0] = static_cast<uint16_t>(0x8000U);
        UbPtr<uint16_t>(maskROff)[0] = static_cast<uint16_t>(0xFFFEU);
    } else {
        UbPtr<uint32_t>(maskLOff)[0] = 0xFFFFFF80U;
        UbPtr<uint32_t>(maskROff)[0] = 0xFFFFFFFEU;
    }
    if (rowAligned32) {
        if constexpr (sizeof(T) == 2) {
            UbPtr<uint16_t>(andLOff)[0] = 0U;
            UbPtr<uint16_t>(andROff)[15] = 0U;
        } else {
            UbPtr<uint32_t>(andLOff)[0] = 0U;
            UbPtr<uint32_t>(andROff)[7] = 0U;
        }
    } else {
        DavSeedVandBorderMasks<T>(UbPtr<uint16_t>(andLOff), UbPtr<uint16_t>(andROff), W);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    while (true) {
        const uint32_t nextSlot = prevSlot ^ 1U;
        const bool issuedNext = hasNext;

        if (issuedNext) {
            const int32_t vH = static_cast<int32_t>(cfg[K3_H]);
            const int32_t vW = static_cast<int32_t>(cfg[K3_W]);
            const int32_t vHT = static_cast<int32_t>(cfg[K3_HTILE]);
            K3TileMeta nt;
            nt.nc = curNc;
            nt.c = curC;
            nt.oh0 = curOh;
            nt.curH = (curOh + vHT <= curOhEnd) ? vHT : (curOhEnd - curOh);
            nt.ihBeg = (nt.oh0 > 0) ? (nt.oh0 - 1) : 0;
            const int32_t ihEnd = (nt.oh0 + nt.curH + 1 < vH) ? (nt.oh0 + nt.curH + 1) : vH;
            nt.curHIn = ihEnd - nt.ihBeg;
            IssueK3ContigIn<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[0])),
                               nt, nextSlot, (nextSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF], vH, vW);
            gmU[10] = static_cast<uint64_t>(nt.nc);
            gmU[11] = (static_cast<uint64_t>(static_cast<uint32_t>(nt.c)) << 32) | static_cast<uint32_t>(nt.oh0);
            gmU[12] = (static_cast<uint64_t>(static_cast<uint32_t>(nt.curH)) << 32) | static_cast<uint32_t>(nt.ihBeg);
            gmU[13] = static_cast<uint64_t>(static_cast<uint32_t>(nt.curHIn));

            curOh += vHT;
            if (curOh >= curOhEnd) {
                ++curT;
                if (curT < static_cast<int64_t>(gmU[5])) {
                    const int32_t vHB = static_cast<int32_t>(cfg[K3_HBLOCKS]);
                    const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
                    const int32_t vBaseH = static_cast<int32_t>(cfg[K3_BASE_H]);
                    const int32_t vRemH = static_cast<int32_t>(cfg[K3_REM_H]);
                    const int64_t tidx = static_cast<int64_t>(gmU[4]) + curT;
                    curNc = tidx / vHB;
                    curHb = static_cast<int32_t>(tidx % vHB);
                    curC = static_cast<int32_t>(curNc % vC);
                    curOh = (curHb < vRemH) ? (curHb * (vBaseH + 1)) : (vRemH * (vBaseH + 1) + (curHb - vRemH) * vBaseH);
                    curOhEnd = curOh + ((curHb < vRemH) ? (vBaseH + 1) : vBaseH);
                } else {
                    hasNext = false;
                }
            }
        }

        const int32_t pC = static_cast<int32_t>(gmU[7] >> 32);
        if (wbWaitPending) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wbWaitPending = false;
        }
        if (pC < cachedCStart || pC >= cachedCEnd) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            const int32_t vHB = static_cast<int32_t>(cfg[K3_HBLOCKS]);
            const int32_t remPlanes = static_cast<int32_t>((static_cast<int64_t>(gmU[5]) - curT + vHB) / vHB) + 1;
            DavIssueWBAligned<T, HAS_BIAS>(
                UbPtr<T>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[1])),
                UbPtr<float>(cfg[K3_B_OFF]), reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(gmU[2])),
                pC, static_cast<int32_t>(cfg[K3_C]), static_cast<int32_t>(cfg[K3_WB_MAX]), remPlanes, 9,
                cachedCStart, cachedCEnd);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }

        {
            const int32_t vH = static_cast<int32_t>(cfg[K3_H]);
            const int32_t vW = static_cast<int32_t>(cfg[K3_W]);
            const int32_t pOh0 = static_cast<int32_t>(static_cast<uint32_t>(gmU[7]));
            const int32_t pCurH = static_cast<int32_t>(gmU[8] >> 32);
            const int32_t pIhBeg = static_cast<int32_t>(static_cast<uint32_t>(gmU[8]));
            const int32_t pCurHIn = static_cast<int32_t>(static_cast<uint32_t>(gmU[9]));
            const uint32_t xSOff = (prevSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF];
            __ubuf__ T* const xData = UbPtr<T>(xSOff + 32U);
            __ubuf__ T* const xShift = UbPtr<T>(cfg[K3_XSHIFT_OFF]);
            __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[K3_Y0_OFF] : cfg[K3_Y1_OFF]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            const int32_t cRel = pC - cachedCStart;
            const uint32_t wCurByte = cfg[K3_W_OFF] + static_cast<uint32_t>(cRel * 9 * elemBytes);
            cfg[K3_W_CUR] = wCurByte;
            if constexpr (HAS_BIAS) {
                cfg[K3_B_CUR] = cfg[K3_B_OFF] + static_cast<uint32_t>(cRel * 4);
            }

            const int32_t outElems = pCurH * vW;
            const int32_t planeElems = pCurHIn * vW;
            const int32_t beg0 = (pOh0 == 0) ? 1 : 0;
            const int32_t cnt0 = (pCurH > beg0) ? ((pCurH - beg0) * vW) : 0;
            const int32_t r01 = pOh0 - pIhBeg;
            const int32_t end2 = (pOh0 + pCurH == vH) ? (pCurH - 1) : pCurH;
            const int32_t cnt2 = (end2 > 0) ? (end2 * vW) : 0;
            const int32_t r02 = (pOh0 + 1) - pIhBeg;

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            if constexpr (sizeof(T) == 4) {
                // Ultra-fast FP32 3-column engine: 2-half zero-RAW interleaved VAXPY + bank-free VAND + early MTE2 release!
                __ubuf__ float* const xDataF = reinterpret_cast<__ubuf__ float*>(xData);
                __ubuf__ float* const xShiftF = reinterpret_cast<__ubuf__ float*>(xShift);
                __ubuf__ float* const accBuf = reinterpret_cast<__ubuf__ float*>(yBuf);
                __ubuf__ float* const wp = UbPtr<float>(cfg[K3_W_CUR]);

                const int32_t hA = pCurH >> 1;
                const int32_t hB = pCurH - hA;
                const bool use2Half = (hA >= 2) && (hA * vW >= 2048);

                set_mask_count();
                if (use2Half) {
                    const int32_t eA = hA * vW;
                    const int32_t eB = hB * vW;
                    const int32_t eA0 = (hA - beg0) * vW;
                    const int32_t eB2 = (end2 - hA) * vW;
                    const int32_t xOffB0 = (hA - beg0) * vW;
                    const int32_t xOffA1 = r01 * vW;
                    const int32_t xOffB1 = (r01 + hA) * vW;
                    const int32_t xOffA2 = r02 * vW;
                    const int32_t xOffB2 = (r02 + hA) * vW;
                    __ubuf__ float* const yA = accBuf;
                    __ubuf__ float* const yB = accBuf + eA;

                    // Column C (xDataF): ZERO arithmetic BARs!
                    float w4Val = wp[4];
                    set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    vmuls(yA, xDataF + xOffA1, w4Val, 1, 1, 1, 8, 8);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    vmuls(yB, xDataF + xOffB1, w4Val, 1, 1, 1, 8, 8);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    DavAxpyMasked<float>(yA, xDataF + xOffA2, wp[7]);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    DavAxpyMasked<float>(yB, xDataF + xOffB0, wp[1]);
                    if (eA0 != eB) set_vector_mask(0ULL, static_cast<uint64_t>(eA0));
                    DavAxpyMasked<float>(yA + beg0 * vW, xDataF, wp[1]);
                    if (eB2 != eA0) set_vector_mask(0ULL, static_cast<uint64_t>(eB2));
                    DavAxpyMasked<float>(yB, xDataF + xOffB2, wp[7]);

                    // Column L (xShiftF)
                    DavGatherMask<float>(xShiftF, UbPtr<float>(xSOff), UbPtr<void>(cfg[K3_MASKL_OFF]),
                                         static_cast<uint32_t>(planeElems + blkElems));
                    pipe_barrier(PIPE_V);
                    DavApplyVandBorder32B<float>(xShiftF, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
                    pipe_barrier(PIPE_V);

                    set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    DavAxpyMasked<float>(yA, xShiftF + xOffA1, wp[3]);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    DavAxpyMasked<float>(yB, xShiftF + xOffB1, wp[3]);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    DavAxpyMasked<float>(yA, xShiftF + xOffA2, wp[6]);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    DavAxpyMasked<float>(yB, xShiftF + xOffB0, wp[0]);
                    if (eA0 != eB) set_vector_mask(0ULL, static_cast<uint64_t>(eA0));
                    DavAxpyMasked<float>(yA + beg0 * vW, xShiftF, wp[0]);
                    if (eB2 != eA0) set_vector_mask(0ULL, static_cast<uint64_t>(eB2));
                    DavAxpyMasked<float>(yB, xShiftF + xOffB2, wp[6]);
                    pipe_barrier(PIPE_V);

                    // Column R (xShiftF): release MTE2 right after vreducev2!
                    DavGatherMask<float>(xShiftF, xDataF, UbPtr<void>(cfg[K3_MASKR_OFF]),
                                         static_cast<uint32_t>(planeElems + 1));
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                    DavApplyVandBorder32B<float>(xShiftF, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
                    pipe_barrier(PIPE_V);

                    set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    DavAxpyMasked<float>(yA, xShiftF + xOffA1, wp[5]);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    DavAxpyMasked<float>(yB, xShiftF + xOffB1, wp[5]);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    DavAxpyMasked<float>(yA, xShiftF + xOffA2, wp[8]);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    DavAxpyMasked<float>(yB, xShiftF + xOffB0, wp[2]);
                    if (eA0 != eB) set_vector_mask(0ULL, static_cast<uint64_t>(eA0));
                    DavAxpyMasked<float>(yA + beg0 * vW, xShiftF, wp[2]);
                    if (eB2 != eA0) set_vector_mask(0ULL, static_cast<uint64_t>(eB2));
                    DavAxpyMasked<float>(yB, xShiftF + xOffB2, wp[8]);
                    if constexpr (HAS_BIAS) {
                        float curBias = *UbPtr<float>(cfg[K3_B_CUR]);
                        set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                        vadds(yA, yA, curBias, 1, 1, 1, 8, 8);
                        if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                        vadds(yB, yB, curBias, 1, 1, 1, 8, 8);
                    }
                } else {
                    set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
                    float w4Val = wp[4];
                    vmuls(accBuf, xDataF + r01 * vW, w4Val, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (cnt0 > 0) {
                        if (cnt0 != outElems) set_vector_mask(0ULL, static_cast<uint64_t>(cnt0));
                        DavAxpyMasked<float>(accBuf + beg0 * vW, xDataF, wp[1]);
                        pipe_barrier(PIPE_V);
                    }
                    if (cnt2 > 0) {
                        if (cnt2 != cnt0) set_vector_mask(0ULL, static_cast<uint64_t>(cnt2));
                        DavAxpyMasked<float>(accBuf, xDataF + r02 * vW, wp[7]);
                    }

                    DavGatherMask<float>(xShiftF, UbPtr<float>(xSOff), UbPtr<void>(cfg[K3_MASKL_OFF]),
                                         static_cast<uint32_t>(planeElems + blkElems));
                    pipe_barrier(PIPE_V);
                    DavApplyVandBorder32B<float>(xShiftF, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
                    pipe_barrier(PIPE_V);

                    set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
                    DavAxpyMasked<float>(accBuf, xShiftF + r01 * vW, wp[3]);
                    pipe_barrier(PIPE_V);
                    if (cnt0 > 0) {
                        if (cnt0 != outElems) set_vector_mask(0ULL, static_cast<uint64_t>(cnt0));
                        DavAxpyMasked<float>(accBuf + beg0 * vW, xShiftF, wp[0]);
                        pipe_barrier(PIPE_V);
                    }
                    if (cnt2 > 0) {
                        if (cnt2 != cnt0) set_vector_mask(0ULL, static_cast<uint64_t>(cnt2));
                        DavAxpyMasked<float>(accBuf, xShiftF + r02 * vW, wp[6]);
                        pipe_barrier(PIPE_V);
                    }

                    DavGatherMask<float>(xShiftF, xDataF, UbPtr<void>(cfg[K3_MASKR_OFF]),
                                         static_cast<uint32_t>(planeElems + 1));
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                    DavApplyVandBorder32B<float>(xShiftF, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
                    pipe_barrier(PIPE_V);

                    set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
                    DavAxpyMasked<float>(accBuf, xShiftF + r01 * vW, wp[5]);
                    pipe_barrier(PIPE_V);
                    if (cnt0 > 0) {
                        if (cnt0 != outElems) set_vector_mask(0ULL, static_cast<uint64_t>(cnt0));
                        DavAxpyMasked<float>(accBuf + beg0 * vW, xShiftF, wp[2]);
                        pipe_barrier(PIPE_V);
                    }
                    if (cnt2 > 0) {
                        if (cnt2 != cnt0) set_vector_mask(0ULL, static_cast<uint64_t>(cnt2));
                        DavAxpyMasked<float>(accBuf, xShiftF + r02 * vW, wp[8]);
                        if constexpr (HAS_BIAS) {
                            pipe_barrier(PIPE_V);
                        }
                    }
                    if constexpr (HAS_BIAS) {
                        set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
                        float curBias = *UbPtr<float>(cfg[K3_B_CUR]);
                        vadds(accBuf, accBuf, curBias, 1, 1, 1, 8, 8);
                    }
                }
            } else {
                // FP16 exact FP32-accumulated 3-column engine (8x/4x VAND for W%16==0, safe tmpBuf for W%16==8)
                const bool vNeedTmp = (cfg[K3_NEED_TMP] != 0U);
                const bool vRowAligned32 = (cfg[K3_BUF_NUM] != 0U);
                __ubuf__ float* const accBuf = UbPtr<float>(cfg[K3_ACC_OFF]);
                __ubuf__ float* const tmpBuf = UbPtr<float>(cfg[K3_TMP_OFF]);
                __ubuf__ T* const wp = UbPtr<T>(cfg[K3_W_CUR]);

                const bool kh1UsesTmp = vNeedTmp && (r01 == 1);
                const bool kh2UsesTmp = vNeedTmp && (r02 == 1) && (cnt2 > 0);
                const int32_t tmpCnt = kh1UsesTmp ? ((1 + pCurH) * vW) : (kh2UsesTmp ? ((1 + end2) * vW) : 0);

                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
                int32_t lastMask = outElems;
                float initVal = 0.0f;
                if constexpr (HAS_BIAS) {
                    initVal = *UbPtr<float>(cfg[K3_B_CUR]);
                }
                vector_dup(accBuf, initVal, 1, 1, 1, 8, 0);
                if (tmpCnt > 0) {
                    if (tmpCnt != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(tmpCnt)); lastMask = tmpCnt; }
                    vector_dup(tmpBuf, 0.0f, 1, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);

                for (int32_t col = 0; col < 3; ++col) {
                    __ubuf__ T* srcBase = xData;
                    int32_t wColOff = 1;
                    if (col == 1) {
                        DavGatherMask<T>(xShift, UbPtr<T>(xSOff), UbPtr<void>(cfg[K3_MASKL_OFF]),
                                         static_cast<uint32_t>(planeElems + blkElems));
                        pipe_barrier(PIPE_V);
                        if (vRowAligned32) {
                            DavApplyVandBorder32B<T>(xShift, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
                        } else {
                            DavApplyVandBorder<T>(xShift, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
                        }
                        pipe_barrier(PIPE_V);
                        lastMask = -1;
                        srcBase = xShift;
                        wColOff = 0;
                    } else if (col == 2) {
                        DavGatherMask<T>(xShift, xData, UbPtr<void>(cfg[K3_MASKR_OFF]),
                                         static_cast<uint32_t>(planeElems + 1));
                        pipe_barrier(PIPE_V);
                        set_flag(PIPE_V, PIPE_MTE2, ev);
                        if (vRowAligned32) {
                            DavApplyVandBorder32B<T>(xShift, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
                        } else {
                            DavApplyVandBorder<T>(xShift, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
                        }
                        pipe_barrier(PIPE_V);
                        lastMask = -1;
                        srcBase = xShift;
                        wColOff = 2;
                    }

                    if (kh1UsesTmp) {
                        if (tmpCnt != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(tmpCnt)); lastMask = tmpCnt; }
                        DavAxpyMasked<T>(tmpBuf, srcBase, wp[3 + wColOff]);
                    } else {
                        if (outElems != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(outElems)); lastMask = outElems; }
                        DavAxpyMasked<T>(accBuf, srcBase + r01 * vW, wp[3 + wColOff]);
                        if (kh2UsesTmp) {
                            if (tmpCnt != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(tmpCnt)); lastMask = tmpCnt; }
                            DavAxpyMasked<T>(tmpBuf, srcBase, wp[6 + wColOff]);
                        }
                        pipe_barrier(PIPE_V);
                    }

                    if (cnt0 > 0) {
                        if (cnt0 != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(cnt0)); lastMask = cnt0; }
                        DavAxpyMasked<T>(accBuf + beg0 * vW, srcBase, wp[wColOff]);
                        pipe_barrier(PIPE_V);
                    } else if (kh1UsesTmp) {
                        pipe_barrier(PIPE_V);
                    }

                    if (cnt2 > 0 && !kh2UsesTmp) {
                        if (cnt2 != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(cnt2)); lastMask = cnt2; }
                        DavAxpyMasked<T>(accBuf, srcBase + r02 * vW, wp[6 + wColOff]);
                        pipe_barrier(PIPE_V);
                    }
                }

                if (kh1UsesTmp) {
                    if (outElems != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(outElems)); lastMask = outElems; }
                    vadd(accBuf, accBuf, tmpBuf + vW, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                } else if (kh2UsesTmp) {
                    if (cnt2 != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(cnt2)); lastMask = cnt2; }
                    vadd(accBuf, accBuf, tmpBuf + vW, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                if (outElems != lastMask) set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
                vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const int64_t pNc = static_cast<int64_t>(gmU[6]);
            const int64_t gmOutOff = (pNc * vH + pOh0) * vW;
            const uint32_t outBytes = static_cast<uint32_t>(outElems * elemBytes);
            __gm__ T* const yGmPtr = reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(gmU[3]));
            if (((outBytes & 31U) == 0U) && (((gmOutOff * elemBytes) & 31) == 0)) {
                DavUbToGm<T>(yGmPtr + gmOutOff, yBuf, 1U, static_cast<uint16_t>(outBytes >> 5), 0U, 0U);
            } else {
                DavUbToGmPad<T>(yGmPtr + gmOutOff, yBuf, 1U, outBytes, 0U, 0U);
            }
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (!issuedNext) break;
        gmU[6] = gmU[10];
        gmU[7] = gmU[11];
        gmU[8] = gmU[12];
        gmU[9] = gmU[13];
        prevSlot = nextSlot;
    }

    set_mask_norm();
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}


// Dedicated zero-InitSocState entry for algoMode == 3 (K3S1_CONTIG partial-plane / W%16==8 FP16)
template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1ContigPartialEntry(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr, GM_ADDR tilingAddr)
{
    __ubuf__ DepthwiseConv2DTilingData* const td =
        reinterpret_cast<__ubuf__ DepthwiseConv2DTilingData*>(static_cast<uintptr_t>(0U));
    copy_gm_to_ubuf(td, reinterpret_cast<__gm__ uint8_t*>(tilingAddr), 0, 1,
                    static_cast<uint16_t>((sizeof(DepthwiseConv2DTilingData) + 31U) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

    if (td->N == 0U || td->C == 0U || td->H == 0U || td->W == 0U) return;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(td->usedCores)) return;
    const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
    const int64_t formerNum = static_cast<int64_t>(td->formerCores);
    const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (blockIdx < formerNum)
        ? (blockIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    RunK3S1ContigPartial<T, HAS_BIAS>(
        reinterpret_cast<__gm__ T*>(xAddr), reinterpret_cast<__gm__ T*>(wAddr),
        reinterpret_cast<__gm__ float*>(bAddr), reinterpret_cast<__gm__ T*>(yAddr),
        td->C, td->H, td->W, td->hSplits, td->hOutTile, td->guardCols, td->guardTail, taskStart, myTasks);
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1Contig(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    RunK3S1ContigPartial<T, HAS_BIAS>(
        reinterpret_cast<__gm__ T*>(xAddr), reinterpret_cast<__gm__ T*>(wAddr),
        reinterpret_cast<__gm__ float*>(bAddr), reinterpret_cast<__gm__ T*>(yAddr),
        td->C, td->H, td->W, td->hSplits, td->hOutTile, td->guardCols, td->guardTail, taskStart, myTasks);
}

template <typename T>
__aicore__ inline void Run3KhPaddedDav(
    __ubuf__ float* accBuf, __ubuf__ T* srcBase, int32_t rowStrideElems,
    int32_t beg0, int32_t cnt0, int32_t r00, T w0,
    int32_t cnt1, int32_t r01, T w1, bool skip1,
    int32_t cnt2, int32_t r02, T w2, int32_t& lastMask)
{
    if (!skip1 && cnt1 > 0) {
        if (cnt1 != lastMask) { set_vector_mask(0, static_cast<uint64_t>(cnt1)); lastMask = cnt1; }
        DavAxpyMasked<T>(accBuf, srcBase + r01 * rowStrideElems, w1);
        pipe_barrier(PIPE_V);
    }
    if (cnt0 > 0) {
        if (cnt0 != lastMask) { set_vector_mask(0, static_cast<uint64_t>(cnt0)); lastMask = cnt0; }
        DavAxpyMasked<T>(accBuf + beg0 * rowStrideElems, srcBase + r00 * rowStrideElems, w0);
        pipe_barrier(PIPE_V);
    }
    if (cnt2 > 0) {
        if (cnt2 != lastMask) { set_vector_mask(0, static_cast<uint64_t>(cnt2)); lastMask = cnt2; }
        DavAxpyMasked<T>(accBuf, srcBase + r02 * rowStrideElems, w2);
        pipe_barrier(PIPE_V);
    }
}

template <typename T>
__aicore__ inline void IssueK3PaddedIn(
    __gm__ T* xGM, const K3TileMeta& m, uint32_t slot, uint32_t xSlotOff,
    int32_t H, int32_t W, int32_t inRowBlocks, uint8_t rightPadElems)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    const int64_t gmOff = (m.nc * H + m.ihBeg) * W;
    __ubuf__ T* const dstX = UbPtr<T>(xSlotOff + 32U);
    if (rightPadElems == 0 && (((gmOff * elemBytes) & 31) == 0)) {
        DavGmToUb<T>(dstX, xGM + gmOff, static_cast<uint16_t>(m.curHIn), static_cast<uint16_t>(inRowBlocks), 0U, 1U);
    } else {
        DavGmToUbPad<T>(dstX, xGM + gmOff, static_cast<uint16_t>(m.curHIn), static_cast<uint32_t>(W * elemBytes), 0, rightPadElems, 0U, 1U);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1Padded(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    using MaskT = typename AscendC::Std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    const int32_t C = td->C;
    const int32_t H = td->H;
    const int32_t W = td->W;
    const int32_t hBlocksPerPlane = td->hSplits;
    const int32_t hTile = td->hOutTile;
    const int32_t hInTileMax = td->guardCols;
    const int32_t wbBatchMax = td->guardTail;

    const int32_t inRowBlocks = (W * elemBytes + 31) >> 5;
    const int32_t rowStrideBlocks = inRowBlocks + 1;
    const int32_t rowStrideElems = rowStrideBlocks * blkElems;
    const uint8_t rightPadElems = static_cast<uint8_t>(inRowBlocks * blkElems - W);

    const uint32_t xDataElems = static_cast<uint32_t>(hInTileMax * rowStrideElems);
    const uint32_t xDataBytes = xDataElems * static_cast<uint32_t>(elemBytes);
    const uint32_t xSlotBytes = 32U + xDataBytes;
    const uint32_t ySlotElems = static_cast<uint32_t>(hTile * rowStrideElems);
    const uint32_t ySlotBytes = ySlotElems * static_cast<uint32_t>(elemBytes);
    const uint32_t accBytes = ySlotElems * 4U;
    const uint32_t maskBytes = ((xDataElems + static_cast<uint32_t>(blkElems) + 255U) >> 8) << 5;
    const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * 9 * elemBytes + 31) >> 5) << 5);

    const uint32_t x0Off = 0U;
    const uint32_t x1Off = xSlotBytes;
    const uint32_t xShiftOff = 2U * xSlotBytes;
    const uint32_t y0Off = xShiftOff + xDataBytes + 32U;
    const uint32_t y1Off = y0Off + ySlotBytes;
    const uint32_t accOff = y1Off + ySlotBytes;
    const uint32_t maskLOff = accOff + accBytes;
    const uint32_t maskROff = maskLOff + maskBytes;
    const uint32_t wOff = maskROff + maskBytes;
    const uint32_t bOff = wOff + wBytes;

    const int32_t baseH = H / hBlocksPerPlane;
    const int32_t remH = H % hBlocksPerPlane;

    __ubuf__ uint32_t* const cfgW = UbCfgPtr();
    cfgW[K3_C] = static_cast<uint32_t>(C);
    cfgW[K3_H] = static_cast<uint32_t>(H);
    cfgW[K3_W] = static_cast<uint32_t>(W);
    cfgW[K3_HBLOCKS] = static_cast<uint32_t>(hBlocksPerPlane);
    cfgW[K3_HTILE] = static_cast<uint32_t>(hTile);
    cfgW[K3_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
    cfgW[K3_BASE_H] = static_cast<uint32_t>(baseH);
    cfgW[K3_REM_H] = static_cast<uint32_t>(remH);
    cfgW[K3_ROW_STRIDE_ELEMS] = static_cast<uint32_t>(rowStrideElems);
    cfgW[K3_IN_ROW_BLKS] = static_cast<uint32_t>(inRowBlocks);
    cfgW[K3_RIGHT_PAD] = static_cast<uint32_t>(rightPadElems);
    cfgW[K3_X0_OFF] = x0Off;
    cfgW[K3_X1_OFF] = x1Off;
    cfgW[K3_XSHIFT_OFF] = xShiftOff;
    cfgW[K3_Y0_OFF] = y0Off;
    cfgW[K3_Y1_OFF] = y1Off;
    cfgW[K3_ACC_OFF] = accOff;
    cfgW[K3_MASKL_OFF] = maskLOff;
    cfgW[K3_MASKR_OFF] = maskROff;
    cfgW[K3_W_OFF] = wOff;
    cfgW[K3_B_OFF] = bOff;

    __gm__ T* const xGM = reinterpret_cast<__gm__ T*>(xAddr);
    __gm__ T* const wGM = reinterpret_cast<__gm__ T*>(wAddr);
    __gm__ float* const bGM = reinterpret_cast<__gm__ float*>(bAddr);
    __gm__ T* const yGM = reinterpret_cast<__gm__ T*>(yAddr);

    DavSetPadZero<T>();

    int64_t curT = 0;
    int64_t curNc = taskStart / hBlocksPerPlane;
    int32_t curHb = static_cast<int32_t>(taskStart % hBlocksPerPlane);
    int32_t curC = static_cast<int32_t>(curNc % C);
    int32_t curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
    int32_t curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);

    int32_t cachedCStart = -1, cachedCEnd = -1;
    {
        const int32_t remPlanes = static_cast<int32_t>((myTasks + hBlocksPerPlane - 1) / hBlocksPerPlane) + 1;
        DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(wOff), wGM, UbPtr<float>(bOff), bGM,
            curC, C, wbBatchMax, remPlanes, 9, cachedCStart, cachedCEnd);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }
    bool wbWaitPending = true;

    // Zero x0 sentinel blocks first, release x0 to MTE2 immediately, overlap x0 DMA with x1+mask init!
    DavDupCount<T>(UbPtr<T>(x0Off), static_cast<T>(0), blkElems);
    DavDupStrided<T>(UbPtr<T>(x0Off + 32U) + inRowBlocks * blkElems, static_cast<T>(0), blkElems,
        static_cast<uint8_t>(hInTileMax), static_cast<uint8_t>(rowStrideBlocks));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    K3TileMeta prevTile;
    prevTile.nc = curNc;
    prevTile.c = curC;
    prevTile.oh0 = curOh;
    prevTile.curH = (curOh + hTile <= curOhEnd) ? hTile : (curOhEnd - curOh);
    prevTile.ihBeg = (prevTile.oh0 > 0) ? (prevTile.oh0 - 1) : 0;
    {
        const int32_t ihEnd = (prevTile.oh0 + prevTile.curH + 1 < H) ? (prevTile.oh0 + prevTile.curH + 1) : H;
        prevTile.curHIn = ihEnd - prevTile.ihBeg;
    }
    IssueK3PaddedIn<T>(xGM, prevTile, 0U, x0Off, H, W, inRowBlocks, rightPadElems);
    uint32_t prevSlot = 0U;

    curOh += hTile;
    bool hasNext = true;
    if (curOh >= curOhEnd) {
        ++curT;
        if (curT < myTasks) {
            const int64_t tidx = taskStart + curT;
            curNc = tidx / hBlocksPerPlane;
            curHb = static_cast<int32_t>(tidx % hBlocksPerPlane);
            curC = static_cast<int32_t>(curNc % C);
            curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
            curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);
        } else {
            hasNext = false;
        }
    }

    DavDupCount<T>(UbPtr<T>(x1Off), static_cast<T>(0), blkElems);
    DavDupStrided<T>(UbPtr<T>(x1Off + 32U) + inRowBlocks * blkElems, static_cast<T>(0), blkElems,
        static_cast<uint8_t>(hInTileMax), static_cast<uint8_t>(rowStrideBlocks));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

    const int32_t maskWords = static_cast<int32_t>(maskBytes / sizeof(MaskT));
    if constexpr (sizeof(T) == 2) {
        DavDupCount<uint16_t>(UbPtr<uint16_t>(maskLOff), static_cast<uint16_t>(0xFFFFU), maskWords);
        DavDupCount<uint16_t>(UbPtr<uint16_t>(maskROff), static_cast<uint16_t>(0xFFFFU), maskWords);
    } else {
        DavDupCount<uint32_t>(UbPtr<uint32_t>(maskLOff), 0xFFFFFFFFU, maskWords);
        DavDupCount<uint32_t>(UbPtr<uint32_t>(maskROff), 0xFFFFFFFFU, maskWords);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    if constexpr (sizeof(T) == 2) {
        UbPtr<uint16_t>(maskLOff)[0] = static_cast<uint16_t>(0x8000U);
        UbPtr<uint16_t>(maskROff)[0] = static_cast<uint16_t>(0xFFFEU);
    } else {
        UbPtr<uint32_t>(maskLOff)[0] = 0xFFFFFF80U;
        UbPtr<uint32_t>(maskROff)[0] = 0xFFFFFFFEU;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();

    while (true) {
        K3TileMeta nextTile;
        const uint32_t nextSlot = prevSlot ^ 1U;
        const bool issuedNext = hasNext;

        if (issuedNext) {
            const int32_t vH = static_cast<int32_t>(cfg[K3_H]);
            const int32_t vW = static_cast<int32_t>(cfg[K3_W]);
            const int32_t vHT = static_cast<int32_t>(cfg[K3_HTILE]);
            nextTile.nc = curNc;
            nextTile.c = curC;
            nextTile.oh0 = curOh;
            nextTile.curH = (curOh + vHT <= curOhEnd) ? vHT : (curOhEnd - curOh);
            nextTile.ihBeg = (nextTile.oh0 > 0) ? (nextTile.oh0 - 1) : 0;
            const int32_t ihEnd = (nextTile.oh0 + nextTile.curH + 1 < vH) ? (nextTile.oh0 + nextTile.curH + 1) : vH;
            nextTile.curHIn = ihEnd - nextTile.ihBeg;
            IssueK3PaddedIn<T>(xGM, nextTile, nextSlot, (nextSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF],
                vH, vW, static_cast<int32_t>(cfg[K3_IN_ROW_BLKS]), static_cast<uint8_t>(cfg[K3_RIGHT_PAD]));

            curOh += vHT;
            if (curOh >= curOhEnd) {
                ++curT;
                if (curT < myTasks) {
                    const int32_t vHB = static_cast<int32_t>(cfg[K3_HBLOCKS]);
                    const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
                    const int32_t vBaseH = static_cast<int32_t>(cfg[K3_BASE_H]);
                    const int32_t vRemH = static_cast<int32_t>(cfg[K3_REM_H]);
                    const int64_t tidx = taskStart + curT;
                    curNc = tidx / vHB;
                    curHb = static_cast<int32_t>(tidx % vHB);
                    curC = static_cast<int32_t>(curNc % vC);
                    curOh = (curHb < vRemH) ? (curHb * (vBaseH + 1)) : (vRemH * (vBaseH + 1) + (curHb - vRemH) * vBaseH);
                    curOhEnd = curOh + ((curHb < vRemH) ? (vBaseH + 1) : vBaseH);
                } else {
                    hasNext = false;
                }
            }
        }

        if (wbWaitPending) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wbWaitPending = false;
        }
        if (prevTile.c < cachedCStart || prevTile.c >= cachedCEnd) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            const int32_t vHB = static_cast<int32_t>(cfg[K3_HBLOCKS]);
            const int32_t remPlanes = static_cast<int32_t>((myTasks - curT + vHB) / vHB) + 1;
            DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(cfg[K3_W_OFF]), wGM, UbPtr<float>(cfg[K3_B_OFF]), bGM,
                prevTile.c, static_cast<int32_t>(cfg[K3_C]), static_cast<int32_t>(cfg[K3_WB_MAX]), remPlanes, 9,
                cachedCStart, cachedCEnd);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }

        {
            const int32_t vH = static_cast<int32_t>(cfg[K3_H]);
            const int32_t vW = static_cast<int32_t>(cfg[K3_W]);
            const int32_t rse = static_cast<int32_t>(cfg[K3_ROW_STRIDE_ELEMS]);
            const uint32_t xSOff = (prevSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF];
            __ubuf__ T* const xSlot = UbPtr<T>(xSOff);
            __ubuf__ T* const xData = UbPtr<T>(xSOff + 32U);
            __ubuf__ T* const xShift = UbPtr<T>(cfg[K3_XSHIFT_OFF]);
            __ubuf__ float* const accBuf = UbPtr<float>(cfg[K3_ACC_OFF]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            const int32_t cRel = prevTile.c - cachedCStart;
            __ubuf__ T* const wp = UbPtr<T>(cfg[K3_W_OFF]) + cRel * 9;
            const T w00 = wp[0], w01 = wp[1], w02 = wp[2];
            const T w10 = wp[3], w11 = wp[4], w12 = wp[5];
            const T w20 = wp[6], w21 = wp[7], w22 = wp[8];

            const int32_t outElems = prevTile.curH * rse;
            const int32_t planeElems = prevTile.curHIn * rse;
            const int32_t beg0 = (prevTile.oh0 == 0) ? 1 : 0;
            const int32_t r00 = (prevTile.oh0 + beg0 - 1) - prevTile.ihBeg;
            const int32_t cnt0 = (prevTile.curH > beg0) ? ((prevTile.curH - beg0) * rse) : 0;
            const int32_t r01 = prevTile.oh0 - prevTile.ihBeg;
            const int32_t end2 = (prevTile.oh0 + prevTile.curH == vH) ? (prevTile.curH - 1) : prevTile.curH;
            const int32_t r02 = (prevTile.oh0 + 1) - prevTile.ihBeg;
            const int32_t cnt2 = (end2 > 0) ? (end2 * rse) : 0;

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(outElems));
            int32_t lastMask = outElems;
            bool skip11 = false;
            if constexpr (sizeof(T) == 4) {
                vmuls(accBuf, xData + r01 * rse, static_cast<float>(w11), 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                skip11 = true;
            } else {
                if constexpr (HAS_BIAS) {
                    float curBias = UbPtr<float>(cfg[K3_B_OFF])[cRel];
                    vector_dup(accBuf, curBias, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                } else {
                    vconv_f162f32(accBuf, xData + r01 * rse, 1, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vmuls(accBuf, accBuf, static_cast<float>(w11), 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    skip11 = true;
                }
            }

            Run3KhPaddedDav<T>(accBuf, xData, rse,
                beg0, cnt0, r00, w01, outElems, r01, w11, skip11, cnt2, r02, w21, lastMask);

            if (vW > 1) {
                DavGatherMask<T>(xShift, xSlot, UbPtr<void>(cfg[K3_MASKL_OFF]), static_cast<uint32_t>(planeElems + blkElems));
                pipe_barrier(PIPE_V);
                lastMask = -1;
                Run3KhPaddedDav<T>(accBuf, xShift, rse,
                    beg0, cnt0, r00, w00, outElems, r01, w10, false, cnt2, r02, w20, lastMask);

                DavGatherMask<T>(xShift, xData, UbPtr<void>(cfg[K3_MASKR_OFF]), static_cast<uint32_t>(planeElems));
                pipe_barrier(PIPE_V);
                lastMask = -1;
                Run3KhPaddedDav<T>(accBuf, xShift, rse,
                    beg0, cnt0, r00, w02, outElems, r01, w12, false, cnt2, r02, w22, lastMask);
            }

            set_flag(PIPE_V, PIPE_MTE2, ev);

            __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[K3_Y0_OFF] : cfg[K3_Y1_OFF]);
            if (outElems != lastMask) set_vector_mask(0, static_cast<uint64_t>(outElems));
            if constexpr (sizeof(T) == 2) {
                vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
            } else {
                if constexpr (HAS_BIAS) {
                    float curBias = UbPtr<float>(cfg[K3_B_OFF])[cRel];
                    vadds(yBuf, accBuf, curBias, 1, 1, 1, 8, 8);
                } else {
                    DavUbToUb<T>(yBuf, accBuf, 1U, static_cast<uint16_t>((outElems * 4) >> 5), 0U, 0U);
                }
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const int64_t gmOutOff = (prevTile.nc * vH + prevTile.oh0) * vW;
            const uint8_t rPad = static_cast<uint8_t>(cfg[K3_RIGHT_PAD]);
            if (rPad == 0 && (((gmOutOff * elemBytes) & 31) == 0)) {
                DavUbToGm<T>(yGM + gmOutOff, yBuf, static_cast<uint16_t>(prevTile.curH),
                    static_cast<uint16_t>(cfg[K3_IN_ROW_BLKS]), 1U, 0U);
            } else {
                DavUbToGmPad<T>(yGM + gmOutOff, yBuf, static_cast<uint16_t>(prevTile.curH),
                    static_cast<uint32_t>(vW * elemBytes), 1U, 0U);
            }
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (!issuedNext) break;
        prevTile = nextTile;
        prevSlot = nextSlot;
    }

    set_mask_norm();
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

#else

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1Contig(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    const int32_t C = td->C, H = td->H, W = td->W, hBlocksPerPlane = td->hSplits;
    const int32_t baseH = H / hBlocksPerPlane, remH = H % hBlocksPerPlane;
    __gm__ T* const xGM = reinterpret_cast<__gm__ T*>(xAddr);
    __gm__ T* const wGM = reinterpret_cast<__gm__ T*>(wAddr);
    __gm__ float* const bGM = reinterpret_cast<__gm__ float*>(bAddr);
    __gm__ T* const yGM = reinterpret_cast<__gm__ T*>(yAddr);
    for (int64_t t = 0; t < myTasks; ++t) {
        const int64_t taskIdx = taskStart + t;
        const int64_t nc = taskIdx / hBlocksPerPlane;
        const int32_t hb = static_cast<int32_t>(taskIdx % hBlocksPerPlane);
        const int32_t c = static_cast<int32_t>(nc % C);
        const int32_t ohStart = (hb < remH) ? (hb * (baseH + 1)) : (remH * (baseH + 1) + (hb - remH) * baseH);
        const int32_t ohEnd = ohStart + ((hb < remH) ? (baseH + 1) : baseH);
        for (int32_t oh = ohStart; oh < ohEnd; ++oh) {
            for (int32_t ow = 0; ow < W; ++ow) {
                float acc = 0.0f;
                for (int32_t kh = 0; kh < 3; ++kh) {
                    const int32_t ih = oh + kh - 1;
                    if (ih < 0 || ih >= H) continue;
                    for (int32_t kw = 0; kw < 3; ++kw) {
                        const int32_t iw = ow + kw - 1;
                        if (iw < 0 || iw >= W) continue;
                        acc += static_cast<float>(xGM[(nc * H + ih) * W + iw]) * static_cast<float>(wGM[c * 9 + kh * 3 + kw]);
                    }
                }
                if constexpr (HAS_BIAS) acc += bGM[c];
                yGM[(nc * H + oh) * W + ow] = static_cast<T>(acc);
            }
        }
    }
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunK3S1Padded(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    RunK3S1Contig<T, HAS_BIAS>(xAddr, wAddr, bAddr, yAddr, td, taskStart, myTasks);
}

#endif

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_K3S1_H
