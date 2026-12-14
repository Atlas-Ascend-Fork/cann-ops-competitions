/*!
 * \file depthwise_conv2_d_cube_aic.h
 * \brief 100% General Heterogeneous Concurrent 20-AIC (FP16 Cube v5.3) + 40-AIV (FP16 18U/3U)
 *        MIX_AIC_1_2 Engine (schMode 80/81) for FP16 k=3 s=1 p=1 d=1 W>=64 W%64==0!
 *
 * Architecture:
 *   - Partitions channels cleanly: c in [0, cAic) (~55%) on 20 AIC cores (Cube v5.3: 1-DMA X,
 *     4-deep xL1/L0C zero-DIV Mode0Fast + general W>=128) CONCURRENTLY with c in [cAic, C) (~45%)
 *     on 40 AIV cores (FP16 18U batched full-plane or 3U tiled contig)!
 *   - AIV Phase 1 (<1.0 us): bulk pre-builds per-AIC wToeplitz (5 KiB/ch) + wsZero + wsBias into
 *     L2-resident workspace, signals flag 4U right after chIdx==0 (<0.2 us!) and flag 5U after
 *     chIdx==1..numCh-1, then IMMEDIATELY runs 18U or 3U on c in [cAic, C) with ZERO further syncs!
 *   - Falls back cleanly to pure AIC (aivMode==0, cAic==C) when C==1 or W>4096.
 */

#ifndef DEPTHWISECONV2D_CUBE_AIC_H
#define DEPTHWISECONV2D_CUBE_AIC_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "depthwise_conv2_d_tiling_data.h"
#include "depthwise_conv2_d_k3s1.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

__aicore__ inline int32_t CubeAicCeilDiv(int32_t a, int32_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline int32_t CubeAicCeilAlign(int32_t a, int32_t align)
{
    return ((a + align - 1) / align) * align;
}

__aicore__ inline event_t CubeEv4(int32_t idx)
{
    return (idx == 0) ? EVENT_ID0 : ((idx == 1) ? EVENT_ID1 : ((idx == 2) ? EVENT_ID2 : EVENT_ID3));
}

constexpr int32_t CUBE5_SLOT_BYTES   = 5120; // 10 fractals (9 used + 1 pad = 5120B, 512B aligned) per channel
constexpr int32_t CUBE5_ZERO_BYTES   = 4608; // 9 fractals = 144 blocks
constexpr int32_t CUBE5_BIAS_BYTES   = 256;  // 64 floats = 8 blocks per channel
constexpr uint32_t CUBE5_L1_BASE     = 1024U;
constexpr uint32_t CUBE5_BIAS0_L1    = 24576U; // 0x6000 (512B aligned)
constexpr uint32_t CUBE5_BIAS1_L1    = 28672U; // 0x7000 (512B aligned)
constexpr uint32_t CUBE5_XL1_BASE    = 32768U; // 0x8000 (512B aligned)

__aicore__ inline int64_t CubeF16HeteroPerAicWsBytes(int32_t maxNumCh, bool hasBias)
{
    const int64_t raw = static_cast<int64_t>(maxNumCh) * (CUBE5_SLOT_BYTES + (hasBias ? CUBE5_BIAS_BYTES : 0))
                        + CUBE5_ZERO_BYTES;
    return (raw + 511LL) & ~511LL;
}

#if defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))

// =============================================================================
// AIV Phase 2A: Full-Speed FP16 18U Batched Full-Plane Engine on c in [cAic, C)
// =============================================================================
template <bool HAS_BIAS>
__attribute__((noinline)) __aicore__ void RunF16HeteroAiv18U(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    int32_t N, int32_t C, int32_t H, int32_t W, int32_t cAic,
    int32_t wbBatchMax, int32_t batchB, uint32_t bufNum,
    int64_t rawIdx, int64_t numAiv)
{
    const int32_t cAiv = C - cAic;
    if (cAiv <= 0) return;
    const int64_t totalAivPlanes = static_cast<int64_t>(N) * static_cast<int64_t>(cAiv);
    const int64_t baseTasks = totalAivPlanes / numAiv;
    const int64_t formerNum = totalAivPlanes % numAiv;
    int64_t remTasks = (rawIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (remTasks <= 0) return;
    const int64_t aivStart = (rawIdx < formerNum)
        ? (rawIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (rawIdx - formerNum) * baseTasks);

    {
        __ubuf__ uint64_t* const gmSave = UbPtr64();
        gmSave[0] = reinterpret_cast<uint64_t>(xAddr);
        gmSave[1] = reinterpret_cast<uint64_t>(wAddr);
        gmSave[2] = reinterpret_cast<uint64_t>(bAddr);
        gmSave[3] = reinterpret_cast<uint64_t>(yAddr);
    }

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    {
        __ubuf__ uint32_t* const cfgW = UbCfgPtr();
        const int32_t planeElems = H * W;
        const uint32_t totElems = static_cast<uint32_t>(batchB * planeElems);
        const uint32_t totBytes = totElems * 2U;
        const uint32_t xSlotBytes = 32U + totBytes + 32U;
        const uint32_t maskBytes = ((totElems + 16U + 255U) >> 8) << 5;
        const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * 9 * 2 + 31) >> 5) << 5);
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
        cfgW[K3_NEED_TMP] = static_cast<uint32_t>(cAic);
        cfgW[K3_TMP_OFF] = static_cast<uint32_t>(cAiv);

        uint32_t absA = (UB_ARENA_BASE + 32U + 255U) & ~255U;
        while ((absA & 2047U) != 0U) absA += 256U;
        uint32_t off = absA - UB_ARENA_BASE - 32U;
        cfgW[K3_X0_OFF] = off;
        off += xSlotBytes;
        if (bufNum == 2U) {
            absA = (UB_ARENA_BASE + off + 32U + 255U) & ~255U;
            while ((absA & 2047U) != 0U) absA += 256U;
            off = absA - UB_ARENA_BASE - 32U;
            cfgW[K3_X1_OFF] = off;
            off += xSlotBytes;
        } else {
            cfgW[K3_X1_OFF] = cfgW[K3_X0_OFF];
        }
        absA = (UB_ARENA_BASE + off + 255U) & ~255U;
        while ((absA & 2047U) != 512U) absA += 256U;
        off = absA - UB_ARENA_BASE;
        cfgW[K3_XSHIFT_OFF] = off;
        off += totBytes + 32U;
        absA = (UB_ARENA_BASE + off + 255U) & ~255U;
        while ((absA & 2047U) != 1024U) absA += 256U;
        off = absA - UB_ARENA_BASE;
        cfgW[K3_Y0_OFF] = off;
        off += totBytes;
        if (bufNum == 2U) {
            absA = (UB_ARENA_BASE + off + 255U) & ~255U;
            while ((absA & 2047U) != 1536U) absA += 256U;
            off = absA - UB_ARENA_BASE;
            cfgW[K3_Y1_OFF] = off;
            off += totBytes;
        } else {
            cfgW[K3_Y1_OFF] = cfgW[K3_Y0_OFF];
        }
        cfgW[K3_ACC_OFF] = off;
        off += totElems * 4U;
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
        (void)bBytes;
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();
    __ubuf__ volatile uint64_t* const gmU = UbPtr64V();

    int32_t curN = static_cast<int32_t>(aivStart / static_cast<int64_t>(cAiv));
    int32_t curCRel = static_cast<int32_t>(aivStart - static_cast<int64_t>(curN) * cAiv);
    int32_t curC = cAic + curCRel;

    int32_t cachedCStart = -1, cachedCEnd = -1;
    DavIssueWBAligned<half, HAS_BIAS>(
        UbPtr<half>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[1])),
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
    if (cAiv - curCRel < prevB) prevB = cAiv - curCRel;
    int64_t prevNc = static_cast<int64_t>(curN) * static_cast<int32_t>(cfg[K3_C]) + curC;
    int32_t prevC = curC;
    IssueK3BatchIn<half>(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[0])),
                         prevNc, prevB, static_cast<int32_t>(cfg[K3_PLANE_ELEMS]), 0U, cfg[K3_X0_OFF]);
    remTasks -= prevB;
    curCRel += prevB;
    if (curCRel >= cAiv) { curCRel = 0; ++curN; }
    curC = cAic + curCRel;
    uint32_t prevSlot = 0U;

    DavDupCount<half>(UbPtr<half>(cfg[K3_X0_OFF]), static_cast<half>(0), 16);
    if (cfg[K3_BUF_NUM] == 2U) {
        DavDupCount<half>(UbPtr<half>(cfg[K3_X1_OFF]), static_cast<half>(0), 16);
    }
    {
        const int32_t maskWords = static_cast<int32_t>(cfg[K3_IN_ROW_BLKS] >> 1);
        DavDupCount<uint16_t>(UbPtr<uint16_t>(cfg[K3_MASKL_OFF]), static_cast<uint16_t>(0xFFFFU), maskWords);
        DavDupCount<uint16_t>(UbPtr<uint16_t>(cfg[K3_MASKR_OFF]), static_cast<uint16_t>(0xFFFFU), maskWords);
        DavDupCount<uint16_t>(UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), static_cast<uint16_t>(0xFFFFU), 32);
    }

    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    UbPtr<uint16_t>(cfg[K3_MASKL_OFF])[0] = static_cast<uint16_t>(0x8000U);
    UbPtr<uint16_t>(cfg[K3_MASKR_OFF])[0] = static_cast<uint16_t>(0xFFFEU);
    UbPtr<uint16_t>(cfg[K3_ANDL_OFF])[0] = 0U;
    UbPtr<uint16_t>(cfg[K3_ANDR_OFF])[15] = 0U;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    while (true) {
        int32_t nextTileB = 0;
        if (cfg[K3_BUF_NUM] == 2U && remTasks > 0) {
            const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
            const int32_t vCAic = static_cast<int32_t>(cfg[K3_NEED_TMP]);
            const int32_t vCAiv = static_cast<int32_t>(cfg[K3_TMP_OFF]);
            int32_t nb = static_cast<int32_t>(cfg[K3_BATCH_B]);
            if (remTasks < nb) nb = static_cast<int32_t>(remTasks);
            if (vCAiv - curCRel < nb) nb = vCAiv - curCRel;
            const int64_t nextGmNc = static_cast<int64_t>(curN) * vC + curC;
            const uint32_t nSlot = prevSlot ^ 1U;
            IssueK3BatchIn<half>(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[0])),
                                 nextGmNc, nb, static_cast<int32_t>(cfg[K3_PLANE_ELEMS]),
                                 nSlot, (nSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF]);
            gmU[4] = static_cast<uint64_t>(nextGmNc);
            gmU[5] = static_cast<uint64_t>(static_cast<uint32_t>(curC));
            remTasks -= nb;
            curCRel += nb;
            if (curCRel >= vCAiv) { curCRel = 0; ++curN; }
            curC = vCAic + curCRel;
            nextTileB = nb;
        }

        if (wbWaitPending) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wbWaitPending = false;
        }
        if (prevC < cachedCStart || prevC + prevB > cachedCEnd) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            DavIssueWBAligned<half, HAS_BIAS>(
                UbPtr<half>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[1])),
                UbPtr<float>(cfg[K3_B_OFF]), reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(gmU[2])),
                prevC, static_cast<int32_t>(cfg[K3_C]), static_cast<int32_t>(cfg[K3_WB_MAX]),
                static_cast<int32_t>(remTasks) + prevB, 9, cachedCStart, cachedCEnd);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }

        {
            const int32_t cRel = prevC - cachedCStart;
            cfg[K3_W_CUR] = cfg[K3_W_OFF] + static_cast<uint32_t>(cRel * 18);
            if constexpr (HAS_BIAS) {
                cfg[K3_B_CUR] = cfg[K3_B_OFF] + static_cast<uint32_t>(cRel * 4);
            }

            const int32_t vH = static_cast<int32_t>(cfg[K3_H]);
            const int32_t vW = static_cast<int32_t>(cfg[K3_W]);
            const int32_t pElems = static_cast<int32_t>(cfg[K3_PLANE_ELEMS]);
            const int32_t iElems = static_cast<int32_t>(cfg[K3_INNER_ELEMS]);
            const uint32_t xSOff = (prevSlot == 0U) ? cfg[K3_X0_OFF] : cfg[K3_X1_OFF];
            __ubuf__ half* const xData = UbPtr<half>(xSOff + 32U);
            __ubuf__ half* const xShift = UbPtr<half>(cfg[K3_XSHIFT_OFF]);
            __ubuf__ half* const yBuf = UbPtr<half>((prevSlot == 0U) ? cfg[K3_Y0_OFF] : cfg[K3_Y1_OFF]);
            __ubuf__ float* const accBase = UbPtr<float>(cfg[K3_ACC_OFF]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const int32_t totE = prevB * pElems;

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            set_mask_count();
            const bool noBarMulti = (prevB >= 2) && ((prevB - 1) * iElems >= 1024);
            if constexpr (HAS_BIAS) {
                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
                uint32_t bByte = cfg[K3_B_CUR];
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < prevB; ++p) {
                    float curB = *reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(UB_ARENA_BASE + bByte));
                    vector_dup(accBase + p * pElems, curB, 1, 1, 1, 8, 0);
                    bByte += 4U;
                }
                if (!noBarMulti) pipe_barrier(PIPE_V);
            } else {
                set_vector_mask(0ULL, static_cast<uint64_t>(totE));
                vector_dup(accBase, 0.0f, 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
            }

            K3BatchAxpySingleTap<half>(accBase, xData, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 8U);
            if (!noBarMulti) pipe_barrier(PIPE_V);
            if (iElems > 0) {
                set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                K3BatchAxpySingleTap<half>(accBase, xData, vW, 0, pElems, prevB, cfg[K3_W_CUR] + 2U);
                if (!noBarMulti) pipe_barrier(PIPE_V);
                K3BatchAxpySingleTap<half>(accBase, xData, 0, vW, pElems, prevB, cfg[K3_W_CUR] + 14U);
            }

            DavGatherMask<half>(xShift, UbPtr<half>(xSOff), UbPtr<void>(cfg[K3_MASKL_OFF]), static_cast<uint32_t>(totE + 16));
            pipe_barrier(PIPE_V);
            DavApplyVandBorder32B<half>(xShift, prevB * vH, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
            K3BatchAxpySingleTap<half>(accBase, xShift, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 6U);
            if (!noBarMulti) pipe_barrier(PIPE_V);
            if (iElems > 0) {
                set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                K3BatchAxpySingleTap<half>(accBase, xShift, vW, 0, pElems, prevB, cfg[K3_W_CUR] + 0U);
                if (!noBarMulti) pipe_barrier(PIPE_V);
                K3BatchAxpySingleTap<half>(accBase, xShift, 0, vW, pElems, prevB, cfg[K3_W_CUR] + 12U);
            }
            pipe_barrier(PIPE_V);

            DavGatherMask<half>(xShift, xData, UbPtr<void>(cfg[K3_MASKR_OFF]), static_cast<uint32_t>(totE + 1));
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, ev);
            DavApplyVandBorder32B<half>(xShift, prevB * vH, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, static_cast<uint64_t>(pElems));
            K3BatchAxpySingleTap<half>(accBase, xShift, 0, 0, pElems, prevB, cfg[K3_W_CUR] + 10U);
            if (!noBarMulti) pipe_barrier(PIPE_V);
            if (iElems > 0) {
                set_vector_mask(0ULL, static_cast<uint64_t>(iElems));
                K3BatchAxpySingleTap<half>(accBase, xShift, vW, 0, pElems, prevB, cfg[K3_W_CUR] + 4U);
                if (!noBarMulti) pipe_barrier(PIPE_V);
                K3BatchAxpySingleTap<half>(accBase, xShift, 0, vW, pElems, prevB, cfg[K3_W_CUR] + 16U);
            }
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, static_cast<uint64_t>(totE));
            vconv_f322f16r(yBuf, accBase, 1, 1, 1, 4, 8);
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const int64_t gmOutOff = prevNc * static_cast<int64_t>(pElems);
            const uint32_t outBytes = static_cast<uint32_t>(totE * 2);
            DavUbToGm<half>(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[3])) + gmOutOff,
                            yBuf, 1U, static_cast<uint16_t>(outBytes >> 5), 0U, 0U);
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (cfg[K3_BUF_NUM] == 1U) {
            if (remTasks <= 0) break;
            const int32_t vC = static_cast<int32_t>(cfg[K3_C]);
            const int32_t vCAic = static_cast<int32_t>(cfg[K3_NEED_TMP]);
            const int32_t vCAiv = static_cast<int32_t>(cfg[K3_TMP_OFF]);
            int32_t nb = static_cast<int32_t>(cfg[K3_BATCH_B]);
            if (remTasks < nb) nb = static_cast<int32_t>(remTasks);
            if (vCAiv - curCRel < nb) nb = vCAiv - curCRel;
            prevNc = static_cast<int64_t>(curN) * vC + curC;
            prevC = curC;
            prevB = nb;
            IssueK3BatchIn<half>(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[0])),
                                 prevNc, prevB, static_cast<int32_t>(cfg[K3_PLANE_ELEMS]), 0U, cfg[K3_X0_OFF]);
            remTasks -= nb;
            curCRel += nb;
            if (curCRel >= vCAiv) { curCRel = 0; ++curN; }
            curC = vCAic + curCRel;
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
// AIV Phase 2B: Full-Speed FP16 3U Tiled Contig Engine on c in [cAic, C) (H*W > 16320)
// =============================================================================
template <bool HAS_BIAS>
__attribute__((noinline)) __aicore__ void RunF16HeteroAiv3U(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    int32_t N, int32_t C, int32_t H, int32_t W, int32_t cAic,
    int32_t hBlocksAiv, int32_t hTile, int32_t wbBatchMax,
    int64_t rawIdx, int64_t numAiv)
{
    const int32_t cAiv = C - cAic;
    if (cAiv <= 0) return;
    const int64_t totalAivTasks = static_cast<int64_t>(N) * static_cast<int64_t>(cAiv) * static_cast<int64_t>(hBlocksAiv);
    const int64_t baseTasks = totalAivTasks / numAiv;
    const int64_t formerNum = totalAivTasks % numAiv;
    const int64_t myTasks = (rawIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (rawIdx < formerNum)
        ? (rawIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (rawIdx - formerNum) * baseTasks);

    {
        __ubuf__ uint64_t* const gmSave = UbPtr64();
        gmSave[0] = reinterpret_cast<uint64_t>(xAddr);
        gmSave[1] = reinterpret_cast<uint64_t>(wAddr);
        gmSave[2] = reinterpret_cast<uint64_t>(bAddr);
        gmSave[3] = reinterpret_cast<uint64_t>(yAddr);
        gmSave[4] = static_cast<uint64_t>(taskStart);
        gmSave[5] = static_cast<uint64_t>(myTasks);
    }

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    const int32_t baseH = H / hBlocksAiv;
    const int32_t remH = H % hBlocksAiv;
    const int32_t hInMax = (hTile + 2 < H) ? (hTile + 2) : H;
    const uint32_t xDataBytes = static_cast<uint32_t>(hInMax * W * 2);
    const uint32_t xSlotBytes = 32U + xDataBytes + 32U;
    const uint32_t ySlotBytes = static_cast<uint32_t>(hTile * W * 2);
    const uint32_t accBytes = static_cast<uint32_t>(hTile * W * 4);
    const uint32_t maskBytes = ((static_cast<uint32_t>(hInMax * W) + 16U + 255U) >> 8) << 5;
    const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * 9 * 2 + 31) >> 5) << 5);
    const uint32_t bBytes = HAS_BIAS ? static_cast<uint32_t>(((wbBatchMax * 4 + 31) >> 5) << 5) : 0U;

    uint32_t absA = (UB_ARENA_BASE + 32U + 255U) & ~255U;
    while ((absA & 2047U) != 0U) absA += 256U;
    uint32_t off = absA - UB_ARENA_BASE - 32U;
    const uint32_t x0Off = off; off += xSlotBytes;
    absA = (UB_ARENA_BASE + off + 32U + 255U) & ~255U;
    while ((absA & 2047U) != 0U) absA += 256U;
    off = absA - UB_ARENA_BASE - 32U;
    const uint32_t x1Off = off; off += xSlotBytes;
    absA = (UB_ARENA_BASE + off + 255U) & ~255U;
    while ((absA & 2047U) != 512U) absA += 256U;
    off = absA - UB_ARENA_BASE;
    const uint32_t xShiftOff = off; off += xDataBytes + 32U;
    absA = (UB_ARENA_BASE + off + 255U) & ~255U;
    while ((absA & 2047U) != 1024U) absA += 256U;
    off = absA - UB_ARENA_BASE;
    const uint32_t y0Off = off; off += ySlotBytes;
    absA = (UB_ARENA_BASE + off + 255U) & ~255U;
    while ((absA & 2047U) != 1536U) absA += 256U;
    off = absA - UB_ARENA_BASE;
    const uint32_t y1Off = off; off += ySlotBytes;
    const uint32_t accOff = off; off += accBytes;
    const uint32_t maskLOff = off; off += maskBytes;
    const uint32_t maskROff = off; off += maskBytes;
    const uint32_t andLOff = off; off += 32U;
    const uint32_t andROff = off; off += 32U;
    const uint32_t wOff = off; off += wBytes;
    const uint32_t bOff = off; (void)bBytes;

    {
        __ubuf__ uint32_t* const cfgW = UbCfgPtr();
        cfgW[K3_C] = static_cast<uint32_t>(C);
        cfgW[K3_H] = static_cast<uint32_t>(H);
        cfgW[K3_W] = static_cast<uint32_t>(W);
        cfgW[K3_HBLOCKS] = static_cast<uint32_t>(hBlocksAiv);
        cfgW[K3_HTILE] = static_cast<uint32_t>(hTile);
        cfgW[K3_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
        cfgW[K3_BASE_H] = static_cast<uint32_t>(baseH);
        cfgW[K3_REM_H] = static_cast<uint32_t>(remH);
        cfgW[K3_X0_OFF] = x0Off;
        cfgW[K3_X1_OFF] = x1Off;
        cfgW[K3_XSHIFT_OFF] = xShiftOff;
        cfgW[K3_Y0_OFF] = y0Off;
        cfgW[K3_Y1_OFF] = y1Off;
        cfgW[K3_ACC_OFF] = accOff;
        cfgW[K3_MASKL_OFF] = maskLOff;
        cfgW[K3_MASKR_OFF] = maskROff;
        cfgW[K3_ANDL_OFF] = andLOff;
        cfgW[K3_ANDR_OFF] = andROff;
        cfgW[K3_W_OFF] = wOff;
        cfgW[K3_B_OFF] = bOff;
        cfgW[K3_NEED_TMP] = static_cast<uint32_t>(cAic);
        cfgW[K3_TMP_OFF] = static_cast<uint32_t>(cAiv);
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();
    __ubuf__ volatile uint64_t* const gmU = UbPtr64V();

    int64_t curT = 0;
    const int64_t ncRel0 = taskStart / hBlocksAiv;
    int32_t curHb = static_cast<int32_t>(taskStart - ncRel0 * hBlocksAiv);
    int64_t curN = ncRel0 / cAiv;
    int32_t curCRel = static_cast<int32_t>(ncRel0 - curN * cAiv);
    int32_t curC = cAic + curCRel;
    int64_t curNc = curN * C + curC;
    int32_t curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
    int32_t curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);

    int32_t cachedCStart = -1, cachedCEnd = -1;
    const int32_t estPlanes = static_cast<int32_t>((myTasks + hBlocksAiv - 1) / hBlocksAiv) + 1;
    DavIssueWBAligned<half, HAS_BIAS>(
        UbPtr<half>(wOff), reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[1])),
        UbPtr<float>(bOff), reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(gmU[2])),
        curC, C, wbBatchMax, estPlanes, 9, cachedCStart, cachedCEnd);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    bool wbWaitPending = true;

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    K3TileMeta t0;
    t0.nc = curNc; t0.c = curC; t0.oh0 = curOh;
    t0.curH = (curOh + hTile <= curOhEnd) ? hTile : (curOhEnd - curOh);
    t0.ihBeg = (t0.oh0 > 0) ? (t0.oh0 - 1) : 0;
    const int32_t ihEnd0 = (t0.oh0 + t0.curH + 1 < H) ? (t0.oh0 + t0.curH + 1) : H;
    t0.curHIn = ihEnd0 - t0.ihBeg;
    IssueK3ContigIn<half>(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[0])), t0, 0U, x0Off, H, W);
    gmU[6] = static_cast<uint64_t>(t0.nc);
    gmU[7] = (static_cast<uint64_t>(static_cast<uint32_t>(t0.c)) << 32) | static_cast<uint32_t>(t0.oh0);
    gmU[8] = (static_cast<uint64_t>(static_cast<uint32_t>(t0.curH)) << 32) | static_cast<uint32_t>(t0.ihBeg);
    gmU[9] = static_cast<uint64_t>(static_cast<uint32_t>(t0.curHIn));
    uint32_t prevSlot = 0U;

    bool hasNext = true;
    curOh += hTile;
    if (curOh >= curOhEnd) {
        ++curT;
        if (curT < myTasks) {
            const int64_t tidx = taskStart + curT;
            const int64_t ncr = tidx / hBlocksAiv;
            curHb = static_cast<int32_t>(tidx - ncr * hBlocksAiv);
            curN = ncr / cAiv;
            curCRel = static_cast<int32_t>(ncr - curN * cAiv);
            curC = cAic + curCRel;
            curNc = curN * C + curC;
            curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
            curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);
        } else {
            hasNext = false;
        }
    }

    DavDupCount<half>(UbPtr<half>(x0Off), static_cast<half>(0), 16);
    DavDupCount<half>(UbPtr<half>(x1Off), static_cast<half>(0), 16);
    const int32_t maskWords = static_cast<int32_t>(maskBytes >> 1);
    DavDupCount<uint16_t>(UbPtr<uint16_t>(maskLOff), static_cast<uint16_t>(0xFFFFU), maskWords);
    DavDupCount<uint16_t>(UbPtr<uint16_t>(maskROff), static_cast<uint16_t>(0xFFFFU), maskWords);
    DavDupCount<uint16_t>(UbPtr<uint16_t>(andLOff), static_cast<uint16_t>(0xFFFFU), 32);

    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    UbPtr<uint16_t>(maskLOff)[0] = static_cast<uint16_t>(0x8000U);
    UbPtr<uint16_t>(maskROff)[0] = static_cast<uint16_t>(0xFFFEU);
    UbPtr<uint16_t>(andLOff)[0] = 0U;
    UbPtr<uint16_t>(andROff)[15] = 0U;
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
            nt.nc = curNc; nt.c = curC; nt.oh0 = curOh;
            nt.curH = (curOh + vHT <= curOhEnd) ? vHT : (curOhEnd - curOh);
            nt.ihBeg = (nt.oh0 > 0) ? (nt.oh0 - 1) : 0;
            const int32_t ihEnd = (nt.oh0 + nt.curH + 1 < vH) ? (nt.oh0 + nt.curH + 1) : vH;
            nt.curHIn = ihEnd - nt.ihBeg;
            IssueK3ContigIn<half>(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[0])),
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
                    const int32_t vCAic = static_cast<int32_t>(cfg[K3_NEED_TMP]);
                    const int32_t vCAiv = static_cast<int32_t>(cfg[K3_TMP_OFF]);
                    const int32_t vBaseH = static_cast<int32_t>(cfg[K3_BASE_H]);
                    const int32_t vRemH = static_cast<int32_t>(cfg[K3_REM_H]);
                    const int64_t tidx = static_cast<int64_t>(gmU[4]) + curT;
                    const int64_t ncr = tidx / vHB;
                    curHb = static_cast<int32_t>(tidx - ncr * vHB);
                    curN = ncr / vCAiv;
                    curCRel = static_cast<int32_t>(ncr - curN * vCAiv);
                    curC = vCAic + curCRel;
                    curNc = curN * vC + curC;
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
            DavIssueWBAligned<half, HAS_BIAS>(
                UbPtr<half>(cfg[K3_W_OFF]), reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[1])),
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
            __ubuf__ half* const xData = UbPtr<half>(xSOff + 32U);
            __ubuf__ half* const xShift = UbPtr<half>(cfg[K3_XSHIFT_OFF]);
            __ubuf__ half* const yBuf = UbPtr<half>((prevSlot == 0U) ? cfg[K3_Y0_OFF] : cfg[K3_Y1_OFF]);
            __ubuf__ float* const accBuf = UbPtr<float>(cfg[K3_ACC_OFF]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            const int32_t cRel = pC - cachedCStart;
            cfg[K3_W_CUR] = cfg[K3_W_OFF] + static_cast<uint32_t>(cRel * 18);
            if constexpr (HAS_BIAS) cfg[K3_B_CUR] = cfg[K3_B_OFF] + static_cast<uint32_t>(cRel * 4);
            __ubuf__ half* const wp = UbPtr<half>(cfg[K3_W_CUR]);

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

            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
            int32_t lastMask = outElems;
            float initVal = 0.0f;
            if constexpr (HAS_BIAS) initVal = *UbPtr<float>(cfg[K3_B_CUR]);
            vector_dup(accBuf, initVal, 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);

            const int32_t hA = pCurH >> 1;
            const int32_t hB = pCurH - hA;
            const bool use2Half = (hA >= 2) && (hA * vW >= 1024);

            for (int32_t col = 0; col < 3; ++col) {
                __ubuf__ half* srcBase = xData;
                int32_t wColOff = 1;
                if (col == 1) {
                    DavGatherMask<half>(xShift, UbPtr<half>(xSOff), UbPtr<void>(cfg[K3_MASKL_OFF]),
                                        static_cast<uint32_t>(planeElems + 16));
                    pipe_barrier(PIPE_V);
                    DavApplyVandBorder32B<half>(xShift, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDL_OFF]), false);
                    pipe_barrier(PIPE_V);
                    lastMask = -1;
                    srcBase = xShift;
                    wColOff = 0;
                } else if (col == 2) {
                    DavGatherMask<half>(xShift, xData, UbPtr<void>(cfg[K3_MASKR_OFF]),
                                        static_cast<uint32_t>(planeElems + 1));
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                    DavApplyVandBorder32B<half>(xShift, pCurHIn, vW, UbPtr<uint16_t>(cfg[K3_ANDR_OFF]), true);
                    pipe_barrier(PIPE_V);
                    lastMask = -1;
                    srcBase = xShift;
                    wColOff = 2;
                }

                if (use2Half) {
                    const int32_t eA = hA * vW;
                    const int32_t eB = hB * vW;
                    const int32_t eA0 = (hA - beg0) * vW;
                    const int32_t eB2 = (end2 - hA) * vW;
                    __ubuf__ float* const yA = accBuf;
                    __ubuf__ float* const yB = accBuf + eA;
                    const half w1 = wp[3 + wColOff];
                    const half w0 = wp[wColOff];
                    const half w2 = wp[6 + wColOff];

                    set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    DavAxpyMasked<half>(yA, srcBase + r01 * vW, w1);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    DavAxpyMasked<half>(yB, srcBase + (r01 + hA) * vW, w1);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eA));
                    DavAxpyMasked<half>(yA, srcBase + r02 * vW, w2);
                    if (eB != eA) set_vector_mask(0ULL, static_cast<uint64_t>(eB));
                    DavAxpyMasked<half>(yB, srcBase + (hA - beg0) * vW, w0);
                    if (eA0 != eB) set_vector_mask(0ULL, static_cast<uint64_t>(eA0));
                    DavAxpyMasked<half>(yA + beg0 * vW, srcBase, w0);
                    if (eB2 != eA0) set_vector_mask(0ULL, static_cast<uint64_t>(eB2));
                    DavAxpyMasked<half>(yB, srcBase + (r02 + hA) * vW, w2);
                    pipe_barrier(PIPE_V);
                    lastMask = eB2;
                } else {
                    if (outElems != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(outElems)); lastMask = outElems; }
                    DavAxpyMasked<half>(accBuf, srcBase + r01 * vW, wp[3 + wColOff]);
                    pipe_barrier(PIPE_V);

                    if (cnt0 > 0) {
                        if (cnt0 != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(cnt0)); lastMask = cnt0; }
                        DavAxpyMasked<half>(accBuf + beg0 * vW, srcBase, wp[wColOff]);
                        pipe_barrier(PIPE_V);
                    }
                    if (cnt2 > 0) {
                        if (cnt2 != lastMask) { set_vector_mask(0ULL, static_cast<uint64_t>(cnt2)); lastMask = cnt2; }
                        DavAxpyMasked<half>(accBuf, srcBase + r02 * vW, wp[6 + wColOff]);
                        pipe_barrier(PIPE_V);
                    }
                }
            }

            if (outElems != lastMask) set_vector_mask(0ULL, static_cast<uint64_t>(outElems));
            vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const int64_t pNc = static_cast<int64_t>(gmU[6]);
            const int64_t gmOutOff = (pNc * vH + pOh0) * vW;
            DavUbToGm<half>(reinterpret_cast<__gm__ half*>(static_cast<uintptr_t>(gmU[3])) + gmOutOff,
                            yBuf, 1U, static_cast<uint16_t>((outElems * 2) >> 5), 0U, 0U);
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

// =============================================================================
// AIV Entry: Phase 1 (Bulk Pre-build wToeplitz/wsZero/wsBias -> signal AIC ONCE/TWICE)
//         -> Phase 2 (Concurrent FP16 18U or 3U on c in [cAic, C)!)
// =============================================================================
template <bool HAS_BIAS>
__aicore__ inline void RunCubeMixAivWorker(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    GM_ADDR workspaceAddr, GM_ADDR tilingAddr)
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
    const int64_t usedAic = static_cast<int64_t>(td->usedCores);
    if (aicIdx >= usedAic) return;

    const int32_t N = td->N;
    const int32_t C = td->C;
    const int32_t H = td->H;
    const int32_t W = td->W;
    const int32_t hBlocks = td->hSplits;
    const int32_t cAic = td->guardStride;
    const int32_t maxNumCh = td->guardTail;
    const int32_t aivMode = td->fullWidth;
    const int32_t aivHTile = td->wOutTile;
    const int32_t aivHBlocks = td->padSp0;
    const int32_t aivWbBatch = static_cast<int32_t>(td->blockFactor);
    const int32_t aivBatchB = td->cTile;
    const uint32_t aivBufNum = (td->bufNum == 1U) ? 1U : 2U;

    const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
    const int64_t formerNum = static_cast<int64_t>(td->formerCores);
    const int64_t myTasks = (aicIdx < formerNum) ? (baseTasks + 1) : baseTasks;

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    // Phase 1: Bulk pre-build wToeplitz + wsZero + wsBias for paired AIC (ZERO wait_flag_dev!)
    if (myTasks > 0) {
        const int64_t taskStart = (aicIdx < formerNum)
            ? (aicIdx * (baseTasks + 1))
            : (formerNum * (baseTasks + 1) + (aicIdx - formerNum) * baseTasks);
        const int64_t tasksPerCh = static_cast<int64_t>(N) * static_cast<int64_t>(hBlocks);
        const int32_t cFirst = static_cast<int32_t>(taskStart / tasksPerCh);
        const int32_t cLast = static_cast<int32_t>((taskStart + myTasks - 1) / tasksPerCh);
        const int32_t numCh = cLast - cFirst + 1;

        const __gm__ half* const wGM = reinterpret_cast<const __gm__ half*>(wAddr);
        const __gm__ float* const bGM = reinterpret_cast<const __gm__ float*>(bAddr);
        const int64_t perAicWs = CubeF16HeteroPerAicWsBytes(maxNumCh, HAS_BIAS);
        __gm__ uint8_t* const userWs = reinterpret_cast<__gm__ uint8_t*>(AscendC::GetUserWorkspace(workspaceAddr));
        __gm__ uint8_t* const wsWBase = userWs + aicIdx * perAicWs;
        __gm__ uint8_t* const wsZero = wsWBase + static_cast<int64_t>(maxNumCh) * CUBE5_SLOT_BYTES;
        __gm__ uint8_t* const wsBiasBase = wsZero + CUBE5_ZERO_BYTES;

        // Vectorized Batched Phase-1 Toeplitz Weight Packing (~0.35 us vs 2.08-4.00 us scalar!):
        //   - Builds 16x16 tridiagonal Toeplitz fractals via PIPE_V (vector_dup + vand + vor)
        //   - Fires chIdx=0 immediately (CrossCoreSetFlag 4) for minimum AIC wakeup latency
        //   - Packs chIdx=1..numCh-1 in batches of up to 16 channels via ONE 2D copy_ubuf_to_gm!
        constexpr int32_t MAX_PACK_BATCH = 16;
        __ubuf__ uint16_t* const maskMain  = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0100U));
        __ubuf__ uint16_t* const maskSuper = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0300U));
        __ubuf__ uint16_t* const maskSub   = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0500U));
        __ubuf__ uint16_t* const tmp0 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0700U));
        __ubuf__ uint16_t* const tmp1 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0900U));
        __ubuf__ uint16_t* const tmp2 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0B00U));
        __ubuf__ uint16_t* const tmp3 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0D00U));
        __ubuf__ uint16_t* const tmp4 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x0F00U));
        __ubuf__ uint16_t* const tmp5 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x1100U));
        __ubuf__ half* const wBatchUb = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(0x1300U));
        __ubuf__ float* const bBatchUb = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(0x2500U));
        __ubuf__ half* const zeroUb = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(0x2900U));
        __ubuf__ float* const biasVecUb = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(0x3B00U));
        __ubuf__ uint16_t* const bBatchDst = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(0x4B00U));

        const int32_t maxSlots = (numCh > MAX_PACK_BATCH) ? MAX_PACK_BATCH : numCh;
        const uint8_t batchZeroReps = static_cast<uint8_t>(maxSlots * ((subIdx == 0) ? 10 : 8));
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(maskMain, static_cast<uint16_t>(0U), 6, 1, 1, 8, 0);
        vector_dup(bBatchDst, static_cast<uint16_t>(0U), batchZeroReps, 1, 1, 8, 0);
        if (subIdx == 1) {
            vector_dup(zeroUb, static_cast<half>(0), 18, 1, 1, 8, 0);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);

        constexpr int32_t MAX_WB = 256;
        int32_t cachedBeg = cFirst;
        const int32_t initCnt = (numCh > MAX_WB) ? MAX_WB : numCh;
        int32_t cachedEnd = cFirst + initCnt;
        copy_gm_to_ubuf_align_b16(wBatchUb, const_cast<__gm__ half*>(wGM + static_cast<int64_t>(cFirst) * 9),
                                  0, 1U, static_cast<uint32_t>(initCnt * 9 * 2), 0U, 0U, 0U, 0U);
        if constexpr (HAS_BIAS) {
            if (subIdx == 1) {
                copy_gm_to_ubuf_align_b32(bBatchUb, const_cast<__gm__ float*>(bGM + cFirst),
                                          0, 1U, static_cast<uint32_t>(initCnt * 4), 0U, 0U, 0U, 0U);
            }
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < 16; ++r) {
            maskMain[r * 16 + r] = static_cast<uint16_t>(0xFFFFU);
            if (r < 15) maskSuper[r * 16 + r + 1] = static_cast<uint16_t>(0xFFFFU);
            if (r > 0)  maskSub[r * 16 + r - 1] = static_cast<uint16_t>(0xFFFFU);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        const __ubuf__ uint16_t* const wBatchU16 = reinterpret_cast<const __ubuf__ uint16_t*>(wBatchUb);
        int32_t chStart = 0;
        #pragma clang loop unroll(disable)
        while (chStart < numCh) {
            const int32_t c0 = cFirst + chStart;
            if (c0 >= cachedEnd) {
                const int32_t remC = numCh - chStart;
                const int32_t cnt = (remC > MAX_WB) ? MAX_WB : remC;
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                copy_gm_to_ubuf_align_b16(wBatchUb, const_cast<__gm__ half*>(wGM + static_cast<int64_t>(c0) * 9),
                                          0, 1U, static_cast<uint32_t>(cnt * 9 * 2), 0U, 0U, 0U, 0U);
                if constexpr (HAS_BIAS) {
                    if (subIdx == 1) {
                        copy_gm_to_ubuf_align_b32(bBatchUb, const_cast<__gm__ float*>(bGM + c0),
                                                  0, 1U, static_cast<uint32_t>(cnt * 4), 0U, 0U, 0U, 0U);
                    }
                }
                cachedBeg = c0;
                cachedEnd = c0 + cnt;
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            }

            int32_t bCnt = 1;
            if (chStart > 0) {
                const int32_t remInCache = cachedEnd - c0;
                bCnt = numCh - chStart;
                if (bCnt > MAX_PACK_BATCH) bCnt = MAX_PACK_BATCH;
                if (bCnt > remInCache) bCnt = remInCache;
            }

            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

            set_vector_mask(~0ULL, ~0ULL);
            const int32_t cRel0 = c0 - cachedBeg;
            if (subIdx == 0) {
                #pragma clang loop unroll(disable)
                for (int32_t i = 0; i < bCnt; ++i) {
                    const __ubuf__ uint16_t* const wU = wBatchU16 + (cRel0 + i) * 9;
                    const uint16_t u00 = wU[0], u01 = wU[1], u02 = wU[2];
                    const uint16_t u10 = wU[3], u11 = wU[4], u12 = wU[5];
                    const uint16_t u20 = wU[6];
                    __ubuf__ uint16_t* const dstU = bBatchDst + i * 1280;
                    dstU[0 * 256 + 15] = u00;
                    dstU[1 * 256 + 15] = u10;
                    dstU[2 * 256 + 15] = u20;

                    vector_dup(tmp0, u00, 2, 1, 1, 8, 0);
                    vector_dup(tmp1, u01, 2, 1, 1, 8, 0);
                    vector_dup(tmp2, u02, 2, 1, 1, 8, 0);
                    vector_dup(tmp3, u10, 2, 1, 1, 8, 0);
                    vector_dup(tmp4, u11, 2, 1, 1, 8, 0);
                    vector_dup(tmp5, u12, 2, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    vand(tmp0, tmp0, maskSub,   2, 1, 1, 1, 8, 8, 8);
                    vand(tmp1, tmp1, maskMain,  2, 1, 1, 1, 8, 8, 8);
                    vand(tmp2, tmp2, maskSuper, 2, 1, 1, 1, 8, 8, 8);
                    vand(tmp3, tmp3, maskSub,   2, 1, 1, 1, 8, 8, 8);
                    vand(tmp4, tmp4, maskMain,  2, 1, 1, 1, 8, 8, 8);
                    vand(tmp5, tmp5, maskSuper, 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vor(tmp0, tmp0, tmp1, 2, 1, 1, 1, 8, 8, 8);
                    vor(tmp3, tmp3, tmp4, 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vor(dstU + 3 * 256, tmp0, tmp2, 2, 1, 1, 1, 8, 8, 8);
                    vor(dstU + 4 * 256, tmp3, tmp5, 2, 1, 1, 1, 8, 8, 8);
                    if (i + 1 < bCnt) pipe_barrier(PIPE_V);
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                __gm__ uint8_t* const wsSlot0 = wsWBase + static_cast<int64_t>(chStart) * CUBE5_SLOT_BYTES;
                copy_ubuf_to_gm(wsSlot0, reinterpret_cast<__ubuf__ void*>(bBatchDst),
                                0, static_cast<uint16_t>(bCnt), 80U, 0U, (bCnt > 1) ? 80U : 0U);
            } else {
                #pragma clang loop unroll(disable)
                for (int32_t i = 0; i < bCnt; ++i) {
                    const __ubuf__ uint16_t* const wU = wBatchU16 + (cRel0 + i) * 9;
                    const uint16_t u02 = wU[2], u12 = wU[5];
                    const uint16_t u20 = wU[6], u21 = wU[7], u22 = wU[8];
                    __ubuf__ uint16_t* const dstU = bBatchDst + i * 1024;
                    dstU[1 * 256 + 240] = u02;
                    dstU[2 * 256 + 240] = u12;
                    dstU[3 * 256 + 240] = u22;

                    vector_dup(tmp0, u20, 2, 1, 1, 8, 0);
                    vector_dup(tmp1, u21, 2, 1, 1, 8, 0);
                    vector_dup(tmp2, u22, 2, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    vand(tmp0, tmp0, maskSub,   2, 1, 1, 1, 8, 8, 8);
                    vand(tmp1, tmp1, maskMain,  2, 1, 1, 1, 8, 8, 8);
                    vand(tmp2, tmp2, maskSuper, 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vor(tmp0, tmp0, tmp1, 2, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vor(dstU, tmp0, tmp2, 2, 1, 1, 1, 8, 8, 8);
                    if (i + 1 < bCnt) pipe_barrier(PIPE_V);
                }
                if constexpr (HAS_BIAS) {
                    set_vector_mask(0ULL, ~0ULL);
                    #pragma clang loop unroll(disable)
                    for (int32_t i = 0; i < bCnt; ++i) {
                        float bv = bBatchUb[cRel0 + i];
                        vector_dup(biasVecUb + i * 64, bv, 1, 1, 1, 8, 0);
                    }
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                __gm__ uint8_t* const wsSlot0 = wsWBase + static_cast<int64_t>(chStart) * CUBE5_SLOT_BYTES;
                copy_ubuf_to_gm(wsSlot0 + 2560, reinterpret_cast<__ubuf__ void*>(bBatchDst),
                                0, static_cast<uint16_t>(bCnt), 64U, 0U, (bCnt > 1) ? 96U : 0U);
                if constexpr (HAS_BIAS) {
                    copy_ubuf_to_gm(wsBiasBase + static_cast<int64_t>(chStart) * CUBE5_BIAS_BYTES,
                                    reinterpret_cast<__ubuf__ void*>(biasVecUb),
                                    0, 1U, static_cast<uint16_t>(bCnt * 8), 0U, 0U);
                }
                if (chStart == 0) {
                    copy_ubuf_to_gm(wsZero, reinterpret_cast<__ubuf__ void*>(zeroUb), 0, 1U, 144U, 0U, 0U);
                }
            }

            if (chStart == 0) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(4U);
            }
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            chStart += bCnt;
        }

        if (numCh >= 2) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(5U);
        }

        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }

    // Phase 2: IMMEDIATELY execute 40-AIV FP16 18U or 3U on c in [cAic, C) CONCURRENTLY with 20-AIC!
    const int64_t numAiv = usedAic << 1;
    if (aivMode == 1) {
        RunF16HeteroAiv18U<HAS_BIAS>(
            xAddr, wAddr, bAddr, yAddr, N, C, H, W, cAic,
            aivWbBatch, aivBatchB, aivBufNum, rawIdx, numAiv);
    } else if (aivMode == 2) {
        RunF16HeteroAiv3U<HAS_BIAS>(
            xAddr, wAddr, bAddr, yAddr, N, C, H, W, cAic,
            aivHBlocks, aivHTile, aivWbBatch, rawIdx, numAiv);
    }
}

#endif // __DAV_C220_VEC__

#if defined(__DAV_C220_CUBE__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))

__aicore__ inline void ZeroL1RowBand16(
    __cbuf__ half* dstRowBase, __gm__ half* wsZero, int32_t totalStrips, int32_t curHPad)
{
    if (totalStrips <= 144) {
        copy_gm_to_cbuf(dstRowBase, wsZero, 0, static_cast<uint16_t>(totalStrips), 1U, 0U,
                        static_cast<uint16_t>(curHPad - 1), PAD_NONE);
    } else {
        #pragma clang loop unroll(disable)
        for (int32_t c1 = 0; c1 < totalStrips; ++c1) {
            copy_gm_to_cbuf(dstRowBase + c1 * curHPad * 16, wsZero, 0, 1U, 1U, 0U, 0U, PAD_NONE);
        }
    }
}

__aicore__ inline void ComputeBandOh(
    int32_t hb, int32_t H, int32_t baseH16, int32_t remH16,
    int32_t& ohBeg, int32_t& curH, int32_t& curHPad)
{
    const int32_t b16 = (hb < remH16)
        ? (hb * (baseH16 + 1))
        : (remH16 * (baseH16 + 1) + (hb - remH16) * baseH16);
    const int32_t r16 = (hb < remH16) ? (baseH16 + 1) : baseH16;
    ohBeg = b16 << 4;
    const int32_t ohEndRaw = ohBeg + (r16 << 4);
    const int32_t ohEnd = (ohEndRaw < H) ? ohEndRaw : H;
    curH = ohEnd - ohBeg;
    curHPad = ((curH + 15) & ~15) + 16;
}

__aicore__ inline void IssueX1DmaBand16(
    __cbuf__ half* xL1Base, __gm__ half* xPlaneGM, __gm__ half* wsZero,
    int32_t H, int32_t W, int32_t C1, int32_t ohBeg, int32_t curH, int32_t curHPad,
    bool needDynamicZero)
{
    const bool hasTop = (ohBeg > 0);
    const bool hasBot = (ohBeg + curH < H);
    if (hasTop && hasBot) {
        copy_gm_to_cbuf_multi_nd2nz_b16(xL1Base, xPlaneGM + static_cast<int64_t>(ohBeg - 1) * W, 0,
                                        1U, static_cast<uint16_t>(curH + 2), static_cast<uint16_t>(W),
                                        0U, static_cast<uint16_t>(W), static_cast<uint16_t>(curHPad), 1U, 0U);
    } else if (!hasTop && !hasBot) {
        copy_gm_to_cbuf_multi_nd2nz_b16(xL1Base + 16, xPlaneGM, 0,
                                        1U, static_cast<uint16_t>(curH), static_cast<uint16_t>(W),
                                        0U, static_cast<uint16_t>(W), static_cast<uint16_t>(curHPad), 1U, 0U);
    } else if (!hasTop) {
        if (needDynamicZero) ZeroL1RowBand16(xL1Base, wsZero, C1, curHPad);
        copy_gm_to_cbuf_multi_nd2nz_b16(xL1Base + 16, xPlaneGM, 0,
                                        1U, static_cast<uint16_t>(curH + 1), static_cast<uint16_t>(W),
                                        0U, static_cast<uint16_t>(W), static_cast<uint16_t>(curHPad), 1U, 0U);
    } else {
        if (needDynamicZero) ZeroL1RowBand16(xL1Base + (curH + 1) * 16, wsZero, C1, curHPad);
        copy_gm_to_cbuf_multi_nd2nz_b16(xL1Base, xPlaneGM + static_cast<int64_t>(ohBeg - 1) * W, 0,
                                        1U, static_cast<uint16_t>(curH + 1), static_cast<uint16_t>(W),
                                        0U, static_cast<uint16_t>(W), static_cast<uint16_t>(curHPad), 1U, 0U);
    }
}

// Ultra-lean zero-DIV, zero-ST_X30 fast path for W==64, H<=64, hBlocks==1 (TC12/TC14!)
template <bool HAS_BIAS>
__aicore__ inline void RunCubeMode0Fast(
    __gm__ half* xGM, __gm__ half* yGM, __gm__ uint8_t* wsBase,
    int32_t N, int32_t C, int32_t H, int32_t maxNumCh, int64_t taskStart, int64_t myTasks)
{
    const int32_t curMPad = (H + 15) & ~15;
    const int32_t curHPad = curMPad + 16;
    const uint8_t mFracs = static_cast<uint8_t>(curMPad >> 4);
    const uint32_t xSlotBytes = static_cast<uint32_t>(curHPad * 128);
    const int32_t colStep = curHPad * 16;
    const int64_t planeHW = static_cast<int64_t>(H) * 64LL;

    __gm__ uint8_t* const wsWBase = wsBase;
    __gm__ half* const wsZero = reinterpret_cast<__gm__ half*>(wsBase + static_cast<int64_t>(maxNumCh) * CUBE5_SLOT_BYTES);
    __gm__ uint8_t* const wsBiasBase = wsBase + static_cast<int64_t>(maxNumCh) * CUBE5_SLOT_BYTES + CUBE5_ZERO_BYTES;

    int32_t curC = static_cast<int32_t>(taskStart / N);
    int32_t curN = static_cast<int32_t>(taskStart - static_cast<int64_t>(curC) * N);

    int32_t pfC = curC;
    int32_t pfN = curN;
    const int32_t pfInit = (myTasks < 3) ? static_cast<int32_t>(myTasks) : 3;

    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < pfInit; ++p) {
        __cbuf__ half* const xDst = reinterpret_cast<__cbuf__ half*>(
            static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(p) * xSlotBytes));
        const int64_t nc = static_cast<int64_t>(pfN) * C + pfC;
        copy_gm_to_cbuf_multi_nd2nz_b16(xDst + 16, xGM + nc * planeHW, 0,
                                        1U, static_cast<uint16_t>(H), 64U,
                                        0U, 64U, static_cast<uint16_t>(curHPad), 1U, 0U);
        if (++pfN == N) { pfN = 0; ++pfC; }
    }

    int32_t lastC = -1;
    int32_t chIdx = 0;
    int32_t curBBuf = 0;

    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < myTasks; ++t) {
        if (curC != lastC) {
            const int32_t bBuf = chIdx & 1;
            const event_t evBL1 = (bBuf == 0) ? EVENT_ID6 : EVENT_ID7;
            const event_t evBM = (bBuf == 0) ? EVENT_ID2 : EVENT_ID3;
            if (chIdx >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
            if (chIdx == 0) wait_flag_dev(4U);
            else if (chIdx == 1) wait_flag_dev(5U);

            __gm__ half* const wsSlot = reinterpret_cast<__gm__ half*>(
                wsWBase + static_cast<int64_t>(chIdx) * CUBE5_SLOT_BYTES);
            __cbuf__ half* const bDstL1 = reinterpret_cast<__cbuf__ half*>(
                static_cast<uintptr_t>(CUBE5_L1_BASE + (bBuf ? 27U : 9U) * 512U));
            copy_gm_to_cbuf(bDstL1, wsSlot, 0, 1U, 144U, 0U, 0U, PAD_NONE);

            if constexpr (HAS_BIAS) {
                __cbuf__ void* const biasL1Dst = reinterpret_cast<__cbuf__ void*>(
                    static_cast<uintptr_t>(bBuf ? CUBE5_BIAS1_L1 : CUBE5_BIAS0_L1));
                __gm__ void* const wsBiasSrc = reinterpret_cast<__gm__ void*>(
                    wsBiasBase + static_cast<int64_t>(chIdx) * CUBE5_BIAS_BYTES);
                copy_gm_to_cbuf(biasL1Dst, wsBiasSrc, 0, 1U, 8U, 0U, 0U, PAD_NONE);
            }

            if (chIdx == 0) {
                __cbuf__ half* const bPadBase = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(CUBE5_L1_BASE));
                copy_gm_to_cbuf(bPadBase + 0 * 256,  wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                copy_gm_to_cbuf(bPadBase + 18 * 256, wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                copy_gm_to_cbuf(bPadBase + 36 * 256, wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                #pragma clang loop unroll(disable)
                for (int32_t b = 0; b < 4; ++b) {
                    __cbuf__ half* const bx = reinterpret_cast<__cbuf__ half*>(
                        static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(b) * xSlotBytes));
                    copy_gm_to_cbuf(bx, wsZero, 0, 4U, 1U, 0U, static_cast<uint16_t>(curHPad - 1), PAD_NONE);
                    copy_gm_to_cbuf(bx + (H + 1) * 16, wsZero, 0, 4U, 1U, 0U, static_cast<uint16_t>(curHPad - 1), PAD_NONE);
                }
                for (int32_t p = 0; p < pfInit; ++p) {
                    set_flag(PIPE_MTE2, PIPE_MTE1, CubeEv4(p));
                }
            }

            set_flag(PIPE_MTE2, PIPE_MTE1, evBL1);
            wait_flag(PIPE_MTE2, PIPE_MTE1, evBL1);

            if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, evBM);
            if constexpr (HAS_BIAS) {
                copy_cbuf_to_bt(bBuf ? 256ULL : 0ULL,
                                reinterpret_cast<__cbuf__ void*>(static_cast<uintptr_t>(bBuf ? CUBE5_BIAS1_L1 : CUBE5_BIAS0_L1)),
                                0U, 1U, 4U, 0U, 0U);
            }
            __cb__ half* const dstL0B = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(bBuf ? 32768U : 0U));
            #pragma clang loop unroll(disable)
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t shiftK1 = 3 * (s - 1);
                load_cbuf_to_cb(dstL0B + s * 256, bDstL1 - shiftK1 * 256, 0U, 12U, 1U, 3U, 0U, 0, inc);
            }
            set_flag(PIPE_MTE1, PIPE_M, evBM);
            wait_flag(PIPE_MTE1, PIPE_M, evBM);
            set_flag(PIPE_MTE1, PIPE_MTE2, evBL1);

            curBBuf = bBuf;
            lastC = curC;
            ++chIdx;
        }

        if (t + 3 < myTasks) {
            const int32_t nxSlot = static_cast<int32_t>((t + 3) & 3LL);
            const event_t evNx = CubeEv4(nxSlot);
            if (t >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, evNx);
            __cbuf__ half* const nxL1 = reinterpret_cast<__cbuf__ half*>(
                static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(nxSlot) * xSlotBytes));
            const int64_t pfNc = static_cast<int64_t>(pfN) * C + pfC;
            copy_gm_to_cbuf_multi_nd2nz_b16(nxL1 + 16, xGM + pfNc * planeHW, 0,
                                            1U, static_cast<uint16_t>(H), 64U,
                                            0U, 64U, static_cast<uint16_t>(curHPad), 1U, 0U);
            if (++pfN == N) { pfN = 0; ++pfC; }
            set_flag(PIPE_MTE2, PIPE_MTE1, evNx);
        }

        const int32_t slot4 = static_cast<int32_t>(t & 3LL);
        const event_t ev4 = CubeEv4(slot4);
        const event_t evA = ((t & 1LL) == 0LL) ? EVENT_ID0 : EVENT_ID1;

        wait_flag(PIPE_MTE2, PIPE_MTE1, ev4);
        if (t >= 2) wait_flag(PIPE_M, PIPE_MTE1, evA);

        __cbuf__ half* const xL1 = reinterpret_cast<__cbuf__ half*>(
            static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(slot4) * xSlotBytes));
        __ca__ half* const curL0A = reinterpret_cast<__ca__ half*>(
            static_cast<uintptr_t>(((t & 1LL) != 0LL) ? 32768U : 0U));

        #pragma clang loop unroll(disable)
        for (int32_t ci = 0; ci < 4; ++ci) {
            __cbuf__ half* const colPtr = xL1 + ci * colStep;
            const int32_t kBase = ci * 3;
            load_cbuf_to_ca(curL0A + (kBase + 0) * 256, colPtr,      0U, mFracs, 1U, 11U, 0U, 0, inc);
            load_cbuf_to_ca(curL0A + (kBase + 1) * 256, colPtr + 16, 0U, mFracs, 1U, 11U, 0U, 0, inc);
            load_cbuf_to_ca(curL0A + (kBase + 2) * 256, colPtr + 32, 0U, mFracs, 1U, 11U, 0U, 0, inc);
        }
        set_flag(PIPE_MTE1, PIPE_M, evA);
        set_flag(PIPE_MTE1, PIPE_MTE2, ev4);

        if (t >= 4) wait_flag(PIPE_FIX, PIPE_M, ev4);
        wait_flag(PIPE_MTE1, PIPE_M, evA);

        __cc__ float* const curL0C = reinterpret_cast<__cc__ float*>(
            static_cast<uintptr_t>(static_cast<uint32_t>(slot4) * 16384U));
        __cb__ half* const curL0B = reinterpret_cast<__cb__ half*>(
            static_cast<uintptr_t>(curBBuf ? 32768U : 0U));

        if constexpr (HAS_BIAS) {
            mad(curL0C, curL0A, curL0B, reinterpret_cast<__biasbuf__ void*>(curBBuf ? 256ULL : 0ULL),
                static_cast<uint16_t>(curMPad), 192U, 64U, static_cast<uint8_t>(0), false, true, false);
        } else {
            mad(curL0C, curL0A, curL0B,
                static_cast<uint16_t>(curMPad), 192U, 64U, static_cast<uint8_t>(0), false, false, true);
        }
        set_flag(PIPE_M, PIPE_MTE1, evA);
        set_flag(PIPE_M, PIPE_FIX, ev4);
        wait_flag(PIPE_M, PIPE_FIX, ev4);

        const int64_t curNc = static_cast<int64_t>(curN) * C + curC;
        copy_matrix_cc_to_gm(yGM + curNc * planeHW, curL0C, 0U,
                             64U, static_cast<uint16_t>(H),
                             64U, static_cast<uint16_t>(curMPad),
                             0U, QuantMode_t::F322F16, 0U, false, true);
        set_flag(PIPE_FIX, PIPE_M, ev4);

        int32_t nextN = curN + 1;
        int32_t nextC = curC;
        if (nextN == N) { nextN = 0; ++nextC; }
        if (t + 1 == myTasks || nextC != curC) {
            set_flag(PIPE_M, PIPE_MTE1, curBBuf ? EVENT_ID3 : EVENT_ID2);
        }
        curN = nextN;
        curC = nextC;
    }

    if (myTasks >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    if (myTasks >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    const int64_t fixDrain = (myTasks < 4) ? myTasks : 4;
    for (int64_t k = 0; k < fixDrain; ++k) {
        wait_flag(PIPE_FIX, PIPE_M, CubeEv4(static_cast<int32_t>(k)));
    }
    const int64_t xDrainStart = (myTasks > 4) ? (myTasks - 4) : 0;
    for (int64_t u = xDrainStart; u < myTasks; ++u) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv4(static_cast<int32_t>(u & 3LL)));
    }
    if (chIdx >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    if (chIdx >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
}

// Ultra-lean zero-DIV, zero-ST_X30 fast path for W==128 (C1==8), hBlocks==1 (TC14!)
template <bool HAS_BIAS>
__aicore__ inline void RunCubeMode1Fast(
    __gm__ half* xGM, __gm__ half* yGM, __gm__ uint8_t* wsBase,
    int32_t N, int32_t C, int32_t H, int32_t mTilePad, int32_t maxNumCh, int64_t taskStart, int64_t myTasks)
{
    const int32_t curHPad = ((H + 15) & ~15) + 16;
    const uint32_t xSlotBytes = static_cast<uint32_t>(CubeAicCeilAlign(8 * curHPad * 32, 512));
    const int32_t xRing = (4U * xSlotBytes + CUBE5_XL1_BASE <= 524288U) ? 4 : 2;
    const int32_t xMask = xRing - 1;
    const int32_t pfDist = xRing - 1;
    const int32_t pfInit = (myTasks < pfDist) ? static_cast<int32_t>(myTasks) : pfDist;
    const int32_t colStep = curHPad * 16;
    const int64_t planeHW = static_cast<int64_t>(H) * 128LL;

    __gm__ uint8_t* const wsWBase = wsBase;
    __gm__ half* const wsZero = reinterpret_cast<__gm__ half*>(wsBase + static_cast<int64_t>(maxNumCh) * CUBE5_SLOT_BYTES);
    __gm__ uint8_t* const wsBiasBase = wsBase + static_cast<int64_t>(maxNumCh) * CUBE5_SLOT_BYTES + CUBE5_ZERO_BYTES;

    __cb__ half* const l0b0 = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(0U));
    __cb__ half* const l0b1 = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(32768U));

    int32_t curC = static_cast<int32_t>(taskStart / N);
    int32_t curN = static_cast<int32_t>(taskStart - static_cast<int64_t>(curC) * N);
    int32_t pfC = curC;
    int32_t pfN = curN;

    #pragma clang loop unroll(disable)
    for (int32_t p = 0; p < pfInit; ++p) {
        __cbuf__ half* const xDst = reinterpret_cast<__cbuf__ half*>(
            static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(p) * xSlotBytes));
        const int64_t nc = static_cast<int64_t>(pfN) * C + pfC;
        copy_gm_to_cbuf_multi_nd2nz_b16(xDst + 16, xGM + nc * planeHW, 0,
                                        1U, static_cast<uint16_t>(H), 128U,
                                        0U, 128U, static_cast<uint16_t>(curHPad), 1U, 0U);
        if (++pfN == N) { pfN = 0; ++pfC; }
    }

    int32_t lastC = -1;
    int32_t chIdx = 0;
    int32_t curBBuf = 0;
    int32_t stripIter = 0;
    int32_t fixIter = 0;

    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < myTasks; ++t) {
        if (curC != lastC) {
            const int32_t bBuf = chIdx & 1;
            const event_t evBL1 = (bBuf == 0) ? EVENT_ID6 : EVENT_ID7;
            const event_t evBM = (bBuf == 0) ? EVENT_ID2 : EVENT_ID3;
            if (chIdx >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
            if (chIdx == 0) wait_flag_dev(4U);
            else if (chIdx == 1) wait_flag_dev(5U);

            __gm__ half* const wsSlot = reinterpret_cast<__gm__ half*>(
                wsWBase + static_cast<int64_t>(chIdx) * CUBE5_SLOT_BYTES);
            __cbuf__ half* const bDstL1 = reinterpret_cast<__cbuf__ half*>(
                static_cast<uintptr_t>(CUBE5_L1_BASE + (bBuf ? 27U : 9U) * 512U));
            copy_gm_to_cbuf(bDstL1, wsSlot, 0, 1U, 144U, 0U, 0U, PAD_NONE);

            if constexpr (HAS_BIAS) {
                __cbuf__ void* const biasL1Dst = reinterpret_cast<__cbuf__ void*>(
                    static_cast<uintptr_t>(bBuf ? CUBE5_BIAS1_L1 : CUBE5_BIAS0_L1));
                __gm__ void* const wsBiasSrc = reinterpret_cast<__gm__ void*>(
                    wsBiasBase + static_cast<int64_t>(chIdx) * CUBE5_BIAS_BYTES);
                copy_gm_to_cbuf(biasL1Dst, wsBiasSrc, 0, 1U, 8U, 0U, 0U, PAD_NONE);
            }

            if (chIdx == 0) {
                __cbuf__ half* const bPadBase = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(CUBE5_L1_BASE));
                copy_gm_to_cbuf(bPadBase + 0 * 256,  wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                copy_gm_to_cbuf(bPadBase + 18 * 256, wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                copy_gm_to_cbuf(bPadBase + 36 * 256, wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                #pragma clang loop unroll(disable)
                for (int32_t b = 0; b < xRing; ++b) {
                    __cbuf__ half* const bx = reinterpret_cast<__cbuf__ half*>(
                        static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(b) * xSlotBytes));
                    copy_gm_to_cbuf(bx, wsZero, 0, 8U, 1U, 0U, static_cast<uint16_t>(curHPad - 1), PAD_NONE);
                    copy_gm_to_cbuf(bx + (H + 1) * 16, wsZero, 0, 8U, 1U, 0U, static_cast<uint16_t>(curHPad - 1), PAD_NONE);
                }
                for (int32_t p = 0; p < pfInit; ++p) {
                    set_flag(PIPE_MTE2, PIPE_MTE1, CubeEv4(p));
                }
            }

            set_flag(PIPE_MTE2, PIPE_MTE1, evBL1);
            wait_flag(PIPE_MTE2, PIPE_MTE1, evBL1);

            if constexpr (HAS_BIAS) {
                if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, evBM);
                copy_cbuf_to_bt(bBuf ? 256ULL : 0ULL,
                                reinterpret_cast<__cbuf__ void*>(static_cast<uintptr_t>(bBuf ? CUBE5_BIAS1_L1 : CUBE5_BIAS0_L1)),
                                0U, 1U, 4U, 0U, 0U);
                set_flag(PIPE_MTE1, PIPE_M, evBM);
                wait_flag(PIPE_MTE1, PIPE_M, evBM);
            }
            if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
            #pragma clang loop unroll(disable)
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t shift0 = 3 * (s - 1);
                load_cbuf_to_cb(l0b0 + s * 256, bDstL1 - shift0 * 256, 0U, 15U, 1U, 3U, 0U, 0, inc);
            }
            #pragma clang loop unroll(disable)
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t shift1 = 3 * s;
                load_cbuf_to_cb(l0b1 + s * 256, bDstL1 - shift1 * 256, 0U, 15U, 1U, 3U, 0U, 0, inc);
            }
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
            set_flag(PIPE_MTE1, PIPE_MTE2, evBL1);

            curBBuf = bBuf;
            lastC = curC;
            ++chIdx;
        }

        if (t + pfDist < myTasks) {
            const int32_t nxSlot = static_cast<int32_t>((t + pfDist) & xMask);
            const event_t evNx = CubeEv4(nxSlot);
            if (t >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, evNx);
            __cbuf__ half* const nxL1 = reinterpret_cast<__cbuf__ half*>(
                static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(nxSlot) * xSlotBytes));
            const int64_t pfNc = static_cast<int64_t>(pfN) * C + pfC;
            copy_gm_to_cbuf_multi_nd2nz_b16(nxL1 + 16, xGM + pfNc * planeHW, 0,
                                            1U, static_cast<uint16_t>(H), 128U,
                                            0U, 128U, static_cast<uint16_t>(curHPad), 1U, 0U);
            if (++pfN == N) { pfN = 0; ++pfC; }
            set_flag(PIPE_MTE2, PIPE_MTE1, evNx);
        }

        const int32_t xSlot = static_cast<int32_t>(t & xMask);
        const event_t evX = CubeEv4(xSlot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, evX);

        __cbuf__ half* const xL1 = reinterpret_cast<__cbuf__ half*>(
            static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(xSlot) * xSlotBytes));
        const uint64_t curBtAddr = curBBuf ? 256ULL : 0ULL;
        const int64_t curNc = static_cast<int64_t>(curN) * C + curC;

        #pragma clang loop unroll(disable)
        for (int32_t m0 = 0; m0 < H; m0 += mTilePad) {
            const int32_t curM = (m0 + mTilePad <= H) ? mTilePad : (H - m0);
            const int32_t curMPad = (curM + 15) & ~15;
            const uint8_t mFracs = static_cast<uint8_t>(curMPad >> 4);
            const uint16_t mStartFrac = static_cast<uint16_t>(m0 >> 4);

            const int32_t cBuf = fixIter & 3;
            const event_t evC = CubeEv4(cBuf);
            if (fixIter >= 4) wait_flag(PIPE_FIX, PIPE_M, evC);
            __cc__ float* const curL0C = reinterpret_cast<__cc__ float*>(
                static_cast<uintptr_t>(static_cast<uint32_t>(cBuf) * 32768U));

            for (int32_t sPair = 0; sPair < 2; ++sPair) {
                const int32_t c1Beg = (sPair == 0) ? 0 : 3;
                __cb__ half* const curL0B = (sPair == 0) ? l0b0 : l0b1;
                const int32_t aBuf = stripIter & 1;
                const event_t evA = (aBuf == 0) ? EVENT_ID0 : EVENT_ID1;
                if (stripIter >= 2) wait_flag(PIPE_M, PIPE_MTE1, evA);
                __ca__ half* const curL0A = reinterpret_cast<__ca__ half*>(
                    static_cast<uintptr_t>(aBuf ? 32768U : 0U));

                #pragma clang loop unroll(disable)
                for (int32_t ci = 0; ci < 5; ++ci) {
                    __cbuf__ half* const colPtr = xL1 + (c1Beg + ci) * colStep;
                    const int32_t kBase = ci * 3;
                    load_cbuf_to_ca(curL0A + (kBase + 0) * 256, colPtr,      mStartFrac, mFracs, 1U, 14U, 0U, 0, inc);
                    load_cbuf_to_ca(curL0A + (kBase + 1) * 256, colPtr + 16, mStartFrac, mFracs, 1U, 14U, 0U, 0, inc);
                    load_cbuf_to_ca(curL0A + (kBase + 2) * 256, colPtr + 32, mStartFrac, mFracs, 1U, 14U, 0U, 0, inc);
                }
                set_flag(PIPE_MTE1, PIPE_M, evA);
                wait_flag(PIPE_MTE1, PIPE_M, evA);

                __cc__ float* const l0cDst = curL0C + (sPair * 4) * curMPad * 16;
                if constexpr (HAS_BIAS) {
                    mad(l0cDst, curL0A, curL0B, reinterpret_cast<__biasbuf__ void*>(curBtAddr),
                        static_cast<uint16_t>(curMPad), 240U, 64U, static_cast<uint8_t>(0), false, true, false);
                } else {
                    mad(l0cDst, curL0A, curL0B,
                        static_cast<uint16_t>(curMPad), 240U, 64U, static_cast<uint8_t>(0), false, false, true);
                }
                set_flag(PIPE_M, PIPE_MTE1, evA);
                ++stripIter;
            }

            set_flag(PIPE_M, PIPE_FIX, evC);
            wait_flag(PIPE_M, PIPE_FIX, evC);

            const int64_t gmOutOff = (curNc * H + m0) * 128LL;
            copy_matrix_cc_to_gm(yGM + gmOutOff, curL0C, 0U,
                                 128U, static_cast<uint16_t>(curM),
                                 128U, static_cast<uint16_t>(curMPad),
                                 0U, QuantMode_t::F322F16, 0U, false, true);
            set_flag(PIPE_FIX, PIPE_M, evC);
            ++fixIter;
        }

        set_flag(PIPE_MTE1, PIPE_MTE2, evX);
        int32_t nextN = curN + 1;
        int32_t nextC = curC;
        if (nextN == N) { nextN = 0; ++nextC; }
        if (t + 1 == myTasks || nextC != curC) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
            if constexpr (HAS_BIAS) set_flag(PIPE_M, PIPE_MTE1, curBBuf ? EVENT_ID3 : EVENT_ID2);
        }
        curN = nextN;
        curC = nextC;
    }

    if (stripIter >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    if (stripIter >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    if constexpr (HAS_BIAS) {
        if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    const int32_t fixDrain = (fixIter < 4) ? fixIter : 4;
    for (int32_t k = 0; k < fixDrain; ++k) {
        wait_flag(PIPE_FIX, PIPE_M, CubeEv4(k));
    }
    const int64_t xDrainStart = (myTasks > xRing) ? (myTasks - xRing) : 0;
    for (int64_t u = xDrainStart; u < myTasks; ++u) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv4(static_cast<int32_t>(u & xMask)));
    }
    if (chIdx >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    if (chIdx >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
}

template <bool HAS_BIAS>
__aicore__ inline void RunCubeMixAicWorker(
    GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR workspaceAddr, GM_ADDR tilingAddr)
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
    const int32_t hBlocks = td->hSplits;
    const int32_t mTilePad = td->hOutTile;
    const int32_t curHMaxPad = td->guardCols;
    const int32_t maxNumCh = td->guardTail;
    const int32_t C1 = (W + 15) >> 4;

    __gm__ half* const xGM = reinterpret_cast<__gm__ half*>(xAddr);
    __gm__ half* const yGM = reinterpret_cast<__gm__ half*>(yAddr);
    const int64_t perAicWs = CubeF16HeteroPerAicWsBytes(maxNumCh, HAS_BIAS);
    __gm__ uint8_t* const userWs = reinterpret_cast<__gm__ uint8_t*>(AscendC::GetUserWorkspace(workspaceAddr));
    __gm__ uint8_t* const wsBase = userWs + aicIdx * perAicWs;

    set_nd_para(1ULL);

    if (C1 == 4 && hBlocks == 1 && H <= 64) {
        RunCubeMode0Fast<HAS_BIAS>(xGM, yGM, wsBase, N, C, H, maxNumCh, taskStart, myTasks);
        return;
    }
    if (C1 == 8 && hBlocks == 1) {
        RunCubeMode1Fast<HAS_BIAS>(xGM, yGM, wsBase, N, C, H, mTilePad, maxNumCh, taskStart, myTasks);
        return;
    }

    const int32_t H16 = (H + 15) >> 4;
    const int32_t baseH16 = H16 / hBlocks;
    const int32_t remH16 = H16 % hBlocks;
    const int32_t tasksPerCh = N * hBlocks;
    const int64_t planeHW = static_cast<int64_t>(H) * W;

    const uint32_t xSlotBytes = static_cast<uint32_t>(CubeAicCeilAlign(C1 * curHMaxPad * 32, 512));
    const int32_t xRing = (4U * xSlotBytes + CUBE5_XL1_BASE <= 524288U) ? 4 : 2;
    const int32_t xMask = xRing - 1;
    const int32_t pfDist = xRing - 1;
    const int32_t pfInit = (myTasks < pfDist) ? static_cast<int32_t>(myTasks) : pfDist;
    const int32_t l0bMode = (C1 == 4) ? 0 : ((C1 == 8) ? 1 : 2);

    __gm__ uint8_t* const wsWBase = wsBase;
    __gm__ half* const wsZero = reinterpret_cast<__gm__ half*>(wsBase + static_cast<int64_t>(maxNumCh) * CUBE5_SLOT_BYTES);
    __gm__ uint8_t* const wsBiasBase = wsBase + static_cast<int64_t>(maxNumCh) * CUBE5_SLOT_BYTES + CUBE5_ZERO_BYTES;

    __cb__ half* const l0b0 = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(0U));
    __cb__ half* const l0b1 = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(32768U));

    int32_t curC = static_cast<int32_t>(taskStart / tasksPerCh);
    int32_t remInit = static_cast<int32_t>(taskStart - static_cast<int64_t>(curC) * tasksPerCh);
    int32_t curN = remInit / hBlocks;
    int32_t curHb = remInit - curN * hBlocks;
    int32_t pfC = curC, pfN = curN, pfHb = curHb;

    int32_t oh0Beg, oh0H, oh0Pad;
    {
        const int64_t nc0 = static_cast<int64_t>(pfN) * C + pfC;
        ComputeBandOh(pfHb, H, baseH16, remH16, oh0Beg, oh0H, oh0Pad);
        const bool hasTop0 = (oh0Beg > 0);
        const bool hasBot0 = (oh0Beg + oh0H < H);
        const int32_t rows0 = oh0H + (hasTop0 ? 1 : 0) + (hasBot0 ? 1 : 0);
        __cbuf__ half* const x0Base = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(CUBE5_XL1_BASE));
        __cbuf__ half* const dst0 = hasTop0 ? x0Base : (x0Base + 16);
        __gm__ half* const src0 = xGM + nc0 * planeHW + static_cast<int64_t>(hasTop0 ? (oh0Beg - 1) : 0) * W;
        copy_gm_to_cbuf_multi_nd2nz_b16(dst0, src0, 0,
                                        1U, static_cast<uint16_t>(rows0), static_cast<uint16_t>(W),
                                        0U, static_cast<uint16_t>(W), static_cast<uint16_t>(oh0Pad), 1U, 0U);
        if (++pfHb == hBlocks) { pfHb = 0; if (++pfN == N) { pfN = 0; ++pfC; } }
    }

    int32_t lastC = -1;
    int32_t chIdx = 0;
    int32_t curBBuf = 0;
    int32_t stripIter = 0;
    int32_t edgeIter = 0;
    int32_t fixIter = 0;

    for (int64_t t = 0; t < myTasks; ++t) {
        const int64_t nc = static_cast<int64_t>(curN) * C + curC;
        const int32_t xSlot = static_cast<int32_t>(t & xMask);
        int32_t ohBeg, curH, curHPad;
        ComputeBandOh(curHb, H, baseH16, remH16, ohBeg, curH, curHPad);

        int32_t nxHb = curHb + 1;
        int32_t nxN = curN;
        int32_t nxC = curC;
        if (nxHb == hBlocks) {
            nxHb = 0;
            if (++nxN == N) { nxN = 0; ++nxC; }
        }

        if (curC != lastC) {
            const int32_t bBuf = chIdx & 1;
            const event_t evBL1 = (bBuf == 0) ? EVENT_ID6 : EVENT_ID7;
            const event_t evBM = (bBuf == 0) ? EVENT_ID2 : EVENT_ID3;
            if (chIdx >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
            if (chIdx == 0) wait_flag_dev(4U);
            else if (chIdx == 1) wait_flag_dev(5U);

            __gm__ half* const wsSlot = reinterpret_cast<__gm__ half*>(
                wsWBase + static_cast<int64_t>(chIdx) * CUBE5_SLOT_BYTES);
            __cbuf__ half* const bDstL1 = reinterpret_cast<__cbuf__ half*>(
                static_cast<uintptr_t>(CUBE5_L1_BASE + (bBuf ? 27U : 9U) * 512U));
            copy_gm_to_cbuf(bDstL1, wsSlot, 0, 1U, 144U, 0U, 0U, PAD_NONE);

            if constexpr (HAS_BIAS) {
                __cbuf__ void* const biasL1Dst = reinterpret_cast<__cbuf__ void*>(
                    static_cast<uintptr_t>(bBuf ? CUBE5_BIAS1_L1 : CUBE5_BIAS0_L1));
                __gm__ void* const wsBiasSrc = reinterpret_cast<__gm__ void*>(
                    wsBiasBase + static_cast<int64_t>(chIdx) * CUBE5_BIAS_BYTES);
                copy_gm_to_cbuf(biasL1Dst, wsBiasSrc, 0, 1U, 8U, 0U, 0U, PAD_NONE);
            }

            if (chIdx == 0) {
                __cbuf__ half* const bPadBase = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(CUBE5_L1_BASE));
                copy_gm_to_cbuf(bPadBase + 0 * 256,  wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                copy_gm_to_cbuf(bPadBase + 18 * 256, wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                copy_gm_to_cbuf(bPadBase + 36 * 256, wsZero, 0, 1U, 144U, 0U, 0U, PAD_NONE);
                if (hBlocks == 1) {
                    for (int32_t b = 0; b < xRing; ++b) {
                        __cbuf__ half* const bx = reinterpret_cast<__cbuf__ half*>(
                            static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(b) * xSlotBytes));
                        ZeroL1RowBand16(bx, wsZero, C1, oh0Pad);
                        ZeroL1RowBand16(bx + (H + 1) * 16, wsZero, C1, oh0Pad);
                    }
                } else {
                    __cbuf__ half* const x0Base = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(CUBE5_XL1_BASE));
                    if (oh0Beg == 0) ZeroL1RowBand16(x0Base, wsZero, C1, oh0Pad);
                    if (oh0Beg + oh0H == H) ZeroL1RowBand16(x0Base + (oh0H + 1) * 16, wsZero, C1, oh0Pad);
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                for (int32_t b = 1; b < pfInit; ++b) {
                    int32_t pOhBeg, pH, pHPad;
                    ComputeBandOh(pfHb, H, baseH16, remH16, pOhBeg, pH, pHPad);
                    const int64_t pfNc = static_cast<int64_t>(pfN) * C + pfC;
                    __cbuf__ half* const bx = reinterpret_cast<__cbuf__ half*>(
                        static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(b) * xSlotBytes));
                    IssueX1DmaBand16(bx, xGM + pfNc * planeHW, wsZero, H, W, C1, pOhBeg, pH, pHPad, (hBlocks > 1));
                    if (++pfHb == hBlocks) { pfHb = 0; if (++pfN == N) { pfN = 0; ++pfC; } }
                    set_flag(PIPE_MTE2, PIPE_MTE1, CubeEv4(b));
                }
            }

            set_flag(PIPE_MTE2, PIPE_MTE1, evBL1);
            wait_flag(PIPE_MTE2, PIPE_MTE1, evBL1);

            const uint32_t biasL1Addr = bBuf ? CUBE5_BIAS1_L1 : CUBE5_BIAS0_L1;

            if (l0bMode == 0) {
                if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, evBM);
                if constexpr (HAS_BIAS) {
                    copy_cbuf_to_bt(bBuf ? 256ULL : 0ULL,
                                    reinterpret_cast<__cbuf__ void*>(static_cast<uintptr_t>(biasL1Addr)),
                                    0U, 1U, 4U, 0U, 0U);
                }
                __cb__ half* const dstL0B = (bBuf == 0) ? l0b0 : l0b1;
                #pragma clang loop unroll(disable)
                for (int32_t s = 0; s < 4; ++s) {
                    const int32_t shiftK1 = 3 * (s - 1);
                    load_cbuf_to_cb(dstL0B + s * 256, bDstL1 - shiftK1 * 256, 0U, 12U, 1U, 3U, 0U, 0, inc);
                }
                set_flag(PIPE_MTE1, PIPE_M, evBM);
                wait_flag(PIPE_MTE1, PIPE_M, evBM);
                set_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
            } else {
                if constexpr (HAS_BIAS) {
                    if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, evBM);
                    copy_cbuf_to_bt(bBuf ? 256ULL : 0ULL,
                                    reinterpret_cast<__cbuf__ void*>(static_cast<uintptr_t>(biasL1Addr)),
                                    0U, 1U, 4U, 0U, 0U);
                    set_flag(PIPE_MTE1, PIPE_M, evBM);
                    wait_flag(PIPE_MTE1, PIPE_M, evBM);
                }
                if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                if (l0bMode == 1) {
                    #pragma clang loop unroll(disable)
                    for (int32_t s = 0; s < 4; ++s) {
                        const int32_t shift0 = 3 * (s - 1);
                        load_cbuf_to_cb(l0b0 + s * 256, bDstL1 - shift0 * 256, 0U, 15U, 1U, 3U, 0U, 0, inc);
                    }
                    #pragma clang loop unroll(disable)
                    for (int32_t s = 0; s < 4; ++s) {
                        const int32_t shift1 = 3 * s;
                        load_cbuf_to_cb(l0b1 + s * 256, bDstL1 - shift1 * 256, 0U, 15U, 1U, 3U, 0U, 0, inc);
                    }
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                    set_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
                } else {
                    __cb__ half* const l0bLeft  = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(23040U));
                    __cb__ half* const l0bRight = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(41472U));
                    const int32_t rS = ((C1 % 3) == 0) ? 3 : (C1 % 3);
                    const uint8_t rKFracs = static_cast<uint8_t>((rS + 1) * 3);
                    const uint16_t rGapB = static_cast<uint16_t>(rS - 1);
                    #pragma clang loop unroll(disable)
                    for (int32_t s = 0; s < 3; ++s) {
                        load_cbuf_to_cb(l0b0 + s * 256, bDstL1 - (3 * s) * 256, 0U, 15U, 1U, 2U, 0U, 0, inc);
                    }
                    #pragma clang loop unroll(disable)
                    for (int32_t s = 0; s < 3; ++s) {
                        load_cbuf_to_cb(l0bLeft + s * 256, bDstL1 - (3 * (s - 1)) * 256, 0U, 12U, 1U, 2U, 0U, 0, inc);
                    }
                    #pragma clang loop unroll(disable)
                    for (int32_t s = 0; s < rS; ++s) {
                        load_cbuf_to_cb(l0bRight + s * 256, bDstL1 - (3 * s) * 256, 0U, rKFracs, 1U, rGapB, 0U, 0, inc);
                    }
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                    set_flag(PIPE_MTE1, PIPE_MTE2, evBL1);
                }
            }

            curBBuf = bBuf;
            lastC = curC;
            chIdx++;
        }

        if (t + pfDist < myTasks) {
            const int32_t nxSlot = static_cast<int32_t>((t + pfDist) & xMask);
            const event_t evNx = CubeEv4(nxSlot);
            if (t >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, evNx);
            const int64_t pfNc = static_cast<int64_t>(pfN) * C + pfC;
            int32_t nxOhBeg, nxH, nxHPad;
            ComputeBandOh(pfHb, H, baseH16, remH16, nxOhBeg, nxH, nxHPad);
            __cbuf__ half* const nxL1 = reinterpret_cast<__cbuf__ half*>(
                static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(nxSlot) * xSlotBytes));
            IssueX1DmaBand16(nxL1, xGM + pfNc * planeHW, wsZero,
                             H, W, C1, nxOhBeg, nxH, nxHPad, (hBlocks > 1));
            if (++pfHb == hBlocks) { pfHb = 0; if (++pfN == N) { pfN = 0; ++pfC; } }
            set_flag(PIPE_MTE2, PIPE_MTE1, evNx);
        }

        const event_t evX = CubeEv4(xSlot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, evX);

        __cbuf__ half* const xL1 = reinterpret_cast<__cbuf__ half*>(
            static_cast<uintptr_t>(CUBE5_XL1_BASE + static_cast<uint32_t>(xSlot) * xSlotBytes));
        const uint64_t curBtAddr = curBBuf ? 256ULL : 0ULL;

        if (l0bMode == 0) {
            __cb__ half* const curL0B = (curBBuf == 0) ? l0b0 : l0b1;
            for (int32_t m0 = 0; m0 < curH; m0 += mTilePad) {
                const int32_t curM = (m0 + mTilePad <= curH) ? mTilePad : (curH - m0);
                const int32_t curMPad = (curM + 15) & ~15;
                const uint8_t mFracs = static_cast<uint8_t>(curMPad >> 4);
                const uint16_t mStartFrac = static_cast<uint16_t>(m0 >> 4);

                const int32_t cBuf = fixIter & 3;
                const event_t evC = CubeEv4(cBuf);
                if (fixIter >= 4) wait_flag(PIPE_FIX, PIPE_M, evC);
                __cc__ float* const curL0C = reinterpret_cast<__cc__ float*>(
                    static_cast<uintptr_t>(static_cast<uint32_t>(cBuf) * 16384U));

                const int32_t aBuf = stripIter & 1;
                const event_t evA = (aBuf == 0) ? EVENT_ID0 : EVENT_ID1;
                if (stripIter >= 2) wait_flag(PIPE_M, PIPE_MTE1, evA);
                __ca__ half* const curL0A = reinterpret_cast<__ca__ half*>(
                    static_cast<uintptr_t>(aBuf ? 32768U : 0U));

                #pragma clang loop unroll(disable)
                for (int32_t ci = 0; ci < 4; ++ci) {
                    const int32_t colOff = ci * curHPad * 16;
                    const int32_t kBase = ci * 3;
                    load_cbuf_to_ca(curL0A + (kBase + 0) * 256, xL1 + colOff,      mStartFrac, mFracs, 1U, 11U, 0U, 0, inc);
                    load_cbuf_to_ca(curL0A + (kBase + 1) * 256, xL1 + colOff + 16, mStartFrac, mFracs, 1U, 11U, 0U, 0, inc);
                    load_cbuf_to_ca(curL0A + (kBase + 2) * 256, xL1 + colOff + 32, mStartFrac, mFracs, 1U, 11U, 0U, 0, inc);
                }
                set_flag(PIPE_MTE1, PIPE_M, evA);
                wait_flag(PIPE_MTE1, PIPE_M, evA);

                if constexpr (HAS_BIAS) {
                    mad(curL0C, curL0A, curL0B, reinterpret_cast<__biasbuf__ void*>(curBtAddr),
                        static_cast<uint16_t>(curMPad), 192U, 64U, static_cast<uint8_t>(0), false, true, false);
                } else {
                    mad(curL0C, curL0A, curL0B,
                        static_cast<uint16_t>(curMPad), 192U, 64U, static_cast<uint8_t>(0), false, false, true);
                }
                set_flag(PIPE_M, PIPE_MTE1, evA);
                stripIter++;

                set_flag(PIPE_M, PIPE_FIX, evC);
                wait_flag(PIPE_M, PIPE_FIX, evC);

                const int64_t gmOutOff = ((nc * H + (ohBeg + m0)) * W);
                copy_matrix_cc_to_gm(yGM + gmOutOff, curL0C, 0U,
                                     64U, static_cast<uint16_t>(curM),
                                     64U, static_cast<uint16_t>(curMPad),
                                     0U, QuantMode_t::F322F16, 0U, false, true);
                set_flag(PIPE_FIX, PIPE_M, evC);
                fixIter++;
            }
        } else if (l0bMode == 1) {
            for (int32_t m0 = 0; m0 < curH; m0 += mTilePad) {
                const int32_t curM = (m0 + mTilePad <= curH) ? mTilePad : (curH - m0);
                const int32_t curMPad = (curM + 15) & ~15;
                const uint8_t mFracs = static_cast<uint8_t>(curMPad >> 4);
                const uint16_t mStartFrac = static_cast<uint16_t>(m0 >> 4);

                const int32_t cBuf = fixIter & 3;
                const event_t evC = CubeEv4(cBuf);
                if (fixIter >= 4) wait_flag(PIPE_FIX, PIPE_M, evC);
                __cc__ float* const curL0C = reinterpret_cast<__cc__ float*>(
                    static_cast<uintptr_t>(static_cast<uint32_t>(cBuf) * 32768U));

                for (int32_t sPair = 0; sPair < 2; ++sPair) {
                    const int32_t c1Beg = (sPair == 0) ? 0 : 3;
                    __cb__ half* const curL0B = (sPair == 0) ? l0b0 : l0b1;
                    const int32_t aBuf = stripIter & 1;
                    const event_t evA = (aBuf == 0) ? EVENT_ID0 : EVENT_ID1;
                    if (stripIter >= 2) wait_flag(PIPE_M, PIPE_MTE1, evA);
                    __ca__ half* const curL0A = reinterpret_cast<__ca__ half*>(
                        static_cast<uintptr_t>(aBuf ? 32768U : 0U));

                    #pragma clang loop unroll(disable)
                    for (int32_t ci = 0; ci < 5; ++ci) {
                        const int32_t colOff = (c1Beg + ci) * curHPad * 16;
                        const int32_t kBase = ci * 3;
                        load_cbuf_to_ca(curL0A + (kBase + 0) * 256, xL1 + colOff,      mStartFrac, mFracs, 1U, 14U, 0U, 0, inc);
                        load_cbuf_to_ca(curL0A + (kBase + 1) * 256, xL1 + colOff + 16, mStartFrac, mFracs, 1U, 14U, 0U, 0, inc);
                        load_cbuf_to_ca(curL0A + (kBase + 2) * 256, xL1 + colOff + 32, mStartFrac, mFracs, 1U, 14U, 0U, 0, inc);
                    }
                    set_flag(PIPE_MTE1, PIPE_M, evA);
                    wait_flag(PIPE_MTE1, PIPE_M, evA);

                    __cc__ float* const l0cDst = curL0C + (sPair * 4) * curMPad * 16;
                    if constexpr (HAS_BIAS) {
                        mad(l0cDst, curL0A, curL0B, reinterpret_cast<__biasbuf__ void*>(curBtAddr),
                            static_cast<uint16_t>(curMPad), 240U, 64U, static_cast<uint8_t>(0), false, true, false);
                    } else {
                        mad(l0cDst, curL0A, curL0B,
                            static_cast<uint16_t>(curMPad), 240U, 64U, static_cast<uint8_t>(0), false, false, true);
                    }
                    set_flag(PIPE_M, PIPE_MTE1, evA);
                    stripIter++;
                }

                set_flag(PIPE_M, PIPE_FIX, evC);
                wait_flag(PIPE_M, PIPE_FIX, evC);

                const int64_t gmOutOff = ((nc * H + (ohBeg + m0)) * W);
                copy_matrix_cc_to_gm(yGM + gmOutOff, curL0C, 0U,
                                     128U, static_cast<uint16_t>(curM),
                                     128U, static_cast<uint16_t>(curMPad),
                                     0U, QuantMode_t::F322F16, 0U, false, true);
                set_flag(PIPE_FIX, PIPE_M, evC);
                fixIter++;
            }
        } else {
            __cb__ half* const l0bLeft  = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(23040U));
            __cb__ half* const l0bRight = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(41472U));
            for (int32_t m0 = 0; m0 < curH; m0 += mTilePad) {
                const int32_t curM = (m0 + mTilePad <= curH) ? mTilePad : (curH - m0);
                const int32_t curMPad = (curM + 15) & ~15;
                const uint8_t mFracs = static_cast<uint8_t>(curMPad >> 4);
                const uint16_t mStartFrac = static_cast<uint16_t>(m0 >> 4);
                int32_t maxFixStrips = 65536 / (curMPad * 64);
                if (maxFixStrips >= 3) maxFixStrips = (maxFixStrips / 3) * 3;
                if (maxFixStrips > C1) maxFixStrips = C1;
                if (maxFixStrips < 1) maxFixStrips = 1;

                for (int32_t fixNb0 = 0; fixNb0 < C1; fixNb0 += maxFixStrips) {
                    const int32_t fixEnd = (fixNb0 + maxFixStrips <= C1) ? (fixNb0 + maxFixStrips) : C1;
                    const int32_t cBuf = fixIter & 1;
                    const event_t evC = (cBuf == 0) ? EVENT_ID0 : EVENT_ID1;
                    if (fixIter >= 2) wait_flag(PIPE_FIX, PIPE_M, evC);
                    __cc__ float* const curL0C = reinterpret_cast<__cc__ float*>(
                        static_cast<uintptr_t>(cBuf ? 65536U : 0U));

                    for (int32_t nb0 = fixNb0; nb0 < fixEnd; ) {
                        int32_t nS = fixEnd - nb0;
                        if (nS > 3) nS = 3;
                        const bool isLeft = (nb0 == 0);
                        const bool isRight = (nb0 + nS == C1);
                        const int32_t c1Beg = isLeft ? 0 : (nb0 - 1);
                        const int32_t nC1 = isLeft ? 4 : (isRight ? (nS + 1) : 5);
                        const int32_t kFracs = nC1 * 3;
                        const uint16_t kExt = static_cast<uint16_t>(kFracs << 4);
                        const uint16_t nExt = static_cast<uint16_t>(nS << 4);
                        const uint16_t dstGapA = static_cast<uint16_t>(kFracs - 1);
                        __cb__ half* const curL0B = isLeft ? l0bLeft : (isRight ? l0bRight : l0b0);

                        const int32_t aBuf = stripIter & 1;
                        const event_t evA = (aBuf == 0) ? EVENT_ID0 : EVENT_ID1;
                        if (stripIter >= 2) wait_flag(PIPE_M, PIPE_MTE1, evA);
                        __ca__ half* const curL0A = reinterpret_cast<__ca__ half*>(
                            static_cast<uintptr_t>(aBuf ? 32768U : 0U));

                        #pragma clang loop unroll(disable)
                        for (int32_t ci = 0; ci < nC1; ++ci) {
                            const int32_t colOff = (c1Beg + ci) * curHPad * 16;
                            const int32_t kBase = ci * 3;
                            load_cbuf_to_ca(curL0A + (kBase + 0) * 256, xL1 + colOff,      mStartFrac, mFracs, 1U, dstGapA, 0U, 0, inc);
                            load_cbuf_to_ca(curL0A + (kBase + 1) * 256, xL1 + colOff + 16, mStartFrac, mFracs, 1U, dstGapA, 0U, 0, inc);
                            load_cbuf_to_ca(curL0A + (kBase + 2) * 256, xL1 + colOff + 32, mStartFrac, mFracs, 1U, dstGapA, 0U, 0, inc);
                        }
                        set_flag(PIPE_MTE1, PIPE_M, evA);
                        wait_flag(PIPE_MTE1, PIPE_M, evA);

                        __cc__ float* const l0cDst = curL0C + (nb0 - fixNb0) * curMPad * 16;
                        if constexpr (HAS_BIAS) {
                            mad(l0cDst, curL0A, curL0B, reinterpret_cast<__biasbuf__ void*>(curBtAddr),
                                static_cast<uint16_t>(curMPad), kExt, nExt, static_cast<uint8_t>(0), false, true, false);
                        } else {
                            mad(l0cDst, curL0A, curL0B,
                                static_cast<uint16_t>(curMPad), kExt, nExt, static_cast<uint8_t>(0), false, false, true);
                        }
                        set_flag(PIPE_M, PIPE_MTE1, evA);
                        stripIter++;
                        nb0 += nS;
                    }

                    set_flag(PIPE_M, PIPE_FIX, evC);
                    wait_flag(PIPE_M, PIPE_FIX, evC);

                    const int32_t ow0 = fixNb0 << 4;
                    const int32_t nColsFull = (fixEnd - fixNb0) << 4;
                    const int32_t curN = (ow0 + nColsFull <= W) ? nColsFull : (W - ow0);
                    const int64_t gmOutOff = ((nc * H + (ohBeg + m0)) * W) + ow0;
                    copy_matrix_cc_to_gm(yGM + gmOutOff, curL0C, 0U,
                                         static_cast<uint16_t>(curN), static_cast<uint16_t>(curM),
                                         static_cast<uint32_t>(W), static_cast<uint16_t>(curMPad),
                                         0U, QuantMode_t::F322F16, 0U, false, true);
                    set_flag(PIPE_FIX, PIPE_M, evC);
                    fixIter++;
                }
            }
        }

        set_flag(PIPE_MTE1, PIPE_MTE2, evX);
        if (t + 1 == myTasks || nxC != curC) {
            const event_t evBM = (curBBuf == 0) ? EVENT_ID2 : EVENT_ID3;
            if (l0bMode == 0) {
                set_flag(PIPE_M, PIPE_MTE1, evBM);
            } else {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                if constexpr (HAS_BIAS) set_flag(PIPE_M, PIPE_MTE1, evBM);
            }
        }
        curHb = nxHb;
        curN = nxN;
        curC = nxC;
    }

    if (stripIter >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    if (stripIter >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    if (l0bMode == 0) {
        if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    } else {
        if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        if (l0bMode == 2 && edgeIter >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        if constexpr (HAS_BIAS) {
            if (chIdx >= 1) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            if (chIdx >= 2) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
    }
    const int32_t fixDepth = (l0bMode <= 1) ? 4 : 2;
    const int32_t fixDrain = (fixIter < fixDepth) ? fixIter : fixDepth;
    for (int32_t k = 0; k < fixDrain; ++k) wait_flag(PIPE_FIX, PIPE_M, CubeEv4(k));
    const int64_t xDrainStart = (myTasks > xRing) ? (myTasks - xRing) : 0;
    for (int64_t u = xDrainStart; u < myTasks; ++u) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv4(static_cast<int32_t>(u & xMask)));
    }
    if (chIdx >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    if (chIdx >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
}

#endif // __DAV_C220_CUBE__

template <bool HAS_BIAS>
__aicore__ inline void RunCubeAicOnlyK3S1(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    GM_ADDR workspaceAddr, GM_ADDR tilingAddr)
{
#if defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))
    RunCubeMixAivWorker<HAS_BIAS>(xAddr, wAddr, bAddr, yAddr, workspaceAddr, tilingAddr);
#elif defined(__DAV_C220_CUBE__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))
    (void)wAddr; (void)bAddr;
    RunCubeMixAicWorker<HAS_BIAS>(xAddr, yAddr, workspaceAddr, tilingAddr);
#else
    (void)xAddr; (void)wAddr; (void)bAddr; (void)yAddr; (void)workspaceAddr; (void)tilingAddr;
#endif
}

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_CUBE_AIC_H
