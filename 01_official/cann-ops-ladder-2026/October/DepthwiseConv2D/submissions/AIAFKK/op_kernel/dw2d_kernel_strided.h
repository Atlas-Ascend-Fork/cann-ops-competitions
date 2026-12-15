/*!
 * \file dw2d_kernel_strided.h
 * \brief 跨步卷积。拆分采样相位或按通道组成向量，按输出条带分工并保留边界填充。
 */

#ifndef DW2D_KERNEL_STRIDED_H
#define DW2D_KERNEL_STRIDED_H
#include "dw2d_vec_common.h"

namespace NsDepthwiseConv2D
{
template <int32_t K>
__aicore__ __attribute__((noinline)) void RunChannelBatchS2ZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                     const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalTasks = static_cast<uint64_t>(d.taskCount);
    const uint64_t tBeg = (static_cast<uint64_t>(bid) * totalTasks) / static_cast<uint64_t>(bnum);
    const uint64_t tEnd = (static_cast<uint64_t>(bid + 1U) * totalTasks) / static_cast<uint64_t>(bnum);
    if (tBeg >= tEnd)
        return;
    constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
    constexpr uint32_t BLOCK = 16U;
    constexpr uint32_t SLOT_IN = 8704U;
    constexpr uint32_t SLOT_HALF = 4480U;
    constexpr uint32_t SLOT_OUT = 2304U;
    constexpr uint32_t MAX_PAT_BYTES = (((SLOT_OUT + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t N = static_cast<uint32_t>(d.n);
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t OH = H >> 1;
    const uint32_t OW = W >> 1;
    const uint32_t HW = H * W;
    const uint32_t OHOW = OH * OW;
    const uint32_t groupsPerCh = static_cast<uint32_t>(d.layoutHeight);
    const uint32_t bChunk = static_cast<uint32_t>(d.tileRows);
    const uint32_t bStrideIn = (H + 2U) * W;
    const uint32_t bStrideOut = (OH + 1U) * OW;
    const uint64_t batchStepIn = static_cast<uint64_t>(C) * static_cast<uint64_t>(HW);
    const uint64_t batchStepOut = static_cast<uint64_t>(C) * static_cast<uint64_t>(OHOW);
    const uint32_t myTasks = static_cast<uint32_t>(tEnd - tBeg);
    const uint32_t cBeg = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
    const uint32_t cEnd = static_cast<uint32_t>((tEnd - 1ULL) / static_cast<uint64_t>(groupsPerCh));
    const uint32_t cCnt = cEnd - cBeg + 1U;
    const uint32_t maxShiftElems = bChunk * bStrideOut;
    const UnaryRepeatParams axRep{1, 1, 8, 4};
    GlobalTensor<half> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ half*)x);
    wGm.SetGlobalBuffer((__gm__ half*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ half*)y);
    // Slice 2 [131072, 175104): xRaw + outUb（Copy/Cast 跨 Slice，且 Duplicate(sumUb*) 16-bit 截断仅落 Slice 0 纯 V 区）。
    constexpr uint32_t HALF_ARRS = (K == 5) ? 10U : 6U;
    constexpr uint32_t S0_USED_BYTES =
        HALF_ARRS * SLOT_OUT * 2U + 2U * SLOT_HALF * 2U + ((K == 5) ? 2U : 1U) * MAX_PAT_BYTES;
    constexpr uint32_t S0_PAD_BYTES = 65536U - S0_USED_BYTES;
    constexpr uint32_t W_UB_ELEMS = 256U * TAPS + 16U;
    constexpr uint32_t S1_USED_BYTES = 3U * SLOT_OUT * 4U + W_UB_ELEMS * 2U + 256U * 4U;
    constexpr uint32_t S1_PAD_BYTES = 65536U - S1_USED_BYTES;
    static_assert(S0_USED_BYTES <= 65536U && S1_USED_BYTES <= 65536U, "FP16 stride-two slice exceeds buffer capacity");
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto ee = ub.Alloc<half, SLOT_OUT>();
    auto oe = ub.Alloc<half, SLOT_OUT>();
    auto eo = ub.Alloc<half, SLOT_OUT>();
    auto oo = ub.Alloc<half, SLOT_OUT>();
    auto eoL1 = ub.Alloc<half, SLOT_OUT>();
    auto ooL1 = ub.Alloc<half, SLOT_OUT>();
    LocalTensor<half> eeL1, eeR1, oeL1, oeR1;
    if constexpr (K == 5) {
        eeL1 = ub.Alloc<half, SLOT_OUT>();
        eeR1 = ub.Alloc<half, SLOT_OUT>();
        oeL1 = ub.Alloc<half, SLOT_OUT>();
        oeR1 = ub.Alloc<half, SLOT_OUT>();
    }
    auto evenRows = ub.Alloc<half, SLOT_HALF>();
    auto oddRows = ub.Alloc<half, SLOT_HALF>();
    auto patU8 = ub.Alloc<uint8_t, (K == 5 ? 2U : 1U) * MAX_PAT_BYTES>();
    auto padS0 = ub.Alloc<uint8_t, S0_PAD_BYTES>();
    (void)padS0;
    auto sumUb = ub.Alloc<float, SLOT_OUT>();
    auto sumUb1 = ub.Alloc<float, SLOT_OUT>();
    auto sumUb2 = ub.Alloc<float, SLOT_OUT>();
    auto wUb = ub.Alloc<half, W_UB_ELEMS>();
    auto bUb = ub.Alloc<float, 256U>();
    auto padS1 = ub.Alloc<uint8_t, S1_PAD_BYTES>();
    (void)padS1;
    auto xRaw = ub.Alloc<half, 2U * SLOT_IN>();
    auto outUb = ub.Alloc<half, 2U * SLOT_OUT>();
    const uint32_t patBytes = (((maxShiftElems + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t patWords = patBytes / 2U;
    auto patR1 = patU8.template ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> patL1;
    if constexpr (K == 5)
        patL1 = patU8[MAX_PAT_BYTES].template ReinterpretCast<uint16_t>();
    // 启动段先清零 xRaw 批间零哨兵并 PipeBarrier 隔离，再初始化 Slice 0 哨兵与 patU8，V_MTE2 后发射全部 DMA
    for (uint32_t bi = 0U; bi < bChunk; ++bi) {
        const uint32_t gOff = bi * bStrideIn + HW;
        Duplicate(xRaw[gOff], static_cast<half>(0), 2U * W);
        if (myTasks > 1U)
            Duplicate(xRaw[SLOT_IN + gOff], static_cast<half>(0), 2U * W);
    }
    PipeBarrier<PIPE_V>();
    Duplicate(ee, static_cast<half>(0), OW);
    Duplicate(oe, static_cast<half>(0), OW);
    Duplicate(eo, static_cast<half>(0), OW);
    Duplicate(oo, static_cast<half>(0), OW);
    Duplicate(eoL1, static_cast<half>(0), OW);
    Duplicate(ooL1, static_cast<half>(0), OW);
    if constexpr (K == 5) {
        Duplicate(eeL1, static_cast<half>(0), OW);
        Duplicate(eeR1, static_cast<half>(0), OW);
        Duplicate(oeL1, static_cast<half>(0), OW);
        Duplicate(oeR1, static_cast<half>(0), OW);
        Duplicate(ee[OW + maxShiftElems], static_cast<half>(0), BLOCK);
        Duplicate(oe[OW + maxShiftElems], static_cast<half>(0), BLOCK);
    }
    Duplicate(patR1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
    patR1.SetValue(0, uint16_t(DwBits::kHalfWordHighBit));
    for (uint32_t bi = 1U; bi < BLOCK; ++bi)
        patR1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
    if constexpr (K == 5) {
        Duplicate(patL1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        patL1.SetValue(0, uint16_t(DwBits::kExceptFirstLane));
        for (uint32_t bi = 1U; bi < BLOCK; ++bi)
            patL1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(cBeg) * static_cast<uint64_t>(TAPS)],
                DataCopyExtParams{1U, cCnt * TAPS * 2U, 0U, 0U, 0U},
                DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[cBeg], DataCopyExtParams{1U, cCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(2);
    {
        const uint32_t c0 = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
        const uint32_t bg0 =
            static_cast<uint32_t>(tBeg - static_cast<uint64_t>(c0) * static_cast<uint64_t>(groupsPerCh));
        const uint32_t bBeg0 = bg0 * bChunk;
        const uint32_t bCnt0 = (bBeg0 + bChunk <= N) ? bChunk : (N - bBeg0);
        const uint64_t gmBase0 = (static_cast<uint64_t>(bBeg0) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)) *
                                 static_cast<uint64_t>(HW);
        for (uint32_t bi = 0U; bi < bCnt0; ++bi) {
            DataCopy(xRaw[bi * bStrideIn], xGm[gmBase0 + static_cast<uint64_t>(bi) * batchStepIn], HW);
        }
    }
    SetFlag<HardEvent::MTE2_V>(0);
    const uint8_t wBlks = static_cast<uint8_t>(W / BLOCK);
    const uint8_t owStride = static_cast<uint8_t>(OW / BLOCK);
    const uint8_t grpStride = static_cast<uint8_t>(8U * owStride);
    for (uint32_t ti = 0U; ti < myTasks; ++ti) {
        const uint32_t s = ti & 1U, ns = s ^ 1U;
        const event_t evS = static_cast<event_t>(s), evNs = static_cast<event_t>(ns);
        if (ti + 1U < myTasks) {
            if (ti >= 1U)
                WaitFlag<HardEvent::V_MTE2>(evNs);
            const uint64_t tNxt = tBeg + static_cast<uint64_t>(ti + 1U);
            const uint32_t cN = static_cast<uint32_t>(tNxt / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bgN =
                static_cast<uint32_t>(tNxt - static_cast<uint64_t>(cN) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBegN = bgN * bChunk;
            const uint32_t bCntN = (bBegN + bChunk <= N) ? bChunk : (N - bBegN);
            auto dstN = xRaw[ns * SLOT_IN];
            const uint64_t gmBaseN =
                (static_cast<uint64_t>(bBegN) * static_cast<uint64_t>(C) + static_cast<uint64_t>(cN)) *
                static_cast<uint64_t>(HW);
            for (uint32_t bi = 0U; bi < bCntN; ++bi) {
                DataCopy(dstN[bi * bStrideIn], xGm[gmBaseN + static_cast<uint64_t>(bi) * batchStepIn], HW);
            }
            SetFlag<HardEvent::MTE2_V>(evNs);
        }
        const uint64_t tCur = tBeg + static_cast<uint64_t>(ti);
        const uint32_t c = static_cast<uint32_t>(tCur / static_cast<uint64_t>(groupsPerCh));
        const uint32_t bg = static_cast<uint32_t>(tCur - static_cast<uint64_t>(c) * static_cast<uint64_t>(groupsPerCh));
        const uint32_t bBeg = bg * bChunk;
        const uint32_t bCnt = (bBeg + bChunk <= N) ? bChunk : (N - bBeg);
        const uint32_t rowsH = bCnt * (OH + 1U);
        const uint32_t shiftElems = rowsH * OW;
        const uint32_t curOut = shiftElems - OW;
        auto xRawS = xRaw[s * SLOT_IN];
        auto outUbS = outUb[s * SLOT_OUT];
        WaitFlag<HardEvent::MTE2_V>(evS);
        if (ti == 0U)
            WaitFlag<HardEvent::MTE2_S>(2);
        const uint32_t cLoc = c - cBeg;
        const uint32_t wOff = cLoc * TAPS;
        const float bv = d.hasBias ? bUb.GetValue(cLoc) : 0.0f;
        Copy(evenRows, xRawS, static_cast<uint64_t>(W), static_cast<uint8_t>(rowsH),
             CopyRepeatParams{1, 1, wBlks, static_cast<uint8_t>(2U * wBlks)});
        Copy(oddRows, xRawS[W], static_cast<uint64_t>(W), static_cast<uint8_t>(rowsH),
             CopyRepeatParams{1, 1, wBlks, static_cast<uint8_t>(2U * wBlks)});
        ResetMask();
        if (ti + 2U < myTasks)
            SetFlag<HardEvent::V_MTE2>(evS);
        PipeBarrier<PIPE_V>();
        const uint16_t reps = static_cast<uint16_t>((rowsH * W + 127U) / 128U);
        FastGatherMaskEO(ee[OW], evenRows, 1, reps);
        FastGatherMaskEO(eo[OW], evenRows, 2, reps);
        FastGatherMaskEO(oe[OW], oddRows, 1, reps);
        FastGatherMaskEO(oo[OW], oddRows, 2, reps);
        if constexpr (K == 5) {
            PipeBarrier<PIPE_V>();
            Duplicate(ee[OW + shiftElems], static_cast<half>(0), BLOCK);
            Duplicate(oe[OW + shiftElems], static_cast<half>(0), BLOCK);
        }
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, shiftElems + BLOCK - 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(eoL1[OW].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(eo[OW - BLOCK].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(ooL1[OW].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(oo[OW - BLOCK].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        if constexpr (K == 5) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(eeL1[OW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(ee[OW - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(oeL1[OW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(oe[OW - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, shiftElems + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(eeR1[OW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(ee[OW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(oeR1[OW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(oe[OW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        PipeBarrier<PIPE_V>();
        {
            const uint8_t complete = static_cast<uint8_t>(rowsH >> 3);
            const uint8_t tail = static_cast<uint8_t>(rowsH & 7U);
            const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * OW;
            if (complete > 0U) {
                uint64_t lm[2] = {DwBits::kRepeatEvery16Bits, DwBits::kRepeatEvery16Bits};
                Duplicate(eoL1[OW], static_cast<half>(0), lm, complete, owStride, grpStride);
                Duplicate(ooL1[OW], static_cast<half>(0), lm, complete, owStride, grpStride);
                if constexpr (K == 5) {
                    uint64_t rm[2] = {DwBits::kLastLanePer16, DwBits::kLastLanePer16};
                    Duplicate(eeL1[OW], static_cast<half>(0), lm, complete, owStride, grpStride);
                    Duplicate(oeL1[OW], static_cast<half>(0), lm, complete, owStride, grpStride);
                    Duplicate(eeR1[OW + OW - BLOCK], static_cast<half>(0), rm, complete, owStride, grpStride);
                    Duplicate(oeR1[OW + OW - BLOCK], static_cast<half>(0), rm, complete, owStride, grpStride);
                }
            }
            if (tail > 0U) {
                uint64_t lm[2] = {1ULL, 0ULL};
                Duplicate(eoL1[OW + tailOff], static_cast<half>(0), lm, tail, 1, owStride);
                Duplicate(ooL1[OW + tailOff], static_cast<half>(0), lm, tail, 1, owStride);
                if constexpr (K == 5) {
                    uint64_t rm[2] = {1ULL << 15, 0ULL};
                    Duplicate(eeL1[OW + tailOff], static_cast<half>(0), lm, tail, 1, owStride);
                    Duplicate(oeL1[OW + tailOff], static_cast<half>(0), lm, tail, 1, owStride);
                    Duplicate(eeR1[OW + tailOff + OW - BLOCK], static_cast<half>(0), rm, tail, 1, owStride);
                    Duplicate(oeR1[OW + tailOff + OW - BLOCK], static_cast<half>(0), rm, tail, 1, owStride);
                }
            }
            ResetMask();
            // WAW 保护：隔离 Slice 0 边界清零与 Slice 1 sumUb Duplicate（防 CANN 9.0.0 16-bit 截断别名误报）
            PipeBarrier<PIPE_V>();
            Duplicate(sumUb, bv, curOut);
            Duplicate(sumUb1, 0.0f, curOut);
            Duplicate(sumUb2, 0.0f, curOut);
            PipeBarrier<PIPE_V>();
        }
        // 3 累加器跨 Slice ILP：K=3 从 9->3 屏障，K=5 从 25->10 屏障
        SetMaskCount();
        SetVectorMask<half, MaskMode::COUNTER>(0, curOut);
        if constexpr (K == 3) {
            Axpy<float, half, false>(sumUb, ooL1, wUb.GetValue(wOff + 0U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb1, oe, wUb.GetValue(wOff + 1U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb2, oo, wUb.GetValue(wOff + 2U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, eoL1[OW], wUb.GetValue(wOff + 3U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb1, ee[OW], wUb.GetValue(wOff + 4U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb2, eo[OW], wUb.GetValue(wOff + 5U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, ooL1[OW], wUb.GetValue(wOff + 6U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb1, oe[OW], wUb.GetValue(wOff + 7U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb2, oo[OW], wUb.GetValue(wOff + 8U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t ki = 0U; ki < 3U; ++ki) {
                const uint32_t rOff = ki * OW;
                const uint32_t wk = wOff + (ki * 2U) * 5U;
                Axpy<float, half, false>(sumUb, eeL1[rOff], wUb.GetValue(wk + 0U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb1, eoL1[rOff], wUb.GetValue(wk + 1U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb2, ee[rOff], wUb.GetValue(wk + 2U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                PipeBarrier<PIPE_V>();
                Axpy<float, half, false>(sumUb, eo[rOff], wUb.GetValue(wk + 3U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                Axpy<float, half, false>(sumUb1, eeR1[rOff], wUb.GetValue(wk + 4U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t ki = 0U; ki < 2U; ++ki) {
                const uint32_t rOff = ki * OW;
                const uint32_t wk = wOff + (ki * 2U + 1U) * 5U;
                Axpy<float, half, false>(sumUb, oeL1[rOff], wUb.GetValue(wk + 0U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb1, ooL1[rOff], wUb.GetValue(wk + 1U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb2, oe[rOff], wUb.GetValue(wk + 2U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                PipeBarrier<PIPE_V>();
                Axpy<float, half, false>(sumUb, oo[rOff], wUb.GetValue(wk + 3U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                Axpy<float, half, false>(sumUb1, oeR1[rOff], wUb.GetValue(wk + 4U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                PipeBarrier<PIPE_V>();
            }
        }
        SetMaskNorm();
        ResetMask();
        Add(sumUb, sumUb, sumUb1, curOut);
        PipeBarrier<PIPE_V>();
        Add(sumUb, sumUb, sumUb2, curOut);
        PipeBarrier<PIPE_V>();
        if (ti >= 2U)
            WaitFlag<HardEvent::MTE3_V>(evS);
        Cast(outUbS, sumUb, RoundMode::CAST_RINT, curOut);
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        const uint64_t yGmBase = (static_cast<uint64_t>(bBeg) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c)) *
                                 static_cast<uint64_t>(OHOW);
        for (uint32_t bi = 0U; bi < bCnt; ++bi) {
            DataCopy(yGm[yGmBase + static_cast<uint64_t>(bi) * batchStepOut], outUbS[bi * bStrideOut], OHOW);
        }
        if (ti + 2U < myTasks)
            SetFlag<HardEvent::MTE3_V>(evS);
    }
}

// Zero-TPipe double-buffered multi-plane K=3 S=2 P=1 D=1 (FP16 2-acc VMLA + FP32 Axpy!)
template <typename T>
__aicore__ __attribute__((noinline)) void RunBurstS2K3ZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalPlanes = static_cast<uint64_t>(d.taskCount);
    const uint64_t pBeg = (static_cast<uint64_t>(bid) * totalPlanes) / static_cast<uint64_t>(bnum);
    const uint64_t pEnd = (static_cast<uint64_t>(bid + 1U) * totalPlanes) / static_cast<uint64_t>(bnum);
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    constexpr uint32_t VEC_E = (sizeof(T) == 2) ? 128U : 64U;
    constexpr uint32_t SLOT_IN = (sizeof(T) == 2) ? 8192U : 4096U;
    constexpr uint32_t SLOT_HALF = SLOT_IN / 2U;
    constexpr uint32_t SLOT_OUT = SLOT_IN / 4U;
    constexpr uint32_t MAX_PAT_BYTES = (((SLOT_OUT + BLOCK + 255U) / 256U) * 32U) + 64U;
    using PatT = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t OH = H >> 1;
    const uint32_t OW = W >> 1;
    const uint32_t HW = H * W;
    const uint32_t OHOW = OH * OW;
    const uint32_t myPlanes = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t pBegC =
        (d.n == 1) ? static_cast<uint32_t>(pBeg) : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal));
    const bool localContig =
        (static_cast<uint64_t>(pBegC) + static_cast<uint64_t>(myPlanes) <= static_cast<uint64_t>(chTotal)) &&
        (myPlanes <= 512U);
    const uint32_t wbBase = localContig ? pBegC : 0U;
    const uint32_t wbCnt = localContig ? myPlanes : chTotal;
    uint32_t chunkPlanes = SLOT_IN / HW;
    if (chunkPlanes > myPlanes)
        chunkPlanes = myPlanes;
    const uint32_t maxChunkIn = chunkPlanes * HW;
    const uint32_t maxChunkOut = chunkPlanes * OHOW;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    const bool useCrossS2 = (sizeof(T) == 2) && localContig && (myPlanes == chunkPlanes) && (myPlanes >= 2U) &&
                            (myPlanes <= 16U) && (OHOW <= 256U) && ((OW & 15U) == 0U) && (maxChunkOut <= 2048U);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto eoBuf = ub.Alloc<T, SLOT_OUT + BLOCK>();
    auto ooBuf = ub.Alloc<T, SLOT_OUT + BLOCK>();
    auto eoL = ub.Alloc<T, SLOT_OUT>();
    auto ooL = ub.Alloc<T, SLOT_OUT>();
    auto patU8 = ub.Alloc<uint8_t, MAX_PAT_BYTES>();
    auto sumUb = ub.Alloc<float>((sizeof(T) == 2) ? SLOT_OUT : (useCrossS2 ? maxChunkOut : (2U * SLOT_OUT)));
    auto sum1 = ub.Alloc<float, SLOT_OUT>();
    auto sum2 = ub.Alloc<float, SLOT_OUT>();
    auto xRaw = ub.Alloc<T>(useCrossS2 ? maxChunkIn : (2U * SLOT_IN));
    auto evenRows = ub.Alloc<T>(useCrossS2 ? (maxChunkIn >> 1) : SLOT_HALF);
    auto oddRows = ub.Alloc<T>(useCrossS2 ? (maxChunkIn >> 1) : SLOT_HALF);
    auto ee = ub.Alloc<T>(useCrossS2 ? maxChunkOut : SLOT_OUT);
    auto oe = ub.Alloc<T>(useCrossS2 ? maxChunkOut : SLOT_OUT);
    auto wUb = ub.Alloc<T>(useCrossS2 ? 288U : 4624U);
    auto bUb = ub.Alloc<float>(useCrossS2 ? 32U : 512U);
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        outUb = ub.Alloc<half>(useCrossS2 ? maxChunkOut : (2U * SLOT_OUT));
    } else {
        outUb = sumUb;
    }
    LocalTensor<float> wPat, bPat;
    LocalTensor<half> wPatHalf;
    LocalTensor<uint32_t> wIdx;
    LocalTensor<T> wTap;
    if (useCrossS2) {
        if constexpr (sizeof(T) == 2) {
            wPatHalf = ub.Alloc<half, 2304U>();
        } else {
            wPat = ub.Alloc<float, 1152U>();
        }
        wIdx = ub.Alloc<uint32_t, 144U>();
        wTap = ub.Alloc<T, 144U>();
        bPat = ub.Alloc<float, 128U>();
    }
    auto eoData = eoBuf[BLOCK];
    auto ooData = ooBuf[BLOCK];
    const uint32_t patBytes = (((maxChunkOut + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t patWords = patBytes / static_cast<uint32_t>(sizeof(PatT));
    auto patR1 = patU8.template ReinterpretCast<PatT>();
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * 9ULL], DataCopyExtParams{1U, wbCnt * 9U * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        const uint32_t bAl = ((wbCnt + 7U) / 8U) * 8U;
        const uint8_t bPad = static_cast<uint8_t>(bAl - wbCnt);
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
    }
    const bool crossS2Fast = useCrossS2 && (sizeof(T) == 2);
    if (!crossS2Fast)
        SetFlag<HardEvent::MTE2_S>(2);
    DataCopy(xRaw, xGm[pBeg * static_cast<uint64_t>(HW)], maxChunkIn);
    SetFlag<HardEvent::MTE2_V>(0);
    Duplicate(eoBuf, static_cast<T>(0), BLOCK);
    Duplicate(ooBuf, static_cast<T>(0), BLOCK);
    Duplicate(patR1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
    if (useCrossS2) {
        Duplicate(sum1, 0.0f, maxChunkOut);
        Duplicate(sum2, 0.0f, maxChunkOut);
        if (!d.hasBias)
            Duplicate(sumUb, 0.0f, maxChunkOut);
    }
    if constexpr (sizeof(T) == 2) {
        patR1.SetValue(0, static_cast<uint16_t>(DwBits::kHalfWordHighBit));
    } else {
        patR1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown128));
    }
    for (uint32_t bi = 1U; bi < BLOCK; ++bi)
        patR1.SetValue(bi, static_cast<PatT>(~PatT(0)));
    if (useCrossS2) {
        auto wIdxI = wIdx.template ReinterpretCast<int32_t>();
        for (uint32_t p = 0U; p < 16U; ++p) {
            wIdxI.SetValue(p, static_cast<int32_t>((p < myPlanes ? p : 0U) * 9U * EB));
        }
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    if (useCrossS2) {
        auto wIdxI = wIdx.template ReinterpretCast<int32_t>();
        for (uint32_t tap = 1U; tap < 9U; ++tap) {
            Adds(wIdxI[tap * 16U], wIdxI, static_cast<int32_t>(tap * EB), 16);
        }
        // RAW 保护：确保 Adds(wIdx) 完成后再进入 Stage A Gather
        PipeBarrier<PIPE_V>();
    }
    const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
    const uint32_t ohM1OW = (OH - 1U) * OW;
    const uint8_t wBlks = static_cast<uint8_t>(W / BLOCK);
    const uint8_t owStride = static_cast<uint8_t>(OW / BLOCK);
    const uint8_t grpStride = static_cast<uint8_t>(8U * owStride);
    uint32_t curCh = pBegC;
    for (uint32_t pDone = 0U, iter = 0U; pDone < myPlanes; ++iter) {
        const uint32_t curP = (myPlanes - pDone < chunkPlanes) ? (myPlanes - pDone) : chunkPlanes;
        const uint32_t curOut = curP * OHOW;
        const uint32_t s = iter & 1U;
        const uint32_t ns = s ^ 1U;
        const event_t evS = static_cast<event_t>(s);
        const event_t evNs = static_cast<event_t>(ns);
        const uint32_t nextDone = pDone + curP;
        const uint32_t nxtP =
            (nextDone < myPlanes) ? ((myPlanes - nextDone < chunkPlanes) ? (myPlanes - nextDone) : chunkPlanes) : 0U;
        const bool hasNext = (nxtP > 0U);
        const bool hasNextNext = (nextDone + nxtP < myPlanes);
        if (hasNext) {
            if (iter >= 1U)
                WaitFlag<HardEvent::V_MTE2>(evNs);
            DataCopy(xRaw[ns * SLOT_IN], xGm[(pBeg + static_cast<uint64_t>(nextDone)) * static_cast<uint64_t>(HW)],
                     nxtP * HW);
            SetFlag<HardEvent::MTE2_V>(evNs);
        }
        auto xRawS = xRaw[s * SLOT_IN];
        auto outUbS = outUb[s * SLOT_OUT];
        LocalTensor<float> sumCurBase;
        if constexpr (sizeof(T) == 2)
            sumCurBase = sumUb;
        else
            sumCurBase = sumUb[s * SLOT_OUT];
        WaitFlag<HardEvent::MTE2_V>(evS);
        // Stage A: Copy even/odd rows, overlapped with independent wUb/bUb prep when useCrossS2 (folds 3 serial PipeBarriers!)
        const uint8_t outRowsTotal = static_cast<uint8_t>(curP * OH);
        Copy(evenRows, xRawS, static_cast<uint64_t>(W), outRowsTotal,
             CopyRepeatParams{1, 1, wBlks, static_cast<uint8_t>(2U * wBlks)});
        Copy(oddRows, xRawS[W], static_cast<uint64_t>(W), outRowsTotal,
             CopyRepeatParams{1, 1, wBlks, static_cast<uint8_t>(2U * wBlks)});
        ResetMask();
        if (useCrossS2) {
            Gather(wTap, wUb, wIdx, 0U, 144U);
            if (d.hasBias) {
                Brcb(bPat, bUb, static_cast<uint8_t>((myPlanes + 7U) / 8U), BrcbRepeatParams{1, 8});
            }
        }
        PipeBarrier<PIPE_V>();
        const uint16_t reps = static_cast<uint16_t>((curP * OH * W) / VEC_E);
        FastGatherMaskEO(ee, evenRows, 1, reps);
        FastGatherMaskEO(eoData, evenRows, 2, reps);
        FastGatherMaskEO(oe, oddRows, 1, reps);
        FastGatherMaskEO(ooData, oddRows, 2, reps);
        const uint8_t ohowBlkF32 = static_cast<uint8_t>(OHOW / 8U);
        if (useCrossS2) {
            if constexpr (sizeof(T) == 2) {
                Brcb(wPatHalf, wTap, 18U, BrcbRepeatParams{1, 8});
            }
            if (d.hasBias) {
                for (uint32_t col = 0U; col < OHOW; col += 64U) {
                    const uint32_t curM = (OHOW - col > 64U) ? 64U : (OHOW - col);
                    Copy(sumUb[col], bPat, static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes),
                         CopyRepeatParams{1, 0, ohowBlkF32, 1});
                }
                ResetMask();
            }
        }
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, curOut + BLOCK - 1U);
        if constexpr (sizeof(T) == 2) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(eoL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(eoBuf.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(ooL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(ooBuf.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        } else {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(eoL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(eoBuf.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ooL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(ooBuf.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        PipeBarrier<PIPE_V>();
        {
            const uint32_t rows = curP * OH;
            const uint8_t complete = static_cast<uint8_t>(rows >> 3);
            const uint8_t tail = static_cast<uint8_t>(rows & 7U);
            const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * OW;
            if (complete > 0U) {
                if constexpr (sizeof(T) == 2) {
                    uint64_t lm[2] = {DwBits::kRepeatEvery16Bits, DwBits::kRepeatEvery16Bits};
                    Duplicate(eoL, static_cast<T>(0), lm, complete, owStride, grpStride);
                    Duplicate(ooL, static_cast<T>(0), lm, complete, owStride, grpStride);
                } else {
                    uint64_t lm[2] = {DwBits::kRepeatEveryByte, 0ULL};
                    Duplicate(eoL, static_cast<T>(0), lm, complete, owStride, grpStride);
                    Duplicate(ooL, static_cast<T>(0), lm, complete, owStride, grpStride);
                }
            }
            if (tail > 0U) {
                uint64_t lm[2] = {1ULL, 0ULL};
                Duplicate(eoL[tailOff], static_cast<T>(0), lm, tail, 1, owStride);
                Duplicate(ooL[tailOff], static_cast<T>(0), lm, tail, 1, owStride);
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
        }
        if (iter >= 2U)
            WaitFlag<HardEvent::MTE3_V>(evS);
        if (useCrossS2) {
            if constexpr (sizeof(T) == 2) {
                // 投机发射原生 FP16 9-tap MulAddDst + 规约 + Cast（有限值 0 周期 V_S 停顿；非有限值跳过 MTE3 转精确兜底）
                const uint8_t ohowBlkF16 = static_cast<uint8_t>(OHOW / 16U);
                const BinaryRepeatParams mpRepH{1, 1, 0, ohowBlkF32, ohowBlkF16, 1};
                if (ohM1OW > 0U) {
                    for (uint32_t col = 0U; col < ohM1OW; col += 64U) {
                        const uint32_t m = (ohM1OW - col > 64U) ? 64U : (ohM1OW - col);
                        MulAddDst<float, half>(sumUb[OW + col], ooL[col], wPatHalf[0U * 256U], static_cast<uint64_t>(m),
                                               static_cast<uint8_t>(myPlanes), mpRepH);
                        MulAddDst<float, half>(sum1[OW + col], oe[col], wPatHalf[1U * 256U], static_cast<uint64_t>(m),
                                               static_cast<uint8_t>(myPlanes), mpRepH);
                        MulAddDst<float, half>(sum2[OW + col], ooData[col], wPatHalf[2U * 256U],
                                               static_cast<uint64_t>(m), static_cast<uint8_t>(myPlanes), mpRepH);
                    }
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t col = 0U; col < OHOW; col += 64U) {
                    const uint32_t m = (OHOW - col > 64U) ? 64U : (OHOW - col);
                    MulAddDst<float, half>(sumUb[col], eoL[col], wPatHalf[3U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum1[col], ee[col], wPatHalf[4U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum2[col], eoData[col], wPatHalf[5U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < OHOW; col += 64U) {
                    const uint32_t m = (OHOW - col > 64U) ? 64U : (OHOW - col);
                    MulAddDst<float, half>(sumUb[col], ooL[col], wPatHalf[6U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum1[col], oe[col], wPatHalf[7U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum2[col], ooData[col], wPatHalf[8U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
                Add(sumUb, sumUb, sum1, curOut);
                PipeBarrier<PIPE_V>();
                Add(sumUb, sumUb, sum2, curOut);
                PipeBarrier<PIPE_V>();
                Cast(outUbS, sumUb, RoundMode::CAST_RINT, curOut);
                SetFlag<HardEvent::V_MTE3>(evS);
                WaitFlag<HardEvent::V_MTE3>(evS);
                DataCopy(yGm[pBeg * static_cast<uint64_t>(OHOW)], outUbS, curOut);
                return;
            }
        }
        if (iter == 0U)
            WaitFlag<HardEvent::MTE2_S>(2);
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t pOff = p * OHOW;
            const uint32_t wbIdx = localContig ? (pDone + p) : curCh;
            const uint32_t wOff = wbIdx * 9U;
            const T w0 = wUb.GetValue(wOff + 0U), w1 = wUb.GetValue(wOff + 1U), w2 = wUb.GetValue(wOff + 2U);
            const T w3 = wUb.GetValue(wOff + 3U), w4 = wUb.GetValue(wOff + 4U), w5 = wUb.GetValue(wOff + 5U);
            const T w6 = wUb.GetValue(wOff + 6U), w7 = wUb.GetValue(wOff + 7U), w8 = wUb.GetValue(wOff + 8U);
            const float bv = d.hasBias ? bUb.GetValue(wbIdx) : 0.0f;
            auto dst0 = (sizeof(T) == 2) ? sumUb : sumCurBase[pOff];
            Duplicate(dst0, bv, OHOW);
            Duplicate(sum1, 0.0f, OHOW);
            Duplicate(sum2, 0.0f, OHOW);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            if (ohM1OW > 0U) {
                SetVectorMask<T, MaskMode::COUNTER>(0, ohM1OW);
                Axpy<float, T, false>(dst0[OW], ooL[pOff], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                Axpy<float, T, false>(sum1[OW], oe[pOff], w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                Axpy<float, T, false>(sum2[OW], ooData[pOff], w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<T, MaskMode::COUNTER>(0, OHOW);
            Axpy<float, T, false>(dst0, eoL[pOff], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum1, ee[pOff], w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum2, eoData[pOff], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(dst0, ooL[pOff], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum1, oe[pOff], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum2, ooData[pOff], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum1, OHOW);
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum2, OHOW);
            if constexpr (sizeof(T) == 2) {
                PipeBarrier<PIPE_V>();
                Cast(outUbS[pOff], dst0, RoundMode::CAST_RINT, OHOW);
                if (p + 1U < curP)
                    PipeBarrier<PIPE_V>();
            } else {
                if (p + 1U < curP)
                    PipeBarrier<PIPE_V>();
            }
            ++curCh;
            if (curCh == chTotal)
                curCh = 0U;
        }
        if (hasNextNext)
            SetFlag<HardEvent::V_MTE2>(evS);
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        DataCopy(yGm[(pBeg + static_cast<uint64_t>(pDone)) * static_cast<uint64_t>(OHOW)], outUbS, curOut);
        if (hasNextNext)
            SetFlag<HardEvent::MTE3_V>(evS);
        pDone = nextDone;
    }
}

template <bool SingleStrip>
__aicore__ static inline void
IssueC16StridedLoad(const LocalTensor<half>& xRaw0, const LocalTensor<half>& xRaw1, const GlobalTensor<half>& xGm,
                    int64_t taskIdx, uint8_t slot, int32_t kVal, int32_t S, int32_t DIL, int32_t numStrips,
                    int32_t stripOh, int32_t N, int32_t C, int32_t H, int32_t W, int32_t OH, int32_t P, int32_t rawChAl)
{
    const int64_t cgTask = taskIdx / numStrips;
    const int32_t st = static_cast<int32_t>(taskIdx - cgTask * numStrips);
    const int64_t cg = cgTask / N;
    const int64_t n = cgTask - cg * N;
    const int64_t inPlane = static_cast<int64_t>(H) * W;
    auto dst = slot ? xRaw1 : xRaw0;
    const event_t evSlot = slot ? EVENT_ID1 : EVENT_ID0;
    // WAR：只有复用原始输入槽时，MTE2 才需等待上一条带的向量转置。
    if constexpr (!SingleStrip)
        WaitFlag<HardEvent::V_MTE2>(evSlot);
    const int32_t ohBeg = st * stripOh;
    const int32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
    const int32_t winTop = ohBeg * S - P;
    const int32_t ihFirst = winTop > 0 ? winTop : 0;
    const int32_t winBot = (ohBeg + curOh - 1) * S + (kVal - 1) * DIL - P;
    const int32_t ihLast = (winBot < H - 1) ? winBot : (H - 1);
    const int32_t validRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
    const int32_t elemsPerCh = validRows * W;
    const int64_t gmBase = (n * C + cg * 16) * inPlane + static_cast<int64_t>(ihFirst) * W;
    if (elemsPerCh > 0) {
        const int64_t srcGapBlks = (inPlane - elemsPerCh) / 16;
        if ((elemsPerCh % 16) == 0 && (inPlane % 16) == 0 && (gmBase % 16) == 0 &&
            (elemsPerCh / 16) <= DwLimit::kMaxField16 && srcGapBlks >= 0 && srcGapBlks <= DwLimit::kMaxField16) {
            const uint16_t bLen = static_cast<uint16_t>(elemsPerCh / 16);
            const uint16_t sStr = static_cast<uint16_t>(srcGapBlks);
            const uint16_t dStr = static_cast<uint16_t>((rawChAl - elemsPerCh) / 16);
            DataCopy(dst, xGm[gmBase], DataCopyParams{16, bLen, sStr, dStr});
        } else {
            const int32_t vAl = ((elemsPerCh + 15) / 16) * 16;
            const uint32_t srcGapBytes = static_cast<uint32_t>((inPlane - static_cast<int64_t>(elemsPerCh)) * 2);
            const uint32_t dstGapBlks = static_cast<uint32_t>((rawChAl - vAl) / 16);
            const uint8_t rPad = static_cast<uint8_t>(vAl - elemsPerCh);
            DataCopyPad(dst, xGm[gmBase],
                        DataCopyExtParams{16U, static_cast<uint32_t>(elemsPerCh) * 2U, srcGapBytes, dstGapBlks, 0U},
                        DataCopyPadExtParams<half>{rPad != 0U, 0U, rPad, static_cast<half>(0)});
        }
    }
    SetFlag<HardEvent::MTE2_V>(evSlot);
}

// bias64 含按通道顺序平铺的一条 FP32 向量。卷积部分和完成后再加偏置，复用同一条向量。
__aicore__ static inline void AddChannelBiasTile(const LocalTensor<float>& sumF, const LocalTensor<float>& bias64,
                                                 uint32_t elems)
{
    const BinaryRepeatParams bAddRp{1, 1, 1, 8, 8, 0};
    uint32_t off = 0U;
    while (off + 64U <= elems) {
        const uint32_t remReps = (elems - off) >> 6;
        const uint32_t reps = (remReps > 255U) ? 255U : remReps;
        Add(sumF[off], sumF[off], bias64, 64ULL, static_cast<uint8_t>(reps), bAddRp);
        off += reps << 6;
    }
    if (off < elems) {
        Add(sumF[off], sumF[off], bias64, static_cast<uint64_t>(elems - off), 1U, bAddRp);
    }
    ResetMask();
    PipeBarrier<PIPE_V>(); // RAW：后续类型转换读取加偏置后的结果。
}

// 每个像素的 16 个通道占 1 个 FP16 块、2 个 FP32 块。Cast 按源/目标各自的行距跳过 padding，
// 输出直接用于反向转置；输入 halo 在下一 strip 仍可复用。
__aicore__ static inline void CastC16CompactRows(const LocalTensor<half>& dst, const LocalTensor<float>& src,
                                                 uint32_t rows, uint32_t width, uint32_t pitch)
{
    const uint32_t rowElems = width * 16U;
    if (rows == 1 || width == pitch) {
        Cast(dst, src, RoundMode::CAST_RINT, rows * rowElems);
        return;
    }
    if (pitch > 127U || rows < (width + 3U) / 4U) {
        for (uint32_t row = 0; row < rows; ++row) {
            Cast(dst[row * rowElems], src[row * pitch * 16U], RoundMode::CAST_RINT, rowElems);
        }
        return;
    }
    const UnaryRepeatParams repeat{1, 1, static_cast<uint8_t>(width), static_cast<uint8_t>(pitch * 2U)};
    for (uint32_t col = 0; col < rowElems; col += 64U) {
        const uint64_t lanes = rowElems - col < 64U ? rowElems - col : 64U;
        Cast(dst[col], src[col], RoundMode::CAST_RINT, lanes, static_cast<uint8_t>(rows), repeat);
    }
    ResetMask();
}

// 按 FlatS1 与热 K=3 分离，保持紧凑代码布局（避免模板级大对齐产生空洞波及短核）
template <int32_t K, bool FlatS1, bool SingleStrip = false>
__aicore__ __attribute__((noinline)) void RunC16StridedHalf(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                            const DepthwiseConv2DTilingData* data)
{
    constexpr bool ConstK = (K > 0);
    const DepthwiseConv2DTilingData d = *data;
    const int32_t kVal = ConstK ? K : static_cast<int32_t>(d.kh);
    const int32_t taps = ConstK ? (K * K) : (kVal * kVal);
    const int32_t wElems = 16 * taps;
    const uint32_t wAl = ((static_cast<uint32_t>(wElems) + 15U) / 16U) * 16U;
    const int32_t N = static_cast<int32_t>(d.n);
    const int32_t C = static_cast<int32_t>(d.c);
    const int32_t H = static_cast<int32_t>(d.h);
    const int32_t W = static_cast<int32_t>(d.w);
    const int32_t OH = static_cast<int32_t>(d.oh);
    const int32_t OW = static_cast<int32_t>(d.ow);
    const int32_t S = FlatS1 ? 1 : static_cast<int32_t>(d.stride);
    const int32_t P = static_cast<int32_t>(d.pad);
    const int32_t DIL = static_cast<int32_t>(d.dilation);
    const int32_t effK = (kVal - 1) * DIL + 1;
    const int32_t stripOh = static_cast<int32_t>(d.tileRows);
    const int32_t numStrips = (OH + stripOh - 1) / stripOh;
    const int64_t cgCount = C / 16;
    const int64_t totalTasks = static_cast<int64_t>(N) * cgCount * static_cast<int64_t>(numStrips);
    const int64_t blk = static_cast<int64_t>(GetBlockIdx());
    const int64_t bnum = static_cast<int64_t>(GetBlockNum());
    if (blk >= totalTasks)
        return;
    const int64_t base = totalTasks / bnum, extra = totalTasks % bnum;
    const int64_t tFirst = SingleStrip ? blk : blk * base + (blk < extra ? blk : extra);
    const int64_t tLast = SingleStrip ? blk + 1 : (blk + 1) * base + ((blk + 1) < extra ? (blk + 1) : extra);
    if (tFirst >= tLast)
        return;
    const int32_t maxInRows = (stripOh - 1) * S + effK;
    const int32_t rawChAl = ((maxInRows * W + 15) / 16) * 16;
    const int32_t PW = W + 2 * P;
    const int32_t PH = maxInRows;
    const int32_t outChAl = ((stripOh * OW + 15) / 16) * 16;
    const uint32_t blkMaxAl = (rawChAl > outChAl) ? static_cast<uint32_t>(rawChAl) : static_cast<uint32_t>(outChAl);
    const uint32_t flatSumPix =
        FlatS1 ? static_cast<uint32_t>((stripOh - 1) * PW + OW) : static_cast<uint32_t>(outChAl);
    const uint32_t sumPixAl = ((flatSumPix + 15U) / 16U) * 16U;
    const uint32_t sumBytes = sumPixAl * 16U * 4U;
    const uint32_t sumBufBytes = (sumBytes > 512U) ? sumBytes : 512U;
    const int64_t inPlane = static_cast<int64_t>(H) * W;
    const int64_t outPlane = static_cast<int64_t>(OH) * OW;
    constexpr bool Allow3Acc = true;
    const bool use3Acc = (d.tilesPerRow == 3);
    const uint32_t xPadElemsAl = ((static_cast<uint32_t>(PH * PW * 16) + 255U) / 256U) * 256U;
    const uint32_t sumFloatCap = ((sumBufBytes + 511U) / 512U) * 128U;
    // 模板清零低址区（zero64 < xPad <= 64 KiB），sumF* 置其后经 ZeroF32ByTemplate 清零以支持超过 64 KiB 的缓冲区
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto zero64 = ub.Alloc<float>(64U);
    auto xPad = ub.Alloc<half>(xPadElemsAl);
    auto sumF = ub.Alloc<float>(sumFloatCap);
    LocalTensor<float> sumF1, sumF2;
    if constexpr (Allow3Acc) {
        if (use3Acc) {
            sumF1 = ub.Alloc<float>(sumFloatCap);
            sumF2 = ub.Alloc<float>(sumFloatCap);
        }
    }
    auto xBlk = ub.Alloc<half>(16U * blkMaxAl);
    auto outBlk = xBlk;
    constexpr uint32_t slots = SingleStrip ? 1U : 2U;
    auto xRawBase = ub.Alloc<half>(slots * 16U * static_cast<uint32_t>(rawChAl));
    auto xRaw0 = xRawBase, xRaw1 = SingleStrip ? xRawBase : xRawBase[16 * rawChAl];
    auto outRawBase = ub.Alloc<half>(slots * 16U * static_cast<uint32_t>(outChAl));
    auto outRaw0 = outRawBase, outRaw1 = SingleStrip ? outRawBase : outRawBase[16 * outChAl];
    auto wIdx = ub.Alloc<uint32_t>(wAl + 16U);
    auto wBlk = ub.Alloc<half>(wAl + 32U);
    auto wRaw = ub.Alloc<half>(wAl + 32U);
    LocalTensor<float> bUb;
    if (d.hasBias) {
        bUb = ub.Alloc<float>(64U);
    }
    constexpr event_t evWM2V = EVENT_ID2;
    constexpr event_t evWVM2 = EVENT_ID2;
    StaticEvPair<EVENT_ID0, EVENT_ID1> evXM2V{};
    StaticEvPair<EVENT_ID0, EVENT_ID1> evXVM2{};
    StaticEvPair<EVENT_ID0, EVENT_ID1> evYVM3{};
    StaticEvPair<EVENT_ID0, EVENT_ID1> evYM3V{};
    constexpr event_t evSV = EVENT_ID0;
    GlobalTensor<half> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ half*)x);
    wGm.SetGlobalBuffer((__gm__ half*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ half*)y);
    const int64_t firstCg = (tFirst / numStrips) / N;
    const int64_t lastCg = ((tLast - 1) / numStrips) / N;
    DataCopyPad(wRaw, wGm[firstCg * 16 * taps], DataCopyExtParams{1U, static_cast<uint32_t>(wElems) * 2U, 0U, 0U, 0U},
                DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
    if (d.hasBias) {
        DataCopy(bUb, bGm[firstCg * 16], 16);
    }
    SetFlag<HardEvent::MTE2_V>(evWM2V);
    // 首次使用没有 WAR，只有双槽流水需要给循环预置可写事件。
    if constexpr (!SingleStrip) {
        SetFlag<HardEvent::V_MTE2>(evXVM2[0]);
        SetFlag<HardEvent::V_MTE2>(evXVM2[1]);
        SetFlag<HardEvent::MTE3_V>(evYM3V[0]);
        SetFlag<HardEvent::MTE3_V>(evYM3V[1]);
    }
    IssueC16StridedLoad<SingleStrip>(xRaw0, xRaw1, xGm, tFirst, 0, kVal, S, DIL, numStrips, stripOh, N, C, H, W, OH, P,
                                     rawChAl);
    Duplicate(zero64, 0.0f, 64U);
    if (P > 0) {
        Duplicate(xPad, static_cast<half>(0), static_cast<uint32_t>(PH * PW * 16));
    }
    {
        auto wIdxI = wIdx.ReinterpretCast<int32_t>();
        for (int32_t i = 0; i < 16; ++i)
            wIdxI.SetValue(i, i * (taps * 2));
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);
        if (kVal == 3) {
            for (int32_t t = 1; t < 9; ++t) {
                Adds(wIdxI[t * 16], wIdxI, t * 2, 16);
            }
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t readyT = 1U; readyT < static_cast<uint32_t>(taps); readyT <<= 1U) {
                const uint32_t takeT =
                    (static_cast<uint32_t>(taps) - readyT < readyT) ? (static_cast<uint32_t>(taps) - readyT) : readyT;
                AddsI32Normal(wIdxI[readyT * 16U], wIdxI, static_cast<int32_t>(readyT * 2U), takeT * 16U);
                PipeBarrier<PIPE_V>();
            }
        }
    }
    const uint8_t dstRowBlks = static_cast<uint8_t>(OW * 2);
    const uint8_t src0RowBlks = static_cast<uint8_t>(S * PW);
    const uint32_t rowOutElems = static_cast<uint32_t>(OW * 16);
    const uint32_t rowInElems = static_cast<uint32_t>(W * 16);
    int64_t loadedCg = -1;
    bool firstWPreloaded = true;
    uint64_t gIter = 0;
    for (int64_t ti = tFirst; ti < tLast; ++ti) {
        const uint8_t s = static_cast<uint8_t>(gIter & 1ULL);
        if (!SingleStrip && ti + 1 < tLast) {
            IssueC16StridedLoad<SingleStrip>(xRaw0, xRaw1, xGm, ti + 1, s ^ 1U, kVal, S, DIL, numStrips, stripOh, N, C,
                                             H, W, OH, P, rawChAl);
        }
        const int64_t cgTask = ti / numStrips;
        const int32_t st = static_cast<int32_t>(ti - cgTask * numStrips);
        const int64_t cg = cgTask / N;
        const int64_t n = cgTask - cg * N;
        const int32_t ohBeg = st * stripOh;
        const int32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
        const int32_t winTop = ohBeg * S - P;
        const int32_t ihFirst = winTop > 0 ? winTop : 0;
        const int32_t winBot = (ohBeg + curOh - 1) * S + (kVal - 1) * DIL - P;
        const int32_t ihLast = (winBot < H - 1) ? winBot : (H - 1);
        const int32_t validRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
        const int32_t topPad = ihFirst - winTop;
        const int32_t winH = (curOh - 1) * S + effK;
        const int32_t padBot = winH - topPad - validRows;
        const int32_t inElemsAl = ((validRows * W + 15) / 16) * 16;
        bool cgChanged = SingleStrip || cg != loadedCg;
        if (cgChanged) {
            if (!SingleStrip && !firstWPreloaded) {
                if (loadedCg != -1) {
                    SetFlag<HardEvent::V_MTE2>(evWVM2);
                    WaitFlag<HardEvent::V_MTE2>(evWVM2);
                }
                DataCopyPad(wRaw, wGm[cg * 16 * taps],
                            DataCopyExtParams{1U, static_cast<uint32_t>(wElems) * 2U, 0U, 0U, 0U},
                            DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
                if (d.hasBias) {
                    DataCopy(bUb, bGm[cg * 16], 16);
                }
                SetFlag<HardEvent::MTE2_V>(evWM2V);
            }
            firstWPreloaded = false;
            WaitFlag<HardEvent::MTE2_V>(evWM2V);
            Gather(wBlk, wRaw, wIdx, 0U, static_cast<uint32_t>(wElems));
            if (d.hasBias) {
                Copy(bUb[16], bUb, 16ULL, 3, CopyRepeatParams{1, 1, 2, 0});
                ResetMask();
            }
            PipeBarrier<PIPE_V>();
            loadedCg = cg;
        }
        auto xRaw = s ? xRaw1 : xRaw0;
        WaitFlag<HardEvent::MTE2_V>(evXM2V[s]);
        const int32_t curOutElems = curOh * OW;
        const int32_t curOutAl = ((curOutElems + 15) / 16) * 16;
        const uint32_t curFlatElems =
            FlatS1 ? static_cast<uint32_t>(((curOh - 1) * PW + OW) * 16) : static_cast<uint32_t>(curOutAl * 16);
        const int64_t yBase = (n * C + cg * 16) * outPlane + static_cast<int64_t>(ohBeg) * OW;
        const bool directXBlk = (P == 0 && topPad == 0 && padBot == 0 && validRows > 0);
        if (validRows > 0) {
            {
                const uint8_t tReps = static_cast<uint8_t>(inElemsAl / 16);
                uint64_t src[16], dst[16];
                const uint64_t sBase = static_cast<uint64_t>(xRaw.GetPhyAddr());
                const uint64_t dBase = static_cast<uint64_t>(xBlk.GetPhyAddr());
                for (uint32_t i = 0U; i < 16U; ++i) {
                    src[i] = sBase + static_cast<uint64_t>(i) * static_cast<uint64_t>(rawChAl) * 2ULL;
                    dst[i] = dBase + static_cast<uint64_t>(i) * 32ULL;
                }
                TransDataTo5HD<half>(dst, src,
                                     TransDataTo5HDParams{false, false, tReps,
                                                          static_cast<uint16_t>(tReps == 1U ? 0U : 16U),
                                                          static_cast<uint16_t>(tReps == 1U ? 0U : 1U)});
            }
            if constexpr (!SingleStrip)
                SetFlag<HardEvent::V_MTE2>(evXVM2[s]);
            if (!directXBlk) {
                const bool needClearTopBot = !(numStrips == 1 && P > 0);
                if (needClearTopBot) {
                    if (topPad > 0)
                        Duplicate(xPad[0], static_cast<half>(0), static_cast<uint32_t>(topPad * PW * 16));
                    if (padBot > 0)
                        Duplicate(xPad[(topPad + validRows) * PW * 16], static_cast<half>(0),
                                  static_cast<uint32_t>(padBot * PW * 16));
                }
                PipeBarrier<PIPE_V>();
                if (P == 0) {
                    DataCopy(xPad[topPad * PW * 16], xBlk, static_cast<uint32_t>(validRows) * rowInElems);
                } else {
                    DataCopy(xPad[(topPad * PW + P) * 16], xBlk,
                             DataCopyParams{static_cast<uint16_t>(validRows), static_cast<uint16_t>(W), 0,
                                            static_cast<uint16_t>(2 * P)});
                }
            }
        } else {
            if constexpr (!SingleStrip)
                SetFlag<HardEvent::V_MTE2>(evXVM2[s]);
            Duplicate(xPad, static_cast<half>(0), static_cast<uint32_t>(winH * PW * 16));
            PipeBarrier<PIPE_V>();
        }
        const uint32_t sumTotB = (use3Acc ? 3U : 1U) * sumFloatCap * 4U;
        if (!directXBlk && (sumTotB + xPadElemsAl * 2U > 65536U)) {
            PipeBarrier<PIPE_V>();
        }
        ZeroF32ByTemplate(sumF, zero64, curFlatElems);
        if constexpr (Allow3Acc) {
            if (use3Acc) {
                ZeroF32ByTemplate(sumF1, zero64, curFlatElems);
                ZeroF32ByTemplate(sumF2, zero64, curFlatElems);
            }
        }
        PipeBarrier<PIPE_V>();
        // 直接执行卷积主循环（K==3 时 ConstK 编译期折叠，单函数体严格 < 8 KiB）
        {
            auto& xConv = directXBlk ? xBlk : xPad;
            if constexpr (FlatS1) {
                const BinaryRepeatParams flatRp{1, 1, 0, 8, 4, 0};
                const uint32_t accW = use3Acc ? 3U : 1U;
                uint32_t lane = 0U;
                const uint32_t dilPw16 = static_cast<uint32_t>(DIL * PW * 16);
                const uint32_t dil16 = static_cast<uint32_t>(DIL * 16);
                uint32_t wOff = 0U;
                for (int32_t kh = 0; kh < kVal; ++kh) {
                    const uint32_t rowOff = static_cast<uint32_t>(kh) * dilPw16;
                    for (int32_t kw = 0; kw < kVal; ++kw) {
                        auto& accDst = (Allow3Acc && lane == 1U) ? sumF1 : ((Allow3Acc && lane == 2U) ? sumF2 : sumF);
                        auto w16 = wBlk[wOff];
                        wOff += 16U;
                        const uint32_t pOff = rowOff + static_cast<uint32_t>(kw) * dil16;
                        uint32_t off = 0U;
                        while (off + 64U <= curFlatElems) {
                            const uint32_t remReps = (curFlatElems - off) >> 6;
                            const uint32_t reps = (remReps > 255U) ? 255U : remReps;
                            MulAddDst<float, half>(accDst[off], xConv[pOff + off], w16, 64ULL,
                                                   static_cast<uint8_t>(reps), flatRp);
                            off += reps << 6;
                        }
                        if (off < curFlatElems) {
                            MulAddDst<float, half>(accDst[off], xConv[pOff + off], w16,
                                                   static_cast<uint64_t>(curFlatElems - off), 1U, flatRp);
                        }
                        ++lane;
                        if (lane == accW) {
                            PipeBarrier<PIPE_V>();
                            lane = 0U;
                        }
                    }
                }
                if (lane != 0U)
                    PipeBarrier<PIPE_V>();
                ResetMask();
                if constexpr (Allow3Acc) {
                    if (use3Acc) {
                        Add(sumF, sumF, sumF1, curFlatElems);
                        PipeBarrier<PIPE_V>();
                        Add(sumF, sumF, sumF2, curFlatElems);
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else {
                const uint8_t sBlk = static_cast<uint8_t>(S);
                const uint8_t repeats = static_cast<uint8_t>(OW / 4);
                const uint32_t tail = static_cast<uint32_t>(OW % 4) * 16U;
                const int32_t rowLoopOps = curOh * (1 + (tail != 0U ? 1 : 0));
                const int32_t colLoopOps = (OW + 3) / 4;
                const bool useRowLoop = (S * PW > 255 || OW * 2 > 255 || colLoopOps > rowLoopOps);
                const BinaryRepeatParams rpRow{1, sBlk, 0, 8, static_cast<uint8_t>(4 * S), 0};
                const BinaryRepeatParams rpCol{1, sBlk, 0, dstRowBlks, src0RowBlks, 0};
                const uint32_t dilPw16 = static_cast<uint32_t>(DIL * PW * 16);
                const uint32_t dil16 = static_cast<uint32_t>(DIL * 16);
                const uint32_t accW = use3Acc ? 3U : 1U;
                uint32_t lane = 0U;
                uint32_t wOff = 0U;
                if (useRowLoop) {
                    const uint32_t sPw16 = static_cast<uint32_t>(S * PW * 16);
                    const uint32_t repOutOff = static_cast<uint32_t>(repeats) * 64U;
                    const uint32_t repInOff = repOutOff * static_cast<uint32_t>(S);
                    for (int32_t kh = 0; kh < kVal; ++kh) {
                        const uint32_t rowOff = static_cast<uint32_t>(kh) * dilPw16;
                        for (int32_t kw = 0; kw < kVal; ++kw) {
                            auto& accDst = (lane == 1U) ? sumF1 : ((lane == 2U) ? sumF2 : sumF);
                            auto w16 = wBlk[wOff];
                            wOff += 16U;
                            const uint32_t pOff = rowOff + static_cast<uint32_t>(kw) * dil16;
                            uint32_t xRow = pOff, yRow = 0U;
                            for (int32_t row = 0; row < curOh; ++row) {
                                if (repeats)
                                    MulAddDst<float, half>(accDst[yRow], xConv[xRow], w16, 64ULL, repeats, rpRow);
                                if (tail)
                                    MulAddDst<float, half>(accDst[yRow + repOutOff], xConv[xRow + repInOff], w16,
                                                           static_cast<uint64_t>(tail), 1U, rpRow);
                                xRow += sPw16;
                                yRow += rowOutElems;
                            }
                            ++lane;
                            if (lane == accW) {
                                PipeBarrier<PIPE_V>();
                                lane = 0U;
                            }
                        }
                    }
                } else {
                    const uint8_t ohU8 = static_cast<uint8_t>(curOh);
                    const uint32_t sU32 = static_cast<uint32_t>(S);
                    const uint32_t colFull = rowOutElems & ~63U;
                    const uint32_t colTail = rowOutElems & 63U;
                    const uint32_t colFullIn = colFull * sU32;
                    for (int32_t kh = 0; kh < kVal; ++kh) {
                        const uint32_t rowOff = static_cast<uint32_t>(kh) * dilPw16;
                        for (int32_t kw = 0; kw < kVal; ++kw) {
                            auto& accDst = (lane == 1U) ? sumF1 : ((lane == 2U) ? sumF2 : sumF);
                            auto w16 = wBlk[wOff];
                            wOff += 16U;
                            const uint32_t pOff = rowOff + static_cast<uint32_t>(kw) * dil16;
                            for (uint32_t col = 0U; col < colFull; col += 64U) {
                                MulAddDst<float, half>(accDst[col], xConv[pOff + col * sU32], w16, 64ULL, ohU8, rpCol);
                            }
                            if (colTail > 0U) {
                                MulAddDst<float, half>(accDst[colFull], xConv[pOff + colFullIn], w16,
                                                       static_cast<uint64_t>(colTail), ohU8, rpCol);
                            }
                            ++lane;
                            if (lane == accW) {
                                PipeBarrier<PIPE_V>();
                                lane = 0U;
                            }
                        }
                    }
                }
                if (lane != 0U)
                    PipeBarrier<PIPE_V>();
                ResetMask();
                if (use3Acc) {
                    Add(sumF, sumF, sumF1, curFlatElems);
                    PipeBarrier<PIPE_V>();
                    Add(sumF, sumF, sumF2, curFlatElems);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        if (d.hasBias)
            AddChannelBiasTile(sumF, bUb, curFlatElems);
        if constexpr (FlatS1) {
            CastC16CompactRows(outBlk, sumF, static_cast<uint32_t>(curOh), static_cast<uint32_t>(OW),
                               static_cast<uint32_t>(PW));
            PipeBarrier<PIPE_V>(); // RAW：反向转置之前，等紧凑 FP16 输出写完。
        } else {
            Cast(outBlk, sumF, RoundMode::CAST_RINT, static_cast<uint32_t>(curOutAl * 16));
            PipeBarrier<PIPE_V>();
        }
        auto outRaw = s ? outRaw1 : outRaw0;
        if constexpr (!SingleStrip)
            WaitFlag<HardEvent::MTE3_V>(evYM3V[s]);
        {
            const uint8_t tReps = static_cast<uint8_t>(curOutAl / 16);
            uint64_t src[16], dst[16];
            const uint64_t sBase = static_cast<uint64_t>(outBlk.GetPhyAddr());
            const uint64_t dBase = static_cast<uint64_t>(outRaw.GetPhyAddr());
            for (uint32_t i = 0U; i < 16U; ++i) {
                src[i] = sBase + static_cast<uint64_t>(i) * 32ULL;
                dst[i] = dBase + static_cast<uint64_t>(i) * static_cast<uint64_t>(outChAl) * 2ULL;
            }
            TransDataTo5HD<half>(dst, src,
                                 TransDataTo5HDParams{false, false, tReps, static_cast<uint16_t>(tReps == 1U ? 0U : 1U),
                                                      static_cast<uint16_t>(tReps == 1U ? 0U : 16U)});
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(evYVM3[s]);
        WaitFlag<HardEvent::V_MTE3>(evYVM3[s]);
        const int64_t dstGapBlks = (outPlane - curOutElems) / 16;
        if ((curOutElems % 16) == 0 && (outPlane % 16) == 0 && (yBase % 16) == 0 &&
            (curOutElems / 16) <= DwLimit::kMaxField16 && dstGapBlks >= 0 && dstGapBlks <= DwLimit::kMaxField16) {
            const uint16_t bLen = static_cast<uint16_t>(curOutElems / 16);
            const uint16_t sStr = static_cast<uint16_t>((outChAl - curOutElems) / 16);
            const uint16_t dStr = static_cast<uint16_t>(dstGapBlks);
            DataCopy(yGm[yBase], outRaw, DataCopyParams{16, bLen, sStr, dStr});
        } else {
            const uint32_t srcGapY = static_cast<uint32_t>((outChAl - curOutAl) / 16);
            const uint32_t dstGapY = static_cast<uint32_t>((outPlane - static_cast<int64_t>(curOutElems)) * 2);
            DataCopyPad(yGm[yBase], outRaw,
                        DataCopyExtParams{16U, static_cast<uint32_t>(curOutElems) * 2U, srcGapY, dstGapY, 0U});
        }
        SetFlag<HardEvent::MTE3_V>(evYM3V[s]);
        ++gIter;
    }
    if constexpr (SingleStrip) {
        // RAW：返回前确认唯一输出槽的 MTE3 写回已完成。
        WaitFlag<HardEvent::MTE3_V>(evYM3V[0]);
    } else {
        WaitFlag<HardEvent::V_MTE2>(evXVM2[0]);
        WaitFlag<HardEvent::V_MTE2>(evXVM2[1]);
        WaitFlag<HardEvent::MTE3_V>(evYM3V[0]);
        WaitFlag<HardEvent::MTE3_V>(evYM3V[1]);
    }
}

__aicore__ static inline void IssueC8StridedFloatLoad(const LocalTensor<float>& xRaw0, const LocalTensor<float>& xRaw1,
                                                      const GlobalTensor<float>& xGm, int64_t taskIdx, uint8_t slot,
                                                      int32_t kVal, int32_t S, int32_t DIL, int32_t numStrips,
                                                      int32_t stripOh, int32_t N, int32_t C, int32_t H, int32_t W,
                                                      int32_t OH, int32_t P, int32_t rawChAl)
{
    const int64_t cgTask = taskIdx / numStrips;
    const int32_t st = static_cast<int32_t>(taskIdx - cgTask * numStrips);
    const int64_t cg = cgTask / N;
    const int64_t n = cgTask - cg * N;
    const int64_t inPlane = static_cast<int64_t>(H) * W;
    auto dst = slot ? xRaw1 : xRaw0;
    const event_t evSlot = slot ? EVENT_ID1 : EVENT_ID0;
    WaitFlag<HardEvent::V_MTE2>(evSlot);
    const int32_t ohBeg = st * stripOh;
    const int32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
    const int32_t winTop = ohBeg * S - P;
    const int32_t ihFirst = winTop > 0 ? winTop : 0;
    const int32_t winBot = (ohBeg + curOh - 1) * S + (kVal - 1) * DIL - P;
    const int32_t ihLast = (winBot < H - 1) ? winBot : (H - 1);
    const int32_t validRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
    const int32_t elemsPerCh = validRows * W;
    const int64_t gmBase = (n * C + cg * 8) * inPlane + static_cast<int64_t>(ihFirst) * W;
    if (elemsPerCh > 0) {
        const int64_t srcGapBlks = (inPlane - elemsPerCh) / 8;
        if ((elemsPerCh % 8) == 0 && (inPlane % 8) == 0 && (gmBase % 8) == 0 &&
            (elemsPerCh / 8) <= DwLimit::kMaxField16 && srcGapBlks >= 0 && srcGapBlks <= DwLimit::kMaxField16) {
            const uint16_t bLen = static_cast<uint16_t>(elemsPerCh / 8);
            const uint16_t sStr = static_cast<uint16_t>(srcGapBlks);
            const uint16_t dStr = static_cast<uint16_t>((rawChAl - elemsPerCh) / 8);
            DataCopy(dst, xGm[gmBase], DataCopyParams{8, bLen, sStr, dStr});
        } else {
            const int32_t vAl = ((elemsPerCh + 7) / 8) * 8;
            const uint32_t srcGapBytes = static_cast<uint32_t>((inPlane - static_cast<int64_t>(elemsPerCh)) * 4);
            const uint32_t dstGapBlks = static_cast<uint32_t>((rawChAl - vAl) / 8);
            const uint8_t rPad = static_cast<uint8_t>(vAl - elemsPerCh);
            DataCopyPad(dst, xGm[gmBase],
                        DataCopyExtParams{8U, static_cast<uint32_t>(elemsPerCh) * 4U, srcGapBytes, dstGapBlks, 0U},
                        DataCopyPadExtParams<float>{rPad != 0U, 0U, rPad, 0.0f});
        }
    }
    SetFlag<HardEvent::MTE2_V>(evSlot);
}

template <bool FlatS1>
__aicore__ __attribute__((noinline)) void RunC8StridedFloat(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                            const DepthwiseConv2DTilingData* data)
{
    const DepthwiseConv2DTilingData d = *data;
    const int32_t kVal = static_cast<int32_t>(d.kh);
    const int32_t taps = kVal * kVal;
    const int32_t wElems = 8 * taps;
    const uint32_t wAl = ((static_cast<uint32_t>(wElems) + 7U) / 8U) * 8U;
    const int32_t N = static_cast<int32_t>(d.n);
    const int32_t C = static_cast<int32_t>(d.c);
    const int32_t H = static_cast<int32_t>(d.h);
    const int32_t W = static_cast<int32_t>(d.w);
    const int32_t OH = static_cast<int32_t>(d.oh);
    const int32_t OW = static_cast<int32_t>(d.ow);
    const int32_t S = FlatS1 ? 1 : static_cast<int32_t>(d.stride);
    const int32_t P = static_cast<int32_t>(d.pad);
    const int32_t DIL = static_cast<int32_t>(d.dilation);
    const int32_t effK = (kVal - 1) * DIL + 1;
    const int32_t stripOh = static_cast<int32_t>(d.tileRows);
    const int32_t numStrips = (OH + stripOh - 1) / stripOh;
    const int64_t cgCount = C / 8;
    const int64_t totalTasks = static_cast<int64_t>(N) * cgCount * static_cast<int64_t>(numStrips);
    const int64_t blk = static_cast<int64_t>(GetBlockIdx());
    const int64_t bnum = static_cast<int64_t>(GetBlockNum());
    if (blk >= totalTasks)
        return;
    const int64_t base = totalTasks / bnum, extra = totalTasks % bnum;
    const int64_t tFirst = blk * base + (blk < extra ? blk : extra);
    const int64_t tLast = (blk + 1) * base + ((blk + 1) < extra ? (blk + 1) : extra);
    if (tFirst >= tLast)
        return;
    const int32_t maxInRows = (stripOh - 1) * S + effK;
    const int32_t rawChAl = ((maxInRows * W + 15) / 16) * 16;
    const int32_t PW = W + 2 * P;
    const int32_t PH = maxInRows;
    const int32_t outChAl = ((stripOh * OW + 15) / 16) * 16;
    const uint32_t blkMaxAl = (rawChAl > outChAl) ? static_cast<uint32_t>(rawChAl) : static_cast<uint32_t>(outChAl);
    const uint32_t flatSumPix =
        FlatS1 ? static_cast<uint32_t>((stripOh - 1) * PW + OW) : static_cast<uint32_t>(outChAl);
    const uint32_t sumPixAl = ((flatSumPix + 15U) / 16U) * 16U;
    const uint32_t sumBytes = sumPixAl * 8U * 4U;
    const uint32_t sumBufBytes = (sumBytes > 1088U) ? sumBytes : 1088U;
    const int64_t inPlane = static_cast<int64_t>(H) * W;
    const int64_t outPlane = static_cast<int64_t>(OH) * OW;
    const uint32_t accWays = (d.tilesPerRow >= 1 && d.tilesPerRow <= 3) ? static_cast<uint32_t>(d.tilesPerRow) : 1U;
    const uint32_t sumFloatCap = ((sumBufBytes + 31U) / 32U) * 8U;
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    // 模板清零低址区（zero64 < xPad <= 64 KiB），sumF* 置其后经 ZeroF32ByTemplate 清零以支持超过 64 KiB 的缓冲区
    auto zero64 = ub.Alloc<float>(64U);
    auto xPad = ub.Alloc<float>(static_cast<uint32_t>(PH * PW * 8));
    auto sumF = ub.Alloc<float>(sumFloatCap);
    LocalTensor<float> sumF1, sumF2;
    if (accWays >= 2U)
        sumF1 = ub.Alloc<float>(sumFloatCap);
    if (accWays >= 3U)
        sumF2 = ub.Alloc<float>(sumFloatCap);
    auto xBlk = ub.Alloc<float>(8U * blkMaxAl);
    auto wIdx = ub.Alloc<uint32_t>(wAl + 16U);
    auto wBlk = ub.Alloc<float>(wAl + 16U);
    auto wRaw = ub.Alloc<float>(wAl + 16U);
    LocalTensor<float> bUb;
    if (d.hasBias)
        bUb = ub.Alloc<float>(64U);
    auto xRawBase = ub.Alloc<float>(2U * 8U * static_cast<uint32_t>(rawChAl));
    auto xRaw0 = xRawBase, xRaw1 = xRawBase[8 * rawChAl];
    auto outRawBase = ub.Alloc<float>(2U * 8U * static_cast<uint32_t>(outChAl));
    auto outRaw0 = outRawBase, outRaw1 = outRawBase[8 * outChAl];
    constexpr event_t evWM2V = EVENT_ID2;
    constexpr event_t evWVM2 = EVENT_ID2;
    StaticEvPair<EVENT_ID0, EVENT_ID1> evXM2V{};
    StaticEvPair<EVENT_ID0, EVENT_ID1> evXVM2{};
    StaticEvPair<EVENT_ID0, EVENT_ID1> evYVM3{};
    StaticEvPair<EVENT_ID0, EVENT_ID1> evYM3V{};
    constexpr event_t evSV = EVENT_ID0;
    GlobalTensor<float> xGm, wGm, bGm, yGm;
    xGm.SetGlobalBuffer((__gm__ float*)x);
    wGm.SetGlobalBuffer((__gm__ float*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ float*)y);
    const int64_t firstCg = (tFirst / numStrips) / N;
    DataCopy(wRaw, wGm[firstCg * 8 * taps], static_cast<uint32_t>(wElems));
    if (d.hasBias) {
        DataCopy(bUb, bGm[firstCg * 8], 8U);
    }
    SetFlag<HardEvent::MTE2_V>(evWM2V);
    SetFlag<HardEvent::V_MTE2>(evXVM2[0]);
    SetFlag<HardEvent::V_MTE2>(evXVM2[1]);
    SetFlag<HardEvent::MTE3_V>(evYM3V[0]);
    SetFlag<HardEvent::MTE3_V>(evYM3V[1]);
    IssueC8StridedFloatLoad(xRaw0, xRaw1, xGm, tFirst, 0, kVal, S, DIL, numStrips, stripOh, N, C, H, W, OH, P, rawChAl);
    Duplicate(zero64, 0.0f, 64U);
    if (P > 0) {
        Duplicate(xPad, 0.0f, static_cast<uint32_t>(PH * PW * 8));
    }
    {
        auto wIdxI = wIdx.ReinterpretCast<int32_t>();
        for (int32_t i = 0; i < 8; ++i)
            wIdxI.SetValue(i, i * (taps * 4));
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);
        if (kVal == 3) {
            for (int32_t t = 1; t < 9; ++t) {
                Adds(wIdxI[t * 8], wIdxI, t * 4, 8);
            }
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t readyT = 1U; readyT < static_cast<uint32_t>(taps); readyT <<= 1U) {
                const uint32_t takeT =
                    (static_cast<uint32_t>(taps) - readyT < readyT) ? (static_cast<uint32_t>(taps) - readyT) : readyT;
                AddsI32Normal(wIdxI[readyT * 8U], wIdxI, static_cast<int32_t>(readyT * 4U), takeT * 8U);
                PipeBarrier<PIPE_V>();
            }
        }
    }
    const uint8_t dstRowBlks = static_cast<uint8_t>(OW);
    const uint8_t src0RowBlks = static_cast<uint8_t>(S * PW);
    const uint8_t src0BlkStr = static_cast<uint8_t>(S);
    int64_t loadedCg = -1;
    bool firstWPreloaded = true;
    uint64_t gIter = 0;
    for (int64_t ti = tFirst; ti < tLast; ++ti) {
        const uint8_t s = static_cast<uint8_t>(gIter & 1ULL);
        if (ti + 1 < tLast) {
            IssueC8StridedFloatLoad(xRaw0, xRaw1, xGm, ti + 1, s ^ 1U, kVal, S, DIL, numStrips, stripOh, N, C, H, W, OH,
                                    P, rawChAl);
        }
        const int64_t cgTask = ti / numStrips;
        const int32_t st = static_cast<int32_t>(ti - cgTask * numStrips);
        const int64_t cg = cgTask / N;
        const int64_t n = cgTask - cg * N;
        const int32_t ohBeg = st * stripOh;
        const int32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
        const int32_t winTop = ohBeg * S - P;
        const int32_t ihFirst = winTop > 0 ? winTop : 0;
        const int32_t winBot = (ohBeg + curOh - 1) * S + (kVal - 1) * DIL - P;
        const int32_t ihLast = (winBot < H - 1) ? winBot : (H - 1);
        const int32_t validRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
        const int32_t topPad = ihFirst - winTop;
        const int32_t winH = (curOh - 1) * S + effK;
        const int32_t padBot = winH - topPad - validRows;
        const int32_t inElemsAl16 = ((validRows * W + 15) / 16) * 16;
        const bool cgChanged = (cg != loadedCg);
        if (cgChanged) {
            if (!firstWPreloaded) {
                if (loadedCg != -1) {
                    SetFlag<HardEvent::V_MTE2>(evWVM2);
                    WaitFlag<HardEvent::V_MTE2>(evWVM2);
                }
                DataCopy(wRaw, wGm[cg * 8 * taps], static_cast<uint32_t>(wElems));
                if (d.hasBias) {
                    DataCopy(bUb, bGm[cg * 8], 8U);
                }
                SetFlag<HardEvent::MTE2_V>(evWM2V);
            }
            firstWPreloaded = false;
            WaitFlag<HardEvent::MTE2_V>(evWM2V);
            Gather(wBlk, wRaw, wIdx, 0U, static_cast<uint32_t>(wElems));
            if (d.hasBias) {
                Copy(bUb[8], bUb, 8ULL, 7U, CopyRepeatParams{1, 1, 1, 0});
            }
            PipeBarrier<PIPE_V>();
            ResetMask();
            loadedCg = cg;
        }
        auto xRaw = s ? xRaw1 : xRaw0;
        WaitFlag<HardEvent::MTE2_V>(evXM2V[s]);
        const int32_t curOutElems = curOh * OW;
        const int32_t curOutAl16 = ((curOutElems + 15) / 16) * 16;
        const uint32_t curFlatElems =
            FlatS1 ? static_cast<uint32_t>(((curOh - 1) * PW + OW) * 8) : static_cast<uint32_t>(curOutAl16 * 8);
        const int64_t yBase = (n * C + cg * 8) * outPlane + static_cast<int64_t>(ohBeg) * OW;
        const bool directXBlk = (P == 0 && topPad == 0 && padBot == 0 && validRows > 0);
        if (validRows > 0) {
            {
                const uint8_t tReps = static_cast<uint8_t>(inElemsAl16 / 16);
                uint64_t srcA[16], dstA[16];
                const uint64_t sBase = static_cast<uint64_t>(xRaw.GetPhyAddr());
                const uint64_t dBase = static_cast<uint64_t>(xBlk.GetPhyAddr());
                for (uint32_t i = 0U; i < 16U; ++i) {
                    const uint32_t ch = i & 7U;
                    const uint32_t hi = i >> 3;
                    srcA[i] = sBase + (static_cast<uint64_t>(ch) * static_cast<uint64_t>(rawChAl) +
                                       static_cast<uint64_t>(hi * 8U)) *
                                          4ULL;
                    const uint32_t k = i >> 1;
                    const uint32_t halfPart = i & 1U;
                    dstA[i] = dBase + static_cast<uint64_t>(k + halfPart * 8U) * 32ULL;
                }
                TransDataTo5HD<float>(dstA, srcA,
                                      TransDataTo5HDParams{false, false, tReps,
                                                           static_cast<uint16_t>(tReps == 1U ? 0U : 16U),
                                                           static_cast<uint16_t>(tReps == 1U ? 0U : 2U)});
            }
            SetFlag<HardEvent::V_MTE2>(evXVM2[s]);
            if (!directXBlk) {
                const bool needClearTopBot = !(numStrips == 1 && P > 0);
                if (needClearTopBot) {
                    if (topPad > 0)
                        Duplicate(xPad[0], 0.0f, static_cast<uint32_t>(topPad * PW * 8));
                    if (padBot > 0)
                        Duplicate(xPad[(topPad + validRows) * PW * 8], 0.0f, static_cast<uint32_t>(padBot * PW * 8));
                }
                PipeBarrier<PIPE_V>();
                if (P == 0) {
                    DataCopy(xPad[topPad * PW * 8], xBlk, static_cast<uint32_t>(validRows * W * 8));
                } else {
                    DataCopy(xPad[(topPad * PW + P) * 8], xBlk,
                             DataCopyParams{static_cast<uint16_t>(validRows), static_cast<uint16_t>(W), 0U,
                                            static_cast<uint16_t>(2 * P)});
                }
            }
        } else {
            SetFlag<HardEvent::V_MTE2>(evXVM2[s]);
            Duplicate(xPad, 0.0f, static_cast<uint32_t>(winH * PW * 8));
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        // 直接执行卷积主循环（FlatS1 与 !FlatS1 均采用 Mul 首写省去 3 遍清零 + 末尾高精度 Bias）
        {
            auto& xConv = directXBlk ? xBlk : xPad;
            if constexpr (FlatS1) {
                // 一个 32B 块包含全部 8 个通道的权重，块步长 0 将其广播到各输出像素。
                const BinaryRepeatParams flatRp{1, 1, 0, 8, 8, 0};
                const uint32_t flatReps = curFlatElems >> 6;
                const uint32_t flatTail = curFlatElems & 63U;
                const uint32_t flatFull = flatReps << 6;
                const bool flatSingle = (flatReps <= 255U);
                const uint32_t dilPw8 = static_cast<uint32_t>(DIL * PW * 8);
                const uint32_t dil8 = static_cast<uint32_t>(DIL * 8);
                const uint32_t kU = static_cast<uint32_t>(kVal);
                const uint32_t tapsU = static_cast<uint32_t>(taps);
                if (flatSingle && accWays == 3U && tapsU >= 3U) {
                    const uint8_t rU8 = static_cast<uint8_t>(flatReps);
                    const uint64_t tU64 = static_cast<uint64_t>(flatTail);
                    // 首 3 tap 直接 Mul 覆写 sumF/sumF1/sumF2（免 3 遍清零写）
                    {
                        const uint32_t p0 = 0U, p1 = dil8, p2 = 2U * dil8;
                        if (flatReps > 0U) {
                            Mul(sumF, xConv[p0], wBlk[0U], 64ULL, rU8, flatRp);
                            Mul(sumF1, xConv[p1], wBlk[8U], 64ULL, rU8, flatRp);
                            Mul(sumF2, xConv[p2], wBlk[16U], 64ULL, rU8, flatRp);
                        }
                        if (flatTail > 0U) {
                            Mul(sumF[flatFull], xConv[p0 + flatFull], wBlk[0U], tU64, 1U, flatRp);
                            Mul(sumF1[flatFull], xConv[p1 + flatFull], wBlk[8U], tU64, 1U, flatRp);
                            Mul(sumF2[flatFull], xConv[p2 + flatFull], wBlk[16U], tU64, 1U, flatRp);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    uint32_t t = 3U;
                    uint32_t kh0 = (3U >= kU) ? 1U : 0U;
                    uint32_t kw0 = (3U >= kU) ? (3U - kU) : 3U;
#define C8_STEP_COORD(r_, c_)                                                                                          \
    do {                                                                                                               \
        if (++(c_) == kU) {                                                                                            \
            (c_) = 0U;                                                                                                 \
            ++(r_);                                                                                                    \
        }                                                                                                              \
    } while (0)
                    while (t + 3U <= tapsU) {
                        const uint32_t p0 = kh0 * dilPw8 + kw0 * dil8;
                        C8_STEP_COORD(kh0, kw0);
                        const uint32_t p1 = kh0 * dilPw8 + kw0 * dil8;
                        C8_STEP_COORD(kh0, kw0);
                        const uint32_t p2 = kh0 * dilPw8 + kw0 * dil8;
                        C8_STEP_COORD(kh0, kw0);
                        const uint32_t w0 = t * 8U;
                        if (flatReps > 0U) {
                            MulAddDst<float, float>(sumF, xConv[p0], wBlk[w0], 64ULL, rU8, flatRp);
                            MulAddDst<float, float>(sumF1, xConv[p1], wBlk[w0 + 8U], 64ULL, rU8, flatRp);
                            MulAddDst<float, float>(sumF2, xConv[p2], wBlk[w0 + 16U], 64ULL, rU8, flatRp);
                        }
                        if (flatTail > 0U) {
                            MulAddDst<float, float>(sumF[flatFull], xConv[p0 + flatFull], wBlk[w0], tU64, 1U, flatRp);
                            MulAddDst<float, float>(sumF1[flatFull], xConv[p1 + flatFull], wBlk[w0 + 8U], tU64, 1U,
                                                    flatRp);
                            MulAddDst<float, float>(sumF2[flatFull], xConv[p2 + flatFull], wBlk[w0 + 16U], tU64, 1U,
                                                    flatRp);
                        }
                        PipeBarrier<PIPE_V>();
                        t += 3U;
                    }
                    uint32_t remLane = 0U;
                    while (t < tapsU) {
                        const uint32_t p = kh0 * dilPw8 + kw0 * dil8;
                        C8_STEP_COORD(kh0, kw0);
                        auto& dstAcc = (remLane == 0U) ? sumF : sumF1;
                        const uint32_t w0 = t * 8U;
                        if (flatReps > 0U)
                            MulAddDst<float, float>(dstAcc, xConv[p], wBlk[w0], 64ULL, rU8, flatRp);
                        if (flatTail > 0U)
                            MulAddDst<float, float>(dstAcc[flatFull], xConv[p + flatFull], wBlk[w0], tU64, 1U, flatRp);
                        ++remLane;
                        ++t;
                    }
#undef C8_STEP_COORD
                    if (remLane != 0U)
                        PipeBarrier<PIPE_V>();
                } else {
                    uint32_t lane = 0U;
                    uint32_t wOff = 0U;
                    uint32_t tapIdx = 0U;
                    for (int32_t kh = 0; kh < kVal; ++kh) {
                        const uint32_t rowBase = static_cast<uint32_t>(kh) * dilPw8;
                        for (int32_t kw = 0; kw < kVal; ++kw) {
                            const uint32_t pBase = rowBase + static_cast<uint32_t>(kw) * dil8;
                            auto& dstAcc = (lane == 0U) ? sumF : ((lane == 1U) ? sumF1 : sumF2);
                            if (tapIdx < accWays) {
                                if (flatSingle) {
                                    if (flatReps > 0U)
                                        Mul(dstAcc, xConv[pBase], wBlk[wOff], 64ULL, static_cast<uint8_t>(flatReps),
                                            flatRp);
                                    if (flatTail > 0U)
                                        Mul(dstAcc[flatFull], xConv[pBase + flatFull], wBlk[wOff],
                                            static_cast<uint64_t>(flatTail), 1U, flatRp);
                                } else {
                                    uint32_t off = 0U;
                                    while (off + 64U <= curFlatElems) {
                                        const uint32_t remReps = (curFlatElems - off) >> 6;
                                        const uint32_t reps = (remReps > 255U) ? 255U : remReps;
                                        Mul(dstAcc[off], xConv[pBase + off], wBlk[wOff], 64ULL,
                                            static_cast<uint8_t>(reps), flatRp);
                                        off += reps << 6;
                                    }
                                    if (off < curFlatElems)
                                        Mul(dstAcc[off], xConv[pBase + off], wBlk[wOff],
                                            static_cast<uint64_t>(curFlatElems - off), 1U, flatRp);
                                }
                            } else if (flatSingle) {
                                if (flatReps > 0U)
                                    MulAddDst<float, float>(dstAcc, xConv[pBase], wBlk[wOff], 64ULL,
                                                            static_cast<uint8_t>(flatReps), flatRp);
                                if (flatTail > 0U)
                                    MulAddDst<float, float>(dstAcc[flatFull], xConv[pBase + flatFull], wBlk[wOff],
                                                            static_cast<uint64_t>(flatTail), 1U, flatRp);
                            } else {
                                uint32_t off = 0U;
                                while (off + 64U <= curFlatElems) {
                                    const uint32_t remReps = (curFlatElems - off) >> 6;
                                    const uint32_t reps = (remReps > 255U) ? 255U : remReps;
                                    MulAddDst<float, float>(dstAcc[off], xConv[pBase + off], wBlk[wOff], 64ULL,
                                                            static_cast<uint8_t>(reps), flatRp);
                                    off += reps << 6;
                                }
                                if (off < curFlatElems) {
                                    MulAddDst<float, float>(dstAcc[off], xConv[pBase + off], wBlk[wOff],
                                                            static_cast<uint64_t>(curFlatElems - off), 1U, flatRp);
                                }
                            }
                            wOff += 8U;
                            ++tapIdx;
                            ++lane;
                            if (lane == accWays) {
                                PipeBarrier<PIPE_V>();
                                lane = 0U;
                            }
                        }
                    }
                    if (lane != 0U)
                        PipeBarrier<PIPE_V>();
                }
                ResetMask();
                if (accWays >= 2U) {
                    Add(sumF, sumF, sumF1, curFlatElems);
                    PipeBarrier<PIPE_V>();
                }
                if (accWays >= 3U) {
                    Add(sumF, sumF, sumF2, curFlatElems);
                    PipeBarrier<PIPE_V>();
                }
                if (d.hasBias) {
                    if (flatSingle) {
                        if (flatReps > 0U)
                            Add(sumF, sumF, bUb, 64ULL, static_cast<uint8_t>(flatReps), flatRp);
                        if (flatTail > 0U)
                            Add(sumF[flatFull], sumF[flatFull], bUb, static_cast<uint64_t>(flatTail), 1U, flatRp);
                    } else {
                        uint32_t off = 0U;
                        while (off + 64U <= curFlatElems) {
                            const uint32_t remReps = (curFlatElems - off) >> 6;
                            const uint32_t reps = (remReps > 255U) ? 255U : remReps;
                            Add(sumF[off], sumF[off], bUb, 64ULL, static_cast<uint8_t>(reps), flatRp);
                            off += reps << 6;
                        }
                        if (off < curFlatElems)
                            Add(sumF[off], sumF[off], bUb, static_cast<uint64_t>(curFlatElems - off), 1U, flatRp);
                    }
                    ResetMask();
                    PipeBarrier<PIPE_V>();
                }
            } else {
                const BinaryRepeatParams strRp{1, src0BlkStr, 0, dstRowBlks, src0RowBlks, 0};
                const uint32_t validOutElems = static_cast<uint32_t>(curOh * OW * 8);
                uint32_t lane = 0U;
                uint32_t wOff = 0U;
                uint32_t tapIdx = 0U;
                for (int32_t kh = 0; kh < kVal; ++kh) {
                    for (int32_t kw = 0; kw < kVal; ++kw) {
                        const uint32_t pBase = static_cast<uint32_t>((kh * DIL * PW + kw * DIL) * 8);
                        auto& dstAcc = (lane == 0U) ? sumF : ((lane == 1U) ? sumF1 : sumF2);
                        if (tapIdx < accWays) {
                            for (uint32_t ow0 = 0U; ow0 < static_cast<uint32_t>(OW); ow0 += 8U) {
                                const uint32_t curC =
                                    (static_cast<uint32_t>(OW) - ow0 > 8U) ? 8U : (static_cast<uint32_t>(OW) - ow0);
                                Mul(dstAcc[ow0 * 8U], xConv[pBase + ow0 * static_cast<uint32_t>(S * 8)], wBlk[wOff],
                                    static_cast<uint64_t>(curC * 8U), static_cast<uint8_t>(curOh), strRp);
                            }
                        } else {
                            for (uint32_t ow0 = 0U; ow0 < static_cast<uint32_t>(OW); ow0 += 8U) {
                                const uint32_t curC =
                                    (static_cast<uint32_t>(OW) - ow0 > 8U) ? 8U : (static_cast<uint32_t>(OW) - ow0);
                                MulAddDst<float, float>(
                                    dstAcc[ow0 * 8U], xConv[pBase + ow0 * static_cast<uint32_t>(S * 8)], wBlk[wOff],
                                    static_cast<uint64_t>(curC * 8U), static_cast<uint8_t>(curOh), strRp);
                            }
                        }
                        wOff += 8U;
                        ++tapIdx;
                        ++lane;
                        if (lane == accWays) {
                            PipeBarrier<PIPE_V>();
                            lane = 0U;
                        }
                    }
                }
                if (lane != 0U)
                    PipeBarrier<PIPE_V>();
                ResetMask();
                if (accWays >= 2U) {
                    Add(sumF, sumF, sumF1, validOutElems);
                    PipeBarrier<PIPE_V>();
                }
                if (accWays >= 3U) {
                    Add(sumF, sumF, sumF2, validOutElems);
                    PipeBarrier<PIPE_V>();
                }
                if (d.hasBias) {
                    AddChannelBiasTile(sumF, bUb, validOutElems);
                }
            }
        }
        const bool needCompact = (FlatS1 && curOh > 1 && PW > OW);
        if (needCompact) {
            DataCopy(xBlk, sumF,
                     DataCopyParams{static_cast<uint16_t>(curOh), static_cast<uint16_t>(OW),
                                    static_cast<uint16_t>(PW - OW), 0U});
            PipeBarrier<PIPE_V>();
        }
        auto& transSrc = needCompact ? xBlk : sumF;
        auto outRaw = s ? outRaw1 : outRaw0;
        WaitFlag<HardEvent::MTE3_V>(evYM3V[s]);
        {
            const uint8_t tReps = static_cast<uint8_t>(curOutAl16 / 16);
            uint64_t srcA[16], dstA[16];
            const uint64_t sBase = static_cast<uint64_t>(transSrc.GetPhyAddr());
            const uint64_t dBase = static_cast<uint64_t>(outRaw.GetPhyAddr());
            for (uint32_t i = 0U; i < 16U; ++i) {
                srcA[i] = sBase + static_cast<uint64_t>(i) * 32ULL;
                dstA[i] = dBase + (static_cast<uint64_t>(i >> 1) * static_cast<uint64_t>(outChAl) +
                                   static_cast<uint64_t>((i & 1U) * 8U)) *
                                      4ULL;
            }
            TransDataTo5HD<float>(dstA, srcA,
                                  TransDataTo5HDParams{false, false, tReps,
                                                       static_cast<uint16_t>(tReps == 1U ? 0U : 2U),
                                                       static_cast<uint16_t>(tReps == 1U ? 0U : 16U)});
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(evYVM3[s]);
        WaitFlag<HardEvent::V_MTE3>(evYVM3[s]);
        const int64_t dstGapBlks = (outPlane - curOutElems) / 8;
        if ((curOutElems % 8) == 0 && (outPlane % 8) == 0 && (yBase % 8) == 0 &&
            (curOutElems / 8) <= DwLimit::kMaxField16 && dstGapBlks >= 0 && dstGapBlks <= DwLimit::kMaxField16) {
            const uint16_t bLen = static_cast<uint16_t>(curOutElems / 8);
            const uint16_t sStr = static_cast<uint16_t>((outChAl - curOutElems) / 8);
            const uint16_t dStr = static_cast<uint16_t>(dstGapBlks);
            DataCopy(yGm[yBase], outRaw, DataCopyParams{8, bLen, sStr, dStr});
        } else {
            const uint32_t oAl8 = static_cast<uint32_t>(((curOutElems + 7) / 8) * 8);
            const uint32_t srcGapY = (static_cast<uint32_t>(outChAl) - oAl8) / 8U;
            const uint32_t dstGapY = static_cast<uint32_t>((outPlane - static_cast<int64_t>(curOutElems)) * 4);
            DataCopyPad(yGm[yBase], outRaw,
                        DataCopyExtParams{8U, static_cast<uint32_t>(curOutElems) * 4U, srcGapY, dstGapY, 0U});
        }
        SetFlag<HardEvent::MTE3_V>(evYM3V[s]);
        ++gIter;
    }
    WaitFlag<HardEvent::V_MTE2>(evXVM2[0]);
    WaitFlag<HardEvent::V_MTE2>(evXVM2[1]);
    WaitFlag<HardEvent::MTE3_V>(evYM3V[0]);
    WaitFlag<HardEvent::MTE3_V>(evYM3V[1]);
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunHorizTrans1D(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                          const DepthwiseConv2DTilingData* data)
{
    constexpr uint32_t R = 32U / static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    const DepthwiseConv2DTilingData d = *data;
    const uint32_t N = static_cast<uint32_t>(d.n);
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t OH = static_cast<uint32_t>(d.oh);
    const uint32_t OW = static_cast<uint32_t>(d.ow);
    const uint32_t KW = static_cast<uint32_t>(d.kw);
    const uint32_t P = static_cast<uint32_t>(d.pad);
    const uint32_t DIL = static_cast<uint32_t>(d.dilation);
    const uint32_t numRb = (OH + R - 1U) / R;
    const uint64_t totalTasks = static_cast<uint64_t>(N) * static_cast<uint64_t>(C) * static_cast<uint64_t>(numRb);
    const uint64_t blk = static_cast<uint64_t>(GetBlockIdx());
    const uint64_t bnum = static_cast<uint64_t>(GetBlockNum());
    const uint64_t base = totalTasks / bnum, extra = totalTasks % bnum;
    const uint64_t tBeg = blk * base + (blk < extra ? blk : extra);
    const uint64_t tEnd = (blk + 1ULL) * base + ((blk + 1ULL) < extra ? (blk + 1ULL) : extra);
    if (tBeg >= tEnd)
        return;
    const uint32_t inWAl = ((W + 2U * P + 15U) / 16U) * 16U;
    const uint32_t owAl = ((OW + 15U) / 16U) * 16U;
    const uint32_t owAlR = ((OW + R - 1U) / R) * R;
    const uint32_t left = P % R;
    const uint32_t leftWhole = P - left;
    const uint32_t dmaW = ((W + left + R - 1U) / R) * R;
    const uint32_t dstGapX = (inWAl - dmaW) / R;
    const uint32_t srcGapY = (owAl - owAlR) / R;
    const uint8_t rPadX = static_cast<uint8_t>(dmaW - W - left);
    const uint32_t wAl = ((KW + R - 1U) / R) * R;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // Zero-TPipe 水平 1D 转置引擎（Duplicate 目标 xRaw/sumT 优先前置低地址）
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xRaw = ub.Alloc<T>(R * inWAl);
    auto sumT = ub.Alloc<float>(R * owAl);
    auto xT = ub.Alloc<T>(R * inWAl);
    LocalTensor<T> outT;
    if constexpr (sizeof(T) == 2)
        outT = ub.Alloc<T>(R * owAl);
    else
        outT = sumT;
    auto outRaw = ub.Alloc<T>(R * owAl);
    auto wUb = ub.Alloc<T>(wAl + 64U / EB);
    LocalTensor<float> bUb;
    if (d.hasBias)
        bUb = ub.Alloc<float>(16U);
    const uint64_t inPlane = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t outPlane = static_cast<uint64_t>(OH) * static_cast<uint64_t>(OW);
    const uint8_t inReps = static_cast<uint8_t>(inWAl / 16U);
    const uint8_t outReps = static_cast<uint8_t>(owAl / 16U);
    const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
    uint64_t fSrc[16], fDst[16], bSrc[16], bDst[16];
    const uint64_t xRawAddr = static_cast<uint64_t>(xRaw.GetPhyAddr());
    const uint64_t xTAddr = static_cast<uint64_t>(xT.GetPhyAddr());
    const uint64_t outTAddr = static_cast<uint64_t>(outT.GetPhyAddr());
    const uint64_t outRawAddr = static_cast<uint64_t>(outRaw.GetPhyAddr());
    if constexpr (sizeof(T) == 2) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            fSrc[i] = xRawAddr + static_cast<uint64_t>(i) * static_cast<uint64_t>(inWAl) * 2ULL;
            fDst[i] = xTAddr + static_cast<uint64_t>(i) * 32ULL;
            bSrc[i] = outTAddr + static_cast<uint64_t>(i) * 32ULL;
            bDst[i] = outRawAddr + static_cast<uint64_t>(i) * static_cast<uint64_t>(owAl) * 2ULL;
        }
    } else {
        for (uint32_t i = 0U; i < 16U; ++i) {
            const uint32_t ch = i & 7U, hi = i >> 3;
            const uint32_t k = i >> 1, hp = i & 1U;
            fSrc[i] =
                xRawAddr +
                (static_cast<uint64_t>(ch) * static_cast<uint64_t>(inWAl) + static_cast<uint64_t>(hi * 8U)) * 4ULL;
            fDst[i] = xTAddr + static_cast<uint64_t>(k + hp * 8U) * 32ULL;
            bSrc[i] = outTAddr + static_cast<uint64_t>(i) * 32ULL;
            bDst[i] = outRawAddr +
                      (static_cast<uint64_t>(k) * static_cast<uint64_t>(owAl) + static_cast<uint64_t>(hp * 8U)) * 4ULL;
        }
    }
    int64_t loadedC = -1;
    T wl[32];
    float bv = 0.0f;
    bool yInFlight = false;
    for (uint64_t ti = tBeg; ti < tEnd; ++ti) {
        const uint64_t nc = ti / static_cast<uint64_t>(numRb);
        const uint32_t rb = static_cast<uint32_t>(ti - nc * static_cast<uint64_t>(numRb));
        const uint32_t c = static_cast<uint32_t>(nc % static_cast<uint64_t>(C));
        const uint32_t ohBeg = rb * R;
        const uint32_t curOh = (OH - ohBeg < R) ? (OH - ohBeg) : R;
        if (static_cast<int64_t>(c) != loadedC) {
            if (loadedC != -1) {
                SetFlag<HardEvent::S_MTE2>(0);
                WaitFlag<HardEvent::S_MTE2>(0);
            }
            DataCopyPad(wUb, wGm[static_cast<uint64_t>(c) * static_cast<uint64_t>(KW)],
                        DataCopyExtParams{1U, KW * EB, 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
            if (d.hasBias) {
                DataCopyPad(bUb, bGm[c], DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            for (uint32_t kw = 0U; kw < KW; ++kw) {
                wl[kw] = wUb.GetValue(kw);
            }
            bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
            loadedC = static_cast<int64_t>(c);
        }
        const uint32_t rFirst = (P > ohBeg) ? ((P - ohBeg < curOh) ? (P - ohBeg) : curOh) : 0U;
        const uint32_t rLast = (H + P > ohBeg) ? ((H + P - ohBeg < curOh) ? (H + P - ohBeg) : curOh) : 0U;
        const uint32_t validRows = (rLast > rFirst) ? (rLast - rFirst) : 0U;
        const uint64_t yOff = nc * outPlane + static_cast<uint64_t>(ohBeg) * static_cast<uint64_t>(OW);
        if (validRows == 0U) {
            if (yInFlight) {
                WaitFlag<HardEvent::MTE3_V>(0);
                yInFlight = false;
            }
            if constexpr (sizeof(T) == 2) {
                Duplicate(sumT, bv, curOh * owAl);
                PipeBarrier<PIPE_V>();
                Cast(outRaw, sumT, RoundMode::CAST_RINT, curOh * owAl);
                PipeBarrier<PIPE_V>();
            } else {
                Duplicate(outRaw, bv, curOh * owAl);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[yOff], outRaw, DataCopyExtParams{static_cast<uint16_t>(curOh), OW * EB, srcGapY, 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(0);
            yInFlight = true;
            continue;
        }
        Duplicate(xRaw, static_cast<T>(0), R * inWAl);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        const uint32_t ihStart = ohBeg + rFirst - P;
        DataCopyPad(xRaw[rFirst * inWAl + leftWhole],
                    xGm[nc * inPlane + static_cast<uint64_t>(ihStart) * static_cast<uint64_t>(W)],
                    DataCopyExtParams{static_cast<uint16_t>(validRows), W * EB, 0U, dstGapX, 0U},
                    DataCopyPadExtParams<T>{true, static_cast<uint8_t>(left), rPadX, static_cast<T>(0)});
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if constexpr (sizeof(T) == 2) {
            TransDataTo5HD<half>(fDst, fSrc,
                                 TransDataTo5HDParams{false, false, inReps,
                                                      static_cast<uint16_t>(inReps == 1U ? 0U : 16U),
                                                      static_cast<uint16_t>(inReps == 1U ? 0U : 1U)});
        } else {
            TransDataTo5HD<float>(fDst, fSrc,
                                  TransDataTo5HDParams{false, false, inReps,
                                                       static_cast<uint16_t>(inReps == 1U ? 0U : 16U),
                                                       static_cast<uint16_t>(inReps == 1U ? 0U : 2U)});
        }
        Duplicate(sumT, bv, owAl * R);
        PipeBarrier<PIPE_V>();
        const uint32_t outElems = OW * R;
        SetMaskCount();
        SetVectorMask<T, MaskMode::COUNTER>(0, outElems);
        for (uint32_t kw = 0U; kw < KW; ++kw) {
            Axpy<float, T, false>(sumT, xT[kw * DIL * R], wl[kw], uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        ResetMask();
        if constexpr (sizeof(T) == 2) {
            Cast(outT, sumT, RoundMode::CAST_RINT, owAl * 16U);
            PipeBarrier<PIPE_V>();
        }
        if (yInFlight) {
            WaitFlag<HardEvent::MTE3_V>(0);
            yInFlight = false;
        }
        if constexpr (sizeof(T) == 2) {
            TransDataTo5HD<half>(bDst, bSrc,
                                 TransDataTo5HDParams{false, false, outReps,
                                                      static_cast<uint16_t>(outReps == 1U ? 0U : 1U),
                                                      static_cast<uint16_t>(outReps == 1U ? 0U : 16U)});
        } else {
            TransDataTo5HD<float>(bDst, bSrc,
                                  TransDataTo5HDParams{false, false, outReps,
                                                       static_cast<uint16_t>(outReps == 1U ? 0U : 2U),
                                                       static_cast<uint16_t>(outReps == 1U ? 0U : 16U)});
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopyPad(yGm[yOff], outRaw, DataCopyExtParams{static_cast<uint16_t>(curOh), OW * EB, srcGapY, 0U, 0U});
        SetFlag<HardEvent::MTE3_V>(0);
        yInFlight = true;
    }
    if (yInFlight)
        WaitFlag<HardEvent::MTE3_V>(0);
}

// Zero-Multi-DMA 2D Unaligned-W Engine via Hardware TransDataTo5HD (layoutMode=39):
template <typename T>
__aicore__ static inline void
LoadTrans2DTile(const GlobalTensor<T>& xGm, const LocalTensor<T>& xRawSlot, uint64_t nc, uint32_t rb, uint32_t H,
                uint32_t W, uint32_t OH, uint32_t KH, uint32_t P, uint32_t DIL, uint32_t hTile, uint32_t inWAl,
                uint32_t left, uint32_t leftWhole, uint32_t dmaW, uint32_t dstGapX, uint8_t rPadX, uint64_t inPlane,
                event_t evVM2Slot, event_t evM2VSlot, event_t evZero, const LocalTensor<T>& prior,
                uint32_t priorEndInTile, uint32_t& outJFirst, uint32_t& outJLast, uint32_t& outValidRows)
{
    constexpr uint32_t R = 32U / static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    const uint32_t ohBeg = rb * R;
    const uint32_t curOh = (OH - ohBeg < R) ? (OH - ohBeg) : R;
    const uint32_t curInH = curOh + (KH - 1U) * DIL;
    outJFirst = (P > ohBeg) ? ((P - ohBeg < curInH) ? (P - ohBeg) : curInH) : 0U;
    outJLast = (H + P > ohBeg) ? ((H + P - ohBeg < curInH) ? (H + P - ohBeg) : curInH) : 0U;
    outValidRows = (outJLast > outJFirst) ? (outJLast - outJFirst) : 0U;
    WaitFlag<HardEvent::V_MTE2>(evVM2Slot);
    if (outValidRows > 0U) {
        const bool needZero = (outJFirst > 0U || outJLast < hTile || leftWhole > 0U || dmaW < inWAl);
        if (needZero) {
            Duplicate(xRawSlot, static_cast<T>(0), hTile * inWAl);
            SetFlag<HardEvent::V_MTE2>(evZero);
            WaitFlag<HardEvent::V_MTE2>(evZero);
        }
        // 相邻条带的局部行号相差 R。只复用两条带均在图内的行，连同行内左右补零逐位复制。
        const uint32_t srcRow = R + outJFirst;
        const uint32_t available = priorEndInTile > srcRow ? priorEndInTile - srcRow : 0U;
        const uint32_t retained = available < outValidRows ? available : outValidRows;
        if (retained != 0U) {
            auto from = prior.template ReinterpretCast<uint16_t>()[srcRow * inWAl * (EB / 2U)];
            auto to = xRawSlot.template ReinterpretCast<uint16_t>()[outJFirst * inWAl * (EB / 2U)];
            Or(to, from, from, retained * inWAl * (EB / 2U));
            PipeBarrier<PIPE_V>(); // RAW：下一条带的转置读取保留行；WAR：旧槽再次清零前须完成读取。
        }
        const uint32_t freshRow = outJFirst + retained;
        if (freshRow < outJLast) {
            const uint32_t ihStart = ohBeg + freshRow - P;
            DataCopyPad(xRawSlot[freshRow * inWAl + leftWhole],
                        xGm[nc * inPlane + static_cast<uint64_t>(ihStart) * static_cast<uint64_t>(W)],
                        DataCopyExtParams{static_cast<uint16_t>(outJLast - freshRow), W * EB, 0U, dstGapX, 0U},
                        DataCopyPadExtParams<T>{true, static_cast<uint8_t>(left), rPadX, static_cast<T>(0)});
        }
        SetFlag<HardEvent::MTE2_V>(evM2VSlot);
    }
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunTrans2DUnaligned(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                              const DepthwiseConv2DTilingData* data)
{
    constexpr uint32_t R = 32U / static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    const DepthwiseConv2DTilingData d = *data;
    const uint32_t N = static_cast<uint32_t>(d.n);
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t OH = static_cast<uint32_t>(d.oh);
    const uint32_t OW = static_cast<uint32_t>(d.ow);
    const uint32_t KH = static_cast<uint32_t>(d.kh);
    const uint32_t KW = static_cast<uint32_t>(d.kw);
    const uint32_t TAPS = KH * KW;
    const uint32_t P = static_cast<uint32_t>(d.pad);
    const uint32_t DIL = static_cast<uint32_t>(d.dilation);
    const uint32_t numRb = (OH + R - 1U) / R;
    const uint64_t totalTasks = static_cast<uint64_t>(N) * static_cast<uint64_t>(C) * static_cast<uint64_t>(numRb);
    const uint64_t blk = static_cast<uint64_t>(GetBlockIdx());
    const uint64_t bnum = static_cast<uint64_t>(GetBlockNum());
    const uint64_t base = totalTasks / bnum, extra = totalTasks % bnum;
    const uint64_t tBeg = blk * base + (blk < extra ? blk : extra);
    const uint64_t tEnd = (blk + 1ULL) * base + ((blk + 1ULL) < extra ? (blk + 1ULL) : extra);
    if (tBeg >= tEnd)
        return;
    const uint32_t hTile = R + (KH - 1U) * DIL;
    const uint32_t inWAl = ((W + 2U * P + 15U) / 16U) * 16U;
    const uint32_t owAl = ((OW + 15U) / 16U) * 16U;
    const uint32_t owAlR = ((OW + R - 1U) / R) * R;
    const uint32_t left = P % R;
    const uint32_t leftWhole = P - left;
    const uint32_t dmaW = ((W + left + R - 1U) / R) * R;
    const uint32_t dstGapX = (inWAl - dmaW) / R;
    const uint32_t srcGapY = (owAl - owAlR) / R;
    const uint8_t rPadX = static_cast<uint8_t>(dmaW - W - left);
    const uint32_t wAl = ((TAPS + R - 1U) / R) * R;
    const uint32_t xRawSlotElems = hTile * inWAl;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // Zero-TPipe 2D 非对齐宽度转置引擎（对齐宽度不足时在 UB 转置，保持原 tap 累加顺序）
    const bool pairProducts = sizeof(T) == 4 && d.tilesPerRow == 3 && KW >= 3U;
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xRawBase = ub.Alloc<T>(2U * xRawSlotElems);
    auto xRaw0 = xRawBase;
    auto xRaw1 = xRawBase[xRawSlotElems];
    auto sumT = ub.Alloc<float>(R * owAl);
    LocalTensor<float> prod0, prod1;
    if (pairProducts) {
        prod0 = ub.Alloc<float>(R * owAl);
        prod1 = ub.Alloc<float>(R * owAl);
    }
    LocalTensor<T> outT, outRaw, xT;
    if constexpr (sizeof(T) == 2) {
        xT = ub.Alloc<T>(R * inWAl);
        outT = ub.Alloc<T>(R * owAl);
        outRaw = ub.Alloc<T>(R * owAl);
    } else {
        outT = sumT;
        outRaw = ub.Alloc<T>(R * owAl);
        xT = ub.Alloc<T>(R * inWAl);
    }
    auto wUb = ub.Alloc<T>(wAl + 64U / EB);
    LocalTensor<float> bUb;
    if (d.hasBias)
        bUb = ub.Alloc<float>(16U);
    constexpr event_t evVM2_0 = EVENT_ID0;
    constexpr event_t evVM2_1 = EVENT_ID1;
    constexpr event_t evZero = EVENT_ID2;
    constexpr event_t evM2V_0 = EVENT_ID0;
    constexpr event_t evM2V_1 = EVENT_ID1;
    constexpr event_t evSM2 = EVENT_ID0;
    constexpr event_t evM2S = EVENT_ID0;
    constexpr event_t evVM3 = EVENT_ID0;
    constexpr event_t evM3V = EVENT_ID0;
    SetFlag<HardEvent::V_MTE2>(evVM2_0);
    SetFlag<HardEvent::V_MTE2>(evVM2_1);
    const uint64_t inPlane = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t outPlane = static_cast<uint64_t>(OH) * static_cast<uint64_t>(OW);
    const uint8_t inReps = static_cast<uint8_t>(inWAl / 16U);
    const uint8_t outReps = static_cast<uint8_t>(owAl / 16U);
    const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
    uint64_t fDst[16], bSrc[16], bDst[16];
    const uint64_t xRawAddr0 = static_cast<uint64_t>(xRaw0.GetPhyAddr());
    const uint64_t xRawAddr1 = static_cast<uint64_t>(xRaw1.GetPhyAddr());
    const uint64_t xTAddr = static_cast<uint64_t>(xT.GetPhyAddr());
    const uint64_t outTAddr = static_cast<uint64_t>(outT.GetPhyAddr());
    const uint64_t outRawAddr = static_cast<uint64_t>(outRaw.GetPhyAddr());
    const uint64_t inRowBytes = static_cast<uint64_t>(inWAl) * EB;
    if constexpr (sizeof(T) == 2) {
#pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            fDst[i] = xTAddr + static_cast<uint64_t>(i) * 32ULL;
            bSrc[i] = outTAddr + static_cast<uint64_t>(i) * 32ULL;
            bDst[i] = outRawAddr + static_cast<uint64_t>(i) * static_cast<uint64_t>(owAl) * 2ULL;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            const uint32_t k = i >> 1, hp = i & 1U;
            fDst[i] = xTAddr + static_cast<uint64_t>(k + hp * 8U) * 32ULL;
            bSrc[i] = outTAddr + static_cast<uint64_t>(i) * 32ULL;
            bDst[i] = outRawAddr +
                      (static_cast<uint64_t>(k) * static_cast<uint64_t>(owAl) + static_cast<uint64_t>(hp * 8U)) * 4ULL;
        }
    }
    int64_t loadedC = -1;
    float bv = 0.0f;
    bool yInFlight = false;
    uint64_t curNc = tBeg / static_cast<uint64_t>(numRb);
    uint32_t curRb = static_cast<uint32_t>(tBeg - curNc * static_cast<uint64_t>(numRb));
    uint32_t curC = static_cast<uint32_t>(curNc % static_cast<uint64_t>(C));
    uint32_t curJFirst = 0U, curJLast = 0U, curValidRows = 0U;
    LoadTrans2DTile<T>(xGm, xRaw0, curNc, curRb, H, W, OH, KH, P, DIL, hTile, inWAl, left, leftWhole, dmaW, dstGapX,
                       rPadX, inPlane, evVM2_0, evM2V_0, evZero, xRaw0, 0U, curJFirst, curJLast, curValidRows);
    const uint64_t khRowBytes = static_cast<uint64_t>(DIL) * inRowBytes;
    const uint32_t outElems = OW * R;
    for (uint64_t ti = tBeg; ti < tEnd; ++ti) {
        const uint8_t cur = static_cast<uint8_t>((ti - tBeg) & 1ULL);
        const uint8_t nxt = cur ^ 1U;
        const event_t evVM2Cur = cur ? evVM2_1 : evVM2_0;
        const event_t evM2VCur = cur ? evM2V_1 : evM2V_0;
        const event_t evVM2Nxt = nxt ? evVM2_1 : evVM2_0;
        const event_t evM2VNxt = nxt ? evM2V_1 : evM2V_0;
        const uint64_t nc = curNc;
        const uint32_t rb = curRb;
        const uint32_t c = curC;
        const uint32_t ohBeg = rb * R;
        const uint32_t curOh = (OH - ohBeg < R) ? (OH - ohBeg) : R;
        const uint64_t yOff = nc * outPlane + static_cast<uint64_t>(ohBeg) * static_cast<uint64_t>(OW);
        uint64_t nxtNc = curNc;
        uint32_t nxtRb = curRb + 1U;
        uint32_t nxtC = curC;
        if (nxtRb == numRb) {
            nxtRb = 0U;
            ++nxtNc;
            if (++nxtC == C)
                nxtC = 0U;
        }
        if (static_cast<int64_t>(c) != loadedC) {
            if (loadedC != -1) {
                SetFlag<HardEvent::S_MTE2>(evSM2);
                WaitFlag<HardEvent::S_MTE2>(evSM2);
            }
            DataCopyPad(wUb, wGm[static_cast<uint64_t>(c) * static_cast<uint64_t>(TAPS)],
                        DataCopyExtParams{1U, TAPS * EB, 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
            if (d.hasBias) {
                DataCopyPad(bUb, bGm[c], DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(evM2S);
            WaitFlag<HardEvent::MTE2_S>(evM2S);
            bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
            loadedC = static_cast<int64_t>(c);
        }
        uint32_t nxtJFirst = 0U, nxtJLast = 0U, nxtValidRows = 0U;
        // RAW：预取可能读取当前槽尾部，故在发射下一条带前兑现当前 MTE2→V 事件。
        if (curValidRows != 0U)
            WaitFlag<HardEvent::MTE2_V>(evM2VCur);
        if (ti + 1ULL < tEnd) {
            LoadTrans2DTile<T>(xGm, nxt ? xRaw1 : xRaw0, nxtNc, nxtRb, H, W, OH, KH, P, DIL, hTile, inWAl, left,
                               leftWhole, dmaW, dstGapX, rPadX, inPlane, evVM2Nxt, evM2VNxt, evZero,
                               cur ? xRaw1 : xRaw0, nxtNc == curNc ? curJLast : 0U, nxtJFirst, nxtJLast, nxtValidRows);
        }
        if (curValidRows == 0U) {
            SetFlag<HardEvent::V_MTE2>(evVM2Cur);
            if (yInFlight) {
                WaitFlag<HardEvent::MTE3_V>(evM3V);
                yInFlight = false;
            }
            if constexpr (sizeof(T) == 2) {
                Duplicate(sumT, bv, curOh * owAl);
                PipeBarrier<PIPE_V>();
                Cast(outRaw, sumT, RoundMode::CAST_RINT, curOh * owAl);
                PipeBarrier<PIPE_V>();
            } else {
                Duplicate(outRaw, bv, curOh * owAl);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            DataCopyPad(yGm[yOff], outRaw, DataCopyExtParams{static_cast<uint16_t>(curOh), OW * EB, srcGapY, 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(evM3V);
            yInFlight = true;
        } else {
            Duplicate(sumT, 0.0f, owAl * R);
            if constexpr (sizeof(T) == 4) {
                if (!pairProducts) {
                    if (yInFlight) {
                        WaitFlag<HardEvent::MTE3_V>(evM3V);
                        yInFlight = false;
                    } // WAR：写回完成后复用 outRaw 暂存一个乘积。
                    prod0 = outRaw;
                }
            }
            uint64_t fSrcCur[16];
            const uint64_t xRawCurAddr = cur ? xRawAddr1 : xRawAddr0;
            if constexpr (sizeof(T) == 2) {
#pragma unroll
                for (uint32_t i = 0U; i < 16U; ++i) {
                    fSrcCur[i] = xRawCurAddr + static_cast<uint64_t>(i) * inRowBytes;
                }
            } else {
#pragma unroll
                for (uint32_t i = 0U; i < 16U; ++i) {
                    const uint32_t ch = i & 7U, hi = i >> 3;
                    fSrcCur[i] =
                        xRawCurAddr + static_cast<uint64_t>(ch) * inRowBytes + static_cast<uint64_t>(hi) * 32ULL;
                }
            }
            for (uint32_t kh = 0U; kh < KH; ++kh) {
                if (kh > 0U) {
#pragma unroll
                    for (uint32_t i = 0U; i < 16U; ++i)
                        fSrcCur[i] += khRowBytes;
                }
                if constexpr (sizeof(T) == 2) {
                    TransDataTo5HD<half>(fDst, fSrcCur,
                                         TransDataTo5HDParams{false, false, inReps,
                                                              static_cast<uint16_t>(inReps == 1U ? 0U : 16U),
                                                              static_cast<uint16_t>(inReps == 1U ? 0U : 1U)});
                } else {
                    TransDataTo5HD<float>(fDst, fSrcCur,
                                          TransDataTo5HDParams{false, false, inReps,
                                                               static_cast<uint16_t>(inReps == 1U ? 0U : 16U),
                                                               static_cast<uint16_t>(inReps == 1U ? 0U : 2U)});
                }
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                SetVectorMask<T, MaskMode::COUNTER>(0, outElems);
                const uint32_t wRowBase = kh * KW;
                // 保持 GM→UB 双缓冲和横向转置。乘积可以并行发射，FP32 部分和按原核行列顺序更新。
                if constexpr (sizeof(T) == 2) {
                    for (uint32_t kw = 0; kw < KW; ++kw) {
                        Axpy<float, T, false>(sumT, xT[kw * DIL * R], wUb.GetValue(wRowBase + kw),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>(); // RAW：下一 tap 读取当前部分和。
                    }
                } else {
                    const BinaryRepeatParams vp{1, 1, 1, 8, 8, 8};
                    uint32_t kw = 0;
                    if (pairProducts) {
                        for (; kw + 1U < KW; kw += 2U) {
                            Muls<float, false>(prod0, xT[kw * DIL * R], wUb.GetValue(wRowBase + kw),
                                               uint64_t(MASK_PLACEHOLDER), 1, axRep);
                            Muls<float, false>(prod1, xT[(kw + 1U) * DIL * R], wUb.GetValue(wRowBase + kw + 1U),
                                               uint64_t(MASK_PLACEHOLDER), 1, axRep);
                            PipeBarrier<PIPE_V>(); // RAW：两组乘积已分别舍入为 FP32。
                            Add<float, false>(sumT, sumT, prod0, uint64_t(MASK_PLACEHOLDER), 1, vp);
                            PipeBarrier<PIPE_V>(); // RAW：相邻核列累加到同一位置。
                            Add<float, false>(sumT, sumT, prod1, uint64_t(MASK_PLACEHOLDER), 1, vp);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    for (; kw < KW; ++kw) {
                        Muls<float, false>(prod0, xT[kw * DIL * R], wUb.GetValue(wRowBase + kw),
                                           uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>(); // RAW：累加读本次乘积。
                        Add<float, false>(sumT, sumT, prod0, uint64_t(MASK_PLACEHOLDER), 1, vp);
                        PipeBarrier<PIPE_V>(); // RAW：下一核列使用相同的部分和。
                    }
                }
                SetMaskNorm();
                ResetMask();
            }
            SetFlag<HardEvent::V_MTE2>(evVM2Cur);
            if (d.hasBias) {
                Adds(sumT, sumT, bv, owAl * R);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (sizeof(T) == 2) {
                Cast(outT, sumT, RoundMode::CAST_RINT, owAl * 16U);
                PipeBarrier<PIPE_V>();
            }
            if (yInFlight) {
                WaitFlag<HardEvent::MTE3_V>(evM3V);
                yInFlight = false;
            }
            if constexpr (sizeof(T) == 2) {
                TransDataTo5HD<half>(bDst, bSrc,
                                     TransDataTo5HDParams{false, false, outReps,
                                                          static_cast<uint16_t>(outReps == 1U ? 0U : 1U),
                                                          static_cast<uint16_t>(outReps == 1U ? 0U : 16U)});
            } else {
                TransDataTo5HD<float>(bDst, bSrc,
                                      TransDataTo5HDParams{false, false, outReps,
                                                           static_cast<uint16_t>(outReps == 1U ? 0U : 2U),
                                                           static_cast<uint16_t>(outReps == 1U ? 0U : 16U)});
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            DataCopyPad(yGm[yOff], outRaw, DataCopyExtParams{static_cast<uint16_t>(curOh), OW * EB, srcGapY, 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(evM3V);
            yInFlight = true;
        }
        curNc = nxtNc;
        curRb = nxtRb;
        curC = nxtC;
        curJFirst = nxtJFirst;
        curJLast = nxtJLast;
        curValidRows = nxtValidRows;
    }
    WaitFlag<HardEvent::V_MTE2>(evVM2_0);
    WaitFlag<HardEvent::V_MTE2>(evVM2_1);
    if (yInFlight)
        WaitFlag<HardEvent::MTE3_V>(evM3V);
}

template <typename T, int32_t K>
__aicore__ static inline void IssueS2AlignedLoad(const LocalTensor<T>& xRaw0, const LocalTensor<T>& xRaw1,
                                                 const GlobalTensor<T>& xGm, int64_t plane, int32_t st, uint8_t slot,
                                                 int32_t stripOh, int32_t H, int32_t W, int32_t OH, int32_t P,
                                                 int64_t inPlane, event_t evXVM2Slot, event_t evXM2VSlot)
{
    const int32_t ohBeg = st * stripOh;
    const int32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
    const int32_t winTop = ohBeg * 2 - P;
    const int32_t ihFirst = winTop > 0 ? winTop : 0;
    const int32_t winBot = (ohBeg + curOh - 1) * 2 + (K - 1) - P;
    const int32_t ihLast = (winBot < H - 1) ? winBot : (H - 1);
    const int32_t validRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
    const uint32_t elems = static_cast<uint32_t>(validRows * W);
    const int64_t srcOff = plane * inPlane + static_cast<int64_t>(ihFirst) * W;
    auto dst = slot ? xRaw1 : xRaw0;
    WaitFlag<HardEvent::V_MTE2>(evXVM2Slot);
    DataCopy(dst, xGm[srcOff], elems);
    SetFlag<HardEvent::MTE2_V>(evXM2VSlot);
}

template <typename T, int32_t K>
__aicore__ __attribute__((noinline)) void RunS2AlignedV3(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                         const DepthwiseConv2DTilingData* data)
{
    constexpr int32_t C0 = (sizeof(T) == 2) ? 16 : 8;
    constexpr uint32_t VEC_E = (sizeof(T) == 2) ? 128U : 64U;
    constexpr int32_t P = K / 2;
    constexpr int32_t TAPS = K * K;
    using PatT = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    const DepthwiseConv2DTilingData d = *data;
    const int32_t N = static_cast<int32_t>(d.n);
    const int32_t C = static_cast<int32_t>(d.c);
    const int32_t H = static_cast<int32_t>(d.h);
    const int32_t W = static_cast<int32_t>(d.w);
    const int32_t OH = static_cast<int32_t>(d.oh);
    const int32_t OW = static_cast<int32_t>(d.ow);
    const int32_t stripOh = static_cast<int32_t>(d.tileRows);
    const int32_t owBlocks = static_cast<int32_t>((static_cast<uint32_t>(OW) * sizeof(T)) / 32U);
    const int32_t owF32Blocks = OW / 8;
    const int32_t numStrips = (OH + stripOh - 1) / stripOh;
    const int64_t totalPlanes = static_cast<int64_t>(N) * static_cast<int64_t>(C);
    const int64_t totalTasks = totalPlanes * static_cast<int64_t>(numStrips);
    const uint32_t blkU32 = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnumU32 = static_cast<uint32_t>(GetBlockNum());
    const int64_t blk = static_cast<int64_t>(blkU32);
    const int64_t bnum = static_cast<int64_t>(bnumU32);
    if (blk >= totalTasks)
        return;
    const int32_t maxInRows = (stripOh - 1) * 2 + K;
    const int32_t rawMaxElems =
        static_cast<int32_t>(((static_cast<uint32_t>(maxInRows * W) + VEC_E - 1U) / VEC_E) * VEC_E);
    const uint32_t halfRowsElems = static_cast<uint32_t>(maxInRows * OW);
    const uint32_t eoSlotElems = halfRowsElems + 2U * static_cast<uint32_t>(C0) + (VEC_E / 2U);
    const uint32_t outElems = static_cast<uint32_t>(stripOh * OW);
    const uint32_t wAllElems = static_cast<uint32_t>(((C * TAPS + C0 - 1) / C0) * C0);
    const uint32_t bAllElems = static_cast<uint32_t>(((C + 7) / 8) * 8);
    const uint32_t patBytes = (((halfRowsElems + static_cast<uint32_t>(C0) + 255U) / 256U) * 32U) + 64U;
    constexpr uint32_t N_SHIFT = (K == 3) ? 1U : ((K == 5) ? 3U : 5U);
    constexpr uint32_t N_PAT = (K == 3) ? 1U : ((K == 5) ? 2U : 3U);
    const int64_t inPlane = static_cast<int64_t>(H) * W;
    const int64_t outPlane = static_cast<int64_t>(OH) * OW;
    int64_t tFirst = 0, tLast = 0;
    if (totalTasks <= DwBits::kMaxPacked32) {
        const uint32_t ttU32 = static_cast<uint32_t>(totalTasks);
        const uint32_t baseU32 = ttU32 / bnumU32;
        const uint32_t extraU32 = ttU32 - baseU32 * bnumU32;
        tFirst = static_cast<int64_t>(blkU32 * baseU32 + (blkU32 < extraU32 ? blkU32 : extraU32));
        tLast = static_cast<int64_t>((blkU32 + 1U) * baseU32 + ((blkU32 + 1U) < extraU32 ? (blkU32 + 1U) : extraU32));
    } else {
        const int64_t base = totalTasks / bnum, extra = totalTasks % bnum;
        tFirst = blk * base + (blk < extra ? blk : extra);
        tLast = (blk + 1) * base + ((blk + 1) < extra ? (blk + 1) : extra);
    }
    if (tFirst >= tLast)
        return;
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    LocalTensor<float> zero64;
    if constexpr (sizeof(T) == 2) {
        zero64 = ub.Alloc<float>(64U);
    }
    const uint32_t shBufBytes = (N_SHIFT * halfRowsElems * static_cast<uint32_t>(sizeof(T)) > 1088U)
                                    ? (N_SHIFT * halfRowsElems * static_cast<uint32_t>(sizeof(T)))
                                    : 1088U;
    const uint32_t shBufElems = ((shBufBytes + 31U) / 32U) * (32U / static_cast<uint32_t>(sizeof(T)));
    auto shBase = ub.Alloc<T>(shBufElems);
    auto eoBase = ub.Alloc<T>(2U * eoSlotElems);
    auto evenBase = eoBase, oddBase = eoBase[eoSlotElems];
    auto evenData = evenBase[C0], oddData = oddBase[C0];
    auto patU8 = ub.Alloc<uint8_t>(N_PAT * patBytes);
    auto patR1 = patU8.ReinterpretCast<PatT>();
    auto acc1 = ub.Alloc<float>(outElems);
    auto acc2 = ub.Alloc<float>(outElems);
    LocalTensor<float> accBase;
    LocalTensor<T> outBase;
    if constexpr (sizeof(T) == 4) {
        accBase = ub.Alloc<float>(2U * outElems);
    } else {
        accBase = ub.Alloc<float>(outElems);
        outBase = ub.Alloc<T>(2U * outElems);
    }
    const uint32_t accEndBytes = (sizeof(T) == 2 ? 256U : 0U) + shBufElems * static_cast<uint32_t>(sizeof(T)) +
                                 2U * eoSlotElems * static_cast<uint32_t>(sizeof(T)) + N_PAT * patBytes +
                                 3U * outElems * 4U;
    const bool accOver64k = (accEndBytes > 65536U);
    auto xRawBase = ub.Alloc<T>(2U * static_cast<uint32_t>(rawMaxElems));
    auto xRaw0 = xRawBase, xRaw1 = xRawBase[rawMaxElems];
    auto wUb = ub.Alloc<T>(wAllElems + 32U);
    LocalTensor<float> bUb;
    if (d.hasBias) {
        bUb = ub.Alloc<float>(bAllElems + 16U);
    }
    constexpr event_t evWM2S = EVENT_ID0;
    constexpr event_t evWM2V = EVENT_ID2;
    constexpr event_t evXM2V_0 = EVENT_ID0;
    constexpr event_t evXM2V_1 = EVENT_ID1;
    constexpr event_t evXVM2_0 = EVENT_ID0;
    constexpr event_t evXVM2_1 = EVENT_ID1;
    constexpr event_t evYVM3_0 = EVENT_ID0;
    constexpr event_t evYVM3_1 = EVENT_ID1;
    constexpr event_t evYM3V_0 = EVENT_ID0;
    constexpr event_t evYM3V_1 = EVENT_ID1;
    constexpr event_t evVS = EVENT_ID0;
    constexpr event_t evSV = EVENT_ID0;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    DataCopyPad(wUb, wGm,
                DataCopyExtParams{1U, static_cast<uint32_t>(C * TAPS) * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm, DataCopyExtParams{1U, static_cast<uint32_t>(C) * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(evWM2S);
    SetFlag<HardEvent::V_MTE2>(evXVM2_0);
    SetFlag<HardEvent::V_MTE2>(evXVM2_1);
    SetFlag<HardEvent::MTE3_V>(evYM3V_0);
    SetFlag<HardEvent::MTE3_V>(evYM3V_1);
    int64_t curPlane = 0;
    int32_t curSt = 0;
    int32_t curCh = 0;
    if (tFirst <= DwBits::kMaxPacked32) {
        const uint32_t tfU32 = static_cast<uint32_t>(tFirst);
        const uint32_t nsU32 = static_cast<uint32_t>(numStrips);
        const uint32_t cpU32 = tfU32 / nsU32;
        curPlane = static_cast<int64_t>(cpU32);
        curSt = static_cast<int32_t>(tfU32 - cpU32 * nsU32);
        curCh = static_cast<int32_t>(cpU32 % static_cast<uint32_t>(C));
    } else {
        curPlane = tFirst / numStrips;
        curSt = static_cast<int32_t>(tFirst - curPlane * numStrips);
        curCh = static_cast<int32_t>(curPlane % C);
    }
    IssueS2AlignedLoad<T, K>(xRaw0, xRaw1, xGm, curPlane, curSt, 0U, stripOh, H, W, OH, P, inPlane, evXVM2_0, evXM2V_0);
    if constexpr (sizeof(T) == 2) {
        Duplicate(zero64, 0.0f, 64U);
    }
    Duplicate(evenBase, static_cast<T>(0), static_cast<uint32_t>(C0));
    Duplicate(oddBase, static_cast<T>(0), static_cast<uint32_t>(C0));
    const uint32_t patWords = patBytes / static_cast<uint32_t>(sizeof(PatT));
    Duplicate(patR1, static_cast<PatT>(~PatT(0)), patWords);
    LocalTensor<PatT> patL1, patR2;
    if constexpr (K >= 5) {
        patL1 = patU8[patBytes].ReinterpretCast<PatT>();
        Duplicate(patL1, static_cast<PatT>(~PatT(0)), patWords);
    }
    if constexpr (K == 7) {
        patR2 = patU8[2U * patBytes].ReinterpretCast<PatT>();
        Duplicate(patR2, static_cast<PatT>(~PatT(0)), patWords);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(evVS);
    WaitFlag<HardEvent::V_S>(evVS);
    if constexpr (sizeof(T) == 2) {
        patR1.SetValue(0, static_cast<uint16_t>(DwBits::kHalfWordHighBit));
        if constexpr (K >= 5)
            patL1.SetValue(0, static_cast<uint16_t>(DwBits::kExceptFirstLane));
        if constexpr (K == 7)
            patR2.SetValue(0, static_cast<uint16_t>(DwBits::kFinalLanePair));
    } else {
        patR1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown128));
        if constexpr (K >= 5)
            patL1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown2));
        if constexpr (K == 7)
            patR2.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown64));
    }
    SetFlag<HardEvent::S_V>(evSV);
    WaitFlag<HardEvent::S_V>(evSV);
    WaitFlag<HardEvent::MTE2_S>(evWM2S);
    const int32_t lastCol = OW - 1;
    const int32_t cChunk = (sizeof(T) == 2) ? 128 : 64;
    const int32_t lastCOff = (lastCol / cChunk) * cChunk;
    const int32_t lastBit = lastCol - lastCOff;
    uint64_t lastMask[2] = {(lastBit < 64) ? (1ULL << lastBit) : 0ULL,
                            (lastBit >= 64) ? (1ULL << (lastBit - 64)) : 0ULL};
    uint64_t col0Mask[2] = {1ULL, 0ULL};
    uint64_t col01Mask[2] = {3ULL, 0ULL};
    uint64_t gIter = 0;
    for (int64_t ti = tFirst; ti < tLast; ++ti) {
        const uint8_t s = static_cast<uint8_t>(gIter & 1ULL);
        const event_t evXM2VCur = s ? evXM2V_1 : evXM2V_0;
        const event_t evXVM2Cur = s ? evXVM2_1 : evXVM2_0;
        const event_t evYVM3Cur = s ? evYVM3_1 : evYVM3_0;
        const event_t evYM3VCur = s ? evYM3V_1 : evYM3V_0;
        const int64_t plane = curPlane;
        const int32_t st = curSt;
        const int32_t ch = curCh;
        if (++curSt == numStrips) {
            curSt = 0;
            ++curPlane;
            if (++curCh == C)
                curCh = 0;
        }
        if (ti + 1 < tLast) {
            const uint8_t ns = s ^ 1U;
            IssueS2AlignedLoad<T, K>(xRaw0, xRaw1, xGm, curPlane, curSt, ns, stripOh, H, W, OH, P, inPlane,
                                     ns ? evXVM2_1 : evXVM2_0, ns ? evXM2V_1 : evXM2V_0);
        }
        const int32_t ohBeg = st * stripOh;
        const int32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
        const int32_t winTop = ohBeg * 2 - P;
        const int32_t ihFirst = winTop > 0 ? winTop : 0;
        const int32_t winBot = (ohBeg + curOh - 1) * 2 + (K - 1) - P;
        const int32_t ihLast = (winBot < H - 1) ? winBot : (H - 1);
        const int32_t validRows = ihLast >= ihFirst ? (ihLast - ihFirst + 1) : 0;
        const uint32_t inElems = static_cast<uint32_t>(validRows * W);
        const uint32_t curHalfElems = static_cast<uint32_t>(validRows * OW);
        const uint32_t curOutElems = static_cast<uint32_t>(curOh * OW);
        const int32_t wBase = ch * TAPS;
        const float bv = d.hasBias ? bUb.GetValue(ch) : 0.0f;
        auto xRaw = s ? xRaw1 : xRaw0;
        LocalTensor<float> accCur;
        if constexpr (sizeof(T) == 2) {
            // FP16 下 accBase 单槽复用：在上波 Cast 完成后立即与当前 MTE2 重叠清零 3 个累加槽；超 64 KiB 时改用低址零模板 Copy 免疫地址截断
            if (gIter > 0ULL)
                PipeBarrier<PIPE_V>();
            if (accOver64k) {
                ZeroF32ByTemplate(accBase, zero64, curOutElems);
                ZeroF32ByTemplate(acc1, zero64, curOutElems);
                ZeroF32ByTemplate(acc2, zero64, curOutElems);
            } else {
                Duplicate(accBase, 0.0f, curOutElems);
                Duplicate(acc1, 0.0f, curOutElems);
                Duplicate(acc2, 0.0f, curOutElems);
            }
            accCur = accBase;
        }
        WaitFlag<HardEvent::MTE2_V>(evXM2VCur);
        if constexpr (sizeof(T) == 4) {
            WaitFlag<HardEvent::MTE3_V>(evYM3VCur);
            accCur = s ? accBase[outElems] : accBase;
        }
        const uint16_t reps = static_cast<uint16_t>((inElems + VEC_E - 1U) / VEC_E);
        FastGatherMaskEO(evenData, xRaw, 1, reps);
        FastGatherMaskEO(oddData, xRaw, 2, reps);
        SetFlag<HardEvent::V_MTE2>(evXVM2Cur);
        PipeBarrier<PIPE_V>();
        const uint32_t shCountR1 = curHalfElems + static_cast<uint32_t>(C0) - 1U;
        if constexpr (K == 3) {
            FastGatherMaskPat(shBase[0], oddBase, patR1, shCountR1);
            PipeBarrier<PIPE_V>();
            Duplicate(shBase[0], static_cast<T>(0), col0Mask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            ResetMask();
        } else if constexpr (K == 5) {
            auto shEvenR1 = shBase[0];
            auto shOddR1 = shBase[halfRowsElems];
            auto shEvenL1 = shBase[2U * halfRowsElems];
            FastGatherMaskPat(shEvenR1, evenBase, patR1, shCountR1);
            FastGatherMaskPat(shOddR1, oddBase, patR1, shCountR1);
            FastGatherMaskPat(shEvenL1, evenData, patL1, curHalfElems + 1U);
            PipeBarrier<PIPE_V>();
            Duplicate(shEvenR1, static_cast<T>(0), col0Mask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            Duplicate(shOddR1, static_cast<T>(0), col0Mask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            Duplicate(shEvenL1[lastCOff], static_cast<T>(0), lastMask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            ResetMask();
        } else {
            // K == 7: [0]=OddR2, [1]=EvenR1, [2]=OddR1, [3]=EvenL1, [4]=OddL1
            const uint32_t shCountR2 = curHalfElems + static_cast<uint32_t>(C0) - 2U;
            auto shOddR2 = shBase[0];
            auto shEvenR1 = shBase[halfRowsElems];
            auto shOddR1 = shBase[2U * halfRowsElems];
            auto shEvenL1 = shBase[3U * halfRowsElems];
            auto shOddL1 = shBase[4U * halfRowsElems];
            FastGatherMaskPat(shOddR2, oddBase, patR2, shCountR2);
            FastGatherMaskPat(shEvenR1, evenBase, patR1, shCountR1);
            FastGatherMaskPat(shOddR1, oddBase, patR1, shCountR1);
            FastGatherMaskPat(shEvenL1, evenData, patL1, curHalfElems + 1U);
            FastGatherMaskPat(shOddL1, oddData, patL1, curHalfElems + 1U);
            PipeBarrier<PIPE_V>();
            Duplicate(shOddR2, static_cast<T>(0), col01Mask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            Duplicate(shEvenR1, static_cast<T>(0), col0Mask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            Duplicate(shOddR1, static_cast<T>(0), col0Mask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            Duplicate(shEvenL1[lastCOff], static_cast<T>(0), lastMask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            Duplicate(shOddL1[lastCOff], static_cast<T>(0), lastMask, static_cast<uint8_t>(validRows), 1,
                      static_cast<uint8_t>(owBlocks));
            ResetMask();
        }
        PipeBarrier<PIPE_V>();
        UnaryRepeatParams rp{1, 1, static_cast<uint8_t>(owF32Blocks), static_cast<uint8_t>(2 * owBlocks)};
        if constexpr (K == 3 && sizeof(T) == 4) {
            // FP32 K=3 3-acc 零清零快径：kh=1 永远覆盖全部 curOh 行，直接 3 路 Muls 写入 accCur/acc1/acc2 省去 3 次 Duplicate。
            const float w0 = wUb.GetValue(wBase + 0), w1 = wUb.GetValue(wBase + 1), w2 = wUb.GetValue(wBase + 2);
            const float w3 = wUb.GetValue(wBase + 3), w4 = wUb.GetValue(wBase + 4), w5 = wUb.GetValue(wBase + 5);
            const float w6 = wUb.GetValue(wBase + 6), w7 = wUb.GetValue(wBase + 7), w8 = wUb.GetValue(wBase + 8);
            const uint32_t src1 = static_cast<uint32_t>((ohBeg * 2 - ihFirst) * OW);
            for (int32_t col = 0; col < OW; col += 64) {
                const uint64_t mask = (OW - col < 64) ? static_cast<uint64_t>(OW - col) : 64ULL;
                Muls(accCur[col], shBase[src1 + col], w3, mask, static_cast<uint8_t>(curOh), rp);
                Muls(acc1[col], evenData[src1 + col], w4, mask, static_cast<uint8_t>(curOh), rp);
                Muls(acc2[col], oddData[src1 + col], w5, mask, static_cast<uint8_t>(curOh), rp);
            }
            PipeBarrier<PIPE_V>(); // RAW：kh=0/2 Axpy 读取 kh=1 Muls 结果
            const int32_t ohLo0 = (ohBeg == 0) ? 1 : 0;
            const int32_t cnt0 = curOh - ohLo0;
            if (cnt0 > 0) {
                const uint32_t src0 = static_cast<uint32_t>(((ohBeg + ohLo0) * 2 - 1 - ihFirst) * OW);
                const uint32_t dst0 = static_cast<uint32_t>(ohLo0 * OW);
                for (int32_t col = 0; col < OW; col += 64) {
                    const uint64_t mask = (OW - col < 64) ? static_cast<uint64_t>(OW - col) : 64ULL;
                    Axpy(accCur[dst0 + col], shBase[src0 + col], w0, mask, static_cast<uint8_t>(cnt0), rp);
                    Axpy(acc1[dst0 + col], evenData[src0 + col], w1, mask, static_cast<uint8_t>(cnt0), rp);
                    Axpy(acc2[dst0 + col], oddData[src0 + col], w2, mask, static_cast<uint8_t>(cnt0), rp);
                }
                PipeBarrier<PIPE_V>(); // RAW：kh=2 或末段归约读取 accCur/acc1/acc2
            }
            const int32_t cnt2 = ((ohBeg + curOh - 1) * 2 + 1 > ihLast) ? (curOh - 1) : curOh;
            if (cnt2 > 0) {
                const uint32_t src2 = static_cast<uint32_t>((ohBeg * 2 + 1 - ihFirst) * OW);
                for (int32_t col = 0; col < OW; col += 64) {
                    const uint64_t mask = (OW - col < 64) ? static_cast<uint64_t>(OW - col) : 64ULL;
                    Axpy(accCur[col], shBase[src2 + col], w6, mask, static_cast<uint8_t>(cnt2), rp);
                    Axpy(acc1[col], evenData[src2 + col], w7, mask, static_cast<uint8_t>(cnt2), rp);
                    Axpy(acc2[col], oddData[src2 + col], w8, mask, static_cast<uint8_t>(cnt2), rp);
                }
                PipeBarrier<PIPE_V>(); // RAW：末段归约读取 accCur/acc1/acc2
            }
        } else {
            if constexpr (sizeof(T) == 4) {
                Duplicate(accCur, 0.0f, curOutElems);
                Duplicate(acc1, 0.0f, curOutElems);
                Duplicate(acc2, 0.0f, curOutElems);
                PipeBarrier<PIPE_V>();
            }
            for (int32_t kh = 0; kh < K; ++kh) {
                int32_t ohLo = 0;
                while (ohLo < curOh && (ohBeg + ohLo) * 2 + kh - P < ihFirst)
                    ++ohLo;
                int32_t ohHi = curOh;
                while (ohHi > ohLo && (ohBeg + ohHi - 1) * 2 + kh - P > ihLast)
                    --ohHi;
                const int32_t rowCnt = ohHi - ohLo;
                if (rowCnt <= 0)
                    continue;
                const int32_t r0 = (ohBeg + ohLo) * 2 + kh - P - ihFirst;
                const uint32_t srcRowOff = static_cast<uint32_t>(r0 * OW);
                const uint32_t dstOff = static_cast<uint32_t>(ohLo * OW);
                for (int32_t kw = 0; kw < K; ++kw) {
                    const T wt = wUb.GetValue(wBase + kh * K + kw);
                    LocalTensor<T> src;
                    if constexpr (K == 3) {
                        if (kw == 0)
                            src = shBase[srcRowOff];
                        else if (kw == 1)
                            src = evenData[srcRowOff];
                        else
                            src = oddData[srcRowOff];
                    } else if constexpr (K == 5) {
                        if (kw == 0)
                            src = shBase[srcRowOff];
                        else if (kw == 1)
                            src = shBase[halfRowsElems + srcRowOff];
                        else if (kw == 2)
                            src = evenData[srcRowOff];
                        else if (kw == 3)
                            src = oddData[srcRowOff];
                        else
                            src = shBase[2U * halfRowsElems + srcRowOff];
                    } else {
                        if (kw == 0)
                            src = shBase[srcRowOff];
                        else if (kw == 1)
                            src = shBase[halfRowsElems + srcRowOff];
                        else if (kw == 2)
                            src = shBase[2U * halfRowsElems + srcRowOff];
                        else if (kw == 3)
                            src = evenData[srcRowOff];
                        else if (kw == 4)
                            src = oddData[srcRowOff];
                        else if (kw == 5)
                            src = shBase[3U * halfRowsElems + srcRowOff];
                        else
                            src = shBase[4U * halfRowsElems + srcRowOff];
                    }
                    const int32_t slotAcc = kw % 3;
                    auto dst = (slotAcc == 0) ? accCur[dstOff] : ((slotAcc == 1) ? acc1[dstOff] : acc2[dstOff]);
                    for (int32_t cOff = 0; cOff < OW; cOff += 64) {
                        const uint64_t mask = (OW - cOff < 64) ? static_cast<uint64_t>(OW - cOff) : 64ULL;
                        Axpy(dst[cOff], src[cOff], wt, mask, static_cast<uint8_t>(rowCnt), rp);
                    }
                    if (slotAcc == 2 || kw == K - 1)
                        PipeBarrier<PIPE_V>();
                }
            }
        }
        ResetMask();
        // Add(accCur, acc1) 与 Adds(acc2, bv) 读写完全不相交，并行发射省去 1 道 PipeBarrier 与偏置拍。
        Add(accCur, accCur, acc1, curOutElems);
        if (d.hasBias)
            Adds(acc2, acc2, bv, curOutElems);
        PipeBarrier<PIPE_V>();
        Add(accCur, accCur, acc2, curOutElems);
        const int64_t yOff = plane * outPlane + static_cast<int64_t>(ohBeg) * OW;
        if constexpr (sizeof(T) == 4) {
            SetFlag<HardEvent::V_MTE3>(evYVM3Cur);
            WaitFlag<HardEvent::V_MTE3>(evYVM3Cur);
            DataCopy(yGm[yOff], accCur, curOutElems);
            SetFlag<HardEvent::MTE3_V>(evYM3VCur);
        } else {
            PipeBarrier<PIPE_V>();
            auto outCur = s ? outBase[outElems] : outBase;
            WaitFlag<HardEvent::MTE3_V>(evYM3VCur);
            Cast(outCur, accCur, RoundMode::CAST_RINT, curOutElems);
            SetFlag<HardEvent::V_MTE3>(evYVM3Cur);
            WaitFlag<HardEvent::V_MTE3>(evYVM3Cur);
            DataCopy(yGm[yOff], outCur, curOutElems);
            SetFlag<HardEvent::MTE3_V>(evYM3VCur);
        }
        ++gIter;
    }
    WaitFlag<HardEvent::V_MTE2>(evXVM2_0);
    WaitFlag<HardEvent::V_MTE2>(evXVM2_1);
    WaitFlag<HardEvent::MTE3_V>(evYM3V_0);
    WaitFlag<HardEvent::MTE3_V>(evYM3V_1);
}

template <typename T, int K>
__aicore__ __attribute__((noinline)) void RunContigBurstShifted(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                const DepthwiseConv2DTilingData* data)
{
    constexpr uint32_t PAD = static_cast<uint32_t>(K / 2);
    constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
    constexpr uint32_t BLOCK = 32U / static_cast<uint32_t>(sizeof(T));
    const DepthwiseConv2DTilingData d = *data;
    const uint32_t bidU32 = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnumU32 = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalPlanes = static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.c);
    const uint64_t pBeg = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>((bidU32 * static_cast<uint32_t>(totalPlanes)) / bnumU32)
                              : ((static_cast<uint64_t>(bidU32) * totalPlanes) / static_cast<uint64_t>(bnumU32));
    const uint64_t pEnd = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>(((bidU32 + 1U) * static_cast<uint32_t>(totalPlanes)) / bnumU32)
                              : ((static_cast<uint64_t>(bidU32 + 1U) * totalPlanes) / static_cast<uint64_t>(bnumU32));
    if (pBeg >= pEnd)
        return;
    if constexpr (K == 3) {
        if (pEnd - pBeg == 1ULL) {
            const uint32_t H = static_cast<uint32_t>(d.h);
            const uint32_t W = static_cast<uint32_t>(d.w);
            const uint32_t HW = H * W;
            const uint32_t c =
                (d.n == 1) ? static_cast<uint32_t>(pBeg) : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(d.c));
            const uint64_t gmOff = pBeg * static_cast<uint64_t>(HW);
            GlobalTensor<T> xGm, wGm, yGm;
            GlobalTensor<float> bGm;
            xGm.SetGlobalBuffer((__gm__ T*)x);
            wGm.SetGlobalBuffer((__gm__ T*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            yGm.SetGlobalBuffer((__gm__ T*)y);
            using PatT = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
            const uint32_t patBytes = (((HW + BLOCK + 255U) / 256U) * 32U) + 64U;
            const uint32_t patWords = patBytes / static_cast<uint32_t>(sizeof(PatT));
            // Zero-TPipe 单平面 K=3 1D 突发射频（Duplicate 目标优先分配在 UB 低地址）
            InitSocState();
            AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
            auto xRaw = ub.Alloc<T>(HW + 2U * BLOCK);
            auto sh = ub.Alloc<T>(2U * HW);
            auto patU8 = ub.Alloc<uint8_t>(2U * patBytes);
            auto sumUb = ub.Alloc<float>(HW);
            auto wUb = ub.Alloc<T>(32U);
            LocalTensor<float> bUb;
            if (d.hasBias)
                bUb = ub.Alloc<float>(16U);
            LocalTensor<T> outUb;
            if constexpr (sizeof(T) == 2)
                outUb = ub.Alloc<T>(HW);
            else
                outUb = sumUb;
            auto xData = xRaw[BLOCK];
            auto shL = sh;
            auto shR = sh[HW];
            auto patR1 = patU8.ReinterpretCast<PatT>();
            auto patL1 = patU8[patBytes].ReinterpretCast<PatT>();
            DataCopyPad(wUb, wGm[static_cast<uint64_t>(c) * 9ULL],
                        DataCopyExtParams{1U, 9U * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
            if (d.hasBias) {
                DataCopyPad(bUb, bGm[c], DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(0);
            DataCopy(xData, xGm[gmOff], HW);
            SetFlag<HardEvent::MTE2_V>(0);
            Duplicate(xRaw, static_cast<T>(0), BLOCK);
            Duplicate(xRaw[BLOCK + HW], static_cast<T>(0), BLOCK);
            Duplicate(patR1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
            Duplicate(patL1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
            if constexpr (sizeof(T) == 2) {
                patR1.SetValue(0, static_cast<uint16_t>(DwBits::kHalfWordHighBit));
                patL1.SetValue(0, static_cast<uint16_t>(DwBits::kExceptFirstLane));
            } else {
                patR1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown128));
                patL1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown2));
            }
            for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
                patR1.SetValue(bi, static_cast<PatT>(~PatT(0)));
                patL1.SetValue(bi, static_cast<PatT>(~PatT(0)));
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            const T w0 = wUb.GetValue(0U), w1 = wUb.GetValue(1U), w2 = wUb.GetValue(2U);
            const T w3 = wUb.GetValue(3U), w4 = wUb.GetValue(4U), w5 = wUb.GetValue(5U);
            const T w6 = wUb.GetValue(6U), w7 = wUb.GetValue(7U), w8 = wUb.GetValue(8U);
            const float bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
            WaitFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            PipeBarrier<PIPE_V>();
            FastGatherMaskPat(shL, xRaw, patR1, HW + BLOCK - 1U);
            FastGatherMaskPat(shR, xData, patL1, HW + 1U);
            PipeBarrier<PIPE_V>();
            ClearShiftedHorizontalEdges<T>(shL, shR, H, W, 1U);
            Duplicate(sumUb, bv, HW);
            PipeBarrier<PIPE_V>();
            const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
            const uint32_t hm1W = (H - 1U) * W;
            SetMaskCount();
            SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
            Axpy<float, T, false>(sumUb[W], shL, w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sumUb[W], xData, w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sumUb[W], shR, w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            SetVectorMask<T, MaskMode::COUNTER>(0, HW);
            Axpy<float, T, false>(sumUb, shL, w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sumUb, xData, w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sumUb, shR, w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
            Axpy<float, T, false>(sumUb, shL[W], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sumUb, xData[W], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sumUb, shR[W], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            ResetMask();
            if constexpr (sizeof(T) == 2) {
                Cast(outUb, sumUb, RoundMode::CAST_RINT, HW);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(yGm[gmOff], outUb, HW);
            return;
        }
    }
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t maxChunkP = static_cast<uint32_t>(d.layoutHeight);
    const uint32_t STRIDE = maxChunkP * HW;
    const uint32_t chTotalU32 = static_cast<uint32_t>(d.c);
    const uint64_t chTotal = static_cast<uint64_t>(chTotalU32);
    const uint32_t pBegC = (pBeg <= DwBits::kLowWordMask) ? (static_cast<uint32_t>(pBeg) % chTotalU32)
                                                          : static_cast<uint32_t>(pBeg % chTotal);
    const bool localWb = (static_cast<uint64_t>(pBegC) + (pEnd - pBeg) <= chTotal);
    const uint64_t wbBaseC = localWb ? static_cast<uint64_t>(pBegC) : 0ULL;
    const uint32_t wbChCnt = localWb ? static_cast<uint32_t>(pEnd - pBeg) : chTotalU32;
    const uint32_t wElems = wbChCnt * TAPS;
    const uint32_t wAl = ((wElems + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t bAl = d.hasBias ? (((wbChCnt + 7U) / 8U) * 8U) : 8U;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    using PatT = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    constexpr bool USE_GM_SHIFT = (K == 3 || K == 5);
    constexpr uint32_t N_PAT = (K == 3) ? 2U : 4U;
    const uint32_t patBytes = (((STRIDE + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t patWords = patBytes / static_cast<uint32_t>(sizeof(PatT));
    const bool fullSum = (sizeof(T) == 4) || (d.tilesPerRow != 0);
    // Zero-TPipe 连续多平面 1D 突发横移窗口核（Duplicate 目标置于 UB 低地址）
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    LocalTensor<T> xRaw, xData, sh;
    LocalTensor<PatT> patR1, patL1, patR2, patL2;
    if constexpr (USE_GM_SHIFT) {
        xRaw = ub.Alloc<T>(STRIDE + 2U * BLOCK);
        xData = xRaw[BLOCK];
        auto patU8 = ub.Alloc<uint8_t>(N_PAT * patBytes);
        patR1 = patU8.ReinterpretCast<PatT>();
        patL1 = patU8[patBytes].ReinterpretCast<PatT>();
        if constexpr (K == 5) {
            patR2 = patU8[2U * patBytes].ReinterpretCast<PatT>();
            patL2 = patU8[3U * patBytes].ReinterpretCast<PatT>();
        }
        sh = ub.Alloc<T>(static_cast<uint32_t>(K - 1) * STRIDE);
    } else {
        sh = ub.Alloc<T>(static_cast<uint32_t>(K) * STRIDE);
    }
    auto sumUb = ub.Alloc<float>((sizeof(T) == 2 && !fullSum) ? HW : STRIDE);
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        outUb = ub.Alloc<T>(STRIDE);
    } else {
        outUb = sumUb;
    }
    auto wUb = ub.Alloc<T>(wAl + 32U);
    LocalTensor<float> bUb;
    if (d.hasBias) {
        bUb = ub.Alloc<float>(bAl + 16U);
    }
    const uint64_t wGmOff = wbBaseC * static_cast<uint64_t>(TAPS);
    if ((wGmOff % BLOCK) == 0ULL && (wElems % BLOCK) == 0U) {
        DataCopy(wUb, wGm[wGmOff], wElems);
    } else {
        DataCopyPad(wUb, wGm[wGmOff], DataCopyExtParams{1U, wElems * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    }
    if (d.hasBias) {
        if ((wbBaseC % 8ULL) == 0ULL && (wbChCnt % 8U) == 0U) {
            DataCopy(bUb, bGm[wbBaseC], wbChCnt);
        } else {
            DataCopyPad(bUb, bGm[wbBaseC], DataCopyExtParams{1U, wbChCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
    }
    SetFlag<HardEvent::MTE2_S>(0);
    const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
    bool wbReady = false;
    bool patReady = !USE_GM_SHIFT;
    for (uint64_t pCur = pBeg; pCur < pEnd; pCur += static_cast<uint64_t>(maxChunkP)) {
        const uint32_t curP = static_cast<uint32_t>(
            (pEnd - pCur < static_cast<uint64_t>(maxChunkP)) ? (pEnd - pCur) : static_cast<uint64_t>(maxChunkP));
        const uint32_t totHW = curP * HW;
        const uint64_t gmOff = pCur * static_cast<uint64_t>(HW);
        if constexpr (USE_GM_SHIFT) {
            DataCopy(xData, xGm[gmOff], totHW);
        } else {
            for (uint32_t kw = 0U; kw < static_cast<uint32_t>(K); ++kw) {
                const int32_t shift = static_cast<int32_t>(kw) - static_cast<int32_t>(PAD);
                if (shift < 0) {
                    const uint8_t left = static_cast<uint8_t>(-shift);
                    DataCopyPad(sh[kw * STRIDE], xGm[gmOff],
                                DataCopyExtParams{1U, (totHW - left) * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                                DataCopyPadExtParams<T>{true, left, 0U, static_cast<T>(0)});
                } else if (shift == 0) {
                    DataCopy(sh[kw * STRIDE], xGm[gmOff], totHW);
                } else {
                    const uint8_t right = static_cast<uint8_t>(shift);
                    DataCopyPad(sh[kw * STRIDE], xGm[gmOff + static_cast<uint64_t>(right)],
                                DataCopyExtParams{1U, (totHW - right) * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                                DataCopyPadExtParams<T>{true, 0U, right, static_cast<T>(0)});
                }
            }
        }
        SetFlag<HardEvent::MTE2_V>(0);
        if constexpr (USE_GM_SHIFT) {
            Duplicate(xData[totHW], static_cast<T>(0), BLOCK);
            if (!patReady) {
                Duplicate(xRaw, static_cast<T>(0), BLOCK);
                Duplicate(patR1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
                Duplicate(patL1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
                if constexpr (K == 5) {
                    Duplicate(patR2[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
                    Duplicate(patL2[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
                }
                if constexpr (sizeof(T) == 2) {
                    patR1.SetValue(0, static_cast<uint16_t>(DwBits::kHalfWordHighBit));
                    patL1.SetValue(0, static_cast<uint16_t>(DwBits::kExceptFirstLane));
                    if constexpr (K == 5) {
                        patR2.SetValue(0, static_cast<uint16_t>(DwBits::kFinalLanePair));
                        patL2.SetValue(0, static_cast<uint16_t>(DwBits::kSkipFirstPair));
                    }
                } else {
                    patR1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown128));
                    patL1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown2));
                    if constexpr (K == 5) {
                        patR2.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown64));
                        patL2.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown4));
                    }
                }
                for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
                    patR1.SetValue(bi, static_cast<PatT>(~PatT(0)));
                    patL1.SetValue(bi, static_cast<PatT>(~PatT(0)));
                    if constexpr (K == 5) {
                        patR2.SetValue(bi, static_cast<PatT>(~PatT(0)));
                        patL2.SetValue(bi, static_cast<PatT>(~PatT(0)));
                    }
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                PipeBarrier<PIPE_V>();
                patReady = true;
            } else {
                PipeBarrier<PIPE_V>();
            }
        }
        if (!wbReady) {
            WaitFlag<HardEvent::MTE2_S>(0);
            wbReady = true;
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        const uint32_t totalRows = curP * H;
        if constexpr (K == 3) {
            FastGatherMaskPat(sh[0], xRaw, patR1, totHW + BLOCK - 1U);
            FastGatherMaskPat(sh[STRIDE], xData, patL1, totHW + 1U);
            PipeBarrier<PIPE_V>();
            ClearShiftedHorizontalEdges<T>(sh[0], sh[STRIDE], totalRows, W, 1U);
        } else if constexpr (K == 5) {
            FastGatherMaskPat(sh[0], xRaw, patR2, totHW + BLOCK - 2U);
            FastGatherMaskPat(sh[STRIDE], xRaw, patR1, totHW + BLOCK - 1U);
            FastGatherMaskPat(sh[2U * STRIDE], xData, patL1, totHW + 1U);
            FastGatherMaskPat(sh[3U * STRIDE], xData, patL2, totHW + 2U);
            PipeBarrier<PIPE_V>();
            ClearShiftedHorizontalEdges<T>(sh[STRIDE], sh[2U * STRIDE], totalRows, W, 1U);
            ClearShiftedHorizontalEdges<T>(sh[0], sh[3U * STRIDE], totalRows, W, 2U);
        } else {
            for (uint32_t s = 1U; s <= PAD; ++s) {
                ClearShiftedHorizontalEdges<T>(sh[(PAD - s) * STRIDE], sh[(PAD + s) * STRIDE], totalRows, W, s);
            }
        }
        PipeBarrier<PIPE_V>();
        uint32_t curC = (pCur == pBeg) ? pBegC : static_cast<uint32_t>(pCur % chTotal);
        const uint32_t wbBaseCU32 = static_cast<uint32_t>(wbBaseC);
        if (fullSum && curP >= 2U) {
            uint32_t cIt = curC;
            for (uint32_t ci = 0U; ci < curP; ++ci) {
                const uint32_t wIdx = cIt - wbBaseCU32;
                if (++cIt == chTotalU32)
                    cIt = 0U;
                Duplicate(sumUb[ci * HW], d.hasBias ? bUb.GetValue(wIdx) : 0.0f, HW);
            }
            PipeBarrier<PIPE_V>();
#define EMIT_BURST_TAP_T(TIDX, SUM_OFF_BASE, SRC_TENSOR, SRC_ROW_OFF)                                                  \
    do {                                                                                                               \
        uint32_t cT_ = curC;                                                                                           \
        for (uint32_t ci_ = 0U; ci_ < curP; ++ci_) {                                                                   \
            const uint32_t wIdx_ = cT_ - wbBaseCU32;                                                                   \
            if (++cT_ == chTotalU32)                                                                                   \
                cT_ = 0U;                                                                                              \
            const uint32_t off_ = ci_ * HW;                                                                            \
            Axpy<float, T, false>(sumUb[off_ + (SUM_OFF_BASE)], (SRC_TENSOR)[(SRC_ROW_OFF) + off_],                    \
                                  wUb.GetValue(wIdx_ * TAPS + (TIDX)), uint64_t(MASK_PLACEHOLDER), 1, axRep);          \
        }                                                                                                              \
        PipeBarrier<PIPE_V>();                                                                                         \
    } while (0)
            SetMaskCount();
            if constexpr (K == 3) {
                const uint32_t hm1W = (H - 1U) * W;
                auto shL = sh[0];
                auto shR = sh[STRIDE];
                SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
                EMIT_BURST_TAP_T(0U, W, shL, 0U);
                EMIT_BURST_TAP_T(1U, W, xData, 0U);
                EMIT_BURST_TAP_T(2U, W, shR, 0U);
                SetVectorMask<T, MaskMode::COUNTER>(0, HW);
                EMIT_BURST_TAP_T(3U, 0U, shL, 0U);
                EMIT_BURST_TAP_T(4U, 0U, xData, 0U);
                EMIT_BURST_TAP_T(5U, 0U, shR, 0U);
                SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
                EMIT_BURST_TAP_T(6U, 0U, shL, W);
                EMIT_BURST_TAP_T(7U, 0U, xData, W);
                EMIT_BURST_TAP_T(8U, 0U, shR, W);
            } else if constexpr (K == 5) {
                for (uint32_t kh = 0U; kh < 5U; ++kh) {
                    const int32_t dRow = static_cast<int32_t>(kh) - 2;
                    const uint32_t absD = static_cast<uint32_t>(dRow < 0 ? -dRow : dRow);
                    const uint32_t ohBeg = (dRow < 0) ? absD : 0U;
                    const uint32_t ihBeg = (dRow > 0) ? absD : 0U;
                    SetVectorMask<T, MaskMode::COUNTER>(0, (H - absD) * W);
                    const uint32_t tBase = kh * 5U;
                    EMIT_BURST_TAP_T(tBase + 0U, ohBeg * W, sh[0], ihBeg * W);
                    EMIT_BURST_TAP_T(tBase + 1U, ohBeg * W, sh[STRIDE], ihBeg * W);
                    EMIT_BURST_TAP_T(tBase + 2U, ohBeg * W, xData, ihBeg * W);
                    EMIT_BURST_TAP_T(tBase + 3U, ohBeg * W, sh[2U * STRIDE], ihBeg * W);
                    EMIT_BURST_TAP_T(tBase + 4U, ohBeg * W, sh[3U * STRIDE], ihBeg * W);
                }
            } else {
                for (uint32_t kh = 0U; kh < static_cast<uint32_t>(K); ++kh) {
                    const int32_t dRow = static_cast<int32_t>(kh) - static_cast<int32_t>(PAD);
                    const uint32_t absD = static_cast<uint32_t>(dRow < 0 ? -dRow : dRow);
                    const uint32_t ohBeg = (dRow < 0) ? absD : 0U;
                    const uint32_t ihBeg = (dRow > 0) ? absD : 0U;
                    const uint32_t activeElems = (H - absD) * W;
                    SetVectorMask<T, MaskMode::COUNTER>(0, activeElems);
                    for (uint32_t kw = 0U; kw < static_cast<uint32_t>(K); ++kw) {
                        EMIT_BURST_TAP_T(kh * static_cast<uint32_t>(K) + kw, ohBeg * W, sh[kw * STRIDE], ihBeg * W);
                    }
                }
            }
#undef EMIT_BURST_TAP_T
            SetMaskNorm();
            ResetMask();
            if constexpr (sizeof(T) == 2) {
                Cast(outUb, sumUb, RoundMode::CAST_RINT, totHW);
                PipeBarrier<PIPE_V>();
            }
        } else {
            for (uint32_t ci = 0U; ci < curP; ++ci) {
                const uint32_t off = ci * HW;
                const uint32_t wIdx = curC - wbBaseCU32;
                if (++curC == chTotalU32)
                    curC = 0U;
                const uint32_t wOff = wIdx * TAPS;
                const float bv = d.hasBias ? bUb.GetValue(wIdx) : 0.0f;
                auto sumCur = fullSum ? sumUb[off] : sumUb;
                Duplicate(sumCur, bv, HW);
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                if constexpr (K == 3) {
                    const uint32_t hm1W = (H - 1U) * W;
                    auto shL = sh[off];
                    auto xC = xData[off];
                    auto shR = sh[STRIDE + off];
                    SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
                    Axpy<float, T, false>(sumCur[W], shL, wUb.GetValue(wOff + 0U), uint64_t(MASK_PLACEHOLDER), 1,
                                          axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(sumCur[W], xC, wUb.GetValue(wOff + 1U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(sumCur[W], shR, wUb.GetValue(wOff + 2U), uint64_t(MASK_PLACEHOLDER), 1,
                                          axRep);
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<T, MaskMode::COUNTER>(0, HW);
                    Axpy<float, T, false>(sumCur, shL, wUb.GetValue(wOff + 3U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(sumCur, xC, wUb.GetValue(wOff + 4U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(sumCur, shR, wUb.GetValue(wOff + 5U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
                    Axpy<float, T, false>(sumCur, shL[W], wUb.GetValue(wOff + 6U), uint64_t(MASK_PLACEHOLDER), 1,
                                          axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(sumCur, xC[W], wUb.GetValue(wOff + 7U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(sumCur, shR[W], wUb.GetValue(wOff + 8U), uint64_t(MASK_PLACEHOLDER), 1,
                                          axRep);
                    PipeBarrier<PIPE_V>();
                } else if constexpr (K == 5) {
                    for (uint32_t kh = 0U; kh < 5U; ++kh) {
                        const int32_t dRow = static_cast<int32_t>(kh) - 2;
                        const uint32_t absD = static_cast<uint32_t>(dRow < 0 ? -dRow : dRow);
                        const uint32_t ohBeg = (dRow < 0) ? absD : 0U;
                        const uint32_t ihBeg = (dRow > 0) ? absD : 0U;
                        SetVectorMask<T, MaskMode::COUNTER>(0, (H - absD) * W);
                        const uint32_t tBase = wOff + kh * 5U;
                        Axpy<float, T, false>(sumCur[ohBeg * W], sh[off + ihBeg * W], wUb.GetValue(tBase + 0U),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                        Axpy<float, T, false>(sumCur[ohBeg * W], sh[STRIDE + off + ihBeg * W], wUb.GetValue(tBase + 1U),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                        Axpy<float, T, false>(sumCur[ohBeg * W], xData[off + ihBeg * W], wUb.GetValue(tBase + 2U),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                        Axpy<float, T, false>(sumCur[ohBeg * W], sh[2U * STRIDE + off + ihBeg * W],
                                              wUb.GetValue(tBase + 3U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                        Axpy<float, T, false>(sumCur[ohBeg * W], sh[3U * STRIDE + off + ihBeg * W],
                                              wUb.GetValue(tBase + 4U), uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    for (uint32_t kh = 0U; kh < static_cast<uint32_t>(K); ++kh) {
                        const int32_t dRow = static_cast<int32_t>(kh) - static_cast<int32_t>(PAD);
                        const uint32_t absD = static_cast<uint32_t>(dRow < 0 ? -dRow : dRow);
                        const uint32_t ohBeg = (dRow < 0) ? absD : 0U;
                        const uint32_t ihBeg = (dRow > 0) ? absD : 0U;
                        const uint32_t activeElems = (H - absD) * W;
                        SetVectorMask<T, MaskMode::COUNTER>(0, activeElems);
                        for (uint32_t kw = 0U; kw < static_cast<uint32_t>(K); ++kw) {
                            Axpy<float, T, false>(sumCur[ohBeg * W], sh[kw * STRIDE + off + ihBeg * W],
                                                  wUb.GetValue(wOff + kh * static_cast<uint32_t>(K) + kw),
                                                  uint64_t(MASK_PLACEHOLDER), 1, axRep);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
                SetMaskNorm();
                ResetMask();
                if constexpr (sizeof(T) == 2) {
                    Cast(outUb[off], sumCur, RoundMode::CAST_RINT, HW);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(yGm[gmOff], outUb, totHW);
        if (pCur + static_cast<uint64_t>(curP) < pEnd) {
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }
}

// Zero-TPipe 40核纯 AIV 零转置非16对齐 Shifted-Window 引擎 v2 (layoutMode=65, FP16 偶宽, K in {3,5}, S=1, D=1, P in {0, K/2}):
// 核心数据流: 1D 连续突发满带宽读 inRaw(双缓冲) -> 1条 uint32_t Gather 展开至32B对齐+尾补0 -> 2/4条 vreducev2 零清边移位
// UB 布局: 全部 Duplicate 目标 (biasTpl/xRaw/expIdx/patU8/patOutU8) 连续置顶 <=36 KiB << 64 KiB，高址零 Duplicate 免疫 16-bit 别名
template <int K>
__aicore__ __attribute__((noinline)) void RunUnalignedShiftedHalf(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                  const DepthwiseConv2DTilingData* data)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
        constexpr uint32_t N_PAT = static_cast<uint32_t>(K - 1);
        const DepthwiseConv2DTilingData d = *data;
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
        const uint64_t totalPlanes = static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.c);
        const uint64_t pBeg = (static_cast<uint64_t>(bid) * totalPlanes) / static_cast<uint64_t>(bnum);
        const uint64_t pEnd = (static_cast<uint64_t>(bid + 1U) * totalPlanes) / static_cast<uint64_t>(bnum);
        if (pBeg >= pEnd)
            return;
        const uint32_t H = static_cast<uint32_t>(d.h);
        const uint32_t W = static_cast<uint32_t>(d.w);
        const uint32_t OH = static_cast<uint32_t>(d.oh);
        const uint32_t OW = static_cast<uint32_t>(d.ow);
        const uint32_t P = static_cast<uint32_t>(d.pad);
        const uint32_t W_al = static_cast<uint32_t>(d.layoutWidth);
        const uint32_t W_al2 = W_al >> 1;
        const uint32_t W2 = W >> 1;
        const uint32_t maxChunkP = static_cast<uint32_t>(d.layoutHeight);
        const uint32_t inHW = H * W;
        const uint32_t outHW = OH * OW;
        const uint32_t inPlanePad = H * W_al;
        const uint32_t outPlanePad = OH * W_al;
        const uint32_t inSlotE = maxChunkP * inPlanePad;
        const uint32_t outSlotE = maxChunkP * outPlanePad;
        const uint32_t inRawAl = ((maxChunkP * inHW + 15U) / 16U) * 16U;
        const uint32_t outRawAl = ((maxChunkP * outHW + 15U) / 16U) * 16U;
        const uint32_t inAllocE = ((inSlotE + 32U + 15U) / 16U) * 16U;
        const uint32_t idxAlloc = (((inSlotE >> 1) + 63U) / 64U) * 64U;
        const uint32_t patBytes = (((inSlotE + 16U + 255U) / 256U) * 32U) + 64U;
        const uint32_t patWords = patBytes >> 1;
        const uint32_t patOutBytes = (((outSlotE + 255U) / 256U) * 32U) + 64U;
        const uint32_t chTotal = static_cast<uint32_t>(d.c);
        const uint32_t pBegC = static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal));
        const bool localWb = (static_cast<uint64_t>(pBegC) + (pEnd - pBeg) <= static_cast<uint64_t>(chTotal));
        const uint32_t wbBaseC = localWb ? pBegC : 0U;
        const uint32_t wbChCnt = localWb ? static_cast<uint32_t>(pEnd - pBeg) : chTotal;
        const uint32_t wElems = wbChCnt * TAPS;
        const uint32_t wAl = ((wElems + 15U) / 16U) * 16U;
        const uint32_t bAl = d.hasBias ? (((wbChCnt + 7U) / 8U) * 8U) : 8U;
        GlobalTensor<half> xGm, wGm, yGm;
        GlobalTensor<float> bGm;
        xGm.SetGlobalBuffer((__gm__ half*)x);
        wGm.SetGlobalBuffer((__gm__ half*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ half*)y);
        InitSocState();
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
        // 低 64 KiB 区：全部 Duplicate 目标连续置顶，总计 <=38 KiB << 64 KiB
        auto biasTpl = ub.Alloc<float>(maxChunkP * 64U);
        auto xRaw = ub.Alloc<half>(inAllocE);
        auto expIdx = ub.Alloc<uint32_t>(idxAlloc);
        auto patU8 = ub.Alloc<uint8_t>(N_PAT * patBytes);
        auto patOutU8 = ub.Alloc<uint8_t>(patOutBytes);
        // 高址区：不调用 Duplicate；双缓冲 1D 输入 inRaw0/1（前置 32B 零槽作 OOB 零源）与 1D 输出 outUb0/1
        auto inRaw0 = ub.Alloc<half>(inRawAl + 16U);
        auto inRaw1 = ub.Alloc<half>(inRawAl + 16U);
        auto sh = ub.Alloc<half>(N_PAT * inSlotE);
        auto sumUb = ub.Alloc<float>(outSlotE);
        auto outUb0 = ub.Alloc<half>(outRawAl + 16U);
        auto outUb1 = ub.Alloc<half>(outRawAl + 16U);
        auto wUb = ub.Alloc<half>(wAl + 16U);
        LocalTensor<float> bUb;
        if (d.hasBias)
            bUb = ub.Alloc<float>(bAl + 16U);
        const DataCopyPadExtParams<half> noPadH{false, 0U, 0U, static_cast<half>(0)};
        DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBaseC) * static_cast<uint64_t>(TAPS)],
                    DataCopyExtParams{1U, wElems * 2U, 0U, 0U, 0U}, noPadH);
        if (d.hasBias) {
            DataCopyPad(bUb, bGm[wbBaseC], DataCopyExtParams{1U, wbChCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        Duplicate(biasTpl, 0.0f, 64U);
        Duplicate(xRaw, static_cast<half>(0), 16U);
        PipeBarrier<PIPE_V>();
        Copy(inRaw0.ReinterpretCast<float>(), biasTpl, 8ULL, 1U, CopyRepeatParams{1, 1, 8, 8});
        Copy(inRaw1.ReinterpretCast<float>(), biasTpl, 8ULL, 1U, CopyRepeatParams{1, 1, 8, 8});
        ResetMask();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        const uint32_t curP0 = static_cast<uint32_t>(
            (pEnd - pBeg < static_cast<uint64_t>(maxChunkP)) ? (pEnd - pBeg) : static_cast<uint64_t>(maxChunkP));
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyPad(inRaw0[16U], xGm[pBeg * static_cast<uint64_t>(inHW)],
                    DataCopyExtParams{1U, curP0 * inHW * 2U, 0U, 0U, 0U}, noPadH);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto pat0 = patU8.ReinterpretCast<uint16_t>();
        auto pat1 = patU8[patBytes].ReinterpretCast<uint16_t>();
        Duplicate(pat0[16U], static_cast<uint16_t>(DwBits::kFullHalfWord), patWords - 16U);
        Duplicate(pat1[16U], static_cast<uint16_t>(DwBits::kFullHalfWord), patWords - 16U);
        // V->S 保护：确保 pat0/pat1 尾部 Duplicate 完成后再由 Scalar 写前 16 个 uint16
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        auto idxI32 = expIdx.ReinterpretCast<int32_t>();
        for (uint32_t c = 0U; c < W_al2; ++c) {
            idxI32.SetValue(c, (c < W2) ? static_cast<int32_t>(32U + c * 4U) : 0);
        }
        pat0.SetValue(0, (P > 0U) ? static_cast<uint16_t>(DwBits::kHalfWordHighBit)
                                  : static_cast<uint16_t>(DwBits::kExceptFirstLane));
        pat1.SetValue(0, (P > 0U) ? static_cast<uint16_t>(DwBits::kExceptFirstLane)
                                  : static_cast<uint16_t>(DwBits::kSkipFirstPair));
        for (uint32_t bi = 1U; bi < 16U; ++bi) {
            pat0.SetValue(bi, static_cast<uint16_t>(DwBits::kFullHalfWord));
            pat1.SetValue(bi, static_cast<uint16_t>(DwBits::kFullHalfWord));
        }
        const uint32_t rowMaskU16 = W_al >> 4;
        auto patOut16 = patOutU8.ReinterpretCast<uint16_t>();
        for (uint32_t w = 0U; w < rowMaskU16; ++w) {
            const uint32_t bitBase = w << 4;
            uint16_t mv = 0U;
            if (bitBase + 16U <= OW)
                mv = DwBits::kFullHalfWord;
            else if (bitBase < OW)
                mv = static_cast<uint16_t>((1U << (OW - bitBase)) - 1U);
            patOut16.SetValue(w, mv);
        }
        const uint32_t totalOutRows = maxChunkP * OH;
        const uint32_t patOutTotalU16 = totalOutRows * rowMaskU16;
        uint32_t seedRows = 1U;
        while (seedRows < totalOutRows && ((seedRows * rowMaskU16) & 15U) != 0U)
            ++seedRows;
        for (uint32_t r = 1U; r < seedRows; ++r) {
            for (uint32_t w = 0U; w < rowMaskU16; ++w)
                patOut16.SetValue(r * rowMaskU16 + w, patOut16.GetValue(w));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        const int32_t rowInBytes = static_cast<int32_t>(W * 2U);
        for (uint32_t readyR = 1U; readyR < H; readyR <<= 1U) {
            const uint32_t takeR = (readyR < (H - readyR)) ? readyR : (H - readyR);
            AddsI32Normal(idxI32[readyR * W_al2], idxI32, static_cast<int32_t>(readyR) * rowInBytes, takeR * W_al2);
            PipeBarrier<PIPE_V>();
        }
        const int32_t planeInBytes = static_cast<int32_t>(inHW * 2U);
        const uint32_t planePad2 = inPlanePad >> 1;
        for (uint32_t readyP = 1U; readyP < maxChunkP; readyP <<= 1U) {
            const uint32_t takeP = (readyP < (maxChunkP - readyP)) ? readyP : (maxChunkP - readyP);
            AddsI32Normal(idxI32[readyP * planePad2], idxI32, static_cast<int32_t>(readyP) * planeInBytes,
                          takeP * planePad2);
            PipeBarrier<PIPE_V>();
        }
        {
            const uint32_t validLast = W2 & 7U;
            const uint64_t tailM = (~((1ULL << validLast) - 1ULL)) & DwBits::kLowByteWide;
            uint64_t tm[2] = {tailM, 0ULL};
            const uint32_t totInRows = maxChunkP * H;
            const uint8_t rowBlkStr = static_cast<uint8_t>(W_al2 >> 3);
            for (uint32_t r0 = 0U; r0 < totInRows; r0 += 255U) {
                const uint8_t cnt = static_cast<uint8_t>((totInRows - r0 < 255U) ? (totInRows - r0) : 255U);
                Duplicate(idxI32[r0 * W_al2 + (W_al2 - 8U)], 0, tm, cnt, 1U, rowBlkStr);
            }
            ResetMask();
        }
        // 倍增 patOut16 至全部 maxChunkP * OH 行（纯 PIPE_V Copy，避免 UB DataCopy 流水歧义）
        {
            uint32_t readyU = seedRows * rowMaskU16;
            while (readyU < patOutTotalU16) {
                const uint32_t takeU = (readyU < (patOutTotalU16 - readyU)) ? readyU : (patOutTotalU16 - readyU);
                const uint32_t takeAl = ((takeU + 15U) / 16U) * 16U;
                uint32_t off = 0U;
                while (off < takeAl) {
                    const uint32_t rem = takeAl - off;
                    if (rem >= 128U) {
                        const uint32_t reps = ((rem >> 7) < 255U) ? (rem >> 7) : 255U;
                        Copy(patOut16[readyU + off], patOut16[off], 128ULL, static_cast<uint8_t>(reps),
                             CopyRepeatParams{1, 1, 8, 8});
                        off += reps << 7;
                    } else {
                        Copy(patOut16[readyU + off], patOut16[off], static_cast<uint64_t>(rem), 1U,
                             CopyRepeatParams{1, 1, 8, 8});
                        off += rem;
                    }
                }
                PipeBarrier<PIPE_V>();
                readyU += takeU;
            }
            ResetMask();
        }
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        const uint32_t bCopyReps = outPlanePad >> 6;
        const uint32_t bCopyTail = outPlanePad & 63U;
        const uint32_t bCopyFull = bCopyReps << 6;
        const UnaryRepeatParams axRep{1, 1, 8, 4};
        auto xData = xRaw[16U];
        auto xDataU32 = xData.ReinterpretCast<uint32_t>();
        auto outPad = sh[0];
        uint64_t gIter = 0ULL;
        for (uint64_t pCur = pBeg; pCur < pEnd; pCur += static_cast<uint64_t>(maxChunkP)) {
            const uint8_t s = static_cast<uint8_t>(gIter & 1ULL);
            const uint8_t ns = s ^ 1U;
            const uint32_t curP = static_cast<uint32_t>(
                (pEnd - pCur < static_cast<uint64_t>(maxChunkP)) ? (pEnd - pCur) : static_cast<uint64_t>(maxChunkP));
            const uint64_t pNxt = pCur + static_cast<uint64_t>(curP);
            if (pNxt < pEnd) {
                const uint32_t nxtP = static_cast<uint32_t>((pEnd - pNxt < static_cast<uint64_t>(maxChunkP))
                                                                ? (pEnd - pNxt)
                                                                : static_cast<uint64_t>(maxChunkP));
                auto inNxt = ns ? inRaw1 : inRaw0;
                if (ns)
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                else
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopyPad(inNxt[16U], xGm[pNxt * static_cast<uint64_t>(inHW)],
                            DataCopyExtParams{1U, nxtP * inHW * 2U, 0U, 0U, 0U}, noPadH);
                if (ns)
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                else
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            auto inCur = s ? inRaw1 : inRaw0;
            auto outCur = s ? outUb1 : outUb0;
            const uint32_t curInE = curP * inPlanePad;
            const uint32_t curOutE = curP * outPlanePad;
            if (s)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            else
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            // 1 条 uint32_t Gather 瞬间完成行对齐展开 + 行尾自动补零，并立刻释放 inCur 给下一轮 MTE2。
            Gather(xDataU32, inCur.ReinterpretCast<uint32_t>(), expIdx, 0U, curInE >> 1);
            if (s)
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            else
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Duplicate(xData[curInE], static_cast<half>(0), 16U);
            const uint32_t curC = (pCur == pBeg) ? pBegC : static_cast<uint32_t>(pCur % static_cast<uint64_t>(chTotal));
            if (d.hasBias) {
                uint32_t cScan = curC;
                for (uint32_t ci = 0U; ci < curP; ++ci) {
                    const uint32_t wIdx = cScan - wbBaseC;
                    if (++cScan == chTotal)
                        cScan = 0U;
                    Duplicate(biasTpl[ci * 64U], bUb.GetValue(wIdx), 64U);
                }
            }
            PipeBarrier<PIPE_V>();
            if (P > 0U) {
                FastGatherMaskPat(sh[0], xRaw, pat0, curInE + 15U);
                FastGatherMaskPat(sh[inSlotE], xData, pat1, curInE + 1U);
            } else {
                FastGatherMaskPat(sh[0], xData, pat0, curInE + 1U);
                FastGatherMaskPat(sh[inSlotE], xData, pat1, curInE + 2U);
            }
            for (uint32_t ci = 0U; ci < curP; ++ci) {
                const uint32_t off = ci * outPlanePad;
                const uint32_t tplOff = d.hasBias ? (ci * 64U) : 0U;
                for (uint32_t bOff = 0U; bOff < bCopyFull; bOff += 255U * 64U) {
                    const uint32_t remR = (bCopyFull - bOff) >> 6;
                    const uint8_t reps = static_cast<uint8_t>((remR < 255U) ? remR : 255U);
                    Copy(sumUb[off + bOff], biasTpl[tplOff], 64ULL, reps, CopyRepeatParams{1, 1, 8, 0});
                }
                if (bCopyTail > 0U) {
                    Copy(sumUb[off + bCopyFull], biasTpl[tplOff], static_cast<uint64_t>(bCopyTail), 1U,
                         CopyRepeatParams{1, 1, 8, 0});
                }
            }
            if (bCopyTail > 0U)
                ResetMask();
            PipeBarrier<PIPE_V>();
#define EMIT_UNAL_TAP(TIDX, SUM_ROW_OFF, SRC_TENSOR, SRC_ROW_OFF)                                                      \
    do {                                                                                                               \
        uint32_t cT_ = curC;                                                                                           \
        for (uint32_t ci_ = 0U; ci_ < curP; ++ci_) {                                                                   \
            const uint32_t wIdx_ = cT_ - wbBaseC;                                                                      \
            if (++cT_ == chTotal)                                                                                      \
                cT_ = 0U;                                                                                              \
            Axpy<float, half, false>(sumUb[ci_ * outPlanePad + (SUM_ROW_OFF)],                                         \
                                     (SRC_TENSOR)[ci_ * inPlanePad + (SRC_ROW_OFF)],                                   \
                                     wUb.GetValue(wIdx_ * TAPS + (TIDX)), uint64_t(MASK_PLACEHOLDER), 1, axRep);       \
        }                                                                                                              \
        PipeBarrier<PIPE_V>();                                                                                         \
    } while (0)
            SetMaskCount();
            if (P > 0U) {
                const uint32_t hm1W = (H - 1U) * W_al;
                auto shL = sh[0];
                auto shR = sh[inSlotE];
                SetVectorMask<half, MaskMode::COUNTER>(0, hm1W);
                EMIT_UNAL_TAP(0U, W_al, shL, 0U);
                EMIT_UNAL_TAP(1U, W_al, xData, 0U);
                EMIT_UNAL_TAP(2U, W_al, shR, 0U);
                SetVectorMask<half, MaskMode::COUNTER>(0, outPlanePad);
                EMIT_UNAL_TAP(3U, 0U, shL, 0U);
                EMIT_UNAL_TAP(4U, 0U, xData, 0U);
                EMIT_UNAL_TAP(5U, 0U, shR, 0U);
                SetVectorMask<half, MaskMode::COUNTER>(0, hm1W);
                EMIT_UNAL_TAP(6U, 0U, shL, W_al);
                EMIT_UNAL_TAP(7U, 0U, xData, W_al);
                EMIT_UNAL_TAP(8U, 0U, shR, W_al);
            } else {
                auto shR1 = sh[0];
                auto shR2 = sh[inSlotE];
                SetVectorMask<half, MaskMode::COUNTER>(0, outPlanePad);
                for (uint32_t kh = 0U; kh < 3U; ++kh) {
                    const uint32_t iOff = kh * W_al;
                    const uint32_t tB = kh * 3U;
                    EMIT_UNAL_TAP(tB + 0U, 0U, xData, iOff);
                    EMIT_UNAL_TAP(tB + 1U, 0U, shR1, iOff);
                    EMIT_UNAL_TAP(tB + 2U, 0U, shR2, iOff);
                }
            }
#undef EMIT_UNAL_TAP
            SetMaskNorm();
            ResetMask();
            Cast(outPad, sumUb, RoundMode::CAST_RINT, curOutE);
            PipeBarrier<PIPE_V>();
            if (s)
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            else
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            FastGatherMaskPat(outCur, outPad, patOut16, curOutE);
            PipeBarrier<PIPE_V>();
            if (s) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            }
            DataCopyPad(yGm[pCur * static_cast<uint64_t>(outHW)], outCur,
                        DataCopyExtParams{1U, curP * outHW * 2U, 0U, 0U, 0U});
            if (s)
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            else
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            ++gIter;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
}
} // namespace NsDepthwiseConv2D
#endif
