/*!
 * \file dw2d_kernel_pw.h
 * \brief 逐点缩放与全平面点积。连续平面合并搬运，跨步输入按输出坐标采样。
 */

#ifndef DW2D_KERNEL_PW_H
#define DW2D_KERNEL_PW_H
#include "dw2d_vec_common.h"

namespace NsDepthwiseConv2D
{
template <typename T>
__aicore__ inline void RunOrderedDotFastV3(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                           const DepthwiseConv2DTilingData* data)
{
    const DepthwiseConv2DTilingData d = *data;
    const int32_t N = static_cast<int32_t>(d.n);
    const int32_t C = static_cast<int32_t>(d.c);
    const int32_t K_ELEMS = static_cast<int32_t>(d.kh * d.kw);
    const int32_t chBlock = static_cast<int32_t>(d.layoutWidth);
    const uint32_t bid = GetBlockIdx();
    const uint32_t bnum = GetBlockNum();
    const int32_t chGroups = (C + chBlock - 1) / chBlock;
    const uint64_t totalTasks = static_cast<uint64_t>(N) * static_cast<uint64_t>(chGroups);
    if (bid >= totalTasks)
        return;
    const uint64_t base = totalTasks / bnum, extra = totalTasks % bnum;
    const uint64_t tBeg = bid * base + (bid < extra ? bid : extra);
    const uint64_t tEnd = (bid + 1ULL) * base + ((bid + 1ULL) < extra ? (bid + 1ULL) : extra);
    if (tBeg >= tEnd)
        return;
    constexpr uint32_t RAW_BLK = (sizeof(T) == 2) ? 16U : 8U;
    constexpr uint32_t VEC_E = (sizeof(T) == 2) ? 128U : 64U;
    const uint32_t kAl = ((static_cast<uint32_t>(K_ELEMS) + 63U) / 64U) * 64U;
    const uint32_t kRawAl = ((static_cast<uint32_t>(K_ELEMS) + RAW_BLK - 1U) / RAW_BLK) * RAW_BLK;
    const uint32_t slotElems = static_cast<uint32_t>(chBlock) * kAl;
    const uint32_t outAl = ((static_cast<uint32_t>(chBlock) + 15U) / 16U) * 16U;
    const bool use1DBurst = (d.layoutHeight == 2);
    const uint32_t rawSlotAl = (((static_cast<uint32_t>(chBlock) * static_cast<uint32_t>(K_ELEMS)) + 63U) / 64U) * 64U;
    // Zero-TPipe 零转置树归约点积核：use1DBurst 走 1D 连续突发 + 1D Mul + 单次 Gather 消灭 2D DataCopyPad 10x 带宽墙
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    // 256B 零模板置顶（<256B << 64KiB），kAl>kRawAl 时用 32-bit 寻址 Copy 清零，避免 16-bit 截断别名
    auto zeroBlk = ub.Alloc<T>(VEC_E);
    auto zero64F = ub.Alloc<float>(64U);
    LocalTensor<uint32_t> odIdx;
    LocalTensor<float> prodRaw;
    if (use1DBurst) {
        odIdx = ub.Alloc<uint32_t>(slotElems);
        prodRaw = ub.Alloc<float>(rawSlotAl + 64U);
    }
    const uint32_t xwSlotE = use1DBurst ? (rawSlotAl + RAW_BLK) : slotElems;
    auto xwBase = ub.Alloc<T>(4U * xwSlotE);
    auto xRaw0 = xwBase;
    auto xRaw1 = xwBase[xwSlotE];
    auto wRaw0 = xwBase[2U * xwSlotE];
    auto wRaw1 = xwBase[3U * xwSlotE];
    auto prod = ub.Alloc<float>(slotElems);
    LocalTensor<float> wF, bUb0, bUb1;
    LocalTensor<half> outH0, outH1;
    if constexpr (sizeof(T) == 2) {
        wF = ub.Alloc<float>(use1DBurst ? rawSlotAl : slotElems);
        outH0 = ub.Alloc<half>(2U * outAl + 32U);
        outH1 = outH0[outAl];
    }
    if (d.hasBias) {
        auto bUbBase = ub.Alloc<float>(2U * outAl + 32U);
        bUb0 = bUbBase;
        bUb1 = bUbBase[outAl];
    }
    auto sum0 = ub.Alloc<float>(2U * outAl + 16U);
    auto sum1 = sum0[outAl];
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    if (!use1DBurst && kAl > kRawAl) {
        Duplicate(zeroBlk, static_cast<T>(0), VEC_E);
        PipeBarrier<PIPE_V>();
        const uint32_t zTot = 4U * xwSlotE;
        uint32_t zOff = 0U;
        while (zOff < zTot) {
            const uint32_t rem = zTot - zOff;
            const uint32_t reps = ((rem / VEC_E) > 255U) ? 255U : (rem / VEC_E);
            Copy(xwBase[zOff], zeroBlk, static_cast<uint64_t>(VEC_E), static_cast<uint8_t>(reps),
                 CopyRepeatParams{1, 0, 8, 0});
            zOff += reps * VEC_E;
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    const uint32_t kBytes = static_cast<uint32_t>(K_ELEMS) * static_cast<uint32_t>(sizeof(T));
    const uint32_t dstGapBlks = (kAl - kRawAl) * static_cast<uint32_t>(sizeof(T)) / 32U;
    const uint8_t rightPad = static_cast<uint8_t>(kRawAl - static_cast<uint32_t>(K_ELEMS));
    const uint32_t chunks64 = kAl / 64U;
    const uint16_t rowBlkStride = static_cast<uint16_t>(kAl / 8U);
    {
        const int32_t cg0 = static_cast<int32_t>(tBeg / static_cast<uint64_t>(N));
        const int32_t n0 = static_cast<int32_t>(tBeg % static_cast<uint64_t>(N));
        const int32_t c0 = cg0 * chBlock;
        const uint32_t cnt = static_cast<uint32_t>((c0 + chBlock <= C) ? chBlock : (C - c0));
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if (use1DBurst) {
            DataCopyPad(xRaw0,
                        xGm[(static_cast<uint64_t>(n0) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)) *
                            static_cast<uint64_t>(K_ELEMS)],
                        DataCopyExtParams{1U, cnt * kBytes, 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
        } else {
            DataCopyPad(xRaw0,
                        xGm[(static_cast<uint64_t>(n0) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)) *
                            static_cast<uint64_t>(K_ELEMS)],
                        DataCopyExtParams{static_cast<uint16_t>(cnt), kBytes, 0U, dstGapBlks, 0U},
                        DataCopyPadExtParams<T>{rightPad != 0U, 0U, rightPad, static_cast<T>(0)});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        if (use1DBurst) {
            DataCopyPad(wRaw0, wGm[static_cast<uint64_t>(c0) * static_cast<uint64_t>(K_ELEMS)],
                        DataCopyExtParams{1U, cnt * kBytes, 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
        } else {
            DataCopyPad(wRaw0, wGm[static_cast<uint64_t>(c0) * static_cast<uint64_t>(K_ELEMS)],
                        DataCopyExtParams{static_cast<uint16_t>(cnt), kBytes, 0U, dstGapBlks, 0U},
                        DataCopyPadExtParams<T>{rightPad != 0U, 0U, rightPad, static_cast<T>(0)});
        }
        if (d.hasBias) {
            const uint8_t bPad = static_cast<uint8_t>((8U - (cnt & 7U)) & 7U);
            DataCopyPad(bUb0, bGm[c0], DataCopyExtParams{1U, cnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }
    if (use1DBurst) {
        // 与首轮 1D MTE2 飞行重叠构造 Gather 索引表 + 永久 OOB 零槽 prodRaw[rawSlotAl]
        Duplicate(zero64F, 0.0f, 64U);
        auto idxI = odIdx.template ReinterpretCast<int32_t>();
        const int32_t oobB = static_cast<int32_t>(rawSlotAl * 4U);
        for (uint32_t j = 0U; j < kAl; ++j) {
            idxI.SetValue(j, (j < static_cast<uint32_t>(K_ELEMS)) ? static_cast<int32_t>(j * 4U) : oobB);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Copy(prodRaw[rawSlotAl], zero64F, 64ULL, 1U, CopyRepeatParams{1, 1, 8, 0});
        const int32_t kStepB = static_cast<int32_t>(K_ELEMS * 4);
        for (uint32_t r = 1U; r < static_cast<uint32_t>(chBlock); r <<= 1U) {
            const uint32_t take = (static_cast<uint32_t>(chBlock) - r < r) ? (static_cast<uint32_t>(chBlock) - r) : r;
            AddsI32Normal(idxI[r * kAl], idxI, static_cast<int32_t>(r) * kStepB, take * kAl);
            PipeBarrier<PIPE_V>();
        }
        // 恢复所有行尾部 [K_ELEMS..kAl-1] 的 OOB 零索引（使用高址安全标量/向量覆写，尾段长度 <=63 floats）
        const uint32_t padTail = kAl - static_cast<uint32_t>(K_ELEMS);
        if (padTail > 0U) {
            const uint32_t tailBlkStart = (static_cast<uint32_t>(K_ELEMS) & ~63U);
            const uint32_t bitStart = static_cast<uint32_t>(K_ELEMS) - tailBlkStart;
            uint64_t tMask[2] = {~((1ULL << bitStart) - 1ULL), 0ULL};
            Duplicate(idxI[tailBlkStart], oobB, tMask, static_cast<uint8_t>(chBlock), 1U,
                      static_cast<uint8_t>(kAl >> 3));
            ResetMask();
            PipeBarrier<PIPE_V>();
        }
    }
    int32_t prevCg = -1;
    uint8_t curWSlot = 0U;
    for (uint64_t t = tBeg; t < tEnd; ++t) {
        const uint32_t s = static_cast<uint32_t>((t - tBeg) & 1ULL);
        const uint32_t ns = s ^ 1U;
        const int32_t cg = static_cast<int32_t>(t / static_cast<uint64_t>(N));
        const int32_t n = static_cast<int32_t>(t % static_cast<uint64_t>(N));
        const int32_t c0 = cg * chBlock;
        const uint32_t cnt = static_cast<uint32_t>((c0 + chBlock <= C) ? chBlock : (C - c0));
        const bool hasNext = (t + 1ULL < tEnd);
        const int32_t ncg = hasNext ? static_cast<int32_t>((t + 1ULL) / static_cast<uint64_t>(N)) : cg;
        const bool nextCgDiff = hasNext && (ncg != cg);
        if (hasNext) {
            const int32_t nn = static_cast<int32_t>((t + 1ULL) % static_cast<uint64_t>(N));
            const int32_t nc0 = ncg * chBlock;
            const uint32_t ncnt = static_cast<uint32_t>((nc0 + chBlock <= C) ? chBlock : (C - nc0));
            DW_WAIT_EV2(HardEvent::V_MTE2, ns != 0U, EVENT_ID0, EVENT_ID1);
            if (use1DBurst) {
                DataCopyPad(ns ? xRaw1 : xRaw0,
                            xGm[(static_cast<uint64_t>(nn) * static_cast<uint64_t>(C) + static_cast<uint64_t>(nc0)) *
                                static_cast<uint64_t>(K_ELEMS)],
                            DataCopyExtParams{1U, ncnt * kBytes, 0U, 0U, 0U},
                            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
            } else {
                DataCopyPad(ns ? xRaw1 : xRaw0,
                            xGm[(static_cast<uint64_t>(nn) * static_cast<uint64_t>(C) + static_cast<uint64_t>(nc0)) *
                                static_cast<uint64_t>(K_ELEMS)],
                            DataCopyExtParams{static_cast<uint16_t>(ncnt), kBytes, 0U, dstGapBlks, 0U},
                            DataCopyPadExtParams<T>{rightPad != 0U, 0U, rightPad, static_cast<T>(0)});
            }
            DW_SET_EV2(HardEvent::MTE2_V, ns != 0U, EVENT_ID0, EVENT_ID1);
            if (nextCgDiff) {
                const uint8_t nw = curWSlot ^ 1U;
                DW_WAIT_EV2(HardEvent::V_MTE2, nw != 0U, EVENT_ID2, EVENT_ID3);
                if (use1DBurst) {
                    DataCopyPad(nw ? wRaw1 : wRaw0, wGm[static_cast<uint64_t>(nc0) * static_cast<uint64_t>(K_ELEMS)],
                                DataCopyExtParams{1U, ncnt * kBytes, 0U, 0U, 0U},
                                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
                } else {
                    DataCopyPad(nw ? wRaw1 : wRaw0, wGm[static_cast<uint64_t>(nc0) * static_cast<uint64_t>(K_ELEMS)],
                                DataCopyExtParams{static_cast<uint16_t>(ncnt), kBytes, 0U, dstGapBlks, 0U},
                                DataCopyPadExtParams<T>{rightPad != 0U, 0U, rightPad, static_cast<T>(0)});
                }
                if (d.hasBias) {
                    const uint8_t bPad = static_cast<uint8_t>((8U - (ncnt & 7U)) & 7U);
                    DataCopyPad(nw ? bUb1 : bUb0, bGm[nc0], DataCopyExtParams{1U, ncnt * 4U, 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
                }
                DW_SET_EV2(HardEvent::MTE2_V, nw != 0U, EVENT_ID2, EVENT_ID3);
            }
        }
        auto wCur = curWSlot ? wRaw1 : wRaw0;
        auto bUbCur = curWSlot ? bUb1 : bUb0;
        const uint32_t rawCntE = cnt * static_cast<uint32_t>(K_ELEMS);
        if (cg != prevCg) {
            DW_WAIT_EV2(HardEvent::MTE2_V, curWSlot != 0U, EVENT_ID2, EVENT_ID3);
            if constexpr (sizeof(T) == 2) {
                Cast(wF, wCur, RoundMode::CAST_NONE, use1DBurst ? rawCntE : (cnt * kAl));
                PipeBarrier<PIPE_V>();
            }
            prevCg = cg;
        }
        auto xCur = s ? xRaw1 : xRaw0;
        DW_WAIT_EV2(HardEvent::MTE2_V, s != 0U, EVENT_ID0, EVENT_ID1);
        if (use1DBurst) {
            if constexpr (sizeof(T) == 2) {
                Cast(prodRaw, xCur, RoundMode::CAST_NONE, rawCntE);
                PipeBarrier<PIPE_V>();
                DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
                // Level-0 NORMAL 模式乘法：规避 CANN 9.0.0 mssanitizer 在 COUNT 模式非 64 倍数长度上的误展开越界报错
                MulF32Normal(prodRaw, prodRaw, wF, rawCntE);
                PipeBarrier<PIPE_V>();
            } else {
                MulF32Normal(prodRaw, xCur, wCur, rawCntE);
                PipeBarrier<PIPE_V>();
                DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            }
            Gather(prod, prodRaw, odIdx, 0U, cnt * kAl);
            PipeBarrier<PIPE_V>();
        } else if constexpr (sizeof(T) == 2) {
            Cast(prod, xCur, RoundMode::CAST_NONE, cnt * kAl);
            PipeBarrier<PIPE_V>();
            DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            Mul(prod, prod, wF, cnt * kAl);
            PipeBarrier<PIPE_V>();
        } else {
            Mul(prod, xCur, wCur, cnt * kAl);
            PipeBarrier<PIPE_V>();
            DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
        }
        if (chunks64 > 1U) {
            const uint8_t rStr = static_cast<uint8_t>(rowBlkStride);
            for (uint32_t halfCnt = chunks64; halfCnt > 1U;) {
                const uint32_t rem = halfCnt >> 1;
                const uint32_t odd = halfCnt & 1U;
                for (uint32_t ci = 0U; ci < rem; ++ci) {
                    Add(prod[ci * 64U], prod[ci * 64U], prod[(ci + rem) * 64U], uint64_t(64), static_cast<uint8_t>(cnt),
                        BinaryRepeatParams{1, 1, 1, rStr, rStr, rStr});
                }
                if (odd) {
                    PipeBarrier<PIPE_V>();
                    Add(prod[0], prod[0], prod[(halfCnt - 1U) * 64U], uint64_t(64), static_cast<uint8_t>(cnt),
                        BinaryRepeatParams{1, 1, 1, rStr, rStr, rStr});
                }
                PipeBarrier<PIPE_V>();
                halfCnt = rem;
            }
        }
        auto sumCur = s ? sum1 : sum0;
        DW_WAIT_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
        WholeReduceSum<float>(sumCur, prod, static_cast<int32_t>(chunks64 == 1U ? K_ELEMS : 64),
                              static_cast<int32_t>(cnt), 1, 1, static_cast<int32_t>(rowBlkStride));
        ResetMask();
        PipeBarrier<PIPE_V>();
        if (d.hasBias) {
            Add(sumCur, sumCur, bUbCur, cnt);
            PipeBarrier<PIPE_V>();
        }
        // WAR 保护：本 cg 的 Mul 与 bias Add 均读完 wCur/bUbCur 后再释放槽位供后续 MTE2 预取
        if (nextCgDiff) {
            DW_SET_EV2(HardEvent::V_MTE2, curWSlot != 0U, EVENT_ID2, EVENT_ID3);
            curWSlot ^= 1U;
        }
        if constexpr (sizeof(T) == 2) {
            auto outHCur = s ? outH1 : outH0;
            Cast(outHCur, sumCur, RoundMode::CAST_RINT, cnt);
            DW_SET_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DataCopyPad(yGm[static_cast<uint64_t>(n) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)], outHCur,
                        DataCopyExtParams{1U, cnt * 2U, 0U, 0U, 0U});
        } else {
            DW_SET_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DataCopyPad(yGm[static_cast<uint64_t>(n) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)], sumCur,
                        DataCopyExtParams{1U, cnt * 4U, 0U, 0U, 0U});
        }
        DW_SET_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    DW_WAIT_EV2(HardEvent::V_MTE2, (curWSlot ^ 1U) != 0U, EVENT_ID2, EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

// Zero-TPipe 40-core cross-batch single-burst 1x1 s1 p0 kernel (C<=256, perCore<=4096 elems -> crushes E01/E02/E03!)
template <typename T>
__aicore__ __attribute__((noinline)) void RunPwFastV3Lean(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                          const DepthwiseConv2DTilingData* data)
{
    InitSocState();
    const DepthwiseConv2DTilingData d = *data;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalPlanes = static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.c);
    const uint64_t pBeg = (static_cast<uint64_t>(bid) * totalPlanes) / static_cast<uint64_t>(bnum);
    const uint64_t pEnd = (static_cast<uint64_t>(bid + 1U) * totalPlanes) / static_cast<uint64_t>(bnum);
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t BLOCK = 32U / static_cast<uint32_t>(sizeof(T));
    const uint32_t plane = static_cast<uint32_t>(d.h * d.w);
    const uint32_t cnt = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t elems = cnt * plane;
    const uint32_t elemsAl = ((elems + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint8_t xPad = static_cast<uint8_t>(elemsAl - elems);
    const uint32_t chTotalU32 = static_cast<uint32_t>(d.c);
    const uint32_t cStart = static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotalU32));
    const bool localWb = (cStart + cnt <= chTotalU32);
    const bool twoSliceWb = (!localWb) && (chTotalU32 > 256U);
    const uint32_t seg1 = twoSliceWb ? (chTotalU32 - cStart) : 0U;
    const uint32_t seg2 = twoSliceWb ? (cnt - seg1) : 0U;
    const uint32_t seg1Al = twoSliceWb ? (((seg1 + BLOCK - 1U) / BLOCK) * BLOCK) : 0U;
    const uint32_t seg1B8 = twoSliceWb ? (((seg1 + 7U) / 8U) * 8U) : 0U;
    const uint32_t seg2Al = twoSliceWb ? (((seg2 + BLOCK - 1U) / BLOCK) * BLOCK) : 0U;
    const uint32_t seg2B8 = twoSliceWb ? (((seg2 + 7U) / 8U) * 8U) : 0U;
    const uint32_t wbBase = localWb ? cStart : 0U;
    const uint32_t wbCnt = localWb ? cnt : chTotalU32;
    const uint32_t c8 = twoSliceWb ? (seg1B8 + seg2B8) : (((wbCnt + 7U) / 8U) * 8U);
    const uint32_t wAl = ((wbCnt + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint8_t wPad = static_cast<uint8_t>(wAl - wbCnt);
    const uint8_t bPad = static_cast<uint8_t>(c8 - wbCnt);
    const uint8_t blkPerCh = static_cast<uint8_t>(plane / 8U);
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xUb = ub.Alloc<T, 4096U>();
    auto wUb = ub.Alloc<T, 288U>();
    auto wBrc = ub.Alloc<float, 2304U>();
    auto bUb = ub.Alloc<float, 288U>();
    auto bBrc = ub.Alloc<float, 2304U>();
    LocalTensor<float> xF, wF;
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        xF = ub.Alloc<float, 4096U>();
        outUb = ub.Alloc<half, 4096U>();
        wF = ub.Alloc<float, 288U>();
    } else {
        xF = xUb;
        wF = wUb;
        outUb = xUb;
    }
    const uint64_t xOffElems = pBeg * static_cast<uint64_t>(plane);
    const bool xCanCopy = (xPad == 0U) && ((xOffElems % static_cast<uint64_t>(BLOCK)) == 0ULL);
    if (xCanCopy) {
        DataCopy(xUb, xGm[xOffElems], elems);
    } else {
        DataCopyPad(xUb, xGm[xOffElems], DataCopyExtParams{1U, elems * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{xPad != 0U, 0U, xPad, static_cast<T>(0)});
    }
    if (twoSliceWb) {
        const uint8_t wp1 = static_cast<uint8_t>(seg1Al - seg1);
        const uint8_t wp2 = static_cast<uint8_t>(seg2Al - seg2);
        DataCopyPad(wUb, wGm[cStart], DataCopyExtParams{1U, seg1 * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{wp1 != 0U, 0U, wp1, static_cast<T>(0)});
        DataCopyPad(wUb[seg1Al], wGm[0], DataCopyExtParams{1U, seg2 * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{wp2 != 0U, 0U, wp2, static_cast<T>(0)});
        if (d.hasBias) {
            const uint8_t bp1 = static_cast<uint8_t>(seg1B8 - seg1);
            const uint8_t bp2 = static_cast<uint8_t>(seg2B8 - seg2);
            DataCopyPad(bUb, bGm[cStart], DataCopyExtParams{1U, seg1 * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{bp1 != 0U, 0U, bp1, 0.0f});
            DataCopyPad(bUb[seg1B8], bGm[0], DataCopyExtParams{1U, seg2 * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{bp2 != 0U, 0U, bp2, 0.0f});
        }
    } else {
        if (wPad == 0U && ((wbBase % BLOCK) == 0U)) {
            DataCopy(wUb, wGm[wbBase], wbCnt);
        } else {
            DataCopyPad(wUb, wGm[wbBase], DataCopyExtParams{1U, wbCnt * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{wPad != 0U, 0U, wPad, static_cast<T>(0)});
        }
        if (d.hasBias) {
            if (bPad == 0U && ((wbBase & 7U) == 0U)) {
                DataCopy(bUb, bGm[wbBase], wbCnt);
            } else {
                DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
            }
        }
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    if (twoSliceWb) {
        if constexpr (sizeof(T) == 2) {
            Cast(xF, xUb, RoundMode::CAST_NONE, elemsAl);
            Cast(wF, wUb, RoundMode::CAST_NONE, seg1Al + seg2Al);
            PipeBarrier<PIPE_V>();
        }
        Brcb(wBrc, wF, static_cast<uint8_t>(seg1B8 / 8U), BrcbRepeatParams{1, 8});
        Brcb(wBrc[seg1B8 * 8U], wF[seg1Al], static_cast<uint8_t>(seg2B8 / 8U), BrcbRepeatParams{1, 8});
        if (d.hasBias) {
            Brcb(bBrc, bUb, static_cast<uint8_t>(c8 / 8U), BrcbRepeatParams{1, 8});
        }
        PipeBarrier<PIPE_V>();
        const uint32_t baseOff2 = seg1 * plane;
        for (uint32_t col = 0U; col < plane; col += 64U) {
            const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
            Mul(xF[col], xF[col], wBrc, static_cast<uint64_t>(curM), static_cast<uint8_t>(seg1),
                BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
            Mul(xF[baseOff2 + col], xF[baseOff2 + col], wBrc[seg1B8 * 8U], static_cast<uint64_t>(curM),
                static_cast<uint8_t>(seg2), BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
        }
        PipeBarrier<PIPE_V>();
        if (d.hasBias) {
            for (uint32_t col = 0U; col < plane; col += 64U) {
                const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                Add(xF[col], xF[col], bBrc, static_cast<uint64_t>(curM), static_cast<uint8_t>(seg1),
                    BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
                Add(xF[baseOff2 + col], xF[baseOff2 + col], bBrc[seg1B8 * 8U], static_cast<uint64_t>(curM),
                    static_cast<uint8_t>(seg2), BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
            }
            PipeBarrier<PIPE_V>();
        }
    } else {
        bool fusedHalfBias = false;
        if constexpr (sizeof(T) == 2) {
            if (localWb && d.hasBias && ((plane & 15U) == 0U)) {
                auto wBrcH = wBrc.ReinterpretCast<half>();
                const uint8_t blkPerChH = static_cast<uint8_t>(plane / 16U);
                Brcb(wBrcH, wUb, static_cast<uint8_t>(wAl / 8U), BrcbRepeatParams{1, 8});
                Brcb(bBrc, bUb, static_cast<uint8_t>(c8 / 8U), BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < plane; col += 64U) {
                    const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                    Copy(xF[col], bBrc, static_cast<uint64_t>(curM), static_cast<uint8_t>(cnt),
                         CopyRepeatParams{1, 0, blkPerCh, 1});
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < plane; col += 64U) {
                    const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                    MulAddDst<float, half>(xF[col], xUb[col], wBrcH, static_cast<uint64_t>(curM),
                                           static_cast<uint8_t>(cnt),
                                           BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerChH, 1});
                }
                PipeBarrier<PIPE_V>();
                fusedHalfBias = true;
            }
        }
        if (!fusedHalfBias) {
            if constexpr (sizeof(T) == 2) {
                Cast(xF, xUb, RoundMode::CAST_NONE, elemsAl);
                Cast(wF, wUb, RoundMode::CAST_NONE, c8);
                PipeBarrier<PIPE_V>();
            }
            Brcb(wBrc, wF, static_cast<uint8_t>(c8 / 8U), BrcbRepeatParams{1, 8});
            if (d.hasBias) {
                Brcb(bBrc, bUb, static_cast<uint8_t>(c8 / 8U), BrcbRepeatParams{1, 8});
            }
            PipeBarrier<PIPE_V>();
            if (localWb) {
                for (uint32_t col = 0U; col < plane; col += 64U) {
                    const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                    Mul(xF[col], xF[col], wBrc, static_cast<uint64_t>(curM), static_cast<uint8_t>(cnt),
                        BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
                }
                PipeBarrier<PIPE_V>();
                if (d.hasBias) {
                    for (uint32_t col = 0U; col < plane; col += 64U) {
                        const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                        Add(xF[col], xF[col], bBrc, static_cast<uint64_t>(curM), static_cast<uint8_t>(cnt),
                            BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
                uint32_t done = 0U, cCur = cStart;
                while (done < cnt) {
                    uint32_t seg = cnt - done;
                    if (seg > chTotalU32 - cCur)
                        seg = chTotalU32 - cCur;
                    const uint32_t baseOff = done * plane;
                    for (uint32_t col = 0U; col < plane; col += 64U) {
                        const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                        Mul(xF[baseOff + col], xF[baseOff + col], wBrc[cCur * 8U], static_cast<uint64_t>(curM),
                            static_cast<uint8_t>(seg), BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
                    }
                    done += seg;
                    cCur = 0U;
                }
                PipeBarrier<PIPE_V>();
                if (d.hasBias) {
                    done = 0U;
                    cCur = cStart;
                    while (done < cnt) {
                        uint32_t seg = cnt - done;
                        if (seg > chTotalU32 - cCur)
                            seg = chTotalU32 - cCur;
                        const uint32_t baseOff = done * plane;
                        for (uint32_t col = 0U; col < plane; col += 64U) {
                            const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                            Add(xF[baseOff + col], xF[baseOff + col], bBrc[cCur * 8U], static_cast<uint64_t>(curM),
                                static_cast<uint8_t>(seg), BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
                        }
                        done += seg;
                        cCur = 0U;
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        } // end if (!fusedHalfBias)
    }
    ResetMask();
    if constexpr (sizeof(T) == 2) {
        Cast(outUb, xF, RoundMode::CAST_RINT, elemsAl);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (xCanCopy) {
        DataCopy(yGm[xOffElems], outUb, elems);
    } else {
        DataCopyPad(yGm[xOffElems], outUb, DataCopyExtParams{1U, elems * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U});
    }
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunPwFastV3(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                      const DepthwiseConv2DTilingData* data)
{
    const DepthwiseConv2DTilingData d = *data;
    const uint64_t bid = GetBlockIdx();
    const uint64_t bnum = GetBlockNum();
    const uint64_t totalPlanes = static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.c);
    const uint64_t pBeg = (bid * totalPlanes) / bnum;
    const uint64_t pEnd = ((bid + 1ULL) * totalPlanes) / bnum;
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t BLOCK = 32U / static_cast<uint32_t>(sizeof(T));
    const uint32_t plane = static_cast<uint32_t>(d.h * d.w);
    const uint32_t maxChunkP = static_cast<uint32_t>(d.layoutHeight);
    const uint32_t maxElems = ((maxChunkP * plane + 15U) / 16U) * 16U;
    const uint32_t maxC8 = ((maxChunkP + 7U) / 8U) * 8U;
    const uint32_t maxWAl = ((maxChunkP + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint8_t blkPerCh = static_cast<uint8_t>(plane / 8U);
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // Zero-TPipe 1x1 连续多平面核（消除 TPipe 启动税，32B 对齐静态 UB 分配）
    InitSocState();
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xUb = ub.Alloc<T>(maxElems + 32U);
    auto wUb = ub.Alloc<T>(maxWAl + 32U);
    auto wBrc = ub.Alloc<float>(maxC8 * 8U + 16U);
    LocalTensor<float> xF, wF, bUb, bBrc;
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        xF = ub.Alloc<float>(maxElems + 16U);
        outUb = ub.Alloc<T>(maxElems + 32U);
        wF = ub.Alloc<float>(maxC8 + 16U);
    } else {
        xF = xUb;
        wF = wUb;
        outUb = xUb;
    }
    if (d.hasBias) {
        bUb = ub.Alloc<float>(maxC8 + 16U);
        bBrc = ub.Alloc<float>(maxC8 * 8U + 16U);
    }
    const uint64_t chTotal = static_cast<uint64_t>(d.c);
    uint64_t pCur = pBeg;
    while (pCur < pEnd) {
        const uint64_t c0 = pCur % chTotal;
        uint64_t rem = pEnd - pCur;
        const uint64_t toChEnd = chTotal - c0;
        if (rem > toChEnd)
            rem = toChEnd;
        if (rem > static_cast<uint64_t>(maxChunkP))
            rem = static_cast<uint64_t>(maxChunkP);
        const uint32_t cnt = static_cast<uint32_t>(rem);
        const uint32_t elems = cnt * plane;
        const uint32_t elemsAl = ((elems + BLOCK - 1U) / BLOCK) * BLOCK;
        const uint8_t xPad = static_cast<uint8_t>(elemsAl - elems);
        const uint32_t c8 = ((cnt + 7U) / 8U) * 8U;
        const uint32_t wAl = ((cnt + BLOCK - 1U) / BLOCK) * BLOCK;
        const uint8_t wPad = static_cast<uint8_t>(wAl - cnt);
        const uint8_t bPad = static_cast<uint8_t>(c8 - cnt);
        const uint64_t xOffElems = pCur * static_cast<uint64_t>(plane);
        const bool xCanCopy = (xPad == 0U) && ((xOffElems % static_cast<uint64_t>(BLOCK)) == 0ULL) &&
                              ((elems * static_cast<uint32_t>(sizeof(T))) / 32U <= DwLimit::kMaxUnsigned16);
        if (xCanCopy) {
            DataCopy(xUb, xGm[xOffElems], elems);
        } else {
            DataCopyPad(xUb, xGm[xOffElems],
                        DataCopyExtParams{1U, elems * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{xPad != 0U, 0U, xPad, static_cast<T>(0)});
        }
        if (wPad == 0U && ((c0 % static_cast<uint64_t>(BLOCK)) == 0ULL)) {
            DataCopy(wUb, wGm[c0], cnt);
        } else {
            DataCopyPad(wUb, wGm[c0], DataCopyExtParams{1U, cnt * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{wPad != 0U, 0U, wPad, static_cast<T>(0)});
        }
        if (d.hasBias) {
            if (bPad == 0U && ((c0 & 7ULL) == 0ULL)) {
                DataCopy(bUb, bGm[c0], cnt);
            } else {
                DataCopyPad(bUb, bGm[c0], DataCopyExtParams{1U, cnt * 4U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
            }
        }
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if constexpr (sizeof(T) == 2) {
            Cast(xF, xUb, RoundMode::CAST_NONE, elemsAl);
            Cast(wF, wUb, RoundMode::CAST_NONE, c8);
            PipeBarrier<PIPE_V>();
        }
        Brcb(wBrc, wF, static_cast<uint8_t>(c8 / 8U), BrcbRepeatParams{1, 8});
        if (d.hasBias) {
            Brcb(bBrc, bUb, static_cast<uint8_t>(c8 / 8U), BrcbRepeatParams{1, 8});
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0U; col < plane; col += 64U) {
            const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
            Mul(xF[col], xF[col], wBrc, static_cast<uint64_t>(curM), static_cast<uint8_t>(cnt),
                BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
        }
        PipeBarrier<PIPE_V>();
        if (d.hasBias) {
            for (uint32_t col = 0U; col < plane; col += 64U) {
                const uint32_t curM = (plane - col > 64U) ? 64U : (plane - col);
                Add(xF[col], xF[col], bBrc, static_cast<uint64_t>(curM), static_cast<uint8_t>(cnt),
                    BinaryRepeatParams{1, 1, 0, blkPerCh, blkPerCh, 1});
            }
            PipeBarrier<PIPE_V>();
        }
        ResetMask();
        if constexpr (sizeof(T) == 2) {
            Cast(outUb, xF, RoundMode::CAST_RINT, elemsAl);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if (xCanCopy) {
            DataCopy(yGm[xOffElems], outUb, elems);
        } else {
            DataCopyPad(yGm[xOffElems], outUb,
                        DataCopyExtParams{1U, elems * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U});
        }
        pCur += static_cast<uint64_t>(cnt);
        if (pCur < pEnd) {
            if constexpr (sizeof(T) == 4) {
                SetFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(0);
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
            } else {
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }
        }
    }
}

// Zero-TPipe mini 1x1 s1 p0 kernel (layoutMode=12):
//   layoutWidth==1: C==1, N*H*W<=32768（首块 x 与 w0/b0 并发 MTE2 加载，消除串行 RTT）
template <typename T>
__aicore__ inline void RunPwZeroTPipeMini(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                          const DepthwiseConv2DTilingData* data)
{
    const DepthwiseConv2DTilingData d = *data;
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    InitSocState();
    constexpr uint32_t BLOCK = 32U / EB;
    const uint64_t total = (d.layoutWidth == 0)
                               ? static_cast<uint64_t>(d.c)
                               : (static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.h) * static_cast<uint64_t>(d.w));
    uint64_t eBeg = 0ULL;
    uint64_t eEnd = total;
    if (bnum > 1U) {
        const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
        const uint64_t nBlk = (total + 15ULL) / 16ULL;
        const uint64_t blkBeg = (static_cast<uint64_t>(bid) * nBlk) / static_cast<uint64_t>(bnum);
        const uint64_t blkEnd = (static_cast<uint64_t>(bid + 1U) * nBlk) / static_cast<uint64_t>(bnum);
        eBeg = blkBeg * 16ULL;
        eEnd = blkEnd * 16ULL;
        if (eEnd > total)
            eEnd = total;
        if (eBeg >= eEnd)
            return;
    }
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xUb = ub.Alloc<T, 4096U>();
    LocalTensor<float> xF;
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        xF = ub.Alloc<float, 4096U>();
        outUb = ub.Alloc<half, 4096U>();
    } else {
        xF = xUb;
        outUb = xUb;
    }
    if (d.layoutWidth == 0) {
        auto wUb = ub.Alloc<T, 4096U>();
        LocalTensor<float> wF;
        if constexpr (sizeof(T) == 2)
            wF = ub.Alloc<float, 4096U>();
        else
            wF = wUb;
        LocalTensor<float> bUb;
        if (d.hasBias)
            bUb = ub.Alloc<float, 4096U>();
        const uint32_t cnt = static_cast<uint32_t>(eEnd - eBeg);
        const uint32_t xAl = ((cnt + BLOCK - 1U) / BLOCK) * BLOCK;
        const uint8_t xPad = static_cast<uint8_t>(xAl - cnt);
        DataCopyPad(xUb, xGm[eBeg], DataCopyExtParams{1U, cnt * EB, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{xPad != 0U, 0U, xPad, static_cast<T>(0)});
        DataCopyPad(wUb, wGm[eBeg], DataCopyExtParams{1U, cnt * EB, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{xPad != 0U, 0U, xPad, static_cast<T>(0)});
        if (d.hasBias) {
            const uint32_t bAl = ((cnt + 7U) / 8U) * 8U;
            const uint8_t bPad = static_cast<uint8_t>(bAl - cnt);
            DataCopyPad(bUb, bGm[eBeg], DataCopyExtParams{1U, cnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
        }
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if constexpr (sizeof(T) == 2) {
            Cast(xF, xUb, RoundMode::CAST_NONE, cnt);
            Cast(wF, wUb, RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();
        }
        MulF32Normal(xF, xF, wF, cnt);
        PipeBarrier<PIPE_V>();
        if (d.hasBias) {
            AddF32Normal(xF, xF, bUb, cnt);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (sizeof(T) == 2) {
            Cast(outUb, xF, RoundMode::CAST_RINT, cnt);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopyPad(yGm[eBeg], outUb, DataCopyExtParams{1U, cnt * EB, 0U, 0U, 0U});
    } else {
        // 纯 PIPE_V 广播（0 次 MTE2_S / 0 次 Scalar GetValue 停顿），首块 x 与 w0/b0 并发 MTE2 预载
        auto wUb = ub.Alloc<T, BLOCK>();
        LocalTensor<float> wF;
        if constexpr (sizeof(T) == 2)
            wF = ub.Alloc<float, 8U>();
        else
            wF = wUb;
        auto wPat = ub.Alloc<float, 64U>();
        LocalTensor<float> bUb, bPat;
        if (d.hasBias) {
            bUb = ub.Alloc<float, 8U>();
            bPat = ub.Alloc<float, 64U>();
        }
        DataCopyPad(wUb, wGm, DataCopyExtParams{1U, EB, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
        if (d.hasBias) {
            DataCopyPad(bUb, bGm, DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        const uint64_t myElems = eEnd - eBeg;
        const uint32_t cnt0 = static_cast<uint32_t>((myElems > 4096ULL) ? 4096ULL : myElems);
        const uint32_t xAl0 = ((cnt0 + BLOCK - 1U) / BLOCK) * BLOCK;
        const uint8_t xPad0 = static_cast<uint8_t>(xAl0 - cnt0);
        DataCopyPad(xUb, xGm[eBeg], DataCopyExtParams{1U, cnt0 * EB, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{xPad0 != 0U, 0U, xPad0, static_cast<T>(0)});
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if (myElems <= 8ULL) {
            if constexpr (sizeof(T) == 2) {
                Cast(wF, wUb, RoundMode::CAST_NONE, 1U);
                Cast(xF, xUb, RoundMode::CAST_NONE, cnt0);
                PipeBarrier<PIPE_V>();
            }
            if (cnt0 == 1U) {
                Mul(xF, xF, wF, 1U);
                PipeBarrier<PIPE_V>();
                if (d.hasBias) {
                    Add(xF, xF, bUb, 1U);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                Brcb(wPat, wF, 1U, BrcbRepeatParams{1, 8});
                if (d.hasBias)
                    Brcb(bPat, bUb, 1U, BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                Mul(xF, xF, wPat, cnt0);
                PipeBarrier<PIPE_V>();
                if (d.hasBias) {
                    Add(xF, xF, bPat, cnt0);
                    PipeBarrier<PIPE_V>();
                }
            }
            if constexpr (sizeof(T) == 2) {
                Cast(outUb, xF, RoundMode::CAST_RINT, cnt0);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[eBeg], outUb, DataCopyExtParams{1U, cnt0 * EB, 0U, 0U, 0U});
            return;
        }
        if constexpr (sizeof(T) == 2) {
            Cast(wF, wUb, RoundMode::CAST_NONE, 1U);
            PipeBarrier<PIPE_V>();
        }
        Brcb(wPat, wF, 1U, BrcbRepeatParams{1, 8});
        if (d.hasBias)
            Brcb(bPat, bUb, 1U, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Copy(wPat[8], wPat, 8ULL, 7U, CopyRepeatParams{1, 1, 1, 0});
        if (d.hasBias)
            Copy(bPat[8], bPat, 8ULL, 7U, CopyRepeatParams{1, 1, 1, 0});
        ResetMask();
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams patRp{1, 1, 1, 8, 8, 0};
        for (uint64_t cur = eBeg; cur < eEnd; cur += 4096ULL) {
            const uint32_t cnt = static_cast<uint32_t>((eEnd - cur > 4096ULL) ? 4096ULL : (eEnd - cur));
            if (cur > eBeg) {
                const uint32_t xAl = ((cnt + BLOCK - 1U) / BLOCK) * BLOCK;
                const uint8_t xPad = static_cast<uint8_t>(xAl - cnt);
                WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopyPad(xUb, xGm[cur], DataCopyExtParams{1U, cnt * EB, 0U, 0U, 0U},
                            DataCopyPadExtParams<T>{xPad != 0U, 0U, xPad, static_cast<T>(0)});
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
            }
            if constexpr (sizeof(T) == 2) {
                Cast(xF, xUb, RoundMode::CAST_NONE, cnt);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t reps = cnt >> 6;
            const uint32_t tail = cnt & 63U;
            if (reps > 0U)
                Mul(xF, xF, wPat, 64ULL, static_cast<uint8_t>(reps), patRp);
            if (tail > 0U) {
                Mul(xF[reps << 6], xF[reps << 6], wPat, static_cast<uint64_t>(tail), 1U, patRp);
                ResetMask();
            }
            PipeBarrier<PIPE_V>();
            if (d.hasBias) {
                if (reps > 0U)
                    Add(xF, xF, bPat, 64ULL, static_cast<uint8_t>(reps), patRp);
                if (tail > 0U) {
                    Add(xF[reps << 6], xF[reps << 6], bPat, static_cast<uint64_t>(tail), 1U, patRp);
                    ResetMask();
                }
                PipeBarrier<PIPE_V>();
            }
            if constexpr (sizeof(T) == 2) {
                Cast(outUb, xF, RoundMode::CAST_RINT, cnt);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[cur], outUb, DataCopyExtParams{1U, cnt * EB, 0U, 0U, 0U});
            if (cur + 4096ULL < eEnd)
                SetFlag<HardEvent::MTE3_V>(0);
        }
    }
}

// Zero-TPipe 双缓冲任意平面 1x1 s1 p0 流式核（layoutMode=13，零 GM dcci 版）：
// 适用条件：kh=kw=1, s=1, p=0, plane>=256（大平面 >2040 或非 8 对齐平面）。
// 核心数据流：入口单次 DataCopyPad 批量预载权重/偏置至 UB（0 次 GlobalTensor::GetValue dcci 刷洗）；
// UB 占用：FP16 <= 72 KiB，FP32 <= 96 KiB（Host 门控 ub >= 112 KiB）。
// 非有限值处理：逐元素 FP32 Muls/Adds 天然 IEEE-754 精确，尾块按实际 cnt 计算并按实际字节 DataCopyPad 写回。
template <typename T>
__aicore__ static inline void IssuePwStreamLoad(const GlobalTensor<T>& xGm, const LocalTensor<T>& xUb, uint64_t ti,
                                                uint32_t slot, uint64_t plane, uint64_t tileE, uint64_t tilesPerPlane,
                                                event_t evVM2Slot, event_t evM2VSlot)
{
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    constexpr uint32_t TILE_CAP = 4096U;
    const uint64_t pIdx = ti / tilesPerPlane;
    const uint64_t tIdx = ti - pIdx * tilesPerPlane;
    const uint64_t offInPlane = tIdx * tileE;
    const uint32_t cnt = static_cast<uint32_t>((plane - offInPlane > tileE) ? tileE : (plane - offInPlane));
    const uint64_t gmOff = pIdx * plane + offInPlane;
    const uint32_t cntAl = ((cnt + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint8_t rPad = static_cast<uint8_t>(cntAl - cnt);
    auto dst = xUb[slot * TILE_CAP];
    // WAR 保护：等待上一轮 Vector 读完 xUb[slot] 再启动 MTE2 覆盖
    WaitFlag<HardEvent::V_MTE2>(evVM2Slot);
    if (rPad == 0U && ((gmOff % static_cast<uint64_t>(BLOCK)) == 0ULL)) {
        DataCopy(dst, xGm[gmOff], cnt);
    } else {
        DataCopyPad(dst, xGm[gmOff], DataCopyExtParams{1U, cnt * EB, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{rPad != 0U, 0U, rPad, static_cast<T>(0)});
    }
    // RAW 保护：通知 Vector xUb[slot] 就绪
    SetFlag<HardEvent::MTE2_V>(evM2VSlot);
}

// 双缓冲采样并应用逐通道权重。
// - 适用条件：kh==1, kw==1, stride>=2, pad==0, oh*ow<=2048, ((oh-1)*stride+1)*w <= (FP16?8192:4096),
// - 核心数据流：首行预建 1D Gather 字节偏移表（ow%8==0 时用向量 Adds 行推演），双缓冲 1D 连续读 +
//   单条 Gather 步长采样 + FP32 缩放加偏置（1-tap IEEE-754 原生精确处理 NaN/Inf）+ 1D 写回。
template <typename T>
__aicore__ __attribute__((noinline)) void RunPwStridedZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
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
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t OH = static_cast<uint32_t>(d.oh);
    const uint32_t OW = static_cast<uint32_t>(d.ow);
    const uint32_t S = static_cast<uint32_t>(d.stride);
    const uint32_t P = static_cast<uint32_t>(d.pad);
    const uint32_t HW = H * W;
    const uint32_t inSpan = (P == 0U) ? (((OH - 1U) * S + 1U) * W) : HW;
    const uint32_t inAl = ((inSpan + BLOCK - 1U) / BLOCK) * BLOCK + ((P > 0U) ? BLOCK : 0U);
    const uint32_t outE = OH * OW;
    const uint32_t outAl = ((outE + 15U) / 16U) * 16U;
    const uint32_t outSlot = ((outE + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t myPlanes = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t pBegC =
        (d.n == 1) ? static_cast<uint32_t>(pBeg) : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal));
    const bool localContig =
        (static_cast<uint64_t>(pBegC) + static_cast<uint64_t>(myPlanes) <= static_cast<uint64_t>(chTotal));
    const uint32_t wbBase = localContig ? pBegC : 0U;
    const uint32_t wbCnt = localContig ? myPlanes : chTotal;
    const uint32_t wUbAl = ((wbCnt + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t bUbAl = d.hasBias ? (((wbCnt + 7U) / 8U) * 8U) : 8U;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    const bool twoSlice = (!localContig) && (myPlanes <= chTotal);
    const uint32_t seg1 = twoSlice ? (chTotal - pBegC) : myPlanes;
    const uint32_t seg2 = twoSlice ? (myPlanes - seg1) : 0U;
    const uint32_t maxBulkInE = (sizeof(T) == 2) ? 16384U : 8192U;
    const uint32_t bulkInE = myPlanes * HW;
    const uint32_t bulkInAl = ((bulkInE + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t bulkOutE = myPlanes * outSlot;
    const uint32_t seg1Al = ((seg1 + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t seg2Al = twoSlice ? (((seg2 + BLOCK - 1U) / BLOCK) * BLOCK) : 0U;
    const uint32_t seg1B8 = ((seg1 + 7U) / 8U) * 8U;
    const uint32_t seg2B8 = twoSlice ? (((seg2 + 7U) / 8U) * 8U) : 0U;
    const uint32_t wBulkAl = seg1Al + seg2Al;
    const uint32_t bBulkAl = seg1B8 + seg2B8;
    const uint64_t bulkUbReq = static_cast<uint64_t>(bulkInAl) * EB + static_cast<uint64_t>(outSlot + 64U) * 4ULL +
                               static_cast<uint64_t>(bulkOutE) * (sizeof(T) == 2 ? 8ULL : 4ULL) +
                               static_cast<uint64_t>(wBulkAl) * (sizeof(T) == 2 ? 6ULL : 4ULL) +
                               static_cast<uint64_t>(bBulkAl) * (d.hasBias ? 68ULL : 36ULL) + DwLimit::kUbReserveBytes;
    const uint64_t ubCap = (d.tileWidth > 0) ? static_cast<uint64_t>(d.tileWidth) : (192ULL * 1024ULL);
    const bool canBulk = (P == 0U) && (localContig || twoSlice) && (myPlanes >= 2U) && (myPlanes <= 64U) &&
                         (bulkInE <= maxBulkInE) && (outE <= 256U) && (bulkOutE <= 4096U) && ((outSlot / 8U) <= 255U) &&
                         (bulkUbReq <= ubCap);
    if (canBulk) {
        const uint8_t bReps1 = static_cast<uint8_t>(seg1B8 / 8U);
        const uint8_t bReps2 = static_cast<uint8_t>(seg2B8 / 8U);
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
        auto xBulk = ub.Alloc<T>(bulkInAl);
        auto sIdx = ub.Alloc<uint32_t>(outSlot + 64U);
        auto xSampBulk = ub.Alloc<T>(bulkOutE);
        LocalTensor<float> xFBulk, wF;
        LocalTensor<T> outBulk;
        if constexpr (sizeof(T) == 2) {
            xFBulk = ub.Alloc<float>(bulkOutE);
            outBulk = ub.Alloc<half>(bulkOutE);
            wF = ub.Alloc<float>(wBulkAl);
        } else {
            xFBulk = xSampBulk;
            outBulk = xSampBulk;
        }
        auto wUb = ub.Alloc<T>(wBulkAl);
        auto bUb = ub.Alloc<float>(bBulkAl);
        auto wBrc = ub.Alloc<float>(bBulkAl * 8U);
        LocalTensor<float> bBrc;
        if (d.hasBias)
            bBrc = ub.Alloc<float>(bBulkAl * 8U);
        const DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0)};
        DataCopyPad(xBulk, xGm[pBeg * static_cast<uint64_t>(HW)], DataCopyExtParams{1U, bulkInE * EB, 0U, 0U, 0U},
                    noPad);
        {
            const uint8_t wPad = static_cast<uint8_t>(seg1Al - seg1);
            DataCopyPad(wUb, wGm[pBegC], DataCopyExtParams{1U, seg1 * EB, 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{wPad != 0U, 0U, wPad, static_cast<T>(0)});
            if (twoSlice) {
                const uint8_t wPad2 = static_cast<uint8_t>(seg2Al - seg2);
                DataCopyPad(wUb[seg1Al], wGm[0], DataCopyExtParams{1U, seg2 * EB, 0U, 0U, 0U},
                            DataCopyPadExtParams<T>{wPad2 != 0U, 0U, wPad2, static_cast<T>(0)});
            }
        }
        if (d.hasBias) {
            const uint8_t bp1 = static_cast<uint8_t>(seg1B8 - seg1);
            DataCopyPad(bUb, bGm[pBegC], DataCopyExtParams{1U, seg1 * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{bp1 != 0U, 0U, bp1, 0.0f});
            if (twoSlice) {
                const uint8_t bp2 = static_cast<uint8_t>(seg2B8 - seg2);
                DataCopyPad(bUb[seg1B8], bGm[0], DataCopyExtParams{1U, seg2 * 4U, 0U, 0U, 0U},
                            DataCopyPadExtParams<float>{bp2 != 0U, 0U, bp2, 0.0f});
            }
        }
        SetFlag<HardEvent::MTE2_V>(0);
        // 与 MTE2 并行建 1 份单平面步长采样偏移表（尾对齐区填 0 保 Gather 全有效读）
        {
            uint32_t a8 = OW & 7U, g8 = 8U;
            while (a8 != 0U) {
                uint32_t tmp = g8 % a8;
                g8 = a8;
                a8 = tmp;
            }
            const uint32_t baseRows = (OH < (8U / g8)) ? OH : (8U / g8);
            for (uint32_t oh = 0U; oh < baseRows; ++oh) {
                const uint32_t rOff = oh * S * W * EB;
                for (uint32_t ow = 0U; ow < OW; ++ow)
                    sIdx.SetValue(oh * OW + ow, rOff + ow * S * EB);
            }
            for (uint32_t k = outE; k < outSlot; ++k)
                sIdx.SetValue(k, 0U);
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
            auto sIdxI = sIdx.template ReinterpretCast<int32_t>();
            const int32_t rowStepB = static_cast<int32_t>(S * W * EB);
            for (uint32_t curRows = baseRows; curRows < OH;) {
                const uint32_t take = (curRows < (OH - curRows)) ? curRows : (OH - curRows);
                AddsI32Normal(sIdxI[curRows * OW], sIdxI[0], static_cast<int32_t>(curRows) * rowStepB, take * OW);
                PipeBarrier<PIPE_V>();
                curRows += take;
            }
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            Gather(xSampBulk[p * outSlot], xBulk, sIdx, p * HW * EB, outSlot);
        }
        if constexpr (sizeof(T) == 2) {
            Cast(wF, wUb, RoundMode::CAST_NONE, wBulkAl);
        } else {
            Brcb(wBrc, wUb, bReps1, BrcbRepeatParams{1, 8});
            if (twoSlice)
                Brcb(wBrc[seg1B8 * 8U], wUb[seg1Al], bReps2, BrcbRepeatParams{1, 8});
        }
        if (d.hasBias) {
            Brcb(bBrc, bUb, static_cast<uint8_t>(bBulkAl / 8U), BrcbRepeatParams{1, 8});
        }
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            Cast(xFBulk, xSampBulk, RoundMode::CAST_NONE, bulkOutE);
            Brcb(wBrc, wF, bReps1, BrcbRepeatParams{1, 8});
            if (twoSlice)
                Brcb(wBrc[seg1B8 * 8U], wF[seg1Al], bReps2, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
        }
        const uint8_t outSlotBlkF32 = static_cast<uint8_t>(outSlot / 8U);
        const BinaryRepeatParams bRep{1, 1, 0, outSlotBlkF32, outSlotBlkF32, 1};
        const uint32_t baseOff2 = seg1 * outSlot;
        for (uint32_t col = 0U; col < outSlot; col += 64U) {
            const uint32_t m = (outSlot - col > 64U) ? 64U : (outSlot - col);
            Mul(xFBulk[col], xFBulk[col], wBrc, static_cast<uint64_t>(m), static_cast<uint8_t>(seg1), bRep);
            if (twoSlice) {
                Mul(xFBulk[baseOff2 + col], xFBulk[baseOff2 + col], wBrc[seg1B8 * 8U], static_cast<uint64_t>(m),
                    static_cast<uint8_t>(seg2), bRep);
            }
        }
        ResetMask();
        if (d.hasBias) {
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0U; col < outSlot; col += 64U) {
                const uint32_t m = (outSlot - col > 64U) ? 64U : (outSlot - col);
                Add(xFBulk[col], xFBulk[col], bBrc, static_cast<uint64_t>(m), static_cast<uint8_t>(seg1), bRep);
                if (twoSlice) {
                    Add(xFBulk[baseOff2 + col], xFBulk[baseOff2 + col], bBrc[seg1B8 * 8U], static_cast<uint64_t>(m),
                        static_cast<uint8_t>(seg2), bRep);
                }
            }
            ResetMask();
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(outBulk, xFBulk, RoundMode::CAST_RINT, bulkOutE);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if (outE == outSlot) {
            DataCopy(yGm[pBeg * static_cast<uint64_t>(outE)], outBulk, myPlanes * outE);
        } else {
            DataCopyPad(yGm[pBeg * static_cast<uint64_t>(outE)], outBulk,
                        DataCopyExtParams{static_cast<uint16_t>(myPlanes), outE * EB, 0U, 0U, 0U});
        }
        return;
    }
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xRaw = ub.Alloc<T>(2U * inAl);
    auto sIdx = ub.Alloc<uint32_t>(outAl + 64U);
    auto xSamp = ub.Alloc<T>(outAl);
    LocalTensor<float> xF;
    if constexpr (sizeof(T) == 2)
        xF = ub.Alloc<float>(outAl);
    auto outUb = ub.Alloc<T>(2U * outAl);
    auto wUb = ub.Alloc<T>(wUbAl);
    auto bUb = ub.Alloc<float>(bUbAl);
    const DataCopyExtParams inExt{1U, inSpan * EB, 0U, 0U, 0U};
    const DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0)};
    const DataCopyExtParams outExt{1U, outE * EB, 0U, 0U, 0U};
    const uint32_t inOff = (P > 0U) ? BLOCK : 0U;
    DataCopyPad(wUb, wGm[wbBase], DataCopyExtParams{1U, wbCnt * EB, 0U, 0U, 0U}, noPad);
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(2);
    DataCopyPad(xRaw[inOff], xGm[pBeg * static_cast<uint64_t>(HW)], inExt, noPad);
    SetFlag<HardEvent::MTE2_V>(0);
    // 预建 1D Gather 偏移表：P==0 走 32B 行组倍增向量构建；P>0 在两槽前导 32B 置零并将越界坐标映射到偏移 0（免高址 Duplicate，含 0*NaN/Inf 精确）
    if (P == 0U) {
        uint32_t a8 = OW & 7U, g8 = 8U;
        while (a8 != 0U) {
            uint32_t tmp = g8 % a8;
            g8 = a8;
            a8 = tmp;
        }
        const uint32_t baseRows = (OH < (8U / g8)) ? OH : (8U / g8);
        for (uint32_t oh = 0U; oh < baseRows; ++oh) {
            const uint32_t rOff = oh * S * W * EB;
            for (uint32_t ow = 0U; ow < OW; ++ow)
                sIdx.SetValue(oh * OW + ow, rOff + ow * S * EB);
        }
        for (uint32_t k = outE; k < outAl; ++k)
            sIdx.SetValue(k, 0U);
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        auto sIdxI = sIdx.template ReinterpretCast<int32_t>();
        const int32_t rowStepB = static_cast<int32_t>(S * W * EB);
        for (uint32_t curRows = baseRows; curRows < OH;) {
            const uint32_t take = (curRows < (OH - curRows)) ? curRows : (OH - curRows);
            AddsI32Normal(sIdxI[curRows * OW], sIdxI[0], static_cast<int32_t>(curRows) * rowStepB, take * OW);
            PipeBarrier<PIPE_V>();
            curRows += take;
        }
    } else {
        for (uint32_t k = 0U; k < BLOCK; ++k) {
            xRaw.SetValue(k, static_cast<T>(0));
            xRaw.SetValue(inAl + k, static_cast<T>(0));
        }
        for (uint32_t oh = 0U; oh < OH; ++oh) {
            const int32_t ih = static_cast<int32_t>(oh * S) - static_cast<int32_t>(P);
            const bool hValid = (ih >= 0) && (ih < static_cast<int32_t>(H));
            const uint32_t rOff = hValid ? ((BLOCK + static_cast<uint32_t>(ih) * W) * EB) : 0U;
            for (uint32_t ow = 0U; ow < OW; ++ow) {
                const int32_t iw = static_cast<int32_t>(ow * S) - static_cast<int32_t>(P);
                const bool wValid = hValid && (iw >= 0) && (iw < static_cast<int32_t>(W));
                sIdx.SetValue(oh * OW + ow, wValid ? (rOff + static_cast<uint32_t>(iw) * EB) : 0U);
            }
        }
        for (uint32_t k = outE; k < outAl; ++k)
            sIdx.SetValue(k, 0U);
        SetFlag<HardEvent::S_V>(0); // RAW: 标量初始化 xRaw 两槽前导零块与 sIdx -> Gather 读
        WaitFlag<HardEvent::S_V>(0);
    }
    uint32_t curCh = pBegC;
    for (uint32_t p = 0U; p < myPlanes; ++p) {
        const uint32_t s = p & 1U;
        const uint32_t ns = s ^ 1U;
        const event_t evS = static_cast<event_t>(s);
        const event_t evNs = static_cast<event_t>(ns);
        if (p + 1U < myPlanes) {
            if (p >= 1U)
                WaitFlag<HardEvent::V_MTE2>(evNs);
            DataCopyPad(xRaw[ns * inAl + inOff],
                        xGm[(pBeg + static_cast<uint64_t>(p + 1U)) * static_cast<uint64_t>(HW)], inExt, noPad);
            SetFlag<HardEvent::MTE2_V>(evNs);
        }
        WaitFlag<HardEvent::MTE2_V>(evS);
        if (p == 0U)
            WaitFlag<HardEvent::MTE2_S>(2);
        const uint32_t wbIdx = localContig ? p : curCh;
        const float wv = FastToFloatExact(wUb.GetValue(wbIdx));
        const float bv = d.hasBias ? bUb.GetValue(wbIdx) : 0.0f;
        Gather(xSamp, xRaw[s * inAl], sIdx, 0U, outE);
        if (p + 2U < myPlanes)
            SetFlag<HardEvent::V_MTE2>(evS);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            Cast(xF, xSamp, RoundMode::CAST_NONE, outE);
            PipeBarrier<PIPE_V>();
            MulsF32Normal(xF, xF, wv, outE);
            if (d.hasBias) {
                PipeBarrier<PIPE_V>();
                AddsF32Normal(xF, xF, bv, outE);
            }
            PipeBarrier<PIPE_V>();
            if (p >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
            Cast(outUb[s * outAl], xF, RoundMode::CAST_RINT, outE);
        } else {
            if (p >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
            MulsF32Normal(outUb[s * outAl], xSamp, wv, outE);
            if (d.hasBias) {
                PipeBarrier<PIPE_V>();
                AddsF32Normal(outUb[s * outAl], outUb[s * outAl], bv, outE);
            }
        }
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        DataCopyPad(yGm[(pBeg + static_cast<uint64_t>(p)) * static_cast<uint64_t>(outE)], outUb[s * outAl], outExt);
        if (p + 2U < myPlanes)
            SetFlag<HardEvent::MTE3_V>(evS);
        ++curCh;
        if (curCh == chTotal)
            curCh = 0U;
    }
}

// RunPwUnalignedZeroTPipe (layoutMode=15 -> PW_FAST_HALF / PW_FAST_FLOAT)
// - 适用条件：1x1 S=1 P=0，plane in [2..255] 且 plane%8!=0，myPlanes<=256 且 myElems<=2048，ub>=72KB。
// - 核心数据流：1D 单突发搬入 xUb -> MTE2 飞行期纯向量 Q20 定点构建通道偏移 cIdx=(i/plane)*4 ->
//   单条 Gather 展开 wExp/bExp -> 全长 Mul(+Add) + 1D 连续写回（全 IEEE-754 精确处理 NaN/Inf，UB<=56KB）。
template <typename T>
__aicore__ __attribute__((noinline)) void RunPwUnalignedZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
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
    const uint32_t plane = static_cast<uint32_t>(d.h * d.w);
    const uint32_t myPlanes = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t myElems = myPlanes * plane;
    // 严格按 32B 块对齐 xPadAl 与 DMA 初始化区间 [0, xPadAl) 保持 一致，避免读取未初始化 UB 尾区
    const uint32_t xPadAl = ((myElems + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t pBegC =
        (d.n == 1) ? static_cast<uint32_t>(pBeg) : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal));
    const bool localContig =
        (static_cast<uint64_t>(pBegC) + static_cast<uint64_t>(myPlanes) <= static_cast<uint64_t>(chTotal));
    const uint32_t wbBase = localContig ? pBegC : 0U;
    const uint32_t wbCnt = localContig ? myPlanes : chTotal;
    const uint32_t wUbAl = localContig ? 320U : (((chTotal + BLOCK - 1U) / BLOCK) * BLOCK);
    const uint32_t bUbAl = localContig ? 320U : (((chTotal + 7U) / 8U) * 8U);
    const uint32_t myPlanesAl8 = ((myPlanes + 7U) / 8U) * 8U;
    const uint32_t myPlanesAlB = ((myPlanes + BLOCK - 1U) / BLOCK) * BLOCK;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xUb = ub.Alloc<T, 2048U>();
    auto cIdx = ub.Alloc<uint32_t, 2112U>();
    auto wExp = ub.Alloc<float, 2048U>();
    LocalTensor<float> xF, bExp, wF, bUb, bFlat;
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        xF = ub.Alloc<float, 2048U>();
        outUb = ub.Alloc<half, 2048U>();
    } else {
        xF = xUb;
        outUb = xUb;
    }
    if (d.hasBias)
        bExp = ub.Alloc<float, 2048U>();
    auto wUb = ub.Alloc<T>(wUbAl);
    if (sizeof(T) == 2 || !localContig)
        wF = ub.Alloc<float, 320U>();
    else
        wF = wUb.template ReinterpretCast<float>();
    if (d.hasBias) {
        bUb = ub.Alloc<float>(bUbAl);
        bFlat = localContig ? bUb : ub.Alloc<float, 320U>();
    }
    const uint8_t xPadTail = static_cast<uint8_t>(xPadAl - myElems);
    DataCopyPad(xUb, xGm[pBeg * static_cast<uint64_t>(plane)], DataCopyExtParams{1U, myElems * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{xPadTail != 0U, 0U, xPadTail, static_cast<T>(0)});
    const uint8_t wPadTail = static_cast<uint8_t>((localContig ? myPlanesAlB : wUbAl) - wbCnt);
    DataCopyPad(wUb, wGm[wbBase], DataCopyExtParams{1U, wbCnt * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{wPadTail != 0U, 0U, wPadTail, static_cast<T>(0)});
    if (d.hasBias) {
        const uint8_t bPadTail = static_cast<uint8_t>((localContig ? myPlanesAl8 : bUbAl) - wbCnt);
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{bPadTail != 0U, 0U, bPadTail, 0.0f});
    }
    SetFlag<HardEvent::MTE2_V>(0);
    if (!localContig)
        SetFlag<HardEvent::MTE2_S>(0);
    {
        auto ci = cIdx.template ReinterpretCast<int32_t>();
        for (uint32_t k = 0U; k < 8U; ++k)
            ci.SetValue(k, static_cast<int32_t>(k));
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        for (uint32_t ready = 8U; ready < xPadAl; ready <<= 1) {
            const uint32_t take = (ready < (xPadAl - ready)) ? ready : (xPadAl - ready);
            AddsI32Normal(ci[ready], ci, static_cast<int32_t>(ready), take);
            PipeBarrier<PIPE_V>();
        }
        constexpr int32_t SCALE = 1 << 20;
        const int32_t recip = (SCALE + static_cast<int32_t>(plane) - 1) / static_cast<int32_t>(plane);
        MulsI32Normal(ci, ci, recip, xPadAl);
        PipeBarrier<PIPE_V>();
        ShiftRightI32Normal(ci, ci, 20, xPadAl);
        PipeBarrier<PIPE_V>();
        MulsI32Normal(ci, ci, 4, xPadAl);
        if (sizeof(T) == 2 && localContig && myPlanesAlB < 320U) {
            Duplicate(wF[myPlanesAlB], 0.0f, 320U - myPlanesAlB);
        }
        PipeBarrier<PIPE_V>();
    }
    if (!localContig) {
        WaitFlag<HardEvent::MTE2_S>(0);
        uint32_t curC = pBegC;
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            wF.SetValue(p, FastToFloatExact(wUb.GetValue(curC)));
            if (d.hasBias)
                bFlat.SetValue(p, bUb.GetValue(curC));
            ++curC;
            if (curC == chTotal)
                curC = 0U;
        }
        const uint32_t padEnd = (myPlanes + 16U <= 320U) ? (myPlanes + 16U) : 320U;
        for (uint32_t p = myPlanes; p < padEnd; ++p) {
            wF.SetValue(p, 0.0f);
            if (d.hasBias)
                bFlat.SetValue(p, 0.0f);
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if constexpr (sizeof(T) == 2) {
            Cast(xF, xUb, RoundMode::CAST_NONE, xPadAl);
        }
        Gather(wExp, wF, cIdx, 0U, xPadAl);
        if (d.hasBias)
            Gather(bExp, bFlat, cIdx, 0U, xPadAl);
        PipeBarrier<PIPE_V>();
    } else {
        WaitFlag<HardEvent::MTE2_V>(0);
        if constexpr (sizeof(T) == 2) {
            Cast(xF, xUb, RoundMode::CAST_NONE, xPadAl);
            Cast(wF, wUb, RoundMode::CAST_NONE, myPlanesAlB);
        } else {
            if (myPlanesAl8 < 320U)
                Duplicate(wF[myPlanesAl8], 0.0f, 320U - myPlanesAl8);
        }
        if (d.hasBias && myPlanesAl8 < 320U) {
            Duplicate(bUb[myPlanesAl8], 0.0f, 320U - myPlanesAl8);
        }
        PipeBarrier<PIPE_V>();
        Gather(wExp, wF, cIdx, 0U, xPadAl);
        if (d.hasBias)
            Gather(bExp, bUb, cIdx, 0U, xPadAl);
        PipeBarrier<PIPE_V>();
    }
    MulF32Normal(xF, xF, wExp, xPadAl);
    if (d.hasBias) {
        PipeBarrier<PIPE_V>();
        AddF32Normal(xF, xF, bExp, xPadAl);
    }
    if constexpr (sizeof(T) == 2) {
        PipeBarrier<PIPE_V>();
        Cast(outUb, xF, RoundMode::CAST_RINT, xPadAl);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(yGm[pBeg * static_cast<uint64_t>(plane)], outUb, DataCopyExtParams{1U, myElems * EB, 0U, 0U, 0U});
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunPwStreamZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                               const DepthwiseConv2DTilingData* data)
{
    InitSocState();
    const DepthwiseConv2DTilingData d = *data;
    const uint64_t bid = static_cast<uint64_t>(GetBlockIdx());
    const uint64_t bnum = static_cast<uint64_t>(GetBlockNum());
    const uint64_t plane = static_cast<uint64_t>(d.h) * static_cast<uint64_t>(d.w);
    const uint64_t tileE = static_cast<uint64_t>(d.tileWidth);
    const uint64_t tilesPerPlane = (plane + tileE - 1ULL) / tileE;
    const uint64_t totalTasks = static_cast<uint64_t>(d.n) * static_cast<uint64_t>(d.c) * tilesPerPlane;
    const uint64_t base = totalTasks / bnum, extra = totalTasks % bnum;
    const uint64_t tBeg = bid * base + (bid < extra ? bid : extra);
    const uint64_t tEnd = (bid + 1ULL) * base + ((bid + 1ULL) < extra ? (bid + 1ULL) : extra);
    if (tBeg >= tEnd)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    constexpr uint32_t TILE_CAP = 4096U;
    constexpr uint32_t WB_CAP = 4096U;
    const uint64_t chTotal = static_cast<uint64_t>(d.c);
    const uint64_t pBeg = tBeg / tilesPerPlane;
    const uint64_t pLast = (tEnd - 1ULL) / tilesPerPlane;
    const bool sameBatch = (pBeg / chTotal) == (pLast / chTotal);
    const uint64_t wbBase = sameBatch ? (pBeg % chTotal) : 0ULL;
    const uint64_t wbCnt64 = sameBatch ? ((pLast % chTotal) - wbBase + 1ULL) : chTotal;
    const bool bulkWb = (wbCnt64 <= static_cast<uint64_t>(WB_CAP));
    const uint32_t wbAlloc = bulkWb ? (((static_cast<uint32_t>(wbCnt64) + BLOCK - 1U) / BLOCK) * BLOCK) : BLOCK;
    const uint32_t bbAlloc = bulkWb ? (((static_cast<uint32_t>(wbCnt64) + 7U) / 8U) * 8U) : 8U;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xUb = ub.Alloc<T, 2U * TILE_CAP>();
    LocalTensor<float> xF;
    if constexpr (sizeof(T) == 2)
        xF = ub.Alloc<float, TILE_CAP>();
    auto outUb = ub.Alloc<T, 2U * TILE_CAP>();
    auto wUb = ub.Alloc<T>(wbAlloc);
    LocalTensor<float> bUb;
    if (d.hasBias)
        bUb = ub.Alloc<float>(bbAlloc);
    constexpr event_t evVM2[2] = {EVENT_ID0, EVENT_ID1};
    constexpr event_t evM2V[2] = {EVENT_ID0, EVENT_ID1};
    constexpr event_t evVM3[2] = {EVENT_ID0, EVENT_ID1};
    constexpr event_t evM3V[2] = {EVENT_ID0, EVENT_ID1};
    constexpr event_t evWbM2S = EVENT_ID2;
    constexpr event_t evWbSM2 = EVENT_ID2;
    SetFlag<HardEvent::V_MTE2>(evVM2[0]);
    SetFlag<HardEvent::V_MTE2>(evVM2[1]);
    SetFlag<HardEvent::MTE3_V>(evM3V[0]);
    SetFlag<HardEvent::MTE3_V>(evM3V[1]);
    if (bulkWb) {
        const uint32_t wbCnt = static_cast<uint32_t>(wbCnt64);
        DataCopyPad(wUb, wGm[wbBase], DataCopyExtParams{1U, wbCnt * EB, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
        if (d.hasBias) {
            DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(evWbM2S);
    }
    IssuePwStreamLoad<T>(xGm, xUb, tBeg, 0U, plane, tileE, tilesPerPlane, evVM2[0], evM2V[0]);
    int64_t loadedC = -1;
    bool bulkWbWaited = false;
    float wv = 0.0f, bv = 0.0f;
    for (uint64_t ti = tBeg; ti < tEnd; ++ti) {
        const uint32_t s = static_cast<uint32_t>((ti - tBeg) & 1ULL);
        const uint32_t ns = s ^ 1U;
        if (ti + 1ULL < tEnd) {
            IssuePwStreamLoad<T>(xGm, xUb, ti + 1ULL, ns, plane, tileE, tilesPerPlane, evVM2[ns], evM2V[ns]);
        }
        const uint64_t pIdx = ti / tilesPerPlane;
        const uint64_t tIdx = ti - pIdx * tilesPerPlane;
        const uint64_t offInPlane = tIdx * tileE;
        const uint32_t cnt = static_cast<uint32_t>((plane - offInPlane > tileE) ? tileE : (plane - offInPlane));
        const uint64_t gmOff = pIdx * plane + offInPlane;
        const uint64_t c = pIdx % chTotal;
        if (static_cast<int64_t>(c) != loadedC) {
            if (bulkWb) {
                if (!bulkWbWaited) {
                    WaitFlag<HardEvent::MTE2_S>(evWbM2S);
                    bulkWbWaited = true;
                }
                const uint32_t locIdx = static_cast<uint32_t>(c - wbBase);
                wv = FastToFloatExact(wUb.GetValue(locIdx));
                bv = d.hasBias ? bUb.GetValue(locIdx) : 0.0f;
            } else {
                if (loadedC != -1) {
                    // WAR 保护：Scalar 读完上一通道 wUb/bUb 再发起 MTE2 覆盖
                    SetFlag<HardEvent::S_MTE2>(evWbSM2);
                    WaitFlag<HardEvent::S_MTE2>(evWbSM2);
                }
                DataCopyPad(wUb, wGm[c], DataCopyExtParams{1U, EB, 0U, 0U, 0U},
                            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
                if (d.hasBias) {
                    DataCopyPad(bUb, bGm[c], DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
                }
                SetFlag<HardEvent::MTE2_S>(evWbM2S);
                WaitFlag<HardEvent::MTE2_S>(evWbM2S);
                wv = FastToFloatExact(wUb.GetValue(0));
                bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
            }
            loadedC = static_cast<int64_t>(c);
        }
        auto xCur = xUb[s * TILE_CAP];
        auto outCur = outUb[s * TILE_CAP];
        WaitFlag<HardEvent::MTE2_V>(evM2V[s]);
        if constexpr (sizeof(T) == 2) {
            Cast(xF, xCur, RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evVM2[s]);
            MulsF32Normal(xF, xF, wv, cnt);
            PipeBarrier<PIPE_V>();
            if (d.hasBias) {
                AddsF32Normal(xF, xF, bv, cnt);
                PipeBarrier<PIPE_V>();
            }
            // WAR 保护：等待上一轮 MTE3 读完 outUb[s] 再由 Vector 写回
            WaitFlag<HardEvent::MTE3_V>(evM3V[s]);
            Cast(outCur, xF, RoundMode::CAST_RINT, cnt);
        } else {
            WaitFlag<HardEvent::MTE3_V>(evM3V[s]);
            MulsF32Normal(outCur, xCur, wv, cnt);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evVM2[s]);
            if (d.hasBias) {
                AddsF32Normal(outCur, outCur, bv, cnt);
                PipeBarrier<PIPE_V>();
            }
        }
        // RAW 保护：Vector 写完 outUb[s] 再由 MTE3 搬出至 GM
        SetFlag<HardEvent::V_MTE3>(evVM3[s]);
        WaitFlag<HardEvent::V_MTE3>(evVM3[s]);
        if (((cnt % BLOCK) == 0U) && ((gmOff % static_cast<uint64_t>(BLOCK)) == 0ULL)) {
            DataCopy(yGm[gmOff], outCur, cnt);
        } else {
            DataCopyPad(yGm[gmOff], outCur, DataCopyExtParams{1U, cnt * EB, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE3_V>(evM3V[s]);
    }
    WaitFlag<HardEvent::V_MTE2>(evVM2[0]);
    WaitFlag<HardEvent::V_MTE2>(evVM2[1]);
    WaitFlag<HardEvent::MTE3_V>(evM3V[0]);
    WaitFlag<HardEvent::MTE3_V>(evM3V[1]);
}
} // namespace NsDepthwiseConv2D
#endif
