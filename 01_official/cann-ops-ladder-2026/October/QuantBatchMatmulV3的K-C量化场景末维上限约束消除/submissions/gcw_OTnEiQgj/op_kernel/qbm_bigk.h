#ifndef QBM_BIGK_H
#define QBM_BIGK_H

namespace NsQuantBatchMatMulV3 {

template <bool TX1, bool TX2>
__aicore__ inline void RunBigKAlignedSplitK(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, kp);
        const uint32_t M = td->m;
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t m16 = td->m16;
        const uint32_t m32 = Align32(M, 32U);
        const uint32_t n16 = td->n16;
        const uint32_t n32 = td->n32;
        const uint32_t mAlign = TX1 ? m32 : m16;
        const uint32_t nAlign = TX2 ? n16 : n32;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t baseK = td->baseK;
        const uint32_t slabK = td->slabK;
        const uint32_t nL1Slots = td->nL1Slots;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t atomGroups = td->useAtomic;
        const bool useAtomic = (atomGroups > 0U);
        const bool dualRing = (td->subMode & 1U) != 0U;
        const bool preferZStrip = (td->subMode & 2U) != 0U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            GlobalTensor<int8_t> aGm, bGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 32768U);

            const uint32_t numSlabs = (myK + slabK - 1U) / slabK;
            const uint32_t totalSubSteps = (myK + baseK - 1U) / baseK;
            const bool smallFractals = ((m16 >> 4U) * (nAlign >> 4U)) < 10U;
            const uint16_t effM = static_cast<uint16_t>((M == 1U) ? 2U : M);

            if (!dualRing) {

                const uint32_t myK32 = Align32(myK, 32U);
                const uint32_t l1ABytes = Align32(mAlign * myK32, 512U);
                const uint32_t l1BBase = l1ABytes;
                const uint32_t l1BSize = Align32(nAlign * slabK, 512U);
                const uint32_t preN = Min(nL1Slots, numSlabs);

                LocalTensor<int8_t> l1A(TPosition::A1, 0U, l1ABytes);
                {
                    LocalTensor<int8_t> l1B0(TPosition::B1, l1BBase, l1BSize);
                    LoadX2TileToL1<TX2>(l1B0, bGm, kStart, 0U, Min(slabK, myK), N, K, N, preferZStrip);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

                    LoadX1TileToL1<TX1>(l1A, aGm, 0U, kStart, M, myK, M, K, preferZStrip);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                    for (uint32_t s = 1U; s < preN; ++s) {
                        LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + s * l1BSize, l1BSize);
                        const uint32_t kOff = kStart + s * slabK;
                        LoadX2TileToL1<TX2>(l1B, bGm, kOff, 0U, Min(slabK, myK - s * slabK), N, K, N, preferZStrip);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                    }
                }

                uint32_t subStepGlobal = 0U;
                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    const uint32_t l1Slot = s % nL1Slots;
                    LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + l1Slot * l1BSize, l1BSize);
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t slabDepth32 = Align32(slabDepth, 32U);
                    const uint32_t subCount = (slabDepth + baseK - 1U) / baseK;

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t curK = Min(baseK, slabDepth - sub * baseK);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (s == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        }
                        LoadL1AToL0A<TX1>(l0A[l0Slot], l1A, m16, m32, myK32, s * slabK + sub * baseK, curK);

                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                        }
                        LoadL1BToL0B<TX2>(l0B[l0Slot], l1B, n16, n32, slabDepth32, sub * baseK, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (sub + 1U == subCount) {
                            const uint32_t pf = s + nL1Slots;
                            if (pf < numSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t kOff = kStart + pf * slabK;
                                LoadX2TileToL1<TX2>(l1B, bGm, kOff, 0U, Min(slabK, myK - pf * slabK), N, K, N, preferZStrip);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (smallFractals && subStepGlobal > 0U && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = effM;
                        mm.n = static_cast<uint16_t>(nAlign);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (subStepGlobal == 0U);
                        Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }
                }
            } else {

                const uint32_t l1ASize = Align32(mAlign * slabK, 512U);
                const uint32_t l1BSize = Align32(nAlign * slabK, 512U);
                const uint32_t l1Stride = l1ASize + l1BSize;
                const uint32_t preN = Min(nL1Slots, numSlabs);

                for (uint32_t s = 0U; s < preN; ++s) {
                    const uint32_t off = s * l1Stride;
                    LocalTensor<int8_t> l1A(TPosition::A1, off, l1ASize);
                    LocalTensor<int8_t> l1B(TPosition::B1, off + l1ASize, l1BSize);
                    const uint32_t kOff = kStart + s * slabK;
                    const uint32_t depth = Min(slabK, myK - s * slabK);
                    LoadX1TileToL1<TX1>(l1A, aGm, 0U, kOff, M, depth, M, K, preferZStrip);
                    LoadX2TileToL1<TX2>(l1B, bGm, kOff, 0U, depth, N, K, N, preferZStrip);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                }

                uint32_t subStepGlobal = 0U;
                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    const uint32_t l1Slot = s % nL1Slots;
                    const uint32_t off = l1Slot * l1Stride;
                    LocalTensor<int8_t> l1A(TPosition::A1, off, l1ASize);
                    LocalTensor<int8_t> l1B(TPosition::B1, off + l1ASize, l1BSize);
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t slabDepth32 = Align32(slabDepth, 32U);
                    const uint32_t subCount = (slabDepth + baseK - 1U) / baseK;

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRel = sub * baseK;
                        const uint32_t curK = Min(baseK, slabDepth - kRel);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        LoadL1AToL0A<TX1>(l0A[l0Slot], l1A, m16, m32, slabDepth32, kRel, curK);
                        LoadL1BToL0B<TX2>(l0B[l0Slot], l1B, n16, n32, slabDepth32, kRel, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (sub + 1U == subCount) {
                            const uint32_t pf = s + nL1Slots;
                            if (pf < numSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t kOff = kStart + pf * slabK;
                                const uint32_t pfDepth = Min(slabK, myK - pf * slabK);
                                LoadX1TileToL1<TX1>(l1A, aGm, 0U, kOff, M, pfDepth, M, K, preferZStrip);
                                LoadX2TileToL1<TX2>(l1B, bGm, kOff, 0U, pfDepth, N, K, N, preferZStrip);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (smallFractals && subStepGlobal > 0U && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = effM;
                        mm.n = static_cast<uint16_t>(nAlign);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (subStepGlobal == 0U);
                        Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }
                }
            }

            if (smallFractals) {
                PipeBarrier<PIPE_M>();
            }
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

            const uint32_t fxN = (m16 * rowStride <= 32768U) ? rowStride : n16;
            FixpipeParamsV220 fx{};
            fx.mSize = static_cast<uint16_t>(M);
            fx.nSize = static_cast<uint16_t>(fxN);
            fx.srcStride = static_cast<uint16_t>(m16);
            fx.dstStride = rowStride;
            fx.ndNum = 1U;
            if (useAtomic) {
                CrossCoreWaitFlag(10);
                SetAtomicAdd<int32_t>();
                const uint32_t aSlot = (atomGroups > 1U) ? (kp % atomGroups) : 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(aSlot) * slotStride], l0C, fx);
                SetAtomicNone();
            } else {
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(kp) * slotStride], l0C, fx);
            }
        } else if (useAtomic) {
            CrossCoreWaitFlag(10);
        }
        SyncAllAicToAllAiv_Aic();
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        EpilogueReduceRowsNN<true>(scale, pertokenScale, out, partials,
                                   td->m, td->n, td->kParts, td->rowStride, td->slotStride, td->usedAic,
                                   td->outputRowGrain, td->channelScaleCount, td->tokenScaleCount,
                                   td->useAtomic, true, false);
    }
}

__aicore__ inline void RunHybridM1(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAicTilingSlot(tiling, kp);
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t kParts = td->kParts;
        const uint32_t slotStride = td->slotStride;
        const uint32_t activeAivs = (M == 1U) ? 1U : M;
        const uint32_t wakeAics = (activeAivs + 1U) >> 1U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, 32U, kParts, kp, kStart, myK);

        if (myK > 0U) {
            constexpr uint32_t SLAB_K = 256U;
            constexpr uint32_t N_SLOTS = 6U;
            constexpr uint32_t L1_SLOT_BYTES = 65536U;
            const uint32_t numSlabs = (myK + SLAB_K - 1U) >> 8U;
            const uint32_t preN = Min(N_SLOTS, numSlabs);
            const uint16_t effM = (M == 1U) ? 2U : static_cast<uint16_t>(M);

            GlobalTensor<int8_t> aGm, bGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            LocalTensor<int8_t> l1A(TPosition::A1, 0U, 65536U);
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 4096U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 4096U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 4096U);

            {
                if (M == 1U) {
                    Nd2NzParams pA{1U, 1U, static_cast<uint16_t>(myK), 0U,
                                   static_cast<uint16_t>(myK), 16U, 1U, 0U};
                    DataCopy(l1A, aGm[kStart], pA);
                } else {
                    LoadMatrixToL1(l1A, aGm, kStart, M, myK, K, 16U, false);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                for (uint32_t s = 0U; s < preN; ++s) {
                    LocalTensor<int8_t> l1B(TPosition::B1, L1_SLOT_BYTES + s * L1_SLOT_BYTES, L1_SLOT_BYTES);
                    const uint32_t kOff = kStart + (s << 8U);
                    const uint16_t d = static_cast<uint16_t>(Min(SLAB_K, myK - (s << 8U)));
                    Nd2NzParams pB{1U, d, 256U, 0U, 256U, d, 1U, 0U};
                    DataCopy(l1B, bGm[static_cast<uint64_t>(kOff) << 8U], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(1U + s));
                }
            }

            uint32_t l1Slot = 0U;
            for (uint32_t s = 0U; s < numSlabs; ++s) {
                const uint32_t aSlot = s & 1U;
                const uint32_t slabDepth = Min(SLAB_K, myK - (s << 8U));
                const uint8_t curKBlks = static_cast<uint8_t>(slabDepth >> 5U);
                const uint32_t colStep = slabDepth << 5U;
                LocalTensor<int8_t> l1B(TPosition::B1, L1_SLOT_BYTES + l1Slot * L1_SLOT_BYTES, L1_SLOT_BYTES);

                if (s >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(2U + aSlot));
                }
                if (s == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }
                LoadData(l0A[aSlot], l1A[s << 12U], LoadData2DParams{0U, curKBlks, 1U, 0U, 0U, false, 0U});

                if (s >= 1U) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(1U + l1Slot));
                const LoadData2dTransposeParams pLB{0U, curKBlks, 1U, 7U, 0U, 0U};
                LoadDataWithTranspose(l0B[0][0U], l1B[0U], pLB);
                LoadDataWithTranspose(l0B[0][1024U], l1B[colStep], pLB);
                LoadDataWithTranspose(l0B[0][2048U], l1B[colStep * 2U], pLB);
                LoadDataWithTranspose(l0B[0][3072U], l1B[colStep * 3U], pLB);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                if (s > 0U && slabDepth < 128U) {
                    PipeBarrier<PIPE_M>();
                }
                MmadParams mm{};
                mm.m = effM;
                mm.n = 128U;
                mm.k = static_cast<uint16_t>(slabDepth);
                mm.cmatrixInitVal = (s == 0U);
                Mmad(l0C[0U], l0A[aSlot], l0B[0], mm);
                if (s + 1U < numSlabs) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                }

                if (s >= 1U) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                }
                LoadDataWithTranspose(l0B[1][0U], l1B[colStep * 4U], pLB);
                LoadDataWithTranspose(l0B[1][1024U], l1B[colStep * 5U], pLB);
                LoadDataWithTranspose(l0B[1][2048U], l1B[colStep * 6U], pLB);
                LoadDataWithTranspose(l0B[1][3072U], l1B[colStep * 7U], pLB);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

                const uint32_t pf = s + N_SLOTS;
                if (pf < numSlabs) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    const uint32_t kOff = kStart + (pf << 8U);
                    const uint16_t pfDepth = static_cast<uint16_t>(Min(SLAB_K, myK - (pf << 8U)));
                    Nd2NzParams pB{1U, pfDepth, 256U, 0U, 256U, pfDepth, 1U, 0U};
                    DataCopy(l1B, bGm[static_cast<uint64_t>(kOff) << 8U], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(1U + l1Slot));
                }

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                if (s > 0U && slabDepth < 128U) {
                    PipeBarrier<PIPE_M>();
                }
                Mmad(l0C[2048U], l0A[aSlot], l0B[1], mm);
                if (s + 1U < numSlabs) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                }
                if (s + 2U < numSlabs) {
                    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(2U + aSlot));
                }

                if (++l1Slot == N_SLOTS) {
                    l1Slot = 0U;
                }
            }

            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

            FixpipeParamsV220 fx{};
            fx.mSize = static_cast<uint16_t>(M);
            fx.nSize = 256U;
            fx.srcStride = 16U;
            fx.dstStride = 256U;
            fx.ndNum = 1U;
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(kp) * slotStride], l0C, fx);
        }
        CrossCoreSetFlag<0x0, PIPE_FIX>(6);
        CrossCoreWaitFlag(6);
        if (kp < wakeAics) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        __gm__ const CoreTilingSlot* td = GetAivTilingSlot(tiling, aivIdx);
        const uint32_t M = td->m;
        const uint32_t activeAivs = (M == 1U) ? 1U : M;
        const uint32_t wakeAics = (activeAivs + 1U) >> 1U;
        if (aivIdx >= wakeAics * 2U) {
            return;
        }
        if (aivIdx >= activeAivs) {
            CrossCoreWaitFlag(7);
            return;
        }

        InitAivState();
        const uint32_t kParts = td->kParts;
        const uint32_t slotStride = td->slotStride;
        const uint32_t chCount = td->channelScaleCount;
        const uint32_t tkCount = td->tokenScaleCount;
        const uint32_t row = aivIdx;

        GlobalTensor<float> chGm, tkGm;
        GlobalTensor<int32_t> pGm;
        GlobalTensor<bfloat16_t> outGm;
        chGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<float> ubScale(TPosition::VECCALC, 0U, 256U);
        LocalTensor<float> ubTk(TPosition::VECCALC, 1024U, 16U);
        LocalTensor<float> ubF32(TPosition::VECCALC, 1280U, 256U);
        LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 2304U, 256U);
        LocalTensor<int32_t> ubAll(TPosition::VECCALC, 4096U, 6144U);

        if (chCount == 1U) {
            DataCopyPad(ubScale, chGm, {1U, 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        } else {
            DataCopy(ubScale, chGm[0], 256U);
        }
        DataCopyPad(ubTk, tkGm[tkCount == 1U ? 0U : row], {1U, 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const float tkVal = ubTk.GetValue(0);
        if (chCount == 1U) {
            Duplicate(ubScale, ubScale.GetValue(0) * tkVal, 256U);
        } else {
            Muls(ubScale, ubScale, tkVal, 256U);
        }
        PipeBarrier<PIPE_V>();

        CrossCoreWaitFlag(7);

        if (M == 1U) {
            DataCopy(ubAll, pGm[0], kParts * 256U);
        } else {
            DataCopy(ubAll, pGm[static_cast<uint64_t>(row) * 256U],
                     DataCopyParams{static_cast<uint16_t>(kParts), 32U,
                                    static_cast<uint16_t>((slotStride - 256U) >> 3U), 0U});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t rem = kParts;
        while (rem > 1U) {
            const uint32_t halfR = rem >> 1U;
            Add(ubAll[0], ubAll[0], ubAll[(rem - halfR) * 256U], halfR * 256U);
            PipeBarrier<PIPE_V>();
            rem -= halfR;
        }

        Cast(ubF32, ubAll[0], RoundMode::CAST_NONE, 256U);
        PipeBarrier<PIPE_V>();
        Mul(ubF32, ubF32, ubScale, 256U);
        PipeBarrier<PIPE_V>();
        Cast(ubOut, ubF32, RoundMode::CAST_RINT, 256U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[static_cast<uint64_t>(row) * 256U], ubOut, 256U);
    }
}

__aicore__ inline void RunSwapN1(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    __gm__ const CoreTilingSlot* td = nullptr;
    if ASCEND_IS_AIC {
        td = GetAicTilingSlot(tiling, blkIdx);
    } else {
        td = GetAivTilingSlot(tiling, blkIdx);
    }
    const bool splitKMode = (td->subMode & 1U) != 0U;
    const bool preferZStrip = (td->subMode & 2U) != 0U;

    if (!splitKMode) {
        if ASCEND_IS_AIC {
            InitAicState();
            const uint32_t K = td->k;
            const uint32_t kAic = (td->tileM > 0U && td->tileM <= K) ? td->tileM : K;
            const uint32_t mOff = blkIdx * 16U;

            GlobalTensor<int8_t> aGm, bGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            constexpr uint32_t BASE_K = 1024U;
            constexpr uint32_t SLAB_K = 4096U;
            constexpr uint32_t N_SLOTS = 4U;
            constexpr uint32_t PRE_DEPTH = 3U;
            constexpr uint32_t L1_A_SIZE = 16U * SLAB_K;
            constexpr uint32_t L1_B_SIZE = 16U * SLAB_K;
            constexpr uint32_t L1_STRIDE = L1_A_SIZE + L1_B_SIZE;

            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 4096U);

            const uint64_t aRowBase = static_cast<uint64_t>(mOff) * K;
            const uint32_t numSlabs = (kAic + SLAB_K - 1U) / SLAB_K;
            const uint32_t preN = Min(PRE_DEPTH, numSlabs);
            const uint32_t sPhase = blkIdx % numSlabs;

            for (uint32_t s = 0U; s < preN; ++s) {
                const uint32_t sReal = (s + sPhase < numSlabs) ? (s + sPhase) : (s + sPhase - numSlabs);
                const uint32_t l1Off = s * L1_STRIDE;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Off, L1_A_SIZE);
                LocalTensor<int8_t> l1B(TPosition::B1, l1Off + L1_A_SIZE, L1_B_SIZE);
                const uint32_t kOff = sReal * SLAB_K;
                const uint16_t depth = static_cast<uint16_t>(Min(SLAB_K, kAic - kOff));
                Nd2NzParams pA{1U, 1U, depth, 0U, depth, 16U, 1U, 0U};
                DataCopy(l1A, bGm[kOff], pA);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s & 3U));
                LoadMatrixToL1(l1B, aGm, aRowBase + kOff, 16U, depth, K, 16U, preferZStrip);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + (s & 3U)));
            }

            uint32_t subStepGlobal = 0U;
            const uint32_t totalSubSteps = (kAic + BASE_K - 1U) / BASE_K;

            for (uint32_t s = 0U; s < numSlabs; ++s) {
                const uint32_t sReal = (s + sPhase < numSlabs) ? (s + sPhase) : (s + sPhase - numSlabs);
                const uint32_t l1Slot = s & 3U;
                const uint32_t l1Off = l1Slot * L1_STRIDE;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Off, L1_A_SIZE);
                LocalTensor<int8_t> l1B(TPosition::B1, l1Off + L1_A_SIZE, L1_B_SIZE);
                const uint32_t slabDepth = Min(SLAB_K, kAic - sReal * SLAB_K);
                const uint32_t subCount = (slabDepth + BASE_K - 1U) / BASE_K;

                for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                    const uint32_t l0Slot = subStepGlobal & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    const uint32_t curK = Min(BASE_K, slabDepth - sub * BASE_K);
                    const uint32_t curKBlocks = (curK + 31U) >> 5U;

                    if (subStepGlobal >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    if (sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                    }
                    const LoadData2DParams pL{0U, static_cast<uint8_t>(curKBlocks), 1U, 0U, 0U, false, 0U};
                    LoadData(l0A[l0Slot], l1A[sub * 16U * BASE_K], pL);
                    if (sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                    }
                    LoadData(l0B[l0Slot], l1B[sub * 16U * BASE_K], pL);
                    SetFlag<HardEvent::MTE1_M>(evL0);
                    if (sub + 1U == subCount && (s + N_SLOTS < numSlabs)) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    }

                    if (sub == 0U) {
                        const uint32_t pf = s + PRE_DEPTH;
                        if (pf < numSlabs) {
                            const uint32_t pfReal = (pf + sPhase < numSlabs) ? (pf + sPhase) : (pf + sPhase - numSlabs);
                            const uint32_t pfSlot = pf & 3U;
                            const uint32_t pfOff = pfSlot * L1_STRIDE;
                            LocalTensor<int8_t> pfA(TPosition::A1, pfOff, L1_A_SIZE);
                            LocalTensor<int8_t> pfB(TPosition::B1, pfOff + L1_A_SIZE, L1_B_SIZE);
                            if (pf >= N_SLOTS) {
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfSlot));
                            }
                            const uint32_t kOff = pfReal * SLAB_K;
                            const uint16_t pfDepth = static_cast<uint16_t>(Min(SLAB_K, kAic - kOff));
                            Nd2NzParams pA{1U, 1U, pfDepth, 0U, pfDepth, 16U, 1U, 0U};
                            DataCopy(pfA, bGm[kOff], pA);
                            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfSlot));
                            LoadMatrixToL1(pfB, aGm, aRowBase + kOff, 16U, pfDepth, K, 16U, preferZStrip);
                            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfSlot));
                        }
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    if (curK < 512U) {
                        PipeBarrier<PIPE_M>();
                    }
                    MmadParams mm{};
                    mm.m = 2U;
                    mm.n = 16U;
                    mm.k = static_cast<uint16_t>(curK);
                    mm.cmatrixInitVal = (subStepGlobal == 0U);
                    Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                    if (curK < 512U) {
                        PipeBarrier<PIPE_M>();
                    }
                    if (subStepGlobal + 2U < totalSubSteps) {
                        SetFlag<HardEvent::M_MTE1>(evL0);
                    }
                }
            }

            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

            FixpipeParamsV220 fx{};
            fx.mSize = 1U;
            fx.nSize = 16U;
            fx.srcStride = 16U;
            fx.dstStride = 16U;
            fx.ndNum = 1U;
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(blkIdx) * 128U], l0C, fx);
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
            return;
        }

        if ASCEND_IS_AIV {
            InitAivState();
            const uint32_t aicIdx = blkIdx >> 1U;
            const uint32_t peer = blkIdx & 1U;
            const uint32_t mOff = aicIdx * 16U;
            const uint32_t K = td->k;
            const uint32_t kAic = (td->tileM > 0U && td->tileM <= K) ? td->tileM : K;
            const uint32_t kAiv = K - kAic;
            const bool scalarTk = (td->tokenScaleCount == 1U);

            if (kAiv == 0U && peer != 0U) {
                CrossCoreWaitFlag(8);
                return;
            }

            GlobalTensor<int32_t> partialGm;
            GlobalTensor<float> channelGm, tokenGm;
            GlobalTensor<bfloat16_t> outGm;
            partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
            channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
            tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

            LocalTensor<float> ubCh(TPosition::VECCALC, 0U, 16U);
            LocalTensor<float> ubTk(TPosition::VECCALC, 512U, 16U);
            LocalTensor<int32_t> ubAcc(TPosition::VECCALC, 1024U, 32U);
            LocalTensor<int32_t> ubAivAcc(TPosition::VECCALC, 1280U, 32U);
            LocalTensor<float> ubF32(TPosition::VECCALC, 1536U, 16U);
            LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 2048U, 16U);

            if (peer == 0U) {
                DataCopyPad(ubCh, channelGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                if (scalarTk) {
                    DataCopyPad(ubTk, tokenGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                } else {
                    DataCopy(ubTk, tokenGm[mOff], 16U);
                }
                SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }

            if (kAiv > 0U) {
                GlobalTensor<int8_t> aGm, bGm;
                aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
                bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));

                constexpr uint32_t CHUNK_K = 2048U;
                const uint32_t nChunks = kAiv / CHUNK_K;
                const uint32_t ciPhase = aicIdx % nChunks;
                const uint64_t aRowBase = static_cast<uint64_t>(mOff + peer * 8U) * K;
                const DataCopyParams pA{8U, static_cast<uint16_t>(CHUNK_K >> 5U),
                                        static_cast<uint16_t>((K - CHUNK_K) >> 5U), 0U};

                LocalTensor<int8_t> ubB[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 4096U, CHUNK_K),
                    LocalTensor<int8_t>(TPosition::VECCALC, 6144U, CHUNK_K)
                };
                LocalTensor<int8_t> ubA[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 8192U, 8U * CHUNK_K),
                    LocalTensor<int8_t>(TPosition::VECCALC, 24576U, 8U * CHUNK_K)
                };
                LocalTensor<float> ubAccF(TPosition::VECCALC, 40960U, 8U * CHUNK_K);
                LocalTensor<half> ubAHalf(TPosition::VECCALC, 106496U, 8U * CHUNK_K);
                LocalTensor<half> ubBHalf(TPosition::VECCALC, 139264U, CHUNK_K);
                LocalTensor<float> ubBlk1(TPosition::VECCALC, 143360U, 2048U);
                LocalTensor<int32_t> ubBlkI32(TPosition::VECCALC, 151552U, 2048U);

                const uint32_t k0 = kAic + ciPhase * CHUNK_K;
                DataCopy(ubB[0], bGm[k0], CHUNK_K);
                DataCopy(ubA[0], aGm[aRowBase + k0], pA);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                Duplicate(ubAccF, 0.0f, 8U * CHUNK_K);
                PipeBarrier<PIPE_V>();

                const BinaryRepeatParams mlaP(1U, 1U, 1U, 8U, 4U, 4U);
                for (uint32_t ci = 0U; ci < nChunks; ++ci) {
                    const uint32_t slot = ci & 1U;
                    const uint32_t nxt = slot ^ 1U;
                    if (ci + 1U < nChunks) {
                        if (ci >= 1U) {
                            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                        }
                        uint32_t ciRealN = ci + 1U + ciPhase;
                        if (ciRealN >= nChunks) ciRealN -= nChunks;
                        const uint32_t kOff = kAic + ciRealN * CHUNK_K;
                        DataCopy(ubB[nxt], bGm[kOff], CHUNK_K);
                        DataCopy(ubA[nxt], aGm[aRowBase + kOff], pA);
                        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                    }

                    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                    Cast(ubBHalf, ubB[slot], RoundMode::CAST_NONE, CHUNK_K);
                    Cast(ubAHalf, ubA[slot], RoundMode::CAST_NONE, 8U * CHUNK_K);
                    if (ci + 2U < nChunks) {
                        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                    }
                    PipeBarrier<PIPE_V>();

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                    set_vector_mask(~0ULL, ~0ULL);
#endif
                    for (uint32_t r = 0U; r < 8U; ++r) {
                        MulAddDst<float, half, false>(ubAccF[r * CHUNK_K], ubAHalf[r * CHUNK_K], ubBHalf,
                                                      64U, 32U, mlaP);
                    }
                    PipeBarrier<PIPE_V>();
                }

                BlockReduceSum<float>(ubBlk1[0], ubAccF[0], 128, 64, 1, 1, 8);
                BlockReduceSum<float>(ubBlk1[1024], ubAccF[8192], 128, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Cast(ubBlkI32, ubBlk1, RoundMode::CAST_RINT, 2048U);
                PipeBarrier<PIPE_V>();
                const BinaryRepeatParams redP(1U, 1U, 1U, 32U, 32U, 32U);
                Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[128], 64U, 8U, redP);
                Add(ubBlkI32[64], ubBlkI32[64], ubBlkI32[192], 64U, 8U, redP);
                PipeBarrier<PIPE_V>();
                Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[64], 64U, 8U, redP);
                PipeBarrier<PIPE_V>();
                Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[32], 32U, 8U, redP);
                PipeBarrier<PIPE_V>();
                Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[16], 16U, 8U, redP);
                PipeBarrier<PIPE_V>();
                Add(ubBlkI32[0], ubBlkI32[0], ubBlkI32[8], 8U, 8U, redP);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t r = 0U; r < 8U; ++r) {
                    int32_t sum = 0;
                    const uint32_t base = r * 256U;
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        sum += ubBlkI32.GetValue(base + j);
                    }
                    ubAivAcc.SetValue(r, sum);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);

                if (peer != 0U) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(partialGm[static_cast<uint64_t>(aicIdx) * 128U + 32U], ubAivAcc, 8U);
                    CrossCoreSetFlag<0x1, PIPE_MTE3>(12);
                    CrossCoreWaitFlag(12);
                    CrossCoreWaitFlag(8);
                    return;
                }
                CrossCoreSetFlag<0x1, PIPE_MTE3>(12);
                CrossCoreWaitFlag(12);
                DataCopy(ubAivAcc[8U], partialGm[static_cast<uint64_t>(aicIdx) * 128U + 32U], 8U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const float chVal = ubCh.GetValue(0);
            const float combinedScalar = scalarTk ? (chVal * ubTk.GetValue(0)) : 0.0f;
            if (!scalarTk) {
                Muls(ubTk, ubTk, chVal, 16U);
                PipeBarrier<PIPE_V>();
            }
            if (kAiv > 0U) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            CrossCoreWaitFlag(8);

            DataCopy(ubAcc, partialGm[static_cast<uint64_t>(aicIdx) * 128U], 16U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (kAiv > 0U) {
                Add(ubAcc, ubAcc, ubAivAcc, 16U);
                PipeBarrier<PIPE_V>();
            }
            Cast(ubF32, ubAcc, RoundMode::CAST_NONE, 16U);
            PipeBarrier<PIPE_V>();
            if (scalarTk) {
                Muls(ubF32, ubF32, combinedScalar, 16U);
            } else {
                Mul(ubF32, ubF32, ubTk, 16U);
            }
            PipeBarrier<PIPE_V>();
            Cast(ubOut, ubF32, RoundMode::CAST_RINT, 16U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(outGm[mOff], ubOut, 16U);
            return;
        }
    }

    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = blkIdx;
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t baseK = td->baseK;
        const uint32_t mStrip = td->tileM;
        const uint32_t slotStride = td->slotStride;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            GlobalTensor<int8_t> aGm, bGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t myK32 = Align32(myK, 32U);
            const uint32_t l1ABytes = Align32(16U * myK32, 512U);
            const uint32_t l1BSize = Align32(mStrip * myK32, 512U);
            const uint32_t numStrips = (M + mStrip - 1U) / mStrip;
            const uint32_t subCount = (myK + baseK - 1U) / baseK;
            const uint32_t totalSubSteps = numStrips * subCount;

            LocalTensor<int8_t> l1A(TPosition::A1, 0U, l1ABytes);
            LocalTensor<int8_t> l1B[2] = {
                LocalTensor<int8_t>(TPosition::B1, l1ABytes, l1BSize),
                LocalTensor<int8_t>(TPosition::B1, l1ABytes + l1BSize, l1BSize)
            };
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 4096U),
                LocalTensor<int32_t>(TPosition::CO1, 65536U, 4096U)
            };

            Nd2NzParams pA{1U, 1U, static_cast<uint16_t>(myK), 0U, static_cast<uint16_t>(myK), 16U, 1U, 0U};
            DataCopy(l1A, bGm[kStart], pA);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

            {
                const uint32_t curM0 = Min(mStrip, M);
                LoadMatrixToL1(l1B[0], aGm, static_cast<uint64_t>(kStart), curM0, myK, K, Align32(curM0, 16U), preferZStrip);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }

            uint32_t subStepGlobal = 0U;
            for (uint32_t ms = 0U; ms < numStrips; ++ms) {
                const uint32_t l1Slot = ms & 1U;
                const uint32_t nxtSlot = l1Slot ^ 1U;
                const uint32_t cSlot = ms & 1U;
                const event_t evC = static_cast<event_t>(cSlot);
                const uint32_t mOff = ms * mStrip;
                const uint32_t curM = Min(mStrip, M - mOff);
                const uint32_t curM16 = Align32(curM, 16U);
                const uint32_t curM32 = Align32(curM, 32U);

                if (ms + 1U < numStrips) {
                    if (ms >= 1U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(nxtSlot));
                    }
                    const uint32_t mOffN = (ms + 1U) * mStrip;
                    const uint32_t curMN = Min(mStrip, M - mOffN);
                    LoadMatrixToL1(l1B[nxtSlot], aGm, static_cast<uint64_t>(mOffN) * K + kStart,
                                   curMN, myK, K, Align32(curMN, 16U), preferZStrip);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(nxtSlot));
                }

                for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                    const uint32_t l0Slot = subStepGlobal & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    const uint32_t kRel = sub * baseK;
                    const uint32_t curK = Min(baseK, myK - kRel);
                    const uint32_t curKBlocks = (curK + 31U) >> 5U;

                    if (subStepGlobal >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    if (ms == 0U && sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                    }
                    const LoadData2DParams pLA{0U, static_cast<uint8_t>(curKBlocks), 1U, 0U, 0U, false, 0U};
                    LoadData(l0A[l0Slot], l1A[kRel * 16U], pLA);

                    if (sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                    }
                    LoadL1BToL0B<true>(l0B[l0Slot], l1B[l1Slot], curM16, curM32, myK32, kRel, curK);
                    SetFlag<HardEvent::MTE1_M>(evL0);

                    if (sub + 1U == subCount && (ms + 2U < numStrips)) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    if (sub == 0U && ms >= 2U) {
                        WaitFlag<HardEvent::FIX_M>(evC);
                    }
                    if (sub > 0U) {
                        PipeBarrier<PIPE_M>();
                    }
                    MmadParams mm{};
                    mm.m = 2U;
                    mm.n = static_cast<uint16_t>(curM16);
                    mm.k = static_cast<uint16_t>(curK);
                    mm.cmatrixInitVal = (sub == 0U);
                    Mmad(l0C[cSlot], l0A[l0Slot], l0B[l0Slot], mm);
                    if (subStepGlobal + 2U < totalSubSteps) {
                        SetFlag<HardEvent::M_MTE1>(evL0);
                    }
                }

                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_FIX>(evC);
                WaitFlag<HardEvent::M_FIX>(evC);

                FixpipeParamsV220 fx{};
                fx.mSize = 1U;
                fx.nSize = static_cast<uint16_t>(curM16);
                fx.srcStride = 16U;
                fx.dstStride = static_cast<uint32_t>(curM16);
                fx.ndNum = 1U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pGm[static_cast<uint64_t>(kp) * slotStride + mOff], l0C[cSlot], fx);
                if (ms + 2U < numStrips) {
                    SetFlag<HardEvent::FIX_M>(evC);
                }
            }
        }
        SyncAllAicToAllAiv_Aic();
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = blkIdx;
        const uint32_t M = td->m;
        const uint32_t kParts = td->kParts;
        const uint32_t slotStride = td->slotStride;
        const uint32_t totalChunks = M >> 4U;
        const uint32_t workers = Min(td->usedAic * 2U, totalChunks);

        if (aivIdx >= workers) {
            SyncAllAicToAllAiv_Aiv();
            return;
        }

        const uint32_t baseC = totalChunks / workers;
        const uint32_t remC = totalChunks % workers;
        const uint32_t m0 = (aivIdx * baseC + Min(aivIdx, remC)) << 4U;
        const uint32_t myM = (baseC + (aivIdx < remC ? 1U : 0U)) << 4U;
        const bool scalarTk = (td->tokenScaleCount == 1U);

        GlobalTensor<int32_t> partialGm;
        GlobalTensor<float> channelGm, tokenGm;
        GlobalTensor<bfloat16_t> outGm;
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        LocalTensor<float> ubCh(TPosition::VECCALC, 0U, 16U);
        LocalTensor<float> ubTk(TPosition::VECCALC, 512U, 512U);
        LocalTensor<int32_t> ubAcc(TPosition::VECCALC, 2560U, 512U);
        LocalTensor<float> ubF32(TPosition::VECCALC, 4608U, 512U);
        LocalTensor<bfloat16_t> ubOut(TPosition::VECCALC, 6656U, 512U);
        LocalTensor<int32_t> ubAll(TPosition::VECCALC, 8192U, 16384U);

        DataCopyPad(ubCh, channelGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        if (scalarTk) {
            DataCopyPad(ubTk, tokenGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        } else {
            DataCopy(ubTk, tokenGm[m0], myM);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const float chVal = ubCh.GetValue(0);
        if (scalarTk) {
            Duplicate(ubTk, chVal * ubTk.GetValue(0), myM);
        } else {
            Muls(ubTk, ubTk, chVal, myM);
        }
        PipeBarrier<PIPE_V>();

        SyncAllAicToAllAiv_Aiv();

        DataCopy(ubAll, partialGm[m0],
                 DataCopyParams{static_cast<uint16_t>(kParts), static_cast<uint16_t>(myM >> 3U),
                                static_cast<uint16_t>((slotStride - myM) >> 3U), 0U});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (kParts >= 4U) {
            uint32_t i = 4U;
            for (; i + 3U < kParts; i += 4U) {
                Add(ubAll[0], ubAll[0], ubAll[(i + 0U) * myM], myM);
                Add(ubAll[myM], ubAll[myM], ubAll[(i + 1U) * myM], myM);
                Add(ubAll[2U * myM], ubAll[2U * myM], ubAll[(i + 2U) * myM], myM);
                Add(ubAll[3U * myM], ubAll[3U * myM], ubAll[(i + 3U) * myM], myM);
                PipeBarrier<PIPE_V>();
            }
            for (; i < kParts; ++i) {
                Add(ubAll[0], ubAll[0], ubAll[i * myM], myM);
                PipeBarrier<PIPE_V>();
            }
            Add(ubAll[0], ubAll[0], ubAll[myM], myM);
            Add(ubAll[2U * myM], ubAll[2U * myM], ubAll[3U * myM], myM);
            PipeBarrier<PIPE_V>();
            Add(ubAcc, ubAll[0], ubAll[2U * myM], myM);
        } else {
            for (uint32_t i = 1U; i < kParts; ++i) {
                Add(ubAll[0], ubAll[0], ubAll[i * myM], myM);
                PipeBarrier<PIPE_V>();
            }
            DataCopy(ubAcc, ubAll[0], myM);
        }
        PipeBarrier<PIPE_V>();

        Cast(ubF32, ubAcc, RoundMode::CAST_NONE, myM);
        PipeBarrier<PIPE_V>();
        Mul(ubF32, ubF32, ubTk, myM);
        PipeBarrier<PIPE_V>();
        Cast(ubOut, ubF32, RoundMode::CAST_RINT, myM);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[m0], ubOut, myM);
    }
}

template <bool TX1>
__aicore__ inline void RunBigKRepackX2(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
    GM_ADDR out, GM_ADDR partials, GM_ADDR tiling)
{
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    __gm__ const CoreTilingSlot* td = nullptr;
    if ASCEND_IS_AIC {
        td = GetAicTilingSlot(tiling, blkIdx);
    } else {
        td = GetAivTilingSlot(tiling, blkIdx);
    }
    const bool statL1B = (td->subMode & 1U) != 0U;
    const bool preferZStrip = (td->subMode & 2U) != 0U;

    if (!statL1B) {

        if ASCEND_IS_AIC {
            InitAicState();
            const uint32_t kp = blkIdx;
            const uint32_t M = td->m;
            const uint32_t K = td->k;
            const uint32_t m16 = td->m16;
            const uint32_t m32 = Align32(M, 32U);
            const uint32_t mAlign = TX1 ? m32 : m16;
            const uint32_t n32 = td->n32;
            const uint32_t kParts = td->kParts;
            const uint32_t kUnit = td->kUnit;
            const uint32_t baseK = td->baseK;
            const uint32_t slabK = td->slabK;
            const uint32_t nL1Slots = td->nL1Slots;
            const uint32_t rowStride = td->rowStride;
            const uint32_t slotStride = td->slotStride;
            const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
            const uint32_t atomGroups = td->useAtomic;
            const bool useAtomic = (atomGroups > 0U);
            GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

            uint32_t kStart = 0U, myK = 0U;
            ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

            if (myK > 0U) {
                GlobalTensor<int8_t> aGm, bPadGm;
                GlobalTensor<int32_t> pGm;
                aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
                bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                    x2PadBase + static_cast<uint64_t>(kp) * 2ULL * x2PadSlotBytes));
                pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

                const uint32_t l1ASize = Align32(mAlign * slabK, 512U);
                const uint32_t l1BSize = Align32(n32 * slabK, 512U);
                const uint32_t l1Stride = l1ASize + l1BSize;

                LocalTensor<int8_t> l0A[2] = {
                    LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                    LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
                };
                LocalTensor<int8_t> l0B[2] = {
                    LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                    LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
                };
                LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 32768U);

                const uint32_t numSlabs = (myK + slabK - 1U) / slabK;

                {
                    LocalTensor<int8_t> l1A(TPosition::A1, 0U, l1ASize);
                    LocalTensor<int8_t> l1B(TPosition::B1, l1ASize, l1BSize);
                    const uint16_t d0 = static_cast<uint16_t>(Min(slabK, myK));
                    const uint16_t d0_32 = Align16U(d0, 32U);
                    LoadX1TileToL1<TX1>(l1A, aGm, 0U, kStart, M, d0, M, K, preferZStrip);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                    CrossCoreWaitFlag(8);
                    if (n32 == 32U) {
                        DataCopy(l1B, bPadGm[0], DataCopyParams{1U, d0_32, 0U, 0U});
                    } else {
                        Nd2NzParams pB{1U, d0, static_cast<uint16_t>(n32), 0U, static_cast<uint16_t>(n32), d0_32, 1U, 0U};
                        DataCopy(l1B, bPadGm[0], pB);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                    if (numSlabs > 2U) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }
                }

                const bool smallFractals = ((m16 >> 4U) * (n32 >> 4U)) < 10U;
                uint32_t subStepGlobal = 0U;
                const uint32_t totalSubSteps = (myK + baseK - 1U) / baseK;

                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    const uint32_t l1Slot = s % nL1Slots;
                    const uint32_t evSlot = s & 3U;
                    const uint32_t l1Off = l1Slot * l1Stride;
                    LocalTensor<int8_t> l1A(TPosition::A1, l1Off, l1ASize);
                    LocalTensor<int8_t> l1B(TPosition::B1, l1Off + l1ASize, l1BSize);

                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t slabDepth32 = Align32(slabDepth, 32U);
                    const uint32_t subCount = (slabDepth + baseK - 1U) / baseK;

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRel = sub * baseK;
                        const uint32_t curK = Min(baseK, slabDepth - kRel);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(evSlot));
                        }
                        LoadL1AToL0A<TX1>(l0A[l0Slot], l1A, m16, m32, slabDepth32, kRel, curK);
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + evSlot));
                        }
                        LoadL1BToL0B<false>(l0B[l0Slot], l1B, td->n16, n32, slabDepth32, kRel, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);
                        if (sub + 1U == subCount && (s + nL1Slots < numSlabs)) {
                            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                        }

                        if (sub == 0U && (s + 1U < numSlabs)) {
                            const uint32_t pf = s + 1U;
                            const uint32_t pfL1 = pf % nL1Slots;
                            const uint32_t pfEv = pf & 3U;
                            const uint32_t pfOff = pfL1 * l1Stride;
                            LocalTensor<int8_t> pfA(TPosition::A1, pfOff, l1ASize);
                            LocalTensor<int8_t> pfB(TPosition::B1, pfOff + l1ASize, l1BSize);
                            if (pf >= nL1Slots) {
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfL1));
                            }
                            const uint32_t kOff = kStart + pf * slabK;
                            const uint16_t pfDepth = static_cast<uint16_t>(Min(slabK, myK - pf * slabK));
                            const uint16_t pfDepth32 = Align16U(pfDepth, 32U);
                            LoadX1TileToL1<TX1>(pfA, aGm, 0U, kOff, M, pfDepth, M, K, preferZStrip);
                            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfEv));

                            CrossCoreWaitFlag(8);
                            if (n32 == 32U) {
                                DataCopy(pfB, bPadGm[(pf & 1U) * x2PadSlotBytes], DataCopyParams{1U, pfDepth32, 0U, 0U});
                            } else {
                                Nd2NzParams pB{1U, pfDepth, static_cast<uint16_t>(n32), 0U, static_cast<uint16_t>(n32), pfDepth32, 1U, 0U};
                                DataCopy(pfB, bPadGm[(pf & 1U) * x2PadSlotBytes], pB);
                            }
                            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfEv));
                            if (pf + 2U < numSlabs) {
                                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (smallFractals && subStepGlobal > 0U && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = static_cast<uint16_t>(M);
                        mm.n = static_cast<uint16_t>(n32);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (subStepGlobal == 0U);
                        Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }
                }

                if (smallFractals) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

                const uint32_t fxN = (useAtomic && m16 * rowStride <= 32768U) ? rowStride : td->n16;
                FixpipeParamsV220 fx{};
                fx.mSize = static_cast<uint16_t>(M);
                fx.nSize = static_cast<uint16_t>(fxN);
                fx.srcStride = static_cast<uint16_t>(m16);
                fx.dstStride = rowStride;
                fx.ndNum = 1U;
                if (useAtomic) {
                    CrossCoreWaitFlag(10);
                    SetAtomicAdd<int32_t>();
                    const uint32_t aSlot = (atomGroups > 1U) ? (kp % atomGroups) : 0U;
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(aSlot) * slotStride], l0C, fx);
                    SetAtomicNone();
                } else {
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[static_cast<uint64_t>(kp) * slotStride], l0C, fx);
                }
            } else if (useAtomic) {
                CrossCoreWaitFlag(10);
            }
            SyncAllAicToAllAiv_Aic();
            return;
        }

        if ASCEND_IS_AIV {
            InitAivState();
            const uint32_t aivIdx = blkIdx;
            const uint32_t M = td->m;
            const uint32_t N = td->n;
            const uint32_t K = td->k;
            const uint32_t n32 = td->n32;
            const uint32_t kParts = td->kParts;
            const uint32_t kUnit = td->kUnit;
            const uint32_t slabK = td->slabK;
            const uint32_t rowStride = td->rowStride;
            const uint32_t slotStride = td->slotStride;
            const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
            const uint32_t usedAic = td->usedAic;
            const bool useAtomic = (td->useAtomic != 0U);
            GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

            const uint32_t kp = aivIdx >> 1U;
            const uint32_t peer = aivIdx & 1U;
            const uint32_t aivNum = usedAic * 2U;

            uint32_t kStart = 0U, myK = 0U;
            ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

            if (myK > 0U) {
                GlobalTensor<int8_t> bSrcGm, bPadGm;
                bSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
                bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                    x2PadBase + static_cast<uint64_t>(kp) * 2ULL * x2PadSlotBytes));

                const uint32_t numSlabs = (myK + slabK - 1U) / slabK;

                if (N == 16U && (myK & 31U) == 0U && (slabK & 31U) == 0U) {
                    constexpr uint32_t CHUNK_R = 1024U;
                    LocalTensor<int8_t> ubEven(TPosition::VECCALC, 256U, CHUNK_R * 16U);
                    LocalTensor<int8_t> ubOdd(TPosition::VECCALC, 33024U, CHUNK_R * 16U);
                    LocalTensor<int8_t> ubOut(TPosition::VECCALC, 65536U, CHUNK_R * 32U);

                    for (uint32_t s = 0U; s < numSlabs; ++s) {
                        if (s >= 2U) {
                            CrossCoreWaitFlag(9);
                        }
                        const uint32_t slabKOff = kStart + s * slabK;
                        const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                        const uint32_t half0 = (slabDepth >> 1U) & ~15U;
                        const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                        const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                        const uint32_t l2Off = (s & 1U) * x2PadSlotBytes;

                        for (uint32_t rCur = 0U; rCur < myRows; rCur += CHUNK_R) {
                            const uint32_t bCur = Min(CHUNK_R, myRows - rCur);
                            const uint32_t inBytes = bCur * 16U;
                            const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0 + rCur) * 16U;
                            DataCopy(ubEven, bSrcGm[srcOff], inBytes);
                            DataCopyPad(ubOdd, bSrcGm[srcOff + 16ULL], {1U, inBytes - 16U, 0U, 0U, 0U},
                                        DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                            const uint8_t reps = static_cast<uint8_t>(bCur >> 4U);
                            Copy(ubOut.ReinterpretCast<uint32_t>(), ubEven.ReinterpretCast<uint32_t>(),
                                 64U, reps, {2U, 1U, 16U, 8U});
                            Copy(ubOut[32U].ReinterpretCast<uint32_t>(), ubOdd.ReinterpretCast<uint32_t>(),
                                 64U, reps, {2U, 1U, 16U, 8U});
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                            DataCopy(bPadGm[l2Off + (myR0 + rCur) * 32U], ubOut, bCur * 32U);
                            if (rCur + CHUNK_R < myRows || s + 1U < numSlabs) {
                                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                            }
                        }
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                    }
                } else {
                    const uint32_t batchR = (n32 <= 64U) ? 256U : 64U;
                    const uint32_t nU32 = N >> 2U;
                    const uint32_t n32U32 = n32 >> 2U;

                    LocalTensor<uint32_t> ubOff(TPosition::VECCALC, 0U, 8192U);
                    LocalTensor<int32_t> ubOffI32(TPosition::VECCALC, 0U, 8192U);
                    LocalTensor<int8_t> ubIn[2] = {
                        LocalTensor<int8_t>(TPosition::VECCALC, 33024U, 32512U),
                        LocalTensor<int8_t>(TPosition::VECCALC, 65792U, 32512U),
                    };
                    LocalTensor<int8_t> ubOut[2] = {
                        LocalTensor<int8_t>(TPosition::VECCALC, 98432U, 32640U),
                        LocalTensor<int8_t>(TPosition::VECCALC, 131200U, 32640U),
                    };

                    for (uint32_t j = 0U; j < n32U32; ++j) {
                        ubOff.SetValue(j, (j < nU32) ? (j << 2U) : (((j - nU32) % nU32) << 2U));
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    for (uint32_t step = 1U; step < batchR; step <<= 1U) {
                        Adds(ubOffI32[step * n32U32], ubOffI32, static_cast<int32_t>(step * N), step * n32U32);
                        PipeBarrier<PIPE_V>();
                    }

                    for (uint32_t s = 0U; s < numSlabs; ++s) {
                        if (s >= 2U) {
                            CrossCoreWaitFlag(9);
                        }
                        const uint32_t slabKOff = kStart + s * slabK;
                        const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                        const uint32_t half0 = (slabDepth >= 16U) ? ((slabDepth >> 1U) & ~7U) : slabDepth;
                        const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                        const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                        const uint32_t l2Off = (s & 1U) * x2PadSlotBytes;

                        if (myRows > 0U) {
                            const uint32_t nBatches = (myRows + batchR - 1U) / batchR;
                            {
                                const uint32_t b0 = Min(batchR, myRows);
                                const uint32_t inB0 = b0 * N;
                                const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0) * N;
                                if ((inB0 & 31U) == 0U) {
                                    DataCopy(ubIn[0], bSrcGm[srcOff], inB0);
                                } else {
                                    DataCopyPad(ubIn[0], bSrcGm[srcOff], {1U, inB0, 0U, 0U, 0U},
                                                DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                                }
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            }

                            for (uint32_t bi = 0U; bi < nBatches; ++bi) {
                                const uint32_t slot = bi & 1U;
                                const uint32_t nxt = slot ^ 1U;
                                if (bi + 1U < nBatches) {
                                    if (bi >= 1U) {
                                        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                                    }
                                    const uint32_t rNext = (bi + 1U) * batchR;
                                    const uint32_t bNext = Min(batchR, myRows - rNext);
                                    const uint32_t inBN = bNext * N;
                                    const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0 + rNext) * N;
                                    if ((inBN & 31U) == 0U) {
                                        DataCopy(ubIn[nxt], bSrcGm[srcOff], inBN);
                                    } else {
                                        DataCopyPad(ubIn[nxt], bSrcGm[srcOff], {1U, inBN, 0U, 0U, 0U},
                                                    DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                                    }
                                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                                }

                                const uint32_t rCur = bi * batchR;
                                const uint32_t bCur = Min(batchR, myRows - rCur);
                                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                                if (bi >= 2U) {
                                    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                                }
                                Gather(ubOut[slot].ReinterpretCast<uint32_t>(),
                                       ubIn[slot].ReinterpretCast<uint32_t>(),
                                       ubOff, 0U, bCur * n32U32);
                                if (bi + 2U < nBatches) {
                                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                                }
                                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                                DataCopy(bPadGm[l2Off + (myR0 + rCur) * n32], ubOut[slot], bCur * n32);
                                if (bi + 2U < nBatches) {
                                    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                                }
                            }
                            if (s + 1U < numSlabs) {
                                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            }
                        }
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();

            if (useAtomic) {
                PreZeroAccumAiv(partials, M, rowStride, slotStride, td->useAtomic, aivIdx, aivNum);
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
                CrossCoreWaitFlag(14);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
            }
        }
    }

    if (statL1B) {
    if ASCEND_IS_AIC {
        InitAicState();
        const uint32_t kp = blkIdx;
        const uint32_t M = td->m;
        const uint32_t K = td->k;
        const uint32_t n32 = td->n32;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t baseK = td->baseK;
        const uint32_t slabK = td->slabK;
        const uint32_t mStrip = td->tileM;
        const uint32_t nL1Slots = td->nL1Slots;
        const uint32_t rowStride = td->rowStride;
        const uint32_t slotStride = td->slotStride;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            const uint32_t padSlotsPerCore = (nL1Slots == 1U) ? 1U : 2U;
            GlobalTensor<int8_t> aGm, bPadGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * padSlotsPerCore * x2PadSlotBytes));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t l1BBytes = Align32(slabK * n32, 512U);
            const uint32_t stripAlign = TX1 ? Align32(mStrip, 32U) : Align32(mStrip, 16U);
            const uint32_t l1ASlotBytes = Align32(stripAlign * slabK, 512U);
            const uint32_t numMStrips = (M + mStrip - 1U) / mStrip;
            const uint32_t numSlabs = (myK + slabK - 1U) / slabK;
            const bool keepDualL0C = (numMStrips <= 2U && numSlabs > 1U);

            uint32_t totalSubStepsAll = 0U;
            for (uint32_t ks = 0U; ks < numSlabs; ++ks) {
                const uint32_t curSK = Min(slabK, myK - ks * slabK);
                totalSubStepsAll += numMStrips * ((curSK + baseK - 1U) / baseK);
            }

            LocalTensor<int8_t> l1B(TPosition::B1, 0U, l1BBytes);
            LocalTensor<int8_t> l1A[2] = {
                LocalTensor<int8_t>(TPosition::A1, l1BBytes, l1ASlotBytes),
                LocalTensor<int8_t>(TPosition::A1, l1BBytes + l1ASlotBytes, l1ASlotBytes)
            };
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 16384U),
                LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
            };

            const uint32_t totalStrips = numSlabs * numMStrips;
            {
                const uint32_t curM0 = Min(mStrip, M);
                const uint32_t sk0 = Min(slabK, myK);
                LoadX1TileToL1<TX1>(l1A[0], aGm, 0U, kStart, curM0, sk0, M, K, preferZStrip);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }

            uint32_t subStepGlobal = 0U;
            uint32_t gStrip = 0U;
            for (uint32_t ks = 0U; ks < numSlabs; ++ks) {
                const uint32_t curSlabK = Min(slabK, myK - ks * slabK);
                const uint32_t curSlabK32 = Align32(curSlabK, 32U);
                const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;

                CrossCoreWaitFlag(8);
                if (n32 == 32U) {
                    DataCopy(l1B, bPadGm[(ks & 1U) * x2PadSlotBytes],
                             DataCopyParams{1U, static_cast<uint16_t>(curSlabK32), 0U, 0U});
                } else {
                    Nd2NzParams pB{1U, static_cast<uint16_t>(curSlabK), static_cast<uint16_t>(n32), 0U,
                                   static_cast<uint16_t>(n32), static_cast<uint16_t>(curSlabK32), 1U, 0U};
                    DataCopy(l1B, bPadGm[(ks & 1U) * x2PadSlotBytes], pB);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                if (ks + 2U < numSlabs) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }

                for (uint32_t ms = 0U; ms < numMStrips; ++ms, ++gStrip) {
                    const uint32_t mOff = ms * mStrip;
                    const uint32_t curM = Min(mStrip, M - mOff);
                    const uint32_t curM16 = Align32(curM, 16U);
                    const uint32_t curM32 = Align32(curM, 32U);
                    const bool smallFractals = ((curM16 >> 4U) * (n32 >> 4U)) < 10U;
                    const uint32_t l1Slot = gStrip & 1U;
                    const uint32_t nxtSlot = l1Slot ^ 1U;
                    const uint32_t l0CSlot = keepDualL0C ? ms : (gStrip & 1U);
                    const event_t evC = static_cast<event_t>(l0CSlot);

                    if (gStrip + 1U < totalStrips) {
                        const uint32_t nxtG = gStrip + 1U;
                        const uint32_t nxtKs = nxtG / numMStrips;
                        const uint32_t nxtMs = nxtG % numMStrips;
                        const uint32_t mOffN = nxtMs * mStrip;
                        const uint32_t curMN = Min(mStrip, M - mOffN);
                        const uint32_t kOffN = kStart + nxtKs * slabK;
                        const uint32_t curSKN = Min(slabK, myK - nxtKs * slabK);
                        if (nxtG >= 2U) {
                            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(nxtSlot));
                        }
                        LoadX1TileToL1<TX1>(l1A[nxtSlot], aGm, mOffN, kOffN, curMN, curSKN, M, K, preferZStrip);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(nxtSlot));
                    }

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRel = sub * baseK;
                        const uint32_t curK = Min(baseK, curSlabK - kRel);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        LoadL1AToL0A<TX1>(l0A[l0Slot], l1A[l1Slot], curM16, curM32, curSlabK32, kRel, curK);
                        if (ms == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                        }
                        LoadL1BToL0B<false>(l0B[l0Slot], l1B, td->n16, n32, curSlabK32, kRel, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);
                        if (sub + 1U == subCount) {
                            if (gStrip + 2U < totalStrips) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                            }
                            if (ms + 1U == numMStrips && ks + 1U < numSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (!keepDualL0C && sub == 0U && gStrip >= 2U) {
                            WaitFlag<HardEvent::FIX_M>(evC);
                        }
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = static_cast<uint16_t>(curM);
                        mm.n = static_cast<uint16_t>(n32);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = keepDualL0C ? (ks == 0U && sub == 0U) : (sub == 0U);
                        Mmad(l0C[l0CSlot], l0A[l0Slot], l0B[l0Slot], mm);
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        if (subStepGlobal + 2U < totalSubStepsAll) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }

                    if (!keepDualL0C || (ks + 1U == numSlabs)) {
                        if (smallFractals) {
                            PipeBarrier<PIPE_M>();
                        }
                        SetFlag<HardEvent::M_FIX>(evC);
                        WaitFlag<HardEvent::M_FIX>(evC);

                        FixpipeParamsV220 fx{};
                        fx.mSize = static_cast<uint16_t>(curM);
                        fx.nSize = static_cast<uint16_t>((curM16 * rowStride <= 16384U) ? rowStride : td->n16);
                        fx.srcStride = static_cast<uint16_t>(curM16);
                        fx.dstStride = rowStride;
                        fx.ndNum = 1U;
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            pGm[static_cast<uint64_t>(kp) * slotStride + static_cast<uint64_t>(mOff) * rowStride],
                            l0C[l0CSlot], fx);
                        if (!keepDualL0C && gStrip + 2U < totalStrips) {
                            SetFlag<HardEvent::FIX_M>(evC);
                        }
                    }
                }
            }
        }
        SyncAllAicToAllAiv_Aic();
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t aivIdx = blkIdx;
        const uint32_t N = td->n;
        const uint32_t K = td->k;
        const uint32_t n32 = td->n32;
        const uint32_t kParts = td->kParts;
        const uint32_t kUnit = td->kUnit;
        const uint32_t slabK = td->slabK;
        const uint32_t x2PadSlotBytes = td->x2PadSlotBytes;
        GM_ADDR x2PadBase = partials + td->x2PadBaseBytes;

        const uint32_t kp = aivIdx >> 1U;
        const uint32_t peer = aivIdx & 1U;

        uint32_t kStart = 0U, myK = 0U;
        ComputeKSlice(K, kUnit, kParts, kp, kStart, myK);

        if (myK > 0U) {
            const uint32_t slotsPerCore = (td->nL1Slots == 1U) ? 1U : 2U;
            GlobalTensor<int8_t> bSrcGm, bPadGm;
            bSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                x2PadBase + static_cast<uint64_t>(kp) * slotsPerCore * x2PadSlotBytes));

            const uint32_t numSlabs = (myK + slabK - 1U) / slabK;

            if ((N & 31U) == 16U && (myK & 31U) == 0U && (slabK & 31U) == 0U) {
                const uint32_t chunkR = (16384U / n32) & ~15U;
                const uint16_t b32 = static_cast<uint16_t>(n32 >> 5U);
                const uint16_t srcStr = static_cast<uint16_t>(b32 - 1U);
                LocalTensor<int8_t> ubEven[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 256U, 16128U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 65792U, 16128U)
                };
                LocalTensor<int8_t> ubOdd[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 16640U, 16128U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 82176U, 16128U)
                };
                LocalTensor<int8_t> ubOut[2] = {
                    LocalTensor<int8_t>(TPosition::VECCALC, 32768U, 32768U),
                    LocalTensor<int8_t>(TPosition::VECCALC, 98304U, 32768U)
                };

                for (uint32_t s = 0U; s < numSlabs; ++s) {
                    if (s >= 2U) {
                        CrossCoreWaitFlag(9);
                    }
                    const uint32_t slabKOff = kStart + s * slabK;
                    const uint32_t slabDepth = Min(slabK, myK - s * slabK);
                    const uint32_t half0 = (slabDepth >> 1U) & ~15U;
                    const uint32_t myR0 = (peer == 0U) ? 0U : half0;
                    const uint32_t myRows = (peer == 0U) ? half0 : (slabDepth - half0);
                    const uint32_t l2Off = (s & 1U) * x2PadSlotBytes;

                    if (myRows > 0U) {
                        const uint32_t nBatches = (myRows + chunkR - 1U) / chunkR;
                        {
                            const uint32_t b0 = Min(chunkR, myRows);
                            const uint32_t inB0 = b0 * N;
                            const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0) * N;
                            DataCopy(ubEven[0], bSrcGm[srcOff], inB0);
                            DataCopyPad(ubOdd[0], bSrcGm[srcOff + N], {1U, inB0 - N, 0U, 0U, 0U},
                                        DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        }

                        for (uint32_t bi = 0U; bi < nBatches; ++bi) {
                            const uint32_t slot = bi & 1U;
                            const uint32_t nxt = slot ^ 1U;
                            if (bi + 1U < nBatches) {
                                if (bi >= 1U) {
                                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nxt));
                                }
                                const uint32_t rNext = (bi + 1U) * chunkR;
                                const uint32_t bNext = Min(chunkR, myRows - rNext);
                                const uint32_t inBN = bNext * N;
                                const uint64_t srcOff = static_cast<uint64_t>(slabKOff + myR0 + rNext) * N;
                                DataCopy(ubEven[nxt], bSrcGm[srcOff], inBN);
                                DataCopyPad(ubOdd[nxt], bSrcGm[srcOff + N], {1U, inBN - N, 0U, 0U, 0U},
                                            DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nxt));
                            }

                            const uint32_t rCur = bi * chunkR;
                            const uint32_t bCur = Min(chunkR, myRows - rCur);
                            const uint16_t pairs = static_cast<uint16_t>(bCur >> 1U);
                            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                            if (bi >= 2U) {
                                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                            }
                            DataCopy(ubOut[slot], ubEven[slot], DataCopyParams{pairs, b32, srcStr, b32});
                            DataCopy(ubOut[slot][n32], ubOdd[slot], DataCopyParams{pairs, b32, srcStr, b32});
                            if (bi + 2U < nBatches) {
                                SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                            }
                            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
                            DataCopy(bPadGm[l2Off + (myR0 + rCur) * n32], ubOut[slot], bCur * n32);
                            if (bi + 2U < nBatches) {
                                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                            }
                        }
                        if (s + 1U < numSlabs) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        }
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    }

    if ASCEND_IS_AIV {
        EpilogueReduceRowsNN<true>(scale, pertokenScale, out, partials,
                                   td->m, td->n, td->kParts, td->rowStride, td->slotStride, td->usedAic,
                                   td->outputRowGrain, td->channelScaleCount, td->tokenScaleCount,
                                   statL1B ? 0U : td->useAtomic, false, true);
    }
}

}

#endif
