#ifndef QBM_STREAM_CV_H
#define QBM_STREAM_CV_H

namespace NsQuantBatchMatMulV3 {

__aicore__ inline void ComputeBalancedRange(uint32_t totalLen, uint32_t grain, uint32_t usedAic,
                                            uint32_t coreIdx, uint32_t& start, uint32_t& len)
{
    const uint32_t totalUnits = (totalLen + grain - 1U) / grain;
    const uint32_t baseU = totalUnits / usedAic;
    const uint32_t remU = totalUnits % usedAic;
    start = (coreIdx * baseU + Min(coreIdx, remU)) * grain;
    if (start >= totalLen) {
        start = totalLen;
        len = 0U;
    } else {
        const uint32_t end = start + (baseU + (coreIdx < remU ? 1U : 0U)) * grain;
        len = Min(totalLen, end) - start;
    }
}

__aicore__ inline void AivRepackToDirectNz(
    const GlobalTensor<int8_t>& srcGm, const GlobalTensor<int8_t>& l2DstGm,
    LocalTensor<int8_t>& ubIn0, LocalTensor<int8_t>& ubIn1,
    LocalTensor<int8_t>& ubNz0, LocalTensor<int8_t>& ubNz1,
    uint32_t k0, uint32_t myK, uint32_t colOff, uint32_t curSuper, uint32_t fullLD, uint32_t fullK)
{
    constexpr uint32_t BATCH_K = 64U;
    const uint32_t nC0 = curSuper >> 5U;
    const uint32_t c0Bytes = fullK * 32U;
    const uint16_t srcBlkLen = static_cast<uint16_t>(curSuper >> 5U);
    const uint16_t srcStr = static_cast<uint16_t>((fullLD - curSuper) >> 5U);

    const uint16_t ubPadStr = 1U;
    const uint16_t ubRowBlks = static_cast<uint16_t>(srcBlkLen + ubPadStr);
    const CopyRepeatParams cp{1U, ubRowBlks, 8U, static_cast<uint16_t>(8U * ubRowBlks)};
    const uint32_t nBatches = (myK + BATCH_K - 1U) / BATCH_K;

    if (nBatches == 0U || nC0 == 0U) {
        return;
    }
    {
        const uint16_t bk0 = static_cast<uint16_t>(Min(BATCH_K, myK));
        DataCopy(ubIn0, srcGm[static_cast<uint64_t>(k0) * fullLD + colOff],
                 DataCopyParams{bk0, srcBlkLen, srcStr, ubPadStr});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    }
    for (uint32_t bi = 0U; bi < nBatches; ++bi) {
        const uint32_t slot = bi & 1U;
        const uint32_t nxt = slot ^ 1U;
        const event_t evCur = static_cast<event_t>(4U + slot);
        const event_t evNxt = static_cast<event_t>(4U + nxt);
        LocalTensor<int8_t>& ubCur = (slot == 0U) ? ubIn0 : ubIn1;
        LocalTensor<int8_t>& ubNxt = (nxt == 0U) ? ubIn0 : ubIn1;
        LocalTensor<int8_t>& nzCur = (slot == 0U) ? ubNz0 : ubNz1;
        if (bi + 1U < nBatches) {
            if (bi >= 1U) {
                WaitFlag<HardEvent::V_MTE2>(evNxt);
            }
            const uint32_t rNxt = (bi + 1U) * BATCH_K;
            const uint16_t bkN = static_cast<uint16_t>(Min(BATCH_K, myK - rNxt));
            DataCopy(ubNxt, srcGm[static_cast<uint64_t>(k0 + rNxt) * fullLD + colOff],
                     DataCopyParams{bkN, srcBlkLen, srcStr, ubPadStr});
            SetFlag<HardEvent::MTE2_V>(evNxt);
        }
        const uint32_t rCur = bi * BATCH_K;
        const uint32_t bkC = Min(BATCH_K, myK - rCur);
        WaitFlag<HardEvent::MTE2_V>(evCur);
        if (bi >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(evCur);
        }
        const uint8_t reps = static_cast<uint8_t>(bkC >> 3U);
        const uint32_t stripBytes = bkC * 32U;
        for (uint32_t c = 0U; c < nC0; ++c) {
            Copy(nzCur[c * stripBytes].ReinterpretCast<uint32_t>(),
                 ubCur[c * 32U].ReinterpretCast<uint32_t>(),
                 64U, reps, cp);
        }
        if (bi + 2U < nBatches) {
            SetFlag<HardEvent::V_MTE2>(evCur);
        }
        SetFlag<HardEvent::V_MTE3>(evCur);
        WaitFlag<HardEvent::V_MTE3>(evCur);

        DataCopyParams pOut{static_cast<uint16_t>(nC0), static_cast<uint16_t>(bkC), 0U,
                            static_cast<uint16_t>((c0Bytes - stripBytes) >> 5U)};
        DataCopy(l2DstGm[static_cast<uint64_t>(k0 + rCur) * 32ULL], nzCur, pOut);
        if (bi + 2U < nBatches) {
            SetFlag<HardEvent::MTE3_V>(evCur);
        }
    }
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
}

template <bool TX1, bool TX2>
__aicore__ inline void RunBigMResidentB(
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

    const uint32_t M = td->m;
    const uint32_t N = td->n;
    const uint32_t K = td->k;
    const uint32_t K32 = Align32(K, 32U);
    const uint32_t n16 = td->n16;
    const uint32_t n32 = td->n32;
    const uint32_t nAlign = TX2 ? n16 : n32;
    const uint32_t tileM = td->tileM;
    const uint32_t cTileM = (td->tileN > 0U && td->tileN < tileM) ? td->tileN : tileM;
    const uint32_t baseK = td->baseK;
    const uint32_t slabK = (td->slabK > 0U && td->slabK < K) ? td->slabK : K;
    const uint32_t slabK32 = Align32(slabK, 32U);
    const uint32_t nL1Slots = td->nL1Slots;
    const uint32_t ringSlots = td->ringSlots;
    const uint32_t rowStride = td->rowStride;
    const uint32_t slotStride = td->slotStride;
    const uint32_t aicRingStride = td->aicRingStride;
    const uint32_t usedAic = td->usedAic;
    const bool l0BResident = (td->subMode & 1U) != 0U;
    const bool preferZStrip = (td->subMode & 2U) != 0U;
    const bool repackX2 = (!TX2 && ((td->subMode & 4U) != 0U));
    const bool splitKSubM = (TX1 && l0BResident && ((td->subMode & 8U) != 0U));
    const bool splitSubM = (!splitKSubM && TX1 && l0BResident && cTileM < tileM &&
                            (Align32(cTileM, 16U) * nAlign <= 16384U));

    const uint32_t partGrain = (td->kUnit >= 64U) ? td->kUnit : 64U;
    const uint32_t numKSlabs = (K + slabK - 1U) / slabK;

    if ASCEND_IS_AIC {
        InitAicState();
        if (blkIdx >= usedAic) {
            return;
        }
        uint32_t mStart = 0U, myM = 0U;
        ComputeBalancedRange(M, partGrain, usedAic, blkIdx, mStart, myM);
        if (myM == 0U) {
            if (repackX2) {
                CrossCoreWaitFlag(11);
            }
            return;
        }
        const uint32_t myTiles = (myM + tileM - 1U) / tileM;
        const uint32_t totalSlabs = myTiles * numKSlabs;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> pGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

        const uint32_t l1BBytes = Align32(nAlign * K32, 512U);
        const uint32_t tileMAlign = TX1 ? Align32(tileM, 32U) : Align32(tileM, 16U);
        const uint32_t l1ASize = Align32(tileMAlign * slabK32, 512U);
        const uint32_t l1ABase = l0BResident ? 0U : l1BBytes;

        LocalTensor<int8_t> l0A[2] = {
            LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
            LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
        };
        LocalTensor<int8_t> l0B[2] = {
            LocalTensor<int8_t>(TPosition::B2, 0U, l0BResident ? 65536U : 32768U),
            LocalTensor<int8_t>(TPosition::B2, l0BResident ? 0U : 32768U, 32768U)
        };
        const bool dualL0C = (Align32(cTileM, 16U) * nAlign <= 16384U);
        const uint32_t locBufs = dualL0C ? 2U : 1U;
        LocalTensor<int32_t> l0C[2] = {
            LocalTensor<int32_t>(TPosition::CO1, 0U, dualL0C ? 16384U : 32768U),
            LocalTensor<int32_t>(TPosition::CO1, dualL0C ? 65536U : 0U, 16384U)
        };

        const uint32_t preN = Min(nL1Slots, totalSlabs);
        if (repackX2 && l0BResident) {

            const bool fitTailL1B = (preN * l1ASize + l1BBytes <= 524288U);
            const uint32_t earlyPre = fitTailL1B ? preN : (preN > 0U ? (preN - 1U) : 0U);
            const uint32_t tmpL1BOff = fitTailL1B ? (524288U - l1BBytes) : (earlyPre * l1ASize);
            for (uint32_t gs = 0U; gs < earlyPre; ++gs) {
                LocalTensor<int8_t> l1A(TPosition::A1, gs * l1ASize, l1ASize);
                const uint32_t t = gs / numKSlabs;
                const uint32_t ksSlab = gs % numKSlabs;
                const uint32_t mOff = mStart + t * tileM;
                const uint32_t curM = Min(tileM, mStart + myM - mOff);
                const uint32_t kOff = ksSlab * slabK;
                const uint32_t curSK = Min(slabK, K - kOff);
                LoadX1TileToL1<TX1>(l1A, aGm, mOff, kOff, curM, curSK, M, K, preferZStrip);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(gs));
            }

            GlobalTensor<int8_t> bPadGm;
            bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                partials + td->x2PadBaseBytes + static_cast<uint64_t>(blkIdx) * td->x2PadSlotBytes));
            LocalTensor<int8_t> l1B(TPosition::B1, tmpL1BOff, l1BBytes);
            CrossCoreWaitFlag(11);
            DataCopy(l1B, bPadGm, K32 * 32U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
            LoadL1BToL0B<TX2>(l0B[0], l1B, n16, n32, K32, 0U, K);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);

            for (uint32_t gs = earlyPre; gs < preN; ++gs) {
                LocalTensor<int8_t> l1A(TPosition::A1, gs * l1ASize, l1ASize);
                const uint32_t t = gs / numKSlabs;
                const uint32_t ksSlab = gs % numKSlabs;
                const uint32_t mOff = mStart + t * tileM;
                const uint32_t curM = Min(tileM, mStart + myM - mOff);
                const uint32_t kOff = ksSlab * slabK;
                const uint32_t curSK = Min(slabK, K - kOff);
                LoadX1TileToL1<TX1>(l1A, aGm, mOff, kOff, curM, curSK, M, K, preferZStrip);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(gs));
            }
        } else {

            LocalTensor<int8_t> l1B(TPosition::B1, 0U, l1BBytes);
            LoadX2TileToL1<TX2>(l1B, bGm, 0U, 0U, K, N, K, N, false);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
            if (l0BResident) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                LoadL1BToL0B<TX2>(l0B[0], l1B, n16, n32, K32, 0U, K);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            }

            for (uint32_t gs = 0U; gs < preN; ++gs) {
                LocalTensor<int8_t> l1A(TPosition::A1, l1ABase + gs * l1ASize, l1ASize);
                const uint32_t t = gs / numKSlabs;
                const uint32_t ksSlab = gs % numKSlabs;
                const uint32_t mOff = mStart + t * tileM;
                const uint32_t curM = Min(tileM, mStart + myM - mOff);
                const uint32_t kOff = ksSlab * slabK;
                const uint32_t curSK = Min(slabK, K - kOff);
                LoadX1TileToL1<TX1>(l1A, aGm, mOff, kOff, curM, curSK, M, K, preferZStrip);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(gs));
            }
        }

        const uint64_t ringBase = static_cast<uint64_t>(blkIdx) * aicRingStride;
        uint32_t subStepGlobal = 0U;

        if (l0BResident) {
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
        }

        if constexpr (TX1) {
        if (splitKSubM) {
            uint32_t totalSubSteps = 0U;
            uint32_t totalFxSteps = 0U;
            uint32_t totalOutCTiles = 0U;
            for (uint32_t t = 0U; t < myTiles; ++t) {
                const uint32_t curM = Min(tileM, myM - t * tileM);
                const uint32_t nSub = (curM + cTileM - 1U) / cTileM;
                totalOutCTiles += nSub;
                totalFxSteps += nSub * numKSlabs;
                for (uint32_t ks = 0U; ks < numKSlabs; ++ks) {
                    const uint32_t csk = Min(slabK, K - ks * slabK);
                    totalSubSteps += nSub * ((csk + baseK - 1U) / baseK);
                }
            }
            uint32_t globalFxStep = 0U;
            uint32_t baseOutCTile = 0U;

            for (uint32_t gs = 0U; gs < totalSlabs; ++gs) {
                const uint32_t t = gs / numKSlabs;
                const uint32_t ksSlab = gs % numKSlabs;
                const uint32_t l1Slot = gs % nL1Slots;
                const uint32_t mOff = mStart + t * tileM;
                const uint32_t curM = Min(tileM, mStart + myM - mOff);
                const uint32_t nSub = (curM + cTileM - 1U) / cTileM;
                const uint32_t kSlabOff = ksSlab * slabK;
                const uint32_t curSlabK = Min(slabK, K - kSlabOff);
                const uint32_t curSlabK32 = Align32(curSlabK, 32U);
                const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Slot * l1ASize, l1ASize);

                if (ksSlab > 0U) {
                    PipeBarrier<PIPE_FIX>();
                }

                for (uint32_t st = 0U; st < nSub; ++st) {
                    const uint32_t subM = Min(cTileM, curM - st * cTileM);
                    const uint32_t subM16 = Align32(subM, 16U);
                    const uint32_t subM32 = Align32(subM, 32U);
                    const uint32_t cSlot = globalFxStep & 1U;
                    const event_t evC = static_cast<event_t>(cSlot);
                    LocalTensor<int8_t> l1ASub = l1A[st * cTileM * curSlabK32];

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRelInSlab = sub * baseK;
                        const uint32_t kRelGlobal = kSlabOff + kRelInSlab;
                        const uint32_t curK = Min(baseK, curSlabK - kRelInSlab);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (st == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        LoadL1AToL0A<TX1>(l0A[l0Slot], l1ASub, subM16, subM32, curSlabK32, kRelInSlab, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (st + 1U == nSub && sub + 1U == subCount) {
                            const uint32_t pf = gs + nL1Slots;
                            if (pf < totalSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t pfT = pf / numKSlabs;
                                const uint32_t pfKs = pf % numKSlabs;
                                const uint32_t mOffP = mStart + pfT * tileM;
                                const uint32_t curMP = Min(tileM, mStart + myM - mOffP);
                                const uint32_t kOffP = pfKs * slabK;
                                const uint32_t curSKP = Min(slabK, K - kOffP);
                                LoadX1TileToL1<TX1>(l1A, aGm, mOffP, kOffP, curMP, curSKP, M, K, preferZStrip);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (sub == 0U && globalFxStep >= 2U) {
                            WaitFlag<HardEvent::FIX_M>(evC);
                        }
                        MmadParams mm{};
                        mm.m = static_cast<uint16_t>((subM == 1U) ? 2U : subM);
                        mm.n = static_cast<uint16_t>(nAlign);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (sub == 0U);
                        Mmad(l0C[cSlot], l0A[l0Slot], l0B[0][kRelGlobal * nAlign], mm);
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }

                    SetFlag<HardEvent::M_FIX>(evC);
                    WaitFlag<HardEvent::M_FIX>(evC);

                    const uint32_t outIdx = baseOutCTile + st;
                    const uint32_t rSlot = outIdx % ringSlots;
                    if (ksSlab == 0U && outIdx >= ringSlots) {
                        CrossCoreWaitFlag(9);
                    }
                    FixpipeParamsV220 fx{};
                    fx.mSize = static_cast<uint16_t>(subM);
                    fx.nSize = static_cast<uint16_t>(n16);
                    fx.srcStride = static_cast<uint16_t>(subM16);
                    fx.dstStride = rowStride;
                    fx.ndNum = 1U;
                    const uint64_t dstOff = ringBase + static_cast<uint64_t>(rSlot) * slotStride;
                    if (ksSlab == 0U) {
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[dstOff], l0C[cSlot], fx);
                    } else {
                        SetAtomicAdd<int32_t>();
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm[dstOff], l0C[cSlot], fx);
                        SetAtomicNone();
                    }
                    if (ksSlab + 1U == numKSlabs) {
                        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                    }
                    ++globalFxStep;
                    if (globalFxStep + 1U < totalFxSteps) {
                        SetFlag<HardEvent::FIX_M>(evC);
                    }
                }
                if (ksSlab + 1U == numKSlabs) {
                    baseOutCTile += nSub;
                }
            }

            const uint32_t pending = Min(ringSlots, totalOutCTiles);
            for (uint32_t d = 0U; d < pending; ++d) {
                CrossCoreWaitFlag(9);
            }
            return;
        }
        if (splitSubM) {

            const uint32_t totalCTiles = (myM + cTileM - 1U) / cTileM;
            uint32_t totalSubSteps = 0U;
            for (uint32_t t = 0U; t < myTiles; ++t) {
                const uint32_t curM = Min(tileM, myM - t * tileM);
                const uint32_t nSub = (curM + cTileM - 1U) / cTileM;
                for (uint32_t ks = 0U; ks < numKSlabs; ++ks) {
                    const uint32_t csk = Min(slabK, K - ks * slabK);
                    totalSubSteps += nSub * ((csk + baseK - 1U) / baseK);
                }
            }
            uint32_t globalCTile = 0U;

            for (uint32_t gs = 0U; gs < totalSlabs; ++gs) {
                const uint32_t t = gs / numKSlabs;
                const uint32_t ksSlab = gs % numKSlabs;
                const uint32_t l1Slot = gs % nL1Slots;
                const uint32_t mOff = mStart + t * tileM;
                const uint32_t curM = Min(tileM, mStart + myM - mOff);
                const uint32_t nSub = (curM + cTileM - 1U) / cTileM;
                const uint32_t kSlabOff = ksSlab * slabK;
                const uint32_t curSlabK = Min(slabK, K - kSlabOff);
                const uint32_t curSlabK32 = Align32(curSlabK, 32U);
                const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Slot * l1ASize, l1ASize);

                for (uint32_t st = 0U; st < nSub; ++st) {
                    const uint32_t subM = Min(cTileM, curM - st * cTileM);
                    const uint32_t subM16 = Align32(subM, 16U);
                    const uint32_t subM32 = Align32(subM, 32U);
                    const uint32_t cSlot = st & 1U;
                    const event_t evC = static_cast<event_t>(cSlot);
                    const bool smallFractals = ((subM16 >> 4U) * (nAlign >> 4U)) < 10U;
                    LocalTensor<int8_t> l1ASub = l1A[st * cTileM * curSlabK32];

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRelInSlab = sub * baseK;
                        const uint32_t kRelGlobal = kSlabOff + kRelInSlab;
                        const uint32_t curK = Min(baseK, curSlabK - kRelInSlab);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (st == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        LoadL1AToL0A<TX1>(l0A[l0Slot], l1ASub, subM16, subM32, curSlabK32, kRelInSlab, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (st + 1U == nSub && sub + 1U == subCount) {
                            const uint32_t pf = gs + nL1Slots;
                            if (pf < totalSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t pfT = pf / numKSlabs;
                                const uint32_t pfKs = pf % numKSlabs;
                                const uint32_t mOffP = mStart + pfT * tileM;
                                const uint32_t curMP = Min(tileM, mStart + myM - mOffP);
                                const uint32_t kOffP = pfKs * slabK;
                                const uint32_t curSKP = Min(slabK, K - kOffP);
                                LoadX1TileToL1<TX1>(l1A, aGm, mOffP, kOffP, curMP, curSKP, M, K, preferZStrip);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (ksSlab == 0U && sub == 0U && t >= 1U) {
                            WaitFlag<HardEvent::FIX_M>(evC);
                        }
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = static_cast<uint16_t>((subM == 1U) ? 2U : subM);
                        mm.n = static_cast<uint16_t>(nAlign);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (ksSlab == 0U && sub == 0U);
                        Mmad(l0C[cSlot], l0A[l0Slot], l0B[0][kRelGlobal * nAlign], mm);
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }

                    if (ksSlab + 1U == numKSlabs) {
                        if (smallFractals) {
                            PipeBarrier<PIPE_M>();
                        }
                        SetFlag<HardEvent::M_FIX>(evC);
                        WaitFlag<HardEvent::M_FIX>(evC);

                        if (globalCTile >= ringSlots) {
                            CrossCoreWaitFlag(9);
                        }
                        const uint32_t rSlot = globalCTile % ringSlots;
                        FixpipeParamsV220 fx{};
                        fx.mSize = static_cast<uint16_t>(subM);
                        fx.nSize = static_cast<uint16_t>(n16);
                        fx.srcStride = static_cast<uint16_t>(subM16);
                        fx.dstStride = rowStride;
                        fx.ndNum = 1U;
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            pGm[ringBase + static_cast<uint64_t>(rSlot) * slotStride], l0C[cSlot], fx);
                        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                        ++globalCTile;
                        const bool nextHasSt = (t + 1U < myTiles) && (st == 0U || (myM - (t + 1U) * tileM) > cTileM);
                        if (nextHasSt) {
                            SetFlag<HardEvent::FIX_M>(evC);
                        }
                    }
                }
            }

            const uint32_t pending = Min(ringSlots, totalCTiles);
            for (uint32_t d = 0U; d < pending; ++d) {
                CrossCoreWaitFlag(9);
            }
            return;
        }
        }

        LocalTensor<int8_t> l1B(TPosition::B1, 0U, l1BBytes);
        uint32_t subPerTile = 0U;
        for (uint32_t ks = 0U; ks < numKSlabs; ++ks) {
            const uint32_t csk = Min(slabK, K - ks * slabK);
            subPerTile += (csk + baseK - 1U) / baseK;
        }
        const uint32_t totalSubSteps = myTiles * subPerTile;

        for (uint32_t gs = 0U; gs < totalSlabs; ++gs) {
            const uint32_t t = gs / numKSlabs;
            const uint32_t ksSlab = gs % numKSlabs;
            const uint32_t l1Slot = gs % nL1Slots;
            const uint32_t cSlot = dualL0C ? (t & 1U) : 0U;
            const event_t evC = static_cast<event_t>(cSlot);
            const uint32_t mOff = mStart + t * tileM;
            const uint32_t curM = Min(tileM, mStart + myM - mOff);
            const uint32_t curM16 = Align32(curM, 16U);
            const uint32_t curM32 = Align32(curM, 32U);
            const uint32_t kSlabOff = ksSlab * slabK;
            const uint32_t curSlabK = Min(slabK, K - kSlabOff);
            const uint32_t curSlabK32 = Align32(curSlabK, 32U);
            const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;
            const bool smallFractals = ((curM16 >> 4U) * (nAlign >> 4U)) < 10U;
            LocalTensor<int8_t> l1A(TPosition::A1, l1ABase + l1Slot * l1ASize, l1ASize);

            for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                const uint32_t l0Slot = subStepGlobal & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                const uint32_t kRelInSlab = sub * baseK;
                const uint32_t kRelGlobal = kSlabOff + kRelInSlab;
                const uint32_t curK = Min(baseK, curSlabK - kRelInSlab);

                if (subStepGlobal >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(evL0);
                }
                if (sub == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                }
                LoadL1AToL0A<TX1>(l0A[l0Slot], l1A, curM16, curM32, curSlabK32, kRelInSlab, curK);

                if (!l0BResident) {
                    if (gs == 0U && sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    }
                    LoadL1BToL0B<TX2>(l0B[l0Slot], l1B, n16, n32, K32, kRelGlobal, curK);
                }
                SetFlag<HardEvent::MTE1_M>(evL0);

                if (sub + 1U == subCount) {
                    const uint32_t pf = gs + nL1Slots;
                    if (pf < totalSlabs) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                        const uint32_t pfT = pf / numKSlabs;
                        const uint32_t pfKs = pf % numKSlabs;
                        const uint32_t mOffP = mStart + pfT * tileM;
                        const uint32_t curMP = Min(tileM, mStart + myM - mOffP);
                        const uint32_t kOffP = pfKs * slabK;
                        const uint32_t curSKP = Min(slabK, K - kOffP);
                        LoadX1TileToL1<TX1>(l1A, aGm, mOffP, kOffP, curMP, curSKP, M, K, preferZStrip);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                    }
                }

                WaitFlag<HardEvent::MTE1_M>(evL0);
                if (ksSlab == 0U && sub == 0U && t >= locBufs) {
                    WaitFlag<HardEvent::FIX_M>(evC);
                }
                if (smallFractals && curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                MmadParams mm{};
                mm.m = static_cast<uint16_t>((curM == 1U) ? 2U : curM);
                mm.n = static_cast<uint16_t>(nAlign);
                mm.k = static_cast<uint16_t>(curK);
                mm.cmatrixInitVal = (ksSlab == 0U && sub == 0U);
                if (l0BResident) {
                    Mmad(l0C[cSlot], l0A[l0Slot], l0B[0][kRelGlobal * nAlign], mm);
                } else {
                    Mmad(l0C[cSlot], l0A[l0Slot], l0B[l0Slot], mm);
                }
                if (smallFractals && curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                if (subStepGlobal + 2U < totalSubSteps) {
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }
            }

            if (ksSlab + 1U == numKSlabs) {
                if (smallFractals) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_FIX>(evC);
                WaitFlag<HardEvent::M_FIX>(evC);

                if (t >= ringSlots) {
                    CrossCoreWaitFlag(9);
                }
                const uint32_t rSlot = t % ringSlots;
                FixpipeParamsV220 fx{};
                fx.mSize = static_cast<uint16_t>(curM);
                fx.nSize = static_cast<uint16_t>(n16);
                fx.srcStride = static_cast<uint16_t>(curM16);
                fx.dstStride = rowStride;
                fx.ndNum = 1U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pGm[ringBase + static_cast<uint64_t>(rSlot) * slotStride], l0C[cSlot], fx);
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                if (t + locBufs < myTiles) {
                    SetFlag<HardEvent::FIX_M>(evC);
                }
            }
        }

        const uint32_t pending = Min(ringSlots, myTiles);
        for (uint32_t d = 0U; d < pending; ++d) {
            CrossCoreWaitFlag(9);
        }
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t core = blkIdx >> 1U;
        const uint32_t peer = blkIdx & 1U;
        if (core >= usedAic) {
            return;
        }

        if (repackX2) {

            const uint32_t halfK = (K >> 1U) & ~15U;
            const uint32_t r0 = (peer == 0U) ? 0U : halfK;
            const uint32_t rCnt = (peer == 0U) ? halfK : (K - halfK);
            if (rCnt > 0U) {
                GlobalTensor<int8_t> bSrcGm, bPadGm;
                bSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
                bPadGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                    partials + td->x2PadBaseBytes + static_cast<uint64_t>(core) * td->x2PadSlotBytes));
                LocalTensor<int8_t> ubEven(TPosition::VECCALC, 54272U, 8192U);
                LocalTensor<int8_t> ubOdd(TPosition::VECCALC, 62464U, 8192U);
                LocalTensor<int8_t> ubPack(TPosition::VECCALC, 70656U, 16384U);
                const uint32_t inBytes = rCnt * 16U;
                const uint64_t srcOff = static_cast<uint64_t>(r0) * 16ULL;
                DataCopy(ubEven, bSrcGm[srcOff], inBytes);
                DataCopyPad(ubOdd, bSrcGm[srcOff + 16ULL], {1U, inBytes - 16U, 0U, 0U, 0U},
                            DataCopyPadExtParams<int8_t>{false, 0U, 0U, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                const uint8_t reps = static_cast<uint8_t>(rCnt >> 4U);
                Copy(ubPack.ReinterpretCast<uint32_t>(), ubEven.ReinterpretCast<uint32_t>(),
                     64U, reps, {2U, 1U, 16U, 8U});
                Copy(ubPack[32U].ReinterpretCast<uint32_t>(), ubOdd.ReinterpretCast<uint32_t>(),
                     64U, reps, {2U, 1U, 16U, 8U});
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(bPadGm[r0 * 32U], ubPack, rCnt * 32U);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(11);
            PipeBarrier<PIPE_ALL>();
        }

        uint32_t mStart = 0U, myM = 0U;
        ComputeBalancedRange(M, partGrain, usedAic, core, mStart, myM);
        if (myM == 0U) {
            return;
        }
        const uint32_t epTileM = (splitSubM || splitKSubM) ? cTileM : tileM;
        const uint32_t myTiles = (myM + epTileM - 1U) / epTileM;

        GlobalTensor<float> channelGm, tokenGm;
        GlobalTensor<int32_t> partialGm;
        GlobalTensor<bfloat16_t> outGm;
        channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        constexpr uint32_t CHUNK_ELEMS = 8192U;
        LocalTensor<float> ubCh(TPosition::VECCALC, 0U, 256U);
        LocalTensor<float> ubTk[2] = {
            LocalTensor<float>(TPosition::VECCALC, 1024U, 512U),
            LocalTensor<float>(TPosition::VECCALC, 3072U, 512U)
        };
        LocalTensor<float> ubTkBrc(TPosition::VECCALC, 5120U, 4096U);
        LocalTensor<float> ubScaleMat(TPosition::VECCALC, 21504U, CHUNK_ELEMS);
        LocalTensor<int32_t> ubAcc[2] = {
            LocalTensor<int32_t>(TPosition::VECCALC, 54272U, CHUNK_ELEMS),
            LocalTensor<int32_t>(TPosition::VECCALC, 87040U, CHUNK_ELEMS)
        };
        LocalTensor<float> ubF32(TPosition::VECCALC, 119808U, CHUNK_ELEMS);
        LocalTensor<bfloat16_t> ubOut[2] = {
            LocalTensor<bfloat16_t>(TPosition::VECCALC, 152576U, CHUNK_ELEMS),
            LocalTensor<bfloat16_t>(TPosition::VECCALC, 168960U, CHUNK_ELEMS)
        };

        const bool scalarCh = (td->channelScaleCount == 1U);
        const bool scalarTk = (td->tokenScaleCount == 1U);
        const uint32_t grain = td->outputRowGrain;
        const bool nAligned16 = (N == rowStride);
        const uint64_t ringBase = static_cast<uint64_t>(core) * aicRingStride;

        DataCopyPad(ubCh, channelGm, {1U, td->channelScaleCount * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        if (scalarTk) {
            DataCopyPad(ubTk[0], tokenGm, {1U, 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (scalarCh) {
            Duplicate(ubCh, ubCh.GetValue(0), rowStride);
            PipeBarrier<PIPE_V>();
        }
        const float tkScalarVal = scalarTk ? ubTk[0].GetValue(0) : 0.0f;
        if (scalarTk) {
            Muls(ubCh, ubCh, tkScalarVal, rowStride);
            PipeBarrier<PIPE_V>();
        }

        const uint32_t maxChunkR = Min(256U, CHUNK_ELEMS / rowStride);
        const uint8_t rowBlkF32 = static_cast<uint8_t>(rowStride >> 3U);
        const BinaryRepeatParams scaleMulParams(1U, 1U, 0U, rowBlkF32, 0U, 1U);
        const BrcbRepeatParams brcbParams(1U, 8U);
        uint32_t outIter = 0U;
        uint32_t tkIter = 0U;

        bool tkPrefetched = false;
        if (!scalarTk && myTiles > 0U) {
            const uint32_t curM0 = Min(epTileM, myM);
            const uint32_t groups0 = (curM0 + grain - 1U) / grain;
            const uint32_t rFirst0 = (peer * groups0 / 2U) * grain;
            const uint32_t rLast0 = Min(curM0, ((peer + 1U) * groups0 / 2U) * grain);
            const uint32_t myRows0 = (rLast0 > rFirst0) ? (rLast0 - rFirst0) : 0U;
            if (myRows0 > 0U) {
                if ((((mStart + rFirst0) & 7U) == 0U) && ((myRows0 & 7U) == 0U)) {
                    DataCopy(ubTk[0], tokenGm[mStart + rFirst0], myRows0);
                } else {
                    DataCopyPad(ubTk[0], tokenGm[mStart + rFirst0], {1U, myRows0 * 4U, 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                tkPrefetched = true;
            }
        }

        for (uint32_t t = 0U; t < myTiles; ++t) {
            const uint32_t mOff = mStart + t * epTileM;
            const uint32_t curM = Min(epTileM, mStart + myM - mOff);
            const uint32_t groups = (curM + grain - 1U) / grain;
            const uint32_t rFirst = (peer * groups / 2U) * grain;
            const uint32_t rLast = Min(curM, ((peer + 1U) * groups / 2U) * grain);
            const uint32_t myRows = (rLast > rFirst) ? (rLast - rFirst) : 0U;
            const uint32_t rSlot = t % ringSlots;

            if (myRows == 0U) {
                CrossCoreWaitFlag(8);
                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                continue;
            }

            const bool singleChunk = (myRows <= maxChunkR);
            if (!scalarTk) {
                const uint32_t tkSlot = tkIter & 1U;
                const event_t evTk = static_cast<event_t>(2U + tkSlot);
                if (!tkPrefetched) {
                    if (tkIter >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(evTk);
                    }
                    if ((((mOff + rFirst) & 7U) == 0U) && ((myRows & 7U) == 0U)) {
                        DataCopy(ubTk[tkSlot], tokenGm[mOff + rFirst], myRows);
                    } else {
                        DataCopyPad(ubTk[tkSlot], tokenGm[mOff + rFirst], {1U, myRows * 4U, 0U, 0U, 0U},
                                    DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                    }
                    SetFlag<HardEvent::MTE2_V>(evTk);
                }
                tkPrefetched = false;
                WaitFlag<HardEvent::MTE2_V>(evTk);
                Brcb(ubTkBrc, ubTk[tkSlot], static_cast<uint8_t>((myRows + 7U) >> 3U), brcbParams);
                SetFlag<HardEvent::V_MTE2>(evTk);
                PipeBarrier<PIPE_V>();
                ++tkIter;

                if (t + 1U < myTiles) {
                    const uint32_t mOffN = mStart + (t + 1U) * epTileM;
                    const uint32_t curMN = Min(epTileM, mStart + myM - mOffN);
                    const uint32_t groupsN = (curMN + grain - 1U) / grain;
                    const uint32_t rFirstN = (peer * groupsN / 2U) * grain;
                    const uint32_t rLastN = Min(curMN, ((peer + 1U) * groupsN / 2U) * grain);
                    const uint32_t myRowsN = (rLastN > rFirstN) ? (rLastN - rFirstN) : 0U;
                    if (myRowsN > 0U) {
                        const uint32_t nxtSlot = tkIter & 1U;
                        const event_t evNxt = static_cast<event_t>(2U + nxtSlot);
                        if (tkIter >= 2U) {
                            WaitFlag<HardEvent::V_MTE2>(evNxt);
                        }
                        if ((((mOffN + rFirstN) & 7U) == 0U) && ((myRowsN & 7U) == 0U)) {
                            DataCopy(ubTk[nxtSlot], tokenGm[mOffN + rFirstN], myRowsN);
                        } else {
                            DataCopyPad(ubTk[nxtSlot], tokenGm[mOffN + rFirstN], {1U, myRowsN * 4U, 0U, 0U, 0U},
                                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                        }
                        SetFlag<HardEvent::MTE2_V>(evNxt);
                        tkPrefetched = true;
                    }
                }
            }
            if (singleChunk) {
                if (scalarTk) {
                    for (uint32_t r = 0U; r < myRows; ++r) {
                        DataCopy(ubScaleMat[r * rowStride], ubCh, rowStride);
                    }
                } else {
                    for (uint32_t rr = 0U; rr < myRows; rr += 240U) {
                        const uint8_t rc = static_cast<uint8_t>(Min(240U, myRows - rr));
                        for (uint32_t col = 0U; col < rowStride; col += 64U) {
                            const uint64_t msk = static_cast<uint64_t>(Min(64U, rowStride - col));
                            Mul(ubScaleMat[rr * rowStride + col], ubCh[col], ubTkBrc[rr * 8U], msk, rc, scaleMulParams);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
            }

            CrossCoreWaitFlag(8);

            const uint64_t slotBase = ringBase + static_cast<uint64_t>(rSlot) * slotStride;
            for (uint32_t rDone = 0U; rDone < myRows; rDone += maxChunkR, ++outIter) {
                const uint32_t curR = Min(maxChunkR, myRows - rDone);
                const uint32_t elems = curR * rowStride;
                const uint32_t oSlot = outIter & 1U;
                const event_t evO = static_cast<event_t>(oSlot);

                if (!singleChunk) {
                    if (scalarTk) {
                        for (uint32_t r = 0U; r < curR; ++r) {
                            DataCopy(ubScaleMat[r * rowStride], ubCh, rowStride);
                        }
                    } else {
                        for (uint32_t rr = 0U; rr < curR; rr += 240U) {
                            const uint8_t rc = static_cast<uint8_t>(Min(240U, curR - rr));
                            for (uint32_t col = 0U; col < rowStride; col += 64U) {
                                const uint64_t msk = static_cast<uint64_t>(Min(64U, rowStride - col));
                                Mul(ubScaleMat[rr * rowStride + col], ubCh[col], ubTkBrc[(rDone + rr) * 8U],
                                    msk, rc, scaleMulParams);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }

                if (outIter >= 2U) {
                    WaitFlag<HardEvent::V_MTE2>(evO);
                }
                DataCopy(ubAcc[oSlot], partialGm[slotBase + static_cast<uint64_t>(rFirst + rDone) * rowStride], elems);
                SetFlag<HardEvent::MTE2_V>(evO);
                if (rDone + maxChunkR >= myRows) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }
                WaitFlag<HardEvent::MTE2_V>(evO);

                Cast(ubF32, ubAcc[oSlot], RoundMode::CAST_NONE, elems);
                SetFlag<HardEvent::V_MTE2>(evO);
                PipeBarrier<PIPE_V>();
                Mul(ubF32, ubF32, ubScaleMat, elems);
                PipeBarrier<PIPE_V>();
                if (outIter >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evO);
                }
                Cast(ubOut[oSlot], ubF32, RoundMode::CAST_RINT, elems);
                SetFlag<HardEvent::V_MTE3>(evO);
                WaitFlag<HardEvent::V_MTE3>(evO);

                const uint64_t outRowOff = static_cast<uint64_t>(mOff + rFirst + rDone) * N;
                if (nAligned16) {
                    DataCopy(outGm[outRowOff], ubOut[oSlot], elems);
                } else {
                    for (uint32_t r = 0U; r < curR; ++r) {
                        DataCopyPad(outGm[outRowOff + static_cast<uint64_t>(r) * N],
                                    ubOut[oSlot][r * rowStride], {1U, N * 2U, 0U, 0U, 0U});
                    }
                }
                SetFlag<HardEvent::MTE3_V>(evO);
            }
        }
        if (tkIter >= 1U) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((tkIter - 1U) & 1U)));
        }
        if (tkIter >= 2U) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((tkIter - 2U) & 1U)));
        }
        if (outIter >= 1U) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((outIter - 1U) & 1U));
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 1U) & 1U));
        }
        if (outIter >= 2U) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((outIter - 2U) & 1U));
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 2U) & 1U));
        }
    }
}

template <bool TX1, bool TX2>
__aicore__ inline void RunBigNResidentA(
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

    const uint32_t M = td->m;
    const uint32_t N = td->n;
    const uint32_t K = td->k;
    const uint32_t K32 = Align32(K, 32U);
    const uint32_t m16 = td->m16;
    const uint32_t m32 = Align32(M, 32U);
    const uint32_t mAlign = TX1 ? m32 : m16;
    const uint32_t tileN = td->tileN;
    const uint32_t cTileN = (td->tileM > 0U && td->tileM < tileN) ? td->tileM : tileN;
    const uint32_t baseK = td->baseK;
    const uint32_t slabK = (td->slabK > 0U && td->slabK < K) ? td->slabK : K;
    const uint32_t slabK32 = Align32(slabK, 32U);
    const uint32_t nL1Slots = td->nL1Slots;
    const uint32_t ringSlots = td->ringSlots;
    const uint32_t slotStride = td->slotStride;
    const uint32_t aicRingStride = td->aicRingStride;
    const uint32_t usedAic = td->usedAic;
    const bool l0AResident = (td->subMode & 1U) != 0U;
    const bool preferZStrip = (td->subMode & 2U) != 0U;
    const bool splitSubN = (!TX2 && l0AResident && cTileN < tileN &&
                            (m16 * Align32(cTileN, 32U) <= 16384U));

    const uint32_t partGrain = (td->kUnit >= 64U) ? td->kUnit : 64U;
    const uint32_t numKSlabs = (K + slabK - 1U) / slabK;

    if ASCEND_IS_AIC {
        InitAicState();
        if (blkIdx >= usedAic) {
            return;
        }
        uint32_t nStart = 0U, myN = 0U;
        ComputeBalancedRange(N, partGrain, usedAic, blkIdx, nStart, myN);
        if (myN == 0U) {
            return;
        }
        const uint32_t myTiles = (myN + tileN - 1U) / tileN;
        const uint32_t totalSlabs = myTiles * numKSlabs;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> pGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

        const uint32_t l1ABytes = Align32(mAlign * K32, 512U);
        const uint32_t tileNAlign = TX2 ? Align32(tileN, 16U) : Align32(tileN, 32U);
        const uint32_t cTileNAlign = splitSubN ? Align32(cTileN, 32U) : tileNAlign;
        const uint32_t l1BSize = Align32(tileNAlign * slabK32, 512U);
        const uint32_t l1BBase = l0AResident ? 0U : l1ABytes;
        const bool singleL0B = (cTileNAlign * baseK > 32768U);
        const uint32_t l0BBufs = singleL0B ? 1U : 2U;

        LocalTensor<int8_t> l1A(TPosition::A1, 0U, l1ABytes);
        LocalTensor<int8_t> l0A[2] = {
            LocalTensor<int8_t>(TPosition::A2, 0U, l0AResident ? 65536U : 32768U),
            LocalTensor<int8_t>(TPosition::A2, l0AResident ? 0U : 32768U, 32768U)
        };
        LocalTensor<int8_t> l0B[2] = {
            LocalTensor<int8_t>(TPosition::B2, 0U, singleL0B ? 65536U : 32768U),
            LocalTensor<int8_t>(TPosition::B2, singleL0B ? 0U : 32768U, 32768U)
        };
        const bool dualL0C = (m16 * cTileNAlign <= 16384U);
        const uint32_t locBufs = dualL0C ? 2U : 1U;
        LocalTensor<int32_t> l0C[2] = {
            LocalTensor<int32_t>(TPosition::CO1, 0U, dualL0C ? 16384U : 32768U),
            LocalTensor<int32_t>(TPosition::CO1, dualL0C ? 65536U : 0U, 16384U)
        };

        LoadX1TileToL1<TX1>(l1A, aGm, 0U, 0U, M, K, M, K, false);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
        if (l0AResident) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
            LoadL1AToL0A<TX1>(l0A[0], l1A, m16, m32, K32, 0U, K);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        }

        const uint32_t preN = Min(nL1Slots, totalSlabs);
        for (uint32_t gs = 0U; gs < preN; ++gs) {
            LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + gs * l1BSize, l1BSize);
            const uint32_t t = gs / numKSlabs;
            const uint32_t ksSlab = gs % numKSlabs;
            const uint32_t nOff = nStart + t * tileN;
            const uint32_t curN = Min(tileN, nStart + myN - nOff);
            const uint32_t kOff = ksSlab * slabK;
            const uint32_t curSK = Min(slabK, K - kOff);
            LoadX2TileToL1<TX2>(l1B, bGm, kOff, nOff, curSK, curN, K, N, preferZStrip);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(gs));
        }

        const uint64_t ringBase = static_cast<uint64_t>(blkIdx) * aicRingStride;
        const uint16_t effM = static_cast<uint16_t>((M == 1U) ? 2U : M);
        uint32_t subStepGlobal = 0U;

        if (l0AResident) {
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
        }

        if constexpr (!TX1 && !TX2) {
        if (splitSubN) {

            const uint32_t totalCTiles = (myN + cTileN - 1U) / cTileN;
            uint32_t totalSubSteps = 0U;
            for (uint32_t t = 0U; t < myTiles; ++t) {
                const uint32_t curN = Min(tileN, myN - t * tileN);
                const uint32_t nSub = (curN + cTileN - 1U) / cTileN;
                for (uint32_t ks = 0U; ks < numKSlabs; ++ks) {
                    const uint32_t csk = Min(slabK, K - ks * slabK);
                    totalSubSteps += nSub * ((csk + baseK - 1U) / baseK);
                }
            }
            uint32_t globalCTile = 0U;

            for (uint32_t gs = 0U; gs < totalSlabs; ++gs) {
                const uint32_t t = gs / numKSlabs;
                const uint32_t ksSlab = gs % numKSlabs;
                const uint32_t l1Slot = gs % nL1Slots;
                const uint32_t nOff = nStart + t * tileN;
                const uint32_t curN = Min(tileN, nStart + myN - nOff);
                const uint32_t nSub = (curN + cTileN - 1U) / cTileN;
                const uint32_t kSlabOff = ksSlab * slabK;
                const uint32_t curSlabK = Min(slabK, K - kSlabOff);
                const uint32_t curSlabK32 = Align32(curSlabK, 32U);
                const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;
                LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + l1Slot * l1BSize, l1BSize);

                for (uint32_t st = 0U; st < nSub; ++st) {
                    const uint32_t subN = Min(cTileN, curN - st * cTileN);
                    const uint32_t subN16 = Align32(subN, 16U);
                    const uint32_t subN32 = Align32(subN, 32U);
                    const uint32_t cSlot = st & 1U;
                    const event_t evC = static_cast<event_t>(cSlot);
                    const bool smallFractals = ((m16 >> 4U) * (subN32 >> 4U)) < 10U;
                    LocalTensor<int8_t> l1BSub = l1B[st * cTileN * curSlabK32];

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRelInSlab = sub * baseK;
                        const uint32_t kRelGlobal = kSlabOff + kRelInSlab;
                        const uint32_t curK = Min(baseK, curSlabK - kRelInSlab);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (st == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        LoadL1BToL0B<false>(l0B[l0Slot], l1BSub, subN16, subN32, curSlabK32, kRelInSlab, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (st + 1U == nSub && sub + 1U == subCount) {
                            const uint32_t pf = gs + nL1Slots;
                            if (pf < totalSlabs) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t pfT = pf / numKSlabs;
                                const uint32_t pfKs = pf % numKSlabs;
                                const uint32_t nOffP = nStart + pfT * tileN;
                                const uint32_t curNP = Min(tileN, nStart + myN - nOffP);
                                const uint32_t kOffP = pfKs * slabK;
                                const uint32_t curSKP = Min(slabK, K - kOffP);
                                LoadX2TileToL1<false>(l1B, bGm, kOffP, nOffP, curSKP, curNP, K, N, preferZStrip);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (ksSlab == 0U && sub == 0U && t >= 1U) {
                            WaitFlag<HardEvent::FIX_M>(evC);
                        }
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        MmadParams mm{};
                        mm.m = effM;
                        mm.n = static_cast<uint16_t>(subN32);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (ksSlab == 0U && sub == 0U);
                        Mmad(l0C[cSlot], l0A[0][kRelGlobal * 16U], l0B[l0Slot], mm);
                        if (smallFractals && curK < 512U) {
                            PipeBarrier<PIPE_M>();
                        }
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }

                    if (ksSlab + 1U == numKSlabs) {
                        if (smallFractals) {
                            PipeBarrier<PIPE_M>();
                        }
                        SetFlag<HardEvent::M_FIX>(evC);
                        WaitFlag<HardEvent::M_FIX>(evC);

                        if (globalCTile >= ringSlots) {
                            CrossCoreWaitFlag(9);
                        }
                        const uint32_t rSlot = globalCTile % ringSlots;
                        FixpipeParamsV220 fx{};
                        fx.mSize = static_cast<uint16_t>(M);
                        fx.nSize = static_cast<uint16_t>(subN16);
                        fx.srcStride = static_cast<uint16_t>(m16);
                        fx.dstStride = subN16;
                        fx.ndNum = 1U;
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            pGm[ringBase + static_cast<uint64_t>(rSlot) * slotStride], l0C[cSlot], fx);
                        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                        ++globalCTile;
                        const bool nextHasSt = (t + 1U < myTiles) && (st == 0U || (myN - (t + 1U) * tileN) > cTileN);
                        if (nextHasSt) {
                            SetFlag<HardEvent::FIX_M>(evC);
                        }
                    }
                }
            }

            const uint32_t pending = Min(ringSlots, totalCTiles);
            for (uint32_t d = 0U; d < pending; ++d) {
                CrossCoreWaitFlag(9);
            }
            return;
        }
        }

        uint32_t subPerTile = 0U;
        for (uint32_t ks = 0U; ks < numKSlabs; ++ks) {
            const uint32_t csk = Min(slabK, K - ks * slabK);
            subPerTile += (csk + baseK - 1U) / baseK;
        }
        const uint32_t totalSubSteps = myTiles * subPerTile;

        for (uint32_t gs = 0U; gs < totalSlabs; ++gs) {
            const uint32_t t = gs / numKSlabs;
            const uint32_t ksSlab = gs % numKSlabs;
            const uint32_t l1Slot = gs % nL1Slots;
            const uint32_t cSlot = dualL0C ? (t & 1U) : 0U;
            const event_t evC = static_cast<event_t>(cSlot);
            const uint32_t nOff = nStart + t * tileN;
            const uint32_t curN = Min(tileN, nStart + myN - nOff);
            const uint32_t curN16 = Align32(curN, 16U);
            const uint32_t curN32 = Align32(curN, 32U);
            const uint32_t curNAlign = TX2 ? curN16 : curN32;
            const uint32_t kSlabOff = ksSlab * slabK;
            const uint32_t curSlabK = Min(slabK, K - kSlabOff);
            const uint32_t curSlabK32 = Align32(curSlabK, 32U);
            const uint32_t subCount = (curSlabK + baseK - 1U) / baseK;
            const bool smallFractals = ((m16 >> 4U) * (curNAlign >> 4U)) < 10U;
            LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + l1Slot * l1BSize, l1BSize);

            for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                const uint32_t l0Slot = singleL0B ? 0U : (subStepGlobal & 1U);
                const event_t evL0 = static_cast<event_t>(l0Slot);
                const uint32_t kRelInSlab = sub * baseK;
                const uint32_t kRelGlobal = kSlabOff + kRelInSlab;
                const uint32_t curK = Min(baseK, curSlabK - kRelInSlab);

                if (subStepGlobal >= l0BBufs) {
                    WaitFlag<HardEvent::M_MTE1>(evL0);
                }
                if (!l0AResident) {
                    if (gs == 0U && sub == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    }
                    LoadL1AToL0A<TX1>(l0A[l0Slot], l1A, m16, m32, K32, kRelGlobal, curK);
                }
                if (sub == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                }
                LoadL1BToL0B<TX2>(l0B[l0Slot], l1B, curN16, curN32, curSlabK32, kRelInSlab, curK);
                SetFlag<HardEvent::MTE1_M>(evL0);

                if (sub + 1U == subCount) {
                    const uint32_t pf = gs + nL1Slots;
                    if (pf < totalSlabs) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                        const uint32_t pfT = pf / numKSlabs;
                        const uint32_t pfKs = pf % numKSlabs;
                        const uint32_t nOffP = nStart + pfT * tileN;
                        const uint32_t curNP = Min(tileN, nStart + myN - nOffP);
                        const uint32_t kOffP = pfKs * slabK;
                        const uint32_t curSKP = Min(slabK, K - kOffP);
                        LoadX2TileToL1<TX2>(l1B, bGm, kOffP, nOffP, curSKP, curNP, K, N, preferZStrip);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                    }
                }

                WaitFlag<HardEvent::MTE1_M>(evL0);
                if (ksSlab == 0U && sub == 0U && t >= locBufs) {
                    WaitFlag<HardEvent::FIX_M>(evC);
                }
                if (smallFractals && curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                MmadParams mm{};
                mm.m = effM;
                mm.n = static_cast<uint16_t>(curNAlign);
                mm.k = static_cast<uint16_t>(curK);
                mm.cmatrixInitVal = (ksSlab == 0U && sub == 0U);
                if (l0AResident) {

                    Mmad(l0C[cSlot], l0A[0][kRelGlobal * 16U], l0B[l0Slot], mm);
                } else {
                    Mmad(l0C[cSlot], l0A[l0Slot], l0B[l0Slot], mm);
                }
                if (smallFractals && curK < 512U) {
                    PipeBarrier<PIPE_M>();
                }
                if (subStepGlobal + l0BBufs < totalSubSteps) {
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }
            }

            if (ksSlab + 1U == numKSlabs) {
                if (smallFractals) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_FIX>(evC);
                WaitFlag<HardEvent::M_FIX>(evC);

                if (t >= ringSlots) {
                    CrossCoreWaitFlag(9);
                }
                const uint32_t rSlot = t % ringSlots;
                FixpipeParamsV220 fx{};
                fx.mSize = static_cast<uint16_t>(M);
                fx.nSize = static_cast<uint16_t>(curN16);
                fx.srcStride = static_cast<uint16_t>(m16);
                fx.dstStride = curN16;
                fx.ndNum = 1U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pGm[ringBase + static_cast<uint64_t>(rSlot) * slotStride], l0C[cSlot], fx);
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                if (t + locBufs < myTiles) {
                    SetFlag<HardEvent::FIX_M>(evC);
                }
            }
        }

        const uint32_t pending = Min(ringSlots, myTiles);
        for (uint32_t d = 0U; d < pending; ++d) {
            CrossCoreWaitFlag(9);
        }
        return;
    }

    if ASCEND_IS_AIV {
        InitAivState();
        const uint32_t core = blkIdx >> 1U;
        const uint32_t peer = blkIdx & 1U;
        if (core >= usedAic) {
            return;
        }
        uint32_t nStart = 0U, myN = 0U;
        ComputeBalancedRange(N, partGrain, usedAic, core, nStart, myN);
        if (myN == 0U) {
            return;
        }
        const uint32_t epTileN = splitSubN ? cTileN : tileN;
        const uint32_t myTiles = (myN + epTileN - 1U) / epTileN;

        GlobalTensor<float> channelGm, tokenGm;
        GlobalTensor<int32_t> partialGm;
        GlobalTensor<bfloat16_t> outGm;
        channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        constexpr uint32_t CHUNK_ELEMS = 8192U;
        LocalTensor<float> ubTk(TPosition::VECCALC, 0U, 256U);
        LocalTensor<float> ubCh[2] = {
            LocalTensor<float>(TPosition::VECCALC, 1024U, 1024U),
            LocalTensor<float>(TPosition::VECCALC, 5120U, 1024U)
        };
        LocalTensor<float> ubTkBrc(TPosition::VECCALC, 9216U, 2048U);
        LocalTensor<float> ubScaleMat(TPosition::VECCALC, 17408U, CHUNK_ELEMS);
        LocalTensor<int32_t> ubAcc[2] = {
            LocalTensor<int32_t>(TPosition::VECCALC, 50176U, CHUNK_ELEMS),
            LocalTensor<int32_t>(TPosition::VECCALC, 82944U, CHUNK_ELEMS)
        };
        LocalTensor<float> ubF32(TPosition::VECCALC, 115712U, CHUNK_ELEMS);
        LocalTensor<bfloat16_t> ubOut[2] = {
            LocalTensor<bfloat16_t>(TPosition::VECCALC, 148480U, CHUNK_ELEMS),
            LocalTensor<bfloat16_t>(TPosition::VECCALC, 164864U, CHUNK_ELEMS)
        };

        const uint32_t rFirst = (peer == 0U) ? 0U : (M >> 1U);
        const uint32_t rLast = (peer == 0U) ? (M >> 1U) : M;
        const uint32_t myRows = (rLast > rFirst) ? (rLast - rFirst) : 0U;
        const bool scalarCh = (td->channelScaleCount == 1U);
        const bool scalarTk = (td->tokenScaleCount == 1U);
        const uint64_t ringBase = static_cast<uint64_t>(core) * aicRingStride;

        if (myRows == 0U) {
            for (uint32_t t = 0U; t < myTiles; ++t) {
                CrossCoreWaitFlag(8);
                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
            }
            return;
        }

        if (scalarTk) {
            DataCopyPad(ubTk, tokenGm, {1U, 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        } else {
            DataCopyPad(ubTk, tokenGm[rFirst], {1U, myRows * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        }
        if (scalarCh) {
            DataCopyPad(ubCh[0], channelGm, {1U, 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const float chScalarVal = scalarCh ? ubCh[0].GetValue(0) : 0.0f;
        if (scalarTk) {
            Duplicate(ubTk, ubTk.GetValue(0), Align32(myRows, 8U));
            PipeBarrier<PIPE_V>();
        }
        const BrcbRepeatParams brcbParams(1U, 8U);
        Brcb(ubTkBrc, ubTk, static_cast<uint8_t>((myRows + 7U) >> 3U), brcbParams);
        PipeBarrier<PIPE_V>();
        if (scalarCh) {
            Duplicate(ubCh[0], chScalarVal, Align32(epTileN, 16U));
            PipeBarrier<PIPE_V>();
        }

        const bool nMod16 = ((N & 15U) == 0U);
        uint32_t outIter = 0U;

        for (uint32_t t = 0U; t < myTiles; ++t) {
            const uint32_t nOff = nStart + t * epTileN;
            const uint32_t curN = Min(epTileN, nStart + myN - nOff);
            const uint32_t curN16 = Align32(curN, 16U);
            const uint32_t rSlot = t % ringSlots;
            const uint32_t maxChunkR = Min(128U, CHUNK_ELEMS / curN16);
            const bool singleChunk = (myRows <= maxChunkR);
            const uint8_t rowBlkF32 = static_cast<uint8_t>(curN16 >> 3U);
            const BinaryRepeatParams scaleMulParams(1U, 1U, 0U, rowBlkF32, 0U, 1U);
            const uint32_t chSlot = scalarCh ? 0U : (t & 1U);
            const event_t evCh = static_cast<event_t>(2U + chSlot);

            if (!scalarCh) {
                if (t >= 2U) {
                    WaitFlag<HardEvent::V_MTE2>(evCh);
                }
                if ((curN & 7U) == 0U && (nOff & 7U) == 0U) {
                    DataCopy(ubCh[chSlot], channelGm[nOff], curN);
                } else {
                    DataCopyPad(ubCh[chSlot], channelGm[nOff], {1U, curN * 4U, 0U, 0U, 0U},
                                DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                }
                SetFlag<HardEvent::MTE2_V>(evCh);
                WaitFlag<HardEvent::MTE2_V>(evCh);
            }
            if (singleChunk) {
                for (uint32_t col = 0U; col < curN16; col += 64U) {
                    const uint64_t msk = static_cast<uint64_t>(Min(64U, curN16 - col));
                    Mul(ubScaleMat[col], ubCh[chSlot][col], ubTkBrc, msk, static_cast<uint8_t>(myRows), scaleMulParams);
                }
                if (!scalarCh) {
                    SetFlag<HardEvent::V_MTE2>(evCh);
                }
                PipeBarrier<PIPE_V>();
            }

            CrossCoreWaitFlag(8);

            const uint64_t slotBase = ringBase + static_cast<uint64_t>(rSlot) * slotStride;
            const bool fast2DOut = nMod16 && ((curN & 15U) == 0U) && ((nOff & 15U) == 0U) &&
                                   (((N - curN) >> 4U) <= 65535U);

            for (uint32_t rDone = 0U; rDone < myRows; rDone += maxChunkR, ++outIter) {
                const uint32_t curR = Min(maxChunkR, myRows - rDone);
                const uint32_t elems = curR * curN16;
                const uint32_t oSlot = outIter & 1U;
                const event_t evO = static_cast<event_t>(oSlot);

                if (!singleChunk) {
                    for (uint32_t col = 0U; col < curN16; col += 64U) {
                        const uint64_t msk = static_cast<uint64_t>(Min(64U, curN16 - col));
                        Mul(ubScaleMat[col], ubCh[chSlot][col], ubTkBrc[rDone * 8U],
                            msk, static_cast<uint8_t>(curR), scaleMulParams);
                    }
                    if (!scalarCh && (rDone + maxChunkR >= myRows)) {
                        SetFlag<HardEvent::V_MTE2>(evCh);
                    }
                    PipeBarrier<PIPE_V>();
                }

                if (outIter >= 2U) {
                    WaitFlag<HardEvent::V_MTE2>(evO);
                }
                DataCopy(ubAcc[oSlot], partialGm[slotBase + static_cast<uint64_t>(rFirst + rDone) * curN16], elems);
                SetFlag<HardEvent::MTE2_V>(evO);
                if (rDone + maxChunkR >= myRows) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }
                WaitFlag<HardEvent::MTE2_V>(evO);

                Cast(ubF32, ubAcc[oSlot], RoundMode::CAST_NONE, elems);
                SetFlag<HardEvent::V_MTE2>(evO);
                PipeBarrier<PIPE_V>();
                Mul(ubF32, ubF32, ubScaleMat, elems);
                PipeBarrier<PIPE_V>();
                if (outIter >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evO);
                }
                Cast(ubOut[oSlot], ubF32, RoundMode::CAST_RINT, elems);
                SetFlag<HardEvent::V_MTE3>(evO);
                WaitFlag<HardEvent::V_MTE3>(evO);

                const uint64_t outBase = static_cast<uint64_t>(rFirst + rDone) * N + nOff;
                if (fast2DOut) {
                    DataCopyParams pOut{static_cast<uint16_t>(curR), static_cast<uint16_t>(curN >> 4U),
                                        0U, static_cast<uint16_t>((N - curN) >> 4U)};
                    DataCopy(outGm[outBase], ubOut[oSlot], pOut);
                } else {
                    for (uint32_t r = 0U; r < curR; ++r) {
                        DataCopyPad(outGm[outBase + static_cast<uint64_t>(r) * N],
                                    ubOut[oSlot][r * curN16], {1U, curN * 2U, 0U, 0U, 0U});
                    }
                }
                SetFlag<HardEvent::MTE3_V>(evO);
            }
        }
        if (!scalarCh) {
            if (myTiles >= 1U) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((myTiles - 1U) & 1U)));
            }
            if (myTiles >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((myTiles - 2U) & 1U)));
            }
        }
        if (outIter >= 1U) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((outIter - 1U) & 1U));
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 1U) & 1U));
        }
        if (outIter >= 2U) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((outIter - 2U) & 1U));
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 2U) & 1U));
        }
    }
}

template <bool TX1, bool TX2>
__aicore__ inline void RunStreamRepackDirectNz(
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
    const uint32_t M = td->m;
    const uint32_t N = td->n;
    const uint32_t K = td->k;
    const uint32_t K32 = Align32(K, 32U);
    const uint32_t m16 = td->m16;
    const uint32_t m32 = Align32(M, 32U);
    const uint32_t mAlign = TX1 ? m32 : m16;
    const uint32_t n16 = td->n16;
    const uint32_t n32 = td->n32;
    const uint32_t nAlign = TX2 ? n16 : n32;
    const uint32_t tileM = td->tileM;
    const uint32_t tileN = td->tileN;
    const uint32_t baseK = td->baseK;
    const uint32_t nL1Slots = td->nL1Slots;
    const uint32_t ringSlots = td->ringSlots;
    const uint32_t rowStride = td->rowStride;
    const uint32_t slotStride = td->slotStride;
    const uint32_t aicRingStride = td->aicRingStride;
    const uint32_t usedAic = td->usedAic;
    const bool l0BResident = (td->subMode & 1U) != 0U;
    const uint32_t partGrain = (td->kUnit >= 64U) ? td->kUnit : 64U;

    if constexpr (TX1) {

        const uint32_t superM = td->preDepth;
        const uint32_t tileBytes = tileM * K;
        const uint32_t tilesPerSuper = (superM + tileM - 1U) / tileM;

        if ASCEND_IS_AIC {
            InitAicState();
            if (blkIdx >= usedAic) {
                return;
            }
            uint32_t mStart = 0U, myM = 0U;
            ComputeBalancedRange(M, partGrain, usedAic, blkIdx, mStart, myM);
            if (myM == 0U) {
                return;
            }

            GlobalTensor<int8_t> bGm, l2BufGm;
            GlobalTensor<int32_t> pGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            l2BufGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                partials + td->x2PadBaseBytes + static_cast<uint64_t>(blkIdx) * 2ULL * td->x2PadSlotBytes));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t l1BBytes = Align32(nAlign * K32, 512U);
            const uint32_t l1ASize = Align32(Align32(tileM, 32U) * K32, 512U);
            const uint32_t l1ABase = l0BResident ? 0U : l1BBytes;
            const uint64_t ringBase = static_cast<uint64_t>(blkIdx) * aicRingStride;

            LocalTensor<int8_t> l1B(TPosition::B1, 0U, l1BBytes);
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 32768U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 32768U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, l0BResident ? 65536U : 32768U),
                LocalTensor<int8_t>(TPosition::B2, l0BResident ? 0U : 32768U, 32768U)
            };
            LocalTensor<int32_t> l0C[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 16384U),
                LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
            };

            LoadX2TileToL1<TX2>(l1B, bGm, 0U, 0U, K, N, K, N, false);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
            if (l0BResident) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                LoadL1BToL0B<TX2>(l0B[0], l1B, n16, n32, K32, 0U, K);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
            }

            const uint32_t numSuper = (myM + superM - 1U) / superM;
            const uint32_t totalTiles = (myM + tileM - 1U) / tileM;
            const uint32_t subCount = (K + baseK - 1U) / baseK;
            const uint32_t totalSubSteps = totalTiles * subCount;
            uint32_t globalTile = 0U;
            uint32_t subStepGlobal = 0U;

            for (uint32_t s = 0U; s < numSuper; ++s) {
                const uint32_t curSuperM = Min(superM, myM - s * superM);
                const uint32_t sTiles = (curSuperM + tileM - 1U) / tileM;
                const uint64_t bufBase = static_cast<uint64_t>(s & 1U) * td->x2PadSlotBytes;

                CrossCoreWaitFlag(10);

                const uint32_t preN = Min(nL1Slots, sTiles);
                for (uint32_t lt = 0U; lt < preN; ++lt) {
                    LocalTensor<int8_t> l1A(TPosition::A1, l1ABase + lt * l1ASize, l1ASize);
                    const uint32_t curM = Min(tileM, curSuperM - lt * tileM);
                    DataCopy(l1A, l2BufGm[bufBase + static_cast<uint64_t>(lt) * tileBytes], curM * K);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(lt));
                }
                if (preN == sTiles && (s + 2U < numSuper)) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(11);
                }

                for (uint32_t lt = 0U; lt < sTiles; ++lt, ++globalTile) {
                    const uint32_t l1Slot = lt % nL1Slots;
                    const uint32_t cSlot = globalTile & 1U;
                    const event_t evC = static_cast<event_t>(cSlot);
                    const uint32_t curM = Min(tileM, curSuperM - lt * tileM);
                    const uint32_t curM16 = Align32(curM, 16U);
                    const uint32_t curM32 = Align32(curM, 32U);
                    LocalTensor<int8_t> l1A(TPosition::A1, l1ABase + l1Slot * l1ASize, l1ASize);

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRel = sub * baseK;
                        const uint32_t curK = Min(baseK, K - kRel);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        LoadL1AToL0A<true>(l0A[l0Slot], l1A, curM16, curM32, K32, kRel, curK);
                        if (!l0BResident) {
                            if (globalTile == 0U && sub == 0U) {
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                            }
                            LoadL1BToL0B<TX2>(l0B[l0Slot], l1B, n16, n32, K32, kRel, curK);
                        }
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (sub + 1U == subCount) {
                            const uint32_t pf = lt + nL1Slots;
                            if (pf < sTiles) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t curMP = Min(tileM, curSuperM - pf * tileM);
                                DataCopy(l1A, l2BufGm[bufBase + static_cast<uint64_t>(pf) * tileBytes], curMP * K);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                                if (pf + 1U == sTiles && (s + 2U < numSuper)) {
                                    CrossCoreSetFlag<0x2, PIPE_MTE2>(11);
                                }
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (sub == 0U && globalTile >= 2U) {
                            WaitFlag<HardEvent::FIX_M>(evC);
                        }
                        MmadParams mm{};
                        mm.m = static_cast<uint16_t>(curM);
                        mm.n = static_cast<uint16_t>(nAlign);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (sub == 0U);
                        if (l0BResident) {
                            Mmad(l0C[cSlot], l0A[l0Slot], l0B[0][kRel * nAlign], mm);
                        } else {
                            Mmad(l0C[cSlot], l0A[l0Slot], l0B[l0Slot], mm);
                        }
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }

                    SetFlag<HardEvent::M_FIX>(evC);
                    WaitFlag<HardEvent::M_FIX>(evC);

                    const uint32_t ringGroups = ringSlots / tilesPerSuper;
                    if (lt == 0U && s >= ringGroups) {
                        CrossCoreWaitFlag(9);
                    }
                    const uint32_t rSlot = (s % ringGroups) * tilesPerSuper + lt;
                    FixpipeParamsV220 fx{};
                    fx.mSize = static_cast<uint16_t>(curM);
                    fx.nSize = static_cast<uint16_t>(n16);
                    fx.srcStride = static_cast<uint16_t>(curM16);
                    fx.dstStride = rowStride;
                    fx.ndNum = 1U;
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                        pGm[ringBase + static_cast<uint64_t>(rSlot) * slotStride], l0C[cSlot], fx);
                    if (lt + 1U == sTiles) {
                        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                    }
                    if (globalTile + 2U < totalTiles) {
                        SetFlag<HardEvent::FIX_M>(evC);
                    }
                }
                if (s + 1U < numSuper) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
            }

            const uint32_t ringGroups = ringSlots / tilesPerSuper;
            const uint32_t pending = Min(ringGroups, numSuper);
            for (uint32_t d = 0U; d < pending; ++d) {
                CrossCoreWaitFlag(9);
            }
            return;
        }

        if ASCEND_IS_AIV {
            InitAivState();
            const uint32_t core = blkIdx >> 1U;
            const uint32_t peer = blkIdx & 1U;
            if (core >= usedAic) {
                return;
            }
            uint32_t mStart = 0U, myM = 0U;
            ComputeBalancedRange(M, partGrain, usedAic, core, mStart, myM);
            if (myM == 0U) {
                return;
            }

            GlobalTensor<int8_t> aGm, l2BufGm;
            GlobalTensor<float> channelGm, tokenGm;
            GlobalTensor<int32_t> partialGm;
            GlobalTensor<bfloat16_t> outGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            l2BufGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                partials + td->x2PadBaseBytes + static_cast<uint64_t>(core) * 2ULL * td->x2PadSlotBytes));
            channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
            tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
            partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

            const uint64_t ringBase = static_cast<uint64_t>(core) * aicRingStride;
            const uint32_t halfK = (K >> 1U) & ~31U;
            const uint32_t k0Pro = (peer == 0U) ? 0U : halfK;
            const uint32_t myKPro = (peer == 0U) ? halfK : (K - halfK);
            const uint32_t numSuper = (myM + superM - 1U) / superM;
            const uint32_t ringGroups = ringSlots / tilesPerSuper;

            {
                LocalTensor<int8_t> ubIn0(TPosition::VECCALC, 0U, 34816U);
                LocalTensor<int8_t> ubIn1(TPosition::VECCALC, 34816U, 34816U);
                LocalTensor<int8_t> ubNz0(TPosition::VECCALC, 69632U, 32768U);
                LocalTensor<int8_t> ubNz1(TPosition::VECCALC, 102400U, 32768U);
                const uint32_t curS0 = Min(superM, myM);
                AivRepackToDirectNz(aGm, l2BufGm[0], ubIn0, ubIn1, ubNz0, ubNz1, k0Pro, myKPro, mStart, curS0, M, K);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
            }

            if (peer == 0U) {

                LocalTensor<int8_t> ubIn0(TPosition::VECCALC, 0U, 34816U);
                LocalTensor<int8_t> ubIn1(TPosition::VECCALC, 34816U, 34816U);
                LocalTensor<int8_t> ubNz0(TPosition::VECCALC, 69632U, 32768U);
                LocalTensor<int8_t> ubNz1(TPosition::VECCALC, 102400U, 32768U);
                for (uint32_t s = 0U; s < numSuper; ++s) {
                    if (s + 1U < numSuper) {
                        if (s >= 1U) {
                            CrossCoreWaitFlag(11);
                        }
                        const uint32_t nxtOff = mStart + (s + 1U) * superM;
                        const uint32_t curSN = Min(superM, myM - (s + 1U) * superM);
                        const uint64_t nxtBuf = static_cast<uint64_t>((s + 1U) & 1U) * td->x2PadSlotBytes;
                        AivRepackToDirectNz(aGm, l2BufGm[nxtBuf], ubIn0, ubIn1, ubNz0, ubNz1,
                                            0U, K, nxtOff, curSN, M, K);
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
                    }

                    CrossCoreSetFlag<0x1, PIPE_MTE3>(15);
                    CrossCoreWaitFlag(15);
                    if (s >= 1U) {
                        CrossCoreWaitFlag(8);
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }
                }

                CrossCoreWaitFlag(8);
                CrossCoreSetFlag<0x1, PIPE_MTE3>(15);
                CrossCoreWaitFlag(15);
                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                return;
            }

            constexpr uint32_t CHUNK_E = 8192U;
            LocalTensor<float> ubCh(TPosition::VECCALC, 0U, 256U);
            LocalTensor<float> ubTk[2] = {
                LocalTensor<float>(TPosition::VECCALC, 1024U, 256U),
                LocalTensor<float>(TPosition::VECCALC, 2048U, 256U)
            };
            LocalTensor<float> ubTkBrc(TPosition::VECCALC, 3072U, 2048U);
            LocalTensor<float> ubScaleMat(TPosition::VECCALC, 11264U, CHUNK_E);
            LocalTensor<int32_t> ubAcc[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 44032U, CHUNK_E),
                LocalTensor<int32_t>(TPosition::VECCALC, 76800U, CHUNK_E)
            };
            LocalTensor<float> ubF32(TPosition::VECCALC, 109568U, CHUNK_E);
            LocalTensor<bfloat16_t> ubOut[2] = {
                LocalTensor<bfloat16_t>(TPosition::VECCALC, 142336U, CHUNK_E),
                LocalTensor<bfloat16_t>(TPosition::VECCALC, 158720U, CHUNK_E)
            };

            const bool scalarCh = (td->channelScaleCount == 1U);
            const bool scalarTk = (td->tokenScaleCount == 1U);
            const bool nAligned16 = (N == rowStride);

            DataCopyPad(ubCh, channelGm, {1U, td->channelScaleCount * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            if (scalarTk) {
                DataCopyPad(ubTk[0], tokenGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (scalarCh) {
                Duplicate(ubCh, ubCh.GetValue(0), rowStride);
                PipeBarrier<PIPE_V>();
            }
            if (scalarTk) {
                Muls(ubCh, ubCh, ubTk[0].GetValue(0), rowStride);
                PipeBarrier<PIPE_V>();
            }

            const uint32_t maxChunkR = Min(240U, CHUNK_E / rowStride);
            const uint8_t rowBlkF32 = static_cast<uint8_t>(rowStride >> 3U);
            const BinaryRepeatParams scaleMulParams(1U, 1U, 0U, rowBlkF32, 0U, 1U);
            const BrcbRepeatParams brcbParams(1U, 8U);
            uint32_t outIter = 0U;
            uint32_t tkIter = 0U;

            for (uint32_t s = 0U; s <= numSuper; ++s) {
                if (s >= 1U) {
                    const uint32_t epS = s - 1U;
                    const uint32_t sBaseM = mStart + epS * superM;
                    const uint32_t curSuperM = Min(superM, myM - epS * superM);
                    const uint32_t sTiles = (curSuperM + tileM - 1U) / tileM;
                    const uint32_t gSlot = epS % ringGroups;
                    CrossCoreWaitFlag(8);
                    for (uint32_t lt = 0U; lt < sTiles; ++lt) {
                        const uint32_t mOff = sBaseM + lt * tileM;
                        const uint32_t curM = Min(tileM, curSuperM - lt * tileM);
                        const uint32_t rSlot = gSlot * tilesPerSuper + lt;
                        const bool singleChunk = (curM <= maxChunkR);
                        if (!scalarTk) {
                            const uint32_t tkSlot = tkIter & 1U;
                            const event_t evTk = static_cast<event_t>(2U + tkSlot);
                            if (tkIter >= 2U) {
                                WaitFlag<HardEvent::V_MTE2>(evTk);
                            }
                            DataCopyPad(ubTk[tkSlot], tokenGm[mOff], {1U, curM * 4U, 0U, 0U, 0U},
                                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
                            SetFlag<HardEvent::MTE2_V>(evTk);
                            WaitFlag<HardEvent::MTE2_V>(evTk);
                            Brcb(ubTkBrc, ubTk[tkSlot], static_cast<uint8_t>((curM + 7U) >> 3U), brcbParams);
                            SetFlag<HardEvent::V_MTE2>(evTk);
                            PipeBarrier<PIPE_V>();
                            ++tkIter;
                        }
                        if (singleChunk) {
                            if (scalarTk) {
                                for (uint32_t r = 0U; r < curM; ++r) {
                                    DataCopy(ubScaleMat[r * rowStride], ubCh, rowStride);
                                }
                            } else {
                                for (uint32_t col = 0U; col < rowStride; col += 64U) {
                                    const uint64_t msk = static_cast<uint64_t>(Min(64U, rowStride - col));
                                    Mul(ubScaleMat[col], ubCh[col], ubTkBrc, msk, static_cast<uint8_t>(curM), scaleMulParams);
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        const uint64_t slotBase = ringBase + static_cast<uint64_t>(rSlot) * slotStride;
                        for (uint32_t rDone = 0U; rDone < curM; rDone += maxChunkR, ++outIter) {
                            const uint32_t curR = Min(maxChunkR, curM - rDone);
                            const uint32_t elems = curR * rowStride;
                            const uint32_t oSlot = outIter & 1U;
                            const event_t evO = static_cast<event_t>(oSlot);
                            if (!singleChunk) {
                                if (scalarTk) {
                                    for (uint32_t r = 0U; r < curR; ++r) {
                                        DataCopy(ubScaleMat[r * rowStride], ubCh, rowStride);
                                    }
                                } else {
                                    for (uint32_t col = 0U; col < rowStride; col += 64U) {
                                        const uint64_t msk = static_cast<uint64_t>(Min(64U, rowStride - col));
                                        Mul(ubScaleMat[col], ubCh[col], ubTkBrc[rDone * 8U],
                                            msk, static_cast<uint8_t>(curR), scaleMulParams);
                                    }
                                }
                                PipeBarrier<PIPE_V>();
                            }
                            if (outIter >= 2U) {
                                WaitFlag<HardEvent::V_MTE2>(evO);
                            }
                            DataCopy(ubAcc[oSlot], partialGm[slotBase + static_cast<uint64_t>(rDone) * rowStride], elems);
                            SetFlag<HardEvent::MTE2_V>(evO);
                            if ((lt + 1U == sTiles) && (rDone + maxChunkR >= curM)) {
                                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                            }
                            WaitFlag<HardEvent::MTE2_V>(evO);
                            Cast(ubF32, ubAcc[oSlot], RoundMode::CAST_NONE, elems);
                            SetFlag<HardEvent::V_MTE2>(evO);
                            PipeBarrier<PIPE_V>();
                            Mul(ubF32, ubF32, ubScaleMat, elems);
                            PipeBarrier<PIPE_V>();
                            if (outIter >= 2U) {
                                WaitFlag<HardEvent::MTE3_V>(evO);
                            }
                            Cast(ubOut[oSlot], ubF32, RoundMode::CAST_RINT, elems);
                            SetFlag<HardEvent::V_MTE3>(evO);
                            WaitFlag<HardEvent::V_MTE3>(evO);
                            const uint64_t outRowOff = static_cast<uint64_t>(mOff + rDone) * N;
                            if (nAligned16) {
                                DataCopy(outGm[outRowOff], ubOut[oSlot], elems);
                            } else {
                                for (uint32_t r = 0U; r < curR; ++r) {
                                    DataCopyPad(outGm[outRowOff + static_cast<uint64_t>(r) * N],
                                                ubOut[oSlot][r * rowStride], {1U, N * 2U, 0U, 0U, 0U});
                                }
                            }
                            SetFlag<HardEvent::MTE3_V>(evO);
                        }
                    }
                }
                CrossCoreSetFlag<0x1, PIPE_MTE2>(15);
                CrossCoreWaitFlag(15);
                if (s + 1U < numSuper) {
                    if (s >= 1U) {
                        CrossCoreWaitFlag(11);
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
                }
            }

            if (tkIter >= 1U) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((tkIter - 1U) & 1U)));
            }
            if (tkIter >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((tkIter - 2U) & 1U)));
            }
            if (outIter >= 1U) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((outIter - 1U) & 1U));
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 1U) & 1U));
            }
            if (outIter >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((outIter - 2U) & 1U));
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 2U) & 1U));
            }
            return;
        }

    } else if constexpr (!TX1 && !TX2) {

        const uint32_t superN = td->preDepth;
        const uint32_t tileBytes = tileN * K;
        const uint32_t groupTiles = 4U;

        if ASCEND_IS_AIC {
            InitAicState();
            if (blkIdx >= usedAic) {
                return;
            }
            uint32_t nStart = 0U, myN = 0U;
            ComputeBalancedRange(N, partGrain, usedAic, blkIdx, nStart, myN);
            if (myN == 0U) {
                return;
            }

            GlobalTensor<int8_t> aGm, l2BufGm;
            GlobalTensor<int32_t> pGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            l2BufGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                partials + td->x2PadBaseBytes + static_cast<uint64_t>(blkIdx) * 2ULL * td->x2PadSlotBytes));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));

            const uint32_t l1ABytes = Align32(mAlign * K32, 512U);
            const uint32_t l1BSize = Align32(Align32(tileN, 32U) * K32, 512U);
            const uint32_t l1BBase = l1ABytes;
            const uint64_t ringBase = static_cast<uint64_t>(blkIdx) * aicRingStride;
            const uint16_t effM = static_cast<uint16_t>((M == 1U) ? 2U : M);

            LocalTensor<int8_t> l1A(TPosition::A1, 0U, l1ABytes);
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

            LoadX1TileToL1<false>(l1A, aGm, 0U, 0U, M, K, M, K, false);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);

            const uint32_t numSuper = (myN + superN - 1U) / superN;
            const uint32_t totalTiles = (myN + tileN - 1U) / tileN;
            const uint32_t subCount = (K + baseK - 1U) / baseK;
            const uint32_t totalSubSteps = totalTiles * subCount;
            const uint32_t ringGroups = ringSlots / groupTiles;
            uint32_t globalTile = 0U;
            uint32_t globalGroup = 0U;
            uint32_t subStepGlobal = 0U;

            for (uint32_t s = 0U; s < numSuper; ++s) {
                const uint32_t curSuperN = Min(superN, myN - s * superN);
                const uint32_t sTiles = (curSuperN + tileN - 1U) / tileN;
                const uint64_t bufBase = static_cast<uint64_t>(s & 1U) * td->x2PadSlotBytes;

                CrossCoreWaitFlag(10);

                const uint32_t preN = Min(nL1Slots, sTiles);
                for (uint32_t lt = 0U; lt < preN; ++lt) {
                    LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + lt * l1BSize, l1BSize);
                    const uint32_t curN = Min(tileN, curSuperN - lt * tileN);
                    DataCopy(l1B, l2BufGm[bufBase + static_cast<uint64_t>(lt) * tileBytes], curN * K);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(lt));
                }
                if (preN == sTiles && (s + 2U < numSuper)) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(11);
                }

                for (uint32_t lt = 0U; lt < sTiles; ++lt, ++globalTile) {
                    const uint32_t l1Slot = lt % nL1Slots;
                    const uint32_t cSlot = globalTile & 1U;
                    const event_t evC = static_cast<event_t>(cSlot);
                    const uint32_t curN = Min(tileN, curSuperN - lt * tileN);
                    const uint32_t curN16 = Align32(curN, 16U);
                    const uint32_t curN32 = Align32(curN, 32U);
                    LocalTensor<int8_t> l1B(TPosition::B1, l1BBase + l1Slot * l1BSize, l1BSize);

                    for (uint32_t sub = 0U; sub < subCount; ++sub, ++subStepGlobal) {
                        const uint32_t l0Slot = subStepGlobal & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint32_t kRel = sub * baseK;
                        const uint32_t curK = Min(baseK, K - kRel);

                        if (subStepGlobal >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (globalTile == 0U && sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                        }
                        LoadL1AToL0A<false>(l0A[l0Slot], l1A, m16, m32, K32, kRel, curK);
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                        }
                        LoadL1BToL0B<false>(l0B[l0Slot], l1B, curN16, curN32, K32, kRel, curK);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        if (sub + 1U == subCount) {
                            const uint32_t pf = lt + nL1Slots;
                            if (pf < sTiles) {
                                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                                const uint32_t curNP = Min(tileN, curSuperN - pf * tileN);
                                DataCopy(l1B, l2BufGm[bufBase + static_cast<uint64_t>(pf) * tileBytes], curNP * K);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                                if (pf + 1U == sTiles && (s + 2U < numSuper)) {
                                    CrossCoreSetFlag<0x2, PIPE_MTE2>(11);
                                }
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (sub == 0U && globalTile >= 2U) {
                            WaitFlag<HardEvent::FIX_M>(evC);
                        }
                        MmadParams mm{};
                        mm.m = effM;
                        mm.n = static_cast<uint16_t>(curN32);
                        mm.k = static_cast<uint16_t>(curK);
                        mm.cmatrixInitVal = (sub == 0U);
                        Mmad(l0C[cSlot], l0A[l0Slot], l0B[l0Slot], mm);
                        if (subStepGlobal + 2U < totalSubSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }

                    SetFlag<HardEvent::M_FIX>(evC);
                    WaitFlag<HardEvent::M_FIX>(evC);

                    const uint32_t inGrp = lt % groupTiles;
                    if (inGrp == 0U && globalGroup >= ringGroups) {
                        CrossCoreWaitFlag(9);
                    }
                    const uint32_t rSlot = (globalGroup % ringGroups) * groupTiles + inGrp;
                    FixpipeParamsV220 fx{};
                    fx.mSize = static_cast<uint16_t>(M);
                    fx.nSize = static_cast<uint16_t>(curN16);
                    fx.srcStride = static_cast<uint16_t>(m16);
                    fx.dstStride = curN16;
                    fx.ndNum = 1U;
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                        pGm[ringBase + static_cast<uint64_t>(rSlot) * slotStride], l0C[cSlot], fx);
                    if (inGrp + 1U == groupTiles || lt + 1U == sTiles) {
                        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                        ++globalGroup;
                    }
                    if (globalTile + 2U < totalTiles) {
                        SetFlag<HardEvent::FIX_M>(evC);
                    }
                }
                if (s + 1U < numSuper) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
            }

            const uint32_t pending = Min(ringGroups, globalGroup);
            for (uint32_t d = 0U; d < pending; ++d) {
                CrossCoreWaitFlag(9);
            }
            return;
        }

        if ASCEND_IS_AIV {
            InitAivState();
            const uint32_t core = blkIdx >> 1U;
            const uint32_t peer = blkIdx & 1U;
            if (core >= usedAic) {
                return;
            }
            uint32_t nStart = 0U, myN = 0U;
            ComputeBalancedRange(N, partGrain, usedAic, core, nStart, myN);
            if (myN == 0U) {
                return;
            }

            GlobalTensor<int8_t> bGm, l2BufGm;
            GlobalTensor<float> channelGm, tokenGm;
            GlobalTensor<int32_t> partialGm;
            GlobalTensor<bfloat16_t> outGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            l2BufGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                partials + td->x2PadBaseBytes + static_cast<uint64_t>(core) * 2ULL * td->x2PadSlotBytes));
            channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
            tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale));
            partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partials));
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

            const uint64_t ringBase = static_cast<uint64_t>(core) * aicRingStride;
            const uint32_t halfK = (K >> 1U) & ~31U;
            const uint32_t k0Pro = (peer == 0U) ? 0U : halfK;
            const uint32_t myKPro = (peer == 0U) ? halfK : (K - halfK);
            const uint32_t numSuper = (myN + superN - 1U) / superN;
            const uint32_t ringGroups = ringSlots / groupTiles;

            {
                LocalTensor<int8_t> ubIn0(TPosition::VECCALC, 0U, 34816U);
                LocalTensor<int8_t> ubIn1(TPosition::VECCALC, 34816U, 34816U);
                LocalTensor<int8_t> ubNz0(TPosition::VECCALC, 69632U, 32768U);
                LocalTensor<int8_t> ubNz1(TPosition::VECCALC, 102400U, 32768U);
                const uint32_t curS0 = Min(superN, myN);
                AivRepackToDirectNz(bGm, l2BufGm[0], ubIn0, ubIn1, ubNz0, ubNz1, k0Pro, myKPro, nStart, curS0, N, K);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
            }

            if (peer == 0U) {

                LocalTensor<int8_t> ubIn0(TPosition::VECCALC, 0U, 34816U);
                LocalTensor<int8_t> ubIn1(TPosition::VECCALC, 34816U, 34816U);
                LocalTensor<int8_t> ubNz0(TPosition::VECCALC, 69632U, 32768U);
                LocalTensor<int8_t> ubNz1(TPosition::VECCALC, 102400U, 32768U);
                for (uint32_t s = 0U; s < numSuper; ++s) {
                    if (s + 1U < numSuper) {
                        if (s >= 1U) {
                            CrossCoreWaitFlag(11);
                        }
                        const uint32_t nxtOff = nStart + (s + 1U) * superN;
                        const uint32_t curSN = Min(superN, myN - (s + 1U) * superN);
                        const uint64_t nxtBuf = static_cast<uint64_t>((s + 1U) & 1U) * td->x2PadSlotBytes;
                        AivRepackToDirectNz(bGm, l2BufGm[nxtBuf], ubIn0, ubIn1, ubNz0, ubNz1,
                                            0U, K, nxtOff, curSN, N, K);
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
                    }
                    CrossCoreSetFlag<0x1, PIPE_MTE3>(15);
                    CrossCoreWaitFlag(15);
                    if (s >= 1U) {
                        CrossCoreWaitFlag(8);
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }
                }
                CrossCoreWaitFlag(8);
                CrossCoreSetFlag<0x1, PIPE_MTE3>(15);
                CrossCoreWaitFlag(15);
                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                return;
            }

            constexpr uint32_t CHUNK_E = 8192U;
            LocalTensor<float> ubTk(TPosition::VECCALC, 0U, 256U);
            LocalTensor<float> ubCh[2] = {
                LocalTensor<float>(TPosition::VECCALC, 1024U, 512U),
                LocalTensor<float>(TPosition::VECCALC, 3072U, 512U)
            };
            LocalTensor<float> ubTkBrc(TPosition::VECCALC, 5120U, 2048U);
            LocalTensor<float> ubScaleMat(TPosition::VECCALC, 13312U, CHUNK_E);
            LocalTensor<int32_t> ubAcc[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 46080U, CHUNK_E),
                LocalTensor<int32_t>(TPosition::VECCALC, 78848U, CHUNK_E)
            };
            LocalTensor<float> ubF32(TPosition::VECCALC, 111616U, CHUNK_E);
            LocalTensor<bfloat16_t> ubOut[2] = {
                LocalTensor<bfloat16_t>(TPosition::VECCALC, 144384U, CHUNK_E),
                LocalTensor<bfloat16_t>(TPosition::VECCALC, 160768U, CHUNK_E)
            };

            const bool scalarCh = (td->channelScaleCount == 1U);
            const bool scalarTk = (td->tokenScaleCount == 1U);
            if (scalarTk) {
                DataCopyPad(ubTk, tokenGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            } else {
                DataCopyPad(ubTk, tokenGm, {1U, M * 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            }
            if (scalarCh) {
                DataCopyPad(ubCh[0], channelGm, {1U, 4U, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            const float chScalarVal = scalarCh ? ubCh[0].GetValue(0) : 0.0f;
            if (scalarTk) {
                Duplicate(ubTk, ubTk.GetValue(0), Align32(M, 8U));
                PipeBarrier<PIPE_V>();
            }
            const BrcbRepeatParams brcbParams(1U, 8U);
            Brcb(ubTkBrc, ubTk, static_cast<uint8_t>((M + 7U) >> 3U), brcbParams);
            PipeBarrier<PIPE_V>();
            if (scalarCh) {
                Duplicate(ubCh[0], chScalarVal, groupTiles * tileN);
                PipeBarrier<PIPE_V>();
            }

            const bool nMod16 = ((N & 15U) == 0U);
            uint32_t outIter = 0U;
            uint32_t chIter = 0U;

            for (uint32_t s = 0U; s <= numSuper; ++s) {
                if (s >= 1U) {
                    const uint32_t epS = s - 1U;
                    const uint32_t gOff = nStart + epS * superN;
                    const uint32_t grpN = Min(superN, myN - epS * superN);
                    const uint32_t grpN16 = Align32(grpN, 16U);
                    const uint32_t tCnt = (grpN + tileN - 1U) / tileN;
                    const uint32_t gSlot = epS % ringGroups;
                    const uint32_t maxChunkR = Min(128U, CHUNK_E / grpN16);
                    const uint8_t rowBlkF32 = static_cast<uint8_t>(grpN16 >> 3U);
                    const BinaryRepeatParams scaleMulParams(1U, 1U, 0U, rowBlkF32, 0U, 1U);
                    const uint32_t chSlot = scalarCh ? 0U : (chIter & 1U);
                    const event_t evCh = static_cast<event_t>(2U + chSlot);

                    if (!scalarCh) {
                        if (chIter >= 2U) {
                            WaitFlag<HardEvent::V_MTE2>(evCh);
                        }
                        DataCopy(ubCh[chSlot], channelGm[gOff], grpN);
                        SetFlag<HardEvent::MTE2_V>(evCh);
                        WaitFlag<HardEvent::MTE2_V>(evCh);
                        ++chIter;
                    }

                    CrossCoreWaitFlag(8);

                    const bool fast2DOut = nMod16 && ((grpN & 15U) == 0U) && ((gOff & 15U) == 0U) &&
                                           (((N - grpN) >> 4U) <= 65535U);
                    const uint32_t nRChunks = (M + maxChunkR - 1U) / maxChunkR;
                    const uint32_t rChunkPhase = (nRChunks > 1U && (M % maxChunkR == 0U)) ? (core % nRChunks) : 0U;
                    {
                        const uint32_t r0 = rChunkPhase * maxChunkR;
                        const uint32_t curR0 = Min(maxChunkR, M - r0);
                        for (uint32_t k = 0U; k < tCnt; ++k) {
                            const uint32_t subN = Min(tileN, grpN - k * tileN);
                            const uint32_t subN16 = Align32(subN, 16U);
                            const uint64_t sBase = ringBase + static_cast<uint64_t>(gSlot * groupTiles + k) * slotStride;
                            DataCopyParams pIn{static_cast<uint16_t>(curR0), static_cast<uint16_t>(subN16 >> 3U),
                                               0U, static_cast<uint16_t>((grpN16 - subN16) >> 3U)};
                            DataCopy(ubAcc[0][k * tileN],
                                     partialGm[sBase + static_cast<uint64_t>(r0) * subN16], pIn);
                        }
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                        if (nRChunks == 1U) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                    }

                    for (uint32_t ci = 0U; ci < nRChunks; ++ci, ++outIter) {
                        const uint32_t cReal = (ci + rChunkPhase < nRChunks) ? (ci + rChunkPhase) : (ci + rChunkPhase - nRChunks);
                        const uint32_t rDone = cReal * maxChunkR;
                        const uint32_t curR = Min(maxChunkR, M - rDone);
                        const uint32_t elems = curR * grpN16;
                        const uint32_t aSlot = ci & 1U;
                        const uint32_t aNxt = aSlot ^ 1U;
                        const event_t evAcc = static_cast<event_t>(4U + aSlot);
                        const event_t evAccNxt = static_cast<event_t>(4U + aNxt);
                        const uint32_t oSlot = outIter & 1U;
                        const event_t evO = static_cast<event_t>(oSlot);

                        for (uint32_t col = 0U; col < grpN16; col += 64U) {
                            const uint64_t msk = static_cast<uint64_t>(Min(64U, grpN16 - col));
                            Mul(ubScaleMat[col], ubCh[chSlot][col], ubTkBrc[rDone * 8U],
                                msk, static_cast<uint8_t>(curR), scaleMulParams);
                        }
                        if (!scalarCh && (ci + 1U == nRChunks)) {
                            SetFlag<HardEvent::V_MTE2>(evCh);
                        }
                        PipeBarrier<PIPE_V>();

                        if (ci + 1U < nRChunks) {
                            if (ci >= 1U) {
                                WaitFlag<HardEvent::V_MTE2>(evAccNxt);
                            }
                            const uint32_t cNext = (ci + 1U + rChunkPhase < nRChunks)
                                                       ? (ci + 1U + rChunkPhase)
                                                       : (ci + 1U + rChunkPhase - nRChunks);
                            const uint32_t rNext = cNext * maxChunkR;
                            const uint32_t curRN = Min(maxChunkR, M - rNext);
                            for (uint32_t k = 0U; k < tCnt; ++k) {
                                const uint32_t subN = Min(tileN, grpN - k * tileN);
                                const uint32_t subN16 = Align32(subN, 16U);
                                const uint64_t sBase = ringBase + static_cast<uint64_t>(gSlot * groupTiles + k) * slotStride;
                                DataCopyParams pIn{static_cast<uint16_t>(curRN), static_cast<uint16_t>(subN16 >> 3U),
                                                   0U, static_cast<uint16_t>((grpN16 - subN16) >> 3U)};
                                DataCopy(ubAcc[aNxt][k * tileN],
                                         partialGm[sBase + static_cast<uint64_t>(rNext) * subN16], pIn);
                            }
                            SetFlag<HardEvent::MTE2_V>(evAccNxt);
                            if (ci + 2U == nRChunks) {
                                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                            }
                        }

                        WaitFlag<HardEvent::MTE2_V>(evAcc);
                        Cast(ubF32, ubAcc[aSlot], RoundMode::CAST_NONE, elems);
                        if (ci + 2U < nRChunks) {
                            SetFlag<HardEvent::V_MTE2>(evAcc);
                        }
                        PipeBarrier<PIPE_V>();
                        Mul(ubF32, ubF32, ubScaleMat, elems);
                        PipeBarrier<PIPE_V>();
                        if (outIter >= 2U) {
                            WaitFlag<HardEvent::MTE3_V>(evO);
                        }
                        Cast(ubOut[oSlot], ubF32, RoundMode::CAST_RINT, elems);
                        SetFlag<HardEvent::V_MTE3>(evO);
                        WaitFlag<HardEvent::V_MTE3>(evO);

                        const uint64_t outBase = static_cast<uint64_t>(rDone) * N + gOff;
                        if (fast2DOut) {
                            DataCopyParams pOut{static_cast<uint16_t>(curR), static_cast<uint16_t>(grpN >> 4U),
                                                0U, static_cast<uint16_t>((N - grpN) >> 4U)};
                            DataCopy(outGm[outBase], ubOut[oSlot], pOut);
                        } else {
                            for (uint32_t r = 0U; r < curR; ++r) {
                                DataCopyPad(outGm[outBase + static_cast<uint64_t>(r) * N],
                                            ubOut[oSlot][r * grpN16], {1U, grpN * 2U, 0U, 0U, 0U});
                            }
                        }
                        SetFlag<HardEvent::MTE3_V>(evO);
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
                }
                CrossCoreSetFlag<0x1, PIPE_MTE2>(15);
                CrossCoreWaitFlag(15);
                if (s + 1U < numSuper) {
                    if (s >= 1U) {
                        CrossCoreWaitFlag(11);
                    }
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
                }
            }

            if (!scalarCh) {
                if (chIter >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((chIter - 1U) & 1U)));
                }
                if (chIter >= 2U) {
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(2U + ((chIter - 2U) & 1U)));
                }
            }
            if (outIter >= 1U) {
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 1U) & 1U));
            }
            if (outIter >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>((outIter - 2U) & 1U));
            }
            return;
        }

    }
}

}

#endif
