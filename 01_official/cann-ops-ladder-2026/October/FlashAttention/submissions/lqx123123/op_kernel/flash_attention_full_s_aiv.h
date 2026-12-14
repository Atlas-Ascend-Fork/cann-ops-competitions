    static __aicore__ __attribute__((always_inline)) inline Wh4Plan MakeWh4Plan(
        uint32_t numHeads, uint32_t usedCores, uint32_t coreIdx) {
        Wh4Plan p{};
        const uint32_t fullW = numHeads / usedCores;
        const uint32_t rem0 = numHeads - fullW * usedCores;
        if (rem0 == 0U) {
            p.baseWaves = fullW;
            p.extraWh = 0U;
            p.myWholeHeads = fullW;
            p.splitStartHead = numHeads;
            p.splitHeads = 0U;
            p.lightCores = usedCores;
            p.heavyQb1 = 0U;
            p.myTailCount = 0U;
            p.useHalfTail = false;
            return p;
        }
        // Balanced 5-core/head Br=64 half-Q tail when rem0 * 5 <= usedCores (#15: 60 bulk whole heads + 4 tail heads!):
        // Every core runs fullW bulk heads (1.0x L1 K/V, L2-bypassed), then 5 roles {rb7}, {rb6}, {rb0,5}, {rb1,4}, {rb2,3}
        // achieve exact 116/115.2 = 1.0069x MAC balance while cutting max K+V/core -20% & split-head L2 -67% (12M -> 4M)!
        if (rem0 * 5U <= usedCores) {
            p.baseWaves = fullW;
            p.extraWh = 0U;
            p.myWholeHeads = fullW;
            p.splitStartHead = fullW * usedCores;
            p.splitHeads = rem0;
            p.lightCores = usedCores;
            p.heavyQb1 = 0U;
            p.useHalfTail = true;
            if (coreIdx < rem0 * 5U) {
                const uint32_t role = coreIdx / rem0;
                p.myTailCount = (role < 2U) ? 1U : 2U;
            } else {
                p.myTailCount = 0U;
            }
            return p;
        }
        const uint32_t baseW = (fullW > 0U) ? (fullW - 1U) : 0U;
        const uint32_t poolHeads = numHeads - baseW * usedCores;
        const uint32_t avg = (poolHeads * 36U) / usedCores;
        uint32_t splitH = (avg > 29U) ? CeilDivU((avg - 3U) * rem0, avg - 29U) : poolHeads;
        if (splitH <= rem0) splitH = rem0 + 1U;
        if (splitH > poolHeads) splitH = poolHeads;
        const uint32_t extraWh = poolHeads - splitH;
        const uint32_t lightC = usedCores - extraWh;
        const uint32_t heavyCap1 = (avg >= 43U) ? ((avg - 36U) / 7U) : 0U;
        const uint32_t heavyQb1 = (extraWh * heavyCap1 < splitH) ? (extraWh * heavyCap1) : splitH;

        p.baseWaves = baseW;
        p.extraWh = extraWh;
        p.myWholeHeads = baseW + ((coreIdx < extraWh) ? 1U : 0U);
        p.splitStartHead = baseW * usedCores + extraWh;
        p.splitHeads = splitH;
        p.lightCores = lightC;
        p.heavyQb1 = heavyQb1;
        p.useHalfTail = false;

        if (coreIdx < extraWh) {
            p.myTailCount = (coreIdx < heavyQb1) ? (1U + (heavyQb1 - 1U - coreIdx) / extraWh) : 0U;
        } else {
            const uint32_t lc = coreIdx - extraWh;
            const uint32_t revLc = lightC - 1U - lc;
            const uint32_t n2 = (revLc < splitH) ? (1U + (splitH - 1U - revLc) / lightC) : 0U;
            const uint32_t n3 = (lc < splitH) ? (1U + (splitH - 1U - lc) / lightC) : 0U;
            const uint32_t rem1 = splitH - heavyQb1;
            const uint32_t n1 = (lc < rem1) ? (1U + (rem1 - 1U - lc) / lightC) : 0U;
            const uint32_t n0 = (revLc < splitH) ? (1U + (splitH - 1U - revLc) / lightC) : 0U;
            p.myTailCount = n2 + n3 + n1 + n0;
        }
        return p;
    }

    static __aicore__ __attribute__((always_inline)) inline void GetWh4HalfTailTask(
        const Wh4Plan& p, uint32_t coreIdx, uint32_t ti, uint32_t& bhOut, uint32_t& rbOut) {
        const uint32_t role = coreIdx / p.splitHeads;
        bhOut = p.splitStartHead + (coreIdx - role * p.splitHeads);
        if (role == 0U) {
            rbOut = 7U;
        } else if (role == 1U) {
            rbOut = 6U;
        } else if (role == 2U) {
            rbOut = (ti == 0U) ? 0U : 5U;
        } else if (role == 3U) {
            rbOut = (ti == 0U) ? 1U : 4U;
        } else {
            rbOut = (ti == 0U) ? 2U : 3U;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void GetWh4TailTask(
        const Wh4Plan& p, uint32_t coreIdx, uint32_t ti, uint32_t& bhOut, uint32_t& qbOut) {
        if (coreIdx < p.extraWh) {
            bhOut = p.splitStartHead + coreIdx + ti * p.extraWh;
            qbOut = 1U;
            return;
        }
        const uint32_t lc = coreIdx - p.extraWh;
        const uint32_t revLc = p.lightCores - 1U - lc;
        const uint32_t n2 = (revLc < p.splitHeads) ? (1U + (p.splitHeads - 1U - revLc) / p.lightCores) : 0U;
        if (ti < n2) {
            bhOut = p.splitStartHead + revLc + ti * p.lightCores;
            qbOut = 2U;
            return;
        }
        ti -= n2;
        const uint32_t n3 = (lc < p.splitHeads) ? (1U + (p.splitHeads - 1U - lc) / p.lightCores) : 0U;
        if (ti < n3) {
            bhOut = p.splitStartHead + lc + ti * p.lightCores;
            qbOut = 3U;
            return;
        }
        ti -= n3;
        const uint32_t rem1 = p.splitHeads - p.heavyQb1;
        const uint32_t n1 = (lc < rem1) ? (1U + (rem1 - 1U - lc) / p.lightCores) : 0U;
        if (ti < n1) {
            bhOut = p.splitStartHead + p.heavyQb1 + lc + ti * p.lightCores;
            qbOut = 1U;
            return;
        }
        ti -= n1;
        bhOut = p.splitStartHead + revLc + ti * p.lightCores;
        qbOut = 0U;
    }

    static __aicore__ __attribute__((always_inline)) inline void Wh4Bmm1FullChunk(
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0cCur,
        GlobalTensor<T>& sWsGm, uint64_t gmOff,
        uint32_t dAlignC0, uint32_t dRightAlignC0,
        bool releaseQ, TEventID qEv, bool releaseK, TEventID kEv,
        uint32_t& abBuf, AicPipeState& ps) {
        if constexpr (!std::is_same_v<T, half>) {
            for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 64U) {
                const uint32_t kStep = (dAlignC0 - dOff < 64U) ? (dAlignC0 - dOff) : 64U;
                const uint32_t kC0 = kStep >> 3U;
                const bool isLastD = (dOff + 64U >= dAlignC0);
                LocalTensor<T>& l0a = (abBuf == 0U) ? l0a0 : l0a1;
                LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                const TEventID aEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;

                if (ps.l0aBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[abBuf] = false; }
                if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }

                LoadData3DParamsV2Pro ldQ;
                ldQ.channelSize = static_cast<uint16_t>((dOff < 128U) ? 128U : dRightAlignC0);
                ldQ.extConfig = (static_cast<uint64_t>(dOff & 64U) << 32U) |
                                (128ULL << 16U) |
                                static_cast<uint64_t>(kStep);
                ldQ.fMatrixCtrl = false;
                LoadData<T>(l0a, (dOff < 128U) ? l1Q : l1Q[16384U], ldQ);

                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U);
                LoadData(l0b, l1K[dOff * 128U], ldK);

                if (isLastD) {
                    if (releaseQ) SetFlag<HardEvent::MTE1_MTE2>(qEv);
                    if (releaseK) SetFlag<HardEvent::MTE1_MTE2>(kEv);
                }

                SetFlag<HardEvent::MTE1_M>(aEv);
                WaitFlag<HardEvent::MTE1_M>(aEv);

                MmadParams mp{};
                mp.m = 128U;
                mp.n = 128U;
                mp.k = static_cast<uint16_t>(kStep);
                mp.cmatrixInitVal = (dOff == 0U);
                mp.unitFlag = isLastD ? 3U : 2U;
                Mmad(l0cCur, l0a, l0b, mp);

                SetFlag<HardEvent::M_MTE1>(aEv);
                SetFlag<HardEvent::M_MTE1>(bEv);
                ps.l0aBusy[abBuf] = true;
                ps.l0bBusy[abBuf] = true;
                abBuf ^= 1U;
            }
            DataCopyCO12DstParams fpS{};
            fpS.nz2ndEn = true;
            fpS.nSize = 128U;
            fpS.mSize = 128U;
            fpS.srcStride = 128U;
            fpS.dstStride = 128U;
            fpS.quantPre = QuantMode_t::NoQuant;
            fpS.unitFlag = 3U;
            DataCopy<float, float>(sWsGm[gmOff], l0cCur, fpS);
        }
    }

    // Split-half K1 async prefetch variant: overwrites K0_left [0..64K) after dOff=64 and K0_right [64K..128K) after dOff=192!
    static __aicore__ __attribute__((always_inline)) inline void Wh4Bmm1FullChunkPrefetchK1(
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0cCur,
        GlobalTensor<T>& kGm, uint64_t k1BaseOff,
        GlobalTensor<T>& sWsGm, uint64_t gmOff,
        uint32_t D, uint32_t dRight, uint32_t dAlignC0, uint32_t dRightAlignC0,
        uint32_t& abBuf, AicPipeState& ps) {
        if constexpr (!std::is_same_v<T, half>) {
            for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 64U) {
                const uint32_t kStep = (dAlignC0 - dOff < 64U) ? (dAlignC0 - dOff) : 64U;
                const uint32_t kC0 = kStep >> 3U;
                const bool isLastD = (dOff + 64U >= dAlignC0);
                LocalTensor<T>& l0a = (abBuf == 0U) ? l0a0 : l0a1;
                LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                const TEventID aEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;

                if (ps.l0aBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[abBuf] = false; }
                if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }

                LoadData3DParamsV2Pro ldQ;
                ldQ.channelSize = static_cast<uint16_t>((dOff < 128U) ? 128U : dRightAlignC0);
                ldQ.extConfig = (static_cast<uint64_t>(dOff & 64U) << 32U) |
                                (128ULL << 16U) |
                                static_cast<uint64_t>(kStep);
                ldQ.fMatrixCtrl = false;
                LoadData<T>(l0a, (dOff < 128U) ? l1Q : l1Q[16384U], ldQ);

                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U);
                LoadData(l0b, l1K[dOff * 128U], ldK);

                if (dOff == 64U) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    LoadNd2Nz(l1K, kGm, k1BaseOff, 128U, 128U, D, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                } else if (isLastD) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                    LoadNd2Nz(l1K[16384U], kGm, k1BaseOff + 128U, 128U, dRight, D, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                }

                SetFlag<HardEvent::MTE1_M>(aEv);
                WaitFlag<HardEvent::MTE1_M>(aEv);

                MmadParams mp{};
                mp.m = 128U;
                mp.n = 128U;
                mp.k = static_cast<uint16_t>(kStep);
                mp.cmatrixInitVal = (dOff == 0U);
                mp.unitFlag = isLastD ? 3U : 2U;
                Mmad(l0cCur, l0a, l0b, mp);

                SetFlag<HardEvent::M_MTE1>(aEv);
                SetFlag<HardEvent::M_MTE1>(bEv);
                ps.l0aBusy[abBuf] = true;
                ps.l0bBusy[abBuf] = true;
                abBuf ^= 1U;
            }
            DataCopyCO12DstParams fpS{};
            fpS.nz2ndEn = true;
            fpS.nSize = 128U;
            fpS.mSize = 128U;
            fpS.srcStride = 128U;
            fpS.dstStride = 128U;
            fpS.quantPre = QuantMode_t::NoQuant;
            fpS.unitFlag = 3U;
            DataCopy<float, float>(sWsGm[gmOff], l0cCur, fpS);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void Wh4Bmm1HalfMChunk(
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0cFirst, LocalTensor<float>& l0cSecond,
        GlobalTensor<T>& sWsGm, uint64_t diagGmOff, uint32_t flagIdx,
        uint32_t dAlignC0, uint32_t dRightAlignC0,
        bool waitSplitK, bool releaseQ, TEventID qEv, bool releaseK, TEventID kEv,
        uint32_t& abBuf, AicPipeState& ps) {
        if constexpr (!std::is_same_v<T, half>) {
#pragma clang loop unroll(disable)
            for (uint32_t halfIdx = 0U; halfIdx < 2U; ++halfIdx) {
                const uint32_t mStart = (halfIdx == 0U) ? 0U : 64U;
                const uint32_t mCur = (halfIdx == 0U) ? 128U : 64U;
                LocalTensor<float>& l0cHalf = (halfIdx == 0U) ? l0cFirst : l0cSecond;
                for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 64U) {
                    const uint32_t kStep = (dAlignC0 - dOff < 64U) ? (dAlignC0 - dOff) : 64U;
                    const uint32_t kC0 = kStep >> 3U;
                    const bool isLastD = (dOff + 64U >= dAlignC0);
                    LocalTensor<T>& l0a = (abBuf == 0U) ? l0a0 : l0a1;
                    LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                    const TEventID aEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;

                    if (waitSplitK && halfIdx == 0U) {
                        if (dOff == 0U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        else if (dOff == 128U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                    }

                    if (ps.l0aBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[abBuf] = false; }
                    if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }

                    LoadData3DParamsV2Pro ldQ;
                    ldQ.channelSize = static_cast<uint16_t>((dOff < 128U) ? 128U : dRightAlignC0);
                    ldQ.extConfig = (static_cast<uint64_t>(mStart) << 48U) |
                                    (static_cast<uint64_t>(dOff & 64U) << 32U) |
                                    (static_cast<uint64_t>(mCur) << 16U) |
                                    static_cast<uint64_t>(kStep);
                    ldQ.fMatrixCtrl = false;
                    LoadData<T>(l0a, (dOff < 128U) ? l1Q : l1Q[16384U], ldQ);

                    LoadData2DParams ldK4(0U, 4U, 1U, 0U, 0U, false, 0U);
                    const uint32_t c0Base = dOff >> 3U;
                    for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                        LoadData(l0b[c0 * 512U],
                                 l1K[(c0Base + c0) * 1024U + halfIdx * 512U],
                                 ldK4);
                    }

                    if (halfIdx == 1U && isLastD) {
                        if (releaseQ) SetFlag<HardEvent::MTE1_MTE2>(qEv);
                        if (releaseK) SetFlag<HardEvent::MTE1_MTE2>(kEv);
                    }

                    SetFlag<HardEvent::MTE1_M>(aEv);
                    WaitFlag<HardEvent::MTE1_M>(aEv);

                    MmadParams mp{};
                    mp.m = static_cast<uint16_t>(mCur);
                    mp.n = 64U;
                    mp.k = static_cast<uint16_t>(kStep);
                    mp.cmatrixInitVal = (dOff == 0U);
                    mp.unitFlag = isLastD ? 3U : 2U;
                    Mmad(l0cHalf, l0a, l0b, mp);

                    SetFlag<HardEvent::M_MTE1>(aEv);
                    SetFlag<HardEvent::M_MTE1>(bEv);
                    ps.l0aBusy[abBuf] = true;
                    ps.l0bBusy[abBuf] = true;
                    abBuf ^= 1U;
                }
                const uint64_t sHalfOff = diagGmOff + ((halfIdx == 0U) ? 0ULL : 8192ULL);
                DataCopyCO12DstParams fpS{};
                fpS.nz2ndEn = true;
                fpS.nSize = 64U;
                fpS.mSize = static_cast<uint16_t>(mCur);
                fpS.srcStride = static_cast<uint16_t>(mCur);
                fpS.dstStride = 64U;
                fpS.quantPre = QuantMode_t::NoQuant;
                fpS.unitFlag = 3U;
                DataCopy<float, float>(sWsGm[sHalfOff], l0cHalf, fpS);
            }
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(flagIdx));
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void Wh4Bmm2StepCore(
        uint32_t si, uint32_t numSteps, uint32_t D, uint32_t dRight, uint32_t dRightAlign,
        uint64_t oBase, LocalTensor<T>& l1PCur, uint32_t pSliceOff, uint32_t pBuf, bool releaseP,
        LocalTensor<T>& l1VCur,
        TEventID pEv, bool releaseV, TEventID vRelEv,
        LocalTensor<T>& l0aT0, LocalTensor<T>& l0aB0, LocalTensor<T>& l0aT1, LocalTensor<T>& l0aB1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0cTL, LocalTensor<float>& l0cBL,
        LocalTensor<float>& l0cTR, LocalTensor<float>& l0cBR,
        GlobalTensor<T>& oGm, AicPipeState& ps) {
        if constexpr (!std::is_same_v<T, half>) {
            const uint32_t b = si & 1U;
            const bool isLastS = (si + 1U == numSteps);
            const bool botOnly = isLastS;
            const bool isLastTopS = (si + 2U == numSteps);
            const TEventID aEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
            LocalTensor<T>& l0aT = (b == 0U) ? l0aT0 : l0aT1;
            LocalTensor<T>& l0aB = (b == 0U) ? l0aB0 : l0aB1;

            if (ps.l0aBusy[b]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[b] = false; }
            if (!botOnly) {
                LoadData3DParamsV2Pro ldPT;
                ldPT.channelSize = 64U;
                ldPT.extConfig = (64ULL << 16U) | 64ULL;
                ldPT.fMatrixCtrl = false;
                LoadData<T>(l0aT, l1PCur[pSliceOff], ldPT);
            }
            LoadData3DParamsV2Pro ldPB;
            ldPB.channelSize = 64U;
            ldPB.extConfig = (static_cast<uint64_t>(botOnly ? 0U : 64U) << 48U) |
                             (64ULL << 16U) | 64ULL;
            ldPB.fMatrixCtrl = false;
            LoadData<T>(l0aB, l1PCur[pSliceOff], ldPB);
            if (releaseP) {
                SetFlag<HardEvent::MTE1_MTE2>(pEv);
                ps.l1PBusy[pBuf] = true;
            }

            if (ps.l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); ps.l0bBusy[0] = false; }
            LoadData3DParamsV2Pro ldVL;
            ldVL.channelSize = 128U;
            ldVL.extConfig = (64ULL << 16U) | 128ULL;
            ldVL.fMatrixCtrl = true;
            LoadData<T>(l0b0, l1VCur, ldVL);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);

            if (!botOnly) {
                MmadParams mpTL{};
                mpTL.m = 64U; mpTL.n = 128U; mpTL.k = 64U;
                mpTL.cmatrixInitVal = (si == 0U);
                mpTL.unitFlag = isLastTopS ? 3U : 2U;
                Mmad(l0cTL, l0aT, l0b0, mpTL);
                if (isLastTopS) {
                    DataCopyCO12DstParams fpTL{};
                    fpTL.nz2ndEn = true; fpTL.nSize = 128U; fpTL.mSize = 64U;
                    fpTL.srcStride = 64U; fpTL.dstStride = D;
                    fpTL.quantPre = QuantMode_t::NoQuant; fpTL.unitFlag = 3U;
                    DataCopy<float, float>(oGm[oBase], l0cTL, fpTL);
                }
            }
            MmadParams mpBL{};
            mpBL.m = 64U; mpBL.n = 128U; mpBL.k = 64U;
            mpBL.cmatrixInitVal = (si == 0U);
            mpBL.unitFlag = isLastS ? 3U : 2U;
            Mmad(l0cBL, l0aB, l0b0, mpBL);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            ps.l0bBusy[0] = true;
            if (isLastS) {
                DataCopyCO12DstParams fpBL{};
                fpBL.nz2ndEn = true; fpBL.nSize = 128U; fpBL.mSize = 64U;
                fpBL.srcStride = 64U; fpBL.dstStride = D;
                fpBL.quantPre = QuantMode_t::NoQuant; fpBL.unitFlag = 3U;
                DataCopy<float, float>(oGm[oBase + 64ULL * D], l0cBL, fpBL);
            }

            if (ps.l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); ps.l0bBusy[1] = false; }
            LoadData3DParamsV2Pro ldVR;
            ldVR.channelSize = static_cast<uint16_t>(dRightAlign);
            ldVR.extConfig = (64ULL << 16U) | static_cast<uint64_t>(dRightAlign);
            ldVR.fMatrixCtrl = true;
            LoadData<T>(l0b1, l1VCur[8192U], ldVR);
            if (releaseV) {
                SetFlag<HardEvent::MTE1_MTE2>(vRelEv);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

            if (!botOnly) {
                MmadParams mpTR{};
                mpTR.m = 64U; mpTR.n = static_cast<uint16_t>(dRightAlign); mpTR.k = 64U;
                mpTR.cmatrixInitVal = (si == 0U);
                mpTR.unitFlag = isLastTopS ? 3U : 2U;
                Mmad(l0cTR, l0aT, l0b1, mpTR);
                if (isLastTopS) {
                    DataCopyCO12DstParams fpTR{};
                    fpTR.nz2ndEn = true; fpTR.nSize = static_cast<uint16_t>(dRight); fpTR.mSize = 64U;
                    fpTR.srcStride = 64U; fpTR.dstStride = D;
                    fpTR.quantPre = QuantMode_t::NoQuant; fpTR.unitFlag = 3U;
                    DataCopy<float, float>(oGm[oBase + 128U], l0cTR, fpTR);
                }
            }
            MmadParams mpBR{};
            mpBR.m = 64U; mpBR.n = static_cast<uint16_t>(dRightAlign); mpBR.k = 64U;
            mpBR.cmatrixInitVal = (si == 0U);
            mpBR.unitFlag = isLastS ? 3U : 2U;
            Mmad(l0cBR, l0aB, l0b1, mpBR);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            ps.l0bBusy[1] = true;
            SetFlag<HardEvent::M_MTE1>(aEv);
            ps.l0aBusy[b] = true;
            if (isLastS) {
                DataCopyCO12DstParams fpBR{};
                fpBR.nz2ndEn = true; fpBR.nSize = static_cast<uint16_t>(dRight); fpBR.mSize = 64U;
                fpBR.srcStride = 64U; fpBR.dstStride = D;
                fpBR.quantPre = QuantMode_t::NoQuant; fpBR.unitFlag = 3U;
                DataCopy<float, float>(oGm[oBase + 64ULL * D + 128U], l0cBR, fpBR);
            }
        }
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicWholeHead4Fp32(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (!std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            if (coreIdx >= usedCores) {
                return;
            }
            SetHF32Mode(false);
            SetHF32TransMode(false);

            const uint32_t B = td->B;
            const uint32_t N = td->N;
            const uint32_t S = td->S;
            const uint32_t D = td->D;
            const uint32_t dAlignC0 = td->dAlignC0;
            const uint32_t dAlign16 = td->dAlign16;
            const uint32_t dRight = D - 128U;
            const uint32_t dRightAlignC0 = dAlignC0 - 128U;
            const uint32_t dRightAlign = dAlign16 - 128U;
            const uint32_t numHeads = B * N;
            const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);

            GlobalTensor<T> qGm, kGm, vGm, oGm, kGmBulk, vGmBulk;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
            oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));
            kGmBulk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
            vGmBulk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));

            const uint64_t ioBytes = 4ULL * static_cast<uint64_t>(numHeads) * headStride * 4ULL;
            const uint64_t actualWsBytes = static_cast<uint64_t>(usedCores) * static_cast<uint64_t>(td->perCoreWsBytes);
            // Whole heads read K/V strictly 1.0x into L1 (zero L2 reuse!), whereas strided nSize=128/dstStride=256 O
            // writes need L2 write-combining to avoid 910B4 2-stack HBM half-BW penalty (Wbw=0.313 -> ~0.60)!
            // Bypassing bulk K/V + Q keeps L2 working set = WS(12.5M) + TailKV(12M) + active O(<=32M) = 56.5M << 96M!
            if (ioBytes + actualWsBytes >= (70ULL << 20)) {
                kGmBulk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                vGmBulk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (ioBytes + actualWsBytes >= (84ULL << 20)) {
                qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }

            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            GlobalTensor<T> sWsGm, pWsGm;
            sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));
            pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));

            // BMM1 4x128 KiB L1 slots
            LocalTensor<T> l1S0(TPosition::A1,      0U, 32768U);
            LocalTensor<T> l1S1(TPosition::A1, 131072U, 32768U);
            LocalTensor<T> l1S2(TPosition::A1, 262144U, 32768U);
            LocalTensor<T> l1S3(TPosition::B1, 393216U, 32768U);
            // BMM2 L1 slots: 2x64 KiB wideP [0..128K) + 6x64 KiB V0..V2 [128K..512K)
            LocalTensor<T> l1P0(TPosition::A1,      0U, 16384U);
            LocalTensor<T> l1P1(TPosition::A1,  65536U, 16384U);
            LocalTensor<T> l1VBase(TPosition::B1, 131072U, 6U * 16384U);

            // L0A / L0B / L0C
            LocalTensor<T> l0a0(TPosition::A2,     0U,  8192U);
            LocalTensor<T> l0a1(TPosition::A2, 32768U,  8192U);
            LocalTensor<T> l0aT0(TPosition::A2,     0U, 4096U);
            LocalTensor<T> l0aB0(TPosition::A2, 16384U, 4096U);
            LocalTensor<T> l0aT1(TPosition::A2, 32768U, 4096U);
            LocalTensor<T> l0aB1(TPosition::A2, 49152U, 4096U);
            LocalTensor<T> l0b0(TPosition::B2,     0U,  8192U);
            LocalTensor<T> l0b1(TPosition::B2, 32768U,  8192U);
            LocalTensor<float> l0c0(TPosition::CO1,     0U, 16384U);
            LocalTensor<float> l0c1(TPosition::CO1, 65536U, 16384U);
            LocalTensor<float> l0cTL(TPosition::CO1,     0U, 8192U);
            LocalTensor<float> l0cBL(TPosition::CO1, 32768U, 8192U);
            LocalTensor<float> l0cTR(TPosition::CO1, 65536U, 8192U);
            LocalTensor<float> l0cBR(TPosition::CO1, 98304U, 8192U);

            uint8_t padList[4] = {0, 0, 0, 0};
            SetFmatrix(1U, 128U, padList, FmatrixMode::FMATRIX_LEFT);
            SetFmatrix(1U,  64U, padList, FmatrixMode::FMATRIX_RIGHT);

            AicPipeState ps{};
            uint32_t abBuf = 0U;

            const Wh4Plan plan = MakeWh4Plan(numHeads, usedCores, coreIdx);
            const uint32_t myWholeHeads = plan.myWholeHeads;
            const uint32_t myTailCount = plan.myTailCount;

            // Upfront preload of Wave 0's Q0->S2 and K0->S3 (same slot map as w->w+1 async prefetch!)
            if (myWholeHeads > 0U) {
                const uint64_t headOff0 = static_cast<uint64_t>(coreIdx) * headStride;
                LoadNd2Nz(l1S2, qGm, headOff0, 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LoadNd2Nz(l1S3, kGmBulk, headOff0, 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            }

            // --- Phase 1: Zero-Bubble Bulk Whole-Head Waves (1.0x Q/K/V, 100% hidden K1/K2/K3/V0/V1/V2/V3/next-Q0K0!) ---
#pragma clang loop unroll(disable)
            for (uint32_t w = 0U; w < myWholeHeads; ++w) {
                const uint32_t bh = w * usedCores + coreIdx;
                const uint64_t headOff = static_cast<uint64_t>(bh) * headStride;

                // BMM1 k=0: Q0 already in S2 (EV2), K0 already in S3 (EV3); stream Q2->S1 (EV1), Q1->S0 (EV0)
                LoadNd2Nz(l1S1, qGm, headOff + 256ULL * D, 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                LoadNd2Nz(l1S0, qGm, headOff + 128ULL * D, 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                Wh4Bmm1HalfMChunk(l1S2, l1S3, l0a0, l0a1, l0b0, l0b1, l0c0, l0c1,
                                  sWsGm, 0ULL, 0U, dAlignC0, dRightAlignC0,
                                  false, true, EVENT_ID2, false, EVENT_ID3, abBuf, ps);
                // S2 (Q0) freed -> async load Q3->S2 (EV2) while computing Q2@K0 & Q1@K0!
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                LoadNd2Nz(l1S2, qGm, headOff + 384ULL * D, 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                Wh4Bmm1FullChunk(l1S1, l1S3, l0a0, l0a1, l0b0, l0b1, l0c0,
                                 sWsGm, 3ULL * 16384ULL, dAlignC0, dRightAlignC0,
                                 false, EVENT_ID1, false, EVENT_ID3, abBuf, ps);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                Wh4Bmm1FullChunk(l1S0, l1S3, l0a0, l0a1, l0b0, l0b1, l0c1,
                                 sWsGm, 1ULL * 16384ULL, dAlignC0, dRightAlignC0,
                                 false, EVENT_ID0, false, EVENT_ID3, abBuf, ps);
                // Q3@K0: split-half async prefetch of K1_left->S3[0..64K) (EV3) & K1_right->S3[64K..128K) (EV4)!
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                Wh4Bmm1FullChunkPrefetchK1(l1S2, l1S3, l0a0, l0a1, l0b0, l0b1, l0c0,
                                           kGmBulk, headOff + 128ULL * D, sWsGm, 6ULL * 16384ULL,
                                           D, dRight, dAlignC0, dRightAlignC0, abBuf, ps);

                // BMM1 k=1: Q1@K1 waits K1_left (EV3) at dOff=0 & K1_right (EV4) at dOff=128 (0 stall!); frees S0 -> prefetch K2!
                Wh4Bmm1HalfMChunk(l1S0, l1S3, l0a0, l0a1, l0b0, l0b1, l0c1, l0c0,
                                  sWsGm, 2ULL * 16384ULL, 1U, dAlignC0, dRightAlignC0,
                                  true, true, EVENT_ID0, false, EVENT_ID3, abBuf, ps);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                LoadNd2Nz(l1S0, kGmBulk, headOff + 256ULL * D, 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                Wh4Bmm1FullChunk(l1S1, l1S3, l0a0, l0a1, l0b0, l0b1, l0c1,
                                 sWsGm, 4ULL * 16384ULL, dAlignC0, dRightAlignC0,
                                 false, EVENT_ID1, false, EVENT_ID3, abBuf, ps);
                Wh4Bmm1FullChunk(l1S2, l1S3, l0a0, l0a1, l0b0, l0b1, l0c0,
                                 sWsGm, 7ULL * 16384ULL, dAlignC0, dRightAlignC0,
                                 false, EVENT_ID2, true, EVENT_ID3, abBuf, ps);

                // BMM1 k=2: prefetch K3->S3 (EV3); Q2@K2 frees S1 -> async prefetch V0->S1 (EV1); Q3@K2 frees S0 -> prefetch P0!
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                LoadNd2Nz(l1S3, kGmBulk, headOff + 384ULL * D, 128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                Wh4Bmm1HalfMChunk(l1S1, l1S0, l0a0, l0a1, l0b0, l0b1, l0c1, l0c0,
                                  sWsGm, 5ULL * 16384ULL, 2U, dAlignC0, dRightAlignC0,
                                  false, true, EVENT_ID1, false, EVENT_ID0, abBuf, ps);
                // S1 (Q2) freed -> async prefetch V0 (vSlot 0,1) into S1 (EV1) during Q3@K2 & Q3@K3!
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                LoadNd2Nz(l1VBase[0U],     vGmBulk, headOff,              64U, D, D, 64U);
                LoadNd2Nz(l1VBase[16384U], vGmBulk, headOff + 64ULL * D,  64U, D, D, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

                Wh4Bmm1FullChunk(l1S2, l1S0, l0a0, l0a1, l0b0, l0b1, l0c1,
                                 sWsGm, 8ULL * 16384ULL, dAlignC0, dRightAlignC0,
                                 false, EVENT_ID2, true, EVENT_ID0, abBuf, ps);
                // S0 (K2) freed -> wait PReady(0) (already done since k=0!) & prefetch P0_0 (EV6) + P0_1 (EV7) during Q3@K3!
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(0U));
                LoadHalfMPChunk(l1P0, pWsGm, 0ULL, 0U, 128U,  0U, 64U, false);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                LoadHalfMPChunk(l1P1, pWsGm, 0ULL, 0U, 128U, 64U, 64U, true);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

                // BMM1 k=3: Q3@K3 frees S2->prefetch V1 (EV2); defer V2 (EV3) to q=1 si=0 so BMM1 HBM doesn't choke q=0!
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                Wh4Bmm1HalfMChunk(l1S2, l1S3, l0a0, l0a1, l0b0, l0b1, l0c0, l0c1,
                                  sWsGm, 9ULL * 16384ULL, 3U, dAlignC0, dRightAlignC0,
                                  false, true, EVENT_ID2, true, EVENT_ID3, abBuf, ps);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                LoadNd2Nz(l1VBase[2U * 16384U], vGmBulk, headOff + 128ULL * D, 64U, D, D, 64U);
                LoadNd2Nz(l1VBase[3U * 16384U], vGmBulk, headOff + 192ULL * D, 64U, D, D, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                // Next-phase prefetch target (w+1 bulk Q0/K0, or first tail task Q/K0 on final bulk wave!)
                const bool hasNextBulk = (w + 1U < myWholeHeads);
                const bool hasNextTail = (!hasNextBulk) && (myTailCount > 0U);
                const bool hasNextPhase = hasNextBulk || hasNextTail;
                uint64_t nextQOff = 0ULL;
                uint64_t nextK0Off = 0ULL;
                uint32_t nextQRows = 128U;
                if (hasNextBulk) {
                    const uint64_t nHeadOff = static_cast<uint64_t>((w + 1U) * usedCores + coreIdx) * headStride;
                    nextQOff = nHeadOff;
                    nextK0Off = nHeadOff;
                } else if (hasNextTail) {
                    if (plan.useHalfTail) {
                        uint32_t bh0 = 0U, rb0 = 0U;
                        GetWh4HalfTailTask(plan, coreIdx, 0U, bh0, rb0);
                        const uint64_t nHeadOff = static_cast<uint64_t>(bh0) * headStride;
                        nextQOff = nHeadOff + static_cast<uint64_t>(rb0 * 64U) * D;
                        nextK0Off = nHeadOff;
                        nextQRows = 64U;
                    } else {
                        uint32_t bh0 = 0U, qb0 = 0U;
                        GetWh4TailTask(plan, coreIdx, 0U, bh0, qb0);
                        const uint64_t nHeadOff = static_cast<uint64_t>(bh0) * headStride;
                        nextQOff = nHeadOff + static_cast<uint64_t>(qb0 * 128U) * D;
                        nextK0Off = nHeadOff;
                    }
                }

                // BMM2 Q-outer (q=0..3): V0/V1/P0 prefetched; V2 loads at q=1 si=0 (8 steps early!);
                // wideP 2x64 KiB l1P0/l1P1 loads pre-diag [128,128] chunks in 1 contiguous zero-stride burst!
                uint32_t p0Base = 0U;
#pragma clang loop unroll(disable)
                for (uint32_t q = 0U; q < 4U; ++q) {
                    const uint32_t numSteps = (q + 1U) * 2U;
                    const uint32_t qStart = q * 128U;
                    const uint64_t pSlotBase = static_cast<uint64_t>((q * (q + 1U)) >> 1U) * 16384ULL;
                    const uint64_t oBase = headOff + static_cast<uint64_t>(qStart) * D;

                    for (uint32_t si = 0U; si < numSteps; ++si) {
                        const uint32_t kOff = si * 64U;
                        const bool inWidePre = (kOff < qStart);
                        const uint32_t pBuf = (kOff >= qStart + 64U)
                                            ? ((((si >> 1U) ^ 1U) ^ p0Base) & 1U)
                                            : (((si >> 1U) ^ p0Base) & 1U);
                        const bool isPFirst = inWidePre ? ((si & 1U) == 0U) : true;
                        const bool isPLast  = inWidePre ? ((si & 1U) == 1U) : true;
                        const uint32_t pSliceOff = (inWidePre && ((si & 1U) != 0U)) ? 8192U : 0U;
                        const TEventID pEv = (pBuf == 0U) ? EVENT_ID6 : EVENT_ID7;
                        if ((q > 0U) && (si + 1U < numSteps) && isPFirst) {
                            const uint32_t nxtPOff = inWidePre ? (kOff + 128U) : (kOff + 64U);
                            const uint32_t nxtPCols = (nxtPOff < qStart) ? 128U : 64U;
                            const uint32_t nbP = pBuf ^ 1U;
                            const TEventID nxtPEv = (nbP == 0U) ? EVENT_ID6 : EVENT_ID7;
                            if (ps.l1PBusy[nbP]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nbP] = false; }
                            LoadHalfMPChunk((nbP == 0U) ? l1P0 : l1P1, pWsGm, pSlotBase, qStart, (q + 1U) * 128U,
                                            nxtPOff, nxtPCols, nxtPOff >= qStart + 64U);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);
                        } else if ((q < 3U) && (si + 1U == numSteps)) {
                            // Async prefetch (q+1)'s contiguous 64 KiB P[0..127] into opposite freed l1P!
                            const uint32_t nbP = pBuf ^ 1U;
                            const TEventID nxtPEv = (nbP == 0U) ? EVENT_ID6 : EVENT_ID7;
                            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(q + 1U));
                            if (ps.l1PBusy[nbP]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nbP] = false; }
                            const uint64_t nxtPSlotBase = static_cast<uint64_t>(((q + 1U) * (q + 2U)) >> 1U) * 16384ULL;
                            LoadHalfMPChunk((nbP == 0U) ? l1P0 : l1P1, pWsGm, nxtPSlotBase,
                                            (q + 1U) * 128U, (q + 2U) * 128U, 0U, 128U, false);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);
                            p0Base = nbP;
                        }
                        if (q == 1U && si == 0U) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                            LoadNd2Nz(l1VBase[4U * 16384U], vGmBulk, headOff + 256ULL * D, 64U, D, D, 64U);
                            LoadNd2Nz(l1VBase[5U * 16384U], vGmBulk, headOff + 320ULL * D, 64U, D, D, 64U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        }
                        if (isPFirst) WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                        if (q == 0U && si == 0U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        if (q == 1U && si == 2U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        if (q == 2U && si == 4U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        if (q == 3U && si == 6U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        if (q == 3U && si == 7U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);

                        const uint32_t vSlotIdx = (si < 6U) ? si : (si - 6U);
                        const bool pfV3 = (q == 3U) && (si < 2U);
                        const bool pfNextQ = (q == 3U) && (si == 3U) && hasNextPhase;
                        const bool pfNextK = (q == 3U) && (si == 5U) && hasNextPhase;
                        const bool relV3End = (q == 3U) && (si == 7U);
                        const bool relV = pfV3 || pfNextQ || pfNextK || relV3End;
                        const TEventID vRelEv = pfV3 ? ((si == 0U) ? EVENT_ID1 : EVENT_ID5)
                                              : (pfNextQ ? EVENT_ID2 : (pfNextK ? EVENT_ID3 : EVENT_ID1));
                        LocalTensor<T> l1VCur = l1VBase[vSlotIdx * 16384U];
                        Wh4Bmm2StepCore(si, numSteps, D, dRight, dRightAlign, oBase,
                                        (pBuf == 0U) ? l1P0 : l1P1, pSliceOff, pBuf, isPLast,
                                        l1VCur, pEv, relV, vRelEv,
                                        l0aT0, l0aB0, l0aT1, l0aB1, l0b0, l0b1,
                                        l0cTL, l0cBL, l0cTR, l0cBR, oGm, ps);
                        if (pfV3) {
                            WaitFlag<HardEvent::MTE1_MTE2>(vRelEv);
                            LoadNd2Nz(l1VBase[si * 16384U], vGmBulk,
                                      headOff + static_cast<uint64_t>((6U + si) * 64U) * D, 64U, D, D, 64U);
                            SetFlag<HardEvent::MTE2_MTE1>(vRelEv);
                        } else if (pfNextQ) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                            LoadNd2Nz(l1S2, qGm, nextQOff, nextQRows, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        } else if (pfNextK) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                            LoadNd2Nz(l1S3, hasNextBulk ? kGmBulk : kGm, nextK0Off, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        }
                    }
                }
                if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); ps.l1PBusy[0] = false; }
                if (ps.l1PBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7); ps.l1PBusy[1] = false; }
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            }

            // --- Phase 2: Balanced Tail Pipeline ---
            if (myTailCount > 0U && plan.useHalfTail) {
                // Balanced 5-core/head Br=64 half-Q tail (same head bh per core -> L1 K0 + V[0..2] reuse, 0 HOL stall!)
                uint32_t bh = 0U, rb0 = 0U, rb1 = 0U;
                GetWh4HalfTailTask(plan, coreIdx, 0U, bh, rb0);
                if (myTailCount == 2U) {
                    GetWh4HalfTailTask(plan, coreIdx, 1U, bh, rb1);
                }
                const uint64_t headOff = static_cast<uint64_t>(bh) * headStride;
                if (myWholeHeads == 0U) {
                    LoadNd2Nz(l1S2, qGm, headOff + static_cast<uint64_t>(rb0 * 64U) * D, 64U, D, D, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    LoadNd2Nz(l1S3, kGm, headOff, 128U, D, D, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
                // If 2 tasks on this core, prefetch Q(t1) into free l1S1 [128K..256K) while t0 BMM1 executes!
                if (myTailCount == 2U) {
                    LoadNd2Nz(l1S1, qGm, headOff + static_cast<uint64_t>(rb1 * 64U) * D, 64U, D, D, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }

                // BMM1 for ti=0..(myTailCount-1): t0 uses l1S2 (EV2) & keeps K0 in l1S3 (EV3) for t1 reuse!
                bool k0InL1 = false;
                for (uint32_t ti = 0U; ti < myTailCount; ++ti) {
                    const uint32_t rb = (ti == 0U) ? rb0 : rb1;
                    const uint32_t curQkBc = (rb + 1U) * 64U;
                    const uint32_t numChunks = (curQkBc + 127U) >> 7U;
                    const uint64_t tSlotBase = static_cast<uint64_t>(ti) * 4ULL * 16384ULL;
                    LocalTensor<T>& l1QCur = (ti == 0U) ? l1S2 : l1S1;
                    const TEventID qEv = (ti == 0U) ? EVENT_ID2 : EVENT_ID1;
                    WaitFlag<HardEvent::MTE2_MTE1>(qEv);

                    bool kTailBusy[2] = {false, false};
                    for (uint32_t k = 0U; k < numChunks; ++k) {
                        const uint32_t kb = k & 1U;
                        const TEventID kEv = (kb == 0U) ? EVENT_ID3 : EVENT_ID0;
                        const uint32_t chunkCols = (curQkBc - k * 128U < 128U) ? (curQkBc - k * 128U) : 128U;
                        const bool k0Reuse = (ti == 1U) && (k == 0U) && k0InL1;
                        if (k + 1U < numChunks) {
                            const uint32_t nkb = kb ^ 1U;
                            const TEventID nkEv = (nkb == 0U) ? EVENT_ID3 : EVENT_ID0;
                            const uint32_t nCols = (curQkBc - (k + 1U) * 128U < 128U) ? (curQkBc - (k + 1U) * 128U) : 128U;
                            if (kTailBusy[nkb]) { WaitFlag<HardEvent::MTE1_MTE2>(nkEv); kTailBusy[nkb] = false; }
                            LoadNd2Nz((nkb == 0U) ? l1S3 : l1S0, kGm,
                                      headOff + static_cast<uint64_t>((k + 1U) * 128U) * D, nCols, D, D, nCols);
                            SetFlag<HardEvent::MTE2_MTE1>(nkEv);
                        }
                        if (!k0Reuse) {
                            WaitFlag<HardEvent::MTE2_MTE1>(kEv);
                        }
                        LocalTensor<T>& l1KCur = (kb == 0U) ? l1S3 : l1S0;
                        LocalTensor<float>& l0cCur = (kb == 0U) ? l0c0 : l0c1;
                        const bool kStride128 = (k == 0U);
                        const bool relK = (kb == 1U) || (k + 2U < numChunks) || (ti + 1U == myTailCount);
                        for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 64U) {
                            const uint32_t kStep = (dAlignC0 - dOff < 64U) ? (dAlignC0 - dOff) : 64U;
                            const uint32_t kC0 = kStep >> 3U;
                            const bool isLastD = (dOff + 64U >= dAlignC0);
                            LocalTensor<T>& l0a = (abBuf == 0U) ? l0a0 : l0a1;
                            LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                            const TEventID aEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                            const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;

                            if (ps.l0aBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[abBuf] = false; }
                            if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }

                            LoadData3DParamsV2Pro ldQ;
                            ldQ.channelSize = static_cast<uint16_t>((dOff < 128U) ? 128U : dRightAlignC0);
                            ldQ.extConfig = (static_cast<uint64_t>(dOff & 64U) << 32U) |
                                            (64ULL << 16U) | static_cast<uint64_t>(kStep);
                            ldQ.fMatrixCtrl = false;
                            LoadData<T>(l0a, (dOff < 128U) ? l1QCur : l1QCur[16384U], ldQ);

                            if (chunkCols == 64U && kStride128) {
                                LoadData2DParams ldK4(0U, 4U, 1U, 0U, 0U, false, 0U);
                                const uint32_t c0Base = dOff >> 3U;
                                for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                                    LoadData(l0b[c0 * 512U], l1KCur[(c0Base + c0) * 1024U], ldK4);
                                }
                            } else {
                                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * (chunkCols >> 4U)), 1U, 0U, 0U, false, 0U);
                                LoadData(l0b, l1KCur[dOff * chunkCols], ldK);
                            }

                            if (isLastD && relK) {
                                SetFlag<HardEvent::MTE1_MTE2>(kEv);
                                kTailBusy[kb] = true;
                            }
                            if (isLastD && (k + 1U == numChunks)) {
                                SetFlag<HardEvent::MTE1_MTE2>(qEv);
                            }

                            SetFlag<HardEvent::MTE1_M>(aEv);
                            WaitFlag<HardEvent::MTE1_M>(aEv);
                            MmadParams mp{};
                            mp.m = 64U;
                            mp.n = static_cast<uint16_t>(chunkCols);
                            mp.k = static_cast<uint16_t>(kStep);
                            mp.cmatrixInitVal = (dOff == 0U);
                            mp.unitFlag = isLastD ? 3U : 2U;
                            Mmad(l0cCur, l0a, l0b, mp);
                            SetFlag<HardEvent::M_MTE1>(aEv);
                            SetFlag<HardEvent::M_MTE1>(bEv);
                            ps.l0aBusy[abBuf] = true;
                            ps.l0bBusy[abBuf] = true;
                            abBuf ^= 1U;
                        }
                        DataCopyCO12DstParams fpS{};
                        fpS.nz2ndEn = true;
                        fpS.nSize = static_cast<uint16_t>(chunkCols);
                        fpS.mSize = 64U;
                        fpS.srcStride = 64U;
                        fpS.dstStride = chunkCols;
                        fpS.quantPre = QuantMode_t::NoQuant;
                        fpS.unitFlag = 3U;
                        DataCopy<float, float>(sWsGm[tSlotBase + static_cast<uint64_t>(k) * 8192ULL], l0cCur, fpS);
                    }
                    if (ti == 0U && myTailCount == 2U) {
                        k0InL1 = true;
                    }
                    if (kTailBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    if (kTailBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_MTE2>(qEv);
                    PipeBarrier<PIPE_FIX>();
                    CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(ti));
                }

                // Drain all BMM1 L1 reads cleanly before reusing L1 for BMM2 V[0..5]!
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);

                // Prefetch V[0] (and V[1] if numSteps0 >= 2) while waiting PReady(0) (overlaps AIV Softmax!)
                const uint32_t steps0 = rb0 + 1U;
                LoadNd2Nz(l1VBase[0U], vGm, headOff, 64U, D, D, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                bool v1Preloaded = false;
                if (steps0 >= 2U) {
                    LoadNd2Nz(l1VBase[16384U], vGm, headOff + 64ULL * D, 64U, D, D, 64U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    v1Preloaded = true;
                }

                // BMM2 for ti=0..(myTailCount-1): myTailCount==2 caches V[0..steps0-1] in l1VBase for 100% L1 reuse on ti=1!
                uint32_t cachedV = 0U;
                for (uint32_t ti = 0U; ti < myTailCount; ++ti) {
                    const uint32_t rb = (ti == 0U) ? rb0 : rb1;
                    const uint32_t curQkBc = (rb + 1U) * 64U;
                    const uint32_t numSteps = rb + 1U;
                    const uint64_t pSlotBase = static_cast<uint64_t>(ti) * 4ULL * 16384ULL;
                    const uint64_t oBase = headOff + static_cast<uint64_t>(rb * 64U) * D;
                    const bool keepAllV = (myTailCount == 2U);

                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(ti));
                    if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); ps.l1PBusy[0] = false; }
                    const uint32_t cCols0 = (curQkBc >= 128U) ? 128U : 64U;
                    LoadNd2Nz(l1P0, pWsGm, pSlotBase, 64U, 64U, cCols0, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

                    bool vTailBusy[2] = {false, false};
                    for (uint32_t si = 0U; si < numSteps; ++si) {
                        const uint32_t b = si & 1U;
                        const bool isLastS = (si + 1U == numSteps);
                        const TEventID pEv = (b == 0U) ? EVENT_ID6 : EVENT_ID7;
                        const TEventID vEv = (b == 0U) ? EVENT_ID1 : EVENT_ID5;
                        const bool vHitL1 = (si < cachedV);
                        if (!isLastS) {
                            const uint32_t nxtSi = si + 1U;
                            const uint32_t nb = b ^ 1U;
                            const TEventID nxtPEv = (nb == 0U) ? EVENT_ID6 : EVENT_ID7;
                            const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID5;
                            if (ps.l1PBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nb] = false; }
                            const uint32_t nCi = nxtSi >> 1U;
                            const uint32_t nChunkCols = ((nCi * 128U + 128U) <= curQkBc) ? 128U : 64U;
                            const uint64_t nPOff = pSlotBase + static_cast<uint64_t>(nCi) * 8192ULL +
                                                   (((nxtSi & 1U) != 0U) ? 64ULL : 0ULL);
                            LoadNd2Nz((nb == 0U) ? l1P0 : l1P1, pWsGm, nPOff, 64U, 64U, nChunkCols, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);

                            const bool nxtAlreadyLoaded = (nxtSi < cachedV) || (ti == 0U && nxtSi == 1U && v1Preloaded);
                            if (!nxtAlreadyLoaded) {
                                if (!keepAllV && vTailBusy[nb]) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(nxtVEv);
                                    vTailBusy[nb] = false;
                                }
                                const uint32_t dstSlot = keepAllV ? nxtSi : nb;
                                LoadNd2Nz(l1VBase[dstSlot * 16384U], vGm,
                                          headOff + static_cast<uint64_t>(nxtSi * 64U) * D, 64U, D, D, 64U);
                                SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                            }
                        }

                        WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                        if (!vHitL1) {
                            WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                        }

                        const uint32_t vSlot = keepAllV ? si : b;
                        LocalTensor<T> l1VCur = l1VBase[vSlot * 16384U];
                        LocalTensor<T>& l1PCur = (b == 0U) ? l1P0 : l1P1;
                        LocalTensor<T>& l0a = (b == 0U) ? l0a0 : l0a1;
                        const TEventID aEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;

                        if (ps.l0aBusy[b]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[b] = false; }
                        LoadData3DParamsV2Pro ldP;
                        ldP.channelSize = 64U;
                        ldP.extConfig = (64ULL << 16U) | 64ULL;
                        ldP.fMatrixCtrl = false;
                        LoadData<T>(l0a, l1PCur, ldP);
                        SetFlag<HardEvent::MTE1_MTE2>(pEv);
                        ps.l1PBusy[b] = true;

                        if (ps.l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); ps.l0bBusy[0] = false; }
                        LoadData3DParamsV2Pro ldVL;
                        ldVL.channelSize = 128U;
                        ldVL.extConfig = (64ULL << 16U) | 128ULL;
                        ldVL.fMatrixCtrl = true;
                        LoadData<T>(l0b0, l1VCur, ldVL);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);

                        MmadParams mpL{};
                        mpL.m = 64U; mpL.n = 128U; mpL.k = 64U;
                        mpL.cmatrixInitVal = (si == 0U);
                        mpL.unitFlag = isLastS ? 3U : 2U;
                        Mmad(l0c0, l0a, l0b0, mpL);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        ps.l0bBusy[0] = true;
                        if (isLastS) {
                            DataCopyCO12DstParams fpOL{};
                            fpOL.nz2ndEn = true; fpOL.nSize = 128U; fpOL.mSize = 64U;
                            fpOL.srcStride = 64U; fpOL.dstStride = D;
                            fpOL.quantPre = QuantMode_t::NoQuant; fpOL.unitFlag = 3U;
                            DataCopy<float, float>(oGm[oBase], l0c0, fpOL);
                        }

                        if (ps.l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); ps.l0bBusy[1] = false; }
                        LoadData3DParamsV2Pro ldVR;
                        ldVR.channelSize = static_cast<uint16_t>(dRightAlign);
                        ldVR.extConfig = (64ULL << 16U) | static_cast<uint64_t>(dRightAlign);
                        ldVR.fMatrixCtrl = true;
                        LoadData<T>(l0b1, l1VCur[8192U], ldVR);
                        if (!keepAllV) {
                            SetFlag<HardEvent::MTE1_MTE2>(vEv);
                            vTailBusy[b] = true;
                        }
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

                        MmadParams mpR{};
                        mpR.m = 64U; mpR.n = static_cast<uint16_t>(dRightAlign); mpR.k = 64U;
                        mpR.cmatrixInitVal = (si == 0U);
                        mpR.unitFlag = isLastS ? 3U : 2U;
                        Mmad(l0c1, l0a, l0b1, mpR);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                        ps.l0bBusy[1] = true;
                        SetFlag<HardEvent::M_MTE1>(aEv);
                        ps.l0aBusy[b] = true;
                        if (isLastS) {
                            DataCopyCO12DstParams fpOR{};
                            fpOR.nz2ndEn = true; fpOR.nSize = static_cast<uint16_t>(dRight); fpOR.mSize = 64U;
                            fpOR.srcStride = 64U; fpOR.dstStride = D;
                            fpOR.quantPre = QuantMode_t::NoQuant; fpOR.unitFlag = 3U;
                            DataCopy<float, float>(oGm[oBase + 128U], l0c1, fpOR);
                        }
                    }
                    if (keepAllV) {
                        cachedV = numSteps;
                    } else {
                        if (vTailBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        if (vTailBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                    }
                    if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); ps.l1PBusy[0] = false; }
                    if (ps.l1PBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7); ps.l1PBusy[1] = false; }
                }
            } else if (myTailCount > 0U) {
                bool tailQ0K0Prefetched = (myWholeHeads > 0U);
#pragma clang loop unroll(disable)
                for (uint32_t ti = 0U; ti <= myTailCount; ++ti) {
                    if (ti < myTailCount) {
                        uint32_t bh = 0U, qb = 0U;
                        GetWh4TailTask(plan, coreIdx, ti, bh, qb);
                        const uint32_t qStart = qb * 128U;
                        const uint32_t numChunks = qb + 1U;
                        const uint64_t headOff = static_cast<uint64_t>(bh) * headStride;
                        const uint32_t tSlot = ti & 1U;
                        const uint64_t tSlotBase = static_cast<uint64_t>(tSlot) * 4ULL * 16384ULL;

                        if (!tailQ0K0Prefetched) {
                            LoadNd2Nz(l1S2, qGm, headOff + static_cast<uint64_t>(qStart) * D, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            LoadNd2Nz(l1S3, kGm, headOff, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        }
                        tailQ0K0Prefetched = false;
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                        // Determine if we will immediately run TailBmm2 right after this TailBmm1 (so we prefetch its V0 into S1!)
                        const bool runBmm2After = (ti > 0U) || (myTailCount == 1U);
                        uint64_t v0PfHeadOff = headOff;
                        if (ti > 0U) {
                            uint32_t prevBh = 0U, prevQb = 0U;
                            GetWh4TailTask(plan, coreIdx, ti - 1U, prevBh, prevQb);
                            v0PfHeadOff = static_cast<uint64_t>(prevBh) * headStride;
                        }

                        bool kTailBusy[2] = {false, false};
                        for (uint32_t k = 0U; k < numChunks; ++k) {
                            const uint32_t kb = k & 1U;
                            const TEventID kEv = (kb == 0U) ? EVENT_ID3 : EVENT_ID0;
                            if (k + 1U < numChunks) {
                                const uint32_t nkb = kb ^ 1U;
                                const TEventID nkEv = (nkb == 0U) ? EVENT_ID3 : EVENT_ID0;
                                if (kTailBusy[nkb]) { WaitFlag<HardEvent::MTE1_MTE2>(nkEv); kTailBusy[nkb] = false; }
                                LoadNd2Nz((nkb == 0U) ? l1S3 : l1S0, kGm,
                                          headOff + static_cast<uint64_t>((k + 1U) * 128U) * D, 128U, D, D, 128U);
                                SetFlag<HardEvent::MTE2_MTE1>(nkEv);
                            } else if (runBmm2After) {
                                LoadNd2Nz(l1VBase[0U], vGm, v0PfHeadOff, 64U, D, D, 64U);
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                            }
                            WaitFlag<HardEvent::MTE2_MTE1>(kEv);
                            LocalTensor<T>& l1KCur = (kb == 0U) ? l1S3 : l1S0;
                            if (k + 1U < numChunks) {
                                Wh4Bmm1FullChunk(l1S2, l1KCur, l0a0, l0a1, l0b0, l0b1, ((k & 1U) == 0U) ? l0c0 : l0c1,
                                                 sWsGm, tSlotBase + static_cast<uint64_t>(k) * 16384ULL, dAlignC0, dRightAlignC0,
                                                 false, EVENT_ID2, true, kEv, abBuf, ps);
                                kTailBusy[kb] = true;
                            } else {
                                const bool swapC = ((k & 1U) == 1U);
                                Wh4Bmm1HalfMChunk(l1S2, l1KCur, l0a0, l0a1, l0b0, l0b1,
                                                  swapC ? l0c0 : l0c1, swapC ? l0c1 : l0c0,
                                                  sWsGm, tSlotBase + static_cast<uint64_t>(k) * 16384ULL, tSlot,
                                                  dAlignC0, dRightAlignC0, false, true, EVENT_ID2, true, kEv, abBuf, ps);
                                kTailBusy[kb] = true;
                            }
                        }
                        if (kTailBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                        if (kTailBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    }

                    // Run TailBmm2 for task (ti - 1) — or task 0 directly if myTailCount == 1!
                    if (ti > 0U || myTailCount == 1U) {
                        const uint32_t bTi = (ti > 0U) ? (ti - 1U) : 0U;
                        uint32_t bh = 0U, qb = 0U;
                        GetWh4TailTask(plan, coreIdx, bTi, bh, qb);
                        const uint32_t qStart = qb * 128U;
                        const uint32_t numChunks = qb + 1U;
                        const uint32_t numSteps = numChunks * 2U;
                        const uint64_t headOff = static_cast<uint64_t>(bh) * headStride;
                        const uint64_t oBase = headOff + static_cast<uint64_t>(qStart) * D;
                        const uint32_t pSlot = bTi & 1U;
                        const uint64_t pSlotBase = static_cast<uint64_t>(pSlot) * 4ULL * 16384ULL;

                        if (ti == myTailCount && myTailCount > 1U) {
                            // Final drain BMM2: V0 wasn't prefetched in a preceding BMM1
                            LoadNd2Nz(l1VBase[0U], vGm, headOff, 64U, D, D, 64U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        }
                        // Overlap next tail task's Q (S2) & K0 (S3) during this BMM2 (S2 & S3 are 100% unused during TailBmm2!)
                        if (ti + 1U < myTailCount && ti > 0U) {
                            uint32_t nBh = 0U, nQb = 0U;
                            GetWh4TailTask(plan, coreIdx, ti + 1U, nBh, nQb);
                            const uint64_t nHeadOff = static_cast<uint64_t>(nBh) * headStride;
                            LoadNd2Nz(l1S2, qGm, nHeadOff + static_cast<uint64_t>(nQb * 128U) * D, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            LoadNd2Nz(l1S3, kGm, nHeadOff, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            tailQ0K0Prefetched = true;
                        }

                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(pSlot));
                        if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); ps.l1PBusy[0] = false; }
                        LoadHalfMPChunk(l1P0, pWsGm, pSlotBase, qStart, numChunks * 128U, 0U, 64U, false);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

                        bool vTailBusy[2] = {false, false};
                        for (uint32_t si = 0U; si < numSteps; ++si) {
                            const uint32_t kOff = si * 64U;
                            const uint32_t b = si & 1U;
                            const TEventID pEv = (b == 0U) ? EVENT_ID6 : EVENT_ID7;
                            const TEventID vEv = (b == 0U) ? EVENT_ID1 : EVENT_ID5;
                            if (si + 1U < numSteps) {
                                const uint32_t nb = b ^ 1U;
                                const TEventID nxtPEv = (nb == 0U) ? EVENT_ID6 : EVENT_ID7;
                                const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID5;
                                if (ps.l1PBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nb] = false; }
                                LoadHalfMPChunk((nb == 0U) ? l1P0 : l1P1, pWsGm, pSlotBase, qStart, numChunks * 128U,
                                                kOff + 64U, 64U, (si + 2U == numSteps));
                                SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);
                                if (vTailBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtVEv); vTailBusy[nb] = false; }
                                LoadNd2Nz(l1VBase[nb * 16384U], vGm,
                                          headOff + static_cast<uint64_t>(kOff + 64U) * D, 64U, D, D, 64U);
                                SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                            }
                            WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                            WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                            LocalTensor<T> l1VCur = l1VBase[b * 16384U];
                            Wh4Bmm2StepCore(si, numSteps, D, dRight, dRightAlign, oBase,
                                            (b == 0U) ? l1P0 : l1P1, 0U, b, true, l1VCur, pEv, true, vEv,
                                            l0aT0, l0aB0, l0aT1, l0aB1, l0b0, l0b1,
                                            l0cTL, l0cBL, l0cTR, l0cBR, oGm, ps);
                            vTailBusy[b] = true;
                        }
                        if (vTailBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        if (vTailBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                        if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); ps.l1PBusy[0] = false; }
                        if (ps.l1PBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7); ps.l1PBusy[1] = false; }
                        if (myTailCount == 1U) {
                            break;
                        }
                    }
                }
            }

            if (ps.l0aBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (ps.l0aBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            if (ps.l0bBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            if (ps.l0bBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            PipeBarrier<PIPE_FIX>();
        }
    }

    // ========================================================================
    // AIV 2-Buf 48-Bank-Staggered Strip-Softmax Engine (FP16 Chunk-Major, FP32 Row-Major)
    // ========================================================================
    // Fast 2-stage 1-cyc/rep BlockReduce helpers (9x faster than WholeReduce* on 910B!)
    static __aicore__ __attribute__((always_inline)) inline void FastRowMax64Fp32(
        LocalTensor<float>& dst, LocalTensor<float>& src, LocalTensor<float>& scratch, uint32_t rows) {
        BlockReduceMax<float, false>(scratch, src, static_cast<uint8_t>(rows), 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        BlockReduceMax<float, false>(dst, scratch, static_cast<uint8_t>(CeilDivU(rows, 8U)), 64U, 1U, 1U, 8U);
    }

    static __aicore__ __attribute__((always_inline)) inline void FastRowSum64Fp32(
        LocalTensor<float>& dst, LocalTensor<float>& src, LocalTensor<float>& scratch, uint32_t rows) {
        BlockReduceSum<float, false>(scratch, src, static_cast<uint8_t>(rows), 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float, false>(dst, scratch, static_cast<uint8_t>(CeilDivU(rows, 8U)), 64U, 1U, 1U, 8U);
    }

    static __aicore__ __attribute__((always_inline)) inline void FastRowMax64Fp16(
        LocalTensor<half>& rowMaxH, LocalTensor<half>& src64H, LocalTensor<half>& scratchH, uint32_t rows) {
        // Bit-exact native FP16 RowMax (0.0 ULP error!): 64->32->16 tree fold + BlockReduceMax<half> (4.3x fewer reps, 0 Cast!)
        const uint8_t r4 = static_cast<uint8_t>(CeilDivU(rows, 4U));
        const uint8_t r8 = static_cast<uint8_t>(CeilDivU(rows, 8U));
        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        Max<half, false>(scratchH, src64H, src64H[16U], 128U, r4, {1, 2, 2, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        Max<half, false>(src64H, scratchH, scratchH[16U], 128U, r8, {1, 2, 2, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        BlockReduceMax<half, false>(rowMaxH, src64H, r8, 128U, 1U, 1U, 8U);
    }

    static __aicore__ __attribute__((always_inline)) inline void FastRowMax128Fp16(
        LocalTensor<half>& rowMaxH, LocalTensor<half>& src128H, LocalTensor<half>& scratchH, uint32_t rows) {
        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Max<half, false>(scratchH, src128H, src128H[64U], 64U, static_cast<uint8_t>(rows), {1, 1, 1, 4, 8, 8});
        PipeBarrier<PIPE_V>();
        FastRowMax64Fp16(rowMaxH, scratchH, src128H, rows);
    }

    static __aicore__ __attribute__((always_inline)) inline void TreeFoldMaxFp32Chunk(
        LocalTensor<float>& rowMax, LocalTensor<float>& sUb,
        LocalTensor<float>& tmp0, LocalTensor<float>& tmp1,
        uint32_t stripR, uint32_t curQkBc, uint32_t chunkElems) {
        const uint32_t numFull128 = curQkBc >> 7U;
        const bool hasOdd64 = ((curQkBc & 64U) != 0U);
        if (numFull128 == 0U) {
            FastRowMax64Fp32(rowMax, sUb, tmp0, stripR);
            return;
        }
        if (numFull128 == 1U) {
            Max<float, false>(tmp0, sUb, sUb[64U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            if (hasOdd64) {
                Max<float, false>(tmp0, tmp0, sUb[chunkElems], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            FastRowMax64Fp32(rowMax, tmp0, tmp1, stripR);
            return;
        }
        // Adjacent anti-phase 128-col chunk pair folding (sUb[2p] group 0 vs sUb[2p+1] group 8; tmp0 g0 vs tmp1 g8):
        // Eliminates 100% of DAV_2201 16-bank-group Read-Read collisions for FP32 S=256..1024!
        const uint32_t pairs = numFull128 >> 1U;
        const uint32_t dstChunkElems = stripR * 128U;
        const uint8_t reps128 = static_cast<uint8_t>(2U * stripR);
        uint32_t rem = 1U;
        if (pairs == 1U) {
            Max<float, false>(tmp0, sUb, sUb[chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        } else {
            const uint32_t q = pairs >> 1U;
            const uint32_t p2 = pairs - q;
            for (uint32_t p = 0U; p < q; ++p) {
                Max<float, false>(tmp0[p * dstChunkElems], sUb[(2U * p) * chunkElems],
                                  sUb[(2U * p + 1U) * chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            }
            for (uint32_t p = 0U; p < p2; ++p) {
                Max<float, false>(tmp1[p * dstChunkElems], sUb[(2U * (q + p)) * chunkElems],
                                  sUb[(2U * (q + p) + 1U) * chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            Max<float, false>(tmp0, tmp0, tmp1, 64U, static_cast<uint8_t>(q * reps128), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            if (p2 > q) {
                Max<float, false>(tmp0, tmp0, tmp1[q * dstChunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            rem = q;
        }
        if ((numFull128 & 1U) != 0U) {
            Max<float, false>(tmp0, tmp0, sUb[(numFull128 - 1U) * chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        bool inTmp0 = true;
        if (rem > 1U) {
            Max<float, false>(tmp1, tmp0, tmp0[dstChunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            inTmp0 = false;
        }
        LocalTensor<float>& final128 = inTmp0 ? tmp0 : tmp1;
        LocalTensor<float>& other    = inTmp0 ? tmp1 : tmp0;
        Max<float, false>(other, final128, final128[64U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        if (hasOdd64) {
            Max<float, false>(other, other, sUb[numFull128 * chunkElems], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        FastRowMax64Fp32(rowMax, other, final128, stripR);
    }

    static __aicore__ __attribute__((always_inline)) inline void TreeFoldSumFp32Chunk(
        LocalTensor<float>& rowSum, LocalTensor<float>& sUb,
        LocalTensor<float>& tmp0, LocalTensor<float>& tmp1,
        uint32_t stripR, uint32_t curQkBc, uint32_t chunkElems) {
        const uint32_t numFull128 = curQkBc >> 7U;
        const bool hasOdd64 = ((curQkBc & 64U) != 0U);
        if (numFull128 == 0U) {
            FastRowSum64Fp32(rowSum, sUb, tmp0, stripR);
            return;
        }
        if (numFull128 == 1U) {
            Add<float, false>(tmp0, sUb, sUb[64U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 16, 16});
            PipeBarrier<PIPE_V>();
            if (hasOdd64) {
                Add<float, false>(tmp0, tmp0, sUb[chunkElems], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            FastRowSum64Fp32(rowSum, tmp0, tmp1, stripR);
            return;
        }
        const uint32_t pairs = numFull128 >> 1U;
        const uint32_t dstChunkElems = stripR * 128U;
        const uint8_t reps128 = static_cast<uint8_t>(2U * stripR);
        uint32_t rem = 1U;
        if (pairs == 1U) {
            Add<float, false>(tmp0, sUb, sUb[chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        } else {
            const uint32_t q = pairs >> 1U;
            const uint32_t p2 = pairs - q;
            for (uint32_t p = 0U; p < q; ++p) {
                Add<float, false>(tmp0[p * dstChunkElems], sUb[(2U * p) * chunkElems],
                                  sUb[(2U * p + 1U) * chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            }
            for (uint32_t p = 0U; p < p2; ++p) {
                Add<float, false>(tmp1[p * dstChunkElems], sUb[(2U * (q + p)) * chunkElems],
                                  sUb[(2U * (q + p) + 1U) * chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            Add<float, false>(tmp0, tmp0, tmp1, 64U, static_cast<uint8_t>(q * reps128), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            if (p2 > q) {
                Add<float, false>(tmp0, tmp0, tmp1[q * dstChunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            rem = q;
        }
        if ((numFull128 & 1U) != 0U) {
            Add<float, false>(tmp0, tmp0, sUb[(numFull128 - 1U) * chunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        bool inTmp0 = true;
        if (rem > 1U) {
            Add<float, false>(tmp1, tmp0, tmp0[dstChunkElems], 64U, reps128, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            inTmp0 = false;
        }
        LocalTensor<float>& final128 = inTmp0 ? tmp0 : tmp1;
        LocalTensor<float>& other    = inTmp0 ? tmp1 : tmp0;
        Add<float, false>(other, final128, final128[64U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        if (hasOdd64) {
            Add<float, false>(other, other, sUb[numFull128 * chunkElems], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        FastRowSum64Fp32(rowSum, other, final128, stripR);
    }

    // Row-major FP16 tree reductions (used by HeadResidentPad in flash_attention.h & mUb check)
    static __aicore__ __attribute__((always_inline)) inline void TreeFoldMaxFp16(
        LocalTensor<half>& rowMaxH, LocalTensor<half>& sUb,
        LocalTensor<half>& tmp0H, LocalTensor<half>& tmp1H,
        uint32_t stripR, uint32_t curQkBc, uint8_t curBcBlkH) {
        const uint32_t num128 = curQkBc >> 7U;
        const bool hasOdd64 = ((curQkBc & 64U) != 0U);
        if (num128 == 0U) {
            LocalTensor<float> f0 = tmp0H.ReinterpretCast<float>();
            LocalTensor<float> f1 = tmp1H.ReinterpretCast<float>();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Cast<float, half, false>(f0, sUb, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(stripR), {1, 1, 8, curBcBlkH});
            PipeBarrier<PIPE_V>();
            FastRowMax64Fp32(f0, f0, f1, stripR);
            PipeBarrier<PIPE_V>();
            Cast<half, float, false>(rowMaxH, f0, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            return;
        }
        if (num128 == 1U) {
            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Max<half, false>(tmp0H, sUb, sUb[64U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 4, curBcBlkH, curBcBlkH});
            PipeBarrier<PIPE_V>();
            if (hasOdd64) {
                Max<half, false>(tmp0H, tmp0H, sUb[128U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 4, 4, curBcBlkH});
                PipeBarrier<PIPE_V>();
            }
            FastRowMax64Fp16(rowMaxH, tmp0H, tmp1H, stripR);
            return;
        }
        const uint32_t pairs = num128 >> 1U;
        const uint32_t sliceElems = stripR * 128U;
        const BinaryRepeatParams foldP{1, 1, 1, 8, curBcBlkH, curBcBlkH};
        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        for (uint32_t p = 0U; p < pairs; ++p) {
            Max<half, false>(tmp0H[p * sliceElems], sUb[p * 256U], sUb[p * 256U + 128U],
                             128U, static_cast<uint8_t>(stripR), foldP);
        }
        PipeBarrier<PIPE_V>();
        if ((num128 & 1U) != 0U) {
            Max<half, false>(tmp0H, tmp0H, sUb[(num128 - 1U) * 128U],
                             128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, curBcBlkH});
            PipeBarrier<PIPE_V>();
        }
        if (hasOdd64) {
            Max<half, true>(tmp0H, tmp0H, sUb[num128 * 128U],
                            64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, curBcBlkH});
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();
        }
        uint32_t rem = pairs;
        bool inTmp0 = true;
        while (rem > 1U) {
            const uint32_t halfRem = rem >> 1U;
            LocalTensor<half>& src = inTmp0 ? tmp0H : tmp1H;
            LocalTensor<half>& dst = inTmp0 ? tmp1H : tmp0H;
            Max<half, false>(dst, src, src[halfRem * sliceElems],
                             128U, static_cast<uint8_t>(halfRem * stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            if ((rem & 1U) != 0U) {
                Max<half, false>(dst, dst, src[(rem - 1U) * sliceElems],
                                 128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            rem = halfRem;
            inTmp0 = !inTmp0;
        }
        LocalTensor<half>& finalSrc = inTmp0 ? tmp0H : tmp1H;
        LocalTensor<half>& otherH   = inTmp0 ? tmp1H : tmp0H;
        FastRowMax128Fp16(rowMaxH, finalSrc, otherH, stripR);
    }

    static __aicore__ __attribute__((always_inline)) inline void TreeFoldSumFp16ToFp32(
        LocalTensor<float>& rowSum, LocalTensor<half>& sUb,
        LocalTensor<float>& tmp0, LocalTensor<float>& tmp1,
        uint32_t stripR, uint32_t num64, uint8_t curBcBlkH) {
        const uint32_t sliceElems = stripR * 64U;
        const uint32_t slotsPerTmp = 4096U / sliceElems;
        const UnaryRepeatParams castP{1, 1, 8, curBcBlkH};
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        const uint32_t b0Cnt = (num64 < slotsPerTmp) ? num64 : slotsPerTmp;
        for (uint32_t s = 0U; s < b0Cnt; ++s) {
            Cast<float, half, false>(tmp0[s * sliceElems], sUb[s * 64U], RoundMode::CAST_NONE,
                                     64U, static_cast<uint8_t>(stripR), castP);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t base = b0Cnt; base < num64; base += slotsPerTmp) {
            const uint32_t cnt = (num64 - base < slotsPerTmp) ? (num64 - base) : slotsPerTmp;
            for (uint32_t s = 0U; s < cnt; ++s) {
                Cast<float, half, false>(tmp1[s * sliceElems], sUb[(base + s) * 64U], RoundMode::CAST_NONE,
                                         64U, static_cast<uint8_t>(stripR), castP);
            }
            PipeBarrier<PIPE_V>();
            Add<float, false>(tmp0, tmp0, tmp1, 64U, static_cast<uint8_t>(cnt * stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        uint32_t rem = b0Cnt;
        bool inTmp0 = true;
        while (rem > 1U) {
            const uint32_t halfRem = rem >> 1U;
            LocalTensor<float>& src = inTmp0 ? tmp0 : tmp1;
            LocalTensor<float>& dst = inTmp0 ? tmp1 : tmp0;
            Add<float, false>(dst, src, src[halfRem * sliceElems],
                              64U, static_cast<uint8_t>(halfRem * stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            if ((rem & 1U) != 0U) {
                Add<float, false>(dst, dst, src[(rem - 1U) * sliceElems],
                                  64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            rem = halfRem;
            inTmp0 = !inTmp0;
        }
        LocalTensor<float>& finalSrc = inTmp0 ? tmp0 : tmp1;
        LocalTensor<float>& otherTmp = inTmp0 ? tmp1 : tmp0;
        FastRowSum64Fp32(rowSum, finalSrc, otherTmp, stripR);
    }

    static __aicore__ __attribute__((always_inline)) inline void TreeFoldMaxFp16Chunk(
        LocalTensor<half>& rowMaxH, LocalTensor<half>& sUb,
        LocalTensor<half>& tmp0H, LocalTensor<half>& tmp1H,
        uint32_t rows, uint32_t stripR, uint32_t curQkBc, uint32_t chunkElems) {
        const uint32_t numFull128 = curQkBc >> 7U;
        const bool hasOdd64 = ((curQkBc & 64U) != 0U);
        if (numFull128 == 0U) {
            LocalTensor<float> f0 = tmp0H.ReinterpretCast<float>();
            LocalTensor<float> f1 = tmp1H.ReinterpretCast<float>();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Cast<float, half, false>(f0, sUb, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(rows), {1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
            FastRowMax64Fp32(f0, f0, f1, rows);
            PipeBarrier<PIPE_V>();
            Cast<half, float, false>(rowMaxH, f0, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            return;
        }
        if (numFull128 == 1U) {
            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Max<half, false>(tmp0H, sUb, sUb[64U], 64U, static_cast<uint8_t>(rows), {1, 1, 1, 4, 8, 8});
            PipeBarrier<PIPE_V>();
            if (hasOdd64) {
                Max<half, false>(tmp0H, tmp0H, sUb[chunkElems], 64U, static_cast<uint8_t>(rows), {1, 1, 1, 4, 4, 4});
                PipeBarrier<PIPE_V>();
            }
            FastRowMax64Fp16(rowMaxH, tmp0H, tmp1H, rows);
            return;
        }
        // Adjacent anti-phase pair folding (sUb[2p] group 0 vs sUb[2p+1] group 8; tmp0H group 0 vs tmp1H group 8):
        // Eliminates 100% of DAV_2201 16-bank-group Read-Read collisions for S=256/512/768/1024!
        const uint32_t pairs = numFull128 >> 1U;
        const uint32_t dstChunkElems = stripR * 128U;
        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        uint32_t rem = 1U;
        if (pairs == 1U) {
            Max<half, false>(tmp0H, sUb, sUb[chunkElems],
                             128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        } else {
            const uint32_t q = pairs >> 1U;
            const uint32_t p2 = pairs - q;
            for (uint32_t p = 0U; p < q; ++p) {
                Max<half, false>(tmp0H[p * dstChunkElems], sUb[(2U * p) * chunkElems],
                                 sUb[(2U * p + 1U) * chunkElems],
                                 128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
            }
            for (uint32_t p = 0U; p < p2; ++p) {
                Max<half, false>(tmp1H[p * dstChunkElems], sUb[(2U * (q + p)) * chunkElems],
                                 sUb[(2U * (q + p) + 1U) * chunkElems],
                                 128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            Max<half, false>(tmp0H, tmp0H, tmp1H,
                             128U, static_cast<uint8_t>(q * stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            if (p2 > q) {
                Max<half, false>(tmp0H, tmp0H, tmp1H[q * dstChunkElems],
                                 128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            rem = q;
        }
        if ((numFull128 & 1U) != 0U) {
            Max<half, false>(tmp0H, tmp0H, sUb[(numFull128 - 1U) * chunkElems],
                             128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        if (hasOdd64) {
            Max<half, true>(tmp0H, tmp0H, sUb[numFull128 * chunkElems],
                            64U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 4});
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();
        }
        if (rem > 1U) {
            Max<half, false>(tmp1H, tmp0H, tmp0H[dstChunkElems],
                             128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            FastRowMax128Fp16(rowMaxH, tmp1H, tmp0H, rows);
        } else {
            FastRowMax128Fp16(rowMaxH, tmp0H, tmp1H, rows);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void TreeFoldSumFp16Fast(
        LocalTensor<float>& rowSum, LocalTensor<half>& sUb,
        LocalTensor<float>& tmp0, LocalTensor<float>& tmp1,
        LocalTensor<half>& tmp0H, LocalTensor<half>& tmp1H,
        uint32_t stripR, uint32_t curQkBc, uint32_t chunkElems) {
        const uint32_t numFull128 = curQkBc >> 7U;
        const bool hasOdd64 = ((curQkBc & 64U) != 0U);
        const uint32_t dstChunkElems = stripR * 128U;

        if (numFull128 == 0U) {
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Cast<float, half, false>(tmp0, sUb, RoundMode::CAST_NONE,
                                     64U, static_cast<uint8_t>(stripR), {1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
            FastRowSum64Fp32(rowSum, tmp0, tmp1, stripR);
            return;
        }
        if (numFull128 == 1U) {
            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Add<half, false>(tmp0H, sUb, sUb[64U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 4, 8, 8});
            PipeBarrier<PIPE_V>();
            if (hasOdd64) {
                Add<half, false>(tmp0H, tmp0H, sUb[chunkElems], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 4, 4, 4});
                PipeBarrier<PIPE_V>();
            }
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Cast<float, half, false>(tmp1, tmp0H, RoundMode::CAST_NONE,
                                     64U, static_cast<uint8_t>(stripR), {1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
            FastRowSum64Fp32(rowSum, tmp1, tmp0, stripR);
            return;
        }

        // Mask is ALREADY (~0ULL, ~0ULL) coming out of Exp<half, false> -> zero redundant SetVectorMask!
        const uint32_t pairs = numFull128 >> 1U;
        uint32_t rem = 1U;
        if (pairs == 1U) {
            Add<half, false>(tmp0H, sUb, sUb[chunkElems],
                             128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        } else {
            const uint32_t q = pairs >> 1U;
            const uint32_t p2 = pairs - q;
            for (uint32_t p = 0U; p < q; ++p) {
                Add<half, false>(tmp0H[p * dstChunkElems], sUb[(2U * p) * chunkElems],
                                 sUb[(2U * p + 1U) * chunkElems],
                                 128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
            }
            for (uint32_t p = 0U; p < p2; ++p) {
                Add<half, false>(tmp1H[p * dstChunkElems], sUb[(2U * (q + p)) * chunkElems],
                                 sUb[(2U * (q + p) + 1U) * chunkElems],
                                 128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
            }
            PipeBarrier<PIPE_V>();
            Add<half, false>(tmp0H, tmp0H, tmp1H,
                             128U, static_cast<uint8_t>(q * stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            if (p2 > q) {
                Add<half, false>(tmp0H, tmp0H, tmp1H[q * dstChunkElems],
                                 128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            rem = q;
        }
        if ((numFull128 & 1U) != 0U) {
            Add<half, false>(tmp0H, tmp0H, sUb[(numFull128 - 1U) * chunkElems],
                             128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        if (hasOdd64) {
            Add<half, true>(tmp0H, tmp0H, sUb[numFull128 * chunkElems],
                            64U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 4});
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();
        }
        bool inTmp0 = true;
        if (rem > 1U) {
            Add<half, false>(tmp1H, tmp0H, tmp0H[dstChunkElems],
                             128U, static_cast<uint8_t>(stripR), {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            inTmp0 = false;
        }
        LocalTensor<half>& finalH  = inTmp0 ? tmp0H : tmp1H;
        LocalTensor<half>& otherH  = inTmp0 ? tmp1H : tmp0H;
        LocalTensor<float>& finalF = inTmp0 ? tmp0 : tmp1;
        LocalTensor<float>& otherF = inTmp0 ? tmp1 : tmp0;
        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Add<half, false>(otherH, finalH, finalH[64U], 64U, static_cast<uint8_t>(stripR), {1, 1, 1, 4, 8, 8});
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Cast<float, half, false>(finalF, otherH, RoundMode::CAST_NONE,
                                 64U, static_cast<uint8_t>(stripR), {1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
        FastRowSum64Fp32(rowSum, finalF, otherF, stripR);
    }

    template <bool kHasMask>
    static __aicore__ __attribute__((always_inline)) inline uint32_t CalcStripR(uint32_t BrV, uint32_t curQkBc) {
        uint32_t maxR;
        if constexpr (std::is_same_v<T, half>) {
            if constexpr (!kHasMask) {
                // Keep 1-strip stripR=64 up to curQkBc<=256 (16640 halfs <= rtSElems); 2-strip DB for >=320 cols
                maxR = (curQkBc <= 256U) ? 64U : 32U;
            } else {
                maxR = (curQkBc <= 256U) ? 64U : ((curQkBc <= 512U) ? 32U : 16U);
            }
        } else {
            if constexpr (!kHasMask) {
                // NoMask FP32 gets 68 KiB/buf (reclaiming mUb0/mUb1!): stripR=32 up to curQkBc<=512 (#15: 2 strips!)
                maxR = (curQkBc <= 128U) ? 64U : ((curQkBc <= 512U) ? 32U : 16U);
            } else {
                maxR = (curQkBc <= 128U) ? 64U
                     : ((curQkBc <= 256U) ? 32U
                     : ((curQkBc <= 512U) ? 16U : 8U));
            }
        }
        return (BrV < maxR) ? BrV : maxR;
    }

    static __aicore__ __attribute__((always_inline)) inline void IssueStripSDma(
        uint32_t si, uint32_t buf, uint32_t slot, uint32_t numStrips,
        uint32_t Br, uint32_t subRowBase, uint32_t stripR,
        uint32_t myQkBc, uint32_t gmQkBc, bool halfMDiag, uint32_t subId,
        uint64_t slotBase,
        GlobalTensor<T>& sWsGm, LocalTensor<T>& sUb0, LocalTensor<T>& sUb1,
        bool* sMte3Busy) {
        (void)slot;
        (void)numStrips;
        (void)gmQkBc;
        const TEventID sEv = (buf == 0U) ? EVENT_ID0 : EVENT_ID1;
        LocalTensor<T>& sUb = (buf == 0U) ? sUb0 : sUb1;
        const uint32_t stripRowOff = subRowBase + si * stripR;

        if (sMte3Busy[buf]) {
            WaitFlag<HardEvent::MTE3_MTE2>(sEv);
            sMte3Busy[buf] = false;
        }
        const uint32_t numFull128 = myQkBc >> 7U;
        const bool hasOdd64 = ((myQkBc & 64U) != 0U);
        // +256B (+128 halfs / +64 floats, dstStride=8 blocks) bank-group stagger between adjacent 128-col chunks!
        const uint32_t chunkElems = stripR * 128U + (std::is_same_v<T, half> ? 128U : 64U);
        if (!std::is_same_v<T, half> && halfMDiag && subId == 1U) {
            // FP32 halfMDiag bottom half (rows 64..127): pre-diag [128,128] + contiguous diag Left-64 [128,64] & Right-64 [64,64]
            const uint32_t pre128 = numFull128 - 1U;
            if (pre128 > 0U) {
                DataCopyParams cpPre{
                    static_cast<uint16_t>(pre128),
                    static_cast<uint16_t>((stripR * 128U * 4U) >> 5U),
                    static_cast<uint16_t>(((128U - stripR) * 128U * 4U) >> 5U),
                    8U};
                DataCopy(sUb, sWsGm[slotBase + static_cast<uint64_t>(stripRowOff) * 128U], cpPre);
            }
            const uint64_t diagBase = slotBase + static_cast<uint64_t>(pre128 * 128U) * 128U;
            const DataCopyParams cpDiag{static_cast<uint16_t>(stripR), 8U, 0U, 8U};
            DataCopy(sUb[pre128 * chunkElems], sWsGm[diagBase + static_cast<uint64_t>(stripRowOff) * 64U], cpDiag);
            DataCopy(sUb[pre128 * chunkElems + 64U],
                     sWsGm[diagBase + 128ULL * 64ULL + static_cast<uint64_t>(stripRowOff - 64U) * 64U], cpDiag);
        } else {
            if (numFull128 > 0U) {
                DataCopyParams cpFull{
                    static_cast<uint16_t>(numFull128),
                    static_cast<uint16_t>((stripR * 128U * ELEM_BYTES) >> 5U),
                    static_cast<uint16_t>(((Br - stripR) * 128U * ELEM_BYTES) >> 5U),
                    8U};
                DataCopy(sUb, sWsGm[slotBase + static_cast<uint64_t>(stripRowOff) * 128U], cpFull);
            }
            if (hasOdd64) {
                const uint64_t oddGmOff = slotBase +
                                          static_cast<uint64_t>(numFull128 * 128U) * Br +
                                          static_cast<uint64_t>(stripRowOff) * 64U;
                DataCopy(sUb[numFull128 * chunkElems], sWsGm[oddGmOff], stripR * 64U);
            }
        }
        SetFlag<HardEvent::MTE2_V>(sEv);
    }

    template <bool kIsCausal>
    static __aicore__ __attribute__((always_inline)) inline void IssueStripMDma(
        uint32_t si, uint32_t buf, uint32_t stripR, uint32_t myQBase, uint32_t S,
        uint32_t curEffS, uint32_t curQkBc, uint32_t bIdx, uint64_t maskBatchStride,
        GlobalTensor<T>& mGm, LocalTensor<T>& mUb0, LocalTensor<T>& mUb1,
        bool* mVBusy) {
        (void)kIsCausal;
        const uint32_t stQStart = myQBase + si * stripR;
        const uint32_t validR = (stQStart < S) ? ((S - stQStart < stripR) ? (S - stQStart) : stripR) : 0U;
        if (validR == 0U) {
            return;
        }
        const TEventID mEv = (buf == 0U) ? EVENT_ID2 : EVENT_ID3;
        LocalTensor<T>& mUb = (buf == 0U) ? mUb0 : mUb1;
        if (mVBusy[buf]) {
            WaitFlag<HardEvent::V_MTE2>(mEv);
            mVBusy[buf] = false;
        }
        const uint64_t mOff = static_cast<uint64_t>(bIdx) * maskBatchStride +
                              static_cast<uint64_t>(stQStart) * S;
        if (curEffS == S && curEffS == curQkBc && (((S * ELEM_BYTES) & 31U) == 0U)) {
            // Single contiguous 1D burst into row-major mUb (best 910B4 HBM/L2 burst coalescing on #08/#12/#13!)
            DataCopy(mUb, mGm[mOff], validR * curQkBc);
        } else {
            const uint32_t mBytes = curEffS * ELEM_BYTES;
            const uint32_t mSrcStrideBytes = (S - curEffS) * ELEM_BYTES;
            const uint32_t mPadBytes = curQkBc * ELEM_BYTES;
            const uint16_t mDstGapBlk = static_cast<uint16_t>((mPadBytes - CeilAlignU(mBytes, 32U)) / 32U);
            const uint8_t mRightPad = static_cast<uint8_t>((CeilAlignU(mBytes, 32U) - mBytes) / ELEM_BYTES);
            DataCopyExtParams cpM{static_cast<uint16_t>(validR), mBytes, mSrcStrideBytes, mDstGapBlk, 0U};
            DataCopyPadExtParams<T> padM{true, 0U, mRightPad, static_cast<T>(0.0f)};
            DataCopyPad(mUb, mGm[mOff], cpM, padM);
        }
        SetFlag<HardEvent::MTE2_V>(mEv);
    }

    // Cold zero-stack helper for extreme FP16 attention mask row-shift (keeps RunAivCore<true> << 16 KiB!)
    static __aicore__ __attribute__((noinline, aligned(128))) void ShiftExtremeMaskFp16(
        uint32_t mUbOff, uint32_t validRCurQkBc) {
        if constexpr (std::is_same_v<T, half>) {
            const uint32_t validR = validRCurQkBc & 0xFFFFU;
            const uint32_t curQkBc = validRCurQkBc >> 16U;
            const uint8_t curBcBlkH = static_cast<uint8_t>(curQkBc >> 4U);
            const uint32_t numFull128 = curQkBc >> 7U;
            const bool hasOdd64 = ((curQkBc & 64U) != 0U);

            LocalTensor<half> mUb(TPosition::VECCALC, mUbOff, 16384U);
            LocalTensor<half> rowMax(TPosition::VECCALC, FsUbFp16::OFF_ROW_MAX, 128U);
            LocalTensor<half> brcbUb(TPosition::VECCALC, FsUbFp16::OFF_BRCB_F16, 1024U);
            LocalTensor<uint8_t> cmpMask(TPosition::VECCALC, FsUbFp16::OFF_TMP1, 16384U);

            CompareScalar(cmpMask, rowMax, static_cast<half>(-29000.0f), CMPMODE::GT, 128U);
            PipeBarrier<PIPE_V>();
            Select(rowMax, cmpMask, rowMax, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, 128U);
            PipeBarrier<PIPE_V>();
            Brcb(brcbUb, rowMax, static_cast<uint8_t>(CeilDivU(validR, 8U)), {1, 8});
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams mRowP{1, 1, 0, curBcBlkH, curBcBlkH, 1};
            for (uint32_t cOff = 0U; cOff < numFull128 * 128U; cOff += 128U) {
                Sub<half, false>(mUb[cOff], mUb[cOff], brcbUb, 128U, static_cast<uint8_t>(validR), mRowP);
            }
            if (hasOdd64) {
                Sub<half, true>(mUb[numFull128 * 128U], mUb[numFull128 * 128U], brcbUb,
                                64U, static_cast<uint8_t>(validR), mRowP);
                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            }
            PipeBarrier<PIPE_V>();
        } else {
            (void)mUbOff;
            (void)validRCurQkBc;
        }
    }

    template <bool kHasMask, bool kIsCausal, bool kSingleStep, bool kPairMode = false, bool kDirectP = false>
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAivCore(
        GM_ADDR maskAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t subId = static_cast<uint32_t>(get_subblockid());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t BrV = Br >> 1U;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t totalTasks = td->totalTasks;
        constexpr uint32_t isCausal = kIsCausal ? 1U : 0U;
        constexpr uint32_t hasMaskU = kHasMask ? 1U : 0U;
        const float scale = td->scale;
        const uint32_t numHeads = B * N;
        const uint64_t maskBatchStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(S);
        constexpr bool pairMode = (!kSingleStep) && kPairMode;
        const uint32_t groupQ = (pairMode && td->padTensorBytes == 2U) ? 3U : 2U;
        const bool kvResident = (kSingleStep || pairMode) ? false : IsKvResident(S, Br, td->dAlignC0, td->dAlign16, isCausal, numQBlocks, numHeads, usedCores);
        const bool l2GroupCausal = (kSingleStep || !kIsCausal || kvResident || pairMode) ? false : ShouldGroupCausalHeads(isCausal, numQBlocks, numHeads, usedCores, S, D);
        constexpr bool useDirectPFp16 = pairMode && std::is_same_v<T, half> && kDirectP;

        GlobalTensor<T> mGm;
        if constexpr (kHasMask) {
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(maskAddr));
        } else {
            (void)maskAddr;
        }
        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t sSlotElems = sSlotBytes / ELEM_BYTES;
        GlobalTensor<T> sWsGm;
        GlobalTensor<T> pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));

        // Bind bank-group-separated + 48-bank-staggered UB tensors
        constexpr uint32_t S_ELEMS  = std::is_same_v<T, half> ? 17408U : 8704U;
        constexpr uint32_t M_ELEMS  = std::is_same_v<T, half> ? 16384U : 8192U;
        constexpr uint32_t OFF_S0   = std::is_same_v<T, half> ? FsUbFp16::OFF_S_UB_0    : FsUbFp32::OFF_S_UB_0;
        constexpr uint32_t OFF_S1   = std::is_same_v<T, half> ? FsUbFp16::OFF_S_UB_1    : FsUbFp32::OFF_S_UB_1;
        constexpr uint32_t OFF_M0   = std::is_same_v<T, half> ? FsUbFp16::OFF_M_UB_0    : FsUbFp32::OFF_M_UB_0;
        constexpr uint32_t OFF_M1   = std::is_same_v<T, half> ? FsUbFp16::OFF_M_UB_1    : FsUbFp32::OFF_M_UB_1;
        constexpr uint32_t OFF_T0   = std::is_same_v<T, half> ? FsUbFp16::OFF_TMP0      : FsUbFp32::OFF_TMP0;
        constexpr uint32_t OFF_T1   = std::is_same_v<T, half> ? FsUbFp16::OFF_TMP1      : FsUbFp32::OFF_TMP1;
        constexpr uint32_t OFF_BRCB    = std::is_same_v<T, half> ? FsUbFp16::OFF_BRCB_F16    : FsUbFp32::OFF_BRCB_F32;
        constexpr uint32_t OFF_BRCB_G0 = std::is_same_v<T, half> ? FsUbFp16::OFF_BRCB_F16_G0 : FsUbFp32::OFF_BRCB_F32_G0;
        constexpr uint32_t OFF_DIAG = std::is_same_v<T, half> ? FsUbFp16::OFF_DIAG_MASK : FsUbFp32::OFF_DIAG_MASK;
        constexpr uint32_t OFF_TAIL = std::is_same_v<T, half> ? FsUbFp16::OFF_TAIL_MASK : FsUbFp32::OFF_TAIL_MASK;
        constexpr uint32_t OFF_MAX  = std::is_same_v<T, half> ? FsUbFp16::OFF_ROW_MAX   : FsUbFp32::OFF_ROW_MAX;
        constexpr uint32_t OFF_SUM  = std::is_same_v<T, half> ? FsUbFp16::OFF_ROW_SUM   : FsUbFp32::OFF_ROW_SUM;
        constexpr uint32_t OFF_ONE  = std::is_same_v<T, half> ? FsUbFp16::OFF_ONES      : FsUbFp32::OFF_ONES;
        constexpr uint32_t OFF_NM   = std::is_same_v<T, half> ? FsUbFp16::OFF_NEG_MASK  : FsUbFp32::OFF_NEG_MASK;
        constexpr uint32_t OFF_NP   = std::is_same_v<T, half> ? FsUbFp16::OFF_NEG_PAD   : FsUbFp32::OFF_NEG_PAD;

        constexpr uint32_t rtOffS0  = (!kHasMask)
                                    ? (std::is_same_v<T, half> ? FsUbFp16::OFF_S_UB_0_NOMASK : FsUbFp32::OFF_S_UB_0_NOMASK)
                                    : OFF_S0;
        constexpr uint32_t rtOffS1  = (!kHasMask)
                                    ? (std::is_same_v<T, half> ? FsUbFp16::OFF_S_UB_1_NOMASK : FsUbFp32::OFF_S_UB_1_NOMASK)
                                    : OFF_S1;
        constexpr uint32_t rtSElems = (!kHasMask)
                                    ? (std::is_same_v<T, half> ? 34048U : 17024U)
                                    : S_ELEMS;

        LocalTensor<T>       sUb0(TPosition::VECCALC, rtOffS0, rtSElems);
        LocalTensor<T>       sUb1(TPosition::VECCALC, rtOffS1, rtSElems);
        LocalTensor<T>       mUb0(TPosition::VECCALC, OFF_M0, M_ELEMS);
        LocalTensor<T>       mUb1(TPosition::VECCALC, OFF_M1, M_ELEMS);
        LocalTensor<float>   tmp0(TPosition::VECCALC, OFF_T0, 4096U);
        LocalTensor<float>   tmp1(TPosition::VECCALC, OFF_T1, 4096U);
        LocalTensor<half>    tmp0H(TPosition::VECCALC, OFF_T0, 8192U);
        LocalTensor<half>    tmp1H(TPosition::VECCALC, OFF_T1, 8192U);
        LocalTensor<T>       brcbUb(TPosition::VECCALC, OFF_BRCB, std::is_same_v<T, half> ? 1024U : 512U);
        LocalTensor<T>       brcbUbG0(TPosition::VECCALC, OFF_BRCB_G0, std::is_same_v<T, half> ? 1024U : 512U);
        LocalTensor<T>       rowMax(TPosition::VECCALC, OFF_MAX, std::is_same_v<T, half> ? 128U : 64U);
        LocalTensor<float>   rowSum(TPosition::VECCALC, OFF_SUM, 64U);
        LocalTensor<half>    rowInvH(TPosition::VECCALC, FsUbFp16::OFF_ROW_INV_F16, 128U);
        LocalTensor<float>   onesUb(TPosition::VECCALC, OFF_ONE, 64U);
        LocalTensor<T>       negMaskUb(TPosition::VECCALC, OFF_NM, std::is_same_v<T, half> ? 128U : 64U);
        LocalTensor<T>       negPadUb(TPosition::VECCALC, OFF_NP, std::is_same_v<T, half> ? 128U : 64U);
        LocalTensor<uint8_t> diagMaskUb(TPosition::VECCALC, OFF_DIAG, std::is_same_v<T, half> ? 1024U : 512U);
        LocalTensor<uint8_t> tailMaskUb(TPosition::VECCALC, OFF_TAIL, std::is_same_v<T, half> ? 1024U : 512U);

        // Track double-buffer hazards across steps & strips (buf 0 -> EV0/2, buf 1 -> EV1/3, pack tmp -> EV4/5)
        bool sMte3Busy[2] = {false, false};
        bool mVBusy[2]    = {false, false};
        bool pTmpBusy[2]  = {false, false};
        const uint32_t subRowBase = subId * BrV;

        FsPairUnit curUnit{};
        uint32_t pairUnitIdx = 0U;
        uint32_t pairSub = 0U;
        bool unitLoaded = false;
        uint32_t nextLoadRound = 0U;
        uint32_t ring3Slot = 0U;
        uint32_t curSlot = 0U;
        uint32_t curFlag = 0U;
        FsStep cur{};
        bool curReady = false;
        uint32_t lastTailRem = 0U;
        uint32_t globalStrip = 0U;
        uint32_t stepIdx = 0U;

        if constexpr (!kHasMask) {
            SetMaskNorm();
            Duplicate(onesUb, 1.0f, 64U);
            if constexpr (std::is_same_v<T, half>) {
                if constexpr (kIsCausal) Duplicate(negMaskUb, static_cast<half>(NEG_MASK_VAL_H), 128U);
                Duplicate(negPadUb, static_cast<half>(NEG_PAD_VAL_H), 128U);
            } else {
                if constexpr (kIsCausal) Duplicate(negMaskUb, NEG_MASK_VAL, 64U);
                Duplicate(negPadUb, NEG_PAD_VAL, 64U);
            }
            if constexpr (kIsCausal) {
                LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
                if constexpr (std::is_same_v<T, half>) {
                    for (uint32_t r = 0U; r < 63U; ++r) {
                        dU64.SetValue(2U * r, ~((1ULL << (r + 1U)) - 1ULL));
                        dU64.SetValue(2U * r + 1U, 0ULL);
                    }
                    dU64.SetValue(126U, 0ULL);
                    dU64.SetValue(127U, 0ULL);
                } else {
                    for (uint32_t r = 0U; r < 63U; ++r) {
                        dU64.SetValue(r, ~((1ULL << (r + 1U)) - 1ULL));
                    }
                    dU64.SetValue(63U, 0ULL);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();
        }

        while (true) {
            // SINGLE step-loader call site (keeps RunAivCore well under 12 KiB I-cache with 0 stack!)
            FsStep loaded{};
            uint32_t loadedSlot = 0U;
            uint32_t loadedFlag = 0U;
            if constexpr (kSingleStep) {
                loaded = LoadStep(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                  S, Br, isCausal, hasMaskU, l2GroupCausal, kvResident);
            } else if constexpr (pairMode) {
                if ((!kDirectP) && (td->padTensorBytes == 4U)) {
                    if constexpr (!kDirectP) {
                        loaded = LoadRing3Step<kIsCausal>(nextLoadRound, coreIdx, usedCores, numQBlocks, numHeads,
                                                          S, Br, hasMaskU);
                        if (loaded.valid) {
                            loadedSlot = ring3Slot;
                            loadedFlag = ring3Slot;
                            ring3Slot = (ring3Slot == 2U) ? 0U : (ring3Slot + 1U);
                            ++nextLoadRound;
                        }
                    }
                } else if constexpr (!kHasMask && kIsCausal && !std::is_same_v<T, half>) {
                    if (td->padTensorBytes == 3U) {
                        const Wh4Plan plan = MakeWh4Plan(numHeads, usedCores, coreIdx);
                        const uint32_t fullSteps = plan.myWholeHeads * 4U;
                        if (nextLoadRound < fullSteps) {
                            const uint32_t w = nextLoadRound >> 2U;
                            const uint32_t qb = nextLoadRound & 3U;
                            const uint32_t bh = w * usedCores + coreIdx;
                            loaded = MakeFsStep(nextLoadRound, bh, qb, S, Br, 1U, 0U);
                            loadedSlot = (qb * (qb + 1U)) >> 1U;
                            loadedFlag = qb;
                            ++nextLoadRound;
                        } else {
                            const uint32_t ti = nextLoadRound - fullSteps;
                            if (ti < plan.myTailCount) {
                                if (plan.useHalfTail) {
                                    uint32_t bh = 0U, rb = 0U;
                                    GetWh4HalfTailTask(plan, coreIdx, ti, bh, rb);
                                    loaded.round = nextLoadRound;
                                    loaded.bh = bh;
                                    loaded.qb = rb;
                                    loaded.qStart = rb * 64U;
                                    loaded.curBr = 64U;
                                    loaded.curEffS = (rb + 1U) * 64U;
                                    loaded.curQkBc = (rb + 1U) * 64U;
                                    loaded.keepRes = false;
                                    loaded.valid = true;
                                    loadedSlot = ti * 4U;
                                    loadedFlag = ti;
                                } else {
                                    uint32_t bh = 0U, qb = 0U;
                                    GetWh4TailTask(plan, coreIdx, ti, bh, qb);
                                    loaded = MakeFsStep(nextLoadRound, bh, qb, S, Br, 1U, 0U);
                                    loadedSlot = (ti & 1U) * 4U;
                                    loadedFlag = ti & 1U;
                                }
                                ++nextLoadRound;
                            }
                        }
                    } else {
                        if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                            if (unitLoaded) {
                                nextLoadRound = curUnit.nextRound;
                                ++pairUnitIdx;
                            }
                            curUnit = LoadPairUnit<kIsCausal, true>(nextLoadRound, coreIdx, usedCores, totalTasks,
                                                                    numQBlocks, numHeads, S, D, Br, isCausal, hasMaskU, groupQ);
                            unitLoaded = true;
                            pairSub = 0U;
                            if (curUnit.valid) {
                                const uint32_t pBuf = pairUnitIdx & 1U;
                                const bool takeS1 = kIsCausal && (curUnit.count == 2U);
                                loaded = takeS1 ? curUnit.s1 : curUnit.s0;
                                loadedSlot = groupQ * pBuf + (takeS1 ? 1U : 0U);
                                loadedFlag = loadedSlot;
                            }
                        } else {
                            ++pairSub;
                            const uint32_t pBuf = pairUnitIdx & 1U;
                            if (pairSub == 1U) {
                                const bool takeS1 = !(kIsCausal && (curUnit.count == 2U));
                                loaded = takeS1 ? curUnit.s1 : curUnit.s0;
                                loadedSlot = groupQ * pBuf + (takeS1 ? 1U : 0U);
                            } else {
                                loaded = curUnit.s2;
                                loadedSlot = groupQ * pBuf + 2U;
                            }
                            loadedFlag = loadedSlot;
                        }
                    }
                } else if constexpr (!kHasMask && kIsCausal && std::is_same_v<T, half>) {
                    if (td->padTensorBytes == 5U) {
                        if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                            if (unitLoaded) {
                                nextLoadRound = curUnit.nextRound;
                            }
                            curUnit = LoadQuadUnit(nextLoadRound, coreIdx, usedCores, numHeads, S, Br);
                            unitLoaded = true;
                            pairSub = 0U;
                            ring3Slot = 0U;
                            if (curUnit.valid) {
                                loaded = curUnit.s0;
                                loadedSlot = 0U;
                                loadedFlag = 0U;
                                ring3Slot = CeilDivU(loaded.curQkBc, 128U);
                            }
                        } else {
                            ++pairSub;
                            loaded = GetQuadSubStep(curUnit, pairSub, S, Br);
                            loadedSlot = ring3Slot;
                            loadedFlag = (pairSub < 6U) ? pairSub : (pairSub - 6U);
                            ring3Slot += CeilDivU(loaded.curQkBc, 128U);
                        }
                    } else {
                        if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                            if (unitLoaded) {
                                nextLoadRound = curUnit.nextRound;
                                ++pairUnitIdx;
                            }
                            curUnit = LoadPairUnit<kIsCausal, true>(nextLoadRound, coreIdx, usedCores, totalTasks,
                                                                    numQBlocks, numHeads, S, D, Br, isCausal, hasMaskU, groupQ);
                            unitLoaded = true;
                            pairSub = 0U;
                            if (curUnit.valid) {
                                const uint32_t pBuf = pairUnitIdx & 1U;
                                const bool takeS1 = kIsCausal && (curUnit.count == 2U);
                                loaded = takeS1 ? curUnit.s1 : curUnit.s0;
                                loadedSlot = groupQ * pBuf + (takeS1 ? 1U : 0U);
                                loadedFlag = loadedSlot;
                            }
                        } else {
                            ++pairSub;
                            const uint32_t pBuf = pairUnitIdx & 1U;
                            if (pairSub == 1U) {
                                const bool takeS1 = !(kIsCausal && (curUnit.count == 2U));
                                loaded = takeS1 ? curUnit.s1 : curUnit.s0;
                                loadedSlot = groupQ * pBuf + (takeS1 ? 1U : 0U);
                            } else {
                                loaded = curUnit.s2;
                                loadedSlot = groupQ * pBuf + 2U;
                            }
                            loadedFlag = loadedSlot;
                        }
                    }
                } else if constexpr (!kIsCausal && !std::is_same_v<T, half>) {
                    if (td->padTensorBytes == 7U) {
                        if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                            if (unitLoaded) {
                                nextLoadRound = curUnit.nextRound;
                                ++pairUnitIdx;
                            }
                            curUnit = LoadFp32Wh4DbUnit(nextLoadRound, coreIdx, usedCores, numHeads, S, Br, hasMaskU);
                            unitLoaded = true;
                            pairSub = 0U;
                            if (curUnit.valid) {
                                const uint32_t pBuf = pairUnitIdx & 1U;
                                loaded = curUnit.s0;
                                loadedSlot = 4U * pBuf;
                                loadedFlag = loadedSlot;
                            }
                        } else {
                            ++pairSub;
                            loaded = (pairSub == 1U) ? curUnit.s1
                                   : ((pairSub == 2U) ? curUnit.s2
                                                      : MakeFsStep(curUnit.s0.round, curUnit.s0.bh, 3U, S, Br, 0U, hasMaskU));
                            loadedSlot = pairSub;
                            loadedFlag = loadedSlot;
                        }
                    } else {
                        if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                            if (unitLoaded) {
                                nextLoadRound = curUnit.nextRound;
                                ++pairUnitIdx;
                            }
                            curUnit = LoadPairUnit<kIsCausal, true>(nextLoadRound, coreIdx, usedCores, totalTasks,
                                                                    numQBlocks, numHeads, S, D, Br, isCausal, hasMaskU, groupQ);
                            unitLoaded = true;
                            pairSub = 0U;
                            if (curUnit.valid) {
                                const uint32_t pBuf = pairUnitIdx & 1U;
                                loaded = curUnit.s0;
                                loadedSlot = groupQ * pBuf;
                                loadedFlag = loadedSlot;
                            }
                        } else {
                            ++pairSub;
                            const uint32_t pBuf = pairUnitIdx & 1U;
                            loaded = (pairSub == 1U) ? curUnit.s1 : curUnit.s2;
                            loadedSlot = groupQ * pBuf + pairSub;
                            loadedFlag = loadedSlot;
                        }
                    }
                } else if constexpr (!kIsCausal && std::is_same_v<T, half>) {
                    if (td->padTensorBytes == 5U) {
                        if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                            if (unitLoaded) {
                                nextLoadRound = curUnit.nextRound;
                                ++pairUnitIdx;
                            }
                            curUnit = LoadNonCausalWh6Unit(nextLoadRound, coreIdx, usedCores, numHeads, S, Br, hasMaskU);
                            unitLoaded = true;
                            pairSub = 0U;
                            if (curUnit.valid) {
                                loaded = curUnit.s0;
                                loadedSlot = ((pairUnitIdx & 1U) == 0U) ? 0U : 6U;
                                loadedFlag = 0U;
                            }
                        } else {
                            ++pairSub;
                            loaded = GetQuadSubStep(curUnit, pairSub, S, Br, 0U, hasMaskU);
                            loadedSlot = (((pairUnitIdx & 1U) == 0U) ? 0U : 6U) + pairSub;
                            loadedFlag = pairSub;
                        }
                    } else {
                        if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                            if (unitLoaded) {
                                nextLoadRound = curUnit.nextRound;
                                ++pairUnitIdx;
                            }
                            curUnit = LoadPairUnit<kIsCausal, true>(nextLoadRound, coreIdx, usedCores, totalTasks,
                                                                    numQBlocks, numHeads, S, D, Br, isCausal, hasMaskU, groupQ);
                            unitLoaded = true;
                            pairSub = 0U;
                            if (curUnit.valid) {
                                const uint32_t pBuf = pairUnitIdx & 1U;
                                loaded = curUnit.s0;
                                loadedSlot = groupQ * pBuf;
                                loadedFlag = loadedSlot;
                            }
                        } else {
                            ++pairSub;
                            const uint32_t pBuf = pairUnitIdx & 1U;
                            loaded = (pairSub == 1U) ? curUnit.s1 : curUnit.s2;
                            loadedSlot = groupQ * pBuf + pairSub;
                            loadedFlag = loadedSlot;
                        }
                    }
                } else {
                    if (!unitLoaded || pairSub + 1U >= curUnit.count) {
                        if (unitLoaded) {
                            nextLoadRound = curUnit.nextRound;
                            ++pairUnitIdx;
                        }
                        curUnit = LoadPairUnit<kIsCausal, true>(nextLoadRound, coreIdx, usedCores, totalTasks,
                                                                numQBlocks, numHeads, S, D, Br, isCausal, hasMaskU, groupQ);
                        unitLoaded = true;
                        pairSub = 0U;
                        if (curUnit.valid) {
                            const uint32_t pBuf = pairUnitIdx & 1U;
                            const bool takeS1 = kIsCausal && (curUnit.count == 2U);
                            loaded = takeS1 ? curUnit.s1 : curUnit.s0;
                            loadedSlot = groupQ * pBuf + (takeS1 ? 1U : 0U);
                            loadedFlag = loadedSlot;
                        }
                    } else {
                        ++pairSub;
                        const uint32_t pBuf = pairUnitIdx & 1U;
                        if (pairSub == 1U) {
                            const bool takeS1 = !(kIsCausal && (curUnit.count == 2U));
                            loaded = takeS1 ? curUnit.s1 : curUnit.s0;
                            loadedSlot = groupQ * pBuf + (takeS1 ? 1U : 0U);
                        } else {
                            loaded = curUnit.s2;
                            loadedSlot = groupQ * pBuf + 2U;
                        }
                        loadedFlag = loadedSlot;
                    }
                }
            } else {
                loaded = LoadStep(nextLoadRound, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                  S, Br, isCausal, hasMaskU, l2GroupCausal, kvResident);
                if (loaded.valid) {
                    nextLoadRound = loaded.round + 1U;
                }
            }

            FsStep nxt{};
            uint32_t nxtSlot = 0U;
            uint32_t nxtFlag = 0U;
            if constexpr (kHasMask) {
                if (!curReady) {
                    if (!loaded.valid) {
                        return;
                    }
                    cur = loaded;
                    curSlot = loadedSlot;
                    curFlag = loadedFlag;
                    curReady = true;
                    // Lever 2: Hoist (step 0, strip 0) Mask DMA BEFORE vector init & CrossCoreWaitFlag(SReady)
                    uint32_t effS0 = 0U, qkBc0 = 0U;
                    bool halfM0 = false;
                    GetAivStepCols(cur, S, D, Br, isCausal, hasMaskU, subId, effS0, qkBc0, halfM0);
                    const uint32_t stripR0 = CalcStripR<true>(BrV, qkBc0);
                    IssueStripMDma<kIsCausal>(0U, 0U, stripR0, cur.qStart + subRowBase, S,
                                   effS0, qkBc0, cur.bh / N, maskBatchStride,
                                   mGm, mUb0, mUb1, mVBusy);

                    SetMaskNorm();
                    Duplicate(onesUb, 1.0f, 64U);
                    if constexpr (std::is_same_v<T, half>) {
                        if constexpr (kIsCausal) Duplicate(negMaskUb, static_cast<half>(NEG_MASK_VAL_H), 128U);
                        Duplicate(negPadUb, static_cast<half>(NEG_PAD_VAL_H), 128U);
                    } else {
                        if constexpr (kIsCausal) Duplicate(negMaskUb, NEG_MASK_VAL, 64U);
                        Duplicate(negPadUb, NEG_PAD_VAL, 64U);
                    }
                    if constexpr (kIsCausal) {
                        LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
                        if constexpr (std::is_same_v<T, half>) {
                            for (uint32_t r = 0U; r < 63U; ++r) {
                                dU64.SetValue(2U * r, ~((1ULL << (r + 1U)) - 1ULL));
                                dU64.SetValue(2U * r + 1U, 0ULL);
                            }
                            dU64.SetValue(126U, 0ULL);
                            dU64.SetValue(127U, 0ULL);
                        } else {
                            for (uint32_t r = 0U; r < 63U; ++r) {
                                dU64.SetValue(r, ~((1ULL << (r + 1U)) - 1ULL));
                            }
                            dU64.SetValue(63U, 0ULL);
                        }
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    }
                    PipeBarrier<PIPE_V>();
                    if constexpr (!kSingleStep) {
                        continue; // fetch nxt via the SAME single step-loader site!
                    }
                } else {
                    nxt = loaded;
                    nxtSlot = loadedSlot;
                    nxtFlag = loadedFlag;
                }
            } else {
                if (!loaded.valid) {
                    break;
                }
                cur = loaded;
                curSlot = loadedSlot;
                curFlag = loadedFlag;
            }

            const uint32_t slot = kSingleStep ? 0U : (pairMode ? curSlot : (stepIdx & 1U));
            const uint32_t flagSlot = kSingleStep ? 0U : (pairMode ? curFlag : (stepIdx & 1U));
            const uint32_t stepBr = (!kHasMask && kIsCausal && !std::is_same_v<T, half> &&
                                     pairMode && td->padTensorBytes == 3U && cur.curBr == 64U) ? 64U : Br;
            const uint32_t stepBrV = stepBr >> 1U;
            const uint32_t stepSubRowBase = subId * stepBrV;
            uint32_t curEffS = 0U, curQkBc = 0U;
            bool halfMDiag = false;
            GetAivStepCols(cur, S, D, stepBr, isCausal, hasMaskU, subId, curEffS, curQkBc, halfMDiag);
            const uint32_t gmQkBc = cur.curQkBc;
            const uint32_t numFull128 = curQkBc >> 7U;
            const bool hasOdd64 = ((curQkBc & 64U) != 0U);

            const uint32_t stripR = CalcStripR<kHasMask>(stepBrV, curQkBc);
            const uint32_t numStrips = stepBrV / stripR;
            const uint32_t chunkElems = stripR * 128U + (std::is_same_v<T, half> ? 128U : 64U);
            const uint32_t sSpanElems = numFull128 * chunkElems + (hasOdd64 ? (stripR * 64U) : 0U);
            const uint32_t myQBase = cur.qStart + stepSubRowBase;
            const uint64_t slotBase = kSingleStep ? 0ULL : (static_cast<uint64_t>(slot) * sSlotElems);
            const uint32_t bIdx = kHasMask ? (cur.bh / N) : 0U;

            // Update tailMaskUb only if remCols changed (sync V->S if previously used on PIPE_V!)
            const uint32_t remCols = curEffS & 63U;
            if (remCols != 0U && remCols != lastTailRem) {
                if (lastTailRem != 0U) {
                    SetFlag<HardEvent::V_S>(EVENT_ID1);
                    WaitFlag<HardEvent::V_S>(EVENT_ID1);
                }
                LocalTensor<uint64_t> tU64 = tailMaskUb.ReinterpretCast<uint64_t>();
                const uint64_t tBits = ~((1ULL << remCols) - 1ULL);
                if constexpr (std::is_same_v<T, half>) {
                    for (uint32_t r = 0U; r < 64U; ++r) {
                        tU64.SetValue(2U * r, tBits);
                        tU64.SetValue(2U * r + 1U, 0ULL);
                    }
                } else {
                    for (uint32_t r = 0U; r < 64U; ++r) {
                        tU64.SetValue(r, tBits);
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                lastTailRem = remCols;
            }

            // Wait AIC BMM1(cur, slot) once before reading strips from sWsGm[slot]
            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagSReady(flagSlot));

            // Single-inline-site DMA prefetch loop (keeps RunAivCore well under 16 KiB I-cache!)
            for (uint32_t si = 0U; si < numStrips; ++si) {
                const uint32_t buf = (globalStrip + si) & 1U;
                const TEventID sEv = (buf == 0U) ? EVENT_ID0 : EVENT_ID1;
                const TEventID mEv = (buf == 0U) ? EVENT_ID2 : EVENT_ID3;
                LocalTensor<T>& sUb = (buf == 0U) ? sUb0 : sUb1;
                LocalTensor<T>& mUb = (buf == 0U) ? mUb0 : mUb1;

                // On si==0 issue S strip 0 (& strip 1 if exists); on si>0 async prefetch S strip si+1!
                const uint32_t issueStart = (si == 0U) ? 0U : (si + 1U);
                const uint32_t issueEnd = (si + 1U < numStrips) ? (si + 2U) : (si + 1U);
#pragma clang loop unroll(disable)
                for (uint32_t ji = issueStart; ji < issueEnd; ++ji) {
                    IssueStripSDma(ji, (globalStrip + ji) & 1U, slot, numStrips, stepBr, stepSubRowBase, stripR,
                                   curQkBc, gmQkBc, halfMDiag, subId, slotBase, sWsGm, sUb0, sUb1, sMte3Busy);
                }

                // Async prefetch next Mask strip (including cross-step (nxt, 0) on final strip when !kSingleStep!)
                if constexpr (kHasMask) {
                    const bool hasNextInStep = (si + 1U < numStrips);
                    if constexpr (kSingleStep) {
                        if (hasNextInStep) {
                            IssueStripMDma<kIsCausal>(si + 1U, (globalStrip + si + 1U) & 1U, stripR, myQBase, S,
                                           curEffS, curQkBc, bIdx, maskBatchStride, mGm, mUb0, mUb1, mVBusy);
                        }
                    } else if (hasNextInStep || nxt.valid) {
                        uint32_t mEffS = curEffS, mQkBc = curQkBc;
                        if (!hasNextInStep) {
                            bool nxtHalfM = false;
                            GetAivStepCols(nxt, S, D, Br, isCausal, hasMaskU, subId, mEffS, mQkBc, nxtHalfM);
                        }
                        const uint32_t mSi = hasNextInStep ? (si + 1U) : 0U;
                        const uint32_t mBuf = (globalStrip + si + 1U) & 1U;
                        const uint32_t mStripR = hasNextInStep ? stripR : CalcStripR<true>(BrV, mQkBc);
                        const uint32_t mQBase = hasNextInStep ? myQBase : (nxt.qStart + subRowBase);
                        const uint32_t mBIdx = hasNextInStep ? bIdx : (nxt.bh / N);
                        IssueStripMDma<kIsCausal>(mSi, mBuf, mStripR, mQBase, S, mEffS, mQkBc,
                                       mBIdx, maskBatchStride, mGm, mUb0, mUb1, mVBusy);
                    }
                }

                const uint32_t stQStart = myQBase + si * stripR;

                if constexpr (std::is_same_v<T, half>) {
                    const half scaleH = static_cast<half>(scale);
                    const half negMaskH = static_cast<half>(NEG_MASK_VAL_H);
                    const half negPadH = static_cast<half>(NEG_PAD_VAL_H);

                    if constexpr (kHasMask) {
                        const uint32_t validR = (stQStart < S)
                                              ? ((S - stQStart < stripR) ? (S - stQStart) : stripR) : 0U;
                        if (validR > 0U) {
                            const uint8_t curBcBlkH = static_cast<uint8_t>(curQkBc >> 4U);
                            WaitFlag<HardEvent::MTE2_V>(mEv);
                            // mUb is already in UB -> overlap mUb causal/tail/rowMax with in-flight sUb MTE2!
                            if constexpr (kIsCausal) {
                                if (curEffS - 1U > stQStart) {
                                    for (uint32_t cOff = (stQStart & ~63U); cOff < curQkBc; cOff += 64U) {
                                        if (cOff + 63U <= stQStart) {
                                            continue;
                                        } else if (cOff >= stQStart + validR) {
                                            Duplicate(mUb[cOff], negPadH, 64U, static_cast<uint8_t>(validR), 1U, curBcBlkH);
                                        } else if (cOff <= stQStart) {
                                            const uint32_t rowBias = stQStart - cOff;
                                            const uint32_t diagRows = (64U - rowBias < validR) ? (64U - rowBias) : validR;
                                            Select(mUb[cOff], diagMaskUb[rowBias * 16U], negPadUb, mUb[cOff],
                                                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(diagRows),
                                                   {1, 1, 1, curBcBlkH, 0, curBcBlkH});
                                        } else {
                                            const uint32_t fullMaskRows = cOff - stQStart;
                                            Duplicate(mUb[cOff], negPadH, 64U, static_cast<uint8_t>(fullMaskRows), 1U, curBcBlkH);
                                            const uint32_t remRows = validR - fullMaskRows;
                                            Select(mUb[fullMaskRows * curQkBc + cOff], diagMaskUb, negPadUb,
                                                   mUb[fullMaskRows * curQkBc + cOff],
                                                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(remRows),
                                                   {1, 1, 1, curBcBlkH, 0, curBcBlkH});
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            if (curEffS < curQkBc) {
                                const uint32_t fullStrips = curEffS >> 6U;
                                if (remCols != 0U) {
                                    Select(mUb[fullStrips * 64U], tailMaskUb, negPadUb, mUb[fullStrips * 64U],
                                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(validR),
                                           {1, 1, 1, curBcBlkH, 0, curBcBlkH});
                                }
                                const uint32_t zeroStart = (fullStrips + (remCols != 0U ? 1U : 0U)) * 64U;
                                for (uint32_t cOff = zeroStart; cOff < curQkBc; cOff += 64U) {
                                    Duplicate(mUb[cOff], negPadH, 64U, static_cast<uint8_t>(validR), 1U, curBcBlkH);
                                }
                                PipeBarrier<PIPE_V>();
                            }
                            if constexpr (useDirectPFp16) {
                                if (pTmpBusy[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID4); pTmpBusy[0] = false; }
                                if (pTmpBusy[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID5); pTmpBusy[1] = false; }
                            }
                            TreeFoldMaxFp16(rowMax, mUb, tmp0H, tmp1H, validR, curQkBc, curBcBlkH);
                            PipeBarrier<PIPE_V>();
                            WholeReduceMin<half>(tmp0H, rowMax, static_cast<int32_t>(validR), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                            WholeReduceMax<half>(tmp0H[16U], rowMax, static_cast<int32_t>(validR), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                            SetFlag<HardEvent::V_S>(EVENT_ID2);

                            // Wait sUb right before first sUb vector op, overlapping Muls(sUb, scale) with V->S latency!
                            WaitFlag<HardEvent::MTE2_V>(sEv);
                            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                            Muls<half, false>(sUb, sUb, scaleH, 128U, static_cast<uint8_t>(sSpanElems >> 7U), {1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();

                            WaitFlag<HardEvent::V_S>(EVENT_ID2);
                            const float minRowM = static_cast<float>(tmp0H.GetValue(0U));
                            const float maxRowM = static_cast<float>(tmp0H.GetValue(16U));
                            if (minRowM < -16.0f || maxRowM > 16.0f) {
                                ShiftExtremeMaskFp16((buf == 0U) ? OFF_M0 : OFF_M1, validR | (curQkBc << 16U));
                            }

                            // Cross-layout Add: anti-phase chunk-major sUb += row-major mUb
                            for (uint32_t ci = 0U; ci < numFull128; ++ci) {
                                Add<half, false>(sUb[ci * chunkElems], sUb[ci * chunkElems], mUb[ci * 128U],
                                                 128U, static_cast<uint8_t>(validR), {1, 1, 1, 8, 8, curBcBlkH});
                            }
                            if (hasOdd64) {
                                Add<half, true>(sUb[numFull128 * chunkElems], sUb[numFull128 * chunkElems],
                                                mUb[numFull128 * 128U], 64U, static_cast<uint8_t>(validR),
                                                {1, 1, 1, 4, 4, curBcBlkH});
                                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                            }
                            SetFlag<HardEvent::V_MTE2>(mEv);
                            mVBusy[buf] = true;
                            PipeBarrier<PIPE_V>();
                            Maxs<half, false>(sUb, sUb, negMaskH, 128U, static_cast<uint8_t>(sSpanElems >> 7U), {1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();
                        } else {
                            WaitFlag<HardEvent::MTE2_V>(sEv);
                            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                            Muls<half, false>(sUb, sUb, scaleH, 128U, static_cast<uint8_t>(sSpanElems >> 7U), {1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        WaitFlag<HardEvent::MTE2_V>(sEv);
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        const uint32_t sReps = sSpanElems >> 7U;
                        if (sReps <= 255U) {
                            Muls<half, false>(sUb, sUb, scaleH, 128U, static_cast<uint8_t>(sReps), {1, 1, 8, 8});
                        } else {
                            Muls<half, false>(sUb, sUb, scaleH, 128U, 128U, {1, 1, 8, 8});
                            Muls<half, false>(sUb[16384U], sUb[16384U], scaleH, 128U, static_cast<uint8_t>(sReps - 128U), {1, 1, 8, 8});
                        }
                        PipeBarrier<PIPE_V>();
                    }

                    if constexpr (kIsCausal) {
                        if (curEffS - 1U > stQStart) {
                            SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                            for (uint32_t cOff = (stQStart & ~63U); cOff < curQkBc; cOff += 64U) {
                                const bool inFull = (cOff < numFull128 * 128U);
                                const uint32_t baseOff = inFull ? ((cOff >> 7U) * chunkElems + (cOff & 64U))
                                                                : (numFull128 * chunkElems);
                                const uint32_t rowCols = inFull ? 128U : 64U;
                                const uint8_t rowBlk = inFull ? 8U : 4U;
                                if (cOff + 63U <= stQStart) {
                                    continue;
                                } else if (cOff >= stQStart + stripR) {
                                    Duplicate<half, false>(sUb[baseOff], negMaskH, 64U, static_cast<uint8_t>(stripR), 1U, rowBlk);
                                } else if (cOff <= stQStart) {
                                    const uint32_t rowBias = stQStart - cOff;
                                    const uint32_t diagRows = (64U - rowBias < stripR) ? (64U - rowBias) : stripR;
                                    Select(sUb[baseOff], diagMaskUb[rowBias * 16U], negMaskUb, sUb[baseOff],
                                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(diagRows),
                                           {1, 1, 1, rowBlk, 0, rowBlk});
                                } else {
                                    const uint32_t fullMaskRows = cOff - stQStart;
                                    Duplicate<half, false>(sUb[baseOff], negMaskH, 64U, static_cast<uint8_t>(fullMaskRows), 1U, rowBlk);
                                    const uint32_t remRows = stripR - fullMaskRows;
                                    Select(sUb[baseOff + fullMaskRows * rowCols], diagMaskUb, negMaskUb,
                                           sUb[baseOff + fullMaskRows * rowCols],
                                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(remRows),
                                           {1, 1, 1, rowBlk, 0, rowBlk});
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }

                    if (curEffS < curQkBc) {
                        const uint32_t fullStrips = curEffS >> 6U;
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        if (remCols != 0U) {
                            const uint32_t cOff = fullStrips * 64U;
                            const bool inFull = (cOff < numFull128 * 128U);
                            const uint32_t baseOff = inFull ? ((cOff >> 7U) * chunkElems + (cOff & 64U))
                                                            : (numFull128 * chunkElems);
                            const uint8_t rowBlk = inFull ? 8U : 4U;
                            Select(sUb[baseOff], tailMaskUb, negPadUb, sUb[baseOff],
                                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(stripR),
                                   {1, 1, 1, rowBlk, 0, rowBlk});
                        }
                        const uint32_t zeroStart = (fullStrips + (remCols != 0U ? 1U : 0U)) * 64U;
                        for (uint32_t cOff = zeroStart; cOff < curQkBc; cOff += 64U) {
                            const bool inFull = (cOff < numFull128 * 128U);
                            const uint32_t baseOff = inFull ? ((cOff >> 7U) * chunkElems + (cOff & 64U))
                                                            : (numFull128 * chunkElems);
                            const uint8_t rowBlk = inFull ? 8U : 4U;
                            Duplicate<half, false>(sUb[baseOff], negPadH, 64U, static_cast<uint8_t>(stripR), 1U, rowBlk);
                        }
                        PipeBarrier<PIPE_V>();
                    }

                    if constexpr (useDirectPFp16) {
                        if (pTmpBusy[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID4); pTmpBusy[0] = false; }
                        if (pTmpBusy[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID5); pTmpBusy[1] = false; }
                    }
                    TreeFoldMaxFp16Chunk(rowMax, sUb, tmp0H, tmp1H, stripR, stripR, curQkBc, chunkElems);
                    PipeBarrier<PIPE_V>();
                    // Zero-loop 100% anti-phase vbrcb (dstBlkStride=8 -> +256B/row matches sUb 1-row G0/G8 flip -> 0% bg cflt!)
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(rowMax.GetPhyAddr()),
                          8U, 64U, static_cast<uint8_t>(stripR >> 3U));
                    if (curQkBc >= 192U) {
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMax.GetPhyAddr()),
                              8U, 64U, static_cast<uint8_t>(stripR >> 3U));
                    }
                    PipeBarrier<PIPE_V>();

                    for (uint32_t ci = 0U; ci < numFull128; ++ci) {
                        LocalTensor<half>& bSrc = ((ci & 1U) == 0U) ? tmp1H : tmp0H;
                        Sub<half, false>(sUb[ci * chunkElems], sUb[ci * chunkElems], bSrc,
                                         128U, static_cast<uint8_t>(stripR), {1, 1, 0, 8, 8, 8});
                    }
                    if (hasOdd64) {
                        LocalTensor<half>& bSrc = ((numFull128 & 1U) == 0U) ? tmp1H : tmp0H;
                        Sub<half, true>(sUb[numFull128 * chunkElems], sUb[numFull128 * chunkElems], bSrc,
                                        64U, static_cast<uint8_t>(stripR), {1, 1, 0, 4, 4, 8});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    }
                    PipeBarrier<PIPE_V>();

                    {
                        const uint32_t sReps = sSpanElems >> 7U;
                        if constexpr (kHasMask) {
                            Exp<half, false>(sUb, sUb, 128U, static_cast<uint8_t>(sReps), {1, 1, 8, 8});
                        } else if (sReps <= 255U) {
                            Exp<half, false>(sUb, sUb, 128U, static_cast<uint8_t>(sReps), {1, 1, 8, 8});
                        } else {
                            Exp<half, false>(sUb, sUb, 128U, 128U, {1, 1, 8, 8});
                            Exp<half, false>(sUb[16384U], sUb[16384U], 128U, static_cast<uint8_t>(sReps - 128U), {1, 1, 8, 8});
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    TreeFoldSumFp16Fast(rowSum, sUb, tmp0, tmp1, tmp0H, tmp1H, stripR, curQkBc, chunkElems);
                    PipeBarrier<PIPE_V>();
                    if constexpr (kHasMask) {
                        Maxs<float, false>(rowSum, rowSum, 1.0e-30f, 64U, 1U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                    }
                    Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
                    PipeBarrier<PIPE_V>();

                    if constexpr (useDirectPFp16) {
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbUb.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()),
                              1U, 8U, static_cast<uint8_t>(stripR >> 3U));
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brcbUbG0.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()),
                              1U, 8U, static_cast<uint8_t>(stripR >> 3U));
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        PipeBarrier<PIPE_V>();

                        // Phase 3A: Zero-bank-conflict Mul -> zZ 16x16 fractal packing:
                        // 4x 4-rep even/odd x lo8/hi8 anti-phase bands ({17,1,0,2,16,2}) -> 0% bg-cflt & 0% rw-bk!
                        const uint32_t stripRowOff = subRowBase + si * stripR;
                        const uint32_t mBlks = stripR >> 4U;
                        uint32_t packSlot = 1U; // start on tmp1H (group 8) anti-phase w/ ci=0 sUb (group 0)!
                        for (uint32_t ci = 0U; ci < numFull128; ++ci) {
                            LocalTensor<T>& bEven = ((ci & 1U) == 0U) ? brcbUb : brcbUbG0;
                            LocalTensor<T>& bOdd  = ((ci & 1U) == 0U) ? brcbUbG0 : brcbUb;
                            for (uint32_t mbBase = 0U; mbBase < mBlks; mbBase += 2U) {
                                const uint32_t curMb = (mBlks - mbBase < 2U) ? (mBlks - mbBase) : 2U;
                                const uint32_t pb = packSlot & 1U;
                                const TEventID pEv = (pb == 0U) ? EVENT_ID4 : EVENT_ID5;
                                LocalTensor<half>& pDst = (pb == 0U) ? tmp0H : tmp1H;
                                if (pTmpBusy[pb]) { WaitFlag<HardEvent::MTE3_V>(pEv); pTmpBusy[pb] = false; }
                                for (uint32_t m = 0U; m < curMb; ++m) {
                                    const uint32_t mb = mbBase + m;
                                    const uint32_t dB = m * 2176U;
                                    const uint32_t sB = ci * chunkElems + mb * 2048U;
                                    const uint32_t bB = mb * 256U;
                                    Mul<half, false>(pDst[dB],         sUb[sB],         bEven[bB],        128U, 4U, {17, 1, 0, 2, 16, 2});
                                    Mul<half, false>(pDst[dB + 16U],   sUb[sB + 128U],  bOdd[bB + 16U],   128U, 4U, {17, 1, 0, 2, 16, 2});
                                    Mul<half, false>(pDst[dB + 128U],  sUb[sB + 1024U], bOdd[bB + 128U],  128U, 4U, {17, 1, 0, 2, 16, 2});
                                    Mul<half, false>(pDst[dB + 144U],  sUb[sB + 1152U], bEven[bB + 144U], 128U, 4U, {17, 1, 0, 2, 16, 2});
                                }
                                SetFlag<HardEvent::V_MTE3>(pEv);
                                WaitFlag<HardEvent::V_MTE3>(pEv);
                                DataCopyParams cpZ{static_cast<uint16_t>(8U * curMb), 16U, 1U, 0U};
                                DataCopy(pWsGm[slotBase + static_cast<uint64_t>(ci) * Br * 128U +
                                               static_cast<uint64_t>(stripRowOff + mbBase * 16U) * 128U], pDst, cpZ);
                                SetFlag<HardEvent::MTE3_V>(pEv);
                                pTmpBusy[pb] = true;
                                ++packSlot;
                            }
                        }
                        if (hasOdd64) {
                            LocalTensor<T>& bSrc = ((numFull128 & 1U) == 0U) ? brcbUb : brcbUbG0;
                            for (uint32_t mbBase = 0U; mbBase < mBlks; mbBase += 2U) {
                                const uint32_t curMb = (mBlks - mbBase < 2U) ? (mBlks - mbBase) : 2U;
                                const uint32_t pb = packSlot & 1U;
                                const TEventID pEv = (pb == 0U) ? EVENT_ID4 : EVENT_ID5;
                                LocalTensor<half>& pDst = (pb == 0U) ? tmp0H : tmp1H;
                                if (pTmpBusy[pb]) { WaitFlag<HardEvent::MTE3_V>(pEv); pTmpBusy[pb] = false; }
                                for (uint32_t m = 0U; m < curMb; ++m) {
                                    const uint32_t mb = mbBase + m;
                                    Mul<half, true>(pDst[m * 1088U], sUb[numFull128 * chunkElems + mb * 1024U], bSrc[mb * 256U],
                                                    64U, 16U, {17, 1, 0, 1, 4, 1});
                                }
                                SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                                SetFlag<HardEvent::V_MTE3>(pEv);
                                WaitFlag<HardEvent::V_MTE3>(pEv);
                                DataCopyParams cpZ{static_cast<uint16_t>(4U * curMb), 16U, 1U, 0U};
                                DataCopy(pWsGm[slotBase + static_cast<uint64_t>(numFull128 * 128U) * Br +
                                               static_cast<uint64_t>(stripRowOff + mbBase * 16U) * 64U], pDst, cpZ);
                                SetFlag<HardEvent::MTE3_V>(pEv);
                                pTmpBusy[pb] = true;
                                ++packSlot;
                            }
                        }
                        // Last chunk's V_MTE3 already ensured all PIPE_V reads of sUb completed -> release sUb for MTE2!
                        SetFlag<HardEvent::MTE3_MTE2>(sEv);
                        sMte3Busy[buf] = true;
                        continue;
                    } else {
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()),
                              8U, 64U, static_cast<uint8_t>(stripR >> 3U));
                        if (curQkBc >= 192U) {
                            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()),
                                  8U, 64U, static_cast<uint8_t>(stripR >> 3U));
                        }
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        PipeBarrier<PIPE_V>();

                        for (uint32_t ci = 0U; ci < numFull128; ++ci) {
                            LocalTensor<half>& bSrc = ((ci & 1U) == 0U) ? tmp1H : tmp0H;
                            Mul<half, false>(sUb[ci * chunkElems], sUb[ci * chunkElems], bSrc,
                                             128U, static_cast<uint8_t>(stripR), {1, 1, 0, 8, 8, 8});
                        }
                        if (hasOdd64) {
                            LocalTensor<half>& bSrc = ((numFull128 & 1U) == 0U) ? tmp1H : tmp0H;
                            Mul<half, true>(sUb[numFull128 * chunkElems], sUb[numFull128 * chunkElems], bSrc,
                                            64U, static_cast<uint8_t>(stripR), {1, 1, 0, 4, 4, 8});
                            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        }
                    }
                } else {
                    const uint8_t curBcBlk = static_cast<uint8_t>(curQkBc >> 3U);
                    const uint32_t sReps = sSpanElems >> 6U;
                    WaitFlag<HardEvent::MTE2_V>(sEv);
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    if (kHasMask || sReps <= 255U) {
                        Muls<float, false>(sUb, sUb, scale, 64U, static_cast<uint8_t>(sReps), {1, 1, 8, 8});
                    } else {
                        Muls<float, false>(sUb, sUb, scale, 64U, 128U, {1, 1, 8, 8});
                        Muls<float, false>(sUb[8192U], sUb[8192U], scale, 64U, static_cast<uint8_t>(sReps - 128U), {1, 1, 8, 8});
                    }
                    PipeBarrier<PIPE_V>();

                    if constexpr (kHasMask) {
                        const uint32_t validR = (stQStart < S) ? ((S - stQStart < stripR) ? (S - stQStart) : stripR) : 0U;
                        if (validR > 0U) {
                            WaitFlag<HardEvent::MTE2_V>(mEv);
                            // Cross-layout Add: 128-col chunk-major sUb += row-major mUb
                            for (uint32_t ci = 0U; ci < numFull128; ++ci) {
                                const uint32_t sBase = ci * chunkElems;
                                const uint32_t mBase = ci * 128U;
                                Add<float, false>(sUb[sBase],       sUb[sBase],       mUb[mBase],       64U,
                                                  static_cast<uint8_t>(validR), {1, 1, 1, 16, 16, curBcBlk});
                                Add<float, false>(sUb[sBase + 64U], sUb[sBase + 64U], mUb[mBase + 64U], 64U,
                                                  static_cast<uint8_t>(validR), {1, 1, 1, 16, 16, curBcBlk});
                            }
                            if (hasOdd64) {
                                Add<float, false>(sUb[numFull128 * chunkElems], sUb[numFull128 * chunkElems],
                                                  mUb[numFull128 * 128U], 64U,
                                                  static_cast<uint8_t>(validR), {1, 1, 1, 8, 8, curBcBlk});
                            }
                            SetFlag<HardEvent::V_MTE2>(mEv);
                            mVBusy[buf] = true;
                            PipeBarrier<PIPE_V>();
                            Maxs<float, false>(sUb, sUb, NEG_MASK_VAL, 64U, static_cast<uint8_t>(sReps), {1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();
                        }
                    }

                    bool maskDirty = false;
                    if constexpr (kIsCausal) {
                        if (curEffS - 1U > stQStart) {
                            for (uint32_t cOff = (stQStart & ~63U); cOff < curQkBc; cOff += 64U) {
                                const bool inFull = (cOff < numFull128 * 128U);
                                const uint32_t baseOff = inFull ? ((cOff >> 7U) * chunkElems + (cOff & 64U))
                                                                : (numFull128 * chunkElems);
                                const uint32_t rowCols = inFull ? 128U : 64U;
                                const uint8_t rowBlk = inFull ? 16U : 8U;
                                if (cOff + 63U <= stQStart) {
                                    continue;
                                } else if (cOff >= stQStart + stripR) {
                                    Duplicate(sUb[baseOff], NEG_MASK_VAL, 64U, static_cast<uint8_t>(stripR), 1U, rowBlk);
                                } else if (cOff <= stQStart) {
                                    const uint32_t rowBias = stQStart - cOff;
                                    const uint32_t diagRows = (64U - rowBias < stripR) ? (64U - rowBias) : stripR;
                                    Select(sUb[baseOff], diagMaskUb[rowBias * 8U], negMaskUb, sUb[baseOff],
                                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(diagRows),
                                           {1, 1, 1, rowBlk, 0, rowBlk});
                                } else {
                                    const uint32_t fullMaskRows = cOff - stQStart;
                                    Duplicate(sUb[baseOff], NEG_MASK_VAL, 64U, static_cast<uint8_t>(fullMaskRows), 1U, rowBlk);
                                    const uint32_t remRows = stripR - fullMaskRows;
                                    Select(sUb[baseOff + fullMaskRows * rowCols], diagMaskUb, negMaskUb,
                                           sUb[baseOff + fullMaskRows * rowCols],
                                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(remRows),
                                           {1, 1, 1, rowBlk, 0, rowBlk});
                                }
                            }
                            PipeBarrier<PIPE_V>();
                            maskDirty = true;
                        }
                    }

                    if (curEffS < curQkBc) {
                        const uint32_t fullStrips = curEffS >> 6U;
                        if (remCols != 0U) {
                            const uint32_t cOff = fullStrips * 64U;
                            const bool inFull = (cOff < numFull128 * 128U);
                            const uint32_t baseOff = inFull ? ((cOff >> 7U) * chunkElems + (cOff & 64U))
                                                            : (numFull128 * chunkElems);
                            const uint8_t rowBlk = inFull ? 16U : 8U;
                            Select(sUb[baseOff], tailMaskUb, negPadUb, sUb[baseOff],
                                   SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, static_cast<uint8_t>(stripR),
                                   {1, 1, 1, rowBlk, 0, rowBlk});
                        }
                        const uint32_t zeroStart = (fullStrips + (remCols != 0U ? 1U : 0U)) * 64U;
                        for (uint32_t cOff = zeroStart; cOff < curQkBc; cOff += 64U) {
                            const bool inFull = (cOff < numFull128 * 128U);
                            const uint32_t baseOff = inFull ? ((cOff >> 7U) * chunkElems + (cOff & 64U))
                                                            : (numFull128 * chunkElems);
                            const uint8_t rowBlk = inFull ? 16U : 8U;
                            Duplicate(sUb[baseOff], NEG_PAD_VAL, 64U, static_cast<uint8_t>(stripR), 1U, rowBlk);
                        }
                        PipeBarrier<PIPE_V>();
                        maskDirty = true;
                    }
                    if (maskDirty) {
                        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    }

                    TreeFoldMaxFp32Chunk(rowMax, sUb, tmp0, tmp1, stripR, curQkBc, chunkElems);
                    PipeBarrier<PIPE_V>();
                    const bool useDualBrcbF32 = (curQkBc >= 128U) || (stripR > 8U);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()),
                          1U, 8U, static_cast<uint8_t>(stripR >> 3U));
                    if (useDualBrcbF32) {
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUbG0.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()),
                              1U, 8U, static_cast<uint8_t>(stripR >> 3U));
                    }
                    PipeBarrier<PIPE_V>();

                    // Single-shot (rStep=stripR) for curQkBc<=128 (#06: 0 loop overhead!);
                    // 8-row anti-phase (rStep=8) for wider strips (>128 cols -> 0% bank-group cflt!)
                    {
                        const uint32_t rStep = (curQkBc <= 128U) ? stripR : 8U;
#pragma clang loop unroll(disable)
                        for (uint32_t r = 0U; r < stripR; r += rStep) {
                            const uint8_t bandR = static_cast<uint8_t>((stripR - r < rStep) ? (stripR - r) : rStep);
                            const uint32_t rParity = r >> 3U;
                            for (uint32_t ci = 0U; ci < numFull128; ++ci) {
                                const uint32_t flip = (ci ^ rParity) & 1U;
                                LocalTensor<T>& b0 = (flip == 0U) ? brcbUb : brcbUbG0;
                                LocalTensor<T>& b1 = (flip == 0U) ? brcbUbG0 : brcbUb;
                                const uint32_t sBase = ci * chunkElems + r * 128U;
                                Sub<float, false>(sUb[sBase],       sUb[sBase],       b0[r * 8U], 64U, bandR, {1, 1, 0, 16, 16, 1});
                                Sub<float, false>(sUb[sBase + 64U], sUb[sBase + 64U], b1[r * 8U], 64U, bandR, {1, 1, 0, 16, 16, 1});
                            }
                            if (hasOdd64) {
                                const uint32_t flip = (numFull128 ^ rParity) & 1U;
                                LocalTensor<T>& b0 = (flip == 0U) ? brcbUb : brcbUbG0;
                                const uint32_t sBase = numFull128 * chunkElems + r * 64U;
                                Sub<float, false>(sUb[sBase], sUb[sBase], b0[r * 8U], 64U, bandR, {1, 1, 0, 8, 8, 1});
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    if (kHasMask || sReps <= 255U) {
                        Exp<float, false>(sUb, sUb, 64U, static_cast<uint8_t>(sReps), {1, 1, 8, 8});
                    } else {
                        Exp<float, false>(sUb, sUb, 64U, 128U, {1, 1, 8, 8});
                        Exp<float, false>(sUb[8192U], sUb[8192U], 64U, static_cast<uint8_t>(sReps - 128U), {1, 1, 8, 8});
                    }
                    PipeBarrier<PIPE_V>();

                    TreeFoldSumFp32Chunk(rowSum, sUb, tmp0, tmp1, stripR, curQkBc, chunkElems);
                    PipeBarrier<PIPE_V>();
                    if constexpr (kHasMask) {
                        Maxs<float, false>(rowSum, rowSum, 1.0e-30f, 64U, 1U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                    }
                    Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();

                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()),
                          1U, 8U, static_cast<uint8_t>(stripR >> 3U));
                    if (useDualBrcbF32) {
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUbG0.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()),
                              1U, 8U, static_cast<uint8_t>(stripR >> 3U));
                    }
                    PipeBarrier<PIPE_V>();

                    {
                        const uint32_t rStep = (curQkBc <= 128U) ? stripR : 8U;
#pragma clang loop unroll(disable)
                        for (uint32_t r = 0U; r < stripR; r += rStep) {
                            const uint8_t bandR = static_cast<uint8_t>((stripR - r < rStep) ? (stripR - r) : rStep);
                            const uint32_t rParity = r >> 3U;
                            for (uint32_t ci = 0U; ci < numFull128; ++ci) {
                                const uint32_t flip = (ci ^ rParity) & 1U;
                                LocalTensor<T>& b0 = (flip == 0U) ? brcbUb : brcbUbG0;
                                LocalTensor<T>& b1 = (flip == 0U) ? brcbUbG0 : brcbUb;
                                const uint32_t sBase = ci * chunkElems + r * 128U;
                                Mul<float, false>(sUb[sBase],       sUb[sBase],       b0[r * 8U], 64U, bandR, {1, 1, 0, 16, 16, 1});
                                Mul<float, false>(sUb[sBase + 64U], sUb[sBase + 64U], b1[r * 8U], 64U, bandR, {1, 1, 0, 16, 16, 1});
                            }
                            if (hasOdd64) {
                                const uint32_t flip = (numFull128 ^ rParity) & 1U;
                                LocalTensor<T>& b0 = (flip == 0U) ? brcbUb : brcbUbG0;
                                const uint32_t sBase = numFull128 * chunkElems + r * 64U;
                                Mul<float, false>(sUb[sBase], sUb[sBase], b0[r * 8U], 64U, bandR, {1, 1, 0, 8, 8, 1});
                            }
                        }
                    }
                }

                // Direct MTE3 write (unified 128-col chunk-major w/ srcStride=8 skipping +256B bank skew!)
                if constexpr (!useDirectPFp16) {
                    SetFlag<HardEvent::V_MTE3>(sEv);
                    WaitFlag<HardEvent::V_MTE3>(sEv);
                    const uint32_t stripRowOff = stepSubRowBase + si * stripR;
                    if (!std::is_same_v<T, half> && halfMDiag && subId == 1U) {
                        const uint32_t pre128 = numFull128 - 1U;
                        if (pre128 > 0U) {
                            DataCopyParams cpPre{
                                static_cast<uint16_t>(pre128),
                                static_cast<uint16_t>((stripR * 128U * 4U) >> 5U),
                                8U,
                                static_cast<uint16_t>(((128U - stripR) * 128U * 4U) >> 5U)};
                            DataCopy(pWsGm[slotBase + static_cast<uint64_t>(stripRowOff) * 128U], sUb, cpPre);
                        }
                        const uint64_t diagBase = slotBase + static_cast<uint64_t>(pre128 * 128U) * 128U;
                        const DataCopyParams cpDiagOut{static_cast<uint16_t>(stripR), 8U, 8U, 0U};
                        DataCopy(pWsGm[diagBase + static_cast<uint64_t>(stripRowOff) * 64U], sUb[pre128 * chunkElems], cpDiagOut);
                        DataCopy(pWsGm[diagBase + 128ULL * 64ULL + static_cast<uint64_t>(stripRowOff - 64U) * 64U],
                                 sUb[pre128 * chunkElems + 64U], cpDiagOut);
                    } else {
                        if (numFull128 > 0U) {
                            DataCopyParams cpFull{
                                static_cast<uint16_t>(numFull128),
                                static_cast<uint16_t>((stripR * 128U * ELEM_BYTES) >> 5U),
                                8U,
                                static_cast<uint16_t>(((stepBr - stripR) * 128U * ELEM_BYTES) >> 5U)};
                            DataCopy(pWsGm[slotBase + static_cast<uint64_t>(stripRowOff) * 128U], sUb, cpFull);
                        }
                        if (hasOdd64) {
                            const uint64_t oddGmOff = slotBase +
                                                      static_cast<uint64_t>(numFull128 * 128U) * stepBr +
                                                      static_cast<uint64_t>(stripRowOff) * 64U;
                            DataCopy(pWsGm[oddGmOff], sUb[numFull128 * chunkElems], stripR * 64U);
                        }
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(sEv);
                    sMte3Busy[buf] = true;
                }
            }

            PipeBarrier<PIPE_MTE3>();
            CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FsFlagPReady(flagSlot));

            if constexpr (kSingleStep) {
                stepIdx = 1U;
                break;
            } else {
                globalStrip += numStrips;
                ++stepIdx;
                if constexpr (kHasMask) {
                    if (!nxt.valid) {
                        break;
                    }
                    cur = nxt;
                    curSlot = nxtSlot;
                    curFlag = nxtFlag;
                }
            }
        }

        // Drain outstanding local pipe flags cleanly
        if constexpr (useDirectPFp16) {
            if (pTmpBusy[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            if (pTmpBusy[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        if (sMte3Busy[0]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (sMte3Busy[1]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if constexpr (kHasMask) {
            if (mVBusy[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            if (mVBusy[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    // ========================================================================
    // Lean <2.8 KiB Dual-L0C Disjoint-L1 Multi-Head Micro-Engine (FP32 Non-Causal Masked, S in {64,128}, D<=64: #06!)
    // - Whole-head bh = step * usedCores + coreIdx (max 2 steps/core on #06, 0 udiv, 0 extra CrossCore round-trips!)
    // - Disjoint 320 KiB L1 (Q0/Q1, K0/K1, V0/V1, P0/P1) + alternating l0c0/l0c1 + constant FMATRIX_LEFT/RIGHT = S
    // - Bank-group anti-phase UB layout in AIV (aiv_vec_bankgroup_cflt_ratio = 0.000!)
    // ========================================================================
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicSmallMultiFp32(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (!std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            const uint32_t totalHeads = td->totalTasks;
            if (coreIdx >= usedCores || coreIdx >= totalHeads) {
                return;
            }
            SetHF32Mode(false);
            SetHF32TransMode(false);

            const uint32_t S = td->S; // 64 or 128
            const uint32_t D = td->D; // <= 64, multiple of 16
            const uint32_t kC0 = D >> 3U;
            const uint32_t nFraS = S >> 4U;
            const uint32_t numVSteps = S >> 6U; // 1 or 2
            const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            const uint32_t sSlotElems = td->sSlotBytes >> 2U;

            GlobalTensor<float> qGm, kGm, vGm, oGm, wsGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vAddr));
            oGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outAddr));
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + wsBase));

            // 100% disjoint 320 KiB L1 map (<= 512 KiB)
            LocalTensor<float> l1Q0(TPosition::A1,      0U,  8192U);
            LocalTensor<float> l1Q1(TPosition::A1,  32768U,  8192U);
            LocalTensor<float> l1K0(TPosition::B1,  65536U,  8192U);
            LocalTensor<float> l1K1(TPosition::B1,  98304U,  8192U);
            LocalTensor<float> l1V0(TPosition::B1, 131072U,  8192U);
            LocalTensor<float> l1V1(TPosition::B1, 163840U,  8192U);
            LocalTensor<float> l1P0(TPosition::A1, 196608U, 16384U);
            LocalTensor<float> l1P1(TPosition::A1, 262144U, 16384U);

            LocalTensor<float> l0a0(TPosition::A2,     0U,  8192U);
            LocalTensor<float> l0a1(TPosition::A2, 32768U,  8192U);
            LocalTensor<float> l0b0(TPosition::B2,     0U,  8192U);
            LocalTensor<float> l0b1(TPosition::B2, 32768U,  8192U);
            LocalTensor<float> l0c0(TPosition::CO1,    0U, 16384U);
            LocalTensor<float> l0c1(TPosition::CO1,65536U, 16384U);

            // Upfront preload Head 0 Q/K/V (+ Head 1 Q/K/V if present) overlapped with SetFmatrix!
            const uint64_t h0Off = static_cast<uint64_t>(coreIdx) * headStride;
            LoadNd2Nz(l1Q0, qGm, h0Off, S, D, D, S);
            LoadNd2Nz(l1K0, kGm, h0Off, S, D, D, S);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); // Q0 + K0 ready
            LoadNd2Nz(l1V0, vGm, h0Off, S, D, D, S);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2); // V0 ready

            bool qkPref[2] = {true, false};
            bool vPref[2] = {true, false};
            const uint32_t h1 = coreIdx + usedCores;
            if (h1 < totalHeads) {
                const uint64_t h1Off = static_cast<uint64_t>(h1) * headStride;
                LoadNd2Nz(l1Q1, qGm, h1Off, S, D, D, S);
                LoadNd2Nz(l1K1, kGm, h1Off, S, D, D, S);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); // Q1 + K1 ready
                LoadNd2Nz(l1V1, vGm, h1Off, S, D, D, S);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3); // V1 ready
                qkPref[1] = true;
                vPref[1] = true;
            }

            uint8_t padList[4] = {0, 0, 0, 0};
            SetFmatrix(1U, static_cast<uint16_t>(S), padList, FmatrixMode::FMATRIX_LEFT);
            SetFmatrix(1U, static_cast<uint16_t>(S), padList, FmatrixMode::FMATRIX_RIGHT);

            bool l0aBusy[2] = {false, false};
            bool l0bBusy[2] = {false, false};
            bool l1QKBusy[2] = {false, false};
            bool l1VBusy[2] = {false, false};
            bool l1PBusy[2] = {false, false};

            uint32_t cBuf = 0U;
            uint32_t step = 0U;
            uint32_t curBh = coreIdx;
            uint32_t prevBh = 0U;
            const LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFraS), 1U, 0U, 0U, false, 0U);

#pragma clang loop unroll(disable)
            while (true) {
                const bool hasCur = (curBh < totalHeads);
                const uint32_t curSlot = step & 1U;
                const uint32_t prevSlot = curSlot ^ 1U;
                const uint32_t nxtBh = curBh + usedCores;

                if (hasCur) {
                    const TEventID qkEv = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const TEventID vEv = (curSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                    LocalTensor<float>& l1Q = (curSlot == 0U) ? l1Q0 : l1Q1;
                    LocalTensor<float>& l1K = (curSlot == 0U) ? l1K0 : l1K1;
                    LocalTensor<float>& l1V = (curSlot == 0U) ? l1V0 : l1V1;
                    const uint64_t headOff = static_cast<uint64_t>(curBh) * headStride;

                    if (!qkPref[curSlot]) {
                        if (l1QKBusy[curSlot]) { WaitFlag<HardEvent::MTE1_MTE2>(qkEv); l1QKBusy[curSlot] = false; }
                        LoadNd2Nz(l1Q, qGm, headOff, S, D, D, S);
                        LoadNd2Nz(l1K, kGm, headOff, S, D, D, S);
                        SetFlag<HardEvent::MTE2_MTE1>(qkEv);
                    }
                    qkPref[curSlot] = false;

                    if (!vPref[curSlot]) {
                        if (l1VBusy[curSlot]) { WaitFlag<HardEvent::MTE1_MTE2>(vEv); l1VBusy[curSlot] = false; }
                        LoadNd2Nz(l1V, vGm, headOff, S, D, D, S);
                        SetFlag<HardEvent::MTE2_MTE1>(vEv);
                    }
                    vPref[curSlot] = false;

                    WaitFlag<HardEvent::MTE2_MTE1>(qkEv);

                    const uint32_t ab = curSlot;
                    const TEventID aEv = (ab == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const TEventID bEv = (ab == 0U) ? EVENT_ID5 : EVENT_ID6;
                    if (l0aBusy[ab]) { WaitFlag<HardEvent::M_MTE1>(aEv); l0aBusy[ab] = false; }
                    if (l0bBusy[ab]) { WaitFlag<HardEvent::M_MTE1>(bEv); l0bBusy[ab] = false; }

                    LoadData3DParamsV2Pro ldQ;
                    ldQ.channelSize = static_cast<uint16_t>(D);
                    ldQ.extConfig = (static_cast<uint64_t>(S) << 16U) | static_cast<uint64_t>(D);
                    ldQ.fMatrixCtrl = false;
                    LoadData<float>((ab == 0U) ? l0a0 : l0a1, l1Q, ldQ);
                    LoadData((ab == 0U) ? l0b0 : l0b1, l1K, ldK);
                    SetFlag<HardEvent::MTE1_MTE2>(qkEv);
                    l1QKBusy[curSlot] = true;

                    SetFlag<HardEvent::MTE1_M>(aEv);
                    WaitFlag<HardEvent::MTE1_M>(aEv);

                    LocalTensor<float>& l0cCur = (cBuf == 0U) ? l0c0 : l0c1;
                    MmadParams mp1{};
                    mp1.m = static_cast<uint16_t>(S);
                    mp1.n = static_cast<uint16_t>(S);
                    mp1.k = static_cast<uint16_t>(D);
                    mp1.cmatrixInitVal = true;
                    mp1.unitFlag = 3U;
                    Mmad(l0cCur, (ab == 0U) ? l0a0 : l0a1, (ab == 0U) ? l0b0 : l0b1, mp1);
                    SetFlag<HardEvent::M_MTE1>(aEv);
                    SetFlag<HardEvent::M_MTE1>(bEv);
                    l0aBusy[ab] = true;
                    l0bBusy[ab] = true;

                    DataCopyCO12DstParams fpS{};
                    fpS.nz2ndEn = true;
                    fpS.nSize = static_cast<uint16_t>(S);
                    fpS.mSize = static_cast<uint16_t>(S);
                    fpS.srcStride = static_cast<uint16_t>(S);
                    fpS.dstStride = S;
                    fpS.quantPre = QuantMode_t::NoQuant;
                    fpS.unitFlag = 3U;
                    DataCopy<float, float>(wsGm[static_cast<uint64_t>(curSlot) * sSlotElems], l0cCur, fpS);
                    PipeBarrier<PIPE_FIX>();
                    CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(curSlot));
                    cBuf ^= 1U;

                    if (nxtBh < totalHeads && !qkPref[prevSlot]) {
                        const TEventID nqkEv = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                        if (l1QKBusy[prevSlot]) { WaitFlag<HardEvent::MTE1_MTE2>(nqkEv); l1QKBusy[prevSlot] = false; }
                        const uint64_t nOff = static_cast<uint64_t>(nxtBh) * headStride;
                        LoadNd2Nz((prevSlot == 0U) ? l1Q0 : l1Q1, qGm, nOff, S, D, D, S);
                        LoadNd2Nz((prevSlot == 0U) ? l1K0 : l1K1, kGm, nOff, S, D, D, S);
                        SetFlag<HardEvent::MTE2_MTE1>(nqkEv);
                        qkPref[prevSlot] = true;
                    }
                }

                if (step > 0U) {
                    const TEventID vEv = (prevSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                    const TEventID pEv = (prevSlot == 0U) ? EVENT_ID4 : EVENT_ID5;
                    LocalTensor<float>& l1V = (prevSlot == 0U) ? l1V0 : l1V1;
                    LocalTensor<float>& l1P = (prevSlot == 0U) ? l1P0 : l1P1;

                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(prevSlot));
                    if (l1PBusy[prevSlot]) { WaitFlag<HardEvent::MTE1_MTE2>(pEv); l1PBusy[prevSlot] = false; }
                    LoadNd2Nz(l1P, wsGm, static_cast<uint64_t>(prevSlot) * sSlotElems, S, S, S, S);
                    SetFlag<HardEvent::MTE2_MTE1>(pEv);

                    WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                    WaitFlag<HardEvent::MTE2_MTE1>(pEv);

                    LocalTensor<float>& l0cCur = (cBuf == 0U) ? l0c0 : l0c1;
                    for (uint32_t si = 0U; si < numVSteps; ++si) {
                        const uint32_t kOff = si << 6U;
                        const bool isLast = (si + 1U == numVSteps);
                        const TEventID aEv = (si == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const TEventID bEv = (si == 0U) ? EVENT_ID5 : EVENT_ID6;
                        if (l0aBusy[si]) { WaitFlag<HardEvent::M_MTE1>(aEv); l0aBusy[si] = false; }
                        if (l0bBusy[si]) { WaitFlag<HardEvent::M_MTE1>(bEv); l0bBusy[si] = false; }

                        LoadData3DParamsV2Pro ldP;
                        ldP.channelSize = static_cast<uint16_t>(S);
                        ldP.extConfig = (static_cast<uint64_t>(kOff) << 32U) |
                                        (static_cast<uint64_t>(S) << 16U) | 64ULL;
                        ldP.fMatrixCtrl = false;
                        LoadData<float>((si == 0U) ? l0a0 : l0a1, l1P, ldP);

                        LoadData3DParamsV2Pro ldV;
                        ldV.channelSize = static_cast<uint16_t>(D);
                        ldV.extConfig = (static_cast<uint64_t>(kOff) << 48U) |
                                        (64ULL << 16U) | static_cast<uint64_t>(D);
                        ldV.fMatrixCtrl = true;
                        LoadData<float>((si == 0U) ? l0b0 : l0b1, l1V, ldV);

                        if (isLast) {
                            SetFlag<HardEvent::MTE1_MTE2>(pEv);
                            l1PBusy[prevSlot] = true;
                            SetFlag<HardEvent::MTE1_MTE2>(vEv);
                            l1VBusy[prevSlot] = true;
                        }
                        SetFlag<HardEvent::MTE1_M>(aEv);
                        WaitFlag<HardEvent::MTE1_M>(aEv);

                        MmadParams mp2{};
                        mp2.m = static_cast<uint16_t>(S);
                        mp2.n = static_cast<uint16_t>(D);
                        mp2.k = 64U;
                        mp2.cmatrixInitVal = (si == 0U);
                        mp2.unitFlag = isLast ? 3U : 2U;
                        Mmad(l0cCur, (si == 0U) ? l0a0 : l0a1, (si == 0U) ? l0b0 : l0b1, mp2);
                        SetFlag<HardEvent::M_MTE1>(aEv);
                        SetFlag<HardEvent::M_MTE1>(bEv);
                        l0aBusy[si] = true;
                        l0bBusy[si] = true;
                    }

                    DataCopyCO12DstParams fpO{};
                    fpO.nz2ndEn = true;
                    fpO.nSize = static_cast<uint16_t>(D);
                    fpO.mSize = static_cast<uint16_t>(S);
                    fpO.srcStride = static_cast<uint16_t>(S);
                    fpO.dstStride = D;
                    fpO.quantPre = QuantMode_t::NoQuant;
                    fpO.unitFlag = 3U;
                    DataCopy<float, float>(oGm[static_cast<uint64_t>(prevBh) * headStride], l0cCur, fpO);
                    cBuf ^= 1U;
                }

                if (!hasCur) {
                    break;
                }
                prevBh = curBh;
                curBh = nxtBh;
                ++step;
            }

            if (l0aBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (l0aBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            if (l0bBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            if (l0bBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            if (l1QKBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            if (l1QKBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            if (l1VBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (l1VBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            if (l1PBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            if (l1PBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            PipeBarrier<PIPE_FIX>();
        }
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void RunAivSmallMultiFp32(
        GM_ADDR maskAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (!std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            const uint32_t totalHeads = td->totalTasks;
            if (coreIdx >= usedCores || coreIdx >= totalHeads) {
                return;
            }
            const uint32_t subId = static_cast<uint32_t>(get_subblockid());
            const uint32_t N = td->N;
            const uint32_t S = td->S; // 64 or 128
            const uint32_t brV = S >> 1U; // 32 or 64
            const uint32_t halfElems = brV * S; // 2048 or 8192
            const uint8_t sReps = static_cast<uint8_t>(halfElems >> 6U); // 32 or 128
            const uint8_t brV8 = static_cast<uint8_t>(brV >> 3U); // 4 or 8
            const float scale = td->scale;
            const uint64_t maskBatchStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(S);
            const uint64_t subRowOff = static_cast<uint64_t>(subId) * static_cast<uint64_t>(halfElems);
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            const uint32_t sSlotElems = td->sSlotBytes >> 2U;

            GlobalTensor<float> mGm, wsGm;
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(maskAddr));
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + wsBase));

            // 100% bank-group anti-phase UB layout (< 170 KiB)
            LocalTensor<float> sUb0(TPosition::VECCALC,      0U, 8192U); // group 0
            LocalTensor<float> sUb1(TPosition::VECCALC,  32768U, 8192U); // group 0
            LocalTensor<float> mUb0(TPosition::VECCALC,  65792U, 8192U); // group 8 (anti-phase w/ sUb0!)
            LocalTensor<float> mUb1(TPosition::VECCALC,  98560U, 8192U); // group 8 (anti-phase w/ sUb1!)
            LocalTensor<float> tmp0(TPosition::VECCALC, 131584U, 4096U); // group 0
            LocalTensor<float> tmp1(TPosition::VECCALC, 148224U, 4096U); // group 8
            LocalTensor<float> brcbG8(TPosition::VECCALC, 164608U, 512U); // group 8
            LocalTensor<float> brcbG0(TPosition::VECCALC, 166912U, 512U); // group 0
            LocalTensor<float> rowMax(TPosition::VECCALC, 168960U,  64U);
            LocalTensor<float> rowSum(TPosition::VECCALC, 169216U,  64U);
            LocalTensor<float> onesUb(TPosition::VECCALC, 169472U,  64U);

            // Hoist Mask(head 0) DMA at t=0 before vector init & S_READY_0!
            DataCopy(mUb0, mGm[static_cast<uint64_t>(coreIdx / N) * maskBatchStride + subRowOff], halfElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

            SetMaskNorm();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();

            bool sMte3Busy[2] = {false, false};
            bool mVBusy[2] = {false, false};
            uint32_t bh = coreIdx;
            for (uint32_t step = 0U; bh < totalHeads; ++step, bh += usedCores) {
                const uint32_t slot = step & 1U;
                const uint32_t nxtSlot = slot ^ 1U;
                const TEventID sEv = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const TEventID mEv = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
                LocalTensor<float>& sUb = (slot == 0U) ? sUb0 : sUb1;
                LocalTensor<float>& mUb = (slot == 0U) ? mUb0 : mUb1;
                const uint32_t nxtBh = bh + usedCores;

                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagSReady(slot));
                if (sMte3Busy[slot]) { WaitFlag<HardEvent::MTE3_MTE2>(sEv); sMte3Busy[slot] = false; }
                DataCopy(sUb, wsGm[static_cast<uint64_t>(slot) * sSlotElems + subRowOff], halfElems);
                SetFlag<HardEvent::MTE2_V>(sEv);

                if (nxtBh < totalHeads) {
                    const TEventID nmEv = (nxtSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                    if (mVBusy[nxtSlot]) { WaitFlag<HardEvent::V_MTE2>(nmEv); mVBusy[nxtSlot] = false; }
                    DataCopy((nxtSlot == 0U) ? mUb0 : mUb1,
                             mGm[static_cast<uint64_t>(nxtBh / N) * maskBatchStride + subRowOff], halfElems);
                    SetFlag<HardEvent::MTE2_V>(nmEv);
                }

                WaitFlag<HardEvent::MTE2_V>(sEv);
                Muls<float, false>(sUb, sUb, scale, 64U, sReps, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::MTE2_V>(mEv);
                // 1-instruction contiguous anti-phase Add (0/16 bank-group conflicts!)
                Add<float, false>(sUb, sUb, mUb, 64U, sReps, {1, 1, 1, 8, 8, 8});
                SetFlag<HardEvent::V_MTE2>(mEv);
                mVBusy[slot] = true;
                PipeBarrier<PIPE_V>();

                Maxs<float, false>(sUb, sUb, NEG_MASK_VAL, 64U, sReps, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();

                if (S == 128U) {
                    Max<float, false>(tmp0, sUb, sUb[64U], 64U, static_cast<uint8_t>(brV), {1, 1, 1, 8, 16, 16});
                    PipeBarrier<PIPE_V>();
                    FastRowMax64Fp32(rowMax, tmp0, tmp1, brV);
                } else {
                    FastRowMax64Fp32(rowMax, sUb, tmp0, brV);
                }
                PipeBarrier<PIPE_V>();

                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbG8.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 1U, 8U, brV8);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbG0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 1U, 8U, brV8);
                PipeBarrier<PIPE_V>();

                if (S == 128U) {
#pragma clang loop unroll(disable)
                    for (uint32_t r = 0U; r < brV; r += 8U) {
                        const uint32_t rp = (r >> 3U) & 1U;
                        LocalTensor<float>& b0 = (rp == 0U) ? brcbG8 : brcbG0;
                        LocalTensor<float>& b1 = (rp == 0U) ? brcbG0 : brcbG8;
                        Sub<float, false>(sUb[r * 128U],       sUb[r * 128U],       b0[r * 8U], 64U, 8U, {1, 1, 0, 16, 16, 1});
                        Sub<float, false>(sUb[r * 128U + 64U], sUb[r * 128U + 64U], b1[r * 8U], 64U, 8U, {1, 1, 0, 16, 16, 1});
                    }
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t r = 0U; r < brV; r += 8U) {
                        const uint32_t rp = (r >> 3U) & 1U;
                        LocalTensor<float>& b0 = (rp == 0U) ? brcbG8 : brcbG0;
                        Sub<float, false>(sUb[r * 64U], sUb[r * 64U], b0[r * 8U], 64U, 8U, {1, 1, 0, 8, 8, 1});
                    }
                }
                PipeBarrier<PIPE_V>();

                Exp<float, false>(sUb, sUb, 64U, sReps, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();

                if (S == 128U) {
                    Add<float, false>(tmp0, sUb, sUb[64U], 64U, static_cast<uint8_t>(brV), {1, 1, 1, 8, 16, 16});
                    PipeBarrier<PIPE_V>();
                    FastRowSum64Fp32(rowSum, tmp0, tmp1, brV);
                } else {
                    FastRowSum64Fp32(rowSum, sUb, tmp0, brV);
                }
                PipeBarrier<PIPE_V>();
                Maxs<float, false>(rowSum, rowSum, 1.0e-30f, 64U, 1U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();

                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbG8.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 1U, 8U, brV8);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbG0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 1U, 8U, brV8);
                PipeBarrier<PIPE_V>();

                if (S == 128U) {
#pragma clang loop unroll(disable)
                    for (uint32_t r = 0U; r < brV; r += 8U) {
                        const uint32_t rp = (r >> 3U) & 1U;
                        LocalTensor<float>& b0 = (rp == 0U) ? brcbG8 : brcbG0;
                        LocalTensor<float>& b1 = (rp == 0U) ? brcbG0 : brcbG8;
                        Mul<float, false>(sUb[r * 128U],       sUb[r * 128U],       b0[r * 8U], 64U, 8U, {1, 1, 0, 16, 16, 1});
                        Mul<float, false>(sUb[r * 128U + 64U], sUb[r * 128U + 64U], b1[r * 8U], 64U, 8U, {1, 1, 0, 16, 16, 1});
                    }
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t r = 0U; r < brV; r += 8U) {
                        const uint32_t rp = (r >> 3U) & 1U;
                        LocalTensor<float>& b0 = (rp == 0U) ? brcbG8 : brcbG0;
                        Mul<float, false>(sUb[r * 64U], sUb[r * 64U], b0[r * 8U], 64U, 8U, {1, 1, 0, 8, 8, 1});
                    }
                }

                SetFlag<HardEvent::V_MTE3>(sEv);
                WaitFlag<HardEvent::V_MTE3>(sEv);
                DataCopy(wsGm[static_cast<uint64_t>(slot) * sSlotElems + subRowOff], sUb, halfElems);
                PipeBarrier<PIPE_MTE3>();
                CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FsFlagPReady(slot));
                SetFlag<HardEvent::MTE3_MTE2>(sEv);
                sMte3Busy[slot] = true;
            }

            if (sMte3Busy[0]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if (sMte3Busy[1]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            if (mVBusy[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            if (mVBusy[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            PipeBarrier<PIPE_MTE3>();
        }
    }

    // ========================================================================
    // Dedicated Inline-PC0 MIX_AIC_1_2 Small-S FP32 Masked Engine (#06!)
    // - 16 AIC : 32 AIV; pairs 2 same-batch heads (h0, h1) -> 100% UB-resident 32 KiB half-Mask!
    // - Minimal t=0 Q0+K0 burst; Q1/K1/V0/V1 hidden under BMM1(h0); V0 preloaded to l0b0/l0b1 under Softmax(h0)!
    // - 8-row anti-phase brcbG8/G0 banding in AIV -> 0.000 bank-group conflicts!
    // ========================================================================
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicSmallFp32S64Fallback(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (!std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            const uint32_t totalPairs = td->totalTasks;
            const uint32_t S = td->S;
            const uint32_t D = td->D;
            const uint32_t kC0 = D >> 3U;
            const uint32_t nFraS = S >> 4U;
            const uint32_t numVSteps = S >> 6U;
            const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            const uint32_t sSlotElems = td->sSlotBytes >> 2U;

            GlobalTensor<float> qGm, kGm, vGm, oGm, wsGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vAddr));
            oGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outAddr));
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + wsBase));

            LocalTensor<float> l1Q0(TPosition::A1,      0U,  8192U);
            LocalTensor<float> l1Q1(TPosition::A1,  32768U,  8192U);
            LocalTensor<float> l1K0(TPosition::B1,  65536U,  8192U);
            LocalTensor<float> l1K1(TPosition::B1,  98304U,  8192U);
            LocalTensor<float> l1V0(TPosition::B1, 131072U,  8192U);
            LocalTensor<float> l1V1(TPosition::B1, 163840U,  8192U);
            LocalTensor<float> l1P0(TPosition::A1, 196608U, 16384U);
            LocalTensor<float> l1P1(TPosition::A1, 262144U, 16384U);
            LocalTensor<float> l0a0(TPosition::A2,     0U,  8192U);
            LocalTensor<float> l0a1(TPosition::A2, 32768U,  8192U);
            LocalTensor<float> l0b0(TPosition::B2,     0U,  8192U);
            LocalTensor<float> l0b1(TPosition::B2, 32768U,  8192U);
            LocalTensor<float> l0c0(TPosition::CO1,    0U, 16384U);
            LocalTensor<float> l0c1(TPosition::CO1,65536U, 16384U);

            uint8_t padList[4] = {0, 0, 0, 0};
            SetFmatrix(1U, static_cast<uint16_t>(S), padList, FmatrixMode::FMATRIX_LEFT);
            SetFmatrix(1U, static_cast<uint16_t>(S), padList, FmatrixMode::FMATRIX_RIGHT);
            const LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFraS), 1U, 0U, 0U, false, 0U);
            LoadData3DParamsV2Pro ldQ;
            ldQ.channelSize = static_cast<uint16_t>(D);
            ldQ.extConfig = (static_cast<uint64_t>(S) << 16U) | static_cast<uint64_t>(D);
            ldQ.fMatrixCtrl = false;
            MmadParams mp1{};
            mp1.m = static_cast<uint16_t>(S); mp1.n = static_cast<uint16_t>(S); mp1.k = static_cast<uint16_t>(D);
            mp1.cmatrixInitVal = true; mp1.unitFlag = 3U;
            DataCopyCO12DstParams fpS{};
            fpS.nz2ndEn = true; fpS.nSize = static_cast<uint16_t>(S); fpS.mSize = static_cast<uint16_t>(S);
            fpS.srcStride = static_cast<uint16_t>(S); fpS.dstStride = S;
            fpS.quantPre = QuantMode_t::NoQuant; fpS.unitFlag = 3U;
            DataCopyCO12DstParams fpO{};
            fpO.nz2ndEn = true; fpO.nSize = static_cast<uint16_t>(D); fpO.mSize = static_cast<uint16_t>(S);
            fpO.srcStride = static_cast<uint16_t>(S); fpO.dstStride = D;
            fpO.quantPre = QuantMode_t::NoQuant; fpO.unitFlag = 3U;

            bool firstPair = true;
#pragma clang loop unroll(disable)
            for (uint32_t p = coreIdx; p < totalPairs; p += usedCores) {
                const uint64_t h0Off = static_cast<uint64_t>(2U * p) * headStride;
                const uint64_t h1Off = h0Off + headStride;
                if (!firstPair) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                    PipeBarrier<PIPE_FIX>();
                }
                firstPair = false;
                LoadNd2Nz(l1Q0, qGm, h0Off, S, D, D, S); LoadNd2Nz(l1K0, kGm, h0Off, S, D, D, S);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                LoadNd2Nz(l1Q1, qGm, h1Off, S, D, D, S); LoadNd2Nz(l1K1, kGm, h1Off, S, D, D, S);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                LoadNd2Nz(l1V0, vGm, h0Off, S, D, D, S); SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LoadNd2Nz(l1V1, vGm, h1Off, S, D, D, S); SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                LoadData<float>(l0a0, l1Q0, ldQ); LoadData(l0b0, l1K0, ldK);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                Mmad(l0c0, l0a0, l0b0, mp1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0); SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                DataCopy<float, float>(wsGm, l0c0, fpS); PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(0U));

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                LoadData<float>(l0a1, l1Q1, ldQ); LoadData(l0b1, l1K1, ldK);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                Mmad(l0c1, l0a1, l0b1, mp1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1); SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                DataCopy<float, float>(wsGm[sSlotElems], l0c1, fpS); PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(1U));

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                for (uint32_t si = 0U; si < numVSteps; ++si) {
                    WaitFlag<HardEvent::M_MTE1>((si == 0U) ? EVENT_ID5 : EVENT_ID6);
                    LoadData3DParamsV2Pro ldV; ldV.channelSize = static_cast<uint16_t>(D);
                    ldV.extConfig = (static_cast<uint64_t>(si << 6U) << 48U) | (64ULL << 16U) | static_cast<uint64_t>(D);
                    ldV.fMatrixCtrl = true;
                    LoadData<float>((si == 0U) ? l0b0 : l0b1, l1V0, ldV);
                }
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);

                for (uint32_t hi = 0U; hi < 2U; ++hi) {
                    const TEventID pEv = (hi == 0U) ? EVENT_ID4 : EVENT_ID5;
                    LocalTensor<float>& l1P = (hi == 0U) ? l1P0 : l1P1;
                    LocalTensor<float>& l0cCur = (hi == 0U) ? l0c0 : l0c1;
                    const uint64_t oOff = (hi == 0U) ? h0Off : h1Off;
                    if (hi == 0U) {
                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(0U));
                        LoadNd2Nz(l1P0, wsGm, 0ULL, S, S, S, S);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(1U));
                        LoadNd2Nz(l1P1, wsGm, static_cast<uint64_t>(sSlotElems), S, S, S, S);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    } else {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        for (uint32_t si = 0U; si < numVSteps; ++si) {
                            WaitFlag<HardEvent::M_MTE1>((si == 0U) ? EVENT_ID5 : EVENT_ID6);
                            LoadData3DParamsV2Pro ldV; ldV.channelSize = static_cast<uint16_t>(D);
                            ldV.extConfig = (static_cast<uint64_t>(si << 6U) << 48U) | (64ULL << 16U) | static_cast<uint64_t>(D);
                            ldV.fMatrixCtrl = true;
                            LoadData<float>((si == 0U) ? l0b0 : l0b1, l1V1, ldV);
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    }
                    for (uint32_t si = 0U; si < numVSteps; ++si) {
                        const bool isLast = (si + 1U == numVSteps);
                        const TEventID aEv = (si == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const TEventID bEv = (si == 0U) ? EVENT_ID5 : EVENT_ID6;
                        WaitFlag<HardEvent::M_MTE1>(aEv);
                        LoadData3DParamsV2Pro ldP; ldP.channelSize = static_cast<uint16_t>(S);
                        ldP.extConfig = (static_cast<uint64_t>(si << 6U) << 32U) | (static_cast<uint64_t>(S) << 16U) | 64ULL;
                        ldP.fMatrixCtrl = false;
                        LoadData<float>((si == 0U) ? l0a0 : l0a1, l1P, ldP);
                        if (isLast) SetFlag<HardEvent::MTE1_MTE2>(pEv);
                        SetFlag<HardEvent::MTE1_M>(aEv); WaitFlag<HardEvent::MTE1_M>(aEv);
                        MmadParams mp2{};
                        mp2.m = static_cast<uint16_t>(S); mp2.n = static_cast<uint16_t>(D); mp2.k = 64U;
                        mp2.cmatrixInitVal = (si == 0U); mp2.unitFlag = isLast ? 3U : 2U;
                        Mmad(l0cCur, (si == 0U) ? l0a0 : l0a1, (si == 0U) ? l0b0 : l0b1, mp2);
                        SetFlag<HardEvent::M_MTE1>(aEv); SetFlag<HardEvent::M_MTE1>(bEv);
                    }
                    DataCopy<float, float>(oGm[oOff], l0cCur, fpO);
                }
            }
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            PipeBarrier<PIPE_FIX>();
        }
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void RunAivSmallFp32S64Fallback(
        GM_ADDR maskAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (!std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            const uint32_t totalPairs = td->totalTasks;
            const uint32_t subId = static_cast<uint32_t>(get_subblockid());
            const uint32_t N = td->N;
            const uint32_t S = td->S;
            const uint32_t brV = S >> 1U;
            const uint32_t halfElems = brV * S;
            const uint32_t fullElems = S * S;
            const uint64_t subRowOff = static_cast<uint64_t>(subId) * static_cast<uint64_t>(halfElems);
            const uint8_t sReps = static_cast<uint8_t>(halfElems >> 6U);
            const uint8_t brV8 = static_cast<uint8_t>(brV >> 3U);
            const float scale = td->scale;
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            const uint32_t sSlotElems = td->sSlotBytes >> 2U;

            GlobalTensor<float> mGm, wsGm;
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(maskAddr));
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + wsBase));
            LocalTensor<float> mUb(TPosition::VECCALC,       256U, 8192U);
            LocalTensor<float> sUb0(TPosition::VECCALC,    33280U, 8192U);
            LocalTensor<float> sUb1(TPosition::VECCALC,    66048U, 8192U);
            LocalTensor<float> tmp0(TPosition::VECCALC,    98816U, 4096U);
            LocalTensor<float> rowMax(TPosition::VECCALC, 136192U,   64U);
            LocalTensor<float> rowSum(TPosition::VECCALC, 136448U,   64U);
            LocalTensor<float> onesUb(TPosition::VECCALC, 136704U,   64U);
            LocalTensor<float> brcbG0Lo(TPosition::VECCALC, 137728U, 8192U);
            LocalTensor<float> brcbG8(TPosition::VECCALC,   137984U, 8192U);

            uint32_t lastB = (2U * coreIdx) / N;
            DataCopy(mUb, mGm[static_cast<uint64_t>(lastB) * fullElems + subRowOff], halfElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            bool mPending = true;
            SetMaskNorm(); SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
            Duplicate<float, false>(rowSum, 1.0f, 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();

            bool sMte3Busy[2] = {false, false};
#pragma clang loop unroll(disable)
            for (uint32_t p = coreIdx; p < totalPairs; p += usedCores) {
                const uint32_t curB = (2U * p) / N;
                const bool mDiesAfterPair = (p + usedCores >= totalPairs) || (((2U * (p + usedCores)) / N) != curB);
                if (curB != lastB) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    DataCopy(mUb, mGm[static_cast<uint64_t>(curB) * fullElems + subRowOff], halfElems);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2); mPending = true; lastB = curB;
                }
#pragma clang loop unroll(disable)
                for (uint32_t hi = 0U; hi < 2U; ++hi) {
                    const TEventID sEv = (hi == 0U) ? EVENT_ID0 : EVENT_ID1;
                    LocalTensor<float>& sUb = (hi == 0U) ? sUb0 : sUb1;
                    const uint64_t slotBase = static_cast<uint64_t>(hi) * sSlotElems + subRowOff;
                    const bool useAxpyM = (hi == 1U) && mDiesAfterPair;
                    LocalTensor<float>& wUb = useAxpyM ? mUb : sUb;
                    LocalTensor<float>& brcbFirst = useAxpyM ? brcbG0Lo : brcbG8;
                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagSReady(hi));
                    if (sMte3Busy[hi]) { WaitFlag<HardEvent::MTE3_MTE2>(sEv); sMte3Busy[hi] = false; }
                    DataCopy(sUb, wsGm[slotBase], halfElems);
                    SetFlag<HardEvent::MTE2_V>(sEv); WaitFlag<HardEvent::MTE2_V>(sEv);
                    if (useAxpyM) {
                        if (mPending) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); mPending = false; }
                        Axpy<float, float, false>(mUb, sUb, scale, 64U, sReps, {1, 1, 8, 8}); PipeBarrier<PIPE_V>();
                    } else {
                        Muls<float, false>(sUb, sUb, scale, 64U, sReps, {1, 1, 8, 8}); PipeBarrier<PIPE_V>();
                        if (mPending) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); mPending = false; }
                        Add<float, false>(sUb, sUb, mUb, 64U, sReps, {1, 1, 1, 8, 8, 8}); PipeBarrier<PIPE_V>();
                    }
                    Maxs<float, false>(wUb, wUb, NEG_MASK_VAL, 64U, sReps, {1, 1, 8, 8}); PipeBarrier<PIPE_V>();
                    FastRowMax64Fp32(rowMax, wUb, tmp0, brV); PipeBarrier<PIPE_V>();
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbFirst.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 8U, 64U, brV8); PipeBarrier<PIPE_V>();
                    Sub<float, false>(wUb, wUb, brcbFirst, 64U, static_cast<uint8_t>(brV), {1, 1, 0, 8, 8, 8}); PipeBarrier<PIPE_V>();
                    Exp<float, false>(wUb, wUb, 64U, sReps, {1, 1, 8, 8}); PipeBarrier<PIPE_V>();
                    FastRowSum64Fp32(rowSum, wUb, tmp0, brV); PipeBarrier<PIPE_V>();
                    Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8}); PipeBarrier<PIPE_V>();
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbFirst.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 8U, 64U, brV8); PipeBarrier<PIPE_V>();
                    Mul<float, false>(wUb, wUb, brcbFirst, 64U, static_cast<uint8_t>(brV), {1, 1, 0, 8, 8, 8});
                    SetFlag<HardEvent::V_MTE3>(sEv); WaitFlag<HardEvent::V_MTE3>(sEv);
                    DataCopy(wsGm[slotBase], wUb, halfElems); PipeBarrier<PIPE_MTE3>();
                    CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FsFlagPReady(hi));
                    if (!useAxpyM) { SetFlag<HardEvent::MTE3_MTE2>(sEv); sMte3Busy[hi] = true; }
                    else if (p + usedCores < totalPairs) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2); }
                }
            }
            if (sMte3Busy[0]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if (sMte3Busy[1]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            PipeBarrier<PIPE_MTE3>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunAicSmallFp32Mix11(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (!std::is_same_v<T, half>) {
            SetHF32Mode(false);
            SetHF32TransMode(false);
            if (td->S != 128U) {
                RunAicSmallFp32S64Fallback(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                return;
            }
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            const uint32_t totalPairs = td->totalTasks;
            const uint32_t D = td->D; // <= 64, mult of 16
            const uint32_t kC0 = D >> 3U;
            const uint64_t headStride = 128ULL * static_cast<uint64_t>(D);
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;

            GlobalTensor<float> qGm, kGm, vGm, oGm, wsGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vAddr));
            oGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outAddr));
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + wsBase));

            LocalTensor<float> l1Q0Top(TPosition::A1,      0U, 4096U);
            LocalTensor<float> l1Q0Bot(TPosition::A1,  16384U, 4096U);
            LocalTensor<float> l1Q1Top(TPosition::A1,  32768U, 4096U);
            LocalTensor<float> l1Q1Bot(TPosition::A1,  49152U, 4096U);
            LocalTensor<float> l1K0(TPosition::B1,     65536U, 8192U);
            LocalTensor<float> l1K1(TPosition::B1,     98304U, 8192U);
            LocalTensor<float> l1V0(TPosition::B1,    131072U, 8192U);
            LocalTensor<float> l1V1(TPosition::B1,    163840U, 8192U);
            LocalTensor<float> l1P0(TPosition::A1,    196608U, 8192U);
            LocalTensor<float> l1P1(TPosition::A1,    229376U, 8192U);

            LocalTensor<float> l0a0(TPosition::A2,     0U,  8192U);
            LocalTensor<float> l0a1(TPosition::A2, 32768U,  8192U);
            LocalTensor<float> l0b0(TPosition::B2,     0U,  8192U);
            LocalTensor<float> l0b1(TPosition::B2, 32768U,  8192U);
            LocalTensor<float> l0c0(TPosition::CO1,    0U, 16384U);
            LocalTensor<float> l0c1(TPosition::CO1,65536U, 16384U);

            uint8_t padList[4] = {0, 0, 0, 0};
            SetFmatrix(1U, 64U,  padList, FmatrixMode::FMATRIX_LEFT);
            SetFmatrix(1U, 128U, padList, FmatrixMode::FMATRIX_RIGHT);
            const LoadData2DParams ldK128(0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U);

            LoadData3DParamsV2Pro ldQ64;
            ldQ64.channelSize = static_cast<uint16_t>(D);
            ldQ64.extConfig = (64ULL << 16U) | static_cast<uint64_t>(D);
            ldQ64.fMatrixCtrl = false;

            LoadData3DParamsV2Pro ldP0, ldP1;
            ldP0.channelSize = 128U; ldP0.extConfig = (64ULL << 16U) | 64ULL; ldP0.fMatrixCtrl = false;
            ldP1.channelSize = 128U; ldP1.extConfig = (64ULL << 32U) | (64ULL << 16U) | 64ULL; ldP1.fMatrixCtrl = false;

            LoadData3DParamsV2Pro ldV0, ldV1;
            ldV0.channelSize = static_cast<uint16_t>(D); ldV0.extConfig = (64ULL << 16U) | static_cast<uint64_t>(D); ldV0.fMatrixCtrl = true;
            ldV1.channelSize = static_cast<uint16_t>(D); ldV1.extConfig = (64ULL << 48U) | (64ULL << 16U) | static_cast<uint64_t>(D); ldV1.fMatrixCtrl = true;

            MmadParams mp1{}; mp1.m = 64U; mp1.n = 128U; mp1.k = static_cast<uint16_t>(D); mp1.cmatrixInitVal = true; mp1.unitFlag = 3U;
            MmadParams mp2a{}, mp2b{};
            mp2a.m = 64U; mp2a.n = static_cast<uint16_t>(D); mp2a.k = 64U; mp2a.cmatrixInitVal = true; mp2a.unitFlag = 2U;
            mp2b.m = 64U; mp2b.n = static_cast<uint16_t>(D); mp2b.k = 64U; mp2b.cmatrixInitVal = false; mp2b.unitFlag = 3U;

            DataCopyCO12DstParams fpS{};
            fpS.nz2ndEn = true; fpS.nSize = 128U; fpS.mSize = 64U; fpS.srcStride = 64U; fpS.dstStride = 128U;
            fpS.quantPre = QuantMode_t::NoQuant; fpS.unitFlag = 3U;

            DataCopyCO12DstParams fpO{};
            fpO.nz2ndEn = true; fpO.nSize = static_cast<uint16_t>(D); fpO.mSize = 64U; fpO.srcStride = 64U; fpO.dstStride = D;
            fpO.quantPre = QuantMode_t::NoQuant; fpO.unitFlag = 3U;

            bool firstPair = true;
#pragma clang loop unroll(disable)
            for (uint32_t p = coreIdx; p < totalPairs; p += usedCores) {
                const uint64_t h0Off = static_cast<uint64_t>(2U * p) * headStride;
                const uint64_t h1Off = h0Off + headStride;

                if (!firstPair) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                    PipeBarrier<PIPE_FIX>();
                }
                firstPair = false;

                LoadNd2Nz(l1Q0Top, qGm, h0Off,             64U, D, D, 64U);
                LoadNd2Nz(l1K0,    kGm, h0Off,            128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                LoadNd2Nz(l1Q0Bot, qGm, h0Off + 64ULL * D, 64U, D, D, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                LoadNd2Nz(l1Q1Top, qGm, h1Off,             64U, D, D, 64U);
                LoadNd2Nz(l1K1,    kGm, h1Off,            128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LoadNd2Nz(l1Q1Bot, qGm, h1Off + 64ULL * D, 64U, D, D, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                LoadNd2Nz(l1V0,    vGm, h0Off,            128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                LoadNd2Nz(l1V1,    vGm, h1Off,            128U, D, D, 128U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);

                // BMM1 #0..#3 (compact 2-head loop -> <2 KiB PC0 .text!)
#pragma clang loop unroll(disable)
                for (uint32_t hi = 0U; hi < 2U; ++hi) {
                    const TEventID evTop = (hi == 0U) ? EVENT_ID0 : EVENT_ID2;
                    const TEventID evBot = (hi == 0U) ? EVENT_ID1 : EVENT_ID3;
                    const TEventID bEv   = (hi == 0U) ? EVENT_ID5 : EVENT_ID6;
                    LocalTensor<float>& l1Qt = (hi == 0U) ? l1Q0Top : l1Q1Top;
                    LocalTensor<float>& l1Qb = (hi == 0U) ? l1Q0Bot : l1Q1Bot;
                    LocalTensor<float>& l1K  = (hi == 0U) ? l1K0 : l1K1;
                    LocalTensor<float>& l0b  = (hi == 0U) ? l0b0 : l0b1;
                    const uint32_t qBase = hi << 1U;

                    WaitFlag<HardEvent::MTE2_MTE1>(evTop);
                    if (hi != 0U) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    LoadData<float>(l0a0, l1Qt, ldQ64);
                    LoadData(l0b, l1K, ldK128);
                    SetFlag<HardEvent::MTE1_MTE2>(evTop);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    Mmad(l0c0, l0a0, l0b, mp1);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    DataCopy<float, float>(wsGm[qBase * 8192U], l0c0, fpS);
                    PipeBarrier<PIPE_FIX>();
                    CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(qBase));

                    WaitFlag<HardEvent::MTE2_MTE1>(evBot);
                    if (hi != 0U) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    LoadData<float>(l0a1, l1Qb, ldQ64);
                    SetFlag<HardEvent::MTE1_MTE2>(evBot);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    Mmad(l0c1, l0a1, l0b, mp1);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    SetFlag<HardEvent::M_MTE1>(bEv);
                    DataCopy<float, float>(wsGm[(qBase + 1U) * 8192U], l0c1, fpS);
                    PipeBarrier<PIPE_FIX>();
                    CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(qBase + 1U));
                }

                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(0U));
                LoadNd2Nz(l1P0, wsGm, 0ULL, 64U, 128U, 128U, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(1U));
                LoadNd2Nz(l1P1, wsGm, 8192ULL, 64U, 128U, 128U, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

                // BMM2 #0..#3 (compact 2-head loop w/ overlapped V preload + ping-pong l1P0/l1P1!)
#pragma clang loop unroll(disable)
                for (uint32_t hi = 0U; hi < 2U; ++hi) {
                    const TEventID vEv = (hi == 0U) ? EVENT_ID4 : EVENT_ID5;
                    LocalTensor<float>& l1V = (hi == 0U) ? l1V0 : l1V1;
                    const uint64_t oBase = (hi == 0U) ? h0Off : h1Off;

                    WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    LoadData<float>(l0b0, l1V, ldV0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                    LoadData<float>(l0b1, l1V, ldV1);
                    SetFlag<HardEvent::MTE1_MTE2>(vEv);

                    // Top half (l1P0 @ l1V -> oGm[oBase])
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    LoadData<float>(l0a0, l1P0, ldP0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    LoadData<float>(l0a1, l1P0, ldP1);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    Mmad(l0c0, l0a0, l0b0, mp2a);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    Mmad(l0c0, l0a1, l0b1, mp2b);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    DataCopy<float, float>(oGm[oBase], l0c0, fpO);

                    if (hi == 0U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(2U));
                        LoadNd2Nz(l1P0, wsGm, 16384ULL, 64U, 128U, 128U, 64U);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                    }

                    // Bottom half (l1P1 @ l1V -> oGm[oBase + 64*D])
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    LoadData<float>(l0a0, l1P1, ldP0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    LoadData<float>(l0a1, l1P1, ldP1);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    Mmad(l0c1, l0a0, l0b0, mp2a);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    Mmad(l0c1, l0a1, l0b1, mp2b);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                    DataCopy<float, float>(oGm[oBase + 64ULL * D], l0c1, fpO);

                    if (hi == 0U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(3U));
                        LoadNd2Nz(l1P1, wsGm, 24576ULL, 64U, 128U, 128U, 64U);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                    }
                }
            }

            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            PipeBarrier<PIPE_FIX>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunAivSmallFp32Mix11(
        GM_ADDR maskAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (!std::is_same_v<T, half>) {
            if (td->S != 128U) {
                RunAivSmallFp32S64Fallback(maskAddr, wsAddr, td);
                return;
            }
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            const uint32_t totalPairs = td->totalTasks;
            const uint32_t subId = static_cast<uint32_t>(get_subblockid());
            const uint32_t N = td->N;
            const float scale = td->scale;
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;

            GlobalTensor<float> mGm, wsGm;
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(maskAddr));
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + wsBase));

            LocalTensor<float> mUb(TPosition::VECCALC,       256U, 8192U); // 32 KiB, Group 8
            LocalTensor<float> sUb0(TPosition::VECCALC,    33280U, 8192U); // 32 KiB, Group 0
            LocalTensor<float> sUb1(TPosition::VECCALC,    66048U, 8192U); // 32 KiB, Group 0
            LocalTensor<float> tmp0(TPosition::VECCALC,    98816U, 4096U); // 16 KiB, Group 0
            LocalTensor<float> tmp1(TPosition::VECCALC,   115456U, 4096U); // 16 KiB, Group 8
            LocalTensor<float> rowMax(TPosition::VECCALC, 136192U,   64U);
            LocalTensor<float> rowSum(TPosition::VECCALC, 136448U,   64U);
            LocalTensor<float> onesUb(TPosition::VECCALC, 136704U,   64U);
            LocalTensor<float> brcbG0Lo(TPosition::VECCALC, 137728U, 8192U); // bank 32, Group 0
            LocalTensor<float> brcbG8(TPosition::VECCALC,   137984U, 8192U); // bank 40, Group 8
            LocalTensor<float> brcbG0(TPosition::VECCALC,   138240U, 8192U); // bank 0,  Group 0

            const DataCopyParams cpM{2U, 512U, 512U, 0U};
            uint32_t lastB = (2U * coreIdx) / N;
            DataCopy(mUb, mGm[static_cast<uint64_t>(lastB) * 16384ULL + static_cast<uint64_t>(subId) * 4096ULL], cpM);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            bool mPending = true;

            SetMaskNorm();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
            Duplicate<float, false>(rowSum, 1.0f, 64U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();

            bool sMte3Busy[2] = {false, false};
#pragma clang loop unroll(disable)
            for (uint32_t p = coreIdx; p < totalPairs; p += usedCores) {
                const uint32_t curB = (2U * p) / N;
                const bool mDiesAfterPair = (p + usedCores >= totalPairs) || (((2U * (p + usedCores)) / N) != curB);
                if (curB != lastB) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    DataCopy(mUb, mGm[static_cast<uint64_t>(curB) * 16384ULL + static_cast<uint64_t>(subId) * 4096ULL], cpM);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    mPending = true;
                    lastB = curB;
                }

#pragma clang loop unroll(disable)
                for (uint32_t q = 0U; q < 4U; ++q) {
                    const uint32_t hi = q >> 1U;
                    const uint32_t half = q & 1U;
                    const TEventID sEv = (half == 0U) ? EVENT_ID0 : EVENT_ID1;
                    LocalTensor<float>& sUb = (half == 0U) ? sUb0 : sUb1;
                    LocalTensor<float> mHalf = mUb[half * 4096U];
                    const uint64_t slotBase = static_cast<uint64_t>(q) * 8192ULL + static_cast<uint64_t>(subId) * 4096ULL;
                    const bool useAxpyM = (hi == 1U) && mDiesAfterPair;
                    LocalTensor<float>& wUb = useAxpyM ? mHalf : sUb;
                    LocalTensor<float>& brcbFirst = useAxpyM ? brcbG0Lo : brcbG8;
                    LocalTensor<float>& brcbSecond = useAxpyM ? brcbG8 : brcbG0;

                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagSReady(q));
                    if (sMte3Busy[half]) {
                        WaitFlag<HardEvent::MTE3_MTE2>(sEv);
                        sMte3Busy[half] = false;
                    }
                    DataCopy(sUb, wsGm[slotBase], 4096U);
                    SetFlag<HardEvent::MTE2_V>(sEv);
                    WaitFlag<HardEvent::MTE2_V>(sEv);

                    if (useAxpyM) {
                        if (mPending) {
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                            mPending = false;
                        }
                        Axpy<float, float, false>(mHalf, sUb, scale, 64U, 64U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                    } else {
                        Muls<float, false>(sUb, sUb, scale, 64U, 64U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                        if (mPending) {
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                            mPending = false;
                        }
                        Add<float, false>(sUb, sUb, mHalf, 64U, 64U, {1, 1, 1, 8, 8, 8});
                        PipeBarrier<PIPE_V>();
                    }

                    Maxs<float, false>(wUb, wUb, NEG_MASK_VAL, 64U, 64U, {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();
                    Max<float, false>(tmp0, wUb, wUb[64U], 64U, 32U, {1, 1, 1, 8, 16, 16});
                    PipeBarrier<PIPE_V>();
                    FastRowMax64Fp32(rowMax, tmp0, tmp1, 32U);
                    PipeBarrier<PIPE_V>();

                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbFirst.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 16U, 128U, 4U);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbSecond.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 16U, 128U, 4U);
                    PipeBarrier<PIPE_V>();
                    Sub<float, false>(wUb, wUb, brcbFirst, 64U, 64U, {1, 1, 0, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    Exp<float, false>(wUb, wUb, 64U, 64U, {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();

                    Add<float, false>(tmp0, wUb, wUb[64U], 64U, 32U, {1, 1, 1, 8, 16, 16});
                    PipeBarrier<PIPE_V>();
                    FastRowSum64Fp32(rowSum, tmp0, tmp1, 32U);
                    PipeBarrier<PIPE_V>();
                    Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();

                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbFirst.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 16U, 128U, 4U);
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbSecond.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 16U, 128U, 4U);
                    PipeBarrier<PIPE_V>();
                    Mul<float, false>(wUb, wUb, brcbFirst, 64U, 64U, {1, 1, 0, 8, 8, 8});

                    SetFlag<HardEvent::V_MTE3>(sEv);
                    WaitFlag<HardEvent::V_MTE3>(sEv);
                    DataCopy(wsGm[slotBase], wUb, 4096U);
                    PipeBarrier<PIPE_MTE3>();
                    CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FsFlagPReady(q));
                    if (!useAxpyM) {
                        SetFlag<HardEvent::MTE3_MTE2>(sEv);
                        sMte3Busy[half] = true;
                    } else if ((q == 3U) && (p + usedCores < totalPairs)) {
                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                    }
                }
            }
            if (sMte3Busy[0]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if (sMte3Busy[1]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            PipeBarrier<PIPE_MTE3>();
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSmallFp32Mix11(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR maskAddr, GM_ADDR outAddr, GM_ADDR wsAddr,
        const FlashAttentionTilingData* td) {
        if ASCEND_IS_AIC {
            RunAicSmallFp32Mix11(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
        }
        if ASCEND_IS_AIV {
            RunAivSmallFp32Mix11(maskAddr, wsAddr, td);
        }
    }

    // ========================================================================
    // Dedicated <1.2 KiB Inline-PC0 Single-Shot S<=64, D<=64 CV Micro-Kernel (#03/#04)
    // - Dedicated TilingKeys SINGLE64_NOMASK / SINGLE64_MASKED + always_inline at PC 0 (kills 4.7% I-cache miss!)
    // - Disjoint L1(Q/K/V/P), L0A(0/1), L0B(0/1), L0C(0/1): ZERO M_MTE1/MTE1_MTE2/FIX_M syncs!
    // - 2-stage 1-cyc/rep BlockReduceMax & BlockReduceSum Softmax on BOTH FP16 & FP32 (10x faster than WholeReduce!)
    // ========================================================================
    static __aicore__ __attribute__((always_inline)) inline void RunAicSingle64(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        if constexpr (!std::is_same_v<T, half>) {
            SetHF32Mode(false);
            SetHF32TransMode(false);
        }

        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint64_t headOff = static_cast<uint64_t>(coreIdx) * static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;

        GlobalTensor<T> qGm, kGm, vGm, oGm, wsGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));
        wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));

        // FP32 S==64 2x32-Row Ping-Pong Pipeline (#04): overlaps Softmax(top 32) w/ BMM1(bot 32)+V & Softmax(bot 32) w/ BMM2(top 32)!
        if constexpr (!std::is_same_v<T, half>) {
            if (S == 64U) {
                LocalTensor<float> l1Q0(TPosition::A1, 0U, 2048U);
                LocalTensor<float> l1Q1(TPosition::A1, 16384U, 2048U);
                LocalTensor<float> l1K(TPosition::B1, 32768U, 4096U);
                LocalTensor<float> l1V(TPosition::B1, 65536U, 4096U);
                LocalTensor<float> l1P0(TPosition::A1, 98304U, 2048U);
                LocalTensor<float> l1P1(TPosition::A1, 114688U, 2048U);
                LocalTensor<float> l0a0(TPosition::A2, 0U, 8192U);
                LocalTensor<float> l0a1(TPosition::A2, 32768U, 8192U);
                LocalTensor<float> l0b0(TPosition::B2, 0U, 8192U);
                LocalTensor<float> l0b1(TPosition::B2, 32768U, 8192U);
                LocalTensor<float> l0c0(TPosition::CO1, 0U, 16384U);
                LocalTensor<float> l0c1(TPosition::CO1, 65536U, 16384U);

                LoadNd2Nz(l1Q0, qGm, headOff, 32U, D, D, 32U);
                LoadNd2Nz(l1K,  kGm, headOff, 64U, D, D, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                LoadNd2Nz(l1Q1, qGm, headOff + 32ULL * D, 32U, D, D, 32U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                LoadNd2Nz(l1V,  vGm, headOff, 64U, D, D, 64U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                uint8_t padList[4] = {0, 0, 0, 0};
                SetFmatrix(1U, 32U, padList, FmatrixMode::FMATRIX_LEFT);
                SetFmatrix(1U, 64U, padList, FmatrixMode::FMATRIX_RIGHT);

                LoadData3DParamsV2Pro ldQ;
                ldQ.channelSize = static_cast<uint16_t>(D);
                ldQ.extConfig = (32ULL << 16U) | static_cast<uint64_t>(D);
                ldQ.fMatrixCtrl = false;
                const uint32_t kC0 = D / C0_SIZE;
                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 4U), 1U, 0U, 0U, false, 0U);

                MmadParams mp1{};
                mp1.m = 32U; mp1.n = 64U; mp1.k = static_cast<uint16_t>(D);
                mp1.cmatrixInitVal = true; mp1.unitFlag = 3U;

                DataCopyCO12DstParams fpS{};
                fpS.nz2ndEn = true; fpS.nSize = 64U; fpS.mSize = 32U;
                fpS.srcStride = 32U; fpS.dstStride = 64U;
                fpS.quantPre = QuantMode_t::NoQuant; fpS.unitFlag = 3U;

                // BMM1 Half 0 -> immediate FsFlagSReady(0) (~0.45 us earlier AIV wake!)
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                LoadData<float>(l0a0, l1Q0, ldQ);
                LoadData(l0b0, l1K, ldK);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                Mmad(l0c0, l0a0, l0b0, mp1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                DataCopy<float, float>(wsGm, l0c0, fpS);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(0U));

                // BMM1 Half 1 (reuses l0b0 K!) overlapped with AIV Softmax Half 0
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                LoadData<float>(l0a1, l1Q1, ldQ);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                Mmad(l0c1, l0a1, l0b0, mp1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                DataCopy<float, float>(wsGm[2048U], l0c1, fpS);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(1U));

                // Preload V into disjoint l0b1 while AIV computes Softmax Half 0
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LoadData3DParamsV2Pro ldV;
                ldV.channelSize = static_cast<uint16_t>(D);
                ldV.extConfig = (64ULL << 16U) | static_cast<uint64_t>(D);
                ldV.fMatrixCtrl = true;
                LoadData<float>(l0b1, l1V, ldV);

                LoadData3DParamsV2Pro ldP;
                ldP.channelSize = 64U;
                ldP.extConfig = (32ULL << 16U) | 64ULL;
                ldP.fMatrixCtrl = false;

                MmadParams mp2{};
                mp2.m = 32U; mp2.n = static_cast<uint16_t>(D); mp2.k = 64U;
                mp2.cmatrixInitVal = true; mp2.unitFlag = 3U;

                DataCopyCO12DstParams fpO{};
                fpO.nz2ndEn = true; fpO.nSize = static_cast<uint16_t>(D); fpO.mSize = 32U;
                fpO.srcStride = 32U; fpO.dstStride = D;
                fpO.quantPre = QuantMode_t::NoQuant; fpO.unitFlag = 3U;

                // BMM2 Half 0 overlapped with AIV Softmax Half 1!
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(0U));
                LoadNd2Nz(l1P0, wsGm, 0ULL, 32U, 64U, 64U, 32U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                LoadData<float>(l0a0, l1P0, ldP);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
                Mmad(l0c0, l0a0, l0b1, mp2);
                DataCopy<float, float>(oGm[headOff], l0c0, fpO);

                // BMM2 Half 1 -> direct Fixpipe(oGm[32..63])
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(1U));
                LoadNd2Nz(l1P1, wsGm, 2048ULL, 32U, 64U, 64U, 32U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                LoadData<float>(l0a1, l1P1, ldP);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
                Mmad(l0c1, l0a1, l0b1, mp2);
                DataCopy<float, float>(oGm[headOff + 32ULL * D], l0c1, fpO);
                PipeBarrier<PIPE_FIX>();
                return;
            }
        }

        LocalTensor<T> l1Q(TPosition::A1, 0U, 16384U / ELEM_BYTES);
        LocalTensor<T> l1K(TPosition::B1, 32768U, 16384U / ELEM_BYTES);
        LocalTensor<T> l1V(TPosition::B1, 65536U, 16384U / ELEM_BYTES);
        LocalTensor<T> l1P(TPosition::A1, 98304U, 16384U / ELEM_BYTES);
        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0c0(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0c1(TPosition::CO1, 65536U, 16384U);

        // Issue Q, K, and V ALL upfront in 1 MTE2 wave (S % 16 == 0 guaranteed by host guard -> zero LoadVRowsPadded!)
        LoadNd2Nz(l1Q, qGm, headOff, S, D, D, S);
        LoadNd2Nz(l1K, kGm, headOff, S, D, D, 64U);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadNd2Nz(l1V, vGm, headOff, S, D, D, S);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(S), padList, FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1U, static_cast<uint16_t>(S), padList, FmatrixMode::FMATRIX_RIGHT);

        // BMM1: Q[S, D] @ K^T[D, 64] -> sWsGm[S, 64] (unconditional unitFlag=3 -> strips dead FixpipeV220!)
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadData3DParamsV2Pro ldQ;
        ldQ.channelSize = static_cast<uint16_t>(D);
        ldQ.extConfig = (static_cast<uint64_t>(S) << 16U) | static_cast<uint64_t>(D);
        ldQ.fMatrixCtrl = false;
        LoadData<T>(l0a0, l1Q, ldQ);

        const uint32_t kC0 = D / C0_SIZE;
        LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 4U), 1U, 0U, 0U, false, 0U);
        LoadData(l0b0, l1K, ldK);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        MmadParams mp1{};
        mp1.m = static_cast<uint16_t>(S);
        mp1.n = 64U;
        mp1.k = static_cast<uint16_t>(D);
        mp1.cmatrixInitVal = true;
        mp1.unitFlag = 3U;
        Mmad(l0c0, l0a0, l0b0, mp1);

        DataCopyCO12DstParams fpS{};
        fpS.nz2ndEn = true;
        fpS.nSize = 64U;
        fpS.mSize = static_cast<uint16_t>(S);
        fpS.srcStride = static_cast<uint16_t>(S);
        fpS.dstStride = 64U;
        fpS.quantPre = std::is_same_v<T, half> ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        fpS.unitFlag = 3U;
        DataCopy<T, float>(wsGm, l0c0, fpS);
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(0U));

        // Preload V into disjoint l0b1 while AIV computes Softmax!
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        LoadData3DParamsV2Pro ldV;
        ldV.channelSize = static_cast<uint16_t>(D);
        ldV.extConfig = (static_cast<uint64_t>(S) << 16U) | static_cast<uint64_t>(D);
        ldV.fMatrixCtrl = true;
        LoadData<T>(l0b1, l1V, ldV);

        // BMM2: P[S, S] @ V[S, D] -> oGm[S, D]
        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(0U));
        LoadNd2Nz(l1P, wsGm, 0ULL, S, S, 64U, S);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

        LoadData3DParamsV2Pro ldP;
        ldP.channelSize = static_cast<uint16_t>(S);
        ldP.extConfig = (static_cast<uint64_t>(S) << 16U) | static_cast<uint64_t>(S);
        ldP.fMatrixCtrl = false;
        LoadData<T>(l0a1, l1P, ldP);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

        MmadParams mp2{};
        mp2.m = static_cast<uint16_t>(S);
        mp2.n = static_cast<uint16_t>(D);
        mp2.k = static_cast<uint16_t>(S);
        mp2.cmatrixInitVal = true;
        mp2.unitFlag = 3U;
        Mmad(l0c1, l0a1, l0b1, mp2);

        DataCopyCO12DstParams fpO{};
        fpO.nz2ndEn = true;
        fpO.nSize = static_cast<uint16_t>(D);
        fpO.mSize = static_cast<uint16_t>(S);
        fpO.srcStride = static_cast<uint16_t>(S);
        fpO.dstStride = D;
        fpO.quantPre = std::is_same_v<T, half> ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        fpO.unitFlag = 3U;
        DataCopy<T, float>(oGm[headOff], l0c1, fpO);
        PipeBarrier<PIPE_FIX>();
    }

    template <bool kHasMask>
    static __aicore__ __attribute__((always_inline)) inline void RunAivSingle64(
        GM_ADDR maskAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        // MIX_AIC_1_1: S % 16 == 0, (isCausal || S==64), (!kHasMask || S==64) guaranteed -> ultra-lean <1.2 KiB .text!
        const uint32_t S = td->S; // 32, 48, or 64
        const bool isCausal = (td->isCausal != 0U);
        const uint8_t s8 = static_cast<uint8_t>(S >> 3U); // 4, 6, or 8
        const float scale = td->scale;
        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;

        GlobalTensor<T> wsGm;
        wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));

        constexpr uint32_t OFF_S    = std::is_same_v<T, half> ? FsUbFp16::OFF_S_UB_0    : FsUbFp32::OFF_S_UB_0;
        constexpr uint32_t OFF_SF32 = std::is_same_v<T, half> ? FsUbFp16::OFF_S_UB_1    : FsUbFp32::OFF_S_UB_0;
        constexpr uint32_t OFF_M    = std::is_same_v<T, half> ? FsUbFp16::OFF_M_UB_0    : FsUbFp32::OFF_M_UB_0;
        constexpr uint32_t OFF_T0   = std::is_same_v<T, half> ? FsUbFp16::OFF_TMP0      : FsUbFp32::OFF_TMP0;
        constexpr uint32_t OFF_T1   = std::is_same_v<T, half> ? FsUbFp16::OFF_TMP1      : FsUbFp32::OFF_TMP1;
        constexpr uint32_t OFF_BRCB = std::is_same_v<T, half> ? FsUbFp16::OFF_BRCB_F16  : FsUbFp32::OFF_BRCB_F32;
        constexpr uint32_t OFF_DIAG = std::is_same_v<T, half> ? FsUbFp16::OFF_DIAG_MASK : FsUbFp32::OFF_DIAG_MASK;
        constexpr uint32_t OFF_MAX  = std::is_same_v<T, half> ? FsUbFp16::OFF_ROW_MAX   : FsUbFp32::OFF_ROW_MAX;
        constexpr uint32_t OFF_SUM  = std::is_same_v<T, half> ? FsUbFp16::OFF_ROW_SUM   : FsUbFp32::OFF_ROW_SUM;
        constexpr uint32_t OFF_ONE  = std::is_same_v<T, half> ? FsUbFp16::OFF_ONES      : FsUbFp32::OFF_ONES;
        constexpr uint32_t OFF_NM   = std::is_same_v<T, half> ? FsUbFp16::OFF_NEG_MASK  : FsUbFp32::OFF_NEG_MASK;

        LocalTensor<T>       sUb(TPosition::VECCALC, OFF_S, 4096U);
        LocalTensor<float>   sF32(TPosition::VECCALC, OFF_SF32, 4096U);
        LocalTensor<T>       mUb(TPosition::VECCALC, OFF_M, 4096U);
        LocalTensor<float>   tmp0(TPosition::VECCALC, OFF_T0, 4096U);
        LocalTensor<float>   tmp1(TPosition::VECCALC, OFF_T1, 4096U);
        LocalTensor<float>   brcbUb(TPosition::VECCALC, OFF_BRCB, 512U);
        LocalTensor<float>   rowMax(TPosition::VECCALC, OFF_MAX, 64U);
        LocalTensor<float>   rowSum(TPosition::VECCALC, OFF_SUM, 64U);
        LocalTensor<float>   onesUb(TPosition::VECCALC, OFF_ONE, 64U);
        LocalTensor<float>   negMaskUb(TPosition::VECCALC, OFF_NM, 64U);
        LocalTensor<uint8_t> diagMaskUb(TPosition::VECCALC, OFF_DIAG, 512U);

        // Preload Mask at t=0 (100% hidden under AIC BMM1; split into 2x2048 for FP32 S==64 ping-pong!)
        if constexpr (kHasMask) {
            GlobalTensor<T> mGm;
            mGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(maskAddr));
            const uint64_t mOff = static_cast<uint64_t>(coreIdx / td->N) * 4096ULL;
            if constexpr (!std::is_same_v<T, half>) {
                DataCopy(mUb, mGm[mOff], 2048U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                DataCopy(mUb[2048U], mGm[mOff + 2048ULL], 2048U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            } else {
                DataCopy(mUb, mGm[mOff], 4096U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
        } else {
            (void)maskAddr;
        }

        // Hidden under AIC BMM1: init constants + branchless shift causal bitmask (0 mask toggles!)
        SetMaskNorm();
        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
        if constexpr (kHasMask && !std::is_same_v<T, half>) {
            Duplicate<float, false>(rowSum, 1.0f, 64U, 1U, 1U, 8U);
        }
        if (isCausal) {
            Duplicate<float, false>(negMaskUb, NEG_MASK_VAL, 64U, 1U, 1U, 8U);
            LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
            uint64_t bits = ~1ULL;
            for (uint32_t r = 0U; r < S; ++r) {
                dU64.SetValue(r, bits);
                bits <<= 1U;
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();

        if constexpr (kHasMask && !std::is_same_v<T, half>) {
            // FP32 Masked 2x32-Row Ping-Pong (#04): overlaps Softmax(top) w/ BMM1(bot)+V & Softmax(bot) w/ BMM2(top)!
#pragma unroll
            for (uint32_t h = 0U; h < 2U; ++h) {
                const uint32_t off = h << 11U;
                const TEventID sEv = (h == 0U) ? EVENT_ID0 : EVENT_ID1;
                const TEventID mEv = (h == 0U) ? EVENT_ID2 : EVENT_ID3;
                LocalTensor<float> sHalf = sF32[off];
                LocalTensor<float> mHalf = mUb[off];

                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagSReady(h));
                DataCopy(sHalf, wsGm[off], 2048U);
                SetFlag<HardEvent::MTE2_V>(sEv);
                WaitFlag<HardEvent::MTE2_V>(sEv);
                WaitFlag<HardEvent::MTE2_V>(mEv);

                Axpy<float, float, false>(mHalf, sHalf, scale, 64U, 32U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                Maxs<float, false>(mHalf, mHalf, NEG_MASK_VAL, 64U, 32U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                if (isCausal) {
                    Select(mHalf, diagMaskUb[h << 8U], negMaskUb, mHalf, SELMODE::VSEL_TENSOR_TENSOR_MODE,
                           64U, 32U, {1, 1, 1, 8, 0, 8});
                    PipeBarrier<PIPE_V>();
                }
                BlockReduceMax<float, false>(tmp1, mHalf, 32U, 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                BlockReduceMax<float, false>(rowMax, tmp1, 4U, 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tmp0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()), 8U, 64U, 4U);
                PipeBarrier<PIPE_V>();
                Sub<float, false>(mHalf, mHalf, tmp0, 64U, 32U, {1, 1, 0, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Exp<float, false>(mHalf, mHalf, 64U, 32U, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                BlockReduceSum<float, false>(tmp1, mHalf, 32U, 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                BlockReduceSum<float, false>(rowSum, tmp1, 4U, 64U, 1U, 1U, 8U);
                PipeBarrier<PIPE_V>();
                Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tmp0.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()), 8U, 64U, 4U);
                PipeBarrier<PIPE_V>();
                Mul<float, false>(mHalf, mHalf, tmp0, 64U, 32U, {1, 1, 0, 8, 8, 8});
                SetFlag<HardEvent::V_MTE3>(sEv);
                WaitFlag<HardEvent::V_MTE3>(sEv);
                DataCopy(wsGm[off], mHalf, 2048U);
                PipeBarrier<PIPE_MTE3>();
                CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FsFlagPReady(h));
            }
            return;
        }

        // Wait AIC BMM1 -> contiguous 1D MTE2 read of S[S, 64]
        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagSReady(0U));
        DataCopy(sUb, wsGm, S * 64U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if constexpr (std::is_same_v<T, half>) {
            Cast<float, half, false>(sF32, sUb, RoundMode::CAST_NONE,
                                     64U, static_cast<uint8_t>(S), {1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
        }
        Muls<float, false>(sF32, sF32, scale, 64U, static_cast<uint8_t>(S), {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();

        if constexpr (kHasMask) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            Add<float, false>(sF32, sF32, mUb, 64U, 64U, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            Maxs<float, false>(sF32, sF32, NEG_MASK_VAL, 64U, 64U, {1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        if (isCausal) {
            Select(sF32, diagMaskUb, negMaskUb, sF32, SELMODE::VSEL_TENSOR_TENSOR_MODE,
                   64U, static_cast<uint8_t>(S), {1, 1, 1, 8, 0, 8});
            PipeBarrier<PIPE_V>();
        }

        BlockReduceMax<float, false>(tmp0, sF32, static_cast<uint8_t>(S), 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        BlockReduceMax<float, false>(rowMax, tmp0, s8, 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(rowMax.GetPhyAddr()),
              1U, 8U, s8);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(sF32, sF32, brcbUb, 64U, static_cast<uint8_t>(S), {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        Exp<float, false>(sF32, sF32, 64U, static_cast<uint8_t>(S), {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float, false>(tmp0, sF32, static_cast<uint8_t>(S), 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float, false>(rowSum, tmp0, s8, 64U, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        if constexpr (kHasMask) {
            Maxs<float, false>(rowSum, rowSum, 1.0e-30f, 64U, 1U, {1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brcbUb.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(rowSum.GetPhyAddr()),
              1U, 8U, s8);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(sF32, sF32, brcbUb, 64U, static_cast<uint8_t>(S), {1, 1, 0, 8, 8, 1});

        if constexpr (std::is_same_v<T, half>) {
            PipeBarrier<PIPE_V>();
            Cast<half, float, false>(sUb, sF32, RoundMode::CAST_NONE,
                                     64U, static_cast<uint8_t>(S), {1, 1, 4, 8});
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(wsGm, sUb, S * 64U);
        PipeBarrier<PIPE_MTE3>();
        CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FsFlagPReady(0U));
    }

    template <bool kHasMask>
    static __aicore__ __attribute__((always_inline)) inline void RunSingle64(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR maskAddr, GM_ADDR outAddr, GM_ADDR wsAddr,
        const FlashAttentionTilingData* td) {
        if ASCEND_IS_AIC {
            RunAicSingle64(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
        }
        if ASCEND_IS_AIV {
            RunAivSingle64<kHasMask>(maskAddr, wsAddr, td);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void RunSingleStep(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR maskAddr, GM_ADDR outAddr, GM_ADDR wsAddr,
        const FlashAttentionTilingData* td) {
        if ASCEND_IS_AIC {
            if (td->isCausal != 0U) {
                RunAicCore<false, true, true>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
            } else {
                RunAicCore<false, false, true>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
            }
        }
        if ASCEND_IS_AIV {
            if (td->hasMask != 0U) {
                if (td->isCausal != 0U) {
                    RunAivCore<true, true, true>(maskAddr, wsAddr, td);
                } else {
                    RunAivCore<true, false, true>(maskAddr, wsAddr, td);
                }
            } else {
                if (td->isCausal != 0U) {
                    RunAivCore<false, true, true>(maskAddr, wsAddr, td);
                } else {
                    RunAivCore<false, false, true>(maskAddr, wsAddr, td);
                }
            }
        }
    }

    // ========================================================================
    // Dedicated Lean Whole-Head-256 Fused Causal FP16 Engine (padTensorBytes=6, D<=64, #09!)
    // - Bulk whole heads: 1 CV sync/head (3x 128x128 chunks, 2-slot 384 KiB L1, 1-instr 2D DataCopy AIV)
    // - 3-way balanced tail when remH*3 <= usedCores (10/9.6 = 1.04x balance, cuts CV syncs 7 -> 4!)
    // - 100% 0-bank-group & 0-bank conflict UB layout verified across all 64 rows!
    // ========================================================================
    struct Wh2Task {
        uint32_t bh;
        uint32_t mode; // 0=whole(256), 1=qb0(128x128), 2=qb1_top(64x256), 3=qb1_bot(64x256), 4=qb1(128x256)
    };

    static __aicore__ __attribute__((always_inline)) inline void GetWh2Plan(
        uint32_t numHeads, uint32_t usedCores, uint32_t coreIdx,
        uint32_t& fullW, bool& hasTail, Wh2Task& tailTask) {
        fullW = numHeads / usedCores;
        const uint32_t remH = numHeads - fullW * usedCores;
        hasTail = false;
        tailTask.bh = 0U;
        tailTask.mode = 0U;
        if (remH == 0U) {
            return;
        }
        const uint32_t tailBase = fullW * usedCores;
        if (remH * 3U <= usedCores) {
            if (coreIdx < remH) {
                hasTail = true; tailTask.bh = tailBase + coreIdx; tailTask.mode = 1U;
            } else if (coreIdx < 2U * remH) {
                hasTail = true; tailTask.bh = tailBase + (coreIdx - remH); tailTask.mode = 2U;
            } else if (coreIdx < 3U * remH) {
                hasTail = true; tailTask.bh = tailBase + (coreIdx - 2U * remH); tailTask.mode = 3U;
            }
        } else if (remH * 2U <= usedCores) {
            if (coreIdx < remH) {
                hasTail = true; tailTask.bh = tailBase + coreIdx; tailTask.mode = 4U;
            } else if (coreIdx < 2U * remH) {
                hasTail = true; tailTask.bh = tailBase + (coreIdx - remH); tailTask.mode = 1U;
            }
        } else if (coreIdx < remH) {
            hasTail = true; tailTask.bh = tailBase + coreIdx; tailTask.mode = 0U;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void GetWh2StepInfo(
        uint32_t stIdx, bool hasTail, uint32_t usedCores, uint32_t coreIdx,
        const Wh2Task& tailTask, uint32_t& bhOut, uint32_t& modeOut) {
        if (hasTail) {
            if (stIdx == 0U) {
                bhOut = tailTask.bh;
                modeOut = tailTask.mode;
            } else {
                bhOut = (stIdx - 1U) * usedCores + coreIdx;
                modeOut = 0U;
            }
        } else {
            bhOut = stIdx * usedCores + coreIdx;
            modeOut = 0U;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void IssueWh2QK(
        uint32_t stIdx, uint32_t qkBuf, bool hasTail, uint32_t usedCores, uint32_t coreIdx,
        const Wh2Task& tailTask, uint32_t D, uint32_t kvStrideElems, uint64_t headStride,
        GlobalTensor<T>& qGm, GlobalTensor<T>& kGm,
        LocalTensor<T>& l1Q, LocalTensor<T>& l1K) {
        uint32_t bh = 0U, mode = 0U;
        GetWh2StepInfo(stIdx, hasTail, usedCores, coreIdx, tailTask, bh, mode);
        const uint64_t hOff = static_cast<uint64_t>(bh) * headStride;
        if (mode == 0U) {
            LoadNd2Nz(l1Q,                qGm, hOff,              128U, D, D, 128U);
            LoadNd2Nz(l1Q[kvStrideElems], qGm, hOff + 128ULL * D, 128U, D, D, 128U);
            LoadNd2Nz(l1K,                kGm, hOff,              128U, D, D, 128U);
            LoadNd2Nz(l1K[kvStrideElems], kGm, hOff + 128ULL * D, 128U, D, D, 128U);
        } else if (mode == 1U) {
            LoadNd2Nz(l1Q,                qGm, hOff,              128U, D, D, 128U);
            LoadNd2Nz(l1K,                kGm, hOff,              128U, D, D, 128U);
        } else {
            const uint32_t qRowOff = (mode == 3U) ? 192U : 128U;
            const uint32_t qRows   = (mode == 4U) ? 128U : 64U;
            LoadNd2Nz(l1Q,                qGm, hOff + static_cast<uint64_t>(qRowOff) * D, qRows, D, D, 128U);
            LoadNd2Nz(l1K,                kGm, hOff,              128U, D, D, 128U);
            LoadNd2Nz(l1K[kvStrideElems], kGm, hOff + 128ULL * D, 128U, D, D, 128U);
        }
        SetFlag<HardEvent::MTE2_MTE1>((qkBuf == 0U) ? EVENT_ID0 : EVENT_ID1);
    }

    static __aicore__ __attribute__((always_inline)) inline void IssueWh2V(
        uint32_t stIdx, uint32_t vBuf, bool hasTail, uint32_t usedCores, uint32_t coreIdx,
        const Wh2Task& tailTask, uint32_t D, uint32_t kvStrideElems, uint64_t headStride,
        GlobalTensor<T>& vGm, LocalTensor<T>& l1V) {
        uint32_t bh = 0U, mode = 0U;
        GetWh2StepInfo(stIdx, hasTail, usedCores, coreIdx, tailTask, bh, mode);
        const uint64_t hOff = static_cast<uint64_t>(bh) * headStride;
        LoadNd2Nz(l1V, vGm, hOff, 128U, D, D, 128U);
        if (mode != 1U) {
            LoadNd2Nz(l1V[kvStrideElems], vGm, hOff + 128ULL * D, 128U, D, D, 128U);
        }
        SetFlag<HardEvent::MTE2_MTE1>((vBuf == 0U) ? EVENT_ID2 : EVENT_ID3);
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicWh2CausalFp16(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            if (coreIdx >= usedCores) {
                return;
            }
            const uint32_t numHeads = td->B * td->N;
            const uint32_t D = td->D;
            const uint32_t dAlignC0 = td->dAlignC0;
            const uint32_t dAlign16 = td->dAlign16;
            const uint32_t kC0 = dAlignC0 >> 4U;
            const uint32_t kvStrideElems = 128U * dAlignC0; // <= 8192 halfs (16 KiB)
            const uint64_t headStride = 256ULL * static_cast<uint64_t>(D);
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            const uint32_t sSlotElems = td->sSlotBytes >> 1U; // 49152 halfs

            uint32_t fullW = 0U;
            bool hasTail = false;
            Wh2Task tailTask{};
            GetWh2Plan(numHeads, usedCores, coreIdx, fullW, hasTail, tailTask);
            const uint32_t totalSteps = fullW + (hasTail ? 1U : 0U);
            if (totalSteps == 0U) {
                return;
            }

            GlobalTensor<half> qGm, kGm, vGm, oGm, wsGm;
            qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr));
            kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr));
            vGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr));
            oGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outAddr));
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsAddr + wsBase));

            // 100% disjoint 384 KiB 2-slot L1 map (<= 512 KiB)
            LocalTensor<half> l1Q0(TPosition::A1,      0U, 16384U); // 32 KiB
            LocalTensor<half> l1Q1(TPosition::A1,  32768U, 16384U); // 32 KiB
            LocalTensor<half> l1K0(TPosition::B1,  65536U, 16384U); // 32 KiB
            LocalTensor<half> l1K1(TPosition::B1,  98304U, 16384U); // 32 KiB
            LocalTensor<half> l1V0(TPosition::B1, 131072U, 16384U); // 32 KiB
            LocalTensor<half> l1V1(TPosition::B1, 163840U, 16384U); // 32 KiB
            LocalTensor<half> l1P0(TPosition::A1, 196608U, 49152U); // 96 KiB
            LocalTensor<half> l1P1(TPosition::A1, 294912U, 49152U); // 96 KiB

            LocalTensor<half>  l0a0(TPosition::A2,     0U, 16384U);
            LocalTensor<half>  l0a1(TPosition::A2, 32768U, 16384U);
            LocalTensor<half>  l0b0(TPosition::B2,     0U, 16384U);
            LocalTensor<half>  l0b1(TPosition::B2, 32768U, 16384U);
            LocalTensor<float> l0c0(TPosition::CO1,    0U, 16384U);
            LocalTensor<float> l0c1(TPosition::CO1,65536U, 16384U);

            uint8_t padList[4] = {0, 0, 0, 0};
            SetFmatrix(1U, 128U, padList, FmatrixMode::FMATRIX_LEFT);
            SetFmatrix(1U, 128U, padList, FmatrixMode::FMATRIX_RIGHT);
            const LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U);

            bool l0aBusy[2] = {false, false};
            bool l0bBusy[2] = {false, false};
            bool l1QKBusy[2] = {false, false};
            bool l1VBusy[2] = {false, false};
            bool l1PBusy[2] = {false, false};

            // Minimal t=0 preload: step 0 Q+K only (tail-first 1-chunk prologue cuts AIV wait 2.2 -> 0.7 us!)
            IssueWh2QK(0U, 0U, hasTail, usedCores, coreIdx, tailTask, D, kvStrideElems, headStride, qGm, kGm, l1Q0, l1K0);
            bool qkIssued[2] = {true, false};
            bool vIssued[2] = {false, false};
            uint32_t g1Idx = 0U;
            uint32_t g2Idx = 0U;
            uint32_t g1Slot = 0U;
            uint32_t g2Slot = 0U;

#pragma clang loop unroll(disable)
            while (g1Idx < totalSteps || g2Idx < g1Idx) {
                // --- Stage G1 (3-slot ring: stays 2 steps ahead of G2 -> 0 SReady/PReady ping-pong stalls!) ---
                if (g1Idx < totalSteps && (g1Idx - g2Idx < 3U)) {
                    const uint32_t s = g1Slot;
                    const uint32_t qkBuf = g1Idx & 1U;
                    const uint32_t nxtBuf = qkBuf ^ 1U;
                    uint32_t bh = 0U, mode = 0U;
                    GetWh2StepInfo(g1Idx, hasTail, usedCores, coreIdx, tailTask, bh, mode);
                    const TEventID qkEv = (qkBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                    LocalTensor<half>& l1Q = (qkBuf == 0U) ? l1Q0 : l1Q1;
                    LocalTensor<half>& l1K = (qkBuf == 0U) ? l1K0 : l1K1;
                    const uint64_t sBase = static_cast<uint64_t>(s) * sSlotElems;

                    if (!qkIssued[qkBuf]) {
                        if (l1QKBusy[qkBuf]) { WaitFlag<HardEvent::MTE1_MTE2>(qkEv); l1QKBusy[qkBuf] = false; }
                        IssueWh2QK(g1Idx, qkBuf, hasTail, usedCores, coreIdx, tailTask, D, kvStrideElems, headStride, qGm, kGm, l1Q, l1K);
                    }
                    qkIssued[qkBuf] = false;

                    // Preload V(g2=0) during g1=1/2 so G2(0) hits L1 immediately!
                    if (g1Idx == 1U && !vIssued[0]) {
                        IssueWh2V(0U, 0U, hasTail, usedCores, coreIdx, tailTask, D, kvStrideElems, headStride, vGm, l1V0);
                        vIssued[0] = true;
                    }

                    WaitFlag<HardEvent::MTE2_MTE1>(qkEv);
                    if (mode == 0U) {
                        // Causal-compact 80 KiB (40,960 halfs) layout eliminating BOTH dead 64x64 top-right quadrants:
                        // [0..8192) r1(64x128), [8192..12288) r2_c1(64x64), [12288..28672) r2_c0+r3_c0(128x128),
                        // [28672..36864) r3_c1(64x128), [36864..40960) r0(64x64) -> exact 50/50 20,480/AIV!
                        if (l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = false; }
                        if (l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); l0aBusy[1] = false; }
                        if (l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); l0bBusy[0] = false; }
                        if (l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); l0bBusy[1] = false; }

                        const LoadData2DParams ldK4(0U, 4U, 1U, 0U, 0U, false, 0U);
                        LoadData3DParamsV2Pro ldQ64Top;
                        ldQ64Top.channelSize = static_cast<uint16_t>(dAlignC0);
                        ldQ64Top.extConfig = (64ULL << 16U) | static_cast<uint64_t>(dAlignC0);
                        ldQ64Top.fMatrixCtrl = false;
                        LoadData3DParamsV2Pro ldQ64Bot;
                        ldQ64Bot.channelSize = static_cast<uint16_t>(dAlignC0);
                        ldQ64Bot.extConfig = (64ULL << 48U) | (64ULL << 16U) | static_cast<uint64_t>(dAlignC0);
                        ldQ64Bot.fMatrixCtrl = false;
                        LoadData3DParamsV2Pro ldQ128;
                        ldQ128.channelSize = static_cast<uint16_t>(dAlignC0);
                        ldQ128.extConfig = (128ULL << 16U) | static_cast<uint64_t>(dAlignC0);
                        ldQ128.fMatrixCtrl = false;

                        // Step A+B: r0 (Q[0..63]@K[0..63]) + r1 (Q[64..127]@K[0..127])
                        LoadData<half>(l0a0, l1Q, ldQ64Top);
                        LoadData<half>(l0a1, l1Q, ldQ64Bot);
                        for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                            LoadData(l0b0[c0 * 1024U], l1K[c0 * 2048U], ldK4);
                        }
                        LoadData(l0b1, l1K, ldK);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        MmadParams mp64{};
                        mp64.m = 64U; mp64.n = 64U; mp64.k = static_cast<uint16_t>(dAlignC0);
                        mp64.cmatrixInitVal = true; mp64.unitFlag = 3U;
                        MmadParams mp64x128{};
                        mp64x128.m = 64U; mp64x128.n = 128U; mp64x128.k = static_cast<uint16_t>(dAlignC0);
                        mp64x128.cmatrixInitVal = true; mp64x128.unitFlag = 3U;
                        MmadParams mp128{};
                        mp128.m = 128U; mp128.n = 128U; mp128.k = static_cast<uint16_t>(dAlignC0);
                        mp128.cmatrixInitVal = true; mp128.unitFlag = 3U;

                        DataCopyCO12DstParams fp64{};
                        fp64.nz2ndEn = true; fp64.nSize = 64U; fp64.mSize = 64U;
                        fp64.srcStride = 64U; fp64.dstStride = 64U;
                        fp64.quantPre = QuantMode_t::F322F16; fp64.unitFlag = 3U;
                        DataCopyCO12DstParams fp64x128{};
                        fp64x128.nz2ndEn = true; fp64x128.nSize = 128U; fp64x128.mSize = 64U;
                        fp64x128.srcStride = 64U; fp64x128.dstStride = 128U;
                        fp64x128.quantPre = QuantMode_t::F322F16; fp64x128.unitFlag = 3U;
                        DataCopyCO12DstParams fp128{};
                        fp128.nz2ndEn = true; fp128.nSize = 128U; fp128.mSize = 128U;
                        fp128.srcStride = 128U; fp128.dstStride = 128U;
                        fp128.quantPre = QuantMode_t::F322F16; fp128.unitFlag = 3U;

                        Mmad(l0c0, l0a0, l0b0, mp64);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        DataCopy<half, float>(wsGm[sBase + 36864ULL], l0c0, fp64);

                        Mmad(l0c1, l0a1, l0b1, mp64x128);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        DataCopy<half, float>(wsGm[sBase], l0c1, fp64x128);

                        // Step C+D: r2_c0+r3_c0 (Q[128..255]@K[0..127] reusing l0b1!) + r2_c1 (Q[128..191]@K[128..191])
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        LoadData<half>(l0a0, l1Q[kvStrideElems], ldQ128);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        LoadData<half>(l0a1, l1Q[kvStrideElems], ldQ64Top);
                        for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                            LoadData(l0b0[c0 * 1024U], l1K[kvStrideElems + c0 * 2048U], ldK4);
                        }
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);

                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        Mmad(l0c0, l0a0, l0b1, mp128);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                        DataCopy<half, float>(wsGm[sBase + 12288ULL], l0c0, fp128);

                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        Mmad(l0c1, l0a1, l0b0, mp64);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1); l0aBusy[1] = true;
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5); l0bBusy[0] = true;
                        DataCopy<half, float>(wsGm[sBase + 8192ULL], l0c1, fp64);

                        // Step E: r3_c1 (Q[192..255]@K[128..255]), release l1QK & prefetch g1Idx+1!
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                        LoadData<half>(l0a0, l1Q[kvStrideElems], ldQ64Bot);
                        LoadData(l0b1, l1K[kvStrideElems], ldK);
                        SetFlag<HardEvent::MTE1_MTE2>(qkEv);
                        l1QKBusy[qkBuf] = true;
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        if (g1Idx + 1U < totalSteps && !qkIssued[nxtBuf]) {
                            const TEventID nqkEv = (nxtBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                            if (l1QKBusy[nxtBuf]) { WaitFlag<HardEvent::MTE1_MTE2>(nqkEv); l1QKBusy[nxtBuf] = false; }
                            IssueWh2QK(g1Idx + 1U, nxtBuf, hasTail, usedCores, coreIdx, tailTask, D, kvStrideElems, headStride,
                                       qGm, kGm, (nxtBuf == 0U) ? l1Q0 : l1Q1, (nxtBuf == 0U) ? l1K0 : l1K1);
                            qkIssued[nxtBuf] = true;
                        }

                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        Mmad(l0c0, l0a0, l0b1, mp64x128);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = true;
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID6); l0bBusy[1] = true;
                        DataCopy<half, float>(wsGm[sBase + 28672ULL], l0c0, fp64x128);
                    } else {
                        const uint32_t qRows = (mode == 1U || mode == 4U) ? 128U : 64U;
                        const uint32_t sChunkElems = qRows * 128U;
                        if (l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = false; }
                        if (l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); l0bBusy[0] = false; }
                        if (mode != 1U && l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); l0bBusy[1] = false; }

                        LoadData3DParamsV2Pro ldQ;
                        ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                        ldQ.extConfig = (static_cast<uint64_t>(qRows) << 16U) | static_cast<uint64_t>(dAlignC0);
                        ldQ.fMatrixCtrl = false;
                        LoadData<half>(l0a0, l1Q, ldQ);
                        LoadData(l0b0, l1K, ldK);
                        if (mode != 1U) {
                            LoadData(l0b1, l1K[kvStrideElems], ldK);
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(qkEv);
                        l1QKBusy[qkBuf] = true;
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        if (g1Idx + 1U < totalSteps && !qkIssued[nxtBuf]) {
                            const TEventID nqkEv = (nxtBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                            if (l1QKBusy[nxtBuf]) { WaitFlag<HardEvent::MTE1_MTE2>(nqkEv); l1QKBusy[nxtBuf] = false; }
                            IssueWh2QK(g1Idx + 1U, nxtBuf, hasTail, usedCores, coreIdx, tailTask, D, kvStrideElems, headStride,
                                       qGm, kGm, (nxtBuf == 0U) ? l1Q0 : l1Q1, (nxtBuf == 0U) ? l1K0 : l1K1);
                            qkIssued[nxtBuf] = true;
                        }

                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        MmadParams mp{};
                        mp.m = static_cast<uint16_t>(qRows); mp.n = 128U; mp.k = static_cast<uint16_t>(dAlignC0);
                        mp.cmatrixInitVal = true; mp.unitFlag = 3U;

                        DataCopyCO12DstParams fpS{};
                        fpS.nz2ndEn = true; fpS.nSize = 128U; fpS.mSize = static_cast<uint16_t>(qRows);
                        fpS.srcStride = static_cast<uint16_t>(qRows); fpS.dstStride = 128U;
                        fpS.quantPre = QuantMode_t::F322F16; fpS.unitFlag = 3U;

                        Mmad(l0c0, l0a0, l0b0, mp);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5); l0bBusy[0] = true;
                        DataCopy<half, float>(wsGm[sBase], l0c0, fpS);
                        if (mode != 1U) {
                            Mmad(l0c1, l0a0, l0b1, mp);
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID6); l0bBusy[1] = true;
                            DataCopy<half, float>(wsGm[sBase + sChunkElems], l0c1, fpS);
                        }
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = true;
                    }
                    PipeBarrier<PIPE_FIX>();
                    CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(s));
                    ++g1Idx;
                    g1Slot = (s == 2U) ? 0U : (s + 1U);
                    if (g1Idx - g2Idx < 3U && g1Idx < totalSteps) {
                        continue;
                    }
                }

                // --- Stage G2 (drains slot g2Slot = g2Idx % 3; async prefetches next V & overlaps P0/P1 MTE2!) ---
                if (g2Idx < g1Idx) {
                    const uint32_t s = g2Slot;
                    const uint32_t b = g2Idx & 1U;
                    const uint32_t nb = b ^ 1U;
                    uint32_t bh = 0U, mode = 0U;
                    GetWh2StepInfo(g2Idx, hasTail, usedCores, coreIdx, tailTask, bh, mode);
                    const uint64_t hOff = static_cast<uint64_t>(bh) * headStride;
                    const TEventID vEv = (b == 0U) ? EVENT_ID2 : EVENT_ID3;
                    const TEventID pEv = (b == 0U) ? EVENT_ID4 : EVENT_ID5;
                    LocalTensor<half>& l1V = (b == 0U) ? l1V0 : l1V1;
                    LocalTensor<half>& l1P = (b == 0U) ? l1P0 : l1P1;
                    const uint64_t pBase = static_cast<uint64_t>(s) * sSlotElems;

                    if (!vIssued[b]) {
                        if (l1VBusy[b]) { WaitFlag<HardEvent::MTE1_MTE2>(vEv); l1VBusy[b] = false; }
                        IssueWh2V(g2Idx, b, hasTail, usedCores, coreIdx, tailTask, D, kvStrideElems, headStride, vGm, l1V);
                        vIssued[b] = true;
                    }

                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(s));
                    if (l1PBusy[b]) { WaitFlag<HardEvent::MTE1_MTE2>(pEv); l1PBusy[b] = false; }
                    if (mode == 0U) {
                        // Pack 5 compact causal tiles (80 KiB) into 3x 128x128 NZ L1 tiles (0 Fmatrix switches!):
                        // Tile 0 [0]: r1(rows 0..63) + r0(rows 64..127, k=64); Tile 1 [16384]: r2_c0+r3_c0(128x128);
                        // Tile 2 [32768]: r3_c1(rows 0..63) + r2_c1(rows 64..127, k=64).
                        LoadNd2Nz(l1P,                 wsGm, pBase,            64U, 128U, 128U, 128U);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7); // r1 ready after 16 KiB!
                        LoadNd2Nz(l1P[1024U],          wsGm, pBase + 36864ULL, 64U,  64U,  64U, 128U);
                        LoadNd2Nz(l1P[16384U],         wsGm, pBase + 12288ULL,128U, 128U, 128U, 128U);
                        LoadNd2Nz(l1P[32768U],         wsGm, pBase + 28672ULL, 64U, 128U, 128U, 128U);
                        LoadNd2Nz(l1P[32768U + 1024U], wsGm, pBase +  8192ULL, 64U,  64U,  64U, 128U);
                        SetFlag<HardEvent::MTE2_MTE1>(pEv);
                    } else if (mode == 1U) {
                        LoadNd2Nz(l1P,          wsGm, pBase,            128U, 128U, 128U, 128U);
                        SetFlag<HardEvent::MTE2_MTE1>(pEv);
                    } else {
                        const uint32_t qRows = (mode == 4U) ? 128U : 64U;
                        LoadNd2Nz(l1P,          wsGm, pBase,                 qRows, 128U, 128U, 128U);
                        LoadNd2Nz(l1P[16384U],  wsGm, pBase + qRows * 128U,  qRows, 128U, 128U, 128U);
                        SetFlag<HardEvent::MTE2_MTE1>(pEv);
                    }
                    // Overlap next G2's V prefetch into opposite l1V!
                    if (g2Idx + 1U < totalSteps && !vIssued[nb]) {
                        const TEventID nvEv = (nb == 0U) ? EVENT_ID2 : EVENT_ID3;
                        if (l1VBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nvEv); l1VBusy[nb] = false; }
                        IssueWh2V(g2Idx + 1U, nb, hasTail, usedCores, coreIdx, tailTask, D, kvStrideElems, headStride,
                                  vGm, (nb == 0U) ? l1V0 : l1V1);
                        vIssued[nb] = true;
                    }

                    WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                    vIssued[b] = false;

                    if (l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); l0bBusy[0] = false; }
                    LoadData3DParamsV2Pro ldV;
                    ldV.channelSize = static_cast<uint16_t>(dAlign16);
                    ldV.extConfig = (128ULL << 16U) | static_cast<uint64_t>(dAlign16);
                    ldV.fMatrixCtrl = true;
                    LoadData<half>(l0b0, l1V, ldV);
                    if (mode != 1U) {
                        if (l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); l0bBusy[1] = false; }
                        LoadData<half>(l0b1, l1V[kvStrideElems], ldV);
                    }
                    SetFlag<HardEvent::MTE1_MTE2>(vEv);
                    l1VBusy[b] = true;

                    if (mode == 0U) {
                        // Start Mmad(r1 @ V0) as soon as 16 KiB r1 lands while r0/r2/r3 stream in!
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                        if (l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = false; }
                        LoadData3DParamsV2Pro ldPTop;
                        ldPTop.channelSize = 128U;
                        ldPTop.extConfig = (64ULL << 16U) | 128ULL;
                        ldPTop.fMatrixCtrl = false;
                        LoadData3DParamsV2Pro ldPBot;
                        ldPBot.channelSize = 128U;
                        ldPBot.extConfig = (64ULL << 48U) | (64ULL << 16U) | 128ULL;
                        ldPBot.fMatrixCtrl = false;
                        LoadData3DParamsV2Pro ldPBotK64;
                        ldPBotK64.channelSize = 128U;
                        ldPBotK64.extConfig = (64ULL << 48U) | (64ULL << 16U) | 64ULL;
                        ldPBotK64.fMatrixCtrl = false;

                        DataCopyCO12DstParams fpO64{};
                        fpO64.nz2ndEn = true; fpO64.nSize = static_cast<uint16_t>(D); fpO64.mSize = 64U;
                        fpO64.srcStride = 64U; fpO64.dstStride = D;
                        fpO64.quantPre = QuantMode_t::F322F16; fpO64.unitFlag = 3U;

                        // r1 (64x128 @ V0) -> oGm[64..127]
                        LoadData<half>(l0a0, l1P, ldPTop);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        MmadParams mp128{};
                        mp128.m = 64U; mp128.n = static_cast<uint16_t>(dAlign16); mp128.k = 128U;
                        mp128.cmatrixInitVal = true; mp128.unitFlag = 3U;
                        Mmad(l0c0, l0a0, l0b0, mp128);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        DataCopy<half, float>(oGm[hOff + 64ULL * D], l0c0, fpO64);

                        // r0 (64x64 @ V0[0..63] in l0b0!) -> oGm[0..63]
                        WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                        if (l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); l0aBusy[1] = false; }
                        LoadData<half>(l0a1, l1P, ldPBotK64);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        MmadParams mp64{};
                        mp64.m = 64U; mp64.n = static_cast<uint16_t>(dAlign16); mp64.k = 64U;
                        mp64.cmatrixInitVal = true; mp64.unitFlag = 3U;
                        Mmad(l0c1, l0a1, l0b0, mp64);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        DataCopy<half, float>(oGm[hOff], l0c1, fpO64);

                        // r2_c0 (64x128 @ V0) -> l0c0(init) + r3_c0 (64x128 @ V0) -> l0c1(init)
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        LoadData<half>(l0a0, l1P[16384U], ldPTop);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        mp128.unitFlag = 2U;
                        Mmad(l0c0, l0a0, l0b0, mp128);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        LoadData<half>(l0a1, l1P[16384U], ldPBot);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        Mmad(l0c1, l0a1, l0b0, mp128);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5); l0bBusy[0] = true;

                        // r2_c1 (64x64 @ V1[0..63]) -> l0c0(acc) -> oGm[128..191]
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        LoadData<half>(l0a0, l1P[32768U], ldPBotK64);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        mp64.cmatrixInitVal = false; mp64.unitFlag = 3U;
                        Mmad(l0c0, l0a0, l0b1, mp64);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = true;
                        DataCopy<half, float>(oGm[hOff + 128ULL * D], l0c0, fpO64);

                        // r3_c1 (64x128 @ V1) -> l0c1(acc) -> oGm[192..255]
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        LoadData<half>(l0a1, l1P[32768U], ldPTop);
                        SetFlag<HardEvent::MTE1_MTE2>(pEv);
                        l1PBusy[b] = true;
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        mp128.cmatrixInitVal = false; mp128.unitFlag = 3U;
                        Mmad(l0c1, l0a1, l0b1, mp128);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1); l0aBusy[1] = true;
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID6); l0bBusy[1] = true;
                        DataCopy<half, float>(oGm[hOff + 192ULL * D], l0c1, fpO64);
                    } else {
                        WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                        const uint32_t qRows   = (mode == 1U || mode == 4U) ? 128U : 64U;
                        const uint32_t qRowOff = (mode == 1U) ? 0U : ((mode == 3U) ? 192U : 128U);
                        if (l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = false; }
                        LoadData3DParamsV2Pro ldP;
                        ldP.channelSize = 128U;
                        ldP.extConfig = (static_cast<uint64_t>(qRows) << 16U) | 128ULL;
                        ldP.fMatrixCtrl = false;
                        LoadData<half>(l0a0, l1P, ldP);
                        if (mode != 1U) {
                            if (l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); l0aBusy[1] = false; }
                            LoadData<half>(l0a1, l1P[16384U], ldP);
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(pEv);
                        l1PBusy[b] = true;
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        MmadParams mpA{};
                        mpA.m = static_cast<uint16_t>(qRows); mpA.n = static_cast<uint16_t>(dAlign16); mpA.k = 128U;
                        mpA.cmatrixInitVal = true; mpA.unitFlag = (mode == 1U) ? 3U : 2U;
                        Mmad(l0c1, l0a0, l0b0, mpA);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); l0aBusy[0] = true;
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5); l0bBusy[0] = true;
                        if (mode != 1U) {
                            MmadParams mpB{};
                            mpB.m = static_cast<uint16_t>(qRows); mpB.n = static_cast<uint16_t>(dAlign16); mpB.k = 128U;
                            mpB.cmatrixInitVal = false; mpB.unitFlag = 3U;
                            Mmad(l0c1, l0a1, l0b1, mpB);
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID1); l0aBusy[1] = true;
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID6); l0bBusy[1] = true;
                        }
                        DataCopyCO12DstParams fpO{};
                        fpO.nz2ndEn = true; fpO.nSize = static_cast<uint16_t>(D); fpO.mSize = static_cast<uint16_t>(qRows);
                        fpO.srcStride = static_cast<uint16_t>(qRows); fpO.dstStride = D;
                        fpO.quantPre = QuantMode_t::F322F16; fpO.unitFlag = 3U;
                        DataCopy<half, float>(oGm[hOff + static_cast<uint64_t>(qRowOff) * D], l0c1, fpO);
                    }
                    ++g2Idx;
                    g2Slot = (s == 2U) ? 0U : (s + 1U);
                }
            }

            if (l0aBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (l0aBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            if (l0bBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            if (l0bBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            if (l1QKBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            if (l1QKBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            if (l1VBusy[0])  WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            if (l1VBusy[1])  WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            if (l1PBusy[0])  WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            if (l1PBusy[1])  WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            PipeBarrier<PIPE_FIX>();
        }
    }

    static __aicore__ __attribute__((noinline, aligned(128))) void RunAivWh2CausalFp16(
        GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        if constexpr (std::is_same_v<T, half>) {
            const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCores = td->usedCores;
            if (coreIdx >= usedCores) {
                return;
            }
            const uint32_t numHeads = td->B * td->N;
            uint32_t fullW = 0U;
            bool hasTail = false;
            Wh2Task tailTask{};
            GetWh2Plan(numHeads, usedCores, coreIdx, fullW, hasTail, tailTask);
            const uint32_t totalSteps = fullW + (hasTail ? 1U : 0U);
            if (totalSteps == 0U) {
                return;
            }

            const uint32_t subId = static_cast<uint32_t>(get_subblockid());
            const half scaleH = static_cast<half>(td->scale);
            const half negMaskH = static_cast<half>(NEG_MASK_VAL_H);
            const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
            const uint32_t sSlotElems = td->sSlotBytes >> 1U;

            GlobalTensor<half> wsGm;
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsAddr + wsBase));

            // 100% 0-bank & 0-bank-group conflict UB map (Peak = 169,216 B < 187,392 B):
            // sUb0=[0..49664), sUb1=[50176..99840), tmp0(G0)=99840, tmp1(G8)=116480, tmp2(G0)=133120, tmp3(G8)=149760
            LocalTensor<half>    sUb0(TPosition::VECCALC,       0U, 24832U);
            LocalTensor<half>    sUb1(TPosition::VECCALC,   50176U, 24832U);
            LocalTensor<float>   tmp0(TPosition::VECCALC,   99840U,  4096U); // G0, bk=0
            LocalTensor<float>   tmp1(TPosition::VECCALC,  116480U,  4096U); // G8, bk=40
            LocalTensor<float>   tmp2(TPosition::VECCALC,  133120U,  4096U); // G0, bk=32
            LocalTensor<float>   tmp3(TPosition::VECCALC,  149760U,  4096U); // G8, bk=24
            LocalTensor<half>    tmp0H(TPosition::VECCALC,  99840U,  8192U);
            LocalTensor<half>    tmp1H(TPosition::VECCALC, 116480U,  8192U);
            LocalTensor<half>    tmp2H(TPosition::VECCALC, 133120U,  8192U);
            LocalTensor<half>    tmp3H(TPosition::VECCALC, 149760U,  8192U);
            LocalTensor<uint8_t> diagMaskUb(TPosition::VECCALC, 166144U, 1024U);
            LocalTensor<half>    rowMaxH(TPosition::VECCALC,    167168U,  128U);
            LocalTensor<half>    rowInvH(TPosition::VECCALC,    167424U,  128U);
            LocalTensor<float>   rowSum(TPosition::VECCALC,     167680U,  128U);
            LocalTensor<float>   onesUb(TPosition::VECCALC,     168448U,   64U);
            LocalTensor<half>    negMaskUb(TPosition::VECCALC,  168704U,  128U);

            SetMaskNorm();
            SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Duplicate<float, false>(onesUb, 1.0f, 64U, 1U, 1U, 8U);
            SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            Duplicate<half, false>(negMaskUb, negMaskH, 128U, 1U, 1U, 8U);
            {
                LocalTensor<uint64_t> dU64 = diagMaskUb.ReinterpretCast<uint64_t>();
                for (uint32_t r = 0U; r < 63U; ++r) {
                    dU64.SetValue(2U * r, ~((1ULL << (r + 1U)) - 1ULL));
                    dU64.SetValue(2U * r + 1U, 0ULL);
                }
                dU64.SetValue(126U, 0ULL);
                dU64.SetValue(127U, 0ULL);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            PipeBarrier<PIPE_V>();

            bool sMte3Busy[2] = {false, false};
            constexpr uint32_t CH_ELEMS = 8320U; // 8192 + 128 (+256B anti-phase skew!)
            uint32_t rSlot = 0U;

#pragma clang loop unroll(disable)
            for (uint32_t step = 0U; step < totalSteps; ++step) {
                const uint32_t slot = rSlot;
                rSlot = (rSlot == 2U) ? 0U : (rSlot + 1U);
                const uint32_t buf = step & 1U;
                const TEventID sEv = (buf == 0U) ? EVENT_ID0 : EVENT_ID1;
                LocalTensor<half>& sUb = (buf == 0U) ? sUb0 : sUb1;
                const uint64_t slotBase = static_cast<uint64_t>(slot) * sSlotElems;
                const uint32_t mode = (hasTail && step == 0U) ? tailTask.mode : 0U;

                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagSReady(slot));
                if (sMte3Busy[buf]) { WaitFlag<HardEvent::MTE3_MTE2>(sEv); sMte3Busy[buf] = false; }

                if (mode == 0U) {
                    // Exact 50/50 causal-compact 20,480-half/AIV split (-16.7% MTE2/MTE3/Muls/Exp, 0 dead quadrants!):
                    // subId==1: [0..20480) = r1(64x128) + r2_c1(64x64) + r2_c0(64x128) (1x 1D DataCopy!)
                    // subId==0: [20480..40960) = r3_c0(64x128) + r3_c1(64x128) + r0(64x64) (+256B anti-phase skew!)
                    if (subId == 1U) {
                        DataCopy(sUb, wsGm[slotBase], 20480U);
                        SetFlag<HardEvent::MTE2_V>(sEv);
                        WaitFlag<HardEvent::MTE2_V>(sEv);

                        LocalTensor<half> r1   = sUb;
                        LocalTensor<half> r2c1 = sUb[8192U];
                        LocalTensor<half> r2c0 = sUb[12288U];

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Muls<half, false>(sUb, sUb, scaleH, 128U, 160U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Select(r1[64U], diagMaskUb, negMaskUb, r1[64U], SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 8, 0, 8});
                        Select(r2c1,    diagMaskUb, negMaskUb, r2c1,    SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 4, 0, 4});
                        PipeBarrier<PIPE_V>();

                        // Lockstep 128-row native FP16 RowMax (r1: 128 cols, r2: 192 cols; 0% bank conflict!)
                        Max<half, false>(tmp1H, r1,   r1[64U],   64U, 64U, {1, 1, 1, 4, 8, 8});
                        Max<half, false>(tmp3H, r2c0, r2c0[64U], 64U, 64U, {1, 1, 1, 4, 8, 8});
                        PipeBarrier<PIPE_V>();

                        Max<half, false>(tmp2H, tmp3H, r2c1, 64U, 64U, {1, 1, 1, 4, 4, 4});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Max<half, false>(tmp0H, tmp1H, tmp1H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Max<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        Max<half, false>(tmp3H, tmp2H, tmp2H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        BlockReduceMax<half, false>(rowMaxH, tmp1H, 8U, 128U, 1U, 1U, 8U);
                        Max<half, false>(tmp2H, tmp3H, tmp3H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        BlockReduceMax<half, false>(rowMaxH[64U], tmp2H, 8U, 128U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        // Anti-phase vbrcb: tmp1H(G8) for r1(G0), tmp3H(G8) for r2c0(G0), tmp0H[128](G8) for r2c1(G0/G4)
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 8U, 64U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp3H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH[64U].GetPhyAddr()), 8U, 64U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H[128U].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH[64U].GetPhyAddr()), 4U, 32U, 8U);
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(r1,   r1,   tmp1H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        Sub<half, false>(r2c0, r2c0, tmp3H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(r2c1, r2c1, tmp0H[128U], 64U, 64U, {1, 1, 0, 4, 4, 4});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Exp<half, false>(sUb, sUb, 128U, 160U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        // Lockstep 128-row RowSum w/ 64->32->16 FP16 pre-fold
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp1H, r1,   r1[64U],   64U, 64U, {1, 1, 1, 4, 8, 8});
                        Add<half, false>(tmp3H, r2c0, r2c0[64U], 64U, 64U, {1, 1, 1, 4, 8, 8});
                        PipeBarrier<PIPE_V>();

                        Add<half, false>(tmp2H, tmp3H, r2c1, 64U, 64U, {1, 1, 1, 4, 4, 4});
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp0H, tmp1H, tmp1H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Add<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        Add<half, false>(tmp3H, tmp2H, tmp2H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Add<half, false>(tmp2H, tmp3H, tmp3H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Cast<float, half, false>(tmp0, tmp1H, RoundMode::CAST_NONE, 64U, 16U, {1, 1, 8, 4});
                        PipeBarrier<PIPE_V>();

                        Cast<float, half, false>(tmp3, tmp2H, RoundMode::CAST_NONE, 64U, 16U, {1, 1, 8, 4});
                        BlockReduceSum<float, false>(tmp1, tmp0, 16U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        BlockReduceSum<float, false>(tmp2, tmp3, 16U, 64U, 1U, 1U, 8U);
                        PairReduceSum<float, false>(rowSum, tmp1, 2U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        PairReduceSum<float, false>(rowSum[64U], tmp2, 2U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        Div<float, false>(rowSum, onesUb, rowSum, 64U, 2U, {1, 1, 1, 8, 0, 8});
                        PipeBarrier<PIPE_V>();
                        Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 2U, {1, 1, 4, 8});
                        PipeBarrier<PIPE_V>();

                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 8U, 64U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp3H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH[64U].GetPhyAddr()), 8U, 64U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H[128U].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH[64U].GetPhyAddr()), 4U, 32U, 8U);
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(r1,   r1,   tmp1H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        Mul<half, false>(r2c0, r2c0, tmp3H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(r2c1, r2c1, tmp0H[128U], 64U, 64U, {1, 1, 0, 4, 4, 4});

                        SetFlag<HardEvent::V_MTE3>(sEv);
                        WaitFlag<HardEvent::V_MTE3>(sEv);
                        DataCopy(wsGm[slotBase], sUb, 20480U);
                    } else {
                        DataCopy(sUb,            wsGm[slotBase + 20480ULL],  8192U);
                        DataCopy(sUb[CH_ELEMS],  wsGm[slotBase + 28672ULL], 12288U);
                        SetFlag<HardEvent::MTE2_V>(sEv);
                        WaitFlag<HardEvent::MTE2_V>(sEv);

                        LocalTensor<half> r3c0 = sUb;
                        LocalTensor<half> r3c1 = sUb[CH_ELEMS];
                        LocalTensor<half> r0   = sUb[CH_ELEMS + 8192U];

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Muls<half, false>(r3c0, r3c0, scaleH, 128U, 64U, {1, 1, 8, 8});
                        Muls<half, false>(r3c1, r3c1, scaleH, 128U, 96U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Select(r3c1[64U], diagMaskUb, negMaskUb, r3c1[64U], SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 8, 0, 8});
                        Select(r0,        diagMaskUb, negMaskUb, r0,        SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 4, 0, 4});
                        PipeBarrier<PIPE_V>();

                        // Lockstep 128-row native FP16 RowMax (r0: 64 cols skips 128->64 fold!, r3: 256 cols; 0% bank cflt)
                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Max<half, false>(tmp0H, r3c0, r3c1,     128U, 64U, {1, 1, 1, 8, 8, 8});
                        Max<half, false>(tmp2H, r0,   r0[16U],  128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Max<half, false>(tmp3H, tmp2H, tmp2H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Max<half, false>(tmp1H, tmp0H, tmp0H[64U], 64U, 64U, {1, 1, 1, 4, 8, 8});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        BlockReduceMax<half, false>(rowMaxH, tmp3H, 8U, 128U, 1U, 1U, 8U);
                        Max<half, false>(tmp0H, tmp1H, tmp1H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Max<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        BlockReduceMax<half, false>(rowMaxH[64U], tmp1H, 8U, 128U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        // Anti-phase vbrcb: tmp0H(G0) for r0(G8/G12), tmp1H(G8) for r3c0(G0), tmp2H(G0) for r3c1(G8)
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 4U, 32U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH[64U].GetPhyAddr()), 8U, 64U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp2H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH[64U].GetPhyAddr()), 8U, 64U, 8U);
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(r3c0, r3c0, tmp1H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        Sub<half, false>(r3c1, r3c1, tmp2H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Sub<half, false>(r0,   r0,   tmp0H,  64U, 64U, {1, 1, 0, 4, 4, 4});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Exp<half, false>(r3c0, r3c0, 128U, 64U, {1, 1, 8, 8});
                        Exp<half, false>(r3c1, r3c1, 128U, 96U, {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();

                        // Lockstep 128-row RowSum w/ 64->32->16 FP16 pre-fold
                        Add<half, false>(tmp0H, r3c0, r3c1,    128U, 64U, {1, 1, 1, 8, 8, 8});
                        Add<half, false>(tmp2H, r0,   r0[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        PipeBarrier<PIPE_V>();

                        Add<half, false>(tmp3H, tmp2H, tmp2H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp1H, tmp0H, tmp0H[64U], 64U, 64U, {1, 1, 1, 4, 8, 8});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp0H, tmp1H, tmp1H[16U], 128U, 16U, {1, 2, 2, 8, 16, 16});
                        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Cast<float, half, false>(tmp2, tmp3H, RoundMode::CAST_NONE, 64U, 16U, {1, 1, 8, 4});
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Add<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, 8U, {1, 2, 2, 8, 16, 16});
                        SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        BlockReduceSum<float, false>(tmp3, tmp2, 16U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        Cast<float, half, false>(tmp0, tmp1H, RoundMode::CAST_NONE, 64U, 16U, {1, 1, 8, 4});
                        PairReduceSum<float, false>(rowSum, tmp3, 2U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        BlockReduceSum<float, false>(tmp1, tmp0, 16U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        PairReduceSum<float, false>(rowSum[64U], tmp1, 2U, 64U, 1U, 1U, 8U);
                        PipeBarrier<PIPE_V>();

                        Div<float, false>(rowSum, onesUb, rowSum, 64U, 2U, {1, 1, 1, 8, 0, 8});
                        PipeBarrier<PIPE_V>();
                        Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 2U, {1, 1, 4, 8});
                        PipeBarrier<PIPE_V>();

                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 4U, 32U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH[64U].GetPhyAddr()), 8U, 64U, 8U);
                        vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp2H.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint16_t*>(rowInvH[64U].GetPhyAddr()), 8U, 64U, 8U);
                        PipeBarrier<PIPE_V>();

                        SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(r3c0, r3c0, tmp1H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        Mul<half, false>(r3c1, r3c1, tmp2H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                        SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        Mul<half, false>(r0,   r0,   tmp0H,  64U, 64U, {1, 1, 0, 4, 4, 4});

                        SetFlag<HardEvent::V_MTE3>(sEv);
                        WaitFlag<HardEvent::V_MTE3>(sEv);
                        DataCopy(wsGm[slotBase + 20480ULL], sUb,           8192U);
                        DataCopy(wsGm[slotBase + 28672ULL], sUb[CH_ELEMS], 12288U);
                    }
                } else if (mode == 1U) {
                    // Tail qb0 (128x128 -> 64x128 per AIV)
                    DataCopy(sUb, wsGm[slotBase + static_cast<uint64_t>(subId) * 8192ULL], 8192U);
                    SetFlag<HardEvent::MTE2_V>(sEv);
                    WaitFlag<HardEvent::MTE2_V>(sEv);

                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Muls<half, false>(sUb, sUb, scaleH, 128U, 64U, {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    if (subId == 0U) {
                        Select(sUb, diagMaskUb, negMaskUb, sUb, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 8, 0, 8});
                        Duplicate<half, false>(sUb[64U], negMaskH, 64U, 64U, 1U, 8U);
                    } else {
                        Select(sUb[64U], diagMaskUb, negMaskUb, sUb[64U], SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 8, 0, 8});
                    }
                    PipeBarrier<PIPE_V>();
                    Max<half, false>(tmp0H, sUb, sUb[64U], 64U, 64U, {1, 1, 1, 4, 8, 8});
                    PipeBarrier<PIPE_V>();
                    FastRowMax64Fp16(rowMaxH, tmp0H, tmp1H, 64U);
                    PipeBarrier<PIPE_V>();
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 8U, 64U, 8U);
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Sub<half, false>(sUb, sUb, tmp1H, 128U, 64U, {1, 1, 0, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    Exp<half, false>(sUb, sUb, 128U, 64U, {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    Add<half, false>(tmp0H, sUb, sUb[64U], 64U, 64U, {1, 1, 1, 4, 8, 8});
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    Cast<float, half, false>(tmp1, tmp0H, RoundMode::CAST_NONE, 64U, 64U, {1, 1, 8, 4});
                    PipeBarrier<PIPE_V>();
                    FastRowSum64Fp32(rowSum, tmp1, tmp0, 64U);
                    PipeBarrier<PIPE_V>();
                    Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
                    PipeBarrier<PIPE_V>();
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 8U, 64U, 8U);
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Mul<half, false>(sUb, sUb, tmp1H, 128U, 64U, {1, 1, 0, 8, 8, 8});

                    SetFlag<HardEvent::V_MTE3>(sEv);
                    WaitFlag<HardEvent::V_MTE3>(sEv);
                    DataCopy(wsGm[slotBase + static_cast<uint64_t>(subId) * 8192ULL], sUb, 8192U);
                } else {
                    // Tail qb1_top (mode 2: 32x256/AIV), qb1_bot (mode 3: 32x256/AIV), or qb1 (mode 4: 64x256/AIV)
                    const uint32_t rows = (mode == 4U) ? 64U : 32U;
                    const uint32_t chStride = rows * 128U + 128U; // +256B anti-phase skew!
                    const uint16_t blkLen = static_cast<uint16_t>((rows * 128U) >> 4U); // 256 or 512
                    const uint64_t subOff = static_cast<uint64_t>(subId) * static_cast<uint64_t>(rows) * 128ULL;
                    DataCopyParams cpIn{2U, blkLen, blkLen, 8U};
                    DataCopy(sUb, wsGm[slotBase + subOff], cpIn);
                    SetFlag<HardEvent::MTE2_V>(sEv);
                    WaitFlag<HardEvent::MTE2_V>(sEv);

                    LocalTensor<half> c0 = sUb;
                    LocalTensor<half> c1 = sUb[chStride];
                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Muls<half, false>(c0, c0, scaleH, 128U, static_cast<uint8_t>(rows), {1, 1, 8, 8});
                    Muls<half, false>(c1, c1, scaleH, 128U, static_cast<uint8_t>(rows), {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();

                    SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    if (mode == 2U) {
                        Select(c1, diagMaskUb[subId * 32U * 16U], negMaskUb, c1,
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 32U, {1, 1, 1, 8, 0, 8});
                        Duplicate<half, false>(c1[64U], negMaskH, 64U, 32U, 1U, 8U);
                    } else if (mode == 3U) {
                        Select(c1[64U], diagMaskUb[subId * 32U * 16U], negMaskUb, c1[64U],
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 32U, {1, 1, 1, 8, 0, 8});
                    } else if (subId == 0U) {
                        Select(c1, diagMaskUb, negMaskUb, c1, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 8, 0, 8});
                        Duplicate<half, false>(c1[64U], negMaskH, 64U, 64U, 1U, 8U);
                    } else {
                        Select(c1[64U], diagMaskUb, negMaskUb, c1[64U], SELMODE::VSEL_TENSOR_TENSOR_MODE, 64U, 64U, {1, 1, 1, 8, 0, 8});
                    }
                    PipeBarrier<PIPE_V>();

                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Max<half, false>(tmp0H, c0, c1, 128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    FastRowMax128Fp16(rowMaxH, tmp0H, tmp1H, rows);
                    PipeBarrier<PIPE_V>();

                    const uint8_t brcbReps = static_cast<uint8_t>(rows >> 3U);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 8U, 64U, brcbReps);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(rowMaxH.GetPhyAddr()), 8U, 64U, brcbReps);
                    PipeBarrier<PIPE_V>();

                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Sub<half, false>(c0, c0, tmp1H, 128U, static_cast<uint8_t>(rows), {1, 1, 0, 8, 8, 8});
                    Sub<half, false>(c1, c1, tmp0H, 128U, static_cast<uint8_t>(rows), {1, 1, 0, 8, 8, 8});
                    PipeBarrier<PIPE_V>();

                    Exp<half, false>(c0, c0, 128U, static_cast<uint8_t>(rows), {1, 1, 8, 8});
                    Exp<half, false>(c1, c1, 128U, static_cast<uint8_t>(rows), {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();

                    Add<half, false>(tmp0H, c0, c1, 128U, static_cast<uint8_t>(rows), {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    Add<half, false>(tmp1H, tmp0H, tmp0H[64U], 64U, static_cast<uint8_t>(rows), {1, 1, 1, 4, 8, 8});
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Add<half, false>(tmp0H, tmp1H, tmp1H[16U], 128U, static_cast<uint8_t>(rows >> 2U), {1, 2, 2, 8, 16, 16});
                    PipeBarrier<PIPE_V>();
                    Add<half, false>(tmp1H, tmp0H, tmp0H[16U], 128U, static_cast<uint8_t>(rows >> 3U), {1, 2, 2, 8, 16, 16});
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    Cast<float, half, false>(tmp0, tmp1H, RoundMode::CAST_NONE, 64U, static_cast<uint8_t>(rows >> 2U), {1, 1, 8, 4});
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum<float, false>(tmp1, tmp0, static_cast<uint8_t>(rows >> 2U), 64U, 1U, 1U, 8U);
                    PipeBarrier<PIPE_V>();
                    PairReduceSum<float, false>(rowSum, tmp1, (rows == 64U) ? 2U : 1U, 64U, 1U, 1U, 8U);
                    PipeBarrier<PIPE_V>();
                    Div<float, false>(rowSum, onesUb, rowSum, 64U, 1U, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                    Cast<half, float, false>(rowInvH, rowSum, RoundMode::CAST_NONE, 64U, 1U, {1, 1, 4, 8});
                    PipeBarrier<PIPE_V>();

                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp1H.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 8U, 64U, brcbReps);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(tmp0H.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint16_t*>(rowInvH.GetPhyAddr()), 8U, 64U, brcbReps);
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<half>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    Mul<half, false>(c0, c0, tmp1H, 128U, static_cast<uint8_t>(rows), {1, 1, 0, 8, 8, 8});
                    Mul<half, false>(c1, c1, tmp0H, 128U, static_cast<uint8_t>(rows), {1, 1, 0, 8, 8, 8});

                    SetFlag<HardEvent::V_MTE3>(sEv);
                    WaitFlag<HardEvent::V_MTE3>(sEv);
                    DataCopyParams cpOut{2U, blkLen, 8U, blkLen};
                    DataCopy(wsGm[slotBase + subOff], sUb, cpOut);
                }

                PipeBarrier<PIPE_MTE3>();
                CrossCoreSetFlag<CC_MODE, PIPE_MTE3>(FsFlagPReady(slot));
                SetFlag<HardEvent::MTE3_MTE2>(sEv);
                sMte3Busy[buf] = true;
            }

            if (sMte3Busy[0]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if (sMte3Busy[1]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            PipeBarrier<PIPE_MTE3>();
        }
    }

    template <bool kHasMask>
    static __aicore__ __attribute__((always_inline)) inline void RunMultiStep(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR maskAddr, GM_ADDR outAddr, GM_ADDR wsAddr,
        const FlashAttentionTilingData* td) {
        if ASCEND_IS_AIC {
            if constexpr (!kHasMask && std::is_same_v<T, half>) {
                if (td->padTensorBytes == 6U) {
                    RunAicWh2CausalFp16(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                    return;
                }
            }
            if (td->padTensorBytes == 4U) {
                if (td->isCausal != 0U) {
                    RunAicRing3Core<kHasMask, true>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                } else {
                    RunAicRing3Core<kHasMask, false>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                }
                return;
            }
            if constexpr (!kHasMask && !std::is_same_v<T, half>) {
                if (td->padTensorBytes == 3U) {
                    RunAicWholeHead4Fp32(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                    return;
                }
            }
            if (td->padTensorBytes != 0U) {
                if (td->dAlign16 > 128U) {
                    if (td->isCausal != 0U) {
                        RunAicPairCore<kHasMask, true, true>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                    } else {
                        RunAicPairCore<kHasMask, false, true>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                    }
                } else {
                    if (td->isCausal != 0U) {
                        RunAicPairCore<kHasMask, true, false>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                    } else {
                        RunAicPairCore<kHasMask, false, false>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                    }
                }
                return;
            }
            if constexpr (!std::is_same_v<T, half> && kHasMask) {
                if (td->padTensorBytes == 0U && td->isCausal == 0U && td->numQBlocks == 1U &&
                    td->S <= 128U && ((td->S & 63U) == 0U) && td->Br == td->S && td->dAlignC0 <= 64U) {
                    RunAicSmallMultiFp32(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
                    return;
                }
            }
            if (td->isCausal != 0U) {
                RunAicCore<kHasMask, true, false>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
            } else {
                RunAicCore<kHasMask, false, false>(qAddr, kAddr, vAddr, outAddr, wsAddr, td);
            }
        }
        if ASCEND_IS_AIV {
            if constexpr (!kHasMask && std::is_same_v<T, half>) {
                if (td->padTensorBytes == 6U) {
                    RunAivWh2CausalFp16(wsAddr, td);
                    return;
                }
            }
            if constexpr (!std::is_same_v<T, half> && kHasMask) {
                if (td->padTensorBytes == 0U && td->isCausal == 0U && td->numQBlocks == 1U &&
                    td->S <= 128U && ((td->S & 63U) == 0U) && td->Br == td->S && td->dAlignC0 <= 64U) {
                    RunAivSmallMultiFp32(maskAddr, wsAddr, td);
                    return;
                }
            }
            if (td->padTensorBytes != 0U) {
                if constexpr (std::is_same_v<T, half>) {
                    if (td->dAlign16 > 128U) {
                        if (td->isCausal != 0U) {
                            RunAivCore<kHasMask, true, false, true, true>(maskAddr, wsAddr, td);
                        } else {
                            RunAivCore<kHasMask, false, false, true, true>(maskAddr, wsAddr, td);
                        }
                    } else {
                        if (td->isCausal != 0U) {
                            RunAivCore<kHasMask, true, false, true, false>(maskAddr, wsAddr, td);
                        } else {
                            RunAivCore<kHasMask, false, false, true, false>(maskAddr, wsAddr, td);
                        }
                    }
                } else {
                    if (td->isCausal != 0U) {
                        RunAivCore<kHasMask, true, false, true, false>(maskAddr, wsAddr, td);
                    } else {
                        RunAivCore<kHasMask, false, false, true, false>(maskAddr, wsAddr, td);
                    }
                }
            } else {
                if (td->isCausal != 0U) {
                    RunAivCore<kHasMask, true, false, false>(maskAddr, wsAddr, td);
                } else {
                    RunAivCore<kHasMask, false, false, false>(maskAddr, wsAddr, td);
                }
            }
        }
    }
