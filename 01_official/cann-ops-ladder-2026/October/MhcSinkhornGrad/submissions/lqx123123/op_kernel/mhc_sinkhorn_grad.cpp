/*!
 * \file mhc_sinkhorn_grad.cpp
 * \brief MhcSinkhornGrad kernel entry (pure AIV_ONLY + 5-key L1 I-Cache resident + sysWorkspace bypass)
 */

#include "mhc_sinkhorn_grad.h"

template <uint32_t schMode>
__attribute__((aligned(64)))
__global__ __aicore__ void mhc_sinkhorn_grad(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut,
                                             GM_ADDR gradInput, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(MhcSinkhornGradTilingData);

    // Ultra-lean Tiny micro-kernel fast entries: early-exit idle cores & read minimal tiling fields directly
    // via raw __gm__ loads (zero dcci contention, zero GET_TILING_DATA_WITH_STRUCT / CopyTiling overhead!)
    if constexpr (schMode == MSG_TPL_N4_TINY) {
        if (AscendC::GetBlockIdx() != 0) {
            return;
        }
        NsMhcSinkhornGrad::RunN4TinySingleIterDirect(gradOutput, normOut, sumOut, gradInput);
        return;
    }
    if constexpr (schMode == MSG_TPL_N6_TINY) {
        if (AscendC::GetBlockIdx() != 0) {
            return;
        }
        const __gm__ uint32_t* tdPtr = reinterpret_cast<const __gm__ uint32_t*>(tiling);
        NsMhcSinkhornGrad::RunN6TinySingleMatCoreRange(gradOutput, normOut, sumOut, gradInput, tdPtr[0], tdPtr[1], 0U);
        return;
    }
    if constexpr (schMode == MSG_TPL_N8_TINY) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if ((blk != 0U) && (blk != 2U)) {
            return;
        }
        const uint32_t slot = blk >> 1U;
        __ubuf__ uint32_t* pTil = reinterpret_cast<__ubuf__ uint32_t*>(60416ULL);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pTil),
                        reinterpret_cast<__gm__ void*>(tiling + (static_cast<uint64_t>(blk) << 9U)), 0, 1, 1, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t tDim = pTil[0];
        const uint32_t numIters = pTil[1];
        const uint32_t chunk = (tDim >= 8U) ? (((tDim + 3U) >> 2U) << 1U) : tDim;
        const uint32_t tStart = slot * chunk;
        if (tStart >= tDim) {
            return;
        }
        const uint32_t rem = tDim - tStart;
        const uint32_t curC = (chunk < rem) ? chunk : rem;
        NsMhcSinkhornGrad::RunN8TinySingleMat(gradOutput, normOut, sumOut, gradInput,
                                              tDim, numIters, tStart, curC);
        return;
    }

    if constexpr (schMode == MSG_TPL_N6_P64) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        __ubuf__ uint32_t* pTil = reinterpret_cast<__ubuf__ uint32_t*>(0ULL);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pTil),
                        reinterpret_cast<__gm__ void*>(tiling + (static_cast<uint64_t>(blk) << 9U)), 0, 1, 1, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t usedCores = pTil[4] & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint32_t tDim      = pTil[0];
        const uint32_t numIters  = pTil[1];
        const uint32_t coreBase  = pTil[2];
        const uint32_t formerNum = pTil[3];
        const uint32_t tailBase  = pTil[5];
        const uint32_t tStart = (blk < formerNum)
            ? (blk * coreBase)
            : (formerNum * coreBase + (blk - formerNum) * tailBase);
        if (tStart >= tDim) {
            return;
        }
        const uint32_t nominal = (blk < formerNum) ? coreBase : tailBase;
        const uint32_t rem = tDim - tStart;
        const uint32_t curC = (nominal < rem) ? nominal : rem;
        if (curC == 0U) {
            return;
        }
        NsMhcSinkhornGrad::RunN6P64InlineCoreRange(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, curC);
        return;
    }

    if constexpr (schMode == MSG_TPL_N4_FAST) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        __ubuf__ uint32_t* pTil = reinterpret_cast<__ubuf__ uint32_t*>(5120ULL);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pTil),
                        reinterpret_cast<__gm__ void*>(tiling + (static_cast<uint64_t>(blk) << 9U)), 0, 1, 1, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t usedCores = pTil[4] & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint32_t tDim      = pTil[0];
        const uint32_t numIters  = pTil[1];
        const uint32_t coreBase  = pTil[2];
        const uint32_t formerNum = pTil[3];
        const uint32_t tailBase  = pTil[5];
        const uint32_t tStart = (blk < formerNum)
            ? (blk * coreBase)
            : (formerNum * coreBase + (blk - formerNum) * tailBase);
        if (tStart >= tDim) {
            return;
        }
        const uint32_t nominal = (blk < formerNum) ? coreBase : tailBase;
        const uint32_t rem = tDim - tStart;
        const uint32_t curC = (nominal < rem) ? nominal : rem;
        if (curC == 0U) {
            return;
        }
        NsMhcSinkhornGrad::RunN4FastP8(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, curC, blk);
        return;
    }

    if constexpr (schMode == MSG_TPL_N8_ROT2D) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        __ubuf__ uint32_t* pTil = reinterpret_cast<__ubuf__ uint32_t*>(24064ULL);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pTil),
                        reinterpret_cast<__gm__ void*>(tiling + (static_cast<uint64_t>(blk) << 9U)), 0, 1, 1, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t usedCores = pTil[4] & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint32_t tDim      = pTil[0];
        const uint32_t numIters  = pTil[1];
        const uint32_t coreBase  = pTil[2];
        const uint32_t formerNum = pTil[3];
        const uint32_t tailBase  = pTil[5];
        const uint32_t rblk = (usedCores - 1U) - blk;
        const uint32_t tStart = (rblk < formerNum)
            ? (rblk * coreBase)
            : (formerNum * coreBase + (rblk - formerNum) * tailBase);
        if (tStart >= tDim) {
            return;
        }
        const uint32_t nominal = (rblk < formerNum) ? coreBase : tailBase;
        const uint32_t rem = tDim - tStart;
        const uint32_t curC = (nominal < rem) ? nominal : rem;
        if (curC == 0U) {
            return;
        }
        NsMhcSinkhornGrad::RunN8AoSRot2D(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, curC, blk);
        return;
    }

    if constexpr (schMode == MSG_TPL_N4_LARGE) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const __gm__ uint32_t* tdPtr = reinterpret_cast<const __gm__ uint32_t*>(tiling);
        const uint32_t meta = tdPtr[4];
        const uint32_t usedCores = meta & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint32_t tDim      = tdPtr[0];
        const uint32_t numIters  = tdPtr[1];
        const uint32_t coreBase  = tdPtr[2];
        const uint32_t formerNum = tdPtr[3];
        const uint32_t tailBase  = tdPtr[5];
        uint32_t tStart = 0U;
        uint32_t tCount = tDim;
        if (usedCores > 1U) {
            tStart = (blk < formerNum)
                ? (blk * coreBase)
                : (formerNum * coreBase + (blk - formerNum) * tailBase);
            if (tStart >= tDim) {
                return;
            }
            const uint32_t nominal = (blk < formerNum) ? coreBase : tailBase;
            const uint32_t rem = tDim - tStart;
            tCount = (nominal < rem) ? nominal : rem;
            if (tCount == 0U) {
                return;
            }
        }
        NsMhcSinkhornGrad::RunVnchwSoaN4CoreRange(gradOutput, normOut, sumOut, gradInput,
                                                  tDim, numIters, tStart, tCount, meta >> 16U);
        return;
    }

    if constexpr (schMode == MSG_TPL_N8_FAST) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const __gm__ uint32_t* tdPtr = reinterpret_cast<const __gm__ uint32_t*>(tiling);
        const uint32_t usedCores = tdPtr[4] & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint32_t tDim      = tdPtr[0];
        const uint32_t numIters  = tdPtr[1];
        const uint32_t coreBase  = tdPtr[2];
        const uint32_t formerNum = tdPtr[3];
        const uint32_t tailBase  = tdPtr[5];
        uint32_t tStart = 0U;
        uint32_t tCount = tDim;
        if (usedCores > 1U) {
            const uint32_t rblk = (usedCores - 1U) - blk;
            tStart = (rblk < formerNum)
                ? (rblk * coreBase)
                : (formerNum * coreBase + (rblk - formerNum) * tailBase);
            if (tStart >= tDim) {
                return;
            }
            const uint32_t nominal = (rblk < formerNum) ? coreBase : tailBase;
            const uint32_t rem = tDim - tStart;
            tCount = (nominal < rem) ? nominal : rem;
            if (tCount == 0U) {
                return;
            }
        }
        NsMhcSinkhornGrad::RunN8FastCoreRange(gradOutput, normOut, sumOut, gradInput,
                                              tDim, numIters, tStart, tCount, blk);
        return;
    }

    if constexpr (schMode == MSG_TPL_N6_LARGE) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const __gm__ uint32_t* tdPtr = reinterpret_cast<const __gm__ uint32_t*>(tiling);
        const uint32_t meta = tdPtr[4];
        const uint32_t usedCores = meta & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint32_t tDim      = tdPtr[0];
        const uint32_t numIters  = tdPtr[1];
        const uint32_t coreBase  = tdPtr[2];
        const uint32_t formerNum = tdPtr[3];
        const uint32_t tailBase  = tdPtr[5];
        uint32_t tStart = 0U;
        uint32_t tCount = tDim;
        if (usedCores > 1U) {
            tStart = (blk < formerNum)
                ? (blk * coreBase)
                : (formerNum * coreBase + (blk - formerNum) * tailBase);
            if (tStart >= tDim) {
                return;
            }
            const uint32_t nominal = (blk < formerNum) ? coreBase : tailBase;
            const uint32_t rem = tDim - tStart;
            tCount = (nominal < rem) ? nominal : rem;
            if (tCount == 0U) {
                return;
            }
        }
        NsMhcSinkhornGrad::RunVnchwPairedSoaN6CoreRange(gradOutput, normOut, sumOut, gradInput,
                                                         tDim, numIters, tStart, tCount, meta >> 16U);
        return;
    }

    if constexpr (schMode == MSG_TPL_N4_SMALL || schMode == MSG_TPL_N6_SMALL ||
                  schMode == MSG_TPL_N6_EXTRA) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const __gm__ uint64_t* td64 = reinterpret_cast<const __gm__ uint64_t*>(tiling + (static_cast<uint64_t>(blk) << 9U));
        const uint64_t w2 = td64[2];
        const uint32_t meta = static_cast<uint32_t>(w2);
        const uint32_t usedCores = meta & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint64_t w0 = td64[0];
        const uint64_t w1 = td64[1];
        const uint32_t tDim      = static_cast<uint32_t>(w0);
        const uint32_t numIters  = static_cast<uint32_t>(w0 >> 32U);
        const uint32_t coreBase  = static_cast<uint32_t>(w1);
        const uint32_t formerNum = static_cast<uint32_t>(w1 >> 32U);
        const uint32_t tailBase  = static_cast<uint32_t>(w2 >> 32U);
        uint32_t tStart = 0U;
        uint32_t tCount = tDim;
        if (usedCores > 1U) {
            tStart = (blk < formerNum)
                ? (blk * coreBase)
                : (formerNum * coreBase + (blk - formerNum) * tailBase);
            if (tStart >= tDim) {
                return;
            }
            const uint32_t nominal = (blk < formerNum) ? coreBase : tailBase;
            const uint32_t rem = tDim - tStart;
            tCount = (nominal < rem) ? nominal : rem;
            if (tCount == 0U) {
                return;
            }
        }
        const uint32_t tileC = meta >> 16U;
        if constexpr (schMode == MSG_TPL_N4_SMALL) {
            NsMhcSinkhornGrad::RunN4NativeSmallCoreRange(gradOutput, normOut, sumOut, gradInput,
                                                         tDim, numIters, tStart, tCount, tileC);
        } else if constexpr (schMode == MSG_TPL_N6_SMALL) {
            NsMhcSinkhornGrad::RunN6NativePad8SmallCoreRange(gradOutput, normOut, sumOut, gradInput,
                                                             tDim, numIters, tStart, tCount, tileC);
        } else {
            NsMhcSinkhornGrad::RunN6ExtraCoreRange(gradOutput, normOut, sumOut, gradInput,
                                                   tDim, numIters, tStart, tCount, tileC);
        }
        return;
    }

    if constexpr (schMode == MSG_TPL_N8) {
        const uint32_t blk = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const __gm__ uint64_t* td64 = reinterpret_cast<const __gm__ uint64_t*>(tiling + (static_cast<uint64_t>(blk) << 9U));
        const uint64_t w2 = td64[2];
        const uint32_t meta = static_cast<uint32_t>(w2);
        const uint32_t usedCores = meta & 0xFFU;
        if (blk >= usedCores) {
            return;
        }
        const uint64_t w0 = td64[0];
        const uint64_t w1 = td64[1];
        const uint32_t tDim      = static_cast<uint32_t>(w0);
        const uint32_t numIters  = static_cast<uint32_t>(w0 >> 32U);
        const uint32_t coreBase  = static_cast<uint32_t>(w1);
        const uint32_t formerNum = static_cast<uint32_t>(w1 >> 32U);
        const uint32_t tailBase  = static_cast<uint32_t>(w2 >> 32U);
        uint32_t tStart = 0U;
        uint32_t tCount = tDim;
        if (usedCores > 1U) {
            tStart = (blk < formerNum)
                ? (blk * coreBase)
                : (formerNum * coreBase + (blk - formerNum) * tailBase);
            if (tStart >= tDim) {
                return;
            }
            const uint32_t nominal = (blk < formerNum) ? coreBase : tailBase;
            const uint32_t rem = tDim - tStart;
            tCount = (nominal < rem) ? nominal : rem;
            if (tCount == 0U) {
                return;
            }
        }
        NsMhcSinkhornGrad::RunN8CoreRange(gradOutput, normOut, sumOut, gradInput,
                                          tDim, numIters, tStart, tCount, meta >> 16U);
        return;
    }
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(__CCE_KT_TEST__) && !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON)
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
} // namespace AscendC
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#endif
