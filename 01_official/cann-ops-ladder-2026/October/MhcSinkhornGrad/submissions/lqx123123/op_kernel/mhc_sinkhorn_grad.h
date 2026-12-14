/*!
 * \file mhc_sinkhorn_grad.h
 * \brief Modular 5-Key MhcSinkhornGrad kernel umbrella header (Split-by-Bucket: N8 / N4 / N6)
 */

#ifndef MHCSINKHORNGRAD_H
#define MHCSINKHORNGRAD_H

#include "msg_common.h"
#include "msg_n8.h"
#include "msg_n8_fast.h"
#include "msg_n4.h"
#include "msg_n4_fast.h"
#include "msg_n6.h"
#include "msg_n6_p64_inline.h"

namespace NsMhcSinkhornGrad {

template <uint32_t MODE>
__aicore__ inline void DispatchMsgKernel(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
                                         const MhcSinkhornGradTilingData& td)
{
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t usedCores = UnpackUsedCores(td.meta);
    if (blk >= usedCores) {
        return;
    }

    uint32_t tStart = 0U;
    uint32_t tCount = td.tDim;
    if (usedCores > 1U) {
        tStart = (blk < td.formerNum)
            ? (blk * td.coreBase)
            : (td.formerNum * td.coreBase + (blk - td.formerNum) * td.tailBase);
        if (tStart >= td.tDim) {
            return;
        }
        const uint32_t nominal = (blk < td.formerNum) ? td.coreBase : td.tailBase;
        const uint32_t rem = td.tDim - tStart;
        tCount = (nominal < rem) ? nominal : rem;
        if (tCount == 0U) {
            return;
        }
    }

    const uint32_t tileSamples = UnpackTileSamples(td.meta);
    if constexpr (MODE == 0U) {
        RunN8CoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount, tileSamples);
    } else if constexpr (MODE == 1U) {
        RunN4NativeSmallCoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount, tileSamples);
    } else if constexpr (MODE == 2U) {
        RunVnchwSoaN4CoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount, tileSamples);
    } else if constexpr (MODE == 3U) {
        RunN6NativePad8SmallCoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount, tileSamples);
    } else if constexpr (MODE == 4U) {
        RunVnchwPairedSoaN6CoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount, tileSamples);
    } else if constexpr (MODE == 10U) {
        RunN8FastCoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount, blk);
    } else if constexpr (MODE == 11U) {
        RunN6P64InlineCoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount);
    } else {
        RunN6ExtraCoreRange(gradOutput, normOut, sumOut, gradInput, td.tDim, td.numIters, tStart, tCount, tileSamples);
    }
}

} // namespace NsMhcSinkhornGrad

#endif // MHCSINKHORNGRAD_H
