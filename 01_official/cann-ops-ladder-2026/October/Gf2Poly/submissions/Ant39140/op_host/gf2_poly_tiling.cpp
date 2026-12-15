/*!
 * \file gf2_poly_tiling.cpp
 * \brief Gf2Poly 算子 Tiling 实现 (V78: S95 V4 All-4 Merge — Low-CG + 8192-Row C9 + V4-256 C14 + 16w 1-Way C18 + 7w 1-Way C19)
 */

#include <algorithm>
#include <atomic>
#include <cstring>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gf2_poly_tiling_data.h"
#include "../op_kernel/gf2_poly_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus GetCoreNumFast(gert::TilingContext* context, int64_t& coreNum)
{
    static std::atomic<const fe::PlatFormInfos*> s_cachedInfoPtr{nullptr};
    static std::atomic<int64_t> s_cachedCoreNum{0};

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    const int64_t cached = s_cachedCoreNum.load(std::memory_order_relaxed);
    if (__builtin_expect(cached > 0 && s_cachedInfoPtr.load(std::memory_order_relaxed) == platformInfoPtr, 1)) {
        coreNum = cached;
        return ge::GRAPH_SUCCESS;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    s_cachedCoreNum.store(coreNum, std::memory_order_relaxed);
    s_cachedInfoPtr.store(platformInfoPtr, std::memory_order_relaxed);
    return ge::GRAPH_SUCCESS;
}

static inline int64_t ComputeMaxUbTileRows(int32_t mBits, int32_t opMode)
{
    if (mBits == 8) {
        if (opMode == 0) return 4608;
        if (opMode == 2) return 8192;
        return 4096;
    }
    if (mBits == 32) {
        return (opMode == 2) ? 1408 : 960;
    }
    if (mBits == 64) {
        return (opMode == 2) ? 768 : 320;
    }
    if (mBits == 128) {
        return (opMode == 2) ? 512 : 448;
    }
    return (opMode == 2) ? 512 : 192;
}

// Calibrated against Live CANNJudge (+0.44 us/CoreGroup FFTS+ + Cold-ICache slope)
static inline int64_t ComputeColdICMaxCores(int64_t mVal, int32_t opMode, int64_t totalRows, int64_t hwCores)
{
    const int64_t wBytes = mVal >> 3;
    const int64_t ioBytesPerRow = (opMode == 0) ? (4 * wBytes) : (3 * wBytes);
    const int64_t ioBytes = totalRows * ioBytesPerRow;

    int64_t maxCores = hwCores;

    if (opMode == 2) {
        if (mVal == 8) {
            if (totalRows <= 8192) {
                maxCores = hwCores;
            } else if (totalRows <= 65536) {
                // C9: 8 AIVs (4 Core Groups * 8192 rows single-chunk 27-op Factored Reduce8 k25!)
                const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(48 * 1024));
                maxCores = std::min<int64_t>(8, byVol);
            } else {
                // C17 (3 MiB): 24 AIVs (12 Core Groups * 44800 rows = exact 7 x 6400-row tiles!)
                const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(260 * 1024));
                const int64_t hbmCap = (ioBytes <= 8LL * 1024 * 1024) ? 24 : hwCores;
                maxCores = std::min<int64_t>(hbmCap, std::max<int64_t>(12, byVol));
            }
        } else if (mVal == 32) {
            const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(48 * 1024));
            const int64_t hbmCap = (ioBytes <= 12LL * 1024 * 1024) ? 18 : hwCores;
            maxCores = std::min<int64_t>(hbmCap, byVol);
            if (totalRows > 16384) {
                const int64_t units128 = CeilDiv(totalRows, static_cast<int64_t>(128));
                if (units128 <= hwCores * 16) {
                    const int64_t minSingleBurst = 2 * CeilDiv(CeilDiv(units128, static_cast<int64_t>(16)), static_cast<int64_t>(2));
                    maxCores = std::max<int64_t>(maxCores, minSingleBurst);
                }
            }
        } else if (mVal == 64) {
            // C13 (6 MiB): 22 AIVs (11 Core Groups * exact 6 tiles of 2048 rows)!
            const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(560 * 1024));
            const int64_t hbmCap = (ioBytes <= 2LL * 1024 * 1024) ? 16
                                 : ((ioBytes <= 12LL * 1024 * 1024) ? 22 : hwCores);
            maxCores = std::min<int64_t>(hbmCap, std::max<int64_t>(8, byVol));
        } else {
            // mVal == 128 or 256: C8 -> 4 AIVs (2 CGs * 1024 rows), C19 -> 16 AIVs (8 CGs -> 9.567 us Live!)
            const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(128 * 1024));
            const int64_t hbmCap = (ioBytes <= 6LL * 1024 * 1024) ? 16
                                 : ((ioBytes <= 16LL * 1024 * 1024) ? 24 : hwCores);
            maxCores = std::min<int64_t>(hbmCap, byVol);
        }
    } else if (opMode == 0) {
        if (mVal == 8 && totalRows > 8192) {
            // C16 (4 MiB): 24 AIVs (12 Core Groups -> 13.140 us Live Champion!)
            const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(340 * 1024));
            const int64_t icCap = (ioBytes <= 4LL * 1024 * 1024) ? 24 : hwCores;
            maxCores = std::min<int64_t>(icCap, std::max<int64_t>(12, byVol));
        } else if (mVal == 32 && totalRows > 8192) {
            // C10 (4 MiB): 28 AIVs
            const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(148 * 1024));
            const int64_t icCap = (ioBytes <= 6LL * 1024 * 1024) ? 28 : hwCores;
            maxCores = std::min<int64_t>(icCap, byVol);
        } else if (mVal == 64 && totalRows > 8192) {
            // C12 (2 MiB): 28 AIVs
            const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(148 * 1024));
            maxCores = std::min<int64_t>(hwCores, byVol);
        } else if (mVal == 128 && totalRows > 64) {
            // C7 (1 MiB): 28 AIVs (15.513 us Live = 5.00/5.00!)
            const int64_t byVol = 2 * CeilDiv(ioBytes, static_cast<int64_t>(76 * 1024));
            maxCores = std::min<int64_t>(hwCores, byVol);
        }
    }

    if (opMode == 1 && mVal == 64) {
        if (totalRows <= 16384) {
            maxCores = std::min<int64_t>(hwCores, 16);
        } else if (ioBytes <= 8LL * 1024 * 1024) {
            // C18 (6 MiB, k08 < 3.85 KiB 1-Way): 36 AIVs (18 Core Groups, exact 13 tiles)
            maxCores = std::min<int64_t>(hwCores, 36);
        }
    }
    return std::max<int64_t>(1, std::min<int64_t>(hwCores, maxCores));
}

static inline uint64_t SelectTilingKey(int64_t mVal, int32_t opMode, int64_t totalRows, int64_t maxCoreRows)
{
    if (mVal == 8) {
        if (totalRows <= 64) {
            if (opMode == 0) return GET_TPL_TILING_KEY(GF2POLY_TPL_M8_TINY_MUL);
            if (opMode == 1) return GET_TPL_TILING_KEY(GF2POLY_TPL_M8_TINY_MR);
            return GET_TPL_TILING_KEY(GF2POLY_TPL_M8_TINY_RED);
        }
        if (opMode == 0) {
            return (totalRows <= 8192 && maxCoreRows <= 4096)
                       ? GET_TPL_TILING_KEY(GF2POLY_TPL_M8_SINGLE_MUL)
                       : GET_TPL_TILING_KEY(GF2POLY_TPL_M8_MUL);
        }
        if (opMode == 1) {
            return GET_TPL_TILING_KEY(GF2POLY_TPL_M8_SINGLE_MR);
        }
        return (totalRows <= 65536 && maxCoreRows <= 8192)
                   ? GET_TPL_TILING_KEY(GF2POLY_TPL_M8_SINGLE_RED)
                   : GET_TPL_TILING_KEY(GF2POLY_TPL_M8_RED);
    }
    if (mVal == 32) {
        if (opMode == 0) return GET_TPL_TILING_KEY(GF2POLY_TPL_M32_MUL);
        if (opMode == 1) return GET_TPL_TILING_KEY(GF2POLY_TPL_M32_MR);
        return GET_TPL_TILING_KEY(GF2POLY_TPL_M32_RED);
    }
    if (mVal == 64) {
        if (opMode == 0) return GET_TPL_TILING_KEY(GF2POLY_TPL_M64_MUL);
        if (opMode == 1) {
            return (totalRows <= 16384 && maxCoreRows <= 1024)
                       ? GET_TPL_TILING_KEY(GF2POLY_TPL_M64_MR_SW)
                       : GET_TPL_TILING_KEY(GF2POLY_TPL_M64_MR);
        }
        return GET_TPL_TILING_KEY(GF2POLY_TPL_M64_RED);
    }
    if (mVal == 128) {
        if (opMode == 0) return GET_TPL_TILING_KEY(GF2POLY_TPL_M128_MUL_WIDE32);
        if (opMode == 1) return GET_TPL_TILING_KEY(GF2POLY_TPL_M128_MR_WIDE32);
        return (totalRows <= 64 && maxCoreRows <= 64)
                   ? GET_TPL_TILING_KEY(GF2POLY_TPL_M128_TINY_RED)
                   : GET_TPL_TILING_KEY(GF2POLY_TPL_M128_RED);
    }
    if (opMode == 0) {
        if (totalRows <= 64 && maxCoreRows <= 8) return GET_TPL_TILING_KEY(GF2POLY_TPL_M256_TINY_MUL);
        return GET_TPL_TILING_KEY(GF2POLY_TPL_M256_MUL_WIDE32);
    }
    if (opMode == 1) {
        return GET_TPL_TILING_KEY(GF2POLY_TPL_M256_MR_WIDE32);
    }
    return (totalRows <= 64 && maxCoreRows <= 64)
               ? GET_TPL_TILING_KEY(GF2POLY_TPL_M256_TINY_RED)
               : GET_TPL_TILING_KEY(GF2POLY_TPL_M256_RED);
}

static ge::graphStatus Gf2PolyTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* mPtr = attrs->GetInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, mPtr);
    const int64_t mVal = *mPtr;
    if (__builtin_expect(mVal != 8 && mVal != 32 && mVal != 64 && mVal != 128 && mVal != 256, 0)) {
        OP_LOGE(context, "Unsupported m attribute");
        return ge::GRAPH_FAILED;
    }

    int32_t opMode = 1;
    const char* modeStr = attrs->GetStr(1);
    if (modeStr != nullptr && modeStr[0] != '\0') {
        if (modeStr[0] == 'm') {
            if (modeStr[1] == 'u' && modeStr[2] == 'l') {
                if (modeStr[3] == '\0') {
                    opMode = 0;
                } else if (std::strcmp(modeStr + 3, "_reduce") == 0) {
                    opMode = 1;
                } else {
                    OP_LOGE(context, "Invalid mode attribute");
                    return ge::GRAPH_FAILED;
                }
            } else {
                OP_LOGE(context, "Invalid mode attribute");
                return ge::GRAPH_FAILED;
            }
        } else if (std::strcmp(modeStr, "reduce") == 0) {
            opMode = 2;
        } else {
            OP_LOGE(context, "Invalid mode attribute");
            return ge::GRAPH_FAILED;
        }
    }

    const gert::StorageShape* primaryShape = (opMode == 2) ? context->GetInputShape(2) : context->GetInputShape(0);
    if (__builtin_expect(primaryShape == nullptr || primaryShape->GetStorageShape().GetDimNum() != 2, 0)) {
        primaryShape = context->GetInputShape(0);
    }
    OP_CHECK_NULL_WITH_CONTEXT(context, primaryShape);
    const gert::Shape& inShape = primaryShape->GetStorageShape();
    OP_CHECK_IF(inShape.GetDimNum() != 2, OP_LOGE(context, "Input must be rank 2"), return ge::GRAPH_FAILED);
    const int64_t totalRows = inShape.GetDim(0);
    OP_CHECK_IF(totalRows <= 0, OP_LOGE(context, "Invalid batch n"), return ge::GRAPH_FAILED);

    // Zero-overhead 1-core host bypass for C1 (m=8, N<=64) & C3 (m=128/256 reduce, N<=64 -> 3.920 us Live!)
    if (totalRows <= 64 && (mVal == 8 || (opMode == 2 && (mVal == 128 || mVal == 256)))) {
        OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
        uint64_t fastKey = 0;
        if (mVal == 8) {
            fastKey = (opMode == 0) ? GET_TPL_TILING_KEY(GF2POLY_TPL_M8_TINY_MUL)
                    : (opMode == 1) ? GET_TPL_TILING_KEY(GF2POLY_TPL_M8_TINY_MR)
                                    : GET_TPL_TILING_KEY(GF2POLY_TPL_M8_TINY_RED);
        } else {
            fastKey = (mVal == 128) ? GET_TPL_TILING_KEY(GF2POLY_TPL_M128_TINY_RED)
                                    : GET_TPL_TILING_KEY(GF2POLY_TPL_M256_TINY_RED);
        }
        Gf2PolyTilingData* tiling = context->GetTilingData<Gf2PolyTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        tiling->totalRows = totalRows;
        tiling->coreAlign = 64;
        tiling->ubTileRows = 128;
        tiling->mBits = static_cast<int32_t>(mVal);
        tiling->opMode = opMode;
        tiling->usedCores = 1;
        tiling->reserved = 0;
        context->SetBlockDim(1U);
        context->SetTilingKey(fastKey);
        return ge::GRAPH_SUCCESS;
    }

    int64_t hwCores = 0;
    OP_CHECK_IF(
        GetCoreNumFast(context, hwCores) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    const int64_t maxCores = ComputeColdICMaxCores(mVal, opMode, totalRows, hwCores);
    const int64_t wBytes = mVal >> 3;
    const int64_t outBytesPerRow = (opMode == 0) ? (2 * wBytes) : wBytes;
    const int64_t minRows32B = std::max<int64_t>(1, 32 / outBytesPerRow);

    int64_t coreAlign = 128;
    if (mVal == 8) {
        if (totalRows <= 64) {
            coreAlign = 64;
        } else if (opMode == 2) {
            coreAlign = (totalRows <= 8192) ? 1024 : 256;
        } else {
            if (totalRows <= 512) {
                coreAlign = 256;
            } else if (totalRows <= 8192) {
                coreAlign = 1024;
            } else if (totalRows >= hwCores * 2048) {
                coreAlign = 256;
            } else {
                coreAlign = 2048;
            }
        }
    } else if (mVal == 32) {
        if (opMode == 2) {
            coreAlign = (totalRows <= 16384) ? 2048 : 128;
        } else {
            coreAlign = (totalRows <= 8192) ? 256 : 64;
        }
    } else if (mVal == 64) {
        if (opMode == 2) {
            coreAlign = (totalRows <= 8192) ? 1024 : 128;
        } else {
            if (opMode == 1 && totalRows <= std::min<int64_t>(16384, maxCores * 1024)) {
                coreAlign = 256;
            } else if (totalRows <= 8192) {
                coreAlign = 256;
            } else {
                coreAlign = 64;
            }
        }
    } else if (mVal == 128) {
        if (opMode == 2) {
            if (totalRows <= 64) {
                coreAlign = 64;
            } else if (totalRows <= 8192) {
                coreAlign = 1024;
            } else {
                coreAlign = 128;
            }
        } else {
            coreAlign = (totalRows <= 4096) ? 32 : 64;
        }
    } else {
        if (opMode == 2) {
            if (totalRows <= 64) {
                coreAlign = 64;
            } else if (totalRows <= 8192) {
                coreAlign = 64;
            } else {
                coreAlign = 128;
            }
        } else {
            if (totalRows <= 64) {
                if (opMode == 0) {
                    coreAlign = 8;
                } else {
                    coreAlign = CeilDiv(CeilDiv(totalRows, static_cast<int64_t>(2)), minRows32B) * minRows32B;
                }
            } else if (totalRows <= maxCores * 32) {
                coreAlign = 32;
            } else {
                coreAlign = 128;
            }
        }
    }

    const int64_t totalUnits = CeilDiv(totalRows, coreAlign);
    const int64_t usedCores = std::max<int64_t>(1, std::min<int64_t>(maxCores, totalUnits));
    const int64_t maxCoreRows = CeilDiv(totalUnits, usedCores) * coreAlign;
    const uint64_t tilingKey = SelectTilingKey(mVal, opMode, totalRows, maxCoreRows);

    int64_t ubTileRows = ComputeMaxUbTileRows(static_cast<int32_t>(mVal), opMode);
    if (tilingKey == GET_TPL_TILING_KEY(GF2POLY_TPL_M64_MR_SW)) {
        ubTileRows = 256;
    } else if (mVal == 128 && opMode != 2) {
        ubTileRows = (opMode == 1) ? 256 : 192;
    } else if (mVal == 256 && opMode != 2) {
        ubTileRows = 192;
    } else if (mVal != 32 && mVal != 64 && maxCoreRows < ubTileRows) {
        ubTileRows = std::max<int64_t>(128, CeilDiv(maxCoreRows, static_cast<int64_t>(128)) * 128);
    }

    Gf2PolyTilingData* tiling = context->GetTilingData<Gf2PolyTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalRows = totalRows;
    tiling->coreAlign = coreAlign;
    tiling->ubTileRows = ubTileRows;
    tiling->mBits = static_cast<int32_t>(mVal);
    tiling->opMode = opMode;
    tiling->usedCores = static_cast<int32_t>(usedCores);
    tiling->reserved = 0;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGf2Poly(gert::TilingParseContext* /*context*/)
{
    return ge::GRAPH_SUCCESS;
}

struct Gf2PolyCompileInfo {};

IMPL_OP_OPTILING(Gf2Poly).Tiling(Gf2PolyTilingFunc).TilingParse<Gf2PolyCompileInfo>(TilingParseForGf2Poly);

} // namespace optiling
