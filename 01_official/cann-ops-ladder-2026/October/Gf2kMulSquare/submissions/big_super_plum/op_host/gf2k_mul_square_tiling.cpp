/*!
 * \file gf2k_mul_square_tiling.cpp
 * \brief Gf2kMulSquare operator host tiling implementation
 */

#include <algorithm>
#include <cstring>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gf2k_mul_square_tiling_data.h"
#include "../op_kernel/gf2k_mul_square_tiling_key.h"

namespace optiling {

static ge::graphStatus Gf2kMulSquareTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* aShape = context->GetInputShape(0);
    const gert::StorageShape* bShape = context->GetInputShape(1);
    if (aShape == nullptr || bShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& aStorage = aShape->GetStorageShape();
    const auto& bStorage = bShape->GetStorageShape();
    if (aStorage.GetDimNum() != 2 || bStorage.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetInt(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t k = *attrs->GetInt(0);
    if (k != 8 && k != 128) {
        return ge::GRAPH_FAILED;
    }
    const int64_t w = k / 8;

    const char* opStr = attrs->GetStr(1);
    int32_t isSquare = 0;
    if (opStr == nullptr || opStr[0] == '\0' || std::strcmp(opStr, "mul") == 0) {
        isSquare = 0;
    } else if (std::strcmp(opStr, "square") == 0) {
        isSquare = 1;
    } else {
        return ge::GRAPH_FAILED;
    }

    const int64_t n = aStorage.GetDim(0);
    if (n <= 0 || n > (1LL << 20)) {
        return ge::GRAPH_FAILED;
    }
    if (aStorage.GetDim(1) != w || bStorage.GetDim(0) != n || bStorage.GetDim(1) != w) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const int64_t availableAiv = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (availableAiv < 1 || ubSize < 32768) {
        return ge::GRAPH_FAILED;
    }

    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;

    Gf2kMulSquareTilingData* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t scalarLimit = 256;
    if (k == 128 && isSquare == 0) {
        scalarLimit = 8;
    } else if (k == 128 && isSquare != 0) {
        scalarLimit = 8;
    }

    uint32_t schMode = 0;
    int64_t rowAlign = 32;
    int64_t minRowsPerCore = 32;
    int64_t maxCores = availableAiv;

    if (n <= scalarLimit) {
        schMode = 0;
        if (k == 8) {
            rowAlign = 32;
            minRowsPerCore = 32;
            maxCores = std::min<int64_t>(availableAiv, 8);
        } else if (isSquare != 0) {
            rowAlign = 2;
            minRowsPerCore = 2;
            maxCores = std::min<int64_t>(availableAiv, 4);
        } else if (n <= 4) {
            rowAlign = 1;
            minRowsPerCore = 1;
            maxCores = std::min<int64_t>(availableAiv, 4);
        } else {
            rowAlign = 2;
            minRowsPerCore = 2;
            maxCores = std::min<int64_t>(availableAiv, 4);
        }
    } else if (k == 8) {
        rowAlign = n >= (1LL << 19) ? 4096 : 512;
        if (isSquare != 0) {
            maxCores = std::min<int64_t>(availableAiv, 20);
            minRowsPerCore = 4096;
        } else {
            maxCores = std::min<int64_t>(availableAiv, 20);
            minRowsPerCore = 1024;
        }
    } else if (isSquare != 0) {
        if (n <= 64) {
            rowAlign = 32;
            minRowsPerCore = 32;
            maxCores = std::min<int64_t>(availableAiv, 2);
        } else if (n <= 256) {
            rowAlign = 128;
            minRowsPerCore = 128;
            maxCores = std::min<int64_t>(availableAiv, 2);
        } else if (n <= 98304) {
            rowAlign = 128;
            minRowsPerCore = 128;
            maxCores = std::min<int64_t>(availableAiv, 20);
        } else {
            rowAlign = 128;
            minRowsPerCore = 128;
            maxCores = availableAiv;
        }
    } else {
        rowAlign = 64;
        if (n > 16 && n <= 32 && (n + 1) / 2 <= availableAiv) {
            rowAlign = 2;
            minRowsPerCore = 2;
            maxCores = (n + 1) / 2;
        } else if (n <= 48) {
            rowAlign = 8;
            minRowsPerCore = 8;
            maxCores = std::min<int64_t>(availableAiv, 6);
        } else if (n <= 64) {
            minRowsPerCore = 64;
            maxCores = 1;
        } else if (n <= 4096) {
            minRowsPerCore = 64;
            maxCores = std::min<int64_t>(availableAiv, 16);
        } else {
            minRowsPerCore = 64;
        }
    }

    const int64_t maxUnits = std::max<int64_t>(1, (n + minRowsPerCore - 1) / minRowsPerCore);
    int64_t cores = std::min<int64_t>(maxCores, maxUnits);
    const int64_t rawPerCore = (n + cores - 1) / cores;
    const int64_t rowsPerCore = ((rawPerCore + rowAlign - 1) / rowAlign) * rowAlign;
    cores = (n + rowsPerCore - 1) / rowsPerCore;

    if (n <= scalarLimit) {
        if (k == 8) {
            schMode = (isSquare != 0) ? 11U : (n == 1 ? 14U : 0U);
        } else if (isSquare != 0) {
            schMode = 12U;
        } else if (rowsPerCore == 1) {
            schMode = 9U;
        } else {
            schMode = 10U;
        }
    } else if (k == 8) {
        if (isSquare != 0) {
            schMode = 1U;
        } else if (rowsPerCore <= 4096) {
            schMode = 8U;
        } else {
            schMode = 2U;
        }
    } else if (isSquare != 0) {
        schMode = (rowsPerCore <= 1664) ? 13U : 3U;
    } else {
        if (rowsPerCore <= 64) {
            schMode = 7U;
        } else if (rowsPerCore <= 256) {
            schMode = (rowsPerCore == 256 && n == cores * rowsPerCore) ? 15U : 4U;
        } else if (rowsPerCore <= 1024) {
            schMode = 6U;
        } else {
            schMode = 5U;
        }
    }

    if (n == cores * rowsPerCore) {
        if (schMode == 8U && rowsPerCore == 1024) {
            schMode = 16U;
        } else if (schMode == 8U && rowsPerCore == 4096) {
            schMode = 23U;
        } else if (schMode == 1U && rowsPerCore == 4096) {
            schMode = 17U;
        } else if (schMode == 13U && rowsPerCore == 1024) {
            schMode = 18U;
        }
    }

    if (schMode == 7U && rowsPerCore == 2) {
        schMode = 128U + static_cast<uint32_t>(n & 1);
    }

    // The tail alone needs dynamic bounds in these common multi-vector tile layouts.
    // The two tiny layouts encode every possible residue so even the last core can skip the GM read.
    if (schMode == 8U && rowsPerCore == 7 * 512) {
        schMode = 19U;
    } else if (schMode == 13U && rowsPerCore == 7 * 128) {
        schMode = 20U;
    } else if (schMode == 1U && rowsPerCore == 13 * 1024) {
        schMode = 21U;
    } else if (schMode == 3U && rowsPerCore == 2 * 1664) {
        schMode = 22U;
    } else if (schMode == 7U && rowsPerCore == 8) {
        schMode = 24U + static_cast<uint32_t>((n - 1) % 8);
    } else if (schMode == 13U && rowsPerCore == 32) {
        schMode = 32U + static_cast<uint32_t>((n - 1) % 32);
    }

    // If the final tile ends at (or just before) a power-of-two transfer
    // boundary, its exact length is implicit in blockDim, stride and the key.
    // All other tails keep the general bounds-checked path above.
    if (schMode >= 19U && schMode <= 22U) {
        const uint32_t quantum = schMode == 19U ? 4096U : schMode == 20U ? 1024U :
                                 schMode == 21U ? 16384U : 4096U;
        const uint32_t trim = (0U - static_cast<uint32_t>(n)) & (quantum - 1U);
        if (trim < 4U) schMode = 64U + (schMode - 19U) * 4U + trim;
    }

    // A 128 Kirow slab is 2 MiB of GF128 data. Encode the slab count
    // and the optional single-row tail residue instead of loading GM tiling.
    if (schMode == 2U || schMode == 1U || schMode == 5U) {
        constexpr uint32_t slab = 1U << 17;
        const uint32_t rn = static_cast<uint32_t>(n);
        const uint32_t slabs = (rn + slab - 1U) / slab;
        const uint32_t trim = slabs * slab - rn;
        if (slabs >= 1U && slabs <= 8U && trim <= 1U) {
            const uint32_t kind = schMode == 2U ? 0U : schMode == 1U ? 1U : 2U;
            schMode = 80U + kind * 16U + (slabs - 1U) * 2U + trim;
        }
    }

    tiling->n = n;
    tiling->coreNum = cores;
    tiling->rowsPerCore = rowsPerCore;
    tiling->k = static_cast<int32_t>(k);
    tiling->isSquare = isSquare;

    context->SetBlockDim(static_cast<uint32_t>(cores));
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGf2kMulSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct Gf2kMulSquareCompileInfo {};

IMPL_OP_OPTILING(Gf2kMulSquare).Tiling(Gf2kMulSquareTilingFunc).TilingParse<Gf2kMulSquareCompileInfo>(TilingParseForGf2kMulSquare);

} // namespace optiling
