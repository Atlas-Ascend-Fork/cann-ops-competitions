/*!
 * \file bit_plane_transform_tiling.cpp
 * \brief BitPlaneTransform operator host tiling implementation (V97)
 */

#include <algorithm>
#include <cstring>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/bit_plane_transform_tiling_data.h"
#include "../op_kernel/bit_plane_transform_tiling_key.h"

namespace optiling {

static inline int32_t CToIdx(int64_t c)
{
    switch (c) {
        case 1: return 0;
        case 4: return 1;
        case 8: return 2;
        case 16: return 3;
        case 32: return 4;
        default: return -1;
    }
}

static ge::graphStatus BitPlaneTransformTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& xStorage = xShape->GetStorageShape();

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* dirStr = (attrs != nullptr) ? attrs->GetStr(0) : nullptr;
    const int64_t* nPtr = (attrs != nullptr) ? attrs->GetInt(1) : nullptr;
    const int64_t nAttr = (nPtr != nullptr) ? *nPtr : -1;

    int32_t isInverse = 0;
    if (dirStr == nullptr || dirStr[0] == '\0' || std::strcmp(dirStr, "transpose") == 0) {
        isInverse = 0;
    } else if (std::strcmp(dirStr, "inverse") == 0) {
        isInverse = 1;
    } else {
        return ge::GRAPH_FAILED;
    }

    constexpr int64_t MAX_N = (1LL << 20);
    int64_t n = 0;
    int64_t c = 0;
    int64_t totalGroups = 0;

    if (isInverse == 0) {
        if (nAttr != -1 || xStorage.GetDimNum() != 2) {
            return ge::GRAPH_FAILED;
        }
        n = xStorage.GetDim(0);
        c = xStorage.GetDim(1);
        if (n < 1 || n > MAX_N || CToIdx(c) < 0) {
            return ge::GRAPH_FAILED;
        }
        totalGroups = (n + 31) / 32;
    } else {
        if (nAttr < 1 || nAttr > MAX_N || xStorage.GetDimNum() != 3) {
            return ge::GRAPH_FAILED;
        }
        n = nAttr;
        totalGroups = (n + 31) / 32;
        const int64_t g = xStorage.GetDim(0);
        const int64_t q = xStorage.GetDim(1);
        const int64_t four = xStorage.GetDim(2);
        if (g != totalGroups || four != 4 || (q % 8) != 0) {
            return ge::GRAPH_FAILED;
        }
        c = q / 8;
        if (CToIdx(c) < 0) {
            return ge::GRAPH_FAILED;
        }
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

    auto* tiling = context->GetTilingData<BitPlaneTransformArgs>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t totalGroupBytes = totalGroups * 32LL * c;
    const int32_t cIdx = CToIdx(c);

    uint32_t schMode = 0;
    int64_t cores = 1;
    int64_t groupsPerCore = totalGroups;
    int32_t tilePV = 1;

    if (c == 1 && n <= 32) {
        schMode = (isInverse != 0) ? 1U : 0U;
        cores = 1;
        groupsPerCore = totalGroups;
        tilePV = 1;
    } else {
        const int64_t gAlign = std::max<int64_t>(1, 512 / (32 * c));
        const int64_t minCoreBytes = (totalGroupBytes > 4096 && totalGroupBytes <= 16384) ? 1024 : 2048;
        int64_t maxCores = availableAiv;
        if (totalGroupBytes <= 2048) {
            maxCores = 1;
        } else if (totalGroupBytes <= 4LL * 1024 * 1024) {
            // Avoid filling a second vector-core cluster for mid-sized streams.
            maxCores = std::min<int64_t>(availableAiv, 20);
        }

        // On medium tensors, open additional workers only if one large UB
        // resident shard per worker can replace a multi-transfer stream.
        if ((c==4 || c==8 || c==16) && totalGroupBytes>20LL*29*2048 && totalGroupBytes<=availableAiv*29LL*2048) {
            const int64_t singleWave=(totalGroupBytes+49151)/49152;
            maxCores=std::min<int64_t>(availableAiv,std::max<int64_t>(maxCores,singleWave));
        }

        const int64_t maxByBytes = (totalGroupBytes > 16384 && totalGroupBytes <= 40960)
            ? ((totalGroupBytes + 2047) / 2048)
            : std::max<int64_t>(1, totalGroupBytes / minCoreBytes);
        const int64_t totalBlocks = (totalGroups + gAlign - 1) / gAlign;
        const int64_t reqCores = std::min<int64_t>(maxCores, std::min<int64_t>(maxByBytes, totalBlocks));
        const int64_t rawPerCore = (totalGroups + reqCores - 1) / reqCores;
        groupsPerCore = ((rawPerCore + gAlign - 1) / gAlign) * gAlign;
        cores = (totalGroups + groupsPerCore - 1) / groupsPerCore;

        const int64_t maxCoreGroups = std::min<int64_t>(totalGroups, groupsPerCore);
        const int64_t coreBytes = maxCoreGroups * 32LL * c;
        const int64_t corePV = (coreBytes + 2047) / 2048;
        const int64_t oneShotLimit = c==1 ? 13 : ((c==4 || c==8 || c==16) ? 29 : 15);
        if (corePV <= oneShotLimit) {
            schMode = static_cast<uint32_t>((isInverse != 0 ? 7 : 2) + cIdx);
            tilePV = static_cast<int32_t>(corePV>15 ? (corePV|1LL) : BptOneShotPV(c,isInverse!=0,corePV));
            if (corePV == 1) {
                schMode += 20U;
            }
        } else {
            // Minimize the longest worker's padded vector work and DMA setup.
            // The viable choices all satisfy the compile-time UB bank bounds.
            if(c==16 && isInverse){
                // Seven units retain the original duplex path; the four wider
                // keys map to 10/12/14/16 units for an integral eight-group pack.
                constexpr int32_t startup[]={2880,2700,3140,3140,3540};
                constexpr int32_t work[]={1930,2400,2710,2940,3330};
                int64_t best=INT64_MAX;cores=reqCores;
                for(int32_t p=7;p<=15;p+=2){
                    const int64_t actual=p==7?7:p+1,tile=2048LL*actual;
                    const int64_t tiles=(totalGroupBytes+tile-1)/tile,waves=(tiles+cores-1)/cores;
                    int64_t cost=startup[(p-7)/2]+waves*work[(p-7)/2];
                    if(actual==16 && totalGroupBytes>=2*cores*tile){
                        const int64_t units=(totalGroups+7)/8,peak=(units+cores-1)/cores,waste=(8-peak%8)%8;
                        if(waste>=3){cost-=waste*416-700;}
                    }
                    if(cost<=best){best=cost;tilePV=p;}
                }
                const int64_t tile=2048LL*(tilePV==7?7:tilePV+1);
                cores=std::min<int64_t>(cores,(totalGroupBytes+tile-1)/tile);
                schMode=92U+10U*static_cast<uint32_t>((tilePV-7)/2)+static_cast<uint32_t>(cIdx)+5U;
            }else{
            int64_t bestCost=INT64_MAX;
            const int32_t largest=c==1 ? 9 : 15;
            cores=reqCores;
            for (int32_t pv=7; pv<=largest; pv+=2) {
                const int64_t tileBytes=2048LL*pv;
                const int64_t tiles=(totalGroupBytes+tileBytes-1)/tileBytes;
                const int64_t waves=(tiles+cores-1)/cores;
                const int64_t cost=waves*(pv+2);
                if (cost<=bestCost) { bestCost=cost; tilePV=pv; }
            }
            const bool contiguousWide=c==32 && totalGroupBytes>=8LL*1024*1024;
            const bool tripleForward=isInverse==0 && (c==4 || c==8 || c==16) && totalGroupBytes>=8LL*1024*1024;
            if (contiguousWide || tripleForward) {
                tilePV=15;
                if(tripleForward){
                    int64_t lowest=INT64_MAX;
                    for(int32_t p=9;p<=15;p+=2){const int64_t tiles=(coreBytes+2048LL*p-1)/(2048LL*p);
                        const int64_t cost=tiles*(p+2);if(cost<=lowest){lowest=cost;tilePV=p;}}
                }
                cores=(totalGroups+groupsPerCore-1)/groupsPerCore;
            } else {
                const int64_t extent=2048LL*tilePV;
                cores=std::min<int64_t>(cores,(totalGroupBytes+extent-1)/extent);
            }
            schMode=92U+10U*static_cast<uint32_t>((tilePV-7)/2)+static_cast<uint32_t>(cIdx)+(isInverse?5U:0U);
            }
        }
    }

    if (schMode >= 2U && schMode < 32U && (n % 32) == 0) {
        // Select a uniform grid only when the tile is exact and it keeps at
        // least three quarters of the otherwise available parallelism.
        for (uint32_t order=0U; order<6U; ++order) {
            const int64_t bytes=512LL << order;
            if (bytes < 32*c || totalGroupBytes % bytes != 0) { continue; }
            const int64_t blocks=totalGroupBytes/bytes;
            if (blocks > cores || blocks*4 < cores*3) { continue; }
            schMode=32U+10U*order+static_cast<uint32_t>(cIdx)+(isInverse ? 5U : 0U);
            groupsPerCore=bytes/(32*c); cores=blocks; break;
        }
    }
    if (schMode>=2U && schMode<=11U && tilePV>=2) {
        // Retain the core count and group interval calculated above. The key
        // specializes vector repeats but does not enlarge a worker's GM span.
        if (tilePV>15) {
            schMode=282U+8U*static_cast<uint32_t>((tilePV-17)/2)+static_cast<uint32_t>(cIdx-1)+(isInverse?4U:0U);
        } else {
            const uint32_t base=(tilePV&1)?142U+10U*static_cast<uint32_t>((tilePV-3)/2)
                                          :212U+10U*static_cast<uint32_t>((tilePV-2)/2);
            schMode=base+static_cast<uint32_t>(cIdx)+(isInverse?5U:0U);
        }
    }
    if (n==1) {
        cores=1; groupsPerCore=1; schMode=338U+static_cast<uint32_t>(cIdx)+(isInverse?5U:0U);
    }
    tiling->descriptor=static_cast<uint64_t>(n-1)
        | (static_cast<uint64_t>(groupsPerCore-1)<<20U)
        | (static_cast<uint64_t>(tilePV)<<35U);

    context->SetBlockDim(static_cast<uint32_t>(cores));
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBitPlaneTransform([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct BitPlaneTransformCompileInfo {};

IMPL_OP_OPTILING(BitPlaneTransform).Tiling(BitPlaneTransformTilingFunc).TilingParse<BitPlaneTransformCompileInfo>(TilingParseForBitPlaneTransform);

} // namespace optiling
