/*!
 * \file bit_plane_transform.cpp
 * \brief BitPlaneTransform operator kernel entry point
 */

#include "bit_plane_transform.h"

template <uint32_t schMode>
__global__ __aicore__ void bit_plane_transform(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BitPlaneTransformArgs);
    (void)workspace;
    if constexpr (schMode>=338U && schMode<=347U) {
        constexpr uint32_t t=schMode-338U,ci=t%5U,c=ci==0U?1U:(2U<<ci);
        NsBitPlaneTransform::RunShortExact<c,(t>=5U),1U>(x,y);
    } else if constexpr (schMode>=282U && schMode<=337U) {
        constexpr uint32_t t=schMode-282U, c=4U<<(t%4U), pv=17U+2U*(t/8U);
        NsBitPlaneTransform::RunBalancedFixed<c,(t%8U)>=4U,pv>(x,y,tiling);
    } else if constexpr (schMode >= 142U && schMode <= 281U) {
        constexpr bool even=schMode>=212U;
        constexpr uint32_t tag=schMode-(even ? 212U : 142U), ci=tag%5U;
        constexpr uint32_t c=ci==0U?1U:(2U<<ci), pv=(even ? 2U : 3U)+2U*(tag/10U);
        if constexpr (c!=1U || pv<=13U) {
            NsBitPlaneTransform::RunBalancedFixed<c,(tag%10U)>=5U,pv>(x,y,tiling);
        }
    } else if constexpr (schMode >= 32U && schMode <= 91U) {
        NsBitPlaneTransform::RunUniform<schMode>(x, y);
    } else {
        // The descriptor is one aligned scalar word; it does not need a UB DMA.
        const uint64_t w = *reinterpret_cast<__gm__ const uint64_t*>(tiling);
        const uint32_t last = static_cast<uint32_t>(w) & 0xfffffU;
        BitPlaneTransformTilingData td;
        td.n = last+1U;
        td.totalGroups = (last>>5U)+1U;
        td.groupsPerCore = static_cast<uint32_t>((w>>20U)&0x7fffU)+1U;
        td.packed = static_cast<uint32_t>(w>>35U);
        NsBitPlaneTransform::Run<schMode>(x, y, td);
    }
}
