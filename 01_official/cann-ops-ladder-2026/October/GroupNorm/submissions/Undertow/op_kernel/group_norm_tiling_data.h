#ifndef GROUP_NORM_TILING_DATA_H
#define GROUP_NORM_TILING_DATA_H
#include <stdint.h>
struct SmallGroupNormTilingData {
    uint32_t spatial,groupSize,groups,channelsPerGroup,totalGroups,tile;
    float epsilon,invGroupSize;
};
static_assert(sizeof(SmallGroupNormTilingData)==32);
struct ReplicatedGroupNormTilingData {
    uint8_t data[2*512];
};
struct GroupNormTilingData {
    uint64_t spatial;
    uint64_t groupSize;
    uint32_t groups;
    uint32_t channelsPerGroup;
    uint32_t totalGroups;
    uint32_t blocks;
    uint32_t tile;
    uint32_t resident;
    uint32_t parts;
    uint32_t batchRows;
    uint32_t channelTile;
    uint32_t flags;
    float epsilon;
    float invGroupSize;
};
#endif
