/*!
 * \file top_k_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _TOPK_TILING_DATA_H_
#define _TOPK_TILING_DATA_H_

struct TopKCompactTilingData {
    // dim and k use 16 bits each; the upper 32 bits carry the row count.
    uint64_t geometry = 0;
};

struct TopKCompactAxisTilingData {
    // Single-row and one-row-per-AIV buckets only need the logical axis and k.
    uint32_t geometry = 0;
};

constexpr uint32_t PackTopKCompactAxisGeometry(
    uint32_t dimSize, uint32_t kValue)
{
    return (dimSize & 0xffffU) | ((kValue & 0xffffU) << 16U);
}

constexpr uint64_t PackTopKCompactGeometry(
    uint32_t dimSize, uint32_t totalRows, uint32_t kValue)
{
    return static_cast<uint64_t>(dimSize & 0xffffU) |
           (static_cast<uint64_t>(kValue & 0xffffU) << 16U) |
           (static_cast<uint64_t>(totalRows) << 32U);
}

// The int64 top-one capacity bucket needs the runtime axis length in addition
// to its row schedule.  Eight bits cover the axis bucket and 24 bits cover the
// per-AIV row span without expanding the compact tiling payload.
constexpr uint64_t PackTopKCompactCapacitySchedule(
    uint32_t dimSize, uint32_t totalRows, uint32_t rowsPerBlock)
{
    return static_cast<uint64_t>(dimSize & 0xffU) |
           (static_cast<uint64_t>(rowsPerBlock & 0xffffffU) << 8U) |
           (static_cast<uint64_t>(totalRows) << 32U);
}

struct TopKTilingData {
    TopKCompactTilingData compact{};
    int64_t totalNum = 0;     // 输入总元素数量
    int64_t outerSize = 1;    // dim 之前维度的乘积
    int64_t dimSize = 1;      // topk 所在维度长度
    int64_t innerSize = 1;    // dim 之后维度的乘积
    int64_t totalRows = 1;    // outerSize * innerSize
    int64_t kValue = 0;       // 输出在 dim 上的长度
    int64_t blockFactor = 1;  // 保留字段，兼容 UT/模板
    int64_t ubFactor = 0;     // 保留字段，兼容 UT/模板
    int64_t largest = 1;      // 是否取最大值(topK)
    int64_t sorted = 1;       // 是否返回排序后的结果
    int64_t useVectorTopK = 0;
    uint32_t vectorInner = 0;
    uint32_t vectorTmpBytes = 0;
    uint32_t vectorValueCount = 0;
    uint32_t vectorIndexCount = 0;
    alignas(8) uint8_t topkApiTiling[256] = {};
};

// The compiled op-parameter area carries a reusable 0..127 index vector for
// the float-128 capacity bucket. The trailing cache line isolates that DMA
// source from runtime-reserved tiling bytes.
struct TopKOpParaData {
    TopKTilingData generic{};
    alignas(32) int32_t float128Indices[128] = {};
    uint8_t tail[32] = {};
};
static_assert(sizeof(TopKOpParaData) == 928U, "unexpected TopK tiling-data size");
#endif
