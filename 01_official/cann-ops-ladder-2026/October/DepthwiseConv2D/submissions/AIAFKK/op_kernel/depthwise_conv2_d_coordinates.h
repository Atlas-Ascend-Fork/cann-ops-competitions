/*!
 * \file depthwise_conv2_d_coordinates.h
 * \brief 设备端坐标、环形缓存与有效采样区间计算。区间采用左闭右开表示。
 */

#ifndef DEPTHWISE_CONV2_D_COORDINATES_H
#define DEPTHWISE_CONV2_D_COORDINATES_H
#include <cstdint>
#ifndef DW_COORD_DEVICE
#define DW_COORD_DEVICE
#endif
namespace depthwise
{
// 由输出尺寸公式可知，实际坐标落在[-pad, pad+extent-1]内。
// extent<=1024，所以正坐标小于2^64，负坐标取模后至少为2^63。
// 模2^64计算后与extent比较可精确判定有效坐标，避免有符号溢出和设备端128位整数。
DW_COORD_DEVICE inline uint64_t Coordinate(int64_t output, int64_t stride, int64_t tap, int64_t dilation, int64_t pad)
{
    return uint64_t(output) * uint64_t(stride) + uint64_t(tap) * uint64_t(dilation) - uint64_t(pad);
}

// head在环长内，offset至多等于环长；卷积行段至多跨越一次环末。
DW_COORD_DEVICE inline int64_t RingSlot(int64_t head, int64_t offset, int64_t capacity)
{
    const int64_t slot = head + offset;
    return slot < capacity ? slot : slot - capacity;
}

struct RingSpan {
    int64_t slot, rows;
};

DW_COORD_DEVICE inline RingSpan RingFirstSpan(int64_t head, int64_t tapOffset, int64_t capacity, int64_t outputRows)
{
    const int64_t slot = RingSlot(head, tapOffset, capacity);
    const int64_t contiguous = capacity - slot;
    return {slot, outputRows < contiguous ? outputRows : contiguous};
}

struct ContiguousRange {
    uint32_t begin = 0, end = 0;
    uint64_t input = 0;
};

// 单位步长的连续片段：负起点只有其绝对值小于片段长度时才可能与输入相交。
DW_COORD_DEVICE inline ContiguousRange ClipContiguous(uint64_t base, uint64_t extent, uint32_t count)
{
    ContiguousRange range{};
    if (base < extent) {
        range.input = base;
        range.end = static_cast<uint32_t>(extent - base < count ? extent - base : count);
    } else {
        const uint64_t left = uint64_t(0) - base;
        if (left >= count)
            return range;
        range.begin = static_cast<uint32_t>(left);
        range.end = static_cast<uint32_t>(left + extent < count ? left + extent : count);
    }
    return range;
}

// 正步长的有效窗口保持连续，所有除法先在uint64中完成，避免ceil加法溢出。
DW_COORD_DEVICE inline ContiguousRange ClipStrided(uint64_t base, uint64_t extent, uint32_t count, uint64_t step)
{
    ContiguousRange range{};
    uint64_t first = 0, input = base;
    if (base >= extent) {
        const uint64_t distance = uint64_t(0) - base;
        first = distance / step + (distance % step != 0);
        if (first >= count)
            return range;
        input = base + first * step;
        if (input >= extent)
            return range;
    }
    const uint64_t end = first + (extent - 1 - input) / step + 1;
    range.begin = static_cast<uint32_t>(first);
    range.end = static_cast<uint32_t>(end < count ? end : count);
    range.input = input;
    return range;
}
}

#undef DW_COORD_DEVICE
#endif
