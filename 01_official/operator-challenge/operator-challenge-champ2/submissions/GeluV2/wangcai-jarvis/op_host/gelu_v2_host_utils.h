#pragma once

#include <cstdint>
#include <limits>

namespace gelu_v2 {

inline bool CeilDiv(uint64_t value, uint64_t divisor, uint64_t *result)
{
    if (divisor == 0 || result == nullptr) {
        return false;
    }
    *result = value / divisor + static_cast<uint64_t>(value % divisor != 0);
    return true;
}

inline bool CheckedMultiply(uint64_t left, uint64_t right, uint64_t *result)
{
    if (result == nullptr ||
        (left != 0 && right > std::numeric_limits<uint64_t>::max() / left)) {
        return false;
    }
    *result = left * right;
    return true;
}

template <typename DimAt>
inline bool ElementCount(uint32_t rank, DimAt dimAt, uint64_t *result)
{
    if (result == nullptr) {
        return false;
    }
    uint64_t count = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        const int64_t dim = dimAt(i);
        if (dim < 0 ||
            !CheckedMultiply(count, static_cast<uint64_t>(dim), &count)) {
            return false;
        }
    }
    *result = count;
    return true;
}

inline bool BlockRange(uint64_t length, uint64_t blockLength, uint64_t blockIndex,
                       uint64_t *offset, uint64_t *count)
{
    if (offset == nullptr || count == nullptr ||
        !CheckedMultiply(blockIndex, blockLength, offset)) {
        return false;
    }
    if (*offset >= length) {
        *count = 0;
        return true;
    }
    const uint64_t remaining = length - *offset;
    *count = remaining < blockLength ? remaining : blockLength;
    return true;
}

}  // namespace gelu_v2
