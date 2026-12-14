#pragma once
#include <cstdint>

struct TraceTilingData {
    uint32_t length;
    uint32_t stride;
};

namespace trace_key
{
constexpr uint32_t Serial = 5, Copy = 0, Prefetch = 2, ParallelRows = 3, ParallelResidues = 4;
constexpr uint32_t Tiny = 1, ShortPower = 12, MediumPower = 16, LargePower = 44;
} // namespace trace_key
