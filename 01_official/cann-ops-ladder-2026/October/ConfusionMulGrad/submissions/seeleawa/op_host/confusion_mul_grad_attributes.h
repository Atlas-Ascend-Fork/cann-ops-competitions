#ifndef CMG_ATTRIBUTES_H
#define CMG_ATTRIBUTES_H

#include <cstddef>
#include <cstdint>

namespace cmg {

template <typename Attrs>
bool ReadAxes(const Attrs *attrs, uint32_t &axes)
{
    if (attrs == nullptr) return false;
    const auto *list = attrs->GetListInt(0);
    if (list == nullptr || list->GetSize() > 2) return false;
    axes = 0;
    const auto *values = static_cast<const int64_t *>(list->GetData());
    for (size_t i = 0; i < list->GetSize(); ++i) {
        const int64_t axis = values[i] < 0 ? values[i] + 2 : values[i];
        if (axis < 0 || axis >= 2) return false;
        const uint32_t bit = 1U << axis;
        if ((axes & bit) != 0) return false;
        axes |= bit;
    }
    if (axes == 0) axes = 3;
    return true;
}

} // namespace cmg
#endif
