#ifndef GF2K_MUL_SQUARE_TAIL_H
#define GF2K_MUL_SQUARE_TAIL_H

#include "kernel_operator.h"

namespace NsGf2kMulSquare {

__aicore__ inline AscendC::DataCopyPadExtParams<uint8_t> ZeroDmaPadding(uint32_t validBytes)
{
    constexpr uint32_t alignment = 32U;
    const auto right = static_cast<uint8_t>((alignment - validBytes % alignment) % alignment);
    return {true, 0U, right, 0U};
}

// The DMA initializes through a 32-byte boundary. Initialize the remaining
// whole blocks before processing a wider vector tile.
template <bool WithOther = false>
__aicore__ inline void ClearVectorTail(AscendC::LocalTensor<uint8_t> input,
    uint32_t validBytes, uint32_t vectorBytes, uint32_t otherOffset = 0U)
{
    constexpr uint32_t alignment = 32U;
    const uint32_t dmaBytes = (validBytes + alignment - 1U) / alignment * alignment;
    if (dmaBytes < vectorBytes) {
        const uint32_t words = (vectorBytes - dmaBytes) / sizeof(int16_t);
        AscendC::Duplicate(input[dmaBytes].ReinterpretCast<int16_t>(), int16_t{0}, words);
        if constexpr (WithOther) {
            AscendC::Duplicate(input[otherOffset + dmaBytes].ReinterpretCast<int16_t>(), int16_t{0}, words);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
}

} // namespace NsGf2kMulSquare

#endif
