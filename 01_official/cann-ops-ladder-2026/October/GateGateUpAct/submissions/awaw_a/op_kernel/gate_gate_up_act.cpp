#if defined(__clang__)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "kernel_operator.h"
using namespace AscendC;

namespace {
template <typename PartMode>
__aicore__ __attribute__((always_inline)) inline void GateFactors(vector_f16 &sig1, vector_f16 &sig2, vector_f16 &exp2Half,
                                      vector_f16 negGate1, vector_f16 absGate2, vector_f32 one,
                                      vector_bool mask, vector_bool inputMask, PartMode part)
{
    vector_f32 exp1, exp2;
    vector_f16 rounded;
    vcvt(exp1, negGate1, inputMask, part, MODE_ZEROING);
    vcvt(exp2, absGate2, inputMask, part, MODE_ZEROING);
    vmuls(exp2, exp2, -1.702f, mask, MODE_ZEROING);
    vcvt(rounded, exp2, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
    vcvt(exp2, rounded, mask, PART_EVEN, MODE_ZEROING);
    vexp(exp1, exp1, mask, MODE_ZEROING);
    vexp(exp2, exp2, mask, MODE_ZEROING);
    vcvt(exp2Half, exp2, mask, ROUND_R, RS_DISABLE, part, MODE_ZEROING);
    vadds(exp1, exp1, 1.0f, mask, MODE_ZEROING);
    vadds(exp2, exp2, 1.0f, mask, MODE_ZEROING);
    vdiv(exp1, one, exp1, mask, MODE_ZEROING);
    vdiv(exp2, one, exp2, mask, MODE_ZEROING);
    vcvt(sig1, exp1, mask, ROUND_R, RS_DISABLE, part, MODE_ZEROING);
    vcvt(sig2, exp2, mask, ROUND_R, RS_DISABLE, part, MODE_ZEROING);
}

constexpr uint32_t VECTOR_LANES = 128;

__aicore__ __attribute__((always_inline)) inline void ComputePackedBlock(
    __ubuf__ half *dst, __ubuf__ half *gate1, __ubuf__ half *gate2, __ubuf__ half *up,
    vector_bool mask, vector_bool evenMask, vector_bool oddMask, vector_f32 one, vector_f16 oneHalf)
{
    vector_f16 g1, g2, projection;
    vlds(g1, gate1, 0, NORM);
    vlds(g2, gate2, 0, NORM);
    vlds(projection, up, 0, NORM);
    vector_bool negative;
    vcmps_lt(negative, g2, static_cast<half>(0), mask);

    vector_f16 negGate1, absGate2;
    vneg(negGate1, g1, mask, MODE_ZEROING);
    vabs(absGate2, g2, mask, MODE_ZEROING);

    // FP32 consumes one half of the packed register per pass. Combine
    // the rounded factors before the full-width FP16 arithmetic.
    vector_f16 s1Even, s2Even, expEven, s1Odd, s2Odd, expOdd;
    GateFactors(s1Even, s2Even, expEven, negGate1, absGate2, one, evenMask, mask, PART_EVEN);
    GateFactors(s1Odd, s2Odd, expOdd, negGate1, absGate2, one, oddMask, mask, PART_ODD);
    vor(s1Even, s1Even, s1Odd, mask, MODE_ZEROING);
    vor(s2Even, s2Even, s2Odd, mask, MODE_ZEROING);
    vor(expEven, expEven, expOdd, mask, MODE_ZEROING);
    vsel(expEven, expEven, oneHalf, negative);
    vmul(g1, g1, s1Even, mask, MODE_ZEROING);
    vmul(expEven, expEven, s2Even, mask, MODE_ZEROING);
    vmula(g1, expEven, g2, mask, MODE_ZEROING);
    vmul(g1, g1, projection, mask, MODE_ZEROING);
    vsts(g1, dst, 0, NORM_B16, mask);
}

__aicore__ inline void ComputeVector(__ubuf__ half *dst, __ubuf__ half *gate1,
                                     __ubuf__ half *gate2, __ubuf__ half *up, uint32_t count)
{
    const uint16_t fullRepeats = count / VECTOR_LANES;
    const uint32_t tail = count % VECTOR_LANES;
    if (fullRepeats != 0) {
        __VEC_SCOPE__ {
            const auto floatMask = pset_b32(PAT_ALL);
            const auto halfMask = pset_b16(PAT_ALL);
            vector_f32 one;
            vector_f16 oneHalf;
            vdup(one, 1.0f, floatMask, MODE_ZEROING);
            vdup(oneHalf, static_cast<half>(1), halfMask, MODE_ZEROING);
            for (uint16_t i = 0; i < fullRepeats; ++i) {
                const uint32_t offset = i * VECTOR_LANES;
                ComputePackedBlock(dst + offset, gate1 + offset, gate2 + offset, up + offset,
                                   halfMask, floatMask, floatMask, one, oneHalf);
            }
        }
    }
    if (tail != 0) {
        const uint32_t offset = fullRepeats * VECTOR_LANES;
        __VEC_SCOPE__ {
            uint32_t remaining = tail;
            uint32_t evenRemaining = (tail + 1) / 2;
            uint32_t oddRemaining = tail / 2;
            auto halfMask = plt_b16(remaining, POST_UPDATE);
            auto evenMask = plt_b32(evenRemaining, POST_UPDATE);
            auto oddMask = plt_b32(oddRemaining, POST_UPDATE);
            vector_f32 one;
            vector_f16 oneHalf;
            vdup(one, 1.0f, pset_b32(PAT_ALL), MODE_ZEROING);
            vdup(oneHalf, static_cast<half>(1), pset_b16(PAT_ALL), MODE_ZEROING);
            ComputePackedBlock(dst + offset, gate1 + offset, gate2 + offset, up + offset,
                               halfMask, evenMask, oddMask, one, oneHalf);
        }
    }
}
template <bool HasTail>
__aicore__ inline void ComputeScoped(__ubuf__ half *dst, __ubuf__ half *gate1,
                                    __ubuf__ half *gate2, __ubuf__ half *up,
                                    uint16_t fullRepeats, uint32_t tail)
{
    __VEC_SCOPE__ {
        const auto floatMask = pset_b32(PAT_ALL);
        const auto halfMask = pset_b16(PAT_ALL);
        vector_f32 one;
        vector_f16 oneHalf;
        vdup(one, 1.0f, floatMask, MODE_ZEROING);
        vdup(oneHalf, static_cast<half>(1), halfMask, MODE_ZEROING);
        for (uint16_t i = 0; i < fullRepeats; ++i) {
            const uint32_t offset = i * VECTOR_LANES;
            ComputePackedBlock(dst + offset, gate1 + offset, gate2 + offset, up + offset,
                               halfMask, floatMask, floatMask, one, oneHalf);
        }
        if constexpr (HasTail) {
            const uint32_t offset = fullRepeats * VECTOR_LANES;
            uint32_t remaining = tail;
            uint32_t evenRemaining = (tail + 1) / 2;
            uint32_t oddRemaining = tail / 2;
            auto tailMask = plt_b16(remaining, POST_UPDATE);
            auto evenMask = plt_b32(evenRemaining, POST_UPDATE);
            auto oddMask = plt_b32(oddRemaining, POST_UPDATE);
            ComputePackedBlock(dst + offset, gate1 + offset, gate2 + offset, up + offset,
                               tailMask, evenMask, oddMask, one, oneHalf);
        }
    }
}

__aicore__ inline void ComputeFinalTile(__ubuf__ half *dst, __ubuf__ half *gate1,
                                     __ubuf__ half *gate2, __ubuf__ half *up, uint32_t count)
{
    const uint16_t fullRepeats = count / VECTOR_LANES;
    const uint32_t tail = count % VECTOR_LANES;
    if (tail == 0) {
        ComputeScoped<false>(dst, gate1, gate2, up, fullRepeats, 0);
    } else {
        ComputeScoped<true>(dst, gate1, gate2, up, fullRepeats, tail);
    }
}

// Include both signs and the magnitude of -10. Round up to one vector.
constexpr uint32_t TABLE_MAGNITUDES = 0x4980;
// For g >= 5, FP16 sigmoid(round16(1.702 * g)) is exactly 1.
constexpr uint32_t TABLE_POSITIVE_MAGNITUDES = 0x4500;
// Below this magnitude, the rounded negative exponent is one and
// the rounded sigmoid is one half.
constexpr uint32_t TABLE_MIN_MAGNITUDE = 0x0880;
constexpr uint32_t TABLE_POSITIVE_MIN = 0x1080;
// Keep the sign tables separated and aligned in UB.
constexpr uint32_t TABLE_NEGATIVE_START = TABLE_POSITIVE_MAGNITUDES - TABLE_POSITIVE_MIN + 128;

template <bool NeedsSigmoid, typename Part>
__aicore__ __attribute__((always_inline)) inline void Gate2TableFactors(
    vector_f16 &sigmoid, vector_f16 &exponential, vector_f16 magnitude, vector_f32 one,
    vector_bool floatMask, vector_bool halfMask, Part part)
{
    vector_f32 value;
    vector_f16 rounded;
    vcvt(value, magnitude, halfMask, part, MODE_ZEROING);
    vmuls(value, value, -1.702f, floatMask, MODE_ZEROING);
    vcvt(rounded, value, floatMask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
    vcvt(value, rounded, floatMask, PART_EVEN, MODE_ZEROING);
    vexp(value, value, floatMask, MODE_ZEROING);
    vcvt(exponential, value, floatMask, ROUND_R, RS_DISABLE, part, MODE_ZEROING);
    if constexpr (NeedsSigmoid) {
        vadds(value, value, 1.0f, floatMask, MODE_ZEROING);
        vdiv(value, one, value, floatMask, MODE_ZEROING);
        vcvt(sigmoid, value, floatMask, ROUND_R, RS_DISABLE, part, MODE_ZEROING);
    }
}

template <uint32_t begin, uint32_t end>
__aicore__ inline void BuildGate2Range(__ubuf__ half *table)
{
    constexpr bool saturated = begin >= TABLE_POSITIVE_MAGNITUDES;
    constexpr bool halfSigmoid = end <= TABLE_POSITIVE_MIN;
    constexpr bool storePositive = begin >= TABLE_POSITIVE_MIN && end <= TABLE_POSITIVE_MAGNITUDES;
    constexpr uint16_t repeats = (end - begin) / VECTOR_LANES;
    auto negativeBase = table + TABLE_NEGATIVE_START + begin - TABLE_MIN_MAGNITUDE;
    __VEC_SCOPE__ {
        const auto halfMask = pset_b16(PAT_ALL);
        const auto floatMask = pset_b32(PAT_ALL);
        vector_f32 one;
        vector_f16 halfValue, halfMinusOne, halfMinusTwo;
        if constexpr (halfSigmoid) {
            vdup(halfValue, static_cast<half>(0.5f), halfMask, MODE_ZEROING);
            vdup(halfMinusOne, static_cast<half>(0.5f - 0x1p-12f), halfMask, MODE_ZEROING);
            vdup(halfMinusTwo, static_cast<half>(0.5f - 0x1p-11f), halfMask, MODE_ZEROING);
        } else {
            vdup(one, 1.0f, floatMask, MODE_ZEROING);
        }
        for (uint16_t i = 0; i < repeats; ++i) {
            const uint32_t offset = i * VECTOR_LANES;
            vector_s16 encodings;
            vci(encodings, static_cast<int16_t>(begin + offset), INC_ORDER);
            auto magnitude = reinterpret_cast<vector_f16 &>(encodings);
            vector_f16 evenExp;
            if constexpr (halfSigmoid) {
                // In this range the rounded sigmoid is 0.5. The rounded
                // exponent steps through three adjacent FP16 values.
                vector_bool belowFirst, atLeastSecond;
                vcmps_lt(belowFirst, encodings, static_cast<int16_t>(0x8b4), halfMask);
                vcmps_ge(atLeastSecond, encodings, static_cast<int16_t>(0xf0e), halfMask);
                vsel(evenExp, halfValue, halfMinusOne, belowFirst);
                vsel(evenExp, halfMinusTwo, evenExp, atLeastSecond);
            } else {
                vector_f16 evenSigmoid, oddSigmoid, oddExp;
                Gate2TableFactors<!saturated>(evenSigmoid, evenExp, magnitude, one, floatMask, halfMask, PART_EVEN);
                Gate2TableFactors<!saturated>(oddSigmoid, oddExp, magnitude, one, floatMask, halfMask, PART_ODD);
                vor(evenExp, evenExp, oddExp, halfMask, MODE_ZEROING);
                if constexpr (!saturated) {
                    vor(evenSigmoid, evenSigmoid, oddSigmoid, halfMask, MODE_ZEROING);
                    if constexpr (storePositive) {
                        vector_f16 positive;
                        vmul(positive, magnitude, evenSigmoid, halfMask, MODE_ZEROING);
                        vsts(positive, table + begin - TABLE_POSITIVE_MIN + offset, 0, NORM_B16, halfMask);
                    }
                    vmul(evenExp, evenExp, evenSigmoid, halfMask, MODE_ZEROING);
                }
            }
            vneg(magnitude, magnitude, halfMask, MODE_ZEROING);
            vmul(evenExp, evenExp, magnitude, halfMask, MODE_ZEROING);
            vsts(evenExp, negativeBase + offset, 0, NORM_B16, halfMask);
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildGate2Table(__ubuf__ half *table)
{
    BuildGate2Range<TABLE_MIN_MAGNITUDE, TABLE_POSITIVE_MIN>(table);
    BuildGate2Range<TABLE_POSITIVE_MIN, TABLE_POSITIVE_MAGNITUDES>(table);
    BuildGate2Range<TABLE_POSITIVE_MAGNITUDES, TABLE_MAGNITUDES>(table);
}

template <typename Part>
__aicore__ __attribute__((always_inline)) inline void Gate1TablePath(
    vector_f16 &sigmoid, vector_f16 negGate1, vector_f32 one,
    vector_bool mask, vector_bool inputMask, Part part)
{
    vector_f32 value;
    vcvt(value, negGate1, inputMask, part, MODE_ZEROING);
    vexp(value, value, mask, MODE_ZEROING);
    vadds(value, value, 1.0f, mask, MODE_ZEROING);
    vdiv(value, one, value, mask, MODE_ZEROING);
    vcvt(sigmoid, value, mask, ROUND_R, RS_DISABLE, part, MODE_ZEROING);
}

__aicore__ __attribute__((always_inline)) inline void ComputeTableBlock(
    __ubuf__ half *dst, __ubuf__ half *gate1, __ubuf__ half *gate2, __ubuf__ half *up,
    __ubuf__ half *table, vector_bool mask, vector_bool evenMask, vector_bool oddMask, vector_f32 one)
{
    vector_f16 g1, g2, projection, negGate1, evenSigmoid, oddSigmoid, gate2Value;
    vlds(g1, gate1, 0, NORM);
    vlds(g2, gate2, 0, NORM);
    vlds(projection, up, 0, NORM);
    auto bits = reinterpret_cast<vector_u16 &>(g2);
    vector_bool belowUpper, positiveLookup, negativeLookup, needsLookup;
    vcmps_lt(belowUpper, g2, static_cast<half>(5), mask);
    vcmps_ge(positiveLookup, reinterpret_cast<vector_s16 &>(g2),
             static_cast<int16_t>(TABLE_POSITIVE_MIN), belowUpper);
    vcmps_ge(negativeLookup, bits, static_cast<uint16_t>(0x8000U + TABLE_MIN_MAGNITUDE), mask);
    por(needsLookup, positiveLookup, negativeLookup, mask);
    // The two intervals are disjoint. Inactive lanes get a zero index.
    vector_u16 positiveIndex, negativeIndex;
    vadds(positiveIndex, bits, static_cast<uint16_t>(-TABLE_POSITIVE_MIN),
          positiveLookup, MODE_ZEROING);
    vadds(negativeIndex, bits, static_cast<uint16_t>(TABLE_NEGATIVE_START - TABLE_MIN_MAGNITUDE - 0x8000U),
          negativeLookup, MODE_ZEROING);
    vor(bits, positiveIndex, negativeIndex, mask, MODE_ZEROING);
    vector_f16 fallback;
    vmuls(fallback, g2, static_cast<half>(0.5), mask, MODE_ZEROING);
    vsel(fallback, fallback, g2, belowUpper);
    vgather2(gate2Value, table, bits, needsLookup);
    vsel(gate2Value, gate2Value, fallback, needsLookup);
    vneg(negGate1, g1, mask, MODE_ZEROING);
    Gate1TablePath(evenSigmoid, negGate1, one, evenMask, mask, PART_EVEN);
    Gate1TablePath(oddSigmoid, negGate1, one, oddMask, mask, PART_ODD);
    vor(evenSigmoid, evenSigmoid, oddSigmoid, mask, MODE_ZEROING);
    vmula(gate2Value, g1, evenSigmoid, mask, MODE_ZEROING);
    vmul(gate2Value, gate2Value, projection, mask, MODE_ZEROING);
    vsts(gate2Value, dst, 0, NORM_B16, mask);
}

__aicore__ inline void ComputeWithTable(__ubuf__ half *dst, __ubuf__ half *gate1,
                                        __ubuf__ half *gate2, __ubuf__ half *up,
                                        __ubuf__ half *table, uint32_t count)
{
    const uint16_t fullRepeats = count / VECTOR_LANES;
    const uint32_t tail = count % VECTOR_LANES;
    if (fullRepeats != 0) {
        __VEC_SCOPE__ {
            const auto floatMask = pset_b32(PAT_ALL);
            const auto halfMask = pset_b16(PAT_ALL);
            vector_f32 one;
            vdup(one, 1.0f, floatMask, MODE_ZEROING);
            for (uint16_t i = 0; i < fullRepeats; ++i) {
                const uint32_t offset = i * VECTOR_LANES;
                ComputeTableBlock(dst + offset, gate1 + offset, gate2 + offset, up + offset,
                                  table, halfMask, floatMask, floatMask, one);
            }
        }
    }
    if (tail != 0) {
        const uint32_t offset = fullRepeats * VECTOR_LANES;
        __VEC_SCOPE__ {
            uint32_t remaining = tail;
            uint32_t evenRemaining = (tail + 1) / 2;
            uint32_t oddRemaining = tail / 2;
            auto halfMask = plt_b16(remaining, POST_UPDATE);
            auto evenMask = plt_b32(evenRemaining, POST_UPDATE);
            auto oddMask = plt_b32(oddRemaining, POST_UPDATE);
            vector_f32 one;
            vdup(one, 1.0f, pset_b32(PAT_ALL), MODE_ZEROING);
            ComputeTableBlock(dst + offset, gate1 + offset, gate2 + offset, up + offset,
                              table, halfMask, evenMask, oddMask, one);
        }
    }
}

__aicore__ inline void CopyInputBytes(__ubuf__ half *dst, GM_ADDR src, uint32_t bytes, uint32_t ubStride)
{
    copy_gm_to_ubuf_align_v2((__ubuf__ uint16_t *)dst, (__gm__ uint16_t *)src,
                            0, 1, bytes, 0, 0, false, bytes, ubStride);
}

__aicore__ inline void RunSingleTile(GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
                                      uint32_t count, uint32_t tileLength)
{
    // The single-tile branch owns these UB slices until output DMA finishes.
    constexpr uint32_t ubStart = 32;
    auto g1 = (__ubuf__ half *)ubStart;
    auto g2 = g1 + tileLength;
    auto projection = g2 + tileLength;
    const uint32_t bytes = count * sizeof(half);
    const uint32_t ubStride = (bytes + 31) / 32 * 32;
    CopyInputBytes(g1, gate1, bytes, ubStride);
    CopyInputBytes(g2, gate2, bytes, ubStride);
    CopyInputBytes(projection, up, bytes, ubStride);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeVector(g1, g1, g2, projection, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_v2((__gm__ uint16_t *)res, (__ubuf__ uint16_t *)g1,
                            0, 1, bytes, bytes, ubStride);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}
__aicore__ inline void PrefetchTile(__ubuf__ half *input, GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up,
                                    uint32_t tileLength, uint32_t count, TEventID event)
{
    const uint32_t bytes = count * sizeof(half);
    const uint32_t ubStride = (bytes + 31) / 32 * 32;
    CopyInputBytes(input, gate1, bytes, ubStride);
    CopyInputBytes(input + tileLength, gate2, bytes, ubStride);
    CopyInputBytes(input + 2 * tileLength, up, bytes, ubStride);
    SetFlag<HardEvent::MTE2_V>(event);
}

__aicore__ inline void WriteTwoTile(GM_ADDR res, __ubuf__ half *src, uint32_t count, TEventID event)
{
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    const uint32_t bytes = count * sizeof(half);
    const uint32_t ubStride = (bytes + 31) / 32 * 32;
    copy_ubuf_to_gm_align_v2((__gm__ uint16_t *)res, (__ubuf__ uint16_t *)src,
                            0, 1, bytes, bytes, ubStride);
}

template <uint32_t tileLength>
__aicore__ inline void RunTwoTiles(GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
                                  uint32_t length)
{
    constexpr uint32_t firstCount = 1280;
    constexpr uint32_t firstBytes = firstCount * sizeof(half);
    const uint32_t secondCount = length - firstCount;
    auto first = (__ubuf__ half *)32;
    auto second = first + 3 * tileLength;
    PrefetchTile(first, gate1, gate2, up, tileLength, firstCount, EVENT_ID0);
    PrefetchTile(second, gate1 + firstBytes, gate2 + firstBytes, up + firstBytes,
                 tileLength, secondCount, EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeVector(first, first, first + tileLength, first + 2 * tileLength, firstCount);
    WriteTwoTile(res, first, firstCount, EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    ComputeFinalTile(second, second, second + tileLength, second + 2 * tileLength, secondCount);
    WriteTwoTile(res + firstBytes, second, secondCount, EVENT_ID1);
    // Both writes are queued on MTE3, so one fence drains them in order.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

template <uint32_t tileLength>
__aicore__ inline void RunMultipleTiles(GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
                                       uint32_t length)
{
    // Two slots each own three input tiles and one output tile. Each
    // hard-event channel uses the slot number as its event ID.
    constexpr uint32_t ubStart = 32;
    auto arena = (__ubuf__ half *)ubStart;
    const uint32_t prefix = tileLength / 2;
    const uint32_t firstCount = prefix;
    PrefetchTile(arena, gate1, gate2, up, tileLength, firstCount, EVENT_ID0);
    uint32_t slot = 0;
    for (uint32_t offset = 0; offset < length;) {
        const auto event = static_cast<TEventID>(slot);
        const uint32_t remaining = length - offset;
        const uint32_t count = offset == 0 ? firstCount : (remaining < tileLength ? remaining : tileLength);
        auto input = arena + slot * (4 * tileLength);
        auto output = input + 3 * tileLength;
        WaitFlag<HardEvent::MTE2_V>(event);
        if (remaining > count) {
            const uint32_t next = slot ^ 1U;
            const auto nextEvent = static_cast<TEventID>(next);
            if (offset != 0) {
                WaitFlag<HardEvent::V_MTE2>(nextEvent);
            }
            const uint32_t nextOffset = (offset + count) * sizeof(half);
            const uint32_t nextRemaining = remaining - count;
            PrefetchTile(arena + next * (4 * tileLength), gate1 + nextOffset, gate2 + nextOffset,
                         up + nextOffset, tileLength, nextRemaining < tileLength ? nextRemaining : tileLength,
                         nextEvent);
        }
        if (offset >= firstCount + tileLength) {
            WaitFlag<HardEvent::MTE3_V>(event);
        }
        ComputeVector(output, input, input + tileLength, input + 2 * tileLength, count);
        SetFlag<HardEvent::V_MTE2>(event);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        const uint32_t bytes = count * sizeof(half);
        const uint32_t ubStride = (bytes + 31) / 32 * 32;
        copy_ubuf_to_gm_align_v2((__gm__ uint16_t *)(res + offset * sizeof(half)),
                                (__ubuf__ uint16_t *)output, 0, 1, bytes, bytes, ubStride);
        SetFlag<HardEvent::MTE3_V>(event);
        slot ^= 1U;
        offset += count;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
template <uint32_t tileLength, bool UseTable = false>
__aicore__ inline void RunLongTiles(GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
                                  uint32_t length)
{
    // Reuse the first input slice for output. The MTE3-to-MTE2 event
    // protects each slot from reuse until its previous output is written.
    constexpr uint32_t ubStart = UseTable ? 32 : 32;
    constexpr uint32_t tableBytes = (TABLE_NEGATIVE_START + TABLE_MAGNITUDES - TABLE_MIN_MAGNITUDE) * sizeof(half);
    static_assert(ubStart + 6 * tileLength * sizeof(half) + (UseTable ? tableBytes : 0) <= 120 * 1024);
    auto arena = (__ubuf__ half *)ubStart;
    PrefetchTile(arena, gate1, gate2, up, tileLength, tileLength, EVENT_ID0);
    auto table = arena + 6 * tileLength;
    if constexpr (UseTable) {
        BuildGate2Table(table);
    }
    uint32_t slot = 0;
    for (uint32_t offset = 0; offset < length; offset += tileLength) {
        const auto event = static_cast<TEventID>(slot);
        const uint32_t remaining = length - offset;
        const uint32_t count = remaining < tileLength ? remaining : tileLength;
        auto input = arena + slot * (3 * tileLength);
        WaitFlag<HardEvent::MTE2_V>(event);
        if (remaining > tileLength) {
            const uint32_t next = slot ^ 1U;
            const auto nextEvent = static_cast<TEventID>(next);
            if (offset != 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(nextEvent);
            }
            const uint32_t nextOffset = (offset + tileLength) * sizeof(half);
            const uint32_t nextRemaining = remaining - tileLength;
            PrefetchTile(arena + next * (3 * tileLength), gate1 + nextOffset, gate2 + nextOffset,
                         up + nextOffset, tileLength, nextRemaining < tileLength ? nextRemaining : tileLength,
                         nextEvent);
        }
        if constexpr (UseTable) {
            ComputeWithTable(input, input, input + tileLength, input + 2 * tileLength, table, count);
        } else {
            ComputeVector(input, input, input + tileLength, input + 2 * tileLength, count);
        }
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        const uint32_t bytes = count * sizeof(half);
        const uint32_t ubStride = (bytes + 31) / 32 * 32;
        copy_ubuf_to_gm_align_v2((__gm__ uint16_t *)(res + offset * sizeof(half)),
                                (__ubuf__ uint16_t *)input, 0, 1, bytes, bytes, ubStride);
        SetFlag<HardEvent::MTE3_MTE2>(event);
        slot ^= 1U;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <uint32_t tileLength>
__aicore__ inline void PrefetchL1Tile(__ubuf__ half *input, __cbuf__ half *cache,
    GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, uint32_t count, TEventID event, bool recycle)
{
    const uint32_t bytes = count * sizeof(half);
    const uint32_t stride = (bytes + 31) / 32 * 32;
    if (recycle) {
        WaitFlag<HardEvent::MTE1_MTE2>(event);
    }
    copy_gm_to_cbuf_align_v2((__cbuf__ uint16_t *)cache, (__gm__ uint16_t *)gate1,
                            0, 1, bytes, 0, 0, false, bytes, stride);
    copy_gm_to_cbuf_align_v2((__cbuf__ uint16_t *)(cache + tileLength), (__gm__ uint16_t *)gate2,
                            0, 1, bytes, 0, 0, false, bytes, stride);
    copy_gm_to_cbuf_align_v2((__cbuf__ uint16_t *)(cache + 2 * tileLength), (__gm__ uint16_t *)up,
                            0, 1, bytes, 0, 0, false, bytes, stride);
    SetFlag<HardEvent::MTE2_MTE1>(event);
    WaitFlag<HardEvent::MTE2_MTE1>(event);
    if (recycle) {
        WaitFlag<HardEvent::MTE3_MTE1>(event);
    }
    const uint16_t blocks = stride / 32;
    copy_cbuf_to_ubuf((__ubuf__ void *)input, (__cbuf__ void *)cache, 0, 1, blocks, 0, 0);
    copy_cbuf_to_ubuf((__ubuf__ void *)(input + tileLength), (__cbuf__ void *)(cache + tileLength),
                     0, 1, blocks, 0, 0);
    copy_cbuf_to_ubuf((__ubuf__ void *)(input + 2 * tileLength), (__cbuf__ void *)(cache + 2 * tileLength),
                     0, 1, blocks, 0, 0);
    SetFlag<HardEvent::MTE1_MTE2>(event);
    SetFlag<HardEvent::MTE1_V>(event);
}

template <uint32_t tileLength>
__aicore__ inline void RunTableTripleStream(GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
                                          uint32_t length)
{
    constexpr uint32_t tileBytes = tileLength * sizeof(half);
    constexpr uint32_t tableBytes = (TABLE_NEGATIVE_START + TABLE_MAGNITUDES - TABLE_MIN_MAGNITUDE) * sizeof(half);
    static_assert(32 + 9 * tileBytes + tableBytes <= 120 * 1024);
    auto arena = (__ubuf__ half *)32;
    auto table = arena + 9 * tileLength;
    auto cache = (__cbuf__ half *)512;
    PrefetchL1Tile<tileLength>(arena, cache, gate1, gate2, up, tileLength, EVENT_ID0, false);
    PrefetchL1Tile<tileLength>(arena + 3 * tileLength, cache + 3 * tileLength, gate1 + tileBytes,
                              gate2 + tileBytes, up + tileBytes, tileLength, EVENT_ID1, false);
    BuildGate2Table(table);
    uint32_t slot = 0;
    for (uint32_t offset = 0; offset < length; offset += tileLength) {
        const auto event = static_cast<TEventID>(slot);
        const uint32_t remaining = length - offset;
        const uint32_t count = remaining < tileLength ? remaining : tileLength;
        auto input = arena + slot * 3 * tileLength;
        WaitFlag<HardEvent::MTE1_V>(event);
        if (remaining > 2 * tileLength) {
            const uint32_t ahead = slot == 0 ? 2 : slot - 1;
            const auto aheadEvent = static_cast<TEventID>(ahead);
            const uint32_t aheadRemaining = remaining - 2 * tileLength;
            const uint32_t aheadOffset = (offset + 2 * tileLength) * sizeof(half);
            PrefetchL1Tile<tileLength>(arena + ahead * 3 * tileLength, cache + ahead * 3 * tileLength,
                                      gate1 + aheadOffset, gate2 + aheadOffset, up + aheadOffset,
                                      aheadRemaining < tileLength ? aheadRemaining : tileLength, aheadEvent,
                                      offset != 0);
        }
        ComputeWithTable(input, input, input + tileLength, input + 2 * tileLength, table, count);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        const uint32_t bytes = count * sizeof(half);
        const uint32_t ubStride = (bytes + 31) / 32 * 32;
        copy_ubuf_to_gm_align_v2((__gm__ uint16_t *)(res + offset * sizeof(half)),
                                (__ubuf__ uint16_t *)input, 0, 1, bytes, bytes, ubStride);
        SetFlag<HardEvent::MTE3_MTE1>(event);
        slot = slot == 2 ? 0 : slot + 1;
    }
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
}

}  // namespace

extern "C" __global__ __aicore__ void gate_gate_up_act(
    GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    if (TILING_KEY_IS(1)) {
        RunSingleTile(gate1, gate2, up, res, tiling_data.totalLength, tiling_data.tileLength);
    } else if (TILING_KEY_IS(4)) {
        RunTwoTiles<4608>(gate1, gate2, up, res, tiling_data.totalLength);
    } else if (TILING_KEY_IS(0)) {
        RunLongTiles<10112>(gate1, gate2, up, res, tiling_data.totalLength);
    } else if (TILING_KEY_IS(2)) {
        RunMultipleTiles<4608>(gate1, gate2, up, res, tiling_data.totalLength);
    } else if (TILING_KEY_IS(3)) {
        RunTableTripleStream<3456>(gate1, gate2, up, res, tiling_data.totalLength);
    }
}
