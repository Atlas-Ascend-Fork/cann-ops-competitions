#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "flash_attention_tiling_data.h"
#include "flash_attention_tiling_key.h"
#include "flash_attention.h"
// --- BEGIN INLINED op_kernel/flash_attention_c14_resident.h ---
#ifndef __CJ_INLINED_3DF37341171B9506__
#define __CJ_INLINED_3DF37341171B9506__
#ifndef FLASH_ATTENTION_C14_RESIDENT_H
#define FLASH_ATTENTION_C14_RESIDENT_H
namespace NsFlashAttention {
using namespace AscendC;

struct ResidentGroup {
    uint32_t head, begin, end, gapBegin, gapEnd, scoreBlocksBefore;
};

constexpr uint32_t residentEarlyScore = 240 * 4096;
constexpr uint32_t residentEarlySpan = 16384; // Float elements for query tiles 0 and 1.
constexpr uint32_t residentScratch = residentEarlyScore + 6 * residentEarlySpan;

__aicore__ inline uint32_t ResidentGroupCount(uint32_t) {
    return 3;
}

__aicore__ inline ResidentGroup GetResidentGroup(uint32_t core, uint32_t i) {
    const uint32_t lane = core & 3U;
    switch (core / 4) {
    case 0:
        if (i == 0) return {11 - lane, 0, 6, 6, 6, 0};
        if (i == 1) return {31 - lane, 0, 12, 12, 12, 24};
        return {19 - lane, 6, 16, 16, 16, 108};
    case 1:
        if (i == 0) return {15 - lane, 0, 4, 4, 4, 0};
        if (i == 1) return {23 - lane, 8, 16, 16, 16, 12};
        return {11 - lane, 6, 16, 16, 16, 116};
    case 2:
        if (i == 0) return {19 - lane, 0, 6, 6, 6, 0};
        if (i == 1) return {7 - lane, 0, 16, 16, 16, 24};
        return {27 - lane, 12, 16, 16, 16, 168};
    case 3:
        if (i == 0) return {23 - lane, 0, 6, 6, 6, 0};
        if (i == 1) return {3 - lane, 0, 16, 16, 16, 24};
        return {31 - lane, 12, 16, 16, 16, 168};
    default:
        if (i == 0) return {27 - lane, 0, 12, 12, 12, 0};
        if (i == 1) return {23 - lane, 6, 8, 8, 8, 84};
        return {15 - lane, 4, 16, 16, 16, 100};
    }
}

__aicore__ inline uint32_t NextResidentRow(const ResidentGroup& group, uint32_t row) {
    return row == group.gapBegin ? group.gapEnd : row;
}

__aicore__ inline uint32_t ResidentTriangle(uint32_t rows) {
    return rows * (rows + 1) / 2;
}

__aicore__ inline uint32_t ResidentScoreOffset(const ResidentGroup& group, uint32_t rowTile) {
    const uint32_t pairStart = rowTile & ~1U;
    const uint32_t gapRows = rowTile >= group.gapEnd ? group.gapEnd - group.gapBegin : 0;
    const uint32_t gapWeight = gapRows ? ResidentTriangle(group.gapEnd) - ResidentTriangle(group.gapBegin) : 0;
    const uint32_t pairsBefore = (pairStart - group.begin - gapRows) / 2;
    const uint32_t rowOffset = (rowTile & 1) ? pairStart + 2 : 0;
    return (group.scoreBlocksBefore + ResidentTriangle(pairStart) - ResidentTriangle(group.begin)
        - gapWeight + pairsBefore + rowOffset) * 4096;
}

__aicore__ inline uint32_t ResidentScoreFlag(uint32_t rowTile) {
    return (rowTile / 2) & 1;
}

#if defined(__DAV_C220_CUBE__)
constexpr IsResetLoad3dConfig residentLoad3d{true, false};

class Resident14Cube {
    // These helpers use physical addresses. A1 and B1 share the same 512 KiB L1.
    GlobalTensor<half> qGm, kGm, vGm, outGm, scoreGm;
    GlobalTensor<float> earlyGm;
    LocalTensor<half> l1, rowL1, qL1, a, b;
    LocalTensor<float> acc;
    bool pL1Busy = false;
    uint32_t loadBank = 0, scoreBank = 0;
    uint32_t loadedTail = 0xffffffff;
    ResidentGroup nextGroup{};
    bool nextAvailable = false, nextValue = false;
    uint32_t nextPrefix = 0;
    uint32_t queuedPrefix = 0;
    uint32_t readyPrefix = 0;
    static constexpr uint32_t handoffRows = 128;
    static constexpr uint32_t slabRows = 128;

    template <bool Value>
    __aicore__ inline uint16_t SlabWidth(uint32_t start) {
        return Value && start < 896 ? 128 : 64;
    }

    __aicore__ inline void PackRows(const LocalTensor<half>& dst, const GlobalTensor<half>& src,
        uint16_t rows, uint16_t cols, uint16_t stride) {
        DataCopy(dst, src, Nd2NzParams{uint16_t(rows / 16), 16, cols,
            uint16_t(16 * stride), stride, 16, 1, uint16_t(16 * cols)});
    }

    __aicore__ inline void LoadLinear(const LocalTensor<half>& dst, const LocalTensor<half>& src,
        uint32_t elements, bool transpose = false) {
        LoadData(dst, src, LoadData2DParams{0, uint8_t(elements / 256), 1, 0, 0, transpose, 0});
    }

    __aicore__ inline void Mad(const LocalTensor<float>& dst, const LocalTensor<half>& lhs,
        const LocalTensor<half>& rhs, uint16_t columns, uint16_t inner, bool init, uint16_t rows, uint8_t unitFlag) {
        MmadParams mm{};
        mm.m = rows;
        mm.n = columns;
        mm.k = inner;
        mm.cmatrixInitVal = init;
        mm.unitFlag = unitFlag;
        Mmad(dst, lhs, rhs, mm);
    }

    template <typename T>
    __aicore__ inline void Write(const GlobalTensor<T>& dst, const LocalTensor<float>& src,
        uint16_t columns, uint16_t stride, event_t event) {
        SetFlag<HardEvent::M_FIX>(event);
        WaitFlag<HardEvent::M_FIX>(event);
        constexpr auto mode = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        const FixpipeParamsV220 params{columns, 64, 64, stride, false, mode, 0, 1, 0, 0, 0};
        Fixpipe<T, float, CFG_ROW_MAJOR>(dst, src, params);
        SetFlag<HardEvent::FIX_M>(event);
    }

    template <bool Value>
    __aicore__ inline void PackSlab(const ResidentGroup& group, uint32_t start, uint16_t rows) {
        const auto slot = l1[start * 256];
        const uint32_t offset = (group.head * 1024 + start) * 256;
        const auto src = Value ? vGm[offset] : kGm[offset];
        DataCopy(slot, src, Nd2NzParams{1, rows, 256, 0, 256, rows, 1, 0});
    }

    template <bool Value>
    __aicore__ inline void PackTail(const ResidentGroup& group, uint32_t start) {
        if (start < 896 || loadedTail == start) return;
        if (loadedTail != 0xffffffff) Sync<HardEvent::MTE1_MTE2>();
        loadedTail = start;
        const auto slot = l1[896 * 256];
        const uint32_t offset = (group.head * 1024 + start) * 256;
        const auto src = Value ? vGm[offset] : kGm[offset];
        DataCopy(slot, src, Nd2NzParams{1, 64, 256, 0, 256, 64, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

    __aicore__ inline event_t ResidentReadyEvent(uint32_t start) {
        return start == 0 ? EVENT_ID3 : EVENT_ID6;
    }

    template <bool Value>
    __aicore__ inline uint32_t QueueResident(const ResidentGroup& group, uint32_t start) {
        const uint32_t end = Min(Min(group.end * 64, 896U), start + handoffRows);
        const uint32_t offset = (group.head * 1024 + start) * 256;
        const auto src = Value ? vGm[offset] : kGm[offset];
        constexpr uint16_t rows = Value ? 128 : 64;
        constexpr uint16_t stride = rows * 256;
        DataCopy(l1[start * 256], src, Nd2NzParams{uint16_t((end - start) / rows),
            rows, 256, stride, 256, rows, 1, stride});
        SetFlag<HardEvent::MTE2_MTE1>(ResidentReadyEvent(start));
        return end;
    }

    __aicore__ inline void PrefetchReleased(uint32_t released) {
        // Leave the bulk of the prefix behind the next phase's first Q/P load.
        if (!nextAvailable || nextPrefix || released < handoffRows) return;
        Sync<HardEvent::MTE1_MTE2>();
        nextPrefix = nextValue ? QueueResident<true>(nextGroup, 0) : QueueResident<false>(nextGroup, 0);
    }

    template <bool Value>
    __aicore__ inline void Begin(const ResidentGroup& group, uint32_t prefetched) {
        loadedTail = 0xffffffff;
        readyPrefix = 0;
        Sync<HardEvent::MTE1_MTE2>();
        if constexpr (!Value) StageQPair(group, group.begin);
        queuedPrefix = prefetched ? prefetched : QueueResident<Value>(group, 0);
    }

    __aicore__ inline void WaitResident(const ResidentGroup& group, uint32_t start) {
        if (start >= 896 || start < readyPrefix) return;
        WaitFlag<HardEvent::MTE2_MTE1>(ResidentReadyEvent(readyPrefix));
        readyPrefix = Min(Min(group.end * 64, 896U), readyPrefix + handoffRows);
    }

    template <bool Value>
    __aicore__ inline void QueueAhead(const ResidentGroup& group) {
        if (queuedPrefix == readyPrefix && queuedPrefix < Min(group.end * 64, 896U)) {
            queuedPrefix = QueueResident<Value>(group, queuedPrefix);
        }
    }

    __aicore__ inline void StageQPair(const ResidentGroup& group, uint32_t rowTile) {
        const uint32_t headRow = group.head * 1024 + rowTile * 64;
        PackRows(qL1, qGm[headRow * 256], 128, 256, 256);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    }

    __aicore__ inline void LoadQPair() {
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        LoadLinear(a, qL1, 32768);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    }

    template <typename T>
    __aicore__ inline void WriteScorePair(const GlobalTensor<T>& dst, const LocalTensor<float>& src,
        uint16_t rows) {
        constexpr auto conversion = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        const FixpipeParamsV220 params{64, rows, rows, 64 * sizeof(T), false, conversion, 0, 1, 0, 0, 3};
        Fixpipe<T, float, CFG_NZ>(dst, src, params);
    }

    __aicore__ inline void ScorePair(const ResidentGroup& group, uint32_t slot, uint32_t rowTile) {
        constexpr uint32_t columns = 64;
        const uint32_t prefix = (rowTile + 2) * 64;
        const uint32_t offset = ResidentScoreOffset(group, rowTile);
        if (rowTile == group.begin) LoadQPair();
        const uint32_t next = NextResidentRow(group, rowTile + 2);
        const bool hasNext = next < group.end;
        for (uint32_t start = 0; start < prefix; start += columns) {
            WaitResident(group, start);
            if (start == 0 && hasNext) StageQPair(group, next);
            QueueAhead<false>(group);
            PackTail<false>(group, start);
            const auto keyL1 = l1[Min(start, 896U) * 256];
            const auto c = acc[scoreBank * 8192];
            const bool last = start + columns == prefix;
            const uint32_t qSkip = last ? 16384 : 0;
            const event_t event = (start & 64) ? EVENT_ID1 : EVENT_ID0;
            const auto rhs = b[(start & 64) * 256];
            WaitFlag<HardEvent::M_MTE1>(event);
            LoadLinear(rhs, keyL1, 16384);
            if (!hasNext) PrefetchReleased(last ? 896U : Min(start + columns, 896U));
            Sync<HardEvent::MTE1_M>();
            if (last && hasNext) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                LoadLinear(a, qL1, 16384);
            }
            const uint16_t rows = last ? 64 : 128;
            Mad(c, a[qSkip], rhs, 64, 256, true, rows, 3);
            SetFlag<HardEvent::M_MTE1>(event);
            if (hasNext && start + 2 * columns == prefix) SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
            if (last && hasNext) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                LoadLinear(a[16384], qL1[16384], 16384);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            }
            const uint32_t tileOffset = start * 128 + (last ? 64 * 16 : 0);
            if (rowTile == 0) WriteScorePair(earlyGm[slot * residentEarlySpan + tileOffset], c, rows);
            else WriteScorePair(scoreGm[offset + tileOffset], c, rows);
            scoreBank = (scoreBank + 1) & 3;
        }
        if (!hasNext) SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
    }

    __aicore__ inline void StagePairP(uint32_t offset, uint32_t start, uint32_t prefix) {
        const uint16_t inner = Min(uint32_t(SlabWidth<true>(start)), prefix - start);
        if (pL1Busy) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        DataCopy(rowL1, scoreGm[offset + start * 128], 128 * inner);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    __aicore__ inline void LoadNz3d(const LocalTensor<half>& dst, const LocalTensor<half>& src,
        uint16_t storedRows, uint16_t rows, uint16_t columns) {
        LoadData3DParamsV2<half> params{};
        params.l1H = 1;
        params.l1W = storedRows;
        params.channelSize = columns;
        params.kExtension = columns;
        params.mExtension = rows;
        params.strideW = 1;
        params.strideH = 1;
        params.filterW = 1;
        params.filterH = 1;
        params.dilationFilterW = 1;
        params.dilationFilterH = 1;
        LoadData<half, residentLoad3d>(dst, src, params);
    }

    __aicore__ inline void WriteOutputPart(const GlobalTensor<half>& dst,
        const LocalTensor<float>& src) {
        const FixpipeParamsV220 params{128, 128, 128, 256, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
        Fixpipe<half, float, CFG_ROW_MAJOR>(dst, src, params);
    }

    __aicore__ inline void OutputPair(const ResidentGroup& group, uint32_t rowTile) {
        const uint32_t prefix0 = (rowTile + 1) * 64, prefix1 = prefix0 + 64;
        const uint32_t offset = ResidentScoreOffset(group, rowTile);
        const uint32_t output = (group.head * 1024 + rowTile * 64) * 256;
        uint32_t bank = 0;
        for (uint32_t start = 0; start < prefix1;) {
            const uint16_t storedRows = SlabWidth<true>(start);
            const uint16_t inner = Min(uint32_t(storedRows), prefix1 - start);
            WaitResident(group, start);
            PackTail<true>(group, start);
            const auto valueL1 = l1[Min(start, 896U) * 256];
            const auto lhs = a[bank * 16384];
            const event_t pEvent = bank ? EVENT_ID5 : EVENT_ID4;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(pEvent);
            LoadNz3d(lhs, rowL1, 128, 128, inner);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            pL1Busy = true;
            const uint32_t following = start + inner;
            const bool last = following == prefix1;
            if (!last) StagePairP(offset, following, prefix1);
            QueueAhead<true>(group);

            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadNz3d(b, valueL1, storedRows, inner, 128);
            Sync<HardEvent::MTE1_M>();
            Mad(acc, lhs, b, 128, inner, start == 0, 128, last ? 3 : 2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            if (last) WriteOutputPart(outGm[output], acc);

            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            LoadNz3d(b[16384], valueL1[storedRows * 128], storedRows, inner, 128);
            if (rowTile + 2 == group.end) {
                PrefetchReleased(following == prefix1 ? 896U : Min(start + storedRows, 896U));
            }
            Sync<HardEvent::MTE1_M>();
            Mad(acc[16384], lhs, b[16384], 128, inner, start == 0, 128, last ? 3 : 2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(pEvent);
            bank ^= 1;
            start = following;
        }
        const uint32_t next = NextResidentRow(group, rowTile + 2);
        if (next < group.end) StageFirstP(group, next);
        WriteOutputPart(outGm[output + 128], acc[16384]);
    }

    __aicore__ inline void Produce(uint32_t core, uint32_t i, uint32_t prefetched) {
        const auto group = GetResidentGroup(core, i);
        Begin<false>(group, prefetched);
        for (uint32_t j = group.begin; j < group.end; j = NextResidentRow(group, j + 2)) {
            ScorePair(group, i, j);
            CrossCoreSetFlag<2, PIPE_FIX>(ResidentScoreFlag(j));
        }
    }

    __aicore__ inline void StageFirstP(const ResidentGroup& group, uint32_t row) {
        CrossCoreWaitFlag<2>(2 + ResidentScoreFlag(row));
        StagePairP(ResidentScoreOffset(group, row), 0, (row + 2) * 64);
    }

    __aicore__ inline void Consume(uint32_t core, uint32_t i, uint32_t prefetched) {
        const auto group = GetResidentGroup(core, i);
        Begin<true>(group, prefetched);
        if (i == 0) SetMMRowMajor();
        StageFirstP(group, group.begin);
        for (uint32_t j = group.begin; j < group.end; j = NextResidentRow(group, j + 2)) {
            OutputPair(group, j);
        }
        if (pL1Busy) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        pL1Busy = false;
    }

public:
    __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR workspace) {
        const uint32_t core = GetBlockIdx();
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qq));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kk));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vv));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(oo));
        auto base = reinterpret_cast<__gm__ half*>(GetUserWorkspace(workspace)) + core * residentScratch;
        scoreGm.SetGlobalBuffer(base);
        earlyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + residentEarlyScore));
        l1 = LocalTensor<half>(TPosition::A1, 0, 960 * 256);
        rowL1 = LocalTensor<half>(TPosition::A1, 960 * 256 * sizeof(half), 64 * 256);
        qL1 = LocalTensor<half>(TPosition::A1, 896 * 256 * sizeof(half), 32768);
        a = LocalTensor<half>(TPosition::A2, 0, 32768);
        b = LocalTensor<half>(TPosition::B2, 0, 32768);
        acc = LocalTensor<float>(TPosition::CO1, 0, 32768);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetMMColumnMajor();
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        const uint32_t groups = ResidentGroupCount(core);
        for (uint32_t i = 0; i < 2 * groups; ++i) {
            const bool valuePhase = i >= groups;
            const uint32_t group = valuePhase ? i - groups : i;
            const uint32_t prefetched = nextPrefix;
            nextPrefix = 0;
            nextAvailable = i + 1 < 2 * groups;
            if (nextAvailable) {
                nextValue = i + 1 >= groups;
                nextGroup = GetResidentGroup(core, nextValue ? i + 1 - groups : i + 1);
            }
            if (valuePhase) Consume(core, group, prefetched);
            else Produce(core, group, prefetched);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }
};
#endif

#if defined(__DAV_C220_VEC__)
class Resident14Vector {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scores, work, halfs, masks, stats, halfMasks;
    GlobalTensor<half> scoreGm;
    GlobalTensor<float> earlyGm;

    template <bool Maximum>
    __aicore__ inline void ReduceNz(const LocalTensor<float>& dst, LocalTensor<float> input,
        const LocalTensor<float>& work, uint32_t blocks) {
        // Each column block contains 16 query rows by 16 keys. Fold the whole
        // contiguous block array before reducing the 16 lanes of each row.
        while (blocks > 1) {
            const uint32_t half = blocks / 2;
            if constexpr (Maximum) Max(work, input, input[half * 256], half * 256);
            else Add(work, input, input[half * 256], half * 256);
            PipeBarrier<PIPE_V>();
            if (blocks & 1) {
                if constexpr (Maximum) Max(work, work, input[(blocks - 1) * 256], 256);
                else Add(work, work, input[(blocks - 1) * 256], 256);
                PipeBarrier<PIPE_V>();
            }
            input = work;
            blocks = half;
        }
        if constexpr (Maximum) WholeReduceMax(dst, input, 16, 16, 1, 1, 2, ReduceOrder::ORDER_ONLY_VALUE);
        else WholeReduceSum(dst, input, 16, 16, 1, 1, 2);
        PipeBarrier<PIPE_V>();
    }

    template <bool Center>
    __aicore__ inline void BroadcastNz(const LocalTensor<float>& scores, const LocalTensor<float>& values,
        const LocalTensor<float>& broadcast, uint32_t blocks) {
        Brcb(broadcast, values, 2, {2, 16});
        Brcb(broadcast[8], values, 2, {2, 16});
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < 256; i += 64) {
            const BinaryRepeatParams repeat{1, 1, 1, 32, 32, 0};
            if constexpr (Center) Sub(scores[i], scores[i], broadcast[i], 64, blocks, repeat);
            else Mul(scores[i], scores[i], broadcast[i], 64, blocks, repeat);
        }
        PipeBarrier<PIPE_V>();
    }

    bool storePending[2] = {};

    __aicore__ inline uint32_t StripAddress(const ResidentGroup& group, uint32_t j, uint32_t sub, uint32_t strip) {
        return ResidentScoreOffset(group, j & ~1U) + ((j & 1) * 64 + sub * 32 + strip * 16) * 16;
    }

    __aicore__ inline void Math(const LocalTensor<half>& small, uint32_t width, uint32_t strip, float scale) {
        const uint16_t blocks = width / 16;
        const auto wide = scores.Get<float>(), fold = work.Get<float>();
        const auto mask = masks.Get<float>();
        const auto state = stats.Get<float>(), sum = state[16], ones = state[32], broadcast = state[64];
        Muls(wide, wide, scale, 16 * width);
        PipeBarrier<PIPE_V>();
        Add(wide[(blocks - 4) * 256], wide[(blocks - 4) * 256], mask[strip * 1024], 1024);
        PipeBarrier<PIPE_V>();
        ReduceNz<true>(state, wide, fold, blocks);
        BroadcastNz<true>(wide, state, broadcast, blocks);
        Exp(wide, wide, 16 * width);
        PipeBarrier<PIPE_V>();
        ReduceNz<false>(sum, wide, fold, blocks);
        Div(state, ones, sum, 16);
        PipeBarrier<PIPE_V>();
        BroadcastNz<false>(wide, state, broadcast, blocks);
        Cast(small, wide, RoundMode::CAST_RINT, 16 * width);
    }

    __aicore__ inline void MathHalf(const LocalTensor<half>& small, uint32_t width, uint32_t strip) {
        const uint32_t blocks = width / 16;
        const auto mask = halfMasks.Get<half>();
        const auto halfFold = work.Get<half>();
        const auto max = stats.Get<half>()[704], halfBroadcast = max[16];
        Muls(small, small, half(0.0625f), 16 * width);
        PipeBarrier<PIPE_V>();
        Add(small[(blocks - 4) * 256], small[(blocks - 4) * 256], mask[strip * 1024], 1024);
        PipeBarrier<PIPE_V>();

        auto input = small;
        for (uint32_t n = blocks; n > 1; n /= 2) {
            const uint32_t mid = n / 2;
            Max(halfFold, input, input[mid * 256], mid * 256);
            PipeBarrier<PIPE_V>();
            if (n & 1) {
                Max(halfFold, halfFold, input[(n - 1) * 256], 256);
                PipeBarrier<PIPE_V>();
            }
            input = halfFold;
        }
        WholeReduceMax(max, input, 16, 16, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Brcb(halfBroadcast, max, 2, {1, 8});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams repeat{1, 1, 1, 16, 16, 0};
        Sub(small, small, halfBroadcast, 128, blocks, repeat);
        Sub(small[128], small[128], halfBroadcast[128], 128, blocks, repeat);
        PipeBarrier<PIPE_V>();
        Exp(small, small, 16 * width);
        PipeBarrier<PIPE_V>();

        const auto wide = scores.Get<float>(), fold = work.Get<float>();
        const auto state = stats.Get<float>(), sum = state[16], ones = state[32];
        Cast(wide, small, RoundMode::CAST_NONE, 16 * width);
        PipeBarrier<PIPE_V>();
        ReduceNz<false>(sum, wide, fold, blocks);
        Div(state, ones, sum, 16);
        PipeBarrier<PIPE_V>();
        Cast(max, state, RoundMode::CAST_RINT, 16);
        PipeBarrier<PIPE_V>();
        Brcb(halfBroadcast, max, 2, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(small, small, halfBroadcast, 128, blocks, repeat);
        Mul(small[128], small[128], halfBroadcast[128], 128, blocks, repeat);
    }

    __aicore__ inline void Drain() {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            if (storePending[bank]) WaitFlag<HardEvent::MTE3_MTE2>(bank ? EVENT_ID2 : EVENT_ID1);
            storePending[bank] = false;
        }
    }

    __aicore__ inline void Stage(const ResidentGroup& group, uint32_t row, uint32_t sub, uint32_t step) {
        const uint32_t bank = step & 1, j = row + step / 2, strip = step & 1;
        const uint16_t blocks = (j + 1) * 4;
        const event_t event = bank ? EVENT_ID2 : EVENT_ID1;
        if (storePending[bank]) WaitFlag<HardEvent::MTE3_MTE2>(event);
        const auto small = halfs.Get<half>()[bank * 16384];
        DataCopy(small, scoreGm[StripAddress(group, j, sub, strip)], DataCopyParams{blocks, 16, 112, 0});
        SetFlag<HardEvent::MTE2_V>(event);
    }

    __aicore__ inline void NormalizePair(const ResidentGroup& group, uint32_t slot, uint32_t row, uint32_t sub, float scale) {
        const auto wide = scores.Get<float>();
        if (row == 0) {
            Drain();
            const auto small = halfs.Get<half>();
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t width = (j + 1) * 64;
                const uint16_t blocks = width / 16, padding = j ? 0 : 4;
                for (uint32_t strip = 0; strip < 2; ++strip) {
                    const uint32_t nzRow = (j * 64 + sub * 32 + strip * 16) * 16;
                    DataCopy(wide, earlyGm[slot * residentEarlySpan + nzRow], DataCopyParams{blocks, 32, 224, 0});
                    Sync<HardEvent::MTE2_V>();
                    Math(small, width, strip, scale);
                    if (padding) Duplicate(small[16 * width], half(0), 1024);
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(scoreGm[StripAddress(group, j, sub, strip)], small,
                        DataCopyParams{uint16_t(blocks + padding), 16, 0, 112});
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
            return;
        }
        Stage(group, row, sub, 0);
        for (uint32_t step = 0; step < 4; ++step) {
            const uint32_t bank = step & 1, j = row + step / 2, strip = step & 1;
            const uint32_t width = (j + 1) * 64;
            const uint16_t blocks = width / 16, padding = (j & 1) ? 0 : 4;
            const event_t event = bank ? EVENT_ID2 : EVENT_ID1;
            if (step + 1 < 4) Stage(group, row, sub, step + 1);
            WaitFlag<HardEvent::MTE2_V>(event);
            const auto small = halfs.Get<half>()[bank * 16384];
            if (scale == 0.0625f) {
                MathHalf(small, width, strip);
            } else {
                Cast(wide, small, RoundMode::CAST_NONE, 16 * width);
                PipeBarrier<PIPE_V>();
                Math(small, width, strip, scale);
            }
            if (padding) Duplicate(small[16 * width], half(0), 1024);
            Sync<HardEvent::V_MTE3>();
            DataCopy(scoreGm[StripAddress(group, j, sub, strip)], small,
                DataCopyParams{uint16_t(blocks + padding), 16, 0, 112});
            SetFlag<HardEvent::MTE3_MTE2>(event);
            storePending[bank] = true;
        }
    }
public:
    __aicore__ inline void Run(GM_ADDR workspace, float scale) {
        const uint32_t core = GetBlockIdx() / 2, sub = GetBlockIdx() & 1;
        auto base = reinterpret_cast<__gm__ half*>(GetUserWorkspace(workspace)) + core * residentScratch;
        scoreGm.SetGlobalBuffer(base);
        earlyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + residentEarlyScore));
        pipe.InitBuffer(scores, 65536);
        pipe.InitBuffer(work, 32768);
        pipe.InitBuffer(halfs, 65536);
        pipe.InitBuffer(masks, 8192);
        pipe.InitBuffer(stats, 2048);
        pipe.InitBuffer(halfMasks, 4096);
        Duplicate(stats.Get<float>()[32], float(1), 16);
        auto mask = masks.Get<float>();
        Duplicate(mask, float(0), 2048);
        PipeBarrier<PIPE_V>();
        for (uint32_t strip = 0; strip < 2; ++strip) {
            for (uint32_t block = 0; block < 4; ++block) {
                for (uint32_t row = 0; row < 16; ++row) {
                    const int32_t valid = int32_t(sub * 32 + strip * 16 + row + 1) - int32_t(block * 16);
                    if (valid >= 16) continue;
                    const uint32_t bits = valid <= 0 ? 0xffffU : (0xffffU << valid) & 0xffffU;
                    uint64_t vectorMask[2] = {bits, 0};
                    Duplicate(mask[strip * 1024 + block * 256 + row * 16], -10000.0f,
                        vectorMask, 1, 1, 8);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        if (scale == 0.0625f) {
            Cast(halfMasks.Get<half>(), masks.Get<float>(), RoundMode::CAST_RINT, 2048);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t i = 0; i < ResidentGroupCount(core); ++i) {
            const auto group = GetResidentGroup(core, i);
            for (uint32_t j = group.begin; j < group.end; j = NextResidentRow(group, j + 2)) {
                const uint32_t flag = ResidentScoreFlag(j);
                CrossCoreWaitFlag<2>(flag);
                NormalizePair(group, i, j, sub, scale);
                CrossCoreSetFlag<2, PIPE_MTE3>(2 + flag);
            }
        }
        Drain();
    }
};
#endif
}
#endif
#endif // __CJ_INLINED_3DF37341171B9506__
// --- END INLINED op_kernel/flash_attention_c14_resident.h ---
using namespace AscendC;
namespace matmul { __aicore__ inline void clearWorkspace(GM_ADDR) {} }

template <typename T, bool Causal, bool HasMask, bool DirectOnly = false, bool Wide = false, bool ScaledWide = false, bool DeepHalf = false>
__aicore__ inline void RunMixed(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask,
    GM_ADDR out, GM_ADDR workspace, const FlashAttentionTilingData& t) {
#if defined(__DAV_C220_VEC__)
    NsFlashAttention::AttentionVector<T, Causal, HasMask, DirectOnly, Wide, ScaledWide, DeepHalf> op;
    op.Run(mask, out, workspace, t, q);
#elif defined(__DAV_C220_CUBE__)
    NsFlashAttention::AttentionCube<T, Causal, HasMask, DirectOnly, ScaledWide, Wide, ScaledWide, DeepHalf> op;
    op.Run(q, k, v, out, workspace, t);
#endif
}

// Keep the fused schedule's code generation independent from the existing direct path.
static __aicore__ __attribute__((noinline)) void RunFused11(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out,
    GM_ADDR workspace, const FlashAttentionTilingData& t) {
#if defined(__DAV_C220_VEC__)
    NsFlashAttention::AttentionVector<half, true, false, true> op;
    op.RunFusedHeadVector(out, workspace, t);
#elif defined(__DAV_C220_CUBE__)
    NsFlashAttention::AttentionCube<half, true, false, true> op;
    op.RunFusedHeadCube(q, k, v, out, workspace, t);
#endif
}

template<uint32_t schMode>
__global__ __aicore__ void flash_attention(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(FlashAttentionTilingData);
    GET_TILING_DATA_WITH_STRUCT(FlashAttentionTilingData, t, tiling);
#if defined(__DAV_C220_VEC__)
    if constexpr (schMode == 0) {
        NsFlashAttention::RunMicroTiny<half,2,16,true>(q,k,v,mask,out,t);
    } else if constexpr (schMode == 1) {
        NsFlashAttention::RunMicroTiny<float,2,32,false,true>(q,k,v,mask,out,t);
    } else if constexpr (schMode == 14) {
        NsFlashAttention::RunBalancedHalf(q,k,v,out,t);
    } else if constexpr (schMode == 4) {
        if (t.seq <= 8 && t.dPad <= 32) NsFlashAttention::DispatchRawTiny<half>(q,k,v,mask,out,t);
        else { NsFlashAttention::SmallAttention<half> op; op.Run(q,k,v,mask,out,t); }
    } else if constexpr (schMode == 5) {
        if (t.seq <= 8 && t.dPad <= 32) NsFlashAttention::DispatchRawTiny<float>(q,k,v,mask,out,t);
        else { NsFlashAttention::SmallAttention<float> op; op.Run(q,k,v,mask,out,t); }
    }
#endif
    if constexpr (schMode == 21) {
#if defined(__DAV_C220_VEC__)
        NsFlashAttention::Resident14Vector op;
        op.Run(workspace, t.scale);
#elif defined(__DAV_C220_CUBE__)
        NsFlashAttention::Resident14Cube op;
        op.Run(q, k, v, out, workspace);
#endif
    } else if constexpr (schMode == 2) {
        if (t.causal) RunMixed<half, true, true>(q, k, v, mask, out, workspace, t);
        else RunMixed<half, false, true>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 3) {
        RunMixed<float, false, true>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 20) {
        RunMixed<float, true, true>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 6) {
        if (t.hasMask) RunMixed<half, false, true, true>(q, k, v, mask, out, workspace, t);
        else RunMixed<half, false, false, true>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 7) {
        if (t.causal) RunMixed<float, true, true, true>(q, k, v, mask, out, workspace, t);
        else if (t.hasMask) RunMixed<float, false, true, true>(q, k, v, mask, out, workspace, t);
        else RunMixed<float, false, false, true>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 8) {
        RunMixed<half, true, false>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 9) {
        RunMixed<half, false, false>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 10) {
        if (t.causal && t.seq <= t.bc && t.dim % 16 == 0)
            RunMixed<float, true, false, true>(q, k, v, mask, out, workspace, t);
        else if (t.causal) RunMixed<float, true, false>(q, k, v, mask, out, workspace, t);
        else RunMixed<float, false, false>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 11) {
        if (t.br > 128 && t.qBlocks == 1) RunFused11(q, k, v, out, workspace, t);
        else RunMixed<half, true, false, true>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode == 12 || schMode == 13) {
        RunMixed<half, (schMode & 1) != 0, true, false, true, true, true>(q, k, v, mask, out, workspace, t);
    } else if constexpr (schMode >= 16 && schMode <= 19) {
        RunMixed<half, (schMode & 1) != 0, false, schMode < 18, true, true>(q, k, v, mask, out, workspace, t);
    }
}
