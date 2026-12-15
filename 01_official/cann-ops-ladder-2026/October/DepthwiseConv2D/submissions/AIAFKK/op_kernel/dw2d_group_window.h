/*!
 * \file dw2d_group_window.h
 * \brief 按通道组复用采样偏移。填充项指向 UB 内的零区，向量计算后仅写回有效输出。
 */

#ifndef DW2D_GROUP_WINDOW_H
#define DW2D_GROUP_WINDOW_H
#include "dw2d_vec_common.h"

namespace NsDepthwiseConv2D
{
// values 以 [通道,tap,输出位置] 排列。Vector 的 repeat 跨通道，在所有通道同时推进一个 tap。
// FP32 先将批量乘积舍入到 FP32，FP16 乘积可精确表示于 FP32；每个输出只用一个按原顺序更新的累加器。
template <typename T>
__aicore__ static inline void ComputeGroupWindows(const LocalTensor<float>& sum, const LocalTensor<T>& values,
                                                  const LocalTensor<T>& patterns, uint32_t channels, uint32_t taps,
                                                  uint32_t span)
{
    constexpr uint32_t block = 32U / sizeof(T);
    const uint8_t outStep = static_cast<uint8_t>(span / 8U);
    const uint8_t viewStep = static_cast<uint8_t>(taps * span / block);
    const BinaryRepeatParams mixed{1, 1, 0, outStep, viewStep, static_cast<uint8_t>(taps)};
    if constexpr (sizeof(T) == sizeof(float)) {
        // 首 tap 直接用 Mul 写入 sum 免清零，后续 tap 全走单指令 MulAddDst<float,float> 融合乘加。
        for (uint32_t col = 0; col < span; col += 64U) {
            const uint64_t lanes = span - col < 64U ? span - col : 64U;
            Mul(sum[col], values[col], patterns, lanes, static_cast<uint8_t>(channels), mixed);
        }
        PipeBarrier<PIPE_V>(); // RAW：后续 FMA 读取首 tap 乘积结果。
        for (uint32_t tap = 1U; tap < taps; ++tap) {
            for (uint32_t col = 0; col < span; col += 64U) {
                const uint64_t lanes = span - col < 64U ? span - col : 64U;
                MulAddDst<float, float>(sum[col], values[tap * span + col], patterns[tap * block], lanes,
                                        static_cast<uint8_t>(channels), mixed);
            }
            PipeBarrier<PIPE_V>(); // RAW：下一 tap 读取当前累加和。
        }
    } else {
        for (uint32_t tap = 0U; tap < taps; ++tap) {
            for (uint32_t col = 0; col < span; col += 64U) {
                const uint64_t lanes = span - col < 64U ? span - col : 64U;
                MulAddDst<float, T>(sum[col], values[tap * span + col], patterns[tap * block], lanes,
                                    static_cast<uint8_t>(channels), mixed);
            }
            PipeBarrier<PIPE_V>(); // RAW：同一输出的下一 tap 读取上一次结果。
        }
    }
    ResetMask();
}

// 每组位于同一 batch，输入、权重、偏置与输出都可按连续通道搬运。
// UB 中仅给各输入和输出平面的尾部补齐。越界索引指向对应的零块，边缘仍显式参与乘法。
template <typename T>
__aicore__ __attribute__((noinline)) void RunGroupWindow(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                         const DepthwiseConv2DTilingData& d, GM_ADDR table)
{
    InitSocState();
    constexpr uint32_t bytes = sizeof(T), block = 32U / bytes;
    const uint32_t group = d.tileRows, inSlot = d.tileWidth, span = d.layoutWidth, taps = d.layoutHeight;
    const uint32_t pixels = d.h * d.w, outputs = d.oh * d.ow, c = d.c;
    const uint32_t groups = d.tilesPerRow, count = span * taps;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    GlobalTensor<uint32_t> seed;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    seed.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(table));
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto input = ub.Alloc<T>(2 * group * inSlot);
    auto indices = ub.Alloc<uint32_t>(group * count);
    auto values = ub.Alloc<T>(group * count);
    auto sum = ub.Alloc<float>(group * span);
    const uint32_t weightSlot = (group * taps + block - 1U) / block * block;
    auto weights = ub.Alloc<T>(weightSlot);
    auto patterns = ub.Alloc<T>(weightSlot * block);
    auto bias = ub.Alloc<float, 8>();
    auto biasPattern = ub.Alloc<float, 64>();
    LocalTensor<T> result;
    if constexpr (sizeof(T) == sizeof(float))
        result = sum;
    else
        result = ub.Alloc<T>(group * span);
    Duplicate(input[group * inSlot], static_cast<T>(0), group * inSlot);
    DataCopy(indices, seed, count);
    const uint32_t bid = GetBlockIdx(), cores = GetBlockNum(), tasks = d.taskCount;
    for (uint32_t task = bid; task < tasks; task += cores) {
        const uint32_t batch = task / groups, col = (task % groups) * group;
        const uint32_t live = c - col < group ? c - col : group;
        const uint64_t plane = static_cast<uint64_t>(batch) * c + col;
        if (inSlot == pixels) {
            DataCopy(input, xGm[plane * pixels], live * pixels);
        } else {
            DataCopyPad(input, xGm[plane * pixels],
                        DataCopyExtParams{static_cast<uint16_t>(live), pixels * bytes, 0, 0, 0},
                        DataCopyPadExtParams<T>{true, 0, static_cast<uint8_t>(inSlot - pixels), static_cast<T>(0)});
        }
        const uint32_t liveTaps = live * taps;
        DataCopyPad(weights, wGm[static_cast<uint64_t>(col) * taps], DataCopyExtParams{1, liveTaps * bytes, 0, 0, 0},
                    DataCopyPadExtParams<T>{true, 0, static_cast<uint8_t>((block - liveTaps % block) % block),
                                            static_cast<T>(0)});
        if (d.hasBias)
            DataCopyPad(bias, bGm[col], DataCopyExtParams{1, live * 4U, 0, 0, 0},
                        DataCopyPadExtParams<float>{true, 0, static_cast<uint8_t>(8U - live), 0.0f});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); // RAW：V 消费该组输入、权重及首组索引。
        if constexpr (sizeof(T) != sizeof(float))
            Duplicate(sum, 0.0f, live * span);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (task == bid) {
            auto grid = indices.template ReinterpretCast<int32_t>();
            for (uint32_t ready = 1; ready < group; ready *= 2) {
                const uint32_t take = ready < group - ready ? ready : group - ready;
                AddsI32Normal(grid[ready * count], grid, static_cast<int32_t>(ready * inSlot * bytes), take * count);
                PipeBarrier<PIPE_V>(); // RAW：倍增及 Gather 读取刚形成的通道地址表。
            }
        }
        Gather(values, input, indices, uint32_t(0), live * count);
        Brcb(patterns, weights, static_cast<uint8_t>((liveTaps + 7U) / 8U), BrcbRepeatParams{1, 8});
        if (d.hasBias)
            Brcb(biasPattern, bias, static_cast<uint8_t>(1), BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>(); // RAW：乘法读取采样值与块广播的权重。
        ComputeGroupWindows(sum, values, patterns, live, taps, span);
        if (d.hasBias) {
            const uint8_t planeStep = static_cast<uint8_t>(span / 8U);
            const BinaryRepeatParams rep{1, 1, 0, planeStep, planeStep, 1};
            for (uint32_t pos = 0; pos < span; pos += 64) {
                const uint64_t lanes = span - pos < 64 ? span - pos : 64;
                Add(sum[pos], sum[pos], biasPattern, lanes, static_cast<uint8_t>(live), rep);
            }
            ResetMask();
            PipeBarrier<PIPE_V>(); // RAW：Cast 读取加偏置后的 FP32 结果。
        }
        if constexpr (sizeof(T) != sizeof(float))
            Cast(result, sum, RoundMode::CAST_RINT, live * span);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); // RAW：写回本组输出。
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (span == outputs)
            DataCopy(yGm[plane * outputs], result, live * outputs);
        else
            DataCopyPad(yGm[plane * outputs], result,
                        DataCopyExtParams{static_cast<uint16_t>(live), outputs * bytes, 0, 0, 0});
        if (task + cores < tasks) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); // WAR：V 已读完要被下一组覆盖的权重、偏置和输入。
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0); // WAR：写回完毕后方可复用输出槽。
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}
} // namespace NsDepthwiseConv2D
#endif
