/*!
 * \file conv_transpose2_d.h
 * \brief Small-channel, phase-tiled Vector kernel.
 */

#ifndef CONVTRANSPOSE2D_H
#define CONVTRANSPOSE2D_H

#include "kernel_operator.h"
#include "conv_transpose2_d_tiling_data.h"

namespace NsConvTranspose2D {
#pragma begin_pipe(V)

using namespace AscendC;

// One core owns a complete (n, co, y parity) plane. Apply each horizontal
// shift once, then reuse that contiguous stream for all vertical taps.
__aicore__ inline void RunAlignedPhase(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                                      const ConvTranspose2DTilingData& t)
{
    const uint32_t ci = t.inChannels;
    const uint32_t co = t.outChannels;
    const uint32_t h = t.height;
    const uint32_t w = t.width;
    const uint32_t plane = h * w;
    const uint32_t length = plane * ci;
    const uint32_t stripes = plane / 64;
    const uint32_t rowsPerStripe = 64 / w;
    const uint32_t k = t.kh * t.kw;
    const uint32_t wp = (k + 7) / 8 * 8;
    const uint32_t block = GetBlockIdx();
    const uint32_t py = block % 2;
    const uint32_t channel = block / 2 % co;
    const uint32_t n = block / 2 / co;
    constexpr uint32_t prefix = 72;
    TPipe pipe;
    TBuf<TPosition::VECCALC> xb, shifted, wb, linear, coefficients, sums, lanes, work, result, phases, bb0, bb1;
    pipe.InitBuffer(xb, (length + 2 * prefix) * 4);
    pipe.InitBuffer(shifted, (length + 2 * prefix) * 4);
    pipe.InitBuffer(wb, ci * wp * 4);
    pipe.InitBuffer(linear, length * 4);
    pipe.InitBuffer(coefficients, k * ci * 32);
    pipe.InitBuffer(sums, length * 4);
    pipe.InitBuffer(lanes, 2 * plane * 4);
    pipe.InitBuffer(work, 2 * ci * 4);
    pipe.InitBuffer(result, 2 * plane * 4);
    pipe.InitBuffer(phases, 2 * plane * 4);
    if (t.hasBias) {
        pipe.InitBuffer(bb0, 32);
        pipe.InitBuffer(bb1, 256);
    }
    GlobalTensor<float> x, weights, y, bias;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
    auto input = xb.Get<float>();
    auto rawW = wb.Get<float>();
    auto order = lanes.Get<int32_t>();
    auto woff = work.Get<int32_t>();
    auto packed = work.Get<float>()[ci];
    auto ix = linear.Get<int32_t>();
    auto coeff = coefficients.Get<float>();
    auto sum = sums.Get<float>();
    auto compact = result.Get<float>();
    DataCopy(input[prefix], x[n * length], length);
    DataCopyPad(rawW, weights[channel * k],
        {static_cast<uint16_t>(ci), k * 4, (co - 1) * k * 4, 0, 0}, {false, 0, 0, 0});
    if (t.hasBias) {
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopyPad(bb0.Get<float>(), bias[channel], {1, 4, 0, 0, 0}, {true, 0, 7, 0});
    }

    for (uint32_t i = 0; i < 8; ++i) {
        ix.SetValue(i, i * 4);
        order.SetValue(i, (i / 2 + i % 2 * plane) * 4);
    }
    for (uint32_t i = 0; i < ci; ++i) {
        woff.SetValue(i, i * wp * 4);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    for (uint32_t len = 8; len < length; len *= 2) {
        const uint32_t remain = length - len;
        Adds(ix[len], ix, static_cast<int32_t>(len * 4), remain < len ? remain : len);
        if (len < 2 * plane) {
            const uint32_t orderRemain = 2 * plane - len;
            Adds(order[len], order, static_cast<int32_t>(len * 2), orderRemain < len ? orderRemain : len);
        }
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (t.hasBias) Brcb(bb1.Get<float>(), bb0.Get<float>(), 1, {1, 8});
    for (uint32_t ky = 0; ky < t.kh; ++ky) {
        const int32_t scaledY = py + static_cast<int32_t>(t.pad) - ky;
        if (scaledY % 2) continue;
        for (uint32_t kx = 0; kx < t.kw; ++kx) {
            const uint32_t tap = ky * t.kw + kx;
            Gather(packed, rawW, woff.ReinterpretCast<uint32_t>(), tap * 4, ci);
            PipeBarrier<PIPE_V>();
            Brcb(coeff[tap * ci * 8], packed, ci / 8, {1, 8});
            PipeBarrier<PIPE_V>();
        }
    }

    for (uint32_t px = 0; px < 2; ++px) {
        Duplicate(sum, 0.0f, length);
        for (uint32_t kx = 0; kx < t.kw; ++kx) {
            const int32_t sx = static_cast<int32_t>(px + t.pad) - kx;
            if (sx % 2) continue;
            const int32_t dx = sx / 2;
            auto src = input;
            uint64_t columns = ~uint64_t{0};
            if (dx != 0) {
                src = shifted.Get<float>();
                Gather(src[prefix], input, ix.ReinterpretCast<uint32_t>(), (prefix + dx) * 4, length);
                columns = 0;
                const uint64_t rowBits = dx < 0 ? ((uint64_t{1} << (w - 1)) - 1) << 1
                                                : (uint64_t{1} << (w - 1)) - 1;
                for (uint32_t r = 0; r < rowsPerStripe; ++r) columns |= rowBits << (r * w);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t ky = 0; ky < t.kh; ++ky) {
                const int32_t sy = static_cast<int32_t>(py + t.pad) - ky;
                if (sy % 2) continue;
                const int32_t dy = sy / 2;
                const uint32_t tap = ky * t.kw + kx;
                const uint8_t repStride = plane / 8;
                for (uint32_t s = 0; s < stripes; ++s) {
                    const int32_t y0 = static_cast<int32_t>(s * rowsPerStripe) + dy;
                    const uint32_t lo = y0 < 0 ? -y0 * w : 0;
                    const uint32_t hi = y0 + rowsPerStripe > h ? (h - y0) * w : 64;
                    if (lo >= hi) continue;
                    const uint64_t valid[2] = {
                        columns & ((hi == 64 ? ~uint64_t{0} : (uint64_t{1} << hi) - 1)
                            ^ ((uint64_t{1} << lo) - 1)), 0};
                    MulAddDst(sum[s * 64], src[prefix + s * 64 + dy * static_cast<int32_t>(w)],
                        coeff[tap * ci * 8], valid, ci, {1, 1, 0, repStride, repStride, 1});
                }
                PipeBarrier<PIPE_V>();
            }
        }
        for (uint32_t live = ci; live > 1; live /= 2) {
            const uint32_t half = live * plane / 2;
            Add(sum, sum, sum[half], half);
            PipeBarrier<PIPE_V>();
        }
        if (t.hasBias) {
            Add(sum, sum, bb1.Get<float>(), uint64_t{64}, stripes, {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();
        }
        Copy(phases.Get<float>()[px * plane], sum, uint64_t{64}, stripes, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
    }
    Gather(compact, phases.Get<float>(), order.ReinterpretCast<uint32_t>(), 0, 2 * plane);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t rowBytes = 2 * w * 4;
    DataCopyPad(y[(n * co + channel) * (4 * plane) + py * 2 * w], compact,
        {static_cast<uint16_t>(h), rowBytes, 0, rowBytes, 0});
}

// A task owns complete output rows, with at most 64 lanes per horizontal phase.
// Tasks are laid out [batch][output channel][phase][row tile],
// with phase 0 tiles followed by phase 1 tiles when stride == 2.
template <typename T>
class SmallVectorKernel {
    static constexpr uint32_t Lanes = 64;
    static constexpr uint32_t Block = 32 / sizeof(T);
    static constexpr uint32_t MaxTaps = 9;

    struct Tap {
        uint64_t columns;
        int64_t dy;
        uint32_t offsetBytes;
        uint32_t weight;
    };

    TPipe pipe;
    TBuf<TPosition::VECCALC> input, indices, baseIndices, channelBases, broadcastBases;
    TBuf<TPosition::VECCALC> rawWeights, weightIndices, packedWeights, weights;
    TBuf<TPosition::VECCALC> rawBias, biasBlocks;
    TBuf<TPosition::VECCALC> samples, sums, storeIndices, interleaved;
    TQue<TPosition::VECOUT, 1> output;
    GlobalTensor<T> x, w, y;
    GlobalTensor<float> bias;
    ConvTranspose2DTilingData t;

    uint32_t phaseWidth, rowsPerTile, phaseZeroTiles, channelPitch, inputPrefix;
    uint32_t weightPitch, packedChannels, storePitch;
    uint32_t tapEnd[4];
    Tap taps[MaxTaps];

    __aicore__ inline static int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    __aicore__ inline static int64_t Max(int64_t a, int64_t b) { return a > b ? a : b; }
    __aicore__ inline static uint32_t Align(uint32_t n, uint32_t a) { return (n + a - 1) / a * a; }

    __aicore__ inline static uint64_t LowBits(uint32_t n)
    {
        return n == Lanes ? ~uint64_t{0} : (uint64_t{1} << n) - 1;
    }

    template <HardEvent E>
    __aicore__ inline void Sync()
    {
        const auto id = pipe.FetchEventID(E);
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }

    __aicore__ inline void MakeTaps()
    {
        uint32_t end = 0;
        for (uint32_t py = 0; py < t.stride; ++py) {
            for (uint32_t px = 0; px < t.stride; ++px) {
                const int64_t columns = (t.ow + t.stride - 1 - px) / t.stride;
                for (uint32_t kh = 0; kh < t.kh; ++kh) {
                    const int64_t scaledY = static_cast<int64_t>(py) + t.pad - kh * t.dilation;
                    if (scaledY % t.stride != 0) continue;
                    const int64_t dy = scaledY / t.stride;
                    for (uint32_t kw = 0; kw < t.kw; ++kw) {
                        const int64_t scaledX = static_cast<int64_t>(px) + t.pad - kw * t.dilation;
                        if (scaledX % t.stride != 0) continue;
                        const int64_t dx = scaledX / t.stride;
                        const int64_t lo = Max(0, -dx);
                        const int64_t hi = Min(columns, t.width - dx);
                        if (lo >= hi) continue;
                        const uint64_t oneRow = LowBits(hi) ^ LowBits(lo);
                        uint64_t columnMask = 0;
                        for (uint32_t j = 0; j < rowsPerTile; ++j) columnMask |= oneRow << (j * phaseWidth);
                        taps[end++] = {
                            columnMask, dy,
                            static_cast<uint32_t>((dy * t.width + dx + inputPrefix) * sizeof(T)),
                            static_cast<uint32_t>(kh * t.kw + kw) * packedChannels * Block
                        };
                    }
                }
                tapEnd[py * 2 + px] = end;
            }
        }
    }

    __aicore__ inline void MakeIndices()
    {
        auto base = baseIndices.Get<int32_t>();
        auto channels = channelBases.Get<int32_t>();
        auto channelBlocks = broadcastBases.Get<int32_t>();
        auto weightOffsets = weightIndices.Get<int32_t>();
        uint32_t lane = 0;
        for (uint32_t row = 0; row < rowsPerTile; ++row) {
            for (uint32_t col = 0; col < phaseWidth; ++col) {
                base.SetValue(lane++, (row * t.width + col) * sizeof(T));
            }
        }
        // The last repeat may contain unused operands; their addresses must
        // nevertheless be legal because Gather precedes the masked multiply.
        while (lane < Lanes) base.SetValue(lane++, 0);
        for (uint32_t ci = 0; ci < packedChannels; ++ci) {
            const uint32_t channel = ci < t.inChannels ? ci : 0;
            channels.SetValue(ci, channel * channelPitch * sizeof(T));
            channels.SetValue(packedChannels + ci, channel * weightPitch * sizeof(T));
        }
        if (t.stride == 2) {
            auto store = storeIndices.Get<uint32_t>();
            const uint32_t phaseOffset = t.inChannels * Lanes;
            for (uint32_t row = 0; row < rowsPerTile; ++row) {
                for (uint32_t col = 0; col < t.ow; ++col) {
                    store.SetValue(row * storePitch + col,
                        (row * phaseWidth + col / 2 + (col % 2) * phaseOffset) * sizeof(float));
                }
                for (uint32_t col = t.ow; col < storePitch; ++col) store.SetValue(row * storePitch + col, 0);
            }
        }
        Sync<HardEvent::S_V>();
        Brcb(channelBlocks, channels, packedChannels / 8, {1, 8});
        for (uint32_t k = 0; k < t.kh * t.kw; ++k) {
            Adds(weightOffsets[k * packedChannels], channels[packedChannels],
                static_cast<int32_t>(k * sizeof(T)), packedChannels);
        }
        PipeBarrier<PIPE_V>();
        Add(indices.Get<int32_t>(), base, channelBlocks, Lanes, t.inChannels, {1, 1, 0, 8, 0, 1});
    }

    __aicore__ inline void LoadInput(int64_t n)
    {
        const uint32_t count = t.inChannels * channelPitch;
        // One contiguous transfer. Gather masks suppress both axes outside
        // the original image, so no materialized per-channel halo is needed.
        DataCopyPad(input.Get<T>()[inputPrefix], x[n * count],
            {1, count * uint32_t(sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});
    }

    __aicore__ inline void LoadWeights(int64_t co)
    {
        const uint32_t bytes = t.kh * t.kw * sizeof(T);
        DataCopyPad(rawWeights.Get<T>(), w[co * t.kh * t.kw],
            {static_cast<uint16_t>(t.inChannels), bytes, uint32_t(t.outChannels - 1) * bytes, 0, 0},
            {false, 0, 0, 0});
        if (t.hasBias) DataCopyPad(rawBias.Get<float>(), bias[co], {1, 4, 0, 0, 0}, {true, 0, 7, 0});
    }

    __aicore__ inline void PrepareWeights()
    {
        auto packed = packedWeights.Get<T>();
        const uint32_t count = t.kh * t.kw * packedChannels;
        Gather(packed, rawWeights.Get<T>(), weightIndices.Get<uint32_t>(), 0, count);
        if (t.hasBias) Brcb(biasBlocks.Get<float>(), rawBias.Get<float>(), 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Brcb(weights.Get<T>(), packed, count / 8, {1, 8});
    }

    __aicore__ inline void GatherInput(LocalTensor<T> dst, const LocalTensor<T> source,
                                      const LocalTensor<uint32_t> offsets, uint32_t base, uint64_t lanes)
    {
        if constexpr (sizeof(T) == 2) {
            // A half gather has 128 lanes: two consecutive channel repeats.
            const uint64_t pairMask[2] = {lanes, lanes};
            const uint32_t pairs = t.inChannels / 2;
            if (pairs != 0) Gather(dst, source, offsets, base, pairMask, pairs, 8);
            if (t.inChannels % 2 != 0) {
                const uint64_t lastMask[2] = {lanes, 0};
                const uint32_t last = pairs * 2 * Lanes;
                Gather(dst[last], source, offsets[last], base, lastMask, 1, 8);
            }
        } else {
            const uint64_t mask[2] = {lanes, 0};
            Gather(dst, source, offsets, base, mask, t.inChannels, 8);
        }
    }

    __aicore__ inline void Accumulate(uint32_t py, uint32_t px, uint32_t row, uint32_t rows, LocalTensor<float> sum)
    {
        const auto source = input.Get<T>();
        const auto offsets = indices.Get<uint32_t>();
        const auto coefficients = weights.Get<T>();
        const uint32_t elements = t.inChannels * Lanes;
        const BinaryRepeatParams repeat{1, 1, 0, Lanes / 8, Lanes / Block, 1};
        const auto sample = samples.Get<T>();
        Duplicate(sum, 0.0f, elements);

        // Start one gather ahead of the multiply. Two UB slots permit reading
        // the preceding tap and issuing the next gather without an extra fence.
        uint64_t previousMask = 0;
        uint32_t previousWeight = 0;
        uint32_t ping = 0;
        const uint32_t group = py * 2 + px;
        for (uint32_t k = group == 0 ? 0 : tapEnd[group - 1]; k < tapEnd[group]; ++k) {
            const Tap tap = taps[k];
            const int64_t iy = row + tap.dy;
            const int64_t lo = Max(0, -iy);
            const int64_t hi = Min(rows, t.height - iy);
            if (lo >= hi) continue;
            // Invalid positions are masked in both instructions, rather than
            // multiplying zero halo values by possibly non-finite weights.
            const uint64_t mask = tap.columns & (LowBits(hi * phaseWidth) ^ LowBits(lo * phaseWidth));
            GatherInput(sample[ping * elements], source, offsets, row * t.width * sizeof(T) + tap.offsetBytes, mask);
            if (previousMask != 0) {
                const uint64_t previous[2] = {previousMask, 0};
                MulAddDst(sum, sample[(ping ^ 1) * elements], coefficients[previousWeight],
                    previous, t.inChannels, repeat);
            }
            PipeBarrier<PIPE_V>();
            previousMask = mask;
            previousWeight = tap.weight;
            ping ^= 1;
        }
        if (previousMask != 0) {
            const uint64_t previous[2] = {previousMask, 0};
            MulAddDst(sum, sample[(ping ^ 1) * elements], coefficients[previousWeight],
                previous, t.inChannels, repeat);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t live = t.inChannels; live > 1;) {
            const uint32_t half = (live + 1) / 2;
            Add(sum, sum, sum[half * Lanes], (live - half) * Lanes);
            PipeBarrier<PIPE_V>();
            live = half;
        }
        if (t.hasBias) {
            Add(sum, sum, biasBlocks.Get<float>(), Lanes, 1, {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ComputeAndStore(int64_t n, int64_t co, uint32_t py, uint32_t row, uint32_t rows)
    {
        auto sum = sums.Get<float>();
        Accumulate(py, 0, row, rows, sum);
        auto dst = output.AllocTensor<T>();
        if (t.stride == 1) {
            if constexpr (sizeof(T) == 2) Cast(dst, sum, RoundMode::CAST_RINT, rows * phaseWidth);
            else Copy(dst, sum, Lanes, 1, {1, 1, 8, 8});
        } else {
            Accumulate(py, 1, row, rows, sum[t.inChannels * Lanes]);
            auto offsets = storeIndices.Get<uint32_t>();
            const uint32_t count = rows * storePitch;
            if constexpr (sizeof(T) == 2) {
                auto packed = interleaved.Get<float>();
                Gather(packed, sum, offsets, 0, count);
                PipeBarrier<PIPE_V>();
                Cast(dst, packed, RoundMode::CAST_RINT, count);
            } else {
                Gather(dst, sum, offsets, 0, count);
            }
        }
        output.EnQue(dst);
        dst = output.DeQue<T>();
        const int64_t base = ((n * t.outChannels + co) * t.oh + row * t.stride + py) * t.ow;
        const uint32_t bytes = t.ow * sizeof(T);
        if (t.stride == 1) {
            DataCopyPad(y[base], dst, {1, rows * bytes, 0, 0, 0});
        } else {
            DataCopyPad(y[base], dst, {static_cast<uint16_t>(rows), bytes, 0, bytes, 0});
        }
        output.FreeTensor(dst);
        // The following task may reuse the sample and sum UB while MTE3
        // drains this tile; only the vector operations need ordering here.
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void Init(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy, const ConvTranspose2DTilingData &td)
    {
        t = td;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(yy));
        if (t.hasBias) bias.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bb));

        phaseWidth = (t.ow + t.stride - 1) / t.stride;
        rowsPerTile = t.smallRows;
        const uint32_t phaseZeroRows = (t.oh + t.stride - 1) / t.stride;
        phaseZeroTiles = (phaseZeroRows + rowsPerTile - 1) / rowsPerTile;
        inputPrefix = t.xLeft;
        channelPitch = t.height * t.width;
        weightPitch = Align(t.kh * t.kw, Block);
        packedChannels = Align(t.inChannels, Block);
        storePitch = Align(t.ow, Block);

        const uint32_t size = t.inChannels * Lanes;
        const uint32_t weightCount = t.kh * t.kw * packedChannels;
        pipe.InitBuffer(input, (inputPrefix + Align(channelPitch * t.inChannels, Block)) * sizeof(T));
        pipe.InitBuffer(indices, size * sizeof(uint32_t));
        pipe.InitBuffer(baseIndices, Lanes * sizeof(int32_t));
        pipe.InitBuffer(channelBases, 2 * packedChannels * sizeof(int32_t));
        pipe.InitBuffer(broadcastBases, 8 * packedChannels * sizeof(int32_t));
        pipe.InitBuffer(rawWeights, weightPitch * t.inChannels * sizeof(T));
        pipe.InitBuffer(weightIndices, weightCount * sizeof(uint32_t));
        pipe.InitBuffer(packedWeights, weightCount * sizeof(T));
        pipe.InitBuffer(weights, weightCount * 32);
        if (t.hasBias) {
            pipe.InitBuffer(rawBias, 32);
            pipe.InitBuffer(biasBlocks, 8 * 32);
        }
        pipe.InitBuffer(samples, 2 * size * sizeof(T));
        pipe.InitBuffer(sums, t.stride * size * sizeof(float));
        const uint32_t outCount = t.stride == 1 ? Lanes : rowsPerTile * storePitch;
        if (t.stride == 2) {
            pipe.InitBuffer(storeIndices, outCount * sizeof(uint32_t));
            if constexpr (sizeof(T) == 2) pipe.InitBuffer(interleaved, outCount * sizeof(float));
        }
        pipe.InitBuffer(output, 2, outCount * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        const int64_t cores = GetBlockNum(), core = GetBlockIdx();
        int64_t first, last;
        // Host requests phase ownership by launching one block per
        // (batch, output channel, y phase) instead of splitting row tiles.
        if (t.stride == 2 && t.oh > 1 && cores == t.batches * t.outChannels * 2 && t.tasks > cores) {
            const int64_t planeStart = core / 2 * t.tiles;
            const int64_t phaseStart = planeStart + phaseZeroTiles;
            first = core % 2 ? phaseStart : planeStart;
            last = core % 2 ? planeStart + t.tiles : phaseStart;
        } else {
            first = t.tasks * core / cores;
            last = t.tasks * (core + 1) / cores;
        }
        if (first == last) return;

        int64_t previousBatch = -1;
        int64_t previousChannel = -1;
        const int64_t plane = first / t.tiles;
        int64_t n = plane / t.outChannels;
        int64_t co = plane % t.outChannels;
        uint32_t tile = first % t.tiles;
        for (int64_t task = first; task < last; ++task) {
            const bool newInput = n != previousBatch;
            const bool newWeights = co != previousChannel;
            if (newInput || newWeights) {
                if (task != first) Sync<HardEvent::V_MTE2>();
                // Weight and bias DMA are independent of the input rows.
                if (newWeights) LoadWeights(co);
                if (newInput) LoadInput(n);
                if (task == first) {
                    MakeTaps();
                    MakeIndices();
                }
                Sync<HardEvent::MTE2_V>();
                if (newWeights) PrepareWeights();
                previousBatch = n;
                previousChannel = co;
            }

            const uint32_t py = tile >= phaseZeroTiles;
            const uint32_t row = (py == 0 ? tile : tile - phaseZeroTiles) * rowsPerTile;
            const uint32_t rows = Min(rowsPerTile, (t.oh + t.stride - 1 - py) / t.stride - row);
            ComputeAndStore(n, co, py, row, rows);
            if (++tile == t.tiles) {
                tile = 0;
                if (++co == t.outChannels) {
                    co = 0;
                    ++n;
                }
            }
        }
    }
};

// Flat-plane zero-halo vector kernel for stride-2, pad-1, 3x3, output_padding=0 FP16 inputs.
// - 3 single-block contiguous MTE2 loads (Wh, Bias, Xh) -> minimal L2 contention
// - Level-0 Cast + Level-0 Gather unpacks (+0, +1, +W, +W+1) in parallel with Brcb(W)
// - 2 waves of Level-0 Mul / MulAddDst across all Ci channels simultaneously
// - Contiguous [Ho, Wo] packing via 1 half-Gather -> 1 single-block MTE3 write
class ShiftPhaseVectorKernel {
    static constexpr int C = 8;
    static constexpr int CoMax = 8;
    static constexpr int MaxPlane = 256;                        // H * W <= 256 (aligned to 64)
    static constexpr int MaxInElems = C * MaxPlane;             // 2048
    static constexpr int MaxRawElems = MaxInElems + 256;        // 2304 (guard tail for shifted Gather)
    static constexpr int WeightBank = C * CoMax * 9;            // 576
    static constexpr int WeightAligned = (WeightBank + 63) & ~63; // 576 (multiple of 64)
    static constexpr int MaxOutElems = 1024;                    // Ho * Wo <= 1024

    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;

    // Static UB layout, all offsets 32-byte aligned (~144 KB total).
    static constexpr uint32_t Wh      = 0;
    static constexpr uint32_t Bias    = Wh + WeightAligned * 2;
    static constexpr uint32_t BiasBlk = Bias + 32;
    static constexpr uint32_t Xh      = BiasBlk + 256;
    static constexpr uint32_t Wf      = Xh + MaxRawElems * 2;
    static constexpr uint32_t Wb      = Wf + WeightAligned * 4;
    static constexpr uint32_t XfRaw   = Wb + WeightAligned * 32;

    static constexpr uint32_t Xf0     = XfRaw + MaxRawElems * 4;
    static constexpr uint32_t Xf1     = Xf0 + MaxInElems * 4;
    static constexpr uint32_t XfW     = Xf1 + MaxInElems * 4;
    static constexpr uint32_t XfW1    = XfW + MaxInElems * 4;

    static constexpr uint32_t See     = XfW1 + MaxInElems * 4;
    static constexpr uint32_t Seo     = See + MaxInElems * 4;
    static constexpr uint32_t Soe     = Seo + MaxInElems * 4;
    static constexpr uint32_t SooA    = Soe + MaxInElems * 4;
    static constexpr uint32_t SooB    = SooA + MaxInElems * 4;

    // 4 contiguous 512-byte phase halves: EvenH0(+0), OddH0(+512), EvenH1(+1024), OddH1(+1536).
    static constexpr uint32_t EvenH0  = SooB + MaxInElems * 4;
    static constexpr uint32_t OddH0   = EvenH0 + MaxPlane * 2;
    static constexpr uint32_t EvenH1  = OddH0 + MaxPlane * 2;
    static constexpr uint32_t OddH1   = EvenH1 + MaxPlane * 2;
    static constexpr uint32_t OutH    = OddH1 + MaxPlane * 2;

    static constexpr uint32_t BaseIdx = OutH + MaxOutElems * 2;
    static constexpr uint32_t FlatIdx = BaseIdx + MaxOutElems * 4;
    static constexpr uint32_t OIdx    = FlatIdx + MaxInElems * 4;
    static constexpr uint32_t OTmp0   = OIdx + MaxOutElems * 4;
    static constexpr uint32_t OTmp1   = OTmp0 + MaxOutElems * 4;
    static constexpr uint32_t OTmp2   = OTmp1 + MaxOutElems * 4;
    static constexpr uint32_t Bytes   = OTmp2 + MaxOutElems * 4;

    template <typename T>
    __aicore__ inline LocalTensor<T> Ub(uint32_t byte) {
        return arena.GetWithOffset<T>((Bytes - byte) / sizeof(T), byte);
    }

    __aicore__ inline static int Max(int a, int b) { return a > b ? a : b; }

public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                               const ConvTranspose2DTilingData &t) {
        const int planeId = GetBlockIdx();
        const int ci = static_cast<int>(t.inChannels);
        const int coCount = static_cast<int>(t.outChannels);
        const int n = planeId / coCount;
        const int co = planeId % coCount;

        const int h = static_cast<int>(t.height);
        const int wi = static_cast<int>(t.width);
        const int ho = static_cast<int>(t.oh);
        const int wo = static_cast<int>(t.ow);

        const int inPlane = h * wi;
        const int xCount = ci * inPlane;
        const uint8_t xCastRep = static_cast<uint8_t>((xCount + 63) / 64);
        const int stripes = (inPlane + 63) / 64;
        const int planeAlign = stripes * 64;
        const int totalInAlign = ci * planeAlign;
        const uint8_t inRep = static_cast<uint8_t>(totalInAlign / 64);
        const uint8_t sRep = static_cast<uint8_t>(stripes);

        const int wCount = ci * coCount * 9;
        const uint8_t wCastRep = static_cast<uint8_t>((wCount + 63) / 64);
        const uint8_t wBrcbRep = static_cast<uint8_t>((wCount + 7) / 8);

        const int outSubCount = ho * wo;
        const uint8_t outRep = static_cast<uint8_t>((outSubCount + 63) / 64);
        const int padOut = static_cast<int>(outRep) * 64;
        const int baseCount = Max(padOut, planeAlign);

        GlobalTensor<half> xx, ww, yy;
        GlobalTensor<float> bb;
        xx.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
        ww.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(w));
        yy.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));
        if (t.hasBias) bb.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b));
        pipe.InitBuffer(arena, Bytes);

        // 3 single-block contiguous MTE2 loads: Wh, Bias, Xh.
        const DataCopyPadExtParams<half> noPadH{false, 0, 0, static_cast<half>(0)};
        const DataCopyExtParams wCopy{1, static_cast<uint32_t>(wCount * sizeof(half)), 0, 0, 0};
        DataCopyPad(Ub<half>(Wh), ww, wCopy, noPadH);
        if (t.hasBias) {
            const DataCopyExtParams bCopy{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            const DataCopyPadExtParams<float> bPad{true, 0, 7, 0.0f};
            DataCopyPad(Ub<float>(Bias), bb[co], bCopy, bPad);
        }
        const int64_t xBase = static_cast<int64_t>(n) * xCount;
        const DataCopyExtParams xCopy{1, static_cast<uint32_t>(xCount * sizeof(half)), 0, 0, 0};
        DataCopyPad(Ub<half>(Xh), xx[xBase], xCopy, noPadH);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Build FlatIdx (channel-aligned byte offsets into XfRaw) & OIdx in parallel during MTE2.
        auto baseIdx = Ub<int32_t>(BaseIdx);
        auto flatIdx = Ub<int32_t>(FlatIdx);
        auto oIdx = Ub<int32_t>(OIdx);
        auto oT0 = Ub<int32_t>(OTmp0);
        auto oT1 = Ub<int32_t>(OTmp1);
        auto oT2 = Ub<int32_t>(OTmp2);
        auto oT0f = Ub<float>(OTmp0);
        const float invWo = 1.00001f / static_cast<float>(wo);

        const UnaryRepeatParams uRep{1, 1, 8, 8};
        const UnaryRepeatParams castInRep{1, 1, 8, 4};
        const UnaryRepeatParams castHRep{1, 1, 4, 8};
        const BinaryRepeatParams bRep{1, 1, 1, 8, 8, 8};

        CreateVecIndex(baseIdx, int32_t{0}, baseCount);
        SetVectorMask<float>(64);
        PipeBarrier<PIPE_V>();

        ShiftLeft<int32_t, false>(flatIdx, baseIdx, int32_t{2}, uint64_t{64}, sRep, uRep);
        Cast<float, int32_t, false>(oT0f, baseIdx, RoundMode::CAST_NONE, uint64_t{64}, outRep, uRep);
        PipeBarrier<PIPE_V>();

        const int inPlaneBytes = inPlane * 4;
        if (ci > 1) {
            Adds<int32_t, false>(flatIdx[planeAlign], flatIdx, inPlaneBytes, uint64_t{64}, sRep, uRep);
        }
        Muls<float, false>(oT0f, oT0f, invWo, uint64_t{64}, outRep, uRep);
        PipeBarrier<PIPE_V>();

        if (ci > 2) {
            const int cnt = (ci - 2 < 2) ? (ci - 2) : 2;
            Adds<int32_t, false>(flatIdx[2 * planeAlign], flatIdx, 2 * inPlaneBytes,
                                 uint64_t{64}, static_cast<uint8_t>(cnt * stripes), uRep);
        }
        Cast<int32_t, float, false>(oT1, oT0f, RoundMode::CAST_TRUNC, uint64_t{64}, outRep, uRep); // oh
        PipeBarrier<PIPE_V>();

        if (ci > 4) {
            const int cnt = ci - 4;
            Adds<int32_t, false>(flatIdx[4 * planeAlign], flatIdx, 4 * inPlaneBytes,
                                 uint64_t{64}, static_cast<uint8_t>(cnt * stripes), uRep);
        }
        Muls<int32_t, false>(oT2, oT1, int32_t(wo), uint64_t{64}, outRep, uRep);      // oh * wo
        ShiftRight<int32_t, false>(oT0, oT1, int32_t{1}, uint64_t{64}, outRep, uRep); // q = oh >> 1
        PipeBarrier<PIPE_V>();

        Sub<int32_t, false>(oIdx, baseIdx, oT2, uint64_t{64}, outRep, bRep);          // col
        ShiftLeft<int32_t, false>(oT2, oT0, int32_t{1}, uint64_t{64}, outRep, uRep);  // q << 1
        Muls<int32_t, false>(oT0, oT0, int32_t(wi * 2), uint64_t{64}, outRep, uRep);  // q * wi * 2
        PipeBarrier<PIPE_V>();

        Sub<int32_t, false>(oT1, oT1, oT2, uint64_t{64}, outRep, bRep);               // py = oh & 1
        ShiftRight<int32_t, false>(oT2, oIdx, int32_t{1}, uint64_t{64}, outRep, uRep); // r = col >> 1
        PipeBarrier<PIPE_V>();

        ShiftLeft<int32_t, false>(oT1, oT1, int32_t{10}, uint64_t{64}, outRep, uRep); // py << 10
        ShiftLeft<int32_t, false>(oT2, oT2, int32_t{1}, uint64_t{64}, outRep, uRep);  // r << 1
        PipeBarrier<PIPE_V>();

        Add<int32_t, false>(oT0, oT0, oT1, uint64_t{64}, outRep, bRep);
        Sub<int32_t, false>(oIdx, oIdx, oT2, uint64_t{64}, outRep, bRep);             // px = col & 1
        PipeBarrier<PIPE_V>();

        Add<int32_t, false>(oT0, oT0, oT2, uint64_t{64}, outRep, bRep);
        ShiftLeft<int32_t, false>(oIdx, oIdx, int32_t{9}, uint64_t{64}, outRep, uRep); // px << 9
        PipeBarrier<PIPE_V>();

        Add<int32_t, false>(oIdx, oIdx, oT0, uint64_t{64}, outRep, bRep);

        // Wait MTE2, then Level-0 Cast weights + input + Brcb(bias) in parallel.
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast<float, half, false>(Ub<float>(Wf), Ub<half>(Wh), RoundMode::CAST_NONE, uint64_t{64}, wCastRep, castInRep);
        Cast<float, half, false>(Ub<float>(XfRaw), Ub<half>(Xh), RoundMode::CAST_NONE, uint64_t{64}, xCastRep, castInRep);
        if (t.hasBias) {
            Brcb(Ub<float>(BiasBlk), Ub<float>(Bias), 1, {1, 8});
        }
        PipeBarrier<PIPE_V>();

        // Level-0 parallel Gathers unpack (+0, +1, +W, +W+1) simultaneously with Brcb(W).
        auto xfRaw = Ub<float>(XfRaw);
        auto xf0 = Ub<float>(Xf0), xf1 = Ub<float>(Xf1);
        auto xfW = Ub<float>(XfW), xfW1 = Ub<float>(XfW1);
        auto flatU32 = Ub<uint32_t>(FlatIdx);
        Brcb(Ub<float>(Wb), Ub<float>(Wf), wBrcbRep, {1, 8});
        Gather(xf0, xfRaw, flatU32, 0, uint64_t{64}, inRep, 8);
        Gather(xfW, xfRaw, flatU32, static_cast<uint32_t>(wi * 4), uint64_t{64}, inRep, 8);
        if (wi > 1) {
            Gather(xf1, xfRaw, flatU32, sizeof(float), uint64_t{64}, inRep, 8);
            Gather(xfW1, xfRaw, flatU32, static_cast<uint32_t>((wi + 1) * 4), uint64_t{64}, inRep, 8);
        }
        SetVectorMask<float>(64);
        PipeBarrier<PIPE_V>();

        // 2-wave Mul + MulAddDst across ALL Ci channels simultaneously.
        auto wb = Ub<float>(Wb)[co * 9 * 8];
        auto sEe = Ub<float>(See), sEo = Ub<float>(Seo);
        auto sOe = Ub<float>(Soe), sOoA = Ub<float>(SooA), sOoB = Ub<float>(SooB);

        const uint8_t chRepStride = static_cast<uint8_t>(planeAlign / 8);
        const uint8_t wRepStride = static_cast<uint8_t>(coCount * 9);
        const uint8_t ciRep = static_cast<uint8_t>(ci);
        const BinaryRepeatParams macRep{1, 1, 0, chRepStride, chRepStride, wRepStride};

        for (int s = 0; s < stripes; ++s) {
            const int off = s * 64;
            Mul<float, false>(sEe[off], xf0[off], wb[4 * 8], uint64_t{64}, ciRep, macRep);
            Mul<float, false>(sEo[off], xf0[off], wb[5 * 8], uint64_t{64}, ciRep, macRep);
            Mul<float, false>(sOe[off], xf0[off], wb[7 * 8], uint64_t{64}, ciRep, macRep);
            if (wi > 1) {
                Mul<float, false>(sOoA[off], xf0[off], wb[8 * 8], uint64_t{64}, ciRep, macRep);
                Mul<float, false>(sOoB[off], xfW[off], wb[2 * 8], uint64_t{64}, ciRep, macRep);
            }
        }
        PipeBarrier<PIPE_V>();

        for (int s = 0; s < stripes; ++s) {
            const int off = s * 64;
            MulAddDst<float, float, false>(sOe[off], xfW[off], wb[1 * 8], uint64_t{64}, ciRep, macRep);
            if (wi > 1) {
                MulAddDst<float, float, false>(sEo[off],  xf1[off],  wb[3 * 8], uint64_t{64}, ciRep, macRep);
                MulAddDst<float, float, false>(sOoA[off], xf1[off],  wb[6 * 8], uint64_t{64}, ciRep, macRep);
                MulAddDst<float, float, false>(sOoB[off], xfW1[off], wb[0 * 8], uint64_t{64}, ciRep, macRep);
            }
        }
        PipeBarrier<PIPE_V>();

        if (wi > 1) {
            Add<float, false>(sOoA, sOoA, sOoB, uint64_t{64}, inRep, bRep);
            PipeBarrier<PIPE_V>();
        }

        for (int live = ci; live > 1;) {
            const int next = (live + 1) / 2;
            const uint8_t cntRep = static_cast<uint8_t>((live - next) * stripes);
            const int halfOff = next * planeAlign;
            Add<float, false>(sEe, sEe, sEe[halfOff], uint64_t{64}, cntRep, bRep);
            Add<float, false>(sEo, sEo, sEo[halfOff], uint64_t{64}, cntRep, bRep);
            Add<float, false>(sOe, sOe, sOe[halfOff], uint64_t{64}, cntRep, bRep);
            if (wi > 1) {
                Add<float, false>(sOoA, sOoA, sOoA[halfOff], uint64_t{64}, cntRep, bRep);
            }
            PipeBarrier<PIPE_V>();
            live = next;
        }

        if (t.hasBias) {
            auto biasBlk = Ub<float>(BiasBlk);
            const BinaryRepeatParams biasRep{1, 1, 0, 8, 8, 0};
            Add<float, false>(sEe, sEe, biasBlk, uint64_t{64}, sRep, biasRep);
            Add<float, false>(sEo, sEo, biasBlk, uint64_t{64}, sRep, biasRep);
            Add<float, false>(sOe, sOe, biasBlk, uint64_t{64}, sRep, biasRep);
            if (wi > 1) {
                Add<float, false>(sOoA, sOoA, biasBlk, uint64_t{64}, sRep, biasRep);
            }
            PipeBarrier<PIPE_V>();
        }

        auto evenH0 = Ub<half>(EvenH0), oddH0 = Ub<half>(OddH0);
        auto evenH1 = Ub<half>(EvenH1), oddH1 = Ub<half>(OddH1);
        Cast<half, float, false>(evenH0, sEe, RoundMode::CAST_RINT, uint64_t{64}, sRep, castHRep);
        Cast<half, float, false>(oddH0,  sEo, RoundMode::CAST_RINT, uint64_t{64}, sRep, castHRep);
        Cast<half, float, false>(evenH1, sOe, RoundMode::CAST_RINT, uint64_t{64}, sRep, castHRep);
        if (wi > 1) {
            Cast<half, float, false>(oddH1, sOoA, RoundMode::CAST_RINT, uint64_t{64}, sRep, castHRep);
        }
        PipeBarrier<PIPE_V>();

        // Pack entire contiguous [Ho, Wo] plane in UB, then 1 single-block MTE3 write.
        Gather(Ub<half>(OutH), evenH0, Ub<uint32_t>(OIdx), 0, outSubCount);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        const int64_t outBase = static_cast<int64_t>(planeId) * outSubCount;
        const DataCopyExtParams yCopy{1, static_cast<uint32_t>(outSubCount * sizeof(half)), 0, 0, 0};
        DataCopyPad(yy[outBase], Ub<half>(OutH), yCopy);
    }
};

// Pure AIV_ONLY zero-scalar FP32 kernel for stride=2, pad=1, dilation=1, K=3x3, op=1 (Ho=2H, Wo=2W)
// when all Ci channels fit in UB simultaneously. Uses Brcb + Level-0 Mul/MulAddDst across all Ci
// channels in 2 waves (zero GetValue, zero Axpy, zero scalar loops, 1 contiguous MTE3 write).
class Stride2Pad1K3F32VectorKernel {
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                               const ConvTranspose2DTilingData& t) {
        const uint32_t N = static_cast<uint32_t>(t.batches);
        const uint32_t Ci = static_cast<uint32_t>(t.inChannels);
        const uint32_t Co = static_cast<uint32_t>(t.outChannels);
        const uint32_t H = static_cast<uint32_t>(t.height);
        const uint32_t W = static_cast<uint32_t>(t.width);
        const uint32_t ow = static_cast<uint32_t>(t.ow);
        const uint32_t rowHalves = static_cast<uint32_t>(t.tiles);
        const uint32_t subH = H / rowHalves;
        const uint32_t P = subH * W;
        const uint32_t stripes = P / 64;
        const uint32_t plane = H * W;
        const uint32_t yPlane = static_cast<uint32_t>(t.oh * t.ow);
        const uint32_t chStride = (((subH + 1) * W + 63) / 64) * 64;
        const uint32_t totalTasks = N * Co * rowHalves;
        const uint32_t task = GetBlockIdx();
        if (task >= totalTasks) return;

        const uint32_t rHalf = task % rowHalves;
        const uint32_t planeId = task / rowHalves;
        const uint32_t co = planeId % Co;
        const uint32_t batch = planeId / Co;
        const uint32_t rStart = rHalf * subH;
        const bool hasNextRow = (rStart + subH < H);
        const uint32_t inRows = hasNextRow ? (subH + 1) : subH;
        const uint32_t loadElems = inRows * W;
        const uint32_t outCount = 4 * P;
        const uint8_t outRep = static_cast<uint8_t>(outCount / 64);

        // Layout inside UB (all 32-byte aligned):
        uint32_t off = 0;
        const uint32_t wRawOff = off;    off += Ci * 16 * 4;
        const uint32_t wbOff = off;      off += Ci * 16 * 8 * 4;
        const uint32_t biasOff = off;    off += 8 * 4;
        const uint32_t biasBlkOff = off; off += 64 * 4;
        const uint32_t xInOff = off;     off += Ci * chStride * 4;
        const uint32_t rIdxOff = off;    off += P * 4;
        const uint32_t s00Off = off;     off += Ci * P * 4;
        const uint32_t s01Off = off;     off += Ci * P * 4;
        const uint32_t s10Off = off;     off += Ci * P * 4;
        const uint32_t s11aOff = off;    off += Ci * P * 4;
        const uint32_t s11bOff = off;    off += Ci * P * 4;
        const uint32_t s01rOff = off;    off += Ci * P * 4;
        const uint32_t outBufOff = off;  off += outCount * 4;
        const uint32_t outIdxOff = off;  off += outCount * 4;
        const uint32_t tmp0Off = off;    off += outCount * 4;
        const uint32_t tmp1Off = off;    off += outCount * 4;
        const uint32_t tmp2Off = off;    off += outCount * 4;
        const uint32_t baseIdxOff = off; off += outCount * 4;

        pipe.InitBuffer(ub, off);
        auto wRaw = ub.GetWithOffset<float>(Ci * 16, wRawOff);
        auto wb = ub.GetWithOffset<float>(Ci * 16 * 8, wbOff);
        auto biasRaw = ub.GetWithOffset<float>(8, biasOff);
        auto biasBlk = ub.GetWithOffset<float>(64, biasBlkOff);
        auto xIn = ub.GetWithOffset<float>(Ci * chStride, xInOff);
        auto rIdxI = ub.GetWithOffset<int32_t>(P, rIdxOff);
        auto rIdxU = ub.GetWithOffset<uint32_t>(P, rIdxOff);
        auto s00 = ub.GetWithOffset<float>(Ci * P, s00Off);
        auto s01 = ub.GetWithOffset<float>(Ci * P, s01Off);
        auto s10 = ub.GetWithOffset<float>(Ci * P, s10Off);
        auto s11a = ub.GetWithOffset<float>(Ci * P, s11aOff);
        auto s11b = ub.GetWithOffset<float>(Ci * P, s11bOff);
        auto s01r = ub.GetWithOffset<float>(Ci * P, s01rOff);
        auto outBuf = ub.GetWithOffset<float>(outCount, outBufOff);
        auto outIdxI = ub.GetWithOffset<int32_t>(outCount, outIdxOff);
        auto outIdxU = ub.GetWithOffset<uint32_t>(outCount, outIdxOff);
        auto t0 = ub.GetWithOffset<int32_t>(outCount, tmp0Off);
        auto t0f = ub.GetWithOffset<float>(outCount, tmp0Off);
        auto t1 = ub.GetWithOffset<int32_t>(outCount, tmp1Off);
        auto t2 = ub.GetWithOffset<int32_t>(outCount, tmp2Off);
        auto baseIdx = ub.GetWithOffset<int32_t>(outCount, baseIdxOff);

        GlobalTensor<float> x, w, b, y;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
        if (t.hasBias) b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));

        // Issue all 3 MTE2 loads immediately (weights for this co, bias for this co, input slice for all Ci).
        DataCopyPad(wRaw, w[co * 9],
            {static_cast<uint16_t>(Ci), 9 * 4, static_cast<uint32_t>((Co - 1) * 9 * 4), 0, 0},
            {false, 0, 0, 0});
        if (t.hasBias) {
            DataCopyPad(biasRaw, b[co], {1, 4, 0, 0, 0}, {true, 0, 7, 0.0f});
        }
        const int64_t xBatchBase = static_cast<int64_t>(batch) * Ci * plane + static_cast<int64_t>(rStart) * W;
        DataCopy(xIn, x[xBatchBase],
            {static_cast<uint16_t>(Ci), static_cast<uint16_t>(loadElems / 8),
             static_cast<uint16_t>((plane - loadElems) / 8),
             static_cast<uint16_t>((chStride - loadElems) / 8)});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Build rightIdx (for all Ci channels) and outIdx (for all 4*P outputs) in parallel during MTE2!
        const UnaryRepeatParams uRep{1, 1, 8, 8};
        const BinaryRepeatParams bRep{1, 1, 1, 8, 8, 8};
        const float invOw = 1.00001f / static_cast<float>(static_cast<int32_t>(ow));

        CreateVecIndex(baseIdx, int32_t{0}, outCount);
        CreateVecIndex(rIdxI, int32_t{1}, P);
        SetVectorMask<float>(64);
        PipeBarrier<PIPE_V>();

        Muls<int32_t, false>(rIdxI, rIdxI, int32_t{4}, uint64_t{64}, static_cast<uint8_t>(stripes), uRep);
        Cast<float, int32_t, false>(t0f, baseIdx, RoundMode::CAST_NONE, uint64_t{64}, outRep, uRep);
        PipeBarrier<PIPE_V>();

        Muls<float, false>(t0f, t0f, invOw, uint64_t{64}, outRep, uRep);
        PipeBarrier<PIPE_V>();
        Cast<int32_t, float, false>(t1, t0f, RoundMode::CAST_TRUNC, uint64_t{64}, outRep, uRep); // oh

        PipeBarrier<PIPE_V>();

        Muls<int32_t, false>(t2, t1, int32_t(ow), uint64_t{64}, outRep, uRep);
        ShiftRight<int32_t, false>(t0, t1, int32_t{1}, uint64_t{64}, outRep, uRep); // r = oh >> 1

        PipeBarrier<PIPE_V>();

        Sub<int32_t, false>(outIdxI, baseIdx, t2, uint64_t{64}, outRep, bRep);      // col
        ShiftLeft<int32_t, false>(t2, t0, int32_t{1}, uint64_t{64}, outRep, uRep);  // r << 1
        Muls<int32_t, false>(t0, t0, int32_t(W * 4), uint64_t{64}, outRep, uRep);   // r * W * 4

        PipeBarrier<PIPE_V>();

        Sub<int32_t, false>(t1, t1, t2, uint64_t{64}, outRep, bRep);                // py = oh & 1
        ShiftRight<int32_t, false>(t2, outIdxI, int32_t{1}, uint64_t{64}, outRep, uRep); // c = col >> 1

        PipeBarrier<PIPE_V>();

        const int32_t phaseBytes = static_cast<int32_t>(Ci * P * 4);
        Muls<int32_t, false>(t1, t1, 2 * phaseBytes, uint64_t{64}, outRep, uRep);   // py * 2 * phaseBytes
        ShiftLeft<int32_t, false>(baseIdx, t2, int32_t{1}, uint64_t{64}, outRep, uRep); // c << 1
        ShiftLeft<int32_t, false>(t2, t2, int32_t{2}, uint64_t{64}, outRep, uRep);  // c * 4
        PipeBarrier<PIPE_V>();

        Add<int32_t, false>(t0, t0, t1, uint64_t{64}, outRep, bRep);
        Sub<int32_t, false>(outIdxI, outIdxI, baseIdx, uint64_t{64}, outRep, bRep); // px = col & 1
        PipeBarrier<PIPE_V>();

        Add<int32_t, false>(t0, t0, t2, uint64_t{64}, outRep, bRep);
        Muls<int32_t, false>(outIdxI, outIdxI, phaseBytes, uint64_t{64}, outRep, uRep); // px * phaseBytes
        PipeBarrier<PIPE_V>();

        Add<int32_t, false>(outIdxI, outIdxI, t0, uint64_t{64}, outRep, bRep);

        // Wait for MTE2, zero per-channel tail of xIn, Brcb weights & bias.
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t zeroTail = chStride - loadElems;
        if (zeroTail > 0) {
            const uint64_t tailMask = zeroTail < 64 ? zeroTail : 64;
            const uint8_t chStrBlks = static_cast<uint8_t>(chStride / 8);
            for (uint32_t z = 0; z < zeroTail; z += 64) {
                const uint64_t cnt = (zeroTail - z) < 64 ? (zeroTail - z) : 64;
                Duplicate<float>(xIn[loadElems + z], 0.0f, cnt, static_cast<uint8_t>(Ci), 1, chStrBlks);
            }
        }
        Brcb(wb, wRaw, static_cast<uint8_t>(Ci * 2), {1, 8});
        if (t.hasBias) {
            Brcb(biasBlk, biasRaw, 1, {1, 8});
        }
        PipeBarrier<PIPE_V>();

        const uint8_t chRepStride = static_cast<uint8_t>(P / 8);
        const uint8_t inRepStride = static_cast<uint8_t>(chStride / 8);
        const uint8_t wRepStride = 16;
        const uint8_t ciRep = static_cast<uint8_t>(Ci);
        const BinaryRepeatParams macRep{1, 1, 0, chRepStride, inRepStride, wRepStride};

        for (uint32_t s = 0; s < stripes; ++s) {
            const uint32_t offS = s * 64;
            Mul<float, false>(s00[offS],  xIn[offS],      wb[4 * 8], uint64_t{64}, ciRep, macRep);
            Mul<float, false>(s01[offS],  xIn[offS],      wb[5 * 8], uint64_t{64}, ciRep, macRep);
            Mul<float, false>(s10[offS],  xIn[offS],      wb[7 * 8], uint64_t{64}, ciRep, macRep);
            Mul<float, false>(s11a[offS], xIn[offS],      wb[8 * 8], uint64_t{64}, ciRep, macRep);
            Mul<float, false>(s11b[offS], xIn[offS], wb[6 * 8], uint64_t{64}, ciRep, macRep);
            Mul<float, false>(s01r[offS], xIn[offS], wb[3 * 8], uint64_t{64}, ciRep, macRep);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t s = 0; s < stripes; ++s) {
            const uint32_t offS = s * 64;
            MulAddDst<float, float, false>(s10[offS], xIn[W + offS], wb[1 * 8], uint64_t{64}, ciRep, macRep);
            MulAddDst<float, float, false>(s11a[offS], xIn[W + offS], wb[2 * 8], uint64_t{64}, ciRep, macRep);
            MulAddDst<float, float, false>(s11b[offS], xIn[W + offS], wb[0 * 8], uint64_t{64}, ciRep, macRep);
        }
        PipeBarrier<PIPE_V>();

        // Tree-reduce across all Ci channels.
        for (uint32_t live = Ci; live > 1;) {
            const uint32_t next = (live + 1) / 2;
            const uint8_t cntRep = static_cast<uint8_t>((live - next) * stripes);
            const uint32_t halfOff = next * P;
            Add<float, false>(s00,  s00,  s00[halfOff],  uint64_t{64}, cntRep, bRep);
            Add<float, false>(s01,  s01,  s01[halfOff],  uint64_t{64}, cntRep, bRep);
            Add<float, false>(s10,  s10,  s10[halfOff],  uint64_t{64}, cntRep, bRep);
            Add<float, false>(s11a, s11a, s11a[halfOff], uint64_t{64}, cntRep, bRep);
            Add<float, false>(s11b, s11b, s11b[halfOff], uint64_t{64}, cntRep, bRep);
            Add<float, false>(s01r, s01r, s01r[halfOff], uint64_t{64}, cntRep, bRep);
            PipeBarrier<PIPE_V>();
            live = next;
        }

        const auto right01 = outBuf, right11 = outBuf[P];
        Gather(right01, s01r, rIdxU, 0, P);
        Gather(right11, s11b, rIdxU, 0, P);
        PipeBarrier<PIPE_V>();
        uint64_t lastLane[2] = {1ULL << 7, 0};
        Duplicate(right01[W - 8], 0.0f, lastLane, static_cast<uint8_t>(subH), 1, static_cast<uint8_t>(W / 8));
        Duplicate(right11[W - 8], 0.0f, lastLane, static_cast<uint8_t>(subH), 1, static_cast<uint8_t>(W / 8));
        SetVectorMask<float>(64);
        PipeBarrier<PIPE_V>();
        Add(s01, s01, right01, P);
        Add(s11a, s11a, right11, P);
        PipeBarrier<PIPE_V>();
        Gather(outBuf, s00, outIdxU, 0, uint64_t{64}, outRep, 8);
        if (t.hasBias) {
            PipeBarrier<PIPE_V>();
            Add<float, false>(outBuf, outBuf, biasBlk, uint64_t{64}, outRep,
                {1, 1, 0, 8, 8, 0});
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(y[static_cast<int64_t>(planeId) * yPlane + static_cast<int64_t>(2 * rStart) * ow],
            outBuf, outCount);
    }
};

// Pure AIV_ONLY FP16 kernel for stride=1, K=3x3 (arbitrary pad & dilation) small-MAC shapes.
class Stride1K3F16VectorKernel {
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                               const ConvTranspose2DTilingData& t) {
        const uint32_t N = static_cast<uint32_t>(t.batches);
        const uint32_t Ci = static_cast<uint32_t>(t.inChannels);
        const uint32_t Co = static_cast<uint32_t>(t.outChannels);
        const uint32_t H = static_cast<uint32_t>(t.height);
        const uint32_t W = static_cast<uint32_t>(t.width);
        const uint32_t oh = static_cast<uint32_t>(t.oh);
        const uint32_t ow = static_cast<uint32_t>(t.ow);
        const int32_t pad = static_cast<int32_t>(t.pad);
        const int32_t d = static_cast<int32_t>(t.dilation);
        const uint32_t rowHalves = static_cast<uint32_t>(t.tiles);
        const uint32_t totalTasks = N * Co * rowHalves;
        const uint32_t blkIdx = GetBlockIdx();
        const uint32_t blkNum = GetBlockNum();
        if (blkIdx >= totalTasks) return;

        const uint32_t maxOutRows = (oh + rowHalves - 1) / rowHalves;
        const uint32_t maxInRows = maxOutRows + 2 * static_cast<uint32_t>(d) < H
            ? (maxOutRows + 2 * static_cast<uint32_t>(d)) : H;
        const uint32_t wPitch = ((ow + 15) / 16) * 16;
        const uint32_t wElems = ((Ci * Co * 9 + 15) / 16) * 16;
        const uint32_t biasElems = ((Co + 7) / 8) * 8;
        const uint32_t xHalfStrideMax = ((maxInRows * W + 15) / 16) * 16;
        const uint32_t xHalfElems = Ci * xHalfStrideMax;
        const uint32_t xChElems = ((maxInRows * W + 15) / 16) * 16 + 16;
        const uint32_t shiftElems = maxInRows * wPitch;
        const uint32_t accElems = maxOutRows * wPitch;

        uint32_t off = 0;
        const uint32_t wHalfOff = off;   off += wElems * 2;
        off = ((off + 31) / 32) * 32;
        const uint32_t wF32Off = off;    off += wElems * 4;
        const uint32_t biasOff = off;    off += biasElems * 4;
        const uint32_t xHalfOff = off;   off += xHalfElems * 2;
        off = ((off + 31) / 32) * 32;
        const uint32_t xChOff = off;     off += xChElems * 4;
        const uint32_t xS0Off = off;     off += shiftElems * 4;
        const uint32_t xS1Off = off;     off += shiftElems * 4;
        const uint32_t xS2Off = off;     off += shiftElems * 4;
        const uint32_t idx0Off = off;    off += shiftElems * 4;
        const uint32_t idx1Off = off;    off += shiftElems * 4;
        const uint32_t idx2Off = off;    off += shiftElems * 4;
        const uint32_t acc0Off = off;    off += accElems * 4;
        const uint32_t acc1Off = off;    off += accElems * 4;
        const uint32_t acc2Off = off;    off += accElems * 4;
        const uint32_t outHOff = off;    off += accElems * 2;

        pipe.InitBuffer(ub, 160 * 1024);
        auto wHalf = ub.GetWithOffset<half>(wElems, wHalfOff);
        auto wF32 = ub.GetWithOffset<float>(wElems, wF32Off);
        auto biasBuf = ub.GetWithOffset<float>(biasElems, biasOff);
        auto xHalf = ub.GetWithOffset<half>(xHalfElems, xHalfOff);
        auto xCh = ub.GetWithOffset<float>(xChElems, xChOff);
        auto xS0 = ub.GetWithOffset<float>(shiftElems, xS0Off);
        auto xS1 = ub.GetWithOffset<float>(shiftElems, xS1Off);
        auto xS2 = ub.GetWithOffset<float>(shiftElems, xS2Off);
        LocalTensor<uint32_t> kwIdx[3] = {
            ub.GetWithOffset<uint32_t>(shiftElems, idx0Off),
            ub.GetWithOffset<uint32_t>(shiftElems, idx1Off),
            ub.GetWithOffset<uint32_t>(shiftElems, idx2Off)
        };
        auto acc0 = ub.GetWithOffset<float>(accElems, acc0Off);
        auto acc1 = ub.GetWithOffset<float>(accElems, acc1Off);
        auto acc2 = ub.GetWithOffset<float>(accElems, acc2Off);
        auto outH = ub.GetWithOffset<half>(accElems, outHOff);

        GlobalTensor<half> x, w, y;
        GlobalTensor<float> b;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
        if (t.hasBias) b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));

        // Load & cast all weights and bias once.
        DataCopyPad(wHalf, w, {1, Ci * Co * 9 * 2, 0, 0, 0}, {false, 0, 0, 0});
        if (t.hasBias) {
            DataCopyPad(biasBuf, b, {1, Co * 4, 0, 0, 0}, {false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(wF32, wHalf, RoundMode::CAST_NONE, wElems);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        // Precompute kwIdx[0..2] for up to maxInRows rows; invalid cols map to zeroSlot at end of xCh.
        // Build row 0 on scalar (3 * wPitch ops), then vector-broadcast rows 1..maxInRows-1 with Adds + Mins.
        const uint32_t zeroSlotBytes = (xChElems - 8) * 4;
        Duplicate(xCh[xChElems - 8], 0.0f, 8);
        for (uint32_t kw = 0; kw < 3; ++kw) {
            const int32_t shift = pad - static_cast<int32_t>(kw) * d;
            for (uint32_t c = 0; c < wPitch; ++c) {
                const int32_t iw = static_cast<int32_t>(c) + shift;
                const uint32_t baseOff = (c < ow && iw >= 0 && iw < static_cast<int32_t>(W))
                    ? static_cast<uint32_t>(iw * 4) : zeroSlotBytes;
                kwIdx[kw].SetValue(c, baseOff);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if (maxInRows > 1) {
            const int32_t rowByteStep = static_cast<int32_t>(W * 4);
            const int32_t clampBytes = static_cast<int32_t>(zeroSlotBytes);
            for (uint32_t kw = 0; kw < 3; ++kw) {
                auto idxI = ub.GetWithOffset<int32_t>(shiftElems, kw == 0 ? idx0Off : (kw == 1 ? idx1Off : idx2Off));
                for (uint32_t r = 1; r < maxInRows; ++r) {
                    Adds(idxI[r * wPitch], idxI, static_cast<int32_t>(r) * rowByteStep, wPitch);
                }
            }
            PipeBarrier<PIPE_V>();
            const uint32_t tailElems = (maxInRows - 1) * wPitch;
            for (uint32_t kw = 0; kw < 3; ++kw) {
                auto idxI = ub.GetWithOffset<int32_t>(shiftElems, kw == 0 ? idx0Off : (kw == 1 ? idx1Off : idx2Off));
                Mins(idxI[wPitch], idxI[wPitch], clampBytes, tailElems);
            }
            PipeBarrier<PIPE_V>();
        }

        const uint32_t plane = H * W;
        const uint32_t yPlane = oh * ow;
        const uint32_t outSrcGap = wPitch / 16 - (ow + 15) / 16;

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        for (uint32_t task = blkIdx; task < totalTasks; task += blkNum) {
            const uint32_t hIdx = task % rowHalves;
            const uint32_t planeId = task / rowHalves;
            const uint32_t co = planeId % Co;
            const uint32_t batch = planeId / Co;
            const uint32_t ohStart = hIdx * (oh / rowHalves);
            const uint32_t ohEnd = (hIdx + 1 == rowHalves) ? oh : (ohStart + oh / rowHalves);
            const uint32_t rows = ohEnd - ohStart;

            const int32_t ihLo = static_cast<int32_t>(ohStart) + pad - 2 * d;
            const int32_t ihHi = static_cast<int32_t>(ohEnd - 1) + pad + 1;
            const uint32_t ihMin = ihLo > 0 ? static_cast<uint32_t>(ihLo) : 0;
            const uint32_t ihMax = ihHi < static_cast<int32_t>(H) ? static_cast<uint32_t>(ihHi) : H;
            const uint32_t inRows = ihMin < ihMax ? (ihMax - ihMin) : 0;
            const uint32_t inChElems = inRows * W;
            const uint32_t inShiftElems = inRows * wPitch;

            if (inRows > 0) {
                const int64_t xBase = (static_cast<int64_t>(batch) * Ci) * plane + static_cast<int64_t>(ihMin) * W;
                if ((inChElems % 16 == 0) && (plane % 16 == 0)) {
                    DataCopy(xHalf, x[xBase], {static_cast<uint16_t>(Ci),
                        static_cast<uint16_t>(inChElems / 16),
                        static_cast<uint16_t>((plane - inChElems) / 16), 0});
                } else {
                    DataCopyPad(xHalf, x[xBase],
                        {static_cast<uint16_t>(Ci), inChElems * 2, (plane - inChElems) * 2, 0, 0},
                        {false, 0, 0, static_cast<half>(0)});
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            const float initVal = t.hasBias ? biasBuf.GetValue(co) : 0.0f;
            const uint32_t outAccElems = rows * wPitch;
            Duplicate(acc0, initVal, outAccElems);
            Duplicate(acc1, 0.0f, outAccElems);
            Duplicate(acc2, 0.0f, outAccElems);
            if (inRows > 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            PipeBarrier<PIPE_V>();

            const uint32_t xHalfStride = ((inChElems + 15) / 16) * 16;
            const uint32_t realStride = ((inChElems % 16 == 0) && (plane % 16 == 0)) ? inChElems : xHalfStride;

            for (uint32_t ci = 0; ci < Ci && inRows > 0; ++ci) {
                Cast(xCh, xHalf[ci * realStride], RoundMode::CAST_NONE, inChElems);
                PipeBarrier<PIPE_V>();
                Gather(xS0, xCh, kwIdx[0], 0, inShiftElems);
                Gather(xS1, xCh, kwIdx[1], 0, inShiftElems);
                Gather(xS2, xCh, kwIdx[2], 0, inShiftElems);
                PipeBarrier<PIPE_V>();

                const uint32_t wOffCh = (ci * Co + co) * 9;
                for (uint32_t kh = 0; kh < 3; ++kh) {
                    const int32_t baseIy = static_cast<int32_t>(ohStart) + pad - static_cast<int32_t>(kh) * d;
                    const int32_t lo = baseIy < 0 ? -baseIy : 0;
                    const int32_t hi = static_cast<int32_t>(H) - baseIy < static_cast<int32_t>(rows)
                        ? (static_cast<int32_t>(H) - baseIy) : static_cast<int32_t>(rows);
                    if (lo >= hi) continue;
                    const uint32_t cnt = static_cast<uint32_t>(hi - lo) * wPitch;
                    const uint32_t dstOff = static_cast<uint32_t>(lo) * wPitch;
                    const uint32_t srcOff = static_cast<uint32_t>(baseIy + lo - static_cast<int32_t>(ihMin)) * wPitch;
                    const float w0 = wF32.GetValue(wOffCh + kh * 3 + 0);
                    const float w1 = wF32.GetValue(wOffCh + kh * 3 + 1);
                    const float w2 = wF32.GetValue(wOffCh + kh * 3 + 2);
                    Axpy(acc0[dstOff], xS0[srcOff], w0, cnt);
                    Axpy(acc1[dstOff], xS1[srcOff], w1, cnt);
                    Axpy(acc2[dstOff], xS2[srcOff], w2, cnt);
                    PipeBarrier<PIPE_V>();
                }
            }

            Add(acc0, acc0, acc1, outAccElems);
            PipeBarrier<PIPE_V>();
            Add(acc0, acc0, acc2, outAccElems);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            Cast(outH, acc0, RoundMode::CAST_RINT, outAccElems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(y[static_cast<int64_t>(planeId) * yPlane + static_cast<int64_t>(ohStart) * ow],
                outH, {static_cast<uint16_t>(rows), ow * 2, outSrcGap, 0, 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
    }
};

#pragma end_pipe
} // namespace NsConvTranspose2D
#endif // CONVTRANSPOSE2D_H

#ifndef CANNJUDGE_CONVTRANSPOSE2D_KERNEL_PREFIX_H
#define CANNJUDGE_CONVTRANSPOSE2D_KERNEL_PREFIX_H

namespace NsConvTranspose2D {
using namespace AscendC;
#pragma begin_pipe(V)

__aicore__ inline void TinyLinearIndices(LocalTensor<int32_t> index, int32_t count, int32_t step) {
#pragma unroll 8
    for (int32_t lane = 0; lane < 8; ++lane) {
        index.SetValue(lane, lane * step);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    for (int32_t done = 8; done < count; done *= 2) {
        const int32_t left = count - done;
        Adds(index[done], index, done * step, left < done ? left : done);
        PipeBarrier<PIPE_V>();
    }
}

#ifndef CANNJUDGE_PRIVATE_362C15965428618E4394_H
#define CANNJUDGE_PRIVATE_362C15965428618E4394_H

constexpr uint32_t kCompactRowPitch = 2 * kCompactRowLanes;
constexpr uint32_t kCompactBandPitch = (kCompactBandRows + 1) * kCompactRowPitch;
constexpr uint32_t kCompactVectorLanes = 256 / sizeof(float);

struct CompactOrder {
    uint32_t bytes[kCompactRowLanes][3 * kCompactVectorLanes]{};
};

constexpr CompactOrder MakeCompactOrder() {
    CompactOrder offsets{};
    for (uint32_t width = 1; width <= kCompactRowLanes; ++width) {
        const uint32_t columns = width + 2;
        for (uint32_t shift = 0; shift < 3; ++shift) {
            for (uint32_t row = 0; row < kCompactBandRows; ++row) {
                for (uint32_t col = 0; col < columns; ++col) {
                    offsets.bytes[width - 1][shift * kCompactVectorLanes + row * columns + col] =
                        (shift * kCompactBandPitch + row * kCompactRowPitch +
                         kCompactRowLanes + col - shift) * sizeof(float);
                }
            }
        }
    }
    return offsets;
}
alignas(256) static __gm__ const CompactOrder compactOrder = MakeCompactOrder();

__aicore__ inline void RunCompactRows(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy, uint32_t descriptor) {
    constexpr uint32_t lanes = kCompactRowLanes, bandPitch = kCompactBandPitch;
    constexpr uint32_t taps = 9, repeat = kCompactVectorLanes, channelPitch = 3 * bandPitch;
    constexpr uint32_t maxInput = 2 * (kCompactBandRows - 1) * lanes * kCompactRowChannels;
    constexpr uint32_t weightOffset = maxInput * sizeof(float);
    constexpr uint32_t biasOffset = weightOffset + kCompactRowWeights * sizeof(float);
    constexpr uint32_t coeffOffset = biasOffset + 32;
    constexpr uint32_t coeffCount = kCompactRowWeights * lanes;
    constexpr uint32_t sumOffset = coeffOffset + (coeffCount + repeat) * sizeof(float);
    constexpr uint32_t indexOffset = sumOffset + kCompactRowChannels * channelPitch * sizeof(float);
    constexpr uint32_t outOffset = indexOffset + 3 * repeat * sizeof(uint32_t);
    LocalTensor<float> input(TPosition::VECCALC, 0, maxInput);
    LocalTensor<float> rawWeight(TPosition::VECCALC, weightOffset, kCompactRowWeights);
    LocalTensor<float> rawBias(TPosition::VECCALC, biasOffset, lanes);
    LocalTensor<float> coeff(TPosition::VECCALC, coeffOffset, coeffCount);
    LocalTensor<float> bias(TPosition::VECCALC, coeffOffset + coeffCount * sizeof(float), repeat);
    LocalTensor<float> sum(TPosition::VECCALC, sumOffset, kCompactRowChannels * channelPitch);
    LocalTensor<uint32_t> index(TPosition::VECCALC, indexOffset, 3 * repeat);
    LocalTensor<float> out(TPosition::VECCALC, outOffset, 3 * repeat);
    const uint32_t ci = descriptor & 7, co = (descriptor >> 3) & 31;
    const uint32_t h = (descriptor >> 8) & 15, width = (descriptor >> 12) & 15;
    const uint32_t bandRows = (descriptor >> 16) & 7;
    const bool hasBias = (descriptor >> 19) & 1;
    const uint32_t oh = h + 2, ow = width + 2;
    const uint32_t task = GetBlockIdx(), plane = task >> 1;
    const bool trailing = task & 1;
    const uint32_t first = trailing ? bandRows : 0;
    const uint32_t batch = (plane * (descriptor >> 20)) >> 11;
    const uint32_t channel = plane - batch * co;
    const uint32_t rows = trailing ? oh - bandRows : bandRows;
    const uint32_t inPlane = h * width;
    const uint32_t weightStride = co * taps;
    const uint32_t weightCount = ci * weightStride;

    GlobalTensor<float> x, w, y;
    GlobalTensor<uint32_t> map;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
    map.SetGlobalBuffer(const_cast<__gm__ uint32_t*>(compactOrder.bytes[width - 1]));
    const auto xBase = x[batch * ci * inPlane];
    if (width % lanes == 0) {
        DataCopy(input, xBase, ci * inPlane);
    } else {
        DataCopyPad(input, xBase,
            {static_cast<uint16_t>(ci * h), static_cast<uint32_t>(width * sizeof(float)), 0, 0, 0},
            {true, 0, static_cast<uint8_t>(lanes - width), 0.0f});
    }
    DataCopyPad(rawWeight, w, {1, static_cast<uint32_t>(weightCount * sizeof(float)), 0, 0, 0},
                {false, 0, 0, 0});
    DataCopy(index, map, 3 * repeat);
    if (hasBias) {
        GlobalTensor<float> b;
        b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopyPad(rawBias, b[channel], {1, sizeof(float), 0, 0, 0}, {false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate(sum, 0.0f, ci * channelPitch);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Brcb(coeff, rawWeight, (weightCount + lanes - 1) / lanes, {1, lanes});
    if (hasBias) Brcb(bias, rawBias, 1, {1, lanes});
    PipeBarrier<PIPE_V>();

    const auto weights = coeff[channel * taps * lanes];
    const BinaryRepeatParams rep{2, 1, 0, channelPitch / lanes, static_cast<uint8_t>(h),
                                 static_cast<uint8_t>(weightStride)};
#pragma unroll
    for (int32_t ky = 0; ky < 3; ++ky) {
        const int32_t start = static_cast<int32_t>(first) - ky;
        const int32_t lo = trailing ? 0 : ky;
        const int32_t limit = trailing ? static_cast<int32_t>(h) - start : static_cast<int32_t>(h) + ky;
        const int32_t hi = limit < static_cast<int32_t>(rows) ? limit : rows;
        if (lo >= hi) continue;
        const auto src = input[(trailing ? start : 0) * lanes];
        const auto dst = sum[lo * kCompactRowPitch + lanes];
        const auto wt = weights[ky * 3 * lanes];
        SetVectorMask<float>(uint64_t(hi - lo) * lanes);
        MulAddDst<float, float, false>(dst, src, wt, repeat, ci, rep);
        MulAddDst<float, float, false>(dst[bandPitch], src, wt[lanes], repeat, ci, rep);
        MulAddDst<float, float, false>(dst[2 * bandPitch], src, wt[2 * lanes], repeat, ci, rep);
        PipeBarrier<PIPE_V>();
    }
    if (ci > 2) {
        Add(sum, sum, sum[2 * channelPitch], (ci - 2) * channelPitch);
        PipeBarrier<PIPE_V>();
    }
    if (ci > 1) Add(sum, sum, sum[channelPitch], channelPitch);
    PipeBarrier<PIPE_V>();
    Gather(out, sum, index, 0, 3 * repeat);
    PipeBarrier<PIPE_V>();
    const uint64_t count = rows * ow;
    Add(out, out, out[repeat], count);
    if (hasBias) Add(out[2 * repeat], out[2 * repeat], bias, count, 1, {1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Add(out, out, out[2 * repeat], count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y[(plane * oh + first) * ow], out,
                {1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0});
}
#endif  // CANNJUDGE_PRIVATE_362C15965428618E4394_H
#ifndef CANNJUDGE_PRIVATE_98A681C86F0FA8CAF9E3_H
#define CANNJUDGE_PRIVATE_98A681C86F0FA8CAF9E3_H
constexpr uint32_t kCompactMinPositions = 3 * 16 + 1;

struct CompactHalfMaps {
    int32_t in[kHalfShiftPositions - kCompactMinPositions + 1][kHalfShiftInputOffsets]{};
    int32_t right[kHalfShiftRightOffsets]{};
    int32_t order[16][kHalfShiftOutputOffsets]{};
};

constexpr CompactHalfMaps MakeCompactHalfMaps() {
    CompactHalfMaps maps{};
    for (uint32_t spatial = kCompactMinPositions; spatial <= kHalfShiftPositions; ++spatial) {
        for (uint32_t ch = 0; ch < 8; ++ch)
            for (uint32_t p = 0; p < kHalfShiftPositions; ++p)
                maps.in[spatial - kCompactMinPositions][ch * kHalfShiftPositions + p] = 2 * (ch * spatial + p);
    }
    for (uint32_t p = 0; p < kHalfShiftRightOffsets; ++p) maps.right[p] = p * sizeof(float);
    for (uint32_t w = 1; w <= 16; ++w) {
        const uint32_t ow = 2 * w - 1;
        for (uint32_t p = 0; p < kHalfShiftOutputOffsets; ++p) {
            const uint32_t row = p / ow, col = p % ow;
            const uint32_t phase = (row & 1) + 2 * (col & 1);
            const uint32_t cell = row / 2 * w + col / 2;
            maps.order[w - 1][p] = cell < kHalfShiftPositions ? 2 * (phase * kHalfShiftPositions + cell) : 0;
        }
    }
    return maps;
}
alignas(256) static __gm__ const auto compactHalfMaps = MakeCompactHalfMaps();

// One AIV computes a zero-halo band of stride-two, pad-one 3x3 output.
template<bool Compact = false, bool SmallChannels = false, typename Plan = ConvTranspose2DTilingData>
__aicore__ inline void RunShiftHalf(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                                  const Plan& t) {
    constexpr uint32_t channels = 8;
    constexpr uint32_t capacity = Compact ? 64 : 256;
    constexpr uint32_t rowPitch = 32, pairPitch = 2 * rowPitch;
    constexpr uint32_t outputCapacity = (Compact ? 8 : 16) * pairPitch;
    constexpr uint32_t weights = channels * channels * 9;
    constexpr uint32_t weightOff = 0;
    constexpr uint32_t coeffOff = weightOff + ((weights * 2 + 31) / 32) * 32;
    constexpr uint32_t biasOff = coeffOff + weights * 32;
    constexpr uint32_t biasBlockOff = biasOff + 32;
    constexpr uint32_t rawOff = biasBlockOff + 256;
    constexpr uint32_t packedOff = rawOff + (channels * capacity + 96) * 2;
    constexpr uint32_t downOff = packedOff + channels * capacity * 2;
    constexpr uint32_t sumOff = downOff + channels * capacity * 2;
    constexpr uint32_t rightOff = sumOff + (channels * 6 * capacity + 8) * 4;
    constexpr uint32_t downIdxOff = rightOff + 2 * capacity * 4;
    constexpr uint32_t rightIdxOff = downIdxOff + channels * capacity * 4;
    constexpr uint32_t rightIndexCapacity = 2 * capacity + (Compact ? kHalfShiftWeightOffsets : 0);
    constexpr uint32_t orderOff = rightIdxOff + rightIndexCapacity * 4;
    constexpr uint32_t hwOff = orderOff + outputCapacity * 4;
    constexpr uint32_t rowsOff = hwOff + 4 * capacity * 2;
    constexpr uint32_t resultOff = rowsOff + outputCapacity * 2;
    constexpr uint32_t maskOff = resultOff + outputCapacity * 2;

    const uint32_t task = GetBlockIdx();
    const uint32_t co = t.outChannels;
    const uint32_t ci = t.inChannels;
    uint32_t n;
    if constexpr (Compact) n = (task * t.reciprocal) >> 11;
    else n = task / co;
    const uint32_t channel = task - n * co;
    const uint32_t plane = task;
    const uint32_t h = t.height, width = t.width;
    const uint32_t oh = t.oh, ow = t.ow;
    const uint32_t inputPlane = h * width;
    const bool useAxpy = SmallChannels || (!Compact && ci <= 4);
    const uint32_t pos = useAxpy ? ((inputPlane + 15) / 16) * 16 : (Compact ? capacity : t.alignedPhase);
    const uint32_t channelSums = 6 * pos;
    const uint32_t orderCount = ((oh + 1) / 2) * pairPitch;
    const uint32_t liveOut = oh * ow;
    const uint32_t alignedOut = (liveOut + 15) / 16 * 16;

    GlobalTensor<half> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
    LocalTensor<half> wr(TPosition::VECCALC, weightOff, ((weights * 2 + 31) / 32) * 16);
    LocalTensor<half> wb(TPosition::VECCALC, coeffOff, weights * 16);
    LocalTensor<float> br(TPosition::VECCALC, biasOff, 8);
    LocalTensor<float> bv(TPosition::VECCALC, biasBlockOff, 64);
    LocalTensor<half> xr(TPosition::VECCALC, rawOff, channels * capacity + 96);
    LocalTensor<half> x0(TPosition::VECCALC, packedOff, channels * capacity);
    LocalTensor<half> x1(TPosition::VECCALC, downOff, channels * capacity);
    LocalTensor<float> sums(TPosition::VECCALC, sumOff, channels * 6 * capacity + 8);
    LocalTensor<float> rv(TPosition::VECCALC, rightOff, 2 * capacity);
    LocalTensor<int32_t> downMap(TPosition::VECCALC, downIdxOff, channels * capacity);
    LocalTensor<int32_t> rightMap(TPosition::VECCALC, rightIdxOff, rightIndexCapacity);
    LocalTensor<int32_t> order(TPosition::VECCALC, orderOff, outputCapacity);
    LocalTensor<half> hw(TPosition::VECCALC, hwOff, 4 * capacity);
    LocalTensor<half> rows(TPosition::VECCALC, rowsOff, outputCapacity);
    LocalTensor<half> out(TPosition::VECCALC, resultOff, outputCapacity);
    LocalTensor<uint32_t> keep(TPosition::VECCALC, maskOff, 8);

    const DataCopyPadExtParams<half> noPad{false, 0, 0, half(0)};
    const uint32_t weightCount = ci * co * 9;
    // Single contiguous MTE2 burst for W and single contiguous MTE2 burst for X.
    DataCopyPad(wr, w, {1, weightCount * 2, 0, 0, 0}, noPad);
    DataCopyPad(xr, x[n * ci * inputPlane], {1, ci * inputPlane * 2, 0, 0, 0}, noPad);
    if (t.hasBias) {
        GlobalTensor<float> b;
        b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopyPad(br, b[channel], {1, 4, 0, 0, 0}, {true, 0, 7, 0.0f});
    }
    if constexpr (Compact) {
        GlobalTensor<int32_t> map;
        map.SetGlobalBuffer(const_cast<__gm__ int32_t*>(compactHalfMaps.in[inputPlane - kCompactMinPositions]));
        DataCopy(downMap, map, ci * pos);
        map.SetGlobalBuffer(const_cast<__gm__ int32_t*>(compactHalfMaps.right));
        DataCopy(rightMap, map, 2 * pos);
        map.SetGlobalBuffer(const_cast<__gm__ int32_t*>(compactHalfMaps.order[width - 1]));
        DataCopy(order, map, alignedOut);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (useAxpy) SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

    Duplicate(sums, 0.0f, useAxpy ? (9u * pos) : ((Compact ? channels : ci) * channelSums));
    if constexpr (!Compact) {
        const uint32_t rowMask = (uint32_t{1} << ow) - 1;
    #pragma unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            keep.SetValue(i, rowMask);
        }
    #pragma unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            order.SetValue(i, static_cast<int32_t>(((i / 2) + (i % 2) * 2 * pos) * 2));
            downMap.SetValue(i, static_cast<int32_t>(i * 2));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        // Merge downMap + order + rightMap doubling onto shared PipeBarriers (cuts 15 barriers -> 7).
        Adds(order[8], order, int32_t{8}, 8);
        Adds(downMap[8], downMap, int32_t{16}, 8);
        PipeBarrier<PIPE_V>();
        Adds(order[16], order, int32_t{16}, 16);
        Adds(downMap[16], downMap, int32_t{32}, 16);
        PipeBarrier<PIPE_V>();
        Adds(order[rowPitch], order, static_cast<int32_t>(pos * 2), rowPitch);
        Adds(downMap[32], downMap, int32_t{64}, 32);
        PipeBarrier<PIPE_V>();
        uint32_t oDone = pairPitch, oAdv = width * 2;
        for (uint32_t dDone = 64; dDone < 2 * pos; dDone *= 2) {
            const uint32_t dCnt = 2 * pos - dDone < dDone ? 2 * pos - dDone : dDone;
            Adds(downMap[dDone], downMap, static_cast<int32_t>(dDone * 2), dCnt);
            if (oDone < orderCount) {
                const uint32_t oCnt = orderCount - oDone < oDone ? orderCount - oDone : oDone;
                Adds(order[oDone], order, static_cast<int32_t>(oAdv), oCnt);
                oDone *= 2;
                oAdv *= 2;
            }
            PipeBarrier<PIPE_V>();
        }
        ShiftLeft(rightMap, downMap, int32_t{1}, 2 * pos);
        for (uint32_t done = 1; done < ci; done *= 2) {
            const uint32_t left = ci - done;
            Adds(downMap[done * pos], downMap, static_cast<int32_t>(done * inputPlane * 2),
                 (left < done ? left : done) * pos);
            if (oDone < orderCount) {
                const uint32_t oCnt = orderCount - oDone < oDone ? orderCount - oDone : oDone;
                Adds(order[oDone], order, static_cast<int32_t>(oAdv), oCnt);
                oDone *= 2;
                oAdv *= 2;
            }
            PipeBarrier<PIPE_V>();
        }
        while (oDone < orderCount) {
            const uint32_t oCnt = orderCount - oDone < oDone ? orderCount - oDone : oDone;
            Adds(order[oDone], order, static_cast<int32_t>(oAdv), oCnt);
            oDone *= 2;
            oAdv *= 2;
            PipeBarrier<PIPE_V>();
        }

    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const auto downOffsets = downMap.ReinterpretCast<uint32_t>();
    if (useAxpy) {
        // Channel 0 of xr is already 32B-aligned; only gather channels 1..ci-1 for x0!
        if (ci > 1) Gather(x0[pos], xr, downOffsets[pos], 0, (ci - 1) * pos);
        Gather(x1, xr, downOffsets, width * 2, ci * pos);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        const float biasVal = t.hasBias ? br.GetValue(0) : 0.0f;
        PipeBarrier<PIPE_V>();
        auto s0 = sums;
        auto s1a = sums[pos];
        auto s2 = sums[2 * pos];
        auto s3a = sums[3 * pos];
        auto s4 = sums[4 * pos];
        auto s5a = sums[5 * pos];
        auto s1b = sums[6 * pos];
        auto s3b = sums[7 * pos];
        auto s5b = sums[8 * pos];
        const uint32_t wStride = co * 9;
        const uint32_t wOffBase = channel * 9;
        // The final odd row is discarded, so every tap can share the same counter mask.
        const UnaryRepeatParams mac{1, 1, 8, 4};
        SetMaskCount();
        SetVectorMask<float, MaskMode::COUNTER>(inputPlane);
        for (uint32_t c = 0; c < ci; ++c) {
            const uint32_t wBase = c * wStride + wOffBase;
            const auto in0 = (c == 0) ? xr : x0[c * pos];
            const auto in1 = x1[c * pos];
            const half w0 = wr.GetValue(wBase + 0);
            const half w1 = wr.GetValue(wBase + 1);
            const half w2 = wr.GetValue(wBase + 2);
            const half w3 = wr.GetValue(wBase + 3);
            const half w4 = wr.GetValue(wBase + 4);
            const half w5 = wr.GetValue(wBase + 5);
            const half w6 = wr.GetValue(wBase + 6);
            const half w7 = wr.GetValue(wBase + 7);
            const half w8 = wr.GetValue(wBase + 8);
            Axpy<float, half, false>(s0, in0, w4, 64, 1, mac);
            Axpy<float, half, false>(s1a, in0, w7, 64, 1, mac);
            Axpy<float, half, false>(s2, in0, w5, 64, 1, mac);
            Axpy<float, half, false>(s3a, in0, w8, 64, 1, mac);
            Axpy<float, half, false>(s4, in0, w3, 64, 1, mac);
            Axpy<float, half, false>(s5a, in0, w6, 64, 1, mac);
            Axpy<float, half, false>(s1b, in1, w1, 64, 1, mac);
            Axpy<float, half, false>(s3b, in1, w2, 64, 1, mac);
            Axpy<float, half, false>(s5b, in1, w0, 64, 1, mac);
            PipeBarrier<PIPE_V>();
        }
        Add<float, false>(s1a, s1a, s1b, 64, 1, {1, 1, 1, 8, 8, 8});
        Add<float, false>(s3a, s3a, s3b, 64, 1, {1, 1, 1, 8, 8, 8});
        Add<float, false>(s5a, s5a, s5b, 64, 1, {1, 1, 1, 8, 8, 8});
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
        Gather(rv, sums[4 * pos], rightMap.ReinterpretCast<uint32_t>(), sizeof(float), 2 * pos);
        if (t.hasBias) {
            Adds(sums, sums, biasVal, 4 * pos);
        }
        PipeBarrier<PIPE_V>();
        Add(sums[2 * pos], sums[2 * pos], rv, 2 * pos);
    } else {
        Gather(x0, xr, downOffsets, 0, ci * pos);
        Gather(x1, xr, downOffsets, width * 2, ci * pos);
        Brcb(wb, wr, (weightCount + 7) / 8, {1, 8});
        wb = wb[channel * 9 * 16];
        if (t.hasBias) Brcb(bv, br, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams mac{1, 1, 0, static_cast<uint8_t>(channelSums / 8),
            static_cast<uint8_t>(pos / 16), static_cast<uint8_t>(co * 9)};
        for (uint32_t off = 0; off < pos; off += 64) {
            const auto in = x0[off];
            MulAddDst(sums[off], in, wb[4 * 16], uint64_t{64}, ci, mac);
            MulAddDst(sums[pos + off], in, wb[7 * 16], uint64_t{64}, ci, mac);
            MulAddDst(sums[2 * pos + off], in, wb[5 * 16], uint64_t{64}, ci, mac);
            MulAddDst(sums[3 * pos + off], in, wb[8 * 16], uint64_t{64}, ci, mac);
            MulAddDst(sums[4 * pos + off], in, wb[3 * 16], uint64_t{64}, ci, mac);
            MulAddDst(sums[5 * pos + off], in, wb[6 * 16], uint64_t{64}, ci, mac);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t off = 0; off < pos; off += 64) {
            const auto in = x1[off];
            MulAddDst(sums[pos + off], in, wb[1 * 16], uint64_t{64}, ci, mac);
            MulAddDst(sums[3 * pos + off], in, wb[2 * 16], uint64_t{64}, ci, mac);
            MulAddDst(sums[5 * pos + off], in, wb[0], uint64_t{64}, ci, mac);
        }
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(64);
        if constexpr (Compact) {
            // Fold the complete eight-channel capacity. Inactive input channels
            // have zero accumulators and participate in the same reduction tree.
#pragma unroll
            for (uint32_t span = channels / 2; span; span >>= 1) {
                Add<float, false>(sums, sums, sums[span * 6 * capacity], 64,
                    span * 6, {1,1,1,8,8,8});
                PipeBarrier<PIPE_V>();
            }
        } else {
        for (uint32_t live = ci; live > 1;) {
            const uint32_t next = (live + 1) / 2;
            Add<float, false>(sums, sums, sums[next * channelSums], 64,
                (live - next) * channelSums / 64, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            live = next;
        }
        }
        Gather(rv, sums[4 * pos], rightMap.ReinterpretCast<uint32_t>(), sizeof(float), 2 * pos);
        if (t.hasBias) {
            Add(sums, sums, bv, uint64_t{64}, 4 * pos / 64, {1, 1, 0, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        Add(sums[2 * pos], sums[2 * pos], rv, 2 * pos);
    }
    PipeBarrier<PIPE_V>();
    Cast(hw, sums, RoundMode::CAST_RINT, 4 * pos);
    PipeBarrier<PIPE_V>();
    if constexpr (Compact) {
        Gather(out, hw, order.ReinterpretCast<uint32_t>(), 0, alignedOut);
    } else {
        Gather(rows, hw, order.ReinterpretCast<uint32_t>(), 0, orderCount);
        PipeBarrier<PIPE_V>();
        uint64_t kept = 0;
        GatherMask(out, rows, keep.ReinterpretCast<uint16_t>(), false, 0,
            {1, static_cast<uint16_t>((orderCount + 127) / 128), 8, 0}, kept);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y[plane * oh * ow], out, {1, oh * ow * 2, 0, 0, 0});
}

#endif  // CANNJUDGE_PRIVATE_98A681C86F0FA8CAF9E3_H
#ifndef CANNJUDGE_PRIVATE_102A728D0F5A4A4B558B_H
#define CANNJUDGE_PRIVATE_102A728D0F5A4A4B558B_H
template<uint32_t Rows>
struct HalfChannelBlockOrderMap {
    static constexpr uint32_t weightOffsets = 256;
    uint32_t address[weightOffsets + Rows * 4 * 16]{};
};
template<uint32_t Width, uint32_t Rows>
constexpr HalfChannelBlockOrderMap<Rows> MakeHalfChannelBlockOrderMap(uint32_t width = Width) {
    HalfChannelBlockOrderMap<Rows> m{};
    constexpr uint32_t rows = Rows, rowPitch = 17, sites = rows * rowPitch;
    for (uint32_t ci = 0; ci < 16; ++ci) {
        for (uint32_t tap = 0; tap < 9; ++tap) {
            m.address[(ci / 8) * 128 + tap * 8 + ci % 8] = (ci * 16 + tap) * sizeof(float);
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t py = 0; py < 2; ++py) {
            for (uint32_t c = 0; c < width; ++c) {
                for (uint32_t px = 0; px < 2; ++px) {
                    const uint32_t outIdx = (2 * r + py) * (2 * width) + (2 * c + px);
                    const uint32_t phase = py + 2 * px;
                    m.address[HalfChannelBlockOrderMap<Rows>::weightOffsets + outIdx] =
                        (phase * sites + r * rowPitch + c) * sizeof(float);
                }
            }
        }
    }
    return m;
}
template<uint32_t Width, uint32_t Rows>
alignas(256) static __gm__ const HalfChannelBlockOrderMap<Rows> halfChannelBlockOrderMap =
    MakeHalfChannelBlockOrderMap<Width, Rows>();


template<uint32_t Rows>
struct ChannelTailOrder {
    HalfChannelBlockOrderMap<Rows> maps[16];
};

template<uint32_t Rows>
constexpr ChannelTailOrder<Rows> MakeChannelTailOrder() {
    ChannelTailOrder<Rows> order{};
    for (uint32_t width = 1; width <= 16; ++width)
        order.maps[width - 1] = MakeHalfChannelBlockOrderMap<16, Rows>(width);
    return order;
}

template<uint32_t Rows>
alignas(256) static __gm__ const ChannelTailOrder<Rows> channelTailOrder = MakeChannelTailOrder<Rows>();

template<uint32_t SourcePitch, uint32_t DestinationPitch>
__aicore__ inline void TransposeFloatChannels(LocalTensor<float> dst, LocalTensor<float> src,
                                              uint8_t repeats) {
    uint64_t from[16], to[16];
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        from[i] = srcBase + (i & 7) * SourcePitch * 4 + (i >> 3) * 32;
        to[i] = dstBase + ((i >> 1) + (i & 1) * 8) * 32;
    }
    TransDataTo5HD<float>(to, from, {false, false, repeats,
        static_cast<uint16_t>(repeats == 1 ? 0 : DestinationPitch),
        static_cast<uint16_t>(repeats == 1 ? 0 : 2)});
}

struct ChannelBlockPlan {
    uint32_t outChannels, height, tiles, hasBias;
    uint32_t oh, ow;
    __aicore__ ChannelBlockPlan(uint32_t bits, uint32_t coHigh)
        : outChannels((bits & 2047) | (coHigh << 11)), height((bits >> 12) & 32767),
          tiles((bits & (1u << 11)) ? 1u : (height + 7) / 8), hasBias((bits >> 27) & 1),
          oh(2 * height), ow(16 << ((bits >> 29) & 1)) {}
};

template<uint32_t Width, uint32_t Groups, uint32_t Rows, bool WidthTail = false>
__aicore__ inline void RunChannelBlockTile(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                                          const ChannelBlockPlan& t, uint32_t task) {
    // Eight rows fit each vector tile. A physical row is two 32-byte
    // source blocks, followed by one packed right-halo position.
    constexpr uint32_t width = Width, rows = Rows, ci = Groups * 8;
    constexpr uint32_t groups = Groups, rawPitch = (rows + 1) * 16;
    constexpr uint32_t rowPitch = 17, sites = rows * rowPitch, haloSites = sites + rowPitch + 1;
    constexpr uint32_t stream = sites * 8, groupSize = 5 * stream, outCount = 4 * rows * width;
    constexpr uint32_t xOff = 0, packedOff = xOff + ci * rawPitch * 4;
    constexpr uint32_t wOff = packedOff + groups * haloSites * 32;
    constexpr uint32_t wtOff = wOff + ci * 16 * 4, bOff = wtOff + ci * 16 * 4;
    constexpr uint32_t bvOff = bOff + 32, accOff = bvOff + 32;
    constexpr uint32_t sumSize = 5 * sites;
    constexpr uint32_t reduceOff = accOff + groups * groupSize * 4;
    constexpr uint32_t weightOffsets = HalfChannelBlockOrderMap<Rows>::weightOffsets;
    constexpr uint32_t mapOff = reduceOff + groups * sumSize * 4, outOff = mapOff + (weightOffsets + outCount) * 4;
    static_assert(outOff + outCount * 4 <= kPhaseUbBytes);
    LocalTensor<float> raw(TPosition::VECCALC, xOff, ci * rawPitch);
    LocalTensor<float> x(TPosition::VECCALC, packedOff, groups * haloSites * 8);
    LocalTensor<float> wr(TPosition::VECCALC, wOff, ci * 16);
    LocalTensor<float> w(TPosition::VECCALC, wtOff, ci * 16);
    LocalTensor<float> br(TPosition::VECCALC, bOff, 8);
    LocalTensor<float> bias(TPosition::VECCALC, bvOff, 8);
    LocalTensor<float> acc(TPosition::VECCALC, accOff, groups * groupSize);
    LocalTensor<float> sum(TPosition::VECCALC, reduceOff, groups * sumSize);
    LocalTensor<uint32_t> map(TPosition::VECCALC, mapOff, weightOffsets + outCount);
    LocalTensor<float> out(TPosition::VECCALC, outOff, outCount);

    const uint32_t plane = task / t.tiles, band = task % t.tiles;
    const uint32_t channel = plane % t.outChannels, n = plane / t.outChannels;
    const uint32_t liveWidth = WidthTail ? t.ow / 2 : width;
    const uint32_t inputPlane = t.height * liveWidth, first = band * rows;
    const uint32_t remaining = t.height - first;
    const uint32_t live = remaining < rows ? remaining : rows;
    const uint32_t loaded = remaining < rows + 1 ? remaining : rows + 1;
    const uint32_t liveOut = 4 * live * liveWidth;
    GlobalTensor<float> gx, gw, gb, gy;
    GlobalTensor<uint32_t> gmOrder;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
    gw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
    const int64_t at = static_cast<int64_t>(n) * ci * inputPlane + first * liveWidth;
    if constexpr (WidthTail) {
        gmOrder.SetGlobalBuffer(const_cast<__gm__ uint32_t*>(channelTailOrder<rows>.maps[liveWidth - 1].address));
        constexpr uint32_t dmaLanes = 32 / sizeof(float);
        const uint32_t padded = (liveWidth + dmaLanes - 1) / dmaLanes * dmaLanes;
        Duplicate(raw, 0.0f, ci * rawPitch);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        for (uint32_t c = 0; c < ci; ++c) {
            DataCopyPad(raw[c * rawPitch], gx[at + c * inputPlane],
                {static_cast<uint16_t>(loaded), static_cast<uint32_t>(liveWidth * sizeof(float)), 0,
                 (width - padded) / dmaLanes, 0},
                {true, 0, static_cast<uint8_t>(padded - liveWidth), 0.0f});
        }
    } else {
        gmOrder.SetGlobalBuffer(const_cast<__gm__ uint32_t*>(halfChannelBlockOrderMap<width, rows>.address));
    }

    if constexpr (!WidthTail && width == 16) {
        const uint32_t count = loaded * width;
        DataCopy(raw, gx[at], {uint16_t(ci), uint16_t(count / 8),
            uint16_t((inputPlane - count) / 8), uint16_t((rawPitch - count) / 8)});
    } else if constexpr (!WidthTail) {
#pragma unroll
        for (uint32_t c = 0; c < ci; ++c) {
            DataCopyPad(raw[c * rawPitch], gx[at + c * inputPlane],
                {static_cast<uint16_t>(loaded), width * 4, 0, 0, 0},
                {true, 0, 8, 0.0f});
        }
    }
    DataCopyPad(wr, gw[channel * 9], {uint16_t(ci), 36, (static_cast<uint32_t>(t.outChannels) - 1u) * 36u, 0, 0},
        {false, 0, 0, 0.0f});
    if (t.hasBias) DataCopyPad(br, gb[channel], {1, 4, 0, 0, 0}, {false, 0, 0, 0.0f});
    DataCopy(map, gmOrder, weightOffsets + outCount);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

#pragma unroll
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t packed = g * haloSites;
        Duplicate(x[(packed + 16) * 8], 0.0f, uint64_t{8}, rows + 1, 1, rowPitch);
        if (loaded < rows + 1) {
            Duplicate(x[(packed + loaded * rowPitch) * 8], 0.0f,
                (haloSites - loaded * rowPitch) * 8);
        }
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#pragma unroll
    for (uint32_t g = 0; g < groups; ++g) {
        TransposeFloatChannels<rawPitch, rowPitch>(x[g * haloSites * 8],
            raw[g * rawPitch * 8], static_cast<uint8_t>(loaded));
    }
    Gather(w, wr, map, 0, groups * 128);
    if (t.hasBias) Brcb(bias, br, 1, {1, 8});
    PipeBarrier<PIPE_V>();

    const BinaryRepeatParams mac{1, 1, 0, 8, 8, 0};
    SetVectorMask<float>(64);

#pragma unroll
    for (uint32_t group = 0; group < groups; ++group) {
        const auto input = x[group * haloSites * 8];
        const auto coeff = w[group * 128];
        const auto dst = acc[group * groupSize];
        Mul<float, false>(dst, input, coeff[4 * 8], 64, sites / 8, mac);
        Mul<float, false>(dst[stream], input, coeff[7 * 8], 64, sites / 8, mac);
        Mul<float, false>(dst[2 * stream], input, coeff[5 * 8], 64, sites / 8, mac);
        Mul<float, false>(dst[3 * stream], input, coeff[8 * 8], 64, sites / 8, mac);
        Mul<float, false>(dst[4 * stream], input[8], coeff[6 * 8], 64, sites / 8, mac);
    }
    PipeBarrier<PIPE_V>();

#pragma unroll
    for (uint32_t group = 0; group < groups; ++group) {
        const auto input = x[group * haloSites * 8];
        const auto coeff = w[group * 128];
        const auto dst = acc[group * groupSize];
        MulAddDst<float, float, false>(dst[stream], input[rowPitch * 8], coeff[8], 64, sites / 8, mac);
        MulAddDst<float, float, false>(dst[2 * stream], input[8], coeff[3 * 8], 64, sites / 8, mac);
        MulAddDst<float, float, false>(dst[3 * stream], input[rowPitch * 8], coeff[2 * 8], 64, sites / 8, mac);
        MulAddDst<float, float, false>(dst[4 * stream], input[(rowPitch + 1) * 8], coeff, 64, sites / 8, mac);
    }
    PipeBarrier<PIPE_V>();

    if constexpr (groups * sumSize / 8 <= 255) {
        BlockReduceSum<float, false>(sum, acc, groups * sumSize / 8, 64, 1, 1, 8);
    } else {
        BlockReduceSum<float, false>(sum, acc, sumSize / 8, 64, 1, 1, 8);
        BlockReduceSum<float, false>(sum[sumSize], acc[groupSize], sumSize / 8, 64, 1, 1, 8);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (groups > 1) Add(sum, sum, sum[sumSize], sumSize);
    PipeBarrier<PIPE_V>();
    Add(sum[3 * sites], sum[3 * sites], sum[4 * sites], sites);
    PipeBarrier<PIPE_V>();
    Gather(out, sum, map[weightOffsets], 0, liveOut);
    if (t.hasBias) {
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams biasRep{1, 1, 0, 8, 8, 0};
        const uint32_t repeats = liveOut / 64, tail = liveOut % 64;
        if (repeats) Add(out, out, bias, uint64_t{64}, repeats, biasRep);
        if (tail) Add(out[repeats * 64], out[repeats * 64], bias, uint64_t(tail), 1, biasRep);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const auto dest = gy[(static_cast<int64_t>(plane) * t.oh + 2 * first) * t.ow];
    if constexpr (WidthTail) {
        DataCopyPad(dest, out, {1, static_cast<uint32_t>(liveOut * sizeof(float)), 0, 0, 0});
    } else {
        DataCopy(dest, out, liveOut);
    }
}

template<uint32_t Width, uint32_t Groups, uint32_t Rows = 8>
__aicore__ inline void RunChannelBlockWorker(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                            const ChannelBlockPlan& t, uint32_t total) {
    uint64_t task = GetBlockIdx();
    RunChannelBlockTile<Width, Groups, Rows>(x, w, b, y, t, task);
    if (total) {
        const uint32_t workers = GetBlockNum();
        for (task += workers; task < total; task += workers) {
            PipeBarrier<PIPE_ALL>();
            RunChannelBlockTile<Width, Groups, Rows>(x, w, b, y, t, task);
        }
    }
}


template<uint32_t Groups>
static __aicore__ __attribute__((noinline)) void RunChannelWidthTail(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, ChannelBlockPlan plan,
        uint32_t total, uint32_t width) {
    plan.ow = 2 * width;
    const uint32_t workers = GetBlockNum();
    for (uint32_t task = GetBlockIdx(); task < total; task += workers) {
        RunChannelBlockTile<16, Groups, 8, true>(x, w, b, y, plan, task);
        if (task + workers < total) PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void RunChannelBlockStrideTwo(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                               GM_ADDR tiling, uint32_t bits) {
    const auto packed = reinterpret_cast<__gm__ const ConvTranspose2DTilingData*>(tiling);
    const bool multipleWaves = (bits & (1u << 30)) != 0;
    const uint32_t extra = multipleWaves ? packed->combinedFw : 0u;
    const ChannelBlockPlan plan(bits, extra & 255u);
    if (extra >> 8) {
        if (bits & (1u << 28)) RunChannelWidthTail<2>(x, w, b, y, plan, packed->tasks, extra >> 8);
        else RunChannelWidthTail<1>(x, w, b, y, plan, packed->tasks, extra >> 8);
        return;
    }
    if (bits & (1u << 11)) {
        const uint32_t task = GetBlockIdx();
        if (bits & (1u << 28)) RunChannelBlockTile<16, 2, 16>(x, w, b, y, plan, task);
        else RunChannelBlockTile<16, 1, 16>(x, w, b, y, plan, task);
        return;
    }
    const uint32_t total = multipleWaves ? packed->tasks : 0;
    switch ((bits >> 28) & 3) {
        case 0: RunChannelBlockWorker<8, 1>(x, w, b, y, plan, total); break;
        case 1: RunChannelBlockWorker<8, 2>(x, w, b, y, plan, total); break;
        case 2: RunChannelBlockWorker<16, 1>(x, w, b, y, plan, total); break;
        case 3: RunChannelBlockWorker<16, 2>(x, w, b, y, plan, total); break;
    }
}
#endif  // CANNJUDGE_PRIVATE_102A728D0F5A4A4B558B_H
#ifndef CANNJUDGE_PRIVATE_08BECD339133540B6599_H
#define CANNJUDGE_PRIVATE_08BECD339133540B6599_H
template<typename Plan>
__aicore__ inline void RunBatchHalfBands(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy, const Plan& t) {
    constexpr uint32_t maxCo = 4, positions = 192, maxOrder = 512, taps = 9;
    constexpr uint32_t weightCount = 4 * maxCo * taps;
    constexpr uint32_t weightSlots = (weightCount + 7) / 8 * 8;
    constexpr uint32_t xOff = 0, wOff = 4 * positions * 2;
    constexpr uint32_t coeffOff = wOff + ((weightCount + 15) / 16 * 16) * 2;
    constexpr uint32_t bOff = coeffOff + weightSlots * 32;
    constexpr uint32_t sumOff = bOff + 32;
    constexpr uint32_t shiftedOff = sumOff + (maxCo * taps * positions + 32) * 4;
    constexpr uint32_t linearOff = shiftedOff + maxCo * 5 * positions * 4;
    constexpr uint32_t shiftMapOff = linearOff + positions * 4;
    constexpr uint32_t orderOff = shiftMapOff + maxCo * 5 * positions * 4;
    constexpr uint32_t keepOff = orderOff + maxOrder * 4;
    constexpr uint32_t packedOrderOff = keepOff + 32;
    constexpr uint32_t resultOff = packedOrderOff + maxCo * maxOrder * 4;
    constexpr uint32_t halfOff = resultOff + maxCo * maxOrder * 4;
    static_assert(halfOff + maxCo * maxOrder * 2 <= kPhaseUbBytes);

    const uint32_t task = GetBlockIdx(), n = task / 2, band = task % 2;
    const uint32_t ci = t.inChannels, co = t.outChannels, width = t.width;
    const uint32_t rows = (t.height + 1) / 2, first = band * rows;
    const uint32_t live = band == 0 ? rows : t.height - first;
    const uint32_t inputPlane = t.height * width, load = (live + 1 - band) * width;
    const uint32_t pos = (load + 63) / 64 * 64;
    const uint32_t orderCount = live * 64, outCount = (2 * live - band) * t.ow;
    const uint32_t outPitch = (outCount + 15) / 16 * 16;
    GlobalTensor<half> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
    LocalTensor<half> input(TPosition::VECCALC, xOff, 4 * positions);
    LocalTensor<half> weights(TPosition::VECCALC, wOff, (weightCount + 15) / 16 * 16);
    LocalTensor<half> coeff(TPosition::VECCALC, coeffOff, weightSlots * 16);
    LocalTensor<float> bias(TPosition::VECCALC, bOff, 8);
    LocalTensor<float> sum(TPosition::VECCALC, sumOff, maxCo * taps * positions + 32);
    LocalTensor<float> shifted(TPosition::VECCALC, shiftedOff, maxCo * 5 * positions);
    LocalTensor<int32_t> linear(TPosition::VECCALC, linearOff, positions);
    LocalTensor<int32_t> shiftMap(TPosition::VECCALC, shiftMapOff, maxCo * 5 * positions);
    LocalTensor<int32_t> order(TPosition::VECCALC, orderOff, maxOrder);
    LocalTensor<uint32_t> keep(TPosition::VECCALC, keepOff, 8);
    LocalTensor<int32_t> packedOrder(TPosition::VECCALC, packedOrderOff, maxCo * maxOrder);
    LocalTensor<float> result(TPosition::VECCALC, resultOff, maxCo * maxOrder);
    LocalTensor<half> out(TPosition::VECCALC, halfOff, maxCo * maxOrder);
    const DataCopyPadExtParams<half> noPad{false, 0, 0, half(0)};
    DataCopyPad(input, x[n * ci * inputPlane + first * width],
        {static_cast<uint16_t>(ci), load * 2, (inputPlane - load) * 2,
         (pos - (load + 15) / 16 * 16) / 16, 0}, noPad);
    const uint32_t weightElems = ci * co * taps;
    DataCopyPad(weights, w, {1, weightElems * 2, 0, 0, 0}, noPad);
    if (t.hasBias) {
        GlobalTensor<float> b;
        b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopyPad(bias, b, {1, co * 4, 0, 0, 0}, {false, 0, 0, 0.0f});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t rowMask = (uint32_t{1} << t.ow) - 1;
    keep.SetValue(0, rowMask);
    keep.SetValue(1, rowMask);
#pragma unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        order.SetValue(i, static_cast<int32_t>((i / 2 + (4 + i % 2) * pos) * 4));
        linear.SetValue(i, static_cast<int32_t>(i * 4));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    Duplicate(sum, 0.0f, co * taps * pos + 32);
    Duplicate(packedOrder, int32_t{0}, outPitch);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    Adds(order[8], order, int32_t{16}, 8);
    Adds(linear[8], linear, int32_t{32}, 8);
    PipeBarrier<PIPE_V>();
    Adds(order[16], order, int32_t{32}, 16);
    Adds(linear[16], linear, int32_t{64}, 16);
    PipeBarrier<PIPE_V>();
    Adds(order[32], order, static_cast<int32_t>(pos * 12), 32);
    Adds(linear[32], linear, int32_t{128}, 32);
    PipeBarrier<PIPE_V>();
    for (uint32_t done = 64, step = width * 4; done < orderCount || done < pos; done *= 2, step *= 2) {
        if (done < orderCount) {
            const uint32_t left = orderCount - done;
            Adds(order[done], order, static_cast<int32_t>(step), left < done ? left : done);
        }
        if (done < pos) {
            const uint32_t left = pos - done;
            Adds(linear[done], linear, static_cast<int32_t>(4 * done), left < done ? left : done);
        }
        PipeBarrier<PIPE_V>();
    }
    uint64_t kept = 0;
    GatherMask(packedOrder.ReinterpretCast<uint32_t>(), order.ReinterpretCast<uint32_t>(), keep, false, 0,
        {1, static_cast<uint16_t>(live), 8, 0}, kept);
    Adds(shiftMap, linear, static_cast<int32_t>(4 * (pos + width)), pos);
    Adds(shiftMap[pos], linear, static_cast<int32_t>(4 * (3 * pos + 1)), pos);
    Adds(shiftMap[2 * pos], linear, static_cast<int32_t>(4 * (2 * pos + width)), pos);
    Adds(shiftMap[3 * pos], linear, static_cast<int32_t>(4 * (6 * pos + 1)), pos);
    Adds(shiftMap[4 * pos], linear, static_cast<int32_t>(4 * (width + 1)), pos);
    PipeBarrier<PIPE_V>();
    for (uint32_t c = 1; c < co; ++c) {
        const int32_t offset = static_cast<int32_t>(c * taps * pos * 4);
        Adds(shiftMap[c * 5 * pos], shiftMap, offset, 5 * pos);
        Adds(packedOrder[c * outPitch], packedOrder, offset, outPitch);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Brcb(coeff, weights, (weightElems + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();

    // Repeat across Co and taps to accumulate every output plane's unshifted
    // products from the same input vector.
    const BinaryRepeatParams mac{1, 1, 0, static_cast<uint8_t>(pos / 8), 0, 1};
    SetVectorMask<float>(64);
    for (uint32_t c = 0; c < ci; ++c) {
        const auto src = input[c * pos], weight = coeff[c * co * taps * 16];
        for (uint32_t lane = 0; lane < pos; lane += 64) {
            MulAddDst<float, half, false>(sum[lane], src[lane], weight, 64, co * taps, mac);
        }
        PipeBarrier<PIPE_V>();
    }
    Gather(shifted, sum, shiftMap.ReinterpretCast<uint32_t>(), 0, co * 5 * pos);
    PipeBarrier<PIPE_V>();
    SetVectorMask<float>(64);
    const uint8_t sumStride = taps * pos / 8, shiftStride = 5 * pos / 8;
    for (uint32_t lane = 0; lane < pos; lane += 64) {
        Add<float, false>(sum[7 * pos + lane], sum[7 * pos + lane], shifted[lane], 64, co,
            {1, 1, 1, sumStride, sumStride, shiftStride});
        Add<float, false>(sum[5 * pos + lane], sum[5 * pos + lane], shifted[pos + lane], 64, co,
            {1, 1, 1, sumStride, sumStride, shiftStride});
        Add<float, false>(sum[8 * pos + lane], sum[8 * pos + lane], shifted[2 * pos + lane], 64, co,
            {1, 1, 1, sumStride, sumStride, shiftStride});
        Add<float, false>(shifted[3 * pos + lane], shifted[3 * pos + lane], shifted[4 * pos + lane], 64, co,
            {1, 1, 1, shiftStride, shiftStride, shiftStride});
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t lane = 0; lane < pos; lane += 64) {
        Add<float, false>(sum[8 * pos + lane], sum[8 * pos + lane], shifted[3 * pos + lane], 64, co,
            {1, 1, 1, sumStride, sumStride, shiftStride});
    }
    PipeBarrier<PIPE_V>();
    Gather(result, sum, packedOrder.ReinterpretCast<uint32_t>(), 0, co * outPitch);
    PipeBarrier<PIPE_V>();
    if (t.hasBias) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t c = 0; c < co; ++c) {
            Adds(result[c * outPitch], result[c * outPitch], bias.GetValue(c), outPitch);
        }
        PipeBarrier<PIPE_V>();
    }
    Cast(out, result, RoundMode::CAST_RINT, co * outPitch);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t outputPlane = t.oh * t.ow;
    DataCopyPad(y[n * co * outputPlane + 2 * first * t.ow], out,
        {static_cast<uint16_t>(co), outCount * 2, 0, (outputPlane - outCount) * 2, 0});
}

// The maps convert regular tap/channel and output-parity strides to gather
// addresses. Width and channel count select the strides at runtime.
constexpr uint32_t kTapBandChannels = 4;
constexpr uint32_t kTapBandPositions = 128;
constexpr uint32_t kTapBandRawPitch = 144;
constexpr uint32_t kTapBandWeightBase = kTapBandChannels * kTapBandRawPitch;
constexpr uint32_t kTapBandWeights = 160;
constexpr uint32_t kTapBandOutput = 512;

struct TapBandWeights {
    int32_t offsets[kTapBandChannels][kTapBandWeights]{};
};
constexpr TapBandWeights MakeTapBandWeights() {
    TapBandWeights map{};
    constexpr uint32_t tapOrder[] = {4, 5, 7, 8, 1, 2, 3, 6, 0};
    for (uint32_t co = 1; co <= kTapBandChannels; ++co) {
        for (uint32_t ci = 0; ci < kTapBandChannels; ++ci) {
            for (uint32_t tap = 0; tap < 9; ++tap) {
                for (uint32_t oc = 0; oc < co; ++oc) {
                    map.offsets[co - 1][(ci * 9 + tap) * co + oc] =
                        2 * (kTapBandWeightBase + (ci * co + oc) * 9 + tapOrder[tap]);
                }
            }
        }
    }
    return map;
}

// Within each band, only the input channel dimension of the gather changes.
// Keep one width-dependent map per corner, independently of output channels.
struct BandInputAddresses {
    int32_t values[8][2][kTapBandChannels * kTapBandPositions]{};
};
constexpr BandInputAddresses MakeBandInputAddresses() {
    BandInputAddresses r{};
    for (uint32_t w = 9; w <= 16; ++w)
        for (uint32_t corner = 0; corner < 2; ++corner)
            for (uint32_t ci = 0; ci < kTapBandChannels; ++ci)
                for (uint32_t i = 0; i < kTapBandPositions; ++i)
                    r.values[w - 9][corner][ci * kTapBandPositions + i] = sizeof(half) *
                        (ci * kTapBandRawPitch + corner + (i / 16) * w + i % 16);
    return r;
}
struct BandOutputAddresses {
    int32_t values[8][kTapBandChannels][kTapBandOutput]{};
};
constexpr BandOutputAddresses MakeBandOutputAddresses() {
    BandOutputAddresses table{};
    for (uint32_t w = 9; w <= 16; ++w)
        for (uint32_t co = 1; co <= kTapBandChannels; ++co)
            for (uint32_t i = 0; i < kTapBandOutput; ++i) {
                const uint32_t ow = 2*w-1, row = i/ow, col = i%ow;
                table.values[w-9][co-1][i] = sizeof(float) *
                    (co*kTapBandPositions*(2*(row&1)+(col&1)) + (row/2)*16 + col/2);
            }
    return table;
}
alignas(256) static __gm__ const TapBandWeights tapBandWeights = MakeTapBandWeights();
alignas(256) static __gm__ const auto bandInputAddresses = MakeBandInputAddresses();
alignas(256) static __gm__ const auto bandOutputAddresses = MakeBandOutputAddresses();

template<typename Plan>
__aicore__ inline void RunTapMajorHalfBands(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy, const Plan& t) {
    constexpr uint32_t pos = kTapBandPositions, maxChannels = kTapBandChannels, taps = 9;
    constexpr uint32_t maxPhase = maxChannels * pos, maxOut = kTapBandOutput;
    constexpr uint32_t header = kTapBandWeights, inputCount = 2 * maxChannels * pos;
    constexpr uint32_t packedCount = header + inputCount, wPos = kTapBandWeightBase;
    constexpr uint32_t packedOff = (wPos + header) * 2, coeffOff = packedOff + packedCount * 2;
    constexpr uint32_t biasOff = coeffOff + header * 32, sumOff = biasOff + 32;
    constexpr uint32_t mapOff = sumOff + (taps * maxPhase + 16) * 4;
    constexpr uint32_t outIndexOff = mapOff + (packedCount + maxOut) * 4;
    constexpr uint32_t resultOff = outIndexOff + maxOut * maxChannels * sizeof(uint32_t);
    constexpr uint32_t outOff = resultOff + maxOut * maxChannels * sizeof(float);
    static_assert(outOff + maxOut * maxChannels * sizeof(half) <= kPhaseUbBytes);

    const uint32_t task = GetBlockIdx(), n = task >> 1, band = task & 1;
    const uint32_t rows = (t.height + 1) / 2, first = band * rows;
    const bool last = band != 0;
    const uint32_t width = t.width, live = last ? t.height - first : rows;
    const uint32_t load = (live + !last) * width, co = t.outChannels, ci = t.inChannels;
    const uint32_t phase = co * pos, weightCount = ci * co * taps;
    const uint32_t outCount = (2 * live - last) * t.ow, outPitch = (outCount + 15) / 16 * 16;
    const uint32_t inputPlane = t.height * width, outputPlane = t.oh * t.ow;
    GlobalTensor<half> x, w, y;
    GlobalTensor<int32_t> geometry, weightMap;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
    geometry.SetGlobalBuffer(const_cast<__gm__ int32_t*>(bandInputAddresses.values[width - 9][0]));
    GlobalTensor<int32_t> order;
    order.SetGlobalBuffer(const_cast<__gm__ int32_t*>(bandOutputAddresses.values[width - 9][co - 1]));
    weightMap.SetGlobalBuffer(const_cast<__gm__ int32_t*>(tapBandWeights.offsets[co - 1]));
    LocalTensor<half> raw(TPosition::VECCALC, 0, wPos + header);
    LocalTensor<half> packed(TPosition::VECCALC, packedOff, packedCount);
    LocalTensor<half> coeff(TPosition::VECCALC, coeffOff, header * 16);
    LocalTensor<float> bias(TPosition::VECCALC, biasOff, 8);
    LocalTensor<float> sum(TPosition::VECCALC, sumOff, taps * maxPhase + 16);
    LocalTensor<int32_t> flat(TPosition::VECCALC, mapOff, packedCount + maxOut);
    LocalTensor<int32_t> outIndex(TPosition::VECCALC, outIndexOff, maxOut * maxChannels);
    LocalTensor<float> result(TPosition::VECCALC, resultOff, maxOut * maxChannels);
    LocalTensor<half> out(TPosition::VECCALC, outOff, maxOut * maxChannels);

    DataCopyPad(raw, x[n * ci * inputPlane + first * width],
        {static_cast<uint16_t>(ci), load * 2, (inputPlane - load) * 2,
         (kTapBandRawPitch - (load + 15) / 16 * 16) / 16, 0},
        {false, 0, 0, half(0)});
    DataCopyPad(raw[wPos], w, {1, weightCount * 2, 0, 0, 0}, {false, 0, 0, half(0)});
    if (t.hasBias) {
        GlobalTensor<float> b;
        b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopyPad(bias, b, {1, co * 4, 0, 0, 0}, {false, 0, 0, 0.0f});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    const uint32_t liveWeights = (weightCount + 15) / 16 * 16;
    const uint32_t inputWords = ci * pos, indices = liveWeights + 2 * inputWords;
    DataCopy(flat, weightMap, liveWeights);
    DataCopy(flat[liveWeights], geometry, {2, static_cast<uint16_t>(inputWords / 8),
        static_cast<uint16_t>((maxChannels * pos - inputWords) / 8), 0});
    DataCopy(flat[indices], order, outPitch);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate(sum, 0.0f, taps * phase + 16);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(packed, raw, flat.ReinterpretCast<uint32_t>(), 0, indices);
    const auto base = flat[indices].ReinterpretCast<uint32_t>();
    PipeBarrier<PIPE_V>();
    Brcb(coeff, packed, (weightCount + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams mac{1, 1, 0, pos / 8, 0, 1};
    SetVectorMask<float>(64);
    for (uint32_t i = 0; i < ci; ++i) {
        const auto src = packed[liveWeights + i * pos];
        const auto down = src[inputWords];
        const auto weight = coeff[i * co * taps * 16];
        MulAddDst<float, half, false>(sum, src, weight, 64, 6 * co, mac);
        MulAddDst<float, half, false>(sum[64], src[64], weight, 64, 6 * co, mac);
        MulAddDst<float, half, false>(sum[6 * phase], down, weight[6 * co * 16], 64, 3 * co, mac);
        MulAddDst<float, half, false>(sum[6 * phase + 64], down[64], weight[6 * co * 16], 64, 3 * co, mac);
        PipeBarrier<PIPE_V>();
    }
    Add(sum[phase], sum[phase], sum[6 * phase], phase);
    Add(sum[2 * phase], sum[2 * phase], sum[4 * phase + 16], 2 * phase);
    Add(sum[7 * phase], sum[7 * phase], sum[8 * phase + 16], phase);
    PipeBarrier<PIPE_V>();
    Add(sum[3 * phase], sum[3 * phase], sum[7 * phase], phase);
    PipeBarrier<PIPE_V>();
    for (uint32_t c = 0; c < co; ++c)
        Gather(result[c * outPitch], sum[c * pos], base, 0, outPitch);
    PipeBarrier<PIPE_V>();
    if (t.hasBias) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t c = 0; c < co; ++c)
            Adds(result[c * outPitch], result[c * outPitch], bias.GetValue(c), outPitch);
        PipeBarrier<PIPE_V>();
    }
    Cast(out, result, RoundMode::CAST_RINT, co * outPitch);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y[(static_cast<int64_t>(n) * co * outputPlane + 2 * first * t.ow)], out,
        {static_cast<uint16_t>(co), outCount * 2, 0, (outputPlane - outCount) * 2, 0});
}
#endif  // CANNJUDGE_PRIVATE_08BECD339133540B6599_H

#pragma end_pipe
}  // namespace NsConvTranspose2D
using namespace AscendC;
constexpr IsResetLoad3dConfig kReuseLoad3dParams{false, false};
namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}
#ifndef CANNJUDGE_PRIVATE_FA7A9D41B57F489B452D_H
#define CANNJUDGE_PRIVATE_FA7A9D41B57F489B452D_H
// Each stride phase maps to contiguous input columns. Accumulate in FP32.
template<typename T> class ReferenceKernel {
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuf,xBuf,weightBuf,sumBuf,tmpBuf,outBuf,biasBuf,errorBuf,nextBuf;
    GlobalTensor<T> x,w,y;GlobalTensor<float> bias;
    ConvTranspose2DPlan t;
public:
    __aicore__ inline void Init(GM_ADDR xx,GM_ADDR ww,GM_ADDR bb,GM_ADDR yy,const ConvTranspose2DPlan& td) {
        t=td;x.SetGlobalBuffer((__gm__ T*)xx);w.SetGlobalBuffer((__gm__ T*)ww);y.SetGlobalBuffer((__gm__ T*)yy);
        if(t.hasBias)bias.SetGlobalBuffer((__gm__ float*)bb);
        pipe.InitBuffer(rawBuf,128*sizeof(T));pipe.InitBuffer(xBuf,128*4);
        pipe.InitBuffer(weightBuf,256*sizeof(T));pipe.InitBuffer(sumBuf,128*4);
        pipe.InitBuffer(tmpBuf,128*4);pipe.InitBuffer(outBuf,128*32);pipe.InitBuffer(biasBuf,32);pipe.InitBuffer(errorBuf,128*4);pipe.InitBuffer(nextBuf,128*4);
    }
    __aicore__ inline void Process() {
        auto raw=rawBuf.Get<T>();auto xf=xBuf.Get<float>();auto weights=weightBuf.Get<T>();
        auto sum=sumBuf.Get<float>();auto tmp=tmpBuf.Get<float>();auto out=outBuf.Get<T>();
        auto correction=errorBuf.Get<float>();auto next=nextBuf.Get<float>();
        for(int64_t task=GetBlockIdx();task<t.tasks;task+=GetBlockNum()) {
            int64_t rest=task, tile=rest%t.tiles;rest/=t.tiles;
            int64_t phase=rest%t.phases;rest/=t.phases;
            int64_t oh=rest%t.oh;rest/=t.oh;int64_t co=rest%t.outChannels,n=rest/t.outChannels;
            int64_t first=tile*128,cols=(t.ow-1-phase)/t.stride+1;
            if(first>=cols)continue;
            uint32_t count=cols-first<128?cols-first:128;
            int64_t ow=phase+first*t.stride;
            Duplicate(sum,0.0f,128);Duplicate(correction,0.0f,128);PipeBarrier<PIPE_ALL>();
            for(int64_t ci=0;ci<t.inChannels;++ci) {
                DataCopyPad(weights,w[(ci*t.outChannels+co)*t.kh*t.kw],{1,uint32_t(t.kh*t.kw*sizeof(T)),0,0,0},{false,0,0,0});
                PipeBarrier<PIPE_ALL>();
                for(int64_t kh=0;kh<t.kh;++kh) {
                    int64_t iy=oh+t.pad-kh*t.dilation;
                    if(iy<0||iy%t.stride)continue;iy/=t.stride;
                    if(iy>=t.height)continue;
                    for(int64_t kw=0;kw<t.kw;++kw) {
                        int64_t iw=ow+t.pad-kw*t.dilation;
                        if(iw%t.stride)continue;iw/=t.stride;
                        int64_t begin=iw<0?0:iw,end=iw+count<t.width?iw+count:t.width;
                        if(begin>=end)continue;
                        PipeBarrier<PIPE_ALL>();Duplicate(raw,static_cast<T>(0),128);PipeBarrier<PIPE_ALL>();
                        constexpr uint32_t block=32/sizeof(T);
                        uint32_t left=begin-iw,aligned=left/block*block;
                        uint8_t lp=left-aligned;uint32_t len=end-begin;
                        uint8_t rp=(block-(lp+len)%block)%block;
                        DataCopyPad(raw[aligned],x[((n*t.inChannels+ci)*t.height+iy)*t.width+begin],
                            {1,uint32_t(len*sizeof(T)),0,0,0},{true,lp,rp,0});
                        PipeBarrier<PIPE_ALL>();
                        if constexpr(sizeof(T)==2)Cast(xf,raw,RoundMode::CAST_NONE,128);
                        else DataCopy(xf,raw,128);
                        PipeBarrier<PIPE_ALL>();
                        float weight=static_cast<float>(weights.GetValue(kh*t.kw+kw));
                        Muls(tmp,xf,weight,count);PipeBarrier<PIPE_V>();
                        Sub(tmp,tmp,correction,count);PipeBarrier<PIPE_V>();
                        Add(next,sum,tmp,count);PipeBarrier<PIPE_V>();
                        Sub(correction,next,sum,count);PipeBarrier<PIPE_V>();
                        Sub(correction,correction,tmp,count);PipeBarrier<PIPE_V>();
                        DataCopy(sum,next,128);PipeBarrier<PIPE_V>();
                    }
                }
            }
            if(t.hasBias) {
                PipeBarrier<PIPE_ALL>();DataCopyPad(biasBuf.Get<float>(),bias[co],{1,4,0,0,0},{false,0,0,0});
                PipeBarrier<PIPE_ALL>();Adds(sum,sum,biasBuf.Get<float>().GetValue(0),count);PipeBarrier<PIPE_ALL>();
            }
            int64_t base=((n*t.outChannels+co)*t.oh+oh)*t.ow+ow;
            if(t.stride==1) {
                if constexpr(sizeof(T)==2)Cast(out,sum,RoundMode::CAST_RINT,count);
                else DataCopy(out,sum,128);
                PipeBarrier<PIPE_ALL>();DataCopyPad(y[base],out,{1,uint32_t(count*sizeof(T)),0,0,0});
            } else {
                PipeBarrier<PIPE_ALL>();
                for(uint32_t j=0;j<count;++j)out.SetValue(j*(32/sizeof(T)),static_cast<T>(sum.GetValue(j)));
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(y[base],out,{uint16_t(count),uint32_t(sizeof(T)),0,uint32_t((t.stride-1)*sizeof(T)),0});
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
};

#endif  // CANNJUDGE_PRIVATE_FA7A9D41B57F489B452D_H
#ifndef CANNJUDGE_PRIVATE_E4F1AEF9BC0D7E944C6F_H
#define CANNJUDGE_PRIVATE_E4F1AEF9BC0D7E944C6F_H

// Read a full-channel group of logical rows into a DMA-aligned row pitch.
template<typename T>
__aicore__ inline void LoadResidentPaddedRows(const LocalTensor<T>& dest, const GlobalTensor<T>& src,
        int64_t from, uint32_t plane, uint32_t logical, uint32_t padded, uint32_t rows, uint32_t pitch,
        uint32_t channels) {
    constexpr uint32_t lanes = 32 / sizeof(T);
    const uint32_t rounded = (logical + lanes - 1) / lanes * lanes;
    if constexpr (sizeof(T) == sizeof(float)) {
        Duplicate(dest, T(0), channels * pitch);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
    }
    const DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(logical * sizeof(T)),
        0, (padded - rounded) / lanes, 0};
    const DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(rounded - logical), T(0)};
    for (uint32_t ci = 0; ci < channels; ++ci)
        DataCopyPad(dest[ci * pitch], src[from + ci * plane], params, pad);
}

// Shared metadata and workspace layout for Hybrid LoadData3DV2 Cube + LPT Balanced
// Per-py Streaming Vector path.
// xp: [N, inCh/C0, H, W, C0] exact 5HD with zero halo padding.
// wp: per-(phase, nTileIdx) [channelBlock, fh, fw, local_n1, 16_N, C0_K] contiguous native L0B Nz fractals.
// ypSlots: [cubeCores, 2, s, slotPhaseElems] L2-hot per-core ping-pong buffers in dtype T.
template<typename T, bool BalancedRows, bool CombineColumns>
class HybridPhaseWorkspace {
protected:
    static constexpr uint32_t C0 = 32 / sizeof(T);
    static constexpr uint32_t kFractalElems = 16 * C0;
    ConvTranspose2DPlan t;
    GlobalTensor<T> xp, wp, ypSlots;
    uint32_t filterH[2], filterW[2], khLast[2], kwLast[2];
    int32_t dyMin[2], dyMax[2], dxMin[2];
    uint32_t phaseH[2], phaseW[2], wpPhaseOffset[4];
    uint32_t phases, nTiles, slotPhaseElems, slotStride;
    uint32_t pyOrder[2], pyWeight[2], pyActiveCount;

    __aicore__ inline void Bind(GM_ADDR workspace, const ConvTranspose2DPlan& td) {
        t = td;
        auto ptr = reinterpret_cast<__gm__ T*>(GetUserWorkspace(workspace));
        const int64_t xElems = ((t.batches * t.inChannels * t.height * t.width + 255) / 256) * 256;
        const int64_t taps = CombineColumns ? 2 * t.kh * t.combinedFw : t.kh * t.kw;
        const int64_t wElems = ((t.inChannels * t.outChannels * taps + 255) / 256) * 256;
        xp.SetGlobalBuffer(ptr);
        wp.SetGlobalBuffer(ptr + xElems);
        ypSlots.SetGlobalBuffer(ptr + xElems + wElems);

        const int64_t s = t.stride;
        const int64_t d = t.dilation;
        phases = static_cast<uint32_t>(CombineColumns ? s : s * s);
        phaseH[0] = phaseH[1] = 0;
        phaseW[0] = phaseW[1] = 0;
        filterH[0] = filterH[1] = 0;
        filterW[0] = filterW[1] = 0;
        khLast[0] = khLast[1] = 0;
        kwLast[0] = kwLast[1] = 0;
        dyMin[0] = dyMin[1] = 0;
        dyMax[0] = dyMax[1] = 0;
        dxMin[0] = dxMin[1] = 0;
        for (uint32_t py = 0; py < static_cast<uint32_t>(s); ++py) {
            phaseH[py] = t.oh > py ? static_cast<uint32_t>((t.oh - py + s - 1) / s) : 0;
            const int64_t first = (s == 1) ? 0 : ((py + t.pad) & 1);
            filterH[py] = static_cast<uint32_t>((t.kh - 1 - first) / s + 1);
            khLast[py] = static_cast<uint32_t>(first + (filterH[py] - 1) * s);
            dyMin[py] = static_cast<int32_t>((py + t.pad - khLast[py] * d) / s);
            dyMax[py] = static_cast<int32_t>((py + t.pad - first * d) / s);
        }
        for (uint32_t px = 0; px < static_cast<uint32_t>(s); ++px) {
            phaseW[px] = t.ow > px ? static_cast<uint32_t>((t.ow - px + s - 1) / s) : 0;
            const int64_t first = (s == 1) ? 0 : ((px + t.pad) & 1);
            filterW[px] = static_cast<uint32_t>((t.kw - 1 - first) / s + 1);
            kwLast[px] = static_cast<uint32_t>(first + (filterW[px] - 1) * s);
            dxMin[px] = static_cast<int32_t>((px + t.pad - kwLast[px] * d) / s);
        }

        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        const uint32_t n1Total = static_cast<uint32_t>(t.outChannels) / 16;
        uint32_t wpOff = 0;
        for (uint32_t py = 0; py < static_cast<uint32_t>(s); ++py) {
            if constexpr (CombineColumns) {
                wpPhaseOffset[py] = wpOff;
                wpOff += c1Total * filterH[py] * t.combinedFw * n1Total * 2;
            } else {
                for (uint32_t px = 0; px < static_cast<uint32_t>(s); ++px) {
                    const uint32_t p = py * static_cast<uint32_t>(s) + px;
                    wpPhaseOffset[p] = wpOff;
                    wpOff += c1Total * filterH[py] * filterW[px] * n1Total;
                }
            }
        }

        nTiles = static_cast<uint32_t>(t.outChannels) / t.nTile;
        slotPhaseElems = ((static_cast<uint32_t>(t.rowTile) * phaseW[0] * t.nTile + 255) / 256) * 256;
        slotStride = (t.smallRows == kRowBand ? 4 : static_cast<uint32_t>(s)) * slotPhaseElems;

        // Heavy-first py ordering for static LPT load balancing across cores.
        const uint32_t fwSum = filterW[0] + (s == 2 ? filterW[1] : 0);
        if (s == 2 && phaseH[1] > 0) {
            pyActiveCount = 2;
            const uint32_t w0 = filterH[0] * fwSum;
            const uint32_t w1 = filterH[1] * fwSum;
            if (w1 > w0) {
                pyOrder[0] = 1; pyWeight[0] = w1;
                pyOrder[1] = 0; pyWeight[1] = w0;
            } else {
                pyOrder[0] = 0; pyWeight[0] = w0;
                pyOrder[1] = 1; pyWeight[1] = w1;
            }
        } else {
            pyActiveCount = 1;
            pyOrder[0] = 0; pyWeight[0] = filterH[0] * fwSum;
            pyOrder[1] = 0; pyWeight[1] = 0;
        }
    }

    __aicore__ inline uint32_t NeedInRowEnd(uint32_t chunk) const {
        if (chunk + 1 >= t.numChunks) return static_cast<uint32_t>(t.height);
        const int32_t maxDy = (t.stride > 1 && dyMax[1] > dyMax[0]) ? dyMax[1] : dyMax[0];
        const int32_t outEnd = static_cast<int32_t>(t.chunkSpan);
        const int32_t need = outEnd + maxDy + 2;
        if (need <= 0) return 0;
        return need < t.height ? static_cast<uint32_t>(need) : static_cast<uint32_t>(t.height);
    }

    struct ResidentTasks {
        uint32_t py, first, end, step, rowsPerBatch;
    };

    __aicore__ inline ResidentTasks PlanResidentTasks(uint32_t core) const {
        const uint32_t lightCores = (t.cubeCores + 1) / 3;
        const uint32_t py = core >= lightCores;
        const uint32_t rows = (phaseH[py] + t.rowTile - 1) / t.rowTile;
        const uint32_t total = t.batches * rows;
        if (!py) return {0, core, total, lightCores, rows};
        return {1, core - lightCores, total, t.cubeCores - lightCores, rows};
    }

    __aicore__ inline void ChunkBounds(uint32_t chunk, uint32_t& batchBegin, uint32_t& batchEnd,
                                       uint32_t& rowBegin, uint32_t& rowLimit) const {
        if (t.numChunks <= 1) {
            batchBegin = 0; batchEnd = static_cast<uint32_t>(t.batches);
            rowBegin = 0; rowLimit = phaseH[0];
        } else if (t.batches > 1) {
            batchBegin = chunk == 0 ? 0 : t.chunkSpan;
            batchEnd = chunk == 0 ? t.chunkSpan : static_cast<uint32_t>(t.batches);
            rowBegin = 0; rowLimit = phaseH[0];
        } else {
            batchBegin = 0; batchEnd = 1;
            rowBegin = chunk == 0 ? 0 : t.chunkSpan;
            rowLimit = chunk == 0 ? t.chunkSpan : phaseH[0];
        }
    }

    struct BandChunk {
        uint32_t firstBatch, taskCount, firstTask;
    };

    __aicore__ inline BandChunk PlanBands(uint32_t chunk, uint32_t aicIdx) const {
        uint32_t batchBegin, batchEnd, rowBegin, rowLimit;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBegin, rowLimit);
        return {batchBegin, static_cast<uint32_t>((batchEnd - batchBegin) * nTiles * t.tiles),
                (chunk & 1) ? t.cubeCores - 1 - aicIdx : aicIdx};
    }

    __aicore__ inline void DescribeBand(uint32_t task, uint32_t firstBatch, uint32_t& batch,
                                        uint32_t& nTileIdx, uint32_t& first, uint32_t& rows) const {
        const uint32_t bands = t.tiles;
        const uint32_t r = task % bands;
        const uint32_t rr = task / bands;
        first = r * t.height / bands;
        rows = (r + 1) * t.height / bands - first;
        nTileIdx = rr % nTiles;
        batch = firstBatch + rr / nTiles;
    }

    __aicore__ inline uint32_t CountBands(uint32_t aicIdx) const {
        uint32_t total = 0;
        for (uint32_t c = 0; c < t.numChunks; ++c) {
            const auto p = PlanBands(c, aicIdx);
            if (p.firstTask < p.taskCount) total += (p.taskCount - 1 - p.firstTask) / t.cubeCores + 1;
        }
        return total;
    }

    struct ChunkLpt {
        uint32_t batchBegin, batchCnt, rowBegin, effIdx;
        uint32_t rTiles0, rTiles1, tasksPerBatch0, tasksPerBatch1;
        uint32_t hCnt, lCnt;
        uint32_t hRem, underCores, fillTotal, tailStart;
        uint32_t myHCnt, myFillCnt, myTailCnt, myTotal;
    };

    __aicore__ inline uint32_t CountRowTiles(uint32_t py, uint32_t begin, uint32_t end) const {
        if constexpr (BalancedRows) return t.balancedRowTiles[py];
        return begin < end ? (end - begin + t.rowTile - 1) / t.rowTile : 0;
    }

    __aicore__ inline void TaskRows(uint32_t py, uint32_t rIdx, uint32_t begin, uint32_t end,
                                    uint32_t& row, uint32_t& count) const {
        if constexpr (BalancedRows) {
            const uint32_t tiles = t.balancedRowTiles[py];
            const uint32_t baseRows = (end - begin) / tiles;
            const uint32_t extraRows = (end - begin) % tiles;
            row = begin + rIdx * baseRows + (rIdx < extraRows ? rIdx : extraRows);
            count = baseRows + (rIdx < extraRows ? 1 : 0);
        } else {
            row = begin + rIdx * t.rowTile;
            count = end - row < t.rowTile ? end - row : t.rowTile;
        }
    }

    __aicore__ inline ChunkLpt PlanChunkLpt(uint32_t chunk, uint32_t aicIdx) const {
        ChunkLpt p{};
        uint32_t batchEnd, rowLimit;
        ChunkBounds(chunk, p.batchBegin, batchEnd, p.rowBegin, rowLimit);
        p.batchCnt = batchEnd - p.batchBegin;
        const uint32_t cores = t.cubeCores;
        // Flip core order on odd chunk so any 1-task residual in chunk 0 cancels in chunk 1.
        p.effIdx = (chunk & 1) ? (cores - 1 - aicIdx) : aicIdx;

        const uint32_t py0 = pyOrder[0];
        const uint32_t end0 = rowLimit < phaseH[py0] ? rowLimit : phaseH[py0];
        p.rTiles0 = CountRowTiles(py0, p.rowBegin, end0);
        p.tasksPerBatch0 = nTiles * p.rTiles0;
        p.hCnt = p.batchCnt * p.tasksPerBatch0;

        if (pyActiveCount > 1) {
            const uint32_t py1 = pyOrder[1];
            const uint32_t end1 = rowLimit < phaseH[py1] ? rowLimit : phaseH[py1];
            p.rTiles1 = CountRowTiles(py1, p.rowBegin, end1);
            p.tasksPerBatch1 = nTiles * p.rTiles1;
            p.lCnt = p.batchCnt * p.tasksPerBatch1;
        } else {
            p.rTiles1 = 0; p.tasksPerBatch1 = 0; p.lCnt = 0;
        }

        if constexpr (BalancedRows) {
            p.myTotal = 1;
            return p;
        }

        // Exact O(1) closed-form LPT for 2 weights (pyWeight[0] >= pyWeight[1]):
        p.hRem = p.hCnt % cores;
        p.underCores = (p.hRem > 0) ? (cores - p.hRem) : 0;
        const uint32_t fillPerCore = (pyWeight[1] > 0) ? (pyWeight[0] / pyWeight[1]) : 0;
        const uint32_t maxFill = p.underCores * fillPerCore;
        p.fillTotal = p.lCnt < maxFill ? p.lCnt : maxFill;
        if (p.underCores > 0 && p.fillTotal == maxFill && pyWeight[1] > 0 && (pyWeight[0] % pyWeight[1]) != 0) {
            p.tailStart = p.hRem;
        } else {
            p.tailStart = (p.hRem + p.fillTotal) % cores;
        }

        const uint32_t idx = p.effIdx;
        p.myHCnt = (idx < p.hCnt) ? ((p.hCnt - 1 - idx) / cores + 1) : 0;
        if (p.underCores > 0 && idx >= p.hRem) {
            const uint32_t off = idx - p.hRem;
            p.myFillCnt = (off < p.fillTotal) ? ((p.fillTotal - 1 - off) / p.underCores + 1) : 0;
        } else {
            p.myFillCnt = 0;
        }
        const uint32_t tailCnt = p.lCnt - p.fillTotal;
        const uint32_t tailOff = (idx + cores - p.tailStart) % cores;
        p.myTailCnt = (tailOff < tailCnt) ? ((tailCnt - 1 - tailOff) / cores + 1) : 0;
        p.myTotal = p.myHCnt + p.myFillCnt + p.myTailCnt;
        return p;
    }

    __aicore__ inline uint32_t CountTotalMyTasks(uint32_t aicIdx) const {
        if constexpr (BalancedRows) return 1;
        uint32_t total = 0;
        for (uint32_t c = 0; c < t.numChunks; ++c) {
            total += PlanChunkLpt(c, aicIdx).myTotal;
        }
        return total;
    }

    __aicore__ inline void GetMyTask(const ChunkLpt& p, uint32_t li,
                                     uint32_t& py, uint32_t& tk, uint32_t& rTiles, uint32_t& tasksPerBatch) const {
        const uint32_t cores = t.cubeCores;
        const uint32_t idx = p.effIdx;
        if constexpr (BalancedRows) {
            const bool first = idx < p.hCnt;
            py = pyOrder[first ? 0 : 1];
            tk = first ? idx : idx - p.hCnt;
            rTiles = first ? p.rTiles0 : p.rTiles1;
            tasksPerBatch = first ? p.tasksPerBatch0 : p.tasksPerBatch1;
        } else if (li < p.myHCnt) {
            py = pyOrder[0];
            tk = idx + li * cores;
            rTiles = p.rTiles0;
            tasksPerBatch = p.tasksPerBatch0;
        } else if (li < p.myHCnt + p.myFillCnt) {
            const uint32_t fl = li - p.myHCnt;
            py = pyOrder[1];
            tk = (idx - p.hRem) + fl * p.underCores;
            rTiles = p.rTiles1;
            tasksPerBatch = p.tasksPerBatch1;
        } else {
            const uint32_t tl = li - p.myHCnt - p.myFillCnt;
            const uint32_t tailOff = (idx + cores - p.tailStart) % cores;
            py = pyOrder[1];
            tk = p.fillTotal + tailOff + tl * cores;
            rTiles = p.rTiles1;
            tasksPerBatch = p.tasksPerBatch1;
        }
    }

    __aicore__ inline void GetFullInputTask(const ChunkLpt& p, uint32_t li,
        uint32_t& py, uint32_t& batch, uint32_t& nIdx, int32_t& row) const {
        uint32_t task, rowTiles, batchTasks;
        GetMyTask(p, li, py, task, rowTiles, batchTasks);
        const bool pairChannels = t.numChunks == 1 && nTiles == 2 && p.hCnt < 2 * t.cubeCores &&
            (!p.underCores || p.fillTotal == 2 * p.underCores);
        if (pairChannels) {
            if (p.hCnt >= t.cubeCores && li < p.myHCnt) {
                task = p.effIdx < p.hRem ? 2 * p.effIdx + li : p.hRem + p.effIdx;
            } else if (li >= p.myHCnt && li < p.myHCnt + p.myFillCnt) {
                task = 2 * (p.effIdx - p.hRem) + li - p.myHCnt;
            }
        }
        batch = p.batchBegin + task / batchTasks;
        const uint32_t within = task % batchTasks;
        nIdx = pairChannels ? within & 1 : within / rowTiles;
        row = p.rowBegin + (pairChannels ? within / 2 : within % rowTiles) * t.rowTile;
    }
};

template<HardEvent Event>
__aicore__ inline void PhaseSync(TEventID id = EVENT_ID0) {
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}

template<typename T, bool BalancedRows, bool CombineColumns, bool RowBand,
         bool ResidentWeights = false, bool FullInput = false>
class HybridPhaseVector : private HybridPhaseWorkspace<T, BalancedRows, CombineColumns> {
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::C0;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::kFractalElems;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::t;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::xp;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::wp;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::ypSlots;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::filterH;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::filterW;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::khLast;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::kwLast;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::dxMin;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phaseH;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phaseW;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::wpPhaseOffset;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phases;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::nTiles;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::slotPhaseElems;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::slotStride;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyOrder;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyWeight;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyActiveCount;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::NeedInRowEnd;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::ChunkBounds;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::PlanChunkLpt;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::TaskRows;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::CountTotalMyTasks;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::GetMyTask;
    static constexpr bool kResidentFp32 = ResidentWeights && sizeof(T) == 4;
    static constexpr uint32_t kPackUbBytes = kResidentFp32 ? 176 * 1024 : kPhaseUbBytes;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    GlobalTensor<T> x, w, y;

    __aicore__ inline void PackInputChunk(uint32_t chunk, uint32_t workerId, uint32_t workerNum) {
        uint32_t batchBegin, batchEnd, rowBeginUnused, rowLimitUnused;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBeginUnused, rowLimitUnused);
        const uint32_t inRowStart = t.batches > 1 ? 0 : (chunk == 0 ? 0 : NeedInRowEnd(chunk - 1));
        const uint32_t inRowEnd = t.batches > 1 ? static_cast<uint32_t>(t.height) : NeedInRowEnd(chunk);
        PackInputRows(batchBegin, batchEnd - batchBegin, inRowStart, inRowEnd, workerId, workerNum);
    }

    __aicore__ inline void PackInputRows(uint32_t batchBegin, uint32_t batchCount, uint32_t inRowStart,
                                        uint32_t inRowEnd, uint32_t workerId, uint32_t workerNum) {
        if (batchCount == 0 || inRowStart >= inRowEnd) return;

        const uint32_t totalPos = (inRowEnd - inRowStart) * static_cast<uint32_t>(t.width);
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        constexpr uint32_t kMaxPosTile = kResidentFp32 ? kPackUbBytes / (4 * 32) : 1024;
        const int64_t bcTotal = static_cast<int64_t>(batchCount) * c1Total;
        uint32_t posTile = kMaxPosTile;
        if constexpr (kResidentFp32) {
            const uint32_t partsPerGroup = workerNum / c1Total;
            if (batchCount == 1 && partsPerGroup && workerNum % c1Total == 0 &&
                totalPos <= partsPerGroup * kMaxPosTile) {
                const uint32_t align = partsPerGroup * 16;
                posTile = (totalPos + align - 1) / align * 16;
            } else {
                const uint32_t minParts = (totalPos + kMaxPosTile - 1) / kMaxPosTile;
                int64_t bestLoad = (bcTotal * minParts + workerNum - 1) / workerNum * kMaxPosTile;
                for (uint32_t parts = minParts; parts <= minParts + 4; ++parts) {
                    const uint32_t len = (totalPos + parts * 16 - 1) / (parts * 16) * 16;
                    const uint32_t tiles = (totalPos + len - 1) / len;
                    const int64_t load = (bcTotal * tiles + workerNum - 1) / workerNum * len;
                    if (load < bestLoad) {
                        bestLoad = load;
                        posTile = len;
                    }
                }
            }
        } else {
            while (posTile > 128 && bcTotal * ((totalPos + posTile - 1) / posTile) < workerNum) posTile >>= 1;
        }
        const uint32_t posTiles = (totalPos + posTile - 1) / posTile;
        const int64_t plane = t.height * t.width;
        const int64_t rowBase = static_cast<int64_t>(inRowStart) * t.width;
        const int64_t totalPackTasks = bcTotal * posTiles;
        if (workerId >= totalPackTasks) return;

        constexpr uint32_t slotElems = kMaxPosTile * C0;
        constexpr uint32_t slotBytes = kMaxPosTile * 32;
        LocalTensor<T> tileBuf[2] = {
            ub.GetWithOffset<T>(slotElems, 0),
            ub.GetWithOffset<T>(slotElems, slotBytes)
        };
        LocalTensor<T> packBuf[2] = {
            ub.GetWithOffset<T>(slotElems, 2 * slotBytes),
            ub.GetWithOffset<T>(slotElems, 3 * slotBytes)
        };

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        const bool planeAligned = (plane % C0 == 0);
        const bool rowBaseAligned = (rowBase % C0 == 0);
        uint32_t iter = 0;
        for (int64_t task = workerId; task < totalPackTasks; task += workerNum, ++iter) {
            const uint32_t slot = iter & 1;
            const TEventID ev = static_cast<TEventID>(slot);
            const uint32_t bc = static_cast<uint32_t>(task / posTiles);
            const uint32_t batch = batchBegin + bc / c1Total;
            const uint32_t channelBlock = bc % c1Total;
            const uint32_t posStart = static_cast<uint32_t>(task % posTiles) * posTile;
            const uint32_t len = totalPos - posStart < posTile ? totalPos - posStart : posTile;
            const uint32_t posStride = ((len + 15) / 16) * 16;

            WaitFlag<HardEvent::V_MTE2>(ev);
            const int64_t gmChanBase = (static_cast<int64_t>(batch) * t.inChannels + channelBlock * C0) * plane + rowBase + posStart;
            if (len == plane && rowBase == 0 && posStart == 0 && planeAligned && posStride == plane) {
                DataCopy(tileBuf[slot], x[gmChanBase], C0 * static_cast<uint32_t>(plane));
            } else if (planeAligned && rowBaseAligned && (posStart % C0 == 0) && (len % C0 == 0) && posStride == len) {
                DataCopy(tileBuf[slot], x[gmChanBase],
                    {static_cast<uint16_t>(C0), static_cast<uint16_t>(len / C0),
                     static_cast<uint16_t>((plane - len) / C0), 0});
            } else {
                const uint32_t filledBlks = (len + C0 - 1) / C0;
                const uint32_t dstGapBlks = posStride / C0 - filledBlks;
                const DataCopyExtParams copy{
                    static_cast<uint16_t>(C0),
                    static_cast<uint32_t>(len * sizeof(T)),
                    static_cast<uint32_t>((plane - len) * sizeof(T)),
                    dstGapBlks, 0};
                const DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
                DataCopyPad(tileBuf[slot], x[gmChanBase], copy, pad);
            }
            SetFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE3_V>(ev);

            uint64_t src[16], dst[16];
            const uint64_t tBase = reinterpret_cast<uint64_t>(tileBuf[slot].GetPhyAddr());
            const uint64_t pBase = reinterpret_cast<uint64_t>(packBuf[slot].GetPhyAddr());
            const uint64_t rowBytes = static_cast<uint64_t>(posStride) * sizeof(T);
            for (uint32_t i = 0; i < 16; ++i) {
                if constexpr (sizeof(T) == 2) {
                    src[i] = tBase + i * rowBytes;
                    dst[i] = pBase + i * 32;
                } else {
                    src[i] = tBase + (i & 7) * rowBytes + (i >> 3) * 32;
                    dst[i] = pBase + ((i >> 1) + (i & 1) * 8) * 32;
                }
            }
            const uint8_t repeats = static_cast<uint8_t>((len + 15) / 16);
            TransDataTo5HD<T>(dst, src, {false, false, repeats,
                static_cast<uint16_t>(repeats == 1 ? 0 : 16),
                static_cast<uint16_t>(repeats == 1 ? 0 : 16 / C0)});
            SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopy(xp[((static_cast<int64_t>(batch) * c1Total + channelBlock) * plane + rowBase + posStart) * C0],
                packBuf[slot], len * C0);
            SetFlag<HardEvent::MTE3_V>(ev);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackWeights(uint32_t workerId, uint32_t workerNum) {
        const uint32_t taps = static_cast<uint32_t>(t.kh * t.kw);
        const uint32_t packedTaps = CombineColumns ? 2 * t.kh * t.combinedFw : taps;
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        const uint32_t n1PerTile = static_cast<uint32_t>(t.nTile) / 16;
        const uint32_t s = static_cast<uint32_t>(t.stride);
        uint32_t n1Pack = n1PerTile;
        while (n1Pack > 1 && (n1Pack * packedTaps > 48 || n1PerTile % n1Pack != 0 ||
               (kResidentFp32 && 2 * c1Total * nTiles * n1PerTile / n1Pack < workerNum))) {
            --n1Pack;
        }
        const uint32_t groupsPerTile = n1PerTile / n1Pack;
        const uint32_t totalGroups = nTiles * groupsPerTile;
        const uint32_t totalBlocks = c1Total * totalGroups;
        if (workerId >= totalBlocks) return;

        constexpr uint32_t kSlotBytes = 24 * 1024;
        constexpr uint32_t kSlotElems = kSlotBytes / sizeof(T);
        LocalTensor<T> rawBuf[2] = {
            ub.GetWithOffset<T>(kSlotElems, 0),
            ub.GetWithOffset<T>(kSlotElems, kSlotBytes)
        };
        LocalTensor<T> packBuf[2] = {
            ub.GetWithOffset<T>(kSlotElems, 2 * kSlotBytes),
            ub.GetWithOffset<T>(kSlotElems, 3 * kSlotBytes)
        };
        const uint32_t rawWidth = n1Pack * 16 * taps;
        const uint32_t pad = (rawWidth + C0) * C0 * sizeof(T) <= kSlotBytes;
        const uint32_t rawPitch = rawWidth + pad * C0;
        auto trans = ub.GetWithOffset<T>((rawWidth + 1) * C0, 4 * kSlotBytes);
        auto series = ub.GetWithOffset<int32_t>(n1Pack * packedTaps * 16, 5 * kSlotBytes + 32);
        auto lanes = ub.GetWithOffset<int32_t>(16, 5 * kSlotBytes + 32 + 3072);
        auto offsets = series.template ReinterpretCast<uint32_t>();
        CreateVecIndex(lanes, int32_t{0}, 16);
        if constexpr (CombineColumns) Duplicate(trans[rawWidth * C0], static_cast<T>(0), C0);
        PipeBarrier<PIPE_V>();
        Muls(lanes, lanes, static_cast<int32_t>(taps * 32), 16);
        PipeBarrier<PIPE_V>();

        uint32_t phasePackStart[4] = {0, 0, 0, 0};
        uint32_t phaseTaps[4] = {0, 0, 0, 0};
        uint32_t fracIdx = 0;
        for (uint32_t p = 0; p < phases; ++p) {
            const uint32_t py = CombineColumns ? p : p / s;
            const uint32_t px = CombineColumns ? 0 : p % s;
            const uint32_t fhCnt = filterH[py];
            const uint32_t fwCnt = CombineColumns ? t.combinedFw : filterW[px];
            phasePackStart[p] = fracIdx;
            phaseTaps[p] = fhCnt * fwCnt;
            for (uint32_t fh = 0; fh < fhCnt; ++fh) {
                const uint32_t kh = khLast[py] - fh * s;
                for (uint32_t fw = 0; fw < fwCnt; ++fw) {
                    if constexpr (CombineColumns) {
                        const int32_t first = dxMin[0] < dxMin[1] ? dxMin[0] : dxMin[1];
                        const int32_t dx = first + static_cast<int32_t>(fw);
                        for (int32_t parity = 0; parity < 2; ++parity) {
                            const int32_t kw = parity + static_cast<int32_t>(t.pad) - 2 * dx;
                            for (uint32_t ng = 0; ng < n1Pack; ++ng) {
                                auto dst = series[fracIdx * 16];
                                if (kw >= 0 && kw < t.kw) {
                                    const int32_t offset = static_cast<int32_t>((ng * 16 * taps + kh * t.kw + kw) * 32);
                                    Adds(dst, lanes, offset, 16);
                                } else {
                                    Duplicate(dst, static_cast<int32_t>(rawWidth * 32), 16);
                                }
                                ++fracIdx;
                            }
                        }
                    } else {
                        const uint32_t kw = kwLast[px] - fw * s;
                        for (uint32_t ng = 0; ng < n1Pack; ++ng) {
                            const int32_t delta = static_cast<int32_t>((ng * 16 * taps + kh * t.kw + kw) * 32);
                            Adds(series[fracIdx * 16], lanes, delta, 16);
                            ++fracIdx;
                        }
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();

        const uint32_t totalPackElems = fracIdx * kFractalElems;
        const uint16_t blkLen = static_cast<uint16_t>((n1Pack * 16 * taps * sizeof(T)) / 32);
        const uint16_t srcGap = static_cast<uint16_t>(((t.outChannels - n1Pack * 16) * taps * sizeof(T)) / 32);
        const DataCopyParams loadParams{static_cast<uint16_t>(C0), blkLen, srcGap, static_cast<uint16_t>(pad)};
        const uint64_t transAddr = reinterpret_cast<uint64_t>(trans.GetPhyAddr());
        uint64_t target[16];
        for (uint32_t j = 0; j < 16; ++j) {
            if constexpr (sizeof(T) == 2) target[j] = transAddr + j * 32;
            else target[j] = transAddr + ((j >> 1) + (j & 1) * 8) * 32;
        }
        const uint16_t dstFracGap = static_cast<uint16_t>((n1PerTile - n1Pack) * 16);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        uint32_t iter = 0;
        for (uint32_t block = workerId; block < totalBlocks; block += workerNum, ++iter) {
            const uint32_t slot = iter & 1;
            const TEventID ev = static_cast<TEventID>(slot);
            const uint32_t channelBlock = block / totalGroups;
            const uint32_t grp = block % totalGroups;
            const uint32_t nTileIdx = grp / groupsPerTile;
            const uint32_t localN1 = (grp % groupsPerTile) * n1Pack;
            const uint32_t co = nTileIdx * t.nTile + localN1 * 16;
            const uint32_t ci = channelBlock * C0;

            WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopy(rawBuf[slot], w[(static_cast<int64_t>(ci) * t.outChannels + co) * taps], loadParams);
            SetFlag<HardEvent::MTE2_V>(ev);
            const uint64_t rawAddr = reinterpret_cast<uint64_t>(rawBuf[slot].GetPhyAddr());
            const uint32_t pitch = rawPitch * sizeof(T);
            uint64_t source[16];
            for (uint32_t j = 0; j < 16; ++j) {
                if constexpr (sizeof(T) == 2) source[j] = rawAddr + j * pitch;
                else source[j] = rawAddr + (j & 7) * pitch + (j >> 3) * 32;
            }
            WaitFlag<HardEvent::MTE2_V>(ev);
            TransDataTo5HD<T>(target, source, {false, false, static_cast<uint8_t>(rawWidth / 16), 16, 16 / C0});
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev);
            using Bits = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
            Gatherb(packBuf[slot].template ReinterpretCast<Bits>(), trans.template ReinterpretCast<Bits>(),
                offsets, static_cast<uint8_t>(2 * fracIdx), {1, 8});
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);

            for (uint32_t p = 0; p < phases; ++p) {
                const uint32_t tapsP = phaseTaps[p];
                if constexpr (CombineColumns) {
                    const int64_t dst = static_cast<int64_t>(wpPhaseOffset[p]) +
                                        static_cast<int64_t>(channelBlock) * tapsP * n1PerTile * 2 + localN1;
                    const uint32_t src = phasePackStart[p];
                    if (n1Pack == n1PerTile) {
                        DataCopy(wp[dst * kFractalElems], packBuf[slot][src * kFractalElems],
                            tapsP * 2 * n1Pack * kFractalElems);
                    } else {
                        const DataCopyParams copy{static_cast<uint16_t>(tapsP),
                            static_cast<uint16_t>(n1Pack * 16), static_cast<uint16_t>(n1Pack * 16),
                            static_cast<uint16_t>((2 * n1PerTile - n1Pack) * 16)};
                        DataCopy(wp[dst * kFractalElems], packBuf[slot][src * kFractalElems], copy);
                        DataCopy(wp[(dst + n1PerTile) * kFractalElems],
                            packBuf[slot][(src + n1Pack) * kFractalElems], copy);
                    }
                    continue;
                }
                const int64_t dstFrac = static_cast<int64_t>(wpPhaseOffset[p]) +
                                        static_cast<int64_t>(nTileIdx) * c1Total * tapsP * n1PerTile +
                                        static_cast<int64_t>(channelBlock * tapsP) * n1PerTile + localN1;
                if (dstFracGap == 0) {
                    DataCopy(wp[dstFrac * kFractalElems], packBuf[slot][phasePackStart[p] * kFractalElems],
                        tapsP * n1Pack * kFractalElems);
                } else {
                    DataCopy(wp[dstFrac * kFractalElems], packBuf[slot][phasePackStart[p] * kFractalElems],
                        {static_cast<uint16_t>(tapsP), static_cast<uint16_t>(n1Pack * 16), 0, dstFracGap});
                }
            }
            SetFlag<HardEvent::MTE3_V>(ev);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreChunk(uint32_t chunk, uint32_t aicIdx, uint32_t subIdx,
                                      uint32_t& globalIter, uint32_t totalMyTasks) {
        const uint32_t s = static_cast<uint32_t>(t.stride);
        const uint32_t nTile = t.nTile;
        const uint32_t ow = static_cast<uint32_t>(t.ow);
        const int64_t yPlane = t.oh * t.ow;

        constexpr uint32_t kInSlotBytes = 40 * 1024;
        constexpr uint32_t kOutSlotBytes = 36 * 1024;
        LocalTensor<T> inBuf[2] = {
            ub.GetWithOffset<T>(kInSlotBytes / sizeof(T), 0),
            ub.GetWithOffset<T>(kInSlotBytes / sizeof(T), kInSlotBytes)
        };
        LocalTensor<T> outBuf[2] = {
            ub.GetWithOffset<T>(kOutSlotBytes / sizeof(T), 2 * kInSlotBytes),
            ub.GetWithOffset<T>(kOutSlotBytes / sizeof(T), 2 * kInSlotBytes + kOutSlotBytes)
        };

        const uint32_t w0Full = phaseW[0];
        const uint32_t w1Full = (s == 2) ? phaseW[1] : 0;
        const uint32_t slackCols = (s == 1) ? 16 : 8;
        const uint32_t colBytes = nTile * sizeof(T);
        // Max columns per contiguous strip so (s * wStrip + slackCols) * nTile * sizeof(T) <= 40 KiB
        // AND Ceiled(s * wStrip, 16) * C0 * sizeof(T) <= 36 KiB.
        uint32_t maxWStrip = (kInSlotBytes / colBytes > slackCols)
            ? ((kInSlotBytes / colBytes - slackCols) / s) : 8;
        maxWStrip = (maxWStrip / 8) * 8;
        if (maxWStrip < 8) maxWStrip = 8;
        const uint32_t maxWByOut = ((kOutSlotBytes / (C0 * sizeof(T))) / s) / 8 * 8;
        if (maxWByOut < maxWStrip) maxWStrip = maxWByOut;
        const uint32_t c0StepBytes = C0 * sizeof(T);

        const auto plan = PlanChunkLpt(chunk, aicIdx);
        uint32_t batchBegin, batchEnd, rowBegin, rowLimit;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBegin, rowLimit);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

        uint32_t inIter = 0;
        uint32_t outIter = 0;

        for (uint32_t li = 0; li < plan.myTotal; ++li) {
            uint32_t py, tk, rTiles, tasksPerBatch;
            GetMyTask(plan, li, py, tk, rTiles, tasksPerBatch);
            const uint32_t pyEnd = rowLimit < phaseH[py] ? rowLimit : phaseH[py];

            const uint32_t pipeSlot = globalIter & 1;
            const bool needAck = (globalIter + 2 < totalMyTasks);
            ++globalIter;

            const uint32_t batch = batchBegin + tk / tasksPerBatch;
            const uint32_t rem = tk % tasksPerBatch;
            const uint32_t nTileIdx = rem / rTiles;
            const uint32_t rIdx = rem % rTiles;
            uint32_t qhStart, totalRows;
            TaskRows(py, rIdx, rowBegin, pyEnd, qhStart, totalRows);
            const uint32_t coBase = nTileIdx * nTile;
            const int64_t yTileBase = (static_cast<int64_t>(batch) * t.outChannels + coBase) * yPlane;
            const int64_t slotGmBase = static_cast<int64_t>(aicIdx * 2 + pipeSlot) * slotStride;

            // Split work contiguously between the 2 paired AIVs:
            // - If totalRows >= 2: split rows (zero strided MTE2!)
            // - If totalRows == 1: split W at an 8-column boundary (zero strided MTE2!)
            uint32_t rBegin = 0, myRows = totalRows;
            uint32_t wBegin = 0, wEnd = w0Full;
            if (s == 1) {
                const uint32_t elements = totalRows * w0Full;
                const uint32_t half = (elements / 2 + 15) / 16 * 16;
                myRows = 1;
                if (half < elements) {
                    wBegin = subIdx ? half : 0;
                    wEnd = subIdx ? elements : half;
                } else {
                    wEnd = elements;
                    if (subIdx) myRows = 0;
                }
            } else if (totalRows >= 2) {
                const uint32_t rHalf = totalRows / 2;
                rBegin = subIdx == 0 ? 0 : rHalf;
                myRows = subIdx == 0 ? rHalf : (totalRows - rHalf);
            } else {
                const uint32_t wHalf = ((w0Full / 2 + 7) / 8) * 8;
                if (wHalf > 0 && wHalf < w0Full) {
                    wBegin = subIdx == 0 ? 0 : wHalf;
                    wEnd = subIdx == 0 ? wHalf : w0Full;
                } else {
                    if (subIdx == 1) myRows = 0;
                }
            }

            CrossCoreWaitFlag<2>(pipeSlot);

            if (myRows == 0 || wBegin >= wEnd) {
                if (needAck) CrossCoreSetFlag<2, PIPE_MTE2>(2 + pipeSlot);
                continue;
            }

            const uint32_t myW = wEnd - wBegin;
            const uint32_t wStrip = myW < maxWStrip ? myW : maxWStrip;
            const uint32_t wStrips = (myW + wStrip - 1) / wStrip;

            for (uint32_t j = 0; j < myRows; ++j) {
                const uint32_t rowIdx = rBegin + j;
                const int64_t oh = static_cast<int64_t>(qhStart + rowIdx) * s + py;
                for (uint32_t ws = 0; ws < wStrips; ++ws) {
                    const bool isLastRead = (j + 1 == myRows) && (ws + 1 == wStrips);
                    const uint32_t wStart = wBegin + ws * wStrip;
                    const uint32_t w0 = wEnd - wStart < wStrip ? wEnd - wStart : wStrip;
                    const uint32_t w1 = (s == 2 && wStart < w1Full)
                        ? ((w1Full - wStart < w0) ? (w1Full - wStart) : w0) : 0;
                    const uint32_t outColStart = wStart * s;
                    const uint32_t outW = (s == 1) ? w0 : (w0 + w1);
                    const uint8_t colRepeats = static_cast<uint8_t>((outW + 15) / 16);
                    const uint32_t outWPitch = static_cast<uint32_t>(colRepeats) * 16;

                    const uint32_t inS = inIter & 1;
                    const TEventID inEv = static_cast<TEventID>(inS);
                    ++inIter;
                    auto in0 = inBuf[inS];
                    auto in1 = inBuf[inS][w0 * nTile];

                    WaitFlag<HardEvent::V_MTE2>(inEv);
                    const int64_t gm0 = slotGmBase + (static_cast<int64_t>(rowIdx) * w0Full + wStart) * nTile;
                    if constexpr (CombineColumns) {
                        DataCopy(in0, ypSlots[slotGmBase + (gm0 - slotGmBase) * 2], 2 * w0 * nTile);
                    } else {
                        DataCopy(in0, ypSlots[gm0], w0 * nTile);
                        if (s == 2 && w1 > 0) {
                            const int64_t gm1 = slotGmBase + static_cast<int64_t>(slotPhaseElems) +
                                                (static_cast<int64_t>(rowIdx) * w1Full + wStart) * nTile;
                            DataCopy(in1, ypSlots[gm1], w1 * nTile);
                        }
                    }
                    if (isLastRead && needAck) {
                        CrossCoreSetFlag<2, PIPE_MTE2>(2 + pipeSlot);
                    }
                    SetFlag<HardEvent::MTE2_V>(inEv);
                    WaitFlag<HardEvent::MTE2_V>(inEv);

                    const uint16_t dstRep = colRepeats == 1 ? 0 : static_cast<uint16_t>(16 / C0);
                    const uint16_t srcRep = colRepeats == 1 ? 0 : static_cast<uint16_t>((16 / s) * (nTile / C0) * (CombineColumns ? 2 : 1));
                    const uint32_t outSrcGap = outWPitch / C0 - (outW + C0 - 1) / C0;
                    const uint32_t c0BlockBytes = C0 * outWPitch * sizeof(T);
                    uint32_t maxCoBlocks = kOutSlotBytes / c0BlockBytes;
                    if (maxCoBlocks < 1) maxCoBlocks = 1;
                    const uint32_t coStep = maxCoBlocks * C0;

                    uint64_t src[16];
                    const uint64_t r0 = reinterpret_cast<uint64_t>(in0.GetPhyAddr());
                    if constexpr (CombineColumns) {
                        for (uint32_t k = 0; k < 16; ++k) src[k] = r0 + k * colBytes;
                    } else if (s == 1) {
                        for (uint32_t k = 0; k < 16; ++k) src[k] = r0 + k * colBytes;
                    } else {
                        const uint64_t r1 = reinterpret_cast<uint64_t>((w1 > 0 ? in1 : in0).GetPhyAddr());
                        for (uint32_t k = 0; k < 8; ++k) {
                            src[2 * k] = r0 + k * colBytes;
                            src[2 * k + 1] = r1 + k * colBytes;
                        }
                    }

                    const uint64_t outRowBytes = static_cast<uint64_t>(outWPitch) * sizeof(T);
                    for (uint32_t co = 0; co < nTile; co += coStep, ++outIter) {
                        const uint32_t coCnt = nTile - co < coStep ? nTile - co : coStep;
                        const uint32_t blocks = coCnt / C0;
                        const uint32_t outS = outIter & 1;
                        const TEventID outEv = static_cast<TEventID>(outS + 2);
                        uint64_t dst[16];
                        const uint64_t oBase = reinterpret_cast<uint64_t>(outBuf[outS].GetPhyAddr());
                        if constexpr (sizeof(T) == 2) {
                            for (uint32_t c = 0; c < 16; ++c) dst[c] = oBase + c * outRowBytes;
                        } else {
                            for (uint32_t c = 0; c < 8; ++c) {
                                dst[2 * c] = oBase + c * outRowBytes;
                                dst[2 * c + 1] = oBase + c * outRowBytes + 32;
                            }
                        }
                        WaitFlag<HardEvent::MTE3_V>(outEv);
                        for (uint32_t b = 0; b < blocks; ++b) {
                            TransDataTo5HD<T>(dst, src, {false, false, colRepeats, dstRep, srcRep});
                            for (uint32_t i = 0; i < 16; ++i) {
                                src[i] += c0StepBytes;
                                dst[i] += c0BlockBytes;
                            }
                        }
                        SetFlag<HardEvent::V_MTE3>(outEv);
                        WaitFlag<HardEvent::V_MTE3>(outEv);
                        const DataCopyExtParams storeParams{
                            static_cast<uint16_t>(coCnt),
                            static_cast<uint32_t>(outW * sizeof(T)),
                            outSrcGap,
                            static_cast<uint32_t>((yPlane - outW) * sizeof(T)), 0};
                        DataCopyPad(y[yTileBase + static_cast<int64_t>(co) * yPlane + oh * ow + outColStart],
                            outBuf[outS], storeParams);
                        SetFlag<HardEvent::MTE3_V>(outEv);
                    }
                    SetFlag<HardEvent::V_MTE2>(inEv);
                }
            }
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreBands(uint32_t chunk, uint32_t aicIdx, uint32_t sub,
                                     uint32_t& iter, uint32_t total) {
        const auto plan = this->PlanBands(chunk, aicIdx);
        const uint32_t width = t.width, ow = 2 * width, nTile = t.nTile;
        const uint32_t xyElems = width * nTile;
        const uint32_t yPlane = t.oh * ow;
        const uint32_t maxRows = t.rowTile == 1 ? 1 : 2 * ((t.rowTile + 1) / 2);
        const auto in = ub.GetWithOffset<T>(2 * xyElems, 0);
        const auto out = ub.GetWithOffset<T>(maxRows * ow * nTile, 2 * xyElems * sizeof(T));
        const uint8_t repeats = ow / 16;
        const uint16_t srcRep = repeats == 1 ? 0 : 8 * nTile / C0;
        const uint16_t dstRep = repeats == 1 ? 0 : 16 / C0;
        const uint64_t colBytes = nTile * sizeof(T);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        for (uint32_t task = plan.firstTask; task < plan.taskCount; task += t.cubeCores, ++iter) {
            const uint32_t slot = iter & 1;
            uint32_t batch, nIdx, first, rows;
            this->DescribeBand(task, plan.firstBatch, batch, nIdx, first, rows);
            const bool byPhase = rows == 1;
            const uint32_t split = rows / 2;
            const uint32_t start = sub ? split : 0;
            const uint32_t myRows = sub ? rows - split : split;
            const uint32_t count = byPhase ? 1 : 2 * myRows;
            const uint32_t row0 = byPhase ? sub : 2 * start;
            const uint32_t nPitch = count * ow;
            const int64_t zOff = static_cast<int64_t>(aicIdx * 2 + slot) * slotStride;
            CrossCoreWaitFlag<2>(slot);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t row = (row0 + j) / 2;
                const uint32_t py = (row0 + j) & 1;
                const int64_t from = zOff + 2 * py * slotPhaseElems + row * xyElems;
                DataCopy(in, ypSlots[from], xyElems);
                DataCopy(in[xyElems], ypSlots[from + slotPhaseElems], xyElems);
                if (j + 1 == count && iter + 2 < total) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
                PhaseSync<HardEvent::MTE2_V>();
                uint64_t src[16], dst[16];
                const uint64_t s0 = reinterpret_cast<uint64_t>(in.GetPhyAddr());
                const uint64_t s1 = reinterpret_cast<uint64_t>(in[xyElems].GetPhyAddr());
                const uint64_t base = reinterpret_cast<uint64_t>(out[j * ow].GetPhyAddr());
                const uint64_t stride = static_cast<uint64_t>(nPitch) * sizeof(T);
                for (uint32_t k = 0; k < 8; ++k) {
                    src[2 * k] = s0 + k * colBytes;
                    src[2 * k + 1] = s1 + k * colBytes;
                }
                if constexpr (sizeof(T) == 2) {
                    for (uint32_t k = 0; k < 16; ++k) dst[k] = base + k * stride;
                } else {
                    for (uint32_t k = 0; k < 8; ++k) {
                        dst[2 * k] = base + k * stride;
                        dst[2 * k + 1] = base + k * stride + 32;
                    }
                }
                for (uint32_t c = 0; c < nTile / C0; ++c) {
                    TransDataTo5HD<T>(dst, src, {false, false, repeats, dstRep, srcRep});
                    for (uint32_t i = 0; i < 16; ++i) {
                        src[i] += 32;
                        dst[i] += C0 * stride;
                    }
                }
                PhaseSync<HardEvent::V_MTE2>();
            }
            PhaseSync<HardEvent::V_MTE3>();
            const int64_t yOff = (static_cast<int64_t>(batch) * t.outChannels + nIdx * nTile) * yPlane +
                (2 * first + row0) * ow;
            DataCopyPad(y[yOff], out, {static_cast<uint16_t>(nTile),
                static_cast<uint32_t>(nPitch * sizeof(T)), 0,
                static_cast<uint32_t>((yPlane - nPitch) * sizeof(T)), 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreResident(uint32_t core, uint32_t sub) {
        const uint32_t m = t.mTile;
        const uint32_t n = t.nTile / 2;
        const uint32_t phaseElems = m * n;
        const uint32_t tileElems = 2 * phaseElems;
        const uint32_t ow = t.ow;
        const uint32_t plane = t.oh * ow;
        const uint32_t rowPitch = 2 * t.width;
        const auto plan = this->PlanResidentTasks(core);
        uint32_t iter = 0;
        for (uint32_t task = plan.first; task < plan.end; task += plan.step, ++iter) {
            const uint32_t batch = task / plan.rowsPerBatch;
            const uint32_t row = task % plan.rowsPerBatch * t.rowTile;
            const bool nextSlotUse = task + 2 * plan.step < plan.end;
            const uint32_t slot = iter & 1;
            const auto inEv = static_cast<TEventID>(slot);
            const auto outEv = static_cast<TEventID>(2 + slot);
            const auto in = ub.GetWithOffset<T>(tileElems, slot * tileElems * sizeof(T));
            const auto out = ub.GetWithOffset<T>(tileElems, (2 + slot) * tileElems * sizeof(T));
            const int64_t from = static_cast<int64_t>(core * 2 + slot) * slotStride + sub * phaseElems;
            CrossCoreWaitFlag<2>(slot);
            if (iter >= 2) WaitFlag<HardEvent::V_MTE2>(inEv);
            DataCopy(in, ypSlots[from], phaseElems);
            DataCopy(in[phaseElems], ypSlots[from + slotPhaseElems], phaseElems);
            if (nextSlotUse) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            PhaseSync<HardEvent::MTE2_V>(inEv);
            if (iter >= 2) WaitFlag<HardEvent::MTE3_V>(outEv);

            uint64_t src[16], dst[16];
            const uint64_t p0 = reinterpret_cast<uint64_t>(in.GetPhyAddr());
            const uint64_t p1 = reinterpret_cast<uint64_t>(in[phaseElems].GetPhyAddr());
            const uint64_t d0 = reinterpret_cast<uint64_t>(out.GetPhyAddr());
            constexpr uint32_t colStride = 16 * sizeof(T);
            const uint16_t srcRep = 8 * colStride / 32;
            for (uint32_t x = 0; x < 8; ++x) {
                src[2 * x] = p0 + x * colStride;
                src[2 * x + 1] = p1 + x * colStride;
            }
            if constexpr (sizeof(T) == 2) {
                for (uint32_t x = 0; x < 16; ++x) dst[x] = d0 + x * 2 * m * sizeof(T);
            } else {
                for (uint32_t x = 0; x < 8; ++x) {
                    dst[2 * x] = d0 + x * 2 * m * sizeof(T);
                    dst[2 * x + 1] = dst[2 * x] + 32;
                }
            }
            for (uint32_t group = 0; group < n / 16; ++group) {
                TransDataTo5HD<T>(dst, src, {false, false, static_cast<uint8_t>(m / 8), 16 / C0, srcRep});
                if constexpr (sizeof(T) == 4) {
                    for (uint32_t x = 0; x < 16; ++x) {
                        src[x] += 32;
                        dst[x] += 2 * m * C0 * sizeof(T);
                    }
                    TransDataTo5HD<T>(dst, src, {false, false, static_cast<uint8_t>(m / 8), 16 / C0, srcRep});
                }
                for (uint32_t x = 0; x < 16; ++x) {
                    src[x] += m * colStride - (sizeof(T) == 4 ? 32 : 0);
                    dst[x] += 2 * m * C0 * sizeof(T);
                }
            }

            if (nextSlotUse) SetFlag<HardEvent::V_MTE2>(inEv);
            PhaseSync<HardEvent::V_MTE3>(outEv);
            const int64_t base = (static_cast<int64_t>(batch) * t.outChannels + sub * n) * plane +
                (2 * row + plan.py) * ow;
            const uint32_t remaining = phaseH[plan.py] - row;
            const uint32_t rows = remaining < t.rowTile ? remaining : t.rowTile;
            if (ow == rowPitch) {
                const DataCopyParams copy{static_cast<uint16_t>(n), static_cast<uint16_t>(ow / C0),
                    static_cast<uint16_t>((2 * m - rowPitch) / C0), static_cast<uint16_t>((plane - ow) / C0)};
                for (uint32_t r = 0; r < rows; ++r) DataCopy(y[base + 2 * r * ow], out[r * rowPitch], copy);
            } else {
                const DataCopyExtParams copy{static_cast<uint16_t>(n), static_cast<uint32_t>(ow * sizeof(T)),
                    (2 * m - rowPitch) / C0, static_cast<uint32_t>((plane - ow) * sizeof(T)), 0};
                for (uint32_t r = 0; r < rows; ++r) DataCopyPad(y[base + 2 * r * ow], out[r * rowPitch], copy);
            }
            if (nextSlotUse) SetFlag<HardEvent::MTE3_V>(outEv);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackAndStoreResidentFp32(uint32_t id, uint32_t workers) {
        const uint32_t weightGroups = t.inChannels / C0;
        const uint32_t weightWorkers = weightGroups < workers / 3 ? weightGroups : workers / 3;
        const bool splitRows = t.numChunks == 2;
        const uint32_t height = t.height;
        const uint32_t firstRows = splitRows ? t.chunkSpan + 1 : height;
        if (id < weightWorkers) {
            PackWeights(id, weightWorkers);
        } else {
            PackInputRows(0, splitRows ? 1 : t.batches, 0, firstRows, id - weightWorkers, workers - weightWorkers);
        }
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0>(8);
        CrossCoreSetFlag<2, PIPE_MTE3>(9);
        if (splitRows) {
            uint32_t tailWorkers = workers;
            if (t.batches > 1) {
                tailWorkers = workers * (height - firstRows) / (t.batches * height - firstRows);
                if (tailWorkers == 0) tailWorkers = 1;
            }
            if (id < tailWorkers) {
                PackInputRows(0, 1, firstRows, height, id, tailWorkers);
            } else {
                PackInputRows(1, t.batches - 1, 0, height, id - tailWorkers, workers - tailWorkers);
            }
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }
        StoreResident(id >> 1, id & 1);
    }

    __aicore__ inline void StoreFullInput(uint32_t chunk, uint32_t aicIdx, uint32_t sub,
                                         uint32_t& iter, uint32_t total) {
        const uint32_t planCore = (chunk & 1) ? (t.cubeCores - 1 - aicIdx) : aicIdx;
        const auto plan = PlanChunkLpt(chunk, planCore);
        const uint32_t width = t.width, ow = t.ow, n = t.nTile;
        const uint32_t rows = t.rowTile, channels = n / 2;
        const uint32_t m = rows * width;
        const uint32_t phaseElems = m * channels;
        const uint32_t yPlane = t.oh * ow;
        const auto src0 = ub.GetWithOffset<T>(phaseElems, 0);
        const auto src1 = ub.GetWithOffset<T>(phaseElems, phaseElems * sizeof(T));
        const auto out = ub.GetWithOffset<T>(2 * phaseElems, 2 * phaseElems * sizeof(T));
        const DataCopyParams store{static_cast<uint16_t>(channels), static_cast<uint16_t>(ow / C0),
            static_cast<uint16_t>((2 * m - ow) / C0), static_cast<uint16_t>((yPlane - ow) / C0)};
        const uint8_t repeats = m / 8;
        const uint64_t rowBytes = 2 * m * sizeof(T);
        constexpr uint64_t colBytes = 16 * sizeof(T);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        for (uint32_t li = 0; li < plan.myTotal; ++li, ++iter) {
            uint32_t py, batch, nIdx;
            int32_t row;
            this->GetFullInputTask(plan, li, py, batch, nIdx, row);
            const uint32_t slot = iter & 1;
            const int64_t from = static_cast<int64_t>(aicIdx * 2 + slot) * slotStride + sub * phaseElems;
            CrossCoreWaitFlag<2>(slot);
            DataCopy(src0, ypSlots[from], phaseElems);
            DataCopy(src1, ypSlots[from + slotPhaseElems], phaseElems);
            if (iter + 2 < total) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            PhaseSync<HardEvent::MTE2_V>();

            const int64_t yOff = (static_cast<int64_t>(batch) * t.outChannels + nIdx * n + sub * channels) * yPlane +
                (2 * row + py) * ow;
            uint64_t src[16], dest[16];
            const uint64_t s0 = reinterpret_cast<uint64_t>(src0.GetPhyAddr());
            const uint64_t s1 = reinterpret_cast<uint64_t>(src1.GetPhyAddr());
            const uint64_t base = reinterpret_cast<uint64_t>(out.GetPhyAddr());
            for (uint32_t k = 0; k < 8; ++k) {
                src[2 * k] = s0 + k * colBytes;
                src[2 * k + 1] = s1 + k * colBytes;
                dest[2 * k] = base + k * rowBytes;
                dest[2 * k + 1] = base + k * rowBytes + 32;
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            for (uint32_t c = 0; c < channels / 16; ++c) {
                TransDataTo5HD<T>(dest, src, {false, false, repeats, 16 / C0, 8 * 16 / C0});
                for (uint32_t k = 0; k < 16; ++k) {
                    src[k] += 32;
                    dest[k] += C0 * rowBytes;
                }
                TransDataTo5HD<T>(dest, src, {false, false, repeats, 16 / C0, 8 * 16 / C0});
                for (uint32_t k = 0; k < 16; ++k) {
                    src[k] += m * colBytes - 32;
                    dest[k] += C0 * rowBytes;
                }
            }
            PhaseSync<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t j = 0; j < rows; ++j) {
                DataCopy(y[yOff + 2 * j * ow], out[j * ow], store);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            PhaseSync<HardEvent::V_MTE2>();
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR workspace,
                               const ConvTranspose2DPlan& td) {
        this->Bind(workspace, td);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yy));
        pipe.InitBuffer(ub, kPackUbBytes);

        const uint32_t aivId = GetBlockIdx();
        const uint32_t aivNum = 2 * t.cubeCores;
        const uint32_t subIdx = aivId & 1;
        const uint32_t aicIdx = aivId >> 1;
        uint32_t totalMyTasks = 0;
        if constexpr (FullInput) {
            for (uint32_t c = 0; c < t.numChunks; ++c) {
                const uint32_t planCore = (c & 1) ? (t.cubeCores - 1 - aicIdx) : aicIdx;
                totalMyTasks += PlanChunkLpt(c, planCore).myTotal;
            }
        } else {
            totalMyTasks = ResidentWeights ? 0 :
                (RowBand ? this->CountBands(aicIdx) : CountTotalMyTasks(aicIdx));
        }

        if constexpr (kResidentFp32) {
            PackAndStoreResidentFp32(aivId, aivNum);
            return;
        }
        PackWeights(aivId, aivNum);
        if constexpr (ResidentWeights) {
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(10);
        }
        PackInputChunk(0, aivId, aivNum);
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0>(8);
        CrossCoreSetFlag<2, PIPE_MTE3>(9);

        uint32_t globalIter = 0;
        for (uint32_t c = 0; c < t.numChunks; ++c) {
            if (c + 1 < t.numChunks) {
                PackInputChunk(c + 1, aivId, aivNum);
                CrossCoreSetFlag<0, PIPE_MTE3>(8);
                CrossCoreWaitFlag<0>(8);
                CrossCoreSetFlag<2, PIPE_MTE3>(9);
            }
            if constexpr (ResidentWeights) {
                if (c + 1 == t.numChunks) StoreResident(aicIdx, subIdx);
            } else if constexpr (FullInput) {
                StoreFullInput(c, aicIdx, subIdx, globalIter, totalMyTasks);
            } else if constexpr (RowBand) {
                StoreBands(c, aicIdx, subIdx, globalIter, totalMyTasks);
            } else {
                StoreChunk(c, aicIdx, subIdx, globalIter, totalMyTasks);
            }
        }
    }
};

template<typename T, bool BalancedRows, bool CombineColumns, bool RowBand>
class HybridPhaseCube : private HybridPhaseWorkspace<T, BalancedRows, CombineColumns> {
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::C0;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::kFractalElems;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::t;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::xp;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::wp;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::ypSlots;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::filterH;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::filterW;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::dyMin;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::dxMin;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phaseH;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phaseW;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::wpPhaseOffset;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phases;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::nTiles;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::slotPhaseElems;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::slotStride;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyOrder;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyWeight;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyActiveCount;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::ChunkBounds;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::PlanChunkLpt;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::TaskRows;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::GetMyTask;

    TPipe pipe;
    TQue<TPosition::A1, 2> qa1;
    TQue<TPosition::B1, 2> qb1;
    TQue<TPosition::A2, 2> qa2;
    TQue<TPosition::B2, 2> qb2;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::CO1> cBuf;
    TBuf<TPosition::C1> biasL1;
    TBuf<TPosition::C2> biasBT;
    GlobalTensor<float> bias;

    uint32_t inColStart[2], l1WPhase[2];
    uint8_t padLeftPhase[2], padRightPhase[2];
    uint32_t a1SlotElems, b1PhaseOff[2];
    bool allBiasInBT, cacheWp, wpLoaded[2];
    int32_t loadedBiasCo;

    __aicore__ inline void ComputeBands(uint32_t chunk, uint32_t aicIdx,
                                         uint32_t& iter, uint32_t& fixIter) {
        const auto plan = this->PlanBands(chunk, aicIdx);
        const uint32_t width = t.width, plane = t.height * width;
        const uint32_t n = t.nTile, n1 = n / 16;
        const uint32_t channelBlock = t.inChannels / C0;
        for (uint32_t task = plan.firstTask; task < plan.taskCount; task += t.cubeCores, ++iter) {
            uint32_t batch, nIdx, first, rows;
            this->DescribeBand(task, plan.firstBatch, batch, nIdx, first, rows);
            const uint32_t co = nIdx * n;
            const uint16_t m = rows * width;
            const uint16_t live = t.height - first < rows + 1 ? t.height - first : rows + 1;
            const uint32_t slot = iter & 1;
            if (iter >= 2) CrossCoreWaitFlag<2>(2 + slot);

            auto a1 = qa1.template AllocTensor<T>();
            const int64_t xOff = (static_cast<int64_t>(batch) * channelBlock * plane + first * width) * C0;
            DataCopy(a1, xp[xOff], {static_cast<uint16_t>(channelBlock), static_cast<uint16_t>(live * width),
                static_cast<uint16_t>(plane - live * width), 0});
            qa1.EnQue(a1);
            a1 = qa1.template DeQue<T>();
            if (t.hasBias && !allBiasInBT && loadedBiasCo != static_cast<int32_t>(co)) {
                if (loadedBiasCo >= 0) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                DataCopy(biasBT.Get<float>(), biasL1.Get<float>()[co], {1, static_cast<uint16_t>(n1), 0, 0});
                PhaseSync<HardEvent::MTE1_M>(EVENT_ID3);
                loadedBiasCo = co;
            }
            const auto btTensor = t.hasBias ? biasBT.Get<float>()[allBiasInBT ? co : 0] : LocalTensor<float>();
            const int64_t yOff = static_cast<int64_t>(aicIdx * 2 + slot) * slotStride;
            for (uint32_t p = 0; p < 4; ++p, ++fixIter) {
                const uint32_t py = p >> 1;
                const uint32_t px = p & 1;
                const uint32_t taps = (1 + py) * (1 + px);
                const uint32_t localK = channelBlock * taps * C0;
                const int64_t wBase = wpPhaseOffset[p] + static_cast<int64_t>(nIdx) * channelBlock * taps * n1;
                const uint32_t cs = fixIter & 1;
                const TEventID ev = static_cast<TEventID>(cs);
                if (fixIter >= 2) WaitFlag<HardEvent::FIX_M>(ev);
                const auto acc = cBuf.Get<float>()[cs * t.mTile * n];
                LoadData3DParamsV2<T> load{};
                load.padList[1] = px;
                load.padList[3] = rows + py > live ? rows + py - live : 0;
                load.l1H = live;
                load.l1W = width;
                load.channelSize = channelBlock * C0;
                load.mExtension = m;
                load.strideW = 1;
                load.strideH = 1;
                load.filterW = 1 + px;
                load.filterH = 1 + py;
                load.dilationFilterW = 1;
                load.dilationFilterH = 1;
                load.padValue = static_cast<T>(0);
                for (uint32_t k = 0; k < localK; k += t.kTile) {
                    const uint16_t kk = localK - k < t.kTile ? localK - k : t.kTile;
                    const uint16_t nFractals = kk / C0 * n1;
                    auto b1 = qb1.template AllocTensor<T>();
                    DataCopy(b1, wp[(wBase + (k / C0) * n1) * kFractalElems],
                        {1, static_cast<uint16_t>(nFractals * 16), 0, 0});
                    qb1.EnQue(b1);
                    b1 = qb1.template DeQue<T>();
                    auto a2 = qa2.template AllocTensor<T>();
                    auto b2 = qb2.template AllocTensor<T>();
                    load.kExtension = kk;
                    load.kStartPt = k;
                    LoadData(a2, a1, load);
                    LoadData2DParams ld{};
                    ld.srcStride = 1;
                    ld.repeatTimes = nFractals;
                    LoadData(b2, b1, ld);
                    qa2.EnQue(a2);
                    qb2.EnQue(b2);
                    qb1.FreeTensor(b1);
                    a2 = qa2.template DeQue<T>();
                    b2 = qb2.template DeQue<T>();
                    if ((n == 16 || m == 16) && k) PipeBarrier<PIPE_M>();
                    MmadParams mm{};
                    mm.m = m;
                    mm.n = n;
                    mm.k = kk;
                    mm.unitFlag = k + kk == localK ? 3 : 2;
                    if (!k && t.hasBias) {
                        mm.cmatrixInitVal = false;
                        mm.cmatrixSource = true;
                        Mmad(acc, a2, b2, btTensor, mm);
                    } else {
                        mm.cmatrixInitVal = k == 0;
                        Mmad(acc, a2, b2, mm);
                    }
                    qa2.FreeTensor(a2);
                    qb2.FreeTensor(b2);
                }
                constexpr QuantMode_t qmode = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
                const FixpipeParamsV220 fix{static_cast<uint16_t>(n), m, m, n, false, qmode, 0, 1, 0, 0, 3};
                Fixpipe<T, float, CFG_ROW_MAJOR>(ypSlots[yOff + p * slotPhaseElems], acc, fix);
                SetFlag<HardEvent::FIX_M>(ev);
            }
            qa1.FreeTensor(a1);
            if (t.hasBias && !allBiasInBT) SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            CrossCoreSetFlag<2, PIPE_FIX>(slot);
        }
    }

    __aicore__ inline void ComputeChunk(uint32_t chunk, uint32_t aicIdx,
                                        uint32_t& globalIter, uint32_t& l0cIter) {
        const uint32_t s = static_cast<uint32_t>(t.stride);
        const uint32_t d = static_cast<uint32_t>(t.dilation);
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        const uint16_t nActual = t.nTile * (CombineColumns ? 2 : 1);
        const uint16_t n1PerTile = nActual / 16;
        const int64_t plane = t.height * t.width;
        const bool shareInputWindow = !CombineColumns && s == 2 && c1Total == t.c1Chunk &&
            phaseW[0] == phaseW[1] && inColStart[0] == inColStart[1] &&
            l1WPhase[0] == l1WPhase[1];

        const auto plan = PlanChunkLpt(chunk, aicIdx);
        uint32_t batchBegin, batchEnd, rowBegin, rowLimit;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBegin, rowLimit);

        for (uint32_t li = 0; li < plan.myTotal; ++li) {
            uint32_t py, tk, rTiles, tasksPerBatch;
            GetMyTask(plan, li, py, tk, rTiles, tasksPerBatch);
            const uint32_t pyEnd = rowLimit < phaseH[py] ? rowLimit : phaseH[py];

            const uint32_t pipeSlot = globalIter & 1;
            if (globalIter >= 2) {
                CrossCoreWaitFlag<2>(2 + pipeSlot);
            }
            ++globalIter;

            const uint32_t batch = batchBegin + tk / tasksPerBatch;
            const uint32_t rem = tk % tasksPerBatch;
            const uint32_t nTileIdx = rem / rTiles;
            const uint32_t rIdx = rem % rTiles;
            uint32_t qhStart, rows;
            TaskRows(py, rIdx, rowBegin, pyEnd, qhStart, rows);
            const uint32_t co = nTileIdx * t.nTile;

            if (t.hasBias && !allBiasInBT && loadedBiasCo != static_cast<int32_t>(co)) {
                if (loadedBiasCo >= 0) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                DataCopy(biasBT.Get<float>(), biasL1.Get<float>()[co], {1, n1PerTile, 0, 0});
                SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
                loadedBiasCo = static_cast<int32_t>(co);
            }
            const auto btTensor = t.hasBias ? biasBT.Get<float>()[allBiasInBT ? co : 0] : LocalTensor<float>();

            const int64_t xpBatchBase = static_cast<int64_t>(batch) * c1Total * plane * C0;
            const int64_t slotGmBase = static_cast<int64_t>(aicIdx * 2 + pipeSlot) * slotStride;

            LocalTensor<T> sharedA1;
            for (uint32_t px = 0; px < (CombineColumns ? 1u : s); ++px) {
                const uint32_t p = CombineColumns ? py : py * s + px;
                const uint32_t pW = phaseW[px];
                if (pW == 0) continue;
                const uint32_t mActual = rows * pW;
                const uint16_t mExt = static_cast<uint16_t>((mActual + 15) / 16 * 16);

                const uint32_t l0cSlot = l0cIter & 1;
                const TEventID fixId = static_cast<TEventID>(l0cSlot);
                const auto accumulator = cBuf.Get<float>()[l0cSlot * t.mTile * nActual];
                if (l0cIter >= 2) WaitFlag<HardEvent::FIX_M>(fixId);
                ++l0cIter;

                const uint32_t fhCount = filterH[py];
                const uint32_t fwCount = CombineColumns ? t.combinedFw : filterW[px];
                const uint32_t tapsP = fhCount * fwCount;
                const int64_t wpPhaseNTile = static_cast<int64_t>(wpPhaseOffset[p]) +
                                             static_cast<int64_t>(nTileIdx) * c1Total * tapsP * n1PerTile;
                const int32_t row0 = static_cast<int32_t>(qhStart);
                const int32_t row1 = static_cast<int32_t>(qhStart + (mExt - 1) / pW);
                const int32_t ihFirst = row0 + dyMin[py];
                const int32_t ihLast = row1 + dyMin[py] + static_cast<int32_t>((fhCount - 1) * d);
                const int32_t inRowStart = ihFirst > 0 ? ihFirst : 0;
                const int32_t inRowEnd = ihLast + 1 < t.height ? ihLast + 1 : static_cast<int32_t>(t.height);
                const uint16_t l1W = static_cast<uint16_t>(l1WPhase[px]);
                const uint8_t padL = padLeftPhase[px];
                const uint8_t padR = padRightPhase[px];

                if (inRowStart >= inRowEnd) {
                    auto a1 = qa1.template AllocTensor<T>();
                    InitConstValue(a1, {1, l1W, 0, static_cast<T>(0)});
                    qa1.EnQue(a1);
                    a1 = qa1.template DeQue<T>();
                    auto b1 = qb1.template AllocTensor<T>();
                    DataCopy(b1, wp[wpPhaseNTile * kFractalElems], {1, static_cast<uint16_t>(n1PerTile * 16), 0, 0});
                    qb1.EnQue(b1);
                    b1 = qb1.template DeQue<T>();
                    auto a2 = qa2.template AllocTensor<T>();
                    auto b2 = qb2.template AllocTensor<T>();
                    LoadData3DParamsV2<T> load3d;
                    load3d.padList[0] = padL;
                    load3d.padList[1] = padR;
                    load3d.padList[2] = 0;
                    load3d.padList[3] = static_cast<uint8_t>(row1 - row0 + (fhCount - 1) * d);
                    load3d.l1H = 1;
                    load3d.l1W = l1W;
                    load3d.channelSize = C0;
                    load3d.kExtension = C0;
                    load3d.mExtension = mExt;
                    load3d.kStartPt = 0;
                    load3d.mStartPt = 0;
                    load3d.strideW = 1;
                    load3d.strideH = 1;
                    load3d.filterW = static_cast<uint8_t>(fwCount);
                    load3d.filterH = static_cast<uint8_t>(fhCount);
                    load3d.dilationFilterW = static_cast<uint8_t>(d);
                    load3d.dilationFilterH = static_cast<uint8_t>(d);
                    load3d.padValue = static_cast<T>(0);
                    LoadData(a2, a1, load3d);
                    LoadData2DParams load2d{};
                    load2d.srcStride = 1;
                    load2d.repeatTimes = static_cast<uint8_t>(n1PerTile);
                    LoadData(b2, b1, load2d);
                    qa2.EnQue(a2);
                    qb2.EnQue(b2);
                    qa1.FreeTensor(a1);
                    qb1.FreeTensor(b1);
                    a2 = qa2.template DeQue<T>();
                    b2 = qb2.template DeQue<T>();
                    MmadParams mma{};
                    mma.m = mExt;
                    mma.n = nActual;
                    mma.k = C0;
                    mma.unitFlag = 3;
                    if (t.hasBias) {
                        mma.cmatrixInitVal = false;
                        mma.cmatrixSource = true;
                        Mmad(accumulator, a2, b2, btTensor, mma);
                    } else {
                        mma.cmatrixInitVal = true;
                        mma.cmatrixSource = false;
                        Mmad(accumulator, a2, b2, mma);
                    }
                    qa2.FreeTensor(a2);
                    qb2.FreeTensor(b2);
                } else {
                    const uint16_t l1H = static_cast<uint16_t>(inRowEnd - inRowStart);
                    const uint8_t padT = static_cast<uint8_t>(inRowStart - ihFirst);
                    const uint8_t padB = static_cast<uint8_t>((ihLast + 1) - inRowEnd);
                    const bool fullW = (inColStart[px] == 0 && l1W == static_cast<uint16_t>(t.width));

                    for (uint32_t c1Start = 0; c1Start < c1Total; c1Start += t.c1Chunk) {
                        const uint32_t c1Count = c1Total - c1Start < t.c1Chunk ? c1Total - c1Start : t.c1Chunk;
                        LocalTensor<T> a1;
                        if (shareInputWindow && px == 1) {
                            a1 = sharedA1;
                        } else {
                            a1 = qa1.template AllocTensor<T>();
                            if (fullW) {
                                const int64_t xpOff = xpBatchBase + (static_cast<int64_t>(c1Start) * plane + static_cast<int64_t>(inRowStart) * t.width) * C0;
                                DataCopy(a1, xp[xpOff], {static_cast<uint16_t>(c1Count),
                                    static_cast<uint16_t>(l1H * t.width),
                                    static_cast<uint16_t>((t.height - l1H) * t.width), 0});
                            } else {
                                for (uint32_t c = 0; c < c1Count; ++c) {
                                    const int64_t xpOff = xpBatchBase + (static_cast<int64_t>(c1Start + c) * plane +
                                        static_cast<int64_t>(inRowStart) * t.width + inColStart[px]) * C0;
                                    DataCopy(a1[c * l1H * l1W * C0], xp[xpOff],
                                        {l1H, l1W, static_cast<uint16_t>(t.width - l1W), 0});
                                }
                            }
                            qa1.EnQue(a1);
                            a1 = qa1.template DeQue<T>();
                        }

                        const uint32_t localKTotal = c1Count * tapsP * C0;
                        LoadData3DParamsV2<T> load3d;
                        load3d.padList[0] = padL;
                        load3d.padList[1] = padR;
                        load3d.padList[2] = padT;
                        load3d.padList[3] = padB;
                        load3d.l1H = l1H;
                        load3d.l1W = l1W;
                        load3d.channelSize = static_cast<uint16_t>(c1Count * C0);
                        load3d.mExtension = mExt;
                        load3d.mStartPt = 0;
                        load3d.strideW = 1;
                        load3d.strideH = 1;
                        load3d.filterW = static_cast<uint8_t>(fwCount);
                        load3d.filterH = static_cast<uint8_t>(fhCount);
                        load3d.dilationFilterW = static_cast<uint8_t>(d);
                        load3d.dilationFilterH = static_cast<uint8_t>(d);
                        load3d.padValue = static_cast<T>(0);

                        for (uint32_t kLocal = 0; kLocal < localKTotal; kLocal += t.kTile) {
                            const uint16_t kActual = static_cast<uint16_t>(
                                localKTotal - kLocal < t.kTile ? localKTotal - kLocal : t.kTile);
                            const uint16_t kBlocks = kActual / C0;
                            const uint32_t kBlockStart = c1Start * tapsP + kLocal / C0;

                            auto b1 = qb1.template AllocTensor<T>();
                            const int64_t wpOff = (wpPhaseNTile + static_cast<int64_t>(kBlockStart) * n1PerTile) * kFractalElems;
                            DataCopy(b1, wp[wpOff], {1, static_cast<uint16_t>(kBlocks * n1PerTile * 16), 0, 0});
                            qb1.EnQue(b1);
                            b1 = qb1.template DeQue<T>();

                            auto a2 = qa2.template AllocTensor<T>();
                            auto b2 = qb2.template AllocTensor<T>();
                            load3d.kExtension = kActual;
                            load3d.kStartPt = static_cast<uint16_t>(kLocal);
                            if (kLocal) LoadData<T, kReuseLoad3dParams>(a2, a1, load3d);
                            else LoadData(a2, a1, load3d);

                            LoadData2DParams load2d{};
                            load2d.srcStride = 1;
                            load2d.repeatTimes = static_cast<uint8_t>(kBlocks * n1PerTile);
                            LoadData(b2, b1, load2d);

                            qa2.EnQue(a2);
                            qb2.EnQue(b2);
                            qb1.FreeTensor(b1);

                            a2 = qa2.template DeQue<T>();
                            b2 = qb2.template DeQue<T>();
                            const bool isFirst = (c1Start == 0 && kLocal == 0);
                            const bool isLast = (c1Start + c1Count == c1Total && kLocal + kActual == localKTotal);
                            if ((nActual == 16 || mExt == 16) && !isFirst) PipeBarrier<PIPE_M>();
                            MmadParams mma{};
                            mma.m = mExt;
                            mma.n = nActual;
                            mma.k = kActual;
                            mma.unitFlag = isLast ? 3 : 2;
                            if (isFirst && t.hasBias) {
                                mma.cmatrixInitVal = false;
                                mma.cmatrixSource = true;
                                Mmad(accumulator, a2, b2, btTensor, mma);
                            } else {
                                mma.cmatrixInitVal = isFirst;
                                mma.cmatrixSource = false;
                                Mmad(accumulator, a2, b2, mma);
                            }
                            qa2.FreeTensor(a2);
                            qb2.FreeTensor(b2);
                        }
                        if (shareInputWindow && px == 0) {
                            sharedA1 = a1;
                        } else {
                            qa1.FreeTensor(a1);
                        }
                    }
                }

                constexpr QuantMode_t qmode = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
                const FixpipeParamsV220 fix{
                    nActual, static_cast<uint16_t>(mActual), mExt,
                    static_cast<uint32_t>(nActual), false,
                    qmode, 0, 1, 0, 0, 3};
                Fixpipe<T, float, CFG_ROW_MAJOR>(ypSlots[slotGmBase + static_cast<int64_t>(px) * slotPhaseElems],
                    accumulator, fix);
                SetFlag<HardEvent::FIX_M>(fixId);
            }

            if (t.hasBias && !allBiasInBT) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
            }
            CrossCoreSetFlag<2, PIPE_FIX>(pipeSlot);
        }
    }

    __aicore__ inline void LoadCombineA1(LocalTensor<T> a1, uint32_t batch, uint32_t py,
                                         uint32_t qhStart, uint16_t mExt, uint32_t c1Total,
                                         int64_t plane, uint16_t& l1H, uint8_t& padT,
                                         uint8_t& padB, bool& empty) {
        const uint32_t pW = phaseW[0];
        const uint32_t fhCount = filterH[py];
        const uint32_t d = static_cast<uint32_t>(t.dilation);
        const int32_t row0 = static_cast<int32_t>(qhStart);
        const int32_t row1 = static_cast<int32_t>(qhStart + (mExt - 1) / pW);
        const int32_t ihFirst = row0 + dyMin[py];
        const int32_t ihLast = row1 + dyMin[py] + static_cast<int32_t>((fhCount - 1) * d);
        const int32_t inRowStart = ihFirst > 0 ? ihFirst : 0;
        const int32_t inRowEnd = ihLast + 1 < t.height ? ihLast + 1 : static_cast<int32_t>(t.height);
        const uint16_t l1W = static_cast<uint16_t>(l1WPhase[0]);
        if (inRowStart >= inRowEnd) {
            empty = true;
            l1H = 1;
            padT = 0;
            padB = static_cast<uint8_t>(row1 - row0 + (fhCount - 1) * d);
            InitConstValue(a1, {1, l1W, 0, static_cast<T>(0)});
            return;
        }
        empty = false;
        l1H = static_cast<uint16_t>(inRowEnd - inRowStart);
        padT = static_cast<uint8_t>(inRowStart - ihFirst);
        padB = static_cast<uint8_t>((ihLast + 1) - inRowEnd);
        const int64_t xpBatchBase = static_cast<int64_t>(batch) * c1Total * plane * C0;
        if (inColStart[0] == 0 && l1W == static_cast<uint16_t>(t.width)) {
            const int64_t xpOff = xpBatchBase + static_cast<int64_t>(inRowStart) * t.width * C0;
            DataCopy(a1, xp[xpOff], {static_cast<uint16_t>(c1Total),
                static_cast<uint16_t>(l1H * t.width),
                static_cast<uint16_t>((t.height - l1H) * t.width), 0});
        } else {
            for (uint32_t c = 0; c < c1Total; ++c) {
                const int64_t xpOff = xpBatchBase + (static_cast<int64_t>(c) * plane +
                    static_cast<int64_t>(inRowStart) * t.width + inColStart[0]) * C0;
                DataCopy(a1[c * l1H * l1W * C0], xp[xpOff],
                    {l1H, l1W, static_cast<uint16_t>(t.width - l1W), 0});
            }
        }
    }

    __aicore__ inline void ComputeChunkCombineCached(uint32_t chunk, uint32_t aicIdx,
                                                     uint32_t& globalIter, uint32_t& l0cIter) {
        const auto plan = PlanChunkLpt(chunk, aicIdx);
        if (plan.myTotal == 0) return;
        uint32_t batchBegin, batchEnd, rowBegin, rowLimit;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBegin, rowLimit);
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        const uint16_t nActual = t.nTile * 2;
        const uint16_t n1PerTile = nActual / 16;
        const int64_t plane = t.height * t.width;
        const uint32_t pW = phaseW[0];
        if (pW == 0) return;
        const uint32_t weightBurst = 2 * t.kTile;
        const uint16_t l1W = static_cast<uint16_t>(l1WPhase[0]);
        const uint8_t padL = padLeftPhase[0];
        const uint8_t padR = padRightPhase[0];
        const uint32_t d = static_cast<uint32_t>(t.dilation);
        const auto a1Base = a1Buf.Get<T>();
        const auto b1Base = b1Buf.Get<T>();
        const auto btTensor = t.hasBias ? biasBT.Get<float>() : LocalTensor<float>();

        uint32_t curPy, curTk, curRTiles, curTpb;
        GetMyTask(plan, 0, curPy, curTk, curRTiles, curTpb);
        uint32_t curBatch = batchBegin + curTk / curTpb;
        uint32_t curQhStart, curRows;
        TaskRows(curPy, (curTk % curTpb) % curRTiles, rowBegin,
            rowLimit < phaseH[curPy] ? rowLimit : phaseH[curPy], curQhStart, curRows);
        uint32_t curMActual = curRows * pW;
        uint16_t curMExt = static_cast<uint16_t>((curMActual + 15) / 16 * 16);
        uint16_t curL1H = 0;
        uint8_t curPadT = 0, curPadB = 0;
        bool curEmpty = false;
        LoadCombineA1(a1Base[0], curBatch, curPy, curQhStart, curMExt, c1Total, plane,
            curL1H, curPadT, curPadB, curEmpty);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

        for (uint32_t li = 0; li < plan.myTotal; ++li) {
            const uint32_t aSlot = li & 1;
            const auto aEv = static_cast<TEventID>(EVENT_ID4 + aSlot);
            const bool hasNext = li + 1 < plan.myTotal;
            uint32_t nxtPy = 0, nxtBatch = 0, nxtQhStart = 0, nxtRows = 0, nxtMActual = 0;
            uint16_t nxtMExt = 0, nxtL1H = 0;
            uint8_t nxtPadT = 0, nxtPadB = 0;
            bool nxtEmpty = false;
            bool nextPrefetched = false;

            const uint32_t l0cSlot = l0cIter & 1;
            const TEventID fixId = static_cast<TEventID>(l0cSlot);
            const auto accumulator = cBuf.Get<float>()[l0cSlot * t.mTile * nActual];
            if (l0cIter >= 2) WaitFlag<HardEvent::FIX_M>(fixId);
            ++l0cIter;

            const uint32_t fhCount = filterH[curPy];
            const uint32_t fwCount = t.combinedFw;
            const uint32_t tapsP = fhCount * fwCount;
            const uint32_t localKTotal = curEmpty ? C0 : c1Total * tapsP * C0;
            const uint32_t kSteps = (localKTotal + t.kTile - 1) / t.kTile;
            const int64_t wpPhaseBase = static_cast<int64_t>(wpPhaseOffset[curPy]);
            const auto b1Phase = b1Base[b1PhaseOff[curPy]];
            const bool needWp = !wpLoaded[curPy];

            if (needWp) {
                const uint16_t k0Actual = static_cast<uint16_t>(
                    localKTotal < weightBurst ? localKTotal : weightBurst);
                const uint16_t k0Blocks = k0Actual / C0;
                DataCopy(b1Phase[0], wp[wpPhaseBase * kFractalElems],
                    {1, static_cast<uint16_t>(k0Blocks * n1PerTile * 16), 0, 0});
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            } else if (hasNext) {
                uint32_t nxtTk, nxtRTiles, nxtTpb;
                GetMyTask(plan, li + 1, nxtPy, nxtTk, nxtRTiles, nxtTpb);
                nxtBatch = batchBegin + nxtTk / nxtTpb;
                TaskRows(nxtPy, (nxtTk % nxtTpb) % nxtRTiles, rowBegin,
                    rowLimit < phaseH[nxtPy] ? rowLimit : phaseH[nxtPy], nxtQhStart, nxtRows);
                nxtMActual = nxtRows * pW;
                nxtMExt = static_cast<uint16_t>((nxtMActual + 15) / 16 * 16);
                const uint32_t nSlot = aSlot ^ 1;
                const auto nEv = static_cast<TEventID>(EVENT_ID4 + nSlot);
                if (li + 1 >= 2) WaitFlag<HardEvent::MTE1_MTE2>(nEv);
                LoadCombineA1(a1Base[nSlot * a1SlotElems], nxtBatch, nxtPy, nxtQhStart, nxtMExt,
                    c1Total, plane, nxtL1H, nxtPadT, nxtPadB, nxtEmpty);
                SetFlag<HardEvent::MTE2_MTE1>(nEv);
                nextPrefetched = true;
            }

            WaitFlag<HardEvent::MTE2_MTE1>(aEv);
            LoadData3DParamsV2<T> load3d;
            load3d.padList[0] = padL;
            load3d.padList[1] = padR;
            load3d.padList[2] = curPadT;
            load3d.padList[3] = curPadB;
            load3d.l1H = curL1H;
            load3d.l1W = l1W;
            load3d.channelSize = static_cast<uint16_t>(curEmpty ? C0 : c1Total * C0);
            load3d.mExtension = curMExt;
            load3d.mStartPt = 0;
            load3d.strideW = 1;
            load3d.strideH = 1;
            load3d.filterW = static_cast<uint8_t>(fwCount);
            load3d.filterH = static_cast<uint8_t>(fhCount);
            load3d.dilationFilterW = static_cast<uint8_t>(d);
            load3d.dilationFilterH = static_cast<uint8_t>(d);
            load3d.padValue = static_cast<T>(0);

            const auto a1Cur = a1Base[aSlot * a1SlotElems];
            for (uint32_t kStep = 0, kLocal = 0; kLocal < localKTotal; kLocal += t.kTile, ++kStep) {
                const uint16_t kActual = static_cast<uint16_t>(
                    localKTotal - kLocal < t.kTile ? localKTotal - kLocal : t.kTile);
                const uint16_t kBlocks = kActual / C0;
                if (needWp) {
                    const bool firstInBurst = (kStep & 1) == 0;
                    if (firstInBurst && kStep + 2 < kSteps) {
                        const uint32_t nextK = kLocal + weightBurst;
                        const uint16_t nextActual = static_cast<uint16_t>(
                            localKTotal - nextK < weightBurst ? localKTotal - nextK : weightBurst);
                        const uint16_t nextBlocks = nextActual / C0;
                        const int64_t nextWpOff = (wpPhaseBase + static_cast<int64_t>(nextK / C0) * n1PerTile) * kFractalElems;
                        DataCopy(b1Phase[nextK * nActual], wp[nextWpOff],
                            {1, static_cast<uint16_t>(nextBlocks * n1PerTile * 16), 0, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<TEventID>(EVENT_ID2 + (((kStep / 2) + 1) & 1)));
                    } else if (kStep + 1 == kSteps && hasNext && !nextPrefetched) {
                        uint32_t nxtTk, nxtRTiles, nxtTpb;
                        GetMyTask(plan, li + 1, nxtPy, nxtTk, nxtRTiles, nxtTpb);
                        nxtBatch = batchBegin + nxtTk / nxtTpb;
                        TaskRows(nxtPy, (nxtTk % nxtTpb) % nxtRTiles, rowBegin,
                            rowLimit < phaseH[nxtPy] ? rowLimit : phaseH[nxtPy], nxtQhStart, nxtRows);
                        nxtMActual = nxtRows * pW;
                        nxtMExt = static_cast<uint16_t>((nxtMActual + 15) / 16 * 16);
                        const uint32_t nSlot = aSlot ^ 1;
                        const auto nEv = static_cast<TEventID>(EVENT_ID4 + nSlot);
                        if (li + 1 >= 2) WaitFlag<HardEvent::MTE1_MTE2>(nEv);
                        LoadCombineA1(a1Base[nSlot * a1SlotElems], nxtBatch, nxtPy, nxtQhStart, nxtMExt,
                            c1Total, plane, nxtL1H, nxtPadT, nxtPadB, nxtEmpty);
                        SetFlag<HardEvent::MTE2_MTE1>(nEv);
                        nextPrefetched = true;
                    }
                    if (firstInBurst) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<TEventID>(EVENT_ID2 + ((kStep / 2) & 1)));
                    }
                }

                auto a2 = qa2.template AllocTensor<T>();
                auto b2 = qb2.template AllocTensor<T>();
                load3d.kExtension = kActual;
                load3d.kStartPt = static_cast<uint16_t>(kLocal);
                if (kStep) LoadData<T, kReuseLoad3dParams>(a2, a1Cur, load3d);
                else LoadData(a2, a1Cur, load3d);
                LoadData2DParams load2d{};
                load2d.srcStride = 1;
                load2d.repeatTimes = static_cast<uint8_t>(kBlocks * n1PerTile);
                LoadData(b2, b1Phase[kLocal * nActual], load2d);
                qa2.EnQue(a2);
                qb2.EnQue(b2);
                a2 = qa2.template DeQue<T>();
                b2 = qb2.template DeQue<T>();
                if ((nActual == 16 || curMExt == 16) && kStep) PipeBarrier<PIPE_M>();
                MmadParams mma{};
                mma.m = curMExt;
                mma.n = nActual;
                mma.k = kActual;
                mma.unitFlag = (kStep + 1 == kSteps) ? 3 : 2;
                if (kStep == 0 && t.hasBias) {
                    mma.cmatrixInitVal = false;
                    mma.cmatrixSource = true;
                    Mmad(accumulator, a2, b2, btTensor, mma);
                } else {
                    mma.cmatrixInitVal = (kStep == 0);
                    mma.cmatrixSource = false;
                    Mmad(accumulator, a2, b2, mma);
                }
                qa2.FreeTensor(a2);
                qb2.FreeTensor(b2);
            }
            if (!curEmpty) wpLoaded[curPy] = true;
            SetFlag<HardEvent::MTE1_MTE2>(aEv);

            const uint32_t pipeSlot = globalIter & 1;
            if (globalIter >= 2) {
                CrossCoreWaitFlag<2>(2 + pipeSlot);
            }
            ++globalIter;
            const int64_t slotGmBase = static_cast<int64_t>(aicIdx * 2 + pipeSlot) * slotStride;
            constexpr QuantMode_t qmode = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
            const FixpipeParamsV220 fix{
                nActual, static_cast<uint16_t>(curMActual), curMExt,
                static_cast<uint32_t>(nActual), false,
                qmode, 0, 1, 0, 0, 3};
            Fixpipe<T, float, CFG_ROW_MAJOR>(ypSlots[slotGmBase], accumulator, fix);
            SetFlag<HardEvent::FIX_M>(fixId);
            CrossCoreSetFlag<2, PIPE_FIX>(pipeSlot);

            if (hasNext) {
                curPy = nxtPy;
                curBatch = nxtBatch;
                curQhStart = nxtQhStart;
                curRows = nxtRows;
                curMActual = nxtMActual;
                curMExt = nxtMExt;
                curL1H = nxtL1H;
                curPadT = nxtPadT;
                curPadB = nxtPadB;
                curEmpty = nxtEmpty;
            }
        }
        if (plan.myTotal >= 1) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        if (plan.myTotal >= 2) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR workspace, const ConvTranspose2DPlan& td) {
        this->Bind(workspace, td);
        const uint32_t s = static_cast<uint32_t>(t.stride);
        const uint32_t d = static_cast<uint32_t>(t.dilation);
        uint32_t maxFilterSpanH = 0;
        for (uint32_t py = 0; py < s; ++py) {
            const uint32_t span = (filterH[py] - 1) * d;
            if (span > maxFilterSpanH) maxFilterSpanH = span;
        }
        for (uint32_t px = 0; px < (CombineColumns ? 1u : s); ++px) {
            const int32_t iwFirst = CombineColumns && dxMin[1] < dxMin[0] ? dxMin[1] : dxMin[px];
            const uint32_t fw = CombineColumns ? t.combinedFw : filterW[px];
            const int32_t iwLast = static_cast<int32_t>(phaseW[px] - 1) + iwFirst + static_cast<int32_t>((fw - 1) * d);
            const int32_t colStart = iwFirst > 0 ? iwFirst : 0;
            const int32_t colEnd = iwLast + 1 < t.width ? iwLast + 1 : static_cast<int32_t>(t.width);
            inColStart[px] = static_cast<uint32_t>(colStart);
            l1WPhase[px] = static_cast<uint32_t>(colEnd - colStart);
            padLeftPhase[px] = static_cast<uint8_t>(colStart - iwFirst);
            padRightPhase[px] = static_cast<uint8_t>((iwLast + 1) - colEnd);
        }

        const uint32_t minPhaseW = (s == 2 && phaseW[1] > 0 && phaseW[1] < phaseW[0]) ? phaseW[1] : phaseW[0];
        const uint32_t maxOutRows = (t.mTile - 1) / minPhaseW + 1;
        const uint32_t maxL1H = maxOutRows + maxFilterSpanH < static_cast<uint32_t>(t.height)
            ? maxOutRows + maxFilterSpanH : static_cast<uint32_t>(t.height);
        const uint32_t a1SlotBytes = t.c1Chunk * maxL1H * static_cast<uint32_t>(t.width) * 32;
        const uint32_t cubeN = t.nTile * (CombineColumns ? 2 : 1);
        const uint32_t b1SlotBytes = t.kTile * cubeN * sizeof(T);
        const uint32_t a2SlotBytes = t.mTile * t.kTile * sizeof(T);
        const uint32_t b2SlotBytes = t.kTile * cubeN * sizeof(T);
        const uint32_t biasBytes = t.hasBias ? (static_cast<uint32_t>(t.outChannels) * 4 + 63) / 64 * 64 : 0;
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        const uint32_t wpElems0 = CombineColumns ? c1Total * filterH[0] * t.combinedFw * C0 * cubeN : 0;
        const uint32_t wpElems1 = (CombineColumns && s > 1) ? c1Total * filterH[1] * t.combinedFw * C0 * cubeN : 0;
        const uint32_t totalWpBytes = (wpElems0 + wpElems1) * sizeof(T);
        cacheWp = CombineColumns && !RowBand && nTiles == 1 && c1Total == t.c1Chunk &&
            (2 * a1SlotBytes + totalWpBytes + biasBytes <= 504 * 1024);
        wpLoaded[0] = wpLoaded[1] = false;
        b1PhaseOff[0] = 0;
        b1PhaseOff[1] = wpElems0;
        a1SlotElems = a1SlotBytes / sizeof(T);
        if (cacheWp) {
            pipe.InitBuffer(a1Buf, 2 * a1SlotBytes);
            pipe.InitBuffer(b1Buf, totalWpBytes);
        } else {
            pipe.InitBuffer(qa1, RowBand ? 1 : 2, a1SlotBytes);
            pipe.InitBuffer(qb1, 2, b1SlotBytes);
        }
        pipe.InitBuffer(qa2, 2, a2SlotBytes);
        pipe.InitBuffer(qb2, 2, b2SlotBytes);
        pipe.InitBuffer(cBuf, 2 * t.mTile * cubeN * sizeof(float));

        allBiasInBT = t.outChannels <= 256;
        loadedBiasCo = -1;
        if (t.hasBias) {
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, biasBytes);
            pipe.InitBuffer(biasBT, 1024);
            DataCopy(biasL1.Get<float>(), bias, {1, static_cast<uint16_t>((t.outChannels * 4 + 31) / 32), 0, 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            if (allBiasInBT) {
                const DataCopyParams copy{1, static_cast<uint16_t>(t.outChannels / 16), 0, 0};
                DataCopy(biasBT.Get<float>(), biasL1.Get<float>(), copy);
                if constexpr (CombineColumns) DataCopy(biasBT.Get<float>()[t.nTile], biasL1.Get<float>(), copy);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
            }
        }
        if constexpr (sizeof(T) == 4) SetHF32Mode(false);

        const uint32_t aicIdx = GetBlockIdx();
        uint32_t globalIter = 0;
        uint32_t l0cIter = 0;
        for (uint32_t c = 0; c < t.numChunks; ++c) {
            CrossCoreWaitFlag<2>(9);
            if constexpr (RowBand) {
                ComputeBands(c, aicIdx, globalIter, l0cIter);
            } else if constexpr (CombineColumns) {
                if (cacheWp) ComputeChunkCombineCached(c, aicIdx, globalIter, l0cIter);
                else ComputeChunk(c, aicIdx, globalIter, l0cIter);
            } else {
                ComputeChunk(c, aicIdx, globalIter, l0cIter);
            }
        }

        if (t.hasBias && !allBiasInBT && loadedBiasCo >= 0) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        }
        if (l0cIter > 0) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (l0cIter > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    }
};

template<typename T, bool BalancedRows, bool CombineColumns = false, bool RowBand = false>
__aicore__ inline void RunPhaseKernel(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                      GM_ADDR workspace, const ConvTranspose2DPlan& t) {
    if ASCEND_IS_AIV {
        HybridPhaseVector<T, BalancedRows, CombineColumns, RowBand> op;
        op.Run(x, w, y, workspace, t);
    } else {
        HybridPhaseCube<T, BalancedRows, CombineColumns, RowBand> op;
        op.Run(b, workspace, t);
    }
}

#endif  // CANNJUDGE_PRIVATE_E4F1AEF9BC0D7E944C6F_H
#ifndef CANNJUDGE_PRIVATE_53DB1045E48378CCDA9A_H
#define CANNJUDGE_PRIVATE_53DB1045E48378CCDA9A_H

// 3-pass Split-FP16 (hi*hi + hi*lo + lo*hi) Full-Input Cube + Vector path for FP32 stride-2 3x3.
// Stores x = x_hi + x_lo and w = w_hi + w_lo as two half tensors (exact same workspace bytes as FP32).
// Cube executes half MMAD (16x16x16, 4x FP32 rate) in 3 passes -> 0.75x Cube cycles with ~1e-6 FP32 precision.
class FullInputSplitFp16Workspace : public HybridPhaseWorkspace<float, false, false> {
protected:
    static constexpr uint32_t C0H = 16;
    static constexpr uint32_t kFractalElemsH = 16 * C0H;  // 256 halfs = 512 B
    GlobalTensor<half> xpHi, xpLo, wpHi, wpLo;
    uint32_t wpPhaseOffsetH[4];

    struct WideBandTask {uint32_t py, batch, nIdx, row, rows;};

    __aicore__ inline uint32_t WideBandTaskCount(uint32_t core) const {
        const uint32_t e = t.batches * nTiles * t.tiles - t.cubeCores;
        return core < 3 * e && core >= e ? 3 : 2;
    }

    __aicore__ inline WideBandTask DescribeWideBand(uint32_t core, uint32_t j) const {
        const uint32_t h = t.batches * nTiles * t.tiles;
        const uint32_t e = h - t.cubeCores;
        const uint32_t shortBands = t.tiles - t.height % t.tiles;
        const uint32_t shortTasks = t.batches * nTiles * shortBands;
        const uint32_t rowBase = t.height / t.tiles;
        uint32_t py = pyOrder[0], rank;
        if (core < e) rank = 2 * core + j;
        else if (j == 0) rank = core + e;
        else {
            py = pyOrder[1];
            rank = core < 3 * e ? 2 * (core - e) + j - 1 : core + e;
        }
        const bool lng = rank >= shortTasks;
        const uint32_t idx = lng ? rank - shortTasks : rank;
        const uint32_t items = lng ? t.tiles - shortBands : shortBands;
        // Consecutive jobs of the same weight class visit the two Co
        // tiles of one X strip before changing the spatial strip.
        const uint32_t batch = idx / (nTiles * items);
        const uint32_t within = (idx / nTiles) % items;
        const uint32_t row = lng ? shortBands * rowBase + within * (rowBase + 1) : within * rowBase;
        return {py, batch, idx % nTiles, row, rowBase + lng};
    }


    template<bool Shared = false>
    __aicore__ inline void BindSplit(GM_ADDR workspace, const ConvTranspose2DPlan& td) {
        this->Bind(workspace, td);
        auto hptr = reinterpret_cast<__gm__ half*>(GetUserWorkspace(workspace));
        const int64_t xElems = ((t.batches * t.inChannels * t.height * t.width + 255) / 256) * 256;
        const int64_t wElems = ((t.inChannels * t.outChannels * t.kh * (Shared ? 6 : t.kw) + 255) / 256) * 256;
        xpHi.SetGlobalBuffer(hptr);
        xpLo.SetGlobalBuffer(hptr + xElems);
        wpHi.SetGlobalBuffer(hptr + 2 * xElems);
        wpLo.SetGlobalBuffer(hptr + 2 * xElems + wElems);

        if constexpr (Shared) {
            ypSlots.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hptr + 2 * (xElems + wElems)));
            wpPhaseOffsetH[0] = 0;
            wpPhaseOffsetH[1] = (t.inChannels / C0H) * filterH[0] * 6 * (t.outChannels / 16);
            return;
        }
        const uint32_t c1H = static_cast<uint32_t>(t.inChannels) / C0H;
        const uint32_t n1Total = static_cast<uint32_t>(t.outChannels) / 16;
        uint32_t wpOff = 0;
        for (uint32_t py = 0; py < 2; ++py) {
            for (uint32_t px = 0; px < 2; ++px) {
                const uint32_t p = py * 2 + px;
                wpPhaseOffsetH[p] = wpOff;
                wpOff += c1H * filterH[py] * filterW[px] * n1Total;
            }
        }
    }
};

class FullInputSplitFp16Vector : private FullInputSplitFp16Workspace {
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    GlobalTensor<float> x, w, y;

    __aicore__ inline void SplitFloatToHalf(const LocalTensor<half>& hi,
                                            const LocalTensor<half>& lo,
                                            const LocalTensor<float>& src,
                                            const LocalTensor<float>& tmp,
                                            uint32_t count) {
        Cast(hi, src, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Axpy<float, half>(src, hi, half(-1.0f), count);
        PipeBarrier<PIPE_V>();
        Cast(lo, src, RoundMode::CAST_RINT, count);
    }

    template<bool Shared = false>
    __aicore__ inline void PackWeightsSplit(uint32_t workerId, uint32_t workerNum) {
        const uint32_t taps = static_cast<uint32_t>(t.kh * t.kw);
        const uint32_t c1H = static_cast<uint32_t>(t.inChannels) / C0H;
        const uint32_t n1PerTile = static_cast<uint32_t>(t.nTile) / 16;
        uint32_t n1Pack = n1PerTile;
        while (n1Pack > 1 && (n1Pack * taps > 20 || n1PerTile % n1Pack != 0)) --n1Pack;
        const uint32_t groupsPerTile = n1PerTile / n1Pack;
        const uint32_t totalGroups = nTiles * groupsPerTile;
        const uint32_t totalBlocks = c1H * totalGroups;
        if (workerId >= totalBlocks) return;

        const uint32_t rawWidth = n1Pack * 16 * taps;  // e.g. 2*16*9 = 288
        const uint32_t rawElems = C0H * rawWidth;      // 4608 floats = 18 KB
        const uint32_t fracCount = n1Pack * (Shared ? 6 * t.kh : taps);
        const uint32_t packElems = fracCount * kFractalElemsH;  // 4608 halfs = 9 KB

        const uint32_t rawBytes = rawElems * sizeof(float);
        const uint32_t halfBytes = rawElems * sizeof(half);
        const uint32_t packBytes = packElems * sizeof(half);
        uint32_t off = 0;
        LocalTensor<float> rawBuf[2] = {
            ub.GetWithOffset<float>(rawElems, off),
            ub.GetWithOffset<float>(rawElems, off + rawBytes)
        };
        off += 2 * rawBytes;
        auto tmpF32 = ub.GetWithOffset<float>(rawElems, off); off += rawBytes;
        auto rawHi = ub.GetWithOffset<half>(rawElems, off); off += halfBytes;
        auto rawLo = ub.GetWithOffset<half>(rawElems, off); off += halfBytes;
        constexpr uint32_t pad = Shared ? C0H : 0;
        auto transHi = ub.GetWithOffset<half>(rawElems + pad, off); off += halfBytes + 2 * pad;
        auto transLo = ub.GetWithOffset<half>(rawElems + pad, off); off += halfBytes + 2 * pad;
        if constexpr (Shared) {
            Duplicate(transHi[rawElems], static_cast<half>(0.0f), C0H);
            Duplicate(transLo[rawElems], static_cast<half>(0.0f), C0H);
        }
        LocalTensor<half> packHi[2] = {
            ub.GetWithOffset<half>(packElems, off),
            ub.GetWithOffset<half>(packElems, off + (Shared ? 0 : 2 * packBytes))
        };
        LocalTensor<half> packLo[2] = {
            ub.GetWithOffset<half>(packElems, off + packBytes),
            ub.GetWithOffset<half>(packElems, off + (Shared ? 1 : 3) * packBytes)
        };
        off += (Shared ? 2 : 4) * packBytes;
        auto series = ub.GetWithOffset<int32_t>(fracCount * 16, off);
        auto lanes = ub.GetWithOffset<int32_t>(16, off + ((fracCount * 16 * 4 + 31) / 32) * 32);
        auto offsets = series.ReinterpretCast<uint32_t>();

        CreateVecIndex(lanes, int32_t{0}, 16);
        PipeBarrier<PIPE_V>();
        Muls(lanes, lanes, static_cast<int32_t>(taps * 32), 16);
        PipeBarrier<PIPE_V>();

        uint32_t phasePackStart[4] = {0, 0, 0, 0};
        uint32_t phaseTaps[4] = {0, 0, 0, 0};
        uint32_t fracIdx = 0;
        if constexpr (Shared) {
            for (uint32_t py = 0; py < 2; ++py) {
                phasePackStart[py] = fracIdx;
                phaseTaps[py] = filterH[py] * 6;
                for (uint32_t fh = 0; fh < filterH[py]; ++fh) {
                    const uint32_t kh = khLast[py] - fh * 2;
                    for (uint32_t fw = 0; fw < 3; ++fw) {
                        for (uint32_t px = 0; px < 2; ++px) {
                            for (uint32_t ng = 0; ng < n1Pack; ++ng) {
                                if (px && !fw) Duplicate(series[fracIdx * 16], static_cast<int32_t>(rawWidth * 32), 16);
                                else {
                                    const uint32_t kw = kwLast[px] - 2 * (fw - px);
                                    Adds(series[fracIdx * 16], lanes,
                                         static_cast<int32_t>((ng * 16 * taps + kh * t.kw + kw) * 32), 16);
                                }
                                ++fracIdx;
                            }
                        }
                    }
                }
            }
        } else {
            for (uint32_t p = 0; p < 4; ++p) {
                const uint32_t py = p >> 1;
                const uint32_t px = p & 1;
                const uint32_t fhCnt = filterH[py];
                const uint32_t fwCnt = filterW[px];
                phasePackStart[p] = fracIdx;
                phaseTaps[p] = fhCnt * fwCnt;
                for (uint32_t fh = 0; fh < fhCnt; ++fh) {
                    const uint32_t kh = khLast[py] - fh * 2;
                    for (uint32_t fw = 0; fw < fwCnt; ++fw) {
                        const uint32_t kw = kwLast[px] - fw * 2;
                        for (uint32_t ng = 0; ng < n1Pack; ++ng) {
                            const int32_t delta = static_cast<int32_t>((ng * 16 * taps + kh * t.kw + kw) * 32);
                            Adds(series[fracIdx * 16], lanes, delta, 16);
                            ++fracIdx;
                        }
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();

        const uint16_t blkLen = static_cast<uint16_t>((rawWidth * sizeof(float)) / 32);
        const uint16_t srcGap = static_cast<uint16_t>(((t.outChannels - n1Pack * 16) * taps * sizeof(float)) / 32);
        const DataCopyParams loadParams{static_cast<uint16_t>(C0H), blkLen, srcGap, 0};
        const uint16_t dstFracGap = static_cast<uint16_t>((n1PerTile - n1Pack) * 16);
        const uint8_t transReps = static_cast<uint8_t>(rawWidth / 16);
        const uint64_t rowBytesH = static_cast<uint64_t>(rawWidth) * sizeof(half);
        uint64_t srcHi[16], srcLo[16], dstHi[16], dstLo[16];
        const uint64_t rHiBase = reinterpret_cast<uint64_t>(rawHi.GetPhyAddr());
        const uint64_t rLoBase = reinterpret_cast<uint64_t>(rawLo.GetPhyAddr());
        const uint64_t tHiBase = reinterpret_cast<uint64_t>(transHi.GetPhyAddr());
        const uint64_t tLoBase = reinterpret_cast<uint64_t>(transLo.GetPhyAddr());
        for (uint32_t j = 0; j < 16; ++j) {
            srcHi[j] = rHiBase + j * rowBytesH;
            srcLo[j] = rLoBase + j * rowBytesH;
            dstHi[j] = tHiBase + j * 32;
            dstLo[j] = tLoBase + j * 32;
        }

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        uint32_t iter = 0;
        for (uint32_t block = workerId; block < totalBlocks; block += workerNum, ++iter) {
            const uint32_t slot = iter & 1;
            const TEventID ev = static_cast<TEventID>(slot);
            const uint32_t channelBlock = block / totalGroups;
            const uint32_t grp = block % totalGroups;
            const uint32_t nTileIdx = grp / groupsPerTile;
            const uint32_t localN1 = (grp % groupsPerTile) * n1Pack;
            const uint32_t co = nTileIdx * t.nTile + localN1 * 16;
            const uint32_t ci = channelBlock * C0H;

            WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopy(rawBuf[slot], w[(static_cast<int64_t>(ci) * t.outChannels + co) * taps], loadParams);
            SetFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE2_V>(ev);

            SplitFloatToHalf(rawHi, rawLo, rawBuf[slot], tmpF32, rawElems);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();

            TransDataTo5HD<half>(dstHi, srcHi, {false, false, transReps, 16, 1});
            TransDataTo5HD<half>(dstLo, srcLo, {false, false, transReps, 16, 1});
            PipeBarrier<PIPE_V>();

            const TEventID packEvent = Shared ? EVENT_ID0 : ev;
            WaitFlag<HardEvent::MTE3_V>(packEvent);
            Gatherb(packHi[slot].ReinterpretCast<uint16_t>(), transHi.ReinterpretCast<uint16_t>(),
                    offsets, static_cast<uint8_t>(2 * fracIdx), {1, 8});
            Gatherb(packLo[slot].ReinterpretCast<uint16_t>(), transLo.ReinterpretCast<uint16_t>(),
                    offsets, static_cast<uint8_t>(2 * fracIdx), {1, 8});
            SetFlag<HardEvent::V_MTE3>(packEvent);
            WaitFlag<HardEvent::V_MTE3>(packEvent);

            for (uint32_t p = 0; p < (Shared ? 2 : 4); ++p) {
                const uint32_t tapsP = phaseTaps[p];
                const int64_t dstFrac = static_cast<int64_t>(wpPhaseOffsetH[p]) +
                                        static_cast<int64_t>(nTileIdx) * c1H * tapsP * n1PerTile +
                                        static_cast<int64_t>(channelBlock * tapsP) * n1PerTile + localN1;
                const uint32_t srcOff = phasePackStart[p] * kFractalElemsH;
                if (dstFracGap == 0) {
                    DataCopy(wpHi[dstFrac * kFractalElemsH], packHi[slot][srcOff], tapsP * n1Pack * kFractalElemsH);
                    DataCopy(wpLo[dstFrac * kFractalElemsH], packLo[slot][srcOff], tapsP * n1Pack * kFractalElemsH);
                } else {
                    const DataCopyParams cp{static_cast<uint16_t>(tapsP), static_cast<uint16_t>(n1Pack * 16), 0, dstFracGap};
                    DataCopy(wpHi[dstFrac * kFractalElemsH], packHi[slot][srcOff], cp);
                    DataCopy(wpLo[dstFrac * kFractalElemsH], packLo[slot][srcOff], cp);
                }
            }
            SetFlag<HardEvent::MTE3_V>(packEvent);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void IssueChunkLoad(const LocalTensor<float>& dst, int64_t tsk,
                                          uint32_t batchBegin, uint32_t c1H, uint32_t kPosTile,
                                          uint32_t posTiles, uint32_t plane) {
        const uint32_t bc = static_cast<uint32_t>(tsk / posTiles);
        const uint32_t batch = batchBegin + bc / c1H;
        const uint32_t channelBlock = bc % c1H;
        const uint32_t posStart = static_cast<uint32_t>(tsk % posTiles) * kPosTile;
        const uint32_t len = plane - posStart < kPosTile ? plane - posStart : kPosTile;
        const uint16_t bankPad = (len % 128 == 0) ? 16 : 0;
        const int64_t gmBase = (static_cast<int64_t>(batch) * t.inChannels + channelBlock * C0H) * plane + posStart;
        if (!bankPad && len == plane && posStart == 0) {
            DataCopy(dst, x[gmBase], C0H * len);
        } else {
            DataCopy(dst, x[gmBase],
                     {static_cast<uint16_t>(C0H), static_cast<uint16_t>(len / 8),
                      static_cast<uint16_t>((plane - len) / 8), static_cast<uint16_t>(bankPad / 8)});
        }
    }

    template<uint32_t Slot>
    __aicore__ inline void RunChunkPackStep(LocalTensor<float>* rawBuf, const LocalTensor<float>& tmpF32,
                                            const LocalTensor<half>& rawHalf, LocalTensor<half>* packBuf,
                                            int64_t tsk, int64_t totalTasks, uint32_t workerNum,
                                            uint32_t batchBegin, uint32_t c1H, uint32_t kPosTile,
                                            uint32_t posTiles, uint32_t plane) {
        constexpr TEventID ev = Slot ? EVENT_ID1 : EVENT_ID0;
        constexpr TEventID nev = Slot ? EVENT_ID0 : EVENT_ID1;
        const uint32_t bc = static_cast<uint32_t>(tsk / posTiles);
        const uint32_t batch = batchBegin + bc / c1H;
        const uint32_t channelBlock = bc % c1H;
        const uint32_t posStart = static_cast<uint32_t>(tsk % posTiles) * kPosTile;
        const uint32_t len = plane - posStart < kPosTile ? plane - posStart : kPosTile;
        const uint32_t bankPad = (len % 128 == 0) ? 16 : 0;
        const uint32_t rawPitch = len + bankPad;
        const uint32_t rawCount = C0H * rawPitch;
        const uint32_t count = C0H * len;

        const int64_t nextTsk = tsk + workerNum;
        if (nextTsk < totalTasks) {
            WaitFlag<HardEvent::V_MTE2>(nev);
            IssueChunkLoad(rawBuf[Slot ^ 1], nextTsk, batchBegin, c1H, kPosTile, posTiles, plane);
            SetFlag<HardEvent::MTE2_V>(nev);
        }

        uint64_t sHalf[16], dHi[16], dLo[16];
        const uint64_t rHalfBase = reinterpret_cast<uint64_t>(rawHalf.GetPhyAddr());
        const uint64_t pHiBase = reinterpret_cast<uint64_t>(packBuf[0].GetPhyAddr());
        const uint64_t pLoBase = reinterpret_cast<uint64_t>(packBuf[1].GetPhyAddr());
        const uint64_t rowBytes = static_cast<uint64_t>(rawPitch) * sizeof(half);
        for (uint32_t i = 0; i < 16; ++i) {
            sHalf[i] = rHalfBase + i * rowBytes;
            dHi[i] = pHiBase + i * 32;
            dLo[i] = pLoBase + i * 32;
        }
        const uint8_t reps = static_cast<uint8_t>(len / 16);
        const TransDataTo5HDParams transP{false, false, reps,
            static_cast<uint16_t>(reps == 1 ? 0 : 16), static_cast<uint16_t>(reps == 1 ? 0 : 1)};
        const int64_t dstOff = ((static_cast<int64_t>(batch) * c1H + channelBlock) * plane + posStart) * C0H;

        WaitFlag<HardEvent::MTE2_V>(ev);
        Cast(rawHalf, rawBuf[Slot], RoundMode::CAST_RINT, rawCount);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        TransDataTo5HD<half>(dHi, sHalf, transP);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(xpHi[dstOff], packBuf[0], count);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);

        Axpy<float, half>(rawBuf[Slot], rawHalf, half(-1.0f), rawCount);
        PipeBarrier<PIPE_V>();
        Cast(rawHalf, rawBuf[Slot], RoundMode::CAST_RINT, rawCount);
        SetFlag<HardEvent::V_MTE2>(ev);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        TransDataTo5HD<half>(dLo, sHalf, transP);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopy(xpLo[dstOff], packBuf[1], count);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }

    __aicore__ inline void PackInputBatchesSplit(uint32_t batchBegin, uint32_t batchCount,
                                                 uint32_t workerId, uint32_t workerNum) {
        const uint32_t plane = static_cast<uint32_t>(t.height * t.width);
        const uint32_t c1H = static_cast<uint32_t>(t.inChannels) / C0H;
        constexpr uint32_t kPosTile = 256;
        constexpr uint32_t kMaxRawPitch = 272;
        const uint32_t posTiles = (plane + kPosTile - 1) / kPosTile;
        const int64_t totalTasks = static_cast<int64_t>(batchCount) * c1H * posTiles;
        if (workerId >= totalTasks) return;

        constexpr uint32_t rawSlotElems = C0H * kMaxRawPitch;
        constexpr uint32_t packSlotElems = C0H * kPosTile;
        constexpr uint32_t rawF32Bytes = rawSlotElems * sizeof(float);
        constexpr uint32_t rawF16Bytes = rawSlotElems * sizeof(half);
        constexpr uint32_t packF16Bytes = packSlotElems * sizeof(half);
        LocalTensor<float> rawBuf[2] = {
            ub.GetWithOffset<float>(rawSlotElems, 0),
            ub.GetWithOffset<float>(rawSlotElems, rawF32Bytes)
        };
        auto tmpF32 = ub.GetWithOffset<float>(rawSlotElems, 2 * rawF32Bytes);
        auto rawHalf = ub.GetWithOffset<half>(rawSlotElems, 3 * rawF32Bytes);
        LocalTensor<half> packBuf[2] = {
            ub.GetWithOffset<half>(packSlotElems, 3 * rawF32Bytes + rawF16Bytes),
            ub.GetWithOffset<half>(packSlotElems, 3 * rawF32Bytes + rawF16Bytes + packF16Bytes)
        };
        Duplicate(rawBuf[0], 0.0f, rawSlotElems);
        Duplicate(rawBuf[1], 0.0f, rawSlotElems);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        IssueChunkLoad(rawBuf[0], workerId, batchBegin, c1H, kPosTile, posTiles, plane);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (int64_t task = workerId; task < totalTasks; ) {
            RunChunkPackStep<0>(rawBuf, tmpF32, rawHalf, packBuf,
                                task, totalTasks, workerNum, batchBegin, c1H, kPosTile, posTiles, plane);
            task += workerNum;
            if (task >= totalTasks) break;
            RunChunkPackStep<1>(rawBuf, tmpF32, rawHalf, packBuf,
                                task, totalTasks, workerNum, batchBegin, c1H, kPosTile, posTiles, plane);
            task += workerNum;
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackInputChunkSplit(uint32_t chunk, uint32_t workerId, uint32_t workerNum) {
        uint32_t batchBegin, batchEnd, rowBeginUnused, rowLimitUnused;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBeginUnused, rowLimitUnused);
        PackInputBatchesSplit(batchBegin, batchEnd - batchBegin, workerId, workerNum);
    }

    __aicore__ inline void StoreFullInput(uint32_t chunk, uint32_t aicIdx, uint32_t sub,
                                          uint32_t& iter, uint32_t total) {
        const uint32_t planCore = (chunk & 1) ? (t.cubeCores - 1 - aicIdx) : aicIdx;
        const auto plan = PlanChunkLpt(chunk, planCore);
        const uint32_t width = t.width, ow = t.ow, n = t.nTile;
        const uint32_t rows = t.rowTile, channels = n / 2;
        const uint32_t m = rows * width;
        const uint32_t phaseElems = m * channels;
        const uint32_t yPlane = t.oh * ow;
        const auto src0 = ub.GetWithOffset<float>(phaseElems, 0);
        const auto src1 = ub.GetWithOffset<float>(phaseElems, phaseElems * sizeof(float));
        const auto out = ub.GetWithOffset<float>(2 * phaseElems, 2 * phaseElems * sizeof(float));
        const DataCopyParams store{static_cast<uint16_t>(channels), static_cast<uint16_t>(ow / C0),
            static_cast<uint16_t>((2 * m - ow) / C0), static_cast<uint16_t>((yPlane - ow) / C0)};
        const uint8_t repeats = m / 8;
        const uint64_t rowBytes = 2 * m * sizeof(float);
        constexpr uint64_t colBytes = 16 * sizeof(float);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        for (uint32_t li = 0; li < plan.myTotal; ++li, ++iter) {
            uint32_t py, batch, nIdx;
            int32_t row;
            this->GetFullInputTask(plan, li, py, batch, nIdx, row);
            const uint32_t slot = iter & 1;
            const int64_t from = static_cast<int64_t>(aicIdx * 2 + slot) * slotStride + sub * phaseElems;
            CrossCoreWaitFlag<2>(slot);
            DataCopy(src0, ypSlots[from], phaseElems);
            DataCopy(src1, ypSlots[from + slotPhaseElems], phaseElems);
            if (iter + 2 < total) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            PhaseSync<HardEvent::MTE2_V>();

            const int64_t yOff = (static_cast<int64_t>(batch) * t.outChannels + nIdx * n + sub * channels) * yPlane +
                (2 * row + py) * ow;
            uint64_t src[16], dest[16];
            const uint64_t s0 = reinterpret_cast<uint64_t>(src0.GetPhyAddr());
            const uint64_t s1 = reinterpret_cast<uint64_t>(src1.GetPhyAddr());
            const uint64_t base = reinterpret_cast<uint64_t>(out.GetPhyAddr());
            for (uint32_t k = 0; k < 8; ++k) {
                src[2 * k] = s0 + k * colBytes;
                src[2 * k + 1] = s1 + k * colBytes;
                dest[2 * k] = base + k * rowBytes;
                dest[2 * k + 1] = base + k * rowBytes + 32;
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            for (uint32_t c = 0; c < channels / 16; ++c) {
                TransDataTo5HD<float>(dest, src, {false, false, repeats, 16 / C0, 8 * 16 / C0});
                for (uint32_t k = 0; k < 16; ++k) {
                    src[k] += 32;
                    dest[k] += C0 * rowBytes;
                }
                TransDataTo5HD<float>(dest, src, {false, false, repeats, 16 / C0, 8 * 16 / C0});
                for (uint32_t k = 0; k < 16; ++k) {
                    src[k] += m * colBytes - 32;
                    dest[k] += C0 * rowBytes;
                }
            }
            PhaseSync<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t j = 0; j < rows; ++j) {
                DataCopy(y[yOff + 2 * j * ow], out[j * ow], store);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            PhaseSync<HardEvent::V_MTE2>();
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }


    __aicore__ __attribute__((noinline)) void PackPaddedInputRows(uint32_t worker, uint32_t workers) {
        constexpr uint32_t pos = 256, elems = C0H * pos;
        constexpr uint32_t rawBytes = elems * sizeof(float), halfBytes = elems * sizeof(half);
        const uint32_t width = t.width, logicalWidth = t.balancedRowTiles[0];
        const uint32_t height = t.height, channels = t.inChannels, groups = channels / C0H;
        const uint32_t inPlane = height * logicalWidth, packedPlane = height * width;
        const uint32_t blockRows = pos / width, tiles = (height + blockRows - 1) / blockRows;
        const uint32_t actualBlock = (logicalWidth + 7) / 8 * 8;
        auto raw = ub.GetWithOffset<float>(elems, 0);
        auto tmp = ub.GetWithOffset<float>(elems, rawBytes);
        auto hi = ub.GetWithOffset<half>(elems, 2 * rawBytes);
        auto lo = ub.GetWithOffset<half>(elems, 2 * rawBytes + halfBytes);
        auto packedHi = ub.GetWithOffset<half>(elems, 2 * rawBytes + 2 * halfBytes);
        auto packedLo = ub.GetWithOffset<half>(elems, 2 * rawBytes + 3 * halfBytes);
        const auto hiAddr = reinterpret_cast<uint64_t>(hi.GetPhyAddr());
        const auto loAddr = reinterpret_cast<uint64_t>(lo.GetPhyAddr());
        const auto outHi = reinterpret_cast<uint64_t>(packedHi.GetPhyAddr());
        const auto outLo = reinterpret_cast<uint64_t>(packedLo.GetPhyAddr());
        const uint64_t jobs = t.batches * groups * tiles;
        for (uint64_t job = worker; job < jobs; job += workers) {
            const uint32_t batch = (job / tiles) / groups;
            const uint32_t group = (job / tiles) % groups;
            const uint32_t first = (job % tiles) * blockRows;
            const uint32_t rows = height - first < blockRows ? height - first : blockRows;
            const uint32_t sites = rows * width, count = C0H * sites;
            const int64_t from = (static_cast<int64_t>(batch) * channels + group * C0H) * inPlane +
                first * logicalWidth;
            Duplicate(raw, 0.0f, count);
            PhaseSync<HardEvent::V_MTE2>();
            const DataCopyExtParams load{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(logicalWidth * sizeof(float)), 0, (width - actualBlock) / 8, 0};
            const DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>(actualBlock - logicalWidth), 0};
            for (uint32_t ci = 0; ci < C0H; ++ci)
                DataCopyPad(raw[ci * sites], x[from + ci * inPlane], load, pad);
            PhaseSync<HardEvent::MTE2_V>();
            SplitFloatToHalf(hi, lo, raw, tmp, count);
            PipeBarrier<PIPE_V>();
            const uint8_t repeats = sites / C0H;
            const TransDataTo5HDParams params{false, false, repeats,
                static_cast<uint16_t>(repeats == 1 ? 0 : C0H), static_cast<uint16_t>(repeats != 1)};
            uint64_t srcHi[16], srcLo[16], dstHi[16], dstLo[16];
#pragma unroll
            for (uint32_t c = 0; c < C0H; ++c) {
                srcHi[c] = hiAddr + c * sites * sizeof(half);
                srcLo[c] = loAddr + c * sites * sizeof(half);
                dstHi[c] = outHi + c * 32;
                dstLo[c] = outLo + c * 32;
            }
            TransDataTo5HD<half>(dstHi, srcHi, params);
            TransDataTo5HD<half>(dstLo, srcLo, params);
            PhaseSync<HardEvent::V_MTE3>();
            const int64_t out = ((static_cast<int64_t>(batch) * groups + group) * packedPlane + first * width) * C0H;
            DataCopy(xpHi[out], packedHi, count);
            DataCopy(xpLo[out], packedLo, count);
            PhaseSync<HardEvent::MTE3_V>();
        }
    }

public:
    __aicore__ inline void StoreWideBands(uint32_t core, uint32_t sub) {
        const uint32_t n = t.nTile, ow = t.ow;
        const uint32_t outputWidth = t.balancedRowTiles[0] ? 2 * t.balancedRowTiles[0] : ow;
        const uint32_t plane = t.oh * outputWidth;
        const uint32_t total = WideBandTaskCount(core);
        for (uint32_t i = 0; i < total; ++i) {
            const auto band = DescribeWideBand(core, i);
            const uint32_t m = band.rows * t.width;
            const uint32_t ch = n / 2;
            const uint32_t cut = m * ch;
            auto src0 = ub.GetWithOffset<float>(cut, 0);
            auto src1 = ub.GetWithOffset<float>(cut, cut * sizeof(float));
            auto dest = ub.GetWithOffset<float>(2 * cut, 2 * cut * sizeof(float));
            const DataCopyParams store{static_cast<uint16_t>(ch), static_cast<uint16_t>(ow / C0),
                static_cast<uint16_t>((2 * m - ow) / C0), static_cast<uint16_t>((plane - ow) / C0)};
            const uint32_t slot = i & 1;
            const uint64_t pitch = 2 * m * sizeof(float);
            constexpr uint64_t fractalRowBytes = 16 * sizeof(float);
            CrossCoreWaitFlag<2>(slot);
            for (uint32_t c = 0; c < n / 2; c += ch) {
                const uint32_t subCo = sub * (n / 2) + c;
                const int64_t src = static_cast<int64_t>(2 * core + slot) * slotStride + m * subCo;
                DataCopy(src0, ypSlots[src], cut);
                DataCopy(src1, ypSlots[src + slotPhaseElems], cut);
                if (c + ch == n / 2 && i + 2 < total)
                    CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
                PhaseSync<HardEvent::MTE2_V>();
                const uint64_t aa = reinterpret_cast<uint64_t>(src0.GetPhyAddr());
                const uint64_t ab = reinterpret_cast<uint64_t>(src1.GetPhyAddr());
                const uint64_t oo = reinterpret_cast<uint64_t>(dest.GetPhyAddr());
                const uint8_t reps = m / 8;
                for (uint32_t g = 0; g < ch / 16; ++g) {
                    uint64_t a[16], b[16];
#pragma unroll
                    for (uint32_t k = 0; k < 8; ++k) {
                        a[2*k] = aa + (g * m + k) * fractalRowBytes;
                        a[2*k+1] = ab + (g * m + k) * fractalRowBytes;
                        b[2*k] = oo + (g * 16 + k) * pitch;
                        b[2*k+1] = oo + (g * 16 + k) * pitch + 32;
                    }
                    TransDataTo5HD<float>(b,a,{false,false,reps,2,16});
#pragma unroll
                    for (uint32_t k = 0; k < 16; ++k) {
                        a[k] += 32;
                        b[k] += 8 * pitch;
                    }
                    TransDataTo5HD<float>(b,a,{false,false,reps,2,16});
                }
                PhaseSync<HardEvent::V_MTE3>();
                const int64_t off = (static_cast<int64_t>(band.batch) * t.outChannels + band.nIdx * n + subCo) * plane
                    + (2 * band.row + band.py) * outputWidth;
                if (t.balancedRowTiles[0]) {
                    constexpr uint32_t lanes = 32 / sizeof(float);
                    const uint32_t rounded = (outputWidth + lanes - 1) / lanes * lanes;
                    const DataCopyExtParams tail{static_cast<uint16_t>(ch), outputWidth * 4,
                        (2 * m - rounded) / lanes, (plane - outputWidth) * 4, 0};
                    for (uint32_t r = 0; r < band.rows; ++r)
                        DataCopyPad(y[off + 2 * r * outputWidth], dest[r * ow], tail);
                } else {
                    for (uint32_t r = 0; r < band.rows; ++r)
                        DataCopy(y[off + 2 * r * ow], dest[r * ow], store);
                }
                PhaseSync<HardEvent::MTE3_V>();
                PhaseSync<HardEvent::V_MTE2>();
            }
        }
    }

public:
    __aicore__ inline void RunWideBands(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR wk,
                                   const ConvTranspose2DPlan& td) {
        BindSplit(wk,td);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
        // Pack buffers are freed before the AIV uses the complete paired
        // output slab: two NZ operands plus their interleaved NCHW strip.
        pipe.InitBuffer(ub,192 * 1024);
        const uint32_t id = GetBlockIdx(), workers = 2 * t.cubeCores;
        PackWeightsSplit(id,workers);
        if (t.balancedRowTiles[0]) PackPaddedInputRows(id,workers);
        else PackInputChunkSplit(0,id,workers);
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0>(8);
        CrossCoreSetFlag<2, PIPE_MTE3>(9);
        StoreWideBands(id / 2,id & 1);
    }

    // Both layouts use the generic 3D phase offsets. This particular path
    // needs its full 25-tap weight transpose in one AIV tile.
    template<bool Shared = false>
    __aicore__ inline void RunSmallPhase(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR workspace,
                                        const ConvTranspose2DPlan& td) {
        this->BindSplit<Shared>(workspace, td);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
        pipe.InitBuffer(ub, 184 * 1024);
        const uint32_t id = GetBlockIdx();
        const uint32_t workers = 2 * t.cubeCores;
        const uint32_t wTasks = (t.inChannels / C0H) * (t.outChannels / 16);
        const uint32_t wWorkers = wTasks < workers / 3 ? wTasks : workers / 3;
        if (id < wWorkers) PackWeightsSplit<Shared>(id, wWorkers);
        else PackInputBatchesSplit(0, t.batches, id - wWorkers, workers - wWorkers);
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0>(8);
        CrossCoreSetFlag<2, PIPE_MTE3>(9);
        uint32_t iter = 0;
        StoreFullInput(0, id >> 1, id & 1, iter, PlanChunkLpt(0, id >> 1).myTotal);
    }

    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR workspace,
                               const ConvTranspose2DPlan& td) {
        this->BindSplit(workspace, td);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
        pipe.InitBuffer(ub, kPhaseUbBytes);

        const uint32_t aivId = GetBlockIdx();
        const uint32_t aivNum = 2 * t.cubeCores;
        const uint32_t subIdx = aivId & 1;
        const uint32_t aicIdx = aivId >> 1;
        uint32_t totalMyTasks = 0;
        for (uint32_t c = 0; c < t.numChunks; ++c) {
            const uint32_t planCore = (c & 1) ? (t.cubeCores - 1 - aicIdx) : aicIdx;
            totalMyTasks += PlanChunkLpt(c, planCore).myTotal;
        }

        const bool asyncBatch0 = false;
        PackWeightsSplit(aivId, aivNum);
        if (asyncBatch0) {
            PackInputBatchesSplit(1, 1, aivId, aivNum);
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
            PackInputBatchesSplit(0, 1, aivId, aivNum);
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(10);
        } else {
            PackInputChunkSplit(0, aivId, aivNum);
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }

        uint32_t globalIter = 0;
        for (uint32_t c = 0; c < t.numChunks; ++c) {
            if (c + 1 < t.numChunks) {
                PackInputChunkSplit(c + 1, aivId, aivNum);
                CrossCoreSetFlag<0, PIPE_MTE3>(8);
                CrossCoreWaitFlag<0>(8);
                CrossCoreSetFlag<2, PIPE_MTE3>(9);
            }
            StoreFullInput(c, aicIdx, subIdx, globalIter, totalMyTasks);
        }
    }
};

class FullInputWideBandCube : private FullInputSplitFp16Workspace {
    static constexpr uint32_t kStep = 64;
    uint16_t taskM;
    bool cOccupied = false;
    static constexpr uint32_t kN = 128;
    static constexpr uint32_t kN1 = kN / 16;
    static constexpr uint32_t kBStepElems = kStep * kN;  // 16384 halfs = 32 KB
    static constexpr TEventID kInputEvent = EVENT_ID2;
    static constexpr TEventID kBiasEvent = EVENT_ID3;
    static constexpr TEventID kInputTailEvent = EVENT_ID4;

    TPipe pipe;
    TBuf<TPosition::A1> a1HiBuf, a1LoBuf;
    TBuf<TPosition::B1> b1Buf0, b1Buf1;
    TBuf<TPosition::A2> a2Buf0, a2Buf1;
    TBuf<TPosition::B2> b2Buf0, b2Buf1;
    TBuf<TPosition::CO1> cBuf0;
    TBuf<TPosition::C2> biasBT;

    template<bool Slot>
    __aicore__ inline void CopyWeightsT(int64_t from) {
        constexpr TEventID ev = Slot ? EVENT_ID1 : EVENT_ID0;
        const auto dst = (Slot ? b1Buf1 : b1Buf0).Get<half>();
        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        DataCopy(dst, wpHi[from], kBStepElems);
        DataCopy(dst[kBStepElems], wpLo[from], kBStepElems);
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    __aicore__ inline void CopyWeights(uint32_t seq, int64_t from) {
        if (seq & 1) CopyWeightsT<true>(from);
        else CopyWeightsT<false>(from);
    }

    __aicore__ inline void LoadInputPair(const LocalTensor<half>& a1Hi, const LocalTensor<half>& a1Lo,
                                         int64_t xpAt, uint16_t head, uint16_t tail,
                                         uint16_t liveBlocks, uint16_t gap, uint32_t plane) {
        WaitFlag<HardEvent::MTE1_MTE2>(kInputEvent);
        DataCopy(a1Hi, xpHi[xpAt], {head, liveBlocks, gap, 0});
        DataCopy(a1Lo, xpLo[xpAt], {head, liveBlocks, gap, 0});
        SetFlag<HardEvent::MTE2_MTE1>(kInputEvent);
        const int64_t tailSrc = xpAt + static_cast<int64_t>(head) * plane * C0H;
        const uint32_t tailDst = static_cast<uint32_t>(head) * liveBlocks * C0H;
        DataCopy(a1Hi[tailDst], xpHi[tailSrc], {tail, liveBlocks, gap, 0});
        DataCopy(a1Lo[tailDst], xpLo[tailSrc], {tail, liveBlocks, gap, 0});
        SetFlag<HardEvent::MTE2_MTE1>(kInputTailEvent);
    }

    template<bool First, bool Last>
    __aicore__ inline void IssueMmad(const LocalTensor<float>& acc,
                                     const LocalTensor<half>& a2,
                                     const LocalTensor<half>& b2,
                                     const LocalTensor<float>& bt,
                                     uint32_t nIdx) {
        MmadParams mm{};
        mm.m = taskM;
        mm.n = kN;
        mm.k = kStep;
        mm.unitFlag = Last ? 3 : 2;
        mm.cmatrixSource = First && t.hasBias;
        mm.cmatrixInitVal = First && !t.hasBias;
        if constexpr (First) {
            if (cOccupied) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            if (t.hasBias) Mmad(acc, a2, b2, bt[nIdx * kN], mm);
            else Mmad(acc, a2, b2, mm);
        } else {
            Mmad(acc, a2, b2, mm);
        }
    }

    template<bool WSlot, bool HiIs1, bool FirstLoad3D, bool FirstMmad, bool LastMmad>
    __aicore__ inline void SplitKStep(const LocalTensor<half>& a1Hi, const LocalTensor<half>& a1Lo,
                                      const LocalTensor<float>& acc, const LocalTensor<float>& bt,
                                      LoadData3DParamsV2<half>& load, const LoadData2DParams& ldB,
                                      uint32_t k, uint32_t nIdx, bool checkTail, uint32_t headK,
                                      bool doPrefetchW, int64_t nextWFrom,
                                      bool doPrefetchA, int64_t nextXpAt, uint16_t head, uint16_t tail,
                                      uint16_t nextLiveBlocks, uint16_t nextGap, uint32_t plane,
                                      bool& prefetchedNext) {
        constexpr TEventID wEv = WSlot ? EVENT_ID1 : EVENT_ID0;
        constexpr TEventID evHiB = HiIs1 ? EVENT_ID7 : EVENT_ID6;
        constexpr TEventID evLoB = HiIs1 ? EVENT_ID6 : EVENT_ID7;
        const auto b1 = (WSlot ? b1Buf1 : b1Buf0).Get<half>();
        const auto a2Hi = a2Buf0.Get<half>();
        const auto a2Lo = a2Buf1.Get<half>();
        const auto b2Hi = (HiIs1 ? b2Buf1 : b2Buf0).Get<half>();
        const auto b2Lo = (HiIs1 ? b2Buf0 : b2Buf1).Get<half>();

        if (doPrefetchW) CopyWeightsT<!WSlot>(nextWFrom);

        WaitFlag<HardEvent::MTE2_MTE1>(wEv);
        if (checkTail && k == headK) WaitFlag<HardEvent::MTE2_MTE1>(kInputTailEvent);

        // 1. Load A_hi(k) and B_hi(k) (overlaps with previous M3)
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(evHiB);
        load.kStartPt = k;
        if constexpr (FirstLoad3D) LoadData(a2Hi, a1Hi, load);
        else LoadData<half, kReuseLoad3dParams>(a2Hi, a1Hi, load);
        LoadData(b2Hi, b1, ldB);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_M>(evHiB);

        // 2. M1: A_hi * B_hi
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_M>(evHiB);
        IssueMmad<FirstMmad, false>(acc, a2Hi, b2Hi, bt, nIdx);

        // 3. Load B_lo(k) FIRST (overlaps with M1) -> immediately free b1 & unlock M2!
        WaitFlag<HardEvent::M_MTE1>(evLoB);
        LoadData(b2Lo, b1[kBStepElems], ldB);
        SetFlag<HardEvent::MTE1_M>(evLoB);
        SetFlag<HardEvent::MTE1_MTE2>(wEv);

        // 4. M2: A_hi * B_lo (reuses A_hi in L0A!)
        WaitFlag<HardEvent::MTE1_M>(evLoB);
        IssueMmad<false, false>(acc, a2Hi, b2Lo, bt, nIdx);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(evLoB);

        // 5. Load A_lo(k) (overlaps with M2!)
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        LoadData<half, kReuseLoad3dParams>(a2Lo, a1Lo, load);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);

        if constexpr (LastMmad) {
            if (doPrefetchA) {
                SetFlag<HardEvent::MTE1_MTE2>(kInputEvent);
                LoadInputPair(a1Hi, a1Lo, nextXpAt, head, tail, nextLiveBlocks, nextGap, plane);
                prefetchedNext = true;
            }
        }

        // 6. M3: A_lo * B_hi (reuses B_hi in L0B!)
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
        IssueMmad<false, LastMmad>(acc, a2Lo, b2Hi, bt, nIdx);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(evHiB);
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR wk, const ConvTranspose2DPlan& td);
};

__aicore__ inline void FullInputWideBandCube::Run(GM_ADDR bb, GM_ADDR wk, const ConvTranspose2DPlan& td) {
    BindSplit(wk,td);
    const uint32_t width = t.width, height = t.height, plane = height * width;
    const uint32_t channelBlock = t.inChannels / C0H;
    const uint32_t maxH = filterH[0] > filterH[1] ? filterH[0] : filterH[1];
    const uint32_t maxRows = t.rowTile + maxH - 1;
    const uint32_t aBytes = channelBlock * (maxRows < height ? maxRows : height) * width * 32;
    pipe.InitBuffer(a1HiBuf,aBytes);
    pipe.InitBuffer(a1LoBuf,aBytes);
    pipe.InitBuffer(b1Buf0,2 * kBStepElems * sizeof(half));
    pipe.InitBuffer(b1Buf1,2 * kBStepElems * sizeof(half));
    pipe.InitBuffer(a2Buf0,t.mTile * kStep * sizeof(half));
    pipe.InitBuffer(a2Buf1,t.mTile * kStep * sizeof(half));
    pipe.InitBuffer(b2Buf0,kStep * kN * sizeof(half));
    pipe.InitBuffer(b2Buf1,kStep * kN * sizeof(half));
    pipe.InitBuffer(cBuf0,t.mTile * kN * sizeof(float));
    const auto aHi = a1HiBuf.Get<half>();
    const auto aLo = a1LoBuf.Get<half>();
    const auto acc = cBuf0.Get<float>();
    LocalTensor<float> bt;
    if (t.hasBias) {
        GlobalTensor<float> bias;
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        pipe.InitBuffer(biasBT,1024);
        bt = biasBT.Get<float>();
        // Reuse the first B1 slot before the W pipeline starts.
        const auto tmp = b1Buf0.Get<float>();
        DataCopy(tmp,bias,t.outChannels);
        PhaseSync<HardEvent::MTE2_MTE1>(kBiasEvent);
        DataCopy(bt,tmp,{1,static_cast<uint16_t>(t.outChannels/16),0,0});
        PhaseSync<HardEvent::MTE1_M>(kBiasEvent);
    }
    SetFlag<HardEvent::MTE1_MTE2>(kInputEvent);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
    CrossCoreWaitFlag<2>(9);
    LoadData2DParams ldB{};
    ldB.srcStride = 1;
    ldB.repeatTimes = (kStep / C0H) * kN1;
    const uint16_t head = static_cast<uint16_t>(channelBlock / 2);
    const uint16_t tail = static_cast<uint16_t>(channelBlock - head);
    const uint32_t core = GetBlockIdx(), total = WideBandTaskCount(core);
    bool prefetched = false, reusable = false;
    for (uint32_t i = 0; i < total; ++i) {
        const auto cur = DescribeWideBand(core,i);
        const int32_t first = static_cast<int32_t>(cur.row) + dyMin[cur.py];
        const int32_t last = first + cur.rows + filterH[cur.py] - 1;
        const int32_t paddedEnd = first + cur.rows + maxH - 1;
        const uint32_t srcH = first > 0 ? first : 0;
        const uint32_t srcEnd = paddedEnd < static_cast<int32_t>(height) ? paddedEnd : height;
        const uint32_t rows = srcEnd - srcH;
        const uint16_t live = static_cast<uint16_t>(rows * width);
        const uint16_t gap = static_cast<uint16_t>(plane - live);
        const int64_t xAt = (static_cast<int64_t>(cur.batch) * channelBlock * plane + srcH * width) * C0H;
        const uint32_t k0 = t.inChannels * filterH[cur.py] * filterW[0];
        const uint32_t k1 = t.inChannels * filterH[cur.py] * filterW[1];
        const int64_t w0 = static_cast<int64_t>(wpPhaseOffsetH[2 * cur.py]) * kFractalElemsH +
                            static_cast<int64_t>(cur.nIdx) * k0 * kN;
        const int64_t w1 = static_cast<int64_t>(wpPhaseOffsetH[2 * cur.py + 1]) * kFractalElemsH +
                            static_cast<int64_t>(cur.nIdx) * k1 * kN;
        const bool hasNext = i + 1 < total;
        int64_t nextX = 0, nextW = 0;
        uint16_t nextLive = 0, nextGap = 0;
        if (hasNext) {
            const auto next = DescribeWideBand(core,i+1);
            const int32_t fs = static_cast<int32_t>(next.row) + dyMin[next.py];
            const int32_t le = fs + next.rows + maxH - 1;
            const uint32_t a = fs > 0 ? fs : 0;
            const uint32_t b = le < static_cast<int32_t>(height) ? le : height;
            nextX = (static_cast<int64_t>(next.batch) * channelBlock * plane + a * width) * C0H;
            nextLive = static_cast<uint16_t>((b-a) * width);
            nextGap = static_cast<uint16_t>(plane - nextLive);
            const uint32_t nextK = t.inChannels * filterH[next.py] * filterW[0];
            nextW = static_cast<int64_t>(wpPhaseOffsetH[2 * next.py]) * kFractalElemsH +
                    static_cast<int64_t>(next.nIdx) * nextK * kN;
        }
        const bool keep = hasNext && xAt == nextX && live == nextLive;
        if (!prefetched) {
            if (i == 0) CopyWeightsT<false>(w0);
            LoadInputPair(aHi,aLo,xAt,head,tail,live,gap,plane);
        }
        if (!reusable) WaitFlag<HardEvent::MTE2_MTE1>(kInputEvent);
        prefetched = keep;
        taskM = cur.rows * width;
        const uint32_t slot = i & 1;
        const int64_t out = static_cast<int64_t>(2 * core + slot) * slotStride;
        const uint32_t headK = head * C0H * filterH[cur.py] * filterW[0];
#pragma unroll
        for (uint32_t px = 0; px < 2; ++px) {
            const uint32_t fullK = px ? k1 : k0;
            const int64_t wAt = px ? w1 : w0;
            const bool checkTail = px == 0 && !reusable;
            LoadData3DParamsV2<half> ld{};
            ld.padList[0] = -dxMin[px];
            ld.padList[1] = dxMin[px] + filterW[px] - 1;
            ld.padList[2] = static_cast<int32_t>(srcH) - first;
            ld.padList[3] = last > static_cast<int32_t>(srcEnd) ? last - srcEnd : 0;
            ld.l1H = rows; ld.l1W = width; ld.channelSize = t.inChannels;
            ld.mExtension = taskM; ld.kExtension = kStep;
            ld.strideW = ld.strideH = 1;
            ld.filterW = filterW[px]; ld.filterH = filterH[cur.py];
            ld.dilationFilterW = ld.dilationFilterH = 1;
            SplitKStep<false,false,true,true,false>(aHi,aLo,acc,bt,ld,ldB,0,cur.nIdx,checkTail,headK,
                   true,wAt + static_cast<int64_t>(kStep) * kN,false,0,0,0,0,0,0,prefetched);
            for (uint32_t k = kStep; k + kStep < fullK; k += 2*kStep) {
                SplitKStep<true,true,false,false,false>(aHi,aLo,acc,bt,ld,ldB,k,cur.nIdx,checkTail,headK,
                      true,wAt + static_cast<int64_t>(k+kStep)*kN,false,0,0,0,0,0,0,prefetched);
                SplitKStep<false,false,false,false,false>(aHi,aLo,acc,bt,ld,ldB,k+kStep,cur.nIdx,checkTail,headK,
                      true,wAt + static_cast<int64_t>(k+2*kStep)*kN,false,0,0,0,0,0,0,prefetched);
            }
            SplitKStep<true,true,false,false,true>(aHi,aLo,acc,bt,ld,ldB,fullK-kStep,cur.nIdx,checkTail,headK,
                  !px||hasNext,px?nextW:w1,px&&hasNext&&!keep,nextX,head,tail,nextLive,nextGap,plane,prefetched);
            if (px && !hasNext) SetFlag<HardEvent::MTE1_MTE2>(kInputEvent);
            if (!px && i >= 2) CrossCoreWaitFlag<2>(2 + slot);
            const FixpipeParamsV220 fx{kN,taskM,taskM,static_cast<uint32_t>(2 * taskM),false,QuantMode_t::NoQuant,0,1,0,0,3};
            Fixpipe<float,float,CFG_NZ>(ypSlots[out + px * slotPhaseElems],acc,fx);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            cOccupied = true;
        }
        CrossCoreSetFlag<2,PIPE_FIX>(slot);
        reusable = keep;
    }
    if (cOccupied) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_MTE2>(kInputEvent);
}

// Aligned wide-filter family: both vertical phases of W fit in L1, as
// do two input bands. Avoid the padded horizontal filter on the Cube.
class SmallWidePhaseSplitCube : private FullInputSplitFp16Workspace {
    static constexpr uint16_t M = 128, N = 64, K = 64;
    TPipe pipe;
    TBuf<TPosition::A1> aHiBuf, aLoBuf;
    TBuf<TPosition::B1> bHiBuf, bLoBuf;
    TBuf<TPosition::A2> a2Buf0, a2Buf1;
    TBuf<TPosition::B2> b2Buf0, b2Buf1;
    TBuf<TPosition::CO1> cBuf0, cBuf1;
    TBuf<TPosition::C1> biasL1;
    TBuf<TPosition::C2> biasBT;
    struct Band { uint32_t py, batch, nIdx, live; int32_t top, bottom, start; };

    __aicore__ inline Band Describe(const ChunkLpt& plan, uint32_t job) {
        uint32_t py, batch, n;
        int32_t row;
        GetFullInputTask(plan, job, py, batch, n, row);
        const int32_t first = row + dyMin[py];
        const int32_t last = first + t.rowTile + filterH[py] - 1;
        const int32_t start = first > 0 ? first : 0;
        const int32_t end = last < static_cast<int32_t>(t.height) ? last : t.height;
        return {py, batch, n, static_cast<uint32_t>(end - start), start - first, last - end, start};
    }

    __aicore__ inline void LoadBand(const Band& band, const LocalTensor<half>& aHi,
                                    const LocalTensor<half>& aLo, uint16_t ciBlocks, uint32_t plane,
                                    TEventID ev) {
        const uint16_t span = static_cast<uint16_t>(band.live * t.width);
        const int64_t at = (static_cast<int64_t>(band.batch) * ciBlocks * plane +
                            band.start * t.width) * C0H;
        const DataCopyParams xCopy{ciBlocks,span,static_cast<uint16_t>(plane-span),0};
        DataCopy(aHi,xpHi[at],xCopy);
        DataCopy(aLo,xpLo[at],xCopy);
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    __aicore__ inline void LoadBias(const GlobalTensor<float>& gm, uint32_t index,
                                    const LocalTensor<float>& bias) {
        const auto input = biasL1.Get<float>();
        DataCopy(input, gm[index * (N / 2)], N / 2);
        PhaseSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
        DataCopy(bias, input, {1, N / 32, 0, 0});
        DataCopy(bias[N / 2], input, {1, N / 32, 0, 0});
        PhaseSync<HardEvent::MTE1_M>(EVENT_ID3);
    }

    template<bool Slot>
    __aicore__ inline void LoadPacket(const LocalTensor<half>& aHi, const LocalTensor<half>& aLo,
            const LocalTensor<half>& bHi, const LocalTensor<half>& bLo,
            LoadData3DParamsV2<half>& spec, uint16_t k, bool first) {
        constexpr TEventID ev = Slot ? EVENT_ID7 : EVENT_ID6;
        const auto a2 = (Slot ? a2Buf1 : a2Buf0).Get<half>();
        const auto b2 = (Slot ? b2Buf1 : b2Buf0).Get<half>();
        WaitFlag<HardEvent::M_MTE1>(ev);
        spec.kStartPt = k;
        if (first) LoadData(a2,aHi,spec);
        else LoadData<half, kReuseLoad3dParams>(a2,aHi,spec);
        LoadData<half, kReuseLoad3dParams>(a2[M*K],aLo,spec);
        LoadData2DParams wp{};
        wp.srcStride = 1;
        wp.repeatTimes = (K/C0H)*(N/16);
        LoadData(b2,bHi[k*N],wp);
        LoadData(b2[K*N],bLo[k*N],wp);
        SetFlag<HardEvent::MTE1_M>(ev);
    }

    template<bool Slot>
    __aicore__ inline void Multiply(const LocalTensor<float>& acc, const LocalTensor<float>& bias,
                                    bool first, bool last) {
        constexpr TEventID ev = Slot ? EVENT_ID7 : EVENT_ID6;
        const auto a2 = (Slot ? a2Buf1 : a2Buf0).Get<half>();
        const auto b2 = (Slot ? b2Buf1 : b2Buf0).Get<half>();
        WaitFlag<HardEvent::MTE1_M>(ev);
        MmadParams mm{};
        mm.m=M; mm.n=N; mm.k=K; mm.unitFlag=2;
        mm.cmatrixSource = first && t.hasBias;
        mm.cmatrixInitVal = first && !t.hasBias;
        if (first && t.hasBias) Mmad(acc,a2,b2,bias,mm);
        else Mmad(acc,a2,b2,mm);
        mm.cmatrixSource = false;
        mm.cmatrixInitVal = false;
        Mmad(acc,a2,b2[K*N],mm);
        mm.unitFlag=last ? 3 : 2;
        Mmad(acc,a2[M*K],b2,mm);
        SetFlag<HardEvent::M_MTE1>(ev);
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR workspace, const ConvTranspose2DPlan& td) {
        BindSplit<true>(workspace,td);
        SetHF32Mode(false);
        const uint32_t core=GetBlockIdx();
        const auto plan=PlanChunkLpt(0,core);
        if (!plan.myTotal) return;
        const uint32_t plane=t.height*t.width;
        const uint16_t ciBlocks=t.inChannels/C0H;
        const uint32_t aSlotElems=(t.rowTile + (t.kh-1)/2)*t.width*t.inChannels;
        const uint32_t wElems=t.inChannels*N*t.kh*3;
        pipe.InitBuffer(aHiBuf,2*aSlotElems*sizeof(half));
        pipe.InitBuffer(aLoBuf,2*aSlotElems*sizeof(half));
        pipe.InitBuffer(bHiBuf,wElems*sizeof(half));
        pipe.InitBuffer(bLoBuf,wElems*sizeof(half));
        pipe.InitBuffer(a2Buf0,2*M*K*sizeof(half));
        pipe.InitBuffer(a2Buf1,2*M*K*sizeof(half));
        pipe.InitBuffer(b2Buf0,2*K*N*sizeof(half));
        pipe.InitBuffer(b2Buf1,2*K*N*sizeof(half));
        pipe.InitBuffer(cBuf0,M*N*sizeof(float));
        pipe.InitBuffer(cBuf1,M*N*sizeof(float));
        Band cur = Describe(plan, 0);
        LocalTensor<float> bias;
        GlobalTensor<float> biasGm;
        uint32_t biasTile = cur.nIdx;
        if (t.hasBias) {
            biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, (N / 2) * sizeof(float));
            pipe.InitBuffer(biasBT, N * sizeof(float));
            bias = biasBT.Get<float>();
            LoadBias(biasGm, biasTile, bias);
        }
        const auto aHiBase=aHiBuf.Get<half>(), aLoBase=aLoBuf.Get<half>();
        const auto bHiBase=bHiBuf.Get<half>(), bLoBase=bLoBuf.Get<half>();
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        uint32_t loadedTile[2] = {nTiles, nTiles};
        CrossCoreWaitFlag<2>(9);
        LoadBand(cur,aHiBase,aLoBase,ciBlocks,plane,EVENT_ID4);
        for (uint32_t job=0; job<plan.myTotal; ++job) {
            const auto slot=job&1;
            const auto aEv=static_cast<TEventID>(EVENT_ID4+slot);
            const bool next=job+1<plan.myTotal;
            if (t.hasBias && cur.nIdx != biasTile) {
                PipeBarrier<PIPE_ALL>();
                LoadBias(biasGm, cur.nIdx, bias);
                biasTile = cur.nIdx;
            }
            const uint32_t wBase = cur.py ? t.inChannels * N * filterH[0] * 3 : 0;
            const uint32_t wSpan = t.inChannels * N * filterH[cur.py] * 3;
            const bool reload = loadedTile[cur.py] != cur.nIdx;
            if (reload) {
                if (loadedTile[cur.py] != nTiles) PhaseSync<HardEvent::MTE1_MTE2>(EVENT_ID2);
                const int64_t src = static_cast<int64_t>(wpPhaseOffsetH[cur.py]) * kFractalElemsH +
                    static_cast<int64_t>(cur.nIdx) * wSpan;
                DataCopy(bHiBase[wBase], wpHi[src], wSpan);
                DataCopy(bLoBase[wBase], wpLo[src], wSpan);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            }
            Band look=cur;
            if (next) {
                look=Describe(plan,job+1);
                const uint32_t ns=slot^1;
                const auto nextEv=static_cast<TEventID>(EVENT_ID4+ns);
                if (job) WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
                LoadBand(look,aHiBase[ns*aSlotElems],aLoBase[ns*aSlotElems],ciBlocks,plane,nextEv);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(aEv);
            if (reload) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                loadedTile[cur.py] = cur.nIdx;
            }
            if (job>=2) CrossCoreWaitFlag<2>(2+slot);
            const int64_t out=static_cast<int64_t>(2*core+slot)*slotStride;
            const auto fixEv=static_cast<TEventID>(slot);
            if (job >= 2) WaitFlag<HardEvent::FIX_M>(fixEv);
            const uint32_t at = wBase;
            const auto aHi=aHiBase[slot*aSlotElems],aLo=aLoBase[slot*aSlotElems];
            const auto bHi=bHiBase[at],bLo=bLoBase[at];
            const auto acc=(slot?cBuf1:cBuf0).Get<float>();
            LoadData3DParamsV2<half> spec{};
            spec.padList[0]=1; spec.padList[1]=1;
            spec.padList[2]=cur.top; spec.padList[3]=cur.bottom;
            spec.l1H=cur.live; spec.l1W=t.width; spec.channelSize=t.inChannels;
            spec.mExtension=M; spec.kExtension=K;
            spec.strideW=spec.strideH=1;
            spec.filterW=3; spec.filterH=filterH[cur.py];
            spec.dilationFilterW=spec.dilationFilterH=1;
            const uint32_t kFull=t.inChannels*filterH[cur.py]*3;
            LoadPacket<false>(aHi,aLo,bHi,bLo,spec,0,true);
            for (uint32_t k=0; k<kFull; k+=2*K) {
                if (k+K<kFull) LoadPacket<true>(aHi,aLo,bHi,bLo,spec,k+K,false);
                Multiply<false>(acc,bias,k==0,k+K==kFull);
                if (k+2*K<kFull) LoadPacket<false>(aHi,aLo,bHi,bLo,spec,k+2*K,false);
                if (k+K<kFull) Multiply<true>(acc,bias,false,k+2*K==kFull);
            }
            if (job+2<plan.myTotal) SetFlag<HardEvent::MTE1_MTE2>(aEv);
            const FixpipeParamsV220 fix{N,M,M,2*M,false,QuantMode_t::NoQuant,0,1,0,0,3};
            Fixpipe<float,float,CFG_NZ>(ypSlots[out],acc,fix);
            SetFlag<HardEvent::FIX_M>(fixEv);
            CrossCoreSetFlag<2,PIPE_FIX>(slot);
            cur=look;
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (plan.myTotal > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    }
};
#endif  // CANNJUDGE_PRIVATE_53DB1045E48378CCDA9A_H
#ifndef CANNJUDGE_PRIVATE_B98C9B41ECC38388769C_H
#define CANNJUDGE_PRIVATE_B98C9B41ECC38388769C_H
class ResidentSplitStreamWorkspace : protected FullInputSplitFp16Workspace {
protected:
    __aicore__ inline uint32_t WaveEnd(uint32_t wave) const {
        const uint32_t rows = t.batches * t.height;
        if (wave == 0) return t.chunkSpan;
        if (wave == 1) {
            const uint32_t remainingTiles = (rows - t.chunkSpan) / t.rowTile;
            return t.chunkSpan + (remainingTiles + 2) / 3 * t.rowTile;
        }
        return rows;
    }

    __aicore__ inline uint32_t PackedWaveEnd(uint32_t wave) const {
        const uint32_t end = WaveEnd(wave);
        return end + (end % t.height != 0);
    }
};

template<uint16_t kN>
class ResidentSplitFp16Cube : private ResidentSplitStreamWorkspace {
    static constexpr uint16_t kM = 128;
    static constexpr uint16_t kK = 64;
    static constexpr uint16_t kN1 = kN / 16;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf0, a1Buf1;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> a2Buf0, a2Buf1;
    TBuf<TPosition::B2> b2Buf0, b2Buf1;
    TBuf<TPosition::CO1> cBuf0, cBuf1;
    TBuf<TPosition::C1> biasL1;
    TBuf<TPosition::C2> biasBT;

    template<bool First, bool Last>
    __aicore__ inline void IssueMmad(const LocalTensor<float>& acc,
                                     const LocalTensor<half>& a2,
                                     const LocalTensor<half>& b2) {
        MmadParams mm{};
        mm.m = kM;
        mm.n = kN;
        mm.k = kK;
        mm.unitFlag = Last ? 3 : 2;
        mm.cmatrixSource = First && t.hasBias;
        mm.cmatrixInitVal = First && !t.hasBias;
        if constexpr (First) {
            if (t.hasBias) Mmad(acc, a2, b2, biasBT.Get<float>(), mm);
            else Mmad(acc, a2, b2, mm);
        } else {
            Mmad(acc, a2, b2, mm);
        }
    }

    template<bool Slot, bool First = false>
    __aicore__ inline void LoadPacket(const LocalTensor<half>& a1Hi, const LocalTensor<half>& a1Lo,
                                      const LocalTensor<half>& b1Hi, const LocalTensor<half>& b1Lo,
                                      LoadData3DParamsV2<half>& load, uint32_t k) {
        constexpr TEventID ev = Slot ? EVENT_ID7 : EVENT_ID6;
        const auto a2 = (Slot ? a2Buf1 : a2Buf0).Get<half>();
        const auto b2 = (Slot ? b2Buf1 : b2Buf0).Get<half>();
        WaitFlag<HardEvent::M_MTE1>(ev);
        load.kStartPt = k;
        if constexpr (First) LoadData(a2, a1Hi, load);
        else LoadData<half, kReuseLoad3dParams>(a2, a1Hi, load);
        LoadData<half, kReuseLoad3dParams>(a2[kM * kK], a1Lo, load);
        LoadData2DParams ld{};
        ld.srcStride = 1;
        ld.repeatTimes = kK / C0H * kN1;
        LoadData(b2, b1Hi[k * kN], ld);
        LoadData(b2[kN * kK], b1Lo[k * kN], ld);
        SetFlag<HardEvent::MTE1_M>(ev);
    }

    template<bool Slot, bool First = false, bool Last = false>
    __aicore__ inline void MultiplyPacket(const LocalTensor<float>& acc) {
        constexpr TEventID ev = Slot ? EVENT_ID7 : EVENT_ID6;
        const auto a2 = (Slot ? a2Buf1 : a2Buf0).Get<half>();
        const auto b2 = (Slot ? b2Buf1 : b2Buf0).Get<half>();
        WaitFlag<HardEvent::MTE1_M>(ev);
        IssueMmad<First, false>(acc, a2, b2);
        IssueMmad<false, false>(acc, a2, b2[kN * kK]);
        IssueMmad<false, Last>(acc, a2[kM * kK], b2);
        SetFlag<HardEvent::M_MTE1>(ev);
    }

    template<uint32_t Px, TEventID FixEvent = EVENT_ID0>
    __aicore__ inline void ComputeColumn(const LocalTensor<half>& a1Hi, const LocalTensor<half>& a1Lo,
                                         const LocalTensor<float>& acc, uint32_t py, uint16_t live,
                                         uint32_t bElems, bool waitFix = false) {
        const uint32_t p = 2 * py;
        const uint32_t bOff = (wpPhaseOffsetH[p + Px] - wpPhaseOffsetH[p]) * kFractalElemsH;
        const auto b1Hi = b1Buf.Get<half>()[bOff];
        const auto b1Lo = b1Buf.Get<half>()[bElems + bOff];
        const uint32_t kTotal = t.inChannels * filterH[py] * filterW[Px];
        LoadData3DParamsV2<half> load{};
        load.padList[1] = Px;
        load.padList[3] = t.rowTile + py - live;
        load.l1H = live;
        load.l1W = t.width;
        load.channelSize = t.inChannels;
        load.mExtension = kM;
        load.kExtension = kK;
        load.strideW = load.strideH = 1;
        load.filterW = filterW[Px];
        load.filterH = filterH[py];
        load.dilationFilterW = load.dilationFilterH = 1;

        LoadPacket<false, true>(a1Hi, a1Lo, b1Hi, b1Lo, load, 0);
        LoadPacket<true>(a1Hi, a1Lo, b1Hi, b1Lo, load, kK);
        if (waitFix) WaitFlag<HardEvent::FIX_M>(FixEvent);
        MultiplyPacket<false, true>(acc);
        for (uint32_t k = 2 * kK; k < kTotal; k += 2 * kK) {
            LoadPacket<false>(a1Hi, a1Lo, b1Hi, b1Lo, load, k);
            MultiplyPacket<true>(acc);
            LoadPacket<true>(a1Hi, a1Lo, b1Hi, b1Lo, load, k + kK);
            MultiplyPacket<false>(acc);
        }
        MultiplyPacket<true, false, true>(acc);
    }

    __aicore__ inline uint32_t TaskChunkId(uint32_t task, uint32_t rowsPerBatch) const {
        const uint32_t batch = task / rowsPerBatch;
        const uint32_t row = batch * t.height + task % rowsPerBatch * t.rowTile;
        return row < WaveEnd(0) ? 0 : (row < WaveEnd(1) ? 1 : 2);
    }

    template<bool Slot>
    __aicore__ inline uint16_t PrefetchInput(uint32_t task, uint32_t rowsPerBatch, uint32_t py) {
        constexpr TEventID ev = Slot ? EVENT_ID5 : EVENT_ID4;
        const uint32_t batch = task / rowsPerBatch;
        const uint32_t row = task % rowsPerBatch * t.rowTile;
        const uint32_t width = t.width;
        const uint32_t plane = t.height * width;
        const uint32_t c1H = t.inChannels / C0H;
        const uint16_t live = row + t.rowTile + py > t.height ? t.height - row : t.rowTile + py;
        const int64_t xOff = (static_cast<int64_t>(2 * batch) * c1H * plane + row * width) * C0H;
        const auto a1 = (Slot ? a1Buf1 : a1Buf0).Get<half>();
        const DataCopyParams cp{static_cast<uint16_t>(2 * c1H), static_cast<uint16_t>(live * width),
            static_cast<uint16_t>(plane - live * width), 0};
        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        DataCopy(a1, xpHi[xOff], cp);
        SetFlag<HardEvent::MTE2_MTE1>(ev);
        return live;
    }

    template<bool Slot, typename Plan>
    __aicore__ inline void ComputeTask(const Plan& plan, uint32_t task, uint32_t iter, uint32_t core,
                                       uint16_t& live, uint32_t& readyChunk, uint32_t bElems) {
        constexpr TEventID ev = Slot ? EVENT_ID5 : EVENT_ID4;
        constexpr TEventID fixEv = Slot ? EVENT_ID1 : EVENT_ID0;
        const uint32_t next = task + plan.step;
        const uint32_t nextChunk = next < plan.end ? TaskChunkId(next, plan.rowsPerBatch) : 0;
        const bool prefetch = next < plan.end && nextChunk <= readyChunk;
        uint16_t nextLive = 0;
        if (prefetch) nextLive = PrefetchInput<!Slot>(next, plan.rowsPerBatch, plan.py);

        const auto a1 = (Slot ? a1Buf1 : a1Buf0).Get<half>();
        const auto a1Hi = a1;
        const auto a1Lo = a1[live * t.width * t.inChannels];
        const auto acc = (Slot ? cBuf1 : cBuf0).Get<float>();
        const int64_t yOff = static_cast<int64_t>(kResidentSplitSlots * core + iter % kResidentSplitSlots) *
            slotStride;

        WaitFlag<HardEvent::MTE2_MTE1>(ev);
        ComputeColumn<0, fixEv>(a1Hi, a1Lo, acc, plan.py, live, bElems, iter >= 2);
        ComputeColumn<1>(a1Hi, a1Lo, acc[kM * kN], plan.py, live, bElems, false);
        SetFlag<HardEvent::MTE1_MTE2>(ev);
        if (iter >= kResidentSplitSlots) CrossCoreWaitFlag<2>(2);
        const FixpipeParamsV220 fix{2 * kN, kM, kM, 2 * kM, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 3};
        Fixpipe<float, float, CFG_NZ>(ypSlots[yOff], acc, fix);
        SetFlag<HardEvent::FIX_M>(fixEv);
        CrossCoreSetFlag<2, PIPE_FIX>(0);

        if (next < plan.end && !prefetch) {
            while (readyChunk < nextChunk) {
                CrossCoreWaitFlag<2>(9);
                ++readyChunk;
            }
            nextLive = PrefetchInput<!Slot>(next, plan.rowsPerBatch, plan.py);
        }
        live = nextLive;
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR workspace, const ConvTranspose2DPlan& td) {
        BindSplit(workspace, td);
        SetHF32Mode(false);
        const uint32_t core = GetBlockIdx();
        const auto plan = this->PlanResidentTasks(core);
        const uint32_t py = plan.py;
        const uint32_t aHalfElems = (t.rowTile + py) * t.width * t.inChannels;
        const uint32_t bElems = (1 + py) * 3 * t.inChannels * kN;

        pipe.InitBuffer(b1Buf, 2 * bElems * sizeof(half));
        pipe.InitBuffer(a1Buf0, 2 * aHalfElems * sizeof(half));
        pipe.InitBuffer(a1Buf1, 2 * aHalfElems * sizeof(half));
        pipe.InitBuffer(a2Buf0, 2 * kM * kK * sizeof(half));
        pipe.InitBuffer(a2Buf1, 2 * kM * kK * sizeof(half));
        pipe.InitBuffer(b2Buf0, 2 * kN * kK * sizeof(half));
        pipe.InitBuffer(b2Buf1, 2 * kN * kK * sizeof(half));
        pipe.InitBuffer(cBuf0, 2 * kM * kN * sizeof(float));
        pipe.InitBuffer(cBuf1, 2 * kM * kN * sizeof(float));
        if (t.hasBias) {
            GlobalTensor<float> bias;
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, (kN * sizeof(float) + 63) / 64 * 64);
            pipe.InitBuffer(biasBT, kN * sizeof(float));
            DataCopy(biasL1.Get<float>(), bias, {1, static_cast<uint16_t>(kN / 8), 0, 0});
            PhaseSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
            DataCopy(biasBT.Get<float>(), biasL1.Get<float>(), {1, static_cast<uint16_t>(kN / 16), 0, 0});
            PhaseSync<HardEvent::MTE1_M>(EVENT_ID3);
        }

        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);

        CrossCoreWaitFlag<2>(9);
        const uint32_t bOff = 2 * wpPhaseOffsetH[2 * py] * kFractalElemsH;
        const auto b1 = b1Buf.Get<half>();
        DataCopy(b1, wpHi[bOff], {1, static_cast<uint16_t>(bElems * 2 * sizeof(half) / 32), 0, 0});

        if (plan.first < plan.end) {
            uint32_t readyChunk = 0;
            uint32_t iter = 0;
            uint16_t live = PrefetchInput<false>(plan.first, plan.rowsPerBatch, py);
            for (uint32_t task = plan.first; task < plan.end; task += plan.step) {
                ComputeTask<false>(plan, task, iter++, core, live, readyChunk, bElems);
                task += plan.step;
                if (task >= plan.end) break;
                ComputeTask<true>(plan, task, iter++, core, live, readyChunk, bElems);
            }
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            if (iter > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    }
};
#endif  // CANNJUDGE_PRIVATE_B98C9B41ECC38388769C_H
#endif  // CANNJUDGE_CONVTRANSPOSE2D_KERNEL_PREFIX_H
