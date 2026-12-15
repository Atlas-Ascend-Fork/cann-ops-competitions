/*!
 * \file depthwise_conv2_d.h
 * \brief 按通道和平面分块的通用向量卷积。裁剪感受野后对有效区间采样，处理行尾和可选偏置。
 */

#ifndef DEPTHWISECONV2D_H
#define DEPTHWISECONV2D_H
#include "dw2d_vec_common.h"

namespace NsDepthwiseConv2D
{
template <typename T> class DepthwiseConv2D
{
    struct Tile {
        int64_t nc, c, oh, start;
        uint32_t count, rows, stride, length;
    };

    struct DirectCursor {
        int64_t kh, kw;
        uint32_t first, last;
        uint64_t inputRow;
    };

    struct DirectTap {
        uint32_t first, last, left, right;
        uint64_t inputRow, inputCol;
        T weight;
    };

  public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        wGm.SetGlobalBuffer((__gm__ T*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        rawStride = (d.w + 15) / 16 * 16;
        indexStride = d.tileWidth + 64;
        pipe.InitBuffer(rawBuffer, d.tileWidth * sizeof(T) + 64);
        pipe.InitBuffer(valueBuffer, (d.tileWidth + 16) * sizeof(float));
        pipe.InitBuffer(productBuffer, d.tileWidth * sizeof(float));
        pipe.InitBuffer(sumBuffer, d.tileWidth * sizeof(float));
        pipe.InitBuffer(outBuffer, d.tileWidth * sizeof(T));
        pipe.InitBuffer(patternBuffer, d.tileWidth * sizeof(float));
        pipe.InitBuffer(indexBuffer, d.kw * indexStride * sizeof(uint32_t));
        pipe.InitBuffer(gatherBuffer, (d.tileWidth + 64) * sizeof(float));
        if constexpr (sizeof(T) == 2)
            pipe.InitBuffer(nextRawBuffer, d.tileWidth * sizeof(T) + 64);
    }

    __aicore__ inline void Process()
    {
        ProcessGeneric<false>();
    }

    template <bool RepairPadding, bool CachedHalf = false> __aicore__ inline void ProcessGeneric()
    {
        auto sum = sumBuffer.Get<float>();
        auto cache = rawBuffer.Get<T>();
        Duplicate(cache[d.tileWidth], static_cast<T>(0), 16);
        if constexpr (sizeof(T) == 2) {
            Duplicate(valueBuffer.Get<float>()[d.tileWidth], 0.0f, 16);
            Duplicate(nextRawBuffer.Get<T>()[d.tileWidth], static_cast<T>(0), 16);
        } else if (d.layoutMode == DwLayout::kDefault) {
            Duplicate(valueBuffer.Get<T>()[d.tileWidth], static_cast<T>(0), 16);
        }
        PipeBarrier<PIPE_V>();
        const int64_t groups = (d.oh - 1) / d.tileRows + 1;
        for (uint64_t task = GetBlockIdx(); task < uint64_t(d.taskCount); task += GetBlockNum()) {
            Tile t{};
            t.start = (task % d.tilesPerRow) * d.tileWidth;
            const int64_t group = task / d.tilesPerRow;
            t.oh = (group % groups) * d.tileRows;
            t.nc = group / groups;
            t.c = t.nc % d.c;
            t.count = static_cast<uint32_t>(Min(d.ow - t.start, d.tileWidth));
            t.rows = static_cast<uint32_t>(Min(d.oh - t.oh, d.tileRows));
            t.stride = (t.count + 15) / 16 * 16;
            t.length = t.rows * t.stride;
            const uint32_t fullLength = static_cast<uint32_t>(d.tileRows) * t.stride;
            const bool direct = (!CachedHalf && sizeof(T) == 2 && d.stride == 1 && fullLength >= 256) ||
                                d.layoutMode == DwLayout::kDirect;
            const int64_t sampleBytes = sizeof(T) == 2 && fullLength < 256 ? 4 : int64_t(sizeof(T));
            if (!direct && d.stride <= 1024)
                PrepareIndices(t, sampleBytes);
            Duplicate(sum, 0.0f, t.length);
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(T) == 2) {
                if (direct)
                    DirectConvolution<RepairPadding>(t);
                else if (d.stride <= 1024) {
                    if (sampleBytes == 4)
                        CachedConvolution<float, RepairPadding>(t);
                    else
                        CachedConvolution<T, RepairPadding>(t);
                } else
                    ScalarConvolution<RepairPadding>(t);
            } else {
                if (d.layoutMode == DwLayout::kDirect)
                    DirectConvolution<RepairPadding>(t);
                else if (d.stride <= 1024)
                    CachedConvolution<T, RepairPadding>(t);
                else
                    ScalarConvolution<RepairPadding>(t);
            }
            if (d.hasBias) {
                AddsF32Normal(sum, sum, bGm.GetValue(t.c), t.length);
                PipeBarrier<PIPE_V>();
            }
            WriteTile(t);
        }
    }

  private:
  public:
    // 横移窗口在核行间共享，分列时末块只占用所需的对齐列。
  private:
  public:
    template <bool LinearAxis = false, bool BatchHorizontal = false, bool BatchKernel = false,
              bool CompactInput = false, bool DoublingIndex = false>
    __aicore__ inline void RunTinyPaddedVector(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                               const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        wGm.SetGlobalBuffer((__gm__ T*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        constexpr uint32_t block = 32 / sizeof(T);
        const uint32_t pad = d.pad, height = d.h, width = d.w, stride = d.stride, dilation = d.dilation;
        const uint32_t khCount = d.kh, kwCount = d.kw, ohCount = d.oh, owCount = d.ow;
        const uint32_t left = pad % block, leftWhole = pad - left;
        const uint32_t dmaWidth = (width + left + block - 1) / block * block;
        const uint32_t pitch = CompactInput ? width : (width + 2 * pad + block - 1) / block * block;
        const uint32_t inputElements = (height + 2 * pad) * pitch;
        const uint32_t inputSpan = CompactInput ? (inputElements + block - 1) / block * block : inputElements;
        const uint32_t taps = khCount * kwCount, wSpan = (taps + block - 1) / block * block;
        const uint32_t outputs = ohCount * owCount, outputSpan = (outputs + 127) / 128 * 128;
        const uint32_t planeBytes = (inputSpan + wSpan) * sizeof(T);
        pipe.InitBuffer(rawBuffer, planeBytes + (d.hasBias ? 32U : 0U));
        pipe.InitBuffer(sumBuffer, outputSpan * sizeof(float));
        // 每个tap使用32字节对齐窗口。批量准备整核窗口时仍按kh、kw顺序累加。
        const uint32_t gatheredSpan = (outputs + block - 1) / block * block;
        const uint32_t horizontalCount = kwCount * gatheredSpan;
        const uint32_t gatheredCount =
            BatchKernel ? khCount * horizontalCount : (BatchHorizontal ? horizontalCount : outputSpan);
        const uint32_t indexedCount = BatchHorizontal && gatheredCount > outputSpan ? gatheredCount : outputSpan;
        pipe.InitBuffer(indexBuffer, indexedCount * sizeof(uint32_t));
        pipe.InitBuffer(gatherBuffer, gatheredCount * sizeof(T));
        if constexpr (sizeof(T) == 2)
            pipe.InitBuffer(outBuffer, outputSpan * sizeof(T));
        auto storage = rawBuffer.Get<T>();
        auto sum = sumBuffer.Get<float>();
        auto offsets = indexBuffer.Get<uint32_t>();
        auto window = gatherBuffer.Get<T>();
        if (pad != 0) {
            if (leftWhole == 0 && pitch == dmaWidth) {
                Duplicate(storage, static_cast<T>(0), pad * pitch);
                Duplicate(storage[(pad + height) * pitch], static_cast<T>(0), pad * pitch);
            } else
                Duplicate(storage, static_cast<T>(0), inputSpan);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        const DataCopyExtParams copyX{static_cast<uint16_t>(CompactInput ? 1 : height),
                                      static_cast<uint32_t>((CompactInput ? inputElements : width) * sizeof(T)), 0,
                                      CompactInput ? 0 : (pitch - dmaWidth) / block, 0};
        const DataCopyExtParams copyW{1, static_cast<uint32_t>(taps * sizeof(T)), 0, 0, 0};
        const DataCopyExtParams copyY{1, static_cast<uint32_t>(outputs * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> zeroPad{
            true, static_cast<uint8_t>(left),
            static_cast<uint8_t>(CompactInput ? inputSpan - inputElements : dmaWidth - width - left),
            static_cast<T>(0)};
        const DataCopyPadExtParams<T> weightPad{false, 0, 0, static_cast<T>(0)};
        const uint64_t first = GetBlockIdx();
        bool hasWritten = false;
        SetFlag<HardEvent::V_MTE2>(1);
        for (uint64_t nc = first; nc < uint64_t(d.taskCount); nc += GetBlockNum()) {
            const uint32_t channel = static_cast<uint32_t>(nc % d.c);
            WaitFlag<HardEvent::V_MTE2>(1);
            DataCopyPad(storage[pad * pitch + leftWhole], xGm[nc * height * width], copyX, zeroPad);
            DataCopyPad(storage[inputSpan], wGm[uint64_t(channel) * taps], copyW, weightPad);
            if (d.hasBias) {
                // 将偏置与输入、权重一起搬入，后续复用 MTE2_S 同步。
                DataCopyPad(rawBuffer.Get<float>()[planeBytes / sizeof(float)], bGm[channel],
                            DataCopyExtParams{1, sizeof(float), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
            if (nc == first) {
                PrepareTinyOffsets<LinearAxis, DoublingIndex>(offsets, sum, pitch, outputs,
                                                              DoublingIndex ? gatheredSpan : outputSpan);
                if constexpr (BatchHorizontal) {
                    PipeBarrier<PIPE_V>();
                    auto signedOffsets = offsets.template ReinterpretCast<int32_t>();
                    for (uint32_t kw = 1; kw < kwCount; ++kw) {
                        AddsI32Normal(signedOffsets[kw * gatheredSpan], signedOffsets,
                                      static_cast<int32_t>(kw * dilation * sizeof(T)), gatheredSpan);
                    }
                    PipeBarrier<PIPE_V>();
                    if constexpr (BatchKernel) {
                        // 首个核行的索引为只读模板，平移后各核行落在独立、对齐的槽位。
                        for (uint32_t kh = 1; kh < khCount; ++kh) {
                            AddsI32Normal(signedOffsets[kh * horizontalCount], signedOffsets,
                                          static_cast<int32_t>(kh * dilation * pitch * sizeof(T)), horizontalCount);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            if constexpr (sizeof(T) == 4) {
                if (hasWritten)
                    WaitFlag<HardEvent::MTE3_V>(0);
            }
            Duplicate(sum, 0.0f, outputs);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            PipeBarrier<PIPE_V>();
            if constexpr (BatchKernel) {
                Gather(window, storage, offsets, uint32_t(0), gatheredCount);
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                SetVectorMask<T, MaskMode::COUNTER>(0, outputs);
            }
            for (uint32_t kh = 0; kh < khCount; ++kh) {
                if constexpr (BatchHorizontal && !BatchKernel) {
                    Gather(window, storage, offsets, static_cast<uint32_t>(kh * dilation * pitch * sizeof(T)),
                           gatheredCount);
                    PipeBarrier<PIPE_V>();
                    // 非有限分支仅用标量和事件，不调用改变mask的向量接口。
                    SetMaskCount();
                    SetVectorMask<T, MaskMode::COUNTER>(0, outputs);
                }
                for (uint32_t kw = 0; kw < kwCount; ++kw) {
                    const uint32_t rowDelta = kh * dilation, colDelta = kw * dilation;
                    const T weight = storage.GetValue(inputSpan + kh * kwCount + kw);
                    const uint32_t bits = NonFiniteShiftedBits(weight);
                    if (bits == 0) {
                        if constexpr (!BatchHorizontal) {
                            Gather(window, storage, offsets,
                                   static_cast<uint32_t>((rowDelta * pitch + colDelta) * sizeof(T)), outputs);
                            PipeBarrier<PIPE_V>();
                        }
                        const auto values = BatchHorizontal
                                                ? window[(BatchKernel ? kh * horizontalCount : 0) + kw * gatheredSpan]
                                                : window;
                        if constexpr (BatchHorizontal) {
                            const UnaryRepeatParams repeat{1, 1, 8, sizeof(T) == 2 ? 4 : 8};
                            Axpy<float, T, false>(sum, values, weight, uint64_t(MASK_PLACEHOLDER), 1, repeat);
                        } else
                            Axpy(sum, values, weight, static_cast<int32_t>(outputs));
                        PipeBarrier<PIPE_V>();
                    } else {
                        // 显式补零乘以非有限权重产生 NaN，按题面保留在对应输出。
                        SetFlag<HardEvent::V_S>(0);
                        WaitFlag<HardEvent::V_S>(0);
                        float coefficient;
                        __builtin_memcpy(&coefficient, &bits, sizeof(coefficient));
                        for (uint32_t oh = 0; oh < ohCount; ++oh) {
                            const uint32_t ih = oh * stride + rowDelta;
                            for (uint32_t ow = 0; ow < owCount; ++ow) {
                                const uint32_t iw = ow * stride + colDelta;
                                const uint32_t i = oh * owCount + ow;
                                if (ih < pad || ih >= pad + height || iw < pad || iw >= pad + width) {
                                    sum.SetValue(i, __builtin_nanf(""));
                                    continue;
                                }
                                const volatile float product =
                                    ToFloatNoSat(storage.GetValue(ih * pitch + iw)) * coefficient;
                                sum.SetValue(i, sum.GetValue(i) + product);
                            }
                        }
                        SetFlag<HardEvent::S_V>(0);
                        WaitFlag<HardEvent::S_V>(0);
                    }
                }
                if constexpr (BatchHorizontal && !BatchKernel) {
                    SetMaskNorm();
                    ResetMask();
                }
            }
            if constexpr (BatchKernel) {
                SetMaskNorm();
                ResetMask();
            }
            if (d.hasBias) {
                AddScalarSafe(sum, sum, rawBuffer.Get<float>().GetValue(planeBytes / sizeof(float)), outputs);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE2>(1);
            LocalTensor<T> result;
            if constexpr (sizeof(T) == 2) {
                if (hasWritten)
                    WaitFlag<HardEvent::MTE3_V>(0);
                result = outBuffer.Get<T>();
                Cast(result, sum, RoundMode::CAST_RINT, outputs);
            } else
                result = sum;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[nc * outputs], result, copyY);
            SetFlag<HardEvent::MTE3_V>(0);
            hasWritten = true;
        }
        WaitFlag<HardEvent::V_MTE2>(1);
        if (hasWritten)
            WaitFlag<HardEvent::MTE3_V>(0);
    }

  private:
    __aicore__ inline void BuildTinyIndexByDoubling(const LocalTensor<int32_t>& indices, uint32_t outputs,
                                                    uint32_t span)
    {
        constexpr uint32_t block = 32 / sizeof(int32_t);
        for (uint32_t lane = 0; lane < block; ++lane)
            indices.SetValue(lane, static_cast<int32_t>(lane));
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        if (outputs < block) {
            for (uint32_t lane = outputs; lane < block; ++lane)
                indices.SetValue(lane, int32_t(0));
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        }
        if (span != outputs) {
            const uint32_t aligned = (outputs > block) ? (outputs / block * block) : block;
            // Gather 也会读取末槽对齐部分；仅在 >=block 边界清零，防止 outputs<block 时清掉 0..outputs-1 有效索引。
            if (aligned < span) {
                Duplicate(indices[aligned], int32_t(0), span - aligned);
                PipeBarrier<PIPE_V>();
            }
        }
        for (uint32_t ready = block; ready < outputs; ready *= 2) {
            AddScalarIntSafe(indices[ready], indices, static_cast<int32_t>(ready), Min(ready, outputs - ready));
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool LinearAxis, bool DoublingIndex = false>
    __aicore__ inline void PrepareTinyOffsets(const LocalTensor<uint32_t>& offsets, const LocalTensor<float>& sum,
                                              uint32_t pitch, uint32_t outputs, uint32_t outputSpan)
    {
        const uint32_t ohCount = d.oh, owCount = d.ow, stride = d.stride;
        auto signedOffsets = offsets.template ReinterpretCast<int32_t>();
        if constexpr (DoublingIndex)
            BuildTinyIndexByDoubling(signedOffsets, outputs, outputSpan);
        else {
            Duplicate(signedOffsets, 0, outputSpan);
            PipeBarrier<PIPE_V>();
            CreateVecIndex(signedOffsets, int32_t(0), outputs);
            PipeBarrier<PIPE_V>();
        }
        const int32_t stepBytes = stride * sizeof(T);
        if (LinearAxis || ohCount == 1 || pitch == owCount) {
            MulScalarIntSafe(signedOffsets, signedOffsets, stepBytes, outputs);
        } else if (owCount == 1) {
            MulScalarIntSafe(signedOffsets, signedOffsets, static_cast<int32_t>(pitch) * stepBytes, outputs);
        } else {
            // i<=1023，Q20 向上取整的误差小于 1/1024，行号精确；使用 Level-0 安全分块兼容 mssanitizer 非64对齐。
            constexpr int32_t scale = 1 << 20;
            const int32_t reciprocal = (scale + owCount - 1) / owCount;
            auto rowOffsets = sum.template ReinterpretCast<int32_t>();
            MulScalarIntSafe(rowOffsets, signedOffsets, reciprocal, outputs);
            PipeBarrier<PIPE_V>();
            ShiftRightIntSafe(rowOffsets, rowOffsets, int32_t(20), outputs);
            MulScalarIntSafe(signedOffsets, signedOffsets, stepBytes, outputs);
            PipeBarrier<PIPE_V>();
            MulScalarIntSafe(rowOffsets, rowOffsets, static_cast<int32_t>(pitch - owCount) * stepBytes, outputs);
            PipeBarrier<PIPE_V>();
            AddIntSafe(signedOffsets, signedOffsets, rowOffsets, outputs);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline uint64_t ChannelTaskBoundary(uint64_t core)
    {
        const uint64_t total = static_cast<uint64_t>(d.taskCount), cores = GetBlockNum();
        const uint64_t base = total / cores, extra = total % cores;
        return core * base + (core < extra ? core : extra);
    }

    template <uint8_t eventId, int K = 3, bool BulkRows = false>
    __aicore__ inline void LoadWideShiftedWindows(const LocalTensor<T>& raw, const Tile& t, int64_t window,
                                                  bool reuseVerticalHalo = false, bool keepPreviousRows = false)
    {
        const uint32_t inputRows = t.rows + K - 1;
        uint32_t first = 0;
        if constexpr (K == 5) {
            if (keepPreviousRows) {
                first = K - 1;
                const uint32_t offset = static_cast<uint32_t>(d.tileRows) * t.stride;
                const uint8_t repeats = static_cast<uint8_t>(first * t.stride / 64);
                for (int64_t kw = 0; kw < K; ++kw) {
                    auto input = raw[kw * window];
                    constexpr uint8_t blocks = 64 * sizeof(T) / 32;
                    Copy(input, input[offset], uint64_t(64), repeats, CopyRepeatParams{1, 1, blocks, blocks});
                }
            }
        }
        auto rows =
            depthwise::ClipContiguous(depthwise::Coordinate(t.oh + first, 1, 0, 1, d.pad), d.h, inputRows - first);
        rows.begin += first;
        rows.end += first;
        if (!reuseVerticalHalo) {
            for (int64_t kw = 0; kw < K; ++kw) {
                auto input = raw[kw * window];
                if (rows.begin > first)
                    Duplicate(input[first * t.stride], static_cast<T>(0), (rows.begin - first) * t.stride);
                if (rows.end < inputRows) {
                    Duplicate(input[rows.end * t.stride], static_cast<T>(0), (inputRows - rows.end) * t.stride);
                }
            }
        }
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
        if constexpr (BulkRows) {
            if (rows.begin < rows.end) {
                const uint32_t elements = (rows.end - rows.begin) * t.stride;
                const auto source = xGm[(t.nc * d.h + rows.input) * d.w];
                const auto local = raw[rows.begin * t.stride];
                constexpr int64_t pad = (K - 1) / 2;
                const DataCopyExtParams center{1, static_cast<uint32_t>(elements * sizeof(T)), 0, 0, 0};
                for (int64_t kw = 0; kw < K; ++kw) {
                    const int64_t shift = kw - pad;
                    if (shift < 0) {
                        const uint8_t left = static_cast<uint8_t>(-shift);
                        const DataCopyExtParams shifted{1, static_cast<uint32_t>((elements - left) * sizeof(T)), 0, 0,
                                                        0};
                        DataCopyPad(local[kw * window], source, shifted,
                                    DataCopyPadExtParams<T>{true, left, 0, static_cast<T>(0)});
                    } else if (shift == 0) {
                        DataCopyPad(local[kw * window], source, center,
                                    DataCopyPadExtParams<T>{false, 0, 0, static_cast<T>(0)});
                    } else {
                        const uint8_t right = static_cast<uint8_t>(shift);
                        const DataCopyExtParams shifted{1, static_cast<uint32_t>((elements - right) * sizeof(T)), 0, 0,
                                                        0};
                        DataCopyPad(local[kw * window], source[right], shifted,
                                    DataCopyPadExtParams<T>{true, 0, right, static_cast<T>(0)});
                    }
                }
            }
        } else {
            for (int64_t kw = 0; rows.begin < rows.end && kw < K; ++kw) {
                const auto cols = depthwise::ClipContiguous(depthwise::Coordinate(0, 1, kw, 1, d.pad), d.w, t.count);
                const uint32_t width = cols.end - cols.begin;
                if (width == 0) {
                    Duplicate(raw[kw * window + rows.begin * t.stride], static_cast<T>(0),
                              (rows.end - rows.begin) * t.stride);
                    continue;
                }
                const uint8_t rightPad = static_cast<uint8_t>(t.stride - cols.end);
                const bool needPad = (cols.begin != 0) || (rightPad != 0);
                const DataCopyExtParams copy{static_cast<uint16_t>(rows.end - rows.begin),
                                             static_cast<uint32_t>(width * sizeof(T)),
                                             static_cast<uint32_t>((d.w - width) * sizeof(T)), 0, 0};
                const DataCopyPadExtParams<T> padding{needPad, static_cast<uint8_t>(cols.begin), rightPad,
                                                      static_cast<T>(0)};
                DataCopyPad(raw[kw * window + rows.begin * t.stride],
                            xGm[t.nc * d.h * d.w + rows.input * d.w + cols.input], copy, padding);
            }
        }
        SetFlag<HardEvent::MTE2_V>(eventId);
    }

    __aicore__ inline Tile MakeShiftedTile(uint64_t task, int64_t groups)
    {
        Tile t{};
        t.nc = task / groups;
        t.c = t.nc % d.c;
        t.oh = (task % groups) * d.tileRows;
        t.count = static_cast<uint32_t>(d.w);
        t.stride = static_cast<uint32_t>(d.w);
        t.rows = static_cast<uint32_t>(Min(d.oh - t.oh, d.tileRows));
        t.length = t.rows * t.stride;
        return t;
    }

    __aicore__ inline Tile MakeChannelOuterTile(uint64_t task, int64_t groups)
    {
        if (d.n < 2)
            return MakeShiftedTile(task, groups);
        Tile t{};
        const uint64_t group = task % groups;
        const uint64_t ncIndex = task / groups;
        const uint64_t batch = ncIndex % d.n;
        const uint64_t channel = ncIndex / d.n;
        t.nc = batch * d.c + channel;
        t.c = channel;
        t.oh = group * d.tileRows;
        t.count = static_cast<uint32_t>(d.w);
        t.stride = static_cast<uint32_t>(d.w);
        t.rows = static_cast<uint32_t>(Min(d.oh - t.oh, d.tileRows));
        t.length = t.rows * t.stride;
        return t;
    }

    __aicore__ inline uint32_t NonFiniteShiftedBits(T weight)
    {
        if constexpr (sizeof(T) == 2) {
            uint16_t bits;
            __builtin_memcpy(&bits, &weight, sizeof(bits));
            if ((bits & DwBits::kHalfExponent) != DwBits::kHalfExponent)
                return 0;
            return (uint32_t(bits & DwBits::kHalfWordHighBit) << 16) | DwBits::kFloatExponent |
                   (uint32_t(bits & DwBits::kHalfFraction) << 13);
        } else {
            uint32_t bits;
            __builtin_memcpy(&bits, &weight, sizeof(bits));
            return (bits & DwBits::kFloatExponent) == DwBits::kFloatExponent ? bits : 0;
        }
    }

    template <int K = 3>
    __aicore__ inline void AccumulateNonFiniteShiftedTap(const LocalTensor<T>& values, uint32_t weightBits,
                                                         const Tile& t, int64_t kh, int64_t kw)
    {
        // 题面 NumPy 参考显式补零；0 与任一非有限权重相乘都会产生 NaN。
        float weight;
        __builtin_memcpy(&weight, &weightBits, sizeof(weight));
        const auto rows = depthwise::ClipContiguous(depthwise::Coordinate(t.oh, 1, kh, 1, d.pad), d.h, t.rows);
        const auto cols = depthwise::ClipContiguous(depthwise::Coordinate(0, 1, kw, 1, d.pad), d.w, t.count);
        auto sum = sumBuffer.Get<float>();
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        const uint32_t quietNaNBits = DwBits::kQuietNanBits;
        float quietNaN;
        __builtin_memcpy(&quietNaN, &quietNaNBits, sizeof(quietNaN));
        for (uint32_t row = 0; row < t.rows; ++row) {
            const uint32_t base = row * t.stride;
            if (row < rows.begin || row >= rows.end) {
                for (uint32_t col = 0; col < t.count; ++col)
                    sum.SetValue(base + col, quietNaN);
                continue;
            }
            for (uint32_t col = 0; col < cols.begin; ++col)
                sum.SetValue(base + col, quietNaN);
            for (uint32_t col = cols.end; col < t.count; ++col)
                sum.SetValue(base + col, quietNaN);
            for (uint32_t column = cols.begin; column < cols.end; ++column) {
                const uint32_t index = row * t.stride + column;
                const float product = ToFloatNoSat(values.GetValue(index)) * weight;
                sum.SetValue(index, sum.GetValue(index) + product);
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
    }

    __aicore__ inline bool CanSeedFirstProduct(float weight, float bias)
    {
        // 正规偏置或 +0 会消除首乘负零的差异。次正规、-0 和非有限偏置走原路径。
        uint32_t bits;
        __builtin_memcpy(&bits, &bias, sizeof(bits));
        const uint32_t exponent = bits & DwBits::kFloatExponent;
        return NonFiniteShiftedBits(weight) == 0 &&
               (bits == 0 || (exponent != 0 && exponent != DwBits::kFloatExponent));
    }

    template <int K = 3>
    __aicore__ inline void AccumulateAlternateStoreNonFiniteTap(const LocalTensor<T>& values, uint32_t weightBits,
                                                                const Tile& t, int64_t kh, int64_t kw,
                                                                const LocalTensor<float>& sum)
    {
        // 题面 NumPy 参考显式补零；0 与任一非有限权重相乘都会产生 NaN。
        float weight;
        __builtin_memcpy(&weight, &weightBits, sizeof(weight));
        const auto rows = depthwise::ClipContiguous(depthwise::Coordinate(t.oh, 1, kh, 1, d.pad), d.h, t.rows);
        const auto cols = depthwise::ClipContiguous(depthwise::Coordinate(0, 1, kw, 1, d.pad), d.w, t.count);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        const uint32_t quietNaNBits = DwBits::kQuietNanBits;
        float quietNaN;
        __builtin_memcpy(&quietNaN, &quietNaNBits, sizeof(quietNaN));
        for (uint32_t row = 0; row < t.rows; ++row) {
            const uint32_t base = row * t.stride;
            if (row < rows.begin || row >= rows.end) {
                for (uint32_t col = 0; col < t.count; ++col)
                    sum.SetValue(base + col, quietNaN);
                continue;
            }
            for (uint32_t col = 0; col < cols.begin; ++col)
                sum.SetValue(base + col, quietNaN);
            for (uint32_t col = cols.end; col < t.count; ++col)
                sum.SetValue(base + col, quietNaN);
            for (uint32_t column = cols.begin; column < cols.end; ++column) {
                const uint32_t index = row * t.stride + column;
                const float product = ToFloatNoSat(values.GetValue(index)) * weight;
                sum.SetValue(index, sum.GetValue(index) + product);
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
    }

    template <uint32_t channelBlock, bool exactInput = false>
    __aicore__ inline void TransposeChannels(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                             int64_t plane, int64_t first = 0, int64_t last = 0)
    {
        if constexpr (channelBlock == 8) {
            const int64_t active = exactInput ? last : plane;
            for (int64_t base = first; base < active;) {
                const uint8_t repeats = static_cast<uint8_t>(Min((active - base) / 16, 255));
                uint64_t source[16], target[16];
                for (int i = 0; i < 16; ++i) {
                    source[i] = (uint64_t)src[(i % 8) * plane + base + (i / 8) * 8].GetPhyAddr();
                    target[i] = (uint64_t)dst[(base + i / 2 + (i % 2) * 8) * 8].GetPhyAddr();
                }
                TransDataTo5HDParams params{false, false, repeats, static_cast<uint16_t>(repeats == 1 ? 0 : 16),
                                            static_cast<uint16_t>(repeats == 1 ? 0 : 2)};
                TransDataTo5HD<float>(target, source, params);
                base += int64_t(repeats) * 16;
            }
            PipeBarrier<PIPE_V>();
            return;
        }
        for (int64_t base = 0; base < plane;) {
            const uint8_t repeats = static_cast<uint8_t>(Min((plane - base) / 8, 255));
            uint64_t source[16], target[16];
            for (int i = 0; i < 16; ++i) {
                source[i] = (uint64_t)src[i * plane + base].GetPhyAddr();
                target[i] = (uint64_t)dst[base * 16 + i * 8].GetPhyAddr();
            }
            TransDataTo5HDParams params{false, false, repeats, static_cast<uint16_t>(repeats == 1 ? 0 : 16),
                                        static_cast<uint16_t>(repeats == 1 ? 0 : 1)};
            TransDataTo5HD<float>(target, source, params);
            base += int64_t(repeats) * 8;
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline int64_t Min(int64_t a, int64_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ inline void PrepareIndices(const Tile& t, int64_t sampleBytes)
    {
        if (cachedStart == t.start && cachedCount == t.count && cachedBytes == sampleBytes)
            return;
        auto pattern = patternBuffer.Get<float>();
        auto temporary = productBuffer.Get<float>();
        auto offsets = indexBuffer.Get<uint32_t>();
        auto signedOffsets = indexBuffer.Get<int32_t>();
        const uint32_t length = static_cast<uint32_t>(d.tileRows) * t.stride;
        const uint32_t zeroOffset = static_cast<uint32_t>(d.tileWidth * sampleBytes);
        Duplicate(offsets, zeroOffset, static_cast<uint32_t>(d.kw * indexStride));
        CreateVecIndex(pattern, 0.0f, length);
        PipeBarrier<PIPE_V>();
        MulsF32Normal(pattern, pattern, static_cast<float>(d.stride * sampleBytes), length);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < uint32_t(d.tileRows); ++r) {
            const int64_t correction = int64_t(r) * (rawStride - int64_t(t.stride) * d.stride) * sampleBytes;
            AddsF32Normal(pattern[r * t.stride], pattern[r * t.stride], static_cast<float>(correction), t.stride);
        }
        PipeBarrier<PIPE_V>();
        validColumns = 0;
        uint32_t edgeRanges[15];
        uint32_t edgeColumns = 0;
        for (int64_t kw = 0; kw < d.kw; ++kw) {
            const auto cols = depthwise::ClipStrided(depthwise::Coordinate(t.start, d.stride, kw, d.dilation, d.pad),
                                                     d.w, t.count, d.stride);
            if (cols.begin == cols.end)
                continue;
            const uint32_t bit = uint32_t(1) << kw;
            validColumns |= bit;
            if (cols.begin || cols.end != t.stride) {
                edgeRanges[kw] = cols.begin | (cols.end << 16);
                edgeColumns |= bit;
            }
            const int64_t shift = (int64_t(cols.input) - int64_t(cols.begin) * d.stride) * sampleBytes;
            AddsF32Normal(temporary, pattern, static_cast<float>(shift), length);
            PipeBarrier<PIPE_V>();
            Cast(signedOffsets[kw * indexStride], temporary, RoundMode::CAST_RINT, length);
            PipeBarrier<PIPE_V>();
        }
        if (edgeColumns) {
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            for (int64_t kw = 0; kw < d.kw; ++kw) {
                if (!(edgeColumns & (uint32_t(1) << kw)))
                    continue;
                const uint32_t begin = edgeRanges[kw] & DwBits::kFull16;
                const uint32_t end = edgeRanges[kw] >> 16;
                for (uint32_t r = 0; r < uint32_t(d.tileRows); ++r) {
                    const int64_t base = kw * indexStride + r * t.stride;
                    for (uint32_t i = 0; i < begin; ++i)
                        offsets.SetValue(base + i, zeroOffset);
                    for (uint32_t i = end; i < t.stride; ++i)
                        offsets.SetValue(base + i, zeroOffset);
                }
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        }
        cachedStart = t.start;
        cachedCount = t.count;
        cachedBytes = sampleBytes;
    }

    template <typename U> __aicore__ inline void Accumulate(const LocalTensor<U>& value, U weight, uint32_t length)
    {
        auto sum = sumBuffer.Get<float>();
        if constexpr (sizeof(T) == 2) {
            Axpy(sum, value, weight, static_cast<int32_t>(length));
        } else {
            auto product = productBuffer.Get<float>();
            MulsF32Normal(product, value, weight, length);
            PipeBarrier<PIPE_V>();
            AddF32Normal(sum, sum, product, length);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool NextDirectTap(const Tile& t, DirectCursor& cursor, DirectTap& tap)
    {
        while (cursor.kh < d.kh) {
            if (cursor.kw == 0) {
                const auto rows = depthwise::ClipContiguous(
                    depthwise::Coordinate(t.oh, 1, cursor.kh, d.dilation, d.pad), d.h, t.rows);
                if (rows.begin == rows.end) {
                    ++cursor.kh;
                    continue;
                }
                cursor.first = rows.begin;
                cursor.last = rows.end;
                cursor.inputRow = rows.input;
            }
            const int64_t kh = cursor.kh, kw = cursor.kw;
            if (++cursor.kw == d.kw) {
                cursor.kw = 0;
                ++cursor.kh;
            }
            const auto cols =
                depthwise::ClipContiguous(depthwise::Coordinate(t.start, 1, kw, d.dilation, d.pad), d.w, t.count);
            if (cols.begin == cols.end)
                continue;
            tap.first = cursor.first;
            tap.last = cursor.last;
            tap.inputRow = cursor.inputRow;
            tap.left = cols.begin;
            tap.right = cols.end;
            tap.inputCol = cols.input;
            tap.weight = wGm.GetValue(t.c * d.kh * d.kw + kh * d.kw + kw);
            return true;
        }
        return false;
    }

    template <uint8_t eventId>
    __aicore__ inline void LoadDirect(const LocalTensor<T>& raw, const Tile& t, const DirectTap& tap)
    {
        constexpr int64_t blockElements = 32 / sizeof(T);
        const int64_t offset = tap.left / blockElements * blockElements;
        const int64_t aligned = (tap.right - offset + blockElements - 1) / blockElements * blockElements;
        const auto rightPad =
            static_cast<uint8_t>((blockElements - (tap.right - offset) % blockElements) % blockElements);
        if (offset == 0 && aligned == t.stride) {
            if (tap.first)
                Duplicate(raw, static_cast<T>(0), tap.first * t.stride);
            if (tap.last < t.rows)
                Duplicate(raw[tap.last * t.stride], static_cast<T>(0), (t.rows - tap.last) * t.stride);
        } else
            Duplicate(raw, static_cast<T>(0), t.length);
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
        DataCopyExtParams copy{static_cast<uint16_t>(tap.last - tap.first),
                               static_cast<uint32_t>((tap.right - tap.left) * sizeof(T)),
                               static_cast<uint32_t>((d.w - (tap.right - tap.left)) * sizeof(T)),
                               static_cast<uint32_t>((t.stride - aligned) * sizeof(T) / 32), 0};
        DataCopyPadExtParams<T> padding{true, static_cast<uint8_t>(tap.left - offset), rightPad, static_cast<T>(0)};
        DataCopyPad(raw[tap.first * t.stride + offset], xGm[t.nc * d.h * d.w + tap.inputRow * d.w + tap.inputCol], copy,
                    padding);
        SetFlag<HardEvent::MTE2_V>(eventId);
    }

    template <typename U>
    __aicore__ inline void AccumulateClippedNonFinite(const LocalTensor<U>& input, uint32_t weightBits,
                                                      const depthwise::ContiguousRange& rows,
                                                      const depthwise::ContiguousRange& cols, uint32_t inputPitch,
                                                      uint32_t outputPitch, uint64_t step)
    {
        if (rows.begin == rows.end || cols.begin == cols.end)
            return;
        float weight;
        __builtin_memcpy(&weight, &weightBits, sizeof(weight));
        auto sum = sumBuffer.Get<float>();
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        for (uint32_t row = rows.begin; row < rows.end; ++row) {
            uint64_t source = row * inputPitch + cols.input;
            for (uint32_t column = cols.begin; column < cols.end; ++column) {
                const uint32_t target = row * outputPitch + column;
                const float product = static_cast<float>(input.GetValue(source)) * weight;
                sum.SetValue(target, sum.GetValue(target) + product);
                source += step;
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
    }

    template <uint8_t eventId, bool RepairPadding>
    __aicore__ inline void ConsumeDirect(const LocalTensor<T>& raw, const Tile& t, const DirectTap& tap)
    {
        WaitFlag<HardEvent::MTE2_V>(eventId);
        if constexpr (RepairPadding) {
            const uint32_t bits = NonFiniteShiftedBits(tap.weight);
            if (bits != 0) {
                AccumulateClippedNonFinite(raw, bits, {tap.first, tap.last, 0}, {tap.left, tap.right, tap.left},
                                           t.stride, t.stride, 1);
                return;
            }
        }
        Accumulate(raw, tap.weight, t.length);
    }

    template <bool RepairPadding> __aicore__ inline void DirectConvolution(const Tile& t)
    {
        auto raw0 = rawBuffer.Get<T>(), raw1 = nextRawBuffer.Get<T>();
        DirectCursor cursor{};
        DirectTap current{}, next{};
        if (!NextDirectTap(t, cursor, current))
            return;
        LoadDirect<0>(raw0, t, current);
        bool hasNext = NextDirectTap(t, cursor, next);
        while (hasNext) {
            LoadDirect<1>(raw1, t, next);
            ConsumeDirect<0, RepairPadding>(raw0, t, current);
            if (!NextDirectTap(t, cursor, current)) {
                ConsumeDirect<1, RepairPadding>(raw1, t, next);
                return;
            }
            LoadDirect<0>(raw0, t, current);
            ConsumeDirect<1, RepairPadding>(raw1, t, next);
            hasNext = NextDirectTap(t, cursor, next);
        }
        ConsumeDirect<0, RepairPadding>(raw0, t, current);
    }

    struct CachedRow {
        int64_t kh;
        depthwise::ContiguousRange rows;
    };

    __aicore__ inline bool NextCachedRow(const Tile& t, int64_t& kh, CachedRow& next)
    {
        while (kh < d.kh) {
            const int64_t tap = kh++;
            const auto rows = depthwise::ClipStrided(depthwise::Coordinate(t.oh, d.stride, tap, d.dilation, d.pad), d.h,
                                                     t.rows, d.stride);
            if (rows.begin == rows.end)
                continue;
            next = {tap, rows};
            return true;
        }
        return false;
    }

    template <uint8_t eventId>
    __aicore__ inline void LoadCachedRows(const LocalTensor<T>& raw, const Tile& t, const CachedRow& next)
    {
        constexpr uint32_t blockElements = 32 / sizeof(T);
        const uint32_t alignedWidth = (d.w + blockElements - 1) / blockElements * blockElements;
        const auto rows = next.rows;
        Duplicate(raw, static_cast<T>(0), static_cast<uint32_t>(rawStride) * t.rows);
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
        const uint32_t sourceStride =
            rows.end - rows.begin > 1 ? static_cast<uint32_t>((d.stride - 1) * d.w * sizeof(T)) : 0;
        DataCopyExtParams copy{static_cast<uint16_t>(rows.end - rows.begin), static_cast<uint32_t>(d.w * sizeof(T)),
                               sourceStride, static_cast<uint32_t>((rawStride - alignedWidth) * sizeof(T) / 32), 0};
        DataCopyPadExtParams<T> padding{true, 0, static_cast<uint8_t>(alignedWidth - d.w), static_cast<T>(0)};
        DataCopyPad(raw[rows.begin * rawStride], xGm[t.nc * d.h * d.w + rows.input * d.w], copy, padding);
        SetFlag<HardEvent::MTE2_V>(eventId);
    }

    template <typename U, uint8_t eventId, bool RepairPadding>
    __aicore__ inline void ConsumeCachedRows(const LocalTensor<T>& raw, const Tile& t, int64_t kh)
    {
        WaitFlag<HardEvent::MTE2_V>(eventId);
        LocalTensor<U> cache;
        if constexpr (sizeof(U) == sizeof(T)) {
            cache = raw;
        } else {
            cache = valueBuffer.Get<U>();
            Cast(cache, raw, RoundMode::CAST_NONE, static_cast<uint32_t>(rawStride) * t.rows);
            PipeBarrier<PIPE_V>();
        }
        auto gathered = gatherBuffer.Get<U>();
        auto offsets = indexBuffer.Get<uint32_t>();
        for (int64_t kw = 0; kw < d.kw; ++kw) {
            if (!(validColumns & (uint32_t(1) << kw)))
                continue;
            const T stored = wGm.GetValue(t.c * d.kh * d.kw + kh * d.kw + kw);
            if constexpr (RepairPadding) {
                const uint32_t bits = NonFiniteShiftedBits(stored);
                if (bits != 0) {
                    const auto rows = depthwise::ClipStrided(
                        depthwise::Coordinate(t.oh, d.stride, kh, d.dilation, d.pad), d.h, t.rows, d.stride);
                    const auto cols = depthwise::ClipStrided(
                        depthwise::Coordinate(t.start, d.stride, kw, d.dilation, d.pad), d.w, t.count, d.stride);
                    AccumulateClippedNonFinite(raw, bits, rows, cols, static_cast<uint32_t>(rawStride), t.stride,
                                               d.stride);
                    continue;
                }
            }
            const U weight = static_cast<U>(stored);
            if (d.stride == 1 && t.stride == rawStride && t.count <= d.w &&
                depthwise::Coordinate(t.start, 1, kw, d.dilation, d.pad) == 0) {
                Accumulate(cache, weight, t.length);
            } else {
                Gather(gathered, cache, offsets[kw * indexStride], 0, t.length);
                PipeBarrier<PIPE_V>();
                Accumulate(gathered, weight, t.length);
            }
        }
    }

    template <typename U, bool RepairPadding> __aicore__ inline void CachedConvolution(const Tile& t)
    {
        if (validColumns == 0)
            return;
        const auto raw0 = rawBuffer.Get<T>();
        LocalTensor<T> raw1;
        if constexpr (sizeof(T) == 4)
            raw1 = valueBuffer.Get<T>();
        else
            raw1 = nextRawBuffer.Get<T>();
        int64_t kh = 0;
        CachedRow current{}, next{};
        if (!NextCachedRow(t, kh, current))
            return;
        LoadCachedRows<0>(raw0, t, current);
        while (NextCachedRow(t, kh, next)) {
            LoadCachedRows<1>(raw1, t, next);
            ConsumeCachedRows<U, 0, RepairPadding>(raw0, t, current.kh);
            if (!NextCachedRow(t, kh, current)) {
                ConsumeCachedRows<U, 1, RepairPadding>(raw1, t, next.kh);
                return;
            }
            LoadCachedRows<0>(raw0, t, current);
            ConsumeCachedRows<U, 1, RepairPadding>(raw1, t, next.kh);
        }
        ConsumeCachedRows<U, 0, RepairPadding>(raw0, t, current.kh);
    }

    template <bool RepairPadding> __aicore__ inline void ScalarConvolution(const Tile& t)
    {
        auto gathered = gatherBuffer.Get<float>();
        auto sum = sumBuffer.Get<float>();
        for (int64_t kh = 0; kh < d.kh; ++kh)
            for (int64_t kw = 0; kw < d.kw; ++kw) {
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);
                const T stored = wGm.GetValue(t.c * d.kh * d.kw + kh * d.kw + kw);
                for (uint32_t r = 0; r < t.rows; ++r) {
                    const auto ih = depthwise::Coordinate(t.oh + r, d.stride, kh, d.dilation, d.pad);
                    for (uint32_t i = 0; i < t.stride; ++i) {
                        const auto iw = depthwise::Coordinate(t.start + i, d.stride, kw, d.dilation, d.pad);
                        const bool valid = i < t.count && ih < uint64_t(d.h) && iw < uint64_t(d.w);
                        gathered.SetValue(r * t.stride + i,
                                          valid ? static_cast<float>(xGm.GetValue(t.nc * d.h * d.w + ih * d.w + iw))
                                                : 0.0f);
                    }
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                if constexpr (RepairPadding) {
                    const uint32_t bits = NonFiniteShiftedBits(stored);
                    if (bits != 0) {
                        const auto rows = depthwise::ClipStrided(
                            depthwise::Coordinate(t.oh, d.stride, kh, d.dilation, d.pad), d.h, t.rows, d.stride);
                        auto cols = depthwise::ClipStrided(
                            depthwise::Coordinate(t.start, d.stride, kw, d.dilation, d.pad), d.w, t.count, d.stride);
                        // gathered 已与输出位置对齐，不再按 GM 采样步长跨列。
                        cols.input = cols.begin;
                        AccumulateClippedNonFinite(gathered, bits, rows, cols, t.stride, t.stride, 1);
                        continue;
                    }
                }
                Accumulate(gathered, static_cast<float>(stored), t.length);
            }
    }

    template <bool Deferred = false, bool TiledWidth = false>
    __aicore__ inline void WriteTile(const Tile& t, bool previousStore = false)
    {
        static_assert(!Deferred || sizeof(T) == 2, "Deferred writes require a separate cast buffer");
        auto sum = sumBuffer.Get<float>();
        constexpr uint32_t blockElements = 32 / sizeof(T);
        const uint32_t aligned = (t.count + blockElements - 1) / blockElements * blockElements;
        DataCopyExtParams copy{static_cast<uint16_t>(t.rows), static_cast<uint32_t>(t.count * sizeof(T)),
                               static_cast<uint32_t>((t.stride - aligned) * sizeof(T) / 32),
                               TiledWidth ? static_cast<uint32_t>((d.ow - t.count) * sizeof(T)) : 0, 0};
        if constexpr (sizeof(T) == 2) {
            auto out = outBuffer.Get<T>();
            if constexpr (Deferred) {
                if (previousStore)
                    WaitFlag<HardEvent::MTE3_V>(0);
            }
            Cast(out, sum, RoundMode::CAST_RINT, t.length);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[t.nc * d.oh * d.ow + t.oh * d.ow + t.start], out, copy);
        } else {
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[t.nc * d.oh * d.ow + t.oh * d.ow + t.start], sum, copy);
        }
        SetFlag<HardEvent::MTE3_V>(0);
        if constexpr (!Deferred)
            WaitFlag<HardEvent::MTE3_V>(0);
    }

  private:
    // 使用显式Level-0常态掩码分块替代Level-2计数模式，规避CANN 9.0.0 mssanitizer解析非64对齐count时的误报并保持向量行为一致。
    __aicore__ inline void AddScalarSafe(const LocalTensor<float>& dst, const LocalTensor<float>& src, float scalar,
                                         uint32_t count)
    {
        const UnaryRepeatParams rep{1, 1, 8, 8};
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint32_t full = (count - offset) / 64;
            const uint8_t step = static_cast<uint8_t>(full > 255 ? 255 : full);
            Adds(dst[offset], src[offset], scalar, uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            Adds(dst[offset], src[offset], scalar, static_cast<uint64_t>(count - offset), uint8_t(1), rep);
        }
        if (count > 0)
            ResetMask();
    }

    __aicore__ inline void MulScalarSafe(const LocalTensor<float>& dst, const LocalTensor<float>& src, float scalar,
                                         uint32_t count)
    {
        const UnaryRepeatParams rep{1, 1, 8, 8};
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint32_t full = (count - offset) / 64;
            const uint8_t step = static_cast<uint8_t>(full > 255 ? 255 : full);
            Muls(dst[offset], src[offset], scalar, uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            Muls(dst[offset], src[offset], scalar, static_cast<uint64_t>(count - offset), uint8_t(1), rep);
        }
        if (count > 0)
            ResetMask();
    }

    __aicore__ inline void PreloadHalfWb(int64_t taps, LocalTensor<T>& wUb, LocalTensor<float>& bUb)
    {
        if constexpr (sizeof(T) == 2) {
            const uint32_t wTotal = static_cast<uint32_t>(d.c * taps);
            const uint32_t wAligned = (wTotal + 15) / 16 * 16;
            const uint8_t wPad = static_cast<uint8_t>(wAligned - wTotal);
            wUb = indexBuffer.Get<T>();
            DataCopyPad(wUb, wGm, DataCopyExtParams{1, static_cast<uint32_t>(wTotal * sizeof(half)), 0, 0, 0},
                        DataCopyPadExtParams<T>{wPad != 0, 0, wPad, static_cast<T>(0)});
            if (d.hasBias) {
                const uint32_t bTotal = static_cast<uint32_t>(d.c);
                const uint8_t bPad = static_cast<uint8_t>((8 - bTotal % 8) % 8);
                bUb = gatherBuffer.Get<float>();
                DataCopyPad(bUb, bGm, DataCopyExtParams{1, static_cast<uint32_t>(bTotal * sizeof(float)), 0, 0, 0},
                            DataCopyPadExtParams<float>{bPad != 0, 0, bPad, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }

    __aicore__ inline void PreloadFloatWb(int64_t taps, LocalTensor<float>& wUb, LocalTensor<float>& bUb)
    {
        const uint32_t wTotal = static_cast<uint32_t>(d.c * taps);
        const uint32_t wAligned = (wTotal + 7) / 8 * 8;
        const uint8_t wPad = static_cast<uint8_t>(wAligned - wTotal);
        pipe.InitBuffer(indexBuffer, wAligned * sizeof(float));
        wUb = indexBuffer.Get<float>();
        DataCopyPad(wUb, wGm, DataCopyExtParams{1, static_cast<uint32_t>(wTotal * sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{wPad != 0, 0, wPad, 0.0f});
        if (d.hasBias) {
            const uint32_t bTotal = static_cast<uint32_t>(d.c);
            const uint32_t bAligned = (bTotal + 7) / 8 * 8;
            const uint8_t bPad = static_cast<uint8_t>(bAligned - bTotal);
            pipe.InitBuffer(gatherBuffer, bAligned * sizeof(float));
            bUb = gatherBuffer.Get<float>();
            DataCopyPad(bUb, bGm, DataCopyExtParams{1, static_cast<uint32_t>(bTotal * sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{bPad != 0, 0, bPad, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
    }

    template <int K = 3>
    __aicore__ inline void ClearBulkHorizontalHaloGen(const LocalTensor<T>& input, const Tile& t, int64_t window)
    {
        constexpr uint32_t pad = static_cast<uint32_t>((K - 1) / 2);
        if constexpr (pad == 0)
            return;
        constexpr uint32_t rowsPerRepeat = 8;
        constexpr uint32_t blockElements = 32 / sizeof(T);
        const uint32_t rows = t.rows + static_cast<uint32_t>(K - 1);
        const uint32_t rowBlocks = t.stride / blockElements;
        const auto rowStride = static_cast<uint8_t>(rowBlocks);
        if (8 * rowBlocks <= 255) {
            const auto groupStride = static_cast<uint8_t>(rowsPerRepeat * rowBlocks);
            const auto complete = static_cast<uint8_t>(rows / rowsPerRepeat);
            const auto tail = static_cast<uint8_t>(rows % rowsPerRepeat);
            const uint32_t offset = uint32_t(complete) * rowsPerRepeat * t.stride;
            for (uint32_t s = 1; s <= pad; ++s) {
                const uint64_t singleLeft = (1ULL << s) - 1ULL;
                const uint64_t singleRight = singleLeft << (blockElements - s);
                const auto left = input[(pad - s) * window];
                const auto right = input[(pad + s) * window + t.stride - blockElements];
                if (complete) {
                    if constexpr (sizeof(T) == 2) {
                        const uint64_t lNib = singleLeft * DwBits::kRepeatEvery16Bits;
                        const uint64_t rNib = singleRight * DwBits::kRepeatEvery16Bits;
                        uint64_t firstLane[2] = {lNib, lNib};
                        uint64_t lastLane[2] = {rNib, rNib};
                        Duplicate(left, static_cast<T>(0), firstLane, complete, rowStride, groupStride);
                        Duplicate(right, static_cast<T>(0), lastLane, complete, rowStride, groupStride);
                    } else {
                        const uint64_t lByte = singleLeft * DwBits::kRepeatEveryByte;
                        const uint64_t rByte = singleRight * DwBits::kRepeatEveryByte;
                        uint64_t firstLane[2] = {lByte, 0ULL};
                        uint64_t lastLane[2] = {rByte, 0ULL};
                        Duplicate(left, static_cast<T>(0), firstLane, complete, rowStride, groupStride);
                        Duplicate(right, static_cast<T>(0), lastLane, complete, rowStride, groupStride);
                    }
                }
                if (tail) {
                    uint64_t firstLane[2] = {singleLeft, 0ULL};
                    uint64_t lastLane[2] = {singleRight, 0ULL};
                    Duplicate(left[offset], static_cast<T>(0), firstLane, tail, 1, rowStride);
                    Duplicate(right[offset], static_cast<T>(0), lastLane, tail, 1, rowStride);
                }
            }
        } else {
            for (uint32_t s = 1; s <= pad; ++s) {
                const uint64_t singleLeft = (1ULL << s) - 1ULL;
                const uint64_t singleRight = singleLeft << (blockElements - s);
                const auto left = input[(pad - s) * window];
                const auto right = input[(pad + s) * window + t.stride - blockElements];
                uint64_t firstLane[2] = {singleLeft, 0ULL};
                uint64_t lastLane[2] = {singleRight, 0ULL};
                Duplicate(left, static_cast<T>(0), firstLane, static_cast<uint8_t>(rows), 1, rowStride);
                Duplicate(right, static_cast<T>(0), lastLane, static_cast<uint8_t>(rows), 1, rowStride);
            }
        }
    }

    __aicore__ inline bool AccumulateAlternateStoreMaskRegionWb(const LocalTensor<T>& input, const Tile& tile,
                                                                int64_t window, const LocalTensor<float>& sum,
                                                                const float weights[9], uint32_t nonFinite)
    {
        if constexpr (sizeof(T) == 4) {
            if (nonFinite != 0)
                return false;
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, tile.length);
            const UnaryRepeatParams repeat{1, 1, 8, 8};
            for (int64_t kh = 0; kh < 3; ++kh)
                for (int64_t kw = 0; kw < 3; ++kw) {
                    Axpy<float, float, false>(sum, input[kw * window + kh * tile.stride], weights[kh * 3 + kw],
                                              uint64_t(MASK_PLACEHOLDER), 1, repeat);
                    PipeBarrier<PIPE_V>();
                }
            SetMaskNorm();
            ResetMask();
            return true;
        }
        return false;
    }

    __aicore__ inline bool AccumulateSeededStoreMaskRegionWb(const LocalTensor<T>& input, const Tile& tile,
                                                             int64_t window, const LocalTensor<float>& sum, float bias,
                                                             const float weights[9], uint32_t nonFinite)
    {
        if constexpr (sizeof(T) == 4) {
            if (nonFinite != 0)
                return false;
            const bool seeded = CanSeedFirstProduct(weights[0], bias);
            if (seeded)
                MulScalarSafe(sum, input, weights[0], static_cast<uint32_t>(tile.length));
            else
                Duplicate(sum, 0.0f, tile.length);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, tile.length);
            const UnaryRepeatParams repeat{1, 1, 8, 8};
            for (int64_t kh = 0; kh < 3; ++kh)
                for (int64_t kw = 0; kw < 3; ++kw) {
                    if (seeded && kh == 0 && kw == 0)
                        continue;
                    Axpy<float, float, false>(sum, input[kw * window + kh * tile.stride], weights[kh * 3 + kw],
                                              uint64_t(MASK_PLACEHOLDER), 1, repeat);
                    PipeBarrier<PIPE_V>();
                }
            SetMaskNorm();
            ResetMask();
            return true;
        }
        return false;
    }

    template <bool TiledWidth>
    __aicore__ inline void AccumulatePipelinedTailNonFinite(const LocalTensor<T>& values, uint32_t bits, const Tile& t,
                                                            int64_t kh, int64_t kw, const LocalTensor<float>& sum)
    {
        const auto rows = depthwise::ClipContiguous(depthwise::Coordinate(t.oh, 1, kh, d.dilation, d.pad), d.h, t.rows);
        const auto cols = depthwise::ClipContiguous(
            depthwise::Coordinate(TiledWidth ? t.start : 0, 1, kw, d.dilation, d.pad), d.w, t.count);
        // 题面参考显式补零：0 与非有限权重相乘必为 quietNaN；有效区使用 ToFloatNoSat 保留 half ±Inf
        const uint32_t quietNaNBits = DwBits::kQuietNanBits;
        float quietNaN;
        __builtin_memcpy(&quietNaN, &quietNaNBits, sizeof(quietNaN));
        float weight;
        __builtin_memcpy(&weight, &bits, sizeof(weight));
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        for (uint32_t row = 0; row < t.rows; ++row) {
            const uint32_t base = row * t.stride;
            if (row < rows.begin || row >= rows.end) {
                for (uint32_t col = 0; col < t.count; ++col)
                    sum.SetValue(base + col, quietNaN);
                continue;
            }
            for (uint32_t col = 0; col < cols.begin; ++col)
                sum.SetValue(base + col, quietNaN);
            for (uint32_t col = cols.end; col < t.count; ++col)
                sum.SetValue(base + col, quietNaN);
            for (uint32_t col = cols.begin; col < cols.end; ++col) {
                const uint32_t i = base + col;
                const volatile float product = ToFloatNoSat(values.GetValue(i)) * weight;
                sum.SetValue(i, sum.GetValue(i) + product);
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
    }

    template <bool TiledWidth, bool DoubleBuf>
    __aicore__ inline void LoadPipelinedTailWindows(const LocalTensor<T>& raw, const Tile& t, int64_t window,
                                                    uint8_t slot = 0)
    {
        constexpr uint32_t block = 32 / sizeof(T);
        const uint8_t zeroEvt = DoubleBuf ? static_cast<uint8_t>(slot + 2) : 0;
        if constexpr (DoubleBuf) {
            WaitFlag<HardEvent::V_MTE2>(slot);
        }
        const uint32_t inputRows = static_cast<uint32_t>(t.rows + (d.kh - 1) * d.dilation);
        const auto rows = depthwise::ClipContiguous(depthwise::Coordinate(t.oh, 1, 0, 1, d.pad), d.h, inputRows);
        const uint32_t validRows = rows.end - rows.begin;
        if (validRows == 0) {
            for (int64_t kw = 0; kw < d.kw; ++kw) {
                Duplicate(raw[kw * window], static_cast<T>(0), inputRows * t.stride);
            }
            SetFlag<HardEvent::V_MTE2>(zeroEvt);
            WaitFlag<HardEvent::V_MTE2>(zeroEvt);
            SetFlag<HardEvent::MTE2_V>(slot);
            return;
        }
        bool didZero = false;
        for (int64_t kw = 0; kw < d.kw; ++kw) {
            auto input = raw[kw * window];
            const auto cols = depthwise::ClipContiguous(
                depthwise::Coordinate(TiledWidth ? t.start : 0, 1, kw, d.dilation, d.pad), d.w, t.count);
            if (cols.begin == cols.end) {
                Duplicate(input, static_cast<T>(0), inputRows * t.stride);
                didZero = true;
                continue;
            }
            if (rows.begin > 0) {
                Duplicate(input, static_cast<T>(0), rows.begin * t.stride);
                didZero = true;
            }
            if (rows.end < inputRows) {
                Duplicate(input[rows.end * t.stride], static_cast<T>(0), (inputRows - rows.end) * t.stride);
                didZero = true;
            }
            const uint32_t leftBlocks = cols.begin / block * block;
            const uint32_t dmaEnd = (cols.end + block - 1) / block * block;
            if (leftBlocks > 0 || dmaEnd < t.stride) {
                Duplicate(input[rows.begin * t.stride], static_cast<T>(0), validRows * t.stride);
                didZero = true;
            }
        }
        if (didZero || !DoubleBuf) {
            SetFlag<HardEvent::V_MTE2>(zeroEvt);
            WaitFlag<HardEvent::V_MTE2>(zeroEvt);
        }
        for (int64_t kw = 0; kw < d.kw; ++kw) {
            const auto cols = depthwise::ClipContiguous(
                depthwise::Coordinate(TiledWidth ? t.start : 0, 1, kw, d.dilation, d.pad), d.w, t.count);
            const uint32_t width = cols.end - cols.begin;
            if (width == 0)
                continue;
            const uint32_t leftBlocks = cols.begin / block * block;
            const uint32_t leftRem = cols.begin - leftBlocks;
            const uint32_t dmaEnd = (cols.end + block - 1) / block * block;
            const uint32_t rightRem = dmaEnd - cols.end;
            const uint32_t dstSpan = dmaEnd - leftBlocks;
            const uint32_t dstGapBlocks = (t.stride - dstSpan) / block;
            const DataCopyExtParams copy{static_cast<uint16_t>(validRows), static_cast<uint32_t>(width * sizeof(T)),
                                         static_cast<uint32_t>((d.w - width) * sizeof(T)), dstGapBlocks, 0};
            const DataCopyPadExtParams<T> pad{leftRem != 0 || rightRem != 0, static_cast<uint8_t>(leftRem),
                                              static_cast<uint8_t>(rightRem), static_cast<T>(0)};
            DataCopyPad(raw[kw * window + rows.begin * t.stride + leftBlocks],
                        xGm[(t.nc * d.h + rows.input) * d.w + cols.input], copy, pad);
        }
        SetFlag<HardEvent::MTE2_V>(slot);
    }

    template <bool TiledWidth>
    __aicore__ inline Tile MakeTailWindowGenTile(uint64_t task, uint64_t ncTasks, uint64_t groups, int64_t rowGroups,
                                                 int64_t columns, uint32_t pitch)
    {
        Tile t{};
        const uint64_t c = task / ncTasks;
        const uint64_t rem = task % ncTasks;
        const uint64_t batch = rem / groups;
        const uint64_t grp = rem % groups;
        t.nc = static_cast<int64_t>(batch * d.c + c);
        t.c = static_cast<int64_t>(c);
        if constexpr (TiledWidth) {
            constexpr uint32_t block = 32 / sizeof(T);
            t.oh = (grp / columns) * d.tileRows;
            t.start = (grp % columns) * pitch;
            t.count = static_cast<uint32_t>(Min(d.ow - t.start, pitch));
            t.stride = (t.count + block - 1) / block * block;
        } else {
            (void)rowGroups;
            t.oh = static_cast<int64_t>(grp) * d.tileRows;
            t.count = static_cast<uint32_t>(d.ow);
            t.stride = pitch;
        }
        t.rows = static_cast<uint32_t>(Min(d.oh - t.oh, d.tileRows));
        t.length = t.rows * t.stride;
        return t;
    }

    template <bool TiledWidth>
    __aicore__ inline void WriteTailGenSlot(const Tile& t, const LocalTensor<float>& sumSlot,
                                            const LocalTensor<T>& outSlot, uint8_t eventId, bool doubleBuf)
    {
        constexpr uint32_t blockElements = 32 / sizeof(T);
        const uint32_t aligned = (t.count + blockElements - 1) / blockElements * blockElements;
        const bool coalesce1D = (!TiledWidth && t.count == t.stride);
        DataCopyExtParams copy =
            coalesce1D ? DataCopyExtParams{1, static_cast<uint32_t>(t.rows * t.count * sizeof(T)), 0, 0, 0}
                       : DataCopyExtParams{static_cast<uint16_t>(t.rows), static_cast<uint32_t>(t.count * sizeof(T)),
                                           static_cast<uint32_t>((t.stride - aligned) * sizeof(T) / 32),
                                           TiledWidth ? static_cast<uint32_t>((d.ow - t.count) * sizeof(T)) : 0, 0};
        if constexpr (sizeof(T) == 2) {
            Cast(outSlot, sumSlot, RoundMode::CAST_RINT, t.length);
            SetFlag<HardEvent::V_MTE3>(eventId);
            WaitFlag<HardEvent::V_MTE3>(eventId);
            DataCopyPad(yGm[t.nc * d.oh * d.ow + t.oh * d.ow + t.start], outSlot, copy);
        } else {
            SetFlag<HardEvent::V_MTE3>(eventId);
            WaitFlag<HardEvent::V_MTE3>(eventId);
            DataCopyPad(yGm[t.nc * d.oh * d.ow + t.oh * d.ow + t.start], sumSlot, copy);
        }
        SetFlag<HardEvent::MTE3_V>(eventId);
        if (!doubleBuf)
            WaitFlag<HardEvent::MTE3_V>(eventId);
    }

    __aicore__ inline void PreloadTailGenWeightsChunk(const LocalTensor<T>& wBuf, const LocalTensor<float>& bBuf,
                                                      int64_t cStart, uint32_t maxWChunks, int64_t cLast, int64_t taps,
                                                      int64_t& cChunkStart, int64_t& cChunkEnd)
    {
        constexpr uint32_t block = 32 / sizeof(T);
        const uint32_t cnt =
            static_cast<uint32_t>(Min(static_cast<int64_t>(maxWChunks), static_cast<int64_t>(cLast + 1) - cStart));
        const uint32_t wElems = cnt * static_cast<uint32_t>(taps);
        const uint32_t wAligned = (wElems + block - 1) / block * block;
        DataCopyPad(
            wBuf, wGm[cStart * taps], DataCopyExtParams{1, static_cast<uint32_t>(wElems * sizeof(T)), 0, 0, 0},
            DataCopyPadExtParams<T>{wAligned != wElems, 0, static_cast<uint8_t>(wAligned - wElems), static_cast<T>(0)});
        if (d.hasBias) {
            const uint32_t bAligned = (cnt + 7) / 8 * 8;
            DataCopyPad(bBuf, bGm[cStart], DataCopyExtParams{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{bAligned != cnt, 0, static_cast<uint8_t>(bAligned - cnt), 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(2);
        WaitFlag<HardEvent::MTE2_S>(2);
        cChunkStart = cStart;
        cChunkEnd = cStart + cnt;
    }

    template <bool TiledWidth, bool DoubleBuf> __aicore__ inline void RunPipelinedTailWindowsImpl()
    {
        constexpr uint32_t block = 32 / sizeof(T);
        const uint32_t pitch = static_cast<uint32_t>(d.layoutWidth);
        const int64_t window = (d.tileRows + (d.kh - 1) * d.dilation) * pitch;
        const uint32_t inSlotBytes = ((static_cast<uint32_t>(d.kw * window) * sizeof(T) + 31) / 32 * 32) + 256;
        pipe.InitBuffer(rawBuffer, inSlotBytes);
        if constexpr (DoubleBuf) {
            pipe.InitBuffer(nextRawBuffer, inSlotBytes);
        }
        const uint32_t sumBytes = (static_cast<uint32_t>(d.tileWidth) * sizeof(float) + 255) / 256 * 256;
        const uint32_t outSlotElems = (static_cast<uint32_t>(d.tileWidth) + 63) / 64 * 64;
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(sumBuffer, sumBytes);
            pipe.InitBuffer(outBuffer, (DoubleBuf ? 2 * outSlotElems : outSlotElems) * sizeof(half));
        } else {
            if constexpr (DoubleBuf) {
                pipe.InitBuffer(sumBuffer, sumBytes);
                pipe.InitBuffer(outBuffer, sumBytes + 256);
            } else {
                pipe.InitBuffer(sumBuffer, sumBytes);
            }
        }
        const int64_t rowGroups = (d.oh - 1) / d.tileRows + 1;
        const int64_t columns = TiledWidth ? d.tilesPerRow : 1;
        const uint64_t groups = static_cast<uint64_t>(TiledWidth ? rowGroups * columns : rowGroups);
        const uint64_t ncTasks = static_cast<uint64_t>(d.n) * groups;
        const uint64_t first = ChannelTaskBoundary(GetBlockIdx());
        const uint64_t last = ChannelTaskBoundary(uint64_t(GetBlockIdx()) + 1);
        if (first >= last)
            return;
        const uint64_t cFirst = first / ncTasks;
        const uint64_t cLast = (last - 1) / ncTasks;
        const uint64_t cSpan = cLast - cFirst + 1;
        const int64_t taps = d.kh * d.kw;
        const uint64_t maxWByBytes = 4096 / (static_cast<uint64_t>(taps) * sizeof(T));
        const uint64_t capChunks = Min(static_cast<int64_t>(cSpan), Min(static_cast<int64_t>(maxWByBytes), 256));
        const uint32_t maxWChunks = static_cast<uint32_t>(capChunks > 0 ? capChunks : 1);
        const uint32_t wBufBytes = ((maxWChunks * static_cast<uint32_t>(taps) + block - 1) / block * block) * sizeof(T);
        pipe.InitBuffer(indexBuffer, wBufBytes);
        if (d.hasBias) {
            const uint32_t bBufBytes = ((maxWChunks + 7) / 8 * 8) * sizeof(float);
            pipe.InitBuffer(gatherBuffer, bBufBytes);
        }
        auto raw0 = rawBuffer.Get<T>();
        auto raw1 = DoubleBuf ? nextRawBuffer.Get<T>() : raw0;
        auto wBuf = indexBuffer.Get<T>();
        LocalTensor<float> bBuf;
        if (d.hasBias)
            bBuf = gatherBuffer.Get<float>();
        auto sum0 = sumBuffer.Get<float>();
        LocalTensor<float> sum1;
        LocalTensor<T> out0, out1;
        if constexpr (sizeof(T) == 2) {
            out0 = outBuffer.Get<T>();
            out1 = DoubleBuf ? out0[outSlotElems] : out0;
            sum1 = sum0;
        } else {
            if constexpr (DoubleBuf) {
                sum1 = outBuffer.Get<float>()[64];
            } else {
                sum1 = sum0;
            }
            out0 = raw0;
            out1 = raw0;
        }
        int64_t cChunkStart = -1, cChunkEnd = -1;
        PreloadTailGenWeightsChunk(wBuf, bBuf, static_cast<int64_t>(cFirst), maxWChunks, static_cast<int64_t>(cLast),
                                   taps, cChunkStart, cChunkEnd);
        int64_t previousChannel = -1;
        T weights[225];
        uint32_t weightBits[225];
        bool allFinite = true;
        float bias = 0.0f;
        Tile cur = MakeTailWindowGenTile<TiledWidth>(first, ncTasks, groups, rowGroups, columns, pitch);
        if constexpr (DoubleBuf) {
            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);
            LoadPipelinedTailWindows<TiledWidth, true>(raw0, cur, window, 0);
        }
        const uint64_t total = last - first;
        for (uint64_t idx = 0; idx < total; ++idx) {
            const uint64_t task = first + idx;
            const uint8_t slot = DoubleBuf ? static_cast<uint8_t>(idx & 1) : 0;
            const uint8_t nextSlot = slot ^ 1;
            Tile next{};
            if constexpr (DoubleBuf) {
                WaitFlag<HardEvent::MTE2_V>(slot);
                if (idx + 1 < total) {
                    next = MakeTailWindowGenTile<TiledWidth>(task + 1, ncTasks, groups, rowGroups, columns, pitch);
                    LoadPipelinedTailWindows<TiledWidth, true>(nextSlot == 0 ? raw0 : raw1, next, window, nextSlot);
                }
            } else {
                LoadPipelinedTailWindows<TiledWidth, false>(raw0, cur, window, 0);
                WaitFlag<HardEvent::MTE2_V>(0);
            }
            if (previousChannel != cur.c) {
                if (cur.c >= cChunkEnd) {
                    SetFlag<HardEvent::S_MTE2>(2);
                    WaitFlag<HardEvent::S_MTE2>(2);
                    PreloadTailGenWeightsChunk(wBuf, bBuf, cur.c, maxWChunks, static_cast<int64_t>(cLast), taps,
                                               cChunkStart, cChunkEnd);
                }
                const int64_t localOff = (cur.c - cChunkStart) * taps;
                uint32_t nfMask = 0;
                for (int64_t tap = 0; tap < taps; ++tap) {
                    weights[tap] = wBuf.GetValue(localOff + tap);
                    weightBits[tap] = NonFiniteShiftedBits(weights[tap]);
                    nfMask |= weightBits[tap];
                }
                allFinite = (nfMask == 0);
                if (d.hasBias)
                    bias = bBuf.GetValue(cur.c - cChunkStart);
                previousChannel = cur.c;
            }
            const auto inputSlot = (DoubleBuf && slot == 1) ? raw1 : raw0;
            const auto sumSlot = (DoubleBuf && sizeof(T) == 4 && slot == 1) ? sum1 : sum0;
            const auto outSlot = (DoubleBuf && sizeof(T) == 2 && slot == 1) ? out1 : out0;
            if constexpr (DoubleBuf && sizeof(T) == 4) {
                if (idx >= 2)
                    WaitFlag<HardEvent::MTE3_V>(slot);
            }
            bool seeded = false;
            const uint32_t sumInitLen = (cur.length + 63U) / 64U * 64U;
            if constexpr (sizeof(T) == 4) {
                seeded = allFinite && d.hasBias && CanSeedFirstProduct(weights[0], bias);
                if (seeded) {
                    if ((cur.length % 64U) != 0U) {
                        Duplicate(sumSlot, 0.0f, sumInitLen);
                        PipeBarrier<PIPE_V>();
                    }
                    if (cur.length % 64 == 0 && cur.length <= 255 * 64) {
                        Muls(sumSlot, inputSlot, weights[0], uint64_t(64), static_cast<uint8_t>(cur.length / 64),
                             UnaryRepeatParams{1, 1, 8, 8});
                    } else {
                        MulScalarSafe(sumSlot, inputSlot, weights[0], cur.length);
                    }
                }
            }
            if (!seeded)
                Duplicate(sumSlot, 0.0f, sumInitLen);
            PipeBarrier<PIPE_V>();
            if (allFinite) {
                SetMaskCount();
                SetVectorMask<T, MaskMode::COUNTER>(0, cur.length);
                const UnaryRepeatParams rep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
                for (int64_t kh = 0; kh < d.kh; ++kh) {
                    for (int64_t kw = 0; kw < d.kw; ++kw) {
                        if constexpr (sizeof(T) == 4) {
                            if (seeded && kh == 0 && kw == 0)
                                continue;
                        }
                        const auto values = inputSlot[kw * window + kh * d.dilation * cur.stride];
                        Axpy<float, T, false>(sumSlot, values, weights[kh * d.kw + kw], uint64_t(MASK_PLACEHOLDER), 1,
                                              rep);
                        PipeBarrier<PIPE_V>();
                    }
                }
                SetMaskNorm();
                ResetMask();
            } else {
                for (int64_t kh = 0; kh < d.kh; ++kh) {
                    for (int64_t kw = 0; kw < d.kw; ++kw) {
                        const auto values = inputSlot[kw * window + kh * d.dilation * cur.stride];
                        const int64_t tap = kh * d.kw + kw;
                        if (weightBits[tap]) {
                            AccumulatePipelinedTailNonFinite<TiledWidth>(values, weightBits[tap], cur, kh, kw, sumSlot);
                        } else {
                            Axpy(sumSlot, values, weights[tap], static_cast<int32_t>(cur.length));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
            }
            if constexpr (DoubleBuf) {
                SetFlag<HardEvent::V_MTE2>(slot);
            }
            if (d.hasBias) {
                if (cur.length % 64 == 0 && cur.length <= 255 * 64) {
                    Adds(sumSlot, sumSlot, bias, uint64_t(64), static_cast<uint8_t>(cur.length / 64),
                         UnaryRepeatParams{1, 1, 8, 8});
                } else {
                    AddScalarSafe(sumSlot, sumSlot, bias, cur.length);
                }
                PipeBarrier<PIPE_V>();
            }
            if constexpr (DoubleBuf && sizeof(T) == 2) {
                if (idx >= 2)
                    WaitFlag<HardEvent::MTE3_V>(slot);
            }
            WriteTailGenSlot<TiledWidth>(cur, sumSlot, outSlot, slot, DoubleBuf);
            cur = next;
        }
        if constexpr (DoubleBuf) {
            if (total >= 1)
                WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>((total - 1) & 1));
            if (total >= 2)
                WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>((total - 2) & 1));
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);
        }
        ResetMask();
    }

  public:
    template <int K = 3>
    __aicore__ inline void RunNchwHalfAlternateStoreWb(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                       const DepthwiseConv2DTilingData* data)
    {
        if constexpr (sizeof(T) == 2) {
            d = *data;
            xGm.SetGlobalBuffer((__gm__ T*)x);
            wGm.SetGlobalBuffer((__gm__ T*)w);
            bGm.SetGlobalBuffer((__gm__ float*)b);
            yGm.SetGlobalBuffer((__gm__ T*)y);
            constexpr int64_t taps = int64_t(K) * K;
            const int64_t window = (d.tileRows + K - 1) * d.w;
            pipe.InitBuffer(rawBuffer, K * window * sizeof(half));
            pipe.InitBuffer(nextRawBuffer, K * window * sizeof(half));
            pipe.InitBuffer(sumBuffer, d.tileWidth * sizeof(float));
            pipe.InitBuffer(outBuffer, (2 * d.tileWidth + 128) * sizeof(half));
            const bool preloadWb = (d.layoutMode == DwLayout::kHalfPreload);
            LocalTensor<T> wUb;
            LocalTensor<float> bUb;
            if (preloadWb) {
                const uint32_t wAligned = static_cast<uint32_t>((d.c * taps + 15) / 16 * 16);
                pipe.InitBuffer(indexBuffer, wAligned * sizeof(half));
                if (d.hasBias) {
                    const uint32_t bAligned = static_cast<uint32_t>((d.c + 7) / 8 * 8);
                    pipe.InitBuffer(gatherBuffer, bAligned * sizeof(float));
                }
                PreloadHalfWb(taps, wUb, bUb);
            }
            const int64_t groups = (d.oh - 1) / d.tileRows + 1;
            const uint64_t tasks = d.taskCount, firstTask = GetBlockIdx(), step = GetBlockNum();
            if (firstTask >= tasks)
                return;
            const auto raw = rawBuffer.Get<half>(), alternate = nextRawBuffer.Get<half>();
            const auto firstOut = outBuffer.Get<half>(), secondOut = outBuffer.Get<half>()[d.tileWidth + 128];
            const auto sum = sumBuffer.Get<float>();
            const bool stableRowGroup = (2 * step) % groups == 0;
            Tile tile = MakeChannelOuterTile(firstTask, groups);
            LoadWideShiftedWindows<0, K, true>(raw, tile, window);
            uint8_t slot = 0;
            uint32_t iteration = 0;
            int64_t previousChannel = -1;
            half wLocal[taps] = {};
            uint32_t nf = 0;
            float bias = 0.0f;
            for (uint64_t task = firstTask; task < tasks; task += step, ++iteration) {
                Tile next{};
                if (task + step < tasks) {
                    next = MakeChannelOuterTile(task + step, groups);
                    if (slot == 0)
                        LoadWideShiftedWindows<1, K, true>(alternate, next, window, stableRowGroup && iteration != 0);
                    else
                        LoadWideShiftedWindows<0, K, true>(raw, next, window, stableRowGroup);
                }
                WaitFlag<HardEvent::MTE2_V>(slot);
                const auto input = slot == 0 ? raw : alternate;
                const auto outSlot = slot == 0 ? firstOut : secondOut;
                ClearBulkHorizontalHaloGen<K>(input, tile, window);
                if (previousChannel != tile.c) {
                    nf = 0;
                    for (int64_t tap = 0; tap < taps; ++tap) {
                        wLocal[tap] = preloadWb ? wUb.GetValue(tile.c * taps + tap) : wGm.GetValue(tile.c * taps + tap);
                        nf |= NonFiniteShiftedBits(wLocal[tap]);
                    }
                    if (d.hasBias)
                        bias = preloadWb ? bUb.GetValue(tile.c) : bGm.GetValue(tile.c);
                    previousChannel = tile.c;
                }
                Duplicate(sum, 0.0f, tile.length);
                PipeBarrier<PIPE_V>();
                if (nf == 0 && tile.length <= 16320) {
                    SetMaskCount();
                    SetVectorMask<half, MaskMode::COUNTER>(0, tile.length);
                    const UnaryRepeatParams repeat{1, 1, 8, 4};
                    for (int64_t kh = 0; kh < K; ++kh)
                        for (int64_t kw = 0; kw < K; ++kw) {
                            Axpy<float, half, false>(sum, input[kw * window + kh * tile.stride], wLocal[kh * K + kw],
                                                     uint64_t(MASK_PLACEHOLDER), 1, repeat);
                            PipeBarrier<PIPE_V>();
                        }
                    SetMaskNorm();
                    ResetMask();
                } else {
                    for (int64_t kh = 0; kh < K; ++kh)
                        for (int64_t kw = 0; kw < K; ++kw) {
                            const half weight = wLocal[kh * K + kw];
                            const auto values = input[kw * window + kh * tile.stride];
                            const uint32_t weightBits = NonFiniteShiftedBits(weight);
                            if (weightBits) {
                                AccumulateNonFiniteShiftedTap<K>(values, weightBits, tile, kh, kw);
                                continue;
                            }
                            Accumulate(values, weight, tile.length);
                        }
                }
                if (d.hasBias) {
                    AddScalarSafe(sum, sum, bias, tile.length);
                    PipeBarrier<PIPE_V>();
                }
                if (iteration >= 2)
                    WaitFlag<HardEvent::MTE3_V>(slot);
                CastRintSafe(outSlot, sum, tile.length);
                SetFlag<HardEvent::V_MTE3>(slot);
                WaitFlag<HardEvent::V_MTE3>(slot);
                DataCopyPad(yGm[(tile.nc * d.oh + tile.oh) * d.w], outSlot,
                            DataCopyExtParams{1, static_cast<uint32_t>(tile.length * sizeof(half)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(slot);
                tile = next;
                slot ^= 1;
            }
            WaitFlag<HardEvent::MTE3_V>(0);
            if (firstTask + step < tasks)
                WaitFlag<HardEvent::MTE3_V>(1);
        }
    }

    __aicore__ inline void RunSampledPlanarStrips(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                  const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        wGm.SetGlobalBuffer((__gm__ T*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        constexpr uint32_t block = 32 / sizeof(T);
        const uint32_t width = (d.ow + block - 1) / block * block, khCount = d.kh, kwCount = d.kw, pad = d.pad;
        const uint32_t step = d.stride, dilation = d.dilation, period = d.layoutHeight;
        const uint32_t halo = ((khCount - 1) / period) * (period * dilation / step);
        const uint32_t phaseHeight = d.tileRows + halo, rawPitch = d.layoutWidth;
        const uint32_t span = phaseHeight * width, capacity = d.tileRows * width, rawSpan = phaseHeight * rawPitch;
        const uint32_t phases = period < khCount ? period : khCount;
        pipe.InitBuffer(nextRawBuffer, phases * rawSpan * sizeof(T));
        pipe.InitBuffer(indexBuffer, span * sizeof(uint32_t));
        pipe.InitBuffer(rawBuffer, phases * kwCount * span * sizeof(T));
        pipe.InitBuffer(sumBuffer, capacity * sizeof(float));
        if constexpr (sizeof(T) == 2)
            pipe.InitBuffer(outBuffer, capacity * sizeof(T));
        const auto views = rawBuffer.Get<T>();
        const auto sum = sumBuffer.Get<float>();
        const auto raw = nextRawBuffer.Get<T>();
        const auto indices = indexBuffer.Get<uint32_t>();
        const auto indexInt = indices.template ReinterpretCast<int32_t>();
        for (uint32_t row = 0; row < phaseHeight; ++row)
            CreateVecIndex(indexInt[row * width], int32_t(row * (rawPitch / step)), width);
        PipeBarrier<PIPE_V>();
        Muls(indexInt, indexInt, int32_t(step * sizeof(T)), span);
        PipeBarrier<PIPE_V>();
        const int64_t groups = (d.oh + d.tileRows - 1) / d.tileRows;
        int64_t priorChannel = -1;
        T weights[49];
        float bias = 0;
        for (int64_t task = GetBlockIdx(); task < d.taskCount; task += GetBlockNum()) {
            const int64_t nc = task / groups, channel = nc % d.c, oh = (task % groups) * d.tileRows;
            const uint32_t rows = static_cast<uint32_t>(Min(d.oh - oh, d.tileRows)), height = rows + halo;
            const uint32_t copiedPitch = (d.w + 2 * pad + block - 1) / block * block;
            for (uint32_t p = 0; p < phases; ++p)
                Duplicate(raw[p * rawSpan], T(0), height * rawPitch);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            for (uint32_t p = 0; p < phases; ++p) {
                const auto valid =
                    depthwise::ClipStrided(depthwise::Coordinate(oh, step, p, dilation, pad), d.h, height, step);
                if (valid.begin == valid.end)
                    continue;
                DataCopyPad(raw[p * rawSpan + valid.begin * rawPitch], xGm[(nc * d.h + valid.input) * d.w],
                            DataCopyExtParams{static_cast<uint16_t>(valid.end - valid.begin),
                                              static_cast<uint32_t>(d.w * sizeof(T)),
                                              static_cast<uint32_t>((step - 1) * d.w * sizeof(T)),
                                              (rawPitch - copiedPitch) / block, 0},
                            DataCopyPadExtParams<T>{true, static_cast<uint8_t>(pad), static_cast<uint8_t>(pad), T(0)});
            }
            if (priorChannel != channel) {
                for (uint32_t j = 0; j < khCount * kwCount; ++j)
                    weights[j] = wGm.GetValue(channel * khCount * kwCount + j);
                if (d.hasBias)
                    bias = bGm.GetValue(channel);
                priorChannel = channel;
            }
            const uint32_t count = rows * width;
            Duplicate(sum, 0.0f, count);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            for (uint32_t p = 0; p < phases; ++p)
                for (uint32_t kw = 0; kw < kwCount; ++kw)
                    Gather(views[(p * kwCount + kw) * span], raw[p * rawSpan], indices,
                           kw * dilation * uint32_t(sizeof(T)), height * width);
            PipeBarrier<PIPE_V>();
            for (uint32_t kh = 0; kh < khCount; ++kh)
                for (uint32_t kw = 0; kw < kwCount; ++kw) {
                    const uint32_t phase = kh % period;
                    const uint32_t rowOffset = (kh - phase) * dilation / step;
                    const auto values = views[(phase * kwCount + kw) * span + rowOffset * width];
                    const T weight = weights[kh * kwCount + kw];
                    const uint32_t bits = NonFiniteShiftedBits(weight);
                    if (bits) {
                        float coeff;
                        __builtin_memcpy(&coeff, &bits, sizeof(coeff));
                        SetFlag<HardEvent::V_S>(0);
                        WaitFlag<HardEvent::V_S>(0);
                        for (uint32_t j = 0; j < count; ++j)
                            sum.SetValue(j, sum.GetValue(j) + ToFloatNoSat(values.GetValue(j)) * coeff);
                        SetFlag<HardEvent::S_V>(0);
                        WaitFlag<HardEvent::S_V>(0);
                    } else {
                        Axpy<float, T>(sum, values, weight, static_cast<int32_t>(count));
                        PipeBarrier<PIPE_V>();
                    }
                }
            if (d.hasBias) {
                AddScalarSafe(sum, sum, bias, count);
                PipeBarrier<PIPE_V>();
            }
            LocalTensor<T> result;
            if constexpr (sizeof(T) == 2) {
                result = outBuffer.Get<T>();
                CastRintSafe(result, sum, count);
            } else
                result = sum;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[(nc * d.oh + oh) * d.ow], result,
                        DataCopyExtParams{static_cast<uint16_t>(rows),
                                          static_cast<uint32_t>(d.ow) * uint32_t(sizeof(T)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }

    __aicore__ inline void RunPlanarStrips(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                           const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        wGm.SetGlobalBuffer((__gm__ T*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        const uint32_t width = d.w, k = d.kh, pad = k / 2;
        const uint32_t span = (d.tileRows + k - 1) * width, capacity = d.tileRows * width;
        pipe.InitBuffer(rawBuffer, k * span * sizeof(T));
        pipe.InitBuffer(sumBuffer, capacity * sizeof(float));
        if constexpr (sizeof(T) == 2)
            pipe.InitBuffer(outBuffer, capacity * sizeof(T));
        const auto views = rawBuffer.Get<T>();
        const auto sum = sumBuffer.Get<float>();
        const int64_t groups = (d.oh + d.tileRows - 1) / d.tileRows;
        int64_t priorChannel = -1;
        T weights[49];
        float bias = 0;
        for (int64_t task = GetBlockIdx(); task < d.taskCount; task += GetBlockNum()) {
            const int64_t nc = task / groups, channel = nc % d.c, oh = (task % groups) * d.tileRows;
            const uint32_t rows = static_cast<uint32_t>(Min(d.oh - oh, d.tileRows)), height = rows + k - 1;
            const auto valid = depthwise::ClipContiguous(depthwise::Coordinate(oh, 1, 0, 1, pad), d.h, height);
            for (uint32_t kw = 0; kw < k; ++kw) {
                const auto view = views[kw * span];
                if (valid.begin)
                    Duplicate(view, T(0), valid.begin * width);
                if (valid.end < height)
                    Duplicate(view[valid.end * width], T(0), (height - valid.end) * width);
            }
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            for (uint32_t kw = 0; kw < k; ++kw) {
                const uint8_t left = kw < pad ? pad - kw : 0, right = kw > pad ? kw - pad : 0;
                const uint32_t trim = uint32_t(left) + right;
                DataCopyPad(views[kw * span + valid.begin * width], xGm[(nc * d.h + valid.input) * width + right],
                            DataCopyExtParams{static_cast<uint16_t>(valid.end - valid.begin),
                                              (width - trim) * uint32_t(sizeof(T)), trim * uint32_t(sizeof(T)), 0, 0},
                            DataCopyPadExtParams<T>{trim != 0, left, right, T(0)});
            }
            if (priorChannel != channel) {
                for (uint32_t j = 0; j < k * k; ++j)
                    weights[j] = wGm.GetValue(channel * k * k + j);
                if (d.hasBias)
                    bias = bGm.GetValue(channel);
                priorChannel = channel;
            }
            const uint32_t count = rows * width;
            Duplicate(sum, 0.0f, count);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            PipeBarrier<PIPE_V>();
            for (uint32_t kh = 0; kh < k; ++kh)
                for (uint32_t kw = 0; kw < k; ++kw) {
                    const auto values = views[kw * span + kh * width];
                    const T weight = weights[kh * k + kw];
                    const uint32_t bits = NonFiniteShiftedBits(weight);
                    if (bits) {
                        float coeff;
                        __builtin_memcpy(&coeff, &bits, sizeof(coeff));
                        SetFlag<HardEvent::V_S>(0);
                        WaitFlag<HardEvent::V_S>(0);
                        for (uint32_t j = 0; j < count; ++j)
                            sum.SetValue(j, sum.GetValue(j) + ToFloatNoSat(values.GetValue(j)) * coeff);
                        SetFlag<HardEvent::S_V>(0);
                        WaitFlag<HardEvent::S_V>(0);
                    } else {
                        Axpy<float, T>(sum, values, weight, static_cast<int32_t>(count));
                        PipeBarrier<PIPE_V>();
                    }
                }
            if (d.hasBias) {
                AddScalarSafe(sum, sum, bias, count);
                PipeBarrier<PIPE_V>();
            }
            LocalTensor<T> result;
            if constexpr (sizeof(T) == 2) {
                result = outBuffer.Get<T>();
                CastRintSafe(result, sum, count);
            } else
                result = sum;
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yGm[(nc * d.oh + oh) * width], result,
                        DataCopyExtParams{1, count * uint32_t(sizeof(T)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }

    template <bool FirstProduct = false>
    __aicore__ inline void RunNchwAlternateStoreWb(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                   const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        wGm.SetGlobalBuffer((__gm__ T*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        const int64_t window = (d.tileRows + 2) * d.w;
        pipe.InitBuffer(rawBuffer, 3 * window * sizeof(T));
        pipe.InitBuffer(nextRawBuffer, 3 * window * sizeof(T));
        pipe.InitBuffer(sumBuffer, d.tileWidth * sizeof(float) + 256);
        pipe.InitBuffer(outBuffer, d.tileWidth * sizeof(float));
        const bool preloadWb = (d.layoutMode == DwLayout::kFloatPreload);
        LocalTensor<float> wUb, bUb;
        if constexpr (sizeof(T) == 4) {
            if (preloadWb)
                PreloadFloatWb(9, wUb, bUb);
        }
        const int64_t groups = (d.oh - 1) / d.tileRows + 1;
        const uint64_t tasks = d.taskCount, firstTask = GetBlockIdx(), step = GetBlockNum();
        if (firstTask >= tasks)
            return;
        const auto raw = rawBuffer.Get<T>(), alternate = nextRawBuffer.Get<T>();
        const auto firstSum = sumBuffer.Get<float>()[64], secondSum = outBuffer.Get<float>();
        const bool stableRowGroup = (2 * step) % groups == 0;
        Tile tile = MakeShiftedTile(firstTask, groups);
        LoadWideShiftedWindows<0, 3, true>(raw, tile, window);
        uint8_t slot = 0;
        uint32_t iteration = 0;
        int64_t previousChannel = -1;
        float weights[9] = {};
        uint32_t nonFinite = 0;
        float bias = 0.0f;
        for (uint64_t task = firstTask; task < tasks; task += step, ++iteration) {
            Tile next{};
            if (task + step < tasks) {
                next = MakeShiftedTile(task + step, groups);
                if (slot == 0)
                    LoadWideShiftedWindows<1, 3, true>(alternate, next, window, stableRowGroup && iteration != 0);
                else
                    LoadWideShiftedWindows<0, 3, true>(raw, next, window, stableRowGroup);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
            const auto input = slot == 0 ? raw : alternate;
            const auto sum = slot == 0 ? firstSum : secondSum;
            ClearBulkHorizontalHaloGen(input, tile, window);
            if (previousChannel != tile.c) {
                nonFinite = 0;
                for (int64_t tap = 0; tap < 9; ++tap) {
                    weights[tap] = preloadWb ? wUb.GetValue(tile.c * 9 + tap) : wGm.GetValue(tile.c * 9 + tap);
                    nonFinite |= NonFiniteShiftedBits(weights[tap]);
                }
                if constexpr (FirstProduct) {
                    bias = d.hasBias ? (preloadWb ? bUb.GetValue(tile.c) : bGm.GetValue(tile.c)) : 0.0f;
                } else {
                    if (d.hasBias)
                        bias = preloadWb ? bUb.GetValue(tile.c) : bGm.GetValue(tile.c);
                }
                previousChannel = tile.c;
            }
            if (iteration >= 2)
                WaitFlag<HardEvent::MTE3_V>(slot);
            if constexpr (FirstProduct)
                PipeBarrier<PIPE_V>();
            else {
                Duplicate(sum, 0.0f, tile.length);
                PipeBarrier<PIPE_V>();
            }
            const bool maskOk =
                FirstProduct ? AccumulateSeededStoreMaskRegionWb(input, tile, window, sum, bias, weights, nonFinite)
                             : AccumulateAlternateStoreMaskRegionWb(input, tile, window, sum, weights, nonFinite);
            if (!maskOk) {
                if constexpr (FirstProduct) {
                    Duplicate(sum, 0.0f, tile.length);
                    PipeBarrier<PIPE_V>();
                }
                for (int64_t kh = 0; kh < 3; ++kh)
                    for (int64_t kw = 0; kw < 3; ++kw) {
                        const float weight = weights[kh * 3 + kw];
                        const auto values = input[kw * window + kh * tile.stride];
                        const uint32_t bits = NonFiniteShiftedBits(weight);
                        if (bits)
                            AccumulateAlternateStoreNonFiniteTap<3>(values, bits, tile, kh, kw, sum);
                        else {
                            Axpy(sum, values, weight, static_cast<int32_t>(tile.length));
                            PipeBarrier<PIPE_V>();
                        }
                    }
            }
            if (d.hasBias) {
                AddScalarSafe(sum, sum, bias, tile.length);
                PipeBarrier<PIPE_V>();
            }
            const DataCopyExtParams copy{1, static_cast<uint32_t>(tile.length * sizeof(float)), 0, 0, 0};
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopyPad(yGm[(tile.nc * d.oh + tile.oh) * d.ow], sum, copy);
            SetFlag<HardEvent::MTE3_V>(slot);
            tile = next;
            slot ^= 1;
        }
        WaitFlag<HardEvent::MTE3_V>(0);
        if (firstTask + step < tasks)
            WaitFlag<HardEvent::MTE3_V>(1);
    }

    __aicore__ inline void RunPipelinedTailWindows(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                   const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        wGm.SetGlobalBuffer((__gm__ T*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        if (d.layoutMode == DwLayout::kTiledWindow)
            RunPipelinedTailWindowsImpl<true, true>();
        else
            RunPipelinedTailWindowsImpl<false, true>();
    }

  private:
  public:
    __aicore__ inline float ToFloatNoSat(T v)
    {
        if constexpr (sizeof(T) == 4) {
            return v;
        } else {
            uint16_t bits;
            __builtin_memcpy(&bits, &v, sizeof(bits));
            if ((bits & DwBits::kHalfExponent) == DwBits::kHalfExponent) {
                const uint32_t fbits = (uint32_t(bits & DwBits::kHalfWordHighBit) << 16) | DwBits::kFloatExponent |
                                       (uint32_t(bits & DwBits::kHalfFraction) << 13);
                float out;
                __builtin_memcpy(&out, &fbits, sizeof(out));
                return out;
            }
            return static_cast<float>(v);
        }
    }

    __aicore__ inline void NormalizeBiasNegZero(bool hasBias, float bias, float& cleanBias, bool& needsZeroFlush)
    {
        if (!hasBias) {
            cleanBias = 0.0f;
            needsZeroFlush = true;
            return;
        }
        uint32_t bb;
        __builtin_memcpy(&bb, &bias, sizeof(bb));
        if (bb == DwBits::kSignBit32) {
            cleanBias = 0.0f;
            needsZeroFlush = false;
            return;
        }
        const bool isSubnormal = (bb & DwBits::kFloatExponent) == 0 && (bb & DwBits::kFloatFraction) != 0;
        cleanBias = bias;
        needsZeroFlush = isSubnormal;
    }

    __aicore__ inline void VecMulSafe(const LocalTensor<float>& dst, const LocalTensor<float>& src0,
                                      const LocalTensor<float>& src1, uint32_t count,
                                      const BinaryRepeatParams& rep = BinaryRepeatParams{1, 1, 1, 8, 8, 8})
    {
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint32_t full = (count - offset) / 64;
            const uint8_t step = static_cast<uint8_t>(full > 255 ? 255 : full);
            Mul(dst[offset], src0[offset], src1[offset], uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            Mul(dst[offset], src0[offset], src1[offset], static_cast<uint64_t>(count - offset), uint8_t(1), rep);
            ResetMask();
        }
    }

    __aicore__ inline void VecAddSafe(const LocalTensor<float>& dst, const LocalTensor<float>& src0,
                                      const LocalTensor<float>& src1, uint32_t count,
                                      const BinaryRepeatParams& rep = BinaryRepeatParams{1, 1, 1, 8, 8, 8})
    {
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint32_t full = (count - offset) / 64;
            const uint8_t step = static_cast<uint8_t>(full > 255 ? 255 : full);
            Add(dst[offset], src0[offset], src1[offset], uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            Add(dst[offset], src0[offset], src1[offset], static_cast<uint64_t>(count - offset), uint8_t(1), rep);
            ResetMask();
        }
    }

  public:
    __aicore__ inline void DecodeC8Task(uint64_t t, int64_t tileH, int64_t groups, int64_t channels, int64_t& batch,
                                        int64_t& channel, int64_t& oh, uint32_t& count, int64_t& actualRows,
                                        int64_t& actualInRows)
    {
        oh = (t % groups) * tileH;
        channel = (t / groups % channels) * 8;
        batch = t / groups / channels;
        count = static_cast<uint32_t>(Min(int64_t(8), d.c - channel));
        actualRows = Min(d.oh - oh, tileH);
        actualInRows = (actualRows - 1) * d.stride + (d.kh - 1) * d.dilation + 1;
    }

    __aicore__ inline void LoadC8V2Weights(int64_t channel, uint32_t count, uint32_t kernel, int64_t wPlane)
    {
        if (cachedC16Channel == channel)
            return;
        auto wRaw = gatherBuffer.Get<T>();
        auto wt = indexBuffer.Get<float>();
        const int64_t block = 32 / sizeof(T), aligned = (int64_t(kernel) + block - 1) / block * block;
        Duplicate(wt, 0.0f, static_cast<uint32_t>(8 * wPlane));
        if constexpr (sizeof(T) == 2) {
            Duplicate(wRaw, half(0), static_cast<uint32_t>(8 * wPlane));
        } else {
            Duplicate(wRaw, 0.0f, static_cast<uint32_t>(8 * wPlane));
        }
        SetFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(2);
        DataCopyExtParams copy{static_cast<uint16_t>(count), static_cast<uint32_t>(kernel * sizeof(T)), 0,
                               static_cast<uint32_t>((wPlane - aligned) * sizeof(T) / 32), 0};
        DataCopyPadExtParams<T> padding{aligned != kernel, 0, static_cast<uint8_t>(aligned - kernel),
                                        static_cast<T>(0)};
        DataCopyPad(wRaw, wGm[channel * kernel], copy, padding);
        auto staging = gatherBuffer.Get<float>();
        if (d.hasBias) {
            DataCopyExtParams bcopy{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> bpad{true, 0, static_cast<uint8_t>(8 - count), 0.0f};
            DataCopyPad(staging[8 * wPlane], bGm[channel], bcopy, bpad);
        }
        SetFlag<HardEvent::MTE2_V>(2);
        WaitFlag<HardEvent::MTE2_V>(2);
        if constexpr (sizeof(T) == 2) {
            Cast(wt, wRaw, RoundMode::CAST_NONE, static_cast<uint32_t>(8 * wPlane));
            PipeBarrier<PIPE_V>();
            TransposeChannels<8>(staging, wt, wPlane);
        } else {
            TransposeChannels<8>(wt, wRaw, wPlane);
        }
        cachedC16Channel = channel;
    }

    __aicore__ inline void EnqueueC8SlideV2Input(const LocalTensor<T>& rawSlot, uint8_t slot, int64_t batch,
                                                 int64_t channel, uint32_t count, int64_t oh, int64_t inRows,
                                                 int64_t inStride, int64_t inPlane, bool firstUse)
    {
        const uint32_t totalCols = static_cast<uint32_t>(d.w);
        const int64_t block = 32 / sizeof(T), aligned = (int64_t(totalCols) + block - 1) / block * block;
        // DMA 只写有效通道的对齐行。行距空隙始终保持初值，首次入槽前所有通道已清零。
        const bool needClear = !firstUse && count < 8;
        WaitFlag<HardEvent::V_MTE2>(slot);
        if (needClear) {
            Duplicate(rawSlot, static_cast<T>(0), static_cast<uint32_t>(8 * inPlane));
            SetFlag<HardEvent::V_MTE2>(slot);
            WaitFlag<HardEvent::V_MTE2>(slot);
        }
        const DataCopyExtParams copy{static_cast<uint16_t>(inRows), static_cast<uint32_t>(totalCols * sizeof(T)), 0,
                                     static_cast<uint32_t>((inStride - aligned) * sizeof(T) / 32), 0};
        const DataCopyPadExtParams<T> padding{aligned != totalCols, 0, static_cast<uint8_t>(aligned - totalCols),
                                              static_cast<T>(0)};
        for (uint32_t c = 0; c < count; ++c) {
            DataCopyPad(rawSlot[c * inPlane], xGm[(batch * d.c + channel + c) * d.h * d.w + oh * d.w], copy, padding);
        }
        SetFlag<HardEvent::MTE2_V>(slot);
    }

    __aicore__ inline void RunC8SlideV2(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                        const DepthwiseConv2DTilingData* data)
    {
        d = *data;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        wGm.SetGlobalBuffer((__gm__ T*)w);
        bGm.SetGlobalBuffer((__gm__ float*)b);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        const int64_t tileH = d.layoutHeight;
        const int64_t inStride = d.layoutWidth;
        const int64_t inHeight = tileH + d.kh - 1;
        const int64_t inPlane = (inHeight * inStride + 111) / 128 * 128 + 16;
        const int64_t outPlane = tileH * 16;
        const uint32_t kernel = static_cast<uint32_t>(d.kh * d.kw);
        const int64_t wPlane = (int64_t(kernel) + 15) / 16 * 16;
        const int64_t channels = (d.c + 7) / 8, groups = (d.oh - 1) / tileH + 1;
        const uint64_t first = ChannelTaskBoundary(GetBlockIdx()),
                       last = ChannelTaskBoundary(uint64_t(GetBlockIdx()) + 1);
        if (first >= last)
            return;
        pipe.InitBuffer(rawBuffer, static_cast<uint32_t>(8 * inPlane * sizeof(T)) + 256);
        pipe.InitBuffer(nextRawBuffer, static_cast<uint32_t>(8 * inPlane * sizeof(T)) + 256);
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(valueBuffer, static_cast<uint32_t>(16 * inPlane * sizeof(float)) + 512);
        } else {
            pipe.InitBuffer(valueBuffer, static_cast<uint32_t>(8 * inPlane * sizeof(float)) + 256);
        }
        pipe.InitBuffer(sumBuffer, static_cast<uint32_t>(8 * outPlane * sizeof(float)));
        pipe.InitBuffer(outBuffer, static_cast<uint32_t>(8 * outPlane * sizeof(T)) + 64);
        pipe.InitBuffer(productBuffer, static_cast<uint32_t>(8 * outPlane * sizeof(T)) + 64);
        pipe.InitBuffer(indexBuffer, static_cast<uint32_t>(8 * wPlane * sizeof(float)));
        pipe.InitBuffer(gatherBuffer, static_cast<uint32_t>(8 * wPlane + 8) * sizeof(float));
        auto raw0 = rawBuffer.Get<T>(), raw1 = nextRawBuffer.Get<T>();
        auto val = valueBuffer.Get<float>(), sum = sumBuffer.Get<float>();
        auto out0 = outBuffer.Get<T>(), out1 = productBuffer.Get<T>();
        // 每个 tap 的八通道权重正好占一个 32 B 块；src1 块步长为零可在同一 repeat 内广播。
        auto staging = gatherBuffer.Get<float>();
        auto weightBlocks = sizeof(T) == 2 ? staging : indexBuffer.Get<float>();
        Duplicate(raw0, static_cast<T>(0), static_cast<uint32_t>(8 * inPlane));
        Duplicate(raw1, static_cast<T>(0), static_cast<uint32_t>(8 * inPlane));
        Duplicate(val, 0.0f, static_cast<uint32_t>(8 * inPlane));
        if constexpr (sizeof(T) == 2) {
            Duplicate(val[8 * inPlane + 64], 0.0f, static_cast<uint32_t>(8 * inPlane));
        }
        PipeBarrier<PIPE_V>();
        cachedC16Channel = -1;
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        int64_t batch = 0, channel = 0, oh = 0, actualRows = 0, actualInRows = 0;
        uint32_t count = 0;
        DecodeC8Task(first, tileH, groups, channels, batch, channel, oh, count, actualRows, actualInRows);
        EnqueueC8SlideV2Input(raw0, 0, batch, channel, count, oh, actualInRows, inStride, inPlane, true);
        uint8_t slot = 0;
        const bool twoColBlocks = (d.ow > 8);
        const BinaryRepeatParams mulParams{1, 1, 0, 16, static_cast<uint8_t>(inStride), 0};
        const uint32_t totalOutCols = static_cast<uint32_t>(d.ow);
        const uint32_t blk = 32 / sizeof(T), alignedOw = (totalOutCols + blk - 1) / blk * blk;
        for (uint64_t task = first; task < last; ++task) {
            const uint8_t nextSlot = slot ^ 1;
            const auto rawCur = (slot == 0 ? raw0 : raw1);
            const uint64_t iter = task - first;
            const uint8_t outSlotIdx = static_cast<uint8_t>(iter & 1);
            WaitFlag<HardEvent::MTE2_V>(slot);
            if (cachedC16Channel != channel) {
                LoadC8V2Weights(channel, count, kernel, wPlane);
            }
            if constexpr (sizeof(T) == 2) {
                auto valTemp = val[8 * inPlane + 64];
                Cast(valTemp, rawCur, RoundMode::CAST_NONE, static_cast<uint32_t>(8 * inPlane));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(slot);
                TransposeChannels<8, true>(val, valTemp, inPlane, 0, actualInRows * inStride);
            } else {
                TransposeChannels<8, true>(val, rawCur, inPlane, 0, actualInRows * inStride);
                SetFlag<HardEvent::V_MTE2>(slot);
            }
            int64_t nBatch = 0, nChan = 0, nOh = 0, nRows = 0, nInRows = 0;
            uint32_t nCnt = 0;
            const bool hasNext = (task + 1 < last);
            if (hasNext) {
                DecodeC8Task(task + 1, tileH, groups, channels, nBatch, nChan, nOh, nCnt, nRows, nInRows);
                EnqueueC8SlideV2Input(nextSlot == 0 ? raw0 : raw1, nextSlot, nBatch, nChan, nCnt, nOh, nInRows,
                                      inStride, inPlane, iter == 0);
            }
            const uint32_t outElems = static_cast<uint32_t>(actualRows * 16 * 8);
            Duplicate(sum, 0.0f, outElems);
            PipeBarrier<PIPE_V>();
            const uint8_t repRows = static_cast<uint8_t>(actualRows);
            for (int64_t kh = 0; kh < d.kh; ++kh) {
                for (int64_t kw = 0; kw < d.kw; ++kw) {
                    const uint32_t tap = static_cast<uint32_t>(kh * d.kw + kw);
                    const auto wPtr = weightBlocks[tap * 8];
                    const int64_t sOff = (kh * inStride + kw) * 8;
                    MulAddDst(sum[0], val[sOff], wPtr, uint64_t(64), repRows, mulParams);
                    if (twoColBlocks) {
                        MulAddDst(sum[64], val[sOff + 64], wPtr, uint64_t(64), repRows, mulParams);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            if (d.hasBias) {
                const uint32_t totalVec = static_cast<uint32_t>(actualRows) * 2;
                for (uint32_t v = 0; v < totalVec;) {
                    const uint8_t reps = static_cast<uint8_t>(Min(totalVec - v, uint32_t(255)));
                    Add(sum[v * 64], sum[v * 64], staging[8 * wPlane], uint64_t(64), reps,
                        BinaryRepeatParams{1, 1, 0, 8, 8, 0});
                    v += reps;
                }
                PipeBarrier<PIPE_V>();
            }
            auto outSlot = (outSlotIdx == 0 ? out0 : out1);
            if (iter >= 2)
                WaitFlag<HardEvent::MTE3_V>(outSlotIdx);
            uint64_t srcAddr[16], dstAddr[16];
            for (int i = 0; i < 16; ++i) {
                srcAddr[i] = (uint64_t)sum[i * 8].GetPhyAddr();
            }
            const uint8_t tdReps = static_cast<uint8_t>(actualRows);
            TransDataTo5HDParams tdParams{false, false, tdReps, static_cast<uint16_t>(tdReps == 1 ? 0 : 2),
                                          static_cast<uint16_t>(tdReps == 1 ? 0 : 16)};
            if constexpr (sizeof(T) == 4) {
                for (int i = 0; i < 16; ++i)
                    dstAddr[i] = (uint64_t)outSlot[(i / 2) * outPlane + (i % 2) * 8].GetPhyAddr();
                TransDataTo5HD<float>(dstAddr, srcAddr, tdParams);
            } else {
                for (int i = 0; i < 16; ++i)
                    dstAddr[i] = (uint64_t)val[(i / 2) * outPlane + (i % 2) * 8].GetPhyAddr();
                TransDataTo5HD<float>(dstAddr, srcAddr, tdParams);
                PipeBarrier<PIPE_V>();
                for (uint32_t c = 0; c < count; ++c) {
                    Cast(outSlot[c * outPlane], val[c * outPlane], RoundMode::CAST_RINT,
                         static_cast<uint32_t>(actualRows * 16));
                }
            }
            SetFlag<HardEvent::V_MTE3>(outSlotIdx);
            WaitFlag<HardEvent::V_MTE3>(outSlotIdx);
            const DataCopyExtParams yCopy{static_cast<uint16_t>(actualRows),
                                          static_cast<uint32_t>(totalOutCols * sizeof(T)),
                                          static_cast<uint32_t>((16 - alignedOw) * sizeof(T) / 32), 0, 0};
            for (uint32_t c = 0; c < count; ++c) {
                DataCopyPad(yGm[(batch * d.c + channel + c) * d.oh * d.ow + oh * d.ow], outSlot[c * outPlane], yCopy);
            }
            SetFlag<HardEvent::MTE3_V>(outSlotIdx);
            batch = nBatch;
            channel = nChan;
            oh = nOh;
            count = nCnt;
            actualRows = nRows;
            actualInRows = nInRows;
            slot = nextSlot;
        }
        const uint64_t done = last - first;
        if (done >= 1)
            WaitFlag<HardEvent::MTE3_V>(0);
        if (done >= 2)
            WaitFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        ResetMask(); // 64-lane FP32 指令只使用低半掩码，退出时恢复双半区。
    }

    template <typename S>
    __aicore__ inline void AddScalarIntSafe(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src, S scalar,
                                            uint32_t count)
    {
        const UnaryRepeatParams rep{1, 1, 8, 8};
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint8_t step = static_cast<uint8_t>(Min((count - offset) / 64, uint32_t(255)));
            Adds(dst[offset], src[offset], static_cast<int32_t>(scalar), uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            Adds(dst[offset], src[offset], static_cast<int32_t>(scalar), static_cast<uint64_t>(count - offset),
                 uint8_t(1), rep);
            ResetMask();
        }
    }

    __aicore__ inline void MulScalarIntSafe(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src,
                                            int32_t scalar, uint32_t count)
    {
        const UnaryRepeatParams rep{1, 1, 8, 8};
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint8_t step = static_cast<uint8_t>(Min((count - offset) / 64, uint32_t(255)));
            Muls(dst[offset], src[offset], scalar, uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            Muls(dst[offset], src[offset], scalar, static_cast<uint64_t>(count - offset), uint8_t(1), rep);
            ResetMask();
        }
    }

    __aicore__ inline void AddIntSafe(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src0,
                                      const LocalTensor<int32_t>& src1, uint32_t count)
    {
        const BinaryRepeatParams rep{1, 1, 1, 8, 8, 8};
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint8_t step = static_cast<uint8_t>(Min((count - offset) / 64, uint32_t(255)));
            Add(dst[offset], src0[offset], src1[offset], uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            Add(dst[offset], src0[offset], src1[offset], static_cast<uint64_t>(count - offset), uint8_t(1), rep);
            ResetMask();
        }
    }

    __aicore__ inline void ShiftRightIntSafe(const LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& src,
                                             int32_t shift, uint32_t count)
    {
        const UnaryRepeatParams rep{1, 1, 8, 8};
        uint32_t offset = 0;
        while (count - offset >= 64) {
            const uint8_t step = static_cast<uint8_t>(Min((count - offset) / 64, uint32_t(255)));
            ShiftRight(dst[offset], src[offset], shift, uint64_t(64), step, rep);
            offset += uint32_t(step) * 64;
        }
        if (offset < count) {
            ShiftRight(dst[offset], src[offset], shift, static_cast<uint64_t>(count - offset), uint8_t(1), rep);
            ResetMask();
        }
    }

    template <typename DstT>
    __aicore__ inline void CastRintSafe(const LocalTensor<DstT>& dst, const LocalTensor<float>& src, uint32_t count)
    {
        if constexpr (sizeof(DstT) == 2) {
            const UnaryRepeatParams rep{1, 1, 4, 8};
            uint32_t offset = 0;
            while (count - offset >= 64) {
                const uint8_t step = static_cast<uint8_t>(Min((count - offset) / 64, uint32_t(255)));
                Cast(dst[offset], src[offset], RoundMode::CAST_RINT, uint64_t(64), step, rep);
                offset += uint32_t(step) * 64;
            }
            if (offset < count) {
                Cast(dst[offset], src[offset], RoundMode::CAST_RINT, static_cast<uint64_t>(count - offset), uint8_t(1),
                     rep);
                ResetMask();
            }
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuffer, valueBuffer, productBuffer, sumBuffer, outBuffer, patternBuffer, indexBuffer,
        gatherBuffer, nextRawBuffer;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    DepthwiseConv2DTilingData d;
    int64_t rawStride = 0, indexStride = 0, cachedStart = -1, cachedCount = -1, cachedBytes = -1;
    uint32_t validColumns = 0;
    int64_t c16InputHeight = 0, c16InputStride = 0, c16InputPlane = 0, c16OutputPlane = 0;
    int64_t c16WeightPlane = 0, cachedC16Channel = -1;
    bool sampledNonFinite = false;
    int64_t streamedFloatRows = 1;
    int64_t c16RawInputPlane = 0, c16RawOutputPlane = 0;
};
}
#endif
