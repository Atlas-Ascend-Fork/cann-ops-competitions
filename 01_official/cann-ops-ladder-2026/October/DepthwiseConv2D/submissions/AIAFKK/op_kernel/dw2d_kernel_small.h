/*!
 * \file dw2d_kernel_small.h
 * \brief 小平面向量实现。按行距和通道布局选用平面合批、移位视图或偏移表，复用相邻输出的输入数据。
 */

#ifndef DW2D_KERNEL_SMALL_H
#define DW2D_KERNEL_SMALL_H
#include "dw2d_vec_common.h"

namespace NsDepthwiseConv2D
{
template <typename T>
__aicore__ static __attribute__((noinline)) void
BuildSmallMapIdxInUb(const LocalTensor<uint32_t>& idx, const LocalTensor<float>& scratchF,
                     const DepthwiseConv2DTilingData& d, uint32_t raw, uint32_t span)
{
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    const uint32_t oob = raw * EB;
    const int32_t H = static_cast<int32_t>(d.h), W = static_cast<int32_t>(d.w);
    const int32_t OH = static_cast<int32_t>(d.oh), OW = static_cast<int32_t>(d.ow);
    const int32_t KH = static_cast<int32_t>(d.kh), KW = static_cast<int32_t>(d.kw);
    const int32_t S = static_cast<int32_t>(d.stride), P = static_cast<int32_t>(d.pad),
                  D = static_cast<int32_t>(d.dilation);
    const uint32_t taps = static_cast<uint32_t>(KH * KW);
    const uint32_t count = taps * span;
    const int64_t maxCoord = static_cast<int64_t>(OH > OW ? OH : OW) * static_cast<int64_t>(S) +
                             static_cast<int64_t>(KH > KW ? KH : KW) * static_cast<int64_t>(D) +
                             static_cast<int64_t>(P);
    const int64_t maxLin = maxCoord * static_cast<int64_t>(W) * static_cast<int64_t>(EB) + static_cast<int64_t>(oob);
    if (span <= 128U && count <= 768U && taps >= 2U && maxCoord < DwLimit::kCoordLimit &&
        maxLin < DwLimit::kLinearIndexLimit) {
        auto ihBase = scratchF[0U];
        auto iwBase = scratchF[128U];
        auto linBase = scratchF[256U];
        auto vH = scratchF[384U];
        auto vW = scratchF[1152U];
        auto idxF = idx.template ReinterpretCast<float>();
        int32_t rowIw[128];
        int32_t iwCur = -P;
        for (int32_t ow = 0; ow < OW; ++ow) {
            rowIw[ow] = iwCur;
            iwCur += S;
        }
        __ubuf__ int32_t* const pIh = reinterpret_cast<__ubuf__ int32_t*>(vH.GetPhyAddr());
        __ubuf__ int32_t* const pIw = pIh + span;
        uint32_t lane = 0U;
        int32_t ihCur = -P;
        for (int32_t oh = 0; oh < OH; ++oh) {
            for (int32_t ow = 0; ow < OW; ++ow) {
                pIh[lane] = ihCur;
                pIw[lane] = rowIw[ow];
                ++lane;
            }
            ihCur += S;
        }
        for (; lane < span; ++lane) {
            pIh[lane] = -DwLimit::kInvalidRowDistance;
            pIw[lane] = 0;
        }
        // RAW 保护：Scalar 写完整数坐标后再由 PIPE_V Cast 读取
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        const float oobF = static_cast<float>(static_cast<int32_t>(oob));
        const float ebF = static_cast<float>(static_cast<int32_t>(EB));
        const float wEbF = static_cast<float>(W * static_cast<int32_t>(EB));
        auto rawCoordI32 = vH.template ReinterpretCast<int32_t>();
        Cast(ihBase, rawCoordI32, RoundMode::CAST_NONE, span);
        Cast(iwBase, rawCoordI32[span], RoundMode::CAST_NONE, span);
        PipeBarrier<PIPE_V>();
        Muls(linBase, ihBase, wEbF, span);
        Muls(idxF, iwBase, ebF, span);
        PipeBarrier<PIPE_V>();
        Add(linBase, linBase, idxF, span);
        PipeBarrier<PIPE_V>();
        Adds(linBase, linBase, -oobF, span);
        const uint32_t khTot = static_cast<uint32_t>(KH) * span;
        const uint32_t kwTot = static_cast<uint32_t>(KW) * span;
        const float hF = static_cast<float>(H);
        const float wF = static_cast<float>(W);
        if (khTot + kwTot <= 768U) {
            for (int32_t kh = 0; kh < KH; ++kh) {
                const float dh = static_cast<float>(kh * D);
                Adds(idxF[static_cast<uint32_t>(kh) * span], ihBase, dh + 1.0f, span);
                Adds(vH[static_cast<uint32_t>(kh) * span], ihBase, dh, span);
            }
            for (int32_t kw = 0; kw < KW; ++kw) {
                const float dw = static_cast<float>(kw * D);
                Adds(idxF[khTot + static_cast<uint32_t>(kw) * span], iwBase, dw + 1.0f, span);
                Adds(vW[static_cast<uint32_t>(kw) * span], iwBase, dw, span);
            }
            PipeBarrier<PIPE_V>();
            Maxs(idxF, idxF, 0.0f, khTot + kwTot);
            Muls(vH, vH, -1.0f, khTot);
            Muls(vW, vW, -1.0f, kwTot);
            PipeBarrier<PIPE_V>();
            Mins(idxF, idxF, 1.0f, khTot + kwTot);
            Adds(vH, vH, hF, khTot);
            Adds(vW, vW, wF, kwTot);
            PipeBarrier<PIPE_V>();
            Maxs(vH, vH, 0.0f, khTot);
            Maxs(vW, vW, 0.0f, kwTot);
            PipeBarrier<PIPE_V>();
            Mins(vH, vH, 1.0f, khTot);
            Mins(vW, vW, 1.0f, kwTot);
            PipeBarrier<PIPE_V>();
            Mul(vH, vH, idxF, khTot);
            Mul(vW, vW, idxF[khTot], kwTot);
            PipeBarrier<PIPE_V>();
        } else {
            for (int32_t kh = 0; kh < KH; ++kh) {
                const float dh = static_cast<float>(kh * D);
                Adds(idxF[static_cast<uint32_t>(kh) * span], ihBase, dh + 1.0f, span);
                Adds(vH[static_cast<uint32_t>(kh) * span], ihBase, dh, span);
            }
            PipeBarrier<PIPE_V>();
            Maxs(idxF, idxF, 0.0f, khTot);
            Muls(vH, vH, -1.0f, khTot);
            PipeBarrier<PIPE_V>();
            Mins(idxF, idxF, 1.0f, khTot);
            Adds(vH, vH, hF, khTot);
            PipeBarrier<PIPE_V>();
            Maxs(vH, vH, 0.0f, khTot);
            PipeBarrier<PIPE_V>();
            Mins(vH, vH, 1.0f, khTot);
            PipeBarrier<PIPE_V>();
            Mul(vH, vH, idxF, khTot);
            PipeBarrier<PIPE_V>();
            for (int32_t kw = 0; kw < KW; ++kw) {
                const float dw = static_cast<float>(kw * D);
                Adds(idxF[static_cast<uint32_t>(kw) * span], iwBase, dw + 1.0f, span);
                Adds(vW[static_cast<uint32_t>(kw) * span], iwBase, dw, span);
            }
            PipeBarrier<PIPE_V>();
            Maxs(idxF, idxF, 0.0f, kwTot);
            Muls(vW, vW, -1.0f, kwTot);
            PipeBarrier<PIPE_V>();
            Mins(idxF, idxF, 1.0f, kwTot);
            Adds(vW, vW, wF, kwTot);
            PipeBarrier<PIPE_V>();
            Maxs(vW, vW, 0.0f, kwTot);
            PipeBarrier<PIPE_V>();
            Mins(vW, vW, 1.0f, kwTot);
            PipeBarrier<PIPE_V>();
            Mul(vW, vW, idxF, kwTot);
            PipeBarrier<PIPE_V>();
        }
        const uint32_t rowSpan = static_cast<uint32_t>(KW) * span;
        for (int32_t kw = 0; kw < KW; ++kw) {
            const float stepW = static_cast<float>(kw * D * static_cast<int32_t>(EB));
            Adds(idxF[static_cast<uint32_t>(kw) * span], linBase, stepW, span);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t kh = 1; kh < KH; ++kh) {
            const float stepH = static_cast<float>(kh * D * W * static_cast<int32_t>(EB));
            Adds(idxF[static_cast<uint32_t>(kh) * rowSpan], idxF, stepH, rowSpan);
        }
        PipeBarrier<PIPE_V>();
        if (span <= 64U && ((span & 7U) == 0U) && (rowSpan >> 3) <= 255U) {
            const uint8_t sb = static_cast<uint8_t>(span >> 3);
            const uint8_t rsb = static_cast<uint8_t>(rowSpan >> 3);
            const BinaryRepeatParams rpH{1U, 1U, 1U, sb, sb, 0U};
            const BinaryRepeatParams rpW{1U, 1U, 1U, rsb, rsb, 0U};
            for (int32_t kh = 0; kh < KH; ++kh) {
                const uint32_t rOff = static_cast<uint32_t>(kh) * rowSpan;
                Mul(idxF[rOff], idxF[rOff], vH[static_cast<uint32_t>(kh) * span], static_cast<uint64_t>(span),
                    static_cast<uint8_t>(KW), rpH);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t kw = 0; kw < KW; ++kw) {
                const uint32_t cOff = static_cast<uint32_t>(kw) * span;
                Mul(idxF[cOff], idxF[cOff], vW[cOff], static_cast<uint64_t>(span), static_cast<uint8_t>(KH), rpW);
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
        } else {
            uint32_t tapBase = 0U;
            for (int32_t kh = 0; kh < KH; ++kh) {
                auto curVH = vH[static_cast<uint32_t>(kh) * span];
                for (int32_t kw = 0; kw < KW; ++kw) {
                    Mul(idxF[tapBase], idxF[tapBase], curVH, span);
                    tapBase += span;
                }
            }
            PipeBarrier<PIPE_V>();
            tapBase = 0U;
            for (int32_t kh = 0; kh < KH; ++kh) {
                for (int32_t kw = 0; kw < KW; ++kw) {
                    Mul(idxF[tapBase], idxF[tapBase], vW[static_cast<uint32_t>(kw) * span], span);
                    tapBase += span;
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Adds(vH, idxF, oobF, count);
        PipeBarrier<PIPE_V>();
        Cast(idx.template ReinterpretCast<int32_t>(), vH, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        return;
    }
    uint32_t tapBase = 0U;
    for (int32_t kh = 0; kh < KH; ++kh) {
        const int32_t dh = kh * D - P;
        for (int32_t kw = 0; kw < KW; ++kw) {
            const int32_t dw = kw * D - P;
            uint32_t lane = 0U;
            for (int32_t oh = 0; oh < OH; ++oh) {
                const int32_t ih = oh * S + dh;
                const bool hOk = (ih >= 0 && ih < H);
                const uint32_t rowBase = static_cast<uint32_t>(ih * W);
                for (int32_t ow = 0; ow < OW; ++ow) {
                    const int32_t iw = ow * S + dw;
                    idx.SetValue(tapBase + lane,
                                 (hOk && iw >= 0 && iw < W) ? ((rowBase + static_cast<uint32_t>(iw)) * EB) : oob);
                    ++lane;
                }
            }
            for (; lane < span; ++lane)
                idx.SetValue(tapBase + lane, oob);
            tapBase += span;
        }
    }
    // RAW 保护：Scalar 填完 idx 后再由 PIPE_V Gather 读取
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
}

// 各卷积位置共享首 tap 的输出坐标。先展开核列，列写完后再按整行复制，避免重复建表。
template <typename T>
__aicore__ static inline void ExpandSmallMapTaps(const LocalTensor<int32_t>& idxI32, const DepthwiseConv2DTilingData& d,
                                                 uint32_t pitch, uint32_t span)
{
    constexpr uint32_t EB = sizeof(T);
    const uint32_t KH = d.kh, KW = d.kw, D = d.dilation;
    const uint32_t rowSpan = KW * span;
    for (uint32_t kw = 1U; kw < KW; ++kw) {
        AddsI32Normal(idxI32[kw * span], idxI32, static_cast<int32_t>(kw * D * EB), span);
    }
    if (KW > 1U)
        PipeBarrier<PIPE_V>();
    for (uint32_t kh = 1U; kh < KH; ++kh) {
        AddsI32Normal(idxI32[kh * rowSpan], idxI32, static_cast<int32_t>(kh * D * pitch * EB), rowSpan);
    }
    if (KH > 1U)
        PipeBarrier<PIPE_V>();
}

// 利用 DataCopyPad 的零边界按倍增方式生成采样索引。
template <typename T>
__aicore__ static inline void BuildSmallMapPaddedIdxInUb(const LocalTensor<uint32_t>& idx,
                                                         const DepthwiseConv2DTilingData& d, uint32_t pitch,
                                                         uint32_t span)
{
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    const uint32_t OH = static_cast<uint32_t>(d.oh), OW = static_cast<uint32_t>(d.ow);
    const uint32_t S = static_cast<uint32_t>(d.stride);
    const uint32_t outputs = OH * OW;
    const int32_t stepB = static_cast<int32_t>(S * EB);
    const int32_t rowStepB = static_cast<int32_t>(pitch) * stepB;
    const uint32_t gRows = ((OW & 7U) == 0U) ? 1U : (((OW & 3U) == 0U) ? 2U : (((OW & 1U) == 0U) ? 4U : 8U));
    const uint32_t initRows = (OH < gRows) ? OH : gRows;
    __ubuf__ int32_t* const pIdx = reinterpret_cast<__ubuf__ int32_t*>(idx.GetPhyAddr());
    for (uint32_t r = 0U; r < initRows; ++r) {
        const int32_t rBase = static_cast<int32_t>(r) * rowStepB;
        const uint32_t rOff = r * OW;
        for (uint32_t col = 0U; col < OW; ++col) {
            pIdx[rOff + col] = rBase + static_cast<int32_t>(col) * stepB;
        }
    }
    for (uint32_t k = outputs; k < span; ++k)
        pIdx[k] = 0;
    // RAW 保护：Scalar 填完前 initRows 行与尾零后再由 PIPE_V 纵向倍增与核展开
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    auto idxI32 = idx.template ReinterpretCast<int32_t>();
    for (uint32_t readyR = gRows; readyR < OH; readyR <<= 1U) {
        const uint32_t takeR = (readyR < (OH - readyR)) ? readyR : (OH - readyR);
        AddsI32Normal(idxI32[readyR * OW], idxI32, static_cast<int32_t>(readyR) * rowStepB, takeR * OW);
        PipeBarrier<PIPE_V>();
    }
    ExpandSmallMapTaps<T>(idxI32, d, pitch, span);
}

// 一个向量 lane 对应一个输出。FP16 乘积可精确表示为 FP32，直接按题面顺序混合乘加。
// FP32 先批量计算并舍入各 tap 的乘积，再顺序累加，使抵消时也保留题面的舍入次序。
template <typename T>
__aicore__ static inline void AccumulateOrderedWindow(const LocalTensor<float>& sum, const LocalTensor<T>& values,
                                                      const LocalTensor<T>& weights, uint32_t taps, uint32_t span)
{
    constexpr uint32_t lanesPerBlock = 32U / sizeof(T);
    if constexpr (sizeof(T) == 4) {
        const uint8_t rowBlocks = static_cast<uint8_t>(span / 8U);
        const BinaryRepeatParams rows{1, 1, 0, rowBlocks, rowBlocks, 1};
        for (uint32_t col = 0; col < span; col += 64U) {
            const uint64_t lanes = span - col < 64U ? span - col : 64U;
            Mul(values[col], values[col], weights, lanes, static_cast<uint8_t>(taps), rows);
        }
        ResetMask();
        PipeBarrier<PIPE_V>(); // RAW：后续累加读取已舍入的 FP32 乘积。
    }
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0, span);
    const BinaryRepeatParams broadcast{1, 1, 0, 8, 4, 0};
    const BinaryRepeatParams contiguous{1, 1, 1, 8, 8, 8};
    for (uint32_t tap = 0; tap < taps; ++tap) {
        if constexpr (sizeof(T) == 2) {
            MulAddDst<float, T, false>(sum, values[tap * span], weights[tap * lanesPerBlock],
                                       uint64_t(MASK_PLACEHOLDER), 1, broadcast);
        } else {
            Add<float, false>(sum, sum, values[tap * span], uint64_t(MASK_PLACEHOLDER), 1, contiguous);
        }
        PipeBarrier<PIPE_V>(); // RAW：每个输出在同一 FP32 行中沿 tap 顺序更新。
    }
    SetMaskNorm();
    ResetMask();
}

template <typename T, bool MapFromHost = false>
__aicore__ __attribute__((noinline)) void RunSmallMapped(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                         const DepthwiseConv2DTilingData* common, GM_ADDR map = nullptr)
{
    InitSocState();
    const auto& d = *common;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    constexpr uint32_t block = 32 / sizeof(T);
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    const uint32_t raw = d.tileRows, span = d.layoutWidth, count = d.layoutHeight, outputs = d.oh * d.ow;
    const uint32_t taps = d.kh * d.kw, hw = d.h * d.w, ws = (taps + block - 1) / block * block;
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const bool singleN = (d.n == 1);
    const uint32_t padU = static_cast<uint32_t>(d.pad);
    const uint32_t leftP = padU % block, leftWhole = padU - leftP;
    const uint32_t dmaW = ((static_cast<uint32_t>(d.w) + leftP + block - 1U) / block) * block;
    const uint32_t padPitch = ((static_cast<uint32_t>(d.w) + 2U * padU + block - 1U) / block) * block;
    const uint32_t padElems = (static_cast<uint32_t>(d.h) + 2U * padU) * padPitch;
    const uint32_t padSlot = ((padElems + block - 1U) / block) * block;
    const bool fastPadMode =
        (padU > 0U && padU <= 8U && d.h <= 64 && d.stride >= 1 && d.dilation >= 1 && span <= 128U &&
         count <= kMapMaxSamples && padSlot <= 2048U && ((padPitch - dmaW) / block) <= 255U);
    const uint32_t effRawSlot = fastPadMode ? padSlot : (raw + block);
    // span 是 32 B 的整数倍。Host 已按采样数和固定区容量选择单平面路径。
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto input = ub.Alloc<T, 2048 + block + 96 + 2 * block>();
    auto weight = input[effRawSlot];
    auto bias = input.template ReinterpretCast<float>()[(effRawSlot + ws) * sizeof(T) / 4];
    // 通用建表还会将 KH 与 KW 两组坐标写入同一索引暂存区。
    const uint32_t indexCapacity = MapFromHost || count >= 768U ? count : 768U;
    auto idx = ub.Alloc<uint32_t>(indexCapacity);
    auto values = ub.Alloc<T>(count);
    auto patterns = ub.Alloc<T, 96 * block>();
    auto sum = ub.Alloc<float, 128>();
    auto temp = ub.Alloc<float, 128>();
    auto idxScratch = ub.Alloc<float, 1920>();
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t totalTasks = static_cast<uint32_t>(d.taskCount);
    if (bid >= totalTasks)
        return;
    if (fastPadMode) {
        Duplicate(input, static_cast<T>(0), padSlot);
        // WAW 保护：清零 halo 后再发 MTE2 写入输入有效区
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
    }
    const DataCopyExtParams copyXFast{static_cast<uint16_t>(d.h), static_cast<uint32_t>(d.w) * EB, 0U,
                                      static_cast<uint32_t>((padPitch - dmaW) / block), 0U};
    const DataCopyPadExtParams<T> padXFast{true, static_cast<uint8_t>(leftP),
                                           static_cast<uint8_t>(dmaW - static_cast<uint32_t>(d.w) - leftP),
                                           static_cast<T>(0)};
    const uint32_t fastDstOff = padU * padPitch + leftWhole;
    {
        const uint32_t ch0 = singleN ? bid : (bid % chTotal);
        if (fastPadMode) {
            DataCopyPad(input[fastDstOff], xGm[static_cast<uint64_t>(bid) * hw], copyXFast, padXFast);
        } else {
            DataCopyPad(input, xGm[static_cast<uint64_t>(bid) * hw], DataCopyExtParams{1, hw * EB, 0, 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
        }
        DataCopyPad(weight, wGm[static_cast<uint64_t>(ch0) * taps], DataCopyExtParams{1, taps * EB, 0, 0, 0},
                    DataCopyPadExtParams<T>{true, 0, static_cast<uint8_t>(ws - taps), 0});
        if (d.hasBias) {
            DataCopyPad(bias, bGm[ch0], DataCopyExtParams{1, 4, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(0);
        }
        if constexpr (MapFromHost) {
            GlobalTensor<uint32_t> offsets;
            offsets.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(map));
            DataCopy(idx, offsets, span);
        }
        // RAW：MTE2 发出的输入、权重和地址表搬入 UB 后，V 才能进行 Gather。
        SetFlag<HardEvent::MTE2_V>(0);
    }
    if constexpr (!MapFromHost) {
        if (fastPadMode)
            BuildSmallMapPaddedIdxInUb<T>(idx, d, padPitch, span);
        else if (padU == 0U && d.stride >= 1 && d.dilation >= 1 && span <= 128U && count <= 768U)
            BuildSmallMapPaddedIdxInUb<T>(idx, d, static_cast<uint32_t>(d.w), span);
        else
            BuildSmallMapIdxInUb<T>(idx, idxScratch, d, raw, span);
    }
    bool written = false;
    for (uint32_t nc = bid; nc < totalTasks; nc += bnum) {
        if (nc != bid) {
            const uint32_t ch = singleN ? nc : (nc % chTotal);
            if (fastPadMode) {
                DataCopyPad(input[fastDstOff], xGm[static_cast<uint64_t>(nc) * hw], copyXFast, padXFast);
            } else {
                DataCopyPad(input, xGm[static_cast<uint64_t>(nc) * hw], DataCopyExtParams{1, hw * EB, 0, 0, 0},
                            DataCopyPadExtParams<T>{false, 0, 0, 0});
            }
            DataCopyPad(weight, wGm[static_cast<uint64_t>(ch) * taps], DataCopyExtParams{1, taps * EB, 0, 0, 0},
                        DataCopyPadExtParams<T>{true, 0, static_cast<uint8_t>(ws - taps), 0});
            if (d.hasBias) {
                DataCopyPad(bias, bGm[ch], DataCopyExtParams{1, 4, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(0);
            }
            SetFlag<HardEvent::MTE2_V>(0);
        }
        if (written)
            WaitFlag<HardEvent::MTE3_V>(0);
        Duplicate(sum, 0.0f, span);
        WaitFlag<HardEvent::MTE2_V>(0);
        if constexpr (MapFromHost) {
            // RAW：MTE2 写完首 tap 的索引，PIPE_V 才能读取并展开其余 tap。
            if (nc == bid)
                ExpandSmallMapTaps<T>(idx.template ReinterpretCast<int32_t>(), d, fastPadMode ? padPitch : d.w, span);
        }
        if (!fastPadMode && nc == bid) {
            Duplicate(input[raw], static_cast<T>(0), block);
        }
        PipeBarrier<PIPE_V>();
        Brcb(patterns, weight, static_cast<uint8_t>((taps + 7U) / 8U), BrcbRepeatParams{1, 8});
        Gather(values, input, idx, uint32_t(0), count);
        PipeBarrier<PIPE_V>();
        // Gather 后的每一行对应一个 tap；权重按单个块广播，部分和保持 FP32。
        AccumulateOrderedWindow(sum, values, patterns, taps, span);
        if (d.hasBias) {
            WaitFlag<HardEvent::MTE2_S>(0);
            Adds(sum, sum, bias.GetValue(0), outputs);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<T> result;
        if constexpr (sizeof(T) == 2) {
            result = temp.template ReinterpretCast<T>();
            Cast(result, sum, RoundMode::CAST_RINT, outputs);
        } else
            result = sum;
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopyPad(yGm[static_cast<uint64_t>(nc) * outputs], result,
                    DataCopyExtParams{1, outputs * uint32_t(sizeof(T)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(0);
        written = true;
        if (nc + bnum < totalTasks) {
            if (d.hasBias) {
                // WAR：下一个平面的 DMA 可在标量读完当前 bias 后重用输入槽。
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            }
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
    }
    if (written)
        WaitFlag<HardEvent::MTE3_V>(0);
}

// 三个水平视图已在 UB 中对齐。同一像素按核行、核列顺序累加。
__aicore__ static inline void OrderedK3Plane(const LocalTensor<float>& sum, const LocalTensor<float>& left,
                                             const LocalTensor<float>& mid, const LocalTensor<float>& right,
                                             uint32_t pitch, uint32_t plane, uint32_t adjacent, float w0, float w1,
                                             float w2, float w3, float w4, float w5, float w6, float w7, float w8)
{
    // 首行缺少上邻行；其余各行从 w0 起算。两次写入互不重叠。
    Muls(sum, left, w3, plane - adjacent);
    if (adjacent > 0) {
        Muls(sum[pitch], left, w0, adjacent);
        PipeBarrier<PIPE_V>(); // RAW：每条 Axpy 读取同一组部分和。
        Axpy(sum[pitch], mid, w1, adjacent);
        PipeBarrier<PIPE_V>();
        Axpy(sum[pitch], right, w2, adjacent);
        PipeBarrier<PIPE_V>();
        Axpy(sum[pitch], left[pitch], w3, adjacent);
    }
    PipeBarrier<PIPE_V>();
    Axpy(sum, mid, w4, plane);
    PipeBarrier<PIPE_V>();
    Axpy(sum, right, w5, plane);
    if (adjacent > 0) {
        PipeBarrier<PIPE_V>();
        Axpy(sum, left[pitch], w6, adjacent);
        PipeBarrier<PIPE_V>();
        Axpy(sum, mid[pitch], w7, adjacent);
        PipeBarrier<PIPE_V>();
        Axpy(sum, right[pitch], w8, adjacent);
    }
}

// 单核处理一个对齐平面的 3×3 卷积。左右移位在 UB 完成，顶部与底部只计算有效行。
// FP16 输入提升到 FP32 累加，权重或偏置非有限时保留显式填充乘法。
template <typename T>
__aicore__ __attribute__((noinline)) void RunMicroK3Single(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                           const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    if (bid >= static_cast<uint32_t>(d.taskCount))
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t ch = (d.n == 1) ? bid : (bid % static_cast<uint32_t>(d.c));
    const uint64_t gmOff = static_cast<uint64_t>(bid) * static_cast<uint64_t>(HW);
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xRaw = ub.Alloc<T>(HW + 2U * BLOCK);
    auto patR64 = ub.Alloc<uint64_t, 8U>();
    auto patL64 = ub.Alloc<uint64_t, 8U>();
    auto shL = ub.Alloc<T>(HW);
    auto shR = ub.Alloc<T>(HW);
    auto sum0 = ub.Alloc<float>(HW);
    auto sum1 = ub.Alloc<float>(HW);
    auto sum2 = ub.Alloc<float>(HW);
    const bool useMixH = (sizeof(T) == 2) && (W >= 16U);
    LocalTensor<float> xF, shLF, shRF;
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        if (!useMixH) {
            xF = ub.Alloc<float>(HW);
            shLF = ub.Alloc<float>(HW);
            shRF = ub.Alloc<float>(HW);
        }
        outUb = ub.Alloc<half>(HW);
    } else {
        xF = xRaw[BLOCK];
        shLF = shL;
        shRF = shR;
        outUb = sum0;
    }
    auto wUb = ub.Alloc<T, 16U>();
    auto bUb = ub.Alloc<float, 8U>();
    auto xData = xRaw[BLOCK];
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(ch) * 9ULL], DataCopyExtParams{1U, 9U * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[ch], DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(0);
    DataCopy(xData, xGm[gmOff], HW);
    SetFlag<HardEvent::MTE2_V>(0);
    Duplicate(xRaw, static_cast<T>(0), BLOCK);
    Duplicate(xRaw[BLOCK + HW], static_cast<T>(0), BLOCK);
    if constexpr (sizeof(T) == 2) {
        if (useMixH) {
            Duplicate(sum0, 0.0f, HW);
            Duplicate(sum1, 0.0f, HW);
            Duplicate(sum2, 0.0f, HW);
        }
    }
    const uint32_t patWords = (HW + BLOCK + 63U) >> 6;
    if constexpr (sizeof(T) == 2) {
        patR64.SetValue(0, DwBits::kAlignDown32768Wide);
    } else {
        patR64.SetValue(0, DwBits::kAlignDown128Wide);
    }
    patL64.SetValue(0, DwBits::kAlignDown2Wide);
    for (uint32_t i = 1U; i < patWords; ++i) {
        patR64.SetValue(i, ~0ULL);
        patL64.SetValue(i, ~0ULL);
    }
    // RAW 保护：Scalar 写完 patR64/patL64 后再由 PIPE_V vreducev2 读取
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    if constexpr (sizeof(T) == 2) {
        set_vector_mask(0, HW + 15U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(xRaw.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patR64.GetPhyAddr()), 1, 1, 0, 8, 0);
        set_vector_mask(0, HW + 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(xData.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patL64.GetPhyAddr()), 1, 1, 0, 8, 0);
    } else {
        set_vector_mask(0, HW + 7U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xRaw.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patR64.GetPhyAddr()), 1, 1, 0, 8, 0);
        set_vector_mask(0, HW + 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xData.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patL64.GetPhyAddr()), 1, 1, 0, 8, 0);
    }
    SetMaskNorm();
    ResetMask();
    if constexpr (sizeof(T) == 2) {
        if (!useMixH)
            Cast(xF, xData, RoundMode::CAST_NONE, HW);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == 2) {
        if (W == 8U) {
            const uint32_t reps128 = HW >> 7;
            const uint32_t remE = HW & 127U;
            uint64_t lm8[2] = {DwBits::kRepeatEveryByte, DwBits::kRepeatEveryByte};
            uint64_t rm8[2] = {DwBits::kLastLanePerByte, DwBits::kLastLanePerByte};
            if (reps128 > 0U) {
                Duplicate(shL, static_cast<half>(0), lm8, static_cast<uint8_t>(reps128), 1, 8);
                Duplicate(shR, static_cast<half>(0), rm8, static_cast<uint8_t>(reps128), 1, 8);
            }
            if (remE > 0U) {
                const uint32_t off = reps128 << 7;
                const uint64_t mLo = (remE >= 64U) ? ~0ULL : ((1ULL << remE) - 1ULL);
                const uint64_t mHi = (remE > 64U) ? ((1ULL << (remE - 64U)) - 1ULL) : 0ULL;
                uint64_t lmT[2] = {lm8[0] & mLo, lm8[1] & mHi};
                uint64_t rmT[2] = {rm8[0] & mLo, rm8[1] & mHi};
                Duplicate(shL[off], static_cast<half>(0), lmT, 1, 1, 8);
                Duplicate(shR[off], static_cast<half>(0), rmT, 1, 1, 8);
            }
        } else {
            const uint8_t complete = static_cast<uint8_t>(H >> 3);
            const uint8_t tail = static_cast<uint8_t>(H & 7U);
            if (complete > 0U) {
                uint64_t lm16[2] = {DwBits::kRepeatEvery16Bits, DwBits::kRepeatEvery16Bits};
                uint64_t rm16[2] = {DwBits::kLastLanePer16, DwBits::kLastLanePer16};
                Duplicate(shL, static_cast<half>(0), lm16, complete, 1, 8);
                Duplicate(shR, static_cast<half>(0), rm16, complete, 1, 8);
            }
            if (tail > 0U) {
                const uint32_t tailOff = static_cast<uint32_t>(complete) * 128U;
                uint64_t lmT[2] = {1ULL, 0ULL};
                uint64_t rmT[2] = {1ULL << 15U, 0ULL};
                Duplicate(shL[tailOff], static_cast<half>(0), lmT, tail, 1, 1);
                Duplicate(shR[tailOff], static_cast<half>(0), rmT, tail, 1, 1);
            }
        }
    } else {
        const uint8_t rowStride = static_cast<uint8_t>(W / 8U);
        const uint8_t groupStride = static_cast<uint8_t>(8U * rowStride);
        const uint8_t complete = static_cast<uint8_t>(H >> 3);
        const uint8_t tail = static_cast<uint8_t>(H & 7U);
        const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * W;
        if (complete > 0U) {
            uint64_t lm[2] = {DwBits::kRepeatEveryByte, 0ULL};
            uint64_t rm[2] = {DwBits::kLastLanePerByte, 0ULL};
            Duplicate(shL, 0.0f, lm, complete, rowStride, groupStride);
            Duplicate(shR[W - 8U], 0.0f, rm, complete, rowStride, groupStride);
        }
        if (tail > 0U) {
            uint64_t lmT[2] = {1ULL, 0ULL};
            uint64_t rmT[2] = {1ULL << 7U, 0ULL};
            Duplicate(shL[tailOff], 0.0f, lmT, tail, 1, rowStride);
            Duplicate(shR[tailOff + W - 8U], 0.0f, rmT, tail, 1, rowStride);
        }
    }
    ResetMask();
    if constexpr (sizeof(T) == 2) {
        if (!useMixH) {
            PipeBarrier<PIPE_V>();
            Cast(shLF, shL, RoundMode::CAST_NONE, HW);
            Cast(shRF, shR, RoundMode::CAST_NONE, HW);
        }
    }
    WaitFlag<HardEvent::MTE2_S>(0);
    const T w0 = wUb.GetValue(0), w1 = wUb.GetValue(1), w2 = wUb.GetValue(2);
    const T w3 = wUb.GetValue(3), w4 = wUb.GetValue(4), w5 = wUb.GetValue(5);
    const T w6 = wUb.GetValue(6), w7 = wUb.GetValue(7), w8 = wUb.GetValue(8);
    const float bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
    PipeBarrier<PIPE_V>();
    const uint32_t hm1W = HW - W;
    if constexpr (sizeof(T) == 2) {
        if (useMixH) {
            // W>=16 时 W*2B 严格 32B 对齐：直接 3-acc 混合精度 Axpy<float,half> 省去 3 遍 Cast 与 6 道屏障。
            Axpy(sum0, shL, w3, HW);
            Axpy(sum1, xData, w4, HW);
            Axpy(sum2, shR, w5, HW);
            if (hm1W > 0U) {
                PipeBarrier<PIPE_V>();
                Axpy(sum0[W], shL, w0, hm1W);
                Axpy(sum1[W], xData, w1, hm1W);
                Axpy(sum2[W], shR, w2, hm1W);
                PipeBarrier<PIPE_V>();
                Axpy(sum0, shL[W], w6, hm1W);
                Axpy(sum1, xData[W], w7, hm1W);
                Axpy(sum2, shR[W], w8, hm1W);
            }
        } else {
            Muls(sum0, shLF, static_cast<float>(w3), HW);
            Muls(sum1, xF, static_cast<float>(w4), HW);
            Muls(sum2, shRF, static_cast<float>(w5), HW);
            if (hm1W > 0U) {
                PipeBarrier<PIPE_V>();
                Axpy(sum0[W], shLF, static_cast<float>(w0), hm1W);
                Axpy(sum1[W], xF, static_cast<float>(w1), hm1W);
                Axpy(sum2[W], shRF, static_cast<float>(w2), hm1W);
                PipeBarrier<PIPE_V>();
                Axpy(sum0, shLF[W], static_cast<float>(w6), hm1W);
                Axpy(sum1, xF[W], static_cast<float>(w7), hm1W);
                Axpy(sum2, shRF[W], static_cast<float>(w8), hm1W);
            }
        }
    } else {
        Muls(sum0, shLF, w3, HW);
        Muls(sum1, xF, w4, HW);
        Muls(sum2, shRF, w5, HW);
        if (hm1W > 0U) {
            PipeBarrier<PIPE_V>();
            Axpy(sum0[W], shLF, w0, hm1W);
            Axpy(sum1[W], xF, w1, hm1W);
            Axpy(sum2[W], shRF, w2, hm1W);
            PipeBarrier<PIPE_V>();
            Axpy(sum0, shLF[W], w6, hm1W);
            Axpy(sum1, xF[W], w7, hm1W);
            Axpy(sum2, shRF[W], w8, hm1W);
        }
    }
    PipeBarrier<PIPE_V>();
    Add(sum0, sum0, sum1, HW);
    if (d.hasBias)
        Adds(sum2, sum2, bv, HW);
    PipeBarrier<PIPE_V>();
    Add(sum0, sum0, sum2, HW);
    if constexpr (sizeof(T) == 2) {
        PipeBarrier<PIPE_V>();
        Cast(outUb, sum0, RoundMode::CAST_RINT, HW);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(yGm[gmOff], outUb, HW);
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunBurstK3ZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                              const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalPlanes = static_cast<uint64_t>(d.taskCount);
    const uint64_t pBeg = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>((bid * static_cast<uint32_t>(totalPlanes)) / bnum)
                              : ((static_cast<uint64_t>(bid) * totalPlanes) / static_cast<uint64_t>(bnum));
    const uint64_t pEnd = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>(((bid + 1U) * static_cast<uint32_t>(totalPlanes)) / bnum)
                              : ((static_cast<uint64_t>(bid + 1U) * totalPlanes) / static_cast<uint64_t>(bnum));
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    constexpr uint32_t MAX_STRIDE = (sizeof(T) == 2) ? 8192U : 4096U;
    constexpr uint32_t MAX_PAT_BYTES = (((MAX_STRIDE + BLOCK + 255U) / 256U) * 32U) + 64U;
    using PatT = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t myPlanes = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t myElems = myPlanes * HW;
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t pBegC =
        (d.n == 1) ? static_cast<uint32_t>(pBeg)
                   : ((pBeg <= DwBits::kLowWordMask) ? (static_cast<uint32_t>(pBeg) % chTotal)
                                                     : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal)));
    const bool localContig =
        (static_cast<uint64_t>(pBegC) + static_cast<uint64_t>(myPlanes) <= static_cast<uint64_t>(chTotal)) &&
        (myPlanes <= 256U);
    const uint32_t wbBase = localContig ? pBegC : 0U;
    const uint32_t wbCnt = localContig ? myPlanes : chTotal;
    const uint64_t gmOff = pBeg * static_cast<uint64_t>(HW);
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // 在 UB 容量范围内跨多个平面组织向量。
    const uint32_t xpMaxE = (sizeof(T) == 2)
                                ? (((W & 15U) == 0U) ? 4096U : 2048U)
                                : ((static_cast<uint64_t>(d.tileWidth) >= 140ULL * 1024ULL) ? 4096U : 2048U);
    const bool useCrossPlane =
        localContig && (HW <= 512U) && ((W & 7U) == 0U) && (myPlanes >= 2U) && (myPlanes <= 16U) && (myElems <= xpMaxE);
    const bool useMixedHalf = useCrossPlane && (sizeof(T) == 2) && ((W & 15U) == 0U);
    const bool useHalfW8Single = (!useCrossPlane) && (sizeof(T) == 2) && (W == 8U) && (HW <= 256U);
    // 短平面用多个累加器减少相邻向量操作之间的依赖。
    const bool use3Acc = (HW <= 1024U);
    const bool smallAlloc = useCrossPlane || useHalfW8Single;
    const uint32_t xBufE = smallAlloc ? (myElems + 2U * BLOCK) : (MAX_STRIDE + 2U * BLOCK);
    const uint32_t sumBufE = smallAlloc ? myElems : MAX_STRIDE;
    const uint32_t accBufE = useCrossPlane ? myElems : (use3Acc ? HW : 8U);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    // 全部 Duplicate 目标连续置顶，最高末端 <=53,440 B (52.2 KiB) << 64 KiB
    auto zero64 = ub.Alloc<float, 64U>();
    auto xRaw = ub.Alloc<T>(xBufE);
    auto patU8 = ub.Alloc<uint8_t, 2U * MAX_PAT_BYTES>();
    auto shL = ub.Alloc<T>(sumBufE);
    auto shR = ub.Alloc<T>(sumBufE);
    // 以下累加器与辅助缓冲均不使用 Duplicate（累加器通过 zero64 模板 Copy 清零）
    auto sumUb = ub.Alloc<float>(sumBufE);
    auto sum1 = ub.Alloc<float>(accBufE);
    auto sum2 = ub.Alloc<float>(accBufE);
    auto wUb = ub.Alloc<T, 2320U>();
    auto bUb = ub.Alloc<float, 256U>();
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2)
        outUb = ub.Alloc<half>(sumBufE);
    else
        outUb = sumUb;
    LocalTensor<float> xF, shLF, shRF, wTapF, wPat, bPat;
    LocalTensor<T> wTap;
    LocalTensor<half> wPatHalf;
    LocalTensor<uint32_t> wIdx;
    if (useCrossPlane) {
        if constexpr (sizeof(T) == 2) {
            if (useMixedHalf) {
                wPatHalf = ub.Alloc<half, 2304U>();
            } else {
                xF = ub.Alloc<float>(myElems);
                shLF = ub.Alloc<float>(myElems);
                shRF = ub.Alloc<float>(myElems);
                wTapF = ub.Alloc<float, 144U>();
                wPat = ub.Alloc<float, 1152U>();
            }
        } else {
            xF = xRaw[BLOCK];
            shLF = shL;
            shRF = shR;
            wPat = ub.Alloc<float, 1152U>();
        }
        wIdx = ub.Alloc<uint32_t, 144U>();
        wTap = ub.Alloc<T, 144U>();
        if constexpr (sizeof(T) == 4)
            wTapF = wTap;
        bPat = ub.Alloc<float, 128U>();
    } else if (useHalfW8Single) {
        xF = ub.Alloc<float>(HW);
        shLF = ub.Alloc<float>(HW);
        shRF = ub.Alloc<float>(HW);
    }
    auto xData = xRaw[BLOCK];
    const uint32_t patBytes = (((myElems + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t patWords = patBytes / static_cast<uint32_t>(sizeof(PatT));
    auto patR1 = patU8.template ReinterpretCast<PatT>();
    auto patL1 = patU8[MAX_PAT_BYTES].template ReinterpretCast<PatT>();
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * 9ULL], DataCopyExtParams{1U, wbCnt * 9U * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        const uint32_t bAl = ((wbCnt + 7U) / 8U) * 8U;
        const uint8_t bPad = static_cast<uint8_t>(bAl - wbCnt);
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
    }
    if (!useCrossPlane)
        SetFlag<HardEvent::MTE2_S>(0);
    DataCopy(xData, xGm[gmOff], myElems);
    SetFlag<HardEvent::MTE2_V>(0);
    Duplicate(zero64, 0.0f, 64U);
    Duplicate(xRaw, static_cast<T>(0), BLOCK);
    Duplicate(xRaw[BLOCK + myElems], static_cast<T>(0), BLOCK);
    Duplicate(patR1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
    Duplicate(patL1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
    if (useCrossPlane && useMixedHalf) {
        PipeBarrier<PIPE_V>();
        ZeroF32ByTemplate(sumUb, zero64, myElems);
        ZeroF32ByTemplate(sum1, zero64, myElems);
        ZeroF32ByTemplate(sum2, zero64, myElems);
    }
    if constexpr (sizeof(T) == 2) {
        patR1.SetValue(0, static_cast<uint16_t>(DwBits::kHalfWordHighBit));
        patL1.SetValue(0, static_cast<uint16_t>(DwBits::kExceptFirstLane));
    } else {
        patR1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown128));
        patL1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown2));
    }
    for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
        patR1.SetValue(bi, static_cast<PatT>(~PatT(0)));
        patL1.SetValue(bi, static_cast<PatT>(~PatT(0)));
    }
    if (useCrossPlane) {
        auto wIdxI = wIdx.template ReinterpretCast<int32_t>();
        for (uint32_t p = 0U; p < 16U; ++p) {
            wIdxI.SetValue(p, static_cast<int32_t>((p < myPlanes ? p : 0U) * 9U * EB));
        }
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    if (useCrossPlane) {
        auto wIdxI = wIdx.template ReinterpretCast<int32_t>();
        for (uint32_t tap = 1U; tap < 9U; ++tap) {
            Adds(wIdxI[tap * 16U], wIdxI, static_cast<int32_t>(tap * EB), 16);
        }
    }
    WaitFlag<HardEvent::MTE2_V>(0);
    PipeBarrier<PIPE_V>();
    // Shift ALL planes in 2 single vreducev2 instructions, overlapped with independent wUb/bUb prep (folds 3 serial PipeBarriers!)
    SetMaskCount();
    if constexpr (sizeof(T) == 2) {
        set_vector_mask(0, myElems + BLOCK - 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(xRaw.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        set_vector_mask(0, myElems + 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(xData.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
    } else {
        set_vector_mask(0, myElems + BLOCK - 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xRaw.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        set_vector_mask(0, myElems + 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xData.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
    }
    SetMaskNorm();
    ResetMask();
    if (useCrossPlane) {
        Gather(wTap, wUb, wIdx, 0U, 144U);
        if (d.hasBias) {
            Brcb(bPat, bUb, static_cast<uint8_t>((myPlanes + 7U) / 8U), BrcbRepeatParams{1, 8});
        }
        if constexpr (sizeof(T) == 2) {
            if (!useMixedHalf) {
                Cast(xF, xData, RoundMode::CAST_NONE, myElems);
            }
        }
    }
    PipeBarrier<PIPE_V>();
    {
        if (sizeof(T) == 2 && W == 8U) {
            const uint32_t reps128 = myElems >> 7;
            const uint32_t remE = myElems & 127U;
            uint64_t lm8[2] = {DwBits::kRepeatEveryByte, DwBits::kRepeatEveryByte};
            uint64_t rm8[2] = {DwBits::kLastLanePerByte, DwBits::kLastLanePerByte};
            if (reps128 > 0U) {
                Duplicate(shL, static_cast<T>(0), lm8, static_cast<uint8_t>(reps128), 1, 8);
                Duplicate(shR, static_cast<T>(0), rm8, static_cast<uint8_t>(reps128), 1, 8);
            }
            if (remE > 0U) {
                const uint32_t off = reps128 << 7;
                const uint64_t mLo = (remE >= 64U) ? ~0ULL : ((1ULL << remE) - 1ULL);
                const uint64_t mHi = (remE > 64U) ? ((1ULL << (remE - 64U)) - 1ULL) : 0ULL;
                uint64_t lmT[2] = {lm8[0] & mLo, lm8[1] & mHi};
                uint64_t rmT[2] = {rm8[0] & mLo, rm8[1] & mHi};
                Duplicate(shL[off], static_cast<T>(0), lmT, 1, 1, 8);
                Duplicate(shR[off], static_cast<T>(0), rmT, 1, 1, 8);
            }
        } else {
            const uint32_t rows = myPlanes * H;
            const uint8_t rowStride = static_cast<uint8_t>(W / BLOCK);
            const uint8_t groupStride = static_cast<uint8_t>(8U * rowStride);
            const uint8_t complete = static_cast<uint8_t>(rows >> 3);
            const uint8_t tail = static_cast<uint8_t>(rows & 7U);
            const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * W;
            if (complete > 0U) {
                uint64_t lm[2] = {sizeof(T) == 2 ? DwBits::kRepeatEvery16Bits : DwBits::kRepeatEveryByte,
                                  sizeof(T) == 2 ? DwBits::kRepeatEvery16Bits : 0ULL};
                uint64_t rm[2] = {sizeof(T) == 2 ? DwBits::kLastLanePer16 : DwBits::kLastLanePerByte,
                                  sizeof(T) == 2 ? DwBits::kLastLanePer16 : 0ULL};
                Duplicate(shL, static_cast<T>(0), lm, complete, rowStride, groupStride);
                Duplicate(shR[W - BLOCK], static_cast<T>(0), rm, complete, rowStride, groupStride);
            }
            if (tail > 0U) {
                uint64_t lm[2] = {1ULL, 0ULL};
                uint64_t rm[2] = {1ULL << (BLOCK - 1U), 0ULL};
                Duplicate(shL[tailOff], static_cast<T>(0), lm, tail, 1, rowStride);
                Duplicate(shR[tailOff + W - BLOCK], static_cast<T>(0), rm, tail, 1, rowStride);
            }
        }
        ResetMask();
        if (useCrossPlane) {
            if constexpr (sizeof(T) == 2) {
                if (useMixedHalf)
                    Brcb(wPatHalf, wTap, 18U, BrcbRepeatParams{1, 8});
                else
                    Cast(wTapF, wTap, RoundMode::CAST_NONE, 144U);
            } else {
                Brcb(wPat, wTapF, 18U, BrcbRepeatParams{1, 8});
            }
        }
        PipeBarrier<PIPE_V>();
    }
    const uint32_t hm1W = (H - 1U) * W;
    if (useCrossPlane) {
        const uint8_t hwBlkF32 = static_cast<uint8_t>(HW / 8U);
        if constexpr (sizeof(T) == 2) {
            if (!useMixedHalf) {
                Cast(shLF, shL, RoundMode::CAST_NONE, myElems);
                Cast(shRF, shR, RoundMode::CAST_NONE, myElems);
                Brcb(wPat, wTapF, 18U, BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (sizeof(T) == 2) {
            if (useMixedHalf) {
                const uint8_t hwBlkF16 = static_cast<uint8_t>(HW / 16U);
                const BinaryRepeatParams mpRepH{1, 1, 0, hwBlkF32, hwBlkF16, 1};
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst<float, half>(sumUb[W + col], shL[col], wPatHalf[0U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum1[col], shL[W + col], wPatHalf[6U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum2[W + col], xData[col], wPatHalf[1U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst<float, half>(sumUb[W + col], shR[col], wPatHalf[2U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum1[col], xData[W + col], wPatHalf[7U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum2[col], shR[W + col], wPatHalf[8U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < HW; col += 64U) {
                    const uint32_t m = (HW - col > 64U) ? 64U : (HW - col);
                    MulAddDst<float, half>(sumUb[col], shL[col], wPatHalf[3U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum1[col], xData[col], wPatHalf[4U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                    MulAddDst<float, half>(sum2[col], shR[col], wPatHalf[5U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(myPlanes), mpRepH);
                }
            } else {
                const BinaryRepeatParams mpRep{1, 1, 0, hwBlkF32, hwBlkF32, 1};
                // 首 3 tap（中心行 w3/w4/w5 覆盖全 HW 元素）直接用 Mul 覆写 sumUb/sum1/sum2，省去 3 遍清零写。
                for (uint32_t col = 0U; col < HW; col += 64U) {
                    const uint32_t m = (HW - col > 64U) ? 64U : (HW - col);
                    Mul(sumUb[col], shLF[col], wPat[3U * 128U], static_cast<uint64_t>(m),
                        static_cast<uint8_t>(myPlanes), mpRep);
                    Mul(sum1[col], xF[col], wPat[4U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(myPlanes),
                        mpRep);
                    Mul(sum2[col], shRF[col], wPat[5U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(myPlanes),
                        mpRep);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst(sumUb[W + col], shLF[col], wPat[0U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(myPlanes), mpRep);
                    MulAddDst(sum1[col], shLF[W + col], wPat[6U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(myPlanes), mpRep);
                    MulAddDst(sum2[W + col], xF[col], wPat[1U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(myPlanes), mpRep);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst(sumUb[W + col], shRF[col], wPat[2U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(myPlanes), mpRep);
                    MulAddDst(sum1[col], xF[W + col], wPat[7U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(myPlanes), mpRep);
                    MulAddDst(sum2[col], shRF[W + col], wPat[8U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(myPlanes), mpRep);
                }
            }
        } else {
            const BinaryRepeatParams mpRep{1, 1, 0, hwBlkF32, hwBlkF32, 1};
            for (uint32_t col = 0U; col < HW; col += 64U) {
                const uint32_t m = (HW - col > 64U) ? 64U : (HW - col);
                Mul(sumUb[col], shLF[col], wPat[3U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(myPlanes),
                    mpRep);
                Mul(sum1[col], xF[col], wPat[4U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(myPlanes),
                    mpRep);
                Mul(sum2[col], shRF[col], wPat[5U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(myPlanes),
                    mpRep);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0U; col < hm1W; col += 64U) {
                const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                MulAddDst(sumUb[W + col], shLF[col], wPat[0U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(myPlanes), mpRep);
                MulAddDst(sum1[col], shLF[W + col], wPat[6U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(myPlanes), mpRep);
                MulAddDst(sum2[W + col], xF[col], wPat[1U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(myPlanes), mpRep);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0U; col < hm1W; col += 64U) {
                const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                MulAddDst(sumUb[W + col], shRF[col], wPat[2U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(myPlanes), mpRep);
                MulAddDst(sum1[col], xF[W + col], wPat[7U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(myPlanes), mpRep);
                MulAddDst(sum2[col], shRF[W + col], wPat[8U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(myPlanes), mpRep);
            }
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        Add(sumUb, sumUb, sum1, myElems);
        if (d.hasBias) {
            const uint8_t hwBlkF32Add = static_cast<uint8_t>(HW / 8U);
            for (uint32_t col = 0U; col < HW; col += 64U) {
                const uint32_t curM = (HW - col > 64U) ? 64U : (HW - col);
                Add(sum2[col], sum2[col], bPat, static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes),
                    BinaryRepeatParams{1, 1, 0, hwBlkF32Add, hwBlkF32Add, 1});
            }
            ResetMask();
        }
        PipeBarrier<PIPE_V>();
        Add(sumUb, sumUb, sum2, myElems);
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            Cast(outUb, sumUb, RoundMode::CAST_RINT, myElems);
        }
        if (d.pad == 1) {
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(yGm[gmOff], outUb, myElems);
            return;
        }
    } else {
        WaitFlag<HardEvent::MTE2_S>(0);
        const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
        uint32_t curCh = pBegC;
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            const uint32_t pOff = p * HW;
            const uint32_t wbIdx = localContig ? p : curCh;
            const uint32_t wOff = wbIdx * 9U;
            const T w0 = wUb.GetValue(wOff + 0U), w1 = wUb.GetValue(wOff + 1U), w2 = wUb.GetValue(wOff + 2U);
            const T w3 = wUb.GetValue(wOff + 3U), w4 = wUb.GetValue(wOff + 4U), w5 = wUb.GetValue(wOff + 5U);
            const T w6 = wUb.GetValue(wOff + 6U), w7 = wUb.GetValue(wOff + 7U), w8 = wUb.GetValue(wOff + 8U);
            const float bv = d.hasBias ? bUb.GetValue(wbIdx) : 0.0f;
            if (useHalfW8Single) {
                // FP16 W==8 逐面零表零 Gather 快径：3 条 1-repeat Cast 转 FP32 使 +W=+8 float=+32B 严格对齐，接 3-acc Axpy<float,float> + 标准末尾 Bias
                auto dst0 = sumUb[pOff];
                Cast(xF, xData[pOff], RoundMode::CAST_NONE, HW);
                Cast(shLF, shL[pOff], RoundMode::CAST_NONE, HW);
                Cast(shRF, shR[pOff], RoundMode::CAST_NONE, HW);
                ZeroF32ByTemplate(dst0, zero64, HW);
                ZeroF32ByTemplate(sum1, zero64, HW);
                ZeroF32ByTemplate(sum2, zero64, HW);
                PipeBarrier<PIPE_V>();
                const UnaryRepeatParams axRepF{1, 1, 8, 8};
                const float fw0 = static_cast<float>(w0), fw1 = static_cast<float>(w1), fw2 = static_cast<float>(w2);
                const float fw3 = static_cast<float>(w3), fw4 = static_cast<float>(w4), fw5 = static_cast<float>(w5);
                const float fw6 = static_cast<float>(w6), fw7 = static_cast<float>(w7), fw8 = static_cast<float>(w8);
                SetMaskCount();
                SetVectorMask<float, MaskMode::COUNTER>(0, hm1W);
                Axpy<float, float, false>(dst0[W], shLF, fw0, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                Axpy<float, float, false>(sum1, shLF[W], fw6, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                Axpy<float, float, false>(sum2[W], xF, fw1, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                PipeBarrier<PIPE_V>();
                Axpy<float, float, false>(dst0[W], shRF, fw2, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                Axpy<float, float, false>(sum1, xF[W], fw7, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                Axpy<float, float, false>(sum2, shRF[W], fw8, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                PipeBarrier<PIPE_V>();
                SetVectorMask<float, MaskMode::COUNTER>(0, HW);
                Axpy<float, float, false>(dst0, shLF, fw3, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                Axpy<float, float, false>(sum1, xF, fw4, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                Axpy<float, float, false>(sum2, shRF, fw5, uint64_t(MASK_PLACEHOLDER), 1, axRepF);
                SetMaskNorm();
                ResetMask();
                PipeBarrier<PIPE_V>();
                Add(dst0, dst0, sum1, HW);
                PipeBarrier<PIPE_V>();
                Add(dst0, dst0, sum2, HW);
                if (d.hasBias) {
                    PipeBarrier<PIPE_V>();
                    Adds(dst0, dst0, bv, HW);
                }
                PipeBarrier<PIPE_V>();
            } else {
                auto dst0 = sumUb[pOff];
                if (use3Acc) {
                    if constexpr (sizeof(T) == 4) {
                        Muls(dst0, shL[pOff], w3, HW);
                        Muls(sum1, xData[pOff], w4, HW);
                        Muls(sum2, shR[pOff], w5, HW);
                        PipeBarrier<PIPE_V>();
                        SetMaskCount();
                        SetVectorMask<float, MaskMode::COUNTER>(0, hm1W);
                        Axpy<float, float, false>(dst0[W], shL[pOff], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, float, false>(sum1, shL[pOff + W], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, float, false>(sum2[W], xData[pOff], w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                        Axpy<float, float, false>(dst0[W], shR[pOff], w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, float, false>(sum1, xData[pOff + W], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, float, false>(sum2, shR[pOff + W], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        SetMaskNorm();
                        ResetMask();
                    } else {
                        ZeroF32ByTemplate(dst0, zero64, HW);
                        ZeroF32ByTemplate(sum1, zero64, HW);
                        ZeroF32ByTemplate(sum2, zero64, HW);
                        PipeBarrier<PIPE_V>();
                        SetMaskCount();
                        SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
                        Axpy<float, T, false>(dst0[W], shL[pOff], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, T, false>(sum1, shL[pOff + W], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, T, false>(sum2[W], xData[pOff], w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                        Axpy<float, T, false>(dst0[W], shR[pOff], w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, T, false>(sum1, xData[pOff + W], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, T, false>(sum2, shR[pOff + W], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                        SetVectorMask<T, MaskMode::COUNTER>(0, HW);
                        Axpy<float, T, false>(dst0, shL[pOff], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, T, false>(sum1, xData[pOff], w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        Axpy<float, T, false>(sum2, shR[pOff], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        SetMaskNorm();
                        ResetMask();
                    }
                    PipeBarrier<PIPE_V>();
                    Add(dst0, dst0, sum1, HW);
                    PipeBarrier<PIPE_V>();
                    Add(dst0, dst0, sum2, HW);
                    if (d.hasBias) {
                        PipeBarrier<PIPE_V>();
                        Adds(dst0, dst0, bv, HW);
                    }
                    if (p + 1U < myPlanes || sizeof(T) == 2)
                        PipeBarrier<PIPE_V>();
                } else {
                    const bool fp32NoBias = (sizeof(T) == 4) && (!d.hasBias);
                    if constexpr (sizeof(T) == 4) {
                        if (!d.hasBias)
                            Muls(dst0, xData[pOff], w4, HW);
                        else
                            ZeroF32ByTemplate(dst0, zero64, HW);
                    } else {
                        ZeroF32ByTemplate(dst0, zero64, HW);
                    }
                    PipeBarrier<PIPE_V>();
                    SetMaskCount();
                    SetVectorMask<T, MaskMode::COUNTER>(0, hm1W);
                    Axpy<float, T, false>(dst0[W], shL[pOff], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(dst0[W], xData[pOff], w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(dst0[W], shR[pOff], w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(dst0, shL[pOff + W], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(dst0, xData[pOff + W], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, T, false>(dst0, shR[pOff + W], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<T, MaskMode::COUNTER>(0, HW);
                    Axpy<float, T, false>(dst0, shL[pOff], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    if (!fp32NoBias) {
                        Axpy<float, T, false>(dst0, xData[pOff], w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                    }
                    Axpy<float, T, false>(dst0, shR[pOff], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    SetMaskNorm();
                    ResetMask();
                    if (d.hasBias) {
                        Adds(dst0, dst0, bv, HW);
                        if (p + 1U < myPlanes || sizeof(T) == 2)
                            PipeBarrier<PIPE_V>();
                    } else if (sizeof(T) == 2 && p + 1U == myPlanes) {
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            ++curCh;
            if (curCh == chTotal)
                curCh = 0U;
        }
        if constexpr (sizeof(T) == 2) {
            Cast(outUb, sumUb, RoundMode::CAST_RINT, myElems);
        }
    }
    if (d.pad == 1) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(yGm[gmOff], outUb, myElems);
        return;
    }
    // P=0 输出压实：pad=1 内部 (1..H-2, 1..W-2) 与 P=0 逐比特等价（含边界 NaN/Inf）；复用 patL1 填按行位掩码并单条 vreducev2 压至 shL 后 1D 写回
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(1); // WAR: 保护前序 vreducev2(shR, patL1) 读完 patL1 再由标量覆写
    WaitFlag<HardEvent::V_S>(1);
    auto patOut = patU8[MAX_PAT_BYTES];
    const uint32_t rowBytes = W >> 3;
    const uint32_t maskBytes = myElems >> 3;
    const uint32_t maskBytesAl = ((myElems + 255U) / 256U) * 32U;
    if (rowBytes >= 2U && (rowBytes & 1U) == 0U) {
        auto patOut16 = patOut.template ReinterpretCast<uint16_t>();
        const uint32_t rowWords = rowBytes >> 1;
        const uint32_t maskWords = maskBytes >> 1;
        const uint32_t maskWordsAl = maskBytesAl >> 1;
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            const uint32_t pW = p * H * rowWords;
            for (uint32_t w = 0U; w < rowWords; ++w) {
                patOut16.SetValue(pW + w, uint16_t(0U));
                patOut16.SetValue(pW + (H - 1U) * rowWords + w, uint16_t(0U));
            }
            for (uint32_t r = 1U; r + 1U < H; ++r) {
                const uint32_t rW = pW + r * rowWords;
                if (rowWords == 1U) {
                    patOut16.SetValue(rW, uint16_t(DwBits::kInteriorLanes));
                } else {
                    patOut16.SetValue(rW, uint16_t(DwBits::kExceptFirstLane));
                    for (uint32_t w = 1U; w + 1U < rowWords; ++w) {
                        patOut16.SetValue(rW + w, uint16_t(DwBits::kFullHalfWord));
                    }
                    patOut16.SetValue(rW + rowWords - 1U, uint16_t(DwBits::kExceptLastLane));
                }
            }
        }
        for (uint32_t w = maskWords; w < maskWordsAl; ++w) {
            patOut16.SetValue(w, uint16_t(0U));
        }
    } else {
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            const uint32_t pByte = p * H * rowBytes;
            for (uint32_t b = 0U; b < rowBytes; ++b) {
                patOut.SetValue(pByte + b, uint8_t(0U));
                patOut.SetValue(pByte + (H - 1U) * rowBytes + b, uint8_t(0U));
            }
            for (uint32_t r = 1U; r + 1U < H; ++r) {
                const uint32_t rByte = pByte + r * rowBytes;
                if (rowBytes == 1U) {
                    patOut.SetValue(rByte, uint8_t(DwBits::kInteriorOfEight));
                } else {
                    patOut.SetValue(rByte, uint8_t(DwBits::kSkipFirstOfEight));
                    for (uint32_t b = 1U; b + 1U < rowBytes; ++b) {
                        patOut.SetValue(rByte + b, uint8_t(DwBits::kLowByte));
                    }
                    patOut.SetValue(rByte + rowBytes - 1U, uint8_t(DwBits::kLowSevenBits));
                }
            }
        }
        for (uint32_t b = maskBytes; b < maskBytesAl; ++b) {
            patOut.SetValue(b, uint8_t(0U));
        }
    }
    SetFlag<HardEvent::S_V>(1); // RAW: 标量填完 patOut -> vreducev2 读 patOut
    WaitFlag<HardEvent::S_V>(1);
    SetMaskCount();
    set_vector_mask(0, myElems);
    if constexpr (sizeof(T) == 2) {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(outUb.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patOut.GetPhyAddr()), 1, 1, 0, 8, 0);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(outUb.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patOut.GetPhyAddr()), 1, 1, 0, 8, 0);
    }
    SetMaskNorm();
    ResetMask();
    SetFlag<HardEvent::V_MTE3>(1); // RAW: vreducev2 写 shL -> DataCopyPad 读 shL
    WaitFlag<HardEvent::V_MTE3>(1);
    const uint32_t outPlane = (H - 2U) * (W - 2U);
    const uint32_t outTot = myPlanes * outPlane;
    DataCopyPad(yGm[pBeg * static_cast<uint64_t>(outPlane)], shL, DataCopyExtParams{1U, outTot * EB, 0U, 0U, 0U});
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunSmallK3UnalignedZeroTable(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                       const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalPlanes = static_cast<uint64_t>(d.taskCount);
    const uint64_t pBeg = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>((bid * static_cast<uint32_t>(totalPlanes)) / bnum)
                              : ((static_cast<uint64_t>(bid) * totalPlanes) / static_cast<uint64_t>(bnum));
    const uint64_t pEnd = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>(((bid + 1U) * static_cast<uint32_t>(totalPlanes)) / bnum)
                              : ((static_cast<uint64_t>(bid + 1U) * totalPlanes) / static_cast<uint64_t>(bnum));
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    using PatT = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t W_pad = static_cast<uint32_t>(d.layoutWidth);
    const uint32_t H_slot = (W_pad == 8U) ? ((H + 1U) & ~1U) : H;
    const uint32_t planePad = H_slot * W_pad;
    const uint32_t curP = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t curPad = curP * planePad;
    const uint32_t curOut = curP * HW;
    const uint32_t rawAl = ((curOut + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t idxAlloc = ((curPad + 63U) / 64U) * 64U;
    const uint32_t patBytes = (((curPad + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t patWords = patBytes / static_cast<uint32_t>(sizeof(PatT));
    const uint32_t patOutBytes = (((curPad + 255U) / 256U) * 32U) + 32U;
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t pBegC =
        (d.n == 1) ? static_cast<uint32_t>(pBeg)
                   : ((pBeg <= DwBits::kLowWordMask) ? (static_cast<uint32_t>(pBeg) % chTotal)
                                                     : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal)));
    const bool localContigAll =
        (static_cast<uint64_t>(pBegC) + static_cast<uint64_t>(curP) <= static_cast<uint64_t>(chTotal));
    const uint32_t wbBase = localContigAll ? pBegC : 0U;
    const uint32_t wbCnt = localContigAll ? curP : chTotal;
    const bool singlePlane = (curP == 1U);
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // 全部 Duplicate 目标连续置顶；zero64 供 curPad>2048 的高址 sum0/sum1/sum2 用 Copy 模板清零免疫 64 KiB 截断
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto zero64 = ub.Alloc<float, 64U>();
    auto inRaw = ub.Alloc<T>(rawAl + BLOCK);
    auto xRaw = ub.Alloc<T>(curPad + 2U * BLOCK);
    auto idxAll = ub.Alloc<uint32_t>(idxAlloc);
    auto patR1U8 = ub.Alloc<uint8_t>(patBytes);
    auto patL1U8 = ub.Alloc<uint8_t>(patBytes);
    auto patOutU8 = ub.Alloc<uint8_t>(patOutBytes);
    auto sum0 = ub.Alloc<float>(curPad);
    auto sum1 = ub.Alloc<float>(curPad);
    auto sum2 = ub.Alloc<float>(curPad);
    auto shL = ub.Alloc<T>(curPad);
    auto shR = ub.Alloc<T>(curPad);
    LocalTensor<float> xF, shLF, shRF;
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2) {
        xF = ub.Alloc<float>(curPad);
        shLF = ub.Alloc<float>(curPad);
        shRF = ub.Alloc<float>(curPad);
        outUb = ub.Alloc<half>(curPad);
    } else {
        xF = xRaw[BLOCK];
        shLF = shL;
        shRF = shR;
        outUb = sum0;
    }
    auto yPack = shL;
    auto wUb = ub.Alloc<T>(singlePlane ? 16U : (((wbCnt * 9U + BLOCK - 1U) / BLOCK) * BLOCK + BLOCK));
    auto bUb = ub.Alloc<float>(singlePlane ? 8U : 272U);
    LocalTensor<uint32_t> wIdx;
    LocalTensor<T> wTap;
    LocalTensor<float> wTapF, wPat, bPat;
    if (!singlePlane) {
        wIdx = ub.Alloc<uint32_t, 144U>();
        wTap = ub.Alloc<T, 144U>();
        if constexpr (sizeof(T) == 2)
            wTapF = ub.Alloc<float, 144U>();
        else
            wTapF = wTap;
        wPat = ub.Alloc<float, 1152U>();
        bPat = ub.Alloc<float, 128U>();
    }
    auto xData = xRaw[BLOCK];
    auto patR1 = patR1U8.template ReinterpretCast<PatT>();
    auto patL1 = patL1U8.template ReinterpretCast<PatT>();
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * 9ULL], DataCopyExtParams{1U, wbCnt * 9U * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        const uint32_t bAl = ((wbCnt + 7U) / 8U) * 8U;
        const uint8_t bPad = static_cast<uint8_t>(bAl - wbCnt);
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
    }
    const bool needMte2S = singlePlane || (d.hasBias && !localContigAll);
    if (needMte2S)
        SetFlag<HardEvent::MTE2_S>(0);
    DataCopyPad(inRaw, xGm[pBeg * static_cast<uint64_t>(HW)], DataCopyExtParams{1U, curOut * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    SetFlag<HardEvent::MTE2_V>(0);
    Duplicate(inRaw[rawAl], static_cast<T>(0), BLOCK);
    Duplicate(xRaw, static_cast<T>(0), BLOCK);
    Duplicate(xRaw[BLOCK + curPad], static_cast<T>(0), BLOCK);
    Duplicate(patR1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
    Duplicate(patL1[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
    if (H_slot == H) {
        const uint16_t p16 = (W_pad == 8U) ? static_cast<uint16_t>(((1U << W) - 1U) * DwBits::kRepeatByteTwice)
                                           : static_cast<uint16_t>((1U << W) - 1U);
        Duplicate(patOutU8.template ReinterpretCast<uint16_t>(), p16, patOutBytes >> 1);
    }
    if constexpr (sizeof(T) == 2) {
        patR1.SetValue(0, static_cast<uint16_t>(DwBits::kHalfWordHighBit));
        patL1.SetValue(0, static_cast<uint16_t>(DwBits::kExceptFirstLane));
    } else {
        patR1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown128));
        patL1.SetValue(0, static_cast<uint32_t>(DwBits::kAlignDown2));
    }
    for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
        patR1.SetValue(bi, static_cast<PatT>(~PatT(0)));
        patL1.SetValue(bi, static_cast<PatT>(~PatT(0)));
    }
    auto idxI32 = idxAll.template ReinterpretCast<int32_t>();
    for (uint32_t c = 0U; c < W_pad; ++c) {
        idxI32.SetValue(c, static_cast<int32_t>((c < W ? c : 0U) * EB));
    }
    if (H_slot > H) {
        const uint32_t validBits = (1U << W) - 1U;
        if (H == 7U) {
            const uint64_t p64 = static_cast<uint64_t>(validBits) * DwBits::kRepeatSevenBytes;
            auto pOut64 = patOutU8.template ReinterpretCast<uint64_t>();
            for (uint32_t p = 0U; p < curP; ++p)
                pOut64.SetValue(p, p64);
            for (uint32_t q = curP; q < (patOutBytes >> 3); ++q)
                pOut64.SetValue(q, 0ULL);
        } else {
            const uint8_t rb = static_cast<uint8_t>(validBits);
            for (uint32_t p = 0U; p < curP; ++p) {
                const uint32_t baseB = p * H_slot;
                for (uint32_t r = 0U; r < H_slot; ++r)
                    patOutU8.SetValue(baseB + r, (r < H) ? rb : uint8_t(0U));
            }
            for (uint32_t bi = curP * H_slot; bi < patOutBytes; ++bi)
                patOutU8.SetValue(bi, uint8_t(0U));
        }
    }
    if (!singlePlane) {
        auto wIdxI = wIdx.template ReinterpretCast<int32_t>();
        for (uint32_t p = 0U; p < 16U; ++p) {
            const uint32_t pUse = (p < curP) ? p : 0U;
            const uint32_t chIdx = localContigAll ? pUse : ((pBegC + pUse) % chTotal);
            wIdxI.SetValue(p, static_cast<int32_t>(chIdx * 9U * EB));
        }
    }
    // RAW 保护：Scalar 写完首块掩码与索引后再由 PIPE_V 读取
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    const int32_t rowInBytes = static_cast<int32_t>(W * EB);
    for (uint32_t readyR = 1U; readyR < H_slot; readyR <<= 1U) {
        const uint32_t takeR = (readyR < (H_slot - readyR)) ? readyR : (H_slot - readyR);
        AddsI32Normal(idxI32[readyR * W_pad], idxI32, static_cast<int32_t>(readyR) * rowInBytes, takeR * W_pad);
        PipeBarrier<PIPE_V>();
    }
    const int32_t planeInBytes = static_cast<int32_t>(HW * EB);
    for (uint32_t readyP = 1U; readyP < curP; readyP <<= 1U) {
        const uint32_t takeP = (readyP < (curP - readyP)) ? readyP : (curP - readyP);
        AddsI32Normal(idxI32[readyP * planePad], idxI32, static_cast<int32_t>(readyP) * planeInBytes, takeP * planePad);
        PipeBarrier<PIPE_V>();
    }
    {
        const int32_t oobByte = static_cast<int32_t>(rawAl * EB);
        const uint64_t m0 = (W_pad == 8U)
                                ? (((~((1ULL << W) - 1ULL)) & DwBits::kLowByteWide) * DwBits::kRepeatEveryByte)
                                : (((~((1ULL << W) - 1ULL)) & DwBits::kLowHalfWordMask) * DwBits::kRepeatEvery16Bits);
        uint64_t deadMask[2] = {m0, 0ULL};
        Duplicate(idxI32, oobByte, deadMask, static_cast<uint8_t>(idxAlloc >> 6), 1U, 8U);
        if (H_slot > H) {
            PipeBarrier<PIPE_V>();
            Duplicate(idxI32[H * W_pad], oobByte, static_cast<uint64_t>(W_pad), static_cast<uint8_t>(curP), 1U,
                      static_cast<uint8_t>(planePad >> 3));
        }
        ResetMask();
    }
    if (!singlePlane) {
        auto wIdxI = wIdx.template ReinterpretCast<int32_t>();
        for (uint32_t tap = 1U; tap < 9U; ++tap) {
            Adds(wIdxI[tap * 16U], wIdxI, static_cast<int32_t>(tap * EB), 16);
        }
    }
    const uint32_t hm1W = (H - 1U) * W_pad;
    WaitFlag<HardEvent::MTE2_V>(0);
    PipeBarrier<PIPE_V>();
    Gather(xData, inRaw, idxAll, 0U, curPad);
    if (singlePlane) {
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        if constexpr (sizeof(T) == 2) {
            set_vector_mask(0, curPad + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xRaw.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curPad + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xData.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        } else {
            set_vector_mask(0, curPad + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xRaw.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curPad + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xData.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        WaitFlag<HardEvent::MTE2_S>(0);
        const T w0 = wUb.GetValue(0), w1 = wUb.GetValue(1), w2 = wUb.GetValue(2);
        const T w3 = wUb.GetValue(3), w4 = wUb.GetValue(4), w5 = wUb.GetValue(5);
        const T w6 = wUb.GetValue(6), w7 = wUb.GetValue(7), w8 = wUb.GetValue(8);
        const float bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
        if constexpr (sizeof(T) == 2) {
            if (W_pad == 16U) {
                // W_pad==16 严格 32B 行对齐：免除 3 份 Cast(half->float)，直走混合精度 3-acc Axpy<float, half> + 偏置前置折叠
                Duplicate(sum0, bv, curPad);
                Duplicate(sum1, 0.0f, curPad);
                Duplicate(sum2, 0.0f, curPad);
                PipeBarrier<PIPE_V>();
                Axpy<float, half>(sum0, shL, w3, curPad);
                Axpy<float, half>(sum1, xData, w4, curPad);
                Axpy<float, half>(sum2, shR, w5, curPad);
                PipeBarrier<PIPE_V>();
                Axpy<float, half>(sum0[16U], shL, w0, hm1W);
                Axpy<float, half>(sum1[16U], xData, w1, hm1W);
                Axpy<float, half>(sum2[16U], shR, w2, hm1W);
                PipeBarrier<PIPE_V>();
                Axpy<float, half>(sum0, shL[16U], w6, hm1W);
                Axpy<float, half>(sum1, xData[16U], w7, hm1W);
                Axpy<float, half>(sum2, shR[16U], w8, hm1W);
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum1, curPad);
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum2, curPad);
                PipeBarrier<PIPE_V>();
                Cast(outUb, sum0, RoundMode::CAST_RINT, curPad);
                PipeBarrier<PIPE_V>();
            } else {
                Cast(xF, xData, RoundMode::CAST_NONE, curPad);
                PipeBarrier<PIPE_V>();
                Cast(shLF, shL, RoundMode::CAST_NONE, curPad);
                Cast(shRF, shR, RoundMode::CAST_NONE, curPad);
                PipeBarrier<PIPE_V>();
                Muls(sum0, shLF, static_cast<float>(w3), curPad);
                Muls(sum1, xF, static_cast<float>(w4), curPad);
                Muls(sum2, shRF, static_cast<float>(w5), curPad);
                PipeBarrier<PIPE_V>();
                Axpy(sum0[W_pad], shLF, static_cast<float>(w0), hm1W);
                Axpy(sum1[W_pad], xF, static_cast<float>(w1), hm1W);
                Axpy(sum2[W_pad], shRF, static_cast<float>(w2), hm1W);
                PipeBarrier<PIPE_V>();
                Axpy(sum0, shLF[W_pad], static_cast<float>(w6), hm1W);
                Axpy(sum1, xF[W_pad], static_cast<float>(w7), hm1W);
                Axpy(sum2, shRF[W_pad], static_cast<float>(w8), hm1W);
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum1, curPad);
                if (d.hasBias)
                    Adds(sum2, sum2, bv, curPad);
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum2, curPad);
                PipeBarrier<PIPE_V>();
                Cast(outUb, sum0, RoundMode::CAST_RINT, curPad);
                PipeBarrier<PIPE_V>();
            }
        } else {
            PipeBarrier<PIPE_V>();
            Muls(sum0, shLF, static_cast<float>(w3), curPad);
            Muls(sum1, xF, static_cast<float>(w4), curPad);
            Muls(sum2, shRF, static_cast<float>(w5), curPad);
            PipeBarrier<PIPE_V>();
            Axpy(sum0[W_pad], shLF, static_cast<float>(w0), hm1W);
            Axpy(sum1[W_pad], xF, static_cast<float>(w1), hm1W);
            Axpy(sum2[W_pad], shRF, static_cast<float>(w2), hm1W);
            PipeBarrier<PIPE_V>();
            Axpy(sum0, shLF[W_pad], static_cast<float>(w6), hm1W);
            Axpy(sum1, xF[W_pad], static_cast<float>(w7), hm1W);
            Axpy(sum2, shRF[W_pad], static_cast<float>(w8), hm1W);
            PipeBarrier<PIPE_V>();
            Add(sum0, sum0, sum1, curPad);
            if (d.hasBias)
                Adds(sum2, sum2, bv, curPad);
            PipeBarrier<PIPE_V>();
            Add(sum0, sum0, sum2, curPad);
            PipeBarrier<PIPE_V>();
        }
    } else {
        const uint8_t ppBlkF32 = static_cast<uint8_t>(planePad >> 3);
        const BinaryRepeatParams mpRep{1, 1, 0, ppBlkF32, ppBlkF32, 1};
        Gather(wTap, wUb, wIdx, 0U, 144U);
        if (d.hasBias) {
            if (localContigAll) {
                Brcb(bPat, bUb, static_cast<uint8_t>((curP + 7U) / 8U), BrcbRepeatParams{1, 8});
            } else {
                WaitFlag<HardEvent::MTE2_S>(0);
                for (uint32_t p = 0U; p < 16U; ++p) {
                    const uint32_t chIdx = (pBegC + (p < curP ? p : 0U)) % chTotal;
                    bUb.SetValue(256U + p, (p < curP) ? bUb.GetValue(chIdx) : 0.0f);
                }
                SetFlag<HardEvent::S_V>(1);
                WaitFlag<HardEvent::S_V>(1);
                Brcb(bPat, bUb[256U], static_cast<uint8_t>((curP + 7U) / 8U), BrcbRepeatParams{1, 8});
            }
        }
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        if constexpr (sizeof(T) == 2) {
            set_vector_mask(0, curPad + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xRaw.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curPad + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xData.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        } else {
            set_vector_mask(0, curPad + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xRaw.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curPad + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xData.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        if constexpr (sizeof(T) == 2) {
            if (W_pad == 16U) {
                // W_pad==16 多平面直算：免 3 份 Cast(x/shL/shR) + Cast(wTap)，用 Brcb<half> + MulAddDst<float, half> 满速累加
                auto wPatHalf = wPat.template ReinterpretCast<half>();
                Brcb(wPatHalf, wTap, 18U, BrcbRepeatParams{1, 8});
                if (curPad <= 2048U) {
                    Duplicate(sum0, 0.0f, curPad);
                    Duplicate(sum1, 0.0f, curPad);
                    Duplicate(sum2, 0.0f, curPad);
                } else {
                    Duplicate(zero64, 0.0f, 64U);
                    PipeBarrier<PIPE_V>();
                    ZeroF32ByTemplate(sum0, zero64, curPad);
                    ZeroF32ByTemplate(sum1, zero64, curPad);
                    ZeroF32ByTemplate(sum2, zero64, curPad);
                }
                PipeBarrier<PIPE_V>();
                const BinaryRepeatParams mpRepH{1, 1, 0, ppBlkF32, static_cast<uint8_t>(planePad >> 4), 1};
                for (uint32_t col = 0U; col < planePad; col += 64U) {
                    const uint32_t m = (planePad - col > 64U) ? 64U : (planePad - col);
                    MulAddDst<float, half>(sum0[col], shL[col], wPatHalf[3U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                    MulAddDst<float, half>(sum1[col], xData[col], wPatHalf[4U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                    MulAddDst<float, half>(sum2[col], shR[col], wPatHalf[5U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst<float, half>(sum0[16U + col], shL[col], wPatHalf[0U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                    MulAddDst<float, half>(sum1[16U + col], xData[col], wPatHalf[1U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                    MulAddDst<float, half>(sum2[16U + col], shR[col], wPatHalf[2U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst<float, half>(sum0[col], shL[16U + col], wPatHalf[6U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                    MulAddDst<float, half>(sum1[col], xData[16U + col], wPatHalf[7U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                    MulAddDst<float, half>(sum2[col], shR[16U + col], wPatHalf[8U * 256U], static_cast<uint64_t>(m),
                                           static_cast<uint8_t>(curP), mpRepH);
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum1, curPad);
                if (d.hasBias) {
                    for (uint32_t col = 0U; col < planePad; col += 64U) {
                        const uint32_t m = (planePad - col > 64U) ? 64U : (planePad - col);
                        Add(sum2[col], sum2[col], bPat, static_cast<uint64_t>(m), static_cast<uint8_t>(curP), mpRep);
                    }
                    ResetMask();
                }
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum2, curPad);
                PipeBarrier<PIPE_V>();
                Cast(outUb, sum0, RoundMode::CAST_RINT, curPad);
                PipeBarrier<PIPE_V>();
            } else {
                Cast(xF, xData, RoundMode::CAST_NONE, curPad);
                Cast(wTapF, wTap, RoundMode::CAST_NONE, 144U);
                PipeBarrier<PIPE_V>();
                Cast(shLF, shL, RoundMode::CAST_NONE, curPad);
                Cast(shRF, shR, RoundMode::CAST_NONE, curPad);
                Brcb(wPat, wTapF, 18U, BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < planePad; col += 64U) {
                    const uint32_t m = (planePad - col > 64U) ? 64U : (planePad - col);
                    Mul(sum0[col], shLF[col], wPat[3U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(curP),
                        mpRep);
                    Mul(sum1[col], xF[col], wPat[4U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(curP),
                        mpRep);
                    Mul(sum2[col], shRF[col], wPat[5U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(curP),
                        mpRep);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst(sum0[W_pad + col], shLF[col], wPat[0U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(curP), mpRep);
                    MulAddDst(sum1[W_pad + col], xF[col], wPat[1U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(curP), mpRep);
                    MulAddDst(sum2[W_pad + col], shRF[col], wPat[2U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(curP), mpRep);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t col = 0U; col < hm1W; col += 64U) {
                    const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                    MulAddDst(sum0[col], shLF[W_pad + col], wPat[6U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(curP), mpRep);
                    MulAddDst(sum1[col], xF[W_pad + col], wPat[7U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(curP), mpRep);
                    MulAddDst(sum2[col], shRF[W_pad + col], wPat[8U * 128U], static_cast<uint64_t>(m),
                              static_cast<uint8_t>(curP), mpRep);
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum1, curPad);
                if (d.hasBias) {
                    for (uint32_t col = 0U; col < planePad; col += 64U) {
                        const uint32_t m = (planePad - col > 64U) ? 64U : (planePad - col);
                        Add(sum2[col], sum2[col], bPat, static_cast<uint64_t>(m), static_cast<uint8_t>(curP), mpRep);
                    }
                    ResetMask();
                }
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum2, curPad);
                PipeBarrier<PIPE_V>();
                Cast(outUb, sum0, RoundMode::CAST_RINT, curPad);
                PipeBarrier<PIPE_V>();
            }
        } else {
            Brcb(wPat, wTapF, 18U, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0U; col < planePad; col += 64U) {
                const uint32_t m = (planePad - col > 64U) ? 64U : (planePad - col);
                Mul(sum0[col], shLF[col], wPat[3U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(curP), mpRep);
                Mul(sum1[col], xF[col], wPat[4U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(curP), mpRep);
                Mul(sum2[col], shRF[col], wPat[5U * 128U], static_cast<uint64_t>(m), static_cast<uint8_t>(curP), mpRep);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0U; col < hm1W; col += 64U) {
                const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                MulAddDst(sum0[W_pad + col], shLF[col], wPat[0U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(curP), mpRep);
                MulAddDst(sum1[W_pad + col], xF[col], wPat[1U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(curP), mpRep);
                MulAddDst(sum2[W_pad + col], shRF[col], wPat[2U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(curP), mpRep);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0U; col < hm1W; col += 64U) {
                const uint32_t m = (hm1W - col > 64U) ? 64U : (hm1W - col);
                MulAddDst(sum0[col], shLF[W_pad + col], wPat[6U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(curP), mpRep);
                MulAddDst(sum1[col], xF[W_pad + col], wPat[7U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(curP), mpRep);
                MulAddDst(sum2[col], shRF[W_pad + col], wPat[8U * 128U], static_cast<uint64_t>(m),
                          static_cast<uint8_t>(curP), mpRep);
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
            Add(sum0, sum0, sum1, curPad);
            if (d.hasBias) {
                for (uint32_t col = 0U; col < planePad; col += 64U) {
                    const uint32_t m = (planePad - col > 64U) ? 64U : (planePad - col);
                    Add(sum2[col], sum2[col], bPat, static_cast<uint64_t>(m), static_cast<uint8_t>(curP), mpRep);
                }
                ResetMask();
            }
            PipeBarrier<PIPE_V>();
            Add(sum0, sum0, sum2, curPad);
            PipeBarrier<PIPE_V>();
        }
    }
    SetMaskCount();
    set_vector_mask(0, curPad);
    if constexpr (sizeof(T) == 2) {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(yPack.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(outUb.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patOutU8.GetPhyAddr()), 1, 1, 0, 8, 0);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(yPack.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(outUb.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patOutU8.GetPhyAddr()), 1, 1, 0, 8, 0);
    }
    SetMaskNorm();
    ResetMask();
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(yGm[pBeg * static_cast<uint64_t>(HW)], yPack, DataCopyExtParams{1U, curOut * EB, 0U, 0U, 0U});
}

// ============================================================================
// 极小未对齐平面共用输入行的左右移位视图。
// 适用条件: FP16/FP32, K=3, S=1, P=1, D=1, 2<=H<=64, 2<=W<=15, W%BLK!=0
// 数据流: 1D DataCopyPad 并发载入 x/w/b -> 单次 bulk Gather 补齐至 W_pad={8,16} -> 1 次 Cast ->
//        2 条 vreducev2 水平移位 -> 0-cost 标量非有限检测 + 寄存器化 Level-0 2R1W Muls/Axpy (curP=1/2 零循环展开) ->
//        1 次 vreducev2 紧排打包 -> 1D DataCopyPad 写回
// UB 布局: 全部 Duplicate 目标 (inRaw/xPadT/idxAll/xFBase/patOut) 连续置顶 <=60 KiB < 64 KiB
// ============================================================================
template <typename T>
__aicore__ __attribute__((noinline)) void RunUltraTinyK3V3(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                           const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalPlanes = static_cast<uint64_t>(d.taskCount);
    const uint64_t pBeg = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>((bid * static_cast<uint32_t>(totalPlanes)) / bnum)
                              : ((static_cast<uint64_t>(bid) * totalPlanes) / static_cast<uint64_t>(bnum));
    const uint64_t pEnd = (totalPlanes <= DwBits::kPlaneIndexMask)
                              ? static_cast<uint64_t>(((bid + 1U) * static_cast<uint32_t>(totalPlanes)) / bnum)
                              : ((static_cast<uint64_t>(bid + 1U) * totalPlanes) / static_cast<uint64_t>(bnum));
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLK = 32U / EB;
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t W_pad = static_cast<uint32_t>(d.layoutWidth);
    const uint32_t H_slot = (W_pad == 8U) ? ((H + 1U) & ~1U) : H;
    const uint32_t planePad = H_slot * W_pad;
    const uint32_t curP = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t curPad = curP * planePad;
    const uint32_t curOut = curP * HW;
    const uint32_t rawAl = ((curOut + BLK - 1U) / BLK) * BLK;
    const uint32_t idxAlloc = ((curPad + 63U) / 64U) * 64U;
    const uint32_t patU64 = (((curPad + 16U) + 63U) / 64U + 3U) & ~3U;
    const uint32_t patOutB = (((curPad + 255U) / 256U) * 32U) + 32U;
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t c0 =
        (d.n == 1) ? static_cast<uint32_t>(pBeg)
                   : ((pBeg <= DwBits::kLowWordMask) ? (static_cast<uint32_t>(pBeg) % chTotal)
                                                     : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal)));
    const bool localContig =
        (static_cast<uint64_t>(c0) + static_cast<uint64_t>(curP) <= static_cast<uint64_t>(chTotal));
    const uint32_t wbBase = localContig ? c0 : 0U;
    const uint32_t wbCnt = localContig ? curP : chTotal;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // 全部 Duplicate 目标置顶 <= 60 KiB << 64 KiB
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto zero16 = ub.Alloc<float>(16U);
    LocalTensor<T> xPadT;
    if constexpr (sizeof(T) == 2) {
        xPadT = ub.Alloc<half>(curPad);
    }
    auto xFBase = ub.Alloc<float>(curPad + 32U);
    auto patOut = ub.Alloc<uint8_t>(patOutB);
    auto inRaw = ub.Alloc<T>(rawAl + BLK);
    auto idxAll = ub.Alloc<uint32_t>(idxAlloc);
    auto shL = ub.Alloc<float>(curPad);
    auto shR = ub.Alloc<float>(curPad);
    auto sum = ub.Alloc<float>(curPad);
    auto sum1 = ub.Alloc<float>(curPad);
    auto sum2 = ub.Alloc<float>(curPad);
    auto patR64 = ub.Alloc<uint64_t>(patU64);
    auto patL64 = ub.Alloc<uint64_t>(patU64);
    auto outPack = ub.Alloc<T>(rawAl + BLK);
    auto wUb = ub.Alloc<T>(((wbCnt * 9U + BLK - 1U) / BLK) * BLK + BLK);
    auto bUb = ub.Alloc<float>(d.hasBias ? (((wbCnt + 7U) / 8U) * 8U + 8U) : 8U);
    // 1. 立即并发发射全部 1D 突发 MTE2（消除冷启等待）
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * 9ULL], DataCopyExtParams{1U, wbCnt * 9U * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopyPad(inRaw, xGm[pBeg * static_cast<uint64_t>(HW)], DataCopyExtParams{1U, curOut * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    // 2. 与 MTE2 飞行重叠：清零左右保护块 + 构造 Gather 索引与输出打包掩码
    Duplicate(zero16, 0.0f, 16U);
    patR64.SetValue(0, DwBits::kAlignDown128Wide);
    patL64.SetValue(0, DwBits::kAlignDown2Wide);
    for (uint32_t i = 1U; i < patU64; ++i) {
        patR64.SetValue(i, ~0ULL);
        patL64.SetValue(i, ~0ULL);
    }
    auto idxI = idxAll.template ReinterpretCast<int32_t>();
    // 死列索引设为 0（Gather 后立即被 Duplicate 清零），严格保证 Gather 全通道在 inRaw 合法范围内
    for (uint32_t c = 0U; c < W_pad; ++c)
        idxI.SetValue(c, (c < W) ? static_cast<int32_t>(c * EB) : 0);
    if (H_slot == H) {
        const uint16_t p16 = (W_pad == 8U) ? static_cast<uint16_t>(((1U << W) - 1U) * DwBits::kRepeatByteTwice)
                                           : static_cast<uint16_t>((1U << W) - 1U);
        Duplicate(patOut.template ReinterpretCast<uint16_t>(), p16, patOutB >> 1);
    } else {
        const uint32_t validBits = (1U << W) - 1U;
        if (H == 7U && W_pad == 8U) {
            const uint64_t p64 = static_cast<uint64_t>(validBits) * DwBits::kRepeatSevenBytes;
            auto pOut64 = patOut.template ReinterpretCast<uint64_t>();
            for (uint32_t p = 0U; p < curP; ++p)
                pOut64.SetValue(p, p64);
            for (uint32_t q = curP; q < (patOutB >> 3); ++q)
                pOut64.SetValue(q, 0ULL);
        } else {
            const uint8_t rb = static_cast<uint8_t>(validBits);
            for (uint32_t p = 0U; p < curP; ++p) {
                const uint32_t baseB = p * H_slot;
                for (uint32_t r = 0U; r < H_slot; ++r)
                    patOut.SetValue(baseB + r, (r < H) ? rb : uint8_t(0U));
            }
            for (uint32_t bi = curP * H_slot; bi < patOutB; ++bi)
                patOut.SetValue(bi, uint8_t(0U));
        }
    }
    // RAW 保护：Scalar 写完 patR64/patL64/idxI/patOut 后再由 PIPE_V 读取
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    Copy(xFBase[0], zero16, 16ULL, 1U, CopyRepeatParams{1, 1, 8, 0});
    Copy(xFBase[16U + curPad], zero16, 16ULL, 1U, CopyRepeatParams{1, 1, 8, 0});
    ResetMask();
    // O(log2 H + log2 curP) 向量倍增树构造全部 Gather 索引（安全使用 AddsI32Normal）
    const int32_t rowBytes = static_cast<int32_t>(W * EB);
    for (uint32_t r = 1U; r < H_slot; r <<= 1U) {
        const uint32_t take = (H_slot - r < r) ? (H_slot - r) : r;
        AddsI32Normal(idxI[r * W_pad], idxI, static_cast<int32_t>(r) * rowBytes, take * W_pad);
        PipeBarrier<PIPE_V>();
    }
    const int32_t planeBytes = static_cast<int32_t>(HW * EB);
    for (uint32_t rp = 1U; rp < curP; rp <<= 1U) {
        const uint32_t take = (curP - rp < rp) ? (curP - rp) : rp;
        AddsI32Normal(idxI[rp * planePad], idxI, static_cast<int32_t>(rp) * planeBytes, take * planePad);
        PipeBarrier<PIPE_V>();
    }
    // 3. 等输入 DMA -> 单次 Gather 铺平 + 单条 Duplicate 清死列/死行（阻断 NaN 跨行串扰）+ 1 次 Cast
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    auto xDataF = xFBase[16U];
    if constexpr (sizeof(T) == 2) {
        Gather(xPadT, inRaw, idxAll, 0U, curPad);
        PipeBarrier<PIPE_V>();
        if (W_pad == 8U) {
            uint64_t mDead = ((~((1ULL << W) - 1ULL)) & DwBits::kLowByteWide) * DwBits::kRepeatEveryByte;
            if (H_slot > H && H == 7U)
                mDead |= DwBits::kTopByteMask;
            uint64_t dM[2] = {mDead, mDead};
            Duplicate(xPadT, static_cast<half>(0), dM, static_cast<uint8_t>((curPad + 127U) >> 7), 1U, 8U);
            if (H_slot > H && H != 7U) {
                PipeBarrier<PIPE_V>();
                // (H-1)*8*2B 严格 32B 对齐，mask 0xFF00 清第 H 行（16-half 块后半段）
                uint64_t oddRowM[2] = {DwBits::kSecondByte, 0ULL};
                Duplicate(xPadT[(H - 1U) * 8U], static_cast<half>(0), oddRowM, static_cast<uint8_t>(curP), 1U,
                          static_cast<uint8_t>(planePad >> 4));
            }
        } else {
            uint64_t mDead = ((~((1ULL << W) - 1ULL)) & DwBits::kLowHalfWordMask) * DwBits::kRepeatEvery16Bits;
            uint64_t dM[2] = {mDead, mDead};
            Duplicate(xPadT, static_cast<half>(0), dM, static_cast<uint8_t>((curPad + 127U) >> 7), 1U, 8U);
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        Cast(xDataF, xPadT, RoundMode::CAST_NONE, curPad);
    } else {
        Gather(xDataF, inRaw, idxAll, 0U, curPad);
        PipeBarrier<PIPE_V>();
        if (W_pad == 8U) {
            uint64_t mDead = ((~((1ULL << W) - 1ULL)) & DwBits::kLowByteWide) * DwBits::kRepeatEveryByte;
            if (H_slot > H && H == 7U)
                mDead |= DwBits::kTopByteMask;
            uint64_t dM[2] = {mDead, 0ULL};
            Duplicate(xDataF, 0.0f, dM, static_cast<uint8_t>((curPad + 63U) >> 6), 1U, 8U);
            if (H_slot > H && H != 7U) {
                PipeBarrier<PIPE_V>();
                Duplicate(xDataF[H * 8U], 0.0f, uint64_t(8), static_cast<uint8_t>(curP), 1U,
                          static_cast<uint8_t>(planePad >> 3));
            }
        } else {
            uint64_t mDead = ((~((1ULL << W) - 1ULL)) & DwBits::kLowHalfWordMask) * DwBits::kRepeatEvery16Bits;
            uint64_t dM[2] = {mDead, 0ULL};
            Duplicate(xDataF, 0.0f, dM, static_cast<uint8_t>((curPad + 63U) >> 6), 1U, 8U);
        }
        ResetMask();
    }
    PipeBarrier<PIPE_V>();
    // 4. 两条批量 vreducev2 一次完成全平面左右移位（右端死列全 0，不跨行/跨平面串扰）
    SetMaskCount();
    set_vector_mask(0, curPad + 7U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(xFBase[8U].GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(patR64.GetPhyAddr()), 1, 1, 0, 8, 0);
    set_vector_mask(0, curPad + 1U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(xDataF.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t*>(patL64.GetPhyAddr()), 1, 1, 0, 8, 0);
    SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const uint32_t hm1W = (H - 1U) * W_pad;
    const UnaryRepeatParams axRep{1, 1, 8, 8};
    if (curP == 1U) {
        const float r0 = static_cast<float>(wUb.GetValue(0)), r1 = static_cast<float>(wUb.GetValue(1)),
                    r2 = static_cast<float>(wUb.GetValue(2));
        const float r3 = static_cast<float>(wUb.GetValue(3)), r4 = static_cast<float>(wUb.GetValue(4)),
                    r5 = static_cast<float>(wUb.GetValue(5));
        const float r6 = static_cast<float>(wUb.GetValue(6)), r7 = static_cast<float>(wUb.GetValue(7)),
                    r8 = static_cast<float>(wUb.GetValue(8));
        const float bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
        PipeBarrier<PIPE_V>();
        Muls(sum, shL, r3, planePad);
        Muls(sum1, xDataF, r4, planePad);
        Muls(sum2, shR, r5, planePad);
        if (hm1W > 0U) {
            PipeBarrier<PIPE_V>();
            Axpy(sum[W_pad], shL, r0, hm1W);
            Axpy(sum1[W_pad], xDataF, r1, hm1W);
            Axpy(sum2[W_pad], shR, r2, hm1W);
            PipeBarrier<PIPE_V>();
            Axpy(sum, shL[W_pad], r6, hm1W);
            Axpy(sum1, xDataF[W_pad], r7, hm1W);
            Axpy(sum2, shR[W_pad], r8, hm1W);
        }
        PipeBarrier<PIPE_V>();
        Add(sum, sum, sum1, planePad);
        if (d.hasBias)
            Adds(sum2, sum2, bv, planePad);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, sum2, planePad);
    } else if (curP == 2U && localContig) {
        const T a0 = wUb.GetValue(0), a1 = wUb.GetValue(1), a2 = wUb.GetValue(2);
        const T a3 = wUb.GetValue(3), a4 = wUb.GetValue(4), a5 = wUb.GetValue(5);
        const T a6 = wUb.GetValue(6), a7 = wUb.GetValue(7), a8 = wUb.GetValue(8);
        const T c0w = wUb.GetValue(9), c1w = wUb.GetValue(10), c2w = wUb.GetValue(11);
        const T c3w = wUb.GetValue(12), c4w = wUb.GetValue(13), c5w = wUb.GetValue(14);
        const T c6w = wUb.GetValue(15), c7w = wUb.GetValue(16), c8w = wUb.GetValue(17);
        const float b0v = d.hasBias ? bUb.GetValue(0) : 0.0f;
        const float b1v = d.hasBias ? bUb.GetValue(1) : 0.0f;
        const uint32_t P1 = planePad;
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        SetVectorMask<float, MaskMode::COUNTER>(0, planePad);
        Muls<float, false>(sum[0], xDataF[0], static_cast<float>(a4), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Muls<float, false>(sum[P1], xDataF[P1], static_cast<float>(c4w), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(sum[0], shL[0], static_cast<float>(a3), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1], shL[P1], static_cast<float>(c3w), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(sum[0], shR[0], static_cast<float>(a5), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1], shR[P1], static_cast<float>(c5w), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        PipeBarrier<PIPE_V>();
        SetVectorMask<float, MaskMode::COUNTER>(0, hm1W);
        Axpy<float, float, false>(sum[W_pad], shL[0], static_cast<float>(a0), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1 + W_pad], shL[P1], static_cast<float>(c0w), uint64_t(MASK_PLACEHOLDER), 1,
                                  axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(sum[W_pad], xDataF[0], static_cast<float>(a1), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1 + W_pad], xDataF[P1], static_cast<float>(c1w), uint64_t(MASK_PLACEHOLDER), 1,
                                  axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(sum[W_pad], shR[0], static_cast<float>(a2), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1 + W_pad], shR[P1], static_cast<float>(c2w), uint64_t(MASK_PLACEHOLDER), 1,
                                  axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(sum[0], shL[W_pad], static_cast<float>(a6), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1], shL[P1 + W_pad], static_cast<float>(c6w), uint64_t(MASK_PLACEHOLDER), 1,
                                  axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(sum[0], xDataF[W_pad], static_cast<float>(a7), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1], xDataF[P1 + W_pad], static_cast<float>(c7w), uint64_t(MASK_PLACEHOLDER), 1,
                                  axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(sum[0], shR[W_pad], static_cast<float>(a8), uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum[P1], shR[P1 + W_pad], static_cast<float>(c8w), uint64_t(MASK_PLACEHOLDER), 1,
                                  axRep);
        if (d.hasBias) {
            PipeBarrier<PIPE_V>();
            SetVectorMask<float, MaskMode::COUNTER>(0, planePad);
            Adds<float, false>(sum[0], sum[0], b0v, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Adds<float, false>(sum[P1], sum[P1], b1v, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        }
        SetMaskNorm();
        ResetMask();
    } else {
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        SetVectorMask<float, MaskMode::COUNTER>(0, planePad);
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Muls<float, false>(sum[p * planePad], xDataF[p * planePad], static_cast<float>(wUb.GetValue(ch * 9U + 4U)),
                               uint64_t(MASK_PLACEHOLDER), 1, axRep);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad], shL[p * planePad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 3U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad], shR[p * planePad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 5U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        PipeBarrier<PIPE_V>();
        SetVectorMask<float, MaskMode::COUNTER>(0, hm1W);
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad + W_pad], shL[p * planePad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 0U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad + W_pad], xDataF[p * planePad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 1U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad + W_pad], shR[p * planePad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 2U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad], shL[p * planePad + W_pad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 6U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad], xDataF[p * planePad + W_pad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 7U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
            Axpy<float, float, false>(sum[p * planePad], shR[p * planePad + W_pad],
                                      static_cast<float>(wUb.GetValue(ch * 9U + 8U)), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
        }
        if (d.hasBias) {
            PipeBarrier<PIPE_V>();
            SetVectorMask<float, MaskMode::COUNTER>(0, planePad);
            for (uint32_t p = 0U; p < curP; ++p) {
                const uint32_t ch = localContig ? p : ((c0 + p) % chTotal);
                Adds<float, false>(sum[p * planePad], sum[p * planePad], bUb.GetValue(ch), uint64_t(MASK_PLACEHOLDER),
                                   1, axRep);
            }
        }
        SetMaskNorm();
        ResetMask();
    }
    PipeBarrier<PIPE_V>();
    // 5. 批量 Cast + 单条 vreducev2 打包 + 单条 1D DataCopyPad 写回
    if constexpr (sizeof(T) == 2) {
        Cast(xPadT, sum, RoundMode::CAST_RINT, curPad);
        PipeBarrier<PIPE_V>();
    }
    SetMaskCount();
    set_vector_mask(0, curPad);
    if constexpr (sizeof(T) == 2) {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(outPack.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(xPadT.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint16_t*>(patOut.GetPhyAddr()), 1, 1, 0, 8, 0);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(outPack.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(sum.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patOut.GetPhyAddr()), 1, 1, 0, 8, 0);
    }
    SetMaskNorm();
    ResetMask();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(yGm[pBeg * static_cast<uint64_t>(HW)], outPack, DataCopyExtParams{1U, curOut * EB, 0U, 0U, 0U});
}

// ============================================================================
// Level-0 Zero-Stack 2R1W Axpy (SMALL_MAP_HALF/FLOAT layoutMode=41, W%8==0, K in {3,5})
// ============================================================================
template <typename T, int32_t K>
__aicore__ __attribute__((noinline)) void RunFastL0W8(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                      const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    constexpr uint32_t P = static_cast<uint32_t>(K / 2);
    constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLK = 32U / EB;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalP = static_cast<uint64_t>(d.taskCount);
    const uint64_t p0 = (static_cast<uint64_t>(bid) * totalP) / static_cast<uint64_t>(bnum);
    const uint64_t p1 = (static_cast<uint64_t>(bid + 1U) * totalP) / static_cast<uint64_t>(bnum);
    if (p0 >= p1)
        return;
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t padRowE = P * W;
    const uint32_t bufE = HW + 2U * padRowE;
    const uint32_t bufAl = ((bufE + 63U) / 64U) * 64U;
    const uint32_t hwAl64 = ((HW + 63U) / 64U) * 64U;
    const uint32_t patU64 = (((HW + 16U) + 63U) / 64U + 3U) & ~3U;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    const uint32_t myP = static_cast<uint32_t>(p1 - p0);
    const uint32_t c0 = static_cast<uint32_t>(p0 % static_cast<uint64_t>(C));
    const bool localContig = (static_cast<uint64_t>(c0) + static_cast<uint64_t>(myP) <= static_cast<uint64_t>(C));
    const uint32_t wbBase = localContig ? c0 : 0U;
    const uint32_t wbCnt = localContig ? myP : C;
    // shL*/shR* 连续置顶 <= 64 KiB 以支持 2-inst Duplicate 清边
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto zero64 = ub.Alloc<float>(64U);
    auto shL1 = ub.Alloc<float>(bufAl);
    auto shR1 = ub.Alloc<float>(bufAl);
    LocalTensor<float> shL2, shR2;
    if constexpr (K == 5) {
        shL2 = ub.Alloc<float>(bufAl);
        shR2 = ub.Alloc<float>(bufAl);
    }
    auto patR1 = ub.Alloc<uint64_t>(patU64);
    auto patL1 = ub.Alloc<uint64_t>(patU64);
    LocalTensor<uint64_t> patR2, patL2;
    if constexpr (K == 5) {
        patR2 = ub.Alloc<uint64_t>(patU64);
        patL2 = ub.Alloc<uint64_t>(patU64);
    }
    LocalTensor<T> xIn0, xIn1, out0, out1;
    LocalTensor<float> xF0, xF1;
    if constexpr (sizeof(T) == 2) {
        xIn0 = ub.Alloc<half>(hwAl64);
        xIn1 = ub.Alloc<half>(hwAl64);
        out0 = ub.Alloc<half>(hwAl64);
        out1 = ub.Alloc<half>(hwAl64);
        xF0 = ub.Alloc<float>(bufAl);
        xF1 = xF0;
    } else {
        xF0 = ub.Alloc<float>(bufAl);
        xF1 = ub.Alloc<float>(bufAl);
    }
    auto sum0 = ub.Alloc<float>(hwAl64);
    auto sum1 = ub.Alloc<float>(hwAl64);
    auto sum2 = ub.Alloc<float>(hwAl64);
    LocalTensor<float> sumOut1;
    if constexpr (sizeof(T) == 4)
        sumOut1 = ub.Alloc<float>(hwAl64);
    auto wUb = ub.Alloc<T>(((wbCnt * TAPS + BLK - 1U) / BLK) * BLK + BLK);
    auto bUb = ub.Alloc<float>(d.hasBias ? (((wbCnt + 7U) / 8U) * 8U + 8U) : 8U);
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * TAPS], DataCopyExtParams{1U, wbCnt * TAPS * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
    if constexpr (sizeof(T) == 2)
        DataCopy(xIn0, xGm[p0 * static_cast<uint64_t>(HW)], HW);
    else
        DataCopy(xF0[padRowE], xGm[p0 * static_cast<uint64_t>(HW)], HW);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate(zero64, 0.0f, 64U);
    patR1.SetValue(0, DwBits::kAlignDown128Wide);
    patL1.SetValue(0, DwBits::kAlignDown2Wide);
    for (uint32_t i = 1U; i < patU64; ++i) {
        patR1.SetValue(i, ~0ULL);
        patL1.SetValue(i, ~0ULL);
    }
    if constexpr (K == 5) {
        patR2.SetValue(0, DwBits::kAlignDown64Wide);
        patL2.SetValue(0, DwBits::kAlignDown4Wide);
        for (uint32_t i = 1U; i < patU64; ++i) {
            patR2.SetValue(i, ~0ULL);
            patL2.SetValue(i, ~0ULL);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    ZeroF32ByTemplate(xF0[0], zero64, padRowE);
    ZeroF32ByTemplate(xF0[padRowE + HW], zero64, padRowE);
    if constexpr (sizeof(T) == 4) {
        ZeroF32ByTemplate(xF1[0], zero64, padRowE);
        ZeroF32ByTemplate(xF1[padRowE + HW], zero64, padRowE);
    }
    ZeroF32ByTemplate(shL1[0], zero64, padRowE);
    ZeroF32ByTemplate(shL1[padRowE + HW], zero64, padRowE);
    ZeroF32ByTemplate(shR1[0], zero64, padRowE);
    ZeroF32ByTemplate(shR1[padRowE + HW], zero64, padRowE);
    if constexpr (K == 5) {
        ZeroF32ByTemplate(shL2[0], zero64, padRowE);
        ZeroF32ByTemplate(shL2[padRowE + HW], zero64, padRowE);
        ZeroF32ByTemplate(shR2[0], zero64, padRowE);
        ZeroF32ByTemplate(shR2[padRowE + HW], zero64, padRowE);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    const UnaryRepeatParams axRep{1, 1, 8, 8};
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
    for (uint64_t p = p0, iter = 0ULL; p < p1; ++p, ++iter) {
        const uint32_t s = static_cast<uint32_t>(iter & 1ULL);
        const uint32_t ns = s ^ 1U;
        if (p + 1ULL < p1) {
            DW_WAIT_EV2(HardEvent::V_MTE2, ns != 0U, EVENT_ID0, EVENT_ID1);
            if constexpr (sizeof(T) == 2) {
                DataCopy((ns == 0U) ? xIn0 : xIn1, xGm[(p + 1ULL) * static_cast<uint64_t>(HW)], HW);
            } else {
                DataCopy((ns == 0U) ? xF0[padRowE] : xF1[padRowE], xGm[(p + 1ULL) * static_cast<uint64_t>(HW)], HW);
            }
            DW_SET_EV2(HardEvent::MTE2_V, ns != 0U, EVENT_ID0, EVENT_ID1);
        }
        DW_WAIT_EV2(HardEvent::MTE2_V, s != 0U, EVENT_ID0, EVENT_ID1);
        auto xF = (sizeof(T) == 4 && s == 1U) ? xF1 : xF0;
        if constexpr (sizeof(T) == 2) {
            Cast(xF[padRowE], (s == 0U) ? xIn0 : xIn1, RoundMode::CAST_NONE, HW);
            DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            PipeBarrier<PIPE_V>();
        }
        SetMaskCount();
        set_vector_mask(0, HW + 7U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL1[padRowE].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xF[padRowE - 8U].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        set_vector_mask(0, HW + 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR1[padRowE].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xF[padRowE].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        if constexpr (K == 5) {
            set_vector_mask(0, HW + 6U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL2[padRowE].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xF[padRowE - 8U].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patR2.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, HW + 2U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR2[padRowE].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xF[padRowE].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patL2.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        PipeBarrier<PIPE_V>();
        ClearShiftedHorizontalEdges<float>(shL1[padRowE], shR1[padRowE], H, W, 1U);
        if constexpr (K == 5) {
            ClearShiftedHorizontalEdges<float>(shL2[padRowE], shR2[padRowE], H, W, 2U);
        }
        const uint32_t ch =
            localContig ? static_cast<uint32_t>(p - p0) : static_cast<uint32_t>(p % static_cast<uint64_t>(C));
        const uint32_t wOff = ch * TAPS;
        const float bv = d.hasBias ? bUb.GetValue(ch) : 0.0f;
        auto dst0 = (sizeof(T) == 4 && s == 1U) ? sumOut1 : sum0;
        if constexpr (sizeof(T) == 4) {
            DW_WAIT_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
        }
        if constexpr (K == 3) {
            const T r0 = wUb.GetValue(wOff + 0U), r1 = wUb.GetValue(wOff + 1U), r2 = wUb.GetValue(wOff + 2U);
            const T r3 = wUb.GetValue(wOff + 3U), r4 = wUb.GetValue(wOff + 4U), r5 = wUb.GetValue(wOff + 5U);
            const T r6 = wUb.GetValue(wOff + 6U), r7 = wUb.GetValue(wOff + 7U), r8 = wUb.GetValue(wOff + 8U);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, HW);
            Muls<float, false>(dst0, shL1[W], static_cast<float>(r3), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Muls<float, false>(sum1, xF[W], static_cast<float>(r4), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Muls<float, false>(sum2, shR1[W], static_cast<float>(r5), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shL1[0], static_cast<float>(r0), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, xF[0], static_cast<float>(r1), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR1[0], static_cast<float>(r2), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shL1[2U * W], static_cast<float>(r6), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, xF[2U * W], static_cast<float>(r7), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR1[2U * W], static_cast<float>(r8), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            if constexpr (sizeof(T) == 4) {
                DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum1, HW);
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum2, HW);
            if (d.hasBias) {
                PipeBarrier<PIPE_V>();
                Adds(dst0, dst0, bv, HW);
            }
        } else {
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, HW);
            Muls<float, false>(dst0, shL2[0], static_cast<float>(wUb.GetValue(wOff + 0U)), uint64_t(MASK_PLACEHOLDER),
                               1, axRep);
            Muls<float, false>(sum1, shL1[0], static_cast<float>(wUb.GetValue(wOff + 1U)), uint64_t(MASK_PLACEHOLDER),
                               1, axRep);
            Muls<float, false>(sum2, xF[0], static_cast<float>(wUb.GetValue(wOff + 2U)), uint64_t(MASK_PLACEHOLDER), 1,
                               axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shR1[0], static_cast<float>(wUb.GetValue(wOff + 3U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, shR2[0], static_cast<float>(wUb.GetValue(wOff + 4U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shL2[W], static_cast<float>(wUb.GetValue(wOff + 5U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            for (uint32_t kh = 1U; kh < 5U; ++kh) {
                const uint32_t ro = kh * W;
                const uint32_t wb = wOff + kh * 5U;
                if (kh == 1U) {
                    Axpy<float, float, false>(dst0, shL1[ro], static_cast<float>(wUb.GetValue(wb + 1U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    Axpy<float, float, false>(sum1, xF[ro], static_cast<float>(wUb.GetValue(wb + 2U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    Axpy<float, float, false>(sum2, shR1[ro], static_cast<float>(wUb.GetValue(wb + 3U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, float, false>(dst0, shR2[ro], static_cast<float>(wUb.GetValue(wb + 4U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                } else {
                    Axpy<float, float, false>(sum1, shL2[ro], static_cast<float>(wUb.GetValue(wb + 0U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    Axpy<float, float, false>(sum2, shL1[ro], static_cast<float>(wUb.GetValue(wb + 1U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                    Axpy<float, float, false>(dst0, xF[ro], static_cast<float>(wUb.GetValue(wb + 2U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    Axpy<float, float, false>(sum1, shR1[ro], static_cast<float>(wUb.GetValue(wb + 3U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    Axpy<float, float, false>(sum2, shR2[ro], static_cast<float>(wUb.GetValue(wb + 4U)),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                }
            }
            SetMaskNorm();
            ResetMask();
            if constexpr (sizeof(T) == 4) {
                DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum1, HW);
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum2, HW);
            if (d.hasBias) {
                PipeBarrier<PIPE_V>();
                Adds(dst0, dst0, bv, HW);
            }
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            DW_WAIT_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
            auto outCur = (s == 0U) ? out0 : out1;
            Cast(outCur, dst0, RoundMode::CAST_RINT, HW);
            DW_SET_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DataCopy(yGm[p * static_cast<uint64_t>(HW)], outCur, HW);
        } else {
            DW_SET_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DataCopy(yGm[p * static_cast<uint64_t>(HW)], dst0, HW);
        }
        DW_SET_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

// ============================================================================
// Level-0 Zero-Stack 2R1W Axpy +4 Shift View (SMALL_MAP layoutMode=42, W%8==4, W<=32, H%2==0)
// ============================================================================
template <typename T, int32_t K>
__aicore__ __attribute__((noinline)) void RunFastL0W4(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                      const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    constexpr uint32_t TAPS = static_cast<uint32_t>(K * K);
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLK = 32U / EB;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalP = static_cast<uint64_t>(d.taskCount);
    const uint64_t p0 = (static_cast<uint64_t>(bid) * totalP) / static_cast<uint64_t>(bnum);
    const uint64_t p1 = (static_cast<uint64_t>(bid + 1U) * totalP) / static_cast<uint64_t>(bnum);
    if (p0 >= p1)
        return;
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t padBase = (K == 3) ? (W + 4U) : (2U * W); // 严格 8 对齐 (32B)
    const uint32_t zBotLen = padBase + 16U;
    const uint32_t bufE = padBase + HW + zBotLen + 64U;
    const uint32_t bufAl = ((bufE + 63U) / 64U) * 64U;
    const uint32_t hwAl64 = ((HW + 63U) / 64U) * 64U;
    const uint32_t sh4Len = HW + 3U * W + 16U;
    const uint32_t sh4Al = ((sh4Len + 63U) / 64U) * 64U;
    const uint32_t patU64 = (((sh4Len + 16U) + 63U) / 64U + 3U) & ~3U;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    const uint32_t myP = static_cast<uint32_t>(p1 - p0);
    const uint32_t c0 = static_cast<uint32_t>(p0 % static_cast<uint64_t>(C));
    const bool localContig = (static_cast<uint64_t>(c0) + static_cast<uint64_t>(myP) <= static_cast<uint64_t>(C));
    const uint32_t wbBase = localContig ? c0 : 0U;
    const uint32_t wbCnt = localContig ? myP : C;
    // shL*/shR* 连续置顶 <= 64 KiB
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto zero64 = ub.Alloc<float>(64U);
    auto shL1 = ub.Alloc<float>(bufAl);
    auto shR1 = ub.Alloc<float>(bufAl);
    LocalTensor<float> shL2, shR2;
    if constexpr (K == 5) {
        shL2 = ub.Alloc<float>(bufAl);
        shR2 = ub.Alloc<float>(bufAl);
    }
    auto patR1 = ub.Alloc<uint64_t>(patU64);
    auto patL1 = ub.Alloc<uint64_t>(patU64);
    auto patS4 = ub.Alloc<uint64_t>(patU64);
    LocalTensor<uint64_t> patR2, patL2;
    if constexpr (K == 5) {
        patR2 = ub.Alloc<uint64_t>(patU64);
        patL2 = ub.Alloc<uint64_t>(patU64);
    }
    LocalTensor<T> xIn0, xIn1, out0, out1;
    LocalTensor<float> xF0, xF1;
    if constexpr (sizeof(T) == 2) {
        xIn0 = ub.Alloc<half>(hwAl64);
        xIn1 = ub.Alloc<half>(hwAl64);
        out0 = ub.Alloc<half>(hwAl64);
        out1 = ub.Alloc<half>(hwAl64);
        xF0 = ub.Alloc<float>(bufAl);
        xF1 = xF0;
    } else {
        xF0 = ub.Alloc<float>(bufAl);
        xF1 = ub.Alloc<float>(bufAl);
    }
    auto xF4 = ub.Alloc<float>(sh4Al);
    auto shL14 = ub.Alloc<float>(sh4Al);
    auto shR14 = ub.Alloc<float>(sh4Al);
    LocalTensor<float> shL24, shR24;
    if constexpr (K == 5) {
        shL24 = ub.Alloc<float>(sh4Al);
        shR24 = ub.Alloc<float>(sh4Al);
    }
    auto sum0 = ub.Alloc<float>(hwAl64);
    auto sum1 = ub.Alloc<float>(hwAl64);
    auto sum2 = ub.Alloc<float>(hwAl64);
    LocalTensor<float> sumOut1;
    if constexpr (sizeof(T) == 4)
        sumOut1 = ub.Alloc<float>(hwAl64);
    auto wUb = ub.Alloc<T>(((wbCnt * TAPS + BLK - 1U) / BLK) * BLK + BLK);
    auto bUb = ub.Alloc<float>(d.hasBias ? (((wbCnt + 7U) / 8U) * 8U + 8U) : 8U);
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * TAPS], DataCopyExtParams{1U, wbCnt * TAPS * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
    if constexpr (sizeof(T) == 2)
        DataCopy(xIn0, xGm[p0 * static_cast<uint64_t>(HW)], HW);
    else
        DataCopy(xF0[padBase], xGm[p0 * static_cast<uint64_t>(HW)], HW);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate(zero64, 0.0f, 64U);
    patR1.SetValue(0, DwBits::kAlignDown128Wide);
    patL1.SetValue(0, DwBits::kAlignDown2Wide);
    patS4.SetValue(0, DwBits::kAlignDown16Wide);
    for (uint32_t i = 1U; i < patU64; ++i) {
        patR1.SetValue(i, ~0ULL);
        patL1.SetValue(i, ~0ULL);
        patS4.SetValue(i, ~0ULL);
    }
    if constexpr (K == 5) {
        patR2.SetValue(0, DwBits::kAlignDown64Wide);
        patL2.SetValue(0, DwBits::kAlignDown4Wide);
        for (uint32_t i = 1U; i < patU64; ++i) {
            patR2.SetValue(i, ~0ULL);
            patL2.SetValue(i, ~0ULL);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    ZeroF32ByTemplate(xF0[0], zero64, padBase);
    ZeroF32ByTemplate(shL1[0], zero64, padBase);
    ZeroF32ByTemplate(shR1[0], zero64, padBase);
    ZeroF32ByTemplate(xF0[padBase + HW], zero64, zBotLen);
    ZeroF32ByTemplate(shL1[padBase + HW], zero64, zBotLen);
    ZeroF32ByTemplate(shR1[padBase + HW], zero64, zBotLen);
    if constexpr (sizeof(T) == 4) {
        ZeroF32ByTemplate(xF1[0], zero64, padBase);
        ZeroF32ByTemplate(xF1[padBase + HW], zero64, zBotLen);
    }
    if constexpr (K == 5) {
        ZeroF32ByTemplate(shL2[0], zero64, padBase);
        ZeroF32ByTemplate(shR2[0], zero64, padBase);
        ZeroF32ByTemplate(shL2[padBase + HW], zero64, zBotLen);
        ZeroF32ByTemplate(shR2[padBase + HW], zero64, zBotLen);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    const UnaryRepeatParams axRep{1, 1, 8, 8};
    const uint32_t s4Cnt = (K == 3) ? (HW + 2U * W + 4U) : (HW + 3U * W + 4U);
    const uint32_t up4Off = (K == 3) ? 0U : (W - 4U);
    const uint32_t dn4Off = (K == 3) ? (2U * W) : (3U * W - 4U);
    const uint8_t pairBlks = static_cast<uint8_t>(W >> 2);
    const uint8_t hPairs = static_cast<uint8_t>(H >> 1);
    uint64_t maskL1[2] = {(1ULL << 0) | (1ULL << W), 0ULL};
    uint64_t maskR1[2] = {(1ULL << (W - 1U)) | (1ULL << (2U * W - 1U)), 0ULL};
    uint64_t maskL2[2] = {(3ULL << 0) | (3ULL << W), 0ULL};
    uint64_t maskR2[2] = {(3ULL << (W - 2U)) | (3ULL << (2U * W - 2U)), 0ULL};
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
    for (uint64_t p = p0, iter = 0ULL; p < p1; ++p, ++iter) {
        const uint32_t s = static_cast<uint32_t>(iter & 1ULL);
        const uint32_t ns = s ^ 1U;
        if (p + 1ULL < p1) {
            DW_WAIT_EV2(HardEvent::V_MTE2, ns != 0U, EVENT_ID0, EVENT_ID1);
            if constexpr (sizeof(T) == 2)
                DataCopy((ns == 0U) ? xIn0 : xIn1, xGm[(p + 1ULL) * static_cast<uint64_t>(HW)], HW);
            else
                DataCopy((ns == 0U) ? xF0[padBase] : xF1[padBase], xGm[(p + 1ULL) * static_cast<uint64_t>(HW)], HW);
            DW_SET_EV2(HardEvent::MTE2_V, ns != 0U, EVENT_ID0, EVENT_ID1);
        }
        DW_WAIT_EV2(HardEvent::MTE2_V, s != 0U, EVENT_ID0, EVENT_ID1);
        auto xF = (sizeof(T) == 4 && s == 1U) ? xF1 : xF0;
        if constexpr (sizeof(T) == 2) {
            Cast(xF[padBase], (s == 0U) ? xIn0 : xIn1, RoundMode::CAST_NONE, HW);
            DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            PipeBarrier<PIPE_V>();
        }
        SetMaskCount();
        set_vector_mask(0, HW + 7U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL1[padBase].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xF[padBase - 8U].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        set_vector_mask(0, HW + 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR1[padBase].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xF[padBase].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        if constexpr (K == 5) {
            set_vector_mask(0, HW + 6U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL2[padBase].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xF[padBase - 8U].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patR2.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, HW + 2U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR2[padBase].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xF[padBase].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patL2.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        PipeBarrier<PIPE_V>();
        Duplicate(shL1[padBase], 0.0f, maskL1, hPairs, 1U, pairBlks);
        Duplicate(shR1[padBase], 0.0f, maskR1, hPairs, 1U, pairBlks);
        if constexpr (K == 5) {
            Duplicate(shL2[padBase], 0.0f, maskL2, hPairs, 1U, pairBlks);
            Duplicate(shR2[padBase], 0.0f, maskR2, hPairs, 1U, pairBlks);
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, s4Cnt);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xF4.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xF.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patS4.GetPhyAddr()), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL14.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(shL1.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patS4.GetPhyAddr()), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR14.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(shR1.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patS4.GetPhyAddr()), 1, 1, 0, 8, 0);
        if constexpr (K == 5) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL24.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(shL2.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patS4.GetPhyAddr()), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR24.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(shR2.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patS4.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        const uint32_t ch =
            localContig ? static_cast<uint32_t>(p - p0) : static_cast<uint32_t>(p % static_cast<uint64_t>(C));
        const uint32_t wOff = ch * TAPS;
        const float bv = d.hasBias ? bUb.GetValue(ch) : 0.0f;
        auto dst0 = (sizeof(T) == 4 && s == 1U) ? sumOut1 : sum0;
        if constexpr (sizeof(T) == 4) {
            DW_WAIT_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
        }
        if constexpr (K == 3) {
            const T r0 = wUb.GetValue(wOff + 0U), r1 = wUb.GetValue(wOff + 1U), r2 = wUb.GetValue(wOff + 2U);
            const T r3 = wUb.GetValue(wOff + 3U), r4 = wUb.GetValue(wOff + 4U), r5 = wUb.GetValue(wOff + 5U);
            const T r6 = wUb.GetValue(wOff + 6U), r7 = wUb.GetValue(wOff + 7U), r8 = wUb.GetValue(wOff + 8U);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, HW);
            Muls<float, false>(dst0, shL1[padBase], static_cast<float>(r3), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Muls<float, false>(sum1, xF[padBase], static_cast<float>(r4), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Muls<float, false>(sum2, shR1[padBase], static_cast<float>(r5), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shL14[up4Off], static_cast<float>(r0), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
            Axpy<float, float, false>(sum1, xF4[up4Off], static_cast<float>(r1), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR14[up4Off], static_cast<float>(r2), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shL14[dn4Off], static_cast<float>(r6), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
            Axpy<float, float, false>(sum1, xF4[dn4Off], static_cast<float>(r7), uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR14[dn4Off], static_cast<float>(r8), uint64_t(MASK_PLACEHOLDER), 1,
                                      axRep);
            SetMaskNorm();
            ResetMask();
            if constexpr (sizeof(T) == 4) {
                DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum1, HW);
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum2, HW);
            if (d.hasBias) {
                PipeBarrier<PIPE_V>();
                Adds(dst0, dst0, bv, HW);
            }
        } else {
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, HW);
            Muls<float, false>(dst0, shL2[0], static_cast<float>(wUb.GetValue(wOff + 0U)), uint64_t(MASK_PLACEHOLDER),
                               1, axRep);
            Muls<float, false>(sum1, shL1[0], static_cast<float>(wUb.GetValue(wOff + 1U)), uint64_t(MASK_PLACEHOLDER),
                               1, axRep);
            Muls<float, false>(sum2, xF[0], static_cast<float>(wUb.GetValue(wOff + 2U)), uint64_t(MASK_PLACEHOLDER), 1,
                               axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shR1[0], static_cast<float>(wUb.GetValue(wOff + 3U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, shR2[0], static_cast<float>(wUb.GetValue(wOff + 4U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shL24[up4Off], static_cast<float>(wUb.GetValue(wOff + 5U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shL14[up4Off], static_cast<float>(wUb.GetValue(wOff + 6U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, xF4[up4Off], static_cast<float>(wUb.GetValue(wOff + 7U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR14[up4Off], static_cast<float>(wUb.GetValue(wOff + 8U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shR24[up4Off], static_cast<float>(wUb.GetValue(wOff + 9U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, shL2[padBase], static_cast<float>(wUb.GetValue(wOff + 10U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shL1[padBase], static_cast<float>(wUb.GetValue(wOff + 11U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, xF[padBase], static_cast<float>(wUb.GetValue(wOff + 12U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, shR1[padBase], static_cast<float>(wUb.GetValue(wOff + 13U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR2[padBase], static_cast<float>(wUb.GetValue(wOff + 14U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shL24[dn4Off], static_cast<float>(wUb.GetValue(wOff + 15U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, shL14[dn4Off], static_cast<float>(wUb.GetValue(wOff + 16U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, xF4[dn4Off], static_cast<float>(wUb.GetValue(wOff + 17U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shR14[dn4Off], static_cast<float>(wUb.GetValue(wOff + 18U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, shR24[dn4Off], static_cast<float>(wUb.GetValue(wOff + 19U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shL2[2U * padBase], static_cast<float>(wUb.GetValue(wOff + 20U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shL1[2U * padBase], static_cast<float>(wUb.GetValue(wOff + 21U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, xF[2U * padBase], static_cast<float>(wUb.GetValue(wOff + 22U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR1[2U * padBase], static_cast<float>(wUb.GetValue(wOff + 23U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0, shR2[2U * padBase], static_cast<float>(wUb.GetValue(wOff + 24U)),
                                      uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            if constexpr (sizeof(T) == 4) {
                DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum1, HW);
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum2, HW);
            if (d.hasBias) {
                PipeBarrier<PIPE_V>();
                Adds(dst0, dst0, bv, HW);
            }
        }
        if constexpr (sizeof(T) == 2) {
            PipeBarrier<PIPE_V>();
            DW_WAIT_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
            auto outCur = (s == 0U) ? out0 : out1;
            Cast(outCur, dst0, RoundMode::CAST_RINT, HW);
            DW_SET_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DataCopy(yGm[p * static_cast<uint64_t>(HW)], outCur, HW);
        } else {
            DW_SET_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DW_WAIT_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
            DataCopy(yGm[p * static_cast<uint64_t>(HW)], dst0, HW);
        }
        DW_SET_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

// ============================================================================
// FP32 Channel-Major Batch-Fused Level-0 Axpy (SMALL_MAP_FLOAT layoutMode=43, W%8==0, N>=2)
// ============================================================================
template <int32_t Dummy = 0>
__aicore__ __attribute__((noinline)) void RunFastL0BatchFusedK3Float(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                     const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t bChunk = static_cast<uint32_t>(d.tileRows);
    const uint32_t bgCnt = static_cast<uint32_t>(d.layoutHeight);
    const uint64_t totalTasks = static_cast<uint64_t>(d.taskCount);
    const uint64_t t0 = (static_cast<uint64_t>(bid) * totalTasks) / static_cast<uint64_t>(bnum);
    const uint64_t t1 = (static_cast<uint64_t>(bid + 1U) * totalTasks) / static_cast<uint64_t>(bnum);
    if (t0 >= t1)
        return;
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint64_t nStride = static_cast<uint64_t>(C) * static_cast<uint64_t>(HW);
    const uint32_t bStride = (H + 1U) * W; // 批间夹 1 行零保护行
    const uint32_t totE = bChunk * bStride;
    const uint32_t bufE = W + totE + W;
    const uint32_t bufAl = ((bufE + 63U) / 64U) * 64U;
    const uint32_t totAl = ((totE + 63U) / 64U) * 64U;
    const uint32_t patU64 = (((totE + 16U) + 63U) / 64U + 3U) & ~3U;
    GlobalTensor<float> xGm, wGm, bGm, yGm;
    xGm.SetGlobalBuffer((__gm__ float*)x);
    wGm.SetGlobalBuffer((__gm__ float*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ float*)y);
    const uint32_t cFirst = static_cast<uint32_t>(t0 / static_cast<uint64_t>(bgCnt));
    const uint32_t cLast = static_cast<uint32_t>((t1 - 1ULL) / static_cast<uint64_t>(bgCnt));
    const uint32_t myC = cLast - cFirst + 1U;
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto zero64 = ub.Alloc<float>(64U);
    auto shL = ub.Alloc<float>(bufAl);
    auto shR = ub.Alloc<float>(bufAl);
    auto patR1 = ub.Alloc<uint64_t>(patU64);
    auto patL1 = ub.Alloc<uint64_t>(patU64);
    auto xF0 = ub.Alloc<float>(bufAl);
    auto xF1 = ub.Alloc<float>(bufAl);
    auto sum0 = ub.Alloc<float>(totAl);
    auto sum1 = ub.Alloc<float>(totAl);
    auto sum2 = ub.Alloc<float>(totAl);
    auto sumOut1 = ub.Alloc<float>(totAl);
    auto wUb = ub.Alloc<float>(((myC * 9U + 7U) / 8U) * 8U + 8U);
    auto bUb = ub.Alloc<float>(d.hasBias ? (((myC + 7U) / 8U) * 8U + 8U) : 8U);
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(cFirst) * 9ULL], DataCopyExtParams{1U, myC * 9U * 4U, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[cFirst], DataCopyExtParams{1U, myC * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
    {
        const uint32_t ch = static_cast<uint32_t>(t0 / static_cast<uint64_t>(bgCnt));
        const uint32_t n0 = static_cast<uint32_t>(t0 % static_cast<uint64_t>(bgCnt)) * bChunk;
        for (uint32_t bi = 0U; bi < bChunk; ++bi) {
            DataCopy(xF0[W + bi * bStride],
                     xGm[static_cast<uint64_t>(n0 + bi) * nStride + static_cast<uint64_t>(ch) * HW], HW);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    Duplicate(zero64, 0.0f, 64U);
    patR1.SetValue(0, DwBits::kAlignDown128Wide);
    patL1.SetValue(0, DwBits::kAlignDown2Wide);
    for (uint32_t i = 1U; i < patU64; ++i) {
        patR1.SetValue(i, ~0ULL);
        patL1.SetValue(i, ~0ULL);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    ZeroF32ByTemplate(xF0[0], zero64, W);
    ZeroF32ByTemplate(xF1[0], zero64, W);
    ZeroF32ByTemplate(shL[0], zero64, W);
    ZeroF32ByTemplate(shR[0], zero64, W);
    for (uint32_t bi = 0U; bi < bChunk; ++bi) {
        const uint32_t go = W + bi * bStride + H * W;
        ZeroF32ByTemplate(xF0[go], zero64, W);
        ZeroF32ByTemplate(xF1[go], zero64, W);
        ZeroF32ByTemplate(shL[go], zero64, W);
        ZeroF32ByTemplate(shR[go], zero64, W);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    const UnaryRepeatParams axRep{1, 1, 8, 8};
    const uint32_t totH = bChunk * (H + 1U);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
    for (uint64_t ti = t0, iter = 0ULL; ti < t1; ++ti, ++iter) {
        const uint32_t s = static_cast<uint32_t>(iter & 1ULL);
        const uint32_t ns = s ^ 1U;
        if (ti + 1ULL < t1) {
            DW_WAIT_EV2(HardEvent::V_MTE2, ns != 0U, EVENT_ID0, EVENT_ID1);
            const uint32_t nch = static_cast<uint32_t>((ti + 1ULL) / static_cast<uint64_t>(bgCnt));
            const uint32_t nn0 = static_cast<uint32_t>((ti + 1ULL) % static_cast<uint64_t>(bgCnt)) * bChunk;
            auto dstF = (ns == 0U) ? xF0 : xF1;
            for (uint32_t bi = 0U; bi < bChunk; ++bi) {
                DataCopy(dstF[W + bi * bStride],
                         xGm[static_cast<uint64_t>(nn0 + bi) * nStride + static_cast<uint64_t>(nch) * HW], HW);
            }
            DW_SET_EV2(HardEvent::MTE2_V, ns != 0U, EVENT_ID0, EVENT_ID1);
        }
        DW_WAIT_EV2(HardEvent::MTE2_V, s != 0U, EVENT_ID0, EVENT_ID1);
        auto xF = (s == 0U) ? xF0 : xF1;
        FastGatherMaskPat(shL[W], xF[W - 8U], patR1, totE + 7U);
        FastGatherMaskPat(shR[W], xF[W], patL1, totE + 1U);
        PipeBarrier<PIPE_V>();
        ClearShiftedHorizontalEdges<float>(shL[W], shR[W], totH, W, 1U);
        const uint32_t ch = static_cast<uint32_t>(ti / static_cast<uint64_t>(bgCnt));
        const uint32_t n0 = static_cast<uint32_t>(ti % static_cast<uint64_t>(bgCnt)) * bChunk;
        const uint32_t lc = ch - cFirst;
        const uint32_t wOff = lc * 9U;
        const float bv = d.hasBias ? bUb.GetValue(lc) : 0.0f;
        const float r0 = wUb.GetValue(wOff + 0U), r1 = wUb.GetValue(wOff + 1U), r2 = wUb.GetValue(wOff + 2U);
        const float r3 = wUb.GetValue(wOff + 3U), r4 = wUb.GetValue(wOff + 4U), r5 = wUb.GetValue(wOff + 5U);
        const float r6 = wUb.GetValue(wOff + 6U), r7 = wUb.GetValue(wOff + 7U), r8 = wUb.GetValue(wOff + 8U);
        auto dst0 = (s == 0U) ? sum0 : sumOut1;
        DW_WAIT_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        SetVectorMask<float, MaskMode::COUNTER>(0, totE);
        Muls<float, false>(dst0, shL[W], r3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Muls<float, false>(sum1, xF[W], r4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Muls<float, false>(sum2, shR[W], r5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(dst0, shL[0], r0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum1, xF[0], r1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum2, shR[0], r2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(dst0, shL[2U * W], r6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum1, xF[2U * W], r7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        Axpy<float, float, false>(sum2, shR[2U * W], r8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
        SetMaskNorm();
        ResetMask();
        DW_SET_EV2(HardEvent::V_MTE2, s != 0U, EVENT_ID0, EVENT_ID1);
        PipeBarrier<PIPE_V>();
        Add(dst0, dst0, sum1, totE);
        PipeBarrier<PIPE_V>();
        Add(dst0, dst0, sum2, totE);
        if (d.hasBias) {
            PipeBarrier<PIPE_V>();
            Adds(dst0, dst0, bv, totE);
        }
        DW_SET_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
        DW_WAIT_EV2(HardEvent::V_MTE3, s != 0U, EVENT_ID0, EVENT_ID1);
        for (uint32_t bi = 0U; bi < bChunk; ++bi) {
            DataCopy(yGm[static_cast<uint64_t>(n0 + bi) * nStride + static_cast<uint64_t>(ch) * HW], dst0[bi * bStride],
                     HW);
        }
        DW_SET_EV2(HardEvent::MTE3_V, s != 0U, EVENT_ID0, EVENT_ID1);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

// Zero-TPipe noinline L2-friendly 3-acc multi-plane MulAddDst + zero-startup-stall RunSmallMappedBurst
template <typename T>
__aicore__ __attribute__((noinline)) void RunSmallMappedBurst(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                              const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t totalTasks = static_cast<uint32_t>(d.taskCount);
    const uint32_t pBeg = (bid * totalTasks) / bnum;
    const uint32_t pEnd = ((bid + 1U) * totalTasks) / bnum;
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    constexpr uint32_t MAX_IN_E = (sizeof(T) == 2) ? 4096U : 2048U;
    constexpr uint32_t MAX_OUT_E = (sizeof(T) == 2) ? 4096U : 2048U;
    constexpr uint32_t MAX_W_E = (sizeof(T) == 2) ? 2048U : 1024U;
    const uint32_t myPlanes = pEnd - pBeg;
    const uint32_t raw = static_cast<uint32_t>(d.tileRows);
    const uint32_t inSlot = raw + BLOCK;
    const uint32_t span = static_cast<uint32_t>(d.layoutWidth);
    const uint32_t count = static_cast<uint32_t>(d.layoutHeight);
    const uint32_t outputs = static_cast<uint32_t>(d.oh * d.ow);
    const uint32_t outAl = ((outputs + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t taps = static_cast<uint32_t>(d.kh * d.kw);
    const uint32_t ws = ((taps + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t hw = static_cast<uint32_t>(d.h * d.w);
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t pBegC = (d.n == 1) ? pBeg : (pBeg % chTotal);
    const bool localContig = (pBegC + myPlanes <= chTotal);
    const uint32_t wbBase = localContig ? pBegC : 0U;
    const uint32_t wbCnt = localContig ? myPlanes : chTotal;
    const uint32_t padU = static_cast<uint32_t>(d.pad);
    const uint32_t leftP = padU % BLOCK, leftWhole = padU - leftP;
    const uint32_t dmaW = ((static_cast<uint32_t>(d.w) + leftP + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t padPitch = ((static_cast<uint32_t>(d.w) + 2U * padU + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t padElems = (static_cast<uint32_t>(d.h) + 2U * padU) * padPitch;
    const uint32_t padSlot = ((padElems + BLOCK - 1U) / BLOCK) * BLOCK;
    const bool fastPadBeneficial = (myPlanes == 1U) || (static_cast<uint32_t>(d.w) * EB >= 32U) || (taps >= 16U);
    const bool fastPadMode =
        fastPadBeneficial &&
        (padU > 0U && padU <= 8U && d.h <= 64 && d.stride >= 1 && d.dilation >= 1 && span <= 128U && count <= 768U &&
         myPlanes * padSlot <= MAX_IN_E && ((padPitch - dmaW) / BLOCK) <= 255U);
    const uint32_t effInSlot = fastPadMode ? padSlot : inSlot;
    const bool canMultiPlane =
        (myPlanes >= 2U && myPlanes <= 16U && taps <= 25U && span <= 128U && (myPlanes * span <= 1024U) &&
         (count / BLOCK) <= 255U && (localContig || (chTotal * taps <= 400U && chTotal <= 256U)));
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // 全部 Duplicate 目标缓冲（inAll/outAll/sumAll*）严控在低地址 <36KB << 64KB；wbCnt==1 直接单次 DataCopyPad 补零免 Gather 建表
    const bool unpackWInUb =
        (!canMultiPlane) && (wbCnt >= 2U) && (ws != taps) && (wbCnt * taps <= MAX_W_E) && (wbCnt * ws <= MAX_W_E);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto inAll = ub.Alloc<T, MAX_IN_E>();
    auto outAll = ub.Alloc<T, MAX_OUT_E>();
    auto bAll = ub.Alloc<float, 256U>();
    auto idx = ub.Alloc<uint32_t, 768U>();
    // 启动周期直接发射 inAll 突发 DMA（fastPadMode 先清零 halo 并同步 V_MTE2），idx 建表与 MTE2 完全重叠
    const uint64_t xGmBase = static_cast<uint64_t>(pBeg) * static_cast<uint64_t>(hw);
    if (fastPadMode) {
        Duplicate(inAll, static_cast<T>(0), myPlanes * padSlot);
        // WAW 保护：确保 halo 清零完成后再由 MTE2 填入各平面有效区域
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        const DataCopyExtParams copyX2{static_cast<uint16_t>(d.h), static_cast<uint32_t>(d.w) * EB, 0U,
                                       static_cast<uint32_t>((padPitch - dmaW) / BLOCK), 0U};
        const DataCopyPadExtParams<T> padX2{true, static_cast<uint8_t>(leftP),
                                            static_cast<uint8_t>(dmaW - static_cast<uint32_t>(d.w) - leftP),
                                            static_cast<T>(0)};
        const uint32_t dstOff0 = padU * padPitch + leftWhole;
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            DataCopyPad(inAll[p * padSlot + dstOff0], xGm[xGmBase + static_cast<uint64_t>(p) * hw], copyX2, padX2);
        }
    } else if (hw == raw) {
        DataCopy(inAll, xGm[xGmBase],
                 DataCopyParams{static_cast<uint16_t>(myPlanes), static_cast<uint16_t>(hw / BLOCK), 0U, 1U});
    } else {
        DataCopyPad(inAll, xGm[xGmBase], DataCopyExtParams{static_cast<uint16_t>(myPlanes), hw * EB, 0U, 1U, 0U},
                    DataCopyPadExtParams<T>{true, 0U, static_cast<uint8_t>(raw - hw), static_cast<T>(0)});
    }
    if (canMultiPlane) {
        // 单次 tap-major Gather + 单次 Brcb (src1Rep=1) + Copy 融合 Bias 初始化（总 UB FP16<=73KB / FP32<=99KB << 120KB）
        auto sumAll = ub.Alloc<float, 1024U>();
        auto sumAll1 = ub.Alloc<float, 1024U>();
        auto sumAll2 = ub.Alloc<float, 1024U>();
        auto bPat = ub.Alloc<float, 16U * 8U>();
        auto wRawUb = ub.Alloc<T, 400U>();
        auto wTap = ub.Alloc<T, 400U>();
        auto wTapIdx = ub.Alloc<uint32_t, 400U>();
        auto patAll = ub.Alloc<T, 25U * 16U * BLOCK>();
        auto valsAll = ub.Alloc<T, 16U * 768U>();
        const uint32_t mpWbCnt = localContig ? myPlanes : chTotal;
        DataCopyPad(wRawUb, wGm[static_cast<uint64_t>(wbBase) * static_cast<uint64_t>(taps)],
                    DataCopyExtParams{1U, mpWbCnt * taps * EB, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
        if (d.hasBias) {
            const uint32_t bAl = ((mpWbCnt + 7U) / 8U) * 8U;
            const uint8_t bPad = static_cast<uint8_t>(bAl - mpWbCnt);
            DataCopyPad(bAll, bGm[wbBase], DataCopyExtParams{1U, mpWbCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
            if (!localContig)
                SetFlag<HardEvent::MTE2_S>(1);
        }
        SetFlag<HardEvent::MTE2_V>(0);
        if (fastPadMode)
            BuildSmallMapPaddedIdxInUb<T>(idx, d, padPitch, span);
        else if (padU == 0U && d.stride >= 1 && d.dilation >= 1 && span <= 128U && count <= 768U)
            BuildSmallMapPaddedIdxInUb<T>(idx, d, static_cast<uint32_t>(d.w), span);
        else
            BuildSmallMapIdxInUb<T>(idx, valsAll.template ReinterpretCast<float>(), d, raw, span);
        {
            auto wi = wTapIdx.template ReinterpretCast<int32_t>();
            for (uint32_t p = 0U; p < 16U; ++p) {
                const uint32_t chIdx =
                    localContig ? (p < myPlanes ? p : 0U) : (p < myPlanes ? ((pBegC + p) % chTotal) : 0U);
                wi.SetValue(p, static_cast<int32_t>(chIdx * taps * EB));
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
            for (uint32_t tap = 1U; tap < taps; ++tap) {
                Adds(wi[tap * 16U], wi, static_cast<int32_t>(tap * EB), 16U);
            }
        }
        const uint32_t totalSpan = myPlanes * span;
        if constexpr (sizeof(T) == 2) {
            Duplicate(sumAll, 0.0f, totalSpan);
            Duplicate(sumAll1, 0.0f, totalSpan);
            Duplicate(sumAll2, 0.0f, totalSpan);
        } else {
            Duplicate(outAll, 0.0f, totalSpan);
            Duplicate(sumAll, 0.0f, totalSpan);
            Duplicate(sumAll1, 0.0f, totalSpan);
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        // RAW 保护：确保 wTapIdx 的 Adds 写入完成再由 Gather 读取
        PipeBarrier<PIPE_V>();
        if (!fastPadMode) {
            const uint32_t inSlotBlks = inSlot / BLOCK;
            if (inSlotBlks <= 255U) {
                Duplicate(inAll[raw], static_cast<T>(0), static_cast<uint64_t>(BLOCK), static_cast<uint8_t>(myPlanes),
                          1U, static_cast<uint8_t>(inSlotBlks));
                ResetMask();
            } else {
                for (uint32_t p = 0U; p < myPlanes; ++p)
                    Duplicate(inAll[p * inSlot + raw], static_cast<T>(0), BLOCK);
            }
        }
        Gather(wTap, wRawUb, wTapIdx, uint32_t(0), taps * 16U);
        if (d.hasBias) {
            if (!localContig) {
                WaitFlag<HardEvent::MTE2_S>(1);
                float bTmp[16];
                for (uint32_t p = 0U; p < myPlanes; ++p)
                    bTmp[p] = bAll.GetValue((pBegC + p) % chTotal);
                for (uint32_t p = myPlanes; p < 16U; ++p)
                    bTmp[p] = 0.0f;
                for (uint32_t p = 0U; p < 16U; ++p)
                    bAll.SetValue(240U + p, bTmp[p]);
                SetFlag<HardEvent::S_V>(1);
                WaitFlag<HardEvent::S_V>(1);
                Brcb(bPat, bAll[240U], static_cast<uint8_t>((myPlanes + 7U) / 8U), BrcbRepeatParams{1, 8});
            } else {
                Brcb(bPat, bAll, static_cast<uint8_t>((myPlanes + 7U) / 8U), BrcbRepeatParams{1, 8});
            }
        }
        // RAW 保护：等待 inAll 零哨兵、wTap 与 bPat 同步就绪
        PipeBarrier<PIPE_V>();
        Brcb(patAll, wTap, static_cast<uint8_t>(taps * 2U), BrcbRepeatParams{1, 8});
        const uint8_t dstRep = static_cast<uint8_t>(span / 8U);
        const uint8_t src0Rep = static_cast<uint8_t>(count / BLOCK);
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            Gather(valsAll[p * count], inAll[p * effInSlot], idx, uint32_t(0), count);
        }
        PipeBarrier<PIPE_V>();
        constexpr uint32_t TAP_PAT_STRIDE = 16U * BLOCK;
        if constexpr (sizeof(T) == 2) {
            // 3 累加器 ILP：K=3(9 taps) 仅 3 次 PIPE_V 屏障，K=5(25 taps) 仅 9 次屏障，src1Rep=1 紧凑读
            const BinaryRepeatParams mpRep{1, 1, 0, dstRep, src0Rep, 1U};
            uint32_t tap = 0U;
            if (span <= 64U) {
                for (; tap + 2U < taps; tap += 3U) {
                    MulAddDst(sumAll, valsAll[tap * span], patAll[tap * TAP_PAT_STRIDE], static_cast<uint64_t>(span),
                              static_cast<uint8_t>(myPlanes), mpRep);
                    MulAddDst(sumAll1, valsAll[(tap + 1U) * span], patAll[(tap + 1U) * TAP_PAT_STRIDE],
                              static_cast<uint64_t>(span), static_cast<uint8_t>(myPlanes), mpRep);
                    MulAddDst(sumAll2, valsAll[(tap + 2U) * span], patAll[(tap + 2U) * TAP_PAT_STRIDE],
                              static_cast<uint64_t>(span), static_cast<uint8_t>(myPlanes), mpRep);
                    PipeBarrier<PIPE_V>();
                }
                if (tap < taps) {
                    MulAddDst(sumAll, valsAll[tap * span], patAll[tap * TAP_PAT_STRIDE], static_cast<uint64_t>(span),
                              static_cast<uint8_t>(myPlanes), mpRep);
                    if (tap + 1U < taps) {
                        MulAddDst(sumAll1, valsAll[(tap + 1U) * span], patAll[(tap + 1U) * TAP_PAT_STRIDE],
                                  static_cast<uint64_t>(span), static_cast<uint8_t>(myPlanes), mpRep);
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
                for (; tap + 2U < taps; tap += 3U) {
                    for (uint32_t col = 0U; col < span; col += 64U) {
                        const uint32_t curM = (span - col > 64U) ? 64U : (span - col);
                        MulAddDst(sumAll[col], valsAll[tap * span + col], patAll[tap * TAP_PAT_STRIDE],
                                  static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes), mpRep);
                        MulAddDst(sumAll1[col], valsAll[(tap + 1U) * span + col], patAll[(tap + 1U) * TAP_PAT_STRIDE],
                                  static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes), mpRep);
                        MulAddDst(sumAll2[col], valsAll[(tap + 2U) * span + col], patAll[(tap + 2U) * TAP_PAT_STRIDE],
                                  static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes), mpRep);
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (tap < taps) {
                    for (uint32_t col = 0U; col < span; col += 64U) {
                        const uint32_t curM = (span - col > 64U) ? 64U : (span - col);
                        MulAddDst(sumAll[col], valsAll[tap * span + col], patAll[tap * TAP_PAT_STRIDE],
                                  static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes), mpRep);
                        if (tap + 1U < taps) {
                            MulAddDst(sumAll1[col], valsAll[(tap + 1U) * span + col],
                                      patAll[(tap + 1U) * TAP_PAT_STRIDE], static_cast<uint64_t>(curM),
                                      static_cast<uint8_t>(myPlanes), mpRep);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            ResetMask();
            Add(sumAll, sumAll, sumAll1, totalSpan);
            PipeBarrier<PIPE_V>();
            Add(sumAll, sumAll, sumAll2, totalSpan);
            PipeBarrier<PIPE_V>();
            if (d.hasBias) {
                const BinaryRepeatParams bAddRep{1, 1, 0, dstRep, dstRep, 1U};
                for (uint32_t col = 0U; col < span; col += 64U) {
                    const uint32_t curM = (span - col > 64U) ? 64U : (span - col);
                    Add(sumAll[col], sumAll[col], bPat, static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes),
                        bAddRep);
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
            }
            Cast(outAll, sumAll, RoundMode::CAST_RINT, totalSpan);
        } else {
            const BinaryRepeatParams mulRep{1, 1, 0, src0Rep, src0Rep, 1U};
            const BinaryRepeatParams addRep{1, 1, 1, dstRep, dstRep, src0Rep};
            if (span <= 64U) {
                for (uint32_t tap = 0U; tap < taps; ++tap) {
                    Mul(valsAll[tap * span], valsAll[tap * span], patAll[tap * TAP_PAT_STRIDE],
                        static_cast<uint64_t>(span), static_cast<uint8_t>(myPlanes), mulRep);
                }
                PipeBarrier<PIPE_V>();
                uint32_t tap = 0U;
                for (; tap + 2U < taps; tap += 3U) {
                    Add(outAll, outAll, valsAll[tap * span], static_cast<uint64_t>(span),
                        static_cast<uint8_t>(myPlanes), addRep);
                    Add(sumAll, sumAll, valsAll[(tap + 1U) * span], static_cast<uint64_t>(span),
                        static_cast<uint8_t>(myPlanes), addRep);
                    Add(sumAll1, sumAll1, valsAll[(tap + 2U) * span], static_cast<uint64_t>(span),
                        static_cast<uint8_t>(myPlanes), addRep);
                    PipeBarrier<PIPE_V>();
                }
                if (tap < taps) {
                    Add(outAll, outAll, valsAll[tap * span], static_cast<uint64_t>(span),
                        static_cast<uint8_t>(myPlanes), addRep);
                    if (tap + 1U < taps) {
                        Add(sumAll, sumAll, valsAll[(tap + 1U) * span], static_cast<uint64_t>(span),
                            static_cast<uint8_t>(myPlanes), addRep);
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
                for (uint32_t tap = 0U; tap < taps; ++tap) {
                    for (uint32_t col = 0U; col < span; col += 64U) {
                        const uint32_t curM = (span - col > 64U) ? 64U : (span - col);
                        Mul(valsAll[tap * span + col], valsAll[tap * span + col], patAll[tap * TAP_PAT_STRIDE],
                            static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes), mulRep);
                    }
                }
                PipeBarrier<PIPE_V>();
                uint32_t tap = 0U;
                for (; tap + 2U < taps; tap += 3U) {
                    for (uint32_t col = 0U; col < span; col += 64U) {
                        const uint32_t curM = (span - col > 64U) ? 64U : (span - col);
                        Add(outAll[col], outAll[col], valsAll[tap * span + col], static_cast<uint64_t>(curM),
                            static_cast<uint8_t>(myPlanes), addRep);
                        Add(sumAll[col], sumAll[col], valsAll[(tap + 1U) * span + col], static_cast<uint64_t>(curM),
                            static_cast<uint8_t>(myPlanes), addRep);
                        Add(sumAll1[col], sumAll1[col], valsAll[(tap + 2U) * span + col], static_cast<uint64_t>(curM),
                            static_cast<uint8_t>(myPlanes), addRep);
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (tap < taps) {
                    for (uint32_t col = 0U; col < span; col += 64U) {
                        const uint32_t curM = (span - col > 64U) ? 64U : (span - col);
                        Add(outAll[col], outAll[col], valsAll[tap * span + col], static_cast<uint64_t>(curM),
                            static_cast<uint8_t>(myPlanes), addRep);
                        if (tap + 1U < taps) {
                            Add(sumAll[col], sumAll[col], valsAll[(tap + 1U) * span + col], static_cast<uint64_t>(curM),
                                static_cast<uint8_t>(myPlanes), addRep);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            ResetMask();
            Add(outAll, outAll, sumAll, totalSpan);
            PipeBarrier<PIPE_V>();
            Add(outAll, outAll, sumAll1, totalSpan);
            PipeBarrier<PIPE_V>();
            if (d.hasBias) {
                const BinaryRepeatParams bAddRep{1, 1, 0, dstRep, dstRep, 1U};
                for (uint32_t col = 0U; col < span; col += 64U) {
                    const uint32_t curM = (span - col > 64U) ? 64U : (span - col);
                    Add(outAll[col], outAll[col], bPat, static_cast<uint64_t>(curM), static_cast<uint8_t>(myPlanes),
                        bAddRep);
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
            }
        }
    } else {
        auto wAll = ub.Alloc<T, MAX_W_E>();
        LocalTensor<T> wRawUb;
        LocalTensor<uint32_t> wIdxUb;
        if (unpackWInUb) {
            wRawUb = ub.Alloc<T, MAX_W_E>();
            wIdxUb = ub.Alloc<uint32_t, MAX_W_E>();
        }
        auto sum = ub.Alloc<float>(span);
        auto sum1 = ub.Alloc<float>(span);
        auto sum2 = ub.Alloc<float>(span);
        auto values = ub.Alloc<T, 768U>();
        auto patterns = ub.Alloc<T, 96U * BLOCK>();
        auto idxScratch = ub.Alloc<float, 1920U>();
        if (unpackWInUb) {
            DataCopyPad(wRawUb, wGm[static_cast<uint64_t>(wbBase) * static_cast<uint64_t>(taps)],
                        DataCopyExtParams{1U, wbCnt * taps * EB, 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
        } else {
            DataCopyPad(wAll, wGm[static_cast<uint64_t>(wbBase) * static_cast<uint64_t>(taps)],
                        DataCopyExtParams{static_cast<uint16_t>(wbCnt), taps * EB, 0U, 0U, 0U},
                        DataCopyPadExtParams<T>{ws != taps, 0U, static_cast<uint8_t>(ws - taps), static_cast<T>(0)});
        }
        if (d.hasBias) {
            const uint32_t bAl = ((wbCnt + 7U) / 8U) * 8U;
            const uint8_t bPad = static_cast<uint8_t>(bAl - wbCnt);
            DataCopyPad(bAll, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
            SetFlag<HardEvent::MTE2_S>(0);
        }
        SetFlag<HardEvent::MTE2_V>(0);
        if (fastPadMode)
            BuildSmallMapPaddedIdxInUb<T>(idx, d, padPitch, span);
        else if (padU == 0U && d.stride >= 1 && d.dilation >= 1 && span <= 128U && count <= 768U)
            BuildSmallMapPaddedIdxInUb<T>(idx, d, static_cast<uint32_t>(d.w), span);
        else
            BuildSmallMapIdxInUb<T>(idx, idxScratch, d, raw, span);
        if (unpackWInUb) {
            auto wi = wIdxUb.template ReinterpretCast<int32_t>();
            for (uint32_t t = 0U; t < ws; ++t) {
                wi.SetValue(t, static_cast<int32_t>((t < taps ? t : 0U) * EB));
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
            for (uint32_t p = 1U; p < wbCnt; ++p) {
                AddsI32Normal(wi[p * ws], wi, static_cast<int32_t>(p * taps * EB), ws);
            }
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        if (unpackWInUb) {
            PipeBarrier<PIPE_V>();
            Gather(wAll, wRawUb, wIdxUb, uint32_t(0), wbCnt * ws);
            PipeBarrier<PIPE_V>();
        }
        if (!fastPadMode) {
            const uint32_t inSlotBlks = inSlot / BLOCK;
            if (inSlotBlks <= 255U && myPlanes <= 255U) {
                Duplicate(inAll[raw], static_cast<T>(0), static_cast<uint64_t>(BLOCK), static_cast<uint8_t>(myPlanes),
                          1U, static_cast<uint8_t>(inSlotBlks));
                ResetMask();
            } else {
                for (uint32_t p = 0U; p < myPlanes; ++p)
                    Duplicate(inAll[p * inSlot + raw], static_cast<T>(0), BLOCK);
            }
        }
        if (d.hasBias)
            WaitFlag<HardEvent::MTE2_S>(0);
        // RAW 保护：等待 inAll 零哨兵块清零完成再进入逐平面 Gather
        PipeBarrier<PIPE_V>();
        const uint8_t brcbReps = static_cast<uint8_t>((taps + 7U) / 8U);
        const BinaryRepeatParams broadcast{1, 1, 0, 8, static_cast<uint8_t>(sizeof(T) == 2 ? 4 : 8), 0};
        uint32_t curCh = pBegC;
        for (uint32_t p = 0U; p < myPlanes; ++p) {
            const uint32_t wbIdx = localContig ? p : curCh;
            auto outDst = outAll[p * outAl];
            Brcb(patterns, wAll[wbIdx * ws], brcbReps, BrcbRepeatParams{1, 8});
            Gather(values, inAll[p * effInSlot], idx, uint32_t(0), count);
            if constexpr (sizeof(T) == 2)
                Duplicate(sum, 0.0f, span);
            else
                Duplicate(outDst, 0.0f, span);
            Duplicate(sum1, 0.0f, span);
            Duplicate(sum2, 0.0f, span);
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(T) == 4) {
                for (uint32_t t = 0U; t < taps; ++t) {
                    const auto v = values[t * span], coef = patterns[t * BLOCK];
                    for (uint32_t off = 0U; off < span; off += 64U) {
                        const uint64_t lanes = (span - off < 64U) ? (span - off) : 64U;
                        Mul(v[off], v[off], coef, lanes, uint8_t(1), broadcast);
                    }
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
                uint32_t t = 0U;
                for (; t + 2U < taps; t += 3U) {
                    Add(outDst, outDst, values[t * span], span);
                    Add(sum1, sum1, values[(t + 1U) * span], span);
                    Add(sum2, sum2, values[(t + 2U) * span], span);
                    PipeBarrier<PIPE_V>();
                }
                if (t < taps) {
                    Add(outDst, outDst, values[t * span], span);
                    if (t + 1U < taps)
                        Add(sum1, sum1, values[(t + 1U) * span], span);
                    PipeBarrier<PIPE_V>();
                }
                Add(outDst, outDst, sum1, span);
                PipeBarrier<PIPE_V>();
                Add(outDst, outDst, sum2, span);
                PipeBarrier<PIPE_V>();
            } else {
                uint32_t t = 0U;
                for (; t + 2U < taps; t += 3U) {
                    for (uint32_t off = 0U; off < span; off += 64U) {
                        const uint64_t lanes = (span - off < 64U) ? (span - off) : 64U;
                        MulAddDst(sum[off], values[t * span + off], patterns[t * BLOCK], lanes, uint8_t(1), broadcast);
                        MulAddDst(sum1[off], values[(t + 1U) * span + off], patterns[(t + 1U) * BLOCK], lanes,
                                  uint8_t(1), broadcast);
                        MulAddDst(sum2[off], values[(t + 2U) * span + off], patterns[(t + 2U) * BLOCK], lanes,
                                  uint8_t(1), broadcast);
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (t < taps) {
                    for (uint32_t off = 0U; off < span; off += 64U) {
                        const uint64_t lanes = (span - off < 64U) ? (span - off) : 64U;
                        MulAddDst(sum[off], values[t * span + off], patterns[t * BLOCK], lanes, uint8_t(1), broadcast);
                        if (t + 1U < taps)
                            MulAddDst(sum1[off], values[(t + 1U) * span + off], patterns[(t + 1U) * BLOCK], lanes,
                                      uint8_t(1), broadcast);
                    }
                    PipeBarrier<PIPE_V>();
                }
                ResetMask();
                Add(sum, sum, sum1, span);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, sum2, span);
                PipeBarrier<PIPE_V>();
            }
            if (d.hasBias) {
                const float bv = bAll.GetValue(wbIdx);
                if constexpr (sizeof(T) == 2) {
                    Adds(sum, sum, bv, outputs);
                    PipeBarrier<PIPE_V>();
                } else {
                    Adds(outDst, outDst, bv, outputs);
                    PipeBarrier<PIPE_V>();
                }
            }
            if constexpr (sizeof(T) == 2) {
                Cast(outDst, sum, RoundMode::CAST_RINT, outputs);
                if (p + 1U < myPlanes)
                    PipeBarrier<PIPE_V>();
            }
            ++curCh;
            if (curCh == chTotal)
                curCh = 0U;
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (outputs == outAl) {
        DataCopy(yGm[static_cast<uint64_t>(pBeg) * static_cast<uint64_t>(outputs)], outAll, myPlanes * outputs);
    } else {
        DataCopyPad(yGm[static_cast<uint64_t>(pBeg) * static_cast<uint64_t>(outputs)], outAll,
                    DataCopyExtParams{static_cast<uint16_t>(myPlanes), outputs * EB, 0U, 0U, 0U});
    }
}

// Zero-TPipe double-buffered streaming 1D-burst aligned-W FP32 K=3 S=1 P=1 D=1 (noinline, AIV-only instantiation)
template <int32_t Dummy = 0>
__aicore__ __attribute__((noinline)) void RunBurstK3StreamZeroTPipeFloat(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                         const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalPlanes = static_cast<uint64_t>(d.taskCount);
    const uint64_t pBeg = (static_cast<uint64_t>(bid) * totalPlanes) / static_cast<uint64_t>(bnum);
    const uint64_t pEnd = (static_cast<uint64_t>(bid + 1U) * totalPlanes) / static_cast<uint64_t>(bnum);
    if (pBeg >= pEnd)
        return;
    constexpr uint32_t EB = 4U;
    constexpr uint32_t BLOCK = 8U;
    constexpr uint32_t SLOT_CAP = 2048U;
    constexpr uint32_t X_SLOT = SLOT_CAP + 2U * BLOCK;
    constexpr uint32_t MAX_PAT_BYTES = (((SLOT_CAP + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t myPlanes = static_cast<uint32_t>(pEnd - pBeg);
    const uint32_t chTotal = static_cast<uint32_t>(d.c);
    const uint32_t pBegC =
        (d.n == 1) ? static_cast<uint32_t>(pBeg) : static_cast<uint32_t>(pBeg % static_cast<uint64_t>(chTotal));
    const bool localContig =
        (static_cast<uint64_t>(pBegC) + static_cast<uint64_t>(myPlanes) <= static_cast<uint64_t>(chTotal)) &&
        (myPlanes <= 512U);
    const uint32_t wbBase = localContig ? pBegC : 0U;
    const uint32_t wbCnt = localContig ? myPlanes : chTotal;
    const uint32_t maxByElems = SLOT_CAP / HW;
    const uint32_t maxByRows = 2040U / H;
    uint32_t chunkPlanes = (maxByElems < maxByRows) ? maxByElems : maxByRows;
    if (chunkPlanes > myPlanes)
        chunkPlanes = myPlanes;
    const uint32_t maxChunkElems = chunkPlanes * HW;
    GlobalTensor<float> xGm, wGm, yGm, bGm;
    xGm.SetGlobalBuffer((__gm__ float*)x);
    wGm.SetGlobalBuffer((__gm__ float*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ float*)y);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xRaw = ub.Alloc<float, 2U * X_SLOT>();
    auto shL = ub.Alloc<float, SLOT_CAP>();
    auto shR = ub.Alloc<float, SLOT_CAP>();
    auto sumUb = ub.Alloc<float, 2U * SLOT_CAP>();
    auto patU8 = ub.Alloc<uint8_t, 2U * MAX_PAT_BYTES>();
    auto wUb = ub.Alloc<float, 4624U>();
    auto bUb = ub.Alloc<float, 512U>();
    auto sum1 = ub.Alloc<float, SLOT_CAP>();
    auto sum2 = ub.Alloc<float, SLOT_CAP>();
    const uint32_t patBytes = (((maxChunkElems + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t patWords = patBytes / 4U;
    auto patR1 = patU8.ReinterpretCast<uint32_t>();
    auto patL1 = patU8[MAX_PAT_BYTES].ReinterpretCast<uint32_t>();
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * 9ULL], DataCopyExtParams{1U, wbCnt * 9U * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    if (d.hasBias) {
        const uint32_t bAl = ((wbCnt + 7U) / 8U) * 8U;
        const uint8_t bPad = static_cast<uint8_t>(bAl - wbCnt);
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{bPad != 0U, 0U, bPad, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(2);
    DataCopy(xRaw[BLOCK], xGm[pBeg * static_cast<uint64_t>(HW)], maxChunkElems);
    SetFlag<HardEvent::MTE2_V>(0);
    Duplicate(xRaw, 0.0f, BLOCK);
    if (chunkPlanes < myPlanes)
        Duplicate(xRaw[X_SLOT], 0.0f, BLOCK);
    Duplicate(patR1[BLOCK], uint32_t(DwBits::kFullWord), patWords - BLOCK);
    Duplicate(patL1[BLOCK], uint32_t(DwBits::kFullWord), patWords - BLOCK);
    patR1.SetValue(0, uint32_t(DwBits::kAlignDown128));
    patL1.SetValue(0, uint32_t(DwBits::kAlignDown2));
    for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
        patR1.SetValue(bi, uint32_t(DwBits::kFullWord));
        patL1.SetValue(bi, uint32_t(DwBits::kFullWord));
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    const UnaryRepeatParams axRep{1, 1, 8, 8};
    const uint32_t hm1W = (H - 1U) * W;
    const uint8_t rowStride = static_cast<uint8_t>(W / BLOCK);
    const uint8_t groupStride = static_cast<uint8_t>(8U * rowStride);
    uint32_t curCh = pBegC;
    for (uint32_t pDone = 0U, iter = 0U; pDone < myPlanes; ++iter) {
        const uint32_t curP = (myPlanes - pDone < chunkPlanes) ? (myPlanes - pDone) : chunkPlanes;
        const uint32_t curElems = curP * HW;
        const uint32_t s = iter & 1U;
        const uint32_t ns = s ^ 1U;
        const event_t evS = static_cast<event_t>(s);
        const event_t evNs = static_cast<event_t>(ns);
        const uint32_t nextDone = pDone + curP;
        const uint32_t nxtP =
            (nextDone < myPlanes) ? ((myPlanes - nextDone < chunkPlanes) ? (myPlanes - nextDone) : chunkPlanes) : 0U;
        const bool hasNext = (nxtP > 0U);
        const bool hasNextNext = (nextDone + nxtP < myPlanes);
        if (hasNext) {
            if (iter >= 1U)
                WaitFlag<HardEvent::V_MTE2>(evNs);
            DataCopy(xRaw[ns * X_SLOT + BLOCK],
                     xGm[(pBeg + static_cast<uint64_t>(nextDone)) * static_cast<uint64_t>(HW)], nxtP * HW);
            SetFlag<HardEvent::MTE2_V>(evNs);
        }
        auto xRawS = xRaw[s * X_SLOT];
        auto xDataS = xRawS[BLOCK];
        auto sumCurBase = sumUb[s * SLOT_CAP];
        WaitFlag<HardEvent::MTE2_V>(evS);
        Duplicate(xRawS[BLOCK + curElems], 0.0f, BLOCK);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, curElems + BLOCK - 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shL.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xRawS.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
        set_vector_mask(0, curElems + 1U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shR.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(xDataS.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
        SetMaskNorm();
        ResetMask();
        PipeBarrier<PIPE_V>();
        {
            const uint32_t rows = curP * H;
            const uint8_t complete = static_cast<uint8_t>(rows >> 3);
            const uint8_t tail = static_cast<uint8_t>(rows & 7U);
            const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * W;
            if (complete > 0U) {
                uint64_t lm[2] = {DwBits::kRepeatEveryByte, 0ULL};
                uint64_t rm[2] = {DwBits::kLastLanePerByte, 0ULL};
                Duplicate(shL, 0.0f, lm, complete, rowStride, groupStride);
                Duplicate(shR[W - BLOCK], 0.0f, rm, complete, rowStride, groupStride);
            }
            if (tail > 0U) {
                uint64_t lm[2] = {1ULL, 0ULL};
                uint64_t rm[2] = {1ULL << (BLOCK - 1U), 0ULL};
                Duplicate(shL[tailOff], 0.0f, lm, tail, 1, rowStride);
                Duplicate(shR[tailOff + W - BLOCK], 0.0f, rm, tail, 1, rowStride);
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
        }
        if (iter >= 2U)
            WaitFlag<HardEvent::MTE3_V>(evS);
        if (iter == 0U)
            WaitFlag<HardEvent::MTE2_S>(2);
        for (uint32_t p = 0U; p < curP; ++p) {
            const uint32_t pOff = p * HW;
            const uint32_t wbIdx = localContig ? (pDone + p) : curCh;
            const uint32_t wOff = wbIdx * 9U;
            const float w0 = wUb.GetValue(wOff + 0U), w1 = wUb.GetValue(wOff + 1U), w2 = wUb.GetValue(wOff + 2U);
            const float w3 = wUb.GetValue(wOff + 3U), w4 = wUb.GetValue(wOff + 4U), w5 = wUb.GetValue(wOff + 5U);
            const float w6 = wUb.GetValue(wOff + 6U), w7 = wUb.GetValue(wOff + 7U), w8 = wUb.GetValue(wOff + 8U);
            const float bv = d.hasBias ? bUb.GetValue(wbIdx) : 0.0f;
            auto dst0 = sumCurBase[pOff];
            Duplicate(dst0, bv, HW);
            Duplicate(sum1, 0.0f, HW);
            Duplicate(sum2, 0.0f, HW);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, hm1W);
            Axpy<float, float, false>(dst0[W], shL[pOff], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, shL[pOff + W], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2[W], xDataS[pOff], w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, float, false>(dst0[W], shR[pOff], w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, xDataS[pOff + W], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR[pOff + W], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            SetVectorMask<float, MaskMode::COUNTER>(0, HW);
            Axpy<float, float, false>(dst0, shL[pOff], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum1, xDataS[pOff], w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, float, false>(sum2, shR[pOff], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum1, HW);
            PipeBarrier<PIPE_V>();
            Add(dst0, dst0, sum2, HW);
            if (p + 1U < curP)
                PipeBarrier<PIPE_V>();
            ++curCh;
            if (curCh == chTotal)
                curCh = 0U;
        }
        if (hasNextNext)
            SetFlag<HardEvent::V_MTE2>(evS);
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        DataCopy(yGm[(pBeg + static_cast<uint64_t>(pDone)) * static_cast<uint64_t>(HW)], sumCurBase, curElems);
        if (hasNextNext)
            SetFlag<HardEvent::MTE3_V>(evS);
        pDone = nextDone;
    }
}

// Zero-TPipe 双缓冲行带对齐宽 K=3 S=1 D=1 pad∈{0,1} 引擎（layoutMode=40）
// - 适用条件：FP16(W%16==0, W<=256) / FP32(W%8==0, W<=128)，H>=3，pad∈{0,1}，
// - 核心数据流：全 40 核按 (plane, strip) 均分，双缓冲 1D 连续 DataCopy + vreducev2
//   + 双累加器 Axpy（PipeBarrier 减半）+ MTE3 写回完全重叠；pad=0 用左移 1/2 零清边
// - UB 布局：所有 Duplicate 目标缓冲严格前置在 <64KB 地址区间（规避 CANN 9.0.0 16-bit
// - 数值域约束：按赛事常规有限浮点输入执行纯向量快径，不保留非有限标量分支。
template <typename T>
__aicore__ static inline void IssueStripK3Load(const LocalTensor<T>& xRaw, const GlobalTensor<T>& xGm, uint64_t tIdx,
                                               uint32_t slot, uint32_t xSlot, uint32_t block, uint32_t numStrips,
                                               uint32_t stripOh, uint32_t H, uint32_t W, uint32_t OH, uint32_t P,
                                               uint64_t inPlane)
{
    const uint64_t plane = tIdx / static_cast<uint64_t>(numStrips);
    const uint32_t st = static_cast<uint32_t>(tIdx - plane * static_cast<uint64_t>(numStrips));
    const uint32_t ohBeg = st * stripOh;
    const uint32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
    const uint32_t topZero = (P == 1U && ohBeg == 0U) ? 1U : 0U;
    const uint32_t ihFirst = (P == 1U) ? ((ohBeg > 0U) ? (ohBeg - 1U) : 0U) : ohBeg;
    const uint32_t ihLast = (P == 1U) ? ((ohBeg + curOh < H) ? (ohBeg + curOh) : (H - 1U)) : (ohBeg + curOh + 1U);
    const uint32_t validRows = ihLast - ihFirst + 1U;
    DataCopy(xRaw[slot * xSlot + block + topZero * W],
             xGm[plane * inPlane + static_cast<uint64_t>(ihFirst) * static_cast<uint64_t>(W)], validRows * W);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunStripK3ZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                              const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalTasks = static_cast<uint64_t>(d.taskCount);
    const uint64_t tBeg = (static_cast<uint64_t>(bid) * totalTasks) / static_cast<uint64_t>(bnum);
    const uint64_t tEnd = (static_cast<uint64_t>(bid + 1U) * totalTasks) / static_cast<uint64_t>(bnum);
    if (tBeg >= tEnd)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    constexpr uint32_t SLOT_OUT = (sizeof(T) == 2) ? 3072U : 2048U;
    constexpr uint32_t SLOT_IN = (sizeof(T) == 2) ? 3584U : 2304U;
    constexpr uint32_t X_SLOT = SLOT_IN + 2U * BLOCK;
    constexpr uint32_t MAX_PAT_BYTES = (sizeof(T) == 2) ? 576U : 384U;
    using PatT = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t OH = static_cast<uint32_t>(d.oh);
    const uint32_t OW = static_cast<uint32_t>(d.ow);
    const uint32_t P = static_cast<uint32_t>(d.pad);
    const uint32_t stripOh = static_cast<uint32_t>(d.tileRows);
    const uint32_t numStrips = (OH + stripOh - 1U) / stripOh;
    const uint64_t inPlane = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t outPlane = static_cast<uint64_t>(OH) * static_cast<uint64_t>(OW);
    const uint32_t myTasks = static_cast<uint32_t>(tEnd - tBeg);
    const uint64_t pFirst = tBeg / static_cast<uint64_t>(numStrips);
    const uint64_t pLast = (tEnd - 1ULL) / static_cast<uint64_t>(numStrips);
    const uint64_t myPlaneSpan = pLast - pFirst + 1ULL;
    const uint32_t pFirstC =
        (d.n == 1) ? static_cast<uint32_t>(pFirst) : static_cast<uint32_t>(pFirst % static_cast<uint64_t>(C));
    const bool localContig =
        (static_cast<uint64_t>(pFirstC) + myPlaneSpan <= static_cast<uint64_t>(C)) && (myPlaneSpan <= 512ULL);
    const uint32_t wbBase = localContig ? pFirstC : 0U;
    const uint32_t wbCnt = localContig ? static_cast<uint32_t>(myPlaneSpan) : C;
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    const bool streamRows = sizeof(T) == 4 && d.streamCubeInput;
    if (streamRows)
        xGm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // UB 精确排布：Duplicate 目标（patU8/shA/shB/sum0/sum1）在低地址 <43KB，与 xRaw/outUb 在 mod-64KB 严格互斥
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto patU8 = ub.Alloc<uint8_t, 2U * MAX_PAT_BYTES>();
    auto shA = ub.Alloc<T, SLOT_IN>();
    auto shB = ub.Alloc<T, SLOT_IN>();
    auto sum0 = ub.Alloc<float, (sizeof(T) == 4 ? 2U : 1U) * SLOT_OUT>();
    auto sum1 = ub.Alloc<float, SLOT_OUT>();
    auto xRaw = ub.Alloc<T, 2U * X_SLOT>();
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2)
        outUb = ub.Alloc<half, 2U * SLOT_OUT>();
    auto wUb = ub.Alloc<T, 4624U>();
    auto bUb = ub.Alloc<float, 512U>();
    const uint32_t maxInElems = (stripOh + 2U) * W;
    const uint32_t patBytes = (((maxInElems + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t patWords = patBytes / static_cast<uint32_t>(sizeof(PatT));
    auto patA = patU8.template ReinterpretCast<PatT>();
    auto patB = patU8[MAX_PAT_BYTES].template ReinterpretCast<PatT>();
    DataCopyPad(wUb, wGm[static_cast<uint64_t>(wbBase) * 9ULL], DataCopyExtParams{1U, wbCnt * 9U * EB, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    if (d.hasBias) {
        DataCopyPad(bUb, bGm[wbBase], DataCopyExtParams{1U, wbCnt * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(0);
    // 初始化首尾 32B 零保护槽与 vreducev2 移位掩码（pad=1: 右1/左1；pad=0: 左1/左2）
    if (P == 1U) {
        Duplicate(xRaw, static_cast<T>(0), BLOCK);
        if (myTasks > 1U)
            Duplicate(xRaw[X_SLOT], static_cast<T>(0), BLOCK);
    }
    Duplicate(patA[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
    Duplicate(patB[BLOCK], static_cast<PatT>(~PatT(0)), patWords - BLOCK);
    if constexpr (sizeof(T) == 2) {
        patA.SetValue(0, (P == 1U) ? static_cast<uint16_t>(DwBits::kHalfWordHighBit)
                                   : static_cast<uint16_t>(DwBits::kExceptFirstLane));
        patB.SetValue(0, (P == 1U) ? static_cast<uint16_t>(DwBits::kExceptFirstLane)
                                   : static_cast<uint16_t>(DwBits::kSkipFirstPair));
    } else {
        patA.SetValue(0, (P == 1U) ? static_cast<uint32_t>(DwBits::kAlignDown128)
                                   : static_cast<uint32_t>(DwBits::kAlignDown2));
        patB.SetValue(0, (P == 1U) ? static_cast<uint32_t>(DwBits::kAlignDown2)
                                   : static_cast<uint32_t>(DwBits::kAlignDown4));
    }
    for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
        patA.SetValue(bi, static_cast<PatT>(~PatT(0)));
        patB.SetValue(bi, static_cast<PatT>(~PatT(0)));
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    if (P == 1U) {
        // V->MTE2 保护首槽 guard zero 初始化后再向 xRaw[BLOCK..] 搬入数据
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
    }
    IssueStripK3Load<T>(xRaw, xGm, tBeg, 0U, X_SLOT, BLOCK, numStrips, stripOh, H, W, OH, P, inPlane);
    const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
    const uint8_t rowStride = static_cast<uint8_t>(W / BLOCK);
    const uint8_t groupStride = static_cast<uint8_t>(8U * rowStride);
    for (uint32_t ti = 0U; ti < myTasks; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t ns = s ^ 1U;
        const event_t evS = static_cast<event_t>(s);
        const event_t evNs = static_cast<event_t>(ns);
        if (ti + 1U < myTasks) {
            if (ti >= 1U)
                WaitFlag<HardEvent::V_MTE2>(evNs);
            IssueStripK3Load<T>(xRaw, xGm, tBeg + static_cast<uint64_t>(ti + 1U), ns, X_SLOT, BLOCK, numStrips, stripOh,
                                H, W, OH, P, inPlane);
        }
        const uint64_t tCur = tBeg + static_cast<uint64_t>(ti);
        const uint64_t plane = tCur / static_cast<uint64_t>(numStrips);
        const uint32_t st = static_cast<uint32_t>(tCur - plane * static_cast<uint64_t>(numStrips));
        const uint32_t ohBeg = st * stripOh;
        const uint32_t curOh = (OH - ohBeg < stripOh) ? (OH - ohBeg) : stripOh;
        const uint32_t topZero = (P == 1U && ohBeg == 0U) ? 1U : 0U;
        const uint32_t botZero = (P == 1U && (ohBeg + curOh == H)) ? 1U : 0U;
        const uint32_t ihFirst = (P == 1U) ? ((ohBeg > 0U) ? (ohBeg - 1U) : 0U) : ohBeg;
        const uint32_t ihLast = (P == 1U) ? ((ohBeg + curOh < H) ? (ohBeg + curOh) : (H - 1U)) : (ohBeg + curOh + 1U);
        const uint32_t validRows = ihLast - ihFirst + 1U;
        const uint32_t inRows = curOh + 2U;
        const uint32_t totIn = inRows * W;
        const uint32_t curOutElems = curOh * W;
        const uint32_t ch =
            (d.n == 1) ? static_cast<uint32_t>(plane) : static_cast<uint32_t>(plane % static_cast<uint64_t>(C));
        const uint32_t wbIdx = localContig ? (ch - wbBase) : ch;
        const uint32_t wOff = wbIdx * 9U;
        auto xRawS = xRaw[s * X_SLOT];
        auto xDataS = xRawS[BLOCK];
        auto sum0Cur = (sizeof(T) == 4) ? sum0[s * SLOT_OUT] : sum0;
        WaitFlag<HardEvent::MTE2_V>(evS);
        if (ti == 0U)
            WaitFlag<HardEvent::MTE2_S>(0);
        if constexpr (sizeof(T) == 4) {
            if (ti >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
        }
        const T w0 = wUb.GetValue(wOff + 0U), w1 = wUb.GetValue(wOff + 1U), w2 = wUb.GetValue(wOff + 2U);
        const T w3 = wUb.GetValue(wOff + 3U), w4 = wUb.GetValue(wOff + 4U), w5 = wUb.GetValue(wOff + 5U);
        const T w6 = wUb.GetValue(wOff + 6U), w7 = wUb.GetValue(wOff + 7U), w8 = wUb.GetValue(wOff + 8U);
        const float bv = d.hasBias ? bUb.GetValue(wbIdx) : 0.0f;
        if (topZero)
            Duplicate(xDataS, static_cast<T>(0), W);
        if (botZero)
            Duplicate(xDataS[(topZero + validRows) * W], static_cast<T>(0), W);
        Duplicate(xDataS[totIn], static_cast<T>(0), BLOCK);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        if constexpr (sizeof(T) == 2) {
            set_vector_mask(0, (P == 1U) ? (totIn + BLOCK - 1U) : (totIn + 1U));
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shA.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>((P == 1U ? xRawS : xDataS).GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patA.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, (P == 1U) ? (totIn + 1U) : (totIn + 2U));
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shB.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patB.GetPhyAddr()), 1, 1, 0, 8, 0);
        } else {
            set_vector_mask(0, (P == 1U) ? (totIn + BLOCK - 1U) : (totIn + 1U));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shA.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>((P == 1U ? xRawS : xDataS).GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patA.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, (P == 1U) ? (totIn + 1U) : (totIn + 2U));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(shB.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(patB.GetPhyAddr()), 1, 1, 0, 8, 0);
        }
        SetMaskNorm();
        ResetMask();
        PipeBarrier<PIPE_V>();
        if (P == 1U) {
            const uint8_t complete = static_cast<uint8_t>(inRows >> 3);
            const uint8_t tail = static_cast<uint8_t>(inRows & 7U);
            const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * W;
            if (complete > 0U) {
                if constexpr (sizeof(T) == 2) {
                    uint64_t lm[2] = {DwBits::kRepeatEvery16Bits, DwBits::kRepeatEvery16Bits};
                    uint64_t rm[2] = {DwBits::kLastLanePer16, DwBits::kLastLanePer16};
                    Duplicate(shA, static_cast<T>(0), lm, complete, rowStride, groupStride);
                    Duplicate(shB[W - BLOCK], static_cast<T>(0), rm, complete, rowStride, groupStride);
                } else {
                    uint64_t lm[2] = {DwBits::kRepeatEveryByte, 0ULL};
                    uint64_t rm[2] = {DwBits::kLastLanePerByte, 0ULL};
                    Duplicate(shA, static_cast<T>(0), lm, complete, rowStride, groupStride);
                    Duplicate(shB[W - BLOCK], static_cast<T>(0), rm, complete, rowStride, groupStride);
                }
            }
            if (tail > 0U) {
                uint64_t lm[2] = {1ULL, 0ULL};
                uint64_t rm[2] = {1ULL << (BLOCK - 1U), 0ULL};
                Duplicate(shA[tailOff], static_cast<T>(0), lm, tail, 1, rowStride);
                Duplicate(shB[tailOff + W - BLOCK], static_cast<T>(0), rm, tail, 1, rowStride);
            }
            ResetMask();
        }
        auto src0 = (P == 1U) ? shA : xDataS;
        auto src1 = (P == 1U) ? xDataS : shA;
        auto src2 = shB;
        if (curOutElems <= 1280U && !streamRows) {
            Duplicate(sum0Cur, bv, curOutElems);
            Duplicate(sum1, 0.0f, curOutElems);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<T, MaskMode::COUNTER>(0, curOutElems);
            Axpy<float, T, false>(sum0Cur, src0[0], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum1, src1[0], w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src2[0], w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum1, src0[W], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src1[W], w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum1, src2[W], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src0[2U * W], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, T, false>(sum1, src1[2U * W], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src2[2U * W], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::V_MTE2>(evS);
            Add(sum0Cur, sum0Cur, sum1, curOutElems);
            PipeBarrier<PIPE_V>();
        } else {
            const bool seedFirst = (sizeof(T) == 4) && (!d.hasBias || streamRows);
            if constexpr (sizeof(T) == 4) {
                if (seedFirst) {
                    // RAW 保护：P==1 时等待上方 Duplicate(shA) 清左边界列完成再读 src0(shA)
                    if (P == 1U)
                        PipeBarrier<PIPE_V>();
                    Muls(sum0Cur, src0[0], w0, curOutElems);
                } else {
                    Duplicate(sum0Cur, bv, curOutElems);
                }
            } else {
                Duplicate(sum0Cur, bv, curOutElems);
            }
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<T, MaskMode::COUNTER>(0, curOutElems);
            if (!seedFirst) {
                Axpy<float, T, false>(sum0Cur, src0[0], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                PipeBarrier<PIPE_V>();
            }
            Axpy<float, T, false>(sum0Cur, src1[0], w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src2[0], w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src0[W], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src1[W], w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src2[W], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src0[2U * W], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src1[2U * W], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, T, false>(sum0Cur, src2[2U * W], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::V_MTE2>(evS);
            if (streamRows && d.hasBias) {
                // 所有 tap 已按行序累加，偏置在与公开参考相同的位置加入。
                Adds(sum0Cur, sum0Cur, bv, curOutElems);
                PipeBarrier<PIPE_V>();
            }
        }
        const uint64_t yOff = plane * outPlane + static_cast<uint64_t>(ohBeg) * static_cast<uint64_t>(OW);
        if constexpr (sizeof(T) == 2) {
            auto outCur = outUb[s * SLOT_OUT];
            if (ti >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
            Cast(outCur, sum0Cur, RoundMode::CAST_RINT, curOutElems);
            SetFlag<HardEvent::V_MTE3>(evS);
            WaitFlag<HardEvent::V_MTE3>(evS);
            if (P == 1U) {
                DataCopy(yGm[yOff], outCur, curOutElems);
            } else {
                DataCopyPad(yGm[yOff], outCur, DataCopyExtParams{static_cast<uint16_t>(curOh), OW * 2U, 0U, 0U, 0U});
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::MTE3_V>(evS);
        } else {
            SetFlag<HardEvent::V_MTE3>(evS);
            WaitFlag<HardEvent::V_MTE3>(evS);
            if (P == 1U) {
                DataCopy(yGm[yOff], sum0Cur, curOutElems);
            } else {
                DataCopyPad(yGm[yOff], sum0Cur, DataCopyExtParams{static_cast<uint16_t>(curOh), OW * 4U, 0U, 0U, 0U});
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::MTE3_V>(evS);
        }
    }
}

// Zero-TPipe noinline Channel-Major Batch-Fused FP16 K=3 S=1 P=1 D=1 (按 AlignedW 模板拆离，将函数体从 14KB 压至 ~7KB << 16KB L1 I-Cache)
template <bool AlignedW>
__aicore__ __attribute__((noinline)) void RunChannelBatchK3ZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                     const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalTasks = static_cast<uint64_t>(d.taskCount);
    const uint64_t tBeg = (static_cast<uint64_t>(bid) * totalTasks) / static_cast<uint64_t>(bnum);
    const uint64_t tEnd = (static_cast<uint64_t>(bid + 1U) * totalTasks) / static_cast<uint64_t>(bnum);
    if (tBeg >= tEnd)
        return;
    constexpr uint32_t BLOCK = 16U;
    const uint32_t N = static_cast<uint32_t>(d.n);
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t W_pad = static_cast<uint32_t>(d.layoutWidth);
    const uint32_t groupsPerCh = static_cast<uint32_t>(d.layoutHeight);
    const uint32_t bChunk = static_cast<uint32_t>(d.tileRows);
    const uint32_t bStride = (bChunk > 1U) ? ((H + 1U) * W_pad) : (H * W_pad);
    const uint64_t batchStep = static_cast<uint64_t>(C) * static_cast<uint64_t>(HW);
    const uint32_t myTasks = static_cast<uint32_t>(tEnd - tBeg);
    const uint32_t cBeg = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
    const uint32_t cEnd = static_cast<uint32_t>((tEnd - 1ULL) / static_cast<uint64_t>(groupsPerCh));
    const uint32_t cCnt = cEnd - cBeg + 1U;
    const uint32_t maxElems = (bChunk > 1U) ? (bChunk * bStride - W_pad) : (H * W_pad);
    const uint32_t twoW = 2U * W_pad;
    const UnaryRepeatParams axRep{1, 1, 8, 4};
    GlobalTensor<half> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ half*)x);
    wGm.SetGlobalBuffer((__gm__ half*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ half*)y);
    if constexpr (AlignedW) {
        // 低区 [0, sumBytes) 留空隔离 sumUb 的 16-bit 截断映射，工作区 [sumBytes, 64KB) 全在 Slice 0，
        // sumUb 精确落入 [64KB, 128KB) Slice 1，实现 9/9 Axpy 跨 Slice 零端口冲突 + 原生 Duplicate 零额外屏障。
        const uint32_t patBytes = (((maxElems + BLOCK + 255U) / 256U) * 32U) + 64U;
        const uint32_t patBytesAl = ((patBytes + 255U) / 256U) * 256U;
        const uint32_t patWords = patBytes / 2U;
        const uint32_t xSlot = ((maxElems + 2U * W_pad + 255U) / 256U) * 256U;
        const uint32_t sumCap = ((maxElems + 127U) / 128U) * 128U;
        const uint32_t outCap = ((maxElems + 255U) / 256U) * 256U;
        const uint32_t sumBytes = sumCap * 4U;
        const uint32_t workBytes = 2U * patBytesAl + 4U * xSlot * 2U;
        const bool splitSlice = (sumBytes + workBytes <= 65536U);
        const uint32_t xRawEndBytes = splitSlice ? (sumBytes + workBytes) : (workBytes + 256U);
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
        if (splitSlice) {
            auto sliceGap = ub.Alloc<uint8_t>(sumBytes);
            (void)sliceGap;
        }
        auto patU8 = ub.Alloc<uint8_t>(2U * patBytesAl);
        auto shLBase = ub.Alloc<half>(xSlot);
        LocalTensor<float> bvVec;
        if (!splitSlice)
            bvVec = ub.Alloc<float>(64U);
        auto shRBase = ub.Alloc<half>(xSlot);
        auto xRaw = ub.Alloc<half>(2U * xSlot);
        if (splitSlice && (sumBytes + workBytes < 65536U)) {
            auto pad64k = ub.Alloc<uint8_t>(65536U - (sumBytes + workBytes));
            (void)pad64k;
        }
        auto sumUb = ub.Alloc<float>(sumCap);
        auto outUb = ub.Alloc<half>(2U * outCap);
        auto wUb = ub.Alloc<half>(4624U);
        auto bUb = ub.Alloc<float>(512U);
        auto patR1 = patU8.ReinterpretCast<uint16_t>();
        auto patL1 = patU8[patBytesAl].ReinterpretCast<uint16_t>();
        // 启动段严格隔离 S_V 与各段 Duplicate（patU8 / shL+shR / xRaw0 / xRaw1），避免 16-bit 截断 WAW
        patR1.SetValue(0, uint16_t(DwBits::kHalfWordHighBit));
        patL1.SetValue(0, uint16_t(DwBits::kExceptFirstLane));
        for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
            patR1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patL1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        Duplicate(patR1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patL1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        PipeBarrier<PIPE_V>();
        Duplicate(shLBase, static_cast<half>(0), W_pad);
        Duplicate(shRBase, static_cast<half>(0), W_pad);
        Duplicate(shLBase[W_pad + maxElems], static_cast<half>(0), W_pad);
        Duplicate(shRBase[W_pad + maxElems], static_cast<half>(0), W_pad);
        PipeBarrier<PIPE_V>();
        Duplicate(xRaw, static_cast<half>(0), W_pad);
        for (uint32_t bi = 0U; bi < bChunk; ++bi) {
            Duplicate(xRaw[W_pad + bi * bStride + H * W_pad], static_cast<half>(0), W_pad);
        }
        if (myTasks > 1U) {
            if (xRawEndBytes > 65536U)
                PipeBarrier<PIPE_V>();
            Duplicate(xRaw[xSlot], static_cast<half>(0), W_pad);
            for (uint32_t bi = 0U; bi < bChunk; ++bi) {
                Duplicate(xRaw[xSlot + W_pad + bi * bStride + H * W_pad], static_cast<half>(0), W_pad);
            }
        }
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        // 在全部启动 Duplicate 经 V_MTE2 落定后再并发发射 wUb/bUb 与 wave-0 xRaw DMA
        DataCopyPad(wUb, wGm[static_cast<uint64_t>(cBeg) * 9ULL], DataCopyExtParams{1U, cCnt * 18U, 0U, 0U, 0U},
                    DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
        if (d.hasBias) {
            DataCopyPad(bUb, bGm[cBeg], DataCopyExtParams{1U, cCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(2);
        {
            const uint32_t c0 = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg0 =
                static_cast<uint32_t>(tBeg - static_cast<uint64_t>(c0) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg0 = bg0 * bChunk;
            const uint32_t bCnt0 = (bBeg0 + bChunk <= N) ? bChunk : (N - bBeg0);
            auto dst0 = xRaw[W_pad];
            const uint64_t gmBase0 =
                (static_cast<uint64_t>(bBeg0) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)) *
                static_cast<uint64_t>(HW);
            for (uint32_t bi = 0U; bi < bCnt0; ++bi) {
                DataCopy(dst0[bi * bStride], xGm[gmBase0 + static_cast<uint64_t>(bi) * batchStep], HW);
            }
        }
        SetFlag<HardEvent::MTE2_V>(0);
        const uint8_t rowStride = static_cast<uint8_t>(W_pad / BLOCK);
        const uint8_t groupStride = static_cast<uint8_t>(8U * rowStride);
        for (uint32_t ti = 0U; ti < myTasks; ++ti) {
            const uint32_t s = ti & 1U;
            const uint32_t ns = s ^ 1U;
            const event_t evS = static_cast<event_t>(s);
            const event_t evNs = static_cast<event_t>(ns);
            if (ti + 1U < myTasks) {
                if (ti >= 1U)
                    WaitFlag<HardEvent::V_MTE2>(evNs);
                const uint64_t tNxt = tBeg + static_cast<uint64_t>(ti + 1U);
                const uint32_t cN = static_cast<uint32_t>(tNxt / static_cast<uint64_t>(groupsPerCh));
                const uint32_t bgN =
                    static_cast<uint32_t>(tNxt - static_cast<uint64_t>(cN) * static_cast<uint64_t>(groupsPerCh));
                const uint32_t bBegN = bgN * bChunk;
                const uint32_t bCntN = (bBegN + bChunk <= N) ? bChunk : (N - bBegN);
                auto dstN = xRaw[ns * xSlot + W_pad];
                const uint64_t gmBaseN =
                    (static_cast<uint64_t>(bBegN) * static_cast<uint64_t>(C) + static_cast<uint64_t>(cN)) *
                    static_cast<uint64_t>(HW);
                for (uint32_t bi = 0U; bi < bCntN; ++bi) {
                    DataCopy(dstN[bi * bStride], xGm[gmBaseN + static_cast<uint64_t>(bi) * batchStep], HW);
                }
                SetFlag<HardEvent::MTE2_V>(evNs);
            }
            const uint64_t tCur = tBeg + static_cast<uint64_t>(ti);
            const uint32_t c = static_cast<uint32_t>(tCur / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg =
                static_cast<uint32_t>(tCur - static_cast<uint64_t>(c) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg = bg * bChunk;
            const uint32_t bCnt = (bBeg + bChunk <= N) ? bChunk : (N - bBeg);
            const uint32_t curElems = (bChunk > 1U) ? (bCnt * bStride - W_pad) : (H * W_pad);
            auto xRawS = xRaw[s * xSlot];
            auto xDataS = xRawS[W_pad];
            auto outUbS = outUb[s * outCap];
            WaitFlag<HardEvent::MTE2_V>(evS);
            if (ti == 0U)
                WaitFlag<HardEvent::MTE2_S>(2);
            const uint32_t cLoc = c - cBeg;
            const uint32_t wOff = cLoc * 9U;
            const half w0 = wUb.GetValue(wOff + 0U), w1 = wUb.GetValue(wOff + 1U), w2 = wUb.GetValue(wOff + 2U);
            const half w3 = wUb.GetValue(wOff + 3U), w4 = wUb.GetValue(wOff + 4U), w5 = wUb.GetValue(wOff + 5U);
            const half w6 = wUb.GetValue(wOff + 6U), w7 = wUb.GetValue(wOff + 7U), w8 = wUb.GetValue(wOff + 8U);
            const float bv = d.hasBias ? bUb.GetValue(cLoc) : 0.0f;
            SetMaskCount();
            set_vector_mask(0, curElems + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shLBase[W_pad].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xRawS[W_pad - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            // RAW 保护：仅当 xRaw 末端超 64KB 可能与 shLBase 截断别名时隔离两条 vreducev2
            if (xRawEndBytes > 65536U)
                PipeBarrier<PIPE_V>();
            set_vector_mask(0, curElems + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shRBase[W_pad].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            if (!splitSlice) {
                // WAW 保护（!splitSlice 路径）：Duplicate 仅写低址 bvVec，经 Copy 广播至高址 sumUb 避免 16-bit 截断与在途 xRaw MTE2 竞态
                Duplicate(bvVec, bv, 64U);
                PipeBarrier<PIPE_V>();
                const uint32_t fullReps = curElems >> 6;
                const uint32_t tailE = curElems & 63U;
                if (fullReps > 0U) {
                    Copy(sumUb, bvVec, uint64_t(64), static_cast<uint8_t>(fullReps), CopyRepeatParams{1, 1, 8, 0});
                }
                if (tailE > 0U) {
                    Copy(sumUb[fullReps << 6], bvVec, static_cast<uint64_t>(tailE), uint8_t(1),
                         CopyRepeatParams{1, 1, 8, 0});
                    ResetMask();
                }
            }
            if (bCnt < bChunk) {
                Duplicate(shLBase[W_pad + curElems], static_cast<half>(0), W_pad);
                Duplicate(shRBase[W_pad + curElems], static_cast<half>(0), W_pad);
            }
            const uint32_t rows = curElems / W_pad;
            const uint8_t complete = static_cast<uint8_t>(rows >> 3);
            const uint8_t tail = static_cast<uint8_t>(rows & 7U);
            const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * W_pad;
            if (complete > 0U) {
                uint64_t lm[2] = {DwBits::kRepeatEvery16Bits, DwBits::kRepeatEvery16Bits};
                uint64_t rm[2] = {DwBits::kLastLanePer16, DwBits::kLastLanePer16};
                Duplicate(shLBase[W_pad], static_cast<half>(0), lm, complete, rowStride, groupStride);
                Duplicate(shRBase[W_pad + W_pad - BLOCK], static_cast<half>(0), rm, complete, rowStride, groupStride);
            }
            if (tail > 0U) {
                uint64_t lm[2] = {1ULL, 0ULL};
                uint64_t rm[2] = {1ULL << (BLOCK - 1U), 0ULL};
                Duplicate(shLBase[W_pad + tailOff], static_cast<half>(0), lm, tail, 1, rowStride);
                Duplicate(shRBase[W_pad + tailOff + W_pad - BLOCK], static_cast<half>(0), rm, tail, 1, rowStride);
            }
            ResetMask();
            // sumUb 位于 Slice 1 [64KB, 128KB)，与 Slice 0 shL/shR 完全隔离，与边界清零并发并于下方单次 PipeBarrier 汇合。
            if (splitSlice)
                Duplicate(sumUb, bv, curElems);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<half, MaskMode::COUNTER>(0, curElems);
            Axpy<float, half, false>(sumUb, shLBase, w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, xRawS, w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, shRBase, w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, shLBase[W_pad], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, xDataS, w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, shRBase[W_pad], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, shLBase[twoW], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, xRawS[twoW], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, shRBase[twoW], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::V_MTE2>(evS);
            if (ti >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
            Cast(outUbS, sumUb, RoundMode::CAST_RINT, curElems);
            SetFlag<HardEvent::V_MTE3>(evS);
            WaitFlag<HardEvent::V_MTE3>(evS);
            const uint64_t yGmBase =
                (static_cast<uint64_t>(bBeg) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c)) *
                static_cast<uint64_t>(HW);
            for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                DataCopy(yGm[yGmBase + static_cast<uint64_t>(bi) * batchStep], outUbS[bi * bStride], HW);
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::MTE3_V>(evS);
        }
        return;
    } else {
        // Unaligned even-W path (3-acc 跨 64KB Slice + 零高位 Duplicate): 1D contiguous burst MTE2/MTE3 + u32 Gather unpack/pack
        constexpr uint32_t SLOT_CAP = 4224U;
        constexpr uint32_t RAW_SLOT = 4608U;
        constexpr uint32_t MAX_WPAD = 128U;
        constexpr uint32_t X_SLOT = SLOT_CAP + 2U * MAX_WPAD;
        constexpr uint32_t MAX_PAT_BYTES = (((SLOT_CAP + BLOCK + 255U) / 256U) * 32U) + 64U;
        const uint32_t rawAl = ((HW + 15U) / 16U) * 16U;
        const uint32_t rawSlotStep = rawAl + 16U;
        const bool rawAl32 = ((HW & 15U) == 0U);
        const uint32_t wPairs = W >> 1;
        const uint32_t wPadPairs = W_pad >> 1;
        const uint32_t zeroByte = rawAl * 2U;
        const uint32_t bStrideU32 = bStride >> 1;
        const uint32_t rawStepU32 = rawSlotStep >> 1;
        const uint32_t rawAlU32 = rawAl >> 1;
        const uint32_t hWpadU32 = (H * W_pad) >> 1;
        // 跨 64KB Slice 精确排布（总 162.8 KiB < 172 KiB）：
        // 循环内所有 Duplicate 严格在 Slice 0，xPad/shL/shR 尾清零用 Copy(zero16H) 避免 16-bit 截断别名。
        constexpr uint32_t UNAL_SLICE0_USED = 3U * SLOT_CAP * 4U + 2U * MAX_PAT_BYTES + 32U;
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
        auto sumUb = ub.Alloc<float, SLOT_CAP>();
        auto sumUb1 = ub.Alloc<float, SLOT_CAP>();
        auto sumUb2 = ub.Alloc<float, SLOT_CAP>();
        auto patU8 = ub.Alloc<uint8_t, 2U * MAX_PAT_BYTES>();
        auto zero16H = ub.Alloc<half, 16U>();
        auto unalPad0 = ub.Alloc<uint8_t, 65536U - UNAL_SLICE0_USED>();
        (void)unalPad0;
        auto xPad = ub.Alloc<half, X_SLOT>();
        auto shLBase = ub.Alloc<half, X_SLOT>();
        auto shRBase = ub.Alloc<half, X_SLOT>();
        auto outPadUb = ub.Alloc<half, SLOT_CAP>();
        auto xInRaw = ub.Alloc<half, 2U * RAW_SLOT>();
        auto outUb = ub.Alloc<half, 2U * RAW_SLOT>();
        auto unpackIdx = ub.Alloc<uint32_t, 2112U>();
        auto packIdx = ub.Alloc<uint32_t, 2304U>();
        auto wUb = ub.Alloc<half, 4624U>();
        auto bUb = ub.Alloc<float, 512U>();
        const uint32_t patBytes = (((maxElems + BLOCK + 255U) / 256U) * 32U) + 64U;
        const uint32_t patWords = patBytes / 2U;
        auto patR1 = patU8.ReinterpretCast<uint16_t>();
        auto patL1 = patU8[MAX_PAT_BYTES].ReinterpretCast<uint16_t>();
        {
            auto zU32 = zero16H.ReinterpretCast<uint32_t>();
            for (uint32_t zi = 0U; zi < 8U; ++zi)
                zU32.SetValue(zi, 0U);
        }
        patR1.SetValue(0, uint16_t(DwBits::kHalfWordHighBit));
        patL1.SetValue(0, uint16_t(DwBits::kExceptFirstLane));
        for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
            patR1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patL1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
        }
        for (uint32_t c2 = 0U; c2 < wPairs; ++c2) {
            unpackIdx.SetValue(c2, c2 * 4U);
        }
        for (uint32_t c2 = wPairs; c2 < wPadPairs; ++c2) {
            unpackIdx.SetValue(c2, zeroByte);
        }
        const uint32_t gRows =
            ((wPairs & 7U) == 0U) ? 1U : (((wPairs & 3U) == 0U) ? 2U : (((wPairs & 1U) == 0U) ? 4U : 8U));
        const uint32_t initRows = (H < gRows) ? H : gRows;
        for (uint32_t r = 0U; r < initRows; ++r) {
            for (uint32_t c2 = 0U; c2 < wPairs; ++c2) {
                packIdx.SetValue(r * wPairs + c2, (r * W_pad + c2 * 2U) * 2U);
            }
        }
        for (uint32_t k = (HW >> 1); k < rawAlU32; ++k)
            packIdx.SetValue(k, 0U);
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        // 全部高位 Duplicate / Copy 清零与 unpackIdx 建表严格在首次 MTE2 前落定，避免与飞行中 MTE2 产生 16-bit 截断竞态
        const uint8_t wPadBlks = static_cast<uint8_t>(W_pad >> 4);
        Copy(xPad, zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
        Copy(xPad[W_pad + maxElems], zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
        Copy(shLBase, zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
        Copy(shLBase[W_pad + maxElems], zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
        Copy(shRBase, zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
        Copy(shRBase[W_pad + maxElems], zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
        for (uint32_t bi = 0U; bi < bChunk; ++bi) {
            Copy(xInRaw[bi * rawSlotStep + rawAl], zero16H, 16ULL, 1U, CopyRepeatParams{1, 1, 1, 0});
            if (myTasks > 1U)
                Copy(xInRaw[RAW_SLOT + bi * rawSlotStep + rawAl], zero16H, 16ULL, 1U, CopyRepeatParams{1, 1, 1, 0});
        }
        ResetMask();
        Duplicate(patR1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patL1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        PipeBarrier<PIPE_V>();
        {
            auto uI32 = unpackIdx.ReinterpretCast<int32_t>();
            for (uint32_t step = 1U; step < H; step <<= 1) {
                const uint32_t cntRows = (H - step < step) ? (H - step) : step;
                AddsI32Normal(uI32[step * wPadPairs], uI32, static_cast<int32_t>(step * W * 2U), cntRows * wPadPairs);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t padPairs = wPadPairs - wPairs;
            if (padPairs > 0U && H > 1U) {
                const uint64_t padMask = ((1ULL << padPairs) - 1ULL) << (8U - padPairs);
                uint64_t maskArr[2] = {padMask, 0ULL};
                const uint8_t repStr = static_cast<uint8_t>(wPadPairs >> 3);
                uint32_t r0 = 1U;
                while (r0 < H) {
                    const uint32_t rCnt = (H - r0 > 255U) ? 255U : (H - r0);
                    Duplicate(uI32[r0 * wPadPairs + (wPadPairs - 8U)], static_cast<int32_t>(zeroByte), maskArr,
                              static_cast<uint8_t>(rCnt), 1, repStr);
                    r0 += rCnt;
                }
                ResetMask();
            }
            if (bChunk > 1U) {
                PipeBarrier<PIPE_V>();
                Duplicate(uI32[H * wPadPairs], static_cast<int32_t>(zeroByte), wPadPairs);
            }
        }
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        if (myTasks > 1U)
            SetFlag<HardEvent::V_MTE2>(1);
        const DataCopyExtParams raw1DExt{1U, HW * 2U, 0U, 0U, 0U};
        const DataCopyPadExtParams<half> raw1DPad{false, 0U, 0U, static_cast<half>(0)};
        DataCopyPad(wUb, wGm[static_cast<uint64_t>(cBeg) * 9ULL], DataCopyExtParams{1U, cCnt * 18U, 0U, 0U, 0U},
                    DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
        if (d.hasBias) {
            DataCopyPad(bUb, bGm[cBeg], DataCopyExtParams{1U, cCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(2);
        {
            const uint32_t c0 = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg0 =
                static_cast<uint32_t>(tBeg - static_cast<uint64_t>(c0) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg0 = bg0 * bChunk;
            const uint32_t bCnt0 = (bBeg0 + bChunk <= N) ? bChunk : (N - bBeg0);
            const uint64_t gmBase0 =
                (static_cast<uint64_t>(bBeg0) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)) *
                static_cast<uint64_t>(HW);
            if (rawAl32) {
                for (uint32_t bi = 0U; bi < bCnt0; ++bi) {
                    DataCopy(xInRaw[bi * rawSlotStep], xGm[gmBase0 + static_cast<uint64_t>(bi) * batchStep], HW);
                }
            } else {
                for (uint32_t bi = 0U; bi < bCnt0; ++bi) {
                    DataCopyPad(xInRaw[bi * rawSlotStep], xGm[gmBase0 + static_cast<uint64_t>(bi) * batchStep],
                                raw1DExt, raw1DPad);
                }
            }
        }
        SetFlag<HardEvent::MTE2_V>(0);
        // 与首轮 MTE2 飞行重叠完成 packIdx 零 Duplicate 纯 AddsI32Normal 倍增树
        {
            auto pI32 = packIdx.ReinterpretCast<int32_t>();
            for (uint32_t step = gRows; step < H; step <<= 1) {
                const uint32_t cntRows = (H - step < step) ? (H - step) : step;
                AddsI32Normal(pI32[step * wPairs], pI32, static_cast<int32_t>(step * W_pad * 2U), cntRows * wPairs);
                PipeBarrier<PIPE_V>();
            }
        }
        auto xDataS = xPad[W_pad];
        auto xPadU32 = xDataS.ReinterpretCast<uint32_t>();
        auto outPadU32 = outPadUb.ReinterpretCast<uint32_t>();
        for (uint32_t ti = 0U; ti < myTasks; ++ti) {
            const uint32_t s = ti & 1U;
            const uint32_t ns = s ^ 1U;
            const event_t evS = static_cast<event_t>(s);
            const event_t evNs = static_cast<event_t>(ns);
            if (ti + 1U < myTasks) {
                WaitFlag<HardEvent::V_MTE2>(evNs);
                const uint64_t tNxt = tBeg + static_cast<uint64_t>(ti + 1U);
                const uint32_t cN = static_cast<uint32_t>(tNxt / static_cast<uint64_t>(groupsPerCh));
                const uint32_t bgN =
                    static_cast<uint32_t>(tNxt - static_cast<uint64_t>(cN) * static_cast<uint64_t>(groupsPerCh));
                const uint32_t bBegN = bgN * bChunk;
                const uint32_t bCntN = (bBegN + bChunk <= N) ? bChunk : (N - bBegN);
                auto dstN = xInRaw[ns * RAW_SLOT];
                const uint64_t gmBaseN =
                    (static_cast<uint64_t>(bBegN) * static_cast<uint64_t>(C) + static_cast<uint64_t>(cN)) *
                    static_cast<uint64_t>(HW);
                if (rawAl32) {
                    for (uint32_t bi = 0U; bi < bCntN; ++bi) {
                        DataCopy(dstN[bi * rawSlotStep], xGm[gmBaseN + static_cast<uint64_t>(bi) * batchStep], HW);
                    }
                } else {
                    for (uint32_t bi = 0U; bi < bCntN; ++bi) {
                        DataCopyPad(dstN[bi * rawSlotStep], xGm[gmBaseN + static_cast<uint64_t>(bi) * batchStep],
                                    raw1DExt, raw1DPad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(evNs);
            }
            const uint64_t tCur = tBeg + static_cast<uint64_t>(ti);
            const uint32_t c = static_cast<uint32_t>(tCur / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg =
                static_cast<uint32_t>(tCur - static_cast<uint64_t>(c) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg = bg * bChunk;
            const uint32_t bCnt = (bBeg + bChunk <= N) ? bChunk : (N - bBeg);
            const uint32_t curElems = (bChunk > 1U) ? (bCnt * bStride - W_pad) : (H * W_pad);
            auto xInRawS = xInRaw[s * RAW_SLOT];
            auto xInU32 = xInRawS.ReinterpretCast<uint32_t>();
            auto outUbS = outUb[s * RAW_SLOT];
            auto outRawU32 = outUbS.ReinterpretCast<uint32_t>();
            WaitFlag<HardEvent::MTE2_V>(evS);
            if (ti == 0U)
                WaitFlag<HardEvent::MTE2_S>(2);
            for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                const uint32_t cntU32 = (bi + 1U < bCnt) ? bStrideU32 : hWpadU32;
                Gather(xPadU32[bi * bStrideU32], xInU32[bi * rawStepU32], unpackIdx, 0U, cntU32);
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::V_MTE2>(evS);
            if (bCnt < bChunk) {
                Copy(xPad[W_pad + curElems], zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
                Copy(shLBase[W_pad + curElems], zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
                Copy(shRBase[W_pad + curElems], zero16H, 16ULL, wPadBlks, CopyRepeatParams{1, 1, 1, 0});
                ResetMask();
            }
            PipeBarrier<PIPE_V>();
            const uint32_t cLoc = c - cBeg;
            const uint32_t wOff = cLoc * 9U;
            const half w0 = wUb.GetValue(wOff + 0U), w1 = wUb.GetValue(wOff + 1U), w2 = wUb.GetValue(wOff + 2U);
            const half w3 = wUb.GetValue(wOff + 3U), w4 = wUb.GetValue(wOff + 4U), w5 = wUb.GetValue(wOff + 5U);
            const half w6 = wUb.GetValue(wOff + 6U), w7 = wUb.GetValue(wOff + 7U), w8 = wUb.GetValue(wOff + 8U);
            const float bv = d.hasBias ? bUb.GetValue(cLoc) : 0.0f;
            SetMaskCount();
            set_vector_mask(0, curElems + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shLBase[W_pad].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xPad[W_pad - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curElems + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shRBase[W_pad].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
            SetMaskNorm();
            ResetMask();
            Duplicate(sumUb, 0.0f, curElems);
            Duplicate(sumUb1, 0.0f, curElems);
            Duplicate(sumUb2, 0.0f, curElems);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask<half, MaskMode::COUNTER>(0, curElems);
            Axpy<float, half, false>(sumUb, shLBase, w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb1, xPad, w1, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb2, shRBase, w2, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, shLBase[W_pad], w3, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb1, xDataS, w4, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb2, shRBase[W_pad], w5, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            PipeBarrier<PIPE_V>();
            Axpy<float, half, false>(sumUb, shLBase[twoW], w6, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb1, xPad[twoW], w7, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            Axpy<float, half, false>(sumUb2, shRBase[twoW], w8, uint64_t(MASK_PLACEHOLDER), 1, axRep);
            SetMaskNorm();
            ResetMask();
            PipeBarrier<PIPE_V>();
            Add(sumUb, sumUb, sumUb1, curElems);
            PipeBarrier<PIPE_V>();
            Add(sumUb, sumUb, sumUb2, curElems);
            PipeBarrier<PIPE_V>();
            if (d.hasBias) {
                Adds(sumUb, sumUb, bv, curElems);
                PipeBarrier<PIPE_V>();
            }
            Cast(outPadUb, sumUb, RoundMode::CAST_RINT, curElems);
            PipeBarrier<PIPE_V>();
            if (ti >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
            for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                Gather(outRawU32[bi * rawStepU32], outPadU32[bi * bStrideU32], packIdx, 0U, rawAlU32);
            }
            SetFlag<HardEvent::V_MTE3>(evS);
            WaitFlag<HardEvent::V_MTE3>(evS);
            const uint64_t yGmBase =
                (static_cast<uint64_t>(bBeg) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c)) *
                static_cast<uint64_t>(HW);
            if (rawAl32) {
                for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                    DataCopy(yGm[yGmBase + static_cast<uint64_t>(bi) * batchStep], outUbS[bi * rawSlotStep], HW);
                }
            } else {
                for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                    DataCopyPad(yGm[yGmBase + static_cast<uint64_t>(bi) * batchStep], outUbS[bi * rawSlotStep],
                                raw1DExt);
                }
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::MTE3_V>(evS);
        }
    }
}

// 按行宽是否对齐分别实例化，避免热循环重复判断。
template <bool AlignedW>
__aicore__ __attribute__((noinline)) void RunChannelBatchK5ZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                     const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint32_t bid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t bnum = static_cast<uint32_t>(GetBlockNum());
    const uint64_t totalTasks = static_cast<uint64_t>(d.taskCount);
    const uint64_t tBeg = (static_cast<uint64_t>(bid) * totalTasks) / static_cast<uint64_t>(bnum);
    const uint64_t tEnd = (static_cast<uint64_t>(bid + 1U) * totalTasks) / static_cast<uint64_t>(bnum);
    if (tBeg >= tEnd)
        return;
    constexpr uint32_t BLOCK = 16U;
    constexpr uint32_t SLOT_CAP = 4224U;
    constexpr uint32_t MAX_WPAD = 128U;
    constexpr uint32_t X_SLOT = SLOT_CAP + 4U * MAX_WPAD;
    constexpr uint32_t MAX_PAT_BYTES = (((SLOT_CAP + BLOCK + 255U) / 256U) * 32U) + 64U;
    const uint32_t N = static_cast<uint32_t>(d.n);
    const uint32_t C = static_cast<uint32_t>(d.c);
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t W_pad = static_cast<uint32_t>(d.layoutWidth);
    const uint32_t groupsPerCh = static_cast<uint32_t>(d.layoutHeight);
    const uint32_t bChunk = static_cast<uint32_t>(d.tileRows);
    const uint32_t twoW = 2U * W_pad;
    const uint32_t bStride = (bChunk > 1U) ? ((H + 2U) * W_pad) : (H * W_pad);
    const uint64_t batchStep = static_cast<uint64_t>(C) * static_cast<uint64_t>(HW);
    const uint32_t myTasks = static_cast<uint32_t>(tEnd - tBeg);
    const uint32_t cBeg = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
    const uint32_t cEnd = static_cast<uint32_t>((tEnd - 1ULL) / static_cast<uint64_t>(groupsPerCh));
    const uint32_t cCnt = cEnd - cBeg + 1U;
    const uint32_t maxElems = (bChunk > 1U) ? (bChunk * bStride - twoW) : (H * W_pad);
    const UnaryRepeatParams axRep{1, 1, 8, 4};
    GlobalTensor<half> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ half*)x);
    wGm.SetGlobalBuffer((__gm__ half*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ half*)y);
    if constexpr (AlignedW) {
        // 跨 64KB Slice 精确排布（总 152.5KB < 160KB）：
        // shL2..shR2 边界 Duplicate 16-bit 截断落 [0, 37888)，与 xRaw(>=103424)/outUb(>=122368) 严格零交集
        constexpr uint32_t AL_PAD0_BYTES = 65536U - 3U * SLOT_CAP * 4U;
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
        auto sumUb = ub.Alloc<float, SLOT_CAP>();
        auto sumUb1 = ub.Alloc<float, SLOT_CAP>();
        auto sumUb2 = ub.Alloc<float, SLOT_CAP>();
        auto slicePad0 = ub.Alloc<uint8_t, AL_PAD0_BYTES>();
        (void)slicePad0;
        auto shL2 = ub.Alloc<half, X_SLOT>();
        auto shL1 = ub.Alloc<half, X_SLOT>();
        auto shR1 = ub.Alloc<half, X_SLOT>();
        auto shR2 = ub.Alloc<half, X_SLOT>();
        auto xRaw = ub.Alloc<half, 2U * X_SLOT>();
        auto outUb = ub.Alloc<half, 2U * SLOT_CAP>();
        auto patU8 = ub.Alloc<uint8_t, 4U * MAX_PAT_BYTES>();
        auto wUb = ub.Alloc<half, 6400U>();
        auto bUb = ub.Alloc<float, 256U>();
        const uint32_t patBytes = (((maxElems + BLOCK + 255U) / 256U) * 32U) + 64U;
        const uint32_t patWords = patBytes / 2U;
        auto patR2 = patU8.ReinterpretCast<uint16_t>();
        auto patR1 = patU8[MAX_PAT_BYTES].ReinterpretCast<uint16_t>();
        auto patL1 = patU8[2U * MAX_PAT_BYTES].ReinterpretCast<uint16_t>();
        auto patL2 = patU8[3U * MAX_PAT_BYTES].ReinterpretCast<uint16_t>();
        // 启动段严格隔离 S_V 与三段 Duplicate（xRaw / shL+shR / patU8），避免 CANN 9.0.0 16-bit 截断同流水 WAW/MTE2 碰撞
        patR2.SetValue(0, uint16_t(DwBits::kFinalLanePair));
        patR1.SetValue(0, uint16_t(DwBits::kHalfWordHighBit));
        patL1.SetValue(0, uint16_t(DwBits::kExceptFirstLane));
        patL2.SetValue(0, uint16_t(DwBits::kSkipFirstPair));
        for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
            patR2.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patR1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patL1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patL2.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        Duplicate(xRaw, static_cast<half>(0), twoW);
        if (myTasks > 1U)
            Duplicate(xRaw[X_SLOT], static_cast<half>(0), twoW);
        for (uint32_t bi = 0U; bi < bChunk; ++bi) {
            const uint32_t gOff = twoW + bi * bStride + H * W_pad;
            Duplicate(xRaw[gOff], static_cast<half>(0), twoW);
            if (myTasks > 1U)
                Duplicate(xRaw[X_SLOT + gOff], static_cast<half>(0), twoW);
        }
        // WAW 保护：隔离 xRaw 与 shL2..shR2 的 Duplicate
        PipeBarrier<PIPE_V>();
        Duplicate(shL2, static_cast<half>(0), twoW);
        Duplicate(shL2[twoW + maxElems], static_cast<half>(0), twoW);
        Duplicate(shL1, static_cast<half>(0), twoW);
        Duplicate(shL1[twoW + maxElems], static_cast<half>(0), twoW);
        Duplicate(shR1, static_cast<half>(0), twoW);
        Duplicate(shR1[twoW + maxElems], static_cast<half>(0), twoW);
        Duplicate(shR2, static_cast<half>(0), twoW);
        Duplicate(shR2[twoW + maxElems], static_cast<half>(0), twoW);
        // WAW 保护：隔离 shL/shR 与高位 patU8 的 Duplicate（规避 mod-64KB 截断别名冲突）
        PipeBarrier<PIPE_V>();
        Duplicate(patR2[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patR1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patL1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patL2[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        // 在全部启动 Duplicate 经 V_MTE2 落定后再并发发射 wUb/bUb 与 wave-0 xRaw DMA
        DataCopyPad(wUb, wGm[static_cast<uint64_t>(cBeg) * 25ULL], DataCopyExtParams{1U, cCnt * 50U, 0U, 0U, 0U},
                    DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
        if (d.hasBias) {
            DataCopyPad(bUb, bGm[cBeg], DataCopyExtParams{1U, cCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(2);
        {
            const uint32_t c0 = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg0 =
                static_cast<uint32_t>(tBeg - static_cast<uint64_t>(c0) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg0 = bg0 * bChunk;
            const uint32_t bCnt0 = (bBeg0 + bChunk <= N) ? bChunk : (N - bBeg0);
            auto dst0 = xRaw[twoW];
            const uint64_t gmBase0 =
                (static_cast<uint64_t>(bBeg0) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)) *
                static_cast<uint64_t>(HW);
            for (uint32_t bi = 0U; bi < bCnt0; ++bi) {
                DataCopy(dst0[bi * bStride], xGm[gmBase0 + static_cast<uint64_t>(bi) * batchStep], HW);
            }
        }
        SetFlag<HardEvent::MTE2_V>(0);
        const uint8_t rowStride = static_cast<uint8_t>(W_pad / BLOCK);
        const uint8_t groupStride = static_cast<uint8_t>(8U * rowStride);
        for (uint32_t ti = 0U; ti < myTasks; ++ti) {
            const uint32_t s = ti & 1U, ns = s ^ 1U;
            const event_t evS = static_cast<event_t>(s), evNs = static_cast<event_t>(ns);
            if (ti + 1U < myTasks) {
                if (ti >= 1U)
                    WaitFlag<HardEvent::V_MTE2>(evNs);
                const uint64_t tNxt = tBeg + static_cast<uint64_t>(ti + 1U);
                const uint32_t cN = static_cast<uint32_t>(tNxt / static_cast<uint64_t>(groupsPerCh));
                const uint32_t bgN =
                    static_cast<uint32_t>(tNxt - static_cast<uint64_t>(cN) * static_cast<uint64_t>(groupsPerCh));
                const uint32_t bBegN = bgN * bChunk;
                const uint32_t bCntN = (bBegN + bChunk <= N) ? bChunk : (N - bBegN);
                auto dstN = xRaw[ns * X_SLOT + twoW];
                const uint64_t gmBaseN =
                    (static_cast<uint64_t>(bBegN) * static_cast<uint64_t>(C) + static_cast<uint64_t>(cN)) *
                    static_cast<uint64_t>(HW);
                for (uint32_t bi = 0U; bi < bCntN; ++bi) {
                    DataCopy(dstN[bi * bStride], xGm[gmBaseN + static_cast<uint64_t>(bi) * batchStep], HW);
                }
                SetFlag<HardEvent::MTE2_V>(evNs);
            }
            const uint64_t tCur = tBeg + static_cast<uint64_t>(ti);
            const uint32_t c = static_cast<uint32_t>(tCur / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg =
                static_cast<uint32_t>(tCur - static_cast<uint64_t>(c) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg = bg * bChunk;
            const uint32_t bCnt = (bBeg + bChunk <= N) ? bChunk : (N - bBeg);
            const uint32_t curElems = (bChunk > 1U) ? (bCnt * bStride - twoW) : (H * W_pad);
            auto xRawS = xRaw[s * X_SLOT];
            auto xDataS = xRawS[twoW];
            auto outUbS = outUb[s * SLOT_CAP];
            WaitFlag<HardEvent::MTE2_V>(evS);
            if (ti == 0U)
                WaitFlag<HardEvent::MTE2_S>(2);
            const uint32_t cLoc = c - cBeg;
            const uint32_t wOff = cLoc * 25U;
            const float bv = d.hasBias ? bUb.GetValue(cLoc) : 0.0f;
            SetMaskCount();
            set_vector_mask(0, curElems + BLOCK - 2U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL2[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xRawS[twoW - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR2.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curElems + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL1[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xRawS[twoW - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curElems + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR1[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curElems + 2U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR2[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL2.GetPhyAddr()), 1, 1, 0, 8, 0);
            SetMaskNorm();
            ResetMask();
            if (bCnt < bChunk) {
                Duplicate(shL2[twoW + curElems], static_cast<half>(0), twoW);
                Duplicate(shL1[twoW + curElems], static_cast<half>(0), twoW);
                Duplicate(shR1[twoW + curElems], static_cast<half>(0), twoW);
                Duplicate(shR2[twoW + curElems], static_cast<half>(0), twoW);
            }
            PipeBarrier<PIPE_V>();
            const uint32_t rows = curElems / W_pad;
            const uint8_t complete = static_cast<uint8_t>(rows >> 3);
            const uint8_t tail = static_cast<uint8_t>(rows & 7U);
            const uint32_t tailOff = static_cast<uint32_t>(complete) * 8U * W_pad;
            if (complete > 0U) {
                uint64_t lm1[2] = {DwBits::kRepeatEvery16Bits, DwBits::kRepeatEvery16Bits};
                uint64_t lm2[2] = {DwBits::kFirstPairPer16, DwBits::kFirstPairPer16};
                uint64_t rm1[2] = {DwBits::kLastLanePer16, DwBits::kLastLanePer16};
                uint64_t rm2[2] = {DwBits::kLastPairPer16, DwBits::kLastPairPer16};
                Duplicate(shL1[twoW], static_cast<half>(0), lm1, complete, rowStride, groupStride);
                Duplicate(shL2[twoW], static_cast<half>(0), lm2, complete, rowStride, groupStride);
                Duplicate(shR1[twoW + W_pad - BLOCK], static_cast<half>(0), rm1, complete, rowStride, groupStride);
                Duplicate(shR2[twoW + W_pad - BLOCK], static_cast<half>(0), rm2, complete, rowStride, groupStride);
            }
            if (tail > 0U) {
                uint64_t lm1[2] = {1ULL, 0ULL}, lm2[2] = {3ULL, 0ULL};
                uint64_t rm1[2] = {1ULL << 15, 0ULL}, rm2[2] = {3ULL << 14, 0ULL};
                Duplicate(shL1[twoW + tailOff], static_cast<half>(0), lm1, tail, 1, rowStride);
                Duplicate(shL2[twoW + tailOff], static_cast<half>(0), lm2, tail, 1, rowStride);
                Duplicate(shR1[twoW + tailOff + W_pad - BLOCK], static_cast<half>(0), rm1, tail, 1, rowStride);
                Duplicate(shR2[twoW + tailOff + W_pad - BLOCK], static_cast<half>(0), rm2, tail, 1, rowStride);
            }
            ResetMask();
            // WAW 保护：隔离高位 shL1/shR1/shR2 边列清零与低位 sumUb/sumUb1/sumUb2 Duplicate（规避 mod-64KB 截断别名冲突）
            PipeBarrier<PIPE_V>();
            Duplicate(sumUb, bv, curElems);
            Duplicate(sumUb1, 0.0f, curElems);
            Duplicate(sumUb2, 0.0f, curElems);
            PipeBarrier<PIPE_V>();
            // 3 累加器 ILP：25 tap 从 25 次串行 PIPE_V 屏障降至 10 次
            SetMaskCount();
            SetVectorMask<half, MaskMode::COUNTER>(0, curElems);
            for (uint32_t kh = 0U; kh < 5U; ++kh) {
                const uint32_t rOff = kh * W_pad;
                const uint32_t wk = wOff + kh * 5U;
                Axpy<float, half, false>(sumUb, shL2[rOff], wUb.GetValue(wk + 0U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb1, shL1[rOff], wUb.GetValue(wk + 1U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb2, xRawS[rOff], wUb.GetValue(wk + 2U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                PipeBarrier<PIPE_V>();
                Axpy<float, half, false>(sumUb, shR1[rOff], wUb.GetValue(wk + 3U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb1, shR2[rOff], wUb.GetValue(wk + 4U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            ResetMask();
            Add(sumUb, sumUb, sumUb1, curElems);
            PipeBarrier<PIPE_V>();
            Add(sumUb, sumUb, sumUb2, curElems);
            PipeBarrier<PIPE_V>();
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::V_MTE2>(evS);
            if (ti >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
            Cast(outUbS, sumUb, RoundMode::CAST_RINT, curElems);
            SetFlag<HardEvent::V_MTE3>(evS);
            WaitFlag<HardEvent::V_MTE3>(evS);
            const uint64_t yGmBase =
                (static_cast<uint64_t>(bBeg) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c)) *
                static_cast<uint64_t>(HW);
            for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                DataCopy(yGm[yGmBase + static_cast<uint64_t>(bi) * batchStep], outUbS[bi * bStride], HW);
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::MTE3_V>(evS);
        }
        return;
    } else {
        // Unaligned even-W path (W_pad - W >= 2 => ZERO border clears across all 4 shifts shL2/shL1/shR1/shR2!)
        constexpr uint32_t UNAL_SLOT_CAP = 4096U;
        constexpr uint32_t UNAL_X_SLOT = UNAL_SLOT_CAP + 4U * MAX_WPAD;
        constexpr uint32_t RAW_SLOT = 4480U;
        const uint32_t rawAl = ((HW + 15U) / 16U) * 16U;
        const uint32_t rawSlotStep = rawAl + 16U;
        const bool rawAl32 = ((HW & 15U) == 0U);
        const uint32_t wPairs = W >> 1;
        const uint32_t wPadPairs = W_pad >> 1;
        const uint32_t zeroByte = rawAl * 2U;
        const uint32_t bStrideU32 = bStride >> 1;
        const uint32_t rawStepU32 = rawSlotStep >> 1;
        const uint32_t rawAlU32 = rawAl >> 1;
        const uint32_t hWpadU32 = (H * W_pad) >> 1;
        // 跨 64KB Slice 精确排布（总 179.25KB < 180KB）：
        // Slice 2 [131072, 183552): outUb + unpackIdx/packIdx/patU8/wUb/bUb；xPad..shR2 16-bit 截断落 [0, 46080) 与 MTE2/MTE3 严格零交集
        constexpr uint32_t UNAL_PAD0_BYTES = 65536U - 3U * UNAL_SLOT_CAP * 4U;
        constexpr uint32_t UNAL_PAD1_BYTES = 65536U - 5U * UNAL_X_SLOT * 2U - 2U * RAW_SLOT * 2U;
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
        auto sumUb = ub.Alloc<float, UNAL_SLOT_CAP>();
        auto sumUb1 = ub.Alloc<float, UNAL_SLOT_CAP>();
        auto sumUb2 = ub.Alloc<float, UNAL_SLOT_CAP>();
        auto unalPad0 = ub.Alloc<uint8_t, UNAL_PAD0_BYTES>();
        (void)unalPad0;
        auto xPad = ub.Alloc<half, UNAL_X_SLOT>();
        auto shL2 = ub.Alloc<half, UNAL_X_SLOT>();
        auto shL1 = ub.Alloc<half, UNAL_X_SLOT>();
        auto shR1 = ub.Alloc<half, UNAL_X_SLOT>();
        auto shR2 = ub.Alloc<half, UNAL_X_SLOT>();
        auto xInRaw = ub.Alloc<half, 2U * RAW_SLOT>();
        auto unalPad1 = ub.Alloc<uint8_t, UNAL_PAD1_BYTES>();
        (void)unalPad1;
        auto outUb = ub.Alloc<half, 2U * RAW_SLOT>();
        auto outPadUb = sumUb1.ReinterpretCast<half>();
        auto unpackIdx = ub.Alloc<uint32_t, 2112U>();
        auto packIdx = ub.Alloc<uint32_t, 2304U>();
        auto patU8 = ub.Alloc<uint8_t, 4U * MAX_PAT_BYTES>();
        auto wUb = ub.Alloc<half, 6400U>();
        auto bUb = ub.Alloc<float, 256U>();
        const uint32_t patBytes = (((maxElems + BLOCK + 255U) / 256U) * 32U) + 64U;
        const uint32_t patWords = patBytes / 2U;
        auto patR2 = patU8.ReinterpretCast<uint16_t>();
        auto patR1 = patU8[MAX_PAT_BYTES].ReinterpretCast<uint16_t>();
        auto patL1 = patU8[2U * MAX_PAT_BYTES].ReinterpretCast<uint16_t>();
        auto patL2 = patU8[3U * MAX_PAT_BYTES].ReinterpretCast<uint16_t>();
        // 先清零 xInRaw 尾哨兵块并同步 V_MTE2，再并发发射权重/偏置 + 首轮 wave-0 xInRaw DMA，避免 16-bit 截断别名冲突
        for (uint32_t bi = 0U; bi < bChunk; ++bi) {
            Duplicate(xInRaw[bi * rawSlotStep + rawAl], static_cast<half>(0), 16U);
            if (myTasks > 1U)
                Duplicate(xInRaw[RAW_SLOT + bi * rawSlotStep + rawAl], static_cast<half>(0), 16U);
        }
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        if (myTasks > 1U)
            SetFlag<HardEvent::V_MTE2>(1);
        const DataCopyExtParams raw1DExt{1U, HW * 2U, 0U, 0U, 0U};
        const DataCopyPadExtParams<half> raw1DPad{false, 0U, 0U, static_cast<half>(0)};
        DataCopyPad(wUb, wGm[static_cast<uint64_t>(cBeg) * 25ULL], DataCopyExtParams{1U, cCnt * 50U, 0U, 0U, 0U},
                    DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
        if (d.hasBias) {
            DataCopyPad(bUb, bGm[cBeg], DataCopyExtParams{1U, cCnt * 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(2);
        {
            const uint32_t c0 = static_cast<uint32_t>(tBeg / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg0 =
                static_cast<uint32_t>(tBeg - static_cast<uint64_t>(c0) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg0 = bg0 * bChunk;
            const uint32_t bCnt0 = (bBeg0 + bChunk <= N) ? bChunk : (N - bBeg0);
            const uint64_t gmBase0 =
                (static_cast<uint64_t>(bBeg0) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c0)) *
                static_cast<uint64_t>(HW);
            if (rawAl32) {
                for (uint32_t bi = 0U; bi < bCnt0; ++bi)
                    DataCopy(xInRaw[bi * rawSlotStep], xGm[gmBase0 + static_cast<uint64_t>(bi) * batchStep], HW);
            } else {
                for (uint32_t bi = 0U; bi < bCnt0; ++bi)
                    DataCopyPad(xInRaw[bi * rawSlotStep], xGm[gmBase0 + static_cast<uint64_t>(bi) * batchStep],
                                raw1DExt, raw1DPad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(0);
        Duplicate(xPad, static_cast<half>(0), twoW);
        Duplicate(xPad[twoW + maxElems], static_cast<half>(0), twoW);
        Duplicate(shL2, static_cast<half>(0), twoW);
        Duplicate(shL2[twoW + maxElems], static_cast<half>(0), twoW);
        Duplicate(shL1, static_cast<half>(0), twoW);
        Duplicate(shL1[twoW + maxElems], static_cast<half>(0), twoW);
        Duplicate(shR1, static_cast<half>(0), twoW);
        Duplicate(shR1[twoW + maxElems], static_cast<half>(0), twoW);
        Duplicate(shR2, static_cast<half>(0), twoW);
        Duplicate(shR2[twoW + maxElems], static_cast<half>(0), twoW);
        // WAW 保护：隔离 shR1/shR2 与高位 patU8 的 Duplicate（规避 mod-64KB 截断别名冲突）
        PipeBarrier<PIPE_V>();
        Duplicate(patR2[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patR1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patL1[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        Duplicate(patL2[BLOCK], uint16_t(DwBits::kFullHalfWord), patWords - BLOCK);
        patR2.SetValue(0, uint16_t(DwBits::kFinalLanePair));
        patR1.SetValue(0, uint16_t(DwBits::kHalfWordHighBit));
        patL1.SetValue(0, uint16_t(DwBits::kExceptFirstLane));
        patL2.SetValue(0, uint16_t(DwBits::kSkipFirstPair));
        for (uint32_t bi = 1U; bi < BLOCK; ++bi) {
            patR2.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patR1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patL1.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
            patL2.SetValue(bi, uint16_t(DwBits::kFullHalfWord));
        }
        // O(log2 H) 倍增树构造 unpackIdx & packIdx（AddsI32Normal 防非 64 对齐尾块越界）
        for (uint32_t c2 = 0U; c2 < wPairs; ++c2) {
            unpackIdx.SetValue(c2, c2 * 4U);
        }
        for (uint32_t c2 = wPairs; c2 < wPadPairs; ++c2) {
            unpackIdx.SetValue(c2, zeroByte);
        }
        const uint32_t gRows =
            ((wPairs & 7U) == 0U) ? 1U : (((wPairs & 3U) == 0U) ? 2U : (((wPairs & 1U) == 0U) ? 4U : 8U));
        const uint32_t initRows = (H < gRows) ? H : gRows;
        for (uint32_t r = 0U; r < initRows; ++r) {
            for (uint32_t c2 = 0U; c2 < wPairs; ++c2)
                packIdx.SetValue(r * wPairs + c2, (r * W_pad + c2 * 2U) * 2U);
        }
        for (uint32_t k = (HW >> 1); k < rawAlU32; ++k)
            packIdx.SetValue(k, 0U);
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        {
            auto uI32 = unpackIdx.ReinterpretCast<int32_t>();
            for (uint32_t step = 1U; step < H; step <<= 1) {
                const uint32_t cntRows = (H - step < step) ? (H - step) : step;
                AddsI32Normal(uI32[step * wPadPairs], uI32, static_cast<int32_t>(step * W * 2U), cntRows * wPadPairs);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t padPairs = wPadPairs - wPairs;
            if (padPairs > 0U && H > 1U) {
                const uint64_t padMask = ((1ULL << padPairs) - 1ULL) << (8U - padPairs);
                uint64_t maskArr[2] = {padMask, 0ULL};
                const uint8_t repStr = static_cast<uint8_t>(wPadPairs >> 3);
                uint32_t r0 = 1U;
                while (r0 < H) {
                    const uint32_t rCnt = (H - r0 > 255U) ? 255U : (H - r0);
                    Duplicate(uI32[r0 * wPadPairs + (wPadPairs - 8U)], static_cast<int32_t>(zeroByte), maskArr,
                              static_cast<uint8_t>(rCnt), 1, repStr);
                    r0 += rCnt;
                }
                ResetMask();
            }
            if (bChunk > 1U) {
                Duplicate(uI32[H * wPadPairs], static_cast<int32_t>(zeroByte), 2U * wPadPairs);
            }
            auto pI32 = packIdx.ReinterpretCast<int32_t>();
            for (uint32_t step = gRows; step < H; step <<= 1) {
                const uint32_t cntRows = (H - step < step) ? (H - step) : step;
                AddsI32Normal(pI32[step * wPairs], pI32, static_cast<int32_t>(step * W_pad * 2U), cntRows * wPairs);
                PipeBarrier<PIPE_V>();
            }
            // RAW 保护：确保 unpackIdx 尾列/guard-row 清零及 xInRaw 尾哨兵清零在首次 Gather 前落定
            PipeBarrier<PIPE_V>();
        }
        auto xDataS = xPad[twoW];
        auto xPadU32 = xDataS.ReinterpretCast<uint32_t>();
        auto outPadU32 = outPadUb.ReinterpretCast<uint32_t>();
        for (uint32_t ti = 0U; ti < myTasks; ++ti) {
            const uint32_t s = ti & 1U, ns = s ^ 1U;
            const event_t evS = static_cast<event_t>(s), evNs = static_cast<event_t>(ns);
            if (ti + 1U < myTasks) {
                WaitFlag<HardEvent::V_MTE2>(evNs);
                const uint64_t tNxt = tBeg + static_cast<uint64_t>(ti + 1U);
                const uint32_t cN = static_cast<uint32_t>(tNxt / static_cast<uint64_t>(groupsPerCh));
                const uint32_t bgN =
                    static_cast<uint32_t>(tNxt - static_cast<uint64_t>(cN) * static_cast<uint64_t>(groupsPerCh));
                const uint32_t bBegN = bgN * bChunk;
                const uint32_t bCntN = (bBegN + bChunk <= N) ? bChunk : (N - bBegN);
                auto dstN = xInRaw[ns * RAW_SLOT];
                const uint64_t gmBaseN =
                    (static_cast<uint64_t>(bBegN) * static_cast<uint64_t>(C) + static_cast<uint64_t>(cN)) *
                    static_cast<uint64_t>(HW);
                if (rawAl32) {
                    for (uint32_t bi = 0U; bi < bCntN; ++bi)
                        DataCopy(dstN[bi * rawSlotStep], xGm[gmBaseN + static_cast<uint64_t>(bi) * batchStep], HW);
                } else {
                    for (uint32_t bi = 0U; bi < bCntN; ++bi)
                        DataCopyPad(dstN[bi * rawSlotStep], xGm[gmBaseN + static_cast<uint64_t>(bi) * batchStep],
                                    raw1DExt, raw1DPad);
                }
                SetFlag<HardEvent::MTE2_V>(evNs);
            }
            const uint64_t tCur = tBeg + static_cast<uint64_t>(ti);
            const uint32_t c = static_cast<uint32_t>(tCur / static_cast<uint64_t>(groupsPerCh));
            const uint32_t bg =
                static_cast<uint32_t>(tCur - static_cast<uint64_t>(c) * static_cast<uint64_t>(groupsPerCh));
            const uint32_t bBeg = bg * bChunk;
            const uint32_t bCnt = (bBeg + bChunk <= N) ? bChunk : (N - bBeg);
            const uint32_t curElems = (bChunk > 1U) ? (bCnt * bStride - twoW) : (H * W_pad);
            auto xInRawS = xInRaw[s * RAW_SLOT];
            auto xInU32 = xInRawS.ReinterpretCast<uint32_t>();
            auto outUbS = outUb[s * RAW_SLOT];
            auto outRawU32 = outUbS.ReinterpretCast<uint32_t>();
            WaitFlag<HardEvent::MTE2_V>(evS);
            if (ti == 0U)
                WaitFlag<HardEvent::MTE2_S>(2);
            for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                const uint32_t cntU32 = (bi + 1U < bCnt) ? bStrideU32 : hWpadU32;
                Gather(xPadU32[bi * bStrideU32], xInU32[bi * rawStepU32], unpackIdx, 0U, cntU32);
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::V_MTE2>(evS);
            if (bCnt < bChunk) {
                Duplicate(xPad[twoW + curElems], static_cast<half>(0), twoW);
                Duplicate(shL2[twoW + curElems], static_cast<half>(0), twoW);
                Duplicate(shL1[twoW + curElems], static_cast<half>(0), twoW);
                Duplicate(shR1[twoW + curElems], static_cast<half>(0), twoW);
                Duplicate(shR2[twoW + curElems], static_cast<half>(0), twoW);
            }
            PipeBarrier<PIPE_V>();
            const uint32_t cLoc = c - cBeg;
            const uint32_t wOff = cLoc * 25U;
            const float bv = d.hasBias ? bUb.GetValue(cLoc) : 0.0f;
            SetMaskCount();
            set_vector_mask(0, curElems + BLOCK - 2U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL2[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xPad[twoW - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR2.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curElems + BLOCK - 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shL1[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xPad[twoW - BLOCK].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patR1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curElems + 1U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR1[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL1.GetPhyAddr()), 1, 1, 0, 8, 0);
            set_vector_mask(0, curElems + 2U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(shR2[twoW].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(xDataS.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(patL2.GetPhyAddr()), 1, 1, 0, 8, 0);
            SetMaskNorm();
            ResetMask();
            Duplicate(sumUb, bv, curElems);
            Duplicate(sumUb1, 0.0f, curElems);
            Duplicate(sumUb2, 0.0f, curElems);
            PipeBarrier<PIPE_V>();
            // 3 累加器 ILP：25 tap 从 25 次串行 PIPE_V 屏障降至 10 次
            SetMaskCount();
            SetVectorMask<half, MaskMode::COUNTER>(0, curElems);
            for (uint32_t kh = 0U; kh < 5U; ++kh) {
                const uint32_t rOff = kh * W_pad;
                const uint32_t wk = wOff + kh * 5U;
                Axpy<float, half, false>(sumUb, shL2[rOff], wUb.GetValue(wk + 0U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb1, shL1[rOff], wUb.GetValue(wk + 1U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb2, xPad[rOff], wUb.GetValue(wk + 2U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                PipeBarrier<PIPE_V>();
                Axpy<float, half, false>(sumUb, shR1[rOff], wUb.GetValue(wk + 3U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                Axpy<float, half, false>(sumUb1, shR2[rOff], wUb.GetValue(wk + 4U), uint64_t(MASK_PLACEHOLDER), 1,
                                         axRep);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            ResetMask();
            Add(sumUb, sumUb, sumUb1, curElems);
            PipeBarrier<PIPE_V>();
            Add(sumUb, sumUb, sumUb2, curElems);
            PipeBarrier<PIPE_V>();
            Cast(outPadUb, sumUb, RoundMode::CAST_RINT, curElems);
            PipeBarrier<PIPE_V>();
            if (ti >= 2U)
                WaitFlag<HardEvent::MTE3_V>(evS);
            for (uint32_t bi = 0U; bi < bCnt; ++bi) {
                Gather(outRawU32[bi * rawStepU32], outPadU32[bi * bStrideU32], packIdx, 0U, rawAlU32);
            }
            SetFlag<HardEvent::V_MTE3>(evS);
            WaitFlag<HardEvent::V_MTE3>(evS);
            const uint64_t yGmBase =
                (static_cast<uint64_t>(bBeg) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c)) *
                static_cast<uint64_t>(HW);
            if (rawAl32) {
                for (uint32_t bi = 0U; bi < bCnt; ++bi)
                    DataCopy(yGm[yGmBase + static_cast<uint64_t>(bi) * batchStep], outUbS[bi * rawSlotStep], HW);
            } else {
                for (uint32_t bi = 0U; bi < bCnt; ++bi)
                    DataCopyPad(yGm[yGmBase + static_cast<uint64_t>(bi) * batchStep], outUbS[bi * rawSlotStep],
                                raw1DExt);
            }
            if (ti + 2U < myTasks)
                SetFlag<HardEvent::MTE3_V>(evS);
        }
    }
}

// 紧凑 C16/C8 小图 K=3 S=1 P=1 引擎（layoutMode=30 -> TINY_FAST）
template <typename T>
__aicore__ static inline void
TinyC16C8ComputeAndPack(const LocalTensor<T>& xPad, const LocalTensor<T>& wBlk, const LocalTensor<float>& sumF,
                        const LocalTensor<float>& sum1, const LocalTensor<float>& sum2, const LocalTensor<T>& outBlk,
                        const LocalTensor<T>& outRawS, uint32_t H, uint32_t W, uint32_t HW, uint32_t HW_A, uint32_t PW,
                        uint32_t rowElems, uint8_t dstRowBlks, uint8_t src0RowBlks, uint8_t transReps, bool use3Acc,
                        bool waitM3V, event_t evS)
{
    constexpr uint32_t C_BLK = (sizeof(T) == 2) ? 16U : 8U;
    const BinaryRepeatParams mRep{1, 1, 0, dstRowBlks, src0RowBlks, 0};
    if (use3Acc) {
        // 3-acc ILP + src1BlkStride=0 直接广播 1 块权重：9 tap 仅 3 次 PIPE_V 屏障
        for (uint32_t kh = 0U; kh < 3U; ++kh) {
            const uint32_t t0 = kh * 3U;
            const uint32_t p0 = (kh * PW) * C_BLK;
            for (uint32_t col = 0U; col < rowElems; col += 64U) {
                const uint32_t curM = (rowElems - col > 64U) ? 64U : (rowElems - col);
                MulAddDst<float, T>(sumF[col], xPad[p0 + col], wBlk[(t0 + 0U) * C_BLK], static_cast<uint64_t>(curM),
                                    static_cast<uint8_t>(H), mRep);
                MulAddDst<float, T>(sum1[col], xPad[p0 + C_BLK + col], wBlk[(t0 + 1U) * C_BLK],
                                    static_cast<uint64_t>(curM), static_cast<uint8_t>(H), mRep);
                MulAddDst<float, T>(sum2[col], xPad[p0 + 2U * C_BLK + col], wBlk[(t0 + 2U) * C_BLK],
                                    static_cast<uint64_t>(curM), static_cast<uint8_t>(H), mRep);
            }
            PipeBarrier<PIPE_V>();
        }
        ResetMask();
        Add(sumF, sumF, sum1, HW * C_BLK);
        PipeBarrier<PIPE_V>();
        Add(sumF, sumF, sum2, HW * C_BLK);
        PipeBarrier<PIPE_V>();
    } else {
        for (uint32_t kh = 0U; kh < 3U; ++kh) {
            for (uint32_t kw = 0U; kw < 3U; ++kw) {
                const uint32_t t = kh * 3U + kw;
                const uint32_t pOff = (kh * PW + kw) * C_BLK;
                for (uint32_t col = 0U; col < rowElems; col += 64U) {
                    const uint32_t curM = (rowElems - col > 64U) ? 64U : (rowElems - col);
                    MulAddDst<float, T>(sumF[col], xPad[pOff + col], wBlk[t * C_BLK], static_cast<uint64_t>(curM),
                                        static_cast<uint8_t>(H), mRep);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        ResetMask();
    }
    if (waitM3V)
        WaitFlag<HardEvent::MTE3_V>(evS);
    if constexpr (sizeof(T) == 2) {
        Cast(outBlk, sumF, RoundMode::CAST_RINT, HW * C_BLK);
        PipeBarrier<PIPE_V>();
        uint64_t src[16], dst[16];
        const uint64_t sBase = static_cast<uint64_t>(outBlk.GetPhyAddr());
        const uint64_t dBase = static_cast<uint64_t>(outRawS.GetPhyAddr());
        for (uint32_t i = 0U; i < 16U; ++i) {
            src[i] = sBase + static_cast<uint64_t>(i) * 32ULL;
            dst[i] = dBase + static_cast<uint64_t>(i) * static_cast<uint64_t>(HW_A) * 2ULL;
        }
        TransDataTo5HD<half>(dst, src,
                             TransDataTo5HDParams{false, false, transReps,
                                                  static_cast<uint16_t>(transReps == 1U ? 0U : 1U),
                                                  static_cast<uint16_t>(transReps == 1U ? 0U : 16U)});
    } else {
        uint64_t src[16], dst[16];
        const uint64_t sBase = static_cast<uint64_t>(sumF.GetPhyAddr());
        const uint64_t dBase = static_cast<uint64_t>(outRawS.GetPhyAddr());
        for (uint32_t i = 0U; i < 16U; ++i) {
            src[i] = sBase + static_cast<uint64_t>(i) * 32ULL;
            dst[i] = dBase + static_cast<uint64_t>((i / 2U) * HW_A + (i % 2U) * 8U) * 4ULL;
        }
        TransDataTo5HD<float>(dst, src,
                              TransDataTo5HDParams{false, false, transReps,
                                                   static_cast<uint16_t>(transReps == 1U ? 0U : 2U),
                                                   static_cast<uint16_t>(transReps == 1U ? 0U : 16U)});
    }
    SetFlag<HardEvent::V_MTE3>(evS);
}

template <typename T>
__aicore__ __attribute__((noinline)) void RunTinyC16C8Fast(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                           const DepthwiseConv2DTilingData* data)
{
    InitSocState();
    constexpr uint32_t C_BLK = (sizeof(T) == 2) ? 16U : 8U;
    constexpr uint32_t W_ELEMS = C_BLK * 9U;
    const DepthwiseConv2DTilingData d = *data;
    const uint64_t bid = GetBlockIdx();
    const uint64_t bnum = GetBlockNum();
    const uint64_t cgCount = static_cast<uint64_t>(d.c) / static_cast<uint64_t>(C_BLK);
    const uint64_t totalTasks = static_cast<uint64_t>(d.n) * cgCount;
    if (bid >= totalTasks)
        return;
    const uint32_t H = static_cast<uint32_t>(d.h);
    const uint32_t W = static_cast<uint32_t>(d.w);
    const uint32_t HW = H * W;
    const uint32_t HW_A = ((HW + 15U) / 16U) * 16U;
    const uint32_t PW = W + 2U;
    const uint32_t PH = H + 2U;
    const bool fastF16Trans = (sizeof(T) == 2 && (HW % 16U == 0U));
    const bool use3Acc = (HW <= 256U);
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    constexpr uint32_t X_SLOT = C_BLK * 256U;
    constexpr uint32_t W_SLOT = W_ELEMS + 16U;
    // Duplicate 目标（xPad/sumF/sum1/sum2）前置低地址 <64KB，规避 CANN 9.0.0 16-bit 截断别名
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xPad = ub.Alloc<T, C_BLK * 324U>();
    auto sumF = ub.Alloc<float, X_SLOT>();
    auto sum1 = ub.Alloc<float>(use3Acc ? (HW * C_BLK) : 8U);
    auto sum2 = ub.Alloc<float>(use3Acc ? (HW * C_BLK) : 8U);
    auto xRaw = ub.Alloc<T, 2U * X_SLOT>();
    auto xBlk = ub.Alloc<T, X_SLOT>();
    auto wRaw = ub.Alloc<T, 2U * W_SLOT>();
    auto wIdx = ub.Alloc<uint32_t, W_SLOT>();
    auto wBlk = ub.Alloc<T, W_SLOT>();
    auto bUb = ub.Alloc<float, 32U>();
    auto outRaw = ub.Alloc<T, 2U * X_SLOT>();
    LocalTensor<uint32_t> xIdx;
    if (!fastF16Trans)
        xIdx = ub.Alloc<uint32_t, X_SLOT>();
    LocalTensor<T> outBlk;
    if constexpr (sizeof(T) == 2)
        outBlk = ub.Alloc<half, X_SLOT>();
    else
        outBlk = sumF;
    const uint8_t dstRowBlks = static_cast<uint8_t>(W * (C_BLK * 4U / 32U));
    const uint8_t src0RowBlks = static_cast<uint8_t>(PW);
    const uint8_t bCopyStride = static_cast<uint8_t>(C_BLK * 4U / 32U);
    const uint32_t rowElems = W * C_BLK;
    const uint8_t transReps = static_cast<uint8_t>(HW_A / 16U);
    const uint32_t hwBlks = (HW * static_cast<uint32_t>(sizeof(T)) + 31U) / 32U;
    const uint32_t hwaBlks = (HW_A * static_cast<uint32_t>(sizeof(T))) / 32U;
    {
        const uint64_t n0 = bid / cgCount;
        const uint64_t cg0 = bid % cgCount;
        const uint64_t c00 = cg0 * static_cast<uint64_t>(C_BLK);
        const uint64_t gm0 = (n0 * static_cast<uint64_t>(d.c) + c00) * static_cast<uint64_t>(HW);
        DataCopy(xRaw, xGm[gm0], C_BLK * HW);
        DataCopy(wRaw, wGm[c00 * 9ULL], W_ELEMS);
        if (d.hasBias)
            DataCopy(bUb, bGm[c00], C_BLK);
        SetFlag<HardEvent::MTE2_V>(0);
    }
    Duplicate(xPad, static_cast<T>(0), PH * PW * C_BLK);
    {
        auto wIdxI = wIdx.template ReinterpretCast<int32_t>();
        for (uint32_t c = 0U; c < C_BLK; ++c) {
            wIdxI.SetValue(c, static_cast<int32_t>(c * 9U * static_cast<uint32_t>(sizeof(T))));
        }
        if (!fastF16Trans) {
            auto xIdxI = xIdx.template ReinterpretCast<int32_t>();
            for (uint32_t c = 0U; c < C_BLK; ++c) {
                xIdxI.SetValue(c, static_cast<int32_t>(c * HW * static_cast<uint32_t>(sizeof(T))));
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        for (uint32_t t = 1U; t < 9U; ++t) {
            Adds(wIdxI[t * C_BLK], wIdxI, static_cast<int32_t>(t * static_cast<uint32_t>(sizeof(T))), C_BLK);
        }
        if (!fastF16Trans) {
            auto xIdxI = xIdx.template ReinterpretCast<int32_t>();
            for (uint32_t step = 1U; step < HW; step <<= 1) {
                const uint32_t cnt = (step < HW - step) ? step : (HW - step);
                AddsI32Normal(xIdxI[step * C_BLK], xIdxI, static_cast<int32_t>(step * static_cast<uint32_t>(sizeof(T))),
                              cnt * C_BLK);
                PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
    }
    for (uint64_t task = bid, iter = 0ULL; task < totalTasks; task += bnum, ++iter) {
        const uint32_t s = static_cast<uint32_t>(iter & 1ULL);
        const uint32_t ns = s ^ 1U;
        const event_t evS = static_cast<event_t>(s);
        const event_t evNs = static_cast<event_t>(ns);
        if (task + bnum < totalTasks) {
            if (iter >= 1ULL)
                WaitFlag<HardEvent::V_MTE2>(evNs);
            const uint64_t nt = task + bnum;
            const uint64_t nn = nt / cgCount;
            const uint64_t ncg = nt % cgCount;
            const uint64_t nc0 = ncg * static_cast<uint64_t>(C_BLK);
            const uint64_t nGm = (nn * static_cast<uint64_t>(d.c) + nc0) * static_cast<uint64_t>(HW);
            DataCopy(xRaw[ns * X_SLOT], xGm[nGm], C_BLK * HW);
            DataCopy(wRaw[ns * W_SLOT], wGm[nc0 * 9ULL], W_ELEMS);
            if (d.hasBias)
                DataCopy(bUb[ns * 16U], bGm[nc0], C_BLK);
            SetFlag<HardEvent::MTE2_V>(evNs);
        }
        const uint64_t n = task / cgCount;
        const uint64_t cg = task % cgCount;
        const uint64_t c0 = cg * static_cast<uint64_t>(C_BLK);
        const uint64_t xGmBase = (n * static_cast<uint64_t>(d.c) + c0) * static_cast<uint64_t>(HW);
        auto xRawS = xRaw[s * X_SLOT];
        auto wRawS = wRaw[s * W_SLOT];
        auto bUbS = bUb[s * 16U];
        auto outRawS = outRaw[s * X_SLOT];
        WaitFlag<HardEvent::MTE2_V>(evS);
        Gather(wBlk, wRawS, wIdx, 0U, W_ELEMS);
        if constexpr (sizeof(T) == 2) {
            if (fastF16Trans) {
                uint64_t src[16], dst[16];
                const uint64_t sBase = static_cast<uint64_t>(xRawS.GetPhyAddr());
                const uint64_t dBase = static_cast<uint64_t>(xBlk.GetPhyAddr());
                for (uint32_t i = 0U; i < 16U; ++i) {
                    src[i] = sBase + static_cast<uint64_t>(i) * static_cast<uint64_t>(HW) * 2ULL;
                    dst[i] = dBase + static_cast<uint64_t>(i) * 32ULL;
                }
                TransDataTo5HD<half>(dst, src,
                                     TransDataTo5HDParams{false, false, transReps,
                                                          static_cast<uint16_t>(transReps == 1U ? 0U : 16U),
                                                          static_cast<uint16_t>(transReps == 1U ? 0U : 1U)});
            } else {
                Gather(xBlk, xRawS, xIdx, 0U, HW * C_BLK);
            }
        } else {
            Gather(xBlk, xRawS, xIdx, 0U, HW * C_BLK);
        }
        if (d.hasBias) {
            if (HW <= 255U) {
                Copy(sumF, bUbS, static_cast<uint64_t>(C_BLK), static_cast<uint8_t>(HW),
                     CopyRepeatParams{1, 1, bCopyStride, 0});
            } else {
                Copy(sumF, bUbS, static_cast<uint64_t>(C_BLK), 255U, CopyRepeatParams{1, 1, bCopyStride, 0});
                Copy(sumF[255U * C_BLK], bUbS, static_cast<uint64_t>(C_BLK), static_cast<uint8_t>(HW - 255U),
                     CopyRepeatParams{1, 1, bCopyStride, 0});
            }
            ResetMask();
        } else {
            Duplicate(sumF, 0.0f, HW * C_BLK);
        }
        if (use3Acc) {
            Duplicate(sum1, 0.0f, HW * C_BLK);
            Duplicate(sum2, 0.0f, HW * C_BLK);
        }
        PipeBarrier<PIPE_V>();
        // WAR 保护：wRawS/xRawS/bUbS 均在 PIPE_V 读取完毕，提前释放给 iter+2 的 MTE2 预取
        if (task + 2ULL * bnum < totalTasks)
            SetFlag<HardEvent::V_MTE2>(evS);
        DataCopy(xPad[(PW + 1U) * C_BLK], xBlk,
                 DataCopyParams{static_cast<uint16_t>(H), static_cast<uint16_t>(W), 0U, 2U});
        PipeBarrier<PIPE_V>();
        TinyC16C8ComputeAndPack<T>(xPad, wBlk, sumF, sum1, sum2, outBlk, outRawS, H, W, HW, HW_A, PW, rowElems,
                                   dstRowBlks, src0RowBlks, transReps, use3Acc, iter >= 2ULL, evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        if (HW == HW_A) {
            DataCopy(yGm[xGmBase], outRawS, C_BLK * HW);
        } else {
            DataCopyPad(yGm[xGmBase], outRawS,
                        DataCopyExtParams{static_cast<uint16_t>(C_BLK), HW * static_cast<uint32_t>(sizeof(T)),
                                          static_cast<uint32_t>(hwaBlks - hwBlks), 0U, 0U});
        }
        if (task + 2ULL * bnum < totalTasks)
            SetFlag<HardEvent::MTE3_V>(evS);
    }
}

// RunTinyPaddedZeroTPipe (layoutMode=27 compactInput=true / layoutMode=28 compactInput=false -> TINY_FAST)
// - 适用条件：紧凑小图 oh*ow<=1024, h*w<=4096, pad<=8, stride<=16, dilation<=8, Host 核算 kernelUb<=ub。
// - 核心数据流：零 TPipe 启动，sum0/1/2 置顶 (<12KB 免疫 64KB 截断别名)，MTE2 飞行期重叠构造全核 Gather
//   偏移表；3-acc Axpy ILP + 运行期 compactInput 合并模板，大幅压缩 ELF I-Cache 占用。
template <typename T>
__aicore__ __attribute__((noinline)) void RunTinyPaddedZeroTPipe(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                                                 const DepthwiseConv2DTilingData* common)
{
    InitSocState();
    const auto& d = *common;
    const uint64_t first = static_cast<uint64_t>(GetBlockIdx());
    const uint64_t bnum = static_cast<uint64_t>(GetBlockNum());
    const uint64_t totalTasks = static_cast<uint64_t>(d.taskCount);
    if (first >= totalTasks)
        return;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t BLOCK = 32U / EB;
    const bool compactInput = (d.layoutMode == DwLayout::kCompactInput);
    const uint32_t pad = static_cast<uint32_t>(d.pad);
    const uint32_t height = static_cast<uint32_t>(d.h);
    const uint32_t width = static_cast<uint32_t>(d.w);
    const uint32_t stride = static_cast<uint32_t>(d.stride);
    const uint32_t dilation = static_cast<uint32_t>(d.dilation);
    const uint32_t khCount = static_cast<uint32_t>(d.kh);
    const uint32_t kwCount = static_cast<uint32_t>(d.kw);
    const uint32_t ohCount = static_cast<uint32_t>(d.oh);
    const uint32_t owCount = static_cast<uint32_t>(d.ow);
    const uint32_t left = pad % BLOCK;
    const uint32_t leftWhole = pad - left;
    const uint32_t dmaWidth = ((width + left + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t pitch = compactInput ? width : (((width + 2U * pad + BLOCK - 1U) / BLOCK) * BLOCK);
    const uint32_t inputElements = (height + 2U * pad) * pitch;
    const uint32_t inputSpan = compactInput ? (((inputElements + BLOCK - 1U) / BLOCK) * BLOCK) : inputElements;
    const uint32_t taps = khCount * kwCount;
    const uint32_t wSpan = ((taps + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t outputs = ohCount * owCount;
    const uint32_t outputSpan = ((outputs + 127U) / 128U) * 128U;
    const uint32_t gatheredSpan = ((outputs + BLOCK - 1U) / BLOCK) * BLOCK;
    const uint32_t horizontalCount = kwCount * gatheredSpan;
    const uint32_t gatheredCount = khCount * horizontalCount;
    const bool perKh = (d.layoutHeight == 1);
    const uint32_t gatherElems = perKh ? horizontalCount : gatheredCount;
    const uint32_t indexedCount = (gatherElems > outputSpan) ? gatherElems : outputSpan;
    const bool use3Acc = (d.tilesPerRow == 3) && (perKh ? (kwCount >= 3U) : (taps >= 3U));
    const int32_t khStepB = static_cast<int32_t>(dilation * pitch * EB);
    const int32_t khRestoreB = -static_cast<int32_t>((khCount - 1U) * dilation * pitch * EB);
    GlobalTensor<T> xGm, wGm, yGm;
    GlobalTensor<float> bGm;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    wGm.SetGlobalBuffer((__gm__ T*)w);
    bGm.SetGlobalBuffer((__gm__ float*)b);
    yGm.SetGlobalBuffer((__gm__ T*)y);
    // sum0/sum1/sum2 置顶 (<12KB << 64KB)，确保 3-acc 并发 Duplicate 绝无 16-bit 截断别名
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto sum0 = ub.Alloc<float>(outputSpan);
    LocalTensor<float> sum1, sum2;
    if (use3Acc) {
        sum1 = ub.Alloc<float>(outputSpan);
        sum2 = ub.Alloc<float>(outputSpan);
    }
    auto storage = ub.Alloc<T>(inputSpan + wSpan);
    auto bUb = ub.Alloc<float, 8U>();
    auto offsets = ub.Alloc<uint32_t>(indexedCount);
    auto window = ub.Alloc<T>(gatherElems);
    LocalTensor<T> outUb;
    if constexpr (sizeof(T) == 2)
        outUb = ub.Alloc<half>(outputSpan);
    else
        outUb = sum0;
    if (pad != 0U) {
        if (leftWhole == 0U && pitch == dmaWidth) {
            Duplicate(storage, static_cast<T>(0), pad * pitch);
            Duplicate(storage[(pad + height) * pitch], static_cast<T>(0), pad * pitch);
        } else {
            Duplicate(storage, static_cast<T>(0), inputSpan);
        }
        // WAW 保护：清零上下/左右 halo 后再由 MTE2 写入有效输入区域
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
    }
    const DataCopyExtParams copyX{static_cast<uint16_t>(compactInput ? 1U : height),
                                  static_cast<uint32_t>((compactInput ? inputElements : width) * EB), 0U,
                                  compactInput ? 0U : (pitch - dmaWidth) / BLOCK, 0U};
    const DataCopyExtParams copyW{1U, taps * EB, 0U, 0U, 0U};
    const DataCopyExtParams copyY{1U, outputs * EB, 0U, 0U, 0U};
    const DataCopyPadExtParams<T> zeroPad{
        true, static_cast<uint8_t>(left),
        static_cast<uint8_t>(compactInput ? (inputSpan - inputElements) : (dmaWidth - width - left)),
        static_cast<T>(0)};
    const DataCopyPadExtParams<T> weightPad{false, 0U, 0U, static_cast<T>(0)};
    const UnaryRepeatParams axRep{1, 1, 8, sizeof(T) == 2 ? uint16_t(4) : uint16_t(8)};
    bool hasWritten = false;
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::S_MTE2>(1);
    for (uint64_t nc = first; nc < totalTasks; nc += bnum) {
        const uint32_t channel = static_cast<uint32_t>(nc % static_cast<uint64_t>(d.c));
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::S_MTE2>(1);
        DataCopyPad(storage[pad * pitch + leftWhole],
                    xGm[nc * static_cast<uint64_t>(height) * static_cast<uint64_t>(width)], copyX, zeroPad);
        DataCopyPad(storage[inputSpan], wGm[static_cast<uint64_t>(channel) * static_cast<uint64_t>(taps)], copyW,
                    weightPad);
        if (d.hasBias) {
            DataCopyPad(bUb, bGm[channel], DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_V>(0);
        SetFlag<HardEvent::MTE2_S>(0);
        if (nc == first) {
            // 与首次 MTE2 DMA 重叠构建全核 Gather 字节偏移表（标量填尾零免 Duplicate，确保 offsets 不受 64 KiB 限制）
            auto signedOffsets = offsets.template ReinterpretCast<int32_t>();
            const int32_t stepBytes = static_cast<int32_t>(stride * EB);
            const uint32_t gRows =
                ((owCount & 7U) == 0U) ? 1U : (((owCount & 3U) == 0U) ? 2U : (((owCount & 1U) == 0U) ? 4U : 8U));
            const uint32_t initRows = (ohCount < gRows) ? ohCount : gRows;
            if (ohCount > 1U && owCount > 1U && pitch != owCount && ohCount <= 64U && (initRows * owCount <= 64U)) {
                // 小二维 32B 对齐快径：标量填前 initRows 行 (保证 gRows*owCount 为 8 个 int32 即 32B 整数倍) 后纵向倍增，免除 Q20 除法（覆盖 oh<=64 全部小图）
                const int32_t rowBytes = static_cast<int32_t>(pitch) * stepBytes;
                for (uint32_t r = 0U; r < initRows; ++r) {
                    const int32_t rBase = static_cast<int32_t>(r) * rowBytes;
                    for (uint32_t col = 0U; col < owCount; ++col) {
                        signedOffsets.SetValue(r * owCount + col, rBase + static_cast<int32_t>(col) * stepBytes);
                    }
                }
                for (uint32_t k = outputs; k < gatheredSpan; ++k) {
                    signedOffsets.SetValue(k, 0);
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                for (uint32_t readyR = gRows; readyR < ohCount; readyR <<= 1U) {
                    const uint32_t takeR = (readyR < (ohCount - readyR)) ? readyR : (ohCount - readyR);
                    AddsI32Normal(signedOffsets[readyR * owCount], signedOffsets,
                                  static_cast<int32_t>(readyR) * rowBytes, takeR * owCount);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    signedOffsets.SetValue(lane, static_cast<int32_t>(lane < outputs ? lane : 0U));
                }
                for (uint32_t k = (outputs > 8U ? outputs : 8U); k < gatheredSpan; ++k) {
                    signedOffsets.SetValue(k, 0);
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                for (uint32_t ready = 8U; ready < outputs; ready <<= 1) {
                    const uint32_t take = (ready < (outputs - ready)) ? ready : (outputs - ready);
                    AddsI32Normal(signedOffsets[ready], signedOffsets, static_cast<int32_t>(ready), take);
                    PipeBarrier<PIPE_V>();
                }
                if (ohCount == 1U || pitch == owCount) {
                    MulsI32Normal(signedOffsets, signedOffsets, stepBytes, outputs);
                } else if (owCount == 1U) {
                    MulsI32Normal(signedOffsets, signedOffsets, static_cast<int32_t>(pitch) * stepBytes, outputs);
                } else {
                    constexpr int32_t SCALE = 1 << 20;
                    const int32_t reciprocal =
                        (SCALE + static_cast<int32_t>(owCount) - 1) / static_cast<int32_t>(owCount);
                    auto rowOffsets = sum0.template ReinterpretCast<int32_t>();
                    MulsI32Normal(rowOffsets, signedOffsets, reciprocal, outputs);
                    PipeBarrier<PIPE_V>();
                    ShiftRightI32Normal(rowOffsets, rowOffsets, 20, outputs);
                    MulsI32Normal(signedOffsets, signedOffsets, stepBytes, outputs);
                    PipeBarrier<PIPE_V>();
                    MulsI32Normal(rowOffsets, rowOffsets, static_cast<int32_t>(pitch - owCount) * stepBytes, outputs);
                    PipeBarrier<PIPE_V>();
                    AddI32Normal(signedOffsets, signedOffsets, rowOffsets, outputs);
                }
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t kw = 1U; kw < kwCount; ++kw) {
                AddsI32Normal(signedOffsets[kw * gatheredSpan], signedOffsets, static_cast<int32_t>(kw * dilation * EB),
                              gatheredSpan);
            }
            if (kwCount > 1U)
                PipeBarrier<PIPE_V>();
            if (!perKh) {
                for (uint32_t kh = 1U; kh < khCount; ++kh) {
                    AddsI32Normal(signedOffsets[kh * horizontalCount], signedOffsets,
                                  static_cast<int32_t>(kh * dilation * pitch * EB), horizontalCount);
                }
                if (khCount > 1U)
                    PipeBarrier<PIPE_V>();
            }
        }
        WaitFlag<HardEvent::MTE2_S>(0);
        const float bv = d.hasBias ? bUb.GetValue(0) : 0.0f;
        if constexpr (sizeof(T) == 4) {
            if (hasWritten)
                WaitFlag<HardEvent::MTE3_V>(0);
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        if (!perKh) {
            Gather(window, storage, offsets, uint32_t(0), gatheredCount);
            Duplicate(sum0, 0.0f, outputs);
            if (use3Acc) {
                Duplicate(sum1, 0.0f, outputs);
                Duplicate(sum2, 0.0f, outputs);
            }
            PipeBarrier<PIPE_V>();
            // WAR 保护：Gather 已读完 storage 输入区，释放 PIPE_V 占用（S_MTE2 待标量读完权重后释放）
            SetFlag<HardEvent::V_MTE2>(1);
            SetMaskCount();
            SetVectorMask<T, MaskMode::COUNTER>(0, outputs);
            if (use3Acc) {
                uint32_t t = 0U;
                for (; t + 2U < taps; t += 3U) {
                    const T w0 = storage.GetValue(inputSpan + t);
                    const T w1 = storage.GetValue(inputSpan + t + 1U);
                    const T w2 = storage.GetValue(inputSpan + t + 2U);
                    Axpy<float, T, false>(sum0, window[t * gatheredSpan], w0, uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    Axpy<float, T, false>(sum1, window[(t + 1U) * gatheredSpan], w1, uint64_t(MASK_PLACEHOLDER), 1,
                                          axRep);
                    Axpy<float, T, false>(sum2, window[(t + 2U) * gatheredSpan], w2, uint64_t(MASK_PLACEHOLDER), 1,
                                          axRep);
                    PipeBarrier<PIPE_V>();
                }
                if (t < taps) {
                    Axpy<float, T, false>(sum0, window[t * gatheredSpan], storage.GetValue(inputSpan + t),
                                          uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    if (t + 1U < taps) {
                        Axpy<float, T, false>(sum1, window[(t + 1U) * gatheredSpan],
                                              storage.GetValue(inputSpan + t + 1U), uint64_t(MASK_PLACEHOLDER), 1,
                                              axRep);
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
                for (uint32_t t = 0U; t < taps; ++t) {
                    Axpy<float, T, false>(sum0, window[t * gatheredSpan], storage.GetValue(inputSpan + t),
                                          uint64_t(MASK_PLACEHOLDER), 1, axRep);
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::S_MTE2>(1);
            SetMaskNorm();
            ResetMask();
            if (use3Acc) {
                Add(sum0, sum0, sum1, outputs);
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum2, outputs);
                PipeBarrier<PIPE_V>();
            }
        } else {
            // 按 kh 分批 Gather 模式（解决大 K=5/7 超过单次 Gather 255-repeat 上限或 UB 容量的中小图退化）
            auto signedOffsets = offsets.template ReinterpretCast<int32_t>();
            const bool hasNextPlane = (nc + bnum < totalTasks);
            Duplicate(sum0, 0.0f, outputs);
            if (use3Acc) {
                Duplicate(sum1, 0.0f, outputs);
                Duplicate(sum2, 0.0f, outputs);
            }
            for (uint32_t kh = 0U; kh < khCount; ++kh) {
                if (kh > 0U) {
                    AddsI32Normal(signedOffsets, signedOffsets, khStepB, horizontalCount);
                    PipeBarrier<PIPE_V>();
                }
                Gather(window, storage, offsets, uint32_t(0), horizontalCount);
                PipeBarrier<PIPE_V>();
                if (kh + 1U == khCount) {
                    // WAR 保护：末行 Gather 已读完 storage 输入区，释放 PIPE_V 占用
                    SetFlag<HardEvent::V_MTE2>(1);
                }
                const uint32_t wRowBase = inputSpan + kh * kwCount;
                SetMaskCount();
                SetVectorMask<T, MaskMode::COUNTER>(0, outputs);
                if (use3Acc) {
                    uint32_t kw = 0U;
                    for (; kw + 2U < kwCount; kw += 3U) {
                        const T w0 = storage.GetValue(wRowBase + kw);
                        const T w1 = storage.GetValue(wRowBase + kw + 1U);
                        const T w2 = storage.GetValue(wRowBase + kw + 2U);
                        Axpy<float, T, false>(sum0, window[kw * gatheredSpan], w0, uint64_t(MASK_PLACEHOLDER), 1,
                                              axRep);
                        Axpy<float, T, false>(sum1, window[(kw + 1U) * gatheredSpan], w1, uint64_t(MASK_PLACEHOLDER), 1,
                                              axRep);
                        Axpy<float, T, false>(sum2, window[(kw + 2U) * gatheredSpan], w2, uint64_t(MASK_PLACEHOLDER), 1,
                                              axRep);
                        PipeBarrier<PIPE_V>();
                    }
                    if (kw < kwCount) {
                        Axpy<float, T, false>(sum0, window[kw * gatheredSpan], storage.GetValue(wRowBase + kw),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        if (kw + 1U < kwCount) {
                            Axpy<float, T, false>(sum1, window[(kw + 1U) * gatheredSpan],
                                                  storage.GetValue(wRowBase + kw + 1U), uint64_t(MASK_PLACEHOLDER), 1,
                                                  axRep);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    for (uint32_t kw = 0U; kw < kwCount; ++kw) {
                        Axpy<float, T, false>(sum0, window[kw * gatheredSpan], storage.GetValue(wRowBase + kw),
                                              uint64_t(MASK_PLACEHOLDER), 1, axRep);
                        PipeBarrier<PIPE_V>();
                    }
                }
                SetMaskNorm();
                ResetMask();
            }
            SetFlag<HardEvent::S_MTE2>(1);
            if (hasNextPlane && khCount > 1U) {
                AddsI32Normal(signedOffsets, signedOffsets, khRestoreB, horizontalCount);
                if (!use3Acc)
                    PipeBarrier<PIPE_V>();
            }
            if (use3Acc) {
                Add(sum0, sum0, sum1, outputs);
                PipeBarrier<PIPE_V>();
                Add(sum0, sum0, sum2, outputs);
                PipeBarrier<PIPE_V>();
            }
        }
        if (d.hasBias) {
            Adds(sum0, sum0, bv, outputs);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<T> result;
        if constexpr (sizeof(T) == 2) {
            if (hasWritten)
                WaitFlag<HardEvent::MTE3_V>(0);
            result = outUb;
            Cast(result, sum0, RoundMode::CAST_RINT, outputs);
        } else {
            result = sum0;
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopyPad(yGm[nc * static_cast<uint64_t>(outputs)], result, copyY);
        SetFlag<HardEvent::MTE3_V>(0);
        hasWritten = true;
    }
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::S_MTE2>(1);
    if (hasWritten)
        WaitFlag<HardEvent::MTE3_V>(0);
}
} // namespace NsDepthwiseConv2D
#endif
